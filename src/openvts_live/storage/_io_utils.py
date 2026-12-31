"""Shared low-level IO, hashing, atomic write, path confinement, and GGUF helpers.

Kept dependency-free (stdlib only) so storage modules, installers, and packaging
helpers can share consistent safety guarantees (fsync, temp cleanup, symlink/escape
checks, bounded GGUF skipping, and cancellable streaming SHA-256) without drift.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_COPY_BUFFER_BYTES = 1024 * 1024  # 1 MiB

# Bounded GGUF v2-v4 header parsing limits
GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
MAX_GGUF_STRING_BYTES = 64 * 1024 * 1024
MAX_GGUF_KEY_BYTES = 64 * 1024
MAX_GGUF_SCALAR_ARRAY_BYTES = 2 * 1024 * 1024 * 1024
MAX_GGUF_NON_SCALAR_ARRAY_COUNT = 5_000_000
MAX_GGUF_CAPTURED_STR_ARRAY_COUNT = 256
MAX_GGUF_CAPTURED_STR_ITEM_BYTES = 4096
MAX_GGUF_NESTING_DEPTH = 8
MAX_SAFE_SEEK_OFFSET = (1 << 63) - 1


def sha256_file(
    path: str | Path,
    *,
    chunk_bytes: int = DEFAULT_HASH_CHUNK_BYTES,
    cancel_event: threading.Event | None = None,
    cancel_error_cls: type[BaseException] | None = None,
    cancel_message: str = "已取消文件校验。",
) -> str:
    """Compute hex SHA-256 of ``path`` using 1 MiB chunks and optional cancellation."""
    digest = hashlib.sha256()
    size = max(65536, int(chunk_bytes))
    err_cls = cancel_error_cls or InterruptedError
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(size), b""):
            if cancel_event is not None and cancel_event.is_set():
                raise err_cls(cancel_message)
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    prefix: str | None = None,
    suffix: str = ".tmp",
) -> Path:
    """Write ``data`` atomically via same-dir temp file with ``flush`` + ``fsync``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lead = prefix if prefix is not None else f".{target.name}."
    tmp = target.with_name(f"{lead}{os.getpid()}.{uuid.uuid4().hex}{suffix}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            with contextlib.suppress(OSError):
                os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(
    path: str | Path,
    payload: Mapping[str, Any] | list[Any],
    *,
    indent: int = 2,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    prefix: str | None = None,
) -> Path:
    """Serialize ``payload`` as UTF-8 JSON and atomically replace ``path`` with fsync."""
    encoded = json.dumps(
        payload,
        ensure_ascii=ensure_ascii,
        indent=indent,
        sort_keys=sort_keys,
    ).encode("utf-8")
    return atomic_write_bytes(path, encoded, prefix=prefix)


def resolve_relative_under_root(
    root: str | Path,
    raw_rel: str | None,
    default_rel: str,
) -> Path:
    """Resolve a portable relative path strictly inside ``root``.

    Rejects empty strings, leading slashes, drive letters, ``..`` segments, and
    any symlink/junction target that escapes ``root.resolve()``.
    """
    root_path = Path(root)
    root_resolved = root_path.resolve()
    raw = str(raw_rel or default_rel).replace("\\", "/").strip()
    if (
        not raw
        or raw.startswith("/")
        or ":" in raw
        or ".." in raw.split("/")
    ):
        raw = default_rel
    candidate = (root_path / raw).resolve()
    if not candidate.is_relative_to(root_resolved):
        fallback = (root_path / default_rel).resolve()
        if not fallback.is_relative_to(root_resolved):
            return root_resolved
        return fallback
    return candidate


def replace_with_retry(
    src: str | Path,
    dst: str | Path,
    *,
    retries: int = 6,
    delay_sec: float = 0.05,
) -> None:
    """Atomically replace ``dst`` with same-volume ``src`` using ``os.replace``.

    Retries briefly on Windows transient ``PermissionError`` (e.g., AV scan lock)
    without ever falling back to non-atomic ``shutil.move`` copy+delete.
    """
    src_s = str(src)
    dst_s = str(dst)
    attempts = max(1, int(retries))
    last_exc: PermissionError | None = None
    for idx in range(attempts):
        try:
            os.replace(src_s, dst_s)
            return
        except PermissionError as exc:
            last_exc = exc
            if idx + 1 >= attempts:
                raise
            time.sleep(delay_sec * (idx + 1))
    if last_exc is not None:
        raise last_exc


def read_gguf_u32(fh: Any, *, error_cls: type[Exception] = ValueError) -> int:
    buf = fh.read(4)
    if len(buf) != 4:
        raise error_cls("GGUF 头部被截断。")
    return int(struct.unpack("<I", buf)[0])


def read_gguf_u64(fh: Any, *, error_cls: type[Exception] = ValueError) -> int:
    buf = fh.read(8)
    if len(buf) != 8:
        raise error_cls("GGUF 头部被截断。")
    return int(struct.unpack("<Q", buf)[0])


def safe_gguf_seek_forward(
    fh: Any,
    byte_len: int,
    *,
    file_size: int | None = None,
    max_bytes: int = MAX_GGUF_STRING_BYTES,
    label: str = "字段",
    error_cls: type[Exception] = ValueError,
) -> None:
    if byte_len < 0 or byte_len > max_bytes or byte_len > MAX_SAFE_SEEK_OFFSET:
        raise error_cls(f"GGUF {label}长度越界。")
    cur_pos = fh.tell()
    if cur_pos < 0 or cur_pos + byte_len > MAX_SAFE_SEEK_OFFSET:
        raise error_cls(f"GGUF {label}偏移越界。")
    if file_size is not None and cur_pos + byte_len > file_size:
        raise error_cls(f"GGUF {label}超出文件剩余大小。")
    fh.seek(byte_len, os.SEEK_CUR)


def read_gguf_string(
    fh: Any,
    *,
    max_len: int = MAX_GGUF_STRING_BYTES,
    file_size: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> str:
    length = read_gguf_u64(fh, error_cls=error_cls)
    if length > max_len or length > MAX_SAFE_SEEK_OFFSET:
        raise error_cls("GGUF 字符串长度越界。")
    if file_size is not None and fh.tell() + length > file_size:
        raise error_cls("GGUF 字符串内容超出文件大小。")
    raw = fh.read(length)
    if len(raw) != length:
        raise error_cls("GGUF 字符串内容被截断。")
    return raw.decode("utf-8", errors="replace")


def skip_or_read_gguf_value(
    fh: Any,
    vtype: int,
    *,
    capture_str: bool = False,
    file_size: int | None = None,
    max_str_array_capture: int = MAX_GGUF_CAPTURED_STR_ARRAY_COUNT,
    max_str_array_item_bytes: int = MAX_GGUF_CAPTURED_STR_ITEM_BYTES,
    collect_targets: frozenset[str] | None = None,
    error_cls: type[Exception] = ValueError,
    _depth: int = 0,
) -> Any:
    """Safely read or skip a GGUF metadata value with bounds and depth guards."""
    if _depth > MAX_GGUF_NESTING_DEPTH:
        raise error_cls("GGUF 嵌套数组深度超限。")
    if vtype == 8:  # STRING
        if capture_str:
            return read_gguf_string(fh, file_size=file_size, error_cls=error_cls)
        length = read_gguf_u64(fh, error_cls=error_cls)
        safe_gguf_seek_forward(
            fh,
            length,
            file_size=file_size,
            max_bytes=MAX_GGUF_STRING_BYTES,
            label="字符串",
            error_cls=error_cls,
        )
        return None
    if vtype in GGUF_SCALAR_SIZES:
        size = GGUF_SCALAR_SIZES[vtype]
        raw = fh.read(size)
        if len(raw) != size:
            raise error_cls("GGUF 标量值被截断。")
        if vtype == 4:
            return int(struct.unpack("<I", raw)[0])
        if vtype == 5:
            return int(struct.unpack("<i", raw)[0])
        if vtype == 6:
            return float(struct.unpack("<f", raw)[0])
        if vtype == 7:
            return bool(raw[0])
        return None
    if vtype == 9:  # ARRAY
        elem_type = read_gguf_u32(fh, error_cls=error_cls)
        count = read_gguf_u64(fh, error_cls=error_cls)
        if elem_type in GGUF_SCALAR_SIZES:
            elem_size = GGUF_SCALAR_SIZES[elem_type]
            total_bytes = elem_size * count
            safe_gguf_seek_forward(
                fh,
                total_bytes,
                file_size=file_size,
                max_bytes=MAX_GGUF_SCALAR_ARRAY_BYTES,
                label="标量数组",
                error_cls=error_cls,
            )
            return count
        if count > MAX_GGUF_NON_SCALAR_ARRAY_COUNT:
            raise error_cls("GGUF 数组元素数量异常。")
        if elem_type == 8:
            if collect_targets is not None:
                found: set[str] = set()
                for _ in range(count):
                    length = read_gguf_u64(fh, error_cls=error_cls)
                    if length <= max_str_array_item_bytes:
                        if file_size is not None and fh.tell() + length > file_size:
                            raise error_cls("GGUF 字符串数组元素超出文件大小。")
                        raw = fh.read(length)
                        if len(raw) != length:
                            raise error_cls("GGUF 字符串数组元素被截断。")
                        token = raw.decode("utf-8", errors="replace")
                        if token in collect_targets:
                            found.add(token)
                    else:
                        safe_gguf_seek_forward(
                            fh,
                            length,
                            file_size=file_size,
                            max_bytes=MAX_GGUF_STRING_BYTES,
                            label="字符串数组元素",
                            error_cls=error_cls,
                        )
                return {"count": count, "found_special": sorted(found)}
            capture_items = capture_str and count <= max_str_array_capture
            captured: list[str] = []
            for _ in range(count):
                length = read_gguf_u64(fh, error_cls=error_cls)
                if capture_items and length <= max_str_array_item_bytes:
                    if file_size is not None and fh.tell() + length > file_size:
                        raise error_cls("GGUF 字符串数组元素超出文件大小。")
                    raw = fh.read(length)
                    if len(raw) != length:
                        raise error_cls("GGUF 字符串数组元素被截断。")
                    captured.append(raw.decode("utf-8", errors="replace"))
                else:
                    safe_gguf_seek_forward(
                        fh,
                        length,
                        file_size=file_size,
                        max_bytes=MAX_GGUF_STRING_BYTES,
                        label="字符串数组元素",
                        error_cls=error_cls,
                    )
            return captured if capture_items else count
        for _ in range(count):
            skip_or_read_gguf_value(
                fh,
                elem_type,
                capture_str=False,
                file_size=file_size,
                max_str_array_capture=max_str_array_capture,
                max_str_array_item_bytes=max_str_array_item_bytes,
                collect_targets=None,
                error_cls=error_cls,
                _depth=_depth + 1,
            )
        return count
    raise error_cls(f"不支持的 GGUF 元数据类型：{vtype}")
