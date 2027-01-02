"""Shared length-prefixed binary anonymous-pipe IPC for isolated native TTS workers.

Wire format (strictly over anonymous stdin/stdout pipes; ZERO sockets, ZERO HTTP, ZERO ports):
    [4-byte BE uint32 header_len][UTF-8 JSON header][4-byte BE uint32 payload_len][raw bytes payload]

Both CosyVoice3 (``cosyvoice.dll``) and IndexTTS 2.5 (``audiocpp.dll``) run inside
their own separate headless worker processes so GGML/ORT DLLs never collide and
native crashes/aborts never bring down the host application.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import queue
import secrets
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAX_HEADER_BYTES = 4 * 1024 * 1024      # 4 MiB safety cap on JSON control headers
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024    # 64 MiB safety cap on raw PCM frames
DEFAULT_STDERR_TAIL_LINES = 512


_NATIVE_TEMP_DIR_NAME = ".openvts_native_tmp"


def _is_windows() -> bool:
    return os.name == "nt"


def _lstat_no_follow(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _is_symlink_or_reparse_stat(st: os.stat_result) -> bool:
    if stat.S_ISLNK(getattr(st, "st_mode", 0)):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attrs & reparse_flag)


def _is_symlink_or_reparse_point(path: Path) -> bool:
    st = _lstat_no_follow(path)
    return st is not None and _is_symlink_or_reparse_stat(st)


def _absolute_path_without_resolving(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _find_reparse_in_chain(
    path: Path,
    *,
    include_self: bool = True,
    include_ancestors: bool = True,
) -> Path | None:
    absolute = _absolute_path_without_resolving(path)
    nodes: list[Path] = []
    if include_self:
        nodes.append(absolute)
    if include_ancestors:
        nodes.extend(absolute.parents)
    for node in nodes:
        if _is_symlink_or_reparse_point(node):
            return node
    return None


def _assert_no_symlink_or_reparse_chain(path: Path, *, purpose: str) -> None:
    bad = _find_reparse_in_chain(path, include_self=True, include_ancestors=True)
    if bad is not None:
        raise OSError(
            f"拒绝{purpose}经过符号链接或目录联接点的路径：{bad}（目标：{path}）"
        )


def _assert_final_path_not_reparse(path: Path, *, purpose: str) -> None:
    absolute = _absolute_path_without_resolving(path)
    if _is_symlink_or_reparse_point(absolute):
        raise OSError(f"拒绝{purpose}符号链接或目录联接点：{absolute}")


def _strip_windows_extended_prefix(raw: str) -> str:
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def _windows_path_text(path: Path) -> str:
    return _strip_windows_extended_prefix(str(path))


def _is_unc_windows_path(raw: str) -> bool:
    return raw.startswith("\\\\") or raw.startswith("//")


def _windows_drive_key(raw: str) -> str:
    if len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":":
        return raw[:2].casefold()
    return ""


def _same_windows_volume(first: Path, second: Path) -> bool:
    first_text = _windows_path_text(first)
    second_text = _windows_path_text(second)
    if _is_unc_windows_path(first_text) or _is_unc_windows_path(second_text):
        return False
    first_drive = _windows_drive_key(first_text)
    second_drive = _windows_drive_key(second_text)
    if first_drive or second_drive:
        return bool(first_drive) and first_drive == second_drive
    return first.anchor == second.anchor


def _resolve_base_dir_paths(
    base_dir: str | os.PathLike[str] | None,
) -> tuple[Path, Path]:
    raw = Path(base_dir).expanduser() if base_dir is not None else Path.cwd()
    raw_abs = _absolute_path_without_resolving(raw)
    try:
        return raw_abs, raw_abs.resolve()
    except (OSError, RuntimeError):
        return raw_abs, raw_abs.absolute()


def _resolve_base_dir(base_dir: str | os.PathLike[str] | None) -> Path:
    return _resolve_base_dir_paths(base_dir)[1]


def _same_directory(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _windows_short_path_name_w(path_text: str) -> str | None:
    """Return the Win32 8.3 short path for ``path_text`` (None when unavailable)."""
    if not _is_windows():
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_short_path = kernel32.GetShortPathNameW
        get_short_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        get_short_path.restype = wintypes.DWORD

        # Two-stage buffer probe: ask for required UTF-16 length, then fill the buffer.
        try:
            needed = int(get_short_path(path_text, None, 0))
        except Exception:
            needed = 0
        capacity = needed + 1 if needed > 0 else 260
        for _ in range(4):
            buf = ctypes.create_unicode_buffer(capacity)
            written = int(get_short_path(path_text, buf, capacity))
            if written == 0:
                return None
            if written < capacity:
                short = _strip_windows_extended_prefix(buf.value)
                return short or None
            capacity = written + 1
        return None
    except Exception:
        return None


def _windows_ascii_existing_path(resolved: Path, base_resolved: Path) -> bytes | None:
    """Resolve an existing Windows path to pure ASCII bytes without staging."""
    st = _lstat_no_follow(resolved)
    if st is None or _is_symlink_or_reparse_stat(st):
        return None
    path_text = _windows_path_text(resolved)
    if path_text.isascii():
        return path_text.encode("ascii")

    cwd = Path.cwd()
    if _same_directory(base_resolved, cwd):
        cwd_text = _windows_path_text(cwd)
        if not _is_unc_windows_path(path_text) and _same_windows_volume(resolved, cwd):
            try:
                rel = os.path.relpath(path_text, cwd_text)
            except (OSError, ValueError):
                rel = ""
            if rel and rel.isascii() and not _is_unc_windows_path(rel):
                try:
                    if os.path.samefile(cwd / rel, resolved):
                        return rel.encode("ascii")
                except OSError:
                    pass

    short = _windows_short_path_name_w(path_text)
    if short:
        short = _strip_windows_extended_prefix(short)
        if short.isascii():
            try:
                if os.path.samefile(short, resolved):
                    return short.encode("ascii")
            except OSError:
                pass
    return None


def native_c_ascii_path(
    path: str | os.PathLike[str],
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> bytes | None:
    """Return a guaranteed pure-ASCII C path for an existing path, or None.

    On Windows this tries the absolute path, a same-volume relative path rooted at
    ``base_dir``, and finally ``kernel32.GetShortPathNameW``.  It never returns a
    lossy ANSI/UTF-8 fallback; callers that need those fallbacks should use
    :func:`native_c_read_path`.
    """
    raw_path = os.fspath(path)
    if not _is_windows():
        candidate = _absolute_path_without_resolving(Path(raw_path))
        st = _lstat_no_follow(candidate)
        if st is None or _is_symlink_or_reparse_stat(st):
            return None
        raw = os.fsencode(raw_path)
        return raw if raw.isascii() else None
    requested = Path(raw_path).expanduser()
    requested_abs = _absolute_path_without_resolving(requested)
    st = _lstat_no_follow(requested_abs)
    if st is None or _is_symlink_or_reparse_stat(st):
        return None
    resolved = requested_abs.resolve()
    base_resolved = _resolve_base_dir(base_dir)
    return _windows_ascii_existing_path(resolved, base_resolved)


def _encode_windows_mbcs_exact(path: Path) -> bytes | None:
    text = _windows_path_text(path)
    try:
        encoded = text.encode("mbcs", errors="strict")
        if encoded.decode("mbcs", errors="strict") == text:
            return encoded
    except (LookupError, UnicodeError):
        return None
    return None


def _join_ascii_child(parent_bytes: bytes, child_name: str) -> bytes:
    parent_text = parent_bytes.decode("ascii")
    return os.path.join(parent_text, child_name).encode("ascii")


def _ascii_temp_dir_candidates(
    resolved: Path,
    base_raw: Path,
    base_resolved: Path,
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()

    def add_candidate(
        candidate: Path,
        *,
        require_ascii: bool,
        check_parent: bool = False,
    ) -> None:
        candidate_abs = _absolute_path_without_resolving(candidate.expanduser())
        if _is_symlink_or_reparse_point(candidate_abs):
            return
        if check_parent and _is_symlink_or_reparse_point(candidate_abs.parent):
            return
        try:
            resolved_candidate = candidate_abs.resolve()
        except (OSError, RuntimeError):
            resolved_candidate = candidate_abs.absolute()
        if _is_symlink_or_reparse_point(resolved_candidate):
            return
        if require_ascii and not _windows_path_text(resolved_candidate).isascii():
            return
        key = _windows_path_text(resolved_candidate)
        if _is_windows():
            key = key.casefold()
        if key in seen:
            return
        seen.add(key)
        candidates.append(resolved_candidate)

    for env_key in ("TEMP", "TMP", "TMPDIR"):
        value = os.environ.get(env_key)
        if value:
            add_candidate(Path(value), require_ascii=True)
    with contextlib.suppress(Exception):
        add_candidate(Path(tempfile.gettempdir()), require_ascii=True)
    add_candidate(
        base_raw / _NATIVE_TEMP_DIR_NAME,
        require_ascii=False,
        check_parent=True,
    )

    # Prefer a temp directory on the same volume so staging can use an os.link
    # hardlink (zero-copy) instead of copying the file.
    return sorted(candidates, key=lambda item: 0 if _same_windows_volume(item, resolved) else 1)


def _read_stage_name(suffix: str) -> str:
    clean_suffix = suffix
    if (
        not clean_suffix
        or not clean_suffix.isascii()
        or len(clean_suffix) > 16
        or "/" in clean_suffix
        or "\\" in clean_suffix
    ):
        clean_suffix = ".tmp"
    return f".openvts_read_{os.getpid()}_{secrets.token_hex(6)}{clean_suffix}"


def _rmdir_if_empty(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.rmdir()


def _stage_ascii_read_file(
    resolved: Path,
    base_raw: Path,
    base_resolved: Path,
) -> tuple[Path, bytes, Path, bool] | None:
    for tmp_dir in _ascii_temp_dir_candidates(resolved, base_raw, base_resolved):
        created_dir = False
        staged: Path | None = None
        try:
            if _is_symlink_or_reparse_point(tmp_dir):
                continue
            if not tmp_dir.exists():
                tmp_dir.mkdir(parents=True, exist_ok=True)
                created_dir = True
            elif not tmp_dir.is_dir():
                continue
            if created_dir and _is_symlink_or_reparse_point(tmp_dir):
                _rmdir_if_empty(tmp_dir)
                continue
            dir_bytes = _windows_ascii_existing_path(tmp_dir, base_resolved)
            if dir_bytes is None:
                if created_dir:
                    _rmdir_if_empty(tmp_dir)
                continue
            for _ in range(8):
                staged = tmp_dir / _read_stage_name(resolved.suffix)
                if _lstat_no_follow(staged) is not None:
                    continue
                linked = False
                if _same_windows_volume(staged, resolved):
                    try:
                        os.link(resolved, staged)
                        linked = True
                    except (AttributeError, NotImplementedError, OSError):
                        linked = False
                if not linked:
                    shutil.copy2(resolved, staged)
                c_path = _join_ascii_child(dir_bytes, staged.name)
                return staged, c_path, tmp_dir, created_dir
        except OSError:
            if staged is not None:
                with contextlib.suppress(OSError):
                    staged.unlink()
            if created_dir:
                _rmdir_if_empty(tmp_dir)
            continue
    return None


@contextlib.contextmanager
def native_c_read_path(
    path: str | os.PathLike[str],
    *,
    base_dir: str | os.PathLike[str] | None = None,
    stage_if_needed: bool = False,
    allow_mbcs_fallback: bool = True,
) -> Iterator[bytes]:
    """Yield a C-API-safe path bytes value for reading an existing file/dir.

    Non-Windows platforms return ``os.fsencode(path)`` directly.  On Windows the
    yielded bytes are pure ASCII whenever possible (absolute ASCII path, same-volume
    ASCII relative path, 8.3 short path, or a temporary ASCII staging file).  If no
    ASCII route exists, a lossless round-trip ``mbcs`` path is used when allowed,
    followed by UTF-8 as the final explicit fallback.  Staged files are always
    removed when the context exits.
    """
    raw_path = os.fspath(path)
    if not _is_windows():
        requested = Path(raw_path).expanduser()
        _assert_final_path_not_reparse(requested, purpose="读取")
        yield os.fsencode(raw_path)
        return

    requested = Path(raw_path).expanduser()
    _assert_final_path_not_reparse(requested, purpose="读取")
    resolved = requested.resolve()
    base_raw, base_resolved = _resolve_base_dir_paths(base_dir)
    c_path = _windows_ascii_existing_path(resolved, base_resolved)
    if c_path is not None:
        yield c_path
        return

    if stage_if_needed and resolved.is_file():
        staged = _stage_ascii_read_file(resolved, base_raw, base_resolved)
        if staged is not None:
            staged_path, c_path, tmp_dir, created_dir = staged
            try:
                yield c_path
            finally:
                with contextlib.suppress(OSError):
                    staged_path.unlink()
                if created_dir:
                    _rmdir_if_empty(tmp_dir)
            return

    if allow_mbcs_fallback:
        mbcs_path = _encode_windows_mbcs_exact(resolved)
        if mbcs_path is not None:
            yield mbcs_path
            return
    yield str(resolved).encode("utf-8")


class NativeCWriteHandle:
    """Handle yielded by :func:`native_c_write_path` for a C API file output."""

    def __init__(
        self,
        target: Path,
        c_path: bytes,
        *,
        staged_path: Path | None = None,
        temp_dir: Path | None = None,
        created_temp_dir: bool = False,
    ) -> None:
        self.target = target
        self.c_path = c_path
        self.staged_path = staged_path
        self._temp_dir = temp_dir
        self._created_temp_dir = created_temp_dir
        self._committed = False

    def commit(self) -> None:
        """Atomically install the file written by the native C API at ``target``."""
        if self._committed:
            return
        staged = self.staged_path
        if staged is None:
            raise RuntimeError("native C write handle has no staging path")
        _assert_no_symlink_or_reparse_chain(self.target, purpose="写入")
        if _is_symlink_or_reparse_point(staged):
            raise OSError(f"native C API staging path is a symlink/reparse point: {staged}")
        if not staged.is_file():
            raise FileNotFoundError(f"native C API did not create staging file: {staged}")
        self.target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(staged, self.target)
            self._committed = True
            return
        except OSError as exc:
            is_cross_device = exc.errno == errno.EXDEV or getattr(exc, "winerror", None) == 17
            if not is_cross_device:
                raise

        bridge = self.target.parent / _write_temp_name()
        for _ in range(8):
            if _lstat_no_follow(bridge) is None:
                break
            bridge = self.target.parent / _write_temp_name()
        try:
            shutil.copy2(staged, bridge)
            os.replace(bridge, self.target)
        except Exception:
            with contextlib.suppress(OSError):
                bridge.unlink()
            raise
        else:
            with contextlib.suppress(OSError):
                staged.unlink()
            self._committed = True

    def _cleanup(self) -> None:
        if self.staged_path is not None:
            with contextlib.suppress(OSError):
                self.staged_path.unlink()
        if self._created_temp_dir and self._temp_dir is not None:
            _rmdir_if_empty(self._temp_dir)


def _write_temp_name() -> str:
    return f".cv3_tmp_{os.getpid()}_{secrets.token_hex(6)}.gguf.tmp"


@contextlib.contextmanager
def native_c_write_path(
    target_path: str | os.PathLike[str],
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> Iterator[NativeCWriteHandle]:
    """Yield a native C API output handle that atomically commits to ``target_path``.

    On Windows, when the target directory cannot be represented with pure ASCII
    bytes, this stages the write in an ASCII temporary file and atomically replaces
    the real Unicode target on :meth:`NativeCWriteHandle.commit`.  Any temporary
    file is removed on failure/exception, leaving an existing target untouched.
    """
    raw_target = os.fspath(target_path)
    requested = Path(raw_target).expanduser()
    absolute_requested = _absolute_path_without_resolving(requested)
    _assert_no_symlink_or_reparse_chain(absolute_requested, purpose="写入")
    absolute_requested.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_or_reparse_chain(absolute_requested, purpose="写入")
    target = absolute_requested.resolve()
    _assert_no_symlink_or_reparse_chain(target, purpose="写入")

    if not _is_windows():
        handle: NativeCWriteHandle | None = None
        for _ in range(8):
            candidate = target.parent / _write_temp_name()
            if _lstat_no_follow(candidate) is not None:
                continue
            handle = NativeCWriteHandle(
                target,
                os.fsencode(candidate),
                staged_path=candidate,
            )
            break
        if handle is None:
            raise OSError(f"无法在目标目录创建唯一临时文件：{target.parent}")
        try:
            yield handle
        finally:
            handle._cleanup()
        return

    base_raw, base_resolved = _resolve_base_dir_paths(base_dir)
    handle: NativeCWriteHandle | None = None

    # Preferred: a Unicode target directory that still has an ASCII (relative,
    # absolute, or 8.3 short) path representation.  C++ writes a sibling temp file
    # and commit() atomically renames it onto the real Unicode target.
    parent_c_path = _windows_ascii_existing_path(target.parent, base_resolved)
    if parent_c_path is not None:
        for _ in range(8):
            name = _write_temp_name()
            candidate = target.parent / name
            if _lstat_no_follow(candidate) is not None:
                continue
            handle = NativeCWriteHandle(
                target,
                _join_ascii_child(parent_c_path, name),
                staged_path=candidate,
            )
            break

    # Fallback: write into a pure ASCII temp directory.  Prefer same-volume dirs
    # so commit() can still use a direct atomic os.replace.
    if handle is None:
        for tmp_dir in _ascii_temp_dir_candidates(target, base_raw, base_resolved):
            created_dir = False
            try:
                if _is_symlink_or_reparse_point(tmp_dir):
                    continue
                if not tmp_dir.exists():
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    created_dir = True
                elif not tmp_dir.is_dir():
                    continue
                if created_dir and _is_symlink_or_reparse_point(tmp_dir):
                    _rmdir_if_empty(tmp_dir)
                    continue
                dir_c_path = _windows_ascii_existing_path(tmp_dir, base_resolved)
                if dir_c_path is None:
                    if created_dir:
                        _rmdir_if_empty(tmp_dir)
                    continue
                for _ in range(8):
                    name = _write_temp_name()
                    candidate = tmp_dir / name
                    if _lstat_no_follow(candidate) is not None:
                        continue
                    handle = NativeCWriteHandle(
                        target,
                        _join_ascii_child(dir_c_path, name),
                        staged_path=candidate,
                        temp_dir=tmp_dir,
                        created_temp_dir=created_dir,
                    )
                    break
                if handle is not None:
                    break
                if created_dir:
                    _rmdir_if_empty(tmp_dir)
            except OSError:
                if created_dir:
                    _rmdir_if_empty(tmp_dir)
                continue

    if handle is None:
        mbcs_candidate: Path | None = None
        mbcs_path: bytes | None = None
        for _ in range(8):
            candidate = target.parent / _write_temp_name()
            if _lstat_no_follow(candidate) is not None:
                continue
            encoded = _encode_windows_mbcs_exact(candidate)
            if encoded is None:
                break
            mbcs_candidate = candidate
            mbcs_path = encoded
            break
        if mbcs_candidate is None or mbcs_path is None:
            raise OSError(
                f"无法为原生 C API 构造安全的临时写入路径，已拒绝写入：{target}"
            )
        handle = NativeCWriteHandle(target, mbcs_path, staged_path=mbcs_candidate)

    try:
        yield handle
    finally:
        handle._cleanup()


_MERGED_WRITE_MAX_BYTES = 1024 * 1024  # Coalesce header + payload <= 1 MiB into one write syscall


def write_ipc_frame(
    stream: BinaryIO,
    lock: threading.Lock,
    header: dict[str, Any],
    payload: bytes | bytearray | memoryview = b"",
) -> None:
    """Write a single length-prefixed JSON+binary frame safely under ``lock``."""
    hdr_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(hdr_bytes) > MAX_HEADER_BYTES:
        raise ValueError(f"IPC header exceeds limit ({len(hdr_bytes)} > {MAX_HEADER_BYTES})")
    plen = len(payload)
    if plen > MAX_PAYLOAD_BYTES:
        raise ValueError(f"IPC payload exceeds limit ({plen} > {MAX_PAYLOAD_BYTES})")
    frame_hdr = struct.pack(">I", len(hdr_bytes)) + hdr_bytes + struct.pack(">I", plen)
    if plen == 0:
        with lock:
            stream.write(frame_hdr)
            stream.flush()
        return
    if plen <= _MERGED_WRITE_MAX_BYTES:
        buf = bytearray(len(frame_hdr) + plen)
        buf[: len(frame_hdr)] = frame_hdr
        buf[len(frame_hdr) :] = payload
        with lock:
            stream.write(buf)
            stream.flush()
        return
    with lock:
        stream.write(frame_hdr)
        stream.write(payload)
        stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def read_ipc_frame(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """Read one length-prefixed frame, returning ``None`` cleanly on EOF."""
    len_bytes = _read_exact(stream, 4)
    if not len_bytes:
        return None
    hdr_len = struct.unpack(">I", len_bytes)[0]
    if hdr_len > MAX_HEADER_BYTES:
        raise RuntimeError(f"IPC header too large: {hdr_len}")
    hdr_bytes = _read_exact(stream, hdr_len)
    if len(hdr_bytes) != hdr_len:
        return None
    plen_bytes = _read_exact(stream, 4)
    if len(plen_bytes) != 4:
        return None
    plen = struct.unpack(">I", plen_bytes)[0]
    if plen > MAX_PAYLOAD_BYTES:
        raise RuntimeError(f"IPC payload too large: {plen}")
    payload = _read_exact(stream, plen) if plen > 0 else b""
    if len(payload) != plen:
        return None
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise RuntimeError("IPC header JSON must be an object")
    return hdr, payload


def build_no_http_worker_env(
    dll_dir: Path,
    *,
    private_tmp_dir: Path | None = None,
    backend: str = "cpu",
) -> dict[str, str]:
    """Construct an isolated offline worker environment (no HTTP proxy / no HF network)."""
    env = os.environ.copy()
    path_parts = [str(dll_dir.resolve())]
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    # Ensure child `-m openvts_live.tts.*_native_worker` resolves the active package root
    # (critical in source/worktree runs where openvts_live is not installed in site-packages).
    pkg_parent = str(Path(__file__).resolve().parents[2])
    cur_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
    if pkg_parent not in pp_parts:
        env["PYTHONPATH"] = os.pathsep.join([pkg_parent, *pp_parts])
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(proxy_key, None)
    if private_tmp_dir is not None:
        private_tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_s = str(private_tmp_dir.resolve())
        env["TEMP"] = tmp_s
        env["TMP"] = tmp_s
        env["TMPDIR"] = tmp_s
    be = (backend or "cpu").strip().lower()
    if be == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["GGML_VK_DISABLE"] = "1"
    elif be == "vulkan":
        env.pop("GGML_VK_DISABLE", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif be == "cuda":
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
    elif be == "rocm":
        env.pop("GGML_VK_DISABLE", None)
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
    elif be == "auto":
        env.pop("GGML_VK_DISABLE", None)
        # Do NOT force MIOPEN_FIND_MODE=FAST here under 'auto' so NVIDIA CUDA stays
        # untouched; the worker sets MIOPEN_FIND_MODE=FAST only when AMD ROCm/HIP is detected.
    return env


def terminate_process_tree(proc: subprocess.Popen[Any] | None, *, timeout_sec: float = 5.0) -> None:
    """Terminate a worker subprocess and any descendants cleanly."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_sec)
        return
    except Exception:
        pass
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=max(2.0, timeout_sec),
                check=False,
            )
        else:
            proc.kill()
        proc.wait(timeout=3.0)
    except Exception:
        pass


def float32_pcm_from_bytes(payload: bytes) -> np.ndarray:
    """Decode little-endian float32 mono PCM bytes into a contiguous numpy copy."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    usable = len(payload) - (len(payload) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(payload, dtype="<f4", count=usable // 4).copy()


def is_valid_speakable_text(text: str | None) -> bool:
    """Return True only if ``text`` contains at least one letter or digit."""
    import unicodedata

    raw = str(text or "").strip()
    if not raw:
        return False
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in raw)


def _condense_worker_stderr_lines(lines: list[str], max_lines: int) -> list[str]:
    """Trim bootstrapping noise while keeping the actionable exception tail."""
    cleaned: list[str] = []
    skip_frame_source = False
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            skip_frame_source = False
            continue
        if 'File "<frozen runpy>"' in line:
            skip_frame_source = True
            continue
        if skip_frame_source:
            skip_frame_source = False
            if line.startswith("    ") and not line.lstrip().startswith("File "):
                continue
        cleaned.append(line)

    starts = [
        idx
        for idx, line in enumerate(cleaned)
        if line.strip() == "Traceback (most recent call last):"
    ]
    root_summaries: list[str] = []
    if len(starts) > 1:
        condensed = list(cleaned[: starts[0]])
        for block_idx, start in enumerate(starts):
            end = starts[block_idx + 1] if block_idx + 1 < len(starts) else len(cleaned)
            block = cleaned[start:end]
            if block_idx < len(starts) - 1:
                for line in block:
                    if not line or line[0].isspace():
                        continue
                    stripped = line.strip()
                    if stripped == "Traceback (most recent call last):":
                        continue
                    if stripped.startswith(
                        (
                            "During handling of the above exception",
                            "The above exception was the direct cause",
                        )
                    ):
                        continue
                    root_summaries.append(line)
                    condensed.append(line)
            else:
                condensed.extend(block)
        cleaned = condensed

    deduped: list[str] = []
    for line in cleaned:
        if deduped and line == deduped[-1]:
            continue
        deduped.append(line)
    cleaned = deduped

    if max_lines > 0 and len(cleaned) > max_lines:
        if max_lines == 1:
            return cleaned[-1:]
        prefix = "... (省略较早的重复 Traceback 帧，完整内容见日志)"
        if root_summaries:
            root = root_summaries[0]
            if max_lines == 2:
                if root == cleaned[-1]:
                    return [root]
                return [root, cleaned[-1]]
            tail_budget = max_lines - 2
            tail = cleaned[-tail_budget:]
            if root in tail:
                return [prefix] + cleaned[-(max_lines - 1) :]
            return [prefix, root] + tail
        return [prefix] + cleaned[-(max_lines - 1) :]
    return cleaned


class NativePipeClient:
    """Host-side supervisor for a single resident native TTS worker subprocess."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str],
        cwd: Path | None = None,
        startup_timeout_sec: float = 120.0,
        name: str = "native-tts-worker",
        log_path: Path | None = None,
    ) -> None:
        self.name = name
        self.cmd = list(cmd)
        self.log_path = log_path
        self._in_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=DEFAULT_STDERR_TAIL_LINES)
        self._log_fp: Any | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = log_path.open("ab")

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        self.proc: subprocess.Popen[bytes] = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            bufsize=0,
            creationflags=creationflags,
        )
        self._closed = False
        self._frame_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name=f"{name}-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout,
            name=f"{name}-stdout",
            daemon=True,
        )
        self._stdout_thread.start()

        # Wait for the initial {"type": "ready"} frame with bounded timeout.
        try:
            ready_frame = self.read_frame(timeout=startup_timeout_sec)
        except TimeoutError as exc:
            self.kill()
            raise TimeoutError(
                f"{self.name} 启动超时（>{startup_timeout_sec:.0f}s）；stderr={self.stderr_tail()}"
            ) from exc
        except Exception as exc:
            self.kill()
            raise RuntimeError(
                f"{self.name} 启动读取失败：{exc}；stderr={self.stderr_tail()}"
            ) from exc
        if ready_frame is None:
            if self.proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    self.proc.wait(timeout=1.5)
            self.kill()
            raise RuntimeError(
                f"{self.name} 在 ready 前退出（code={self.proc.poll()}）；stderr={self.stderr_tail()}"
            )
        ready_hdr, _ = ready_frame
        if ready_hdr.get("type") != "ready":
            self.kill()
            raise RuntimeError(
                f"{self.name} 首帧异常：{ready_hdr}；stderr={self.stderr_tail()}"
            )
        self.ready: dict[str, Any] = ready_hdr

    def _drain_stdout(self) -> None:
        stream = self.proc.stdout
        if stream is None:
            self._frame_q.put(("eof", None))
            return
        try:
            while True:
                frame = read_ipc_frame(stream)
                if frame is None:
                    self._frame_q.put(("eof", None))
                    return
                self._frame_q.put(("frame", frame))
        except BaseException as exc:
            if self._closed:
                self._frame_q.put(("eof", None))
            else:
                self._frame_q.put(("error", exc))
        finally:
            if self._closed:
                with contextlib.suppress(Exception):
                    stream.close()

    def _drain_stderr(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                with self._log_lock:
                    if self._log_fp is not None:
                        with contextlib.suppress(Exception):
                            self._log_fp.write(raw_line)
                            self._log_fp.flush()
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass
        finally:
            if self._closed:
                with self._log_lock:
                    log_fp = self._log_fp
                    self._log_fp = None
                    if log_fp is not None:
                        with contextlib.suppress(Exception):
                            log_fp.close()
                with contextlib.suppress(Exception):
                    stream.close()

    def stderr_tail(self, max_lines: int = 20) -> str:
        lines = _condense_worker_stderr_lines(list(self._stderr_tail), max_lines)
        return "\n".join(lines)

    @property
    def pid(self) -> int:
        return int(self.proc.pid)

    def is_alive(self) -> bool:
        return not self._closed and self.proc.poll() is None

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        if not self.is_alive():
            raise RuntimeError(f"{self.name} 进程未运行（code={self.proc.poll()}）")
        assert self.proc.stdin is not None
        try:
            write_ipc_frame(self.proc.stdin, self._in_lock, header, payload)
        except OSError as exc:
            raise RuntimeError(
                f"向 {self.name} 写入匿名管道失败：{exc}；stderr={self.stderr_tail()}"
            ) from exc

    def read_frame(self, timeout: float | None = None) -> tuple[dict[str, Any], bytes] | None:
        """Read the next IPC frame with optional bounded timeout.

        On timeout, terminates the hung worker process cleanly so the caller's lock
        is never permanently deadlocked and raises ``TimeoutError``.
        """
        if timeout is not None and timeout <= 0.0:
            self.kill()
            raise TimeoutError(f"{self.name} 读取响应超时；stderr={self.stderr_tail()}")
        try:
            kind, val = self._frame_q.get(timeout=timeout)
        except queue.Empty as exc:
            self.kill()
            raise TimeoutError(
                f"{self.name} 读取响应超时（>{float(timeout or 0.0):.1f}s）；stderr={self.stderr_tail()}"
            ) from exc
        if kind == "eof":
            return None
        if kind == "error":
            raise val
        return val

    def send_cancel(self, req_id: str) -> None:
        """Best-effort asynchronous cancel sent without blocking on the active request."""
        if not self.is_alive():
            return
        with _silence_pipe_errors():
            self.send({"cmd": "cancel", "req_id": req_id, "ts": time.monotonic()})

    def _join_reader_threads(self) -> None:
        cur = threading.current_thread()
        threads = (
            (getattr(self, "_stdout_thread", None), 0.5),
            (getattr(self, "_stderr_thread", None), 2.0),
        )
        for th, timeout in threads:
            if th is not None and th is not cur and th.is_alive():
                with contextlib.suppress(Exception):
                    th.join(timeout=timeout)

    def _cleanup_after_process_exit(self) -> None:
        if self.proc.poll() is None:
            terminate_process_tree(self.proc, timeout_sec=3.0)
        stdin = self.proc.stdin
        if stdin is not None:
            with contextlib.suppress(Exception):
                stdin.close()
        self._frame_q.put(("eof", None))
        self._join_reader_threads()

        stdout_thread = getattr(self, "_stdout_thread", None)
        stdout = self.proc.stdout
        if stdout is not None and (stdout_thread is None or not stdout_thread.is_alive()):
            with contextlib.suppress(Exception):
                stdout.close()

        stderr_thread = getattr(self, "_stderr_thread", None)
        stderr = self.proc.stderr
        if stderr is not None and (stderr_thread is None or not stderr_thread.is_alive()):
            with contextlib.suppress(Exception):
                stderr.close()

        with self._log_lock:
            log_fp = self._log_fp
            self._log_fp = None
            if log_fp is not None:
                with contextlib.suppress(Exception):
                    log_fp.close()

    def close(self, *, graceful_timeout_sec: float = 5.0) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self.proc.poll() is None and self.proc.stdin is not None:
                    with _silence_pipe_errors():
                        write_ipc_frame(self.proc.stdin, self._in_lock, {"cmd": "shutdown"})
                    try:
                        self.proc.wait(timeout=graceful_timeout_sec)
                    except subprocess.TimeoutExpired:
                        terminate_process_tree(self.proc, timeout_sec=3.0)
            finally:
                self._cleanup_after_process_exit()

    def kill(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                terminate_process_tree(self.proc, timeout_sec=3.0)
            finally:
                self._cleanup_after_process_exit()


class _silence_pipe_errors:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return exc_type is not None and issubclass(exc_type, (BrokenPipeError, OSError, RuntimeError))
