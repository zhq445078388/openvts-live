"""Persistent HTTP Range resumable downloader shared by voice asset managers.

Reuses ``model_downloader``'s Content-Range parser and redirect SSRF guard without
modifying shared ``model_downloader.py``. Preserves ``.part`` and ``.part.state.json``
files on cancellation, transient network failures, disk-full errors, or process
restarts so large downloads (CosyVoice3 ~0.9 GB, IndexTTS 2.5 ~3.5 GB) resume safely.

Safety invariants:
- Corrupt payloads (SHA-256 mismatch, size mismatch, HTML/LFS error page) delete the
  partial files before retrying or failing so poisoned bytes are never reused.
- Cross-mirror resume reuses partial bytes only when the artifact's pinned SHA-256
  and expected size match the saved state; changing source version/hash/size discards
  stale partial bytes automatically.
- Same-URL resume checks ``ETag`` / ``Last-Modified`` when no SHA-256 pin exists.
- Disk space is checked before downloading remaining bytes (preserving ``.part`` on
  insufficient space).
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import time
import uuid
from collections.abc import Callable, MutableMapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from openvts_live.storage._io_utils import (
    atomic_write_json as _io_atomic_write_json,
)
from openvts_live.storage._io_utils import (
    replace_with_retry as _replace_with_retry,
)
from openvts_live.storage._io_utils import (
    sha256_file as _io_sha256_file,
)
from openvts_live.storage.download_sources import (
    PROBING_STAGE_TITLE_ZH,
    STAGE_PROBING,
    install_http_log_redaction_filter,
    redact_source_url,
)
from openvts_live.storage.model_downloader import (
    _parse_content_range,
    _validate_response_redirect,
)
from openvts_live.storage.source_speedtest import (
    SpeedtestCancelled,
    race_and_rank_sources,
    record_source_failure,
)
from openvts_live.storage.storage_policy import StorageError, ensure_storage_ready

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_STATE_SCHEMA_VERSION = 1
_CHUNK_BYTES = 1024 * 1024
_DEFAULT_READ_SIZE = 512 * 1024
_EMIT_INTERVAL_SEC = 0.15
_MIN_FREE_RESERVE_BYTES = 32 * 1024 * 1024
_STATE_FLUSH_BYTES = 16 * 1024 * 1024
_STATE_FLUSH_INTERVAL_SEC = 1.5


class ResumableDownloadError(RuntimeError):
    """Base error raised by the persistent Range resumable downloader."""

    def __init__(self, message: str, *, code: str = "download_failed") -> None:
        super().__init__(message)
        self.code = code


class ResumableDownloadCancelled(ResumableDownloadError):
    """Raised when cancellation is requested; partial files are preserved for resume."""

    def __init__(self, message: str = "已取消下载，已保留续传进度。") -> None:
        super().__init__(message, code="cancelled")


class ResumableDownloadCorruptError(ResumableDownloadError):
    """Raised when downloaded bytes fail integrity checks; partial files are discarded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="corrupt")


class ResumableDownloadSpaceError(ResumableDownloadError):
    """Raised when target volume lacks free space; partial files are preserved."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="insufficient_space")


ProgressHook = Callable[[str, int, int, str], None]


def partial_file_path(dest_path: Path) -> Path:
    return dest_path.with_name(dest_path.name + ".part")


def state_file_path(dest_path: Path) -> Path:
    return dest_path.with_name(dest_path.name + ".part.state.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _io_atomic_write_json(path, payload)


def _read_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def cleanup_partial_files(dest_path: Path) -> None:
    """Remove partial download and resume state files (never touches final ``dest_path``)."""
    for target in (partial_file_path(dest_path), state_file_path(dest_path)):
        with contextlib.suppress(OSError):
            target.unlink(missing_ok=True)


def _discard_active_partial(dest_path: Path, alt_staging_path: Path | None) -> None:
    """Discard only the working partial; keep an unmatching original breakpoint intact."""
    if alt_staging_path is not None:
        with contextlib.suppress(OSError):
            alt_staging_path.unlink(missing_ok=True)
        return
    cleanup_partial_files(dest_path)


def inspect_resumable_cache(downloads_dir: str | Path) -> dict[str, Any]:
    """Return summary of completed/partial cached files under a ``.downloads`` folder."""
    root = Path(downloads_dir)
    if not root.is_dir():
        return {"partial_bytes": 0, "partial_files": [], "completed_files": []}
    partial_bytes = 0
    partial_files: list[str] = []
    completed_files: list[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        if name.endswith(".part"):
            with contextlib.suppress(OSError):
                sz = entry.stat().st_size
                if sz > 0:
                    partial_bytes += sz
                    partial_files.append(name[: -len(".part")])
        elif name.endswith(".part.state.json") or name.endswith(".tmp"):
            continue
        else:
            with contextlib.suppress(OSError):
                if entry.stat().st_size > 0:
                    completed_files.append(name)
    return {
        "partial_bytes": partial_bytes,
        "partial_files": partial_files,
        "completed_files": completed_files,
    }


def _sha256_file(path: Path, cancel_event: threading.Event | None = None) -> str:
    return _io_sha256_file(
        path,
        chunk_bytes=_CHUNK_BYTES,
        cancel_event=cancel_event,
        cancel_error_cls=ResumableDownloadCancelled,
        cancel_message="已取消校验，已保留已下载进度。",
    )


def _verify_artifact(
    path: Path,
    *,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool,
    require_sha256: bool,
    cancel_event: threading.Event | None,
) -> tuple[int, str]:
    if not path.is_file():
        raise ResumableDownloadCorruptError(f"文件不存在：{path.name}")
    actual_size = path.stat().st_size
    if actual_size <= 0:
        raise ResumableDownloadCorruptError(f"下载的文件为空：{path.name}")
    if expected_size is not None and expected_size > 0 and actual_size != int(expected_size):
        raise ResumableDownloadCorruptError(
            f"文件大小不一致（{path.name}）：期望 {expected_size} B，实际 {actual_size} B。"
        )
    expected_clean = str(expected_sha256 or "").strip().lower()
    if expected_clean and not _HEX64_RE.fullmatch(expected_clean):
        raise ResumableDownloadCorruptError(f"配置的 SHA-256 格式无效：{path.name}")
    if require_sha256 and verify_hashes and not expected_clean:
        raise ResumableDownloadError(
            f"自定义源缺少对应的 SHA-256 校验值：{path.name}。",
            code="missing_sha256",
        )
    if cancel_event is not None and cancel_event.is_set():
        raise ResumableDownloadCancelled("已取消校验，已保留已下载进度。")
    if not verify_hashes and not expected_clean:
        return actual_size, ""
    actual_sha = _sha256_file(path, cancel_event=cancel_event)
    if expected_clean and actual_sha != expected_clean:
        raise ResumableDownloadCorruptError(
            f"文件 SHA-256 校验失败（{path.name}）：期望 {expected_clean[:12]}…，"
            f"实际 {actual_sha[:12]}…。"
        )
    return actual_size, actual_sha


def _looks_like_html_or_lfs_error(path: Path, *, expected_name: str) -> bool:
    low_name = expected_name.lower()
    if low_name.endswith((".html", ".htm", ".txt", ".json", ".xml")):
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(256).lstrip().lower()
    except OSError:
        return False
    return head.startswith((b"<!doctype html", b"<html", b"version https://git-lfs"))


def _state_compatible_for_resume(
    state: dict[str, Any] | None,
    *,
    url: str,
    expected_size: int | None,
    expected_sha256: str,
) -> bool:
    if not state:
        return False
    saved_sha = str(state.get("expected_sha256") or "").strip().lower()
    cur_sha = str(expected_sha256 or "").strip().lower()
    saved_size = int(state.get("expected_size") or 0)
    cur_size = int(expected_size or 0)
    if saved_sha != cur_sha:
        return False
    if saved_size != cur_size:
        return False
    if cur_sha and _HEX64_RE.fullmatch(cur_sha) and cur_size > 0:
        # Pinned immutable artifact: safe to resume across mirror switches.
        return True
    # Without a pinned SHA-256 + size, only resume from the exact same URL.
    return str(state.get("source_url") or "") == str(url)


def _check_disk_space(
    dest_dir: Path,
    *,
    required_bytes: int,
    purpose: str,
    reserve_bytes: int = _MIN_FREE_RESERVE_BYTES,
) -> None:
    if required_bytes <= 0:
        return
    try:
        ensure_storage_ready(
            dest_dir,
            required_bytes,
            purpose=purpose,
            reserve_bytes=reserve_bytes,
        )
    except StorageError as exc:
        raise ResumableDownloadSpaceError(str(exc)) from exc


def _check_redirect_safety(
    response: httpx.Response,
    *,
    allow_insecure_http: bool,
) -> None:
    if not response.has_redirect_location:
        return
    location = response.headers.get("location", "")
    request = getattr(response, "request", None)
    base_url = str(request.url) if request is not None else ""
    if allow_insecure_http:
        from urllib.parse import urljoin

        target = urljoin(base_url, str(location or "").strip())
        parsed = urlsplit(target)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ResumableDownloadError("下载地址尝试跳转到不支持的协议，已拒绝。")
        if parsed.username is not None or parsed.password is not None:
            raise ResumableDownloadError("下载地址包含凭据，已拒绝。")
        return
    _validate_response_redirect(response)


def _validate_final_url(url: str, *, allow_insecure_http: bool) -> None:
    parsed = urlsplit(str(url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise ResumableDownloadError(f"不支持的响应协议：{redact_source_url(url)}")
    if scheme == "http" and not allow_insecure_http:
        raise ResumableDownloadError(
            f"检测到 HTTP 降级跳转，已拒绝：{redact_source_url(url)}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ResumableDownloadError(f"响应地址包含凭据，已拒绝：{redact_source_url(url)}")


def _write_resume_state(
    state_path: Path,
    *,
    url: str,
    expected_size: int | None,
    expected_sha256: str,
    total_size: int,
    downloaded_bytes: int,
    etag: str,
    last_modified: str,
) -> None:
    _atomic_write_json(
        state_path,
        {
            "schema_version": _STATE_SCHEMA_VERSION,
            "source_url": str(url),
            "expected_size": int(expected_size or 0),
            "expected_sha256": str(expected_sha256 or "").strip().lower(),
            "total_size": int(total_size or 0),
            "downloaded_bytes": int(max(0, downloaded_bytes)),
            "etag": str(etag or ""),
            "last_modified": str(last_modified or ""),
            "updated_at": time.time(),
        },
    )


def _build_client(
    *,
    timeout: float,
    allow_insecure_http: bool,
    client_factory: Callable[[], httpx.Client] | None,
) -> httpx.Client:
    if client_factory is not None:
        return client_factory()
    hooks: dict[str, list[Callable[..., Any]]] = {}
    if allow_insecure_http:
        hooks["response"] = [
            lambda resp: _check_redirect_safety(resp, allow_insecure_http=True)
        ]
    else:
        hooks["response"] = [_validate_response_redirect]
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(timeout, connect=min(30.0, timeout)),
        event_hooks=hooks,
    )


def download_file_resumable(
    urls: Sequence[str],
    dest_path: Path,
    *,
    label: str,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool = True,
    require_sha256: bool = False,
    allow_insecure_http: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressHook | None = None,
    timeout: float = 60.0,
    client_factory: Callable[[], httpx.Client] | None = None,
    extra_space_bytes: int = 0,
    reserve_space_bytes: int = _MIN_FREE_RESERVE_BYTES,
    validate_file: Callable[[Path], None] | None = None,
    probe_progress_callback: Callable[[dict[str, Any]], None] | None = None,
    session_cache: MutableMapping[str, Any] | None = None,
    speedtest_cache_key: str = "",
    preferred_urls: Sequence[str] | None = None,
    speedtest_connect_timeout: float = 3.0,
    speedtest_read_timeout: float = 4.5,
    speedtest_total_timeout: float = 7.0,
    speedtest_sample_bytes: int = 128 * 1024,
) -> tuple[str, int, str]:
    """Download ``urls`` to ``dest_path`` with persistent Range resume & integrity checks.

    Returns ``(redacted_source_url, size_bytes, sha256_hex)``.

    Behavior guarantees:
    - If ``dest_path`` already exists and passes size/SHA-256/custom validation, reuses
      it immediately (enables seamless resume across multi-file installs).
    - On cancel: keeps ``.part`` + ``.part.state.json`` and raises ``ResumableDownloadCancelled``.
    - On insufficient disk space: keeps ``.part`` + state and raises ``ResumableDownloadSpaceError``.
    - On corrupt payload (wrong size/SHA-256/HTML/bad header): removes ``.part`` + state
      before trying the next candidate URL or failing.
    - On network/HTTP errors: keeps ``.part`` + state and tries the next candidate URL.
    """
    install_http_log_redaction_filter()
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = partial_file_path(dest_path)
    state_path = state_file_path(dest_path)
    pinned_total = int(expected_size) if expected_size is not None and int(expected_size) > 0 else None
    expected_sha_clean = str(expected_sha256 or "").strip().lower()

    if cancel_event is not None and cancel_event.is_set():
        raise ResumableDownloadCancelled()

    # Fast-path: reuse already-completed verified artifact in persistent cache.
    if dest_path.is_file():
        try:
            actual_sz, actual_sha = _verify_artifact(
                dest_path,
                expected_size=pinned_total,
                expected_sha256=expected_sha_clean,
                verify_hashes=verify_hashes,
                require_sha256=require_sha256,
                cancel_event=cancel_event,
            )
            if _looks_like_html_or_lfs_error(dest_path, expected_name=dest_path.name):
                raise ResumableDownloadCorruptError(f"缓存文件疑似错误页面：{dest_path.name}")
            if validate_file is not None:
                validate_file(dest_path)
            cleanup_partial_files(dest_path)
            if progress_callback is not None:
                progress_callback(label, actual_sz, actual_sz, "已复用缓存")
            return "cache:verified", actual_sz, actual_sha
        except ResumableDownloadCancelled:
            raise
        except ResumableDownloadCorruptError:
            with contextlib.suppress(OSError):
                dest_path.unlink(missing_ok=True)
        except OSError:
            pass
        except Exception:
            with contextlib.suppress(OSError):
                dest_path.unlink(missing_ok=True)

    url_list: list[str] = []
    for candidate in urls:
        value = str(candidate).strip()
        if value and value not in url_list:
            url_list.append(value)
    if not url_list:
        raise ResumableDownloadError(f"下载 {label} 失败：未配置可用来源。")

    # Pre-check disk space accounting for any compatible partial file already on disk.
    existing_for_space = part_path.stat().st_size if part_path.is_file() else 0
    if pinned_total is not None:
        state_preview = _read_state(state_path)
        compatible_any = any(
            _state_compatible_for_resume(
                state_preview,
                url=u,
                expected_size=pinned_total,
                expected_sha256=expected_sha_clean,
            )
            for u in url_list
        )
        reusable = min(existing_for_space, pinned_total) if compatible_any else 0
        remaining_needed = max(0, pinned_total - reusable) + max(0, int(extra_space_bytes))
        _check_disk_space(
            dest_path.parent,
            required_bytes=remaining_needed,
            purpose=f"下载 {label}",
            reserve_bytes=reserve_space_bytes,
        )

    def _emit_probe_progress(event: dict[str, Any]) -> None:
        if probe_progress_callback is not None:
            with contextlib.suppress(Exception):
                probe_progress_callback(event)
        if progress_callback is None:
            return
        event_name = str(event.get("event") or "")
        if event_name not in ("start", "source_done", "complete"):
            return
        done = int(event.get("done") or 0)
        total = int(event.get("total") or 0)
        message = str(event.get("message_zh") or "")
        if event_name == "start" and not message:
            message = PROBING_STAGE_TITLE_ZH
        with contextlib.suppress(Exception):
            progress_callback(STAGE_PROBING, done, total, message)

    cross_mirror_safe = bool(
        pinned_total
        and expected_sha_clean
        and _HEX64_RE.fullmatch(expected_sha_clean) is not None
    )
    resume_preferred: list[str] = []
    if part_path.is_file() and part_path.stat().st_size > 0:
        preview_state = _read_state(state_path)
        if preview_state is not None and not cross_mirror_safe:
            saved_url = str(preview_state.get("source_url") or "").strip()
            if saved_url in url_list:
                resume_preferred.append(saved_url)

    effective_cache_key = str(speedtest_cache_key or "").strip()
    if len(url_list) >= 2:
        try:
            summary = race_and_rank_sources(
                url_list,
                preferred_urls=tuple(preferred_urls or ()) or None,
                cancel_event=cancel_event,
                allow_insecure_http=allow_insecure_http,
                connect_timeout=speedtest_connect_timeout,
                read_timeout=speedtest_read_timeout,
                total_timeout=speedtest_total_timeout,
                sample_bytes=speedtest_sample_bytes,
                session_cache=session_cache,
                cache_key=speedtest_cache_key or None,
                progress_callback=_emit_probe_progress,
                client_factory=client_factory,
            )
            effective_cache_key = summary.effective_cache_key or effective_cache_key
            if summary.ordered_urls:
                ordered = list(summary.ordered_urls)
                if resume_preferred:
                    exact_resume = [item for item in resume_preferred if item in url_list]
                    ordered = exact_resume + [item for item in ordered if item not in exact_resume]
                for candidate in url_list:
                    if candidate not in ordered:
                        ordered.append(candidate)
                url_list = ordered
        except SpeedtestCancelled as exc:
            raise ResumableDownloadCancelled("已取消测速下载源。") from exc

    last_err: Exception | None = None
    attempt_errors: list[str] = []
    all_corrupt = True
    shared_client = (
        _build_client(
            timeout=timeout,
            allow_insecure_http=allow_insecure_http,
            client_factory=None,
        )
        if client_factory is None
        else None
    )

    try:
        for url in url_list:
            if cancel_event is not None and cancel_event.is_set():
                raise ResumableDownloadCancelled()

            redacted = redact_source_url(url)
            state = _read_state(state_path)
            defer_cleanup = False
            if not _state_compatible_for_resume(
                state,
                url=url,
                expected_size=pinned_total,
                expected_sha256=expected_sha_clean,
            ):
                saved_url = str(state.get("source_url") or "").strip() if state else ""
                existing_partial_bytes = part_path.stat().st_size if part_path.is_file() else 0
                if (
                    not cross_mirror_safe
                    and state is not None
                    and existing_partial_bytes > 0
                    and saved_url != url
                ):
                    # Unpinned partial belongs to another exact URL. Keep both its
                    # bytes and resume state untouched while this replacement source
                    # downloads into an isolated staging file.
                    defer_cleanup = True
                elif part_path.exists() or state_path.exists():
                    cleanup_partial_files(dest_path)
                state = None

            alt_staging_path = (
                dest_path.with_name(f"{dest_path.name}.part.alt.{uuid.uuid4().hex}")
                if defer_cleanup
                else None
            )
            working_part_path = alt_staging_path or part_path
            try:
                for restart_attempt in range(2):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ResumableDownloadCancelled()

                    existing = (
                        0
                        if alt_staging_path is not None
                        else (part_path.stat().st_size if part_path.is_file() else 0)
                    )
                    if pinned_total is not None and existing > pinned_total:
                        _discard_active_partial(dest_path, alt_staging_path)
                        existing = 0
                        state = None

                    headers: dict[str, str] = {}
                    if existing > 0:
                        headers["Range"] = f"bytes={existing}-"
                        if not expected_sha_clean and state:
                            if_range = str(state.get("etag") or state.get("last_modified") or "").strip()
                            if if_range:
                                headers["If-Range"] = if_range

                    cm = (
                        contextlib.nullcontext(shared_client)
                        if shared_client is not None
                        else _build_client(
                            timeout=timeout,
                            allow_insecure_http=allow_insecure_http,
                            client_factory=client_factory,
                        )
                    )
                    need_restart = False
                    skip_stream = False
                    with cm as client, client.stream("GET", url, headers=headers) as resp:
                        _validate_final_url(str(resp.url), allow_insecure_http=allow_insecure_http)

                        if resp.status_code == 416 and existing > 0:
                            parsed_416 = _parse_content_range(resp.headers.get("content-range"))
                            total_416 = parsed_416[2] if parsed_416 is not None else -1
                            if (pinned_total is not None and existing == pinned_total) or (
                                total_416 > 0 and existing == total_416
                            ):
                                skip_stream = True
                            elif restart_attempt == 0:
                                cleanup_partial_files(dest_path)
                                state = None
                                need_restart = True
                            else:
                                raise ResumableDownloadError(
                                    f"服务器返回 HTTP 416（Range 无效），已中止 {label}。"
                                )
                        elif resp.status_code == 206:
                            parsed_cr = _parse_content_range(resp.headers.get("content-range"))
                            if parsed_cr is None:
                                if restart_attempt == 0:
                                    if not defer_cleanup:
                                        cleanup_partial_files(dest_path)
                                    state = None
                                    need_restart = True
                                else:
                                    raise ResumableDownloadError(
                                        f"服务器返回了缺少 Content-Range 的 HTTP 206（{label}）。"
                                    )
                            else:
                                cr_start, cr_end, cr_total = parsed_cr
                                if cr_start != existing or cr_end < cr_start:
                                    if restart_attempt == 0:
                                        if not defer_cleanup:
                                            cleanup_partial_files(dest_path)
                                        state = None
                                        need_restart = True
                                    else:
                                        raise ResumableDownloadError(
                                            f"服务器返回了错位的分段范围 {cr_start}-{cr_end}（期望起点 {existing}）。"
                                        )
                                if (
                                    not need_restart
                                    and pinned_total is not None
                                    and cr_total > 0
                                    and cr_total != pinned_total
                                ):
                                    if not defer_cleanup:
                                        cleanup_partial_files(dest_path)
                                    state = None
                                    raise ResumableDownloadCorruptError(
                                        f"远端文件大小不匹配（{label}）：期望 {pinned_total} B，实际 {cr_total} B。"
                                    )
                                if not need_restart:
                                    total = (
                                        pinned_total
                                        if pinned_total is not None
                                        else (cr_total if cr_total > 0 else 0)
                                    )
                                    resp_etag = str(resp.headers.get("etag") or "").strip()
                                    resp_lm = str(resp.headers.get("last-modified") or "").strip()
                                    # Guard against upstream file mutation when no SHA-256 is pinned.
                                    if (
                                        not expected_sha_clean
                                        and state
                                        and existing > 0
                                        and (
                                            (state.get("etag") and resp_etag and state["etag"] != resp_etag)
                                            or (
                                                not resp_etag
                                                and state.get("last_modified")
                                                and resp_lm
                                                and state["last_modified"] != resp_lm
                                            )
                                        )
                                    ):
                                        if restart_attempt == 0:
                                            if not defer_cleanup:
                                                cleanup_partial_files(dest_path)
                                            state = None
                                            need_restart = True
                                        else:
                                            raise ResumableDownloadCorruptError(
                                                f"远端文件已更新（ETag/Last-Modified 变化），请重新下载 {label}。"
                                            )
                        elif resp.status_code == 200:
                            cl_header = resp.headers.get("content-length")
                            resp_len = int(cl_header) if cl_header and cl_header.isdigit() else 0
                            if pinned_total is not None and resp_len > 0 and resp_len != pinned_total:
                                _discard_active_partial(dest_path, alt_staging_path)
                                state = None
                                raise ResumableDownloadCorruptError(
                                    f"远端文件大小不匹配（{label}）：期望 {pinned_total} B，实际 {resp_len} B。"
                                )
                            total = pinned_total if pinned_total is not None else resp_len
                            resp_etag = str(resp.headers.get("etag") or "").strip()
                            resp_lm = str(resp.headers.get("last-modified") or "").strip()
                            # Server ignored Range header (or fresh download): overwrite from byte 0.
                            existing = 0
                        else:
                            raise ResumableDownloadError(
                                f"服务器返回 HTTP {resp.status_code}（{label}）。"
                            )

                        if need_restart:
                            continue

                        if not skip_stream:
                            ct = str(resp.headers.get("content-type") or "").strip().lower()
                            if ct.startswith("text/html") and not dest_path.name.lower().endswith(
                                (".html", ".htm")
                            ):
                                _discard_active_partial(dest_path, alt_staging_path)
                                raise ResumableDownloadCorruptError(
                                    f"下载源返回了 HTML 页面而非模型文件（{label}）。"
                                )

                            # Check disk space again if total was previously unknown.
                            if pinned_total is None and total > 0:
                                rem = max(0, total - existing) + max(0, int(extra_space_bytes))
                                _check_disk_space(
                                    dest_path.parent,
                                    required_bytes=rem,
                                    purpose=f"下载 {label}",
                                    reserve_bytes=reserve_space_bytes,
                                )

                            mode = "ab" if existing > 0 else "wb"
                            received = existing
                            last_emit = 0.0
                            last_state_flush = received
                            last_state_flush_at = time.monotonic()
                            if alt_staging_path is None:
                                _write_resume_state(
                                    state_path,
                                    url=url,
                                    expected_size=pinned_total,
                                    expected_sha256=expected_sha_clean,
                                    total_size=total,
                                    downloaded_bytes=received,
                                    etag=resp_etag,
                                    last_modified=resp_lm,
                                )
                            if progress_callback is not None:
                                progress_callback(label, received, total, redacted)
                            try:
                                with working_part_path.open(mode) as out_f:
                                    for chunk in resp.iter_bytes(_DEFAULT_READ_SIZE):
                                        if chunk:
                                            out_f.write(chunk)
                                            received += len(chunk)
                                        if cancel_event is not None and cancel_event.is_set():
                                            out_f.flush()
                                            if alt_staging_path is None:
                                                _write_resume_state(
                                                    state_path,
                                                    url=url,
                                                    expected_size=pinned_total,
                                                    expected_sha256=expected_sha_clean,
                                                    total_size=total,
                                                    downloaded_bytes=received,
                                                    etag=resp_etag,
                                                    last_modified=resp_lm,
                                                )
                                            raise ResumableDownloadCancelled()
                                        if not chunk:
                                            continue
                                        now = time.monotonic()
                                        if (
                                            received - last_state_flush >= _STATE_FLUSH_BYTES
                                            or now - last_state_flush_at >= _STATE_FLUSH_INTERVAL_SEC
                                        ):
                                            out_f.flush()
                                            last_state_flush = received
                                            last_state_flush_at = now
                                            if alt_staging_path is None:
                                                _write_resume_state(
                                                    state_path,
                                                    url=url,
                                                    expected_size=pinned_total,
                                                    expected_sha256=expected_sha_clean,
                                                    total_size=total,
                                                    downloaded_bytes=received,
                                                    etag=resp_etag,
                                                    last_modified=resp_lm,
                                                )
                                        if progress_callback is not None and (
                                            now - last_emit >= _EMIT_INTERVAL_SEC
                                        ):
                                            last_emit = now
                                            progress_callback(label, received, total, redacted)
                                    out_f.flush()
                            except ResumableDownloadCancelled:
                                raise
                            except OSError as exc:
                                # Persist progress before surfacing disk-full or I/O error.
                                with contextlib.suppress(OSError):
                                    if alt_staging_path is None:
                                        _write_resume_state(
                                            state_path,
                                            url=url,
                                            expected_size=pinned_total,
                                            expected_sha256=expected_sha_clean,
                                            total_size=total,
                                            downloaded_bytes=received,
                                            etag=resp_etag,
                                            last_modified=resp_lm,
                                        )
                                if getattr(exc, "errno", None) == 28 or "space" in str(exc).lower():
                                    raise ResumableDownloadSpaceError(
                                        f"磁盘空间不足，无法继续下载 {label}（已保留续传进度）。"
                                    ) from exc
                                raise
                            except Exception:
                                with contextlib.suppress(OSError):
                                    if alt_staging_path is None:
                                        _write_resume_state(
                                            state_path,
                                            url=url,
                                            expected_size=pinned_total,
                                            expected_sha256=expected_sha_clean,
                                            total_size=total,
                                            downloaded_bytes=received,
                                            etag=resp_etag,
                                            last_modified=resp_lm,
                                        )
                                raise

                            if progress_callback is not None:
                                progress_callback(label, received, total, redacted)
                            if cancel_event is not None and cancel_event.is_set():
                                _write_resume_state(
                                    state_path,
                                    url=url,
                                    expected_size=pinned_total,
                                    expected_sha256=expected_sha_clean,
                                    total_size=total,
                                    downloaded_bytes=received,
                                    etag=resp_etag,
                                    last_modified=resp_lm,
                                )
                                raise ResumableDownloadCancelled(
                                    f"已取消下载 {label}，已保留续传进度。"
                                )

                            # Guard against prematurely truncated streams while keeping .part for resume.
                            if total > 0 and received < total:
                                raise ResumableDownloadError(
                                    f"连接提前中断（{label}）：已接收 {received} / {total} B，已保留续传进度。"
                                )

                    # Stream completed (or 416 already matched full size): verify integrity.
                    if _looks_like_html_or_lfs_error(
                        working_part_path, expected_name=dest_path.name
                    ):
                        _discard_active_partial(dest_path, alt_staging_path)
                        raise ResumableDownloadCorruptError(
                            f"下载内容疑似 HTML 错误页或 LFS 指针文本（{label}），已清除损坏缓存。"
                        )
                    try:
                        actual_size, actual_sha = _verify_artifact(
                            working_part_path,
                            expected_size=pinned_total,
                            expected_sha256=expected_sha_clean,
                            verify_hashes=verify_hashes,
                            require_sha256=require_sha256,
                            cancel_event=cancel_event,
                        )
                        if validate_file is not None:
                            validate_file(working_part_path)
                    except ResumableDownloadCancelled:
                        raise
                    except Exception as exc:
                        # Corrupt payload: delete partial bytes so next source/retry starts clean!
                        _discard_active_partial(dest_path, alt_staging_path)
                        if isinstance(exc, ResumableDownloadCorruptError):
                            raise
                        raise ResumableDownloadCorruptError(str(exc)) from exc

                    if cancel_event is not None and cancel_event.is_set():
                        raise ResumableDownloadCancelled(
                            f"已取消下载 {label}，已保留续传进度。"
                        )
                    if alt_staging_path is not None:
                        _replace_with_retry(alt_staging_path, dest_path)
                        cleanup_partial_files(dest_path)
                    else:
                        _replace_with_retry(part_path, dest_path)
                        with contextlib.suppress(OSError):
                            state_path.unlink(missing_ok=True)
                    return redacted, actual_size, actual_sha

            except ResumableDownloadCancelled:
                raise
            except ResumableDownloadSpaceError:
                raise
            except Exception as exc:
                last_err = exc
                if not isinstance(exc, ResumableDownloadCorruptError):
                    all_corrupt = False
                attempt_errors.append(f"{redacted}: {exc}")
                record_source_failure(session_cache, effective_cache_key or None, url)
                continue
            finally:
                if alt_staging_path is not None:
                    with contextlib.suppress(OSError):
                        alt_staging_path.unlink(missing_ok=True)

    finally:
        if shared_client is not None:
            with contextlib.suppress(Exception):
                shared_client.close()
    summary = "；".join(attempt_errors) if attempt_errors else str(last_err or "所有来源均不可用")
    if attempt_errors and all_corrupt:
        raise ResumableDownloadCorruptError(f"下载 {label} 失败：{summary}")
    raise ResumableDownloadError(f"下载 {label} 失败：{summary}")


__all__ = [
    "ResumableDownloadCancelled",
    "ResumableDownloadCorruptError",
    "ResumableDownloadError",
    "ResumableDownloadSpaceError",
    "cleanup_partial_files",
    "download_file_resumable",
    "inspect_resumable_cache",
    "partial_file_path",
    "state_file_path",
]
