"""Resumable, integrity-verified installer for GPT-SoVITS v2ProPlus (low CPU / medium GPU).

Pure-Python (zero PySide6, zero host ``torch`` import) installer that prepares
``<runtime_dir>/gpt_sovits_v2proplus/`` for blank first-install users:

1. **Reuse-first verification**: re-verifies any existing weights, lean source,
   and isolated Python environment before downloading or mutating anything.
2. **Weights download**: fetches the 6 pinned ``lj1995/GPT-SoVITS`` files
   (4 core checkpoints + 2 BERT JSONs) using ``model_downloader``'s Range resume
   & parallel chunk primitives, preserving ``.part`` / ``.part.state.json`` on
   cancellation or transient failure, failing over across configured mirrors,
   and enforcing exact byte-size + SHA-256 verification before atomic commit.
3. **Lean source acquisition**: acquires the verified 42-file lean inference
   subset from pinned commit ``bilibili/GPT-SoVITS@6d51ffceafbf240145619af4c92408a6e54b7924``
   with strict Zip-Slip, symlink/hardlink, and zip-bomb guards and atomic
   backup/rollback swap. Never fabricates an archive SHA-256 when upstream
   GitHub archive hashes are unpinned; records actual archive + per-file hashes.
4. **Isolated Python & hardware probe**: probes the target isolated interpreter
   (never host ``torch``) with real operator tests (CPU / CUDA / ROCm), reports
   explicit CPU fallback guidance when GPU is unsupported, and installs missing
   dependencies into an isolated private environment with PyPI mirror failover.
5. **Concurrency & atomicity**: guarded by an in-process + on-disk lockfile;
   failure or cancellation never damages existing valid assets and never writes
   a fake ``.gpt_sovits_ready.json`` stamp.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import subprocess
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import httpx

from openvts_live.storage._io_utils import (
    sha256_file as _io_sha256_file,
)
from openvts_live.storage.download_sources import (
    PROBING_STAGE_TITLE_ZH,
    STAGE_PROBING,
    DownloadSourceSelection,
    install_http_log_redaction_filter,
    redact_source_url,
    select_pypi_indexes,
)
from openvts_live.storage.gpt_sovits_assets import (
    DEFAULT_GITHUB_MIRROR_PREFIX,
    DEFAULT_GPT_SOVITS_FILES,
    GPT_SOVITS_CODE_SUBDIR,
    GPT_SOVITS_CODE_UPSTREAM_COMMIT,
    GPT_SOVITS_PYDEPS_SUBDIR,
    GPT_SOVITS_READY_STAMP_NAME,
    GPT_SOVITS_WEIGHTS_SUBDIR,
    PINNED_LEAN_CODE_FILES,
    REQUIRED_GPT_SOVITS_PYTHON_MODULES,
    REQUIRED_LEAN_CODE_FILES,
    GptSovitsFileSpec,
    GptSovitsSourceConfig,
    gpt_sovits_root_dir,
    gpt_sovits_runtime_status,
    gpt_sovits_weights_dir,
    is_strict_private_python_env,
    normalize_gpt_sovits_mirror_mode,
    probe_gpt_sovits_python_runtime,
    resolve_gpt_sovits_code_dir,
    resolve_gpt_sovits_pydeps_dir,
    resolve_gpt_sovits_python_exe,
    sha256_file,
    verify_gpt_sovits_weights,
    verify_lean_code_dir,
    verify_lean_code_manifest,
    write_gpt_sovits_ready_stamp,
)
from openvts_live.storage.model_downloader import (
    MAX_DOWNLOAD_WORKERS,
    MIN_PARALLEL_BYTES,
    ModelDownloadCancelled,
    ModelDownloadError,
    _download_parallel_ranges,
    _download_sequential,
    _probe_remote_file,
    _validate_relative_path,
    _validate_response_redirect,
)
from openvts_live.storage.source_speedtest import (
    SpeedtestCancelled,
    probe_client_factory_for_client,
    race_and_rank_sources,
    record_source_failure,
)
from openvts_live.storage.storage_policy import find_reparse_ancestor

GPT_SOVITS_INSTALL_LOCK_NAME = ".gpt_sovits_install.lock"
GPT_SOVITS_DOWNLOADS_DIR_NAME = ".downloads"
GPT_SOVITS_LOCK_STALE_SECONDS = 3600.0
MAX_CODE_ZIP_MEMBERS = 10_000
MAX_CODE_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024

PIP_PROBE_TIMEOUT_SECONDS = 60.0
ENSUREPIP_TIMEOUT_SECONDS = 180.0
GET_PIP_INSTALL_TIMEOUT_SECONDS = 600.0
GET_PIP_MIN_BYTES = 50_000
GET_PIP_CN_URL = "https://mirrors.aliyun.com/pypi/get-pip.py"
GET_PIP_BOOTSTRAP_URL = "https://bootstrap.pypa.io/get-pip.py"
GET_PIP_GITHUB_RAW_URL = (
    "https://raw.githubusercontent.com/pypa/get-pip/main/public/get-pip.py"
)

_ISOLATED_PYTHON_ENV_DROP: tuple[str, ...] = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONUSERBASE",
    "PIP_TARGET",
    "PIP_PREFIX",
    "PIP_ROOT",
    "PIP_BUILD_TRACKER",
    "PIP_NO_INDEX",
    "PIP_FIND_LINKS",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_CONFIG_FILE",
    "UV_INDEX",
    "UV_INDEX_URL",
    "UV_EXTRA_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_FIND_LINKS",
    "UV_INDEX_STRATEGY",
    "UV_NO_INDEX",
    "UV_TORCH_BACKEND",
    "UV_CONFIG_FILE",
)
_ISOLATED_UV_ENV_KEEP: frozenset[str] = frozenset(
    {
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_TOOL_DIR",
        "UV_TOOL_BIN_DIR",
    }
)
_ISOLATED_PYTHON_ENV_FORCE: dict[str, str] = {
    "PYTHONNOUSERSITE": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_CONFIG_FILE": os.devnull,
    "UV_NO_CONFIG": "1",
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
}

DEFAULT_TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# Official Windows CUDA PEP 503 Simple indexes (index metadata includes #sha256=).
DEFAULT_TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
DEFAULT_TORCH_CUDA128_INDEX = "https://download.pytorch.org/whl/cu128"
# Verified official AMD Windows ROCm 10.0.0 index for R9700 (gfx1201, cp311-win_amd64).
DEFAULT_TORCH_ROCM_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
AMD_ROCM_CANDIDATE_INDEXES: tuple[str, ...] = (
    "https://stable.repo.amd.com/rocm/whl-next/",
    "https://repo.amd.com/rocm/whl-multi-arch/",
)


@dataclass(frozen=True, slots=True)
class GptSovitsWheelSpec:
    """One pinned wheel/sdist artifact with exact verified size and SHA-256."""

    package: str
    version: str
    filename: str
    rel_url_path: str
    size_bytes: int
    sha256: str


# Verified AMD R9700 (gfx1201) Windows ROCm 10.0.0 manifest (total 1,353,020,999 B).
# AMD's Simple index omits #sha256=, so each wheel is downloaded with resumable
# Range transfer and verified against these pinned sizes and SHA-256 digests.
PINNED_ROCM10_GFX1201_WHEELS: tuple[GptSovitsWheelSpec, ...] = (
    GptSovitsWheelSpec(
        package="rocm",
        version="10.0.0",
        filename="rocm-10.0.0.tar.gz",
        rel_url_path="rocm/rocm-10.0.0.tar.gz",
        size_bytes=24_780,
        sha256="65b5982249612a310135f5e061b9f28909e8ad718a1ddb3f1abba92298b7216b",
    ),
    GptSovitsWheelSpec(
        package="rocm-bootstrap",
        version="0.3.0",
        filename="rocm_bootstrap-0.3.0-py3-none-any.whl",
        rel_url_path="rocm-bootstrap/rocm_bootstrap-0.3.0-py3-none-any.whl",
        size_bytes=30_532,
        sha256="62d0160ecdd86f7132dbab9aec257cb2c96327df2592b0633aa6bb56399cc095",
    ),
    GptSovitsWheelSpec(
        package="rocm-sdk-core",
        version="10.0.0",
        filename="rocm_sdk_core-10.0.0-py3-none-win_amd64.whl",
        rel_url_path="rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-win_amd64.whl",
        size_bytes=758_050_981,
        sha256="066195cb0f7df02e6009facb17652dd992d13fae44d87652e5ab928d5b4f0851",
    ),
    GptSovitsWheelSpec(
        package="rocm-sdk-device-gfx1201",
        version="10.0.0",
        filename="rocm_sdk_device_gfx1201-10.0.0-py3-none-win_amd64.whl",
        rel_url_path="rocm-sdk-device-gfx1201/rocm_sdk_device_gfx1201-10.0.0-py3-none-win_amd64.whl",
        size_bytes=312_303_802,
        sha256="c6e4c5a0da941230bed975765e644597570081c9a41654d5a052c277167f4576",
    ),
    GptSovitsWheelSpec(
        package="rocm-sdk-libraries",
        version="10.0.0",
        filename="rocm_sdk_libraries-10.0.0-py3-none-win_amd64.whl",
        rel_url_path="rocm-sdk-libraries/rocm_sdk_libraries-10.0.0-py3-none-win_amd64.whl",
        size_bytes=116_831_755,
        sha256="bfc7a1bd3b6050fb4d36d8ac2eea80d3afd70c5604a29142463d6cb890fc73bf",
    ),
    GptSovitsWheelSpec(
        package="torch",
        version="2.11.0+rocm10.0.0",
        filename="torch-2.11.0+rocm10.0.0-cp311-cp311-win_amd64.whl",
        rel_url_path="torch/torch-2.11.0%2Brocm10.0.0-cp311-cp311-win_amd64.whl",
        size_bytes=114_056_398,
        sha256="43e5a55bd657580918b01079911663e95c290bb713b1ea67a64733e00acbb6e6",
    ),
    GptSovitsWheelSpec(
        package="torchaudio",
        version="2.11.0+rocm10.0.0",
        filename="torchaudio-2.11.0+rocm10.0.0-cp311-cp311-win_amd64.whl",
        rel_url_path="torchaudio/torchaudio-2.11.0%2Brocm10.0.0-cp311-cp311-win_amd64.whl",
        size_bytes=337_808,
        sha256="f4e00c53d4881733d850648512216e02e5c22ac329864da93c4ed8f4b860662d",
    ),
    GptSovitsWheelSpec(
        package="amd-torch-device-gfx1201",
        version="2.11.0+rocm10.0.0",
        filename="amd_torch_device_gfx1201-2.11.0+rocm10.0.0-cp311-cp311-win_amd64.whl",
        rel_url_path="amd-torch-device-gfx1201/amd_torch_device_gfx1201-2.11.0%2Brocm10.0.0-cp311-cp311-win_amd64.whl",
        size_bytes=51_384_943,
        sha256="75332e527c0ef6ef0d9c233f3fd138450d530698d8890174fb7e06062b5468a8",
    ),
)

DEFAULT_TORCH_CPU_SPECS: tuple[str, ...] = (
    "torch==2.6.0+cpu",
    "torchaudio==2.6.0+cpu",
)
DEFAULT_TORCH_CUDA_SPECS: tuple[str, ...] = (
    "torch==2.6.0+cu126",
    "torchaudio==2.6.0+cu126",
)

# Non-torch runtime dependencies aligned with upstream @6d51ffce & OpenVTS constraints.
GPT_SOVITS_PIP_PACKAGES: tuple[str, ...] = (
    "numpy>=1.26,<2.0",
    "transformers>=4.51,<5",
    "soundfile",
    "einops",
    "pypinyin",
    "jieba",
    "x-transformers",
    "cn2an",
    "torchmetrics<=1.5",
    "tqdm",
    "librosa==0.10.2",
    "packaging",
)

_FORBIDDEN_CODE_SEGMENTS: tuple[str, ...] = (
    "g2pw",
    "fast_langdetect",
    "langsegmenter",
    "cnhubert",
    "chinese_hubert",
)

_INPROCESS_LOCKS_GUARD = threading.Lock()
_INPROCESS_LOCKS: dict[str, threading.Lock] = {}

ProgressEventCallback = Callable[[dict[str, Any]], None]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


class GptSovitsInstallError(RuntimeError):
    """Raised when GPT-SoVITS asset download, verification, or setup fails."""


class GptSovitsInstallCancelled(InterruptedError):
    """Raised when an in-flight GPT-SoVITS installation is cancelled by the user."""


class GptSovitsLockError(GptSovitsInstallError):
    """Raised when another GPT-SoVITS installation is already running for the target dir."""


@dataclass(slots=True)
class GptSovitsHardwareProbeResult:
    """Result of probing the isolated GPT-SoVITS Python interpreter and GPU backend."""

    tier: str
    requested_backend: str
    detected_gpu_vendor: str = "none"
    detected_gpu_name: str = ""
    gpu_arch: str = ""
    sdpa_backend: str = "default"
    torch_installed: bool = False
    torch_version: str = ""
    torch_cuda_available: bool = False
    torch_hip_version: str = ""
    actual_backend: str = "cpu"
    gpu_supported: bool = False
    used_cpu_fallback: bool = False
    probe_passed: bool = False
    fallback_hint_zh: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "requested_backend": self.requested_backend,
            "detected_gpu_vendor": self.detected_gpu_vendor,
            "detected_gpu_name": self.detected_gpu_name,
            "gpu_arch": self.gpu_arch,
            "sdpa_backend": self.sdpa_backend,
            "torch_installed": self.torch_installed,
            "torch_version": self.torch_version,
            "torch_cuda_available": self.torch_cuda_available,
            "torch_hip_version": self.torch_hip_version,
            "actual_backend": self.actual_backend,
            "gpu_supported": self.gpu_supported,
            "used_cpu_fallback": self.used_cpu_fallback,
            "probe_passed": self.probe_passed,
            "fallback_hint_zh": self.fallback_hint_zh,
            "detail": self.detail,
        }


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise GptSovitsInstallCancelled("用户已取消 GPT-SoVITS 安装（已保留断点续传缓存）。")


def _build_isolated_python_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess env isolated from host Python/pip redirection variables."""
    source = os.environ if base_env is None else base_env
    blocked = {key.upper() for key in (*_ISOLATED_PYTHON_ENV_DROP, *_ISOLATED_PYTHON_ENV_FORCE)}
    cleaned: dict[str, str] = {}
    for key, value in source.items():
        upper = str(key).upper()
        if upper in blocked:
            continue
        if upper.startswith("UV_") and upper not in _ISOLATED_UV_ENV_KEEP:
            continue
        cleaned[str(key)] = str(value)
    cleaned.update(_ISOLATED_PYTHON_ENV_FORCE)
    return cleaned


def _assert_no_reparse_components(path: Path, *, action: str) -> None:
    """Reject symlinks, junctions and other reparse points on target or ancestors."""
    bad = find_reparse_ancestor(path)
    if bad is not None:
        raise GptSovitsInstallError(
            f"路径包含符号链接或重解析点，已拒绝{action}：{bad}（目标：{path}）"
        )


def _emit_progress(
    progress_cb: ProgressEventCallback | None,
    *,
    stage: str,
    percent: float | None = None,
    file: str = "",
    bytes_done: int | None = None,
    bytes_total: int | None = None,
    speed_bps: int | None = None,
    source: str = "",
    message_zh: str = "",
    probing_done: int | None = None,
    probing_total: int | None = None,
) -> None:
    if progress_cb is None:
        return
    payload: dict[str, Any] = {
        "stage": stage,
        "file": file,
        "source": redact_source_url(source) if source else "",
        "message_zh": message_zh,
    }
    if percent is not None:
        payload["percent"] = max(0.0, min(100.0, float(percent)))
    if bytes_done is not None:
        payload["bytes_done"] = max(0, int(bytes_done))
    if bytes_total is not None:
        payload["bytes_total"] = max(0, int(bytes_total))
    if speed_bps is not None:
        payload["speed_bps"] = max(0, int(speed_bps))
    if probing_done is not None:
        payload["probing_done"] = max(0, int(probing_done))
    if probing_total is not None:
        payload["probing_total"] = max(0, int(probing_total))
    with contextlib.suppress(Exception):
        progress_cb(payload)


def _get_inprocess_lock(root: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(str(root)))
    with _INPROCESS_LOCKS_GUARD:
        lock = _INPROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INPROCESS_LOCKS[key] = lock
        return lock


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@contextlib.contextmanager
def acquire_gpt_sovits_install_lock(
    root_dir: str | Path,
    *,
    stale_after_sec: float = GPT_SOVITS_LOCK_STALE_SECONDS,
) -> Any:
    """Acquire an exclusive in-process + on-disk lock for ``root_dir``.

    Rejects concurrent installs immediately with ``GptSovitsLockError`` rather
    than corrupting partial downloads or staging directories.
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    inproc = _get_inprocess_lock(root)
    if not inproc.acquire(blocking=False):
        raise GptSovitsLockError("已有另一个 GPT-SoVITS 安装/修复任务正在运行，请等待其完成后重试。")

    lock_path = root / GPT_SOVITS_INSTALL_LOCK_NAME
    token = uuid.uuid4().hex
    fd: int | None = None
    try:
        for attempt in range(2):
            try:
                fd = os.open(
                    str(lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
                break
            except FileExistsError:
                stale = False
                with contextlib.suppress(OSError):
                    age = time.time() - lock_path.stat().st_mtime
                    if age > stale_after_sec:
                        stale = True
                    else:
                        raw = json.loads(lock_path.read_text(encoding="utf-8"))
                        owner_pid = int(raw.get("pid") or 0)
                        if owner_pid > 0 and owner_pid != os.getpid() and not _is_pid_alive(owner_pid):
                            stale = True
                if stale and attempt == 0:
                    with contextlib.suppress(OSError):
                        lock_path.unlink()
                    continue
                raise GptSovitsLockError(
                    "已有另一个 GPT-SoVITS 安装/修复任务正在占用目标目录，请等待其完成后重试。"
                ) from None

        assert fd is not None
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "token": token,
                "created_at": time.time(),
            }
        ).encode("utf-8")
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        fd = None
        yield lock_path
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            if lock_path.is_file():
                try:
                    data = json.loads(lock_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("token") == token:
                        lock_path.unlink(missing_ok=True)
                except Exception:
                    pass
        inproc.release()


def _has_active_http_proxy() -> bool:
    for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        if str(os.environ.get(key) or "").strip():
            return True
    return False


def _validate_gsv_redirect(
    response: httpx.Response,
    *,
    allow_insecure_http: bool = False,
) -> None:
    """Validate redirect targets without false-blocking proxied/same-host redirects on polluted DNS.

    - Always blocks TLS downgrade (unless ``allow_insecure_http``), embedded credentials,
      explicit loopback/private/link-local IP literals, and ``localhost``/``.local``/``.internal``.
    - When no HTTP(S) proxy is configured and the redirect crosses hosts, delegates to
      ``model_downloader._validate_response_redirect`` (which also performs DNS IP checks).
    - When an HTTP(S) proxy is active (where local DNS may return fake-IP/poisoned IPs while
      the proxy performs real DNS) or the redirect stays on the exact same host, skips only
      the local DNS resolution check.
    """
    if not response.has_redirect_location:
        return
    import ipaddress
    from urllib.parse import urljoin, urlsplit

    location = str(response.headers.get("location") or "").strip()
    request = getattr(response, "request", None)
    base_url = str(request.url) if request is not None else ""
    target = urljoin(base_url, location)
    parsed = urlsplit(target)
    scheme = parsed.scheme.lower()
    if scheme != "https" and not (allow_insecure_http and scheme == "http"):
        raise ModelDownloadError("下载地址尝试跳转到不安全的连接，已拒绝。")
    if not parsed.netloc:
        raise ModelDownloadError("下载地址尝试跳转到无效地址，已拒绝。")
    if parsed.username is not None or parsed.password is not None:
        raise ModelDownloadError("下载地址不能包含用户名或密码，已拒绝。")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ModelDownloadError("下载地址尝试跳转到本机或内网地址，已拒绝。")
    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global:
            raise ModelDownloadError("下载地址尝试跳转到本机或内网地址，已拒绝。")
    except ValueError:
        pass

    req_host = (urlsplit(base_url).hostname or "").strip().lower().rstrip(".")
    if host == req_host or _has_active_http_proxy():
        return
    _validate_response_redirect(response)


def _create_http_client(*, allow_insecure_http: bool = False) -> httpx.Client:
    install_http_log_redaction_filter()
    event_hooks: dict[str, list[Any]] = {}
    if not allow_insecure_http:
        event_hooks["response"] = [
            lambda resp: _validate_gsv_redirect(resp, allow_insecure_http=False)
        ]
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
        headers={"User-Agent": "OpenVTS-Live-GSV-Installer/1.0"},
        event_hooks=event_hooks,
    )


def _make_progress_chunk_handler(
    progress_cb: ProgressEventCallback | None,
    *,
    display_label: str,
    redacted: str,
    started: float,
    known_total: list[int],
    chunk_progress: dict[Any, int],
    prog_lock: threading.Lock,
    last_emit: list[float],
) -> Callable[[Any, int], None]:
    """Bind per-attempt progress state explicitly (avoids B023 loop closure capture)."""

    def _on_chunk(key: Any, absolute_bytes: int) -> None:
        val = int(absolute_bytes)
        if val <= 0:
            return
        with prog_lock:
            prev = chunk_progress.get(key, 0)
            if val <= prev:
                return
            chunk_progress[key] = val
            done = sum(chunk_progress.values())
            tot = known_total[0]
            if tot > 0:
                done = min(done, tot)
            now = time.monotonic()
            if now - last_emit[0] < 0.15 and (tot <= 0 or done < tot):
                return
            last_emit[0] = now
        elapsed = max(1e-3, time.monotonic() - started)
        speed = int(done / elapsed)
        pct = (done * 100.0 / tot) if tot > 0 else None
        _emit_progress(
            progress_cb,
            stage="downloading",
            percent=pct,
            file=display_label,
            bytes_done=done,
            bytes_total=tot if tot > 0 else None,
            speed_bps=speed,
            source=redacted,
            message_zh=f"正在下载 {display_label}…",
        )

    return _on_chunk


def download_file_resumable(
    urls: Sequence[str],
    dest_path: Path,
    *,
    expected_size: int = 0,
    expected_sha256: str = "",
    allow_insecure_http: bool = False,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    label: str = "",
    client: httpx.Client | None = None,
    max_workers: int = MAX_DOWNLOAD_WORKERS,
    retries_per_source: int = 2,
    session_cache: dict[str, Any] | None = None,
    speedtest_cache_key: str = "",
    preferred_urls: Sequence[str] | None = None,
    speedtest_connect_timeout: float = 3.0,
    speedtest_read_timeout: float = 4.5,
    speedtest_total_timeout: float = 7.0,
    speedtest_sample_bytes: int = 128 * 1024,
) -> dict[str, Any]:
    """Download one file with persistent ``.part`` resume, mirror failover, and SHA-256 verification.

    - Reuses ``model_downloader``'s ``_probe_remote_file``, ``_download_parallel_ranges``,
      and ``_download_sequential`` without modifying ``model_downloader.py``.
    - On cancellation or transient network error, preserves ``<dest>.part`` and
      ``<dest>.part.state.json`` so the next attempt resumes instead of restarting.
    - On size or SHA-256 mismatch, deletes the corrupted ``.part`` and tries the
      next candidate mirror URL; never overwrites an existing valid ``dest_path``.
    """
    install_http_log_redaction_filter()
    url_list: list[str] = []
    for candidate in urls:
        value = str(candidate).strip()
        if value and value not in url_list:
            url_list.append(value)
    if not url_list:
        raise GptSovitsInstallError(f"没有可用的下载地址：{label or dest_path.name}")

    part_path = dest_path.with_name(dest_path.name + ".part")
    state_path = dest_path.with_name(dest_path.name + ".part.state.json")
    for guarded_path, action in (
        (dest_path, "写入下载目标"),
        (part_path, "写入临时下载文件"),
        (state_path, "写入下载状态文件"),
    ):
        _assert_no_reparse_components(guarded_path, action=action)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_reparse_components(dest_path.parent, action="创建下载目录")
    pinned_total = int(expected_size) if int(expected_size or 0) > 0 else None
    pinned_sha = str(expected_sha256 or "").strip().lower()
    display_label = label or dest_path.name

    owns_client = client is None
    active_client = client or _create_http_client(allow_insecure_http=allow_insecure_http)
    effective_cache_key = str(speedtest_cache_key or "").strip()
    errors: list[str] = []

    def _emit_probe_event(event: dict[str, Any]) -> None:
        event_name = str(event.get("event") or "")
        if event_name not in ("start", "source_done", "complete"):
            return
        total = int(event.get("total") or 0)
        done = int(event.get("done") or 0)
        percent: float | None = None
        if event_name == "source_done" and total > 0:
            percent = min(100.0, max(0.0, done * 100.0 / total))
        elif event_name == "complete":
            percent = 100.0
        speed_bps: int | None = None
        if event_name == "complete" and event.get("best_speed_bps"):
            speed_bps = int(event["best_speed_bps"])
        _emit_progress(
            progress_cb,
            stage=STAGE_PROBING,
            percent=percent,
            speed_bps=speed_bps,
            source=(str(event.get("best_source") or "") if event_name == "complete" else ""),
            message_zh=str(event.get("message_zh") or PROBING_STAGE_TITLE_ZH),
            probing_done=done,
            probing_total=total,
        )

    probe_completed = False
    try:
        if len(url_list) >= 2:
            probe_client_factory = probe_client_factory_for_client(client)
            try:
                summary = race_and_rank_sources(
                    url_list,
                    preferred_urls=preferred_urls,
                    cancel_event=cancel_event,
                    allow_insecure_http=allow_insecure_http,
                    connect_timeout=speedtest_connect_timeout,
                    read_timeout=speedtest_read_timeout,
                    total_timeout=speedtest_total_timeout,
                    sample_bytes=speedtest_sample_bytes,
                    session_cache=session_cache,
                    cache_key=speedtest_cache_key or None,
                    progress_callback=_emit_probe_event,
                    client_factory=probe_client_factory,
                )
                effective_cache_key = summary.effective_cache_key or effective_cache_key
                if summary.ordered_urls:
                    url_list = list(summary.ordered_urls)
            except SpeedtestCancelled as exc:
                raise GptSovitsInstallCancelled(
                    "用户已取消测速下载源（已保留断点续传缓存）。"
                ) from exc
        probe_completed = True
    finally:
        if not probe_completed and owns_client:
            with contextlib.suppress(Exception):
                active_client.close()

    try:
        _emit_progress(
            progress_cb,
            stage="downloading",
            file=display_label,
            message_zh=f"正在下载 {display_label}…",
        )
        for url in url_list:
            _check_cancelled(cancel_event)
            redacted = redact_source_url(url)

            for attempt in range(max(1, int(retries_per_source))):
                _check_cancelled(cancel_event)
                started = time.monotonic()
                chunk_progress: dict[Any, int] = {}
                prog_lock = threading.Lock()
                last_emit = [0.0]
                known_total = [pinned_total or 0]
                _on_chunk = _make_progress_chunk_handler(
                    progress_cb,
                    display_label=display_label,
                    redacted=redacted,
                    started=started,
                    known_total=known_total,
                    chunk_progress=chunk_progress,
                    prog_lock=prog_lock,
                    last_emit=last_emit,
                )

                try:
                    # Reuse model_downloader's probe + parallel/sequential Range resume.
                    small_known = (
                        pinned_total is not None
                        and pinned_total < MIN_PARALLEL_BYTES
                        and not part_path.exists()
                    )
                    if small_known:
                        effective_total = pinned_total
                        known_total[0] = effective_total or 0
                        _download_sequential(
                            active_client,
                            url,
                            part_path,
                            cancel_event=cancel_event,
                            on_progress=_on_chunk,
                            expected_total=effective_total,
                        )
                    else:
                        probe_total, range_supported = _probe_remote_file(active_client, url)
                        if (
                            pinned_total is not None
                            and probe_total is not None
                            and probe_total != pinned_total
                        ):
                            raise GptSovitsInstallError(
                                f"远端文件大小不匹配（期望 {pinned_total} B，实际 {probe_total} B）"
                            )
                        effective_total = (
                            pinned_total
                            if pinned_total is not None
                            else (probe_total if probe_total and probe_total > 0 else None)
                        )
                        known_total[0] = effective_total or 0
                        if (
                            range_supported
                            and effective_total is not None
                            and effective_total >= MIN_PARALLEL_BYTES
                            and int(max_workers) > 1
                        ):
                            # Preserve completed parallel chunks across mirror switches when
                            # total size is pinned and final SHA-256 will be verified.
                            if part_path.exists() and state_path.exists():
                                with contextlib.suppress(Exception):
                                    st_obj = json.loads(state_path.read_text(encoding="utf-8"))
                                    if (
                                        isinstance(st_obj, dict)
                                        and int(st_obj.get("total", -1)) == effective_total
                                        and part_path.stat().st_size == effective_total
                                        and st_obj.get("source_url") != url
                                    ):
                                        st_obj["source_url"] = url
                                        state_path.write_text(
                                            json.dumps(st_obj), encoding="utf-8"
                                        )
                            _download_parallel_ranges(
                                active_client,
                                url,
                                part_path,
                                state_path,
                                effective_total,
                                cancel_event=cancel_event,
                                on_progress=_on_chunk,
                                max_workers=int(max_workers),
                            )
                        else:
                            _download_sequential(
                                active_client,
                                url,
                                part_path,
                                cancel_event=cancel_event,
                                on_progress=_on_chunk,
                                expected_total=effective_total,
                            )

                    _check_cancelled(cancel_event)
                    actual_size = part_path.stat().st_size if part_path.exists() else 0
                    if actual_size <= 0:
                        with contextlib.suppress(OSError):
                            part_path.unlink(missing_ok=True)
                            state_path.unlink(missing_ok=True)
                        raise GptSovitsInstallError(f"下载文件为空：{display_label}")
                    if pinned_total is not None and actual_size != pinned_total:
                        with contextlib.suppress(OSError):
                            part_path.unlink(missing_ok=True)
                            state_path.unlink(missing_ok=True)
                        raise GptSovitsInstallError(
                            f"文件大小校验失败：{display_label}（期望 {pinned_total} B，实际 {actual_size} B）"
                        )

                    _emit_progress(
                        progress_cb,
                        stage="verifying",
                        percent=100.0,
                        file=display_label,
                        bytes_done=actual_size,
                        bytes_total=actual_size,
                        source=redacted,
                        message_zh=f"正在校验 {display_label}（SHA-256）…",
                    )
                    try:
                        actual_sha = _io_sha256_file(
                            part_path,
                            cancel_event=cancel_event,
                            cancel_error_cls=GptSovitsInstallCancelled,
                            cancel_message="用户已取消 GPT-SoVITS 校验（已保留断点续传缓存）。",
                        )
                    except GptSovitsInstallCancelled:
                        raise
                    if pinned_sha and actual_sha != pinned_sha:
                        with contextlib.suppress(OSError):
                            part_path.unlink(missing_ok=True)
                            state_path.unlink(missing_ok=True)
                        raise GptSovitsInstallError(
                            f"SHA-256 校验失败：{display_label}（期望 {pinned_sha[:16]}…，实际 {actual_sha[:16]}…）"
                        )

                    _check_cancelled(cancel_event)
                    _assert_no_reparse_components(dest_path, action="提交下载目标")
                    _assert_no_reparse_components(part_path, action="提交临时下载文件")
                    os.replace(part_path, dest_path)
                    with contextlib.suppress(OSError):
                        state_path.unlink(missing_ok=True)
                    return {
                        "path": str(dest_path),
                        "size_bytes": actual_size,
                        "sha256": actual_sha,
                        "source_url": redacted,
                        "resumed": False,
                    }
                except (GptSovitsInstallCancelled, ModelDownloadCancelled) as exc:
                    # Preserve .part and .part.state.json for resumable retry!
                    raise GptSovitsInstallCancelled(
                        "用户已取消 GPT-SoVITS 下载（已保留 .part 断点续传缓存）。"
                    ) from exc
                except Exception as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise GptSovitsInstallCancelled(
                            "用户已取消 GPT-SoVITS 下载（已保留 .part 断点续传缓存）。"
                        ) from exc
                    errors.append(f"{redacted}: {exc}")
                    # On checksum/size errors, break out to try the next mirror immediately.
                    if "校验失败" in str(exc) or "不匹配" in str(exc):
                        break
                    if attempt + 1 < retries_per_source:
                        time.sleep(min(1.5, 0.4 * (attempt + 1)))
            record_source_failure(session_cache, effective_cache_key or None, url)

        detail = "；".join(errors[-4:]) if errors else "未知网络错误"
        raise GptSovitsInstallError(f"下载 {display_label} 失败（已尝试所有可用源）：{detail}")
    finally:
        if owns_client:
            active_client.close()


def _is_zip_symlink_or_special(info: zipfile.ZipInfo) -> bool:
    """Return True if a ZipInfo carries a Unix symlink or special non-regular mode."""
    unix_mode = (int(info.external_attr) >> 16) & 0o170000
    if unix_mode == 0:
        return False
    if unix_mode == stat.S_IFLNK:
        return True
    return unix_mode not in (stat.S_IFREG, stat.S_IFDIR)


def _has_symlink_ancestor(path: Path, stop_at: Path) -> bool:
    cur = path
    stop_norm = os.path.normcase(os.path.abspath(str(stop_at)))
    while True:
        if cur.is_symlink():
            return True
        if os.path.normcase(os.path.abspath(str(cur))) == stop_norm:
            return False
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def safe_extract_lean_code_zip(
    zip_path: Path,
    dest_repo_dir: Path,
    *,
    expected_sha256: str = "",
    expected_commit: str = GPT_SOVITS_CODE_UPSTREAM_COMMIT,
    verify_file_hashes: bool = False,
    expected_file_manifest: Mapping[str, tuple[int, str]] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Safely verify and extract the lean ``GPT_SoVITS/`` subset from a source ZIP.

    Security & integrity invariants:
    - Verifies ZIP magic header (``PK``) and ``ZipFile.testzip()`` CRC.
    - Enforces ``expected_sha256`` when provided (pinned by default for official
      upstream commit across mirrors; user-overridable for custom sources).
    - When ``verify_file_hashes=True``, enforces exact per-file size and SHA-256
      for all 42 files in ``PINNED_LEAN_CODE_FILES``.
    - Rejects path traversal (``..``, leading ``/`` or ``\\``, drive letters, ADS),
      Unix symlinks / special file types, hardlink/symlink destination escapes,
      zip bombs, and forbidden modules (``g2pw``, ``fast_langdetect``, etc.).
    - Atomically swaps staging directory into ``dest_repo_dir`` with backup/rollback
      so an existing valid installation is never damaged on error.
    """
    _check_cancelled(cancel_event)
    if not zip_path.is_file() or zip_path.is_symlink():
        raise GptSovitsInstallError(f"源码压缩包不存在或为符号链接：{zip_path}")

    with zip_path.open("rb") as handle:
        magic = handle.read(4)
    if magic[:2] != b"PK":
        raise GptSovitsInstallError("源码压缩包文件头校验失败（非有效 ZIP 归档）。")

    actual_zip_sha = sha256_file(zip_path)
    pinned_sha = str(expected_sha256 or "").strip().lower()
    if pinned_sha:
        if actual_zip_sha != pinned_sha:
            raise GptSovitsInstallError(
                f"源码压缩包 SHA-256 校验失败（期望 {pinned_sha[:16]}…，实际 {actual_zip_sha[:16]}…）。"
            )
        sha_mode = "pinned_sha256"
    else:
        sha_mode = "unpinned_custom_archive"

    required_set = set(REQUIRED_LEAN_CODE_FILES)
    dest_repo_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_repo_dir.parent / f".repo_staging_{uuid.uuid4().hex}"
    backup_dir = dest_repo_dir.parent / f".repo_backup_{uuid.uuid4().hex}"
    extracted_digests: dict[str, str] = {}
    commit_prefix_verified = False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise GptSovitsInstallError(f"源码压缩包 CRC 损坏：{bad_member}")

            infos = zf.infolist()
            if len(infos) > MAX_CODE_ZIP_MEMBERS:
                raise GptSovitsInstallError("源码压缩包条目数超过安全上限，已拒绝解压。")

            total_uncompressed = 0
            selected: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []

            for info in infos:
                _check_cancelled(cancel_event)
                raw_name = str(info.filename or "")
                if not raw_name or raw_name in (".", "./"):
                    continue
                if _is_zip_symlink_or_special(info):
                    raise GptSovitsInstallError(
                        f"源码压缩包包含符号链接或非常规文件条目，已拒绝解压：{raw_name}"
                    )
                if raw_name.endswith("/"):
                    # Still validate directory names for path traversal.
                    _validate_relative_path(raw_name.rstrip("/"), error_cls=ModelDownloadError)
                    continue

                rel_posix = _validate_relative_path(raw_name, error_cls=ModelDownloadError)
                total_uncompressed += max(0, int(info.file_size))
                if total_uncompressed > MAX_CODE_ZIP_UNCOMPRESSED_BYTES:
                    raise GptSovitsInstallError("源码压缩包解压体积超过安全上限，已拒绝解压。")

                parts = rel_posix.parts
                # Strip single top-level GitHub archive prefix (e.g. GPT-SoVITS-<commit>/).
                if expected_commit and parts and expected_commit.lower() in parts[0].lower():
                    commit_prefix_verified = True
                if "GPT_SoVITS" in parts:
                    gsv_idx = parts.index("GPT_SoVITS")
                    norm_rel = PurePosixPath(*parts[gsv_idx:])
                    norm_str = norm_rel.as_posix()
                    lower_str = norm_str.lower()
                    if any(bad in lower_str for bad in _FORBIDDEN_CODE_SEGMENTS):
                        continue
                    if norm_str in required_set:
                        selected.append((info, norm_rel))
                elif len(parts) in (1, 2) and parts[-1].upper() == "LICENSE":
                    selected.append((info, PurePosixPath("LICENSE")))

            staging_dir.mkdir(parents=True, exist_ok=True)
            staging_root = staging_dir.resolve()

            for info, norm_rel in selected:
                _check_cancelled(cancel_event)
                target = staging_dir.joinpath(*norm_rel.parts)
                try:
                    target.resolve().relative_to(staging_root)
                except ValueError:
                    raise GptSovitsInstallError(
                        f"源码解压路径越界，已拒绝：{norm_rel.as_posix()}"
                    ) from None
                target.parent.mkdir(parents=True, exist_ok=True)
                if _has_symlink_ancestor(target, staging_dir):
                    raise GptSovitsInstallError(
                        f"源码解压目标包含符号链接，已拒绝：{norm_rel.as_posix()}"
                    )
                with zf.open(info, "r") as src_stream, target.open("wb") as dst_stream:
                    shutil.copyfileobj(src_stream, dst_stream, 256 * 1024)
                if norm_rel.as_posix() in required_set:
                    extracted_digests[norm_rel.as_posix()] = sha256_file(target)

        ok_code, missing_code = verify_lean_code_dir(staging_dir)
        if not ok_code:
            raise GptSovitsInstallError(
                f"源码压缩包缺少必需的精简推理文件（共缺 {len(missing_code)} 个）：{', '.join(missing_code[:5])}"
            )
        if verify_file_hashes:
            expected_map = dict(expected_file_manifest or PINNED_LEAN_CODE_FILES)
            bad_items: list[str] = []
            missing_items: list[str] = []
            for rel_path, exp_entry in expected_map.items():
                if isinstance(exp_entry, tuple):
                    exp_size, exp_sha = int(exp_entry[0]), str(exp_entry[1]).strip().lower()
                else:
                    exp_size, exp_sha = None, str(exp_entry).strip().lower()
                target_path = staging_dir.joinpath(*PurePosixPath(rel_path).parts)
                if not target_path.is_file():
                    missing_items.append(rel_path)
                    continue
                if exp_size is not None and target_path.stat().st_size != exp_size:
                    bad_items.append(f"{rel_path}(size_mismatch)")
                    continue
                got_sha = extracted_digests.get(rel_path)
                if not got_sha:
                    got_sha = sha256_file(target_path)
                    extracted_digests[rel_path] = got_sha
                if exp_sha and got_sha.lower() != exp_sha:
                    bad_items.append(f"{rel_path}(sha256_mismatch)")
            if bad_items or missing_items:
                raise GptSovitsInstallError(
                    f"精简推理源码 42 文件逐文件校验失败：{', '.join(bad_items[:5]) or missing_items[:5]}"
                )

        _check_cancelled(cancel_event)
        had_existing = dest_repo_dir.exists()
        if had_existing:
            os.replace(dest_repo_dir, backup_dir)
        try:
            os.replace(staging_dir, dest_repo_dir)
        except Exception:
            if had_existing and backup_dir.exists() and not dest_repo_dir.exists():
                with contextlib.suppress(OSError):
                    os.replace(backup_dir, dest_repo_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        return {
            "code_dir": str(dest_repo_dir),
            "archive_sha256": actual_zip_sha,
            "archive_sha256_mode": sha_mode,
            "file_hashes_verified": bool(verify_file_hashes),
            "commit_prefix_verified": commit_prefix_verified,
            "code_commit": expected_commit if commit_prefix_verified else "",
            "extracted_file_count": len(extracted_digests),
            "file_digests": extracted_digests,
        }
    except ModelDownloadError as exc:
        raise GptSovitsInstallError(f"源码压缩包路径校验失败：{exc}") from exc
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def install_gpt_sovits_weights(
    runtime_dir: str | Path,
    *,
    source_config: GptSovitsSourceConfig,
    model_dir: str | Path | None = None,
    file_specs: Sequence[GptSovitsFileSpec] = DEFAULT_GPT_SOVITS_FILES,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Ensure all required GPT-SoVITS weights & BERT JSONs exist and pass SHA-256."""
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    weights_dir = gpt_sovits_weights_dir(
        runtime_dir,
        model_dir=model_dir,
        offline_dir=source_config.offline_dir or None,
    )

    # First verify what is already valid on disk so we reuse without re-downloading.
    pre_check = verify_gpt_sovits_weights(
        weights_dir,
        source_config=source_config,
        verify_sha256=True,
        file_specs=file_specs,
    )
    if pre_check["ok"]:
        return {
            "ok": True,
            "weights_dir": str(weights_dir),
            "digests": dict(pre_check["digests"]),
            "downloaded": [],
            "reused": list(pre_check["verified"].keys()),
        }

    # Explicit offline_dir must fail closed rather than silently downloading over it.
    if source_config.offline_dir:
        missing = list(pre_check["missing"])
        corrupt = list(pre_check["corrupt"])
        parts: list[str] = []
        if missing:
            parts.append(f"缺少文件：{', '.join(missing)}")
        if corrupt:
            parts.append(
                "校验失败："
                + ", ".join(f"{item['rel_path']}({item['reason']})" for item in corrupt)
            )
        raise GptSovitsInstallError(
            f"指定的离线权重目录不完整或校验失败（{weights_dir}）：{'；'.join(parts)}"
        )

    weights_dir.mkdir(parents=True, exist_ok=True)
    downloads_root = root / GPT_SOVITS_DOWNLOADS_DIR_NAME / GPT_SOVITS_WEIGHTS_SUBDIR
    downloads_root.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    reused: list[str] = []
    verified_map = dict(pre_check["verified"])
    verified_digests: dict[str, str] = dict(pre_check["digests"])
    speedtest_cache: dict[str, Any] = {}

    for spec in file_specs:
        _check_cancelled(cancel_event)
        if spec.rel_path in verified_map:
            reused.append(spec.rel_path)
            continue

        rel_posix = _validate_relative_path(spec.rel_path, error_cls=ModelDownloadError)
        staged_dest = downloads_root.joinpath(*rel_posix.parts)
        final_dest = weights_dir.joinpath(*rel_posix.parts)
        final_dest.parent.mkdir(parents=True, exist_ok=True)

        urls = source_config.resolve_file_urls(spec)
        exp_size = source_config.expected_size(spec)
        exp_sha = source_config.expected_sha256(spec) if source_config.verify_sha256 else ""

        dl_info = download_file_resumable(
            urls,
            staged_dest,
            expected_size=exp_size,
            expected_sha256=exp_sha,
            allow_insecure_http=source_config.allow_insecure_http,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            label=spec.rel_path,
            client=client,
            session_cache=speedtest_cache,
            speedtest_cache_key="gpt_sovits_hf",
        )
        # Atomic commit only after full size + SHA-256 verification succeeded.
        os.replace(staged_dest, final_dest)
        if dl_info.get("sha256"):
            verified_digests[spec.rel_path] = str(dl_info["sha256"])
        downloaded.append(spec.rel_path)

    # All newly downloaded files were SHA-256 verified before os.replace; re-verify
    # size/existence only to avoid a redundant multi-GB hashing pass in the same call.
    post_check = verify_gpt_sovits_weights(
        weights_dir,
        source_config=source_config,
        verify_sha256=False,
        file_specs=file_specs,
    )
    if not post_check["ok"]:
        raise GptSovitsInstallError(
            f"权重下载后复检失败：missing={post_check['missing']}, corrupt={post_check['corrupt']}"
        )
    merged_digests = dict(post_check["digests"])
    merged_digests.update(verified_digests)
    return {
        "ok": True,
        "weights_dir": str(weights_dir),
        "digests": merged_digests,
        "downloaded": downloaded,
        "reused": reused,
    }


def install_gpt_sovits_lean_code(
    runtime_dir: str | Path,
    *,
    source_config: GptSovitsSourceConfig,
    model_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Ensure the verified 42-file lean GPT-SoVITS source directory is present."""
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    existing_code = resolve_gpt_sovits_code_dir(
        runtime_dir,
        model_dir=model_dir,
        code_dir=source_config.code_dir or None,
        offline_dir=source_config.offline_dir or None,
    )
    use_pinned_manifest = source_config.uses_pinned_code_manifest()
    if existing_code is not None:
        ok_code, _missing = verify_lean_code_dir(existing_code)
        if ok_code and (
            not use_pinned_manifest
            or bool(source_config.code_dir)
            or bool(source_config.offline_dir)
            or verify_lean_code_manifest(existing_code, verify_sha256=True)["ok"]
        ):
            return {
                "ok": True,
                "code_dir": str(existing_code),
                "reused": True,
                "code_commit": source_config.code_commit if use_pinned_manifest else "",
                "archive_sha256": "",
                "archive_sha256_mode": "reused_local",
                "file_hashes_verified": bool(
                    use_pinned_manifest
                    and not source_config.code_dir
                    and not source_config.offline_dir
                ),
            }

    dest_repo_dir = root / GPT_SOVITS_CODE_SUBDIR
    expected_archive_sha = source_config.expected_code_archive_sha256()
    expected_archive_size = source_config.expected_code_archive_size()

    # Check if offline_dir supplies a local source archive zip.
    if source_config.offline_dir:
        off = Path(source_config.offline_dir)
        for zip_cand in (
            off / f"GPT-SoVITS-{source_config.code_commit}.zip",
            off / "gpt-sovits-lean.zip",
            off / "gpt-sovits-source.zip",
        ):
            if zip_cand.is_file():
                meta = safe_extract_lean_code_zip(
                    zip_cand,
                    dest_repo_dir,
                    expected_sha256=source_config.code_archive_sha256 or expected_archive_sha,
                    expected_commit=source_config.code_commit,
                    verify_file_hashes=use_pinned_manifest and not source_config.code_archive_sha256,
                    cancel_event=cancel_event,
                )
                return {"ok": True, "reused": False, **meta}
        if source_config.code_dir:
            raise GptSovitsInstallError(
                f"指定的精简源码目录不完整：{source_config.code_dir}"
            )
        raise GptSovitsInstallError(
            f"指定的离线目录缺少完整的精简推理源码（GPT_SoVITS/ 或源码压缩包）：{source_config.offline_dir}"
        )

    downloads_dir = root / GPT_SOVITS_DOWNLOADS_DIR_NAME
    downloads_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"gpt_sovits_src_{source_config.code_commit[:12]}.zip"
    zip_dest = downloads_dir / archive_name

    urls = source_config.resolve_code_archive_urls()
    code_speedtest_cache: dict[str, Any] = {}
    preferred_code_urls = (
        (urls[0],) if source_config.github_mirror and urls else None
    )
    download_file_resumable(
        urls,
        zip_dest,
        expected_size=expected_archive_size,
        expected_sha256=expected_archive_sha,
        allow_insecure_http=source_config.allow_insecure_http,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
        label=archive_name,
        client=client,
        max_workers=1,
        session_cache=code_speedtest_cache,
        speedtest_cache_key="gpt_sovits_github",
        preferred_urls=preferred_code_urls,
    )
    _emit_progress(
        progress_cb,
        stage="extracting",
        file=archive_name,
        message_zh="正在安全校验并解压精简推理源码…",
    )
    meta = safe_extract_lean_code_zip(
        zip_dest,
        dest_repo_dir,
        expected_sha256=expected_archive_sha,
        expected_commit=source_config.code_commit,
        verify_file_hashes=use_pinned_manifest,
        cancel_event=cancel_event,
    )
    return {"ok": True, "reused": False, **meta}


def _detect_system_gpu_vendor_no_torch() -> tuple[str, str]:
    """Detect discrete GPU vendor (nvidia/amd/none) without importing host torch."""
    try:
        from openvts_live.storage.hardware import probe_hardware

        hw = probe_hardware()
        best_gpu = hw.get("best_gpu") if isinstance(hw.get("best_gpu"), Mapping) else {}
        vendor = str(
            hw.get("gpu_vendor") or best_gpu.get("vendor") or ""
        ).strip().lower()
        name = str(hw.get("gpu_name") or best_gpu.get("name") or "").strip()
        if "nvidia" in vendor or "nvidia" in name.lower():
            return "nvidia", name
        if "amd" in vendor or "radeon" in name.lower() or "amd" in name.lower():
            return "amd", name
        return "none", name
    except Exception:
        return "none", ""


def is_supported_rocm_gfx1201_gpu(
    gpu_name: str,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True only for AMD RDNA 4 ``gfx1201`` (R9700 / RX 9070) verified on Windows ROCm 10.0.0."""
    src_env = os.environ if env is None else env
    override_arch = str(src_env.get("OPENVTS_ROCM_ARCH") or "").strip().lower()
    if override_arch:
        return override_arch.startswith("gfx1201")
    low = str(gpu_name or "").strip().lower()
    return any(tok in low for tok in ("r9700", "gfx1201", "rx 9070", "rx9070"))


def probe_gpt_sovits_hardware_for_install(
    python_exe: str | Path | None,
    *,
    pydeps_dir: str | Path | None = None,
    tier: str = "low",
    requested_backend: str = "auto",
    timeout_sec: float = 25.0,
    subprocess_runner: SubprocessRunner | None = None,
    vendor_detector: Callable[[], tuple[str, str]] | None = None,
) -> GptSovitsHardwareProbeResult:
    """Probe the isolated GPT-SoVITS Python interpreter for real CPU/CUDA/ROCm capability.

    Never imports ``torch`` into the host process; always executes a short
    isolated subprocess against ``python_exe`` with ``PYTHONNOUSERSITE=1``.
    """
    eff_tier = str(tier or "low").strip().lower()
    req_be = str(requested_backend or "auto").strip().lower()
    if eff_tier == "low" or req_be == "cpu":
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend="cpu" if eff_tier == "low" else req_be,
            detected_gpu_vendor="none",
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=False,
            probe_passed=True,
            detail="标准档固定使用纯 CPU FP32 模式。",
        )

    detect_fn = vendor_detector or _detect_system_gpu_vendor_no_torch
    gpu_vendor, gpu_name = detect_fn()

    exe = Path(str(python_exe)) if python_exe else None
    if exe is None or not str(exe) or not exe.is_file():
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=gpu_name,
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=True,
            probe_passed=False,
            fallback_hint_zh="尚未准备独立的私有 Python 解释器；若硬件不支持 GPU，可转标准档纯 CPU FP32 模式。",
            detail="missing_python_exe",
        )

    deps_str = str(Path(pydeps_dir).resolve()) if pydeps_dir and Path(pydeps_dir).is_dir() else ""
    probe_code = "\n".join(
        [
            "import contextlib, json, sys",
            f"extra = {deps_str!r}",
            "if extra:",
            "    sys.path.insert(0, extra)",
            "out = {'torch_installed': False, 'torch_version': '', 'cuda_available': False, "
            "'hip_version': '', 'device_name': '', 'gpu_arch': '', 'sdpa_backend': 'default', "
            "'actual_backend': 'cpu', 'op_ok': False, 'error': ''}",
            "try:",
            "    import torch",
            "    out['torch_installed'] = True",
            "    out['torch_version'] = str(getattr(torch, '__version__', ''))",
            "    hip = str(getattr(getattr(torch, 'version', None), 'hip', None) or '')",
            "    out['hip_version'] = hip",
            "    cuda_ok = bool(torch.cuda.is_available())",
            "    out['cuda_available'] = cuda_ok",
            "    if cuda_ok:",
            "        out['device_name'] = str(torch.cuda.get_device_name(0))",
            "        props = torch.cuda.get_device_properties(0)",
            "        gcn_arch = str(getattr(props, 'gcnArchName', '') or '')",
            "        out['gpu_arch'] = gcn_arch",
            "        use_math_sdpa = (sys.platform == 'win32' and bool(hip) and gcn_arch.lower().startswith('gfx1201'))",
            "        if use_math_sdpa:",
            "            out['sdpa_backend'] = 'math'",
            "            bc = getattr(getattr(torch, 'backends', None), 'cuda', None)",
            "            if bc is not None:",
            "                for fn_name, en in (('enable_flash_sdp', False), ('enable_mem_efficient_sdp', False), ('enable_cudnn_sdp', False), ('enable_math_sdp', True)):",
            "                    fn = getattr(bc, fn_name, None)",
            "                    if callable(fn):",
            "                        fn(en)",
            "        dev = torch.device('cuda:0')",
            "        with torch.no_grad():",
            "            x = torch.randn((1, 16, 32), device=dev, dtype=torch.float32)",
            "            y = torch.nn.ConvTranspose1d(16, 16, 4, stride=2, padding=1).to(dev)(torch.nn.Conv1d(16, 16, 3, padding=1).to(dev)(x))",
            "            q = torch.nn.Linear(16, 16).to(dev)(y.transpose(1, 2)).view(1, 4, 16, 16)",
            "            ctx = contextlib.nullcontext()",
            "            if use_math_sdpa:",
            "                att = getattr(getattr(torch, 'nn', None), 'attention', None)",
            "                if att is not None and hasattr(att, 'sdpa_kernel') and hasattr(att, 'SDPBackend'):",
            "                    ctx = att.sdpa_kernel([att.SDPBackend.MATH])",
            "            with ctx:",
            "                res_nc = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=False)",
            "                res = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)",
            "            ok = (not str(res.device).startswith('cpu')) and bool(torch.isfinite(res_nc).all().item()) and bool(torch.isfinite(res).all().item())",
            "        out['op_ok'] = ok",
            "        if ok:",
            "            out['actual_backend'] = 'rocm' if hip else 'cuda'",
            "except Exception as exc:",
            "    out['error'] = f'{type(exc).__name__}: {exc}'",
            "print(json.dumps(out))",
        ]
    )
    env = _build_isolated_python_env()
    runner = subprocess_runner or subprocess.run
    try:
        proc = runner(
            [str(exe), "-c", probe_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=gpu_name,
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=True,
            probe_passed=False,
            fallback_hint_zh="GPU 硬件实探执行失败，建议切换至标准档纯 CPU FP32 模式。",
            detail=str(exc),
        )

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[:240]
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=gpu_name,
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=True,
            probe_passed=False,
            fallback_hint_zh="GPU 硬件实探异常，建议切换至标准档纯 CPU FP32 模式。",
            detail=err,
        )

    try:
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
        data = json.loads(lines[-1])
    except Exception as exc:
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=gpu_name,
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=True,
            probe_passed=False,
            fallback_hint_zh="GPU 硬件实探返回格式无效，建议切换至标准档纯 CPU FP32 模式。",
            detail=str(exc),
        )

    actual_be = str(data.get("actual_backend") or "cpu").strip().lower()
    op_ok = bool(data.get("op_ok"))
    req_matches = (
        op_ok
        and actual_be in ("cuda", "rocm")
        and (req_be == "auto" or req_be == actual_be)
    )
    if req_matches:
        return GptSovitsHardwareProbeResult(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=str(data.get("device_name") or gpu_name),
            gpu_arch=str(data.get("gpu_arch") or ""),
            sdpa_backend=str(data.get("sdpa_backend") or "default"),
            torch_installed=bool(data.get("torch_installed")),
            torch_version=str(data.get("torch_version") or ""),
            torch_cuda_available=bool(data.get("cuda_available")),
            torch_hip_version=str(data.get("hip_version") or ""),
            actual_backend=actual_be,
            gpu_supported=True,
            used_cpu_fallback=False,
            probe_passed=True,
            detail="GPU 真实算子探针通过。",
        )

    reason_detail = str(data.get("error") or "")
    if not reason_detail:
        if not data.get("torch_installed"):
            reason_detail = "私有解释器尚未安装 PyTorch"
        elif not data.get("cuda_available"):
            reason_detail = f"私有解释器中的 PyTorch 未检测到可用 {req_be.upper()} 设备"
        elif req_be != "auto" and actual_be != req_be:
            reason_detail = f"实际可用后端为 {actual_be.upper()}，与请求的 {req_be.upper()} 不符"
        else:
            reason_detail = "GPU 算子微探针未通过"
    return GptSovitsHardwareProbeResult(
        tier=eff_tier,
        requested_backend=req_be,
        detected_gpu_vendor=gpu_vendor,
        detected_gpu_name=str(data.get("device_name") or gpu_name),
        torch_installed=bool(data.get("torch_installed")),
        torch_version=str(data.get("torch_version") or ""),
        torch_cuda_available=bool(data.get("cuda_available")),
        torch_hip_version=str(data.get("hip_version") or ""),
        actual_backend="cpu",
        gpu_supported=False,
        used_cpu_fallback=True,
        probe_passed=False,
        fallback_hint_zh=(
            f"当前环境不支持中档 GPU 加速（{reason_detail}），"
            "可转标准档纯 CPU FP32 模式继续使用。"
        ),
        detail=reason_detail,
    )


def select_torch_install_index(
    *,
    tier: str = "low",
    requested_backend: str = "auto",
    detected_gpu_vendor: str = "none",
    detected_gpu_name: str = "",
    source_config: GptSovitsSourceConfig | None = None,
) -> tuple[str, str]:
    """Return ``(backend_kind, index_url)`` for installing PyTorch/torchaudio.

    - ``low`` / ``cpu`` -> official Windows CPU PEP 503 Simple index.
    - ``medium`` + ``cuda`` (or ``auto`` + NVIDIA) -> official Windows CUDA 12.6 index.
    - ``medium`` + ``rocm`` -> uses verified ``gfx1201`` ROCm 10.0.0 index
      (``https://stable.repo.amd.com/rocm/whl-next/``) when GPU is verified
      ``gfx1201`` (R9700 / RX 9070) or explicit ``rocm_index_url`` is configured;
      for unverified non-``gfx1201`` AMD GPUs without custom index returns
      ``("rocm", "")`` so incompatible wheels are never silently installed.
    - ``medium`` + ``auto`` + AMD -> selects ``rocm`` on verified ``gfx1201`` or
      explicit ``rocm_index_url``; otherwise falls back honestly to CPU.
    """
    cfg = source_config or GptSovitsSourceConfig()
    eff_tier = str(tier or "low").strip().lower()
    req_be = str(requested_backend or "auto").strip().lower()
    vendor = str(detected_gpu_vendor or "none").strip().lower()
    gfx1201_ok = is_supported_rocm_gfx1201_gpu(detected_gpu_name)

    if cfg.torch_index_url:
        be = "cpu" if eff_tier == "low" else (
            req_be if req_be in ("cuda", "rocm", "cpu") else ("rocm" if vendor == "amd" else "cuda")
        )
        return be, cfg.torch_index_url
    if eff_tier == "low" or req_be == "cpu":
        return "cpu", DEFAULT_TORCH_CPU_INDEX
    if req_be == "cuda" or (req_be == "auto" and vendor == "nvidia"):
        return "cuda", DEFAULT_TORCH_CUDA_INDEX
    if req_be == "rocm":
        if cfg.rocm_index_url:
            return "rocm", cfg.rocm_index_url
        if gfx1201_ok:
            return "rocm", DEFAULT_TORCH_ROCM_INDEX
        return "rocm", ""
    if req_be == "auto" and vendor == "amd":
        if cfg.rocm_index_url:
            return "rocm", cfg.rocm_index_url
        if gfx1201_ok:
            return "rocm", DEFAULT_TORCH_ROCM_INDEX
        return "cpu", DEFAULT_TORCH_CPU_INDEX
    return "cpu", DEFAULT_TORCH_CPU_INDEX


def download_rocm_gfx1201_wheels(
    root_dir: str | Path,
    *,
    source_config: GptSovitsSourceConfig,
    wheel_specs: Sequence[GptSovitsWheelSpec] = PINNED_ROCM10_GFX1201_WHEELS,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, list[Path]]:
    """Download & SHA-256-verify all 8 pinned AMD R9700 ``gfx1201`` ROCm 10.0.0 artifacts.

    Supports mirror override via ``source_config.rocm_index_url`` while enforcing
    exact byte-size and SHA-256 verification before installing any wheel.
    """
    base_url = (source_config.rocm_index_url or DEFAULT_TORCH_ROCM_INDEX).rstrip("/")
    wheel_dir = Path(root_dir) / GPT_SOVITS_DOWNLOADS_DIR_NAME / "rocm10_gfx1201_wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path] = []

    for spec in wheel_specs:
        _check_cancelled(cancel_event)
        dest = wheel_dir / spec.filename
        if (
            dest.is_file()
            and not dest.is_symlink()
            and dest.stat().st_size == spec.size_bytes
            and sha256_file(dest) == spec.sha256
        ):
            local_paths.append(dest)
            continue
        url = f"{base_url}/{spec.rel_url_path}"
        download_file_resumable(
            [url],
            dest,
            expected_size=spec.size_bytes,
            expected_sha256=spec.sha256,
            allow_insecure_http=source_config.allow_insecure_http,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            label=spec.filename,
            client=client,
        )
        local_paths.append(dest)
    return wheel_dir, local_paths


def _pinned_torch_specs_for_backend(backend_kind: str, torch_index: str, missing: Sequence[str]) -> list[str]:
    want_torch = "torch" in missing
    want_audio = "torchaudio" in missing
    if not want_torch and not want_audio:
        return []
    norm_idx = str(torch_index or "").rstrip("/").lower()
    if backend_kind == "cpu" and norm_idx == DEFAULT_TORCH_CPU_INDEX.rstrip("/").lower():
        specs = []
        if want_torch:
            specs.append(DEFAULT_TORCH_CPU_SPECS[0])
        if want_audio:
            specs.append(DEFAULT_TORCH_CPU_SPECS[1])
        return specs
    if backend_kind == "cuda" and norm_idx == DEFAULT_TORCH_CUDA_INDEX.rstrip("/").lower():
        specs = []
        if want_torch:
            specs.append(DEFAULT_TORCH_CUDA_SPECS[0])
        if want_audio:
            specs.append(DEFAULT_TORCH_CUDA_SPECS[1])
        return specs
    return [m for m in ("torch", "torchaudio") if m in missing]


def probe_gpt_sovits_worker_entry(
    python_exe: str | Path,
    *,
    pydeps_dir: str | Path | None = None,
    timeout_sec: float = 45.0,
    subprocess_runner: SubprocessRunner | None = None,
) -> dict[str, Any]:
    """Strictly probe that the actual native worker module & dependencies import cleanly."""
    exe = Path(str(python_exe))
    if not exe.is_file():
        return {"ok": False, "error": f"解释器不存在：{exe}"}
    deps_str = str(Path(pydeps_dir).resolve()) if pydeps_dir and Path(pydeps_dir).is_dir() else ""
    pkg_parent = str(Path(__file__).resolve().parents[2])
    code = (
        "import importlib, json, os, sys, tempfile; "
        f"extra = [p for p in ({deps_str!r}, {pkg_parent!r}) if p]; "
        "[sys.path.insert(0, p) for p in reversed(extra) if p not in sys.path]; "
        "os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', os.path.join(tempfile.gettempdir(), 'openvts_torchinductor')); "
        "os.environ.setdefault('USERNAME', 'openvts'); "
        "import openvts_live.tts.gpt_sovits_native_worker as w; "
        f"mods = {list(REQUIRED_GPT_SOVITS_PYTHON_MODULES)!r}; "
        "[importlib.import_module(m) for m in mods]; "
        "from transformers import AutoModelForMaskedLM, AutoTokenizer; "
        "assert 'pydantic' not in sys.modules, 'pydantic_unexpectedly_loaded'; "
        "import torch; "
        "print(json.dumps({'ok': True, 'torch_version': getattr(torch, '__version__', ''), "
        "'worker_main': callable(getattr(w, 'main', None)), "
        "'bert_classes_ok': bool(AutoModelForMaskedLM and AutoTokenizer)}))"
    )
    env = _build_isolated_python_env()
    runner = subprocess_runner or subprocess.run
    try:
        proc = runner(
            [str(exe), "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "error": f"worker 入口探测异常：{exc}"}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-360:]
        return {"ok": False, "error": f"worker 入口依赖实探失败：{err}"}
    try:
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        return {"ok": bool(payload.get("ok")), **payload}
    except Exception as exc:
        return {"ok": False, "error": f"worker 入口探测输出无效：{exc}"}


def _coerce_process_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _redact_diagnostic_text(text: Any, *, max_chars: int = 400) -> str:
    raw = _coerce_process_text(text).strip()
    if not raw:
        return ""
    try:
        from openvts_live.storage.updater import redact_sensitive_text
    except Exception:
        redacted = redact_source_url(raw)
    else:
        redacted = redact_sensitive_text(raw)
    return " ".join(redacted.split())[-max_chars:]


def _redacted_process_tail(*, stdout: Any = "", stderr: Any = "", max_chars: int = 400) -> str:
    """Return redacted trailing stderr/stdout lines for install diagnostics."""
    parts: list[str] = []
    for raw_text in (_coerce_process_text(stderr), _coerce_process_text(stdout)):
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if lines:
            parts.append(" | ".join(lines[-3:]))
    if not parts:
        return ""
    return _redact_diagnostic_text("；".join(parts), max_chars=max_chars)


def _pip_subprocess_kwargs(
    *,
    env: Mapping[str, str],
    timeout: float,
    runner_is_injected: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "stdin": subprocess.DEVNULL,
        "env": _build_isolated_python_env(env),
        "timeout": timeout,
        "check": False,
    }
    if not runner_is_injected and os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kwargs


def _find_private_uv(py_exe: str | Path) -> str | None:
    """Find a private uv binary next to the interpreter before falling back to PATH."""
    base = Path(str(py_exe)).parent
    for candidate in (
        base / "uv.exe",
        base / "Scripts" / "uv.exe",
        base / "uv",
        base / "bin" / "uv",
    ):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("uv")
    return str(found) if found else None


def _validate_get_pip_url(url: str, *, allow_insecure_http: bool, label: str) -> str:
    raw = str(url or "").strip()
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    allowed = ("https", "http") if allow_insecure_http else ("https",)
    if not raw or scheme not in allowed or not parsed.netloc:
        raise GptSovitsInstallError(
            f"{label} 地址无效（需 https://，或显式开启 allow_insecure_http 后使用 http://）："
            f"{redact_source_url(raw)}"
        )
    return raw


def _normalize_github_mirror_prefix(prefix: str, *, allow_insecure_http: bool) -> str:
    raw = str(prefix or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"
    if not raw.endswith("/"):
        raw = f"{raw}/"
    return _validate_get_pip_url(
        raw,
        allow_insecure_http=allow_insecure_http,
        label="GitHub 镜像前缀",
    )


def _resolve_get_pip_candidate_urls(
    source_config: GptSovitsSourceConfig,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return ordered get-pip.py candidates honoring source overrides and mirror mode."""
    src_env = os.environ if env is None else env
    allow_http = bool(source_config.allow_insecure_http)
    explicit = str(src_env.get("OPENVTS_GET_PIP_URL") or "").strip()
    if explicit:
        return (
            _validate_get_pip_url(
                explicit,
                allow_insecure_http=allow_http,
                label="OPENVTS_GET_PIP_URL",
            ),
        )

    offline_mode = bool(str(source_config.offline_dir or "").strip())
    custom_pip_index = (
        str(source_config.pip_index_url or "").strip()
        or str(src_env.get("OPENVTS_PIP_INDEX") or "").strip()
    )
    if offline_mode or custom_pip_index:
        reason = "当前离线目录模式" if offline_mode else "已配置自定义 PyPI 源"
        raise GptSovitsInstallError(
            f"{reason}且未指定 OPENVTS_GET_PIP_URL，已停止自动下载公网默认 get-pip.py；"
            "请通过 OPENVTS_GET_PIP_URL 指定自建或内网的 get-pip.py 地址，"
            "或先在对应私有 Python 中预装 pip。"
        )

    explicit_mirror = str(
        source_config.github_mirror or src_env.get("OPENVTS_GITHUB_MIRROR") or ""
    ).strip()
    mirror_prefix = (
        _normalize_github_mirror_prefix(explicit_mirror, allow_insecure_http=allow_http)
        if explicit_mirror
        else DEFAULT_GITHUB_MIRROR_PREFIX
    )
    mirrored_github = f"{mirror_prefix}{GET_PIP_GITHUB_RAW_URL}" if mirror_prefix else ""

    official = [GET_PIP_BOOTSTRAP_URL, GET_PIP_GITHUB_RAW_URL]
    china = [GET_PIP_CN_URL]
    if mirrored_github:
        china.append(mirrored_github)

    mode = normalize_gpt_sovits_mirror_mode(source_config.mirror_mode)
    if explicit_mirror and mirrored_github:
        tail = china + official if mode == "cn" else official + china
        ordered = [mirrored_github, *tail]
    elif mode == "cn":
        ordered = china + official
    elif mode == "global":
        ordered = official + china
    else:
        ordered = official + china

    deduped: list[str] = []
    for url in ordered:
        if url not in deduped:
            deduped.append(url)
    return tuple(deduped)


def _validate_get_pip_script(path: Path) -> str:
    bad = find_reparse_ancestor(path)
    if bad is not None:
        return f"get-pip.py 路径包含符号链接或重解析点（{bad}），已拒绝执行。"
    try:
        size = path.stat().st_size
    except OSError as exc:
        return (
            "无法读取 get-pip.py 文件信息"
            f"（{type(exc).__name__}）：{_redact_diagnostic_text(str(exc))}"
        )
    if size < GET_PIP_MIN_BYTES:
        return f"get-pip.py 文件过小（{size} B < {GET_PIP_MIN_BYTES} B），已拒绝执行。"
    try:
        content = path.read_bytes()
    except OSError as exc:
        return (
            "无法读取 get-pip.py 内容"
            f"（{type(exc).__name__}）：{_redact_diagnostic_text(str(exc))}"
        )
    if b"pip" not in content.lower():
        return "get-pip.py 内容校验失败（缺少 pip 关键字），已拒绝执行。"
    return ""


def _download_get_pip_script(
    *,
    root: Path,
    source_config: GptSovitsSourceConfig,
    env: Mapping[str, str],
    client: httpx.Client | None,
    cancel_event: threading.Event | None,
    progress_cb: ProgressEventCallback | None,
) -> tuple[Path | None, str]:
    try:
        candidate_urls = _resolve_get_pip_candidate_urls(source_config, env=env)
    except GptSovitsInstallError as exc:
        return None, _redact_diagnostic_text(str(exc))
    if not candidate_urls:
        return None, "没有可用的 get-pip.py 下载地址。"

    dest_path = root / "downloads" / "get-pip.py"
    try:
        _assert_no_reparse_components(dest_path, action="写入 get-pip.py 下载路径")
        _assert_no_reparse_components(
            dest_path.with_name(dest_path.name + ".part"),
            action="写入 get-pip.py 临时下载文件",
        )
        _assert_no_reparse_components(
            dest_path.with_name(dest_path.name + ".part.state.json"),
            action="写入 get-pip.py 下载状态文件",
        )
    except GptSovitsInstallError as exc:
        return None, _redact_diagnostic_text(str(exc))
    errors: list[str] = []

    def _download_one(urls: Sequence[str]) -> tuple[dict[str, Any] | None, str]:
        _emit_progress(
            progress_cb,
            stage="installing",
            source=urls[0],
            message_zh=(
                "私有 Python 缺少 pip，正在下载 get-pip.py"
                f"（源：{redact_source_url(urls[0])}）…"
            ),
        )
        try:
            info = download_file_resumable(
                list(urls),
                dest_path,
                allow_insecure_http=source_config.allow_insecure_http,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                label="get-pip.py",
                client=client,
                retries_per_source=1,
            )
        except GptSovitsInstallCancelled:
            raise
        except GptSovitsInstallError as exc:
            return None, _redact_diagnostic_text(str(exc))
        return info, ""

    info, download_error = _download_one(candidate_urls)
    if info is None:
        return None, download_error or "下载 get-pip.py 失败。"
    problem = _validate_get_pip_script(dest_path)
    if not problem:
        return dest_path, ""

    selected_redacted = str(info.get("source_url") or "")
    errors.append(f"{selected_redacted or redact_source_url(candidate_urls[0])}: {problem}")
    with contextlib.suppress(OSError):
        dest_path.unlink(missing_ok=True)

    for url in candidate_urls:
        if redact_source_url(url) == selected_redacted:
            continue
        _check_cancelled(cancel_event)
        info_one, error_one = _download_one([url])
        if info_one is None:
            errors.append(error_one)
            continue
        problem_one = _validate_get_pip_script(dest_path)
        if not problem_one:
            return dest_path, ""
        errors.append(f"{redact_source_url(url)}: {problem_one}")
        with contextlib.suppress(OSError):
            dest_path.unlink(missing_ok=True)
    return None, "；".join(errors[-4:]) if errors else "下载 get-pip.py 失败。"


def _probe_private_python_pip(
    py_exe: str | Path,
    *,
    env: Mapping[str, str],
    runner: SubprocessRunner,
    runner_is_injected: bool | None = None,
    timeout_sec: float = PIP_PROBE_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    if runner_is_injected is None:
        runner_is_injected = runner is not subprocess.run
    cmd = [str(py_exe), "-m", "pip", "--version"]
    try:
        proc = runner(
            cmd,
            **_pip_subprocess_kwargs(
                env=env,
                timeout=timeout_sec,
                runner_is_injected=runner_is_injected,
            ),
        )
    except subprocess.TimeoutExpired as exc:
        tail = _redacted_process_tail(
            stdout=getattr(exc, "stdout", ""),
            stderr=getattr(exc, "stderr", ""),
        )
        message = f"pip --version 探测超时（{timeout_sec:g}s，{type(exc).__name__}）"
        return False, f"{message}：{tail}" if tail else message
    except Exception as exc:
        detail = _redact_diagnostic_text(str(exc))
        return False, f"pip --version 探测异常（{type(exc).__name__}）：{detail}"
    if proc.returncode == 0:
        return True, ""
    tail = _redacted_process_tail(stdout=proc.stdout, stderr=proc.stderr)
    return False, f"pip --version 探测失败（退出码 {proc.returncode}）：{tail or '无输出'}"


def _ensure_private_python_pip(
    py_exe: str | Path,
    *,
    root: str | Path,
    source_config: GptSovitsSourceConfig,
    env: Mapping[str, str],
    pypi_indexes: Sequence[str] | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
    subprocess_runner: SubprocessRunner | None = None,
    runner: SubprocessRunner | None = None,
    pip_probe_timeout: float = PIP_PROBE_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Ensure private Python can run pip, auto-repairing via ensurepip or get-pip.py."""
    exe = Path(str(py_exe))
    active_runner: SubprocessRunner = runner or subprocess_runner or subprocess.run
    runner_is_injected = runner is not None or subprocess_runner is not None
    details: list[str] = []

    def _run(args: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        return active_runner(
            list(args),
            **_pip_subprocess_kwargs(
                env=env,
                timeout=timeout,
                runner_is_injected=runner_is_injected,
            ),
        )

    def _probe() -> tuple[bool, str]:
        return _probe_private_python_pip(
            exe,
            env=env,
            runner=active_runner,
            runner_is_injected=runner_is_injected,
            timeout_sec=pip_probe_timeout,
        )

    _check_cancelled(cancel_event)
    pip_ok, pip_detail = _probe()
    if pip_ok:
        return True, ""
    details.append(pip_detail)

    _check_cancelled(cancel_event)
    _emit_progress(
        progress_cb,
        stage="installing",
        message_zh="私有 Python 缺少 pip，正在尝试内置 ensurepip 补装…",
    )
    try:
        ensure_proc = _run(
            [str(exe), "-m", "ensurepip", "--upgrade"],
            timeout=ENSUREPIP_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        tail = _redacted_process_tail(
            stdout=getattr(exc, "stdout", ""),
            stderr=getattr(exc, "stderr", ""),
        )
        message = f"ensurepip 补装超时（{ENSUREPIP_TIMEOUT_SECONDS:g}s，{type(exc).__name__}）"
        details.append(f"{message}：{tail}" if tail else message)
    except Exception as exc:
        details.append(
            "ensurepip 补装异常"
            f"（{type(exc).__name__}）：{_redact_diagnostic_text(str(exc))}"
        )
    else:
        if ensure_proc.returncode == 0:
            pip_ok, pip_detail = _probe()
            if pip_ok:
                return True, ""
            details.append(f"ensurepip 完成但 pip --version 复探失败：{pip_detail}")
        else:
            tail = _redacted_process_tail(stdout=ensure_proc.stdout, stderr=ensure_proc.stderr)
            details.append(
                f"ensurepip 补装失败（退出码 {ensure_proc.returncode}）：{tail or '无输出'}"
            )

    _check_cancelled(cancel_event)
    if str(source_config.offline_dir or "").strip() and not str(
        env.get("OPENVTS_GET_PIP_URL") or ""
    ).strip():
        details.append(
            "当前离线目录模式且未指定 OPENVTS_GET_PIP_URL，已跳过在线下载 get-pip.py；"
            "请先在对应私有 Python 中预装 pip，或通过 OPENVTS_GET_PIP_URL 指定自建或内网的 get-pip.py 地址。"
        )
        return False, "；".join(details[-6:])

    get_pip_path, download_detail = _download_get_pip_script(
        root=Path(str(root)),
        source_config=source_config,
        env=env,
        client=client,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    if get_pip_path is None:
        details.append(download_detail)
        return False, "；".join(details[-6:])

    _check_cancelled(cancel_event)
    if not pypi_indexes:
        sel = DownloadSourceSelection(
            mode=normalize_gpt_sovits_mirror_mode(source_config.mirror_mode),
            custom_kind="pypi" if source_config.pip_index_url else "",
            custom_url=source_config.pip_index_url,
        )
        pip_env = dict(env)
        if source_config.pip_index_url:
            pip_env["OPENVTS_PIP_INDEX"] = source_config.pip_index_url
        resolved_indexes = list(select_pypi_indexes(sel, env=pip_env))
    else:
        resolved_indexes = [str(item) for item in pypi_indexes if str(item).strip()]

    get_pip_errors: list[str] = []
    for idx_url in resolved_indexes:
        _check_cancelled(cancel_event)
        script_problem = _validate_get_pip_script(get_pip_path)
        if script_problem:
            details.append(script_problem)
            return False, "；".join(details[-6:])
        _emit_progress(
            progress_cb,
            stage="installing",
            source=idx_url,
            message_zh=(
                "私有 Python 缺少 pip，正在安装 pip"
                f"（源：{redact_source_url(idx_url)}）…"
            ),
        )
        cmd = [
            str(exe),
            str(get_pip_path),
            "--no-warn-script-location",
            "--disable-pip-version-check",
            "--no-input",
            "--progress-bar",
            "off",
            "--index-url",
            idx_url,
        ]
        try:
            proc = _run(cmd, timeout=GET_PIP_INSTALL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            tail = _redacted_process_tail(
                stdout=getattr(exc, "stdout", ""),
                stderr=getattr(exc, "stderr", ""),
            )
            message = (
                f"get-pip.py 执行超时（{GET_PIP_INSTALL_TIMEOUT_SECONDS:g}s，"
                f"{type(exc).__name__}）"
            )
            get_pip_errors.append(f"{message}：{tail}" if tail else message)
            continue
        except Exception as exc:
            get_pip_errors.append(
                "get-pip.py 执行异常"
                f"（{type(exc).__name__}）：{_redact_diagnostic_text(str(exc))}"
            )
            continue
        if proc.returncode != 0:
            tail = _redacted_process_tail(stdout=proc.stdout, stderr=proc.stderr)
            get_pip_errors.append(
                f"get-pip.py 执行失败（退出码 {proc.returncode}）：{tail or '无输出'}"
            )
            continue
        pip_ok, pip_detail = _probe()
        if pip_ok:
            return True, ""
        get_pip_errors.append(f"get-pip.py 完成但 pip --version 复探失败：{pip_detail}")

    details.extend(get_pip_errors or ["get-pip.py 未执行（无可用 PyPI 镜像）。"])
    return False, "；".join(details[-6:])


def ensure_gpt_sovits_python_deps(
    runtime_dir: str | Path,
    *,
    source_config: GptSovitsSourceConfig,
    tier: str = "low",
    requested_backend: str = "auto",
    model_dir: str | Path | None = None,
    allow_host_fallback: bool | None = None,
    allow_cpu_fallback: bool | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
    subprocess_runner: SubprocessRunner | None = None,
    vendor_detector: Callable[[], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Ensure an isolated Python environment has all required GPT-SoVITS dependencies.

    - Reuses an already-complete private Python environment without invoking pip.
    - Under packaged/strict layouts (``allow_host_fallback=False``), refuses to
      silently borrow host ``sys.executable``.
    - Installs missing packages into ``<root>/pydeps`` coherently (preferring
      ``uv pip install --target`` when available so embeddable Python works
      without bundled ``pip``, falling back to ``python -m pip``) without
      overwriting pinned PyTorch backend wheels.
    - When user explicitly requests a GPU backend (``cuda``/``rocm``/``directml``)
      in ``medium`` tier, refuses silent CPU fallback unless ``allow_cpu_fallback=True``.
    """
    _check_cancelled(cancel_event)
    eff_tier = str(tier or "low").strip().lower()
    req_be = "cpu" if eff_tier == "low" else (str(requested_backend or "auto").strip().lower() or "auto")
    explicit_gpu = eff_tier == "medium" and req_be in ("cuda", "rocm", "directml")
    eff_allow_cpu_fallback = (
        bool(allow_cpu_fallback) if allow_cpu_fallback is not None else (not explicit_gpu)
    )

    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    py_exe = resolve_gpt_sovits_python_exe(
        runtime_dir,
        model_dir=model_dir,
        python_exe=source_config.python_exe or None,
        allow_host_fallback=allow_host_fallback,
    )
    if py_exe is None or not py_exe.is_file():
        raise GptSovitsInstallError(
            "未找到可用的私有 Python 解释器（打包/严格模式禁止回退宿主 Python）；"
            "请先通过应用便携环境修复恢复 runtime/python，或在设置中指定独立解释器。"
        )

    deps_dir = resolve_gpt_sovits_pydeps_dir(
        runtime_dir,
        model_dir=model_dir,
        pydeps_dir=source_config.pydeps_dir or None,
    )
    # Check if already satisfied before mutating anything.
    probe_before = probe_gpt_sovits_python_runtime(
        py_exe,
        pydeps_dir=deps_dir,
        use_cache=False,
    )
    if probe_before["python_ready"]:
        hw_probe = probe_gpt_sovits_hardware_for_install(
            py_exe,
            pydeps_dir=deps_dir,
            tier=eff_tier,
            requested_backend=req_be,
            subprocess_runner=subprocess_runner,
            vendor_detector=vendor_detector,
        )
        if explicit_gpu and not hw_probe.gpu_supported and not eff_allow_cpu_fallback:
            raise GptSovitsInstallError(
                f"中档指定了 GPU 后端（{req_be.upper()}），但硬件实探未通过（{hw_probe.detail}）；"
                "已拒绝静默回退 CPU，请检查显卡驱动/后端索引或切换为自动探测 / 标准档 CPU。"
            )
        return {
            "ok": True,
            "reused": True,
            "python_exe": str(py_exe),
            "pydeps_dir": str(deps_dir) if deps_dir is not None else "",
            "hardware_probe": hw_probe.to_dict(),
            "installed_packages": [],
        }

    # Explicit offline_dir + explicit python_exe: do not silently install from internet.
    if source_config.offline_dir and source_config.python_exe:
        raise GptSovitsInstallError(
            f"指定的解释器缺少必要依赖：{', '.join(probe_before['missing_python_deps'])}"
        )

    # Isolate installed dependencies into <root>/pydeps so host Python is never polluted.
    target_pydeps = deps_dir or (root / GPT_SOVITS_PYDEPS_SUBDIR)
    target_pydeps.mkdir(parents=True, exist_ok=True)
    missing = list(probe_before["missing_python_deps"])
    runner = subprocess_runner or subprocess.run
    env = _build_isolated_python_env()

    detect_fn = vendor_detector or _detect_system_gpu_vendor_no_torch
    gpu_vendor, _gpu_name = detect_fn()

    installed_packages: list[str] = []
    pkg_map = {
        "numpy": "numpy>=1.26,<2.0",
        "transformers": "transformers>=4.51,<5",
        "soundfile": "soundfile",
        "einops": "einops",
        "pypinyin": "pypinyin",
        "jieba": "jieba",
        "x_transformers": "x-transformers",
        "cn2an": "cn2an",
        "torchmetrics": "torchmetrics<=1.5",
        "tqdm": "tqdm",
        "librosa": "librosa==0.10.2",
        "packaging": "packaging",
    }

    need_torch = [m for m in ("torch", "torchaudio") if m in missing]
    remaining_missing = [m for m in missing if m not in ("torch", "torchaudio")]
    remaining_specs = [pkg_map.get(m, m) for m in remaining_missing]
    torch_fallback_used = False
    amd_rocm_unverified_fallback = False
    backend_kind = ""
    torch_index = ""
    if need_torch:
        backend_kind, torch_index = select_torch_install_index(
            tier=eff_tier,
            requested_backend=req_be,
            detected_gpu_vendor=gpu_vendor,
            detected_gpu_name=_gpu_name,
            source_config=source_config,
        )
        if backend_kind == "rocm" and not torch_index:
            raise GptSovitsInstallError(
                f"中档指定了 AMD ROCm，但当前显卡（{_gpu_name or '未识别'}）不在已验证的 Windows "
                "R9700 (gfx1201) ROCm 10.0.0 校验清单范围内；已拒绝静默回退 CPU。"
                "请配置 OPENVTS_ROCM_INDEX / OPENVTS_GPT_SOVITS_TORCH_INDEX，或切换为自动探测 / 标准档 CPU。"
            )
        if eff_tier == "medium" and req_be == "auto" and gpu_vendor == "amd" and backend_kind == "cpu":
            amd_rocm_unverified_fallback = True
            torch_fallback_used = True

    sel = DownloadSourceSelection(
        mode=normalize_gpt_sovits_mirror_mode(source_config.mirror_mode),
        custom_kind="pypi" if source_config.pip_index_url else "",
        custom_url=source_config.pip_index_url,
    )
    pip_env = dict(env)
    if source_config.pip_index_url:
        pip_env["OPENVTS_PIP_INDEX"] = source_config.pip_index_url
    pypi_indexes = select_pypi_indexes(sel, env=pip_env)

    uv_exe = _find_private_uv(py_exe) if subprocess_runner is None else None
    use_uv = bool(uv_exe) and subprocess_runner is None
    pip_available = False
    pip_diagnostic = ""
    if not use_uv:
        pip_available, pip_diagnostic = _ensure_private_python_pip(
            py_exe,
            root=root,
            source_config=source_config,
            env=env,
            pypi_indexes=pypi_indexes,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            client=client,
            subprocess_runner=subprocess_runner,
        )
        if not pip_available:
            raise GptSovitsInstallError(
                f"私有 Python（{py_exe}）缺少 pip 且系统未找到 uv，无法安装依赖。"
                f"自动补装未成功：{pip_diagnostic or '未知原因'}"
            )

    def _run_pkg_install(
        pkgs: Sequence[str],
        index_urls: Sequence[str],
        stage_label: str,
        *,
        extra_index_url: str = "",
        find_links: str = "",
    ) -> None:
        if not use_uv and not pip_available:
            raise GptSovitsInstallError(
                f"私有 Python（{py_exe}）缺少 pip 且系统未找到 uv，无法安装依赖。"
                f"自动补装未成功：{pip_diagnostic or '未知原因'}"
            )
        last_err = ""
        for idx_url in index_urls:
            _check_cancelled(cancel_event)
            _emit_progress(
                progress_cb,
                stage="installing",
                source=idx_url,
                message_zh=f"{stage_label}（源：{redact_source_url(idx_url)}）…",
            )
            if use_uv:
                assert uv_exe is not None
                cmd = [
                    str(uv_exe),
                    "pip",
                    "install",
                    "--python",
                    str(py_exe),
                    "--target",
                    str(target_pydeps),
                    "--index-url",
                    idx_url,
                ]
                if find_links:
                    cmd.extend(["--find-links", find_links])
                if extra_index_url:
                    cmd.extend(["--extra-index-url", extra_index_url])
                if extra_index_url or find_links:
                    cmd.extend(["--index-strategy", "unsafe-best-match"])
                cmd.extend(pkgs)
            else:
                cmd = [
                    str(py_exe),
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-input",
                    "--progress-bar",
                    "off",
                    "--target",
                    str(target_pydeps),
                    "--index-url",
                    idx_url,
                ]
                if find_links:
                    cmd.extend(["--find-links", find_links])
                if extra_index_url:
                    cmd.extend(["--extra-index-url", extra_index_url])
                cmd.extend(pkgs)
            proc = runner(
                cmd,
                **_pip_subprocess_kwargs(
                    env=env,
                    timeout=1200,
                    runner_is_injected=subprocess_runner is not None,
                ),
            )
            if proc.returncode == 0:
                installed_packages.extend(pkgs)
                return
            last_err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-400:]
        raise GptSovitsInstallError(f"{stage_label}失败：{last_err}")

    if need_torch:
        use_pinned_rocm_gfx1201 = (
            backend_kind == "rocm"
            and is_supported_rocm_gfx1201_gpu(_gpu_name)
            and not source_config.torch_index_url
            and (subprocess_runner is None or client is not None)
        )
        try:
            if use_pinned_rocm_gfx1201:
                wheel_dir, local_wheels = download_rocm_gfx1201_wheels(
                    root,
                    source_config=source_config,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                    client=client,
                )
                combined_rocm_specs = [str(p) for p in local_wheels] + list(remaining_specs)
                if "numpy" in remaining_missing:
                    combined_rocm_specs = [
                        ("numpy==1.26.4" if s == "numpy>=1.26,<2.0" else s)
                        for s in combined_rocm_specs
                    ]
                _run_pkg_install(
                    combined_rocm_specs,
                    pypi_indexes,
                    "正在安装已校验的 AMD R9700 (gfx1201) ROCm 10.0.0 PyTorch 与推理依赖",
                    find_links=str(wheel_dir),
                )
            else:
                torch_specs = _pinned_torch_specs_for_backend(backend_kind, torch_index, need_torch)
                # Install torch + remaining deps in one coherent resolution when possible so
                # x-transformers / torchmetrics cannot overwrite torch+cpu / torch+cu126 with PyPI torch.
                combined_specs = list(torch_specs) + list(remaining_specs)
                if remaining_specs:
                    _run_pkg_install(
                        combined_specs,
                        pypi_indexes,
                        f"正在安装 GPT-SoVITS 依赖与 PyTorch（{backend_kind.upper()}）",
                        extra_index_url=torch_index,
                    )
                else:
                    _run_pkg_install(
                        torch_specs,
                        [torch_index],
                        f"正在安装 PyTorch（{backend_kind.upper()}）",
                    )
        except GptSovitsInstallError:
            if eff_tier == "medium" and backend_kind != "cpu" and eff_allow_cpu_fallback:
                torch_fallback_used = True
                cpu_specs = _pinned_torch_specs_for_backend("cpu", DEFAULT_TORCH_CPU_INDEX, need_torch)
                _run_pkg_install(
                    list(cpu_specs) + list(remaining_specs),
                    pypi_indexes,
                    "GPU 版 PyTorch 安装失败，正在显式回退安装纯 CPU 版 PyTorch 与依赖",
                    extra_index_url=DEFAULT_TORCH_CPU_INDEX,
                )
            else:
                raise
    elif remaining_specs:
        _run_pkg_install(remaining_specs, pypi_indexes, "正在安装 GPT-SoVITS 推理依赖")

    probe_after = probe_gpt_sovits_python_runtime(
        py_exe,
        pydeps_dir=target_pydeps,
        use_cache=False,
    )
    if not probe_after["python_ready"]:
        raise GptSovitsInstallError(
            f"依赖安装后复检未通过：{probe_after.get('python_error') or probe_after['missing_python_deps']}"
        )

    worker_entry_probe: dict[str, Any] = {"ok": True, "skipped_mocked_runner": True}
    if subprocess_runner is None:
        worker_entry_probe = probe_gpt_sovits_worker_entry(
            py_exe,
            pydeps_dir=target_pydeps,
        )
        if not worker_entry_probe.get("ok"):
            raise GptSovitsInstallError(
                f"GPT-SoVITS 原生 worker 入口依赖实探失败：{worker_entry_probe.get('error') or '未知错误'}"
            )

    hw_probe = probe_gpt_sovits_hardware_for_install(
        py_exe,
        pydeps_dir=target_pydeps,
        tier=eff_tier,
        requested_backend=req_be,
        subprocess_runner=subprocess_runner,
        vendor_detector=vendor_detector,
    )
    if explicit_gpu and not hw_probe.gpu_supported and not eff_allow_cpu_fallback:
        raise GptSovitsInstallError(
            f"中档指定了 GPU 后端（{req_be.upper()}），但安装后硬件算子实探未通过（{hw_probe.detail}）；"
            "已拒绝静默回退 CPU。"
        )
    if amd_rocm_unverified_fallback:
        hw_probe.used_cpu_fallback = True
        hw_probe.fallback_hint_zh = (
            "检测到 AMD 显卡，但 Windows ROCm 校验清单尚未完成实机核验；"
            "当前已显式使用纯 CPU FP32 模式（未声明 ROCm 可用）。"
        )
    elif torch_fallback_used and not hw_probe.used_cpu_fallback:
        hw_probe.used_cpu_fallback = True
        hw_probe.fallback_hint_zh = (
            "GPU 版 PyTorch 安装失败，已自动回退为纯 CPU FP32 模式。"
        )
    return {
        "ok": True,
        "reused": False,
        "python_exe": str(py_exe),
        "pydeps_dir": str(target_pydeps),
        "hardware_probe": hw_probe.to_dict(),
        "worker_entry_probe": worker_entry_probe,
        "installed_packages": installed_packages,
    }


def install_gpt_sovits_assets(
    runtime_dir: str | Path,
    *,
    tier: str = "low",
    gpu_backend: str = "auto",
    model_dir: str | Path | None = None,
    source_config: GptSovitsSourceConfig | None = None,
    install_python_deps: bool = True,
    allow_host_fallback: bool | None = None,
    allow_cpu_fallback: bool | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressEventCallback | None = None,
    client: httpx.Client | None = None,
    subprocess_runner: SubprocessRunner | None = None,
    vendor_detector: Callable[[], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """End-to-end resumable installer for GPT-SoVITS v2ProPlus (low CPU / medium GPU).

    Guarantees:
    - Exclusive concurrency lock on ``<runtime_dir>/gpt_sovits_v2proplus/``.
    - Re-verifies and reuses existing valid environments before downloading.
    - Preserves ``.part`` resume files on cancellation/network error.
    - Never damages existing valid assets on failure or cancellation.
    - Never writes ``.gpt_sovits_ready.json`` until strict full verification passes.
    - Explicit GPU backend selection (``cuda``/``rocm``/``directml``) fails closed
      instead of silently falling back to CPU unless ``allow_cpu_fallback=True``.
    """
    cfg = source_config or GptSovitsSourceConfig.from_env(verify_sha256=True)
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    eff_tier = str(tier or "low").strip().lower()
    eff_backend = "cpu" if eff_tier == "low" else (str(gpu_backend or "auto").strip().lower() or "auto")
    explicit_gpu = eff_tier == "medium" and eff_backend in ("cuda", "rocm", "directml")
    eff_allow_cpu_fallback = (
        bool(allow_cpu_fallback) if allow_cpu_fallback is not None else (not explicit_gpu)
    )

    with acquire_gpt_sovits_install_lock(root):
        _check_cancelled(cancel_event)
        _emit_progress(
            progress_cb,
            stage="checking",
            percent=5.0,
            message_zh="正在复验现有 GPT-SoVITS 本地环境…",
        )

        # 1. Reuse-first strict verification of existing installation.
        pre_status = gpt_sovits_runtime_status(
            runtime_dir,
            model_dir=model_dir,
            source_config=cfg,
            verify_sha256=True,
            check_python_deps=True,
            allow_host_fallback=allow_host_fallback,
        )
        if pre_status["ready"]:
            hw_probe = probe_gpt_sovits_hardware_for_install(
                pre_status["python_exe"],
                pydeps_dir=pre_status.get("pydeps_dir") or None,
                tier=eff_tier,
                requested_backend=eff_backend,
                subprocess_runner=subprocess_runner,
                vendor_detector=vendor_detector,
            )
            if explicit_gpu and not hw_probe.gpu_supported and not eff_allow_cpu_fallback:
                raise GptSovitsInstallError(
                    f"中档指定了 GPU 后端（{eff_backend.upper()}），但现有环境硬件实探未通过（{hw_probe.detail}）；"
                    "已拒绝静默回退 CPU。"
                )
            write_gpt_sovits_ready_stamp(
                pre_status["runtime_dir"],
                digests=pre_status.get("weight_digests") or {},
                python_exe=str(pre_status.get("python_exe") or ""),
                pydeps_dir=str(pre_status.get("pydeps_dir") or ""),
                code_dir=str(pre_status.get("code_dir") or ""),
            )
            _emit_progress(
                progress_cb,
                stage="done",
                percent=100.0,
                message_zh="现有 GPT-SoVITS 环境校验通过，已直接复用。",
            )
            out = dict(pre_status)
            out["reused_existing"] = True
            out["hardware_probe"] = hw_probe.to_dict()
            return out

        # 2. Download & verify all 6 pinned weights + BERT JSONs.
        _emit_progress(
            progress_cb,
            stage="checking",
            percent=15.0,
            message_zh="正在准备 GPT-SoVITS v2ProPlus 权重文件…",
        )
        weights_meta = install_gpt_sovits_weights(
            runtime_dir,
            source_config=cfg,
            model_dir=model_dir,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            client=client,
        )

        # 3. Acquire & safely extract verified lean source code subset.
        _emit_progress(
            progress_cb,
            stage="extracting",
            percent=65.0,
            message_zh="正在准备 GPT-SoVITS 精简推理源码…",
        )
        code_meta = install_gpt_sovits_lean_code(
            runtime_dir,
            source_config=cfg,
            model_dir=model_dir,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            client=client,
        )

        # 4. Ensure isolated Python dependencies & hardware probe.
        deps_meta: dict[str, Any] = {}
        if install_python_deps:
            _emit_progress(
                progress_cb,
                stage="installing",
                percent=80.0,
                message_zh="正在检查并安装 GPT-SoVITS 私有 Python 依赖…",
            )
            deps_meta = ensure_gpt_sovits_python_deps(
                runtime_dir,
                source_config=cfg,
                tier=eff_tier,
                requested_backend=eff_backend,
                model_dir=model_dir,
                allow_host_fallback=allow_host_fallback,
                allow_cpu_fallback=eff_allow_cpu_fallback,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                client=client,
                subprocess_runner=subprocess_runner,
                vendor_detector=vendor_detector,
            )

        # 5. Final strict end-to-end verification before writing ready stamp.
        _check_cancelled(cancel_event)
        _emit_progress(
            progress_cb,
            stage="verifying",
            percent=95.0,
            message_zh="正在执行最终完整性与依赖复检…",
        )
        # Weights were already SHA-256 verified in step 2 (`weights_meta["digests"]`);
        # avoid re-hashing ~1.11 GB again in the same install transaction.
        weights_already_verified = bool(
            isinstance(weights_meta, Mapping)
            and weights_meta.get("ok")
            and weights_meta.get("digests")
        )
        final_status = gpt_sovits_runtime_status(
            runtime_dir,
            model_dir=model_dir,
            source_config=cfg,
            verify_sha256=not weights_already_verified,
            check_python_deps=True,
            allow_host_fallback=allow_host_fallback,
        )
        if weights_already_verified:
            merged_w_digests = dict(final_status.get("weight_digests") or {})
            merged_w_digests.update(dict(weights_meta.get("digests") or {}))
            final_status["weight_digests"] = merged_w_digests
        if not final_status["ready"]:
            stale_stamp = Path(final_status["runtime_dir"]) / GPT_SOVITS_READY_STAMP_NAME
            if stale_stamp.is_file():
                with contextlib.suppress(OSError):
                    stale_stamp.unlink()
            raise GptSovitsInstallError(
                f"GPT-SoVITS 安装后最终复检未通过：{final_status.get('reason_zh') or '未知原因'}"
            )

        hw_dict = deps_meta.get("hardware_probe") or probe_gpt_sovits_hardware_for_install(
            final_status["python_exe"],
            pydeps_dir=final_status.get("pydeps_dir") or None,
            tier=eff_tier,
            requested_backend=eff_backend,
            subprocess_runner=subprocess_runner,
            vendor_detector=vendor_detector,
        ).to_dict()
        if explicit_gpu and not hw_dict.get("gpu_supported") and not eff_allow_cpu_fallback:
            raise GptSovitsInstallError(
                f"中档指定了 GPU 后端（{eff_backend.upper()}），但硬件实探未通过（{hw_dict.get('detail') or 'GPU 不可用'}）；"
                "已拒绝写入就绪标记。"
            )

        write_gpt_sovits_ready_stamp(
            final_status["runtime_dir"],
            digests=final_status.get("weight_digests") or {},
            source_repo=cfg.repo_id,
            source_revision=cfg.revision,
            code_commit=str(code_meta.get("code_commit") or ""),
            python_exe=str(final_status.get("python_exe") or ""),
            pydeps_dir=str(final_status.get("pydeps_dir") or ""),
            code_dir=str(final_status.get("code_dir") or ""),
        )

        _emit_progress(
            progress_cb,
            stage="done",
            percent=100.0,
            message_zh="GPT-SoVITS v2ProPlus 安装与校验完成！",
        )
        result = dict(final_status)
        result["reused_existing"] = False
        result["weights_meta"] = weights_meta
        result["code_meta"] = code_meta
        result["deps_meta"] = deps_meta
        result["hardware_probe"] = hw_dict
        result["strict_private_python"] = is_strict_private_python_env(
            runtime_dir, model_dir=model_dir
        )
        return result


__all__ = [
    "AMD_ROCM_CANDIDATE_INDEXES",
    "DEFAULT_TORCH_CPU_INDEX",
    "DEFAULT_TORCH_CPU_SPECS",
    "DEFAULT_TORCH_CUDA128_INDEX",
    "DEFAULT_TORCH_CUDA_INDEX",
    "DEFAULT_TORCH_CUDA_SPECS",
    "DEFAULT_TORCH_ROCM_INDEX",
    "GPT_SOVITS_DOWNLOADS_DIR_NAME",
    "GPT_SOVITS_INSTALL_LOCK_NAME",
    "GPT_SOVITS_PIP_PACKAGES",
    "GptSovitsHardwareProbeResult",
    "GptSovitsInstallCancelled",
    "GptSovitsInstallError",
    "GptSovitsLockError",
    "GptSovitsWheelSpec",
    "PINNED_ROCM10_GFX1201_WHEELS",
    "acquire_gpt_sovits_install_lock",
    "download_file_resumable",
    "download_rocm_gfx1201_wheels",
    "ensure_gpt_sovits_python_deps",
    "install_gpt_sovits_assets",
    "install_gpt_sovits_lean_code",
    "install_gpt_sovits_weights",
    "is_supported_rocm_gfx1201_gpu",
    "probe_gpt_sovits_hardware_for_install",
    "probe_gpt_sovits_worker_entry",
    "safe_extract_lean_code_zip",
    "select_torch_install_index",
]
