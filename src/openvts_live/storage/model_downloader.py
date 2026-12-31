"""Turnkey STT model downloader (SenseVoice + Silero VAD) and OpenVoice V2 runtime status.

Pure Python (stdlib + ``httpx``, zero PySide6) so the CLI and the desktop UI share
one implementation. STT/VAD models are fetched from the official ``k2-fsa/sherpa-onnx``
GitHub release assets with SHA-256 verification and safe HTTPS redirects.

* **SenseVoice-Small int8** & **Silero VAD**: STT/VAD bundles.
* **OpenVoice V2 + MeloTTS**: installed into unified Python 3.11.9 via
  ``scripts/bootstrap_voicelab.ps1`` (non-commercial pretrained weights notice).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import hashlib
import importlib.util
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import sys
import tarfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from openvts_live.storage.download_sources import (
    STAGE_PROBING,
    install_http_log_redaction_filter,
)
from openvts_live.storage.source_speedtest import (
    SpeedtestCancelled,
    probe_client_factory_for_client,
    race_and_rank_sources,
    record_source_failure,
)

logger = logging.getLogger(__name__)

GITHUB_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
HF_MIRROR_BASE = "https://hf-mirror.com"
CN_GITHUB_MIRROR_PREFIXES: tuple[str, ...] = ("https://gh-proxy.com/",)

DOWNLOAD_DIR_NAME = ".downloads"
CHUNK_SIZE_BYTES = 4 * 1024 * 1024
MIN_PARALLEL_BYTES = 2 * 1024 * 1024
MAX_DOWNLOAD_WORKERS = 4
ARCHIVE_EXTRACT_SPACE_FACTOR = 3
_CHUNK_RETRY_ATTEMPTS = 3
MAX_HF_FILES = 1000
MAX_BUNDLE_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
MAX_TAR_MEMBERS = 5000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_AUTO_FAST_THRESHOLD_BPS = 256 * 1024
_PROGRESS_INTERVAL_SECONDS = 0.15

STAGE_DOWNLOADING = "downloading"
STAGE_EXTRACTING = "extracting"
STAGE_VERIFYING = "verifying"
STAGE_INSTALLING = "installing"
STAGE_DONE = "done"

ProgressCallback = Callable[[str, str, int, int, str], None]
ChunkProgressCallback = Callable[[Any, int], None]

_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.\-]*://)[^/\s:@?#]+:[^/\s@?#]+@")
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:key|api_key|apikey|password|token|access_token|auth|secret|cookie|"
    r"sig|signature)=)[^&#\s]+"
)


class ModelDownloadError(RuntimeError):
    """Raised when a voice model bundle cannot be downloaded or installed."""


class ModelArchiveError(ModelDownloadError):
    """Raised when a downloaded archive contains unsafe or invalid entries."""


class ModelDownloadCancelled(ModelDownloadError):
    """Raised when the caller cancels an in-flight download."""


@dataclass(frozen=True)
class ModelBundle:
    """Declarative description of one downloadable voice model bundle."""

    bundle_id: str
    kind: str
    label_zh: str
    target: str
    github_tag: str
    github_filename: str
    archive: bool
    archive_size: int | None
    required_groups: tuple[tuple[str, ...], ...]
    sha256: str | None = None
    hf_repo: str | None = None
    hf_revision: str | None = None
    hf_pinned_sha256: tuple[tuple[str, str], ...] = ()
    hf_skip_prefixes: tuple[str, ...] = ("test_wavs/",)
    hf_skip_names: tuple[str, ...] = (".gitattributes", "README.md")


SENSEVOICE_BUNDLE = ModelBundle(
    bundle_id="sensevoice",
    kind="stt",
    label_zh="听音识别",
    target="stt",
    github_tag="asr-models",
    github_filename="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
    archive=True,
    archive_size=165783878,
    required_groups=(
        ("model.int8.onnx", "model.onnx"),
        ("tokens.txt",),
    ),
    sha256="7305f7905bfcf77fa0b39388a313f3da35c68d971661a65475b56fb2162c8e63",
    hf_repo="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
    hf_revision="355f4d4884d8afd08aef04b9007a8556d7b463b2",
    hf_pinned_sha256=(
        (
            "model.int8.onnx",
            "12ca1a2ae7ecf3e0019ef2822307ee0b5cadc9196569e379b4c4026f8205276d",
        ),
        (
            "tokens.txt",
            "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        ),
    ),
)

SILERO_BUNDLE = ModelBundle(
    bundle_id="silero_vad",
    kind="vad",
    label_zh="听音识别",
    target="stt",
    github_tag="asr-models",
    github_filename="silero_vad.onnx",
    archive=False,
    archive_size=643854,
    required_groups=(("silero_vad.onnx",),),
    sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
)

VOICE_BUNDLES: tuple[ModelBundle, ...] = (SENSEVOICE_BUNDLE, SILERO_BUNDLE)
BUNDLES_BY_ID: dict[str, ModelBundle] = {bundle.bundle_id: bundle for bundle in VOICE_BUNDLES}


@dataclass(frozen=True)
class _Source:
    kind: str
    url: str
    label: str


@dataclass(frozen=True)
class _HfFile:
    path: str
    size: int | None
    sha256: str | None


class _BundleProgress:
    """Thread-safe per-chunk progress reporter for one bundle download."""

    def __init__(
        self,
        bundle: ModelBundle,
        total_bytes: int | None,
        callback: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> None:
        self._bundle = bundle
        self._total = max(0, int(total_bytes or 0))
        self._callback = callback
        self._cancel_event = cancel_event
        self._key_bytes: dict[Any, int] = {}
        self._done = 0
        self._lock = threading.Lock()
        self._last_emit = 0.0

    def report(self, key: Any, absolute_bytes: int) -> None:
        """Record the high-water byte count for one chunk/key (never double-counts)."""
        value = int(absolute_bytes)
        if value <= 0:
            return
        with self._lock:
            previous = self._key_bytes.get(key, 0)
            if value <= previous:
                return
            self._key_bytes[key] = value
            total_known = sum(self._key_bytes.values())
            self._done = min(self._total, total_known) if self._total > 0 else total_known
            now = time.monotonic()
            if now - self._last_emit < _PROGRESS_INTERVAL_SECONDS:
                return
            self._last_emit = now
            done = self._done
            total = self._total
        self._emit(done, total, STAGE_DOWNLOADING)

    def emit(self, stage: str, *, force: bool = False) -> None:
        if not force and self._callback is None:
            return
        with self._lock:
            done = self._done
            total = self._total
        self._emit(done, total, stage)

    def _emit(self, done: int, total: int, stage: str) -> None:
        callback = self._callback
        if callback is None:
            return
        with contextlib.suppress(Exception):
            callback(self._bundle.bundle_id, self._bundle.label_zh, done, total, stage)


def _redact_error(text: str) -> str:
    sanitized = _USERINFO_RE.sub(r"\1[REDACTED]@", str(text or ""))
    return _SECRET_QUERY_RE.sub(r"\1[REDACTED]", sanitized)


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _validate_relative_path(
    rel_path: str,
    *,
    error_cls: type[ModelDownloadError] = ModelDownloadError,
) -> PurePosixPath:
    """Strictly validate a relative POSIX path before touching the filesystem.

    Rejects empty paths, leading slashes, backslashes, Windows drive prefixes,
    any colon (NTFS ADS), ``.`` / ``..`` segments, top-level ``.downloads``,
    control characters, and reserved ``.part`` / ``.state.json`` suffixes.
    """
    raw = str(rel_path or "")
    if not raw or not raw.strip():
        raise error_cls("文件路径为空，已拒绝安装。")
    if raw.startswith("/") or raw.startswith("\\"):
        raise error_cls("文件路径不能以斜杠开头，已拒绝安装。")
    if "\\" in raw:
        raise error_cls("文件路径包含非法反斜杠，已拒绝安装。")
    if ":" in raw or _WINDOWS_DRIVE_RE.match(raw):
        raise error_cls("文件路径包含盘符或冒号，已拒绝安装。")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise error_cls("文件路径包含控制字符，已拒绝安装。")
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise error_cls("文件路径包含越界或空路径段，已拒绝安装。")
    if parts[0].lower() == DOWNLOAD_DIR_NAME:
        raise error_cls("文件路径不能写入临时下载目录，已拒绝安装。")
    filename = parts[-1]
    lower_name = filename.lower()
    if lower_name.endswith(".part") or lower_name.endswith(".state.json"):
        raise error_cls("文件路径使用了保留的临时文件后缀，已拒绝安装。")
    return PurePosixPath(*parts)


def _contained_path(root: Path, rel: PurePosixPath) -> Path:
    """Resolve ``root / rel`` and guarantee it stays inside ``root``."""
    root_resolved = root.resolve()
    dest = root.joinpath(*rel.parts)
    try:
        dest.resolve().relative_to(root_resolved)
    except ValueError:
        raise ModelDownloadError("文件路径越界，已拒绝写入。") from None
    return dest


def _find_silero_model_file(models_dir: str | Path | None) -> Path | None:
    if models_dir is None:
        return None
    root = Path(models_dir)
    if not root.is_dir():
        return None
    for candidate in (root / "silero_vad.onnx", root / "vad" / "silero_vad.onnx"):
        if _is_nonempty_file(candidate):
            return candidate
    matches = sorted(p for p in root.rglob("silero_vad.onnx") if _is_nonempty_file(p))
    return matches[0] if matches else None


def _pick_model_pair(directory: Path) -> tuple[Path, Path] | None:
    tokens_path = directory / "tokens.txt"
    if not _is_nonempty_file(tokens_path):
        return None
    for candidate_name in ("model.int8.onnx", "model.onnx"):
        candidate = directory / candidate_name
        if _is_nonempty_file(candidate):
            return candidate, tokens_path
    return None


def _find_sensevoice_pair(models_dir: str | Path | None) -> tuple[Path, Path] | None:
    if models_dir is None:
        return None
    root = Path(models_dir)
    if not root.is_dir():
        return None
    direct = _pick_model_pair(root)
    if direct is not None:
        return direct
    candidate_dirs = sorted(
        {
            path.parent
            for name in ("model.int8.onnx", "model.onnx")
            for path in root.rglob(name)
            if _is_nonempty_file(path)
        }
    )
    preferred = [d for d in candidate_dirs if "sense" in d.name.lower()]
    fallback = [
        d
        for d in candidate_dirs
        if "sense" not in d.name.lower() and "kokoro" not in d.name.lower()
    ]
    for directory in (*preferred, *fallback):
        found = _pick_model_pair(directory)
        if found is not None:
            return found
    return None


def voicelab_runtime_status(
    runtime_dir: str | Path | None,
    *,
    verify_deps: bool = False,
) -> dict[str, Any]:
    """Return compatibility runtime status (legacy OpenVoice V2 removed; reports CosyVoice3)."""
    _ = verify_deps
    root = Path(runtime_dir) if runtime_dir is not None else Path("./data/tts_runtime")

    gpu_available = False
    gpu_backend = "cpu"
    gpu_name: str | None = None
    try:
        from openvts_live.tts.gpu_runtime import detect_torch_gpu_runtime

        if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
            gpu_rt = detect_torch_gpu_runtime()
            gpu_available = bool(gpu_rt.available)
            gpu_backend = str(gpu_rt.backend)
            gpu_name = gpu_rt.gpu_name
    except Exception:
        pass

    from openvts_live.storage.cosyvoice3_assets import cosyvoice3_runtime_status
    from openvts_live.tts.cosyvoice_engine import is_cosyvoice_runtime_ready

    cosy3_status = cosyvoice3_runtime_status(root)
    cosy3_ready = bool(cosy3_status.get("ready"))
    moss_status: dict[str, Any] = {"ready": False, "removed": True}
    moss_ready = False
    legacy_cosy2_ready, cosy_src_ok, cosy_model_ok = is_cosyvoice_runtime_ready(root)

    if cosy3_ready:
        summary_zh = "高档 CosyVoice3-0.5B-2512 量化版（中/英独立后端）已就绪"
    else:
        summary_zh = "旧版 OpenVoice V2 + MeloTTS 已移除；请安装受支持的四档中/英文语音引擎"

    return {
        "runtime_dir": str(root),
        "ready": False,
        "removed": True,
        "stamp_ready": False,
        "checkpoints_ready": False,
        "missing_deps": [],
        "cosyvoice_ready": cosy3_ready,
        "cosyvoice3_ready": cosy3_ready,
        "cosyvoice3_status": cosy3_status,
        "moss_nano_ready": moss_ready,
        "moss_nano_status": moss_status,
        "legacy_cosyvoice2_ready": legacy_cosy2_ready,
        "cosyvoice_source_ready": cosy_src_ok,
        "cosyvoice_model_ready": cosy_model_ok,
        "languages_ready": {"ZH": False, "EN": False},
        "gpu_available": gpu_available,
        "gpu_backend": gpu_backend,
        "gpu_name": gpu_name,
        "summary_zh": summary_zh,
        "license_notice": "",
    }


def get_voice_model_readiness(
    tts_dir: str | Path,
    stt_dir: str | Path,
    *,
    probe_tts: bool = True,
    audio_config: Any = None,
) -> dict[str, Any]:
    """Return structured readiness for GPT-SoVITS v2ProPlus (TTS) and SenseVoice/Silero (STT)."""
    tts_path = Path(tts_dir)
    stt_path = Path(stt_dir)
    if probe_tts:
        from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

        def _opt(name: str) -> Any:
            return getattr(audio_config, name, None) if audio_config is not None else None

        gsv_status = gpt_sovits_runtime_status(
            tts_path,
            model_dir=_opt("tts_gpt_sovits_model_dir"),
            offline_dir=_opt("tts_gpt_sovits_offline_dir"),
            code_dir=_opt("tts_gpt_sovits_code_dir"),
            python_exe=_opt("tts_gpt_sovits_python_exe"),
            pydeps_dir=_opt("tts_gpt_sovits_pydeps_dir"),
            verify_sha256=False,
        )
        gsv_ready = bool(gsv_status.get("ready"))
        vl_ready = False
        moss_ready = False
        tts_ready = gsv_ready
    else:
        gsv_status = {"ready": False}
        gsv_ready = False
        vl_ready = False
        moss_ready = False
        tts_ready = False
    stt_ready = _find_sensevoice_pair(stt_path) is not None
    vad_ready = _find_silero_model_file(stt_path) is not None

    missing: list[str] = []
    if not stt_ready:
        missing.append("sensevoice")
    if not vad_ready:
        missing.append("silero_vad")

    stt_all_ready = not missing
    if stt_all_ready and tts_ready:
        summary_zh = "语音合成（GPT-SoVITS v2ProPlus）与听音识别已就绪"
    else:
        parts: list[str] = []
        if not probe_tts:
            parts.append("已跳过外部语音运行目录探测")
        elif not tts_ready:
            parts.append("GPT-SoVITS v2ProPlus 语音引擎尚未就绪")
        if not stt_all_ready:
            parts.append("听音识别未下载")
        summary_zh = "，".join(parts) or "语音组件未就绪"

    voice_deps_dir = str(tts_path / "deps")
    voice_manifest_exists = (
        (tts_path / "deps" / "voice-dependencies.json").is_file() if probe_tts else False
    )
    return {
        "tts_dir": str(tts_path),
        "stt_dir": str(stt_path),
        "voice_deps_dir": voice_deps_dir,
        "tts_probe_skipped": not probe_tts,
        "voice_env_guard": {
            "deps_dir": voice_deps_dir,
            "manifest_present": voice_manifest_exists,
            "tts_probe_skipped": not probe_tts,
            "gpt_sovits_ready": gsv_ready,
            "gpt_sovits_status": gsv_status,
            "moss_ready": moss_ready,
            "voicelab_ready": vl_ready,
            "fallback_only": False,
        },
        "gpt_sovits_ready": gsv_ready,
        "tts_ready": tts_ready,
        "stt_ready": stt_ready,
        "vad_ready": vad_ready,
        "stt_all_ready": stt_all_ready,
        "all_ready": bool(stt_all_ready and tts_ready),
        "missing_bundles": missing,
        "summary_zh": summary_zh,
        "tts_status_zh": (
            "已跳过外部路径探测" if not probe_tts else ("已就绪" if tts_ready else "尚未安装")
        ),
        "stt_status_zh": "已就绪" if stt_all_ready else "未下载",
    }


def normalize_mirror_mode(mode: str | None = None) -> str:
    """Normalize ``OPENVTS_MIRROR_MODE`` / CLI mirror selection to auto|cn|global."""
    value = (mode or os.environ.get("OPENVTS_MIRROR_MODE") or "auto").strip().lower()
    if value in ("cn", "china", "domestic"):
        return "cn"
    if value in ("global", "international", "overseas"):
        return "global"
    return "auto"


def normalize_github_mirror_prefix(prefix: str) -> str:
    """Validate an ``https://`` GitHub mirror prefix (same guard as launch_app.py)."""
    text = str(prefix or "").strip()
    if not text:
        return ""
    value = text if "://" in text else "https://" + text
    if not value.endswith("/"):
        value += "/"
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError("GitHub 镜像地址不能包含空白或控制字符。")
    parts = urlsplit(value)
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise ValueError("GitHub 镜像地址必须使用 https://")
    if parts.username is not None or parts.password is not None:
        raise ValueError("GitHub 镜像地址不能包含用户名或密码。")
    if parts.query or parts.fragment or "?" in value or "#" in value or "=" in value:
        raise ValueError("GitHub 镜像地址不能包含查询参数或片段。")
    return value


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    ipv4_mapped = getattr(ip, "ipv4_mapped", None)
    if ipv4_mapped is not None:
        return _is_blocked_ip(ipv4_mapped)
    # Block every non-global range (loopback, private, link-local, unspecified,
    # reserved, multicast, RFC 6598 CGNAT 100.64.0.0/10, documentation ranges...).
    return not ip.is_global


def _resolve_host_ips(hostname: str) -> list[str]:
    addresses: list[str] = []
    for info in socket.getaddrinfo(hostname, None):
        sockaddr = info[4]
        if sockaddr and sockaddr[0]:
            addresses.append(str(sockaddr[0]))
    return addresses


def _is_blocked_redirect_host(
    hostname: str,
    *,
    resolver: Callable[[str], list[str]] | None = None,
) -> bool:
    """Return True when a redirect host must be rejected (fail-closed).

    Literal IPs are checked directly. Hostnames require DNS resolution via
    ``_resolve_host_ips`` (injectable ``resolver`` for tests); DNS failures
    fail closed so an unresolvable hostname cannot bypass the SSRF guard.
    """
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        return _is_blocked_ip(literal)
    resolve = resolver or _resolve_host_ips
    try:
        addresses = resolve(host)
    except Exception:
        return True
    if not addresses:
        return True
    for address in addresses:
        candidate = str(address).split("%", 1)[0]
        try:
            parsed = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if _is_blocked_ip(parsed):
            return True
    return False


def _validate_redirect_target(
    location: str,
    *,
    base_url: str,
    resolver: Callable[[str], list[str]] | None = None,
) -> None:
    target = urljoin(base_url, str(location or "").strip())
    parsed = urlsplit(target)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ModelDownloadError("下载地址尝试跳转到不安全的连接，已拒绝。")
    if parsed.username is not None or parsed.password is not None:
        raise ModelDownloadError("下载地址不能包含用户名或密码，已拒绝。")
    if _is_blocked_redirect_host(parsed.hostname or "", resolver=resolver):
        raise ModelDownloadError("下载地址尝试跳转到本机或内网地址，已拒绝。")


def _validate_response_redirect(response: httpx.Response) -> None:
    """httpx response hook: reject TLS-downgrade and localhost/private redirects."""
    if not response.has_redirect_location:
        return
    location = response.headers.get("location", "")
    request = getattr(response, "request", None)
    base_url = str(request.url) if request is not None else ""
    _validate_redirect_target(location, base_url=base_url)


def _parse_content_range(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    match = _CONTENT_RANGE_RE.search(value)
    if match is None:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total = -1 if match.group(3) == "*" else int(match.group(3))
    return start, end, total


def _probe_remote_file(
    client: httpx.Client,
    url: str,
) -> tuple[int | None, bool]:
    """Return ``(total_size, range_supported)`` using a tiny ranged GET."""
    with (
        contextlib.suppress(Exception),
        client.stream("GET", url, headers={"Range": "bytes=0-0"}) as resp,
    ):
        if resp.status_code == 206:
            parsed = _parse_content_range(resp.headers.get("content-range"))
            if parsed is not None and parsed[2] > 0:
                return parsed[2], True
            return None, True
        if resp.status_code == 200:
            length = resp.headers.get("content-length")
            if length and length.isdigit():
                return int(length), False
            return None, False
    return None, False


def _probe_download_speed(
    client: httpx.Client,
    url: str,
    *,
    sample_bytes: int = 256 * 1024,
    timeout: float = 5.0,
) -> float | None:
    """Measure a short ranged GET throughput (bytes/sec) for auto mirror ordering."""
    started = time.perf_counter()
    received = 0
    try:
        with client.stream(
            "GET",
            url,
            headers={"Range": f"bytes=0-{max(1, sample_bytes) - 1}"},
            timeout=timeout,
        ) as resp:
            if resp.status_code not in (200, 206):
                return None
            for chunk in resp.iter_bytes(65536):
                received += len(chunk)
                if received >= sample_bytes:
                    break
                if time.perf_counter() - started > timeout:
                    break
    except Exception:
        if received <= 0:
            return None
    elapsed = max(1e-6, time.perf_counter() - started)
    return received / elapsed if received > 0 else None


def _verify_file_sha256(
    path: Path, expected_sha256: str | None, *, cancel_event: threading.Event | None = None
) -> None:
    if not expected_sha256:
        return
    expected = str(expected_sha256).strip().lower()
    if not _SHA256_HEX_RE.fullmatch(expected):
        raise ModelDownloadError("文件校验信息无效，已拒绝安装。")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消校验")
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ModelDownloadError("文件校验失败（内容与预期不一致），已拒绝安装。")


def _github_release_url(bundle: ModelBundle) -> str:
    return f"{GITHUB_RELEASE_BASE}/{bundle.github_tag}/{bundle.github_filename}"


def _hf_source_probe_url(bundle: ModelBundle, repo: str) -> str:
    revision = bundle.hf_revision or "main"
    for rel_path, _digest in bundle.hf_pinned_sha256:
        clean = str(rel_path or "").strip("/")
        if clean:
            return f"{HF_MIRROR_BASE}/{repo}/resolve/{revision}/{quote(clean, safe='/')}"
    return f"{HF_MIRROR_BASE}/api/models/{repo}/tree/{revision}?recursive=true"


def _source_probe_url(bundle: ModelBundle, source: _Source) -> str:
    if source.kind == "hf_mirror":
        return _hf_source_probe_url(bundle, source.url)
    return source.url


def _build_source_candidates(
    bundle: ModelBundle,
    mirror_mode: str | None,
    *,
    client: httpx.Client | None,
    probe_fn: Callable[[str], float | None] | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    progress_detail_callback: Callable[[dict[str, Any]], None] | None = None,
    session_cache: dict[str, Any] | None = None,
    cache_key: str | None = None,
) -> list[_Source]:
    """Return ordered download sources honoring mirror mode and HTTPS guard."""
    github_url = _github_release_url(bundle)
    explicit = os.environ.get("OPENVTS_GITHUB_MIRROR", "").strip()
    explicit_prefixes: list[str] = []
    if explicit:
        explicit_prefixes.append(normalize_github_mirror_prefix(explicit))

    if explicit_prefixes:
        mirror_sources = [
            _Source("github", prefix + github_url, "国内加速下载")
            for prefix in explicit_prefixes
        ]
    else:
        mirror_sources = [
            _Source("github", prefix + github_url, "国内加速下载")
            for prefix in CN_GITHUB_MIRROR_PREFIXES
            if prefix
        ]
    hf_sources = (
        [_Source("hf_mirror", bundle.hf_repo, "语音包镜像")] if bundle.hf_repo else []
    )
    official = [_Source("github", github_url, "官方下载")]

    if explicit_prefixes:
        global_order = official + mirror_sources + hf_sources
        cn_order = mirror_sources + hf_sources + official
        auto_cn_order = mirror_sources + hf_sources + official
    else:
        global_order = official + hf_sources + mirror_sources
        cn_order = hf_sources + mirror_sources + official
        # Official GitHub stays reachable (albeit slow) in many networks, while
        # third-party proxies can stall; try official before proxy mirrors in auto.
        auto_cn_order = hf_sources + official + mirror_sources

    mode = normalize_mirror_mode(mirror_mode)
    if mode == "global":
        return global_order
    if mode == "cn":
        return cn_order
    if probe_fn is not None:
        # Backward-compatible injectable single-probe contract used by legacy tests.
        try:
            speed = probe_fn(github_url)
        except Exception:
            speed = None
        if speed is not None and speed >= _AUTO_FAST_THRESHOLD_BPS:
            return global_order
        return auto_cn_order

    base_sources = list(auto_cn_order)
    if explicit_prefixes:
        # User-configured custom GitHub mirror keeps top priority (no reordering).
        return base_sources
    probe_urls: list[str] = []
    sources_by_probe_url: dict[str, list[_Source]] = {}
    for source in base_sources:
        probe_url = _source_probe_url(bundle, source)
        if not probe_url:
            continue
        if probe_url not in sources_by_probe_url:
            probe_urls.append(probe_url)
            sources_by_probe_url[probe_url] = []
        sources_by_probe_url[probe_url].append(source)
    if len(probe_urls) < 2:
        return base_sources

    def _on_probe_event(event: dict[str, Any]) -> None:
        event_name = str(event.get("event") or "")
        if event_name not in ("start", "source_done", "complete", "cache_hit"):
            return
        done = int(event.get("done") or 0)
        total = int(event.get("total") or 0)
        if progress_callback is not None:
            with contextlib.suppress(Exception):
                progress_callback(
                    bundle.bundle_id,
                    bundle.label_zh,
                    done,
                    total,
                    STAGE_PROBING,
                )
        if progress_detail_callback is not None:
            detail = dict(event)
            detail["bundle_id"] = bundle.bundle_id
            detail["label_zh"] = bundle.label_zh
            detail["stage"] = STAGE_PROBING
            with contextlib.suppress(Exception):
                progress_detail_callback(detail)

    probe_client_factory = probe_client_factory_for_client(client)
    key = cache_key or f"model_downloader:{bundle.bundle_id}"
    try:
        summary = race_and_rank_sources(
            probe_urls,
            cancel_event=cancel_event,
            allow_insecure_http=False,
            session_cache=session_cache,
            cache_key=key,
            progress_callback=_on_probe_event,
            client_factory=probe_client_factory,
        )
    except SpeedtestCancelled as exc:
        raise ModelDownloadCancelled("已取消测速下载源。") from exc
    if not summary.ordered_urls:
        return base_sources
    ordered_sources: list[_Source] = []
    for probe_url in summary.ordered_urls:
        for source in sources_by_probe_url.get(probe_url, ()):
            if source not in ordered_sources:
                ordered_sources.append(source)
    for source in base_sources:
        if source not in ordered_sources:
            ordered_sources.append(source)
    return ordered_sources


def _download_single_range_once(
    client: httpx.Client,
    url: str,
    part_path: Path,
    start: int,
    end: int,
    *,
    cancel_event: threading.Event | None,
    abort_event: threading.Event,
    on_progress: ChunkProgressCallback | None,
) -> None:
    headers = {"Range": f"bytes={start}-{end}"}
    expected = end - start + 1
    written = 0
    key = ("chunk", start, end)
    with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code != 206:
            raise ModelDownloadError(f"服务器未按分段返回数据（HTTP {resp.status_code}）")
        parsed = _parse_content_range(resp.headers.get("content-range"))
        if parsed is None or parsed[0] != start or parsed[1] != end:
            raise ModelDownloadError("服务器返回的分段范围不正确，已中止下载。")
        with open(part_path, "r+b") as handle:
            handle.seek(start)
            for chunk in resp.iter_bytes(65536):
                if cancel_event is not None and cancel_event.is_set():
                    raise ModelDownloadCancelled("已取消下载")
                if abort_event.is_set():
                    raise _DownloadAborted()
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if on_progress is not None:
                    on_progress(key, written)
    if written != expected:
        raise ModelDownloadError(
            f"分段下载不完整（期望 {expected} 字节，实际 {written} 字节）"
        )


def _download_single_range(
    client: httpx.Client,
    url: str,
    part_path: Path,
    start: int,
    end: int,
    *,
    cancel_event: threading.Event | None,
    abort_event: threading.Event,
    on_progress: ChunkProgressCallback | None,
) -> None:
    last_error: Exception | None = None
    for attempt in range(_CHUNK_RETRY_ATTEMPTS):
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        if abort_event.is_set():
            raise _DownloadAborted()
        try:
            _download_single_range_once(
                client,
                url,
                part_path,
                start,
                end,
                cancel_event=cancel_event,
                abort_event=abort_event,
                on_progress=on_progress,
            )
            return
        except (ModelDownloadCancelled, _DownloadAborted):
            raise
        except Exception as exc:
            last_error = exc
            if attempt + 1 < _CHUNK_RETRY_ATTEMPTS:
                time.sleep(min(2.0, 0.5 * (attempt + 1)))
    raise last_error or ModelDownloadError("分段下载失败")


class _DownloadAborted(Exception):
    """Internal signal used to stop sibling range workers after one fails."""


def _download_parallel_ranges(
    client: httpx.Client,
    url: str,
    part_path: Path,
    state_path: Path,
    total_size: int,
    *,
    cancel_event: threading.Event | None,
    on_progress: ChunkProgressCallback | None,
    max_workers: int,
) -> None:
    ranges = [
        (start, min(start + CHUNK_SIZE_BYTES - 1, total_size - 1))
        for start in range(0, total_size, CHUNK_SIZE_BYTES)
    ]
    done_chunks: set[int] = set()
    if part_path.exists() and state_path.exists():
        with contextlib.suppress(Exception):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                isinstance(state, dict)
                and state.get("source_url") == url
                and int(state.get("total", -1)) == total_size
                and part_path.stat().st_size == total_size
            ):
                done_chunks = {
                    int(idx)
                    for idx in state.get("done", [])
                    if 0 <= int(idx) < len(ranges)
                }
    if done_chunks and part_path.exists() and part_path.stat().st_size == total_size:
        if on_progress is not None:
            for idx in sorted(done_chunks):
                start, end = ranges[idx]
                on_progress(("chunk", start, end), end - start + 1)
    else:
        with open(part_path, "wb") as handle:
            handle.truncate(total_size)
        done_chunks = set()

    lock = threading.Lock()

    def _write_state() -> None:
        state_tmp = state_path.with_name(state_path.name + ".tmp")
        state_tmp.write_text(
            json.dumps(
                {
                    "total": total_size,
                    "done": sorted(done_chunks),
                    "source_url": url,
                }
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp, state_path)

    with lock:
        _write_state()

    pending = [idx for idx in range(len(ranges)) if idx not in done_chunks]
    abort_event = threading.Event()

    def _worker(idx: int) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        if abort_event.is_set():
            raise _DownloadAborted()
        start, end = ranges[idx]
        try:
            _download_single_range(
                client,
                url,
                part_path,
                start,
                end,
                cancel_event=cancel_event,
                abort_event=abort_event,
                on_progress=on_progress,
            )
        except ModelDownloadCancelled:
            raise
        except Exception:
            if abort_event.is_set():
                raise _DownloadAborted() from None
            raise
        with lock:
            done_chunks.add(idx)
            _write_state()

    workers = max(1, min(int(max_workers), len(pending))) if pending else 0
    if workers == 0:
        return
    first_error: Exception | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, idx) for idx in pending]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except _DownloadAborted:
                continue
            except ModelDownloadCancelled:
                abort_event.set()
                if cancel_event is not None and cancel_event.is_set():
                    raise
                if first_error is None:
                    raise
                continue
            except Exception as exc:
                abort_event.set()
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def _download_sequential(
    client: httpx.Client,
    url: str,
    part_path: Path,
    *,
    cancel_event: threading.Event | None,
    on_progress: ChunkProgressCallback | None,
    expected_total: int | None,
) -> None:
    key = ("stream", str(part_path))
    for attempt in range(2):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if expected_total is not None and existing > expected_total:
            part_path.unlink(missing_ok=True)
            existing = 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        restart = False
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416 and existing > 0 and expected_total == existing:
                return
            if resp.status_code not in (200, 206):
                raise ModelDownloadError(f"下载失败（HTTP {resp.status_code}）")
            if resp.status_code == 206:
                parsed = _parse_content_range(resp.headers.get("content-range"))
                expected_start = existing if existing > 0 else 0
                if parsed is None or parsed[0] != expected_start:
                    restart = True
                else:
                    written = expected_start
                    mode = "ab" if existing > 0 else "wb"
            else:
                written = 0
                mode = "wb"
            if not restart:
                with open(part_path, mode) as handle:
                    for chunk in resp.iter_bytes(65536):
                        if cancel_event is not None and cancel_event.is_set():
                            raise ModelDownloadCancelled("已取消下载")
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if on_progress is not None:
                            on_progress(key, written)
                return
        if attempt == 1:
            raise ModelDownloadError("服务器返回了无效的分段续传响应。")
        part_path.unlink(missing_ok=True)


def _download_with_resume(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    total_hint: int | None,
    cancel_event: threading.Event | None,
    on_progress: ChunkProgressCallback | None,
    max_workers: int = MAX_DOWNLOAD_WORKERS,
) -> int:
    """Stream ``url`` into ``<dest>.part`` with Range resume, then rename atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    state_path = dest_path.with_name(dest_path.name + ".part.state.json")
    pinned_total = int(total_hint) if total_hint is not None and int(total_hint) > 0 else None
    try:
        small_known = (
            pinned_total is not None
            and pinned_total < MIN_PARALLEL_BYTES
            and not part_path.exists()
        )
        if small_known:
            effective_total = pinned_total
            _download_sequential(
                client,
                url,
                part_path,
                cancel_event=cancel_event,
                on_progress=on_progress,
                expected_total=effective_total,
            )
        else:
            probe_total, range_supported = _probe_remote_file(client, url)
            if (
                pinned_total is not None
                and probe_total is not None
                and probe_total != pinned_total
            ):
                raise ModelDownloadError(
                    f"文件大小不匹配（期望 {pinned_total} 字节，实际 {probe_total} 字节）"
                )
            effective_total = (
                pinned_total
                if pinned_total is not None
                else (probe_total if probe_total and probe_total > 0 else None)
            )
            if (
                range_supported
                and effective_total is not None
                and effective_total >= MIN_PARALLEL_BYTES
                and int(max_workers) > 1
            ):
                _download_parallel_ranges(
                    client,
                    url,
                    part_path,
                    state_path,
                    effective_total,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    max_workers=int(max_workers),
                )
            else:
                _download_sequential(
                    client,
                    url,
                    part_path,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                    expected_total=effective_total,
                )
        actual = part_path.stat().st_size if part_path.exists() else 0
        if actual <= 0:
            raise ModelDownloadError("下载的文件为空")
        if effective_total is not None and actual != effective_total:
            raise ModelDownloadError(
                f"下载文件大小不匹配（期望 {effective_total} 字节，实际 {actual} 字节）"
            )
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        os.replace(part_path, dest_path)
        with contextlib.suppress(OSError):
            state_path.unlink()
        return actual
    except ModelDownloadCancelled:
        with contextlib.suppress(OSError):
            part_path.unlink()
        with contextlib.suppress(OSError):
            state_path.unlink()
        raise
    except BaseException:
        # Keep .part / state files for a retry; bundle cleanup removes them
        # once the source is abandoned.
        raise


def _download_with_retry(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    total_hint: int | None,
    cancel_event: threading.Event | None,
    on_progress: ChunkProgressCallback | None,
    max_workers: int = MAX_DOWNLOAD_WORKERS,
) -> int:
    last_error: Exception | None = None
    for attempt in range(_CHUNK_RETRY_ATTEMPTS):
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        try:
            return _download_with_resume(
                client,
                url,
                dest_path,
                total_hint=total_hint,
                cancel_event=cancel_event,
                on_progress=on_progress,
                max_workers=max_workers,
            )
        except ModelDownloadCancelled:
            raise
        except Exception as exc:
            last_error = exc
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消下载") from exc
            if attempt + 1 < _CHUNK_RETRY_ATTEMPTS:
                time.sleep(min(2.0, 0.5 * (attempt + 1)))
    raise last_error or ModelDownloadError("下载失败")


def _validate_tar_member(member: tarfile.TarInfo) -> None:
    raw_name = (member.name or "").strip()
    if not raw_name or raw_name in (".", "./"):
        return
    _validate_relative_path(raw_name, error_cls=ModelArchiveError)
    if member.issym() or member.islnk():
        raise ModelArchiveError("压缩包包含符号链接，已拒绝安装。")
    if not (member.isfile() or member.isdir()):
        raise ModelArchiveError("压缩包包含不安全的文件类型，已拒绝安装。")


def _safe_extract_tar(
    archive_path: Path,
    staging_dir: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> None:
    """Validate every member, then extract regular files/directories only."""
    staging_root = staging_dir.resolve()
    with tarfile.open(archive_path, "r:bz2") as archive:
        members = archive.getmembers()
        if len(members) > MAX_TAR_MEMBERS:
            raise ModelArchiveError("压缩包文件数量异常，已拒绝安装。")
        total_size = 0
        for member in members:
            _validate_tar_member(member)
            if member.isfile():
                total_size += max(0, int(member.size))
                if total_size > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise ModelArchiveError("压缩包解压后体积异常，已拒绝安装。")
        for member in members:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消下载")
            raw_name = (member.name or "").strip()
            if not raw_name or raw_name in (".", "./"):
                continue
            rel = _validate_relative_path(raw_name, error_cls=ModelArchiveError)
            dest = staging_dir.joinpath(*rel.parts)
            try:
                dest.resolve().relative_to(staging_root)
            except ValueError:
                raise ModelArchiveError("压缩包包含越界路径，已拒绝安装。") from None
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ModelArchiveError("无法读取压缩包内的文件。")
            with extracted, open(dest, "wb") as out:
                shutil.copyfileobj(extracted, out, 1024 * 1024)


def _bundle_payload_ok(bundle: ModelBundle, root: Path) -> bool:
    if not root.is_dir():
        return False
    for group in bundle.required_groups:
        if not any(_is_nonempty_file(root / name) for name in group):
            return False
    return True


def _verify_bundle_payload(bundle: ModelBundle, root: Path) -> None:
    if not root.is_dir():
        raise ModelDownloadError("下载内容不完整。")
    for group in bundle.required_groups:
        if not any(_is_nonempty_file(root / name) for name in group):
            raise ModelDownloadError(f"下载内容缺少必要文件：{' / '.join(group)}")


def _locate_payload_root(bundle: ModelBundle, staging_dir: Path) -> Path:
    candidates = [p for p in staging_dir.iterdir() if p.is_dir()]
    candidates.append(staging_dir)
    for candidate in candidates:
        if _bundle_payload_ok(bundle, candidate):
            return candidate
    for name in ("tokens.txt", "voices.bin", "silero_vad.onnx", "model.int8.onnx", "model.onnx"):
        for match in staging_dir.rglob(name):
            candidate = match.parent
            if _bundle_payload_ok(bundle, candidate):
                return candidate
    return staging_dir


def _move_path(src: Path, dest: Path) -> None:
    try:
        os.replace(src, dest)
    except OSError:
        shutil.move(str(src), str(dest))


def _move_payload_into_target(
    bundle: ModelBundle,
    payload_root: Path,
    target_dir: Path,
    downloads_dir: Path,
) -> None:
    """Swap staged payload into ``target_dir`` with backup/rollback on failure."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if payload_root.resolve() == target_dir.resolve():
        return
    backup_dir = downloads_dir / f"backup-{bundle.bundle_id}-{uuid.uuid4().hex[:8]}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    staged_items = list(payload_root.iterdir())
    payload_names = {item.name for item in staged_items}

    extra_conflicts: list[str] = []
    if "model.int8.onnx" in payload_names and "model.onnx" not in payload_names:
        # Avoid a stale float model shadowing model.int8.onnx in _discover_kokoro_files.
        extra_conflicts.append("model.onnx")

    moved: list[tuple[str, bool]] = []
    placed_new: list[str] = []
    try:
        for name in extra_conflicts:
            dest = target_dir / name
            if dest.exists():
                _move_path(dest, backup_dir / name)
                moved.append((name, True))
        for item in staged_items:
            dest = target_dir / item.name
            had_existing = dest.exists()
            if had_existing:
                _move_path(dest, backup_dir / item.name)
            moved.append((item.name, had_existing))
            _move_path(item, dest)
            placed_new.append(item.name)
    except BaseException:
        for name in reversed(placed_new):
            dest = target_dir / name
            with contextlib.suppress(OSError):
                if dest.is_dir():
                    shutil.rmtree(dest, ignore_errors=True)
                else:
                    dest.unlink(missing_ok=True)
        for name, had_existing in reversed(moved):
            if not had_existing:
                continue
            backup = backup_dir / name
            dest = target_dir / name
            if not backup.exists():
                continue
            with contextlib.suppress(OSError):
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest, ignore_errors=True)
                    else:
                        dest.unlink(missing_ok=True)
                _move_path(backup, dest)
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _cleanup_downloads_dir(downloads_dir: Path) -> None:
    with contextlib.suppress(Exception):
        if downloads_dir.exists():
            shutil.rmtree(downloads_dir, ignore_errors=True)
    with contextlib.suppress(OSError):
        if downloads_dir.exists() and not any(downloads_dir.iterdir()):
            downloads_dir.rmdir()


def _unlink_partial_files(downloads_dir: Path) -> None:
    if not downloads_dir.is_dir():
        return
    patterns = ("*.part", "*.part.state.json", "*.part.state.json.tmp")
    for pattern in patterns:
        for path in list(downloads_dir.glob(pattern)):
            with contextlib.suppress(OSError):
                path.unlink()


def _list_hf_files(
    client: httpx.Client,
    bundle: ModelBundle,
    repo: str,
) -> list[_HfFile]:
    revision = bundle.hf_revision or "main"
    url = f"{HF_MIRROR_BASE}/api/models/{repo}/tree/{revision}?recursive=true"
    resp = client.get(url, timeout=30.0)
    if resp.status_code != 200:
        raise ModelDownloadError(f"无法读取镜像文件列表（HTTP {resp.status_code}）")
    try:
        data = resp.json()
    except ValueError as exc:
        raise ModelDownloadError("镜像返回了无法识别的文件列表。") from exc
    if not isinstance(data, list):
        raise ModelDownloadError("镜像返回了无法识别的文件列表。")
    pinned: dict[str, str] = {}
    for rel_path, digest in bundle.hf_pinned_sha256:
        normalized = str(digest or "").strip().lower()
        if not _SHA256_HEX_RE.fullmatch(normalized):
            raise ModelDownloadError("内置文件校验信息无效，已拒绝下载。")
        pinned[str(rel_path)] = normalized
    files: list[_HfFile] = []
    total_bytes = 0
    for entry in data:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        raw_path = str(entry.get("path") or "")
        posix = _validate_relative_path(raw_path)
        if any(raw_path.startswith(prefix) for prefix in bundle.hf_skip_prefixes):
            continue
        if posix.name in bundle.hf_skip_names:
            continue
        size_value = entry.get("size")
        size = (
            int(size_value)
            if isinstance(size_value, int) and size_value >= 0
            else None
        )
        if size is not None and size > MAX_BUNDLE_TOTAL_BYTES:
            raise ModelDownloadError("镜像文件体积超出安全上限，已拒绝下载。")
        mirror_sha256: str | None = None
        lfs = entry.get("lfs")
        if isinstance(lfs, dict):
            oid = str(lfs.get("oid") or "").strip().lower()
            if _SHA256_HEX_RE.fullmatch(oid):
                mirror_sha256 = oid
        pinned_sha256 = pinned.get(raw_path)
        if pinned_sha256 is not None:
            sha256: str | None = pinned_sha256
        else:
            if _hf_requires_sha256(raw_path, size) and mirror_sha256 is None:
                raise ModelDownloadError("镜像缺少文件校验信息，已拒绝下载。")
            sha256 = mirror_sha256
        files.append(_HfFile(path=raw_path, size=size, sha256=sha256))
        if len(files) > MAX_HF_FILES:
            raise ModelDownloadError("镜像文件数量超出安全上限，已拒绝下载。")
        total_bytes += size or 0
        if total_bytes > MAX_BUNDLE_TOTAL_BYTES:
            raise ModelDownloadError("镜像文件总体积超出安全上限，已拒绝下载。")
    if not files:
        raise ModelDownloadError("镜像中没有可用文件。")
    present_paths = {hf_file.path for hf_file in files}
    missing_pinned = [path for path in pinned if path not in present_paths]
    if missing_pinned:
        raise ModelDownloadError("镜像文件列表缺少已校验文件，已拒绝下载。")
    return files


def _hf_requires_sha256(path: str, size: int | None) -> bool:
    """Unpinned binary or large/unknown-size HF files must carry a SHA-256 digest."""
    suffix = PurePosixPath(path).suffix.lower()
    return suffix in (".onnx", ".bin") or size is None or size >= MIN_PARALLEL_BYTES


def _install_from_archive(
    bundle: ModelBundle,
    target_dir: Path,
    downloads_dir: Path,
    url: str,
    *,
    client: httpx.Client,
    cancel_event: threading.Event | None,
    progress_callback: ProgressCallback | None,
    max_workers: int,
) -> None:
    progress = _BundleProgress(bundle, bundle.archive_size, progress_callback, cancel_event)
    archive_path = downloads_dir / bundle.github_filename
    progress.emit(STAGE_DOWNLOADING, force=True)
    _download_with_retry(
        client,
        url,
        archive_path,
        total_hint=bundle.archive_size,
        cancel_event=cancel_event,
        on_progress=progress.report,
        max_workers=max_workers,
    )
    progress.emit(STAGE_EXTRACTING, force=True)
    _verify_file_sha256(archive_path, bundle.sha256)
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            extracted_total = sum(
                max(0, int(member.size)) for member in archive if member.isfile()
            )
    except (OSError, tarfile.TarError) as exc:
        raise ModelDownloadError(f"无法读取归档目录以核对解压空间：{exc}") from exc
    if extracted_total > 0:
        from openvts_live.storage.storage_policy import StorageError, ensure_storage_ready

        try:
            ensure_storage_ready(
                target_dir,
                extracted_total,
                purpose=f"解压语音模型（{bundle.label_zh}）",
                reserve_bytes=16 * 1024 * 1024,
            )
        except StorageError as exc:
            with contextlib.suppress(OSError):
                archive_path.unlink(missing_ok=True)
            raise ModelDownloadError(str(exc)) from exc
    staging_dir = downloads_dir / f"staging-{bundle.bundle_id}-{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        _safe_extract_tar(archive_path, staging_dir, cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        payload_root = _locate_payload_root(bundle, staging_dir)
        progress.emit(STAGE_VERIFYING, force=True)
        _verify_bundle_payload(bundle, payload_root)
        progress.emit(STAGE_INSTALLING, force=True)
        _move_payload_into_target(bundle, payload_root, target_dir, downloads_dir)
        progress.emit(STAGE_DONE, force=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        with contextlib.suppress(OSError):
            archive_path.unlink()


def _install_single_file(
    bundle: ModelBundle,
    target_dir: Path,
    downloads_dir: Path,
    url: str,
    *,
    client: httpx.Client,
    cancel_event: threading.Event | None,
    progress_callback: ProgressCallback | None,
    max_workers: int,
) -> None:
    progress = _BundleProgress(bundle, bundle.archive_size, progress_callback, cancel_event)
    progress.emit(STAGE_DOWNLOADING, force=True)
    staged_path = downloads_dir / bundle.github_filename
    _download_with_retry(
        client,
        url,
        staged_path,
        total_hint=bundle.archive_size,
        cancel_event=cancel_event,
        on_progress=progress.report,
        max_workers=max_workers,
    )
    progress.emit(STAGE_VERIFYING, force=True)
    if not _is_nonempty_file(staged_path):
        raise ModelDownloadError("下载的文件为空")
    _verify_file_sha256(staged_path, bundle.sha256)
    progress.emit(STAGE_INSTALLING, force=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    os.replace(staged_path, target_dir / bundle.github_filename)
    progress.emit(STAGE_DONE, force=True)


def _download_hf_small_files(
    client: httpx.Client,
    repo: str,
    revision: str,
    files: list[_HfFile],
    staging_dir: Path,
    *,
    pinned_sha256: dict[str, str],
    cancel_event: threading.Event | None,
    on_progress: ChunkProgressCallback | None,
    max_workers: int,
) -> None:
    abort_event = threading.Event()

    def _download_one(hf_file: _HfFile) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        if abort_event.is_set():
            raise _DownloadAborted()
        rel = _validate_relative_path(hf_file.path)
        dest = _contained_path(staging_dir, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded = quote(hf_file.path, safe="/")
        url = f"{HF_MIRROR_BASE}/{repo}/resolve/{revision}/{encoded}"
        part_path = dest.with_name(dest.name + ".part")
        key = ("stream", str(part_path))
        last_error: Exception | None = None
        for attempt in range(_CHUNK_RETRY_ATTEMPTS):
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消下载")
            if abort_event.is_set():
                raise _DownloadAborted()
            try:
                written = 0
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        raise ModelDownloadError(f"下载失败（HTTP {resp.status_code}）")
                    with open(part_path, "wb") as handle:
                        for chunk in resp.iter_bytes(65536):
                            if cancel_event is not None and cancel_event.is_set():
                                raise ModelDownloadCancelled("已取消下载")
                            if abort_event.is_set():
                                raise _DownloadAborted()
                            if not chunk:
                                continue
                            handle.write(chunk)
                            written += len(chunk)
                            if on_progress is not None:
                                on_progress(key, written)
                actual = part_path.stat().st_size if part_path.exists() else 0
                if actual <= 0:
                    raise ModelDownloadError("下载的文件为空")
                if hf_file.size is not None and actual != hf_file.size:
                    raise ModelDownloadError(
                        f"文件大小不匹配（期望 {hf_file.size} 字节，实际 {actual} 字节）"
                    )
                pinned_sha = pinned_sha256.get(hf_file.path)
                if pinned_sha:
                    # Pinned local digest always wins over mirror-supplied metadata.
                    _verify_file_sha256(part_path, pinned_sha)
                elif hf_file.sha256:
                    _verify_file_sha256(part_path, hf_file.sha256)
                elif _hf_requires_sha256(hf_file.path, hf_file.size):
                    raise ModelDownloadError("镜像缺少文件校验信息，已拒绝下载。")
                os.replace(part_path, dest)
                return
            except (ModelDownloadCancelled, _DownloadAborted):
                with contextlib.suppress(OSError):
                    part_path.unlink()
                raise
            except Exception as exc:
                last_error = exc
                with contextlib.suppress(OSError):
                    part_path.unlink()
                if abort_event.is_set():
                    raise _DownloadAborted() from None
                if attempt + 1 < _CHUNK_RETRY_ATTEMPTS:
                    time.sleep(min(2.0, 0.5 * (attempt + 1)))
        raise last_error or ModelDownloadError("下载失败")

    workers = max(1, min(int(max_workers), len(files)))
    first_error: Exception | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, hf_file) for hf_file in files]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except _DownloadAborted:
                continue
            except ModelDownloadCancelled:
                abort_event.set()
                if cancel_event is not None and cancel_event.is_set():
                    raise
                if first_error is None:
                    raise
                continue
            except Exception as exc:
                abort_event.set()
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def _install_from_hf(
    bundle: ModelBundle,
    target_dir: Path,
    downloads_dir: Path,
    repo: str,
    *,
    client: httpx.Client,
    cancel_event: threading.Event | None,
    progress_callback: ProgressCallback | None,
    max_workers: int,
) -> None:
    revision = bundle.hf_revision or "main"
    pinned_sha256 = {path: digest for path, digest in bundle.hf_pinned_sha256}
    files = _list_hf_files(client, bundle, repo)
    total_bytes = sum(hf_file.size or 0 for hf_file in files)
    if total_bytes > 0:
        from openvts_live.storage.storage_policy import StorageError, ensure_storage_ready

        try:
            ensure_storage_ready(
                target_dir,
                total_bytes,
                purpose=f"下载语音模型（{bundle.label_zh}）",
                reserve_bytes=32 * 1024 * 1024,
            )
        except StorageError as exc:
            raise ModelDownloadError(str(exc)) from exc
    progress = _BundleProgress(bundle, total_bytes or None, progress_callback, cancel_event)
    staging_dir = downloads_dir / f"staging-{bundle.bundle_id}-{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        progress.emit(STAGE_DOWNLOADING, force=True)
        small_files = [
            hf_file
            for hf_file in files
            if hf_file.size is not None and 0 < hf_file.size < MIN_PARALLEL_BYTES
        ]
        small_paths = {hf_file.path for hf_file in small_files}
        large_files = [hf_file for hf_file in files if hf_file.path not in small_paths]
        for hf_file in large_files:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消下载")
            rel = _validate_relative_path(hf_file.path)
            dest = _contained_path(staging_dir, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            encoded = quote(hf_file.path, safe="/")
            url = f"{HF_MIRROR_BASE}/{repo}/resolve/{revision}/{encoded}"
            _download_with_retry(
                client,
                url,
                dest,
                total_hint=hf_file.size,
                cancel_event=cancel_event,
                on_progress=progress.report,
                max_workers=max_workers,
            )
            pinned_sha = pinned_sha256.get(hf_file.path)
            if pinned_sha:
                # Pinned local digest always wins over mirror-supplied metadata.
                _verify_file_sha256(dest, pinned_sha)
            elif hf_file.sha256:
                _verify_file_sha256(dest, hf_file.sha256)
            elif _hf_requires_sha256(hf_file.path, hf_file.size):
                raise ModelDownloadError("镜像缺少文件校验信息，已拒绝下载。")
        if small_files:
            _download_hf_small_files(
                client,
                repo,
                revision,
                small_files,
                staging_dir,
                pinned_sha256=pinned_sha256,
                cancel_event=cancel_event,
                on_progress=progress.report,
                max_workers=max_workers,
            )
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelled("已取消下载")
        progress.emit(STAGE_VERIFYING, force=True)
        _verify_bundle_payload(bundle, staging_dir)
        progress.emit(STAGE_INSTALLING, force=True)
        _move_payload_into_target(bundle, staging_dir, target_dir, downloads_dir)
        progress.emit(STAGE_DONE, force=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _install_bundle(
    bundle: ModelBundle,
    target_dir: Path,
    *,
    mirror_mode: str | None,
    cancel_event: threading.Event | None,
    progress_callback: ProgressCallback | None,
    client: httpx.Client,
    probe_fn: Callable[[str], float | None] | None,
    max_workers: int,
    session_cache: dict[str, Any] | None = None,
    progress_detail_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    from openvts_live.storage.storage_policy import StorageError, ensure_storage_ready

    try:
        archive_bytes = int(bundle.archive_size or 0)
        required_bytes = (
            archive_bytes * ARCHIVE_EXTRACT_SPACE_FACTOR if bundle.archive else archive_bytes
        )
        if bundle.archive and required_bytes <= 0:
            required_bytes = 1024 * 1024 * 1024
        ensure_storage_ready(
            target_dir,
            required_bytes,
            purpose=f"下载语音模型（{bundle.label_zh}）",
            reserve_bytes=32 * 1024 * 1024,
        )
    except StorageError as exc:
        raise ModelDownloadError(str(exc)) from exc
    target_dir.mkdir(parents=True, exist_ok=True)
    downloads_dir = target_dir / DOWNLOAD_DIR_NAME
    downloads_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    bundle_cache_key = f"model_downloader:{bundle.bundle_id}"
    try:
        sources = _build_source_candidates(
            bundle,
            mirror_mode,
            client=client,
            probe_fn=probe_fn,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            progress_detail_callback=progress_detail_callback,
            session_cache=session_cache,
            cache_key=bundle_cache_key,
        )
        for source in sources:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelled("已取消下载")
            try:
                if source.kind == "hf_mirror":
                    _install_from_hf(
                        bundle,
                        target_dir,
                        downloads_dir,
                        source.url,
                        client=client,
                        cancel_event=cancel_event,
                        progress_callback=progress_callback,
                        max_workers=max_workers,
                    )
                elif bundle.archive:
                    _install_from_archive(
                        bundle,
                        target_dir,
                        downloads_dir,
                        source.url,
                        client=client,
                        cancel_event=cancel_event,
                        progress_callback=progress_callback,
                        max_workers=max_workers,
                    )
                else:
                    _install_single_file(
                        bundle,
                        target_dir,
                        downloads_dir,
                        source.url,
                        client=client,
                        cancel_event=cancel_event,
                        progress_callback=progress_callback,
                        max_workers=max_workers,
                    )
                return
            except ModelDownloadCancelled:
                raise
            except Exception as exc:
                safe = _redact_error(str(exc))
                errors.append(f"{source.label}: {safe}")
                logger.warning(
                    "Voice model source failed (%s / %s): %s",
                    bundle.bundle_id,
                    source.label,
                    safe,
                )
                record_source_failure(
                    session_cache,
                    bundle_cache_key,
                    _source_probe_url(bundle, source),
                )
                _unlink_partial_files(downloads_dir)
                continue
        raise ModelDownloadError("；".join(errors) or "所有下载地址都失败了。")
    finally:
        _cleanup_downloads_dir(downloads_dir)


def _select_bundles(only: str) -> list[ModelBundle]:
    value = (only or "all").strip().lower()
    if value in ("all", "both", "stt"):
        return [SENSEVOICE_BUNDLE, SILERO_BUNDLE]
    if value == "tts":
        return []
    raise ValueError(f"Unsupported 'only' selector: {only!r} (expected all|stt|tts)")


def _selection_ready(only: str, readiness: dict[str, Any]) -> bool:
    if only == "tts":
        return bool(readiness.get("tts_ready"))
    if only == "stt":
        return bool(readiness.get("stt_ready") and readiness.get("vad_ready"))
    return bool(readiness.get("stt_ready") and readiness.get("vad_ready"))


def download_missing_voice_models(
    *,
    tts_dir: str | Path,
    stt_dir: str | Path,
    only: str = "all",
    mirror_mode: str | None = None,
    force: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    progress_detail_callback: Callable[[dict[str, Any]], None] | None = None,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
    probe_fn: Callable[[str], float | None] | None = None,
    timeout_seconds: float = 60.0,
    max_workers: int = MAX_DOWNLOAD_WORKERS,
    probe_tts: bool = True,
) -> dict[str, Any]:
    """Download and install any missing voice model bundles.

    Returns a structured report with ``success``, ``downloaded``, ``skipped``,
    ``failed``, ``cancelled``, ``errors``, ``readiness`` and ``message_zh``.
    """
    install_http_log_redaction_filter()
    selected = _select_bundles(only)
    normalized_only = (only or "all").strip().lower()
    if normalized_only in ("both",):
        normalized_only = "all"
    tts_path = Path(tts_dir)
    stt_path = Path(stt_dir)
    targets = {"tts": tts_path, "stt": stt_path}

    readiness = (
        get_voice_model_readiness(tts_path, stt_path)
        if probe_tts
        else get_voice_model_readiness(tts_path, stt_path, probe_tts=False)
    )
    ready_map = {
        "sensevoice": bool(readiness["stt_ready"]),
        "silero_vad": bool(readiness["vad_ready"]),
    }
    to_download = [b for b in selected if force or not ready_map.get(b.bundle_id, False)]
    skipped = [b.bundle_id for b in selected if b not in to_download]

    report: dict[str, Any] = {
        "success": False,
        "cancelled": False,
        "downloaded": [],
        "skipped": skipped,
        "failed": [],
        "errors": {},
        "readiness": readiness,
        "message_zh": "",
    }

    owns_client = client is None
    http_client = client
    lock_root = stt_path.parent
    if stt_path.name.lower() == "stt" and stt_path.parent.name.lower() == "models":
        lock_root = stt_path.parent.parent
    elif stt_path.name.lower() == "data":
        lock_root = stt_path
    if http_client is None:
        http_client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            transport=transport,
            event_hooks={"response": [_validate_response_redirect]},
        )
    op_token: str | None = None
    try:
        from openvts_live.storage.storage_policy import StorageError, acquire_operation_lock

        try:
            op_token = acquire_operation_lock(lock_root, "model_download")
        except StorageError as exc:
            if owns_client:
                http_client.close()
            report["failed"].append("_operation_lock")
            report["errors"]["_operation_lock"] = str(exc)
            report["message_zh"] = str(exc)
            return report
    except Exception:
        op_token = None
    try:
        session_cache: dict[str, Any] = {}
        for bundle in to_download:
            if cancel_event is not None and cancel_event.is_set():
                report["cancelled"] = True
                report["message_zh"] = "已取消下载。"
                break
            try:
                _install_bundle(
                    bundle,
                    targets[bundle.target],
                    mirror_mode=mirror_mode,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    progress_detail_callback=progress_detail_callback,
                    client=http_client,
                    probe_fn=probe_fn,
                    max_workers=max_workers,
                    session_cache=session_cache,
                )
                report["downloaded"].append(bundle.bundle_id)
            except ModelDownloadCancelled:
                report["cancelled"] = True
                report["message_zh"] = "已取消下载。"
                break
            except Exception as exc:
                safe = _redact_error(str(exc))
                report["failed"].append(bundle.bundle_id)
                report["errors"][bundle.bundle_id] = safe
                logger.warning(
                    "Failed to download voice bundle %s: %s", bundle.bundle_id, safe
                )
    finally:
        if owns_client:
            http_client.close()
        if op_token is not None:
            from openvts_live.storage.storage_policy import release_operation_lock

            release_operation_lock(lock_root, op_token)

    final_readiness = (
        get_voice_model_readiness(tts_path, stt_path)
        if probe_tts
        else get_voice_model_readiness(tts_path, stt_path, probe_tts=False)
    )
    report["readiness"] = final_readiness
    selection_ok = _selection_ready(normalized_only, final_readiness)
    report["success"] = bool(
        not report["cancelled"] and not report["failed"] and selection_ok
    )
    if report["success"]:
        report["message_zh"] = (
            "语音包已就绪，可以直接开播了！"
            if report["downloaded"]
            else "声音与识别已就绪"
        )
    elif report["cancelled"]:
        report["message_zh"] = "已取消下载。"
    elif report["failed"]:
        first_error = next(iter(report["errors"].values()), "")
        report["message_zh"] = f"语音包下载失败：{first_error}"
    else:
        report["message_zh"] = final_readiness["summary_zh"]
    return report


async def download_missing_voice_models_async(**kwargs: Any) -> dict[str, Any]:
    """Async wrapper around :func:`download_missing_voice_models` for the desktop UI."""
    return await asyncio.to_thread(
        functools.partial(download_missing_voice_models, **kwargs)
    )


__all__ = [
    "BUNDLES_BY_ID",
    "MAX_BUNDLE_TOTAL_BYTES",
    "MAX_HF_FILES",
    "MAX_TAR_MEMBERS",
    "SENSEVOICE_BUNDLE",
    "SILERO_BUNDLE",
    "VOICE_BUNDLES",
    "ModelArchiveError",
    "ModelBundle",
    "ModelDownloadCancelled",
    "ModelDownloadError",
    "download_missing_voice_models",
    "download_missing_voice_models_async",
    "get_voice_model_readiness",
    "normalize_github_mirror_prefix",
    "normalize_mirror_mode",
    "voicelab_runtime_status",
]
