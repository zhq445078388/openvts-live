"""Standalone IndexTTS 2.5 Q8_0 (audio.cpp) asset manager & preflight (`xhigh` tier).

Pure-Python at import/status time (zero ``torch``, zero GPU initialization, zero
``LoadLibrary`` execution). Manages the isolated ``<runtime_dir>/indextts25/`` layout:

- ``models/IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf`` (single GGUF embedding all 10
  weight groups and 11 sidecar config/tokenizer files; no extra Python/hf_cache)
- ``runtime_cpu/libs/audiocpp.dll`` + GGML CPU DLLs (from ``audio.cpp v0.9.10-preview`` lib- package)
- ``runtime_vulkan/libs/audiocpp.dll`` + GGML Vulkan DLLs (optional; candidate/unverified)
- ``runtime_cpu/libs/soxr.dll`` (app-private LGPL-2.1-or-later resampler DLL, auto-provisioned from bundle/offline/verified source)
- ``refs/`` (optional reference cache; original sample rate is preserved directly)
- ``ready.json`` (portable relative-path manifest recording SHA-256, verification flags, version, license notice)

Design rules:
- Configurable mirrors/internal/custom URLs via ``Indextts25SourceConfig``,
  ``OPENVTS_INDEXTTS25_*``, ``HF_ENDPOINT``, ``OPENVTS_GITHUB_MIRROR``, and
  ``OPENVTS_MIRROR_MODE`` while always enforcing size + SHA-256 integrity checks.
- Atomic staging with backup/rollback so failed, cancelled, or mismatched installs
  never damage a previously working installation or ``ready.json``.
- Never bundles or auto-distributes restricted weights; exposes mandatory bilibili
  model license notice constants for explicit user installation / local import.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import struct
import threading
import uuid
import wave
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from openvts_live.storage._io_utils import (
    DEFAULT_COPY_BUFFER_BYTES as _COPY_BUFFER_BYTES,
)
from openvts_live.storage._io_utils import (
    MAX_GGUF_KEY_BYTES as _MAX_GGUF_KEY_BYTES,
)
from openvts_live.storage._io_utils import (
    atomic_write_json as _io_atomic_write_json,
)
from openvts_live.storage._io_utils import (
    read_gguf_string as _io_read_gguf_string,
)
from openvts_live.storage._io_utils import (
    read_gguf_u32 as _io_read_gguf_u32,
)
from openvts_live.storage._io_utils import (
    read_gguf_u64 as _io_read_gguf_u64,
)
from openvts_live.storage._io_utils import (
    replace_with_retry as _replace_with_retry,
)
from openvts_live.storage._io_utils import (
    resolve_relative_under_root as _resolve_relative_under_root,
)
from openvts_live.storage._io_utils import (
    sha256_file as _io_sha256_file,
)
from openvts_live.storage._io_utils import (
    skip_or_read_gguf_value as _io_skip_or_read_gguf_value,
)
from openvts_live.storage.download_sources import (
    normalize_mirror_mode,
    redact_source_url,
)

INDEXTTS25_ENGINE_FAMILY = "indextts25_gguf"
INDEXTTS25_SUBDIR_NAME = "indextts25"
INDEXTTS25_MODELS_SUBDIR_PARTS: tuple[str, ...] = ("models", "IndexTTS2.5-GGUF")
INDEXTTS25_RUNTIME_CPU_SUBDIR = "runtime_cpu"
INDEXTTS25_RUNTIME_VULKAN_SUBDIR = "runtime_vulkan"
INDEXTTS25_REFS_SUBDIR = "refs"
INDEXTTS25_REFS_16K_SUBDIR_PARTS: tuple[str, ...] = ("refs", "16k")
INDEXTTS25_READY_STAMP_NAME = "ready.json"
INDEXTTS25_READY_SCHEMA_VERSION = 1

INDEXTTS25_EXPECTED_SAMPLE_RATE = 22050
INDEXTTS25_ENCODER_RATE_HZ = 16000
INDEXTTS25_FAMILY_ARG = "index_tts2"
INDEXTTS25_VARIANT = "2.5"
INDEXTTS25_DEFAULT_MODEL_ID = "indextts2_5"

INDEXTTS25_HF_REPO = "audio-cpp/audio.cpp-gguf"
INDEXTTS25_HF_REVISION = "b0cc520b36ebcf0434a97184224a670677379895"
INDEXTTS25_MODEL_FILENAME = "index-tts2_5-q8_0.gguf"
DEFAULT_INDEXTTS25_MODEL_URL = (
    f"https://huggingface.co/{INDEXTTS25_HF_REPO}/resolve/"
    f"{INDEXTTS25_HF_REVISION}/IndexTTS2.5-GGUF/{INDEXTTS25_MODEL_FILENAME}"
)
DEFAULT_INDEXTTS25_MODEL_MIRROR_URL = (
    "https://www.modelscope.cn/models/HereIsMark/audio.cpp-gguf/resolve/master/"
    f"IndexTTS2.5-GGUF/{INDEXTTS25_MODEL_FILENAME}"
)
DEFAULT_INDEXTTS25_MODEL_SIZE_BYTES = 3_502_960_096
DEFAULT_INDEXTTS25_MODEL_SHA256 = (
    "d1ab7b5c3f5ecf2bcd285753be76c7290b0a54939a76b7c39e8f886f80cf6b5c"
)

AUDIOCPP_RELEASE_TAG = "v0.9.10-preview"
AUDIOCPP_RELEASE_URL_PREFIX = (
    f"https://github.com/0xShug0/audio.cpp/releases/download/{AUDIOCPP_RELEASE_TAG}/"
)
DEFAULT_CPU_RUNTIME_ZIP_FILENAME = "audio-v0.9.10-preview-lib-windows-x64-cpu-portable.zip"
DEFAULT_CPU_RUNTIME_ZIP_URL = (
    f"{AUDIOCPP_RELEASE_URL_PREFIX}{DEFAULT_CPU_RUNTIME_ZIP_FILENAME}"
)
DEFAULT_CPU_RUNTIME_ZIP_SIZE_BYTES = 20_777_394
DEFAULT_CPU_RUNTIME_ZIP_SHA256 = (
    "fe928234e4437b6be457268bcb547d0ee6f43574991bc5b7dfecc7501e2d4300"
)

DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME = "audio-v0.9.10-preview-lib-windows-x64-vulkan-portable.zip"
DEFAULT_VULKAN_RUNTIME_ZIP_URL = (
    f"{AUDIOCPP_RELEASE_URL_PREFIX}{DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME}"
)
DEFAULT_VULKAN_RUNTIME_ZIP_SIZE_BYTES = 38_079_849
DEFAULT_VULKAN_RUNTIME_ZIP_SHA256 = (
    "c03f4965f3669685ab8b35d3dfbec0d1af619dd615d45cb1c91cb9dc1b2bd321"
)

# App-private libsoxr DLL (LGPL-2.1-or-later, dynamically linked by audio.cpp at runtime).
DEFAULT_SOXR_ZIP_FILENAME = "libsoxr_0.1.3-2_msvc17.zip"
DEFAULT_SOXR_ZIP_URL = (
    "https://github.com/ShiftMediaProject/soxr/releases/download/0.1.3-2/"
    f"{DEFAULT_SOXR_ZIP_FILENAME}"
)
DEFAULT_SOXR_ZIP_SIZE_BYTES = 1_351_421
DEFAULT_SOXR_ZIP_SHA256 = (
    "1c2177da4871f1713b666f576f83be649980b66d783723d9572a0ffffe67fe26"
)
DEFAULT_SOXR_DLL_SHA256 = (
    "3614f7703a5e48dce72cc0726390782287779195149657f87963792f37e76791"
)
INDEXTTS25_SOXR_LICENSE = "LGPL-2.1-or-later"

# Native C API SDK (zero HTTP server): audiocpp.dll lives either in <rt>/libs/ or <rt>/.
REQUIRED_CPU_RUNTIME_FILES: tuple[str, ...] = ("audiocpp.dll",)
REQUIRED_CPU_RUNTIME_GLOBS: tuple[str, ...] = ()
REQUIRED_VULKAN_EXTRA_FILES: tuple[str, ...] = ()
# Legacy bin- layout marker (recognized for diagnostics only; never launched as HTTP server).
LEGACY_BIN_SERVER_FILENAME = "audiocpp_server.exe"

INDEXTTS25_LICENSE_VERSION = "bilibili-indextts25-v1"
INDEXTTS25_RUNTIME_LICENSE = "Apache-2.0"
INDEXTTS25_MODEL_LICENSE_NAME = "bilibili 模型使用许可协议（非 OSI）"
INDEXTTS25_LICENSE_NOTICE_ZH = (
    "许可提示：IndexTTS-2.5 模型权重受《bilibili 模型使用许可协议》（非 OSI 开源协议）约束："
    "（1）月活用户（MAU）超过 1 亿或上一自然年收入超过 1 亿元人民币的实体须单独申请商业许可；"
    "（2）不得使用模型输出训练或改进其他商业 AI 模型；"
    "（3）基于该模型的衍生发布须明确声明与 bilibili 无背书关系；"
    "（4）争议适用中华人民共和国法律并提交上海仲裁。"
    "配套 audio.cpp 运行时采用 Apache-2.0 许可。"
    "本应用不默认打包或分发受限模型权重，模型仅由用户显式下载安装或本地导入。"
)

INDEXTTS25_TESTED_BOUNDARIES_ZH: tuple[str, ...] = (
    "CPU 中文（ZH）离线合成路径已在本机真实模型上实测通过（单条约 20–30 秒，22050 Hz 单声道 WAV）。",
    "Vulkan 仅具备 AMD R9700 冒烟证据（约 9 秒），其他型号 GPU 尚未验证，状态保持 candidate/unverified。",
    "EN / JP 语言路径尚未单独完成真实模型实测验证，输出质量不作已验证承诺。",
    "流式输出为句/段级分段合成（segment-level），非 token 级波形增量；不支持原生笑声/吸气副语言标签。",
    "audio.cpp v0.9.10-preview（ABI 0x800, index_tts2）协议仅接收参考音频（v2.5 CamPPlus），无参考配文（ref_text/reference_text/prompt_text）输入项；声线包中的 ref_text 仅只读保留供高档 CosyVoice3 等引擎使用，不会拼入朗读正文。",
)

STATUS_PASS = "pass"
STATUS_DEGRADED = "degraded"
STATUS_MISSING = "missing"
STATUS_UNVERIFIED = "unverified"

Indextts25BackendKind = Literal["cpu", "vulkan"]
ProgressCallback = Callable[[str, int, int, str], None]

_ENV_PREFIX = "OPENVTS_INDEXTTS25_"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_ZIP_ENTRIES = 1024
_MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_HF_MIRROR_DEFAULT = "https://hf-mirror.com"
_CN_GITHUB_MIRROR_PREFIX = "https://gh-proxy.com/"

_PE_MACHINE_AMD64 = 0x8664
_GGUF_SCALAR_SIZES: dict[int, int] = {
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


class Indextts25AssetError(RuntimeError):
    """Structured error for IndexTTS 2.5 validation, download, or import."""

    code: str = "indextts25_asset_error"

    def __init__(self, message: str, *, code: str | None = None, user_message: str = "") -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.user_message = user_message or message


class Indextts25CancelledError(Indextts25AssetError):
    code = "indextts25_cancelled"


class Indextts25ValidationError(Indextts25AssetError):
    code = "indextts25_validation_failed"


class Indextts25SourceNotConfiguredError(Indextts25AssetError):
    code = "indextts25_source_not_configured"


@dataclass(frozen=True, slots=True)
class Indextts25SourceConfig:
    """Configurable artifact sources, mirrors, and per-source integrity pins.

    Custom non-default URLs must supply matching ``*_sha256`` (and size when
    verifying) so integrity verification is never silently bypassed.
    """

    model_url: str = DEFAULT_INDEXTTS25_MODEL_URL
    model_filename: str = INDEXTTS25_MODEL_FILENAME
    model_size_bytes: int | None = DEFAULT_INDEXTTS25_MODEL_SIZE_BYTES
    model_sha256: str = DEFAULT_INDEXTTS25_MODEL_SHA256

    cpu_runtime_url: str = DEFAULT_CPU_RUNTIME_ZIP_URL
    cpu_runtime_filename: str = DEFAULT_CPU_RUNTIME_ZIP_FILENAME
    cpu_runtime_size_bytes: int | None = DEFAULT_CPU_RUNTIME_ZIP_SIZE_BYTES
    cpu_runtime_sha256: str = DEFAULT_CPU_RUNTIME_ZIP_SHA256

    vulkan_runtime_url: str = DEFAULT_VULKAN_RUNTIME_ZIP_URL
    vulkan_runtime_filename: str = DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME
    vulkan_runtime_size_bytes: int | None = DEFAULT_VULKAN_RUNTIME_ZIP_SIZE_BYTES
    vulkan_runtime_sha256: str = DEFAULT_VULKAN_RUNTIME_ZIP_SHA256

    soxr_url: str = DEFAULT_SOXR_ZIP_URL
    soxr_filename: str = DEFAULT_SOXR_ZIP_FILENAME
    soxr_size_bytes: int | None = DEFAULT_SOXR_ZIP_SIZE_BYTES
    soxr_sha256: str = DEFAULT_SOXR_ZIP_SHA256

    backend: Indextts25BackendKind = "cpu"
    offline_dir: str = ""
    mirror_mode: str = "auto"
    hf_endpoint: str = ""
    github_mirror: str = ""
    allow_insecure_http: bool = False
    verify_hashes: bool = True

    @classmethod
    def from_env_and_mapping(
        cls,
        overrides: Mapping[str, Any] | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> Indextts25SourceConfig:
        src_env = os.environ if env is None else env
        data = dict(overrides or {})

        def _pick_str(keys: Sequence[str], env_name: str, default: str = "") -> str:
            for key in keys:
                if key in data and data[key] is not None:
                    val = str(data[key]).strip()
                    if val:
                        return val
            return str(src_env.get(env_name) or default).strip()

        def _pick_int(keys: Sequence[str], env_name: str, default: int | None) -> int | None:
            raw: Any = None
            for key in keys:
                if key in data and data[key] is not None and str(data[key]).strip() != "":
                    raw = data[key]
                    break
            if raw is None:
                raw = src_env.get(env_name)
            if raw is None or str(raw).strip() == "":
                return default
            try:
                val = int(raw)
                return val if val > 0 else None
            except (TypeError, ValueError):
                return default

        def _pick_bool(keys: Sequence[str], env_name: str, default: bool) -> bool:
            raw: Any = None
            for key in keys:
                if key in data and data[key] is not None and str(data[key]).strip() != "":
                    raw = data[key]
                    break
            if raw is None:
                raw = src_env.get(env_name)
            if raw is None or str(raw).strip() == "":
                return default
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("1", "true", "yes", "on")

        raw_backend = _pick_str(
            ("backend", "tts_indextts25_backend"), f"{_ENV_PREFIX}BACKEND", "cpu"
        ).lower()
        backend: Indextts25BackendKind = "vulkan" if raw_backend == "vulkan" else "cpu"

        model_url = _pick_str(
            ("model_url", "tts_indextts25_model_url"),
            f"{_ENV_PREFIX}MODEL_URL",
            DEFAULT_INDEXTTS25_MODEL_URL,
        )
        model_sha = _pick_str(
            ("model_sha256", "tts_indextts25_model_sha256"),
            f"{_ENV_PREFIX}MODEL_SHA256",
            "",
        )
        model_size = _pick_int(
            ("model_size_bytes", "tts_indextts25_model_size_bytes"),
            f"{_ENV_PREFIX}MODEL_SIZE_BYTES",
            None,
        )
        if model_url in (DEFAULT_INDEXTTS25_MODEL_URL, DEFAULT_INDEXTTS25_MODEL_MIRROR_URL):
            if not model_sha:
                model_sha = DEFAULT_INDEXTTS25_MODEL_SHA256
            if model_size is None:
                model_size = DEFAULT_INDEXTTS25_MODEL_SIZE_BYTES

        cpu_url = _pick_str(
            ("cpu_runtime_url", "runtime_url", "tts_indextts25_runtime_url"),
            f"{_ENV_PREFIX}RUNTIME_URL",
            DEFAULT_CPU_RUNTIME_ZIP_URL,
        )
        cpu_sha = _pick_str(
            ("cpu_runtime_sha256", "runtime_sha256", "tts_indextts25_runtime_sha256"),
            f"{_ENV_PREFIX}RUNTIME_SHA256",
            "",
        )
        cpu_size = _pick_int(
            ("cpu_runtime_size_bytes", "runtime_size_bytes"),
            f"{_ENV_PREFIX}RUNTIME_SIZE_BYTES",
            None,
        )
        if cpu_url == DEFAULT_CPU_RUNTIME_ZIP_URL:
            if not cpu_sha:
                cpu_sha = DEFAULT_CPU_RUNTIME_ZIP_SHA256
            if cpu_size is None:
                cpu_size = DEFAULT_CPU_RUNTIME_ZIP_SIZE_BYTES

        vk_url = _pick_str(
            ("vulkan_runtime_url", "tts_indextts25_vulkan_runtime_url"),
            f"{_ENV_PREFIX}VULKAN_RUNTIME_URL",
            DEFAULT_VULKAN_RUNTIME_ZIP_URL,
        )
        vk_sha = _pick_str(
            ("vulkan_runtime_sha256", "tts_indextts25_vulkan_runtime_sha256"),
            f"{_ENV_PREFIX}VULKAN_RUNTIME_SHA256",
            "",
        )
        vk_size = _pick_int(
            ("vulkan_runtime_size_bytes",),
            f"{_ENV_PREFIX}VULKAN_RUNTIME_SIZE_BYTES",
            None,
        )
        if vk_url == DEFAULT_VULKAN_RUNTIME_ZIP_URL:
            if not vk_sha:
                vk_sha = DEFAULT_VULKAN_RUNTIME_ZIP_SHA256
            if vk_size is None:
                vk_size = DEFAULT_VULKAN_RUNTIME_ZIP_SIZE_BYTES

        soxr_url = _pick_str(
            ("soxr_url", "tts_indextts25_soxr_url"),
            f"{_ENV_PREFIX}SOXR_URL",
            DEFAULT_SOXR_ZIP_URL,
        )
        soxr_sha = _pick_str(
            ("soxr_sha256", "tts_indextts25_soxr_sha256"),
            f"{_ENV_PREFIX}SOXR_SHA256",
            "",
        )
        soxr_size = _pick_int(
            ("soxr_size_bytes",),
            f"{_ENV_PREFIX}SOXR_SIZE_BYTES",
            None,
        )
        if soxr_url == DEFAULT_SOXR_ZIP_URL:
            if not soxr_sha:
                soxr_sha = DEFAULT_SOXR_ZIP_SHA256
            if soxr_size is None:
                soxr_size = DEFAULT_SOXR_ZIP_SIZE_BYTES

        hf_ep = _pick_str(("hf_endpoint",), "HF_ENDPOINT", "")
        gh_mirror = _pick_str(("github_mirror",), "OPENVTS_GITHUB_MIRROR", "")
        mirror_mode = normalize_mirror_mode(
            _pick_str(("mirror_mode",), "OPENVTS_MIRROR_MODE", "auto")
        )

        return cls(
            model_url=model_url,
            model_filename=_pick_str(
                ("model_filename",), f"{_ENV_PREFIX}MODEL_FILENAME", INDEXTTS25_MODEL_FILENAME
            ),
            model_size_bytes=model_size,
            model_sha256=model_sha.lower(),
            cpu_runtime_url=cpu_url,
            cpu_runtime_filename=_pick_str(
                ("cpu_runtime_filename", "runtime_filename"),
                f"{_ENV_PREFIX}RUNTIME_FILENAME",
                DEFAULT_CPU_RUNTIME_ZIP_FILENAME,
            ),
            cpu_runtime_size_bytes=cpu_size,
            cpu_runtime_sha256=cpu_sha.lower(),
            vulkan_runtime_url=vk_url,
            vulkan_runtime_filename=_pick_str(
                ("vulkan_runtime_filename",),
                f"{_ENV_PREFIX}VULKAN_RUNTIME_FILENAME",
                DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME,
            ),
            vulkan_runtime_size_bytes=vk_size,
            vulkan_runtime_sha256=vk_sha.lower(),
            soxr_url=soxr_url,
            soxr_filename=_pick_str(
                ("soxr_filename",),
                f"{_ENV_PREFIX}SOXR_FILENAME",
                DEFAULT_SOXR_ZIP_FILENAME,
            ),
            soxr_size_bytes=soxr_size,
            soxr_sha256=soxr_sha.lower(),
            backend=backend,
            offline_dir=_pick_str(
                ("offline_dir", "tts_indextts25_offline_dir"),
                f"{_ENV_PREFIX}OFFLINE_DIR",
                "",
            ),
            mirror_mode=mirror_mode,
            hf_endpoint=hf_ep,
            github_mirror=gh_mirror,
            allow_insecure_http=_pick_bool(
                ("allow_insecure_http", "tts_indextts25_allow_http"),
                f"{_ENV_PREFIX}ALLOW_HTTP",
                False,
            ),
            verify_hashes=_pick_bool(
                ("verify_hashes",), f"{_ENV_PREFIX}VERIFY_HASHES", True
            ),
        )


# ---------------------------------------------------------------------------
# Path layout helpers
# ---------------------------------------------------------------------------


def indextts25_root_dir(runtime_dir: str | Path) -> Path:
    return Path(runtime_dir).expanduser().resolve() / INDEXTTS25_SUBDIR_NAME


def indextts25_model_path(runtime_dir: str | Path) -> Path:
    return (
        indextts25_root_dir(runtime_dir)
        .joinpath(*INDEXTTS25_MODELS_SUBDIR_PARTS)
        / INDEXTTS25_MODEL_FILENAME
    )


def indextts25_runtime_cpu_dir(runtime_dir: str | Path) -> Path:
    return indextts25_root_dir(runtime_dir) / INDEXTTS25_RUNTIME_CPU_SUBDIR


def indextts25_runtime_vulkan_dir(runtime_dir: str | Path) -> Path:
    return indextts25_root_dir(runtime_dir) / INDEXTTS25_RUNTIME_VULKAN_SUBDIR


def indextts25_refs_dir(runtime_dir: str | Path) -> Path:
    return indextts25_root_dir(runtime_dir) / INDEXTTS25_REFS_SUBDIR


def indextts25_refs_16k_dir(runtime_dir: str | Path) -> Path:
    return indextts25_root_dir(runtime_dir).joinpath(*INDEXTTS25_REFS_16K_SUBDIR_PARTS)


def indextts25_ready_stamp_path(runtime_dir: str | Path) -> Path:
    return indextts25_root_dir(runtime_dir) / INDEXTTS25_READY_STAMP_NAME


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _io_atomic_write_json(path, payload)


def read_indextts25_ready_stamp(runtime_dir: str | Path | None) -> dict[str, Any] | None:
    if not runtime_dir:
        return None
    stamp_path = indextts25_ready_stamp_path(runtime_dir)
    if not stamp_path.is_file():
        return None
    try:
        parsed = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_indextts25_asset_paths(runtime_dir: str | Path | None) -> dict[str, Path | None]:
    """Resolve installed IndexTTS 2.5 paths from ``ready.json`` or standard layout."""
    if not runtime_dir:
        return {
            "root": None,
            "model_path": None,
            "runtime_cpu_dir": None,
            "runtime_vulkan_dir": None,
            "cpu_server_exe": None,
            "vulkan_server_exe": None,
            "refs_dir": None,
            "refs_16k_dir": None,
            "ready_stamp": None,
        }
    root = indextts25_root_dir(runtime_dir)
    stamp = read_indextts25_ready_stamp(runtime_dir) or {}

    def _from_rel(key: str, default_rel: str) -> Path:
        return _resolve_relative_under_root(root, stamp.get(key), default_rel)

    default_model_rel = "/".join((*INDEXTTS25_MODELS_SUBDIR_PARTS, INDEXTTS25_MODEL_FILENAME))
    model_path = _from_rel("model_rel_path", default_model_rel)
    cpu_dir = _from_rel("runtime_cpu_rel_dir", INDEXTTS25_RUNTIME_CPU_SUBDIR)
    vk_dir = _from_rel("runtime_vulkan_rel_dir", INDEXTTS25_RUNTIME_VULKAN_SUBDIR)
    return {
        "root": root,
        "model_path": model_path,
        "runtime_cpu_dir": cpu_dir,
        "runtime_vulkan_dir": vk_dir,
        "cpu_server_exe": cpu_dir / "audiocpp_server.exe",
        "vulkan_server_exe": vk_dir / "audiocpp_server.exe",
        "refs_dir": root / INDEXTTS25_REFS_SUBDIR,
        "refs_16k_dir": root.joinpath(*INDEXTTS25_REFS_16K_SUBDIR_PARTS),
        "ready_stamp": root / INDEXTTS25_READY_STAMP_NAME,
    }


# ---------------------------------------------------------------------------
# URL validation, mirror rewriting, SHA-256 & PE/GGUF static validation
# ---------------------------------------------------------------------------


def _validate_safe_filename(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not _SAFE_NAME_RE.fullmatch(cleaned) or cleaned in (".", ".."):
        raise Indextts25ValidationError(f"不安全的文件名：{name!r}")
    return cleaned


def _validate_download_url(url: str, *, allow_insecure_http: bool = False) -> str:
    raw = str(url or "").strip()
    if not raw:
        raise Indextts25SourceNotConfiguredError("未配置下载地址。")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw):
        raise Indextts25ValidationError("下载地址包含空白或控制字符。")
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise Indextts25ValidationError(
            f"不支持的下载协议（仅支持 https:// 或显式允许的 http://）：{redact_source_url(raw)}"
        )
    if scheme == "http" and not allow_insecure_http:
        raise Indextts25ValidationError(
            f"默认要求 https://；如需内网 HTTP 源请显式启用 allow_insecure_http："
            f"{redact_source_url(raw)}"
        )
    if not parts.netloc or parts.username is not None or parts.password is not None:
        raise Indextts25ValidationError(f"下载地址格式无效或包含凭据：{redact_source_url(raw)}")
    return raw


def rewrite_indextts25_source_urls(
    base_url: str,
    *,
    kind: Literal["hf", "github"],
    mirror_mode: str = "auto",
    hf_endpoint: str = "",
    github_mirror: str = "",
    allow_insecure_http: bool = False,
) -> list[str]:
    """Return ordered candidate URLs respecting custom mirror & ``mirror_mode``."""
    validated_base = _validate_download_url(base_url, allow_insecure_http=allow_insecure_http)
    candidates: list[str] = []

    if kind == "hf":
        ep = hf_endpoint.strip().rstrip("/")
        if ep and "://huggingface.co/" in validated_base:
            rewritten = validated_base.replace("https://huggingface.co", ep, 1).replace(
                "http://huggingface.co", ep, 1
            )
            with contextlib.suppress(Indextts25AssetError):
                candidates.append(
                    _validate_download_url(rewritten, allow_insecure_http=allow_insecure_http)
                )
        if mirror_mode == "cn" and "huggingface.co/" in validated_base:
            if validated_base == DEFAULT_INDEXTTS25_MODEL_URL:
                candidates.append(DEFAULT_INDEXTTS25_MODEL_MIRROR_URL)
            candidates.append(
                validated_base.replace("https://huggingface.co", _HF_MIRROR_DEFAULT, 1)
            )
            candidates.append(validated_base)
        elif mirror_mode == "auto" and "huggingface.co/" in validated_base:
            candidates.append(validated_base)
            candidates.append(
                validated_base.replace("https://huggingface.co", _HF_MIRROR_DEFAULT, 1)
            )
            if validated_base == DEFAULT_INDEXTTS25_MODEL_URL:
                candidates.append(DEFAULT_INDEXTTS25_MODEL_MIRROR_URL)
        else:
            candidates.append(validated_base)
    else:
        gh = github_mirror.strip()
        if gh:
            prefix = gh if gh.endswith("/") else gh + "/"
            with contextlib.suppress(Indextts25AssetError):
                candidates.append(
                    _validate_download_url(
                        prefix + validated_base, allow_insecure_http=allow_insecure_http
                    )
                )
        if mirror_mode == "cn" and "github.com/" in validated_base:
            candidates.append(_CN_GITHUB_MIRROR_PREFIX + validated_base)
            candidates.append(validated_base)
        elif mirror_mode == "auto" and "github.com/" in validated_base:
            candidates.append(validated_base)
            candidates.append(_CN_GITHUB_MIRROR_PREFIX + validated_base)
        else:
            candidates.append(validated_base)

    deduped: list[str] = []
    for url in candidates:
        if url not in deduped:
            deduped.append(url)
    return deduped


def _sha256_file(path: Path, cancel_event: threading.Event | None = None) -> str:
    return _io_sha256_file(
        path,
        chunk_bytes=_CHUNK_BYTES,
        cancel_event=cancel_event,
        cancel_error_cls=Indextts25CancelledError,
        cancel_message="已取消文件校验。",
    )


def _verify_size_and_sha256(
    path: Path,
    *,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool = True,
    require_sha256: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[int, str]:
    if not path.is_file():
        raise Indextts25ValidationError(f"文件不存在：{path.name}")
    actual_size = path.stat().st_size
    if actual_size <= 0:
        raise Indextts25ValidationError(f"文件为空：{path.name}")
    if expected_size is not None and expected_size > 0 and actual_size != int(expected_size):
        raise Indextts25ValidationError(
            f"文件大小不一致（{path.name}）：期望 {expected_size} B，实际 {actual_size} B。"
        )
    expected_clean = str(expected_sha256 or "").strip().lower()
    if expected_clean and not _HEX64_RE.fullmatch(expected_clean):
        raise Indextts25ValidationError(f"配置的 SHA-256 格式无效：{path.name}")
    if require_sha256 and verify_hashes and not expected_clean:
        raise Indextts25ValidationError(
            f"自定义源缺少对应的 SHA-256 校验值：{path.name}。"
        )
    actual_sha = _sha256_file(path, cancel_event=cancel_event)
    # Never weaken integrity verification for a configured digest: if an expected
    # SHA-256 is present it must always match, even when optional missing digests
    # are allowed via verify_hashes=False.
    if expected_clean and actual_sha != expected_clean:
        raise Indextts25ValidationError(
            f"文件 SHA-256 校验失败（{path.name}）：期望 {expected_clean[:12]}…，"
            f"实际 {actual_sha[:12]}…。"
        )
    return actual_size, actual_sha


def _is_valid_pe_x64(path: Path) -> tuple[bool, str]:
    """Static pure-Python x64 PE check (never loads or executes any binary)."""
    if not path.is_file():
        return False, "missing"
    try:
        size = path.stat().st_size
        if size < 64:
            return False, "too_small"
        with path.open("rb") as fh:
            dos = fh.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                return False, "missing_mz"
            pe_offset = struct.unpack_from("<I", dos, 60)[0]
            if pe_offset < 64 or pe_offset + 24 > size:
                return False, "invalid_pe_offset"
            fh.seek(pe_offset)
            pe_hdr = fh.read(24)
            if len(pe_hdr) < 24 or pe_hdr[:4] != b"PE\x00\x00":
                return False, "missing_pe_sig"
            machine = struct.unpack_from("<H", pe_hdr, 4)[0]
            if machine != _PE_MACHINE_AMD64:
                return False, f"non_x64_machine_0x{machine:04x}"
            return True, "x64"
    except OSError as exc:
        return False, f"io_error:{exc}"


# ---------------------------------------------------------------------------
# Pure-Python GGUF inspection for IndexTTS 2.5
# ---------------------------------------------------------------------------


def _read_u32(fh: Any) -> int:
    return _io_read_gguf_u32(fh, error_cls=Indextts25ValidationError)


def _read_u64(fh: Any) -> int:
    return _io_read_gguf_u64(fh, error_cls=Indextts25ValidationError)


def _read_gguf_string(
    fh: Any,
    *,
    max_len: int = 64 * 1024 * 1024,
    file_size: int | None = None,
) -> str:
    return _io_read_gguf_string(
        fh, max_len=max_len, file_size=file_size, error_cls=Indextts25ValidationError
    )


def _skip_or_read_gguf_value(
    fh: Any,
    vtype: int,
    *,
    capture_str: bool = False,
    file_size: int | None = None,
    _depth: int = 0,
) -> Any:
    return _io_skip_or_read_gguf_value(
        fh,
        vtype,
        capture_str=capture_str,
        file_size=file_size,
        error_cls=Indextts25ValidationError,
        _depth=_depth,
    )


def inspect_indextts25_gguf(
    path: str | Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str = "",
    verify_hash: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Validate an IndexTTS 2.5 GGUF header and embedded sidecar/version metadata."""
    file_path = Path(path)
    if not file_path.is_file():
        raise Indextts25ValidationError(f"GGUF 模型文件不存在：{file_path.name}")
    file_size = file_path.stat().st_size
    if file_size < 32:
        raise Indextts25ValidationError(f"GGUF 模型文件过小或损坏：{file_path.name}")

    meta: dict[str, Any] = {}
    sidecar_keys: list[str] = []
    embedded_files: list[str] = []
    version_evidence: list[str] = []

    with file_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise Indextts25ValidationError(f"不是有效的 GGUF 文件：{file_path.name}")
        version = _read_u32(fh)
        if version < 2 or version > 4:
            raise Indextts25ValidationError(f"不支持的 GGUF 版本（{version}）：{file_path.name}")
        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)
        if kv_count > 100_000 or tensor_count > 100_000:
            raise Indextts25ValidationError(f"GGUF 元数据计数异常：{file_path.name}")

        for _ in range(kv_count):
            key = _read_gguf_string(fh, max_len=_MAX_GGUF_KEY_BYTES, file_size=file_size)
            vtype = _read_u32(fh)
            low_key = key.lower()
            is_interesting = (
                low_key
                in (
                    "general.architecture",
                    "general.name",
                    "general.file_type",
                    "audio.family",
                    "audio.variant",
                    "index_tts2.variant",
                    "index_tts2.version",
                    "indextts.version",
                )
                or "sidecar" in low_key
                or "config" in low_key
                or "embedded" in low_key
                or "variant" in low_key
                or "version" in low_key
                or "index_tts" in low_key
                or "indextts" in low_key
            )
            val = _skip_or_read_gguf_value(
                fh, vtype, capture_str=is_interesting, file_size=file_size
            )
            if is_interesting:
                if "sidecar" in low_key or "config" in low_key or "embedded" in low_key:
                    sidecar_keys.append(key)
                if isinstance(val, str):
                    if len(val) <= 256:
                        meta[key] = val
                    low_val = val.lower()
                    if "2.5" in val or "2_5" in val or "indextts2_5" in low_val or "index_tts2" in low_val:
                        version_evidence.append(key)
                elif isinstance(val, list):
                    meta[key] = val[:64]
                    for item in val:
                        if not isinstance(item, str):
                            continue
                        low_item = item.lower()
                        if "embedded" in low_key or "sidecar" in low_key or low_item.endswith(
                            (".yaml", ".yml", ".json", ".model", ".txt")
                        ):
                            embedded_files.append(item)
                        if (
                            (
                                "2.5" in item
                                or "2_5" in item
                                or "indextts2_5" in low_item
                                or "index_tts2" in low_item
                            )
                            and key not in version_evidence
                        ):
                            version_evidence.append(key)
                elif val is not None:
                    meta[key] = val
        header_end = fh.tell()
        if header_end > file_size:
            raise Indextts25ValidationError(f"GGUF 头部越界：{file_path.name}")

    sha256_val = ""
    if expected_size is not None and expected_size > 0 and file_size != int(expected_size):
        raise Indextts25ValidationError(
            f"GGUF 模型大小不一致（{file_path.name}）：期望 {expected_size} B，实际 {file_size} B。"
        )
    if verify_hash or expected_sha256:
        _, sha256_val = _verify_size_and_sha256(
            file_path,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            verify_hashes=bool(verify_hash or expected_sha256),
            cancel_event=cancel_event,
        )

    return {
        "valid": True,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "size_bytes": file_size,
        "sha256": sha256_val,
        "architecture": str(meta.get("general.architecture") or ""),
        "name": str(meta.get("general.name") or ""),
        "metadata": meta,
        "sidecar_keys": sidecar_keys,
        "embedded_files": embedded_files,
        "has_version_25_evidence": bool(
            version_evidence or "2_5" in file_path.name or "2.5" in file_path.name
        ),
        "version_evidence_keys": version_evidence,
    }


# ---------------------------------------------------------------------------
# Runtime binary & Vulkan capability validation
# ---------------------------------------------------------------------------


def resolve_indextts25_dll_dir(bin_dir: str | Path | None) -> Path | None:
    """Return the directory actually containing ``audiocpp.dll`` (``<rt>/libs`` or ``<rt>``)."""
    if not bin_dir:
        return None
    root = Path(bin_dir)
    if (root / "libs" / "audiocpp.dll").is_file():
        return root / "libs"
    if (root / "audiocpp.dll").is_file():
        return root
    return None


def validate_indextts25_runtime(
    bin_dir: str | Path | None,
    *,
    backend: Indextts25BackendKind = "cpu",
    log_text: str | None = None,
) -> dict[str, Any]:
    """Static PE validation of native C API ``audiocpp.dll`` (no HTTP server required).

    Never calls ``LoadLibrary`` or executes any binary.
    """
    from openvts_live.storage.voice_env_guard import probe_audio_cpp_resampler

    req_backend: Indextts25BackendKind = "vulkan" if str(backend).lower() == "vulkan" else "cpu"
    required_files = list(REQUIRED_CPU_RUNTIME_FILES)

    if not bin_dir:
        return {
            "valid": False,
            "backend": req_backend,
            "sdk_mode": "missing",
            "missing": required_files,
            "invalid_pe": [],
            "dll_dir": "",
            "dll_path": "",
            "server_exe": "",
            "has_vulkan_dll": False,
            "resampler": probe_audio_cpp_resampler(None, log_text=log_text),
        }

    root = Path(bin_dir)
    if not root.is_dir():
        return {
            "valid": False,
            "backend": req_backend,
            "sdk_mode": "missing",
            "missing": required_files,
            "invalid_pe": [],
            "dll_dir": "",
            "dll_path": "",
            "server_exe": "",
            "has_vulkan_dll": False,
            "resampler": probe_audio_cpp_resampler(None, log_text=log_text),
        }

    dll_dir = resolve_indextts25_dll_dir(root)
    missing: list[str] = []
    invalid_pe: list[str] = []
    dll_path: Path | None = None
    if dll_dir is None:
        missing.append("audiocpp.dll")
    else:
        dll_path = dll_dir / "audiocpp.dll"
        ok_pe, pe_reason = _is_valid_pe_x64(dll_path)
        if not ok_pe:
            invalid_pe.append(f"audiocpp.dll ({pe_reason})")

    probe_root = dll_dir if dll_dir is not None else root
    vk_dll = root / "ggml-vulkan.dll"
    has_vk_dll = (
        (req_backend == "vulkan" and dll_path is not None and dll_path.stat().st_size > 60_000_000)
        or (vk_dll.is_file() and vk_dll.stat().st_size > 0 and _is_valid_pe_x64(vk_dll)[0])
    )
    resampler = probe_audio_cpp_resampler(
        probe_root,
        log_text=log_text,
        reference_rate_hz=INDEXTTS25_EXPECTED_SAMPLE_RATE,
        encoder_rate_hz=INDEXTTS25_ENCODER_RATE_HZ,
    )
    return {
        "valid": len(missing) == 0 and len(invalid_pe) == 0,
        "backend": req_backend,
        "sdk_mode": "c_api" if dll_path is not None else "missing",
        "missing": missing,
        "invalid_pe": invalid_pe,
        "dll_dir": str(dll_dir) if dll_dir is not None else "",
        "dll_path": str(dll_path) if dll_path is not None else "",
        "server_exe": "",
        "has_vulkan_dll": has_vk_dll,
        "resampler": resampler,
    }


def detect_vulkan_discrete_gpu(
    hardware_report: Mapping[str, Any] | None = None,
) -> tuple[bool, str, str]:
    """Check if a discrete Vulkan-capable GPU is detected without initializing GPU APIs."""
    report = hardware_report
    if report is None:
        try:
            from openvts_live.storage.hardware import probe_hardware

            report = probe_hardware()
        except Exception:
            return False, "", "未能探测到独立显卡信息，Vulkan 后端不可用。"

    best_gpu = report.get("best_gpu") if isinstance(report, Mapping) else None
    if not isinstance(best_gpu, Mapping):
        return False, "", "未检测到独立显卡，Vulkan 后端不可用（仅支持 CPU）。"
    if best_gpu.get("is_virtual_filtered"):
        return False, "", "仅检测到虚拟/远程显示适配器，Vulkan 后端不可用。"

    gpu_name = str(best_gpu.get("name") or "").strip()
    is_discrete = bool(best_gpu.get("is_discrete", False))
    vendor = str(best_gpu.get("vendor") or "").strip().upper()
    vram_mb = int(best_gpu.get("dedicated_vram_mb") or 0)
    if not is_discrete and vram_mb < 2048:
        return (
            False,
            gpu_name,
            f"未检测到具备足够显存的独立显卡（当前：{gpu_name or '核显/未知'}），Vulkan 后端不可用。",
        )
    if vendor in ("AMD", "NVIDIA", "INTEL") or is_discrete:
        return (
            True,
            gpu_name or "独立显卡",
            f"检测到独立显卡 {gpu_name or vendor}，Vulkan 后端可作为候选（unverified，仅 R9700 冒烟验证）。",
        )
    return False, gpu_name, f"当前显卡（{gpu_name or '未知'}）不满足 Vulkan 独显候选条件。"


# ---------------------------------------------------------------------------
# Reference preservation helper (libsoxr fallback protection)
# ---------------------------------------------------------------------------


def _read_wav_sample_rate(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as wf:
            return int(wf.getframerate())
    except Exception:
        return 0


def prepare_indextts25_reference_for_runtime(
    source_wav: str | Path,
    runtime_dir: str | Path,
    *,
    backend_dir: str | Path | None = None,
    target_rate_hz: int = INDEXTTS25_ENCODER_RATE_HZ,
    log_text: str | None = None,
) -> dict[str, Any]:
    """Prepare a safe reference WAV for IndexTTS 2.5 without modifying or cropping it.

    Always preserves the original reference file and sample rate directly (never
    auto-downsamples to 16 kHz, since Stage 3/4 verified 16 kHz derivation still
    triggers internal resampling and alters prosody). Emits an honest warning
    when a valid x64 ``libsoxr`` DLL is not available in the runtime directory.
    """
    from openvts_live.storage.voice_env_guard import probe_audio_cpp_resampler

    src = Path(source_wav).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"参考音频不存在：{src}")

    source_sha_before = _sha256_file(src)
    orig_rate = _read_wav_sample_rate(src)
    target_sr = int(target_rate_hz)

    probe_dir = (
        Path(backend_dir).expanduser().resolve()
        if backend_dir
        else indextts25_runtime_cpu_dir(runtime_dir)
    )
    resampler = probe_audio_cpp_resampler(
        probe_dir,
        log_text=log_text,
        reference_rate_hz=orig_rate if orig_rate > 0 else INDEXTTS25_EXPECTED_SAMPLE_RATE,
        encoder_rate_hz=target_sr,
    )
    soxr_exports_valid = bool(resampler.get("soxr_exports_valid", False))
    fallback_warn = bool(resampler.get("fallback_warning_detected", False))
    soxr_status = str(resampler.get("status") or STATUS_MISSING)

    # Always preserve the original reference file (e.g., 24 kHz finalized anchor)
    # without silent downsampling: Stage 3/4 proved 16 kHz derivation still triggers
    # 2x internal libsoxr fallback (16k -> 22050 Hz mel) and alters autoregressive prosody.
    if soxr_exports_valid and not fallback_warn:
        warn_msg = ""
    else:
        warn_msg = (
            f"audio.cpp 目录未检测到有效 libsoxr（状态：{soxr_status}）；"
            "已保留原始参考采样率直传（未擅自降采样/裁剪），"
            "冷缓存首次提取可能触发内置线性重采样回退。"
        )
    return {
        "ref_path": str(src),
        "original_path": str(src),
        "source_sha256": source_sha_before,
        "source_rate_hz": orig_rate,
        "effective_rate_hz": orig_rate,
        "used_derived_copy": False,
        "derived_cache_hit": False,
        "source_original_unchanged": True,
        "resampler_status": soxr_status,
        "soxr_status": soxr_status,
        "soxr_exports_valid": soxr_exports_valid,
        "warning_zh": warn_msg,
    }


# ---------------------------------------------------------------------------
# Readiness status & private dependency diagnostics
# ---------------------------------------------------------------------------


def indextts25_runtime_status(
    runtime_dir: str | Path | None,
    *,
    backend: str = "cpu",
    hardware_report: Mapping[str, Any] | None = None,
    log_text: str | None = None,
    verify_model_hash: bool = False,
) -> dict[str, Any]:
    """Return structured, honest readiness status for IndexTTS 2.5 Q8_0 (`xhigh` tier)."""
    req_backend: Indextts25BackendKind = (
        "vulkan" if str(backend or "cpu").strip().lower() == "vulkan" else "cpu"
    )
    if not runtime_dir:
        return {
            "status": STATUS_MISSING,
            "ready": False,
            "engine_ready": False,
            "model_ready": False,
            "runtime_ready": False,
            "backend": req_backend,
            "cpu_ready": False,
            "vulkan_runtime_ready": False,
            "vulkan_available": False,
            "vulkan_status": STATUS_MISSING,
            "vulkan_verified": False,
            "resampler": {},
            "has_soxr_dll": False,
            "soxr_status": STATUS_MISSING,
            "soxr_exports_valid": False,
            "license_notice": INDEXTTS25_LICENSE_NOTICE_ZH,
            "license_version": INDEXTTS25_LICENSE_VERSION,
            "license_ack_required": True,
            "license_acknowledged": False,
            "model_path": "",
            "runtime_dir": "",
            "indextts25_dir": "",
            "runtime_cpu_dir": "",
            "runtime_vulkan_dir": "",
            "server_exe": "",
            "missing": ["runtime_dir"],
            "reasons": ["尚未配置超高档语音引擎（IndexTTS 2.5 Q8_0）运行目录。"],
            "actions": ["请配置 tts_runtime_dir 后显式安装或本地导入 IndexTTS 2.5 Q8_0 组件。"],
            "tested_boundaries": list(INDEXTTS25_TESTED_BOUNDARIES_ZH),
            "summary_zh": "超高档语音引擎（IndexTTS 2.5 Q8_0）尚未配置目录",
        }

    stamp = read_indextts25_ready_stamp(runtime_dir)
    paths = resolve_indextts25_asset_paths(runtime_dir)
    model_path = paths["model_path"]
    cpu_dir = paths["runtime_cpu_dir"]
    vk_dir = paths["runtime_vulkan_dir"]

    missing: list[str] = []
    reasons: list[str] = []
    actions: list[str] = []

    model_ok = False
    model_info: dict[str, Any] = {}
    if model_path is not None and model_path.is_file() and model_path.stat().st_size > 0:
        expected_size = int((stamp or {}).get("model_size_bytes") or 0) or None
        expected_sha = str((stamp or {}).get("model_sha256") or "").strip().lower()
        try:
            model_info = inspect_indextts25_gguf(
                model_path,
                expected_size=expected_size,
                expected_sha256=expected_sha if verify_model_hash else "",
                verify_hash=verify_model_hash,
            )
            model_ok = bool(model_info.get("valid"))
        except Indextts25ValidationError as exc:
            reasons.append(f"IndexTTS 2.5 模型校验失败：{exc}")
            actions.append("请重新安装或从离线目录重新导入完整校验的 index-tts2_5-q8_0.gguf。")
            missing.append(INDEXTTS25_MODEL_FILENAME)
    else:
        missing.append(INDEXTTS25_MODEL_FILENAME)
        reasons.append("缺少 IndexTTS 2.5 Q8_0 模型文件（index-tts2_5-q8_0.gguf）。")
        actions.append("请在确认 bilibili 模型许可后显式下载安装或本地导入 IndexTTS 2.5 模型。")

    cpu_check = validate_indextts25_runtime(cpu_dir, backend="cpu", log_text=log_text)
    cpu_runtime_ok = bool(cpu_check.get("valid"))
    if not cpu_runtime_ok:
        missing.extend(str(m) for m in cpu_check.get("missing", ()))
        if cpu_check.get("invalid_pe"):
            reasons.append(
                "CPU 运行时 PE 校验失败：" + ", ".join(str(x) for x in cpu_check["invalid_pe"])
            )
        else:
            reasons.append("缺少 audio.cpp 原生 C API 运行时（runtime_cpu/libs/audiocpp.dll）。")
        actions.append("请安装或离线导入 audio.cpp v0.9.10-preview lib-windows-x64 CPU 运行时压缩包。")

    vk_check = validate_indextts25_runtime(vk_dir, backend="vulkan", log_text=log_text)
    vk_runtime_ok = bool(vk_check.get("valid"))
    vk_gpu_ok, vk_gpu_name, vk_gpu_reason = detect_vulkan_discrete_gpu(hardware_report)
    vulkan_available = bool(vk_runtime_ok and vk_gpu_ok)
    if vulkan_available:
        vulkan_status = STATUS_UNVERIFIED
    elif not vk_gpu_ok:
        vulkan_status = "unavailable"
    else:
        vulkan_status = STATUS_MISSING

    stamp_ok = True if stamp is None else bool(stamp.get("ready", False))
    if stamp is not None and not stamp_ok:
        reasons.append("ready.json 标记为未就绪，可能存在中断或未完成的安装。")
        actions.append("请重新执行 IndexTTS 2.5 安装或修复以刷新 ready.json。")

    cpu_ready = bool(model_ok and cpu_runtime_ok and stamp_ok)
    runtime_ready = bool(cpu_runtime_ok or (req_backend == "vulkan" and vulkan_available))
    ready = cpu_ready

    active_rt_check = vk_check if (req_backend == "vulkan" and vulkan_available) else cpu_check
    resampler = dict(active_rt_check.get("resampler") or {})
    has_soxr_dll = bool(resampler.get("has_soxr_dll", False))
    soxr_status = str(resampler.get("status") or STATUS_MISSING)
    soxr_exports_valid = bool(resampler.get("soxr_exports_valid", False))

    if resampler.get("fallback_warning_detected"):
        reasons.append(str(resampler.get("reason_zh") or "日志检测到 libsoxr 不可用，已触发回退重采样。"))
        actions.append("请修复或重新安装应用私有 x64 soxr.dll（默认保留原始参考采样率直传，不擅自降采样/裁剪）。")
    elif not has_soxr_dll:
        actions.append(
            "未检测到私有 soxr.dll/libsoxr.dll；当前保留原始参考采样率直传（未擅自降采样/裁剪），"
            "首次冷提取可能触发内置线性重采样回退。可通过安装/修复流程补齐私有 soxr.dll。"
        )
    elif not soxr_exports_valid:
        reasons.append(str(resampler.get("reason_zh") or "soxr DLL 静态 PE/导出符号校验未通过。"))
        actions.append("请移除无效 soxr DLL 或通过修复流程替换为有效 x64 libsoxr DLL（当前保留原始参考采样率直传）。")

    if req_backend == "vulkan" and not vulkan_available:
        reasons.append(
            vk_gpu_reason
            if not vk_gpu_ok
            else "已配置 Vulkan 后端，但缺少完整 runtime_vulkan 运行时；运行时将回退 CPU。"
        )

    if ready:
        if resampler.get("fallback_warning_detected") or (has_soxr_dll and not soxr_exports_valid):
            overall_status = STATUS_DEGRADED
        elif req_backend == "vulkan" and vulkan_available:
            overall_status = STATUS_UNVERIFIED
        else:
            overall_status = STATUS_PASS
    elif model_ok or cpu_runtime_ok:
        overall_status = STATUS_DEGRADED
    else:
        overall_status = STATUS_MISSING

    active_server_exe = (
        str(vk_check.get("server_exe") or "")
        if (req_backend == "vulkan" and vulkan_available)
        else str(cpu_check.get("server_exe") or "")
    )
    if ready:
        if req_backend == "vulkan" and vulkan_available:
            summary_zh = (
                f"超高档（IndexTTS 2.5 Q8_0）CPU 已就绪；Vulkan 为未验证候选（{vk_gpu_name}）"
            )
        else:
            summary_zh = "超高档语音引擎（IndexTTS 2.5 Q8_0 · audio.cpp CPU）已就绪"
    else:
        summary_zh = "超高档语音引擎（IndexTTS 2.5 Q8_0）尚未安装或不完整"

    license_ack = bool((stamp or {}).get("license_acknowledged", False))
    return {
        "status": overall_status,
        "ready": ready,
        "engine_ready": ready,
        "engine_family": INDEXTTS25_ENGINE_FAMILY,
        "model_ready": model_ok,
        "runtime_ready": runtime_ready,
        "backend": req_backend,
        "cpu_ready": cpu_ready,
        "cpu_runtime_ready": cpu_runtime_ok,
        "vulkan_runtime_ready": vk_runtime_ok,
        "vulkan_available": vulkan_available,
        "vulkan_gpu_name": vk_gpu_name,
        "vulkan_status": vulkan_status,
        "vulkan_verified": False,
        "stamp_present": stamp is not None,
        "stamp_ready": bool(stamp.get("ready", False)) if stamp else False,
        "resampler": resampler,
        "has_soxr_dll": has_soxr_dll,
        "soxr_status": soxr_status,
        "soxr_exports_valid": soxr_exports_valid,
        "license_notice": INDEXTTS25_LICENSE_NOTICE_ZH,
        "license_version": INDEXTTS25_LICENSE_VERSION,
        "license_ack_required": not license_ack,
        "license_acknowledged": license_ack,
        "model_path": str(model_path) if model_path and model_ok else "",
        "runtime_dir": str(Path(runtime_dir).expanduser()),
        "indextts25_dir": str(paths["root"]),
        "runtime_cpu_dir": str(cpu_dir) if cpu_dir else "",
        "runtime_vulkan_dir": str(vk_dir) if vk_dir else "",
        "server_exe": active_server_exe,
        "missing": missing,
        "reasons": reasons,
        "actions": actions,
        "tested_boundaries": list(INDEXTTS25_TESTED_BOUNDARIES_ZH),
        "audiocpp_tag": str((stamp or {}).get("audiocpp_tag") or AUDIOCPP_RELEASE_TAG),
        "hf_revision": str((stamp or {}).get("hf_revision") or INDEXTTS25_HF_REVISION),
        "summary_zh": summary_zh,
    }


def is_indextts25_ready(runtime_dir: str | Path | None) -> bool:
    return bool(indextts25_runtime_status(runtime_dir).get("ready"))


def diagnose_indextts25_private_deps(
    runtime_dir: str | Path | None,
    *,
    backend: str = "cpu",
    hardware_report: Mapping[str, Any] | None = None,
    log_text: str | None = None,
    status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute app-private dependency diagnostics & repair actions (no global PATH reliance)."""
    st = (
        dict(status)
        if status is not None
        else indextts25_runtime_status(
            runtime_dir,
            backend=backend,
            hardware_report=hardware_report,
            log_text=log_text,
        )
    )
    items: list[dict[str, Any]] = []
    items.append(
        {
            "id": "indextts25_model",
            "status": STATUS_PASS if st["model_ready"] else STATUS_MISSING,
            "path": st["model_path"],
            "detail_zh": (
                "IndexTTS 2.5 Q8_0 单 GGUF 模型已就绪"
                if st["model_ready"]
                else "缺少 index-tts2_5-q8_0.gguf 模型文件"
            ),
        }
    )
    items.append(
        {
            "id": "indextts25_runtime_cpu",
            "status": STATUS_PASS if st["cpu_runtime_ready"] else STATUS_MISSING,
            "path": st["runtime_cpu_dir"],
            "detail_zh": (
                "audio.cpp CPU 运行时 x64 PE 校验通过"
                if st["cpu_runtime_ready"]
                else "缺少或不完整的 audio.cpp CPU 运行时"
            ),
        }
    )
    items.append(
        {
            "id": "indextts25_runtime_vulkan",
            "status": (
                STATUS_UNVERIFIED
                if st["vulkan_available"]
                else STATUS_MISSING
            ),
            "path": st["runtime_vulkan_dir"],
            "detail_zh": (
                f"Vulkan 候选运行时可用但未验证（{st['vulkan_gpu_name']}）"
                if st["vulkan_available"]
                else "Vulkan 运行时未安装或未检测到可用独立显卡（不影响 CPU 就绪）"
            ),
        }
    )
    items.append(
        {
            "id": "indextts25_libsoxr",
            "status": st["soxr_status"],
            "path": str((st.get("resampler") or {}).get("soxr_path") or ""),
            "detail_zh": str(
                (st.get("resampler") or {}).get("reason_zh")
                or "未检测到私有 libsoxr DLL；当前保留原始参考采样率直传，冷提取可能触发内置线性重采样回退"
            ),
        }
    )
    return {
        "status": st["status"],
        "ready": st["ready"],
        "items": items,
        "reasons": list(st["reasons"]),
        "actions": list(st["actions"]),
        "license_notice": INDEXTTS25_LICENSE_NOTICE_ZH,
    }


# ---------------------------------------------------------------------------
# Atomic staging, download, offline import & rollback
# ---------------------------------------------------------------------------


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    """Extract a zip archive safely with Zip-Slip and bomb protection."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    total_uncompressed = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise Indextts25ValidationError(
                    f"压缩包条目数过多（{len(infos)} > {_MAX_ZIP_ENTRIES}）。"
                )
            for info in infos:
                if cancel_event is not None and cancel_event.is_set():
                    raise Indextts25CancelledError("已取消解压。")
                name = info.filename.replace("\\", "/")
                if info.is_dir():
                    continue
                if name.startswith("/") or ":" in name or ".." in name.split("/"):
                    raise Indextts25ValidationError(f"压缩包包含不安全路径：{info.filename!r}")
                total_uncompressed += max(0, int(info.file_size))
                if total_uncompressed > _MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise Indextts25ValidationError("压缩包解压体积超过安全上限。")
                basename = Path(name).name
                if not basename or basename in (".", ".."):
                    continue
                out_path = (dest_resolved / basename).resolve()
                out_path.relative_to(dest_resolved)
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(basename)
    except zipfile.BadZipFile as exc:
        raise Indextts25ValidationError(f"压缩包损坏：{zip_path.name}") from exc
    return extracted


def indextts25_resumable_cache_info(runtime_dir: str | Path | None) -> dict[str, Any]:
    """Return summary of partial/completed downloadable files kept for resume."""
    if not runtime_dir:
        return {"partial_bytes": 0, "partial_files": [], "completed_files": []}
    from openvts_live.storage.resumable_download import inspect_resumable_cache

    dl_dir = indextts25_root_dir(runtime_dir) / ".downloads"
    return inspect_resumable_cache(dl_dir)


def _download_with_progress(
    urls: Sequence[str],
    dest_path: Path,
    *,
    label: str,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool,
    require_sha256: bool,
    cancel_event: threading.Event | None,
    progress_callback: ProgressCallback | None,
    timeout: float = 60.0,
    client_factory: Callable[[], httpx.Client] | None = None,
    allow_insecure_http: bool = False,
    extra_space_bytes: int = 0,
    validate_file: Callable[[Path], None] | None = None,
    session_cache: dict[str, Any] | None = None,
    speedtest_cache_key: str = "",
    preferred_urls: Sequence[str] | None = None,
) -> tuple[str, int, str]:
    from openvts_live.storage.resumable_download import (
        ResumableDownloadCancelled,
        ResumableDownloadCorruptError,
        ResumableDownloadSpaceError,
        download_file_resumable,
    )

    try:
        return download_file_resumable(
            urls,
            dest_path,
            label=label,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            verify_hashes=verify_hashes,
            require_sha256=require_sha256,
            allow_insecure_http=allow_insecure_http,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            timeout=timeout,
            client_factory=client_factory,
            extra_space_bytes=extra_space_bytes,
            validate_file=validate_file,
            session_cache=session_cache,
            speedtest_cache_key=speedtest_cache_key,
            preferred_urls=preferred_urls,
        )
    except ResumableDownloadCancelled as exc:
        raise Indextts25CancelledError(str(exc), user_message=str(exc)) from exc
    except ResumableDownloadSpaceError as exc:
        raise Indextts25AssetError(
            str(exc),
            code="indextts25_insufficient_space",
            user_message=str(exc),
        ) from exc
    except ResumableDownloadCorruptError as exc:
        raise Indextts25ValidationError(str(exc), user_message=str(exc)) from exc
    except Exception as exc:
        raise Indextts25AssetError(
            f"下载 {label} 失败：{exc}",
            user_message=f"下载 {label} 失败，已保留续传进度与旧有安装（如有）。错误：{exc}",
        ) from exc


def _find_offline_file(offline_root: Path, candidates: Sequence[str]) -> Path | None:
    for rel in candidates:
        p = offline_root / rel
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def _resolve_audiocpp_dll_dir(rt_dir: Path) -> Path:
    """Return ``<rt>/libs`` when ``audiocpp.dll`` lives there (C API layout), else ``<rt>``."""
    libs_dir = rt_dir / "libs"
    if (libs_dir / "audiocpp.dll").is_file():
        return libs_dir
    return rt_dir


def _extract_soxr_from_zip(
    zip_path: Path,
    dest_dll_dir: Path,
    dest_license_dir: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Safely extract x64 ``soxr.dll`` and LGPL license from a ShiftMediaProject/soxr zip."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        dll_entry: zipfile.ZipInfo | None = None
        lic_entry: zipfile.ZipInfo | None = None
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/").lstrip("/")
            low = norm.lower()
            if low.endswith("/bin/x64/soxr.dll") or low == "bin/x64/soxr.dll" or (
                low.endswith("/soxr.dll")
                and "x86" not in low
                and "win32" not in low
                and dll_entry is None
            ):
                dll_entry = info
            elif low.endswith("licenses/soxr.txt") or low == "soxr.txt" or low.endswith("/copying.lgpl"):
                lic_entry = info
        if dll_entry is None:
            raise Indextts25ValidationError(f"soxr 压缩包内未找到 x64 soxr.dll：{zip_path.name}")
        if cancel_event is not None and cancel_event.is_set():
            raise Indextts25CancelledError("已取消 soxr.dll 解压。")
        dest_dll_dir.mkdir(parents=True, exist_ok=True)
        tmp_dll = dest_dll_dir / f".soxr_{uuid.uuid4().hex[:8]}.dll.tmp"
        try:
            with zf.open(dll_entry, "r") as src_f, tmp_dll.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, _COPY_BUFFER_BYTES)
            pe_ok, pe_reason = _is_valid_pe_x64(tmp_dll)
            if not pe_ok:
                raise Indextts25ValidationError(f"解压的 soxr.dll 非有效 x64 PE（{pe_reason}）")
            os.replace(tmp_dll, dest_dll_dir / "soxr.dll")
        finally:
            with contextlib.suppress(OSError):
                tmp_dll.unlink(missing_ok=True)
        lic_path = ""
        if lic_entry is not None:
            dest_license_dir.mkdir(parents=True, exist_ok=True)
            dst_lic = dest_license_dir / "soxr.txt"
            with zf.open(lic_entry, "r") as src_l, dst_lic.open("wb") as dst_l:
                shutil.copyfileobj(src_l, dst_l)
            lic_path = str(dst_lic)
        return {
            "dll_path": str(dest_dll_dir / "soxr.dll"),
            "license_path": lic_path,
        }


def ensure_indextts25_private_soxr(
    runtime_backend_dir: str | Path,
    *,
    source_config: Indextts25SourceConfig | None = None,
    offline_dir: str | Path | None = None,
    allow_download: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
) -> dict[str, Any]:
    """Ensure app-private x64 ``soxr.dll`` sits beside ``audiocpp.dll`` (no global PATH).

    Resolution order:
    1. Already valid x64 ``soxr.dll`` / ``libsoxr.dll`` inside ``runtime_backend_dir``.
    2. Packaged app-private bundle ``<install_root>/runtime/deps/soxr/`` (zero network).
    3. ``offline_dir`` (raw ``soxr.dll``, ``bin/x64/soxr.dll``, or ``libsoxr_*.zip``).
    4. Configurable verified download when ``allow_download=True``.
    """
    from openvts_live.storage.runtime_paths import resolve_bundled_runtime_deps_dir
    from openvts_live.storage.voice_env_guard import probe_audio_cpp_resampler

    rt_dir = Path(runtime_backend_dir).expanduser().resolve()
    dll_dir = _resolve_audiocpp_dll_dir(rt_dir)
    lic_dir = rt_dir / "licenses"

    existing = probe_audio_cpp_resampler(dll_dir)
    if existing.get("soxr_exports_valid"):
        return {
            "status": "present",
            "ok": True,
            "dll_path": str(existing.get("soxr_path") or ""),
            "source": "existing",
            "license": INDEXTTS25_SOXR_LICENSE,
            "hash_verified": False,
        }

    cfg = source_config or Indextts25SourceConfig.from_env_and_mapping()

    # 2. App-bundled private copy (<install_root>/runtime/deps/soxr/)
    bundle_dir = resolve_bundled_runtime_deps_dir("soxr")
    if bundle_dir is not None:
        bundled_dll = bundle_dir / "soxr.dll"
        if not bundled_dll.is_file():
            bundled_dll = bundle_dir / "bin" / "x64" / "soxr.dll"
        if bundled_dll.is_file():
            pe_ok, _ = _is_valid_pe_x64(bundled_dll)
            if pe_ok:
                dll_dir.mkdir(parents=True, exist_ok=True)
                tmp_dll = dll_dir / f".soxr_{uuid.uuid4().hex[:8]}.dll.tmp"
                try:
                    shutil.copy2(bundled_dll, tmp_dll)
                    os.replace(tmp_dll, dll_dir / "soxr.dll")
                finally:
                    with contextlib.suppress(OSError):
                        tmp_dll.unlink(missing_ok=True)
                for lic_cand in (
                    bundle_dir / "licenses" / "soxr.txt",
                    bundle_dir / "soxr.txt",
                ):
                    if lic_cand.is_file():
                        lic_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(lic_cand, lic_dir / "soxr.txt")
                        break
                chk = probe_audio_cpp_resampler(dll_dir)
                if chk.get("soxr_exports_valid"):
                    return {
                        "status": "copied_from_bundle",
                        "ok": True,
                        "dll_path": str(dll_dir / "soxr.dll"),
                        "source": f"bundle:{bundle_dir}",
                        "sha256": _sha256_file(dll_dir / "soxr.dll"),
                        "license": INDEXTTS25_SOXR_LICENSE,
                        "hash_verified": True,
                    }

    # 3. Local offline directory
    off_root = (
        Path(offline_dir).expanduser().resolve()
        if offline_dir
        else (Path(cfg.offline_dir).expanduser().resolve() if cfg.offline_dir else None)
    )
    if off_root is not None and off_root.is_dir():
        raw_dll = _find_offline_file(off_root, ("soxr.dll", "bin/x64/soxr.dll", "soxr/soxr.dll"))
        if raw_dll is not None:
            pe_ok, _ = _is_valid_pe_x64(raw_dll)
            if pe_ok:
                dll_dir.mkdir(parents=True, exist_ok=True)
                tmp_dll = dll_dir / f".soxr_{uuid.uuid4().hex[:8]}.dll.tmp"
                try:
                    shutil.copy2(raw_dll, tmp_dll)
                    os.replace(tmp_dll, dll_dir / "soxr.dll")
                finally:
                    with contextlib.suppress(OSError):
                        tmp_dll.unlink(missing_ok=True)
                chk = probe_audio_cpp_resampler(dll_dir)
                if chk.get("soxr_exports_valid"):
                    return {
                        "status": "copied_from_offline",
                        "ok": True,
                        "dll_path": str(dll_dir / "soxr.dll"),
                        "source": f"offline:{raw_dll.name}",
                        "sha256": _sha256_file(dll_dir / "soxr.dll"),
                        "license": INDEXTTS25_SOXR_LICENSE,
                        "hash_verified": False,
                    }
        zip_cand = _find_offline_file(
            off_root,
            (cfg.soxr_filename, DEFAULT_SOXR_ZIP_FILENAME, f"soxr/{DEFAULT_SOXR_ZIP_FILENAME}"),
        )
        if zip_cand is not None:
            custom_soxr = cfg.soxr_url != DEFAULT_SOXR_ZIP_URL
            _, zip_sha = _verify_size_and_sha256(
                zip_cand,
                expected_size=cfg.soxr_size_bytes,
                expected_sha256=cfg.soxr_sha256,
                verify_hashes=cfg.verify_hashes,
                require_sha256=custom_soxr,
                cancel_event=cancel_event,
            )
            ext = _extract_soxr_from_zip(zip_cand, dll_dir, lic_dir, cancel_event=cancel_event)
            chk = probe_audio_cpp_resampler(dll_dir)
            if chk.get("soxr_exports_valid"):
                return {
                    "status": "copied_from_offline",
                    "ok": True,
                    "dll_path": ext["dll_path"],
                    "license_path": ext["license_path"],
                    "source": f"offline:{zip_cand.name}",
                    "sha256": zip_sha,
                    "license": INDEXTTS25_SOXR_LICENSE,
                    "hash_verified": bool(cfg.soxr_sha256),
                }

    # 4. Configurable verified download (non-fatal on failure so offline/airgapped still works)
    if allow_download and cfg.soxr_url:
        dl_dir = rt_dir / ".soxr_downloads"
        tmp_zip = dl_dir / _validate_safe_filename(cfg.soxr_filename or DEFAULT_SOXR_ZIP_FILENAME)
        custom_soxr = cfg.soxr_url != DEFAULT_SOXR_ZIP_URL
        soxr_ok = False
        try:
            soxr_urls = rewrite_indextts25_source_urls(
                cfg.soxr_url,
                kind="github",
                mirror_mode=cfg.mirror_mode,
                github_mirror=cfg.github_mirror,
                allow_insecure_http=cfg.allow_insecure_http,
            )
            src_used, _, zip_sha = _download_with_progress(
                soxr_urls,
                tmp_zip,
                label="libsoxr 私有重采样组件",
                expected_size=cfg.soxr_size_bytes,
                expected_sha256=cfg.soxr_sha256,
                verify_hashes=cfg.verify_hashes,
                require_sha256=custom_soxr,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                extra_space_bytes=int(cfg.soxr_size_bytes or 0) * 2,
                preferred_urls=(soxr_urls[0],) if cfg.github_mirror and soxr_urls else None,
            )
            ext = _extract_soxr_from_zip(tmp_zip, dll_dir, lic_dir, cancel_event=cancel_event)
            chk = probe_audio_cpp_resampler(dll_dir)
            if chk.get("soxr_exports_valid"):
                soxr_ok = True
                return {
                    "status": "downloaded",
                    "ok": True,
                    "dll_path": ext["dll_path"],
                    "license_path": ext["license_path"],
                    "source": src_used,
                    "sha256": zip_sha,
                    "license": INDEXTTS25_SOXR_LICENSE,
                    "hash_verified": bool(cfg.soxr_sha256),
                }
        except Indextts25CancelledError:
            raise
        except Exception as exc:
            return {
                "status": "download_failed",
                "ok": False,
                "dll_path": "",
                "source": "",
                "error": str(exc),
                "license": INDEXTTS25_SOXR_LICENSE,
                "hash_verified": False,
            }
        finally:
            if soxr_ok:
                shutil.rmtree(dl_dir, ignore_errors=True)

    return {
        "status": "missing",
        "ok": False,
        "dll_path": "",
        "source": "",
        "license": INDEXTTS25_SOXR_LICENSE,
        "hash_verified": False,
    }


def _dir_has_entries(path: Path) -> bool:
    """Return True when ``path`` is an existing directory containing at least one entry."""
    if not path.is_dir():
        return False
    try:
        return any(path.iterdir())
    except OSError:
        return True


def _swap_dir_atomic(src_dir: Path, dst_dir: Path, backup_dir: Path) -> bool:
    """Replace ``dst_dir`` with ``src_dir`` atomically, restoring backup if step 2 fails.

    If both commit and backup restore fail, raises an ``OSError`` containing the
    exact preserved ``backup_dir`` path so callers never delete the sole backup.
    """
    had_old = dst_dir.exists()
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    if had_old:
        backup_dir.parent.mkdir(parents=True, exist_ok=True)
        _replace_with_retry(dst_dir, backup_dir)
    try:
        _replace_with_retry(src_dir, dst_dir)
    except Exception as commit_exc:
        if had_old and backup_dir.exists() and not dst_dir.exists():
            try:
                _replace_with_retry(backup_dir, dst_dir)
            except OSError as restore_exc:
                logging.getLogger(__name__).error(
                    "IndexTTS 2.5 atomic dir swap failed (%s) and backup restore failed (%s); "
                    "preserving backup at %s (target=%s)",
                    commit_exc,
                    restore_exc,
                    backup_dir,
                    dst_dir,
                )
                raise OSError(
                    f"提交目录失败（{commit_exc}），且复原旧备份失败（{restore_exc}）；"
                    f"已保留旧资产备份于：{backup_dir}（原目标：{dst_dir}）"
                ) from commit_exc
        raise
    return had_old


def _swap_file_atomic(src_file: Path, dst_file: Path, backup_file: Path) -> bool:
    """Replace ``dst_file`` with ``src_file`` atomically, restoring backup if step 2 fails.

    If both commit and backup restore fail, raises an ``OSError`` containing the
    exact preserved ``backup_file`` path so callers never delete the sole backup.
    """
    had_old = dst_file.is_file()
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if had_old:
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        _replace_with_retry(dst_file, backup_file)
    try:
        _replace_with_retry(src_file, dst_file)
    except Exception as commit_exc:
        if had_old and backup_file.exists() and not dst_file.exists():
            try:
                _replace_with_retry(backup_file, dst_file)
            except OSError as restore_exc:
                logging.getLogger(__name__).error(
                    "IndexTTS 2.5 atomic file swap failed (%s) and backup restore failed (%s); "
                    "preserving backup at %s (target=%s)",
                    commit_exc,
                    restore_exc,
                    backup_file,
                    dst_file,
                )
                raise OSError(
                    f"提交文件失败（{commit_exc}），且复原旧备份失败（{restore_exc}）；"
                    f"已保留旧资产备份于：{backup_file}（原目标：{dst_file}）"
                ) from commit_exc
        raise
    return had_old


def install_indextts25_assets(
    runtime_dir: str | Path,
    *,
    source_config: Indextts25SourceConfig | None = None,
    overrides: Mapping[str, Any] | None = None,
    include_vulkan: bool = False,
    license_acknowledged: bool = False,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
) -> dict[str, Any]:
    """Install or update IndexTTS 2.5 model and audio.cpp runtime atomically.

    All downloads/copies, SHA-256 verification, GGUF header checks, and PE checks
    complete inside a staging directory first. Any error, hash mismatch, or cancel
    leaves the previous installation and ``ready.json`` completely intact.
    """
    cfg = (
        source_config
        if source_config is not None
        else Indextts25SourceConfig.from_env_and_mapping(overrides)
    )
    if cancel_event is not None and cancel_event.is_set():
        raise Indextts25CancelledError("安装已在开始前取消，旧有安装已保留。")
    root = indextts25_root_dir(runtime_dir)
    root.mkdir(parents=True, exist_ok=True)
    speedtest_cache: dict[str, Any] = {}

    # Persistent download cache survives cancel / process restart for Range resume.
    dl_dir = root / ".downloads"
    staging_root = root / f".staging_{uuid.uuid4().hex[:10]}"
    backup_root = root / f".backup_{uuid.uuid4().hex[:10]}"
    staging_root.mkdir(parents=True, exist_ok=True)

    swapped: list[tuple[Path, Path, bool]] = []
    install_committed = False
    preserve_backup_root = False
    try:
        offline_root = Path(cfg.offline_dir).expanduser().resolve() if cfg.offline_dir else None
        model_fname = _validate_safe_filename(cfg.model_filename)
        staged_model = staging_root / model_fname

        custom_model_url = cfg.model_url not in (
            DEFAULT_INDEXTTS25_MODEL_URL,
            DEFAULT_INDEXTTS25_MODEL_MIRROR_URL,
        )
        prev_stamp = read_indextts25_ready_stamp(runtime_dir)
        prev_tag = str((prev_stamp or {}).get("audiocpp_tag") or "").strip()
        want_vulkan = bool(include_vulkan or cfg.backend == "vulkan")
        custom_cpu_url = cfg.cpu_runtime_url != DEFAULT_CPU_RUNTIME_ZIP_URL
        custom_vk_url = cfg.vulkan_runtime_url != DEFAULT_VULKAN_RUNTIME_ZIP_URL
        existing_model = root.joinpath(*INDEXTTS25_MODELS_SUBDIR_PARTS) / model_fname
        existing_cpu_dir = root / INDEXTTS25_RUNTIME_CPU_SUBDIR
        existing_vk_dir = root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR
        soxr_allow_dl = (offline_root is None or not offline_root.is_dir()) and (
            client_factory is None
        )

        reused_model_ok = False
        reused_cpu_ok = False
        reused_vk_ok = False
        cpu_zip_size = 0
        cpu_zip_sha = ""
        vk_zip_size = 0
        vk_zip_sha = ""
        cpu_source_used = ""
        vk_source_used = ""

        def _raise_if_locked_pe(chk: Mapping[str, Any], label: str) -> None:
            for item in chk.get("invalid_pe") or ():
                if "io_error:" in str(item):
                    raise Indextts25AssetError(
                        f"{label}文件当前被占用或无访问权限，已保留原有安装：{item}"
                    )

        if offline_root is not None and offline_root.is_dir():
            src_model = _find_offline_file(
                offline_root,
                (
                    model_fname,
                    f"IndexTTS2.5-GGUF/{model_fname}",
                    f"models/IndexTTS2.5-GGUF/{model_fname}",
                ),
            )
            if src_model is None:
                raise Indextts25ValidationError(
                    f"离线目录中未找到模型文件 {model_fname}：{offline_root}"
                )
            model_size, model_sha = _verify_size_and_sha256(
                src_model,
                expected_size=cfg.model_size_bytes,
                expected_sha256=cfg.model_sha256,
                verify_hashes=cfg.verify_hashes,
                require_sha256=custom_model_url,
                cancel_event=cancel_event,
            )
            inspect_indextts25_gguf(src_model, expected_size=model_size)
            shutil.copy2(src_model, staged_model)
            model_source_used = f"offline:{src_model.name}"
        else:
            if (
                existing_model.is_file()
                and not existing_model.is_symlink()
                and str(cfg.model_sha256 or "").strip()
                and cfg.model_size_bytes
                and int(cfg.model_size_bytes) > 0
            ):
                try:
                    model_size, model_sha = _verify_size_and_sha256(
                        existing_model,
                        expected_size=cfg.model_size_bytes,
                        expected_sha256=cfg.model_sha256,
                        verify_hashes=True,
                        require_sha256=True,
                        cancel_event=cancel_event,
                    )
                    inspect_indextts25_gguf(existing_model, expected_size=model_size)
                    model_source_used = f"reused:{existing_model.name}"
                    reused_model_ok = True
                except Indextts25CancelledError:
                    raise
                except PermissionError as exc:
                    raise Indextts25AssetError(
                        f"模型文件 {model_fname} 当前被占用或无访问权限，已保留原有安装：{exc}"
                    ) from exc
                except Exception:
                    reused_model_ok = False
            if not reused_model_ok:
                dl_dir.mkdir(parents=True, exist_ok=True)
                model_cache = dl_dir / model_fname
                model_urls = rewrite_indextts25_source_urls(
                    cfg.model_url,
                    kind="hf",
                    mirror_mode=cfg.mirror_mode,
                    hf_endpoint=cfg.hf_endpoint,
                    allow_insecure_http=cfg.allow_insecure_http,
                )
                model_source_used, model_size, model_sha = _download_with_progress(
                    model_urls,
                    model_cache,
                    label="IndexTTS 2.5 Q8_0 模型",
                    expected_size=cfg.model_size_bytes,
                    expected_sha256=cfg.model_sha256,
                    verify_hashes=cfg.verify_hashes,
                    require_sha256=custom_model_url,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    client_factory=client_factory,
                    allow_insecure_http=cfg.allow_insecure_http,
                    validate_file=lambda p: inspect_indextts25_gguf(p),
                    session_cache=speedtest_cache,
                    speedtest_cache_key="indextts25_hf",
                    preferred_urls=(model_urls[0],) if cfg.hf_endpoint and model_urls else None,
                )
                shutil.copy2(model_cache, staged_model)

        inspect_indextts25_gguf(
            existing_model if reused_model_ok else staged_model,
            expected_size=model_size,
        )

        # Stage CPU runtime (reuse existing valid runtime_cpu on online repair/re-check)
        cpu_zip_fname = _validate_safe_filename(cfg.cpu_runtime_filename)
        staged_cpu_zip = staging_root / cpu_zip_fname
        staged_cpu_dir = staging_root / INDEXTTS25_RUNTIME_CPU_SUBDIR
        if offline_root is not None and offline_root.is_dir():
            src_cpu_zip = _find_offline_file(
                offline_root,
                (cfg.cpu_runtime_filename, DEFAULT_CPU_RUNTIME_ZIP_FILENAME),
            )
            src_cpu_dir = offline_root / INDEXTTS25_RUNTIME_CPU_SUBDIR
            if src_cpu_zip is not None:
                shutil.copy2(src_cpu_zip, staged_cpu_zip)
                cpu_zip_size, cpu_zip_sha = _verify_size_and_sha256(
                    staged_cpu_zip,
                    expected_size=cfg.cpu_runtime_size_bytes,
                    expected_sha256=cfg.cpu_runtime_sha256,
                    verify_hashes=cfg.verify_hashes,
                    require_sha256=custom_cpu_url,
                    cancel_event=cancel_event,
                )
                _safe_extract_zip(staged_cpu_zip, staged_cpu_dir, cancel_event=cancel_event)
                cpu_source_used = f"offline:{src_cpu_zip.name}"
            elif src_cpu_dir.is_dir():
                shutil.copytree(src_cpu_dir, staged_cpu_dir)
                cpu_zip_size, cpu_zip_sha = 0, ""
                cpu_source_used = f"offline:{src_cpu_dir.name}"
            else:
                raise Indextts25ValidationError(
                    f"离线目录中未找到 CPU 运行时包或目录：{offline_root}"
                )
        else:
            if (
                not custom_cpu_url
                and existing_cpu_dir.is_dir()
                and not existing_cpu_dir.is_symlink()
                and ((not prev_tag) or prev_tag == AUDIOCPP_RELEASE_TAG)
            ):
                cpu_prev = validate_indextts25_runtime(existing_cpu_dir, backend="cpu")
                _raise_if_locked_pe(cpu_prev, "CPU 运行时")
                if cpu_prev.get("valid"):
                    reused_cpu_ok = True
                    cpu_source_used = "reused:runtime_cpu"
                    cpu_zip_size = int((prev_stamp or {}).get("cpu_runtime_size_bytes") or 0)
                    cpu_zip_sha = str((prev_stamp or {}).get("cpu_runtime_sha256") or "")
            if not reused_cpu_ok:
                dl_dir.mkdir(parents=True, exist_ok=True)
                cpu_cache = dl_dir / cpu_zip_fname
                cpu_urls = rewrite_indextts25_source_urls(
                    cfg.cpu_runtime_url,
                    kind="github",
                    mirror_mode=cfg.mirror_mode,
                    github_mirror=cfg.github_mirror,
                    allow_insecure_http=cfg.allow_insecure_http,
                )
                cpu_source_used, cpu_zip_size, cpu_zip_sha = _download_with_progress(
                    cpu_urls,
                    cpu_cache,
                    label="audio.cpp CPU 运行时",
                    expected_size=cfg.cpu_runtime_size_bytes,
                    expected_sha256=cfg.cpu_runtime_sha256,
                    verify_hashes=cfg.verify_hashes,
                    require_sha256=custom_cpu_url,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    client_factory=client_factory,
                    allow_insecure_http=cfg.allow_insecure_http,
                    extra_space_bytes=int(cfg.cpu_runtime_size_bytes or 0) * 2,
                    session_cache=speedtest_cache,
                    speedtest_cache_key="indextts25_github",
                    preferred_urls=(cpu_urls[0],) if cfg.github_mirror and cpu_urls else None,
                )
                _safe_extract_zip(cpu_cache, staged_cpu_dir, cancel_event=cancel_event)

        cpu_dir_or_staged = existing_cpu_dir if reused_cpu_ok else staged_cpu_dir
        cpu_check = validate_indextts25_runtime(cpu_dir_or_staged, backend="cpu")
        if not cpu_check["valid"]:
            raise Indextts25ValidationError(
                "CPU 运行时校验未通过："
                + ", ".join(cpu_check["missing"] + cpu_check["invalid_pe"])
            )

        # Provision app-private x64 soxr.dll (existing -> bundle -> offline -> download).
        # Never fails hard in offline airgapped test installs without a bundle.
        soxr_cpu_info = ensure_indextts25_private_soxr(
            cpu_dir_or_staged,
            source_config=cfg,
            offline_dir=offline_root,
            allow_download=soxr_allow_dl,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            client_factory=client_factory,
        )

        # Optional Vulkan runtime
        staged_vk_dir: Path | None = None
        if want_vulkan:
            vk_zip_fname = _validate_safe_filename(cfg.vulkan_runtime_filename)
            staged_vk_zip = staging_root / vk_zip_fname
            staged_vk_dir = staging_root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR
            if offline_root is not None and offline_root.is_dir():
                src_vk_zip = _find_offline_file(
                    offline_root,
                    (cfg.vulkan_runtime_filename, DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME),
                )
                src_vk_dir = offline_root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR
                if src_vk_zip is not None:
                    shutil.copy2(src_vk_zip, staged_vk_zip)
                    vk_zip_size, vk_zip_sha = _verify_size_and_sha256(
                        staged_vk_zip,
                        expected_size=cfg.vulkan_runtime_size_bytes,
                        expected_sha256=cfg.vulkan_runtime_sha256,
                        verify_hashes=cfg.verify_hashes,
                        require_sha256=custom_vk_url,
                        cancel_event=cancel_event,
                    )
                    _safe_extract_zip(staged_vk_zip, staged_vk_dir, cancel_event=cancel_event)
                    vk_source_used = f"offline:{src_vk_zip.name}"
                elif src_vk_dir.is_dir():
                    shutil.copytree(src_vk_dir, staged_vk_dir)
                    vk_source_used = f"offline:{src_vk_dir.name}"
                else:
                    staged_vk_dir = None
            else:
                if (
                    not custom_vk_url
                    and existing_vk_dir.is_dir()
                    and not existing_vk_dir.is_symlink()
                    and ((not prev_tag) or prev_tag == AUDIOCPP_RELEASE_TAG)
                ):
                    vk_prev = validate_indextts25_runtime(existing_vk_dir, backend="vulkan")
                    _raise_if_locked_pe(vk_prev, "Vulkan 运行时")
                    if vk_prev.get("valid"):
                        reused_vk_ok = True
                        vk_source_used = "reused:runtime_vulkan"
                        vk_zip_size = int((prev_stamp or {}).get("vulkan_runtime_size_bytes") or 0)
                        vk_zip_sha = str((prev_stamp or {}).get("vulkan_runtime_sha256") or "")
                        staged_vk_dir = None
                if not reused_vk_ok:
                    dl_dir.mkdir(parents=True, exist_ok=True)
                    vk_cache = dl_dir / vk_zip_fname
                    vk_urls = rewrite_indextts25_source_urls(
                        cfg.vulkan_runtime_url,
                        kind="github",
                        mirror_mode=cfg.mirror_mode,
                        github_mirror=cfg.github_mirror,
                        allow_insecure_http=cfg.allow_insecure_http,
                    )
                    vk_source_used, vk_zip_size, vk_zip_sha = _download_with_progress(
                        vk_urls,
                        vk_cache,
                        label="audio.cpp Vulkan 运行时（候选）",
                        expected_size=cfg.vulkan_runtime_size_bytes,
                        expected_sha256=cfg.vulkan_runtime_sha256,
                        verify_hashes=cfg.verify_hashes,
                        require_sha256=custom_vk_url,
                        cancel_event=cancel_event,
                        progress_callback=progress_callback,
                        client_factory=client_factory,
                        allow_insecure_http=cfg.allow_insecure_http,
                        extra_space_bytes=int(cfg.vulkan_runtime_size_bytes or 0) * 2,
                        session_cache=speedtest_cache,
                        speedtest_cache_key="indextts25_github",
                        preferred_urls=(
                            (vk_urls[0],) if cfg.github_mirror and vk_urls else None
                        ),
                    )
                    _safe_extract_zip(vk_cache, staged_vk_dir, cancel_event=cancel_event)

            vk_dir_or_staged = existing_vk_dir if reused_vk_ok else staged_vk_dir
            if vk_dir_or_staged is not None:
                vk_check = validate_indextts25_runtime(vk_dir_or_staged, backend="vulkan")
                if not vk_check["valid"]:
                    raise Indextts25ValidationError(
                        "Vulkan 运行时校验未通过："
                        + ", ".join(vk_check["missing"] + vk_check["invalid_pe"])
                    )
                ensure_indextts25_private_soxr(
                    vk_dir_or_staged,
                    source_config=cfg,
                    offline_dir=offline_root,
                    allow_download=soxr_allow_dl,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    client_factory=client_factory,
                )

        if cancel_event is not None and cancel_event.is_set():
            raise Indextts25CancelledError("安装已在提交前取消，旧有安装已保留。")

        prev_soxr_status = str((prev_stamp or {}).get("soxr_status") or "")
        cur_soxr_status = str(soxr_cpu_info.get("status") or "")
        soxr_stamp_ok = (prev_soxr_status == cur_soxr_status) or (
            cur_soxr_status in ("present", "already_present")
            and prev_soxr_status
            in (
                "present",
                "already_present",
                "downloaded",
                "copied_from_bundle",
                "copied_from_offline",
            )
        )
        stamp_ok = (
            isinstance(prev_stamp, Mapping)
            and bool(prev_stamp.get("ready", False))
            and str(prev_stamp.get("model_rel_path") or "")
            == "/".join((*INDEXTTS25_MODELS_SUBDIR_PARTS, model_fname))
            and prev_tag == AUDIOCPP_RELEASE_TAG
            and soxr_stamp_ok
        )
        if (
            reused_model_ok
            and reused_cpu_ok
            and (not want_vulkan or reused_vk_ok)
            and stamp_ok
        ):
            install_committed = True
            return indextts25_runtime_status(runtime_dir, backend=cfg.backend)

        # Atomic commit with rollback tracking (skip swapping reused files/dirs in place!)
        backup_root.mkdir(parents=True, exist_ok=True)
        final_model = root.joinpath(*INDEXTTS25_MODELS_SUBDIR_PARTS) / model_fname
        final_cpu_dir = root / INDEXTTS25_RUNTIME_CPU_SUBDIR
        final_vk_dir = root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR

        if not reused_model_ok:
            had_model = _swap_file_atomic(staged_model, final_model, backup_root / model_fname)
            swapped.append((final_model, backup_root / model_fname, had_model))

        if not reused_cpu_ok:
            had_cpu = _swap_dir_atomic(
                staged_cpu_dir, final_cpu_dir, backup_root / INDEXTTS25_RUNTIME_CPU_SUBDIR
            )
            swapped.append((final_cpu_dir, backup_root / INDEXTTS25_RUNTIME_CPU_SUBDIR, had_cpu))

        if staged_vk_dir is not None and not reused_vk_ok:
            had_vk = _swap_dir_atomic(
                staged_vk_dir, final_vk_dir, backup_root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR
            )
            swapped.append((final_vk_dir, backup_root / INDEXTTS25_RUNTIME_VULKAN_SUBDIR, had_vk))

        stamp_payload: dict[str, Any] = {
            "schema_version": INDEXTTS25_READY_SCHEMA_VERSION,
            "engine_family": INDEXTTS25_ENGINE_FAMILY,
            "ready": True,
            "audiocpp_tag": AUDIOCPP_RELEASE_TAG,
            "hf_repo": INDEXTTS25_HF_REPO,
            "hf_revision": INDEXTTS25_HF_REVISION,
            "model_rel_path": "/".join((*INDEXTTS25_MODELS_SUBDIR_PARTS, model_fname)),
            "model_size_bytes": model_size,
            "model_sha256": model_sha,
            "model_hash_verified": bool(cfg.model_sha256),
            "model_source": model_source_used,
            "runtime_cpu_rel_dir": INDEXTTS25_RUNTIME_CPU_SUBDIR,
            "cpu_runtime_size_bytes": cpu_zip_size,
            "cpu_runtime_sha256": cpu_zip_sha,
            "cpu_runtime_hash_verified": bool(cfg.cpu_runtime_sha256) if cpu_zip_sha else False,
            "cpu_runtime_source": cpu_source_used,
            "runtime_vulkan_rel_dir": INDEXTTS25_RUNTIME_VULKAN_SUBDIR,
            "vulkan_installed": bool(reused_vk_ok or staged_vk_dir is not None),
            "vulkan_runtime_size_bytes": vk_zip_size,
            "vulkan_runtime_sha256": vk_zip_sha,
            "vulkan_runtime_hash_verified": bool(cfg.vulkan_runtime_sha256) if vk_zip_sha else False,
            "vulkan_runtime_source": vk_source_used,
            "soxr_status": str(soxr_cpu_info.get("status") or "missing"),
            "soxr_source": str(soxr_cpu_info.get("source") or ""),
            "soxr_sha256": str(soxr_cpu_info.get("sha256") or ""),
            "soxr_license": INDEXTTS25_SOXR_LICENSE,
            "license_notice_version": INDEXTTS25_LICENSE_VERSION,
            "license_acknowledged": bool(license_acknowledged),
            "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        _atomic_write_json(indextts25_ready_stamp_path(runtime_dir), stamp_payload)
        install_committed = True
        return indextts25_runtime_status(runtime_dir, backend=cfg.backend)
    except Exception as exc:
        # Roll back any committed entries so the prior working install & ready.json remain intact.
        # Never discard backup_root if ANY old asset could not be restored to its original path.
        unrestored: list[tuple[Path, Path, str]] = []
        for dst_path, bak_path, had_old in reversed(swapped):
            try:
                if dst_path.is_dir():
                    shutil.rmtree(dst_path)
                elif dst_path.is_file() or dst_path.is_symlink():
                    dst_path.unlink(missing_ok=True)
                if had_old and bak_path.exists():
                    _replace_with_retry(bak_path, dst_path)
            except OSError as restore_exc:
                if had_old and bak_path.exists():
                    preserve_backup_root = True
                    unrestored.append((dst_path, bak_path, str(restore_exc)))
                    logging.getLogger(__name__).error(
                        "IndexTTS 2.5 outer rollback failed to restore %s -> %s (%s); "
                        "preserving backup directory %s",
                        bak_path,
                        dst_path,
                        restore_exc,
                        backup_root,
                    )
        if _dir_has_entries(backup_root):
            preserve_backup_root = True
        if preserve_backup_root:
            logging.getLogger(__name__).error(
                "IndexTTS 2.5 install failed (%s) with unrestored backup preserved at %s",
                exc,
                backup_root,
            )
            if str(backup_root) not in str(exc):
                detail_items = "; ".join(
                    f"{bak} -> {dst} ({err})" for dst, bak, err in unrestored
                )
                extra = f"（未复原项：{detail_items}）" if detail_items else ""
                raise OSError(
                    f"IndexTTS 2.5 安装失败且部分旧资产复原未完成（原错误：{exc}）；"
                    f"已保留旧资产备份目录于：{backup_root}{extra}"
                ) from exc
        raise
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(staging_root, ignore_errors=True)
        if install_committed or (
            not preserve_backup_root and not _dir_has_entries(backup_root)
        ):
            with contextlib.suppress(OSError):
                shutil.rmtree(backup_root, ignore_errors=True)
        if install_committed:
            with contextlib.suppress(OSError):
                shutil.rmtree(dl_dir, ignore_errors=True)


def import_indextts25_from_local(
    runtime_dir: str | Path,
    local_source_dir: str | Path,
    *,
    include_vulkan: bool = False,
    license_acknowledged: bool = False,
    verify_hashes: bool = True,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Import IndexTTS 2.5 model and audio.cpp runtime from a local offline directory."""
    src_dir = Path(local_source_dir).expanduser().resolve()
    if not src_dir.is_dir():
        raise Indextts25ValidationError(f"本地离线导入目录不存在：{src_dir}")
    cfg = Indextts25SourceConfig.from_env_and_mapping(
        {
            "offline_dir": str(src_dir),
            "verify_hashes": verify_hashes,
        }
    )
    return install_indextts25_assets(
        runtime_dir,
        source_config=cfg,
        include_vulkan=include_vulkan,
        license_acknowledged=license_acknowledged,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )


__all__ = [
    "AUDIOCPP_RELEASE_TAG",
    "AUDIOCPP_RELEASE_URL_PREFIX",
    "DEFAULT_CPU_RUNTIME_ZIP_FILENAME",
    "DEFAULT_CPU_RUNTIME_ZIP_SHA256",
    "DEFAULT_CPU_RUNTIME_ZIP_SIZE_BYTES",
    "DEFAULT_CPU_RUNTIME_ZIP_URL",
    "DEFAULT_INDEXTTS25_MODEL_MIRROR_URL",
    "DEFAULT_INDEXTTS25_MODEL_SHA256",
    "DEFAULT_INDEXTTS25_MODEL_SIZE_BYTES",
    "DEFAULT_INDEXTTS25_MODEL_URL",
    "DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME",
    "DEFAULT_VULKAN_RUNTIME_ZIP_SHA256",
    "DEFAULT_VULKAN_RUNTIME_ZIP_SIZE_BYTES",
    "DEFAULT_VULKAN_RUNTIME_ZIP_URL",
    "INDEXTTS25_DEFAULT_MODEL_ID",
    "INDEXTTS25_ENCODER_RATE_HZ",
    "INDEXTTS25_ENGINE_FAMILY",
    "INDEXTTS25_EXPECTED_SAMPLE_RATE",
    "INDEXTTS25_FAMILY_ARG",
    "INDEXTTS25_HF_REPO",
    "INDEXTTS25_HF_REVISION",
    "INDEXTTS25_LICENSE_NOTICE_ZH",
    "INDEXTTS25_LICENSE_VERSION",
    "INDEXTTS25_MODEL_FILENAME",
    "INDEXTTS25_MODEL_LICENSE_NAME",
    "INDEXTTS25_READY_SCHEMA_VERSION",
    "INDEXTTS25_READY_STAMP_NAME",
    "INDEXTTS25_RUNTIME_LICENSE",
    "INDEXTTS25_SUBDIR_NAME",
    "INDEXTTS25_TESTED_BOUNDARIES_ZH",
    "INDEXTTS25_VARIANT",
    "Indextts25AssetError",
    "Indextts25BackendKind",
    "Indextts25CancelledError",
    "Indextts25SourceConfig",
    "Indextts25SourceNotConfiguredError",
    "Indextts25ValidationError",
    "DEFAULT_SOXR_DLL_SHA256",
    "DEFAULT_SOXR_ZIP_FILENAME",
    "DEFAULT_SOXR_ZIP_SHA256",
    "DEFAULT_SOXR_ZIP_SIZE_BYTES",
    "DEFAULT_SOXR_ZIP_URL",
    "INDEXTTS25_SOXR_LICENSE",
    "detect_vulkan_discrete_gpu",
    "diagnose_indextts25_private_deps",
    "ensure_indextts25_private_soxr",
    "import_indextts25_from_local",
    "indextts25_model_path",
    "indextts25_ready_stamp_path",
    "indextts25_refs_16k_dir",
    "indextts25_refs_dir",
    "indextts25_resumable_cache_info",
    "indextts25_root_dir",
    "indextts25_runtime_cpu_dir",
    "indextts25_runtime_status",
    "indextts25_runtime_vulkan_dir",
    "inspect_indextts25_gguf",
    "install_indextts25_assets",
    "is_indextts25_ready",
    "prepare_indextts25_reference_for_runtime",
    "read_indextts25_ready_stamp",
    "resolve_indextts25_asset_paths",
    "rewrite_indextts25_source_urls",
    "validate_indextts25_runtime",
]
