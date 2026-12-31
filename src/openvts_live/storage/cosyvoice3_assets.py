"""Standalone Fun-CosyVoice3-0.5B-2512 GGUF asset manager & self-maintenance (`high` tier).

Pure-Python (zero ``torch``, zero GPU initialization, zero dependency on legacy
PyTorch CosyVoice2 venvs or ``build/`` directories).

Manages the isolated ``<runtime_dir>/cosyvoice3_gguf/`` layout:
- ``CosyVoice3-2512_Q4_K_M.gguf`` (or configured quantization/mirror artifact)
- ``speech_tokenizer_v3.int8.onnx`` & ``campplus.int8.onnx`` INT8 ONNX frontend models
- ``runtime/cosyvoice-server.exe`` (+ ``cosyvoice-cli.exe``, ``cosyvoice.dll``,
  ``onnxruntime.dll``, ``onnxruntime_providers_shared.dll`` from ``Lourdle/cosyvoice.cpp``)
- Independent GGML 1.x backend DLLs inside ``runtime/`` (Vulkan discrete GPU default,
  explicit CPU fallback, or configurable CUDA companion package)
- Portable ready stamp ``.cosyvoice3_ready.json`` storing relative paths only.

Design rules:
- Configurable sources/mirrors/custom packages via ``CosyVoice3SourceConfig`` or
  ``OPENVTS_COSYVOICE3_*`` env vars; supports internal HTTP mirrors when explicitly
  opted in (``allow_insecure_http=True``) and keeps size/SHA-256/header integrity checks
  tied to the selected source and version.
- Atomic staging + backup/rollback on download, offline import, cancel, or error so a
  previously working ``high`` runtime (CosyVoice3 or legacy CosyVoice2) is never harmed.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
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

COSYVOICE3_ENGINE_FAMILY = "cosyvoice3_gguf"
COSYVOICE3_SUBDIR_NAME = "cosyvoice3_gguf"
COSYVOICE3_RUNTIME_SUBDIR_NAME = "runtime"
COSYVOICE3_REFS_SUBDIR_NAME = "cosyvoice3_refs"
COSYVOICE3_READY_STAMP_NAME = ".cosyvoice3_ready.json"
COSYVOICE3_READY_SCHEMA_VERSION = 1

COSYVOICE3_EXPECTED_ARCH = "cosyvoice3-2512"
COSYVOICE3_EXPECTED_SAMPLE_RATE = 24000
COSYVOICE3_HF_REPO = "Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF"
COSYVOICE3_HF_REVISION = "ab01740bbbfcc059fd748163787554f7c8977e64"
COSYVOICE3_CPP_TAG = "v0.2.1"
COSYVOICE3_CPP_COMMIT = "81ce60c"
GGML_RUNTIME_TAG = "b12359"
GGML_VULKAN_MIN_PRECOMPILED_BYTES = 20 * 1024 * 1024  # b12359=42.14 MB vs bad b13800=8.56 MB

DEFAULT_MODEL_FILENAME = "CosyVoice3-2512_Q4_K_M.gguf"
DEFAULT_MODEL_URL = (
    f"https://huggingface.co/{COSYVOICE3_HF_REPO}/resolve/"
    f"{COSYVOICE3_HF_REVISION}/{DEFAULT_MODEL_FILENAME}"
)
DEFAULT_MODEL_SIZE_BYTES = 629_141_792
DEFAULT_MODEL_SHA256 = "eb40867e270abdcde4ea958e634d5932702e16545d46336659fed9f8f462bc02"

DEFAULT_SPEECH_TOKENIZER_FILENAME = "speech_tokenizer_v3.int8.onnx"
DEFAULT_SPEECH_TOKENIZER_URL = (
    f"https://huggingface.co/{COSYVOICE3_HF_REPO}/resolve/"
    f"{COSYVOICE3_HF_REVISION}/frontend-onnx/{DEFAULT_SPEECH_TOKENIZER_FILENAME}"
)
DEFAULT_SPEECH_TOKENIZER_SIZE_BYTES = 244_237_335
DEFAULT_SPEECH_TOKENIZER_SHA256 = (
    "d7caa04fbc2f54af196906469471b607ce2594b7e92ac07dddfb315103a74c72"
)

DEFAULT_CAMPPLUS_FILENAME = "campplus.int8.onnx"
DEFAULT_CAMPPLUS_URL = (
    f"https://huggingface.co/{COSYVOICE3_HF_REPO}/resolve/"
    f"{COSYVOICE3_HF_REVISION}/frontend-onnx/{DEFAULT_CAMPPLUS_FILENAME}"
)
DEFAULT_CAMPPLUS_SIZE_BYTES = 8_654_637
DEFAULT_CAMPPLUS_SHA256 = "96b05369863f6cad4a3905206bb376915c2d61af0db16508eeaf2910a0c8a80a"

DEFAULT_RUNTIME_ZIP_FILENAME = "cosyvoice-81ce60c-windows-x64-miniaudio-no_icu.zip"
DEFAULT_RUNTIME_ZIP_URL = (
    f"https://github.com/Lourdle/cosyvoice.cpp/releases/download/"
    f"{COSYVOICE3_CPP_TAG}/{DEFAULT_RUNTIME_ZIP_FILENAME}"
)
DEFAULT_RUNTIME_ZIP_SIZE_BYTES = 9_033_799
DEFAULT_RUNTIME_ZIP_SHA256 = "f196f0c2c65bc0f825108629ecdabfdad79bfbf080a6aac1f67763b7b0e1081b"

REQUIRED_RUNTIME_FILES: tuple[str, ...] = (
    "cosyvoice.dll",
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
)
OPTIONAL_RUNTIME_FILES: tuple[str, ...] = (
    "cosyvoice-cli.exe",
    "cosyvoice-server.exe",
    "quantize.exe",
)

CosyVoice3BackendKind = Literal["vulkan", "cpu", "cuda"]

# Independent GGML v1.0.0 (b12359) companion runtime specs.
# CRITICAL: llama.cpp b13800 ggml-vulkan.dll (8.56 MB runtime codegen) produces full-band
# white noise with cosyvoice.cpp v0.2.1 on both Intel and AMD Vulkan GPUs.
# Always default to b12359 (42.14 MB precompiled shaders), verified clean on R9700 & CPU.
GGML_PACKAGE_SPECS: dict[str, dict[str, Any]] = {
    "vulkan": {
        "backend": "vulkan",
        "filename": "llama-b12359-bin-win-vulkan-x64.zip",
        "url": (
            "https://github.com/ggml-org/llama.cpp/releases/download/"
            "b12359/llama-b12359-bin-win-vulkan-x64.zip"
        ),
        "size_bytes": 38_090_643,
        "sha256": "e8d18c6e4210cca87e7307c2ea78363ac8d158e4e1397358ec96ab70b53a0d5e",
        "required_dlls": ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll"),
        "required_dll_globs": (),
        "copy_globs": ("ggml*.dll", "libomp*.dll"),
        "usable_default": True,
        "notes_zh": (
            "GGML v1.0.0（b12359）实测兼容包：含预编译 Vulkan shader（42.14 MB）与全套 "
            "CPU ISA 变体，AMD R9700 / CPU 均已验证无白噪（禁混用 b13800 Vulkan）。"
        ),
    },
    "cpu": {
        "backend": "cpu",
        "filename": "llama-b12359-bin-win-vulkan-x64.zip",
        "url": (
            "https://github.com/ggml-org/llama.cpp/releases/download/"
            "b12359/llama-b12359-bin-win-vulkan-x64.zip"
        ),
        "size_bytes": 38_090_643,
        "sha256": "e8d18c6e4210cca87e7307c2ea78363ac8d158e4e1397358ec96ab70b53a0d5e",
        "required_dlls": ("ggml.dll", "ggml-base.dll"),
        "required_dll_globs": (),
        "copy_globs": ("ggml*.dll", "libomp*.dll"),
        "usable_default": True,
        "notes_zh": (
            "复用已校验 b12359（GGML v1.0.0）发布包内的全套 CPU ISA 变体"
            "（无须单独维护未校验的 CPU zip；运行时显式选 --backend cpu）。"
        ),
    },
    "cuda": {
        "backend": "cuda",
        "filename": "",
        "url": "",
        "size_bytes": None,
        "sha256": "",
        "required_dlls": ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll"),
        "required_dll_globs": ("cudart64_*.dll", "cublas64_*.dll"),
        "copy_globs": ("ggml*.dll", "libomp*.dll", "cudart64_*.dll", "cublas64_*.dll"),
        "usable_default": False,
        "notes_zh": (
            "预编译 GGML CUDA 在 cosyvoice.cpp Issue #15 中存在已知噪音报告；"
            "仅在显式配置已验证配套包 URL/校验后使用，默认推荐 b12359 Vulkan。"
        ),
    },
}

REQUIRED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endofprompt|>",
    "[laughter]",
    "[breath]",
)

_ENV_PREFIX = "OPENVTS_COSYVOICE3_"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_ZIP_ENTRIES = 512
_MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_HF_MIRROR_DEFAULT = "https://hf-mirror.com"
_CN_GITHUB_MIRROR_PREFIX = "https://gh-proxy.com/"

_VIRTUAL_GPU_TOKENS = (
    "microsoft basic render",
    "llvmpipe",
    "swiftshader",
    "warp",
    "vmware",
    "virtualbox",
    "rdp",
    "parsec",
    "remote",
)
_INTEGRATED_GPU_TOKENS = (
    "uhd graphics",
    "iris xe",
    "iris(r)",
    "hd graphics",
    "radeon(tm) graphics",
    "radeon graphics",
    "vega 8",
    "vega 7",
    "vega 6",
    "610m",
    "660m",
    "680m",
    "740m",
    "760m",
    "780m",
    "880m",
    "890m",
)
_DISCRETE_GPU_TOKENS = (
    "rtx",
    "gtx",
    "r9700",
    "radeon ai pro",
    "radeon pro",
    "radeon rx",
    "rx 7",
    "rx 6",
    "rx 9",
    "w7",
    "arc a",
    "arc b",
    "arc pro",
    "quadro",
    "tesla",
    "instinct",
)

ProgressCallback = Callable[[str, int, int, str], None]


class CosyVoice3AssetError(RuntimeError):
    """Structured error for CosyVoice3 GGUF validation, download, or import."""

    code: str = "cosyvoice3_asset_error"

    def __init__(self, message: str, *, code: str | None = None, user_message: str = "") -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.user_message = user_message or message


class CosyVoice3CancelledError(CosyVoice3AssetError):
    code = "cosyvoice3_cancelled"


class CosyVoice3ValidationError(CosyVoice3AssetError):
    code = "cosyvoice3_validation_failed"


class CosyVoice3SourceNotConfiguredError(CosyVoice3AssetError):
    code = "cosyvoice3_source_not_configured"


@dataclass(frozen=True, slots=True)
class CosyVoice3SourceConfig:
    """Configurable artifact sources, mirrors, and per-source integrity pins.

    Changing URLs/mirrors/versions never requires editing source code. When a
    custom mirror or rebuilt package is configured, callers should supply the
    corresponding ``*_sha256`` and ``*_size_bytes`` for that artifact.
    """

    model_url: str = DEFAULT_MODEL_URL
    model_filename: str = DEFAULT_MODEL_FILENAME
    model_size_bytes: int | None = DEFAULT_MODEL_SIZE_BYTES
    model_sha256: str = DEFAULT_MODEL_SHA256

    speech_tokenizer_url: str = DEFAULT_SPEECH_TOKENIZER_URL
    speech_tokenizer_filename: str = DEFAULT_SPEECH_TOKENIZER_FILENAME
    speech_tokenizer_size_bytes: int | None = DEFAULT_SPEECH_TOKENIZER_SIZE_BYTES
    speech_tokenizer_sha256: str = DEFAULT_SPEECH_TOKENIZER_SHA256

    campplus_url: str = DEFAULT_CAMPPLUS_URL
    campplus_filename: str = DEFAULT_CAMPPLUS_FILENAME
    campplus_size_bytes: int | None = DEFAULT_CAMPPLUS_SIZE_BYTES
    campplus_sha256: str = DEFAULT_CAMPPLUS_SHA256

    runtime_url: str = DEFAULT_RUNTIME_ZIP_URL
    runtime_filename: str = DEFAULT_RUNTIME_ZIP_FILENAME
    runtime_size_bytes: int | None = DEFAULT_RUNTIME_ZIP_SIZE_BYTES
    runtime_sha256: str = DEFAULT_RUNTIME_ZIP_SHA256

    ggml_backend: str = "vulkan"
    ggml_url: str = ""
    ggml_filename: str = ""
    ggml_size_bytes: int | None = None
    ggml_sha256: str = ""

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
    ) -> CosyVoice3SourceConfig:
        src_env = os.environ if env is None else env
        data = dict(overrides or {})

        def _pick_str(key: str, env_name: str, default: str = "") -> str:
            if key in data and data[key] is not None:
                return str(data[key]).strip()
            return str(src_env.get(env_name) or default).strip()

        def _pick_int(key: str, env_name: str, default: int | None) -> int | None:
            raw = data.get(key) if key in data else src_env.get(env_name)
            if raw is None or str(raw).strip() == "":
                return default
            try:
                val = int(raw)
                return val if val > 0 else None
            except (TypeError, ValueError):
                return default

        def _pick_bool(key: str, env_name: str, default: bool) -> bool:
            raw = data.get(key) if key in data else src_env.get(env_name)
            if raw is None or str(raw).strip() == "":
                return default
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("1", "true", "yes", "on")

        backend = _pick_str("ggml_backend", f"{_ENV_PREFIX}BACKEND", "vulkan").lower()
        if backend not in GGML_PACKAGE_SPECS:
            backend = "vulkan"
        spec = GGML_PACKAGE_SPECS[backend]

        model_url = _pick_str("model_url", f"{_ENV_PREFIX}MODEL_URL", DEFAULT_MODEL_URL)
        model_sha = _pick_str("model_sha256", f"{_ENV_PREFIX}MODEL_SHA256", "")
        model_size = _pick_int("model_size_bytes", f"{_ENV_PREFIX}MODEL_SIZE_BYTES", None)
        if not model_sha and model_url == DEFAULT_MODEL_URL:
            model_sha = DEFAULT_MODEL_SHA256
        if model_size is None and model_url == DEFAULT_MODEL_URL:
            model_size = DEFAULT_MODEL_SIZE_BYTES

        tok_url = _pick_str(
            "speech_tokenizer_url",
            f"{_ENV_PREFIX}SPEECH_TOKENIZER_URL",
            DEFAULT_SPEECH_TOKENIZER_URL,
        )
        tok_sha = _pick_str(
            "speech_tokenizer_sha256", f"{_ENV_PREFIX}SPEECH_TOKENIZER_SHA256", ""
        )
        tok_size = _pick_int(
            "speech_tokenizer_size_bytes", f"{_ENV_PREFIX}SPEECH_TOKENIZER_SIZE_BYTES", None
        )
        if not tok_sha and tok_url == DEFAULT_SPEECH_TOKENIZER_URL:
            tok_sha = DEFAULT_SPEECH_TOKENIZER_SHA256
        if tok_size is None and tok_url == DEFAULT_SPEECH_TOKENIZER_URL:
            tok_size = DEFAULT_SPEECH_TOKENIZER_SIZE_BYTES

        cam_url = _pick_str("campplus_url", f"{_ENV_PREFIX}CAMPPLUS_URL", DEFAULT_CAMPPLUS_URL)
        cam_sha = _pick_str("campplus_sha256", f"{_ENV_PREFIX}CAMPPLUS_SHA256", "")
        cam_size = _pick_int("campplus_size_bytes", f"{_ENV_PREFIX}CAMPPLUS_SIZE_BYTES", None)
        if not cam_sha and cam_url == DEFAULT_CAMPPLUS_URL:
            cam_sha = DEFAULT_CAMPPLUS_SHA256
        if cam_size is None and cam_url == DEFAULT_CAMPPLUS_URL:
            cam_size = DEFAULT_CAMPPLUS_SIZE_BYTES

        rt_url = _pick_str("runtime_url", f"{_ENV_PREFIX}RUNTIME_URL", DEFAULT_RUNTIME_ZIP_URL)
        rt_sha = _pick_str("runtime_sha256", f"{_ENV_PREFIX}RUNTIME_SHA256", "")
        rt_size = _pick_int("runtime_size_bytes", f"{_ENV_PREFIX}RUNTIME_SIZE_BYTES", None)
        if not rt_sha and rt_url == DEFAULT_RUNTIME_ZIP_URL:
            rt_sha = DEFAULT_RUNTIME_ZIP_SHA256
        if rt_size is None and rt_url == DEFAULT_RUNTIME_ZIP_URL:
            rt_size = DEFAULT_RUNTIME_ZIP_SIZE_BYTES

        ggml_url = _pick_str("ggml_url", f"{_ENV_PREFIX}GGML_URL", str(spec["url"] or ""))
        ggml_sha = _pick_str("ggml_sha256", f"{_ENV_PREFIX}GGML_SHA256", "")
        ggml_size = _pick_int("ggml_size_bytes", f"{_ENV_PREFIX}GGML_SIZE_BYTES", None)
        if not ggml_sha and ggml_url and ggml_url == str(spec["url"] or ""):
            ggml_sha = str(spec["sha256"] or "")
        if ggml_size is None and ggml_url and ggml_url == str(spec["url"] or ""):
            ggml_size = spec["size_bytes"]

        hf_ep = _pick_str("hf_endpoint", "HF_ENDPOINT", "")
        gh_mirror = _pick_str("github_mirror", "OPENVTS_GITHUB_MIRROR", "")
        mirror_mode = normalize_mirror_mode(
            _pick_str("mirror_mode", "OPENVTS_MIRROR_MODE", "auto")
        )

        return cls(
            model_url=model_url,
            model_filename=_pick_str(
                "model_filename", f"{_ENV_PREFIX}MODEL_FILENAME", DEFAULT_MODEL_FILENAME
            ),
            model_size_bytes=model_size,
            model_sha256=model_sha.lower(),
            speech_tokenizer_url=tok_url,
            speech_tokenizer_filename=_pick_str(
                "speech_tokenizer_filename",
                f"{_ENV_PREFIX}SPEECH_TOKENIZER_FILENAME",
                DEFAULT_SPEECH_TOKENIZER_FILENAME,
            ),
            speech_tokenizer_size_bytes=tok_size,
            speech_tokenizer_sha256=tok_sha.lower(),
            campplus_url=cam_url,
            campplus_filename=_pick_str(
                "campplus_filename",
                f"{_ENV_PREFIX}CAMPPLUS_FILENAME",
                DEFAULT_CAMPPLUS_FILENAME,
            ),
            campplus_size_bytes=cam_size,
            campplus_sha256=cam_sha.lower(),
            runtime_url=rt_url,
            runtime_filename=_pick_str(
                "runtime_filename",
                f"{_ENV_PREFIX}RUNTIME_FILENAME",
                DEFAULT_RUNTIME_ZIP_FILENAME,
            ),
            runtime_size_bytes=rt_size,
            runtime_sha256=rt_sha.lower(),
            ggml_backend=backend,
            ggml_url=ggml_url,
            ggml_filename=_pick_str(
                "ggml_filename",
                f"{_ENV_PREFIX}GGML_FILENAME",
                str(spec["filename"] or f"ggml-{backend}.zip"),
            ),
            ggml_size_bytes=ggml_size,
            ggml_sha256=ggml_sha.lower(),
            offline_dir=_pick_str("offline_dir", f"{_ENV_PREFIX}OFFLINE_DIR", ""),
            mirror_mode=mirror_mode,
            hf_endpoint=hf_ep,
            github_mirror=gh_mirror,
            allow_insecure_http=_pick_bool(
                "allow_insecure_http", f"{_ENV_PREFIX}ALLOW_HTTP", False
            ),
            verify_hashes=_pick_bool("verify_hashes", f"{_ENV_PREFIX}VERIFY_HASHES", True),
        )


def cosyvoice3_root_dir(runtime_dir: str | Path) -> Path:
    return Path(runtime_dir).expanduser().resolve() / COSYVOICE3_SUBDIR_NAME


def cosyvoice3_ready_stamp_path(runtime_dir: str | Path) -> Path:
    return cosyvoice3_root_dir(runtime_dir) / COSYVOICE3_READY_STAMP_NAME


def cosyvoice3_runtime_bin_dir(runtime_dir: str | Path) -> Path:
    return cosyvoice3_root_dir(runtime_dir) / COSYVOICE3_RUNTIME_SUBDIR_NAME


def cosyvoice3_refs_dir(runtime_dir: str | Path) -> Path:
    return cosyvoice3_root_dir(runtime_dir) / COSYVOICE3_REFS_SUBDIR_NAME


def _validate_safe_filename(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not _SAFE_NAME_RE.fullmatch(cleaned) or cleaned in (".", ".."):
        raise CosyVoice3ValidationError(f"不安全的文件名：{name!r}")
    return cleaned


def _validate_download_url(url: str, *, allow_insecure_http: bool = False) -> str:
    raw = str(url or "").strip()
    if not raw:
        raise CosyVoice3SourceNotConfiguredError("未配置下载地址。")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw):
        raise CosyVoice3ValidationError("下载地址包含空白或控制字符。")
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise CosyVoice3ValidationError(
            f"不支持的下载协议（仅支持 https:// 或显式允许的 http://）：{redact_source_url(raw)}"
        )
    if scheme == "http" and not allow_insecure_http:
        raise CosyVoice3ValidationError(
            f"默认要求 https://；如需内网 HTTP 源请显式启用 allow_insecure_http："
            f"{redact_source_url(raw)}"
        )
    if not parts.netloc or parts.username is not None or parts.password is not None:
        raise CosyVoice3ValidationError(f"下载地址格式无效或包含凭据：{redact_source_url(raw)}")
    return raw


def _rewrite_source_urls(
    base_url: str,
    *,
    kind: Literal["hf", "github"],
    mirror_mode: str,
    hf_endpoint: str = "",
    github_mirror: str = "",
    allow_insecure_http: bool = False,
) -> list[str]:
    """Return ordered candidate URLs respecting custom mirror & mirror_mode."""
    validated_base = _validate_download_url(base_url, allow_insecure_http=allow_insecure_http)
    candidates: list[str] = []

    if kind == "hf":
        ep = hf_endpoint.strip().rstrip("/")
        if ep and "://huggingface.co/" in validated_base:
            rewritten = validated_base.replace("https://huggingface.co", ep, 1).replace(
                "http://huggingface.co", ep, 1
            )
            with contextlib.suppress(CosyVoice3AssetError):
                candidates.append(
                    _validate_download_url(rewritten, allow_insecure_http=allow_insecure_http)
                )
        if mirror_mode == "cn" and "huggingface.co/" in validated_base:
            mirror = validated_base.replace("https://huggingface.co", _HF_MIRROR_DEFAULT, 1)
            candidates.append(mirror)
            candidates.append(validated_base)
        elif mirror_mode == "auto" and "huggingface.co/" in validated_base:
            candidates.append(validated_base)
            candidates.append(
                validated_base.replace("https://huggingface.co", _HF_MIRROR_DEFAULT, 1)
            )
        else:
            candidates.append(validated_base)
    else:
        gh = github_mirror.strip()
        if gh:
            prefix = gh if gh.endswith("/") else gh + "/"
            with contextlib.suppress(CosyVoice3AssetError):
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
        cancel_error_cls=CosyVoice3CancelledError,
        cancel_message="已取消文件校验。",
    )


def _verify_size_and_sha256(
    path: Path,
    *,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool = True,
    cancel_event: threading.Event | None = None,
) -> tuple[int, str]:
    if not path.is_file():
        raise CosyVoice3ValidationError(f"文件不存在：{path.name}")
    actual_size = path.stat().st_size
    if actual_size <= 0:
        raise CosyVoice3ValidationError(f"文件为空：{path.name}")
    if expected_size is not None and expected_size > 0 and actual_size != int(expected_size):
        raise CosyVoice3ValidationError(
            f"文件大小不一致（{path.name}）：期望 {expected_size} B，实际 {actual_size} B。"
        )
    expected_clean = str(expected_sha256 or "").strip().lower()
    if expected_clean and not _HEX64_RE.fullmatch(expected_clean):
        raise CosyVoice3ValidationError(f"配置的 SHA-256 格式无效：{path.name}")
    if not verify_hashes and not expected_clean:
        return actual_size, ""
    actual_sha = _sha256_file(path, cancel_event=cancel_event)
    if expected_clean and actual_sha != expected_clean:
        raise CosyVoice3ValidationError(
            f"文件 SHA-256 校验失败（{path.name}）：期望 {expected_clean[:12]}…，"
            f"实际 {actual_sha[:12]}…。"
        )
    return actual_size, actual_sha


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 header & token audit (zero gguf-py / torch dependency)
# ---------------------------------------------------------------------------

def _read_u32(fh: Any) -> int:
    return _io_read_gguf_u32(fh, error_cls=CosyVoice3ValidationError)


def _read_u64(fh: Any) -> int:
    return _io_read_gguf_u64(fh, error_cls=CosyVoice3ValidationError)


def _read_gguf_string(
    fh: Any,
    *,
    max_len: int = 64 * 1024 * 1024,
    file_size: int | None = None,
) -> str:
    return _io_read_gguf_string(
        fh, max_len=max_len, file_size=file_size, error_cls=CosyVoice3ValidationError
    )


def _skip_gguf_value(
    fh: Any,
    vtype: int,
    *,
    collect_tokens: bool = False,
    file_size: int | None = None,
    _depth: int = 0,
) -> Any:
    return _io_skip_or_read_gguf_value(
        fh,
        vtype,
        capture_str=True,
        file_size=file_size,
        collect_targets=frozenset(REQUIRED_SPECIAL_TOKENS) if collect_tokens else None,
        error_cls=CosyVoice3ValidationError,
        _depth=_depth,
    )


def inspect_cosyvoice3_gguf(
    path: str | Path,
    *,
    require_arch: bool = True,
    require_special_tokens: bool = True,
) -> dict[str, Any]:
    """Read and validate a Fun-CosyVoice3-0.5B-2512 GGUF header without loading tensors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise CosyVoice3ValidationError(f"GGUF 模型文件不存在：{file_path.name}")
    file_size = file_path.stat().st_size
    if file_size < 32:
        raise CosyVoice3ValidationError(f"GGUF 模型文件过小或损坏：{file_path.name}")

    meta: dict[str, Any] = {}
    found_special: set[str] = set()
    vocab_len = 0
    with file_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise CosyVoice3ValidationError(f"不是有效的 GGUF 文件：{file_path.name}")
        version = _read_u32(fh)
        if version < 2 or version > 4:
            raise CosyVoice3ValidationError(f"不支持的 GGUF 版本（{version}）：{file_path.name}")
        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)
        if kv_count > 100_000 or tensor_count > 100_000:
            raise CosyVoice3ValidationError(f"GGUF 元数据计数异常：{file_path.name}")
        for _ in range(kv_count):
            key = _read_gguf_string(fh, max_len=_MAX_GGUF_KEY_BYTES, file_size=file_size)
            vtype = _read_u32(fh)
            if key == "tokenizer.vocab.tokens":
                val = _skip_gguf_value(fh, vtype, collect_tokens=True, file_size=file_size)
                if isinstance(val, dict):
                    vocab_len = int(val["count"])
                    found_special.update(val["found_special"])
            else:
                val = _skip_gguf_value(fh, vtype, file_size=file_size)
                if key in (
                    "general.architecture",
                    "general.quantized_by",
                    "sample_rate",
                    "cosyvoice.instruction_prefix",
                ):
                    meta[key] = val
        header_end = fh.tell()
        if header_end > file_size:
            raise CosyVoice3ValidationError(f"GGUF 头部越界：{file_path.name}")

    arch = str(meta.get("general.architecture") or "").strip()
    sample_rate = int(meta.get("sample_rate") or 0)
    if require_arch and arch != COSYVOICE3_EXPECTED_ARCH:
        raise CosyVoice3ValidationError(
            f"GGUF 架构不匹配：期望 {COSYVOICE3_EXPECTED_ARCH!r}，实际 {arch!r}。"
        )
    if require_arch and sample_rate != COSYVOICE3_EXPECTED_SAMPLE_RATE:
        raise CosyVoice3ValidationError(
            f"GGUF 采样率异常：期望 {COSYVOICE3_EXPECTED_SAMPLE_RATE}，实际 {sample_rate}。"
        )
    missing_tokens = [tok for tok in REQUIRED_SPECIAL_TOKENS if tok not in found_special]
    if require_special_tokens and missing_tokens:
        raise CosyVoice3ValidationError(
            f"GGUF 词表缺少必需控制标记：{', '.join(missing_tokens)}。"
        )

    return {
        "valid": True,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "architecture": arch,
        "sample_rate": sample_rate,
        "instruction_prefix": str(meta.get("cosyvoice.instruction_prefix") or ""),
        "vocab_len": vocab_len,
        "found_special_tokens": sorted(found_special),
        "size_bytes": file_size,
    }


validate_cosyvoice3_gguf = inspect_cosyvoice3_gguf


def validate_onnx_file(path: str | Path, *, min_bytes: int = 1024) -> dict[str, Any]:
    """Validate basic existence, size, and protobuf non-text header sanity for an ONNX file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise CosyVoice3ValidationError(f"ONNX 前端模型不存在：{file_path.name}")
    size = file_path.stat().st_size
    if size < min_bytes:
        raise CosyVoice3ValidationError(
            f"ONNX 前端模型过小或损坏（{file_path.name}：{size} B）。"
        )
    head = file_path.read_bytes()[:64]
    if head.lstrip().startswith((b"<!DOCTYPE", b"<html", b"{", b"version https://git-lfs")):
        raise CosyVoice3ValidationError(
            f"ONNX 文件疑似错误页面或 LFS 指针文本（{file_path.name}）。"
        )
    return {"valid": True, "size_bytes": size}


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
                raise CosyVoice3ValidationError(
                    f"压缩包条目数过多（{len(infos)} > {_MAX_ZIP_ENTRIES}）。"
                )
            for info in infos:
                if cancel_event is not None and cancel_event.is_set():
                    raise CosyVoice3CancelledError("已取消解压。")
                name = info.filename.replace("\\", "/")
                if info.is_dir():
                    continue
                if name.startswith("/") or ":" in name or ".." in name.split("/"):
                    raise CosyVoice3ValidationError(f"压缩包包含不安全路径：{info.filename!r}")
                total_uncompressed += max(0, int(info.file_size))
                if total_uncompressed > _MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise CosyVoice3ValidationError("压缩包解压体积超过安全上限。")
                # Flatten top-level bin/ or single wrapper folder to dest_dir by basename
                basename = Path(name).name
                if not basename or basename in (".", ".."):
                    continue
                out_path = (dest_resolved / basename).resolve()
                out_path.relative_to(dest_resolved)
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, _COPY_BUFFER_BYTES)
                extracted.append(basename)
    except zipfile.BadZipFile as exc:
        raise CosyVoice3ValidationError(f"压缩包损坏：{zip_path.name}") from exc
    return extracted


def validate_runtime_bin_dir(
    bin_dir: str | Path,
    *,
    backend: str = "vulkan",
    enforce_b12359_vulkan: bool = False,
) -> dict[str, Any]:
    """Verify ``cosyvoice-server.exe``, ONNX Runtime DLLs, and GGML backend DLLs.

    When ``enforce_b12359_vulkan=True`` (used for real-runtime checks), flags known
    incompatible ``b13800``-style small ``ggml-vulkan.dll`` binaries (<20 MiB runtime
    codegen) that cause full-band white noise with ``cosyvoice.cpp v0.2.1``.
    """
    root = Path(bin_dir)
    if not root.is_dir():
        return {"valid": False, "missing": list(REQUIRED_RUNTIME_FILES), "backend": backend}
    missing: list[str] = []
    incompatible: list[str] = []
    for fname in REQUIRED_RUNTIME_FILES:
        cand = root / fname
        if not (cand.is_file() and cand.stat().st_size > 0):
            missing.append(fname)
    spec = GGML_PACKAGE_SPECS.get(backend.lower(), GGML_PACKAGE_SPECS["vulkan"])
    for dll in spec["required_dlls"]:
        cand = root / dll
        if not (cand.is_file() and cand.stat().st_size > 0):
            missing.append(dll)
    for pattern in spec["required_dll_globs"]:
        if not any(p.is_file() and p.stat().st_size > 0 for p in root.glob(pattern)):
            missing.append(pattern)
    vk_dll = root / "ggml-vulkan.dll"
    vk_size = vk_dll.stat().st_size if vk_dll.is_file() else 0
    if (
        enforce_b12359_vulkan
        and backend.lower() == "vulkan"
        and vk_dll.is_file()
        and vk_size < GGML_VULKAN_MIN_PRECOMPILED_BYTES
    ):
        incompatible.append(
            f"ggml-vulkan.dll 体积异常（{vk_size} B < {GGML_VULKAN_MIN_PRECOMPILED_BYTES} B），"
            "疑似不兼容的 b13800 运行时 codegen 构建（会输出全频白噪），请升级/切换为 b12359。"
        )
    return {
        "valid": len(missing) == 0 and len(incompatible) == 0,
        "missing": missing,
        "incompatible": incompatible,
        "ggml_vulkan_size_bytes": vk_size,
        "backend": backend.lower(),
        "has_cli": (root / "cosyvoice-cli.exe").is_file(),
        "has_vulkan_dll": vk_dll.is_file(),
        "has_cuda_dll": (root / "ggml-cuda.dll").is_file(),
    }


def select_discrete_backend_from_list(
    backends: Sequence[Mapping[str, Any] | str],
    preference: str = "gpu",
) -> tuple[str, str]:
    """Choose the best GGML backend name from ``GET /backends`` or ``--list-backends``.

    Never hardcodes ``Vulkan1`` — dynamically inspects device names and descriptions
    to prefer discrete Vulkan GPUs over integrated/virtual adapters, while honoring
    explicit targets such as ``"cpu"``, ``"vulkan:0"``, ``"cuda:0"``, or ``"Vulkan1"``.

    Returns ``(backend_name, reason_zh)``.
    """
    entries: list[tuple[str, str]] = []
    for item in backends:
        if isinstance(item, Mapping):
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()
        else:
            name = str(item or "").strip()
            desc = ""
        if not name or name.lower() == "auto":
            continue
        entries.append((name, desc))

    if not entries:
        return "cpu", "未列出可用 GGML 后端，回退 CPU"

    pref = str(preference or "gpu").strip().lower()
    if pref == "cpu":
        for name, _desc in entries:
            if name.lower() == "cpu":
                return name, "已显式选择 CPU"
        return "cpu", "已显式选择 CPU"

    # Exact device override e.g. "vulkan1", "vulkan:1", "cuda0", "cuda:0"
    m_exact = re.fullmatch(r"(vulkan|cuda|hip|rocm):?(\d+)", pref)
    if m_exact:
        kind, idx = m_exact.group(1), m_exact.group(2)
        target = f"{kind}{idx}"
        for name, desc in entries:
            if name.lower() == target:
                return name, f"已匹配指定设备 {name}（{desc or '无描述'}）"
        return "cpu", f"未找到指定设备 {pref}，回退 CPU"

    def _classify(name: str, desc: str) -> tuple[int, str]:
        nl = name.lower()
        dl = desc.lower()
        if any(tok in dl for tok in _VIRTUAL_GPU_TOKENS):
            return 0, "虚拟/软件设备"
        if nl.startswith("cuda") and pref in ("cuda", "gpu", "auto"):
            return 3 if any(tok in dl for tok in _DISCRETE_GPU_TOKENS) else 2, "CUDA 设备"
        if nl.startswith("vulkan"):
            if any(tok in dl for tok in _DISCRETE_GPU_TOKENS):
                return 5 if pref in ("gpu", "vulkan", "auto") else 2, "Vulkan 独显"
            if any(tok in dl for tok in _INTEGRATED_GPU_TOKENS):
                return 1, "Vulkan 核显"
            return 4 if pref in ("gpu", "vulkan", "auto") else 2, "Vulkan GPU"
        if nl == "cpu":
            return 1, "CPU"
        return 0, "其他"

    ranked: list[tuple[int, str, str, str]] = []
    for name, desc in entries:
        score, label = _classify(name, desc)
        if pref == "cuda" and not name.lower().startswith("cuda") and name.lower() != "cpu":
            score = min(score, 1)
        if pref == "vulkan" and not name.lower().startswith("vulkan") and name.lower() != "cpu":
            score = min(score, 1)
        ranked.append((score, name, desc, label))

    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best_score, best_name, best_desc, best_label = ranked[0]
    if best_score <= 1 and best_name.lower() != "cpu":
        for name, _desc in entries:
            if name.lower() == "cpu":
                return name, f"未检测到可用独显（仅 {best_desc or best_name}），回退 CPU"
    reason = f"已自动选择 {best_label}：{best_name}" + (f"（{best_desc}）" if best_desc else "")
    return best_name, reason


# ---------------------------------------------------------------------------
# Ready-stamp & status helpers (portable relative paths only)
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _io_atomic_write_json(path, payload)


def read_cosyvoice3_ready_stamp(runtime_dir: str | Path | None) -> dict[str, Any] | None:
    if not runtime_dir:
        return None
    stamp_path = cosyvoice3_ready_stamp_path(runtime_dir)
    if not stamp_path.is_file():
        return None
    try:
        parsed = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_cosyvoice3_asset_paths(runtime_dir: str | Path | None) -> dict[str, Path | None]:
    """Resolve installed CosyVoice3 artifact paths from ready stamp or standard layout."""
    if not runtime_dir:
        return {
            "root": None,
            "model_path": None,
            "speech_tokenizer_path": None,
            "campplus_path": None,
            "bin_dir": None,
            "server_exe": None,
            "cli_exe": None,
        }
    root = cosyvoice3_root_dir(runtime_dir)
    stamp = read_cosyvoice3_ready_stamp(runtime_dir) or {}

    def _from_rel(key: str, default_rel: str) -> Path:
        return _resolve_relative_under_root(root, stamp.get(key), default_rel)

    model_path = _from_rel("model_rel_path", DEFAULT_MODEL_FILENAME)
    tok_path = _from_rel("speech_tokenizer_rel_path", DEFAULT_SPEECH_TOKENIZER_FILENAME)
    cam_path = _from_rel("campplus_rel_path", DEFAULT_CAMPPLUS_FILENAME)
    bin_dir = _from_rel("runtime_rel_dir", COSYVOICE3_RUNTIME_SUBDIR_NAME)
    server_exe = bin_dir / "cosyvoice-server.exe"
    cli_exe = bin_dir / "cosyvoice-cli.exe"
    return {
        "root": root,
        "model_path": model_path,
        "speech_tokenizer_path": tok_path,
        "campplus_path": cam_path,
        "bin_dir": bin_dir,
        "server_exe": server_exe,
        "cli_exe": cli_exe,
    }


def _evaluate_cosyvoice3_hardware_compat(
    backend: str,
    *,
    hardware_report: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Verify whether the current machine's GPU hardware can host ``backend``."""
    be = str(backend or "vulkan").strip().lower()
    if be == "cpu":
        return True, ""
    try:
        from openvts_live.storage.hardware import probe_hardware

        hw = dict(hardware_report) if isinstance(hardware_report, Mapping) else probe_hardware()
    except Exception:
        return True, ""

    best_gpu = hw.get("best_gpu")
    adapters = [
        a
        for a in (hw.get("adapters") or [])
        if isinstance(a, Mapping) and not a.get("is_virtual_filtered")
    ]
    vendors: set[str] = set()
    has_discrete = False
    for a in adapters:
        if a.get("is_discrete"):
            has_discrete = True
            v = str(a.get("vendor") or "").strip().upper()
            if v:
                vendors.add(v)
    if isinstance(best_gpu, Mapping) and not best_gpu.get("is_virtual_filtered"):
        v = str(best_gpu.get("vendor") or "").strip().upper()
        if v and (best_gpu.get("is_discrete") or hw.get("gpu_supported")):
            vendors.add(v)
        if best_gpu.get("is_discrete") or hw.get("gpu_supported"):
            has_discrete = True
    gpu_supported = bool(hw.get("gpu_supported", False))

    if be == "cuda":
        if "NVIDIA" in vendors:
            return True, ""
        return (
            False,
            "已安装的 CosyVoice3 CUDA 运行时需要 NVIDIA 显卡，当前机器未检测到可用 NVIDIA GPU（不可按 CUDA 就绪报告）",
        )
    if be == "vulkan":
        if has_discrete or gpu_supported:
            return True, ""
        return (
            False,
            "已安装的 CosyVoice3 Vulkan GPU 运行时需要独立显卡，当前机器为纯 CPU 环境（不可按 Vulkan GPU 就绪报告）",
        )
    return True, ""


def cosyvoice3_runtime_status(
    runtime_dir: str | Path | None,
    *,
    hardware_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return structured readiness status for quantized CosyVoice3 (`high` tier)."""
    if not runtime_dir:
        return {
            "ready": False,
            "files_ready": False,
            "gpu_backend_compatible": False,
            "gpu_backend_ready": False,
            "gpu_incompat_reason": "",
            "active_backend": "none",
            "engine_family": COSYVOICE3_ENGINE_FAMILY,
            "model_ready": False,
            "frontend_ready": False,
            "runtime_ready": False,
            "ggml_backend": "",
            "missing": ["runtime_dir"],
            "summary_zh": "高档语音引擎（CosyVoice3 量化版）尚未配置目录",
        }
    stamp = read_cosyvoice3_ready_stamp(runtime_dir)
    paths = resolve_cosyvoice3_asset_paths(runtime_dir)
    model_path = paths["model_path"]
    tok_path = paths["speech_tokenizer_path"]
    cam_path = paths["campplus_path"]
    bin_dir = paths["bin_dir"]

    missing: list[str] = []
    model_ok = False
    if model_path is not None and model_path.is_file() and model_path.stat().st_size > 0:
        model_ok = True
    else:
        missing.append(DEFAULT_MODEL_FILENAME)

    tok_ok = tok_path is not None and tok_path.is_file() and tok_path.stat().st_size > 0
    cam_ok = cam_path is not None and cam_path.is_file() and cam_path.stat().st_size > 0
    if not tok_ok:
        missing.append(DEFAULT_SPEECH_TOKENIZER_FILENAME)
    if not cam_ok:
        missing.append(DEFAULT_CAMPPLUS_FILENAME)
    frontend_ok = tok_ok and cam_ok

    declared_backend = str((stamp or {}).get("ggml_backend") or "vulkan").strip().lower()
    if declared_backend not in GGML_PACKAGE_SPECS:
        declared_backend = "vulkan"
    declared_ggml_tag = str((stamp or {}).get("ggml_tag") or "").strip().lower()
    if declared_backend == "vulkan" and declared_ggml_tag == "b13800":
        stamp_ok = False
        incompatible_notes = [
            "检测到旧缓存 GGML b13800 Vulkan 包（实测白噪），需切换至兼容的 b12359。"
        ]
    else:
        incompatible_notes = []
        stamp_ok = True if stamp is None else bool(stamp.get("ready", False))
    rt_check = validate_runtime_bin_dir(bin_dir, backend=declared_backend) if bin_dir else {
        "valid": False,
        "missing": list(REQUIRED_RUNTIME_FILES),
    }
    runtime_ok = bool(rt_check.get("valid"))
    if not runtime_ok:
        missing.extend(str(m) for m in rt_check.get("missing", ()))
    incompatible_notes.extend(str(x) for x in rt_check.get("incompatible", ()))

    files_ready = bool(
        model_ok and frontend_ok and runtime_ok and stamp_ok and not incompatible_notes
    )
    hw_ok, hw_reason = _evaluate_cosyvoice3_hardware_compat(
        declared_backend, hardware_report=hardware_report
    )
    ready = bool(files_ready and hw_ok)
    if ready:
        summary_zh = f"高档语音引擎（CosyVoice3 量化版 · {declared_backend.upper()}）已就绪"
    elif incompatible_notes:
        summary_zh = incompatible_notes[0]
    elif files_ready and not hw_ok:
        summary_zh = hw_reason
    else:
        summary_zh = "高档语音引擎（CosyVoice3 量化版）尚未安装"

    return {
        "ready": ready,
        "files_ready": files_ready,
        "gpu_backend_compatible": hw_ok,
        "gpu_backend_ready": bool(ready and declared_backend != "cpu"),
        "gpu_incompat_reason": hw_reason,
        "active_backend": declared_backend if ready else ("cpu" if files_ready else "none"),
        "engine_family": COSYVOICE3_ENGINE_FAMILY,
        "runtime_dir": str(Path(runtime_dir).expanduser()),
        "cosyvoice3_dir": str(paths["root"]),
        "model_ready": model_ok,
        "frontend_ready": frontend_ok,
        "runtime_ready": runtime_ok,
        "stamp_present": stamp is not None,
        "stamp_ready": bool(stamp.get("ready", False)) if stamp else False,
        "ggml_backend": declared_backend,
        "has_vulkan_dll": bool(rt_check.get("has_vulkan_dll", False)),
        "has_cuda_dll": bool(rt_check.get("has_cuda_dll", False)),
        "model_path": str(model_path) if model_path and model_ok else "",
        "speech_tokenizer_path": str(tok_path) if tok_path and tok_ok else "",
        "campplus_path": str(cam_path) if cam_path and cam_ok else "",
        "bin_dir": str(bin_dir) if bin_dir else "",
        "server_exe": str(paths["server_exe"]) if paths["server_exe"] else "",
        "missing": missing,
        "cpp_tag": str((stamp or {}).get("cpp_tag") or COSYVOICE3_CPP_TAG),
        "hf_revision": str((stamp or {}).get("hf_revision") or COSYVOICE3_HF_REVISION),
        "summary_zh": summary_zh,
    }


def is_cosyvoice3_ready(runtime_dir: str | Path | None) -> bool:
    return bool(cosyvoice3_runtime_status(runtime_dir).get("ready"))


# ---------------------------------------------------------------------------
# Atomic staging, download, offline import & rollback
# ---------------------------------------------------------------------------


def cosyvoice3_resumable_cache_info(runtime_dir: str | Path | None) -> dict[str, Any]:
    """Return summary of partial/completed downloadable files kept for resume."""
    if not runtime_dir:
        return {"partial_bytes": 0, "partial_files": [], "completed_files": []}
    from openvts_live.storage.resumable_download import inspect_resumable_cache

    dl_dir = Path(runtime_dir).expanduser().resolve() / ".cosyvoice3_downloads"
    return inspect_resumable_cache(dl_dir)


def _download_with_progress(
    urls: Sequence[str],
    dest_path: Path,
    *,
    label: str,
    expected_size: int | None,
    expected_sha256: str,
    verify_hashes: bool,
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
            require_sha256=False,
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
        raise CosyVoice3CancelledError(str(exc), user_message=str(exc)) from exc
    except ResumableDownloadSpaceError as exc:
        raise CosyVoice3AssetError(
            str(exc),
            code="cosyvoice3_insufficient_space",
            user_message=str(exc),
        ) from exc
    except ResumableDownloadCorruptError as exc:
        raise CosyVoice3ValidationError(str(exc), user_message=str(exc)) from exc
    except Exception as exc:
        raise CosyVoice3AssetError(
            f"下载 {label} 失败：{exc}",
            code="cosyvoice3_download_failed",
            user_message=f"下载 {label} 失败（已保留续传进度与原有安装）：{exc}",
        ) from exc


def _copy_ggml_dlls_from_dir(src_dir: Path, dest_dir: Path, backend: str) -> list[str]:
    spec = GGML_PACKAGE_SPECS.get(backend.lower(), GGML_PACKAGE_SPECS["vulkan"])
    copied: list[str] = []
    seen: set[str] = set()
    for pattern in spec["copy_globs"]:
        for fp in sorted(src_dir.glob(pattern)):
            if fp.is_file() and fp.name.lower() not in seen:
                shutil.copy2(fp, dest_dir / fp.name)
                copied.append(fp.name)
                seen.add(fp.name.lower())
    return copied


def _stage_and_commit_cosyvoice3(
    runtime_dir: Path,
    *,
    stage_dir: Path,
    stamp_payload: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Atomically swap staged CosyVoice3 files into place with backup/rollback."""
    if cancel_event is not None and cancel_event.is_set():
        raise CosyVoice3CancelledError("安装已取消。")

    target_root = cosyvoice3_root_dir(runtime_dir)
    target_root.parent.mkdir(parents=True, exist_ok=True)
    backup_root = target_root.with_name(f".{target_root.name}.bak.{uuid.uuid4().hex[:8]}")

    # Preserve existing cosyvoice3_refs cache across updates.
    existing_refs = target_root / COSYVOICE3_REFS_SUBDIR_NAME
    staged_refs = stage_dir / COSYVOICE3_REFS_SUBDIR_NAME
    if existing_refs.is_dir() and not staged_refs.exists():
        shutil.copytree(existing_refs, staged_refs)

    _atomic_write_json(stage_dir / COSYVOICE3_READY_STAMP_NAME, stamp_payload)

    had_existing = target_root.exists()
    try:
        if had_existing:
            os.replace(target_root, backup_root)
        os.replace(stage_dir, target_root)
    except Exception:
        if had_existing and backup_root.exists() and not target_root.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_root, target_root)
        raise
    else:
        if backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)
    return cosyvoice3_runtime_status(runtime_dir)


def import_cosyvoice3_from_local(
    runtime_dir: str | Path,
    *,
    model_path: str | Path | None = None,
    speech_tokenizer_path: str | Path | None = None,
    campplus_path: str | Path | None = None,
    runtime_zip_or_dir: str | Path | None = None,
    ggml_zip_or_dir: str | Path | None = None,
    source_config: CosyVoice3SourceConfig | None = None,
    offline_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Offline import & full integrity check; preserves previous installation on any error."""
    cfg = source_config or CosyVoice3SourceConfig.from_env_and_mapping()
    root_out = Path(runtime_dir).expanduser().resolve()
    root_out.mkdir(parents=True, exist_ok=True)
    raw_offline = offline_dir or cfg.offline_dir
    scan_dir = Path(raw_offline).expanduser() if raw_offline else None

    def _find_in_offline(filename: str) -> Path | None:
        if scan_dir is None or not scan_dir.is_dir():
            return None
        cand = scan_dir / filename
        return cand if cand.is_file() else None

    src_model = Path(model_path) if model_path else _find_in_offline(cfg.model_filename)
    src_tok = (
        Path(speech_tokenizer_path)
        if speech_tokenizer_path
        else _find_in_offline(cfg.speech_tokenizer_filename)
    )
    src_cam = Path(campplus_path) if campplus_path else _find_in_offline(cfg.campplus_filename)
    src_rt = (
        Path(runtime_zip_or_dir)
        if runtime_zip_or_dir
        else _find_in_offline(cfg.runtime_filename)
    )
    src_ggml = (
        Path(ggml_zip_or_dir)
        if ggml_zip_or_dir
        else (_find_in_offline(cfg.ggml_filename) if cfg.ggml_filename else None)
    )

    missing_inputs: list[str] = []
    if src_model is None or not src_model.is_file():
        missing_inputs.append(cfg.model_filename)
    if src_tok is None or not src_tok.is_file():
        missing_inputs.append(cfg.speech_tokenizer_filename)
    if src_cam is None or not src_cam.is_file():
        missing_inputs.append(cfg.campplus_filename)
    if src_rt is None or not src_rt.exists():
        missing_inputs.append(cfg.runtime_filename)
    if missing_inputs:
        raise CosyVoice3ValidationError(f"离线导入缺少必需文件：{', '.join(missing_inputs)}")

    assert src_model and src_tok and src_cam and src_rt

    stage_dir = Path(tempfile.mkdtemp(prefix=".cosy3_stage_", dir=str(root_out)))
    try:
        model_name = _validate_safe_filename(cfg.model_filename)
        tok_name = _validate_safe_filename(cfg.speech_tokenizer_filename)
        cam_name = _validate_safe_filename(cfg.campplus_filename)

        if progress_callback:
            progress_callback("校验并复制模型文件", 0, 1, model_name)
        model_size, model_sha = _verify_size_and_sha256(
            src_model,
            expected_size=cfg.model_size_bytes,
            expected_sha256=cfg.model_sha256,
            verify_hashes=cfg.verify_hashes,
            cancel_event=cancel_event,
        )
        gguf_audit = inspect_cosyvoice3_gguf(src_model)
        shutil.copy2(src_model, stage_dir / model_name)

        if progress_callback:
            progress_callback("校验并复制 ONNX 前端", 0, 2, tok_name)
        tok_size, tok_sha = _verify_size_and_sha256(
            src_tok,
            expected_size=cfg.speech_tokenizer_size_bytes,
            expected_sha256=cfg.speech_tokenizer_sha256,
            verify_hashes=cfg.verify_hashes,
            cancel_event=cancel_event,
        )
        validate_onnx_file(src_tok)
        shutil.copy2(src_tok, stage_dir / tok_name)

        cam_size, cam_sha = _verify_size_and_sha256(
            src_cam,
            expected_size=cfg.campplus_size_bytes,
            expected_sha256=cfg.campplus_sha256,
            verify_hashes=cfg.verify_hashes,
            cancel_event=cancel_event,
        )
        validate_onnx_file(src_cam)
        shutil.copy2(src_cam, stage_dir / cam_name)

        bin_stage = stage_dir / COSYVOICE3_RUNTIME_SUBDIR_NAME
        bin_stage.mkdir(parents=True, exist_ok=True)
        if src_rt.is_file() and src_rt.suffix.lower() == ".zip":
            _verify_size_and_sha256(
                src_rt,
                expected_size=cfg.runtime_size_bytes,
                expected_sha256=cfg.runtime_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
            )
            _safe_extract_zip(src_rt, bin_stage, cancel_event=cancel_event)
        elif src_rt.is_dir():
            for fp in src_rt.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, bin_stage / fp.name)
        else:
            raise CosyVoice3ValidationError(f"不支持的运行时输入：{src_rt.name}")

        if src_ggml is not None:
            if src_ggml.is_file() and src_ggml.suffix.lower() == ".zip":
                _verify_size_and_sha256(
                    src_ggml,
                    expected_size=cfg.ggml_size_bytes,
                    expected_sha256=cfg.ggml_sha256,
                    verify_hashes=cfg.verify_hashes,
                    cancel_event=cancel_event,
                )
                tmp_ggml = stage_dir / "_ggml_tmp"
                _safe_extract_zip(src_ggml, tmp_ggml, cancel_event=cancel_event)
                _copy_ggml_dlls_from_dir(tmp_ggml, bin_stage, cfg.ggml_backend)
                shutil.rmtree(tmp_ggml, ignore_errors=True)
            elif src_ggml.is_dir():
                _copy_ggml_dlls_from_dir(src_ggml, bin_stage, cfg.ggml_backend)

        rt_check = validate_runtime_bin_dir(bin_stage, backend=cfg.ggml_backend)
        if not rt_check["valid"]:
            raise CosyVoice3ValidationError(
                f"运行组件不完整，缺少：{', '.join(rt_check['missing'])}"
            )

        stamp = {
            "schema_version": COSYVOICE3_READY_SCHEMA_VERSION,
            "ready": True,
            "engine_family": COSYVOICE3_ENGINE_FAMILY,
            "architecture": gguf_audit["architecture"],
            "sample_rate": gguf_audit["sample_rate"],
            "cpp_tag": COSYVOICE3_CPP_TAG,
            "cpp_commit": COSYVOICE3_CPP_COMMIT,
            "hf_revision": COSYVOICE3_HF_REVISION,
            "ggml_tag": GGML_RUNTIME_TAG,
            "ggml_backend": cfg.ggml_backend,
            "model_rel_path": model_name,
            "model_size_bytes": model_size,
            "model_sha256": model_sha,
            "speech_tokenizer_rel_path": tok_name,
            "speech_tokenizer_size_bytes": tok_size,
            "speech_tokenizer_sha256": tok_sha,
            "campplus_rel_path": cam_name,
            "campplus_size_bytes": cam_size,
            "campplus_sha256": cam_sha,
            "runtime_rel_dir": COSYVOICE3_RUNTIME_SUBDIR_NAME,
            "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_kind": "offline_import",
        }
        return _stage_and_commit_cosyvoice3(
            root_out,
            stage_dir=stage_dir,
            stamp_payload=stamp,
            cancel_event=cancel_event,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def install_cosyvoice3_assets(
    runtime_dir: str | Path,
    *,
    source_config: CosyVoice3SourceConfig | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
) -> dict[str, Any]:
    """Download, verify, stage, and atomically activate quantized CosyVoice3 assets.

    Supports offline directory shortcut (``source_config.offline_dir``), mirror/custom
    URL overrides, cancellation, and full rollback so an existing working runtime is
    never damaged on failure or cancellation.
    """
    cfg = source_config or CosyVoice3SourceConfig.from_env_and_mapping()
    speedtest_cache: dict[str, Any] = {}
    if cancel_event is not None and cancel_event.is_set():
        raise CosyVoice3CancelledError("安装已取消。")
    if cfg.offline_dir and Path(cfg.offline_dir).is_dir():
        return import_cosyvoice3_from_local(
            runtime_dir,
            source_config=cfg,
            offline_dir=cfg.offline_dir,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

    if not cfg.ggml_url:
        raise CosyVoice3SourceNotConfiguredError(
            f"后端 {cfg.ggml_backend!r} 未配置独立的 GGML 运行包地址；"
            "请使用 Vulkan / CPU，或通过 OPENVTS_COSYVOICE3_GGML_URL 提供已验证的配套包。"
        )

    root_out = Path(runtime_dir).expanduser().resolve()
    root_out.mkdir(parents=True, exist_ok=True)
    # Persistent download cache sits outside cosyvoice3_gguf/ so cancel/restart
    # preserves Range .part progress and completed verified files across retries.
    dl_dir = root_out / ".cosyvoice3_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".cosy3_dl_", dir=str(root_out)))
    install_committed = False
    try:
        model_name = _validate_safe_filename(cfg.model_filename)
        tok_name = _validate_safe_filename(cfg.speech_tokenizer_filename)
        cam_name = _validate_safe_filename(cfg.campplus_filename)
        rt_zip_name = _validate_safe_filename(cfg.runtime_filename)
        ggml_zip_name = _validate_safe_filename(cfg.ggml_filename or f"ggml-{cfg.ggml_backend}.zip")

        model_urls = _rewrite_source_urls(
            cfg.model_url,
            kind="hf",
            mirror_mode=cfg.mirror_mode,
            hf_endpoint=cfg.hf_endpoint,
            allow_insecure_http=cfg.allow_insecure_http,
        )
        tok_urls = _rewrite_source_urls(
            cfg.speech_tokenizer_url,
            kind="hf",
            mirror_mode=cfg.mirror_mode,
            hf_endpoint=cfg.hf_endpoint,
            allow_insecure_http=cfg.allow_insecure_http,
        )
        cam_urls = _rewrite_source_urls(
            cfg.campplus_url,
            kind="hf",
            mirror_mode=cfg.mirror_mode,
            hf_endpoint=cfg.hf_endpoint,
            allow_insecure_http=cfg.allow_insecure_http,
        )
        rt_urls = _rewrite_source_urls(
            cfg.runtime_url,
            kind="github",
            mirror_mode=cfg.mirror_mode,
            github_mirror=cfg.github_mirror,
            allow_insecure_http=cfg.allow_insecure_http,
        )
        ggml_urls = _rewrite_source_urls(
            cfg.ggml_url,
            kind="github",
            mirror_mode=cfg.mirror_mode,
            github_mirror=cfg.github_mirror,
            allow_insecure_http=cfg.allow_insecure_http,
        )

        target_root = cosyvoice3_root_dir(root_out)

        def _try_reuse_installed(
            filename: str,
            *,
            expected_size: int | None,
            expected_sha256: str,
            validate_file: Callable[[Path], Any],
        ) -> tuple[str, int, str] | None:
            cand = target_root / filename
            if not cand.is_file() or cand.is_symlink():
                return None
            # Only reuse when pinned integrity metadata is present and matches strictly.
            sha_pin = str(expected_sha256 or "").strip().lower()
            if not sha_pin or not expected_size or int(expected_size) <= 0:
                return None
            try:
                sz = cand.stat().st_size
                if sz != int(expected_size):
                    return None
                actual_sha = _sha256_file(cand, cancel_event=cancel_event)
                if actual_sha.lower() != sha_pin:
                    return None
                validate_file(cand)
                return f"reused:{filename}", sz, actual_sha
            except CosyVoice3CancelledError:
                raise
            except PermissionError as exc:
                raise CosyVoice3AssetError(
                    f"文件 {filename} 当前被占用或无访问权限，已保留原有安装：{exc}"
                ) from exc
            except Exception:
                return None

        prev_stamp = read_cosyvoice3_ready_stamp(root_out)
        prev_backend = str((prev_stamp or {}).get("ggml_backend") or "").strip().lower()
        prev_ggml_tag = str((prev_stamp or {}).get("ggml_tag") or "").strip().lower()
        prev_cpp_tag = str((prev_stamp or {}).get("cpp_tag") or "").strip()
        existing_bin = target_root / COSYVOICE3_RUNTIME_SUBDIR_NAME
        spec = GGML_PACKAGE_SPECS.get(cfg.ggml_backend.lower(), {})
        default_ggml_url = str(spec.get("url") or "")
        custom_rt_or_ggml = (cfg.runtime_url != DEFAULT_RUNTIME_ZIP_URL) or (
            bool(default_ggml_url) and cfg.ggml_url != default_ggml_url
        )

        def _can_reuse_runtime_dir() -> bool:
            if custom_rt_or_ggml:
                return False
            if not existing_bin.is_dir() or existing_bin.is_symlink():
                return False
            if cfg.ggml_backend.lower() == "vulkan" and prev_ggml_tag == "b13800":
                return False
            if prev_backend and prev_backend != cfg.ggml_backend.lower():
                return False
            if prev_cpp_tag and prev_cpp_tag != COSYVOICE3_CPP_TAG:
                return False
            rt_prev = validate_runtime_bin_dir(existing_bin, backend=cfg.ggml_backend)
            return bool(rt_prev.get("valid"))

        used_sources: dict[str, str] = {}
        reused_model = _try_reuse_installed(
            model_name,
            expected_size=cfg.model_size_bytes,
            expected_sha256=cfg.model_sha256,
            validate_file=inspect_cosyvoice3_gguf,
        )
        reused_tok = _try_reuse_installed(
            tok_name,
            expected_size=cfg.speech_tokenizer_size_bytes,
            expected_sha256=cfg.speech_tokenizer_sha256,
            validate_file=validate_onnx_file,
        )
        reused_cam = _try_reuse_installed(
            cam_name,
            expected_size=cfg.campplus_size_bytes,
            expected_sha256=cfg.campplus_sha256,
            validate_file=validate_onnx_file,
        )
        reused_rt = _can_reuse_runtime_dir()
        stamp_matches = (
            isinstance(prev_stamp, Mapping)
            and bool(prev_stamp.get("ready", False))
            and prev_backend == cfg.ggml_backend.lower()
            and not (cfg.ggml_backend.lower() == "vulkan" and prev_ggml_tag == "b13800")
            and str(prev_stamp.get("model_rel_path") or "") == model_name
            and str(prev_stamp.get("speech_tokenizer_rel_path") or "") == tok_name
            and str(prev_stamp.get("campplus_rel_path") or "") == cam_name
            and str(prev_stamp.get("cpp_tag") or "") == COSYVOICE3_CPP_TAG
        )
        if (
            reused_model is not None
            and reused_tok is not None
            and reused_cam is not None
            and reused_rt
            and stamp_matches
        ):
            install_committed = True
            return cosyvoice3_runtime_status(root_out)

        model_dst = stage_dir / model_name
        if reused_model is not None:
            src_used, model_size, model_sha = reused_model
            try:
                shutil.copy2(target_root / model_name, model_dst)
            except PermissionError as exc:
                raise CosyVoice3AssetError(
                    f"模型文件 {model_name} 当前被占用或无访问权限，已保留原有安装：{exc}"
                ) from exc
            gguf_audit = inspect_cosyvoice3_gguf(model_dst)
        else:
            model_cache = dl_dir / model_name
            src_used, model_size, model_sha = _download_with_progress(
                model_urls,
                model_cache,
                label=model_name,
                expected_size=cfg.model_size_bytes,
                expected_sha256=cfg.model_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                validate_file=inspect_cosyvoice3_gguf,
                session_cache=speedtest_cache,
                speedtest_cache_key="cosyvoice3_hf",
                preferred_urls=(model_urls[0],) if cfg.hf_endpoint and model_urls else None,
            )
            gguf_audit = inspect_cosyvoice3_gguf(model_cache)
            shutil.copy2(model_cache, model_dst)
        used_sources["model"] = src_used

        tok_dst = stage_dir / tok_name
        if reused_tok is not None:
            src_used, tok_size, tok_sha = reused_tok
            try:
                shutil.copy2(target_root / tok_name, tok_dst)
            except PermissionError as exc:
                raise CosyVoice3AssetError(
                    f"前端文件 {tok_name} 当前被占用或无访问权限，已保留原有安装：{exc}"
                ) from exc
        else:
            tok_cache = dl_dir / tok_name
            src_used, tok_size, tok_sha = _download_with_progress(
                tok_urls,
                tok_cache,
                label=tok_name,
                expected_size=cfg.speech_tokenizer_size_bytes,
                expected_sha256=cfg.speech_tokenizer_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                validate_file=validate_onnx_file,
                session_cache=speedtest_cache,
                speedtest_cache_key="cosyvoice3_hf",
                preferred_urls=(tok_urls[0],) if cfg.hf_endpoint and tok_urls else None,
            )
            shutil.copy2(tok_cache, tok_dst)
        used_sources["speech_tokenizer"] = src_used

        cam_dst = stage_dir / cam_name
        if reused_cam is not None:
            src_used, cam_size, cam_sha = reused_cam
            try:
                shutil.copy2(target_root / cam_name, cam_dst)
            except PermissionError as exc:
                raise CosyVoice3AssetError(
                    f"前端文件 {cam_name} 当前被占用或无访问权限，已保留原有安装：{exc}"
                ) from exc
        else:
            cam_cache = dl_dir / cam_name
            src_used, cam_size, cam_sha = _download_with_progress(
                cam_urls,
                cam_cache,
                label=cam_name,
                expected_size=cfg.campplus_size_bytes,
                expected_sha256=cfg.campplus_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                validate_file=validate_onnx_file,
                session_cache=speedtest_cache,
                speedtest_cache_key="cosyvoice3_hf",
                preferred_urls=(cam_urls[0],) if cfg.hf_endpoint and cam_urls else None,
            )
            shutil.copy2(cam_cache, cam_dst)
        used_sources["campplus"] = src_used

        bin_stage = stage_dir / COSYVOICE3_RUNTIME_SUBDIR_NAME
        if reused_rt:
            try:
                shutil.copytree(existing_bin, bin_stage)
            except PermissionError as exc:
                raise CosyVoice3AssetError(
                    f"运行组件目录当前被占用或无访问权限，已保留原有安装：{exc}"
                ) from exc
            used_sources["runtime"] = "reused:runtime"
            used_sources["ggml"] = f"reused:ggml-{cfg.ggml_backend}"
        else:
            rt_zip = dl_dir / rt_zip_name
            src_used, _rt_sz, _rt_sha = _download_with_progress(
                rt_urls,
                rt_zip,
                label=rt_zip_name,
                expected_size=cfg.runtime_size_bytes,
                expected_sha256=cfg.runtime_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                extra_space_bytes=int(cfg.runtime_size_bytes or 0) * 2,
                session_cache=speedtest_cache,
                speedtest_cache_key="cosyvoice3_github",
                preferred_urls=(rt_urls[0],) if cfg.github_mirror and rt_urls else None,
            )
            used_sources["runtime"] = src_used

            ggml_zip = dl_dir / ggml_zip_name
            src_used, _gg_sz, _gg_sha = _download_with_progress(
                ggml_urls,
                ggml_zip,
                label=ggml_zip_name,
                expected_size=cfg.ggml_size_bytes,
                expected_sha256=cfg.ggml_sha256,
                verify_hashes=cfg.verify_hashes,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                client_factory=client_factory,
                allow_insecure_http=cfg.allow_insecure_http,
                extra_space_bytes=int(cfg.ggml_size_bytes or 0) * 2,
                session_cache=speedtest_cache,
                speedtest_cache_key="cosyvoice3_github",
                preferred_urls=(ggml_urls[0],) if cfg.github_mirror and ggml_urls else None,
            )
            used_sources["ggml"] = src_used

            _safe_extract_zip(rt_zip, bin_stage, cancel_event=cancel_event)
            tmp_ggml = stage_dir / "_ggml_unpacked"
            _safe_extract_zip(ggml_zip, tmp_ggml, cancel_event=cancel_event)
            _copy_ggml_dlls_from_dir(tmp_ggml, bin_stage, cfg.ggml_backend)
            shutil.rmtree(tmp_ggml, ignore_errors=True)

        rt_check = validate_runtime_bin_dir(bin_stage, backend=cfg.ggml_backend)
        if not rt_check["valid"]:
            raise CosyVoice3ValidationError(
                f"运行组件解压后不完整，缺少：{', '.join(rt_check['missing'])}"
            )

        stamp = {
            "schema_version": COSYVOICE3_READY_SCHEMA_VERSION,
            "ready": True,
            "engine_family": COSYVOICE3_ENGINE_FAMILY,
            "architecture": gguf_audit["architecture"],
            "sample_rate": gguf_audit["sample_rate"],
            "cpp_tag": COSYVOICE3_CPP_TAG,
            "cpp_commit": COSYVOICE3_CPP_COMMIT,
            "hf_revision": COSYVOICE3_HF_REVISION,
            "ggml_tag": GGML_RUNTIME_TAG,
            "ggml_backend": cfg.ggml_backend,
            "model_rel_path": model_name,
            "model_size_bytes": model_size,
            "model_sha256": model_sha,
            "speech_tokenizer_rel_path": tok_name,
            "speech_tokenizer_size_bytes": tok_size,
            "speech_tokenizer_sha256": tok_sha,
            "campplus_rel_path": cam_name,
            "campplus_size_bytes": cam_size,
            "campplus_sha256": cam_sha,
            "runtime_rel_dir": COSYVOICE3_RUNTIME_SUBDIR_NAME,
            "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_kind": "download",
            "sources": used_sources,
        }
        result = _stage_and_commit_cosyvoice3(
            root_out,
            stage_dir=stage_dir,
            stamp_payload=stamp,
            cancel_event=cancel_event,
        )
        install_committed = True
        return result
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        if install_committed:
            shutil.rmtree(dl_dir, ignore_errors=True)


__all__ = [
    "COSYVOICE3_CPP_COMMIT",
    "COSYVOICE3_CPP_TAG",
    "COSYVOICE3_ENGINE_FAMILY",
    "COSYVOICE3_EXPECTED_ARCH",
    "COSYVOICE3_EXPECTED_SAMPLE_RATE",
    "COSYVOICE3_HF_REPO",
    "COSYVOICE3_HF_REVISION",
    "COSYVOICE3_READY_SCHEMA_VERSION",
    "COSYVOICE3_READY_STAMP_NAME",
    "COSYVOICE3_REFS_SUBDIR_NAME",
    "COSYVOICE3_RUNTIME_SUBDIR_NAME",
    "COSYVOICE3_SUBDIR_NAME",
    "DEFAULT_CAMPPLUS_FILENAME",
    "DEFAULT_CAMPPLUS_SHA256",
    "DEFAULT_CAMPPLUS_SIZE_BYTES",
    "DEFAULT_CAMPPLUS_URL",
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_SHA256",
    "DEFAULT_MODEL_SIZE_BYTES",
    "DEFAULT_MODEL_URL",
    "DEFAULT_RUNTIME_ZIP_FILENAME",
    "DEFAULT_RUNTIME_ZIP_SHA256",
    "DEFAULT_RUNTIME_ZIP_SIZE_BYTES",
    "DEFAULT_RUNTIME_ZIP_URL",
    "DEFAULT_SPEECH_TOKENIZER_FILENAME",
    "DEFAULT_SPEECH_TOKENIZER_SHA256",
    "DEFAULT_SPEECH_TOKENIZER_SIZE_BYTES",
    "DEFAULT_SPEECH_TOKENIZER_URL",
    "GGML_PACKAGE_SPECS",
    "GGML_RUNTIME_TAG",
    "OPTIONAL_RUNTIME_FILES",
    "REQUIRED_RUNTIME_FILES",
    "REQUIRED_SPECIAL_TOKENS",
    "CosyVoice3AssetError",
    "CosyVoice3CancelledError",
    "CosyVoice3SourceConfig",
    "CosyVoice3SourceNotConfiguredError",
    "CosyVoice3ValidationError",
    "cosyvoice3_ready_stamp_path",
    "cosyvoice3_refs_dir",
    "cosyvoice3_resumable_cache_info",
    "cosyvoice3_root_dir",
    "cosyvoice3_runtime_bin_dir",
    "cosyvoice3_runtime_status",
    "import_cosyvoice3_from_local",
    "inspect_cosyvoice3_gguf",
    "install_cosyvoice3_assets",
    "is_cosyvoice3_ready",
    "read_cosyvoice3_ready_stamp",
    "resolve_cosyvoice3_asset_paths",
    "select_discrete_backend_from_list",
    "validate_cosyvoice3_gguf",
    "validate_onnx_file",
    "validate_runtime_bin_dir",
]
