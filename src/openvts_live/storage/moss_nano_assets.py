"""Standalone MOSS-TTS-Nano (100M ONNX FP32) asset manager & EP probe (`low` / `medium`).

Pure-Python (zero ``torch``, zero ``pynini`` / ``WeTextProcessing``, zero ``build/`` paths).

Manages the isolated ``<runtime_dir>/moss_nano/`` layout:
- ``MOSS-TTS-Nano-100M-ONNX/`` (official FP32 ONNX weights — NOT quantized!)
- ``MOSS-Audio-Tokenizer-Nano-ONNX/`` (official FP32 codec encode + decode ONNX weights)
- Optional portable ready stamp ``.moss_nano_ready.json`` (relative paths only).

Design rules:
- Configurable sources/mirrors/revisions/packages via ``MossNanoSourceConfig`` or
  ``OPENVTS_MOSS_NANO_*`` env vars; supports internal HTTP mirrors only when
  explicitly opted in (``allow_insecure_http=True``) while preserving size and
  SHA-256 integrity checks tied to the selected source and version.
- Atomic staging + backup/rollback on download, offline import, cancel, or error so a
  previously working installation (or legacy OpenVoice V2 install) is never harmed.
- Honest ONNX Runtime execution-provider probing: never advertises CPU fallback as GPU.
  Upstream MOSS-TTS-Nano ONNX ships only CPU and NVIDIA CUDA paths; AMD ROCm / DirectML
  / Vulkan ORT EPs are checked dynamically at runtime and reported truthfully.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from openvts_live.storage.download_sources import (
    normalize_mirror_mode,
    redact_source_url,
)

MOSS_NANO_ENGINE_FAMILY = "moss_nano_onnx_fp32"
MOSS_NANO_SUBDIR_NAME = "moss_nano"
MOSS_NANO_TTS_DIRNAME = "MOSS-TTS-Nano-100M-ONNX"
MOSS_NANO_CODEC_DIRNAME = "MOSS-Audio-Tokenizer-Nano-ONNX"
MOSS_NANO_READY_STAMP_NAME = ".moss_nano_ready.json"
MOSS_NANO_READY_SCHEMA_VERSION = 1
MOSS_NANO_PRECISION_LABEL = "FP32"  # Official ONNX release is FP32 (NOT quantized).
MOSS_DML_SUBDIR_NAME = "moss_directml"
DEFAULT_MOSS_DML_WHEEL_FILENAME = "onnxruntime_directml-1.24.4-cp311-cp311-win_amd64.whl"
DEFAULT_MOSS_DML_WHEEL_SIZE_BYTES = 25_106_000
DEFAULT_MOSS_DML_WHEEL_SHA256 = (
    "96642a787e5a6f33bf043521c0f06eb1eb663f6b830e5862a2026d03f9c90543"
)
MOSS_DML_LICENSE = "MIT"

MOSS_NANO_TTS_REPO = "OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX"
MOSS_NANO_TTS_REVISION = "1a901c370ea95b087bb36ed0b6e227c51c9801ef"
MOSS_NANO_CODEC_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"
MOSS_NANO_CODEC_REVISION = "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"

DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HF_MIRROR_URL = "https://hf-mirror.com"


@dataclass(frozen=True, slots=True)
class MossNanoFileSpec:
    """One verifiable file entry inside a MOSS-TTS-Nano ONNX repo."""

    subdir: str
    filename: str
    repo_id: str
    revision: str
    size_bytes: int
    sha256: str
    required_for_live: bool = True
    required_for_encode: bool = False


# Exact official Apache-2.0 FP32 file manifest (total 763,202,682 bytes / 727.85 MiB).
DEFAULT_MOSS_NANO_FILES: tuple[MossNanoFileSpec, ...] = (
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="browser_poc_manifest.json",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=503_354,
        sha256="097d80e993dc29f0bae427590b4f77084a161cb578b50d82c29f455d5faa9eee",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="tts_browser_onnx_meta.json",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=4_487,
        sha256="3edf25232dcd0af3d061c837e9a968a39e2f8592e06777d740503c4f2244f95c",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="tokenizer.model",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=470_897,
        sha256="c353ee1479b536bf414c1b247f5542b6607fb8ae91320e5af1781fee200fddff",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_prefill.onnx",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=283_305,
        sha256="d56126dcd0574c2f15d98fc6b35eda68d0386b5bd9c5e38e28548d6f2ea8f3db",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_decode_step.onnx",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=291_483,
        sha256="698cbc2fc1c2feca16e5895614ed52bbb32ded10f236c076f477b2e69abf32d8",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_local_fixed_sampled_frame.onnx",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=471_262,
        sha256="40cdb00efc171c450cf91468e01429caa41b0252222cd308e978f58fe354afa8",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_local_cached_step.onnx",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=53_685,
        sha256="aa9035fefc1c138a951a8bcfc0374fb03a25f1ece67f7f7f53bce349b84a1dd5",
        required_for_live=False,
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_local_decoder.onnx",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=49_231,
        sha256="51aa754301b38550a5f9adda0ad93bd3dc95819afb511e6dcabf4a90b345a454",
        required_for_live=False,
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_global_shared.data",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=440_813_568,
        sha256="bce8312c3df6a44545302cae229b61054fe0672e0b252ba59cba47adeed831dc",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_TTS_DIRNAME,
        filename="moss_tts_local_shared.data",
        repo_id=MOSS_NANO_TTS_REPO,
        revision=MOSS_NANO_TTS_REVISION,
        size_bytes=229_678_080,
        sha256="bae7782032c0fb12490ab42afe009f87ae6c75a0f0596fc7b5c08e4d5ee93916",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="codec_browser_onnx_meta.json",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=17_036,
        sha256="3e291c883bb7d11ff2fe8e964e3e495519760358859f35c951254c7741592731",
        required_for_encode=True,
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="moss_audio_tokenizer_decode_full.onnx",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=681_902,
        sha256="0fbbafe3fd4afa2a019af5c5ced204af6e2d1db044fa40f021525d2aee95b4ac",
        required_for_live=False,
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="moss_audio_tokenizer_decode_step.onnx",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=351_400,
        sha256="9527c86a29e1837edec1f74db57d5eeaadb3a715af3382703566460afed25855",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="moss_audio_tokenizer_decode_shared.data",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=44_198_912,
        sha256="e69d52e0f4e84ca27850557ee54face46632d3a5a16c89bd246c7c408466dcad",
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="moss_audio_tokenizer_encode.onnx",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=815_775,
        sha256="eadea4a645abdcf98714c7aead122ee2ce7da6e080f9f80b977cd1ca8e19473a",
        required_for_live=False,
        required_for_encode=True,
    ),
    MossNanoFileSpec(
        subdir=MOSS_NANO_CODEC_DIRNAME,
        filename="moss_audio_tokenizer_encode.data",
        repo_id=MOSS_NANO_CODEC_REPO,
        revision=MOSS_NANO_CODEC_REVISION,
        size_bytes=44_507_136,
        sha256="aa751265b2bab2887eac224484546b194875aa7494b607115439b3dc6b228a2c",
        required_for_live=False,
        required_for_encode=True,
    ),
)

DEFAULT_MOSS_NANO_TOTAL_BYTES = sum(spec.size_bytes for spec in DEFAULT_MOSS_NANO_FILES)


@dataclass(slots=True)
class MossNanoSourceConfig:
    """Configurable mirror, URL override, offline directory, and checksum rules."""

    mirror_mode: str = "auto"
    base_url: str = ""
    tts_repo_id: str = MOSS_NANO_TTS_REPO
    tts_revision: str = MOSS_NANO_TTS_REVISION
    codec_repo_id: str = MOSS_NANO_CODEC_REPO
    codec_revision: str = MOSS_NANO_CODEC_REVISION
    offline_dir: str = ""
    allow_insecure_http: bool = False
    verify_sha256: bool = True
    file_url_overrides: dict[str, str] = field(default_factory=dict)
    file_sha256_overrides: dict[str, str] = field(default_factory=dict)
    file_size_overrides: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        mirror_mode: str = "auto",
        base_url: str = "",
        offline_dir: str = "",
        allow_insecure_http: bool = False,
    ) -> MossNanoSourceConfig:
        env_base = str(os.environ.get("OPENVTS_MOSS_NANO_BASE_URL") or "").strip()
        env_offline = str(os.environ.get("OPENVTS_MOSS_NANO_OFFLINE_DIR") or "").strip()
        env_http = str(os.environ.get("OPENVTS_MOSS_NANO_ALLOW_HTTP") or "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        env_tts_rev = str(os.environ.get("OPENVTS_MOSS_NANO_TTS_REVISION") or "").strip()
        env_codec_rev = str(os.environ.get("OPENVTS_MOSS_NANO_CODEC_REVISION") or "").strip()
        env_manifest = str(os.environ.get("OPENVTS_MOSS_NANO_MANIFEST_JSON") or "").strip()
        url_ov: dict[str, str] = {}
        sha_ov: dict[str, str] = {}
        size_ov: dict[str, int] = {}
        if env_manifest:
            mp = Path(env_manifest)
            if mp.is_file():
                try:
                    raw = json.loads(mp.read_text(encoding="utf-8"))
                    if isinstance(raw, Mapping):
                        url_ov = {
                            str(k): str(v) for k, v in (raw.get("url_overrides") or {}).items()
                        }
                        sha_ov = {
                            str(k): str(v).lower()
                            for k, v in (raw.get("sha256_overrides") or {}).items()
                        }
                        size_ov = {
                            str(k): int(v) for k, v in (raw.get("size_overrides") or {}).items()
                        }
                except Exception:
                    pass
        return cls(
            mirror_mode=normalize_mirror_mode(mirror_mode),
            base_url=(base_url or env_base).rstrip("/"),
            tts_revision=env_tts_rev or MOSS_NANO_TTS_REVISION,
            codec_revision=env_codec_rev or MOSS_NANO_CODEC_REVISION,
            offline_dir=offline_dir or env_offline,
            allow_insecure_http=bool(allow_insecure_http or env_http),
            file_url_overrides=url_ov,
            file_sha256_overrides=sha_ov,
            file_size_overrides=size_ov,
        )

    def candidate_base_urls(self) -> list[str]:
        if self.base_url:
            return [self.base_url.rstrip("/")]
        mode = normalize_mirror_mode(self.mirror_mode)
        if mode == "mirror":
            return [DEFAULT_HF_MIRROR_URL]
        if mode == "official":
            return [DEFAULT_HF_BASE_URL]
        return [DEFAULT_HF_MIRROR_URL, DEFAULT_HF_BASE_URL]

    def resolve_file_spec(self, spec: MossNanoFileSpec) -> MossNanoFileSpec:
        rel_key = f"{spec.subdir}/{spec.filename}"
        rev = (
            self.tts_revision
            if spec.subdir == MOSS_NANO_TTS_DIRNAME
            else self.codec_revision
        )
        repo = (
            self.tts_repo_id
            if spec.subdir == MOSS_NANO_TTS_DIRNAME
            else self.codec_repo_id
        )
        sha = str(
            self.file_sha256_overrides.get(rel_key)
            or self.file_sha256_overrides.get(spec.filename)
            or spec.sha256
        ).strip().lower()
        size = int(
            self.file_size_overrides.get(rel_key)
            or self.file_size_overrides.get(spec.filename)
            or spec.size_bytes
        )
        return MossNanoFileSpec(
            subdir=spec.subdir,
            filename=spec.filename,
            repo_id=repo,
            revision=rev,
            size_bytes=size,
            sha256=sha,
            required_for_live=spec.required_for_live,
            required_for_encode=spec.required_for_encode,
        )

    def candidate_urls_for(self, spec: MossNanoFileSpec) -> list[str]:
        rel_key = f"{spec.subdir}/{spec.filename}"
        override = str(
            self.file_url_overrides.get(rel_key)
            or self.file_url_overrides.get(spec.filename)
            or ""
        ).strip()
        if override:
            _validate_download_url(override, allow_insecure_http=self.allow_insecure_http)
            return [override]
        urls: list[str] = []
        for base in self.candidate_base_urls():
            url = f"{base}/{spec.repo_id}/resolve/{spec.revision}/{spec.filename}"
            _validate_download_url(url, allow_insecure_http=self.allow_insecure_http)
            urls.append(url)
        return urls


def _validate_download_url(url: str, *, allow_insecure_http: bool = False) -> None:
    parts = urlsplit(str(url or "").strip())
    scheme = parts.scheme.lower()
    if scheme == "https":
        return
    if scheme == "http" and allow_insecure_http:
        return
    if scheme == "http":
        raise ValueError(
            "未启用内网 HTTP 允许选项，拒绝使用非 HTTPS 下载地址。"
        )
    raise ValueError(f"不支持的下载地址协议：{scheme!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


MOSS_NANO_COMPONENT_ID = "moss_tts_nano"
MOSS_NANO_DEFAULT_BACKEND = "onnx-cpu"


def _moss_nano_slot_spec(
    file_specs: Sequence[MossNanoFileSpec],
    *,
    backend: str = MOSS_NANO_DEFAULT_BACKEND,
) -> dict[str, str]:
    from openvts_live.storage.voice_env_guard import (
        _default_arch_label,
        component_fingerprint,
    )

    arch = _default_arch_label()
    version = f"schema-{MOSS_NANO_READY_SCHEMA_VERSION}"
    spec_records = [
        {
            "subdir": s.subdir,
            "filename": s.filename,
            "size_bytes": int(s.size_bytes),
            "sha256": str(s.sha256 or "").lower(),
            "revision": str(getattr(s, "revision", "") or ""),
        }
        for s in file_specs
    ]
    spec_digest = hashlib.sha256(
        json.dumps(spec_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fp = component_fingerprint(
        version=version,
        arch=arch,
        backend=backend,
        sha256=spec_digest,
    )
    return {
        "version": version,
        "arch": arch,
        "backend": backend,
        "sha256": spec_digest,
        "fingerprint": fp,
    }


def moss_nano_root_dir(runtime_dir: str | Path) -> Path:
    from openvts_live.storage.voice_env_guard import locate_active_component_slot

    active = locate_active_component_slot(runtime_dir, MOSS_NANO_COMPONENT_ID)
    if active is not None:
        return Path(active["payload_dir"])
    return Path(runtime_dir) / MOSS_NANO_SUBDIR_NAME


def detect_moss_nano_deps() -> dict[str, Any]:
    """Check whether lightweight pure-CPU/ORT deps exist without importing torch."""
    modules = {}
    for mod in ("onnxruntime", "sentencepiece", "soundfile", "numpy"):
        modules[mod] = importlib.util.find_spec(mod) is not None
    missing = [k for k, ok in modules.items() if not ok]
    return {
        "ok": not missing,
        "modules": modules,
        "missing": missing,
    }


def enumerate_dxgi_adapters() -> list[dict[str, Any]]:
    """Dynamically enumerate Windows DXGI adapters in index order (matches DirectML device_id).

    Returns an empty list on non-Windows platforms or if DXGI cannot be queried.
    Never hardcodes GPU indices or vendor names.
    """
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        dxgi = ctypes.WinDLL("dxgi")

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", wintypes.UINT),
            ]

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        # IDXGIFactory1: {770aae78-f26f-4dba-a829-253c83d1b387}
        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        if hr != 0 or not factory:
            return []

        def _vtbl(ptr: ctypes.c_void_p, idx: int) -> int:
            vt = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value
            fn_ptr = ctypes.cast(
                int(vt or 0) + idx * ctypes.sizeof(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ).contents.value
            return int(fn_ptr or 0)

        enum_adapters1 = ctypes.WINFUNCTYPE(
            wintypes.LONG, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(_vtbl(factory, 12))
        release_fn = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)

        adapters: list[dict[str, Any]] = []
        idx = 0
        while True:
            adp = ctypes.c_void_p()
            if enum_adapters1(factory, idx, ctypes.byref(adp)) != 0:
                break
            get_desc1 = ctypes.WINFUNCTYPE(
                wintypes.LONG, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
            )(_vtbl(adp, 10))
            desc = _DXGI_ADAPTER_DESC1()
            if get_desc1(adp, ctypes.byref(desc)) == 0:
                is_software = bool(desc.Flags & 2)
                ded_vram = int(desc.DedicatedVideoMemory)
                adapters.append(
                    {
                        "dxgi_device_id": idx,
                        "description": str(desc.Description).strip(),
                        "vendor_id": f"0x{int(desc.VendorId):04x}",
                        "pci_device_id": f"0x{int(desc.DeviceId):04x}",
                        "dedicated_vram_bytes": ded_vram,
                        "dedicated_vram_mib": round(ded_vram / 1048576.0, 1),
                        "shared_sys_mem_mib": round(int(desc.SharedSystemMemory) / 1048576.0, 1),
                        "is_software": is_software,
                        "is_discrete": (not is_software) and ded_vram >= 1024 * 1024 * 1024,
                    }
                )
            release_fn(_vtbl(adp, 2))(adp)
            idx += 1
        release_fn(_vtbl(factory, 2))(factory)
        return adapters
    except Exception:
        return []


def select_best_directml_adapter(
    adapters: Sequence[Mapping[str, Any]] | None = None,
    *,
    min_vram_mib: float = 1024.0,
) -> dict[str, Any] | None:
    """Select the highest-VRAM non-software discrete DXGI adapter for DirectML.

    Returns ``None`` if only software or sub-threshold integrated GPUs exist.
    Prefers non-Intel discrete adapters on ties so hybrid laptop/desktop systems
    with an Intel iGPU (often index 0) select the real discrete GPU dynamically.
    """
    candidates = list(enumerate_dxgi_adapters() if adapters is None else adapters)
    eligible = [
        dict(a)
        for a in candidates
        if (not a.get("is_software")) and float(a.get("dedicated_vram_mib") or 0.0) >= min_vram_mib
    ]
    if not eligible:
        return None
    eligible.sort(
        key=lambda a: (
            1 if str(a.get("vendor_id") or "").lower() != "0x8086" else 0,
            float(a.get("dedicated_vram_mib") or 0.0),
            -int(a.get("dxgi_device_id") or 0),
        ),
        reverse=True,
    )
    return eligible[0]


def resolve_moss_directml_dir(runtime_dir: str | Path | None = None) -> Path | None:
    """Resolve an isolated ``onnxruntime-directml`` directory without mutating parent ORT.

    Checks (in order):
    1. ``OPENVTS_MOSS_DML_DIR`` env var (explicit override for custom/offline deployments).
    2. ``<runtime_dir>/deps/moss_directml`` when ``runtime_dir`` is provided.
    3. App-bundled ``<install_root>/runtime/deps/moss_directml`` (packaged build).
    """
    from openvts_live.storage.runtime_paths import resolve_bundled_runtime_deps_dir

    candidates: list[Path] = []
    env_dir = str(os.environ.get("OPENVTS_MOSS_DML_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    if runtime_dir:
        candidates.append(Path(runtime_dir).expanduser().resolve() / "deps" / MOSS_DML_SUBDIR_NAME)
    bundled = resolve_bundled_runtime_deps_dir(MOSS_DML_SUBDIR_NAME)
    if bundled is not None:
        candidates.append(bundled)
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "onnxruntime" / "capi" / "DirectML.dll").is_file() and (
            cand / "onnxruntime" / "__init__.py"
        ).is_file():
            return cand
    return None


def install_moss_directml_wheel(
    wheel_path: str | Path,
    target_dir: str | Path,
    *,
    expected_size: int | None = DEFAULT_MOSS_DML_WHEEL_SIZE_BYTES,
    expected_sha256: str = DEFAULT_MOSS_DML_WHEEL_SHA256,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Extract only ``onnxruntime/`` + dist-info from an ``onnxruntime-directml`` wheel atomically.

    Never overwrites the parent CPU ``onnxruntime`` installation in ``site-packages``.
    """
    import zipfile

    whl = Path(wheel_path).expanduser().resolve()
    if not whl.is_file():
        raise FileNotFoundError(f"onnxruntime-directml wheel 不存在：{whl}")
    actual_size = whl.stat().st_size
    if expected_size is not None and expected_size > 0 and actual_size != int(expected_size):
        raise ValueError(
            f"wheel 大小不一致：期望 {expected_size} B，实际 {actual_size} B。"
        )
    actual_sha = hashlib.sha256(whl.read_bytes()).hexdigest()
    exp_sha = str(expected_sha256 or "").strip().lower()
    if exp_sha and actual_sha != exp_sha:
        raise ValueError(
            f"wheel SHA-256 校验失败：期望 {exp_sha[:12]}…，实际 {actual_sha[:12]}…。"
        )
    if verify_sha256 and not exp_sha:
        raise ValueError("缺少预期的 onnxruntime-directml wheel SHA-256。")

    dst = Path(target_dir).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / f".staging_{MOSS_DML_SUBDIR_NAME}_{uuid.uuid4().hex[:8]}"
    backup = dst.parent / f".backup_{MOSS_DML_SUBDIR_NAME}_{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    had_old = False
    try:
        with zipfile.ZipFile(whl, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/").lstrip("/")
                if not (
                    norm.startswith("onnxruntime/")
                    or norm.startswith("onnxruntime_directml-")
                ):
                    continue
                target_file = (staging / norm).resolve()
                if not str(target_file).startswith(str(staging.resolve())):
                    raise ValueError(f"Zip-Slip detected in wheel: {norm}")
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, target_file.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
        if not (staging / "onnxruntime" / "capi" / "DirectML.dll").is_file():
            raise ValueError("解压后的 wheel 缺少 onnxruntime/capi/DirectML.dll。")
        if dst.exists():
            shutil.move(str(dst), str(backup))
            had_old = True
        shutil.move(str(staging), str(dst))
        return {
            "ok": True,
            "target_dir": str(dst),
            "sha256": actual_sha,
            "size_bytes": actual_size,
            "hash_verified": bool(exp_sha),
            "license": MOSS_DML_LICENSE,
        }
    except Exception:
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        if had_old and backup.exists():
            shutil.move(str(backup), str(dst))
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)


def detect_moss_nano_execution_providers(
    runtime_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Honestly probe available ONNX Runtime EPs for MOSS-TTS-Nano (never fakes GPU)."""
    deps = detect_moss_nano_deps()
    dxgi_adapters = enumerate_dxgi_adapters()
    dml_adapter = select_best_directml_adapter(dxgi_adapters)
    isolated_dml_dir = resolve_moss_directml_dir(runtime_dir)
    if not deps["modules"].get("onnxruntime"):
        return {
            "onnxruntime_available": False,
            "onnxruntime_version": "",
            "providers": [],
            "has_cpu": False,
            "has_cuda": False,
            "has_rocm": False,
            "has_directml": isolated_dml_dir is not None,
            "has_isolated_directml": isolated_dml_dir is not None,
            "isolated_directml_dir": str(isolated_dml_dir) if isolated_dml_dir else "",
            "directml_mode": "isolated_subprocess" if isolated_dml_dir else "none",
            "gpu_ep": None,
            "gpu_ep_supported": False,
            "dml_adapter": dml_adapter,
            "dxgi_adapters": dxgi_adapters,
            "gpu_note_zh": (
                "当前环境未安装 onnxruntime，无法探测 MOSS-TTS-Nano 加速后端。"
            ),
        }
    try:
        import onnxruntime as ort

        providers = [str(p) for p in ort.get_available_providers()]
        ort_ver = str(getattr(ort, "__version__", "") or "")
    except Exception as exc:
        return {
            "onnxruntime_available": False,
            "onnxruntime_version": "",
            "providers": [],
            "has_cpu": False,
            "has_cuda": False,
            "has_rocm": False,
            "has_directml": False,
            "has_isolated_directml": False,
            "isolated_directml_dir": "",
            "directml_mode": "none",
            "gpu_ep": None,
            "gpu_ep_supported": False,
            "dml_adapter": dml_adapter,
            "dxgi_adapters": dxgi_adapters,
            "gpu_note_zh": f"探测 onnxruntime 执行后端失败：{exc}",
        }
    has_cpu = "CPUExecutionProvider" in providers
    has_cuda = "CUDAExecutionProvider" in providers
    has_rocm = "ROCMExecutionProvider" in providers
    has_inproc_dml = "DmlExecutionProvider" in providers
    has_iso_dml = isolated_dml_dir is not None
    has_dml = has_inproc_dml or has_iso_dml
    dml_mode = (
        "in_process" if has_inproc_dml else ("isolated_subprocess" if has_iso_dml else "none")
    )
    if has_cuda:
        gpu_ep: str | None = "CUDAExecutionProvider"
        note = "检测到 CUDAExecutionProvider（官方 MOSS-TTS-Nano GPU 后端可用）。"
    elif has_dml and dml_adapter is not None:
        gpu_ep = "DmlExecutionProvider"
        mode_zh = "隔离无端口子进程" if dml_mode == "isolated_subprocess" else "进程内"
        note = (
            f"检测到 DmlExecutionProvider（{mode_zh}）及独立 GPU：{dml_adapter['description']}"
            f"（DXGI #{dml_adapter['dxgi_device_id']}，{dml_adapter['dedicated_vram_mib']:.0f} MiB）；"
            "中档将启用 FP32 LM DirectML + Codec CPU 混合加速。"
        )
    elif has_dml:
        gpu_ep = None
        note = (
            "检测到 DmlExecutionProvider，但未发现满足显存阈值的独立 DXGI GPU；"
            "中档将显式提示并回退到 CPU 兼容模式。"
        )
    elif has_rocm:
        gpu_ep = None
        note = (
            "检测到 ROCMExecutionProvider，但官方 MOSS-TTS-Nano ONNX 尚未验证 ROCm EP；"
            "中档将显式提示并回退到 CPU 兼容模式。"
        )
    else:
        gpu_ep = None
        note = (
            "当前 onnxruntime 仅含 CPU 后端（无 CUDAExecutionProvider / 私有 DirectML 隔离组件）。"
            "中档将显式提示并可取消/可恢复地回退到 CPU 兼容模式，不会冒充 GPU。"
        )
    return {
        "onnxruntime_available": True,
        "onnxruntime_version": ort_ver,
        "providers": providers,
        "has_cpu": has_cpu,
        "has_cuda": has_cuda,
        "has_rocm": has_rocm,
        "has_directml": has_dml,
        "has_isolated_directml": has_iso_dml,
        "isolated_directml_dir": str(isolated_dml_dir) if isolated_dml_dir else "",
        "directml_mode": dml_mode,
        "gpu_ep": gpu_ep,
        "gpu_ep_supported": gpu_ep is not None,
        "dml_adapter": dml_adapter,
        "dxgi_adapters": dxgi_adapters,
        "gpu_note_zh": note,
    }


def validate_moss_nano_dir(
    model_dir: str | Path,
    *,
    verify_sha256: bool = False,
    file_specs: Sequence[MossNanoFileSpec] = DEFAULT_MOSS_NANO_FILES,
    require_encode: bool = True,
) -> dict[str, Any]:
    """Validate a MOSS-TTS-Nano directory layout, sizes, and optional SHA-256 digests."""
    root = Path(model_dir)
    missing: list[str] = []
    size_mismatches: list[str] = []
    sha_mismatches: list[str] = []
    present_bytes = 0
    for spec in file_specs:
        rel = f"{spec.subdir}/{spec.filename}"
        needed = spec.required_for_live or (require_encode and spec.required_for_encode)
        path = root / spec.subdir / spec.filename
        if not path.is_file() or path.is_symlink():
            if needed:
                missing.append(rel)
            continue
        actual_size = int(path.stat().st_size)
        present_bytes += actual_size
        if spec.size_bytes > 0 and actual_size != spec.size_bytes:
            if needed:
                size_mismatches.append(f"{rel} ({actual_size} != {spec.size_bytes})")
            continue
        if verify_sha256 and spec.sha256:
            actual_sha = _sha256_file(path)
            if actual_sha != spec.sha256.lower() and needed:
                sha_mismatches.append(
                    f"{rel} ({actual_sha[:12]} != {spec.sha256[:12]})"
                )
    live_ok = True
    encode_ok = True
    for spec in file_specs:
        path = root / spec.subdir / spec.filename
        ok_file = path.is_file() and not path.is_symlink() and (
            spec.size_bytes <= 0 or int(path.stat().st_size) == spec.size_bytes
        )
        if spec.required_for_live and not ok_file:
            live_ok = False
        if spec.required_for_encode and not ok_file:
            encode_ok = False
    ready = not missing and not size_mismatches and not sha_mismatches
    return {
        "ready": ready,
        "live_ready": live_ok and not sha_mismatches,
        "encode_ready": encode_ok and not sha_mismatches,
        "model_dir": str(root),
        "tts_dir": str(root / MOSS_NANO_TTS_DIRNAME),
        "codec_dir": str(root / MOSS_NANO_CODEC_DIRNAME),
        "missing": missing,
        "size_mismatches": size_mismatches,
        "sha_mismatches": sha_mismatches,
        "present_bytes": present_bytes,
        "expected_total_bytes": sum(s.size_bytes for s in file_specs),
        "precision": MOSS_NANO_PRECISION_LABEL,
        "is_quantized": False,
    }


def moss_nano_runtime_status(
    runtime_dir: str | Path,
    *,
    model_dir_override: str | Path | None = None,
    verify_sha256: bool = False,
) -> dict[str, Any]:
    """Return full readiness report for MOSS-TTS-Nano (models + deps + honest EP)."""
    from openvts_live.storage.voice_env_guard import locate_active_component_slot

    active_slot = None if model_dir_override else locate_active_component_slot(
        runtime_dir, MOSS_NANO_COMPONENT_ID
    )
    root = Path(model_dir_override) if model_dir_override else moss_nano_root_dir(runtime_dir)
    env_override = str(os.environ.get("OPENVTS_MOSS_NANO_DIR") or "").strip()
    if model_dir_override is None and env_override:
        cand = Path(env_override)
        if cand.is_dir():
            root = cand
            active_slot = None
    layout = validate_moss_nano_dir(root, verify_sha256=verify_sha256)
    deps = detect_moss_nano_deps()
    ep = detect_moss_nano_execution_providers()
    stamp_path = root / MOSS_NANO_READY_STAMP_NAME
    stamp: dict[str, Any] = {}
    if stamp_path.is_file():
        with contextlib.suppress(Exception):
            raw = json.loads(stamp_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                stamp = raw
    ready = bool(layout["live_ready"] and deps["ok"])
    encode_ready = bool(layout["encode_ready"] and deps["ok"])
    reason_parts: list[str] = []
    if not layout["live_ready"]:
        if layout["missing"]:
            reason_parts.append(f"缺少模型文件（{len(layout['missing'])} 项）")
        if layout["size_mismatches"]:
            reason_parts.append("模型文件大小不匹配")
        if layout["sha_mismatches"]:
            reason_parts.append("模型文件校验失败")
    if not deps["ok"]:
        reason_parts.append(f"缺少运行依赖：{', '.join(deps['missing'])}")
    return {
        "engine_family": MOSS_NANO_ENGINE_FAMILY,
        "precision": MOSS_NANO_PRECISION_LABEL,
        "is_quantized": False,
        "ready": ready,
        "encode_ready": encode_ready,
        "model_dir": str(root),
        "tts_dir": str(root / MOSS_NANO_TTS_DIRNAME),
        "codec_dir": str(root / MOSS_NANO_CODEC_DIRNAME),
        "slot": (
            {
                "slot_name": active_slot["slot_name"],
                "relative_payload_path": active_slot["relative_payload_path"],
                "fingerprint": active_slot["fingerprint"],
                "arch": active_slot["arch"],
                "backend": active_slot["backend"],
            }
            if active_slot is not None
            else None
        ),
        "layout": layout,
        "deps": deps,
        "ep": ep,
        "stamp": stamp,
        "reason_zh": "；".join(reason_parts) if reason_parts else "MOSS-TTS-Nano FP32 ONNX 就绪",
    }


def _write_ready_stamp(
    root: Path,
    *,
    source_label: str,
    file_specs: Sequence[MossNanoFileSpec],
) -> None:
    payload = {
        "schema_version": MOSS_NANO_READY_SCHEMA_VERSION,
        "engine_family": MOSS_NANO_ENGINE_FAMILY,
        "precision": MOSS_NANO_PRECISION_LABEL,
        "is_quantized": False,
        "tts_dirname": MOSS_NANO_TTS_DIRNAME,
        "codec_dirname": MOSS_NANO_CODEC_DIRNAME,
        "source": source_label,
        "installed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": [
            {
                "rel_path": f"{spec.subdir}/{spec.filename}",
                "size_bytes": int(spec.size_bytes),
                "sha256": spec.sha256,
            }
            for spec in file_specs
        ],
    }
    stamp_path = root / MOSS_NANO_READY_STAMP_NAME
    fd, tmp_name = tempfile.mkstemp(prefix=".moss_ready.", suffix=".tmp", dir=root)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, stamp_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _swap_stage_into_target(stage_dir: Path, target_dir: Path) -> None:
    """Atomically replace ``target_dir`` while keeping a rollback backup on error."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = target_dir.parent / f".{target_dir.name}.bak-{uuid.uuid4().hex[:8]}"
        os.replace(target_dir, backup_dir)
    try:
        os.replace(stage_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_dir, target_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("MOSS-TTS-Nano 安装已取消（已保留原有安装）。")


def import_moss_nano_from_local(
    source_dir: str | Path,
    runtime_dir: str | Path,
    *,
    verify_sha256: bool = True,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    file_specs: Sequence[MossNanoFileSpec] = DEFAULT_MOSS_NANO_FILES,
    backend: str = MOSS_NANO_DEFAULT_BACKEND,
) -> dict[str, Any]:
    """Offline migration/import from a local directory into a versioned deps slot."""
    from openvts_live.storage.voice_env_guard import (
        activate_component_slot,
        component_slot_payload_dir,
        resolve_runtime_component_slot,
    )

    src_root = Path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"离线模型目录不存在：{src_root}")
    slot_spec = _moss_nano_slot_spec(file_specs, backend=backend)
    slot_dir = resolve_runtime_component_slot(
        runtime_dir,
        MOSS_NANO_COMPONENT_ID,
        version=slot_spec["version"],
        arch=slot_spec["arch"],
        backend=slot_spec["backend"],
        sha256=slot_spec["sha256"],
        create=True,
    )
    target_root = component_slot_payload_dir(slot_dir)
    stage_dir = slot_dir / f".payload.stage-{uuid.uuid4().hex[:8]}"
    total_bytes = sum(max(0, s.size_bytes) for s in file_specs)
    copied_bytes = 0
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        for idx, spec in enumerate(file_specs, start=1):
            _check_cancel(cancel_event)
            rel = f"{spec.subdir}/{spec.filename}"
            src_file = src_root / spec.subdir / spec.filename
            if not src_file.is_file() or src_file.is_symlink():
                if spec.required_for_live or spec.required_for_encode:
                    raise FileNotFoundError(f"离线包缺少必需文件：{rel}")
                continue
            dst_file = stage_dir / spec.subdir / spec.filename
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            _check_cancel(cancel_event)
            actual_size = int(dst_file.stat().st_size)
            if spec.size_bytes > 0 and actual_size != spec.size_bytes:
                raise ValueError(
                    f"离线文件大小不匹配：{rel}（实际 {actual_size}，期望 {spec.size_bytes}）"
                )
            if verify_sha256 and spec.sha256:
                actual_sha = _sha256_file(dst_file)
                if actual_sha != spec.sha256.lower():
                    raise ValueError(
                        f"离线文件 SHA-256 校验失败：{rel}"
                        f"（实际 {actual_sha[:12]}，期望 {spec.sha256[:12]}）"
                    )
            copied_bytes += actual_size
            if progress_cb is not None:
                progress_cb(
                    {
                        "stage": "offline_import",
                        "file": rel,
                        "index": idx,
                        "total_files": len(file_specs),
                        "bytes_done": copied_bytes,
                        "bytes_total": total_bytes,
                        "percent": round(100.0 * copied_bytes / max(1, total_bytes), 1),
                    }
                )
        _check_cancel(cancel_event)
        _write_ready_stamp(stage_dir, source_label="offline_local", file_specs=file_specs)
        _swap_stage_into_target(stage_dir, target_root)
        activate_component_slot(
            runtime_dir,
            MOSS_NANO_COMPONENT_ID,
            slot_dir,
            payload_subdir="payload",
            fingerprint=slot_spec["fingerprint"],
            arch=slot_spec["arch"],
            backend=slot_spec["backend"],
            version=slot_spec["version"],
            metadata={"source": "offline_local", "precision": MOSS_NANO_PRECISION_LABEL},
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return moss_nano_runtime_status(runtime_dir, verify_sha256=False)


def install_moss_nano_assets(
    runtime_dir: str | Path,
    *,
    source_config: MossNanoSourceConfig | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout_sec: float = 120.0,
    file_specs: Sequence[MossNanoFileSpec] = DEFAULT_MOSS_NANO_FILES,
    backend: str = MOSS_NANO_DEFAULT_BACKEND,
) -> dict[str, Any]:
    """Download/install MOSS-TTS-Nano FP32 ONNX assets into a versioned deps slot."""
    from openvts_live.storage.voice_env_guard import (
        activate_component_slot,
        component_slot_payload_dir,
        resolve_runtime_component_slot,
    )

    cfg = source_config or MossNanoSourceConfig.from_env()
    if cfg.offline_dir:
        return import_moss_nano_from_local(
            cfg.offline_dir,
            runtime_dir,
            verify_sha256=cfg.verify_sha256,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            file_specs=tuple(cfg.resolve_file_spec(s) for s in file_specs),
            backend=backend,
        )

    resolved_specs = tuple(cfg.resolve_file_spec(s) for s in file_specs)
    slot_spec = _moss_nano_slot_spec(resolved_specs, backend=backend)
    slot_dir = resolve_runtime_component_slot(
        runtime_dir,
        MOSS_NANO_COMPONENT_ID,
        version=slot_spec["version"],
        arch=slot_spec["arch"],
        backend=slot_spec["backend"],
        sha256=slot_spec["sha256"],
        create=True,
    )
    previous_root = moss_nano_root_dir(runtime_dir)
    target_root = component_slot_payload_dir(slot_dir)
    stage_dir = slot_dir / f".payload.stage-{uuid.uuid4().hex[:8]}"
    total_bytes = sum(max(0, s.size_bytes) for s in resolved_specs)
    done_bytes = 0
    used_sources: list[str] = []
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            for idx, spec in enumerate(resolved_specs, start=1):
                _check_cancel(cancel_event)
                rel = f"{spec.subdir}/{spec.filename}"
                dst_file = stage_dir / spec.subdir / spec.filename
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                # Reuse already verified existing file in target slot or prior root.
                existing = target_root / spec.subdir / spec.filename
                if not existing.is_file():
                    existing = previous_root / spec.subdir / spec.filename
                if existing.is_file() and not existing.is_symlink():
                    try:
                        if (
                            (spec.size_bytes <= 0 or existing.stat().st_size == spec.size_bytes)
                            and (not cfg.verify_sha256 or _sha256_file(existing) == spec.sha256)
                        ):
                            shutil.copy2(existing, dst_file)
                            done_bytes += int(dst_file.stat().st_size)
                            if progress_cb is not None:
                                progress_cb(
                                    {
                                        "stage": "reused",
                                        "file": rel,
                                        "index": idx,
                                        "total_files": len(resolved_specs),
                                        "bytes_done": done_bytes,
                                        "bytes_total": total_bytes,
                                        "percent": round(
                                            100.0 * done_bytes / max(1, total_bytes), 1
                                        ),
                                    }
                                )
                            continue
                    except OSError:
                        pass

                urls = cfg.candidate_urls_for(spec)
                last_err: Exception | None = None
                file_ok = False
                for url in urls:
                    _check_cancel(cancel_event)
                    tmp_file = dst_file.with_suffix(dst_file.suffix + ".part")
                    hasher = hashlib.sha256()
                    file_bytes = 0
                    t0 = time.monotonic()
                    try:
                        with client.stream("GET", url) as resp:
                            resp.raise_for_status()
                            with tmp_file.open("wb") as out:
                                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                    _check_cancel(cancel_event)
                                    if not chunk:
                                        continue
                                    out.write(chunk)
                                    hasher.update(chunk)
                                    file_bytes += len(chunk)
                                    if progress_cb is not None:
                                        elapsed = max(0.05, time.monotonic() - t0)
                                        progress_cb(
                                            {
                                                "stage": "downloading",
                                                "file": rel,
                                                "index": idx,
                                                "total_files": len(resolved_specs),
                                                "bytes_done": done_bytes + file_bytes,
                                                "bytes_total": total_bytes,
                                                "speed_mb_s": round(
                                                    (file_bytes / 1_048_576.0) / elapsed, 2
                                                ),
                                                "percent": round(
                                                    100.0
                                                    * (done_bytes + file_bytes)
                                                    / max(1, total_bytes),
                                                    1,
                                                ),
                                            }
                                        )
                        if spec.size_bytes > 0 and file_bytes != spec.size_bytes:
                            raise ValueError(
                                f"文件大小不匹配：{rel}"
                                f"（实际 {file_bytes}，期望 {spec.size_bytes}）"
                            )
                        actual_sha = hasher.hexdigest()
                        if cfg.verify_sha256 and spec.sha256 and actual_sha != spec.sha256:
                            raise ValueError(
                                f"文件 SHA-256 校验失败：{rel}"
                                f"（实际 {actual_sha[:12]}，期望 {spec.sha256[:12]}）"
                            )
                        os.replace(tmp_file, dst_file)
                        done_bytes += file_bytes
                        redacted = redact_source_url(url)
                        if redacted not in used_sources:
                            used_sources.append(redacted)
                        file_ok = True
                        break
                    except InterruptedError:
                        with contextlib.suppress(OSError):
                            tmp_file.unlink(missing_ok=True)
                        raise
                    except Exception as exc:
                        with contextlib.suppress(OSError):
                            tmp_file.unlink(missing_ok=True)
                        last_err = exc
                if not file_ok:
                    raise RuntimeError(
                        f"下载 MOSS-TTS-Nano 文件失败（{rel}）：{last_err}"
                    ) from last_err
        _check_cancel(cancel_event)
        source_label = ",".join(used_sources) if used_sources else "reused"
        _write_ready_stamp(
            stage_dir,
            source_label=source_label,
            file_specs=resolved_specs,
        )
        _swap_stage_into_target(stage_dir, target_root)
        activate_component_slot(
            runtime_dir,
            MOSS_NANO_COMPONENT_ID,
            slot_dir,
            payload_subdir="payload",
            fingerprint=slot_spec["fingerprint"],
            arch=slot_spec["arch"],
            backend=slot_spec["backend"],
            version=slot_spec["version"],
            metadata={"source": source_label, "precision": MOSS_NANO_PRECISION_LABEL},
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return moss_nano_runtime_status(runtime_dir, verify_sha256=False)


__all__ = [
    "DEFAULT_HF_BASE_URL",
    "DEFAULT_HF_MIRROR_URL",
    "DEFAULT_MOSS_NANO_FILES",
    "DEFAULT_MOSS_NANO_TOTAL_BYTES",
    "MOSS_NANO_CODEC_DIRNAME",
    "MOSS_NANO_CODEC_REPO",
    "MOSS_NANO_CODEC_REVISION",
    "MOSS_NANO_ENGINE_FAMILY",
    "MOSS_NANO_PRECISION_LABEL",
    "MOSS_NANO_READY_SCHEMA_VERSION",
    "MOSS_NANO_READY_STAMP_NAME",
    "MOSS_NANO_SUBDIR_NAME",
    "MOSS_NANO_TTS_DIRNAME",
    "MOSS_NANO_TTS_REPO",
    "MOSS_NANO_TTS_REVISION",
    "MossNanoFileSpec",
    "MossNanoSourceConfig",
    "detect_moss_nano_deps",
    "detect_moss_nano_execution_providers",
    "import_moss_nano_from_local",
    "install_moss_nano_assets",
    "moss_nano_root_dir",
    "moss_nano_runtime_status",
    "validate_moss_nano_dir",
]
