"""In-process OpenVoice V2 + MeloTTS TTS engine (CPU low tier / GPU medium tier).

Runs the vendored headless ``voicelab.engine.OpenVoiceEngine`` directly inside
OpenVTS-Live's **single unified Python interpreter** under a thread ``RLock``
(zero second Python, zero FastAPI/uvicorn subprocess, zero loopback port).

Supports runtime CPU (``low`` tier) and GPU (``medium`` tier, covering both
NVIDIA CUDA and AMD ROCm/HIP, plus DirectML fallback) switching with automatic
MeloTTS global BERT cache cleanup and GPU allocator release.

Upstream weights notice:
OpenVoice V2 pretrained weights downloaded into ``<runtime_dir>/checkpoints/``
may carry non-commercial restrictions. Refer to ``vendor/voice-mixer/NOTICE.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import logging
import os
import re
import shutil
import site
import sys
import tempfile
import threading
import wave
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.runtime_paths import resolve_vendor_voicemixer_dir
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_VOICEMIXER_PRESET_ID,
    get_voicemixer_preset,
    resolve_legacy_voice_id,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SynthesizedAudio,
    _clamp_speed,
    _clamp_speed_multiplier,
    describe_exception,
)
from openvts_live.tts.gpu_runtime import (
    GLOBAL_TTS_ENGINE_LOCK,
    ResolvedDevice,
    TorchGPURuntime,
    clear_torch_gpu_cache,
    detect_torch_gpu_runtime,
    format_gpu_backend_label,
    invalidate_gpu_runtime_cache,
    normalize_device_preference,
    resolve_inference_device,
    rocm_conv_inference_context,
)
from openvts_live.tts.pitch import shift_pitch_formant_preserving
from openvts_live.tts.postprocess import (
    normalize_postprocess_options,
    postprocess_audio,
)
from openvts_live.tts.progress import (
    PreviewQueueCancelled,
    PreviewQueueTimeout,
    TTSProgressEvent,
    acquire_locks_cancellable,
    coerce_progress_event,
    device_fallback_warning,
)

logger = logging.getLogger(__name__)

ENGINE_NAME_OPENVOICE_MELO = "openvoice-v2-melo"
NOT_READY_MESSAGE = "低档语音引擎（OpenVoice V2 + MeloTTS）尚未安装"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("ZH", "EN", "JP")
_BASE_SPEAKER_BY_LANGUAGE: dict[str, str] = {
    "ZH": "ZH",
    "EN": "EN-Default",
    "JP": "JP",
}
MAX_TEXT_CHARS = 280
MAX_MIX_SOURCES = 12
READY_STAMP_FILENAME = ".voicelab_ready.json"
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
DEFAULT_TAU = 0.3

_STRONG_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])")
_SOFT_SPLIT_RE = re.compile(r"(?<=[，、,:：])")
_LANGUAGE_NAMES_ZH: dict[str, str] = {"ZH": "中文", "JP": "日语", "EN": "英语"}
_GLOBAL_ENGINE_LOCK = GLOBAL_TTS_ENGINE_LOCK
_LAST_ACTIVE_TORCH_DEVICE: str | None = None
_LAST_ACTIVE_ENGINE_ID: int | None = None
_AUTO_INJECTED_HF_ENDPOINT: str | None = None


class _EngineClosedError(RuntimeError):
    """Raised internally when a disposed engine attempts to recreate a backend."""


class _SynthesisCancelled(Exception):
    """Internal control flow for cooperative synthesis cancellation."""


class _CancelledSynthesizedAudio(SynthesizedAudio):
    """Cancelled synthesis result carrying structured cancellation metadata."""

    __slots__ = ("metadata",)

    def __init__(self, *, text: str, voice_id: str, sample_rate: int) -> None:
        super().__init__(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=sample_rate,
            duration_sec=0.0,
            voice_id=voice_id,
            text=text,
            engine_name=ENGINE_NAME_OPENVOICE_MELO,
            blend_applied=False,
            blend_fallback_reason="",
            synthesis_mode_detail="已取消",
        )
        object.__setattr__(self, "metadata", {"cancelled": True})


def _cancel_requested(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        logger.debug("Voice mixer cancel_check raised", exc_info=True)
        return False


def _raise_if_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if _cancel_requested(cancel_check):
        raise _SynthesisCancelled


def _notify_progress(
    progress_callback: Callable[[str], None] | None,
    message: str,
) -> None:
    if progress_callback is None:
        return
    with contextlib.suppress(Exception):
        progress_callback(message)


def _emit_progress_event(
    progress_event_callback: Callable[[TTSProgressEvent], None] | None,
    event: TTSProgressEvent | Mapping[str, Any],
) -> None:
    if progress_event_callback is None:
        return
    with contextlib.suppress(Exception):
        progress_event_callback(coerce_progress_event(event))


def _call_with_optional_controls(
    callback: Callable[..., Any],
    *args: Any,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    **kwargs: Any,
) -> Any:
    call_kwargs = dict(kwargs)
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        call_kwargs["cancel_check"] = cancel_check
        call_kwargs["progress_callback"] = progress_callback
        call_kwargs["progress_event_callback"] = progress_event_callback
        return callback(*args, **call_kwargs)
    params = signature.parameters
    accepts_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_var_kw or "cancel_check" in params:
        call_kwargs["cancel_check"] = cancel_check
    if accepts_var_kw or "progress_callback" in params:
        call_kwargs["progress_callback"] = progress_callback
    if accepts_var_kw or "progress_event_callback" in params:
        call_kwargs["progress_event_callback"] = progress_event_callback
    return callback(*args, **call_kwargs)

_MELO_BERT_MODULES: tuple[str, ...] = (
    "melo.text.chinese_bert",
    "melo.text.chinese_mix_bert",
    "melo.text.japanese_bert",
    "melo.text.english_bert",
    "melo.text.french_bert",
    "melo.text.spanish_bert",
    "melo.text.korean_bert",
)


def clear_melo_bert_device_caches() -> None:
    """Clear MeloTTS's module-level BERT model caches before switching inference devices.

    MeloTTS stores BERT weights in module globals keyed only by model ID (not
    device). Without clearing them on CPU <-> GPU transitions (both NVIDIA CUDA
    and AMD ROCm), tensors remain pinned to the previous device and raise
    ``RuntimeError: Expected all tensors to be on the same device``.
    """
    for mod_name in _MELO_BERT_MODULES:
        module = sys.modules.get(mod_name)
        if module is None:
            continue
        models = getattr(module, "models", None)
        if isinstance(models, dict):
            models.clear()
        if hasattr(module, "model"):
            module.model = None  # type: ignore[attr-defined]


def _normalize_language(language: str | None) -> str:
    code = (language or "ZH").strip().upper()
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported OpenVoice+Melo output language {language!r}; "
            f"expected one of {SUPPORTED_LANGUAGES}"
        )
    return code


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    text = piece.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    for splitter in (_SOFT_SPLIT_RE.split, str.split):
        parts = [p.strip() for p in splitter(text) if p.strip()]
        if len(parts) <= 1:
            continue
        sep = " " if splitter is str.split else ""
        chunks: list[str] = []
        current = ""
        for part in parts:
            if len(part) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for idx in range(0, len(part), max_chars):
                    chunks.append(part[idx : idx + max_chars])
                continue
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks

    return [text[idx : idx + max_chars] for idx in range(0, len(text), max_chars)]


def split_text_for_voicemixer(text: str, max_chars: int = MAX_TEXT_CHARS) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters along natural boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(1, int(max_chars))
    if len(cleaned) <= limit:
        return [cleaned]

    sentences = [s.strip() for s in _STRONG_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_piece(sentence, limit))
            continue
        candidate = f"{current}{sentence}" if current else sentence
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _decode_wav_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes into finite contiguous mono float32 PCM + sample rate."""
    if not payload:
        raise ValueError("Empty WAV payload")

    try:
        import soundfile as sf  # noqa: PLC0415

        data, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        elif arr.ndim != 1:
            raise ValueError(f"Unsupported WAV array shape: {arr.shape}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32), int(sr)
    except ImportError:
        pass

    with wave.open(io.BytesIO(payload), "rb") as wf:
        sample_rate = int(wf.getframerate())
        channels = int(wf.getnchannels())
        sample_width = int(wf.getsampwidth())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)

    if sample_width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        pcm = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32), sample_rate


def _read_wav_file(path: Path) -> tuple[np.ndarray, int]:
    return _decode_wav_bytes(path.read_bytes())


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def refresh_voicelab_import_paths(runtime_dir: str | Path | None = None) -> None:
    """Refresh ``sys.path`` and ``.pth`` / editable finders for OpenVoice & MeloTTS.

    When ``bootstrap_voicelab.ps1`` installs packages into an already-running
    process, newly written ``.pth`` files are not executed automatically. Calling
    :func:`site.addsitedir` activates them in-process, and falling back to
    ``<runtime_dir>/src/{OpenVoice,MeloTTS}`` handles moved portable folders.
    """
    importlib.invalidate_caches()
    if not (_has_module("openvoice") and _has_module("melo")):
        raw_candidates: list[str] = []
        with contextlib.suppress(Exception):
            raw_candidates.extend(site.getsitepackages())
        with contextlib.suppress(Exception):
            user_sp = site.getusersitepackages()
            if isinstance(user_sp, str) and user_sp:
                raw_candidates.append(user_sp)
        raw_candidates.append(str(Path(sys.prefix) / "Lib" / "site-packages"))
        with contextlib.suppress(Exception):
            exe_sp = Path(sys.executable).resolve().parent / "Lib" / "site-packages"
            raw_candidates.append(str(exe_sp))

        seen_dirs: set[str] = set()
        for raw_dir in raw_candidates:
            if not raw_dir:
                continue
            norm = os.path.normcase(os.path.abspath(raw_dir))
            if norm in seen_dirs:
                continue
            seen_dirs.add(norm)
            if os.path.isdir(raw_dir):
                with contextlib.suppress(Exception):
                    site.addsitedir(raw_dir)
        importlib.invalidate_caches()

    if runtime_dir is not None and not (_has_module("openvoice") and _has_module("melo")):
        rt = Path(runtime_dir)
        existing_norm = {
            os.path.normcase(os.path.abspath(p)) for p in sys.path if p
        }
        fallbacks: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("openvoice", ("src/OpenVoice", "sources/OpenVoice")),
            ("melo", ("src/MeloTTS", "sources/MeloTTS")),
        )
        for pkg, rel_candidates in fallbacks:
            if _has_module(pkg):
                continue
            for rel in rel_candidates:
                cand = rt / rel
                if (cand / pkg / "__init__.py").is_file():
                    cand_str = str(cand)
                    norm = os.path.normcase(os.path.abspath(cand_str))
                    if norm not in existing_norm:
                        sys.path.insert(0, cand_str)
                        existing_norm.add(norm)
                    importlib.invalidate_caches()
                    break


def has_voicelab_python_deps(
    runtime_dir: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Check ``torch``, ``openvoice``, and ``melo`` via fast ``find_spec`` only."""
    refresh_voicelab_import_paths(runtime_dir)
    missing = [name for name in ("torch", "openvoice", "melo") if not _has_module(name)]
    return (len(missing) == 0, missing)


def _read_ready_stamp(runtime_dir: Path | None) -> dict[str, Any] | None:
    if runtime_dir is None:
        return None
    stamp_path = runtime_dir / READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return None
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _has_checkpoints(runtime_dir: Path | None) -> bool:
    if runtime_dir is None:
        return False
    conv_dir = runtime_dir / "checkpoints" / "converter"
    if not ((conv_dir / "config.json").is_file() and (conv_dir / "checkpoint.pth").is_file()):
        return False
    ses_dir = runtime_dir / "checkpoints" / "base_speakers" / "ses"
    return any(
        (ses_dir / name).is_file()
        for name in ("zh.pth", "jp.pth", "en-default.pth", "en-newest.pth")
    )


def _has_ready_stamp(runtime_dir: Path | None) -> bool:
    if runtime_dir is None:
        return False
    stamp_path = runtime_dir / READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return False
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("ready"))
    except (OSError, json.JSONDecodeError):
        return False


def _read_ready_stamp_hf_endpoint(runtime_dir: Path) -> str:
    stamp_path = runtime_dir / READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return ""
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            endpoint = str(data.get("hf_endpoint") or "").strip()
            if endpoint.startswith(("https://", "http://")):
                return endpoint
    except (OSError, json.JSONDecodeError):
        return ""
    return ""


def _sync_hf_endpoint_modules(endpoint: str) -> None:
    """Sync already-imported ``huggingface_hub`` / ``transformers`` endpoint globals."""
    clean = endpoint.strip().rstrip("/")
    url_template = f"{clean}/{{repo_id}}/resolve/{{revision}}/{{filename}}"

    for mod_name in ("huggingface_hub.constants", "huggingface_hub.file_download"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "ENDPOINT"):
            mod.ENDPOINT = clean  # type: ignore[attr-defined]
        if hasattr(mod, "HUGGINGFACE_CO_URL_TEMPLATE"):
            mod.HUGGINGFACE_CO_URL_TEMPLATE = url_template  # type: ignore[attr-defined]

    hf_api_mod = sys.modules.get("huggingface_hub.hf_api")
    if hf_api_mod is None:
        hf_root = sys.modules.get("huggingface_hub")
        hf_api_mod = getattr(hf_root, "hf_api", None) if hf_root is not None else None
    if hf_api_mod is not None:
        if hasattr(hf_api_mod, "ENDPOINT"):
            hf_api_mod.ENDPOINT = clean  # type: ignore[attr-defined]
        if hasattr(hf_api_mod, "_api"):
            hf_api_mod._api = None  # type: ignore[attr-defined]
        api_inst = getattr(hf_api_mod, "api", None)
        if api_inst is not None and hasattr(api_inst, "endpoint"):
            with contextlib.suppress(AttributeError, TypeError):
                api_inst.endpoint = clean
        hf_api_cls = getattr(hf_api_mod, "HfApi", None)
        if hf_api_cls is not None and hasattr(hf_api_cls, "endpoint"):
            with contextlib.suppress(AttributeError, TypeError):
                hf_api_cls.endpoint = clean

    hub_mod = sys.modules.get("transformers.utils.hub")
    if hub_mod is not None:
        if hasattr(hub_mod, "HUGGINGFACE_CO_RESOLVE_ENDPOINT"):
            hub_mod.HUGGINGFACE_CO_RESOLVE_ENDPOINT = clean  # type: ignore[attr-defined]
        if hasattr(hub_mod, "HUGGINGFACE_CO_PREFIX"):
            hub_mod.HUGGINGFACE_CO_PREFIX = (  # type: ignore[attr-defined]
                f"{clean}/{{model_id}}/resolve/{{revision}}/{{filename}}"
            )


def _is_hf_mirror_metadata_error(exc: BaseException) -> bool:
    """Return ``True`` when ``exc`` looks like a HuggingFace mirror 308/metadata failure."""
    cur: BaseException | None = exc
    seen = 0
    while cur is not None and seen < 5:
        seen += 1
        if type(cur).__name__ == "FileMetadataError":
            return True
        msg = str(cur).lower()
        if "hf-mirror" in msg or "308" in msg:
            return True
        next_exc = cur.__cause__ or cur.__context__
        cur = next_exc if next_exc is not cur else None
    return False


_HF_TIMEOUT_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "MaxRetryError",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "NewConnectionError",
        "ConnectionError",
        "Timeout",
        "SSLError",
        "ProxyError",
    }
)
_HF_TIMEOUT_KEYWORDS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "connection",
    "max retries exceeded",
    "huggingface.co",
    "ssl",
    "winerror 10060",
    "winerror 10054",
    "winerror 10061",
)


def _is_hf_network_timeout_error(exc: BaseException) -> bool:
    """Return ``True`` when ``exc`` looks like a HuggingFace network/connection timeout."""
    cur: BaseException | None = exc
    seen = 0
    while cur is not None and seen < 5:
        seen += 1
        if isinstance(cur, (ConnectionError, TimeoutError)):
            return True
        if type(cur).__name__ in _HF_TIMEOUT_TYPE_NAMES:
            return True
        msg = str(cur).lower()
        if isinstance(cur, OSError) and any(k in msg for k in _HF_TIMEOUT_KEYWORDS):
            return True
        if any(k in msg for k in _HF_TIMEOUT_KEYWORDS):
            return True
        next_exc = cur.__cause__ or cur.__context__
        cur = next_exc if next_exc is not cur else None
    return False


def _configure_voicelab_env(runtime_dir: Path) -> dict[str, Path]:
    data_root = runtime_dir / "data"
    dirs = {
        "checkpoints": runtime_dir / "checkpoints",
        "voices": data_root / "voices",
        "synthetic": data_root / "synthetic",
        "cache": data_root / ".cache",
        "embedding_cache": data_root / ".cache" / "embeddings",
        "hf_cache": runtime_dir / "hf_cache",
        "nltk_data": runtime_dir / "nltk_data",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["VOICELAB_CHECKPOINTS_DIR"] = str(dirs["checkpoints"])
    os.environ["VOICELAB_VOICES_DIR"] = str(dirs["voices"])
    os.environ["VOICELAB_SYNTHETIC_DIR"] = str(dirs["synthetic"])
    os.environ["VOICELAB_CACHE_DIR"] = str(dirs["cache"])
    os.environ["HF_HOME"] = str(dirs["hf_cache"])
    os.environ["NLTK_DATA"] = str(dirs["nltk_data"])
    os.environ.setdefault("NLTK_ALLOW_PROXIED_URLOPEN", "1")
    nltk_mod = sys.modules.get("nltk")
    if nltk_mod is not None:
        nltk_data = getattr(nltk_mod, "data", None)
        nltk_paths = getattr(nltk_data, "path", None)
        nltk_dir_str = str(dirs["nltk_data"])
        if isinstance(nltk_paths, list) and nltk_dir_str not in nltk_paths:
            nltk_paths.insert(0, nltk_dir_str)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    endpoint = _read_ready_stamp_hf_endpoint(runtime_dir)
    if endpoint:
        os.environ.setdefault("HF_ENDPOINT", endpoint)
    active_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if active_endpoint:
        _sync_hf_endpoint_modules(active_endpoint)
    return dirs


class OpenVoiceMixerTTSEngine:
    """In-process ``TTSSynthesizer`` backed by vendored ``voicelab.engine.OpenVoiceEngine``."""

    def __init__(
        self,
        runtime_dir: Path | str | None = None,
        vendor_dir: Path | str | None = None,
        *,
        language: str = "ZH",
        device: str = "cpu",
        fallback_to_cpu: bool = True,
        gpu_runtime: TorchGPURuntime | None = None,
        postprocess_options: Mapping[str, Any] | None = None,
        speed_multiplier: float = 1.0,
        tau: float = DEFAULT_TAU,
        default_sample_rate: int = 22050,
        backend_engine: Any | None = None,
        storage_mod: Any | None = None,
        embeddings_mod: Any | None = None,
        queue_timeout_sec: float = 120.0,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
        self.vendor_dir = (
            Path(vendor_dir).expanduser().resolve()
            if vendor_dir
            else resolve_vendor_voicemixer_dir().resolve()
        )
        self.language = _normalize_language(language)
        self._device_preference = normalize_device_preference(device)
        self._fallback_to_cpu = bool(fallback_to_cpu)
        self._gpu_runtime_override = gpu_runtime
        self._resolved_device: ResolvedDevice | None = None
        self._fallback_logged = False
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.tau = max(0.0, min(1.0, float(tau)))
        self.default_sample_rate = max(8000, int(default_sample_rate))

        # Optional dependency-injection hooks used by offline unit tests.
        self._injected_engine = backend_engine
        self._engine: Any | None = backend_engine
        self._storage: Any | None = storage_mod
        self._embeddings: Any | None = embeddings_mod
        self._voicelab_config: Any | None = None
        self._init_failed = False

        self._lock = threading.RLock()
        self._preset_ready_cache: set[str] = set()
        self._file_sha_to_speaker: dict[str, str] = {}
        self._closed = False
        self.queue_timeout_sec = max(0.1, float(queue_timeout_sec))

    def _progress_device_fields(self) -> dict[str, Any]:
        resolved = self._resolve_device()
        return {
            "backend": resolved.backend,
            "device": resolved.device,
            "device_name": resolved.gpu_name or "",
            "requested_device": resolved.requested,
            "warning": device_fallback_warning(resolved.requested, resolved.backend),
        }

    def _maybe_fallback_hf_endpoint(self, exc: BaseException) -> bool:
        """Bidirectionally fall back ``HF_ENDPOINT`` between mirror and official hub."""
        global _AUTO_INJECTED_HF_ENDPOINT
        with _GLOBAL_ENGINE_LOCK:
            current = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
            injected = (_AUTO_INJECTED_HF_ENDPOINT or "").strip().rstrip("/")

            # Path 1: auto-injected mirror (e.g. hf-mirror.com) metadata/308 -> official HF.
            if injected and current == injected and _is_hf_mirror_metadata_error(exc):
                logger.warning(
                    "Auto-configured HF_ENDPOINT (%s) failed with mirror metadata error (%s); "
                    "falling back to %s and retrying once.",
                    current,
                    exc,
                    OFFICIAL_HF_ENDPOINT,
                )
                os.environ["HF_ENDPOINT"] = OFFICIAL_HF_ENDPOINT
                _sync_hf_endpoint_modules(OFFICIAL_HF_ENDPOINT)
                _AUTO_INJECTED_HF_ENDPOINT = None
                clear_melo_bert_device_caches()
                return True

            # User explicitly set a non-official mirror; drop stale auto-injection provenance.
            if injected and current and current != injected:
                _AUTO_INJECTED_HF_ENDPOINT = None
                return False

            # Path 2: official huggingface.co (or unset) timeout/network -> hf-mirror.com.
            if (
                current in ("", OFFICIAL_HF_ENDPOINT.rstrip("/"))
                and _is_hf_network_timeout_error(exc)
            ):
                logger.warning(
                    "Official HuggingFace endpoint (%s) failed with network/timeout error (%s); "
                    "falling back to %s and retrying once.",
                    current or OFFICIAL_HF_ENDPOINT,
                    exc,
                    HF_MIRROR_ENDPOINT,
                )
                os.environ["HF_ENDPOINT"] = HF_MIRROR_ENDPOINT
                _sync_hf_endpoint_modules(HF_MIRROR_ENDPOINT)
                _AUTO_INJECTED_HF_ENDPOINT = HF_MIRROR_ENDPOINT
                clear_melo_bert_device_caches()
                return True

            return False

    def _resolve_device(self, *, refresh: bool = False) -> ResolvedDevice:
        if self._resolved_device is not None and not refresh:
            return self._resolved_device
        runtime = (
            self._gpu_runtime_override
            if self._gpu_runtime_override is not None
            else detect_torch_gpu_runtime()
        )
        resolved = resolve_inference_device(
            self._device_preference,
            fallback_to_cpu=self._fallback_to_cpu,
            runtime=runtime,
        )
        self._resolved_device = resolved
        return resolved

    @property
    def requested_device(self) -> str:
        """Normalized requested device preference (e.g. ``cpu``, ``gpu``, ``rocm:0``)."""
        return self._device_preference

    @property
    def device(self) -> str:
        """Active concrete torch device string (e.g. ``cpu``, ``cuda:0``)."""
        if self._engine is not None:
            eng_dev = getattr(self._engine, "device", None)
            if isinstance(eng_dev, str) and eng_dev.strip():
                return eng_dev.strip()
        return self._resolve_device().device

    @property
    def gpu_backend(self) -> str:
        """Resolved accelerator backend: ``rocm``, ``cuda``, ``directml``, or ``cpu``."""
        return self._resolve_device().backend

    @property
    def gpu_name(self) -> str | None:
        """Human-readable active GPU name when running on GPU, else ``None``."""
        return self._resolve_device().gpu_name

    @property
    def used_cpu_fallback(self) -> bool:
        """``True`` when GPU was requested but unavailable and engine fell back to CPU."""
        return self._resolve_device().used_cpu_fallback

    @property
    def fallback_reason(self) -> str:
        """Diagnostic reason when ``used_cpu_fallback`` is ``True``."""
        return self._resolve_device().fallback_reason

    def device_info(self) -> dict[str, Any]:
        """Return structured runtime device & GPU availability details."""
        resolved = self._resolve_device()
        payload = resolved.to_dict()
        payload["device"] = self.device
        payload["backend_label"] = format_gpu_backend_label(resolved.backend, resolved.vendor)
        return payload

    def switch_device(
        self,
        device: str,
        *,
        strict: bool = False,
        gpu_runtime: TorchGPURuntime | None = None,
    ) -> dict[str, Any]:
        """Switch inference device (CPU <-> NVIDIA CUDA / AMD ROCm / DirectML) safely.

        Releases loaded OpenVoice converter & MeloTTS models, drops MeloTTS's
        module-level BERT global caches, and flushes GPU allocator memory under
        ``_GLOBAL_ENGINE_LOCK`` so subsequent synthesis runs cleanly on the new
        device without cross-device tensor errors.
        """
        global _LAST_ACTIVE_TORCH_DEVICE, _LAST_ACTIVE_ENGINE_ID
        normalized = normalize_device_preference(device)
        runtime = (
            gpu_runtime
            if gpu_runtime is not None
            else (
                self._gpu_runtime_override
                if self._gpu_runtime_override is not None
                else detect_torch_gpu_runtime()
            )
        )
        new_resolved = resolve_inference_device(
            normalized,
            fallback_to_cpu=not strict,
            runtime=runtime,
        )
        with _GLOBAL_ENGINE_LOCK, self._lock:
            prev_device = self._resolved_device.device if self._resolved_device else None
            self._device_preference = normalized
            self._fallback_to_cpu = not strict
            if gpu_runtime is not None:
                self._gpu_runtime_override = gpu_runtime
            self._resolved_device = new_resolved
            self._fallback_logged = False
            self._init_failed = False

            if self._engine is not None and self._injected_engine is None:
                with contextlib.suppress(Exception):
                    self._engine.close()
                self._engine = None

            if (
                prev_device != new_resolved.device
                or new_resolved.device != _LAST_ACTIVE_TORCH_DEVICE
            ):
                clear_melo_bert_device_caches()
                clear_torch_gpu_cache()
                _LAST_ACTIVE_TORCH_DEVICE = None
                _LAST_ACTIVE_ENGINE_ID = None

        return self.device_info()

    def is_real_model_ready(self) -> bool:
        """Return ``True`` when the unified single-Python OpenVoice V2 + MeloTTS stack is ready."""
        if self._injected_engine is not None:
            return True
        if self._init_failed:
            return False
        if not (self.vendor_dir / "voicelab" / "engine.py").is_file():
            return False
        if not _has_checkpoints(self.runtime_dir):
            return False
        deps_ok, _ = has_voicelab_python_deps(self.runtime_dir)
        if deps_ok:
            return True
        stamp = _read_ready_stamp(self.runtime_dir)
        if stamp is None or not bool(stamp.get("ready")):
            return False
        return not str(stamp.get("python_exe") or "").strip()

    def _apply_voicelab_paths(self, cfg_mod: Any, dirs: dict[str, Path]) -> None:
        cfg_mod.CHECKPOINTS_DIR = dirs["checkpoints"]
        cfg_mod.CONVERTER_DIR = dirs["checkpoints"] / "converter"
        cfg_mod.BASE_SPEAKER_SE_DIR = dirs["checkpoints"] / "base_speakers" / "ses"
        cfg_mod.VOICES_DIR = dirs["voices"]
        cfg_mod.SYNTHETIC_DIR = dirs["synthetic"]
        cfg_mod.CACHE_DIR = dirs["cache"]
        cfg_mod.EMBEDDING_CACHE_DIR = dirs["embedding_cache"]

    def _ensure_backend(
        self,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> tuple[Any, Any, Any]:
        global _LAST_ACTIVE_TORCH_DEVICE, _LAST_ACTIVE_ENGINE_ID, _AUTO_INJECTED_HF_ENDPOINT
        _raise_if_cancelled(cancel_check)
        _notify_progress(progress_callback, "正在准备语音引擎…")
        device_fields = self._progress_device_fields()
        _emit_progress_event(
            progress_event_callback,
            TTSProgressEvent(
                stage="device",
                message="正在检查语音推理设备…",
                **device_fields,
            ),
        )
        _emit_progress_event(
            progress_event_callback,
            TTSProgressEvent(
                stage="engine",
                message="正在准备语音引擎…",
                **device_fields,
            ),
        )
        with _GLOBAL_ENGINE_LOCK, self._lock:
            _raise_if_cancelled(cancel_check)
            if self._closed:
                raise _EngineClosedError("语音引擎已关闭，无法重新初始化后端")

            if self.runtime_dir is not None and self._injected_engine is None:
                current_hf_before = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
                had_hf_endpoint = bool(current_hf_before)
                dirs = _configure_voicelab_env(self.runtime_dir)
                if not had_hf_endpoint:
                    injected = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
                    if injected:
                        _AUTO_INJECTED_HF_ENDPOINT = injected
                elif (
                    _AUTO_INJECTED_HF_ENDPOINT
                    and current_hf_before != _AUTO_INJECTED_HF_ENDPOINT
                ):
                    _AUTO_INJECTED_HF_ENDPOINT = None
            else:
                dirs = None

            if (
                self._engine is not None
                and self._storage is not None
                and self._embeddings is not None
            ):
                if self._voicelab_config is not None and dirs is not None:
                    self._apply_voicelab_paths(self._voicelab_config, dirs)
                if self._injected_engine is None:
                    _LAST_ACTIVE_ENGINE_ID = id(self)
                    _LAST_ACTIVE_TORCH_DEVICE = self._resolve_device().device
                _raise_if_cancelled(cancel_check)
                _emit_progress_event(
                    progress_event_callback,
                    TTSProgressEvent(
                        stage="model_reuse",
                        message="语音引擎已就绪，正在复用已加载模型…",
                        cache_kind="model",
                        cache_hit=True,
                        **device_fields,
                    ),
                )
                return self._engine, self._storage, self._embeddings

            _raise_if_cancelled(cancel_check)
            if not (self.vendor_dir / "voicelab" / "engine.py").is_file():
                raise RuntimeError(f"Vendored voicelab not found under: {self.vendor_dir}")

            vendor_str = str(self.vendor_dir)
            if vendor_str not in sys.path:
                sys.path.insert(0, vendor_str)

            _raise_if_cancelled(cancel_check)
            refresh_voicelab_import_paths(self.runtime_dir)

            _raise_if_cancelled(cancel_check)
            from voicelab import config as vl_config  # noqa: PLC0415
            from voicelab import embeddings as vl_embeddings  # noqa: PLC0415
            from voicelab import storage as vl_storage  # noqa: PLC0415
            from voicelab.engine import OpenVoiceEngine  # noqa: PLC0415

            if dirs is not None:
                self._apply_voicelab_paths(vl_config, dirs)

            _raise_if_cancelled(cancel_check)
            resolved = self._resolve_device()
            if resolved.used_cpu_fallback and not self._fallback_logged:
                self._fallback_logged = True
                logger.warning(
                    "GPU TTS requested (%s) but unavailable (%s); falling back to CPU.",
                    resolved.requested,
                    resolved.fallback_reason,
                )

            if (
                _LAST_ACTIVE_TORCH_DEVICE is not None
                and resolved.device != _LAST_ACTIVE_TORCH_DEVICE
            ):
                logger.info(
                    "OpenVoice+Melo device transition %s -> %s; clearing MeloTTS BERT caches.",
                    _LAST_ACTIVE_TORCH_DEVICE,
                    resolved.device,
                )
                clear_melo_bert_device_caches()
                clear_torch_gpu_cache()

            self._voicelab_config = vl_config
            self._storage = vl_storage
            self._embeddings = vl_embeddings
            _raise_if_cancelled(cancel_check)
            self._engine = OpenVoiceEngine(device=resolved.device)
            _LAST_ACTIVE_TORCH_DEVICE = resolved.device
            _LAST_ACTIVE_ENGINE_ID = id(self)
            _raise_if_cancelled(cancel_check)
            _emit_progress_event(
                progress_event_callback,
                TTSProgressEvent(
                    stage="model_loaded",
                    message="语音引擎模型已初始化…",
                    cache_kind="model",
                    cache_hit=False,
                    **device_fields,
                ),
            )
            return self._engine, self._storage, self._embeddings

    def _ensure_preset_recording(
        self,
        engine: Any,
        storage_mod: Any,
        preset_id: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> str:
        _raise_if_cancelled(cancel_check)
        if preset_id in self._preset_ready_cache:
            _emit_progress_event(
                progress_event_callback,
                TTSProgressEvent(
                    stage="reference",
                    message="正在复用已缓存的参考音色特征…",
                    cache_kind="reference",
                    cache_hit=True,
                    **self._progress_device_fields(),
                ),
            )
            return preset_id

        existing = storage_mod.list_recordings(preset_id)
        if existing:
            self._preset_ready_cache.add(preset_id)
            _emit_progress_event(
                progress_event_callback,
                TTSProgressEvent(
                    stage="reference",
                    message="正在复用已缓存的参考音色特征…",
                    cache_kind="reference",
                    cache_hit=True,
                    **self._progress_device_fields(),
                ),
            )
            return preset_id

        _raise_if_cancelled(cancel_check)
        preset = get_voicemixer_preset(preset_id) or get_voicemixer_preset(
            DEFAULT_VOICEMIXER_PRESET_ID
        )
        assert preset is not None

        lang_zh = _LANGUAGE_NAMES_ZH.get(preset.language, preset.language)
        reference_message = f"正在准备{lang_zh}参考音色（首次稍慢）…"
        _notify_progress(progress_callback, reference_message)
        _emit_progress_event(
            progress_event_callback,
            TTSProgressEvent(
                stage="reference",
                message=reference_message,
                cache_kind="reference",
                cache_hit=False,
                **self._progress_device_fields(),
            ),
        )
        resolved = self._resolve_device()
        for attempt in range(2):
            _raise_if_cancelled(cancel_check)
            tmp_path: Path | None = None
            try:
                with rocm_conv_inference_context(resolved.backend):
                    _raise_if_cancelled(cancel_check)
                    model = engine._tts_model(preset.language)
                    _raise_if_cancelled(cancel_check)
                    spk2id = model.hps.data.spk2id
                    if preset.speaker not in spk2id:
                        raise ValueError(
                            f"MeloTTS {preset.language} model missing speaker {preset.speaker!r}; "
                            f"available: {sorted(spk2id.keys())}"
                        )
                    speaker_id = spk2id[preset.speaker]

                    fd, raw_tmp = tempfile.mkstemp(prefix=f"melo-{preset.id}-", suffix=".wav")
                    os.close(fd)
                    tmp_path = Path(raw_tmp)
                    logger.info(
                        "Generating built-in MeloTTS reference clip %s (%s/%s)",
                        preset.id,
                        preset.language,
                        preset.speaker,
                    )
                    model.tts_to_file(preset.preview_text, speaker_id, str(tmp_path), speed=1.0)
                    _raise_if_cancelled(cancel_check)
                _raise_if_cancelled(cancel_check)
                storage_mod.add_recording(
                    preset.id,
                    tmp_path,
                    original_filename=f"{preset.name}.wav",
                    source="preset",
                    move=True,
                )
                tmp_path = None
                break
            except _SynthesisCancelled:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                with contextlib.suppress(Exception):
                    shutil.rmtree(storage_mod.speaker_dir(preset.id), ignore_errors=True)
                if attempt == 0 and self._maybe_fallback_hf_endpoint(exc):
                    continue
                raise

        self._preset_ready_cache.add(preset.id)
        return preset.id

    @staticmethod
    def _write_pcm16_mono_wav(dest_wav: Path, samples: np.ndarray, sample_rate: int) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        if arr.size == 0:
            raise ValueError("Decoded audio contains zero samples")
        if not np.any(np.abs(arr) > 1e-6):
            raise ValueError("Decoded audio is silent")
        pcm16 = (arr * 32767.0).astype("<i2")
        with wave.open(str(dest_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())

    @staticmethod
    def _resample_linear_mono(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr or samples.size == 0:
            return samples
        out_len = max(1, int(round(samples.size * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)

    @staticmethod
    def _normalize_pyav_audio_frame(out_frame: Any, *, is_stereo: bool) -> np.ndarray:
        """Normalize a PyAV resampled audio frame (planar or packed, any length) to float32."""
        raw = np.asarray(out_frame.to_ndarray())
        if raw.size == 0:
            return np.zeros((0, 2) if is_stereo else (0,), dtype=np.float32)
        if np.issubdtype(raw.dtype, np.signedinteger):
            scale = float(abs(np.iinfo(raw.dtype).min))
            arr = raw.astype(np.float32) / scale
        elif np.issubdtype(raw.dtype, np.unsignedinteger):
            half = float(np.iinfo(raw.dtype).max + 1) / 2.0
            arr = (raw.astype(np.float32) - half) / half
        else:
            arr = raw.astype(np.float32, copy=False)

        if not is_stereo:
            return arr.reshape(-1)

        fmt = getattr(out_frame, "format", None)
        is_planar = bool(getattr(fmt, "is_planar", False)) if fmt is not None else None
        if arr.ndim == 2:
            if is_planar is True:
                if arr.shape[0] >= 2:
                    return np.ascontiguousarray(arr[:2, :].T, dtype=np.float32)
                ch = arr[0]
                return np.stack([ch, ch], axis=1).astype(np.float32, copy=False)
            if is_planar is False:
                if arr.shape[0] == 1:
                    flat = arr.reshape(-1)
                    n_pairs = flat.size // 2
                    return flat[: n_pairs * 2].reshape(n_pairs, 2)
                if arr.shape[1] == 2:
                    return np.ascontiguousarray(arr, dtype=np.float32)
            if arr.shape[0] == 1:
                flat = arr.reshape(-1)
                n_pairs = flat.size // 2
                return flat[: n_pairs * 2].reshape(n_pairs, 2)
            if arr.shape[0] == 2 and arr.shape[1] != 2:
                return np.ascontiguousarray(arr.T, dtype=np.float32)
            if arr.shape[1] == 2:
                return np.ascontiguousarray(arr, dtype=np.float32)
            if arr.shape[0] > 2:
                return np.ascontiguousarray(arr[:2, :].T, dtype=np.float32)
        flat = arr.reshape(-1)
        n_pairs = flat.size // 2
        if n_pairs == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return flat[: n_pairs * 2].reshape(n_pairs, 2)

    @staticmethod
    def _is_uncompressed_mono_pcm_wav(path: Path) -> bool:
        """Return True only for a real mono uncompressed PCM RIFF/WAVE file."""
        try:
            with path.open("rb") as fh:
                hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] not in (b"RIFF", b"RF64") or hdr[8:12] != b"WAVE":
                return False
            with wave.open(str(path), "rb") as wf:
                return (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() in (1, 2, 3, 4)
                    and wf.getframerate() > 0
                    and wf.getnframes() > 0
                )
        except Exception:
            return False

    @classmethod
    def _transcode_audio_to_wav(
        cls,
        source_path: Path,
        dest_wav: Path,
        target_sr: int = 24000,
    ) -> Path:
        """Decode non-WAV / pseudo-WAV / stereo reference audio to mono 24 kHz PCM .wav."""
        errors: list[str] = []

        # 1. PyAV (handles .m4a/AAC/MP3/OGG/FLAC/WebM and AAC-in-.wav without ffmpeg.exe)
        try:
            import av  # noqa: PLC0415

            from openvts_live.tts.reference_import import stereo_to_mono_safe

            with av.open(str(source_path)) as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise ValueError("No audio stream found")
                stream = audio_streams[0]
                stream_channels = int(
                    getattr(stream, "channels", 0)
                    or getattr(getattr(stream, "codec_context", None), "channels", 0)
                    or 0
                )
                resampler: Any = None
                use_stereo = False
                chunks: list[np.ndarray] = []

                def _collect_pyav(frames_out: Any, stereo_flag: bool) -> None:
                    if frames_out is None:
                        return
                    if not isinstance(frames_out, (list, tuple)):
                        frames_out = [frames_out]
                    for out_frame in frames_out:
                        norm = cls._normalize_pyav_audio_frame(
                            out_frame, is_stereo=stereo_flag
                        )
                        if norm.size:
                            chunks.append(norm)

                for frame in container.decode(stream):
                    if resampler is None:
                        frame_channels = int(
                            getattr(getattr(frame, "layout", None), "nb_channels", 0)
                            or stream_channels
                            or 1
                        )
                        use_stereo = frame_channels >= 2
                        resampler = av.audio.resampler.AudioResampler(
                            format="fltp",
                            layout="stereo" if use_stereo else "mono",
                            rate=target_sr,
                        )
                    _collect_pyav(resampler.resample(frame), use_stereo)
                if resampler is not None:
                    _collect_pyav(resampler.resample(None), use_stereo)
                if not chunks:
                    raise ValueError("PyAV decoded zero audio frames")
                combined = np.concatenate(chunks, axis=0)
                mono = stereo_to_mono_safe(combined, target_sr)
                if mono.size == 0:
                    raise ValueError("PyAV decoded zero audio frames")
                if float(np.max(np.abs(mono))) < 1e-7:
                    raise ValueError("PyAV decoded silent audio")
                cls._write_pcm16_mono_wav(dest_wav, mono, target_sr)
                return dest_wav
        except Exception as exc:
            errors.append(f"av: {describe_exception(exc)}")

        # 2. soundfile
        try:
            import soundfile as sf  # noqa: PLC0415

            from openvts_live.tts.reference_import import (
                _resample_antialiased_mono,
                stereo_to_mono_safe,
            )

            data, sr = sf.read(str(source_path), dtype="float32", always_2d=False)
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 2:
                arr = stereo_to_mono_safe(arr, int(sr))
            arr = _resample_antialiased_mono(arr, int(sr), target_sr)
            cls._write_pcm16_mono_wav(dest_wav, arr, target_sr)
            return dest_wav
        except Exception as exc:
            errors.append(f"soundfile: {describe_exception(exc)}")

        # 3. torchaudio
        try:
            import torchaudio  # noqa: PLC0415

            from openvts_live.tts.reference_import import stereo_to_mono_safe

            wav_tensor, sr = torchaudio.load(str(source_path))
            if int(sr) != target_sr:
                wav_tensor = torchaudio.functional.resample(wav_tensor, int(sr), target_sr)
            arr_np = wav_tensor.detach().cpu().numpy().astype(np.float32)
            if arr_np.ndim == 2:
                arr = stereo_to_mono_safe(arr_np.T, target_sr)
            else:
                arr = arr_np.reshape(-1)
            cls._write_pcm16_mono_wav(dest_wav, arr, target_sr)
            return dest_wav
        except Exception as exc:
            errors.append(f"torchaudio: {describe_exception(exc)}")

        # 4. librosa
        try:
            import librosa  # noqa: PLC0415

            arr, _sr = librosa.load(str(source_path), sr=target_sr, mono=True)
            cls._write_pcm16_mono_wav(dest_wav, np.asarray(arr, dtype=np.float32), target_sr)
            return dest_wav
        except Exception as exc:
            errors.append(f"librosa: {describe_exception(exc)}")

        with contextlib.suppress(OSError):
            dest_wav.unlink(missing_ok=True)
        detail = "; ".join(errors)
        from openvts_live.storage import audio_decoder as audio_decoder_mod

        decoder_status = audio_decoder_mod.probe_audio_decoder()
        if not decoder_status.ready:
            probe_detail = (
                f"decoder: {decoder_status.error}" if decoder_status.error else ""
            )
            technical = "; ".join(part for part in (detail, probe_detail) if part)
            raise audio_decoder_mod.AudioDecoderUnavailableError(
                suffix=source_path.suffix,
                source_name=source_path.name,
                technical_detail=technical,
                decoder_error=decoder_status.error,
            )
        raise audio_decoder_mod.AudioFileDecodeError(
            suffix=source_path.suffix,
            source_name=source_path.name,
            technical_detail=detail,
        )

    @staticmethod
    def _is_valid_transcoded_wav(path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size <= 44:
                return False
            with wave.open(str(path), "rb") as wf:
                return (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() == 2
                    and wf.getframerate() == 24000
                    and wf.getnframes() > 0
                )
        except Exception:
            return False

    @classmethod
    def _cached_recordings_valid(
        cls,
        recordings: list[Path] | tuple[Path, ...] | list[Any],
        *,
        transcoded_required: bool,
    ) -> bool:
        if not recordings:
            return False
        if not transcoded_required:
            return True
        return all(
            Path(rec).suffix.lower() == ".wav" and cls._is_valid_transcoded_wav(Path(rec))
            for rec in recordings
        )

    @staticmethod
    def _remove_cached_recordings(
        storage_mod: Any,
        speaker_id: str,
        recordings: list[Any],
    ) -> None:
        remove_fn = getattr(storage_mod, "remove_recording", None)
        for rec in recordings:
            path = Path(rec)
            if callable(remove_fn):
                try:
                    remove_fn(speaker_id, path.name)
                    continue
                except Exception:
                    pass
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                path.with_suffix(path.suffix + ".json").unlink(missing_ok=True)

    def _file_reference_is_cached(self, storage_mod: Any, file_path: Path) -> bool:
        try:
            checksum = _sha256_file(file_path)
            speaker_id = f"f_{checksum[:12]}"
            recordings = list(storage_mod.list_recordings(speaker_id) or ())
            if not self._cached_recordings_valid(
                recordings,
                transcoded_required=not self._is_uncompressed_mono_pcm_wav(file_path),
            ):
                return False
            cfg = self._voicelab_config
            embedding_dir = getattr(cfg, "EMBEDDING_CACHE_DIR", None) if cfg is not None else None
            if embedding_dir is None:
                return False
            # voicelab.embeddings caches by the first 16 hex chars of the
            # *stored* recording (which is the transcoded WAV for M4A/MP3).
            cache_dir = Path(embedding_dir) / speaker_id
            return any(
                (cache_dir / f"{_sha256_file(Path(rec))[:16]}.pt").is_file()
                for rec in recordings
            )
        except Exception:
            return False

    def _register_file_recording(self, storage_mod: Any, file_path: Path) -> str:
        if not file_path.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {file_path}")
        checksum = _sha256_file(file_path)
        transcoded_required = not self._is_uncompressed_mono_pcm_wav(file_path)
        cached = self._file_sha_to_speaker.get(checksum)
        if cached:
            cached_recordings = list(storage_mod.list_recordings(cached) or ())
            if self._cached_recordings_valid(
                cached_recordings,
                transcoded_required=transcoded_required,
            ):
                return cached
            if cached_recordings:
                self._remove_cached_recordings(storage_mod, cached, cached_recordings)

        speaker_id = f"f_{checksum[:12]}"
        existing = list(storage_mod.list_recordings(speaker_id) or ())
        if existing and not self._cached_recordings_valid(
            existing,
            transcoded_required=transcoded_required,
        ):
            # Older builds copied raw M4A/MP3 files into voices/f_<hash>/;
            # later builds skip transcoding when a recording exists. Replace
            # that stale raw file so OpenVoice never receives undecoded M4A.
            self._remove_cached_recordings(storage_mod, speaker_id, existing)
            existing = list(storage_mod.list_recordings(speaker_id) or ())
            if existing:
                raise RuntimeError(
                    "检测到旧版缓存中的原始参考音频，但无法清理旧缓存；"
                    "请关闭占用该文件的程序后重试，或在设置中重新检查 / 修复语音组件。"
                )
        if not existing:
            if transcoded_required:
                tmp_dir = Path(tempfile.mkdtemp(prefix="openvts-transcode-"))
                try:
                    transcoded = tmp_dir / f"{file_path.stem}.wav"
                    self._transcode_audio_to_wav(file_path, transcoded, target_sr=24000)
                    storage_mod.add_recording(
                        speaker_id,
                        transcoded,
                        original_filename=f"{file_path.stem}.wav",
                        source="upload",
                        move=True,
                    )
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                storage_mod.add_recording(
                    speaker_id,
                    file_path,
                    original_filename=file_path.name,
                    source="upload",
                    move=False,
                )
        self._file_sha_to_speaker[checksum] = speaker_id
        return speaker_id

    def _resolve_mix_entries(
        self,
        engine: Any,
        storage_mod: Any,
        embeddings_mod: Any,
        voice_profile: Any | None,
        voice_id: str | None,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> list[Any]:
        _raise_if_cancelled(cancel_check)
        weighted: dict[str, float] = {}

        if voice_profile is not None:
            tracks = list(getattr(voice_profile, "tracks", None) or ())
            for track in tracks:
                _raise_if_cancelled(cancel_check)
                raw_weight = float(getattr(track, "weight", 0.0))
                if raw_weight <= 0.0:
                    continue
                src_type = str(getattr(track, "source_type", "")).lower()
                if src_type in ("files", "voicetracksourcetype.files"):
                    file_paths = [p for p in (getattr(track, "file_paths", None) or ()) if p]
                    valid_paths = [Path(p) for p in file_paths if Path(p).is_file()]
                    if file_paths and not valid_paths:
                        missing_str = ", ".join(str(p) for p in file_paths)
                        raise FileNotFoundError(
                            f"参考音色文件不存在或无法读取：{missing_str}"
                        )
                    if not valid_paths:
                        continue
                    per_file_w = raw_weight / float(len(valid_paths))
                    for fp in valid_paths:
                        _raise_if_cancelled(cancel_check)
                        reference_cached = self._file_reference_is_cached(storage_mod, fp)
                        sid = self._register_file_recording(storage_mod, fp)
                        _raise_if_cancelled(cancel_check)
                        _emit_progress_event(
                            progress_event_callback,
                            TTSProgressEvent(
                                stage="reference",
                                message=(
                                    "正在复用已缓存的参考音色特征…"
                                    if reference_cached
                                    else "正在提取参考音色特征（首次可能较慢）…"
                                ),
                                cache_kind="reference",
                                cache_hit=reference_cached,
                                **self._progress_device_fields(),
                            ),
                        )
                        weighted[sid] = weighted.get(sid, 0.0) + per_file_w
                elif src_type in ("builtin", "voicetracksourcetype.builtin"):
                    _raise_if_cancelled(cancel_check)
                    preset_id = resolve_legacy_voice_id(getattr(track, "voice_id", None))
                    sid = _call_with_optional_controls(
                        self._ensure_preset_recording,
                        engine,
                        storage_mod,
                        preset_id,
                        cancel_check=cancel_check,
                        progress_callback=progress_callback,
                        progress_event_callback=progress_event_callback,
                    )
                    _raise_if_cancelled(cancel_check)
                    weighted[sid] = weighted.get(sid, 0.0) + raw_weight

        if not weighted:
            _raise_if_cancelled(cancel_check)
            preset_id = resolve_legacy_voice_id(voice_id or DEFAULT_VOICEMIXER_PRESET_ID)
            sid = _call_with_optional_controls(
                self._ensure_preset_recording,
                engine,
                storage_mod,
                preset_id,
                cancel_check=cancel_check,
                progress_callback=progress_callback,
                progress_event_callback=progress_event_callback,
            )
            _raise_if_cancelled(cancel_check)
            weighted[sid] = 1.0

        ordered = sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ordered) > MAX_MIX_SOURCES:
            logger.warning(
                "Voice mix has %d sources; truncating to top %d by weight.",
                len(ordered),
                MAX_MIX_SOURCES,
            )
            ordered = ordered[:MAX_MIX_SOURCES]

        total = sum(w for _, w in ordered)
        mix_cls = embeddings_mod.MixEntry
        return [
            mix_cls(speaker=sid, weight=round(w / total, 6))
            for sid, w in sorted(ordered, key=lambda kv: kv[0])
        ]

    def _fallback_result(
        self,
        text: str,
        voice_id: str,
        reason: str = NOT_READY_MESSAGE,
    ) -> SynthesizedAudio:
        return SynthesizedAudio(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=self.default_sample_rate,
            duration_sec=0.0,
            voice_id=voice_id,
            text=text,
            engine_name=ENGINE_NAME_FALLBACK,
            blend_applied=False,
            blend_fallback_reason="",
            synthesis_mode_detail=reason,
        )

    def _cancelled_result(self, text: str, voice_id: str) -> SynthesizedAudio:
        return _CancelledSynthesizedAudio(
            text=text,
            voice_id=voice_id,
            sample_rate=self.default_sample_rate,
        )

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """OpenVoice V2 + MeloTTS never renders emotion natively; use rich-text DSP."""
        _ = (voice_profile, voice_id)
        return False

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """OpenVoice V2 + MeloTTS never renders speaking styles natively; use DSP."""
        _ = (style, voice_profile, voice_id)
        return False

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> SynthesizedAudio:
        """Synthesize ``text`` directly in-process with ``OpenVoice V2 + MeloTTS``.

        ``emotion`` is accepted to preserve the unified multi-tier TTS contract
        for future ``medium`` / ``high`` engines; the low-tier OpenVoice V2 +
        MeloTTS backend ignores it gracefully.
        """
        _ = emotion
        resolved_voice_id = (
            str(getattr(voice_profile, "id", "") or "")
            if voice_profile is not None
            else resolve_legacy_voice_id(voice_id)
        )
        if _cancel_requested(cancel_check):
            return self._cancelled_result(text or "", resolved_voice_id)
        chunks = split_text_for_voicemixer(text, MAX_TEXT_CHARS)
        if not chunks:
            engine_name = (
                ENGINE_NAME_OPENVOICE_MELO if self.is_real_model_ready() else ENGINE_NAME_FALLBACK
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.default_sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=text or "",
                engine_name=engine_name,
            )

        if not self.is_real_model_ready():
            return self._fallback_result(text, resolved_voice_id, NOT_READY_MESSAGE)

        effective_speed = _clamp_speed(float(speed) * self.speed_multiplier)
        device_fields = self._progress_device_fields()
        device_warning = str(device_fields.get("warning") or "")
        _emit_progress_event(
            progress_event_callback,
            TTSProgressEvent(
                stage="device",
                message="正在检查语音推理设备…",
                **device_fields,
            ),
        )

        def _on_queue_wait() -> None:
            queue_message = "正在等待前一次语音合成完成…"
            _notify_progress(progress_callback, queue_message)
            _emit_progress_event(
                progress_event_callback,
                TTSProgressEvent(
                    stage="queue",
                    message=queue_message,
                    **device_fields,
                ),
            )

        lock_cm = acquire_locks_cancellable(
            [_GLOBAL_ENGINE_LOCK, self._lock],
            cancel_check=cancel_check,
            timeout_sec=self.queue_timeout_sec,
            on_wait=_on_queue_wait,
        )
        try:
            lock_cm.__enter__()
        except PreviewQueueCancelled:
            return self._cancelled_result(text or "", resolved_voice_id)
        except PreviewQueueTimeout:
            wait_message = f"等待前一次语音合成超时（{self.queue_timeout_sec:g} 秒），请稍后重试。"
            logger.warning(
                "OpenVoice+Melo queue timeout budget_s=%g requested_device=%s",
                self.queue_timeout_sec,
                device_fields.get("requested_device"),
            )
            _emit_progress_event(
                progress_event_callback,
                TTSProgressEvent(stage="queue", message=wait_message, **device_fields),
            )
            return self._fallback_result(text, resolved_voice_id, wait_message)

        result_cache_flags: list[bool] = []
        try:
            try:
                _raise_if_cancelled(cancel_check)
                if self._closed:
                    return self._fallback_result(
                        text,
                        resolved_voice_id,
                        "语音引擎已关闭，本次合成已取消",
                    )
                resolved = self._resolve_device()
                for attempt in range(2):
                    try:
                        _raise_if_cancelled(cancel_check)
                        with rocm_conv_inference_context(resolved.backend):
                            engine, storage_mod, embeddings_mod = _call_with_optional_controls(
                                self._ensure_backend,
                                cancel_check=cancel_check,
                                progress_callback=progress_callback,
                                progress_event_callback=progress_event_callback,
                            )
                            _raise_if_cancelled(cancel_check)
                            mix_entries = _call_with_optional_controls(
                                self._resolve_mix_entries,
                                engine,
                                storage_mod,
                                embeddings_mod,
                                voice_profile,
                                voice_id,
                                cancel_check=cancel_check,
                                progress_callback=progress_callback,
                                progress_event_callback=progress_event_callback,
                            )
                            _raise_if_cancelled(cancel_check)
                            blend_applied = len(mix_entries) > 1
                            audio_parts: list[np.ndarray] = []
                            sample_rate = self.default_sample_rate
                            base_speaker_key = _BASE_SPEAKER_BY_LANGUAGE.get(
                                self.language, self.language
                            )
                            for chunk in chunks:
                                _raise_if_cancelled(cancel_check)
                                _notify_progress(progress_callback, "正在合成试听音频…")
                                _emit_progress_event(
                                    progress_event_callback,
                                    TTSProgressEvent(
                                        stage="synthesis",
                                        message="正在合成试听音频…",
                                        **device_fields,
                                    ),
                                )
                                result = engine.synthesize(
                                    chunk,
                                    mix_entries,
                                    language=self.language,
                                    speed=effective_speed,
                                    tau=self.tau,
                                    base_speaker_key=base_speaker_key,
                                    backend="melo",
                                    postprocess=self.postprocess_options,
                                )
                                cached_flag = getattr(result, "cached", None)
                                if cached_flag is not None:
                                    result_cache_flags.append(bool(cached_flag))
                                    _emit_progress_event(
                                        progress_event_callback,
                                        TTSProgressEvent(
                                            stage="synthesis",
                                            message=(
                                                "已复用合成缓存，正在读取试听音频…"
                                                if cached_flag
                                                else ""
                                            ),
                                            cache_kind="result",
                                            cache_hit=bool(cached_flag),
                                            **device_fields,
                                        ),
                                    )
                                part, sr = _read_wav_file(Path(result.item.audio_path))
                                sample_rate = sr
                                if part.size > 0:
                                    audio_parts.append(part)

                            _raise_if_cancelled(cancel_check)
                            samples = (
                                np.concatenate(audio_parts)
                                if audio_parts
                                else np.zeros(0, dtype=np.float32)
                            )
                        break
                    except _SynthesisCancelled:
                        return self._cancelled_result(text or "", resolved_voice_id)
                    except _EngineClosedError:
                        return self._fallback_result(
                            text,
                            resolved_voice_id,
                            "语音引擎已关闭，本次合成已取消",
                        )
                    except ModuleNotFoundError as exc:
                        logger.warning(
                            "In-process OpenVoice+Melo missing module: %s", exc
                        )
                        return self._fallback_result(
                            text,
                            resolved_voice_id,
                            (
                                f"语音运行环境缺少组件（{exc}），"
                                "请到「设置 → 声音与弹幕」点击「重新检查 / 修复」，"
                                "或在安装完成后重启软件再试。"
                            ),
                        )
                    except Exception as exc:
                        if attempt == 0 and self._maybe_fallback_hf_endpoint(exc):
                            continue
                        detail = describe_exception(exc)
                        technical = str(getattr(exc, "technical_detail", "") or "").strip()
                        log_detail = f"{detail} | {technical}" if technical else detail
                        logger.warning(
                            "In-process OpenVoice+Melo synthesis failed error_type=%s detail=%s",
                            type(exc).__name__,
                            log_detail,
                        )
                        display_detail = str(getattr(exc, "user_message", "") or detail)
                        return self._fallback_result(
                            text,
                            resolved_voice_id,
                            f"语音引擎合成失败：{display_detail}",
                        )
            except _SynthesisCancelled:
                return self._cancelled_result(text or "", resolved_voice_id)
        finally:
            lock_cm.__exit__(None, None, None)

        if _cancel_requested(cancel_check):
            return self._cancelled_result(text or "", resolved_voice_id)
        if samples.size > 0 and abs(float(pitch_shift)) >= 1e-3:
            samples = shift_pitch_formant_preserving(samples, sample_rate, float(pitch_shift))
            if any(self.postprocess_options.values()):
                samples, _stats = postprocess_audio(samples, sample_rate, self.postprocess_options)
            if _cancel_requested(cancel_check):
                return self._cancelled_result(text or "", resolved_voice_id)

        samples = np.ascontiguousarray(
            np.clip(np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0),
            dtype=np.float32,
        )
        duration_sec = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
        resolved = self._resolve_device()
        if resolved.backend != "cpu":
            backend_label = format_gpu_backend_label(resolved.backend, resolved.vendor)
            device_tag = (
                f"{backend_label} · {resolved.gpu_name}" if resolved.gpu_name else backend_label
            )
        elif resolved.used_cpu_fallback:
            device_tag = "CPU 回退"
        else:
            device_tag = "CPU"
        mode_detail = (
            f"OpenVoice V2 + MeloTTS（{self.language}，{device_tag}，{len(mix_entries)} 轨融合）"
            if blend_applied
            else f"OpenVoice V2 + MeloTTS（{self.language}，{device_tag}）"
        )
        if device_warning:
            mode_detail = f"{mode_detail}；⚠ {device_warning}"
        result_cache_hit = all(result_cache_flags) if result_cache_flags else None
        return SynthesizedAudio(
            samples=samples,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            voice_id=resolved_voice_id,
            text=text,
            engine_name=ENGINE_NAME_OPENVOICE_MELO,
            blend_applied=blend_applied,
            blend_fallback_reason="",
            synthesis_mode_detail=mode_detail,
            backend=resolved.backend,
            device=resolved.device,
            device_name=resolved.gpu_name or "",
            cache_hit=result_cache_hit,
            warnings=(device_warning,) if device_warning else (),
        )

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> SynthesizedAudio:
        """Non-blocking wrapper around ``synthesize`` using ``asyncio.to_thread``."""
        return await asyncio.to_thread(
            self.synthesize,
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            emotion=emotion,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
        )

    def set_language(self, language: str) -> str:
        """Switch the active output language (``ZH`` / ``EN`` / ``JP``) on this shared engine."""
        normalized = _normalize_language(language)
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self.language = normalized
        return normalized

    def set_postprocess_options(self, options: Mapping[str, Any] | None) -> dict[str, bool]:
        """Update the 5-stage post-processing switch map cleanly."""
        normalized = normalize_postprocess_options(options)
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self.postprocess_options = normalized
        return dict(normalized)

    def reload(self) -> bool:
        """Clear cached speaker registrations and re-initialize engine on next call."""
        global _LAST_ACTIVE_TORCH_DEVICE, _LAST_ACTIVE_ENGINE_ID
        invalidate_gpu_runtime_cache()
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self._closed = False
            self._preset_ready_cache.clear()
            self._file_sha_to_speaker.clear()
            self._init_failed = False
            self._resolved_device = None
            self._fallback_logged = False
            is_active_owner = id(self) == _LAST_ACTIVE_ENGINE_ID
            if self._engine is not None and self._injected_engine is None:
                with contextlib.suppress(Exception):
                    self._engine.close()
                self._engine = None
            clear_melo_bert_device_caches()
            clear_torch_gpu_cache()
            if is_active_owner or _LAST_ACTIVE_ENGINE_ID is None:
                _LAST_ACTIVE_TORCH_DEVICE = None
                _LAST_ACTIVE_ENGINE_ID = None
        return self.is_real_model_ready()

    def close(self) -> None:
        """Release underlying engine resources, MeloTTS BERT caches, and GPU memory cleanly."""
        global _LAST_ACTIVE_TORCH_DEVICE, _LAST_ACTIVE_ENGINE_ID
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self._closed = True
            self._preset_ready_cache.clear()
            self._file_sha_to_speaker.clear()
            had_real_engine = self._engine is not None and self._injected_engine is None
            is_active_owner = id(self) == _LAST_ACTIVE_ENGINE_ID
            if had_real_engine:
                eng = self._engine
                self._engine = None
                if is_active_owner:
                    with contextlib.suppress(Exception):
                        eng.close()  # type: ignore[union-attr]
                    clear_melo_bert_device_caches()
                    clear_torch_gpu_cache()
                    _LAST_ACTIVE_TORCH_DEVICE = None
                    _LAST_ACTIVE_ENGINE_ID = None
                else:
                    # Stale background close: release only this engine's own model references
                    # without clobbering a newer active engine's BERT cache or device state.
                    with contextlib.suppress(Exception):
                        qwen = getattr(eng, "_qwen_worker", None)
                        if qwen is not None:
                            qwen.close()
                            eng._qwen_worker = None
                        if hasattr(eng, "_converter"):
                            eng._converter = None
                        tts_models = getattr(eng, "_tts_models", None)
                        if isinstance(tts_models, dict):
                            tts_models.clear()
            elif is_active_owner:
                _LAST_ACTIVE_TORCH_DEVICE = None
                _LAST_ACTIVE_ENGINE_ID = None


__all__ = [
    "DEFAULT_TAU",
    "ENGINE_NAME_OPENVOICE_MELO",
    "MAX_MIX_SOURCES",
    "MAX_TEXT_CHARS",
    "NOT_READY_MESSAGE",
    "OpenVoiceMixerTTSEngine",
    "READY_STAMP_FILENAME",
    "SUPPORTED_LANGUAGES",
    "clear_melo_bert_device_caches",
    "split_text_for_voicemixer",
]
