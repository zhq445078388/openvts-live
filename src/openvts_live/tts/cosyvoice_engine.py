"""In-process CosyVoice2-0.5B + OpenVoice V2 bridge TTS engine (`high` tier).

Coexists with OpenVoice V2 + MeloTTS inside OpenVTS-Live's unified Python 3.11
interpreter (no second Python runtime, no sidecar HTTP server). Applies
non-destructive in-memory shims for ``torchaudio >= 2.9`` ``load_wav`` and
``onnxruntime`` provider/thread policy so upstream CosyVoice sources stay untouched.

AMD ROCm notes:
- Wraps model loading and inference in ``rocm_conv_inference_context("rocm")``
  (MIOpen OFF -> ~1.5x-2.8x speedup on RDNA4 ``gfx1201``).
- Shares one process-global CUDA/ROCm stream across reloads to eliminate
  per-model ``~76 MB/cycle`` GEMM workspace retention.
- Auto-enables ``fp16=True`` on CUDA/ROCm (always ``False`` on CPU) with gentle
  peak protection (scaling peaks > 0.95) to prevent FP16 high-intensity clipping.
- DirectML (``privateuseone:*``) is not supported by CosyVoice2 and falls back
  safely to CPU with a clear warning.
- Caches speaker-only tensors separately from prompt text so ``instruct2``
  reuses extracted acoustic prompts (~0.5 ms hit vs ~375 ms miss) while
  tokenizing the fresh emotion instruction on every utterance.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_VOICEMIXER_PRESET_ID,
    resolve_legacy_voice_id,
)
from openvts_live.tts.cosyvoice_prosody import (
    DEFAULT_EMOTION_INTENSITY,
    build_cosyvoice_instruction,
    clamp_cosyvoice_speed,
    clamp_emotion_intensity,
    normalize_cosyvoice_emotion,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SynthesizedAudio,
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
    get_shared_cuda_stream_context,
    invalidate_gpu_runtime_cache,
    normalize_device_preference,
    resolve_inference_device,
    rocm_conv_inference_context,
    torch_cuda_device_context,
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
from openvts_live.tts.engine import (
    SUPPORTED_TTS_LANGUAGES as SUPPORTED_LANGUAGES,
    UNSUPPORTED_JP_TTS_MESSAGE,
    is_unsupported_jp_language,
    normalize_tts_language,
)

logger = logging.getLogger(__name__)

ENGINE_NAME_COSYVOICE2 = "cosyvoice2-0.5b"
DEFAULT_PROMPT_TEXT = (
    "你好，这是一段用于音色参考的清晰中文朗读，希望我们今天也能轻松愉快地聊聊天。"
)
DEFAULT_PROMPT_TEXT_EN = (
    "Hello, this is a clear English voice reference sample for natural conversation today."
)
DEFAULT_PRESET_BY_LANG: dict[str, str] = {
    "ZH": DEFAULT_VOICEMIXER_PRESET_ID,
    "EN": "melo_en_EN-Default",
}
COSYVOICE_SAMPLE_RATE = 24000
COSYVOICE_CHUNK_SILENCE_SEC = 0.08
COSYVOICE_MAX_REF_DURATION_SEC = 30.0
COSYVOICE_TRIM_REF_DURATION_SEC = 28.0
FP16_PEAK_CEILING = 0.95
COSYVOICE_ENV_SRC_DIR = "OPENVTS_COSYVOICE_SRC_DIR"
COSYVOICE_ENV_MODEL_DIR = "OPENVTS_COSYVOICE_MODEL_DIR"
COSYVOICE_ENV_WETEXT_DIR = "OPENVTS_WETEXT_DIR"
COSYVOICE_ENV_FP16 = "OPENVTS_COSYVOICE_FP16"
MISSING_COSYVOICE_MESSAGE = (
    "高档语音引擎（CosyVoice2-0.5B）源码或模型尚未安装，已回退到 OpenVoice V2"
)
_MAX_INIT_RETRIES = 3
_INIT_RETRY_COOLDOWN_SEC = 5.0
_MIN_PITCH_SHIFT = -6.0
_MAX_PITCH_SHIFT = 6.0

# Complete readiness requirements checked by both CosyVoiceTTSEngine and model_downloader.
COSYVOICE_REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "cosyvoice2.yaml",
    "llm.pt",
    "flow.pt",
    "hift.pt",
    "campplus.onnx",
    "speech_tokenizer_v2.onnx",
)
COSYVOICE_REQUIRED_MODEL_DIRS: tuple[str, ...] = ("CosyVoice-BlankEN",)
COSYVOICE_MATCHA_MARKER_REL = Path("third_party") / "Matcha-TTS" / "matcha" / "utils" / "utils.py"

# Speaker-only tensor keys reused across both zero_shot and instruct2 (excludes prompt_text*).
SPEAKER_ONLY_KEYS: tuple[str, ...] = (
    "flow_prompt_speech_token",
    "flow_prompt_speech_token_len",
    "prompt_speech_feat",
    "prompt_speech_feat_len",
    "llm_embedding",
    "flow_embedding",
)

_PUNCT_ONLY_RE = re.compile(r"^\s*$", re.UNICODE)
_COSYVOICE_NATIVE_PARALINGUISTIC_TOKENS: dict[str, str] = {
    "laugh": "[laughter]",
    "chuckle": "[laughter]",
    "inhale": "[breath]",
}
_COSYVOICE_SPECIAL_TOKEN_RE = re.compile(
    r"\[(?:laughter|breath|quick_breath|sigh|cough|noise|clucking|accent|hissing|vocalized-noise|lipsmack|mn)\]|"
    r"</?(?:laughter|strong)>",
    re.IGNORECASE,
)


def _strip_cosyvoice_special_tokens(text: str) -> str:
    """Strip CosyVoice2-only inline tokens before forwarding text to fallback engines."""
    if not text or ("[" not in text and "<" not in text):
        return text
    return _COSYVOICE_SPECIAL_TOKEN_RE.sub("", text).strip()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_only_punctuation(text: str) -> bool:
    """Return ``True`` if ``text`` has no alphanumeric / CJK / kana word characters."""
    if not text or _PUNCT_ONLY_RE.match(text):
        return True
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            return False
    return True


def _clamp_pitch_shift(value: float | int | None) -> float:
    if value is None:
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return max(_MIN_PITCH_SHIFT, min(_MAX_PITCH_SHIFT, num))


def _default_onnx_intra_op_threads() -> int:
    cpu_n = os.cpu_count() or 4
    return min(8, max(4, cpu_n // 2))


def _parse_optional_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def _discover_cosyvoice_paths(
    runtime_dir: Path | None,
    *,
    src_dir: Path | str | None = None,
    model_dir: Path | str | None = None,
    wetext_dir: Path | str | None = None,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Resolve ``(src_dir, model_dir, wetext_dir, refs_dir)`` honoring env overrides."""
    env_src = os.environ.get(COSYVOICE_ENV_SRC_DIR, "").strip()
    env_model = os.environ.get(COSYVOICE_ENV_MODEL_DIR, "").strip()
    env_wetext = os.environ.get(COSYVOICE_ENV_WETEXT_DIR, "").strip()

    resolved_src = (
        Path(src_dir).expanduser().resolve()
        if src_dir
        else (
            Path(env_src).expanduser().resolve()
            if env_src
            else (runtime_dir / "src" / "CosyVoice" if runtime_dir else None)
        )
    )
    resolved_model = (
        Path(model_dir).expanduser().resolve()
        if model_dir
        else (
            Path(env_model).expanduser().resolve()
            if env_model
            else (runtime_dir / "models" / "CosyVoice2-0.5B" if runtime_dir else None)
        )
    )
    resolved_wetext = (
        Path(wetext_dir).expanduser().resolve()
        if wetext_dir
        else (
            Path(env_wetext).expanduser().resolve()
            if env_wetext
            else (runtime_dir / "models" / "wetext" if runtime_dir else None)
        )
    )
    resolved_refs = (runtime_dir / "cosyvoice_refs") if runtime_dir else None
    return resolved_src, resolved_model, resolved_wetext, resolved_refs


def is_cosyvoice_source_ready(src_dir: Path | None) -> bool:
    """Return ``True`` when CosyVoice2 Python source tree and Matcha-TTS marker exist."""
    if src_dir is None:
        return False
    return (src_dir / "cosyvoice" / "cli" / "cosyvoice.py").is_file() and (
        src_dir / COSYVOICE_MATCHA_MARKER_REL
    ).is_file()


def is_cosyvoice_model_ready(model_dir: Path | None) -> bool:
    """Return ``True`` when all essential CosyVoice2-0.5B weights, ONNX, and dirs exist."""
    if model_dir is None or not model_dir.is_dir():
        return False
    files_ok = all((model_dir / fname).is_file() for fname in COSYVOICE_REQUIRED_MODEL_FILES)
    dirs_ok = all((model_dir / dname).is_dir() for dname in COSYVOICE_REQUIRED_MODEL_DIRS)
    return files_ok and dirs_ok


def is_cosyvoice_runtime_ready(runtime_dir: Path | str | None) -> tuple[bool, bool, bool]:
    """Return ``(ready, source_ready, model_ready)`` using the shared completeness check."""
    root = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
    src_dir, model_dir, _wt_dir, _refs_dir = _discover_cosyvoice_paths(root)
    src_ok = is_cosyvoice_source_ready(src_dir)
    model_ok = is_cosyvoice_model_ready(model_dir)
    return (src_ok and model_ok), src_ok, model_ok


def _find_local_wetext_fsts(
    wetext_dir: Path | None,
) -> dict[str, tuple[Path, Path]]:
    """Locate optional local ``zh`` / ``en`` wetext FST tagger+verbalizer pairs."""
    if wetext_dir is None or not wetext_dir.is_dir():
        return {}
    found: dict[str, tuple[Path, Path]] = {}
    for lang in ("zh", "en"):
        tagger = wetext_dir / lang / "tn" / "tagger.fst"
        verbalizer = wetext_dir / lang / "tn" / "verbalizer.fst"
        if tagger.is_file() and verbalizer.is_file():
            found[lang] = (tagger, verbalizer)
    return found


class _NoOpNormalizer:
    """Identity normalizer used when only one language's wetext FST pair is installed."""

    def normalize(self, text: str) -> str:
        return text


def apply_onnxruntime_provider_shim(
    ort_module: Any | None = None,
    *,
    backend: str | None = None,
    intra_op_threads: int | None = None,
) -> bool:
    """Wrap ``onnxruntime.InferenceSession`` for backend-safe providers and CPU threading.

    - Forces ``["CPUExecutionProvider"]`` on ROCm, CPU, or DirectML even if
      ``onnxruntime-gpu`` reports ``CUDAExecutionProvider``.
    - Intersects requested providers with ``get_available_providers()`` on CUDA.
    - Tunes ``sess_options.intra_op_num_threads`` (4-8 by default) when running
      on CPU, cutting cold reference extraction ~3-4.5x on modern multi-core CPUs.
    Idempotent and updates the active policy on repeated calls.
    """
    try:
        ort = ort_module if ort_module is not None else __import__("onnxruntime")
    except Exception:
        return False

    cur_session = getattr(ort, "InferenceSession", None)
    if cur_session is None:
        return False

    orig_session = getattr(cur_session, "_openvts_original", cur_session)
    resolved_backend = (backend or "").strip().lower()
    if not resolved_backend:
        try:
            rt = detect_torch_gpu_runtime()
            resolved_backend = str(rt.backend or "cpu").lower()
        except Exception:
            resolved_backend = "cpu"
    force_cpu = resolved_backend in ("rocm", "cpu", "directml")
    target_threads = (
        max(1, int(intra_op_threads))
        if intra_op_threads is not None
        else _default_onnx_intra_op_threads()
    )

    policy: dict[str, Any] = {
        "force_cpu": force_cpu,
        "threads": target_threads,
        "backend": resolved_backend,
    }
    if getattr(cur_session, "_openvts_provider_shim_applied", False):
        cur_policy = getattr(cur_session, "_openvts_policy", None)
        if isinstance(cur_policy, dict):
            cur_policy.update(policy)
            return True

    def _safe_inference_session(*args: Any, **kwargs: Any) -> Any:
        try:
            available = list(ort.get_available_providers())
        except Exception:
            available = ["CPUExecutionProvider"]

        if policy["force_cpu"]:
            chosen_providers: list[Any] = (
                ["CPUExecutionProvider"]
                if "CPUExecutionProvider" in available
                else (available[:1] or ["CPUExecutionProvider"])
            )
            kwargs["providers"] = chosen_providers
        elif "providers" in kwargs and kwargs["providers"] is not None:
            requested = list(kwargs["providers"])
            filtered: list[Any] = []
            for item in requested:
                prov_name = item[0] if isinstance(item, tuple) else item
                if prov_name in available:
                    filtered.append(item)
            if not filtered:
                filtered = (
                    ["CPUExecutionProvider"]
                    if "CPUExecutionProvider" in available
                    else (available[:1] or ["CPUExecutionProvider"])
                )
            kwargs["providers"] = filtered
            chosen_providers = filtered
        else:
            chosen_providers = ["CPUExecutionProvider"]

        using_cpu = all(
            (p[0] if isinstance(p, tuple) else p) == "CPUExecutionProvider"
            for p in chosen_providers
        )
        if using_cpu:
            sess_opts = kwargs.get("sess_options")
            if sess_opts is None and hasattr(ort, "SessionOptions"):
                sess_opts = ort.SessionOptions()
                kwargs["sess_options"] = sess_opts
            if sess_opts is not None and hasattr(sess_opts, "intra_op_num_threads"):
                cur_threads = getattr(sess_opts, "intra_op_num_threads", 0) or 0
                if cur_threads <= 1:
                    sess_opts.intra_op_num_threads = int(policy["threads"])

        return orig_session(*args, **kwargs)

    _safe_inference_session._openvts_provider_shim_applied = True  # type: ignore[attr-defined]
    _safe_inference_session._openvts_original = orig_session  # type: ignore[attr-defined]
    _safe_inference_session._openvts_policy = policy  # type: ignore[attr-defined]
    ort.InferenceSession = _safe_inference_session
    return True


def apply_torchaudio_load_wav_shim(
    *,
    file_utils_mod: Any | None = None,
    frontend_mod: Any | None = None,
    soundfile_mod: Any | None = None,
    torch_mod: Any | None = None,
    torchaudio_mod: Any | None = None,
) -> bool:
    """Patch CosyVoice ``load_wav`` in memory with ``soundfile`` + ``torchaudio.resample``.

    Avoids ``torchcodec`` failures on ``torchaudio >= 2.9`` without modifying upstream
    CosyVoice files on disk.
    """
    try:
        sf = soundfile_mod if soundfile_mod is not None else __import__("soundfile")
        torch = torch_mod if torch_mod is not None else __import__("torch")
        ta = torchaudio_mod if torchaudio_mod is not None else __import__("torchaudio")
    except Exception:
        return False

    def _sf_load_wav(wav: Any, target_sr: int, min_sr: int = 16000) -> Any:
        data, sr = sf.read(wav, dtype="float32", always_2d=True)
        mono = data.mean(axis=1, keepdims=True).T  # (1, samples)
        speech = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
        if int(sr) != int(target_sr):
            if int(sr) < int(target_sr) and int(sr) < int(min_sr):
                logger.debug("Resampling low-sr reference audio %d -> %d Hz", sr, target_sr)
            speech = ta.functional.resample(
                speech,
                orig_freq=int(sr),
                new_freq=int(target_sr),
            )
        return speech

    _sf_load_wav._openvts_load_wav_shim = True  # type: ignore[attr-defined]

    patched = False
    if file_utils_mod is None:
        try:
            file_utils_mod = __import__(
                "cosyvoice.utils.file_utils", fromlist=["load_wav"]
            )
        except Exception:
            file_utils_mod = None
    if file_utils_mod is not None:
        file_utils_mod.load_wav = _sf_load_wav
        patched = True

    if frontend_mod is None:
        frontend_mod = sys.modules.get("cosyvoice.cli.frontend")
    if frontend_mod is not None:
        frontend_mod.load_wav = _sf_load_wav
        patched = True

    return patched


def apply_local_wetext_frontend(
    model: Any,
    wetext_dir: Path | None,
    *,
    wetext_mod: Any | None = None,
) -> bool:
    """Attach local ``wetext`` FST normalizers onto ``model.frontend`` if available.

    Supports ``zh``-only, ``en``-only, or both languages without discarding partial
    local installs and without ever triggering a ModelScope network download.
    """
    frontend = getattr(model, "frontend", None)
    if frontend is None:
        return False
    fsts = _find_local_wetext_fsts(wetext_dir)
    if not fsts:
        return False
    try:
        wt = wetext_mod if wetext_mod is not None else __import__("wetext")
        normalizer_cls = wt.Normalizer
    except Exception as exc:
        logger.debug("wetext unavailable (%s); keeping default text frontend.", exc)
        return False

    zh_loaded = False
    en_loaded = False
    if "zh" in fsts:
        tagger, verbalizer = fsts["zh"]
        try:
            frontend.zh_tn_model = normalizer_cls(
                tagger_path=str(tagger),
                verbalizer_path=str(verbalizer),
                lang="zh",
                remove_erhua=False,
            )
            zh_loaded = True
        except Exception as exc:
            logger.warning("Failed to load local zh wetext FSTs: %s", exc)
    if "en" in fsts:
        tagger, verbalizer = fsts["en"]
        try:
            frontend.en_tn_model = normalizer_cls(
                tagger_path=str(tagger),
                verbalizer_path=str(verbalizer),
                lang="en",
            )
            en_loaded = True
        except Exception as exc:
            logger.warning("Failed to load local en wetext FSTs: %s", exc)

    if zh_loaded or en_loaded:
        # Install safe no-op normalizer for any missing language so partial installs
        # still normalize the installed language cleanly without AttributeError.
        if not zh_loaded and not hasattr(frontend, "zh_tn_model"):
            frontend.zh_tn_model = _NoOpNormalizer()
        if not en_loaded and not hasattr(frontend, "en_tn_model"):
            frontend.en_tn_model = _NoOpNormalizer()
        frontend.text_frontend = "wetext"
        if not (zh_loaded and en_loaded):
            logger.info(
                "Loaded partial local wetext FSTs (zh=%s, en=%s); missing language uses no-op.",
                zh_loaded,
                en_loaded,
            )
        return True
    return False


@contextlib.contextmanager
def _force_cpu_cuda_mask(enabled: bool):
    """Temporarily hide CUDA from CosyVoice2 init/TTS when targeting CPU."""
    if not enabled:
        yield
        return
    try:
        import torch  # noqa: PLC0415
    except Exception:
        yield
        return
    cuda_api = getattr(torch, "cuda", None)
    if cuda_api is None or not hasattr(cuda_api, "is_available"):
        yield
        return
    orig = cuda_api.is_available
    cuda_api.is_available = lambda: False
    try:
        yield
    finally:
        cuda_api.is_available = orig


def _extract_speech_numpy(
    generator: Iterable[Mapping[str, Any]],
    sample_rate: int,
    *,
    join_silence_sec: float = COSYVOICE_CHUNK_SILENCE_SEC,
) -> np.ndarray:
    """Collect CosyVoice2 generator chunks into mono float32 PCM, always closing the generator."""
    pieces: list[np.ndarray] = []
    silence_len = max(0, int(round(max(0.0, join_silence_sec) * sample_rate)))
    silence = np.zeros(silence_len, dtype=np.float32) if silence_len > 0 else None

    try:
        for item in generator:
            if not isinstance(item, Mapping):
                continue
            speech = item.get("tts_speech")
            if speech is None:
                continue
            if hasattr(speech, "detach"):
                arr = speech.detach().cpu().float().numpy()
            else:
                arr = np.asarray(speech, dtype=np.float32)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0, dtype=np.float32)
            elif arr.ndim != 1:
                arr = arr.reshape(-1)
            if arr.size == 0:
                continue
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
            if pieces and silence is not None:
                pieces.append(silence)
            pieces.append(arr)
    finally:
        close_fn = getattr(generator, "close", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()

    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def _snapshot_session_keys(model: Any) -> dict[str, set[str]]:
    inner = getattr(model, "model", None)
    if inner is None:
        return {}
    lock = getattr(inner, "lock", None)
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        return {
            attr: set(getattr(inner, attr).keys())
            for attr in ("tts_speech_token_dict", "llm_end_dict", "hift_cache_dict")
            if isinstance(getattr(inner, attr, None), dict)
        }


def _prune_new_session_keys(model: Any, before: dict[str, set[str]]) -> int:
    """Remove per-utterance UUID entries leaked into upstream CosyVoice2Model on abort/error."""
    if not before:
        return 0
    inner = getattr(model, "model", None)
    if inner is None:
        return 0
    removed = 0
    lock = getattr(inner, "lock", None)
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        for attr, old_keys in before.items():
            table = getattr(inner, attr, None)
            if not isinstance(table, dict):
                continue
            for key in list(table.keys()):
                if key not in old_keys:
                    table.pop(key, None)
                    removed += 1
    return removed


def apply_fp16_peak_guard(samples: np.ndarray, *, ceiling: float = FP16_PEAK_CEILING) -> np.ndarray:
    """Gently scale down waveform if peak exceeds ``ceiling`` (avoids FP16 clipping)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=ceiling, neginf=-ceiling).astype(
        np.float32, copy=False
    )
    peak = float(np.max(np.abs(arr)))
    if peak > ceiling and peak > 1e-9:
        arr = (arr * np.float32(ceiling / peak)).astype(np.float32, copy=False)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(dict(payload), ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Atomically write mono PCM16 WAV (temp file + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.wav")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    try:
        try:
            import soundfile as sf  # noqa: PLC0415

            sf.write(str(tmp), arr, int(sample_rate), subtype="PCM_16")
        except ImportError:
            import wave  # noqa: PLC0415

            pcm16 = (arr * 32767.0).astype("<i2")
            with wave.open(str(tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _read_wav_duration_and_validate(path: Path) -> tuple[bool, float]:
    """Return ``(valid, duration_sec)`` verifying WAV headers, readability, and >0.1s audio."""
    if not path.is_file() or path.stat().st_size <= 44:
        return False, 0.0
    try:
        import soundfile as sf  # noqa: PLC0415

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if sr <= 0 or data.size == 0 or not np.all(np.isfinite(data)):
            return False, 0.0
        dur = float(data.shape[0]) / float(sr)
        return dur > 0.1, dur
    except Exception:
        try:
            import wave  # noqa: PLC0415

            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                if sr <= 0 or frames <= 0:
                    return False, 0.0
                dur = float(frames) / float(sr)
                return dur > 0.1, dur
        except Exception:
            return False, 0.0


def _validate_cached_ref_files(wav_path: Path, meta_path: Path, fingerprint: str) -> bool:
    """Validate both cached reference WAV readability and companion JSON metadata."""
    valid_wav, _dur = _read_wav_duration_and_validate(wav_path)
    if not valid_wav:
        return False
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    return meta.get("fingerprint") == fingerprint


def _trim_wav_if_too_long(
    wav_path: Path,
    refs_dir: Path | None,
    *,
    max_sec: float = COSYVOICE_MAX_REF_DURATION_SEC,
    trim_to_sec: float = COSYVOICE_TRIM_REF_DURATION_SEC,
) -> Path:
    """Guard against CosyVoice2's 30 s reference WAV assertion by trimming to <=28 s."""
    valid, dur = _read_wav_duration_and_validate(wav_path)
    if not valid or dur <= max_sec:
        return wav_path
    try:
        import soundfile as sf  # noqa: PLC0415

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1, dtype=np.float32)
        keep = max(sr, int(round(trim_to_sec * sr)))
        trimmed = mono[:keep]
        sha = _sha256_file(wav_path)[:16]
        out_dir = refs_dir if refs_dir is not None else wav_path.parent
        out_path = out_dir / f"_trimmed_{sha}_{int(trim_to_sec)}s.wav"
        if not _read_wav_duration_and_validate(out_path)[0]:
            _write_wav_pcm16(out_path, trimmed, sr)
        logger.warning(
            "Reference WAV %s is %.1fs (>%.0fs limit); trimmed copy to %.1fs: %s",
            wav_path.name,
            dur,
            max_sec,
            trim_to_sec,
            out_path.name,
        )
        return out_path
    except Exception as exc:
        raise ValueError(
            f"参考音频时长 {dur:.1f}s 超过 CosyVoice2 上限（{max_sec:.0f}s），"
            f"且自动裁剪失败：{describe_exception(exc)}"
        ) from exc


def _clone_tensor_dict(src: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in src.items():
        if hasattr(v, "clone"):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


class CosyVoiceTTSEngine:
    """In-process ``TTSSynthesizer`` backed by CosyVoice2-0.5B + OpenVoice V2 reference bridge."""

    def __init__(
        self,
        runtime_dir: Path | str | None = None,
        *,
        src_dir: Path | str | None = None,
        model_dir: Path | str | None = None,
        wetext_dir: Path | str | None = None,
        language: str = "ZH",
        device: str = "gpu",
        fallback_to_cpu: bool = True,
        gpu_runtime: TorchGPURuntime | None = None,
        fp16: bool | None = None,
        postprocess_options: Mapping[str, Any] | None = None,
        speed_multiplier: float = 1.0,
        default_prompt_text: str | None = None,
        default_sample_rate: int = COSYVOICE_SAMPLE_RATE,
        backend_model: Any | None = None,
        fallback_engine: Any | None = None,
        reference_synthesizer_factory: Callable[[], Any] | None = None,
        queue_timeout_sec: float = 120.0,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
        (
            self.src_dir,
            self.model_dir,
            self.wetext_dir,
            self.refs_dir,
        ) = _discover_cosyvoice_paths(
            self.runtime_dir,
            src_dir=src_dir,
            model_dir=model_dir,
            wetext_dir=wetext_dir,
        )
        self.language = normalize_tts_language(language, allow_legacy_jp=True)
        self._device_preference = normalize_device_preference(device)
        self._fallback_to_cpu = bool(fallback_to_cpu)
        self._gpu_runtime_override = gpu_runtime
        self._resolved_device: ResolvedDevice | None = None
        self._fp16_override: bool | None = (
            fp16 if fp16 is not None else _parse_optional_bool_env(COSYVOICE_ENV_FP16)
        )
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self._explicit_default_prompt_text = (default_prompt_text or "").strip() or None
        self.default_prompt_text = (
            self._explicit_default_prompt_text or self._prompt_text_for_language(self.language)
        )
        self.default_sample_rate = max(8000, int(default_sample_rate))

        # Dependency-injection hooks for offline unit tests.
        self._injected_model = backend_model
        self._model: Any | None = backend_model
        self._fallback_engine: Any | None = fallback_engine
        self._reference_synthesizer_factory = reference_synthesizer_factory

        self._lock = threading.RLock()
        self._spk_cache: dict[str, str] = {}  # cache_key -> ref_wav path
        self._speaker_tensor_cache: dict[str, dict[str, Any]] = {}  # cache_key -> speaker-only
        self._load_seconds: float = 0.0
        self._sample_rate: int = self.default_sample_rate
        self._init_failed: bool = False
        self._init_fail_count: int = 0
        self._init_failed_at: float = 0.0
        self._init_error: str = ""
        self._missing_warned: bool = False
        self._jp_fallback_warned: bool = False
        self._directml_warned: bool = False
        self._closed: bool = False
        self._wetext_loaded: bool = False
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

    @staticmethod
    def _prompt_text_for_language(language: str) -> str:
        return DEFAULT_PROMPT_TEXT_EN if (language or "ZH").upper() == "EN" else DEFAULT_PROMPT_TEXT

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
        # CosyVoice2's PyTorch/Whisper/LLM stack cannot execute on DirectML.
        if resolved.backend == "directml":
            if not self._directml_warned:
                self._directml_warned = True
                logger.warning(
                    "DirectML (%s) is unsupported by CosyVoice2-0.5B; falling back safely to CPU.",
                    resolved.device,
                )
            resolved = ResolvedDevice(
                requested=resolved.requested,
                device="cpu",
                backend="cpu",
                vendor="CPU",
                gpu_name=None,
                used_cpu_fallback=True,
                fallback_reason=(
                    f"CosyVoice2-0.5B 不支持 DirectML（{resolved.gpu_name or resolved.device}），"
                    "已自动回退到 CPU。"
                ),
                runtime=resolved.runtime,
            )
        self._resolved_device = resolved
        return resolved

    @property
    def effective_fp16(self) -> bool:
        """Return whether FP16 inference is active for the resolved device."""
        resolved = self._resolve_device()
        if resolved.backend not in ("cuda", "rocm"):
            return False
        if self._fp16_override is not None:
            return bool(self._fp16_override)
        return True

    @property
    def requested_device(self) -> str:
        return self._device_preference

    @property
    def device(self) -> str:
        return self._resolve_device().device

    @property
    def gpu_backend(self) -> str:
        return self._resolve_device().backend

    @property
    def gpu_name(self) -> str | None:
        return self._resolve_device().gpu_name

    @property
    def used_cpu_fallback(self) -> bool:
        return self._resolve_device().used_cpu_fallback

    @property
    def fallback_reason(self) -> str:
        return self._resolve_device().fallback_reason

    @property
    def using_fallback_engine(self) -> bool:
        return self._injected_model is None and not self.is_real_model_ready()

    def _can_retry_init(self) -> bool:
        if not self._init_failed:
            return True
        if self._init_fail_count >= _MAX_INIT_RETRIES:
            return False
        return (time.monotonic() - self._init_failed_at) >= _INIT_RETRY_COOLDOWN_SEC

    def is_real_model_ready(self) -> bool:
        """Return ``True`` when CosyVoice2 source + model weights (or injected model) are ready."""
        if self._injected_model is not None:
            return True
        if self._init_failed and not self._can_retry_init():
            return False
        return is_cosyvoice_source_ready(self.src_dir) and is_cosyvoice_model_ready(self.model_dir)

    def is_ready(self) -> bool:
        """Alias for ``is_real_model_ready()``."""
        return self.is_real_model_ready()

    def device_info(self) -> dict[str, Any]:
        resolved = self._resolve_device()
        payload = resolved.to_dict()
        payload["device"] = self.device
        payload["fp16"] = self.effective_fp16
        payload["backend_label"] = format_gpu_backend_label(resolved.backend, resolved.vendor)
        return payload

    def runtime_status(self) -> dict[str, Any]:
        """Return structured readiness, backend, fp16, and fallback status."""
        resolved = self._resolve_device()
        src_ready = is_cosyvoice_source_ready(self.src_dir)
        model_ready = is_cosyvoice_model_ready(self.model_dir)
        wetext_fsts = sorted(_find_local_wetext_fsts(self.wetext_dir).keys())
        ready = self.is_real_model_ready()
        return {
            "engine": ENGINE_NAME_COSYVOICE2,
            "tier": "high",
            "ready": ready,
            "loaded": self._model is not None,
            "source_ready": src_ready,
            "model_ready": model_ready,
            "src_dir": str(self.src_dir) if self.src_dir else "",
            "model_dir": str(self.model_dir) if self.model_dir else "",
            "wetext_dir": str(self.wetext_dir) if self.wetext_dir else "",
            "wetext_fsts": wetext_fsts,
            "wetext_loaded": self._wetext_loaded,
            "device": resolved.device,
            "backend": resolved.backend,
            "backend_label": format_gpu_backend_label(resolved.backend, resolved.vendor),
            "gpu_name": resolved.gpu_name,
            "used_cpu_fallback": resolved.used_cpu_fallback,
            "fallback_reason": resolved.fallback_reason,
            "fp16": self.effective_fp16,
            "load_seconds": round(self._load_seconds, 3),
            "sample_rate": int(self._sample_rate),
            "cached_speakers": len(self._spk_cache),
            "cached_speaker_tensors": len(self._speaker_tensor_cache),
            "using_openvoice_fallback": not ready,
            "init_error": self._init_error,
            "init_fail_count": self._init_fail_count,
        }

    def get_status(self) -> dict[str, Any]:
        """Alias for ``runtime_status()``."""
        return self.runtime_status()

    def _get_fallback_engine(self, *, language: str | None = None) -> Any | None:
        target_lang = normalize_tts_language(language or self.language, allow_legacy_jp=True)
        if is_unsupported_jp_language(target_lang):
            return None
        if self._fallback_engine is not None:
            cur_lang = getattr(self._fallback_engine, "language", None)
            if cur_lang and cur_lang != target_lang and hasattr(
                self._fallback_engine, "set_language"
            ):
                self._fallback_engine.set_language(target_lang)
            return self._fallback_engine
        if self.runtime_dir is None:
            return None
        try:
            from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

            candidate = GptSovitsV2ProPlusEngine(
                runtime_dir=self.runtime_dir,
                tier="low",
                language=target_lang,
                device="cpu",
                fallback_to_cpu=True,
                postprocess_options=self.postprocess_options,
                speed_multiplier=self.speed_multiplier,
            )
            if candidate.is_real_model_ready():
                self._fallback_engine = candidate
                return self._fallback_engine
            candidate.close()
        except Exception:
            pass
        return None

    def _ensure_cosyvoice_paths_on_sys_path(self) -> None:
        if self.src_dir is None:
            return
        for candidate in (self.src_dir / "third_party" / "Matcha-TTS", self.src_dir):
            val = str(candidate)
            if candidate.is_dir() and val not in sys.path:
                sys.path.insert(0, val)

    def _ensure_model(self) -> Any:
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            if self._closed:
                raise RuntimeError("CosyVoice2 语音引擎已关闭")
            if self._model is not None:
                return self._model

            if not self.is_real_model_ready():
                raise FileNotFoundError(MISSING_COSYVOICE_MESSAGE)

            resolved = self._resolve_device()
            use_fp16 = self.effective_fp16

            pass
            self._ensure_cosyvoice_paths_on_sys_path()
            apply_onnxruntime_provider_shim(backend=resolved.backend)

            # Unconditionally install a fail-fast wetext.Normalizer stub BEFORE AutoModel
            # so CosyVoiceFrontEnd.__init__ NEVER triggers a 184-file ModelScope download,
            # regardless of whether local wetext/ is empty, partial, or populated.
            orig_wetext_norm = None
            wetext_mod = None
            if importlib.util.find_spec("wetext") is not None:
                try:
                    wetext_mod = __import__("wetext")
                    orig_wetext_norm = getattr(wetext_mod, "Normalizer", None)
                except Exception:
                    wetext_mod = None

            def _skip_default_wetext(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("wetext network download disabled; using local FSTs only")

            t0 = time.perf_counter()
            try:
                apply_torchaudio_load_wav_shim()
                from cosyvoice.cli.cosyvoice import AutoModel  # noqa: PLC0415

                apply_torchaudio_load_wav_shim()

                if wetext_mod is not None and orig_wetext_norm is not None:
                    wetext_mod.Normalizer = _skip_default_wetext
                with (
                    _force_cpu_cuda_mask(resolved.backend == "cpu"),
                    torch_cuda_device_context(resolved.device),
                    rocm_conv_inference_context(resolved.backend),
                ):
                    model = AutoModel(model_dir=str(self.model_dir), fp16=use_fp16)
            except Exception as exc:
                self._init_failed = True
                self._init_fail_count += 1
                self._init_failed_at = time.monotonic()
                self._init_error = str(exc)
                raise
            finally:
                if wetext_mod is not None and orig_wetext_norm is not None:
                    wetext_mod.Normalizer = orig_wetext_norm

            # Attach shared process-global CUDA/ROCm stream to eliminate +76 MB/cycle leak.
            if resolved.backend in ("cuda", "rocm"):
                inner_model = getattr(model, "model", None)
                if inner_model is not None and hasattr(inner_model, "llm_context"):
                    stream_device = resolved.device
                    inner_dev = getattr(inner_model, "device", None)
                    if inner_dev is not None:
                        dev_str = str(inner_dev).strip()
                        if dev_str.lower().startswith(("cuda", "rocm", "hip")):
                            stream_device = dev_str
                    inner_model.llm_context = get_shared_cuda_stream_context(stream_device)

            self._wetext_loaded = apply_local_wetext_frontend(
                model,
                self.wetext_dir,
                wetext_mod=wetext_mod,
            )
            self._init_failed = False
            self._init_fail_count = 0
            self._init_error = ""
            self._model = model
            self._sample_rate = int(getattr(model, "sample_rate", self.default_sample_rate))
            self._load_seconds = time.perf_counter() - t0
            logger.info(
                "CosyVoice2-0.5B loaded in %.2fs (device=%s, backend=%s, fp16=%s, wetext=%s)",
                self._load_seconds,
                resolved.device,
                resolved.backend,
                use_fp16,
                self._wetext_loaded,
            )
            return model

    def _voice_fingerprint(
        self,
        voice_profile: Any | None,
        voice_id: str | None,
        prompt_text: str,
        *,
        language: str = "ZH",
    ) -> tuple[str, Path | None]:
        """Compute deterministic cache key and optional direct single-file reference WAV.

        Raises ``FileNotFoundError`` if a ``VoiceProfile`` explicitly declares file
        tracks whose paths do not exist (never silently substitutes default preset).
        """
        parts: list[str] = [f"lang:{language.upper()}"]
        direct_wav: Path | None = None

        if voice_profile is not None:
            pid = str(getattr(voice_profile, "id", "") or "")
            tracks = list(getattr(voice_profile, "tracks", None) or ())
            parts.append(f"profile:{pid}")
            active_tracks = [t for t in tracks if float(getattr(t, "weight", 0.0)) > 0.0]
            missing_files: list[str] = []
            for t in active_tracks:
                src_type = str(getattr(t, "source_type", "")).lower()
                fps = [Path(p) for p in (getattr(t, "file_paths", None) or ()) if p]
                if src_type in ("files", "voicetracksourcetype.files"):
                    existing = [p for p in fps if p.is_file()]
                    if fps and not existing:
                        missing_files.extend(str(p) for p in fps)
                w = round(float(getattr(t, "weight", 0.0)), 6)
                vid = str(getattr(t, "voice_id", "") or "")
                fp_tokens: list[str] = []
                for p in sorted(fps, key=lambda x: str(x)):
                    if p.is_file():
                        st = p.stat()
                        fp_tokens.append(f"{_sha256_file(p)}:{st.st_size}")
                    else:
                        fp_tokens.append(f"MISSING:{p}")
                parts.append(f"t:{src_type}:{vid}:{w}:{','.join(fp_tokens)}")

            if missing_files:
                raise FileNotFoundError(
                    "自定义参考音色文件不存在或无法读取：" + ", ".join(missing_files)
                )

            if len(active_tracks) == 1:
                t0 = active_tracks[0]
                src_type = str(getattr(t0, "source_type", "")).lower()
                fps = [Path(p) for p in (getattr(t0, "file_paths", None) or ()) if p]
                if (
                    src_type in ("files", "voicetracksourcetype.files")
                    and len(fps) == 1
                    and fps[0].is_file()
                    and fps[0].suffix.lower() == ".wav"
                ):
                    direct_wav = fps[0].resolve()
        else:
            default_preset = DEFAULT_PRESET_BY_LANG.get(
                language.upper(), DEFAULT_VOICEMIXER_PRESET_ID
            )
            preset_id = resolve_legacy_voice_id(voice_id or default_preset)
            parts.append(f"preset:{preset_id}")

        parts.append(f"pt:{prompt_text}")
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]
        return digest, direct_wav

    def _synthesize_bridge_reference_wav(
        self,
        out_wav: Path,
        out_meta: Path,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        prompt_text: str,
        fingerprint: str,
        language: str = "ZH",
    ) -> Path:
        """Lazily synthesize a neutral reference WAV via OpenVoice V2 and release it afterward."""
        bridge: Any | None = None
        bridge_lang = language.upper() if language.upper() in ("ZH", "EN") else "ZH"
        effective_voice_id = voice_id or (
            DEFAULT_PRESET_BY_LANG.get(bridge_lang, DEFAULT_VOICEMIXER_PRESET_ID)
            if voice_profile is None
            else None
        )
        try:
            if self._reference_synthesizer_factory is not None:
                bridge = self._reference_synthesizer_factory()
            else:
                from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

                bridge = GptSovitsV2ProPlusEngine(
                    runtime_dir=self.runtime_dir or Path("./data/tts_runtime"),
                    tier="low",
                    language=bridge_lang,
                    device="cpu",
                    fallback_to_cpu=True,
                )
            audio = bridge.synthesize(
                prompt_text,
                voice_profile=voice_profile,
                voice_id=effective_voice_id,
                speed=1.0,
            )
            samples = np.asarray(
                getattr(audio, "samples", np.zeros(0, dtype=np.float32)),
                dtype=np.float32,
            )
            sr = int(getattr(audio, "sample_rate", 22050) or 22050)
            eng_name = str(getattr(audio, "engine_name", "") or "")
            if samples.size == 0 or eng_name == ENGINE_NAME_FALLBACK:
                detail = str(getattr(audio, "synthesis_mode_detail", "") or "参考音桥接引擎不可用")
                raise RuntimeError(f"无法生成 CosyVoice2 参考音色音频：{detail}")

            _write_wav_pcm16(out_wav, samples, sr)
            meta = {
                "fingerprint": fingerprint,
                "language": bridge_lang,
                "prompt_text": prompt_text,
                "sample_rate": sr,
                "duration_sec": round(float(samples.size) / float(sr), 3),
                "voice_id": str(
                    getattr(voice_profile, "id", "")
                    or effective_voice_id
                    or DEFAULT_VOICEMIXER_PRESET_ID
                ),
                "source_engine": eng_name,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _atomic_write_json(out_meta, meta)
            return out_wav
        finally:
            if bridge is not None:
                close_fn = getattr(bridge, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()

    def _resolve_reference_wav(
        self,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        reference_wav: Path | str | None,
        prompt_text: str,
        language: str = "ZH",
    ) -> tuple[Path, str]:
        """Return ``(ref_wav_path, cache_key)`` via direct file, validated disk cache, or bridge."""
        if reference_wav is not None:
            ref_path = Path(reference_wav).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference WAV not found: {ref_path}")
            ref_path = _trim_wav_if_too_long(ref_path, self.refs_dir)
            sha = _sha256_file(ref_path)
            prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8]
            cache_key = f"ref_{sha[:16]}_{prompt_hash}"
            return ref_path, cache_key

        fingerprint, direct_wav = self._voice_fingerprint(
            voice_profile, voice_id, prompt_text, language=language
        )
        if direct_wav is not None and direct_wav.is_file():
            trimmed = _trim_wav_if_too_long(direct_wav, self.refs_dir)
            sha = _sha256_file(trimmed)
            prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8]
            cache_key = f"file_{sha[:16]}_{prompt_hash}"
            return trimmed, cache_key

        if self.refs_dir is None:
            raise RuntimeError("runtime_dir 未配置，无法缓存 OpenVoice V2 -> CosyVoice2 参考音色")

        cached_wav = self.refs_dir / f"{fingerprint}.wav"
        cached_meta = self.refs_dir / f"{fingerprint}.json"
        if not _validate_cached_ref_files(cached_wav, cached_meta, fingerprint):
            if cached_wav.exists() or cached_meta.exists():
                logger.warning(
                    "Invalid or corrupted CosyVoice2 cached reference %s; regenerating.",
                    fingerprint,
                )
                with contextlib.suppress(OSError):
                    cached_wav.unlink()
                with contextlib.suppress(OSError):
                    cached_meta.unlink()
            logger.info(
                "Synthesizing & caching CosyVoice2 reference WAV for fingerprint %s (lang=%s)",
                fingerprint,
                language,
            )
            self._synthesize_bridge_reference_wav(
                cached_wav,
                cached_meta,
                voice_profile=voice_profile,
                voice_id=voice_id,
                prompt_text=prompt_text,
                fingerprint=fingerprint,
                language=language,
            )

        cached_wav = _trim_wav_if_too_long(cached_wav, self.refs_dir)
        ref_sha = _sha256_file(cached_wav)
        cache_key = f"ov_{fingerprint[:12]}_{ref_sha[:8]}"
        return cached_wav, cache_key

    def _speaker_pt_path(self, cache_key: str) -> Path | None:
        if self.refs_dir is None:
            return None
        return self.refs_dir / f"{cache_key}.spk.pt"

    def _try_load_persisted_speaker(
        self,
        model: Any,
        cache_key: str,
    ) -> dict[str, Any] | None:
        pt_path = self._speaker_pt_path(cache_key)
        if pt_path is None or not pt_path.is_file():
            return None
        try:
            import torch  # noqa: PLC0415

            frontend = getattr(model, "frontend", None)
            dev = getattr(frontend, "device", None)
            loaded = torch.load(str(pt_path), map_location=dev or "cpu", weights_only=True)
            if not isinstance(loaded, dict):
                return None
            required = set(SPEAKER_ONLY_KEYS) | {
                "prompt_text",
                "prompt_text_len",
                "llm_prompt_speech_token",
                "llm_prompt_speech_token_len",
            }
            if not required.issubset(loaded.keys()):
                return None
            return loaded
        except Exception as exc:
            logger.debug("Ignoring invalid persisted speaker cache %s: %s", pt_path.name, exc)
            with contextlib.suppress(OSError):
                pt_path.unlink()
            return None

    def _persist_speaker_entry(self, cache_key: str, entry: Mapping[str, Any]) -> None:
        pt_path = self._speaker_pt_path(cache_key)
        if pt_path is None:
            return
        try:
            import torch  # noqa: PLC0415

            if not all(hasattr(v, "detach") for v in entry.values()):
                return
            pt_path.parent.mkdir(parents=True, exist_ok=True)
            cpu_entry = {k: v.detach().cpu() for k, v in entry.items()}
            tmp = pt_path.with_name(f".{pt_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                torch.save(cpu_entry, str(tmp))
                os.replace(tmp, pt_path)
            finally:
                if tmp.exists():
                    with contextlib.suppress(OSError):
                        tmp.unlink()
        except Exception as exc:
            logger.debug("Failed to persist speaker tensor cache %s: %s", pt_path.name, exc)

    def _extract_speaker_only_tensors(self, full_entry: Mapping[str, Any]) -> dict[str, Any]:
        return {k: full_entry[k] for k in SPEAKER_ONLY_KEYS if k in full_entry}

    def _ensure_speaker_prompt(
        self,
        model: Any,
        *,
        cache_key: str,
        prompt_text: str,
        ref_wav: Path,
    ) -> dict[str, Any] | None:
        """Populate both ``spk2info[cache_key]`` and speaker-only cache (runs extraction ONCE)."""
        frontend = getattr(model, "frontend", None)
        spk2info = getattr(frontend, "spk2info", None)

        if (
            cache_key in self._speaker_tensor_cache
            and isinstance(spk2info, dict)
            and cache_key in spk2info
        ):
            return self._speaker_tensor_cache[cache_key]

        if isinstance(spk2info, dict) and cache_key in spk2info:
            speaker_only = self._extract_speaker_only_tensors(spk2info[cache_key])
            if speaker_only:
                self._speaker_tensor_cache[cache_key] = speaker_only
            self._spk_cache[cache_key] = str(ref_wav)
            return self._speaker_tensor_cache.get(cache_key)

        persisted = self._try_load_persisted_speaker(model, cache_key)
        if persisted is not None and isinstance(spk2info, dict):
            spk2info[cache_key] = persisted
            speaker_only = self._extract_speaker_only_tensors(persisted)
            if speaker_only:
                self._speaker_tensor_cache[cache_key] = speaker_only
            self._spk_cache[cache_key] = str(ref_wav)
            return self._speaker_tensor_cache.get(cache_key)

        model.add_zero_shot_spk(prompt_text, str(ref_wav), cache_key)
        self._spk_cache[cache_key] = str(ref_wav)
        if isinstance(spk2info, dict) and cache_key in spk2info:
            entry = spk2info[cache_key]
            speaker_only = self._extract_speaker_only_tensors(entry)
            if speaker_only:
                self._speaker_tensor_cache[cache_key] = speaker_only
            self._persist_speaker_entry(cache_key, entry)
            return self._speaker_tensor_cache.get(cache_key)
        return None

    def _run_instruct2_cached(
        self,
        model: Any,
        *,
        tts_text: str,
        instruct_text: str,
        ref_wav: Path,
        cache_key: str,
        prompt_text: str,
        stream: bool,
        speed: float,
    ) -> Iterable[Mapping[str, Any]]:
        """Execute ``instruct2`` reusing cached speaker-only tensors with fresh instruction tokens.

        Never passes ``zero_shot_spk_id`` naively to upstream ``inference_instruct2``
        (upstream ``frontend_zero_shot`` overwrites ``prompt_text`` with the cached
        reference transcript, breaking emotion control!).
        """
        frontend = getattr(model, "frontend", None)
        inner_model = getattr(model, "model", None)
        extract_text = getattr(frontend, "_extract_text_token", None)
        text_norm = getattr(frontend, "text_normalize", None)
        tts_fn = getattr(inner_model, "tts", None)

        speaker_only = self._ensure_speaker_prompt(
            model,
            cache_key=cache_key,
            prompt_text=prompt_text,
            ref_wav=ref_wav,
        )

        # Use the fast cached speaker-tensor path whenever the model exposes CosyVoice2's
        # frontend._extract_text_token + model.tts (real CosyVoice2 or realistic mocks).
        if (
            speaker_only
            and callable(extract_text)
            and callable(tts_fn)
            and all(k in speaker_only for k in SPEAKER_ONLY_KEYS)
        ):
            def _gen() -> Iterable[Mapping[str, Any]]:
                segments = (
                    text_norm(tts_text, split=True, text_frontend=True)
                    if callable(text_norm)
                    else [tts_text]
                )
                instruct_tok, instruct_tok_len = extract_text(instruct_text)
                sample_rate = int(getattr(model, "sample_rate", self._sample_rate))
                for seg_text in segments:
                    seg_tok, seg_tok_len = extract_text(seg_text)
                    model_input = _clone_tensor_dict(speaker_only)
                    model_input["text"] = seg_tok
                    model_input["text_len"] = seg_tok_len
                    model_input["prompt_text"] = instruct_tok
                    model_input["prompt_text_len"] = instruct_tok_len
                    # Intentionally omit llm_prompt_speech_token* to match frontend_instruct2!
                    start_time = time.time()
                    logger.info("synthesis text %s", seg_text)
                    gen = tts_fn(**model_input, stream=stream, speed=speed)
                    try:
                        for model_output in gen:
                            speech = model_output.get("tts_speech")
                            if speech is not None and hasattr(speech, "shape"):
                                speech_len = speech.shape[1] / float(sample_rate)
                                if speech_len > 0:
                                    logger.info(
                                        "yield speech len %.2f, rtf %.3f",
                                        speech_len,
                                        (time.time() - start_time) / speech_len,
                                    )
                            yield model_output
                            start_time = time.time()
                    finally:
                        close_fn = getattr(gen, "close", None)
                        if callable(close_fn):
                            with contextlib.suppress(Exception):
                                close_fn()

            return _gen()

        # Lightweight mock fallback (no model.model.tts).
        return model.inference_instruct2(
            tts_text,
            instruct_text,
            str(ref_wav),
            stream=stream,
            speed=speed,
        )

    def _fallback_synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        speed: float,
        pitch_shift: float,
        emotion: str | None,
        reason: str | None = None,
        language: str | None = None,
    ) -> SynthesizedAudio:
        fallback_reason = reason or MISSING_COSYVOICE_MESSAGE
        if reason is None and not self._missing_warned:
            self._missing_warned = True
            logger.warning("%s", fallback_reason)
        safe_text = _strip_cosyvoice_special_tokens(text)
        if not safe_text:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=str(getattr(voice_profile, "id", "") or voice_id or ""),
                text="",
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=fallback_reason,
                synthesis_mode_detail="CosyVoice2 已回退：仅包含专有副语言标记，已跳过朗读。",
            )
        fb = self._get_fallback_engine(language=language)
        if fb is None:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=str(getattr(voice_profile, "id", "") or voice_id or ""),
                text=safe_text,
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=fallback_reason,
                synthesis_mode_detail=f"{fallback_reason}；当前没有已就绪的受支持备用引擎，未能生成任何音频。",
            )
        res = fb.synthesize(
            safe_text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=_clamp_pitch_shift(pitch_shift),
            emotion=emotion,
        )
        detail = res.synthesis_mode_detail
        prefix = "CosyVoice2 已回退："
        if detail and not detail.startswith(prefix):
            detail = f"{prefix}{detail}"
        elif not detail:
            detail = fallback_reason
        return SynthesizedAudio(
            samples=res.samples,
            sample_rate=res.sample_rate,
            duration_sec=res.duration_sec,
            voice_id=res.voice_id,
            text=res.text,
            engine_name=res.engine_name,
            blend_applied=res.blend_applied,
            blend_fallback_reason=res.blend_fallback_reason or fallback_reason,
            synthesis_mode_detail=detail,
        )

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """Return True only when CosyVoice2-0.5B will handle the request natively (ZH/EN)."""
        _ = (voice_profile, voice_id)
        return (
            not self._closed
            and self.is_real_model_ready()
            and self.language != "JP"
        )

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """Return True only for whisper/breathy when CosyVoice2 native instruct path is active."""
        if not self.supports_native_emotion_for(voice_profile=voice_profile, voice_id=voice_id):
            return False
        return (style or "").strip().lower() in ("whisper", "breathy")

    def native_paralinguistic_token_for(
        self,
        cue: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> str | None:
        """Return a CosyVoice2 native inline token (``[laughter]`` / ``[breath]``) when active.

        Returns ``None`` on fallback paths (missing weights, closed engine, or JP) so
        non-native engines never receive raw bracket tokens to read aloud.
        """
        if not self.supports_native_emotion_for(voice_profile=voice_profile, voice_id=voice_id):
            return None
        return _COSYVOICE_NATIVE_PARALINGUISTIC_TOKENS.get((cue or "").strip().lower())

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float = DEFAULT_EMOTION_INTENSITY,
        emphasis: Iterable[str] | None = None,
        speaking_style: str | None = None,
        instruction: str | None = None,
        stream: bool = False,
        reference_wav: Path | str | None = None,
        prompt_text: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> SynthesizedAudio:
        """Synthesize ``text`` using CosyVoice2-0.5B (with OpenVoice V2 bridge & fallback)."""
        resolved_voice_id = (
            str(getattr(voice_profile, "id", "") or "")
            if voice_profile is not None
            else resolve_legacy_voice_id(voice_id)
        )
        cleaned = (text or "").strip()

        def _emit_event(event: TTSProgressEvent) -> None:
            if progress_event_callback is not None:
                with contextlib.suppress(Exception):
                    progress_event_callback(coerce_progress_event(event))
            if progress_callback is not None and event.message:
                with contextlib.suppress(Exception):
                    progress_callback(event.message)

        def _cancel_requested() -> bool:
            if cancel_check is None:
                return False
            with contextlib.suppress(Exception):
                return bool(cancel_check())
            return False

        def _cancelled_audio() -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="已取消",
            )

        # P2-7: Check _closed FIRST before any readiness check or fallback construction.
        if self._closed:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="语音引擎已关闭，本次合成已取消",
            )

        # P2-9: Treat empty or punctuation-only text as a clean no-op without error audio.
        if not cleaned or _is_only_punctuation(cleaned):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text="",
                engine_name=(
                    ENGINE_NAME_COSYVOICE2
                    if self.is_real_model_ready()
                    else ENGINE_NAME_FALLBACK
                ),
            )

        clamped_pitch = _clamp_pitch_shift(pitch_shift)

        if is_unsupported_jp_language(self.language):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=UNSUPPORTED_JP_TTS_MESSAGE,
                synthesis_mode_detail=UNSUPPORTED_JP_TTS_MESSAGE,
            )

        if not self.is_real_model_ready():
            return self._fallback_synthesize(
                cleaned,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=clamped_pitch,
                emotion=emotion,
            )

        effective_speed = clamp_cosyvoice_speed(float(speed) * self.speed_multiplier)
        clamped_intensity = clamp_emotion_intensity(emotion_intensity)
        built_instruction = build_cosyvoice_instruction(
            emotion=emotion,
            intensity=clamped_intensity,
            emphasis=emphasis,
            speaking_style=speaking_style,
            speed=effective_speed,
            instruction=instruction,
            language=self.language,
            strict=False,
        )
        default_pt = self._explicit_default_prompt_text or self._prompt_text_for_language(
            self.language
        )
        resolved_prompt_text = (prompt_text or default_pt).strip() or default_pt

        # P2-1: Upstream stream=True ignores `speed`; fall back to non-stream when speed != 1.0.
        effective_stream = bool(stream)
        if effective_stream and abs(effective_speed - 1.0) > 1e-3:
            logger.debug(
                "stream=True ignores speed=%.2f in CosyVoice2; using non-stream mode.",
                effective_speed,
            )
            effective_stream = False
        join_silence = 0.0 if effective_stream else COSYVOICE_CHUNK_SILENCE_SEC

        model: Any | None = None
        session_keys_before: dict[str, set[str]] = {}
        synth_error: Exception | None = None
        ref_cached = False

        device_fields = self._progress_device_fields()
        device_warning = str(device_fields.get("warning") or "")
        _emit_event(
            TTSProgressEvent(
                stage="device",
                message="正在检查语音推理设备…",
                **device_fields,
            )
        )
        if _cancel_requested():
            return _cancelled_audio()

        def _on_queue_wait() -> None:
            message = "正在等待前一次语音合成完成…"
            if progress_callback is not None:
                with contextlib.suppress(Exception):
                    progress_callback(message)
            _emit_event(
                TTSProgressEvent(stage="queue", message=message, **device_fields)
            )

        lock_cm = acquire_locks_cancellable(
            [GLOBAL_TTS_ENGINE_LOCK, self._lock],
            cancel_check=cancel_check,
            timeout_sec=self.queue_timeout_sec,
            on_wait=_on_queue_wait,
        )
        try:
            lock_cm.__enter__()
        except PreviewQueueCancelled:
            return _cancelled_audio()
        except PreviewQueueTimeout:
            message = f"等待前一次语音合成超时（{self.queue_timeout_sec:g} 秒），请稍后重试。"
            logger.warning(
                "CosyVoice2 queue timeout budget_s=%g",
                self.queue_timeout_sec,
            )
            _emit_event(TTSProgressEvent(stage="queue", message=message, **device_fields))
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail=message,
            )

        try:
            if self._closed:
                return SynthesizedAudio(
                    samples=np.zeros(0, dtype=np.float32),
                    sample_rate=self._sample_rate,
                    duration_sec=0.0,
                    voice_id=resolved_voice_id,
                    text=cleaned,
                    engine_name=ENGINE_NAME_FALLBACK,
                    synthesis_mode_detail="语音引擎已关闭，本次合成已取消",
                )
            resolved = self._resolve_device()
            model_was_loaded = self._model is not None
            if model_was_loaded:
                _emit_event(
                    TTSProgressEvent(
                        stage="model_reuse",
                        message="正在复用已加载的语音模型…",
                        cache_kind="model",
                        cache_hit=True,
                        **device_fields,
                    )
                )
            else:
                _emit_event(
                    TTSProgressEvent(
                        stage="model_load",
                        message="正在加载本地高档语音模型…",
                        cache_kind="model",
                        cache_hit=False,
                        **device_fields,
                    )
                )
            try:
                model = self._ensure_model()
                if not model_was_loaded:
                    _emit_event(
                        TTSProgressEvent(
                            stage="model_loaded",
                            message="高档语音模型已加载…",
                            cache_kind="model",
                            cache_hit=False,
                            **device_fields,
                        )
                    )
                if _cancel_requested():
                    return _cancelled_audio()
                _emit_event(
                    TTSProgressEvent(
                        stage="reference",
                        message="正在准备参考音色特征…",
                        **device_fields,
                    )
                )
                ref_wav, cache_key = self._resolve_reference_wav(
                    voice_profile=voice_profile,
                    voice_id=voice_id,
                    reference_wav=reference_wav,
                    prompt_text=resolved_prompt_text,
                    language=self.language,
                )
                ref_cached = cache_key in self._spk_cache
                _emit_event(
                    TTSProgressEvent(
                        stage="reference",
                        message=(
                            "正在复用已缓存的参考音色特征…"
                            if ref_cached
                            else "正在提取参考音色特征（首次可能较慢）…"
                        ),
                        cache_kind="reference",
                        cache_hit=ref_cached,
                        **device_fields,
                    )
                )
                if _cancel_requested():
                    return _cancelled_audio()
                session_keys_before = _snapshot_session_keys(model)
                _emit_event(
                    TTSProgressEvent(
                        stage="synthesis",
                        message="正在合成试听音频…",
                        **device_fields,
                    )
                )
                with (
                    _force_cpu_cuda_mask(resolved.backend == "cpu"),
                    torch_cuda_device_context(resolved.device),
                    rocm_conv_inference_context(resolved.backend),
                ):
                    if built_instruction is None:
                        self._ensure_speaker_prompt(
                            model,
                            cache_key=cache_key,
                            prompt_text=resolved_prompt_text,
                            ref_wav=ref_wav,
                        )
                        gen = model.inference_zero_shot(
                            cleaned,
                            "",
                            "",
                            zero_shot_spk_id=cache_key,
                            stream=effective_stream,
                            speed=effective_speed,
                        )
                        synth_mode = "zero_shot"
                    else:
                        gen = self._run_instruct2_cached(
                            model,
                            tts_text=cleaned,
                            instruct_text=built_instruction,
                            ref_wav=ref_wav,
                            cache_key=cache_key,
                            prompt_text=resolved_prompt_text,
                            stream=effective_stream,
                            speed=effective_speed,
                        )
                        synth_mode = "instruct2"
                    sample_rate = int(getattr(model, "sample_rate", self._sample_rate))
                    samples = _extract_speech_numpy(
                        gen, sample_rate, join_silence_sec=join_silence
                    )
                    if _cancel_requested() or self._closed:
                        return _cancelled_audio()
            except FileNotFoundError:
                raise
            except Exception as exc:
                synth_error = exc
                if model is not None:
                    pruned = _prune_new_session_keys(model, session_keys_before)
                    if pruned:
                        logger.debug(
                            "Pruned %d stale CosyVoice2 session dict entries after error.", pruned
                        )
                logger.warning("CosyVoice2 synthesis failed: %s", exc)
        finally:
            lock_cm.__exit__(None, None, None)

        # P1-6: Attempt bounded OpenVoice V2 fallback on synthesis error before returning empty.
        if synth_error is not None:
            synth_detail = describe_exception(synth_error)
            if not self._closed:
                try:
                    return self._fallback_synthesize(
                        cleaned,
                        voice_profile=voice_profile,
                        voice_id=voice_id,
                        speed=speed,
                        pitch_shift=clamped_pitch,
                        emotion=emotion,
                        reason=f"CosyVoice2 合成失败（{synth_detail}），已回退到 OpenVoice V2",
                    )
                except Exception as fb_exc:
                    logger.warning("OpenVoice V2 fallback also failed: %s", fb_exc)
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail=f"CosyVoice2 合成失败：{synth_detail}",
            )

        if samples.size == 0:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="CosyVoice2 未返回有效音频",
            )

        samples = apply_fp16_peak_guard(samples, ceiling=FP16_PEAK_CEILING)
        if abs(clamped_pitch) >= 1e-3:
            samples = shift_pitch_formant_preserving(samples, sample_rate, clamped_pitch)
        if any(self.postprocess_options.values()):
            samples, _stats = postprocess_audio(samples, sample_rate, self.postprocess_options)
        samples = apply_fp16_peak_guard(samples, ceiling=1.0)

        duration_sec = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
        backend_label = format_gpu_backend_label(resolved.backend, resolved.vendor)
        if resolved.backend != "cpu":
            device_tag = (
                f"{backend_label} · {resolved.gpu_name}"
                if resolved.gpu_name
                else backend_label
            )
        else:
            device_tag = "CPU 回退" if resolved.used_cpu_fallback else "CPU"
        prec_tag = "FP16" if self.effective_fp16 else "FP32"
        canonical_emo = normalize_cosyvoice_emotion(emotion, strict=False)
        emo_tag = (
            f"，情绪={canonical_emo}:{clamped_intensity:.2f}"
            if (canonical_emo and synth_mode == "instruct2")
            else ""
        )
        mode_detail = (
            f"CosyVoice2-0.5B（{self.language}，{synth_mode}，{device_tag} {prec_tag}{emo_tag}）"
        )
        if device_warning:
            mode_detail = f"{mode_detail}；⚠ {device_warning}"

        return SynthesizedAudio(
            samples=samples,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            voice_id=resolved_voice_id,
            text=cleaned,
            engine_name=ENGINE_NAME_COSYVOICE2,
            blend_applied=False,
            blend_fallback_reason="",
            synthesis_mode_detail=mode_detail,
            backend=resolved.backend,
            device=resolved.device,
            device_name=resolved.gpu_name or "",
            cache_hit=ref_cached,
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
        emotion_intensity: float = DEFAULT_EMOTION_INTENSITY,
        emphasis: Iterable[str] | None = None,
        speaking_style: str | None = None,
        instruction: str | None = None,
        stream: bool = False,
        reference_wav: Path | str | None = None,
        prompt_text: str | None = None,
    ) -> SynthesizedAudio:
        """Non-blocking wrapper around ``synthesize`` using ``asyncio.to_thread``."""
        if self._closed:
            resolved_voice_id = (
                str(getattr(voice_profile, "id", "") or "")
                if voice_profile is not None
                else resolve_legacy_voice_id(voice_id)
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=(text or "").strip(),
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="语音引擎已关闭，本次合成已取消",
            )
        return await asyncio.to_thread(
            self.synthesize,
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            emphasis=emphasis,
            speaking_style=speaking_style,
            instruction=instruction,
            stream=stream,
            reference_wav=reference_wav,
            prompt_text=prompt_text,
        )

    def switch_device(
        self,
        device: str,
        *,
        strict: bool = False,
        gpu_runtime: TorchGPURuntime | None = None,
    ) -> dict[str, Any]:
        """Switch inference device cleanly, unloading GPU weights and speaker caches."""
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
        resolve_inference_device(
            normalized,
            fallback_to_cpu=not strict,
            runtime=runtime,
        )
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self._device_preference = normalized
            self._fallback_to_cpu = not strict
            if gpu_runtime is not None:
                self._gpu_runtime_override = gpu_runtime
            self._resolved_device = None
            self._directml_warned = False
            self._init_failed = False
            self._init_fail_count = 0
            self._init_error = ""
            self._resolve_device(refresh=True)
            self.release_models()
        return self.device_info()

    def set_language(self, language: str) -> str:
        normalized = normalize_tts_language(language, allow_legacy_jp=True)
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self.language = normalized
            if self._explicit_default_prompt_text is None:
                self.default_prompt_text = self._prompt_text_for_language(normalized)
            if self._fallback_engine is not None and hasattr(self._fallback_engine, "set_language"):
                self._fallback_engine.set_language(normalized)
        return normalized

    def set_postprocess_options(self, options: Mapping[str, Any] | None) -> dict[str, bool]:
        normalized = normalize_postprocess_options(options)
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self.postprocess_options = normalized
            if self._fallback_engine is not None and hasattr(
                self._fallback_engine, "set_postprocess_options"
            ):
                self._fallback_engine.set_postprocess_options(normalized)
        return dict(normalized)

    def release_models(self) -> None:
        """Clear ``spk2info``, speaker tensor caches, drop model, and release GPU memory."""
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self._spk_cache.clear()
            self._speaker_tensor_cache.clear()
            model = self._model
            if model is not None:
                frontend = getattr(model, "frontend", None)
                spk2info = getattr(frontend, "spk2info", None)
                if isinstance(spk2info, dict):
                    spk2info.clear()
                if self._injected_model is None:
                    self._model = None
                    del model
            self._wetext_loaded = False
            if self._fallback_engine is not None:
                close_fn = getattr(self._fallback_engine, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
                self._fallback_engine = None
            gc.collect()
            clear_torch_gpu_cache()

    def unload(self) -> None:
        """Alias for ``release_models()``."""
        self.release_models()

    def reload(self) -> bool:
        """Reset error flags & caches so next call re-initializes cleanly."""
        invalidate_gpu_runtime_cache()
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self._closed = False
            self._init_failed = False
            self._init_fail_count = 0
            self._init_failed_at = 0.0
            self._init_error = ""
            self._missing_warned = False
            self._jp_fallback_warned = False
            self._resolved_device = None
            self.release_models()
        return self.is_real_model_ready()

    def close(self) -> None:
        """Dispose engine resources and GPU allocations."""
        with GLOBAL_TTS_ENGINE_LOCK, self._lock:
            self._closed = True
            self.release_models()


__all__ = [
    "COSYVOICE_CHUNK_SILENCE_SEC",
    "COSYVOICE_ENV_FP16",
    "COSYVOICE_ENV_MODEL_DIR",
    "COSYVOICE_ENV_SRC_DIR",
    "COSYVOICE_ENV_WETEXT_DIR",
    "COSYVOICE_MATCHA_MARKER_REL",
    "COSYVOICE_MAX_REF_DURATION_SEC",
    "COSYVOICE_REQUIRED_MODEL_DIRS",
    "COSYVOICE_REQUIRED_MODEL_FILES",
    "COSYVOICE_SAMPLE_RATE",
    "COSYVOICE_TRIM_REF_DURATION_SEC",
    "CosyVoiceTTSEngine",
    "DEFAULT_PROMPT_TEXT",
    "DEFAULT_PROMPT_TEXT_EN",
    "ENGINE_NAME_COSYVOICE2",
    "FP16_PEAK_CEILING",
    "MISSING_COSYVOICE_MESSAGE",
    "SPEAKER_ONLY_KEYS",
    "SUPPORTED_LANGUAGES",
    "apply_fp16_peak_guard",
    "apply_local_wetext_frontend",
    "apply_onnxruntime_provider_shim",
    "apply_torchaudio_load_wav_shim",
    "is_cosyvoice_model_ready",
    "is_cosyvoice_runtime_ready",
    "is_cosyvoice_source_ready",
]
