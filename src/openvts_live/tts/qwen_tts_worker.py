"""Isolated sidecar worker process for Qwen3-TTS 1.7B (``xhigh`` tier).

Designed to run inside a dedicated Python venv containing ``qwen-tts==0.1.1``,
``transformers==4.57.3``, and ``accelerate==1.12.0`` while reusing system or
venv PyTorch (CUDA / AMD ROCm / CPU) without disturbing the host interpreter's
``transformers`` version.

Can be executed either as:
- ``<qwen_venv_python> -m openvts_live.tts.qwen_tts_worker``
- ``<qwen_venv_python> <path_to_qwen_tts_worker.py>``

Wire protocol: newline-delimited JSON on stdin/stdout. Real ``sys.stdout`` is
captured at module entry and redirected to ``sys.stderr`` before importing
``torch`` / ``transformers`` / ``qwen_tts`` / ``sox`` so stray prints or
warnings never corrupt protocol framing.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import sys
import tempfile
import time
import wave
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

# Capture real protocol stdout immediately and redirect normal stdout to stderr.
_PROTOCOL_OUT = sys.stdout
_IS_MAIN = __name__ == "__main__"
if _IS_MAIN:
    sys.stdout = sys.stderr

# Silence noisy missing-SoX warnings emitted by optional audio dependencies.
logging.getLogger("sox").setLevel(logging.ERROR)
logger = logging.getLogger("openvts_live.tts.qwen_tts_worker")

DEFAULT_CUSTOM_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
PROMPT_CACHE_MAX_ITEMS = 16
PREVIEW_FEATURE_CACHE_MAX_ITEMS = 8
FROZEN_PROMPT_CACHE_MAX_ITEMS = 16
LOW_VRAM_SINGLE_RESIDENT_THRESHOLD_MB = 16384
_STEREO_ALIGNED_CORR_THRESHOLD = 0.95
_VOICE_FEATURES_MOD: Any | None = None

_STABILITY_PROFILES: dict[str, dict[str, Any]] = {
    "natural": {},
    "balanced": {
        "do_sample": True,
        "temperature": 0.70,
        "top_p": 0.88,
        "repetition_penalty": 1.05,
        "subtalker_dosample": True,
        "subtalker_temperature": 0.60,
        "subtalker_top_p": 0.85,
    },
    "strict": {
        "do_sample": True,
        "temperature": 0.55,
        "top_p": 0.82,
        "repetition_penalty": 1.05,
        "subtalker_dosample": True,
        "subtalker_temperature": 0.45,
        "subtalker_top_p": 0.80,
    },
}


def _load_voice_features() -> Any:
    """Import sibling ``voice_features`` whether launched as module or standalone script."""
    global _VOICE_FEATURES_MOD
    if _VOICE_FEATURES_MOD is not None:
        return _VOICE_FEATURES_MOD
    try:
        from openvts_live.tts import voice_features as vf  # noqa: PLC0415

        _VOICE_FEATURES_MOD = vf
        return vf
    except Exception:
        pass
    sibling = Path(__file__).resolve().with_name("voice_features.py")
    spec = importlib.util.spec_from_file_location("openvts_live_voice_features", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to locate voice_features.py next to {__file__}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _VOICE_FEATURES_MOD = module
    return module


def _stereo_to_mono_safe_local(samples: Any, sample_rate: int = 24000) -> Any:
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    if arr.shape[1] == 1:
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    if arr.shape[1] == 2:
        n_samples = int(arr.shape[0])
        left = arr[:, 0].astype(np.float64, copy=False)
        right = arr[:, 1].astype(np.float64, copy=False)
        e_l_full = float(np.dot(left, left))
        e_r_full = float(np.dot(right, right))
        if e_l_full <= 1e-12 and e_r_full <= 1e-12:
            return np.zeros(n_samples, dtype=np.float32)
        if e_l_full <= 1e-12:
            return np.ascontiguousarray(arr[:, 1], dtype=np.float32)
        if e_r_full <= 1e-12:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32)

        sr = max(1, int(sample_rate))
        frame_len = max(256, int(round(sr * 0.1)))
        max_active_frames = 100
        if n_samples <= frame_len:
            l_seg, r_seg = left, right
        else:
            n_full = n_samples // frame_len
            full_end = n_full * frame_len
            l_blocks = left[:full_end].reshape(n_full, frame_len)
            r_blocks = right[:full_end].reshape(n_full, frame_len)
            frame_e = np.einsum("ij,ij->i", l_blocks, l_blocks) + np.einsum(
                "ij,ij->i", r_blocks, r_blocks
            )
            if full_end < n_samples:
                l_tail = left[full_end:]
                r_tail = right[full_end:]
                tail_e = float(np.dot(l_tail, l_tail) + np.dot(r_tail, r_tail))
                frame_e = np.append(frame_e, tail_e)
            peak_e = float(np.max(frame_e))
            active_idx = np.flatnonzero(frame_e >= max(1e-12, peak_e * 0.01))
            if active_idx.size == 0:
                active_idx = np.array([int(np.argmax(frame_e))], dtype=np.intp)
            elif active_idx.size > max_active_frames:
                top_order = np.argpartition(frame_e[active_idx], -max_active_frames)[
                    -max_active_frames:
                ]
                active_idx = np.sort(active_idx[top_order])
            l_seg = np.concatenate(
                [
                    left[int(i) * frame_len : min(n_samples, (int(i) + 1) * frame_len)]
                    for i in active_idx
                ]
            )
            r_seg = np.concatenate(
                [
                    right[int(i) * frame_len : min(n_samples, (int(i) + 1) * frame_len)]
                    for i in active_idx
                ]
            )

        e_l_seg = float(np.dot(l_seg, l_seg))
        e_r_seg = float(np.dot(r_seg, r_seg))
        if e_l_seg <= 1e-12 or e_r_seg <= 1e-12:
            chosen = arr[:, 0] if e_l_full >= e_r_full else arr[:, 1]
            return np.ascontiguousarray(chosen, dtype=np.float32)

        lz = l_seg - float(np.mean(l_seg))
        rz = r_seg - float(np.mean(r_seg))
        denom = float(np.linalg.norm(lz) * np.linalg.norm(rz))
        corr = float(np.dot(lz, rz) / denom) if denom > 1e-12 else 1.0
        if corr >= _STEREO_ALIGNED_CORR_THRESHOLD:
            return np.ascontiguousarray(0.5 * (left + right), dtype=np.float32)
        chosen = arr[:, 0] if e_l_full >= e_r_full else arr[:, 1]
        return np.ascontiguousarray(chosen, dtype=np.float32)
    dom = int(np.argmax(np.sum(arr.astype(np.float64) ** 2, axis=0)))
    return np.ascontiguousarray(arr[:, dom], dtype=np.float32)


def _tensor_to_numpy(value: Any, *, dtype: Any) -> Any:
    import numpy as np  # noqa: PLC0415

    if value is None:
        return None
    if hasattr(value, "detach"):
        tensor = value.detach()
        # GPU models load in torch.bfloat16 / float16 which NumPy does not support
        # natively; upcast floating tensors to float32 losslessly while preserving
        # integer tensors (such as ICL ref_code int64) untouched.
        is_floating_fn = getattr(tensor, "is_floating_point", None)
        want_float = (
            bool(is_floating_fn())
            if callable(is_floating_fn)
            else (dtype is not None and np.dtype(dtype).kind == "f")
        )
        if want_float and callable(getattr(tensor, "float", None)):
            tensor = tensor.float()
        arr = tensor.cpu().numpy()
    else:
        arr = np.asarray(value)
    return np.ascontiguousarray(arr, dtype=dtype)


def _numpy_to_model_tensor(
    arr: Any,
    *,
    torch_mod: Any,
    device: str,
    dtype: Any,
) -> Any:
    if torch_mod is None or not callable(getattr(torch_mod, "from_numpy", None)):
        return arr
    tensor = torch_mod.from_numpy(arr.copy())
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if device:
        with contextlib.suppress(Exception):
            tensor = tensor.to(device=device)
    return tensor


def _explicit_named_params(fn: Any) -> set[str]:
    if not callable(fn):
        return set()
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return set()
    return {
        name
        for name, param in params.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


def _resolve_sampling_kwargs(
    fn: Any,
    *,
    model: Any | None = None,
    stability_mode: str,
    sampling_overrides: Mapping[str, Any] | None = None,
    allow_forwarded: bool = False,
) -> dict[str, Any]:
    """Build generation sampling kwargs verified against ``fn`` and its forwarding chain.

    In ``qwen-tts==0.1.1``, ``Qwen3TTSModel.generate_voice_clone`` and
    ``generate_custom_voice`` accept ``**kwargs`` and forward them through
    ``model._merge_generate_kwargs`` into ``model.model.generate``. Inspecting
    explicit named parameters along that verified forwarding chain allows known
    sampling parameters to work on real ``qwen-tts`` without blindly forwarding
    arbitrary unknown keys on older or unrelated implementations.
    """
    mode = (stability_mode or "natural").strip().lower()
    desired = dict(_STABILITY_PROFILES.get(mode, {}))
    if isinstance(sampling_overrides, Mapping):
        for key, value in sampling_overrides.items():
            if value is not None:
                desired[str(key)] = value
    if not desired:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    direct_names = {
        name
        for name, param in params.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    forwarded_names: set[str] = set()
    if accepts_var_kw and not allow_forwarded and model is not None:
        forwarded_names |= _explicit_named_params(getattr(model, "_merge_generate_kwargs", None))
        inner_model = getattr(model, "model", None)
        forwarded_names |= _explicit_named_params(getattr(inner_model, "generate", None))

    filtered: dict[str, Any] = {}
    for key, value in desired.items():
        if key in direct_names or (
            accepts_var_kw and (allow_forwarded or key in forwarded_names)
        ):
            filtered[key] = value
    return filtered


def _is_sampling_kwarg_type_error(
    exc: TypeError,
    applied_sampling: Mapping[str, Any],
) -> bool:
    """Return True only when ``exc`` indicates rejected sampling keyword arguments."""
    if not applied_sampling:
        return False
    msg = str(exc).lower()
    if "unexpected keyword argument" in msg or "got multiple values for keyword argument" in msg:
        return True
    if "unexpected sampling kwarg" in msg or "not a valid keyword" in msg:
        return True
    return any(
        key.lower() in msg and ("keyword" in msg or "argument" in msg or "kwarg" in msg)
        for key in applied_sampling
    )


def _apply_generation_seed(torch_mod: Any, seed: int | None) -> int | None:
    if seed is None:
        return None
    try:
        seed_int = int(seed)
    except (TypeError, ValueError):
        return None
    if torch_mod is not None:
        manual_seed = getattr(torch_mod, "manual_seed", None)
        if callable(manual_seed):
            with contextlib.suppress(Exception):
                manual_seed(seed_int)
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None:
            cuda_seed = getattr(cuda_mod, "manual_seed_all", None)
            if callable(cuda_seed):
                with contextlib.suppress(Exception):
                    if cuda_mod.is_available():
                        cuda_seed(seed_int)
    return seed_int

_LANG_TO_QWEN: dict[str, str] = {
    "ZH": "Chinese",
    "CHINESE": "Chinese",
    "EN": "English",
    "ENGLISH": "English",
    "JP": "Japanese",
    "JA": "Japanese",
    "JAPANESE": "Japanese",
    "AUTO": "Auto",
}

_DEFAULT_SPEAKER_BY_LANG: dict[str, str] = {
    "Chinese": "Vivian",
    "Japanese": "Ono_Anna",
    "English": "Ryan",
    "Auto": "Vivian",
}


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _map_language(lang: str | None) -> str:
    key = (lang or "ZH").strip().upper()
    return _LANG_TO_QWEN.get(key, "Auto")


def _detect_torch_info(torch_mod: Any, requested_device: str) -> dict[str, Any]:
    """Inspect PyTorch accelerator state inside the worker interpreter."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_ok = bool(cuda_mod is not None and cuda_mod.is_available())
    hip_version = getattr(getattr(torch_mod, "version", None), "hip", None)
    cuda_version = getattr(getattr(torch_mod, "version", None), "cuda", None)
    backend = "cpu"
    device = "cpu"
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None

    req = (requested_device or "gpu").strip().lower()
    want_cpu = req == "cpu"

    if cuda_ok and not want_cpu:
        backend = "rocm" if hip_version else "cuda"
        idx = 0
        if ":" in req:
            parts = req.split(":", 1)
            if parts[1].isdigit():
                idx = int(parts[1])
        try:
            count = int(cuda_mod.device_count())
        except Exception:
            count = 1
        if idx >= max(1, count):
            idx = 0
        device = f"cuda:{idx}"
        with contextlib.suppress(Exception):
            gpu_name = str(cuda_mod.get_device_name(idx))
        with contextlib.suppress(Exception):
            props = cuda_mod.get_device_properties(idx)
            vram_total_mb = int(props.total_memory // (1024 * 1024))
        with contextlib.suppress(Exception):
            free_bytes, total_bytes = cuda_mod.mem_get_info(idx)
            vram_free_mb = int(free_bytes // (1024 * 1024))
            if vram_total_mb is None:
                vram_total_mb = int(total_bytes // (1024 * 1024))

    return {
        "backend": backend,
        "device": device,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "torch_version": str(getattr(torch_mod, "__version__", "")),
        "hip_version": str(hip_version) if hip_version else None,
        "cuda_version": str(cuda_version) if cuda_version else None,
    }


def _device_fallback_warning(requested_device: str, info: dict[str, Any]) -> str:
    requested = (requested_device or "").strip().lower()
    actual = str(info.get("backend") or "cpu").strip().lower()
    if not requested or requested == "cpu":
        return ""
    if requested == "auto":
        requested = "gpu"
    if requested == "gpu":
        matches = actual in ("cuda", "rocm")
    elif requested.startswith("cuda"):
        matches = actual == "cuda"
    elif requested.startswith("rocm") or requested.startswith("hip"):
        matches = actual == "rocm"
    else:
        matches = actual != "cpu"
    if matches and actual != "cpu":
        return ""
    if actual == "cpu":
        return (
            "请求使用显卡加速，但超高档推理实际回落到 CPU，生成会明显变慢；"
            "请检查 PyTorch 显卡后端和驱动，或明确选择 CPU。"
        )
    return f"请求的推理后端为 {requested_device}，实际使用 {actual}。"


@contextlib.contextmanager
def _rocm_miopen_context(torch_mod: Any, backend: str) -> Iterator[None]:
    """Apply MIOpen toggle on AMD ROCm controlled by ``OPENVTS_QWEN_ROCM_USE_MIOPEN``.

    Benchmarked on AMD Radeon AI PRO R9700 (gfx1201): ``cudnn.enabled=False``
    is 2.05x faster on cold synth and 1.21x faster on warm avg than ``True``.
    """
    if backend != "rocm" or torch_mod is None:
        yield
        return

    use_miopen = _env_truthy("OPENVTS_QWEN_ROCM_USE_MIOPEN", default=False)
    cudnn = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
    if cudnn is None or not hasattr(cudnn, "enabled"):
        yield
        return

    flags_fn = getattr(cudnn, "flags", None)
    if callable(flags_fn):
        with flags_fn(enabled=use_miopen):
            yield
        return

    prev = cudnn.enabled
    cudnn.enabled = use_miopen
    try:
        yield
    finally:
        cudnn.enabled = prev


def _write_wav_file(path: Path, wav_array: Any, sample_rate: int) -> None:
    """Write mono PCM16 WAV to ``path`` so stdlib ``wave.open`` fallback always decodes it."""
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(wav_array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] <= 2 else arr.mean(axis=1)
    arr = np.ascontiguousarray(
        np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0),
        dtype=np.float32,
    )
    if arr.size == 0:
        raise ValueError("Cannot write empty audio waveform")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf  # noqa: PLC0415

        sf.write(str(path), arr, int(sample_rate), subtype="PCM_16")
        return
    except ImportError:
        pass

    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def _extract_first_audio(result: Any) -> tuple[Any, int]:
    """Normalize and validate ``(wavs, sr)`` return value from Qwen3-TTS generation."""
    import numpy as np  # noqa: PLC0415

    if not (isinstance(result, tuple) and len(result) == 2):
        raise ValueError(f"Unexpected Qwen3-TTS output shape: {type(result).__name__}")
    wavs, sr = result
    sr_int = int(sr)
    if sr_int <= 0:
        raise ValueError(f"Invalid Qwen3-TTS sample rate: {sr_int}")
    if isinstance(wavs, (list, tuple)):
        if len(wavs) == 0:
            raise ValueError("Qwen3-TTS returned an empty audio list")
        wav = wavs[0]
    else:
        wav = wavs
    if wav is None:
        raise ValueError("Qwen3-TTS returned None waveform")
    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Qwen3-TTS returned zero-length audio")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Qwen3-TTS returned non-finite audio samples")
    if float(np.max(np.abs(arr))) < 1e-7:
        raise ValueError("Qwen3-TTS returned all-zero silent audio")
    return arr, sr_int


def _normalize_pyav_audio_frame(out_frame: Any, *, is_stereo: bool) -> Any:
    """Normalize a PyAV resampled audio frame (planar or packed, any length) to float32."""
    import numpy as np  # noqa: PLC0415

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


def _has_riff_wave_header(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
        return len(hdr) >= 12 and hdr[:4] in (b"RIFF", b"RF64") and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def _read_pcm_wav_local(path: Path) -> tuple[Any, int, int]:
    """Read uncompressed PCM WAV via stdlib ``wave`` returning ``(samples, sr, channels)``."""
    import numpy as np  # noqa: PLC0415

    with wave.open(str(path), "rb") as wf:
        channels = int(wf.getnchannels())
        width = int(wf.getsampwidth())
        rate = int(wf.getframerate())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)
    if not raw or n_frames <= 0 or rate <= 0 or channels <= 0:
        raise ValueError("Empty WAV file")
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = np.where(values & 0x800000, values | ~0xFFFFFF, values)
        data = values.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        return data.reshape(-1, channels), rate, channels
    return data.reshape(-1), rate, 1


def _reference_audio(path: Path) -> str | tuple[Any, int]:
    """Decode non-WAV / pseudo-WAV / stereo WAV safely without requiring system ffmpeg.

    Inspects actual container bytes instead of trusting the filename extension so
    AAC/MP4 files renamed to ``.wav`` are decoded via PyAV, true mono WAV files
    keep their fast path, and stereo WAV files get comb-filter-safe downmixing.
    """
    import numpy as np  # noqa: PLC0415

    if _has_riff_wave_header(path):
        try:
            arr, sr, channels = _read_pcm_wav_local(path)
            if channels <= 1:
                return str(path)
            mono = _stereo_to_mono_safe_local(arr, sr)
            if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-7:
                raise ValueError("录音中没有可用的音频，请更换素材。")
            return mono, sr
        except wave.Error:
            # May be IEEE float WAV or compressed codec inside RIFF; try soundfile first.
            try:
                import soundfile as sf  # noqa: PLC0415

                sf_arr, sf_sr = sf.read(str(path), dtype="float32", always_2d=False)
                sf_np = np.asarray(sf_arr, dtype=np.float32)
                if sf_np.ndim == 1:
                    return str(path)
                mono = _stereo_to_mono_safe_local(sf_np, int(sf_sr))
                if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-7:
                    raise ValueError("录音中没有可用的音频，请更换素材。")
                return mono, int(sf_sr)
            except Exception:
                pass
        except ValueError:
            raise
        except Exception:
            pass

    try:
        import av  # noqa: PLC0415
    except ImportError:
        # Older installations can still use librosa's system ffmpeg backend.
        return str(path)

    chunks: list[Any] = []
    resampler: Any = None
    use_stereo = False

    def _collect(parts: Any, stereo_flag: bool) -> None:
        if parts is None:
            return
        if not isinstance(parts, (list, tuple)):
            parts = [parts]
        for part in parts:
            norm = _normalize_pyav_audio_frame(part, is_stereo=stereo_flag)
            if norm.size:
                chunks.append(norm)

    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("录音中没有可用的音频，请更换素材。")
            stream = audio_streams[0]
            stream_channels = int(
                getattr(stream, "channels", 0)
                or getattr(getattr(stream, "codec_context", None), "channels", 0)
                or 0
            )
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
                        rate=24000,
                    )
                _collect(resampler.resample(frame), use_stereo)
            if resampler is not None:
                _collect(resampler.resample(None), use_stereo)
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ValueError(
            f"无法解码参考音频文件（{path.suffix or '未知格式'}）：{path.name}。（{detail}）"
        ) from exc
    if not chunks:
        raise ValueError("录音中没有可用的音频，请更换素材。")
    combined = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    samples = _stereo_to_mono_safe_local(combined, 24000)
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-7:
        raise ValueError("录音中没有可用的音频，请更换素材。")
    return samples, 24000


def _extract_prompt_item(raw_prompt: Any) -> Any:
    if isinstance(raw_prompt, (list, tuple)):
        if not raw_prompt:
            raise ValueError("create_voice_clone_prompt returned an empty list")
        return raw_prompt[0]
    return raw_prompt


def _blend_embeddings(items: list[Any], weights: list[float], torch_mod: Any) -> Any:
    """Compute weighted L2-normalized mean of ``ref_spk_embedding`` tensors."""
    import numpy as np  # noqa: PLC0415

    for w in weights:
        if not math.isfinite(float(w)) or float(w) < 0.0:
            raise ValueError(f"Invalid non-finite or negative blend weight: {w!r}")

    total_w = sum(float(w) for w in weights)
    if total_w <= 0.0:
        norm_weights = [1.0 / len(weights)] * len(weights)
    else:
        norm_weights = [float(w) / total_w for w in weights]

    first_emb = items[0].ref_spk_embedding
    is_torch_tensor = torch_mod is not None and isinstance(first_emb, torch_mod.Tensor)
    if is_torch_tensor:
        target_device = first_emb.device
        target_dtype = first_emb.dtype
        acc = None
        orig_norm_sum = 0.0
        for item, w in zip(items, norm_weights, strict=True):
            emb = item.ref_spk_embedding.detach().to(device=target_device, dtype=torch_mod.float32)
            emb_norm = torch_mod.linalg.norm(emb).clamp(min=1e-8)
            orig_norm_sum += w * float(emb_norm.item())
            unit = emb / emb_norm
            term = unit * w
            acc = term if acc is None else acc + term
        assert acc is not None
        acc_norm = torch_mod.linalg.norm(acc).clamp(min=1e-8)
        blended = (acc / acc_norm) * orig_norm_sum
        return blended.to(dtype=target_dtype)

    # NumPy fallback (e.g. mocked tests without GPU tensors)
    acc_np = None
    orig_norm_sum = 0.0
    for item, w in zip(items, norm_weights, strict=True):
        arr = np.asarray(item.ref_spk_embedding, dtype=np.float32)
        emb_norm = max(float(np.linalg.norm(arr)), 1e-8)
        orig_norm_sum += w * emb_norm
        term = (arr / emb_norm) * w
        acc_np = term if acc_np is None else acc_np + term
    assert acc_np is not None
    acc_norm = max(float(np.linalg.norm(acc_np)), 1e-8)
    return (acc_np / acc_norm) * orig_norm_sum


class QwenWorkerState:
    """Lazy model manager, prompt LRU cache, and RPC dispatcher."""

    def __init__(
        self,
        *,
        custom_model_id: str | None = None,
        base_model_id: str | None = None,
        requested_device: str | None = None,
        attn_impl: str | None = None,
        single_resident: bool | None = None,
        model_loader: Callable[..., Any] | None = None,
        prompt_item_cls: type[Any] | None = None,
        torch_module: Any | None = None,
        progress_reporter: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.custom_model_id = (
            custom_model_id
            or os.environ.get("OPENVTS_QWEN_CUSTOM_MODEL_ID", "").strip()
            or DEFAULT_CUSTOM_MODEL_ID
        )
        self.base_model_id = (
            base_model_id
            or os.environ.get("OPENVTS_QWEN_BASE_MODEL_ID", "").strip()
            or DEFAULT_BASE_MODEL_ID
        )
        self.requested_device = (
            requested_device
            or os.environ.get("OPENVTS_QWEN_DEVICE", "").strip()
            or "gpu"
        )
        self.attn_impl = (
            attn_impl
            or os.environ.get("OPENVTS_QWEN_ATTN_IMPL", "").strip()
            or "sdpa"
        )
        self.single_resident = (
            _env_truthy("OPENVTS_QWEN_SINGLE_RESIDENT", default=False)
            if single_resident is None
            else bool(single_resident)
        )
        self._model_loader = model_loader
        self._prompt_item_cls = prompt_item_cls
        self._torch_mod = torch_module
        self._custom_model: Any | None = None
        self._base_model: Any | None = None
        self._custom_model_id_loaded = ""
        self._base_model_id_loaded = ""
        self._device_warning_logged = False
        self._progress_reporter = progress_reporter
        self._active_request_id: Any = None
        self._device_info: dict[str, Any] | None = None
        self._prompt_cache: OrderedDict[tuple[str, str, bool], Any] = OrderedDict()
        self._preview_feature_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._frozen_prompt_cache: OrderedDict[
            tuple[str, int, int, str], tuple[Any, str, str]
        ] = OrderedDict()
        self._should_exit = False

    def _emit_progress(self, stage: str, message: str, **fields: Any) -> None:
        reporter = self._progress_reporter
        if reporter is None:
            return
        payload = {
            "id": self._active_request_id,
            "event": "stage",
            "stage": stage,
            "message": message,
        }
        for key, value in fields.items():
            if value is not None and value != "":
                payload[key] = value
        with contextlib.suppress(Exception):
            reporter(payload)

    def _device_warning(self) -> str:
        return _device_fallback_warning(self.requested_device, self._get_device_info())

    def _maybe_log_device_warning(self, info: dict[str, Any]) -> str:
        warning = _device_fallback_warning(self.requested_device, info)
        if warning and not self._device_warning_logged:
            self._device_warning_logged = True
            logger.warning(
                "Qwen3-TTS requested_device=%s but resolved backend=%s device=%s",
                self.requested_device,
                info.get("backend"),
                info.get("device"),
            )
        return warning

    def _get_torch(self) -> Any:
        if self._torch_mod is None:
            import torch  # noqa: PLC0415

            self._torch_mod = torch
        return self._torch_mod

    def _get_device_info(self) -> dict[str, Any]:
        if self._device_info is None:
            self._device_info = _detect_torch_info(self._get_torch(), self.requested_device)
        return self._device_info

    def _current_vram_mb(self) -> tuple[int | None, int | None]:
        torch_mod = self._torch_mod
        if torch_mod is None:
            return None, None
        info = self._device_info or {}
        if info.get("backend") == "cpu":
            return 0, 0
        try:
            cuda_mod = torch_mod.cuda
            idx = 0
            dev = str(info.get("device") or "cuda:0")
            if ":" in dev and dev.split(":", 1)[1].isdigit():
                idx = int(dev.split(":", 1)[1])
            alloc = int(cuda_mod.memory_allocated(idx) // (1024 * 1024))
            peak = int(cuda_mod.max_memory_allocated(idx) // (1024 * 1024))
            return alloc, peak
        except Exception:
            return None, None

    def _should_evict_other(self) -> bool:
        if self.single_resident:
            return True
        info = self._get_device_info()
        if info.get("backend") == "cpu":
            return True
        total = info.get("vram_total_mb")
        if total is None:
            return True
        return int(total) < LOW_VRAM_SINGLE_RESIDENT_THRESHOLD_MB

    def _unload_model(self, mode: str) -> None:
        if mode == "custom_voice":
            self._custom_model = None
            self._custom_model_id_loaded = ""
        elif mode == "base":
            self._base_model = None
            self._base_model_id_loaded = ""
            self._prompt_cache.clear()
            self._preview_feature_cache.clear()
            self._frozen_prompt_cache.clear()
        gc.collect()
        if self._torch_mod is not None:
            with contextlib.suppress(Exception):
                if self._torch_mod.cuda.is_available():
                    self._torch_mod.cuda.empty_cache()

    def _load_model_via_qwen(self, model_id: str, device: str, dtype: Any) -> Any:
        from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

        kwargs: dict[str, Any] = {"device_map": device}
        if self.attn_impl:
            kwargs["attn_implementation"] = self.attn_impl
        try:
            sig = inspect.signature(Qwen3TTSModel.from_pretrained)
            if "dtype" in sig.parameters:
                kwargs["dtype"] = dtype
            elif "torch_dtype" in sig.parameters:
                kwargs["torch_dtype"] = dtype
            else:
                kwargs["dtype"] = dtype
        except (TypeError, ValueError):
            kwargs["dtype"] = dtype
        return Qwen3TTSModel.from_pretrained(model_id, **kwargs)

    def _ensure_model(self, mode: str, model_id_override: str = "") -> tuple[Any, str, float]:
        t0 = time.perf_counter()
        info = self._get_device_info()
        backend = str(info.get("backend") or "cpu")
        device = str(info.get("device") or "cpu")
        warning = self._maybe_log_device_warning(info)
        if mode == "custom_voice":
            target_id = model_id_override.strip() or self.custom_model_id
            if self._custom_model is not None and self._custom_model_id_loaded == target_id:
                self._emit_progress(
                    "model_reuse",
                    "正在复用已加载的超高档模型…",
                    backend=backend,
                    device=device,
                    device_name=str(info.get("gpu_name") or ""),
                    requested_device=self.requested_device,
                    cache_kind="model",
                    cache_hit=True,
                    warning=warning,
                )
                return self._custom_model, target_id, 0.0
            if self._custom_model is not None:
                self._unload_model("custom_voice")
            if self._base_model is not None and self._should_evict_other():
                self._unload_model("base")
        else:
            target_id = model_id_override.strip() or self.base_model_id
            if self._base_model is not None and self._base_model_id_loaded == target_id:
                self._emit_progress(
                    "model_reuse",
                    "正在复用已加载的超高档模型…",
                    backend=backend,
                    device=device,
                    device_name=str(info.get("gpu_name") or ""),
                    requested_device=self.requested_device,
                    cache_kind="model",
                    cache_hit=True,
                    warning=warning,
                )
                return self._base_model, target_id, 0.0
            if self._base_model is not None:
                self._unload_model("base")
            if self._custom_model is not None and self._should_evict_other():
                self._unload_model("custom_voice")

        torch_mod = self._get_torch()
        dtype = torch_mod.bfloat16 if info["backend"] != "cpu" else torch_mod.float32

        mode_label = "声音克隆" if mode == "base" else "内置声音"
        self._emit_progress(
            "model_load",
            f"正在加载超高档{mode_label}模型（首次较慢）…",
            backend=backend,
            device=device,
            device_name=str(info.get("gpu_name") or ""),
            requested_device=self.requested_device,
            cache_kind="model",
            cache_hit=False,
            warning=warning,
        )

        if self._model_loader is not None:
            model = self._model_loader(
                mode=mode,
                model_id=target_id,
                device=device,
                dtype=dtype,
                attn_implementation=self.attn_impl,
            )
        else:
            model = self._load_model_via_qwen(target_id, device, dtype)

        if mode == "custom_voice":
            self._custom_model = model
            self._custom_model_id_loaded = target_id
        else:
            self._base_model = model
            self._base_model_id_loaded = target_id
        load_ms = (time.perf_counter() - t0) * 1000.0
        self._emit_progress(
            "model_loaded",
            "超高档语音模型已加载…",
            backend=backend,
            device=device,
            device_name=str(info.get("gpu_name") or ""),
            requested_device=self.requested_device,
            cache_kind="model",
            cache_hit=False,
            warning=warning,
            elapsed_ms=round(load_ms, 2),
        )
        return model, target_id, load_ms

    def _resolve_speaker(self, model: Any, requested: str, qwen_lang: str) -> str:
        fallback = _DEFAULT_SPEAKER_BY_LANG.get(qwen_lang, "Vivian")
        supported: list[str] = []
        getter = getattr(model, "get_supported_speakers", None)
        if callable(getter):
            with contextlib.suppress(Exception):
                raw = getter()
                if raw:
                    supported = [str(s) for s in raw]
        if not supported:
            return (requested or fallback).strip() or fallback

        req_clean = (requested or "").strip()
        if req_clean:
            for item in supported:
                if item.lower() == req_clean.lower():
                    return item
        for item in supported:
            if item.lower() == fallback.lower():
                return item
        return supported[0]

    def _get_or_create_prompt(
        self,
        model: Any,
        audio_path: Path,
        ref_text: str,
        x_vector_only: bool,
        *,
        progress: Callable[[bool], None] | None = None,
    ) -> tuple[Any, bool]:
        file_hash = _sha256_file(audio_path)
        text_hash = _sha256_text(ref_text if not x_vector_only else "")
        key = (file_hash, text_hash, bool(x_vector_only))
        cached = self._prompt_cache.get(key)
        if cached is not None:
            self._prompt_cache.move_to_end(key)
            if progress is not None:
                progress(True)
            return cached, True

        if progress is not None:
            progress(False)

        kwargs: dict[str, Any] = {
            "ref_audio": _reference_audio(audio_path),
            "x_vector_only_mode": bool(x_vector_only),
        }
        if not x_vector_only and ref_text:
            kwargs["ref_text"] = ref_text

        try:
            raw_prompt = model.create_voice_clone_prompt(**kwargs)
        except Exception as exc:
            if type(exc).__name__ == "NoBackendError":
                raise ValueError("缺少录音解码组件，请修复超高档语音或换用 WAV 文件。") from exc
            raise
        item = _extract_prompt_item(raw_prompt)
        self._prompt_cache[key] = item
        self._prompt_cache.move_to_end(key)
        while len(self._prompt_cache) > PROMPT_CACHE_MAX_ITEMS:
            self._prompt_cache.popitem(last=False)
        return item, False

    def _build_prompt_item(
        self,
        *,
        ref_spk_embedding: Any,
        ref_code: Any = None,
        x_vector_only_mode: bool = True,
        icl_mode: bool = False,
        ref_text: str = "",
    ) -> Any:
        cls = self._prompt_item_cls
        if cls is None:
            from qwen_tts import VoiceClonePromptItem  # noqa: PLC0415

            cls = VoiceClonePromptItem
        kwargs: dict[str, Any] = {
            "ref_code": ref_code,
            "ref_spk_embedding": ref_spk_embedding,
            "x_vector_only_mode": bool(x_vector_only_mode),
            "icl_mode": bool(icl_mode),
        }
        if ref_text:
            with contextlib.suppress(TypeError, ValueError):
                sig = inspect.signature(cls)
                if "ref_text" in sig.parameters:
                    kwargs["ref_text"] = ref_text
        return cls(**kwargs)

    def _build_blended_prompt_item(self, blended_emb: Any) -> Any:
        return self._build_prompt_item(
            ref_spk_embedding=blended_emb,
            ref_code=None,
            x_vector_only_mode=True,
            icl_mode=False,
        )

    def _remember_preview_feature(
        self,
        *,
        model_fp: str,
        recipe_digest: str,
        prompt_item: Any,
        clone_mode: str,
        ref_text: str,
        model_id: str,
    ) -> None:
        if not model_fp or not recipe_digest:
            return
        key = (model_fp, recipe_digest)
        self._preview_feature_cache[key] = {
            "prompt_item": prompt_item,
            "clone_mode": clone_mode,
            "ref_text": ref_text,
            "model_id": model_id,
            "model_fingerprint": model_fp,
        }
        self._preview_feature_cache.move_to_end(key)
        while len(self._preview_feature_cache) > PREVIEW_FEATURE_CACHE_MAX_ITEMS:
            self._preview_feature_cache.popitem(last=False)

    def _load_frozen_prompt(
        self,
        frozen_path: Path,
        *,
        model_fp: str,
        expected_fp: str,
        device: str,
        torch_mod: Any,
    ) -> tuple[Any, str, bool]:
        vf = _load_voice_features()
        if not frozen_path.is_file():
            raise vf.FrozenFeatureMissingError(
                f"Frozen voice feature missing: {frozen_path}",
                user_message="已固化的声线特征文件缺失，请重新导入参考音频或更换声线。",
            )
        st = frozen_path.stat()
        active_fp = expected_fp or model_fp
        cache_key = (str(frozen_path), int(st.st_mtime_ns), int(st.st_size), active_fp)
        cached = self._frozen_prompt_cache.get(cache_key)
        if cached is not None:
            self._frozen_prompt_cache.move_to_end(cache_key)
            item, clone_mode, _ref_text = cached
            return item, clone_mode, True

        loaded = vf.load_and_verify_frozen_feature(
            frozen_path,
            expected_model_fingerprint=active_fp or None,
            expected_engine_family=vf.QWEN_ENGINE_FAMILY,
        )
        ref = loaded["feature_ref"]
        emb_np = loaded["ref_spk_embedding"]
        code_np = loaded["ref_code"]
        ref_text = str(loaded.get("ref_text") or "")

        is_gpu = device != "cpu" and device != ""
        target_dtype = (
            getattr(torch_mod, "bfloat16", None)
            if (is_gpu and torch_mod is not None)
            else getattr(torch_mod, "float32", None)
        )
        emb_val = _numpy_to_model_tensor(
            emb_np,
            torch_mod=torch_mod,
            device=device if is_gpu else "cpu",
            dtype=target_dtype,
        )
        code_val: Any = None
        if code_np is not None:
            code_dtype = getattr(torch_mod, "long", None)
            code_val = _numpy_to_model_tensor(
                code_np,
                torch_mod=torch_mod,
                device=device if is_gpu else "cpu",
                dtype=code_dtype,
            )

        is_icl = ref.clone_mode == "icl" and code_val is not None
        item = self._build_prompt_item(
            ref_spk_embedding=emb_val,
            ref_code=code_val if is_icl else None,
            x_vector_only_mode=not is_icl,
            icl_mode=is_icl,
            ref_text=ref_text if is_icl else "",
        )
        self._frozen_prompt_cache[cache_key] = (item, ref.clone_mode, ref_text)
        self._frozen_prompt_cache.move_to_end(cache_key)
        while len(self._frozen_prompt_cache) > FROZEN_PROMPT_CACHE_MAX_ITEMS:
            self._frozen_prompt_cache.popitem(last=False)
        return item, ref.clone_mode, False

    def _extract_prompt_from_tracks(
        self,
        model: Any,
        valid_tracks: list[tuple[Path, float, str]],
        torch_mod: Any,
        *,
        on_track_progress: Callable[[bool, int, int], None] | None = None,
    ) -> tuple[Any, str, str, bool, float]:
        t0 = time.perf_counter()
        if len(valid_tracks) == 1:
            audio_path, _w, ref_text = valid_tracks[0]
            use_xvec = not bool(ref_text)
            clone_mode = "x_vector_only" if use_xvec else "icl"
            prompt_item, cache_hit = self._get_or_create_prompt(
                model,
                audio_path,
                ref_text,
                use_xvec,
                progress=(
                    (lambda hit: on_track_progress(hit, 1, 1))
                    if on_track_progress is not None
                    else None
                ),
            )
            return (
                prompt_item,
                clone_mode,
                ref_text if not use_xvec else "",
                cache_hit,
                (time.perf_counter() - t0) * 1000.0,
            )

        clone_mode = "multitrack_blend"
        prompt_items: list[Any] = []
        weights: list[float] = []
        all_hits = True
        track_total = len(valid_tracks)
        for idx, (audio_path, w, _rt) in enumerate(valid_tracks, start=1):
            item, hit = self._get_or_create_prompt(
                model,
                audio_path,
                "",
                True,
                progress=(
                    (lambda h, i=idx, n=track_total: on_track_progress(h, i, n))
                    if on_track_progress is not None
                    else None
                ),
            )
            all_hits = all_hits and hit
            prompt_items.append(item)
            weights.append(w)
        blended_emb = _blend_embeddings(prompt_items, weights, torch_mod)
        return (
            self._build_blended_prompt_item(blended_emb),
            clone_mode,
            "",
            all_hits,
            (time.perf_counter() - t0) * 1000.0,
        )

    def _handle_freeze_voice_feature(self, req: dict[str, Any]) -> dict[str, Any]:
        vf = _load_voice_features()
        output_dir_raw = str(req.get("output_dir") or "").strip()
        if not output_dir_raw:
            return {"ok": False, "error": "freeze_voice_feature requires output_dir"}

        raw_tracks = list(req.get("tracks") or [])
        try:
            valid_tracks = self._validate_tracks(raw_tracks)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        t_start = time.perf_counter()
        info = self._get_device_info()
        torch_mod = self._get_torch()
        backend = str(info["backend"])
        device = str(info["device"])
        device_warning = self._maybe_log_device_warning(info)
        self._emit_progress(
            "device",
            "正在检查超高档推理设备…",
            backend=backend,
            device=device,
            device_name=str(info.get("gpu_name") or ""),
            requested_device=self.requested_device,
            warning=device_warning,
            progress=0.05,
        )

        model_id_override = str(req.get("model_id") or "")
        model, resolved_model_id, load_ms = self._ensure_model("base", model_id_override)
        model_fp = vf.compute_model_fingerprint(resolved_model_id)
        denoise_ver = str(req.get("denoise_version") or "v2")
        recipe_digest = str(req.get("recipe_digest") or "").strip() or vf.compute_recipe_digest(
            raw_tracks, denoise_version=denoise_ver
        )

        cached_preview = self._preview_feature_cache.get((model_fp, recipe_digest))
        reused_preview = cached_preview is not None
        if cached_preview is not None:
            self._preview_feature_cache.move_to_end((model_fp, recipe_digest))
            prompt_item = cached_preview["prompt_item"]
            clone_mode = str(cached_preview["clone_mode"])
            ref_text = str(cached_preview.get("ref_text") or "")
            reference_ms = 0.0
            self._emit_progress(
                "reference",
                "正在复用试听已提取的声线特征…",
                backend=backend,
                device=device,
                requested_device=self.requested_device,
                cache_kind="reference",
                cache_hit=True,
                progress=0.75,
            )
        else:
            def _track_prog(hit: bool, index: int, total: int) -> None:
                frac = 0.20 + 0.55 * (float(index - 1) / float(max(1, total)))
                msg = (
                    f"正在复用第 {index}/{total} 轨参考特征…"
                    if hit
                    else f"正在提取第 {index}/{total} 轨声线特征…"
                )
                self._emit_progress(
                    "reference",
                    msg,
                    backend=backend,
                    device=device,
                    requested_device=self.requested_device,
                    cache_kind="reference",
                    cache_hit=hit,
                    reference_index=index,
                    reference_count=total,
                    progress=round(frac, 3),
                )

            with _rocm_miopen_context(torch_mod, backend):
                prompt_item, clone_mode, ref_text, _hit, reference_ms = (
                    self._extract_prompt_from_tracks(
                        model,
                        valid_tracks,
                        torch_mod,
                        on_track_progress=_track_prog,
                    )
                )
            self._remember_preview_feature(
                model_fp=model_fp,
                recipe_digest=recipe_digest,
                prompt_item=prompt_item,
                clone_mode=clone_mode,
                ref_text=ref_text,
                model_id=resolved_model_id,
            )

        import numpy as np  # noqa: PLC0415

        self._emit_progress(
            "serialize",
            "正在校验并保存固定声线特征…",
            backend=backend,
            device=device,
            requested_device=self.requested_device,
            progress=0.90,
        )
        emb_np = _tensor_to_numpy(prompt_item.ref_spk_embedding, dtype=np.float32)
        raw_code = getattr(prompt_item, "ref_code", None)
        code_np = (
            _tensor_to_numpy(raw_code, dtype=np.int64)
            if (clone_mode == "icl" and raw_code is not None)
            else None
        )
        feature_ref, feature_path = vf.save_frozen_feature_atomic(
            Path(output_dir_raw),
            ref_spk_embedding=emb_np,
            ref_code=code_np,
            ref_text=ref_text,
            engine_family=vf.QWEN_ENGINE_FAMILY,
            model_id=str(req.get("logical_model_id") or self.base_model_id),
            model_fingerprint=model_fp,
            recipe_digest=recipe_digest,
            clone_mode=clone_mode,
            denoise_version=denoise_ver,
            track_summary=str(req.get("track_summary") or ""),
        )

        # Warm the frozen prompt cache immediately so subsequent synthesis is instant.
        st = feature_path.stat()
        cache_key = (str(feature_path), int(st.st_mtime_ns), int(st.st_size), model_fp)
        self._frozen_prompt_cache[cache_key] = (prompt_item, clone_mode, ref_text)
        self._frozen_prompt_cache.move_to_end(cache_key)
        while len(self._frozen_prompt_cache) > FROZEN_PROMPT_CACHE_MAX_ITEMS:
            self._frozen_prompt_cache.popitem(last=False)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._emit_progress(
            "done",
            "固定声线特征已保存",
            backend=backend,
            device=device,
            requested_device=self.requested_device,
            progress=1.0,
            elapsed_ms=round(elapsed_ms, 2),
        )
        return {
            "ok": True,
            "feature_ref": feature_ref.to_dict(),
            "feature_path": str(feature_path),
            "reused_preview": reused_preview,
            "model_fingerprint": model_fp,
            "recipe_digest": recipe_digest,
            "clone_mode": clone_mode,
            "load_ms": round(load_ms, 2),
            "reference_ms": round(reference_ms, 2),
            "elapsed_ms": round(elapsed_ms, 2),
            "backend": backend,
            "device": device,
            "device_name": str(info.get("gpu_name") or ""),
            "device_warning": device_warning,
        }

    def _validate_tracks(self, raw_tracks: Any) -> list[tuple[Path, float, str]]:
        tracks = list(raw_tracks or [])
        if not tracks:
            raise ValueError("voice_clone mode requires at least one track")
        valid_tracks: list[tuple[Path, float, str]] = []
        for tr in tracks:
            if not isinstance(tr, dict):
                continue
            p = Path(str(tr.get("path") or ""))
            if not p.is_file():
                continue
            try:
                w = float(tr.get("weight", 1.0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid track weight: {tr.get('weight')!r}") from exc
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Track weight must be finite and positive, got {w!r}")
            rt = str(tr.get("ref_text") or tr.get("reference_text") or "").strip()
            valid_tracks.append((p, w, rt))
        if not valid_tracks:
            raise ValueError("No valid reference audio files found")
        return valid_tracks

    def _handle_synthesize(self, req: dict[str, Any]) -> dict[str, Any]:
        text = str(req.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "Empty text"}

        mode = str(req.get("mode") or "custom_voice").strip().lower()
        if mode not in ("custom_voice", "voice_clone"):
            mode = "custom_voice"

        frozen_feature_path_raw = str(req.get("frozen_feature_path") or "").strip()
        expected_model_fp = str(req.get("expected_model_fingerprint") or "").strip()
        stability_mode = str(req.get("stability_mode") or "natural").strip().lower()
        sampling_overrides = req.get("sampling_overrides")
        allow_forwarded_sampling = bool(req.get("allow_forwarded_sampling_kwargs", False))
        raw_seed = req.get("seed")

        valid_tracks: list[tuple[Path, float, str]] = []
        raw_tracks = list(req.get("tracks") or [])
        if mode == "voice_clone" and not frozen_feature_path_raw:
            try:
                valid_tracks = self._validate_tracks(raw_tracks)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

        model_key = "base" if mode == "voice_clone" else "custom_voice"
        model_id_override = str(req.get("model_id") or "")
        qwen_lang = _map_language(str(req.get("language") or "ZH"))
        out_path_raw = str(req.get("output_path") or "").strip()
        owns_temp_file = not bool(out_path_raw)
        output_path: Path | None = None

        t_start = time.perf_counter()
        info = self._get_device_info()
        torch_mod = self._get_torch()
        backend = str(info["backend"])
        device = str(info["device"])
        device_warning = self._maybe_log_device_warning(info)
        self._emit_progress(
            "device",
            "正在检查超高档推理设备…",
            backend=backend,
            device=device,
            device_name=str(info.get("gpu_name") or ""),
            requested_device=self.requested_device,
            warning=device_warning,
        )
        model, resolved_model_id, load_ms = self._ensure_model(model_key, model_id_override)
        vf = _load_voice_features()
        model_fp = vf.compute_model_fingerprint(resolved_model_id)

        cache_hit = False
        frozen_loaded = False
        clone_mode = ""
        resolved_speaker = ""
        recipe_digest = str(req.get("recipe_digest") or "").strip()
        preview_feature_ready = False
        applied_sampling: dict[str, Any] = {}
        seed_applied: int | None = None
        reference_ms = 0.0
        generate_ms = 0.0

        def _reference_progress(hit: bool, index: int, total: int) -> None:
            message = (
                "正在复用已缓存的参考音色特征…"
                if hit
                else "正在提取参考音色特征（首次可能较慢）…"
            )
            self._emit_progress(
                "reference",
                message,
                backend=backend,
                device=device,
                requested_device=self.requested_device,
                cache_kind="reference",
                cache_hit=hit,
                reference_index=index,
                reference_count=total,
            )

        try:
            with _rocm_miopen_context(torch_mod, backend):
                if mode == "custom_voice":
                    req_speaker = str(req.get("speaker") or "")
                    resolved_speaker = self._resolve_speaker(model, req_speaker, qwen_lang)
                    instruct = str(req.get("instruct") or "").strip()
                    gen_kwargs: dict[str, Any] = {
                        "text": text,
                        "language": qwen_lang,
                        "speaker": resolved_speaker,
                    }
                    if instruct:
                        gen_kwargs["instruct"] = instruct
                    applied_sampling = _resolve_sampling_kwargs(
                        model.generate_custom_voice,
                        model=model,
                        stability_mode=stability_mode,
                        sampling_overrides=sampling_overrides,
                        allow_forwarded=allow_forwarded_sampling,
                    )
                    self._emit_progress(
                        "synthesis",
                        "正在合成试听音频…",
                        backend=backend,
                        device=device,
                        requested_device=self.requested_device,
                    )
                    seed_applied = _apply_generation_seed(torch_mod, raw_seed)
                    t_gen0 = time.perf_counter()
                    call_kwargs = {**gen_kwargs, **applied_sampling}
                    try:
                        if hasattr(torch_mod, "inference_mode"):
                            with torch_mod.inference_mode():
                                result = model.generate_custom_voice(**call_kwargs)
                        else:
                            result = model.generate_custom_voice(**call_kwargs)
                    except TypeError as exc:
                        if not _is_sampling_kwarg_type_error(exc, applied_sampling):
                            raise
                        applied_sampling = {}
                        if hasattr(torch_mod, "inference_mode"):
                            with torch_mod.inference_mode():
                                result = model.generate_custom_voice(**gen_kwargs)
                        else:
                            result = model.generate_custom_voice(**gen_kwargs)
                    generate_ms += (time.perf_counter() - t_gen0) * 1000.0
                else:
                    if frozen_feature_path_raw:
                        t_ref0 = time.perf_counter()
                        try:
                            prompt_item, clone_mode, cache_hit = self._load_frozen_prompt(
                                Path(frozen_feature_path_raw),
                                model_fp=model_fp,
                                expected_fp=expected_model_fp,
                                device=device,
                                torch_mod=torch_mod,
                            )
                        except vf.FrozenFeatureError as exc:
                            return {
                                "ok": False,
                                "error": exc.user_message,
                                "error_code": exc.code,
                                "technical_detail": str(exc),
                                "model_fingerprint": model_fp,
                            }
                        reference_ms += (time.perf_counter() - t_ref0) * 1000.0
                        frozen_loaded = True
                        self._emit_progress(
                            "reference",
                            "正在复用已固化的声线特征…",
                            backend=backend,
                            device=device,
                            requested_device=self.requested_device,
                            cache_kind="reference",
                            cache_hit=True,
                        )
                        prompt_arg = [prompt_item]
                    else:
                        prompt_item, clone_mode, ref_text_used, cache_hit, ref_ms = (
                            self._extract_prompt_from_tracks(
                                model,
                                valid_tracks,
                                torch_mod,
                                on_track_progress=_reference_progress,
                            )
                        )
                        reference_ms += ref_ms
                        if not recipe_digest:
                            denoise_ver = str(req.get("denoise_version") or "v2")
                            recipe_digest = vf.compute_recipe_digest(
                                raw_tracks, denoise_version=denoise_ver
                            )
                        self._remember_preview_feature(
                            model_fp=model_fp,
                            recipe_digest=recipe_digest,
                            prompt_item=prompt_item,
                            clone_mode=clone_mode,
                            ref_text=ref_text_used,
                            model_id=resolved_model_id,
                        )
                        preview_feature_ready = bool(recipe_digest)
                        prompt_arg = [prompt_item]

                    gen_kwargs = {
                        "text": text,
                        "language": qwen_lang,
                        "voice_clone_prompt": prompt_arg,
                    }
                    applied_sampling = _resolve_sampling_kwargs(
                        model.generate_voice_clone,
                        model=model,
                        stability_mode=stability_mode,
                        sampling_overrides=sampling_overrides,
                        allow_forwarded=allow_forwarded_sampling,
                    )
                    self._emit_progress(
                        "synthesis",
                        "正在合成试听音频…",
                        backend=backend,
                        device=device,
                        requested_device=self.requested_device,
                        clone_mode=clone_mode,
                    )
                    seed_applied = _apply_generation_seed(torch_mod, raw_seed)
                    t_gen0 = time.perf_counter()
                    call_kwargs = {**gen_kwargs, **applied_sampling}
                    try:
                        if hasattr(torch_mod, "inference_mode"):
                            with torch_mod.inference_mode():
                                result = model.generate_voice_clone(**call_kwargs)
                        else:
                            result = model.generate_voice_clone(**call_kwargs)
                    except TypeError as exc:
                        if not _is_sampling_kwarg_type_error(exc, applied_sampling):
                            raise
                        applied_sampling = {}
                        if hasattr(torch_mod, "inference_mode"):
                            with torch_mod.inference_mode():
                                result = model.generate_voice_clone(**gen_kwargs)
                        else:
                            result = model.generate_voice_clone(**gen_kwargs)
                    generate_ms += (time.perf_counter() - t_gen0) * 1000.0

            wav_arr, sample_rate = _extract_first_audio(result)

            if out_path_raw:
                output_path = Path(out_path_raw)
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="openvts_qwen_", suffix=".wav")
                os.close(fd)
                output_path = Path(tmp_name)
            _write_wav_file(output_path, wav_arr, sample_rate)
        except Exception:
            if owns_temp_file and output_path is not None and output_path.is_file():
                with contextlib.suppress(OSError):
                    output_path.unlink()
            raise

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        synth_ms = max(0.0, elapsed_ms - load_ms)
        vram_mb, vram_peak_mb = self._current_vram_mb()

        return {
            "ok": True,
            "wav_path": str(output_path),
            "sample_rate": int(sample_rate),
            "elapsed_ms": round(elapsed_ms, 2),
            "load_ms": round(load_ms, 2),
            "synth_ms": round(synth_ms, 2),
            "reference_ms": round(reference_ms, 2),
            "generate_ms": round(generate_ms, 2),
            "model_mode": mode,
            "model_id": resolved_model_id,
            "model_fingerprint": model_fp,
            "speaker": resolved_speaker,
            "clone_mode": clone_mode,
            "cache_hit": cache_hit,
            "frozen_loaded": frozen_loaded,
            "recipe_digest": recipe_digest,
            "preview_feature_ready": preview_feature_ready,
            "stability_mode": stability_mode,
            "applied_sampling": applied_sampling,
            "seed_applied": seed_applied,
            "vram_mb": vram_mb,
            "vram_peak_mb": vram_peak_mb,
            "prompt_cache_size": len(self._prompt_cache),
            "custom_model_loaded": self._custom_model is not None,
            "base_model_loaded": self._base_model is not None,
            "backend": backend,
            "device": device,
            "requested_device": self.requested_device,
            "device_warning": device_warning,
            "device_name": str(info.get("gpu_name") or ""),
            "miopen_enabled": (
                _env_truthy("OPENVTS_QWEN_ROCM_USE_MIOPEN", default=False)
                if backend == "rocm"
                else None
            ),
        }

    def process_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Handle a single JSON-line command and attach the caller's ``id``."""
        req_id = req.get("id")
        cmd = str(req.get("cmd") or "").strip().lower()
        self._active_request_id = req_id
        try:
            if cmd == "ping":
                payload: dict[str, Any] = {"ok": True, "pong": True, "pid": os.getpid()}
            elif cmd == "info":
                info = self._get_device_info()
                vram_mb, vram_peak_mb = self._current_vram_mb()
                payload = {
                    "ok": True,
                    "pid": os.getpid(),
                    "device_info": info,
                    "custom_model_loaded": self._custom_model is not None,
                    "base_model_loaded": self._base_model is not None,
                    "custom_model_id": self.custom_model_id,
                    "base_model_id": self.base_model_id,
                    "attn_impl": self.attn_impl,
                    "prompt_cache_size": len(self._prompt_cache),
                    "vram_mb": vram_mb,
                    "vram_peak_mb": vram_peak_mb,
                    "rocm_use_miopen": _env_truthy("OPENVTS_QWEN_ROCM_USE_MIOPEN", default=False),
                }
            elif cmd == "synthesize":
                payload = self._handle_synthesize(req)
            elif cmd == "freeze_voice_feature":
                payload = self._handle_freeze_voice_feature(req)
            elif cmd == "unload":
                target = str(req.get("mode") or "all").strip().lower()
                if target in ("all", "custom_voice"):
                    self._unload_model("custom_voice")
                if target in ("all", "base"):
                    self._unload_model("base")
                vram_mb, vram_peak_mb = self._current_vram_mb()
                payload = {
                    "ok": True,
                    "unloaded": target,
                    "custom_model_loaded": self._custom_model is not None,
                    "base_model_loaded": self._base_model is not None,
                    "vram_mb": vram_mb,
                    "vram_peak_mb": vram_peak_mb,
                }
            elif cmd == "shutdown":
                self._unload_model("custom_voice")
                self._unload_model("base")
                self._should_exit = True
                payload = {"ok": True, "bye": True}
            else:
                payload = {"ok": False, "error": f"Unknown command: {cmd!r}"}
        except Exception as exc:
            logger.exception("Worker error handling cmd=%r", cmd)
            payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        payload.setdefault("custom_model_loaded", self._custom_model is not None)
        payload.setdefault("base_model_loaded", self._base_model is not None)
        if req_id is not None:
            payload["id"] = req_id
        self._active_request_id = None
        return payload

    @property
    def should_exit(self) -> bool:
        return self._should_exit


def _send_response(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    _PROTOCOL_OUT.write(line + "\n")
    _PROTOCOL_OUT.flush()


def _send_progress(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    _PROTOCOL_OUT.write(line + "\n")
    _PROTOCOL_OUT.flush()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("sox").setLevel(logging.ERROR)
    state = QwenWorkerState(progress_reporter=_send_progress)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send_response({"ok": False, "error": f"Invalid JSON: {exc}"})
            continue
        if not isinstance(req, dict):
            _send_response({"ok": False, "error": "Request must be a JSON object"})
            continue
        resp = state.process_request(req)
        _send_response(resp)
        if state.should_exit:
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
