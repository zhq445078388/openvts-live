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
from collections.abc import Callable, Iterator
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
LOW_VRAM_SINGLE_RESIDENT_THRESHOLD_MB = 16384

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


def _reference_audio(path: Path) -> str | tuple[Any, int]:
    """Decode AAC in-process even when Windows has no ffmpeg executable."""
    if path.suffix.lower() not in (".m4a", ".aac", ".mp4", ".webm"):
        return str(path)
    try:
        import av
    except ImportError:
        # Older installations can still use librosa's system ffmpeg backend.
        return str(path)
    import numpy as np

    def _collect(parts: Any) -> None:
        if parts is None:
            return
        if not isinstance(parts, (list, tuple)):
            parts = [parts]
        for part in parts:
            arr = np.asarray(part.to_ndarray(), dtype=np.float32).reshape(-1)
            if arr.size:
                chunks.append(arr)

    chunks: list[Any] = []
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("录音中没有可用的音频，请更换素材。")
            resampler = av.audio.resampler.AudioResampler(
                format="flt",
                layout="mono",
                rate=24000,
            )
            for frame in container.decode(audio_streams[0]):
                _collect(resampler.resample(frame))
            _collect(resampler.resample(None))
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ValueError(
            f"无法解码参考音频文件（{path.suffix or '未知格式'}）：{path.name}。（{detail}）"
        ) from exc
    if not chunks:
        raise ValueError("录音中没有可用的音频，请更换素材。")
    samples = np.concatenate(chunks).astype(np.float32, copy=False)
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

    def _build_blended_prompt_item(self, blended_emb: Any) -> Any:
        if self._prompt_item_cls is not None:
            return self._prompt_item_cls(
                ref_code=None,
                ref_spk_embedding=blended_emb,
                x_vector_only_mode=True,
                icl_mode=False,
            )
        from qwen_tts import VoiceClonePromptItem  # noqa: PLC0415

        return VoiceClonePromptItem(
            ref_code=None,
            ref_spk_embedding=blended_emb,
            x_vector_only_mode=True,
            icl_mode=False,
        )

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

        valid_tracks: list[tuple[Path, float, str]] = []
        if mode == "voice_clone":
            try:
                valid_tracks = self._validate_tracks(req.get("tracks"))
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

        cache_hit = False
        clone_mode = ""
        resolved_speaker = ""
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
                    self._emit_progress(
                        "synthesis",
                        "正在合成试听音频…",
                        backend=backend,
                        device=device,
                        requested_device=self.requested_device,
                    )
                    t_gen0 = time.perf_counter()
                    if hasattr(torch_mod, "inference_mode"):
                        with torch_mod.inference_mode():
                            result = model.generate_custom_voice(**gen_kwargs)
                    else:
                        result = model.generate_custom_voice(**gen_kwargs)
                    generate_ms += (time.perf_counter() - t_gen0) * 1000.0
                else:
                    if len(valid_tracks) == 1:
                        audio_path, _w, ref_text = valid_tracks[0]
                        use_xvec = not bool(ref_text)
                        clone_mode = "x_vector_only" if use_xvec else "icl"
                        t_ref0 = time.perf_counter()
                        prompt_item, cache_hit = self._get_or_create_prompt(
                            model,
                            audio_path,
                            ref_text,
                            use_xvec,
                            progress=lambda hit: _reference_progress(hit, 1, 1),
                        )
                        reference_ms += (time.perf_counter() - t_ref0) * 1000.0
                        prompt_arg = [prompt_item]
                    else:
                        clone_mode = "multitrack_blend"
                        prompt_items: list[Any] = []
                        weights: list[float] = []
                        all_hits = True
                        track_total = len(valid_tracks)
                        for idx, (audio_path, w, _rt) in enumerate(valid_tracks, start=1):
                            t_ref0 = time.perf_counter()
                            item, hit = self._get_or_create_prompt(
                                model,
                                audio_path,
                                "",
                                True,
                                progress=lambda h, i=idx, n=track_total: _reference_progress(
                                    h, i, n
                                ),
                            )
                            reference_ms += (time.perf_counter() - t_ref0) * 1000.0
                            all_hits = all_hits and hit
                            prompt_items.append(item)
                            weights.append(w)
                        cache_hit = all_hits
                        blended_emb = _blend_embeddings(prompt_items, weights, torch_mod)
                        prompt_arg = [self._build_blended_prompt_item(blended_emb)]

                    gen_kwargs = {
                        "text": text,
                        "language": qwen_lang,
                        "voice_clone_prompt": prompt_arg,
                    }
                    self._emit_progress(
                        "synthesis",
                        "正在合成试听音频…",
                        backend=backend,
                        device=device,
                        requested_device=self.requested_device,
                        clone_mode=clone_mode,
                    )
                    t_gen0 = time.perf_counter()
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
            "speaker": resolved_speaker,
            "clone_mode": clone_mode,
            "cache_hit": cache_hit,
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
