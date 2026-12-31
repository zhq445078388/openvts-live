"""Production GPT-SoVITS v2ProPlus TTS engine (unique voice mixer + low/medium direct synth).

Architecture guarantees:
- **Zero HTTP / zero listening ports**: communicates with the isolated
  ``openvts_live.tts.gpt_sovits_native_worker`` subprocess strictly over
  anonymous stdin/stdout pipes via ``NativePipeClient``.
- **Strict no-silent-fallback**: when weights or lean inference code are
  missing, ``is_real_model_ready()`` returns ``False`` and synthesis raises a
  clear ``RuntimeError`` listing missing artifacts—NEVER silently falls back to
  ``MossNanoTTSEngine``, ``OpenVoiceMixerTTSEngine``, or
  ``SyntheticFallbackTTSEngine``.
- **Tier device contract**:
  - ``low``: strictly pinned to ``cpu`` + ``fp32`` (disables GPU env vars).
  - ``medium``: runs real GPU operator probe first; if GPU is unavailable or
    probe fails, explicitly falls back within GPT-SoVITS v2ProPlus to CPU FP32
    and reports ``used_cpu_fallback=True`` with a user-visible warning.
- **Voice asset reuse**: caches ``ge_mix`` in ``gpt_sovits_v2pp_ge``
  (``.gsv_ge.npz`` bound to ``recipe_digest`` + ``s2g_sha256`` + ``sv_sha256``)
  and generates deterministic 24 kHz PCM16 rawgain neutral anchors for
  downstream CosyVoice3 (``high``) and IndexTTS 2.5 (``xhigh``).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
import os
import secrets
import threading
import time
import uuid
import wave
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.gpt_sovits_assets import (
    GPT_SOVITS_ENGINE_FAMILY,
    GptSovitsSourceConfig,
    compute_gpt_sovits_ge_model_version,
    gpt_sovits_runtime_status,
)
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_GPT_SOVITS_V2PP_GE,
    compute_preset_recipe_digest,
    parse_and_validate_gpt_sovits_ge_npz,
)
from openvts_live.tts.engine import (
    UNSUPPORTED_JP_TTS_MESSAGE,
    SynthesizedAudio,
    _clamp_speed,
    _clamp_speed_multiplier,
    is_unsupported_jp_language,
    normalize_tts_language,
)
from openvts_live.tts.gpt_sovits_native_worker import (
    DEFAULT_CHUNK_LENGTH,
    DEFAULT_OVERLAP_LENGTH,
    DEFAULT_SEED,
    validate_and_normalize_weights,
)
from openvts_live.tts.native_ipc import (
    NativePipeClient,
    build_no_http_worker_env,
    float32_pcm_from_bytes,
    is_valid_speakable_text,
)
from openvts_live.tts.pitch import shift_pitch_formant_preserving
from openvts_live.tts.postprocess import postprocess_audio
from openvts_live.tts.progress import TTSProgressEvent, coerce_progress_event
from openvts_live.tts.rich_text import split_rich_text_chunks, strip_rich_text

logger = logging.getLogger(__name__)

ENGINE_NAME_GPT_SOVITS_V2PROPLUS = "gpt-sovits-v2proplus"
GPT_SOVITS_SAMPLE_RATE = 32000
GPT_SOVITS_ANCHOR_SAMPLE_RATE = 24000
DEFAULT_ANCHOR_TEXT = "大家好，欢迎来到今天的直播间。"
MAX_GPT_SEED = 2_147_483_647
DEFAULT_GPT_SAMPLING_PARAMS: dict[str, int | float] = {
    "top_k": 15,
    "top_p": 1.0,
    "temperature": 1.0,
    "repetition_penalty": 1.35,
    "noise_scale": 0.5,
}


def draw_random_gpt_seed(exclude: int | None = None) -> int:
    """Draw a cryptographically random valid GPT-SoVITS seed in ``[0, 2^31 - 1]``."""
    for _ in range(8):
        cand = secrets.randbelow(MAX_GPT_SEED)
        if exclude is None or cand != int(exclude):
            return int(cand)
    return int(((exclude or 0) + 1) % MAX_GPT_SEED)


def normalize_gpt_sampling_params(raw: Mapping[str, Any] | None = None) -> dict[str, int | float]:
    """Normalize optional GPT-SoVITS sampling hyperparameters with safe bounds."""
    src = raw if isinstance(raw, Mapping) else {}
    top_k = int(src.get("top_k", DEFAULT_GPT_SAMPLING_PARAMS["top_k"]))
    top_p = float(src.get("top_p", DEFAULT_GPT_SAMPLING_PARAMS["top_p"]))
    temperature = float(src.get("temperature", DEFAULT_GPT_SAMPLING_PARAMS["temperature"]))
    rep_pen = float(
        src.get("repetition_penalty", DEFAULT_GPT_SAMPLING_PARAMS["repetition_penalty"])
    )
    noise_scale = float(src.get("noise_scale", DEFAULT_GPT_SAMPLING_PARAMS["noise_scale"]))
    return {
        "top_k": max(1, min(100, top_k)),
        "top_p": max(0.05, min(1.0, top_p)),
        "temperature": max(0.05, min(2.0, temperature)),
        "repetition_penalty": max(1.0, min(2.0, rep_pen)),
        "noise_scale": max(0.0, min(1.5, noise_scale)),
    }


def extract_voice_gpt_audition_params(
    voice_profile: Any | None,
) -> tuple[int | None, dict[str, int | float]]:
    """Read per-voice actual seed (preserving ``seed=0``!) and sampling params.

    Priority:
      1. ``voice_profile.gpt_sovits_audition``
      2. ``voice_profile.icl_anchor.seed`` (legacy anchor metadata)
    Never mutates ``voice_profile`` and never substitutes a global placeholder.
    """
    if voice_profile is None:
        return None, normalize_gpt_sampling_params(None)
    aud = getattr(voice_profile, "gpt_sovits_audition", None)
    if isinstance(aud, Mapping):
        raw_seed = aud.get("seed")
        seed_val: int | None = None
        if raw_seed is not None and not isinstance(raw_seed, bool):
            with contextlib.suppress(TypeError, ValueError):
                parsed = int(raw_seed)
                if 0 <= parsed <= MAX_GPT_SEED:
                    seed_val = parsed
        params = normalize_gpt_sampling_params(aud.get("sampling_params") or aud)
        return seed_val, params
    anchor = getattr(voice_profile, "icl_anchor", None)
    if isinstance(anchor, Mapping):
        raw_seed = anchor.get("seed")
        if raw_seed is not None and not isinstance(raw_seed, bool):
            with contextlib.suppress(TypeError, ValueError):
                parsed = int(raw_seed)
                if 0 <= parsed <= MAX_GPT_SEED:
                    return parsed, normalize_gpt_sampling_params(None)
    return None, normalize_gpt_sampling_params(None)


@dataclass(frozen=True, slots=True)
class GptSovitsStreamChunk:
    """One streamed mono float32 PCM chunk produced by GPT-SoVITS v2ProPlus."""

    samples: np.ndarray
    sample_rate: int = GPT_SOVITS_SAMPLE_RATE
    chunk_index: int = 0
    elapsed_sec: float = 0.0
    is_final: bool = False
    engine_name: str = ENGINE_NAME_GPT_SOVITS_V2PROPLUS
    backend: str = "cpu"
    device: str = "cpu"
    device_name: str = "CPU"
    used_cpu_fallback: bool = False
    warnings: tuple[str, ...] = ()
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _is_cancelled(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        return False


def resample_32k_to_24k_rawgain(samples_32k: np.ndarray, src_sr: int = 32000) -> tuple[np.ndarray, str]:
    """Band-limited resample to 24 kHz mono float32 without adding extra gain (rawgain).

    Matches the verified baseline recipe: only anti-clip divides by peak if
    ``max_abs > 1.0``; uses ``scipy.signal.resample_poly(3, 4)`` when scipy is
    installed, otherwise falls back to pure-NumPy bandlimited sinc resampling.
    """
    arr = np.asarray(samples_32k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32), "empty"
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = (arr / peak).astype(np.float32, copy=False)

    sr = int(src_sr or GPT_SOVITS_SAMPLE_RATE)
    if sr == GPT_SOVITS_ANCHOR_SAMPLE_RATE:
        return arr.astype(np.float32, copy=True), "identity_24k"

    try:
        from scipy.signal import resample_poly

        g = math.gcd(GPT_SOVITS_ANCHOR_SAMPLE_RATE, sr)
        up = GPT_SOVITS_ANCHOR_SAMPLE_RATE // g
        down = sr // g
        out = resample_poly(arr, up, down).astype(np.float32, copy=False)
        method = f"scipy_resample_poly_{up}_{down}"
    except Exception:
        from openvts_live.tts.audio_resample import resample_bandlimited_multichannel

        out_2d = resample_bandlimited_multichannel(
            arr, sr, GPT_SOVITS_ANCHOR_SAMPLE_RATE
        )
        out = np.asarray(out_2d, dtype=np.float32)
        out = out[:, 0] if out.ndim == 2 and out.shape[1] == 1 else out.reshape(-1)
        method = "numpy_bandlimited_sinc_v1"

    out = np.asarray(out, dtype=np.float32).reshape(-1)
    out_peak = float(np.max(np.abs(out))) if out.size else 0.0
    if out_peak > 1.0:
        out = (out / out_peak).astype(np.float32, copy=False)
    return np.ascontiguousarray(out, dtype=np.float32), method


def encode_pcm16_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 samples into standard uncompressed 16-bit PCM WAV bytes."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    pcm16 = np.round(arr * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _normalize_track_source_type(track: Any) -> str:
    raw = getattr(track, "source_type", None)
    if raw is None:
        return ""
    val = getattr(raw, "value", raw)
    text = str(val or "").strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text


def _is_unused_empty_track(
    track: Any,
    files: list[str],
    orig_files: list[str],
) -> bool:
    """Return True only when a track is genuinely unused (source_type=empty and no references)."""
    if _normalize_track_source_type(track) != "empty":
        return False
    voice_id = str(getattr(track, "voice_id", None) or "").strip()
    managed = getattr(track, "managed_media", None) or ()
    return not files and not orig_files and not voice_id and not managed


def extract_active_tracks_and_weights(voice_profile: Any | None) -> tuple[list[list[str]], list[float]]:
    """Extract ordered file-track paths and finite non-negative weights from a ``VoicePack``.

    Truly unused ``empty`` tracks are skipped so they never consume mixing weight or block
    synthesis (preserving legacy saved packs that stored non-zero weights on empty slots).
    Zero-weight tracks are dropped before returning; all-empty, all-zero, or non-empty
    tracks with missing/invalid audio files raise ``ValueError`` with 1-based UI track
    numbering (``#1`` = ``素材声音 1``).

    Denoise/original policy when effective ``file_paths`` are absent or missing on disk:
    - If ``denoise`` is ``False`` and ``original_file_paths`` exist, use originals directly.
    - If ``denoise`` is ``True`` and ``original_file_paths`` exist (denoised stems pending
      or missing), raise an explicit actionable ``ValueError`` instead of silently bypassing
      denoise or reporting a misleading "no files" error.
    """
    if voice_profile is None:
        raise ValueError("缺少声线配置（VoicePack），无法提取 GPT-SoVITS 声线特征。")
    raw_tracks = getattr(voice_profile, "tracks", None) or ()
    if not raw_tracks:
        raise ValueError("声线不包含任何音轨，请先添加参考音频。")

    candidate_ui_nos: list[int] = []
    candidate_weights: list[float] = []
    candidate_files: list[list[str]] = []
    candidate_orig_files: list[list[str]] = []
    candidate_denoise: list[bool] = []
    for pos, track in enumerate(raw_tracks):
        w = float(getattr(track, "weight", 0.0) or 0.0)
        files = [str(p) for p in (getattr(track, "file_paths", None) or ()) if str(p).strip()]
        orig_files = [
            str(p) for p in (getattr(track, "original_file_paths", None) or ()) if str(p).strip()
        ]
        if _is_unused_empty_track(track, files, orig_files):
            continue
        candidate_ui_nos.append(pos + 1)
        candidate_weights.append(w)
        candidate_files.append(files)
        candidate_orig_files.append(orig_files)
        candidate_denoise.append(bool(getattr(track, "denoise", True)))

    if not candidate_weights:
        raise ValueError("声线不包含任何有效音轨，请先添加参考音频。")

    active_idx, norm_w = validate_and_normalize_weights(candidate_weights)
    active_files: list[list[str]] = []
    active_weights: list[float] = []
    for cand_pos, w in zip(active_idx, norm_w, strict=True):
        ui_no = candidate_ui_nos[cand_pos]
        declared_files = candidate_files[cand_pos]
        if declared_files:
            missing_files = [p for p in declared_files if not Path(p).is_file()]
            if not missing_files:
                active_files.append(declared_files)
                active_weights.append(w)
                continue
            # If only part of declared_files is missing, fail accurately rather than silently dropping.
            if len(missing_files) < len(declared_files):
                raise ValueError(f"活跃音轨 #{ui_no}（素材声音 {ui_no}）缺少有效的参考音频文件。")
        origs = [p for p in candidate_orig_files[cand_pos] if Path(p).is_file()]
        if origs:
            if not candidate_denoise[cand_pos]:
                active_files.append(origs)
                active_weights.append(w)
                continue
            raise ValueError(
                f"活跃音轨 #{ui_no}（素材声音 {ui_no}）开启了降噪，但去噪干声尚未生成"
                "（仅原音可用，且缓存未命中）。"
                "请在音色编辑页重新生成降噪干声，或取消勾选该轨「降噪」以使用原音。"
            )
        raise ValueError(f"活跃音轨 #{ui_no}（素材声音 {ui_no}）缺少有效的参考音频文件。")
    return active_files, active_weights


class GptSovitsV2ProPlusEngine:
    """Product TTS engine for GPT-SoVITS v2ProPlus (voice mixing + low/medium live synth)."""

    engine_name: str = ENGINE_NAME_GPT_SOVITS_V2PROPLUS

    def __init__(
        self,
        *,
        runtime_dir: str | Path = "./data/tts_runtime",
        tier: str = "low",
        model_dir: str | Path | None = None,
        offline_dir: str | Path | None = None,
        code_dir: str | Path | None = None,
        python_exe: str | Path | None = None,
        pydeps_dir: str | Path | None = None,
        language: str = "ZH",
        device: str = "cpu",
        gpu_backend: str = "auto",
        fallback_to_cpu: bool = True,
        threads: int = 0,
        chunk_length: int = DEFAULT_CHUNK_LENGTH,
        overlap_length: int = DEFAULT_OVERLAP_LENGTH,
        seed: int = DEFAULT_SEED,
        postprocess_options: Mapping[str, bool] | None = None,
        speed_multiplier: float = 1.0,
        gpt_ge_resolver: Callable[..., Path | None] | None = None,
        gpt_ge_saver: Callable[..., Any] | None = None,
        source_config: GptSovitsSourceConfig | None = None,
        worker_factory: Callable[[], Any] | None = None,
        cancel_kill_timeout_sec: float = 1.5,
    ) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.tier = "medium" if str(tier or "low").strip().lower() == "medium" else "low"
        self.model_dir = Path(model_dir) if model_dir is not None and str(model_dir).strip() else None
        self.offline_dir = (
            Path(offline_dir) if offline_dir is not None and str(offline_dir).strip() else None
        )
        self.code_dir = Path(code_dir) if code_dir is not None and str(code_dir).strip() else None
        self.python_exe = (
            Path(python_exe) if python_exe is not None and str(python_exe).strip() else None
        )
        self.pydeps_dir = (
            Path(pydeps_dir) if pydeps_dir is not None and str(pydeps_dir).strip() else None
        )
        self.language = normalize_tts_language(language, allow_legacy_jp=True)

        # Enforce tier device contract: low is strictly CPU FP32; medium prefers GPU FP16
        # (honoring OPENVTS_GSV_FORCE_FP32=1 to force FP32) with probe & runtime FP32 fallback.
        force_fp32 = any(
            str(os.environ.get(k) or "").strip().lower() in ("1", "true", "yes", "on")
            for k in ("OPENVTS_GSV_FORCE_FP32", "OPENVTS_GPT_SOVITS_FORCE_FP32")
        )
        if self.tier == "low":
            self.device = "cpu"
            self.gpu_backend = "cpu"
            self.precision = "fp32"
        else:
            self.device = str(device or "gpu").strip().lower() or "gpu"
            self.gpu_backend = str(gpu_backend or "auto").strip().lower() or "auto"
            self.precision = (
                "fp32"
                if (force_fp32 or self.device == "cpu" or self.gpu_backend == "cpu")
                else "fp16"
            )

        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.threads = max(0, int(threads or 0))
        self.chunk_length = max(4, min(64, int(chunk_length or DEFAULT_CHUNK_LENGTH)))
        self.overlap_length = max(1, min(8, int(overlap_length or DEFAULT_OVERLAP_LENGTH)))
        self.seed = int(seed if seed is not None else DEFAULT_SEED)
        self.postprocess_options = dict(postprocess_options) if postprocess_options else None
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.gpt_ge_resolver = gpt_ge_resolver
        self.gpt_ge_saver = gpt_ge_saver
        self.source_config = source_config
        self._worker_factory = worker_factory
        self._cancel_kill_timeout_sec = max(0.2, float(cancel_kill_timeout_sec))

        self._lock = threading.RLock()
        self._worker: Any | None = None
        self._closed = False
        self._active_cancel = threading.Event()
        self._active_req_id: str | None = None
        self._runtime_device_info: dict[str, Any] = {
            "actual_backend": "cpu",
            "actual_device": "cpu",
            "actual_device_name": "CPU",
            "precision": "fp32",
            "used_cpu_fallback": False,
            "fallback_reason": "",
            "module_placement": {},
        }
        self._mem_ge_cache: OrderedDict[str, tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._max_mem_ge_cache = 32
        self._worker_cached_ge_keys: set[str] = set()
        self._worker_supports_ge_cache: bool = False
        self._last_synthesis_meta: dict[str, Any] = {}

    @property
    def requested_device(self) -> str:
        """Backward-compatible requested inference device contract."""
        return self.device

    # ------------------------------------------------------------------
    # Capability & readiness probes
    # ------------------------------------------------------------------
    def runtime_status(self, *, verify_sha256: bool = False) -> dict[str, Any]:
        return gpt_sovits_runtime_status(
            self.runtime_dir,
            model_dir=self.model_dir,
            offline_dir=self.offline_dir,
            code_dir=self.code_dir,
            python_exe=self.python_exe,
            pydeps_dir=self.pydeps_dir,
            source_config=self.source_config,
            verify_sha256=verify_sha256,
        )

    def is_real_model_ready(self, **kwargs: Any) -> bool:
        _ = kwargs
        if self._worker_factory is not None:
            return True
        return bool(self.runtime_status(verify_sha256=False)["ready"])

    def is_ready(self) -> bool:
        return self.is_real_model_ready()

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = voice_profile, voice_id
        return False

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = style, voice_profile, voice_id
        return False

    def native_paralinguistic_token_for(
        self,
        cue: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> str | None:
        _ = cue, voice_profile, voice_id
        return None

    def runtime_device_info(self) -> dict[str, Any]:
        return dict(self._runtime_device_info)

    # ------------------------------------------------------------------
    # Worker lifecycle (zero-HTTP anonymous pipe)
    # ------------------------------------------------------------------
    def _ensure_worker(self) -> Any:
        if self._closed:
            raise RuntimeError("GPT-SoVITS v2ProPlus 引擎已关闭。")
        if self._worker is not None and self._worker.is_alive():
            return self._worker

        if self._worker_factory is not None:
            client = self._worker_factory()
        else:
            status = self.runtime_status(verify_sha256=False)
            if not status["ready"]:
                raise RuntimeError(
                    f"GPT-SoVITS v2ProPlus 运行时未就绪（not_ready）：{status['reason_zh']}"
                )
            if self.tier == "low" or self.device == "cpu" or self.gpu_backend == "cpu":
                env_backend = "cpu"
            elif self.gpu_backend == "rocm":
                env_backend = "rocm"
            elif self.gpu_backend == "cuda":
                env_backend = "cuda"
            else:
                env_backend = "auto"
            private_tmp = self.runtime_dir / "gpt_sovits_v2proplus" / "_tmp"
            env = build_no_http_worker_env(
                Path(status["weights_dir"]),
                private_tmp_dir=private_tmp,
                backend=env_backend,
            )
            env["PYTHONNOUSERSITE"] = "1"
            # Confine torch 2.11+ inductor/dynamo cache inside private_tmp and prevent
            # getpass.getuser() -> missing 'pwd' crashes on Windows isolated environments.
            inductor_cache = private_tmp / "torchinductor"
            inductor_cache.mkdir(parents=True, exist_ok=True)
            env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache.resolve())
            env.setdefault("USERNAME", "openvts")
            if env_backend == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["HIP_VISIBLE_DEVICES"] = ""
                env["ROCR_VISIBLE_DEVICES"] = ""
            worker_backend = "cpu" if self.tier == "low" else self.gpu_backend
            pkg_parent = str(Path(__file__).resolve().parents[2])
            pydeps_str = str(status["pydeps_dir"] or "")
            # Bootstrap sys.path BEFORE importing openvts_live.tts.gpt_sovits_native_worker
            # so Windows embeddable Python (python311._pth ignores PYTHONPATH) and
            # isolated pydeps_dir (top-level numpy import) both work deterministically.
            bootstrap_code = (
                "import runpy, sys; "
                "extra = [p for p in (sys.argv[1], sys.argv[2]) if p]; "
                "[sys.path.insert(0, p) for p in reversed(extra) if p not in sys.path]; "
                "sys.argv = ['openvts_live.tts.gpt_sovits_native_worker', *sys.argv[3:]]; "
                "runpy.run_module('openvts_live.tts.gpt_sovits_native_worker', "
                "run_name='__main__', alter_sys=True)"
            )
            cmd = [
                str(status["python_exe"]),
                "-c",
                bootstrap_code,
                pydeps_str,
                pkg_parent,
                "--weights-dir",
                str(status["weights_dir"]),
                "--code-dir",
                str(status["code_dir"]),
                "--device",
                "cpu" if self.tier == "low" else self.device,
                "--gpu-backend",
                worker_backend,
                "--threads",
                str(self.threads),
            ]
            if self.tier == "medium" and worker_backend not in ("auto", "cpu") and not self.fallback_to_cpu:
                cmd.append("--no-cpu-fallback")
            if pydeps_str:
                cmd.extend(["--pydeps-dir", pydeps_str])
            log_path = self.runtime_dir / "gpt_sovits_v2proplus" / "worker.log"
            client = NativePipeClient(
                cmd,
                env=env,
                startup_timeout_sec=180.0,
                name=f"gpt-sovits-{self.tier}",
                log_path=log_path,
            )

        ready_hdr = getattr(client, "ready", None) or {}
        actual_prec = str(ready_hdr.get("precision") or "fp32").strip().lower() or "fp32"
        self._runtime_device_info = {
            "actual_backend": str(ready_hdr.get("actual_backend") or "cpu"),
            "actual_device": str(ready_hdr.get("actual_device") or "cpu"),
            "actual_device_name": str(ready_hdr.get("actual_device_name") or "CPU"),
            "precision": actual_prec,
            "fp16_probe_passed": bool(ready_hdr.get("fp16_probe_passed", False)),
            "fp16_fallback_reason": str(ready_hdr.get("fp16_fallback_reason") or ""),
            "gpu_arch": str(ready_hdr.get("gpu_arch") or ""),
            "sdpa_backend": str(ready_hdr.get("sdpa_backend") or "default"),
            "used_cpu_fallback": bool(ready_hdr.get("used_cpu_fallback", False)),
            "fallback_reason": str(ready_hdr.get("fallback_reason") or ""),
            "module_placement": dict(ready_hdr.get("module_placement") or {}),
            "weight_digests": dict(ready_hdr.get("weight_digests") or {}),
        }
        self.precision = actual_prec
        self._worker_cached_ge_keys.clear()
        self._worker_supports_ge_cache = bool(ready_hdr.get("supports_ge_cache", False))
        self._worker = client
        return client

    def _build_device_warnings(self) -> tuple[str, ...]:
        info = self._runtime_device_info
        if self.tier == "medium" and info.get("used_cpu_fallback"):
            reason = str(info.get("fallback_reason") or "GPU 探针未通过")
            return (f"中档 GPU 不可用（{reason}），已显式回退至 GPT-SoVITS CPU FP32。",)
        return ()

    def _synthesis_mode_detail(self) -> str:
        info = self._runtime_device_info
        be = str(info.get("actual_backend") or "cpu").upper()
        dev = str(info.get("actual_device_name") or info.get("actual_device") or "CPU")
        prec = str(info.get("precision") or self.precision or "fp32").upper()
        if self.tier == "low":
            return "GPT-SoVITS v2ProPlus (CPU FP32)"
        if info.get("used_cpu_fallback"):
            return "GPT-SoVITS v2ProPlus (中档 GPU 不可用，已回退 CPU FP32)"
        return f"GPT-SoVITS v2ProPlus ({be} {dev} {prec})"

    def cancel_inflight(self) -> None:
        """Cooperatively cancel the active in-flight synthesis request."""
        self._active_cancel.set()
        req_id = self._active_req_id
        worker = self._worker
        if worker is not None and req_id:
            with contextlib.suppress(Exception):
                worker.send_cancel(req_id)

    def close(self) -> None:
        self._closed = True
        self._active_cancel.set()
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close()

    # ------------------------------------------------------------------
    # Multi-track ge_mix resolution & persistence
    # ------------------------------------------------------------------
    def _current_weight_hashes(self) -> tuple[str, str]:
        digests = self._runtime_device_info.get("weight_digests") or {}
        s2g = str(digests.get("v2Pro/s2Gv2ProPlus.pth") or "").strip().lower()
        sv = str(digests.get("sv/pretrained_eres2netv2w24s4ep4.ckpt") or "").strip().lower()
        if len(s2g) == 64 and len(sv) == 64:
            return s2g, sv
        status = self.runtime_status(verify_sha256=False)
        return str(status["s2g_sha256"]), str(status["sv_sha256"])

    def extract_or_blend_ge(
        self,
        voice_profile: Any | None,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, bool, dict[str, Any]]:
        """Resolve cached ``.gsv_ge.npz`` or extract/blend via worker and persist it.

        Returns ``(npz_bytes, cache_hit, meta)``.
        """
        if voice_profile is None:
            raise ValueError("缺少声线配置（VoicePack），无法解析 GPT-SoVITS 声线特征。")
        recipe_digest = compute_preset_recipe_digest(voice_profile)
        s2g_sha, sv_sha = self._current_weight_hashes()
        model_version = compute_gpt_sovits_ge_model_version(s2g_sha, sv_sha)
        mem_key = f"{recipe_digest}:{model_version}"

        # 1. In-memory validated cache hit (skips repeated zip decompression & validation)
        cached_entry = self._mem_ge_cache.get(mem_key)
        if cached_entry is not None:
            self._mem_ge_cache.move_to_end(mem_key)
            cached_bytes, cached_meta = cached_entry
            return cached_bytes, True, dict(cached_meta)

        # 2. Persistent repository vector cache hit
        if callable(self.gpt_ge_resolver):
            resolved = self.gpt_ge_resolver(
                voice_profile,
                model_version=model_version,
            )
            if isinstance(resolved, tuple):
                path = resolved[0] if len(resolved) >= 1 else None
                resolve_reason = str(resolved[1]) if len(resolved) >= 2 else ""
            else:
                path = resolved
                resolve_reason = ""
            if path is not None and Path(path).is_file():
                raw = Path(path).read_bytes()
                try:
                    _ge, meta = parse_and_validate_gpt_sovits_ge_npz(
                        raw,
                        expected_recipe_digest=recipe_digest,
                        expected_s2g_sha256=s2g_sha,
                        expected_sv_sha256=sv_sha,
                    )
                except ValueError as exc:
                    logger.warning(
                        "Ignoring invalid cached GPT-SoVITS ge vector (%s): %s",
                        path,
                        exc,
                    )
                else:
                    meta_with_key = dict(meta)
                    meta_with_key["_ge_cache_key"] = mem_key
                    self._store_mem_ge_cache(mem_key, raw, meta_with_key)
                    return raw, True, dict(meta_with_key)
            elif resolve_reason:
                logger.debug("GPT-SoVITS ge cache miss: %s", resolve_reason)

        if _is_cancelled(cancel_check) or self._active_cancel.is_set():
            raise RuntimeError("提取声线特征已取消。")

        # 3. Extract & blend via resident worker
        tracks, weights = extract_active_tracks_and_weights(voice_profile)
        with self._lock:
            worker = self._ensure_worker()
            s2g_sha, sv_sha = self._current_weight_hashes()
            model_version = compute_gpt_sovits_ge_model_version(s2g_sha, sv_sha)
            req_id = f"ge_{uuid.uuid4().hex[:12]}"
            worker.send(
                {
                    "cmd": "extract_ge",
                    "req_id": req_id,
                    "tracks": tracks,
                    "weights": weights,
                    "recipe_digest": recipe_digest,
                }
            )
            frame = worker.read_frame()
            if frame is None:
                self._reset_broken_worker()
                raise RuntimeError("GPT-SoVITS worker 在提取声线特征时意外退出。")
            hdr, payload = frame
            if hdr.get("type") == "error":
                self._handle_worker_error_frame(hdr)
                raise RuntimeError(f"提取 GPT-SoVITS 声线特征失败：{hdr.get('error')}")
            if hdr.get("type") != "ge_result" or not payload:
                raise RuntimeError(f"GPT-SoVITS worker 返回异常帧：{hdr}")

        _ge, meta = parse_and_validate_gpt_sovits_ge_npz(
            payload,
            expected_recipe_digest=recipe_digest,
            expected_s2g_sha256=s2g_sha,
            expected_sv_sha256=sv_sha,
        )
        final_key = f"{recipe_digest}:{model_version}"
        meta_with_key = dict(meta)
        meta_with_key["_ge_cache_key"] = final_key
        self._store_mem_ge_cache(final_key, payload, meta_with_key)

        if callable(self.gpt_ge_saver):
            self.gpt_ge_saver(
                voice_profile,
                payload,
                model_version=model_version,
            )
        return payload, False, dict(meta_with_key)

    def _store_mem_ge_cache(self, key: str, raw: bytes, meta: dict[str, Any]) -> None:
        self._mem_ge_cache[key] = (raw, dict(meta))
        self._mem_ge_cache.move_to_end(key)
        while len(self._mem_ge_cache) > self._max_mem_ge_cache:
            self._mem_ge_cache.popitem(last=False)

    def prewarm_voice_profile(
        self,
        voice_profile: Any | None,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Pre-extract and persist ``ge_mix`` for ``voice_profile``."""
        if not self.is_real_model_ready():
            st = self.runtime_status(verify_sha256=False)
            return {"ok": False, "reason": "not_ready", "message": st["reason_zh"]}
        try:
            _npz, hit, meta = self.extract_or_blend_ge(
                voice_profile, cancel_check=cancel_check
            )
            return {
                "ok": True,
                "cache_hit": hit,
                "space": ENGINE_SPACE_GPT_SOVITS_V2PP_GE,
                "meta": meta,
                "message": "GPT-SoVITS v2ProPlus 声线特征已就绪。",
            }
        except Exception as exc:
            return {"ok": False, "reason": "error", "message": str(exc)}

    def _reset_broken_worker(self) -> None:
        worker = self._worker
        self._worker = None
        self._worker_cached_ge_keys.clear()
        self._worker_supports_ge_cache = False
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.kill()

    def _handle_worker_error_frame(self, hdr: Mapping[str, Any]) -> None:
        """Synchronize engine device state with a worker error frame and discard corrupted workers."""
        fallback_failed = bool(hdr.get("fallback_failed", False))
        worker_corrupted = bool(
            hdr.get("worker_corrupted", False)
            or hdr.get("corrupted", False)
            or (hdr.get("loaded") is False)
        )
        err_prec = str(hdr.get("precision") or "").strip().lower()
        if hdr.get("fp16_fallback_reason"):
            self._runtime_device_info["fp16_fallback_reason"] = str(
                hdr["fp16_fallback_reason"]
            )
        if fallback_failed or worker_corrupted:
            # Never falsely mark a failed-downgrade/corrupted worker as recovered FP32.
            if err_prec == "fp16":
                self._runtime_device_info["precision"] = "fp16"
                self.precision = "fp16"
            self._runtime_device_info["fallback_failed"] = fallback_failed
            self._runtime_device_info["worker_corrupted"] = worker_corrupted
            self._reset_broken_worker()
            return
        if err_prec in ("fp16", "fp32"):
            self._runtime_device_info["precision"] = err_prec
            self.precision = err_prec

    # ------------------------------------------------------------------
    # True streaming synthesis (TTSService compatible)
    # ------------------------------------------------------------------
    def _split_long_text(self, text: str) -> list[str]:
        clean = strip_rich_text(text).strip()
        if not clean:
            return []
        if len(clean) <= 60:
            return [clean]
        groups = split_rich_text_chunks(
            clean,
            first_clause_min_chars=14,
            soft_split_min_chars=32,
            min_tail_chars=8,
            hard_cap_chars=80,
        )
        pieces: list[str] = []
        for group in groups:
            piece = "".join(seg.text for seg in group if seg.kind == "text" and seg.text).strip()
            if piece:
                pieces.append(piece)
        return pieces or [clean]

    def synthesize_stream(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
        seed: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[TTSProgressEvent], None] | None = None,
        **extra_kwargs: Any,
    ) -> Iterator[GptSovitsStreamChunk]:
        """Yield incremental 32 kHz mono float32 PCM chunks directly from GPT-SoVITS v2ProPlus."""
        _ = voice_id, emotion, emotion_intensity, extra_kwargs
        clean_text = strip_rich_text(text).strip()
        if not clean_text or not is_valid_speakable_text(clean_text):
            yield GptSovitsStreamChunk(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=GPT_SOVITS_SAMPLE_RATE,
                chunk_index=0,
                elapsed_sec=0.0,
                is_final=True,
                engine_name=self.engine_name,
                backend=str(self._runtime_device_info.get("actual_backend", "cpu")),
                device=str(self._runtime_device_info.get("actual_device", "cpu")),
                device_name=str(self._runtime_device_info.get("actual_device_name", "CPU")),
                metadata={"cancelled": False},
            )
            return

        req_lang = normalize_tts_language(
            extra_kwargs.get("language") or self.language,
            allow_legacy_jp=True,
        )
        if is_unsupported_jp_language(req_lang):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)

        if not self.is_real_model_ready():
            st = self.runtime_status(verify_sha256=False)
            raise RuntimeError(
                f"GPT-SoVITS v2ProPlus 尚未就绪（not_ready），拒绝静默回退旧引擎：{st['reason_zh']}"
            )

        self._active_cancel.clear()

        def _cancelled() -> bool:
            return self._closed or self._active_cancel.is_set() or _is_cancelled(cancel_check)

        event_cb = (
            (lambda ev: on_progress(coerce_progress_event(ev)))
            if on_progress is not None
            else None
        )

        if event_cb is not None:
            event_cb(TTSProgressEvent(stage="reference", message="正在准备 GPT-SoVITS 声线特征…"))

        ge_npz, _cache_hit, _ge_meta = self.extract_or_blend_ge(
            voice_profile, cancel_check=_cancelled
        )
        effective_speed = _clamp_speed(float(speed) * self.speed_multiplier)
        saved_seed, saved_sampling = extract_voice_gpt_audition_params(voice_profile)
        raw_sampling_override = extra_kwargs.get("sampling_params")
        sampling = normalize_gpt_sampling_params(
            raw_sampling_override if isinstance(raw_sampling_override, Mapping) else saved_sampling
        )
        if seed is not None:
            base_seed = int(seed)
        elif saved_seed is not None:
            base_seed = int(saved_seed)
        else:
            base_seed = int(self.seed)
        self._last_synthesis_meta = {
            "seed": base_seed,
            "sampling_params": dict(sampling),
            "engine_name": self.engine_name,
            "language": req_lang,
        }
        segments = self._split_long_text(clean_text)

        t0 = time.perf_counter()
        global_chunk_idx = 0
        warnings = self._build_device_warnings()

        for seg_idx, seg_text in enumerate(segments):
            if _cancelled():
                yield GptSovitsStreamChunk(
                    samples=np.zeros(0, dtype=np.float32),
                    sample_rate=GPT_SOVITS_SAMPLE_RATE,
                    chunk_index=global_chunk_idx,
                    elapsed_sec=round(time.perf_counter() - t0, 4),
                    is_final=True,
                    engine_name=self.engine_name,
                    backend=str(self._runtime_device_info.get("actual_backend", "cpu")),
                    device=str(self._runtime_device_info.get("actual_device", "cpu")),
                    device_name=str(self._runtime_device_info.get("actual_device_name", "CPU")),
                    used_cpu_fallback=bool(self._runtime_device_info.get("used_cpu_fallback", False)),
                    warnings=warnings,
                    truncated=True,
                    metadata={"cancelled": True},
                )
                return

            with self._lock:
                worker = self._ensure_worker()
                warnings = self._build_device_warnings()
                req_id = f"syn_{uuid.uuid4().hex[:12]}"
                self._active_req_id = req_id
                cancel_sent_at: float | None = None
                ge_cache_key = str(_ge_meta.get("_ge_cache_key") or _ge_meta.get("recipe_digest") or "")
                send_payload = (
                    b""
                    if (
                        self._worker_supports_ge_cache
                        and ge_cache_key
                        and ge_cache_key in self._worker_cached_ge_keys
                    )
                    else ge_npz
                )
                try:
                    worker.send(
                        {
                            "cmd": "synthesize_stream",
                            "req_id": req_id,
                            "text": seg_text,
                            "language": req_lang,
                            "ge_cache_key": ge_cache_key,
                            "seed": base_seed + seg_idx,
                            "speed": effective_speed,
                            "chunk_length": self.chunk_length,
                            "overlap_length": self.overlap_length,
                            "top_k": int(sampling["top_k"]),
                            "top_p": float(sampling["top_p"]),
                            "temperature": float(sampling["temperature"]),
                            "repetition_penalty": float(sampling["repetition_penalty"]),
                            "noise_scale": float(sampling["noise_scale"]),
                        },
                        send_payload,
                    )
                    if self._worker_supports_ge_cache and ge_cache_key:
                        self._worker_cached_ge_keys.add(ge_cache_key)
                    while True:
                        if _cancelled() and cancel_sent_at is None:
                            cancel_sent_at = time.perf_counter()
                            with contextlib.suppress(Exception):
                                worker.send_cancel(req_id)

                        frame = worker.read_frame()
                        if frame is None:
                            self._reset_broken_worker()
                            if _cancelled():
                                yield GptSovitsStreamChunk(
                                    samples=np.zeros(0, dtype=np.float32),
                                    sample_rate=GPT_SOVITS_SAMPLE_RATE,
                                    chunk_index=global_chunk_idx,
                                    elapsed_sec=round(time.perf_counter() - t0, 4),
                                    is_final=True,
                                    engine_name=self.engine_name,
                                    backend=str(self._runtime_device_info.get("actual_backend", "cpu")),
                                    device=str(self._runtime_device_info.get("actual_device", "cpu")),
                                    device_name=str(self._runtime_device_info.get("actual_device_name", "CPU")),
                                    used_cpu_fallback=bool(self._runtime_device_info.get("used_cpu_fallback", False)),
                                    warnings=warnings,
                                    truncated=True,
                                    metadata={"cancelled": True},
                                )
                                return
                            raise RuntimeError("GPT-SoVITS worker 在流式合成期间意外退出。")

                        hdr, payload = frame
                        if hdr.get("req_id") and hdr.get("req_id") != req_id:
                            continue
                        ftype = str(hdr.get("type") or "")
                        if ftype == "error":
                            self._handle_worker_error_frame(hdr)
                            raise RuntimeError(f"GPT-SoVITS 流式合成失败：{hdr.get('error')}")
                        if ftype == "chunk":
                            if _cancelled():
                                if cancel_sent_at is None:
                                    cancel_sent_at = time.perf_counter()
                                    with contextlib.suppress(Exception):
                                        worker.send_cancel(req_id)
                                elif (time.perf_counter() - cancel_sent_at) > self._cancel_kill_timeout_sec:
                                    self._reset_broken_worker()
                                    yield GptSovitsStreamChunk(
                                        samples=np.zeros(0, dtype=np.float32),
                                        sample_rate=GPT_SOVITS_SAMPLE_RATE,
                                        chunk_index=global_chunk_idx,
                                        elapsed_sec=round(time.perf_counter() - t0, 4),
                                        is_final=True,
                                        engine_name=self.engine_name,
                                        backend=str(self._runtime_device_info.get("actual_backend", "cpu")),
                                        device=str(self._runtime_device_info.get("actual_device", "cpu")),
                                        device_name=str(self._runtime_device_info.get("actual_device_name", "CPU")),
                                        used_cpu_fallback=bool(self._runtime_device_info.get("used_cpu_fallback", False)),
                                        warnings=warnings,
                                        truncated=True,
                                        metadata={"cancelled": True},
                                    )
                                    return
                                continue

                            pcm = float32_pcm_from_bytes(payload)
                            sr = int(hdr.get("sample_rate") or GPT_SOVITS_SAMPLE_RATE)
                            if abs(float(pitch_shift)) > 1e-3 and pcm.size > 0:
                                pcm = shift_pitch_formant_preserving(pcm, sr, float(pitch_shift))
                            is_last_chunk = bool(hdr.get("is_final", False)) and (
                                seg_idx == len(segments) - 1
                            )
                            yield GptSovitsStreamChunk(
                                samples=pcm,
                                sample_rate=sr,
                                chunk_index=global_chunk_idx,
                                elapsed_sec=round(time.perf_counter() - t0, 4),
                                is_final=is_last_chunk,
                                engine_name=self.engine_name,
                                backend=str(self._runtime_device_info.get("actual_backend", "cpu")),
                                device=str(self._runtime_device_info.get("actual_device", "cpu")),
                                device_name=str(self._runtime_device_info.get("actual_device_name", "CPU")),
                                used_cpu_fallback=bool(self._runtime_device_info.get("used_cpu_fallback", False)),
                                warnings=warnings if global_chunk_idx == 0 else (),
                                truncated=False,
                                metadata={
                                    "cancelled": False,
                                    "tokens": int(hdr.get("tokens", 0) or 0),
                                    "segment_index": seg_idx,
                                    "seed": base_seed,
                                    "sampling_params": dict(sampling),
                                },
                            )
                            global_chunk_idx += 1
                        elif ftype == "done":
                            done_prec = str(hdr.get("precision") or "").strip().lower()
                            if done_prec in ("fp16", "fp32"):
                                self._runtime_device_info["precision"] = done_prec
                                self.precision = done_prec
                            was_cancelled = bool(hdr.get("cancelled", False)) or _cancelled()
                            if was_cancelled:
                                yield GptSovitsStreamChunk(
                                    samples=np.zeros(0, dtype=np.float32),
                                    sample_rate=int(hdr.get("sample_rate") or GPT_SOVITS_SAMPLE_RATE),
                                    chunk_index=global_chunk_idx,
                                    elapsed_sec=round(time.perf_counter() - t0, 4),
                                    is_final=True,
                                    engine_name=self.engine_name,
                                    backend=str(hdr.get("actual_backend") or self._runtime_device_info.get("actual_backend", "cpu")),
                                    device=str(hdr.get("actual_device") or self._runtime_device_info.get("actual_device", "cpu")),
                                    device_name=str(hdr.get("actual_device_name") or self._runtime_device_info.get("actual_device_name", "CPU")),
                                    used_cpu_fallback=bool(hdr.get("used_cpu_fallback", self._runtime_device_info.get("used_cpu_fallback", False))),
                                    warnings=warnings if global_chunk_idx == 0 else (),
                                    truncated=True,
                                    metadata={"cancelled": True},
                                )
                                return
                            break
                finally:
                    if self._active_req_id == req_id:
                        self._active_req_id = None

    # ------------------------------------------------------------------
    # Whole-utterance synthesis & 24 kHz rawgain neutral anchor
    # ------------------------------------------------------------------
    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
        seed: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
        apply_postprocess: bool = True,
        **extra_kwargs: Any,
    ) -> SynthesizedAudio:
        """Synthesize full mono float32 audio via streaming chunks, returning ``SynthesizedAudio``."""
        parts: list[np.ndarray] = []
        sr = GPT_SOVITS_SAMPLE_RATE
        warnings_acc: list[str] = []
        truncated = False
        used_seed: int | None = None
        used_sampling: dict[str, Any] = {}
        for chunk in self.synthesize_stream(
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            seed=seed,
            cancel_check=cancel_check,
            on_progress=progress_event_callback,
            **extra_kwargs,
        ):
            sr = int(chunk.sample_rate or sr)
            if chunk.samples.size > 0:
                parts.append(chunk.samples)
            if used_seed is None and isinstance(chunk.metadata, Mapping) and chunk.metadata.get("seed") is not None:
                used_seed = int(chunk.metadata["seed"])
                if isinstance(chunk.metadata.get("sampling_params"), Mapping):
                    used_sampling = dict(chunk.metadata["sampling_params"])
            for w in chunk.warnings:
                if w and w not in warnings_acc:
                    warnings_acc.append(w)
            if chunk.truncated or bool((chunk.metadata or {}).get("cancelled", False)):
                truncated = True

        raw_wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        out_wav = raw_wav
        if apply_postprocess and out_wav.size > 0:
            out_wav, _pp_stats = postprocess_audio(
                out_wav, sr, options=self.postprocess_options, collect_stats=False
            )

        info = self._runtime_device_info
        resolved_voice_id = str(
            voice_id or getattr(voice_profile, "id", "") or ""
        )
        if used_seed is not None:
            with contextlib.suppress(Exception):
                self._last_synthesis_meta = {
                    "seed": used_seed,
                    "sampling_params": dict(used_sampling),
                    "engine_name": self.engine_name,
                }
        return SynthesizedAudio(
            samples=out_wav,
            sample_rate=sr,
            duration_sec=round(float(out_wav.size) / float(sr), 4) if sr > 0 else 0.0,
            voice_id=resolved_voice_id,
            text=strip_rich_text(text).strip(),
            engine_name=self.engine_name,
            blend_applied=True,
            blend_fallback_reason="",
            synthesis_mode_detail=self._synthesis_mode_detail(),
            backend=str(info.get("actual_backend") or "cpu"),
            device=str(info.get("actual_device") or "cpu"),
            device_name=str(info.get("actual_device_name") or "CPU"),
            warnings=tuple(warnings_acc),
            truncated=truncated,
            raw_samples=raw_wav.copy(),
            raw_sample_rate=sr,
        )

    async def synthesize_async(
        self,
        text: str,
        **kwargs: Any,
    ) -> SynthesizedAudio:
        return await asyncio.to_thread(self.synthesize, text, **kwargs)

    def set_language(self, language: str) -> str:
        """Switch active synthesis language (ZH / EN; legacy JP preserved for explicit rejection)."""
        self.language = normalize_tts_language(language, allow_legacy_jp=True)
        return self.language

    def synthesize_neutral_anchor(
        self,
        text: str,
        voice_profile: Any | None,
        *,
        seed: int | None = None,
        sampling_params: Mapping[str, Any] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, int, bytes, dict[str, Any]]:
        """Generate a deterministic 24 kHz PCM16 rawgain neutral anchor WAV for finalization.

        Uses ``ref_free=True``, ``speed=1.0``, no pitch shift, no postprocessing,
        and band-limited 32 kHz -> 24 kHz rawgain resampling.
        """
        if is_unsupported_jp_language(self.language):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)
        clean_text = strip_rich_text(text).strip() or DEFAULT_ANCHOR_TEXT
        if not self.is_real_model_ready():
            st = self.runtime_status(verify_sha256=False)
            raise RuntimeError(
                f"GPT-SoVITS v2ProPlus 尚未就绪（not_ready），无法生成定稿参考音：{st['reason_zh']}"
            )
        saved_seed, saved_sampling = extract_voice_gpt_audition_params(voice_profile)
        eff_seed = int(seed) if seed is not None else (int(saved_seed) if saved_seed is not None else int(self.seed))
        eff_sampling = normalize_gpt_sampling_params(
            sampling_params if isinstance(sampling_params, Mapping) else saved_sampling
        )
        ge_npz, cache_hit, ge_meta = self.extract_or_blend_ge(
            voice_profile, cancel_check=cancel_check
        )
        with self._lock:
            worker = self._ensure_worker()
            req_id = f"anc_{uuid.uuid4().hex[:12]}"
            ge_cache_key = str(ge_meta.get("_ge_cache_key") or ge_meta.get("recipe_digest") or "")
            send_payload = (
                b""
                if (
                    self._worker_supports_ge_cache
                    and ge_cache_key
                    and ge_cache_key in self._worker_cached_ge_keys
                )
                else ge_npz
            )
            worker.send(
                {
                    "cmd": "synthesize_anchor",
                    "req_id": req_id,
                    "text": clean_text,
                    "ge_cache_key": ge_cache_key,
                    "seed": eff_seed,
                    "speed": 1.0,
                    "top_k": int(eff_sampling["top_k"]),
                    "top_p": float(eff_sampling["top_p"]),
                    "temperature": float(eff_sampling["temperature"]),
                    "repetition_penalty": float(eff_sampling["repetition_penalty"]),
                    "noise_scale": float(eff_sampling["noise_scale"]),
                },
                send_payload,
            )
            if self._worker_supports_ge_cache and ge_cache_key:
                self._worker_cached_ge_keys.add(ge_cache_key)
            frame = worker.read_frame()
            if frame is None:
                self._reset_broken_worker()
                raise RuntimeError("GPT-SoVITS worker 在生成定稿参考音时意外退出。")
            hdr, payload = frame
            if hdr.get("type") == "error":
                self._handle_worker_error_frame(hdr)
                raise RuntimeError(f"生成定稿参考音失败：{hdr.get('error')}")
            if hdr.get("type") != "anchor_result":
                raise RuntimeError(f"GPT-SoVITS worker 返回异常定稿帧：{hdr}")
            anc_prec = str(hdr.get("precision") or "").strip().lower()
            if anc_prec in ("fp16", "fp32"):
                self._runtime_device_info["precision"] = anc_prec
                self.precision = anc_prec

        wav32 = float32_pcm_from_bytes(payload)
        src_sr = int(hdr.get("sample_rate") or GPT_SOVITS_SAMPLE_RATE)
        if wav32.size == 0:
            raise RuntimeError("GPT-SoVITS 生成的定稿参考音为空。")
        wav24, resample_method = resample_32k_to_24k_rawgain(wav32, src_sr=src_sr)
        wav_bytes = encode_pcm16_wav_bytes(wav24, GPT_SOVITS_ANCHOR_SAMPLE_RATE)
        meta = {
            "engine_family": GPT_SOVITS_ENGINE_FAMILY,
            "engine_name": self.engine_name,
            "ref_text": clean_text,
            "seed": eff_seed,
            "sampling_params": dict(eff_sampling),
            "source_sample_rate": src_sr,
            "sample_rate": GPT_SOVITS_ANCHOR_SAMPLE_RATE,
            "resample_method": resample_method,
            "duration_sec": round(float(wav24.size) / float(GPT_SOVITS_ANCHOR_SAMPLE_RATE), 3),
            "ge_cache_hit": cache_hit,
            "ge_meta": ge_meta,
            "actual_backend": str(hdr.get("actual_backend") or self._runtime_device_info.get("actual_backend", "cpu")),
            "actual_device": str(hdr.get("actual_device") or self._runtime_device_info.get("actual_device", "cpu")),
        }
        return wav24, GPT_SOVITS_ANCHOR_SAMPLE_RATE, wav_bytes, meta


__all__ = [
    "DEFAULT_ANCHOR_TEXT",
    "DEFAULT_GPT_SAMPLING_PARAMS",
    "ENGINE_NAME_GPT_SOVITS_V2PROPLUS",
    "GPT_SOVITS_ANCHOR_SAMPLE_RATE",
    "GPT_SOVITS_SAMPLE_RATE",
    "GptSovitsStreamChunk",
    "GptSovitsV2ProPlusEngine",
    "MAX_GPT_SEED",
    "draw_random_gpt_seed",
    "encode_pcm16_wav_bytes",
    "extract_active_tracks_and_weights",
    "extract_voice_gpt_audition_params",
    "normalize_gpt_sampling_params",
    "resample_32k_to_24k_rawgain",
]
