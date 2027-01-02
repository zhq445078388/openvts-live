"""Isolated IndexTTS 2.5 Q8_0 (``audio.cpp``) native C API TTS engine (`xhigh` tier).

Manages a resident headless ``audiocpp.dll`` worker subprocess communicating
strictly over length-prefixed binary anonymous stdin/stdout pipes (ZERO HTTP,
ZERO SSE, ZERO sockets, ZERO listening ports, ZERO ``audiocpp_server.exe``):

- Offline synthesis & host-segmented streaming returning 22050 Hz mono float32 PCM.
- Native 8-dimensional emotion control via ``options.emotion_vector`` ordered as
  ``[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`` plus
  ``options.emotion_alpha`` (0..1); optional ``use_emotion_text`` / ``emotion_text``.
- True in-flight cancellation via ``audiocpp_cancel_session`` followed by session
  recreation while keeping the model resident in memory.
- No native paralinguistic tags (laughter/breath) and no native multi-track mixing
  API (multi-track/built-in voices bridge via ``OpenVoiceNeutralReferenceGenerator``).
- Auto-provisions app-private x64 ``soxr.dll`` from ``runtime/deps/soxr/`` when
  missing (zero global PATH dependency); always preserves original reference WAVs
  and sample rates without silent downsampling or cropping.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.indextts25_assets import (
    INDEXTTS25_ENGINE_FAMILY,
    INDEXTTS25_EXPECTED_SAMPLE_RATE,
    INDEXTTS25_LICENSE_NOTICE_ZH,
    INDEXTTS25_TESTED_BOUNDARIES_ZH,
    detect_vulkan_discrete_gpu,
    ensure_indextts25_private_soxr,
    indextts25_refs_dir,
    indextts25_root_dir,
    indextts25_runtime_status,
    prepare_indextts25_reference_for_runtime,
    resolve_indextts25_asset_paths,
    resolve_indextts25_dll_dir,
)
from openvts_live.storage.voice_assets import file_sha256, sanitize_icl_anchor_meta
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_VOICEMIXER_PRESET_ID,
    resolve_legacy_voice_id,
)
from openvts_live.tts.bridge_errors import (
    ensure_bridge_dependency_detail,
    is_gpt_sovits_bridge_dependency_error,
)
from openvts_live.tts.cosyvoice3_engine import (
    DEFAULT_PRESET_BY_LANG,
    DEFAULT_PROMPT_TEXT,
    DEFAULT_PROMPT_TEXT_EN,
    NeutralReferenceGenerator,
    OpenVoiceNeutralReferenceGenerator,
    _trim_wav_if_too_long,
    _validate_cached_ref,
)
from openvts_live.tts.cosyvoice_prosody import (
    DEFAULT_EMOTION_INTENSITY,
    EMOTION_ALIASES,
    clamp_emotion_intensity,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    UNSUPPORTED_JP_TTS_MESSAGE,
    SynthesizedAudio,
    _clamp_speed,
    _clamp_speed_multiplier,
    describe_exception,
    is_unsupported_jp_language,
    normalize_tts_language,
)
from openvts_live.tts.native_ipc import (
    NativePipeClient,
    build_no_http_worker_env,
    float32_pcm_from_bytes,
)
from openvts_live.tts.pitch import (
    shift_pitch_formant_preserving,
    time_stretch_preserving_pitch,
    transform_speed_and_pitch,
)
from openvts_live.tts.postprocess import (
    normalize_postprocess_options,
    postprocess_audio,
)

logger = logging.getLogger(__name__)

ENGINE_NAME_INDEXTTS25 = "indextts2.5-q8_0-gguf"
MISSING_INDEXTTS25_MESSAGE = (
    "超高档语音引擎（IndexTTS 2.5 Q8_0 · audio.cpp）尚未安装或运行组件不完整"
)

# Fixed 8-dim emotion order for IndexTTS 2.5:
# [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
INDEXTTS25_EMOTION_DIMENSIONS: tuple[str, ...] = (
    "happy",
    "angry",
    "sad",
    "afraid",
    "disgusted",
    "melancholic",
    "surprised",
    "calm",
)

# Canonical live/rich-text emotion -> 8-dim weight vector.
_CANONICAL_EMOTION_VECTORS: dict[str, tuple[float, ...]] = {
    # [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    "happy": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "angry": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "sad": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "fearful": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "disgusted": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "melancholic": (0.0, 0.0, 0.2, 0.0, 0.0, 0.85, 0.0, 0.0),
    "surprised": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "calm": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    # Extended live-streaming emotions mapped cleanly onto the 8 native axes
    "crying": (0.0, 0.0, 0.85, 0.0, 0.0, 0.4, 0.0, 0.0),
    "excited": (0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 0.0),
    "playful": (0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.15),
    "friendly": (0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45),
    "gentle": (0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75),
    "serious": (0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85),
    "emphasis": (0.15, 0.25, 0.0, 0.0, 0.0, 0.0, 0.2, 0.55),
    "questioning": (0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.65, 0.35),
    "thinking": (0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.8),
    "shy": (0.35, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5),
    "proud": (0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.3),
    "tired": (0.0, 0.0, 0.25, 0.0, 0.0, 0.7, 0.0, 0.3),
    "embarrassed": (0.15, 0.0, 0.15, 0.35, 0.0, 0.0, 0.2, 0.25),
    "tsundere": (0.25, 0.55, 0.0, 0.0, 0.15, 0.0, 0.1, 0.0),
    "sarcastic": (0.2, 0.25, 0.0, 0.0, 0.55, 0.0, 0.0, 0.2),
}

_EXTRA_EMOTION_ALIASES: dict[str, str] = {
    "afraid": "fearful",
    "fear": "fearful",
    "melancholic": "melancholic",
    "melancholy": "melancholic",
    "低落": "melancholic",
    "忧郁": "melancholic",
    "惆怅": "melancholic",
    "失落": "melancholic",
    "委屈": "sad",
    "难过": "sad",
    "伤心": "sad",
    "生气": "angry",
    "愤怒": "angry",
    "惊讶": "surprised",
    "吃惊": "surprised",
    "害怕": "fearful",
    "恐惧": "fearful",
    "紧张": "fearful",
    "嫌弃": "disgusted",
    "厌恶": "disgusted",
    "哭腔": "crying",
    "啜泣": "crying",
    "撒娇": "playful",
    "俏皮": "playful",
    "害羞": "shy",
    "腼腆": "shy",
    "疑问": "questioning",
    "好奇": "questioning",
    "思考": "thinking",
    "严肃": "serious",
    "强调": "emphasis",
    "兴奋": "excited",
    "友好": "friendly",
    "温柔": "gentle",
    "平静": "calm",
    "冷静": "calm",
    "开心": "happy",
    "快乐": "happy",
    "高兴": "happy",
    "neutral": "neutral",
    "自然": "neutral",
    "默认": "neutral",
    "无": "neutral",
}

_LANG_TO_AUDIOCPP: dict[str, str] = {
    "ZH": "zh",
    "EN": "en",
}

_MIN_PITCH_SHIFT = -6.0
_MAX_PITCH_SHIFT = 6.0
_PEAK_CEILING = 0.98
_NEAR_SILENCE_RMS_DBFS = -55.0
_NEAR_SILENCE_RMS_LINEAR = 10.0 ** (_NEAR_SILENCE_RMS_DBFS / 20.0)
_SERVER_LOG_TAIL_BYTES = 2400
_MAX_INIT_RETRIES = 2
_INIT_RETRY_COOLDOWN_SEC = 3.0


def _format_vec_component(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def map_live_emotion_to_indextts25(
    emotion: str | None,
    intensity: float | None = None,
    *,
    warn_unknown: bool = False,
) -> tuple[str | None, float | None]:
    """Map live/rich-text emotion + intensity to IndexTTS 2.5 8-dim vector & alpha.

    8-dim vector order is fixed as:
    ``[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]``.
    Returns ``(None, None)`` when ``emotion`` is empty, ``neutral``, or unrecognized.
    """
    raw = str(emotion or "").strip()
    if not raw:
        return None, None
    key = raw.lower()
    canonical = _EXTRA_EMOTION_ALIASES.get(key) or _EXTRA_EMOTION_ALIASES.get(raw)
    if canonical is None:
        canonical = EMOTION_ALIASES.get(key) or EMOTION_ALIASES.get(raw)
    if canonical is None and key in _CANONICAL_EMOTION_VECTORS:
        canonical = key

    if not canonical or canonical == "neutral":
        if not canonical and warn_unknown:
            logger.warning("IndexTTS 2.5 unrecognized emotion %r; falling back to natural.", raw)
        return None, None

    vec = _CANONICAL_EMOTION_VECTORS.get(canonical)
    if vec is None:
        if warn_unknown:
            logger.warning("IndexTTS 2.5 unmapped emotion %r (%r); using natural.", raw, canonical)
        return None, None

    if intensity is None:
        alpha = float(DEFAULT_EMOTION_INTENSITY)
    else:
        alpha = clamp_emotion_intensity(intensity)
    vec_str = ",".join(_format_vec_component(v) for v in vec)
    return vec_str, round(alpha, 3)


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


def _is_only_punctuation(text: str) -> bool:
    import unicodedata

    if not text or not text.strip():
        return True
    return all(unicodedata.category(ch)[0] not in ("L", "N") for ch in text)


def _read_log_tail(path: Path | None, limit: int = _SERVER_LOG_TAIL_BYTES) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        data = path.read_bytes()
        if len(data) > limit:
            data = data[-limit:]
        return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM16 or IEEE FLOAT32 mono/stereo WAV bytes into mono float32 samples."""
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("音频响应不是有效的 WAV 格式。")

    fmt_tag = 1
    channels = 1
    sample_rate = INDEXTTS25_EXPECTED_SAMPLE_RATE
    bits_per_sample = 16
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        data_start = pos + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and data_start + 16 <= len(raw):
            fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, data_start
            )
        elif chunk_id == b"data":
            payload = (
                raw[data_start:]
                if chunk_size in (0, 0x7FFFFFFF)
                else raw[data_start : data_start + chunk_size]
            )
            if fmt_tag == 3 and bits_per_sample == 32:
                usable = (len(payload) // 4) * 4
                arr = np.frombuffer(payload[:usable], dtype="<f4").astype(np.float32)
            elif bits_per_sample == 16:
                usable = (len(payload) // 2) * 2
                arr = np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32) / 32768.0
            else:
                raise ValueError(f"不支持的 WAV 位深/格式：fmt={fmt_tag}, bits={bits_per_sample}")
            if channels > 1 and arr.size >= channels:
                usable_frames = (arr.size // channels) * channels
                arr = arr[:usable_frames].reshape(-1, channels).mean(axis=1, dtype=np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)
        pos = data_start + chunk_size + (chunk_size & 1)
    raise ValueError("WAV 数据缺少 data 块。")


def is_near_silence_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    rms_dbfs_threshold: float = _NEAR_SILENCE_RMS_DBFS,
) -> bool:
    """Detect empty or near-silent bad synthesis outputs using 10 ms frame RMS."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return True
    threshold_lin = 10.0 ** (float(rms_dbfs_threshold) / 20.0)
    overall_rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if not math.isfinite(overall_rms) or overall_rms < threshold_lin:
        return True
    frame_len = max(1, int(round(max(8000, int(sample_rate)) * 0.01)))
    n_frames = arr.size // frame_len
    if n_frames <= 0:
        return overall_rms < threshold_lin
    framed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
    return not bool(np.any(frame_rms >= threshold_lin))


def _apply_peak_guard(samples: np.ndarray, ceiling: float = _PEAK_CEILING) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=ceiling, neginf=-ceiling)
    peak = float(np.max(np.abs(arr)))
    if peak > ceiling and peak > 0.0:
        arr = arr * (ceiling / peak)
    return arr.astype(np.float32, copy=False)


def _write_minimal_default_ref_wav(path: Path) -> Path:
    """Create a tiny valid 16 kHz PCM16 placeholder WAV for server --voice-ref boot."""
    if path.is_file() and path.stat().st_size > 44:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    n = sr  # 1.0s low-level 220 Hz tone so --voice-ref always validates on startup
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    sig = (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
    return path


def _build_isolated_env(bin_dir: Path, private_tmp_dir: Path, *, backend: str) -> dict[str, str]:
    env = dict(os.environ)
    resolved_bin = str(bin_dir.resolve())
    private_tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_str = str(private_tmp_dir.resolve())
    old_path = env.get("PATH", "")
    filtered = [
        p
        for p in old_path.split(os.pathsep)
        if p and "llama" not in p.lower() and "ggml" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join([resolved_bin, *filtered])
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if backend == "cpu":
        env["GGML_VK_VISIBLE_DEVICES"] = ""
    return env


def _terminate_process_tree(proc: Any) -> None:
    if proc is None:
        return
    with contextlib.suppress(Exception):
        if proc.poll() is not None:
            return
    pid = getattr(proc, "pid", None)
    with contextlib.suppress(Exception):
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
            return
        except Exception:
            pass
    if os.name == "nt" and isinstance(pid, int) and pid > 0:
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


@dataclass(frozen=True, slots=True)
class Indextts25StreamChunk:
    """One segment-level audio chunk yielded by ``synthesize_stream``."""

    samples: np.ndarray
    sample_rate: int
    chunk_index: int
    elapsed_sec: float
    is_final: bool = False
    truncated: bool = False
    engine_name: str = ENGINE_NAME_INDEXTTS25
    warnings: tuple[str, ...] = ()
    streaming_granularity: str = "segment"


def default_indextts25_threads() -> int:
    """Choose adaptive default CPU thread count for IndexTTS 2.5 (overridable via env)."""
    raw = os.environ.get("OPENVTS_INDEXTTS25_THREADS", "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            val = int(raw)
            if val > 0:
                return max(1, min(32, val))
    return max(4, min((os.cpu_count() or 8) // 2, 8))


def _read_worker_frame_bounded(
    worker: Any, timeout: float | None
) -> tuple[dict[str, Any], bytes] | None:
    if timeout is None:
        return worker.read_frame()
    try:
        return worker.read_frame(timeout=max(0.05, float(timeout)))
    except TypeError:
        return worker.read_frame()


class Indextts25TTSEngine:
    """Isolated zero-port ``audiocpp`` DLL worker wrapper for IndexTTS 2.5 Q8_0 (`xhigh`)."""

    engine_name: str = ENGINE_NAME_INDEXTTS25

    def __init__(
        self,
        runtime_dir: str | Path | None = None,
        *,
        data_dir: str | Path | None = None,
        language: str = "ZH",
        backend_preference: str = "cpu",
        threads: int | None = None,
        device: str = "cpu",
        fallback_to_cpu: bool = True,
        postprocess_options: Mapping[str, bool] | None = None,
        speed_multiplier: float = 1.0,
        seed: int | None = None,
        interval_silence_ms: int = 200,
        icl_anchor_resolver: Callable[[Any], Path | None] | None = None,
        model_dir: str | Path | None = None,
        offline_dir: str | Path | None = None,
        reference_synthesizer_factory: Callable[[], Any] | None = None,
        neutral_reference_generator: NeutralReferenceGenerator | None = None,
        server_load_timeout_sec: float = 120.0,
        request_timeout_sec: float = 180.0,
        hardware_report: Mapping[str, Any] | None = None,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else None
        self.language = normalize_tts_language(language, allow_legacy_jp=True)
        raw_pref = str(backend_preference or device or "cpu").strip().lower()
        self._backend_preference: str = "vulkan" if raw_pref == "vulkan" else "cpu"
        self._device_preference: str = self._backend_preference
        self.threads = (
            max(1, min(32, int(threads)))
            if threads is not None and int(threads) > 0
            else default_indextts25_threads()
        )
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.seed = int(seed) if seed is not None else None
        self.interval_silence_ms = max(0, int(interval_silence_ms))
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir else None
        self.offline_dir = str(offline_dir or "").strip()
        self.default_sample_rate = INDEXTTS25_EXPECTED_SAMPLE_RATE
        self._sample_rate = INDEXTTS25_EXPECTED_SAMPLE_RATE
        self.server_load_timeout_sec = max(5.0, float(server_load_timeout_sec))
        self.request_timeout_sec = max(5.0, float(request_timeout_sec))
        self._hardware_report = hardware_report

        self._icl_anchor_resolver = icl_anchor_resolver
        self._reference_synthesizer_factory = reference_synthesizer_factory
        self._neutral_reference_generator: NeutralReferenceGenerator = (
            neutral_reference_generator
            if neutral_reference_generator is not None
            else OpenVoiceNeutralReferenceGenerator(
                self.runtime_dir,
                engine_factory=reference_synthesizer_factory,
            )
        )
        self._lock = threading.RLock()
        self._server_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._closed = False

        self._proc: Any | None = None
        self._worker: NativePipeClient | None = None
        self._worker_req_seq: int = 0
        self._active_req_id: str = ""
        self._server_log_path: Path | None = None
        self._base_url: str | None = None
        self._active_backend: str = ""
        self._active_bin_dir: Path | None = None
        self._vulkan_fallback_warning: str = ""
        self._load_seconds: float = 0.0
        self._init_error: str = ""
        self._init_fail_count: int = 0
        self._init_failed_at: float = 0.0

        self._fallback_engine: Any | None = None
        self._missing_warned = False
        self._file_sha_cache: dict[tuple[str, int, int], str] = {}
        self._ref_prep_cache: dict[tuple[str, int, int, str], tuple[Path, list[str]]] = {}

    @property
    def refs_dir(self) -> Path | None:
        return indextts25_refs_dir(self.runtime_dir) if self.runtime_dir else None

    @property
    def requested_device(self) -> str:
        return self._backend_preference

    @property
    def device(self) -> str:
        return self._active_backend or self._backend_preference

    @property
    def gpu_backend(self) -> str:
        return self._active_backend or self._backend_preference

    @property
    def used_cpu_fallback(self) -> bool:
        return self._backend_preference == "vulkan" and self._active_backend == "cpu"

    def _is_proc_alive(self) -> bool:
        proc = self._proc
        if proc is None:
            return False
        poll = getattr(proc, "poll", None)
        return poll() is None if callable(poll) else True

    def is_real_model_ready(self, voice_profile: Any | None = None) -> bool:
        _ = voice_profile
        if self._closed:
            return False
        if self.runtime_dir is None:
            return False
        if (
            self._init_fail_count >= _MAX_INIT_RETRIES
            and (time.monotonic() - self._init_failed_at) < _INIT_RETRY_COOLDOWN_SEC
        ):
            return False
        return bool(
            indextts25_runtime_status(
                self.runtime_dir,
                backend=self._backend_preference,
                hardware_report=self._hardware_report,
            ).get("ready")
        )

    def is_ready(self) -> bool:
        return self.is_real_model_ready()

    def set_language(self, language: str) -> None:
        self.language = normalize_tts_language(language, allow_legacy_jp=True)

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = (voice_profile, voice_id)
        return not self._closed

    def native_paralinguistic_token_for(
        self,
        cue: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> str | None:
        """IndexTTS 2.5 has NO native laughter/breath tags (never fabricate native cues)."""
        _ = (cue, voice_profile, voice_id)
        return None

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = (style, voice_profile, voice_id)
        return False

    def supports_incremental_streaming(
        self,
        *,
        pitch_shift: float = 0.0,
        speech_style: str = "normal",
    ) -> bool:
        """Return True when segment-level SSE streaming is supported for this request.

        Note: IndexTTS 2.5 streaming is segment-level (per text segment), NOT
        token-level waveform incremental streaming.
        """
        if self._closed or not self.is_real_model_ready():
            return False
        if abs(_clamp_pitch_shift(pitch_shift)) >= 1e-3:
            return False
        return str(speech_style or "normal").strip().lower() == "normal"

    def runtime_status(self) -> dict[str, Any]:
        log_tail = _read_log_tail(self._server_log_path, limit=4096)
        asset_st = (
            indextts25_runtime_status(
                self.runtime_dir,
                backend=self._backend_preference,
                hardware_report=self._hardware_report,
                log_text=log_tail,
            )
            if self.runtime_dir is not None
            else {
                "status": "missing",
                "ready": False,
                "model_ready": False,
                "runtime_ready": False,
                "cpu_ready": False,
                "vulkan_available": False,
                "vulkan_verified": False,
                "resampler": {},
                "has_soxr_dll": False,
                "soxr_status": "missing",
                "soxr_exports_valid": False,
                "missing": [],
                "reasons": [],
                "actions": [],
            }
        )
        ready = self.is_real_model_ready()
        return {
            "engine": ENGINE_NAME_INDEXTTS25,
            "engine_family": INDEXTTS25_ENGINE_FAMILY,
            "tier": "xhigh",
            "status": asset_st.get("status", "missing"),
            "ready": ready,
            "engine_ready": ready,
            "loaded": self._base_url is not None and self._is_proc_alive(),
            "model_ready": bool(asset_st.get("model_ready", ready)),
            "runtime_ready": bool(asset_st.get("runtime_ready", ready)),
            "backend": self._active_backend or self._backend_preference,
            "requested_backend": self._backend_preference,
            "device": self.device,
            "threads": self.threads,
            "cpu_ready": bool(asset_st.get("cpu_ready", ready)),
            "vulkan_available": bool(asset_st.get("vulkan_available", False)),
            "vulkan_verified": False,
            "used_cpu_fallback": self.used_cpu_fallback,
            "vulkan_fallback_warning": self._vulkan_fallback_warning,
            "sample_rate": int(self._sample_rate),
            "ipc_mode": "anonymous_pipe",
            "http_enabled": False,
            "streaming_granularity": "segment",
            "streaming_note_zh": (
                "分段流式输出（宿主切句 + 原生 C API audiocpp.dll 常驻匿名管道，无 HTTP/端口）；"
                "支持段内真实取消（audiocpp_cancel_session），取消后重建 session（模型保持常驻）。"
            ),
            "supports_native_paralinguistic": False,
            "resampler": asset_st.get("resampler", {}),
            "has_soxr_dll": bool(asset_st.get("has_soxr_dll", False)),
            "soxr_status": str(asset_st.get("soxr_status") or "missing"),
            "soxr_exports_valid": bool(asset_st.get("soxr_exports_valid", False)),
            "license_notice": INDEXTTS25_LICENSE_NOTICE_ZH,
            "tested_boundaries": list(INDEXTTS25_TESTED_BOUNDARIES_ZH),
            "load_seconds": round(self._load_seconds, 3),
            "init_error": self._init_error,
            "missing": list(asset_st.get("missing") or ()),
            "reasons": list(asset_st.get("reasons") or ()),
            "actions": list(asset_st.get("actions") or ()),
        }

    def get_status(self) -> dict[str, Any]:
        return self.runtime_status()

    # -----------------------------------------------------------------------
    # Daemon server lifecycle
    # -----------------------------------------------------------------------

    def _choose_backend_and_bin_dir(self) -> tuple[str, Path, str]:
        assert self.runtime_dir is not None
        st = indextts25_runtime_status(
            self.runtime_dir,
            backend=self._backend_preference,
            hardware_report=self._hardware_report,
        )
        paths = resolve_indextts25_asset_paths(self.runtime_dir)
        cpu_dir = paths["runtime_cpu_dir"]
        vk_dir = paths["runtime_vulkan_dir"]

        if self._backend_preference == "vulkan":
            vk_gpu_ok, _gpu_name, vk_reason = detect_vulkan_discrete_gpu(self._hardware_report)
            if st.get("vulkan_runtime_ready") and vk_gpu_ok and vk_dir is not None:
                return "vulkan", vk_dir, ""
            warn = (
                f"已配置 Vulkan 后端但不可用（{vk_reason if not vk_gpu_ok else '缺少 runtime_vulkan'}），"
                "已安全回退至 CPU 后端。"
            )
            if not self.fallback_to_cpu:
                raise RuntimeError(warn)
            logger.warning("%s", warn)
            assert cpu_dir is not None
            return "cpu", cpu_dir, warn

        assert cpu_dir is not None
        return "cpu", cpu_dir, ""

    def _next_req_id(self) -> str:
        self._worker_req_seq += 1
        return f"idx-{os.getpid()}-{self._worker_req_seq}"

    def _select_vulkan_gpu_index(self) -> tuple[int, str]:
        """Dynamically select discrete Vulkan GPU index (avoiding Intel iGPU at index 0)."""
        try:
            proc = subprocess.run(
                ["vulkaninfo", "--summary"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                devices: list[tuple[int, str, bool]] = []
                cur_idx: int | None = None
                cur_name = ""
                cur_discrete = False
                for raw_ln in proc.stdout.splitlines():
                    ln = raw_ln.strip()
                    m = re.match(r"^GPU(\d+):$", ln)
                    if m:
                        if cur_idx is not None:
                            devices.append((cur_idx, cur_name, cur_discrete))
                        cur_idx = int(m.group(1))
                        cur_name = ""
                        cur_discrete = False
                    elif ln.startswith("deviceType") and "DISCRETE_GPU" in ln:
                        cur_discrete = True
                    elif ln.startswith("deviceName"):
                        cur_name = ln.split("=", 1)[-1].strip()
                if cur_idx is not None:
                    devices.append((cur_idx, cur_name, cur_discrete))
                discrete = [d for d in devices if d[2]]
                if discrete:
                    return discrete[0][0], discrete[0][1]
        except Exception:
            pass
        return 0, ""

    @staticmethod
    def _split_host_segments(text: str) -> list[str]:
        """Host-side sentence splitting so every segment streams PCM & supports real cancel."""
        raw = str(text or "").strip()
        if not raw:
            return []
        parts = re.split(r"(?<=[。！？；!?;])", raw)
        segments = [p.strip() for p in parts if p and p.strip() and not _is_only_punctuation(p)]
        return segments or [raw]

    def _ensure_native_worker(self) -> NativePipeClient:
        """Start (or reuse) the isolated zero-port ``audiocpp.dll`` anonymous-pipe worker."""
        with self._server_lock:
            if self._closed:
                raise RuntimeError("IndexTTS 2.5 语音引擎已关闭")
            if self._worker is not None and self._worker.is_alive():
                return self._worker

            self._stop_server_locked()
            if self.runtime_dir is None or not indextts25_runtime_status(
                self.runtime_dir,
                backend=self._backend_preference,
                hardware_report=self._hardware_report,
            ).get("ready"):
                raise FileNotFoundError(MISSING_INDEXTTS25_MESSAGE)

            paths = resolve_indextts25_asset_paths(self.runtime_dir)
            model_path = paths["model_path"]
            assert model_path is not None

            backend, bin_dir, vk_warn = self._choose_backend_and_bin_dir()
            # Self-heal app-private x64 soxr.dll from bundle on upgrades/pre-existing installs.
            with contextlib.suppress(Exception):
                ensure_indextts25_private_soxr(
                    bin_dir,
                    offline_dir=self.offline_dir or None,
                    allow_download=False,
                )
            dll_dir = resolve_indextts25_dll_dir(bin_dir)
            if dll_dir is None:
                raise FileNotFoundError(f"缺少原生 C API audiocpp.dll：{bin_dir}")

            root = indextts25_root_dir(self.runtime_dir)
            private_tmp = root / "tmp"
            log_dir = root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"audiocpp_worker_{os.getpid()}.log"

            vk_dev_idx = 0
            vk_dev_name = ""
            if backend == "vulkan":
                vk_dev_idx, vk_dev_name = self._select_vulkan_gpu_index()

            child_env = build_no_http_worker_env(
                dll_dir,
                private_tmp_dir=private_tmp,
                backend=backend,
            )
            cmd = [
                sys.executable,
                "-m",
                "openvts_live.tts.indextts25_native_worker",
                "--dll-dir",
                str(dll_dir.resolve()),
                "--model",
                str(model_path.resolve()),
                "--backend",
                backend,
                "--device",
                str(vk_dev_idx),
                "--threads",
                str(self.threads),
            ]

            t0 = time.perf_counter()
            try:
                worker = NativePipeClient(
                    cmd,
                    env=child_env,
                    cwd=dll_dir.resolve(),
                    startup_timeout_sec=self.server_load_timeout_sec,
                    name="indextts25-native-worker",
                    log_path=log_path,
                )
                self._worker = worker
                self._proc = worker.proc
                self._server_log_path = log_path
                self._base_url = "native://audiocpp.dll"
                self._active_backend = backend
                self._active_bin_dir = dll_dir
                self._vulkan_fallback_warning = vk_warn
                self._load_seconds = time.perf_counter() - t0
                self._init_error = ""
                self._init_fail_count = 0
                logger.info(
                    "IndexTTS 2.5 native DLL worker ready in %.2fs (pid=%d, backend=%s, device=%d %s, NO HTTP/ports)",
                    self._load_seconds,
                    worker.pid,
                    backend,
                    vk_dev_idx,
                    vk_dev_name,
                )
                return worker
            except Exception as exc:
                self._init_error = str(exc)
                self._init_fail_count += 1
                self._init_failed_at = time.monotonic()
                self._stop_server_locked()
                raise RuntimeError(f"启动 IndexTTS 2.5 原生 DLL Worker 失败：{self._init_error}") from exc

    def _is_proc_alive(self) -> bool:
        if self._worker is not None:
            return self._worker.is_alive()
        proc = self._proc
        if proc is None:
            return False
        poll = getattr(proc, "poll", None)
        return poll() is None if callable(poll) else True

    def _stop_server_locked(self) -> None:
        worker = self._worker
        self._worker = None
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._active_backend = ""
        self._active_bin_dir = None
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close(graceful_timeout_sec=5.0)
        elif proc is not None:
            _terminate_process_tree(proc)

    def soft_cancel_inflight(self) -> None:
        """Send real ``audiocpp_cancel_session`` over the anonymous pipe."""
        self._cancel_event.set()
        worker = self._worker
        req_id = self._active_req_id
        if worker is not None and worker.is_alive():
            worker.send_cancel(req_id)

    def cancel_inflight(self) -> None:
        """Cancel in-flight run immediately via native ABI 0.8.0 (keeps model resident)."""
        self.soft_cancel_inflight()

    def switch_device(self, device: str) -> None:
        new_pref = "vulkan" if str(device or "cpu").strip().lower() == "vulkan" else "cpu"
        with self._lock:
            if new_pref == self._backend_preference:
                return
            self._backend_preference = new_pref
            self._device_preference = new_pref
            with self._server_lock:
                self._stop_server_locked()

    def close(self) -> None:
        self._closed = True
        self.soft_cancel_inflight()
        with self._server_lock:
            self._stop_server_locked()
        fb = self._fallback_engine
        self._fallback_engine = None
        if fb is not None:
            close_fn = getattr(fb, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    # -----------------------------------------------------------------------
    # Reference resolution (with legacy preset compatibility & 16k guard)
    # -----------------------------------------------------------------------

    def _resolve_icl_anchor(self, voice_profile: Any | None) -> tuple[Path, str] | None:
        """Resolve finalized neutral WAV anchor (compatible with any legacy engine_family)."""
        if voice_profile is None:
            return None
        clean = sanitize_icl_anchor_meta(getattr(voice_profile, "icl_anchor", None))
        if not clean or not clean.get("enabled", True):
            return None
        expected_sha = str(clean.get("sha256") or "").strip().lower()
        if not expected_sha:
            return None
        ref_text = str(clean.get("ref_text") or "").strip()

        candidate: Path | None = None
        if self._icl_anchor_resolver is not None:
            with contextlib.suppress(Exception):
                candidate = self._icl_anchor_resolver(voice_profile)
        if candidate is None:
            attr_path = getattr(voice_profile, "icl_anchor_path", None)
            if attr_path:
                candidate = Path(str(attr_path))
        if candidate is None or not candidate.is_file():
            return None
        try:
            actual_sha = self._cached_file_sha256(candidate)
        except OSError:
            return None
        if actual_sha != expected_sha:
            logger.warning(
                "Finalized anchor SHA mismatch for voice %s; falling back to recipe.",
                getattr(voice_profile, "id", ""),
            )
            return None
        return candidate.resolve(), ref_text

    def _voice_fingerprint(
        self,
        voice_profile: Any | None,
        voice_id: str | None,
        prompt_text: str,
        *,
        language: str = "ZH",
    ) -> tuple[str, Path | None]:
        parts: list[str] = [f"lang:{language.upper()}"]
        direct_wav: Path | None = None
        if voice_profile is not None:
            pid = str(getattr(voice_profile, "id", "") or "")
            reg = str(getattr(voice_profile, "target_vocal_register", None) or "").strip().lower()
            tracks = list(getattr(voice_profile, "tracks", None) or ())
            parts.append(f"profile:{pid}")
            parts.append(f"reg:{reg}")
            active_tracks = [t for t in tracks if float(getattr(t, "weight", 0.0)) > 0.0]
            missing_files: list[str] = []
            for t in active_tracks:
                src_type = str(getattr(t, "source_type", "")).lower()
                fps = [Path(p) for p in (getattr(t, "file_paths", None) or ()) if p]
                if (
                    src_type in ("files", "voicetracksourcetype.files")
                    and fps
                    and not any(p.is_file() for p in fps)
                ):
                    missing_files.extend(str(p) for p in fps)
                w = round(float(getattr(t, "weight", 0.0)), 6)
                vid = str(getattr(t, "voice_id", "") or "")
                fp_tokens: list[str] = []
                for p in sorted(fps, key=lambda x: str(x)):
                    if p.is_file():
                        fp_tokens.append(f"{self._cached_file_sha256(p)}:{p.stat().st_size}")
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

    def _resolve_raw_reference_wav(
        self,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        reference_wav: Path | str | None,
        language: str,
    ) -> tuple[Path, str, bool]:
        """Priority: explicit wav -> finalized icl_anchor -> single wav -> OpenVoice bridge."""
        if reference_wav is not None:
            ref_path = Path(reference_wav).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"参考音频不存在：{ref_path}")
            return _trim_wav_if_too_long(ref_path, self.refs_dir), "explicit_wav", False

        anchor = self._resolve_icl_anchor(voice_profile)
        if anchor is not None:
            a_wav, _a_text = anchor
            return _trim_wav_if_too_long(a_wav, self.refs_dir), "finalized_anchor", False

        prompt_text = DEFAULT_PROMPT_TEXT_EN if language.upper() == "EN" else DEFAULT_PROMPT_TEXT
        fp, direct_wav = self._voice_fingerprint(
            voice_profile, voice_id, prompt_text, language=language
        )
        if direct_wav is not None and direct_wav.is_file():
            return _trim_wav_if_too_long(direct_wav, self.refs_dir), "single_wav_track", False

        if self.refs_dir is None:
            raise RuntimeError("未配置 runtime_dir，无法缓存多轨/内置音色中性参考 WAV")

        cached_wav = self.refs_dir / f"{fp}.wav"
        cached_meta = self.refs_dir / f"{fp}.json"
        if not _validate_cached_ref(cached_wav, cached_meta, fp):
            with contextlib.suppress(OSError):
                cached_wav.unlink()
            with contextlib.suppress(OSError):
                cached_meta.unlink()
            self._neutral_reference_generator.generate_neutral_reference(
                prompt_text,
                out_wav=cached_wav,
                out_meta=cached_meta,
                voice_profile=voice_profile,
                voice_id=voice_id,
                fingerprint=fp,
                language=language,
            )
        return (
            _trim_wav_if_too_long(cached_wav, self.refs_dir),
            "openvoice_neutral_bridge",
            True,
        )

    def _cached_file_sha256(self, path: Path) -> str:
        resolved = path.resolve()
        st = resolved.stat()
        key = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
        cached = self._file_sha_cache.get(key)
        if cached is not None:
            return cached
        digest = file_sha256(resolved)
        self._file_sha_cache[key] = digest
        if len(self._file_sha_cache) > 64:
            self._file_sha_cache.pop(next(iter(self._file_sha_cache)))
        return digest

    def _prepare_reference_wav(
        self,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        reference_wav: Path | str | None,
        language: str,
    ) -> tuple[Path, str, bool, list[str]]:
        raw_wav, ref_kind, used_bridge = self._resolve_raw_reference_wav(
            voice_profile=voice_profile,
            voice_id=voice_id,
            reference_wav=reference_wav,
            language=language,
        )
        warnings: list[str] = []
        if self.runtime_dir is not None:
            cache_key: tuple[str, int, int, str] | None = None
            try:
                st = raw_wav.stat()
                cache_key = (
                    str(raw_wav.resolve()),
                    int(st.st_size),
                    int(st.st_mtime_ns),
                    str(self._active_bin_dir or ""),
                )
                cached = self._ref_prep_cache.get(cache_key)
                if cached is not None and cached[0].is_file():
                    return cached[0], ref_kind, used_bridge, list(cached[1])
            except OSError:
                cache_key = None
            prep = prepare_indextts25_reference_for_runtime(
                raw_wav,
                self.runtime_dir,
                backend_dir=self._active_bin_dir,
            )
            if prep.get("used_derived_copy") and prep.get("warning_zh"):
                warnings.append(str(prep["warning_zh"]))
            out_path = Path(str(prep["ref_path"]))
            if cache_key is not None:
                self._ref_prep_cache[cache_key] = (out_path, list(warnings))
                if len(self._ref_prep_cache) > 32:
                    self._ref_prep_cache.pop(next(iter(self._ref_prep_cache)))
            return out_path, ref_kind, used_bridge, warnings
        return raw_wav, ref_kind, used_bridge, warnings

    def prewarm_anchor_prompt(
        self,
        voice_profile: Any,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Prepare derived 16 kHz reference copy for a finalized anchor if needed."""
        if not self.is_real_model_ready():
            return {
                "status": "not_installed",
                "message": "超高档 IndexTTS 2.5 尚未安装。",
            }
        if callable(cancel_check) and cancel_check():
            return {"status": "cancelled", "message": "已取消参考预处理。"}
        anchor = self._resolve_icl_anchor(voice_profile)
        if anchor is None:
            return {"status": "no_anchor", "message": "当前声线未启用定稿锚点。"}
        if callable(progress_callback):
            progress_callback("正在预处理超高档参考音频…")
        if self.runtime_dir is not None:
            prep = prepare_indextts25_reference_for_runtime(anchor[0], self.runtime_dir)
            return {
                "status": "ready",
                "ref_path": prep["ref_path"],
                "used_derived_copy": prep["used_derived_copy"],
                "message": "超高档参考音频已就绪。",
            }
        return {"status": "ready", "ref_path": str(anchor[0]), "message": "超高档参考音频已就绪。"}

    # -----------------------------------------------------------------------
    # Fallback engine (CosyVoice3 if ready, else GPT-SoVITS v2ProPlus if ready)
    # -----------------------------------------------------------------------

    def _get_fallback_engine(self, *, language: str | None = None) -> Any | None:
        target_lang = normalize_tts_language(language or self.language, allow_legacy_jp=True)
        if is_unsupported_jp_language(target_lang):
            return None
        if self._fallback_engine is not None:
            ready_fn = getattr(self._fallback_engine, "is_real_model_ready", None)
            if callable(ready_fn) and not ready_fn():
                with contextlib.suppress(Exception):
                    self._fallback_engine.close()
                self._fallback_engine = None
            else:
                cur_lang = getattr(self._fallback_engine, "language", None)
                if cur_lang != target_lang:
                    if hasattr(self._fallback_engine, "set_language"):
                        self._fallback_engine.set_language(target_lang)
                    else:
                        self._fallback_engine.language = target_lang
                return self._fallback_engine

        if self.runtime_dir is not None and target_lang in ("ZH", "EN"):
            try:
                from openvts_live.storage.cosyvoice3_assets import is_cosyvoice3_ready
                from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine

                if is_cosyvoice3_ready(self.runtime_dir):
                    self._fallback_engine = CosyVoice3TTSEngine(
                        runtime_dir=self.runtime_dir,
                        language=target_lang,
                        device="cpu",
                        fallback_to_cpu=True,
                        postprocess_options=self.postprocess_options,
                        speed_multiplier=self.speed_multiplier,
                        icl_anchor_resolver=self._icl_anchor_resolver,
                    )
                    return self._fallback_engine
            except Exception:
                pass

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
        extra_warnings: Iterable[str] = (),
    ) -> SynthesizedAudio:
        resolved_voice_id = str(getattr(voice_profile, "id", "") or voice_id or "")
        if is_unsupported_jp_language(self.language):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=(text or "").strip(),
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=UNSUPPORTED_JP_TTS_MESSAGE,
                synthesis_mode_detail=UNSUPPORTED_JP_TTS_MESSAGE,
                warnings=tuple(dict.fromkeys([*extra_warnings, UNSUPPORTED_JP_TTS_MESSAGE])),
            )
        fallback_reason = reason or MISSING_INDEXTTS25_MESSAGE
        if reason is None and not self._missing_warned:
            self._missing_warned = True
            logger.warning("%s", fallback_reason)
        if is_gpt_sovits_bridge_dependency_error(fallback_reason):
            bridge_detail = ensure_bridge_dependency_detail(fallback_reason)
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=(text or "").strip(),
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=bridge_detail,
                synthesis_mode_detail=bridge_detail,
                warnings=tuple(dict.fromkeys([*extra_warnings, bridge_detail])),
            )
        fb = self._get_fallback_engine(language=self.language)
        if fb is None:
            effective_reason = (
                f"{fallback_reason}；当前没有已就绪的受支持备用引擎（CosyVoice3 / GPT-SoVITS v2ProPlus），"
                "未能生成任何音频。请先安装对应语音组件。"
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=(text or "").strip(),
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=effective_reason,
                synthesis_mode_detail=effective_reason,
                warnings=tuple(dict.fromkeys([*extra_warnings, effective_reason])),
            )
        res = fb.synthesize(
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=_clamp_pitch_shift(pitch_shift),
            emotion=emotion,
        )
        if res.samples.size > 0:
            prefix = "IndexTTS 2.5 已回退："
            detail = res.synthesis_mode_detail
            if detail and not detail.startswith(prefix):
                detail = f"{prefix}{detail}"
            elif not detail:
                detail = fallback_reason
            effective_reason = fallback_reason
        else:
            effective_reason = (
                f"{fallback_reason}；备用引擎当前也不可用，未能生成任何音频。"
            )
            detail = effective_reason
        warns = tuple(
            dict.fromkeys(
                [*(getattr(res, "warnings", ()) or ()), *extra_warnings, effective_reason]
            )
        )
        return SynthesizedAudio(
            samples=res.samples,
            sample_rate=res.sample_rate,
            duration_sec=res.duration_sec,
            voice_id=res.voice_id,
            text=res.text,
            engine_name=res.engine_name,
            blend_applied=res.blend_applied,
            blend_fallback_reason=res.blend_fallback_reason or effective_reason,
            synthesis_mode_detail=detail,
            backend=getattr(res, "backend", ""),
            device=getattr(res, "device", ""),
            device_name=getattr(res, "device_name", ""),
            warnings=warns,
        )

    # -----------------------------------------------------------------------
    # Request builders & postprocessing
    # -----------------------------------------------------------------------

    def _build_options(
        self,
        *,
        emotion: str | None,
        emotion_intensity: float | None,
        emotion_text: str | None = None,
        use_emotion_text: bool = False,
        duration_scale: float | None = None,
        include_interval_silence: bool = False,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if use_emotion_text and emotion_text and emotion_text.strip():
            options["use_emotion_text"] = True
            options["emotion_text"] = emotion_text.strip()
        else:
            vec_str, alpha = map_live_emotion_to_indextts25(
                emotion, emotion_intensity, warn_unknown=True
            )
            if vec_str is not None:
                options["emotion_vector"] = vec_str
                if alpha is not None:
                    options["emotion_alpha"] = str(alpha)
        if duration_scale is not None and math.isfinite(duration_scale) and duration_scale > 0:
            options["duration_scale"] = str(round(float(duration_scale), 3))
        if include_interval_silence:
            options["interval_silence_ms"] = str(self.interval_silence_ms)
        return options

    def _apply_speed_pitch_and_postprocess(
        self,
        raw_samples: np.ndarray,
        sample_rate: int,
        *,
        speed: float,
        pitch_shift: float,
    ) -> np.ndarray:
        arr = np.asarray(raw_samples, dtype=np.float32)
        if arr.size == 0:
            return arr
        eff_speed = _clamp_speed(float(speed) * self.speed_multiplier)
        clamped_pitch = _clamp_pitch_shift(pitch_shift)
        if abs(eff_speed - 1.0) >= 1e-3 and abs(clamped_pitch) >= 1e-3:
            arr = transform_speed_and_pitch(
                arr, sample_rate, speed=eff_speed, semitones=clamped_pitch
            )
        elif abs(eff_speed - 1.0) >= 1e-3:
            arr = time_stretch_preserving_pitch(arr, sample_rate, speed=eff_speed)
        elif abs(clamped_pitch) >= 1e-3:
            arr = shift_pitch_formant_preserving(arr, sample_rate, semitones=clamped_pitch)
        arr, _postprocess_stats = postprocess_audio(
            arr, sample_rate, options=self.postprocess_options, collect_stats=False
        )
        return _apply_peak_guard(arr)

    # -----------------------------------------------------------------------
    # Native synthesis over anonymous binary pipes
    # -----------------------------------------------------------------------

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
        reference_wav: Path | str | None = None,
        prompt_text: str | None = None,
        emotion_text: str | None = None,
        use_emotion_text: bool = False,
        seed: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> SynthesizedAudio:
        """Synthesize mono float32 audio via native ``audiocpp.dll`` anonymous-pipe worker."""
        # Verified against audiocpp.dll (v0.9.10-preview, ABI 0x800, family index_tts2):
        # all 23 request options omit reference_text/ref_text/prompt_text (v2.5 uses CamPPlus
        # speaker audio conditioning only). Never concatenate prompt_text into spoken text.
        _ = (emphasis, speaking_style, instruction, prompt_text)
        cleaned = (text or "").strip()
        resolved_voice_id = str(getattr(voice_profile, "id", "") or voice_id or "")
        if self._closed or _is_only_punctuation(cleaned):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_INDEXTTS25,
            )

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
                warnings=(UNSUPPORTED_JP_TTS_MESSAGE,),
            )

        if not self.is_real_model_ready(voice_profile=voice_profile):
            return self._fallback_synthesize(
                cleaned,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=pitch_shift,
                emotion=emotion,
            )

        self._cancel_event.clear()
        warnings: list[str] = []
        with self._lock:
            try:
                ref_wav, ref_kind, used_bridge, ref_warnings = self._prepare_reference_wav(
                    voice_profile=voice_profile,
                    voice_id=voice_id,
                    reference_wav=reference_wav,
                    language=self.language,
                )
                warnings.extend(ref_warnings)
                if self._cancel_event.is_set() or (callable(cancel_check) and cancel_check()):
                    return SynthesizedAudio(
                        samples=np.zeros(0, dtype=np.float32),
                        sample_rate=self._sample_rate,
                        duration_sec=0.0,
                        voice_id=resolved_voice_id,
                        text=cleaned,
                        engine_name=ENGINE_NAME_INDEXTTS25,
                        warnings=tuple(dict.fromkeys(warnings)),
                    )

                options = self._build_options(
                    emotion=emotion,
                    emotion_intensity=emotion_intensity,
                    emotion_text=emotion_text,
                    use_emotion_text=use_emotion_text,
                )
                lang_code = _LANG_TO_AUDIOCPP.get(self.language.upper(), "zh")

                raw_samples: np.ndarray | None = None
                sr = INDEXTTS25_EXPECTED_SAMPLE_RATE
                last_exc: Exception | None = None
                for attempt in range(2):
                    if self._cancel_event.is_set() or (callable(cancel_check) and cancel_check()):
                        return SynthesizedAudio(
                            samples=np.zeros(0, dtype=np.float32),
                            sample_rate=self._sample_rate,
                            duration_sec=0.0,
                            voice_id=resolved_voice_id,
                            text=cleaned,
                            engine_name=ENGINE_NAME_INDEXTTS25,
                            warnings=tuple(dict.fromkeys(warnings)),
                        )
                    try:
                        worker = self._ensure_native_worker()
                        if self._vulkan_fallback_warning:
                            warnings.append(self._vulkan_fallback_warning)
                        attempt_seed = (
                            (seed + attempt)
                            if seed is not None
                            else ((self.seed + attempt) if self.seed is not None else None)
                        )
                        req_id = self._next_req_id()
                        self._active_req_id = req_id
                        t_req_start = time.monotonic()
                        worker.send(
                            {
                                "cmd": "synth",
                                "req_id": req_id,
                                "segments": [cleaned],
                                "voice_ref": str(ref_wav.resolve()),
                                "language": lang_code,
                                "seed": attempt_seed,
                                "use_emotion_text": bool(use_emotion_text and emotion_text),
                                "emotion_text": (emotion_text or "").strip(),
                                "options": options,
                            }
                        )
                        chunks_acc: list[np.ndarray] = []
                        cand_sr = INDEXTTS25_EXPECTED_SAMPLE_RATE
                        while True:
                            rem = self.request_timeout_sec - (time.monotonic() - t_req_start)
                            if rem <= 0:
                                raise TimeoutError(
                                    f"IndexTTS 2.5 原生合成超时（{self.request_timeout_sec:g}s）"
                                )
                            frame = _read_worker_frame_bounded(worker, rem)
                            if frame is None:
                                raise EOFError(
                                    f"IndexTTS 2.5 原生 DLL Worker 意外断开；stderr={worker.stderr_tail()}"
                                )
                            hdr, payload = frame
                            ftype = hdr.get("type")
                            if ftype == "cancel_ack":
                                continue
                            if ftype == "chunk":
                                if hdr.get("req_id") != req_id:
                                    continue
                                arr = float32_pcm_from_bytes(payload)
                                if arr.size > 0:
                                    cand_sr = int(hdr.get("sample_rate") or cand_sr)
                                    chunks_acc.append(arr)
                            elif ftype == "done":
                                if hdr.get("req_id") != req_id:
                                    continue
                                self._active_req_id = ""
                                if hdr.get("cancelled") or self._cancel_event.is_set() or (
                                    callable(cancel_check) and cancel_check()
                                ):
                                    return SynthesizedAudio(
                                        samples=np.zeros(0, dtype=np.float32),
                                        sample_rate=self._sample_rate,
                                        duration_sec=0.0,
                                        voice_id=resolved_voice_id,
                                        text=cleaned,
                                        engine_name=ENGINE_NAME_INDEXTTS25,
                                        warnings=tuple(dict.fromkeys(warnings)),
                                    )
                                if not hdr.get("ok"):
                                    raise RuntimeError(
                                        f"IndexTTS 2.5 原生合成失败：{hdr.get('error') or 'unknown'}"
                                    )
                                break
                        cand = (
                            np.concatenate(chunks_acc).astype(np.float32, copy=False)
                            if chunks_acc
                            else np.zeros(0, dtype=np.float32)
                        )
                        if is_near_silence_audio(cand, cand_sr):
                            raise RuntimeError(
                                "IndexTTS 2.5 输出近静音坏例（10ms 帧 RMS 低于 -55 dBFS）"
                            )
                        raw_samples = cand
                        sr = cand_sr
                        break
                    except Exception as exc:
                        self._active_req_id = ""
                        last_exc = exc
                        if isinstance(exc, (BrokenPipeError, EOFError, TimeoutError, OSError)):
                            with self._server_lock:
                                self._stop_server_locked()
                        if attempt == 0:
                            logger.warning(
                                "IndexTTS 2.5 synthesis attempt 1 failed (%s); retrying once.",
                                describe_exception(exc),
                            )

                if raw_samples is None:
                    raise RuntimeError(
                        f"IndexTTS 2.5 合成失败（已重试 1 次）：{describe_exception(last_exc or RuntimeError('unknown'))}"
                    )

                self._sample_rate = sr
                processed = self._apply_speed_pitch_and_postprocess(
                    raw_samples, sr, speed=speed, pitch_shift=pitch_shift
                )
                dur = float(processed.size) / float(sr) if sr > 0 else 0.0
                backend_used = self._active_backend or self._backend_preference
                return SynthesizedAudio(
                    samples=processed,
                    sample_rate=sr,
                    duration_sec=round(dur, 4),
                    voice_id=resolved_voice_id,
                    text=cleaned,
                    engine_name=ENGINE_NAME_INDEXTTS25,
                    blend_applied=used_bridge,
                    synthesis_mode_detail=(
                        f"IndexTTS 2.5 Q8_0（audio.cpp · {backend_used.upper()} · {ref_kind}）"
                    ),
                    backend=backend_used,
                    device=backend_used,
                    device_name=f"audio.cpp ({backend_used.upper()})",
                    warnings=tuple(dict.fromkeys(warnings)),
                    raw_samples=raw_samples,
                    raw_sample_rate=sr,
                )
            except Exception as exc:
                detail = describe_exception(exc)
                if is_gpt_sovits_bridge_dependency_error(detail):
                    bridge_detail = ensure_bridge_dependency_detail(detail)
                    logger.warning("IndexTTS 2.5 bridge dependency missing: %s", bridge_detail)
                    return SynthesizedAudio(
                        samples=np.zeros(0, dtype=np.float32),
                        sample_rate=self._sample_rate,
                        duration_sec=0.0,
                        voice_id=resolved_voice_id,
                        text=cleaned,
                        engine_name=ENGINE_NAME_FALLBACK,
                        blend_applied=False,
                        blend_fallback_reason=bridge_detail,
                        synthesis_mode_detail=f"IndexTTS 2.5 合成失败：{bridge_detail}",
                        warnings=tuple(dict.fromkeys([*warnings, bridge_detail])),
                    )
                reason = f"IndexTTS 2.5 合成失败，已回退：{detail}"
                logger.warning("%s", reason)
                return self._fallback_synthesize(
                    cleaned,
                    voice_profile=voice_profile,
                    voice_id=voice_id,
                    speed=speed,
                    pitch_shift=pitch_shift,
                    emotion=emotion,
                    reason=reason,
                    extra_warnings=warnings,
                )

    # -----------------------------------------------------------------------
    # Segment-level SSE streaming: POST /v1/tasks/stream
    # -----------------------------------------------------------------------

    def synthesize_stream(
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
        reference_wav: Path | str | None = None,
        prompt_text: str | None = None,
        emotion_text: str | None = None,
        use_emotion_text: bool = False,
        seed: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[Indextts25StreamChunk]:
        """Yield segment-level PCM chunks via ``POST /v1/tasks/stream`` (SSE).

        Audio is produced per text segment (NOT token-level waveform increments).
        Closing the SSE stream stops server generation around the next event while
        keeping the daemon alive.
        """
        # Verified against audiocpp.dll (v0.9.10-preview, ABI 0x800, family index_tts2):
        # all 23 request options omit reference_text/ref_text/prompt_text (v2.5 uses CamPPlus
        # speaker audio conditioning only). Never concatenate prompt_text into spoken text.
        _ = (emphasis, speaking_style, instruction, prompt_text)
        cleaned = (text or "").strip()
        if self._closed or _is_only_punctuation(cleaned):
            return

        def _cancelled() -> bool:
            if self._cancel_event.is_set() or self._closed:
                return True
            if cancel_check is None:
                return False
            with contextlib.suppress(Exception):
                return bool(cancel_check())
            return False

        self._cancel_event.clear()
        if is_unsupported_jp_language(self.language):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)
        if not self.is_real_model_ready(voice_profile=voice_profile):
            fb = self._fallback_synthesize(
                cleaned,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=pitch_shift,
                emotion=emotion,
            )
            if fb.samples.size > 0:
                yield Indextts25StreamChunk(
                    samples=fb.samples,
                    sample_rate=fb.sample_rate,
                    chunk_index=0,
                    elapsed_sec=0.0,
                    is_final=True,
                    engine_name=fb.engine_name,
                    warnings=fb.warnings,
                    streaming_granularity="segment",
                )
                return
            raise RuntimeError(
                fb.synthesis_mode_detail
                or f"{MISSING_INDEXTTS25_MESSAGE}；当前没有已就绪的受支持备用引擎，未能生成任何音频。"
            )

        warnings: list[str] = []
        t_start = time.monotonic()
        emitted_any = False
        chunk_idx = 0

        with self._lock:
            try:
                ref_wav, _ref_kind, _used_bridge, ref_warnings = self._prepare_reference_wav(
                    voice_profile=voice_profile,
                    voice_id=voice_id,
                    reference_wav=reference_wav,
                    language=self.language,
                )
                warnings.extend(ref_warnings)
                worker = self._ensure_native_worker()
                if self._vulkan_fallback_warning:
                    warnings.append(self._vulkan_fallback_warning)
                if _cancelled():
                    return

                options = self._build_options(
                    emotion=emotion,
                    emotion_intensity=emotion_intensity,
                    emotion_text=emotion_text,
                    use_emotion_text=use_emotion_text,
                    include_interval_silence=True,
                )
                lang_code = _LANG_TO_AUDIOCPP.get(self.language.upper(), "zh")
                effective_seed = self.seed if seed is None else int(seed)
                host_segments = self._split_host_segments(cleaned)
                req_id = self._next_req_id()
                self._active_req_id = req_id

                worker.send(
                    {
                        "cmd": "synth",
                        "req_id": req_id,
                        "segments": host_segments,
                        "voice_ref": str(ref_wav.resolve()),
                        "language": lang_code,
                        "seed": effective_seed,
                        "use_emotion_text": bool(use_emotion_text and emotion_text),
                        "emotion_text": (emotion_text or "").strip(),
                        "options": options,
                    }
                )
                while True:
                    rem = self.request_timeout_sec - (time.monotonic() - t_start)
                    if rem <= 0:
                        with self._server_lock:
                            self._stop_server_locked()
                        raise TimeoutError(
                            f"IndexTTS 2.5 流式合成超时（{self.request_timeout_sec:g}s）"
                        )
                    try:
                        frame = _read_worker_frame_bounded(worker, rem)
                    except TimeoutError:
                        with self._server_lock:
                            self._stop_server_locked()
                        raise
                    if frame is None:
                        with self._server_lock:
                            self._stop_server_locked()
                        raise RuntimeError(
                            f"IndexTTS 2.5 原生 DLL Worker 意外断开；stderr={worker.stderr_tail()}"
                        )
                    hdr, payload = frame
                    ftype = hdr.get("type")
                    if ftype == "cancel_ack":
                        continue
                    if ftype == "chunk":
                        if hdr.get("req_id") != req_id:
                            continue
                        if _cancelled():
                            worker.send_cancel(req_id)
                            continue
                        seg_samples = float32_pcm_from_bytes(payload)
                        seg_sr = int(hdr.get("sample_rate") or INDEXTTS25_EXPECTED_SAMPLE_RATE)
                        if seg_samples.size == 0 or is_near_silence_audio(seg_samples, seg_sr):
                            continue
                        processed = self._apply_speed_pitch_and_postprocess(
                            seg_samples,
                            seg_sr,
                            speed=speed,
                            pitch_shift=pitch_shift,
                        )
                        self._sample_rate = seg_sr
                        seg_idx = int(hdr.get("seg_idx", chunk_idx))
                        seg_count = int(hdr.get("seg_count", len(host_segments)))
                        is_final = (seg_idx + 1) >= seg_count
                        emitted_any = True
                        yield Indextts25StreamChunk(
                            samples=processed,
                            sample_rate=seg_sr,
                            chunk_index=chunk_idx,
                            elapsed_sec=round(time.monotonic() - t_start, 3),
                            is_final=is_final,
                            engine_name=ENGINE_NAME_INDEXTTS25,
                            warnings=tuple(dict.fromkeys(warnings)),
                            streaming_granularity="segment",
                        )
                        chunk_idx += 1
                    elif ftype == "done":
                        if hdr.get("req_id") != req_id:
                            continue
                        self._active_req_id = ""
                        if hdr.get("cancelled") or _cancelled():
                            return
                        if not hdr.get("ok"):
                            raise RuntimeError(
                                f"IndexTTS 2.5 原生流式失败：{hdr.get('error') or 'unknown'}"
                            )
                        break
            except Exception as exc:
                if _cancelled():
                    return
                detail = describe_exception(exc)
                if is_gpt_sovits_bridge_dependency_error(detail):
                    raise RuntimeError(ensure_bridge_dependency_detail(detail)) from exc
                if not emitted_any:
                    stream_warn = (
                        f"IndexTTS 2.5 分段流式不可用（{detail}），"
                        "已安全回退为离线整段合成。"
                    )
                    logger.warning("%s", stream_warn)
                    offline_res = self.synthesize(
                        cleaned,
                        voice_profile=voice_profile,
                        voice_id=voice_id,
                        speed=speed,
                        pitch_shift=pitch_shift,
                        emotion=emotion,
                        emotion_intensity=emotion_intensity,
                        reference_wav=reference_wav,
                        emotion_text=emotion_text,
                        use_emotion_text=use_emotion_text,
                        seed=seed,
                        cancel_check=cancel_check,
                    )
                    if offline_res.samples.size > 0:
                        merged_warns = tuple(
                            dict.fromkeys([*warnings, stream_warn, *offline_res.warnings])
                        )
                        yield Indextts25StreamChunk(
                            samples=offline_res.samples,
                            sample_rate=offline_res.sample_rate,
                            chunk_index=0,
                            elapsed_sec=round(time.monotonic() - t_start, 3),
                            is_final=True,
                            engine_name=offline_res.engine_name,
                            warnings=merged_warns,
                            streaming_granularity="segment",
                        )
                    return
                logger.warning(
                    "IndexTTS 2.5 native stream interrupted after %d chunk(s): %s",
                    chunk_idx,
                    describe_exception(exc),
                )

    async def synthesize_async(
        self,
        text: str,
        **kwargs: Any,
    ) -> SynthesizedAudio:
        """Async wrapper around ``synthesize`` running on a worker thread."""
        return await asyncio.to_thread(self.synthesize, text, **kwargs)


__all__ = [
    "ENGINE_NAME_INDEXTTS25",
    "INDEXTTS25_EMOTION_DIMENSIONS",
    "Indextts25StreamChunk",
    "Indextts25TTSEngine",
    "MISSING_INDEXTTS25_MESSAGE",
    "is_near_silence_audio",
    "map_live_emotion_to_indextts25",
]


