"""Isolated Fun-CosyVoice3-0.5B-2512 GGUF native C API TTS engine (`high` tier).

Manages a resident headless ``cosyvoice.dll`` (``Lourdle/cosyvoice.cpp v0.2.1`` +
GGML 1.x) worker subprocess communicating strictly over length-prefixed binary
anonymous stdin/stdout pipes (ZERO HTTP, ZERO SSE, ZERO sockets, ZERO listening
ports, ZERO ``cosyvoice-server.exe``):

- Upstream prompt contracts verified from ``Lourdle/cosyvoice.cpp @ v0.2.1``:
  - ``cosyvoice.instruction_prefix`` (``"You are a helpful assistant."``) is prepended
    automatically, and ``<|endofprompt|>`` is appended automatically. Therefore
    ``format_cosyvoice3_instruction()`` strips any duplicate prefix/marker.
- Cooperative in-flight cancellation via ``cosyvoice_request_stop()`` + callback
  return ``false`` over the anonymous pipe.
- Streaming loudness alignment uses a causal active-speech RMS aligner targeting
  ``-20.0 dBFS`` (matching offline ``postprocess_audio`` without per-chunk pumping,
  clipping, or whole-sentence blocking).

OpenVoice V2 + MeloTTS is retained strictly for:
1. Generating a neutral ``speed=1.0`` reference WAV for multi-track blends or built-in
   voices when no finalized portable WAV anchor is present (zero extra recording).
2. Delegating ``JP`` requests safely (CosyVoice3 requires external katakana G2P).
3. Explicit fallback with warnings when CosyVoice3 assets are missing or fail.
Normal CosyVoice3 output is NEVER re-converted through OpenVoice V2 ``ToneColorConverter``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from openvts_live.storage.cosyvoice3_assets import (
    COSYVOICE3_CPP_TAG,
    COSYVOICE3_ENGINE_FAMILY,
    COSYVOICE3_EXPECTED_ARCH,
    COSYVOICE3_EXPECTED_SAMPLE_RATE,
    cosyvoice3_refs_dir,
    cosyvoice3_runtime_status,
    resolve_cosyvoice3_asset_paths,
    select_discrete_backend_from_list,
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
from openvts_live.tts.cosyvoice_prosody import (
    DEFAULT_EMOTION_INTENSITY,
    PROMPT_END_MARKER,
    build_cosyvoice_instruction,
    clamp_cosyvoice_speed,
    clamp_emotion_intensity,
    normalize_cosyvoice_emotion,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    UNSUPPORTED_JP_TTS_MESSAGE,
    SynthesizedAudio,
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
from openvts_live.tts.pitch import shift_pitch_formant_preserving
from openvts_live.tts.postprocess import (
    normalize_postprocess_options,
    postprocess_audio,
)
from openvts_live.tts.progress import TTSProgressEvent, coerce_progress_event

logger = logging.getLogger(__name__)

ENGINE_NAME_COSYVOICE3 = "cosyvoice3-0.5b-2512-gguf"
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
MISSING_COSYVOICE3_MESSAGE = (
    "高档语音引擎（Fun-CosyVoice3-0.5B-2512 量化版）尚未安装或运行组件不完整"
)
UNVERIFIED_RUNTIME_ITEMS: tuple[str, ...] = (
    "cuda_nvidia_real_gpu",
    "human_listening_emotion_intensity_and_laughter_breath",
    "q8_0_vs_q4_k_m_muffled_blind_test",
)
DEFAULT_COSYVOICE3_CHUNK_TOKENS = 20

_PROBE_CACHE_LOCK = threading.Lock()
_CLI_BACKENDS_CACHE: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
_VULKAN_GPU_CACHE: dict[str, tuple[str, str]] = {}


def clear_cosyvoice3_probe_caches() -> None:
    """Clear process-level CosyVoice3 CLI backend and vulkaninfo probe caches."""
    with _PROBE_CACHE_LOCK:
        _CLI_BACKENDS_CACHE.clear()
        _VULKAN_GPU_CACHE.clear()


def _read_worker_frame_bounded(
    worker: Any, timeout: float | None
) -> tuple[dict[str, Any], bytes] | None:
    if timeout is None:
        return worker.read_frame()
    try:
        return worker.read_frame(timeout=max(0.05, float(timeout)))
    except TypeError:
        return worker.read_frame()

_COSYVOICE3_NATIVE_PARALINGUISTIC_TOKENS: dict[str, str] = {
    "laugh": "[laughter]",
    "chuckle": "[laughter]",
    "inhale": "[breath]",
}
_COSYVOICE_SPECIAL_TOKEN_RE = re.compile(
    r"\[(?:laughter|breath|quick_breath|sigh|cough|noise|clucking|accent|hissing|"
    r"vocalized-noise|lipsmack|mn)\]|</?(?:laughter|strong)>",
    re.IGNORECASE,
)
_INSTRUCTION_PREFIX_RE = re.compile(
    r"^\s*You\s+are\s+a\s+helpful\s+assistant\.?\s*", re.IGNORECASE
)
_DEFAULT_MAX_REF_SEC = 28.0
_MIN_PITCH_SHIFT = -6.0
_MAX_PITCH_SHIFT = 6.0
_PEAK_CEILING = 0.98
_MAX_SERVER_SPEAKERS = 8
_SERVER_LOG_TAIL_BYTES = 2000
_MAX_INIT_RETRIES = 2
_INIT_RETRY_COOLDOWN_SEC = 3.0


def strip_cosyvoice3_special_tokens(text: str) -> str:
    """Strip CosyVoice-only bracket tokens before forwarding text to fallback engines."""
    if not text or ("[" not in text and "<" not in text):
        return text
    return _COSYVOICE_SPECIAL_TOKEN_RE.sub("", text).strip()


def format_cosyvoice3_instruction(instruction: str | None) -> str | None:
    """Strip duplicate ``instruction_prefix`` and ``<|endofprompt|>`` marker.

    ``Lourdle/cosyvoice.cpp`` injects both automatically in ``cosyvoice-tts.cpp`` and
    ``cosyvoice-prompt.cpp``; sending duplicates would corrupt prompt tokenization.
    """
    raw = str(instruction or "").strip()
    if not raw:
        return None
    raw = _INSTRUCTION_PREFIX_RE.sub("", raw).strip()
    while raw.endswith(PROMPT_END_MARKER):
        raw = raw[: -len(PROMPT_END_MARKER)].strip()
    raw = raw.replace(PROMPT_END_MARKER, "").strip()
    return raw or None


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


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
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


def _trim_wav_if_too_long(
    src: Path, refs_dir: Path | None, max_sec: float = _DEFAULT_MAX_REF_SEC
) -> Path:
    if refs_dir is None or not src.is_file():
        return src
    try:
        with wave.open(str(src), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            dur = float(n_frames) / float(sr) if sr > 0 else 0.0
            if dur <= max_sec or sw != 2:
                return src
            keep_frames = int(max_sec * sr)
            raw = wf.readframes(keep_frames)
        sha = file_sha256(src)[:16]
        out = refs_dir / f"trim_{sha}_{int(max_sec)}s.wav"
        if out.is_file() and out.stat().st_size > 44:
            return out
        refs_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        with wave.open(str(tmp), "wb") as wf_out:
            wf_out.setnchannels(ch)
            wf_out.setsampwidth(sw)
            wf_out.setframerate(sr)
            wf_out.writeframes(raw)
        os.replace(tmp, out)
        return out
    except Exception:
        return src


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _validate_cached_ref(wav_path: Path, meta_path: Path, expected_fp: str) -> bool:
    if not (wav_path.is_file() and wav_path.stat().st_size > 44 and meta_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return isinstance(meta, dict) and meta.get("fingerprint") == expected_fp
    except (OSError, json.JSONDecodeError):
        return False


def _estimate_max_duration_sec(text: str, speed: float) -> float:
    """Client-side runaway guard independent of server ``max_token_text_ratio``."""
    clean_len = max(1, len((text or "").strip()))
    sp = max(0.5, float(speed or 1.0))
    # Allow generous ~0.55s per char + 8s headroom, capped at 120s.
    return min(120.0, max(12.0, (clean_len * 0.55 + 8.0) / sp))


def _build_isolated_subprocess_env(bin_dir: Path, *, backend_name: str) -> dict[str, str]:
    """Ensure child process loads GGML DLLs strictly from ``bin_dir``, never stale PATH."""
    env = dict(os.environ)
    resolved_bin = str(bin_dir.resolve())
    old_path = env.get("PATH", "")
    # Place isolated runtime bin dir first so Windows DLL loader resolves it ahead of PATH.
    filtered = [
        p
        for p in old_path.split(os.pathsep)
        if p and "llama" not in p.lower() and "ggml" not in p.lower()
    ]
    env["PATH"] = os.pathsep.join([resolved_bin, *filtered])
    env["GGML_BACKEND_PATH"] = resolved_bin
    if backend_name.lower() == "cpu":
        env["GGML_VK_VISIBLE_DEVICES"] = ""
    return env


def _is_non_speakable_input(text: str) -> bool:
    """Pre-intercept empty or tag-only strings to prevent native GGML_ASSERT abort."""
    stripped = strip_cosyvoice3_special_tokens(text or "")
    stripped = stripped.replace(PROMPT_END_MARKER, "").strip()
    return _is_only_punctuation(stripped)


def _decode_audio_response_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode raw HTTP body handling PCM16, PCM16 streaming WAV, or IEEE FLOAT WAV."""
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        import struct

        fmt_tag = 1
        sr = COSYVOICE3_EXPECTED_SAMPLE_RATE
        bits = 16
        pos = 12
        while pos + 8 <= len(raw):
            chunk_id = raw[pos : pos + 4]
            chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
            data_start = pos + 8
            if chunk_id == b"fmt " and chunk_size >= 16 and data_start + 16 <= len(raw):
                fmt_tag, _ch, sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", raw, data_start)
            elif chunk_id == b"data":
                payload = raw[data_start:] if chunk_size in (0, 0x7FFFFFFF) else raw[
                    data_start : data_start + chunk_size
                ]
                if fmt_tag == 3 and bits == 32:
                    usable = (len(payload) // 4) * 4
                    return np.frombuffer(payload[:usable], dtype="<f4").astype(np.float32), int(sr)
                usable = (len(payload) // 2) * 2
                return (
                    np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32) / 32768.0,
                    int(sr),
                )
            pos = data_start + chunk_size + (chunk_size & 1)
    pcm, _ = _decode_pcm16_stream_chunk(raw, b"")
    return pcm, COSYVOICE3_EXPECTED_SAMPLE_RATE


def _decode_pcm16_stream_chunk(raw_bytes: bytes, leftover: bytes) -> tuple[np.ndarray, bytes]:
    buf = leftover + raw_bytes if leftover else raw_bytes
    usable = (len(buf) // 2) * 2
    if usable <= 0:
        return np.zeros(0, dtype=np.float32), buf
    pcm = np.frombuffer(buf[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return pcm, buf[usable:]


def _apply_peak_guard(samples: np.ndarray, ceiling: float = _PEAK_CEILING) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if not math.isfinite(peak) or peak <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    if peak > ceiling:
        arr = arr * (ceiling / peak)
    return arr.astype(np.float32, copy=False)


def _parse_list_backends_output(text: str) -> list[dict[str, str]]:
    """Parse ``cosyvoice-cli --list-backends`` stdout lines into ``[{name, description}]``."""
    entries: list[dict[str, str]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("available", "backends", "name")):
            continue
        if ":" in s:
            name, desc = s.split(":", 1)
            entries.append({"name": name.strip(), "description": desc.strip()})
        elif " - " in s:
            name, desc = s.split(" - ", 1)
            entries.append({"name": name.strip(), "description": desc.strip()})
        else:
            parts = s.split(None, 1)
            entries.append({"name": parts[0], "description": parts[1] if len(parts) > 1 else ""})
    return entries


@dataclass(frozen=True, slots=True)
class CosyVoice3StreamChunk:
    """One incremental audio chunk yielded by ``synthesize_stream``."""

    samples: np.ndarray
    sample_rate: int
    chunk_index: int
    elapsed_sec: float
    is_final: bool = False
    truncated: bool = False
    engine_name: str = ENGINE_NAME_COSYVOICE3
    warnings: tuple[str, ...] = ()


@runtime_checkable
class NeutralReferenceGenerator(Protocol):
    """Pluggable neutral reference WAV generator for multi-track/built-in voices.

    Keeps ``OpenVoice V2 + MeloTTS`` as the default compatibility bridge while
    allowing alternative reference bridges to plug in without coupling to one engine.
    """

    backend_name: str

    def generate_neutral_reference(
        self,
        text: str,
        *,
        out_wav: Path,
        out_meta: Path,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        fingerprint: str = "",
        language: str = "ZH",
    ) -> Path:
        """Synthesize and atomically persist a neutral reference WAV at ``out_wav``."""
        ...


class OpenVoiceNeutralReferenceGenerator:
    """Default neutral ``speed=1.0`` 24 kHz reference WAV bridge backed by GPT-SoVITS v2ProPlus."""

    backend_name = "gpt-sovits-v2proplus"

    def __init__(
        self,
        runtime_dir: Path | None,
        *,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._runtime_dir = runtime_dir
        self._engine_factory = engine_factory

    def generate_neutral_reference(
        self,
        text: str,
        *,
        out_wav: Path,
        out_meta: Path,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        fingerprint: str = "",
        language: str = "ZH",
    ) -> Path:
        if is_unsupported_jp_language(language):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)
        bridge: Any | None = None
        bridge_lang = normalize_tts_language(language, allow_legacy_jp=False)
        effective_voice_id = voice_id or (
            DEFAULT_PRESET_BY_LANG.get(bridge_lang, DEFAULT_VOICEMIXER_PRESET_ID)
            if voice_profile is None
            else None
        )
        try:
            if self._engine_factory is not None:
                bridge = self._engine_factory()
                audio = bridge.synthesize(
                    text,
                    voice_profile=voice_profile,
                    voice_id=effective_voice_id,
                    speed=1.0,
                )
                samples = np.asarray(
                    getattr(audio, "samples", np.zeros(0, dtype=np.float32)),
                    dtype=np.float32,
                )
                sr = int(getattr(audio, "sample_rate", 24000) or 24000)
                eng_name = str(getattr(audio, "engine_name", "") or "")
                if samples.size == 0 or eng_name == ENGINE_NAME_FALLBACK:
                    detail = str(getattr(audio, "synthesis_mode_detail", "") or "参考音桥接引擎不可用")
                    if is_gpt_sovits_bridge_dependency_error(detail):
                        raise RuntimeError(ensure_bridge_dependency_detail(detail))
                    raise RuntimeError(f"无法生成高档参考音色音频：{detail}")
            else:
                from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

                bridge = GptSovitsV2ProPlusEngine(
                    runtime_dir=self._runtime_dir or Path("./data/tts_runtime"),
                    tier="low",
                    language=bridge_lang,
                    device="cpu",
                    fallback_to_cpu=True,
                )
                if not bridge.is_real_model_ready():
                    st = bridge.runtime_status(verify_sha256=False)
                    raise RuntimeError(
                        "高档声线未定稿参考音且 GPT-SoVITS v2ProPlus 尚未就绪，"
                        f"请先安装标准档 GPT-SoVITS v2ProPlus：{st['reason_zh']}"
                    )
                try:
                    samples, sr, _wav_bytes, _meta = bridge.synthesize_neutral_anchor(
                        text, voice_profile=voice_profile
                    )
                except Exception as exc:
                    detail = str(exc).strip() or type(exc).__name__
                    if (
                        isinstance(exc, (ModuleNotFoundError, ImportError))
                        or "no module named" in detail.lower()
                        or "gpt-sovits-low 首帧异常" in detail.lower()
                        or is_gpt_sovits_bridge_dependency_error(detail)
                    ):
                        raise RuntimeError(ensure_bridge_dependency_detail(detail)) from exc
                    raise
                eng_name = bridge.engine_name

            _write_wav_pcm16(out_wav, samples, sr)
            meta = {
                "fingerprint": fingerprint,
                "language": bridge_lang,
                "prompt_text": text,
                "sample_rate": sr,
                "duration_sec": round(float(samples.size) / float(sr), 3),
                "voice_id": str(
                    getattr(voice_profile, "id", "")
                    or effective_voice_id
                    or DEFAULT_VOICEMIXER_PRESET_ID
                ),
                "source_engine": eng_name,
                "bridge_backend": self.backend_name,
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


def _apply_stream_clip_guard(samples: np.ndarray, ceiling: float = _PEAK_CEILING) -> np.ndarray:
    """Continuous ceiling clamp for streaming chunks (avoids per-chunk gain jumps/clicks)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=ceiling, neginf=-ceiling)
    return np.clip(arr, -ceiling, ceiling).astype(np.float32, copy=False)


class _CausalStreamLoudnessAligner:
    """Causal active-speech RMS aligner matching offline ``-20 dBFS`` without pumping.

    Raw CosyVoice3 native float32 output averages ~-32 dBFS, ~12 dB quieter than
    offline ``postprocess_audio`` normalization. Tracking active speech RMS with
    an asymmetric EMA, linear per-sample ramp, deep-silence gate, and soft ceiling
    keeps streaming loudness aligned immediately without whole-sentence buffering.
    """

    def __init__(
        self,
        *,
        target_rms_dbfs: float = -20.0,
        initial_gain: float = 3.2,
        min_gain: float = 0.5,
        max_gain: float = 6.0,
        active_threshold_dbfs: float = -48.0,
        silence_threshold_dbfs: float = -54.0,
        peak_ceiling: float = _PEAK_CEILING,
    ) -> None:
        self.target_rms = 10.0 ** (target_rms_dbfs / 20.0)
        self.gain = float(initial_gain)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.active_threshold_dbfs = float(active_threshold_dbfs)
        self.silence_threshold_dbfs = float(silence_threshold_dbfs)
        self.peak_ceiling = float(peak_ceiling)
        self._ema_rms: float | None = None
        self._applied_gain: float = float(initial_gain)

    def process(self, mono: np.ndarray) -> np.ndarray:
        arr = np.asarray(mono, dtype=np.float32)
        if arr.size == 0:
            return arr
        arr = np.nan_to_num(arr, nan=0.0, posinf=self.peak_ceiling, neginf=-self.peak_ceiling)
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        db = 20.0 * math.log10(max(rms, 1e-12))
        prev_gain = self._applied_gain
        if db > self.active_threshold_dbfs:
            if self._ema_rms is None:
                self._ema_rms = rms
            else:
                alpha = 0.30 if rms > self._ema_rms else 0.15
                self._ema_rms = (1.0 - alpha) * self._ema_rms + alpha * rms
            desired = self.target_rms / max(self._ema_rms, 1e-5)
            desired = max(self.min_gain, min(self.max_gain, desired))
            self.gain = 0.65 * self.gain + 0.35 * desired
            end_gain = self.gain
        elif db < self.silence_threshold_dbfs:
            end_gain = min(1.0, self.gain)
        else:
            end_gain = self.gain
        ramp = np.linspace(prev_gain, end_gain, num=arr.size, dtype=np.float32)
        scaled = arr * ramp
        peak = float(np.max(np.abs(scaled)))
        if peak > self.peak_ceiling:
            limit_scale = self.peak_ceiling / max(peak, 1e-6)
            scaled = scaled * limit_scale
            # Pull down tracked gain gently so subsequent chunks do not keep hitting ceiling.
            self.gain = max(self.min_gain, self.gain * max(0.85, limit_scale))
            end_gain = max(self.min_gain, end_gain * limit_scale)
        self._applied_gain = end_gain
        return np.clip(scaled, -self.peak_ceiling, self.peak_ceiling).astype(np.float32, copy=False)


class CosyVoice3TTSEngine:
    """Isolated anonymous-pipe ``cosyvoice.dll`` native worker wrapper for ``high`` tier."""

    def __init__(
        self,
        runtime_dir: str | Path | None = None,
        *,
        language: str = "ZH",
        device: str = "gpu",
        fallback_to_cpu: bool = True,
        postprocess_options: Mapping[str, bool] | None = None,
        speed_multiplier: float = 1.0,
        chunk_tokens: int = DEFAULT_COSYVOICE3_CHUNK_TOKENS,
        server_load_timeout_sec: float = 60.0,
        extract_timeout_sec: float = 30.0,
        first_chunk_timeout_sec: float = 30.0,
        chunk_idle_timeout_sec: float = 30.0,
        total_timeout_sec: float = 120.0,
        default_prompt_text: str | None = None,
        reference_synthesizer_factory: Callable[[], Any] | None = None,
        neutral_reference_generator: NeutralReferenceGenerator | None = None,
        icl_anchor_resolver: Callable[[Any], Path | None] | None = None,
        vector_resolver: Callable[[Any, str, str], tuple[Path | None, str]] | None = None,
        vector_saver: Callable[[Any, bytes, str, str, str | None], Any] | None = None,
        anchor_vector_resolver: Callable[[Any, str, str], tuple[Path | None, str]] | None = None,
        anchor_vector_saver: Callable[[Any, bytes, str, str, str | None], Any] | None = None,
        backend_prober: Callable[[Path], list[dict[str, Any]]] | None = None,
        native_worker_factory: Callable[[], Any] | None = None,
    ) -> None:
        # Honor audio_cfg.tts_cosyvoice3_backend when device is generic "gpu"/"auto".
        self.runtime_dir = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
        self.language = normalize_tts_language(language, allow_legacy_jp=True)
        self._device_preference = str(device or "gpu").strip().lower() or "gpu"
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.chunk_tokens = max(0, int(chunk_tokens or 0))
        self.default_sample_rate = COSYVOICE3_EXPECTED_SAMPLE_RATE
        self._sample_rate = COSYVOICE3_EXPECTED_SAMPLE_RATE

        self.server_load_timeout_sec = max(1.0, float(server_load_timeout_sec))
        self.extract_timeout_sec = max(1.0, float(extract_timeout_sec))
        self.first_chunk_timeout_sec = max(1.0, float(first_chunk_timeout_sec))
        self.chunk_idle_timeout_sec = max(1.0, float(chunk_idle_timeout_sec))
        self.total_timeout_sec = max(2.0, float(total_timeout_sec))
        self._explicit_prompt_text = (default_prompt_text or "").strip() or None

        self._reference_synthesizer_factory = reference_synthesizer_factory
        self._neutral_reference_generator: NeutralReferenceGenerator = (
            neutral_reference_generator
            if neutral_reference_generator is not None
            else OpenVoiceNeutralReferenceGenerator(
                self.runtime_dir,
                engine_factory=reference_synthesizer_factory,
            )
        )
        self._icl_anchor_resolver = icl_anchor_resolver
        self._vector_resolver = vector_resolver
        self._vector_saver = vector_saver
        self._anchor_vector_resolver = anchor_vector_resolver
        self._anchor_vector_saver = anchor_vector_saver
        self._vector_cache_hits: int = 0
        self._vector_cache_rebuilds: int = 0
        self._anchor_cache_hits: int = 0
        self._anchor_cache_rebuilds: int = 0
        self._ref_wav_reads: int = 0
        self._ref_wav_hashes: int = 0
        self._frontend_extractions: int = 0
        self._session_anchor_speakers: dict[tuple[str, str, str], str] = {}
        self._prewarm_inflight: set[str] = set()
        self._prewarm_lock = threading.Lock()
        self._last_vector_status: str = ""
        self._last_vector_digest: str = ""
        self._last_vector_path: str = ""
        self._backend_prober = backend_prober
        self._native_worker_factory = native_worker_factory

        self._lock = threading.RLock()
        self._server_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._closed = False

        self._proc: Any | None = None
        self._worker: Any | None = None
        self._worker_req_seq: int = 0
        self._active_req_id: str = ""
        self._stderr_log: Path | None = None
        self._base_url: str | None = None
        self._selected_backend: str = ""
        self._selected_backend_reason: str = ""
        self._model_arch: str = COSYVOICE3_EXPECTED_ARCH
        self._frontend_loaded: bool = False
        self._load_seconds: float = 0.0
        self._init_error: str = ""
        self._init_fail_count: int = 0
        self._init_failed_at: float = 0.0
        self._registered_speakers: OrderedDict[str, str] = OrderedDict()

        self._fallback_engine: Any | None = None
        self._missing_warned = False
        self._jp_fallback_warned = False

    @property
    def refs_dir(self) -> Path | None:
        return cosyvoice3_refs_dir(self.runtime_dir) if self.runtime_dir else None

    @property
    def requested_device(self) -> str:
        return self._device_preference

    @property
    def device(self) -> str:
        if self._selected_backend:
            return self._selected_backend.lower()
        return self._device_preference

    @property
    def gpu_backend(self) -> str:
        name = (self._selected_backend or self._device_preference).lower()
        if name.startswith("vulkan"):
            return "vulkan"
        if name.startswith("cuda"):
            return "cuda"
        if name == "cpu":
            return "cpu"
        return "vulkan" if name in ("gpu", "auto") else name

    @property
    def used_cpu_fallback(self) -> bool:
        return (
            self._device_preference not in ("cpu", "")
            and self._selected_backend.lower() == "cpu"
        )

    def _prompt_text_for_language(self, language: str) -> str:
        if self._explicit_prompt_text:
            return self._explicit_prompt_text
        return DEFAULT_PROMPT_TEXT_EN if language.upper() == "EN" else DEFAULT_PROMPT_TEXT

    def is_real_model_ready(self) -> bool:
        if self._native_worker_factory is not None:
            return True
        if self.runtime_dir is None:
            return False
        if (
            self._init_fail_count >= _MAX_INIT_RETRIES
            and (time.monotonic() - self._init_failed_at) < _INIT_RETRY_COOLDOWN_SEC
        ):
            return False
        return bool(cosyvoice3_runtime_status(self.runtime_dir).get("ready"))

    def is_ready(self) -> bool:
        return self.is_real_model_ready()

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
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
        """Return native CosyVoice3 token (``[laughter]``/``[breath]``) only when active."""
        if not self.supports_native_emotion_for(voice_profile=voice_profile, voice_id=voice_id):
            return None
        return _COSYVOICE3_NATIVE_PARALINGUISTIC_TOKENS.get((cue or "").strip().lower())

    def supports_incremental_streaming(
        self,
        *,
        pitch_shift: float = 0.0,
        speech_style: str = "normal",
    ) -> bool:
        """Return ``True`` only when sub-sentence PCM streaming won't break DSP.

        Formant-preserving pitch shift and full-segment speech styles (``tongue_out`` /
        ``cheek_puff``) require whole-chunk processing to avoid seam clicks, so those
        cases explicitly fall back to buffered chunk synthesis.
        """
        if self._closed or not self.is_real_model_ready() or self.language == "JP":
            return False
        if abs(_clamp_pitch_shift(pitch_shift)) >= 1e-3:
            return False
        return str(speech_style or "normal").strip().lower() == "normal"

    def runtime_status(self) -> dict[str, Any]:
        asset_st = (
            cosyvoice3_runtime_status(self.runtime_dir)
            if self.runtime_dir is not None
            else {"ready": self._native_worker_factory is not None, "missing": []}
        )
        ready = self.is_real_model_ready()
        return {
            "engine": ENGINE_NAME_COSYVOICE3,
            "engine_family": COSYVOICE3_ENGINE_FAMILY,
            "tier": "high",
            "ready": ready,
            "loaded": self._base_url is not None and (
                self._native_worker_factory is not None or self._is_proc_alive()
            ),
            "model_ready": bool(asset_st.get("model_ready", ready)),
            "frontend_ready": bool(asset_st.get("frontend_ready", ready)),
            "runtime_ready": bool(asset_st.get("runtime_ready", ready)),
            "ggml_backend": self._selected_backend or str(asset_st.get("ggml_backend") or ""),
            "backend_reason": self._selected_backend_reason,
            "backend": self.gpu_backend,
            "device": self.device,
            "used_cpu_fallback": self.used_cpu_fallback,
            "sample_rate": int(self._sample_rate),
            "model_arch": self._model_arch,
            "frontend_loaded": self._frontend_loaded,
            "cached_speakers": len(self._registered_speakers),
            "load_seconds": round(self._load_seconds, 3),
            "using_fallback": not ready,
            "using_openvoice_fallback": False,
            "openvoice_watermark_enabled": False,
            "neutral_reference_backend": getattr(
                self._neutral_reference_generator, "backend_name", "custom"
            ),
            "init_error": self._init_error,
            "missing": list(asset_st.get("missing") or ()),
            "vector_cache_hits": self._vector_cache_hits,
            "vector_cache_rebuilds": self._vector_cache_rebuilds,
            "anchor_cache_hits": self._anchor_cache_hits,
            "anchor_cache_rebuilds": self._anchor_cache_rebuilds,
            "ref_wav_reads": self._ref_wav_reads,
            "ref_wav_hashes": self._ref_wav_hashes,
            "frontend_extractions": self._frontend_extractions,
            "last_vector_status": self._last_vector_status,
            "last_vector_digest": self._last_vector_digest,
            "last_vector_path": self._last_vector_path,
            "unverified_runtime_items": list(UNVERIFIED_RUNTIME_ITEMS),
        }

    def get_status(self) -> dict[str, Any]:
        return self.runtime_status()

    def set_language(self, language: str) -> None:
        self.language = normalize_tts_language(language, allow_legacy_jp=True)

    def _is_proc_alive(self) -> bool:
        if self._worker is not None:
            return self._worker.is_alive()
        proc = self._proc
        if proc is None:
            return False
        poll = getattr(proc, "poll", None)
        return poll() is None if callable(poll) else True

    def _next_req_id(self) -> str:
        self._worker_req_seq += 1
        return f"cv3-{os.getpid()}-{self._worker_req_seq}"

    def _select_vulkan_gpu_index(self) -> tuple[str, str]:
        """Dynamically select discrete Vulkan GPU index (skipping Intel iGPU when dGPU exists)."""
        with _PROBE_CACHE_LOCK:
            cached = _VULKAN_GPU_CACHE.get("default")
        if cached is not None:
            return cached
        result: tuple[str, str] = ("", "")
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
                    result = (str(discrete[0][0]), discrete[0][1])
        except Exception:
            pass
        with _PROBE_CACHE_LOCK:
            _VULKAN_GPU_CACHE["default"] = result
        return result

    def _ensure_native_worker(self) -> Any:
        """Start (or reuse) the isolated zero-port ``cosyvoice.dll`` anonymous-pipe worker."""
        with self._server_lock:
            if self._closed:
                raise RuntimeError("CosyVoice3 语音引擎已关闭")
            if self._worker is not None and self._worker.is_alive():
                return self._worker

            self._stop_server_locked()
            if self._native_worker_factory is not None:
                worker = self._native_worker_factory()
                self._worker = worker
                self._proc = getattr(worker, "proc", None)
                self._base_url = "native://cosyvoice.dll"
                self._selected_backend = "native-mock"
                self._selected_backend_reason = "injected native worker"
                self._init_error = ""
                self._init_fail_count = 0
                return worker
            if self.runtime_dir is None or not cosyvoice3_runtime_status(self.runtime_dir)["ready"]:
                raise FileNotFoundError(MISSING_COSYVOICE3_MESSAGE)

            paths = resolve_cosyvoice3_asset_paths(self.runtime_dir)
            model_path = paths["model_path"]
            tok_path = paths["speech_tokenizer_path"]
            cam_path = paths["campplus_path"]
            bin_dir = paths["bin_dir"]
            assert model_path and tok_path and cam_path and bin_dir

            backend_name, backend_reason = self._resolve_server_backend(bin_dir)
            use_cpu = backend_name.lower() == "cpu"
            child_env = build_no_http_worker_env(
                bin_dir,
                private_tmp_dir=(self.refs_dir / "_tmp") if self.refs_dir else None,
                backend="cpu" if use_cpu else backend_name.lower(),
            )
            if not use_cpu and backend_name.lower().startswith("vulkan"):
                vk_idx, vk_name = self._select_vulkan_gpu_index()
                if vk_idx:
                    child_env["GGML_VK_VISIBLE_DEVICES"] = vk_idx
                    backend_reason = f"{backend_reason} (Vulkan#{vk_idx}: {vk_name})"
                else:
                    m_idx = re.search(r"(\d+)$", backend_name)
                    if m_idx:
                        child_env["GGML_VK_VISIBLE_DEVICES"] = m_idx.group(1)

            cmd = [
                sys.executable,
                "-m",
                "openvts_live.tts.cosyvoice3_native_worker",
                "--dll-dir",
                str(bin_dir.resolve()),
                "--model",
                str(model_path.resolve()),
                "--speech-tokenizer",
                str(tok_path.resolve()),
                "--campplus",
                str(cam_path.resolve()),
                "--cache-dir",
                str(self.refs_dir.resolve()) if self.refs_dir else "",
                "--chunk-tokens",
                str(self.chunk_tokens),
                "--max-speakers",
                str(_MAX_SERVER_SPEAKERS),
            ]
            log_path = (self.refs_dir / "_worker_cv3.log") if self.refs_dir else None
            t0 = time.perf_counter()
            try:
                worker = NativePipeClient(
                    cmd,
                    env=child_env,
                    cwd=bin_dir.resolve(),
                    startup_timeout_sec=self.server_load_timeout_sec,
                    name="cosyvoice3-native-worker",
                    log_path=log_path,
                )
                self._worker = worker
                self._proc = worker.proc
                self._base_url = "native://cosyvoice.dll"
                sr = int(worker.ready.get("sample_rate") or 0)
                if sr > 0:
                    self._sample_rate = sr
                arch = str(worker.ready.get("architecture") or "").strip()
                if arch:
                    self._model_arch = arch
                self._frontend_loaded = True
                self._selected_backend = backend_name
                self._selected_backend_reason = backend_reason
                self._load_seconds = time.perf_counter() - t0
                self._init_error = ""
                self._init_fail_count = 0
                logger.info(
                    "CosyVoice3 native DLL worker ready in %.2fs (pid=%d, backend=%s, %s, NO HTTP/ports)",
                    self._load_seconds,
                    worker.pid,
                    backend_name,
                    backend_reason,
                )
                return worker
            except Exception as exc:
                self._init_error = str(exc)
                self._init_fail_count += 1
                self._init_failed_at = time.monotonic()
                self._stop_server_locked()
                raise RuntimeError(f"启动 CosyVoice3 原生 DLL Worker 失败：{self._init_error}") from exc

    def _probe_backends(self, bin_dir: Path) -> list[dict[str, Any]]:
        if self._backend_prober is not None:
            return list(self._backend_prober(bin_dir))
        cli_exe = bin_dir / "cosyvoice-cli.exe"
        if not cli_exe.is_file():
            return [{"name": "CPU", "description": "CPU fallback"}]
        cache_key: tuple[str, int, int, str] | None = None
        try:
            st = cli_exe.stat()
            cache_key = (
                str(cli_exe.resolve()),
                int(st.st_size),
                int(st.st_mtime_ns),
                self._device_preference,
            )
            with _PROBE_CACHE_LOCK:
                cached = _CLI_BACKENDS_CACHE.get(cache_key)
            if cached is not None:
                return [dict(item) for item in cached]
        except OSError:
            cache_key = None
        try:
            proc = subprocess.run(
                [str(cli_exe), "--backend-path", str(bin_dir.resolve()), "--list-backends"],
                cwd=str(bin_dir),
                env=_build_isolated_subprocess_env(bin_dir, backend_name=self._device_preference),
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            parsed = _parse_list_backends_output(proc.stdout)
            result = parsed or [{"name": "CPU", "description": "CPU fallback"}]
            if cache_key is not None:
                with _PROBE_CACHE_LOCK:
                    _CLI_BACKENDS_CACHE[cache_key] = [dict(item) for item in result]
            return result
        except Exception as exc:
            logger.warning("Failed to enumerate CosyVoice3 backends: %s", exc)
            return [{"name": "CPU", "description": "CPU fallback"}]

    def _resolve_server_backend(self, bin_dir: Path) -> tuple[str, str]:
        pref = self._device_preference
        if pref == "cpu":
            return "cpu", "已显式选择 CPU"
        entries = self._probe_backends(bin_dir)
        backend, reason = select_discrete_backend_from_list(entries, preference=pref)
        if backend.lower() == "cpu" and not self.fallback_to_cpu and pref != "cpu":
            raise RuntimeError(f"未找到可用 GPU 后端（{reason}）")
        return backend, reason

    def _stop_server_locked(self) -> None:
        worker = self._worker
        self._worker = None
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._frontend_loaded = False
        self._registered_speakers.clear()
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.close(graceful_timeout_sec=5.0)
        elif proc is not None:
            with contextlib.suppress(Exception):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                        with contextlib.suppress(Exception):
                            proc.wait(timeout=2.0)
        if self._stderr_log is not None:
            with contextlib.suppress(OSError):
                self._stderr_log.unlink()
            self._stderr_log = None

    def _request_server_stop(self, _base_url: str = "") -> None:
        worker = self._worker
        req_id = self._active_req_id
        if worker is not None and worker.is_alive():
            worker.send_cancel(req_id)

    def soft_cancel_inflight(self) -> None:
        """Signal cooperative native cancellation over the anonymous pipe."""
        self._cancel_event.set()
        worker = self._worker
        req_id = self._active_req_id
        if worker is not None and worker.is_alive():
            worker.send_cancel(req_id)

    def cancel_inflight(self) -> None:
        self.soft_cancel_inflight()

    def _resolve_icl_anchor(self, voice_profile: Any | None) -> tuple[Path, str] | None:
        """Resolve a portable finalized neutral WAV + text anchor (any engine_family)."""
        if voice_profile is None:
            return None
        clean = sanitize_icl_anchor_meta(getattr(voice_profile, "icl_anchor", None))
        if not clean or not clean.get("enabled", True):
            return None
        ref_text = str(clean.get("ref_text") or "").strip()
        expected_sha = str(clean.get("sha256") or "").strip().lower()
        if not ref_text or not expected_sha:
            return None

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
            actual_sha = file_sha256(candidate)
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
            # Include watermark-off identity so old watermarked bridge WAVs are never reused.
            parts.append("ov2_wm:off")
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
                        fp_tokens.append(f"{file_sha256(p)}:{p.stat().st_size}")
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
        """Synthesize a neutral ``speed=1.0`` reference WAV via the configured bridge."""
        return self._neutral_reference_generator.generate_neutral_reference(
            prompt_text,
            out_wav=out_wav,
            out_meta=out_meta,
            voice_profile=voice_profile,
            voice_id=voice_id,
            fingerprint=fingerprint,
            language=language,
        )

    def _resolve_reference_wav_and_text(
        self,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        reference_wav: Path | str | None,
        prompt_text: str | None,
        language: str,
    ) -> tuple[Path, str, str, bool]:
        """Return ``(ref_wav, prompt_text, ref_source_kind, used_bridge)``."""
        default_pt = (prompt_text or self._prompt_text_for_language(language)).strip()
        if not default_pt:
            default_pt = self._prompt_text_for_language(language)

        if reference_wav is not None:
            ref_path = Path(reference_wav).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"参考音频不存在：{ref_path}")
            return _trim_wav_if_too_long(ref_path, self.refs_dir), default_pt, "explicit_wav", False

        anchor = self._resolve_icl_anchor(voice_profile)
        if anchor is not None:
            a_wav, a_text = anchor
            return _trim_wav_if_too_long(a_wav, self.refs_dir), a_text, "finalized_anchor", False

        fp, direct_wav = self._voice_fingerprint(
            voice_profile, voice_id, default_pt, language=language
        )
        if direct_wav is not None and direct_wav.is_file():
            track_pt = default_pt
            if voice_profile is not None:
                active_tracks = [
                    t
                    for t in (getattr(voice_profile, "tracks", None) or ())
                    if float(getattr(t, "weight", 0.0)) > 0.0
                ]
                if len(active_tracks) == 1:
                    cand_pt = str(getattr(active_tracks[0], "reference_text", "") or "").strip()
                    if cand_pt:
                        track_pt = cand_pt
            return (
                _trim_wav_if_too_long(direct_wav, self.refs_dir),
                track_pt,
                "single_wav_track",
                False,
            )

        if self.refs_dir is None:
            raise RuntimeError("未配置 runtime_dir，无法缓存多轨/内置音色中性参考 WAV")

        cached_wav = self.refs_dir / f"{fp}.wav"
        cached_meta = self.refs_dir / f"{fp}.json"
        if not _validate_cached_ref(cached_wav, cached_meta, fp):
            with contextlib.suppress(OSError):
                cached_wav.unlink()
            with contextlib.suppress(OSError):
                cached_meta.unlink()
            self._synthesize_bridge_reference_wav(
                cached_wav,
                cached_meta,
                voice_profile=voice_profile,
                voice_id=voice_id,
                prompt_text=default_pt,
                fingerprint=fp,
                language=language,
            )
        return (
            _trim_wav_if_too_long(cached_wav, self.refs_dir),
            default_pt,
            "openvoice_neutral_bridge",
            True,
        )

    def _speaker_key_for(self, ref_wav: Path, prompt_text: str) -> str:
        wav_sha = file_sha256(ref_wav)
        txt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        raw = f"{wav_sha}|{txt_sha}|{self._model_arch}|{COSYVOICE3_CPP_TAG}"
        return f"spk_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"

    def _vector_model_version(self) -> str:
        return f"{self._model_arch}@{COSYVOICE3_CPP_TAG}"

    def _anchor_meta_key(
        self, voice_profile: Any | None
    ) -> tuple[str, str, str, str] | None:
        """Return ``(voice_id, wav_sha, text_sha, ref_text)`` without reading any WAV on disk."""
        raw = getattr(voice_profile, "icl_anchor", None) if voice_profile is not None else None
        if not isinstance(raw, Mapping) or not bool(raw.get("enabled", True)):
            return None
        pid = str(getattr(voice_profile, "id", "") or "").strip()
        wav_sha = str(raw.get("sha256") or "").strip().lower()
        ref_text = str(raw.get("ref_text") or "").strip()
        if not pid or not wav_sha or not ref_text:
            return None
        text_sha = str(raw.get("ref_text_sha256") or "").strip().lower() or (
            hashlib.sha256(ref_text.encode("utf-8")).hexdigest()
        )
        return (pid, wav_sha, text_sha, ref_text)

    def _try_resolve_native_prompt(
        self,
        *,
        voice_profile: Any | None,
        reference_wav: Path | str | None,
    ) -> tuple[str, str, str, bool]:
        """Resolve a persisted prompt GGUF for native IPC without touching HTTP or WAV reads.

        Returns ``(prompt_gguf_path, ref_kind, expected_digest, is_anchor)``.
        """
        if voice_profile is None or reference_wav is not None:
            return "", "", "", False
        from openvts_live.storage.voice_vectors import (
            compute_anchor_recipe_digest,
            compute_preset_recipe_digest,
        )
        from openvts_live.tts.denoise import DENOISE_ALGO_VERSION

        model_ver = self._vector_model_version()
        prep_ver = DENOISE_ALGO_VERSION

        ak = self._anchor_meta_key(voice_profile)
        if ak is not None:
            a_digest = compute_anchor_recipe_digest(
                getattr(voice_profile, "icl_anchor", None), preprocess_version=prep_ver
            )
            self._last_vector_digest = a_digest
            if self._anchor_vector_resolver is not None:
                try:
                    hit_p, reason = self._anchor_vector_resolver(
                        voice_profile, model_ver, prep_ver
                    )
                except Exception:
                    hit_p, reason = None, "anchor_resolver_error"
                if hit_p is not None and Path(hit_p).is_file():
                    resolved_str = str(Path(hit_p).resolve())
                    self._anchor_cache_hits += 1
                    self._last_vector_status = "anchor_hit_persisted"
                    self._last_vector_path = resolved_str
                    return resolved_str, "persisted_vector", a_digest, True
                self._last_vector_status = reason or "anchor_miss"
            return "", "finalized_anchor", a_digest, True

        digest = compute_preset_recipe_digest(voice_profile, preprocess_version=prep_ver)
        self._last_vector_digest = digest
        if self._vector_resolver is not None:
            try:
                hit_p, reason = self._vector_resolver(voice_profile, model_ver, prep_ver)
            except Exception:
                self._last_vector_status = "resolver_error"
                return "", "", digest, False
            if hit_p is not None and Path(hit_p).is_file():
                resolved_str = str(Path(hit_p).resolve())
                self._vector_cache_hits += 1
                self._last_vector_status = "hit_persisted"
                self._last_vector_path = resolved_str
                return resolved_str, "persisted_vector", digest, False
            self._last_vector_status = reason or "miss"
        return "", "", digest, False

    def _persist_native_prompt_bytes(
        self,
        saved_gguf_path: Path,
        *,
        voice_profile: Any | None,
        is_anchor: bool,
        expected_digest: str,
        ref_source_kind: str = "",
    ) -> None:
        if voice_profile is None or not saved_gguf_path.is_file():
            return
        if saved_gguf_path.stat().st_size <= 0:
            return
        from openvts_live.storage.voice_vectors import (
            compute_anchor_recipe_digest,
            compute_preset_recipe_digest,
        )
        from openvts_live.tts.denoise import DENOISE_ALGO_VERSION

        prep_ver = DENOISE_ALGO_VERSION
        saved_bytes = saved_gguf_path.read_bytes()
        if is_anchor and self._anchor_vector_saver is not None:
            a_digest = expected_digest or compute_anchor_recipe_digest(
                getattr(voice_profile, "icl_anchor", None), preprocess_version=prep_ver
            )
            try:
                self._anchor_vector_saver(
                    voice_profile,
                    saved_bytes,
                    self._vector_model_version(),
                    prep_ver,
                    a_digest,
                )
                self._anchor_cache_rebuilds += 1
                self._last_vector_status = "anchor_rebuilt_persisted"
                self._last_vector_digest = a_digest
                self._last_vector_path = str(saved_gguf_path)
            except Exception:
                logger.debug("Failed to persist cosyvoice3 anchor prompt", exc_info=True)
                self._last_vector_status = "anchor_persist_failed"
        elif (
            not is_anchor
            and self._vector_saver is not None
            and ref_source_kind not in ("finalized_anchor", "explicit_wav")
        ):
            digest = expected_digest or compute_preset_recipe_digest(
                voice_profile, preprocess_version=prep_ver
            )
            try:
                self._vector_saver(
                    voice_profile,
                    saved_bytes,
                    self._vector_model_version(),
                    prep_ver,
                    digest,
                )
                self._vector_cache_rebuilds += 1
                self._last_vector_status = "rebuilt_persisted"
                self._last_vector_digest = digest
                self._last_vector_path = str(saved_gguf_path)
            except Exception:
                logger.debug("Failed to persist cosyvoice3 prompt vector", exc_info=True)
                self._last_vector_status = "rebuilt_persist_failed"

    def prewarm_anchor_prompt(
        self,
        voice_profile: Any,
        *,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Precompute & persist the finalized anchor CV3 prompt (deduplicated, cancellable)."""
        if not self.is_real_model_ready():
            return {
                "status": "not_installed",
                "message": "高档 CosyVoice3 尚未安装，将在首次可用时自动预计算。",
            }
        ak = self._anchor_meta_key(voice_profile)
        if ak is None:
            return {"status": "no_anchor", "message": "当前声线未启用定稿锚点。"}
        pid, wav_sha, text_sha, ref_text = ak
        dedup_key = f"{pid}:{wav_sha}:{text_sha}"
        with self._prewarm_lock:
            if dedup_key in self._prewarm_inflight:
                return {"status": "already_running", "message": "正在后台预计算定稿特征…"}
            self._prewarm_inflight.add(dedup_key)
        try:
            if callable(cancel_check) and cancel_check():
                return {"status": "cancelled", "message": "已取消定稿特征预计算。"}
            # Fast-path: persisted vector already matches (ZERO WAV reads / ZERO hashing).
            hit_gguf, _rk, a_digest, _is_anc = self._try_resolve_native_prompt(
                voice_profile=voice_profile,
                reference_wav=None,
            )
            if hit_gguf:
                return {
                    "status": "hit",
                    "message": "定稿特征已命中持久化缓存（零重算）。",
                    "path": hit_gguf,
                }
            if callable(progress_callback):
                progress_callback("正在预计算高档定稿语音特征…")
            with self._lock:
                worker = self._ensure_native_worker()
                if callable(cancel_check) and cancel_check():
                    return {"status": "cancelled", "message": "已取消定稿特征预计算。"}
                anchor = self._resolve_icl_anchor(voice_profile)
                if anchor is None:
                    return {"status": "missing_anchor", "message": "定稿音频文件缺失或已损坏。"}
                a_wav, a_text = anchor
                req_id = self._next_req_id()
                tmp_dir = (self.refs_dir / "_tmp") if self.refs_dir else Path(tempfile.gettempdir())
                tmp_dir.mkdir(parents=True, exist_ok=True)
                save_tmp = tmp_dir / f"prewarm_{req_id}.prompt_speech.gguf"
                try:
                    worker.send(
                        {
                            "cmd": "prepare_prompt",
                            "req_id": req_id,
                            "prompt_wav": str(Path(a_wav).resolve()),
                            "prompt_text": str(a_text or ref_text or ""),
                            "prompt_gguf": "",
                            "save_prompt_gguf": str(save_tmp.resolve()),
                        }
                    )
                    t_prewarm = time.monotonic()
                    while True:
                        rem = self.extract_timeout_sec - (time.monotonic() - t_prewarm)
                        if rem <= 0:
                            with self._server_lock:
                                self._stop_server_locked()
                            raise TimeoutError(
                                f"CosyVoice3 定稿特征预计算超时（{self.extract_timeout_sec:g}s）"
                            )
                        try:
                            frame = _read_worker_frame_bounded(worker, rem)
                        except TimeoutError:
                            with self._server_lock:
                                self._stop_server_locked()
                            raise
                        if frame is None:
                            raise RuntimeError("CosyVoice3 原生 DLL Worker 在预计算期间退出")
                        hdr, _payload = frame
                        if hdr.get("type") == "prompt_ready" and hdr.get("req_id") == req_id:
                            if not hdr.get("ok"):
                                raise RuntimeError(str(hdr.get("error") or "prepare_prompt failed"))
                            saved_str = str(hdr.get("saved_prompt_gguf") or save_tmp)
                            saved_p = Path(saved_str)
                            if saved_p.is_file() and saved_p.stat().st_size > 0:
                                self._persist_native_prompt_bytes(
                                    saved_p,
                                    voice_profile=voice_profile,
                                    is_anchor=True,
                                    expected_digest=a_digest,
                                    ref_source_kind="finalized_anchor",
                                )
                            return {
                                "status": "hit" if hdr.get("cache_hit") else "ready",
                                "message": "定稿特征已就绪（原生 DLL）。",
                            }
                finally:
                    with contextlib.suppress(OSError):
                        save_tmp.unlink(missing_ok=True)
        except Exception as exc:
            return {"status": "error", "message": f"定稿特征预计算失败：{exc}"}
        finally:
            with self._prewarm_lock:
                self._prewarm_inflight.discard(dedup_key)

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
        resolved_voice_id = str(getattr(voice_profile, "id", "") or voice_id or "")
        if is_unsupported_jp_language(language or self.language):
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
                warnings=(UNSUPPORTED_JP_TTS_MESSAGE,),
            )
        fallback_reason = reason or MISSING_COSYVOICE3_MESSAGE
        if reason is None and not self._missing_warned:
            self._missing_warned = True
            logger.warning("%s", fallback_reason)
        safe_text = strip_cosyvoice3_special_tokens(text)
        if is_gpt_sovits_bridge_dependency_error(fallback_reason):
            bridge_detail = ensure_bridge_dependency_detail(fallback_reason)
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=safe_text,
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=bridge_detail,
                synthesis_mode_detail=bridge_detail,
                warnings=(bridge_detail,),
            )
        if not safe_text:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text="",
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=fallback_reason,
                synthesis_mode_detail="CosyVoice3 已回退：仅包含专有副语言标记，已跳过朗读。",
                warnings=(fallback_reason,),
            )
        fb = self._get_fallback_engine(language=language)
        if fb is None:
            effective_reason = (
                f"{fallback_reason}；当前没有已就绪的受支持备用引擎（GPT-SoVITS v2ProPlus），"
                "未能生成任何音频。请先安装对应语音组件。"
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=safe_text,
                engine_name=ENGINE_NAME_FALLBACK,
                blend_applied=False,
                blend_fallback_reason=effective_reason,
                synthesis_mode_detail=effective_reason,
                warnings=(effective_reason,),
            )
        res = fb.synthesize(
            safe_text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=_clamp_pitch_shift(pitch_shift),
            emotion=emotion,
        )
        if res.samples.size > 0:
            prefix = "CosyVoice3 已回退："
            detail = res.synthesis_mode_detail
            if detail and not detail.startswith(prefix):
                detail = f"{prefix}{detail}"
            elif not detail:
                detail = fallback_reason
            effective_reason = fallback_reason
        else:
            effective_reason = (
                f"{fallback_reason}；备用引擎（GPT-SoVITS v2ProPlus）当前也不可用，未能生成任何音频。"
            )
            detail = effective_reason
        warns = tuple(dict.fromkeys([*(getattr(res, "warnings", ()) or ()), effective_reason]))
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
            warnings=warns,
        )

    def _build_request_payload(
        self,
        *,
        text: str,
        speaker_key: str,
        speed: float,
        stream: bool,
        emotion: str | None,
        emotion_intensity: float,
        emphasis: Iterable[str] | None,
        speaking_style: str | None,
        instruction: str | None,
    ) -> tuple[dict[str, Any], str, str | None]:
        raw_inst = build_cosyvoice_instruction(
            emotion=emotion,
            intensity=clamp_emotion_intensity(emotion_intensity),
            emphasis=emphasis,
            speaking_style=speaking_style,
            speed=speed,
            instruction=instruction,
            language=self.language,
            strict=False,
        )
        cleaned_inst = format_cosyvoice3_instruction(raw_inst)
        mode = "instruct" if cleaned_inst else "zero_shot"
        body: dict[str, Any] = {
            "text": text,
            "voice": speaker_key,
            "mode": mode,
            "format": "pcm",
            "speed": float(speed),
            "stream": bool(stream),
        }
        if cleaned_inst:
            body["instruction"] = cleaned_inst
        if self.chunk_tokens > 0:
            body["chunk_tokens"] = self.chunk_tokens
        return body, mode, cleaned_inst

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
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[CosyVoice3StreamChunk]:
        """Yield incremental float32 mono PCM chunks from ``cosyvoice-server.exe``."""
        cleaned = (text or "").strip()
        # Pre-intercept empty or tag-only strings before touching native engine.
        if self._closed or _is_non_speakable_input(cleaned):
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
        clamped_pitch = _clamp_pitch_shift(pitch_shift)
        if is_unsupported_jp_language(self.language):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)
        if not self.is_real_model_ready():
            fb = self._fallback_synthesize(
                cleaned,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=clamped_pitch,
                emotion=emotion,
                reason=MISSING_COSYVOICE3_MESSAGE,
            )
            if fb.samples.size > 0:
                yield CosyVoice3StreamChunk(
                    samples=fb.samples,
                    sample_rate=fb.sample_rate,
                    chunk_index=0,
                    elapsed_sec=0.0,
                    is_final=True,
                    engine_name=fb.engine_name,
                    warnings=fb.warnings,
                )
                return
            raise RuntimeError(
                fb.synthesis_mode_detail
                or f"{MISSING_COSYVOICE3_MESSAGE}；当前没有已就绪的受支持备用引擎，未能生成任何音频。"
            )

        effective_speed = clamp_cosyvoice_speed(float(speed) * self.speed_multiplier)
        max_dur_sec = _estimate_max_duration_sec(cleaned, effective_speed)
        t_start = time.monotonic()

        emitted_samples = 0
        chunk_idx = 0
        stream_error: Exception | None = None

        with self._lock:
            try:
                worker = self._ensure_native_worker()
                if _cancelled():
                    return
                req_id = self._next_req_id()
                self._active_req_id = req_id

                # Resolve persisted prompt GGUF first (ZERO WAV reads / ZERO HTTP).
                prompt_gguf_str, _rk, expected_digest, is_anchor = self._try_resolve_native_prompt(
                    voice_profile=voice_profile,
                    reference_wav=reference_wav,
                )
                prompt_wav_str = ""
                prompt_text_str = ""
                ref_source_kind = _rk
                save_prompt_path: Path | None = None

                if not prompt_gguf_str:
                    ref_wav, resolved_pt, ref_source_kind, _used_bridge = (
                        self._resolve_reference_wav_and_text(
                            voice_profile=voice_profile,
                            voice_id=voice_id,
                            reference_wav=reference_wav,
                            prompt_text=prompt_text,
                            language=self.language,
                        )
                    )
                    prompt_wav_str = str(Path(ref_wav).resolve())
                    prompt_text_str = str(resolved_pt or "")
                    need_persist = (
                        (is_anchor and self._anchor_vector_saver is not None)
                        or (
                            not is_anchor
                            and self._vector_saver is not None
                            and voice_profile is not None
                            and ref_source_kind not in ("finalized_anchor", "explicit_wav")
                        )
                    )
                    if need_persist:
                        tmp_dir = (
                            (self.refs_dir / "_tmp")
                            if self.refs_dir
                            else Path(tempfile.gettempdir())
                        )
                        tmp_dir.mkdir(parents=True, exist_ok=True)
                        save_prompt_path = tmp_dir / f"vec_{req_id}.prompt_speech.gguf"
                if _cancelled():
                    return

                body, mode, cleaned_inst = self._build_request_payload(
                    text=cleaned,
                    speaker_key="native",
                    speed=effective_speed,
                    stream=True,
                    emotion=emotion,
                    emotion_intensity=emotion_intensity,
                    emphasis=emphasis,
                    speaking_style=speaking_style,
                    instruction=instruction,
                )
                truncated = False
                aligner = (
                    _CausalStreamLoudnessAligner(target_rms_dbfs=-20.0)
                    if self.postprocess_options.get("normalize", True)
                    else None
                )
                worker.send(
                    {
                        "cmd": "synth",
                        "req_id": req_id,
                        "text": cleaned,
                        "mode": mode,
                        "instruction": cleaned_inst or "",
                        "speed": effective_speed,
                        "prompt_wav": prompt_wav_str,
                        "prompt_text": prompt_text_str,
                        "prompt_gguf": prompt_gguf_str,
                        "save_prompt_gguf": str(save_prompt_path.resolve()) if save_prompt_path else "",
                    }
                )
                last_frame_t = t_start
                received_first = False
                while True:
                    now_poll = time.monotonic()
                    total_rem = self.total_timeout_sec - (now_poll - t_start)
                    step_limit = (
                        self.first_chunk_timeout_sec
                        if not received_first
                        else self.chunk_idle_timeout_sec
                    )
                    step_rem = step_limit - (now_poll - last_frame_t)
                    rem = min(total_rem, step_rem)
                    if rem <= 0:
                        with self._server_lock:
                            self._stop_server_locked()
                        raise TimeoutError(
                            f"CosyVoice3 流式读取超时（已等待 {now_poll - t_start:.1f}s）"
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
                            f"CosyVoice3 原生 DLL Worker 意外断开；stderr={worker.stderr_tail()}"
                        )
                    last_frame_t = time.monotonic()
                    if frame[0].get("type") == "chunk":
                        received_first = True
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
                        now = time.monotonic()
                        if (now - t_start) > self.total_timeout_sec:
                            worker.send_cancel(req_id)
                            raise TimeoutError(
                                f"CosyVoice3 流式生成总耗时超过 {self.total_timeout_sec:g} 秒"
                            )
                        pcm = float32_pcm_from_bytes(payload)
                        if pcm.size == 0:
                            continue
                        sr_val = int(hdr.get("sample_rate") or self._sample_rate)
                        if sr_val > 0:
                            self._sample_rate = sr_val
                        emitted_dur = float(emitted_samples + pcm.size) / float(self._sample_rate)
                        if emitted_dur > max_dur_sec:
                            allowed = max(0, int(max_dur_sec * self._sample_rate) - emitted_samples)
                            pcm = pcm[:allowed]
                            truncated = True
                            worker.send_cancel(req_id)
                        if pcm.size > 0:
                            if aligner is not None:
                                pcm = aligner.process(pcm)
                            else:
                                pcm = _apply_stream_clip_guard(pcm, ceiling=_PEAK_CEILING)
                            emitted_samples += int(pcm.size)
                            yield CosyVoice3StreamChunk(
                                samples=pcm,
                                sample_rate=self._sample_rate,
                                chunk_index=chunk_idx,
                                elapsed_sec=round(now - t_start, 3),
                                is_final=truncated,
                                truncated=truncated,
                            )
                            chunk_idx += 1
                    elif ftype == "done":
                        if hdr.get("req_id") != req_id:
                            continue
                        self._active_req_id = ""
                        if save_prompt_path is not None:
                            try:
                                saved_p = Path(str(hdr.get("saved_prompt_gguf") or save_prompt_path))
                                if saved_p.is_file() and saved_p.stat().st_size > 0:
                                    self._persist_native_prompt_bytes(
                                        saved_p,
                                        voice_profile=voice_profile,
                                        is_anchor=is_anchor,
                                        expected_digest=expected_digest,
                                        ref_source_kind=ref_source_kind,
                                    )
                            finally:
                                with contextlib.suppress(OSError):
                                    save_prompt_path.unlink(missing_ok=True)
                        if hdr.get("cancelled") or _cancelled():
                            return
                        if not hdr.get("ok") and not truncated:
                            raise RuntimeError(
                                f"CosyVoice3 原生 DLL 合成失败：{hdr.get('error') or 'unknown'}"
                            )
                        yield CosyVoice3StreamChunk(
                            samples=np.zeros(0, dtype=np.float32),
                            sample_rate=self._sample_rate,
                            chunk_index=chunk_idx,
                            elapsed_sec=round(time.monotonic() - t_start, 3),
                            is_final=True,
                            truncated=truncated,
                        )
                        return
            except FileNotFoundError:
                raise
            except Exception as exc:
                self._active_req_id = ""
                if _cancelled():
                    return
                if emitted_samples > 0:
                    logger.warning(
                        "CosyVoice3 native stream failed after emitting %d samples; aborting without "
                        "replay: %s",
                        emitted_samples,
                        exc,
                    )
                    raise
                stream_error = exc
                logger.warning("CosyVoice3 native stream failed before first chunk: %s", exc)

        if stream_error is not None and not _cancelled():
            detail = describe_exception(stream_error)
            if is_gpt_sovits_bridge_dependency_error(detail):
                raise RuntimeError(ensure_bridge_dependency_detail(detail)) from stream_error
            fb_reason = f"CosyVoice3 流式失败（{detail}）"
            fb = self._fallback_synthesize(
                cleaned,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=clamped_pitch,
                emotion=emotion,
                reason=fb_reason,
            )
            if fb.samples.size > 0:
                warns = tuple(
                    dict.fromkeys(
                        [
                            *(getattr(fb, "warnings", ()) or ()),
                            f"{fb_reason}，已回退到已就绪备用引擎",
                        ]
                    )
                )
                yield CosyVoice3StreamChunk(
                    samples=fb.samples,
                    sample_rate=fb.sample_rate,
                    chunk_index=0,
                    elapsed_sec=round(time.monotonic() - t_start, 3),
                    is_final=True,
                    engine_name=fb.engine_name,
                    warnings=warns,
                )
                return
            raise RuntimeError(
                fb.synthesis_mode_detail
                or f"{fb_reason}；当前没有已就绪的受支持备用引擎，未能生成任何音频。"
            ) from stream_error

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
        """Synthesize full utterance with CosyVoice3 GGUF (safe fallback & zero secondary VC)."""
        resolved_voice_id = (
            str(getattr(voice_profile, "id", "") or "")
            if voice_profile is not None
            else resolve_legacy_voice_id(voice_id)
        )
        cleaned = (text or "").strip()

        def _emit(stage: str, msg: str, **extra: Any) -> None:
            evt = TTSProgressEvent(stage=stage, message=msg, **extra)
            if progress_event_callback is not None:
                with contextlib.suppress(Exception):
                    progress_event_callback(coerce_progress_event(evt))
            if progress_callback is not None and msg:
                with contextlib.suppress(Exception):
                    progress_callback(msg)

        def _cancelled() -> bool:
            if self._cancel_event.is_set() or self._closed:
                return True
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

        if _is_non_speakable_input(cleaned):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text="",
                engine_name=(
                    ENGINE_NAME_COSYVOICE3
                    if self.is_real_model_ready()
                    else ENGINE_NAME_FALLBACK
                ),
            )

        self._cancel_event.clear()
        clamped_pitch = _clamp_pitch_shift(pitch_shift)

        if is_unsupported_jp_language(self.language):
            if not self._jp_fallback_warned:
                self._jp_fallback_warned = True
                logger.warning("%s", UNSUPPORTED_JP_TTS_MESSAGE)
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
        warnings_list: list[str] = []
        cache_hit = False
        synth_mode = "zero_shot"
        ref_kind = ""
        truncated = False
        synth_error: Exception | None = None
        chunks_pcm: list[np.ndarray] = []

        _emit("device", "正在准备高档 CosyVoice3 量化引擎…")
        if _cancelled():
            return _cancelled_audio()

        with self._lock:
            try:
                worker = self._ensure_native_worker()
                if _cancelled():
                    return _cancelled_audio()
                _emit("reference", "正在准备参考音色…")
                req_id = self._next_req_id()
                self._active_req_id = req_id

                prompt_gguf_str, _rk, expected_digest, is_anchor = self._try_resolve_native_prompt(
                    voice_profile=voice_profile,
                    reference_wav=reference_wav,
                )
                prompt_wav_str = ""
                prompt_text_str = ""
                used_bridge = False
                save_prompt_path: Path | None = None
                if prompt_gguf_str:
                    ref_kind = "persisted_vector"
                    cache_hit = True
                else:
                    ref_wav, resolved_pt, ref_kind, used_bridge = (
                        self._resolve_reference_wav_and_text(
                            voice_profile=voice_profile,
                            voice_id=voice_id,
                            reference_wav=reference_wav,
                            prompt_text=prompt_text,
                            language=self.language,
                        )
                    )
                    if used_bridge:
                        _emit("reference", "正在复用/生成多轨中性参考音色…")
                    prompt_wav_str = str(Path(ref_wav).resolve())
                    prompt_text_str = str(resolved_pt or "")
                    need_persist = (
                        (is_anchor and self._anchor_vector_saver is not None)
                        or (
                            not is_anchor
                            and self._vector_saver is not None
                            and voice_profile is not None
                            and ref_kind not in ("finalized_anchor", "explicit_wav")
                        )
                    )
                    if need_persist:
                        tmp_dir = (
                            (self.refs_dir / "_tmp")
                            if self.refs_dir
                            else Path(tempfile.gettempdir())
                        )
                        tmp_dir.mkdir(parents=True, exist_ok=True)
                        save_prompt_path = tmp_dir / f"vec_{req_id}.prompt_speech.gguf"
                if _cancelled():
                    return _cancelled_audio()

                _emit("synthesis", "正在合成高档语音…")
                _body, synth_mode, _cleaned_inst = self._build_request_payload(
                    text=cleaned,
                    speaker_key="native",
                    speed=effective_speed,
                    stream=bool(stream),
                    emotion=emotion,
                    emotion_intensity=clamped_intensity,
                    emphasis=emphasis,
                    speaking_style=speaking_style,
                    instruction=instruction,
                )
                max_dur_sec = _estimate_max_duration_sec(cleaned, effective_speed)
                t_start = time.monotonic()
                emitted = 0

                worker.send(
                    {
                        "cmd": "synth",
                        "req_id": req_id,
                        "text": cleaned,
                        "mode": synth_mode,
                        "instruction": _cleaned_inst or "",
                        "speed": effective_speed,
                        "prompt_wav": prompt_wav_str,
                        "prompt_text": prompt_text_str,
                        "prompt_gguf": prompt_gguf_str,
                        "save_prompt_gguf": str(save_prompt_path.resolve()) if save_prompt_path else "",
                    }
                )
                last_frame_t = t_start
                received_first = False
                while True:
                    now_poll = time.monotonic()
                    total_rem = self.total_timeout_sec - (now_poll - t_start)
                    step_limit = (
                        self.first_chunk_timeout_sec
                        if not received_first
                        else self.chunk_idle_timeout_sec
                    )
                    step_rem = step_limit - (now_poll - last_frame_t)
                    rem = min(total_rem, step_rem)
                    if rem <= 0:
                        with self._server_lock:
                            self._stop_server_locked()
                        raise TimeoutError(
                            f"CosyVoice3 生成读取超时（已等待 {now_poll - t_start:.1f}s）"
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
                            f"CosyVoice3 原生 DLL Worker 意外断开；stderr={worker.stderr_tail()}"
                        )
                    last_frame_t = time.monotonic()
                    if frame[0].get("type") == "chunk":
                        received_first = True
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
                        if (time.monotonic() - t_start) > self.total_timeout_sec:
                            worker.send_cancel(req_id)
                            raise TimeoutError(
                                f"CosyVoice3 生成超时（{self.total_timeout_sec:g}s）"
                            )
                        pcm = float32_pcm_from_bytes(payload)
                        if pcm.size == 0:
                            continue
                        sr_val = int(hdr.get("sample_rate") or self._sample_rate)
                        if sr_val > 0:
                            self._sample_rate = sr_val
                        next_dur = float(emitted + pcm.size) / float(self._sample_rate)
                        if next_dur > max_dur_sec:
                            keep = max(0, int(max_dur_sec * self._sample_rate) - emitted)
                            if keep > 0:
                                chunks_pcm.append(pcm[:keep])
                                emitted += keep
                            truncated = True
                            worker.send_cancel(req_id)
                        else:
                            chunks_pcm.append(pcm)
                            emitted += int(pcm.size)
                    elif ftype == "done":
                        if hdr.get("req_id") != req_id:
                            continue
                        self._active_req_id = ""
                        if save_prompt_path is not None:
                            try:
                                saved_p = Path(str(hdr.get("saved_prompt_gguf") or save_prompt_path))
                                if saved_p.is_file() and saved_p.stat().st_size > 0:
                                    self._persist_native_prompt_bytes(
                                        saved_p,
                                        voice_profile=voice_profile,
                                        is_anchor=is_anchor,
                                        expected_digest=expected_digest,
                                        ref_source_kind=ref_kind,
                                    )
                            finally:
                                with contextlib.suppress(OSError):
                                    save_prompt_path.unlink(missing_ok=True)
                        cache_hit = cache_hit or bool(hdr.get("prompt_cache_hit"))
                        if hdr.get("cancelled") or _cancelled():
                            return _cancelled_audio()
                        if not hdr.get("ok") and not truncated:
                            raise RuntimeError(
                                f"CosyVoice3 原生 DLL 合成失败：{hdr.get('error') or 'unknown'}"
                            )
                        break
            except FileNotFoundError:
                raise
            except Exception as exc:
                self._active_req_id = ""
                if _cancelled():
                    return _cancelled_audio()
                synth_error = exc
                logger.warning("CosyVoice3 native synthesis failed: %s", exc)

        if synth_error is not None:
            detail = describe_exception(synth_error)
            if is_gpt_sovits_bridge_dependency_error(detail):
                bridge_detail = ensure_bridge_dependency_detail(detail)
                ui_detail = f"CosyVoice3 合成失败：{bridge_detail}"
                logger.warning("CosyVoice3 bridge dependency missing: %s", bridge_detail)
                return SynthesizedAudio(
                    samples=np.zeros(0, dtype=np.float32),
                    sample_rate=self._sample_rate,
                    duration_sec=0.0,
                    voice_id=resolved_voice_id,
                    text=cleaned,
                    engine_name=ENGINE_NAME_FALLBACK,
                    blend_applied=False,
                    blend_fallback_reason=bridge_detail,
                    synthesis_mode_detail=ui_detail,
                    warnings=(bridge_detail,),
                )
            try:
                return self._fallback_synthesize(
                    cleaned,
                    voice_profile=voice_profile,
                    voice_id=voice_id,
                    speed=speed,
                    pitch_shift=clamped_pitch,
                    emotion=emotion,
                    reason=f"CosyVoice3 合成失败（{detail}），尝试回退到已就绪备用引擎",
                )
            except Exception as fb_exc:
                logger.warning("Fallback TTS engine also failed: %s", fb_exc)
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail=f"CosyVoice3 合成失败：{detail}",
            )

        if not chunks_pcm:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="CosyVoice3 未返回有效音频",
            )

        samples = np.concatenate(chunks_pcm).astype(np.float32, copy=False)
        if (
            samples.size == 0
            or not bool(np.all(np.isfinite(samples)))
            or float(np.max(np.abs(samples))) < 1e-4
        ):
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self._sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=cleaned,
                engine_name=ENGINE_NAME_FALLBACK,
                synthesis_mode_detail="CosyVoice3 输出异常或近静音（无有效人声）",
            )
        raw_samples = samples.copy()
        samples = _apply_peak_guard(samples, ceiling=_PEAK_CEILING)
        if abs(clamped_pitch) >= 1e-3:
            samples = shift_pitch_formant_preserving(samples, self._sample_rate, clamped_pitch)
        if any(self.postprocess_options.values()):
            samples, _stats = postprocess_audio(
                samples, self._sample_rate, self.postprocess_options
            )
        samples = _apply_peak_guard(samples, ceiling=1.0)

        if truncated:
            warnings_list.append("生成时长触及安全上限，已提前停止。")
        if self.used_cpu_fallback and self._selected_backend_reason:
            warnings_list.append(self._selected_backend_reason)

        duration_sec = float(samples.size) / float(self._sample_rate)
        canonical_emo = normalize_cosyvoice_emotion(emotion, strict=False)
        emo_tag = (
            f"，情绪={canonical_emo}:{clamped_intensity:.2f}"
            if (canonical_emo and synth_mode == "instruct")
            else ""
        )
        backend_tag = self._selected_backend or self.gpu_backend.upper()
        mode_detail = (
            f"CosyVoice3-0.5B-2512 GGUF（{self.language}，{synth_mode}，"
            f"{backend_tag}，ref={ref_kind}{emo_tag}）"
        )

        return SynthesizedAudio(
            samples=samples,
            sample_rate=self._sample_rate,
            duration_sec=duration_sec,
            voice_id=resolved_voice_id,
            text=cleaned,
            engine_name=ENGINE_NAME_COSYVOICE3,
            blend_applied=False,
            blend_fallback_reason="",
            synthesis_mode_detail=mode_detail,
            backend=self.gpu_backend,
            device=self.device,
            device_name=self._selected_backend,
            cache_hit=cache_hit,
            warnings=tuple(warnings_list),
            truncated=truncated,
            raw_samples=raw_samples,
            raw_sample_rate=self._sample_rate,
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
        cancel_check: Callable[[], bool] | None = None,
    ) -> SynthesizedAudio:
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
            cancel_check=cancel_check,
        )

    def switch_device(self, device: str, *, strict: bool = False) -> dict[str, Any]:
        _ = strict
        target = str(device or "gpu").strip().lower() or "gpu"
        if target != self._device_preference:
            with self._server_lock:
                self._device_preference = target
                self._stop_server_locked()
        return self.runtime_status()

    def close(self) -> None:
        self._closed = True
        self._cancel_event.set()
        with self._server_lock:
            self._stop_server_locked()
        if self._fallback_engine is not None:
            with contextlib.suppress(Exception):
                self._fallback_engine.close()
            self._fallback_engine = None


__all__ = [
    "COSYVOICE3_EXPECTED_ARCH",
    "COSYVOICE3_EXPECTED_SAMPLE_RATE",
    "DEFAULT_PROMPT_TEXT",
    "DEFAULT_PROMPT_TEXT_EN",
    "ENGINE_NAME_COSYVOICE3",
    "MISSING_COSYVOICE3_MESSAGE",
    "UNVERIFIED_RUNTIME_ITEMS",
    "CosyVoice3StreamChunk",
    "CosyVoice3TTSEngine",
    "NeutralReferenceGenerator",
    "OpenVoiceNeutralReferenceGenerator",
    "format_cosyvoice3_instruction",
    "strip_cosyvoice3_special_tokens",
]
