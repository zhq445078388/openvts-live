"""Pure-ONNX-Runtime MOSS-TTS-Nano (100M FP32) streaming TTS engine (`low` / `medium`).

Zero ``torch``, zero ``pynini`` / ``WeTextProcessing``, zero ``build/`` imports.
Uses ``onnxruntime + numpy + sentencepiece + soundfile`` (imported lazily).

Key invariants:
- Official ONNX weights are **FP32** (NOT quantized).
- Live synthesis NEVER loads ``codec_encode.onnx`` and NEVER reads or hashes any
  reference WAV when persisted ``moss_nano_prompt_codes`` are present and valid.
- Finalized ``icl_anchor`` prompt codes live in ``ENGINE_SPACE_MOSS_NANO_PROMPT_CODES``
  and are shared across ``low`` (CPU) and ``medium`` (CUDA GPU or explicit CPU fallback).
- Honest execution-provider selection: ``medium`` uses ``CUDAExecutionProvider`` only
  when truly present and working; otherwise emits an explicit warning and runs a
  cancellable/recoverable ``CPUExecutionProvider`` fallback (never masquerades as GPU).
- Bounded dynamic ``max_new_frames`` + causal silence compaction + causal active-RMS
  loudness alignment mitigate the researched ``dlg_03`` (5.64 s dead-air tail) and
  ``dlg_04`` (1.62 s dead-air gap) anomalies and the -10.6 dB loudness gap vs CV3
  without dropping tail clauses, clipping peaks, or pumping silence noise.
- NO native emotion, emotion intensity, laughter, or breath tags; inline tags are
  never read literally and never generate artificial noise.
- When MOSS-TTS-Nano assets or deps are missing, falls back cleanly to legacy
  ``OpenVoiceMixerTTSEngine`` so existing installations never lose voice functionality.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.moss_nano_assets import (
    MOSS_NANO_CODEC_DIRNAME,
    MOSS_NANO_TTS_DIRNAME,
    detect_moss_nano_execution_providers,
    moss_nano_runtime_status,
)
from openvts_live.storage.voice_assets import file_sha256, sanitize_icl_anchor_meta
from openvts_live.storage.voice_vectors import (
    MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
    MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
    compute_anchor_recipe_digest,
    compute_moss_encoder_fingerprint,
    moss_encoder_model_version,
    parse_and_validate_moss_prompt_codes_npz,
    serialize_moss_prompt_codes_npz,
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
from openvts_live.tts.pitch import shift_pitch_formant_preserving
from openvts_live.tts.postprocess import normalize_postprocess_options, postprocess_audio
from openvts_live.tts.progress import TTSProgressEvent, coerce_progress_event

logger = logging.getLogger(__name__)

ENGINE_NAME_MOSS_NANO = "moss-tts-nano-100m-onnx-fp32"
MOSS_NANO_SAMPLE_RATE = 48000
MOSS_NANO_FRAME_RATE_HZ = 12.5
MOSS_NANO_TARGET_RMS_DBFS = -20.0
MOSS_NANO_MAX_ABS_FRAMES = 375
MOSS_NANO_DEFAULT_SEED = 42
MOSS_NANO_DEFAULT_THREADS = 4

_TAG_STRIP_RE = re.compile(r"<[^>]+>|\[(?:laughter|breath|sigh|laugh|chuckle|inhale)\]", re.I)
_STRONG_PUNCT_RE = re.compile(r"[。！？；.!?;…]")
_SOFT_PUNCT_RE = re.compile(r"[，、,:：]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

DEFAULT_REF_TEXT_ZH = (
    "你好，这是一段用于音色参考的清晰中文朗读，希望我们今天也能轻松愉快地聊聊天。"
)
DEFAULT_REF_TEXT_EN = (
    "Hello, this is a clear English voice reference sample for natural conversation today."
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(str(text or "").encode("utf-8"))


def _strip_unsupported_tags(text: str) -> str:
    cleaned = _TAG_STRIP_RE.sub("", str(text or ""))
    return " ".join(cleaned.split()).strip()


def _is_cancelled(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        return False


def estimate_max_new_frames(
    text: str,
    *,
    hard_cap: int = MOSS_NANO_MAX_ABS_FRAMES,
) -> int:
    """Compute a generous text-proportional frame cap to prevent runaway silence tails.

    Measured MOSS-TTS-Nano Chinese rate is ~2.1–2.4 frames/char (12.5 Hz = 80 ms/frame).
    Using ``ceil(units * 4.5) + 18`` keeps ~2x headroom for slow expressive delivery
    while cutting abnormal 7+ s collapses on short utterances (e.g. ``dlg_03`` seed=102).
    """
    units = 0.0
    for ch in str(text or ""):
        if _CJK_RE.match(ch):
            units += 1.0
        elif _ALNUM_RE.match(ch):
            units += 0.45
        elif _STRONG_PUNCT_RE.match(ch):
            units += 0.8
        elif _SOFT_PUNCT_RE.match(ch):
            units += 0.5
        elif not ch.isspace():
            units += 0.35
    units = max(1.0, units)
    budget = int(math.ceil(units * 4.5)) + 18
    return max(32, min(int(hard_cap), budget))


def _estimate_expected_speech_frames(text: str) -> int:
    units = sum(1.0 if _CJK_RE.match(c) else (0.45 if _ALNUM_RE.match(c) else 0.0) for c in text)
    return max(12, int(math.ceil(max(1.0, units) * 2.8)))


_SINC_HALF_CROSSINGS = 16
_SINC_ROLLOFF = 0.90


def _blackman_sinc_kernel(
    *,
    num_taps: int,
    cutoff_cycles_per_sample: float,
) -> np.ndarray:
    """Symmetric Blackman-windowed sinc low-pass FIR kernel (unit DC sum)."""
    n = np.arange(num_taps, dtype=np.float64) - 0.5 * (num_taps - 1)
    fc = float(cutoff_cycles_per_sample)
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    w = np.blackman(num_taps)
    kernel = h * w
    s = float(np.sum(kernel))
    if abs(s) > 1e-12:
        kernel /= s
    return kernel


def resample_bandlimited_multichannel(
    wav: np.ndarray,
    src_sr: int,
    dst_sr: int,
    *,
    half_crossings: int = _SINC_HALF_CROSSINGS,
    rolloff: float = _SINC_ROLLOFF,
) -> np.ndarray:
    """Pure-NumPy Blackman-windowed sinc band-limited resampler (zero scipy/torch deps).

    Eliminates the high-frequency spectral mirror images produced by naive ``np.interp``
    linear upsampling (e.g. 24 kHz -> 48 kHz mirror peaks above 12 kHz).
    Works identically on NumPy 1.26 and NumPy 2.x. ``wav`` shape: ``(N, C)``.
    """
    src_i = int(src_sr)
    dst_i = int(dst_sr)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if src_i <= 0 or dst_i <= 0:
        raise ValueError(f"采样率无效：{src_sr} -> {dst_sr}")
    if src_i == dst_i or arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    n_in, ch = arr.shape
    ratio = float(dst_i) / float(src_i)
    n_out = max(1, int(round(n_in * ratio)))

    # Fast exact integer-ratio polyphase path (e.g. 24k -> 48k is exact 2x zero-stuff + FIR).
    g = math.gcd(src_i, dst_i)
    up = dst_i // g
    down = src_i // g
    if up == 2 and down == 1:
        num_taps = 4 * max(8, int(half_crossings)) + 1
        kernel = _blackman_sinc_kernel(
            num_taps=num_taps,
            cutoff_cycles_per_sample=0.25 * float(rolloff),
        ) * 2.0
        out = np.empty((n_out, ch), dtype=np.float32)
        for c in range(ch):
            # Zero-stuff 2x with reflect padding to avoid edge drops/clicks.
            x = arr[:, c].astype(np.float64)
            pad_in = min(max(1, n_in - 1), max(8, half_crossings + 2))
            if n_in > 1:
                x_pad = np.pad(x, (pad_in, pad_in), mode="reflect")
            else:
                x_pad = np.pad(x, (pad_in, pad_in), mode="edge")
            stuffed = np.zeros(x_pad.size * 2, dtype=np.float64)
            stuffed[::2] = x_pad
            conv = np.convolve(stuffed, kernel, mode="same")
            start = pad_in * 2
            seg = conv[start : start + n_out]
            if seg.size < n_out:
                seg = np.pad(seg, (0, n_out - seg.size), mode="edge")
            out[:, c] = seg.astype(np.float32)
        return out

    # General continuous windowed-sinc interpolation (handles arbitrary ratios & speed!).
    hc = max(8, int(half_crossings))
    fc = min(1.0, float(dst_i) / float(src_i)) * float(rolloff)
    if up <= 64 and down <= 64:
        # Rational polyphase bank normalized per phase for flat DC gain.
        taps_per_phase = int(math.ceil(2.0 * hc / max(fc, 1e-3)))
        if taps_per_phase % 2 == 0:
            taps_per_phase += 1
        half_t = taps_per_phase // 2
        phases = np.empty((up, taps_per_phase), dtype=np.float64)
        offs = np.arange(-half_t, half_t + 1, dtype=np.float64)
        radius = float(half_t) + 0.5
        for p in range(up):
            frac = float(p) / float(up)
            d = offs - frac
            h = fc * np.sinc(fc * d)
            win = np.where(
                np.abs(d) <= radius,
                0.42
                + 0.50 * np.cos(math.pi * d / radius)
                + 0.08 * np.cos(2.0 * math.pi * d / radius),
                0.0,
            )
            row = h * win
            s = float(np.sum(row))
            if abs(s) > 1e-12:
                row /= s
            phases[p] = row

        out_idx = np.arange(n_out, dtype=np.int64)
        total_step = out_idx * down
        base_in = total_step // up
        phase_idx = total_step % up
        pad = half_t + 2
        out = np.empty((n_out, ch), dtype=np.float32)
        for c in range(ch):
            x = arr[:, c].astype(np.float64)
            x_pad = np.pad(x, (pad, pad), mode="reflect" if n_in > 1 else "edge")
            acc = np.zeros(n_out, dtype=np.float64)
            for k in range(taps_per_phase):
                tap_w = phases[phase_idx, k]
                idx = np.clip(base_in + (k - half_t) + pad, 0, x_pad.size - 1)
                acc += tap_w * x_pad[idx]
            out[:, c] = acc.astype(np.float32)
        return out

    # Fallback for extreme non-rational speed ratios: quantized 256-phase windowed sinc.
    n_phases = 256
    taps_per_phase = int(math.ceil(2.0 * hc / max(fc, 1e-3)))
    if taps_per_phase % 2 == 0:
        taps_per_phase += 1
    half_t = taps_per_phase // 2
    phases = np.empty((n_phases, taps_per_phase), dtype=np.float64)
    offs = np.arange(-half_t, half_t + 1, dtype=np.float64)
    radius = float(half_t) + 0.5
    for p in range(n_phases):
        frac = float(p) / float(n_phases)
        d = offs - frac
        h = fc * np.sinc(fc * d)
        win = np.where(
            np.abs(d) <= radius,
            0.42
            + 0.50 * np.cos(math.pi * d / radius)
            + 0.08 * np.cos(2.0 * math.pi * d / radius),
            0.0,
        )
        row = h * win
        s = float(np.sum(row))
        if abs(s) > 1e-12:
            row /= s
        phases[p] = row
    pos = np.arange(n_out, dtype=np.float64) * (float(src_i) / float(dst_i))
    base_in = np.floor(pos).astype(np.int64)
    phase_idx = np.clip(
        np.rint((pos - base_in) * n_phases).astype(np.int64), 0, n_phases - 1
    )
    pad = half_t + 2
    out = np.empty((n_out, ch), dtype=np.float32)
    for c in range(ch):
        x = arr[:, c].astype(np.float64)
        x_pad = np.pad(x, (pad, pad), mode="reflect" if n_in > 1 else "edge")
        acc = np.zeros(n_out, dtype=np.float64)
        for k in range(taps_per_phase):
            idx = np.clip(base_in + (k - half_t) + pad, 0, x_pad.size - 1)
            acc += phases[phase_idx, k] * x_pad[idx]
        out[:, c] = acc.astype(np.float32)
    return out


class _StreamingBandlimitedResampler:
    """Phase- and filter-continuous streaming band-limited resampler for speed != 1.0."""

    def __init__(
        self,
        speed: float,
        *,
        half_crossings: int = 8,
        rolloff: float = 0.88,
        n_phases: int = 256,
    ) -> None:
        self.speed = max(0.5, min(2.0, float(speed)))
        self.step = self.speed  # input samples consumed per output sample
        self.fc = min(1.0, 1.0 / self.step) * float(rolloff)
        taps = int(math.ceil(2.0 * half_crossings / max(self.fc, 1e-3)))
        if taps % 2 == 0:
            taps += 1
        self.taps = taps
        self.half_t = taps // 2
        self.n_phases = int(n_phases)
        offs = np.arange(-self.half_t, self.half_t + 1, dtype=np.float64)
        radius = float(self.half_t) + 0.5
        phases = np.empty((self.n_phases, taps), dtype=np.float64)
        for p in range(self.n_phases):
            frac = float(p) / float(self.n_phases)
            d = offs - frac
            h = self.fc * np.sinc(self.fc * d)
            win = np.where(
                np.abs(d) <= radius,
                0.42
                + 0.50 * np.cos(math.pi * d / radius)
                + 0.08 * np.cos(2.0 * math.pi * d / radius),
                0.0,
            )
            row = h * win
            s = float(np.sum(row))
            if abs(s) > 1e-12:
                row /= s
            phases[p] = row
        self._phases = phases
        self._buf = np.zeros(0, dtype=np.float64)
        self._base_offset = 0  # absolute sample index of _buf[0]
        self._next_pos = 0.0
        self._started = False

    def push(self, chunk: np.ndarray, *, flush: bool = False) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if x.size > 0:
            if not self._started:
                # Left edge padding only on very first input samples.
                self._buf = np.concatenate(
                    [np.zeros(self.half_t, dtype=np.float64), x]
                )
                self._base_offset = -self.half_t
                self._started = True
            else:
                self._buf = np.concatenate([self._buf, x])
        if not self._started or self._buf.size == 0:
            return np.zeros(0, dtype=np.float32)

        buf_end = self._base_offset + self._buf.size
        if flush:
            # Append right zero tail so final samples drain cleanly.
            pad_tail = self.half_t + 2
            work_buf = np.concatenate([self._buf, np.zeros(pad_tail, dtype=np.float64)])
            max_pos = float(buf_end) - 1e-6
        else:
            work_buf = self._buf
            max_pos = float(buf_end - self.half_t - 1)
        if self._next_pos >= max_pos:
            return np.zeros(0, dtype=np.float32)

        count = int(math.floor((max_pos - self._next_pos) / self.step)) + 1
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        pos = self._next_pos + np.arange(count, dtype=np.float64) * self.step
        self._next_pos = float(pos[-1]) + self.step

        base_in = np.floor(pos).astype(np.int64)
        phase_idx = np.clip(
            np.rint((pos - base_in) * self.n_phases).astype(np.int64),
            0,
            self.n_phases - 1,
        )
        local_base = base_in - self._base_offset
        acc = np.zeros(count, dtype=np.float64)
        max_idx = work_buf.size - 1
        for k in range(self.taps):
            idx = np.clip(local_base + (k - self.half_t), 0, max_idx)
            acc += self._phases[phase_idx, k] * work_buf[idx]

        # Drop already-consumed history while keeping left context for the next chunk.
        keep_from_abs = int(math.floor(self._next_pos)) - self.half_t - 1
        drop = max(0, keep_from_abs - self._base_offset)
        if drop > 0 and drop < self._buf.size:
            self._buf = self._buf[drop:]
            self._base_offset += drop
        return acc.astype(np.float32)


def load_reference_audio_torchfree(
    wav_path: Path,
    target_sr: int,
    target_channels: int,
    resample_method: str = MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and convert reference WAV into ``(1, C, N)`` float32 without torch."""
    import soundfile as sf

    if resample_method != MOSS_NANO_DEFAULT_RESAMPLE_METHOD:
        raise ValueError(f"不支持的重采样方法：{resample_method}")
    wav, src_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    src_ch = int(wav.shape[1])
    src_frames = int(wav.shape[0])
    if src_frames <= 0:
        raise ValueError(f"参考音频为空：{wav_path.name}")
    if src_sr != target_sr:
        wav = resample_bandlimited_multichannel(wav, src_sr, target_sr)
    if src_ch == target_channels:
        ch_policy = "identity"
    elif src_ch == 1 and target_channels > 1:
        wav = np.repeat(wav, target_channels, axis=1)
        ch_policy = f"repeat_mono_to_{target_channels}"
    elif src_ch > 1 and target_channels == 1:
        wav = wav.mean(axis=1, keepdims=True)
        ch_policy = "mean_to_mono"
    else:
        raise ValueError(f"不支持的声道转换：{src_ch} -> {target_channels}")
    tensor = np.ascontiguousarray(wav.T[np.newaxis, :, :], dtype=np.float32)
    meta = {
        "src_sr": int(src_sr),
        "src_channels": src_ch,
        "src_frames": src_frames,
        "src_duration_s": round(src_frames / float(src_sr), 6),
        "target_sr": int(target_sr),
        "target_channels": int(target_channels),
        "target_frames": int(tensor.shape[-1]),
        "resample_method": resample_method,
        "channel_policy": ch_policy,
        "peak_policy": "none_preserve_raw_float32",
        "dtype": "float32",
    }
    return tensor, meta


def _rms_dbfs(mono: np.ndarray) -> float:
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return 20.0 * math.log10(max(rms, 1e-9))


def _soft_limit_samples(samples: np.ndarray, ceiling: float = 0.891) -> np.ndarray:
    """Gentle soft-knee peak limiter at ``-1.0 dBFS`` (0.891) to prevent clipping."""
    if samples.size == 0:
        return samples
    out = np.asarray(samples, dtype=np.float32).copy()
    knee = ceiling * 0.80
    abs_x = np.abs(out)
    over = abs_x > knee
    if np.any(over):
        excess = (abs_x[over] - knee) / max(1e-6, ceiling - knee)
        compressed = knee + (ceiling - knee) * np.tanh(excess)
        out[over] = np.sign(out[over]) * compressed
    return np.clip(out, -ceiling, ceiling).astype(np.float32, copy=False)


class _CausalLoudnessAligner:
    """Causal active-speech RMS aligner targeting CV3's ``-20 dBFS`` loudness."""

    def __init__(
        self,
        *,
        target_rms_dbfs: float = MOSS_NANO_TARGET_RMS_DBFS,
        initial_gain: float = 2.4,
        min_gain: float = 0.5,
        max_gain: float = 4.5,
        active_threshold_dbfs: float = -42.0,
        silence_threshold_dbfs: float = -46.0,
        peak_ceiling: float = 0.891,
    ) -> None:
        self.target_rms = 10.0 ** (target_rms_dbfs / 20.0)
        self.gain = float(initial_gain)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.active_threshold_dbfs = float(active_threshold_dbfs)
        self.silence_threshold_dbfs = float(silence_threshold_dbfs)
        self.peak_ceiling = float(peak_ceiling)
        self._ema_rms: float | None = None

    def process(self, mono: np.ndarray) -> np.ndarray:
        if mono.size == 0:
            return mono.astype(np.float32, copy=False)
        x = np.asarray(mono, dtype=np.float32)
        db = _rms_dbfs(x)
        prev_gain = self.gain
        if db > self.active_threshold_dbfs:
            chunk_rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
            if self._ema_rms is None:
                self._ema_rms = chunk_rms
            else:
                # Track gradually so soft syllables stay natural and loud bursts tame smoothly.
                alpha = 0.35 if chunk_rms > self._ema_rms else 0.18
                self._ema_rms = (1.0 - alpha) * self._ema_rms + alpha * chunk_rms
            desired = self.target_rms / max(self._ema_rms, 1e-5)
            desired = max(self.min_gain, min(self.max_gain, desired))
            self.gain = 0.65 * self.gain + 0.35 * desired
            apply_end_gain = self.gain
        elif db < self.silence_threshold_dbfs:
            # Never amplify deep-silence noise floors.
            apply_end_gain = min(1.0, self.gain)
        else:
            apply_end_gain = self.gain
        ramp = np.linspace(prev_gain, apply_end_gain, num=x.size, dtype=np.float32)
        # Keep safety headroom when transitioning into a loud peak chunk.
        peak = float(np.max(np.abs(x * ramp)))
        if peak > self.peak_ceiling * 1.15:
            scale = (self.peak_ceiling * 1.15) / max(peak, 1e-6)
            ramp = ramp * scale
            self.gain = max(self.min_gain, self.gain * scale)
        return _soft_limit_samples(x * ramp, ceiling=self.peak_ceiling)


class _CausalSilenceCompactor:
    """Protect legal pauses & tail clauses while compacting abnormal dead-air collapses.

    Measured MOSS-TTS-Nano anomalies:
    - ``dlg_03`` (seed=102): 5.64 s dead-air gap at -50..-85 dBFS before random tail.
    - ``dlg_04``: 1.62 s dead-air gap at -65..-81 dBFS before the final spoken clause.
    - Normal pauses (``dlg_01``, ``compare_cv3``): 0.10–0.58 s.

    Strategy:
    - Pass all speech (> -48 dBFS) and legal short silence (<= 0.45 s) verbatim.
    - Compact consecutive deep silence (< -48 dBFS) beyond 0.45 s (keeps listening so
      trailing clauses like ``dlg_04``'s final question are NEVER dropped!).
    - Only abort generation if deep silence persists > 2.80 s past expected speech length.
    """

    def __init__(
        self,
        sample_rate: int = MOSS_NANO_SAMPLE_RATE,
        *,
        silence_threshold_dbfs: float = -48.0,
        max_kept_silence_s: float = 0.45,
        hard_abort_silence_s: float = 2.80,
        crossfade_s: float = 0.008,
    ) -> None:
        self.sr = max(8000, int(sample_rate))
        self.silence_threshold_dbfs = float(silence_threshold_dbfs)
        self.max_kept_silence_samples = int(round(self.sr * max_kept_silence_s))
        self.hard_abort_silence_samples = int(round(self.sr * hard_abort_silence_s))
        self.crossfade_samples = max(16, int(round(self.sr * crossfade_s)))
        self.speech_started = False
        self.consecutive_silence_samples = 0
        self.compacted_chunks = 0
        self.aborted = False

    def filter_chunk(
        self,
        mono: np.ndarray,
        *,
        allow_hard_abort: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Return ``(output_samples, should_abort)`` for one streaming mono chunk."""
        if mono.size == 0:
            return mono, False
        db = _rms_dbfs(mono)
        if db > self.silence_threshold_dbfs:
            was_compacting = self.consecutive_silence_samples > self.max_kept_silence_samples
            self.speech_started = True
            self.consecutive_silence_samples = 0
            out = np.asarray(mono, dtype=np.float32)
            if was_compacting:
                out = out.copy()
                fade = min(self.crossfade_samples, out.size)
                out[:fade] *= np.linspace(0.0, 1.0, num=fade, dtype=np.float32)
            return out, False

        if not self.speech_started:
            return np.asarray(mono, dtype=np.float32), False

        prev_sil = self.consecutive_silence_samples
        self.consecutive_silence_samples += int(mono.size)
        if allow_hard_abort and self.consecutive_silence_samples >= self.hard_abort_silence_samples:
            self.aborted = True
            return np.zeros(0, dtype=np.float32), True
        if prev_sil >= self.max_kept_silence_samples:
            self.compacted_chunks += 1
            return np.zeros(0, dtype=np.float32), False
        remaining = self.max_kept_silence_samples - prev_sil
        if mono.size <= remaining:
            return np.asarray(mono, dtype=np.float32), False
        self.compacted_chunks += 1
        trimmed = np.asarray(mono[:remaining], dtype=np.float32).copy()
        fade = min(self.crossfade_samples, trimmed.size)
        trimmed[-fade:] *= np.linspace(1.0, 0.0, num=fade, dtype=np.float32)
        return trimmed, False


@dataclass(frozen=True, slots=True)
class MossNanoStreamChunk:
    """One incremental mono PCM chunk yielded by ``MossNanoTTSEngine.synthesize_stream``."""

    samples: np.ndarray
    sample_rate: int
    chunk_index: int
    elapsed_sec: float
    is_final: bool = False
    truncated: bool = False
    engine_name: str = ENGINE_NAME_MOSS_NANO
    warnings: tuple[str, ...] = ()
    backend: str = ""
    device: str = ""
    device_name: str = ""


class _CodecStreamingState:
    """Manages MOSS-Audio-Tokenizer-Nano causal streaming decode KV caches."""

    def __init__(self, codec_meta: dict[str, Any], session: Any) -> None:
        self.codec_meta = codec_meta
        self.session = session
        sd = codec_meta["streaming_decode"]
        self.tf_specs = list(sd["transformer_offsets"])
        self.attn_specs = list(sd["attention_caches"])
        self.out_names = [o.name for o in session.get_outputs()]
        self.num_quantizers = int(codec_meta["codec_config"]["num_quantizers"])
        self.state: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self.state = {}
        for sp in self.tf_specs:
            self.state[sp["input_name"]] = np.zeros(tuple(sp["shape"]), dtype=np.int32)
        for sp in self.attn_specs:
            self.state[sp["offset_input_name"]] = np.zeros(
                tuple(sp["offset_shape"]), dtype=np.int32
            )
            self.state[sp["cached_keys_input_name"]] = np.zeros(
                tuple(sp["cache_shape"]), dtype=np.float32
            )
            self.state[sp["cached_values_input_name"]] = np.zeros(
                tuple(sp["cache_shape"]), dtype=np.float32
            )
            self.state[sp["cached_positions_input_name"]] = np.full(
                tuple(sp["positions_shape"]), -1, dtype=np.int32
            )

    def run_frames(self, frame_rows: list[list[int]]) -> tuple[np.ndarray, int] | None:
        if not frame_rows:
            return None
        codes = np.asarray([frame_rows], dtype=np.int32)
        if codes.shape[-1] != self.num_quantizers:
            raise ValueError(
                f"Expected {self.num_quantizers} quantizers, got {codes.shape}"
            )
        feeds: dict[str, Any] = {
            "audio_codes": codes,
            "audio_code_lengths": np.asarray([len(frame_rows)], dtype=np.int32),
        }
        feeds.update(self.state)
        outs = self.session.run(None, feeds)
        named = dict(zip(self.out_names, outs, strict=True))
        for sp in self.tf_specs:
            self.state[sp["input_name"]] = named[sp["output_name"]]
        for sp in self.attn_specs:
            self.state[sp["offset_input_name"]] = named[sp["offset_output_name"]]
            self.state[sp["cached_keys_input_name"]] = named[sp["cached_keys_output_name"]]
            self.state[sp["cached_values_input_name"]] = named[sp["cached_values_output_name"]]
            self.state[sp["cached_positions_input_name"]] = named[
                sp["cached_positions_output_name"]
            ]
        return named["audio"], int(named["audio_lengths"].reshape(-1)[0])


def _extract_last_hidden(h: np.ndarray) -> np.ndarray:
    if h.ndim == 2:
        return h.astype(np.float32, copy=False)
    return h[:, -1, :].astype(np.float32, copy=False)


def _compute_stream_budget(emitted_samples: int, sr: int, first_emit_perf: float | None) -> int:
    if not first_emit_perf or sr <= 0:
        return 1
    lead = (emitted_samples / float(sr)) - max(0.0, time.perf_counter() - first_emit_perf)
    if lead < 0.20:
        return 1
    if lead < 0.55:
        return 2
    if lead < 1.10:
        return 4
    return 8


def _build_voice_clone_rows(
    manifest: dict[str, Any],
    prompt_codes: list[list[int]],
    text_token_ids: list[int],
) -> np.ndarray:
    cfg = manifest["tts_config"]
    rw = int(cfg["n_vq"]) + 1
    ap = int(cfg["audio_pad_token_id"])
    uslot = int(cfg["audio_user_slot_token_id"])
    prefix = [
        *manifest["prompt_templates"]["user_prompt_prefix_token_ids"],
        int(cfg["audio_start_token_id"]),
    ]
    suffix = [
        int(cfg["audio_end_token_id"]),
        *manifest["prompt_templates"]["user_prompt_after_reference_token_ids"],
        *text_token_ids,
        *manifest["prompt_templates"]["assistant_prompt_prefix_token_ids"],
        int(cfg["audio_start_token_id"]),
    ]
    rows: list[list[int]] = []
    for tok in prefix:
        row = [ap] * rw
        row[0] = int(tok)
        rows.append(row)
    for crow in prompt_codes:
        row = [ap] * rw
        row[0] = uslot
        for i in range(min(len(crow), rw - 1)):
            row[i + 1] = int(crow[i])
        rows.append(row)
    for tok in suffix:
        row = [ap] * rw
        row[0] = int(tok)
        rows.append(row)
    return np.asarray([rows], dtype=np.int32)


def _pcm_to_mono_f32(audio: np.ndarray, length: int) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    sl = audio[0, :, :length]
    if sl.shape[0] == 1:
        return np.ascontiguousarray(sl[0], dtype=np.float32)
    return np.ascontiguousarray(sl.mean(axis=0), dtype=np.float32)


def _make_ort_opts(ort: Any, threads: int, *, for_directml: bool = False) -> Any:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    if for_directml:
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return opts


class MossNanoTTSEngine:
    """Self-contained MOSS-TTS-Nano (100M ONNX FP32) streaming TTS engine."""

    engine_name = ENGINE_NAME_MOSS_NANO

    def __init__(
        self,
        *,
        runtime_dir: str | Path | None = None,
        model_dir: str | Path | None = None,
        language: str = "ZH",
        device: str = "cpu",
        fallback_to_cpu: bool = True,
        threads: int = MOSS_NANO_DEFAULT_THREADS,
        postprocess_options: Mapping[str, bool] | None = None,
        speed_multiplier: float = 1.0,
        enable_loudness_align: bool = True,
        enable_silence_guard: bool = True,
        target_rms_dbfs: float = MOSS_NANO_TARGET_RMS_DBFS,
        seed: int = MOSS_NANO_DEFAULT_SEED,
        icl_anchor_resolver: Callable[[Any], tuple[Path, dict[str, Any]] | None] | None = None,
        moss_codes_resolver: Callable[[Any, str, str], tuple[Path | None, str]] | None = None,
        moss_codes_saver: Callable[..., Any] | None = None,
        ov2_vector_resolver: Callable[[Any, str, str], tuple[Path | None, str]] | None = None,
        ov2_vector_saver: Callable[..., Any] | None = None,
        legacy_fallback: Any | None = None,
    ) -> None:
        self.runtime_dir = Path(runtime_dir) if runtime_dir else Path("./data/tts_runtime")
        self._model_dir_override = Path(model_dir) if model_dir else None
        self.language = normalize_tts_language(language, allow_legacy_jp=True)
        self.requested_device = str(device or "cpu").strip().lower() or "cpu"
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.threads = max(1, int(threads))
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.enable_loudness_align = bool(enable_loudness_align)
        self.enable_silence_guard = bool(enable_silence_guard)
        self.target_rms_dbfs = float(target_rms_dbfs)
        self.default_seed = int(seed)

        self._icl_anchor_resolver = icl_anchor_resolver
        self._moss_codes_resolver = moss_codes_resolver
        self._moss_codes_saver = moss_codes_saver
        self._ov2_vector_resolver = ov2_vector_resolver
        self._ov2_vector_saver = ov2_vector_saver
        self._legacy_fallback = legacy_fallback

        self._lock = threading.RLock()
        self._closed = False
        self._active_cancel = threading.Event()
        self._prewarm_inflight: dict[str, threading.Event] = {}
        self._prewarm_lock = threading.Lock()

        # Live synthesis sessions (STRICTLY NO codec_encode.onnx!)
        self._manifest: dict[str, Any] | None = None
        self._tts_meta: dict[str, Any] | None = None
        self._codec_meta: dict[str, Any] | None = None
        self._encoder_fp: dict[str, Any] | None = None
        self._sp: Any | None = None
        self._sessions: dict[str, Any] = {}
        self._prefill_out: list[str] = []
        self._decode_out: list[str] = []
        self._local_fixed_out: list[str] = []
        self._codec_stream: _CodecStreamingState | None = None
        self._loaded_model_dir: Path | None = None
        self._dml_worker: Any | None = None
        self._dml_active_req_id: str = ""
        self._dml_meta: dict[str, Any] = {}

        # Honest device/provider state
        self.actual_backend: str = ""
        self.actual_device: str = ""
        self.actual_device_name: str = ""
        self.used_cpu_fallback: bool = False
        self._device_warning: str = ""

        # In-session LRU memory cache: (voice_id, anchor_digest, encoder_digest) -> codes
        self._mem_codes: OrderedDict[tuple[str, str, str], np.ndarray] = OrderedDict()
        self._mem_codes_max = 16

        # Audit counters (verified in tests and reports)
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = {
            "ref_wav_reads": 0,
            "ref_wav_hashes": 0,
            "codec_encode_loads": 0,
            "codec_encode_calls": 0,
            "anchor_cache_hits": 0,
            "anchor_mem_hits": 0,
            "anchor_cache_rebuilds": 0,
            "mix_fallback_calls": 0,
            "silence_compactions": 0,
            "silence_aborts": 0,
            "dynamic_cap_hits": 0,
        }

    def get_cache_counters(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def reset_cache_counters(self) -> None:
        with self._stats_lock:
            for key in self._stats:
                self._stats[key] = 0

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + int(delta)

    # ------------------------------------------------------------------
    # Truthful capability hooks (Nano has NO native emotion/laughter/breath)
    # ------------------------------------------------------------------
    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = (voice_profile, voice_id)
        return False

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        _ = (style, voice_profile, voice_id)
        return False

    def native_paralinguistic_token_for(
        self,
        cue: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> str | None:
        _ = (cue, voice_profile, voice_id)
        return None

    # ------------------------------------------------------------------
    # Lifecycle & status
    # ------------------------------------------------------------------
    def _resolve_status(self) -> dict[str, Any]:
        return moss_nano_runtime_status(
            self.runtime_dir,
            model_dir_override=self._model_dir_override,
            verify_sha256=False,
        )

    def is_ready(self) -> bool:
        return bool(self._resolve_status()["ready"])

    def is_real_model_ready(self, voice_profile: Any | None = None) -> bool:
        """Compat readiness check matching UI preview & orchestrator contracts."""
        _ = voice_profile
        return self.is_ready()

    def status_report(self) -> dict[str, Any]:
        st = self._resolve_status()
        st["actual_backend"] = self.actual_backend
        st["actual_device"] = self.actual_device
        st["actual_device_name"] = self.actual_device_name
        st["used_cpu_fallback"] = self.used_cpu_fallback
        st["device_warning"] = self._device_warning
        st["cache_counters"] = self.get_cache_counters()
        st["codec_encode_loaded_in_live"] = "codec_encode" in self._sessions
        return st

    def runtime_status(self) -> dict[str, Any]:
        """Compat alias for ``TTSService.get_status`` and orchestrator checks."""
        return self.status_report()

    def get_status(self) -> dict[str, Any]:
        """Compat alias returning the full MOSS-TTS-Nano runtime status snapshot."""
        return self.status_report()

    def clear_prompt_cache(self) -> None:
        """Drop in-memory prompt-code LRU entries (e.g., on hot voice profile edits)."""
        with self._lock:
            self._mem_codes.clear()

    def _get_legacy_fallback(self) -> Any | None:
        if self._legacy_fallback is not None:
            return self._legacy_fallback
        if is_unsupported_jp_language(self.language):
            return None
        try:
            from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

            candidate = GptSovitsV2ProPlusEngine(
                runtime_dir=self.runtime_dir,
                tier="low",
                language=self.language,
                device="cpu",
                fallback_to_cpu=True,
                postprocess_options=self.postprocess_options,
                speed_multiplier=self.speed_multiplier,
            )
            if candidate.is_real_model_ready():
                self._legacy_fallback = candidate
                return self._legacy_fallback
            candidate.close()
        except Exception:
            pass
        return None

    def soft_cancel_inflight(self) -> None:
        self._active_cancel.set()
        if self._dml_worker is not None and self._dml_active_req_id:
            with contextlib.suppress(Exception):
                self._dml_worker.send_cancel(self._dml_active_req_id)
        if self._legacy_fallback is not None:
            with contextlib.suppress(Exception):
                self._legacy_fallback.soft_cancel_inflight()

    def close(self) -> None:
        self._closed = True
        self._active_cancel.set()
        with self._lock:
            if self._dml_worker is not None:
                with contextlib.suppress(Exception):
                    self._dml_worker.close()
                self._dml_worker = None
            self._dml_active_req_id = ""
            if self._codec_stream is not None:
                with contextlib.suppress(Exception):
                    self._codec_stream.reset()
            self._codec_stream = None
            self._sessions.clear()
            self._sp = None
            self._mem_codes.clear()
        if self._legacy_fallback is not None:
            with contextlib.suppress(Exception):
                self._legacy_fallback.close()

    # ------------------------------------------------------------------
    # Execution provider selection & session loading (strictly NO encoder)
    # ------------------------------------------------------------------
    def _select_ort_providers(self) -> tuple[list[Any], list[Any], str, str, str, bool, str]:
        """Return ``(lm_providers, codec_providers, backend, device, device_name, used_cpu_fallback, warning)``."""
        ep_info = detect_moss_nano_execution_providers(runtime_dir=self.runtime_dir)
        wants_gpu = self.requested_device in (
            "gpu",
            "cuda",
            "dml",
            "directml",
            "auto",
        ) or self.requested_device.startswith("cuda:")
        if not wants_gpu or self.requested_device == "cpu":
            return (
                ["CPUExecutionProvider"],
                ["CPUExecutionProvider"],
                "cpu",
                "cpu",
                "CPU (ONNX Runtime FP32)",
                False,
                "",
            )
        if ep_info["has_cuda"] and self.requested_device not in ("dml", "directml"):
            return (
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "cuda",
                "cuda",
                "NVIDIA CUDA (ONNX Runtime FP32)",
                False,
                "",
            )
        dml_adapter = ep_info.get("dml_adapter")
        if ep_info.get("has_directml") and isinstance(dml_adapter, Mapping):
            dev_id = int(dml_adapter.get("dxgi_device_id", 0))
            dev_desc = str(dml_adapter.get("description") or f"DXGI #{dev_id}")
            return (
                [("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
                ["CPUExecutionProvider"],
                "directml_hybrid",
                f"dml:{dev_id}",
                f"{dev_desc} (DirectML LM FP32 + Codec CPU)",
                False,
                "",
            )
        if not self.fallback_to_cpu:
            raise RuntimeError(
                "请求了 MOSS-TTS-Nano GPU 加速，但当前环境无可用 CUDAExecutionProvider / DirectML 独显。"
                + str(ep_info["gpu_note_zh"])
            )
        warn = (
            "MOSS-TTS-Nano 中档未检测到可用的 CUDA 或 DirectML 独立 GPU 后端"
            f"（当前后端：{', '.join(ep_info['providers']) or '无'}），"
            "已回退到 CPU 兼容模式运行（未冒充 GPU）。"
        )
        return (
            ["CPUExecutionProvider"],
            ["CPUExecutionProvider"],
            "cpu",
            "cpu",
            "CPU Compatibility Fallback (ONNX Runtime FP32)",
            True,
            warn,
        )

    def _ensure_meta_and_encoder_fp(
        self, model_dir: Path | None = None
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        if model_dir is None:
            st = self._resolve_status()
            if not st["ready"]:
                raise RuntimeError(str(st["reason_zh"]))
            root = Path(st["model_dir"])
        else:
            root = Path(model_dir)
        codec_dir = root / MOSS_NANO_CODEC_DIRNAME
        if (
            self._loaded_model_dir == root
            and self._codec_meta is not None
            and self._encoder_fp is not None
        ):
            return root, self._codec_meta, self._encoder_fp
        codec_meta = json.loads(
            (codec_dir / "codec_browser_onnx_meta.json").read_text(encoding="utf-8")
        )
        enc_fp = compute_moss_encoder_fingerprint(codec_dir, codec_meta)
        return root, codec_meta, enc_fp

    def _ensure_dml_worker(
        self,
        root: Path,
        dml_dir: Path,
        dml_adapter: Mapping[str, Any],
    ) -> Any:
        """Spawn or reuse the isolated zero-port DirectML subprocess."""
        if self._dml_worker is not None and self._dml_worker.is_alive():
            return self._dml_worker
        import sys

        from openvts_live.storage.runtime_paths import resolve_console_python_exe
        from openvts_live.tts.native_ipc import NativePipeClient, build_no_http_worker_env

        py_exe = resolve_console_python_exe(sys.executable)
        env = build_no_http_worker_env(dml_dir / "onnxruntime" / "capi", backend="dml")
        env["OPENVTS_MOSS_DML_DIR"] = str(dml_dir.resolve())
        cmd = [py_exe, "-s", "-m", "openvts_live.tts.moss_nano_dml_worker"]
        # Launch using a small bootstrap so the initial `load` frame carries model_dir.
        worker = NativePipeClient.__new__(NativePipeClient)
        import os
        import subprocess
        from collections import deque

        from openvts_live.tts.native_ipc import (
            DEFAULT_STDERR_TAIL_LINES,
            read_ipc_frame,
            write_ipc_frame,
        )

        worker.name = "moss-nano-dml-worker"
        worker.cmd = list(cmd)
        worker.log_path = None
        worker._in_lock = threading.Lock()
        worker._stderr_tail = deque(maxlen=DEFAULT_STDERR_TAIL_LINES)
        worker._log_fp = None
        worker._closed = False
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        worker.proc = subprocess.Popen(
            worker.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
            creationflags=creationflags,
        )
        worker._stderr_thread = threading.Thread(
            target=worker._drain_stderr, name="moss-dml-stderr", daemon=True
        )
        worker._stderr_thread.start()
        assert worker.proc.stdin is not None
        assert worker.proc.stdout is not None
        write_ipc_frame(
            worker.proc.stdin,
            worker._in_lock,
            {
                "cmd": "load",
                "model_dir": str(root.resolve()),
                "threads": int(self.threads),
                "dml_device_id": int(dml_adapter.get("dxgi_device_id", 0)),
                "dml_device_desc": str(dml_adapter.get("description") or "DXGI GPU"),
                "fallback_to_cpu": bool(self.fallback_to_cpu),
            },
        )
        ready_frame = read_ipc_frame(worker.proc.stdout)
        if ready_frame is None or ready_frame[0].get("type") != "ready":
            err_msg = ready_frame[0].get("error") if ready_frame else worker.stderr_tail()
            worker.kill()
            raise RuntimeError(f"moss-nano-dml-worker 启动失败：{err_msg}")
        worker.ready = ready_frame[0]
        self._dml_worker = worker
        self._dml_meta = dict(ready_frame[0])
        return worker

    def _ensure_live_sessions(self) -> None:
        if self._closed:
            raise RuntimeError("MOSS-TTS-Nano 引擎已关闭。")
        if self._dml_worker is not None and self._dml_worker.is_alive():
            return
        if self._sessions and self._codec_stream is not None and self._sp is not None:
            return
        st = self._resolve_status()
        if not st["ready"]:
            raise RuntimeError(str(st["reason_zh"]))
        root = Path(st["model_dir"])
        tts_dir = root / MOSS_NANO_TTS_DIRNAME
        codec_dir = root / MOSS_NANO_CODEC_DIRNAME

        ep_info = detect_moss_nano_execution_providers(runtime_dir=self.runtime_dir)
        lm_providers, codec_providers, backend, device, dev_name, used_fb, warn = (
            self._select_ort_providers()
        )
        # Prefer isolated DirectML subprocess when bundled/configured so parent CPU ORT
        # is never mutated and low <-> medium switches stay conflict-free.
        if (
            backend == "directml_hybrid"
            and ep_info.get("directml_mode") == "isolated_subprocess"
            and ep_info.get("isolated_directml_dir")
            and isinstance(ep_info.get("dml_adapter"), Mapping)
        ):
            try:
                worker = self._ensure_dml_worker(
                    root,
                    Path(str(ep_info["isolated_directml_dir"])),
                    ep_info["dml_adapter"],
                )
                codec_meta = json.loads(
                    (codec_dir / "codec_browser_onnx_meta.json").read_text(encoding="utf-8")
                )
                self._codec_meta = codec_meta
                self._encoder_fp = compute_moss_encoder_fingerprint(codec_dir, codec_meta)
                self._loaded_model_dir = root
                self.actual_backend = str(worker.ready.get("backend") or backend)
                self.actual_device = str(worker.ready.get("device") or device)
                self.actual_device_name = str(worker.ready.get("device_name") or dev_name)
                self.used_cpu_fallback = bool(worker.ready.get("used_cpu_fallback", False))
                self._device_warning = str(worker.ready.get("warning") or "")
                if self._device_warning:
                    logger.warning("%s", self._device_warning)
                return
            except Exception as exc:
                if not self.fallback_to_cpu:
                    raise
                warn = (
                    f"隔离 DirectML 子进程启动失败（{describe_exception(exc)}），"
                    "已回退到 CPU 兼容模式（未冒充 GPU）。"
                )
                logger.warning("%s", warn)
                lm_providers = ["CPUExecutionProvider"]
                codec_providers = ["CPUExecutionProvider"]
                backend, device, dev_name, used_fb = (
                    "cpu",
                    "cpu",
                    "CPU Compatibility Fallback (ONNX Runtime FP32)",
                    True,
                )

        import onnxruntime as ort
        import sentencepiece as spm
        is_dml = backend == "directml_hybrid"
        lm_opts = _make_ort_opts(ort, self.threads, for_directml=is_dml)
        codec_opts = _make_ort_opts(ort, self.threads, for_directml=False)

        manifest = json.loads((tts_dir / "browser_poc_manifest.json").read_text(encoding="utf-8"))
        tts_meta = json.loads((tts_dir / "tts_browser_onnx_meta.json").read_text(encoding="utf-8"))
        codec_meta = json.loads(
            (codec_dir / "codec_browser_onnx_meta.json").read_text(encoding="utf-8")
        )
        sp = spm.SentencePieceProcessor(model_file=str(tts_dir / "tokenizer.model"))

        def _open_lm(path: Path) -> Any:
            return ort.InferenceSession(str(path), lm_opts, providers=lm_providers)

        def _open_codec(path: Path) -> Any:
            return ort.InferenceSession(str(path), codec_opts, providers=codec_providers)

        try:
            sessions = {
                "prefill": _open_lm(tts_dir / tts_meta["files"]["prefill"]),
                "decode": _open_lm(tts_dir / tts_meta["files"]["decode_step"]),
                "local_fixed": _open_lm(tts_dir / tts_meta["files"]["local_fixed_sampled_frame"]),
                "codec_decode_step": _open_codec(codec_dir / codec_meta["files"]["decode_step"]),
            }
        except Exception as exc:
            if backend in ("cuda", "directml_hybrid") and self.fallback_to_cpu:
                ep_label = "CUDAExecutionProvider" if backend == "cuda" else "DmlExecutionProvider"
                warn = (
                    f"{ep_label} 加载失败（{describe_exception(exc)}），"
                    "已回退到 CPU 兼容模式（未冒充 GPU）。"
                )
                cpu_providers = ["CPUExecutionProvider"]
                cpu_opts = _make_ort_opts(ort, self.threads, for_directml=False)
                backend, device, dev_name, used_fb = (
                    "cpu",
                    "cpu",
                    "CPU Compatibility Fallback (ONNX Runtime FP32)",
                    True,
                )
                sessions = {
                    "prefill": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["prefill"]),
                        cpu_opts,
                        providers=cpu_providers,
                    ),
                    "decode": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["decode_step"]),
                        cpu_opts,
                        providers=cpu_providers,
                    ),
                    "local_fixed": ort.InferenceSession(
                        str(tts_dir / tts_meta["files"]["local_fixed_sampled_frame"]),
                        cpu_opts,
                        providers=cpu_providers,
                    ),
                    "codec_decode_step": ort.InferenceSession(
                        str(codec_dir / codec_meta["files"]["decode_step"]),
                        cpu_opts,
                        providers=cpu_providers,
                    ),
                }
            else:
                raise

        if "codec_encode" in sessions:
            raise AssertionError("Live MOSS session must never load codec_encode.onnx")

        self._manifest = manifest
        self._tts_meta = tts_meta
        self._codec_meta = codec_meta
        self._encoder_fp = compute_moss_encoder_fingerprint(codec_dir, codec_meta)
        self._sp = sp
        self._sessions = sessions
        self._prefill_out = [o.name for o in sessions["prefill"].get_outputs()]
        self._decode_out = [o.name for o in sessions["decode"].get_outputs()]
        self._local_fixed_out = [o.name for o in sessions["local_fixed"].get_outputs()]
        self._codec_stream = _CodecStreamingState(codec_meta, sessions["codec_decode_step"])
        self._loaded_model_dir = root
        self.actual_backend = backend
        self.actual_device = device
        self.actual_device_name = dev_name
        self.used_cpu_fallback = used_fb
        self._device_warning = warn
        if warn:
            logger.warning("%s", warn)

    # ------------------------------------------------------------------
    # Anchor prompt codes precompute & zero-read lookup
    # ------------------------------------------------------------------
    def _encode_wav_to_codes(
        self,
        wav_path: Path,
        *,
        codec_dir: Path,
        codec_meta: dict[str, Any],
        enc_fp: dict[str, Any],
        ref_text: str = "",
        watermark_status: str = "unknown",
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, bytes]:
        """Transiently load ONLY ``codec_encode.onnx``, encode WAV once, unload immediately."""
        import onnxruntime as ort

        if _is_cancelled(cancel_check):
            raise InterruptedError("MOSS prompt codes 编码已取消。")

        cfg = codec_meta["codec_config"]
        self._inc("ref_wav_reads", 1)
        self._inc("ref_wav_hashes", 1)
        wav_sha = file_sha256(wav_path)
        tensor, preproc = load_reference_audio_torchfree(
            wav_path,
            target_sr=int(cfg["sample_rate"]),
            target_channels=int(cfg["channels"]),
            resample_method=MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
        )
        if _is_cancelled(cancel_check):
            raise InterruptedError("MOSS prompt codes 编码已取消。")

        opts = _make_ort_opts(ort, self.threads)
        enc_path = codec_dir / str(codec_meta["files"]["encode"])
        self._inc("codec_encode_loads", 1)
        enc_sess = ort.InferenceSession(str(enc_path), opts, providers=["CPUExecutionProvider"])
        try:
            if _is_cancelled(cancel_check):
                raise InterruptedError("MOSS prompt codes 编码已取消。")
            self._inc("codec_encode_calls", 1)
            outs = enc_sess.run(
                None,
                {
                    "waveform": tensor,
                    "input_lengths": np.asarray([tensor.shape[-1]], dtype=np.int32),
                },
            )
            out_names = [o.name for o in enc_sess.get_outputs()]
            named = dict(zip(out_names, outs, strict=True))
            code_len = int(np.asarray(named["audio_code_lengths"]).reshape(-1)[0])
            codes = np.ascontiguousarray(named["audio_codes"][0, :code_len, :], dtype="<i4")
        finally:
            del enc_sess

        payload = serialize_moss_prompt_codes_npz(
            codes,
            encoder_fp=enc_fp,
            preprocessing=preproc,
            source_wav_sha256=wav_sha,
            ref_text_sha256=_sha256_text(ref_text) if ref_text else "",
            watermark_status=watermark_status,
        )
        return codes, payload

    def prewarm_anchor_prompt(
        self,
        voice_profile: Any,
        *,
        anchor_wav_path: Path | None = None,
        anchor_meta: Mapping[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Precompute & persist ``moss_nano_prompt_codes`` on finalization (no auto-install)."""
        st = self._resolve_status()
        if not st["encode_ready"]:
            return {
                "ok": False,
                "status": "deferred_uninstalled",
                "reason": str(st["reason_zh"]),
                "message": "MOSS-TTS-Nano 未安装，定稿编码已延后（原件与定稿已保存）。",
            }
        raw_anchor = (
            anchor_meta
            if anchor_meta is not None
            else getattr(voice_profile, "icl_anchor", None)
        )
        clean_anchor = (
            sanitize_icl_anchor_meta(raw_anchor) if isinstance(raw_anchor, Mapping) else None
        )
        if clean_anchor is None:
            return {"ok": False, "status": "no_anchor", "reason": "声线未设置有效定稿锚点。"}

        anchor_digest = compute_anchor_recipe_digest(clean_anchor, preprocess_version="v2")
        voice_id = str(getattr(voice_profile, "id", "") or "").strip()
        dedup_key = f"{voice_id}:{anchor_digest}"
        with self._prewarm_lock:
            existing_evt = self._prewarm_inflight.get(dedup_key)
            if existing_evt is not None and not existing_evt.is_set():
                return {"ok": True, "status": "dedup_inflight", "anchor_digest": anchor_digest}
            my_evt = threading.Event()
            self._prewarm_inflight[dedup_key] = my_evt

        def _cancelled() -> bool:
            return (
                (cancel_event is not None and cancel_event.is_set())
                or _is_cancelled(cancel_check)
                or self._closed
            )

        try:
            root, codec_meta, enc_fp = self._ensure_meta_and_encoder_fp(Path(st["model_dir"]))
            model_ver = moss_encoder_model_version(enc_fp["digest"])
            # Already persisted & valid -> instant hit (zero WAV read, zero encode!).
            if self._moss_codes_resolver is not None:
                hit_path, reason = self._moss_codes_resolver(voice_profile, model_ver, "v2")
                if hit_path is not None and reason == "hit":
                    raw = hit_path.read_bytes()
                    codes, _meta = parse_and_validate_moss_prompt_codes_npz(
                        raw,
                        expected_encoder_digest=enc_fp["digest"],
                        expected_num_quantizers=int(codec_meta["codec_config"]["num_quantizers"]),
                        expected_codebook_size=MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
                        expected_target_sr=int(codec_meta["codec_config"]["sample_rate"]),
                        expected_target_channels=int(codec_meta["codec_config"]["channels"]),
                        expected_resample_method=MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
                        expected_source_wav_sha256=str(clean_anchor.get("sha256") or ""),
                    )
                    self._mem_put((voice_id, anchor_digest, enc_fp["digest"]), codes)
                    self._inc("anchor_cache_hits", 1)
                    return {
                        "ok": True,
                        "status": "cache_hit",
                        "anchor_digest": anchor_digest,
                        "model_version": model_ver,
                        "codes_shape": list(codes.shape),
                    }

            if anchor_wav_path is None and self._icl_anchor_resolver is not None:
                resolved = self._icl_anchor_resolver(voice_profile)
                if isinstance(resolved, tuple):
                    anchor_wav_path = resolved[0]
                elif resolved is not None:
                    anchor_wav_path = resolved
            if anchor_wav_path is None or not Path(anchor_wav_path).is_file():
                return {"ok": False, "status": "anchor_wav_missing", "reason": "定稿 WAV 缺失。"}

            codes, payload = self._encode_wav_to_codes(
                Path(anchor_wav_path),
                codec_dir=root / MOSS_NANO_CODEC_DIRNAME,
                codec_meta=codec_meta,
                enc_fp=enc_fp,
                ref_text=str(clean_anchor.get("ref_text") or ""),
                watermark_status="ov2_nowm_or_user_finalized",
                cancel_check=_cancelled,
            )
            if _cancelled():
                return {"ok": False, "status": "cancelled", "anchor_digest": anchor_digest}

            persisted = False
            if self._moss_codes_saver is not None:
                saved = self._moss_codes_saver(
                    voice_profile,
                    payload,
                    model_ver,
                    "v2",
                    expected_anchor_digest=anchor_digest,
                )
                persisted = saved is not None
            if persisted:
                self._mem_put((voice_id, anchor_digest, enc_fp["digest"]), codes)
            self._inc("anchor_cache_rebuilds", 1)
            return {
                "ok": True,
                "status": "prewarmed" if persisted else "stale_skipped",
                "anchor_digest": anchor_digest,
                "model_version": model_ver,
                "codes_shape": list(codes.shape),
                "persisted": persisted,
            }
        except InterruptedError:
            return {"ok": False, "status": "cancelled", "anchor_digest": anchor_digest}
        except Exception as exc:
            logger.warning("MOSS anchor prewarm failed: %s", describe_exception(exc))
            return {"ok": False, "status": "error", "reason": describe_exception(exc)}
        finally:
            my_evt.set()
            with self._prewarm_lock:
                if self._prewarm_inflight.get(dedup_key) is my_evt:
                    self._prewarm_inflight.pop(dedup_key, None)

    def _mem_get(self, key: tuple[str, ...]) -> np.ndarray | None:
        arr = self._mem_codes.get(key)
        if arr is not None:
            self._mem_codes.move_to_end(key)
        return arr

    def _mem_put(self, key: tuple[str, ...], codes: np.ndarray) -> None:
        self._mem_codes[key] = np.ascontiguousarray(codes, dtype="<i4")
        self._mem_codes.move_to_end(key)
        while len(self._mem_codes) > self._mem_codes_max:
            self._mem_codes.popitem(last=False)

    def _resolve_prompt_codes(
        self,
        *,
        voice_profile: Any | None,
        voice_id: str | None,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[TTSProgressEvent], None] | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Return ``(codes_2d_int32, cache_hit)`` with ZERO WAV read/encode on hit."""
        assert self._loaded_model_dir is not None
        assert self._codec_meta is not None
        assert self._encoder_fp is not None
        enc_digest = str(self._encoder_fp["digest"])
        model_ver = moss_encoder_model_version(enc_digest)
        cfg = self._codec_meta["codec_config"]
        codec_dir = self._loaded_model_dir / MOSS_NANO_CODEC_DIRNAME

        raw_anchor = (
            getattr(voice_profile, "icl_anchor", None) if voice_profile is not None else None
        )
        clean_anchor = (
            sanitize_icl_anchor_meta(raw_anchor) if isinstance(raw_anchor, Mapping) else None
        )
        vid = str(getattr(voice_profile, "id", None) or voice_id or "").strip()

        if clean_anchor is not None:
            anchor_digest = compute_anchor_recipe_digest(clean_anchor, preprocess_version="v2")
            mem_key = (vid, anchor_digest, enc_digest)
            mem_arr = self._mem_get(mem_key)
            if mem_arr is not None:
                self._inc("anchor_mem_hits", 1)
                self._inc("anchor_cache_hits", 1)
                return mem_arr, True

            if self._moss_codes_resolver is not None and voice_profile is not None:
                hit_path, reason = self._moss_codes_resolver(voice_profile, model_ver, "v2")
                if hit_path is not None and reason == "hit":
                    try:
                        codes, _meta = parse_and_validate_moss_prompt_codes_npz(
                            hit_path.read_bytes(),
                            expected_encoder_digest=enc_digest,
                            expected_num_quantizers=int(cfg["num_quantizers"]),
                            expected_codebook_size=MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
                            expected_target_sr=int(cfg["sample_rate"]),
                            expected_target_channels=int(cfg["channels"]),
                            expected_resample_method=MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
                            expected_source_wav_sha256=str(clean_anchor.get("sha256") or ""),
                        )
                        self._mem_put(mem_key, codes)
                        self._inc("anchor_cache_hits", 1)
                        return codes, True
                    except Exception as exc:
                        logger.warning(
                            "Persisted moss_nano_prompt_codes rejected (%s); rebuilding.",
                            exc,
                        )

            # Cache miss or corrupt -> rebuild once from managed anchor WAV & persist atomically.
            anchor_wav: Path | None = None
            if self._icl_anchor_resolver is not None and voice_profile is not None:
                resolved = self._icl_anchor_resolver(voice_profile)
                if isinstance(resolved, tuple):
                    anchor_wav = resolved[0]
                elif resolved is not None:
                    anchor_wav = resolved
            if anchor_wav is None or not Path(anchor_wav).is_file():
                raise RuntimeError("定稿声线缺少可读 WAV 文件且没有可用的 prompt codes 缓存。")
            codes, payload = self._encode_wav_to_codes(
                Path(anchor_wav),
                codec_dir=codec_dir,
                codec_meta=self._codec_meta,
                enc_fp=self._encoder_fp,
                ref_text=str(clean_anchor.get("ref_text") or ""),
                watermark_status="finalized_anchor",
                cancel_check=cancel_check,
            )
            if self._moss_codes_saver is not None and voice_profile is not None:
                with contextlib.suppress(Exception):
                    self._moss_codes_saver(
                        voice_profile,
                        payload,
                        model_ver,
                        "v2",
                        expected_anchor_digest=anchor_digest,
                    )
            self._mem_put(mem_key, codes)
            self._inc("anchor_cache_rebuilds", 1)
            return codes, False

        # Non-finalized voice -> synthesize one neutral WavMark-free OV2 reference WAV once.
        # Include the full preset recipe digest (tracks, weights, order, denoise, register)
        # so editing a voice or previewing sequential drafts never reuses stale codes.
        from openvts_live.storage.voice_vectors import compute_preset_recipe_digest
        from openvts_live.tts.denoise import DENOISE_ALGO_VERSION

        recipe_digest = (
            compute_preset_recipe_digest(voice_profile, preprocess_version=DENOISE_ALGO_VERSION)
            if voice_profile is not None
            else str(voice_id or "__default__")
        )
        self._inc("mix_fallback_calls", 1)
        mix_key = (vid or "__default__", f"mix:{self.language}", enc_digest, recipe_digest)
        mem_mix = self._mem_get(mix_key)
        if mem_mix is not None:
            self._inc("anchor_mem_hits", 1)
            return mem_mix, True
        legacy = self._get_legacy_fallback()
        if legacy is None:
            raise RuntimeError("MOSS 多轨参考音色桥接需要已就绪的 GPT-SoVITS v2ProPlus 引擎。")
        ref_text = DEFAULT_REF_TEXT_EN if self.language == "EN" else DEFAULT_REF_TEXT_ZH
        if _is_cancelled(cancel_check):
            raise InterruptedError("MOSS 参考音色生成已取消。")
        event_cb = (
            (lambda ev: on_progress(coerce_progress_event(ev)))
            if on_progress is not None
            else None
        )
        ref_res = legacy.synthesize(
            ref_text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=1.0,
            cancel_check=cancel_check,
            progress_event_callback=event_cb,
        )
        if _is_cancelled(cancel_check) or bool(getattr(ref_res, "cancelled", False)):
            raise InterruptedError("MOSS 参考音色生成已取消。")
        ref_samples = np.asarray(ref_res.samples, dtype=np.float32)
        if ref_samples.size == 0:
            detail = str(getattr(ref_res, "synthesis_mode_detail", "") or "").strip()
            warns = "；".join(str(w) for w in (getattr(ref_res, "warnings", ()) or ()) if w)
            raise RuntimeError(
                f"OpenVoice V2 参考音色生成返回空音频（{detail or warns or ref_res.engine_name}）"
            )
        import tempfile

        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="openvts_moss_ref_") as td:
            tmp_wav = Path(td) / "ov2_ref.wav"
            sf.write(
                str(tmp_wav),
                np.clip(ref_samples, -1.0, 1.0),
                int(ref_res.sample_rate),
                subtype="PCM_16",
            )
            codes, _payload = self._encode_wav_to_codes(
                tmp_wav,
                codec_dir=codec_dir,
                codec_meta=self._codec_meta,
                enc_fp=self._encoder_fp,
                ref_text=ref_text,
                watermark_status="ov2_nowm_dynamic_mix",
                cancel_check=cancel_check,
            )
        self._mem_put(mix_key, codes)
        return codes, False

    # ------------------------------------------------------------------
    # Real incremental streaming synthesis
    # ------------------------------------------------------------------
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
        max_new_frames: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[TTSProgressEvent], None] | None = None,
        **extra_kwargs: Any,
    ) -> Iterator[MossNanoStreamChunk]:
        """Yield incremental mono float32 PCM chunks directly from MOSS-TTS-Nano ONNX."""
        _ = (emotion, emotion_intensity, extra_kwargs)
        clean_text = _strip_unsupported_tags(text)
        if not clean_text:
            yield MossNanoStreamChunk(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=MOSS_NANO_SAMPLE_RATE,
                chunk_index=0,
                elapsed_sec=0.0,
                is_final=True,
                engine_name=self.engine_name,
            )
            return

        self._active_cancel.clear()

        def _cancelled() -> bool:
            return self._closed or self._active_cancel.is_set() or _is_cancelled(cancel_check)

        event_cb = (
            (lambda ev: on_progress(coerce_progress_event(ev)))
            if on_progress is not None
            else None
        )

        if is_unsupported_jp_language(self.language):
            raise RuntimeError(UNSUPPORTED_JP_TTS_MESSAGE)
        if not self.is_ready():
            if _cancelled():
                return
            legacy = self._get_legacy_fallback()
            st = self._resolve_status()
            if legacy is None:
                raise RuntimeError(
                    f"MOSS-TTS-Nano 尚未就绪（{st['reason_zh']}），且没有已就绪的受支持备用引擎。"
                )
            warn = f"MOSS-TTS-Nano 尚未就绪（{st['reason_zh']}），已回退到已就绪备用引擎。"
            t0 = time.perf_counter()
            res = legacy.synthesize(
                clean_text,
                voice_profile=voice_profile,
                voice_id=voice_id,
                speed=speed,
                pitch_shift=pitch_shift,
                cancel_check=_cancelled,
                progress_event_callback=event_cb,
            )
            if _cancelled() or bool(getattr(res, "cancelled", False)):
                return
            yield MossNanoStreamChunk(
                samples=np.asarray(res.samples, dtype=np.float32),
                sample_rate=int(res.sample_rate),
                chunk_index=0,
                elapsed_sec=time.perf_counter() - t0,
                is_final=True,
                truncated=bool(res.truncated),
                engine_name=str(res.engine_name or ENGINE_NAME_FALLBACK),
                warnings=(warn, *tuple(res.warnings or ())),
                backend=str(res.backend or "legacy_ov2"),
                device=str(res.device or "cpu"),
                device_name=str(res.device_name or ""),
            )
            return

        t_start = time.perf_counter()
        eff_speed = _clamp_speed_multiplier(float(speed) * self.speed_multiplier)
        with self._lock:
            self._ensure_live_sessions()
            warnings: list[str] = []
            if self._device_warning:
                warnings.append(self._device_warning)
            if on_progress is not None:
                with contextlib.suppress(Exception):
                    on_progress(
                        TTSProgressEvent(
                            stage="synthesis",
                            message=f"MOSS-TTS-Nano ({self.actual_device_name}) 流式合成中",
                            backend=self.actual_backend,
                            device=self.actual_device,
                            device_name=self.actual_device_name,
                            requested_device=self.requested_device,
                            warning=self._device_warning,
                            elapsed_ms=0.0,
                        )
                    )

            codes_arr, _cache_hit = self._resolve_prompt_codes(
                voice_profile=voice_profile,
                voice_id=voice_id,
                cancel_check=_cancelled,
                on_progress=on_progress,
            )

            # Isolated zero-port DirectML subprocess path
            if self._dml_worker is not None and self._dml_worker.is_alive():
                import uuid

                from openvts_live.tts.native_ipc import float32_pcm_from_bytes

                req_id = uuid.uuid4().hex
                self._dml_active_req_id = req_id
                codes_i32 = np.ascontiguousarray(codes_arr, dtype="<i4")
                self._dml_worker.send(
                    {
                        "cmd": "synth_stream",
                        "req_id": req_id,
                        "text": clean_text,
                        "codes_rows": int(codes_i32.shape[0]),
                        "codes_cols": int(codes_i32.shape[1]),
                        "seed": int(self.default_seed if seed is None else seed),
                        "speed": float(eff_speed),
                        "target_rms_dbfs": float(self.target_rms_dbfs),
                        "enable_loudness_align": bool(self.enable_loudness_align),
                        "enable_silence_guard": bool(self.enable_silence_guard),
                        "max_new_frames": int(max_new_frames) if max_new_frames is not None else None,
                    },
                    codes_i32.tobytes(),
                )
                cancel_sent = False
                try:
                    while True:
                        if _cancelled() and not cancel_sent:
                            cancel_sent = True
                            self._dml_worker.send_cancel(req_id)
                        frame = self._dml_worker.read_frame()
                        if frame is None:
                            raise RuntimeError(
                                f"moss-nano-dml-worker 意外退出；stderr={self._dml_worker.stderr_tail()}"
                            )
                        hdr, payload = frame
                        if str(hdr.get("req_id") or "") not in ("", req_id):
                            continue
                        ftype = str(hdr.get("type") or "")
                        if ftype == "error":
                            raise RuntimeError(str(hdr.get("error") or "DML worker error"))
                        if ftype == "chunk":
                            if _cancelled():
                                if not cancel_sent:
                                    cancel_sent = True
                                    self._dml_worker.send_cancel(req_id)
                                continue
                            mono = float32_pcm_from_bytes(payload)
                            yield MossNanoStreamChunk(
                                samples=mono,
                                sample_rate=int(hdr.get("sample_rate") or MOSS_NANO_SAMPLE_RATE),
                                chunk_index=int(hdr.get("chunk_index") or 0),
                                elapsed_sec=float(hdr.get("elapsed_sec") or (time.perf_counter() - t_start)),
                                is_final=False,
                                engine_name=self.engine_name,
                                warnings=tuple(hdr.get("warnings") or ()),
                                backend=str(hdr.get("backend") or self.actual_backend),
                                device=str(hdr.get("device") or self.actual_device),
                                device_name=str(hdr.get("device_name") or self.actual_device_name),
                            )
                        elif ftype == "done":
                            sc = int(hdr.get("silence_compactions") or 0)
                            sa = int(hdr.get("silence_aborts") or 0)
                            dc = int(hdr.get("dynamic_cap_hits") or 0)
                            if sc:
                                self._inc("silence_compactions", sc)
                            if sa:
                                self._inc("silence_aborts", sa)
                            if dc:
                                self._inc("dynamic_cap_hits", dc)
                            if not bool(hdr.get("cancelled", False)) and not _cancelled():
                                yield MossNanoStreamChunk(
                                    samples=np.zeros(0, dtype=np.float32),
                                    sample_rate=int(hdr.get("sample_rate") or MOSS_NANO_SAMPLE_RATE),
                                    chunk_index=int(hdr.get("chunk_index") or 0),
                                    elapsed_sec=float(
                                        hdr.get("elapsed_sec") or (time.perf_counter() - t_start)
                                    ),
                                    is_final=True,
                                    truncated=bool(hdr.get("truncated", False)),
                                    engine_name=self.engine_name,
                                    warnings=tuple(hdr.get("warnings") or ()),
                                    backend=str(hdr.get("backend") or self.actual_backend),
                                    device=str(hdr.get("device") or self.actual_device),
                                    device_name=str(
                                        hdr.get("device_name") or self.actual_device_name
                                    ),
                                )
                            return
                finally:
                    self._dml_active_req_id = ""

            assert self._manifest is not None
            assert self._codec_meta is not None
            assert self._codec_stream is not None
            assert self._sp is not None

            prompt_codes = codes_arr.tolist()
            cfg = self._manifest["tts_config"]
            n_vq = int(cfg["n_vq"])
            rw = n_vq + 1
            cb_sz = int(cfg["audio_codebook_sizes"][0])
            sr = int(self._codec_meta["codec_config"]["sample_rate"])

            cap = (
                int(max_new_frames)
                if max_new_frames is not None
                else estimate_max_new_frames(clean_text)
            )
            expected_speech_frames = _estimate_expected_speech_frames(clean_text)
            text_ids = [int(i) for i in self._sp.encode(clean_text, out_type=int)]
            req_ids = _build_voice_clone_rows(self._manifest, prompt_codes, text_ids)
            attn = np.ones((1, req_ids.shape[1]), dtype=np.int32)

            p_outs = self._sessions["prefill"].run(
                None, {"input_ids": req_ids, "attention_mask": attn}
            )
            p_named = dict(zip(self._prefill_out, p_outs, strict=True))
            global_hidden = _extract_last_hidden(p_named["global_hidden"])
            pvl = int(req_ids.shape[1])
            past = {k.replace("present_", "past_"): p_named[k] for k in self._prefill_out[1:]}

            rng = np.random.default_rng(int(self.default_seed if seed is None else seed))
            prev_sets: list[set[int]] = [set() for _ in range(n_vq)]
            pending: list[list[int]] = []
            emitted_samples = 0
            first_emit_perf: float | None = None
            chunk_idx = 0
            truncated = False
            aligner = (
                _CausalLoudnessAligner(target_rms_dbfs=self.target_rms_dbfs)
                if self.enable_loudness_align
                else None
            )
            compactor = (
                _CausalSilenceCompactor(sample_rate=sr) if self.enable_silence_guard else None
            )
            speed_resampler = (
                _StreamingBandlimitedResampler(eff_speed)
                if abs(eff_speed - 1.0) > 1e-2
                else None
            )

            self._codec_stream.reset()

            def _drain(force: bool, step_idx: int) -> tuple[list[MossNanoStreamChunk], bool]:
                nonlocal emitted_samples, first_emit_perf, chunk_idx
                out_chunks: list[MossNanoStreamChunk] = []
                should_abort = False
                if not pending:
                    return out_chunks, False
                budget = _compute_stream_budget(emitted_samples, sr, first_emit_perf)
                if not force and len(pending) < budget:
                    return out_chunks, False
                n_take = len(pending) if force else min(len(pending), budget)
                chunk_frames = pending[:n_take]
                del pending[:n_take]
                res = self._codec_stream.run_frames(chunk_frames)
                if res is None:
                    return out_chunks, False
                audio, alen = res
                if alen <= 0:
                    return out_chunks, False
                mono = _pcm_to_mono_f32(audio, alen)
                if compactor is not None:
                    mono, should_abort = compactor.filter_chunk(
                        mono,
                        allow_hard_abort=(step_idx >= expected_speech_frames),
                    )
                    if should_abort:
                        self._inc("silence_aborts", 1)
                if mono.size == 0:
                    return out_chunks, should_abort
                if aligner is not None:
                    mono = aligner.process(mono)
                # Preserve caller speed multiplier continuously via band-limited sinc resampler.
                if speed_resampler is not None:
                    mono = speed_resampler.push(mono, flush=force)
                    if mono.size == 0:
                        return out_chunks, should_abort
                now = time.perf_counter()
                if first_emit_perf is None:
                    first_emit_perf = now
                emitted_samples += int(mono.size)
                w_tuple = tuple(warnings) if chunk_idx == 0 else ()
                out_chunks.append(
                    MossNanoStreamChunk(
                        samples=mono,
                        sample_rate=sr,
                        chunk_index=chunk_idx,
                        elapsed_sec=now - t_start,
                        is_final=False,
                        engine_name=self.engine_name,
                        warnings=w_tuple,
                        backend=self.actual_backend,
                        device=self.actual_device,
                        device_name=self.actual_device_name,
                    )
                )
                chunk_idx += 1
                return out_chunks, should_abort

            try:
                stopped_by_eos = False
                for step_idx in range(cap):
                    if _cancelled():
                        return
                    mask = np.zeros((1, n_vq, cb_sz), dtype=np.int32)
                    for ch, seen in enumerate(prev_sets):
                        for tid in seen:
                            if 0 <= tid < cb_sz:
                                mask[0, ch, tid] = 1
                    au = np.asarray(
                        [min(0.99999994, max(0.0, float(rng.random())))], dtype=np.float32
                    )
                    cu = np.asarray(
                        [[min(0.99999994, max(0.0, float(rng.random()))) for _ in range(n_vq)]],
                        dtype=np.float32,
                    )
                    lo = self._sessions["local_fixed"].run(
                        None,
                        {
                            "global_hidden": global_hidden.astype(np.float32, copy=False),
                            "repetition_seen_mask": mask,
                            "assistant_random_u": au,
                            "audio_random_u": cu,
                        },
                    )
                    lnamed = dict(zip(self._local_fixed_out, lo, strict=True))
                    cont = bool(int(np.asarray(lnamed["should_continue"]).reshape(-1)[0]))
                    if not cont:
                        stopped_by_eos = True
                        break
                    frame = [
                        int(v)
                        for v in np.asarray(lnamed["frame_token_ids"]).reshape(-1).tolist()
                    ]
                    for ch, tid in enumerate(frame):
                        prev_sets[ch].add(tid)

                    next_row = np.full((1, 1, rw), int(cfg["audio_pad_token_id"]), dtype=np.int32)
                    next_row[0, 0, 0] = int(cfg["audio_assistant_slot_token_id"])
                    for i, tid in enumerate(frame):
                        next_row[0, 0, i + 1] = tid
                    dfeeds = {
                        "input_ids": next_row,
                        "past_valid_lengths": np.asarray([pvl], dtype=np.int32),
                        **past,
                    }
                    do = self._sessions["decode"].run(None, dfeeds)
                    dnamed = dict(zip(self._decode_out, do, strict=True))
                    global_hidden = _extract_last_hidden(dnamed["global_hidden"])
                    pvl += 1
                    past = {k.replace("present_", "past_"): dnamed[k] for k in self._decode_out[1:]}

                    pending.append(frame)
                    ready_chunks, should_abort = _drain(False, step_idx)
                    for item in ready_chunks:
                        yield item
                    if should_abort:
                        truncated = True
                        warnings.append("检测到异常长静音尾段，已安全收尾。")
                        stopped_by_eos = True
                        break

                if not stopped_by_eos:
                    self._inc("dynamic_cap_hits", 1)
                    truncated = True
                if not _cancelled():
                    tail_chunks, _ = _drain(True, cap)
                    for item in tail_chunks:
                        yield item
                if compactor is not None and compactor.compacted_chunks > 0:
                    self._inc("silence_compactions", compactor.compacted_chunks)
                if not _cancelled():
                    yield MossNanoStreamChunk(
                        samples=np.zeros(0, dtype=np.float32),
                        sample_rate=sr,
                        chunk_index=chunk_idx,
                        elapsed_sec=time.perf_counter() - t_start,
                        is_final=True,
                        truncated=truncated,
                        engine_name=self.engine_name,
                        warnings=tuple(warnings) if chunk_idx == 0 else (),
                        backend=self.actual_backend,
                        device=self.actual_device,
                        device_name=self.actual_device_name,
                    )
            finally:
                if self._codec_stream is not None:
                    with contextlib.suppress(Exception):
                        self._codec_stream.reset()

    def synthesize_detailed(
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
        max_new_frames: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[TTSProgressEvent], None] | None = None,
        **extra_kwargs: Any,
    ) -> SynthesizedAudio:
        parts: list[np.ndarray] = []
        warnings: list[str] = []
        sr = MOSS_NANO_SAMPLE_RATE
        eng_name = self.engine_name
        truncated = False
        backend = self.actual_backend
        device = self.actual_device
        dev_name = self.actual_device_name
        for chunk in self.synthesize_stream(
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=0.0,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            seed=seed,
            max_new_frames=max_new_frames,
            cancel_check=cancel_check,
            on_progress=on_progress,
            **extra_kwargs,
        ):
            sr = int(chunk.sample_rate or sr)
            eng_name = str(chunk.engine_name or eng_name)
            backend = str(chunk.backend or backend)
            device = str(chunk.device or device)
            dev_name = str(chunk.device_name or dev_name)
            if chunk.truncated:
                truncated = True
            for w in chunk.warnings:
                if w not in warnings:
                    warnings.append(w)
            if chunk.samples.size > 0:
                parts.append(chunk.samples)
        wav = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)
        raw_wav = wav.copy()
        if wav.size > 0 and abs(float(pitch_shift)) > 1e-2:
            wav = shift_pitch_formant_preserving(wav, sr, float(pitch_shift))
        if wav.size > 0:
            wav, _pp_stats = postprocess_audio(wav, sr, self.postprocess_options)
        dur = float(wav.size) / float(sr) if sr > 0 else 0.0
        return SynthesizedAudio(
            samples=np.asarray(wav, dtype=np.float32),
            sample_rate=sr,
            duration_sec=dur,
            voice_id=str(getattr(voice_profile, "id", None) or voice_id or ""),
            text=str(text or ""),
            engine_name=eng_name,
            blend_applied=True,
            backend=backend,
            device=device,
            device_name=dev_name,
            warnings=tuple(warnings),
            truncated=truncated,
            raw_samples=raw_wav,
            raw_sample_rate=sr,
        )

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        **kwargs: Any,
    ) -> SynthesizedAudio:
        return self.synthesize_detailed(
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            **kwargs,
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
        emotion_intensity: float | None = None,
        seed: int | None = None,
        max_new_frames: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_progress: Callable[[TTSProgressEvent], None] | None = None,
        **extra_kwargs: Any,
    ) -> SynthesizedAudio:
        """Async wrapper matching ``TTSSynthesizer`` for buffered/rich-text/pitch paths."""
        return await asyncio.to_thread(
            self.synthesize_detailed,
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            seed=seed,
            max_new_frames=max_new_frames,
            cancel_check=cancel_check,
            on_progress=on_progress,
            **extra_kwargs,
        )


__all__ = [
    "ENGINE_NAME_MOSS_NANO",
    "MOSS_NANO_SAMPLE_RATE",
    "MOSS_NANO_TARGET_RMS_DBFS",
    "MossNanoStreamChunk",
    "MossNanoTTSEngine",
    "estimate_max_new_frames",
    "load_reference_audio_torchfree",
    "resample_bandlimited_multichannel",
]
