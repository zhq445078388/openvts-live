"""Pure-CPU NumPy speech articulation styles (normal / tongue_out / cheek_puff)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

SpeechStyle = Literal["normal", "tongue_out", "cheek_puff"]


@dataclass(frozen=True, slots=True)
class SpeechStyleInfo:
    """User-facing metadata for one speech articulation style."""

    id: SpeechStyle
    label: str
    description: str


SPEECH_STYLES: tuple[SpeechStyleInfo, ...] = (
    SpeechStyleInfo(
        id="normal",
        label="正常",
        description="自然清晰的原声。",
    ),
    SpeechStyleInfo(
        id="tongue_out",
        label="吐舌含糊",
        description="吐着舌头说话：齿音变柔、略带漏风含糊，元音依然明亮清晰。",
    ),
    SpeechStyleInfo(
        id="cheek_puff",
        label="鼓腮闷声",
        description="鼓着嘴说话：高频被闷住，低中频共鸣更暖，带一点唔唔的闷声感。",
    ),
)

SPEECH_STYLE_IDS: tuple[SpeechStyle, ...] = tuple(info.id for info in SPEECH_STYLES)

_EPS = 1e-9
_AIR_NOISE_SEED = 20261222
_PEAK_LIMIT = 0.98


def normalize_speech_style(style: str | None) -> SpeechStyle:
    """Validate and normalize a speech style name to its canonical literal."""
    if style is None or style == "":
        return "normal"
    for candidate in SPEECH_STYLE_IDS:
        if style == candidate:
            return candidate
    supported = ", ".join(SPEECH_STYLE_IDS)
    raise ValueError(f"Unknown speech_style {style!r}; expected one of: {supported}")


def _smoothstep(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _as_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D mono or 2D audio array, got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    return arr


def _next_fft_length(length: int, sample_rate: int) -> int:
    target = max(length + max(256, int(0.05 * sample_rate)), 64)
    return 1 << max(6, int(math.ceil(math.log2(target))))


def _smooth_center(signal: np.ndarray, window_len: int) -> np.ndarray:
    """Symmetric Hann moving average without shifting the signal."""
    if signal.size == 0 or window_len <= 1:
        return signal.copy()
    if window_len % 2 == 0:
        window_len += 1
    max_window = signal.size if signal.size % 2 == 1 else max(1, signal.size - 1)
    window_len = min(window_len, max_window)
    if window_len <= 1:
        return signal.copy()
    kernel = np.hanning(window_len).astype(np.float64)
    total = float(kernel.sum())
    if total <= _EPS:
        return signal.copy()
    kernel /= total
    pad = window_len // 2
    padded = np.pad(signal.astype(np.float64), (pad, pad), mode="reflect")
    return np.convolve(padded, kernel, mode="valid")[: signal.size]


def _finalize(signal: np.ndarray, *, peak_limit: float = _PEAK_LIMIT) -> np.ndarray:
    cleaned = np.nan_to_num(signal, nan=0.0, posinf=peak_limit, neginf=-peak_limit)
    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if peak > peak_limit:
        cleaned = cleaned * (peak_limit / peak)
    return np.clip(cleaned, -1.0, 1.0).astype(np.float32, copy=False)


def _apply_edge_fade(signal: np.ndarray, sample_rate: int, fade_ms: float = 6.0) -> np.ndarray:
    """Apply a tiny anti-click fade at both ends of styled audio."""
    fade_samples = min(signal.size // 2, int(round(sample_rate * fade_ms / 1000.0)))
    if fade_samples <= 1:
        return signal
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)
    faded = signal.copy()
    faded[:fade_samples] *= ramp
    faded[-fade_samples:] *= ramp[::-1]
    return faded


def _tongue_out_gain(freqs: np.ndarray) -> np.ndarray:
    """Sibilant-softening curve that keeps vowels (< 2 kHz) bright."""
    octave = np.log2(np.maximum(freqs, 1.0) / 3200.0)
    shelf = 1.0 - 0.30 * _smoothstep(octave / 1.35)
    dip_oct = np.log2(np.maximum(freqs, 1.0) / 4200.0)
    notch = 1.0 - 0.55 * np.exp(-0.5 * (dip_oct / 0.36) ** 2)
    hf_guard = 1.0 / np.sqrt(1.0 + (freqs / 7800.0) ** 6)
    return shelf * notch * hf_guard


def _cheek_puff_gain(freqs: np.ndarray) -> np.ndarray:
    """Steep 4th-order low-pass plus warm 260–550 Hz cavity resonance."""
    ratio = np.maximum(freqs, 0.0) / 1050.0
    lowpass = 1.0 / np.sqrt(1.0 + ratio**8)
    cavity_oct = np.log2(np.maximum(freqs, 1.0) / 390.0)
    cavity = np.exp(-0.5 * (cavity_oct / 0.42) ** 2)
    resonance = 1.0 + 0.62 * cavity
    return lowpass * resonance


def _bandpass_noise(
    length: int,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    white = rng.standard_normal(length)
    n_fft = 1 << max(6, int(math.ceil(math.log2(max(length, 64) * 2))))
    spec = np.fft.rfft(white, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    lo_edge = low_hz * 0.85
    hi_edge = min(high_hz * 1.12, sample_rate * 0.48)
    low_ramp = _smoothstep((freqs - lo_edge) / max(1.0, low_hz - lo_edge))
    high_ramp = 1.0 - _smoothstep((freqs - high_hz) / max(1.0, hi_edge - high_hz))
    noise = np.fft.irfft(spec * low_ramp * high_ramp, n=n_fft)[:length]
    rms = math.sqrt(float(np.mean(noise**2))) if noise.size else 0.0
    if rms > _EPS:
        noise /= rms
    return noise


def _damp_envelope(
    signal: np.ndarray,
    sample_rate: int,
    *,
    env_window_sec: float,
    smooth_window_sec: float,
    min_ratio: float,
    max_ratio: float,
) -> np.ndarray:
    """Soften transient attack/decay by reshaping only the amplitude envelope."""
    env_win = max(3, int(round(sample_rate * env_window_sec)) | 1)
    envelope = np.sqrt(np.maximum(_smooth_center(signal * signal, env_win), 0.0))
    smooth_win = max(3, int(round(sample_rate * smooth_window_sec)) | 1)
    smooth_envelope = np.maximum(_smooth_center(envelope, smooth_win), 0.0)
    ratio = np.clip(smooth_envelope / np.maximum(envelope, 1e-6), min_ratio, max_ratio)
    return signal * ratio


def _apply_tongue_out(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    length = signal.size
    input_rms = float(np.sqrt(np.mean(signal**2)))
    n_fft = _next_fft_length(length, sample_rate)
    spec = np.fft.rfft(signal, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # Split around 2.2–2.6 kHz: vowel band passes through untouched while the
    # sibilant band gets a gentle tilt/dip and subtle consonant-onset smear.
    high_mask = _smoothstep((freqs - 2200.0) / 400.0)
    low_band = np.fft.irfft(spec * (1.0 - high_mask), n=n_fft)[:length]
    gain = _tongue_out_gain(freqs)
    high_band = np.fft.irfft(spec * gain * high_mask, n=n_fft)[:length]
    high_band = _damp_envelope(
        high_band,
        sample_rate,
        env_window_sec=0.018,
        smooth_window_sec=0.012,
        min_ratio=0.2,
        max_ratio=1.6,
    )

    # Envelope-gated soft airy lisp noise on energetic sibilant frames only.
    raw_high = np.fft.irfft(spec * high_mask, n=n_fft)[:length]
    env_win = max(3, int(round(sample_rate * 0.020)) | 1)
    envelope = np.sqrt(np.maximum(_smooth_center(raw_high * raw_high, env_win), 0.0))
    env_max = float(np.max(envelope))
    gate = np.zeros_like(envelope)
    if env_max > _EPS:
        gate = _smoothstep((envelope / env_max - 0.18) / 0.35)
        gate = _smooth_center(gate, max(3, int(round(sample_rate * 0.015)) | 1))
    rng = np.random.default_rng(_AIR_NOISE_SEED + length)
    air = _bandpass_noise(length, sample_rate, 3200.0, 6800.0, rng) * gate
    air *= 0.055 * input_rms

    styled = low_band + high_band + air
    styled_rms = float(np.sqrt(np.mean(styled**2)))
    if input_rms > _EPS and styled_rms > _EPS:
        styled *= input_rms / styled_rms
    return _finalize(_apply_edge_fade(styled, sample_rate))


def _apply_cheek_puff(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    length = signal.size
    n_fft = _next_fft_length(length, sample_rate)
    spec = np.fft.rfft(signal, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    filtered = np.fft.irfft(spec * _cheek_puff_gain(freqs), n=n_fft)[:length]

    # Soften attack transients so plosives become gentle muffled "唔唔" pulses.
    softened = _damp_envelope(
        filtered,
        sample_rate,
        env_window_sec=0.020,
        smooth_window_sec=0.018,
        min_ratio=0.18,
        max_ratio=1.5,
    )
    return _finalize(_apply_edge_fade(softened * 0.82, sample_rate))


def apply_speech_style(
    samples: np.ndarray,
    sample_rate: int,
    style: SpeechStyle | str = "normal",
) -> np.ndarray:
    """Apply a pure-CPU articulation style to mono PCM audio.

    "normal" is a bit-identical pass-through; "tongue_out" softly attenuates
    the sibilant band with a subtle airy lisp while keeping vowels bright;
    "cheek_puff" applies a steep closed-cavity low-pass, warm 260–550 Hz
    resonance, softened attacks, and slight volume reduction.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    resolved = normalize_speech_style(style)

    if resolved == "normal":
        raw = np.asarray(samples)
        if raw.ndim == 1:
            return raw.copy()
        return _as_mono_float32(raw).copy()

    arr = _as_mono_float32(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if float(np.max(np.abs(arr))) < 1e-7:
        return np.zeros(arr.size, dtype=np.float32)

    signal = arr.astype(np.float64, copy=True)
    if resolved == "tongue_out":
        return _apply_tongue_out(signal, sample_rate)
    return _apply_cheek_puff(signal, sample_rate)


__all__ = [
    "SPEECH_STYLES",
    "SPEECH_STYLE_IDS",
    "SpeechStyle",
    "SpeechStyleInfo",
    "apply_speech_style",
    "normalize_speech_style",
]
