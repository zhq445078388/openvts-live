"""Pure-CPU formant-preserving pitch shifting powered by NumPy STFT phase vocoder."""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

MIN_PITCH_SEMITONES = -6.0
MAX_PITCH_SEMITONES = 6.0
_EPS = 1e-8


def _choose_n_fft(sample_rate: int) -> int:
    if sample_rate <= 16000:
        return 512
    if sample_rate >= 44100:
        return 2048
    return 1024


def _normalize_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D mono or 2D audio array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    return arr


def _stft(signal: np.ndarray, n_fft: int, hop_length: int, window: np.ndarray) -> np.ndarray:
    """Compute centered real STFT frames with shape ``(num_frames, n_fft // 2 + 1)``."""
    pad = n_fft // 2
    padded = np.pad(signal, (pad, pad), mode="constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")
    remainder = (padded.size - n_fft) % hop_length
    if remainder:
        padded = np.pad(padded, (0, hop_length - remainder), mode="constant")
    num_frames = 1 + (padded.size - n_fft) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length][:num_frames]
    return np.fft.rfft(frames * window, n=n_fft, axis=1)


def _istft(
    spec: np.ndarray,
    n_fft: int,
    hop_length: int,
    window: np.ndarray,
    target_length: int,
) -> np.ndarray:
    """Reconstruct time-domain signal via weighted overlap-add."""
    num_frames = spec.shape[0]
    pad = n_fft // 2
    total_len = n_fft + (num_frames - 1) * hop_length
    out = np.zeros(total_len, dtype=np.float64)
    norm = np.zeros(total_len, dtype=np.float64)
    win_sq = window.astype(np.float64) ** 2

    frames = np.fft.irfft(spec, n=n_fft, axis=1) * window
    for idx in range(num_frames):
        start = idx * hop_length
        end = start + n_fft
        out[start:end] += frames[idx]
        norm[start:end] += win_sq

    valid = norm > _EPS
    out[valid] /= norm[valid]
    trimmed = out[pad : pad + target_length]
    if trimmed.size < target_length:
        trimmed = np.pad(trimmed, (0, target_length - trimmed.size), mode="constant")
    return trimmed


def _phase_vocoder_time_stretch(
    signal: np.ndarray,
    stretch_ratio: float,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """Time-stretch ``signal`` by ``stretch_ratio`` without altering pitch."""
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float64)
    spec = _stft(signal.astype(np.float64), n_fft, hop_length, window)
    num_in_frames, num_bins = spec.shape
    target_length = max(1, int(round(signal.size * stretch_ratio)))

    time_steps = np.arange(0.0, max(1.0, float(num_in_frames - 1)), 1.0 / stretch_ratio)
    if time_steps.size == 0:
        time_steps = np.array([0.0], dtype=np.float64)

    expected_advance = 2.0 * np.pi * hop_length * np.arange(num_bins, dtype=np.float64) / n_fft
    phase_acc = np.angle(spec[0]).copy()
    out_spec = np.empty((time_steps.size, num_bins), dtype=np.complex128)

    for out_idx, step in enumerate(time_steps):
        i0 = int(math.floor(step))
        if i0 >= num_in_frames - 1:
            i0 = num_in_frames - 1
            i1 = i0
            alpha = 0.0
        else:
            i1 = i0 + 1
            alpha = step - i0

        mag0 = np.abs(spec[i0])
        mag1 = np.abs(spec[i1])
        mag = (1.0 - alpha) * mag0 + alpha * mag1

        if out_idx == 0:
            out_spec[out_idx] = mag * np.exp(1j * phase_acc)
            continue

        if i1 != i0:
            raw_delta = np.angle(spec[i1]) - np.angle(spec[i0]) - expected_advance
            # Wrap instantaneous frequency deviation into [-pi, pi].
            wrapped_delta = (raw_delta + np.pi) % (2.0 * np.pi) - np.pi
            phase_acc += expected_advance + wrapped_delta
        else:
            phase_acc += expected_advance

        out_spec[out_idx] = mag * np.exp(1j * phase_acc)

    return _istft(out_spec, n_fft, hop_length, window, target_length)


def _resample_cubic(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Resample 1D signal to ``target_length`` using Catmull-Rom cubic interpolation."""
    src_len = signal.size
    if target_length <= 0:
        return np.zeros(0, dtype=np.float64)
    if src_len == 0:
        return np.zeros(target_length, dtype=np.float64)
    if src_len == 1:
        return np.full(target_length, float(signal[0]), dtype=np.float64)
    if src_len == target_length:
        return signal.astype(np.float64, copy=True)

    positions = np.linspace(0.0, float(src_len - 1), target_length, dtype=np.float64)
    if src_len < 4:
        return np.interp(positions, np.arange(src_len, dtype=np.float64), signal)

    idx1 = np.floor(positions).astype(np.int64)
    t = positions - idx1
    idx0 = np.clip(idx1 - 1, 0, src_len - 1)
    idx1_c = np.clip(idx1, 0, src_len - 1)
    idx2 = np.clip(idx1 + 1, 0, src_len - 1)
    idx3 = np.clip(idx1 + 2, 0, src_len - 1)

    p0 = signal[idx0]
    p1 = signal[idx1_c]
    p2 = signal[idx2]
    p3 = signal[idx3]

    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _cepstral_log_envelope(mag: np.ndarray, lifter_order: int) -> np.ndarray:
    """Estimate smooth log-magnitude spectral envelope via low-quefrency cepstrum."""
    log_mag = np.log(np.maximum(mag, 1e-6))
    cep = np.fft.irfft(log_mag, axis=1)
    n_cep = cep.shape[1]
    order = max(2, min(lifter_order, n_cep // 2 - 1))
    mask = np.zeros(n_cep, dtype=np.float64)
    mask[0] = 1.0
    mask[1:order] = 1.0
    mask[n_cep - order + 1 :] = 1.0
    # Smooth cosine taper at the upper lifter boundary to avoid ringing.
    if order >= 4:
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, 4)))
        mask[order - 4 : order] = taper
        mask[n_cep - order + 1 : n_cep - order + 5] = taper[::-1]
    return np.fft.rfft(cep * mask, n=n_cep, axis=1).real


def _apply_formant_preservation(
    original: np.ndarray,
    shifted: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    strength: float = 0.55,
) -> np.ndarray:
    """Damp formant warping by gently matching the shifted signal's cepstral envelope."""
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float64)
    spec_orig = _stft(original, n_fft, hop_length, window)
    spec_shift = _stft(shifted, n_fft, hop_length, window)
    frames = min(spec_orig.shape[0], spec_shift.shape[0])
    if frames == 0:
        return shifted

    spec_orig = spec_orig[:frames]
    spec_shift = spec_shift[:frames]
    mag_orig = np.abs(spec_orig)
    mag_shift = np.abs(spec_shift)

    # Quefrency cutoff ~ sample_rate / 900 Hz preserves formant peaks while ignoring F0 harmonics.
    lifter_order = max(12, min(48, int(round(sample_rate / 900.0))))
    env_orig = _cepstral_log_envelope(mag_orig, lifter_order)
    env_shift = _cepstral_log_envelope(mag_shift, lifter_order)

    # Only apply envelope transfer where both frames carry meaningful energy.
    orig_rms = np.sqrt(np.mean(mag_orig**2, axis=1, keepdims=True))
    shift_rms = np.sqrt(np.mean(mag_shift**2, axis=1, keepdims=True))
    active = (orig_rms > 1e-4) & (shift_rms > 1e-4)

    gain = np.exp(strength * (env_orig - env_shift))
    gain = np.clip(gain, 0.45, 2.2)
    gain = np.where(active, gain, 1.0)

    corrected = _istft(spec_shift * gain, n_fft, hop_length, window, original.size)
    return corrected


def shift_pitch_formant_preserving(
    samples: np.ndarray,
    sample_rate: int,
    semitones: float,
) -> np.ndarray:
    """Shift pitch of 1D mono float32 PCM by ``semitones`` while preserving duration.

    Uses a pure-CPU NumPy STFT phase vocoder for time-scale modification followed by
    Catmull-Rom cubic resampling and lightweight cepstral envelope damping so formants
    do not turn overly chipmunk or booming.

    Args:
        samples: 1D mono PCM array (converted to ``np.float32``).
        sample_rate: Sample rate in Hz (must be > 0).
        semitones: Pitch shift in semitones, clamped to ``[-6.0, 6.0]``.

    Returns:
        Finite ``np.float32`` mono PCM clipped to ``[-1.0, 1.0]`` with duration
        preserved within ``±2%`` of the input length.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = _normalize_mono_float32(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if not math.isfinite(semitones):
        logger.warning(
            "Non-finite semitones=%r passed to pitch shifter; returning no-op", semitones
        )
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=True)

    clamped = max(MIN_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, float(semitones)))
    if abs(clamped) < 1e-3:
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=True)

    ratio = 2.0 ** (clamped / 12.0)
    n_fft = _choose_n_fft(sample_rate)
    hop_length = n_fft // 4

    orig_f64 = arr.astype(np.float64, copy=False)
    orig_peak = float(np.max(np.abs(orig_f64)))
    if orig_peak < 1e-7:
        return np.zeros(arr.size, dtype=np.float32)

    # Very short buffers fall back to safe window-less resampling.
    if orig_f64.size < max(64, n_fft // 2):
        stretched = _resample_cubic(orig_f64, max(1, int(round(orig_f64.size * ratio))))
        shifted = _resample_cubic(stretched, orig_f64.size)
        return np.clip(np.nan_to_num(shifted, nan=0.0), -1.0, 1.0).astype(np.float32)

    if orig_f64.size < n_fft:
        n_fft = 1 << max(6, int(math.floor(math.log2(orig_f64.size))))
        hop_length = max(16, n_fft // 4)

    stretched = _phase_vocoder_time_stretch(orig_f64, ratio, n_fft, hop_length)
    shifted = _resample_cubic(stretched, orig_f64.size)

    if abs(clamped) >= 0.25 and orig_f64.size >= n_fft:
        shifted = _apply_formant_preservation(
            orig_f64,
            shifted,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            strength=0.55,
        )

    shifted = np.nan_to_num(shifted, nan=0.0, posinf=1.0, neginf=-1.0)
    out_peak = float(np.max(np.abs(shifted)))
    if out_peak > 1.0:
        shifted = shifted * (min(1.0, max(orig_peak, 0.95)) / out_peak)

    return np.clip(shifted, -1.0, 1.0).astype(np.float32, copy=False)


def time_stretch_preserving_pitch(
    samples: np.ndarray,
    sample_rate: int,
    speed: float,
) -> np.ndarray:
    """Time-stretch 1D mono float32 PCM by ``speed`` while preserving pitch.

    Args:
        samples: 1D mono PCM array (converted to ``np.float32``).
        sample_rate: Sample rate in Hz (must be > 0).
        speed: Playback speed multiplier, clamped to ``[0.5, 2.0]``. Values
            greater than 1.0 shorten duration (e.g. ``1.3`` -> ``~1/1.3``);
            values within ``±0.02`` of ``1.0`` return a clipped no-op copy.

    Returns:
        Finite ``np.float32`` mono PCM clipped to ``[-1.0, 1.0]``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = _normalize_mono_float32(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if not math.isfinite(speed):
        logger.warning(
            "Non-finite speed=%r passed to time_stretch_preserving_pitch; returning no-op",
            speed,
        )
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=True)

    clamped = max(0.5, min(2.0, float(speed)))
    if abs(clamped - 1.0) < 0.02:
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=True)

    stretch_ratio = 1.0 / clamped
    orig_f64 = arr.astype(np.float64, copy=False)
    orig_peak = float(np.max(np.abs(orig_f64)))
    if orig_peak < 1e-7:
        target_length = max(1, int(round(orig_f64.size * stretch_ratio)))
        return np.zeros(target_length, dtype=np.float32)

    n_fft = _choose_n_fft(sample_rate)
    hop_length = n_fft // 4

    if orig_f64.size < max(64, n_fft // 2):
        target_length = max(1, int(round(orig_f64.size * stretch_ratio)))
        stretched = _resample_cubic(orig_f64, target_length)
        return np.clip(np.nan_to_num(stretched, nan=0.0), -1.0, 1.0).astype(np.float32)

    if orig_f64.size < n_fft:
        n_fft = 1 << max(6, int(math.floor(math.log2(orig_f64.size))))
        hop_length = max(16, n_fft // 4)

    stretched = _phase_vocoder_time_stretch(orig_f64, stretch_ratio, n_fft, hop_length)
    stretched = np.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=-1.0)
    out_peak = float(np.max(np.abs(stretched)))
    if out_peak > 1.0:
        stretched = stretched * (min(1.0, max(orig_peak, 0.95)) / out_peak)

    return np.clip(stretched, -1.0, 1.0).astype(np.float32, copy=False)


__all__ = [
    "MAX_PITCH_SEMITONES",
    "MIN_PITCH_SEMITONES",
    "shift_pitch_formant_preserving",
    "time_stretch_preserving_pitch",
]
