"""Pure-NumPy SNR-adaptive conservative speech denoising for voice reference audio.

The implementation applies Berouti-style spectral subtraction to mono audio,
preserving input length, sample rate, and phase. It uses a centered Hann STFT
with 75% overlap-add and inspects the frame energy distribution before
filtering so:
- already-clean recordings with a quiet floor (SNR proxy >= 35 dB) bypass
  subtraction cleanly with zero metallic/underwater artifacts;
- continuous-speech recordings lacking a 20% silence tail (narrow p85-p20 gap
  with rising p20-p5 floor) switch to a 5%-quantile noise estimate with gentle
  over-subtraction and a higher spectral floor so speech formants are preserved;
- genuinely noisy recordings retain full broadband noise reduction.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

ProgressCallback = Callable[[float], None]
CancelCallback = Callable[[], bool]

DENOISE_ALGO_VERSION = "v2"

_ANALYSIS_WINDOW_SECONDS = 1024.0 / 24000.0
_NOISE_FRAME_FRACTION = 0.20
_CONTINUOUS_SPEECH_NOISE_FRACTION = 0.05
_NOISE_SMOOTH_HZ = 350.0
_OVER_SUBTRACTION = 1.7
_CONTINUOUS_SPEECH_OVER_SUBTRACTION = 1.0
_SPECTRAL_FLOOR_DB = -20.0
_CONTINUOUS_SPEECH_FLOOR_DB = -10.0
_CLEAN_BYPASS_SNR_DB = 35.0
_CLEAN_FLATNESS_BYPASS_MAX = 0.015
_MILD_TAPER_START_SNR_DB = 24.0
_CONTINUOUS_SPEECH_P85_P20_MAX_DB = 18.0
_CONTINUOUS_SPEECH_P20_P5_MIN_DB = 3.0
_GAIN_ATTACK = 0.95
_GAIN_RELEASE = 0.45
_CHUNK_FRAMES = 32
_SILENCE_PEAK = 1e-7
_EPS = 1e-20
_MIN_FFT_SIZE = 256
_MAX_FFT_SIZE = 2048
_PROGRESS_ANALYSIS_END = 0.15
_PROGRESS_NOISE_END = 0.25
_PROGRESS_FILTER_END = 0.98


class _ProgressReporter:
    """Emit monotonic progress values in the inclusive ``[0.0, 1.0]`` range."""

    def __init__(self, callback: ProgressCallback | None) -> None:
        self._callback = callback
        self._last = -1.0

    def update(self, value: float) -> None:
        if self._callback is None:
            return
        bounded = float(min(1.0, max(0.0, value)))
        if bounded > self._last:
            self._callback(bounded)
            self._last = bounded


def _raise_if_cancelled(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("Audio denoising was cancelled")


def _validate_inputs(samples: np.ndarray, sample_rate: float) -> tuple[np.ndarray, float]:
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample_rate must be a positive number") from exc
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("sample_rate must be a positive number")

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono 1D samples, got shape {audio.shape}")
    if audio.size and not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(
            audio,
            copy=True,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).astype(np.float32, copy=False)
    return audio, rate


def _choose_frame_size(sample_rate: float) -> int:
    target = sample_rate * _ANALYSIS_WINDOW_SECONDS
    exponent = int(round(math.log2(max(target, 1.0))))
    min_exponent = _MIN_FFT_SIZE.bit_length() - 1
    max_exponent = _MAX_FFT_SIZE.bit_length() - 1
    return 1 << min(max_exponent, max(min_exponent, exponent))


def _median_filter_nearest(values: np.ndarray, width: int) -> np.ndarray:
    if width % 2 == 0:
        width -= 1
    max_odd = values.size if values.size % 2 else values.size - 1
    width = min(max(1, width), max_odd)
    if width <= 1:
        return values.copy()
    half = width // 2
    padded = np.pad(values, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=-1)


def _padded_frames(signal: np.ndarray, n_fft: int, hop: int) -> tuple[np.ndarray, int, int]:
    pad = n_fft // 2
    padded = np.pad(signal, (pad, pad), mode="constant")
    remainder = (padded.size - n_fft) % hop
    if remainder:
        padded = np.pad(padded, (0, hop - remainder), mode="constant")
    n_frames = 1 + (padded.size - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
    return frames, n_frames, pad


def _select_denoise_regime(
    energies: np.ndarray,
    n_fft: int,
    *,
    frames: np.ndarray | None = None,
    window: np.ndarray | None = None,
    sample_rate: float = 24000.0,
) -> tuple[bool, float, float, float]:
    """Return ``(bypass, noise_fraction, over_subtraction, floor_db)`` from frame energy stats."""
    energy_db = 10.0 * np.log10(np.maximum(energies / float(n_fft), _EPS))
    p5 = float(np.percentile(energy_db, 5))
    p20 = float(np.percentile(energy_db, 20))
    p85 = float(np.percentile(energy_db, 85))
    snr_p5 = p85 - p5
    snr_p20 = p85 - p20
    floor_rise = p20 - p5

    if snr_p5 >= _CLEAN_BYPASS_SNR_DB:
        return True, _NOISE_FRAME_FRACTION, 0.0, _SPECTRAL_FLOOR_DB

    # Guard against completely noiseless continuous harmonic speech (no pauses
    # and no broadband noise floor): bottom-20% frames show near-zero spectral flatness.
    if frames is not None and window is not None and frames.shape[0] > 0:
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(float(sample_rate), 1.0))
        hi_mask = freqs >= 300.0
        if np.any(hi_mask):
            q20_count = min(
                frames.shape[0],
                max(2, int(math.ceil(frames.shape[0] * _NOISE_FRAME_FRACTION))),
            )
            q20_idx = (
                np.arange(frames.shape[0])
                if q20_count == frames.shape[0]
                else np.argpartition(energies, q20_count - 1)[:q20_count]
            )
            spec = np.fft.rfft(frames[q20_idx] * window, axis=1)
            hi_power = (spec.real[:, hi_mask] ** 2 + spec.imag[:, hi_mask] ** 2) + _EPS
            sfm = np.exp(np.mean(np.log(hi_power), axis=1)) / np.mean(hi_power, axis=1)
            if float(np.median(sfm)) < _CLEAN_FLATNESS_BYPASS_MAX:
                return True, _NOISE_FRAME_FRACTION, 0.0, _SPECTRAL_FLOOR_DB

    # Continuous speech without a 20% silence tail: p20 already climbs into speech,
    # while real broadband noise flattens the bottom 20% (floor_rise stays tiny).
    if (
        snr_p20 < _CONTINUOUS_SPEECH_P85_P20_MAX_DB
        and floor_rise >= _CONTINUOUS_SPEECH_P20_P5_MIN_DB
    ):
        return (
            False,
            _CONTINUOUS_SPEECH_NOISE_FRACTION,
            _CONTINUOUS_SPEECH_OVER_SUBTRACTION,
            _CONTINUOUS_SPEECH_FLOOR_DB,
        )

    # Gently taper over-subtraction on already fairly clean clips (24..35 dB SNR).
    if snr_p5 > _MILD_TAPER_START_SNR_DB:
        t = (snr_p5 - _MILD_TAPER_START_SNR_DB) / (
            _CLEAN_BYPASS_SNR_DB - _MILD_TAPER_START_SNR_DB
        )
        t = min(1.0, max(0.0, t))
        alpha = _OVER_SUBTRACTION - 0.7 * t
        floor_db = _SPECTRAL_FLOOR_DB + 6.0 * t
        return False, 0.15, alpha, floor_db

    return False, _NOISE_FRAME_FRACTION, _OVER_SUBTRACTION, _SPECTRAL_FLOOR_DB


def denoise(
    samples: np.ndarray,
    sample_rate: int,
    progress: ProgressCallback | None = None,
    cancelled: CancelCallback | None = None,
) -> np.ndarray:
    """Conservatively reduce broadband noise in mono speech audio.

    Parameters
    ----------
    samples:
        One-dimensional mono audio. The expected runtime format is a 24 kHz
        ``numpy.float32`` array, though other positive sample rates are
        supported without resampling.
    sample_rate:
        Samples per second of ``samples``.
    progress:
        Optional callback receiving monotonic processing fractions from
        ``0.0`` through ``1.0``.
    cancelled:
        Optional predicate polled between chunks. If it returns true,
        :class:`InterruptedError` is raised.

    Returns
    -------
    numpy.ndarray
        Denoised one-dimensional ``numpy.float32`` audio with the same shape
        as ``samples``.
    """
    audio, rate = _validate_inputs(samples, sample_rate)
    reporter = _ProgressReporter(progress)
    _raise_if_cancelled(cancelled)
    reporter.update(0.0)
    _raise_if_cancelled(cancelled)

    n_fft = _choose_frame_size(rate)
    if audio.size == 0:
        reporter.update(1.0)
        return audio.copy()
    if audio.size < n_fft:
        reporter.update(1.0)
        return audio.copy()
    if float(np.max(np.abs(audio))) < _SILENCE_PEAK:
        reporter.update(1.0)
        return np.zeros(audio.shape, dtype=np.float32)

    hop = n_fft // 4
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    signal = audio.astype(np.float64, copy=False)
    frames, n_frames, pad = _padded_frames(signal, n_fft, hop)

    energies = np.empty(n_frames, dtype=np.float64)
    for start in range(0, n_frames, _CHUNK_FRAMES):
        _raise_if_cancelled(cancelled)
        end = min(start + _CHUNK_FRAMES, n_frames)
        windowed = frames[start:end] * window
        energies[start:end] = np.sum(windowed * windowed, axis=1)
        reporter.update(_PROGRESS_ANALYSIS_END * end / n_frames)
        _raise_if_cancelled(cancelled)

    bypass, noise_fraction, over_subtraction, floor_db = _select_denoise_regime(
        energies,
        n_fft,
        frames=frames,
        window=window,
        sample_rate=rate,
    )
    if bypass:
        _raise_if_cancelled(cancelled)
        reporter.update(1.0)
        return np.ascontiguousarray(audio, dtype=np.float32).copy()

    noise_count = min(
        n_frames,
        max(2, int(math.ceil(n_frames * noise_fraction))),
    )
    if noise_count == n_frames:
        quiet_indices = np.arange(n_frames)
    else:
        quiet_indices = np.argpartition(energies, noise_count - 1)[:noise_count]
    quiet_indices.sort()

    n_bins = n_fft // 2 + 1
    noise_power = np.zeros(n_bins, dtype=np.float64)
    for start in range(0, noise_count, _CHUNK_FRAMES):
        _raise_if_cancelled(cancelled)
        end = min(start + _CHUNK_FRAMES, noise_count)
        chunk = frames[quiet_indices[start:end]] * window
        spectrum = np.fft.rfft(chunk, axis=1)
        noise_power += np.sum(spectrum.real**2 + spectrum.imag**2, axis=0)
        reporter.update(
            _PROGRESS_ANALYSIS_END
            + (_PROGRESS_NOISE_END - _PROGRESS_ANALYSIS_END) * end / noise_count
        )
        _raise_if_cancelled(cancelled)
    noise_power /= float(noise_count)

    smooth_width = max(3, int(round(_NOISE_SMOOTH_HZ * n_fft / rate)) | 1)
    noise_power = _median_filter_nearest(noise_power, smooth_width)

    total_length = n_fft + (n_frames - 1) * hop
    output = np.zeros(total_length, dtype=np.float64)
    normalization = np.zeros(total_length, dtype=np.float64)
    window_sq = window * window
    floor_power = 10.0 ** (floor_db / 10.0)
    previous_gain: np.ndarray | None = None

    for start in range(0, n_frames, _CHUNK_FRAMES):
        _raise_if_cancelled(cancelled)
        end = min(start + _CHUNK_FRAMES, n_frames)
        chunk_spectrum = np.fft.rfft(frames[start:end] * window, axis=1)
        chunk_power = chunk_spectrum.real**2 + chunk_spectrum.imag**2
        ratio = (over_subtraction * noise_power[None, :]) / np.maximum(chunk_power, _EPS)
        target_gain = np.sqrt(np.maximum(1.0 - ratio, floor_power))
        smoothed_gain = target_gain.copy()
        smoothed_gain[:, 1:-1] = (
            0.25 * target_gain[:, :-2] + 0.50 * target_gain[:, 1:-1] + 0.25 * target_gain[:, 2:]
        )

        chunk_gain = np.empty_like(smoothed_gain)
        for offset in range(end - start):
            target = smoothed_gain[offset]
            if previous_gain is None:
                current = target
            else:
                delta = target - previous_gain
                current = previous_gain + np.where(
                    delta >= 0.0,
                    _GAIN_ATTACK * delta,
                    _GAIN_RELEASE * delta,
                )
            chunk_gain[offset] = current
            previous_gain = current

        clean_frames = np.fft.irfft(chunk_spectrum * chunk_gain, n=n_fft, axis=1) * window
        for offset in range(end - start):
            frame_start = (start + offset) * hop
            frame_end = frame_start + n_fft
            output[frame_start:frame_end] += clean_frames[offset]
            normalization[frame_start:frame_end] += window_sq

        reporter.update(
            _PROGRESS_NOISE_END + (_PROGRESS_FILTER_END - _PROGRESS_NOISE_END) * end / n_frames
        )
        _raise_if_cancelled(cancelled)

    _raise_if_cancelled(cancelled)
    valid = normalization > 1e-12
    output[valid] /= normalization[valid]
    result = np.ascontiguousarray(output[pad : pad + audio.size], dtype=np.float32)
    _raise_if_cancelled(cancelled)
    reporter.update(1.0)
    return result


__all__ = [
    "CancelCallback",
    "DENOISE_ALGO_VERSION",
    "ProgressCallback",
    "denoise",
]
