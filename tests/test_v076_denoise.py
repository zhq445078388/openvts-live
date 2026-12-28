"""Isolated regressions for the v0.7.6 pure-NumPy reference denoiser."""

from __future__ import annotations

import numpy as np
import pytest

from openvts_live.tts.denoise import denoise

SAMPLE_RATE = 24000
REFERENCE_DURATION = 3.0


def _speech_like_reference(
    sample_rate: int = SAMPLE_RATE,
    duration: float = REFERENCE_DURATION,
) -> np.ndarray:
    time = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    f0 = 190.0 + 12.0 * np.sin(2.0 * np.pi * 1.7 * time) + 5.0 * np.sin(2.0 * np.pi * 3.1 * time)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    signal = np.zeros_like(time)
    for harmonic in range(1, 13):
        frequency = 190.0 * harmonic
        weight = (
            np.exp(-0.5 * ((frequency - 650.0) / 500.0) ** 2)
            + 0.5 * np.exp(-0.5 * ((frequency - 1500.0) / 700.0) ** 2)
            + 0.15 / harmonic
        )
        signal += weight * np.sin(harmonic * phase + 0.2 * harmonic) / (harmonic**0.75)

    envelope = np.zeros_like(time)
    starts = [0.08, 0.55, 1.02, 1.50, 1.98, 2.42]
    lengths = [0.34, 0.32, 0.36, 0.34, 0.38, 0.48]
    for index, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        gate = (time >= start) & (time < start + length)
        attack = np.clip((time[gate] - start) / 0.025, 0.0, 1.0)
        release = np.clip((start + length - time[gate]) / 0.035, 0.0, 1.0)
        syllable = attack * release
        modulation = 0.7 + 0.3 * np.sin(2.0 * np.pi * (4.0 + 0.3 * index) * time[gate] + index)
        envelope[gate] = syllable * modulation

    signal *= envelope
    signal /= np.sqrt(np.mean(signal * signal))
    signal *= 0.16
    return signal.astype(np.float32)


def _snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    clean = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(estimate, dtype=np.float64)
    signal_power = float(np.sum(clean * clean))
    error_power = float(np.sum((candidate - clean) ** 2))
    return float(10.0 * np.log10(signal_power / max(error_power, 1e-20)))


def _level_change_db(signal: np.ndarray, reference: np.ndarray) -> float:
    values = np.asarray(signal, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    signal_rms = float(np.sqrt(np.mean(values * values)))
    target_rms = float(np.sqrt(np.mean(target * target)))
    return float(20.0 * np.log10(max(signal_rms, 1e-20) / max(target_rms, 1e-20)))


def _estimate_f0(segment: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    values = np.asarray(segment, dtype=np.float64)
    values = values - float(np.mean(values))
    autocorrelation = np.correlate(values, values, mode="full")[values.size - 1 :]
    min_lag = int(sample_rate / 400.0)
    max_lag = min(int(sample_rate / 80.0), values.size - 2)
    lag = min_lag + int(np.argmax(autocorrelation[min_lag:max_lag]))
    shift = 0.0
    if 0 < lag < autocorrelation.size - 1:
        left = float(autocorrelation[lag - 1])
        center = float(autocorrelation[lag])
        right = float(autocorrelation[lag + 1])
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            shift = 0.5 * (left - right) / denominator
    return float(sample_rate / (lag + shift))


def test_denoise_improves_snr_preserves_level_tail_and_format() -> None:
    clean = _speech_like_reference()
    rng = np.random.default_rng(123)
    noisy = (clean + rng.normal(0.0, 0.08, clean.size).astype(np.float32)).astype(np.float32)
    original = noisy.copy()

    denoised = denoise(noisy, SAMPLE_RATE)

    assert denoised.dtype == np.float32
    assert denoised.shape == noisy.shape
    assert denoised.size == int(REFERENCE_DURATION * SAMPLE_RATE)
    assert np.all(np.isfinite(denoised))
    assert np.array_equal(noisy, original)

    input_snr = _snr_db(clean, noisy)
    output_snr = _snr_db(clean, denoised)
    assert output_snr - input_snr >= 6.0
    assert output_snr >= 12.0

    active = np.abs(clean) > 1e-4
    assert abs(_level_change_db(denoised[active], clean[active])) <= 0.75

    tail_start = int(2.78 * SAMPLE_RATE)
    tail_end = int(2.90 * SAMPLE_RATE)
    assert abs(_level_change_db(denoised[tail_start:tail_end], clean[tail_start:tail_end])) <= 1.0


def test_denoise_preserves_sustained_voiced_level_and_pitch() -> None:
    time = np.arange(2 * SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    clean = (
        0.2 * np.sin(2.0 * np.pi * 220.0 * time) + 0.08 * np.sin(2.0 * np.pi * 440.0 * time)
    ).astype(np.float32)
    rng = np.random.default_rng(234)
    noisy = (clean + rng.normal(0.0, 0.08, clean.size).astype(np.float32)).astype(np.float32)

    denoised = denoise(noisy, SAMPLE_RATE)

    assert _snr_db(clean, denoised) - _snr_db(clean, noisy) >= 6.0
    assert abs(_level_change_db(denoised, clean)) <= 0.75
    segment = slice(0, int(0.2 * SAMPLE_RATE))
    clean_f0 = _estimate_f0(clean[segment])
    denoised_f0 = _estimate_f0(denoised[segment])
    assert abs(1200.0 * np.log2(denoised_f0 / clean_f0)) <= 10.0


def test_denoise_preserves_pitch_and_short_transient() -> None:
    clean = _speech_like_reference()
    transient = np.zeros_like(clean)
    transient_start = int(1.43 * SAMPLE_RATE)
    transient_length = int(0.008 * SAMPLE_RATE)
    transient_time = np.arange(transient_length, dtype=np.float64) / SAMPLE_RATE
    transient[transient_start : transient_start + transient_length] = (
        0.6 * np.exp(-transient_time / 0.0012) * np.sin(2.0 * np.pi * 1800.0 * transient_time)
    ).astype(np.float32)
    clean_with_transient = (clean + transient).astype(np.float32)
    rng = np.random.default_rng(456)
    noisy = (clean_with_transient + rng.normal(0.0, 0.08, clean.size).astype(np.float32)).astype(
        np.float32
    )

    denoised = denoise(noisy, SAMPLE_RATE)

    voiced = slice(int(0.62 * SAMPLE_RATE), int(0.82 * SAMPLE_RATE))
    clean_f0 = _estimate_f0(clean[voiced])
    denoised_f0 = _estimate_f0(denoised[voiced])
    assert abs(1200.0 * np.log2(denoised_f0 / clean_f0)) <= 10.0

    region = slice(
        transient_start - int(0.004 * SAMPLE_RATE),
        transient_start + transient_length + int(0.004 * SAMPLE_RATE),
    )
    reference = clean_with_transient[region].astype(np.float64)
    result = denoised[region].astype(np.float64)
    assert float(np.sum(result * result) / np.sum(reference * reference)) >= 0.75
    assert float(np.max(np.abs(result)) / np.max(np.abs(reference))) >= 0.60


def test_denoise_handles_silence_short_empty_and_invalid_inputs() -> None:
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    silence_progress: list[float] = []
    silenced = denoise(silence, SAMPLE_RATE, progress=silence_progress.append)
    assert silenced.dtype == np.float32
    assert silenced.shape == silence.shape
    assert float(np.max(np.abs(silenced))) == 0.0
    assert silence_progress == [0.0, 1.0]

    short_time = np.arange(600, dtype=np.float64) / SAMPLE_RATE
    short = (0.2 * np.sin(2.0 * np.pi * 220.0 * short_time)).astype(np.float32)
    short_denoised = denoise(short, SAMPLE_RATE)
    assert short_denoised.dtype == np.float32
    assert short_denoised.shape == short.shape
    assert np.all(np.isfinite(short_denoised))
    assert np.allclose(short_denoised, short, atol=1e-7)

    empty = np.empty(0, dtype=np.float32)
    empty_denoised = denoise(empty, SAMPLE_RATE)
    assert empty_denoised.dtype == np.float32
    assert empty_denoised.shape == empty.shape

    with pytest.raises(ValueError, match="mono"):
        denoise(np.zeros((2, 100), dtype=np.float32), SAMPLE_RATE)
    with pytest.raises(ValueError, match="sample_rate"):
        denoise(np.zeros(100, dtype=np.float32), 0)


def test_denoise_progress_is_monotonic_and_scales_with_work() -> None:
    clean = _speech_like_reference()
    rng = np.random.default_rng(789)
    noisy = (clean + rng.normal(0.0, 0.06, clean.size).astype(np.float32)).astype(np.float32)
    long_updates: list[float] = []
    denoise(noisy, SAMPLE_RATE, progress=long_updates.append)

    assert long_updates[0] == 0.0
    assert long_updates[-1] == 1.0
    assert len(long_updates) >= 12
    assert all(isinstance(value, float) for value in long_updates)
    assert all(0.0 <= value <= 1.0 for value in long_updates)
    assert all(
        previous < current
        for previous, current in zip(long_updates, long_updates[1:], strict=False)
    )
    assert any(0.0 < value < 1.0 for value in long_updates)

    short_updates: list[float] = []
    denoise(
        noisy[: int(0.12 * SAMPLE_RATE)],
        SAMPLE_RATE,
        progress=short_updates.append,
    )
    assert short_updates[0] == 0.0
    assert short_updates[-1] == 1.0
    assert 2 < len(short_updates) < len(long_updates)


def test_denoise_cancellation_polls_and_raises_interrupted_error() -> None:
    clean = _speech_like_reference()
    rng = np.random.default_rng(321)
    noisy = (clean + rng.normal(0.0, 0.06, clean.size).astype(np.float32)).astype(np.float32)

    def always_cancelled() -> bool:
        return True

    with pytest.raises(InterruptedError, match="cancelled"):
        denoise(noisy, SAMPLE_RATE, cancelled=always_cancelled)

    seen: list[float] = []
    state = {"cancelled": False}

    def report(value: float) -> None:
        seen.append(value)
        if value >= 0.5:
            state["cancelled"] = True

    def is_cancelled() -> bool:
        return state["cancelled"]

    with pytest.raises(InterruptedError, match="cancelled"):
        denoise(noisy, SAMPLE_RATE, progress=report, cancelled=is_cancelled)
    assert seen
    assert seen[-1] < 1.0
    assert all(0.0 <= value <= 1.0 for value in seen)
