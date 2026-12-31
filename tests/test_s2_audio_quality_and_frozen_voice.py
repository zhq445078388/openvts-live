"""S2 self-verification tests: audio quality ('混声' fix), adaptive denoise,
safe stereo downmix, frozen voice persistence, stability core, and soft-cancel.

All tests use purely synthetic fixtures (no external or user audio files).
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.tts.denoise import DENOISE_ALGO_VERSION, denoise
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
from openvts_live.tts.pitch import (
    shift_pitch_formant_preserving,
    time_stretch_preserving_pitch,
    transform_speed_and_pitch,
)
from openvts_live.tts.reference_import import (
    CACHE_FORMAT_VERSION,
    LEGACY_CACHE_FORMAT_VERSIONS,
    _resample_antialiased_mono,
    stereo_to_mono_safe,
)
from openvts_live.tts.voice_features import (
    FrozenFeatureCorruptError,
    FrozenFeatureIncompatibleError,
    FrozenFeatureMissingError,
    FrozenVoiceRef,
    compute_model_fingerprint,
    compute_recipe_digest,
    frozen_feature_path,
    gc_orphan_features,
    load_and_verify_frozen_feature,
    save_frozen_feature_atomic,
)

# ---------------------------------------------------------------------------
# Synthetic speech / acoustic measurement helpers
# ---------------------------------------------------------------------------


def _synth_voiced_speech(
    sr: int = 24000,
    duration: float = 2.0,
    f0_base: float = 215.0,
    *,
    continuous: bool = False,
    seed: int = 7,
) -> np.ndarray:
    """Harmonic glottal-like synthetic speech with formant shaping & prosody."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Realistic intonation contour (avoids artificial stationary-pitch harmonic comb in cepstrum)
    f0_inst = f0_base * (
        1.0 + 0.16 * np.sin(2.0 * np.pi * 0.9 * t) + 0.08 * np.cos(2.0 * np.pi * 2.1 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(f0_inst) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 38):
        freq = k * f0_base
        if freq >= sr * 0.45:
            break
        # Vowel-like formant envelope around 600 Hz, 1800 Hz, 3100 Hz, 4800 Hz
        g1 = math.exp(-0.5 * ((freq - 600.0) / 260.0) ** 2)
        g2 = 0.7 * math.exp(-0.5 * ((freq - 1800.0) / 420.0) ** 2)
        g3 = 0.35 * math.exp(-0.5 * ((freq - 3100.0) / 550.0) ** 2)
        g4 = 0.18 * math.exp(-0.5 * ((freq - 4800.0) / 800.0) ** 2)
        amp = (g1 + g2 + g3 + g4 + 0.05) / (k**0.55)
        sig += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    # Subtle natural vocal-tract aspiration across high frequencies (no flat -140 dB cliff)
    asp = rng.normal(0.0, 0.012, n)
    sig += np.diff(asp, prepend=asp[0])

    if continuous:
        # >94% active frames with gentle syllabic modulation (models continuous ref speech)
        env = 0.65 + 0.35 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t))
        # Tiny 12ms fade at edges only
        fade = min(int(sr * 0.012), n // 8)
        if fade > 1:
            env[:fade] *= np.linspace(0.0, 1.0, fade)
            env[-fade:] *= np.linspace(1.0, 0.0, fade)
        sig *= env
    else:
        # Syllabic bursts with natural pauses + unvoiced fricative burst + plosive transient
        env = np.zeros(n, dtype=np.float64)
        bursts = [(0.12, 0.55), (0.68, 1.18), (1.30, 1.78)]
        for s_sec, e_sec in bursts:
            i0 = min(n, int(s_sec * sr))
            i1 = min(n, int(e_sec * sr))
            if i1 <= i0:
                continue
            w = np.hanning(i1 - i0) ** 0.35
            env[i0:i1] = np.maximum(env[i0:i1], w)
        sig *= env
        # Add brief unvoiced high-freq fricative + plosive transient around 0.60s
        f0_i = int(0.57 * sr)
        f1_i = min(n, int(0.65 * sr))
        if f1_i > f0_i:
            noise = rng.normal(0.0, 0.12, f1_i - f0_i)
            # Simple high-pass difference for sibilant
            fric = np.diff(noise, prepend=noise[0])
            sig[f0_i:f1_i] += fric * np.hanning(f1_i - f0_i)
        p_i = int(1.26 * sr)
        if p_i + 120 < n:
            sig[p_i : p_i + 120] += 0.35 * np.exp(-np.arange(120) / 18.0)

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = sig / peak * 0.65
    return sig.astype(np.float32)


def _measure_cepstral_ripple(
    samples: np.ndarray,
    sr: int,
    *,
    f_lo: float = 150.0,
    f_hi: float = 7500.0,
    q_lo_ms: float = 20.0,
    q_hi_ms: float = 60.0,
) -> tuple[float, float, float]:
    """Measure peak log-spectrum cepstral ripple (amp, z_score, quefrency_ms)."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    win_len = 4096
    hop = 1024
    if x.size < win_len:
        x = np.pad(x, (0, win_len - x.size))
    win = np.hanning(win_len)
    n_frames = 1 + (x.size - win_len) // hop
    acc = None
    count = 0
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win_len]
        if float(np.sqrt(np.mean(seg * seg))) < 0.02:
            continue
        spec = np.abs(np.fft.rfft(seg * win))
        log_mag = np.log(spec + 1e-7)
        acc = log_mag if acc is None else acc + log_mag
        count += 1
    assert acc is not None and count > 0
    mean_log = acc / float(count)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.48))
    band = mean_log[mask]
    band = band - np.polyval(np.polyfit(np.arange(band.size), band, 3), np.arange(band.size))
    band = band * np.hanning(band.size)
    n_fft = 1 << int(math.ceil(math.log2(max(2048, band.size * 4))))
    cep = np.abs(np.fft.rfft(band, n=n_fft)) / float(band.size)
    df = float(freqs[1] - freqs[0])
    quef_ms = np.fft.rfftfreq(n_fft, d=df) * 1000.0
    q_mask = (quef_ms >= q_lo_ms) & (quef_ms <= q_hi_ms)
    sub = cep[q_mask]
    q_sub = quef_ms[q_mask]
    bg = cep[(quef_ms >= 15.0) & (quef_ms <= 80.0)]
    med = float(np.median(bg))
    mad = max(float(np.median(np.abs(bg - med))) * 1.4826, 1e-6)
    peak_idx = int(np.argmax(sub))
    amp = float(sub[peak_idx])
    z = (amp - med) / mad
    return amp, z, float(q_sub[peak_idx])


def _estimate_f0_autocorr(samples: np.ndarray, sr: int) -> float:
    x = np.asarray(samples, dtype=np.float64)
    mid = x[len(x) // 4 : (3 * len(x)) // 4]
    mid = mid - np.mean(mid)
    n = mid.size
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(mid, n=n_fft)
    acf = np.fft.irfft(f * np.conj(f), n=n_fft)[:n]
    lo = int(sr / 450.0)
    hi = min(n - 1, int(sr / 90.0))
    lag = lo + int(np.argmax(acf[lo:hi]))
    return float(sr) / float(lag)


def _spectral_centroid_hz(samples: np.ndarray, sr: int) -> float:
    x = np.asarray(samples, dtype=np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    denom = float(np.sum(spec)) + 1e-12
    return float(np.sum(freqs * spec) / denom)


def _sdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(ref.size, est.size)
    r = np.asarray(ref[:n], dtype=np.float64)
    e = np.asarray(est[:n], dtype=np.float64)
    err = e - r
    return 10.0 * math.log10((float(np.sum(r * r)) + 1e-12) / (float(np.sum(err * err)) + 1e-12))


def _old_unlocked_stft_stretch(samples: np.ndarray, stretch: float) -> np.ndarray:
    """Reference reproduction of the legacy unlocked STFT phase-vocoder bug."""
    n_fft = 1024
    hop = 256
    window = np.hanning(n_fft).astype(np.float64)
    x = np.asarray(samples, dtype=np.float64)
    n_frames = 1 + (x.size - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(n_frames, n_fft),
        strides=(x.strides[0] * hop, x.strides[0]),
    )
    stft = np.fft.rfft(frames * window[None, :], axis=1)
    n_out = max(2, int(round(n_frames * stretch)))
    time_steps = np.linspace(0.0, n_frames - 1.0, n_out)
    omega = 2.0 * np.pi * hop * np.arange(n_fft // 2 + 1) / float(n_fft)
    phase_acc = np.angle(stft[0]).copy()
    out_stft = np.empty((n_out, stft.shape[1]), dtype=np.complex128)
    for out_i, t in enumerate(time_steps):
        i0 = int(math.floor(t))
        i1 = min(i0 + 1, n_frames - 1)
        frac = t - i0
        mag = (1.0 - frac) * np.abs(stft[i0]) + frac * np.abs(stft[i1])
        dp = np.angle(stft[i1]) - np.angle(stft[i0]) - omega
        dp -= 2.0 * np.pi * np.round(dp / (2.0 * np.pi))
        if out_i > 0:
            phase_acc += omega + dp
        out_stft[out_i] = mag * np.exp(1j * phase_acc)
    out_len = (n_out - 1) * hop + n_fft
    out = np.zeros(out_len, dtype=np.float64)
    w_sum = np.zeros(out_len, dtype=np.float64)
    w2 = window * window
    for i in range(n_out):
        s = i * hop
        out[s : s + n_fft] += np.fft.irfft(out_stft[i], n=n_fft) * window
        w_sum[s : s + n_fft] += w2
    return (out / np.maximum(w_sum, 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Audio quality: '混声' WSOLA fix, pitch/speed accuracy, transients & RTF
# ---------------------------------------------------------------------------


def test_wsola_eliminates_phase_vocoder_chorus_ripple_and_preserves_accuracy() -> None:
    sr = 24000
    clean = _synth_voiced_speech(sr=sr, duration=2.4, f0_base=210.0, continuous=True)

    # Confirm the legacy unlocked STFT phase vocoder produces strong ~43 ms cepstral ripple
    legacy = _old_unlocked_stft_stretch(clean, 1.0 / 0.93)
    legacy_amp, legacy_z, legacy_q = _measure_cepstral_ripple(
        legacy, sr, q_lo_ms=30.0, q_hi_ms=60.0
    )
    assert legacy_z > 8.0 and 38.0 <= legacy_q <= 48.0, (
        f"Expected legacy vocoder ripple ~43 ms, got amp={legacy_amp:.4f} z={legacy_z:.2f} "
        f"q={legacy_q:.2f}ms"
    )

    # Identity at (1.0, 0.0)
    ident = transform_speed_and_pitch(clean, sr, speed=1.0, pitch_shift=0.0)
    assert ident.shape == clean.shape
    assert np.allclose(ident, clean, atol=1e-6)

    # Single & combined speed/pitch configurations including exact S1 gentle=(0.93, -0.2)
    cases = [
        (0.93, -0.2),
        (1.05, +0.7),
        (0.85, 0.0),
        (1.25, 0.0),
        (1.0, -2.0),
        (1.0, +2.0),
        (0.90, +1.5),
    ]
    # Use a steady-pitch probe for exact F0 accuracy measurement
    t_probe = np.arange(int(sr * 1.2), dtype=np.float64) / float(sr)
    steady = (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t_probe)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t_probe)
        + 0.15 * np.sin(2.0 * np.pi * 660.0 * t_probe)
    ).astype(np.float32)
    base_f0 = _estimate_f0_autocorr(steady, sr)
    for speed, pitch in cases:
        out = transform_speed_and_pitch(clean, sr, speed=speed, pitch_shift=pitch)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.0 + 1e-5

        expected_len = clean.size / speed
        len_err = abs(out.size - expected_len) / expected_len
        assert len_err <= 0.025, f"Duration error {len_err:.3%} for speed={speed}, pitch={pitch}"

        out_steady = transform_speed_and_pitch(steady, sr, speed=speed, pitch_shift=pitch)
        expected_f0 = base_f0 * (2.0 ** (pitch / 12.0))
        actual_f0 = _estimate_f0_autocorr(out_steady, sr)
        f0_err = abs(actual_f0 - expected_f0) / expected_f0
        assert f0_err <= 0.03, (
            f"F0 error {f0_err:.3%} (expected {expected_f0:.1f}Hz, got {actual_f0:.1f}Hz) "
            f"for speed={speed}, pitch={pitch}"
        )

        # Verify absence of phase-vocoder ~43 ms comb ripple in 30-60 ms band and low overall amp
        amp, z, q = _measure_cepstral_ripple(out, sr, q_lo_ms=30.0, q_hi_ms=60.0)
        assert amp < 0.015 and amp < legacy_amp * 0.45 and not (amp >= 0.010 and z >= 5.0), (
            f"Chorus ripple regression for speed={speed}, pitch={pitch}: "
            f"amp={amp:.4f} (legacy={legacy_amp:.4f}), z={z:.2f}, q={q:.2f}ms"
        )

    # Wrapper equivalence
    s_only = time_stretch_preserving_pitch(clean, sr, 0.93)
    p_only = shift_pitch_formant_preserving(clean, sr, -0.5)
    assert abs(s_only.size - clean.size / 0.93) / (clean.size / 0.93) <= 0.025
    assert abs(p_only.size - clean.size) / clean.size <= 0.025


def test_wsola_handles_silence_transients_unvoiced_tails_and_realtime_speed() -> None:
    sr = 24000
    # Silence
    silence = np.zeros(sr, dtype=np.float32)
    out_sil = transform_speed_and_pitch(silence, sr, speed=0.93, pitch_shift=-0.2)
    assert out_sil.size > 0 and float(np.max(np.abs(out_sil))) == 0.0

    # Bursty speech with silence, fricative, plosive transient, and soft tail
    bursty = _synth_voiced_speech(sr=sr, duration=3.0, f0_base=225.0, continuous=False)
    t0 = time.perf_counter()
    out = transform_speed_and_pitch(bursty, sr, speed=0.93, pitch_shift=-0.2)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / 3.0
    assert rtf < 0.15, f"WSOLA RTF too slow on CPU: {rtf:.4f} ({elapsed*1000:.1f}ms for 3s)"
    assert np.all(np.isfinite(out))
    # Preserves overall RMS energy within ±2.5 dB (no collapse of transients/tails)
    rms_in = float(np.sqrt(np.mean(bursty.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert abs(20.0 * math.log10((rms_out + 1e-9) / (rms_in + 1e-9))) <= 2.5


# ---------------------------------------------------------------------------
# 2. Adaptive denoise: clean, continuous speech, and noisy speech
# ---------------------------------------------------------------------------


def test_adaptive_denoise_preserves_clean_and_continuous_speech_while_cleaning_noise() -> None:
    sr = 24000
    assert DENOISE_ALGO_VERSION == "v2"

    # A. Clean high-SNR bursty speech -> bypasses cleanly (SDR >= 40 dB)
    clean_bursty = _synth_voiced_speech(sr=sr, duration=2.0, continuous=False)
    out_clean = denoise(clean_bursty, sr)
    assert _sdr_db(clean_bursty, out_clean) >= 40.0

    # B. Continuous clean speech (>95% active, tight p85-p20, tiny noise floor) -> no dulling
    rng = np.random.default_rng(42)
    cont = _synth_voiced_speech(sr=sr, duration=2.0, continuous=True)
    cont_clean = (cont + rng.normal(0.0, 1e-4, cont.size)).astype(np.float32)
    out_cont = denoise(cont_clean, sr)
    sdr_cont = _sdr_db(cont_clean, out_cont)
    c_in = _spectral_centroid_hz(cont_clean, sr)
    c_out = _spectral_centroid_hz(out_cont, sr)
    centroid_drift = abs(c_out - c_in) / max(c_in, 1.0)
    assert sdr_cont >= 28.0, f"Continuous clean speech over-subtracted: SDR={sdr_cont:.2f} dB"
    assert centroid_drift <= 0.10, (
        f"Continuous speech centroid shifted too much: {c_in:.1f} -> {c_out:.1f} Hz"
    )

    # C. Real noisy speech (~9 dB SNR) -> retains strong >=6 dB SNR improvement
    noise = rng.normal(0.0, 0.055, clean_bursty.size).astype(np.float32)
    noisy = np.clip(clean_bursty + noise, -1.0, 1.0).astype(np.float32)
    out_noisy = denoise(noisy, sr)
    silence_mask = np.abs(clean_bursty) < 1e-4
    speech_mask = np.abs(clean_bursty) > 0.05
    in_snr = 10.0 * math.log10(
        float(np.mean(noisy[speech_mask] ** 2)) / (float(np.mean(noisy[silence_mask] ** 2)) + 1e-12)
    )
    out_snr = 10.0 * math.log10(
        float(np.mean(out_noisy[speech_mask] ** 2))
        / (float(np.mean(out_noisy[silence_mask] ** 2)) + 1e-12)
    )
    assert out_snr - in_snr >= 6.0, (
        f"Noisy speech SNR gain too small: {in_snr:.2f} -> {out_snr:.2f} dB"
    )


# ---------------------------------------------------------------------------
# 3. Safe stereo downmix, anti-aliased resampling, and cache version bump
# ---------------------------------------------------------------------------


def test_stereo_to_mono_safe_and_antialiased_resampling_and_cache_version() -> None:
    assert CACHE_FORMAT_VERSION == "v2"
    assert "v1" in LEGACY_CACHE_FORMAT_VERSIONS

    sr = 48000
    n = sr
    rng = np.random.default_rng(123)
    mono = rng.normal(0.0, 0.25, n).astype(np.float32)

    # Delayed dual-mic stereo (0.208 ms = 10 samples at 48kHz -> notch at 2.4 kHz under L+R)
    delay = 10
    right = np.concatenate([np.zeros(delay, dtype=np.float32), mono[:-delay]]) * 0.92
    stereo_delayed = np.stack([mono, right], axis=1)

    naive = 0.5 * (stereo_delayed[:, 0] + stereo_delayed[:, 1])
    safe = stereo_to_mono_safe(stereo_delayed, sr)

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    band = (freqs >= 1500.0) & (freqs <= 6000.0)
    ref_mag = np.abs(np.fft.rfft(mono))[band] + 1e-8
    # Smooth over 200 Hz bins
    kernel = np.ones(200) / 200.0
    ref_sm = np.convolve(ref_mag, kernel, mode="valid")
    naive_sm = np.convolve(np.abs(np.fft.rfft(naive))[band] + 1e-8, kernel, mode="valid")
    safe_sm = np.convolve(np.abs(np.fft.rfft(safe))[band] + 1e-8, kernel, mode="valid")
    naive_worst_db = float(np.min(20.0 * np.log10(naive_sm / ref_sm)))
    safe_worst_db = float(np.min(20.0 * np.log10(safe_sm / ref_sm)))
    assert naive_worst_db < -10.0, "Synthetic delayed stereo did not exhibit comb notch"
    assert safe_worst_db >= -3.0, (
        f"stereo_to_mono_safe still had comb notch: {safe_worst_db:.2f} dB"
    )

    # Aligned stereo averages cleanly (SNR gain on independent mic noise)
    stereo_aligned = np.stack([mono, mono * 0.98], axis=1)
    safe_aligned = stereo_to_mono_safe(stereo_aligned, sr)
    assert np.allclose(safe_aligned, 0.5 * (mono + mono * 0.98), atol=1e-5)

    # Anti-aliased downsample 48k -> 24k suppresses 15 kHz out-of-band tone >= 40 dB
    t = np.arange(sr, dtype=np.float64) / float(sr)
    sig_48k = (
        0.4 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.4 * np.sin(2.0 * np.pi * 15000.0 * t)
    ).astype(np.float32)
    down = _resample_antialiased_mono(sig_48k, 48000, 24000)
    spec_24 = np.abs(np.fft.rfft(down * np.hanning(down.size)))
    f_24 = np.fft.rfftfreq(down.size, d=1.0 / 24000.0)
    sig_1k = float(np.max(spec_24[(f_24 >= 950) & (f_24 <= 1050)]))
    alias_9k = float(np.max(spec_24[(f_24 >= 8950) & (f_24 <= 9050)]))
    suppression_db = 20.0 * math.log10((sig_1k + 1e-12) / (alias_9k + 1e-12))
    assert suppression_db >= 40.0, f"Alias suppression too weak: {suppression_db:.1f} dB"


# ---------------------------------------------------------------------------
# 4. Frozen voice persistence, worker reuse, restart w/o originals & stability
# ---------------------------------------------------------------------------


def _write_test_wav(path: Path, freq: float = 220.0, dur: float = 0.4, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    samples = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), samples, sr, subtype="PCM_16")
    return path



def test_voice_features_atomic_dedup_corruption_fingerprint_and_gc(tmp_path: Path) -> None:
    feat_dir = tmp_path / "voices" / "_features"

    # Source-agnostic model fingerprint: two different local mirror paths with identical files match
    mirror_a = tmp_path / "mirror_a" / "qwen_base"
    mirror_b = tmp_path / "mirror_b" / "qwen_base"
    for root in (mirror_a, mirror_b):
        (root / "speech_tokenizer").mkdir(parents=True)
        (root / "config.json").write_text('{"arch": "qwen3_tts", "ver": 1}', encoding="utf-8")
        (root / "speech_tokenizer" / "config.json").write_text('{"hz": 12}', encoding="utf-8")
    fp_a = compute_model_fingerprint(mirror_a)
    fp_b = compute_model_fingerprint(mirror_b)
    assert fp_a.startswith("dir:") and fp_a == fp_b

    # Modifying model config produces a different fingerprint
    (mirror_b / "config.json").write_text('{"arch": "qwen3_tts", "ver": 2}', encoding="utf-8")
    fp_b2 = compute_model_fingerprint(mirror_b)
    assert fp_b2 != fp_a

    # Save & content-addressed dedup
    emb = np.linspace(-0.5, 0.5, 32, dtype=np.float32).reshape(1, 32)
    ref1, path1 = save_frozen_feature_atomic(
        feat_dir,
        ref_spk_embedding=emb,
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        model_fingerprint=fp_a,
        recipe_digest="abc123",
        clone_mode="x_vector_only",
    )
    ref2, path2 = save_frozen_feature_atomic(
        feat_dir,
        ref_spk_embedding=emb,
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        model_fingerprint=fp_a,
        recipe_digest="abc123",
        clone_mode="x_vector_only",
    )
    assert ref1.feature_id == ref2.feature_id
    assert path1 == path2 and path1.is_file()

    # Load & verify
    loaded = load_and_verify_frozen_feature(path1, expected_model_fingerprint=fp_a)
    assert np.array_equal(loaded["ref_spk_embedding"], emb)

    # Incompatible model fingerprint rejected
    with pytest.raises(FrozenFeatureIncompatibleError):
        load_and_verify_frozen_feature(path1, expected_model_fingerprint=fp_b2)

    # Missing file rejected
    with pytest.raises(FrozenFeatureMissingError):
        load_and_verify_frozen_feature(feat_dir / "deadbeefdeadbeef.ovts_voice.npz")

    # 1-byte corruption inside archive payload rejected (both ZIP CRC and SHA-256 protected)
    corrupt_path = tmp_path / "corrupt.ovts_voice.npz"
    raw = bytearray(path1.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    corrupt_path.write_bytes(bytes(raw))
    with pytest.raises(FrozenFeatureCorruptError):
        load_and_verify_frozen_feature(corrupt_path, expected_model_fingerprint=fp_a)

    # Orphan GC
    ref_other, path_other = save_frozen_feature_atomic(
        feat_dir,
        ref_spk_embedding=emb * 2.0,
        model_fingerprint=fp_a,
        recipe_digest="def456",
    )
    assert path_other.is_file()
    removed = gc_orphan_features(feat_dir, referenced_feature_ids=[ref1.feature_id])
    assert path_other in removed
    assert path1.is_file() and not path_other.exists()

    # Recipe digest: order-independent for blend, sensitive to weight/denoise/text
    f1 = _write_test_wav(tmp_path / "t1.wav", 200.0)
    f2 = _write_test_wav(tmp_path / "t2.wav", 320.0)
    d_ab = compute_recipe_digest(
        [{"path": str(f1), "weight": 0.6}, {"path": str(f2), "weight": 0.4}]
    )
    d_ba = compute_recipe_digest(
        [{"path": str(f2), "weight": 0.4}, {"path": str(f1), "weight": 0.6}]
    )
    d_w = compute_recipe_digest(
        [{"path": str(f1), "weight": 0.7}, {"path": str(f2), "weight": 0.3}]
    )
    d_dn = compute_recipe_digest(
        [{"path": str(f1), "weight": 0.6, "denoise": False}, {"path": str(f2), "weight": 0.4}]
    )
    assert d_ab == d_ba
    assert d_ab != d_w
    assert d_ab != d_dn


def test_p0_2_pyav_variable_length_packed_planar_stereo_and_aac_in_wav(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import wave

    from openvts_live.tts.reference_import import decode_reference_audio
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    sr = 24000
    rng = np.random.default_rng(2026)
    total = 496 + 512 + 3  # exact variable frame lengths + tiny odd tail
    mono_src = rng.normal(0.0, 0.25, total).astype(np.float32)
    delay = 8
    right_src = np.concatenate([np.zeros(delay, dtype=np.float32), mono_src[:-delay]]) * 0.90

    # 1. Real mono PCM WAV vs stereo delayed WAV detection
    mono_wav = _write_test_wav(tmp_path / "real_mono.wav", dur=0.2, sr=sr)
    assert OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(mono_wav) is True

    stereo_wav = tmp_path / "real_delayed_stereo.wav"
    sf.write(str(stereo_wav), np.stack([mono_src, right_src], axis=1), sr, subtype="PCM_16")
    assert OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(stereo_wav) is False

    # 2. Fake PyAV returning BOTH packed (1, 2*N) and planar (2, N) variable-length frames
    class _FakeAudioFrame:
        def __init__(self, arr: np.ndarray, *, is_planar: bool) -> None:
            self._arr = arr
            self.format = types.SimpleNamespace(is_planar=is_planar)
            self.layout = types.SimpleNamespace(nb_channels=2)

        def to_ndarray(self) -> np.ndarray:
            return self._arr

    slices = [(0, 496), (496, 1008), (1008, 1011)]
    for mode in ("packed", "planar"):
        frames_out: list[_FakeAudioFrame] = []
        for s0, s1 in slices:
            l_part = mono_src[s0:s1]
            r_part = right_src[s0:s1]
            if mode == "packed":
                interleaved = np.empty((s1 - s0) * 2, dtype=np.float32)
                interleaved[0::2] = l_part
                interleaved[1::2] = r_part
                frames_out.append(_FakeAudioFrame(interleaved.reshape(1, -1), is_planar=False))
            else:
                planar = np.stack([l_part, r_part], axis=0).astype(np.float32)
                frames_out.append(_FakeAudioFrame(planar, is_planar=True))

        class _FakeResampler:
            def __init__(self, format: str, layout: str, rate: int) -> None:
                assert format == "fltp"
                assert layout == "stereo"
                assert rate == 24000

            def resample(self, frame: Any) -> list[_FakeAudioFrame]:
                if frame is None:
                    return []
                return [frame]

        class _FakeContainer:
            def __init__(self, frames: list[_FakeAudioFrame] = frames_out) -> None:
                self.streams = [types.SimpleNamespace(type="audio", channels=2)]
                self._frames = frames

            def decode(self, _stream: Any) -> list[_FakeAudioFrame]:
                return list(self._frames)

            def __enter__(self) -> _FakeContainer:
                return self

            def __exit__(self, *_exc: object) -> bool:
                return False

        fake_av = types.ModuleType("av")
        fake_av.open = lambda _path, _c=_FakeContainer: _c()  # type: ignore[attr-defined]
        fake_av.audio = types.SimpleNamespace(  # type: ignore[attr-defined]
            resampler=types.SimpleNamespace(AudioResampler=_FakeResampler)
        )
        monkeypatch.setitem(sys.modules, "av", fake_av)

        # Pseudo-WAV: AAC/MP4 bytes stored with .wav filename!
        pseudo_wav = tmp_path / f"伪WAV_AAC_{mode}.wav"
        pseudo_wav.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A mp42isom")
        assert OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(pseudo_wav) is False

        # Entrypoint 2: voicemixer_engine._transcode_audio_to_wav decodes stereo cleanly
        dest_wav = tmp_path / f"out_{mode}.wav"
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav(pseudo_wav, dest_wav, target_sr=24000)
        with wave.open(str(dest_wav), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 24000
            assert wf.getnframes() == total

        # Entrypoint 3: reference_import.decode_reference_audio handles AAC-in-.wav
        ref_samples = decode_reference_audio(
            pseudo_wav, target_sr=24000, work_dir=tmp_path / f"work_{mode}"
        )
        assert ref_samples.shape == (total,)
        assert float(np.corrcoef(ref_samples, mono_src)[0, 1]) > 0.99
