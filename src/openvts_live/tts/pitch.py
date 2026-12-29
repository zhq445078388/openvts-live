"""Pure-CPU speech time-scale and formant-preserving pitch modification via WSOLA.

Uses time-domain Waveform Similarity Overlap-Add (WSOLA) with coarse-to-fine
normalized cross-correlation alignment and exact COLA Hann synthesis windows.
Compared to an unlocked STFT phase vocoder, WSOLA preserves vertical harmonic
phase coherence and crisp transient onsets, eliminating hollow/chorus
("phasiness") comb artifacts while running faster than real time on CPU.
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

MIN_PITCH_SEMITONES = -6.0
MAX_PITCH_SEMITONES = 6.0
MIN_SPEED = 0.5
MAX_SPEED = 2.0
_EPS = 1e-8
_FORMANT_PRESERVE_MIN_SEMITONES = 0.50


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
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
            np.float32, copy=False
        )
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


def _wsola_time_stretch(
    signal: np.ndarray,
    stretch_ratio: float,
    sample_rate: int,
) -> np.ndarray:
    """Time-stretch ``signal`` by ``stretch_ratio`` via coarse-to-fine WSOLA.

    Uses a 32 ms periodic Hann window with 50% overlap (exact COLA unity gain)
    and a +/-12 ms similarity search covering fundamental periods down to ~83 Hz.
    Coarse 4x-decimated search followed by +/-4 sample refinement keeps CPU
    latency low (~15-35 ms for 8 s of 24 kHz audio) while maintaining exact
    sample-level phase continuity.
    """
    x = np.asarray(signal, dtype=np.float64)
    n = int(x.size)
    target_length = max(1, int(round(n * stretch_ratio)))
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if abs(stretch_ratio - 1.0) < 1e-4 or n == target_length:
        return x.copy()

    # 32 ms even window (~768 samples at 24 kHz), 50% overlap -> exact COLA Hann sum.
    win_len = max(64, int(round(sample_rate * 0.032)))
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    max_search = max(8, int(round(sample_rate * 0.012)))

    if n < win_len + 2 * syn_hop:
        # Very short buffer: fall back cleanly to shorter window or cubic resample.
        if n < 64:
            return _resample_cubic(x, target_length)
        win_len = max(32, (n // 3) & ~1)
        syn_hop = win_len // 2
        max_search = max(4, min(max_search, syn_hop // 2))
        if n < win_len + syn_hop:
            return _resample_cubic(x, target_length)

    # Periodic Hann window: w[k] + w[k + win_len/2] == 1.0 for every k.
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len, dtype=np.float64) / win_len)
    out_buf_len = target_length + win_len + syn_hop
    out = np.zeros(out_buf_len, dtype=np.float64)
    norm = np.zeros(out_buf_len, dtype=np.float64)

    # Precompute cumulative squared energy for O(1) candidate norm evaluation.
    x_sq_csum = np.empty(n + 1, dtype=np.float64)
    x_sq_csum[0] = 0.0
    np.cumsum(x * x, out=x_sq_csum[1:])

    decim = 4 if syn_hop >= 128 else (2 if syn_hop >= 48 else 1)

    # Seed first synthesis frame at position 0.
    out[:win_len] += x[:win_len] * win
    norm[:win_len] += win
    prev_ana = 0
    out_pos = syn_hop

    while out_pos < target_length:
        ideal_ana = int(round(out_pos / stretch_ratio))
        if ideal_ana >= n - win_len:
            ideal_ana = n - win_len
        if ideal_ana < 0:
            ideal_ana = 0

        nat_pos = prev_ana + syn_hop
        if nat_pos + syn_hop <= n:
            ref = x[nat_pos : nat_pos + syn_hop]
            ref_energy = float(x_sq_csum[nat_pos + syn_hop] - x_sq_csum[nat_pos])
            s_lo = max(0, ideal_ana - max_search)
            s_hi = min(n - win_len, ideal_ana + max_search)

            if ref_energy > 1e-12 and s_hi > s_lo:
                if decim > 1 and (s_hi - s_lo) >= decim * 2:
                    # Coarse search on decimated grid.
                    ref_d = ref[::decim]
                    ref_d_len = ref_d.size
                    coarse_offsets = np.arange(s_lo, s_hi + 1, decim, dtype=np.int64)
                    # Build decimated view: shape (n_cand, ref_d_len)
                    indices = coarse_offsets[:, None] + (
                        np.arange(ref_d_len, dtype=np.int64)[None, :] * decim
                    )
                    cand_d = x[indices]
                    dots_d = cand_d @ ref_d
                    ref_d_norm = math.sqrt(float(np.dot(ref_d, ref_d))) + 1e-12
                    cand_d_norms = np.sqrt(np.sum(cand_d * cand_d, axis=1)) + 1e-12
                    best_coarse = int(
                        coarse_offsets[int(np.argmax(dots_d / (cand_d_norms * ref_d_norm)))]
                    )
                    f_lo = max(s_lo, best_coarse - decim)
                    f_hi = min(s_hi, best_coarse + decim)
                else:
                    f_lo = s_lo
                    f_hi = s_hi

                # Fine full-rate refinement around best coarse lag.
                cand_view = np.lib.stride_tricks.sliding_window_view(
                    x[f_lo : f_hi + syn_hop], syn_hop
                )
                dots = cand_view @ ref
                cand_e = x_sq_csum[f_lo + syn_hop : f_hi + syn_hop + 1] - x_sq_csum[f_lo : f_hi + 1]
                denom = np.sqrt(np.maximum(cand_e * ref_energy, 1e-24))
                best_ana = f_lo + int(np.argmax(dots / denom))
            else:
                best_ana = ideal_ana
        else:
            best_ana = ideal_ana

        frame = x[best_ana : best_ana + win_len]
        out[out_pos : out_pos + win_len] += frame * win
        norm[out_pos : out_pos + win_len] += win
        prev_ana = best_ana
        out_pos += syn_hop

        if best_ana >= n - win_len and ideal_ana >= n - win_len and out_pos >= target_length:
            break

    valid = norm > _EPS
    out[valid] /= norm[valid]
    return out[:target_length]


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
    if order >= 4:
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, 4)))
        mask[order - 4 : order] = taper
        mask[n_cep - order + 1 : n_cep - order + 5] = taper[::-1]
    return np.fft.rfft(cep * mask, n=n_cep, axis=1).real


def _apply_formant_preservation(
    reference_envelope_source: np.ndarray,
    shifted: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    strength: float = 0.55,
) -> np.ndarray:
    """Damp formant warping by gently matching the shifted signal's cepstral envelope."""
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float64)
    spec_orig = _stft(reference_envelope_source, n_fft, hop_length, window)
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

    orig_rms = np.sqrt(np.mean(mag_orig**2, axis=1, keepdims=True))
    shift_rms = np.sqrt(np.mean(mag_shift**2, axis=1, keepdims=True))
    active = (orig_rms > 1e-4) & (shift_rms > 1e-4)

    gain = np.exp(strength * (env_orig - env_shift))
    gain = np.clip(gain, 0.45, 2.2)
    gain = np.where(active, gain, 1.0)

    return _istft(spec_shift * gain, n_fft, hop_length, window, shifted.size)


def transform_speed_and_pitch(
    samples: np.ndarray,
    sample_rate: int,
    *,
    speed: float = 1.0,
    pitch_shift: float = 0.0,
) -> np.ndarray:
    """Apply speed and/or pitch modification in a single WSOLA pass.

    Combines time-scale modification (``speed``) and pitch shifting
    (``pitch_shift`` in semitones) into one WSOLA stretch followed by at most
    one cubic resample so chained prosody adjustments never cascade multiple
    time-scale transforms.

    When both ``abs(speed - 1.0) < 0.02`` and ``abs(pitch_shift) < 1e-3``,
    returns a clipped float32 copy without any DSP alteration.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = _normalize_mono_float32(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if not math.isfinite(speed):
        logger.warning(
            "Non-finite speed=%r passed to transform_speed_and_pitch; treating as 1.0",
            speed,
        )
        eff_speed = 1.0
    else:
        eff_speed = max(MIN_SPEED, min(MAX_SPEED, float(speed)))

    if not math.isfinite(pitch_shift):
        logger.warning(
            "Non-finite pitch_shift=%r passed to transform_speed_and_pitch; treating as 0.0",
            pitch_shift,
        )
        eff_pitch = 0.0
    else:
        eff_pitch = max(MIN_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, float(pitch_shift)))

    do_speed = abs(eff_speed - 1.0) >= 0.02
    do_pitch = abs(eff_pitch) >= 1e-3
    if not do_speed and not do_pitch:
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=True)

    speed_factor = eff_speed if do_speed else 1.0
    pitch_ratio = (2.0 ** (eff_pitch / 12.0)) if do_pitch else 1.0

    orig_f64 = arr.astype(np.float64, copy=False)
    final_length = max(1, int(round(orig_f64.size / speed_factor)))
    orig_peak = float(np.max(np.abs(orig_f64)))
    if orig_peak < 1e-7:
        return np.zeros(final_length, dtype=np.float32)

    # Single combined stretch factor:
    # 1) Stretch time by (pitch_ratio / speed_factor) using phase-coherent WSOLA.
    # 2) If pitching, resample to final_length (= orig / speed_factor), which scales
    #    both frequency by pitch_ratio and duration back to orig / speed_factor.
    stretch_total = pitch_ratio / speed_factor
    if abs(stretch_total - 1.0) >= 1e-3:
        stretched = _wsola_time_stretch(orig_f64, stretch_total, sample_rate)
    else:
        stretched = orig_f64.copy()

    if do_pitch:
        out = _resample_cubic(stretched, final_length)
    else:
        out = stretched[:final_length]
        if out.size < final_length:
            out = np.pad(out, (0, final_length - out.size), mode="constant")

    # Apply lightweight cepstral formant damping only for clearly audible pitch shifts
    # (>= 0.5 semitones) so subtle prosody adjustments stay 100% pure time-domain.
    n_fft = _choose_n_fft(sample_rate)
    if do_pitch and abs(eff_pitch) >= _FORMANT_PRESERVE_MIN_SEMITONES and out.size >= n_fft:
        env_ref = (
            orig_f64
            if not do_speed
            else _wsola_time_stretch(orig_f64, 1.0 / speed_factor, sample_rate)
        )
        out = _apply_formant_preservation(
            env_ref,
            out,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=n_fft // 4,
            strength=0.55,
        )

    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    out_peak = float(np.max(np.abs(out)))
    if out_peak > 1.0:
        out = out * (min(1.0, max(orig_peak, 0.95)) / out_peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def shift_pitch_formant_preserving(
    samples: np.ndarray,
    sample_rate: int,
    semitones: float,
) -> np.ndarray:
    """Shift pitch of 1D mono float32 PCM by ``semitones`` while preserving duration."""
    return transform_speed_and_pitch(
        samples,
        sample_rate,
        speed=1.0,
        pitch_shift=semitones,
    )


def time_stretch_preserving_pitch(
    samples: np.ndarray,
    sample_rate: int,
    speed: float,
) -> np.ndarray:
    """Time-stretch 1D mono float32 PCM by ``speed`` while preserving pitch."""
    return transform_speed_and_pitch(
        samples,
        sample_rate,
        speed=speed,
        pitch_shift=0.0,
    )


__all__ = [
    "MAX_PITCH_SEMITONES",
    "MAX_SPEED",
    "MIN_PITCH_SEMITONES",
    "MIN_SPEED",
    "shift_pitch_formant_preserving",
    "time_stretch_preserving_pitch",
    "transform_speed_and_pitch",
]
