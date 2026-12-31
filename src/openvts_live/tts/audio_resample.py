"""Standalone pure-NumPy band-limited audio resampler (zero scipy/torch/engine deps).

Extracted from ``moss_nano_engine.py`` so engines like ``gpt_sovits_engine.py`` can
perform high-quality Blackman-windowed sinc resampling without importing legacy
engine modules.
"""

from __future__ import annotations

import math

import numpy as np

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


__all__ = [
    "_SINC_HALF_CROSSINGS",
    "_SINC_ROLLOFF",
    "_blackman_sinc_kernel",
    "resample_bandlimited_multichannel",
]
