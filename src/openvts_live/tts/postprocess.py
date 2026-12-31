"""Pure-NumPy 5-stage output post-processing for synthesized speech.

Zero SciPy dependency. Stages run in this exact order:

1. ``trim_silence`` — remove leading/trailing low-energy regions (AC RMS)
2. ``dc_offset``    — subtract the mean sample value (removes DC bias)
3. ``fade``         — 20 ms linear fade-in / fade-out to avoid clicks
4. ``normalize``    — linear gain to a target RMS level (-20 dBFS, max +20 dB)
5. ``limiter``      — 5 ms look-ahead peak limiter with a -1 dBFS ceiling

Trimming runs before DC removal so the offset is estimated on the actual
speech region rather than digital silence.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np

STAGE_ORDER: tuple[str, ...] = (
    "trim_silence",
    "dc_offset",
    "fade",
    "normalize",
    "limiter",
)
DEFAULT_POSTPROCESS_OPTIONS: dict[str, bool] = {name: True for name in STAGE_ORDER}

TARGET_RMS_DBFS = -20.0
TRIM_FRAME_MS = 20.0
TRIM_HOP_MS = 10.0
TRIM_PAD_MS = 50.0
TRIM_RELATIVE_THRESHOLD = 0.01  # -40 dB relative to the loudest frame
TRIM_ABS_FLOOR = 1e-6
FADE_MS = 20.0
PEAK_CEILING_DBFS = -1.0
LIMITER_LOOKAHEAD_MS = 5.0


def normalize_postprocess_options(options: Mapping[str, Any] | None = None) -> dict[str, bool]:
    """Return a complete 5-stage bool map; missing keys default to ``True``."""
    if options is None:
        return dict(DEFAULT_POSTPROCESS_OPTIONS)
    unknown = sorted(set(options.keys()) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"Unknown postprocess option(s): {', '.join(unknown)}")
    return {name: bool(options.get(name, True)) for name in STAGE_ORDER}


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def _stats(audio: np.ndarray) -> dict[str, float]:
    if audio.size == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0}
    flat = np.asarray(audio, dtype=np.float32).ravel()
    # Single-pass float64 accumulation via dot product avoids allocating a full float64 copy.
    rms = float(np.sqrt(float(np.dot(flat, flat)) / float(flat.size))) if flat.size else 0.0
    peak = float(np.max(np.abs(flat)))
    return {"rms_dbfs": round(_db(rms), 2), "peak_dbfs": round(_db(peak), 2)}


def _minimum_filter1d_nearest(arr: np.ndarray, size: int) -> np.ndarray:
    """Exact O(N) vectorized pure-NumPy equivalent of ``scipy.ndimage.minimum_filter1d``.

    Uses the Van Herk / Gil-Werman prefix-suffix block minimum algorithm with
    edge padding (``mode="nearest"``).
    """
    n = int(arr.size)
    if n == 0 or size <= 1:
        return arr.astype(np.float64, copy=True)

    w = int(size)
    left = w // 2
    right = w - 1 - left
    padded = np.pad(arr.astype(np.float64, copy=False), (left, right), mode="edge")
    padded_len = int(padded.size)

    # Pad the tail up to an exact multiple of w so we can reshape into blocks.
    rem = padded_len % w
    if rem:
        padded = np.pad(padded, (0, w - rem), mode="edge")
    blocks = padded.reshape(-1, w)
    prefix = np.minimum.accumulate(blocks, axis=1).reshape(-1)
    suffix = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].reshape(-1)

    return np.minimum(suffix[:n], prefix[w - 1 : w - 1 + n])


def _uniform_filter1d_nearest(arr: np.ndarray, size: int) -> np.ndarray:
    """Exact O(N) vectorized pure-NumPy equivalent of ``scipy.ndimage.uniform_filter1d``."""
    n = int(arr.size)
    if n == 0 or size <= 1:
        return arr.astype(np.float64, copy=True)

    w = int(size)
    left = w // 2
    right = w - 1 - left
    padded = np.pad(arr.astype(np.float64, copy=False), (left, right), mode="edge")
    cumsum = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
    return (cumsum[w : w + n] - cumsum[:n]) / float(w)


def _dc_offset(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    if audio.ndim == 1:
        return audio - np.mean(audio, dtype=np.float64).astype(np.float32)
    return audio - np.mean(audio, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)


def _trim_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    frame = max(1, int(round(sample_rate * TRIM_FRAME_MS / 1000.0)))
    hop = max(1, int(round(sample_rate * TRIM_HOP_MS / 1000.0)))
    if mono.shape[0] < frame:
        return audio

    n_frames = 1 + (mono.shape[0] - frame) // hop
    starts = np.arange(n_frames) * hop
    mono64 = mono.astype(np.float64, copy=False)
    cumulative_sq = np.concatenate(([0.0], np.cumsum(np.square(mono64), dtype=np.float64)))
    cumulative_x = np.concatenate(([0.0], np.cumsum(mono64, dtype=np.float64)))
    sum_sq = cumulative_sq[starts + frame] - cumulative_sq[starts]
    sum_x = cumulative_x[starts + frame] - cumulative_x[starts]
    variance = sum_sq - (sum_x * sum_x) / float(frame)
    rms = np.sqrt(np.maximum(variance / float(frame), 0.0))
    max_rms = float(np.max(rms))
    if max_rms <= TRIM_ABS_FLOOR:
        return audio

    threshold = max(max_rms * TRIM_RELATIVE_THRESHOLD, TRIM_ABS_FLOOR)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return audio

    pad = int(round(sample_rate * TRIM_PAD_MS / 1000.0))
    start = max(0, int(active[0]) * hop - pad)
    end = min(int(mono.shape[0]), int(active[-1]) * hop + frame + pad)
    if end - start < max(1, int(round(sample_rate * 0.05))):
        return audio
    return audio[start:end]


def _fade(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.shape[0] < 2:
        return audio
    n = min(max(1, int(round(sample_rate * FADE_MS / 1000.0))), audio.shape[0] // 2)
    ramp = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
    out = audio.copy()
    if out.ndim == 1:
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    else:
        out[:n] *= ramp[:, None]
        out[-n:] *= ramp[::-1][:, None]
    return out


def _normalize(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms <= 1e-9:
        return audio
    target = 10.0 ** (TARGET_RMS_DBFS / 20.0)
    gain = float(np.clip(target / rms, 1e-3, 10.0))  # at most +20 dB
    return (audio * np.float32(gain)).astype(np.float32, copy=False)


def _limiter(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    ceiling = 10.0 ** (PEAK_CEILING_DBFS / 20.0)
    peak = float(np.max(np.abs(audio)))
    if peak <= ceiling:
        return audio

    absx = np.abs(audio) if audio.ndim == 1 else np.max(np.abs(audio), axis=1)
    desired = np.ones(absx.shape[0], dtype=np.float64)
    mask = absx > ceiling
    desired[mask] = ceiling / absx[mask].astype(np.float64)

    lookahead = max(1, int(round(sample_rate * LIMITER_LOOKAHEAD_MS / 1000.0)))
    window = 2 * lookahead + 1
    env = _minimum_filter1d_nearest(desired, window)
    env = _uniform_filter1d_nearest(env, window)

    env32 = env.astype(np.float32)
    out = audio * env32 if audio.ndim == 1 else audio * env32[:, None]

    # Numerical safety: never exceed the ceiling.
    peak_out = float(np.max(np.abs(out))) if out.size else 0.0
    if peak_out > ceiling:
        out = out * np.float32(ceiling / peak_out)
    return out.astype(np.float32, copy=False)


def postprocess_audio(
    samples: np.ndarray,
    sample_rate: int,
    options: Mapping[str, Any] | None = None,
    *,
    collect_stats: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the 5-stage pure-NumPy post-processing pipeline on ``samples``.

    Returns ``(processed_float32, stats_dict)`` preserving sample rate and
    channel layout (1D mono or 2D ``(n_samples, channels)``). Pass
    ``collect_stats=False`` on latency-sensitive hot paths to skip extra
    before/after RMS and peak scans.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D mono or 2D audio array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)

    opts = normalize_postprocess_options(options)
    timings = {name: 0.0 for name in STAGE_ORDER}
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])

    if not any(opts.values()):
        out = np.ascontiguousarray(arr, dtype=np.float32)
        duration = round(float(out.shape[0]) / float(sample_rate), 3)
        stats_now = _stats(out) if collect_stats else {"rms_dbfs": None, "peak_dbfs": None}
        return out, {
            "options": opts,
            "applied": {name: False for name in STAGE_ORDER},
            "timings_ms": timings,
            "total_ms": 0.0,
            "skipped": True,
            "sample_rate": int(sample_rate),
            "channels": channels,
            "duration_before": duration,
            "duration_after": duration,
            "rms_before_dbfs": stats_now["rms_dbfs"],
            "rms_after_dbfs": stats_now["rms_dbfs"],
            "peak_before_dbfs": stats_now["peak_dbfs"],
            "peak_after_dbfs": stats_now["peak_dbfs"],
        }

    t_all = time.perf_counter()
    before = _stats(arr) if collect_stats else {"rms_dbfs": None, "peak_dbfs": None}
    duration_before = round(float(arr.shape[0]) / float(sample_rate), 3)

    audio = arr
    if audio.size > 0:
        runners = {
            "trim_silence": lambda x: _trim_silence(x, sample_rate),
            "dc_offset": _dc_offset,
            "fade": lambda x: _fade(x, sample_rate),
            "normalize": _normalize,
            "limiter": lambda x: _limiter(x, sample_rate),
        }
        for name in STAGE_ORDER:
            t0 = time.perf_counter()
            if opts[name]:
                audio = runners[name](audio)
            timings[name] = round((time.perf_counter() - t0) * 1000.0, 3)

    if audio.size > 0 and not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(
            np.float32, copy=False
        )

    out = np.ascontiguousarray(audio, dtype=np.float32)
    after = _stats(out) if collect_stats else {"rms_dbfs": None, "peak_dbfs": None}
    duration_after = round(float(out.shape[0]) / float(sample_rate), 3)
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)

    return out, {
        "options": opts,
        "applied": dict(opts),
        "timings_ms": timings,
        "total_ms": total_ms,
        "skipped": False,
        "sample_rate": int(sample_rate),
        "channels": channels,
        "duration_before": duration_before,
        "duration_after": duration_after,
        "rms_before_dbfs": before["rms_dbfs"],
        "rms_after_dbfs": after["rms_dbfs"],
        "peak_before_dbfs": before["peak_dbfs"],
        "peak_after_dbfs": after["peak_dbfs"],
    }


__all__ = [
    "DEFAULT_POSTPROCESS_OPTIONS",
    "FADE_MS",
    "LIMITER_LOOKAHEAD_MS",
    "PEAK_CEILING_DBFS",
    "STAGE_ORDER",
    "TARGET_RMS_DBFS",
    "TRIM_ABS_FLOOR",
    "TRIM_FRAME_MS",
    "TRIM_HOP_MS",
    "TRIM_PAD_MS",
    "TRIM_RELATIVE_THRESHOLD",
    "normalize_postprocess_options",
    "postprocess_audio",
]
