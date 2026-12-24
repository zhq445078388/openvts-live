"""Lightweight output post-processing for synthesized speech.

Five independent, switchable stages run in this order:

1. trim_silence — remove leading/trailing low-energy regions (AC RMS)
2. dc_offset   — subtract the mean sample value (removes DC bias)
3. fade        — 20 ms linear fade-in / fade-out to avoid clicks
4. normalize   — linear gain to a target RMS level (-20 dBFS)
5. limiter     — look-ahead peak limiter with a -1 dBFS ceiling

Trimming runs before DC removal so the offset is estimated on the actual
speech region (removing digital silence first would otherwise leave a
residual offset after a global mean subtraction).

All stages are linear or near-linear in the audible sense and keep the
original sample rate / channel layout.  Every stage is timed separately and
the timings are returned so the caller can store them in the synthesis
metadata.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d

STAGE_ORDER = ["trim_silence", "dc_offset", "fade", "normalize", "limiter"]
DEFAULT_OPTIONS = {name: True for name in STAGE_ORDER}

TARGET_RMS_DBFS = -20.0
TRIM_FRAME_MS = 20.0
TRIM_HOP_MS = 10.0
TRIM_PAD_MS = 50.0
TRIM_RELATIVE_THRESHOLD = 0.01  # -40 dB relative to the loudest frame
TRIM_ABS_FLOOR = 1e-6
FADE_MS = 20.0
PEAK_CEILING_DBFS = -1.0
LIMITER_LOOKAHEAD_MS = 5.0


def normalize_options(options: Optional[dict[str, Any]] = None) -> dict[str, bool]:
    """Return a complete bool map; missing keys default to True."""
    if options is None:
        return dict(DEFAULT_OPTIONS)
    unknown = sorted(set(options) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"unknown postprocess option(s): {', '.join(unknown)}")
    return {name: bool(options.get(name, True)) for name in STAGE_ORDER}


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def _stats(audio: np.ndarray) -> dict[str, float]:
    if audio.size == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0}
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    peak = float(np.max(np.abs(audio)))
    return {"rms_dbfs": round(_db(rms), 2), "peak_dbfs": round(_db(peak), 2)}


def _dc_offset(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    if audio.ndim == 1:
        return audio - np.mean(audio)
    return audio - np.mean(audio, axis=0, keepdims=True)


def _trim_silence(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    frame = max(1, int(round(sr * TRIM_FRAME_MS / 1000.0)))
    hop = max(1, int(round(sr * TRIM_HOP_MS / 1000.0)))
    if len(mono) < frame:
        return audio

    n_frames = 1 + (len(mono) - frame) // hop
    starts = np.arange(n_frames) * hop
    mono64 = mono.astype(np.float64)
    cumulative_sq = np.concatenate(([0.0], np.cumsum(np.square(mono64))))
    cumulative_x = np.concatenate(([0.0], np.cumsum(mono64)))
    sum_sq = cumulative_sq[starts + frame] - cumulative_sq[starts]
    sum_x = cumulative_x[starts + frame] - cumulative_x[starts]
    # Use AC (mean-removed) energy per frame so a constant DC offset left by
    # an earlier DC-correction stage does not look like speech energy.
    variance = sum_sq - (sum_x * sum_x) / frame
    rms = np.sqrt(np.maximum(variance / frame, 0.0))
    max_rms = float(np.max(rms))
    if max_rms <= TRIM_ABS_FLOOR:
        return audio

    threshold = max(max_rms * TRIM_RELATIVE_THRESHOLD, TRIM_ABS_FLOOR)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return audio

    pad = int(round(sr * TRIM_PAD_MS / 1000.0))
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(mono), int(active[-1]) * hop + frame + pad)
    if end - start < max(1, int(round(sr * 0.05))):
        return audio
    return audio[start:end]


def _fade(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.shape[0] < 2:
        return audio
    n = min(max(1, int(round(sr * FADE_MS / 1000.0))), audio.shape[0] // 2)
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
    return audio * gain


def _limiter(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    ceiling = 10.0 ** (PEAK_CEILING_DBFS / 20.0)
    peak = float(np.max(np.abs(audio)))
    if peak <= ceiling:
        return audio

    absx = np.abs(audio) if audio.ndim == 1 else np.max(np.abs(audio), axis=1)
    desired = np.ones_like(absx, dtype=np.float64)
    mask = absx > ceiling
    desired[mask] = ceiling / absx[mask]

    lookahead = max(1, int(round(sr * LIMITER_LOOKAHEAD_MS / 1000.0)))
    window = 2 * lookahead + 1
    env = minimum_filter1d(desired, size=window, mode="nearest")
    env = uniform_filter1d(env, size=window, mode="nearest")

    if audio.ndim == 1:
        out = audio * env.astype(np.float32)
    else:
        out = audio * env[:, None].astype(np.float32)

    # Numerical safety: never exceed the ceiling.
    peak_out = float(np.max(np.abs(out))) if out.size else 0.0
    if peak_out > ceiling:
        out = out * (ceiling / peak_out)
    return out


def postprocess_file(
    input_path: Path | str,
    output_path: Optional[Path | str] = None,
    options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Process a WAV file in place (or to output_path) and return timing stats."""
    src = Path(input_path)
    dst = Path(output_path) if output_path else src
    opts = normalize_options(options)
    timings = {name: 0.0 for name in STAGE_ORDER}

    if not any(opts.values()):
        if dst.resolve() != src.resolve():
            shutil.copyfile(src, dst)
        return {
            "options": opts,
            "applied": {name: False for name in STAGE_ORDER},
            "timings_ms": timings,
            "io_ms": 0.0,
            "total_ms": 0.0,
            "skipped": True,
        }

    t_all = time.perf_counter()
    audio, sr = sf.read(str(src), dtype="float32", always_2d=False)
    info = sf.info(str(src))
    before = _stats(audio)
    duration_before = round(audio.shape[0] / sr, 3)

    runners = {
        "trim_silence": lambda x: _trim_silence(x, sr),
        "dc_offset": lambda x: _dc_offset(x),
        "fade": lambda x: _fade(x, sr),
        "normalize": lambda x: _normalize(x),
        "limiter": lambda x: _limiter(x, sr),
    }

    for name in STAGE_ORDER:
        t0 = time.perf_counter()
        if opts[name]:
            audio = runners[name](audio)
        timings[name] = round((time.perf_counter() - t0) * 1000.0, 3)

    after = _stats(audio)
    duration_after = round(audio.shape[0] / sr, 3)

    # Write through a temp file in the same directory, then replace atomically.
    tmp = dst.with_name(dst.stem + ".postprocess.tmp" + dst.suffix)
    sf.write(str(tmp), np.asarray(audio, dtype=np.float32), sr, subtype=info.subtype)
    os.replace(tmp, dst)

    total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)
    stage_sum = sum(timings.values())
    return {
        "options": opts,
        "applied": dict(opts),
        "timings_ms": timings,
        "io_ms": round(max(0.0, total_ms - stage_sum), 3),
        "total_ms": total_ms,
        "skipped": False,
        "sample_rate": sr,
        "channels": 1 if audio.ndim == 1 else int(audio.shape[1]),
        "duration_before": duration_before,
        "duration_after": duration_after,
        "rms_before_dbfs": before["rms_dbfs"],
        "rms_after_dbfs": after["rms_dbfs"],
        "peak_before_dbfs": before["peak_dbfs"],
        "peak_after_dbfs": after["peak_dbfs"],
    }
