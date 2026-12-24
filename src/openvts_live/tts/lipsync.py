"""20ms RMS envelope extraction and attack/release smoothing for lip-sync."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional audio dependency
    _np = None  # type: ignore[assignment]


@dataclass(slots=True)
class LipSyncFrame:
    """Single lip-sync envelope frame."""

    level: float
    rms: float
    timestamp_sec: float


def compute_rms(samples: Sequence[float] | Any) -> float:
    """Compute root-mean-square amplitude for a 1D PCM buffer."""
    if _np is not None and isinstance(samples, _np.ndarray):
        if samples.size == 0:
            return 0.0
        arr = samples.astype(_np.float64, copy=False).ravel()
        return float(_np.sqrt(_np.mean(arr * arr)))

    count = 0
    sum_sq = 0.0
    for sample in samples:
        value = float(sample)
        sum_sq += value * value
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(sum_sq / count)


class LipSyncAnalyzer:
    """Convert 20ms PCM audio chunks into a smoothed [0.0, 1.0] mouth level."""

    def __init__(
        self,
        frame_ms: float = 20.0,
        attack_alpha: float = 0.65,
        release_alpha: float = 0.30,
        noise_floor: float = 0.015,
        gain: float = 3.2,
    ) -> None:
        if frame_ms <= 0.0:
            raise ValueError("frame_ms must be > 0")
        if not (0.0 < attack_alpha <= 1.0):
            raise ValueError("attack_alpha must be in (0, 1]")
        if not (0.0 < release_alpha <= 1.0):
            raise ValueError("release_alpha must be in (0, 1]")
        if noise_floor < 0.0:
            raise ValueError("noise_floor must be >= 0")
        if gain < 0.0:
            raise ValueError("gain must be >= 0")

        self.frame_ms = float(frame_ms)
        self.attack_alpha = float(attack_alpha)
        self.release_alpha = float(release_alpha)
        self.noise_floor = float(noise_floor)
        self.gain = float(gain)
        self._level: float = 0.0

    @property
    def current_level(self) -> float:
        """Most recently computed smoothed mouth openness level."""
        return self._level

    def _step(self, rms: float, prev_level: float) -> float:
        raw = max(0.0, rms - self.noise_floor) * self.gain
        target = min(1.0, raw)
        alpha = self.attack_alpha if target > prev_level else self.release_alpha
        level = prev_level + alpha * (target - prev_level)
        if target == 0.0 and level < 1e-3:
            return 0.0
        return max(0.0, min(1.0, level))

    def compute_chunk_level(self, samples: Sequence[float] | Any) -> float:
        """Compute smoothed [0.0, 1.0] lip-sync level for one PCM chunk."""
        rms = compute_rms(samples)
        self._level = self._step(rms, self._level)
        return self._level

    def extract_frames(
        self,
        samples: Sequence[float] | Any,
        sample_rate: int,
    ) -> list[LipSyncFrame]:
        """Slice audio into ``frame_ms`` windows and return the full trajectory.

        Does not mutate the analyzer's live streaming level.
        """
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")

        frame_size = max(1, int(sample_rate * self.frame_ms / 1000.0))
        if _np is not None and isinstance(samples, _np.ndarray):
            buf: Any = samples.ravel()
            total = int(buf.size)
        else:
            buf = samples if isinstance(samples, Sequence) else list(samples)
            total = len(buf)

        if total == 0:
            return []

        frames: list[LipSyncFrame] = []
        level = 0.0
        for start in range(0, total, frame_size):
            end = min(total, start + frame_size)
            chunk = buf[start:end]
            rms = compute_rms(chunk)
            level = self._step(rms, level)
            frames.append(
                LipSyncFrame(
                    level=level,
                    rms=rms,
                    timestamp_sec=start / sample_rate,
                )
            )
        return frames

    def reset(self) -> None:
        """Reset internal smoothed envelope level to 0.0."""
        self._level = 0.0
