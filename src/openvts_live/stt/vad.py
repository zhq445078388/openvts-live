"""Pure-CPU voice activity detection backends (Silero ONNX + Energy fallback)."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

try:
    import sherpa_onnx as _sherpa_onnx
except ImportError:  # pragma: no cover - optional audio dependency
    _sherpa_onnx = None  # type: ignore[assignment]


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Coerce an input array into a contiguous 1-D float32 mono waveform."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


@runtime_checkable
class VADBackend(Protocol):
    """Protocol implemented by streaming voice activity detectors."""

    @property
    def backend_name(self) -> str:
        """Human-readable backend identifier."""
        ...

    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        """Feed 16kHz mono float32 audio and return completed speech segments."""
        ...

    def flush(self) -> list[np.ndarray]:
        """Flush any remaining buffered audio and return completed speech segments."""
        ...

    def reset(self) -> None:
        """Clear internal detector buffers and state."""
        ...


class EnergyVAD:
    """Deterministic pure-NumPy RMS/dB voice activity detector fallback."""

    def __init__(
        self,
        *,
        threshold_rms: float = 0.02,
        threshold_db: float | None = None,
        min_speech_ms: int = 200,
        min_silence_ms: int = 400,
        max_speech_s: float = 15.0,
        pre_roll_ms: int = 200,
        sample_rate: int = 16000,
        frame_ms: int = 20,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if frame_ms <= 0:
            raise ValueError(f"frame_ms must be positive, got {frame_ms}")
        if max_speech_s <= 0:
            raise ValueError(f"max_speech_s must be positive, got {max_speech_s}")

        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.threshold_rms = (
            float(10.0 ** (threshold_db / 20.0))
            if threshold_db is not None
            else float(threshold_rms)
        )
        self.min_speech_ms = max(0, int(min_speech_ms))
        self.min_silence_ms = max(0, int(min_silence_ms))
        self.max_speech_s = float(max_speech_s)
        self.pre_roll_ms = max(0, int(pre_roll_ms))

        self._frame_samples = max(1, round(self.sample_rate * self.frame_ms / 1000))
        self._min_speech_samples = max(0, round(self.sample_rate * self.min_speech_ms / 1000))
        self._min_silence_samples = max(1, round(self.sample_rate * self.min_silence_ms / 1000))
        self._max_speech_samples = max(
            self._frame_samples,
            round(self.sample_rate * self.max_speech_s),
        )
        pre_roll_frames = round(self.pre_roll_ms / self.frame_ms) if self.pre_roll_ms > 0 else 0
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(0, pre_roll_frames))

        self._remainder = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._pending_frames: list[np.ndarray] = []
        self._pending_samples = 0
        self._pending_pre_roll: list[np.ndarray] = []
        self._speech_frames: list[np.ndarray] = []
        self._speech_samples = 0
        self._trailing_silence_samples = 0

    @property
    def backend_name(self) -> str:
        """Return backend identifier."""
        return "energy-vad"

    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        if frame.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        return rms >= self.threshold_rms

    def _finalize_speech(self) -> np.ndarray:
        segment = np.concatenate(self._speech_frames, axis=0).astype(np.float32, copy=False)
        self._speech_frames = []
        self._speech_samples = 0
        self._trailing_silence_samples = 0
        self._in_speech = False
        self._pending_frames = []
        self._pending_samples = 0
        self._pending_pre_roll = []
        self._pre_roll.clear()
        return segment

    def _process_frame(self, frame: np.ndarray, segments: list[np.ndarray]) -> None:
        is_speech = self._is_speech_frame(frame)
        frame_copy = frame.copy()

        if not self._in_speech:
            if is_speech:
                if not self._pending_frames:
                    self._pending_pre_roll = list(self._pre_roll)
                self._pending_frames.append(frame_copy)
                self._pending_samples += frame_copy.size
                if self._pending_samples >= self._min_speech_samples:
                    self._in_speech = True
                    self._speech_frames = [*self._pending_pre_roll, *self._pending_frames]
                    self._speech_samples = sum(f.size for f in self._speech_frames)
                    self._trailing_silence_samples = 0
                    self._pending_frames = []
                    self._pending_samples = 0
                    self._pending_pre_roll = []
                    if self._speech_samples >= self._max_speech_samples:
                        segments.append(self._finalize_speech())
            else:
                if self._pending_frames:
                    for pending in self._pending_frames:
                        self._pre_roll.append(pending)
                    self._pending_frames = []
                    self._pending_samples = 0
                    self._pending_pre_roll = []
                self._pre_roll.append(frame_copy)
            return

        # Currently inside a speech segment.
        self._speech_frames.append(frame_copy)
        self._speech_samples += frame_copy.size
        if is_speech:
            self._trailing_silence_samples = 0
        else:
            self._trailing_silence_samples += frame_copy.size

        if (
            self._speech_samples >= self._max_speech_samples
            or self._trailing_silence_samples >= self._min_silence_samples
        ):
            segments.append(self._finalize_speech())

    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        """Feed mono float32 samples and emit any completed speech segments."""
        audio = _to_mono_float32(samples_16k)
        if audio.size == 0:
            return []

        if self._remainder.size > 0:
            audio = np.concatenate((self._remainder, audio), axis=0)
            self._remainder = np.empty(0, dtype=np.float32)

        segments: list[np.ndarray] = []
        offset = 0
        total = audio.size
        frame_len = self._frame_samples
        while offset + frame_len <= total:
            self._process_frame(audio[offset : offset + frame_len], segments)
            offset += frame_len

        if offset < total:
            self._remainder = audio[offset:].copy()
        return segments

    def flush(self) -> list[np.ndarray]:
        """Flush buffered samples and emit any valid in-progress speech segment."""
        segments: list[np.ndarray] = []
        if self._remainder.size > 0:
            tail = self._remainder
            self._remainder = np.empty(0, dtype=np.float32)
            self._process_frame(tail, segments)

        if self._in_speech and self._speech_frames:
            segments.append(self._finalize_speech())
        elif self._pending_frames and self._pending_samples >= self._min_speech_samples:
            combined = [*self._pending_pre_roll, *self._pending_frames]
            segments.append(np.concatenate(combined, axis=0).astype(np.float32, copy=False))

        self.reset()
        return segments

    def reset(self) -> None:
        """Reset all internal buffers and state."""
        self._remainder = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._pending_frames = []
        self._pending_samples = 0
        self._pending_pre_roll = []
        self._speech_frames = []
        self._speech_samples = 0
        self._trailing_silence_samples = 0
        self._pre_roll.clear()


def find_silero_model(models_dir: str | Path | None) -> Path | None:
    """Locate ``silero_vad.onnx`` under ``models_dir`` if present."""
    if models_dir is None:
        return None
    root = Path(models_dir)
    if not root.is_dir():
        return None

    def _is_nonempty_file(path: Path) -> bool:
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    direct = root / "silero_vad.onnx"
    if _is_nonempty_file(direct):
        return direct

    nested = root / "vad" / "silero_vad.onnx"
    if _is_nonempty_file(nested):
        return nested

    matches = sorted(p for p in root.rglob("silero_vad.onnx") if _is_nonempty_file(p))
    return matches[0] if matches else None


class SileroVAD:
    """Streaming Silero VAD wrapper backed by ``sherpa_onnx.VoiceActivityDetector``."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threshold: float = 0.5,
        min_silence_ms: int = 400,
        min_speech_ms: int = 200,
        max_speech_s: float = 15.0,
        window_size: int = 512,
        sample_rate: int = 16000,
        num_threads: int = 1,
        buffer_size_in_seconds: float = 60.0,
    ) -> None:
        if _sherpa_onnx is None:
            raise RuntimeError("sherpa-onnx is not installed; cannot initialize SileroVAD")

        model_file = Path(model_path)
        if not model_file.is_file() or model_file.stat().st_size <= 0:
            raise FileNotFoundError(f"Silero VAD model not found or empty: {model_file}")

        self.model_path = model_file
        self.sample_rate = int(sample_rate)
        self.window_size = max(1, int(window_size))
        self._remainder = np.empty(0, dtype=np.float32)

        silero_cfg = _sherpa_onnx.SileroVadModelConfig(
            model=str(model_file),
            threshold=float(threshold),
            min_silence_duration=float(min_silence_ms) / 1000.0,
            min_speech_duration=float(min_speech_ms) / 1000.0,
            window_size=self.window_size,
            max_speech_duration=float(max_speech_s),
        )
        vad_cfg = _sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=self.sample_rate,
            num_threads=int(num_threads),
            provider="cpu",
        )
        self._vad = _sherpa_onnx.VoiceActivityDetector(
            vad_cfg,
            buffer_size_in_seconds=float(buffer_size_in_seconds),
        )

    @property
    def backend_name(self) -> str:
        """Return backend identifier."""
        return "silero-vad"

    def _drain_segments(self) -> list[np.ndarray]:
        segments: list[np.ndarray] = []
        while not self._vad.empty():
            segment = np.asarray(self._vad.front.samples, dtype=np.float32).copy()
            self._vad.pop()
            if segment.size > 0:
                segments.append(segment)
        return segments

    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        """Feed 16kHz mono float32 audio into Silero VAD and drain completed segments."""
        audio = _to_mono_float32(samples_16k)
        if audio.size == 0:
            return []

        if self._remainder.size > 0:
            audio = np.concatenate((self._remainder, audio), axis=0)
            self._remainder = np.empty(0, dtype=np.float32)

        offset = 0
        total = audio.size
        win = self.window_size
        while offset + win <= total:
            self._vad.accept_waveform(audio[offset : offset + win])
            offset += win

        if offset < total:
            self._remainder = audio[offset:].copy()
        return self._drain_segments()

    def flush(self) -> list[np.ndarray]:
        """Flush any partial window and buffered speech segments from Silero VAD."""
        if self._remainder.size > 0:
            padded = np.zeros(self.window_size, dtype=np.float32)
            padded[: self._remainder.size] = self._remainder
            self._remainder = np.empty(0, dtype=np.float32)
            self._vad.accept_waveform(padded)
        self._vad.flush()
        return self._drain_segments()

    def reset(self) -> None:
        """Reset Silero VAD state and drop any buffered partial window."""
        self._remainder = np.empty(0, dtype=np.float32)
        self._vad.reset()


def create_vad(
    models_dir: str | Path | None = None,
    *,
    threshold: float = 0.5,
    threshold_rms: float = 0.02,
    min_speech_ms: int = 200,
    min_silence_ms: int = 400,
    max_speech_s: float = 15.0,
    pre_roll_ms: int = 200,
    sample_rate: int = 16000,
    num_threads: int = 1,
) -> VADBackend:
    """Create ``SileroVAD`` when ``silero_vad.onnx`` is available, else ``EnergyVAD``."""
    silero_path = find_silero_model(models_dir)
    if silero_path is not None and _sherpa_onnx is not None:
        try:
            vad = SileroVAD(
                silero_path,
                threshold=threshold,
                min_silence_ms=min_silence_ms,
                min_speech_ms=min_speech_ms,
                max_speech_s=max_speech_s,
                sample_rate=sample_rate,
                num_threads=num_threads,
            )
            logger.info("Initialized SileroVAD from %s", silero_path)
            return vad
        except Exception as exc:
            logger.warning(
                "Failed to load SileroVAD from %s (%s); falling back to EnergyVAD",
                silero_path,
                exc,
            )
    else:
        reason = (
            "sherpa-onnx not installed"
            if silero_path is not None
            else f"silero_vad.onnx not found under {models_dir!r}"
        )
        logger.info("Using EnergyVAD fallback (%s)", reason)

    return EnergyVAD(
        threshold_rms=threshold_rms,
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
        max_speech_s=max_speech_s,
        pre_roll_ms=pre_roll_ms,
        sample_rate=sample_rate,
    )


__all__ = [
    "EnergyVAD",
    "SileroVAD",
    "VADBackend",
    "create_vad",
    "find_silero_model",
]
