"""Async-friendly microphone capture with linear 16kHz resampling and device discovery."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import sounddevice as _sd
except ImportError:  # pragma: no cover - optional audio dependency
    _sd = None  # type: ignore[assignment]
except Exception as _sd_exc:  # pragma: no cover - host audio unavailable
    # sounddevice initialises PortAudio at import time and raises OSError
    # ("PortAudio library not found") or PortAudioError (no audio server, e.g.
    # headless Linux / broken driver). Degrade to "no audio devices" instead of
    # crashing every module that transitively imports this one.
    logging.getLogger(__name__).warning("Audio backend unavailable: %s", _sd_exc)
    _sd = None  # type: ignore[assignment]


def resample_linear(
    samples: np.ndarray,
    src_rate: int,
    dst_rate: int = 16000,
) -> np.ndarray:
    """Resample mono or multi-channel float32 audio linearly to ``dst_rate``."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got src={src_rate}, dst={dst_rate}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    if src_rate == dst_rate:
        return np.ascontiguousarray(arr, dtype=np.float32)

    src_len = arr.size
    dst_len = max(1, round(src_len * dst_rate / src_rate))
    if src_len == 1:
        return np.full(dst_len, float(arr[0]), dtype=np.float32)

    src_indices = np.arange(src_len, dtype=np.float64)
    dst_positions = np.arange(dst_len, dtype=np.float64) * (src_rate / dst_rate)
    dst_positions = np.clip(dst_positions, 0.0, float(src_len - 1))
    resampled = np.interp(dst_positions, src_indices, arr.astype(np.float64, copy=False))
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _get_default_input_index(sd_module: Any) -> int | None:
    try:
        default_dev = getattr(getattr(sd_module, "default", None), "device", None)
        if default_dev is None:
            return None
        raw_in = default_dev[0] if isinstance(default_dev, (tuple, list)) else default_dev
        if raw_in is None:
            return None
        idx = int(raw_in)
        return idx if idx >= 0 else None
    except Exception:  # pragma: no cover - defensive against PortAudio quirks
        return None


def list_input_devices() -> list[dict[str, Any]]:
    """Safely enumerate available audio input devices.

    Returns an empty list when ``sounddevice`` is missing or PortAudio raises
    an error (for example on headless servers without microphones).
    """
    if _sd is None:
        return []
    try:
        raw_devices = _sd.query_devices()
    except Exception as exc:
        logger.warning("Unable to query audio input devices: %s", exc)
        return []

    default_in = _get_default_input_index(_sd)
    results: list[dict[str, Any]] = []
    for idx, info in enumerate(raw_devices):
        max_in = int(info.get("max_input_channels", 0) or 0)
        if max_in <= 0:
            continue
        results.append(
            {
                "index": idx,
                "name": str(info.get("name", f"Device {idx}")),
                "max_input_channels": max_in,
                "default_samplerate": float(info.get("default_samplerate", 0.0) or 0.0),
                "is_default": default_in is not None and idx == default_in,
            }
        )
    return results


class MicStreamCapture:
    """Bounded async-friendly ``sounddevice.InputStream`` wrapper emitting 16kHz chunks."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        capture_sample_rate: int | None = None,
        channels: int = 1,
        block_ms: int = 20,
        device: int | str | None = None,
        max_queue_size: int = 200,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if block_ms <= 0:
            raise ValueError(f"block_ms must be positive, got {block_ms}")
        if max_queue_size <= 0:
            raise ValueError(f"max_queue_size must be positive, got {max_queue_size}")

        self.sample_rate = int(sample_rate)
        self.capture_sample_rate = (
            int(capture_sample_rate) if capture_sample_rate is not None else None
        )
        self.channels = max(1, int(channels))
        self.block_ms = int(block_ms)
        self.device = device
        self.max_queue_size = int(max_queue_size)

        self._queue: asyncio.Queue[tuple[np.ndarray, int]] = asyncio.Queue(
            maxsize=self.max_queue_size
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: Any = None
        self._effective_sample_rate: int = self.capture_sample_rate or self.sample_rate
        self._dropped_chunks = 0
        self._running = False

    @property
    def queue(self) -> asyncio.Queue[tuple[np.ndarray, int]]:
        """Bounded queue yielding ``(samples_16k_float32, sample_rate)`` chunks."""
        return self._queue

    @property
    def dropped_chunks(self) -> int:
        """Number of oldest audio chunks dropped due to queue backpressure."""
        return self._dropped_chunks

    @property
    def effective_sample_rate(self) -> int:
        """Actual hardware capture sample rate currently configured."""
        return self._effective_sample_rate

    @property
    def is_running(self) -> bool:
        """Whether the input stream is currently active."""
        return self._running

    def _push_bounded(self, chunk_16k: np.ndarray) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped_chunks += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait((chunk_16k, self.sample_rate))
        except asyncio.QueueFull:  # pragma: no cover - defensive under concurrent consumers
            self._dropped_chunks += 1

    def _handle_audio_chunk(self, indata: np.ndarray, src_rate: int) -> None:
        loop = self._loop
        if loop is None or not self._running:
            return
        resampled = resample_linear(indata, src_rate=src_rate, dst_rate=self.sample_rate)
        if resampled.size == 0:
            return
        try:
            loop.call_soon_threadsafe(self._push_bounded, resampled)
        except RuntimeError:
            # Event loop has already been closed while PortAudio was shutting down.
            return

    def _resolve_fallback_samplerate(self) -> int | None:
        if _sd is None:
            return None
        try:
            info = _sd.query_devices(self.device, kind="input")
            rate = int(round(float(info.get("default_samplerate", 0.0) or 0.0)))
            return rate if rate > 0 else None
        except Exception as exc:
            logger.debug("Unable to resolve default input sample rate: %s", exc)
            return None

    def _open_stream(self, samplerate: int) -> Any:
        blocksize = max(1, round(samplerate * self.block_ms / 1000))

        def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info
            if status:
                logger.debug("Microphone input stream status: %s", status)
            chunk = np.array(indata, dtype=np.float32, copy=True)
            self._handle_audio_chunk(chunk, samplerate)

        return _sd.InputStream(
            samplerate=samplerate,
            channels=self.channels,
            dtype="float32",
            blocksize=blocksize,
            device=self.device,
            callback=_callback,
        )

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Open and start the ``sounddevice.InputStream``."""
        if self._running:
            return
        if _sd is None:
            raise RuntimeError("sounddevice is not installed; microphone capture is unavailable")

        self._loop = loop or asyncio.get_running_loop()
        preferred_rate = self.capture_sample_rate or self.sample_rate

        stream: Any = None
        chosen_rate = preferred_rate
        try:
            stream = self._open_stream(preferred_rate)
        except Exception as exc:
            if self.capture_sample_rate is not None:
                raise
            fallback_rate = self._resolve_fallback_samplerate()
            if fallback_rate is None or fallback_rate == preferred_rate:
                raise
            logger.info(
                "Input device rejected %dHz (%s); retrying at %dHz with linear resampling",
                preferred_rate,
                exc,
                fallback_rate,
            )
            chosen_rate = fallback_rate
            stream = self._open_stream(fallback_rate)

        self._effective_sample_rate = chosen_rate
        self._stream = stream
        self._running = True
        try:
            stream.start()
        except Exception:
            self._running = False
            self._stream = None
            with contextlib.suppress(Exception):
                stream.close()
            raise

        logger.info(
            "Started microphone capture (device=%r, capture_rate=%dHz, output_rate=%dHz)",
            self.device,
            self._effective_sample_rate,
            self.sample_rate,
        )

    def stop(self) -> None:
        """Stop and close the underlying input stream cleanly and drain stale chunks."""
        self._running = False
        stream = self._stream
        self._stream = None
        self._loop = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                logger.debug("Ignoring error stopping microphone stream: %s", exc)
            try:
                stream.close()
            except Exception as exc:
                logger.debug("Ignoring error closing microphone stream: %s", exc)
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def read_chunk(self) -> tuple[np.ndarray, int]:
        """Await the next resampled 16kHz audio chunk."""
        return await self._queue.get()

    def get_status(self) -> dict[str, Any]:
        """Return capture lifecycle and queue health status."""
        return {
            "running": self._running,
            "device": self.device,
            "target_sample_rate": self.sample_rate,
            "effective_sample_rate": self._effective_sample_rate,
            "queue_size": self._queue.qsize(),
            "max_queue_size": self.max_queue_size,
            "dropped_chunks": self._dropped_chunks,
        }


__all__ = [
    "MicStreamCapture",
    "list_input_devices",
    "resample_linear",
]
