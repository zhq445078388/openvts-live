"""Interruptible 20ms chunk audio playback and output device discovery."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from openvts_live.tts.lipsync import LipSyncAnalyzer

logger = logging.getLogger(__name__)

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional audio dependency
    _np = None  # type: ignore[assignment]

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

_VIRTUAL_CABLE_KEYWORDS: tuple[str, ...] = ("cable", "vb-audio", "voicemeeter", "virtual")


@dataclass(slots=True)
class AudioOutputDevice:
    """Discovered host audio output device metadata."""

    index: int
    name: str
    max_output_channels: int
    default_samplerate: float
    is_default: bool
    is_virtual_cable: bool


def _is_virtual_cable(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in _VIRTUAL_CABLE_KEYWORDS)


def _get_default_output_index() -> int | None:
    if _sd is None:
        return None
    try:
        default_dev = getattr(getattr(_sd, "default", None), "device", None)
        if default_dev is None:
            return None
        if isinstance(default_dev, (tuple, list)):
            raw_out = default_dev[1] if len(default_dev) >= 2 else None
        else:
            raw_out = default_dev
        if raw_out is None:
            return None
        idx = int(raw_out)
        return idx if idx >= 0 else None
    except Exception:  # pragma: no cover - defensive against PortAudio quirks
        return None


def list_output_devices() -> list[AudioOutputDevice]:
    """List available audio output devices safely.

    Returns an empty list when ``sounddevice`` is not installed or no audio
    output backend/devices are accessible on the host.
    """
    if _sd is None:
        return []
    try:
        raw_devices = _sd.query_devices()
    except Exception as exc:  # pragma: no cover - host-dependent audio failure
        logger.debug("Unable to query audio output devices: %s", exc)
        return []

    default_out = _get_default_output_index()
    results: list[AudioOutputDevice] = []
    for idx, info in enumerate(raw_devices):
        max_out = int(info.get("max_output_channels", 0) or 0)
        if max_out <= 0:
            continue
        name = str(info.get("name", f"Device {idx}"))
        results.append(
            AudioOutputDevice(
                index=idx,
                name=name,
                max_output_channels=max_out,
                default_samplerate=float(info.get("default_samplerate", 0.0) or 0.0),
                is_default=(default_out is not None and idx == default_out),
                is_virtual_cable=_is_virtual_cable(name),
            )
        )
    return results


@dataclass(slots=True)
class _PlaybackToken:
    stop_requested: bool = False
    fade_ms: int = 0
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)


def _normalize_samples(samples: Sequence[float] | Any) -> tuple[Any, int, bool]:
    """Normalize input PCM samples into a 1D ndarray (if numpy available) or sequence."""
    if _np is not None and isinstance(samples, _np.ndarray):
        arr = _np.asarray(samples, dtype=_np.float32).ravel()
        return arr, int(arr.size), True

    if _np is not None:
        arr = _np.asarray(samples, dtype=_np.float32).ravel()
        return arr, int(arr.size), True

    seq: Sequence[float] = samples if isinstance(samples, Sequence) else list(samples)
    return seq, len(seq), False


def _clamp_sample(value: float) -> float:
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return value


def _safe_emit_float(cb: Callable[[float], None] | None, value: float) -> None:
    if cb is None:
        return
    try:
        cb(float(value))
    except Exception:
        logger.exception("AudioPlayer callback raised an exception")


def _safe_emit_void(cb: Callable[[], Any] | None) -> None:
    if cb is None:
        return
    try:
        cb()
    except Exception:
        logger.exception("AudioPlayer callback raised an exception")


class AudioPlayer:
    """Interruptible 20ms-chunk audio player with RMS lip-sync callbacks."""

    def __init__(
        self,
        device: str | int | None = None,
        headless: bool = False,
        chunk_ms: float = 20.0,
        lipsync_analyzer: LipSyncAnalyzer | None = None,
        keep_stream_alive_ms: int = 0,
    ) -> None:
        if chunk_ms <= 0.0:
            raise ValueError("chunk_ms must be > 0")
        self._device: str | int | None = device
        self.headless = bool(headless)
        self.chunk_ms = float(chunk_ms)
        self.keep_stream_alive_ms = max(0, int(keep_stream_alive_ms))
        self.lipsync_analyzer = (
            lipsync_analyzer if lipsync_analyzer is not None else LipSyncAnalyzer(frame_ms=chunk_ms)
        )
        self._active_token: _PlaybackToken | None = None
        self._cached_stream: Any | None = None
        self._cached_stream_key: tuple[str | int | None, int, int] | None = None
        self._idle_close_handle: asyncio.TimerHandle | None = None
        self.last_error: str | None = None

    @property
    def device(self) -> str | int | None:
        """Configured output device name, index, or ``None`` for system default."""
        return self._device

    @property
    def is_playing(self) -> bool:
        """Return ``True`` while a ``play()`` coroutine is active."""
        return self._active_token is not None

    def _cancel_idle_close(self) -> None:
        handle = self._idle_close_handle
        self._idle_close_handle = None
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.cancel()

    def _release_cached_stream_sync(self, *, graceful: bool = True) -> None:
        self._cancel_idle_close()
        cached = self._cached_stream
        self._cached_stream = None
        self._cached_stream_key = None
        if cached is not None:
            if graceful:
                self._close_stream_gracefully(cached)
            else:
                self._close_stream(cached)

    def _on_idle_stream_timeout(self) -> None:
        self._idle_close_handle = None
        if self._active_token is not None or self._cached_stream is None:
            return
        cached = self._cached_stream
        self._cached_stream = None
        self._cached_stream_key = None
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(asyncio.to_thread(self._close_stream_gracefully, cached))
        except RuntimeError:
            self._close_stream_gracefully(cached)

    def set_device(self, device: str | int | None) -> None:
        """Change the target output device for subsequent playbacks."""
        if device != self._device:
            self._release_cached_stream_sync(graceful=True)
        self._device = device

    async def stop(self, fade_ms: int = 120) -> None:
        """Request interruption of the active playback with optional fade-out."""
        self._cancel_idle_close()
        cached = self._cached_stream
        self._cached_stream = None
        self._cached_stream_key = None
        if cached is not None:
            await asyncio.to_thread(self._close_stream, cached)
        token = self._active_token
        if token is None:
            return
        token.stop_requested = True
        token.fade_ms = max(0, int(fade_ms))
        token.stop_event.set()

        wait_timeout = max(0.5, (token.fade_ms / 1000.0) + 0.5)
        try:
            await asyncio.wait_for(token.done_event.wait(), timeout=wait_timeout)
        except TimeoutError:
            logger.warning("Timed out waiting for AudioPlayer playback to stop")

    async def close(self) -> None:
        """Stop playback and close any cached keep-alive output stream."""
        await self.stop(fade_ms=0)

    def _open_stream(self, sample_rate: int, chunk_size: int) -> Any | None:
        if self.headless or _sd is None or _np is None:
            return None
        try:
            stream = _sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=self._device,
                blocksize=chunk_size,
            )
            stream.start()
            return stream
        except Exception as exc:
            self.last_error = str(exc) or type(exc).__name__
            logger.warning(
                "Failed to open audio output stream (device=%r, sr=%d): %s",
                self._device,
                sample_rate,
                exc,
            )
            return None

    @staticmethod
    def _write_stream(stream: Any, chunk_1d: Any) -> None:
        clipped = _np.clip(chunk_1d, -1.0, 1.0).astype(_np.float32, copy=False)
        stream.write(clipped.reshape(-1, 1))

    @staticmethod
    def _close_stream(stream: Any) -> None:
        try:
            stream.abort()
        except Exception:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring error aborting audio stream", exc_info=True)
        try:
            stream.close()
        except Exception:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring error closing audio stream", exc_info=True)

    @staticmethod
    def _close_stream_gracefully(stream: Any) -> None:
        """Drain queued output on natural completion instead of discarding the tail."""
        stopped = False
        stop_fn = getattr(stream, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
                stopped = True
            except Exception:  # pragma: no cover - defensive cleanup
                logger.debug("Ignoring error stopping audio stream", exc_info=True)
        if not stopped:
            try:
                stream.abort()
            except Exception:  # pragma: no cover - defensive cleanup
                logger.debug("Ignoring error aborting audio stream", exc_info=True)
        try:
            stream.close()
        except Exception:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring error closing audio stream", exc_info=True)

    @staticmethod
    def _apply_fade(
        chunk: Any,
        is_numpy: bool,
        fade_pos: int,
        fade_total: int,
    ) -> tuple[Any, int]:
        if is_numpy:
            n = int(chunk.size)
            if n == 0:
                return chunk, fade_pos
            if fade_pos >= fade_total:
                return _np.zeros_like(chunk), fade_pos + n
            indices = _np.arange(fade_pos, fade_pos + n, dtype=_np.float32)
            gains = _np.clip(1.0 - (indices / float(fade_total)), 0.0, 1.0)
            return chunk * gains, fade_pos + n

        faded: list[float] = []
        for idx, sample in enumerate(chunk):
            pos = fade_pos + idx
            gain = 0.0 if pos >= fade_total else max(0.0, 1.0 - (pos / float(fade_total)))
            faded.append(_clamp_sample(float(sample)) * gain)
        return faded, fade_pos + len(faded)

    async def play(
        self,
        samples: Sequence[float] | Any,
        sample_rate: int,
        *,
        on_lipsync: Callable[[float], None] | None = None,
        on_progress: Callable[[float], None] | None = None,
        on_playback_start: Callable[[], Any] | None = None,
        realtime: bool = True,
    ) -> bool:
        """Play PCM samples in 20ms chunks.

        Returns ``True`` if playback finished naturally, or ``False`` if it was
        interrupted by :meth:`stop` or the output stream could not be opened.
        """
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")

        self.last_error = None
        token = _PlaybackToken()
        self._active_token = token
        stream: Any | None = None
        completed = True
        natural_completion = False
        self.lipsync_analyzer.reset()

        try:
            buf, total_samples, is_numpy = _normalize_samples(samples)
            if total_samples == 0:
                _safe_emit_void(on_playback_start)
                _safe_emit_float(on_progress, 1.0)
                return True

            chunk_size = max(1, int(sample_rate * self.chunk_ms / 1000.0))
            chunk_duration = chunk_size / float(sample_rate)

            stream_key = (self._device, sample_rate, chunk_size)
            if not self.headless and _sd is not None and _np is not None:
                self._cancel_idle_close()
                if (
                    self._cached_stream is not None
                    and self._cached_stream_key == stream_key
                    and bool(getattr(self._cached_stream, "active", True))
                ):
                    stream = self._cached_stream
                    self._cached_stream = None
                    self._cached_stream_key = None
                else:
                    if self._cached_stream is not None:
                        old_stream = self._cached_stream
                        self._cached_stream = None
                        self._cached_stream_key = None
                        await asyncio.to_thread(self._close_stream_gracefully, old_stream)
                    try:
                        stream = await asyncio.to_thread(
                            self._open_stream, sample_rate, chunk_size
                        )
                    except Exception as exc:
                        self.last_error = str(exc) or type(exc).__name__
                        stream = None
                if stream is None:
                    if not self.last_error:
                        self.last_error = "audio output stream unavailable"
                    logger.warning(
                        "Audio output stream unavailable (device=%r, sr=%d): %s",
                        self._device,
                        sample_rate,
                        self.last_error,
                    )
                    return False

            # Fire playback-start hook only after any device stream open completes
            # so timed VTS stage cues stay aligned with audible output.
            _safe_emit_void(on_playback_start)

            loop = asyncio.get_running_loop()
            next_deadline = loop.time() if stream is None and realtime else 0.0
            fade_active = False
            fade_total = 0
            fade_pos = 0

            for start in range(0, total_samples, chunk_size):
                if token.stop_requested and not fade_active:
                    if token.fade_ms <= 0:
                        completed = False
                        break
                    fade_active = True
                    fade_total = max(1, int(sample_rate * token.fade_ms / 1000.0))
                    fade_pos = 0

                end = min(total_samples, start + chunk_size)
                chunk = buf[start:end]

                if fade_active:
                    chunk, fade_pos = self._apply_fade(chunk, is_numpy, fade_pos, fade_total)

                level = self.lipsync_analyzer.compute_chunk_level(chunk)
                _safe_emit_float(on_lipsync, level)
                _safe_emit_float(on_progress, min(1.0, end / float(total_samples)))

                if stream is not None:
                    await asyncio.to_thread(self._write_stream, stream, chunk)
                elif realtime:
                    next_deadline += chunk_duration
                    sleep_for = next_deadline - loop.time()
                    if sleep_for > 0.0:
                        if not token.stop_requested:
                            with contextlib.suppress(TimeoutError):
                                await asyncio.wait_for(token.stop_event.wait(), timeout=sleep_for)
                        else:
                            await asyncio.sleep(sleep_for)
                    else:
                        await asyncio.sleep(0)
                        next_deadline = max(next_deadline, loop.time())
                else:
                    await asyncio.sleep(0)

                if fade_active and fade_pos >= fade_total:
                    completed = False
                    break

            if token.stop_requested:
                completed = False
            natural_completion = bool(completed)
            return completed
        finally:
            if stream is not None:
                if natural_completion and self.keep_stream_alive_ms > 0:
                    self._cached_stream = stream
                    self._cached_stream_key = (self._device, sample_rate, chunk_size)
                    try:
                        loop = asyncio.get_running_loop()
                        self._idle_close_handle = loop.call_later(
                            self.keep_stream_alive_ms / 1000.0,
                            self._on_idle_stream_timeout,
                        )
                    except RuntimeError:
                        self._release_cached_stream_sync(graceful=True)
                elif natural_completion:
                    await asyncio.to_thread(self._close_stream_gracefully, stream)
                else:
                    await asyncio.to_thread(self._close_stream, stream)
            self.lipsync_analyzer.reset()
            _safe_emit_float(on_lipsync, 0.0)
            if self._active_token is token:
                self._active_token = None
            token.done_event.set()
