"""STT orchestration service with anti-self-listening EchoGate."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.stt.asr import ASRBackend, create_asr
from openvts_live.stt.capture import MicStreamCapture, resample_linear
from openvts_live.stt.vad import VADBackend, create_vad

logger = logging.getLogger(__name__)

SpeechEventCallback = Callable[[StreamEvent], Awaitable[None] | None]


def _compute_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


class EchoGate:
    """Anti-self-listening gate suppressing mic frames during TTS playback and tail cooldown."""

    def __init__(
        self,
        *,
        tail_cooldown_ms: int = 350,
        barge_in_enabled: bool = False,
        barge_in_rms_threshold: float = 0.15,
        barge_in_hangover_ms: int = 600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tail_cooldown_ms = max(0, int(tail_cooldown_ms))
        self.barge_in_enabled = bool(barge_in_enabled)
        self.barge_in_rms_threshold = max(0.0, float(barge_in_rms_threshold))
        self.barge_in_hangover_ms = max(0, int(barge_in_hangover_ms))
        self._clock = clock

        self._tts_speaking = False
        self._tts_ended_at: float | None = None
        self._barge_in_until: float | None = None
        self._suppressed_chunks = 0
        self._barge_in_chunks = 0

    def set_tts_speaking(self, speaking: bool) -> bool:
        """Update TTS playback state.

        Returns ``True`` when transitioning into active TTS suppression so the
        caller can reset the VAD buffer cleanly.
        """
        new_state = bool(speaking)
        was_speaking = self._tts_speaking
        self._tts_speaking = new_state

        if new_state and not was_speaking:
            self._tts_ended_at = None
            self._barge_in_until = None
            return True
        if not new_state and was_speaking:
            self._tts_ended_at = self._clock()
            self._barge_in_until = None
        return False

    def is_in_cooldown(self) -> bool:
        """Return ``True`` while inside the post-TTS tail cooldown window."""
        if self._tts_speaking or self._tts_ended_at is None:
            return False
        elapsed_ms = (self._clock() - self._tts_ended_at) * 1000.0
        return elapsed_ms < self.tail_cooldown_ms

    def is_in_barge_in_hangover(self) -> bool:
        """Return ``True`` while an active barge-in utterance hangover window is open."""
        if self._barge_in_until is None:
            return False
        return self._clock() < self._barge_in_until

    def is_suppressed(self) -> bool:
        """Return ``True`` if incoming audio is currently gated."""
        return self._tts_speaking or self.is_in_cooldown()

    def should_accept(self, samples_16k: np.ndarray) -> tuple[bool, bool]:
        """Evaluate whether a chunk should pass to the VAD.

        Returns ``(accepted, is_barge_in)``.
        """
        if not self.is_suppressed():
            self._barge_in_until = None
            return True, False

        if self.barge_in_enabled:
            if _compute_rms(samples_16k) >= self.barge_in_rms_threshold:
                self._barge_in_chunks += 1
                self._barge_in_until = self._clock() + (self.barge_in_hangover_ms / 1000.0)
                return True, True
            if self.is_in_barge_in_hangover():
                self._barge_in_chunks += 1
                return True, True

        self._barge_in_until = None
        self._suppressed_chunks += 1
        return False, False

    def get_status(self) -> dict[str, Any]:
        """Return gate state and suppression counters."""
        return {
            "tts_speaking": self._tts_speaking,
            "in_cooldown": self.is_in_cooldown(),
            "in_barge_in_hangover": self.is_in_barge_in_hangover(),
            "suppressed": self.is_suppressed(),
            "tail_cooldown_ms": self.tail_cooldown_ms,
            "barge_in_enabled": self.barge_in_enabled,
            "barge_in_rms_threshold": self.barge_in_rms_threshold,
            "barge_in_hangover_ms": self.barge_in_hangover_ms,
            "suppressed_chunks": self._suppressed_chunks,
            "barge_in_chunks": self._barge_in_chunks,
        }


class STTService:
    """Orchestrates capture -> EchoGate -> VAD -> executor ASR -> ``StreamEvent`` emission."""

    def __init__(
        self,
        *,
        asr: ASRBackend | None = None,
        vad: VADBackend | None = None,
        capture: MicStreamCapture | None = None,
        echo_gate: EchoGate | None = None,
        on_speech_event: SpeechEventCallback | None = None,
        models_dir: str | Path | None = None,
        sample_rate: int = 16000,
        speaker_name: str = "主播",
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.speaker_name = speaker_name
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self.capture = capture
        self.echo_gate = echo_gate or EchoGate()
        self.vad: VADBackend = vad or create_vad(self.models_dir, sample_rate=self.sample_rate)
        self.asr: ASRBackend = asr or create_asr(self.models_dir, sample_rate=self.sample_rate)
        self._on_speech_event = on_speech_event

        self._running = False
        self._capture_task: asyncio.Task[None] | None = None
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._was_accepting = False
        self._segment_barge_in = False
        self._emitted_events = 0
        self._dropped_blank_count = 0

    def set_tts_speaking(self, speaking: bool) -> None:
        """Notify the echo gate of TTS playback state and reset VAD on suppression entry."""
        entered_suppression = self.echo_gate.set_tts_speaking(speaking)
        if entered_suppression:
            self.vad.reset()
            self._was_accepting = False
            self._segment_barge_in = False

    async def _dispatch_event(self, event: StreamEvent) -> None:
        callback = self._on_speech_event
        if callback is None:
            return
        try:
            result = callback(event)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("on_speech_event callback failed for event %s", event.id)

    async def _transcribe_and_emit(
        self,
        segment: np.ndarray,
        *,
        barge_in: bool,
    ) -> StreamEvent | None:
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None,
                self.asr.transcribe,
                segment,
                self.sample_rate,
            )
        except Exception:
            logger.exception("ASR transcription failed on %d-sample segment", segment.size)
            return None

        text = (result.text or "").strip()
        if not text:
            self._dropped_blank_count += 1
            return None

        duration_s = (
            float(result.duration_s)
            if result.duration_s > 0
            else float(segment.size) / float(self.sample_rate)
        )
        event = StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            user_name=self.speaker_name,
            content=text,
            metadata={
                "language": result.language,
                "emotion": result.emotion,
                "duration_s": round(duration_s, 4),
                "asr_backend": result.backend or self.asr.backend_name,
                "vad_backend": self.vad.backend_name,
                "barge_in": barge_in,
            },
        )
        audio_events = tuple(getattr(result, "audio_events", ()) or ())
        if audio_events:
            event.metadata["audio_events"] = list(audio_events)
        self._emitted_events += 1
        await self._dispatch_event(event)
        return event

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[StreamEvent]:
        """Process an incoming audio chunk through EchoGate, VAD, and ASR."""
        samples_16k = resample_linear(samples, src_rate=sample_rate, dst_rate=self.sample_rate)
        if samples_16k.size == 0:
            return []

        accepted, is_barge_in = self.echo_gate.should_accept(samples_16k)
        if not accepted:
            if self._was_accepting:
                self.vad.reset()
                self._was_accepting = False
                self._segment_barge_in = False
            return []

        self._was_accepting = True
        if is_barge_in:
            self._segment_barge_in = True

        segments = self.vad.accept_waveform(samples_16k)
        if not segments:
            return []

        barge_in_flag = self._segment_barge_in
        self._segment_barge_in = False

        emitted: list[StreamEvent] = []
        for segment in segments:
            event = await self._transcribe_and_emit(segment, barge_in=barge_in_flag)
            if event is not None:
                emitted.append(event)
        return emitted

    async def flush(self) -> list[StreamEvent]:
        """Flush buffered VAD audio and emit any remaining non-blank transcriptions."""
        segments = self.vad.flush()
        barge_in_flag = self._segment_barge_in
        self._segment_barge_in = False
        self._was_accepting = False

        emitted: list[StreamEvent] = []
        for segment in segments:
            event = await self._transcribe_and_emit(segment, barge_in=barge_in_flag)
            if event is not None:
                emitted.append(event)
        return emitted

    async def _capture_loop(self) -> None:
        assert self.capture is not None
        try:
            while self._running:
                chunk, rate = await self.capture.read_chunk()
                if not self._running:
                    break
                await self.feed_audio(chunk, sample_rate=rate)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Microphone capture loop terminated unexpectedly")

    async def start(self) -> None:
        """Start the STT service and optional microphone capture loop."""
        if self._running:
            return
        self._running = True
        if self.capture is not None:
            loop = asyncio.get_running_loop()
            try:
                self.capture.start(loop=loop)
            except Exception:
                self._running = False
                raise
            task = asyncio.create_task(self._capture_loop(), name="openvts-stt-capture")
            self._capture_task = task
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)
        logger.info(
            "Started STTService (vad=%s, asr=%s, capture=%s)",
            self.vad.backend_name,
            self.asr.backend_name,
            self.capture is not None,
        )

    async def stop(self) -> None:
        """Stop capture and cancel all background tasks cleanly."""
        if not self._running and self._capture_task is None and not self._active_tasks:
            return
        self._running = False

        if self.capture is not None:
            self.capture.stop()

        tasks = list(self._active_tasks)
        self._capture_task = None
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._active_tasks.clear()
        logger.info("Stopped STTService")

    def get_status(self) -> dict[str, Any]:
        """Return runtime diagnostics for UI/CLI health checks."""
        return {
            "running": self._running,
            "vad_backend": self.vad.backend_name,
            "asr_backend": self.asr.backend_name,
            "asr_ready": self.asr.is_ready,
            "sample_rate": self.sample_rate,
            "speaker_name": self.speaker_name,
            "emitted_events": self._emitted_events,
            "dropped_blank_count": self._dropped_blank_count,
            "echo_gate": self.echo_gate.get_status(),
            "capture": self.capture.get_status() if self.capture is not None else None,
        }


__all__ = [
    "EchoGate",
    "STTService",
]
