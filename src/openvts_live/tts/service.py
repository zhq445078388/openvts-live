"""High-level TTSService implementing the MCP ``TTSBackend`` protocol."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from openvts_live.tts.capabilities import (
    TTSCapabilities,
    TTSTier,
    get_tts_capabilities,
)
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.rich_text import (
    RichTextSegment,
    TimedStageCue,
    has_rich_text_markup,
    normalize_spoken_text,
    parse_rich_text,
    split_segments_into_chunks,
    strip_rich_text,
    synthesize_rich_text_segments_async,
)
from openvts_live.tts.speech_style import (
    SpeechStyle,
    apply_speech_style,
    normalize_speech_style,
)
from openvts_live.tts.subtitles import SubtitleBroadcaster

logger = logging.getLogger(__name__)
_CHUNK_CANCELLED = object()
_MAX_TRACKED_OUTCOMES = 128


def _wake_chunk_queue(queue: asyncio.Queue[Any] | None) -> None:
    """Guarantee a consumer blocked on ``queue.get()`` wakes up on cancellation."""
    if queue is None:
        return
    try:
        queue.put_nowait(_CHUNK_CANCELLED)
    except asyncio.QueueFull:
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(_CHUNK_CANCELLED)


@runtime_checkable
class TTSSynthesizer(Protocol):
    """Duck-typed synthesizer protocol implemented by Worker A's TTS engine."""

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
    ) -> Any:
        """Synthesize text into a ``SynthesizedAudio``-like object."""
        ...


@dataclass(slots=True)
class _UtteranceRequest:
    utterance_id: str
    text: str
    emotion: str | None
    emotion_intensity: float | None
    voice: str | None
    speed: float
    speech_style: SpeechStyle
    interrupt: bool
    generation: int
    done_future: asyncio.Future[dict[str, Any]]
    enqueued_at: float


class TTSService:
    """FIFO speech queue coordinating synthesis, playback, lip-sync, and subtitles.

    Implements ``openvts_live.mcp_server.protocols.TTSBackend``.
    """

    def __init__(
        self,
        synthesizer: TTSSynthesizer,
        player: AudioPlayer | None = None,
        subtitle_broadcaster: SubtitleBroadcaster | None = None,
        *,
        realtime: bool = True,
        progress_interval_sec: float = 0.08,
        lipsync_callback: Callable[[float], None] | None = None,
        speaking_state_callback: Callable[[bool], None] | None = None,
        voice_state_callback: Callable[[str], None] | None = None,
        subtitle_callback: Callable[[str], None] | None = None,
        stage_cue_callback: Callable[[TimedStageCue], Any] | None = None,
        voice_profile: Any | None = None,
        pitch_shift: float = 0.0,
        speaker_name: str = "",
        tts_tier: TTSTier = "low",
        tts_capabilities: TTSCapabilities | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._synthesizer = synthesizer
        # Clock for playback-start stamps (latency). Must match the orchestrator's monotonic.
        self._clock = clock
        self._tts_capabilities = (
            tts_capabilities if tts_capabilities is not None else get_tts_capabilities(tts_tier)
        )
        self._player = player if player is not None else AudioPlayer()
        self._subtitle_broadcaster = subtitle_broadcaster
        self._realtime = bool(realtime)
        self._progress_interval_sec = max(0.01, float(progress_interval_sec))

        self._lipsync_callback = lipsync_callback
        self._speaking_state_callback = speaking_state_callback
        self._voice_state_callback = voice_state_callback
        self._subtitle_callback = subtitle_callback
        self._stage_cue_callback = stage_cue_callback
        self._voice_profile = voice_profile
        self._pitch_shift = float(pitch_shift)
        self._speaker_name = speaker_name

        self._queue: deque[_UtteranceRequest] = deque()
        self._queue_event: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._synth_task: asyncio.Task[Any] | None = None
        self._active_chunk_queue: asyncio.Queue[Any] | None = None
        self._active_cue_tasks: set[asyncio.Task[None]] = set()
        self._active_done_event: asyncio.Event | None = None

        self._generation: int = 0
        self._closing: bool = False
        self._speaking: bool = False
        self._voice_state: str = "idle"
        self._current_utterance_id: str | None = None
        self._last_text: str | None = None
        self._last_emotion: str | None = None
        self._last_emotion_intensity: float | None = None
        self._last_voice: str | None = None
        self._last_speed: float = 1.0
        self._last_speech_style: SpeechStyle = "normal"
        self._last_engine: str | None = None
        self._stop_count: int = 0
        # Per-utterance final outcomes (incl. ``played_text``) for "what was actually heard".
        self._utterance_outcomes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._pending_futures: dict[str, asyncio.Future[dict[str, Any]]] = {}
        # First-audio timestamps (``self._clock``, default time.monotonic) for latency.
        self._playback_started_at: OrderedDict[str, float] = OrderedDict()
        self._start_events: dict[str, asyncio.Event] = {}
        self._dispose_lock = threading.Lock()
        self._dispose_threads: list[threading.Thread] = []

    def set_lipsync_callback(self, cb: Callable[[float], None] | None) -> None:
        """Attach or clear the synchronous lip-sync callback (e.g. VTSController)."""
        self._lipsync_callback = cb

    def set_speaking_state_callback(self, cb: Callable[[bool], None] | None) -> None:
        """Attach or clear the speaking state transition callback."""
        self._speaking_state_callback = cb

    def set_voice_state_callback(self, cb: Callable[[str], None] | None) -> None:
        """Attach or clear the granular voice state callback (idle/synthesizing/speaking)."""
        self._voice_state_callback = cb

    def set_tts_tier(self, tier: TTSTier | str) -> TTSCapabilities:
        """Update active capability metadata when settings change at runtime."""
        caps = get_tts_capabilities(tier)
        self._tts_capabilities = caps
        return caps

    def join_pending_disposes(self, timeout: float = 5.0) -> None:
        """Wait for background engine-dispose threads spawned by ``replace_synthesizer``."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._dispose_lock:
            pending = list(self._dispose_threads)
        for t in pending:
            if not t.is_alive():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            with contextlib.suppress(Exception):
                t.join(timeout=remaining)
        with self._dispose_lock:
            self._dispose_threads = [th for th in self._dispose_threads if th.is_alive()]

    def replace_synthesizer(
        self,
        synthesizer: TTSSynthesizer,
        *,
        async_close: bool = False,
    ) -> None:
        """Hot-swap the underlying synthesizer and release the previous engine's resources.

        Bumps generation and cancels any active synthesis task so an in-flight
        multi-chunk utterance cannot mix chunks from two different engines.
        When ``async_close`` is ``True`` (or an active synthesis task is in
        flight), disposes the old engine in a tracked daemon thread so the event
        loop never blocks on the cross-engine lock.
        """
        self._generation += 1
        synth_task = self._synth_task
        had_active_synth = synth_task is not None and not synth_task.done()
        if had_active_synth and synth_task is not None:
            synth_task.cancel()
        _wake_chunk_queue(self._active_chunk_queue)
        self._cancel_active_cue_tasks()

        old = self._synthesizer
        self._synthesizer = synthesizer
        if old is not None and old is not synthesizer:
            unload_fn = getattr(old, "close", None) or getattr(old, "unload", None)
            if callable(unload_fn):
                if async_close or had_active_synth:
                    def _close_bg(fn: Any = unload_fn) -> None:
                        with contextlib.suppress(Exception):
                            fn()

                    t = threading.Thread(
                        target=_close_bg,
                        name="openvts-tts-dispose",
                        daemon=True,
                    )
                    with self._dispose_lock:
                        self._dispose_threads = [
                            th for th in self._dispose_threads if th.is_alive()
                        ]
                        self._dispose_threads.append(t)
                    t.start()
                else:
                    with contextlib.suppress(Exception):
                        unload_fn()

    def set_subtitle_callback(self, cb: Callable[[str], None] | None) -> None:
        """Attach or clear the live spoken subtitle text callback."""
        self._subtitle_callback = cb

    def set_stage_cue_callback(self, cb: Callable[[TimedStageCue], Any] | None) -> None:
        """Attach or clear the frame-aligned VTS stage-cue callback."""
        self._stage_cue_callback = cb

    def _cancel_active_cue_tasks(self) -> None:
        for task in list(self._active_cue_tasks):
            if not task.done():
                task.cancel()

    async def _dispatch_stage_cue(
        self,
        cue: TimedStageCue,
        generation: int,
    ) -> None:
        try:
            if cue.offset_sec > 0.0:
                await asyncio.sleep(cue.offset_sec)
            if generation != self._generation or self._closing:
                return
            cb = self._stage_cue_callback
            if cb is None:
                return
            outcome = cb(cue)
            if inspect.isawaitable(outcome):
                await outcome
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("TTSService stage_cue callback raised an exception")

    def set_subtitle_broadcaster(self, broadcaster: SubtitleBroadcaster | None) -> None:
        """Attach or clear the OBS WebSocket ``SubtitleBroadcaster``."""
        self._subtitle_broadcaster = broadcaster

    def set_active_voice_profile(
        self,
        profile: Any | None,
        pitch_shift: float = 0.0,
        speaker_name: str = "",
    ) -> None:
        """Update the active voice profile, pitch shift, and subtitle speaker label."""
        self._voice_profile = profile
        self._pitch_shift = float(pitch_shift)
        self._speaker_name = speaker_name

    def _emit_lipsync(self, level: float) -> None:
        cb = self._lipsync_callback
        if cb is None:
            return
        try:
            cb(max(0.0, min(1.0, float(level))))
        except Exception:
            logger.exception("TTSService lipsync callback raised an exception")

    def _set_speaking(self, speaking: bool) -> None:
        if self._speaking == speaking:
            return
        self._speaking = speaking
        cb = self._speaking_state_callback
        if cb is None:
            return
        try:
            cb(speaking)
        except Exception:
            logger.exception("TTSService speaking_state callback raised an exception")

    def _set_voice_state(self, state: str) -> None:
        if self._voice_state == state:
            return
        self._voice_state = state
        cb = self._voice_state_callback
        if cb is None:
            return
        try:
            cb(state)
        except Exception:
            logger.exception("TTSService voice_state callback raised an exception")

    def _emit_subtitle(self, text: str) -> None:
        cb = self._subtitle_callback
        if cb is None:
            return
        try:
            cb(text)
        except Exception:
            logger.exception("TTSService subtitle callback raised an exception")

    def _ensure_worker_started(self) -> None:
        if self._queue_event is None:
            self._queue_event = asyncio.Event()
        if self._worker_task is None or self._worker_task.done():
            self._closing = False
            self._worker_task = asyncio.create_task(
                self._worker_loop(),
                name="openvts-tts-worker",
            )

    async def start(self) -> None:
        """Start the background FIFO TTS worker loop."""
        self._ensure_worker_started()

    async def close(self) -> None:
        """Stop active speech, drain pending utterances, and shut down the worker."""
        self._closing = True
        await self.stop(fade_ms=0)

        worker = self._worker_task
        self._worker_task = None
        if worker is not None:
            if not worker.done():
                worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Error while shutting down TTSService worker")

        self._drain_queue(reason="closed")
        for utterance_id, fut in list(self._pending_futures.items()):
            self._resolve_future(
                fut,
                {
                    "ok": True,
                    "utterance_id": utterance_id,
                    "emotion_intensity": None,
                    "completed": False,
                    "interrupted": True,
                    "status": "closed",
                },
            )
        self._current_utterance_id = None
        self._emit_lipsync(0.0)
        self._set_speaking(False)
        self._set_voice_state("idle")
        synth_close = getattr(self._synthesizer, "close", None)
        if callable(synth_close):
            try:
                await asyncio.wait_for(asyncio.to_thread(synth_close), timeout=5.0)
            except TimeoutError:
                logger.warning("Timed out waiting for TTS synthesizer close()")
            except Exception:
                logger.exception("Error while closing TTS synthesizer")
        await asyncio.to_thread(self.join_pending_disposes)

    def _resolve_future(self, fut: asyncio.Future[dict[str, Any]], payload: dict[str, Any]) -> None:
        if "played_text" not in payload:
            payload["played_text"] = (
                strip_rich_text(str(payload.get("text") or ""))
                if payload.get("completed")
                else ""
            )
        utterance_id = payload.get("utterance_id")
        if isinstance(utterance_id, str) and utterance_id:
            self._pending_futures.pop(utterance_id, None)
            start_event = self._start_events.pop(utterance_id, None)
            if start_event is not None:
                start_event.set()  # wake start waiters even if audio never started
            if utterance_id not in self._utterance_outcomes:
                self._utterance_outcomes[utterance_id] = {
                    "utterance_id": utterance_id,
                    "status": payload.get("status"),
                    "completed": bool(payload.get("completed")),
                    "interrupted": bool(payload.get("interrupted")),
                    "played_text": str(payload.get("played_text") or ""),
                    "text": str(payload.get("text") or ""),
                }
                while len(self._utterance_outcomes) > _MAX_TRACKED_OUTCOMES:
                    self._utterance_outcomes.popitem(last=False)
        if not fut.done():
            fut.set_result(payload)

    def get_utterance_outcome(self, utterance_id: str) -> dict[str, Any] | None:
        """Return the final outcome of a finished utterance, or ``None`` while pending/unknown.

        The outcome carries ``completed`` / ``interrupted`` / ``status`` and ``played_text``:
        the plain text that was actually played (chunk-level granularity, plus a
        proportional share of the chunk that was cut off).
        """
        outcome = self._utterance_outcomes.get(utterance_id)
        return dict(outcome) if outcome is not None else None

    async def wait_utterance(
        self,
        utterance_id: str,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Await an utterance's final outcome (``None`` on timeout or unknown id)."""
        known = self.get_utterance_outcome(utterance_id)
        if known is not None:
            return known
        fut = self._pending_futures.get(utterance_id)
        if fut is None:
            return None
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
        except TimeoutError:
            return None
        return self.get_utterance_outcome(utterance_id)

    def get_playback_started_at(self, utterance_id: str) -> float | None:
        """``self._clock()`` (default ``time.monotonic``) when the utterance's first audio
        started playing, else ``None``."""
        return self._playback_started_at.get(utterance_id)

    async def wait_playback_start(
        self,
        utterance_id: str,
        timeout: float | None = None,
    ) -> float | None:
        """Await the first audio of an utterance; ``None`` if it ended/was dropped unplayed,
        timed out, or the id is unknown."""
        started = self._playback_started_at.get(utterance_id)
        if started is not None:
            return started
        event = self._start_events.get(utterance_id)
        if event is None:
            return None
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except TimeoutError:
            return None
        return self._playback_started_at.get(utterance_id)

    def _mark_playback_started(self, utterance_id: str) -> None:
        if utterance_id in self._playback_started_at:
            return
        self._playback_started_at[utterance_id] = self._clock()
        while len(self._playback_started_at) > _MAX_TRACKED_OUTCOMES:
            self._playback_started_at.popitem(last=False)
        event = self._start_events.get(utterance_id)
        if event is not None:
            event.set()

    def _drain_queue(self, reason: str = "interrupted") -> int:
        cleared = 0
        while self._queue:
            item = self._queue.popleft()
            self._resolve_future(
                item.done_future,
                {
                    "ok": True,
                    "utterance_id": item.utterance_id,
                    "text": item.text,
                    "emotion": item.emotion,
                    "emotion_intensity": item.emotion_intensity,
                    "voice": item.voice,
                    "speed": item.speed,
                    "speech_style": item.speech_style,
                    "completed": False,
                    "interrupted": True,
                    "status": reason,
                    "played_text": "",
                },
            )
            cleared += 1
        return cleared

    async def speak(
        self,
        text: str,
        emotion: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        interrupt: bool = False,
        wait_done: bool = False,
        speech_style: SpeechStyle = "normal",
        emotion_intensity: float | None = None,
    ) -> dict[str, Any]:
        """Synthesize and play speech audio via the FIFO queue."""
        resolved_style = normalize_speech_style(speech_style)
        from openvts_live.tts.cosyvoice_prosody import clamp_emotion_intensity

        clamped_intensity: float | None = None
        if emotion_intensity is not None:
            clamped_intensity = clamp_emotion_intensity(emotion_intensity)
        cleaned = text.strip()
        if not cleaned:
            return {
                "ok": False,
                "error": "Empty text",
                "utterance_id": None,
                "queued": False,
                "queue_size": len(self._queue),
            }

        self._ensure_worker_started()

        if interrupt:
            await self.stop(fade_ms=80)

        loop = asyncio.get_running_loop()
        utterance_id = f"utt_{uuid.uuid4().hex[:8]}"
        req = _UtteranceRequest(
            utterance_id=utterance_id,
            text=cleaned,
            emotion=emotion,
            emotion_intensity=clamped_intensity,
            voice=voice,
            speed=float(speed),
            speech_style=resolved_style,
            interrupt=bool(interrupt),
            generation=self._generation,
            done_future=loop.create_future(),
            enqueued_at=time.monotonic(),
        )
        self._pending_futures[utterance_id] = req.done_future
        self._start_events[utterance_id] = asyncio.Event()
        self._queue.append(req)
        assert self._queue_event is not None
        self._queue_event.set()

        if wait_done:
            return await req.done_future

        return {
            "ok": True,
            "utterance_id": utterance_id,
            "queued": True,
            "queue_size": len(self._queue),
            "text": cleaned,
            "emotion": emotion,
            "emotion_intensity": clamped_intensity,
            "voice": voice,
            "speed": float(speed),
            "speech_style": resolved_style,
            "interrupt": bool(interrupt),
            "wait_done": False,
        }

    async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
        """Interrupt active playback, clear pending queue, and clear subtitles."""
        self._generation += 1
        self._stop_count += 1
        fade = max(0, int(fade_ms))
        cleared = self._drain_queue(reason="interrupted")

        synth_task = self._synth_task
        if synth_task is not None and not synth_task.done():
            synth_task.cancel()
            cancel_fn = getattr(self._synthesizer, "cancel_inflight", None)
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()
        _wake_chunk_queue(self._active_chunk_queue)
        self._cancel_active_cue_tasks()

        await self._player.stop(fade_ms=fade)

        active_done = self._active_done_event
        if active_done is not None and asyncio.current_task() is not self._worker_task:
            wait_timeout = max(0.5, (fade / 1000.0) + 0.5)
            try:
                await asyncio.wait_for(active_done.wait(), timeout=wait_timeout)
            except TimeoutError:
                logger.warning("Timed out waiting for active utterance to finish stopping")

        self._emit_lipsync(0.0)
        self._set_speaking(False)
        self._set_voice_state("idle")
        await asyncio.to_thread(self.join_pending_disposes)

        if self._subtitle_broadcaster is not None:
            await self._subtitle_broadcaster.publish("subtitle_clear")

        return {
            "ok": True,
            "stopped": True,
            "fade_ms": fade,
            "cleared": cleared,
        }

    async def get_status(self) -> dict[str, Any]:
        """Return current TTS playback, queue, and subtitle status."""
        status: dict[str, Any] = {
            "speaking": self._speaking,
            "voice_state": self._voice_state,
            "queue_size": len(self._queue),
            "current_utterance_id": self._current_utterance_id,
            "last_text": self._last_text,
            "last_emotion": self._last_emotion,
            "last_emotion_intensity": self._last_emotion_intensity,
            "last_voice": self._last_voice,
            "last_speed": self._last_speed,
            "last_speech_style": self._last_speech_style,
            "last_engine": self._last_engine,
            "tts_tier": self._tts_capabilities.tier,
            "stop_count": self._stop_count,
            "speaker": self._speaker_name,
            "device": self._player.device,
            "headless": self._player.headless,
            "subtitle_clients": (
                self._subtitle_broadcaster.client_count
                if self._subtitle_broadcaster is not None
                else 0
            ),
            "backend": "tts_service",
        }
        rt_fn = getattr(self._synthesizer, "runtime_status", None)
        if callable(rt_fn):
            with contextlib.suppress(Exception):
                status["engine_status"] = rt_fn()
        return status

    async def _worker_loop(self) -> None:
        assert self._queue_event is not None
        while not self._closing:
            if not self._queue:
                self._queue_event.clear()
                if not self._queue:
                    self._set_speaking(False)
                    self._set_voice_state("idle")
                    await self._queue_event.wait()
                    continue

            req = self._queue.popleft()
            await self._process_utterance(req)

    def _synthesizer_supports_kwarg(self, kwarg: str) -> bool:
        with contextlib.suppress(TypeError, ValueError):
            sig_params = inspect.signature(self._synthesizer.synthesize_async).parameters
            return kwarg in sig_params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )
        return False

    def _synthesizer_supports_emotion(self) -> bool:
        return self._synthesizer_supports_kwarg("emotion")

    def _synthesizer_supports_emotion_intensity(self) -> bool:
        return self._synthesizer_supports_kwarg("emotion_intensity")
    async def _synthesize_chunk(
        self,
        chunk_segs: list[RichTextSegment],
        req: _UtteranceRequest,
        *,
        is_rich: bool,
        synthesizer: TTSSynthesizer | None = None,
    ) -> tuple[Any, int, float, str, str, list[TimedStageCue], int]:
        """Synthesize a single chunk (rich or plain) and return normalized audio metadata."""
        active_synth = synthesizer if synthesizer is not None else self._synthesizer
        if is_rich:
            audio = await synthesize_rich_text_segments_async(
                active_synth,
                chunk_segs,
                voice_profile=self._voice_profile,
                voice_id=req.voice,
                base_speed=req.speed,
                base_pitch_shift=self._pitch_shift,
                base_speech_style=req.speech_style,
                base_emotion=req.emotion,
                base_emotion_intensity=req.emotion_intensity,
            )
            samples = audio.samples
            sample_rate = int(audio.sample_rate)
            duration_sec = float(getattr(audio, "duration_sec", 0.0) or 0.0)
            engine_name = str(getattr(audio, "engine_name", "") or "")
            voice_id = str(getattr(audio, "voice_id", "") or req.voice or "")
            stage_cues = list(getattr(audio, "stage_cues", []) or [])
            plain_len = len(str(getattr(audio, "plain_text", "") or ""))
            return samples, sample_rate, duration_sec, engine_name, voice_id, stage_cues, plain_len

        raw_chunk_text = "".join(seg.text for seg in chunk_segs if seg.kind == "text")
        spoken_plain = normalize_spoken_text(raw_chunk_text) or raw_chunk_text
        synth_kwargs: dict[str, Any] = {
            "voice_profile": self._voice_profile,
            "voice_id": req.voice,
            "speed": req.speed,
            "pitch_shift": self._pitch_shift,
        }
        if req.emotion and self._synthesizer_supports_kwarg("emotion"):
            synth_kwargs["emotion"] = req.emotion
        if req.emotion_intensity is not None and self._synthesizer_supports_emotion_intensity():
            synth_kwargs["emotion_intensity"] = req.emotion_intensity
        audio = await active_synth.synthesize_async(spoken_plain, **synth_kwargs)
        samples = audio.samples
        sample_rate = int(audio.sample_rate)
        if req.speech_style != "normal":
            samples = apply_speech_style(samples, sample_rate, req.speech_style)
        duration_sec = float(getattr(audio, "duration_sec", 0.0) or 0.0)
        engine_name = str(getattr(audio, "engine_name", "") or "")
        voice_id = str(getattr(audio, "voice_id", "") or req.voice or "")
        return samples, sample_rate, duration_sec, engine_name, voice_id, [], len(raw_chunk_text)

    async def _process_utterance(self, req: _UtteranceRequest) -> None:
        if req.generation != self._generation:
            self._resolve_future(
                req.done_future,
                {
                    "ok": True,
                    "utterance_id": req.utterance_id,
                    "text": req.text,
                    "emotion": req.emotion,
                    "emotion_intensity": req.emotion_intensity,
                    "voice": req.voice,
                    "speed": req.speed,
                    "speech_style": req.speech_style,
                    "completed": False,
                    "interrupted": True,
                    "status": "interrupted",
                },
            )
            return

        done_event = asyncio.Event()
        self._active_done_event = done_event
        self._current_utterance_id = req.utterance_id
        self._last_text = req.text
        self._last_emotion = req.emotion
        self._last_emotion_intensity = req.emotion_intensity
        self._last_voice = req.voice
        self._last_speed = req.speed
        self._last_speech_style = req.speech_style

        progress_tasks: set[asyncio.Task[None]] = set()
        cue_tasks: set[asyncio.Task[None]] = set()
        total_duration_sec = 0.0
        total_cues_count = 0
        engine_name = ""
        voice_id = req.voice or ""
        interrupted = False
        is_rich = has_rich_text_markup(req.text)
        parsed_segments = parse_rich_text(req.text)
        if self._tts_capabilities.supports_streaming:
            chunks = split_segments_into_chunks(parsed_segments)
            if not chunks:
                chunks = [parsed_segments]
        else:
            chunks = [parsed_segments]
        chunk_char_counts = [
            max(1, sum(len(s.text) for s in c if s.kind == "text")) for c in chunks
        ]
        total_chars = max(1, sum(chunk_char_counts))
        display_text = strip_rich_text(req.text)
        producer_task: asyncio.Task[None] | None = None
        chunk_plain_texts = ["".join(s.text for s in c if s.kind == "text") for c in chunks]
        played_chunk_count = 0
        current_play_idx: int | None = None
        current_fraction = 0.0

        def _played_text_so_far() -> str:
            parts = list(chunk_plain_texts[:played_chunk_count])
            if (
                current_play_idx is not None
                and current_play_idx >= played_chunk_count
                and current_fraction > 0.0
            ):
                partial = chunk_plain_texts[current_play_idx]
                parts.append(partial[: int(len(partial) * min(1.0, current_fraction))])
            return "".join(parts).strip()

        supports_start_hook = False
        with contextlib.suppress(TypeError, ValueError):
            sig_params = inspect.signature(self._player.play).parameters
            supports_start_hook = "on_playback_start" in sig_params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )

        try:
            self._set_voice_state("synthesizing")

            chunk_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
            self._active_chunk_queue = chunk_queue
            utterance_synth = self._synthesizer

            async def _produce_chunks() -> None:
                for idx, chunk_segs in enumerate(chunks):
                    if req.generation != self._generation or self._closing:
                        _wake_chunk_queue(chunk_queue)
                        return
                    try:
                        payload = await self._synthesize_chunk(
                            chunk_segs,
                            req,
                            is_rich=is_rich,
                            synthesizer=utterance_synth,
                        )
                    except asyncio.CancelledError:
                        _wake_chunk_queue(chunk_queue)
                        raise
                    except Exception as exc:
                        await chunk_queue.put((idx, None, exc))
                        return
                    if req.generation != self._generation or self._closing:
                        _wake_chunk_queue(chunk_queue)
                        return
                    await chunk_queue.put((idx, payload, None))

            producer_task = asyncio.create_task(
                _produce_chunks(),
                name=f"tts-producer-{req.utterance_id}",
            )
            self._synth_task = producer_task

            broadcaster = self._subtitle_broadcaster
            loop = asyncio.get_running_loop()
            chars_completed = 0
            last_pub_time = time.monotonic()
            last_pub_fraction = 0.0
            playback_started_once = False
            subtitle_started = False
            stable_est_total_dur = 0.0
            completed_all = True

            for chunk_idx in range(len(chunks)):
                try:
                    item = await chunk_queue.get()
                except asyncio.CancelledError:
                    if self._closing:
                        raise
                    interrupted = True
                    completed_all = False
                    break

                if item is _CHUNK_CANCELLED:
                    interrupted = True
                    completed_all = False
                    break

                _cidx, payload, err = item

                if err is not None:
                    logger.exception(
                        "TTS synthesis failed for utterance %s (chunk %d)",
                        req.utterance_id,
                        chunk_idx,
                        exc_info=err,
                    )
                    if subtitle_started and broadcaster is not None:
                        with contextlib.suppress(TimeoutError, Exception):
                            await asyncio.wait_for(
                                broadcaster.publish("subtitle_clear"),
                                timeout=0.5,
                            )
                    self._resolve_future(
                        req.done_future,
                        {
                            "ok": False,
                            "utterance_id": req.utterance_id,
                            "text": req.text,
                            "emotion": req.emotion,
                            "emotion_intensity": req.emotion_intensity,
                            "voice": voice_id or req.voice,
                            "speed": req.speed,
                            "speech_style": req.speech_style,
                            "error": str(err),
                            "completed": False,
                            "interrupted": False,
                            "status": "error",
                            "played_text": _played_text_so_far(),
                        },
                    )
                    return

                if req.generation != self._generation or self._closing:
                    if subtitle_started and broadcaster is not None:
                        with contextlib.suppress(TimeoutError, Exception):
                            await asyncio.wait_for(
                                broadcaster.publish("subtitle_clear"),
                                timeout=0.5,
                            )
                    interrupted = True
                    completed_all = False
                    break

                assert payload is not None
                (
                    samples,
                    sample_rate,
                    chunk_dur,
                    chunk_engine,
                    chunk_voice_id,
                    chunk_cues,
                    _chunk_plain_len,
                ) = payload
                engine_name = chunk_engine or engine_name
                voice_id = chunk_voice_id or voice_id
                self._last_engine = engine_name or None
                if voice_id:
                    self._last_voice = voice_id
                total_duration_sec += chunk_dur
                total_cues_count += len(chunk_cues)

                if (
                    engine_name == "synthetic-fallback"
                    and not bool(getattr(self._player, "headless", False))
                ):
                    if subtitle_started and broadcaster is not None:
                        with contextlib.suppress(TimeoutError, Exception):
                            await asyncio.wait_for(
                                broadcaster.publish("subtitle_clear"),
                                timeout=0.5,
                            )
                    ready_fn = getattr(self._synthesizer, "is_real_model_ready", None)
                    model_ready = bool(ready_fn()) if callable(ready_fn) else False
                    if model_ready:
                        msg = "语音合成暂时失败，请稍后重试。"
                        err_status = "error"
                    else:
                        msg = "尚未下载或未能加载语音模型，请先下载语音包后再播放语音。"
                        err_status = "model_missing"
                    logger.warning(
                        "Skipping non-speech fallback playback (%s): %s",
                        err_status,
                        msg,
                    )
                    self._resolve_future(
                        req.done_future,
                        {
                            "ok": False,
                            "utterance_id": req.utterance_id,
                            "text": req.text,
                            "emotion": req.emotion,
                            "emotion_intensity": req.emotion_intensity,
                            "voice": voice_id or req.voice,
                            "speed": req.speed,
                            "speech_style": req.speech_style,
                            "engine_name": engine_name,
                            "error": msg,
                            "completed": False,
                            "interrupted": False,
                            "status": err_status,
                            "played_text": _played_text_so_far(),
                        },
                    )
                    return

                if chunk_idx == 0:
                    stable_est_total_dur = (
                        chunk_dur * (float(total_chars) / float(chunk_char_counts[0]))
                        if len(chunks) > 1 and chunk_dur > 0.0
                        else chunk_dur
                    )
                    if broadcaster is not None and display_text:
                        await broadcaster.publish(
                            "subtitle_start",
                            text=display_text,
                            emotion=req.emotion,
                            speaker=self._speaker_name,
                            progress=0.0,
                            duration_sec=stable_est_total_dur,
                        )
                        subtitle_started = True
                    if req.generation != self._generation or self._closing:
                        if subtitle_started and broadcaster is not None:
                            with contextlib.suppress(TimeoutError, Exception):
                                await asyncio.wait_for(
                                    broadcaster.publish("subtitle_clear"),
                                    timeout=0.5,
                                )
                        interrupted = True
                        completed_all = False
                        break
                    if display_text:
                        self._emit_subtitle(display_text)

                chunk_base_chars = chars_completed
                chunk_weight = chunk_char_counts[chunk_idx]

                def _make_progress_cb(
                    base_chars: int = chunk_base_chars,
                    weight: int = chunk_weight,
                    est_dur: float = stable_est_total_dur,
                ) -> Callable[[float], None]:
                    def on_progress(fraction: float) -> None:
                        nonlocal last_pub_time, last_pub_fraction, current_fraction
                        if req.generation == self._generation:
                            current_fraction = max(current_fraction, float(fraction))
                        if (
                            broadcaster is None
                            or not display_text
                            or req.generation != self._generation
                        ):
                            return
                        overall = (float(base_chars) + float(fraction) * float(weight)) / float(
                            total_chars
                        )
                        overall = max(0.0, min(1.0, overall))
                        if overall <= 0.0 or overall >= 1.0:
                            return
                        now = time.monotonic()
                        if (
                            overall - last_pub_fraction < 0.25
                            and now - last_pub_time < self._progress_interval_sec
                        ):
                            return
                        last_pub_time = now
                        last_pub_fraction = overall
                        task = loop.create_task(
                            broadcaster.publish(
                                "subtitle_progress",
                                text=display_text,
                                emotion=req.emotion,
                                speaker=self._speaker_name,
                                progress=overall,
                                duration_sec=est_dur,
                            )
                        )
                        progress_tasks.add(task)
                        task.add_done_callback(progress_tasks.discard)

                    return on_progress

                cues_started = False

                def _make_start_hook(
                    cues_for_chunk: list[TimedStageCue] = chunk_cues,
                ) -> Callable[[], None]:
                    def _on_start() -> None:
                        nonlocal cues_started, playback_started_once
                        if req.generation != self._generation or self._closing:
                            return
                        if not playback_started_once:
                            playback_started_once = True
                            self._mark_playback_started(req.utterance_id)
                            self._set_voice_state("speaking")
                            self._set_speaking(True)
                        if cues_started or not cues_for_chunk or self._stage_cue_callback is None:
                            return
                        cues_started = True
                        for cue in cues_for_chunk:
                            cue_task = loop.create_task(
                                self._dispatch_stage_cue(cue, req.generation),
                                name=f"tts-cue-{req.utterance_id}",
                            )
                            cue_tasks.add(cue_task)
                            self._active_cue_tasks.add(cue_task)
                            cue_task.add_done_callback(cue_tasks.discard)
                            cue_task.add_done_callback(self._active_cue_tasks.discard)

                    return _on_start

                on_start_hook = _make_start_hook()
                play_kwargs: dict[str, Any] = {
                    "on_lipsync": self._emit_lipsync,
                    "on_progress": _make_progress_cb(),
                    "realtime": self._realtime,
                }
                if supports_start_hook:
                    play_kwargs["on_playback_start"] = on_start_hook
                else:
                    on_start_hook()

                current_play_idx = chunk_idx
                current_fraction = 0.0
                completed = await self._player.play(
                    samples,
                    sample_rate,
                    **play_kwargs,
                )
                chars_completed += chunk_weight

                if not completed or req.generation != self._generation or self._closing:
                    interrupted = True
                    completed_all = False
                    break
                played_chunk_count = chunk_idx + 1
                current_play_idx = None

            if progress_tasks:
                await asyncio.gather(*list(progress_tasks), return_exceptions=True)

            if completed_all and req.generation == self._generation and not self._closing:
                if cue_tasks:
                    await asyncio.gather(*list(cue_tasks), return_exceptions=True)
                # Re-check generation in case stop() landed during the final cue gather.
                if req.generation == self._generation and not self._closing:
                    if broadcaster is not None and display_text:
                        await broadcaster.publish(
                            "subtitle_end",
                            text=display_text,
                            emotion=req.emotion,
                            speaker=self._speaker_name,
                            progress=1.0,
                            duration_sec=total_duration_sec,
                        )
                    self._resolve_future(
                        req.done_future,
                        {
                            "ok": True,
                            "utterance_id": req.utterance_id,
                            "text": req.text,
                            "display_text": display_text,
                            "emotion": req.emotion,
                            "emotion_intensity": req.emotion_intensity,
                            "voice": voice_id or req.voice,
                            "speed": req.speed,
                            "speech_style": req.speech_style,
                            "duration_sec": total_duration_sec,
                            "engine": engine_name,
                            "stage_cues_count": total_cues_count,
                            "chunks_count": len(chunks),
                            "completed": True,
                            "interrupted": False,
                            "status": "completed",
                        },
                    )
                else:
                    interrupted = True
                    self._resolve_future(
                        req.done_future,
                        {
                            "ok": True,
                            "utterance_id": req.utterance_id,
                            "text": req.text,
                            "display_text": display_text,
                            "emotion": req.emotion,
                            "emotion_intensity": req.emotion_intensity,
                            "voice": voice_id or req.voice,
                            "speed": req.speed,
                            "speech_style": req.speech_style,
                            "duration_sec": total_duration_sec,
                            "engine": engine_name,
                            "stage_cues_count": total_cues_count,
                            "chunks_count": len(chunks),
                            "completed": False,
                            "interrupted": True,
                            "status": "interrupted",
                            "played_text": _played_text_so_far(),
                        },
                    )
            else:
                interrupted = True
                self._resolve_future(
                    req.done_future,
                    {
                        "ok": True,
                        "utterance_id": req.utterance_id,
                        "text": req.text,
                        "display_text": display_text,
                        "emotion": req.emotion,
                        "emotion_intensity": req.emotion_intensity,
                        "voice": voice_id or req.voice,
                        "speed": req.speed,
                        "speech_style": req.speech_style,
                        "duration_sec": total_duration_sec,
                        "engine": engine_name,
                        "stage_cues_count": total_cues_count,
                        "chunks_count": len(chunks),
                        "completed": False,
                        "interrupted": True,
                        "status": "interrupted",
                        "played_text": _played_text_so_far(),
                    },
                )
        finally:
            if producer_task is not None and not producer_task.done():
                producer_task.cancel()
            if producer_task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer_task
            if cue_tasks:
                for task in list(cue_tasks):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*list(cue_tasks), return_exceptions=True)
            if progress_tasks:
                for task in list(progress_tasks):
                    task.cancel()
                await asyncio.gather(*list(progress_tasks), return_exceptions=True)
            self._synth_task = None
            self._active_chunk_queue = None
            self._current_utterance_id = None
            self._emit_lipsync(0.0)
            if interrupted or not self._queue or self._closing:
                self._set_speaking(False)
                self._set_voice_state("idle")
            if self._active_done_event is done_event:
                self._active_done_event = None
            done_event.set()
