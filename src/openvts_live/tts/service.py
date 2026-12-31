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
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from openvts_live.tts.capabilities import (
    TTSCapabilities,
    TTSTier,
    get_tts_capabilities,
)
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.rich_text import (
    RichTextSegment,
    TimedStageCue,
    _as_mono_f32,
    _effective_segment_params,
    _synthesizer_accepts_emotion,
    _synthesizer_accepts_kwarg,
    _synthesizer_handles_native_emotion,
    _synthesizer_handles_native_style,
    group_rich_text_segments,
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
_WARNING_DEDUP_COOLDOWN_SEC = 30.0
_MAX_TRACKED_WARNINGS = 32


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
    prebaked_audio: tuple[Any, int, float, str] | None = None


@dataclass(slots=True)
class _PreparedUtterance:
    req: _UtteranceRequest
    chunks: list[list[RichTextSegment]]
    chunk_char_counts: list[int]
    chunk_plain_texts: list[str]
    display_text: str
    is_rich: bool
    chunk_queue: asyncio.Queue[Any]
    voice_profile: Any = None
    pitch_shift: float = 0.0
    speaker_name: str = ""
    prebaked: bool = False
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    space_event: asyncio.Event = field(default_factory=asyncio.Event)
    synth_task: asyncio.Task[Any] | None = None
    synthesizer: Any = None
    stream_stop_event: threading.Event = field(default_factory=threading.Event)
    stream_thread: threading.Thread | None = None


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
        warning_callback: Callable[[str], None] | None = None,
        subtitle_callback: Callable[[str], None] | None = None,
        stage_cue_callback: Callable[[TimedStageCue], Any] | None = None,
        voice_profile: Any | None = None,
        pitch_shift: float = 0.0,
        speaker_name: str = "",
        tts_tier: TTSTier = "low",
        tts_capabilities: TTSCapabilities | None = None,
        prefetch_maxsize: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._synthesizer = synthesizer
        # Clock for playback-start stamps (latency). Must match the orchestrator's monotonic.
        self._clock = clock
        self._tts_capabilities = (
            tts_capabilities if tts_capabilities is not None else get_tts_capabilities(tts_tier)
        )
        self._explicit_prefetch_maxsize: int | None = (
            max(0, int(prefetch_maxsize)) if prefetch_maxsize is not None else None
        )
        self._player = player if player is not None else AudioPlayer()
        self._subtitle_broadcaster = subtitle_broadcaster
        self._realtime = bool(realtime)
        self._progress_interval_sec = max(0.01, float(progress_interval_sec))

        self._lipsync_callback = lipsync_callback
        self._speaking_state_callback = speaking_state_callback
        self._voice_state_callback = voice_state_callback
        self._warning_callback = warning_callback
        self._subtitle_callback = subtitle_callback
        self._stage_cue_callback = stage_cue_callback
        self._voice_profile = voice_profile
        self._pitch_shift = float(pitch_shift)
        self._speaker_name = speaker_name

        self._queue: deque[_UtteranceRequest] = deque()
        self._prepared_queue: deque[_PreparedUtterance] = deque()
        self._queue_event: asyncio.Event | None = None
        self._prepared_available_event: asyncio.Event | None = None
        self._prepared_space_event: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._producer_task: asyncio.Task[None] | None = None
        self._synth_task: asyncio.Task[Any] | None = None
        self._active_chunk_queue: asyncio.Queue[Any] | None = None
        self._active_cue_tasks: set[asyncio.Task[None]] = set()
        self._active_done_event: asyncio.Event | None = None
        self._consumer_busy: bool = False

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
        self._last_warning: str = ""
        self._warnings_count: int = 0
        self._emitted_warnings: OrderedDict[str, float] = OrderedDict()
        self._utterance_warnings: dict[str, list[str]] = {}
        self._truncated_chunks: set[tuple[str, int]] = set()
        self._stop_count: int = 0
        # Per-utterance final outcomes (incl. ``played_text``) for "what was actually heard".
        self._utterance_outcomes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._pending_futures: dict[str, asyncio.Future[dict[str, Any]]] = {}
        # First-audio timestamps (``self._clock``, default time.monotonic) for latency.
        self._playback_started_at: OrderedDict[str, float] = OrderedDict()
        self._start_events: dict[str, asyncio.Event] = {}
        self._dispose_lock = threading.Lock()
        self._dispose_threads: list[threading.Thread] = []

    @property
    def prefetch_maxsize(self) -> int:
        """Effective cross-utterance lookahead bound (0 disables cross-utterance prefetch)."""
        if self._explicit_prefetch_maxsize is not None:
            return self._explicit_prefetch_maxsize
        return 2 if self._tts_capabilities.supports_streaming else 0

    def set_lipsync_callback(self, cb: Callable[[float], None] | None) -> None:
        """Attach or clear the synchronous lip-sync callback (e.g. VTSController)."""
        self._lipsync_callback = cb

    def set_speaking_state_callback(self, cb: Callable[[bool], None] | None) -> None:
        """Attach or clear the speaking state transition callback."""
        self._speaking_state_callback = cb

    def set_voice_state_callback(self, cb: Callable[[str], None] | None) -> None:
        """Attach or clear the granular voice state callback (idle/synthesizing/speaking)."""
        self._voice_state_callback = cb

    def set_warning_callback(self, cb: Callable[[str], None] | None) -> None:
        """Attach or clear the deduplicated live synthesis warning callback."""
        self._warning_callback = cb

    def _record_utterance_warning(self, utterance_id: str, warning: str) -> None:
        cleaned = str(warning or "").strip()
        if not cleaned:
            return
        bucket = self._utterance_warnings.setdefault(utterance_id, [])
        if cleaned not in bucket:
            bucket.append(cleaned)
        self._last_warning = cleaned
        self._warnings_count += 1
        now = time.monotonic()
        last_sent = self._emitted_warnings.get(cleaned)
        if last_sent is not None and (now - last_sent) < _WARNING_DEDUP_COOLDOWN_SEC:
            return
        self._emitted_warnings[cleaned] = now
        self._emitted_warnings.move_to_end(cleaned)
        while len(self._emitted_warnings) > _MAX_TRACKED_WARNINGS:
            self._emitted_warnings.popitem(last=False)
        logger.warning("TTS synthesis warning (utterance=%s): %s", utterance_id, cleaned)
        cb = self._warning_callback
        if cb is not None:
            with contextlib.suppress(Exception):
                cb(cleaned)

    def _pop_utterance_warnings(self, utterance_id: str) -> list[str]:
        return self._utterance_warnings.pop(utterance_id, [])

    def _clear_utterance_diagnostics(self, utterance_id: str) -> None:
        self._utterance_warnings.pop(utterance_id, None)
        self._truncated_chunks = {
            key for key in self._truncated_chunks if key[0] != utterance_id
        }

    def set_tts_tier(self, tier: TTSTier | str) -> TTSCapabilities:
        """Update active capability metadata when settings change at runtime."""
        caps = get_tts_capabilities(tier)
        self._tts_capabilities = caps
        if self._prepared_space_event is not None:
            self._prepared_space_event.set()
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
        self._emitted_warnings.clear()
        self._drain_prepared_queue(reason="interrupted")
        synth_task = self._synth_task
        had_active_synth = synth_task is not None and not synth_task.done()
        if had_active_synth and synth_task is not None:
            synth_task.cancel()
        _wake_chunk_queue(self._active_chunk_queue)
        self._cancel_active_cue_tasks()
        if self._prepared_space_event is not None:
            self._prepared_space_event.set()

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
        """Update the active voice profile, pitch shift, and subtitle speaker label.

        Invalidates any queued/prefetched audio and cancels in-flight synthesis
        generated under the previous voice profile so stale audio cannot play or
        mix across chunks of the same utterance.
        """
        self._voice_profile = profile
        self._pitch_shift = float(pitch_shift)
        self._speaker_name = speaker_name
        self._emitted_warnings.clear()
        self._generation += 1
        self._drain_queue(reason="interrupted")
        self._drain_prepared_queue(reason="interrupted")

        synth_task = self._synth_task
        if synth_task is not None and not synth_task.done():
            synth_task.cancel()
            cancel_fn = (
                getattr(self._synthesizer, "cancel_inflight", None)
                if self._closing
                else (
                    getattr(self._synthesizer, "soft_cancel_inflight", None)
                    or getattr(self._synthesizer, "cancel_inflight", None)
                )
            )
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()
        _wake_chunk_queue(self._active_chunk_queue)
        self._cancel_active_cue_tasks()
        if self._prepared_space_event is not None:
            self._prepared_space_event.set()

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
        if self._prepared_available_event is None:
            self._prepared_available_event = asyncio.Event()
        if self._prepared_space_event is None:
            self._prepared_space_event = asyncio.Event()
            self._prepared_space_event.set()
        if self._producer_task is None or self._producer_task.done():
            self._closing = False
            self._producer_task = asyncio.create_task(
                self._synth_producer_loop(),
                name="openvts-tts-synth-producer",
            )
        if self._worker_task is None or self._worker_task.done():
            self._closing = False
            self._worker_task = asyncio.create_task(
                self._worker_loop(),
                name="openvts-tts-worker",
            )

    async def start(self) -> None:
        """Start the background FIFO TTS producer and playback worker loops."""
        self._ensure_worker_started()

    async def close(self) -> None:
        """Stop active speech, drain pending utterances, and shut down workers."""
        self._closing = True
        await self.stop(fade_ms=0)

        producer = self._producer_task
        self._producer_task = None
        if producer is not None:
            if not producer.done():
                producer.cancel()
            try:
                await producer
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Error while shutting down TTSService synth producer")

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
        self._drain_prepared_queue(reason="closed")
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
        self._consumer_busy = False
        self._emit_lipsync(0.0)
        self._set_speaking(False)
        self._set_voice_state("idle")
        player_close = getattr(self._player, "close", None)
        if callable(player_close):
            with contextlib.suppress(Exception):
                outcome = player_close()
                if inspect.isawaitable(outcome):
                    await outcome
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

    def _drain_prepared_queue(self, reason: str = "interrupted") -> int:
        cleared = 0
        while self._prepared_queue:
            prepared = self._prepared_queue.popleft()
            _wake_chunk_queue(prepared.chunk_queue)
            item = prepared.req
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
        if self._active_done_event is None:
            self._consumer_busy = False
        if self._prepared_space_event is not None:
            self._prepared_space_event.set()
        return cleared

    async def speak_prebaked(
        self,
        samples: Any,
        sample_rate: int,
        *,
        display_text: str = "",
        emotion: str | None = None,
        voice: str | None = None,
        interrupt: bool = False,
        wait_done: bool = False,
        engine_name: str = "prebaked",
    ) -> dict[str, Any]:
        """Queue pre-synthesized PCM samples directly for 0ms-synthesis playback."""
        sr = int(sample_rate)
        if sr <= 0:
            return {
                "ok": False,
                "error": "Invalid sample_rate",
                "utterance_id": None,
                "queued": False,
                "queue_size": len(self._queue) + len(self._prepared_queue),
            }
        n_samples = int(getattr(samples, "size", len(samples)))
        if n_samples <= 0:
            return {
                "ok": False,
                "error": "Empty audio",
                "utterance_id": None,
                "queued": False,
                "queue_size": len(self._queue) + len(self._prepared_queue),
            }

        self._ensure_worker_started()
        if interrupt:
            await self.stop(fade_ms=80)

        loop = asyncio.get_running_loop()
        utterance_id = f"utt_{uuid.uuid4().hex[:8]}"
        duration_sec = float(n_samples) / float(sr)
        cleaned_display = (display_text or "").strip()
        req = _UtteranceRequest(
            utterance_id=utterance_id,
            text=cleaned_display,
            emotion=emotion,
            emotion_intensity=None,
            voice=voice,
            speed=1.0,
            speech_style="normal",
            interrupt=bool(interrupt),
            generation=self._generation,
            done_future=loop.create_future(),
            enqueued_at=time.monotonic(),
            prebaked_audio=(samples, sr, duration_sec, str(engine_name or "prebaked")),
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
            "prebaked": True,
            "queue_size": len(self._queue) + len(self._prepared_queue),
            "text": cleaned_display,
            "emotion": emotion,
            "voice": voice,
            "duration_sec": duration_sec,
            "interrupt": bool(interrupt),
            "wait_done": False,
        }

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
            "queue_size": len(self._queue) + len(self._prepared_queue),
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
        """Interrupt active playback, clear pending & prefetched queues, and clear subtitles."""
        self._generation += 1
        self._stop_count += 1
        fade = max(0, int(fade_ms))
        cleared = self._drain_queue(reason="interrupted")
        cleared += self._drain_prepared_queue(reason="interrupted")

        synth_task = self._synth_task
        if synth_task is not None and not synth_task.done():
            synth_task.cancel()
            cancel_fn = (
                getattr(self._synthesizer, "cancel_inflight", None)
                if self._closing
                else (
                    getattr(self._synthesizer, "soft_cancel_inflight", None)
                    or getattr(self._synthesizer, "cancel_inflight", None)
                )
            )
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()
        _wake_chunk_queue(self._active_chunk_queue)
        self._cancel_active_cue_tasks()
        if self._prepared_space_event is not None:
            self._prepared_space_event.set()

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
            "queue_size": len(self._queue) + len(self._prepared_queue),
            "prefetch_queue_size": len(self._prepared_queue),
            "prefetch_maxsize": self.prefetch_maxsize,
            "current_utterance_id": self._current_utterance_id,
            "last_text": self._last_text,
            "last_emotion": self._last_emotion,
            "last_emotion_intensity": self._last_emotion_intensity,
            "last_voice": self._last_voice,
            "last_speed": self._last_speed,
            "last_speech_style": self._last_speech_style,
            "last_engine": self._last_engine,
            "last_warning": self._last_warning,
            "warnings_count": self._warnings_count,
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

    def _build_prepared_utterance(self, req: _UtteranceRequest) -> _PreparedUtterance:
        snapshot_profile = self._voice_profile
        snapshot_pitch = self._pitch_shift
        snapshot_speaker = self._speaker_name
        if req.prebaked_audio is not None:
            samples, sample_rate, duration_sec, engine_name = req.prebaked_audio
            display_text = strip_rich_text(req.text) if req.text else ""
            chunk_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
            payload = (
                samples,
                sample_rate,
                duration_sec,
                engine_name,
                req.voice or "",
                [],
                len(display_text),
            )
            chunk_queue.put_nowait((0, payload, None))
            return _PreparedUtterance(
                req=req,
                chunks=[[]],
                chunk_char_counts=[max(1, len(display_text))],
                chunk_plain_texts=[display_text],
                display_text=display_text,
                is_rich=False,
                chunk_queue=chunk_queue,
                voice_profile=snapshot_profile,
                pitch_shift=snapshot_pitch,
                speaker_name=snapshot_speaker,
                prebaked=True,
            )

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
        chunk_plain_texts = ["".join(s.text for s in c if s.kind == "text") for c in chunks]
        display_text = strip_rich_text(req.text)
        # Bound intra-utterance lookahead to avoid eagerly generating an entire long
        # utterance ahead of playback while keeping chunk-0 play + chunk-1 prefetch overlap.
        chunk_queue = asyncio.Queue(maxsize=2)
        return _PreparedUtterance(
            req=req,
            chunks=chunks,
            chunk_char_counts=chunk_char_counts,
            chunk_plain_texts=chunk_plain_texts,
            display_text=display_text,
            is_rich=is_rich,
            chunk_queue=chunk_queue,
            voice_profile=snapshot_profile,
            pitch_shift=snapshot_pitch,
            speaker_name=snapshot_speaker,
            prebaked=False,
        )

    def _can_prefetch_next(self) -> bool:
        limit = self.prefetch_maxsize
        if limit <= 0:
            return not self._consumer_busy and len(self._prepared_queue) == 0
        return len(self._prepared_queue) < limit

    async def _synth_producer_loop(self) -> None:
        """Single-worker synthesis producer enforcing bounded lookahead and 1x concurrency."""
        assert self._queue_event is not None
        assert self._prepared_available_event is not None
        assert self._prepared_space_event is not None
        while not self._closing:
            if not self._queue:
                self._queue_event.clear()
                if not self._queue:
                    await self._queue_event.wait()
                    continue

            if not self._can_prefetch_next():
                self._prepared_space_event.clear()
                if not self._can_prefetch_next():
                    await self._prepared_space_event.wait()
                    continue

            if not self._queue:
                continue
            req = self._queue.popleft()
            if req.generation != self._generation or self._closing:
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
                        "played_text": "",
                    },
                )
                continue

            prepared = self._build_prepared_utterance(req)
            if self.prefetch_maxsize <= 0:
                self._consumer_busy = True
            utterance_synth = self._synthesizer
            prepared.synthesizer = utterance_synth
            self._prepared_queue.append(prepared)
            self._prepared_available_event.set()

            if prepared.prebaked:
                # Already populated; yield once so consumer can start immediately.
                await asyncio.sleep(0)
                continue

            for idx, chunk_segs in enumerate(prepared.chunks):
                if (
                    req.generation != self._generation
                    or self._closing
                    or prepared.stop_event.is_set()
                ):
                    _wake_chunk_queue(prepared.chunk_queue)
                    break
                if self._can_stream_chunk(
                    utterance_synth,
                    req=req,
                    prepared=prepared,
                    chunk_segs=chunk_segs,
                ):
                    synth_call = asyncio.create_task(
                        self._stream_chunk_to_queue(
                            chunk_segs,
                            req,
                            prepared=prepared,
                            chunk_idx=idx,
                            synthesizer=utterance_synth,
                        ),
                        name=f"tts-stream-{req.utterance_id}-{idx}",
                    )
                    self._synth_task = synth_call
                    prepared.synth_task = synth_call
                    try:
                        await synth_call
                    except asyncio.CancelledError:
                        _wake_chunk_queue(prepared.chunk_queue)
                        if self._closing:
                            raise
                        break
                    except Exception as exc:
                        if (
                            req.generation == self._generation
                            and not self._closing
                            and not prepared.stop_event.is_set()
                        ):
                            await self._put_chunk_if_current(prepared, (idx, None, exc))
                        else:
                            _wake_chunk_queue(prepared.chunk_queue)
                        break
                    finally:
                        if self._synth_task is synth_call:
                            self._synth_task = None
                        if prepared.synth_task is synth_call:
                            prepared.synth_task = None
                    if (
                        req.generation != self._generation
                        or self._closing
                        or prepared.stop_event.is_set()
                    ):
                        _wake_chunk_queue(prepared.chunk_queue)
                        break
                    continue

                synth_call = asyncio.create_task(
                    self._synthesize_chunk(
                        chunk_segs,
                        req,
                        chunk_idx=idx,
                        is_rich=prepared.is_rich,
                        synthesizer=utterance_synth,
                        voice_profile=prepared.voice_profile,
                        pitch_shift=prepared.pitch_shift,
                    ),
                    name=f"tts-synth-{req.utterance_id}-{idx}",
                )
                self._synth_task = synth_call
                prepared.synth_task = synth_call
                try:
                    payload = await synth_call
                except asyncio.CancelledError:
                    _wake_chunk_queue(prepared.chunk_queue)
                    if self._closing:
                        raise
                    break
                except Exception as exc:
                    if (
                        req.generation == self._generation
                        and not self._closing
                        and not prepared.stop_event.is_set()
                    ):
                        await self._put_chunk_if_current(prepared, (idx, None, exc))
                    else:
                        _wake_chunk_queue(prepared.chunk_queue)
                    break
                finally:
                    if self._synth_task is synth_call:
                        self._synth_task = None
                    if prepared.synth_task is synth_call:
                        prepared.synth_task = None

                if (
                    req.generation != self._generation
                    or self._closing
                    or prepared.stop_event.is_set()
                ):
                    _wake_chunk_queue(prepared.chunk_queue)
                    break
                if not await self._put_chunk_if_current(prepared, (idx, payload, None)):
                    _wake_chunk_queue(prepared.chunk_queue)
                    break

    def _abort_prepared_utterance(
        self, prepared: _PreparedUtterance, *, cancel_synthesizer: bool = True
    ) -> None:
        """Stop only this utterance's producer/in-flight chunk without affecting later ones."""
        already_stopped = prepared.stop_event.is_set()
        prepared.stop_event.set()
        prepared.stream_stop_event.set()
        prepared.space_event.set()
        task = prepared.synth_task
        if task is not None and not task.done():
            task.cancel()
        if (
            cancel_synthesizer
            and not already_stopped
            and prepared.stream_thread is not None
            and prepared.synthesizer
        ):
            cancel_fn = getattr(prepared.synthesizer, "soft_cancel_inflight", None)
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()
        while not prepared.chunk_queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                prepared.chunk_queue.get_nowait()

    def _can_stream_chunk(
        self,
        synthesizer: Any,
        *,
        req: _UtteranceRequest,
        prepared: _PreparedUtterance,
        chunk_segs: list[RichTextSegment],
    ) -> bool:
        """Return True when ``synthesizer`` can stream sub-chunks directly to the player."""
        _ = chunk_segs
        if not self._tts_capabilities.supports_streaming:
            return False
        if not callable(getattr(synthesizer, "synthesize_stream", None)):
            return False
        check_fn = getattr(synthesizer, "supports_incremental_streaming", None)
        if prepared.is_rich:
            # Rich-text chunks handle per-group DSP fallback inside _stream_chunk_to_queue.
            if callable(check_fn):
                try:
                    return bool(check_fn(pitch_shift=0.0, speech_style="normal"))
                except TypeError:
                    return bool(check_fn())
            return True
        if callable(check_fn):
            try:
                return bool(
                    check_fn(
                        pitch_shift=prepared.pitch_shift,
                        speech_style=req.speech_style,
                    )
                )
            except TypeError:
                return bool(check_fn())
        return abs(prepared.pitch_shift) < 1e-3 and req.speech_style == "normal"

    async def _run_sync_stream_into_queue(
        self,
        synthesizer: Any,
        text: str,
        synth_kwargs: dict[str, Any],
        *,
        prepared: _PreparedUtterance,
        chunk_idx: int,
        sub_idx_start: int,
        gain: float = 1.0,
        leading_cues: list[TimedStageCue] | None = None,
        inline_cues: list[tuple[int, RichTextSegment]] | None = None,
        total_visible_chars: int = 0,
        is_last_in_chunk: bool = True,
        default_sr: int = 24000,
    ) -> tuple[int, int, int, str, str, bool]:
        """Bridge a synchronous ``synthesize_stream`` iterator into ``chunk_queue``."""
        req = prepared.req
        loop = asyncio.get_running_loop()
        # Bounded handoff queue keeps backpressure tight without blocking the event loop.
        bridge_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=2)
        space_evt = asyncio.Event()
        stop_evt = prepared.stream_stop_event
        gen_token = req.generation

        def _is_cancelled() -> bool:
            return (
                stop_evt.is_set()
                or prepared.stop_event.is_set()
                or self._closing
                or gen_token != self._generation
            )

        def _push(kind: str, val: Any) -> bool:
            while not _is_cancelled():
                fut = asyncio.run_coroutine_threadsafe(
                    self._bounded_bridge_put(
                        bridge_q, (kind, val), prepared, space_evt=space_evt
                    ),
                    loop,
                )
                try:
                    return bool(fut.result(timeout=0.5))
                except TimeoutError:
                    fut.cancel()
                    continue
                except Exception:
                    return False
            return False

        def _producer() -> None:
            try:
                gen = synthesizer.synthesize_stream(
                    text,
                    cancel_check=_is_cancelled,
                    **synth_kwargs,
                )
                for chunk in gen:
                    if _is_cancelled():
                        break
                    if not _push("chunk", chunk):
                        break
                _push("done", None)
            except Exception as exc:
                if not _is_cancelled():
                    _push("err", exc)
                else:
                    _push("done", None)

        thread = threading.Thread(
            target=_producer,
            daemon=True,
            name=f"tts-stream-src-{req.utterance_id}-{chunk_idx}",
        )
        prepared.stream_thread = thread
        thread.start()

        sub_idx = sub_idx_start
        last_sr = default_sr
        emitted_samples = 0
        engine_name = ""
        voice_id = req.voice or ""
        truncated = False
        pending_cues = list(leading_cues or ())
        first_emitted = False

        async def _emit_item(
            item_chunk: Any,
            *,
            final_flag: bool,
        ) -> None:
            nonlocal sub_idx, last_sr, emitted_samples, engine_name, voice_id, truncated
            nonlocal pending_cues, first_emitted
            samples = _as_mono_f32(getattr(item_chunk, "samples", np.zeros(0, dtype=np.float32)))
            if abs(gain - 1.0) > 1e-3 and samples.size > 0:
                samples = np.clip(samples * float(gain), -1.0, 1.0).astype(np.float32, copy=False)
            sr = int(getattr(item_chunk, "sample_rate", last_sr) or last_sr)
            last_sr = sr
            dur = float(samples.size) / float(sr) if sr > 0 else 0.0
            engine_name = str(getattr(item_chunk, "engine_name", "") or engine_name)
            chunk_truncated = bool(getattr(item_chunk, "truncated", False))
            if chunk_truncated:
                truncated = True
                self._truncated_chunks.add((req.utterance_id, int(chunk_idx)))
            for warn in tuple(getattr(item_chunk, "warnings", ()) or ()):
                self._record_utterance_warning(req.utterance_id, str(warn))

            cues_here: list[TimedStageCue] = []
            if pending_cues:
                cues_here.extend(pending_cues)
                pending_cues = []
            if not first_emitted and inline_cues:
                # Emit inline cues immediately on first valid chunk with modest ratio delay
                # so VTS stays responsive during streaming (no waiting for whole sentence).
                denom = max(1, total_visible_chars)
                for char_pos, cue_seg in inline_cues:
                    ratio = max(0.0, min(1.0, float(char_pos) / float(denom)))
                    est_delay = round(ratio * max(dur, 0.25), 3)
                    cues_here.append(
                        TimedStageCue(
                            offset_sec=est_delay,
                            kind=cue_seg.cue_kind or "emotion",
                            name=str(cue_seg.cue_name),
                            intensity=cue_seg.cue_intensity,
                            duration=cue_seg.cue_duration,
                        )
                    )
            first_emitted = True
            emitted_samples += int(samples.size)
            payload = (
                samples,
                sr,
                dur,
                engine_name,
                voice_id,
                cues_here,
                len(text) if final_flag else 0,
            )
            sub_meta = {
                "sub_idx": sub_idx,
                "is_last": final_flag,
                "stream_truncated": chunk_truncated,
                "elapsed_sec": float(getattr(item_chunk, "elapsed_sec", 0.0) or 0.0),
            }
            sub_idx += 1
            await self._put_chunk_if_current(prepared, (chunk_idx, payload, None, sub_meta))

        try:
            while not _is_cancelled():
                kind, val = await bridge_q.get()
                space_evt.set()
                if kind == "err":
                    raise val
                if kind == "done":
                    if is_last_in_chunk:
                        # Guarantee consumer exits chunk loop even if zero audio arrived.
                        empty_payload = (
                            np.zeros(0, dtype=np.float32),
                            last_sr,
                            0.0,
                            engine_name,
                            voice_id,
                            pending_cues,
                            0,
                        )
                        pending_cues = []
                        await self._put_chunk_if_current(
                            prepared,
                            (
                                chunk_idx,
                                empty_payload,
                                None,
                                {
                                    "sub_idx": sub_idx,
                                    "is_last": True,
                                    "stream_truncated": truncated,
                                    "elapsed_sec": 0.0,
                                },
                            ),
                        )
                        sub_idx += 1
                    break
                # Emit each sub-chunk immediately so the player starts before later chunks finish.
                val_final = bool(getattr(val, "is_final", False)) and is_last_in_chunk
                await _emit_item(val, final_flag=val_final)
                if val_final:
                    break
        finally:
            space_evt.set()
            if _is_cancelled():
                stop_evt.set()
            # Bounded serial cleanup so the next utterance does not race a winding-down stream.
            if thread.is_alive():
                await asyncio.to_thread(thread.join, 2.0)
            if prepared.stream_thread is thread:
                prepared.stream_thread = None
        return sub_idx, last_sr, emitted_samples, engine_name, voice_id, truncated

    async def _bounded_bridge_put(
        self,
        bridge_q: asyncio.Queue[tuple[str, Any]],
        item: tuple[str, Any],
        prepared: _PreparedUtterance,
        space_evt: asyncio.Event | None = None,
    ) -> bool:
        while not prepared.stop_event.is_set() and not self._closing:
            if space_evt is not None:
                space_evt.clear()
            try:
                bridge_q.put_nowait(item)
                return True
            except asyncio.QueueFull:
                if space_evt is not None:
                    try:
                        await asyncio.wait_for(space_evt.wait(), timeout=0.05)
                    except TimeoutError:
                        continue
                else:
                    await asyncio.sleep(0.01)
        return False

    async def _stream_chunk_to_queue(
        self,
        chunk_segs: list[RichTextSegment],
        req: _UtteranceRequest,
        *,
        prepared: _PreparedUtterance,
        chunk_idx: int,
        synthesizer: Any,
    ) -> None:
        """Stream one plain or rich-text chunk incrementally into ``prepared.chunk_queue``."""
        active_profile = prepared.voice_profile
        active_pitch = prepared.pitch_shift
        gen_token = req.generation

        def _is_cancelled() -> bool:
            return (
                gen_token != self._generation
                or self._closing
                or prepared.stop_event.is_set()
                or prepared.stream_stop_event.is_set()
            )

        if not prepared.is_rich:
            raw_chunk_text = "".join(seg.text for seg in chunk_segs if seg.kind == "text")
            spoken_plain = normalize_spoken_text(raw_chunk_text) or raw_chunk_text
            synth_kwargs: dict[str, Any] = {
                "voice_profile": active_profile,
                "voice_id": req.voice,
                "speed": req.speed,
                "pitch_shift": active_pitch,
            }
            if req.emotion:
                synth_kwargs["emotion"] = req.emotion
            if req.emotion_intensity is not None:
                synth_kwargs["emotion_intensity"] = req.emotion_intensity
            await self._run_sync_stream_into_queue(
                synthesizer,
                spoken_plain,
                synth_kwargs,
                prepared=prepared,
                chunk_idx=chunk_idx,
                sub_idx_start=0,
                is_last_in_chunk=True,
                default_sr=int(getattr(synthesizer, "default_sample_rate", 24000) or 24000),
            )
            return

        # Rich-text incremental streaming: preserve exact order of cues, pauses, and groups.
        grouped = group_rich_text_segments(
            chunk_segs,
            synthesizer=synthesizer,
            voice_profile=active_profile,
            voice_id=req.voice,
        )
        pass_emotion = _synthesizer_accepts_emotion(synthesizer)
        pass_emotion_intensity = _synthesizer_accepts_kwarg(synthesizer, "emotion_intensity")
        handles_native_emotion = _synthesizer_handles_native_emotion(
            synthesizer,
            voice_profile=active_profile,
            voice_id=req.voice,
        )
        check_fn = getattr(synthesizer, "supports_incremental_streaming", None)
        sub_idx = 0
        last_sr = int(getattr(synthesizer, "default_sample_rate", 24000) or 24000)
        pending_cues: list[TimedStageCue] = []
        last_engine = ""

        # Filter out pure cues into lookahead so we know which item truly ends the chunk.
        for gi, (item_kind, item_payload) in enumerate(grouped):
            if _is_cancelled():
                break
            is_last_item = gi == len(grouped) - 1
            if item_kind == "cue":
                pending_cues.append(
                    TimedStageCue(
                        offset_sec=0.0,
                        kind=item_payload.cue_kind or "emotion",
                        name=str(item_payload.cue_name),
                        intensity=item_payload.cue_intensity,
                        duration=item_payload.cue_duration,
                    )
                )
                if is_last_item:
                    empty_payload = (
                        np.zeros(0, dtype=np.float32),
                        last_sr,
                        0.0,
                        last_engine,
                        req.voice or "",
                        pending_cues,
                        0,
                    )
                    pending_cues = []
                    await self._put_chunk_if_current(
                        prepared,
                        (
                            chunk_idx,
                            empty_payload,
                            None,
                            {
                                "sub_idx": sub_idx,
                                "is_last": True,
                                "stream_truncated": False,
                                "elapsed_sec": 0.0,
                            },
                        ),
                    )
                    sub_idx += 1
                continue

            if item_kind == "pause":
                pause_sec = float(item_payload)
                n_zero = max(1, int(round(pause_sec * last_sr)))
                pause_payload = (
                    np.zeros(n_zero, dtype=np.float32),
                    last_sr,
                    pause_sec,
                    last_engine,
                    req.voice or "",
                    pending_cues,
                    0,
                )
                pending_cues = []
                await self._put_chunk_if_current(
                    prepared,
                    (
                        chunk_idx,
                        pause_payload,
                        None,
                        {
                            "sub_idx": sub_idx,
                            "is_last": is_last_item,
                            "stream_truncated": False,
                            "elapsed_sec": 0.0,
                        },
                    ),
                )
                sub_idx += 1
                continue

            raw_text, seg_style_obj, inline_cues, total_visible_chars = item_payload
            spoken = normalize_spoken_text(raw_text)
            if not spoken:
                for _pos, cue_seg in inline_cues:
                    pending_cues.append(
                        TimedStageCue(
                            offset_sec=0.0,
                            kind=cue_seg.cue_kind or "emotion",
                            name=str(cue_seg.cue_name),
                            intensity=cue_seg.cue_intensity,
                            duration=cue_seg.cue_duration,
                        )
                    )
                continue

            volume, speed, pitch_shift, seg_style, stress = _effective_segment_params(
                seg_style_obj,
                base_speed=req.speed,
                base_pitch_shift=active_pitch,
                base_speech_style=req.speech_style,
                apply_emotion_prosody=not handles_native_emotion,
            )
            style_handled_natively = _synthesizer_handles_native_style(
                synthesizer,
                seg_style,
                voice_profile=active_profile,
                voice_id=req.voice,
            )
            dsp_style = "normal" if style_handled_natively else seg_style
            synth_kwargs = {
                "voice_profile": active_profile,
                "voice_id": req.voice,
                "speed": speed,
                "pitch_shift": pitch_shift,
            }
            if pass_emotion:
                seg_emotion = seg_style_obj.emotion or req.emotion
                if seg_emotion:
                    synth_kwargs["emotion"] = seg_emotion
            if pass_emotion_intensity:
                seg_intensity = (
                    seg_style_obj.emotion_intensity
                    if seg_style_obj.emotion_intensity is not None
                    else req.emotion_intensity
                )
                if seg_intensity is not None:
                    synth_kwargs["emotion_intensity"] = seg_intensity
            if style_handled_natively:
                synth_kwargs["speaking_style"] = seg_style

            group_streamable = (
                not stress
                and abs(pitch_shift) < 1e-3
                and dsp_style == "normal"
                and (
                    bool(check_fn(pitch_shift=pitch_shift, speech_style=dsp_style))
                    if callable(check_fn)
                    else True
                )
            )
            if group_streamable:
                sub_idx, last_sr, _n, eng_name, _vid, trunc = (
                    await self._run_sync_stream_into_queue(
                        synthesizer,
                        spoken,
                        synth_kwargs,
                        prepared=prepared,
                        chunk_idx=chunk_idx,
                        sub_idx_start=sub_idx,
                        gain=volume,
                        leading_cues=pending_cues,
                        inline_cues=inline_cues,
                        total_visible_chars=total_visible_chars,
                        is_last_in_chunk=is_last_item,
                        default_sr=last_sr,
                    )
                )
                pending_cues = []
                last_engine = eng_name or last_engine
                if trunc:
                    break
            else:
                # Buffered fallback for DSP modifiers (pitch shift / speech style / stress)
                # so we never introduce seam clicks by applying DSP per tiny chunk.
                self._record_utterance_warning(
                    req.utterance_id,
                    "当前富文本段含变调/特效风格/重音，已自动切回整段合成以防逐块接缝杂音。",
                )
                audio = await synthesize_rich_text_segments_async(
                    synthesizer,
                    [
                        RichTextSegment(kind="text", text=raw_text, style=seg_style_obj),
                    ],
                    voice_profile=active_profile,
                    voice_id=req.voice,
                    base_speed=req.speed,
                    base_pitch_shift=active_pitch,
                    base_speech_style=req.speech_style,
                    base_emotion=req.emotion,
                    base_emotion_intensity=req.emotion_intensity,
                    cancel_check=_is_cancelled,
                )
                for warn in tuple(getattr(audio, "warnings", ()) or ()):
                    self._record_utterance_warning(req.utterance_id, str(warn))
                if bool(getattr(audio, "truncated", False)):
                    self._truncated_chunks.add((req.utterance_id, int(chunk_idx)))
                last_sr = int(getattr(audio, "sample_rate", last_sr) or last_sr)
                last_engine = str(getattr(audio, "engine_name", "") or last_engine)
                dur = float(getattr(audio, "duration_sec", 0.0) or 0.0)
                cues_here = list(pending_cues)
                pending_cues = []
                if inline_cues:
                    denom = max(1, total_visible_chars)
                    for char_pos, cue_seg in inline_cues:
                        ratio = max(0.0, min(1.0, float(char_pos) / float(denom)))
                        cues_here.append(
                            TimedStageCue(
                                offset_sec=round(ratio * max(dur, 0.25), 3),
                                kind=cue_seg.cue_kind or "emotion",
                                name=str(cue_seg.cue_name),
                                intensity=cue_seg.cue_intensity,
                                duration=cue_seg.cue_duration,
                            )
                        )
                payload = (
                    audio.samples,
                    last_sr,
                    dur,
                    last_engine,
                    str(getattr(audio, "voice_id", "") or req.voice or ""),
                    cues_here,
                    len(raw_text),
                )
                await self._put_chunk_if_current(
                    prepared,
                    (
                        chunk_idx,
                        payload,
                        None,
                        {
                            "sub_idx": sub_idx,
                            "is_last": is_last_item,
                            "stream_truncated": bool(getattr(audio, "truncated", False)),
                            "elapsed_sec": 0.0,
                        },
                    ),
                )
                sub_idx += 1

    async def _put_chunk_if_current(
        self,
        prepared: _PreparedUtterance,
        item: tuple[int, Any, BaseException | None],
    ) -> bool:
        """Enqueue a synthesized chunk only while this utterance remains active."""
        while (
            prepared.req.generation == self._generation
            and not self._closing
            and not prepared.stop_event.is_set()
        ):
            try:
                prepared.chunk_queue.put_nowait(item)
                return True
            except asyncio.QueueFull:
                prepared.space_event.clear()
                if (
                    prepared.req.generation != self._generation
                    or self._closing
                    or prepared.stop_event.is_set()
                ):
                    return False
                if not prepared.chunk_queue.full():
                    continue
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(prepared.space_event.wait(), timeout=0.05)
        return False

    async def _worker_loop(self) -> None:
        assert self._prepared_available_event is not None
        assert self._prepared_space_event is not None
        while not self._closing:
            if not self._prepared_queue:
                self._prepared_available_event.clear()
                if not self._prepared_queue:
                    if not self._queue:
                        self._set_speaking(False)
                        self._set_voice_state("idle")
                    await self._prepared_available_event.wait()
                    continue

            prepared = self._prepared_queue.popleft()
            self._consumer_busy = True
            if self.prefetch_maxsize > 0:
                self._prepared_space_event.set()
            try:
                await self._play_prepared_utterance(prepared)
            finally:
                self._consumer_busy = False
                self._prepared_space_event.set()

    def _synthesizer_supports_kwarg(self, kwarg: str) -> bool:
        synth_async = getattr(self._synthesizer, "synthesize_async", None)
        if not callable(synth_async):
            return False
        with contextlib.suppress(TypeError, ValueError):
            sig_params = inspect.signature(synth_async).parameters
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
        chunk_idx: int = 0,
        is_rich: bool,
        synthesizer: TTSSynthesizer | None = None,
        voice_profile: Any = _CHUNK_CANCELLED,
        pitch_shift: float | None = None,
    ) -> tuple[Any, int, float, str, str, list[TimedStageCue], int]:
        """Synthesize a single chunk (rich or plain) and return normalized audio metadata."""
        active_synth = synthesizer if synthesizer is not None else self._synthesizer
        active_profile = (
            self._voice_profile if voice_profile is _CHUNK_CANCELLED else voice_profile
        )
        active_pitch = self._pitch_shift if pitch_shift is None else float(pitch_shift)
        gen_token = req.generation

        def _is_cancelled() -> bool:
            return gen_token != self._generation or self._closing

        if is_rich:
            audio = await synthesize_rich_text_segments_async(
                active_synth,
                chunk_segs,
                voice_profile=active_profile,
                voice_id=req.voice,
                base_speed=req.speed,
                base_pitch_shift=active_pitch,
                base_speech_style=req.speech_style,
                base_emotion=req.emotion,
                base_emotion_intensity=req.emotion_intensity,
                cancel_check=_is_cancelled,
            )
            for warn in tuple(getattr(audio, "warnings", ()) or ()):
                self._record_utterance_warning(req.utterance_id, str(warn))
            if bool(getattr(audio, "truncated", False)):
                self._truncated_chunks.add((req.utterance_id, int(chunk_idx)))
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
            "voice_profile": active_profile,
            "voice_id": req.voice,
            "speed": req.speed,
            "pitch_shift": active_pitch,
        }
        if req.emotion and self._synthesizer_supports_kwarg("emotion"):
            synth_kwargs["emotion"] = req.emotion
        if req.emotion_intensity is not None and self._synthesizer_supports_emotion_intensity():
            synth_kwargs["emotion_intensity"] = req.emotion_intensity
        if self._synthesizer_supports_kwarg("cancel_check"):
            synth_kwargs["cancel_check"] = _is_cancelled
        audio = await active_synth.synthesize_async(spoken_plain, **synth_kwargs)
        for warn in tuple(getattr(audio, "warnings", ()) or ()):
            self._record_utterance_warning(req.utterance_id, str(warn))
        if bool(getattr(audio, "truncated", False)):
            self._truncated_chunks.add((req.utterance_id, int(chunk_idx)))
        samples = audio.samples
        sample_rate = int(audio.sample_rate)
        if req.speech_style != "normal":
            samples = apply_speech_style(samples, sample_rate, req.speech_style)
        duration_sec = float(getattr(audio, "duration_sec", 0.0) or 0.0)
        engine_name = str(getattr(audio, "engine_name", "") or "")
        voice_id = str(getattr(audio, "voice_id", "") or req.voice or "")
        return samples, sample_rate, duration_sec, engine_name, voice_id, [], len(raw_chunk_text)

    async def _play_prepared_utterance(self, prepared: _PreparedUtterance) -> None:
        req = prepared.req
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
                    "played_text": "",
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
        chunks = prepared.chunks
        chunk_char_counts = prepared.chunk_char_counts
        total_chars = max(1, sum(chunk_char_counts))
        display_text = prepared.display_text
        chunk_plain_texts = prepared.chunk_plain_texts
        chunk_queue = prepared.chunk_queue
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
            if chunk_queue.empty() and not self._speaking:
                self._set_voice_state("synthesizing")

            self._active_chunk_queue = chunk_queue

            broadcaster = self._subtitle_broadcaster
            loop = asyncio.get_running_loop()
            chars_completed = 0
            last_pub_time = time.monotonic()
            last_pub_fraction = 0.0
            playback_started_once = False
            subtitle_started = False
            subtitle_cleared = False
            utterance_speaker = prepared.speaker_name
            stable_est_total_dur = 0.0
            completed_all = True

            for chunk_idx in range(len(chunks)):
                sub_loop_active = True
                sub_idx_seen = 0
                while sub_loop_active:
                    try:
                        item = await chunk_queue.get()
                        prepared.space_event.set()
                    except asyncio.CancelledError:
                        if self._closing:
                            raise
                        interrupted = True
                        completed_all = False
                        sub_loop_active = False
                        break

                    if item is _CHUNK_CANCELLED:
                        interrupted = True
                        completed_all = False
                        sub_loop_active = False
                        break

                    if len(item) == 4:
                        _cidx, payload, err, sub_meta = item
                        sub_idx_seen = int(sub_meta.get("sub_idx", sub_idx_seen))
                        is_last_sub = bool(sub_meta.get("is_last", True))
                    else:
                        _cidx, payload, err = item
                        sub_idx_seen = 0
                        is_last_sub = True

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
                        if subtitle_started and not subtitle_cleared and broadcaster is not None:
                            subtitle_cleared = True
                            with contextlib.suppress(TimeoutError, Exception):
                                await asyncio.wait_for(
                                    broadcaster.publish("subtitle_clear"),
                                    timeout=0.5,
                                )
                        interrupted = True
                        completed_all = False
                        sub_loop_active = False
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

                    if (req.utterance_id, chunk_idx) in self._truncated_chunks:
                        self._truncated_chunks.discard((req.utterance_id, chunk_idx))
                        if subtitle_started and not subtitle_cleared and broadcaster is not None:
                            subtitle_cleared = True
                            with contextlib.suppress(TimeoutError, Exception):
                                await asyncio.wait_for(
                                    broadcaster.publish("subtitle_clear"),
                                    timeout=0.5,
                                )
                        trunc_warnings = self._pop_utterance_warnings(req.utterance_id)
                        trunc_msg = (
                            "语音生成达到安全长度上限且自动恢复仍被截断，"
                            "已停止播放残句，请重试或拆分文本。"
                        )
                        if not trunc_warnings:
                            self._record_utterance_warning(req.utterance_id, trunc_msg)
                            trunc_warnings = self._pop_utterance_warnings(req.utterance_id)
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
                                "error": trunc_msg,
                                "truncated": True,
                                "completed": False,
                                "interrupted": False,
                                "status": "truncated",
                                "played_text": _played_text_so_far(),
                                "warnings": trunc_warnings,
                                "warning": "；".join(trunc_warnings),
                            },
                        )
                        return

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

                    if chunk_idx == 0 and sub_idx_seen == 0:
                        stable_est_total_dur = (
                            chunk_dur * (float(total_chars) / float(chunk_char_counts[0]))
                            if len(chunks) > 1 and chunk_dur > 0.0
                            else max(chunk_dur, float(total_chars) * 0.22)
                        )
                        if broadcaster is not None and display_text:
                            await broadcaster.publish(
                                "subtitle_start",
                                text=display_text,
                                emotion=req.emotion,
                                speaker=utterance_speaker,
                                progress=0.0,
                                duration_sec=stable_est_total_dur,
                            )
                            subtitle_started = True
                        if req.generation != self._generation or self._closing:
                            if (
                                subtitle_started
                                and not subtitle_cleared
                                and broadcaster is not None
                            ):
                                subtitle_cleared = True
                                with contextlib.suppress(TimeoutError, Exception):
                                    await asyncio.wait_for(
                                        broadcaster.publish("subtitle_clear"),
                                        timeout=0.5,
                                    )
                            interrupted = True
                            completed_all = False
                            sub_loop_active = False
                            break
                        if display_text:
                            self._emit_subtitle(display_text)

                    chunk_base_chars = chars_completed
                    chunk_weight = chunk_char_counts[chunk_idx]

                    def _make_progress_cb(
                        base_chars: int = chunk_base_chars,
                        weight: int = chunk_weight,
                        est_dur: float = stable_est_total_dur,
                        is_stream_sub: bool = len(item) == 4,
                        base_played_dur: float = max(0.0, total_duration_sec - chunk_dur),
                        sub_dur: float = chunk_dur,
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
                            if is_stream_sub and est_dur > 0.0:
                                played_est = base_played_dur + float(fraction) * sub_dur
                                overall = max(0.0, min(0.99, played_est / est_dur))
                            else:
                                overall = (
                                    float(base_chars) + float(fraction) * float(weight)
                                ) / float(total_chars)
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
                                    speaker=utterance_speaker,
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
                            if (
                                cues_started
                                or not cues_for_chunk
                                or self._stage_cue_callback is None
                            ):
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
                    if (
                        len(item) == 4
                        and is_last_sub
                        and sub_idx_seen > 0
                        and len(samples) == 0
                        and not chunk_cues
                    ):
                        completed = True
                    else:
                        try:
                            completed = await self._player.play(
                                samples,
                                sample_rate,
                                **play_kwargs,
                            )
                        except Exception:
                            logger.exception(
                                "AudioPlayer.play raised during utterance %s (chunk %d sub %d)",
                                req.utterance_id,
                                chunk_idx,
                                sub_idx_seen,
                            )
                            completed = False

                    if not completed or req.generation != self._generation or self._closing:
                        interrupted = True
                        completed_all = False
                        sub_loop_active = False
                        break
                    if is_last_sub:
                        chars_completed += chunk_weight
                        played_chunk_count = chunk_idx + 1
                        current_play_idx = None
                        sub_loop_active = False
                    else:
                        sub_idx_seen += 1
                if not completed_all:
                    break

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
                            speaker=utterance_speaker,
                            progress=1.0,
                            duration_sec=total_duration_sec,
                        )
                    ut_warnings = self._pop_utterance_warnings(req.utterance_id)
                    done_payload: dict[str, Any] = {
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
                        "prebaked": prepared.prebaked,
                        "completed": True,
                        "interrupted": False,
                        "status": "completed",
                    }
                    if ut_warnings:
                        done_payload["warnings"] = ut_warnings
                        done_payload["warning"] = "；".join(ut_warnings)
                    self._resolve_future(req.done_future, done_payload)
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
                if (
                    subtitle_started
                    and not subtitle_cleared
                    and broadcaster is not None
                    and not self._closing
                ):
                    subtitle_cleared = True
                    with contextlib.suppress(TimeoutError, Exception):
                        await asyncio.wait_for(
                            broadcaster.publish("subtitle_clear"),
                            timeout=0.5,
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
                        "completed": False,
                        "interrupted": True,
                        "status": "interrupted",
                        "played_text": _played_text_so_far(),
                    },
                )
        finally:
            self._abort_prepared_utterance(
                prepared,
                cancel_synthesizer=not (
                    completed_all and not interrupted and not self._closing
                ),
            )
            if cue_tasks:
                for task in list(cue_tasks):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*list(cue_tasks), return_exceptions=True)
            if progress_tasks:
                for task in list(progress_tasks):
                    task.cancel()
                await asyncio.gather(*list(progress_tasks), return_exceptions=True)
            if self._active_chunk_queue is chunk_queue:
                self._active_chunk_queue = None
            self._clear_utterance_diagnostics(req.utterance_id)
            self._current_utterance_id = None
            self._emit_lipsync(0.0)
            if interrupted or (not self._queue and not self._prepared_queue) or self._closing:
                self._set_speaking(False)
                self._set_voice_state("idle")
            if self._active_done_event is done_event:
                self._active_done_event = None
            done_event.set()
