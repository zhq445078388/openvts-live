"""Orchestrator liveness: streamed sentence speech (R1), ack filler (R3), time context (R5),
interruption memory (R6) and error fallback speech (R7)."""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.llm.client import LLMClientError, LLMMessage, LLMResponse, ToolCall
from openvts_live.memory.service import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, AudioConfig, LLMConfig, LLMProtocol
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import (
    DEFAULT_ACK_FILLERS,
    DEFAULT_ERROR_FALLBACK_LINES,
    INTERRUPTED_MARKER,
    LiveSessionOrchestrator,
)
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.service import TTSService


def _cfg(tmp_path: Path, *, stream: bool = True, ack_ms: int = 0) -> AppConfig:
    return AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="sk-core-test",
            stream_replies=stream,
        ),
        audio=AudioConfig(
            tts_runtime_dir=str(tmp_path / "tts_runtime"),
            stt_models_dir=str(tmp_path / "models" / "stt"),
            ack_filler_delay_ms=ack_ms,
        ),
    )


def _preset_persona(**persona_kwargs: Any) -> tuple[CharacterPreset, RolePersona]:
    persona = RolePersona(id="p-core", name="小星", system_prompt="活泼主播", **persona_kwargs)
    preset = CharacterPreset(
        id="preset-core",
        name="小星直播间",
        persona_id=persona.id,
        voice_pack_id="voice-core",
        long_term_vault_id="vault-core",
    )
    return preset, persona


def _event(content: str = "你好", *, mic: bool = False) -> StreamEvent:
    if mic:
        return StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            user_name="主播",
            content=content,
        )
    return StreamEvent(
        platform=Platform.TEST,
        event_type=EventType.TEST_MESSAGE,
        priority=EventPriority.P2_DANMAKU,
        user_name="观众A",
        content=content,
    )


class FakeTTS:
    """Duck-typed TTS: records speech, issues utterance ids, reports scripted outcomes."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stop_calls = 0
        self._speaking_state_callback: Any = None
        self._speaking = False
        self._voice_state = "idle"
        self._queue: list[Any] = []
        self._ids = itertools.count(1)
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.text_by_id: dict[str, str] = {}
        self.started_at: dict[str, float] = {}

    def set_speaking_state_callback(self, cb: Any) -> None:
        self._speaking_state_callback = cb

    async def speak(self, text: str, **_: Any) -> dict[str, Any]:
        self.spoken.append(text)
        utterance_id = f"utt_{next(self._ids)}"
        self.text_by_id[utterance_id] = text
        self.started_at[utterance_id] = time.monotonic()  # audio "starts" immediately
        return {"ok": True, "utterance_id": utterance_id, "queued": True}

    def get_playback_started_at(self, utterance_id: str) -> float | None:
        return self.started_at.get(utterance_id)

    async def wait_playback_start(self, utterance_id: str, timeout: float | None = None) -> Any:
        return self.started_at.get(utterance_id)

    async def stop(self, fade_ms: int = 60) -> dict[str, Any]:
        self.stop_calls += 1
        return {"ok": True}

    async def get_status(self) -> dict[str, Any]:
        return {"speaking": self._speaking}

    def get_utterance_outcome(self, utterance_id: str) -> dict[str, Any] | None:
        return self.outcomes.get(utterance_id)

    async def wait_utterance(self, utterance_id: str, timeout: float | None = None) -> Any:
        while utterance_id not in self.outcomes:
            await asyncio.sleep(0.005)
        return self.outcomes[utterance_id]


class ScriptedStreamClient:
    """Fake DirectLLMClient. Each round: list of deltas (callables run in between) + tools."""

    def __init__(self, rounds: list[tuple[list[Any], list[ToolCall]]]) -> None:
        self.rounds = list(rounds)
        self.stream_calls = 0
        self.complete_calls = 0
        self.messages: list[list[LLMMessage]] = []

    def update_config(self, _cfg: Any) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def stream(self, messages: Any, *, on_text_delta: Any = None, **_: Any) -> LLMResponse:
        self.stream_calls += 1
        self.messages.append(list(messages))
        deltas, tools = self.rounds.pop(0)
        text = ""
        for item in deltas:
            if callable(item):
                outcome = item()
                if asyncio.iscoroutine(outcome):
                    await outcome
                continue
            text += item
            await on_text_delta(item)
        return LLMResponse(text=text, tool_calls=tools)

    async def complete(self, messages: Any, **_: Any) -> LLMResponse:
        self.complete_calls += 1
        self.messages.append(list(messages))
        deltas, tools = self.rounds.pop(0)
        return LLMResponse(text="".join(d for d in deltas if isinstance(d, str)), tool_calls=tools)


def orch_state() -> Any:
    from openvts_live.runtime.orchestrator import _TurnSpeechState

    return _TurnSpeechState()


def _assistant_entries(memory: MemoryService, preset: CharacterPreset) -> list[Any]:
    return [e for e in memory.short_term.list_recent(preset.id, 50) if e.role == "assistant"]


async def test_streamed_reply_is_spoken_sentence_by_sentence_before_turn_ends(
    tmp_path: Path,
) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    observed: dict[str, int] = {}

    def _check_first_sentence_already_queued() -> None:
        observed["spoken_mid_stream"] = len(tts.spoken)

    client = ScriptedStreamClient(
        [(["大家好", "呀！今天", _check_first_sentence_already_queued, "聊点", "什么呢"], [])]
    )
    results: list[Any] = []
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
        on_turn_result=lambda _ev, res: results.append(res),
    )
    try:
        result = await orch.handle_event(_event())
        assert observed["spoken_mid_stream"] == 1
        assert tts.spoken == ["大家好呀！", "今天聊点什么呢"]
        assert result.text == "大家好呀！今天聊点什么呢"
        assert results and results[0].text == result.text
        assert [e.content for e in _assistant_entries(memory, preset)] == [result.text]
        assert client.stream_calls == 1 and client.complete_calls == 0
    finally:
        await orch.close()
        await memory.close()


async def test_stream_replies_false_keeps_single_speak_after_turn(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    client = ScriptedStreamClient([(["第一句。", "第二句。"], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, stream=False),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    try:
        await orch.handle_event(_event())
        assert client.stream_calls == 0 and client.complete_calls == 1
        assert tts.spoken == ["第一句。第二句。"]
    finally:
        await orch.close()
        await memory.close()


async def test_tool_round_then_text_and_tts_speak_suppresses_auto_speech(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    client = ScriptedStreamClient(
        [
            (["我看看哦"], [ToolCall(id="c1", name="tts_get_status")]),
            (["好啦。"], []),
        ]
    )
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    try:
        await orch.handle_event(_event())
        # Text without punctuation before a tool call is flushed when the tool round ends.
        assert tts.spoken == ["我看看哦", "好啦。"]

        tts.spoken.clear()
        client.rounds = [
            ([], [ToolCall(id="c2", name="tts_speak", arguments={"text": "我自己来说"})]),
            (["这句不该再自动说。"], []),
        ]
        await orch.handle_event(_event("再来"))
        assert tts.spoken == ["我自己来说"]
    finally:
        await orch.close()
        await memory.close()


async def test_cancel_mid_stream_stops_sentences_and_remembers_interruption(
    tmp_path: Path,
) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    orch_box: dict[str, LiveSessionOrchestrator] = {}

    async def _preempt() -> None:
        orch_box["o"].cancel_current_turn()
        await orch_box["o"]._safe_stop_tts(fade_ms=60)
        await asyncio.sleep(5)

    client = ScriptedStreamClient([(["第一句说完了。", "第二", _preempt, "句不会说出来。"], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    orch_box["o"] = orch
    try:
        result = await orch.handle_event(_event())
        assert result.cancelled is True
        assert tts.spoken == ["第一句说完了。"]
        entries = _assistant_entries(memory, preset)
        assert entries[-1].content == "第一句说完了" + INTERRUPTED_MARKER

        # Playback outcome arrives: only part of the sentence was actually heard.
        tts.outcomes["utt_1"] = {"interrupted": True, "played_text": "第一句"}
        await orch._settle_reply_trackers(wait=True)
        entries = _assistant_entries(memory, preset)
        assert entries[-1].content == "第一句" + INTERRUPTED_MARKER
        assert entries[-1].metadata.get("interrupted") is True
    finally:
        await orch.close()
        await memory.close()


async def test_completed_reply_cut_during_playback_is_amended_with_real_tts(
    tmp_path: Path,
) -> None:
    @dataclass(slots=True)
    class _Audio:
        samples: np.ndarray
        sample_rate: int
        duration_sec: float
        voice_id: str = "v"
        engine_name: str = "fake"

    class _Synth:
        async def synthesize_async(self, text: str, **_: Any) -> _Audio:
            duration = len(text) * 0.04
            samples = np.full(int(16000 * duration), 0.1, dtype=np.float32)
            return _Audio(samples=samples, sample_rate=16000, duration_sec=duration)

    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = TTSService(_Synth(), player=AudioPlayer(headless=True, chunk_ms=10.0), realtime=True)
    client = ScriptedStreamClient([(["第一句很短。", "第二句会被主播打断的长长长长句子。"], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    try:
        await orch.handle_event(_event())
        # Let the first sentence finish and the second one start.
        for _ in range(200):
            if tts._current_utterance_id is not None and tts.get_utterance_outcome(
                next(iter(tts._utterance_outcomes), "")
            ):
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.15)
        orch.cancel_current_turn()
        await orch._safe_stop_tts(fade_ms=0)
        await orch._settle_reply_trackers(wait=True)
        content = _assistant_entries(memory, preset)[-1].content
        assert content.startswith("第一句很短。第二")
        assert content.endswith(INTERRUPTED_MARKER)
        assert "打断的长长长长句子。" not in content
    finally:
        await orch.close()
        await tts.close()
        await memory.close()


async def test_ack_filler_plays_when_reply_is_slow_and_is_not_remembered(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()

    async def _slow_think() -> None:
        await asyncio.sleep(0.15)

    client = ScriptedStreamClient([([_slow_think, "好呀。"], []), (["马上回。"], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, ack_ms=30),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    try:
        await orch.handle_event(_event("在吗", mic=True))
        assert len(tts.spoken) == 2
        assert tts.spoken[0] in DEFAULT_ACK_FILLERS
        assert tts.spoken[1] == "好呀。"
        assert [e.content for e in _assistant_entries(memory, preset)] == ["好呀。"]

        # Reply audio starts before the delay elapses: no filler afterwards.
        tts.spoken.clear()
        orch.config.audio.ack_filler_delay_ms = 400
        await orch.handle_event(_event("快问", mic=True))
        await asyncio.sleep(0.5)
        assert tts.spoken == ["马上回。"]

        # Danmaku (non-mic) events never get a filler.
        assert orch._start_ack_filler(_event("弹幕"), orch_state()) is None
    finally:
        await orch.close()
        await memory.close()


async def test_ack_filler_prefers_persona_list_and_avoids_immediate_repeats(
    tmp_path: Path,
) -> None:
    import random

    preset, persona = _preset_persona(ack_fillers=["嗯哼？", "来了来了"])
    memory = MemoryService(base_dir=tmp_path)
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, ack_ms=700),
        preset=preset,
        persona=persona,
        tts_service=FakeTTS(),  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=ScriptedStreamClient([]),  # type: ignore[arg-type]
        rng=random.Random(3),
    )
    try:
        picks = [orch._pick_ack_filler() for _ in range(6)]
        assert set(picks) <= {"嗯哼？", "来了来了"}
        assert all(a != b for a, b in itertools.pairwise(picks))
    finally:
        await orch.close()
        await memory.close()


async def test_error_fallback_speaks_once_per_minute_and_tilts_head(tmp_path: Path) -> None:
    class _FailingClient(ScriptedStreamClient):
        async def stream(self, messages: Any, **_: Any) -> LLMResponse:
            raise LLMClientError("upstream 503")

        async def complete(self, messages: Any, **_: Any) -> LLMResponse:
            raise LLMClientError("upstream 503")

    class _FakeVTS:
        def __init__(self) -> None:
            self.actions: list[str] = []

        async def get_state(self) -> Any:
            raise RuntimeError("offline")

        async def perform_action(self, *, action: Any, **_: Any) -> dict[str, Any]:
            self.actions.append(str(getattr(action, "value", action)))
            return {"ok": True}

    now = {"t": 1000.0}
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    vts = _FakeVTS()
    statuses: list[str] = []
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        vts_backend=vts,  # type: ignore[arg-type]
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=_FailingClient([]),  # type: ignore[arg-type]
        on_status_change=statuses.append,
        monotonic=lambda: now["t"],
    )
    try:
        result = await orch.handle_event(_event())
        assert result.finish_reason == "error"
        assert len(tts.spoken) == 1 and tts.spoken[0] in DEFAULT_ERROR_FALLBACK_LINES
        assert vts.actions == ["tilt_head"]
        assert any("大模型调用失败" in s for s in statuses)

        now["t"] += 30
        await orch.handle_event(_event("再试"))
        assert len(tts.spoken) == 1  # rate-limited

        now["t"] += 31
        orch.persona = persona.model_copy(update={"error_fallback_lines": ["人设救场"]})
        await orch.handle_event(_event("第三次"))
        assert tts.spoken[-1] == "人设救场"
        assert _assistant_entries(memory, preset) == []
    finally:
        await orch.close()
        await memory.close()


async def test_time_context_goes_to_dynamic_user_message_not_system_prefix(
    tmp_path: Path,
) -> None:
    clock = {"now": datetime(2026, 12, 24, 21, 0)}
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    client = ScriptedStreamClient([(["好。"], []), (["好。"], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=FakeTTS(),  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
        wall_clock=lambda: clock["now"],
    )
    try:
        clock["now"] = datetime(2026, 12, 24, 21, 30)
        await orch.handle_event(_event())
        system_msg, user_msg = client.messages[0][0], client.messages[0][-1]
        assert "## 当前时间" in user_msg.content
        assert "现在是晚上（21:30）" in user_msg.content
        assert "约 30 分钟" in user_msg.content
        assert "当前时间" not in system_msg.content and "21:30" not in system_msg.content

        clock["now"] = datetime(2026, 12, 25, 2, 5)
        await orch.handle_event(_event("还在吗"))
        assert client.messages[1][0].content == system_msg.content  # static prefix unchanged
        assert "深夜" in client.messages[1][-1].content
    finally:
        await orch.close()
        await memory.close()


# ---------------------------------------------------------------------------
# Turn timing: first_audio_latency_ms / turn_latency_ms
# ---------------------------------------------------------------------------


async def test_turn_timing_streamed_reply_excludes_ack_filler(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()

    async def _slow_think() -> None:
        await asyncio.sleep(0.15)

    client = ScriptedStreamClient([([_slow_think, "好呀。", "再说一句"], [])])
    results: list[Any] = []
    timings: list[Any] = []
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, ack_ms=30),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
        on_turn_result=lambda _ev, res: results.append(res.first_audio_latency_ms),
        on_turn_timing=lambda _ev, res: timings.append(res),
    )
    try:
        result = await orch.handle_event(_event("在吗", mic=True))
        assert tts.spoken[0] in DEFAULT_ACK_FILLERS  # filler played first...
        assert result.first_audio_latency_ms is not None
        assert result.first_audio_latency_ms >= 140.0  # ...but only the reply counts
        assert result.turn_latency_ms is not None
        assert result.turn_latency_ms >= result.first_audio_latency_ms
        assert results == [result.first_audio_latency_ms]  # known when on_turn_result fired
        assert timings == [result]
        assert orch.last_turn_timing is not None
        assert orch.last_turn_timing["first_audio_latency_ms"] == result.first_audio_latency_ms
        assert orch.last_turn_timing["platform"] == "microphone"
    finally:
        await orch.close()
        await memory.close()


async def test_turn_timing_first_audio_arrives_after_turn_with_real_tts(tmp_path: Path) -> None:
    @dataclass(slots=True)
    class _Audio:
        samples: np.ndarray
        sample_rate: int
        duration_sec: float
        voice_id: str = "v"
        engine_name: str = "fake"

    class _SlowSynth:
        async def synthesize_async(self, text: str, **_: Any) -> _Audio:
            await asyncio.sleep(0.12)  # synthesis time after the turn already returned
            return _Audio(np.zeros(1600, dtype=np.float32), 16000, 0.1)

    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = TTSService(_SlowSynth(), player=AudioPlayer(headless=True, chunk_ms=10.0), realtime=True)
    seen_at_result: list[Any] = []
    timing_done = asyncio.Event()
    timings: list[Any] = []

    def _on_timing(_ev: Any, res: Any) -> None:
        timings.append((res.first_audio_latency_ms, res.turn_latency_ms))
        timing_done.set()

    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, stream=False),
        preset=preset,
        persona=persona,
        tts_service=tts,
        memory_service=memory,
        llm_client=ScriptedStreamClient([(["一整句回复。"], [])]),  # type: ignore[arg-type]
        on_turn_result=lambda _ev, res: seen_at_result.append(res.first_audio_latency_ms),
        on_turn_timing=_on_timing,
    )
    try:
        result = await orch.handle_event(_event())
        assert seen_at_result == [None]  # audio had not started yet
        await asyncio.wait_for(timing_done.wait(), timeout=3.0)
        first_audio, turn = timings[0]
        assert first_audio is not None and turn is not None
        assert first_audio >= turn + 100.0  # includes the post-turn synthesis delay
        assert result.first_audio_latency_ms == first_audio  # updated in place
    finally:
        await orch.close()
        await tts.close()
        await memory.close()


async def test_turn_timing_anchors_on_event_timestamp_and_handles_no_audio(
    tmp_path: Path,
) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    timings: list[Any] = []
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=ScriptedStreamClient([(["好。"], []), ([], [])]),  # type: ignore[arg-type]
        on_turn_timing=lambda _ev, res: timings.append(res),
    )
    try:
        aged = _event().model_copy(update={"timestamp": datetime.now(UTC) - timedelta(seconds=2)})
        result = await orch.handle_event(aged)
        assert result.turn_latency_ms is not None and result.turn_latency_ms >= 2000.0
        assert result.first_audio_latency_ms is not None
        assert result.first_audio_latency_ms >= 2000.0

        # Implausible timestamps (future / far past) fall back to "received now".
        future = _event().model_copy(update={"timestamp": datetime.now(UTC) + timedelta(hours=1)})
        empty_reply = await orch.handle_event(future)
        assert empty_reply.turn_latency_ms is not None and empty_reply.turn_latency_ms < 2000.0
        assert empty_reply.first_audio_latency_ms is None  # nothing was spoken
        assert len(timings) == 2
    finally:
        await orch.close()
        await memory.close()
