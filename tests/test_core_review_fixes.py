"""Regression tests for the core L3 review findings (P1-1..P1-6, P2-1..P2-4)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from openvts_live.llm.agent import LiveAgent
from openvts_live.llm.client import DirectLLMClient, LLMClientError, LLMMessage, ToolCall
from openvts_live.memory.service import MemoryService
from openvts_live.models.config import LLMConfig, LLMProtocol, LLMTaskSlotConfig, ThinkingEffort
from openvts_live.runtime.orchestrator import INTERRUPTED_MARKER, LiveSessionOrchestrator
from openvts_live.tts.capabilities import get_tts_capabilities
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.segmenter import SentenceSegmenter
from openvts_live.tts.service import TTSService
from test_core_liveness_orchestrator import (
    FakeTTS,
    ScriptedStreamClient,
    _assistant_entries,
    _cfg,
    _event,
    _preset_persona,
)

SECRET = "sk-review-secret"


def _segment(text: str) -> list[str]:
    seg = SentenceSegmenter()
    out: list[str] = []
    for ch in text:
        out.extend(seg.feed(ch))
    return out + seg.flush()


def _llm_cfg(protocol: LLMProtocol) -> LLMConfig:
    return LLMConfig(
        provider_id="custom",
        protocol=protocol,
        base_url="https://api.example.com/v1",
        api_key=SECRET,
        chat=LLMTaskSlotConfig(model="m", thinking_effort=ThinkingEffort.OFF),
    )


def _sse(events: list[tuple[str | None, Any]]) -> bytes:
    lines: list[str] = []
    for name, data in events:
        if name:
            lines.append(f"event: {name}")
        lines.append(f"data: {data if isinstance(data, str) else json.dumps(data)}")
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _msgs() -> list[LLMMessage]:
    return [LLMMessage(role="user", content="hi")]


@dataclass(slots=True)
class _Audio:
    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    voice_id: str = "v"
    engine_name: str = "fake"


# ---------------------------------------------------------------------------
# P1-1: tts_speak tool path marks the reply as started and is tracked
# ---------------------------------------------------------------------------


async def test_p1_1_tts_speak_tool_blocks_late_ack_filler(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()

    async def _slow_second_round() -> None:
        await asyncio.sleep(0.5)

    client = ScriptedStreamClient(
        [
            ([], [ToolCall(id="c1", name="tts_speak", arguments={"text": "收到啦"})]),
            ([_slow_second_round], []),
        ]
    )
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path, ack_ms=200),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
    )
    try:
        result = await orch.handle_event(_event("在吗", mic=True))
        assert tts.spoken == ["收到啦"]  # no "嗯？" after the real reply
        assert result.first_audio_latency_ms is not None  # tts_speak counts as first audio
    finally:
        await orch.close()
        await memory.close()


async def test_p1_1_cancel_after_tts_speak_records_partial_and_tracks_utterance(
    tmp_path: Path,
) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    box: dict[str, LiveSessionOrchestrator] = {}

    async def _preempt() -> None:
        box["o"].cancel_current_turn()
        await asyncio.sleep(5)

    client = ScriptedStreamClient(
        [
            ([], [ToolCall(id="c1", name="tts_speak", arguments={"text": "我先说一句"})]),
            ([_preempt], []),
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
    box["o"] = orch
    try:
        result = await orch.handle_event(_event())
        assert result.cancelled is True
        entries = _assistant_entries(memory, preset)
        assert entries[-1].content == "我先说一句" + INTERRUPTED_MARKER
        tts.outcomes["utt_1"] = {"interrupted": True, "played_text": "我先"}
        await orch._settle_reply_trackers(wait=True)
        assert _assistant_entries(memory, preset)[-1].content == "我先" + INTERRUPTED_MARKER
    finally:
        await orch.close()
        await memory.close()


# ---------------------------------------------------------------------------
# P1-2: a cancelled turn that raises is not a failure
# ---------------------------------------------------------------------------


class _FakeVTS:
    def __init__(self) -> None:
        self.actions: list[str] = []

    async def get_state(self) -> Any:
        raise RuntimeError("offline")

    async def perform_action(self, *, action: Any, **_: Any) -> dict[str, Any]:
        self.actions.append(str(getattr(action, "value", action)))
        return {"ok": True}


async def _run_cancelled_raising_turn(tmp_path: Path, *, raise_while_unwinding: bool) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    vts = _FakeVTS()
    statuses: list[str] = []
    box: dict[str, LiveSessionOrchestrator] = {}

    async def _preempt_then_fail() -> None:
        box["o"].cancel_current_turn()
        if raise_while_unwinding:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                raise LLMClientError("stream torn down") from None
        raise LLMClientError("socket reset")

    client = ScriptedStreamClient([(["第一句。", "第二", _preempt_then_fail], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        vts_backend=vts,  # type: ignore[arg-type]
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
        on_status_change=statuses.append,
    )
    box["o"] = orch
    try:
        result = await orch.handle_event(_event())
        assert result.cancelled is True and result.error is None
        assert tts.spoken == ["第一句。"]  # no R7 fallback line
        assert vts.actions == []  # no head tilt
        assert orch._last_error_fallback_at is None  # cooldown not burned
        assert not any("大模型调用失败" in s for s in statuses)
        assert _assistant_entries(memory, preset)[-1].content.endswith(INTERRUPTED_MARKER)
    finally:
        await orch.close()
        await memory.close()


async def test_p1_2_cancelled_turn_raising_is_not_a_failure(tmp_path: Path) -> None:
    await _run_cancelled_raising_turn(tmp_path / "a", raise_while_unwinding=False)
    await _run_cancelled_raising_turn(tmp_path / "b", raise_while_unwinding=True)


# ---------------------------------------------------------------------------
# P1-3 / P1-4: segmenter event-tag precedence and trailing cues
# ---------------------------------------------------------------------------


def test_p1_3_unslashed_event_tags_are_one_shot_not_spans() -> None:
    assert _segment("<emotion=happy>你好呀！今天开心吗？嗯！") == [
        "<emotion=happy>你好呀！",
        "今天开心吗？",
        "嗯！",
    ]
    assert _segment("<表情=开心>第一句。第二句。") == ["<表情=开心>第一句。", "第二句。"]
    assert _segment("<动作=点头>好的。再见。") == ["<动作=点头>好的。", "再见。"]
    # Real style spans are still carried across splits.
    assert _segment("<情绪=开心>一。二。</>") == ["<情绪=开心>一。", "<情绪=开心>二。</>"]


def test_p1_4_trailing_cue_fragments_are_kept() -> None:
    assert _segment("好的！<情绪=开心><动作=点头/>") == ["好的！", "<情绪=开心><动作=点头/>"]
    assert _segment("好啊。<笑/>") == ["好啊。<笑/>"]  # absorbed into the pending sentence
    assert _segment("<表情=开心/><动作=歪头/>") == ["<表情=开心/><动作=歪头/>"]
    # A bare re-opened span prefix is not re-emitted (would re-fire the emotion).
    assert _segment("<情绪=温柔>第一句。") == ["<情绪=温柔>第一句。"]
    assert _segment("<停顿=0.3/>") == []


async def test_p1_4_cue_only_utterance_triggers_cues_without_speech() -> None:
    class _Synth:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def synthesize_async(self, text: str, **_: Any) -> _Audio:
            self.calls.append(text)
            return _Audio(np.full(1600, 0.1, np.float32), 16000, 0.1)

    class _Player(AudioPlayer):
        def __init__(self) -> None:
            super().__init__(headless=True, chunk_ms=10.0)
            self.lengths: list[int] = []

        async def play(self, samples: Any, sample_rate: int, **kw: Any) -> bool:
            self.lengths.append(len(samples))
            return await super().play(samples, sample_rate, **kw)

    cues: list[tuple[str, str]] = []
    synth, player = _Synth(), _Player()
    tts = TTSService(
        synth, player=player, stage_cue_callback=lambda c: cues.append((c.kind, c.name))
    )
    try:
        res = await tts.speak("<情绪=开心><动作=点头/>", wait_done=True)
        assert res["completed"] is True
        assert synth.calls == []  # nothing synthesized
        assert player.lengths == [0]  # no audible output
        assert ("action", "nod") in cues and ("emotion", "happy") in cues
    finally:
        await tts.close()


async def test_p1_4_streamed_trailing_nod_reaches_tts(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    client = ScriptedStreamClient([(["好的！<情绪=开心>", "<动作=点头/>"], [])])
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
        assert tts.spoken == ["好的！", "<情绪=开心><动作=点头/>"]
        assert [e.content for e in _assistant_entries(memory, preset)] == ["好的！"]
    finally:
        await orch.close()
        await memory.close()


# ---------------------------------------------------------------------------
# P1-5: ordering-safe deferred timing + consistent clocks
# ---------------------------------------------------------------------------


class _DeferredStartTTS(FakeTTS):
    """Audio never starts until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def speak(self, text: str, **kw: Any) -> dict[str, Any]:
        res = await super().speak(text, **kw)
        self.started_at.pop(res["utterance_id"], None)
        return res

    async def wait_playback_start(self, utterance_id: str, timeout: float | None = None) -> Any:
        await self.release.wait()
        self.started_at[utterance_id] = 1.5  # injected clock value
        return 1.5


async def test_p1_5_superseded_deferred_timing_does_not_overwrite_newer_turn(
    tmp_path: Path,
) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = _DeferredStartTTS()
    timings: list[str] = []
    client = ScriptedStreamClient([(["第一句。"], []), ([], [])])
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=client,  # type: ignore[arg-type]
        on_turn_timing=lambda ev, _res: timings.append(ev.id),
        monotonic=lambda: 1.0,
    )
    try:
        ev1, ev2 = _event("一"), _event("二")
        res1 = await orch.handle_event(ev1)
        assert res1.first_audio_latency_ms is None and timings == []  # deferred
        await orch.handle_event(ev2)  # no audio -> emits immediately
        assert timings == [ev2.id]
        tts.release.set()
        await asyncio.sleep(0.05)
        assert res1.first_audio_latency_ms is not None  # own result still completed
        assert timings == [ev2.id]  # stale turn did not fire
        assert orch.last_turn_timing is not None
        assert orch.last_turn_timing["event_id"] == ev2.id
        # Injected monotonic is used for both ends: latency stays small, not ~uptime.
        assert res1.turn_latency_ms is not None and res1.turn_latency_ms < 1000.0
    finally:
        await orch.close()
        await memory.close()


async def test_p1_5_deferred_timing_skipped_after_close(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = _DeferredStartTTS()
    timings: list[Any] = []
    orch = LiveSessionOrchestrator(
        config=_cfg(tmp_path),
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        llm_client=ScriptedStreamClient([(["一句。"], [])]),  # type: ignore[arg-type]
        on_turn_timing=lambda ev, res: timings.append(ev),
    )
    await orch.handle_event(_event())
    orch._closed = True
    tts.release.set()
    await asyncio.sleep(0.05)
    assert timings == []
    orch._closed = False
    await orch.close()
    await memory.close()


async def test_p1_5_tts_playback_start_uses_injected_clock() -> None:
    class _Synth:
        async def synthesize_async(self, text: str, **_: Any) -> _Audio:
            return _Audio(np.zeros(160, np.float32), 16000, 0.01)

    tts = TTSService(_Synth(), player=AudioPlayer(headless=True), clock=lambda: 42.0)
    try:
        res = await tts.speak("你好。", wait_done=True)
        assert tts.get_playback_started_at(res["utterance_id"]) == 42.0
    finally:
        await tts.close()


# ---------------------------------------------------------------------------
# P1-6 / P2-1 / P2-3: client streaming robustness
# ---------------------------------------------------------------------------


def _stream(body: bytes, ctype: str = "text/event-stream") -> httpx.Response:
    return httpx.Response(200, headers={"content-type": ctype}, content=body)


async def test_p1_6_anthropic_inline_tool_input_is_kept() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _stream(
            _sse(
                [
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {
                                "type": "tool_use",
                                "id": "t1",
                                "name": "ping",
                                "input": {"x": 42},
                            },
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
            )
        )

    async with DirectLLMClient(
        _llm_cfg(LLMProtocol.ANTHROPIC_MESSAGES), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_msgs())
    assert resp.tool_calls[0].arguments == {"x": 42}


async def test_p2_1_html_or_empty_200_stream_raises_and_agent_retries() -> None:
    for body, ctype in ((b"<html>challenge</html>", "text/html"), (b"\n\n", "text/event-stream")):

        def handler(request: httpx.Request, body: bytes = body, ctype: str = ctype) -> Any:
            return _stream(body, ctype)

        async with DirectLLMClient(
            _llm_cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(handler)
        ) as client:
            try:
                await client.stream(_msgs())
            except LLMClientError as exc:
                assert SECRET not in str(exc)
            else:
                raise AssertionError(f"expected LLMClientError for {ctype}")

    calls: list[bool] = []

    def retry_handler(request: httpx.Request) -> httpx.Response:
        is_stream = bool(json.loads(request.content).get("stream"))
        calls.append(is_stream)
        if is_stream:
            return _stream(b"<html>blocked</html>", "text/html")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "兜底成功。"}, "finish_reason": "stop"}]}
        )

    async with DirectLLMClient(
        _llm_cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(retry_handler)
    ) as client:
        deltas: list[str] = []
        result = await LiveAgent(client).run_turn(
            "hi", system_prompt="s", on_text_delta=deltas.append
        )
    assert calls == [True, False]
    assert result.text == "兜底成功。" and deltas == ["兜底成功。"]


async def test_p2_3_openai_tool_deltas_without_index_continue_current_call() -> None:
    def tc(**kw: Any) -> dict[str, Any]:
        return {"choices": [{"delta": {"tool_calls": [kw]}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream(
            _sse(
                [
                    (None, tc(id="a", function={"name": "ping", "arguments": '{"x":'})),
                    (None, tc(function={"arguments": " 1}"})),
                    (None, tc(index=True, function={"arguments": ""})),
                    (None, tc(id="b", function={"name": "pong", "arguments": "{}"})),
                    (None, "[DONE]"),
                ]
            )
        )

    async with DirectLLMClient(
        _llm_cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_msgs())
    assert [(t.id, t.name, t.arguments) for t in resp.tool_calls] == [
        ("a", "ping", {"x": 1}),
        ("b", "pong", {}),
    ]


# ---------------------------------------------------------------------------
# P2-2: synthetic-fallback keeps earlier chunks' played text
# ---------------------------------------------------------------------------


async def test_p2_2_synthetic_fallback_keeps_played_text() -> None:
    class _Synth:
        def __init__(self) -> None:
            self.n = 0

        async def synthesize_async(self, text: str, **_: Any) -> _Audio:
            self.n += 1
            engine = "fake" if self.n == 1 else "synthetic-fallback"
            return _Audio(np.zeros(160, np.float32), 16000, 0.01, engine_name=engine)

    class _AudiblePlayer:
        headless = False
        device = None

        async def play(self, samples: Any, sample_rate: int, **kw: Any) -> bool:
            start = kw.get("on_playback_start")
            if start is not None:
                start()
            return True

        async def stop(self, fade_ms: int = 0) -> None:
            return None

    tts = TTSService(
        _Synth(),
        player=_AudiblePlayer(),  # type: ignore[arg-type]
        tts_capabilities=get_tts_capabilities("medium"),
    )
    try:
        text = "第一句话比较长一点点哦。第二句话也比较长一点点哦。"
        res = await tts.speak(text, wait_done=True)
        assert res["ok"] is False and res["status"] in ("error", "model_missing")
        assert res["played_text"] == "第一句话比较长一点点哦。"
    finally:
        await tts.close()


# ---------------------------------------------------------------------------
# P2-4: persona editor sentence-cap spinbox
# ---------------------------------------------------------------------------


def test_p2_4_sentence_cap_spinbox_never_silently_unsets(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    editor = PersonaEditorWidget(AssetRepository(base_dir=tmp_path))
    spin = editor.max_sentence_chars_spin
    try:
        spin.setValue(0)
        spin.setValue(2)  # stepping up from "不限制"
        assert spin.value() == 4
        assert editor.build_persona().max_sentence_chars == 4
        spin.setValue(3)  # stepping down from 4
        assert spin.value() == 0
        assert editor.build_persona().max_sentence_chars is None
        spin.setValue(1)
        assert spin.value() == 4
        # Even if a 1-3 value slipped through, it is clamped up, not dropped.
        spin.blockSignals(True)
        spin.setValue(2)
        spin.blockSignals(False)
        assert editor.build_persona().max_sentence_chars == 4
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# Round-2 review P2s
# ---------------------------------------------------------------------------


async def test_r2_tts_speak_drops_buffered_unpunctuated_text(tmp_path: Path) -> None:
    preset, persona = _preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    tts = FakeTTS()
    client = ScriptedStreamClient(
        [
            (["我看看"], [ToolCall(id="c1", name="tts_speak", arguments={"text": "你好"})]),
            ([], []),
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
        assert tts.spoken == ["你好"]  # "我看看" is never spoken after tts_speak
    finally:
        await orch.close()
        await memory.close()


async def test_r2_agent_does_not_fall_back_to_complete_when_cancelled() -> None:
    cancel = asyncio.Event()

    class _Client:
        complete_calls = 0

        async def stream(self, messages: Any, **_: Any) -> Any:
            cancel.set()  # preemption lands, then the torn-down stream errors
            raise LLMClientError("socket reset")

        async def complete(self, messages: Any, **_: Any) -> Any:
            self.complete_calls += 1
            raise AssertionError("must not retry a cancelled round")

    client = _Client()
    agent = LiveAgent(client)  # type: ignore[arg-type]
    try:
        await agent.run_turn(
            "hi", system_prompt="s", on_text_delta=lambda _p: None, cancel_event=cancel
        )
    except LLMClientError:
        pass
    else:
        raise AssertionError("expected the stream error to propagate")
    assert client.complete_calls == 0


def test_r2_redundant_same_emotion_tag_at_eof_is_not_emitted() -> None:
    assert _segment("<情绪=开心>你好！<情绪=开心>...") == ["<情绪=开心>你好！"]
    # A different emotion at EOF is a new cue and is still performed.
    assert _segment("<情绪=开心>你好！<情绪=委屈>...") == [
        "<情绪=开心>你好！",
        "<情绪=开心><情绪=委屈>...",
    ]
