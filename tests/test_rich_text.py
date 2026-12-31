"""Tests for inline rich-text speech parsing, DSP stitching, timed cues, and KV prefix caching."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from openvts_live.llm.agent import LiveAgent, _compose_system_prompt
from openvts_live.llm.client import DirectLLMClient
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, LLMConfig, LLMProtocol
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.runtime.orchestrator import (
    STATIC_SYSTEM_PREFIX,
    LiveSessionOrchestrator,
    build_persona_system_prompt,
)
from openvts_live.tts.rich_text import (
    TimedStageCue,
    apply_extended_speech_style,
    apply_soft_limiter,
    crossfade_concat,
    has_rich_text_markup,
    normalize_spoken_text,
    parse_rich_text,
    strip_rich_text,
    synthesize_paralinguistic_cue,
    synthesize_rich_text_async,
    trim_segment_silence,
)
from openvts_live.tts.service import TTSService
from openvts_live.vts import VTSController

SAMPLE_RATE = 24000
USER_EXAMPLE = "<音量=3|速度=1.2>你好</><停顿=0.5/>我叫<速度=0.5>小</><音量=2|情绪=强调>云！</>"


def _sine_wave(freq: float, dur_sec: float, amp: float = 0.5, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(max(1, int(round(sr * dur_sec))), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


@dataclass(slots=True)
class _FakeAudio:
    samples: np.ndarray
    sample_rate: int = SAMPLE_RATE
    duration_sec: float = 0.0
    engine_name: str = "fake-rich-tts"
    voice_id: str = "fake_voice"


class _FakeSynthesizer:
    def __init__(self, *, lead_silence_sec: float = 0.0, amp: float = 0.5) -> None:
        self.calls: list[dict[str, Any]] = []
        self.lead_silence_sec = lead_silence_sec
        self.amp = amp

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
    ) -> _FakeAudio:
        del voice_profile, voice_id
        self.calls.append({"text": text, "speed": speed, "pitch_shift": pitch_shift})
        dur = max(0.08, (0.14 * max(1, len(text))) / max(0.5, speed))
        core = _sine_wave(300.0 + pitch_shift * 20.0, dur, amp=self.amp)
        if self.lead_silence_sec > 0.0:
            pad = np.zeros(int(round(self.lead_silence_sec * SAMPLE_RATE)), dtype=np.float32)
            samples = np.concatenate([pad, core, pad])
        else:
            samples = core
        return _FakeAudio(
            samples=samples,
            sample_rate=SAMPLE_RATE,
            duration_sec=float(samples.size) / float(SAMPLE_RATE),
        )


class _SlowRecordingPlayer:
    def __init__(self, *, delay_sec: float = 0.0) -> None:
        self.headless = True
        self.delay_sec = delay_sec
        self.played: list[np.ndarray] = []
        self._stop_event = asyncio.Event()

    @property
    def device(self) -> None:
        return None

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        on_lipsync: Any = None,
        on_progress: Any = None,
        realtime: bool = True,
    ) -> bool:
        del sample_rate, on_lipsync, on_progress, realtime
        self._stop_event.clear()
        self.played.append(np.asarray(samples, dtype=np.float32).copy())
        if self.delay_sec <= 0.0:
            return True
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=self.delay_sec)
            return False
        except TimeoutError:
            return True

    async def stop(self, fade_ms: int = 120) -> None:
        del fade_ms
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Parser & fault tolerance tests
# ---------------------------------------------------------------------------


def test_parse_exact_user_example_and_strip() -> None:
    assert has_rich_text_markup(USER_EXAMPLE) is True
    assert has_rich_text_markup("普通纯文本。") is False

    segs = parse_rich_text(USER_EXAMPLE)
    assert [s.kind for s in segs] == ["text", "pause", "text", "text", "text"]
    assert segs[0].text == "你好"
    assert segs[0].style.volume == pytest.approx(3.0)
    assert segs[0].style.speed == pytest.approx(1.2)
    assert segs[1].pause_sec == pytest.approx(0.5)
    assert segs[2].text == "我叫"
    assert segs[2].style.is_plain() is True
    assert segs[3].text == "小"
    assert segs[3].style.speed == pytest.approx(0.5)
    assert segs[4].text == "云！"
    assert segs[4].style.volume == pytest.approx(2.0)
    assert segs[4].style.emotion == "emphasis"

    assert strip_rich_text(USER_EXAMPLE) == "你好我叫小云！"
    assert strip_rich_text("纯文本不变") == "纯文本不变"


def test_parse_nesting_unclosed_unknown_tags_and_paralinguistic() -> None:
    nested = "<音量=2>外层<速度=0.7>内层</><未知标签>依然</unknown>回到外层"
    segs = parse_rich_text(nested)
    texts = [
        (s.text, round(s.style.volume, 2), round(s.style.speed, 2))
        for s in segs
        if s.kind == "text"
    ]
    assert texts == [
        ("外层", 2.0, 1.0),
        ("内层", 2.0, 0.7),
        ("<未知标签>依然</unknown>回到外层", 2.0, 1.0),
    ]
    assert strip_rich_text(nested) == "外层内层<未知标签>依然</unknown>回到外层"

    # P2-1: math comparisons and unrecognized tokens stay intact as literal text.
    for literal in ("1 < 2 and 3 > 2", "a < b 且 c > d", "x<3", "a <= b"):
        assert strip_rich_text(literal) == literal

    # Named known closers pop cleanly; extra closers do not crash.
    named = "<音量=2>高声</音量>正常</>"
    assert strip_rich_text(named) == "高声正常"
    named_segs = [s for s in parse_rich_text(named) if s.kind == "text"]
    assert named_segs[0].style.volume == pytest.approx(2.0)
    assert named_segs[1].style.volume == pytest.approx(1.0)

    # Extra closing tags, unknown self-closing tokens, and clamped bounds.
    messy = "</><未知/>hi<音量=99|速度=0.1|音调=99> clamped</>"
    segs2 = parse_rich_text(messy)
    assert strip_rich_text(messy) == "<未知/>hi clamped"
    clamped = [s for s in segs2 if s.kind == "text"][-1].style
    assert clamped.volume == pytest.approx(3.0)
    assert clamped.speed == pytest.approx(0.5)
    assert clamped.pitch == pytest.approx(4.0)

    # Malformed known self-closing event/style tags and hallucinated English action tags
    # are stripped safely; literal math comparisons and unknown Chinese tokens stay verbatim.
    assert strip_rich_text("甲<停顿=bad/>乙") == "甲乙"
    assert strip_rich_text("甲<音量=2/>乙<音量=2 />丙<停顿/>丁") == "甲乙丙丁"
    assert strip_rich_text("你好<bounce ud/>啊<tilt_head/><nod />！") == "你好啊！"
    assert strip_rich_text("<foo/>和1 < 2/>保持原样") == "和1 < 2/>保持原样"

    # Inline cues and paralinguistic cues.
    cued = "<表情=开心/><动作=歪头/>呀<笑/><轻笑/><叹气/><吸气/><哼/>"
    cue_segs = parse_rich_text(cued)
    assert strip_rich_text(cued) == "呀"
    assert [s.kind for s in cue_segs] == [
        "cue",
        "cue",
        "text",
        "paralinguistic",
        "paralinguistic",
        "paralinguistic",
        "paralinguistic",
        "paralinguistic",
    ]
    assert cue_segs[0].cue_kind == "emotion" and cue_segs[0].cue_name == EmotionName.HAPPY.value
    assert cue_segs[1].cue_kind == "action" and cue_segs[1].cue_name == ActionName.TILT_HEAD.value
    assert [s.paralinguistic for s in cue_segs[3:]] == [
        "laugh",
        "chuckle",
        "sigh",
        "inhale",
        "hum",
    ]


# ---------------------------------------------------------------------------
# DSP & stitching tests
# ---------------------------------------------------------------------------


def test_soft_limiter_crossfade_trim_extended_styles_and_paralinguistic() -> None:
    # Soft limiter prevents clipping even on 3x gain.
    hot = _sine_wave(440.0, 0.2, amp=0.5) * 3.0
    limited = apply_soft_limiter(hot, threshold=0.85, ceiling=0.98)
    assert limited.dtype == np.float32
    assert bool(np.all(np.isfinite(limited)))
    assert float(np.max(np.abs(limited))) <= 0.98
    assert float(np.sqrt(np.mean(limited**2))) > float(
        np.sqrt(np.mean(_sine_wave(440.0, 0.2, amp=0.5) ** 2))
    )

    # Trim keeps ~20ms margin instead of long leading/trailing silence.
    pad = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)
    core = _sine_wave(300.0, 0.2, amp=0.4)
    padded = np.concatenate([pad, core, pad])
    trimmed = trim_segment_silence(padded, SAMPLE_RATE, threshold=0.01, margin_ms=20.0)
    assert trimmed.size < padded.size
    assert trimmed.size >= core.size

    # Crossfade between speech chunks shortens by overlap while pauses preserve exact length.
    a = _sine_wave(300.0, 0.2)
    b = _sine_wave(450.0, 0.2)
    pause = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    joined_speech = crossfade_concat([(a, True), (b, True)], SAMPLE_RATE, crossfade_ms=15.0)
    expected_overlap = int(round(SAMPLE_RATE * 0.015))
    assert joined_speech.size == a.size + b.size - expected_overlap

    joined_pause = crossfade_concat(
        [(a, True), (pause, False), (b, True)], SAMPLE_RATE, crossfade_ms=15.0
    )
    assert joined_pause.size == a.size + pause.size + b.size

    # Breathy & whisper extended styles produce valid finite waveforms distinct from normal.
    for style in ("breathy", "whisper", "tongue_out", "cheek_puff"):
        styled = apply_extended_speech_style(core, SAMPLE_RATE, style)
        assert styled.shape == core.shape
        assert bool(np.all(np.isfinite(styled)))
        assert not np.allclose(styled, core)

    # Paralinguistic cues never crash or produce NaN/clipping.
    for cue in ("laugh", "chuckle", "sigh", "inhale", "hum"):
        pcm = synthesize_paralinguistic_cue(cue, SAMPLE_RATE)
        assert pcm.size > 0
        assert bool(np.all(np.isfinite(pcm)))
        assert float(np.max(np.abs(pcm))) <= 1.0


async def test_synthesize_rich_text_exact_offsets_and_no_clipping() -> None:
    synth = _FakeSynthesizer(lead_silence_sec=0.1, amp=0.55)
    text = "<音量=3|速度=1.2>你好</><停顿=0.5/><表情=开心/><动作=歪头/>我叫小云"
    stitched = await synthesize_rich_text_async(synth, text)
    assert stitched.plain_text == "你好我叫小云"
    assert stitched.segment_count == 3
    assert bool(np.all(np.isfinite(stitched.samples)))
    assert float(np.max(np.abs(stitched.samples))) <= 0.98
    assert len(stitched.stage_cues) == 2
    assert stitched.stage_cues[0].kind == "emotion"
    assert stitched.stage_cues[1].kind == "action"
    # Both cues follow the first segment + explicit 0.5s pause.
    assert stitched.stage_cues[0].offset_sec == stitched.stage_cues[1].offset_sec
    assert stitched.stage_cues[0].offset_sec > 0.55
    assert stitched.stage_cues[0].offset_sec < stitched.duration_sec
    assert synth.calls[0]["speed"] == pytest.approx(1.2)
    assert synth.calls[1]["speed"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TTSService subtitle stripping & cue cancellation
# ---------------------------------------------------------------------------


async def test_tts_service_strips_subtitles_and_cancels_stage_cues_on_stop() -> None:
    synth = _FakeSynthesizer(amp=0.5)
    player = _SlowRecordingPlayer(delay_sec=1.0)
    subtitles: list[str] = []
    cues_fired: list[TimedStageCue] = []

    service = TTSService(
        synth,  # type: ignore[arg-type]
        player=player,  # type: ignore[arg-type]
        realtime=True,
        subtitle_callback=subtitles.append,
        stage_cue_callback=cues_fired.append,
    )
    await service.start()
    try:
        task = asyncio.create_task(
            service.speak(
                "<表情=开心/>你好<停顿=0.4/><动作=歪头/>世界！",
                wait_done=True,
            )
        )
        # Wait until playback starts and immediate cue (offset=0.0) fires.
        for _ in range(50):
            if player.played and cues_fired:
                break
            await asyncio.sleep(0.01)
        assert subtitles == ["你好世界！"]
        assert len(cues_fired) == 1
        assert cues_fired[0].name == EmotionName.HAPPY.value

        # Interrupt before the 0.4s+ delayed action cue fires.
        await service.stop(fade_ms=0)
        res = await task
        assert res["interrupted"] is True
        await asyncio.sleep(0.55)
        # Delayed action cue must have been cancelled!
        assert len(cues_fired) == 1
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Spoken-text normalization tests
# ---------------------------------------------------------------------------


def test_normalize_spoken_text() -> None:
    assert normalize_spoken_text("你好") == "你好"
    assert normalize_spoken_text("Hello, world!") == "Hello, world!"
    assert normalize_spoken_text("**你好**, 今天天气真好!!! *歪头* （笑）") == (
        "你好，今天天气真好！"
    )
    assert normalize_spoken_text("### 标题 `代码` 圆周率是 3.14, 厉害吧?") == (
        "标题 代码 圆周率是 3.14，厉害吧？"
    )
    assert normalize_spoken_text("等等...。。。真的吗？？？") == "等等…真的吗？"


def test_v021_stage_directions_and_chunk_splitting() -> None:
    from openvts_live.tts.rich_text import split_rich_text_chunks

    # Hallucinated English action tags and stage-direction parens stripped cleanly.
    raw = (
        "你好呀<bounce ud/>！（蹦两下）我今天超开心（挥挥手），"
        "比如（比如草莓牛奶）和（32K 上下文），1 < 2 and 3 > 2。"
    )
    cleaned = strip_rich_text(raw)
    assert "<bounce ud/>" not in cleaned
    assert "（蹦两下）" not in cleaned
    assert "（挥挥手）" not in cleaned
    assert "（比如草莓牛奶）" in cleaned
    assert "（32K 上下文）" in cleaned
    assert "1 < 2 and 3 > 2" in cleaned

    for stage in ("（笑）", "（歪头）", "（眨眼）", "（吐舌头）", "（叹气）", "（蹦两下）"):
        assert stage not in strip_rich_text(f"哈喽{stage}呀")
        assert stage not in normalize_spoken_text(f"哈喽{stage}呀")

    # Anti-leak rule present without forcing short robotic replies.
    assert "蹦两下" in STATIC_SYSTEM_PREFIX
    assert "bounce ud" in STATIC_SYSTEM_PREFIX
    assert "简短" not in STATIC_SYSTEM_PREFIX

    # Single short sentence stays 1 chunk (zero overhead).
    assert len(split_rich_text_chunks("你好呀！")) == 1
    assert len(split_rich_text_chunks("<表情=开心/>你好<停顿=0.4/><动作=歪头/>世界！")) == 1

    # Long first clause flushes early at comma (>= 6 spoken chars) and carries span style.
    multi = (
        "<情绪=开心>今天天气真的超级好呀，我们来聊聊最近的新游戏吧！"
        "如果你也有好故事随时告诉我哦。</>"
    )
    chunks = split_rich_text_chunks(multi)
    assert len(chunks) >= 2
    assert "".join(s.text for s in chunks[0] if s.kind == "text") == "今天天气真的超级好呀，"
    assert all(s.style.emotion == "happy" for c in chunks for s in c if s.kind == "text")

    # Tiny tail stays attached instead of becoming an orphan chunk.
    tail_chunks = split_rich_text_chunks("今天天气真好呀，我们一起聊天吧。哦！")
    assert "".join(s.text for s in tail_chunks[-1] if s.kind == "text").endswith("哦！")


async def test_v021_streaming_tts_first_audio_voice_state_and_cancel() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.running_view import RunningViewWidget

    order: list[str] = []
    voice_states: list[str] = []
    speaking_states: list[bool] = []
    cues_fired: list[tuple[str, float]] = []
    chunk1_gate = asyncio.Event()

    class _StreamingSynth:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
        ) -> _FakeAudio:
            del voice_profile, voice_id, speed, pitch_shift
            self.calls.append(text)
            order.append(f"synth_start:{len(self.calls)-1}")
            if len(self.calls) == 2:
                await chunk1_gate.wait()
            order.append(f"synth_done:{len(self.calls)-1}")
            samples = _sine_wave(320.0, 0.2, amp=0.4)
            return _FakeAudio(samples=samples, sample_rate=SAMPLE_RATE, duration_sec=0.2)

    class _OrderPlayer:
        headless = True
        device = None

        def __init__(self) -> None:
            self.play_idx = 0
            self._stop = asyncio.Event()

        async def play(
            self,
            samples: Any,
            sample_rate: int,
            on_lipsync: Any = None,
            on_progress: Any = None,
            on_playback_start: Any = None,
            realtime: bool = True,
        ) -> bool:
            del samples, sample_rate, on_lipsync, on_progress, realtime
            idx = self.play_idx
            self.play_idx += 1
            if on_playback_start is not None:
                on_playback_start()
            order.append(f"play_start:{idx}")
            if idx == 0:
                # Release chunk 1 only AFTER chunk 0 has already started playing!
                chunk1_gate.set()
            return True

        async def stop(self, fade_ms: int = 120) -> None:
            del fade_ms
            self._stop.set()

    synth = _StreamingSynth()
    player = _OrderPlayer()
    service = TTSService(
        synth,  # type: ignore[arg-type]
        player=player,  # type: ignore[arg-type]
        realtime=False,
        tts_tier="high",
        voice_state_callback=voice_states.append,
        speaking_state_callback=speaking_states.append,
        stage_cue_callback=lambda cue: cues_fired.append((cue.name, cue.offset_sec)),
    )
    await service.start()
    try:
        res = await service.speak(
            "<表情=开心/>今天天气真的超级好呀，我们来聊聊最近特别有趣的新游戏吧！",
            wait_done=True,
        )
        assert res["completed"] is True
        assert res["chunks_count"] == 2
        # Chunk 0 started playing BEFORE chunk 1 finished synthesizing!
        assert order.index("play_start:0") < order.index("synth_done:1")
        assert voice_states == ["synthesizing", "speaking", "idle"]
        assert speaking_states == [True, False]
        assert len(cues_fired) == 1
        assert cues_fired[0][0] == EmotionName.HAPPY.value
    finally:
        await service.close()

    # Verify RunningViewWidget chip labels for synthesizing vs speaking vs idle.
    _app = QApplication.instance() or QApplication([])
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        rv = RunningViewWidget(AssetRepository(base_dir=Path(td)))
        try:
            rv._apply_voice_state("synthesizing")
            assert "说话声音：准备中" in rv.status_voice.text()
            rv._apply_voice_state("speaking")
            assert "说话声音：正在说话" in rv.status_voice.text()
            rv._apply_voice_state("idle")
            assert "说话声音：" in rv.status_voice.text()
            assert "正在说话" not in rv.status_voice.text()
            assert "准备中" not in rv.status_voice.text()
        finally:
            rv.close()


# ---------------------------------------------------------------------------
# KV Prefix-Cache layering tests
# ---------------------------------------------------------------------------


async def test_kv_prefix_cache_byte_identical_layers(tmp_path: Path) -> None:
    p1 = RolePersona(id="p1", name="小璃", system_prompt="元气少女主播。")
    p2 = RolePersona(id="p2", name="阿衡", system_prompt="沉稳深夜电台主播。")
    prompt_1 = build_persona_system_prompt(p1)
    prompt_2 = build_persona_system_prompt(p2)

    # Layer 0 is byte-identical across ALL personas.
    assert prompt_1.startswith(STATIC_SYSTEM_PREFIX)
    assert prompt_2.startswith(STATIC_SYSTEM_PREFIX)
    assert prompt_1 != prompt_2
    assert "<停顿=0.5/>" in STATIC_SYSTEM_PREFIX

    # Compact Layer-0 rich-text guide stays lean (~200 tokens, well under 720 chars).
    assert len(STATIC_SYSTEM_PREFIX) < 720

    # Two consecutive turns with different RAG / short-term / avatar_state keep
    # a byte-identical full system message!
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "嗯嗯"}}
                ]
            },
        )

    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.local/v1",
            api_key="sk-kv-test",
        ),
    )
    async with DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler)) as client:
        agent = LiveAgent(client)
        await agent.run_turn(
            "第一轮",
            system_prompt=prompt_1,
            rag_context="观众喜欢蓝莓",
            short_term_context="A：你好",
            avatar_state_context="- 当前表情：neutral",
        )
        await agent.run_turn(
            "第二轮",
            system_prompt=prompt_1,
            rag_context="观众喜欢抹茶",
            short_term_context="B：晚上好",
            avatar_state_context="- 当前表情：happy（持续保持中）",
        )

    assert len(captured) == 2
    sys_1 = captured[0]["messages"][0]["content"]
    sys_2 = captured[1]["messages"][0]["content"]
    assert sys_1 == sys_2
    assert sys_1.startswith(prompt_1)
    assert "蓝莓" not in sys_1 and "抹茶" not in sys_2
    assert "蓝莓" in captured[0]["messages"][1]["content"]
    assert "抹茶" in captured[1]["messages"][1]["content"]

    # Standalone _compose_system_prompt still orders Layer 0 -> Layer 1 -> Layer 2.
    composed = _compose_system_prompt(
        prompt_1,
        rag_context="R",
        short_term_context="S",
        avatar_state_context="A",
    )
    assert composed.startswith(STATIC_SYSTEM_PREFIX)
    p0 = composed.index(STATIC_SYSTEM_PREFIX)
    p_rag = composed.index("## 记忆与设定参考")
    p_st = composed.index("## 最近对话窗口")
    p_av = composed.index("## 当前形象状态")
    assert p0 < p_rag < p_st < p_av


async def test_orchestrator_wires_stage_cues_and_strips_memory(tmp_path: Path) -> None:
    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.local/v1",
            api_key="sk-orch-rich",
        ),
    )
    persona = RolePersona(id="pr", name="小云", system_prompt="测试主播。")
    preset = CharacterPreset(
        id="preset-r",
        name="小云",
        persona_id=persona.id,
        voice_pack_id="vr",
        long_term_vault_id="vaultr",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "<表情=开心/>你好<停顿=0.1/>世界！",
                        },
                    }
                ]
            },
        )

    controller = VTSController(client=None, tracking_profile="ios")
    synth = _FakeSynthesizer(amp=0.4)
    player = _SlowRecordingPlayer(delay_sec=0.0)
    tts = TTSService(synth, player=player, realtime=False)  # type: ignore[arg-type]
    await tts.start()
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=controller,
        tts_service=tts,
        llm_client=llm,
    )
    try:
        await orch.handle_user_text("打个招呼")
        for _ in range(100):
            if player.played:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        recent = orch.memory_service.short_term.list_recent(preset.id, limit=5)
        assistant_entry = [r for r in recent if r.role == "assistant"][-1]
        assert assistant_entry.content == "你好世界！"
        assert "<" not in assistant_entry.content
        assert controller.mixer.active_emotion == EmotionName.HAPPY
    finally:
        await orch.close()
        await tts.close()
        await llm.aclose()


async def test_rich_text_48khz_leading_pause_and_explicit_normal_style() -> None:
    """P2-2: leading pause adopts synthesizer 48 kHz SR; P2-4: <语气=正常> overrides base style."""
    from openvts_live.tts.rich_text import _effective_segment_params

    class _Synth48k:
        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
        ) -> _FakeAudio:
            del voice_profile, voice_id, speed, pitch_shift
            dur = 0.1 * max(1, len(text))
            return _FakeAudio(
                samples=_sine_wave(440.0, dur, amp=0.4, sr=48000),
                sample_rate=48000,
                duration_sec=dur,
            )

    stitched = await synthesize_rich_text_async(_Synth48k(), "<停顿=0.5/>你好")
    assert stitched.sample_rate == 48000
    assert stitched.duration_sec == pytest.approx(0.7, abs=0.06)

    segs = parse_rich_text("<语气=正常>你好</>")
    _, _, _, resolved_style, _ = _effective_segment_params(
        segs[0].style,
        base_speed=1.0,
        base_pitch_shift=0.0,
        base_speech_style="tongue_out",
    )
    assert resolved_style == "normal"

    plain_segs = parse_rich_text("你好")
    _, _, _, inherited_style, _ = _effective_segment_params(
        plain_segs[0].style,
        base_speed=1.0,
        base_pitch_shift=0.0,
        base_speech_style="tongue_out",
    )
    assert inherited_style == "tongue_out"


async def test_tts_service_starts_stage_cues_at_playback_start() -> None:
    """P2-3: stage cues wait for on_playback_start so stream-open delay does not fire cues early."""
    import time

    synth = _FakeSynthesizer(amp=0.4)
    events: list[tuple[str, float]] = []

    class _DelayedStartPlayer:
        headless = True

        @property
        def device(self) -> None:
            return None

        async def play(
            self,
            samples: Any,
            sample_rate: int,
            *,
            on_lipsync: Any = None,
            on_progress: Any = None,
            on_playback_start: Any = None,
            realtime: bool = True,
        ) -> bool:
            del samples, sample_rate, on_lipsync, on_progress, realtime
            await asyncio.sleep(0.18)
            events.append(("play_start", time.monotonic()))
            if on_playback_start is not None:
                on_playback_start()
            await asyncio.sleep(0.25)
            return True

        async def stop(self, fade_ms: int = 120) -> None:
            del fade_ms

    service = TTSService(
        synth,  # type: ignore[arg-type]
        player=_DelayedStartPlayer(),  # type: ignore[arg-type]
        realtime=True,
        stage_cue_callback=lambda cue: events.append((cue.name, time.monotonic())),
    )
    await service.start()
    try:
        res = await service.speak("<表情=开心/>你好<停顿=0.05/><动作=歪头/>呀", wait_done=True)
        assert res["completed"] is True
        play_ts = next(ts for name, ts in events if name == "play_start")
        happy_ts = next(ts for name, ts in events if name == EmotionName.HAPPY.value)
        assert happy_ts >= play_ts
    finally:
        await service.close()


def test_window_strips_rich_text_in_chat_log_and_preview_subtitle(tmp_path: Path) -> None:
    """P1-1: in-app reply log and preview subtitle strip rich-text tags."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.window import OpenVTSMainWindow

    _app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)
    window = OpenVTSMainWindow(repo=repo)
    try:
        event = StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            content="打招呼",
        )
        raw_reply = "<表情=开心/><音量=2>你好</><停顿=0.3/>世界！"
        fake_result = type(
            "_Res",
            (),
            {
                "text": raw_reply,
                "finish_reason": "stop",
                "rounds_used": 1,
                "usage": {},
                "error": "",
            },
        )()
        window.home_page._on_orchestrator_turn_result(event, fake_result)
        rv = window.home_page.running_view
        log_texts = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
        assert any("你好世界！" in line for line in log_texts)
        assert all("<" not in line for line in log_texts)
        assert "你好世界！" in rv.subtitle_label.text()
        assert "<" not in rv.subtitle_label.text()
    finally:
        window.close()


async def test_orchestrator_detach_callbacks_restores_stage_cue_callback(tmp_path: Path) -> None:
    """Verify detach_callbacks() restores the prior stage_cue_callback on TTSService."""
    prior_cues: list[TimedStageCue] = []
    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.local/v1",
            api_key="sk-detach-test",
        ),
    )
    persona = RolePersona(id="pd", name="小云", system_prompt="测试")
    preset = CharacterPreset(
        id="preset-d",
        name="小云",
        persona_id=persona.id,
        voice_pack_id="vd",
        long_term_vault_id="vaultd",
    )
    controller = VTSController(client=None, tracking_profile="ios")
    synth = _FakeSynthesizer(amp=0.4)
    player = _SlowRecordingPlayer(delay_sec=0.0)
    tts = TTSService(
        synth,  # type: ignore[arg-type]
        player=player,  # type: ignore[arg-type]
        realtime=False,
        stage_cue_callback=prior_cues.append,
    )
    llm = DirectLLMClient(
        cfg.llm,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ]
                },
            )
        ),
    )
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=controller,
        tts_service=tts,
        llm_client=llm,
    )
    assert tts._stage_cue_callback is not None
    assert tts._stage_cue_callback != prior_cues.append
    orch.detach_callbacks()
    assert tts._stage_cue_callback == prior_cues.append
    await orch.close()
    await llm.aclose()


async def test_route_aware_native_emotion_and_style_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify rich_text uses route-aware native hooks so DSP runs on non-native paths."""
    from types import SimpleNamespace

    from openvts_live.tts import rich_text as rt_mod
    from openvts_live.tts.cosyvoice_engine import CosyVoiceTTSEngine
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine, SynthesizedAudio

    dsp_styles: list[str] = []
    real_apply = rt_mod.apply_extended_speech_style

    def _spy_apply(
        samples: np.ndarray, sr: int, style: str, *args: Any, **kwargs: Any
    ) -> np.ndarray:
        if style and style != "normal":
            dsp_styles.append(style)
        return real_apply(samples, sr, style, *args, **kwargs)

    monkeypatch.setattr(rt_mod, "apply_extended_speech_style", _spy_apply)

    class _RecordingSynth:
        def __init__(self, target: Any) -> None:
            self._target = target
            self.calls: list[dict[str, Any]] = []

        def supports_native_emotion_for(
            self,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
        ) -> bool:
            return self._target.supports_native_emotion_for(
                voice_profile=voice_profile, voice_id=voice_id
            )

        def supports_native_speaking_style_for(
            self,
            style: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
        ) -> bool:
            return self._target.supports_native_speaking_style_for(
                style, voice_profile=voice_profile, voice_id=voice_id
            )

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            emotion: str | None = None,
            emotion_intensity: float | None = None,
            speaking_style: str | None = None,
        ) -> SynthesizedAudio:
            self.calls.append(
                {
                    "text": text,
                    "speed": speed,
                    "pitch_shift": pitch_shift,
                    "emotion": emotion,
                    "emotion_intensity": emotion_intensity,
                    "speaking_style": speaking_style,
                }
            )
            sr = 24000
            samples = np.full(sr // 5, 0.2, dtype=np.float32)
            return SynthesizedAudio(
                samples=samples,
                sample_rate=sr,
                duration_sec=0.2,
                voice_id=voice_id or "",
                text=text,
                engine_name="spy",
            )

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")
    clone_profile = SimpleNamespace(
        id="custom_clone",
        tracks=[SimpleNamespace(source_type="files", weight=1.0, file_paths=[str(ref_wav)])],
    )
    segs = rt_mod.parse_rich_text("<语气=悄悄话>秘密</><情绪=开心:0.9>开心</>")

    # 1. Indextts25TTSEngine -> native 8-dim emotion vector, speaking_style uses DSP
    idx_eng = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    try:
        assert idx_eng.supports_native_emotion_for(voice_profile=clone_profile) is True
        assert (
            idx_eng.supports_native_speaking_style_for("whisper", voice_profile=clone_profile)
            is False
        )
        assert idx_eng.supports_native_emotion_for(voice_profile=None) is True
        assert idx_eng.supports_native_speaking_style_for("whisper", voice_profile=None) is False

        dsp_styles.clear()
        spy_clone = _RecordingSynth(idx_eng)
        await rt_mod.synthesize_rich_text_segments_async(
            spy_clone, segs, voice_profile=clone_profile
        )
        assert "whisper" in dsp_styles
        assert all(c["speaking_style"] is None for c in spy_clone.calls)
        assert spy_clone.calls[1]["speed"] == 1.0
        assert spy_clone.calls[1]["pitch_shift"] == 0.0
    finally:
        idx_eng.close()

    # 3. CosyVoiceTTSEngine missing-weights fallback and JP -> NOT native, DSP must run
    cosy_missing = CosyVoiceTTSEngine(runtime_dir=tmp_path / "missing_rt", language="ZH")
    monkeypatch.setattr(cosy_missing, "is_real_model_ready", lambda: False)
    assert cosy_missing.supports_native_emotion_for() is False
    assert cosy_missing.supports_native_speaking_style_for("whisper") is False
    dsp_styles.clear()
    spy_cosy_fb = _RecordingSynth(cosy_missing)
    await rt_mod.synthesize_rich_text_segments_async(spy_cosy_fb, segs)
    assert "whisper" in dsp_styles
    assert all(c["speaking_style"] is None for c in spy_cosy_fb.calls)
    assert spy_cosy_fb.calls[1]["speed"] != 1.0 or spy_cosy_fb.calls[1]["pitch_shift"] != 0.0

    cosy_jp = CosyVoiceTTSEngine(runtime_dir=tmp_path / "jp_rt", language="JP")
    monkeypatch.setattr(cosy_jp, "is_real_model_ready", lambda: True)
    assert cosy_jp.supports_native_emotion_for() is False
    assert cosy_jp.supports_native_speaking_style_for("breathy") is False
    dsp_styles.clear()
    spy_cosy_jp = _RecordingSynth(cosy_jp)
    await rt_mod.synthesize_rich_text_segments_async(spy_cosy_jp, segs)
    assert "whisper" in dsp_styles
    assert all(c["speaking_style"] is None for c in spy_cosy_jp.calls)
    assert spy_cosy_jp.calls[1]["speed"] != 1.0 or spy_cosy_jp.calls[1]["pitch_shift"] != 0.0

    # 4. GptSovitsV2ProPlusEngine (0.7.8 low/medium) -> NOT native, emotion prosody & DSP must run
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    gsv_eng = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "gsv_rt", tier="low")
    assert gsv_eng.supports_native_emotion_for() is False
    assert gsv_eng.supports_native_speaking_style_for("whisper") is False
    assert rt_mod._synthesizer_handles_native_style(gsv_eng, "whisper") is False
    dsp_styles.clear()
    spy_gsv = _RecordingSynth(gsv_eng)
    await rt_mod.synthesize_rich_text_segments_async(spy_gsv, segs)
    assert "whisper" in dsp_styles
    assert all(c["speaking_style"] is None for c in spy_gsv.calls)
    assert spy_gsv.calls[1]["speed"] != 1.0 or spy_gsv.calls[1]["pitch_shift"] != 0.0

    # 5. Generic **kwargs synthesizer without explicit speaking_style hook must NOT be treated as native
    class _KwargsOnlySynth:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def synthesize_async(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            self.calls.append({"text": text, **kwargs})
            sr = 24000
            return SynthesizedAudio(
                samples=np.full(sr // 5, 0.2, dtype=np.float32),
                sample_rate=sr,
                duration_sec=0.2,
                voice_id="",
                text=text,
                engine_name="kwargs_only",
            )

    kw_synth = _KwargsOnlySynth()
    assert rt_mod._synthesizer_handles_native_style(kw_synth, "whisper") is False
    assert rt_mod._synthesizer_handles_native_style(kw_synth, "breathy") is False
    dsp_styles.clear()
    await rt_mod.synthesize_rich_text_segments_async(kw_synth, segs)
    assert "whisper" in dsp_styles
    assert all(c.get("speaking_style") is None for c in kw_synth.calls)
