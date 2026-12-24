"""R4 vocal emotion / audio events in prompts and R5 varied idle talk + time awareness."""

from __future__ import annotations

import random
from datetime import datetime

import numpy as np
import pytest

from openvts_live.danmaku.base import SchedulerConfig
from openvts_live.danmaku.scheduler import IDLE_INTENT_TEMPLATES, DanmakuScheduler
from openvts_live.llm.agent import _format_event_prompt, format_audio_events, format_vocal_emotion
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import format_time_context, time_of_day_bucket
from openvts_live.stt.asr import ASRResult, extract_sensevoice_audio_events, parse_sensevoice_text
from openvts_live.stt.service import STTService
from openvts_live.stt.vad import EnergyVAD

# ---------------------------------------------------------------------------
# R4
# ---------------------------------------------------------------------------


def _mic_event(**metadata: object) -> StreamEvent:
    return StreamEvent(
        platform=Platform.MICROPHONE,
        event_type=EventType.SPEECH,
        priority=EventPriority.P0_MIC,
        user_name="主播",
        content="哈哈你看这个",
        metadata=dict(metadata),
    )


def test_event_prompt_includes_vocal_emotion_and_audio_events() -> None:
    prompt = _format_event_prompt(
        _mic_event(emotion="HAPPY", audio_events=["Laughter", "Applause"])
    )
    lines = prompt.splitlines()
    assert lines[0] == "【来源：电脑前的真人 · 麦克风】"
    assert "语气：听起来很开心" in lines
    assert "（伴随笑声、掌声）" in lines

    for neutral in ("NEUTRAL", "", "EMO_UNKNOWN", None, "weird"):
        assert "语气" not in _format_event_prompt(_mic_event(emotion=neutral))
    assert "伴随" not in _format_event_prompt(_mic_event(audio_events=["Speech"]))
    assert format_vocal_emotion("<|SAD|>") == "听起来有点难过"
    assert format_vocal_emotion("surprised") == "听起来很惊讶"
    assert format_audio_events("Cough") == "（伴随咳嗽）"
    assert format_audio_events(None) == ""


def test_sensevoice_audio_event_tags_are_preserved() -> None:
    raw = "<|zh|><|HAPPY|><|Laughter|><|withitn|>哈哈好好笑"
    text, lang, emotion = parse_sensevoice_text(raw)
    assert (text, lang, emotion) == ("哈哈好好笑", "zh", "HAPPY")
    assert extract_sensevoice_audio_events(raw) == ("Laughter",)
    assert extract_sensevoice_audio_events("你好", event="<|Applause|>") == ("Applause",)
    assert extract_sensevoice_audio_events("<|Speech|>你好", event="<|Speech|>") == ()


async def test_stt_service_forwards_audio_events_into_metadata() -> None:
    class _ASR:
        backend_name = "fake-asr"
        is_ready = True

        def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> ASRResult:
            return ASRResult(
                text="哈哈哈",
                language="zh",
                emotion="HAPPY",
                duration_s=0.4,
                backend="fake-asr",
                audio_events=("Laughter",),
            )

    received: list[StreamEvent] = []

    async def _on_event(event: StreamEvent) -> None:
        received.append(event)

    vad = EnergyVAD(
        threshold_rms=0.05, min_speech_ms=100, min_silence_ms=200, pre_roll_ms=0, sample_rate=16000
    )
    service = STTService(asr=_ASR(), vad=vad, on_speech_event=_on_event)
    tone = (0.2 * np.sin(np.arange(int(16000 * 0.3)) * 0.2)).astype(np.float32)
    await service.start()
    await service.feed_audio(tone, sample_rate=16000)
    await service.feed_audio(np.zeros(int(16000 * 0.24), dtype=np.float32), sample_rate=16000)
    await service.stop()
    assert len(received) == 1
    assert received[0].metadata["audio_events"] == ["Laughter"]
    assert received[0].metadata["emotion"] == "HAPPY"


# ---------------------------------------------------------------------------
# R5: idle talk variety
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _idle_scheduler(
    seed: int = 7, topics: list[str] | None = None
) -> tuple[DanmakuScheduler, _Clock]:
    clock = _Clock()
    sched = DanmakuScheduler(
        config=SchedulerConfig(idle_heartbeat_seconds=40.0),
        clock=clock,
        rng=random.Random(seed),
    )
    if topics is not None:
        sched.set_idle_topics(topics)
    return sched, clock


def _next_idle(sched: DanmakuScheduler, clock: _Clock) -> StreamEvent:
    clock.now += 60.0  # past even the +25% jittered interval
    batch = sched._pop_next_batch(clock.now, force=False)
    assert batch is not None
    assert batch.merged_event.event_type == EventType.IDLE_TICK
    return batch.merged_event


def test_idle_ticks_rotate_intents_topics_and_report_streak() -> None:
    sched, clock = _idle_scheduler(topics=["最近的番剧", "周末计划", "猫猫", "夜宵"])
    events = [_next_idle(sched, clock) for _ in range(8)]
    intents = [ev.metadata["idle_intent"] for ev in events]
    assert set(intents) <= set(IDLE_INTENT_TEMPLATES)
    assert len(set(intents)) >= 3
    for i in range(2, len(intents)):
        assert intents[i] not in intents[i - 2 : i]  # never repeats the last two intents
    topics = [ev.metadata["idle_topic"] for ev in events if "idle_topic" in ev.metadata]
    for topic in topics:
        assert any(topic in ev.content for ev in events)
    assert all(ev.content.startswith("直播间暂时比较安静") for ev in events)
    assert [ev.metadata["idle_streak"] for ev in events] == list(range(1, 9))
    assert "已经连续安静了 2 轮" in events[1].content
    assert "连续安静" not in events[0].content
    assert sched.get_stats()["idle_streak"] == 8

    # Without topics the "topic" intent is never chosen.
    bare, bare_clock = _idle_scheduler(seed=1)
    assert all(_next_idle(bare, bare_clock).metadata["idle_intent"] != "topic" for _ in range(10))


async def test_idle_streak_resets_after_real_activity() -> None:
    sched, clock = _idle_scheduler()
    _next_idle(sched, clock)
    _next_idle(sched, clock)
    assert sched.idle_streak == 2
    danmaku = StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.DANMAKU,
        priority=EventPriority.P2_DANMAKU,
        user_id="u1",
        user_name="观众",
        content="在吗",
    )
    assert sched.submit(danmaku)
    batches = await sched.flush(force=True)
    assert batches and sched.idle_streak == 0
    assert _next_idle(sched, clock).metadata["idle_streak"] == 1


def test_idle_heartbeat_jitter_is_bounded_and_seed_deterministic() -> None:
    def intervals(seed: int) -> list[float]:
        sched, clock = _idle_scheduler(seed=seed)
        values = []
        for _ in range(20):
            values.append(sched._effective_idle_interval())
            assert sched._effective_idle_interval() == values[-1]  # stable while waiting
            clock.now += 1.0
            sched._last_activity_ts = clock.now  # activity moves the anchor
        return values

    first = intervals(11)
    assert first == intervals(11)
    assert first != intervals(12)
    assert all(30.0 <= v <= 50.0 for v in first)
    assert len({round(v, 6) for v in first}) > 5

    sched, clock = _idle_scheduler()
    interval = sched._effective_idle_interval()
    clock.now = sched._last_activity_ts + interval - 0.01
    assert sched._pop_next_batch(clock.now, force=False) is None
    clock.now = sched._last_activity_ts + interval + 0.01
    assert sched._pop_next_batch(clock.now, force=False) is not None


def test_external_idle_tick_events_also_get_varied_prompts() -> None:
    sched, _clock = _idle_scheduler(topics=["夜宵"])
    tick = StreamEvent(
        platform=Platform.SYSTEM,
        event_type=EventType.IDLE_TICK,
        priority=EventPriority.P3_IDLE,
        content="idle",
    )
    assert sched.submit(tick)
    batch = sched._pop_next_batch(sched._clock(), force=False)
    assert batch is not None
    assert batch.merged_event.metadata["idle_intent"] in IDLE_INTENT_TEMPLATES
    assert batch.merged_event.content.startswith("直播间暂时比较安静")


# ---------------------------------------------------------------------------
# R5: time awareness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hour", "bucket"),
    [
        (5, "清晨"),
        (7, "清晨"),
        (8, "上午"),
        (11, "中午"),
        (13, "下午"),
        (17, "傍晚"),
        (19, "晚上"),
        (22, "晚上"),
        (23, "深夜"),
        (0, "深夜"),
        (4, "深夜"),
    ],
)
def test_time_of_day_buckets(hour: int, bucket: str) -> None:
    assert time_of_day_bucket(hour) == bucket


def test_format_time_context_elapsed_minutes() -> None:
    start = datetime(2026, 12, 24, 20, 0)
    assert format_time_context(datetime(2026, 12, 24, 20, 0, 30), start) == (
        "现在是晚上（20:00），这场直播刚开始不久。"
    )
    assert format_time_context(datetime(2026, 12, 24, 21, 15), start) == (
        "现在是晚上（21:15），这场直播已经进行了约 75 分钟。"
    )
    assert format_time_context(datetime(2026, 12, 24, 9, 5), None) == "现在是上午（09:05）。"
