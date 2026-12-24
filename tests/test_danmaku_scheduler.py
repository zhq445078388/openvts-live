"""Tests for danmaku base contracts and DanmakuScheduler."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import pytest

from openvts_live.danmaku.base import (
    AggregatedBatch,
    DanmakuAdapter,
    DanmakuFilterConfig,
    SchedulerConfig,
)
from openvts_live.danmaku.scheduler import DanmakuScheduler
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent


class FakeClock:
    """Deterministic injectable monotonic clock."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class DummyAdapter:
    """Minimal implementation verifying DanmakuAdapter protocol conformance."""

    platform = Platform.BILIBILI

    def __init__(self) -> None:
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self, on_event: Callable[[StreamEvent], Any]) -> None:
        self._running = True
        on_event(
            StreamEvent(
                platform=self.platform,
                event_type=EventType.DANMAKU,
                priority=EventPriority.P2_DANMAKU,
                user_id="u1",
                user_name="观众",
                content="hi",
            )
        )

    async def stop(self) -> None:
        self._running = False

    def get_status(self) -> dict[str, Any]:
        return {"running": self._running}


def _make_danmaku(
    user_idx: int,
    content: str,
    *,
    platform: Platform = Platform.BILIBILI,
    user_name: str | None = None,
) -> StreamEvent:
    return StreamEvent(
        platform=platform,
        event_type=EventType.DANMAKU,
        priority=EventPriority.P2_DANMAKU,
        user_id=f"u{user_idx}",
        user_name=user_name if user_name is not None else f"观众{user_idx}",
        content=content,
    )


def _make_gift(
    user_id: str,
    user_name: str,
    gift_name: str,
    *,
    gift_count: int = 1,
    amount_cny: float | None = 1.0,
    content: str = "",
) -> StreamEvent:
    return StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.GIFT,
        priority=EventPriority.P1_PAID,
        user_id=user_id,
        user_name=user_name,
        gift_name=gift_name,
        gift_count=gift_count,
        amount_cny=amount_cny,
        content=content,
    )


def test_danmaku_adapter_protocol_runtime_checkable() -> None:
    adapter = DummyAdapter()
    assert isinstance(adapter, DanmakuAdapter)


def test_invalid_regex_is_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    cfg = DanmakuFilterConfig(
        blocked_words=["违禁词"],
        blocked_regexes=["[invalid(regex", r"http\S+", "   "],
    )
    with caplog.at_level(logging.WARNING):
        compiled = cfg.compile_blocked_regexes()

    assert len(compiled) == 1
    assert any("invalid blocked regex" in rec.message.lower() for rec in caplog.records)

    scheduler = DanmakuScheduler(config=SchedulerConfig(filter=cfg))
    assert scheduler.submit(_make_danmaku(1, "快看 http://example.com 链接")) is False
    assert scheduler.submit(_make_danmaku(2, "这里有违禁词哦")) is False
    assert scheduler.submit(_make_danmaku(3, "正常弹幕")) is True
    stats = scheduler.get_stats()
    assert stats["received"] == 3
    assert stats["filtered"] == 2


async def test_500_event_burst_stress_dedupe_filter_and_budget() -> None:
    clock = FakeClock()
    batches: list[AggregatedBatch] = []
    max_prompt_chars = 220

    cfg = SchedulerConfig(
        danmaku_window_seconds=0.5,
        max_danmaku_batch_size=12,
        max_prompt_chars=max_prompt_chars,
        max_queue_size=120,
        idle_heartbeat_seconds=0.0,
        filter=DanmakuFilterConfig(
            blocked_words=["广告", "加微"],
            blocked_regexes=[r"(?i)spam\d+", "[broken("],
            per_user_cooldown_seconds=1.0,
            dedupe_window_seconds=6.0,
        ),
    )
    scheduler = DanmakuScheduler(config=cfg, on_batch=batches.append, clock=clock)

    started = time.perf_counter()
    # 15 unique users send identical "666" -> collapsed with participant attribution
    for i in range(15):
        assert scheduler.submit(_make_danmaku(i, "666")) is True

    # 85 spam / blocked events
    for i in range(15, 100):
        text = "加微领福利" if i % 2 == 0 else f"SPAM{i}"
        assert scheduler.submit(_make_danmaku(i, text)) is False

    # 400 unique long/short danmaku events (exceeding max_queue_size=120 -> drop oldest P2)
    for i in range(100, 500):
        text = f"话题{i}：" + ("你好世界" * 20 if i % 5 == 0 else "今天直播好棒")
        scheduler.submit(_make_danmaku(i, text))
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0
    await scheduler.flush(force=True)

    stats = scheduler.get_stats()
    assert stats["received"] == 500
    assert stats["filtered"] == 85
    assert stats["deduped"] == 14
    assert stats["dropped"] > 0
    assert stats["dispatched_batches"] == len(batches)
    assert stats["queue_depths"] == {
        "P0_MIC": 0,
        "P1_PAID": 0,
        "P2_DANMAKU": 0,
        "P3_IDLE": 0,
    }

    assert batches
    for batch in batches:
        assert isinstance(batch.merged_event, StreamEvent)
        assert batch.merged_event.content.strip()
        assert len(batch.merged_event.content) <= max_prompt_chars
        meta = batch.merged_event.metadata
        assert {"batch_size", "collapsed_duplicates", "dropped_count", "is_preempt"} <= set(meta)

    # Confirm the collapsed consensus line if still in queue after drop-oldest?
    # Note: 400 unique > max_queue_size=120 drops the oldest items including "666".
    # Verify exact collapsed string on a dedicated non-overflowing burst right below.
    clock2 = FakeClock()
    collapse_batches: list[AggregatedBatch] = []
    scheduler2 = DanmakuScheduler(
        config=SchedulerConfig(
            max_prompt_chars=300,
            idle_heartbeat_seconds=0.0,
            filter=DanmakuFilterConfig(dedupe_window_seconds=6.0),
        ),
        on_batch=collapse_batches.append,
        clock=clock2,
    )
    for i in range(15):
        assert scheduler2.submit(_make_danmaku(i, "  666  ")) is True
    await scheduler2.flush(force=True)
    assert len(collapse_batches) == 1
    assert (
        "观众0(id:u0)×1、观众1(id:u1)×1、观众2(id:u2)×1 等15人（共×15，其余各×1）：666"
        in collapse_batches[0].merged_event.content
    )
    assert collapse_batches[0].collapsed_duplicates == 14
    assert collapse_batches[0].merged_event.metadata["batch_size"] == 15
    assert collapse_batches[0].merged_event.metadata["unique_users"] == 15


async def test_priority_ordering_and_paid_combo_merging() -> None:
    clock = FakeClock()
    dispatched: list[AggregatedBatch] = []

    cfg = SchedulerConfig(
        danmaku_window_seconds=0.05,
        paid_combo_window_seconds=0.5,
        idle_heartbeat_seconds=0.0,
        filter=DanmakuFilterConfig(
            blocked_words=["违禁"],
            per_user_cooldown_seconds=10.0,
        ),
    )
    scheduler = DanmakuScheduler(config=cfg, on_batch=dispatched.append, clock=clock)

    # Enqueue P2 first.
    assert scheduler.submit(_make_danmaku(1, "普通弹幕1")) is True
    # Enqueue rapid P1 gift combo (even with blocked word & same user within cooldown!).
    assert scheduler.submit(_make_gift("vip1", "富哥", "火箭", gift_count=1, amount_cny=100.0))
    clock.advance(0.2)
    assert scheduler.submit(
        _make_gift("vip1", "富哥", "火箭", gift_count=2, amount_cny=200.5, content="违禁词不过滤")
    )
    # Enqueue a SuperChat.
    assert scheduler.submit(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.SUPERCHAT,
            priority=EventPriority.P1_PAID,
            user_id="vip2",
            user_name="老板",
            amount_cny=50.0,
            content="超长留言" * 1000,
        )
    )

    # Even though P2 window (0.05s) has passed, P1 must strictly hold P2 back until ready.
    not_yet = await scheduler.flush(force=False)
    assert not_yet == []

    # Advance past paid_combo_window_seconds (0.5s).
    clock.advance(0.4)
    batches = await scheduler.flush(force=False)
    assert [b.priority for b in batches] == [
        EventPriority.P1_PAID,
        EventPriority.P1_PAID,
        EventPriority.P2_DANMAKU,
    ]

    gift_batch = batches[0]
    assert gift_batch.merged_event.gift_count == 3
    assert gift_batch.merged_event.amount_cny == pytest.approx(300.5)
    assert gift_batch.collapsed_duplicates == 1
    assert "火箭 ×3" in gift_batch.merged_event.content
    assert "¥300.50" in gift_batch.merged_event.content

    sc_batch = batches[1]
    assert sc_batch.merged_event.event_type == EventType.SUPERCHAT
    assert len(sc_batch.merged_event.content) <= cfg.max_prompt_chars


async def test_p0_mic_preemption_invokes_callback_and_dispatches_first() -> None:
    clock = FakeClock()
    dispatched: list[AggregatedBatch] = []
    preempted_sync: list[StreamEvent] = []
    preempted_async: list[StreamEvent] = []

    async def on_preempt(ev: StreamEvent) -> None:
        await asyncio.sleep(0)
        preempted_async.append(ev)

    def on_preempt_wrapper(ev: StreamEvent) -> Any:
        preempted_sync.append(ev)
        return on_preempt(ev)

    cfg = SchedulerConfig(
        danmaku_window_seconds=0.1,
        paid_combo_window_seconds=0.1,
        idle_heartbeat_seconds=0.0,
        filter=DanmakuFilterConfig(blocked_words=["屏蔽"], per_user_cooldown_seconds=60.0),
    )
    scheduler = DanmakuScheduler(
        config=cfg,
        on_batch=dispatched.append,
        on_preempt=on_preempt_wrapper,
        clock=clock,
    )

    scheduler.submit(_make_danmaku(1, "普通弹幕"))
    scheduler.submit(_make_gift("u2", "观众2", "小心心", gift_count=1, amount_cny=1.0))

    mic_event = StreamEvent(
        platform=Platform.MICROPHONE,
        event_type=EventType.SPEECH,
        priority=EventPriority.P0_MIC,
        user_id="host",
        user_name="主播",
        content="屏蔽词也不拦截",
    )
    assert scheduler.submit(mic_event) is True
    assert preempted_sync == [mic_event]

    # Let the scheduled async preemption task complete.
    await asyncio.sleep(0.02)
    assert preempted_async == [mic_event]

    clock.advance(0.2)
    batches = await scheduler.flush(force=False)
    assert [b.priority for b in batches] == [
        EventPriority.P0_MIC,
        EventPriority.P1_PAID,
        EventPriority.P2_DANMAKU,
    ]
    assert batches[0].is_preempt is True
    assert batches[0].merged_event.metadata["is_preempt"] is True
    assert scheduler.get_stats()["preemptions"] == 1


def test_per_user_cooldown_and_bounded_user_map_eviction() -> None:
    clock = FakeClock()
    cfg = SchedulerConfig(
        max_tracked_users=32,
        max_dedupe_entries=32,
        idle_heartbeat_seconds=0.0,
        filter=DanmakuFilterConfig(per_user_cooldown_seconds=1.5, dedupe_window_seconds=0.0),
    )
    scheduler = DanmakuScheduler(config=cfg, clock=clock)

    assert scheduler.submit(_make_danmaku(1, "第一条")) is True
    clock.advance(0.5)
    assert scheduler.submit(_make_danmaku(1, "刷屏第二条")) is False
    clock.advance(1.1)
    assert scheduler.submit(_make_danmaku(1, "冷却后第三条")) is True

    # Submit many unique users to verify bounded LRU eviction.
    for i in range(500):
        clock.advance(0.01)
        scheduler.submit(_make_danmaku(1000 + i, f"你好{i}"))

    stats = scheduler.get_stats()
    assert stats["tracked_users"] <= cfg.max_tracked_users
    assert stats["tracked_dedupe_keys"] <= cfg.max_dedupe_entries


async def test_p3_busy_drop_and_idle_heartbeat_reset() -> None:
    clock = FakeClock()
    dispatched: list[AggregatedBatch] = []

    cfg = SchedulerConfig(
        danmaku_window_seconds=0.5,
        idle_heartbeat_seconds=0.1,
        filter=DanmakuFilterConfig(ignore_enter_and_like_when_busy=True),
    )
    scheduler = DanmakuScheduler(config=cfg, on_batch=dispatched.append, clock=clock)

    # Busy because P2 is pending -> ENTER/LIKE dropped.
    scheduler.submit(_make_danmaku(1, "活跃弹幕"))
    enter_ev = StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.ENTER,
        priority=EventPriority.P3_IDLE,
        user_id="e1",
        user_name="路人",
    )
    assert scheduler.submit(enter_ev) is False

    # Drain P2 so scheduler becomes idle.
    await scheduler.flush(force=True)
    assert len(dispatched) == 1

    # When idle, ENTER is accepted and folded.
    assert scheduler.submit(enter_ev) is True
    p3_batches = await scheduler.flush(force=True)
    assert len(p3_batches) == 1
    assert p3_batches[0].priority == EventPriority.P3_IDLE

    # Test real background idle heartbeat emission and timer reset.
    rt_batches: list[AggregatedBatch] = []
    rt_scheduler = DanmakuScheduler(
        config=SchedulerConfig(
            danmaku_window_seconds=0.05,
            idle_heartbeat_seconds=0.08,
        ),
        on_batch=rt_batches.append,
    )
    await rt_scheduler.start()
    try:
        # Keep resetting timer with P2 before 0.08s elapses.
        await asyncio.sleep(0.04)
        rt_scheduler.submit(_make_danmaku(99, "还活着"))
        await asyncio.sleep(0.06)
        assert not any(b.merged_event.event_type == EventType.IDLE_TICK for b in rt_batches)

        # Wait quietly past idle_heartbeat_seconds.
        await asyncio.sleep(0.15)
        idle_batches = [b for b in rt_batches if b.merged_event.event_type == EventType.IDLE_TICK]
        assert idle_batches
        assert idle_batches[0].merged_event.platform == Platform.SYSTEM
        assert idle_batches[0].merged_event.priority == EventPriority.P3_IDLE
        assert rt_scheduler.get_stats()["idle_ticks"] >= 1
    finally:
        await rt_scheduler.stop()


async def test_preempt_error_isolation_and_clean_stop_no_dangling_tasks() -> None:
    baseline = set(asyncio.all_tasks())
    started_event = asyncio.Event()

    async def slow_preempt(_ev: StreamEvent) -> None:
        started_event.set()
        await asyncio.sleep(10.0)

    def failing_sync_preempt(_ev: StreamEvent) -> None:
        raise RuntimeError("boom")

    scheduler_sync_err = DanmakuScheduler(on_preempt=failing_sync_preempt)
    assert (
        scheduler_sync_err.submit(
            StreamEvent(
                platform=Platform.MICROPHONE,
                event_type=EventType.SPEECH,
                priority=EventPriority.P0_MIC,
                content="测试异常隔离",
            )
        )
        is True
    )

    scheduler = DanmakuScheduler(
        config=SchedulerConfig(idle_heartbeat_seconds=0.0),
        on_preempt=slow_preempt,
    )
    await scheduler.start()
    scheduler.submit(
        StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            content="慢回调",
        )
    )
    await asyncio.wait_for(started_event.wait(), timeout=1.0)
    await scheduler.stop()
    await scheduler.stop()  # idempotent

    remaining = set(asyncio.all_tasks()) - baseline
    assert remaining == set()
    assert scheduler.is_running is False


def test_async_preempt_outside_event_loop_closes_coroutine_safely(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def async_preempt(_ev: StreamEvent) -> None:
        await asyncio.sleep(0)

    scheduler = DanmakuScheduler(on_preempt=async_preempt)
    with caplog.at_level(logging.WARNING):
        accepted = scheduler.submit(
            StreamEvent(
                platform=Platform.MICROPHONE,
                event_type=EventType.SPEECH,
                priority=EventPriority.P0_MIC,
                content="无事件循环",
            )
        )
    assert accepted is True
    assert any("no running event loop" in rec.message.lower() for rec in caplog.records)
