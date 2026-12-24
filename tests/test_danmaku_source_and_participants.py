"""Tests for danmaku participant attribution and objective source labeling."""

from __future__ import annotations

from openvts_live.danmaku.base import AggregatedBatch, DanmakuFilterConfig, SchedulerConfig
from openvts_live.danmaku.scheduler import DanmakuScheduler
from openvts_live.llm.agent import _format_event_prompt
from openvts_live.models.assets import RolePersona
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import build_persona_system_prompt


class _FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _make_scheduler(
    batches: list[AggregatedBatch],
    *,
    max_prompt_chars: int = 600,
) -> DanmakuScheduler:
    return DanmakuScheduler(
        config=SchedulerConfig(
            max_prompt_chars=max_prompt_chars,
            idle_heartbeat_seconds=0.0,
            filter=DanmakuFilterConfig(
                per_user_cooldown_seconds=0.0,
                dedupe_window_seconds=10.0,
            ),
        ),
        on_batch=batches.append,
        clock=_FakeClock(),
    )


def _danmaku(
    content: str,
    *,
    user_id: str | None = "u1",
    user_name: str = "观众",
    platform: Platform = Platform.BILIBILI,
) -> StreamEvent:
    return StreamEvent(
        platform=platform,
        event_type=EventType.DANMAKU,
        priority=EventPriority.P2_DANMAKU,
        user_id=user_id,
        user_name=user_name,
        content=content,
    )


async def test_single_user_repeat_preserves_speaker_and_counts() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for _ in range(5):
        assert scheduler.submit(_danmaku("起哄内容", user_id="123", user_name="小明")) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert "小明(id:123) 连发×5：起哄内容" in merged.content
    assert merged.metadata["unique_users"] == 1
    assert merged.metadata["participants"] == [
        {"platform": "bilibili", "user_id": "123", "user_name": "小明", "count": 5}
    ]
    assert merged.metadata["batch_size"] == 5
    assert merged.metadata["collapsed_duplicates"] == 4
    assert merged.metadata["unique_count"] == 1


async def test_single_user_repeat_without_id_omits_id_suffix() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for _ in range(3):
        assert scheduler.submit(_danmaku("刷屏", user_id=None, user_name="小红")) is True

    await scheduler.flush(force=True)

    merged = batches[0].merged_event
    assert "小红 连发×3：刷屏" in merged.content
    assert "(id:" not in merged.content


async def test_multi_user_chant_reports_names_unique_users_and_total_count() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)
    names = ["小明", "小红", "阿强", "阿花", "阿草"]

    for round_idx in range(2):
        for idx, name in enumerate(names):
            if round_idx == 1 and idx >= 3:
                continue
            assert scheduler.submit(_danmaku("加油", user_id=f"u{idx}", user_name=name)) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert (
        "小明(id:u0)×2、小红(id:u1)×2、阿强(id:u2)×2 等5人（共×8，其余各×1）：加油"
        in merged.content
    )
    assert merged.metadata["unique_users"] == 5
    participants = merged.metadata["participants"]
    assert [entry["user_name"] for entry in participants] == names
    assert sum(entry["count"] for entry in participants) == 8
    assert merged.metadata["batch_size"] == 8
    assert batches[0].collapsed_duplicates == 7


async def test_participant_list_is_capped_while_unique_count_stays_accurate() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for idx in range(75):
        assert scheduler.submit(_danmaku("冲", user_id=f"u{idx}", user_name=f"观众{idx}")) is True

    await scheduler.flush(force=True)

    merged = batches[0].merged_event
    assert merged.metadata["unique_users"] == 75
    participants = merged.metadata["participants"]
    assert len(participants) == 50
    assert sum(entry["count"] for entry in participants) == 50
    assert (
        "观众0(id:u0)×1、观众1(id:u1)×1、观众2(id:u2)×1 等75人（共×75）：冲"
        in merged.content
    )


async def test_multi_user_orders_by_individual_count_descending() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    assert scheduler.submit(_danmaku("刷屏", user_id="m1", user_name="小明")) is True
    for _ in range(10):
        assert scheduler.submit(_danmaku("刷屏", user_id="r1", user_name="小红")) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert merged.content.splitlines()[1] == "小红(id:r1)×10、小明(id:m1)×1（2人，共×11）：刷屏"
    assert merged.metadata["unique_users"] == 2
    assert [entry["user_name"] for entry in merged.metadata["participants"]] == ["小明", "小红"]
    assert merged.metadata["batch_size"] == 11


async def test_multi_user_same_nickname_distinct_ids_both_displayed() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for _ in range(5):
        assert scheduler.submit(_danmaku("加油", user_id="1", user_name="小明")) is True
    assert scheduler.submit(_danmaku("加油", user_id="2", user_name="小明")) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert merged.metadata["unique_users"] == 2
    assert merged.content.splitlines()[1] == "小明(id:1)×5、小明(id:2)×1（2人，共×6）：加油"


async def test_multi_user_late_joining_spammer_and_mixed_tail_counts() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    plan = [
        ("u3", "阿花", 1),
        ("u2", "阿强", 4),
        ("u4", "阿草", 6),
        ("u0", "小明", 8),
        ("u1", "小红", 10),
    ]
    for user_id, user_name, count in plan:
        for _ in range(count):
            assert scheduler.submit(_danmaku("加油", user_id=user_id, user_name=user_name)) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert merged.content.splitlines()[1] == (
        "小红(id:u1)×10、小明(id:u0)×8、阿草(id:u4)×6 等5人（共×29，其余最多×4）：加油"
    )
    assert merged.metadata["unique_users"] == 5
    assert merged.metadata["batch_size"] == 29


async def test_multi_user_without_user_id_keeps_per_user_counts_and_omits_ids() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for _ in range(3):
        assert scheduler.submit(_danmaku("加油", user_id=None, user_name="小红")) is True
    assert scheduler.submit(_danmaku("加油", user_id=None, user_name="小明")) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert merged.content.splitlines()[1] == "小红×3、小明×1（2人，共×4）：加油"
    assert "(id:" not in merged.content


async def test_multi_user_tight_budget_drops_ids_and_respects_budget() -> None:
    batches: list[AggregatedBatch] = []
    budget = 100
    scheduler = _make_scheduler(batches, max_prompt_chars=budget)

    for _ in range(8):
        assert (
            scheduler.submit(
                _danmaku("刷屏", user_id="spammer-00000008", user_name="观众小红")
            )
            is True
        )
    assert (
        scheduler.submit(
            _danmaku("刷屏", user_id="viewer-00000001", user_name="观众小明")
        )
        is True
    )
    assert (
        scheduler.submit(
            _danmaku("刷屏", user_id="viewer-00000002", user_name="观众阿强")
        )
        is True
    )

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert len(merged.content) <= budget
    assert merged.content.splitlines()[1] == (
        "观众小红×8、观众小明×1、观众阿强×1（3人，共×10）：刷屏"
    )
    assert "(id:" not in merged.content
    assert "×8" in merged.content

    tight_batches: list[AggregatedBatch] = []
    tight_budget = 100
    tight_scheduler = _make_scheduler(tight_batches, max_prompt_chars=tight_budget)
    long_body = "这条弹幕内容非常长需要被安全截断" * 4
    long_name = "名字特别特别特别长的观众"
    heavy_id = "spammer-00000008"
    for _ in range(8):
        assert (
            tight_scheduler.submit(
                _danmaku(long_body, user_id=heavy_id, user_name=long_name)
            )
            is True
        )
    for user_id in ("viewer-00000001", "viewer-00000002", "viewer-00000003"):
        assert (
            tight_scheduler.submit(_danmaku(long_body, user_id=user_id, user_name=long_name))
            is True
        )

    await tight_scheduler.flush(force=True)

    tight_content = tight_batches[0].merged_event.content
    assert len(tight_content) <= tight_budget
    assert "×8" in tight_content
    assert "共×11" in tight_content


async def test_overflow_repeats_past_participant_cap_do_not_inflate_unique_users() -> None:
    batches: list[AggregatedBatch] = []
    scheduler = _make_scheduler(batches)

    for idx in range(50):
        assert (
            scheduler.submit(_danmaku("冲", user_id=f"u{idx}", user_name=f"观众{idx}"))
            is True
        )
    for _ in range(10):
        assert scheduler.submit(_danmaku("冲", user_id="u50", user_name="观众50")) is True

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    assert merged.metadata["unique_users"] == 51
    assert len(merged.metadata["participants"]) == 50
    assert merged.metadata["batch_size"] == 60
    assert "等51人（共×60）" in merged.content
    assert "其余各" not in merged.content
    assert "其余最多" not in merged.content


async def test_same_nickname_collision_keeps_ids_by_trimming_body() -> None:
    batches: list[AggregatedBatch] = []
    budget = 100
    scheduler = _make_scheduler(batches, max_prompt_chars=budget)
    body = "刷屏内容" * 8

    for _ in range(5):
        assert (
            scheduler.submit(
                _danmaku(body, user_id="spammer-00000001", user_name="小明")
            )
            is True
        )
    assert (
        scheduler.submit(
            _danmaku(body, user_id="viewer-000000002", user_name="小明")
        )
        is True
    )

    await scheduler.flush(force=True)

    assert len(batches) == 1
    merged = batches[0].merged_event
    expected_line = (
        "小明(id:spammer-00000001)×5、小明(id:viewer-000000002)×1（2人，共×6）："
        + "刷屏内容" * 7
        + "刷…"
    )
    assert len(merged.content) <= budget
    assert merged.content == f"收到 6 条弹幕：\n{expected_line}"


async def test_prompt_budget_respected_with_long_participant_names() -> None:
    batches: list[AggregatedBatch] = []
    budget = 100
    scheduler = _make_scheduler(batches, max_prompt_chars=budget)

    for idx in range(8):
        assert (
            scheduler.submit(
                _danmaku(
                    "这同样是一条非常非常长的高频重复弹幕内容需要被安全截断",
                    user_id=f"very-long-user-id-{idx:02d}",
                    user_name=f"名字特别特别特别长的观众{idx}",
                )
            )
            is True
        )

    await scheduler.flush(force=True)

    merged = batches[0].merged_event
    assert len(merged.content) <= budget
    assert "×8" in merged.content
    assert merged.metadata["unique_users"] == 8


def test_event_prompt_uses_objective_chinese_source_labels() -> None:
    mic = _format_event_prompt(
        StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            content="大家晚上好",
        )
    )
    assert mic.splitlines()[0] == "【来源：电脑前的真人 · 麦克风】"
    assert "content: 大家晚上好" in mic

    bili_danmaku = _format_event_prompt(_danmaku("你好", user_name="小明"))
    assert bili_danmaku.splitlines()[0] == "【来源：B站弹幕 · 观众】"
    assert "user: 小明" in bili_danmaku
    assert "content: 你好" in bili_danmaku

    bili_gift = _format_event_prompt(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.GIFT,
            priority=EventPriority.P1_PAID,
            user_name="老板",
            gift_name="火箭",
            gift_count=2,
            amount_cny=100.0,
            content="加油",
        )
    )
    assert bili_gift.splitlines()[0] == "【来源：B站付费互动 · 观众】"
    assert "gift: 火箭 x2 (100.00 CNY)" in bili_gift
    assert "content: 加油" in bili_gift

    bili_superchat = _format_event_prompt(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.SUPERCHAT,
            priority=EventPriority.P1_PAID,
            user_name="老板",
            amount_cny=30.0,
            content="点歌",
        )
    )
    assert bili_superchat.splitlines()[0] == "【来源：B站付费互动 · 观众】"

    bili_guard = _format_event_prompt(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.MEMBERSHIP,
            priority=EventPriority.P1_PAID,
            user_name="舰长",
        )
    )
    assert bili_guard.splitlines()[0] == "【来源：B站付费互动 · 观众】"

    douyin_danmaku = _format_event_prompt(
        _danmaku("来了", user_name="抖友", platform=Platform.DOUYIN)
    )
    assert douyin_danmaku.splitlines()[0] == "【来源：抖音弹幕 · 观众】"

    douyin_gift = _format_event_prompt(
        StreamEvent(
            platform=Platform.DOUYIN,
            event_type=EventType.GIFT,
            priority=EventPriority.P1_PAID,
            user_name="抖友",
            gift_name="小心心",
        )
    )
    assert douyin_gift.splitlines()[0] == "【来源：抖音付费互动 · 观众】"

    system_danmaku = _format_event_prompt(
        StreamEvent(
            platform=Platform.SYSTEM,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            content="收到 3 条弹幕：...",
        )
    )
    assert system_danmaku.splitlines()[0] == "【来源：直播间弹幕 · 观众】"

    idle_tick = _format_event_prompt(
        StreamEvent(
            platform=Platform.SYSTEM,
            event_type=EventType.IDLE_TICK,
            priority=EventPriority.P3_IDLE,
            content="直播间暂时比较安静",
        )
    )
    assert idle_tick.splitlines()[0] == "【来源：系统待机提示】"


def test_persona_prompt_adds_neutral_human_mic_source_note() -> None:
    persona = RolePersona(id="p1", name="小璃", system_prompt="元气少女主播")
    prompt = build_persona_system_prompt(persona)

    assert "电脑前的真人 · 麦克风" in prompt
    assert "自行决定" in prompt
    assert "无条件服从" not in prompt
    assert "必须听从" not in prompt
