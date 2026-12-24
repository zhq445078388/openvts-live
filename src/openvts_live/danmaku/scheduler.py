"""High-throughput anti-spam priority aggregation scheduler for live stream events."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import random
import re
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from openvts_live.danmaku.base import AggregatedBatch, SchedulerConfig
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_PAID_EVENTS_PER_COMBO = 50
_MAX_P3_QUEUE_CAP = 64
_MAX_TRACKED_PARTICIPANTS = 50
_MAX_OVERFLOW_KEYS = 2000
_MAX_REPRESENTATIVE_NAMES = 3
_MIN_TRIMMED_BODY_ROOM = 2

BatchCallback = Callable[[AggregatedBatch], Awaitable[Any] | Any]
PreemptCallback = Callable[[StreamEvent], Awaitable[Any] | Any]

IDLE_HEARTBEAT_JITTER_RATIO = 0.25
_IDLE_PREFIX = "直播间暂时比较安静。"
# Varied idle-talk intents so the quiet-room nudge is not the same sentence every time.
IDLE_INTENT_TEMPLATES: dict[str, str] = {
    "topic": "可以主动开一个新话题：「{topic}」，用自己的口吻自然地聊开。",
    "callback": "可以回想一下刚才聊过的内容或观众说过的话，接着往下聊或补充一句感想。",
    "muse": "可以像自言自语那样分享一点此刻的小感受或碎碎念，不用刻意招呼大家。",
    "ask": "可以向观众抛一个轻松、好回答的小问题，邀请大家发弹幕聊聊。",
    "status": "可以聊聊这场直播到现在的感觉，比如气氛、刚才发生的趣事或接下来想做什么。",
}
_RECENT_INTENT_MEMORY = 2
_RECENT_TOPIC_MEMORY = 3


def _sanitize_text(raw: str, *, max_len: int | None = None) -> str:
    """Strip control characters and collapse excessive whitespace."""
    cleaned = _CONTROL_CHARS_RE.sub("", raw or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_len is not None and len(cleaned) > max_len:
        return _clamp_text(cleaned, max_len)
    return cleaned


def _clamp_text(text: str, limit: int) -> str:
    """Strictly bound text length to ``limit`` characters."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1].rstrip() + "…"


def _user_identity_key(event: StreamEvent) -> str | None:
    """Build a platform-scoped identity key for per-user rate limiting and combos."""
    platform_val = event.platform.value
    user_id = (event.user_id or "").strip()
    if user_id:
        return f"{platform_val}:id:{user_id}"
    user_name = (event.user_name or "").strip()
    if user_name:
        return f"{platform_val}:name:{user_name}"
    return None


@dataclass(slots=True)
class _DanmakuItem:
    event: StreamEvent
    content: str
    first_ts: float
    last_ts: float
    count: int = 1
    dedupe_key: str | None = None
    participants: OrderedDict[str, dict[str, Any]] = field(default_factory=OrderedDict)
    unique_users_count: int = 0
    seen_overflow_keys: set[str] = field(default_factory=set)


def _participant_identity_key(event: StreamEvent) -> str:
    return _user_identity_key(event) or f"{event.platform.value}:anon"


def _participant_entry(event: StreamEvent) -> dict[str, Any]:
    return {
        "platform": event.platform.value,
        "user_id": (event.user_id or "").strip() or None,
        "user_name": _sanitize_text(event.user_name, max_len=24),
        "count": 1,
    }


def _track_participant(item: _DanmakuItem, event: StreamEvent) -> None:
    key = _participant_identity_key(event)
    existing = item.participants.get(key)
    if existing is not None:
        existing["count"] = int(existing["count"]) + 1
        return
    if key in item.seen_overflow_keys:
        return
    item.unique_users_count += 1
    if len(item.participants) < _MAX_TRACKED_PARTICIPANTS:
        item.participants[key] = _participant_entry(event)
    elif len(item.seen_overflow_keys) < _MAX_OVERFLOW_KEYS:
        item.seen_overflow_keys.add(key)


def _participant_label(entry: dict[str, Any], *, include_ids: bool) -> str:
    user_name = _sanitize_text(str(entry.get("user_name") or ""), max_len=12)
    user_id = _sanitize_text(str(entry.get("user_id") or ""), max_len=16)
    count = int(entry.get("count") or 0)
    if user_name:
        label = f"{user_name}(id:{user_id})" if (include_ids and user_id) else user_name
    elif user_id:
        label = f"id:{user_id}"
    else:
        label = "匿名观众"
    return f"{label}×{count}"


def _single_speaker_label(item: _DanmakuItem, *, include_ids: bool = True) -> str:
    entry = next(iter(item.participants.values()), None)
    if entry is None:
        entry = _participant_entry(item.event)
    user_name = _sanitize_text(str(entry.get("user_name") or ""), max_len=20)
    user_id = _sanitize_text(str(entry.get("user_id") or ""), max_len=16)
    if user_name and user_id and include_ids:
        return f"{user_name}(id:{user_id})"
    if user_name:
        return user_name
    if user_id:
        return f"id:{user_id}"
    return ""


def _summarize_participants(items: list[_DanmakuItem]) -> tuple[int, list[dict[str, Any]]]:
    merged: OrderedDict[str, dict[str, Any]] = OrderedDict()
    unique_users = 0
    for item in items:
        overlap = 0
        for key, entry in item.participants.items():
            existing = merged.get(key)
            if existing is not None:
                overlap += 1
                existing["count"] = int(existing["count"]) + int(entry["count"])
            elif len(merged) < _MAX_TRACKED_PARTICIPANTS:
                merged[key] = dict(entry)
        unique_users += max(0, item.unique_users_count - overlap)
    return unique_users, [dict(entry) for entry in merged.values()]


def _format_multi_user_head(
    item: _DanmakuItem,
    unique_users: int,
    ranked: list[tuple[int, dict[str, Any]]],
    *,
    include_ids: bool,
) -> str:
    if not ranked:
        return f"{unique_users}人（共×{item.count}）"
    shown = ranked[:_MAX_REPRESENTATIVE_NAMES]
    entries_text = "、".join(
        _participant_label(entry, include_ids=include_ids) for _, entry in shown
    )
    if unique_users <= _MAX_REPRESENTATIVE_NAMES:
        return f"{entries_text}（{unique_users}人，共×{item.count}）"
    if len(item.participants) == item.unique_users_count:
        omitted_counts = [
            int(entry.get("count") or 0)
            for _, entry in ranked[_MAX_REPRESENTATIVE_NAMES:]
        ]
        if omitted_counts and len(set(omitted_counts)) == 1:
            tail = f"，其余各×{omitted_counts[0]}"
        elif omitted_counts:
            tail = f"，其余最多×{max(omitted_counts)}"
        else:
            tail = ""
        return f"{entries_text} 等{unique_users}人（共×{item.count}{tail}）"
    return f"{entries_text} 等{unique_users}人（共×{item.count}）"


def _multi_user_ranking(item: _DanmakuItem) -> list[tuple[int, dict[str, Any]]]:
    return sorted(
        enumerate(item.participants.values()),
        key=lambda pair: (-int(pair[1].get("count") or 0), pair[0]),
    )


def _shown_names_collide(ranked: list[tuple[int, dict[str, Any]]]) -> bool:
    names = [
        _sanitize_text(str(entry.get("user_name") or ""), max_len=12)
        for _, entry in ranked[:_MAX_REPRESENTATIVE_NAMES]
    ]
    non_empty = [name for name in names if name]
    return len(non_empty) > len(set(non_empty))


def _format_p2_item_line_impl(
    item: _DanmakuItem, body_limit: int, *, include_ids: bool
) -> str:
    body = _clamp_text(item.content, body_limit)
    if item.count <= 1:
        user_name = _sanitize_text(item.event.user_name, max_len=20)
        return f"{user_name}: {body}" if user_name else body

    unique_users = max(item.unique_users_count, 1)
    if unique_users <= 1:
        speaker = _single_speaker_label(item, include_ids=include_ids)
        prefix = f"{speaker} 连发×{item.count}" if speaker else f"连发×{item.count}"
        return f"{prefix}：{body}" if body else prefix

    ranked = _multi_user_ranking(item)
    head = _format_multi_user_head(item, unique_users, ranked, include_ids=include_ids)
    return f"{head}：{body}" if body else head


def _format_p2_item_line(
    item: _DanmakuItem,
    body_limit: int,
    *,
    available: int | None = None,
) -> str:
    line = _format_p2_item_line_impl(item, body_limit, include_ids=True)
    if available is None or len(line) <= available:
        return line
    ranked = _multi_user_ranking(item)
    if _shown_names_collide(ranked):
        unique_users = max(item.unique_users_count, 1)
        head = _format_multi_user_head(item, unique_users, ranked, include_ids=True)
        body_available = available - len(head) - 1
        if body_available >= _MIN_TRIMMED_BODY_ROOM:
            body = _clamp_text(item.content, min(body_limit, body_available))
            return f"{head}：{body}"
        if not item.content and len(head) <= available:
            return head
    if "(id:" in line:
        compact = _format_p2_item_line_impl(item, body_limit, include_ids=False)
        if len(compact) < len(line):
            line = compact
    return line


@dataclass(slots=True)
class _DedupeRecord:
    last_ts: float
    count: int = 1
    item_ref: _DanmakuItem | None = None


@dataclass(slots=True)
class _PaidComboEntry:
    combo_key: str | None
    representative: StreamEvent
    first_ts: float
    last_ts: float
    ready_at: float
    gift_count: int
    amount_cny: float | None
    sanitized_content: str
    merged_count: int = 1
    events: list[StreamEvent] = field(default_factory=list)


class DanmakuScheduler:
    """Priority scheduler with spam filtering, deduplication, combo merging, and idle ticks."""

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        on_batch: BatchCallback | None = None,
        on_preempt: PreemptCallback | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        idle_jitter_ratio: float = IDLE_HEARTBEAT_JITTER_RATIO,
    ) -> None:
        self.config = config or SchedulerConfig()
        self._on_batch = on_batch
        self._on_preempt = on_preempt
        self._clock = clock
        self._rng = rng if rng is not None else random.Random()
        self._idle_jitter_ratio = max(0.0, min(0.9, float(idle_jitter_ratio)))
        self._idle_topics: list[str] = []
        self._idle_streak: int = 0
        self._recent_idle_intents: deque[str] = deque(maxlen=_RECENT_INTENT_MEMORY)
        self._recent_idle_topics: deque[str] = deque(maxlen=_RECENT_TOPIC_MEMORY)
        self._idle_interval_anchor: float | None = None
        self._idle_interval_base: float | None = None
        self._idle_interval: float = 0.0

        self._blocked_words = tuple(
            w.strip().lower() for w in self.config.filter.blocked_words if w and w.strip()
        )
        self._blocked_regexes = tuple(self.config.filter.compile_blocked_regexes())

        self._p0_queue: deque[StreamEvent] = deque()
        self._p1_queue: deque[_PaidComboEntry] = deque()
        self._p1_combos: dict[str, _PaidComboEntry] = {}
        self._p2_queue: deque[_DanmakuItem] = deque()
        self._p3_queue: deque[StreamEvent] = deque()

        self._p2_window_deadline: float | None = None
        self._user_last_ts: OrderedDict[str, float] = OrderedDict()
        self._dedupe_map: OrderedDict[str, _DedupeRecord] = OrderedDict()

        self._last_activity_ts: float = self._clock()
        self._pending_dropped_p2: int = 0

        self._received: int = 0
        self._filtered: int = 0
        self._deduped: int = 0
        self._dropped: int = 0
        self._dispatched_batches: int = 0
        self._preemptions: int = 0
        self._idle_ticks: int = 0

        self._running: bool = False
        self._dispatching: bool = False
        self._wakeup: asyncio.Event | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def set_idle_topics(self, topics: Sequence[str] | None) -> None:
        """Provide persona small-talk topics (``topic_pool``) for idle-tick prompts."""
        cleaned: list[str] = []
        for topic in topics or ():
            text = _sanitize_text(str(topic), max_len=80) if topic is not None else ""
            if text and text not in cleaned:
                cleaned.append(text)
        self._idle_topics = cleaned

    @property
    def idle_streak(self) -> int:
        """Consecutive idle ticks since the last real (non-idle) batch."""
        return self._idle_streak

    def _effective_idle_interval(self) -> float:
        """Heartbeat interval for the current quiet period, jittered by ±``idle_jitter_ratio``.

        A new random interval is drawn whenever the activity anchor moves (activity or an
        idle tick), so the value is stable while waiting and deterministic under a seeded RNG.
        """
        base = float(self.config.idle_heartbeat_seconds)
        if base <= 0:
            return base
        if (
            self._idle_interval_anchor != self._last_activity_ts
            or self._idle_interval_base != base
        ):
            self._idle_interval_anchor = self._last_activity_ts
            self._idle_interval_base = base
            ratio = self._idle_jitter_ratio
            factor = 1.0 + self._rng.uniform(-ratio, ratio) if ratio > 0 else 1.0
            self._idle_interval = max(0.01, base * factor)
        return self._idle_interval

    def _pick_idle_intent(self) -> tuple[str, str | None]:
        intents = [key for key in IDLE_INTENT_TEMPLATES if key != "topic" or self._idle_topics]
        fresh = [key for key in intents if key not in self._recent_idle_intents] or intents
        intent = self._rng.choice(fresh)
        topic: str | None = None
        if intent == "topic":
            topics = [t for t in self._idle_topics if t not in self._recent_idle_topics]
            topic = self._rng.choice(topics or self._idle_topics)
            self._recent_idle_topics.append(topic)
        self._recent_idle_intents.append(intent)
        return intent, topic

    def _build_idle_prompt(self) -> tuple[str, dict[str, Any]]:
        intent, topic = self._pick_idle_intent()
        guidance = IDLE_INTENT_TEMPLATES[intent].format(topic=topic or "")
        streak = self._idle_streak
        lines = [f"{_IDLE_PREFIX}{guidance}"]
        if streak >= 2:
            lines.append(
                f"（已经连续安静了 {streak} 轮，换个新鲜的说法，别重复之前的开场白和句式。）"
            )
        content = _clamp_text("\n".join(lines), self.config.max_prompt_chars)
        extras: dict[str, Any] = {"idle_intent": intent, "idle_streak": streak}
        if topic:
            extras["idle_topic"] = topic
        return content, extras

    @property
    def is_running(self) -> bool:
        """Return whether the background dispatch loop is active."""
        return self._running

    def _signal_wakeup(self) -> None:
        if self._wakeup is not None:
            self._wakeup.set()

    def submit(self, event: StreamEvent) -> bool:
        """Ingest one event without blocking. Returns ``False`` if filtered or dropped."""
        now = self._clock()
        self._received += 1

        if event.priority == EventPriority.P0_MIC:
            return self._submit_p0(event, now)
        if event.priority == EventPriority.P1_PAID:
            return self._submit_p1(event, now)
        if event.priority == EventPriority.P2_DANMAKU:
            return self._submit_p2(event, now)
        return self._submit_p3(event, now)

    def _submit_p0(self, event: StreamEvent, now: float) -> bool:
        if len(self._p0_queue) >= self.config.max_queue_size:
            self._p0_queue.popleft()
            self._dropped += 1
            logger.warning("P0 mic queue saturated; dropped oldest event")
        self._p0_queue.append(event)
        self._last_activity_ts = now
        self._preemptions += 1
        self._fire_preempt(event)
        self._signal_wakeup()
        return True

    def _fire_preempt(self, event: StreamEvent) -> None:
        if self._on_preempt is None:
            return
        try:
            result = self._on_preempt(event)
        except Exception:
            logger.exception("on_preempt callback raised synchronously")
            return
        if not inspect.isawaitable(result):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if inspect.iscoroutine(result):
                result.close()
            logger.warning("No running event loop to schedule async on_preempt callback")
            return
        task = loop.create_task(self._await_safely(result, "on_preempt"))
        self._track_background_task(task)

    async def _await_safely(self, awaitable: Awaitable[Any], label: str) -> None:
        try:
            await awaitable
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Async %s callback failed", label)

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)

        def _cleanup(done: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done)

        task.add_done_callback(_cleanup)

    def _submit_p1(self, event: StreamEvent, now: float) -> bool:
        self._last_activity_ts = now
        max_text = max(40, self.config.max_prompt_chars - 80)
        sanitized_content = _sanitize_text(event.content, max_len=max_text)
        window = self.config.paid_combo_window_seconds

        combo_key = self._paid_combo_key(event)
        if combo_key is not None and window > 0:
            existing = self._p1_combos.get(combo_key)
            if existing is not None and (now - existing.first_ts) <= window:
                existing.gift_count += event.gift_count
                if event.amount_cny is not None:
                    existing.amount_cny = round(
                        (existing.amount_cny or 0.0) + event.amount_cny, 4
                    )
                existing.last_ts = now
                existing.merged_count += 1
                if not existing.sanitized_content and sanitized_content:
                    existing.sanitized_content = sanitized_content
                if len(existing.events) < _MAX_PAID_EVENTS_PER_COMBO:
                    existing.events.append(event)
                self._signal_wakeup()
                return True

        while len(self._p1_queue) >= self.config.max_queue_size:
            dropped = self._p1_queue.popleft()
            if dropped.combo_key and self._p1_combos.get(dropped.combo_key) is dropped:
                del self._p1_combos[dropped.combo_key]
            self._dropped += 1
            logger.warning("P1 paid queue saturated; dropped oldest event")

        ready_at = (
            now + window
            if combo_key is not None and window > 0
            else now
        )
        entry = _PaidComboEntry(
            combo_key=combo_key,
            representative=event,
            first_ts=now,
            last_ts=now,
            ready_at=ready_at,
            gift_count=event.gift_count,
            amount_cny=round(event.amount_cny, 4) if event.amount_cny is not None else None,
            sanitized_content=sanitized_content,
            merged_count=1,
            events=[event],
        )
        self._p1_queue.append(entry)
        if combo_key is not None and window > 0:
            self._p1_combos[combo_key] = entry
        self._signal_wakeup()
        return True

    def _paid_combo_key(self, event: StreamEvent) -> str | None:
        if event.event_type == EventType.GIFT:
            raw_combo = (
                event.metadata.get("batch_combo_id") or event.metadata.get("combo_id")
            )
            if raw_combo is not None and str(raw_combo).strip():
                return f"combo:{event.platform.value}:{str(raw_combo).strip()}"
            user_key = _user_identity_key(event) or "anon"
            gift_norm = (event.gift_name or "").strip().lower()
            return f"gift:{user_key}:{gift_norm}"
        if event.dedupe_key and event.dedupe_key.strip():
            return f"k:{event.platform.value}:{event.dedupe_key.strip()}"
        return None

    def _is_blocked(self, content: str) -> bool:
        lowered = content.lower()
        if any(word in lowered for word in self._blocked_words):
            return True
        return any(regex.search(content) for regex in self._blocked_regexes)

    def _check_and_update_user_cooldown(self, user_key: str | None, now: float) -> bool:
        """Return ``True`` if allowed, ``False`` if rate-limited."""
        cooldown = self.config.filter.per_user_cooldown_seconds
        if cooldown <= 0 or user_key is None:
            return True
        last_ts = self._user_last_ts.get(user_key)
        if last_ts is not None and (now - last_ts) < cooldown:
            return False
        self._user_last_ts[user_key] = now
        self._user_last_ts.move_to_end(user_key)
        self._prune_user_map(now, cooldown)
        return True

    def _prune_user_map(self, now: float, cooldown: float) -> None:
        limit = self.config.max_tracked_users
        while self._user_last_ts and len(self._user_last_ts) > limit:
            self._user_last_ts.popitem(last=False)
        # Lazily drop obviously expired entries from the oldest end when near capacity.
        while self._user_last_ts and len(self._user_last_ts) > max(limit // 2, 16):
            oldest_key, oldest_ts = next(iter(self._user_last_ts.items()))
            if (now - oldest_ts) >= cooldown * 2:
                self._user_last_ts.pop(oldest_key, None)
            else:
                break

    def _prune_dedupe_map(self, now: float, window: float) -> None:
        limit = self.config.max_dedupe_entries
        while self._dedupe_map and len(self._dedupe_map) > limit:
            self._dedupe_map.popitem(last=False)
        while self._dedupe_map and len(self._dedupe_map) > max(limit // 2, 16):
            oldest_key, oldest_rec = next(iter(self._dedupe_map.items()))
            if (now - oldest_rec.last_ts) >= window:
                self._dedupe_map.pop(oldest_key, None)
            else:
                break

    def _danmaku_dedupe_key(self, event: StreamEvent, content: str) -> str:
        if event.dedupe_key and event.dedupe_key.strip():
            return f"k:{event.dedupe_key.strip()}"
        return f"c:{content.lower()}"

    def _submit_p2(self, event: StreamEvent, now: float) -> bool:
        max_len = max(120, self.config.max_prompt_chars)
        content = _sanitize_text(event.content, max_len=max_len)
        if not content or self._is_blocked(content):
            self._filtered += 1
            return False

        user_key = _user_identity_key(event)
        if not self._check_and_update_user_cooldown(user_key, now):
            self._filtered += 1
            return False

        self._last_activity_ts = now
        dedupe_window = self.config.filter.dedupe_window_seconds
        dedupe_key = self._danmaku_dedupe_key(event, content)

        if dedupe_window > 0:
            existing = self._dedupe_map.get(dedupe_key)
            if existing is not None and (now - existing.last_ts) <= dedupe_window:
                existing.last_ts = now
                existing.count += 1
                self._dedupe_map.move_to_end(dedupe_key)
                self._deduped += 1
                if existing.item_ref is not None:
                    existing.item_ref.count += 1
                    existing.item_ref.last_ts = now
                    _track_participant(existing.item_ref, event)
                self._signal_wakeup()
                return True

        while len(self._p2_queue) >= self.config.max_queue_size:
            dropped_item = self._p2_queue.popleft()
            self._dropped += 1
            self._pending_dropped_p2 += 1
            if dropped_item.dedupe_key is not None:
                rec = self._dedupe_map.get(dropped_item.dedupe_key)
                if rec is not None and rec.item_ref is dropped_item:
                    rec.item_ref = None

        item = _DanmakuItem(
            event=event,
            content=content,
            first_ts=now,
            last_ts=now,
            count=1,
            dedupe_key=dedupe_key if dedupe_window > 0 else None,
        )
        _track_participant(item, event)
        was_empty = not self._p2_queue
        self._p2_queue.append(item)
        if was_empty:
            self._p2_window_deadline = now + self.config.danmaku_window_seconds

        if dedupe_window > 0:
            self._dedupe_map[dedupe_key] = _DedupeRecord(last_ts=now, count=1, item_ref=item)
            self._dedupe_map.move_to_end(dedupe_key)
            self._prune_dedupe_map(now, dedupe_window)

        self._signal_wakeup()
        return True

    def _submit_p3(self, event: StreamEvent, now: float) -> bool:
        if event.event_type in (EventType.ENTER, EventType.LIKE):
            is_busy = bool(
                self._p0_queue or self._p1_queue or self._p2_queue or self._dispatching
            )
            if self.config.filter.ignore_enter_and_like_when_busy and is_busy:
                self._filtered += 1
                return False
            self._last_activity_ts = now
        elif event.event_type == EventType.IDLE_TICK and any(
            ev.event_type == EventType.IDLE_TICK for ev in self._p3_queue
        ):
            self._deduped += 1
            return True

        p3_cap = min(_MAX_P3_QUEUE_CAP, self.config.max_queue_size)
        if len(self._p3_queue) >= p3_cap:
            self._p3_queue.popleft()
            self._dropped += 1
        self._p3_queue.append(event)
        self._signal_wakeup()
        return True

    async def start(self) -> None:
        """Start the background priority dispatch loop."""
        if self._running:
            return
        self._running = True
        self._wakeup = asyncio.Event()
        self._last_activity_ts = self._clock()
        self._loop_task = asyncio.create_task(self._run_loop(), name="danmaku-scheduler")

    async def stop(self) -> None:
        """Stop the scheduler loop and cancel any tracked background callback tasks."""
        self._running = False
        self._signal_wakeup()

        loop_task = self._loop_task
        self._loop_task = None
        if loop_task is not None:
            loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loop_task

        pending_tasks = list(self._background_tasks)
        self._background_tasks.clear()
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

        self._wakeup = None

    async def flush(self, *, force: bool = True) -> list[AggregatedBatch]:
        """Drain and dispatch ready (or all, when ``force=True``) queued batches."""
        dispatched: list[AggregatedBatch] = []
        while True:
            batch = self._pop_next_batch(self._clock(), force=force)
            if batch is None:
                break
            await self._dispatch_batch(batch)
            dispatched.append(batch)
        return dispatched

    async def _run_loop(self) -> None:
        try:
            while self._running:
                now = self._clock()
                batch = self._pop_next_batch(now, force=False)
                if batch is not None:
                    await self._dispatch_batch(batch)
                    continue

                wait_seconds = self._next_wait_seconds(now)
                if self._wakeup is None:
                    break
                self._wakeup.clear()
                if self._has_immediate_work(self._clock()):
                    continue
                if wait_seconds is None:
                    await self._wakeup.wait()
                else:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._wakeup.wait(), timeout=wait_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("DanmakuScheduler loop crashed unexpectedly")
            self._running = False

    def _has_immediate_work(self, now: float) -> bool:
        if self._p0_queue:
            return True
        if self._p1_queue:
            return now >= self._p1_queue[0].ready_at
        if self._p2_queue:
            return (
                len(self._p2_queue) >= self.config.max_danmaku_batch_size
                or (
                    self._p2_window_deadline is not None
                    and now >= self._p2_window_deadline
                )
            )
        return bool(self._p3_queue)

    def _next_wait_seconds(self, now: float) -> float | None:
        if self._p0_queue:
            return 0.0
        if self._p1_queue:
            remaining = self._p1_queue[0].ready_at - now
            return max(0.0, min(remaining, 0.5))
        if self._p2_queue:
            if len(self._p2_queue) >= self.config.max_danmaku_batch_size:
                return 0.0
            if self._p2_window_deadline is None:
                return 0.0
            remaining = self._p2_window_deadline - now
            return max(0.0, min(remaining, 0.5))
        if self._p3_queue:
            return 0.0
        if self.config.idle_heartbeat_seconds > 0:
            remaining = self._effective_idle_interval() - (now - self._last_activity_ts)
            return max(0.0, min(remaining, 0.5))
        return None

    def _pop_next_batch(self, now: float, *, force: bool) -> AggregatedBatch | None:
        # Strict priority: P0 > P1 > P2 > P3 > synthetic IDLE_TICK.
        if self._p0_queue:
            return self._build_p0_batch()

        if self._p1_queue:
            head = self._p1_queue[0]
            if force or now >= head.ready_at or len(self._p1_queue) >= self.config.max_queue_size:
                return self._build_p1_batch()
            # Hold P2/P3 behind pending P1 combo so paid events always dispatch first.
            return None

        if self._p2_queue:
            due = (
                force
                or len(self._p2_queue) >= self.config.max_danmaku_batch_size
                or (
                    self._p2_window_deadline is not None
                    and now >= self._p2_window_deadline
                )
            )
            if due:
                return self._build_p2_batch(now)
            return None

        if self._p3_queue:
            return self._build_p3_batch()

        if (
            not force
            and self.config.idle_heartbeat_seconds > 0
            and (now - self._last_activity_ts) >= self._effective_idle_interval()
        ):
            elapsed = now - self._last_activity_ts
            self._last_activity_ts = now
            self._idle_ticks += 1
            self._idle_streak += 1
            return self._build_idle_tick_batch(elapsed)

        return None

    def _build_p0_batch(self) -> AggregatedBatch:
        events: list[StreamEvent] = []
        while self._p0_queue:
            events.append(self._p0_queue.popleft())
        primary = events[-1]
        texts = [_sanitize_text(ev.content) for ev in events if ev.content and ev.content.strip()]
        raw_content = "；".join(texts) if texts else "主播语音输入"
        content = _clamp_text(raw_content, self.config.max_prompt_chars)
        merged = StreamEvent(
            platform=primary.platform,
            event_type=primary.event_type,
            priority=EventPriority.P0_MIC,
            timestamp=primary.timestamp,
            user_id=primary.user_id,
            user_name=primary.user_name,
            content=content,
            metadata={
                "batch_size": len(events),
                "collapsed_duplicates": 0,
                "dropped_count": 0,
                "is_preempt": True,
            },
        )
        return AggregatedBatch(
            priority=EventPriority.P0_MIC,
            events=events,
            merged_event=merged,
            is_preempt=True,
            collapsed_duplicates=0,
            dropped_count=0,
        )

    def _build_p1_batch(self) -> AggregatedBatch:
        entry = self._p1_queue.popleft()
        if entry.combo_key and self._p1_combos.get(entry.combo_key) is entry:
            del self._p1_combos[entry.combo_key]
        rep = entry.representative
        user_label = _sanitize_text(rep.user_name, max_len=24) or "热心观众"
        amount_str = f"（¥{entry.amount_cny:.2f}）" if entry.amount_cny is not None else ""

        if rep.event_type == EventType.GIFT:
            gift_label = _sanitize_text(rep.gift_name or "礼物", max_len=32)
            base = f"{user_label} 送出 {gift_label} ×{entry.gift_count}{amount_str}"
            if entry.sanitized_content and entry.sanitized_content != gift_label:
                base = f"{base}：{entry.sanitized_content}"
        elif rep.event_type == EventType.SUPERCHAT:
            base = f"{user_label} 发送醒目留言{amount_str}：{entry.sanitized_content or '感谢支持'}"
        elif rep.event_type == EventType.MEMBERSHIP:
            if entry.sanitized_content:
                base = f"{user_label} 开通/续费会员{amount_str}：{entry.sanitized_content}"
            else:
                base = f"{user_label} 开通/续费了会员{amount_str}"
        else:
            base = f"{user_label} 互动{amount_str}：{entry.sanitized_content or '感谢支持'}"

        content = _clamp_text(base, self.config.max_prompt_chars)
        collapsed = max(0, entry.merged_count - 1)
        merged = StreamEvent(
            platform=rep.platform,
            event_type=rep.event_type,
            priority=EventPriority.P1_PAID,
            timestamp=rep.timestamp,
            user_id=rep.user_id,
            user_name=rep.user_name,
            content=content,
            amount_cny=entry.amount_cny,
            gift_name=rep.gift_name,
            gift_count=entry.gift_count,
            metadata={
                "batch_size": entry.merged_count,
                "collapsed_duplicates": collapsed,
                "dropped_count": 0,
                "is_preempt": False,
            },
        )
        return AggregatedBatch(
            priority=EventPriority.P1_PAID,
            events=list(entry.events),
            merged_event=merged,
            is_preempt=False,
            collapsed_duplicates=collapsed,
            dropped_count=0,
        )

    def _build_p2_batch(self, now: float) -> AggregatedBatch:
        limit = self.config.max_danmaku_batch_size
        items: list[_DanmakuItem] = []
        while self._p2_queue and len(items) < limit:
            item = self._p2_queue.popleft()
            if item.dedupe_key is not None:
                rec = self._dedupe_map.get(item.dedupe_key)
                if rec is not None and rec.item_ref is item:
                    rec.item_ref = None
            items.append(item)

        if self._p2_queue:
            self._p2_window_deadline = now + self.config.danmaku_window_seconds
        else:
            self._p2_window_deadline = None

        dropped_count = self._pending_dropped_p2
        self._pending_dropped_p2 = 0

        total_events = sum(item.count for item in items)
        collapsed_duplicates = sum(max(0, item.count - 1) for item in items)

        # Surface high-frequency collapsed consensus lines first before truncating.
        ordered = sorted(items, key=lambda it: (-(it.count), it.first_ts))
        content = self._format_p2_content(ordered, total_events, dropped_count)
        unique_users, participants = _summarize_participants(items)

        platforms = {item.event.platform for item in items}
        platform = next(iter(platforms)) if len(platforms) == 1 else Platform.SYSTEM
        first_ev = items[0].event
        single_user = len(items) == 1 and items[0].count == 1
        merged = StreamEvent(
            platform=platform,
            event_type=first_ev.event_type if len(items) == 1 else EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            timestamp=first_ev.timestamp,
            user_id=first_ev.user_id if single_user else None,
            user_name=first_ev.user_name if single_user else "",
            content=content,
            metadata={
                "batch_size": total_events,
                "collapsed_duplicates": collapsed_duplicates,
                "dropped_count": dropped_count,
                "is_preempt": False,
                "unique_count": len(items),
                "unique_users": unique_users,
                "participants": participants,
            },
        )
        return AggregatedBatch(
            priority=EventPriority.P2_DANMAKU,
            events=[item.event for item in items],
            merged_event=merged,
            is_preempt=False,
            collapsed_duplicates=collapsed_duplicates,
            dropped_count=dropped_count,
        )

    def _format_p2_content(
        self,
        ordered_items: list[_DanmakuItem],
        total_events: int,
        dropped_count: int,
    ) -> str:
        budget = self.config.max_prompt_chars
        if dropped_count > 0:
            header = f"收到 {total_events} 条弹幕（忙时丢弃 {dropped_count} 条）："
        else:
            header = f"收到 {total_events} 条弹幕："

        lines = [header]
        current_len = len(header)
        suffix = f"…等共{total_events}条"
        reserve = len(suffix) + 1
        omitted = False
        body_limit = max(12, min(80, budget // 2))

        for idx, item in enumerate(ordered_items):
            has_more = idx < len(ordered_items) - 1
            limit = budget - (reserve if has_more else 0)
            available = limit - current_len - 1
            if available <= 0:
                omitted = True
                break
            line = _format_p2_item_line(item, body_limit, available=available)
            if len(line) > available:
                line = _clamp_text(line, available)
                if not line:
                    omitted = True
                    break
                lines.append(line)
                current_len += 1 + len(line)
                omitted = has_more
                break
            lines.append(line)
            current_len += 1 + len(line)

        if omitted:
            if len(lines) == 1 and current_len + 1 + len(suffix) > budget:
                return _clamp_text(f"{header}\n{suffix}", budget)
            if current_len + 1 + len(suffix) <= budget:
                lines.append(suffix)

        return _clamp_text("\n".join(lines), budget)

    def _build_p3_batch(self) -> AggregatedBatch:
        events: list[StreamEvent] = []
        while self._p3_queue:
            events.append(self._p3_queue.popleft())

        enters = sum(1 for ev in events if ev.event_type == EventType.ENTER)
        likes = sum(1 for ev in events if ev.event_type == EventType.LIKE)
        has_idle = any(ev.event_type == EventType.IDLE_TICK for ev in events)
        idle_extras: dict[str, Any] = {}
        if has_idle and enters == 0 and likes == 0:
            self._idle_streak += 1
            raw, idle_extras = self._build_idle_prompt()
            event_type = EventType.IDLE_TICK
        else:
            parts: list[str] = []
            if enters:
                parts.append(f"{enters} 位观众进入直播间")
            if likes:
                parts.append(f"收到 {likes} 个点赞")
            if not parts:
                other = [_sanitize_text(ev.content) for ev in events if ev.content.strip()]
                parts.append("；".join(other) if other else "直播间轻量互动")
            raw = "近期互动：" + "，".join(parts)
            event_type = events[0].event_type

        content = _clamp_text(raw, self.config.max_prompt_chars)
        merged = StreamEvent(
            platform=Platform.SYSTEM,
            event_type=event_type,
            priority=EventPriority.P3_IDLE,
            content=content,
            metadata={
                "batch_size": len(events),
                "collapsed_duplicates": 0,
                "dropped_count": 0,
                "is_preempt": False,
                **idle_extras,
            },
        )
        return AggregatedBatch(
            priority=EventPriority.P3_IDLE,
            events=events,
            merged_event=merged,
            is_preempt=False,
            collapsed_duplicates=0,
            dropped_count=0,
        )

    def _build_idle_tick_batch(self, elapsed_seconds: float) -> AggregatedBatch:
        content, idle_extras = self._build_idle_prompt()
        merged = StreamEvent(
            platform=Platform.SYSTEM,
            event_type=EventType.IDLE_TICK,
            priority=EventPriority.P3_IDLE,
            content=content,
            metadata={
                "batch_size": 1,
                "collapsed_duplicates": 0,
                "dropped_count": 0,
                "is_preempt": False,
                "idle_seconds": round(elapsed_seconds, 2),
                **idle_extras,
            },
        )
        return AggregatedBatch(
            priority=EventPriority.P3_IDLE,
            events=[merged],
            merged_event=merged,
            is_preempt=False,
            collapsed_duplicates=0,
            dropped_count=0,
        )

    async def _dispatch_batch(self, batch: AggregatedBatch) -> None:
        self._dispatched_batches += 1
        if batch.priority != EventPriority.P3_IDLE:
            self._last_activity_ts = self._clock()
            self._idle_streak = 0
        if self._on_batch is None:
            return
        self._dispatching = True
        try:
            result = self._on_batch(batch)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("on_batch callback failed for priority=%s", batch.priority.name)
        finally:
            self._dispatching = False

    def get_stats(self) -> dict[str, Any]:
        """Return cumulative counters and current queue depths."""
        return {
            "received": self._received,
            "filtered": self._filtered,
            "deduped": self._deduped,
            "dropped": self._dropped,
            "dispatched_batches": self._dispatched_batches,
            "preemptions": self._preemptions,
            "idle_ticks": self._idle_ticks,
            "idle_streak": self._idle_streak,
            "queue_depths": {
                "P0_MIC": len(self._p0_queue),
                "P1_PAID": len(self._p1_queue),
                "P2_DANMAKU": len(self._p2_queue),
                "P3_IDLE": len(self._p3_queue),
            },
            "tracked_users": len(self._user_last_ts),
            "tracked_dedupe_keys": len(self._dedupe_map),
            "running": self._running,
        }


__all__ = ["BatchCallback", "DanmakuScheduler", "PreemptCallback"]
