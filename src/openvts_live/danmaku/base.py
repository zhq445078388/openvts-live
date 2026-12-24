"""Platform-agnostic danmaku adapter protocol and scheduler configuration contracts."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from openvts_live.models.events import EventPriority, Platform, StreamEvent

logger = logging.getLogger(__name__)


@runtime_checkable
class DanmakuAdapter(Protocol):
    """Protocol implemented by live-platform danmaku ingestion adapters."""

    platform: Platform

    @property
    def is_running(self) -> bool:
        """Return whether the adapter is actively connected or polling."""
        ...

    async def start(self, on_event: Callable[[StreamEvent], Any]) -> None:
        """Start streaming events into the provided ``on_event`` callback."""
        ...

    async def stop(self) -> None:
        """Stop ingestion cleanly and release network resources."""
        ...

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable runtime status snapshot."""
        ...


class DanmakuFilterConfig(BaseModel):
    """Anti-spam filtering and deduplication policy for P2/P3 events."""

    blocked_words: list[str] = Field(default_factory=list)
    blocked_regexes: list[str] = Field(default_factory=list)
    per_user_cooldown_seconds: float = Field(default=1.5, ge=0.0)
    dedupe_window_seconds: float = Field(default=6.0, ge=0.0)
    ignore_enter_and_like_when_busy: bool = True

    def compile_blocked_regexes(self) -> list[re.Pattern[str]]:
        """Compile configured regex patterns safely, logging and skipping invalid ones."""
        compiled: list[re.Pattern[str]] = []
        for raw_pattern in self.blocked_regexes:
            pattern = raw_pattern.strip()
            if not pattern:
                continue
            try:
                compiled.append(re.compile(pattern, re.IGNORECASE))
            except re.error as exc:
                logger.warning("Skipping invalid blocked regex %r: %s", raw_pattern, exc)
        return compiled


class SchedulerConfig(BaseModel):
    """Windowing, batching, bounds, and filter configuration for ``DanmakuScheduler``."""

    danmaku_window_seconds: float = Field(default=2.0, gt=0.0)
    paid_combo_window_seconds: float = Field(default=0.8, ge=0.0)
    max_danmaku_batch_size: int = Field(default=12, ge=1, le=50)
    max_prompt_chars: int = Field(default=600, ge=100, le=4000)
    max_queue_size: int = Field(default=500, ge=20)
    idle_heartbeat_seconds: float = Field(default=45.0, ge=0.0)
    max_tracked_users: int = Field(default=2048, ge=16)
    max_dedupe_entries: int = Field(default=2048, ge=16)
    filter: DanmakuFilterConfig = Field(default_factory=DanmakuFilterConfig)


@dataclass(slots=True)
class AggregatedBatch:
    """Priority-scheduled batch ready for ``LiveSessionOrchestrator.handle_event``."""

    priority: EventPriority
    events: list[StreamEvent]
    merged_event: StreamEvent
    is_preempt: bool = False
    collapsed_duplicates: int = 0
    dropped_count: int = 0


__all__ = [
    "AggregatedBatch",
    "DanmakuAdapter",
    "DanmakuFilterConfig",
    "SchedulerConfig",
]
