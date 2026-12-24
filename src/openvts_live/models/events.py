"""Unified stream event contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Platform(StrEnum):
    """Supported input event origins."""

    BILIBILI = "bilibili"
    DOUYIN = "douyin"
    MICROPHONE = "microphone"
    SYSTEM = "system"
    TEST = "test"


class EventPriority(IntEnum):
    """Deterministic scheduling priorities (lower value = higher priority)."""

    P0_MIC = 0
    P1_PAID = 1
    P2_DANMAKU = 2
    P3_IDLE = 3


class EventType(StrEnum):
    """Standardized event categories emitted onto the unified bus."""

    DANMAKU = "danmaku"
    GIFT = "gift"
    SUPERCHAT = "superchat"
    MEMBERSHIP = "membership"
    ENTER = "enter"
    LIKE = "like"
    FOLLOW = "follow"
    SPEECH = "speech"
    SYSTEM_NOTICE = "system_notice"
    IDLE_TICK = "idle_tick"
    TEST_MESSAGE = "test_message"


def default_priority_for(event_type: EventType) -> EventPriority:
    """Map an ``EventType`` to its default queue priority."""
    if event_type == EventType.SPEECH:
        return EventPriority.P0_MIC
    if event_type in (EventType.GIFT, EventType.SUPERCHAT, EventType.MEMBERSHIP):
        return EventPriority.P1_PAID
    if event_type in (EventType.IDLE_TICK, EventType.ENTER, EventType.LIKE):
        return EventPriority.P3_IDLE
    return EventPriority.P2_DANMAKU


class StreamEvent(BaseModel):
    """Canonical event payload shared across danmaku, audio, LLM, and UI."""

    model_config = ConfigDict(use_enum_values=False)

    id: str = Field(default_factory=lambda: uuid4().hex)
    platform: Platform
    event_type: EventType
    priority: EventPriority
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_id: str | None = None
    user_name: str = ""
    content: str = ""
    amount_cny: float | None = Field(default=None, ge=0.0)
    gift_name: str | None = None
    gift_count: int = Field(default=1, ge=1)
    dedupe_key: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "EventPriority",
    "EventType",
    "Platform",
    "StreamEvent",
    "default_priority_for",
]
