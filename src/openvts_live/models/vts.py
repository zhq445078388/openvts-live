"""VTube Studio control, emotion, action, and state snapshot contracts."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

VTSTrackingProfile = Literal["ios", "vbridger"]


class EmotionName(StrEnum):
    """Canonical high-level facial emotions."""

    NEUTRAL = "neutral"
    SMILE = "smile"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISED = "surprised"
    SHY = "shy"
    THINKING = "thinking"


class ActionName(StrEnum):
    """Canonical procedural Live2D motion and expressive facial actions."""

    SWAY_LR = "sway_lr"
    BOUNCE_UD = "bounce_ud"
    NOD = "nod"
    SHAKE_HEAD = "shake_head"
    TILT_HEAD = "tilt_head"
    SHIVER = "shiver"
    SURPRISE_JUMP = "surprise_jump"
    TONGUE_OUT = "tongue_out"
    POUT = "pout"
    CHEEK_PUFF = "cheek_puff"
    SILLY_FACE = "silly_face"
    WINK = "wink"


RECOMMENDED_ACTION_DURATIONS: dict[ActionName, float] = {
    ActionName.NOD: 1.0,
    ActionName.SHAKE_HEAD: 1.2,
    ActionName.TILT_HEAD: 1.5,
    ActionName.SWAY_LR: 2.0,
    ActionName.BOUNCE_UD: 1.4,
    ActionName.SHIVER: 1.2,
    ActionName.SURPRISE_JUMP: 0.9,
    ActionName.WINK: 0.8,
    ActionName.TONGUE_OUT: 1.6,
    ActionName.POUT: 2.0,
    ActionName.CHEEK_PUFF: 2.0,
    ActionName.SILLY_FACE: 1.8,
}
if set(RECOMMENDED_ACTION_DURATIONS) != set(ActionName):
    raise RuntimeError("RECOMMENDED_ACTION_DURATIONS must cover every ActionName entry.")


RECOMMENDED_EMOTION_DURATIONS: dict[EmotionName, float] = {
    EmotionName.SMILE: 5.0,
    EmotionName.HAPPY: 4.0,
    EmotionName.SAD: 4.5,
    EmotionName.ANGRY: 3.5,
    EmotionName.SURPRISED: 2.0,
    EmotionName.SHY: 3.5,
    EmotionName.THINKING: 4.0,
}
DEFAULT_SURPRISED_MOUTH_HOLD_SEC: float = 0.75
if set(RECOMMENDED_EMOTION_DURATIONS) != {
    emotion for emotion in EmotionName if emotion != EmotionName.NEUTRAL
}:
    raise RuntimeError(
        "RECOMMENDED_EMOTION_DURATIONS must cover every non-neutral EmotionName entry."
    )


def format_recommended_action_durations() -> str:
    """Render the canonical single-shot duration table for docs and prompts."""
    return "、".join(
        f"{action.value}={RECOMMENDED_ACTION_DURATIONS[action]:.1f}s" for action in ActionName
    )


def format_recommended_emotion_durations() -> str:
    """Render the canonical default emotion duration table for docs and prompts."""
    return "、".join(
        f"{emotion.value}={RECOMMENDED_EMOTION_DURATIONS[emotion]:.1f}s"
        for emotion in EmotionName
        if emotion != EmotionName.NEUTRAL
    )


class VTSParameterSpec(BaseModel):
    """Descriptor for an available VTube Studio tracking/input parameter."""

    name: str
    min: float
    max: float
    default_value: float = 0.0
    value: float | None = None
    added: bool = False
    added_by: str = ""
    explanation: str = ""


class VTSParameterValue(BaseModel):
    """Target injection value for a single VTube Studio parameter."""

    id: str
    value: float
    weight: float = Field(default=1.0, ge=0.0, le=1.0)


class VTSHotkeyInfo(BaseModel):
    """Metadata for a hotkey configured on the active VTS model."""

    hotkey_id: str
    name: str
    type: str = ""
    file: str = ""
    description: str = ""


class VTSExpressionInfo(BaseModel):
    """Metadata for an expression file available on the active VTS model."""

    name: str
    file: str
    active: bool = False


class VTSActiveActionState(BaseModel):
    """Snapshot of one in-flight procedural gesture with remaining time."""

    action: ActionName
    remaining_sec: float | None = None
    intensity: float = 0.0
    hold: bool = False


class VTSStateSnapshot(BaseModel):
    """Immutable point-in-time snapshot of VTube Studio runtime state."""

    connected: bool = False
    authenticated: bool = False
    model_loaded: bool = False
    model_id: str | None = None
    model_name: str | None = None
    available_parameters: list[VTSParameterSpec] = Field(default_factory=list)
    hotkeys: list[VTSHotkeyInfo] = Field(default_factory=list)
    expressions: list[VTSExpressionInfo] = Field(default_factory=list)
    active_emotion: EmotionName = EmotionName.NEUTRAL
    emotion_intensity: float = 0.0
    emotion_remaining_sec: float | None = None
    active_actions: list[ActionName] = Field(default_factory=list)
    active_action_details: list[VTSActiveActionState] = Field(default_factory=list)
    active_overrides: list[str] = Field(default_factory=list)
    tracking_profile: VTSTrackingProfile = "ios"
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _active_action_names(snapshot: VTSStateSnapshot) -> set[str]:
    """Return currently visible action names derived from the richest snapshot data."""
    names: set[str] = set()
    for detail in snapshot.active_action_details:
        if detail.intensity <= 0.0:
            continue
        if detail.hold or detail.remaining_sec is None or detail.remaining_sec > 0.0:
            names.add(detail.action.value)
    if not names:
        names.update(action.value for action in snapshot.active_actions)
    return names


def speech_style_for_actions(actions: Iterable[ActionName | str]) -> str | None:
    """Return the matching speech style for active expressive face actions."""
    names = {
        action.value if isinstance(action, ActionName) else str(action)
        for action in actions
    }
    if ActionName.CHEEK_PUFF.value in names:
        return "cheek_puff"
    if names & {ActionName.TONGUE_OUT.value, ActionName.SILLY_FACE.value}:
        return "tongue_out"
    return None


def suggested_speech_style(snapshot: VTSStateSnapshot) -> str | None:
    """Return the speech style matching the currently active facial pose, if any."""
    return speech_style_for_actions(_active_action_names(snapshot))


def format_avatar_state_context(
    snapshot: VTSStateSnapshot,
    *,
    preset_expressions: Any | None = None,
    active_toggle_hotkeys: Any = (),
) -> str:
    """Format a compact Chinese avatar-state block for the outgoing LLM prompt.

    Pure and PySide6-free so both the runtime orchestrator and offline tests can
    use it directly. Keeps the block compact so the model can decide each turn
    whether to keep, switch, or reset the current expression and gestures.
    """
    if snapshot.tracking_profile == "vbridger":
        lines = ["- 追踪模式：vbridger（支持吐舌头/嘟嘴/鼓腮/做鬼脸/眨眼等表情动作）"]
    else:
        lines = ["- 追踪模式：ios（标准表情动作模式）"]

    emotion = snapshot.active_emotion
    intensity = max(0.0, min(1.0, float(snapshot.emotion_intensity)))
    if emotion == EmotionName.NEUTRAL or intensity <= 0.0:
        lines.append("- 当前表情：neutral（自然平静）")
    else:
        detail = f"强度 {intensity:.2f}"
        remaining = snapshot.emotion_remaining_sec
        if remaining is None:
            detail += '，持续保持中；可延续/切换，回正可调 vts_set_emotion("neutral")'
        else:
            detail += f"，剩余 {max(0.0, float(remaining)):.1f}s 后自动回正"
        lines.append(f"- 当前表情：{emotion.value}（{detail}）")

    if snapshot.active_action_details:
        parts = [
            _format_active_action(item)
            for item in snapshot.active_action_details
        ]
        lines.append(
            "- 进行中动作：" + "、".join(parts) + "；可延续/切换，换动作可传 clear_previous=true"
        )
    elif snapshot.active_actions:
        names = "、".join(action.value for action in snapshot.active_actions)
        lines.append(f"- 进行中动作：{names}；可延续/切换，换动作可传 clear_previous=true")
    else:
        lines.append("- 进行中动作：无")

    if snapshot.active_overrides:
        lines.append("- 临时参数覆盖：" + "、".join(snapshot.active_overrides))

    active_names = _active_action_names(snapshot)
    if ActionName.CHEEK_PUFF.value in active_names:
        lines.append(
            '当前正在鼓腮，说话时建议调用 tts_speak(speech_style="cheek_puff") 呈现闷声含糊效果'
        )
    if active_names & {ActionName.TONGUE_OUT.value, ActionName.SILLY_FACE.value}:
        lines.append(
            '当前正在吐舌，说话时建议调用 tts_speak(speech_style="tongue_out") '
            "呈现大舌头含糊效果"
        )

    if preset_expressions is not None:
        from openvts_live.vts.expression_bindings import (
            enabled_expression_bindings,
            toggle_hotkey_key,
        )

        allowed = enabled_expression_bindings(list(preset_expressions))
        if allowed:
            active_expr_files = {
                expr.file.strip().lower()
                for expr in snapshot.expressions
                if expr.active and expr.file
            }
            active_hk_keys = {
                str(k).strip().lower() for k in active_toggle_hotkeys if str(k).strip()
            }
            reported_any = False
            for item in allowed:
                if (
                    item.expression_file
                    and item.persistence != "oneshot"
                    and item.expression_file.strip().lower() in active_expr_files
                ):
                    lines.append(
                        f"- 当前已开启模型表情：{item.display_name}"
                        "（持续保持中；关闭可调 "
                        f'vts_activate_expression("{item.expression_file}", active=false)）'
                    )
                    reported_any = True
                elif (
                    not item.expression_file
                    and item.persistence == "toggle"
                    and toggle_hotkey_key(item) in active_hk_keys
                ):
                    ref = item.hotkey_id or item.hotkey_name or item.display_name
                    lines.append(
                        f"- 当前已开启切换热键：{item.display_name}"
                        "（持续保持中；再调 "
                        f'vts_trigger_hotkey("{ref}") 可关闭）'
                    )
                    reported_any = True
            if not reported_any:
                lines.append("- 当前已开启模型表情：无")

    return "\n".join(lines)


def _format_active_action(item: VTSActiveActionState) -> str:
    if item.hold or item.remaining_sec is None:
        return f"{item.action.value}（持续保持中）"
    return f"{item.action.value}（剩余 {max(0.0, float(item.remaining_sec)):.1f}s）"


__all__ = [
    "ActionName",
    "DEFAULT_SURPRISED_MOUTH_HOLD_SEC",
    "EmotionName",
    "RECOMMENDED_ACTION_DURATIONS",
    "RECOMMENDED_EMOTION_DURATIONS",
    "VTSActiveActionState",
    "VTSExpressionInfo",
    "VTSHotkeyInfo",
    "VTSParameterSpec",
    "VTSParameterValue",
    "VTSStateSnapshot",
    "VTSTrackingProfile",
    "format_recommended_action_durations",
    "format_recommended_emotion_durations",
    "format_avatar_state_context",
    "speech_style_for_actions",
    "suggested_speech_style",
]
