"""60Hz four-layer procedural MotionMixer and high-level VTSController."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from openvts_live.models.assets import EmotionDurationsConfig
from openvts_live.models.config import VTSConfig
from openvts_live.models.vts import (
    DEFAULT_SURPRISED_MOUTH_HOLD_SEC,
    RECOMMENDED_ACTION_DURATIONS,
    RECOMMENDED_EMOTION_DURATIONS,
    ActionName,
    EmotionName,
    VTSActiveActionState,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSParameterSpec,
    VTSParameterValue,
    VTSStateSnapshot,
    VTSTrackingProfile,
)
from openvts_live.vts.client import VTSClient
from openvts_live.vts.primitives import (
    DEFAULT_BASE_VALUES,
    PARAMETER_BOUNDS,
    cheek_puff_mouth_closure,
    clamp_parameter,
    evaluate_action,
    evaluate_emotion,
    get_easing,
)
from openvts_live.vts.profiles import (
    VBRIDGER_CUSTOM_PARAMETER_SPECS,
    VTSProfileAdapter,
    validate_tracking_profile,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ActiveGesture:
    action: ActionName
    intensity: float
    start_time: float
    duration: float
    repeat: int
    hold: bool = False


@dataclass(slots=True)
class _ParameterOverride:
    param_id: str
    start_value: float
    target_value: float
    start_time: float
    duration: float
    hold: float
    ease: str

    def evaluate(self, now: float) -> tuple[float, bool]:
        """Return ``(value, expired)`` at timestamp ``now``."""
        elapsed = now - self.start_time
        if elapsed < 0.0:
            return self.start_value, False
        if self.duration <= 0.0:
            value = self.target_value
        elif elapsed < self.duration:
            eased = get_easing(self.ease)(elapsed / self.duration)
            value = self.start_value + (self.target_value - self.start_value) * eased
        else:
            value = self.target_value
        expired = elapsed >= self.duration + max(0.0, self.hold)
        return value, expired


def _coerce_emotion(emotion: EmotionName | str) -> EmotionName:
    return emotion if isinstance(emotion, EmotionName) else EmotionName(emotion)


def _coerce_action(action: ActionName | str) -> ActionName:
    return action if isinstance(action, ActionName) else ActionName(action)


DANMAKU_POSITION_GAZE: dict[str, dict[str, float]] = {
    "top_left": {
        "FaceAngleX": -10.0,
        "FaceAngleY": 6.0,
        "BodyAngleX": -3.5,
        "EyeLeftX": -0.45,
        "EyeRightX": -0.45,
        "EyeLeftY": 0.35,
        "EyeRightY": 0.35,
    },
    "top_center": {
        "FaceAngleX": 0.0,
        "FaceAngleY": 7.0,
        "EyeLeftX": 0.0,
        "EyeRightX": 0.0,
        "EyeLeftY": 0.40,
        "EyeRightY": 0.40,
    },
    "top_right": {
        "FaceAngleX": 10.0,
        "FaceAngleY": 6.0,
        "BodyAngleX": 3.5,
        "EyeLeftX": 0.45,
        "EyeRightX": 0.45,
        "EyeLeftY": 0.35,
        "EyeRightY": 0.35,
    },
    "mid_left": {
        "FaceAngleX": -12.0,
        "FaceAngleY": 0.0,
        "BodyAngleX": -4.0,
        "EyeLeftX": -0.50,
        "EyeRightX": -0.50,
        "EyeLeftY": 0.0,
        "EyeRightY": 0.0,
    },
    "off": {},
    "front": {
        "FaceAngleX": 0.0,
        "FaceAngleY": 1.8,
        "Brows": 0.06,
        "EyeLeftX": 0.0,
        "EyeRightX": 0.0,
        "EyeLeftY": 0.05,
        "EyeRightY": 0.05,
    },
    "mid_right": {
        "FaceAngleX": 12.0,
        "FaceAngleY": 0.0,
        "BodyAngleX": 4.0,
        "EyeLeftX": 0.50,
        "EyeRightX": 0.50,
        "EyeLeftY": 0.0,
        "EyeRightY": 0.0,
    },
    "bottom_left": {
        "FaceAngleX": -10.0,
        "FaceAngleY": -6.5,
        "BodyAngleX": -3.0,
        "EyeLeftX": -0.45,
        "EyeRightX": -0.45,
        "EyeLeftY": -0.35,
        "EyeRightY": -0.35,
    },
    "bottom_center": {
        "FaceAngleX": 0.0,
        "FaceAngleY": -7.0,
        "EyeLeftX": 0.0,
        "EyeRightX": 0.0,
        "EyeLeftY": -0.35,
        "EyeRightY": -0.35,
    },
    "bottom_right": {
        "FaceAngleX": 10.0,
        "FaceAngleY": -6.5,
        "BodyAngleX": 3.0,
        "EyeLeftX": 0.45,
        "EyeRightX": 0.45,
        "EyeLeftY": -0.35,
        "EyeRightY": -0.35,
    },
}

THINKING_HABIT_LABELS: dict[str, str] = {
    "brow_raise": "挑眉思索",
    "look_up": "眼神上飘",
    "tilt_head": "轻歪头",
    "pout_think": "抿嘴嘟嘴",
    "nod_think": "轻点头琢磨",
    "glance_side": "眼神侧扫",
}


def pick_thinking_habit(
    weights: Any,
    *,
    last_habit: str | None = None,
    rng: random.Random | None = None,
) -> str | None:
    """Weighted random pick over ``ThinkingHabitsConfig`` / dict avoiding immediate repeats."""
    if weights is None:
        return None
    if hasattr(weights, "model_dump"):
        raw_map = weights.model_dump()
    elif isinstance(weights, dict):
        raw_map = weights
    else:
        raw_map = {key: getattr(weights, key, 0) for key in THINKING_HABIT_LABELS}

    candidates: list[tuple[str, int]] = []
    for name in THINKING_HABIT_LABELS:
        raw_val = raw_map.get(name, 0)
        if raw_val is None or isinstance(raw_val, bool):
            continue
        try:
            num = float(raw_val)
            if not math.isfinite(num):
                continue
            weight = max(0, int(num))
        except (TypeError, ValueError, OverflowError):
            continue
        if weight > 0:
            candidates.append((name, weight))
    if not candidates:
        return None
    if len(candidates) >= 2 and last_habit is not None:
        filtered = [(name, w) for name, w in candidates if name != last_habit]
        if filtered:
            candidates = filtered

    total = sum(w for _, w in candidates)
    chooser = rng if rng is not None else random
    roll = chooser.uniform(0.0, float(total))
    acc = 0.0
    for name, w in candidates:
        acc += float(w)
        if roll <= acc:
            return name
    return candidates[-1][0]


def _evaluate_thinking_habit(name: str, elapsed: float, duration: float) -> dict[str, float]:
    """Smooth subtle micro-action offsets for a thinking habit on ``[0, duration)``."""
    if duration <= 0.0 or elapsed < 0.0 or elapsed >= duration:
        return {}
    u = elapsed / duration
    if u < 0.22:
        k = u / 0.22
        env = k * k * (3.0 - 2.0 * k)
    elif u <= 0.72:
        env = 1.0
    else:
        k = (1.0 - u) / 0.28
        env = k * k * (3.0 - 2.0 * k)

    if name == "brow_raise":
        return {"Brows": 0.22 * env, "EyeOpenLeft": 0.04 * env, "EyeOpenRight": 0.04 * env}
    if name == "look_up":
        return {
            "EyeLeftY": 0.42 * env,
            "EyeRightY": 0.42 * env,
            "EyeLeftX": 0.14 * env,
            "EyeRightX": 0.14 * env,
            "FaceAngleY": 3.5 * env,
        }
    if name == "tilt_head":
        return {
            "FaceAngleZ": 7.5 * env,
            "BodyAngleZ": 3.2 * env,
            "Brows": 0.08 * env,
        }
    if name == "pout_think":
        return {
            "MouthSmile": -0.18 * env,
            "CheekPuff": 0.22 * env,
            "Brows": -0.06 * env,
        }
    if name == "nod_think":
        dip = -0.5 * (1.0 - math.cos(2.0 * math.pi * u))
        return {
            "FaceAngleY": 7.0 * dip,
            "FacePositionY": 0.3 * dip,
            "BodyAngleY": 2.5 * dip,
        }
    if name == "glance_side":
        sway = math.sin(math.pi * u)
        return {
            "EyeLeftX": 0.45 * sway,
            "EyeRightX": 0.45 * sway,
            "FaceAngleX": 4.5 * sway,
        }
    return {}


def _calm_gaze_plateau(
    t: float,
    *,
    period: float,
    phase: float,
    amplitude: float,
    glide_fraction: float = 0.14,
) -> float:
    """Gentle 4-step resting gaze curve: calm holds at center/left/right with smooth glides."""
    u = ((t / period) + phase) % 1.0
    seg = u * 4.0
    idx = int(seg) % 4
    local = seg - int(seg)
    targets = (0.0, amplitude, 0.0, -amplitude)
    start_val = targets[idx]
    end_val = targets[(idx + 1) % 4]
    hold_end = 1.0 - glide_fraction
    if local <= hold_end:
        return start_val
    k = (local - hold_end) / max(1e-6, glide_fraction)
    smooth = k * k * (3.0 - 2.0 * k)
    return start_val + (end_val - start_val) * smooth


class MotionMixer:
    """Four-layer procedural Live2D animation mixer designed for 30–60Hz ticks.

    Layers (composited in order on every ``tick``):
      - **L0 Idle**: natural periodic blink, slow breathing, subtle gaze drift.
      - **L1 Emotion**: exponentially smoothed emotion offsets with optional auto-reset.
      - **L2 Gestures**: additive transient procedural actions that retire on completion.
      - **L3 Lip-Sync & Raw Overrides**: fast-attack / slow-release ``MouthOpen``
        lip-sync (preserving ``MouthSmile``) plus timed parameter tweens.
    """

    def __init__(
        self,
        *,
        fps: float = 60.0,
        seed: int | None = None,
        idle_enabled: bool = True,
        blink_min_interval: float = 2.6,
        blink_max_interval: float = 5.4,
        blink_duration: float = 0.16,
        emotion_transition_speed: float = 6.0,
        lipsync_attack_speed: float = 28.0,
        lipsync_release_speed: float = 10.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive.")
        if blink_min_interval <= 0.0 or blink_max_interval < blink_min_interval:
            raise ValueError("Invalid blink interval bounds.")
        if blink_duration <= 0.0:
            raise ValueError("blink_duration must be positive.")

        self.fps = float(fps)
        self.idle_enabled = bool(idle_enabled)
        self._blink_min_interval = float(blink_min_interval)
        self._blink_max_interval = float(blink_max_interval)
        self._blink_duration = float(blink_duration)
        self._emotion_transition_speed = float(emotion_transition_speed)
        self._lipsync_attack_speed = float(lipsync_attack_speed)
        self._lipsync_release_speed = float(lipsync_release_speed)

        self._rng = random.Random(seed)
        self._time = 0.0
        self._last_now: float | None = None

        # L0 blink state
        self._next_blink_time = self._rng.uniform(
            self._blink_min_interval,
            self._blink_max_interval,
        )
        self._blink_start_time: float | None = None

        # L1 emotion state
        self._target_emotion = EmotionName.NEUTRAL
        self._target_emotion_intensity = 0.0
        self._emotion_started_at: float = 0.0
        self._emotion_expires_at: float | None = None
        self._current_emotion_offsets: dict[str, float] = {
            param_id: 0.0 for param_id in DEFAULT_BASE_VALUES
        }

        # L2 active gestures
        self._gestures: list[_ActiveGesture] = []
        self._cheek_puff_closure = 0.0

        # L3 lip-sync and raw parameter overrides
        self._target_lipsync = 0.0
        self._smoothed_lipsync = 0.0
        self._speech_mouth_duck = 0.0
        self._effective_mouth_duck = 0.0
        self._speech_mouth_duck_attack_speed = 25.0  # ~0.04s attack
        self._speech_mouth_duck_release_speed = 4.0  # ~0.25s release
        self._effective_duck_blend_speed = 10.0  # ~0.10s smooth handoff after hold
        self._effective_duck_hold_attack_speed = 18.0  # ~0.055s re-entry into gasp
        self._overrides: dict[str, _ParameterOverride] = {}

        # Per-persona default auto-return durations for non-neutral emotions
        self._emotion_durations_lock = threading.Lock()
        self._emotion_durations: dict[EmotionName, float] = dict(RECOMMENDED_EMOTION_DURATIONS)
        self._surprised_mouth_hold_sec: float = DEFAULT_SURPRISED_MOUTH_HOLD_SEC

        # Attention gaze (danmaku position / mic forward focus) and thinking micro-actions
        self._target_attention_offsets: dict[str, float] = {}
        self._current_attention_offsets: dict[str, float] = {}
        self._attention_transition_speed = 9.0
        self._thinking_habit_name: str | None = None
        self._thinking_habit_start: float = 0.0
        self._thinking_habit_duration: float = 1.2

        # Per-persona face parameter overrides (thread-safe across UI / tick threads)
        self._face_params_lock = threading.Lock()
        self._eye_open_idle: float = float(DEFAULT_BASE_VALUES["EyeOpenLeft"])
        self._mouth_open_scale: float = 1.0

        # Latest composed frame
        self._last_frame: dict[str, float] = dict(DEFAULT_BASE_VALUES)

    @property
    def current_time(self) -> float:
        """Internal virtual clock timestamp in seconds."""
        return self._time

    @property
    def active_emotion(self) -> EmotionName:
        """Currently targeted L1 emotion."""
        return self._target_emotion

    @property
    def emotion_intensity(self) -> float:
        """Currently targeted L1 emotion intensity in [0, 1]."""
        return self._target_emotion_intensity

    @property
    def emotion_remaining_sec(self) -> float | None:
        """Seconds until a timed L1 emotion auto-returns, or None when holding."""
        if self._target_emotion == EmotionName.NEUTRAL or self._emotion_expires_at is None:
            return None
        return max(0.0, self._emotion_expires_at - self._time)

    @property
    def active_actions(self) -> list[ActionName]:
        """List of currently active L2 gesture names."""
        return [g.action for g in self._gestures]

    @property
    def cheek_puff_closure(self) -> float:
        """Current [0, 1] mouth-closure weight from active cheek_puff gestures."""
        return self._cheek_puff_closure

    def active_action_details(self) -> list[dict[str, Any]]:
        """Return live details for active gestures (name, remaining_sec, intensity, hold)."""
        details: list[dict[str, Any]] = []
        for gesture in self._gestures:
            if gesture.intensity <= 0.0:
                continue
            if gesture.hold:
                details.append(
                    {
                        "action": gesture.action.value,
                        "remaining_sec": None,
                        "intensity": round(gesture.intensity, 2),
                        "hold": True,
                    }
                )
                continue
            remaining = gesture.duration - (self._time - gesture.start_time)
            if remaining <= 0.0:
                continue
            details.append(
                {
                    "action": gesture.action.value,
                    "remaining_sec": round(max(0.0, remaining), 2),
                    "intensity": round(gesture.intensity, 2),
                    "hold": False,
                }
            )
        return details

    @property
    def lipsync_level(self) -> float:
        """Current smoothed lip-sync level in [0, 1]."""
        return self._smoothed_lipsync

    @property
    def speech_mouth_duck(self) -> float:
        """Effective speaking-duck factor in [0, 1] (0 during surprised mouth hold)."""
        return self._effective_mouth_duck

    @property
    def surprised_mouth_hold_sec(self) -> float:
        """Configured open-mouth gasp hold duration (seconds) for ``SURPRISED``."""
        with self._emotion_durations_lock:
            return self._surprised_mouth_hold_sec

    @property
    def mouth_open_scale(self) -> float:
        """Current per-persona mouth opening scale in ``[0.20, 2.00]``."""
        with self._face_params_lock:
            return self._mouth_open_scale

    @property
    def active_override_keys(self) -> list[str]:
        """Names of parameters with currently active L3 overrides."""
        return list(self._overrides.keys())

    def get_emotion_duration(self, emotion: EmotionName | str) -> float:
        """Return the configured default auto-return duration (seconds) for an emotion."""
        canonical = _coerce_emotion(emotion)
        if canonical == EmotionName.NEUTRAL:
            return 0.0
        with self._emotion_durations_lock:
            return self._emotion_durations.get(
                canonical, RECOMMENDED_EMOTION_DURATIONS[canonical]
            )

    def set_emotion_durations(
        self,
        durations: EmotionDurationsConfig | Mapping[EmotionName | str, float] | None,
    ) -> None:
        """Configure per-persona default emotion durations and surprised mouth hold."""
        resolved = dict(RECOMMENDED_EMOTION_DURATIONS)
        resolved_hold = DEFAULT_SURPRISED_MOUTH_HOLD_SEC
        if durations is not None:
            raw_map: Mapping[Any, Any]
            if isinstance(durations, EmotionDurationsConfig) or hasattr(
                durations, "model_dump"
            ):
                raw_map = durations.model_dump()
            elif isinstance(durations, Mapping):
                raw_map = durations
            else:
                raise TypeError(
                    "durations must be EmotionDurationsConfig, a mapping, or None."
                )
            for key, value in raw_map.items():
                if key == "surprised_mouth_hold_sec":
                    val = float(value)
                    if math.isfinite(val):
                        resolved_hold = max(0.0, min(10.0, val))
                    continue
                canonical = _coerce_emotion(key)
                if canonical == EmotionName.NEUTRAL:
                    continue
                val = float(value)
                if not math.isfinite(val):
                    continue
                resolved[canonical] = max(0.5, min(60.0, val))
        with self._emotion_durations_lock:
            self._emotion_durations = resolved
            self._surprised_mouth_hold_sec = resolved_hold

    def set_emotion(
        self,
        emotion: EmotionName | str,
        intensity: float = 0.8,
        duration: float | None = None,
    ) -> None:
        """Set the target L1 emotion with natural auto-return to neutral.

        ``duration=None`` resolves from the active per-persona duration table
        (falling back to ``RECOMMENDED_EMOTION_DURATIONS``); ``duration=0`` holds
        indefinitely until replaced or reset to ``neutral``; ``duration>0``
        auto-returns after that many seconds.
        """
        canonical = _coerce_emotion(emotion)
        amp = max(0.0, min(1.0, float(intensity)))
        if duration is None:
            resolved_duration: float | None = None
        else:
            resolved_duration = float(duration)
            if not math.isfinite(resolved_duration) or resolved_duration < 0.0:
                raise ValueError("duration must be >= 0.")
        if canonical == EmotionName.NEUTRAL:
            self._target_emotion = EmotionName.NEUTRAL
            self._target_emotion_intensity = 0.0
            self._emotion_expires_at = None
            return

        if resolved_duration is None:
            resolved_duration = self.get_emotion_duration(canonical)

        self._target_emotion = canonical
        self._target_emotion_intensity = amp
        self._emotion_started_at = self._time
        if resolved_duration == 0.0:
            self._emotion_expires_at = None
        else:
            self._emotion_expires_at = self._time + resolved_duration

    def perform_action(
        self,
        action: ActionName | str,
        intensity: float = 0.7,
        duration: float | None = None,
        repeat: int = 1,
        hold: bool = False,
        clear_previous: bool = False,
    ) -> None:
        """Schedule an L2 procedural gesture composited additively.

        duration=None uses the action's recommended single-shot duration;
        duration=0 holds the steady pose indefinitely until replaced or cleared;
        duration>0 plays for that many seconds and retires. hold=True also
        settles into the steady pose past its motion cycle.
        """
        canonical = _coerce_action(action)
        if duration is None:
            resolved_duration = RECOMMENDED_ACTION_DURATIONS[canonical]
        else:
            resolved_duration = float(duration)
        if not math.isfinite(resolved_duration) or resolved_duration < 0.0:
            raise ValueError("duration must be >= 0.")
        hold_forever = resolved_duration == 0.0
        cycle_duration = (
            RECOMMENDED_ACTION_DURATIONS[canonical] if hold_forever else resolved_duration
        )
        rep = int(repeat)
        if rep < 1:
            raise ValueError("repeat must be >= 1.")
        amp = max(0.0, min(1.0, float(intensity)))
        if clear_previous:
            self._gestures.clear()
        self._gestures.append(
            _ActiveGesture(
                action=canonical,
                intensity=amp,
                start_time=self._time,
                duration=cycle_duration,
                repeat=rep,
                hold=(bool(hold) or hold_forever) and amp > 0.0,
            )
        )

    def set_lipsync_level(self, rms: float) -> None:
        """Update the target L3 lip-sync level (clamped to [0, 1])."""
        self._target_lipsync = max(0.0, min(1.0, float(rms)))

    def set_parameters(
        self,
        params: dict[str, float],
        duration: float = 0.4,
        hold: float = 3.0,
        ease: str = "ease_in_out",
    ) -> None:
        """Smoothly tween arbitrary VTS parameters and hold before expiring."""
        get_easing(ease)  # validate eagerly
        dur = max(0.0, float(duration))
        hold_sec = max(0.0, float(hold))
        for param_id, target_val in params.items():
            start_val = self._last_frame.get(param_id, DEFAULT_BASE_VALUES.get(param_id, 0.0))
            self._overrides[param_id] = _ParameterOverride(
                param_id=param_id,
                start_value=float(start_val),
                target_value=clamp_parameter(param_id, float(target_val)),
                start_time=self._time,
                duration=dur,
                hold=hold_sec,
                ease=ease,
            )

    def clear_overrides(self) -> None:
        """Remove all active L3 raw parameter overrides immediately."""
        self._overrides.clear()

    def clear_actions(self) -> None:
        """Cancel all active L2 procedural gestures immediately."""
        self._gestures.clear()

    def set_attention_gaze(self, position: str | None) -> None:
        """Smoothly shift head/eye attention toward a 3x3 danmaku zone or ``'front'``."""
        key = str(position or "").strip().lower()
        self._target_attention_offsets = dict(DANMAKU_POSITION_GAZE.get(key, {}))

    def clear_attention_gaze(self) -> None:
        """Smoothly return attention gaze back to neutral."""
        self._target_attention_offsets = {}

    def trigger_thinking_habit(self, habit_name: str | None, *, duration: float = 1.35) -> None:
        """Trigger a subtle thinking micro-action while waiting for the LLM."""
        if not habit_name or habit_name not in THINKING_HABIT_LABELS:
            return
        self._thinking_habit_name = habit_name
        self._thinking_habit_start = self._time
        self._thinking_habit_duration = max(0.3, float(duration))

    def clear_thinking_habit(self) -> None:
        """Cancel any active thinking micro-action immediately."""
        self._thinking_habit_name = None

    def set_face_params(
        self,
        eye_open_idle: float = 0.70,
        mouth_open_scale: float = 1.00,
    ) -> None:
        """Override idle eye openness ``[0.20, 1.00]`` and mouth scale ``[0.20, 2.00]``."""
        eye = max(0.20, min(1.00, float(eye_open_idle)))
        mouth = max(0.20, min(2.00, float(mouth_open_scale)))
        with self._face_params_lock:
            self._eye_open_idle = eye
            self._mouth_open_scale = mouth

    def _compute_blink(self, t: float) -> float:
        """Return blink closure factor in [0, 1] (1.0 = fully closed)."""
        if self._blink_start_time is None and t >= self._next_blink_time:
            self._blink_start_time = t
        if self._blink_start_time is None:
            return 0.0
        elapsed = t - self._blink_start_time
        if elapsed >= self._blink_duration:
            self._blink_start_time = None
            self._next_blink_time = t + self._rng.uniform(
                self._blink_min_interval,
                self._blink_max_interval,
            )
            return 0.0
        return math.sin(math.pi * (elapsed / self._blink_duration))

    def _advance_emotion(self, dt: float) -> None:
        if (
            self._emotion_expires_at is not None
            and self._time >= self._emotion_expires_at
        ):
            self._target_emotion = EmotionName.NEUTRAL
            self._target_emotion_intensity = 0.0
            self._emotion_expires_at = None

        target_offsets = evaluate_emotion(
            self._target_emotion,
            intensity=self._target_emotion_intensity,
        )
        all_keys = set(self._current_emotion_offsets) | set(target_offsets)
        if dt <= 0.0:
            for key in all_keys:
                self._current_emotion_offsets.setdefault(key, 0.0)
            return

        alpha = 1.0 - math.exp(-self._emotion_transition_speed * dt)
        for key in all_keys:
            cur = self._current_emotion_offsets.get(key, 0.0)
            tgt = target_offsets.get(key, 0.0)
            self._current_emotion_offsets[key] = cur + (tgt - cur) * alpha

    def _advance_lipsync(self, dt: float) -> None:
        if dt <= 0.0:
            return
        speed = (
            self._lipsync_attack_speed
            if self._target_lipsync > self._smoothed_lipsync
            else self._lipsync_release_speed
        )
        alpha = 1.0 - math.exp(-speed * dt)
        self._smoothed_lipsync += (self._target_lipsync - self._smoothed_lipsync) * alpha
        if abs(self._smoothed_lipsync) < 1e-4 and self._target_lipsync == 0.0:
            self._smoothed_lipsync = 0.0

    def _advance_speech_mouth_duck(self, dt: float) -> None:
        if dt <= 0.0:
            return
        speaking = self._target_lipsync > 0.02 or self._smoothed_lipsync > 0.02
        target = 1.0 if speaking else 0.0
        speed = (
            self._speech_mouth_duck_attack_speed
            if target > self._speech_mouth_duck
            else self._speech_mouth_duck_release_speed
        )
        alpha = 1.0 - math.exp(-speed * dt)
        self._speech_mouth_duck += (target - self._speech_mouth_duck) * alpha
        if target == 0.0 and self._speech_mouth_duck < 1e-4:
            self._speech_mouth_duck = 0.0
        elif target == 1.0 and (1.0 - self._speech_mouth_duck) < 1e-4:
            self._speech_mouth_duck = 1.0

        with self._emotion_durations_lock:
            hold_sec = self._surprised_mouth_hold_sec
        if self._target_emotion == EmotionName.SURPRISED and hold_sec > 0.0:
            in_hold = (self._time - self._emotion_started_at) < hold_sec
            eff_target = 0.0 if in_hold else self._speech_mouth_duck
            eff_speed = (
                self._effective_duck_hold_attack_speed
                if eff_target < self._effective_mouth_duck
                else self._effective_duck_blend_speed
            )
            eff_alpha = 1.0 - math.exp(-eff_speed * dt)
            self._effective_mouth_duck += (eff_target - self._effective_mouth_duck) * eff_alpha
            if eff_target == 0.0 and self._effective_mouth_duck < 1e-4:
                self._effective_mouth_duck = 0.0
            elif eff_target == 1.0 and (1.0 - self._effective_mouth_duck) < 1e-4:
                self._effective_mouth_duck = 1.0
        else:
            self._effective_mouth_duck = self._speech_mouth_duck

    def tick(self, dt: float | None = None, *, now: float | None = None) -> dict[str, float]:
        """Advance all four layers and return the composed parameter frame."""
        if dt is not None:
            step = max(0.0, float(dt))
            self._time += step
        elif now is not None:
            step = 0.0 if self._last_now is None else max(0.0, float(now) - self._last_now)
            self._last_now = float(now)
            self._time += step
        else:
            step = 1.0 / self.fps
            self._time += step

        t = self._time
        frame = dict(DEFAULT_BASE_VALUES)

        # L0: Idle breathing & gaze drift (blink applied after L1/L2 eye openness).
        blink_amount = 0.0
        if self.idle_enabled:
            frame["FacePositionY"] += 0.28 * math.sin(2.0 * math.pi * 0.24 * t)
            frame["FaceAngleY"] += 1.2 * math.sin(2.0 * math.pi * 0.24 * t - 0.5)
            frame["FaceAngleZ"] += 1.6 * math.sin(2.0 * math.pi * 0.13 * t)
            frame["BodyAngleX"] += 1.4 * math.sin(2.0 * math.pi * 0.11 * t + 0.3)
            frame["BodyAngleY"] += 0.9 * math.sin(2.0 * math.pi * 0.24 * t - 0.7)
            frame["BodyAngleZ"] += 1.8 * math.sin(2.0 * math.pi * 0.13 * t - 0.25)

            gaze_x = _calm_gaze_plateau(
                t,
                period=10.0,
                phase=0.05,
                amplitude=0.035,
                glide_fraction=0.14,
            )
            gaze_y = _calm_gaze_plateau(
                t,
                period=13.0,
                phase=0.30,
                amplitude=0.022,
                glide_fraction=0.14,
            )
            frame["EyeLeftX"] += gaze_x
            frame["EyeRightX"] += gaze_x
            frame["EyeLeftY"] += gaze_y
            frame["EyeRightY"] += gaze_y
            blink_amount = self._compute_blink(t)

        # L1: Emotion offsets (track MouthOpen separately so speaking can duck static floors).
        self._advance_emotion(step)
        emotion_mouth_open = self._current_emotion_offsets.get("MouthOpen", 0.0)
        for param_id, offset in self._current_emotion_offsets.items():
            frame[param_id] = frame.get(param_id, 0.0) + offset

        # L1b: Attention gaze (danmaku position / mic forward focus).
        attn_keys = set(self._current_attention_offsets) | set(self._target_attention_offsets)
        if attn_keys:
            alpha = 1.0 - math.exp(-self._attention_transition_speed * step) if step > 0 else 0.0
            for key in list(attn_keys):
                cur = self._current_attention_offsets.get(key, 0.0)
                tgt = self._target_attention_offsets.get(key, 0.0)
                nxt = cur + (tgt - cur) * alpha
                if abs(nxt) < 1e-4 and tgt == 0.0:
                    self._current_attention_offsets.pop(key, None)
                    continue
                self._current_attention_offsets[key] = nxt
                frame[key] = frame.get(key, 0.0) + nxt

        # L1c: Subtle thinking micro-action during LLM wait.
        if self._thinking_habit_name is not None:
            th_elapsed = t - self._thinking_habit_start
            if th_elapsed >= self._thinking_habit_duration:
                self._thinking_habit_name = None
            else:
                for param_id, delta in _evaluate_thinking_habit(
                    self._thinking_habit_name,
                    th_elapsed,
                    self._thinking_habit_duration,
                ).items():
                    frame[param_id] = frame.get(param_id, 0.0) + delta

        # L2: Transient procedural gesture primitives (held poses persist at steady state).
        still_active: list[_ActiveGesture] = []
        cheek_puff_closure = 0.0
        for gesture in self._gestures:
            elapsed = t - gesture.start_time
            if gesture.hold:
                sample_elapsed = min(elapsed, gesture.duration * 0.5)
                offsets = evaluate_action(
                    gesture.action,
                    elapsed=sample_elapsed,
                    duration=gesture.duration,
                    intensity=gesture.intensity,
                    repeat=1,
                )
                still_active.append(gesture)
            else:
                if elapsed >= gesture.duration:
                    continue
                offsets = evaluate_action(
                    gesture.action,
                    elapsed=elapsed,
                    duration=gesture.duration,
                    intensity=gesture.intensity,
                    repeat=gesture.repeat,
                )
                still_active.append(gesture)
            for param_id, delta in offsets.items():
                frame[param_id] = frame.get(param_id, 0.0) + delta
            if gesture.action is ActionName.CHEEK_PUFF and gesture.intensity > 0.0:
                closure_elapsed = (
                    min(elapsed, gesture.duration * 0.5) if gesture.hold else elapsed
                )
                cheek_puff_closure = max(
                    cheek_puff_closure,
                    cheek_puff_mouth_closure(closure_elapsed, gesture.duration),
                )
        self._gestures = still_active
        self._cheek_puff_closure = cheek_puff_closure

        with self._face_params_lock:
            eye_open_idle = self._eye_open_idle
            mouth_open_scale = self._mouth_open_scale

        eye_shift = eye_open_idle - DEFAULT_BASE_VALUES["EyeOpenLeft"]
        if eye_shift != 0.0:
            frame["EyeOpenLeft"] = max(0.0, min(1.0, frame["EyeOpenLeft"] + eye_shift))
            frame["EyeOpenRight"] = max(0.0, min(1.0, frame["EyeOpenRight"] + eye_shift))

        # Apply natural blink closure multiplicatively so smiling/surprised eyes close cleanly.
        if blink_amount > 0.0:
            open_factor = 1.0 - blink_amount
            frame["EyeOpenLeft"] = frame["EyeOpenLeft"] * open_factor
            frame["EyeOpenRight"] = frame["EyeOpenRight"] * open_factor

        # L3a: Lip-sync drives MouthOpen while preserving MouthSmile and L2 actions.
        # Attenuate only the static L1 emotion MouthOpen offset once any surprised
        # mouth-hold window has elapsed so emotions like SURPRISED do not pin the mouth.
        self._advance_lipsync(step)
        self._advance_speech_mouth_duck(step)
        if emotion_mouth_open > 0.0 and self._effective_mouth_duck > 0.0:
            frame["MouthOpen"] = max(
                0.0,
                frame.get("MouthOpen", 0.0)
                - emotion_mouth_open * self._effective_mouth_duck,
            )
        if self._smoothed_lipsync > 0.0:
            frame["MouthOpen"] = max(frame.get("MouthOpen", 0.0), self._smoothed_lipsync)

        # Cheek-puff closure: an active cheek_puff smoothly closes the mouth even
        # while lip-sync or another open-mouth gesture is driving it.
        if cheek_puff_closure > 0.0:
            keep = 1.0 - cheek_puff_closure
            frame["MouthOpen"] = frame.get("MouthOpen", 0.0) * keep
            if "JawOpen" in frame:
                frame["JawOpen"] = frame["JawOpen"] * keep

        # Per-persona mouth opening scale (after lip-sync & cheek-puff attenuation).
        if mouth_open_scale != 1.0:
            frame["MouthOpen"] = frame.get("MouthOpen", 0.0) * mouth_open_scale
            if "JawOpen" in frame:
                frame["JawOpen"] = max(0.0, min(1.0, frame["JawOpen"] * mouth_open_scale))

        # Clamp core parameters before L3b raw overrides.
        for param_id in list(frame):
            frame[param_id] = clamp_parameter(param_id, frame[param_id])

        # L3b: Timed arbitrary parameter overrides (including custom VTS parameters).
        expired_keys: list[str] = []
        for param_id, override in self._overrides.items():
            val, expired = override.evaluate(t)
            if expired:
                expired_keys.append(param_id)
                continue
            frame[param_id] = clamp_parameter(param_id, val)
        for param_id in expired_keys:
            self._overrides.pop(param_id, None)

        self._last_frame = frame
        return dict(frame)

    def get_current_frame(self) -> dict[str, float]:
        """Return a shallow copy of the most recently evaluated parameter frame."""
        return dict(self._last_frame)

    def to_parameter_values(
        self,
        frame: dict[str, float] | None = None,
        *,
        weight: float = 1.0,
    ) -> list[VTSParameterValue]:
        """Convert a frame dict to ``list[VTSParameterValue]`` for VTS injection."""
        source = self._last_frame if frame is None else frame
        w = max(0.0, min(1.0, float(weight)))
        return [
            VTSParameterValue(id=param_id, value=float(value), weight=w)
            for param_id, value in source.items()
        ]


def _fallback_parameter_specs(
    profile: VTSTrackingProfile = "ios",
) -> list[VTSParameterSpec]:
    specs = [
        VTSParameterSpec(
            name=name,
            min=lo,
            max=hi,
            default_value=DEFAULT_BASE_VALUES.get(name, 0.0),
            value=DEFAULT_BASE_VALUES.get(name, 0.0),
            added=False,
        )
        for name, (lo, hi) in PARAMETER_BOUNDS.items()
    ]
    if profile == "vbridger":
        existing = {spec.name for spec in specs}
        for spec in VBRIDGER_CUSTOM_PARAMETER_SPECS:
            if spec.name not in existing:
                specs.append(spec.model_copy(deep=True))
    return specs


class VTSController:
    """High-level controller coupling ``MotionMixer`` with an optional ``VTSClient``.

    Works seamlessly in both live VTS mode and offline local-preview mode
    (``client=None`` or disconnected), emitting every frame to ``on_frame`` and
    retaining ``get_current_frame()`` for the desktop Mini Avatar Mirror.
    """

    def __init__(
        self,
        client: VTSClient | None = None,
        config: VTSConfig | None = None,
        *,
        fps: float = 60.0,
        inject_mode: str | None = None,
        tracking_profile: VTSTrackingProfile | None = None,
        vbridger_auto_create_missing: bool | None = None,
        mixer: MotionMixer | None = None,
        on_frame: Callable[[dict[str, float]], object] | None = None,
        on_connection_change: Callable[[bool], object] | None = None,
        on_inject_error: Callable[[str | None], object] | None = None,
        inject_timeout: float = 0.8,
        reconnect_min_delay: float = 1.0,
        reconnect_max_delay: float = 15.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive.")
        self.client = client
        self.config = config
        self.fps = float(fps)
        resolved_mode = (
            inject_mode
            if inject_mode is not None
            else str(getattr(config, "inject_mode", "set"))
        )
        if resolved_mode not in ("set", "add"):
            raise ValueError(f"Unsupported inject_mode '{resolved_mode}'; expected 'set' or 'add'.")
        self.inject_mode = resolved_mode
        resolved_profile = validate_tracking_profile(
            tracking_profile
            if tracking_profile is not None
            else str(getattr(config, "tracking_profile", "ios"))
        )
        resolved_auto_create = (
            bool(vbridger_auto_create_missing)
            if vbridger_auto_create_missing is not None
            else bool(getattr(config, "vbridger_auto_create_missing", True))
        )
        self._profile_adapter = VTSProfileAdapter(
            profile=resolved_profile,
            auto_create_missing=resolved_auto_create,
        )
        self.mixer = mixer if mixer is not None else MotionMixer(fps=self.fps)
        self._on_frame = on_frame
        self._on_connection_change = on_connection_change
        self._on_inject_error = on_inject_error
        self._last_inject_error: str | None = None
        self.inject_timeout = max(0.05, float(inject_timeout))
        self._reconnect_min_delay = max(0.05, float(reconnect_min_delay))
        self._reconnect_max_delay = max(self._reconnect_min_delay, float(reconnect_max_delay))

        self._loop_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._profile_sync_task: asyncio.Task[None] | None = None
        self._profile_sync_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._was_connected: bool = self.is_vts_ready
        self._last_inject_ok: bool = True
        self._cached_parameters: list[VTSParameterSpec] = []
        self._cached_hotkeys: list[VTSHotkeyInfo] = []
        self._cached_expressions: list[VTSExpressionInfo] = []
        self._last_emitted_frame: dict[str, float] = self._translate_frame(
            self.mixer.get_current_frame()
        )

    @property
    def tracking_profile(self) -> VTSTrackingProfile:
        """Active VTS tracking output profile (``'ios'`` or ``'vbridger'``)."""
        return self._profile_adapter.profile

    def _translate_frame(
        self,
        raw_frame: dict[str, float],
        *,
        for_live_injection: bool = False,
    ) -> dict[str, float]:
        raw_lip = self.mixer.lipsync_level * (1.0 - self.mixer.cheek_puff_closure)
        scaled_lip = max(0.0, min(1.0, raw_lip * self.mixer.mouth_open_scale))
        return self._profile_adapter.translate_frame(
            raw_frame,
            lip_level=scaled_lip,
            raw_voice_volume=raw_lip,
            emotion=self.mixer.active_emotion,
            emotion_intensity=self.mixer.emotion_intensity,
            elapsed_t=self.mixer.current_time,
            override_keys=set(self.mixer.active_override_keys),
            for_live_injection=for_live_injection,
            speech_mouth_duck=self.mixer.speech_mouth_duck,
        )

    def _schedule_profile_sync(self, *, cancel_existing: bool = False) -> None:
        """Schedule a non-blocking, deduplicated VBridger parameter discovery task."""
        if self._stop_event.is_set() or not self.is_vts_ready:
            return
        if not self._profile_adapter.can_attempt_sync():
            return
        if self._profile_sync_task is not None and not self._profile_sync_task.done():
            if not cancel_existing:
                return
            self._profile_sync_task.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._profile_sync_task = loop.create_task(
            self.sync_tracking_profile(),
            name="vts-profile-sync",
        )

    def set_tracking_profile(self, profile: VTSTrackingProfile) -> None:
        """Hot-switch the tracking output profile at runtime."""
        changed = self._profile_adapter.set_profile(profile)
        self._last_emitted_frame = self._translate_frame(self.mixer.get_current_frame())
        if changed:
            logger.info("Switched VTS tracking profile to '%s'.", self._profile_adapter.profile)
        if changed and self.is_vts_ready:
            self._schedule_profile_sync(cancel_existing=True)

    async def sync_tracking_profile(self) -> None:
        """Discover VTS parameters and (in ``vbridger`` mode) create missing ones safely."""
        async with self._profile_sync_lock:
            if not self.is_vts_ready or self.client is None:
                return
            if self._profile_adapter.is_synced:
                return
            discovered = await self._profile_adapter.sync_with_client(self.client)
            if discovered is not None:
                self._cached_parameters = list(discovered.specs)

    async def discover_parameters(self) -> list[VTSParameterSpec]:
        """Run profile-safe discovery (vbridger may create VB params; ios stays read-only)."""
        await self.sync_tracking_profile()
        if self.is_vts_ready and self.client is not None:
            return await self.list_parameters(include_custom=True)
        return list(self._cached_parameters)

    def set_on_connection_change(
        self,
        callback: Callable[[bool], object] | None,
    ) -> None:
        """Register or clear the callback invoked on VTS connection state transitions."""
        self._on_connection_change = callback

    def set_on_inject_error(
        self,
        callback: Callable[[str | None], object] | None,
    ) -> None:
        """Register or clear the callback invoked when VTS injection fails or recovers."""
        self._on_inject_error = callback

    @property
    def last_inject_error(self) -> str | None:
        """Most recent VTS parameter injection error message, or ``None`` when healthy."""
        return self._last_inject_error

    def _notify_inject_error(self, message: str | None) -> None:
        self._last_inject_error = message
        if self._on_inject_error is None:
            return
        try:
            self._on_inject_error(message)
        except Exception as exc:
            logger.warning("on_inject_error callback raised an error: %s", exc)

    def _notify_connection_change(self, connected: bool) -> None:
        if self._on_connection_change is None:
            return
        try:
            self._on_connection_change(connected)
        except Exception as exc:
            logger.warning("on_connection_change callback raised an error: %s", exc)

    @property
    def is_running(self) -> bool:
        """Whether the background animation tick loop is active."""
        return self._loop_task is not None and not self._loop_task.done()

    @property
    def is_vts_ready(self) -> bool:
        """Whether an attached VTSClient is connected and authenticated."""
        return (
            self.client is not None
            and self.client.is_connected
            and self.client.is_authenticated
        )

    async def __aenter__(self) -> VTSController:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start the background animation loop (idempotent)."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._loop_task = asyncio.create_task(self._tick_loop(), name="vts-motion-loop")
        logger.info("Started VTSController loop at %.1f Hz (mode=%s).", self.fps, self.inject_mode)

    async def stop(self) -> None:
        """Stop the background animation and reconnect loops cleanly."""
        self._stop_event.set()
        sync_task = self._profile_sync_task
        self._profile_sync_task = None
        if sync_task is not None:
            sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sync_task
        reconnect_task = self._reconnect_task
        self._reconnect_task = None
        if reconnect_task is not None:
            reconnect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reconnect_task
        task = self._loop_task
        self._loop_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        logger.info("Stopped VTSController loop.")

    def _maybe_schedule_reconnect(self) -> None:
        if self._stop_event.is_set() or self.client is None:
            return
        if not bool(getattr(self.client, "auto_reconnect", False)):
            return
        if self.client.is_connected or bool(getattr(self.client, "is_connecting", False)):
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(
            self._reconnect_loop(),
            name="vts-reconnect-loop",
        )

    async def _reconnect_loop(self) -> None:
        delay = self._reconnect_min_delay
        while not self._stop_event.is_set() and self.client is not None:
            if self.is_vts_ready:
                return
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                raise
            if self._stop_event.is_set() or self.client is None or self.is_vts_ready:
                return
            if self.client.is_connected or bool(
                getattr(self.client, "is_connecting", False)
            ):
                return
            try:
                await self.client.connect(
                    auto_authenticate=True,
                    open_timeout=2.0,
                    auth_timeout=30.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("VTS reconnect attempt failed (%s); retrying in %.1fs.", exc, delay)
                delay = min(self._reconnect_max_delay, delay * 2.0)
                continue

            if self.is_vts_ready:
                logger.info("Reconnected to VTube Studio.")
                self._last_inject_ok = True
                self._profile_adapter.reset_sync_state()
                if self.tracking_profile == "vbridger":
                    self._schedule_profile_sync()
                if not self._was_connected:
                    self._was_connected = True
                    self._notify_connection_change(True)
                return

    async def _tick_loop(self) -> None:
        interval = 1.0 / self.fps
        last_tick = time.monotonic()
        next_deadline = last_tick
        last_loop_err_log = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(0.0, now - last_tick)
            last_tick = now

            try:
                raw_frame = self.mixer.tick(dt=dt)
                ready = self.is_vts_ready
                if ready != self._was_connected:
                    self._was_connected = ready
                    if not ready:
                        self._profile_adapter.reset_sync_state()
                        self._notify_inject_error(None)
                        logger.warning("VTube Studio connection lost; switching to local preview.")
                    else:
                        logger.info("VTube Studio connection ready.")
                        self._last_inject_ok = True
                        self._notify_inject_error(None)
                        self._profile_adapter.reset_sync_state()
                        if self.tracking_profile == "vbridger":
                            self._schedule_profile_sync()
                    self._notify_connection_change(ready)

                if (
                    ready
                    and self.client is not None
                    and self.tracking_profile == "vbridger"
                    and self._profile_adapter.can_attempt_sync(now)
                ):
                    self._schedule_profile_sync()

                frame = self._translate_frame(raw_frame, for_live_injection=ready)
                self._last_emitted_frame = frame
                if self._on_frame is not None:
                    try:
                        self._on_frame(dict(frame))
                    except Exception as exc:
                        logger.warning("on_frame callback raised an error: %s", exc)

                if ready and self.client is not None:
                    try:
                        await self.client.inject_parameters(
                            self.mixer.to_parameter_values(frame),
                            face_found=True,
                            mode=self.inject_mode,
                            timeout=self.inject_timeout,
                        )
                        if not self._last_inject_ok:
                            logger.info("VTS parameter injection recovered.")
                            self._last_inject_ok = True
                            self._notify_inject_error(None)
                    except Exception as exc:
                        if self._profile_adapter.handle_inject_error(
                            exc, frame_ids=set(frame.keys())
                        ):
                            safe_frame = self._translate_frame(
                                raw_frame, for_live_injection=True
                            )
                            self._last_emitted_frame = safe_frame
                            try:
                                await self.client.inject_parameters(
                                    self.mixer.to_parameter_values(safe_frame),
                                    face_found=True,
                                    mode=self.inject_mode,
                                    timeout=self.inject_timeout,
                                )
                                if not self._last_inject_ok:
                                    self._last_inject_ok = True
                                    self._notify_inject_error(None)
                            except Exception as retry_exc:
                                if self._last_inject_ok:
                                    logger.warning(
                                        "VTS fallback parameter injection failed (%s); "
                                        "suppressing repeated warnings.",
                                        retry_exc,
                                    )
                                    self._last_inject_ok = False
                                    self._notify_inject_error(str(retry_exc))
                        elif self._last_inject_ok:
                            logger.warning(
                                "VTS parameter injection failed (%s); "
                                "suppressing repeated warnings.",
                                exc,
                            )
                            self._last_inject_ok = False
                            self._notify_inject_error(str(exc))
                        if not self.is_vts_ready and self._was_connected:
                            self._was_connected = False
                            self._profile_adapter.reset_sync_state()
                            self._notify_inject_error(None)
                            self._notify_connection_change(False)
                            self._maybe_schedule_reconnect()
                elif self.client is not None and not ready:
                    self._maybe_schedule_reconnect()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if now - last_loop_err_log >= 5.0:
                    last_loop_err_log = now
                    logger.exception("Unexpected error in VTSController tick loop: %s", exc)

            next_deadline += interval
            sleep_for = next_deadline - time.monotonic()
            if sleep_for > 0.0:
                await asyncio.sleep(sleep_for)
            else:
                # Reset deadline if the loop fell significantly behind.
                next_deadline = time.monotonic()
                await asyncio.sleep(0)

    def get_current_frame(self) -> dict[str, float]:
        """Return the latest translated 60Hz frame dict for local preview mirrors."""
        return self._translate_frame(self.mixer.get_current_frame())

    def set_lipsync_level_sync(self, rms: float) -> None:
        """Synchronous convenience wrapper for audio callback threads."""
        self.mixer.set_lipsync_level(rms)

    async def set_lipsync_level(self, rms: float) -> dict[str, Any]:
        """Update the L3 lip-sync RMS level."""
        self.mixer.set_lipsync_level(rms)
        return {"ok": True, "target_rms": max(0.0, min(1.0, float(rms)))}

    async def set_emotion(
        self,
        emotion: EmotionName | str,
        intensity: float = 0.8,
        duration: float | None = None,
    ) -> dict[str, Any]:
        """Set the active L1 facial emotion."""
        canonical = _coerce_emotion(emotion)
        self.mixer.set_emotion(canonical, intensity=intensity, duration=duration)
        if canonical == EmotionName.NEUTRAL:
            resolved_duration: float | None = None
        elif duration is None:
            resolved_duration = self.mixer.get_emotion_duration(canonical)
        else:
            resolved_duration = float(duration)
        return {
            "ok": True,
            "emotion": canonical.value,
            "intensity": self.mixer.emotion_intensity,
            "duration": resolved_duration,
        }

    async def perform_action(
        self,
        action: ActionName | str,
        intensity: float = 0.7,
        duration: float | None = None,
        repeat: int = 1,
        hold: bool = False,
        clear_previous: bool = False,
    ) -> dict[str, Any]:
        """Trigger an L2 procedural gesture (optionally held or replacing old ones)."""
        canonical = _coerce_action(action)
        self.mixer.perform_action(
            canonical,
            intensity=intensity,
            duration=duration,
            repeat=repeat,
            hold=hold,
            clear_previous=clear_previous,
        )
        resolved_duration = (
            RECOMMENDED_ACTION_DURATIONS[canonical] if duration is None else float(duration)
        )
        return {
            "ok": True,
            "action": canonical.value,
            "intensity": max(0.0, min(1.0, float(intensity))),
            "duration": resolved_duration,
            "repeat": int(repeat),
        }

    async def set_parameters(
        self,
        params: dict[str, float],
        duration: float = 0.4,
        hold: float = 3.0,
        ease: str = "ease_in_out",
    ) -> dict[str, Any]:
        """Smoothly tween arbitrary VTS parameters and hold before expiring."""
        self.mixer.set_parameters(params, duration=duration, hold=hold, ease=ease)
        return {
            "ok": True,
            "parameters": dict(params),
            "duration": float(duration),
            "hold": float(hold),
            "ease": ease,
        }

    async def list_parameters(self, include_custom: bool = True) -> list[VTSParameterSpec]:
        """Return available VTS input parameters (live or fallback in offline mode)."""
        if self.is_vts_ready and self.client is not None:
            specs = await self.client.list_input_parameters()
            self._cached_parameters = specs
        elif not self._cached_parameters:
            self._cached_parameters = _fallback_parameter_specs(self.tracking_profile)

        if include_custom:
            return list(self._cached_parameters)
        return [spec for spec in self._cached_parameters if not spec.added]

    async def trigger_hotkey(self, hotkey_id_or_name: str) -> dict[str, Any]:
        """Trigger a VTS hotkey resolved by ID or name."""
        if not self.is_vts_ready or self.client is None:
            return {
                "ok": False,
                "offline": True,
                "hotkey": hotkey_id_or_name,
                "reason": "VTube Studio is not connected.",
            }
        data = await self.client.trigger_hotkey(hotkey_id_or_name)
        return {
            "ok": True,
            "hotkey_id": data.get("hotkeyID", hotkey_id_or_name),
        }

    async def activate_expression(
        self,
        expression_file: str,
        active: bool = True,
    ) -> dict[str, Any]:
        """Activate or deactivate a ``.exp3.json`` expression file on VTS."""
        if not self.is_vts_ready or self.client is None:
            return {
                "ok": False,
                "offline": True,
                "expression_file": expression_file,
                "active": bool(active),
                "reason": "VTube Studio is not connected.",
            }
        await self.client.activate_expression(expression_file, active=active)
        return {
            "ok": True,
            "expression_file": expression_file,
            "active": bool(active),
        }

    async def move_model(
        self,
        x: float | None = None,
        y: float | None = None,
        rotation: float | None = None,
        size: float | None = None,
        duration: float = 0.5,
        relative: bool = True,
    ) -> dict[str, Any]:
        """Move, rotate, or resize the active VTS model."""
        if not self.is_vts_ready or self.client is None:
            return {
                "ok": False,
                "offline": True,
                "reason": "VTube Studio is not connected.",
            }
        await self.client.move_model(
            x=x,
            y=y,
            rotation=rotation,
            size=size,
            duration=duration,
            relative=relative,
        )
        return {
            "ok": True,
            "x": x,
            "y": y,
            "rotation": rotation,
            "size": size,
            "duration": float(duration),
            "relative": bool(relative),
        }

    async def get_state(self) -> VTSStateSnapshot:
        """Build a live ``VTSStateSnapshot`` merging VTS metadata and mixer state."""
        connected = self.client.is_connected if self.client is not None else False
        authenticated = self.client.is_authenticated if self.client is not None else False
        model_loaded = False
        model_id: str | None = None
        model_name: str | None = None
        available_parameters = list(self._cached_parameters)
        hotkeys = list(self._cached_hotkeys)
        expressions = list(self._cached_expressions)

        if self.is_vts_ready and self.client is not None:
            try:
                model_data = await self.client.get_current_model()
                model_loaded = bool(model_data.get("modelLoaded", False))
                model_id = model_data.get("modelID") or None
                model_name = model_data.get("modelName") or None
            except Exception as exc:
                logger.warning("Failed to query current VTS model: %s", exc)

            try:
                available_parameters = await self.client.list_input_parameters()
                self._cached_parameters = available_parameters
            except Exception as exc:
                logger.warning("Failed to query VTS input parameters: %s", exc)

            try:
                hotkeys = await self.client.list_hotkeys()
                self._cached_hotkeys = hotkeys
            except Exception as exc:
                logger.warning("Failed to query VTS hotkeys: %s", exc)

            try:
                expressions = await self.client.list_expressions()
                self._cached_expressions = expressions
            except Exception as exc:
                logger.warning("Failed to query VTS expressions: %s", exc)

        return VTSStateSnapshot(
            connected=connected,
            authenticated=authenticated,
            model_loaded=model_loaded,
            model_id=model_id,
            model_name=model_name,
            available_parameters=available_parameters,
            hotkeys=hotkeys,
            expressions=expressions,
            active_emotion=self.mixer.active_emotion,
            emotion_intensity=self.mixer.emotion_intensity,
            emotion_remaining_sec=self.mixer.emotion_remaining_sec,
            active_actions=self.mixer.active_actions,
            active_action_details=[
                VTSActiveActionState(
                    action=ActionName(item["action"]),
                    remaining_sec=(
                        None
                        if item["remaining_sec"] is None
                        else float(item["remaining_sec"])
                    ),
                    intensity=float(item["intensity"]),
                    hold=bool(item["hold"]),
                )
                for item in self.mixer.active_action_details()
            ],
            active_overrides=self.mixer.active_override_keys,
            tracking_profile=self.tracking_profile,
        )


    def set_attention_gaze(self, position: str | None) -> None:
        """Smoothly shift head/eye attention toward a 3x3 danmaku zone or ``'front'``."""
        self.mixer.set_attention_gaze(position)

    def clear_attention_gaze(self) -> None:
        """Smoothly return attention gaze back to neutral."""
        self.mixer.clear_attention_gaze()

    def trigger_thinking_habit(self, habit_name: str | None, *, duration: float = 1.35) -> None:
        """Play a subtle thinking micro-action (safe no-op when disconnected)."""
        self.mixer.trigger_thinking_habit(habit_name, duration=duration)

    def clear_thinking_habit(self) -> None:
        """Cancel any active thinking micro-action immediately."""
        self.mixer.clear_thinking_habit()

    def set_face_params(
        self,
        eye_open_idle: float = 0.70,
        mouth_open_scale: float = 1.00,
    ) -> None:
        """Apply per-persona idle eye openness and mouth opening scale overrides."""
        self.mixer.set_face_params(
            eye_open_idle=eye_open_idle,
            mouth_open_scale=mouth_open_scale,
        )

    def set_emotion_durations(
        self,
        durations: EmotionDurationsConfig | Mapping[EmotionName | str, float] | None,
    ) -> None:
        """Apply per-persona default auto-return durations for non-neutral emotions."""
        self.mixer.set_emotion_durations(durations)


__all__ = [
    "DANMAKU_POSITION_GAZE",
    "THINKING_HABIT_LABELS",
    "MotionMixer",
    "VTSController",
    "pick_thinking_habit",
]
