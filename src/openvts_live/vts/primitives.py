"""Pure mathematical evaluators for VTube Studio emotions and procedural gestures.

Every function in this module is stateless and deterministic given its inputs,
making the L1 emotion layer and L2 gesture layer easy to inspect and unit-test.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from openvts_live.models.vts import ActionName, EmotionName

# Standard VTube Studio tracking input parameter bounds: (min, max).
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "FaceAngleX": (-30.0, 30.0),
    "FaceAngleY": (-30.0, 30.0),
    "FaceAngleZ": (-30.0, 30.0),
    "FacePositionX": (-10.0, 10.0),
    "FacePositionY": (-10.0, 10.0),
    "FacePositionZ": (-10.0, 10.0),
    "BodyAngleX": (-30.0, 30.0),
    "BodyAngleY": (-30.0, 30.0),
    "BodyAngleZ": (-30.0, 30.0),
    "MouthSmile": (-1.0, 1.0),
    "MouthOpen": (0.0, 1.0),
    "EyeOpenLeft": (0.0, 1.0),
    "EyeOpenRight": (0.0, 1.0),
    "EyeLeftX": (-1.0, 1.0),
    "EyeLeftY": (-1.0, 1.0),
    "EyeRightX": (-1.0, 1.0),
    "EyeRightY": (-1.0, 1.0),
    "Brows": (0.0, 1.0),
    "CheekPuff": (0.0, 1.0),
    "VoiceVolume": (0.0, 1.0),
    "VoiceVolumePlusMouthOpen": (0.0, 1.0),
    "VoiceFrequencyPlusMouthSmile": (0.0, 1.0),
}

# Neutral baseline values for all standard driven parameters.
DEFAULT_BASE_VALUES: dict[str, float] = {
    "FaceAngleX": 0.0,
    "FaceAngleY": 0.0,
    "FaceAngleZ": 0.0,
    "FacePositionX": 0.0,
    "FacePositionY": 0.0,
    "FacePositionZ": 0.0,
    "BodyAngleX": 0.0,
    "BodyAngleY": 0.0,
    "BodyAngleZ": 0.0,
    "MouthSmile": 0.0,
    "MouthOpen": 0.0,
    "EyeOpenLeft": 0.70,
    "EyeOpenRight": 0.70,
    "EyeLeftX": 0.0,
    "EyeLeftY": 0.0,
    "EyeRightX": 0.0,
    "EyeRightY": 0.0,
    "Brows": 0.5,
    "CheekPuff": 0.0,
}

# L1 emotion offsets relative to DEFAULT_BASE_VALUES at intensity = 1.0.
EMOTION_OFFSETS: dict[EmotionName, dict[str, float]] = {
    EmotionName.NEUTRAL: {},
    EmotionName.SMILE: {
        "MouthSmile": 0.85,
        "EyeOpenLeft": -0.15,
        "EyeOpenRight": -0.15,
        "Brows": 0.12,
        "FaceAngleZ": 3.0,
        "BodyAngleZ": 1.8,
    },
    EmotionName.HAPPY: {
        "MouthSmile": 1.0,
        "EyeOpenLeft": -0.35,
        "EyeOpenRight": -0.35,
        "Brows": 0.25,
        "FaceAngleZ": 5.0,
        "FaceAngleY": 3.0,
        "FacePositionY": 0.4,
        "BodyAngleZ": 3.2,
        "BodyAngleY": 2.4,
    },
    EmotionName.SAD: {
        "Brows": -0.35,
        "EyeOpenLeft": -0.32,
        "EyeOpenRight": -0.32,
        "FaceAngleY": -8.0,
        "FaceAngleZ": -6.0,
        "EyeLeftY": -0.35,
        "EyeRightY": -0.35,
        "FacePositionY": -0.3,
        "BodyAngleY": -4.0,
        "BodyAngleZ": -2.5,
    },
    EmotionName.ANGRY: {
        "Brows": -0.45,
        "EyeOpenLeft": -0.18,
        "EyeOpenRight": -0.18,
        "FaceAngleY": -5.0,
        "FaceAngleX": 2.0,
        "CheekPuff": 0.25,
        "FacePositionZ": 0.4,
        "BodyAngleY": -2.8,
        "BodyAngleX": 2.5,
    },
    EmotionName.SURPRISED: {
        "Brows": 0.45,
        "MouthOpen": 0.55,
        "EyeOpenLeft": 0.15,
        "EyeOpenRight": 0.15,
        "FaceAngleY": 4.0,
        "FacePositionY": 0.6,
        "BodyAngleY": 3.5,
    },
    EmotionName.SHY: {
        "MouthSmile": 0.45,
        "EyeOpenLeft": -0.20,
        "EyeOpenRight": -0.20,
        "Brows": -0.10,
        "FaceAngleX": -10.0,
        "FaceAngleY": -6.0,
        "FaceAngleZ": 8.0,
        "BodyAngleX": -6.5,
        "BodyAngleZ": 4.2,
        "BodyAngleY": -2.5,
        "EyeLeftX": -0.55,
        "EyeRightX": -0.55,
        "EyeLeftY": -0.25,
        "EyeRightY": -0.25,
    },
    EmotionName.THINKING: {
        "MouthSmile": 0.10,
        "Brows": 0.15,
        "EyeOpenLeft": -0.10,
        "EyeOpenRight": -0.10,
        "FaceAngleX": 8.0,
        "FaceAngleY": 7.0,
        "FaceAngleZ": -9.0,
        "BodyAngleX": 4.8,
        "BodyAngleZ": -4.0,
        "BodyAngleY": 2.0,
        "EyeLeftX": 0.50,
        "EyeRightX": 0.50,
        "EyeLeftY": 0.55,
        "EyeRightY": 0.55,
    },
}


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def ease_linear(t: float) -> float:
    """Linear easing on [0, 1]."""
    return _clamp01(t)


def ease_in(t: float) -> float:
    """Cubic ease-in on [0, 1]."""
    u = _clamp01(t)
    return u * u * u


def ease_out(t: float) -> float:
    """Cubic ease-out on [0, 1]."""
    u = 1.0 - _clamp01(t)
    return 1.0 - u * u * u


def ease_in_out(t: float) -> float:
    """Cubic ease-in-out on [0, 1]."""
    u = _clamp01(t)
    if u < 0.5:
        return 4.0 * u * u * u
    p = -2.0 * u + 2.0
    return 1.0 - (p * p * p) / 2.0


def ease_out_back(t: float) -> float:
    """Ease-out with subtle overshoot on [0, 1]."""
    u = _clamp01(t)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((u - 1.0) ** 3) + c1 * ((u - 1.0) ** 2)


EASING_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "linear": ease_linear,
    "ease_in": ease_in,
    "ease_out": ease_out,
    "ease_in_out": ease_in_out,
    "ease_out_back": ease_out_back,
}


def get_easing(name: str) -> Callable[[float], float]:
    """Return an easing function by name, raising ``ValueError`` for unknown names."""
    fn = EASING_FUNCTIONS.get(name)
    if fn is None:
        supported = ", ".join(sorted(EASING_FUNCTIONS))
        raise ValueError(f"Unknown easing '{name}'. Supported: {supported}")
    return fn


def clamp_parameter(param_id: str, value: float) -> float:
    """Clamp known VTS parameters to their canonical ranges."""
    bounds = PARAMETER_BOUNDS.get(param_id)
    if bounds is None:
        return float(value)
    lo, hi = bounds
    return max(lo, min(hi, float(value)))


def clamp_parameters(values: dict[str, float]) -> dict[str, float]:
    """Return a copy of ``values`` with known VTS parameters clamped."""
    return {param_id: clamp_parameter(param_id, val) for param_id, val in values.items()}


def _smooth_envelope(u: float, *, fade_in: float = 0.12, fade_out: float = 0.18) -> float:
    """Return a smooth [0, 1] envelope guaranteed to hit 0 at u=0 and u=1."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if fade_in > 0.0 and u < fade_in:
        return ease_in_out(u / fade_in)
    if fade_out > 0.0 and u > 1.0 - fade_out:
        return ease_in_out((1.0 - u) / fade_out)
    return 1.0


def cheek_puff_mouth_closure(elapsed: float, duration: float) -> float:
    """Return a smooth [0, 1] mouth-closure weight for an active cheek_puff gesture.

    Mirrors the cheek_puff action envelope so the mouth closes cleanly during
    the puff and opens smoothly as the gesture fades out.
    """
    if duration <= 0.0 or elapsed < 0.0 or elapsed >= duration:
        return 0.0
    return _smooth_envelope(elapsed / duration, fade_in=0.12, fade_out=0.20)


def evaluate_emotion(
    emotion: EmotionName | str,
    intensity: float = 1.0,
) -> dict[str, float]:
    """Return scaled baseline parameter offsets for an emotion."""
    canonical = emotion if isinstance(emotion, EmotionName) else EmotionName(emotion)
    amp = _clamp01(float(intensity))
    if amp == 0.0:
        return {}
    offsets = EMOTION_OFFSETS[canonical]
    return {param_id: delta * amp for param_id, delta in offsets.items()}


def evaluate_action(
    action: ActionName | str,
    elapsed: float,
    duration: float,
    intensity: float = 0.7,
    repeat: int = 1,
) -> dict[str, float]:
    """Evaluate a procedural L2 gesture offset dict at ``elapsed`` seconds.

    Returns an empty dict outside ``[0, duration)`` or when ``intensity <= 0``.
    """
    canonical = action if isinstance(action, ActionName) else ActionName(action)
    if duration <= 0.0 or elapsed < 0.0 or elapsed >= duration:
        return {}
    amp = _clamp01(float(intensity))
    if amp == 0.0:
        return {}

    u = elapsed / duration
    repeats = max(1, int(repeat))

    if canonical == ActionName.SWAY_LR:
        env = _smooth_envelope(u, fade_in=0.14, fade_out=0.20)
        phase = 2.0 * math.pi * repeats * u
        wave = math.sin(phase)
        return {
            "FaceAngleZ": 14.0 * amp * env * wave,
            "FaceAngleX": 7.0 * amp * env * math.sin(phase + 0.35),
            "FacePositionX": 1.6 * amp * env * wave,
            "BodyAngleZ": 9.5 * amp * env * wave,
            "BodyAngleX": 7.5 * amp * env * math.sin(phase + 0.45),
        }

    if canonical == ActionName.BOUNCE_UD:
        env = _smooth_envelope(u, fade_in=0.08, fade_out=0.20)
        decay = 1.0 - 0.28 * u
        phase = 2.0 * math.pi * repeats * u
        return {
            "FacePositionY": 2.2 * amp * env * decay * math.sin(phase),
            "FaceAngleY": 9.0 * amp * env * decay * math.sin(phase + 0.25),
            "BodyAngleY": 5.5 * amp * env * decay * math.sin(phase + 0.35),
        }

    if canonical == ActionName.NOD:
        env = _smooth_envelope(u, fade_in=0.08, fade_out=0.14)
        dip = -0.5 * (1.0 - math.cos(2.0 * math.pi * repeats * u))
        return {
            "FaceAngleY": 18.0 * amp * env * dip,
            "FacePositionY": 0.7 * amp * env * dip,
            "BodyAngleY": 6.0 * amp * env * dip,
        }

    if canonical == ActionName.SHAKE_HEAD:
        env = _smooth_envelope(u, fade_in=0.08, fade_out=0.18)
        damping = math.exp(-1.1 * u)
        wave = math.sin(2.0 * math.pi * repeats * u)
        return {
            "FaceAngleX": 22.0 * amp * env * damping * wave,
            "FaceAngleZ": 4.0 * amp * env * damping * wave,
            "BodyAngleX": -5.0 * amp * env * damping * wave,
            "BodyAngleZ": 2.5 * amp * env * damping * wave,
        }

    if canonical == ActionName.TILT_HEAD:
        if u < 0.25:
            k = ease_in_out(u / 0.25)
        elif u <= 0.72:
            k = 1.0
        else:
            k = 1.0 - ease_in_out((u - 0.72) / 0.28)
        return {
            "FaceAngleZ": 16.0 * amp * k,
            "FaceAngleX": -4.0 * amp * k,
            "FaceAngleY": 3.0 * amp * k,
            "BodyAngleZ": 7.0 * amp * k,
            "BodyAngleX": -5.5 * amp * k,
        }

    if canonical == ActionName.SHIVER:
        env = _smooth_envelope(u, fade_in=0.10, fade_out=0.18)
        return {
            "FacePositionX": 0.9 * amp * env * math.sin(2.0 * math.pi * 15.0 * elapsed),
            "FacePositionY": 0.45 * amp * env * math.sin(2.0 * math.pi * 19.0 * elapsed + 1.1),
            "FaceAngleZ": 4.5 * amp * env * math.sin(2.0 * math.pi * 13.0 * elapsed + 0.4),
            "BodyAngleZ": 3.0 * amp * env * math.sin(2.0 * math.pi * 13.0 * elapsed + 0.6),
        }

    if canonical == ActionName.SURPRISE_JUMP:
        rise = ease_out(min(u / 0.14, 1.0))
        decay = math.exp(-3.6 * max(0.0, u - 0.14))
        tail = 1.0 - (u**4)
        k = rise * decay * tail
        return {
            "FacePositionY": 3.2 * amp * k,
            "FaceAngleY": 10.0 * amp * k,
            "BodyAngleY": 7.0 * amp * k,
            "EyeOpenLeft": 0.25 * amp * k,
            "EyeOpenRight": 0.25 * amp * k,
            "Brows": 0.45 * amp * k,
            "MouthOpen": 0.35 * amp * k,
        }

    if canonical == ActionName.TONGUE_OUT:
        env = _smooth_envelope(u, fade_in=0.14, fade_out=0.20)
        phase = 2.0 * math.pi * repeats * u
        wobble = 0.5 + 0.5 * math.sin(phase - math.pi / 2.0)
        return {
            "TongueOut": (0.82 + 0.18 * wobble) * amp * env,
            "JawOpen": (0.45 + 0.10 * math.sin(phase)) * amp * env,
            "MouthOpen": (0.18 + 0.05 * math.sin(phase)) * amp * env,
            "MouthSmile": 0.12 * amp * env,
            "FaceAngleZ": 6.5 * amp * env * math.sin(phase),
            "BodyAngleZ": 4.0 * amp * env * math.sin(phase),
        }

    if canonical == ActionName.POUT:
        env = _smooth_envelope(u, fade_in=0.12, fade_out=0.18)
        phase = 2.0 * math.pi * repeats * u
        pulse = 0.5 - 0.5 * math.cos(phase)
        tilt = math.sin(math.pi * repeats * u)
        return {
            "MouthPucker": (0.65 + 0.30 * pulse) * amp * env,
            "MouthShrug": (0.40 + 0.20 * pulse) * amp * env,
            "CheekPuff": (0.25 + 0.15 * pulse) * amp * env,
            "MouthSmile": -0.25 * amp * env,
            "Brows": -0.18 * amp * env,
            "FaceAngleZ": 5.0 * amp * env * tilt,
            "BodyAngleX": -3.5 * amp * env * tilt,
            "BodyAngleZ": 2.5 * amp * env * tilt,
        }

    if canonical == ActionName.CHEEK_PUFF:
        env = _smooth_envelope(u, fade_in=0.12, fade_out=0.20)
        phase = 2.0 * math.pi * repeats * u
        pulse = 0.5 - 0.5 * math.cos(phase)
        nod = math.sin(math.pi * repeats * u)
        return {
            "CheekPuff": (0.80 + 0.20 * pulse) * amp * env,
            "MouthPucker": (0.18 + 0.04 * pulse) * amp * env,
            "MouthOpen": 0.0,
            "JawOpen": 0.0,
            "MouthFunnel": 0.0,
            "Brows": 0.12 * amp * env,
            "MouthSmile": 0.08 * amp * env,
            "FaceAngleY": 4.0 * amp * env * nod,
            "FacePositionY": 0.5 * amp * env * nod,
            "BodyAngleY": 2.5 * amp * env * nod,
        }

    if canonical == ActionName.SILLY_FACE:
        env = _smooth_envelope(u, fade_in=0.12, fade_out=0.18)
        phase = 2.0 * math.pi * repeats * u
        sway = math.sin(phase)
        wobble = 0.5 + 0.5 * math.sin(phase - math.pi / 2.0)
        return {
            "TongueOut": (0.85 + 0.15 * wobble) * amp * env,
            "MouthX": 0.6 * amp * env * sway,
            "JawOpen": 0.45 * amp * env,
            "EyeSquintLeft": 0.8 * amp * env,
            "EyeOpenLeft": -1.0 * env,
            "MouthOpen": 0.45 * amp * env,
            "MouthSmile": 0.35 * amp * env,
            "FaceAngleZ": 9.0 * amp * env * sway,
            "FaceAngleX": 3.5 * amp * env * math.sin(phase + 0.4),
            "BodyAngleZ": 6.5 * amp * env * sway,
            "BodyAngleX": 4.0 * amp * env * math.sin(phase + 0.4),
        }

    if canonical == ActionName.WINK:
        env = _smooth_envelope(u, fade_in=0.12, fade_out=0.16)
        return {
            "EyeOpenLeft": -1.0 * env,
            "EyeSquintLeft": 0.6 * amp * env,
            "MouthSmile": 0.5 * amp * env,
            "FaceAngleZ": 7.0 * amp * env,
            "BodyAngleZ": 3.5 * amp * env,
            "Brows": 0.08 * amp * env,
        }

    raise ValueError(f"Unsupported action: {canonical!r}")


__all__ = [
    "DEFAULT_BASE_VALUES",
    "EASING_FUNCTIONS",
    "EMOTION_OFFSETS",
    "PARAMETER_BOUNDS",
    "cheek_puff_mouth_closure",
    "clamp_parameter",
    "clamp_parameters",
    "ease_in",
    "ease_in_out",
    "ease_linear",
    "ease_out",
    "ease_out_back",
    "evaluate_action",
    "evaluate_emotion",
    "get_easing",
]
