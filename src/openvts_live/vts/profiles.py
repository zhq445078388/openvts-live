"""Dual VTube Studio tracking output profiles (``ios`` default & ``vbridger``).

Translates composed ``MotionMixer`` frames into either standard VTS/iOS face
tracking parameters (``ios``) or VBridger-compatible ARKit mouth/jaw/cheek
parameters (``vbridger``), dynamically adapting to the connected VTube Studio
instance without modifying any ``.vtube.json`` or VTS configuration file.
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING

from openvts_live.models.vts import EmotionName, VTSParameterSpec, VTSTrackingProfile
from openvts_live.vts.client import VTSAPIError, VTSInputParameterList

if TYPE_CHECKING:
    from openvts_live.vts.client import VTSClient

logger = logging.getLogger(__name__)

VALID_TRACKING_PROFILES: tuple[VTSTrackingProfile, ...] = ("ios", "vbridger")

# Canonical VBridger custom parameter specs verified against real local
# ``custom_parameters.json`` (CreatedBy="VBridger") and ``垂耳兔2.vtube.json``.
VBRIDGER_CUSTOM_PARAMETER_SPECS: tuple[VTSParameterSpec, ...] = (
    VTSParameterSpec(
        name="JawOpen",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger JawOpen",
    ),
    VTSParameterSpec(
        name="MouthX",
        min=-1.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger MouthX",
    ),
    VTSParameterSpec(
        name="MouthFunnel",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger MouthFunnel",
    ),
    VTSParameterSpec(
        name="MouthPucker",
        min=-1.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger MouthPucker",
    ),
    VTSParameterSpec(
        name="MouthPressLipOpen",
        min=-1.3,
        max=1.3,
        default_value=0.0,
        added=True,
        explanation="VBridger MouthPressLipOpen",
    ),
    VTSParameterSpec(
        name="MouthShrug",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger MouthShrug",
    ),
    VTSParameterSpec(
        name="CheekPuff",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger CheekPuff",
    ),
    VTSParameterSpec(
        name="TongueOut",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger TongueOut",
    ),
    VTSParameterSpec(
        name="BrowInnerUp",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger BrowInnerUp",
    ),
    VTSParameterSpec(
        name="EyeSquintLeft",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger EyeSquintLeft",
    ),
    VTSParameterSpec(
        name="EyeSquintRight",
        min=0.0,
        max=1.0,
        default_value=0.0,
        added=True,
        explanation="VBridger EyeSquintRight",
    ),
)

# Canonical bounds for VBridger core & optional alias parameters (used when
# offline or when VTS does not expose an explicit bound for a parameter).
VBRIDGER_PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "JawOpen": (0.0, 1.0),
    "MouthX": (-1.0, 1.0),
    "MouthFunnel": (0.0, 1.0),
    "MouthPucker": (-1.0, 1.0),
    "MouthPuckerWiden": (-1.0, 1.0),
    "MouthPressLipOpen": (-1.3, 1.3),
    "MouthShrug": (0.0, 1.0),
    "MouthShrugUpper": (0.0, 1.0),
    "MouthShrugLower": (0.0, 1.0),
    "MouthRollUpper": (0.0, 1.0),
    "MouthRollLower": (0.0, 1.0),
    "CheekPuff": (0.0, 1.0),
    "TongueOut": (0.0, 1.0),
    "BrowInnerUp": (0.0, 1.0),
    "EyeSquintLeft": (0.0, 1.0),
    "EyeSquintRight": (0.0, 1.0),
    "EyeWideLeft": (0.0, 1.0),
    "EyeWideRight": (0.0, 1.0),
    "VBridgerFaceFound": (0.0, 1.0),
}

# Parameters emitted only in ``vbridger`` mode (unless explicitly overridden).
VBRIDGER_ONLY_PARAMETERS: frozenset[str] = frozenset(
    {
        "JawOpen",
        "MouthX",
        "MouthFunnel",
        "MouthPucker",
        "MouthPuckerWiden",
        "MouthPressLipOpen",
        "MouthShrug",
        "MouthShrugUpper",
        "MouthShrugLower",
        "MouthRollUpper",
        "MouthRollLower",
        "CheekPuff",
        "TongueOut",
        "BrowInnerUp",
        "EyeSquintLeft",
        "EyeSquintRight",
        "EyeWideLeft",
        "EyeWideRight",
        "VBridgerFaceFound",
    }
)

# Custom body parameters created by VBridger on some VTS installations
# (verified against local custom_parameters.json where BodyAngle* are owned by
# "VBridger"). Keep them for local preview rendering (for_live_injection=False),
# but never inject them blindly in ``ios`` mode or when absent/unwritable in
# ``vbridger`` mode.
VBRIDGER_CUSTOM_BODY_PARAMETERS: frozenset[str] = frozenset(
    {
        "BodyAngleX",
        "BodyAngleY",
        "BodyAngleZ",
    }
)

# Built-in VTube Studio audio+tracking hybrid parameters (0..1) commonly bound
# to ParamMouthOpenY / ParamMouthForm in VTS models.
HYBRID_VOICE_MOUTH_PARAMETERS: tuple[str, ...] = (
    "VoiceVolumePlusMouthOpen",
    "VoiceFrequencyPlusMouthSmile",
)

# Canonical fallback list emitted when offline / before VTS discovery runs.
OFFLINE_VBRIDGER_PARAMETERS: tuple[str, ...] = (
    "JawOpen",
    "MouthX",
    "MouthFunnel",
    "MouthPucker",
    "MouthPressLipOpen",
    "MouthShrug",
    "CheekPuff",
    "TongueOut",
    "BrowInnerUp",
    "EyeSquintLeft",
    "EyeSquintRight",
)


def validate_tracking_profile(profile: str) -> VTSTrackingProfile:
    """Validate and narrow a tracking profile name to ``VTSTrackingProfile``."""
    if profile not in VALID_TRACKING_PROFILES:
        raise ValueError(
            f"Unsupported tracking_profile '{profile}'; expected one of {VALID_TRACKING_PROFILES}."
        )
    return profile  # type: ignore[return-value]


def _clamp(value: float, lo: float, hi: float) -> float:
    if lo > hi:
        lo, hi = hi, lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _clamp_for_param(
    name: str,
    value: float,
    bounds_override: dict[str, tuple[float, float]] | None = None,
) -> float:
    if bounds_override is not None and name in bounds_override:
        lo, hi = bounds_override[name]
    elif name in VBRIDGER_PARAMETER_BOUNDS:
        lo, hi = VBRIDGER_PARAMETER_BOUNDS[name]
    else:
        return value
    return _clamp(value, lo, hi)


def synthesize_vbridger_values(
    *,
    base_frame: dict[str, float],
    lip_level: float,
    emotion: EmotionName,
    emotion_intensity: float,
    elapsed_t: float,
    speech_mouth_duck: float = 0.0,
) -> dict[str, float]:
    """Compute smooth ARKit/VBridger mouth, jaw, cheek, and micro-expression values.

    Tuned so active speech sits naturally inside typical VBridger model ranges
    (e.g. ``JawOpen`` in ``0.0..0.42`` during normal speech, scaling higher on
    ``surprised``; ``MouthPressLipOpen`` in ``[-1.3, 1.3]``).
    """
    lip = _clamp(float(lip_level), 0.0, 1.0)
    intensity = _clamp(float(emotion_intensity), 0.0, 1.0)
    t = float(elapsed_t)
    duck = _clamp(float(speech_mouth_duck), 0.0, 1.0)
    quiet = 1.0 - duck
    smile = _clamp(float(base_frame.get("MouthSmile", 0.0)), 0.0, 1.0)

    base_jaw = max(0.0, float(base_frame.get("JawOpen", 0.0)))
    base_mouth_x = float(base_frame.get("MouthX", 0.0))
    base_mouth_funnel = max(0.0, float(base_frame.get("MouthFunnel", 0.0)))
    base_mouth_pucker = float(base_frame.get("MouthPucker", 0.0))
    base_mouth_press = float(base_frame.get("MouthPressLipOpen", 0.0))
    base_mouth_shrug = max(0.0, float(base_frame.get("MouthShrug", 0.0)))
    base_cheek_puff = max(0.0, float(base_frame.get("CheekPuff", 0.0)))
    base_tongue_out = max(0.0, float(base_frame.get("TongueOut", 0.0)))
    base_brow_inner = max(0.0, float(base_frame.get("BrowInnerUp", 0.0)))
    base_squint_left = max(0.0, float(base_frame.get("EyeSquintLeft", 0.0)))
    base_squint_right = max(0.0, float(base_frame.get("EyeSquintRight", 0.0)))
    base_eye_wide_left = max(0.0, float(base_frame.get("EyeWideLeft", 0.0)))
    base_eye_wide_right = max(0.0, float(base_frame.get("EyeWideRight", 0.0)))

    speech_wave_a = math.sin(2.0 * math.pi * 2.1 * t)
    speech_wave_b = math.sin(2.0 * math.pi * 1.3 * t + 0.6)
    speech_wave_c = math.sin(2.0 * math.pi * 3.1 * t + 1.1)

    # JawOpen: active speech 0.0..0.42, higher on surprised; duck static floor while speaking.
    speech_jaw = lip * 0.42
    if emotion == EmotionName.SURPRISED:
        speech_jaw += 0.36 * intensity * quiet + 0.08 * intensity * lip * duck
    elif emotion == EmotionName.HAPPY:
        speech_jaw += 0.06 * intensity * (0.5 + 0.5 * lip)
    jaw_open = max(base_jaw, speech_jaw)

    # MouthFunnel: rounded vowels during speech + slight boost on surprise.
    mouth_funnel = lip * (0.28 + 0.14 * max(0.0, speech_wave_a))
    if emotion == EmotionName.SURPRISED:
        mouth_funnel += 0.18 * intensity * quiet + 0.06 * intensity * lip * duck
    mouth_funnel = max(base_mouth_funnel, mouth_funnel)

    # MouthPucker / MouthPuckerWiden: negative = widen (smile), positive = pucker.
    mouth_pucker = lip * 0.24 * speech_wave_b
    if emotion in (EmotionName.HAPPY, EmotionName.SMILE):
        mouth_pucker -= 0.28 * intensity * max(0.3, smile)
    elif emotion == EmotionName.SHY:
        mouth_pucker += 0.22 * intensity
    elif emotion == EmotionName.ANGRY:
        mouth_pucker += 0.14 * intensity
    mouth_pucker = base_mouth_pucker + mouth_pucker

    # MouthPressLipOpen: [-1.3, 1.3] expressive lip press (neg) / open (pos).
    mouth_press_lip_open = lip * (0.35 + 0.25 * speech_wave_c)
    if emotion == EmotionName.ANGRY:
        mouth_press_lip_open -= 0.38 * intensity * (1.0 - 0.5 * lip)
    elif emotion == EmotionName.SAD:
        mouth_press_lip_open -= 0.24 * intensity * (1.0 - 0.5 * lip)
    elif emotion == EmotionName.HAPPY:
        mouth_press_lip_open += 0.22 * intensity
    elif emotion == EmotionName.SURPRISED:
        mouth_press_lip_open += 0.30 * intensity * quiet + 0.08 * intensity * lip * duck
    mouth_press_lip_open += base_mouth_press

    # MouthShrug / Upper / Lower: subtle upper-lip lift during speech & emotion.
    mouth_shrug = lip * (0.16 + 0.10 * max(0.0, speech_wave_b))
    if emotion in (EmotionName.SAD, EmotionName.SMILE, EmotionName.HAPPY):
        mouth_shrug += 0.12 * intensity
    elif emotion == EmotionName.ANGRY:
        mouth_shrug += 0.18 * intensity
    mouth_shrug = base_mouth_shrug + mouth_shrug

    # MouthX: subtle lateral mouth drift during speech or thinking.
    mouth_x = 0.12 * lip * speech_wave_b
    if emotion == EmotionName.THINKING:
        mouth_x += 0.18 * intensity
    elif emotion == EmotionName.SHY:
        mouth_x -= 0.10 * intensity
    mouth_x = base_mouth_x + mouth_x

    # CheekPuff: keep emotion/base cheek puff with gentle expressive modulation.
    cheek_puff = _clamp(base_cheek_puff, 0.0, 1.0)
    if emotion == EmotionName.SHY:
        cheek_puff = max(cheek_puff, 0.12 * intensity)

    tongue_out = _clamp(base_tongue_out, 0.0, 1.0)

    # Secondary ARKit brow/eye micro-expressions.
    brow_inner_up = 0.0
    if emotion == EmotionName.SURPRISED:
        brow_inner_up = 0.65 * intensity
    elif emotion == EmotionName.SAD:
        brow_inner_up = 0.55 * intensity
    elif emotion == EmotionName.SHY:
        brow_inner_up = 0.28 * intensity
    brow_inner_up = max(base_brow_inner, brow_inner_up)

    eye_squint = 0.0
    if emotion == EmotionName.HAPPY:
        eye_squint = 0.45 * intensity
    elif emotion == EmotionName.SMILE:
        eye_squint = 0.25 * intensity
    elif emotion == EmotionName.ANGRY:
        eye_squint = 0.35 * intensity

    eye_wide = 0.60 * intensity if emotion == EmotionName.SURPRISED else 0.0

    mouth_roll_upper = max(0.0, -mouth_press_lip_open * 0.35)
    mouth_roll_lower = max(0.0, -mouth_press_lip_open * 0.45)

    return {
        "JawOpen": _clamp(jaw_open, 0.0, 1.0),
        "MouthX": _clamp(mouth_x, -1.0, 1.0),
        "MouthFunnel": _clamp(mouth_funnel, 0.0, 1.0),
        "MouthPucker": _clamp(mouth_pucker, -1.0, 1.0),
        "MouthPuckerWiden": _clamp(mouth_pucker, -1.0, 1.0),
        "MouthPressLipOpen": _clamp(mouth_press_lip_open, -1.3, 1.3),
        "MouthShrug": _clamp(mouth_shrug, 0.0, 1.0),
        "MouthShrugUpper": _clamp(mouth_shrug, 0.0, 1.0),
        "MouthShrugLower": _clamp(mouth_shrug * 0.75, 0.0, 1.0),
        "MouthRollUpper": _clamp(mouth_roll_upper, 0.0, 1.0),
        "MouthRollLower": _clamp(mouth_roll_lower, 0.0, 1.0),
        "CheekPuff": _clamp(cheek_puff, 0.0, 1.0),
        "TongueOut": tongue_out,
        "BrowInnerUp": _clamp(brow_inner_up, 0.0, 1.0),
        "EyeSquintLeft": _clamp(max(base_squint_left, eye_squint), 0.0, 1.0),
        "EyeSquintRight": _clamp(max(base_squint_right, eye_squint), 0.0, 1.0),
        "EyeWideLeft": _clamp(max(base_eye_wide_left, eye_wide), 0.0, 1.0),
        "EyeWideRight": _clamp(max(base_eye_wide_right, eye_wide), 0.0, 1.0),
        "VBridgerFaceFound": 1.0,
    }


class VTSProfileAdapter:
    """Manages profile-aware discovery, safe auto-creation, and frame translation."""

    def __init__(
        self,
        profile: VTSTrackingProfile = "ios",
        *,
        auto_create_missing: bool = True,
        sync_retry_cooldown: float = 10.0,
    ) -> None:
        self._profile: VTSTrackingProfile = validate_tracking_profile(profile)
        self.auto_create_missing = bool(auto_create_missing)
        self.sync_retry_cooldown = max(0.0, float(sync_retry_cooldown))
        self.discovered: VTSInputParameterList | None = None
        self.created_params: set[str] = set()
        self.blocked_params: set[str] = set()
        self._plugin_name: str = ""
        self._warned_owners: set[str] = set()
        self._warned_fallback: bool = False
        self._warned_sync_failure: bool = False
        self._last_sync_attempt: float | None = None
        self._synced: bool = False

    @property
    def profile(self) -> VTSTrackingProfile:
        return self._profile

    @property
    def is_synced(self) -> bool:
        return self._synced

    def can_attempt_sync(self, now: float | None = None) -> bool:
        """Return ``True`` when parameter discovery should be attempted now."""
        if self._profile == "ios" or self._synced:
            return False
        if self._last_sync_attempt is None:
            return True
        current = time.monotonic() if now is None else float(now)
        return (current - self._last_sync_attempt) >= self.sync_retry_cooldown

    def reset_sync_state(self) -> None:
        """Clear cached discovery, cooldown, and error guards for reconnect/profile switch."""
        self.discovered = None
        self.created_params.clear()
        self.blocked_params.clear()
        self._warned_owners.clear()
        self._warned_fallback = False
        self._warned_sync_failure = False
        self._last_sync_attempt = None
        self._synced = False

    def set_profile(self, profile: VTSTrackingProfile) -> bool:
        """Switch tracking profile; returns ``True`` if the profile changed."""
        validated = validate_tracking_profile(profile)
        if validated == self._profile:
            return False
        self._profile = validated
        self.reset_sync_state()
        return True

    def _should_skip_creation(self, name: str, existing_ids: set[str]) -> bool:
        """Avoid duplicating alternative VBridger parameter naming schemes."""
        if name == "MouthPucker" and "MouthPuckerWiden" in existing_ids:
            return True
        return name == "MouthShrug" and (
            "MouthShrugUpper" in existing_ids or "MouthShrugLower" in existing_ids
        )

    async def sync_with_client(self, client: VTSClient) -> VTSInputParameterList | None:
        """Discover existing VTS parameters and safely register missing VBridger ones.

        In ``ios`` mode, this never calls ``ParameterCreationRequest``.
        In ``vbridger`` mode, existing default or custom parameters are never
        deleted or overwritten.
        """
        self._plugin_name = str(getattr(client, "plugin_name", "") or "")
        self.blocked_params.clear()
        self._warned_fallback = False

        if self._profile == "ios":
            self._last_sync_attempt = None
            self._warned_sync_failure = False
            self._synced = True
            return None

        try:
            discovered = await client.get_input_parameters()
        except Exception as exc:
            self._last_sync_attempt = time.monotonic()
            self._synced = False
            if not self._warned_sync_failure:
                self._warned_sync_failure = True
                logger.warning(
                    "Could not query VTS input parameters for VBridger profile (%s); "
                    "falling back to standard parameters for live injection and retrying "
                    "after %.1fs cooldown.",
                    exc,
                    self.sync_retry_cooldown,
                )
            return None

        self._last_sync_attempt = None
        self._warned_sync_failure = False
        self.discovered = discovered
        existing_ids = discovered.all_ids

        # Log existing foreign plugin owners once per discovery cycle (no spam).
        foreign_by_owner: dict[str, list[str]] = {}
        for param_name, owner in discovered.custom_owners.items():
            if owner and owner != self._plugin_name and param_name in VBRIDGER_PARAMETER_BOUNDS:
                foreign_by_owner.setdefault(owner, []).append(param_name)
        for owner, names in sorted(foreign_by_owner.items()):
            key = f"{owner}:{','.join(sorted(names))}"
            if key not in self._warned_owners:
                self._warned_owners.add(key)
                logger.info(
                    "VBridger profile reusing %d existing parameter(s) owned by '%s': %s",
                    len(names),
                    owner,
                    ", ".join(sorted(names)),
                )

        if self.auto_create_missing:
            for spec in VBRIDGER_CUSTOM_PARAMETER_SPECS:
                if spec.name in existing_ids:
                    continue
                if self._should_skip_creation(spec.name, existing_ids):
                    continue
                created = await client.create_custom_parameter(
                    spec.name,
                    min_value=spec.min,
                    max_value=spec.max,
                    default_value=spec.default_value,
                    explanation=spec.explanation,
                )
                if created:
                    self.created_params.add(spec.name)
                    discovered.custom_ids.add(spec.name)
                    discovered.custom_owners[spec.name] = self._plugin_name
                    discovered.specs.append(
                        spec.model_copy(update={"added_by": self._plugin_name})
                    )
                    existing_ids.add(spec.name)

        self._synced = True
        return discovered

    def _foreign_custom_params(self) -> set[str]:
        if self.discovered is None:
            return set()
        return {
            name
            for name, owner in self.discovered.custom_owners.items()
            if owner and owner != self._plugin_name and name in VBRIDGER_PARAMETER_BOUNDS
        }

    def handle_inject_error(
        self,
        exc: BaseException,
        frame_ids: set[str] | frozenset[str] | None = None,
    ) -> bool:
        """Activate writable-only fallback if VTS rejects foreign custom params.

        Fallback contract: when VTS responds with ``VTSAPIError`` while foreign
        plugin-owned VBridger parameters are active in the injected batch, those
        parameters are added to ``blocked_params`` for the remainder of the
        current connection (and cleared automatically on reconnect or profile
        switch via :meth:`reset_sync_state`). This avoids 60Hz log spam and keeps
        standard face/mouth tracking alive.

        Returns ``True`` when new parameters were blocked and callers should
        retry injection with confirmed-writable parameters.
        """
        if (
            self._profile != "vbridger"
            or not isinstance(exc, VTSAPIError)
            or self.discovered is None
        ):
            return False
        foreign = self._foreign_custom_params() - self.blocked_params
        if frame_ids is not None:
            foreign &= set(frame_ids)
        if not foreign:
            return False
        self.blocked_params.update(foreign)
        if not self._warned_fallback:
            self._warned_fallback = True
            logger.warning(
                "VTS rejected injection on custom parameter(s) owned by another plugin (%s); "
                "falling back to confirmed-writable parameters until reconnect: %s",
                exc,
                ", ".join(sorted(foreign)),
            )
        return True

    def _apply_voice_mouth_params(
        self,
        out: dict[str, float],
        *,
        lip_level: float,
        override_keys: set[str] | frozenset[str],
        raw_voice_volume: float | None = None,
    ) -> None:
        """Mirror built-in VTS audio/hybrid mouth parameters safely."""
        clamped_lip = _clamp(float(lip_level), 0.0, 1.0)
        vol_level = (
            clamped_lip
            if raw_voice_volume is None
            else _clamp(float(raw_voice_volume), 0.0, 1.0)
        )
        if vol_level > 0.0 and "VoiceVolume" not in override_keys:
            out["VoiceVolume"] = vol_level
        known_ids = self.discovered.all_ids if self.discovered is not None else None
        if "VoiceVolumePlusMouthOpen" not in override_keys and (
            known_ids is None or "VoiceVolumePlusMouthOpen" in known_ids
        ):
            mouth_open = float(out.get("MouthOpen", 0.0))
            out["VoiceVolumePlusMouthOpen"] = _clamp(max(mouth_open, clamped_lip), 0.0, 1.0)
        if "VoiceFrequencyPlusMouthSmile" not in override_keys and (
            known_ids is None or "VoiceFrequencyPlusMouthSmile" in known_ids
        ):
            out["VoiceFrequencyPlusMouthSmile"] = _clamp(
                float(out.get("MouthSmile", 0.0)), 0.0, 1.0
            )

    def translate_frame(
        self,
        base_frame: dict[str, float],
        *,
        lip_level: float,
        emotion: EmotionName,
        emotion_intensity: float,
        elapsed_t: float,
        override_keys: set[str] | frozenset[str] = frozenset(),
        for_live_injection: bool = False,
        raw_voice_volume: float | None = None,
        speech_mouth_duck: float = 0.0,
    ) -> dict[str, float]:
        """Translate a raw ``MotionMixer`` frame according to the active profile.

        When ``for_live_injection=True`` and ``profile == 'vbridger'`` while
        parameter discovery has not yet succeeded (``self.discovered is None``),
        only standard VTS/iOS parameters are emitted so unverified custom params
        cannot cause live VTS to reject the entire tracking frame.
        """
        if self._profile == "ios":
            blocked = (
                VBRIDGER_ONLY_PARAMETERS | VBRIDGER_CUSTOM_BODY_PARAMETERS
                if for_live_injection
                else VBRIDGER_ONLY_PARAMETERS
            )
            out = {
                key: value
                for key, value in base_frame.items()
                if key not in blocked or key in override_keys
            }
            self._apply_voice_mouth_params(
                out,
                lip_level=lip_level,
                override_keys=override_keys,
                raw_voice_volume=raw_voice_volume,
            )
            return out

        if self.discovered is None:
            if for_live_injection:
                blocked = VBRIDGER_ONLY_PARAMETERS | VBRIDGER_CUSTOM_BODY_PARAMETERS
                out = {
                    key: value
                    for key, value in base_frame.items()
                    if key not in blocked or key in override_keys
                }
                self._apply_voice_mouth_params(
                    out,
                    lip_level=lip_level,
                    override_keys=override_keys,
                    raw_voice_volume=raw_voice_volume,
                )
                return out

            offline_allowed = set(OFFLINE_VBRIDGER_PARAMETERS) | set(override_keys)
            out = {
                key: value
                for key, value in base_frame.items()
                if key not in VBRIDGER_ONLY_PARAMETERS or key in offline_allowed
            }
            self._apply_voice_mouth_params(
                out,
                lip_level=lip_level,
                override_keys=override_keys,
                raw_voice_volume=raw_voice_volume,
            )
            synthesized = synthesize_vbridger_values(
                base_frame=base_frame,
                lip_level=lip_level,
                emotion=emotion,
                emotion_intensity=emotion_intensity,
                elapsed_t=elapsed_t,
                speech_mouth_duck=speech_mouth_duck,
            )
            for name in OFFLINE_VBRIDGER_PARAMETERS:
                if name in override_keys:
                    continue
                out[name] = _clamp_for_param(name, synthesized[name])
            return out

        # vbridger mode with discovered parameter specs: keep all standard
        # face/eye/brow/position/mouth params and emit only discovered writable ones.
        bounds = self.discovered.bounds_map()
        writable_ids = self.discovered.all_ids - self.blocked_params
        live_gated = (
            VBRIDGER_ONLY_PARAMETERS | VBRIDGER_CUSTOM_BODY_PARAMETERS
            if for_live_injection
            else VBRIDGER_ONLY_PARAMETERS
        )
        out = {
            key: value
            for key, value in base_frame.items()
            if key not in live_gated or key in override_keys or key in writable_ids
        }
        self._apply_voice_mouth_params(
            out,
            lip_level=lip_level,
            override_keys=override_keys,
            raw_voice_volume=raw_voice_volume,
        )

        synthesized = synthesize_vbridger_values(
            base_frame=base_frame,
            lip_level=lip_level,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            elapsed_t=elapsed_t,
            speech_mouth_duck=speech_mouth_duck,
        )

        for name, value in synthesized.items():
            if name in override_keys:
                continue
            if name not in writable_ids:
                continue
            out[name] = _clamp_for_param(name, value, bounds)

        return out


__all__ = [
    "HYBRID_VOICE_MOUTH_PARAMETERS",
    "OFFLINE_VBRIDGER_PARAMETERS",
    "VALID_TRACKING_PROFILES",
    "VBRIDGER_CUSTOM_BODY_PARAMETERS",
    "VBRIDGER_CUSTOM_PARAMETER_SPECS",
    "VBRIDGER_ONLY_PARAMETERS",
    "VBRIDGER_PARAMETER_BOUNDS",
    "VTSProfileAdapter",
    "synthesize_vbridger_values",
    "validate_tracking_profile",
]
