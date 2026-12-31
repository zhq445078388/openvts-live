"""Core domain asset contracts with strict Role / Voice / Vault / Preset separation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openvts_live.models.vts import DEFAULT_SURPRISED_MOUTH_HOLD_SEC, VTSTrackingProfile

_ILLEGAL_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


class VoiceTrackSourceType(StrEnum):
    """Supported sources for a single voice mixer track."""

    EMPTY = "empty"
    BUILTIN = "builtin"
    FILES = "files"


class VoiceGender(StrEnum):
    """Descriptive timbre category for a voice pack."""

    FEMALE = "female"
    MALE = "male"
    MIXED = "mixed"


SHORT_TERM_SIZE_OPTIONS_KB: tuple[int, ...] = (8, 16, 32, 64)
DEFAULT_SHORT_TERM_MAX_KB: int = 32


class MBTIProfile(BaseModel):
    """Optional 0-100 bidirectional MBTI decision-logic sliders for a persona."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    ei: int = Field(default=50, ge=0, le=100)
    sn: int = Field(default=50, ge=0, le=100)
    tf: int = Field(default=50, ge=0, le=100)
    jp: int = Field(default=50, ge=0, le=100)


class ThinkingHabitsConfig(BaseModel):
    """Per-persona random weights (0-100) for subtle thinking micro-actions during LLM waits."""

    model_config = ConfigDict(extra="forbid")

    brow_raise: int = Field(default=30, ge=0, le=100)
    look_up: int = Field(default=30, ge=0, le=100)
    tilt_head: int = Field(default=25, ge=0, le=100)
    pout_think: int = Field(default=10, ge=0, le=100)
    nod_think: int = Field(default=15, ge=0, le=100)
    glance_side: int = Field(default=20, ge=0, le=100)


class FaceParamsConfig(BaseModel):
    """Per-persona idle eye openness and mouth opening scale overrides."""

    model_config = ConfigDict(extra="forbid")

    eye_open_idle: float = Field(default=0.70, ge=0.20, le=1.00)
    mouth_open_scale: float = Field(default=1.00, ge=0.20, le=2.00)


class EmotionDurationsConfig(BaseModel):
    """Per-persona default auto-return durations (seconds) for non-neutral emotions."""

    model_config = ConfigDict(extra="forbid")

    smile: float = Field(default=5.0, ge=0.5, le=60.0)
    happy: float = Field(default=4.0, ge=0.5, le=60.0)
    sad: float = Field(default=4.5, ge=0.5, le=60.0)
    angry: float = Field(default=3.5, ge=0.5, le=60.0)
    surprised: float = Field(default=2.0, ge=0.5, le=60.0)
    shy: float = Field(default=3.5, ge=0.5, le=60.0)
    thinking: float = Field(default=4.0, ge=0.5, le=60.0)
    surprised_mouth_hold_sec: float = Field(
        default=DEFAULT_SURPRISED_MOUTH_HOLD_SEC,
        ge=0.0,
        le=10.0,
    )


PERSONA_SCENE_STYLE_KEYS: tuple[str, ...] = ("welcome", "gift", "roast", "idle", "farewell")
PERSONA_SCENE_STYLE_LABELS: dict[str, str] = {
    "welcome": "欢迎新观众",
    "gift": "收到礼物",
    "roast": "被吐槽/调侃",
    "idle": "冷场暖场",
    "farewell": "下播道别",
}


class ExampleDialogue(BaseModel):
    """One short speech sample (viewer line -> in-character reply) used for tone imitation."""

    model_config = ConfigDict(extra="forbid")

    user: str = Field(default="", max_length=200)
    reply: str = Field(default="", max_length=400)


class RolePersona(BaseModel):
    """Pure character persona asset (no memory limits or voice parameters)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    is_builtin: bool = False
    filter_profanity_and_nsfw: bool = True
    system_prompt: str = ""
    traits: list[str] = Field(default_factory=list)
    vts_habits: list[str] = Field(default_factory=list)
    boundaries: list[str] = Field(default_factory=list)
    mbti: MBTIProfile | None = None
    thinking_habits: ThinkingHabitsConfig = Field(default_factory=ThinkingHabitsConfig)
    face_params: FaceParamsConfig = Field(default_factory=FaceParamsConfig)
    emotion_durations: EmotionDurationsConfig = Field(
        default_factory=EmotionDurationsConfig
    )
    # Optional "speech samples" (说话风格). All default empty so old .role.yaml files load.
    catchphrases: list[str] = Field(default_factory=list)
    example_dialogues: list[ExampleDialogue] = Field(default_factory=list)
    scene_styles: dict[str, str] = Field(default_factory=dict)
    max_sentence_chars: int | None = Field(default=None, ge=4, le=200)
    topic_pool: list[str] = Field(default_factory=list)
    ack_fillers: list[str] = Field(default_factory=list)
    error_fallback_lines: list[str] = Field(default_factory=list)

    @field_validator("max_sentence_chars", mode="before")
    @classmethod
    def _zero_sentence_cap_means_unset(cls, value: object) -> object:
        if value is None or value == "" or value == 0:
            return None
        return value


class VoiceTrack(BaseModel):
    """One track within a multi-voice blended ``VoicePack``."""

    index: int = Field(ge=0)
    source_type: VoiceTrackSourceType = VoiceTrackSourceType.EMPTY
    voice_id: str | None = None
    file_paths: list[str] = Field(default_factory=list)
    weight: float = Field(default=1.0, ge=0.0, le=2.0)
    reference_text: str = ""
    denoise: bool = True
    original_file_paths: list[str] = Field(default_factory=list)
    managed_media: list[dict[str, Any]] = Field(default_factory=list)
    original_missing_legacy: bool = False
    partial_original_missing: bool = False
    missing_original_indices: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_original_file_paths(self) -> VoiceTrack:
        if (
            self.source_type == VoiceTrackSourceType.FILES
            and self.file_paths
            and not self.original_file_paths
        ):
            self.original_file_paths = list(self.file_paths)
        return self

    @property
    def source_file_paths(self) -> list[str]:
        return list(self.original_file_paths or self.file_paths)


TargetVocalRegister = Literal["auto", "low", "mid", "high"]


class VoicePack(BaseModel):
    """Pure reusable timbre pack (no preset-owned ``pitch_shift``).

    ``target_vocal_register`` is an optional user-selected vocal register target
    stored independently of ``gender`` (descriptive timbre category),
    ``CharacterPreset.pitch_shift`` (runtime tuning), and active ``tts_tier``.
    ``engine_vector_profiles`` indexes engine-specific vector/prompt caches
    strictly separated by engine space (``openvoice_v2``, ``cosyvoice3_prompt``)
    so switching tiers never mixes incompatible spaces.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    is_builtin: bool = False
    gender: VoiceGender = VoiceGender.FEMALE
    target_vocal_register: TargetVocalRegister | None = None
    description: str = ""
    tracks: list[VoiceTrack] = Field(default_factory=list)
    frozen_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    engine_vector_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    icl_anchor: dict[str, Any] | None = None
    gpt_sovits_audition: dict[str, Any] | None = None


def normalize_vault_key(name: str) -> str:
    """Normalize a long-term memory vault name into a safe lowercase key.

    Strips surrounding whitespace and a trailing ``.db`` suffix, then enforces
    cross-platform safe filename constraints (blocking path traversal, illegal
    characters, and Windows reserved device names).
    """
    raw = name.strip().lower()
    if raw.endswith(".db"):
        raw = raw[:-3].strip()

    if not raw:
        raise ValueError("Vault name cannot be empty.")
    if ".." in raw or raw.startswith(".") or raw.endswith("."):
        raise ValueError(f"Unsafe vault name (dot/traversal segment): {name!r}")
    if _ILLEGAL_FILENAME_CHARS_RE.search(raw):
        raise ValueError(f"Unsafe vault name (illegal filename characters): {name!r}")
    if raw in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Unsafe vault name (reserved Windows device name): {name!r}")
    return raw


def suggest_unique_vault_name(name: str, existing: Iterable[str]) -> str:
    """Suggest a collision-free normalized vault key against ``existing`` names."""
    base = normalize_vault_key(name)
    taken: set[str] = set()
    for item in existing:
        try:
            taken.add(normalize_vault_key(item))
        except ValueError:
            cleaned = item.strip().lower()
            if cleaned.endswith(".db"):
                cleaned = cleaned[:-3].strip()
            if cleaned:
                taken.add(cleaned)

    if base not in taken:
        return base

    suffix = 2
    while f"{base}_{suffix}" in taken:
        suffix += 1
    return f"{base}_{suffix}"


class LongTermVaultMeta(BaseModel):
    """Metadata describing a shared SQLite long-term memory vault (``.db``)."""

    id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    path: str = Field(min_length=1)
    description: str = ""
    is_builtin: bool = False


PresetExpressionPersistence = Literal["persistent", "toggle", "oneshot"]


class PresetExpressionBinding(BaseModel):
    """One VTS model expression or hotkey entry exposed to the LLM when enabled."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(min_length=1)
    expression_file: str = ""
    hotkey_id: str = ""
    hotkey_name: str = ""
    description: str = ""
    enabled: bool = False
    persistence: PresetExpressionPersistence = "persistent"

    @model_validator(mode="after")
    def _enforce_description_required_for_enabled(self) -> PresetExpressionBinding:
        self.display_name = self.display_name.strip()
        self.expression_file = self.expression_file.strip()
        self.hotkey_id = self.hotkey_id.strip()
        self.hotkey_name = self.hotkey_name.strip()
        self.description = self.description.strip()
        if not self.display_name:
            raise ValueError("display_name cannot be empty.")
        if not self.expression_file and not self.hotkey_id and not self.hotkey_name:
            raise ValueError("expression_file or hotkey identifier is required.")
        # Hard invariant: only entries with a non-empty description can be enabled.
        if not self.description:
            self.enabled = False
        return self


_SAFE_PROFILE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def model_profile_id_for(model_name: str, model_id: str = "") -> str:
    """Return a deterministic cross-platform safe ID for a ``VTSModelProfile``."""
    raw_key = (model_id or "").strip() or (model_name or "").strip()
    if not raw_key:
        raise ValueError("model_name or model_id is required to derive profile id.")
    base_source = (model_name or model_id).strip().lower()
    ascii_slug = _SAFE_PROFILE_SLUG_RE.sub("_", base_source).strip("._-")
    digest = hashlib.sha1(raw_key.lower().encode("utf-8")).hexdigest()[:8]
    if ascii_slug and ascii_slug not in _WINDOWS_RESERVED_NAMES:
        prefix = ascii_slug[:40].strip("._-")
        if prefix:
            return f"vts_{prefix}_{digest}"
    return f"vts_model_{digest}"


class VTSModelProfile(BaseModel):
    """Per-VTS-model tuning profile matched automatically by ``model_id`` / ``model_name``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    model_id: str = ""
    model_name: str = Field(min_length=1)
    tracking_profile: VTSTrackingProfile | None = None
    face_params: FaceParamsConfig | None = None
    emotion_durations: EmotionDurationsConfig | None = None
    expressions: list[PresetExpressionBinding] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _clean_fields(self) -> VTSModelProfile:
        self.id = self.id.strip()
        self.model_id = self.model_id.strip()
        self.model_name = self.model_name.strip()
        self.notes = self.notes.strip()
        if not self.id:
            raise ValueError("id cannot be empty.")
        if not self.model_name:
            raise ValueError("model_name cannot be empty.")
        return self


class CharacterPreset(BaseModel):
    """Runtime preset mounting independent Role, VoicePack, and LongTermVault assets.

    Owns runtime-specific tuning such as ``pitch_shift`` and ``short_term_max_kb``
    (auto-consolidation trigger size in KB; external MCP consolidation is always supported)
    plus optional consolidation model override (``None`` follows global LLM config).
    """

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    is_builtin: bool = False
    persona_id: str = Field(min_length=1)
    voice_pack_id: str = Field(min_length=1)
    long_term_vault_id: str = Field(min_length=1)
    pitch_shift: float = Field(default=0.0, ge=-6.0, le=6.0)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    short_term_max_kb: int = Field(default=DEFAULT_SHORT_TERM_MAX_KB)
    consolidation_model_override: str | None = None
    notes: str = ""

    @field_validator("short_term_max_kb")
    @classmethod
    def _validate_short_term_max_kb(cls, value: int) -> int:
        if value not in SHORT_TERM_SIZE_OPTIONS_KB:
            allowed = ", ".join(f"{size}K" for size in SHORT_TERM_SIZE_OPTIONS_KB)
            raise ValueError(f"短期记忆自动整理阈值必须是以下之一：{allowed}")
        return value


__all__ = [
    "CharacterPreset",
    "DEFAULT_SHORT_TERM_MAX_KB",
    "EmotionDurationsConfig",
    "FaceParamsConfig",
    "LongTermVaultMeta",
    "MBTIProfile",
    "PresetExpressionBinding",
    "PresetExpressionPersistence",
    "RolePersona",
    "SHORT_TERM_SIZE_OPTIONS_KB",
    "ThinkingHabitsConfig",
    "VTSModelProfile",
    "VoiceGender",
    "VoicePack",
    "VoiceTrack",
    "VoiceTrackSourceType",
    "model_profile_id_for",
    "normalize_vault_key",
    "suggest_unique_vault_name",
]
