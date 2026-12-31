"""Built-in voice speaker catalog (ZH/EN) and legacy voice ID mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType

VoiceMixerLanguage = Literal["ZH", "EN"]
VoiceMixerGenderHint = Literal["female", "male", "neutral"]

DEFAULT_VOICEMIXER_PRESET_ID = "melo_zh_ZH"
DEFAULT_FEMALE_VOICE_ID = "builtin_female"
DEFAULT_MALE_VOICE_ID = "builtin_male"

_LEGACY_PREFIXES: tuple[str, ...] = ("zf_", "zm_", "af_", "bf_", "am_", "bm_")
_LEGACY_ALIASES: frozenset[str] = frozenset(
    {
        "builtin_female",
        "builtin_male",
        "female_default",
        "male_default",
        "default",
    }
)
LEGACY_UNSUPPORTED_JP_PRESET_IDS: frozenset[str] = frozenset({"melo_jp_JP"})


@dataclass(frozen=True, slots=True)
class VoiceMixerPreset:
    """Metadata for a single built-in ZH/EN voice preset."""

    id: str
    name: str
    language: VoiceMixerLanguage
    speaker: str
    gender: VoiceMixerGenderHint
    description: str
    preview_text: str


VOICEMIXER_PRESETS: tuple[VoiceMixerPreset, ...] = (
    VoiceMixerPreset(
        id="melo_zh_ZH",
        name="默认中文女声",
        language="ZH",
        speaker="ZH",
        gender="female",
        description="自然清亮的中文默认声音",
        preview_text="你好，我是内置的中文声音。很高兴认识你。",
    ),
    VoiceMixerPreset(
        id="melo_en_EN-Default",
        name="英文通用音色",
        language="EN",
        speaker="EN-Default",
        gender="neutral",
        description="标准通用英文音色，可作为跨语言融合源",
        preview_text="Hello, I am a built-in voice. Nice to meet you.",
    ),
    VoiceMixerPreset(
        id="melo_en_EN-US",
        name="美式英文音色",
        language="EN",
        speaker="EN-US",
        gender="neutral",
        description="美式口音英文音色，可作为跨语言融合源",
        preview_text="Hello, I am a built-in voice. Nice to meet you.",
    ),
    VoiceMixerPreset(
        id="melo_en_EN-BR",
        name="英式英文音色",
        language="EN",
        speaker="EN-BR",
        gender="neutral",
        description="英式口音英文音色，可作为跨语言融合源",
        preview_text="Hello, I am a built-in voice. Nice to meet you.",
    ),
    VoiceMixerPreset(
        id="melo_en_EN-AU",
        name="澳式英文音色",
        language="EN",
        speaker="EN-AU",
        gender="neutral",
        description="澳式口音英文音色，可作为跨语言融合源",
        preview_text="Hello, I am a built-in voice. Nice to meet you.",
    ),
    VoiceMixerPreset(
        id="melo_en_EN_INDIA",
        name="印度英文音色",
        language="EN",
        speaker="EN_INDIA",
        gender="neutral",
        description="印度口音英文音色，可作为跨语言融合源",
        preview_text="Hello, I am a built-in voice. Nice to meet you.",
    ),
)

_PRESET_BY_ID: dict[str, VoiceMixerPreset] = {preset.id: preset for preset in VOICEMIXER_PRESETS}
VOICEMIXER_PRESET_IDS: frozenset[str] = frozenset(_PRESET_BY_ID.keys())


def is_voicemixer_preset_id(voice_id: str | None) -> bool:
    """Return ``True`` if ``voice_id`` is one of the supported ZH/EN built-in presets."""
    if not voice_id:
        return False
    return voice_id.strip() in _PRESET_BY_ID


def is_unsupported_jp_preset_id(voice_id: str | None) -> bool:
    """Return ``True`` if ``voice_id`` is a retired legacy Japanese built-in preset."""
    if not voice_id:
        return False
    return voice_id.strip() in LEGACY_UNSUPPORTED_JP_PRESET_IDS


def get_voicemixer_preset(voice_id: str | None) -> VoiceMixerPreset | None:
    """Look up a built-in ZH/EN preset by ID."""
    if not voice_id:
        return None
    return _PRESET_BY_ID.get(voice_id.strip())


def resolve_legacy_voice_id(voice_id: str | None) -> str:
    """Map legacy Kokoro IDs/aliases (or unknown IDs) safely to a valid ZH/EN preset ID."""
    if not voice_id:
        return DEFAULT_VOICEMIXER_PRESET_ID
    cleaned = voice_id.strip()
    if not cleaned:
        return DEFAULT_VOICEMIXER_PRESET_ID
    if cleaned in _PRESET_BY_ID:
        return cleaned
    lowered = cleaned.lower()
    if lowered in _LEGACY_ALIASES or lowered.startswith(_LEGACY_PREFIXES):
        return DEFAULT_VOICEMIXER_PRESET_ID
    return DEFAULT_VOICEMIXER_PRESET_ID


def filter_voicemixer_presets(
    *,
    language: VoiceMixerLanguage | str | None = None,
    query: str = "",
) -> list[VoiceMixerPreset]:
    """Filter built-in ZH/EN presets by language and optional free-text query."""
    needle = query.strip().lower()
    lang_norm = str(language).strip().upper() if language is not None else None
    results: list[VoiceMixerPreset] = []
    for preset in VOICEMIXER_PRESETS:
        if lang_norm is not None and preset.language != lang_norm:
            continue
        if needle:
            haystack = " ".join(
                (preset.id, preset.name, preset.language, preset.speaker, preset.description)
            ).lower()
            if needle not in haystack:
                continue
        results.append(preset)
    return results


BUILTIN_VOICE_PACKS: tuple[VoicePack, ...] = (
    VoicePack(
        id=DEFAULT_FEMALE_VOICE_ID,
        name="默认中文音色",
        is_builtin=True,
        gender=VoiceGender.FEMALE,
        description="默认中文声音",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    ),
    VoicePack(
        id=DEFAULT_MALE_VOICE_ID,
        name="默认英文音色",
        is_builtin=True,
        gender=VoiceGender.MIXED,
        description="默认英文声音",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-Default",
                weight=1.0,
            )
        ],
    ),
)

BUILTIN_VOICE_IDS: frozenset[str] = frozenset(pack.id for pack in BUILTIN_VOICE_PACKS)


__all__ = [
    "BUILTIN_VOICE_IDS",
    "BUILTIN_VOICE_PACKS",
    "DEFAULT_FEMALE_VOICE_ID",
    "DEFAULT_MALE_VOICE_ID",
    "DEFAULT_VOICEMIXER_PRESET_ID",
    "LEGACY_UNSUPPORTED_JP_PRESET_IDS",
    "VOICEMIXER_PRESETS",
    "VOICEMIXER_PRESET_IDS",
    "VoiceMixerGenderHint",
    "VoiceMixerLanguage",
    "VoiceMixerPreset",
    "filter_voicemixer_presets",
    "get_voicemixer_preset",
    "is_unsupported_jp_preset_id",
    "is_voicemixer_preset_id",
    "resolve_legacy_voice_id",
]
