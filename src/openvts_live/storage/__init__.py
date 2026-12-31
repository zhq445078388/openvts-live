"""Local atomic storage and built-in voice catalog.

Uses PEP 562 lazy attribute loading so isolated native worker subprocesses
(such as ``openvts_live.tts.gpt_sovits_native_worker``) can import pure-Python
or NumPy submodules like ``gpt_sovits_assets`` and ``voice_vectors`` without
eagerly importing host-only dependencies (``pydantic``, ``repository``, etc.),
while keeping the full public import API unchanged.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BUILTIN_PERSONA_CALM_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PERSONA_CALM_MALE_ID"),
    "BUILTIN_PERSONA_ENERGETIC_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PERSONA_ENERGETIC_MALE_ID"),
    "BUILTIN_PERSONA_LAZY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PERSONA_LAZY_FEMALE_ID"),
    "BUILTIN_PERSONA_LIVELY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PERSONA_LIVELY_FEMALE_ID"),
    "BUILTIN_PERSONAS": ("openvts_live.storage.builtins", "BUILTIN_PERSONAS"),
    "BUILTIN_PRESET_CALM_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PRESET_CALM_MALE_ID"),
    "BUILTIN_PRESET_ENERGETIC_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PRESET_ENERGETIC_MALE_ID"),
    "BUILTIN_PRESET_LAZY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PRESET_LAZY_FEMALE_ID"),
    "BUILTIN_PRESET_LIVELY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_PRESET_LIVELY_FEMALE_ID"),
    "BUILTIN_PRESETS": ("openvts_live.storage.builtins", "BUILTIN_PRESETS"),
    "BUILTIN_VAULT_CALM_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VAULT_CALM_MALE_ID"),
    "BUILTIN_VAULT_LIVELY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VAULT_LIVELY_FEMALE_ID"),
    "BUILTIN_VAULTS": ("openvts_live.storage.builtins", "BUILTIN_VAULTS"),
    "BUILTIN_VOICE_CALM_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VOICE_CALM_MALE_ID"),
    "BUILTIN_VOICE_ENERGETIC_MALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VOICE_ENERGETIC_MALE_ID"),
    "BUILTIN_VOICE_LAZY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VOICE_LAZY_FEMALE_ID"),
    "BUILTIN_VOICE_LIVELY_FEMALE_ID": ("openvts_live.storage.builtins", "BUILTIN_VOICE_LIVELY_FEMALE_ID"),
    "BUILTIN_VOICES": ("openvts_live.storage.builtins", "BUILTIN_VOICES"),
    "BuiltinVaultSeed": ("openvts_live.storage.builtins", "BuiltinVaultSeed"),
    "ensure_builtin_assets": ("openvts_live.storage.builtins", "ensure_builtin_assets"),
    "reset_builtin_persona": ("openvts_live.storage.builtins", "reset_builtin_persona"),
    "reset_builtin_preset": ("openvts_live.storage.builtins", "reset_builtin_preset"),
    "reset_builtin_vault": ("openvts_live.storage.builtins", "reset_builtin_vault"),
    "reset_builtin_voice_pack": ("openvts_live.storage.builtins", "reset_builtin_voice_pack"),
    "AssetRepository": ("openvts_live.storage.repository", "AssetRepository"),
    "BuiltinAssetError": ("openvts_live.storage.repository", "BuiltinAssetError"),
    "VaultAlreadyExistsError": ("openvts_live.storage.repository", "VaultAlreadyExistsError"),
    "BUILTIN_VOICE_IDS": ("openvts_live.storage.voicemixer_catalog", "BUILTIN_VOICE_IDS"),
    "BUILTIN_VOICE_PACKS": ("openvts_live.storage.voicemixer_catalog", "BUILTIN_VOICE_PACKS"),
    "DEFAULT_FEMALE_VOICE_ID": ("openvts_live.storage.voicemixer_catalog", "DEFAULT_FEMALE_VOICE_ID"),
    "DEFAULT_MALE_VOICE_ID": ("openvts_live.storage.voicemixer_catalog", "DEFAULT_MALE_VOICE_ID"),
    "DEFAULT_VOICEMIXER_PRESET_ID": ("openvts_live.storage.voicemixer_catalog", "DEFAULT_VOICEMIXER_PRESET_ID"),
    "VOICEMIXER_PRESET_IDS": ("openvts_live.storage.voicemixer_catalog", "VOICEMIXER_PRESET_IDS"),
    "VOICEMIXER_PRESETS": ("openvts_live.storage.voicemixer_catalog", "VOICEMIXER_PRESETS"),
    "VoiceMixerPreset": ("openvts_live.storage.voicemixer_catalog", "VoiceMixerPreset"),
    "filter_voicemixer_presets": ("openvts_live.storage.voicemixer_catalog", "filter_voicemixer_presets"),
    "get_voicemixer_preset": ("openvts_live.storage.voicemixer_catalog", "get_voicemixer_preset"),
    "is_voicemixer_preset_id": ("openvts_live.storage.voicemixer_catalog", "is_voicemixer_preset_id"),
    "resolve_legacy_voice_id": ("openvts_live.storage.voicemixer_catalog", "resolve_legacy_voice_id"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


if TYPE_CHECKING:  # noqa: F401
    from openvts_live.storage.builtins import (
        BUILTIN_PERSONA_CALM_MALE_ID as BUILTIN_PERSONA_CALM_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PERSONA_ENERGETIC_MALE_ID as BUILTIN_PERSONA_ENERGETIC_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PERSONA_LAZY_FEMALE_ID as BUILTIN_PERSONA_LAZY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PERSONA_LIVELY_FEMALE_ID as BUILTIN_PERSONA_LIVELY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import BUILTIN_PERSONAS as BUILTIN_PERSONAS
    from openvts_live.storage.builtins import (
        BUILTIN_PRESET_CALM_MALE_ID as BUILTIN_PRESET_CALM_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PRESET_ENERGETIC_MALE_ID as BUILTIN_PRESET_ENERGETIC_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PRESET_LAZY_FEMALE_ID as BUILTIN_PRESET_LAZY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_PRESET_LIVELY_FEMALE_ID as BUILTIN_PRESET_LIVELY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import BUILTIN_PRESETS as BUILTIN_PRESETS
    from openvts_live.storage.builtins import (
        BUILTIN_VAULT_CALM_MALE_ID as BUILTIN_VAULT_CALM_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_VAULT_LIVELY_FEMALE_ID as BUILTIN_VAULT_LIVELY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import BUILTIN_VAULTS as BUILTIN_VAULTS
    from openvts_live.storage.builtins import (
        BUILTIN_VOICE_CALM_MALE_ID as BUILTIN_VOICE_CALM_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_VOICE_ENERGETIC_MALE_ID as BUILTIN_VOICE_ENERGETIC_MALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_VOICE_LAZY_FEMALE_ID as BUILTIN_VOICE_LAZY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import (
        BUILTIN_VOICE_LIVELY_FEMALE_ID as BUILTIN_VOICE_LIVELY_FEMALE_ID,
    )
    from openvts_live.storage.builtins import BUILTIN_VOICES as BUILTIN_VOICES
    from openvts_live.storage.builtins import BuiltinVaultSeed as BuiltinVaultSeed
    from openvts_live.storage.builtins import ensure_builtin_assets as ensure_builtin_assets
    from openvts_live.storage.builtins import reset_builtin_persona as reset_builtin_persona
    from openvts_live.storage.builtins import reset_builtin_preset as reset_builtin_preset
    from openvts_live.storage.builtins import reset_builtin_vault as reset_builtin_vault
    from openvts_live.storage.builtins import (
        reset_builtin_voice_pack as reset_builtin_voice_pack,
    )
    from openvts_live.storage.repository import AssetRepository as AssetRepository
    from openvts_live.storage.repository import BuiltinAssetError as BuiltinAssetError
    from openvts_live.storage.repository import (
        VaultAlreadyExistsError as VaultAlreadyExistsError,
    )
    from openvts_live.storage.voicemixer_catalog import BUILTIN_VOICE_IDS as BUILTIN_VOICE_IDS
    from openvts_live.storage.voicemixer_catalog import BUILTIN_VOICE_PACKS as BUILTIN_VOICE_PACKS
    from openvts_live.storage.voicemixer_catalog import (
        DEFAULT_FEMALE_VOICE_ID as DEFAULT_FEMALE_VOICE_ID,
    )
    from openvts_live.storage.voicemixer_catalog import (
        DEFAULT_MALE_VOICE_ID as DEFAULT_MALE_VOICE_ID,
    )
    from openvts_live.storage.voicemixer_catalog import (
        DEFAULT_VOICEMIXER_PRESET_ID as DEFAULT_VOICEMIXER_PRESET_ID,
    )
    from openvts_live.storage.voicemixer_catalog import (
        VOICEMIXER_PRESET_IDS as VOICEMIXER_PRESET_IDS,
    )
    from openvts_live.storage.voicemixer_catalog import VOICEMIXER_PRESETS as VOICEMIXER_PRESETS
    from openvts_live.storage.voicemixer_catalog import VoiceMixerPreset as VoiceMixerPreset
    from openvts_live.storage.voicemixer_catalog import (
        filter_voicemixer_presets as filter_voicemixer_presets,
    )
    from openvts_live.storage.voicemixer_catalog import (
        get_voicemixer_preset as get_voicemixer_preset,
    )
    from openvts_live.storage.voicemixer_catalog import (
        is_voicemixer_preset_id as is_voicemixer_preset_id,
    )
    from openvts_live.storage.voicemixer_catalog import (
        resolve_legacy_voice_id as resolve_legacy_voice_id,
    )
