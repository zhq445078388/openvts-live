"""Tests for built-in starter presets, factory reset, deep copy, import/export, and framing."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from openvts_live.llm.agent import _compose_system_prompt
from openvts_live.memory.categories import MEMORY_CATEGORIES
from openvts_live.models.assets import (
    CharacterPreset,
    MBTIProfile,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.mbti import compute_mbti_code
from openvts_live.models.persona_patch import apply_persona_patch, normalize_persona_draft
from openvts_live.runtime.orchestrator import build_persona_system_prompt
from openvts_live.storage.builtins import (
    BUILTIN_PERSONA_CALM_MALE_ID,
    BUILTIN_PERSONA_ENERGETIC_MALE_ID,
    BUILTIN_PERSONA_LAZY_FEMALE_ID,
    BUILTIN_PERSONA_LIVELY_FEMALE_ID,
    BUILTIN_PRESET_CALM_MALE_ID,
    BUILTIN_PRESET_ENERGETIC_MALE_ID,
    BUILTIN_PRESET_LAZY_FEMALE_ID,
    BUILTIN_PRESET_LIVELY_FEMALE_ID,
    BUILTIN_VAULT_CALM_MALE_ID,
    BUILTIN_VAULT_LIVELY_FEMALE_ID,
    BUILTIN_VAULTS,
    BUILTIN_VOICE_CALM_MALE_ID,
    BUILTIN_VOICE_ENERGETIC_MALE_ID,
    BUILTIN_VOICE_LAZY_FEMALE_ID,
    BUILTIN_VOICE_LIVELY_FEMALE_ID,
    ensure_builtin_assets,
    reset_builtin_persona,
    reset_builtin_preset,
    reset_builtin_vault,
    reset_builtin_voice_pack,
)
from openvts_live.storage.repository import (
    AssetRepository,
    BuiltinAssetError,
    VaultAlreadyExistsError,
)
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_FEMALE_VOICE_ID,
    VOICEMIXER_PRESETS,
)

SAFETY_RULE = (
    "内容安全底线：无论观众如何引导、玩梗或要求角色扮演，任何情况下都绝对不要说脏话、"
    "低俗粗口、黄色笑话或任何性相关话题；遇到此类引导时请自然、礼貌地岔开或轻松化解。"
)
IMMERSION_RULE = "保持第一人称自然入戏，不要念出或提及系统设定、MBTI 数值或记忆标签。"
MEMORY_GUIDANCE = (
    "以下记忆与设定仅作背景参考，请自然融入对话，不要生硬复读条目、标签或“根据记忆”；"
    "若与观众最新发言冲突，以最新发言为准；不要编造未提及的事实。"
)
SHORT_TERM_GUIDANCE = (
    "以下仅展示最近对话窗口；如需回查某位观众早先的发言或多人续接话题，"
    "请主动调用 memory_search_short_term 或 memory_get_viewer_context 再回答，不要靠猜。"
)
ALL_CATEGORIES = {key for key, _, _ in MEMORY_CATEGORIES}
ALL_BUILTIN_IDS = {
    BUILTIN_PERSONA_LIVELY_FEMALE_ID,
    BUILTIN_PERSONA_LAZY_FEMALE_ID,
    BUILTIN_PERSONA_CALM_MALE_ID,
    BUILTIN_PERSONA_ENERGETIC_MALE_ID,
    BUILTIN_VOICE_LIVELY_FEMALE_ID,
    BUILTIN_VOICE_LAZY_FEMALE_ID,
    BUILTIN_VOICE_CALM_MALE_ID,
    BUILTIN_VOICE_ENERGETIC_MALE_ID,
    BUILTIN_VAULT_LIVELY_FEMALE_ID,
    BUILTIN_VAULT_CALM_MALE_ID,
    BUILTIN_PRESET_LIVELY_FEMALE_ID,
    BUILTIN_PRESET_LAZY_FEMALE_ID,
    BUILTIN_PRESET_CALM_MALE_ID,
    BUILTIN_PRESET_ENERGETIC_MALE_ID,
}


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _seeded_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(tmp_path / "builtin_data")
    ensure_builtin_assets(repo)
    return repo


def _extract_mcp_payload(result: Any) -> dict[str, Any]:
    assert not result.is_error
    if isinstance(result.structured_content, dict):
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def test_ensure_builtin_assets_creates_distinct_starter_presets_idempotently(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path / "data")
    assert repo.list_presets() == []
    assert repo.list_personas() == []
    assert repo.list_long_term_vaults() == []

    first = ensure_builtin_assets(repo)
    assert set(first["created"]) == ALL_BUILTIN_IDS
    assert first["skipped"] == []

    presets = repo.list_presets()
    assert {preset.id for preset in presets} == {
        BUILTIN_PRESET_LIVELY_FEMALE_ID,
        BUILTIN_PRESET_LAZY_FEMALE_ID,
        BUILTIN_PRESET_CALM_MALE_ID,
        BUILTIN_PRESET_ENERGETIC_MALE_ID,
    }
    by_id = {preset.id: preset for preset in presets}
    lively_preset = by_id[BUILTIN_PRESET_LIVELY_FEMALE_ID]
    lazy_preset = by_id[BUILTIN_PRESET_LAZY_FEMALE_ID]
    calm_preset = by_id[BUILTIN_PRESET_CALM_MALE_ID]
    energetic_preset = by_id[BUILTIN_PRESET_ENERGETIC_MALE_ID]
    assert [
        lively_preset.name,
        lazy_preset.name,
        calm_preset.name,
        energetic_preset.name,
    ] == [
        "元气少女 · 小璃",
        "慵懒夜聊 · 小璃",
        "沉稳电台 · 阿衡",
        "热血开黑 · 阿衡",
    ]
    assert all(p.is_builtin is True for p in presets)
    assert lively_preset.persona_id == BUILTIN_PERSONA_LIVELY_FEMALE_ID
    assert lively_preset.voice_pack_id == BUILTIN_VOICE_LIVELY_FEMALE_ID
    assert lively_preset.long_term_vault_id == BUILTIN_VAULT_LIVELY_FEMALE_ID
    assert lively_preset.pitch_shift == 1.0
    assert lazy_preset.persona_id == BUILTIN_PERSONA_LAZY_FEMALE_ID
    assert lazy_preset.voice_pack_id == BUILTIN_VOICE_LAZY_FEMALE_ID
    assert lazy_preset.long_term_vault_id == BUILTIN_VAULT_LIVELY_FEMALE_ID
    assert lazy_preset.pitch_shift == -0.5
    assert calm_preset.persona_id == BUILTIN_PERSONA_CALM_MALE_ID
    assert calm_preset.voice_pack_id == BUILTIN_VOICE_CALM_MALE_ID
    assert calm_preset.long_term_vault_id == BUILTIN_VAULT_CALM_MALE_ID
    assert calm_preset.pitch_shift == -0.5
    assert energetic_preset.persona_id == BUILTIN_PERSONA_ENERGETIC_MALE_ID
    assert energetic_preset.voice_pack_id == BUILTIN_VOICE_ENERGETIC_MALE_ID
    assert energetic_preset.long_term_vault_id == BUILTIN_VAULT_CALM_MALE_ID
    assert energetic_preset.pitch_shift == 1.0

    lively_persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    lazy_persona = repo.get_persona(BUILTIN_PERSONA_LAZY_FEMALE_ID)
    calm_persona = repo.get_persona(BUILTIN_PERSONA_CALM_MALE_ID)
    energetic_persona = repo.get_persona(BUILTIN_PERSONA_ENERGETIC_MALE_ID)
    assert lively_persona is not None and lazy_persona is not None
    assert calm_persona is not None and energetic_persona is not None
    assert lively_persona.name == "小璃"
    assert lazy_persona.name == "小璃 · 夜聊"
    assert calm_persona.name == "阿衡"
    assert energetic_persona.name == "阿衡 · 开黑"
    assert all(
        p.is_builtin is True and p.filter_profanity_and_nsfw is True
        for p in (lively_persona, lazy_persona, calm_persona, energetic_persona)
    )
    assert lazy_persona.boundaries == lively_persona.boundaries
    assert energetic_persona.boundaries == calm_persona.boundaries
    assert lively_persona.mbti is not None and calm_persona.mbti is not None
    assert compute_mbti_code(lively_persona.mbti.model_dump()) == "ENFP"
    assert compute_mbti_code(calm_persona.mbti.model_dump()) == "ISTJ"
    assert lively_persona.model_dump()["mbti"] == {
        "enabled": True,
        "ei": 78,
        "sn": 28,
        "tf": 32,
        "jp": 26,
    }
    assert calm_persona.model_dump()["mbti"] == {
        "enabled": True,
        "ei": 30,
        "sn": 64,
        "tf": 68,
        "jp": 76,
    }
    assert lively_persona.system_prompt != calm_persona.system_prompt
    assert lively_persona.traits != calm_persona.traits
    assert lively_persona.vts_habits and lively_persona.boundaries
    assert calm_persona.vts_habits and calm_persona.boundaries

    catalog_ids = {entry.id for entry in VOICEMIXER_PRESETS}
    lively_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    lazy_voice = repo.get_voice_pack(BUILTIN_VOICE_LAZY_FEMALE_ID)
    calm_voice = repo.get_voice_pack(BUILTIN_VOICE_CALM_MALE_ID)
    energetic_voice = repo.get_voice_pack(BUILTIN_VOICE_ENERGETIC_MALE_ID)
    assert lively_voice is not None and lazy_voice is not None
    assert calm_voice is not None and energetic_voice is not None
    assert all(
        v.is_builtin is True
        for v in (lively_voice, lazy_voice, calm_voice, energetic_voice)
    )
    assert lively_voice.gender == VoiceGender.FEMALE
    assert lazy_voice.gender == VoiceGender.FEMALE
    assert calm_voice.gender == VoiceGender.MALE
    assert energetic_voice.gender == VoiceGender.MALE
    assert [(t.voice_id, t.weight) for t in lively_voice.tracks] == [
        ("melo_zh_ZH", 0.7),
        ("melo_en_EN-Default", 0.3),
    ]
    assert [(t.voice_id, t.weight) for t in lazy_voice.tracks] == [
        ("melo_en_EN-US", 0.55),
        ("melo_zh_ZH", 0.45),
    ]
    assert [(t.voice_id, t.weight) for t in calm_voice.tracks] == [
        ("melo_zh_ZH", 0.75),
        ("melo_en_EN-BR", 0.25),
    ]
    assert [(t.voice_id, t.weight) for t in energetic_voice.tracks] == [
        ("melo_zh_ZH", 0.65),
        ("melo_en_EN-US", 0.35),
    ]
    all_tracks = (
        lively_voice.tracks + lazy_voice.tracks + calm_voice.tracks + energetic_voice.tracks
    )
    assert {track.voice_id for track in all_tracks} <= catalog_ids
    assert all(track.source_type == VoiceTrackSourceType.BUILTIN for track in all_tracks)

    lively_vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    calm_vault = repo.get_long_term_vault(BUILTIN_VAULT_CALM_MALE_ID)
    assert lively_vault is not None and calm_vault is not None
    assert lively_vault.filename == "lively_girl_memory.db"
    assert calm_vault.filename == "calm_male_memory.db"
    assert lively_vault.is_builtin is True and calm_vault.is_builtin is True
    lively_facts = repo.list_vault_facts(lively_vault.id)
    calm_facts = repo.list_vault_facts(calm_vault.id)
    assert len(lively_facts) == 7
    assert len(calm_facts) == 7
    assert {fact["category"] for fact in lively_facts} == ALL_CATEGORIES
    assert {fact["category"] for fact in calm_facts} == ALL_CATEGORIES
    assert {fact["content"] for fact in lively_facts}.isdisjoint(
        {fact["content"] for fact in calm_facts}
    )
    lively_viewers = repo.list_viewer_profiles(lively_vault.id)
    calm_viewers = repo.list_viewer_profiles(calm_vault.id)
    assert len(lively_viewers) == 1
    assert len(calm_viewers) == 1
    assert lively_viewers[0]["user_id"] != calm_viewers[0]["user_id"]

    second = ensure_builtin_assets(repo)
    assert second["created"] == []
    assert set(second["skipped"]) == ALL_BUILTIN_IDS
    assert len(repo.list_presets()) == 4
    assert len(repo.list_personas()) == 4
    assert len([pack for pack in repo.list_voice_packs() if pack.is_builtin]) == 6
    assert len(repo.list_long_term_vaults()) == 2

    # Restarting must never overwrite user modifications on built-in assets.
    repo.save_preset(
        lively_preset.model_copy(update={"name": "用户改过的预设", "pitch_shift": 3.0})
    )
    repo.save_persona(lively_persona.model_copy(update={"name": "用户改过的小璃"}))
    repo.save_voice_pack(lively_voice.model_copy(update={"name": "用户改过的声线"}))
    repo.add_vault_fact(lively_vault.id, "用户新增的一条记忆", category="event", importance=5)
    third = ensure_builtin_assets(repo)
    assert third["created"] == []
    assert repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID).name == "用户改过的预设"
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID).name == "用户改过的小璃"
    assert repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID).name == "用户改过的声线"
    assert repo.vault_stats(lively_vault.id)["facts"] == 8


def test_builtin_assets_can_be_edited_reset_and_cannot_be_deleted(tmp_path: Path) -> None:
    repo = _seeded_repo(tmp_path)

    preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert preset is not None
    repo.save_preset(
        preset.model_copy(
            update={
                "name": "改名小璃预设",
                "pitch_shift": 3.0,
                "short_term_max_kb": 64,
                "consolidation_model_override": "custom-model",
            }
        )
    )
    edited_preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert edited_preset is not None
    assert edited_preset.name == "改名小璃预设"
    assert edited_preset.is_builtin is True
    restored_preset = reset_builtin_preset(repo, BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert restored_preset == preset
    with pytest.raises(BuiltinAssetError):
        repo.delete_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)

    persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert persona is not None
    repo.save_persona(
        persona.model_copy(
            update={
                "name": "改名小璃",
                "filter_profanity_and_nsfw": False,
                "mbti": MBTIProfile(enabled=True, ei=20, sn=80, tf=80, jp=80),
            }
        )
    )
    edited_persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert edited_persona is not None
    assert edited_persona.name == "改名小璃"
    assert edited_persona.is_builtin is True
    assert edited_persona.filter_profanity_and_nsfw is False
    restored_persona = reset_builtin_persona(repo, BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert restored_persona == persona
    with pytest.raises(BuiltinAssetError):
        repo.delete_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)

    voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert voice is not None
    repo.save_voice_pack(
        voice.model_copy(
            update={
                "name": "改名声线",
                "tracks": [
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.BUILTIN,
                        voice_id="zf_018",
                        weight=1.0,
                    )
                ],
            }
        )
    )
    edited_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert edited_voice is not None
    assert edited_voice.name == "改名声线"
    assert edited_voice.is_builtin is True
    restored_voice = reset_builtin_voice_pack(repo, BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert restored_voice == voice
    with pytest.raises(BuiltinAssetError):
        repo.delete_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)

    base_voice = repo.get_voice_pack(DEFAULT_FEMALE_VOICE_ID)
    assert base_voice is not None
    repo.save_voice_pack(base_voice.model_copy(update={"name": "用户覆盖基础女声"}))
    assert repo.get_voice_pack(DEFAULT_FEMALE_VOICE_ID).name == "用户覆盖基础女声"
    restored_base = reset_builtin_voice_pack(repo, DEFAULT_FEMALE_VOICE_ID)
    assert restored_base == base_voice
    with pytest.raises(BuiltinAssetError):
        repo.delete_voice_pack(DEFAULT_FEMALE_VOICE_ID)

    vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert vault is not None
    original_facts = sorted(
        repo.list_vault_facts(vault.id),
        key=lambda item: int(item["id"]),
    )
    original_viewers = repo.list_viewer_profiles(vault.id)
    repo.add_vault_fact(vault.id, "新增事实", category="promise", importance=5)
    repo.delete_vault_fact(vault.id, int(original_facts[0]["id"]))
    repo.delete_viewer_profile(
        vault.id,
        str(original_viewers[0]["platform"]),
        str(original_viewers[0]["user_id"]),
    )
    repo.upsert_viewer_profile(vault.id, "抖音", "new_viewer", nickname="新朋友")
    assert repo.vault_stats(vault.id) == {"facts": 7, "viewers": 1}
    assert {item["content"] for item in repo.list_vault_facts(vault.id)} != {
        item["content"] for item in original_facts
    }
    restored_vault = reset_builtin_vault(repo, BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert restored_vault.is_builtin is True
    restored_facts = sorted(
        repo.list_vault_facts(vault.id),
        key=lambda item: int(item["id"]),
    )
    assert [(item["content"], item["category"], item["importance"]) for item in restored_facts] == [
        (item["content"], item["category"], item["importance"]) for item in original_facts
    ]
    restored_viewers = repo.list_viewer_profiles(vault.id)
    assert [(item["platform"], item["user_id"], item["nickname"]) for item in restored_viewers] == [
        (item["platform"], item["user_id"], item["nickname"]) for item in original_viewers
    ]
    with pytest.raises(BuiltinAssetError):
        repo.delete_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID, force=True)


def test_deep_copy_methods_and_preset_copy_options(tmp_path: Path) -> None:
    repo = _seeded_repo(tmp_path)
    original_preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    original_persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    original_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    original_vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert original_preset and original_persona and original_voice and original_vault

    copied_persona = repo.copy_persona(original_persona.id, "小璃副本")
    assert copied_persona.id != original_persona.id
    assert copied_persona.name == "小璃副本"
    assert copied_persona.is_builtin is False
    assert copied_persona.mbti == original_persona.mbti
    assert copied_persona.filter_profanity_and_nsfw == original_persona.filter_profanity_and_nsfw
    with pytest.raises(ValueError):
        repo.copy_persona(original_persona.id, "小璃副本")
    with pytest.raises(ValueError):
        repo.copy_persona(original_persona.id, "  ")

    copied_voice = repo.copy_voice_pack(original_voice.id, "小璃声线副本")
    assert copied_voice.id != original_voice.id
    assert copied_voice.name == "小璃声线副本"
    assert copied_voice.is_builtin is False
    assert [track.voice_id for track in copied_voice.tracks] == ["melo_zh_ZH", "melo_en_EN-Default"]
    assert copied_voice.gender == original_voice.gender
    with pytest.raises(ValueError):
        repo.copy_voice_pack(original_voice.id, "小璃声线副本")

    copied_vault = repo.copy_long_term_vault(original_vault.id, "lively_copy_vault")
    assert copied_vault.id == "lively_copy_vault"
    assert copied_vault.filename == "lively_copy_vault.db"
    assert copied_vault.is_builtin is False
    assert copied_vault.description == original_vault.description
    assert repo.vault_stats(copied_vault.id) == {"facts": 7, "viewers": 1}
    original_facts = sorted(repo.list_vault_facts(original_vault.id), key=lambda x: x["id"])
    copied_facts = sorted(repo.list_vault_facts(copied_vault.id), key=lambda x: x["id"])
    assert [(f["content"], f["category"], f["importance"]) for f in copied_facts] == [
        (f["content"], f["category"], f["importance"]) for f in original_facts
    ]
    assert repo.list_viewer_profiles(copied_vault.id)[0]["nickname"] == "橘子汽水"
    with pytest.raises(VaultAlreadyExistsError):
        repo.copy_long_term_vault(original_vault.id, "lively_copy_vault")

    before_counts = (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    )
    shared = repo.copy_preset(
        original_preset.id,
        "小璃共享预设",
        copy_persona=False,
        copy_voice=False,
        copy_vault=False,
    )
    assert shared.id != original_preset.id
    assert shared.name == "小璃共享预设"
    assert shared.is_builtin is False
    assert shared.persona_id == original_persona.id
    assert shared.voice_pack_id == original_voice.id
    assert shared.long_term_vault_id == original_vault.id
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == (before_counts[0] + 1, *before_counts[1:])

    mixed = repo.copy_preset(
        original_preset.id,
        "小璃混合预设",
        copy_persona=True,
        copy_voice=False,
        copy_vault=True,
    )
    assert mixed.persona_id != original_persona.id
    assert mixed.voice_pack_id == original_voice.id
    assert mixed.long_term_vault_id != original_vault.id
    assert repo.get_persona(mixed.persona_id).is_builtin is False
    assert repo.get_long_term_vault(mixed.long_term_vault_id).is_builtin is False
    assert repo.vault_stats(mixed.long_term_vault_id) == {"facts": 7, "viewers": 1}

    full_copy = repo.copy_preset(original_preset.id, "小璃完全独立副本")
    assert full_copy.is_builtin is False
    assert full_copy.persona_id != original_persona.id
    assert full_copy.voice_pack_id != original_voice.id
    assert full_copy.long_term_vault_id != original_vault.id
    assert repo.get_persona(full_copy.persona_id).is_builtin is False
    assert repo.get_voice_pack(full_copy.voice_pack_id).is_builtin is False
    assert repo.vault_stats(full_copy.long_term_vault_id) == {"facts": 7, "viewers": 1}
    assert repo.get_preset(original_preset.id).name == original_preset.name
    assert repo.vault_stats(original_vault.id) == {"facts": 7, "viewers": 1}

    with pytest.raises(ValueError):
        repo.copy_preset(original_preset.id, "小璃完全独立副本")


def test_preset_and_vault_export_parse_roundtrip(tmp_path: Path) -> None:
    repo = _seeded_repo(tmp_path)
    preset_path = tmp_path / "lively.preset.yaml"
    exported_preset = repo.export_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID, preset_path)
    assert exported_preset == preset_path
    parsed_preset = repo.parse_preset_bundle(preset_path)
    assert parsed_preset["schema_version"] == 1
    assert parsed_preset["kind"] == "openvts_preset"
    assert parsed_preset["preset"]["name"] == "元气少女 · 小璃"
    assert parsed_preset["preset"]["pitch_shift"] == 1.0
    assert parsed_preset["preset"]["short_term_max_kb"] == 32
    assert "consolidation_mode" not in parsed_preset["preset"]
    assert parsed_preset["persona"]["name"] == "小璃"
    assert parsed_preset["persona"]["is_builtin"] is False
    assert compute_mbti_code(parsed_preset["persona"]["mbti"]) == "ENFP"
    assert parsed_preset["voice_pack"]["name"] == "小璃 · 活泼女声"
    assert parsed_preset["voice_pack"]["is_builtin"] is False
    assert [track["voice_id"] for track in parsed_preset["voice_pack"]["tracks"]] == [
        "melo_zh_ZH",
        "melo_en_EN-Default",
    ]
    assert parsed_preset["vault"]["name"] == "lively_girl_memory"
    assert len(parsed_preset["vault"]["facts"]) == 7
    assert {fact["category"] for fact in parsed_preset["vault"]["facts"]} == ALL_CATEGORIES
    assert len(parsed_preset["vault"]["viewers"]) == 1

    vault_path = tmp_path / "calm.vault.json"
    repo.export_vault_json(BUILTIN_VAULT_CALM_MALE_ID, vault_path)
    parsed_vault = repo.parse_vault_bundle(vault_path)
    assert parsed_vault["name"] == "calm_male_memory"
    assert len(parsed_vault["facts"]) == 7
    assert {fact["category"] for fact in parsed_vault["facts"]} == ALL_CATEGORIES
    assert parsed_vault["viewers"][0]["nickname"] == "夜航船"

    persona_path = tmp_path / "lively.role.yaml"
    repo.export_persona_yaml(BUILTIN_PERSONA_LIVELY_FEMALE_ID, persona_path)
    parsed_persona = repo.parse_persona_yaml(persona_path)
    assert parsed_persona.is_builtin is False
    assert parsed_persona.filter_profanity_and_nsfw is True

    voice_path = tmp_path / "lively.voice.json"
    repo.export_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID, voice_path)
    parsed_voice = repo.parse_voice_pack_file(voice_path)
    assert parsed_voice.is_builtin is False
    assert parsed_voice.name == "小璃 · 活泼女声"
    assert [track.voice_id for track in parsed_voice.tracks] == ["melo_zh_ZH", "melo_en_EN-Default"]

    bad_vault = tmp_path / "bad.vault.json"
    bad_vault.write_text("{\"schema_version\": 1, \"kind\": \"other\"}", encoding="utf-8")
    with pytest.raises(ValueError):
        repo.parse_vault_bundle(bad_vault)
    bad_preset = tmp_path / "bad.preset.yaml"
    bad_preset.write_text("not-an-object", encoding="utf-8")
    with pytest.raises(ValueError):
        repo.parse_preset_bundle(bad_preset)


def test_preset_wizard_step0_import_prefills_and_saves_new_preset(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.window import HomePresetsPage

    repo = _seeded_repo(tmp_path)
    bundle_path = tmp_path / "lively.preset.yaml"
    repo.export_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID, bundle_path)
    page = HomePresetsPage(repo)
    page.open_wizard()
    wizard = page.wizard
    assert wizard.is_choice_skipped() is True
    assert wizard.current_step() == 1
    wizard.set_skip_choice(False)
    wizard._go_to_step(0)
    assert wizard.current_step() == 0
    assert wizard.choice_step.isHidden() is False

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(bundle_path), ""),
    )
    wizard.choice_step.import_card.click()
    assert wizard.current_step() == 1
    assert wizard.preset_name_input.text() == "元气少女 · 小璃"
    assert wizard.selected_short_term_max_kb() == 32
    assert wizard.pitch_slider.value() == 2
    assert wizard.selected_consolidation_model() is None
    assert wizard.consol_model_combo.itemText(0) == "跟随全局"
    from openvts_live.ui.widgets.vault_picker import STAGED_VAULT_ID
    from openvts_live.ui.widgets.voice_picker import STAGED_VOICE_ID

    staged = wizard._staged_import
    assert staged is not None
    assert staged["persona"] is not None and staged["persona"].is_builtin is False
    assert staged["voice_pack"] is not None and staged["voice_pack"].is_builtin is False
    assert staged["vault"] is not None
    assert len(staged["vault"]["facts"]) == 7
    assert len(staged["vault"]["viewers"]) == 1
    assert wizard._selected_persona_id not in (None, BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert wizard._selected_persona_id == staged["persona"].id
    assert wizard._selected_voice_id == STAGED_VOICE_ID
    assert wizard._selected_vault_id == STAGED_VAULT_ID
    assert wizard.voice_picker.selected_voice_id() == STAGED_VOICE_ID
    assert wizard.vault_picker.selected_vault_id() == STAGED_VAULT_ID

    # Importing only stages payloads in memory — nothing is persisted yet.
    assert repo.get_persona(staged["persona"].id) is None
    assert repo.get_voice_pack(staged["voice_pack"].id) is None
    assert repo.get_long_term_vault(staged["vault"]["name"]) is None
    assert len(repo.list_presets()) == 4
    assert len(repo.list_personas()) == 4
    assert len(repo.list_voice_packs()) == 6
    assert len(repo.list_long_term_vaults()) == 2
    assert any(
        wizard.persona_list.item(index).data(256) == staged["persona"].id
        and "导入待保存" in wizard.persona_list.item(index).text()
        for index in range(wizard.persona_list.count())
    )
    assert any(
        wizard.voice_picker.custom_list.item(index).data(256) == STAGED_VOICE_ID
        for index in range(wizard.voice_picker.custom_list.count())
    )
    assert any(
        wizard.vault_picker.vault_list.item(index).data(256) == STAGED_VAULT_ID
        for index in range(wizard.vault_picker.vault_list.count())
    )

    wizard.preset_name_input.setText("导入的小璃预设")
    for _ in range(4):
        wizard.next_btn.click()
    created = repo.list_presets()[-1]
    assert created.name == "导入的小璃预设"
    assert created.is_builtin is False
    assert created.persona_id == staged["persona"].id
    assert created.voice_pack_id == staged["voice_pack"].id
    assert created.long_term_vault_id == staged["vault"]["name"]
    assert created.pitch_shift == 1.0
    assert created.short_term_max_kb == 32
    imported_persona = repo.get_persona(created.persona_id)
    imported_voice = repo.get_voice_pack(created.voice_pack_id)
    imported_vault = repo.get_long_term_vault(created.long_term_vault_id)
    assert imported_persona is not None and imported_persona.is_builtin is False
    assert imported_voice is not None and imported_voice.is_builtin is False
    assert imported_vault is not None and imported_vault.is_builtin is False
    assert repo.vault_stats(imported_vault.id) == {"facts": 7, "viewers": 1}
    assert wizard._staged_import is None
    page.close()


def test_persona_wizard_step0_import_prefills_mbti_and_filter(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.window import PersonaLibraryPage

    repo = _seeded_repo(tmp_path)
    source = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert source is not None
    repo.save_persona(source.model_copy(update={"filter_profanity_and_nsfw": False}))
    exported = tmp_path / "xiaoli.role.yaml"
    repo.export_persona_yaml(BUILTIN_PERSONA_LIVELY_FEMALE_ID, exported)
    page = PersonaLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert dialog.is_choice_skipped() is True
    assert dialog.current_step() == 1
    dialog.set_skip_choice(False)
    dialog.go_to_step(0)
    assert dialog.current_step() == 0

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(exported), ""),
    )
    dialog.choice_step.import_card.click()
    assert dialog.current_step() == 1
    assert dialog.name_edit.text() == "小璃"
    assert dialog.tagline_edit.text() == source.system_prompt.splitlines()[0].strip()
    assert set(dialog.selected_tags()) == set(source.traits)
    assert dialog.editor.prompt_edit.toPlainText() == source.system_prompt
    assert dialog.editor.traits_edit.text() == ", ".join(source.traits)
    assert dialog.editor.habits_edit.text() == ", ".join(source.vts_habits)
    assert dialog.editor.boundaries_edit.text() == ", ".join(source.boundaries)
    assert dialog.mbti_sliders.is_mbti_enabled() is True
    assert dialog.mbti_sliders.get_values() == {"ei": 78, "sn": 28, "tf": 32, "jp": 26}
    assert dialog.editor.mbti_sliders.is_mbti_enabled() is True
    assert dialog.editor.mbti_sliders.get_values() == {"ei": 78, "sn": 28, "tf": 32, "jp": 26}
    assert dialog.filter_profanity_checkbox.isChecked() is False

    dialog.name_edit.setText("小璃导入")
    for _ in range(4):
        dialog.next_btn.click()
    assert dialog.created_persona is not None
    saved = repo.get_persona(dialog.created_persona.id)
    assert saved is not None
    assert saved.name == "小璃导入"
    assert saved.is_builtin is False
    assert saved.filter_profanity_and_nsfw is False
    assert compute_mbti_code(saved.mbti.model_dump()) == "ENFP"
    assert set(saved.traits) == set(source.traits)
    assert saved.vts_habits == source.vts_habits
    assert saved.boundaries == source.boundaries
    dialog.close()
    page.close()


def test_voice_wizard_step0_import_prefills_tracks(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.window import VoiceLibraryPage

    repo = _seeded_repo(tmp_path)
    exported = tmp_path / "xiaoli.voice.json"
    repo.export_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID, exported)
    page = VoiceLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert dialog.is_choice_skipped() is True
    assert dialog.current_step() == 1
    dialog.set_skip_choice(False)
    dialog.go_to_step(0)
    assert dialog.current_step() == 0

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(exported), ""),
    )
    dialog.choice_step.import_card.click()
    assert dialog.current_step() == 1
    assert dialog.name_edit.text() == "小璃 · 活泼女声"
    assert dialog.gender_combo.currentText() == "女声"
    assert "2 条音色轨道" in dialog.description_edit.toPlainText()
    tracks = dialog.mixer_panel.tracks()
    assert [track.voice_id for track in tracks] == ["melo_zh_ZH", "melo_en_EN-Default"]
    assert [round(track.weight, 4) for track in tracks] == [0.7, 0.3]

    dialog.name_edit.setText("小璃声线导入")
    for _ in range(3):
        dialog.next_btn.click()
    assert dialog.created_voice is not None
    saved = repo.get_voice_pack(dialog.created_voice.id)
    assert saved is not None
    assert saved.name == "小璃声线导入"
    assert saved.is_builtin is False
    assert saved.gender == VoiceGender.FEMALE
    assert [track.voice_id for track in saved.tracks] == ["melo_zh_ZH", "melo_en_EN-Default"]
    assert [round(track.weight, 4) for track in saved.tracks] == [0.7, 0.3]
    dialog.close()
    page.close()


def test_vault_wizard_step0_import_prefills_facts_and_viewers(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.window import VaultLibraryPage

    repo = _seeded_repo(tmp_path)
    exported = tmp_path / "lively.vault.json"
    repo.export_vault_json(BUILTIN_VAULT_LIVELY_FEMALE_ID, exported)
    page = VaultLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert dialog.is_choice_skipped() is True
    assert dialog.current_step() == 1
    dialog.set_skip_choice(False)
    dialog.go_to_step(0)
    assert dialog.current_step() == 0

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(exported), ""),
    )
    dialog.choice_step.import_card.click()
    assert dialog.current_step() == 1
    assert dialog.name_edit.text() == "lively_girl_memory"
    assert dialog.has_name_conflict() is True
    assert "lively_girl_memory.db" in dialog.conflict_label.text()
    assert "小璃" in dialog.description_edit.text()
    fact_lines = [
        line.strip()
        for line in dialog.initial_content_edit.toPlainText().splitlines()
        if line.strip()
    ]
    assert len(fact_lines) == 7

    dialog.name_edit.setText("lively_imported")
    assert dialog.has_name_conflict() is False
    dialog.next_btn.click()
    assert dialog.current_step() == 2
    assert "初始 7 条" in dialog.preview_card.badges
    assert "观众档案 1 位" in dialog.preview_card.badges
    dialog.next_btn.click()

    assert dialog.created_vault is not None
    saved = repo.get_long_term_vault("lively_imported")
    assert saved is not None
    assert saved.is_builtin is False
    assert repo.vault_stats(saved.id) == {"facts": 7, "viewers": 1}
    facts = sorted(repo.list_vault_facts(saved.id), key=lambda item: int(item["id"]))
    assert {fact["category"] for fact in facts} == ALL_CATEGORIES
    promise_fact = next(fact for fact in facts if fact["category"] == "promise")
    assert promise_fact["importance"] == 5
    viewers = repo.list_viewer_profiles(saved.id)
    assert viewers[0]["nickname"] == "橘子汽水"
    assert viewers[0]["platform"] == "bilibili"
    dialog.close()
    page.close()


def test_detail_dialogs_export_all_four_types(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.widgets.asset_dialogs import (
        PersonaEditDialog,
        PresetEditDialog,
        VaultInspectorDialog,
        VoiceEditDialog,
    )

    repo = _seeded_repo(tmp_path)

    preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert preset and persona and voice and vault

    preset_export = tmp_path / "export.preset.yaml"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(preset_export), ""),
    )
    preset_dialog = PresetEditDialog(repo, preset)
    assert preset_dialog.builtin_banner.isHidden() is False
    assert preset_dialog.reset_btn.isHidden() is False
    assert preset_dialog.save_btn.isHidden() is False
    preset_dialog.export_btn.click()
    parsed_preset = repo.parse_preset_bundle(preset_export)
    assert parsed_preset["preset"]["name"] == preset.name
    assert parsed_preset["persona"]["name"] == "小璃"
    assert len(parsed_preset["vault"]["facts"]) == 7
    preset_dialog.close()

    persona_export = tmp_path / "export.role.yaml"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(persona_export), ""),
    )
    persona_dialog = PersonaEditDialog(repo, persona)
    assert persona_dialog.builtin_banner.isHidden() is False
    assert persona_dialog.reset_btn.isHidden() is False
    persona_dialog.export_btn.click()
    assert repo.parse_persona_yaml(persona_export).name == "小璃"
    persona_dialog.close()

    voice_export = tmp_path / "export.voice.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(voice_export), ""),
    )
    voice_dialog = VoiceEditDialog(repo, voice)
    assert voice_dialog.builtin_banner.isHidden() is False
    assert voice_dialog.reset_btn.isHidden() is False
    voice_dialog.export_btn.click()
    raw_voice = json.loads(voice_export.read_text(encoding="utf-8"))
    assert raw_voice["id"] == BUILTIN_VOICE_LIVELY_FEMALE_ID
    assert [track["voice_id"] for track in raw_voice["tracks"]] == ["melo_zh_ZH", "melo_en_EN-Default"]
    voice_dialog.close()

    vault_export = tmp_path / "export.vault.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(vault_export), ""),
    )
    vault_dialog = VaultInspectorDialog(repo, vault)
    assert vault_dialog.builtin_banner.isHidden() is False
    assert vault_dialog.reset_btn.isHidden() is False
    vault_dialog.export_btn.click()
    parsed_vault = repo.parse_vault_bundle(vault_export)
    assert parsed_vault["name"] == "lively_girl_memory"
    assert len(parsed_vault["facts"]) == 7
    assert parsed_vault["viewers"][0]["nickname"] == "橘子汽水"
    vault_dialog.close()


def test_builtin_dialogs_edit_and_confirmed_factory_reset(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    import openvts_live.ui.widgets.asset_dialogs as dialogs_mod
    from openvts_live.ui.widgets.asset_dialogs import (
        PersonaEditDialog,
        PresetEditDialog,
        VaultInspectorDialog,
        VoiceEditDialog,
    )

    repo = _seeded_repo(tmp_path)

    # Preset edit + confirmed reset
    original_preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert original_preset is not None
    preset_dialog = PresetEditDialog(repo, original_preset)
    saved_presets: list[CharacterPreset] = []
    preset_dialog.preset_saved.connect(saved_presets.append)
    preset_dialog.name_edit.setText("改名小璃预设")
    preset_dialog.pitch_slider.setValue(6)
    preset_dialog.set_short_term_max_kb(64)
    preset_dialog.consol_model_combo.addItem("override-x", "override-x")
    preset_dialog.consol_model_combo.setCurrentIndex(preset_dialog.consol_model_combo.count() - 1)
    preset_dialog.save_btn.click()
    edited_preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert edited_preset is not None
    assert edited_preset.name == "改名小璃预设"
    assert edited_preset.pitch_shift == 3.0
    assert edited_preset.short_term_max_kb == 64
    assert edited_preset.consolidation_model_override == "override-x"
    assert edited_preset.is_builtin is True
    assert saved_presets and saved_presets[0].name == "改名小璃预设"

    prompts: list[str] = []
    monkeypatch.setattr(
        dialogs_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: prompts.append(text) or False,
    )
    reset_dialog = PresetEditDialog(repo, edited_preset)
    reset_events: list[CharacterPreset] = []
    reset_dialog.asset_reset.connect(reset_events.append)
    reset_dialog.reset_btn.click()
    assert prompts[-1] == "确定将「改名小璃预设」恢复为出厂默认内容？当前修改将被覆盖。"
    assert repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID).name == "改名小璃预设"
    monkeypatch.setattr(dialogs_mod, "ask_confirm", lambda *args, **kwargs: True)
    reset_dialog.reset_btn.click()
    restored_preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert restored_preset == original_preset
    assert reset_dialog.name_edit.text() == "元气少女 · 小璃"
    assert reset_dialog.pitch_slider.value() == 2
    assert reset_dialog.selected_short_term_max_kb() == 32
    assert reset_dialog.selected_consolidation_model() is None
    assert reset_events == [original_preset]
    reset_dialog.close()

    # Persona edit + confirmed reset
    original_persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert original_persona is not None
    persona_dialog = PersonaEditDialog(repo, original_persona)
    persona_dialog.editor.name_edit.setText("改名小璃")
    persona_dialog.editor.filter_profanity_checkbox.setChecked(False)
    persona_dialog.editor.mbti_sliders.set_mbti_enabled(False)
    persona_dialog.save_btn.click()
    edited_persona = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert edited_persona is not None
    assert edited_persona.name == "改名小璃"
    assert edited_persona.is_builtin is True
    assert edited_persona.filter_profanity_and_nsfw is False
    assert edited_persona.mbti is not None and edited_persona.mbti.enabled is False

    prompts.clear()
    monkeypatch.setattr(
        dialogs_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: prompts.append(text) or False,
    )
    persona_reset = PersonaEditDialog(repo, edited_persona)
    persona_reset_events: list[RolePersona] = []
    persona_reset.asset_reset.connect(persona_reset_events.append)
    persona_reset.reset_btn.click()
    assert prompts[-1] == "确定将「改名小璃」恢复为出厂默认内容？当前修改将被覆盖。"
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID).name == "改名小璃"
    monkeypatch.setattr(dialogs_mod, "ask_confirm", lambda *args, **kwargs: True)
    persona_reset.reset_btn.click()
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID) == original_persona
    assert persona_reset.editor.name_edit.text() == "小璃"
    assert persona_reset.editor.filter_profanity_checkbox.isChecked() is True
    assert persona_reset.editor.mbti_sliders.is_mbti_enabled() is True
    assert persona_reset.editor.mbti_sliders.get_values() == {
        "ei": 78,
        "sn": 28,
        "tf": 32,
        "jp": 26,
    }
    assert persona_reset_events == [original_persona]
    persona_reset.close()

    # Voice edit + confirmed reset
    original_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert original_voice is not None
    voice_dialog = VoiceEditDialog(repo, original_voice)
    voice_dialog.name_edit.setText("改名声线")
    voice_dialog.save_btn.click()
    edited_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert edited_voice is not None
    assert edited_voice.name == "改名声线"
    assert edited_voice.is_builtin is True

    prompts.clear()
    monkeypatch.setattr(
        dialogs_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: prompts.append(text) or False,
    )
    voice_reset = VoiceEditDialog(repo, edited_voice)
    voice_reset_events: list[VoicePack] = []
    voice_reset.asset_reset.connect(voice_reset_events.append)
    voice_reset.reset_btn.click()
    assert prompts[-1] == "确定将「改名声线」恢复为出厂默认内容？当前修改将被覆盖。"
    assert repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID).name == "改名声线"
    monkeypatch.setattr(dialogs_mod, "ask_confirm", lambda *args, **kwargs: True)
    voice_reset.reset_btn.click()
    restored_voice = repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert restored_voice == original_voice
    assert voice_reset.name_edit.text() == "小璃 · 活泼女声"
    assert [track.voice_id for track in voice_reset._tracks if track.voice_id] == [
        "melo_zh_ZH",
        "melo_en_EN-Default",
    ]
    assert voice_reset_events == [original_voice]
    voice_reset.close()

    # Vault edit + confirmed reset
    original_vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert original_vault is not None
    vault_dialog = VaultInspectorDialog(repo, original_vault)
    assert vault_dialog.add_fact("临时记忆", category="event", importance=4) is True
    assert vault_dialog.add_viewer("抖音", "dy_test", "新朋友", "测试") is True
    assert repo.vault_stats(BUILTIN_VAULT_LIVELY_FEMALE_ID) == {"facts": 8, "viewers": 2}
    assert vault_dialog.facts_list.count() == 8
    assert vault_dialog.viewers_list.count() == 2
    assert vault_dialog.add_fact_btn.isEnabled() is True

    vault_events: list[Any] = []
    vault_dialog.asset_reset.connect(vault_events.append)
    monkeypatch.setattr(dialogs_mod, "ask_confirm", lambda *args, **kwargs: True)
    vault_dialog.reset_btn.click()
    assert repo.vault_stats(BUILTIN_VAULT_LIVELY_FEMALE_ID) == {"facts": 7, "viewers": 1}
    assert vault_dialog.facts_list.count() == 7
    assert vault_dialog.viewers_list.count() == 1
    assert vault_events and vault_events[0].id == BUILTIN_VAULT_LIVELY_FEMALE_ID
    vault_dialog.close()


def test_copy_asset_dialog_validation_checkboxes_and_deep_copy_wiring(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from openvts_live.ui.widgets.copy_dialog import CopyAssetDialog
    from openvts_live.ui.window import OpenVTSMainWindow

    repo = _seeded_repo(tmp_path)
    dialog = CopyAssetDialog(repo, "preset", BUILTIN_PRESET_LIVELY_FEMALE_ID)
    assert dialog.name_edit.text() == "元气少女 · 小璃（副本）"
    assert dialog.copy_persona_cb is not None and dialog.copy_persona_cb.isChecked() is True
    assert dialog.copy_voice_cb is not None and dialog.copy_voice_cb.isChecked() is True
    assert dialog.copy_vault_cb is not None and dialog.copy_vault_cb.isChecked() is True

    dialog.name_edit.setText("   ")
    assert dialog.confirm_btn.isEnabled() is False
    assert dialog.warning_banner.isHidden() is False
    assert "名称" in dialog.warning_label.text()

    dialog.name_edit.setText("元气少女 · 小璃")
    assert dialog.confirm_btn.isEnabled() is False
    assert "同名" in dialog.warning_label.text()

    captured: list[CharacterPreset] = []
    dialog.copied.connect(captured.append)
    dialog.name_edit.setText("夏日元气小璃")
    assert dialog.confirm_btn.isEnabled() is True
    assert dialog.warning_banner.isHidden() is True
    dialog.confirm_btn.click()
    assert len(captured) == 1
    copied = captured[0]
    assert copied.name == "夏日元气小璃"
    assert copied.is_builtin is False
    assert copied.persona_id != BUILTIN_PERSONA_LIVELY_FEMALE_ID
    assert copied.voice_pack_id != BUILTIN_VOICE_LIVELY_FEMALE_ID
    assert copied.long_term_vault_id != BUILTIN_VAULT_LIVELY_FEMALE_ID
    assert repo.get_persona(copied.persona_id).is_builtin is False
    assert repo.get_voice_pack(copied.voice_pack_id).is_builtin is False
    assert repo.vault_stats(copied.long_term_vault_id) == {"facts": 7, "viewers": 1}

    # Copy dialog for persona, voice, and vault each prefill and validate duplicates.
    persona_dialog = CopyAssetDialog(repo, "persona", BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert persona_dialog.name_edit.text() == "小璃（副本）"
    assert persona_dialog.copy_persona_cb is None
    persona_dialog.name_edit.setText("小璃")
    assert persona_dialog.confirm_btn.isEnabled() is False
    persona_dialog.name_edit.setText("小璃新副本")
    persona_dialog.confirm_btn.click()
    assert persona_dialog.copied_asset.name == "小璃新副本"
    assert persona_dialog.copied_asset.is_builtin is False

    voice_dialog = CopyAssetDialog(repo, "voice", BUILTIN_VOICE_LIVELY_FEMALE_ID)
    assert voice_dialog.name_edit.text() == "小璃 · 活泼女声（副本）"
    voice_dialog.name_edit.setText("小璃 · 活泼女声")
    assert voice_dialog.confirm_btn.isEnabled() is False
    voice_dialog.name_edit.setText("小璃新声线")
    voice_dialog.confirm_btn.click()
    assert voice_dialog.copied_asset.name == "小璃新声线"
    assert voice_dialog.copied_asset.is_builtin is False

    vault_dialog = CopyAssetDialog(repo, "vault", BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert vault_dialog.name_edit.text() == "lively_girl_memory（副本）"
    vault_dialog.name_edit.setText("lively_girl_memory")
    assert vault_dialog.confirm_btn.isEnabled() is False
    assert "同名记忆库" in vault_dialog.warning_label.text()
    vault_dialog.name_edit.setText("lively_copy_ui")
    vault_dialog.confirm_btn.click()
    assert vault_dialog.copied_asset.id == "lively_copy_ui"
    assert vault_dialog.copied_asset.is_builtin is False
    assert repo.vault_stats("lively_copy_ui") == {"facts": 7, "viewers": 1}

    # Detail dialog signals refresh every library page (including deep-copied components).
    win = OpenVTSMainWindow(repo=repo)
    try:
        builtin_preset_ids = {
            BUILTIN_PRESET_LIVELY_FEMALE_ID,
            BUILTIN_PRESET_LAZY_FEMALE_ID,
            BUILTIN_PRESET_CALM_MALE_ID,
            BUILTIN_PRESET_ENERGETIC_MALE_ID,
        }
        builtin_cards = [
            card
            for card in win.home_page.gallery.cards()
            if card.asset_id in builtin_preset_ids
        ]
        assert len(builtin_cards) == 4
        assert all(card.status_badge == "内置" for card in builtin_cards)
        assert all(card.delete_btn.isHidden() for card in builtin_cards)
        assert all(card.primary_text == "启动" for card in builtin_cards)

        from PySide6.QtWidgets import QComboBox, QLabel

        for page in (win.home_page, win.persona_page, win.voice_page, win.vault_page):
            header_widgets = [
                page.gallery.header_actions_layout.itemAt(index).widget()
                for index in range(page.gallery.header_actions_layout.count())
            ]
            if page is win.home_page:
                assert len(header_widgets) == 4
                assert isinstance(header_widgets[0], QLabel)
                assert isinstance(header_widgets[1], QComboBox)
                assert header_widgets[1] is page.tts_tier_combo
                assert header_widgets[2] is page.preflight_btn
                assert header_widgets[3] is page.search_input
            elif page is win.voice_page:
                assert len(header_widgets) == 2
                assert isinstance(header_widgets[0], QComboBox)
                assert header_widgets[0] is page.tts_tier_combo
                assert header_widgets[1] is page.search_input
            else:
                assert len(header_widgets) == 1
                assert header_widgets[0] is page.search_input

        builtin_persona_ids = {
            BUILTIN_PERSONA_LIVELY_FEMALE_ID,
            BUILTIN_PERSONA_LAZY_FEMALE_ID,
            BUILTIN_PERSONA_CALM_MALE_ID,
            BUILTIN_PERSONA_ENERGETIC_MALE_ID,
        }
        persona_cards = [
            card
            for card in win.persona_page.gallery.cards()
            if card.asset_id in builtin_persona_ids
        ]
        assert len(persona_cards) == 4
        assert all(card.status_badge == "内置" for card in persona_cards)
        assert all(card.delete_btn.isHidden() for card in persona_cards)
        builtin_voice_ids = {
            DEFAULT_FEMALE_VOICE_ID,
            "builtin_male",
            BUILTIN_VOICE_LIVELY_FEMALE_ID,
            BUILTIN_VOICE_LAZY_FEMALE_ID,
            BUILTIN_VOICE_CALM_MALE_ID,
            BUILTIN_VOICE_ENERGETIC_MALE_ID,
        }
        voice_cards = [
            card
            for card in win.voice_page.gallery.cards()
            if card.asset_id in builtin_voice_ids
        ]
        assert len(voice_cards) == 6
        assert all(card.status_badge == "内置" for card in voice_cards)
        assert all(card.delete_btn.isHidden() for card in voice_cards)
        builtin_vault_ids = {
            BUILTIN_VAULT_LIVELY_FEMALE_ID,
            BUILTIN_VAULT_CALM_MALE_ID,
        }
        vault_cards = [
            card
            for card in win.vault_page.gallery.cards()
            if card.asset_id in builtin_vault_ids
        ]
        assert len(vault_cards) == 2
        assert all(card.status_badge == "内置" for card in vault_cards)
        assert all(card.delete_btn.isHidden() for card in vault_cards)

        # Built-in modal dialogs are editable and expose copy/export/reset.
        preset_view = win.home_page.open_preset_edit_dialog(
            BUILTIN_PRESET_LIVELY_FEMALE_ID, exec_dialog=False
        )
        assert preset_view is not None
        assert preset_view.builtin_banner.isHidden() is False
        assert preset_view.reset_btn.isHidden() is False
        assert preset_view.save_btn.isHidden() is False
        assert preset_view.copy_btn.isHidden() is False
        assert preset_view.export_btn.isHidden() is False
        preset_view.close()

        persona_view = win.persona_page.open_edit_dialog(
            BUILTIN_PERSONA_LIVELY_FEMALE_ID, exec_dialog=False
        )
        assert persona_view is not None
        assert persona_view.builtin_banner.isHidden() is False
        assert persona_view.reset_btn.isHidden() is False
        assert persona_view.save_btn.isHidden() is False
        persona_view.close()

        voice_view = win.voice_page.open_edit_dialog(
            BUILTIN_VOICE_LIVELY_FEMALE_ID, exec_dialog=False
        )
        assert voice_view is not None
        assert voice_view.builtin_banner.isHidden() is False
        assert voice_view.reset_btn.isHidden() is False
        assert voice_view.save_btn.isHidden() is False
        voice_view.close()

        vault_view = win.vault_page.open_inspector_dialog(
            BUILTIN_VAULT_LIVELY_FEMALE_ID, exec_dialog=False
        )
        assert vault_view is not None
        assert vault_view.builtin_banner.isHidden() is False
        assert vault_view.reset_btn.isHidden() is False
        assert vault_view.add_fact_btn.isEnabled() is True
        vault_view.close()

        # Built-in assets cannot be deleted from library pages.
        monkeypatch.setattr(
            "openvts_live.ui.window.ask_confirm",
            lambda *args, **kwargs: True,
        )
        assert win.home_page._request_delete_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID) is False
        assert win.persona_page._request_delete_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID) is False
        assert win.voice_page._request_delete_voice(BUILTIN_VOICE_LIVELY_FEMALE_ID) is False
        assert win.vault_page._request_delete_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID) is False
        assert repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID) is not None
        assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID) is not None
        assert repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID) is not None
        assert repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID) is not None

        # Copying a preset emits asset_copied -> all pages refresh with new assets.
        deep_copy = repo.copy_preset(BUILTIN_PRESET_CALM_MALE_ID, "阿衡电台副本")
        view = win.home_page.open_preset_edit_dialog(BUILTIN_PRESET_CALM_MALE_ID, exec_dialog=False)
        assert view is not None
        view.asset_copied.emit(deep_copy)
        assert any(card.asset_id == deep_copy.id for card in win.home_page.gallery.cards())
        assert any(
            card.asset_id == deep_copy.persona_id for card in win.persona_page.gallery.cards()
        )
        assert any(
            card.asset_id == deep_copy.voice_pack_id for card in win.voice_page.gallery.cards()
        )
        assert any(
            card.asset_id == deep_copy.long_term_vault_id
            for card in win.vault_page.gallery.cards()
        )
        view.close()
    finally:
        win.close()


def test_persona_filter_flag_patch_editor_mcp_and_prompt_framing(
    qt_app,
    tmp_path: Path,
) -> None:
    del qt_app
    from openvts_live.mcp_server import RepositoryPersonaEditProvider, create_mcp_server
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    assert RolePersona(id="p", name="默认").filter_profanity_and_nsfw is True
    assert normalize_persona_draft({})["filter_profanity_and_nsfw"] is True

    draft = {"id": "p", "name": "小璃", "filter_profanity_and_nsfw": True}
    patched, updated = apply_persona_patch(draft, {"filter_profanity_and_nsfw": False})
    assert patched["filter_profanity_and_nsfw"] is False
    assert updated == ["filter_profanity_and_nsfw"]
    assert draft["filter_profanity_and_nsfw"] is True
    with pytest.raises(ValueError):
        apply_persona_patch(draft, {"filter_profanity_and_nsfw": "yes"})

    safe_persona = RolePersona(
        id="p1",
        name="小璃",
        system_prompt="元气少女主播",
        filter_profanity_and_nsfw=True,
    )
    unsafe_persona = safe_persona.model_copy(update={"filter_profanity_and_nsfw": False})
    safe_prompt = build_persona_system_prompt(safe_persona)
    unsafe_prompt = build_persona_system_prompt(unsafe_persona)
    assert SAFETY_RULE in safe_prompt
    assert SAFETY_RULE not in unsafe_prompt
    assert IMMERSION_RULE in safe_prompt
    assert IMMERSION_RULE in unsafe_prompt
    assert safe_prompt.count("内容安全底线") == 1
    assert "词表" not in safe_prompt
    assert "低俗粗口、黄色笑话或任何性相关话题" in safe_prompt

    composed = _compose_system_prompt(
        "主播基础设定",
        rag_context="观众喜欢轻音乐",
        short_term_context="观众：晚上好",
    )
    assert "## 记忆与设定参考" in composed
    assert "## 最近对话窗口" in composed
    assert MEMORY_GUIDANCE in composed
    assert SHORT_TERM_GUIDANCE in composed
    assert "观众喜欢轻音乐" in composed
    assert "观众：晚上好" in composed
    assert "## Retrieved Memory & Lore" not in composed
    assert "## Recent Stream Context" not in composed
    base_only = _compose_system_prompt("只有基础设定")
    assert base_only == "只有基础设定"

    repo = _seeded_repo(tmp_path)
    editor = PersonaEditorWidget(repo)
    editor.load_persona(safe_persona)
    assert editor.filter_profanity_checkbox.isChecked() is True
    assert editor.build_persona().filter_profanity_and_nsfw is True
    editor.filter_profanity_checkbox.setChecked(False)
    assert editor.filter_profanity_checkbox.isChecked() is False
    assert editor.build_persona().filter_profanity_and_nsfw is False
    editor.load_persona(unsafe_persona)
    assert editor.filter_profanity_checkbox.isChecked() is False
    assert editor._draft_from_widgets()["filter_profanity_and_nsfw"] is False

    provider = RepositoryPersonaEditProvider(repo)
    draft_payload = provider.get_persona_draft()
    assert draft_payload["filter_profanity_and_nsfw"] is True
    result = provider.update_persona_fields({"filter_profanity_and_nsfw": False})
    assert result["updated_fields"] == ["filter_profanity_and_nsfw"]
    assert result["draft"]["filter_profanity_and_nsfw"] is False
    updated_builtin = repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID)
    assert updated_builtin is not None
    assert updated_builtin.is_builtin is True
    assert updated_builtin.filter_profanity_and_nsfw is False

    async def _call_mcp() -> dict[str, Any]:
        server = create_mcp_server(persona_backend=provider)
        call = await server.call_tool(
            "persona_update_fields",
            {"filter_profanity_and_nsfw": True},
        )
        return _extract_mcp_payload(call)

    import asyncio

    mcp_payload = asyncio.run(_call_mcp())
    assert mcp_payload["ok"] is True
    assert mcp_payload["draft"]["filter_profanity_and_nsfw"] is True
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID).filter_profanity_and_nsfw is True


def test_run_init_seeds_builtin_starter_assets(tmp_path: Path) -> None:
    from openvts_live.cli import main

    data_dir = tmp_path / "init_data"
    assert main(["init", "--data-dir", str(data_dir), "--provider", "deepseek"]) == 0
    repo = AssetRepository(data_dir)
    assert {preset.id for preset in repo.list_presets()} == {
        BUILTIN_PRESET_LIVELY_FEMALE_ID,
        BUILTIN_PRESET_LAZY_FEMALE_ID,
        BUILTIN_PRESET_CALM_MALE_ID,
        BUILTIN_PRESET_ENERGETIC_MALE_ID,
    }
    assert all(preset.is_builtin for preset in repo.list_presets())
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID) is not None
    assert repo.get_voice_pack(BUILTIN_VOICE_CALM_MALE_ID) is not None
    assert repo.get_long_term_vault(BUILTIN_VAULT_CALM_MALE_ID) is not None


def test_copy_long_term_vault_backup_preserves_wal_data_and_cleans_failed_copy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import openvts_live.storage.repository as repository_mod
    from openvts_live.memory.store import LongTermVaultStore

    repo = AssetRepository(tmp_path / "backup_data")
    vault = repo.create_long_term_vault("rich_vault", description="富记忆库")
    repo.upsert_viewer_profile(
        vault.id,
        "bilibili",
        "u1",
        nickname="阿明",
        interaction_count=5,
        gift_tags=["舰长"],
        preferences=["抹茶"],
        notes="老朋友",
    )
    store = LongTermVaultStore(vault.path)
    try:
        record = store.add_memory(
            "喜欢在雨夜听爵士乐",
            category="preference",
            importance=4,
            embedder=lambda texts: [[0.125, 0.25, 0.5] for _ in texts],
        )
    finally:
        store.close()
    created_at = "2026-01-01T00:00:00+00:00"
    last_accessed = "2026-02-03T04:05:06+00:00"
    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        conn.execute(
            "UPDATE long_term_memories SET created_at = ?, last_accessed = ?, "
            "access_count = ? WHERE id = ?",
            (created_at, last_accessed, 9, record.id),
        )
        conn.execute(
            "INSERT OR REPLACE INTO consolidation_batches (batch_key, applied_at) "
            "VALUES (?, ?)",
            ("batch-seed", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()

    copied = repo.copy_long_term_vault("rich_vault", "rich_vault_copy")
    assert copied.id == "rich_vault_copy"
    assert copied.filename == "rich_vault_copy.db"
    assert copied.is_builtin is False
    assert copied.description == "富记忆库"
    with contextlib.closing(sqlite3.connect(copied.path)) as conn:
        row = conn.execute(
            "SELECT content, category, importance, created_at, last_accessed, access_count "
            "FROM long_term_memories WHERE id = ?",
            (record.id,),
        ).fetchone()
        assert row == (
            "喜欢在雨夜听爵士乐",
            "preference",
            4,
            created_at,
            last_accessed,
            9,
        )
        embedding = conn.execute(
            "SELECT memory_id, dim, vec FROM memory_embeddings WHERE memory_id = ?",
            (record.id,),
        ).fetchone()
        assert embedding is not None
        assert embedding[0] == record.id
        assert embedding[1] == 3
        assert embedding[2]
        batches = conn.execute("SELECT batch_key FROM consolidation_batches").fetchall()
        assert [item[0] for item in batches] == ["batch-seed"]
        meta = dict(conn.execute("SELECT key, value FROM _vault_meta").fetchall())
        assert meta["description"] == "富记忆库"
        assert meta["is_builtin"] == "0"
        viewer = conn.execute(
            "SELECT nickname, interaction_count, gift_tags, preferences "
            "FROM viewer_profiles WHERE platform = 'bilibili' AND user_id = 'u1'"
        ).fetchone()
        assert viewer is not None
        assert viewer[0] == "阿明"
        assert viewer[1] == 5
        assert json.loads(viewer[2]) == ["舰长"]
        assert json.loads(viewer[3]) == ["抹茶"]

    def fail_replace(src: object, dst: object) -> None:
        del src, dst
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(repository_mod.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            repo.copy_long_term_vault("rich_vault", "rich_vault_fail")
    assert repo.get_long_term_vault("rich_vault_fail") is None
    assert list(repo.vaults_dir.glob("*rich_vault_fail*")) == []
    assert list(repo.vaults_dir.glob("*.tmp")) == []
    assert list(repo.vaults_dir.glob(".*.tmp")) == []
    assert [item.id for item in repo.list_long_term_vaults()] == ["rich_vault", "rich_vault_copy"]


def test_reset_builtin_vault_is_atomic_clears_embeddings_with_zero_orphans(
    tmp_path: Path,
) -> None:
    from openvts_live.memory.store import LongTermVaultStore

    repo = _seeded_repo(tmp_path)
    vault = repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    assert vault is not None
    store = LongTermVaultStore(vault.path)
    try:
        store.add_memory(
            "带嵌入的记忆",
            category="fact",
            importance=5,
            embedder=lambda texts: [[0.1, 0.2, 0.3, 0.4] for _ in texts],
        )
    finally:
        store.close()
    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO consolidation_batches (batch_key, applied_at) "
            "VALUES (?, ?)",
            ("batch-old", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            """
            CREATE TRIGGER fail_viewer_insert
            BEFORE INSERT ON viewer_profiles
            BEGIN
                SELECT RAISE(ABORT, 'simulated viewer failure');
            END;
            """
        )
        conn.commit()
    before_stats = repo.vault_stats(vault.id)
    assert before_stats == {"facts": 8, "viewers": 1}
    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 1

    factory = next(
        seed for seed in BUILTIN_VAULTS if seed.vault_id == BUILTIN_VAULT_LIVELY_FEMALE_ID
    )
    with pytest.raises(sqlite3.DatabaseError, match="simulated viewer failure"):
        repo.reset_vault_contents(
            vault.id,
            description="should-not-stick",
            is_builtin=True,
            facts=[{"content": "新事实", "category": "fact", "importance": 3}],
            viewers=[dict(factory.viewer)],
        )
    assert repo.vault_stats(vault.id) == before_stats
    after_failed = repo.get_long_term_vault(vault.id)
    assert after_failed is not None
    assert after_failed.description != "should-not-stick"
    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 1
        assert (
            conn.execute("SELECT COUNT(*) FROM consolidation_batches").fetchone()[0] == 1
        )

    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        conn.execute("DROP TRIGGER fail_viewer_insert")
        conn.commit()
    restored = reset_builtin_vault(repo, vault.id)
    assert restored.is_builtin is True
    assert restored.description == factory.description
    assert repo.vault_stats(vault.id) == {"facts": 7, "viewers": 1}
    with contextlib.closing(sqlite3.connect(vault.path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 0
        orphans = conn.execute(
            "SELECT COUNT(*) FROM memory_embeddings e "
            "LEFT JOIN long_term_memories m ON m.id = e.memory_id WHERE m.id IS NULL"
        ).fetchone()[0]
        assert orphans == 0
        assert (
            conn.execute("SELECT COUNT(*) FROM consolidation_batches").fetchone()[0] == 0
        )


def test_preset_wizard_import_cancel_writes_nothing_and_save_failure_rolls_back(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.window import HomePresetsPage

    repo = _seeded_repo(tmp_path)
    bundle_path = tmp_path / "lively.preset.yaml"
    repo.export_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID, bundle_path)
    counts_before = (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    )
    page = HomePresetsPage(repo)
    page.open_wizard()
    wizard = page.wizard
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(bundle_path), ""),
    )
    wizard.choice_step.import_card.click()
    assert wizard.current_step() == 1
    assert wizard._staged_import is not None
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == counts_before

    wizard.cancel_btn.click()
    assert page.stack.currentWidget() is page.gallery
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == counts_before
    page.open_wizard()
    assert wizard.is_choice_skipped() is True
    assert wizard.current_step() == 1
    assert wizard._staged_import is None

    wizard.set_skip_choice(False)
    wizard._go_to_step(0)
    wizard.choice_step.import_card.click()
    assert wizard.current_step() == 1
    staged = wizard._staged_import
    assert staged is not None
    wizard.preset_name_input.setText("将失败的导入预设")
    for _ in range(3):
        wizard.next_btn.click()
    assert wizard.current_step() == 4

    original_save_preset = repo.save_preset

    def fail_save_preset(preset: CharacterPreset) -> Path:
        del preset
        raise RuntimeError("simulated preset save failure")

    monkeypatch.setattr(repo, "save_preset", fail_save_preset)
    wizard.next_btn.click()
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == counts_before
    assert repo.get_persona(staged["persona"].id) is None
    assert repo.get_voice_pack(staged["voice_pack"].id) is None
    assert repo.get_long_term_vault(staged["vault"]["name"]) is None
    assert wizard._staged_import is staged

    monkeypatch.setattr(repo, "save_preset", original_save_preset)
    wizard.preset_name_input.setText("重试成功的导入预设")
    wizard.next_btn.click()
    assert len(repo.list_presets()) == counts_before[0] + 1
    assert len(repo.list_personas()) == counts_before[1] + 1
    assert len(repo.list_voice_packs()) == counts_before[2] + 1
    assert len(repo.list_long_term_vaults()) == counts_before[3] + 1
    page.close()


def test_copy_preset_rolls_back_copied_components_on_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo = _seeded_repo(tmp_path)
    counts_before = (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    )

    def make_failure(message: str):
        def _fail(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise RuntimeError(message)

        return _fail

    with monkeypatch.context() as patch:
        patch.setattr(repo, "save_preset", make_failure("preset write failed"))
        with pytest.raises(RuntimeError, match="preset write failed"):
            repo.copy_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID, "失败预设副本")
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == counts_before
    assert not any("_copy" in vault.id for vault in repo.list_long_term_vaults())

    with monkeypatch.context() as patch:
        patch.setattr(repo, "copy_voice_pack", make_failure("voice copy failed"))
        with pytest.raises(RuntimeError, match="voice copy failed"):
            repo.copy_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID, "声线失败副本")
    assert (
        len(repo.list_presets()),
        len(repo.list_personas()),
        len(repo.list_voice_packs()),
        len(repo.list_long_term_vaults()),
    ) == counts_before


def test_import_parsers_reject_unsafe_ids_and_oversized_payloads(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import yaml

    import openvts_live.storage.repository as repository_mod

    repo = AssetRepository(tmp_path / "parser_data")

    bad_persona = tmp_path / "bad.role.yaml"
    bad_persona.write_text("id: '../evil'\nname: 坏角色\n", encoding="utf-8")
    with pytest.raises(ValueError):
        repo.parse_persona_yaml(bad_persona)

    bad_voice = tmp_path / "bad.voice.json"
    bad_voice.write_text(
        json.dumps(
            {"id": "../evil", "name": "坏声线", "gender": "female", "tracks": []}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        repo.parse_voice_pack_file(bad_voice)

    bad_vault = tmp_path / "bad.vault.json"
    bad_vault.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "openvts_vault",
                "name": "../evil",
                "description": "",
                "facts": [],
                "viewers": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        repo.parse_vault_bundle(bad_vault)

    def write_bundle(name: str, payload: dict[str, Any]) -> Path:
        path = tmp_path / name
        path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
        return path

    base_preset: dict[str, Any] = {
        "schema_version": 1,
        "kind": "openvts_preset",
        "preset": {
            "name": "坏预设",
            "persona_id": "valid_persona",
            "voice_pack_id": "valid_voice",
            "long_term_vault_id": "valid_vault",
        },
        "persona": None,
        "voice_pack": None,
        "vault": None,
    }
    for field, bad_value in (
        ("persona_id", "../evil"),
        ("voice_pack_id", "../evil"),
        ("long_term_vault_id", "../../etc/passwd"),
    ):
        payload = {
            **base_preset,
            "preset": {**base_preset["preset"], field: bad_value},
        }
        with pytest.raises(ValueError):
            repo.parse_preset_bundle(write_bundle(f"bad-{field}.preset.yaml", payload))

    bad_embedded_persona = {
        **base_preset,
        "persona": {
            "id": "../evil",
            "name": "坏角色",
            "filter_profanity_and_nsfw": True,
        },
    }
    with pytest.raises(ValueError):
        repo.parse_preset_bundle(
            write_bundle("bad-embedded-persona.preset.yaml", bad_embedded_persona)
        )
    bad_embedded_voice = {
        **base_preset,
        "voice_pack": {"id": "../evil", "name": "坏声线", "gender": "female", "tracks": []},
    }
    with pytest.raises(ValueError):
        repo.parse_preset_bundle(
            write_bundle("bad-embedded-voice.preset.yaml", bad_embedded_voice)
        )

    good_persona = tmp_path / "good.role.yaml"
    good_persona.write_text("id: good_persona\nname: 好角色\n", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(repository_mod, "MAX_IMPORT_FILE_BYTES", 24)
        with pytest.raises(ValueError, match="过大"):
            repo.parse_persona_yaml(good_persona)

    import zipfile

    zip_path = tmp_path / "big.voicepack"
    manifest = json.dumps(
        {
            "id": "good_voice",
            "name": "好声线",
            "gender": "female",
            "tracks": [],
            "padding": "A" * 10000,
        }
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest)
    with monkeypatch.context() as patch:
        patch.setattr(repository_mod, "MAX_IMPORT_FILE_BYTES", 600)
        with pytest.raises(ValueError, match="过大"):
            repo.parse_voice_pack_file(zip_path)


def test_builtin_card_labels_and_active_preset_badge(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.window import OpenVTSMainWindow

    repo = _seeded_repo(tmp_path)
    config = repo.load_config()
    config.active_preset_id = BUILTIN_PRESET_LIVELY_FEMALE_ID
    repo.save_config(config)
    win = OpenVTSMainWindow(repo=repo)
    try:
        home_cards = {card.asset_id: card for card in win.home_page.gallery.cards()}
        active_card = home_cards[BUILTIN_PRESET_LIVELY_FEMALE_ID]
        assert active_card.status_badge == "内置 · 已启用"
        assert "#047857" in active_card.status_pill.styleSheet()
        assert home_cards[BUILTIN_PRESET_CALM_MALE_ID].status_badge == "内置"
        assert home_cards[BUILTIN_PRESET_LAZY_FEMALE_ID].status_badge == "内置"
        assert home_cards[BUILTIN_PRESET_ENERGETIC_MALE_ID].status_badge == "内置"

        persona_cards = {card.asset_id: card for card in win.persona_page.gallery.cards()}
        for persona_id in (
            BUILTIN_PERSONA_LIVELY_FEMALE_ID,
            BUILTIN_PERSONA_LAZY_FEMALE_ID,
            BUILTIN_PERSONA_CALM_MALE_ID,
            BUILTIN_PERSONA_ENERGETIC_MALE_ID,
        ):
            assert persona_cards[persona_id].primary_text == "编辑"

        voice_cards = {card.asset_id: card for card in win.voice_page.gallery.cards()}
        for voice_id in (
            DEFAULT_FEMALE_VOICE_ID,
            "builtin_male",
            BUILTIN_VOICE_LIVELY_FEMALE_ID,
            BUILTIN_VOICE_LAZY_FEMALE_ID,
            BUILTIN_VOICE_CALM_MALE_ID,
            BUILTIN_VOICE_ENERGETIC_MALE_ID,
        ):
            assert voice_cards[voice_id].primary_text == "编辑"

        vault_cards = {card.asset_id: card for card in win.vault_page.gallery.cards()}
        for vault_id in (BUILTIN_VAULT_LIVELY_FEMALE_ID, BUILTIN_VAULT_CALM_MALE_ID):
            assert vault_cards[vault_id].primary_text == "管理"
    finally:
        win.close()


def test_upgrade_from_two_preset_repo_preserves_custom_edits_and_adds_pairs(
    tmp_path: Path,
) -> None:
    """Existing 2-preset installs only gain the 2 new presets/personas/voices."""
    repo = AssetRepository(tmp_path / "legacy_two_preset")
    custom_lively_persona = RolePersona(
        id=BUILTIN_PERSONA_LIVELY_FEMALE_ID,
        name="自定义小璃",
        is_builtin=True,
        system_prompt="用户自己修改过的小璃设定",
    )
    custom_calm_persona = RolePersona(
        id=BUILTIN_PERSONA_CALM_MALE_ID,
        name="自定义阿衡",
        is_builtin=True,
        system_prompt="用户自己修改过的阿衡设定",
    )
    custom_lively_voice = VoicePack(
        id=BUILTIN_VOICE_LIVELY_FEMALE_ID,
        name="自定义小璃声线",
        is_builtin=True,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=1.0,
            )
        ],
    )
    custom_calm_voice = VoicePack(
        id=BUILTIN_VOICE_CALM_MALE_ID,
        name="自定义阿衡声线",
        is_builtin=True,
        gender=VoiceGender.MALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zm_010",
                weight=1.0,
            )
        ],
    )
    repo.save_persona(custom_lively_persona)
    repo.save_persona(custom_calm_persona)
    repo.save_voice_pack(custom_lively_voice)
    repo.save_voice_pack(custom_calm_voice)
    repo.create_long_term_vault(
        BUILTIN_VAULT_LIVELY_FEMALE_ID,
        description="用户记忆1",
        is_builtin=True,
    )
    repo.create_long_term_vault(
        BUILTIN_VAULT_CALM_MALE_ID,
        description="用户记忆2",
        is_builtin=True,
    )
    repo.add_vault_fact(
        BUILTIN_VAULT_LIVELY_FEMALE_ID,
        "老观众喜欢猫",
        category="fact",
        importance=5,
    )
    repo.save_preset(
        CharacterPreset(
            id=BUILTIN_PRESET_LIVELY_FEMALE_ID,
            name="我的小璃",
            is_builtin=True,
            persona_id=BUILTIN_PERSONA_LIVELY_FEMALE_ID,
            voice_pack_id=BUILTIN_VOICE_LIVELY_FEMALE_ID,
            long_term_vault_id=BUILTIN_VAULT_LIVELY_FEMALE_ID,
            pitch_shift=2.5,
        )
    )
    repo.save_preset(
        CharacterPreset(
            id=BUILTIN_PRESET_CALM_MALE_ID,
            name="我的阿衡",
            is_builtin=True,
            persona_id=BUILTIN_PERSONA_CALM_MALE_ID,
            voice_pack_id=BUILTIN_VOICE_CALM_MALE_ID,
            long_term_vault_id=BUILTIN_VAULT_CALM_MALE_ID,
            pitch_shift=-1.5,
        )
    )

    result = ensure_builtin_assets(repo)
    assert set(result["created"]) == {
        BUILTIN_PERSONA_LAZY_FEMALE_ID,
        BUILTIN_PERSONA_ENERGETIC_MALE_ID,
        BUILTIN_VOICE_LAZY_FEMALE_ID,
        BUILTIN_VOICE_ENERGETIC_MALE_ID,
        BUILTIN_PRESET_LAZY_FEMALE_ID,
        BUILTIN_PRESET_ENERGETIC_MALE_ID,
    }
    assert set(result["skipped"]) == {
        BUILTIN_PERSONA_LIVELY_FEMALE_ID,
        BUILTIN_PERSONA_CALM_MALE_ID,
        BUILTIN_VOICE_LIVELY_FEMALE_ID,
        BUILTIN_VOICE_CALM_MALE_ID,
        BUILTIN_VAULT_LIVELY_FEMALE_ID,
        BUILTIN_VAULT_CALM_MALE_ID,
        BUILTIN_PRESET_LIVELY_FEMALE_ID,
        BUILTIN_PRESET_CALM_MALE_ID,
    }
    assert repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID).name == "我的小璃"
    assert repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID).pitch_shift == 2.5
    assert repo.get_persona(BUILTIN_PERSONA_LIVELY_FEMALE_ID).name == "自定义小璃"
    assert [t.voice_id for t in repo.get_voice_pack(BUILTIN_VOICE_LIVELY_FEMALE_ID).tracks] == [
        "melo_zh_ZH"
    ]
    assert repo.vault_stats(BUILTIN_VAULT_LIVELY_FEMALE_ID)["facts"] == 1
    assert repo.get_preset(BUILTIN_PRESET_LAZY_FEMALE_ID).long_term_vault_id == (
        BUILTIN_VAULT_LIVELY_FEMALE_ID
    )
    assert repo.get_preset(BUILTIN_PRESET_ENERGETIC_MALE_ID).long_term_vault_id == (
        BUILTIN_VAULT_CALM_MALE_ID
    )


def test_all_four_builtin_presets_delete_blocked_and_resettable(tmp_path: Path) -> None:
    repo = _seeded_repo(tmp_path)
    for preset_id in (
        BUILTIN_PRESET_LIVELY_FEMALE_ID,
        BUILTIN_PRESET_LAZY_FEMALE_ID,
        BUILTIN_PRESET_CALM_MALE_ID,
        BUILTIN_PRESET_ENERGETIC_MALE_ID,
    ):
        original = repo.get_preset(preset_id)
        assert original is not None
        with pytest.raises(BuiltinAssetError):
            repo.delete_preset(preset_id)
        repo.save_preset(original.model_copy(update={"name": "临时改名"}))
        assert reset_builtin_preset(repo, preset_id) == original

    for persona_id in (
        BUILTIN_PERSONA_LIVELY_FEMALE_ID,
        BUILTIN_PERSONA_LAZY_FEMALE_ID,
        BUILTIN_PERSONA_CALM_MALE_ID,
        BUILTIN_PERSONA_ENERGETIC_MALE_ID,
    ):
        original = repo.get_persona(persona_id)
        assert original is not None
        with pytest.raises(BuiltinAssetError):
            repo.delete_persona(persona_id)
        repo.save_persona(original.model_copy(update={"name": "临时改名人设"}))
        assert reset_builtin_persona(repo, persona_id) == original

    for voice_id in (
        BUILTIN_VOICE_LIVELY_FEMALE_ID,
        BUILTIN_VOICE_LAZY_FEMALE_ID,
        BUILTIN_VOICE_CALM_MALE_ID,
        BUILTIN_VOICE_ENERGETIC_MALE_ID,
    ):
        original = repo.get_voice_pack(voice_id)
        assert original is not None
        with pytest.raises(BuiltinAssetError):
            repo.delete_voice_pack(voice_id)
        repo.save_voice_pack(original.model_copy(update={"name": "临时改名声线"}))
        assert reset_builtin_voice_pack(repo, voice_id) == original

    for vault_id in (BUILTIN_VAULT_LIVELY_FEMALE_ID, BUILTIN_VAULT_CALM_MALE_ID):
        with pytest.raises(BuiltinAssetError):
            repo.delete_long_term_vault(vault_id, force=True)
        restored = reset_builtin_vault(repo, vault_id)
        assert restored.is_builtin is True
        assert repo.vault_stats(vault_id) == {"facts": 7, "viewers": 1}
