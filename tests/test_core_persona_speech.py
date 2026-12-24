"""R8: persona speech-sample fields — model, YAML, patch engine, prompt, MCP and editor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from openvts_live.mcp_server import create_mcp_server
from openvts_live.mcp_server.protocols import RepositoryPersonaEditProvider
from openvts_live.mcp_server.tool_docs import TOOL_SPECS
from openvts_live.models.assets import ExampleDialogue, RolePersona
from openvts_live.models.persona_patch import (
    PERSONA_PATCH_FIELDS,
    apply_persona_patch,
    normalize_persona_draft,
)
from openvts_live.runtime.orchestrator import STATIC_SYSTEM_PREFIX, build_persona_system_prompt
from openvts_live.storage.repository import AssetRepository

NEW_FIELDS = (
    "catchphrases",
    "example_dialogues",
    "scene_styles",
    "max_sentence_chars",
    "topic_pool",
    "ack_fillers",
    "error_fallback_lines",
)


def _rich_persona() -> RolePersona:
    return RolePersona(
        id="p-speech",
        name="小星",
        system_prompt="元气主播",
        catchphrases=["好耶！", "这个我熟～"],
        example_dialogues=[
            ExampleDialogue(user=f"问题{i}", reply=f"回答{i}，嘿嘿") for i in range(6)
        ],
        scene_styles={"gift": "先夸礼物再撒娇", "farewell": "依依不舍地说晚安"},
        max_sentence_chars=24,
        topic_pool=["最近在追的番", "周末去哪玩"],
        ack_fillers=["嗯？", "啊，我想想"],
        error_fallback_lines=["哎呀，卡了一下"],
    )


def test_old_persona_yaml_still_loads_and_new_fields_default_empty() -> None:
    legacy = {"id": "legacy", "name": "老人设", "traits": ["温柔"]}
    persona = RolePersona.model_validate(legacy)
    assert persona.catchphrases == [] and persona.example_dialogues == []
    assert persona.scene_styles == {} and persona.max_sentence_chars is None
    assert persona.topic_pool == [] and persona.ack_fillers == []
    assert persona.error_fallback_lines == []
    assert (
        RolePersona.model_validate({**legacy, "max_sentence_chars": 0}).max_sentence_chars is None
    )


def test_yaml_export_import_roundtrip_keeps_speech_samples(tmp_path: Path) -> None:
    repo = AssetRepository(base_dir=tmp_path)
    persona = _rich_persona()
    repo.save_persona(persona)
    exported = repo.export_persona_yaml(persona.id, tmp_path / "out.role.yaml")
    raw = yaml.safe_load(exported.read_text(encoding="utf-8"))
    for field in NEW_FIELDS:
        assert field in raw
    imported = repo.import_persona_yaml(exported)
    for field in NEW_FIELDS:
        assert getattr(imported, field) == getattr(persona, field)


def test_patch_engine_merges_replaces_and_validates_new_fields() -> None:
    for field in NEW_FIELDS:
        assert field in PERSONA_PATCH_FIELDS
    base = normalize_persona_draft(_rich_persona().model_dump(mode="json"))
    assert base["catchphrases"] == ["好耶！", "这个我熟～"]

    merged, updated = apply_persona_patch(
        base,
        {
            "catchphrases": ["好耶！", "冲呀，大家"],
            "ack_fillers": "诶，等等\n嗯嗯",
            "scene_styles": {"welcome": "热情喊名字", "gift": ""},
            "example_dialogues": [{"user": "在吗", "reply": "在的在的！"}],
            "max_sentence_chars": 0,
        },
    )
    assert merged["catchphrases"] == ["好耶！", "这个我熟～", "冲呀，大家"]  # commas kept
    assert merged["ack_fillers"][-2:] == ["诶，等等", "嗯嗯"]
    assert merged["scene_styles"] == {"welcome": "热情喊名字", "farewell": "依依不舍地说晚安"}
    assert merged["example_dialogues"][-1] == {"user": "在吗", "reply": "在的在的！"}
    assert len(merged["example_dialogues"]) <= 8
    assert merged["max_sentence_chars"] is None
    assert set(updated) >= {
        "catchphrases",
        "ack_fillers",
        "scene_styles",
        "example_dialogues",
        "max_sentence_chars",
    }

    replaced, _ = apply_persona_patch(base, {"topic_pool": ["只聊这个"]}, mode="replace")
    assert replaced["topic_pool"] == ["只聊这个"]

    with pytest.raises(ValueError):
        apply_persona_patch(base, {"scene_styles": {"party": "x"}})
    with pytest.raises(ValueError):
        apply_persona_patch(base, {"max_sentence_chars": 999})
    with pytest.raises(ValueError):
        apply_persona_patch(base, {"example_dialogues": [{"user": "a", "answer": "b"}]})


def test_persona_prompt_renders_compact_speech_samples_after_static_prefix() -> None:
    prompt = build_persona_system_prompt(_rich_persona())
    assert prompt.startswith(STATIC_SYSTEM_PREFIX)
    assert "口头禅" in prompt and "「好耶！」" in prompt
    assert "每句尽量不超过 24 个字" in prompt
    assert "收到礼物：先夸礼物再撒娇" in prompt and "下播道别：依依不舍地说晚安" in prompt
    assert "不要照搬原句" in prompt
    assert "问题3" in prompt and "问题4" not in prompt  # capped at 4 samples
    # Runtime-only lists are not dumped into the prompt.
    assert "最近在追的番" not in prompt and "哎呀，卡了一下" not in prompt

    plain = build_persona_system_prompt(RolePersona(id="x", name="素人"))
    assert "口头禅" not in plain and "说话示例" not in plain


def test_repository_provider_persists_new_fields(tmp_path: Path) -> None:
    repo = AssetRepository(base_dir=tmp_path)
    repo.save_persona(RolePersona(id="p-mcp", name="小星"))
    provider = RepositoryPersonaEditProvider(repo, persona_id="p-mcp")
    out = provider.update_fields(
        {
            "catchphrases": ["好耶！"],
            "example_dialogues": [{"user": "晚上好", "reply": "晚上好呀～"}],
            "scene_styles": {"idle": "自言自语"},
            "max_sentence_chars": 30,
            "topic_pool": ["猫猫"],
            "ack_fillers": ["嗯？"],
            "error_fallback_lines": ["卡了一下"],
        }
    )
    assert out["ok"] is True
    reloaded = repo.get_persona("p-mcp")
    assert reloaded is not None
    assert reloaded.catchphrases == ["好耶！"]
    assert reloaded.example_dialogues[0].reply == "晚上好呀～"
    assert reloaded.scene_styles == {"idle": "自言自语"}
    assert reloaded.max_sentence_chars == 30
    assert reloaded.topic_pool == ["猫猫"]
    assert reloaded.ack_fillers == ["嗯？"]
    assert reloaded.error_fallback_lines == ["卡了一下"]
    assert provider.get_draft()["max_sentence_chars"] == 30


async def test_mcp_persona_update_fields_accepts_new_params(tmp_path: Path) -> None:
    repo = AssetRepository(base_dir=tmp_path)
    repo.save_persona(RolePersona(id="p-srv", name="小星"))
    server = create_mcp_server(
        persona_backend=RepositoryPersonaEditProvider(repo, persona_id="p-srv")
    )
    result = await server.call_tool(
        "persona_update_fields",
        {"catchphrases": ["冲鸭"], "scene_styles": {"welcome": "热情"}, "max_sentence_chars": 20},
    )
    assert not result.is_error
    payload: Any = result.structured_content
    if not isinstance(payload, dict):
        payload = json.loads(result.content[0].text)
    assert set(payload["updated_fields"]) == {"catchphrases", "scene_styles", "max_sentence_chars"}
    draft = await server.call_tool("persona_get_draft", {})
    draft_payload: Any = draft.structured_content
    if not isinstance(draft_payload, dict):
        draft_payload = json.loads(draft.content[0].text)
    assert draft_payload["catchphrases"] == ["冲鸭"]

    params = TOOL_SPECS["persona_update_fields"]["parameters"]
    for field in NEW_FIELDS:
        assert field in params and params[field]["description"]
        assert field in TOOL_SPECS["persona_get_draft"]["description"]


def test_persona_editor_speech_style_section_roundtrip(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    editor = PersonaEditorWidget(repo)
    try:
        assert editor.speech_style_body.isHidden()  # collapsed by default

        persona = _rich_persona()
        editor.load_persona(persona)
        assert not editor.speech_style_body.isHidden()  # auto-expands when filled
        assert editor.speech_style_toggle_btn.text() == "收起"
        built = editor.build_persona()
        assert built.catchphrases == persona.catchphrases
        assert built.example_dialogues == persona.example_dialogues
        assert built.scene_styles == persona.scene_styles
        assert built.max_sentence_chars == 24
        assert built.topic_pool == persona.topic_pool
        assert built.ack_fillers == persona.ack_fillers
        assert built.error_fallback_lines == persona.error_fallback_lines

        editor.example_dialogues_edit.setPlainText("在吗 → 在的！\n只写回复也行")
        editor.max_sentence_chars_spin.setValue(0)
        built2 = editor.build_persona()
        assert [d.model_dump() for d in built2.example_dialogues] == [
            {"user": "在吗", "reply": "在的！"},
            {"user": "", "reply": "只写回复也行"},
        ]
        assert built2.max_sentence_chars is None
        draft = editor._draft_from_widgets()
        assert draft["catchphrases"] == persona.catchphrases

        editor.reset_draft()
        assert editor.speech_style_body.isHidden()
        assert editor.build_persona().catchphrases == []
    finally:
        editor.close()
