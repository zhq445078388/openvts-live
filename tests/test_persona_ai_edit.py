"""Tests for the manual persona editor and reusable external-Agent guide card."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from openvts_live.models.assets import MBTIProfile, RolePersona
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets.agent_guide_card import (
    AgentGuideCard,
    build_mcp_command,
    build_prompt_templates,
    resolve_skill_path,
)


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _make_skill_file(tmp_path: Path) -> Path:
    skill = tmp_path / "skills" / "openvts-live" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# OpenVTS-Live Agent Skill\n", encoding="utf-8")
    return skill


def test_manual_persona_editor_builds_loads_resets_and_saves(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    repo = AssetRepository(tmp_path / "data")
    editor = PersonaEditorWidget(repo)
    editor.name_edit.setText("小星")
    editor.traits_edit.setText("温柔, 幽默")
    editor.habits_edit.setText("说话时点头")
    editor.boundaries_edit.setText("不谈隐私")
    editor.prompt_edit.setPlainText("夜聊主播")
    editor.filter_profanity_checkbox.setChecked(False)
    editor.mbti_sliders.set_mbti_enabled(True)
    editor.mbti_sliders.set_values({"ei": 80, "sn": 22, "tf": 35, "jp": 70})

    built = editor.build_persona()
    assert built.name == "小星"
    assert built.traits == ["温柔", "幽默"]
    assert built.vts_habits == ["说话时点头"]
    assert built.boundaries == ["不谈隐私"]
    assert built.system_prompt == "夜聊主播"
    assert built.filter_profanity_and_nsfw is False
    assert built.mbti == MBTIProfile(enabled=True, ei=80, sn=22, tf=35, jp=70)

    editor._on_save()
    saved = repo.get_persona(built.id)
    assert saved is not None
    assert saved.name == "小星"

    loaded = RolePersona(
        id="loaded",
        name="阿衡",
        system_prompt="沉稳男声",
        traits=["沉稳"],
        vts_habits=["轻轻点头"],
        boundaries=["不引战"],
        filter_profanity_and_nsfw=True,
        mbti=MBTIProfile(enabled=True, ei=30, sn=64, tf=68, jp=76),
    )
    editor.load_persona(loaded)
    assert editor.name_edit.text() == "阿衡"
    assert editor.traits_edit.text() == "沉稳"
    assert editor.habits_edit.text() == "轻轻点头"
    assert editor.boundaries_edit.text() == "不引战"
    assert editor.filter_profanity_checkbox.isChecked() is True
    assert editor.mbti_sliders.get_values() == {"ei": 30, "sn": 64, "tf": 68, "jp": 76}

    editor.reset_draft()
    assert editor.name_edit.text() == ""
    assert editor.traits_edit.text() == ""
    assert editor.filter_profanity_checkbox.isChecked() is True


def test_agent_guide_card_resolves_paths_and_builds_four_prompts(qt_app, tmp_path: Path) -> None:
    del qt_app
    repo = AssetRepository(tmp_path / "data")
    skill = _make_skill_file(tmp_path / "app")

    resolved, exists = resolve_skill_path(app_root=tmp_path / "app")
    assert exists is True
    assert resolved == skill.resolve()

    card = AgentGuideCard(repo, app_root=tmp_path / "app")
    assert card.skill_exists is True
    assert card.skill_path == skill.resolve()
    assert card.skill_path_edit.text() == str(skill.resolve())
    assert card.mcp_command == (
        f'openvts-live mcp --data-dir "{repo.base_dir.resolve()}"'
    )
    assert card.mcp_command_edit.text() == card.mcp_command
    assert card.skill_copy_btn.text() == "复制 Skill 路径"
    assert card.mcp_copy_btn.text() == "复制接入命令"

    assert len(card.prompt_templates) == 4
    assert [title for title, _ in card.prompt_templates] == [
        "看录播/资料建预设",
        "配置大模型接口",
        "调一个更贴近的声线",
        "把短期记忆整理成长期记忆",
    ]
    assert len(card.prompt_buttons) == 4
    assert all(button.text() == "复制提示词" for button in card.prompt_buttons)

    flagship = card.prompt_templates[0][1]
    assert flagship.startswith(f"请先阅读 {skill.resolve()}，然后帮我看这个主播的历史录播/资料：")
    assert "完整预设（含人设、声线、长期记忆库）" in flagship
    assert "<在这里贴链接或文件路径>" in flagship
    assert all(str(skill.resolve()) in prompt for _, prompt in card.prompt_templates)


def test_agent_guide_card_clipboard_copy_and_feedback(qt_app, tmp_path: Path) -> None:
    from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard

    repo = AssetRepository(tmp_path / "data")
    skill = _make_skill_file(tmp_path / "app")
    card = AgentGuideCard(repo, app_root=tmp_path / "app")
    clipboard = qt_app.clipboard()

    card.skill_copy_btn.click()
    qt_app.processEvents()
    assert clipboard.text() == str(skill.resolve())
    assert card.skill_feedback_label.text() == "已复制"

    card.mcp_copy_btn.click()
    qt_app.processEvents()
    assert clipboard.text() == build_mcp_command(repo)
    assert card.mcp_feedback_label.text() == "已复制"

    card.prompt_buttons[0].click()
    qt_app.processEvents()
    assert clipboard.text() == build_prompt_templates(skill.resolve())[0][1]
    assert card.prompt_feedback_labels[0].text() == "已复制"


def test_build_mcp_command_escapes_quotes_in_data_dir() -> None:
    fake_repo = SimpleNamespace(base_dir=Path('/tmp/agent "quoted"/data'))
    command = build_mcp_command(fake_repo)
    assert 'agent \\"quoted\\"' in command
    assert command.startswith('openvts-live mcp --data-dir "')


def test_agent_guide_card_graceful_missing_skill_fallback(qt_app, tmp_path: Path) -> None:
    del qt_app
    repo = AssetRepository(tmp_path / "data")
    missing = tmp_path / "missing" / "SKILL.md"
    card = AgentGuideCard(repo, skill_path=missing)
    assert card.skill_exists is False
    assert "未找到" in card.skill_path_edit.text()
    assert len(card.prompt_templates) == 4


def test_persona_editor_mounts_guide_card_without_legacy_ai_worker(qt_app, tmp_path: Path) -> None:
    del qt_app
    import openvts_live.ui.widgets.persona_editor as editor_mod
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    repo = AssetRepository(tmp_path / "data")
    skill = _make_skill_file(tmp_path / "app")
    editor = PersonaEditorWidget(repo, app_root=tmp_path / "app")

    assert editor.agent_guide_card.skill_path == skill.resolve()
    assert editor.agent_guide_card is editor.guide_card
    assert len(editor.agent_guide_card.prompt_buttons) == 4

    for removed in (
        "_TaskWorker",
        "_ACTIVE_AI_WORKERS",
        "drain_active_ai_workers",
        "shutdown_ai_worker",
    ):
        assert not hasattr(editor_mod, removed)
    for removed in ("chat_history", "chat_input", "send_btn", "feed_btn", "undo_ai_btn"):
        assert not hasattr(editor, removed)

    source = Path(editor_mod.__file__).read_text(encoding="utf-8")
    assert "ChunkedDistiller" not in source
    assert "distiller" not in source
    assert "AI帮你改" not in source


def test_settings_dialog_mounts_compact_agent_guide_card(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    repo = AssetRepository(tmp_path / "data")
    dialog = SettingsDialog(repo)
    assert isinstance(dialog.agent_guide_card, AgentGuideCard)
    assert dialog.agent_guide_card.compact is True
    assert dialog.agent_guide_card.prompt_buttons == []
    dialog.close()
