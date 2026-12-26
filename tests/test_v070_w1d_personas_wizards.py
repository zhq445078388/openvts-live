"""v0.7.0 Wave 1 Route D: persona editor layout, wizard fast paths, unsaved-changes
safety net, preset export privacy and plain-language copy (P2-5/6/7/12, B1-22)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QLabel, QScrollArea  # noqa: E402

from openvts_live.models.assets import RolePersona  # noqa: E402
from openvts_live.storage.builtins import (  # noqa: E402
    BUILTIN_PRESET_LIVELY_FEMALE_ID,
    BUILTIN_VAULT_LIVELY_FEMALE_ID,
    ensure_builtin_assets,
)
from openvts_live.storage.repository import AssetRepository  # noqa: E402


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    repo.save_config(cfg)
    return repo


def _never_confirm(*_args: Any, **_kwargs: Any) -> bool:
    raise AssertionError("ask_confirm must not be shown here")


# ---------------------------------------------------------------------------
# P2-12: repository export without fan memories
# ---------------------------------------------------------------------------


def test_preset_export_can_omit_fan_memories_and_viewer_profiles(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    full = yaml.safe_load(repo.render_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID))
    assert len(full["vault"]["facts"]) == 7
    assert len(full["vault"]["viewers"]) == 1

    dest = tmp_path / "share.preset.yaml"
    repo.export_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID, dest, include_memory=False)
    bundle = repo.parse_preset_bundle(dest)
    assert bundle["vault"]["name"] == full["vault"]["name"]
    assert bundle["vault"]["facts"] == []
    assert bundle["vault"]["viewers"] == []
    assert bundle["persona"]["name"] == full["persona"]["name"]
    assert "橘子汽水" not in dest.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# P2-5: MBTI sliders stay usable and read in plain language
# ---------------------------------------------------------------------------


def test_mbti_sliders_stay_enabled_and_auto_enable_on_first_drag() -> None:
    from openvts_live.models.mbti import MBTI_DIMENSIONS
    from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget, format_mbti_readout

    _app()
    ei_dim = next(dim for dim in MBTI_DIMENSIONS if dim["key"] == "ei")
    assert format_mbti_readout(ei_dim, 28) == "偏内向 72%"
    assert format_mbti_readout(ei_dim, 80) == "偏外向 80%"
    assert format_mbti_readout(ei_dim, 50) == "均衡 50%"

    widget = MBTISlidersWidget(mbti_enabled=False)
    try:
        enabled_events: list[bool] = []
        widget.enabled_changed.connect(enabled_events.append)
        assert all(slider.isEnabled() for slider in widget._sliders.values())
        assert all(slider.is_muted() for slider in widget._sliders.values())
        assert widget.template_combo.isEnabled() is True
        assert widget.code_pill.text() == "已停用"

        # Programmatic loads never flip the switch.
        widget.set_values({"ei": 30})
        assert widget.is_mbti_enabled() is False

        widget._sliders["ei"].setValue(28)  # simulated user drag / key press
        assert widget.is_mbti_enabled() is True
        assert enabled_events == [True]
        assert widget._readout_labels["ei"].text() == "偏内向 72%"
        assert "·" not in widget._readout_labels["ei"].text()
        assert not any(slider.is_muted() for slider in widget._sliders.values())
    finally:
        widget.close()

    templated = MBTISlidersWidget(mbti_enabled=False)
    try:
        templated.template_combo.setCurrentIndex(1)
        assert templated.is_mbti_enabled() is True
        assert templated.template_combo.itemText(0) == "套用性格模板…"
    finally:
        templated.close()


# ---------------------------------------------------------------------------
# P2-5: persona editor layout + embedded save safety
# ---------------------------------------------------------------------------


def test_persona_editor_collapses_advanced_sections_and_orders_speech_style(
    tmp_path: Path,
) -> None:
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    _app()
    repo = _make_repo(tmp_path)
    editor = PersonaEditorWidget(repo)
    try:
        assert editor.guide_scroll.isHidden() is True
        assert editor.guide_toggle_btn.text() == "进阶：让其他 AI 帮你写人设 ▸"
        editor.guide_toggle_btn.click()
        assert editor.guide_scroll.isHidden() is False
        assert editor.guide_toggle_btn.text() == "进阶：让其他 AI 帮你写人设 ▾"
        editor.guide_toggle_btn.click()
        assert editor.is_guide_expanded() is False

        assert editor.fine_tune_body.isHidden() is True
        assert editor.fine_tune_toggle_btn.text() == "进阶：表情与动作微调 ▸"
        editor.fine_tune_toggle_btn.click()
        assert editor.is_fine_tune_expanded() is True
        assert editor.fine_tune_toggle_btn.text() == "进阶：表情与动作微调 ▾"
        # The three slider cards live inside the collapsible section.
        for widget in (
            editor.reset_thinking_btn,
            editor.eye_open_idle_slider,
            editor.surprised_mouth_hold_slider,
        ):
            assert editor.fine_tune_body.isAncestorOf(widget)

        root = editor.layout()
        speech_card = editor.speech_style_body.parentWidget()
        speech_idx = root.indexOf(speech_card)
        assert root.indexOf(editor.splitter) < speech_idx < root.indexOf(editor.mbti_sliders)
        assert speech_idx < root.indexOf(editor.fine_tune_body)

        assert editor.reset_thinking_btn.text() == "重置这一项"
        assert editor.reset_face_params_btn.text() == "重置这一项"
        assert editor.reset_emotion_durations_btn.text() == "重置这一项"
        texts = [label.text() for label in editor.findChildren(QLabel)]
        assert any("等 AI 想回复时" in text for text in texts)
        assert any("如果形象看起来像在瞪眼" in text for text in texts)
    finally:
        editor.close()


def test_embedded_persona_editor_save_blocks_duplicates_and_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from openvts_live.ui.widgets import persona_editor as pe_mod

    _app()
    repo = _make_repo(tmp_path)
    repo.save_persona(RolePersona(id="persona_luna", name="Luna"))
    warnings: list[str] = []
    errors: list[str] = []
    monkeypatch.setattr(
        pe_mod.InfoBar,
        "warning",
        staticmethod(lambda title, content, **_kw: warnings.append(title)),
    )
    monkeypatch.setattr(
        pe_mod.InfoBar,
        "error",
        staticmethod(lambda title, content, **_kw: errors.append(content)),
    )
    monkeypatch.setattr(pe_mod.InfoBar, "success", staticmethod(lambda *_a, **_kw: None))
    editor = pe_mod.PersonaEditorWidget(repo)
    try:
        before = len(repo.list_personas())
        editor.name_edit.setText("  LUNA ")
        assert editor._on_save() is False
        assert warnings == ["名称重复"]
        assert len(repo.list_personas()) == before

        editor.name_edit.setText("新角色 Nova")

        def _boom(_persona: RolePersona) -> None:
            raise PermissionError("access is denied")

        monkeypatch.setattr(repo, "save_persona", _boom)
        with caplog.at_level(logging.WARNING, logger="openvts_live.ui.persona_editor"):
            assert editor._on_save() is False
        assert errors and "没有写入权限" in errors[-1]
        assert editor._current_id is None  # nothing written -> draft stays "new"
        assert any("Persona editor save failed" in rec.message for rec in caplog.records)

        monkeypatch.undo()
        monkeypatch.setattr(pe_mod.InfoBar, "success", staticmethod(lambda *_a, **_kw: None))
        saved: list[RolePersona] = []
        editor.persona_saved.connect(saved.append)
        assert editor._on_save() is True
        assert saved and repo.get_persona(saved[0].id) is not None
    finally:
        editor.close()


def test_persona_edit_dialog_scrolls_and_guards_unsaved_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import asset_dialogs as ad_mod

    app = _app()
    repo = _make_repo(tmp_path)
    persona = repo.list_personas()[0]
    dlg = ad_mod.PersonaEditDialog(repo, persona)
    try:
        assert isinstance(dlg.editor_scroll, QScrollArea)
        assert dlg.editor_scroll.widget() is dlg.editor
        assert dlg.reset_btn.text() == "还原出厂人设"

        dlg.show()
        app.processEvents()
        # Clean cancel closes without asking.
        monkeypatch.setattr(ad_mod, "ask_confirm", _never_confirm)
        assert dlg.has_unsaved_changes() is False
        dlg.cancel_btn.click()
        assert dlg.isVisible() is False

        dlg.show()
        app.processEvents()
        dlg.editor.prompt_edit.setPlainText("改过的设定")
        assert dlg.has_unsaved_changes() is True
        asked: list[str] = []
        monkeypatch.setattr(
            ad_mod,
            "ask_confirm",
            lambda parent, title, text, **kw: asked.append(title) or False,
        )
        dlg.reject()
        assert asked == ["放弃未保存的修改？"]
        assert dlg.isVisible() is True
        monkeypatch.setattr(ad_mod, "ask_confirm", lambda *_a, **_kw: True)
        dlg.reject()
        assert dlg.isVisible() is False

        # Programmatic close() never prompts even when dirty.
        dlg.show()
        app.processEvents()
        monkeypatch.setattr(ad_mod, "ask_confirm", _never_confirm)
        dlg.close()
        assert dlg.isVisible() is False
    finally:
        dlg.close()


def test_persona_edit_dialog_copy_and_export_offer_save_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.widgets import asset_dialogs as ad_mod

    app = _app()
    repo = _make_repo(tmp_path)
    persona = repo.list_personas()[0]
    original_prompt = persona.system_prompt
    opened: list[str] = []
    monkeypatch.setattr(ad_mod.CopyAssetDialog, "exec", lambda self: opened.append("copy") or 0)
    dlg = ad_mod.PersonaEditDialog(repo, persona)
    try:
        dlg.show()
        app.processEvents()
        dlg.editor.prompt_edit.setPlainText("屏幕上的新设定")

        choices = iter(["cancel", "saved", "save"])
        monkeypatch.setattr(
            ad_mod, "ask_save_before_continue", lambda parent, action: next(choices)
        )
        dlg.copy_btn.click()  # cancel
        assert opened == []
        dlg.copy_btn.click()  # use saved version
        assert opened == ["copy"]
        assert repo.get_persona(persona.id).system_prompt == original_prompt
        dlg.copy_btn.click()  # save then continue
        assert opened == ["copy", "copy"]
        assert repo.get_persona(persona.id).system_prompt == "屏幕上的新设定"
        assert dlg.isVisible() is True  # saving first keeps the editor open
        assert dlg.has_unsaved_changes() is False

        # Clean export does not ask.
        monkeypatch.setattr(ad_mod, "ask_save_before_continue", _never_confirm)
        export_path = tmp_path / "p.role.yaml"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(export_path), "")
        )
        dlg.export_btn.click()
        assert "屏幕上的新设定" in export_path.read_text(encoding="utf-8")
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# P2-5 / P2-6: persona wizard dedup + skip landing page + header import
# ---------------------------------------------------------------------------


def test_persona_wizard_hides_duplicate_fields_and_can_skip_landing(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.asset_dialogs import PersonaWizardDialog

    _app()
    repo = _make_repo(tmp_path)
    default = PersonaWizardDialog(repo)
    try:
        assert default.current_step() == 0
        assert default.header_import_btn.isHidden() is True  # Step 0 has its own card
        default.choose_create()
        assert default.header_import_btn.isHidden() is False
        editor = default.editor
        assert editor is not None
        for widget in (editor.name_edit, editor.filter_profanity_checkbox):
            assert widget.isHidden() is True
        # Keywords are merged with the Step-1 tags, so they stay editable (and say so).
        assert editor.traits_edit.isHidden() is False
        assert "合并" in editor.traits_label.text()
        assert editor.prompt_edit.isHidden() is False
    finally:
        default.close()

    wizard = PersonaWizardDialog(repo, skip_choice=True)
    try:
        assert wizard.is_choice_skipped() is True
        assert wizard.current_step() == 1
        assert wizard.prev_btn.isEnabled() is False
        assert wizard.step_bar._titles == ["基础信息", "处事逻辑", "设定与资料", "预览与确认"]
        assert wizard.header_import_btn.text() == "从文件导入…"
        assert wizard.header_import_btn.isHidden() is False
        wizard.go_to_step(0)
        assert wizard.current_step() == 1
        wizard.name_edit.setText("跳过首页的人设")
        for _ in range(3):
            wizard.next_btn.click()
        assert wizard.current_step() == 4
        wizard.next_btn.click()
        assert wizard.created_persona is not None
        assert repo.get_persona(wizard.created_persona.id).name == "跳过首页的人设"
    finally:
        wizard.close()


def test_mini_wizard_header_import_jumps_to_review_or_first_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.widgets.asset_dialogs import PersonaWizardDialog, VaultWizardDialog

    _app()
    repo = _make_repo(tmp_path)
    repo.save_persona(RolePersona(id="persona_share", name="分享用人设", system_prompt="你好"))
    persona_file = tmp_path / "share.role.yaml"
    repo.export_persona_yaml("persona_share", persona_file)
    repo.delete_persona("persona_share")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(persona_file), "")
    )
    wizard = PersonaWizardDialog(repo, skip_choice=True)
    try:
        wizard.header_import_btn.click()
        assert wizard.current_step() == wizard.step_count() - 1
        assert wizard.name_edit.text() == "分享用人设"
        assert wizard.has_unsaved_changes() is False  # import is the new baseline
    finally:
        wizard.close()

    vault_file = tmp_path / "lively.vault.json"
    repo.export_vault_json(BUILTIN_VAULT_LIVELY_FEMALE_ID, vault_file)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(vault_file), ""))
    vault_wizard = VaultWizardDialog(repo, skip_choice=True)
    try:
        vault_wizard.header_import_btn.click()
        # Name clashes with the built-in library: stop on the step that needs fixing.
        assert vault_wizard.current_step() == 1
        assert vault_wizard.error_banner.isHidden() is False
    finally:
        vault_wizard.close()


def test_mini_wizard_reject_only_asks_when_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import mini_wizards as mw_mod
    from openvts_live.ui.widgets.asset_dialogs import VoiceWizardDialog

    app = _app()
    repo = _make_repo(tmp_path)
    wizard = VoiceWizardDialog(repo, skip_choice=True)
    try:
        wizard.show()
        app.processEvents()
        monkeypatch.setattr(mw_mod, "ask_confirm", _never_confirm)
        wizard.cancel_btn.click()
        assert wizard.isVisible() is False

        wizard.show()
        app.processEvents()
        wizard.name_edit.setText("半路放弃的声音")
        asked: list[str] = []
        monkeypatch.setattr(
            mw_mod, "ask_confirm", lambda parent, title, text, **kw: asked.append(title) or False
        )
        wizard.cancel_btn.click()
        assert asked == ["放弃未保存的修改？"]
        assert wizard.isVisible() is True
        monkeypatch.setattr(mw_mod, "ask_confirm", lambda *_a, **_kw: True)
        wizard.cancel_btn.click()
        assert wizard.isVisible() is False
        assert wizard.result() == QDialog.DialogCode.Rejected
    finally:
        wizard.close()


# ---------------------------------------------------------------------------
# P2-6 / P2-7: preset wizard fast paths, dedicated memory library, safety net
# ---------------------------------------------------------------------------


def test_preset_wizard_quick_finish_creates_dedicated_memory_library(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.vault_picker import CREATE_MODE_LABEL
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    vaults_before = {vault.id for vault in repo.list_long_term_vaults()}
    wizard = PresetWizardWidget(repo)
    try:
        wizard.choose_create()
        assert wizard.vault_picker.create_radio.text() == CREATE_MODE_LABEL
        assert wizard.vault_picker.has_pending_create() is True
        assert wizard.quick_finish_btn.text() == "使用默认值，直接到确认页"
        assert wizard.quick_finish_btn.isHidden() is False

        persona_name = repo.get_persona(wizard._selected_persona_id).name
        wizard.quick_finish()
        assert wizard.current_step() == 4
        assert wizard.quick_finish_btn.isHidden() is True
        assert wizard.next_btn.text() == "保存"
        new_vaults = {vault.id for vault in repo.list_long_term_vaults()} - vaults_before
        assert len(new_vaults) == 1
        new_vault = repo.get_long_term_vault(next(iter(new_vaults)))
        assert new_vault is not None
        assert new_vault.id == f"{persona_name}的记忆".lower()
        assert wizard._selected_vault_id == new_vault.id
        assert f"{persona_name}的记忆" in wizard.summary_label.text()
        assert "约 3 万字" in wizard.summary_label.text()
    finally:
        wizard.close()


def test_preset_wizard_keeps_user_typed_vault_name_and_shared_opt_in(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    wizard = PresetWizardWidget(repo)
    try:
        wizard.choose_create()
        wizard._on_next()
        assert wizard.current_step() == 2
        picker = wizard.vault_picker
        assert picker.is_name_auto_filled() is True
        assert picker.name_input.text().endswith("的记忆")
        picker.name_input.setText("我自己起的名字")
        wizard._go_to_step(1)
        wizard._go_to_step(2)
        assert picker.name_input.text() == "我自己起的名字"

        # Explicitly opting into sharing links the existing library, nothing created.
        before = {vault.id for vault in repo.list_long_term_vaults()}
        assert picker.select_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID) is True
        wizard._on_next()
        assert wizard.current_step() == 3
        assert wizard._selected_vault_id == BUILTIN_VAULT_LIVELY_FEMALE_ID
        assert {vault.id for vault in repo.list_long_term_vaults()} == before
    finally:
        wizard.close()


def test_preset_wizard_save_and_go_live_signal(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    wizard = PresetWizardWidget(repo)
    try:
        wizard.choose_create()
        wizard.quick_finish()
        # Hidden until a host connects the go-live signal (no dead button).
        assert wizard.go_live_btn.isHidden() is True

        saved: list[Any] = []
        live: list[Any] = []
        wizard.preset_saved.connect(saved.append)
        wizard.preset_saved_and_go_live.connect(live.append)
        wizard._go_to_step(4)
        assert wizard.go_live_btn.isHidden() is False
        assert wizard.go_live_btn.text() == "保存并开播"
        wizard.preset_name_input.setText("开播专用预设")
        wizard.go_live_btn.click()
        assert len(saved) == 1 and len(live) == 1
        assert saved[0] is live[0]
        assert repo.get_preset(saved[0].id).name == "开播专用预设"

        # Regular save does not request going live.
        wizard.choose_create()
        wizard.quick_finish()
        wizard.preset_name_input.setText("只保存的预设")
        wizard.next_btn.click()
        assert len(saved) == 2 and len(live) == 1
    finally:
        wizard.close()


def test_preset_wizard_cancel_guard_and_cleanup_of_auto_created_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import wizard as wiz_mod

    app = _app()
    repo = _make_repo(tmp_path)
    vaults_before = {vault.id for vault in repo.list_long_term_vaults()}
    wizard = wiz_mod.PresetWizardWidget(repo)
    cancelled: list[bool] = []
    wizard.cancelled.connect(lambda: cancelled.append(True))
    try:
        wizard.show()
        app.processEvents()
        wizard.choose_create()
        monkeypatch.setattr(wiz_mod, "ask_confirm", _never_confirm)
        wizard.cancel_btn.click()  # untouched -> no prompt
        assert cancelled == [True]

        wizard.choose_create()
        wizard.quick_finish()
        assert {vault.id for vault in repo.list_long_term_vaults()} != vaults_before
        monkeypatch.setattr(wiz_mod, "ask_confirm", lambda *_a, **_kw: False)
        wizard.cancel_btn.click()  # keep editing
        assert cancelled == [True]
        monkeypatch.setattr(wiz_mod, "ask_confirm", lambda *_a, **_kw: True)
        wizard.cancel_btn.click()
        assert cancelled == [True, True]
        # The empty library the wizard auto-created is cleaned up.
        assert {vault.id for vault in repo.list_long_term_vaults()} == vaults_before
    finally:
        wizard.close()


def test_preset_wizard_header_import_jumps_to_review_and_skip_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.widgets.vault_picker import STAGED_VAULT_ID
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    bundle = tmp_path / "lively.preset.yaml"
    repo.export_preset_yaml(BUILTIN_PRESET_LIVELY_FEMALE_ID, bundle)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(bundle), ""))
    wizard = PresetWizardWidget(repo, skip_choice=True)
    try:
        assert wizard.current_step() == 1
        assert wizard.prev_btn.isEnabled() is False
        assert wizard._step_labels[0].isHidden() is True
        assert wizard._step_labels[1].text() == "1. 选择人设"
        assert wizard.import_btn.text() == "从文件导入…"
        wizard.import_btn.click()
        assert wizard.current_step() == 4
        assert wizard._selected_vault_id == STAGED_VAULT_ID
        assert wizard.has_unsaved_changes() is False
        wizard.reset_wizard()
        assert wizard.current_step() == 1
    finally:
        wizard.close()


def test_short_term_labels_are_plain_chinese(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.asset_dialogs import PresetEditDialog
    from openvts_live.ui.widgets.wizard import PresetWizardWidget, short_term_size_label

    _app()
    assert [short_term_size_label(kb) for kb in (8, 16, 32, 64)] == [
        "约 0.75 万字",
        "约 1.5 万字",
        "约 3 万字",
        "约 6 万字",
    ]
    repo = _make_repo(tmp_path)
    wizard = PresetWizardWidget(repo)
    dlg = PresetEditDialog(repo, repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID))
    try:
        for widget in (wizard, dlg):
            texts = [btn.text() for btn in widget.short_term_kb_buttons.values()]
            assert texts == ["约 0.75 万字", "约 1.5 万字", "约 3 万字", "约 6 万字"]
            assert not any("K" in text for text in texts)
            assert widget.consol_model_combo.itemText(0) == "跟随全局"
            assert widget.consol_model_combo.itemData(0, 3) == "和聊天用同一个 AI（推荐）"
    finally:
        wizard.close()
        dlg.close()


# ---------------------------------------------------------------------------
# P2-6 / P2-7 / P2-12: preset editor
# ---------------------------------------------------------------------------


def test_preset_editor_inline_persona_edit_and_create(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.asset_dialogs import PresetEditDialog

    _app()
    repo = _make_repo(tmp_path)
    preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    dlg = PresetEditDialog(repo, preset)
    try:
        assert dlg.edit_persona_btn.text() == "编辑人设…"
        assert dlg.new_persona_btn.text() == "＋ 新建人设"
        assert dlg.edit_persona_btn.isEnabled() is True

        editor = dlg.open_persona_editor(exec_dialog=False)
        assert editor is not None
        editor.editor.name_edit.setText("小璃（改名）")
        editor.save_btn.click()
        assert dlg.persona_combo.currentText() == "小璃（改名）"
        assert dlg.persona_combo.currentData() == preset.persona_id

        wizard = dlg.open_new_persona_wizard(exec_dialog=False)
        assert wizard.current_step() == 1  # straight to the create step
        wizard.name_edit.setText("预设里新建的人设")
        for _ in range(4):
            wizard.next_btn.click()
        assert wizard.created_persona is not None
        assert dlg.persona_combo.currentData() == wizard.created_persona.id
        assert dlg.has_unsaved_changes() is True  # preset now points at the new persona
    finally:
        dlg.close()


def test_preset_editor_export_asks_about_memories_and_guards_unsaved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    from openvts_live.ui.widgets import asset_dialogs as ad_mod

    app = _app()
    repo = _make_repo(tmp_path)
    preset = repo.get_preset(BUILTIN_PRESET_LIVELY_FEMALE_ID)
    dlg = ad_mod.PresetEditDialog(repo, preset)
    try:
        assert dlg.reset_btn.text() == "还原出厂预设"
        dlg.show()
        app.processEvents()
        monkeypatch.setattr(ad_mod, "ask_save_before_continue", _never_confirm)

        private = tmp_path / "private.preset.yaml"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(private), ""))
        questions: list[bool] = []
        monkeypatch.setattr(
            ad_mod, "ask_include_memory", lambda parent: questions.append(True) or False
        )
        dlg.export_btn.click()
        assert questions == [True]
        parsed = repo.parse_preset_bundle(private)
        assert parsed["vault"]["facts"] == [] and parsed["vault"]["viewers"] == []

        cancelled_path = tmp_path / "never.preset.yaml"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(cancelled_path), "")
        )
        monkeypatch.setattr(ad_mod, "ask_include_memory", lambda parent: None)
        dlg.export_btn.click()
        assert not cancelled_path.exists()

        # Unsaved edits: 「保存并继续」 writes first, then exports the saved version.
        full = tmp_path / "full.preset.yaml"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(full), ""))
        monkeypatch.setattr(ad_mod, "ask_include_memory", lambda parent: True)
        dlg.name_edit.setText("屏幕上改的名字")
        monkeypatch.setattr(ad_mod, "ask_save_before_continue", lambda parent, action: "save")
        dlg.export_btn.click()
        assert repo.get_preset(preset.id).name == "屏幕上改的名字"
        exported = repo.parse_preset_bundle(full)
        assert exported["preset"]["name"] == "屏幕上改的名字"
        assert len(exported["vault"]["facts"]) == 7

        # Dirty cancel asks; clean cancel closes silently.
        dlg.pitch_slider.setValue(dlg.pitch_slider.value() + 1)
        monkeypatch.setattr(ad_mod, "ask_confirm", lambda *_a, **_kw: False)
        dlg.cancel_btn.click()
        assert dlg.isVisible() is True
        dlg.pitch_slider.setValue(dlg.pitch_slider.value() - 1)
        monkeypatch.setattr(ad_mod, "ask_confirm", _never_confirm)
        dlg.cancel_btn.click()
        assert dlg.isVisible() is False
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# P2-12: viewer-profile form + plain-language vault copy
# ---------------------------------------------------------------------------


def test_viewer_profile_form_requires_nickname_and_generates_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import asset_dialogs as ad_mod

    _app()
    repo = _make_repo(tmp_path)
    meta = repo.create_long_term_vault("viewer_form_vault")
    warnings: list[str] = []
    monkeypatch.setattr(
        ad_mod.InfoBar,
        "warning",
        staticmethod(lambda title, content, **_kw: warnings.append(title)),
    )
    dlg = ad_mod.VaultInspectorDialog(repo, meta)
    try:
        assert dlg.new_viewer_notes_input.placeholderText() == "备注（喜好、梗、注意事项）"
        assert dlg.mounted_label.text() == "暂时没有角色在用这个记忆库"
        assert dlg.reset_btn.text() == "还原出厂记忆库"

        dlg.new_viewer_uid_input.setText("uid_without_name")
        dlg.add_viewer_btn.click()
        assert warnings == ["请填写昵称"]
        assert repo.list_viewer_profiles(meta.id) == []

        dlg.new_viewer_uid_input.clear()
        dlg.new_viewer_nickname_input.setText("小橘")
        dlg.new_viewer_notes_input.setText("爱听钢琴")
        dlg.add_viewer_btn.click()
        profiles = repo.list_viewer_profiles(meta.id)
        assert len(profiles) == 1
        assert profiles[0]["nickname"] == "小橘"
        assert profiles[0]["user_id"].startswith("viewer_")
        assert profiles[0]["notes"] == "爱听钢琴"
    finally:
        dlg.close()

    builtin = ad_mod.VaultInspectorDialog(
        repo, repo.get_long_term_vault(BUILTIN_VAULT_LIVELY_FEMALE_ID)
    )
    try:
        assert "个角色在用：" in builtin.mounted_label.text()
        assert "挂载" not in builtin.mounted_label.text()
    finally:
        builtin.close()


def test_vault_picker_plain_copy_and_suggestions(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.vault_picker import (
        EXISTING_MODE_LABEL,
        LongTermVaultPickerWidget,
        default_vault_name_for,
    )

    _app()
    repo = _make_repo(tmp_path)
    repo.create_long_term_vault("小星的记忆")
    picker = LongTermVaultPickerWidget(repo)
    try:
        assert picker.existing_radio.text() == EXISTING_MODE_LABEL
        assert "挂载" not in EXISTING_MODE_LABEL
        assert picker.name_input.placeholderText() == "例如：小星的粉丝记忆"
        assert not any(label.text() == ".db" for label in picker.findChildren(QLabel))
        items = [picker.vault_list.item(i).text() for i in range(picker.vault_list.count())]
        assert any("个角色在用" in text for text in items)
        assert not any("挂载" in text for text in items)

        picker.set_create_mode(True)
        assert default_vault_name_for("小星") == "小星的记忆"
        assert picker.suggest_new_vault_name(default_vault_name_for("小星")) is True
        assert picker.name_input.text() == "小星的记忆_2"  # made unique
        assert picker.is_name_auto_filled() is True
        picker.name_input.setText("自定义")
        assert picker.suggest_new_vault_name("别的名字") is False
        assert picker.name_input.text() == "自定义"
    finally:
        picker.close()


# ---------------------------------------------------------------------------
# P2-6: card footer copy action + B1-22 guide card copy
# ---------------------------------------------------------------------------


def test_card_footer_copy_action_is_opt_in() -> None:
    from openvts_live.ui.widgets.card_gallery import AssetCardWidget

    _app()
    card = AssetCardWidget(asset_id="ps_1", category="preset", title="预设", primary_text="开播")
    try:
        assert card.copy_btn.isHidden() is True
        assert card.show_copy() is False
        emitted: list[str] = []
        card.copy_requested.connect(emitted.append)
        card.set_show_copy(True)
        assert card.copy_btn.isHidden() is False
        assert card.copy_btn.text() == "拷贝"
        card.copy_btn.click()
        assert emitted == ["ps_1"]
    finally:
        card.close()

    with_copy = AssetCardWidget(asset_id="ps_2", category="preset", title="预设", show_copy=True)
    try:
        assert with_copy.copy_btn.isHidden() is False
    finally:
        with_copy.close()


def test_agent_guide_card_plain_copy_and_compact_hint(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard

    _app()
    repo = _make_repo(tmp_path)
    compact = AgentGuideCard(repo, compact=True, skill_path=tmp_path / "missing.md")
    full = AgentGuideCard(repo, skill_path=tmp_path / "missing.md")
    try:
        compact_texts = [label.text() for label in compact.findChildren(QLabel)]
        assert "让 AI 助手帮你操作（进阶）" in compact_texts
        assert not any("Agent" in text for text in compact_texts)
        assert not any("4 个现成提示词" in text for text in compact_texts)
        assert any("进阶：让其他 AI 帮你写人设" in text for text in compact_texts)
        assert any("工具 / 连接器" in text for text in compact_texts)
        full_texts = [label.text() for label in full.findChildren(QLabel)]
        assert not any("MCP" in text for text in full_texts)
    finally:
        compact.close()
        full.close()
