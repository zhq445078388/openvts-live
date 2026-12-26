"""Tests for Fluent card gallery widgets, mini-wizards, and library page integration."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import DEFAULT_FEMALE_VOICE_ID, DEFAULT_MALE_VOICE_ID


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _seed_repo(tmp_path: Path) -> tuple[AssetRepository, CharacterPreset, RolePersona, VoicePack]:
    repo = AssetRepository(tmp_path / "gallery_data")
    vault = repo.create_long_term_vault("main_vault", "主号记忆库")
    repo.add_vault_fact(vault.id, "观众喜欢听轻音乐")
    repo.upsert_viewer_profile(
        vault.id,
        "bilibili",
        "10086",
        nickname="阿明",
        interaction_count=12,
    )
    persona = RolePersona(
        id="star",
        name="小星",
        system_prompt="温柔开朗的夜间电台主播\n喜欢猫",
        traits=["温柔", "幽默"],
        vts_habits=["微笑歪头"],
        boundaries=["不谈隐私"],
    )
    repo.save_persona(persona)
    pack = VoicePack(
        id="sweet_mix",
        name="清甜晚安音",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(pack)
    preset = CharacterPreset(
        id="star_preset",
        name="小星 · 温柔夜聊",
        persona_id="star",
        voice_pack_id="sweet_mix",
        long_term_vault_id=vault.id,
        pitch_shift=-2.0,
        short_term_max_kb=32,
        consolidation_model_override="model-x",
    )
    repo.save_preset(preset)
    return repo, preset, persona, pack


def test_flow_layout_reflows_and_skips_hidden_widgets(qt_app) -> None:
    del qt_app
    from PySide6.QtWidgets import QWidget

    from openvts_live.ui.widgets.card_gallery import FlowLayout

    host = QWidget()
    layout = FlowLayout(host, margin=0, h_spacing=10, v_spacing=10)
    widgets = [QWidget(host) for _ in range(4)]
    for widget in widgets:
        widget.setFixedSize(100, 50)
        layout.addWidget(widget)

    assert layout.hasHeightForWidth() is True
    assert layout.heightForWidth(450) == 50
    assert layout.heightForWidth(320) == 110

    widgets[1].hide()
    assert layout.heightForWidth(320) == 50


def test_asset_card_signals_badges_and_filtering(qt_app) -> None:
    del qt_app
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QLabel

    from openvts_live.ui.widgets.card_gallery import AssetCardWidget

    card = AssetCardWidget(
        asset_id="p1",
        category="persona",
        title="小星",
        subtitle="温柔夜聊主播",
        badges=("温柔", "幽默", "治愈", "元气"),
        status_badge="自定义",
        primary_text="编辑",
        show_edit=False,
        show_delete=True,
    )
    events: list[tuple[str, str]] = []
    card.clicked.connect(lambda asset_id: events.append(("clicked", asset_id)))
    card.primary_requested.connect(lambda asset_id: events.append(("primary", asset_id)))
    card.delete_requested.connect(lambda asset_id: events.append(("delete", asset_id)))

    assert card.edit_btn.isHidden() is True
    assert card.status_badge == "自定义"
    assert card.primary_text == "编辑"
    badge_texts = [label.text() for label in card.badges_container.findChildren(QLabel)]
    assert badge_texts == ["温柔", "幽默", "治愈", "+1"]
    assert card.matches_filter("温柔") is True
    assert card.matches_filter("自定义") is True
    assert card.matches_filter("不存在") is False

    card.primary_btn.click()
    card.delete_btn.click()
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(6.0, 6.0),
        QPointF(6.0, 6.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    card.mousePressEvent(press)
    assert events == [
        ("primary", "p1"),
        ("delete", "p1"),
        ("clicked", "p1"),
    ]

    card.set_content(title="林晚", subtitle="元气游戏主播", badges=("元气",), status_badge=None)
    assert card.title == "林晚"
    assert card.subtitle == "元气游戏主播"
    assert card.badges == ("元气",)
    assert card.status_badge is None

    card.set_selected(True)
    assert card.is_selected() is True
    card.set_selected(False)
    assert card.is_selected() is False


def test_add_asset_card_and_gallery_filter_keeps_it_visible(qt_app) -> None:
    del qt_app
    from PySide6.QtWidgets import QLabel

    from openvts_live.ui.widgets.card_gallery import (
        AddAssetCardWidget,
        AssetCardWidget,
        CardGalleryWidget,
    )

    gallery = CardGalleryWidget(title="人设库", subtitle="管理角色人设", empty_hint="还没有人设")
    add_card = AddAssetCardWidget("创建新人设", "打开向导", accent_category="persona")
    clicks: list[int] = []
    add_card.clicked.connect(lambda: clicks.append(1))
    cards = [
        AssetCardWidget(asset_id="a", category="persona", title="小星", subtitle="温柔"),
        AssetCardWidget(asset_id="b", category="persona", title="林晚", subtitle="元气"),
    ]
    gallery.set_items(cards, add_card=add_card)

    assert gallery.cards() == cards
    assert gallery.add_card is add_card
    assert add_card.label == "创建新人设"
    assert add_card.hint == "打开向导"

    gallery.set_filter_text("小星")
    assert cards[0].isHidden() is False
    assert cards[1].isHidden() is True
    assert add_card.isHidden() is False
    assert gallery.visible_card_count() == 1

    gallery.set_filter_text("完全不匹配")
    assert gallery.visible_card_count() == 0
    assert add_card.isHidden() is False
    assert gallery.empty_hint_label.isHidden() is False
    assert "没有找到匹配" in gallery.empty_hint_label.text()

    add_card.clicked.emit()
    assert clicks == [1]

    gallery.set_items([], add_card=add_card)
    assert gallery.cards() == []
    assert gallery.empty_hint_label.text() == "还没有人设"
    assert gallery.empty_hint_label.isHidden() is False
    assert add_card.isHidden() is False
    assert any(label.text() == "还没有人设" for label in gallery.findChildren(QLabel))


def test_all_four_library_pages_render_cards_and_trailing_add_card(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.window import OpenVTSMainWindow

    empty_repo = AssetRepository(tmp_path / "empty_data")
    empty_win = OpenVTSMainWindow(repo=empty_repo)

    assert empty_win.home_page.gallery.cards() == []
    assert empty_win.home_page.add_card.label == "创建新预设"
    assert empty_win.home_page.add_card.isHidden() is False
    assert empty_win.home_page.stack.currentWidget() is empty_win.home_page.empty_view
    assert empty_win.home_page.gallery.empty_hint_label.isHidden() is False

    assert empty_win.persona_page.gallery.cards() == []
    assert empty_win.persona_page.add_card.label == "创建新人设"
    assert empty_win.persona_page.add_card.isHidden() is False

    empty_voice_cards = empty_win.voice_page.gallery.cards()
    assert [card.asset_id for card in empty_voice_cards] == [
        DEFAULT_FEMALE_VOICE_ID,
        DEFAULT_MALE_VOICE_ID,
    ]
    assert all(card.status_badge == "内置" for card in empty_voice_cards)
    assert all(card.delete_btn.isHidden() for card in empty_voice_cards)
    assert empty_win.voice_page.add_card.label == "创建新声音"
    assert empty_win.voice_page.add_card.isHidden() is False

    assert empty_win.vault_page.gallery.cards() == []
    assert empty_win.vault_page.add_card.label == "创建新记忆库"
    assert empty_win.vault_page.add_card.isHidden() is False
    empty_win.close()

    repo, preset, _, _ = _seed_repo(tmp_path)
    win = OpenVTSMainWindow(repo=repo)

    preset_cards = win.home_page.gallery.cards()
    assert [card.asset_id for card in preset_cards] == [preset.id]
    preset_card = preset_cards[0]
    assert preset_card.title == preset.name
    assert preset_card.primary_text == "启动"
    assert preset_card.status_badge == "就绪"
    assert any("小星" in badge for badge in preset_card.badges)
    assert any("清甜晚安音" in badge for badge in preset_card.badges)
    assert on_card_text(preset_card, "main_vault.db")
    assert win.home_page.add_card.isHidden() is False
    assert win.home_page.gallery.cards() + [win.home_page.add_card]

    persona_cards = win.persona_page.gallery.cards()
    assert [card.asset_id for card in persona_cards] == ["star"]
    persona_card = persona_cards[0]
    assert persona_card.title == "小星"
    assert persona_card.subtitle == "温柔开朗的夜间电台主播"
    assert persona_card.primary_text == "编辑"
    assert persona_card.status_badge == "自定义"
    assert persona_card.edit_btn.isHidden() is True
    assert "温柔" in persona_card.badges
    assert win.persona_page.add_card.isHidden() is False

    voice_cards = win.voice_page.gallery.cards()
    assert [card.asset_id for card in voice_cards] == [
        DEFAULT_FEMALE_VOICE_ID,
        DEFAULT_MALE_VOICE_ID,
        "sweet_mix",
    ]
    custom_card = voice_cards[-1]
    assert custom_card.title == "清甜晚安音"
    assert custom_card.status_badge == "自定义"
    assert custom_card.primary_text == "编辑"
    assert "女声" in custom_card.badges
    assert "音色 1 轨" in custom_card.badges
    assert custom_card.delete_btn.isHidden() is False
    assert win.voice_page.add_card.isHidden() is False

    vault_cards = win.vault_page.gallery.cards()
    assert [card.asset_id for card in vault_cards] == ["main_vault"]
    vault_card = vault_cards[0]
    assert vault_card.title == "main_vault.db"
    assert vault_card.primary_text == "管理"
    assert vault_card.status_badge == "共享"
    assert "事实 1 条" in vault_card.badges
    assert "观众 1 位" in vault_card.badges
    assert "1 个角色在用" in vault_card.badges
    assert win.vault_page.add_card.isHidden() is False

    win.persona_page.search_input.setText("不存在的人设")
    assert win.persona_page.gallery.visible_card_count() == 0
    assert win.persona_page.add_card.isHidden() is False
    win.persona_page.search_input.setText("小星")
    assert win.persona_page.gallery.visible_card_count() == 1
    win.close()


def on_card_text(card, needle: str) -> bool:
    return needle in card.subtitle or any(needle in badge for badge in card.badges)


def test_persona_mini_wizard_and_page_create_flow(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.mini_wizards import PersonaMiniWizardDialog

    standalone = PersonaMiniWizardDialog()
    assert standalone.current_step() == 0
    assert standalone.choice_step.isHidden() is False
    standalone.choose_create()
    assert standalone.current_step() == 1
    standalone.next_btn.click()
    assert standalone.current_step() == 1
    assert standalone.error_banner.isHidden() is False
    assert "名称" in standalone.error_label.text()
    standalone.close()

    repo, _, _, _ = _seed_repo(tmp_path)
    from openvts_live.ui.window import PersonaLibraryPage

    page = PersonaLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert isinstance(dialog, PersonaMiniWizardDialog)
    assert dialog.editor is not None
    assert dialog._fallback_editor_card.isHidden() is True
    assert dialog.editor.save_btn.isHidden() is True
    dialog.choose_create()
    assert dialog.current_step() == 1

    dialog.next_btn.click()
    assert dialog.current_step() == 1
    assert len(repo.list_personas()) == 1

    dialog.name_edit.setText("小星")
    dialog.next_btn.click()
    assert dialog.current_step() == 1
    assert "同名" in dialog.error_label.text()

    dialog.name_edit.setText("林晚")
    dialog.tagline_edit.setText("元气游戏主播")
    dialog.set_selected_tags(["元气"])
    dialog.editor.traits_edit.setText("元气, 治愈")
    dialog.editor.habits_edit.setText("挥手打招呼")
    dialog.editor.boundaries_edit.setText("不剧透")
    dialog.editor.prompt_edit.setPlainText("爱玩独立游戏的元气主播")
    dialog.next_btn.click()
    assert dialog.current_step() == 2
    dialog.next_btn.click()
    assert dialog.current_step() == 3
    dialog.next_btn.click()
    assert dialog.current_step() == 4
    dialog.next_btn.click()

    assert dialog.created_persona is not None
    persona = repo.get_persona(dialog.created_persona.id)
    assert persona is not None
    assert persona.name == "林晚"
    assert persona.system_prompt == "元气游戏主播\n爱玩独立游戏的元气主播"
    assert persona.traits == ["元气", "治愈"]
    assert persona.vts_habits == ["挥手打招呼"]
    assert persona.boundaries == ["不剧透"]
    assert persona.filter_profanity_and_nsfw is True
    dialog.close()

    page.refresh()
    card_ids = [card.asset_id for card in page.gallery.cards()]
    assert persona.id in card_ids
    assert len(page.gallery.cards()) == 2


def test_voice_mini_wizard_and_page_create_flow(qt_app, tmp_path: Path) -> None:
    del qt_app
    from PySide6.QtWidgets import QDialog

    from openvts_live.ui.widgets.mini_wizards import VoiceMiniWizardDialog

    standalone = VoiceMiniWizardDialog()
    standalone.choose_create()
    assert standalone.current_step() == 1
    standalone.next_btn.click()
    assert standalone.current_step() == 1
    assert "名称" in standalone.error_label.text()
    standalone.close()

    repo, _, _, _ = _seed_repo(tmp_path)
    from openvts_live.ui.window import VoiceLibraryPage

    page = VoiceLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert isinstance(dialog, VoiceMiniWizardDialog)
    assert dialog._fallback_mixer_card.isHidden() is True
    assert dialog.mixer_panel.isHidden() is False
    dialog.choose_create()
    assert dialog.current_step() == 1

    dialog.name_edit.setText("新声线A")
    dialog.gender_combo.setCurrentText("男声")
    tracks = [
        VoiceTrack(
            index=0,
            source_type=VoiceTrackSourceType.BUILTIN,
            voice_id="melo_zh_ZH",
            weight=0.6,
        ),
        VoiceTrack(
            index=1,
            source_type=VoiceTrackSourceType.BUILTIN,
            voice_id="melo_zh_ZH",
            weight=0.4,
        ),
    ]
    dialog.mixer_panel.set_tracks(tracks)
    assert "已配置 2 条音色" in dialog.mixer_panel.summary_label.text()

    # Draft mixer dialog returns the mix without prematurely persisting.
    custom_before = [pack for pack in repo.list_voice_packs() if not pack.is_builtin]
    mixer_dialog = dialog.mixer_panel.open_mixer_dialog(exec_dialog=False)
    assert mixer_dialog.track_count() == 2
    mixer_dialog.save_btn.click()
    assert mixer_dialog.result() == QDialog.DialogCode.Accepted
    assert [pack for pack in repo.list_voice_packs() if not pack.is_builtin] == custom_before
    assert len(dialog.mixer_panel.tracks()) == 2

    dialog.next_btn.click()
    dialog.next_btn.click()
    dialog.next_btn.click()

    assert dialog.created_voice is not None
    saved = repo.get_voice_pack(dialog.created_voice.id)
    assert saved is not None
    assert saved.name == "新声线A"
    assert saved.is_builtin is False
    assert saved.gender == VoiceGender.MALE
    assert len(saved.tracks) == 2
    assert saved.tracks[0].voice_id == "melo_zh_ZH"
    assert saved.tracks[1].voice_id == "melo_zh_ZH"
    dialog.close()

    page.refresh()
    cards = page.gallery.cards()
    assert len(cards) == 4
    created_card = next(card for card in cards if card.asset_id == saved.id)
    assert created_card.title == "新声线A"
    assert created_card.status_badge == "自定义"
    assert created_card.delete_btn.isHidden() is False


def test_vault_mini_wizard_conflict_check_and_initial_facts(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.mini_wizards import VaultMiniWizardDialog

    repo, _, _, _ = _seed_repo(tmp_path)
    from openvts_live.ui.window import VaultLibraryPage

    page = VaultLibraryPage(repo)
    dialog = page.open_create_wizard(exec_dialog=False)
    assert isinstance(dialog, VaultMiniWizardDialog)
    dialog.choose_create()
    assert dialog.current_step() == 1

    dialog.name_edit.setText(" MAIN_VAULT.db ")
    assert dialog.has_name_conflict() is True
    assert dialog.conflict_banner.isHidden() is False
    assert "main_vault.db" in dialog.conflict_label.text()
    assert "main_vault_2" in dialog.conflict_label.text()
    dialog.next_btn.click()
    assert dialog.current_step() == 1
    assert dialog.error_banner.isHidden() is False
    assert "已存在同名记忆库" in dialog.error_label.text()
    assert repo.get_long_term_vault("main_vault_2") is None

    dialog.name_edit.setText("bad/name")
    assert dialog.has_name_conflict() is True
    assert "名称不可用" in dialog.conflict_label.text()
    dialog.next_btn.click()
    assert dialog.current_step() == 1

    dialog.name_edit.setText("fresh_vault")
    assert dialog.has_name_conflict() is False
    assert dialog.conflict_banner.isHidden() is True
    dialog.description_edit.setText("新记忆库用途")
    dialog.next_btn.click()
    assert dialog.current_step() == 2

    dialog.initial_content_edit.setPlainText("- 事实一\n\n事实二\n• 事实三")
    dialog.next_btn.click()

    assert dialog.created_vault is not None
    meta = repo.get_long_term_vault("fresh_vault")
    assert meta is not None
    assert meta.description == "新记忆库用途"
    facts = {fact["content"] for fact in repo.list_vault_facts(meta.id)}
    assert facts == {"事实一", "事实二", "事实三"}
    assert dialog.split_initial_facts("  \n- 一\n* 二\n普通三\n") == ["一", "二", "普通三"]
    dialog.close()

    page.refresh()
    cards = page.gallery.cards()
    fresh_card = next(card for card in cards if card.asset_id == "fresh_vault")
    assert fresh_card.title == "fresh_vault.db"
    assert "事实 3 条" in fresh_card.badges
    assert "未使用" in fresh_card.badges


def test_preset_edit_and_delete_from_cards(qt_app, tmp_path: Path, monkeypatch) -> None:
    del qt_app
    import openvts_live.ui.window as window_mod
    from openvts_live.ui.window import OpenVTSMainWindow

    repo, preset, _, _ = _seed_repo(tmp_path)
    win = OpenVTSMainWindow(repo=repo)
    card = win.home_page.gallery.cards()[0]

    launched: list[str] = []
    monkeypatch.setattr(win.home_page, "open_running", lambda p: launched.append(p.id))
    card.primary_btn.click()
    assert launched == [preset.id]

    dialog = win.home_page.open_preset_edit_dialog(preset.id, exec_dialog=False)
    assert dialog is not None
    dialog.name_edit.setText("小星 · 深夜电台")
    dialog.pitch_slider.setValue(4)
    dialog.set_short_term_max_kb(64)
    dialog.consol_model_combo.addItem("override-model", "override-model")
    dialog.consol_model_combo.setCurrentIndex(dialog.consol_model_combo.count() - 1)
    dialog.save_btn.click()

    updated = repo.get_preset(preset.id)
    assert updated is not None
    assert updated.name == "小星 · 深夜电台"
    assert updated.pitch_shift == 2.0
    assert updated.short_term_max_kb == 64
    assert updated.consolidation_model_override == "override-model"
    assert updated.persona_id == "star"
    assert win.home_page.gallery.cards()[0].title == "小星 · 深夜电台"

    monkeypatch.setattr(window_mod, "ask_confirm", lambda *args, **kwargs: False)
    win.home_page.gallery.cards()[0].delete_btn.click()
    assert repo.get_preset(preset.id) is not None

    monkeypatch.setattr(window_mod, "ask_confirm", lambda *args, **kwargs: True)
    win.home_page.gallery.cards()[0].delete_btn.click()
    assert repo.list_presets() == []
    assert win.home_page.gallery.cards() == []
    assert win.home_page.add_card.isHidden() is False
    assert win.home_page.stack.currentWidget() is win.home_page.empty_view
    win.close()


def test_persona_edit_yaml_export_import_and_delete(qt_app, tmp_path: Path, monkeypatch) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    import openvts_live.ui.window as window_mod
    from openvts_live.ui.window import PersonaLibraryPage

    repo, _, _, _ = _seed_repo(tmp_path)
    page = PersonaLibraryPage(repo)

    dialog = page.open_edit_dialog("star", exec_dialog=False)
    assert dialog is not None
    assert dialog.editor.name_edit.text() == "小星"
    dialog.editor.name_edit.setText("小星改")
    dialog.editor.traits_edit.setText("温柔, 治愈")
    dialog.editor.prompt_edit.setPlainText("更新后的设定")
    dialog.save_btn.click()

    updated = repo.get_persona("star")
    assert updated is not None
    assert updated.name == "小星改"
    assert updated.traits == ["温柔", "治愈"]
    assert updated.system_prompt == "更新后的设定"
    assert page.gallery.cards()[0].title == "小星改"

    export_path = tmp_path / "star.role.yaml"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(export_path), ""),
    )
    dialog.export_btn.click()
    assert export_path.exists()
    assert "小星改" in export_path.read_text(encoding="utf-8")

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(export_path), ""),
    )
    wizard = page.open_create_wizard(exec_dialog=False)
    wizard.choose_import()
    assert wizard.current_step() == 1
    assert wizard.name_edit.text() == "小星改"
    assert wizard.editor.prompt_edit.toPlainText() == "更新后的设定"
    wizard.name_edit.setText("小星改导入")
    for _ in range(4):
        wizard.next_btn.click()
    assert wizard.created_persona is not None
    assert len(repo.list_personas()) == 2
    assert len(page.gallery.cards()) == 2
    wizard.close()

    from PySide6.QtWidgets import QDialog

    captured_refs: list[str] = []

    class _CancelDeleteDlg(window_mod._SafeDeleteReferenceDialog):
        def exec(self) -> int:
            captured_refs.extend(btn.text() for btn in self.open_preset_buttons)
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(window_mod, "_SafeDeleteReferenceDialog", _CancelDeleteDlg)
    assert page._request_delete_persona("star") is False
    assert any("小星 · 温柔夜聊" in label for label in captured_refs)
    assert repo.get_persona("star") is not None

    class _ReplaceDeleteDlg(window_mod._SafeDeleteReferenceDialog):
        def exec(self) -> int:
            self.replacement_combo.setCurrentIndex(0)
            self._on_replace_and_delete()
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(window_mod, "_SafeDeleteReferenceDialog", _ReplaceDeleteDlg)
    assert page._request_delete_persona("star") is True
    assert repo.get_persona("star") is None
    assert len(page.gallery.cards()) == 1


def test_voice_edit_export_and_delete(qt_app, tmp_path: Path, monkeypatch) -> None:
    del qt_app
    from PySide6.QtWidgets import QFileDialog

    import openvts_live.ui.window as window_mod
    from openvts_live.ui.window import VoiceLibraryPage

    repo, _, _, _ = _seed_repo(tmp_path)
    page = VoiceLibraryPage(repo)

    builtin_dialog = page.open_edit_dialog(DEFAULT_FEMALE_VOICE_ID, exec_dialog=False)
    assert builtin_dialog is not None
    assert builtin_dialog.builtin_banner.isHidden() is False
    assert builtin_dialog.reset_btn.isHidden() is False
    assert builtin_dialog.save_btn.isHidden() is False
    dialog = page.open_edit_dialog("sweet_mix", exec_dialog=False)
    assert dialog is not None
    dialog.name_edit.setText("清甜晚安音改")
    dialog.save_btn.click()
    renamed = repo.get_voice_pack("sweet_mix")
    assert renamed is not None
    assert renamed.name == "清甜晚安音改"
    page.refresh()
    custom_card = next(card for card in page.gallery.cards() if card.asset_id == "sweet_mix")
    assert custom_card.title == "清甜晚安音改"

    export_path = tmp_path / "builtin.voice.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(export_path), ""),
    )
    builtin_card = next(
        card for card in page.gallery.cards() if card.asset_id == DEFAULT_FEMALE_VOICE_ID
    )
    assert builtin_card.primary_text == "编辑"
    reopened = page.open_edit_dialog(DEFAULT_FEMALE_VOICE_ID, exec_dialog=False)
    assert reopened is not None
    reopened.export_btn.click()
    assert export_path.exists()
    assert '"builtin_female"' in export_path.read_text(encoding="utf-8")

    captured: list[str] = []
    monkeypatch.setattr(
        window_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: captured.append(text) or False,
    )
    assert page._request_delete_voice("sweet_mix") is False
    assert "小星 · 温柔夜聊" in captured[-1]
    assert repo.get_voice_pack("sweet_mix") is not None

    monkeypatch.setattr(window_mod, "ask_confirm", lambda *args, **kwargs: True)
    assert page._request_delete_voice(DEFAULT_FEMALE_VOICE_ID) is False
    assert repo.get_voice_pack(DEFAULT_FEMALE_VOICE_ID) is not None
    assert page._request_delete_voice("sweet_mix") is True
    assert repo.get_voice_pack("sweet_mix") is None
    page.refresh()
    assert [card.asset_id for card in page.gallery.cards()] == [
        DEFAULT_FEMALE_VOICE_ID,
        DEFAULT_MALE_VOICE_ID,
    ]


def test_vault_inspector_and_safe_delete(qt_app, tmp_path: Path, monkeypatch) -> None:
    del qt_app
    import openvts_live.ui.window as window_mod
    from openvts_live.ui.window import VaultLibraryPage

    repo, _, _, _ = _seed_repo(tmp_path)
    page = VaultLibraryPage(repo)

    dialog = page.open_inspector_dialog("main_vault", exec_dialog=False)
    assert dialog is not None
    assert "小星 · 温柔夜聊" in dialog.mounted_label.text()
    assert dialog.facts_list.count() == 1
    assert dialog.viewers_list.count() == 1

    dialog.new_fact_input.setText("新增事实")
    dialog.add_fact_btn.click()
    assert dialog.facts_list.count() == 2
    card = page.gallery.cards()[0]
    assert "事实 2 条" in card.badges
    assert "观众 1 位" in card.badges

    dialog.facts_list.setCurrentRow(0)
    dialog.del_fact_btn.click()
    assert len(repo.list_vault_facts("main_vault")) == 1
    dialog.detail_tabs.setCurrentIndex(1)
    dialog.viewers_list.setCurrentRow(0)
    dialog.del_viewer_btn.click()
    assert repo.list_viewer_profiles("main_vault") == []
    assert "观众 0 位" in page.gallery.cards()[0].badges
    dialog.close()

    from PySide6.QtWidgets import QDialog

    disabled_states: list[bool] = []

    class _NoReplacementVaultDlg(window_mod._SafeDeleteReferenceDialog):
        def exec(self) -> int:
            disabled_states.append(self.replace_and_delete_btn.isEnabled())
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(window_mod, "_SafeDeleteReferenceDialog", _NoReplacementVaultDlg)
    assert page._request_delete_vault("main_vault") is False
    assert disabled_states == [False]
    assert repo.get_long_term_vault("main_vault") is not None
    assert page.refresh() is None
    mounted_card = page.gallery.cards()[0]
    mounted_card.delete_btn.click()
    assert repo.get_long_term_vault("main_vault") is not None

    captured: list[str] = []
    monkeypatch.setattr(
        window_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: captured.append(text) or True,
    )
    assert page._request_delete_vault("main_vault", force=True) is True
    assert "小星 · 温柔夜聊" in captured[-1]
    assert repo.get_long_term_vault("main_vault") is None
    assert page.gallery.cards() == []
    assert page.add_card.isHidden() is False


def test_vault_inspector_add_viewer_preserves_existing_stats(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.window import VaultLibraryPage

    repo, _, _, _ = _seed_repo(tmp_path)
    page = VaultLibraryPage(repo)
    dialog = page.open_inspector_dialog("main_vault", exec_dialog=False)
    assert dialog is not None
    dialog.detail_tabs.setCurrentIndex(1)
    assert dialog.viewers_list.count() == 1

    dialog.new_viewer_platform_input.setText("抖音")
    dialog.new_viewer_uid_input.setText("dy_42")
    dialog.new_viewer_nickname_input.setText("新观众")
    dialog.new_viewer_notes_input.setText("喜欢轻松聊天")
    dialog.add_viewer_btn.click()
    assert dialog.viewers_list.count() == 2
    profiles = {
        (item["platform"], item["user_id"]): item
        for item in repo.list_viewer_profiles("main_vault")
    }
    assert profiles[("抖音", "dy_42")]["nickname"] == "新观众"
    assert profiles[("抖音", "dy_42")]["notes"] == "喜欢轻松聊天"

    # Re-adding the same viewer keeps existing interaction stats while updating notes.
    assert dialog.add_viewer("bilibili", "10086", "阿明改", "新备注") is True
    preserved = next(
        item for item in repo.list_viewer_profiles("main_vault") if item["user_id"] == "10086"
    )
    assert preserved["interaction_count"] == 12
    assert preserved["nickname"] == "阿明改"
    assert preserved["notes"] == "新备注"
    dialog.close()


def test_voice_picker_delete_requires_confirmation_and_warns_mounted(
    qt_app,
    tmp_path: Path,
    monkeypatch,
) -> None:
    del qt_app
    import openvts_live.ui.widgets.voice_picker as vp_mod

    repo, _, _, pack = _seed_repo(tmp_path)
    picker = vp_mod.VoicePickerWidget(repo)
    picker.select_voice(pack.id)
    captured: list[str] = []
    monkeypatch.setattr(
        vp_mod,
        "ask_confirm",
        lambda parent, title, text, **kwargs: captured.append(text) or False,
    )
    picker.delete_btn.click()
    assert repo.get_voice_pack(pack.id) is not None
    assert any("小星 · 温柔夜聊" in text for text in captured)

    monkeypatch.setattr(vp_mod, "ask_confirm", lambda *args, **kwargs: True)
    picker.delete_btn.click()
    assert repo.get_voice_pack(pack.id) is None
    assert picker.selected_voice_id() == DEFAULT_FEMALE_VOICE_ID
    picker.close()
