"""Unit tests for local atomic storage and headless Qt desktop shell."""

from __future__ import annotations

import os
import sqlite3
import zipfile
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
from openvts_live.models.config import LATEST_2026_PROVIDER_PRESETS, ThinkingEffort
from openvts_live.storage import (
    BUILTIN_VOICE_IDS,
    DEFAULT_FEMALE_VOICE_ID,
    DEFAULT_MALE_VOICE_ID,
    VOICEMIXER_PRESETS,
    AssetRepository,
    BuiltinAssetError,
    VaultAlreadyExistsError,
    filter_voicemixer_presets,
)

# ---------------------------------------------------------------------------
# Storage tests
# ---------------------------------------------------------------------------


def test_fresh_repository_starts_empty_with_builtin_voices(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    assert repo.list_presets() == []
    assert repo.list_personas() == []
    assert repo.list_long_term_vaults() == []

    voices = repo.list_voice_packs()
    assert [v.id for v in voices] == [DEFAULT_FEMALE_VOICE_ID, DEFAULT_MALE_VOICE_ID]
    assert [v.name for v in voices] == ["默认中文音色", "默认英文音色"]
    assert all(v.is_builtin for v in voices)
    assert list(repo.voices_dir.glob("*.json")) == []


def test_voicemixer_catalog_exact_7_counts_and_filters() -> None:
    assert len(VOICEMIXER_PRESETS) == 6
    assert len({entry.id for entry in VOICEMIXER_PRESETS}) == 6
    assert len(filter_voicemixer_presets(language="ZH")) == 1
    assert len(filter_voicemixer_presets(language="JP")) == 0
    assert len(filter_voicemixer_presets(language="EN")) == 5
    assert len(filter_voicemixer_presets(query="EN-US")) == 1


def test_persona_crud_and_role_yaml_roundtrip(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    persona = RolePersona(
        id="star_role",
        name="小星",
        system_prompt="温柔开朗的夜间电台主播",
        traits=["温柔", "幽默"],
        vts_habits=["微笑歪头"],
        boundaries=["不谈隐私"],
    )
    repo.save_persona(persona)
    loaded = repo.get_persona("star_role")
    assert loaded == persona

    exported = tmp_path / "star.role.yaml"
    repo.export_persona_yaml("star_role", exported)
    assert exported.exists()

    # Non-overwrite import preserves original and assigns unique ID.
    imported = repo.import_persona_yaml(exported, overwrite=False)
    assert imported.id != "star_role"
    assert imported.name == "小星"
    assert imported.traits == ["温柔", "幽默"]
    assert len(repo.list_personas()) == 2

    assert repo.delete_persona(imported.id) is True
    assert repo.get_persona(imported.id) is None


def test_voice_pack_crud_and_export_strips_raw_audio(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    for builtin_id in BUILTIN_VOICE_IDS:
        with pytest.raises(BuiltinAssetError):
            repo.delete_voice_pack(builtin_id)
        with pytest.raises(BuiltinAssetError):
            repo.save_voice_pack(
                VoicePack(id=builtin_id, name="篡改", is_builtin=False, gender=VoiceGender.FEMALE)
            )

    custom = VoicePack(
        id="sweet_mix",
        name="清甜混音",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=0.6,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(tmp_path / "secret_ref.wav")],
                weight=0.4,
            ),
        ],
    )
    repo.save_voice_pack(custom)
    assert repo.get_voice_pack("sweet_mix") is not None

    exported = tmp_path / "sweet_mix.voicepack"
    sentinel = b"EXISTING_EXPORT_TARGET_INTACT"
    exported.write_bytes(sentinel)
    # Missing referenced file -> default full export refuses and preserves existing target.
    with pytest.raises(ValueError, match="缺少可导出的参考音频与固定特征"):
        repo.export_voice_pack("sweet_mix", exported)
    assert exported.read_bytes() == sentinel

    # Explicit config-only export strips host paths and raw audio.
    repo.export_voice_pack("sweet_mix", exported, include_assets=False)
    assert zipfile.is_zipfile(exported)
    with zipfile.ZipFile(exported, "r") as zf:
        raw_manifest = zf.read("manifest.json").decode("utf-8")
        assert "secret_ref.wav" not in raw_manifest
        assert zf.namelist() == ["manifest.json"]

    imported = repo.import_voice_pack(exported)
    assert imported.id != "sweet_mix"
    assert imported.is_builtin is False
    assert all(track.file_paths == [] for track in imported.tracks)


def test_atomic_duplicate_vault_rejection_preserves_existing_data(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    vault = repo.create_long_term_vault("Star_Memory", description="主号记忆库")
    assert vault.id == "star_memory"
    assert vault.filename == "star_memory.db"

    fact_id = repo.add_vault_fact(vault.id, "观众喜欢听轻音乐", category="preference", importance=5)
    repo.upsert_viewer_profile(
        vault.id,
        "bilibili",
        "10086",
        nickname="阿明",
        interaction_count=12,
        gift_tags=["舰长"],
        preferences=["魂系游戏"],
    )

    # Duplicate checks (different case and trailing .db) MUST fail without overwriting!
    for dup_name in ("star_memory", "STAR_MEMORY", "star_memory.db", "  Star_Memory.DB "):
        with pytest.raises(VaultAlreadyExistsError) as exc_info:
            repo.create_long_term_vault(dup_name)
        assert exc_info.value.existing_filename == "star_memory.db"
        assert exc_info.value.suggested_name == "star_memory_2"

    # Verify original SQLite content and FTS5 table remain untouched.
    facts = repo.list_vault_facts(vault.id)
    assert len(facts) == 1
    assert facts[0]["id"] == fact_id
    assert facts[0]["content"] == "观众喜欢听轻音乐"
    assert len(repo.list_vault_facts(vault.id, query="轻音乐")) == 1

    profiles = repo.list_viewer_profiles(vault.id)
    assert len(profiles) == 1
    assert profiles[0]["nickname"] == "阿明"
    assert profiles[0]["gift_tags"] == ["舰长"]

    # Confirm FTS5 virtual table exists in SQLite schema.
    conn = sqlite3.connect(vault.path)
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    conn.close()
    assert {"viewer_profiles", "long_term_memories", "memories_fts"}.issubset(tables)

    # Creating with suggested name succeeds cleanly.
    second = repo.create_long_term_vault("star_memory_2")
    assert second.filename == "star_memory_2.db"


def test_shared_vault_mounted_presets_and_short_term_buffer(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    vault = repo.create_long_term_vault("shared_vault")
    persona = RolePersona(id="p1", name="角色一")
    repo.save_persona(persona)

    preset_a = CharacterPreset(
        id="preset_a",
        name="预设A",
        persona_id="p1",
        voice_pack_id=DEFAULT_FEMALE_VOICE_ID,
        long_term_vault_id=vault.id,
        pitch_shift=-2.0,
    )
    preset_b = CharacterPreset(
        id="preset_b",
        name="预设B",
        persona_id="p1",
        voice_pack_id=DEFAULT_MALE_VOICE_ID,
        long_term_vault_id=vault.id,
        pitch_shift=1.5,
    )
    repo.save_preset(preset_a)
    repo.save_preset(preset_b)

    mounted = repo.get_vault_mounted_presets(vault.id)
    assert [p.id for p in mounted] == ["preset_a", "preset_b"]

    with pytest.raises(ValueError, match="挂载"):
        repo.delete_long_term_vault(vault.id)

    repo.append_short_term_entry("preset_a", "第一句", role="user", max_items=2)
    repo.append_short_term_entry("preset_a", "第二句", role="assistant", max_items=2)
    repo.append_short_term_entry("preset_a", "第三句", role="user", max_items=2)
    buf = repo.load_short_term_buffer("preset_a")
    assert len(buf) == 2
    assert [e["text"] for e in buf] == ["第二句", "第三句"]


# ---------------------------------------------------------------------------
# Headless Qt UI tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_main_window_empty_home_nav_and_wizard_step1(qt_app, tmp_path: Path) -> None:
    del qt_app
    from PySide6.QtWidgets import QSlider

    from openvts_live.ui.window import OpenVTSMainWindow

    repo = AssetRepository(tmp_path / "ui_data")
    win = OpenVTSMainWindow(repo=repo)

    # Empty home state
    assert win.home_page.stack.currentWidget() is win.home_page.empty_view

    # 5 sibling navigation items (including top-level 模型适配)
    nav_texts = [
        win.home_page.objectName(),
        win.persona_page.objectName(),
        win.voice_page.objectName(),
        win.vault_page.objectName(),
        win.model_adapter_page.objectName(),
    ]
    assert len(set(nav_texts)) == 5
    assert win.stackedWidget.count() == 5

    # Home header exposes tier badge + tier switcher + preflight + search box;
    # Voice header exposes tier switcher + search box; other library headers search box only.
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QLineEdit

    for page in (win.home_page, win.persona_page, win.voice_page, win.vault_page):
        header_widgets = [
            page.gallery.header_actions_layout.itemAt(index).widget()
            for index in range(page.gallery.header_actions_layout.count())
        ]
        if page is win.home_page:
            assert len(header_widgets) == 4
            assert isinstance(header_widgets[0], QLabel)
            assert isinstance(header_widgets[1], QComboBox)
            assert isinstance(header_widgets[2], QAbstractButton)
            assert header_widgets[2].text() == "开播前检查"
            assert isinstance(header_widgets[3], QLineEdit)
        elif page is win.voice_page:
            assert len(header_widgets) == 2
            assert isinstance(header_widgets[0], QComboBox)
            assert isinstance(header_widgets[1], QLineEdit)
        else:
            assert len(header_widgets) == 1
            assert isinstance(header_widgets[0], QLineEdit)
    editor_btn_texts = [b.text() for b in win.persona_page.editor.findChildren(QAbstractButton)]
    assert all("role.yaml" not in txt for txt in editor_btn_texts)

    # VoicePickerWidget / VoiceLibraryPage has NO pitch slider
    assert win.voice_page.voice_picker.findChildren(QSlider) == []

    # Wizard opens directly on Step 1 (skip_choice=True); landing choice is hidden
    win.home_page.open_wizard()
    assert win.home_page.stack.currentWidget() is win.home_page.wizard
    assert win.home_page.wizard.is_choice_skipped() is True
    assert win.home_page.wizard.current_step() == 1
    assert win.home_page.wizard.choice_step.isHidden() is True
    assert win.home_page.wizard.persona_picker_container.isHidden() is False
    assert win.home_page.wizard.persona_editor.isHidden() is True

    win.home_page.wizard.toggle_persona_editor_btn.click()
    assert win.home_page.wizard.persona_editor.isHidden() is False
    win.close()


def test_vault_picker_duplicate_warning_and_one_click_recovery(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.vault_picker import LongTermVaultPickerWidget

    repo = AssetRepository(tmp_path / "vault_ui_data")
    repo.create_long_term_vault("main_vault")

    picker = LongTermVaultPickerWidget(repo)
    picker.set_create_mode(True)
    picker.name_input.setText("main_vault")

    assert picker.duplicate_warning_banner.isHidden() is False
    assert picker.create_confirm_btn.isEnabled() is False
    assert "main_vault.db" in picker.warning_label.text()
    assert picker.use_suggested_btn.text() == "改用建议新名"
    assert picker.mount_existing_btn.text() == "改为直接挂载该已有库"

    # 1-click suggested name clears warning and enables creation
    picker.use_suggested_btn.click()
    assert picker.name_input.text() == "main_vault_2"
    assert picker.duplicate_warning_banner.isHidden() is True
    assert picker.create_confirm_btn.isEnabled() is True

    # Re-trigger conflict and test 1-click mount existing
    picker.name_input.setText("main_vault")
    assert picker.duplicate_warning_banner.isHidden() is False
    picker.mount_existing_btn.click()
    assert picker.existing_radio.isChecked() is True
    assert picker.selected_vault_id() == "main_vault"
    picker.close()


def test_voice_mixer_and_track_voice_picker_dialog(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.voice_picker import TrackVoicePickerDialog, VoiceMixerDialog

    repo = AssetRepository(tmp_path / "voice_ui_data")
    mixer = VoiceMixerDialog(repo)
    assert mixer.track_count() == 2
    assert mixer.track_percentages() == ["占 50%", "占 50%"]

    # Every empty track button reads cleanly "＋ 添加音色" with no extra subtext
    for _, _, _, btn in mixer._track_widgets:
        assert btn.text() == "＋ 添加音色"

    mixer.add_track_btn.click()
    assert mixer.track_count() == 3
    mixer.close()

    picker = TrackVoicePickerDialog()
    assert picker.tabs.tabText(0) == "内置音色"
    assert picker.tabs.tabText(1) == "来自文件"
    assert picker.voice_list.count() == 6
    assert "日语" not in picker._lang_buttons
    picker._lang_buttons["中文"].click()
    assert picker.voice_list.count() == 1
    picker._lang_buttons["英文"].click()
    assert picker.voice_list.count() == 5
    picker.close()


def test_avatar_mirror_running_view_and_settings_dialog(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.avatar_mirror import AvatarMirrorWidget
    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    avatar = AvatarMirrorWidget()
    avatar.resize(260, 280)
    avatar.set_frame(
        {
            "FaceAngleX": 12.0,
            "FaceAngleZ": -8.0,
            "FacePositionY": 4.0,
            "EyeOpenLeft": 0.1,
            "EyeOpenRight": 1.0,
            "MouthSmile": 0.9,
            "MouthOpen": 0.6,
        }
    )
    avatar.trigger_demo("smile")
    pixmap = avatar.grab()
    assert not pixmap.isNull()
    avatar.close()

    repo = AssetRepository(tmp_path / "run_ui_data")
    vault = repo.create_long_term_vault("run_vault")
    persona = RolePersona(id="rp1", name="星辰")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="ps1",
        name="星辰预设",
        persona_id="rp1",
        voice_pack_id=DEFAULT_FEMALE_VOICE_ID,
        long_term_vault_id=vault.id,
        pitch_shift=-2.0,
    )
    repo.save_preset(preset)

    running = RunningViewWidget(repo)
    running.load_preset(preset)
    assert running.advanced_panel.isHidden() is True
    running.test_input.setText("晚上好")
    running.send_test_btn.click()
    assert "还没配置大模型" in running.hint_label.text()
    assert "收到：晚上好" not in running.subtitle_label.text()
    assert len(repo.load_short_term_buffer("ps1")) == 0
    running.advanced_toggle_btn.click()
    assert running.advanced_panel.isHidden() is False
    running.close()

    settings = SettingsDialog(repo)
    assert [settings.tabs.tabText(i) for i in range(settings.tabs.count())] == [
        "大模型",
        "VTube Studio",
        "声音与弹幕",
        "存储管理",
        "关于",
    ]
    assert settings.about_brand_label.text() == "NakaLive"
    assert "中之姬" not in settings.about_brand_label.text()
    from openvts_live import __version__

    assert __version__ in settings.about_desc_label.text()
    assert settings.provider_combo.count() == len(LATEST_2026_PROVIDER_PRESETS)
    assert settings.chat_effort_combo.currentData() == ThinkingEffort.LOW.value
    assert settings.role_effort_combo.currentData() == ThinkingEffort.MEDIUM.value
    assert settings.consol_effort_combo.currentData() == ThinkingEffort.MEDIUM.value
    assert settings.vts_profile_combo.currentData() == "ios"
    assert settings.vts_profile_combo.count() == 2
    assert settings.vts_profile_combo.itemText(0) == "标准模式（iOS，推荐）"
    assert settings.vts_profile_combo.itemText(1) == "扩展口型模式（VBridger）"
    settings.vts_profile_combo.setCurrentIndex(1)
    saved_cfg = settings.build_config()
    assert saved_cfg.vts.tracking_profile == "vbridger"
    repo.save_config(saved_cfg)
    settings.close()

    reloaded = SettingsDialog(repo)
    assert reloaded.vts_profile_combo.currentData() == "vbridger"
    reloaded.close()

    from openvts_live.ui.window import OpenVTSMainWindow
    from openvts_live.vts.mixer import VTSController

    controller = VTSController(tracking_profile="ios")
    win = OpenVTSMainWindow(repo=repo, vts_controller=controller)
    win._on_settings_saved(saved_cfg)
    assert controller.tracking_profile == "vbridger"

    # Saved config set back to ios while active controller has CLI override vbridger:
    # opening SettingsDialog must display the active controller mode.
    ios_cfg = saved_cfg.model_copy(deep=True)
    ios_cfg.vts.tracking_profile = "ios"
    repo.save_config(ios_cfg)
    active_dialog = win.open_settings_dialog(exec_dialog=False)
    assert active_dialog.vts_profile_combo.currentData() == "vbridger"
    active_dialog.close()
    win.close()


def test_ui_copy_has_no_forbidden_engineering_jargon() -> None:
    forbidden = (
        "Map-Reduce",
        "O(1)",
        "PySide6-Fluent",
        "纯 CPU Kokoro",
        "不依赖上下文",
        "其余 101 个原料",
        "内置 103 声线 / 来自文件",
        "70MB+",
        "FTS5",
        "SLERP",
        "Style Tensor",
    )
    ui_root = Path("src/openvts_live/ui")
    for py_file in sorted(ui_root.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in content, f"Found forbidden jargon {bad!r} in {py_file}"


def test_stt_inline_hint_reports_degraded_energy_vad_mode() -> None:
    from openvts_live.ui.window import HomePresetsPage

    class _StubOrch:
        def __init__(self, status: dict[str, object]) -> None:
            self._status = status

        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, object]:
            return dict(self._status)

    def _hint(status: dict[str, object]) -> str:
        return HomePresetsPage._format_inline_hints(
            None,  # type: ignore[arg-type]
            _StubOrch(status),  # type: ignore[arg-type]
        )

    degraded = _hint({"ready": True, "asr_ready": True, "vad_ready": False})
    assert "听音识别已就绪" in degraded
    assert "基础人声检测" in degraded
    assert "EnergyVAD" not in degraded
    assert "Silero" not in degraded
    assert "尚未下载" not in degraded

    missing = _hint({"ready": False, "asr_ready": False, "vad_ready": False})
    assert "尚未下载" in missing

    ready = _hint({"ready": True, "asr_ready": True, "vad_ready": True})
    assert "语音识别" not in ready


def test_custom_data_dir_rebases_default_paths_and_keeps_explicit(tmp_path: Path) -> None:
    from openvts_live.cli import _resolve_saved_app_config
    from openvts_live.models.config import (
        AppConfig,
        AudioConfig,
        VTSConfig,
        rebase_default_config_paths,
    )

    custom = tmp_path / "custom_data"
    repo = AssetRepository(custom)
    cfg = repo.load_config()
    assert cfg.audio.tts_runtime_dir == str(custom / "tts_runtime")
    assert cfg.audio.stt_models_dir == str(custom / "models" / "stt")
    assert cfg.vts.token_path == str(custom / "vts.token")
    assert cfg.data_dir == str(custom)

    explicit = AppConfig(
        audio=AudioConfig(tts_runtime_dir="D:/my_tts_runtime", stt_models_dir="./elsewhere/stt"),
        vts=VTSConfig(token_path="tokens/me.token"),
        data_dir=str(custom),
    )
    repo.save_config(explicit)
    loaded = repo.load_config()
    assert loaded.audio.tts_runtime_dir == "D:/my_tts_runtime"
    assert loaded.audio.stt_models_dir == "./elsewhere/stt"
    assert loaded.vts.token_path == "tokens/me.token"

    other = tmp_path / "other_data"
    cli_cfg = _resolve_saved_app_config(other)
    assert cli_cfg.audio.tts_runtime_dir == str(other / "tts_runtime")
    assert cli_cfg.audio.stt_models_dir == str(other / "models" / "stt")
    assert cli_cfg.vts.token_path == str(other / "vts.token")

    default_cfg = AppConfig()
    assert rebase_default_config_paths(default_cfg, Path.cwd() / "data") is default_cfg


def test_running_view_without_controller_reports_vts_offline(qt_app, tmp_path: Path) -> None:
    del qt_app
    from openvts_live.ui.widgets.running_view import RunningViewWidget

    repo = AssetRepository(tmp_path / "offline_running_data")
    view = RunningViewWidget(repo)
    view.refresh_status()
    assert "未连接 VTS" in view.status_vts.text()
    view.close()


def test_preset_wizard_step4_voice_preview_with_pitch_and_cancel(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    import time

    import numpy as np

    from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
    from openvts_live.tts.engine import SynthesizedAudio
    from openvts_live.ui.widgets import voice_picker as vp_mod
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    class _FakeWizardEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **_kwargs) -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.ones(2400, dtype=np.float32) * 0.05,
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v",
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="wizard-test",
            )

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "openvts_live.tts.factory.create_tts_engine",
        lambda *_a, **_kw: _FakeWizardEngine(),
    )

    repo = AssetRepository(tmp_path / "wizard_preview_data")
    wizard = PresetWizardWidget(repo)
    wizard.choose_create()
    wizard._go_to_step(3)
    assert wizard.preview_voice_btn.text() == "试听当前声音"

    wizard.set_pitch_shift(3.0)
    wizard._on_preview_voice()
    assert wizard._preview_worker is not None
    assert wizard._preview_worker._pitch_shift == 3.0
    assert wizard.preview_voice_btn.text() == "停止试听"

    deadline = time.monotonic() + 8.0
    while wizard._preview_worker is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.05)
    qt_app.processEvents()
    assert wizard._preview_worker is None
    assert wizard.preview_voice_btn.text() == "试听当前声音"
    assert "试听完成" in wizard.preview_status_label.text()

    # Toggle click cancels active playback cleanly
    wizard._on_preview_voice()
    assert wizard._preview_worker is not None
    wizard._on_preview_voice()
    assert wizard._preview_worker is not None
    progress = wizard._preview_progress_dialog
    assert progress is not None
    progress.cancel_btn.click()
    deadline = time.monotonic() + 3.0
    while wizard._preview_worker is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.02)
    assert wizard._preview_worker is None
    assert wizard.preview_status_label.text() == "试听已取消"

    # Leaving Step 4 cancels active playback cleanly
    wizard._on_preview_voice()
    assert wizard._preview_worker is not None
    wizard._go_to_step(2)
    deadline = time.monotonic() + 3.0
    while wizard._preview_worker is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.02)
    assert wizard._preview_worker is None
    assert wizard.preview_voice_btn.text() == "试听当前声音"

    # Staged imported voice pack resolves properly for preview
    staged = VoicePack(
        id="staged_test_voice",
        name="导入测试声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=1.0,
            )
        ],
    )
    wizard._staged_import = {"voice_pack": staged}
    wizard.voice_picker.set_staged_voice(staged)
    wizard.voice_picker.select_voice(vp_mod.STAGED_VOICE_ID)
    resolved = wizard._resolve_preview_voice_pack()
    assert resolved is not None and resolved.id == "staged_test_voice"

    wizard.close()
    qt_app.processEvents()
    deadline = time.monotonic() + 2.0
    while vp_mod._ACTIVE_PREVIEW_WORKERS and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.02)
    assert not vp_mod._ACTIVE_PREVIEW_WORKERS


def test_checkable_short_term_kb_buttons_exclusive_and_visually_highlighted(
    qt_app,
    tmp_path: Path,
) -> None:
    """Verify 8K/16K/32K/64K buttons are mutually exclusive and render distinct checked pixels."""
    import numpy as np

    from openvts_live.ui.widgets.asset_dialogs import PresetEditDialog
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    def _avg_bg_rgb(btn) -> tuple[float, float, float]:
        img = btn.grab().toImage()
        bw, bh = img.width(), img.height()
        pts = [
            img.pixelColor(x, y)
            for x in range(max(2, bw // 6), max(3, bw // 3))
            for y in range(max(2, bh // 6), max(3, bh // 3))
        ]
        return (
            float(np.mean([c.red() for c in pts])),
            float(np.mean([c.green() for c in pts])),
            float(np.mean([c.blue() for c in pts])),
        )

    repo = AssetRepository(tmp_path / "checkable_kb_ui")
    vault = repo.create_long_term_vault("kb_vault")
    persona = RolePersona(id="rp_kb", name="测试角色")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="ps_kb",
        name="测试预设",
        persona_id=persona.id,
        voice_pack_id=DEFAULT_FEMALE_VOICE_ID,
        long_term_vault_id=vault.id,
        short_term_max_kb=32,
    )
    repo.save_preset(preset)

    wizard = PresetWizardWidget(repo)
    wizard.show()
    wizard._go_to_step(2)
    qt_app.processEvents()
    for kb in (8, 16, 64, 32):
        wizard.short_term_kb_buttons[kb].click()
        qt_app.processEvents()
        assert wizard.selected_short_term_max_kb() == kb
        checked = [k for k, b in wizard.short_term_kb_buttons.items() if b.isChecked()]
        assert checked == [kb]
    active_rgb = _avg_bg_rgb(wizard.short_term_kb_buttons[32])
    inactive_rgb = _avg_bg_rgb(wizard.short_term_kb_buttons[8])
    assert active_rgb[2] > active_rgb[0] + 80
    assert np.linalg.norm(np.array(active_rgb) - np.array(inactive_rgb)) > 100
    wizard.close()

    dlg = PresetEditDialog(repo, preset)
    dlg.show()
    qt_app.processEvents()
    for kb in (8, 64, 16):
        dlg.short_term_kb_buttons[kb].click()
        qt_app.processEvents()
        assert dlg.selected_short_term_max_kb() == kb
        checked = [k for k, b in dlg.short_term_kb_buttons.items() if b.isChecked()]
        assert checked == [kb]
    active_rgb = _avg_bg_rgb(dlg.short_term_kb_buttons[16])
    inactive_rgb = _avg_bg_rgb(dlg.short_term_kb_buttons[64])
    assert active_rgb[2] > active_rgb[0] + 80
    assert np.linalg.norm(np.array(active_rgb) - np.array(inactive_rgb)) > 100
    dlg.close()
