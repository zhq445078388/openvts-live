"""Wave 2A-1 tests: config presets/speech_style and SettingsDialog P2-2 / P2-4 / P2-12."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from openvts_live.llm.sniffer import PingResult
from openvts_live.models.config import (
    LATEST_2026_PROVIDER_PRESETS,
    AppConfig,
    AudioConfig,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets import settings_dialog as sd_mod
from openvts_live.ui.widgets.settings_dialog import TAB_LLM, TAB_VOICE, TAB_VTS, SettingsDialog


def _app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path)
    repo.save_config(AppConfig())
    return repo


# ---------------------------------------------------------------------------
# 1. Config: ProviderPreset.api_key_url & display_name & AudioConfig.speech_style
# ---------------------------------------------------------------------------


def test_provider_presets_api_key_urls_and_chinese_names() -> None:
    expected_cloud = ("deepseek", "dashscope", "openai", "anthropic", "gemini", "siliconflow")
    for pid in expected_cloud:
        preset = LATEST_2026_PROVIDER_PRESETS[pid]
        assert preset.api_key_required is True
        assert preset.api_key_url.startswith("https://"), f"{pid} missing https api_key_url"

    assert LATEST_2026_PROVIDER_PRESETS["ollama"].api_key_required is False
    assert LATEST_2026_PROVIDER_PRESETS["ollama"].api_key_url == ""
    assert LATEST_2026_PROVIDER_PRESETS["custom"].api_key_url == ""

    assert LATEST_2026_PROVIDER_PRESETS["dashscope"].display_name == "阿里通义千问"
    assert "Ollama" in LATEST_2026_PROVIDER_PRESETS["ollama"].display_name
    assert "自定义" in LATEST_2026_PROVIDER_PRESETS["custom"].display_name


def test_audio_config_speech_style_default_and_roundtrip(tmp_path: Path) -> None:
    assert AudioConfig().speech_style == ""
    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    assert cfg.audio.speech_style == ""

    cfg.audio.speech_style = "cheek_puff"
    repo.save_config(cfg)

    reloaded = repo.load_config()
    assert reloaded.audio.speech_style == "cheek_puff"


# ---------------------------------------------------------------------------
# 2. P2-4: LLM progressive disclosure, API key link, Ollama disables API key
# ---------------------------------------------------------------------------


def test_llm_progressive_disclosure_and_api_key_controls(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    try:
        # Default provider is DeepSeek -> advanced folded, link visible, key enabled.
        assert dlg.provider_combo.currentData() == "deepseek"
        assert dlg.llm_advanced_widget.isHidden() is True
        assert "▸" in dlg.llm_adv_toggle_btn.text()
        assert dlg.api_key_link_btn.isHidden() is False
        assert dlg.api_key_link_btn.isEnabled() is True
        assert dlg.api_key_edit.isEnabled() is True

        # Clicking 「去获取密钥」 opens provider's api_key_url.
        opened_urls: list[str] = []

        def _fake_open_url(url: QUrl) -> bool:
            opened_urls.append(url.toString() if isinstance(url, QUrl) else str(url))
            return True

        monkeypatch.setattr(QDesktopServices, "openUrl", _fake_open_url)
        dlg.api_key_link_btn.click()
        assert opened_urls == [LATEST_2026_PROVIDER_PRESETS["deepseek"].api_key_url]

        # Switching to Ollama disables API key input and hides link button.
        ollama_idx = dlg.provider_combo.findData("ollama")
        assert ollama_idx >= 0
        dlg.provider_combo.setCurrentIndex(ollama_idx)
        assert dlg.api_key_edit.isEnabled() is False
        assert dlg.api_key_edit.placeholderText() == "本地模型无需密钥"
        assert dlg.api_key_link_btn.isHidden() is True
        assert dlg.llm_advanced_widget.isHidden() is True

        # Switching to Custom auto-expands advanced section and re-enables API key.
        custom_idx = dlg.provider_combo.findData("custom")
        assert custom_idx >= 0
        dlg.provider_combo.setCurrentIndex(custom_idx)
        assert dlg.llm_advanced_widget.isHidden() is False
        assert "▾" in dlg.llm_adv_toggle_btn.text()
        assert dlg.api_key_edit.isEnabled() is True
        assert dlg.api_key_link_btn.isHidden() is True

        # Switching back to a standard preset collapses advanced section again.
        openai_idx = dlg.provider_combo.findData("openai")
        assert openai_idx >= 0
        dlg.provider_combo.setCurrentIndex(openai_idx)
        assert dlg.llm_advanced_widget.isHidden() is True
        assert dlg.api_key_link_btn.isHidden() is False

        # Manual toggle overrides auto-collapse when switching between presets.
        dlg.llm_adv_toggle_btn.click()
        assert dlg.llm_advanced_widget.isHidden() is False
        ds_idx = dlg.provider_combo.findData("deepseek")
        dlg.provider_combo.setCurrentIndex(ds_idx)
        assert dlg.llm_advanced_widget.isHidden() is False

        # Ping busy lock/unlock respects Ollama api_key_required=False.
        dlg.provider_combo.setCurrentIndex(ollama_idx)
        dlg._set_ping_busy(True, saving=False)
        assert dlg.api_key_edit.isEnabled() is False
        dlg._set_ping_busy(False, saving=False)
        assert dlg.api_key_edit.isEnabled() is False
        assert dlg.api_key_link_btn.isHidden() is True

        dlg.open_tab(TAB_LLM)
        assert dlg.tabs.currentIndex() == 0
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 3. P2-4: Danmaku progressive disclosure & auto-enable master switch
# ---------------------------------------------------------------------------


def test_danmaku_visibility_and_auto_enable_master(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    try:
        dlg.open_tab(TAB_VOICE)
        # Default: both platforms off -> sub-rows hidden.
        assert dlg.dm_enabled_cb.isChecked() is False
        assert dlg.bili_enabled_cb.isChecked() is False
        assert dlg.douyin_enabled_cb.isChecked() is False
        assert dlg.bili_mode_combo.isHidden() is True
        assert dlg.bili_room_id_spin.isHidden() is True
        assert dlg.bili_app_id_edit.isHidden() is True
        assert dlg.douyin_mode_combo.isHidden() is True
        assert dlg.douyin_ws_url_edit.isHidden() is True
        assert dlg.douyin_cdp_url_edit.isHidden() is True

        # Enabling Bilibili auto-enables master switch and shows web-mode room ID only.
        dlg.bili_enabled_cb.setChecked(True)
        assert dlg.dm_enabled_cb.isChecked() is True
        assert dlg.bili_mode_combo.isHidden() is False
        assert dlg.bili_room_id_spin.isHidden() is False
        assert dlg.bili_app_id_edit.isHidden() is True
        assert dlg.bili_access_key_id_edit.isHidden() is True
        assert dlg.bili_access_key_secret_edit.isHidden() is True
        assert dlg.bili_auth_code_edit.isHidden() is True

        # Switching Bilibili to open_live swaps room ID for official credentials.
        dlg._set_combo_data(dlg.bili_mode_combo, "open_live")
        assert dlg.bili_room_id_spin.isHidden() is True
        assert dlg.bili_app_id_edit.isHidden() is False
        assert dlg.bili_access_key_id_edit.isHidden() is False
        assert dlg.bili_access_key_secret_edit.isHidden() is False
        assert dlg.bili_auth_code_edit.isHidden() is False

        # Reset master and enable Douyin -> auto-enables master and toggles relay/cdp fields.
        dlg.dm_enabled_cb.setChecked(False)
        dlg.douyin_enabled_cb.setChecked(True)
        assert dlg.dm_enabled_cb.isChecked() is True
        assert dlg.douyin_mode_combo.isHidden() is False
        assert dlg.douyin_ws_url_edit.isHidden() is False
        assert dlg.douyin_cdp_url_edit.isHidden() is True

        dlg._set_combo_data(dlg.douyin_mode_combo, "cdp_bridge")
        assert dlg.douyin_ws_url_edit.isHidden() is True
        assert dlg.douyin_cdp_url_edit.isHidden() is False

        # Disabling both platforms hides their sub-rows again.
        dlg.bili_enabled_cb.setChecked(False)
        dlg.douyin_enabled_cb.setChecked(False)
        assert dlg.bili_mode_combo.isHidden() is True
        assert dlg.douyin_mode_combo.isHidden() is True
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 4. P2-4 & P2-12: OBS subtitle URL live update, copy button, port restart hints
# ---------------------------------------------------------------------------


def test_subtitle_url_live_update_copy_and_restart_hints(tmp_path: Path) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    try:
        assert dlg.obs_browser_url_edit.isReadOnly() is True
        assert dlg.obs_browser_url_edit.text() == "http://127.0.0.1:8766/obs-subtitle"
        assert dlg.subtitle_url_edit.isReadOnly() is True
        assert dlg.subtitle_url_edit.text() == "ws://127.0.0.1:8765"
        assert "重启" in dlg.subtitle_port_hint.text()
        assert "重启" in dlg.mcp_port_hint.text()

        # Verify exact form labels: OBS Browser Source is HTTP, ws:// is labeled separately.
        from PySide6.QtWidgets import QFormLayout, QLabel

        labels_by_widget: dict[object, str] = {}
        for form in dlg.findChildren(QFormLayout):
            for row in range(form.rowCount()):
                lbl_item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                fld_item = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
                if lbl_item is None or fld_item is None:
                    continue
                lbl_w = lbl_item.widget()
                if not isinstance(lbl_w, QLabel):
                    continue
                fld_layout = fld_item.layout()
                if fld_layout is not None:
                    for i in range(fld_layout.count()):
                        w = fld_layout.itemAt(i).widget()
                        if w is not None:
                            labels_by_widget[w] = lbl_w.text()
        assert labels_by_widget[dlg.obs_browser_url_edit] == "OBS 浏览器源地址"
        assert labels_by_widget[dlg.subtitle_url_edit] == "字幕 WebSocket 地址（高级）"

        dlg.subtitle_port_spin.setValue(9876)
        assert dlg.subtitle_url_edit.text() == "ws://127.0.0.1:9876"
        assert dlg.obs_browser_url_edit.text() == "http://127.0.0.1:8766/obs-subtitle"

        dlg.obs_browser_copy_btn.click()
        cb = app.clipboard()
        assert cb is not None
        assert cb.text() == "http://127.0.0.1:8766/obs-subtitle"
        assert dlg.obs_browser_copy_btn.text() == "已复制"

        dlg.subtitle_copy_btn.click()
        assert cb.text() == "ws://127.0.0.1:9876"
        assert dlg.subtitle_copy_btn.text() == "已复制"
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 5. P2-2: Apply button keeps dialog open; Save still accepts
# ---------------------------------------------------------------------------


def test_apply_button_emits_and_keeps_open_save_accepts(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    ping_calls: list[str] = []

    def _ok_ping(**kwargs: Any) -> PingResult:
        ping_calls.append(str(kwargs.get("api_key", "")))
        return PingResult(ok=True, normalized_url="https://api.deepseek.com/v1", message="连接成功")

    dlg = SettingsDialog(repo, ping_handler=_ok_ping)
    applied: list[AppConfig] = []
    saved: list[AppConfig] = []
    accepted: list[bool] = []
    dlg.settings_applied.connect(applied.append)
    dlg.config_saved.connect(saved.append)
    dlg.accepted.connect(lambda: accepted.append(True))

    dlg.show()
    try:
        assert dlg.apply_btn.text() == "应用"
        dlg.api_key_edit.setText("sk-apply-key")
        dlg.echo_cooldown_spin.setValue(500)
        dlg.apply_btn.click()

        assert ping_calls == ["sk-apply-key"]
        assert len(applied) == 1
        assert applied[0].llm.api_key == "sk-apply-key"
        assert applied[0].audio.echo_cooldown_ms == 500
        assert saved == []
        assert accepted == []
        assert dlg.isVisible() is True
        assert repo.load_config().llm.api_key == "sk-apply-key"

        # Clicking Save without changing LLM fields skips re-ping (baseline updated) and accepts.
        dlg.echo_cooldown_spin.setValue(600)
        dlg.save_btn.click()
        assert ping_calls == ["sk-apply-key"]
        assert len(saved) == 1
        assert saved[0].audio.echo_cooldown_ms == 600
        assert accepted == [True]
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 6. P2-2: Unified TTS tier picker prompts on unready tier, reverts / persists
# ---------------------------------------------------------------------------


def test_tts_tier_switch_prompts_reverts_and_persists(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)

    hw_ok: dict[str, Any] = {
        "allowed_tiers": ("low", "medium", "high", "xhigh"),
        "tier_restrictions": {},
        "best_gpu": None,
    }
    import openvts_live.storage.hardware as hw_mod

    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **_kw: hw_ok)
    monkeypatch.setattr(
        sd_mod,
        "voicelab_runtime_status",
        lambda *_a, **_kw: {
            "ready": True,
            "gpu_available": False,
            "cosyvoice_ready": False,
            "missing_deps": [],
        },
    )

    install_calls: list[str] = []
    install_result = {"ok": False}

    def _fake_install(_parent: Any, *, tier: str, **_kw: Any) -> tuple[bool, str]:
        install_calls.append(tier)
        return install_result["ok"], "done" if install_result["ok"] else ""

    monkeypatch.setattr(sd_mod, "prompt_and_install_voice_engine", _fake_install)

    persisted_cb: list[str] = []
    dlg = SettingsDialog(repo, on_tier_persisted=persisted_cb.append)
    persisted_sig: list[str] = []
    dlg.tts_tier_persisted.connect(persisted_sig.append)

    try:
        # Programmatic load never prompts.
        assert install_calls == []
        assert dlg.tts_tier_combo.currentData() == "low"

        dlg.show()

        # Cancel / fail reverts combo back to previous tier ("low") and does not persist.
        install_result["ok"] = False
        med_idx = dlg.tts_tier_combo.findData("medium")
        assert med_idx >= 0
        dlg.tts_tier_combo.setCurrentIndex(med_idx)
        assert install_calls == ["medium"]
        assert dlg.tts_tier_combo.currentData() == "low"
        assert repo.load_config().audio.tts_tier == "low"
        assert persisted_sig == []
        assert persisted_cb == []

        # Success persists immediately, emits signal + callback, and survives Cancel.
        install_result["ok"] = True
        high_idx = dlg.tts_tier_combo.findData("high")
        assert high_idx >= 0
        dlg.tts_tier_combo.setCurrentIndex(high_idx)
        assert install_calls == ["medium", "high"]
        assert dlg.tts_tier_combo.currentData() == "high"
        assert repo.load_config().audio.tts_tier == "high"
        assert persisted_sig == ["high"]
        assert persisted_cb == ["high"]

        dlg.reject()
        assert repo.load_config().audio.tts_tier == "high"
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 7. P2-12: VTS test button emits (host, port) and displays result
# ---------------------------------------------------------------------------


def test_vts_test_button_signal_and_standalone_notice(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    try:
        dlg.open_tab(TAB_VTS)
        dlg.vts_host_edit.setText("127.0.0.1")
        dlg.vts_port_spin.setValue(8012)

        # Standalone (no listener connected) -> safe non-blocking notice.
        dlg.vts_test_btn.click()
        assert "未挂载" in dlg.vts_test_status_label.text()
        assert dlg.vts_test_btn.isEnabled() is True

        # Connected listener -> emits (host, port) and updates via set_vts_test_result.
        calls: list[tuple[str, int]] = []
        dlg.test_vts_connection_requested.connect(lambda h, p: calls.append((h, p)))
        dlg.vts_test_btn.click()
        assert calls == [("127.0.0.1", 8012)]
        assert dlg.vts_test_btn.isEnabled() is False

        dlg.set_vts_test_result(True, "已连接 VTube Studio")
        assert dlg.vts_test_btn.isEnabled() is True
        assert dlg.vts_test_status_label.text() == "已连接 VTube Studio"
        assert "#047857" in dlg.vts_test_status_label.styleSheet()

        dlg.set_vts_test_result(False, "连接超时")
        assert dlg.vts_test_btn.isEnabled() is True
        assert dlg.vts_test_status_label.text() == "连接超时"
        assert "#b91c1c" in dlg.vts_test_status_label.styleSheet()
    finally:
        dlg.close()
