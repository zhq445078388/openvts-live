"""Targeted regression tests for NakaLive (1a-copy) brand & legacy compatibility.

Verifies:
- New brand name ("NakaLive"), ZH/EN taglines, and VTube Studio AI VTuber
  positioning appear accurately in UI & READMEs, with retired Chinese nickname
  ("中之姬") removed and no unrequested Chinese alias substituted.
- Legacy "OpenVTS-Live" compatibility notices, CLI commands, package name,
  executable names, VTS plugin_name fallback, Skill path, real GitHub URL
  (zhq445078388/openvts-live), and real homepage URL
  (shajincheng.com/OpenVTS-Live.html) remain intact (negative checks against
  blind global replacement).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if app is not None else QApplication([])


def test_brand_constants_and_canonical_links() -> None:
    from openvts_live.ui import theme

    assert theme.APP_BRAND_NAME == "NakaLive"
    assert not hasattr(theme, "APP_BRAND_ZH_NICKNAME")
    assert theme.APP_LEGACY_NAME == "OpenVTS-Live"
    assert theme.APP_TAGLINE_ZH == "你的 AI 中之人"
    assert (
        theme.APP_TAGLINE_EN
        == "Give your virtual character a mind, a voice, and a life."
    )
    assert theme.APP_REPO_URL == "https://github.com/zhq445078388/openvts-live"
    assert theme.APP_HOMEPAGE_URL == "http://shajincheng.com/OpenVTS-Live.html"


def test_readme_en_and_zh_brand_and_legacy_preservation() -> None:
    en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    zh = (REPO_ROOT / "README_ZH.md").read_text(encoding="utf-8")

    # Positive checks: new brand & taglines & positioning.
    assert en.startswith("# NakaLive\n")
    assert "Give your virtual character a mind, a voice, and a life." in en
    assert "NakaLive" in en and "VTube Studio" in en
    assert "character personality" in en and "memory" in en and "danmaku" in en

    assert zh.startswith("# NakaLive\n")
    assert "中之姬" not in en and "中之姬" not in zh
    assert "尼卡~直播姬" not in en and "尼卡~直播姬" not in zh
    assert "你的 AI 中之人" in zh
    assert "Give your virtual character a mind, a voice, and a life." in zh
    assert "角色性格" in zh and "记忆" in zh and "弹幕" in zh and "VTube Studio" in zh

    # Legacy history & real link checks (preserve weights, separate uninstall vs data delete).
    for doc in (en, zh):
        assert "NakaLive.exe" in doc
        assert "OpenVTS-Live-Setup-" in doc
        assert "OpenVTS-Live" in doc
        assert "https://github.com/zhq445078388/openvts-live" in doc
        assert "http://shajincheng.com/OpenVTS-Live.html" in doc
        assert "skills/openvts-live/SKILL.md" in doc
    assert "uninstalls only the old program files" in en
    assert "preserves all downloaded model weights and user assets" in en
    assert "Keep data" in en
    assert "do not manually wipe" in en
    assert "compatibility forwarder" not in en
    assert "只卸载旧程序" in zh
    assert "保留" in zh and "旧引擎权重" in zh
    assert "删除数据" in zh and "保留数据" in zh
    assert "请勿手动清空目录" in zh
    assert "转发兼容" not in zh


def test_user_docs_show_nakalive_with_legacy_note() -> None:
    for rel in (
        "docs/obs-vbcable-guide.md",
        "docs/storage-management.md",
        "docs/voice-runtime-install.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        head = text[:500]
        assert "NakaLive" in head, f"Missing NakaLive in {rel}"
        assert "OpenVTS-Live" in head, f"Missing legacy OpenVTS-Live in {rel}"
        assert "中之姬" not in text, f"Unexpected retired nickname in {rel}"
        assert "尼卡~直播姬" not in text, f"Unexpected forced-CN alias in {rel}"


def test_agent_guide_card_prompts_use_nakalive_and_keep_cli_and_skill_path() -> None:
    from openvts_live.ui.widgets.agent_guide_card import (
        _SKILL_RELATIVE,
        build_prompt_templates,
    )

    assert str(_SKILL_RELATIVE).replace("\\", "/") == "skills/openvts-live/SKILL.md"
    prompts = build_prompt_templates("skills/openvts-live/SKILL.md")
    assert len(prompts) == 4
    for _title, body in prompts:
        assert "NakaLive" in body
        assert "在 OpenVTS-Live 里" not in body
        assert "skills/openvts-live/SKILL.md" in body.replace("\\", "/")


def test_preflight_dialog_shows_brand_tagline_and_legacy_notice(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.preflight_panel import PreflightDialog

    repo = AssetRepository(tmp_path / "data")
    dlg = PreflightDialog(repo, async_check=False)
    try:
        assert dlg.windowTitle() == "NakaLive · 开播前检查"
        assert dlg.brand_title_label.text() == "NakaLive"
        assert dlg.brand_tagline_label.text() == "你的 AI 中之人"
        banner = dlg.brand_banner_label.text()
        assert "VTube Studio" in banner
        # New-user first screen must stay clean: no legacy/data-retention claim or jargon.
        assert "OpenVTS-Live" not in banner
        assert "自动保留" not in banner
        steps = dlg.onboarding_guide_label.text()
        assert "连接大模型" in steps
        assert "选声音并试听" in steps
        assert "开始直播" in steps
        assert "GPT-SoVITS" not in steps
        assert "FP32" not in steps
        # Technical details stay discoverable in tooltip, NOT main view.
        assert "GPT-SoVITS" in dlg.onboarding_guide_label.toolTip()
        assert dlg.brand_banner_label.wordWrap() is True
        tts_text = dlg.panel._rows["tts"].detail_label.text()
        assert "FP32" not in tts_text
        assert "GPT-SoVITS" not in tts_text
        assert "GB" not in tts_text or "0.9 GB" in tts_text
        assert "GPT-SoVITS" in dlg.panel._rows["tts"].detail_label.toolTip()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_settings_dialog_about_tab_and_legacy_vts_plugin_default(
    tmp_path: Path,
) -> None:
    _ensure_qt_app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import TAB_ABOUT, SettingsDialog

    repo = AssetRepository(tmp_path / "data")
    dlg = SettingsDialog(repo)
    try:
        assert dlg.windowTitle() == "NakaLive · 连接与设置"
        # Existing tab indices 0..3 stay intact; About is appended at index 4.
        assert dlg.tabs.tabText(0) == "大模型"
        assert dlg.tabs.tabText(1) == "VTube Studio"
        assert dlg.tabs.tabText(2) == "声音与弹幕"
        assert dlg.tabs.tabText(3) == "存储管理"
        assert dlg.tabs.tabText(4) == "关于"

        dlg.open_tab(TAB_ABOUT)
        assert dlg.tabs.currentIndex() == 4
        assert dlg.about_brand_label.text() == "NakaLive"
        assert "中之姬" not in dlg.about_brand_label.text()
        assert "尼卡~直播姬" not in dlg.about_brand_label.text()
        assert "你的 AI 中之人" in dlg.about_tagline_label.text()
        assert (
            "Give your virtual character a mind, a voice, and a life."
            in dlg.about_tagline_label.text()
        )
        about_legacy = dlg.about_legacy_label.text()
        assert "原名 OpenVTS-Live" in about_legacy
        assert "仅卸载旧程序" in about_legacy
        assert "模型权重与用户资产" in about_legacy
        assert "保留数据" in about_legacy
        assert "备份个人数据" in about_legacy
        assert "请勿手动清空目录" in about_legacy
        # Keep About page user-friendly: no internal package/CLI/exe clutter.
        assert "openvts_live" not in about_legacy
        assert "openvts-live" not in about_legacy
        assert "OpenVTS-Live.exe" not in about_legacy
        links = dlg.about_links_label.text()
        assert "https://github.com/zhq445078388/openvts-live" in links
        assert "http://shajincheng.com/OpenVTS-Live.html" in links

        # Negative check: VTS plugin_name fallback must stay legacy-compatible so
        # existing VTube Studio auth tokens are never invalidated.
        dlg.vts_plugin_edit.setText("")
        cfg_before = repo.load_config()
        assert cfg_before.vts.plugin_name == "OpenVTS-Live"
    finally:
        dlg.close()
        dlg.deleteLater()


def test_main_window_title_is_nakalive(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.storage.builtins import ensure_builtin_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.window import OpenVTSMainWindow

    repo = AssetRepository(tmp_path / "data")
    ensure_builtin_assets(repo)
    win: Any = OpenVTSMainWindow(repo=repo)
    try:
        assert win.windowTitle() == "NakaLive"
    finally:
        win.close()
