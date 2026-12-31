"""v0.7.1 Fix A tests: NSIS finish page, preflight LLM draft handoff, voice tier UI."""

from __future__ import annotations

import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication, QDialog

from openvts_live.models.config import LATEST_2026_PROVIDER_PRESETS
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui import window as win_mod
from openvts_live.ui.widgets.preflight_panel import (
    PreflightCheckPanel,
    PreflightDialog,
    collect_preflight_snapshot,
    drain_active_preflight_workers,
    tts_tier_runtime_ready,
)
from openvts_live.ui.widgets.settings_dialog import (
    SettingsDialog,
    drain_active_settings_workers,
)
from openvts_live.ui.window import OpenVTSMainWindow, apply_llm_draft_to_config

ROOT = Path(__file__).resolve().parents[1]
NSI_PATH = ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"

_HW_4060: dict[str, Any] = {
    "allowed_tiers": ["low", "medium", "high"],
    "recommended_tier": "high",
    "tier_restrictions": {
        "xhigh": (
            "当前显卡 NVIDIA GeForce RTX 4060（约 8.0 GB 显存）"
            "低于该档位最低显存要求（需 ≥ 11.0 GB（标称 12 GB+））。"
        )
    },
    "best_gpu": {
        "name": "NVIDIA GeForce RTX 4060",
        "vendor": "NVIDIA",
        "vram_mb": 8192,
        "is_discrete": True,
        "is_virtual_filtered": False,
    },
}
_HW_CPU: dict[str, Any] = {
    "allowed_tiers": ["low"],
    "recommended_tier": "low",
    "tier_restrictions": {
        "medium": "未检测到支持本地加速的独立显卡，仅支持低档纯 CPU 语音",
        "high": "未检测到支持本地加速的独立显卡，仅支持低档纯 CPU 语音",
        "xhigh": "未检测到支持本地加速的独立显卡，仅支持低档纯 CPU 语音",
    },
    "best_gpu": None,
}
_HW_FULL: dict[str, Any] = {
    "allowed_tiers": ["low", "medium", "high", "xhigh"],
    "recommended_tier": "low",
    "tier_restrictions": {},
    "best_gpu": {
        "name": "NVIDIA GeForce RTX 4090",
        "vendor": "NVIDIA",
        "vram_mb": 24576,
        "is_discrete": True,
        "is_virtual_filtered": False,
    },
}


class _FakeTTSService:
    def __init__(self) -> None:
        self._synthesizer: Any = object()
        self._player = SimpleNamespace(set_device=lambda _d: None)
        self.tiers: list[str] = []
        self.active_profiles: list[Any] = []

    def set_lipsync_callback(self, _cb: Any) -> None:
        pass

    def set_speaking_state_callback(self, _cb: Any) -> None:
        pass

    def set_voice_state_callback(self, _cb: Any) -> None:
        pass

    def set_subtitle_callback(self, _cb: Any) -> None:
        pass

    def set_tts_tier(self, tier: str) -> None:
        self.tiers.append(tier)

    def set_active_voice_profile(
        self, pack: Any, *, pitch_shift: float = 0.0, speaker_name: str = ""
    ) -> None:
        self.active_profiles.append((pack, pitch_shift, speaker_name))

    def replace_synthesizer(self, engine: Any, *, async_close: bool = True) -> None:
        del async_close
        self._synthesizer = engine

    def join_pending_disposes(self, timeout: float = 5.0) -> None:
        del timeout

    async def close(self) -> None:
        pass


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path, *, tts_tier: str = "low") -> AssetRepository:
    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )

    install_valid_private_python(tmp_path)
    install_fake_gpu_torch_for_host(tmp_path)
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    cfg.audio.stt_models_dir = str(tmp_path / "stt_models")
    cfg.audio.tts_tier = tts_tier  # type: ignore[assignment]
    repo.save_config(cfg)
    return repo


def _configure_deepseek(
    repo: AssetRepository, *, api_key: str = "sk-deepseek-old"
) -> None:
    cfg = repo.load_config()
    preset = LATEST_2026_PROVIDER_PRESETS["deepseek"]
    cfg.llm.provider_id = preset.id
    cfg.llm.protocol = preset.protocol
    cfg.llm.base_url = preset.base_url
    cfg.llm.api_key = api_key
    if preset.models:
        cfg.llm.chat.model = preset.models[0]
    repo.save_config(cfg)


# ---------------------------------------------------------------------------
# 1. NSIS installer finish page
# ---------------------------------------------------------------------------


def test_nsis_finish_page_keeps_run_label_short_and_moves_explanation_to_body() -> None:
    raw = NSI_PATH.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")

    run_texts = re.findall(r'!define\s+MUI_FINISHPAGE_RUN_TEXT\s+"([^"]*)"', text)
    assert len(run_texts) == 1
    run_text = run_texts[0]
    assert run_text == "完成后运行 NakaLive"
    assert "（" not in run_text
    assert "(" not in run_text
    assert "）" not in run_text
    assert ")" not in run_text
    assert "首次启动" not in run_text
    assert len(run_text) <= 24

    finish_branch = re.search(
        r"!ifdef LITE_BUILD\n"
        r'  !define MUI_FINISHPAGE_TEXT "([^"]+)"\n'
        r"!else\n"
        r'  !define MUI_FINISHPAGE_TEXT "([^"]+)"\n'
        r"!endif",
        text,
    )
    assert finish_branch is not None
    lite_body, full_body = finish_branch.groups()
    assert "NakaLive 已安装完成。" in lite_body
    assert "首次启动会自动准备运行环境，只需一次。" in lite_body
    assert "（" not in lite_body
    assert "首次启动" not in full_body
    assert "点击「完成」关闭安装程序。" in full_body

    finish_page_pos = text.index("!insertmacro MUI_PAGE_FINISH")
    assert text.index('!define MUI_FINISHPAGE_RUN_TEXT "') < finish_page_pos
    assert text.index('!define MUI_FINISHPAGE_TEXT "') < finish_page_pos


# ---------------------------------------------------------------------------
# 2. Preflight LLM draft handoff
# ---------------------------------------------------------------------------


def test_preflight_llm_actions_emit_draft_and_standalone_fallback(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    panel = PreflightCheckPanel(repo, async_check=False, hardware_report=_HW_CPU)
    try:
        open_calls: list[str] = []
        panel.open_settings_requested.connect(open_calls.append)

        # Standalone panel with no llm_settings_requested receiver keeps legacy behavior.
        panel.llm_quick_advanced_btn.click()
        assert open_calls == ["llm"]

        draft_calls: list[tuple[str, str]] = []
        panel.llm_settings_requested.connect(
            lambda pid, key: draft_calls.append((pid, key))
        )
        dashscope_idx = panel.llm_quick_provider_combo.findData("dashscope")
        assert dashscope_idx >= 0
        panel.llm_quick_provider_combo.setCurrentIndex(dashscope_idx)
        panel.llm_quick_api_key_edit.setText("sk-draft-dashscope")

        panel.llm_quick_advanced_btn.click()
        assert draft_calls == [("dashscope", "sk-draft-dashscope")]
        assert open_calls == ["llm"]

        # LLM row 「去设置」 uses the same helper.
        assert panel._rows["llm"].action_btn.text() == "去设置"
        panel._rows["llm"].action_btn.click()
        assert draft_calls == [
            ("dashscope", "sk-draft-dashscope"),
            ("dashscope", "sk-draft-dashscope"),
        ]
        assert open_calls == ["llm"]
    finally:
        panel.close()


def test_preflight_dialog_forwards_new_signals_and_standalone_fallback(
    tmp_path: Path,
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = PreflightDialog(repo, async_check=False, hardware_report=_HW_FULL)
    try:
        # No receiver on dialog.llm_settings_requested -> falls back to open_settings_requested.
        open_events: list[str] = []
        dlg.open_settings_requested.connect(open_events.append)
        dlg.panel.llm_quick_advanced_btn.click()
        assert open_events == ["llm"]

        llm_events: list[tuple[str, str]] = []
        tier_events: list[str] = []
        dlg.llm_settings_requested.connect(
            lambda pid, key: llm_events.append((pid, key))
        )
        dlg.tts_tier_change_requested.connect(tier_events.append)

        openai_idx = dlg.panel.llm_quick_provider_combo.findData("openai")
        assert openai_idx >= 0
        dlg.panel.llm_quick_provider_combo.setCurrentIndex(openai_idx)
        dlg.panel.llm_quick_api_key_edit.setText("sk-draft-openai")
        dlg.panel.llm_quick_advanced_btn.click()
        assert llm_events == [("openai", "sk-draft-openai")]
        assert open_events == ["llm"]

        medium_idx = dlg.panel.tts_tier_combo.findData("medium")
        assert medium_idx >= 0
        dlg.panel.tts_tier_combo.setCurrentIndex(medium_idx)
        assert tier_events == ["medium"]
    finally:
        dlg.close()


def test_apply_llm_draft_to_config_rules(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _configure_deepseek(repo, api_key="sk-deepseek-old")
    cfg = repo.load_config()

    assert apply_llm_draft_to_config(cfg, None) is False
    assert apply_llm_draft_to_config(cfg, ("unknown-provider", "sk-x")) is False

    # Different provider with an empty draft key clears the inherited saved key.
    assert apply_llm_draft_to_config(cfg, ("ollama", "")) is True
    ollama = LATEST_2026_PROVIDER_PRESETS["ollama"]
    assert cfg.llm.provider_id == "ollama"
    assert cfg.llm.protocol == ollama.protocol
    assert cfg.llm.base_url == ollama.base_url
    assert cfg.llm.api_key == ""
    assert cfg.llm.chat.model == ollama.models[0]
    assert cfg.llm.role_and_ingest.model == ollama.models[0]
    assert cfg.llm.consolidation.model == ollama.models[0]

    # Same provider without a draft key leaves the saved key intact.
    cfg.llm.api_key = "sk-ollama-saved"
    assert apply_llm_draft_to_config(cfg, ("ollama", "")) is False
    assert cfg.llm.api_key == "sk-ollama-saved"

    # Same provider with a draft key updates only the key.
    assert apply_llm_draft_to_config(cfg, ("ollama", "sk-ollama-draft")) is True
    assert cfg.llm.api_key == "sk-ollama-draft"

    # Switching to another provider applies defaults plus the draft key.
    assert apply_llm_draft_to_config(cfg, ("dashscope", "sk-dashscope-draft")) is True
    dashscope = LATEST_2026_PROVIDER_PRESETS["dashscope"]
    assert cfg.llm.provider_id == "dashscope"
    assert cfg.llm.base_url == dashscope.base_url
    assert cfg.llm.api_key == "sk-dashscope-draft"
    assert cfg.llm.chat.model == dashscope.models[0]


def test_preflight_llm_handoff_opens_settings_without_mutating_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    captured: list[SettingsDialog] = []

    def _fake_exec(dialog: SettingsDialog) -> int:
        captured.append(dialog)
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(SettingsDialog, "exec", _fake_exec)
    win = OpenVTSMainWindow(
        repo=repo, tts_service=_FakeTTSService(), hardware_report=_HW_FULL
    )
    try:
        config_before = repo.config_path.read_bytes()
        dlg = win.open_preflight_dialog(exec_dialog=False)
        try:
            assert dlg.panel.wait_for_recheck(3000) is True
            app.processEvents()
            assert dlg.panel.llm_quick_config_bar.isHidden() is False
            assert dlg.panel.llm_quick_provider_combo.currentData() == "deepseek"

            dashscope_idx = dlg.panel.llm_quick_provider_combo.findData("dashscope")
            assert dashscope_idx >= 0
            dlg.panel.llm_quick_provider_combo.setCurrentIndex(dashscope_idx)
            dlg.panel.llm_quick_api_key_edit.setText("sk-draft-dashscope")
            dlg.panel.llm_quick_advanced_btn.click()

            assert len(captured) == 1
            sd = captured[0]
            dashscope = LATEST_2026_PROVIDER_PRESETS["dashscope"]
            assert sd.provider_combo.currentData() == "dashscope"
            assert sd.api_key_edit.text() == "sk-draft-dashscope"
            assert sd.base_url_edit.text() == dashscope.base_url
            assert sd.chat_model_combo.currentText() == dashscope.models[0]
            # Cancel/no-save must leave config.yaml byte-for-byte untouched.
            assert repo.load_config().llm.provider_id == "deepseek"
            assert repo.load_config().llm.api_key == ""
            assert repo.config_path.read_bytes() == config_before
            sd.close()

            # LLM row 「去设置」 performs the same draft handoff.
            assert dlg.panel.wait_for_recheck(3000) is True
            app.processEvents()
            openai_idx = dlg.panel.llm_quick_provider_combo.findData("openai")
            assert openai_idx >= 0
            dlg.panel.llm_quick_provider_combo.setCurrentIndex(openai_idx)
            dlg.panel.llm_quick_api_key_edit.setText("sk-draft-openai")
            dlg.panel._rows["llm"].action_btn.click()
            assert len(captured) == 2
            sd2 = captured[1]
            assert sd2.provider_combo.currentData() == "openai"
            assert sd2.api_key_edit.text() == "sk-draft-openai"
            assert repo.config_path.read_bytes() == config_before
            sd2.close()
        finally:
            dlg.close()
            dlg.deleteLater()

        # Saved DeepSeek key must not leak into another provider's dialog.
        _configure_deepseek(repo, api_key="sk-deepseek-old")
        config_with_key = repo.config_path.read_bytes()
        dlg_ollama = win.open_settings_dialog(
            exec_dialog=False, tab="llm", llm_draft=("ollama", "")
        )
        try:
            ollama = LATEST_2026_PROVIDER_PRESETS["ollama"]
            assert dlg_ollama.provider_combo.currentData() == "ollama"
            assert dlg_ollama.api_key_edit.text() == ""
            assert dlg_ollama.base_url_edit.text() == ollama.base_url
            assert dlg_ollama.chat_model_combo.currentText() == ollama.models[0]
            assert repo.load_config().llm.provider_id == "deepseek"
            assert repo.load_config().llm.api_key == "sk-deepseek-old"
            assert repo.config_path.read_bytes() == config_with_key
        finally:
            dlg_ollama.close()
            dlg_ollama.deleteLater()
    finally:
        drain_active_preflight_workers(wait_ms=1500)
        drain_active_settings_workers(wait_ms=1500)
        win.close()


# ---------------------------------------------------------------------------
# 3. Preflight voice tier display and inline switcher
# ---------------------------------------------------------------------------


def test_tts_tier_runtime_ready_matches_tier_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )

    patch_gpu_hardware(monkeypatch, vendor="NVIDIA")
    install_valid_private_python(tmp_path)
    install_fake_gpu_torch_for_host(tmp_path)
    rt_dir = tmp_path / "data" / "tts_runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimpleNamespace(
        tts_runtime_dir=str(rt_dir),
        tts_qwen_venv_dir="",
        tts_moss_nano_model_dir="",
    )
    # Legacy MOSS/OV2 ready without GPT-SoVITS -> low/medium/high MUST stay NOT ready!
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": False, "weights_ready": False, "code_ready": False},
        ),
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": False},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("low", cfg)[0] is False
        assert tts_tier_runtime_ready("medium", cfg)[0] is False
        assert tts_tier_runtime_ready("high", cfg)[0] is False
    # GPT-SoVITS ready -> low and medium ready; high still requires CV3 + OV2 bridge.
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": False},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("low", cfg)[0] is True
        assert tts_tier_runtime_ready("medium", cfg)[0] is True
        assert tts_tier_runtime_ready("high", cfg)[0] is False
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("medium", cfg)[0] is True
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("low", cfg)[0] is False
        assert tts_tier_runtime_ready("medium", cfg)[0] is False
        # High ZH/EN does NOT require legacy OV2 bridge; JP still does!
        assert tts_tier_runtime_ready("high", cfg)[0] is True
        assert (
            tts_tier_runtime_ready(
                "high", SimpleNamespace(**{**vars(cfg), "tts_language": "JP"})
            )[0]
            is False
        )
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": False},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": True},
        ),
    ):
        # Legacy bridge alone must NOT make high tier ready when CosyVoice3 is missing.
        assert tts_tier_runtime_ready("high", cfg)[0] is False
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": True},
        ),
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "reason_zh": ""},
        ),
    ):
        assert tts_tier_runtime_ready("high", cfg)[0] is True
        assert (
            tts_tier_runtime_ready(
                "high", SimpleNamespace(**{**vars(cfg), "tts_language": "EN"})
            )[0]
            is True
        )
        jp_ready, jp_reason = tts_tier_runtime_ready(
            "high", SimpleNamespace(**{**vars(cfg), "tts_language": "JP"})
        )
        assert jp_ready is False
        assert "日语" in jp_reason or "JP" in jp_reason
    with patch(
        "openvts_live.storage.indextts25_assets.indextts25_runtime_status",
        return_value={"ready": True, "status": "pass"},
    ):
        assert tts_tier_runtime_ready("xhigh", cfg)[0] is True
    with patch(
        "openvts_live.storage.indextts25_assets.indextts25_runtime_status",
        return_value={"ready": False, "status": "missing"},
    ):
        assert tts_tier_runtime_ready("xhigh", cfg)[0] is False


def test_collect_preflight_snapshot_includes_voice_tier_fields(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path, tts_tier="high")
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": False},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": False},
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.list_input_devices",
            return_value=[],
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.detect_virtual_cable_devices",
            return_value=[],
        ),
    ):
        snap = collect_preflight_snapshot(
            repo, vts_ready=False, hardware_report=_HW_4060
        )
    assert snap["tts_tier_raw"] == "high"
    assert snap["tts_tier_effective"] == "high"
    assert snap["tts_recommended_tier"] == "high"
    assert snap["tts_gpu_name"] == "NVIDIA GeForce RTX 4060"
    assert snap["tts_gpu_vram_gb"] == pytest.approx(8.0)
    assert snap["tts_allowed_tiers"] == ["low", "medium", "high"]
    assert snap["tts_tier_ready"] is False
    assert snap["tts_ready"] is False

    # When hardware_report is omitted, the snapshot probes hardware internally.
    with (
        patch(
            "openvts_live.storage.hardware.probe_hardware",
            return_value=_HW_4060,
        ),
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": True},
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.list_input_devices",
            return_value=[],
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.detect_virtual_cable_devices",
            return_value=[],
        ),
    ):
        snap2 = collect_preflight_snapshot(repo, vts_ready=False)
    assert snap2["tts_recommended_tier"] == "high"
    assert snap2["tts_tier_ready"] is True
    assert snap2["tts_ready"] is True


def test_preflight_tts_row_shows_matched_gpu_tier_and_inline_switcher(
    tmp_path: Path,
) -> None:
    _app()
    repo = _make_repo(tmp_path, tts_tier="high")
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": True},
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.list_input_devices",
            return_value=[{"name": "USB Mic"}],
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.detect_virtual_cable_devices",
            return_value=[],
        ),
    ):
        panel = PreflightCheckPanel(repo, async_check=False, hardware_report=_HW_4060)
    try:
        detail = panel._rows["tts"].detail_label.text()
        assert "当前「高档」已就绪" in detail
        for jargon in ("CosyVoice", "OpenVoice", "Qwen", "MeloTTS", "FP32", "GPT-SoVITS", "8.0 GB"):
            assert jargon not in detail
        assert panel.statuses()["tts"] == "ok"
        assert panel.tts_tier_combo.currentData() == "high"
        assert panel.tts_tier_combo.minimumWidth() == 110

        model = panel.tts_tier_combo.model()
        assert isinstance(model, QStandardItemModel)
        xhigh_idx = panel.tts_tier_combo.findData("xhigh")
        assert xhigh_idx >= 0
        xhigh_item = model.item(xhigh_idx)
        assert xhigh_item is not None
        assert xhigh_item.isEnabled() is False
        assert "11.0 GB" in xhigh_item.toolTip()
        assert panel.tts_tier_combo.itemText(xhigh_idx) == "超高档（受限）"

        combo_tip = panel.tts_tier_combo.toolTip()
        assert "CosyVoice3" in combo_tip
        assert "0.9 GB" in combo_tip
        assert "RTX 4060" in combo_tip
        assert "CosyVoice3" in panel._rows["tts"].detail_label.toolTip()

        emitted: list[str] = []
        panel.tts_tier_change_requested.connect(emitted.append)
        medium_idx = panel.tts_tier_combo.findData("medium")
        assert medium_idx >= 0
        panel.tts_tier_combo.setCurrentIndex(medium_idx)
        assert emitted == ["medium"]
    finally:
        panel.close()


def test_preflight_tts_row_shows_not_ready_size_and_mismatched_recommendation(
    tmp_path: Path,
) -> None:
    _app()
    repo = _make_repo(tmp_path, tts_tier="high")
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": False},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": False},
        ),
    ):
        panel_missing = PreflightCheckPanel(
            repo, async_check=False, hardware_report=_HW_4060
        )
    try:
        missing_detail = panel_missing._rows["tts"].detail_label.text()
        assert "当前「高档」尚未安装" in missing_detail
        assert "0.9 GB" in missing_detail
        assert "RTX 4060" in panel_missing._rows["tts"].detail_label.toolTip()
        assert "GGML" in panel_missing._rows["tts"].detail_label.toolTip()
        assert panel_missing.statuses()["tts"] == "error"
        assert panel_missing._rows["tts"].action_btn.text() == "安装说话声音"
    finally:
        panel_missing.close()

    cfg = repo.load_config()
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={"ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": True, "cosyvoice_ready": True},
        ),
    ):
        panel_mismatch = PreflightCheckPanel(
            repo, async_check=False, hardware_report=_HW_4060
        )
    try:
        mismatch_detail = panel_mismatch._rows["tts"].detail_label.text()
        assert "当前「标准」已就绪" in mismatch_detail
        assert "推荐「高档」" in mismatch_detail
        assert "RTX 4060" not in mismatch_detail
        assert "FP32" not in mismatch_detail
        assert "RTX 4060" in panel_mismatch._rows["tts"].detail_label.toolTip()
        assert panel_mismatch.statuses()["tts"] == "ok"
        assert panel_mismatch.tts_tier_combo.currentData() == "low"
        high_idx = panel_mismatch.tts_tier_combo.findData("high")
        assert high_idx >= 0
        high_item = panel_mismatch.tts_tier_combo.model().item(high_idx)
        assert high_item is not None
        assert high_item.isEnabled() is True
    finally:
        panel_mismatch.close()


def test_preflight_tts_row_cpu_only_matched_tier(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path, tts_tier="low")
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        panel = PreflightCheckPanel(repo, async_check=False, hardware_report=_HW_CPU)
    try:
        detail = panel._rows["tts"].detail_label.text()
        assert "当前「标准」已就绪，可以直接开播。" in detail
        assert "NVIDIA" not in detail
        assert panel.statuses()["tts"] == "ok"
        assert panel.tts_tier_combo.currentData() == "low"
        model = panel.tts_tier_combo.model()
        assert isinstance(model, QStandardItemModel)
        for tier_key in ("medium", "high", "xhigh"):
            idx = panel.tts_tier_combo.findData(tier_key)
            assert idx >= 0
            item = model.item(idx)
            assert item is not None
            assert item.isEnabled() is False
            assert "纯 CPU" in item.toolTip()
    finally:
        panel.close()


def test_preflight_tts_combo_wires_to_window_switch_and_rechecks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path, tts_tier="low")
    monkeypatch.setattr(
        "openvts_live.storage.hardware.probe_hardware", lambda **_kw: _HW_FULL
    )
    win = OpenVTSMainWindow(
        repo=repo, tts_service=_FakeTTSService(), hardware_report=_HW_FULL
    )
    try:
        monkeypatch.setattr(win, "_is_headless_mode", lambda: True)
        monkeypatch.setattr(
            win, "_rebuild_tts_engine_for_config", lambda *_a, **_k: None
        )
        monkeypatch.setattr(win_mod, "invalidate_cached_preview_engine", lambda: None)
        switch_calls: list[str] = []
        original_switch = win.switch_tts_tier_from_main_ui

        def _spy_switch(tier: str) -> str:
            switch_calls.append(tier)
            return original_switch(tier)

        monkeypatch.setattr(win, "switch_tts_tier_from_main_ui", _spy_switch)
        dlg = win.open_preflight_dialog(exec_dialog=False)
        try:
            assert dlg.panel.wait_for_recheck(3000) is True
            app.processEvents()
            assert dlg.panel.tts_tier_combo.currentData() == "low"

            high_idx = dlg.panel.tts_tier_combo.findData("high")
            assert high_idx >= 0
            dlg.panel.tts_tier_combo.setCurrentIndex(high_idx)

            assert switch_calls == ["high"]
            assert repo.load_config().audio.tts_tier == "high"
            assert dlg.panel.wait_for_recheck(3000) is True
            app.processEvents()
            assert dlg.panel.tts_tier_combo.currentData() == "high"
            assert "高档" in dlg.panel._rows["tts"].detail_label.text()
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        drain_active_preflight_workers(wait_ms=1500)
        win.close()
