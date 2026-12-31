"""CI-safe tests for v0.6.2 wheel guard, Settings tier status, xhigh install & VoiceMixer retry.

All tests run with zero GPU and zero ``torch``.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.wheel_guard import ScrollWheelGuardFilter, install_global_wheel_guard
from openvts_live.ui.widgets import settings_dialog as sd_mod
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets.settings_dialog import SettingsDialog
from openvts_live.ui.widgets.voice_install_dialog import (
    VoiceEngineInstallWorker,
    VoiceInstallProgressDialog,
    build_voice_install_confirm_copy,
    format_download_progress_line,
)
from openvts_live.ui.widgets.voice_pack_panel import MISSING_BADGE_STYLE, READY_BADGE_STYLE
from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_wheel_event(widget: QWidget, delta_y: int = -120) -> QWheelEvent:
    pos = QPointF(widget.width() / 2.0 or 5.0, widget.height() / 2.0 or 5.0)
    gpos = QPointF(pos)
    return QWheelEvent(
        pos,
        gpos,
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    repo.save_config(cfg)
    return repo


# ---------------------------------------------------------------------------
# 1. Global Scroll-Wheel Guard
# ---------------------------------------------------------------------------


def test_wheel_guard_blocks_spinbox_combo_slider_and_scrolls_ancestor() -> None:
    app = _app()
    guard1 = install_global_wheel_guard(app)
    guard2 = install_global_wheel_guard(app)
    assert isinstance(guard1, ScrollWheelGuardFilter)
    assert guard1 is guard2

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.resize(320, 160)
    container = QWidget()
    layout = QVBoxLayout(container)

    spin = QSpinBox(container)
    spin.setRange(0, 100)
    spin.setValue(10)
    layout.addWidget(spin)

    dspin = QDoubleSpinBox(container)
    dspin.setRange(0.5, 2.0)
    dspin.setSingleStep(0.05)
    dspin.setValue(1.0)
    layout.addWidget(dspin)

    combo = QComboBox(container)
    combo.addItems(["中文", "英语", "日语"])
    combo.setCurrentIndex(0)
    layout.addWidget(combo)

    slider = QSlider(Qt.Orientation.Horizontal, container)
    slider.setRange(0, 100)
    slider.setValue(50)
    layout.addWidget(slider)

    # Tall spacer so the enclosing QScrollArea has scrollable range.
    spacer = QLabel("spacer", container)
    spacer.setMinimumHeight(800)
    layout.addWidget(spacer)

    scroll.setWidget(container)
    scroll.show()
    app.processEvents()

    vbar = scroll.verticalScrollBar()
    assert vbar.maximum() > 0
    vbar.setValue(0)

    # SpinBox
    QCoreApplication.sendEvent(spin, _make_wheel_event(spin, -120))
    app.processEvents()
    assert spin.value() == 10
    scrolled_after_spin = vbar.value()
    assert scrolled_after_spin > 0

    # DoubleSpinBox
    QCoreApplication.sendEvent(dspin, _make_wheel_event(dspin, -120))
    app.processEvents()
    assert dspin.value() == pytest.approx(1.0)
    assert vbar.value() > scrolled_after_spin
    scrolled_after_dspin = vbar.value()

    # ComboBox
    QCoreApplication.sendEvent(combo, _make_wheel_event(combo, -120))
    app.processEvents()
    assert combo.currentIndex() == 0
    assert vbar.value() > scrolled_after_dspin
    scrolled_after_combo = vbar.value()

    # Slider inside scroll area
    QCoreApplication.sendEvent(slider, _make_wheel_event(slider, -120))
    app.processEvents()
    assert slider.value() == 50
    assert vbar.value() > scrolled_after_combo

    # Opt-in allow_wheel_adjust still works
    spin_allow = QSpinBox(container)
    spin_allow.setRange(0, 100)
    spin_allow.setValue(10)
    spin_allow.setProperty("allow_wheel_adjust", True)
    layout.addWidget(spin_allow)
    QCoreApplication.sendEvent(spin_allow, _make_wheel_event(spin_allow, 120))
    app.processEvents()
    assert spin_allow.value() == 11

    scroll.close()


def test_wheel_guard_allows_open_combobox_popup_and_standalone_controls() -> None:
    app = _app()
    install_global_wheel_guard(app)

    # Standalone spinbox (no scroll area) still blocks wheel mutations
    standalone_spin = QSpinBox()
    standalone_spin.setRange(0, 100)
    standalone_spin.setValue(25)
    standalone_spin.show()
    QCoreApplication.sendEvent(standalone_spin, _make_wheel_event(standalone_spin, 120))
    assert standalone_spin.value() == 25
    standalone_spin.close()

    # ComboBox popup view (QAbstractItemView) is NOT blocked by guard
    combo = QComboBox()
    combo.addItems([f"item-{i}" for i in range(40)])
    combo.show()
    guard = app._openvts_wheel_guard  # type: ignore[attr-defined]
    assert isinstance(guard, ScrollWheelGuardFilter)
    ev = _make_wheel_event(combo.view(), -120)
    assert guard.eventFilter(combo.view(), ev) is False
    assert ev.type() == QEvent.Type.Wheel
    combo.close()


# ---------------------------------------------------------------------------
# 2. Download Progress Line Formatter & Unified Worker Commands
# ---------------------------------------------------------------------------


def test_format_download_progress_line_variants() -> None:
    mb = 1024 * 1024
    kb = 1024

    # Known total with MB/s speed
    parsed_mb = format_download_progress_line(
        f"[DL] file=model.safetensors received={120 * mb} "
        f"total={400 * mb} speed_bps={int(12.5 * mb)} pct=30"
    )
    assert parsed_mb == (30, "正在下载 model.safetensors：120.0 / 400.0 MB（12.5 MB/s）")

    # Known total with KB/s speed
    parsed_kb = format_download_progress_line(
        f"[DL] file=vocab.json received={5 * mb} total={10 * mb} speed_bps={512 * kb} pct=50"
    )
    assert parsed_kb == (50, "正在下载 vocab.json：5.0 / 10.0 MB（512 KB/s）")

    # Unknown total (should not reset bar to 0%)
    parsed_unknown = format_download_progress_line(
        f"[DL] file=archive.zip received={15 * mb} total=0 speed_bps={2 * mb} pct=0"
    )
    assert parsed_unknown == (None, "正在下载 archive.zip：15.0 MB（2.0 MB/s）")

    # Zero speed
    parsed_zero_speed = format_download_progress_line(
        f"[DL] file=weights.bin received={1 * mb} total={10 * mb} speed_bps=0 pct=10"
    )
    assert parsed_zero_speed == (10, "正在下载 weights.bin：1.0 / 10.0 MB（计算速度中…）")

    # Non-[DL] or malformed lines return None
    assert format_download_progress_line("[STAGE] preparing") is None
    assert format_download_progress_line("[DL] file=only_name.bin") is None


def test_voice_engine_install_worker_builds_four_tier_commands_and_confirm_copy() -> None:
    for tier in ("low", "medium", "high", "xhigh"):
        title, body = build_voice_install_confirm_copy(tier)
        assert title
        assert "powershell" not in body.lower()
        assert ".ps1" not in body.lower()
        assert "venv" not in body.lower()

    w_low = VoiceEngineInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        tier="low",
    )
    cmd_low = w_low._build_command(Path("C:/app/bootstrap_voicelab.ps1"), "C:/py/python.exe")
    assert cmd_low[cmd_low.index("-DeviceMode") + 1] == "cpu"
    assert "-WithCosyVoice" not in cmd_low

    w_med = VoiceEngineInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        tier="medium",
    )
    cmd_med = w_med._build_command(Path("C:/app/bootstrap_voicelab.ps1"), "C:/py/python.exe")
    assert cmd_med[cmd_med.index("-DeviceMode") + 1] == "gpu"
    assert "-WithCosyVoice" not in cmd_med

    w_high = VoiceEngineInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        tier="high",
    )
    cmd_high = w_high._build_command(Path("C:/app/bootstrap_voicelab.ps1"), "C:/py/python.exe")
    assert cmd_high[cmd_high.index("-DeviceMode") + 1] == "gpu"
    assert "-WithCosyVoice" in cmd_high



# ---------------------------------------------------------------------------
# 3. Tier-Aware SettingsDialog Status & One-Click xhigh GUI Install
# ---------------------------------------------------------------------------


def _all_tiers_allowed_hw() -> dict[str, Any]:
    return {
        "allowed_tiers": ["low", "medium", "high", "xhigh"],
        "tier_restrictions": {},
        "best_gpu": {
            "name": "Test RTX 4090",
            "vendor": "NVIDIA",
            "vram_mb": 24576,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
    }


def test_settings_dialog_tier_switching_updates_badge_and_removes_xhigh_powershell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)

    from openvts_live.storage import hardware as hw_mod

    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **_kw: _all_tiers_allowed_hw())

    vl_state: dict[str, Any] = {
        "ready": True,
        "gpu_available": False,
        "cosyvoice_ready": False,
        "missing_deps": [],
    }
    idx_state: dict[str, Any] = {"ready": False, "status": "missing", "backend": "cpu"}

    monkeypatch.setattr(sd_mod, "indextts25_runtime_status", lambda *_a, **_kw: dict(idx_state))

    dlg = SettingsDialog(repo)
    try:
        def _select(tier: str) -> None:
            idx = dlg.tts_tier_combo.findData(tier)
            assert idx >= 0
            dlg.tts_tier_combo.setCurrentIndex(idx)
            app.processEvents()

        from unittest.mock import patch

        moss_state = {
            "ready": True,
            "encode_ready": True,
            "deps": {"ok": True, "missing": []},
            "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
        }
        c3_state = {"ready": False, "ggml_backend": "vulkan"}
        with (
            patch(
                "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
                return_value={"ready": True, "weights_ready": True, "code_ready": True},
            ),
            patch(
                "openvts_live.storage.moss_nano_assets.moss_nano_runtime_status",
                side_effect=lambda *_a, **_kw: dict(moss_state),
            ),
            patch(
                "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
                side_effect=lambda *_a, **_kw: dict(c3_state),
            ),
        ):
            # low: GPT-SoVITS v2ProPlus CPU FP32 ready -> green
            _select("low")
            dlg._refresh_voicelab_status()
            assert "标准档语音" in dlg.voicelab_status_badge.text()
            assert "GPT-SoVITS v2ProPlus" in dlg.voicelab_status_badge.toolTip()
            assert "已就绪" in dlg.voicelab_status_badge.text()
            assert "说话声音" in dlg.voicelab_status_badge.text()
            assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE

            # medium: GPT-SoVITS v2ProPlus GPU FP32 ready -> green
            _select("medium")
            assert "中档语音" in dlg.voicelab_status_badge.text()
            assert "GPT-SoVITS v2ProPlus" in dlg.voicelab_status_badge.toolTip()
            assert "已就绪" in dlg.voicelab_status_badge.text()
            assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE

            # high: OV2 bridge ready but CV3 missing -> NOT green!
            _select("high")
            assert "尚未安装" in dlg.voicelab_status_badge.text()
            assert "CosyVoice3" in dlg.voicelab_status_badge.toolTip()
            assert "量化版" in dlg.voicelab_status_badge.toolTip()
            assert dlg.voicelab_status_badge.styleSheet() == MISSING_BADGE_STYLE
            assert dlg.voicelab_install_btn.text() == "安装高档语音"

            # high: CV3 ready AND OV2 bridge ready -> green
            c3_state["ready"] = True
            vl_state["cosyvoice_ready"] = True
            vl_state["cosyvoice3_ready"] = True
            vl_state["cosyvoice3_status"] = dict(c3_state)
            vl_state["gpu_available"] = True
            dlg._refresh_voicelab_status()
            assert "高档语音" in dlg.voicelab_status_badge.text()
            assert "CosyVoice3" in dlg.voicelab_status_badge.toolTip()
            assert "已就绪" in dlg.voicelab_status_badge.text()
            assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE

        # xhigh: uninstalled -> NO .ps1 / PowerShell anywhere!
        _select("xhigh")
        assert "超高档语音：尚未安装" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == MISSING_BADGE_STYLE
        assert dlg.voicelab_install_btn.text() == "安装 / 导入超高档语音"
        hint = dlg.tts_device_status_label.text()
        assert "powershell" not in hint.lower()
        assert ".ps1" not in hint.lower()
        assert "在线安装或离线导入" in hint

        # Installing xhigh calls ask_confirm + _start_voicelab_install (no PowerShell popup).
        confirm_calls: list[tuple[str, str]] = []
        started_tiers: list[tuple[str | None, bool]] = []
        monkeypatch.setattr(
            sd_mod,
            "ask_confirm",
            lambda _parent, title, body, **_kw: (confirm_calls.append((title, body)), True)[1],
        )
        monkeypatch.setattr(
            sd_mod.QMessageBox,
            "information",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("QMessageBox.information PowerShell popup must not be shown")
            ),
        )
        monkeypatch.setattr(
            dlg,
            "_start_voicelab_install",
            lambda *, tier=None, license_acknowledged=False: started_tiers.append(
                (tier, bool(license_acknowledged))
            ),
        )
        dlg._on_voicelab_install_clicked()
        assert len(confirm_calls) == 1
        assert "powershell" not in confirm_calls[0][1].lower()
        assert ".ps1" not in confirm_calls[0][1].lower()
        assert started_tiers == [("xhigh", True)]

        # xhigh: ready -> green
        idx_state.update({"ready": True, "status": "pass"})
        dlg._refresh_voicelab_status()
        assert "超高档语音" in dlg.voicelab_status_badge.text()
        assert "IndexTTS 2.5 Q8_0" in dlg.voicelab_status_badge.toolTip()
        assert "已就绪" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 4. Modal Progress Dialog & VoiceMixerDialog In-Dialog Install -> Retry
# ---------------------------------------------------------------------------


def test_voice_install_progress_dialog_completes_and_refreshes_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QObject, Signal

    _app()
    refreshed: list[str] = []
    monkeypatch.setattr(
        "openvts_live.tts.gpu_runtime.invalidate_gpu_runtime_cache",
        lambda: refreshed.append("gpu_runtime_cache"),
    )

    class _FakeWorker(QObject):
        progress = Signal(int, str)
        completed = Signal(object)

        def __init__(self, **_kw: Any) -> None:
            super().__init__()

        def start(self) -> None:
            self.progress.emit(42, "正在下载 model.bin：4.2 / 10.0 MB（2.0 MB/s）")
            self.completed.emit({"success": True, "cancelled": False, "message_zh": "已就绪"})

        def request_cancel(self) -> None:
            pass

        def isRunning(self) -> bool:  # noqa: N802
            return False

    dlg = VoiceInstallProgressDialog(
        tier="xhigh",
        runtime_dir=str(tmp_path / "rt"),
        worker_factory=lambda **kw: _FakeWorker(**kw),
    )
    # xhigh must refuse to start until the bilibili license notice is explicitly acknowledged.
    dlg.start_install()
    assert dlg.install_ok is False
    assert dlg.license_ack_checkbox is not None
    dlg.license_ack_checkbox.setChecked(True)
    dlg.start_install()
    assert dlg.install_ok is True
    assert dlg.install_message == "已就绪"
    assert len(refreshed) == 1
    assert dlg.progress_bar.value() == 100


def test_voice_mixer_preview_install_needed_prompts_and_auto_retries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    cfg = AppConfig()
    cfg.audio.tts_tier = "high"
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    repo.save_config(cfg)

    pack = VoicePack(
        id="v_mix",
        name="MixTest",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_default",
                weight=1.0,
            )
        ],
    )

    attempt = {"count": 0}
    prompt_calls: list[dict[str, Any]] = []

    class _FakePreviewWorker(vp_mod.QObject):
        finished_preview = vp_mod.Signal(bool, str)
        status_changed = vp_mod.Signal(str)
        install_needed = vp_mod.Signal(str, str)
        finished = vp_mod.Signal()

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            super().__init__()
            self._running = False

        def start(self) -> None:
            attempt["count"] += 1
            if attempt["count"] == 1:
                self.install_needed.emit("high", "「高档语音」组件尚未安装或未就绪。")
                self.finished_preview.emit(False, "「高档语音」组件尚未安装或未就绪。")
            else:
                self.finished_preview.emit(True, "试听完成")
            self.finished.emit()

        def isRunning(self) -> bool:  # noqa: N802
            return self._running

        def request_stop(self) -> None:
            pass

        def wait(self, _ms: int = -1) -> bool:
            return True

    def _fake_prompt(parent: Any, *, tier: str, runtime_dir: str, reason: str = "", **_kw: Any):
        prompt_calls.append(
            {"parent": parent, "tier": tier, "runtime_dir": runtime_dir, "reason": reason}
        )
        return True, "安装完成"

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _FakePreviewWorker)
    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", _fake_prompt)

    dlg = VoiceMixerDialog(repo, initial_pack=pack, data_dir=tmp_path)
    try:
        dlg._is_headless_mode = lambda: False  # type: ignore[method-assign]
        dlg._on_preview("normal")
        deadline = time.monotonic() + 2.0
        while attempt["count"] < 2 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(prompt_calls) == 1
        assert prompt_calls[0]["tier"] == "high"
        assert attempt["count"] == 2
        assert dlg.preview_status_label.text() == "试听完成"
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 5. Fresh-Install Recommended Tier & Main-UI Direct Tier Switcher
# ---------------------------------------------------------------------------


def _make_fake_tts_service() -> Any:
    class _FakeTTSService:
        def __init__(self) -> None:
            self._synthesizer = None
            self._player = None
            self.tiers: list[str] = []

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

        def replace_synthesizer(self, synth: Any, *, async_close: bool = True) -> None:
            del async_close
            self._synthesizer = synth

        def close(self) -> None:
            pass

    return _FakeTTSService()


def test_main_window_fresh_install_auto_selects_recommended_tier_and_preserves_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw_mod
    from openvts_live.ui.window import OpenVTSMainWindow

    _app()
    hw_4090 = {
        "allowed_tiers": ["low", "medium", "high", "xhigh"],
        "recommended_tier": "xhigh",
        "tier_restrictions": {},
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4090",
            "vendor": "NVIDIA",
            "vram_mb": 24576,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
    }
    hw_4060 = {
        "allowed_tiers": ["low", "medium", "high"],
        "recommended_tier": "high",
        "tier_restrictions": {"xhigh": "显存不足 11.0 GB"},
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4060",
            "vendor": "NVIDIA",
            "vram_mb": 8192,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
    }

    # Fresh repo with RTX 4090 -> auto-selects & saves xhigh
    repo_4090 = AssetRepository(base_dir=tmp_path / "fresh_4090")
    ensure_builtin_assets(repo_4090)
    assert not repo_4090.config_path.exists()
    win_4090 = OpenVTSMainWindow(
        repo=repo_4090,
        tts_service=_make_fake_tts_service(),
        hardware_report=hw_4090,
    )
    try:
        assert repo_4090.load_config().audio.tts_tier == "xhigh"
        assert win_4090.home_page.tts_tier_combo.currentData() == "xhigh"
        assert win_4090.voice_page.tts_tier_combo.currentData() == "xhigh"
    finally:
        win_4090.close()

    # Fresh repo with RTX 4060 -> auto-selects & saves high
    repo_4060 = AssetRepository(base_dir=tmp_path / "fresh_4060")
    ensure_builtin_assets(repo_4060)
    assert not repo_4060.config_path.exists()
    win_4060 = OpenVTSMainWindow(
        repo=repo_4060,
        tts_service=_make_fake_tts_service(),
        hardware_report=hw_4060,
    )
    try:
        assert repo_4060.load_config().audio.tts_tier == "high"
        assert win_4060.home_page.tts_tier_combo.currentData() == "high"
        assert win_4060.voice_page.tts_tier_combo.currentData() == "high"
    finally:
        win_4060.close()

    # Existing config.yaml explicitly set to low MUST NOT be overwritten on 4090!
    repo_existing = AssetRepository(base_dir=tmp_path / "existing_low")
    ensure_builtin_assets(repo_existing)
    existing_cfg = AppConfig()
    existing_cfg.audio.tts_tier = "low"
    repo_existing.save_config(existing_cfg)
    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **_kw: hw_4090)

    win_existing = OpenVTSMainWindow(
        repo=repo_existing,
        tts_service=_make_fake_tts_service(),
        hardware_report=hw_4090,
    )
    try:
        assert repo_existing.load_config().audio.tts_tier == "low"
        assert win_existing.home_page.tts_tier_combo.currentData() == "low"
        assert win_existing.voice_page.tts_tier_combo.currentData() == "low"
    finally:
        win_existing.close()


def test_main_ui_tier_switchers_stay_synced_persist_and_enforce_restrictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QStandardItemModel

    from openvts_live.storage import hardware as hw_mod
    from openvts_live.tts import factory as factory_mod
    from openvts_live.ui import window as win_mod
    from openvts_live.ui.window import OpenVTSMainWindow

    app = _app()
    hw_4060 = {
        "allowed_tiers": ["low", "medium", "high"],
        "recommended_tier": "high",
        "tier_restrictions": {"xhigh": "显存低于 11.0 GB"},
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4060",
            "vendor": "NVIDIA",
            "vram_mb": 8192,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
    }
    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **_kw: hw_4060)
    monkeypatch.setattr(factory_mod, "create_tts_engine", lambda *_a, **_kw: object())

    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)

    fake_tts = _make_fake_tts_service()
    win = OpenVTSMainWindow(repo=repo, tts_service=fake_tts, hardware_report=hw_4060)
    try:
        # Both pages disable restricted xhigh item.
        for combo in (win.home_page.tts_tier_combo, win.voice_page.tts_tier_combo):
            model = combo.model()
            assert isinstance(model, QStandardItemModel)
            by_key = {
                str(combo.itemData(i)): model.item(i) for i in range(combo.count())
            }
            assert by_key["low"] is not None and by_key["low"].isEnabled() is True
            assert by_key["high"] is not None and by_key["high"].isEnabled() is True
            assert by_key["xhigh"] is not None and by_key["xhigh"].isEnabled() is False

        # Switching on HomePresetsPage syncs VoiceLibraryPage & persists config
        idx_med = win.home_page.tts_tier_combo.findData("medium")
        win.home_page.tts_tier_combo.setCurrentIndex(idx_med)
        app.processEvents()
        assert repo.load_config().audio.tts_tier == "medium"
        assert win.voice_page.tts_tier_combo.currentData() == "medium"
        assert fake_tts.tiers[-1] == "medium"

        # Switching on VoiceLibraryPage syncs HomePresetsPage & persists config
        idx_high = win.voice_page.tts_tier_combo.findData("high")
        win.voice_page.tts_tier_combo.setCurrentIndex(idx_high)
        app.processEvents()
        assert repo.load_config().audio.tts_tier == "high"
        assert win.home_page.tts_tier_combo.currentData() == "high"
        assert fake_tts.tiers[-1] == "high"

        # Programmatic restricted tier clamps safely back to high
        clamped = win.switch_tts_tier_from_main_ui("xhigh")
        assert clamped == "high"
        assert repo.load_config().audio.tts_tier == "high"
        assert win.home_page.tts_tier_combo.currentData() == "high"
        assert win.voice_page.tts_tier_combo.currentData() == "high"

        # Interactive mode triggers prompt_and_install_voice_engine when tier isn't ready
        prompts: list[str] = []
        monkeypatch.setattr(win, "_is_headless_mode", lambda: False)
        monkeypatch.setattr(win, "_is_tier_runtime_ready", lambda _t, _c: (False, "未安装"))
        monkeypatch.setattr(
            win_mod,
            "prompt_and_install_voice_engine",
            lambda _p, *, tier, **_kw: (prompts.append(tier), (False, ""))[1],
        )
        win.switch_tts_tier_from_main_ui("high")
        assert prompts == ["high"]
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 6. Review fixes: P1-2 fresh-install tier/engine agreement, P2-2 pre-start cancel
# ---------------------------------------------------------------------------

_HW_4090: dict[str, Any] = {
    "allowed_tiers": ["low", "medium", "high", "xhigh"],
    "recommended_tier": "xhigh",
    "tier_restrictions": {},
    "best_gpu": {
        "name": "NVIDIA GeForce RTX 4090",
        "vendor": "NVIDIA",
        "vram_mb": 24576,
        "is_discrete": True,
        "is_virtual_filtered": False,
    },
}
_HW_4060_8GB: dict[str, Any] = {
    "allowed_tiers": ["low", "medium", "high"],
    "recommended_tier": "high",
    "tier_restrictions": {"xhigh": "显存不足 11.0 GB"},
    "best_gpu": {
        "name": "NVIDIA GeForce RTX 4060",
        "vendor": "NVIDIA",
        "vram_mb": 8192,
        "is_discrete": True,
        "is_virtual_filtered": False,
    },
}


def _make_prebuilt_low_tts_service() -> Any:
    """Fake TTSService prebuilt for the default ``low`` tier (like launch did before P1-2)."""
    from types import SimpleNamespace

    svc = _make_fake_tts_service()
    svc._synthesizer = SimpleNamespace(tier_built_for="low")
    svc._tts_capabilities = SimpleNamespace(tier="low")

    def _set_tts_tier(tier: str) -> None:
        svc.tiers.append(tier)
        svc._tts_capabilities = SimpleNamespace(tier=tier)

    svc.set_tts_tier = _set_tts_tier
    return svc


def test_resolve_initial_desktop_config_upgrades_fresh_install_before_engine_build(
    tmp_path: Path,
) -> None:
    import inspect

    from openvts_live.ui import window as win_mod

    repo = AssetRepository(base_dir=tmp_path / "fresh")
    ensure_builtin_assets(repo)
    assert not repo.config_path.exists()
    cfg, was_fresh = win_mod.resolve_initial_desktop_config(repo, _HW_4090)
    assert was_fresh is True
    assert cfg.audio.tts_tier == "xhigh"
    assert repo.load_config().audio.tts_tier == "xhigh"

    # Second call: config exists -> never touched again (even on a different GPU).
    cfg2, was_fresh2 = win_mod.resolve_initial_desktop_config(repo, _HW_4060_8GB)
    assert was_fresh2 is False
    assert cfg2.audio.tts_tier == "xhigh"

    # launch_desktop_app must resolve the tier BEFORE building the TTS engine/service.
    import ast
    import textwrap

    launch_target = getattr(win_mod, "_launch_desktop_app_impl", win_mod.launch_desktop_app)
    src = textwrap.dedent(inspect.getsource(launch_target))
    tree = ast.parse(src)
    resolve_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "resolve_initial_desktop_config"
    ]
    create_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "create_tts_engine"
    ]
    service_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TTSService"
    ]
    assert resolve_calls and create_calls and service_calls
    resolve_call = min(resolve_calls, key=lambda n: (n.lineno, n.col_offset))
    create_call = min(create_calls, key=lambda n: (n.lineno, n.col_offset))
    service_call = min(service_calls, key=lambda n: (n.lineno, n.col_offset))
    assert resolve_call.lineno < create_call.lineno < service_call.lineno
    assert len(create_call.args) >= 1
    assert ast.unparse(create_call.args[0]) == "cfg.audio"
    create_kw = {k.arg: ast.unparse(k.value) for k in create_call.keywords if k.arg is not None}
    assert create_kw.get("hardware_report") == "hw_report"
    assert create_kw.get("features_dir") == "repo.frozen_features_dir()"


@pytest.mark.parametrize(
    ("hw_report", "expected_tier"),
    [(_HW_4090, "xhigh"), (_HW_4060_8GB, "high")],
)
def test_main_window_fresh_install_rebuilds_mismatched_prebuilt_tts_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hw_report: dict[str, Any],
    expected_tier: str,
) -> None:
    from openvts_live.tts import factory as factory_mod
    from openvts_live.ui.window import OpenVTSMainWindow

    _app()
    built_for: list[str] = []

    def _fake_create(audio_cfg: Any, **_kw: Any) -> Any:
        built_for.append(str(audio_cfg.tts_tier))
        return {"engine_for": str(audio_cfg.tts_tier)}

    monkeypatch.setattr(factory_mod, "create_tts_engine", _fake_create)
    repo = AssetRepository(base_dir=tmp_path / f"fresh_{expected_tier}")
    ensure_builtin_assets(repo)
    svc = _make_prebuilt_low_tts_service()
    win = OpenVTSMainWindow(repo=repo, tts_service=svc, hardware_report=hw_report)
    try:
        assert repo.load_config().audio.tts_tier == expected_tier
        assert built_for == [expected_tier]
        assert svc._synthesizer == {"engine_for": expected_tier}
        assert svc._tts_capabilities.tier == expected_tier
        assert win.home_page.tts_tier_combo.currentData() == expected_tier
    finally:
        win.close()

    # Existing config.yaml: never upgraded, and the caller's service is never rebuilt.
    built_for.clear()
    svc_existing = _make_prebuilt_low_tts_service()
    win2 = OpenVTSMainWindow(repo=repo, tts_service=svc_existing, hardware_report=hw_report)
    try:
        assert built_for == []
        assert getattr(svc_existing._synthesizer, "tier_built_for", None) == "low"
    finally:
        win2.close()


def test_install_worker_pre_set_cancel_never_spawns_installer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod

    popen_calls: list[Any] = []
    monkeypatch.setattr(
        vid_mod.subprocess,
        "Popen",
        lambda *a, **kw: popen_calls.append((a, kw)) or (_ for _ in ()).throw(
            AssertionError("Popen must not be invoked after cancel")
        ),
    )
    cancel = threading.Event()
    cancel.set()
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "rt"),
        python_exe="python",
        cancel_event=cancel,
        tier="high",
        script_resolver=lambda _t: tmp_path / "bootstrap.ps1",
    )
    reports: list[dict[str, Any]] = []
    worker.completed.connect(reports.append)
    worker.run()
    assert popen_calls == []
    assert reports and reports[0]["success"] is False
    assert reports[0]["cancelled"] is True
    assert reports[0]["message_zh"] == "安装已取消"


def test_install_worker_cancel_racing_popen_terminates_tree_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod

    cancel = threading.Event()
    terminated: list[Any] = []

    class _FakeProc:
        pid = 4242

        class _Stdout:
            def __iter__(self) -> Any:
                raise AssertionError("stdout must not be read after a racing cancel")

        stdout = _Stdout()

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 1

    def _fake_popen(*_a: Any, **_kw: Any) -> _FakeProc:
        cancel.set()  # request_cancel() ran while Popen was starting (self._proc still None)
        return _FakeProc()

    monkeypatch.setattr(vid_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(vid_mod, "_terminate_process_tree", lambda p: terminated.append(p))
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "rt"),
        python_exe="python",
        cancel_event=cancel,
        tier="low",
        script_resolver=lambda _t: tmp_path / "bootstrap.ps1",
    )
    reports: list[dict[str, Any]] = []
    worker.completed.connect(reports.append)
    worker.run()
    assert len(terminated) == 1 and isinstance(terminated[0], _FakeProc)
    assert reports and reports[0]["cancelled"] is True


# ---------------------------------------------------------------------------
# 7. Batch 1 UX quick wins
# ---------------------------------------------------------------------------


def test_friendly_error_and_stage_mappings() -> None:
    from openvts_live.ui.widgets.friendly_errors import (
        friendly_error_zh,
        friendly_name_error_zh,
    )
    from openvts_live.ui.widgets.voice_install_dialog import friendly_install_stage_text

    assert "密钥" in friendly_error_zh("HTTP 401")
    assert "密钥" in friendly_error_zh("Error code: 403 Forbidden")
    assert "太频繁" in friendly_error_zh("429 Too Many Requests")
    assert "模型" in friendly_error_zh("Client error '404 Not Found'")
    assert "连接超时" in friendly_error_zh("httpx.ReadTimeout: timed out")
    assert "缺少安装工具" in friendly_error_zh(FileNotFoundError(2, "No such file: 'pwsh'"))
    # Unrelated numbers are not mistaken for HTTP codes.
    assert friendly_error_zh("downloaded 500 MB").startswith("出了点问题")
    # Chinese messages pass through.
    assert friendly_error_zh("网络不太好") == "网络不太好"
    name_msg = friendly_name_error_zh(
        ValueError("Unsafe vault name (illegal filename characters): 'a/b'")
    )
    assert name_msg.startswith("名称不可用：")
    assert "Unsafe" not in name_msg

    assert friendly_install_stage_text("正在安装依赖") == "正在安装依赖"
    assert friendly_install_stage_text("Creating isolated Python 3.11 venv") == "正在准备环境…"
    assert friendly_install_stage_text("Download failed from https://x : boom") == (
        "下载遇到问题，正在自动重试…"
    )
    assert friendly_install_stage_text("Downloading model weights") == "正在下载声音模型…"


def test_install_progress_dialog_keeps_progress_on_error_and_retries(tmp_path: Path) -> None:
    from PySide6.QtCore import QObject, Signal

    _app()
    starts = {"count": 0}

    class _Worker(QObject):
        progress = Signal(int, str)
        completed = Signal(object)

        def __init__(self, **_kw: Any) -> None:
            super().__init__()

        def start(self) -> None:
            starts["count"] += 1
            if starts["count"] == 1:
                self.progress.emit(63, "正在下载声音模型…")
                self.progress.emit(-1, "下载遇到问题，正在自动重试…")
                self.completed.emit(
                    {"success": False, "cancelled": False, "message_zh": "安装失败：网络中断"}
                )
            else:
                self.completed.emit({"success": True, "cancelled": False, "message_zh": "好了"})

        def request_cancel(self) -> None:
            pass

        def isRunning(self) -> bool:  # noqa: N802
            return False

    dlg = VoiceInstallProgressDialog(
        tier="low",
        runtime_dir=str(tmp_path / "rt"),
        worker_factory=lambda **kw: _Worker(**kw),
    )
    dlg.start_install()
    assert dlg.install_ok is False
    assert dlg.progress_bar.value() == 63  # not reset to 0 by the error line
    assert dlg.retry_btn.isHidden() is False
    assert dlg.cancel_btn.text() == "关闭"
    dlg.retry_btn.click()
    assert starts["count"] == 2
    assert dlg.install_ok is True
    assert dlg.install_message == "好了"


def test_settings_close_during_voice_install_asks_before_cancelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    asked: list[tuple[str, str]] = []
    answers = [False, True]
    monkeypatch.setattr(
        sd_mod,
        "ask_confirm",
        lambda _p, title, text, **kw: (
            asked.append((text, kw.get("confirm_text", ""))) or answers.pop(0)
        ),
    )

    class _RunningWorker:
        cancelled = False

        def isRunning(self) -> bool:  # noqa: N802
            return not self.cancelled

        def request_cancel(self) -> None:
            self.cancelled = True

    fake = _RunningWorker()
    dlg._voicelab_worker = fake  # type: ignore[assignment]
    monkeypatch.setattr(dlg, "_stop_voicelab_worker", lambda: fake.request_cancel())
    dlg.show()
    app.processEvents()
    try:
        dlg.reject()  # user says 「继续下载」
        app.processEvents()
        assert dlg.isVisible() is True
        assert fake.cancelled is False
        assert "确定中断并关闭吗" in asked[0][0]
        assert asked[0][1] == "中断并关闭"
        dlg.reject()  # user says 「中断并关闭」
        app.processEvents()
        assert dlg.isVisible() is False
        assert fake.cancelled is True
        assert len(asked) == 2
    finally:
        dlg._voicelab_worker = None
        dlg.close()


def test_settings_tier_labels_and_device_hint_are_plain_chinese(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    try:
        texts = [dlg.tts_tier_combo.itemText(i) for i in range(dlg.tts_tier_combo.count())]
        assert texts[0].startswith("标准")
        assert all("Qwen3-TTS" not in t and "OpenVoice" not in t for t in texts)
        hint = dlg.tts_device_status_label.text()
        for jargon in ("PyTorch", "DirectML", "FP16", "安装/修复说话声音"):
            assert jargon not in hint
    finally:
        dlg.close()


def test_running_view_chips_click_to_settings_and_esc_stops_line(tmp_path: Path) -> None:
    from PySide6.QtGui import QKeySequence

    from openvts_live.ui.widgets.running_view import RunningViewWidget

    _app()
    repo = _make_repo(tmp_path)
    rv = RunningViewWidget(repo)
    try:
        tabs: list[str] = []
        rv.open_settings_requested.connect(tabs.append)
        rv.status_llm.clicked.emit()
        rv.status_voice.clicked.emit()
        rv.status_vts.clicked.emit()
        assert tabs == ["llm", "voice:tts", "vts"]
        assert rv.status_llm.cursor().shape() == Qt.CursorShape.PointingHandCursor
        assert "点击" in rv.status_llm.toolTip()

        stops: list[bool] = []
        rv.stop_line_requested.connect(lambda: stops.append(True))
        assert rv.stop_line_shortcut.key() == QKeySequence(Qt.Key.Key_Escape)
        rv.stop_line_shortcut.activated.emit()
        assert stops == [True]
        assert "Esc" in rv.stop_line_btn.text()
    finally:
        rv.close()


def test_running_view_paused_allows_switching_mic_and_danmaku_off(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.running_view import RunningViewWidget

    app = _app()
    repo = _make_repo(tmp_path)
    rv = RunningViewWidget(repo)
    try:
        rv.set_orchestrator_active(True)
        rv.set_ai_paused(True)
        rv.set_mic_active(True)  # e.g. mic still on in a race window
        rv.set_danmaku_status(False)
        app.processEvents()
        assert rv.mic_toggle_btn.isEnabled() is True  # OFF is always allowed
        assert rv.danmaku_toggle_btn.isEnabled() is False  # OFF->ON stays locked
        mic_requests: list[bool] = []
        rv.toggle_mic_requested.connect(mic_requests.append)
        rv.mic_toggle_btn.click()
        app.processEvents()
        assert mic_requests == [False]
        assert rv.mic_toggle_btn.isEnabled() is False
    finally:
        rv.close()


def test_main_tier_combo_low_reads_standard_and_tooltips_are_friendly(tmp_path: Path) -> None:
    from PySide6.QtGui import QStandardItemModel
    from PySide6.QtWidgets import QComboBox

    from openvts_live.ui.window import _populate_main_tts_tier_combo

    _app()
    combo = QComboBox()
    _populate_main_tts_tier_combo(combo, hardware_report=_HW_4090, current_tier="low")
    assert combo.itemText(combo.findData("low")) == "标准"
    model = combo.model()
    assert isinstance(model, QStandardItemModel)
    tip = model.item(combo.findData("xhigh")).toolTip()
    assert tip.splitlines()[0].startswith("超高档 · ")
    assert "Qwen3-TTS" not in tip.splitlines()[0]


def test_vts_connect_rechecks_open_preflight_dialog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets.preflight_panel import PreflightCheckPanel
    from openvts_live.ui.window import OpenVTSMainWindow

    app = _app()
    repo = _make_repo(tmp_path)
    win = OpenVTSMainWindow(
        repo=repo, tts_service=_make_fake_tts_service(), hardware_report=_HW_4060_8GB
    )
    rechecks: list[bool] = []
    try:
        dlg = win.open_preflight_dialog(exec_dialog=False)
        dlg.show()
        app.processEvents()
        monkeypatch.setattr(
            PreflightCheckPanel, "recheck", lambda *_a, **_kw: rechecks.append(True) or {}
        )
        win._on_vts_connection_changed(False)
        assert rechecks == []
        win._on_vts_connection_changed(True)
        assert rechecks == [True]
        dlg.close()
    finally:
        win.close()


def test_wizard_next_autosaves_typed_persona_and_new_vault(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    wiz = PresetWizardWidget(repo)
    try:
        wiz.reset_wizard()
        wiz._go_to_step(1)
        before = {p.id for p in repo.list_personas()}
        wiz.persona_editor_scroll.setVisible(True)
        wiz.persona_editor.setVisible(True)
        wiz.persona_editor.name_edit.setText("小星测试")
        wiz._on_next()
        new_ids = {p.id for p in repo.list_personas()} - before
        assert len(new_ids) == 1
        assert wiz._selected_persona_id in new_ids
        assert wiz._current_step == 2

        vaults_before = {v.id for v in repo.list_long_term_vaults()}
        wiz.vault_picker.set_create_mode(True)
        wiz.vault_picker.name_input.setText("xiaoxing_memory")
        wiz._on_next()
        new_vaults = {v.id for v in repo.list_long_term_vaults()} - vaults_before
        assert len(new_vaults) == 1
        assert wiz._selected_vault_id in new_vaults
        assert wiz._current_step == 3
    finally:
        wiz.close()


def test_vault_picker_invalid_name_is_friendly_and_keeps_prefix(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.vault_picker import LongTermVaultPickerWidget

    _app()
    repo = _make_repo(tmp_path)
    picker = LongTermVaultPickerWidget(repo)
    try:
        picker.set_create_mode(True)
        picker.name_input.setText("bad/name")
        text = picker.validation_label.text()
        assert text.startswith("名称不可用：")
        assert "Unsafe" not in text
        assert picker.commit_pending_create() is False
    finally:
        picker.close()


def test_voice_labels_hide_raw_ids_and_quick_pick_names_match_voices(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.voice_picker import TrackVoicePickerDialog, VoicePickerWidget

    _app()
    repo = _make_repo(tmp_path)
    picker = VoicePickerWidget(repo)
    track_dlg = TrackVoicePickerDialog()
    try:
        assert picker.female_card_btn.text() == "中文女声（默认）"
        assert picker.male_card_btn.text() == "英文声音"
        labels = [track_dlg.voice_list.item(i).text() for i in range(track_dlg.voice_list.count())]
        assert labels
        assert all("melo_" not in label for label in labels)
    finally:
        picker.close()
        track_dlg.close()


def test_voice_mixer_inline_install_button_installs_without_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(
        vp_mod,
        "prompt_and_install_voice_engine",
        lambda _p, *, tier, **_kw: (calls.append(tier), (True, "ok"))[1],
    )
    dlg = VoiceMixerDialog(repo, data_dir=tmp_path)
    try:
        # Fresh tmp runtime: nothing installed -> inline button is offered.
        assert dlg.install_engine_btn.isHidden() is False
        monkeypatch.setattr(dlg, "_engine_runtime_ready", lambda: True)
        dlg.install_engine_btn.click()
        assert calls == ["low"]
        assert dlg.install_engine_btn.isHidden() is True
        assert "安装完成" in dlg.preview_status_label.text()
    finally:
        dlg.close()


def test_wizard_saved_toast_on_home_offers_go_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.window import HomePresetsPage

    _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    opened: list[str] = []
    monkeypatch.setattr(page, "open_running", lambda preset: opened.append(preset.id))
    try:
        preset = repo.list_presets()[0]
        page._on_wizard_saved(preset)
        btn = page._last_saved_go_live_btn
        assert btn.text() == "立即开播"
        btn.click()
        assert opened == [preset.id]
    finally:
        page.close()


def test_vault_inspector_delete_fact_requires_confirm_when_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import asset_dialogs as ad_mod

    app = _app()
    repo = _make_repo(tmp_path)
    meta = repo.create_long_term_vault("confirm_vault")
    repo.add_vault_fact(meta.id, "小星喜欢草莓")
    dlg = ad_mod.VaultInspectorDialog(repo, meta)
    answers = [False, True]
    monkeypatch.setattr(ad_mod, "ask_confirm", lambda *_a, **_kw: answers.pop(0))
    dlg.show()
    app.processEvents()
    try:
        dlg.facts_list.setCurrentRow(0)
        dlg.del_fact_btn.click()
        assert len(repo.list_vault_facts(meta.id)) == 1
        dlg.facts_list.setCurrentRow(0)
        dlg.del_fact_btn.click()
        assert repo.list_vault_facts(meta.id) == []
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 8. Round-2 review fixes (F1, F3, F4, F5)
# ---------------------------------------------------------------------------


def test_pause_off_during_inflight_stop_does_not_auto_resume(tmp_path: Path) -> None:
    import asyncio

    from openvts_live.ui.window import HomePresetsPage

    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)

    async def _run_scenario(off_target: str) -> list[str]:
        calls: list[str] = []
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()

        class _GatedOrch:
            async def stop_microphone(self) -> None:
                calls.append("stop_mic")
                stop_entered.set()
                await release_stop.wait()

            async def stop_danmaku(self) -> None:
                calls.append("stop_danmaku")

            async def start_microphone(self) -> bool:
                calls.append("start_mic")
                return True

            async def start_danmaku(self) -> dict[str, Any]:
                calls.append("start_danmaku")
                return {"active": True, "adapters": [{"platform": "bili", "is_running": True}]}

        tasks: list[asyncio.Task[Any]] = []

        def _schedule(coro_fn: Any) -> bool:
            tasks.append(asyncio.create_task(coro_fn()))
            return True

        orch = _GatedOrch()
        page._orchestrator = orch  # type: ignore[assignment]
        page._schedule_task = _schedule  # type: ignore[method-assign]
        page._ai_desired_paused = False
        page._paused_resume_mic = False
        page._paused_resume_danmaku = False
        page._paused_mic_user_off = False
        page._paused_danmaku_user_off = False
        page.running_view.set_orchestrator_active(True)
        page.running_view.set_ai_paused(False)
        page.running_view.set_mic_active(True)
        page.running_view.set_danmaku_status(True, "bili")
        app.processEvents()

        # Pause starts stopping mic asynchronously.
        page._on_pause_ai_toggled(True)
        app.processEvents()
        await asyncio.wait_for(stop_entered.wait(), timeout=2.0)
        if off_target == "danmaku":
            # User clicks Disconnect Danmaku while stop_microphone() is still awaiting.
            page.running_view.danmaku_toggle_btn.click()
            app.processEvents()
            assert page._paused_resume_danmaku is False
            assert page.running_view.is_danmaku_active() is False
        else:
            # User clicks Disable Mic while stop_microphone() is still awaiting.
            page.running_view.mic_toggle_btn.click()
            app.processEvents()
            assert page._paused_resume_mic is False
            assert page.running_view.is_mic_active() is False
        release_stop.set()

        await asyncio.gather(*tasks)
        tasks.clear()

        # Resume must NOT re-start the input the user explicitly turned OFF while paused.
        page._on_pause_ai_toggled(False)
        app.processEvents()
        await asyncio.gather(*tasks)
        return calls

    try:
        calls_danmaku_off = asyncio.run(_run_scenario("danmaku"))
        assert "start_danmaku" not in calls_danmaku_off
        assert "start_mic" in calls_danmaku_off

        calls_mic_off = asyncio.run(_run_scenario("mic"))
        assert "start_mic" not in calls_mic_off
        assert "start_danmaku" in calls_mic_off
    finally:
        page.close()


def test_friendly_error_zh_llm_envelopes_and_winerror_cases() -> None:
    from openvts_live.llm.client import LLMClientError
    from openvts_live.ui.widgets.friendly_errors import friendly_error_zh

    # Case 1: English network envelope
    msg1 = friendly_error_zh("LLM network error (openai_chat): All connection attempts failed")
    assert "连不上服务器" in msg1
    assert "LLM network error" not in msg1

    # Case 2: Mixed Chinese/English WinError 10061 envelope
    msg2 = friendly_error_zh(
        LLMClientError(
            "LLM network error (openai_chat): [WinError 10061] 由于目标计算机积极拒绝，无法连接。"
        )
    )
    assert "连不上服务器" in msg2
    assert "LLM network error" not in msg2
    assert "WinError 10061" not in msg2

    # Case 3: HTTP 400 with Chinese detail
    msg3 = friendly_error_zh("LLM API error HTTP 400 (openai_chat): 模型不存在")
    assert "LLM API error" not in msg3
    assert "openai_chat" not in msg3
    assert "模型不存在" in msg3

    # Case 4: HTTP 400 with English secret-like text does not echo raw payload
    msg4 = friendly_error_zh("LLM API error HTTP 400 (openai_chat): invalid key=sk-secret999")
    assert "sk-secret999" not in msg4
    assert "请求参数或模型名有误" in msg4

    # Case 5: Raw CJK message tainted with technical jargon is not passed through verbatim
    msg5 = friendly_error_zh("发生异常 [WinError 9999] 未知")
    assert "WinError 9999" not in msg5

    # Case 6 (R3 P2-1): Secret redaction in HTTP 400 CJK detail & CJK pass-through
    msg6 = friendly_error_zh("LLM API error HTTP 400 (openai_chat): 密钥 sk-live-secret123 无效")
    assert "sk-live-secret123" not in msg6
    assert "请求参数或模型名有误" in msg6

    msg7 = friendly_error_zh("请求失败：Bearer sk-live-abc123")
    assert "sk-live-abc123" not in msg7
    assert "Bearer" not in msg7

    # Case 7 (R3 P2-1): CJK-adjacent ASCII jargon and WinError without space
    msg8 = friendly_error_zh("发生WinError10061错误")
    assert "连不上服务器" in msg8
    assert "WinError" not in msg8

    msg9 = friendly_error_zh("HTTP代理失败")
    assert "HTTP" not in msg9
    assert msg9 != "HTTP代理失败"


def test_ping_worker_and_apply_ping_result_log_redacted_diagnostics_and_tooltip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from openvts_live.llm.sniffer import PingResult

    _app()
    repo = _make_repo(tmp_path)
    secret = "sk-testsecretvalue123456"

    # _PingWorker logs redacted failure
    async def _boom(**_kw: Any) -> PingResult:
        raise RuntimeError(f"boom with {secret}")

    monkeypatch.setattr(sd_mod, "sniff_and_ping_llm", _boom)
    worker = sd_mod._PingWorker(
        base_url="https://example.com/v1",
        api_key=secret,
        protocol=sd_mod.LLMProtocol.OPENAI_CHAT,
        model="gpt-4o",
        provider_id="custom",
    )
    emitted: list[PingResult] = []
    worker.completed.connect(emitted.append)
    with caplog.at_level(logging.WARNING, logger="openvts_live.ui.widgets.settings_dialog"):
        worker.run()
    assert len(emitted) == 1
    assert secret not in emitted[0].error_detail
    assert any("LLM ping failed:" in rec.message for rec in caplog.records)
    assert all(secret not in rec.message for rec in caplog.records)

    # _apply_ping_result logs error_detail, sets tooltip on error, clears tooltip on ok
    dlg = SettingsDialog(repo)
    try:
        dlg.api_key_edit.setText(secret)
        dlg._pending_ping = dlg._capture_ping_identity()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="openvts_live.ui.widgets.settings_dialog"):
            dlg._apply_ping_result(
                PingResult(
                    ok=False,
                    normalized_url="https://example.com/v1",
                    message="测试失败：连不上服务器",
                    error_detail=f"WinError 10061 leaked={secret}",
                )
            )
        assert any("LLM probe detail:" in rec.message for rec in caplog.records)
        assert all(secret not in rec.message for rec in caplog.records)
        assert "WinError 10061" in dlg.ping_status_label.toolTip()
        assert secret not in dlg.ping_status_label.toolTip()

        dlg._pending_ping = dlg._capture_ping_identity()
        dlg._apply_ping_result(
            PingResult(
                ok=True,
                normalized_url="https://example.com/v1",
                message="连接成功",
                error_detail="",
            )
        )
        assert dlg.ping_status_label.toolTip() == ""
    finally:
        dlg.close()


def test_wizard_autosave_logs_failure_and_rejects_duplicate_persona_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from openvts_live.ui.widgets import wizard as wiz_mod
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app()
    repo = _make_repo(tmp_path)
    existing = repo.list_personas()[0]
    wiz = PresetWizardWidget(repo)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        wiz_mod.InfoBar,
        "warning",
        staticmethod(lambda title, content, **_kw: warnings.append((title, content))),
    )
    try:
        wiz.reset_wizard()
        wiz._go_to_step(1)
        before_count = len(repo.list_personas())
        wiz.persona_editor_scroll.setVisible(True)
        wiz.persona_editor.setVisible(True)
        # Duplicate name with altered case / whitespace
        wiz.persona_editor.name_edit.setText(f"  {existing.name.upper()}  ")
        wiz._on_next()
        assert len(repo.list_personas()) == before_count
        assert wiz._current_step == 1
        assert warnings and warnings[0][0] == "名称重复"

        # Non-duplicate name that raises during save logs diagnostic
        wiz.persona_editor.name_edit.setText("会失败的人设")

        def _fail_save() -> None:
            raise OSError("disk read-only")

        monkeypatch.setattr(wiz.persona_editor, "_on_save", _fail_save)
        with caplog.at_level(logging.WARNING, logger="openvts_live.ui.wizard"):
            assert wiz._autosave_typed_persona() is False
        assert any("Wizard persona autosave failed:" in rec.message for rec in caplog.records)
        assert any("disk read-only" in rec.message for rec in caplog.records)
    finally:
        wiz.close()
