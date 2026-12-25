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

    w_xhigh = VoiceEngineInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        tier="xhigh",
    )
    cmd_xhigh = w_xhigh._build_command(Path("C:/app/bootstrap_qwen_tts.ps1"), "C:/py/python.exe")
    assert "bootstrap_qwen_tts.ps1" in cmd_xhigh[cmd_xhigh.index("-File") + 1]
    assert cmd_xhigh[cmd_xhigh.index("-DeviceMode") + 1] == "auto"
    assert cmd_xhigh[cmd_xhigh.index("-MirrorMode") + 1] == "auto"
    assert "-WithCosyVoice" not in cmd_xhigh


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
    from openvts_live.tts import qwen_tts_engine as qe_mod

    monkeypatch.setattr(hw_mod, "probe_hardware", lambda **_kw: _all_tiers_allowed_hw())

    vl_state: dict[str, Any] = {
        "ready": True,
        "gpu_available": False,
        "cosyvoice_ready": False,
        "missing_deps": [],
    }
    qwen_state: dict[str, Any] = {"ready": False, "gpu_backend": "", "gpu_name": ""}

    monkeypatch.setattr(sd_mod, "voicelab_runtime_status", lambda *_a, **_kw: dict(vl_state))
    monkeypatch.setattr(qe_mod, "qwen_tts_runtime_status", lambda *_a, **_kw: dict(qwen_state))

    dlg = SettingsDialog(repo)
    try:
        def _select(tier: str) -> None:
            idx = dlg.tts_tier_combo.findData(tier)
            assert idx >= 0
            dlg.tts_tier_combo.setCurrentIndex(idx)
            app.processEvents()

        # low: ready -> green
        _select("low")
        assert "低档语音：已就绪" in dlg.voicelab_status_badge.text()
        assert "说话声音" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE

        # medium: ready=True but gpu_available=False -> NOT green
        _select("medium")
        assert "未启用显卡加速" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == MISSING_BADGE_STYLE
        assert dlg.voicelab_install_btn.text() == "安装显卡加速组件"

        # high: ready=True but cosyvoice_ready=False -> NOT green!
        _select("high")
        assert "高档语音：尚未安装" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == MISSING_BADGE_STYLE
        assert dlg.voicelab_install_btn.text() == "安装高档语音"

        # high: cosyvoice_ready=True and gpu_available=True -> green
        vl_state["cosyvoice_ready"] = True
        vl_state["gpu_available"] = True
        dlg._refresh_voicelab_status()
        assert "高档语音：已就绪" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == READY_BADGE_STYLE

        # xhigh: uninstalled -> NO .ps1 / PowerShell anywhere!
        _select("xhigh")
        assert "超高档语音：尚未安装" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == MISSING_BADGE_STYLE
        assert dlg.voicelab_install_btn.text() == "一键安装超高档语音"
        hint = dlg.tts_device_status_label.text()
        assert "powershell" not in hint.lower()
        assert ".ps1" not in hint.lower()
        assert "一键安装超高档语音" in hint

        # Installing xhigh calls ask_confirm + _start_voicelab_install (no PowerShell popup).
        confirm_calls: list[tuple[str, str]] = []
        started_tiers: list[str | None] = []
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
            lambda *, tier=None: started_tiers.append(tier),
        )
        dlg._on_voicelab_install_clicked()
        assert len(confirm_calls) == 1
        assert "powershell" not in confirm_calls[0][1].lower()
        assert ".ps1" not in confirm_calls[0][1].lower()
        assert started_tiers == ["xhigh"]

        # xhigh: ready -> green
        qwen_state["ready"] = True
        dlg._refresh_voicelab_status()
        assert "超高档语音：已就绪" in dlg.voicelab_status_badge.text()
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
        "openvts_live.tts.voicemixer_engine.refresh_voicelab_import_paths",
        lambda rt: refreshed.append(str(rt)),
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
