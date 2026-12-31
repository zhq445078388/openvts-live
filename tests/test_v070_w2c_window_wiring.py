"""Integration tests for Wave 2B/2C ``window.py`` full wiring (v0.7.0)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, VTSConfig
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import DEFAULT_FEMALE_VOICE_ID
from openvts_live.ui import window as win_mod
from openvts_live.ui.widgets.preflight_panel import record_llm_probe_result
from openvts_live.ui.window import (
    OpenVTSMainWindow,
    _format_tool_action_label,
    _SafeDeleteReferenceDialog,
)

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


class _FakeVTSClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8001) -> None:
        self.host = host
        self.port = port
        self.is_connected = False
        self.is_connecting = False
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _FakeVTSController:
    def __init__(self, host: str = "127.0.0.1", port: int = 8001) -> None:
        self.client = _FakeVTSClient(host, port)
        self.is_vts_ready = False
        self.tracking_profile = "ios"

    def set_lipsync_level_sync(self, _level: float) -> None:
        pass

    def set_tracking_profile(self, profile: str) -> None:
        self.tracking_profile = profile

    def get_current_frame(self) -> dict[str, float]:
        return {}


@pytest.fixture
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_window(
    tmp_path: Path,
    *,
    vts_controller: Any | None = None,
) -> tuple[AssetRepository, OpenVTSMainWindow, _FakeTTSService]:
    repo = AssetRepository(tmp_path / "data")
    ensure_builtin_assets(repo)
    fake_tts = _FakeTTSService()
    win = OpenVTSMainWindow(
        repo=repo,
        vts_controller=vts_controller,
        tts_service=fake_tts,  # type: ignore[arg-type]
        hardware_report=_HW_FULL,
    )
    return repo, win, fake_tts


def test_w1b_synthesizer_provider_and_preview_cache_invalidation(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        assert win.home_page.wizard.voice_picker._synthesizer_provider is not None
        assert win.voice_page.voice_picker._synthesizer_provider is not None

        invalidations: list[int] = []
        monkeypatch.setattr(
            "openvts_live.storage.hardware.probe_hardware",
            lambda **_kw: _HW_FULL,
        )
        monkeypatch.setattr(
            win_mod,
            "invalidate_cached_preview_engine",
            lambda: invalidations.append(1),
        )
        win._on_settings_tts_tier_persisted("medium")
        assert len(invalidations) == 1

        win._on_settings_voice_pack_changed(True)
        assert len(invalidations) == 2

        cfg = repo.load_config()
        cfg.audio.tts_tier = "high"
        win._on_settings_saved(cfg)
        assert len(invalidations) >= 3
    finally:
        win.close()


def test_p2_2_main_tier_combo_never_saves_uninstalled_tier_on_cancel(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        cfg = repo.load_config()
        cfg.audio.tts_tier = "low"
        repo.save_config(cfg)
        win._sync_main_tier_combos("low")

        invalidations: list[int] = []
        monkeypatch.setattr(
            "openvts_live.storage.hardware.probe_hardware",
            lambda **_kw: _HW_FULL,
        )
        monkeypatch.setattr(
            win_mod,
            "invalidate_cached_preview_engine",
            lambda: invalidations.append(1),
        )
        monkeypatch.setattr(win, "_is_headless_mode", lambda: False)
        monkeypatch.setattr(
            win,
            "_is_tier_runtime_ready",
            lambda tier, _audio: (tier == "low", "尚未安装"),
        )
        monkeypatch.setattr(
            win_mod,
            "prompt_and_install_voice_engine",
            lambda *_args, **_kw: (False, "cancelled"),
        )

        # User cancels install -> tier NOT persisted & combos revert to "low"
        result = win.switch_tts_tier_from_main_ui("high")
        assert result == "low"
        assert repo.load_config().audio.tts_tier == "low"
        assert win.home_page.tts_tier_combo.currentData() == "low"
        assert win.voice_page.tts_tier_combo.currentData() == "low"
        assert invalidations == []

        # User completes install -> tier persisted & preview cache invalidated
        monkeypatch.setattr(
            win_mod,
            "prompt_and_install_voice_engine",
            lambda *_args, **_kw: (True, "ok"),
        )
        monkeypatch.setattr(win, "_rebuild_tts_engine_for_config", lambda *_a, **_k: None)
        result_ok = win.switch_tts_tier_from_main_ui("high")
        qt_app.processEvents()
        assert result_ok == "high"
        assert repo.load_config().audio.tts_tier == "high"
        assert win.home_page.tts_tier_combo.currentData() == "high"
        assert win.voice_page.tts_tier_combo.currentData() == "high"
        assert len(invalidations) >= 1
    finally:
        win.close()


def test_w2a_settings_signals_and_vts_endpoint_reconfigure(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    vts_ctrl = _FakeVTSController("127.0.0.1", 8001)
    repo, win, _fake_tts = _make_window(tmp_path, vts_controller=vts_ctrl)
    try:
        saved_calls: list[Any] = []
        reconnect_calls: list[int] = []
        orig_saved = win._on_settings_saved
        monkeypatch.setattr(
            win,
            "_on_settings_saved",
            lambda cfg: (saved_calls.append(cfg), orig_saved(cfg)),
        )
        monkeypatch.setattr(
            win,
            "_schedule_vts_reconnect",
            lambda dialog=None: reconnect_calls.append(1),
        )
        monkeypatch.setattr(win, "_rebuild_tts_engine_for_config", lambda *_a, **_k: None)

        dlg = win.open_settings_dialog(exec_dialog=False)
        try:
            cfg = repo.load_config()
            cfg.vts = VTSConfig(host="192.168.1.50", port=9009)
            dlg.settings_applied.emit(cfg)
            assert len(saved_calls) == 1
            assert vts_ctrl.client.host == "192.168.1.50"
            assert vts_ctrl.client.port == 9009
            assert len(reconnect_calls) == 1

            # test_vts_connection_requested reports back via set_vts_test_result
            results: list[tuple[bool, str]] = []
            monkeypatch.setattr(
                dlg,
                "set_vts_test_result",
                lambda ok, msg: results.append((ok, msg)),
            )
            dlg.test_vts_connection_requested.emit("10.0.0.2", 8012)
            assert vts_ctrl.client.host == "10.0.0.2"
            assert vts_ctrl.client.port == 8012
            assert len(results) == 1

            # tts_tier_persisted syncs main-page combos
            dlg.tts_tier_persisted.emit("medium")
            assert win.home_page.tts_tier_combo.currentData() == "medium"
            assert win.voice_page.tts_tier_combo.currentData() == "medium"
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()


def test_p2_1_direct_install_signals_do_not_open_settings(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    _repo, win, _fake_tts = _make_window(tmp_path)
    try:
        settings_opened: list[Any] = []
        tts_calls: list[Any] = []
        stt_calls: list[Any] = []
        monkeypatch.setattr(
            win,
            "open_settings_dialog",
            lambda **kw: settings_opened.append(kw),
        )
        monkeypatch.setattr(
            win_mod,
            "prompt_and_install_voice_engine",
            lambda parent, **_kw: (tts_calls.append(parent), (True, "ok"))[1],
        )
        monkeypatch.setattr(win, "_rebuild_tts_engine_for_config", lambda *_a, **_k: None)

        class _FakeSttDialog:
            def __init__(self, parent=None, **_kw) -> None:
                stt_calls.append(parent)
                self.succeeded = True

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def deleteLater(self) -> None:
                pass

        monkeypatch.setattr(win_mod, "_SttInstallProgressDialog", _FakeSttDialog)

        # RunningView direct TTS install
        win.home_page.running_view.install_voice_requested.emit()
        assert len(tts_calls) == 1

        # Tier-aware checker is attached on RunningView's VoicePackPanel
        assert win.home_page.running_view.voice_pack_panel._tier_ready_checker is not None

        # PreflightDialog direct TTS / STT / All-voice install
        dlg = win.open_preflight_dialog(exec_dialog=False)
        try:
            dlg.install_tts_requested.emit()
            assert len(tts_calls) == 2

            dlg.install_stt_requested.emit()
            assert len(stt_calls) == 1

            monkeypatch.setattr(
                win,
                "_is_tier_runtime_ready",
                lambda _t, _a: (False, "未安装"),
            )
            assert win._prompt_direct_all_voice_install(parent=dlg) is True
            assert len(tts_calls) == 3
            assert len(stt_calls) == 2
        finally:
            dlg.close()
            dlg.deleteLater()

        assert settings_opened == []
    finally:
        win.close()


def test_p2_3_preflight_auto_skip_start_live_and_llm_quick_config(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        # Auto-skip when all required items ready
        class _SnapshotSignal:
            def __init__(self) -> None:
                self._slots: list[Any] = []

            def connect(self, slot: Any) -> None:
                self._slots.append(slot)

            def emit(self, *args: Any) -> None:
                for slot in list(self._slots):
                    slot(*args)

        class _StartupDialog(QDialog):
            def __init__(self, parent: Any) -> None:
                super().__init__(parent)
                self.panel = SimpleNamespace(snapshot_applied=_SnapshotSignal())
                self.shown_count = 0

            def show(self) -> None:
                self.shown_count += 1
                super().show()

        orig_open = win.open_preflight_dialog
        startup_dialog = _StartupDialog(win)
        monkeypatch.setattr(
            win, "open_preflight_dialog", lambda exec_dialog=False: startup_dialog
        )
        assert win.maybe_show_first_run_preflight() is startup_dialog
        startup_dialog.panel.snapshot_applied.emit(1, True)
        assert startup_dialog.shown_count == 0
        monkeypatch.setattr(win, "open_preflight_dialog", orig_open)

        # Manual open still shows dialog
        dlg = win.open_preflight_dialog(exec_dialog=False)
        try:
            probes: list[AppConfig] = []
            monkeypatch.setattr(
                dlg.panel,
                "_start_llm_probe",
                lambda cfg: probes.append(cfg),
            )
            dlg.llm_quick_config_submitted.emit("deepseek", "sk-test-quick-123")
            saved = repo.load_config()
            assert saved.llm.provider_id == "deepseek"
            assert saved.llm.api_key == "sk-test-quick-123"
            assert len(probes) == 1

            # start_live_requested opens running view for first/active preset
            preset = repo.list_presets()[0]
            opened: list[str] = []
            monkeypatch.setattr(
                win.home_page,
                "open_running",
                lambda p: opened.append(p.id),
            )
            dlg.start_live_requested.emit()
            assert opened == [preset.id]
            assert win.stackedWidget.currentWidget() is win.home_page
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        win.close()


def test_p1_2_startup_preflight_runs_async_and_reuses_single_snapshot(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    import threading

    from openvts_live.ui.widgets import preflight_panel as pp_mod

    app = QApplication.instance()
    assert app is not None
    main_ident = threading.get_ident()
    _repo, win, _fake_tts = _make_window(tmp_path)
    try:
        real_snap = {
            "llm_state": "ok",
            "llm_reason": "",
            "llm_checked_at": "2026-12-26T00:00:00+00:00",
            "tts_ready": True,
            "tts_tier_ready": True,
            "stt_ready": True,
            "vts_ready": True,
            "in_devices": [{"name": "Mic"}],
            "vc_names": [],
        }
        call_idents: list[int] = []

        def _snap(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            call_idents.append(threading.get_ident())
            return dict(real_snap)

        monkeypatch.setattr(
            pp_mod,
            "collect_preflight_snapshot",
            _snap,
        )
        assert not hasattr(win, "_is_startup_preflight_all_ready")
        dlg = win.maybe_show_first_run_preflight()
        assert dlg is not None
        assert dlg.isVisible() is False
        assert dlg.panel.wait_for_recheck(3000) is True
        for _ in range(10):
            app.processEvents()
        # The startup probe ran off the GUI thread exactly once.
        assert len(call_idents) == 1
        assert call_idents[0] != main_ident
        assert win._open_preflight_dialog is None
        assert win._startup_preflight_shown is False
        assert win._startup_preflight_pending is None

        # Without any input device, the dialog only shows after the async snapshot.
        missing_mic = dict(real_snap, in_devices=[])
        monkeypatch.setattr(
            pp_mod,
            "collect_preflight_snapshot",
            lambda *_a, **_kw: (call_idents.append(threading.get_ident()), dict(missing_mic))[1],
        )
        dlg2 = win.maybe_show_first_run_preflight()
        assert dlg2 is not None
        assert dlg2.isVisible() is False
        assert win._startup_preflight_shown is False
        assert dlg2.panel.wait_for_recheck(3000) is True
        for _ in range(10):
            app.processEvents()
        assert len(call_idents) == 2
        assert call_idents[1] != main_ident
        assert dlg2.isVisible() is True
        assert win._startup_preflight_shown is True
        assert win.maybe_show_first_run_preflight() is None
        dlg2.close()
        dlg2.deleteLater()
    finally:
        win.close()


def test_p1_3_preflight_quick_config_single_probe_and_updates_running_chip(
    qt_app, tmp_path: Path
) -> None:
    from openvts_live.llm.sniffer import PingResult
    from openvts_live.ui.widgets.preflight_panel import drain_active_preflight_workers

    del qt_app
    _repo, win, _fake_tts = _make_window(tmp_path)
    try:
        ping_calls: list[str] = []

        def _ok_ping(**kwargs: object) -> PingResult:
            ping_calls.append(str(kwargs.get("api_key", "")))
            return PingResult(
                ok=True,
                normalized_url="https://api.deepseek.com/v1",
                message="连接成功",
            )

        dlg = win.open_preflight_dialog(exec_dialog=False)
        try:
            dlg.panel._ping_handler = _ok_ping
            dlg.panel.wait_for_recheck(3000)
            dlg.panel.llm_quick_api_key_edit.setText("sk-single-probe-1")
            dlg.panel.llm_quick_save_btn.click()
            assert dlg.panel.wait_for_llm_probe(3000) is True

            assert ping_calls == ["sk-single-probe-1"]
            assert "正常" in win.home_page.running_view.status_llm.text()
            assert win.home_page.running_view._llm_checked_at is not None

            # Inline re-test also updates RunningView chip.
            dlg.panel.llm_test_btn.click()
            assert dlg.panel.wait_for_llm_probe(3000) is True
            assert len(ping_calls) == 2
            assert "正常" in win.home_page.running_view.status_llm.text()
        finally:
            dlg.close()
            dlg.deleteLater()
            drain_active_preflight_workers(wait_ms=1500)
    finally:
        win.close()


def test_p2_2_stt_install_dialog_cancel_lifecycle_and_concurrency_guard(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtGui import QCloseEvent

    del qt_app
    _repo, win, _fake_tts = _make_window(tmp_path)
    try:
        class _FakeWorker(QObject):
            progress = Signal(str, str, int, int, str)
            completed = Signal(object)
            finished = Signal()

            def __init__(self, **_kw) -> None:
                super().__init__(None)
                self.running = False
                self.cancel_called = False

            def start(self) -> None:
                self.running = True

            def isRunning(self) -> bool:  # noqa: N802
                return self.running

            def request_cancel(self) -> None:
                self.cancel_called = True

            def deleteLater(self) -> None:  # noqa: N802
                pass

        workers: list[_FakeWorker] = []

        def _make_worker(**kw):
            w = _FakeWorker(**kw)
            workers.append(w)
            return w

        monkeypatch.setattr(win_mod, "_ModelDownloadWorker", _make_worker)

        # 1. Dialog ignores closeEvent/reject while running, shows cancelling state,
        #    and closes cleanly after worker.finished.
        dlg = win_mod._SttInstallProgressDialog(
            win, tts_dir=str(tmp_path / "tts"), stt_dir=str(tmp_path / "stt")
        )
        dlg.start_download()
        assert len(workers) == 1
        assert dlg.is_worker_running() is True

        close_ev = QCloseEvent()
        dlg.closeEvent(close_ev)
        assert close_ev.isAccepted() is False
        assert workers[0].cancel_called is True
        assert dlg.cancel_btn.isEnabled() is False
        assert "正在取消下载，请稍候" in dlg.status_label.text()

        # Late progress update does not overwrite cancelling text.
        workers[0].progress.emit("stt", "听音识别", 50, 100, "downloading")
        assert "正在取消下载，请稍候" in dlg.status_label.text()

        # reject() also blocked while running.
        dlg.reject()
        assert dlg.is_worker_running() is True

        # Finish worker -> dialog finalizes cleanly.
        workers[0].running = False
        workers[0].finished.emit()
        assert dlg.cancelled is True
        assert dlg.is_worker_running() is False
        dlg.deleteLater()

        # 2. Concurrent _prompt_direct_stt_install is blocked while one is in progress.
        spawn_count = 0

        class _LiveSttDialog:
            def __init__(self, parent=None, **_kw) -> None:
                nonlocal spawn_count
                spawn_count += 1
                self.succeeded = False
                self.deleted = False
                self._worker = _FakeWorker()
                self._worker.progress.connect(self._on_progress)
                self._worker.completed.connect(self._on_completed)
                self._worker.running = True
                # Second call happens re-entrantly while this dialog is active.
                assert win._prompt_direct_stt_install(parent=parent) is False

            def _on_progress(self, *_a) -> None:
                pass

            def _on_completed(self, *_a) -> None:
                pass

            def is_worker_running(self) -> bool:
                return self._worker.isRunning()

            def exec(self) -> int:
                return QDialog.DialogCode.Rejected

            def deleteLater(self) -> None:
                self.deleted = True

            def raise_(self) -> None:
                pass

            def activateWindow(self) -> None:
                pass

        captured_dlgs: list[_LiveSttDialog] = []

        def _make_live_dlg(parent=None, **kw):
            d = _LiveSttDialog(parent=parent, **kw)
            captured_dlgs.append(d)
            return d

        monkeypatch.setattr(win_mod, "_SttInstallProgressDialog", _make_live_dlg)
        monkeypatch.setattr(
            "openvts_live.storage.model_downloader.get_voice_model_readiness",
            lambda *_a, **_k: {"stt_all_ready": False},
        )
        assert win._prompt_direct_stt_install(parent=win) is False
        assert spawn_count == 1
        live_dlg = captured_dlgs[0]
        # Must NOT prematurely deleteLater while worker is still running!
        assert live_dlg.deleted is False
        assert win._stt_install_in_progress is True
        assert live_dlg._worker.cancel_called is True

        # Once worker finishes, cleanup & deleteLater run safely.
        live_dlg._worker.running = False
        live_dlg._worker.finished.emit()
        assert live_dlg.deleted is True
        assert win._stt_install_in_progress is False
    finally:
        win.close()


def test_w1c_model_adapter_auto_sniff_return_live_and_dirty_guard(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    _repo, win, _fake_tts = _make_window(tmp_path)
    try:
        sniffs: list[int] = []
        monkeypatch.setattr(
            win.model_adapter_page,
            "trigger_auto_sniff",
            lambda: (sniffs.append(1), True)[1],
        )

        # 「去适配」 switches to model adapter page and triggers auto sniff
        win.home_page.running_view.open_model_adapter_requested.emit()
        assert win.stackedWidget.currentWidget() is win.model_adapter_page
        assert sniffs == [1]

        # Dirty guard blocks switching away when user cancels
        monkeypatch.setattr(
            win.model_adapter_page,
            "confirm_leave_if_dirty",
            lambda: False,
        )
        win.switchTo(win.home_page)
        assert win.stackedWidget.currentWidget() is win.model_adapter_page

        # Once clean / confirmed, save_and_return_live_requested returns to home_page
        monkeypatch.setattr(
            win.model_adapter_page,
            "confirm_leave_if_dirty",
            lambda: True,
        )
        win.model_adapter_page.save_and_return_live_requested.emit()
        assert win.stackedWidget.currentWidget() is win.home_page
    finally:
        win.close()


def test_w1d_wizards_skip_choice_go_live_copy_and_persona_toast(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        # skip_choice=True enabled across all wizards opened from window.py
        assert win.home_page.wizard.is_choice_skipped() is True
        win.home_page.open_wizard()
        assert win.home_page.wizard.current_step() == 1

        p_wiz = win.persona_page.open_create_wizard(exec_dialog=False)
        assert p_wiz.is_choice_skipped() is True
        p_wiz.close()
        p_wiz.deleteLater()

        v_wiz = win.voice_page.open_create_wizard(exec_dialog=False)
        assert v_wiz.is_choice_skipped() is True
        v_wiz.close()
        v_wiz.deleteLater()

        vt_wiz = win.vault_page.open_create_wizard(exec_dialog=False)
        assert vt_wiz.is_choice_skipped() is True
        vt_wiz.close()
        vt_wiz.deleteLater()

        # preset_saved_and_go_live opens running view directly
        preset = repo.list_presets()[0]
        opened_live: list[str] = []
        monkeypatch.setattr(
            win.home_page,
            "open_running",
            lambda p: opened_live.append(p.id),
        )
        win.home_page.wizard.preset_saved_and_go_live.emit(preset)
        assert opened_live == [preset.id]

        # Cards enable show_copy=True and copy_requested clones + opens editor
        win.home_page.refresh_presets()
        assert all(c.show_copy() for c in win.home_page.gallery.cards())
        opened_edits: list[str] = []
        orig_open_edit = win.home_page.open_preset_edit_dialog
        monkeypatch.setattr(
            win.home_page,
            "open_preset_edit_dialog",
            lambda pid, **_kw: opened_edits.append(pid),
        )
        before_count = len(repo.list_presets())
        first_card = win.home_page.gallery.cards()[0]
        first_card.copy_requested.emit(first_card.asset_id)
        assert len(repo.list_presets()) == before_count + 1
        assert len(opened_edits) == 1
        assert opened_edits[0] != first_card.asset_id

        # Persona-created InfoBar offers 「用它创建预设」 and pre-selects persona in wizard
        new_persona = RolePersona(id="new_p_toast", name="测试新角色")
        repo.save_persona(new_persona)
        win.persona_page._on_persona_created(new_persona)
        btn = getattr(win.persona_page, "_last_created_persona_btn", None)
        assert btn is not None
        assert btn.text() == "用它创建预设"
        btn.click()
        assert win.stackedWidget.currentWidget() is win.home_page
        assert win.home_page.stack.currentWidget() is win.home_page.wizard
        assert win.home_page.wizard._selected_persona_id == "new_p_toast"

        # Inline persona save/create from PresetEditDialog refreshes persona page
        refreshes: list[int] = []
        orig_refresh = win.persona_page.refresh
        monkeypatch.setattr(
            win.persona_page,
            "refresh",
            lambda: (refreshes.append(1), orig_refresh()),
        )
        monkeypatch.setattr(
            win.home_page,
            "open_preset_edit_dialog",
            orig_open_edit,
        )
        edit_dlg = win.home_page.open_preset_edit_dialog(preset.id, exec_dialog=False)
        assert edit_dlg is not None
        edit_dlg.persona_saved.emit(new_persona)
        assert len(refreshes) >= 1
        edit_dlg.close()
        edit_dlg.deleteLater()
    finally:
        win.close()


def test_p2_12_unified_safe_delete_reassign_for_persona_and_vault(
    qt_app, tmp_path: Path, monkeypatch
) -> None:
    del qt_app
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        p1 = RolePersona(id="p_old", name="旧人设")
        p2 = RolePersona(id="p_new", name="新人设")
        v1 = repo.create_long_term_vault("vault_old")
        v2 = repo.create_long_term_vault("vault_new")
        repo.save_persona(p1)
        repo.save_persona(p2)
        preset = CharacterPreset(
            id="ps_ref",
            name="测试引用预设",
            persona_id="p_old",
            voice_pack_id=DEFAULT_FEMALE_VOICE_ID,
            long_term_vault_id=v1.id,
        )
        repo.save_preset(preset)

        # No-replacement state disables 「替换并删除」
        empty_dlg = _SafeDeleteReferenceDialog(
            win,
            kind_label="人设",
            target_name="旧人设",
            refs=[preset],
            replacements=[],
        )
        assert empty_dlg.replace_and_delete_btn.isEnabled() is False
        assert empty_dlg.hint_label.isHidden() is False
        empty_dlg.close()
        empty_dlg.deleteLater()

        # Reassign Persona p_old -> p_new and delete p_old cleanly
        class _AcceptReplacePersona(_SafeDeleteReferenceDialog):
            def exec(self) -> int:
                idx = self.replacement_combo.findData("p_new")
                assert idx >= 0
                self.replacement_combo.setCurrentIndex(idx)
                self._on_replace_and_delete()
                return QDialog.DialogCode.Accepted

        monkeypatch.setattr(win_mod, "_SafeDeleteReferenceDialog", _AcceptReplacePersona)
        assert win.persona_page._request_delete_persona("p_old") is True
        assert repo.get_persona("p_old") is None
        updated_preset = repo.get_preset("ps_ref")
        assert updated_preset is not None
        assert updated_preset.persona_id == "p_new"

        # Reassign Vault v1 -> v2 and delete v1 cleanly
        class _AcceptReplaceVault(_SafeDeleteReferenceDialog):
            def exec(self) -> int:
                idx = self.replacement_combo.findData(v2.id)
                assert idx >= 0
                self.replacement_combo.setCurrentIndex(idx)
                self._on_replace_and_delete()
                return QDialog.DialogCode.Accepted

        monkeypatch.setattr(win_mod, "_SafeDeleteReferenceDialog", _AcceptReplaceVault)
        assert win.vault_page._request_delete_vault(v1.id) is True
        assert repo.get_long_term_vault(v1.id) is None
        updated_preset = repo.get_preset("ps_ref")
        assert updated_preset is not None
        assert updated_preset.long_term_vault_id == v2.id

        # Jump-to-preset button emits open_preset_requested
        opened_presets: list[str] = []
        monkeypatch.setattr(
            win.home_page,
            "open_preset_edit_dialog",
            lambda pid, **_kw: opened_presets.append(pid),
        )

        class _JumpPreset(_SafeDeleteReferenceDialog):
            def exec(self) -> int:
                self._on_open_preset("ps_ref")
                return QDialog.DialogCode.Rejected

        monkeypatch.setattr(win_mod, "_SafeDeleteReferenceDialog", _JumpPreset)
        assert win.vault_page._request_delete_vault(v2.id) is False
        assert opened_presets == ["ps_ref"]
        assert repo.get_long_term_vault(v2.id) is not None
    finally:
        win.close()


def test_p2_9_speech_style_persistence_llm_checked_at_and_tool_labels(
    qt_app, tmp_path: Path
) -> None:
    del qt_app
    repo, win, _fake_tts = _make_window(tmp_path)
    try:
        # Speech style persisted via running_view signal -> config.yaml
        win.home_page.running_view.speech_style_changed.emit("cheek_puff")
        assert repo.load_config().audio.speech_style == "cheek_puff"

        # Recreated window restores persisted speech_style
        win.close()
        repo2 = AssetRepository(tmp_path / "data")
        win2 = OpenVTSMainWindow(
            repo=repo2,
            tts_service=_FakeTTSService(),  # type: ignore[arg-type]
            hardware_report=_HW_FULL,
        )
        try:
            assert win2.home_page.running_view.speech_style() == "cheek_puff"

            # LLM checked_at propagation on on_llm_probe_changed
            cfg = repo2.load_config()
            cfg.llm.provider_id = "deepseek"
            cfg.llm.base_url = "https://api.deepseek.com/v1"
            cfg.llm.api_key = "sk-test-checked-at"
            repo2.save_config(cfg)
            record_llm_probe_result(
                repo2,
                provider_id=cfg.llm.provider_id,
                protocol=cfg.llm.protocol,
                base_url=cfg.llm.base_url,
                api_key=cfg.llm.api_key,
                model=cfg.llm.chat.model,
                ok=True,
            )
            win2.home_page.on_llm_probe_changed(True)
            QApplication.processEvents()
            assert "测试" in win2.home_page.running_view.status_llm.toolTip() or (
                win2.home_page.running_view._llm_checked_at is not None
            )

            # Friendly tool action labels (no raw identifiers)
            assert _format_tool_action_label("vts_set_emotion", True) == "切换表情"
            assert _format_tool_action_label("memory_search", True) == "回忆往事"
            assert _format_tool_action_label("unknown_future_tool", True) == "做了一个动作"
            assert _format_tool_action_label("unknown_future_tool", False) == "动作未完成"
        finally:
            win2.close()
    finally:
        if win.isVisible():
            win.close()
