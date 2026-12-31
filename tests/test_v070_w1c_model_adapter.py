"""Tests for Wave 1 Route C: P2-10, B1-21, P2-7 (model adapter), and B1-22 copy."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

import openvts_live.ui.widgets.model_adapter_page as page_mod
from openvts_live.models.assets import (
    PresetExpressionBinding,
    VTSModelProfile,
    model_profile_id_for,
)
from openvts_live.models.vts import VTSExpressionInfo, VTSHotkeyInfo, VTSStateSnapshot
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets.model_adapter_page import ModelAdapterPage
from openvts_live.ui.widgets.vts_expressions_panel import (
    EMPTY_EXPRESSIONS_NEUTRAL_ZH,
    VTS_ERR_AUTH_FAILED_ZH,
    VTS_ERR_NO_MODEL_ZH,
    VTS_ERR_NOT_RUNNING_ZH,
    PresetExpressionsWidget,
    classify_vts_read_error,
)
from openvts_live.vts.client import VTSAPIError, VTSAuthenticationError, VTSConnectionError


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _make_repo(tmp_path: Path) -> AssetRepository:
    return AssetRepository(tmp_path / "data")


def test_b1_21_auto_tick_copy_neutral_empty_and_single_read_button(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)

    # Embedded in ModelAdapterPage: expressions sniff_btn hidden
    adapter = ModelAdapterPage(repo)
    assert adapter.expressions_widget.sniff_btn.isHidden() is True
    assert "读取当前模型" in adapter.expressions_widget.empty_label.text()
    adapter.close()

    # Standalone: sniff_btn stays available (not hidden)
    panel = PresetExpressionsWidget(sniff_fn=lambda: ([], []))
    assert panel.sniff_btn.isHidden() is False

    # Copy checks: AI-facing wording, no old jargon
    all_labels_text = " ".join(lbl.text() for lbl in panel.findChildren(type(panel.summary_label)))
    assert "AI 可以使用的表情" in all_labels_text
    assert "可用列表" in all_labels_text
    assert "供大模型调用" not in all_labels_text
    assert "大模型白名单" not in all_labels_text

    # Empty sniff result is styled neutrally (not red error)
    panel.sniff_btn.click()
    assert panel.status_label.text() == EMPTY_EXPRESSIONS_NEUTRAL_ZH
    assert "#b91c1c" not in panel.status_label.styleSheet()

    # Persistence labels and tooltips
    panel.set_bindings(
        [
            PresetExpressionBinding(
                display_name="自定义",
                expression_file="custom.exp3.json",
                description="",
                enabled=False,
                persistence="persistent",
            )
        ]
    )
    row = panel._rows[0]
    labels = [row.persistence_combo.itemText(i) for i in range(row.persistence_combo.count())]
    assert labels == ["保持到 AI 关掉", "每次触发切换开关", "播一次就恢复"]
    for idx in range(row.persistence_combo.count()):
        assert row.persistence_combo.itemData(idx, Qt.ItemDataRole.ToolTipRole)
    assert row.persistence_combo.toolTip()
    assert "可用列表" in row.test_btn.toolTip()
    assert "大模型白名单" not in row.test_btn.toolTip()

    # Auto-tick on first non-empty description
    assert row.checkbox.isEnabled() is False
    assert row.checkbox.isChecked() is False
    row.desc_edit.setText("开心时打开")
    assert row.checkbox.isEnabled() is True
    assert row.checkbox.isChecked() is True

    # Manual uncheck is respected while editing non-empty description
    row.checkbox.setChecked(False)
    row.desc_edit.setText("开心时打开！")
    assert row.checkbox.isChecked() is False

    # Clearing unchecks & disables; re-typing auto-ticks again
    row.checkbox.setChecked(True)
    row.desc_edit.setText("   ")
    assert row.checkbox.isChecked() is False
    assert row.checkbox.isEnabled() is False
    row.desc_edit.setText("再次填写")
    assert row.checkbox.isChecked() is True
    panel.close()


def test_b1_22_model_id_readonly_and_tracking_mode_copy(tmp_path: Path) -> None:
    _app()
    adapter = ModelAdapterPage(_make_repo(tmp_path))
    assert adapter.model_id_edit.isReadOnly() is True
    assert adapter.model_id_edit.placeholderText() == "读取后自动填写"

    labels = [adapter.tracking_combo.itemText(i) for i in range(adapter.tracking_combo.count())]
    assert labels == [
        "跟随全局",
        "普通（大多数模型）",
        "更细的嘴型（模型带 VBridger 参数时选）",
    ]
    assert adapter.tracking_combo.itemData(1) == "ios"
    assert adapter.tracking_combo.itemData(2) == "vbridger"
    adapter.close()


def test_p2_10_classify_three_vts_failure_reasons() -> None:
    # 1. Not running / API off
    assert classify_vts_read_error(None) == ("not_running", VTS_ERR_NOT_RUNNING_ZH)
    assert classify_vts_read_error(VTSConnectionError("refused")) == (
        "not_running",
        VTS_ERR_NOT_RUNNING_ZH,
    )
    assert classify_vts_read_error(
        snapshot=VTSStateSnapshot(connected=False, authenticated=False, model_loaded=False)
    ) == ("not_running", VTS_ERR_NOT_RUNNING_ZH)
    assert "8001" in VTS_ERR_NOT_RUNNING_ZH
    assert "启用插件 API" in VTS_ERR_NOT_RUNNING_ZH

    # 2. Auth popup timeout / rejected
    assert classify_vts_read_error(VTSAuthenticationError("token rejected")) == (
        "auth_failed",
        VTS_ERR_AUTH_FAILED_ZH,
    )
    assert classify_vts_read_error(TimeoutError("AuthenticationTokenRequest timed out")) == (
        "auth_failed",
        VTS_ERR_AUTH_FAILED_ZH,
    )
    assert classify_vts_read_error(
        snapshot=VTSStateSnapshot(connected=True, authenticated=False, model_loaded=False)
    ) == ("auth_failed", VTS_ERR_AUTH_FAILED_ZH)
    assert "允许" in VTS_ERR_AUTH_FAILED_ZH

    # 3. Connected & authenticated, no model loaded
    assert classify_vts_read_error(
        snapshot=VTSStateSnapshot(connected=True, authenticated=True, model_loaded=False)
    ) == ("no_model", VTS_ERR_NO_MODEL_ZH)
    assert classify_vts_read_error(
        snapshot=SimpleNamespace(connected=True, model_loaded=False)
    ) == ("no_model", VTS_ERR_NO_MODEL_ZH)
    assert classify_vts_read_error(VTSAPIError(150, "No model loaded")) == (
        "no_model",
        VTS_ERR_NO_MODEL_ZH,
    )
    assert "没有加载 Live2D 模型" in VTS_ERR_NO_MODEL_ZH


@pytest.mark.asyncio
async def test_p2_10_auto_sniff_dedup_and_async_error_classification(tmp_path: Path) -> None:
    _app()
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    class _SlowCtrl:
        def __init__(self) -> None:
            self.snapshot = VTSStateSnapshot(connected=False, authenticated=False)
            self.error: Exception | None = None

        async def get_state(self) -> VTSStateSnapshot:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            if self.error is not None:
                raise self.error
            return self.snapshot

    ctrl = _SlowCtrl()
    adapter = ModelAdapterPage(_make_repo(tmp_path), vts_controller=ctrl)

    assert adapter.trigger_auto_sniff() is True
    # Duplicate call while in-flight must be ignored
    assert adapter.trigger_auto_sniff() is False
    await started.wait()
    assert calls == 1

    # 1. Not running
    release.set()
    await adapter._sniff_task  # type: ignore[misc]
    assert adapter.vts_status_label.text() == VTS_ERR_NOT_RUNNING_ZH

    # 2. Auth failed
    ctrl.error = VTSAuthenticationError("rejected by user")
    started.clear()
    assert adapter.trigger_auto_sniff() is True
    await adapter._sniff_task  # type: ignore[misc]
    assert adapter.vts_status_label.text() == VTS_ERR_AUTH_FAILED_ZH

    # 3. No model loaded
    ctrl.error = None
    ctrl.snapshot = VTSStateSnapshot(connected=True, authenticated=True, model_loaded=False)
    assert adapter.trigger_auto_sniff() is True
    await adapter._sniff_task  # type: ignore[misc]
    assert adapter.vts_status_label.text() == VTS_ERR_NO_MODEL_ZH

    adapter.close()


def test_p2_10_reconnect_and_save_and_return_signals(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    adapter = ModelAdapterPage(repo)

    reconnect_events: list[bool] = []
    return_events: list[bool] = []
    adapter.reconnect_vts_requested.connect(lambda: reconnect_events.append(True))
    adapter.save_and_return_live_requested.connect(lambda: return_events.append(True))

    adapter.reconnect_vts_btn.click()
    assert len(reconnect_events) == 1

    # Validation failure (empty model name) must NOT emit save_and_return_live_requested
    adapter.model_name_edit.clear()
    adapter.save_and_return_btn.click()
    assert return_events == []

    # Valid save emits save_and_return_live_requested and persists profile
    adapter.model_name_edit.setText("小璃测试模型")
    adapter.save_and_return_btn.click()
    assert len(return_events) == 1
    assert repo.find_model_profile(model_id="", model_name="小璃测试模型") is not None
    assert adapter.has_unsaved_changes() is False
    adapter.close()


def _pump_qt_events(duration_ms: int = 120, step_ms: int = 10) -> None:
    """Pump Qt events for a fixed wall-clock window without QTest.qWait."""
    app = QApplication.instance()
    if app is None:
        time.sleep(duration_ms / 1000.0)
        return
    deadline = time.monotonic() + duration_ms / 1000.0
    while True:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(step_ms / 1000.0, remaining))


def _wait_until(predicate: Any, *, timeout_ms: int = 5000, step_ms: int = 10) -> bool:
    """Poll a predicate while pumping events (processEvents + sleep), not QTest.qWait.

    Qt 6.12 QTest.qWait flushes QEvent::DeferredDelete on every iteration; the
    suite's accumulated deferred-delete backlog can consume the whole deadline
    before a 100ms debounce QTimer gets to fire.
    """
    app = QApplication.instance()
    deadline = time.monotonic() + timeout_ms / 1000.0
    while True:
        if app is not None:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents)
        if predicate():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(step_ms / 1000.0, remaining))


def test_p2_10_live_push_eye_mouth_debounced(tmp_path: Path) -> None:
    app = _app()
    app.processEvents()
    repo = _make_repo(tmp_path)
    pushes: list[tuple[float, float]] = []

    adapter = ModelAdapterPage(repo, live_preview_callback=lambda e, m: pushes.append((e, m)))
    adapter.show()
    adapter.face_override_check.setChecked(True)
    # Rapid slider/spin updates coalesce into a single debounced push
    adapter.eye_open_slider.setValue(60)
    adapter.eye_open_slider.setValue(55)
    adapter.mouth_scale_slider.setValue(130)
    assert adapter.eye_open_spin.value() == pytest.approx(0.55)
    assert adapter.mouth_scale_spin.value() == pytest.approx(1.30)
    assert pushes == []

    assert _wait_until(lambda: bool(pushes))
    _pump_qt_events(120)
    assert pushes == [(pytest.approx(0.55), pytest.approx(1.30))]

    # Disconnected VTSController fallback is a safe no-op
    ctrl_pushes: list[tuple[float, float]] = []

    class _MockCtrl:
        def __init__(self, ready: bool) -> None:
            self.is_vts_ready = ready

        def set_face_params(self, *, eye_open_idle: float, mouth_open_scale: float) -> None:
            ctrl_pushes.append((eye_open_idle, mouth_open_scale))

    adapter.set_live_preview_callback(None)
    offline_ctrl = _MockCtrl(ready=False)
    adapter.set_vts_controller(offline_ctrl)
    adapter.eye_open_spin.setValue(0.80)
    assert _wait_until(lambda: not adapter._preview_timer.isActive())
    assert ctrl_pushes == []

    # Ready VTSController receives debounced update
    online_ctrl = _MockCtrl(ready=True)
    adapter.set_vts_controller(online_ctrl)
    adapter.mouth_scale_spin.setValue(1.50)
    assert _wait_until(lambda: bool(ctrl_pushes))
    _pump_qt_events(120)
    assert ctrl_pushes == [(pytest.approx(0.80), pytest.approx(1.50))]
    adapter.close()
    adapter.deleteLater()


@pytest.mark.asyncio
async def test_p2_10_preview_toggle_state_and_visible_errors() -> None:
    _app()

    class _PreviewCtrl:
        def __init__(self) -> None:
            self.fail_exc: Exception | None = None
            self.fail_result: dict[str, Any] | None = None
            self.expr_calls: list[tuple[str, bool]] = []
            self.hk_calls: list[str] = []

        async def activate_expression(
            self, *, expression_file: str, active: bool = True
        ) -> dict[str, Any]:
            if self.fail_exc is not None:
                raise self.fail_exc
            if self.fail_result is not None:
                return self.fail_result
            self.expr_calls.append((expression_file, active))
            return {"ok": True}

        async def trigger_hotkey(self, *, hotkey_id_or_name: str) -> dict[str, Any]:
            if self.fail_exc is not None:
                raise self.fail_exc
            if self.fail_result is not None:
                return self.fail_result
            self.hk_calls.append(hotkey_id_or_name)
            return {"ok": True}

    ctrl = _PreviewCtrl()
    panel = PresetExpressionsWidget(vts_controller=ctrl)
    panel.set_bindings(
        [
            PresetExpressionBinding(
                display_name="星星眼",
                expression_file="stars.exp3.json",
                description="开心",
                enabled=True,
                persistence="persistent",
            ),
            PresetExpressionBinding(
                display_name="戴眼镜",
                hotkey_id="hk_glasses",
                description="切换眼镜",
                enabled=True,
                persistence="toggle",
            ),
            PresetExpressionBinding(
                display_name="挥手",
                hotkey_id="hk_wave",
                description="打招呼",
                enabled=True,
                persistence="oneshot",
            ),
        ]
    )
    expr_row, toggle_row, oneshot_row = panel._rows
    assert expr_row.test_btn.text() == "试一下"
    assert toggle_row.test_btn.text() == "试一下"
    assert oneshot_row.test_btn.text() == "试一下"

    # Toggle expression ON -> OFF
    expr_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert expr_row.test_btn.text() == "关闭"
    assert ctrl.expr_calls == [("stars.exp3.json", True)]

    expr_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert expr_row.test_btn.text() == "试一下"
    assert ctrl.expr_calls[-1] == ("stars.exp3.json", False)

    # Toggle hotkey ON -> OFF
    toggle_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert toggle_row.test_btn.text() == "关闭"

    # Oneshot hotkey stays "试一下"
    oneshot_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert oneshot_row.test_btn.text() == "试一下"

    # Exception is surfaced (never swallowed) and button state is NOT flipped
    ctrl.fail_exc = VTSConnectionError("disconnected")
    expr_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert expr_row.test_btn.text() == "试一下"
    assert "试一下失败" in panel.status_label.text()
    assert "#b91c1c" in panel.status_label.styleSheet()

    # {"ok": False} offline dict is also surfaced and does NOT flip button state
    ctrl.fail_exc = None
    ctrl.fail_result = {"ok": False, "offline": True, "reason": "VTube Studio is not connected."}
    expr_row.test_btn.click()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert expr_row.test_btn.text() == "试一下"
    assert VTS_ERR_NOT_RUNNING_ZH in panel.status_label.text()
    panel.close()


def test_p2_7_dirty_state_badge_and_confirm_leave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    saved_prof = VTSModelProfile(
        id=model_profile_id_for("SavedModel", "id_1"),
        model_id="id_1",
        model_name="SavedModel",
    )
    repo.save_model_profile(saved_prof)

    adapter = ModelAdapterPage(
        repo,
        sniff_model_fn=lambda: (
            "id_2",
            "SniffedModel",
            [VTSExpressionInfo(name="星星眼", file="stars.exp3.json")],
            [VTSHotkeyInfo(hotkey_id="hk1", name="眼镜", type="ToggleExpression")],
        ),
    )
    assert adapter.has_unsaved_changes() is False
    assert adapter.unsaved_badge.isHidden() is True
    assert adapter.confirm_leave_if_dirty() is True

    # Fresh sniff marks page dirty and shows badge
    adapter.trigger_auto_sniff()
    assert adapter.has_unsaved_changes() is True
    assert adapter.unsaved_badge.isHidden() is False

    # refresh() without explicit select_id preserves unsaved sniffed data
    adapter.refresh()
    assert adapter.model_name_edit.text() == "SniffedModel"
    assert adapter.has_unsaved_changes() is True

    # Mock 3-button QMessageBox helper to test cancel / discard / save
    choice: dict[str, str] = {"action": "cancel"}

    class _FakeBtn:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeBox:
        def __init__(self, _parent: Any = None) -> None:
            self._buttons: list[_FakeBtn] = []
            self._clicked: _FakeBtn | None = None

        def setWindowTitle(self, _t: str) -> None:
            pass

        def setIcon(self, _i: Any) -> None:
            pass

        def setText(self, _t: str) -> None:
            pass

        def addButton(self, text: str, _role: Any) -> _FakeBtn:
            btn = _FakeBtn(text)
            self._buttons.append(btn)
            return btn

        def setDefaultButton(self, _btn: Any) -> None:
            pass

        def setEscapeButton(self, _btn: Any) -> None:
            pass

        def exec(self) -> None:
            target = choice["action"]
            mapping = {"save": "保存并离开", "discard": "放弃修改", "cancel": "取消"}
            self._clicked = next(b for b in self._buttons if b.text == mapping[target])

        def clickedButton(self) -> _FakeBtn | None:
            return self._clicked

    monkeypatch.setattr(
        page_mod,
        "QMessageBox",
        type(
            "_MB",
            (),
            {
                "Icon": QMessageBox.Icon,
                "ButtonRole": QMessageBox.ButtonRole,
                "__new__": lambda cls, *a, **k: _FakeBox(*a, **k),
            },
        ),
    )

    # Cancel -> stay on page, still dirty
    choice["action"] = "cancel"
    assert adapter.confirm_leave_if_dirty() is False
    assert adapter.has_unsaved_changes() is True

    # Discard -> leave, dirty cleared
    choice["action"] = "discard"
    assert adapter.confirm_leave_if_dirty() is True
    assert adapter.has_unsaved_changes() is False

    # Manual edit marks dirty; save via confirm_leave_if_dirty persists and clears
    adapter.notes_edit.setText("版本 2.0")
    assert adapter.has_unsaved_changes() is True
    choice["action"] = "save"
    assert adapter.confirm_leave_if_dirty() is True
    assert adapter.has_unsaved_changes() is False
    assert adapter.unsaved_badge.isHidden() is True
    persisted = repo.find_model_profile(model_id="id_2", model_name="SniffedModel")
    assert persisted is not None and persisted.notes == "版本 2.0"

    # Editing expression panel also marks adapter dirty
    adapter.expressions_widget._rows[0].desc_edit.setText("非常惊喜")
    assert adapter.has_unsaved_changes() is True
    adapter.close()
