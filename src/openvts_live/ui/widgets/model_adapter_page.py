"""Top-level 「模型适配」 page for per-VTS-model tuning profiles & expression allowlists."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QHideEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    EmotionDurationsConfig,
    FaceParamsConfig,
    VTSModelProfile,
    model_profile_id_for,
)
from openvts_live.models.vts import VTSExpressionInfo, VTSHotkeyInfo, VTSTrackingProfile
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.theme import MUTED_TEXT_STYLE, TITLE_TEXT_STYLE, make_card
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.vts_expressions_panel import (
    EMPTY_EXPRESSIONS_NEUTRAL_ZH,
    VTS_ERR_NOT_RUNNING_ZH,
    PresetExpressionsWidget,
    classify_vts_read_error,
)
from openvts_live.vts.expression_bindings import sniff_vts_expression_bindings

logger = get_logger("ui.model_adapter_page")

_EMOTION_FIELDS: tuple[tuple[str, str, float], ...] = (
    ("smile", "微笑（秒）", 5.0),
    ("happy", "开心（秒）", 4.0),
    ("sad", "难过（秒）", 4.5),
    ("angry", "生气（秒）", 3.5),
    ("surprised", "惊讶（秒）", 2.0),
    ("shy", "害羞（秒）", 3.5),
    ("thinking", "思考（秒）", 4.0),
    ("surprised_mouth_hold_sec", "惊讶张嘴保持（秒）", 0.75),
)

SniffModelResult = tuple[str, str, Sequence[VTSExpressionInfo], Sequence[VTSHotkeyInfo]]
SniffModelCallable = Callable[[], SniffModelResult]
LivePreviewCallable = Callable[[float, float], Any]

_PREVIEW_DEBOUNCE_MS = 100


class ModelAdapterPage(QWidget):
    """Per-VTS-model adapter page independent from Persona/Preset creation."""

    model_profile_saved = Signal(object)
    save_and_return_live_requested = Signal()
    reconnect_vts_requested = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        sniff_model_fn: SniffModelCallable | None = None,
        live_preview_callback: LivePreviewCallable | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("model_adapter_page")
        self.repo = repo
        self._vts_controller = vts_controller
        self._sniff_model_fn = sniff_model_fn
        self._live_preview_callback = live_preview_callback
        self._current_profile_id: str | None = None
        self._current_model_id: str = ""
        self._current_model_name: str = ""
        self._sniff_task: asyncio.Task[Any] | None = None
        self._sniff_in_progress = False
        self._loading_ui = False
        self._dirty = False
        self._duration_spins: dict[str, QDoubleSpinBox] = {}
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._push_live_preview)
        self._build_ui()
        self.refresh()

    def set_vts_controller(self, controller: Any | None) -> None:
        """Attach or update the live ``VTSController``."""
        self._vts_controller = controller
        self.expressions_widget.set_vts_controller(controller)

    def set_live_preview_callback(self, callback: LivePreviewCallable | None) -> None:
        """Attach or update an optional callback for debounced eye/mouth previews."""
        self._live_preview_callback = callback

    def has_unsaved_changes(self) -> bool:
        """Return True when sniffed data or manual edits have not been saved yet."""
        return bool(self._dirty)

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = bool(dirty)
        self.unsaved_badge.setVisible(self._dirty)

    def _mark_dirty(self) -> None:
        if not self._loading_ui:
            self._set_dirty(True)

    def _set_vts_status(
        self,
        message: str,
        *,
        error: bool = False,
        tooltip: str = "",
    ) -> None:
        self.vts_status_label.setText(message)
        self.vts_status_label.setToolTip(tooltip)
        if error:
            self.vts_status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")
        else:
            self.vts_status_label.setStyleSheet(MUTED_TEXT_STYLE)

    def confirm_leave_if_dirty(self) -> bool:
        """Guard page switches/reloads when unsaved edits exist.

        Returns True if safe to leave (clean, saved, or discarded); False to stay.
        """
        if not self._dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("有未保存的修改")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("当前模型适配有尚未保存的修改，要怎么处理？")
        save_btn = box.addButton("保存并离开", QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton("放弃修改", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return self._save_current_profile()
        if clicked is discard_btn:
            self._set_dirty(False)
            return True
        return False

    def trigger_auto_sniff(self) -> bool:
        """Public entry point for auto-reading the active VTS model (deduplicated)."""
        if self._sniff_in_progress or (
            self._sniff_task is not None and not self._sniff_task.done()
        ):
            return False
        self._on_sniff_model_clicked()
        return True

    def hideEvent(self, event: QHideEvent) -> None:
        if self._preview_timer.isActive():
            self._preview_timer.stop()
        super().hideEvent(event)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel("模型适配", self)
        title.setStyleSheet(TITLE_TEXT_STYLE)
        header.addWidget(title)

        self.unsaved_badge = QLabel("有未保存的修改", self)
        self.unsaved_badge.setStyleSheet(
            "background-color: #fef3c7; color: #b45309; font-size: 11px; "
            "font-weight: 600; padding: 2px 8px; border-radius: 10px;"
        )
        self.unsaved_badge.setVisible(False)
        header.addWidget(self.unsaved_badge)

        self.vts_status_label = QLabel(
            "请先打开 VTube Studio 并加载模型，再点「读取当前模型」",
            self,
        )
        self.vts_status_label.setWordWrap(True)
        self.vts_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        header.addWidget(self.vts_status_label, 1)

        self.reconnect_vts_btn = PushButton("重新连接 VTS", self)
        self.reconnect_vts_btn.clicked.connect(self._on_reconnect_vts_clicked)
        header.addWidget(self.reconnect_vts_btn)

        self.sniff_model_btn = PrimaryPushButton("读取当前模型", self)
        self.sniff_model_btn.clicked.connect(self._on_sniff_model_clicked)
        header.addWidget(self.sniff_model_btn)
        root.addLayout(header)

        override_note = QLabel(
            "这里按模型单独设置，会覆盖人设里的同名设置（比如睁眼大小、张嘴幅度、表情持续时间）。",
            self,
        )
        override_note.setWordWrap(True)
        override_note.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(override_note)

        # Profile selector bar
        selector_row = QHBoxLayout()
        selector_row.setSpacing(8)
        selector_row.addWidget(QLabel("已保存模型：", self))
        self.profile_combo = QComboBox(self)
        self.profile_combo.setMinimumWidth(240)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_selected)
        selector_row.addWidget(self.profile_combo, 1)

        self.delete_btn = PushButton("删除", self)
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        selector_row.addWidget(self.delete_btn)

        self.save_btn = PrimaryPushButton("保存模型适配", self)
        self.save_btn.clicked.connect(self._on_save_clicked)
        selector_row.addWidget(self.save_btn)

        self.save_and_return_btn = PushButton("保存并回到直播", self)
        self.save_and_return_btn.clicked.connect(self._on_save_and_return_clicked)
        selector_row.addWidget(self.save_and_return_btn)
        root.addLayout(selector_row)

        # Scrollable tuning body
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 4, 0)
        body_layout.setSpacing(12)

        # Card 1: Model identity & optional overrides
        tune_card, tune_layout = make_card(body, margins=(16, 14, 16, 14))
        tune_layout.setSpacing(10)

        id_form = QFormLayout()
        id_form.setSpacing(8)
        self.model_name_edit = QLineEdit(tune_card)
        self.model_name_edit.setPlaceholderText("读取后自动填写（也可手动输入）")
        self.model_name_edit.textChanged.connect(lambda _t: self._mark_dirty())
        id_form.addRow("模型名称 *", self.model_name_edit)

        self.model_id_edit = QLineEdit(tune_card)
        self.model_id_edit.setReadOnly(True)
        self.model_id_edit.setPlaceholderText("读取后自动填写")
        id_form.addRow("模型 ID", self.model_id_edit)

        self.tracking_combo = QComboBox(tune_card)
        self.tracking_combo.addItem("跟随全局", None)
        self.tracking_combo.addItem("普通（大多数模型）", "ios")
        self.tracking_combo.addItem("更细的嘴型（模型带 VBridger 参数时选）", "vbridger")
        self.tracking_combo.currentIndexChanged.connect(lambda _i: self._mark_dirty())
        id_form.addRow("面捕兼容模式（仅此模型）", self.tracking_combo)
        tune_layout.addLayout(id_form)

        # Face params override
        self.face_override_check = QCheckBox(
            "覆盖默认眼睛与嘴型参数（不勾选则跟随人设）", tune_card
        )
        self.face_override_check.toggled.connect(self._on_face_override_toggled)
        tune_layout.addWidget(self.face_override_check)

        face_row = QHBoxLayout()
        face_row.addWidget(QLabel("待机睁眼：", tune_card))
        self.eye_open_slider = QSlider(Qt.Orientation.Horizontal, tune_card)
        self.eye_open_slider.setRange(20, 100)
        self.eye_open_slider.setSingleStep(5)
        self.eye_open_slider.setValue(70)
        self.eye_open_slider.setMinimumWidth(110)
        face_row.addWidget(self.eye_open_slider)

        self.eye_open_spin = QDoubleSpinBox(tune_card)
        self.eye_open_spin.setRange(0.20, 1.00)
        self.eye_open_spin.setSingleStep(0.05)
        self.eye_open_spin.setDecimals(2)
        self.eye_open_spin.setValue(0.70)
        face_row.addWidget(self.eye_open_spin)

        face_row.addSpacing(16)
        face_row.addWidget(QLabel("张嘴缩放：", tune_card))
        self.mouth_scale_slider = QSlider(Qt.Orientation.Horizontal, tune_card)
        self.mouth_scale_slider.setRange(20, 200)
        self.mouth_scale_slider.setSingleStep(5)
        self.mouth_scale_slider.setValue(100)
        self.mouth_scale_slider.setMinimumWidth(110)
        face_row.addWidget(self.mouth_scale_slider)

        self.mouth_scale_spin = QDoubleSpinBox(tune_card)
        self.mouth_scale_spin.setRange(0.20, 2.00)
        self.mouth_scale_spin.setSingleStep(0.05)
        self.mouth_scale_spin.setDecimals(2)
        self.mouth_scale_spin.setValue(1.00)
        face_row.addWidget(self.mouth_scale_spin)
        face_row.addStretch(1)
        tune_layout.addLayout(face_row)

        self.eye_open_slider.valueChanged.connect(self._on_eye_slider_changed)
        self.eye_open_spin.valueChanged.connect(self._on_eye_spin_changed)
        self.mouth_scale_slider.valueChanged.connect(self._on_mouth_slider_changed)
        self.mouth_scale_spin.valueChanged.connect(self._on_mouth_spin_changed)

        # Emotion durations override
        self.dur_override_check = QCheckBox("覆盖表情持续时间（不勾选则跟随人设）", tune_card)
        self.dur_override_check.toggled.connect(self._on_dur_override_toggled)
        tune_layout.addWidget(self.dur_override_check)

        dur_grid = QFormLayout()
        dur_grid.setSpacing(6)
        for field_name, label, default_val in _EMOTION_FIELDS:
            spin = QDoubleSpinBox(tune_card)
            if field_name == "surprised_mouth_hold_sec":
                spin.setRange(0.0, 10.0)
                spin.setSingleStep(0.05)
                spin.setDecimals(2)
            else:
                spin.setRange(0.5, 60.0)
                spin.setSingleStep(0.5)
                spin.setDecimals(1)
            spin.setValue(default_val)
            spin.valueChanged.connect(lambda _v: self._mark_dirty())
            self._duration_spins[field_name] = spin
            dur_grid.addRow(label, spin)
        tune_layout.addLayout(dur_grid)

        self.notes_edit = QLineEdit(tune_card)
        self.notes_edit.setPlaceholderText("可选备注（如：适用皮套版本）")
        self.notes_edit.textChanged.connect(lambda _t: self._mark_dirty())
        tune_layout.addWidget(self.notes_edit)
        body_layout.addWidget(tune_card)

        # Card 2: Reusable VTS Expressions / Hotkeys allowlist panel (single read button)
        self.expressions_widget = PresetExpressionsWidget(
            body,
            vts_controller=self._vts_controller,
            show_sniff_button=False,
        )
        self.expressions_widget.changed.connect(self._mark_dirty)
        body_layout.addWidget(self.expressions_widget)
        body_layout.addStretch(1)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        self._sync_override_enabled()

    def _on_face_override_toggled(self, checked: bool) -> None:
        self._sync_override_enabled()
        self._mark_dirty()
        if checked and not self._loading_ui:
            self._schedule_live_preview()

    def _on_dur_override_toggled(self, _checked: bool) -> None:
        self._sync_override_enabled()
        self._mark_dirty()

    def _on_eye_slider_changed(self, value: int) -> None:
        fval = round(value / 100.0, 2)
        if abs(self.eye_open_spin.value() - fval) > 1e-4:
            self.eye_open_spin.blockSignals(True)
            self.eye_open_spin.setValue(fval)
            self.eye_open_spin.blockSignals(False)
        self._mark_dirty()
        self._schedule_live_preview()

    def _on_eye_spin_changed(self, value: float) -> None:
        ival = round(value * 100)
        if self.eye_open_slider.value() != ival:
            self.eye_open_slider.blockSignals(True)
            self.eye_open_slider.setValue(ival)
            self.eye_open_slider.blockSignals(False)
        self._mark_dirty()
        self._schedule_live_preview()

    def _on_mouth_slider_changed(self, value: int) -> None:
        fval = round(value / 100.0, 2)
        if abs(self.mouth_scale_spin.value() - fval) > 1e-4:
            self.mouth_scale_spin.blockSignals(True)
            self.mouth_scale_spin.setValue(fval)
            self.mouth_scale_spin.blockSignals(False)
        self._mark_dirty()
        self._schedule_live_preview()

    def _on_mouth_spin_changed(self, value: float) -> None:
        ival = round(value * 100)
        if self.mouth_scale_slider.value() != ival:
            self.mouth_scale_slider.blockSignals(True)
            self.mouth_scale_slider.setValue(ival)
            self.mouth_scale_slider.blockSignals(False)
        self._mark_dirty()
        self._schedule_live_preview()

    def _schedule_live_preview(self) -> None:
        if self._loading_ui or not self.face_override_check.isChecked():
            return
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _push_live_preview(self) -> None:
        if not self.face_override_check.isChecked():
            return
        eye = float(self.eye_open_spin.value())
        mouth = float(self.mouth_scale_spin.value())
        cb = self._live_preview_callback
        if cb is not None:
            try:
                result = cb(eye, mouth)
                if inspect.iscoroutine(result):
                    try:
                        asyncio.get_running_loop().create_task(result)
                    except RuntimeError:
                        result.close()
            except Exception as exc:
                logger.debug("Live preview callback failed: %s", exc)
            return

        ctrl = self._vts_controller
        if ctrl is None:
            return
        ready = getattr(ctrl, "is_vts_ready", None)
        if ready is False:
            return
        if ready is None and getattr(ctrl, "is_connected", None) is False:
            return
        set_fn = getattr(ctrl, "set_face_params", None)
        if not callable(set_fn):
            return
        try:
            result = set_fn(eye_open_idle=eye, mouth_open_scale=mouth)
            if inspect.iscoroutine(result):
                try:
                    asyncio.get_running_loop().create_task(result)
                except RuntimeError:
                    result.close()
        except Exception as exc:
            logger.debug("Live preview push to VTSController failed: %s", exc)

    def _sync_override_enabled(self) -> None:
        face_on = self.face_override_check.isChecked()
        self.eye_open_slider.setEnabled(face_on)
        self.eye_open_spin.setEnabled(face_on)
        self.mouth_scale_slider.setEnabled(face_on)
        self.mouth_scale_spin.setEnabled(face_on)
        dur_on = self.dur_override_check.isChecked()
        for spin in self._duration_spins.values():
            spin.setEnabled(dur_on)

    def refresh(self, *, select_id: str | None = None) -> None:
        """Reload saved ``VTSModelProfile`` list from repository.

        Preserves unsaved edits/sniffed data when called without an explicit ``select_id``.
        """
        profiles = self.repo.list_model_profiles()
        preserve_unsaved = select_id is None and self._dirty
        target_id = select_id if select_id is not None else self._current_profile_id
        self.profile_combo.blockSignals(True)
        try:
            self.profile_combo.clear()
            if not profiles:
                self.profile_combo.addItem("（尚未保存模型适配）", None)
                if not preserve_unsaved:
                    self._current_profile_id = None
                self.delete_btn.setEnabled(False)
                return
            chosen_idx = 0
            for idx, prof in enumerate(profiles):
                self.profile_combo.addItem(prof.model_name, prof.id)
                if target_id and prof.id == target_id:
                    chosen_idx = idx
            self.profile_combo.setCurrentIndex(chosen_idx)
            self.delete_btn.setEnabled(bool(self._current_profile_id) or not preserve_unsaved)
            if preserve_unsaved:
                return
            chosen_id = self.profile_combo.itemData(chosen_idx)
            if isinstance(chosen_id, str):
                chosen = self.repo.get_model_profile(chosen_id)
                if chosen is not None:
                    self._apply_profile_to_ui(chosen, mark_dirty=False)
        finally:
            self.profile_combo.blockSignals(False)

    def _on_profile_selected(self, index: int) -> None:
        if index < 0:
            return
        prof_id = self.profile_combo.itemData(index)
        if not isinstance(prof_id, str):
            return
        if prof_id == self._current_profile_id:
            return
        if self._dirty and not self.confirm_leave_if_dirty():
            self.profile_combo.blockSignals(True)
            try:
                for idx in range(self.profile_combo.count()):
                    if self.profile_combo.itemData(idx) == self._current_profile_id:
                        self.profile_combo.setCurrentIndex(idx)
                        break
            finally:
                self.profile_combo.blockSignals(False)
            return
        prof = self.repo.get_model_profile(prof_id)
        if prof is not None:
            self._apply_profile_to_ui(prof, mark_dirty=False)

    def _apply_profile_to_ui(
        self,
        profile: VTSModelProfile,
        *,
        mark_dirty: bool = False,
    ) -> None:
        self._loading_ui = True
        try:
            self._current_profile_id = profile.id
            self._current_model_id = profile.model_id
            self._current_model_name = profile.model_name
            self.model_name_edit.setText(profile.model_name)
            self.model_id_edit.setText(profile.model_id)
            self.notes_edit.setText(profile.notes)

            track_idx = 0
            for idx in range(self.tracking_combo.count()):
                if self.tracking_combo.itemData(idx) == profile.tracking_profile:
                    track_idx = idx
                    break
            self.tracking_combo.setCurrentIndex(track_idx)

            if profile.face_params is not None:
                self.face_override_check.setChecked(True)
                self.eye_open_spin.setValue(profile.face_params.eye_open_idle)
                self.eye_open_slider.setValue(round(profile.face_params.eye_open_idle * 100))
                self.mouth_scale_spin.setValue(profile.face_params.mouth_open_scale)
                self.mouth_scale_slider.setValue(
                    round(profile.face_params.mouth_open_scale * 100)
                )
            else:
                self.face_override_check.setChecked(False)
                self.eye_open_spin.setValue(0.70)
                self.eye_open_slider.setValue(70)
                self.mouth_scale_spin.setValue(1.00)
                self.mouth_scale_slider.setValue(100)

            if profile.emotion_durations is not None:
                self.dur_override_check.setChecked(True)
                for field_name, _label, default_val in _EMOTION_FIELDS:
                    val = getattr(profile.emotion_durations, field_name, default_val)
                    self._duration_spins[field_name].setValue(float(val))
            else:
                self.dur_override_check.setChecked(False)
                for field_name, _label, default_val in _EMOTION_FIELDS:
                    self._duration_spins[field_name].setValue(default_val)

            self.expressions_widget.set_bindings(profile.expressions)
            self._sync_override_enabled()
        finally:
            self._loading_ui = False
        self._set_dirty(mark_dirty)

    def build_profile(self) -> VTSModelProfile:
        """Build a validated ``VTSModelProfile`` from current form state."""
        model_name = self.model_name_edit.text().strip()
        model_id = self.model_id_edit.text().strip()
        if not model_name:
            raise ValueError("请先填写或读取 VTS 模型名称。")
        profile_id = self._current_profile_id or model_profile_id_for(model_name, model_id)
        tracking_data = self.tracking_combo.currentData()
        tracking_profile: VTSTrackingProfile | None = (
            tracking_data if tracking_data in ("ios", "vbridger") else None
        )
        face_params = (
            FaceParamsConfig(
                eye_open_idle=float(self.eye_open_spin.value()),
                mouth_open_scale=float(self.mouth_scale_spin.value()),
            )
            if self.face_override_check.isChecked()
            else None
        )
        emotion_durations = (
            EmotionDurationsConfig(
                **{k: float(spin.value()) for k, spin in self._duration_spins.items()}
            )
            if self.dur_override_check.isChecked()
            else None
        )
        return VTSModelProfile(
            id=profile_id,
            model_id=model_id,
            model_name=model_name,
            tracking_profile=tracking_profile,
            face_params=face_params,
            emotion_durations=emotion_durations,
            expressions=self.expressions_widget.get_bindings(),
            notes=self.notes_edit.text().strip(),
        )

    def apply_sniffed_model(
        self,
        *,
        model_id: str,
        model_name: str,
        expressions: Sequence[VTSExpressionInfo],
        hotkeys: Sequence[VTSHotkeyInfo],
    ) -> VTSModelProfile:
        """Populate UI from sniffed VTS model metadata, preserving prior edits."""
        existing = self.repo.find_model_profile(model_id=model_id, model_name=model_name)
        if existing is not None:
            merged = sniff_vts_expression_bindings(
                expressions, hotkeys, existing=existing.expressions
            )
            profile = existing.model_copy(
                update={
                    "model_id": model_id or existing.model_id,
                    "model_name": model_name or existing.model_name,
                    "expressions": merged,
                }
            )
        else:
            merged = sniff_vts_expression_bindings(expressions, hotkeys, existing=())
            profile = VTSModelProfile(
                id=model_profile_id_for(model_name, model_id),
                model_id=model_id,
                model_name=model_name,
                expressions=merged,
            )
        self._apply_profile_to_ui(profile, mark_dirty=True)
        if profile.expressions:
            self._set_vts_status(
                f"已读取模型：{profile.model_name}（{len(profile.expressions)} 项表情/热键）"
            )
        else:
            self._set_vts_status(
                f"已读取模型：{profile.model_name}（{EMPTY_EXPRESSIONS_NEUTRAL_ZH}）"
            )
        return profile

    def _on_reconnect_vts_clicked(self) -> None:
        self._set_vts_status("正在尝试重新连接 VTube Studio…")
        self.reconnect_vts_requested.emit()

    def _on_sniff_model_clicked(self) -> None:
        if self._sniff_in_progress or (
            self._sniff_task is not None and not self._sniff_task.done()
        ):
            return
        if self._sniff_model_fn is not None:
            self._sniff_in_progress = True
            try:
                model_id, model_name, expressions, hotkeys = self._sniff_model_fn()
            except Exception as exc:
                _kind, msg = classify_vts_read_error(exc)
                self._set_vts_status(f"读取失败：{msg}", error=True, tooltip=str(exc))
                return
            finally:
                self._sniff_in_progress = False
            self.apply_sniffed_model(
                model_id=model_id,
                model_name=model_name,
                expressions=expressions,
                hotkeys=hotkeys,
            )
            return

        ctrl = self._vts_controller
        if ctrl is None:
            self._set_vts_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._set_vts_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return

        self._sniff_in_progress = True
        self.sniff_model_btn.setEnabled(False)
        self._set_vts_status("正在读取当前 VTS 模型…")

        async def _do_sniff() -> None:
            try:
                snapshot = await ctrl.get_state()
                if not snapshot.connected or not snapshot.model_loaded:
                    _kind, msg = classify_vts_read_error(snapshot=snapshot)
                    self._set_vts_status(msg, error=True)
                    return
                m_name = (snapshot.model_name or snapshot.model_id or "").strip()
                if not m_name:
                    self._set_vts_status(
                        "已连上 VTube Studio，但未获取到当前模型名称。",
                        error=True,
                    )
                    return
                self.apply_sniffed_model(
                    model_id=(snapshot.model_id or "").strip(),
                    model_name=m_name,
                    expressions=snapshot.expressions,
                    hotkeys=snapshot.hotkeys,
                )
            except Exception as exc:
                logger.warning("Model adapter sniff failed: %s", exc)
                _kind, msg = classify_vts_read_error(exc)
                self._set_vts_status(msg, error=True, tooltip=str(exc))
            finally:
                self._sniff_in_progress = False
                QTimer.singleShot(0, lambda: self.sniff_model_btn.setEnabled(True))

        self._sniff_task = loop.create_task(_do_sniff())

    def _save_current_profile(self) -> bool:
        try:
            profile = self.build_profile()
            self.repo.save_model_profile(profile)
        except Exception as exc:
            InfoBar.error(
                title="保存失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self._current_profile_id = profile.id
        self._set_dirty(False)
        self.refresh(select_id=profile.id)
        self.model_profile_saved.emit(profile)
        InfoBar.success(
            title="已保存",
            content=f"模型适配「{profile.model_name}」已保存。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True

    def _on_save_clicked(self) -> None:
        self._save_current_profile()

    def _on_save_and_return_clicked(self) -> None:
        if self._save_current_profile():
            self.save_and_return_live_requested.emit()

    def _on_delete_clicked(self) -> None:
        if not self._current_profile_id:
            return
        profile = self.repo.get_model_profile(self._current_profile_id)
        name = (
            profile.model_name
            if profile is not None
            else self.model_name_edit.text().strip() or self._current_profile_id
        )
        if not ask_confirm(
            self,
            "删除模型适配",
            f"确定删除模型适配「{name}」吗？\n删除后将丢失该模型的参数微调与表情描述。",
            confirm_text="删除",
            cancel_text="取消",
        ):
            return
        deleted = self.repo.delete_model_profile(self._current_profile_id)
        if deleted:
            self._loading_ui = True
            try:
                self._current_profile_id = None
                self.model_name_edit.clear()
                self.model_id_edit.clear()
                self.notes_edit.clear()
                self.expressions_widget.set_bindings([])
            finally:
                self._loading_ui = False
            self._set_dirty(False)
            self.refresh()


__all__ = ["ModelAdapterPage"]
