"""Reusable Qt panel for sniffing, describing, and allowlisting VTS expressions/hotkeys."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    PresetExpressionBinding,
    PresetExpressionPersistence,
)
from openvts_live.models.vts import VTSExpressionInfo, VTSHotkeyInfo
from openvts_live.ui.theme import MUTED_TEXT_STYLE, make_card
from openvts_live.vts.expression_bindings import sniff_vts_expression_bindings

logger = get_logger("ui.vts_expressions_panel")

_PERSISTENCE_OPTIONS: tuple[tuple[str, PresetExpressionPersistence], ...] = (
    ("持续开关", "persistent"),
    ("持续切换", "toggle"),
    ("单次播放", "oneshot"),
)

SniffResult = tuple[Sequence[VTSExpressionInfo], Sequence[VTSHotkeyInfo]]
SniffCallable = Callable[[], SniffResult]


@dataclass
class _ExpressionRowWidgets:
    frame: QFrame
    checkbox: QCheckBox
    name_label: QLabel
    badge_label: QLabel
    persistence_combo: QComboBox
    desc_edit: QLineEdit
    test_btn: PushButton
    display_name: str
    expression_file: str
    hotkey_id: str
    hotkey_name: str


class PresetExpressionsWidget(QWidget):
    """Single-source widget for sniffing VTS model expressions/hotkeys into a preset.

    Hard UX invariant:
    - Checkbox is enabled **ONLY** when the description input is non-empty.
    - Clearing the description immediately unchecks AND disables the checkbox.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        sniff_fn: SniffCallable | None = None,
    ) -> None:
        super().__init__(parent)
        self._vts_controller = vts_controller
        self._sniff_fn = sniff_fn
        self._rows: list[_ExpressionRowWidgets] = []
        self._preview_active: dict[str, bool] = {}
        self._sniff_task: asyncio.Task[Any] | None = None
        self._build_ui()
        self._update_summary()

    def set_vts_controller(self, controller: Any | None) -> None:
        """Attach or update the live ``VTSController`` used for sniffing and preview."""
        self._vts_controller = controller

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        card, layout = make_card(self, margins=(14, 12, 14, 12))
        layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("模型表情 / 热键（供大模型调用）", card)
        title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        header.addWidget(title)
        header.addStretch(1)

        self.summary_label = QLabel("已读取 0 项 · 已启用 0 项", card)
        self.summary_label.setStyleSheet(MUTED_TEXT_STYLE)
        header.addWidget(self.summary_label)

        self.sniff_btn = PushButton("读取 VTS 表情", card)
        self.sniff_btn.clicked.connect(self._on_sniff_clicked)
        header.addWidget(self.sniff_btn)
        layout.addLayout(header)

        subtitle = QLabel(
            "只有填写了描述的表情才能勾选；只有勾选了的表情才会开放给大模型调用。",
            card,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(subtitle)

        self.status_label = QLabel("", card)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #b45309; font-size: 12px;")
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)

        self.scroll = QScrollArea(card)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setMinimumHeight(140)
        self.scroll.setMaximumHeight(260)

        self._list_host = QWidget(self.scroll)
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 4, 0)
        self._list_layout.setSpacing(6)
        self.empty_label = QLabel(
            "暂未配置模型表情。连接 VTube Studio 并加载模型后，点击「读取 VTS 表情」。",
            self._list_host,
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(MUTED_TEXT_STYLE)
        self._list_layout.addWidget(self.empty_label)
        self._list_layout.addStretch(1)

        self.scroll.setWidget(self._list_host)
        layout.addWidget(self.scroll)
        root.addWidget(card)

    def _clear_rows(self) -> None:
        for row in self._rows:
            self._list_layout.removeWidget(row.frame)
            row.frame.deleteLater()
        self._rows.clear()

    def _set_status(self, message: str, *, error: bool = False) -> None:
        if not message:
            self.status_label.setVisible(False)
            self.status_label.clear()
            return
        color = "#b91c1c" if error else "#047857"
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.status_label.setText(message)
        self.status_label.setVisible(True)

    def _update_summary(self) -> None:
        total = len(self._rows)
        enabled = sum(
            1 for r in self._rows if r.checkbox.isChecked() and r.desc_edit.text().strip()
        )
        self.summary_label.setText(f"已读取 {total} 项 · 已启用 {enabled} 项")
        self.empty_label.setVisible(total == 0)

    def _add_row(self, binding: PresetExpressionBinding) -> None:
        frame = QFrame(self._list_host)
        frame.setStyleSheet(
            "QFrame { background-color: #f9fafb; border: 1px solid #e5e7eb; "
            "border-radius: 6px; }"
        )
        row_layout = QHBoxLayout(frame)
        row_layout.setContentsMargins(8, 6, 8, 6)
        row_layout.setSpacing(6)

        has_desc = bool(binding.description.strip())
        checkbox = QCheckBox(frame)
        checkbox.setEnabled(has_desc)
        checkbox.setChecked(bool(binding.enabled and has_desc))
        checkbox.setToolTip("填写描述后才可勾选启用")
        row_layout.addWidget(checkbox)

        name_label = QLabel(binding.display_name, frame)
        name_label.setStyleSheet(
            "font-weight: 600; color: #111827; border: none; background: transparent;"
        )
        name_label.setMinimumWidth(84)
        row_layout.addWidget(name_label)

        is_expr = bool(binding.expression_file)
        badge_label = QLabel("表情" if is_expr else "热键", frame)
        badge_style = (
            "background-color: #dbeafe; color: #1d4ed8;"
            if is_expr
            else "background-color: #fef3c7; color: #b45309;"
        )
        badge_label.setStyleSheet(
            f"{badge_style} font-size: 11px; padding: 1px 6px; "
            "border-radius: 4px; border: none;"
        )
        row_layout.addWidget(badge_label)

        persistence_combo = QComboBox(frame)
        persistence_combo.setMinimumWidth(82)
        target_idx = 0
        for idx, (label, value) in enumerate(_PERSISTENCE_OPTIONS):
            persistence_combo.addItem(label, value)
            if value == binding.persistence:
                target_idx = idx
        persistence_combo.setCurrentIndex(target_idx)
        row_layout.addWidget(persistence_combo)

        desc_edit = QLineEdit(frame)
        desc_edit.setPlaceholderText("填描述后才可勾选（告诉大模型什么时候触发）")
        desc_edit.setText(binding.description)
        row_layout.addWidget(desc_edit, 1)

        test_btn = PushButton("试触", frame)
        test_btn.setFixedWidth(52)
        test_btn.setToolTip("直接向当前 VTS 模型试触此表情/热键（不影响大模型白名单）")
        row_layout.addWidget(test_btn)

        row_obj = _ExpressionRowWidgets(
            frame=frame,
            checkbox=checkbox,
            name_label=name_label,
            badge_label=badge_label,
            persistence_combo=persistence_combo,
            desc_edit=desc_edit,
            test_btn=test_btn,
            display_name=binding.display_name,
            expression_file=binding.expression_file,
            hotkey_id=binding.hotkey_id,
            hotkey_name=binding.hotkey_name,
        )

        def _on_desc_changed(text: str, r: _ExpressionRowWidgets = row_obj) -> None:
            non_empty = bool(text.strip())
            if not non_empty and r.checkbox.isChecked():
                r.checkbox.blockSignals(True)
                r.checkbox.setChecked(False)
                r.checkbox.blockSignals(False)
            r.checkbox.setEnabled(non_empty)
            self._update_summary()

        desc_edit.textChanged.connect(_on_desc_changed)
        checkbox.stateChanged.connect(lambda _state: self._update_summary())
        test_btn.clicked.connect(lambda _checked=False, r=row_obj: self._on_test_clicked(r))

        insert_pos = max(0, self._list_layout.count() - 1)
        self._list_layout.insertWidget(insert_pos, frame)
        self._rows.append(row_obj)

    def set_bindings(self, bindings: Sequence[PresetExpressionBinding]) -> None:
        """Populate the widget from saved ``PresetExpressionBinding`` entries."""
        self._clear_rows()
        for item in bindings:
            self._add_row(item)
        self._set_status("")
        self._update_summary()

    def get_bindings(self) -> list[PresetExpressionBinding]:
        """Collect current rows as validated ``PresetExpressionBinding`` objects."""
        out: list[PresetExpressionBinding] = []
        for row in self._rows:
            desc = row.desc_edit.text().strip()
            enabled = bool(row.checkbox.isChecked() and desc)
            persistence_val = str(row.persistence_combo.currentData() or "persistent")
            if persistence_val not in ("persistent", "toggle", "oneshot"):
                persistence_val = "persistent"
            out.append(
                PresetExpressionBinding(
                    display_name=row.display_name,
                    expression_file=row.expression_file,
                    hotkey_id=row.hotkey_id,
                    hotkey_name=row.hotkey_name,
                    description=desc,
                    enabled=enabled,
                    persistence=persistence_val,  # type: ignore[arg-type]
                )
            )
        return out

    def apply_sniffed_bindings(
        self,
        expressions: Sequence[VTSExpressionInfo],
        hotkeys: Sequence[VTSHotkeyInfo],
    ) -> list[PresetExpressionBinding]:
        """Merge freshly sniffed VTS expressions/hotkeys while preserving user edits."""
        merged = sniff_vts_expression_bindings(
            expressions,
            hotkeys,
            existing=self.get_bindings(),
        )
        self.set_bindings(merged)
        return merged

    def _on_sniff_clicked(self) -> None:
        if self._sniff_fn is not None:
            try:
                expressions, hotkeys = self._sniff_fn()
            except Exception as exc:
                self._set_status(f"读取失败：{exc}", error=True)
                return
            merged = self.apply_sniffed_bindings(expressions, hotkeys)
            if merged:
                self._set_status(f"读取完成，共 {len(merged)} 项。")
            else:
                self._set_status("当前模型未返回任何表情或热键。", error=True)
            return

        ctrl = self._vts_controller
        if ctrl is None:
            self._set_status("请先打开 VTube Studio 并加载模型后再读取。", error=True)
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running Qt/asyncio loop (e.g. standalone/offscreen test).
            self._set_status("请先打开 VTube Studio 并加载模型后再读取。", error=True)
            return

        if self._sniff_task is not None and not self._sniff_task.done():
            return
        self.sniff_btn.setEnabled(False)
        self._set_status("正在读取当前 VTS 模型表情…")

        async def _do_sniff() -> None:
            try:
                snapshot = await ctrl.get_state()
                if not snapshot.connected or not snapshot.model_loaded:
                    self._set_status("请先打开 VTube Studio 并加载模型后再读取。", error=True)
                    return
                merged = self.apply_sniffed_bindings(snapshot.expressions, snapshot.hotkeys)
                if merged:
                    self._set_status(f"读取完成，共 {len(merged)} 项。")
                else:
                    self._set_status("当前模型未返回任何表情或热键。", error=True)
            except Exception as exc:
                logger.warning("VTS expression sniff failed: %s", exc)
                self._set_status("请先打开 VTube Studio 并加载模型后再读取。", error=True)
            finally:
                QTimer.singleShot(0, lambda: self.sniff_btn.setEnabled(True))

        self._sniff_task = loop.create_task(_do_sniff())

    def _on_test_clicked(self, row: _ExpressionRowWidgets) -> None:
        ctrl = self._vts_controller
        if ctrl is None:
            self._set_status("请先连接 VTube Studio 后再试触。", error=True)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._set_status("请先连接 VTube Studio 后再试触。", error=True)
            return

        async def _do_test() -> None:
            with contextlib.suppress(Exception):
                if row.expression_file:
                    key = row.expression_file.lower()
                    next_active = not self._preview_active.get(key, False)
                    await ctrl.activate_expression(
                        expression_file=row.expression_file,
                        active=next_active,
                    )
                    self._preview_active[key] = next_active
                elif row.hotkey_id or row.hotkey_name:
                    await ctrl.trigger_hotkey(
                        hotkey_id_or_name=row.hotkey_id or row.hotkey_name
                    )

        loop.create_task(_do_test())


__all__ = ["PresetExpressionsWidget"]
