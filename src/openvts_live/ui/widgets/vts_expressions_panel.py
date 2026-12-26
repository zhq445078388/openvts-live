"""Reusable Qt panel for sniffing, describing, and allowlisting VTS expressions/hotkeys."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from PySide6.QtCore import Qt, QTimer, Signal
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
from openvts_live.models.vts import VTSExpressionInfo, VTSHotkeyInfo, VTSStateSnapshot
from openvts_live.ui.theme import MUTED_TEXT_STYLE, make_card
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.vts.client import VTSAPIError, VTSAuthenticationError, VTSConnectionError
from openvts_live.vts.expression_bindings import sniff_vts_expression_bindings

logger = get_logger("ui.vts_expressions_panel")

VTSReadErrorKind = Literal["not_running", "auth_failed", "no_model", "unknown"]

VTS_ERR_NOT_RUNNING_ZH = (
    "VTube Studio 未运行或未开启「启用插件 API」（默认端口 8001），"
    "请打开后点击「重新连接 VTS」。"
)
VTS_ERR_AUTH_FAILED_ZH = (
    "等待 VTube Studio 弹窗点击「允许」超时或授权被拒，"
    "请切到 VTS 确认弹窗后点击「重新连接 VTS」。"
)
VTS_ERR_NO_MODEL_ZH = (
    "已连上 VTube Studio，但当前没有加载 Live2D 模型，"
    "请先在 VTS 中加载模型后再读取。"
)
EMPTY_EXPRESSIONS_NEUTRAL_ZH = (
    "这个模型在 VTS 里还没有表情或快捷键，可以先在 VTube Studio 里添加后再读取"
)

_PERSISTENCE_OPTIONS: tuple[tuple[str, PresetExpressionPersistence, str], ...] = (
    ("保持到 AI 关掉", "persistent", "开启后会一直保持，直到 AI 主动关掉这个表情"),
    ("每次触发切换开关", "toggle", "每触发一次就在「开 / 关」之间切换一次"),
    ("播一次就恢复", "oneshot", "触发后播放一次动画或动作，结束后自动恢复"),
)


def classify_vts_read_error(
    error: BaseException | str | None = None,
    *,
    snapshot: Any | None = None,
) -> tuple[VTSReadErrorKind, str]:
    """Classify a VTS read failure into one of 3 actionable Chinese messages."""
    if snapshot is not None:
        connected = bool(getattr(snapshot, "connected", False))
        model_loaded = bool(getattr(snapshot, "model_loaded", False))
        if not connected:
            return "not_running", VTS_ERR_NOT_RUNNING_ZH
        if not model_loaded:
            if isinstance(snapshot, VTSStateSnapshot):
                auth_explicit = "authenticated" in snapshot.model_fields_set
                if auth_explicit and not snapshot.authenticated:
                    return "auth_failed", VTS_ERR_AUTH_FAILED_ZH
            elif hasattr(snapshot, "authenticated") and not snapshot.authenticated:
                return "auth_failed", VTS_ERR_AUTH_FAILED_ZH
            return "no_model", VTS_ERR_NO_MODEL_ZH

    if error is None:
        return "not_running", VTS_ERR_NOT_RUNNING_ZH

    if isinstance(error, VTSConnectionError | ConnectionRefusedError | ConnectionResetError):
        return "not_running", VTS_ERR_NOT_RUNNING_ZH
    if isinstance(error, VTSAuthenticationError):
        return "auth_failed", VTS_ERR_AUTH_FAILED_ZH
    if isinstance(error, VTSAPIError):
        api_low = f"{error.api_message} {error}".lower()
        if error.error_id == 150 or "no model" in api_low or "not loaded" in api_low:
            return "no_model", VTS_ERR_NO_MODEL_ZH
        if any(k in api_low for k in ("auth", "token", "allow", "permission", "denied", "reject")):
            return "auth_failed", VTS_ERR_AUTH_FAILED_ZH

    raw = str(error).strip()
    low = raw.lower()
    if any(
        k in low
        for k in (
            "connection refused",
            "winerror 10061",
            "failed to connect",
            "not connected",
            "未连接",
            "未运行",
            "启用插件 api",
            "plugin api",
        )
    ):
        return "not_running", VTS_ERR_NOT_RUNNING_ZH
    if any(
        k in low
        for k in (
            "authentication",
            "auth token",
            "auth_timeout",
            "waiting for allow",
            "clicked allow",
            "permission denied",
            "token rejected",
            "授权",
            "允许",
            "拒绝",
        )
    ) or (isinstance(error, TimeoutError) and "connect" not in low):
        return "auth_failed", VTS_ERR_AUTH_FAILED_ZH
    if any(
        k in low
        for k in (
            "no model",
            "model not loaded",
            "model_loaded",
            "没有加载",
            "未加载模型",
        )
    ):
        return "no_model", VTS_ERR_NO_MODEL_ZH
    if isinstance(error, OSError):
        return "not_running", VTS_ERR_NOT_RUNNING_ZH

    return "unknown", friendly_error_zh(error)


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
    had_desc: bool = False

    @property
    def preview_key(self) -> str:
        if self.expression_file:
            return f"expr:{self.expression_file.lower()}"
        return f"hk:{(self.hotkey_id or self.hotkey_name).lower()}"


class PresetExpressionsWidget(QWidget):
    """Single-source widget for sniffing VTS model expressions/hotkeys into a preset.

    Hard UX invariant:
    - Checkbox is enabled **ONLY** when the description input is non-empty.
    - Clearing the description immediately unchecks AND disables the checkbox.
    - Typing a non-empty description into an empty row auto-checks it once.
    """

    changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        sniff_fn: SniffCallable | None = None,
        show_sniff_button: bool = True,
    ) -> None:
        super().__init__(parent)
        self._vts_controller = vts_controller
        self._sniff_fn = sniff_fn
        self._show_sniff_button = show_sniff_button
        self._rows: list[_ExpressionRowWidgets] = []
        self._preview_active: dict[str, bool] = {}
        self._preview_pending: set[str] = set()
        self._sniff_task: asyncio.Task[Any] | None = None
        self._loading = False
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
        title = QLabel("模型表情 / 热键（AI 可以使用的表情）", card)
        title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        header.addWidget(title)
        header.addStretch(1)

        self.summary_label = QLabel("已读取 0 项 · 已启用 0 项", card)
        self.summary_label.setStyleSheet(MUTED_TEXT_STYLE)
        header.addWidget(self.summary_label)

        self.sniff_btn = PushButton("读取 VTS 表情", card)
        self.sniff_btn.clicked.connect(self._on_sniff_clicked)
        self.sniff_btn.setVisible(self._show_sniff_button)
        header.addWidget(self.sniff_btn)
        layout.addLayout(header)

        subtitle = QLabel(
            "填写描述后会自动勾选；只有勾选了的表情才会加入可用列表，供 AI 使用。",
            card,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(subtitle)

        self.status_label = QLabel("", card)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #4b5563; font-size: 12px;")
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
        empty_hint = (
            "暂未配置模型表情。连接 VTube Studio 并加载模型后，点击「读取 VTS 表情」。"
            if self._show_sniff_button
            else "暂未配置模型表情。连接 VTube Studio 并加载模型后，点击上方「读取当前模型」。"
        )
        self.empty_label = QLabel(empty_hint, self._list_host)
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

    def _set_status(
        self,
        message: str,
        *,
        error: bool = False,
        neutral: bool = False,
        tooltip: str = "",
    ) -> None:
        if not message:
            self.status_label.setVisible(False)
            self.status_label.clear()
            self.status_label.setToolTip("")
            return
        if error:
            color = "#b91c1c"
        elif neutral:
            color = "#4b5563"
        else:
            color = "#047857"
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.status_label.setText(message)
        self.status_label.setToolTip(tooltip)
        self.status_label.setVisible(True)

    def _is_stateful_row(self, row: _ExpressionRowWidgets) -> bool:
        return bool(row.expression_file) or row.persistence_combo.currentData() == "toggle"

    def _sync_test_button_label(self, row: _ExpressionRowWidgets) -> None:
        is_active = self._is_stateful_row(row) and self._preview_active.get(
            row.preview_key, False
        )
        row.test_btn.setText("关闭" if is_active else "试一下")

    def _update_summary(self) -> None:
        total = len(self._rows)
        enabled = sum(
            1 for r in self._rows if r.checkbox.isChecked() and r.desc_edit.text().strip()
        )
        self.summary_label.setText(f"已读取 {total} 项 · 已启用 {enabled} 项")
        self.empty_label.setVisible(total == 0)

    def _emit_changed(self) -> None:
        if not self._loading:
            self.changed.emit()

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
        checkbox.setToolTip("填写描述后自动勾选启用")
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
        persistence_combo.setMinimumWidth(128)
        target_idx = 0
        for idx, (label, value, tooltip) in enumerate(_PERSISTENCE_OPTIONS):
            persistence_combo.addItem(label, value)
            persistence_combo.setItemData(idx, tooltip, Qt.ItemDataRole.ToolTipRole)
            if value == binding.persistence:
                target_idx = idx
        persistence_combo.setCurrentIndex(target_idx)
        persistence_combo.setToolTip(_PERSISTENCE_OPTIONS[target_idx][2])
        row_layout.addWidget(persistence_combo)

        desc_edit = QLineEdit(frame)
        desc_edit.setPlaceholderText("填描述后自动勾选（告诉 AI 什么时候触发）")
        desc_edit.setText(binding.description)
        row_layout.addWidget(desc_edit, 1)

        test_btn = PushButton("试一下", frame)
        test_btn.setFixedWidth(64)
        test_btn.setToolTip("直接向当前 VTS 模型试一下此表情/热键（不影响可用列表）")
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
            had_desc=has_desc,
        )
        self._sync_test_button_label(row_obj)

        def _on_desc_changed(text: str, r: _ExpressionRowWidgets = row_obj) -> None:
            non_empty = bool(text.strip())
            if non_empty and not r.had_desc:
                r.had_desc = True
                r.checkbox.blockSignals(True)
                r.checkbox.setEnabled(True)
                r.checkbox.setChecked(True)
                r.checkbox.blockSignals(False)
            elif not non_empty:
                r.had_desc = False
                if r.checkbox.isChecked():
                    r.checkbox.blockSignals(True)
                    r.checkbox.setChecked(False)
                    r.checkbox.blockSignals(False)
                r.checkbox.setEnabled(False)
            else:
                r.checkbox.setEnabled(True)
            self._update_summary()
            self._emit_changed()

        def _on_persistence_changed(idx: int, r: _ExpressionRowWidgets = row_obj) -> None:
            if 0 <= idx < len(_PERSISTENCE_OPTIONS):
                r.persistence_combo.setToolTip(_PERSISTENCE_OPTIONS[idx][2])
            self._sync_test_button_label(r)
            self._emit_changed()

        def _on_checkbox_changed(_state: int) -> None:
            self._update_summary()
            self._emit_changed()

        desc_edit.textChanged.connect(_on_desc_changed)
        persistence_combo.currentIndexChanged.connect(_on_persistence_changed)
        checkbox.stateChanged.connect(_on_checkbox_changed)
        test_btn.clicked.connect(lambda _checked=False, r=row_obj: self._on_test_clicked(r))

        insert_pos = max(0, self._list_layout.count() - 1)
        self._list_layout.insertWidget(insert_pos, frame)
        self._rows.append(row_obj)

    def set_bindings(self, bindings: Sequence[PresetExpressionBinding]) -> None:
        """Populate the widget from saved ``PresetExpressionBinding`` entries."""
        self._loading = True
        try:
            self._clear_rows()
            for item in bindings:
                self._add_row(item)
            self._set_status("")
            self._update_summary()
        finally:
            self._loading = False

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
                _kind, msg = classify_vts_read_error(exc)
                self._set_status(f"读取失败：{msg}", error=True, tooltip=str(exc))
                return
            merged = self.apply_sniffed_bindings(expressions, hotkeys)
            if merged:
                self._set_status(f"读取完成，共 {len(merged)} 项。")
            else:
                self._set_status(EMPTY_EXPRESSIONS_NEUTRAL_ZH, neutral=True)
            return

        ctrl = self._vts_controller
        if ctrl is None:
            self._set_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running Qt/asyncio loop (e.g. standalone/offscreen test).
            self._set_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return

        if self._sniff_task is not None and not self._sniff_task.done():
            return
        self.sniff_btn.setEnabled(False)
        self._set_status("正在读取当前 VTS 模型表情…", neutral=True)

        async def _do_sniff() -> None:
            try:
                snapshot = await ctrl.get_state()
                if not snapshot.connected or not snapshot.model_loaded:
                    _kind, msg = classify_vts_read_error(snapshot=snapshot)
                    self._set_status(msg, error=True)
                    return
                merged = self.apply_sniffed_bindings(snapshot.expressions, snapshot.hotkeys)
                if merged:
                    self._set_status(f"读取完成，共 {len(merged)} 项。")
                else:
                    self._set_status(EMPTY_EXPRESSIONS_NEUTRAL_ZH, neutral=True)
            except Exception as exc:
                logger.warning("VTS expression sniff failed: %s", exc)
                _kind, msg = classify_vts_read_error(exc)
                self._set_status(msg, error=True, tooltip=str(exc))
            finally:
                QTimer.singleShot(0, lambda: self.sniff_btn.setEnabled(True))

        self._sniff_task = loop.create_task(_do_sniff())

    def _on_test_clicked(self, row: _ExpressionRowWidgets) -> None:
        ctrl = self._vts_controller
        if ctrl is None:
            self._set_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._set_status(VTS_ERR_NOT_RUNNING_ZH, error=True)
            return

        key = row.preview_key
        if key in self._preview_pending:
            return
        self._preview_pending.add(key)

        async def _do_test() -> None:
            try:
                if row.expression_file:
                    next_active = not self._preview_active.get(key, False)
                    result = await ctrl.activate_expression(
                        expression_file=row.expression_file,
                        active=next_active,
                    )
                    if isinstance(result, dict) and result.get("ok") is False:
                        reason = str(result.get("reason") or "操作未成功")
                        _kind, msg = classify_vts_read_error(reason)
                        self._set_status(f"试一下失败：{msg}", error=True, tooltip=reason)
                        return
                    self._preview_active[key] = next_active
                    self._sync_test_button_label(row)
                    action_txt = "已开启" if next_active else "已关闭"
                    self._set_status(f"{action_txt}「{row.display_name}」", neutral=not next_active)
                elif row.hotkey_id or row.hotkey_name:
                    result = await ctrl.trigger_hotkey(
                        hotkey_id_or_name=row.hotkey_id or row.hotkey_name
                    )
                    if isinstance(result, dict) and result.get("ok") is False:
                        reason = str(result.get("reason") or "操作未成功")
                        _kind, msg = classify_vts_read_error(reason)
                        self._set_status(f"试一下失败：{msg}", error=True, tooltip=reason)
                        return
                    if row.persistence_combo.currentData() == "toggle":
                        next_active = not self._preview_active.get(key, False)
                        self._preview_active[key] = next_active
                        self._sync_test_button_label(row)
                        action_txt = "已开启" if next_active else "已关闭"
                        self._set_status(
                            f"{action_txt}「{row.display_name}」", neutral=not next_active
                        )
                    else:
                        self._sync_test_button_label(row)
                        self._set_status(f"已触发「{row.display_name}」")
            except Exception as exc:
                logger.warning("VTS expression preview failed: %s", exc)
                _kind, msg = classify_vts_read_error(exc)
                self._set_status(f"试一下失败：{msg}", error=True, tooltip=str(exc))
            finally:
                self._preview_pending.discard(key)

        loop.create_task(_do_test())


__all__ = [
    "EMPTY_EXPRESSIONS_NEUTRAL_ZH",
    "PresetExpressionsWidget",
    "VTS_ERR_AUTH_FAILED_ZH",
    "VTS_ERR_NOT_RUNNING_ZH",
    "VTS_ERR_NO_MODEL_ZH",
    "classify_vts_read_error",
]
