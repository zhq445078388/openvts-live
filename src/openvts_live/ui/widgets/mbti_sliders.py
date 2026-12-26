"""Standalone Windows 11 Fluent MBTI 0-100 bidirectional decision-logic sliders widget."""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from openvts_live.models.mbti import (
    MBTI_DIMENSIONS,
    MBTI_TEMPLATES,
    build_mbti_prompt_block,
    compute_mbti_code,
    describe_mbti_behavior,
    dominant_letter,
)
from openvts_live.models.mbti import clamp_mbti_value as _clamp_val
from openvts_live.models.mbti import normalize_mbti_values as _normalize_values
from openvts_live.ui.theme import CARD_STYLE, MUTED_TEXT_STYLE


def _hex_soft_bg(hex_color: str) -> str:
    color = QColor(hex_color)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, 0.12)"


def _hex_soft_border(hex_color: str) -> str:
    color = QColor(hex_color)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, 0.35)"


def format_mbti_readout(dim: Mapping[str, str], value: int) -> str:
    """Plain-language readout such as ``偏内向 72%`` (``均衡 50%`` at the midpoint)."""
    val = _clamp_val(value)
    if val == 50:
        return "均衡 50%"
    if val < 50:
        return f"偏{dim['left_label']} {100 - val}%"
    return f"偏{dim['right_label']} {val}%"


class _BidirectionalAxisSlider(QSlider):
    """Custom-painted 0-100 horizontal slider with midpoint tick and center-out accent fill."""

    def __init__(self, accent: str, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._accent = QColor(accent)
        self._hovered = False
        self._pressed = False
        self._muted = False
        self.setRange(0, 100)
        self.setValue(50)
        self.setSingleStep(1)
        self.setPageStep(5)
        self.setMinimumHeight(28)
        self.setMinimumWidth(140)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_muted(self, muted: bool) -> None:
        """Paint in grey (MBTI off) while staying draggable so a drag can switch it on."""
        if self._muted != bool(muted):
            self._muted = bool(muted)
            self.update()

    def is_muted(self) -> bool:
        return self._muted

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        enabled = self.isEnabled() and not self._muted
        pad_x = 11.0
        track_w = max(10.0, float(self.width()) - pad_x * 2.0)
        cy = float(self.height()) / 2.0
        track_h = 6.0
        mid_x = pad_x + track_w * 0.5
        ratio = float(self.value() - self.minimum()) / float(
            max(1, self.maximum() - self.minimum())
        )
        thumb_x = pad_x + track_w * ratio

        # Base groove
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#e5e7eb" if enabled else "#f1f5f9"))
        painter.drawRoundedRect(
            QRectF(pad_x, cy - track_h / 2.0, track_w, track_h), 3.0, 3.0
        )

        # Center-out accent segment
        if self.value() != 50:
            fill_left = min(mid_x, thumb_x)
            fill_w = abs(thumb_x - mid_x)
            fill_color = QColor(self._accent) if enabled else QColor("#cbd5e1")
            painter.setBrush(fill_color)
            painter.drawRoundedRect(
                QRectF(fill_left, cy - track_h / 2.0, fill_w, track_h), 3.0, 3.0
            )

        # Center midpoint tick mark at 50
        tick_pen = QPen(QColor("#94a3b8" if enabled else "#cbd5e1"), 1.6)
        tick_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(tick_pen)
        painter.drawLine(QPointF(mid_x, cy - 8.5), QPointF(mid_x, cy + 8.5))

        # Subtle hover/active halo behind thumb
        if self.isEnabled() and (self._hovered or self._pressed):
            halo = QColor(self._accent)
            halo.setAlpha(46 if self._pressed else 30)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(QPointF(thumb_x, cy), 12.5, 12.5)

        # Thumb circle
        ring_color = self._accent if enabled else QColor("#94a3b8")
        painter.setPen(QPen(ring_color, 2.4))
        painter.setBrush(QColor("#ffffff"))
        thumb_r = 8.5 if not self._pressed else 7.8
        painter.drawEllipse(QPointF(thumb_x, cy), thumb_r, thumb_r)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._pressed = True
            self._set_value_from_x(event.position().x())
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._pressed and self.isEnabled():
            self._set_value_from_x(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._pressed:
            self._pressed = False
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _set_value_from_x(self, x_pos: float) -> None:
        pad_x = 11.0
        track_w = max(1.0, float(self.width()) - pad_x * 2.0)
        ratio = max(0.0, min(1.0, (x_pos - pad_x) / track_w))
        val = int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))
        self.setValue(val)


class _PoleBadge(QWidget):
    """Compact pole indicator showing bold letter badge + Chinese pole name."""

    def __init__(
        self,
        code: str,
        label: str,
        hint: str,
        accent: str,
        *,
        align_right: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._code = code
        self._accent = accent
        self.setFixedWidth(74)
        self.setToolTip(f"{code} · {label}：{hint}")

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.code_label = QLabel(code, self)
        self.code_label.setFixedSize(22, 22)
        self.code_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.text_label = QLabel(label, self)
        self.text_label.setAlignment(
            (Qt.AlignmentFlag.AlignRight if align_right else Qt.AlignmentFlag.AlignLeft)
            | Qt.AlignmentFlag.AlignVCenter
        )

        if align_right:
            row.addWidget(self.text_label, 1)
            row.addWidget(self.code_label)
        else:
            row.addWidget(self.code_label)
            row.addWidget(self.text_label, 1)

        self.set_active(False, enabled=True)

    def set_active(self, active: bool, *, enabled: bool = True) -> None:
        if not enabled:
            self.code_label.setStyleSheet(
                "background-color: #f3f4f6; color: #9ca3af; border: none; "
                "border-radius: 6px; font-size: 12px; font-weight: 700;"
            )
            self.text_label.setStyleSheet(
                "color: #9ca3af; font-size: 12px; font-weight: 500; background: transparent;"
            )
            return

        if active:
            self.code_label.setStyleSheet(
                f"background-color: {self._accent}; color: #ffffff; border: none; "
                "border-radius: 6px; font-size: 12px; font-weight: 700;"
            )
            self.text_label.setStyleSheet(
                "color: #111827; font-size: 12px; font-weight: 600; background: transparent;"
            )
        else:
            self.code_label.setStyleSheet(
                f"background-color: {_hex_soft_bg(self._accent)}; color: {self._accent}; "
                "border: none; border-radius: 6px; font-size: 12px; font-weight: 600;"
            )
            self.text_label.setStyleSheet(
                "color: #6b7280; font-size: 12px; font-weight: 500; background: transparent;"
            )


class _TemplateComboBox(QComboBox):
    """QComboBox with a crisp anti-aliased Fluent chevron unaffected by OS bevel styles."""

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = QColor("#6b7280" if self.isEnabled() else "#9ca3af")
        pen = QPen(color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        cx = float(self.width()) - 14.0
        cy = float(self.height()) / 2.0 + 0.5
        painter.drawLine(QPointF(cx - 4.0, cy - 2.0), QPointF(cx, cy + 2.0))
        painter.drawLine(QPointF(cx, cy + 2.0), QPointF(cx + 4.0, cy - 2.0))


class MBTISlidersWidget(QWidget):
    """Compact Fluent widget with four 0-100 bidirectional MBTI decision-logic sliders."""

    values_changed = Signal(dict)
    enabled_changed = Signal(bool)

    def __init__(
        self,
        initial_values: Mapping[str, int] | None = None,
        *,
        mbti_enabled: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumWidth(480)
        self._values: dict[str, int] = _normalize_values(initial_values or {})
        self._mbti_enabled = mbti_enabled
        self._updating = False

        self._sliders: dict[str, _BidirectionalAxisSlider] = {}
        self._left_poles: dict[str, _PoleBadge] = {}
        self._right_poles: dict[str, _PoleBadge] = {}
        self._readout_labels: dict[str, QLabel] = {}

        self._build_ui()
        self._sync_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        card = QFrame(self)
        card.setObjectName("SurfaceCard")
        card.setStyleSheet(CARD_STYLE)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 16, 18, 16)
        card_layout.setSpacing(12)

        # Header row 1: Title + live MBTI code pill + quick template selector
        header_top = QHBoxLayout()
        header_top.setSpacing(10)

        title = QLabel("处事逻辑（MBTI 比例尺）", card)
        title.setStyleSheet(
            "color: #111827; font-size: 14px; font-weight: 600; background: transparent;"
        )
        header_top.addWidget(title)

        self.code_pill = QLabel("均衡型", card)
        self.code_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.code_pill.setFixedHeight(24)
        self.code_pill.setMinimumWidth(58)
        header_top.addWidget(self.code_pill)

        header_top.addStretch(1)

        self.template_combo = _TemplateComboBox(card)
        self.template_combo.setMinimumWidth(148)
        self.template_combo.setFixedHeight(30)
        self.template_combo.addItem("套用性格模板…")
        for name, _ in MBTI_TEMPLATES:
            self.template_combo.addItem(name)
        self.template_combo.setStyleSheet(
            "QComboBox {"
            " background-color: #ffffff;"
            " color: #374151;"
            " border: 1px solid #d1d5db;"
            " border-radius: 6px;"
            " padding: 0px 26px 0px 10px;"
            " font-size: 12px;"
            "}"
            "QComboBox:hover { border-color: #7c3aed; }"
            "QComboBox:disabled { background-color: #f3f4f6; color: #9ca3af; }"
            "QComboBox::drop-down {"
            " subcontrol-origin: padding;"
            " subcontrol-position: top right;"
            " width: 22px;"
            " border: none;"
            " background: transparent;"
            "}"
        )
        self.template_combo.currentIndexChanged.connect(self._on_template_selected)
        header_top.addWidget(self.template_combo)
        card_layout.addLayout(header_top)

        # Header row 2: Helpful caption + enable toggle
        header_sub = QHBoxLayout()
        header_sub.setSpacing(8)
        hint = QLabel(
            "拖动比例尺调节左右倾向（50 为居中均衡）；拖动或套用模板会自动启用。", card
        )
        hint.setStyleSheet(MUTED_TEXT_STYLE + " background: transparent;")
        hint.setWordWrap(True)
        header_sub.addWidget(hint, 1)

        self.enable_checkbox = QCheckBox("启用 MBTI 处事倾向", card)
        self.enable_checkbox.setChecked(self._mbti_enabled)
        self.enable_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.enable_checkbox.setStyleSheet(
            "QCheckBox { color: #374151; font-size: 12px; font-weight: 500; spacing: 6px; }"
        )
        self.enable_checkbox.toggled.connect(self._on_enable_toggled)
        header_sub.addWidget(self.enable_checkbox)
        card_layout.addLayout(header_sub)

        # Hairline divider
        divider = QFrame(card)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: #f1f5f9; border: none;")
        card_layout.addWidget(divider)

        # Four bidirectional slider rows
        self.rows_container = QWidget(card)
        self.rows_container.setStyleSheet("background: transparent;")
        rows_layout = QVBoxLayout(self.rows_container)
        rows_layout.setContentsMargins(0, 2, 0, 2)
        rows_layout.setSpacing(10)

        for dim in MBTI_DIMENSIONS:
            key = dim["key"]
            accent = dim["accent"]
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(10)

            left_pole = _PoleBadge(
                dim["left_code"],
                dim["left_label"],
                dim["left_hint"],
                accent,
                align_right=False,
                parent=self.rows_container,
            )
            self._left_poles[key] = left_pole
            row.addWidget(left_pole)

            slider = _BidirectionalAxisSlider(accent, self.rows_container)
            slider.setValue(self._values[key])
            slider.valueChanged.connect(lambda val, k=key: self._on_slider_changed(k, val))
            self._sliders[key] = slider
            row.addWidget(slider, 1)

            right_pole = _PoleBadge(
                dim["right_code"],
                dim["right_label"],
                dim["right_hint"],
                accent,
                align_right=True,
                parent=self.rows_container,
            )
            self._right_poles[key] = right_pole
            row.addWidget(right_pole)

            readout = QLabel("均衡 50%", self.rows_container)
            readout.setFixedWidth(104)
            readout.setFixedHeight(24)
            readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._readout_labels[key] = readout
            row.addWidget(readout)

            rows_layout.addLayout(row)

        card_layout.addWidget(self.rows_container)

        # Bottom live plain-language behavior card
        self.behavior_card = QFrame(card)
        self.behavior_card.setObjectName("MbtiBehaviorCard")
        self.behavior_card.setStyleSheet(
            "QFrame#MbtiBehaviorCard {"
            " background-color: #f8f7ff;"
            " border: 1px solid #e9d5ff;"
            " border-radius: 10px;"
            "}"
        )
        behavior_layout = QHBoxLayout(self.behavior_card)
        behavior_layout.setContentsMargins(14, 10, 14, 10)
        behavior_layout.setSpacing(6)

        self.behavior_label = QLabel("", self.behavior_card)
        self.behavior_label.setWordWrap(True)
        self.behavior_label.setStyleSheet(
            "color: #4c1d95; font-size: 12px; line-height: 1.5; "
            "border: none; background: transparent;"
        )
        behavior_layout.addWidget(self.behavior_label, 1)
        card_layout.addWidget(self.behavior_card)

        outer.addWidget(card)

    def _on_slider_changed(self, key: str, value: int) -> None:
        if self._updating:
            return
        self._values[key] = _clamp_val(value)
        if not self._mbti_enabled:
            # First real user drag/keyboard change switches MBTI on (no dead controls).
            self.set_mbti_enabled(True)
        self._sync_ui()
        self.values_changed.emit(self.get_values())

    def _on_template_selected(self, index: int) -> None:
        if self._updating or index <= 0:
            return
        template_idx = index - 1
        if 0 <= template_idx < len(MBTI_TEMPLATES):
            _, tpl_values = MBTI_TEMPLATES[template_idx]
            if not self._mbti_enabled:
                self.set_mbti_enabled(True)
            self.set_values(tpl_values, emit=True)
        # Return combo to placeholder prompt so the same template can be re-applied cleanly
        self._updating = True
        self.template_combo.setCurrentIndex(0)
        self._updating = False

    def _on_enable_toggled(self, checked: bool) -> None:
        if self._updating:
            return
        self._mbti_enabled = checked
        self._sync_ui()
        self.enabled_changed.emit(checked)

    def _sync_ui(self) -> None:
        enabled = self._mbti_enabled
        # Controls stay usable while MBTI is off; touching them switches it on.
        self.template_combo.setEnabled(True)
        self._updating = True
        self.enable_checkbox.setChecked(enabled)
        self._updating = False

        code = compute_mbti_code(self._values)
        if enabled:
            pill_text = "均衡型" if code == "均衡" else code
            self.code_pill.setText(pill_text)
            self.code_pill.setStyleSheet(
                "background-color: #ede9fe; color: #6d28d9; border: 1px solid #ddd6fe; "
                "border-radius: 12px; padding: 0px 10px; font-size: 12px; font-weight: 700;"
            )
        else:
            self.code_pill.setText("已停用")
            self.code_pill.setStyleSheet(
                "background-color: #f3f4f6; color: #9ca3af; border: 1px solid #e5e7eb; "
                "border-radius: 12px; padding: 0px 10px; font-size: 12px; font-weight: 600;"
            )

        for dim in MBTI_DIMENSIONS:
            key = dim["key"]
            accent = dim["accent"]
            val = self._values[key]

            slider = self._sliders[key]
            self._updating = True
            slider.setValue(val)
            self._updating = False
            slider.setEnabled(True)
            slider.set_muted(not enabled)

            self._left_poles[key].set_active(val < 50, enabled=enabled)
            self._right_poles[key].set_active(val > 50, enabled=enabled)

            readout = self._readout_labels[key]
            if val == 50:
                readout.setText("均衡 50%")
                readout.setStyleSheet(
                    "background-color: #f3f4f6; color: #6b7280; border: none; "
                    "border-radius: 12px; padding: 0px 8px; font-size: 11px; font-weight: 500;"
                )
            else:
                readout.setText(format_mbti_readout(dim, val))
                if enabled:
                    readout.setStyleSheet(
                        f"background-color: {_hex_soft_bg(accent)}; color: {accent}; "
                        f"border: 1px solid {_hex_soft_border(accent)}; "
                        "border-radius: 12px; padding: 0px 8px; font-size: 11px; font-weight: 600;"
                    )
                else:
                    readout.setStyleSheet(
                        "background-color: #f3f4f6; color: #9ca3af; border: none; "
                        "border-radius: 12px; padding: 0px 8px; font-size: 11px; font-weight: 500;"
                    )

        if enabled:
            self.behavior_card.setStyleSheet(
                "QFrame#MbtiBehaviorCard {"
                " background-color: #f8f7ff;"
                " border: 1px solid #e9d5ff;"
                " border-radius: 10px;"
                "}"
            )
            desc = describe_mbti_behavior(self._values)
            self.behavior_label.setText(f"<b>当前处事逻辑：</b>{desc}")
            self.behavior_label.setStyleSheet(
                "color: #4c1d95; font-size: 12px; line-height: 1.5; "
                "border: none; background: transparent;"
            )
        else:
            self.behavior_card.setStyleSheet(
                "QFrame#MbtiBehaviorCard {"
                " background-color: #f9fafb;"
                " border: 1px solid #e5e7eb;"
                " border-radius: 10px;"
                "}"
            )
            self.behavior_label.setText(
                "未启用 MBTI 处事倾向，当前完全按手动编写的人设描述来回应。"
                "拖动上面任意一条比例尺即可启用。"
            )
            self.behavior_label.setStyleSheet(
                "color: #6b7280; font-size: 12px; line-height: 1.5; "
                "border: none; background: transparent;"
            )

    def get_values(self) -> dict[str, int]:
        """Return a copy of the four clamped 0-100 dimension values."""
        return dict(self._values)

    def set_values(self, values: Mapping[str, int], *, emit: bool = False) -> None:
        """Set slider values (clamped to 0-100), optionally emitting ``values_changed``."""
        updated = _normalize_values({**self._values, **values})
        changed = updated != self._values
        self._values = updated
        self._sync_ui()
        if emit and changed:
            self.values_changed.emit(self.get_values())

    def reset(self) -> None:
        """Reset all four dimensions back to 50 (balanced)."""
        self.set_values({"ei": 50, "sn": 50, "tf": 50, "jp": 50}, emit=True)

    def is_mbti_enabled(self) -> bool:
        """Return whether MBTI decision-logic weighting is active."""
        return self._mbti_enabled

    def set_mbti_enabled(self, enabled: bool) -> None:
        """Enable or disable MBTI weighting and emit ``enabled_changed`` if toggled."""
        changed = self._mbti_enabled != bool(enabled)
        self._mbti_enabled = bool(enabled)
        self._sync_ui()
        if changed:
            self.enabled_changed.emit(self._mbti_enabled)

    def computed_code(self) -> str:
        """Return the current 4-letter MBTI code or ``"均衡"``."""
        return compute_mbti_code(self._values)

    def describe_behavior(self) -> str:
        """Return the current plain-Chinese behavior description."""
        return describe_mbti_behavior(self._values)

    def get_prompt_block(self) -> str:
        """Return the prompt block, or an empty string when MBTI mode is disabled."""
        if not self._mbti_enabled:
            return ""
        return build_mbti_prompt_block(self._values)


__all__ = [
    "MBTI_DIMENSIONS",
    "MBTI_TEMPLATES",
    "MBTISlidersWidget",
    "build_mbti_prompt_block",
    "compute_mbti_code",
    "describe_mbti_behavior",
    "dominant_letter",
    "format_mbti_readout",
]
