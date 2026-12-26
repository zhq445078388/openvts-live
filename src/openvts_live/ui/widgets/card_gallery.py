"""Responsive Windows 11 Fluent card gallery widgets for presets, personas, voices, and vaults."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from openvts_live.ui.theme import (
    CARD_DANGER_GHOST_BTN_STYLE,
    CARD_GHOST_BTN_STYLE,
    MUTED_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    build_card_primary_btn_style,
    get_category_accent,
    make_pill_label,
)

CARD_WIDTH = 268
CARD_MIN_HEIGHT = 184
MAX_VISIBLE_BADGES = 3

_UNSET: object = object()


class FlowLayout(QLayout):
    """Height-for-width auto-wrapping layout for responsive card grids and tag chips."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        margin: int = 0,
        h_spacing: int = 16,
        v_spacing: int = 16,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_spacing = max(0, h_spacing)
        self._v_spacing = max(0, v_spacing)
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        while self._items:
            self.takeAt(0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def horizontalSpacing(self) -> int:  # noqa: N802
        return self._h_spacing

    def verticalSpacing(self) -> int:  # noqa: N802
        return self._v_spacing

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )
        x = effective.x()
        y = effective.y()
        line_height = 0
        line_items: list[tuple[QLayoutItem, QSize]] = []

        def _flush_line() -> None:
            nonlocal line_items
            for it, it_size in line_items:
                if not test_only:
                    it.setGeometry(QRect(it.geometry().topLeft(), it_size))
            line_items = []

        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            item_size = item.sizeHint()
            next_x = x + item_size.width() + self._h_spacing
            if line_height > 0 and (next_x - self._h_spacing) > effective.right() + 1:
                _flush_line()
                x = effective.x()
                y += line_height + self._v_spacing
                next_x = x + item_size.width() + self._h_spacing
                line_height = 0

            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), item_size))
            line_items.append((item, item_size))
            x = next_x
            line_height = max(line_height, item_size.height())

        _flush_line()
        return y + line_height - rect.y() + margins.bottom()


class _ElidedLabel(QLabel):
    """Single-line label that gracefully elides long titles with an ellipsis."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setToolTip(text)

    def full_text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text
        self.setToolTip(text)
        self._apply_elide()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        metrics = QFontMetrics(self.font())
        avail = max(40, self.width() - 2)
        super().setText(metrics.elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail))


class _CategoryIconBadge(QWidget):
    """Crisp vector category icon badge inside a soft tinted rounded square."""

    def __init__(self, category: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._category = category
        self.setFixedSize(36, 36)

    def set_category(self, category: str) -> None:
        self._category = category
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        tokens = get_category_accent(self._category)
        accent = QColor(tokens["accent"])
        soft_bg = QColor(tokens["soft_bg"])

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(soft_bg)
        painter.drawRoundedRect(QRectF(0.5, 0.5, 35.0, 35.0), 10.0, 10.0)

        pen = QPen(accent, 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        cx, cy = 18.0, 18.0
        if self._category == "preset":
            # Crisp filled play triangle
            painter.setBrush(accent)
            painter.setPen(Qt.PenStyle.NoPen)
            tri = QPolygonF(
                [
                    QPointF(cx - 4.5, cy - 6.5),
                    QPointF(cx + 6.5, cy),
                    QPointF(cx - 4.5, cy + 6.5),
                ]
            )
            painter.drawPolygon(tri)
        elif self._category == "persona":
            # Minimal portrait silhouette
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(cx - 4.0, cy - 7.5, 8.0, 8.0))
            path = QPainterPath()
            path.moveTo(cx - 7.5, cy + 7.2)
            path.cubicTo(cx - 7.5, cy + 2.2, cx + 7.5, cy + 2.2, cx + 7.5, cy + 7.2)
            painter.drawPath(path)
        elif self._category == "voice":
            # Balanced 4-bar waveform
            heights = (7.0, 14.0, 10.0, 6.0)
            xs = (cx - 6.3, cx - 2.1, cx + 2.1, cx + 6.3)
            for x_pos, h_val in zip(xs, heights, strict=True):
                painter.drawLine(QPointF(x_pos, cy - h_val / 2), QPointF(x_pos, cy + h_val / 2))
        elif self._category == "vault":
            # 3-layer database cylinder stack
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QRectF(cx - 7.5, cy - 7.5, 15.0, 5.2))
            painter.drawLine(QPointF(cx - 7.5, cy - 4.9), QPointF(cx - 7.5, cy + 4.9))
            painter.drawLine(QPointF(cx + 7.5, cy - 4.9), QPointF(cx + 7.5, cy + 4.9))
            painter.drawArc(QRectF(cx - 7.5, cy - 2.6, 15.0, 5.2), 180 * 16, 180 * 16)
            painter.drawArc(QRectF(cx - 7.5, cy + 2.3, 15.0, 5.2), 180 * 16, 180 * 16)
        else:
            painter.setBrush(accent)
            painter.drawEllipse(QRectF(cx - 4.0, cy - 4.0, 8.0, 8.0))


class _PlusCircleBadge(QWidget):
    """Centered circular plus badge for ``AddAssetCardWidget``."""

    def __init__(self, category: str = "preset", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._category = category
        self._hovered = False
        self.setFixedSize(44, 44)

    def set_hovered(self, hovered: bool) -> None:
        if self._hovered != hovered:
            self._hovered = hovered
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        tokens = get_category_accent(self._category)
        bg = QColor("#dbeafe" if self._hovered else "#eef2f6")
        fg = QColor(tokens["accent"] if self._hovered else "#64748b")

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawEllipse(QRectF(0.5, 0.5, 43.0, 43.0))

        pen = QPen(fg, 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(22.0, 14.0), QPointF(22.0, 30.0))
        painter.drawLine(QPointF(14.0, 22.0), QPointF(30.0, 22.0))


class AssetCardWidget(QFrame):
    """Reusable Windows 11 Fluent card representing a preset, persona, voice, or vault."""

    clicked = Signal(str)
    primary_requested = Signal(str)
    edit_requested = Signal(str)
    copy_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(
        self,
        asset_id: str,
        category: str,
        title: str,
        subtitle: str = "",
        badges: Sequence[str] = (),
        status_badge: str | None = None,
        primary_text: str | None = None,
        show_edit: bool = True,
        show_delete: bool = True,
        parent: QWidget | None = None,
        *,
        show_copy: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AssetCard")
        self.asset_id = asset_id
        self.category = category
        self._title = title
        self._subtitle = subtitle
        self._badges: list[str] = [b.strip() for b in badges if b and b.strip()]
        self._status_badge = status_badge
        self._primary_text = primary_text
        self._show_edit = show_edit
        self._show_delete = show_delete
        self._show_copy = show_copy
        self._hovered = False
        self._selected = False

        self.setFixedSize(CARD_WIDTH, CARD_MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

        self._build_ui()
        self._apply_content()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(8)

        # Header: category icon badge + elided title + optional status pill
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)

        self.icon_badge = _CategoryIconBadge(self.category, self)
        header.addWidget(self.icon_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        self.title_label = _ElidedLabel(self._title, self)
        self.title_label.setStyleSheet(
            "color: #111827; font-size: 14px; font-weight: 600; background: transparent;"
        )
        header.addWidget(self.title_label, 1, Qt.AlignmentFlag.AlignVCenter)

        self.status_pill = make_pill_label("", fg="#4b5563", bg="#f3f4f6", parent=self)
        self.status_pill.setVisible(False)
        header.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        # Middle: concise 2-line muted summary
        self.subtitle_label = QLabel("", self)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.subtitle_label.setMinimumHeight(34)
        self.subtitle_label.setMaximumHeight(40)
        self.subtitle_label.setStyleSheet(
            "color: #4b5563; font-size: 12px; background: transparent;"
        )
        root.addWidget(self.subtitle_label)

        # Compact tag pills row
        self.badges_container = QWidget(self)
        self.badges_container.setStyleSheet("background: transparent;")
        self.badges_layout = QHBoxLayout(self.badges_container)
        self.badges_layout.setContentsMargins(0, 0, 0, 0)
        self.badges_layout.setSpacing(6)
        self.badges_layout.addStretch(1)
        root.addWidget(self.badges_container)

        root.addStretch(1)

        # Hairline divider + footer actions
        self.divider = QFrame(self)
        self.divider.setFixedHeight(1)
        self.divider.setStyleSheet("background-color: #f1f5f9; border: none;")
        root.addWidget(self.divider)

        self.footer_container = QWidget(self)
        self.footer_container.setStyleSheet("background: transparent;")
        footer = QHBoxLayout(self.footer_container)
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(4)

        self.primary_btn = QPushButton("", self.footer_container)
        self.primary_btn.setFixedHeight(28)
        self.primary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.primary_btn.setStyleSheet(build_card_primary_btn_style(self.category))
        self.primary_btn.clicked.connect(lambda: self.primary_requested.emit(self.asset_id))
        footer.addWidget(self.primary_btn)

        footer.addStretch(1)

        self.edit_btn = QPushButton("编辑", self.footer_container)
        self.edit_btn.setFixedHeight(28)
        self.edit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_btn.setStyleSheet(CARD_GHOST_BTN_STYLE)
        self.edit_btn.clicked.connect(lambda: self.edit_requested.emit(self.asset_id))
        footer.addWidget(self.edit_btn)

        # Compact one-click copy (hidden unless the host page opts in and wires
        # ``copy_requested`` to "copy + open the copy's editor").
        self.copy_btn = QPushButton("拷贝", self.footer_container)
        self.copy_btn.setFixedHeight(28)
        self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_btn.setStyleSheet(CARD_GHOST_BTN_STYLE)
        self.copy_btn.setToolTip("生成一份独立副本，原来的不会被修改")
        self.copy_btn.clicked.connect(lambda: self.copy_requested.emit(self.asset_id))
        footer.addWidget(self.copy_btn)

        self.delete_btn = QPushButton("删除", self.footer_container)
        self.delete_btn.setFixedHeight(28)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.setStyleSheet(CARD_DANGER_GHOST_BTN_STYLE)
        self.delete_btn.clicked.connect(lambda: self.delete_requested.emit(self.asset_id))
        footer.addWidget(self.delete_btn)

        root.addWidget(self.footer_container)

    def _apply_content(self) -> None:
        tokens = get_category_accent(self.category)
        self.icon_badge.set_category(self.category)
        self.title_label.setText(self._title)
        self.subtitle_label.setText(self._subtitle or "暂无简介")
        self.subtitle_label.setStyleSheet(
            "color: #4b5563; font-size: 12px; background: transparent;"
            if self._subtitle
            else "color: #9ca3af; font-size: 12px; background: transparent;"
        )

        # Status badge styling
        if self._status_badge:
            if self._status_badge in ("已启用", "运行中", "内置 · 已启用"):
                fg, bg = "#047857", "#d1fae5"
            elif self._status_badge == "内置":
                fg, bg = "#4b5563", "#f3f4f6"
            elif self._status_badge == "新建":
                fg, bg = tokens["pill_fg"], tokens["pill_bg"]
            else:
                fg, bg = tokens["pill_fg"], tokens["pill_bg"]
            self.status_pill.setText(self._status_badge)
            self.status_pill.setStyleSheet(
                f"QLabel {{ color: {fg}; background-color: {bg}; border: none; "
                "border-radius: 11px; padding: 0px 8px; font-size: 11px; font-weight: 500; }"
            )
            self.status_pill.setVisible(True)
        else:
            self.status_pill.setVisible(False)

        # Clear and rebuild badge pills using actual pixel width so pills never clip
        while self.badges_layout.count() > 1:
            item = self.badges_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        available_w = CARD_WIDTH - 32
        spacing = self.badges_layout.spacing()
        pill_pad = 22  # 9px left + 9px right padding + safe glyph margin
        sample_pill = make_pill_label("A", parent=self.badges_container)
        sample_pill.ensurePolished()
        metrics = QFontMetrics(sample_pill.font())
        sample_pill.setParent(None)
        sample_pill.deleteLater()

        def _pill_width(text: str) -> int:
            return metrics.horizontalAdvance(text) + pill_pad

        candidates = self._badges[:MAX_VISIBLE_BADGES]
        total_all = len(self._badges)
        fitted: list[tuple[str, str, int]] = []  # (display_text, tooltip, width)
        used_w = 0

        for idx, badge in enumerate(candidates):
            remaining_after = total_all - (idx + 1)
            reserve_overflow = (
                (_pill_width(f"+{remaining_after}") + spacing) if remaining_after else 0
            )
            max_for_this = available_w - used_w - reserve_overflow
            if idx > 0 and max_for_this < 36:
                break
            raw_w = _pill_width(badge)
            if raw_w <= max_for_this:
                display = badge
                pill_w = raw_w
            elif idx == 0:
                max_text_w = max(24, max_for_this - pill_pad)
                display = metrics.elidedText(badge, Qt.TextElideMode.ElideRight, max_text_w)
                pill_w = min(max_for_this, _pill_width(display))
            else:
                break
            fitted.append((display, badge, pill_w))
            used_w += pill_w + spacing

        extra = total_all - len(fitted)
        for idx, (display_text, full_text, pill_w) in enumerate(fitted):
            fg = tokens["pill_fg"] if idx == 0 else "#374151"
            bg = tokens["pill_bg"] if idx == 0 else "#f3f4f6"
            pill = make_pill_label(display_text, fg=fg, bg=bg, parent=self.badges_container)
            pill.setFixedWidth(pill_w)
            pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            if display_text != full_text:
                pill.setToolTip(full_text)
            self.badges_layout.insertWidget(self.badges_layout.count() - 1, pill)
        if extra > 0:
            overflow_text = f"+{extra}"
            overflow = make_pill_label(
                overflow_text, fg="#6b7280", bg="#f3f4f6", parent=self.badges_container
            )
            overflow.setFixedWidth(_pill_width(overflow_text))
            overflow.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self.badges_layout.insertWidget(self.badges_layout.count() - 1, overflow)

        # Footer visibility
        has_primary = bool(self._primary_text)
        self.primary_btn.setVisible(has_primary)
        if has_primary and self._primary_text is not None:
            self.primary_btn.setText(self._primary_text)
            self.primary_btn.setStyleSheet(build_card_primary_btn_style(self.category))
        self.edit_btn.setVisible(self._show_edit)
        self.copy_btn.setVisible(self._show_copy)
        self.delete_btn.setVisible(self._show_delete)
        has_footer = has_primary or self._show_edit or self._show_copy or self._show_delete
        self.divider.setVisible(has_footer)
        self.footer_container.setVisible(has_footer)
        root_layout = self.layout()
        if isinstance(root_layout, QVBoxLayout):
            root_layout.setContentsMargins(16, 16, 16, 12 if has_footer else 16)
        self.update()

    @property
    def title(self) -> str:
        return self._title

    @property
    def subtitle(self) -> str:
        return self._subtitle

    @property
    def badges(self) -> tuple[str, ...]:
        return tuple(self._badges)

    @property
    def status_badge(self) -> str | None:
        return self._status_badge

    @property
    def primary_text(self) -> str | None:
        return self._primary_text

    def show_copy(self) -> bool:
        return self._show_copy

    def set_show_copy(self, visible: bool) -> None:
        """Show or hide the footer 「拷贝」 action (emits ``copy_requested``)."""
        self._show_copy = bool(visible)
        self._apply_content()

    def is_selected(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def set_content(
        self,
        *,
        title: str | object = _UNSET,
        subtitle: str | object = _UNSET,
        badges: Sequence[str] | object = _UNSET,
        status_badge: str | None | object = _UNSET,
        primary_text: str | None | object = _UNSET,
        category: str | object = _UNSET,
    ) -> None:
        """Update displayed card fields in place (ideal for live wizard previews)."""
        if title is not _UNSET:
            self._title = str(title)
        if subtitle is not _UNSET:
            self._subtitle = str(subtitle)
        if badges is not _UNSET:
            seq = badges if isinstance(badges, Sequence) else ()
            self._badges = [str(b).strip() for b in seq if str(b).strip()]
        if status_badge is not _UNSET:
            self._status_badge = None if status_badge is None else str(status_badge)
        if primary_text is not _UNSET:
            self._primary_text = None if primary_text is None else str(primary_text)
        if category is not _UNSET:
            self.category = str(category)
        self._apply_content()

    def matches_filter(self, query: str) -> bool:
        """Return True if the card matches a case-insensitive search query."""
        cleaned = query.strip().lower()
        if not cleaned:
            return True
        haystack = " ".join(
            [
                self._title,
                self._subtitle,
                self._status_badge or "",
                *self._badges,
            ]
        ).lower()
        return cleaned in haystack

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(CARD_WIDTH, CARD_MIN_HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(CARD_WIDTH, CARD_MIN_HEIGHT)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        tokens = get_category_accent(self.category)
        accent = QColor(tokens["accent"])
        border_hover = QColor(tokens["border_hover"])

        if self._selected:
            bg_color = QColor(tokens["soft_bg"])
            border_color = accent
            border_width = 1.6
        elif self._hovered:
            bg_color = QColor("#f8fbff")
            border_color = border_hover
            border_width = 1.2
        else:
            bg_color = QColor("#ffffff")
            border_color = QColor("#dfe3ea")
            border_width = 1.0

        rect = QRectF(
            border_width / 2.0,
            border_width / 2.0,
            self.width() - border_width,
            self.height() - border_width,
        )
        radius = 12.0

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Crisp rounded surface fill
        card_path = QPainterPath()
        card_path.addRoundedRect(rect, radius, radius)
        painter.fillPath(card_path, bg_color)

        # Crisp anti-aliased outer border
        pen = QPen(border_color, border_width)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(card_path)

        # Sleek inset top category accent pill bar (never clips rounded corners!)
        bar_color = QColor(accent)
        bar_color.setAlpha(225 if (self._hovered or self._selected) else 170)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bar_color)
        painter.drawRoundedRect(QRectF(16.0, 0.5, float(self.width() - 32), 3.0), 1.5, 1.5)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.asset_id)
        super().mousePressEvent(event)


class AddAssetCardWidget(QFrame):
    """Trailing dashed '+' card matching ``AssetCardWidget`` footprint exactly."""

    clicked = Signal()

    def __init__(
        self,
        label: str,
        hint: str = "打开向导，分步完成配置",
        *,
        accent_category: str = "preset",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AddAssetCard")
        self._label = label
        self._hint = hint
        self._accent_category = accent_category
        self._hovered = False
        self._focused = False

        self.setFixedSize(CARD_WIDTH, CARD_MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 18, 14, 18)
        root.setSpacing(10)
        root.addStretch(1)

        self.plus_badge = _PlusCircleBadge(self._accent_category, self)
        root.addWidget(self.plus_badge, 0, Qt.AlignmentFlag.AlignHCenter)

        self.title_label = QLabel(self._label, self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet(
            "color: #374151; font-size: 14px; font-weight: 600; background: transparent;"
        )
        root.addWidget(self.title_label)

        self.hint_label = QLabel(self._hint, self)
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            "color: #6b7280; font-size: 12px; background: transparent;"
        )
        self.hint_label.setVisible(bool(self._hint))
        root.addWidget(self.hint_label)
        root.addStretch(1)

    @property
    def label(self) -> str:
        return self._label

    @property
    def hint(self) -> str:
        return self._hint

    def _refresh_visual_state(self) -> None:
        active = self._hovered or self._focused
        tokens = get_category_accent(self._accent_category)
        self.plus_badge.set_hovered(active)
        self.title_label.setStyleSheet(
            f"color: {tokens['accent'] if active else '#374151'}; "
            "font-size: 14px; font-weight: 600; background: transparent;"
        )
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(CARD_WIDTH, CARD_MIN_HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(CARD_WIDTH, CARD_MIN_HEIGHT)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        active = self._hovered or self._focused
        tokens = get_category_accent(self._accent_category)
        bg = QColor("#f0f7ff" if active else "#f9fafb")
        border_color = QColor(tokens["accent"] if active else "#cbd5e1")
        pen = QPen(border_color, 1.5, Qt.PenStyle.DashLine)
        pen.setDashPattern([5.0, 4.0])
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, 12.0, 12.0)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._refresh_visual_state()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._refresh_visual_state()
        super().leaveEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self._focused = True
        self._refresh_visual_state()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._focused = False
        self._refresh_visual_state()
        super().focusOutEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class CardGalleryWidget(QWidget):
    """Scrollable responsive card gallery with header toolbar slot and trailing '+' card."""

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        *,
        empty_hint: str = "",
        h_spacing: int = 16,
        v_spacing: int = 16,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._cards: list[AssetCardWidget] = []
        self._add_card: AddAssetCardWidget | None = None
        self._empty_hint = empty_hint
        self._filter_text = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 16)
        root.setSpacing(14)

        # Top header bar
        self.header_widget = QWidget(self)
        header_row = QHBoxLayout(self.header_widget)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        self.title_label = QLabel(title, self.header_widget)
        self.title_label.setStyleSheet(TITLE_TEXT_STYLE)
        title_col.addWidget(self.title_label)

        self.subtitle_label = QLabel(subtitle, self.header_widget)
        self.subtitle_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        title_col.addWidget(self.subtitle_label)

        header_row.addLayout(title_col, 1)

        self.header_actions_layout = QHBoxLayout()
        self.header_actions_layout.setContentsMargins(0, 0, 0, 0)
        self.header_actions_layout.setSpacing(8)
        header_row.addLayout(self.header_actions_layout)

        self.header_widget.setVisible(bool(title or subtitle))
        root.addWidget(self.header_widget)

        # Subtle empty / no-match hint line above the grid
        self.empty_hint_label = QLabel(empty_hint, self)
        self.empty_hint_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.empty_hint_label.setWordWrap(True)
        self.empty_hint_label.setVisible(False)
        root.addWidget(self.empty_hint_label)

        # Scrollable flow grid
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )

        self.grid_container = QWidget(self.scroll_area)
        self.grid_container.setStyleSheet("background: transparent;")
        self.flow_layout = FlowLayout(
            self.grid_container,
            margin=4,
            h_spacing=h_spacing,
            v_spacing=v_spacing,
        )
        self.scroll_area.setWidget(self.grid_container)
        root.addWidget(self.scroll_area, 1)

    @property
    def add_card(self) -> AddAssetCardWidget | None:
        return self._add_card

    def cards(self) -> list[AssetCardWidget]:
        return list(self._cards)

    def set_header(self, title: str, subtitle: str = "") -> None:
        self.title_label.setText(title)
        self.subtitle_label.setText(subtitle)
        self.subtitle_label.setVisible(bool(subtitle))
        self.header_widget.setVisible(
            bool(title or subtitle or self.header_actions_layout.count() > 0)
        )

    def set_empty_hint(self, text: str) -> None:
        self._empty_hint = text
        self._update_empty_hint()

    def add_header_widget(self, widget: QWidget) -> None:
        """Attach a search box or action button to the right side of the header."""
        self.header_actions_layout.addWidget(widget)
        self.header_widget.setVisible(True)

    def set_items(
        self,
        cards: Sequence[AssetCardWidget],
        add_card: AddAssetCardWidget | None = None,
    ) -> None:
        """Render asset cards in order followed immediately by the optional trailing '+' card."""
        new_card_list = list(cards)
        keep_ids = {id(w) for w in new_card_list}
        if add_card is not None:
            keep_ids.add(id(add_card))

        while self.flow_layout.count() > 0:
            item = self.flow_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None and id(widget) not in keep_ids:
                widget.setParent(None)
                widget.deleteLater()

        self._cards = new_card_list
        self._add_card = add_card

        for card in self._cards:
            card.setParent(self.grid_container)
            self.flow_layout.addWidget(card)
            card.setVisible(card.matches_filter(self._filter_text))

        if self._add_card is not None:
            self._add_card.setParent(self.grid_container)
            self.flow_layout.addWidget(self._add_card)
            self._add_card.setVisible(True)

        self._update_empty_hint()
        self.flow_layout.invalidate()
        self.grid_container.updateGeometry()

    def set_filter_text(self, text: str) -> None:
        """Filter visible asset cards client-side while always keeping the trailing '+' card."""
        self._filter_text = text
        for card in self._cards:
            card.setVisible(card.matches_filter(text))
        if self._add_card is not None:
            self._add_card.setVisible(True)
        self._update_empty_hint()
        self.flow_layout.invalidate()
        self.grid_container.updateGeometry()

    def visible_card_count(self) -> int:
        return sum(1 for card in self._cards if not card.isHidden())

    def _update_empty_hint(self) -> None:
        if not self._cards:
            self.empty_hint_label.setText(self._empty_hint)
            self.empty_hint_label.setVisible(bool(self._empty_hint))
            return
        if self._filter_text.strip() and self.visible_card_count() == 0:
            self.empty_hint_label.setText("没有找到匹配的内容，请换个关键词或点击下方卡片新建。")
            self.empty_hint_label.setVisible(True)
            return
        self.empty_hint_label.setVisible(False)

    def event(self, event: QEvent) -> bool:
        result = super().event(event)
        if event.type() == QEvent.Type.Resize:
            self.flow_layout.invalidate()
            self.grid_container.updateGeometry()
        return result


__all__ = [
    "CARD_MIN_HEIGHT",
    "CARD_WIDTH",
    "MAX_VISIBLE_BADGES",
    "AddAssetCardWidget",
    "AssetCardWidget",
    "CardGalleryWidget",
    "FlowLayout",
]
