"""Reusable Windows 11 Fluent mini-wizard dialogs for creating personas, voices, and vaults."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import CheckBox, FluentIcon, IconWidget, PrimaryPushButton, PushButton

from openvts_live.models.mbti import mbti_code_label
from openvts_live.ui.theme import (
    ERROR_BANNER_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    WARNING_BANNER_STYLE,
    WIZARD_CONNECTOR_DONE_STYLE,
    WIZARD_CONNECTOR_PENDING_STYLE,
    build_wizard_step_label_style,
    make_card,
)
from openvts_live.ui.widgets.card_gallery import (
    CARD_MIN_HEIGHT,
    AssetCardWidget,
    FlowLayout,
)
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.mbti_sliders import MBTISlidersWidget

HEADER_IMPORT_TEXT = "从文件导入…"
DISCARD_TITLE = "放弃未保存的修改？"
DISCARD_TEXT = "关闭后，这次填写的内容不会保存。"

_STAGE_HINT_STYLE = (
    "color: #64748b; font-size: 12px; font-weight: 500; border: none; background: transparent;"
)

DEFAULT_PERSONA_TAGS: tuple[str, ...] = (
    "温柔",
    "元气",
    "傲娇",
    "毒舌",
    "沉稳",
    "治愈",
    "知性",
    "幽默",
)

GENDER_OPTIONS: tuple[str, ...] = ("女声", "男声", "中性")


class _StepCircleWidget(QWidget):
    """Crisp vector circle badge drawing step number or anti-aliased checkmark."""

    def __init__(self, step_number: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._step_number = step_number
        self._state = "pending"
        self.setFixedSize(26, 26)

    def set_state(self, state: str) -> None:
        if self._state != state:
            self._state = state
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._state == "active":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#0067c0"))
            painter.drawEllipse(QRectF(0.5, 0.5, 25.0, 25.0))
            fg = QColor("#ffffff")
        elif self._state == "done":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#059669"))
            painter.drawEllipse(QRectF(0.5, 0.5, 25.0, 25.0))
            fg = QColor("#ffffff")
        else:
            painter.setPen(QPen(QColor("#e5e7eb"), 1.0))
            painter.setBrush(QColor("#f3f4f6"))
            painter.drawEllipse(QRectF(1.0, 1.0, 24.0, 24.0))
            fg = QColor("#6b7280")

        if self._state == "done":
            pen = QPen(fg, 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(QPointF(8.0, 13.5), QPointF(11.4, 16.9))
            painter.drawLine(QPointF(11.4, 16.9), QPointF(18.2, 9.6))
        else:
            font = QFont(self.font())
            font.setPointSize(9)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(fg)
            painter.drawText(
                QRectF(0.0, 0.0, 26.0, 26.0),
                Qt.AlignmentFlag.AlignCenter,
                str(self._step_number),
            )


class _StepBarWidget(QWidget):
    """Horizontal numbered step progress bar with active, completed, and pending states."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 4, 0, 4)
        self._layout.setSpacing(10)
        self._titles: list[str] = []
        self._circles: list[_StepCircleWidget] = []
        self._labels: list[QLabel] = []
        self._connectors: list[QFrame] = []
        self._current = 0

    def set_steps(self, titles: Sequence[str]) -> None:
        while self._layout.count() > 0:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._titles = list(titles)
        self._circles.clear()
        self._labels.clear()
        self._connectors.clear()

        for idx, title in enumerate(self._titles):
            circle = _StepCircleWidget(idx + 1, self)
            self._circles.append(circle)
            self._layout.addWidget(circle)

            lbl = QLabel(title, self)
            lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self._labels.append(lbl)
            self._layout.addWidget(lbl)

            if idx < len(self._titles) - 1:
                line = QFrame(self)
                line.setFixedHeight(2)
                line.setMinimumWidth(28)
                self._connectors.append(line)
                self._layout.addWidget(line, 1)

        self.set_current_step(self._current)

    def set_current_step(self, index: int) -> None:
        self._current = index
        for idx, (circle, lbl) in enumerate(zip(self._circles, self._labels, strict=True)):
            if idx < index:
                state = "done"
            elif idx == index:
                state = "active"
            else:
                state = "pending"
            circle.set_state(state)
            lbl.setStyleSheet(build_wizard_step_label_style(state))

        for idx, line in enumerate(self._connectors):
            line.setStyleSheet(
                WIZARD_CONNECTOR_DONE_STYLE if idx < index else WIZARD_CONNECTOR_PENDING_STYLE
            )


class _WizardChoiceCard(QFrame):
    """Large clickable Fluent choice card with a crisp vector icon."""

    clicked = Signal()

    def __init__(
        self,
        icon: FluentIcon,
        title: str,
        subtitle: str,
        *,
        accent: str,
        icon_bg: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("WizardChoiceCard")
        self._accent = accent
        self._icon_bg = icon_bg
        self._hovered = False
        self._focused = False
        self.setFixedSize(280, 196)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 22)
        layout.setSpacing(10)
        layout.addStretch(1)

        self.icon_frame = QFrame(self)
        self.icon_frame.setFixedSize(58, 58)
        self.icon_frame.setStyleSheet(
            f"QFrame {{ background-color: {icon_bg}; border: none; border-radius: 15px; }}"
        )
        icon_layout = QVBoxLayout(self.icon_frame)
        icon_layout.setContentsMargins(0, 0, 0, 0)
        self.icon_widget = IconWidget(
            icon.colored(QColor(accent), QColor(accent)),
            self.icon_frame,
        )
        self.icon_widget.setFixedSize(26, 26)
        icon_layout.addWidget(self.icon_widget, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.icon_frame, 0, Qt.AlignmentFlag.AlignHCenter)

        self.title_label = QLabel(title, self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(
            "color: #111827; font-size: 16px; font-weight: 600; background: transparent;"
        )
        layout.addWidget(self.title_label)

        self.subtitle_label = QLabel(subtitle, self)
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet(
            "color: #6b7280; font-size: 12px; line-height: 1.5; background: transparent;"
        )
        layout.addWidget(self.subtitle_label)
        layout.addStretch(1)

    def click(self) -> None:
        self.clicked.emit()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        active = self._hovered or self._focused
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        painter.setBrush(QColor("#f0f7ff" if active else "#ffffff"))
        pen = QPen(QColor(self._accent if active else "#dfe3ea"), 1.6 if active else 1.0)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, 14.0, 14.0)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self._focused = True
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._focused = False
        self.update()
        super().focusOutEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class WizardChoiceStep(QWidget):
    """Shared Step-0 choice between a fresh creation and importing an existing file."""

    create_requested = Signal()
    import_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 6, 0, 6)
        root.setSpacing(14)

        heading = QLabel("选择开始方式", self)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading.setStyleSheet("color: #111827; font-size: 18px; font-weight: 600;")
        root.addWidget(heading)

        hint = QLabel(
            "从零开始逐项填写，或导入已有文件并在向导中继续确认与调整。",
            self,
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        hint.setWordWrap(True)
        root.addWidget(hint)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(20)
        cards_row.addStretch(1)
        self.create_card = _WizardChoiceCard(
            FluentIcon.ADD,
            "全新建立",
            "从空白开始，按步骤填写并完成创建",
            accent="#0067c0",
            icon_bg="#eff6ff",
            parent=self,
        )
        self.import_card = _WizardChoiceCard(
            FluentIcon.DOWNLOAD,
            "导入",
            "读取已有文件，自动填入向导供你确认",
            accent="#7c3aed",
            icon_bg="#f5f3ff",
            parent=self,
        )
        self.create_card.clicked.connect(self.create_requested)
        self.import_card.clicked.connect(self.import_requested)
        cards_row.addWidget(self.create_card)
        cards_row.addWidget(self.import_card)
        cards_row.addStretch(1)
        root.addLayout(cards_row)
        root.addStretch(1)


class MiniWizardDialog(QDialog):
    """Reusable Fluent step-by-step dialog with step bar, error banner, and validation hook."""

    step_changed = Signal(int)

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        finish_text: str = "完成创建",
        parent: QWidget | None = None,
        skip_choice: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(720, 580)
        self.resize(760, 640)
        self._finish_text = finish_text
        self._step_titles: list[str] = []
        self._current_step = 0
        self._validator: Callable[[int], str | None] | None = None
        self._choice_step_enabled = False
        # Fast path: open straight on the first "create" step; import lives in the header.
        self._skip_choice = bool(skip_choice)
        self._clean_snapshot: Any = None
        self._has_clean_snapshot = False
        self._bypass_discard_guard = False

        self.setStyleSheet("QDialog { background-color: #f8fafc; }")
        self._build_shell(title, subtitle)

    def _build_shell(self, title: str, subtitle: str) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header band
        header = QWidget(self)
        header.setStyleSheet("background-color: #ffffff;")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(24, 18, 24, 14)
        header_layout.setSpacing(10)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        self.header_title_label = QLabel(title, header)
        self.header_title_label.setStyleSheet("color: #111827; font-size: 18px; font-weight: 600;")
        title_row.addWidget(self.header_title_label, 1)
        self.header_import_btn = PushButton(HEADER_IMPORT_TEXT, header)
        self.header_import_btn.setToolTip("读取别人分享给你的文件，自动填好后直接到确认页")
        self.header_import_btn.clicked.connect(self.choose_import_to_review)
        self.header_import_btn.setVisible(False)
        title_row.addWidget(self.header_import_btn)
        header_layout.addLayout(title_row)

        self.header_subtitle_label = QLabel(subtitle, header)
        self.header_subtitle_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.header_subtitle_label.setWordWrap(True)
        self.header_subtitle_label.setVisible(bool(subtitle))
        header_layout.addWidget(self.header_subtitle_label)

        self.step_bar = _StepBarWidget(header)
        header_layout.addWidget(self.step_bar)
        outer.addWidget(header)

        header_divider = QFrame(self)
        header_divider.setFixedHeight(1)
        header_divider.setStyleSheet("background-color: #e5e7eb; border: none;")
        outer.addWidget(header_divider)

        # Scroll-safe body
        self.body_scroll = QScrollArea(self)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body_scroll.setStyleSheet(
            "QScrollArea { background-color: #f8fafc; border: none; }"
            "QScrollArea > QWidget > QWidget { background-color: #f8fafc; }"
        )

        body_wrap = QWidget(self.body_scroll)
        body_layout = QVBoxLayout(body_wrap)
        body_layout.setContentsMargins(24, 12, 24, 12)
        body_layout.setSpacing(12)

        self.stack = QStackedWidget(body_wrap)
        body_layout.addWidget(self.stack, 1)
        self.body_scroll.setWidget(body_wrap)
        outer.addWidget(self.body_scroll, 1)

        # Inline validation error banner above footer
        self._banner_wrap = QWidget(self)
        self._banner_wrap.setStyleSheet("background-color: #f8fafc;")
        banner_wrap_layout = QVBoxLayout(self._banner_wrap)
        banner_wrap_layout.setContentsMargins(24, 0, 24, 10)
        banner_wrap_layout.setSpacing(0)

        self.error_banner = QFrame(self._banner_wrap)
        self.error_banner.setObjectName("ErrorBanner")
        self.error_banner.setStyleSheet(ERROR_BANNER_STYLE)
        err_layout = QHBoxLayout(self.error_banner)
        err_layout.setContentsMargins(12, 8, 12, 8)
        self.error_label = QLabel("", self.error_banner)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b91c1c; font-size: 12px; background: transparent;")
        err_layout.addWidget(self.error_label, 1)
        self.error_banner.setVisible(False)
        banner_wrap_layout.addWidget(self.error_banner)
        self._banner_wrap.setVisible(False)
        outer.addWidget(self._banner_wrap)

        # Footer divider + buttons
        footer_divider = QFrame(self)
        footer_divider.setFixedHeight(1)
        footer_divider.setStyleSheet("background-color: #e5e7eb; border: none;")
        outer.addWidget(footer_divider)

        footer = QWidget(self)
        footer.setStyleSheet("background-color: #ffffff;")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(24, 12, 24, 12)
        footer_layout.setSpacing(8)

        self.cancel_btn = PushButton("取消", footer)
        self.cancel_btn.clicked.connect(self.reject)
        footer_layout.addWidget(self.cancel_btn)

        footer_layout.addStretch(1)

        self.prev_btn = PushButton("上一步", footer)
        self.prev_btn.clicked.connect(self._on_prev_clicked)
        footer_layout.addWidget(self.prev_btn)

        self.next_btn = PrimaryPushButton("下一步", footer)
        self.next_btn.clicked.connect(self._on_next_clicked)
        footer_layout.addWidget(self.next_btn)

        outer.addWidget(footer)
        self._sync_nav_buttons()

    def add_step(self, title: str, widget: QWidget) -> int:
        """Append a named step widget and return its zero-based index."""
        idx = self.stack.addWidget(widget)
        self._step_titles.append(title)
        self._refresh_step_bar()
        self._sync_nav_buttons()
        return idx

    def _choice_skipped(self) -> bool:
        return self._skip_choice and self._choice_step_enabled and len(self._step_titles) > 1

    def _min_step(self) -> int:
        return 1 if self._choice_skipped() else 0

    def _refresh_step_bar(self) -> None:
        offset = self._min_step()
        self.step_bar.set_steps(self._step_titles[offset:])
        self.step_bar.set_current_step(max(0, self._current_step - offset))

    def is_choice_skipped(self) -> bool:
        """True when the wizard opens straight on the create step (no Step-0 landing)."""
        return self._choice_skipped()

    def set_skip_choice(self, enabled: bool = True) -> None:
        """Skip (or restore) the Step-0 「选择开始方式」 landing page."""
        self._skip_choice = bool(enabled)
        self._refresh_step_bar()
        if self._current_step < self._min_step():
            self.go_to_step(self._min_step())
        else:
            self._sync_nav_buttons()

    def go_to_initial_step(self) -> None:
        """Land on Step 0 (choice) or, in skip mode, directly on the first create step."""
        self.go_to_step(self._min_step())

    # ------------------------------------------------------------------
    # Unsaved-changes safety net
    # ------------------------------------------------------------------

    def dirty_snapshot(self) -> Any:
        """Comparable view of everything the user can type; subclasses extend it."""
        payload_fn = getattr(self, "get_payload", None)
        return payload_fn() if callable(payload_fn) else None

    def mark_clean(self) -> None:
        """Treat the current field values as the untouched baseline."""
        self._clean_snapshot = self.dirty_snapshot()
        self._has_clean_snapshot = True

    def has_unsaved_changes(self) -> bool:
        if not self._has_clean_snapshot:
            return False
        return self.dirty_snapshot() != self._clean_snapshot

    def showEvent(self, event) -> None:  # noqa: N802
        if not self._has_clean_snapshot:
            self.mark_clean()
        super().showEvent(event)

    def reject(self) -> None:
        """Cancel / Esc / window ✕: confirm only when something was actually changed."""
        if (
            not self._bypass_discard_guard
            and self.isVisible()
            and self.has_unsaved_changes()
            and not ask_confirm(
                self,
                DISCARD_TITLE,
                DISCARD_TEXT,
                confirm_text="放弃修改",
                cancel_text="继续编辑",
            )
        ):
            return
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        # Programmatic close() (host teardown, tests) never prompts; the window ✕ does.
        if event.spontaneous():
            super().closeEvent(event)
            return
        self._bypass_discard_guard = True
        try:
            super().closeEvent(event)
        finally:
            self._bypass_discard_guard = False

    def current_step(self) -> int:
        return self._current_step

    def step_count(self) -> int:
        return len(self._step_titles)

    def set_finish_text(self, text: str) -> None:
        self._finish_text = text
        self._sync_nav_buttons()

    def set_step_validator(self, fn: Callable[[int], str | None] | None) -> None:
        """Install a hook called before advancing or finishing; return an error string to block."""
        self._validator = fn

    def set_choice_mode(self, enabled: bool = True) -> None:
        """Hide footer navigation on Step 0 when it is the twin-card entry choice."""
        self._choice_step_enabled = enabled
        self._refresh_step_bar()
        self._sync_nav_buttons()

    def choose_create(self) -> None:
        """Start a blank creation flow from the Step-0 choice."""
        self.set_error(None)
        self.go_to_step(1)

    def choose_import(self) -> None:
        """Open the file picker from the Step-0 choice."""
        self._on_choose_import()

    def choose_import_to_review(self) -> None:
        """Header 「从文件导入…」: pick a file, pre-fill everything, jump to the review step."""
        file_path = self._pick_import_path()
        if file_path:
            self.import_from_file(file_path, review=True)

    def import_from_file(
        self,
        path: str | Path,
        *,
        advance: bool = True,
        review: bool = False,
    ) -> bool:
        """Parse a file into the wizard fields.

        ``advance`` moves to the first editable step; ``review`` jumps straight to the
        final review step (falling back to the first step that still needs fixing).
        """
        try:
            self._apply_import_file(Path(path))
        except Exception as exc:
            self.set_error(f"导入失败：{exc}")
            return False
        self.set_error(None)
        # Imported values are the new baseline: cancelling right away is not "unsaved work".
        self.mark_clean()
        if review:
            last = len(self._step_titles) - 1
            for step in range(1, last):
                error = self._validator(step) if self._validator is not None else None
                if error:
                    self.go_to_step(step)
                    self.set_error(error)
                    return True
            self.go_to_step(last)
        elif advance:
            self.go_to_step(1)
        return True

    def _apply_import_file(self, path: Path) -> None:
        del path
        raise NotImplementedError

    def _import_dialog_spec(self) -> tuple[str, str]:
        """(dialog title, name filter) for the import file picker."""
        raise NotImplementedError

    def _pick_import_path(self) -> str:
        title, name_filter = self._import_dialog_spec()
        file_path, _ = QFileDialog.getOpenFileName(self, title, "", name_filter)
        return file_path

    def _on_choose_import(self) -> None:
        file_path = self._pick_import_path()
        if file_path:
            self.import_from_file(file_path)

    def set_error(self, message: str | None) -> None:
        """Show or hide the inline validation alert banner."""
        cleaned = (message or "").strip()
        if cleaned:
            self.error_label.setText(cleaned)
            self.error_banner.setVisible(True)
            self._banner_wrap.setVisible(True)
        else:
            self.error_label.clear()
            self.error_banner.setVisible(False)
            self._banner_wrap.setVisible(False)

    def go_to_step(self, index: int) -> None:
        if not self._step_titles:
            return
        clamped = max(self._min_step(), min(len(self._step_titles) - 1, index))
        self._current_step = clamped
        self.stack.setCurrentIndex(clamped)
        self.step_bar.set_current_step(clamped - self._min_step())
        self.set_error(None)
        self._sync_nav_buttons()
        self.step_changed.emit(clamped)
        page = self.stack.currentWidget()
        if page is not None:
            page_layout = page.layout()
            if page_layout is not None:
                page_layout.activate()
            self.stack.setMinimumHeight(max(0, page.minimumSizeHint().height()))
        body = self.body_scroll.widget()
        if body is not None:
            body_layout = body.layout()
            if body_layout is not None:
                body_layout.activate()
            body.updateGeometry()

    def _sync_nav_buttons(self) -> None:
        total = len(self._step_titles)
        # The Step-0 landing page already has its own import card.
        self.header_import_btn.setVisible(
            self._choice_step_enabled and not (self._current_step == 0 and total > 1)
        )
        if self._choice_step_enabled and self._current_step == 0:
            self.prev_btn.setVisible(False)
            self.next_btn.setVisible(False)
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            return
        self.prev_btn.setVisible(True)
        self.next_btn.setVisible(True)
        self.prev_btn.setEnabled(self._current_step > self._min_step())
        is_last = total > 0 and self._current_step == total - 1
        self.next_btn.setEnabled(True)
        self.next_btn.setText(self._finish_text if is_last else "下一步")

    def _on_prev_clicked(self) -> None:
        self.go_to_step(self._current_step - 1)

    def _on_next_clicked(self) -> None:
        if self._validator is not None:
            err = self._validator(self._current_step)
            if err:
                self.set_error(err)
                return
        self.set_error(None)
        if self._current_step < len(self._step_titles) - 1:
            self.go_to_step(self._current_step + 1)
        else:
            self.accept()


def _make_field_label(text: str, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setStyleSheet("color: #374151; font-size: 13px; font-weight: 600;")
    return label


def _make_preview_stage(parent: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    """Soft centered showcase stage framing a live ``AssetCardWidget`` preview."""
    stage = QFrame(parent)
    stage.setObjectName("PreviewStage")
    stage.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    stage.setFixedHeight(CARD_MIN_HEIGHT + 58)
    stage.setStyleSheet(
        "QFrame#PreviewStage {"
        " background-color: #f1f5f9;"
        " border: 1px dashed #cbd5e1;"
        " border-radius: 12px;"
        "}"
    )
    layout = QVBoxLayout(stage)
    layout.setContentsMargins(20, 14, 20, 16)
    layout.setSpacing(10)
    return stage, layout


def _make_tag_chip(text: str, parent: QWidget | None = None) -> QPushButton:
    btn = QPushButton(text, parent)
    btn.setCheckable(True)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFixedHeight(28)
    btn.setStyleSheet(
        "QPushButton {"
        " background-color: #f3f4f6;"
        " color: #374151;"
        " border: 1px solid #e5e7eb;"
        " border-radius: 14px;"
        " padding: 0px 14px;"
        " font-size: 12px;"
        " font-weight: 500;"
        "}"
        "QPushButton:hover {"
        " background-color: #ede9fe;"
        " border-color: #c4b5fd;"
        " color: #6d28d9;"
        "}"
        "QPushButton:checked {"
        " background-color: #ede9fe;"
        " border: 1px solid #7c3aed;"
        " color: #6d28d9;"
        " font-weight: 600;"
        "}"
    )
    return btn


class PersonaMiniWizardDialog(MiniWizardDialog):
    """4-step mini-wizard for creating a new persona with MBTI sliders and live preview."""

    def __init__(self, parent: QWidget | None = None, *, skip_choice: bool = False) -> None:
        super().__init__(
            "创建新人设",
            "按步骤完成角色设定，创建后可随时在人设库中继续编辑。",
            finish_text="创建人设",
            parent=parent,
            skip_choice=skip_choice,
        )
        self._tag_buttons: dict[str, QPushButton] = {}
        self._embedded_editor: QWidget | None = None

        self.set_choice_mode(True)
        self.choice_step = WizardChoiceStep(self)
        self.choice_step.create_requested.connect(self.choose_create)
        self.choice_step.import_requested.connect(self.choose_import)
        self.add_step("创建方式", self.choice_step)
        self.add_step("基础信息", self._build_step1())
        self.add_step("处事逻辑", self._build_mbti_step())
        self.add_step("设定与资料", self._build_step2())
        self.add_step("预览与确认", self._build_step3())

        self.step_changed.connect(self._on_step_changed)
        self.set_step_validator(self._default_validate_step)
        self.go_to_initial_step()

    def _build_step1(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(12)

        card, layout = make_card(page, margins=(20, 18, 20, 18))
        layout.setSpacing(12)

        layout.addWidget(_make_field_label("人设名称 *", card))
        self.name_edit = QLineEdit(card)
        self.name_edit.setPlaceholderText("例如：小星、林晚、夜猫子学姐")
        self.name_edit.setMinimumHeight(34)
        layout.addWidget(self.name_edit)

        layout.addWidget(_make_field_label("一句话简介", card))
        self.tagline_edit = QLineEdit(card)
        self.tagline_edit.setPlaceholderText("例如：温柔又有点毒舌的深夜游戏主播")
        self.tagline_edit.setMinimumHeight(34)
        layout.addWidget(self.tagline_edit)

        layout.addWidget(_make_field_label("性格标签（可多选）", card))
        self.tags_host = QWidget(card)
        self.tags_flow = FlowLayout(self.tags_host, margin=0, h_spacing=8, v_spacing=8)
        for tag in DEFAULT_PERSONA_TAGS:
            chip = _make_tag_chip(tag, self.tags_host)
            self._tag_buttons[tag] = chip
            self.tags_flow.addWidget(chip)
        layout.addWidget(self.tags_host)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(8)
        self.custom_tag_edit = QLineEdit(card)
        self.custom_tag_edit.setPlaceholderText("添加自定义标签，例如：话痨、腹黑")
        self.custom_tag_edit.setMinimumHeight(32)
        self.custom_tag_edit.returnPressed.connect(self._on_add_custom_tag)
        custom_row.addWidget(self.custom_tag_edit, 1)

        self.add_tag_btn = PushButton("＋ 添加标签", card)
        self.add_tag_btn.clicked.connect(self._on_add_custom_tag)
        custom_row.addWidget(self.add_tag_btn)
        layout.addLayout(custom_row)

        self.filter_profanity_checkbox = CheckBox("过滤脏话、黄色笑话与性相关话题", card)
        self.filter_profanity_checkbox.setChecked(True)
        layout.addWidget(self.filter_profanity_checkbox)

        page_layout.addWidget(card)
        page_layout.addStretch(1)
        return page

    def _build_mbti_step(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(12)

        intro, intro_layout = make_card(page, margins=(20, 14, 20, 14))
        intro_title = QLabel("处事逻辑（可选）", intro)
        intro_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        intro_layout.addWidget(intro_title)
        intro_hint = QLabel(
            "用 0～100 的双向比例尺描述角色的处事倾向，启用后会写入人设提示词，"
            "帮助 AI 稳定把握互动语气与决策风格。不需要时保持关闭即可。",
            intro,
        )
        intro_hint.setStyleSheet(MUTED_TEXT_STYLE)
        intro_hint.setWordWrap(True)
        intro_layout.addWidget(intro_hint)
        page_layout.addWidget(intro)

        self.mbti_sliders = MBTISlidersWidget(mbti_enabled=False, parent=page)
        self.mbti_sliders.values_changed.connect(self._on_mbti_changed)
        self.mbti_sliders.enabled_changed.connect(self._on_mbti_enabled_changed)
        page_layout.addWidget(self.mbti_sliders)
        page_layout.addStretch(1)
        return page

    def _on_mbti_changed(self, _values: dict[str, int]) -> None:
        if hasattr(self, "preview_card"):
            self.refresh_preview()

    def _on_mbti_enabled_changed(self, _enabled: bool) -> None:
        if hasattr(self, "preview_card"):
            self.refresh_preview()

    def _build_step2(self) -> QWidget:
        page = QWidget(self)
        self._step2_layout = QVBoxLayout(page)
        self._step2_layout.setContentsMargins(0, 0, 0, 0)
        self._step2_layout.setSpacing(12)

        self._fallback_editor_card, card_layout = make_card(page, margins=(20, 18, 20, 18))
        card_layout.addWidget(_make_field_label("详细人设与说话风格", self._fallback_editor_card))

        hint = QLabel(
            "描述角色背景、口头禅、聊天语气和互动禁忌。留空也可先创建，稍后在人设库补充。",
            self._fallback_editor_card,
        )
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        hint.setWordWrap(True)
        card_layout.addWidget(hint)

        self.prompt_edit = QTextEdit(self._fallback_editor_card)
        self.prompt_edit.setPlaceholderText(
            "例如：\n- 你是一名轻松幽默的深夜游戏主播。\n"
            "- 说话自然亲切，偶尔调侃观众。\n"
            "- 不涉及个人隐私和争议话题。"
        )
        self.prompt_edit.setMinimumHeight(200)
        card_layout.addWidget(self.prompt_edit, 1)

        self._step2_layout.addWidget(self._fallback_editor_card, 1)
        return page

    def _build_step3(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        stage, stage_layout = _make_preview_stage(page)
        stage_hint = QLabel("卡片效果预览", stage)
        stage_hint.setStyleSheet(_STAGE_HINT_STYLE)
        stage_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage_layout.addWidget(stage_hint)

        self.preview_card = AssetCardWidget(
            asset_id="preview_persona",
            category="persona",
            title="未命名人设",
            subtitle="",
            badges=(),
            status_badge="新建",
            primary_text=None,
            show_edit=False,
            show_delete=False,
            parent=stage,
        )
        stage_layout.addWidget(self.preview_card, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(stage)

        summary_card, summary_layout = make_card(page, margins=(20, 14, 20, 14))
        s_title = QLabel("确认信息", summary_card)
        s_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        summary_layout.addWidget(s_title)

        self.summary_label = QLabel("", summary_card)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #374151; font-size: 13px; line-height: 1.6;")
        summary_layout.addWidget(self.summary_label)
        layout.addWidget(summary_card)
        layout.addStretch(1)
        return page

    def _on_add_custom_tag(self) -> None:
        raw = self.custom_tag_edit.text().strip()
        if not raw:
            return
        self.custom_tag_edit.clear()
        if raw in self._tag_buttons:
            self._tag_buttons[raw].setChecked(True)
            return
        chip = _make_tag_chip(raw, self.tags_host)
        chip.setChecked(True)
        self._tag_buttons[raw] = chip
        self.tags_flow.addWidget(chip)
        self.tags_flow.invalidate()
        self.tags_host.updateGeometry()

    def set_editor_widget(self, widget: QWidget | None) -> None:
        """Embed an external editor (e.g. ``PersonaEditorWidget``) into Step 2."""
        if self._embedded_editor is not None:
            self._step2_layout.removeWidget(self._embedded_editor)
            self._embedded_editor.setParent(None)
            self._embedded_editor = None
        if widget is None:
            self._fallback_editor_card.setVisible(True)
            return
        self._fallback_editor_card.setVisible(False)
        self._embedded_editor = widget
        self._step2_layout.addWidget(widget, 1)

    def selected_tags(self) -> list[str]:
        return [tag for tag, btn in self._tag_buttons.items() if btn.isChecked()]

    def set_selected_tags(self, tags: Sequence[str]) -> None:
        wanted = {t.strip() for t in tags if t.strip()}
        for tag, btn in self._tag_buttons.items():
            btn.setChecked(tag in wanted)
        for tag in tags:
            cleaned = tag.strip()
            if cleaned and cleaned not in self._tag_buttons:
                chip = _make_tag_chip(cleaned, self.tags_host)
                chip.setChecked(True)
                self._tag_buttons[cleaned] = chip
                self.tags_flow.addWidget(chip)
        self.tags_flow.invalidate()

    def _default_validate_step(self, step: int) -> str | None:
        if step == 1 and not self.name_edit.text().strip():
            return "请先填写人设名称再继续。"
        return None

    def _import_dialog_spec(self) -> tuple[str, str]:
        return "导入人设文件", "人设文件 (*.role.yaml *.yaml *.yml);;所有文件 (*)"

    def _on_step_changed(self, step: int) -> None:
        if step == self.step_count() - 1:
            self.refresh_preview()

    def refresh_preview(self) -> None:
        payload = self.get_payload()
        name = payload["name"] or "未命名人设"
        tagline = payload["tagline"] or "暂无一句话简介"
        tags = payload["tags"]
        prompt = payload["system_prompt"]
        mbti = payload.get("mbti") or {}
        mbti_enabled = bool(mbti.get("enabled"))
        mbti_label = mbti_code_label(mbti) if mbti_enabled else ""
        badges: list[str] = []
        if mbti_label:
            badges.append(f"MBTI {mbti_label}")
        badges.extend(tags)
        if prompt:
            badges.append(f"设定 {len(prompt)} 字")
        self.preview_card.set_content(
            title=name,
            subtitle=tagline,
            badges=badges,
            status_badge="新建",
        )
        tags_text = "、".join(tags) if tags else "未选择"
        prompt_text = f"已填写（{len(prompt)} 字）" if prompt else "暂未填写（可创建后补充）"
        mbti_text = f"{mbti_label} 倾向" if mbti_label else "未启用"
        filter_text = (
            "已开启（注入内容安全底线）"
            if payload["filter_profanity_and_nsfw"]
            else "已关闭"
        )
        self.summary_label.setText(
            f"• 角色名称：{name}\n"
            f"• 一句话简介：{tagline}\n"
            f"• 性格标签：{tags_text}\n"
            f"• 处事逻辑：{mbti_text}\n"
            f"• 内容过滤：{filter_text}\n"
            f"• 详细设定：{prompt_text}"
        )

    def get_payload(self) -> dict[str, Any]:
        mbti_values = self.mbti_sliders.get_values()
        return {
            "name": self.name_edit.text().strip(),
            "tagline": self.tagline_edit.text().strip(),
            "tags": self.selected_tags(),
            "system_prompt": self.prompt_edit.toPlainText().strip(),
            "filter_profanity_and_nsfw": self.filter_profanity_checkbox.isChecked(),
            "mbti": {
                "enabled": self.mbti_sliders.is_mbti_enabled(),
                "ei": mbti_values["ei"],
                "sn": mbti_values["sn"],
                "tf": mbti_values["tf"],
                "jp": mbti_values["jp"],
            },
        }


class VoiceMiniWizardDialog(MiniWizardDialog):
    """3-step mini-wizard for creating a new original voice pack with live card preview."""

    def __init__(self, parent: QWidget | None = None, *, skip_choice: bool = False) -> None:
        super().__init__(
            "创建新声音",
            "填写基础信息并配置声线混合，打造独一无二的角色声音。",
            finish_text="创建声音",
            parent=parent,
            skip_choice=skip_choice,
        )
        self._embedded_mixer: QWidget | None = None

        self.set_choice_mode(True)
        self.choice_step = WizardChoiceStep(self)
        self.choice_step.create_requested.connect(self.choose_create)
        self.choice_step.import_requested.connect(self.choose_import)
        self.add_step("创建方式", self.choice_step)
        self.add_step("基础信息", self._build_step1())
        self.add_step("声线混合", self._build_step2())
        self.add_step("预览与确认", self._build_step3())

        self.step_changed.connect(self._on_step_changed)
        self.set_step_validator(self._default_validate_step)
        self.go_to_initial_step()

    def _build_step1(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(12)

        card, layout = make_card(page, margins=(20, 18, 20, 18))
        layout.setSpacing(12)

        layout.addWidget(_make_field_label("声音名称 *", card))
        self.name_edit = QLineEdit(card)
        self.name_edit.setPlaceholderText("例如：清甜晚安音、温柔御姐音")
        self.name_edit.setMinimumHeight(34)
        layout.addWidget(self.name_edit)

        layout.addWidget(_make_field_label("音色倾向", card))
        self.gender_combo = QComboBox(card)
        self.gender_combo.addItems(list(GENDER_OPTIONS))
        self.gender_combo.setMinimumHeight(34)
        layout.addWidget(self.gender_combo)

        layout.addWidget(_make_field_label("声音特点描述", card))
        self.description_edit = QTextEdit(card)
        self.description_edit.setPlaceholderText(
            "例如：音色温暖清透，语速舒缓，适合晚安电台和治愈聊天。"
        )
        self.description_edit.setFixedHeight(96)
        layout.addWidget(self.description_edit)

        page_layout.addWidget(card)
        page_layout.addStretch(1)
        return page

    def _build_step2(self) -> QWidget:
        page = QWidget(self)
        self._step2_layout = QVBoxLayout(page)
        self._step2_layout.setContentsMargins(0, 0, 0, 0)
        self._step2_layout.setSpacing(12)

        self._fallback_mixer_card, card_layout = make_card(page, margins=(20, 22, 20, 22))
        title = QLabel("声线混合配置", self._fallback_mixer_card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        card_layout.addWidget(title)

        hint = QLabel(
            "你可以点击「下一步」直接完成创建，随后在声音卡片中随时打开混音器，自由混合多条基础音色与本地干声素材。",
            self._fallback_mixer_card,
        )
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        hint.setWordWrap(True)
        card_layout.addWidget(hint)
        card_layout.addStretch(1)

        self._step2_layout.addWidget(self._fallback_mixer_card, 1)
        return page

    def _build_step3(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        stage, stage_layout = _make_preview_stage(page)
        stage_hint = QLabel("卡片效果预览", stage)
        stage_hint.setStyleSheet(_STAGE_HINT_STYLE)
        stage_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage_layout.addWidget(stage_hint)

        self.preview_card = AssetCardWidget(
            asset_id="preview_voice",
            category="voice",
            title="未命名声音",
            subtitle="",
            badges=(),
            status_badge="新建",
            primary_text=None,
            show_edit=False,
            show_delete=False,
            parent=stage,
        )
        stage_layout.addWidget(self.preview_card, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(stage)

        summary_card, summary_layout = make_card(page, margins=(20, 14, 20, 14))
        s_title = QLabel("确认信息", summary_card)
        s_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        summary_layout.addWidget(s_title)

        self.summary_label = QLabel("", summary_card)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #374151; font-size: 13px; line-height: 1.6;")
        summary_layout.addWidget(self.summary_label)
        layout.addWidget(summary_card)
        layout.addStretch(1)
        return page

    def set_mixer_widget(self, widget: QWidget | None) -> None:
        """Embed an external voice picker or mixer widget into Step 2."""
        if self._embedded_mixer is not None:
            self._step2_layout.removeWidget(self._embedded_mixer)
            self._embedded_mixer.setParent(None)
            self._embedded_mixer = None
        if widget is None:
            self._fallback_mixer_card.setVisible(True)
            return
        self._fallback_mixer_card.setVisible(False)
        self._embedded_mixer = widget
        self._step2_layout.addWidget(widget, 1)

    def _default_validate_step(self, step: int) -> str | None:
        if step == 1 and not self.name_edit.text().strip():
            return "请先填写声音名称再继续。"
        return None

    def _import_dialog_spec(self) -> tuple[str, str]:
        return (
            "导入声线文件",
            "声线文件 (*.voice.json *.json *.voicepack *.zip);;所有文件 (*)",
        )

    def _on_step_changed(self, step: int) -> None:
        if step == self.step_count() - 1:
            self.refresh_preview()

    def refresh_preview(self) -> None:
        payload = self.get_payload()
        name = payload["name"] or "未命名声音"
        gender = payload["gender"]
        description = payload["description"] or "原创混合声音，可在混音器中继续微调。"
        self.preview_card.set_content(
            title=name,
            subtitle=description,
            badges=[gender, "原创声线"],
            status_badge="新建",
        )
        self.summary_label.setText(
            f"• 声音名称：{name}\n"
            f"• 音色倾向：{gender}\n"
            f"• 声音特点：{description}"
        )

    def get_payload(self) -> dict[str, Any]:
        return {
            "name": self.name_edit.text().strip(),
            "gender": self.gender_combo.currentText(),
            "description": self.description_edit.toPlainText().strip(),
        }


class VaultMiniWizardDialog(MiniWizardDialog):
    """2-step mini-wizard for creating a new shared long-term memory vault."""

    def __init__(self, parent: QWidget | None = None, *, skip_choice: bool = False) -> None:
        super().__init__(
            "创建新记忆库",
            "创建一个独立的长期记忆库，之后可以给一个或多个角色使用。",
            finish_text="创建记忆库",
            parent=parent,
            skip_choice=skip_choice,
        )
        self._conflict_message: str | None = None
        self._import_viewer_count = 0

        self.set_choice_mode(True)
        self.choice_step = WizardChoiceStep(self)
        self.choice_step.create_requested.connect(self.choose_create)
        self.choice_step.import_requested.connect(self.choose_import)
        self.add_step("创建方式", self.choice_step)
        self.add_step("记忆库信息", self._build_step1())
        self.add_step("初始内容与确认", self._build_step2())

        self.step_changed.connect(self._on_step_changed)
        self.set_step_validator(self._default_validate_step)
        self.go_to_initial_step()

    def _build_step1(self) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(12)

        card, layout = make_card(page, margins=(20, 18, 20, 18))
        layout.setSpacing(12)

        layout.addWidget(_make_field_label("记忆库名称 *", card))
        name_row = QHBoxLayout()
        name_row.setSpacing(6)
        self.name_edit = QLineEdit(card)
        self.name_edit.setPlaceholderText("例如：小星直播记忆、深夜电台")
        self.name_edit.setToolTip("会自动保存为一个独立的记忆库")
        self.name_edit.setMinimumHeight(34)
        name_row.addWidget(self.name_edit, 1)
        layout.addLayout(name_row)

        # Inline duplicate-name warning banner slot right below name_edit
        self.conflict_banner = QFrame(card)
        self.conflict_banner.setObjectName("WarningBanner")
        self.conflict_banner.setStyleSheet(WARNING_BANNER_STYLE)
        conflict_layout = QHBoxLayout(self.conflict_banner)
        conflict_layout.setContentsMargins(12, 8, 12, 8)
        self.conflict_label = QLabel("", self.conflict_banner)
        self.conflict_label.setWordWrap(True)
        self.conflict_label.setStyleSheet(
            "color: #9a3412; font-size: 12px; background: transparent;"
        )
        conflict_layout.addWidget(self.conflict_label, 1)
        self.conflict_banner.setVisible(False)
        layout.addWidget(self.conflict_banner)

        layout.addWidget(_make_field_label("用途说明", card))
        self.description_edit = QLineEdit(card)
        self.description_edit.setPlaceholderText("可选，例如：主号长期粉丝与直播梗记忆")
        self.description_edit.setMinimumHeight(34)
        layout.addWidget(self.description_edit)

        tip = QLabel(
            "起一个好认的名字即可（中文也可以）；不同记忆库之间相互隔离、互不覆盖。",
            card,
        )
        tip.setStyleSheet(MUTED_TEXT_STYLE)
        tip.setWordWrap(True)
        layout.addWidget(tip)

        page_layout.addWidget(card)
        page_layout.addStretch(1)
        return page

    def _build_step2(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        input_card, input_layout = make_card(page, margins=(20, 16, 20, 16))
        input_layout.addWidget(
            _make_field_label("初始记忆内容（可选，留空也可先创建空记忆库）", input_card)
        )
        self.initial_content_edit = QTextEdit(input_card)
        self.initial_content_edit.setPlaceholderText(
            "每行输入一条初始记忆或背景备注，例如：\n"
            "主播喜欢深夜玩独立解密游戏\n"
            "常驻观众小李爱听轻松抒情的钢琴曲"
        )
        self.initial_content_edit.setMinimumHeight(110)
        self.initial_content_edit.textChanged.connect(self.refresh_preview)
        input_layout.addWidget(self.initial_content_edit)
        layout.addWidget(input_card)

        stage, stage_layout = _make_preview_stage(page)
        stage_hint = QLabel("卡片效果预览", stage)
        stage_hint.setStyleSheet(_STAGE_HINT_STYLE)
        stage_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage_layout.addWidget(stage_hint)

        self.preview_card = AssetCardWidget(
            asset_id="preview_vault",
            category="vault",
            title="未命名",
            subtitle="",
            badges=(),
            status_badge="新建",
            primary_text=None,
            show_edit=False,
            show_delete=False,
            parent=stage,
        )
        stage_layout.addWidget(self.preview_card, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(stage)
        layout.addStretch(1)
        return page

    def set_name_conflict(self, message: str | None) -> None:
        """Display or clear the inline duplicate-name conflict warning below ``name_edit``."""
        cleaned = (message or "").strip()
        self._conflict_message = cleaned or None
        if cleaned:
            self.conflict_label.setText(cleaned)
            self.conflict_banner.setVisible(True)
        else:
            self.conflict_label.clear()
            self.conflict_banner.setVisible(False)

    def has_name_conflict(self) -> bool:
        return bool(self._conflict_message)

    def _default_validate_step(self, step: int) -> str | None:
        if step == 1:
            if not self.name_edit.text().strip():
                return "请先输入记忆库名称再继续。"
            if self._conflict_message:
                return self._conflict_message
        return None

    def _import_dialog_spec(self) -> tuple[str, str]:
        return "导入记忆库文件", "记忆库文件 (*.vault.json *.json);;所有文件 (*)"

    def _on_step_changed(self, step: int) -> None:
        if step == self.step_count() - 1:
            self.refresh_preview()

    def refresh_preview(self) -> None:
        payload = self.get_payload()
        raw_name = payload["name"] or "未命名"
        display_name = raw_name[:-3] if raw_name.lower().endswith(".db") else raw_name
        desc = payload["description"] or "独立长期记忆库，可以给一个或多个角色使用。"
        lines = [line.strip() for line in payload["initial_content"].splitlines() if line.strip()]
        badges = [f"初始 {len(lines)} 条" if lines else "空白记忆库", "独立存储"]
        if self._import_viewer_count > 0:
            badges.append(f"观众档案 {self._import_viewer_count} 位")
        self.preview_card.set_content(
            title=display_name,
            subtitle=desc,
            badges=badges,
            status_badge="新建",
        )

    def get_payload(self) -> dict[str, Any]:
        return {
            "name": self.name_edit.text().strip(),
            "description": self.description_edit.text().strip(),
            "initial_content": self.initial_content_edit.toPlainText().strip(),
        }


__all__ = [
    "DEFAULT_PERSONA_TAGS",
    "DISCARD_TEXT",
    "DISCARD_TITLE",
    "GENDER_OPTIONS",
    "HEADER_IMPORT_TEXT",
    "MiniWizardDialog",
    "PersonaMiniWizardDialog",
    "VaultMiniWizardDialog",
    "VoiceMiniWizardDialog",
]
