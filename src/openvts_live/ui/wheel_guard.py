"""Application-wide scroll-wheel guard for spinboxes, combo boxes, and sliders."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QScrollBar,
    QWidget,
)

_GUARD_ATTR = "_openvts_wheel_guard"


def _is_inside_popup_view(widget: QWidget) -> bool:
    """Return True when ``widget`` belongs to an open dropdown/popup view."""
    cur: QWidget | None = widget
    while cur is not None:
        if isinstance(cur, QAbstractItemView):
            return True
        if cur.windowType() == Qt.WindowType.Popup:
            return True
        if cur.isWindow():
            break
        cur = cur.parentWidget()
    return False


def _find_enclosing_scroll_area(widget: QWidget) -> QAbstractScrollArea | None:
    """Find the nearest non-item-view ancestor scroll area within the same window."""
    cur = widget.parentWidget()
    while cur is not None:
        if isinstance(cur, QAbstractScrollArea) and not isinstance(cur, QAbstractItemView):
            return cur
        if cur.isWindow():
            break
        cur = cur.parentWidget()
    return None


class ScrollWheelGuardFilter(QObject):
    """Prevent mouse-wheel scrolling from accidentally mutating form controls.

    - ``QAbstractSpinBox`` (int/double, including Fluent spin boxes) and
      ``QComboBox`` (closed dropdowns) always block wheel adjustments.
    - ``QAbstractSlider`` (excluding ``QScrollBar``) blocks wheel adjustments
      when nested inside a ``QAbstractScrollArea``.
    - Open combo-box popup lists (``QAbstractItemView`` / popup windows) and
      widgets with ``allow_wheel_adjust=True`` remain scrollable as usual.
    - Blocked events are forwarded to the enclosing scroll area's viewport so
      scrolling pages smoothly continues to work.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if self._forwarding or event.type() != QEvent.Type.Wheel:
            return False
        if not isinstance(obj, QWidget):
            return False
        if obj.property("allow_wheel_adjust") is True:
            return False
        if isinstance(obj, QScrollBar):
            return False
        if _is_inside_popup_view(obj):
            return False

        is_spin_or_combo = isinstance(obj, (QAbstractSpinBox, QComboBox))
        scroll_area: QAbstractScrollArea | None = None
        if is_spin_or_combo:
            scroll_area = _find_enclosing_scroll_area(obj)
        elif isinstance(obj, QAbstractSlider):
            scroll_area = _find_enclosing_scroll_area(obj)
            if scroll_area is None:
                return False
        else:
            return False

        event.ignore()
        if scroll_area is not None:
            viewport = scroll_area.viewport()
            if viewport is not None and isinstance(event, QWheelEvent):
                self._forwarding = True
                try:
                    QCoreApplication.sendEvent(viewport, event)
                finally:
                    self._forwarding = False
        return True


def install_global_wheel_guard(
    app: QApplication | QCoreApplication | None = None,
) -> ScrollWheelGuardFilter | None:
    """Install a single idempotent ``ScrollWheelGuardFilter`` on ``app``."""
    target = app if app is not None else QCoreApplication.instance()
    if target is None:
        return None
    existing = getattr(target, _GUARD_ATTR, None)
    if isinstance(existing, ScrollWheelGuardFilter):
        return existing
    guard = ScrollWheelGuardFilter(target)
    target.installEventFilter(guard)
    setattr(target, _GUARD_ATTR, guard)
    return guard


__all__ = [
    "ScrollWheelGuardFilter",
    "install_global_wheel_guard",
]
