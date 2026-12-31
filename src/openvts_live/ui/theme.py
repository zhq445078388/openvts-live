"""Shared lightweight styling helpers for the Windows 11 Fluent desktop shell."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

APP_BRAND_NAME = "NakaLive"
APP_LEGACY_NAME = "OpenVTS-Live"
APP_TAGLINE_ZH = "你的 AI 中之人"
APP_TAGLINE_EN = "Give your virtual character a mind, a voice, and a life."
APP_POSITIONING_ZH = "接入 VTube Studio 的 AI 虚拟主播软件"
APP_REPO_URL = "https://github.com/zhq445078388/openvts-live"
APP_HOMEPAGE_URL = "http://shajincheng.com/OpenVTS-Live.html"

TRACK_PALETTE: tuple[str, ...] = (
    "#ec4899",
    "#7c3aed",
    "#0067c0",
    "#059669",
    "#d97706",
    "#0891b2",
    "#e11d48",
    "#4f46e5",
)

CATEGORY_ACCENTS: dict[str, dict[str, str]] = {
    "preset": {
        "accent": "#0067c0",
        "accent_hover": "#005a9e",
        "soft_bg": "#eff6ff",
        "border_hover": "#93c5fd",
        "pill_fg": "#00509e",
        "pill_bg": "#e0f2fe",
        "label": "预设",
    },
    "persona": {
        "accent": "#7c3aed",
        "accent_hover": "#6d28d9",
        "soft_bg": "#f5f3ff",
        "border_hover": "#c4b5fd",
        "pill_fg": "#6d28d9",
        "pill_bg": "#ede9fe",
        "label": "人设",
    },
    "voice": {
        "accent": "#ec4899",
        "accent_hover": "#db2777",
        "soft_bg": "#fdf2f8",
        "border_hover": "#f9a8d4",
        "pill_fg": "#be185d",
        "pill_bg": "#fce7f3",
        "label": "声音",
    },
    "vault": {
        "accent": "#059669",
        "accent_hover": "#047857",
        "soft_bg": "#ecfdf5",
        "border_hover": "#6ee7b7",
        "pill_fg": "#047857",
        "pill_bg": "#d1fae5",
        "label": "记忆库",
    },
}

CARD_STYLE = """
QFrame#SurfaceCard {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
}
"""

ASSET_CARD_STYLE = """
QFrame#AssetCard {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
}
"""

ADD_ASSET_CARD_STYLE = """
QFrame#AddAssetCard {
    background-color: #f9fafb;
    border: 1.5px dashed #cbd5e1;
    border-radius: 12px;
}
"""

ADD_ASSET_CARD_HOVER_STYLE = """
QFrame#AddAssetCard {
    background-color: #f0f7ff;
    border: 1.5px dashed #0067c0;
    border-radius: 12px;
}
"""

WARNING_BANNER_STYLE = """
QFrame#WarningBanner {
    background-color: #fff7ed;
    border: 1px solid #fdba74;
    border-radius: 8px;
}
"""

ERROR_BANNER_STYLE = """
QFrame#ErrorBanner {
    background-color: #fef2f2;
    border: 1px solid #fca5a5;
    border-radius: 8px;
}
"""

SUCCESS_BANNER_STYLE = """
QFrame#SuccessBanner {
    background-color: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 8px;
}
"""

BUILTIN_BANNER_STYLE = """
QFrame#BuiltinBanner {
    background-color: #f0f7ff;
    border: 1px solid #bfdbfe;
    border-radius: 8px;
}
"""

WIZARD_STEP_CIRCLE_ACTIVE_STYLE = (
    "background-color: #0067c0; color: #ffffff; border: none; "
    "border-radius: 13px; font-size: 12px; font-weight: 600;"
)

WIZARD_STEP_CIRCLE_DONE_STYLE = (
    "background-color: #059669; color: #ffffff; border: none; "
    "border-radius: 13px; font-size: 12px; font-weight: 600;"
)

WIZARD_STEP_CIRCLE_PENDING_STYLE = (
    "background-color: #f3f4f6; color: #6b7280; border: 1px solid #e5e7eb; "
    "border-radius: 13px; font-size: 12px; font-weight: 600;"
)

WIZARD_CONNECTOR_DONE_STYLE = "background-color: #059669; border: none;"
WIZARD_CONNECTOR_PENDING_STYLE = "background-color: #e5e7eb; border: none;"

CARD_GHOST_BTN_STYLE = """
QPushButton {
    background-color: transparent;
    color: #374151;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #f3f4f6;
    color: #111827;
}
QPushButton:pressed {
    background-color: #e5e7eb;
}
"""

CARD_DANGER_GHOST_BTN_STYLE = """
QPushButton {
    background-color: transparent;
    color: #6b7280;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #fef2f2;
    color: #dc2626;
}
QPushButton:pressed {
    background-color: #fee2e2;
    color: #b91c1c;
}
"""

CHECKABLE_BUTTON_STYLE = """
QPushButton {
    background-color: #f3f4f6;
    color: #374151;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 13px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #e5e7eb;
    border-color: #9ca3af;
}
QPushButton:pressed {
    background-color: #dbeafe;
    border-color: #60a5fa;
}
QPushButton:checked {
    background-color: #0067c0;
    color: #ffffff;
    border: 1px solid #0067c0;
    font-weight: 600;
}
QPushButton:checked:hover {
    background-color: #005a9e;
    border-color: #005a9e;
}
QPushButton:disabled {
    background-color: #f3f4f6;
    color: #9ca3af;
    border-color: #e5e7eb;
}
QPushButton:checked:disabled {
    background-color: #93c5fd;
    color: #ffffff;
    border-color: #93c5fd;
}
"""

MUTED_TEXT_STYLE = "color: #6b7280; font-size: 12px;"
TITLE_TEXT_STYLE = "color: #111827; font-size: 20px; font-weight: 600;"
SUBTITLE_TEXT_STYLE = "color: #374151; font-size: 14px; font-weight: 600;"


def get_category_accent(category: str) -> dict[str, str]:
    """Return the Fluent accent token dictionary for a card category."""
    return CATEGORY_ACCENTS.get(category, CATEGORY_ACCENTS["preset"])


def build_asset_card_style(
    category: str,
    *,
    hovered: bool = False,
    selected: bool = False,
) -> str:
    """Build QSS for an ``AssetCardWidget`` matching its category accent."""
    tokens = get_category_accent(category)
    if selected:
        return (
            "QFrame#AssetCard {"
            f" background-color: {tokens['soft_bg']};"
            f" border: 1.5px solid {tokens['accent']};"
            " border-radius: 12px;"
            "}"
        )
    if hovered:
        return (
            "QFrame#AssetCard {"
            " background-color: #f8fbff;"
            f" border: 1px solid {tokens['border_hover']};"
            " border-radius: 12px;"
            "}"
        )
    return ASSET_CARD_STYLE


def build_card_primary_btn_style(category: str) -> str:
    """Build compact category-accented primary button QSS for card footers."""
    tokens = get_category_accent(category)
    return (
        "QPushButton {"
        f" background-color: {tokens['accent']};"
        " color: #ffffff;"
        " border: none;"
        " border-radius: 6px;"
        " padding: 4px 12px;"
        " font-size: 12px;"
        " font-weight: 600;"
        "}"
        "QPushButton:hover {"
        f" background-color: {tokens['accent_hover']};"
        "}"
        "QPushButton:pressed {"
        f" background-color: {tokens['accent_hover']};"
        "}"
        "QPushButton:disabled {"
        " background-color: #e5e7eb;"
        " color: #9ca3af;"
        "}"
    )


def build_wizard_step_circle_style(state: str) -> str:
    """Return circle badge QSS for wizard step state: ``active``, ``done``, or ``pending``."""
    if state == "active":
        return WIZARD_STEP_CIRCLE_ACTIVE_STYLE
    if state == "done":
        return WIZARD_STEP_CIRCLE_DONE_STYLE
    return WIZARD_STEP_CIRCLE_PENDING_STYLE


def build_wizard_step_label_style(state: str) -> str:
    """Return text QSS for wizard step label state: ``active``, ``done``, or ``pending``."""
    if state == "active":
        return "color: #0067c0; font-size: 13px; font-weight: 600;"
    if state == "done":
        return "color: #047857; font-size: 13px; font-weight: 500;"
    return "color: #6b7280; font-size: 13px; font-weight: 400;"


def make_pill_label(
    text: str,
    fg: str = "#374151",
    bg: str = "#f3f4f6",
    parent: QWidget | None = None,
) -> QLabel:
    """Create a compact rounded pill badge label."""
    label = QLabel(text, parent)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedHeight(22)
    label.setStyleSheet(
        f"QLabel {{"
        f" color: {fg};"
        f" background-color: {bg};"
        " border: none;"
        " border-radius: 11px;"
        " padding: 0px 9px;"
        " font-size: 11px;"
        " font-weight: 500;"
        "}"
    )
    return label


def make_card(
    parent: QWidget | None = None, margins: tuple[int, int, int, int] = (16, 14, 16, 14)
) -> tuple[QFrame, QVBoxLayout]:
    """Create a clean white surface card with a vertical layout."""
    card = QFrame(parent)
    card.setObjectName("SurfaceCard")
    card.setStyleSheet(CARD_STYLE)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(*margins)
    layout.setSpacing(10)
    return card, layout


__all__ = [
    "ADD_ASSET_CARD_HOVER_STYLE",
    "ADD_ASSET_CARD_STYLE",
    "ASSET_CARD_STYLE",
    "CARD_DANGER_GHOST_BTN_STYLE",
    "CARD_GHOST_BTN_STYLE",
    "CARD_STYLE",
    "CATEGORY_ACCENTS",
    "CHECKABLE_BUTTON_STYLE",
    "ERROR_BANNER_STYLE",
    "MUTED_TEXT_STYLE",
    "BUILTIN_BANNER_STYLE",
    "SUBTITLE_TEXT_STYLE",
    "SUCCESS_BANNER_STYLE",
    "TITLE_TEXT_STYLE",
    "TRACK_PALETTE",
    "WARNING_BANNER_STYLE",
    "WIZARD_CONNECTOR_DONE_STYLE",
    "WIZARD_CONNECTOR_PENDING_STYLE",
    "WIZARD_STEP_CIRCLE_ACTIVE_STYLE",
    "WIZARD_STEP_CIRCLE_DONE_STYLE",
    "WIZARD_STEP_CIRCLE_PENDING_STYLE",
    "build_asset_card_style",
    "build_card_primary_btn_style",
    "build_wizard_step_circle_style",
    "build_wizard_step_label_style",
    "get_category_accent",
    "make_card",
    "make_pill_label",
]
