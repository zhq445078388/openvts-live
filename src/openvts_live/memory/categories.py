"""Single-source memory consolidation dimensions shared by storage, runtime, MCP, and UI."""

from __future__ import annotations

MEMORY_CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("fact", "事实", "#0067c0"),
    ("preference", "偏好", "#7c3aed"),
    ("event", "事件", "#0891b2"),
    ("relationship", "关系", "#ec4899"),
    ("topic", "话题", "#059669"),
    ("gag", "直播间梗", "#d97706"),
    ("promise", "承诺待办", "#e11d48"),
)

_CATEGORY_KEYS: tuple[str, ...] = tuple(key for key, _, _ in MEMORY_CATEGORIES)
_CATEGORY_LABELS: dict[str, str] = {key: label for key, label, _ in MEMORY_CATEGORIES}
_CATEGORY_COLORS: dict[str, str] = {key: color for key, _, color in MEMORY_CATEGORIES}
_LABEL_TO_KEY: dict[str, str] = {label: key for key, label, _ in MEMORY_CATEGORIES}


def normalize_memory_category(raw: str) -> str:
    """Return the canonical category key for a strict key or Chinese label."""
    if not isinstance(raw, str):
        raise ValueError("记忆维度必须是字符串，允许值：" + ", ".join(_CATEGORY_KEYS))
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("记忆维度不能为空，允许值：" + ", ".join(_CATEGORY_KEYS))
    key = cleaned.lower()
    if key in _CATEGORY_LABELS:
        return key
    if cleaned in _LABEL_TO_KEY:
        return _LABEL_TO_KEY[cleaned]
    raise ValueError(
        f"未知记忆维度「{cleaned}」，允许值：{', '.join(_CATEGORY_KEYS)} 或对应中文名称。"
    )


def memory_category_label(cat: str) -> str:
    """Return the concise Chinese display label for a category key or label."""
    return _CATEGORY_LABELS[normalize_memory_category(cat)]


def memory_category_color(cat: str) -> str:
    """Return the accent hex color for a category key or label."""
    return _CATEGORY_COLORS[normalize_memory_category(cat)]


__all__ = [
    "MEMORY_CATEGORIES",
    "memory_category_color",
    "memory_category_label",
    "normalize_memory_category",
]
