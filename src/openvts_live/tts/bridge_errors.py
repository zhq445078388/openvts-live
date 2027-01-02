"""Shared classification/wording for GPT-SoVITS neutral-reference bridge failures."""

from __future__ import annotations

_BRIDGE_MARKERS: tuple[str, ...] = (
    "gpt-sovits",
    "gpt_sovits",
    "gpt sovits",
    "标准档语音",
    "标准档",
    "高档声线未定稿参考音",
    "参考音桥接",
    "中性参考音",
    "neutral_reference",
    "neutral reference",
    "neutral anchor",
    "synthesize_neutral_anchor",
)

_DEPENDENCY_MARKERS: tuple[str, ...] = (
    "modulenotfounderror",
    "no module named",
    "importerror",
    "缺少",
    "缺失",
    "未就绪",
    "尚未就绪",
    "not ready",
    "not_ready",
    "尚未安装",
    "未安装",
    "not installed",
    "missing",
    "首帧异常",
    "dll load failed",
    "cannot import name",
)

_STRONG_BRIDGE_PHRASES: tuple[str, ...] = (
    "gpt-sovits-low 首帧异常",
    "gpt-sovits-medium 首帧异常",
    "高档声线未定稿参考音",
    "请先安装标准档 gpt-sovits",
    "gpt_sovits_v2proplus 尚未就绪",
    "gpt-sovits v2proplus 尚未就绪",
    "标准档 gpt-sovits v2proplus",
)

_BRIDGE_DEPENDENCY_PREFIX = (
    "高档声线未定稿参考音需要标准档 GPT-SoVITS v2ProPlus 提供参考音，"
    "但标准档语音的运行环境尚未就绪或缺 Python 依赖（例如 torch）。"
    "请先安装或修复标准档语音。"
)


def is_gpt_sovits_bridge_dependency_error(detail: str) -> bool:
    """Return True when ``detail`` points to the GPT-SoVITS reference bridge.

    A bridge failure is either a strong explicit phrase (for example
    ``gpt-sovits-low 首帧异常`` or ``高档声线未定稿参考音``) or a bridge context
    combined with a missing/unready dependency marker.
    """
    low = str(detail or "").strip().lower()
    if not low:
        return False
    if any(phrase in low for phrase in _STRONG_BRIDGE_PHRASES):
        return True
    has_bridge = any(marker in low for marker in _BRIDGE_MARKERS)
    has_dependency = any(marker in low for marker in _DEPENDENCY_MARKERS)
    return has_bridge and has_dependency


def ensure_bridge_dependency_detail(detail: str) -> str:
    """Wrap a bridge runtime dependency failure in clear Chinese while keeping detail."""
    clean = str(detail or "").strip()
    low = clean.lower()
    if "请先安装标准档 gpt-sovits" in low or "需要标准档 gpt-sovits v2proplus" in low:
        return clean
    if not clean:
        return _BRIDGE_DEPENDENCY_PREFIX
    return f"{_BRIDGE_DEPENDENCY_PREFIX}原始错误：{clean}"


__all__ = [
    "ensure_bridge_dependency_detail",
    "is_gpt_sovits_bridge_dependency_error",
]
