"""Plain-language voice environment hints shared by UI surfaces.

Storage guards return diagnostic strings written for maintainers (paths, CLI
flags and internal terminology).  UI surfaces show a short, natural sentence
first and keep the raw diagnostic only in tooltips / secondary details.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

VOICE_ENV_REPAIR_HINT_ZH = "语音环境需要修复，请在设置里点「安装 / 修复」重新检查。"
VOICE_DATA_MIGRATION_HINT_ZH = "语音数据目录需要迁移，请先检查数据目录位置。"


def is_private_python_gate(gate: Mapping[str, Any] | None) -> bool:
    return str((gate or {}).get("blocked_reason") or "").startswith("private_python_")


def voice_gate_user_hint(gate: Mapping[str, Any] | None) -> str:
    return VOICE_ENV_REPAIR_HINT_ZH if is_private_python_gate(gate) else VOICE_DATA_MIGRATION_HINT_ZH


def voice_gate_technical_detail(gate: Mapping[str, Any] | None) -> str:
    data = gate if isinstance(gate, Mapping) else {}
    parts: list[str] = []
    for key in ("hint_zh", "repair_hint", "migration_hint"):
        value = str(data.get(key) or "").strip()
        if value and value not in parts:
            parts.append(value)
    return "\n".join(parts)


def voice_gate_tooltip(gate: Mapping[str, Any] | None) -> str:
    detail = voice_gate_technical_detail(gate)
    return f"{voice_gate_user_hint(gate)}\n{detail}" if detail else voice_gate_user_hint(gate)


def voice_gate_badge_label(gate: Mapping[str, Any] | None) -> str:
    return "需要修复环境" if is_private_python_gate(gate) else "需要迁移数据"


def voice_gate_blocked_status(gate: Mapping[str, Any] | None) -> dict[str, Any]:
    data = gate if isinstance(gate, Mapping) else {}
    hint = voice_gate_user_hint(data)
    return {
        "ready": False,
        "blocked": True,
        "blocked_reason": str(data.get("blocked_reason") or ""),
        "migration_hint": str(data.get("migration_hint") or "").strip(),
        "repair_hint": str(data.get("repair_hint") or "").strip(),
        "hint_zh": hint,
        "reason_zh": hint,
        "summary_zh": hint,
        "detail_zh": voice_gate_technical_detail(data),
        "path": str(data.get("path") or ""),
    }


__all__ = [
    "VOICE_DATA_MIGRATION_HINT_ZH",
    "VOICE_ENV_REPAIR_HINT_ZH",
    "is_private_python_gate",
    "voice_gate_badge_label",
    "voice_gate_blocked_status",
    "voice_gate_technical_detail",
    "voice_gate_tooltip",
    "voice_gate_user_hint",
]
