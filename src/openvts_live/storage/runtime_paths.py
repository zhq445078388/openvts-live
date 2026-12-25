"""Packaged-aware path resolvers for runtime assets (vendor/voice-mixer & bootstrap script)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _app_root_candidates() -> list[Path]:
    """Return candidate directories that may contain staged ``runtime/app`` files."""
    candidates: list[Path] = []
    env_root = os.environ.get("OPENVTS_APP_ROOT")
    if env_root and env_root.strip():
        root = Path(env_root.strip()).expanduser().resolve()
        candidates.append(root / "runtime" / "app")
        candidates.append(root)

    try:
        exe = Path(sys.executable).resolve()
        # Packaged layout: <root>/runtime/python/python.exe -> <root>/runtime/app
        if len(exe.parents) >= 3:
            candidates.append(exe.parents[2] / "app")
        if len(exe.parents) >= 2:
            candidates.append(exe.parents[1] / "app")
    except OSError:
        pass

    here = Path(__file__).resolve()
    # Dev layout: <repo>/src/openvts_live/storage/runtime_paths.py -> <repo>
    if len(here.parents) >= 4:
        candidates.append(here.parents[3])
    # Fallback relative to site-packages or nested layouts
    if len(here.parents) >= 5:
        candidates.append(here.parents[4])

    candidates.append(Path.cwd().resolve())

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


def resolve_vendor_voicemixer_dir() -> Path:
    """Resolve ``vendor/voice-mixer`` for both dev source checkouts and packaged builds."""
    candidates: list[Path] = []
    for root in _app_root_candidates():
        candidates.append(root / "vendor" / "voice-mixer")
    for candidate in candidates:
        if (candidate / "voicelab" / "engine.py").is_file():
            return candidate
    # Return the highest-priority expected location for actionable error messages.
    return candidates[0] if candidates else Path("vendor") / "voice-mixer"


def resolve_bootstrap_voicelab_script() -> Path | None:
    """Resolve ``bootstrap_voicelab.ps1`` for both dev checkouts and packaged builds."""
    candidates: list[Path] = []
    for root in _app_root_candidates():
        # Packaged builds stage directly at runtime/app/bootstrap_voicelab.ps1
        candidates.append(root / "bootstrap_voicelab.ps1")
        # Dev checkouts keep it at <repo>/scripts/bootstrap_voicelab.ps1
        candidates.append(root / "scripts" / "bootstrap_voicelab.ps1")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_bootstrap_qwen_tts_script() -> Path | None:
    """Resolve ``bootstrap_qwen_tts.ps1`` for both dev checkouts and packaged builds."""
    candidates: list[Path] = []
    for root in _app_root_candidates():
        candidates.append(root / "bootstrap_qwen_tts.ps1")
        candidates.append(root / "scripts" / "bootstrap_qwen_tts.ps1")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def resolve_console_python_exe(executable: str | Path | None = None) -> str:
    """Return a console-capable Python executable (``pythonw.exe`` -> sibling ``python.exe``)."""
    raw = str(executable).strip() if executable is not None else ""
    if not raw:
        raw = sys.executable
    exe_path = Path(raw)
    name_lower = exe_path.name.lower()
    if name_lower in {"pythonw.exe", "pythonw"}:
        sibling_name = "python.exe" if name_lower == "pythonw.exe" else "python"
        sibling = exe_path.with_name(sibling_name)
        if sibling.is_file():
            return str(sibling)
    return str(exe_path)


__all__ = [
    "resolve_bootstrap_qwen_tts_script",
    "resolve_bootstrap_voicelab_script",
    "resolve_console_python_exe",
    "resolve_vendor_voicemixer_dir",
]
