"""Packaged-aware path resolvers for runtime assets and bundled private dependencies."""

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


def resolve_bundled_runtime_deps_dir(subpath: str) -> Path | None:
    """Resolve ``<install_root>/runtime/deps/<subpath>`` for packaged private native deps.

    Returns ``None`` if not present; never falls back to arbitrary ``build/`` directories.
    """
    rel = Path(subpath)
    candidates: list[Path] = []
    env_root = os.environ.get("OPENVTS_APP_ROOT")
    if env_root and env_root.strip():
        root = Path(env_root.strip()).expanduser().resolve()
        candidates.append(root / "runtime" / "deps" / rel)
        candidates.append(root / "deps" / rel)
    try:
        exe = Path(sys.executable).resolve()
        # Packaged layout: <root>/runtime/python/python.exe -> <root>/runtime/deps/<subpath>
        if len(exe.parents) >= 2:
            candidates.append(exe.parents[1] / "deps" / rel)
        if len(exe.parents) >= 3:
            candidates.append(exe.parents[2] / "runtime" / "deps" / rel)
            candidates.append(exe.parents[2] / "deps" / rel)
    except OSError:
        pass
    here = Path(__file__).resolve()
    # Installed site-packages layout: <root>/runtime/python/Lib/site-packages/openvts_live/storage/...
    if len(here.parents) >= 6:
        candidates.append(here.parents[5] / "deps" / rel)
    if len(here.parents) >= 7:
        candidates.append(here.parents[6] / "runtime" / "deps" / rel)
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_dir():
            return candidate
    return None


__all__ = [
    "resolve_bundled_runtime_deps_dir",
    "resolve_console_python_exe",
]
