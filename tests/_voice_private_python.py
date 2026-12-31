"""Shared offline test helpers for installing a real working app-private Python.

Used across voice_env_guard / UI / preflight regression suites so fixtures never
rely on fake ``b"stub-python"`` files that would fail real PE + launch probes.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import venv
from pathlib import Path

_UTF16LE_LAUNCHER = "python-launcher-for-windows".encode("utf-16le")
_UTF16LE_PYVENV = "pyvenv.cfg".encode("utf-16le")
_CACHED_LAUNCHER_BYTES: bytes | None = None


def _is_windows_venv_launcher(exe_path: Path) -> bool:
    if os.name != "nt" or not exe_path.is_file():
        return False
    try:
        raw_lower = exe_path.read_bytes()[: 4 * 1024 * 1024].lower()
    except OSError:
        return False
    has_launcher = (
        b"python-launcher-for-windows" in raw_lower or _UTF16LE_LAUNCHER in raw_lower
    )
    has_pyvenv = b"pyvenv.cfg" in raw_lower or _UTF16LE_PYVENV in raw_lower
    return bool(has_launcher and has_pyvenv)


def _get_windows_venv_launcher_bytes() -> bytes:
    global _CACHED_LAUNCHER_BYTES
    if _CACHED_LAUNCHER_BYTES is not None:
        return _CACHED_LAUNCHER_BYTES

    cur_exe = Path(sys.executable)
    if _is_windows_venv_launcher(cur_exe):
        _CACHED_LAUNCHER_BYTES = cur_exe.read_bytes()
        return _CACHED_LAUNCHER_BYTES

    with tempfile.TemporaryDirectory(prefix="ovts_venv_launcher_") as tmp_dir:
        tmp_venv = Path(tmp_dir) / "v"
        builder = venv.EnvBuilder(system_site_packages=False, symlinks=False, with_pip=False)
        builder.create(tmp_venv)
        launcher = tmp_venv / "Scripts" / "python.exe"
        _CACHED_LAUNCHER_BYTES = launcher.read_bytes()
        return _CACHED_LAUNCHER_BYTES


def install_valid_private_python(
    install_root: Path,
    *,
    venv_layout: bool = False,
) -> Path:
    """Install a real, launchable app-private Python under ``<install_root>/runtime/python``.

    On Windows, places the CPython venv launcher at ``runtime/python/python.exe``
    (or ``runtime/python/Scripts/python.exe`` when ``venv_layout=True``) alongside
    a minimal ``pyvenv.cfg`` pointing ``home`` to ``sys.base_prefix``.
    """
    private_root = Path(install_root) / "runtime" / "python"
    private_root.mkdir(parents=True, exist_ok=True)

    ver = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    cfg_text = (
        f"home = {sys.base_prefix}\n"
        "include-system-site-packages = false\n"
        f"version = {ver}\n"
    )

    if os.name == "nt":
        target = (
            private_root / "Scripts" / "python.exe"
            if venv_layout
            else private_root / "python.exe"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_get_windows_venv_launcher_bytes())
        (private_root / "pyvenv.cfg").write_text(cfg_text, encoding="utf-8")
        return target

    builder = venv.EnvBuilder(system_site_packages=False, symlinks=False, with_pip=False)
    builder.create(private_root)
    bin_py = private_root / "bin" / "python"
    if venv_layout:
        return bin_py
    target = private_root / "python"
    if not target.exists():
        shutil.copy2(bin_py, target)
    return target


__all__ = ["install_valid_private_python"]
