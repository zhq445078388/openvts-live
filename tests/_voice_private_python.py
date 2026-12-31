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
from typing import Any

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
    # Always overwrite: callers may pre-seed an invalid/corrupt file at the target
    # path to exercise validation recovery, and a stale copy must not win.
    shutil.copy2(bin_py, target)
    return target


def install_fake_gpu_torch_for_host(
    install_root: Path,
    *,
    backend: str | None = None,
) -> Path:
    """Install a minimal pure-file GPU ``torch/version.py`` stub matching the host GPU.

    Used by offline tier-rule / UI fixtures that expect ``medium`` GPU tier to
    pass ``voice_env_guard`` fast checks without importing real PyTorch.
    """
    resolved_be = str(backend or "").strip().lower()
    if resolved_be not in ("rocm", "cuda"):
        try:
            from openvts_live.storage.hardware import probe_hardware

            hw = probe_hardware()
            best = hw.get("best_gpu") if isinstance(hw, dict) else None
            vendor = str((best or {}).get("vendor") or "").strip().upper()
            resolved_be = "cuda" if vendor == "NVIDIA" else "rocm"
        except Exception:
            resolved_be = "rocm"

    private_root = Path(install_root) / "runtime" / "python"
    if os.name == "nt":
        sp = private_root / "Lib" / "site-packages"
    else:
        lib_dir = private_root / "lib"
        candidates = (
            sorted(p for p in lib_dir.glob("python*/site-packages") if p.is_dir())
            if lib_dir.is_dir()
            else []
        )
        sp = (
            candidates[0]
            if candidates
            else lib_dir / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        )
    torch_dir = sp / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    if resolved_be == "cuda":
        ver = "2.6.0+cu126"
        ver_py = (
            "from typing import Optional\n"
            f"__version__ = '{ver}'\n"
            "cuda: Optional[str] = '12.6'\n"
            "hip: Optional[str] = None\n"
        )
    else:
        ver = "2.11.0+rocm10.0.0"
        ver_py = (
            "from typing import Optional\n"
            f"__version__ = '{ver}'\n"
            "cuda: Optional[str] = None\n"
            "hip: Optional[str] = '10.0.0'\n"
        )
    (torch_dir / "__init__.py").write_text(f"__version__ = '{ver}'\n", encoding="utf-8")
    ver_file = torch_dir / "version.py"
    ver_file.write_text(ver_py, encoding="utf-8")
    dist_info = sp / f"torch-{ver}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: torch\nVersion: {ver}\n",
        encoding="utf-8",
    )
    return ver_file


def make_gpu_hardware_report(
    *,
    vendor: str = "AMD",
    vram_gb: int = 32,
    cpu_cores: int = 16,
    ram_mb: int = 65536,
) -> dict[str, Any]:
    """Build a deterministic GPU-capable HardwareReport without probing the host."""
    from openvts_live.storage.hardware import RawAdapterDescriptor, probe_hardware

    if vendor.upper() == "NVIDIA":
        adapter = RawAdapterDescriptor(
            name="NVIDIA GeForce RTX 4090",
            vendor_id=0x10DE,
            device_id=0x2684,
            dedicated_vram_bytes=vram_gb * 1024**3,
            shared_system_memory_bytes=16 * 1024**3,
            flags=0,
        )
    else:
        adapter = RawAdapterDescriptor(
            name="AMD Radeon AI PRO R9700",
            vendor_id=0x1002,
            device_id=0x7550,
            dedicated_vram_bytes=vram_gb * 1024**3,
            shared_system_memory_bytes=16 * 1024**3,
            flags=0,
        )
    return probe_hardware(adapters=[adapter], cpu_cores=cpu_cores, ram_mb=ram_mb)


def patch_gpu_hardware(
    monkeypatch: Any,
    *,
    vendor: str = "AMD",
    vram_gb: int = 32,
    cpu_cores: int = 16,
    ram_mb: int = 65536,
) -> dict[str, Any]:
    """Make host probe_hardware() calls return a discrete GPU report in CPU CI."""
    report = make_gpu_hardware_report(
        vendor=vendor,
        vram_gb=vram_gb,
        cpu_cores=cpu_cores,
        ram_mb=ram_mb,
    )
    monkeypatch.setattr(
        "openvts_live.storage.hardware.probe_hardware",
        lambda **_kw: dict(report),
    )
    return report


__all__ = [
    "install_fake_gpu_torch_for_host",
    "install_valid_private_python",
    "make_gpu_hardware_report",
    "patch_gpu_hardware",
]
