"""One-command Windows release builder for NakaLive (Lite online installer only).

Usage (from the repository root):

    python scripts/build_windows_release.py

The builder:
  1. Generates the deterministic multi-size icon into <build>/windows/openvts-live.ico.
  2. Compiles packaging/windows/launcher/OpenVTSLauncher.cs into NakaLive.exe
     with the built-in .NET Framework 4.x csc.exe (x64 winexe).
  3. Stages <output>/NakaLive-Lite/ with strictly 4 root items:
     NakaLive.exe, data/, skills/, runtime/ (bundled app wheel, no runtime/python,
     no third-party runtime libraries, no models).
  4. Builds the pure-Python openvts_live wheel using the current Python interpreter
     by default (no private/embedded Python source required).
  5. Compiles <output>/NakaLive-Lite-Setup-<version>.exe with local NSIS v3.13 (makensis.exe).
  6. Runs headless Lite smoke self-checks against <output>/NakaLive-Lite/NakaLive.exe.

Workspace-wrapper aware: when the parent directory contains workspace/ and AGENTS.md
(e.g. <root>/openvts-live/), the default output is <root>/release and build
intermediates live in <root>/workspace/build/windows. A standalone Git clone defaults
to <repo>/dist and <repo>/build/windows.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = ROOT / "packaging" / "windows"
LAUNCHER_SOURCE = PACKAGING_DIR / "launcher" / "OpenVTSLauncher.cs"
GENERATE_ICON_SCRIPT = PACKAGING_DIR / "generate_icon.py"
INSTALLER_SCRIPT = PACKAGING_DIR / "installer" / "OpenVTS-Live.nsi"
CHANGELOG_FILE = PACKAGING_DIR / "CHANGELOG.txt"
DEFAULT_REPO = "OpenVTS-Live/OpenVTS-Live"
RELEASE_FOLDER_NAME = "NakaLive"
LITE_FOLDER_NAME = "NakaLive-Lite"
PRIMARY_EXE_NAME = "NakaLive.exe"


def detect_workspace_root(repo_root: Path = ROOT) -> Path | None:
    """Return the workspace-wrapper root when this repo lives under <root>/openvts-live/."""
    parent = repo_root.parent
    if (parent / "workspace").is_dir() and (parent / "AGENTS.md").is_file():
        return parent
    return None


def default_output_dir(repo_root: Path = ROOT) -> Path:
    workspace_root = detect_workspace_root(repo_root)
    if workspace_root is not None:
        return workspace_root / "release"
    return repo_root / "dist"


def default_build_dir(repo_root: Path = ROOT) -> Path:
    workspace_root = detect_workspace_root(repo_root)
    if workspace_root is not None:
        return workspace_root / "workspace" / "build" / "windows"
    return repo_root / "build" / "windows"


def default_python_source(repo_root: Path = ROOT) -> Path:
    workspace_root = detect_workspace_root(repo_root)
    if workspace_root is not None:
        return workspace_root / "workspace" / "python_embeded"
    return repo_root / "python_embeded"


DEFAULT_OUTPUT_DIR = default_output_dir()
DEFAULT_DIST_DIR = DEFAULT_OUTPUT_DIR
DEFAULT_BUILD_DIR = default_build_dir()
DEFAULT_PYTHON_SOURCE = default_python_source()
RELEASE_ROOT_ITEMS: tuple[str, ...] = (
    PRIMARY_EXE_NAME,
    "data",
    "skills",
    "runtime",
)
RUNTIME_EXTRAS: tuple[str, ...] = ("desktop", "audio", "danmaku", "moss-nano")
REQUIRED_RUNTIME_MODULES: tuple[str, ...] = (
    "openvts_live",
    "PySide6",
    "qfluentwidgets",
    "qasync",
    "pydantic",
    "yaml",
    "httpx",
    "websockets",
    "mcp",
    "mcp.server.mcpserver",
    "numpy",
    "sounddevice",
    "sherpa_onnx",
    "soundfile",
    "aiohttp",
    "onnxruntime",
    "sentencepiece",
    "PySide6.QtSvg",
    "openvts_live.ui.window",
    "openvts_live.mcp_server.server",
    "openvts_live.cli",
)
MCP_MIN_MAJOR_VERSION = 2
PACKAGED_PTH_LINES: tuple[str, ...] = (
    "python311.zip",
    ".",
    r"Lib\site-packages",
    "import site",
)
CSC_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
    Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
)

# ---------------------------------------------------------------------------
# Safe trimming rules (applied to the staged runtime/python copy only)
# ---------------------------------------------------------------------------

TRIM_EXACT_DIR_NAMES: frozenset[str] = frozenset({"__pycache__"})
TRIM_FILE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})
PYSIDE_TRIM_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "designer.exe",
        "assistant.exe",
        "linguist.exe",
        "qmlformat.exe",
        "qmlls.exe",
        "QtWebEngineProcess.exe",
    }
)
# Basename prefixes inside Lib/site-packages/PySide6 that are unused by the desktop UI.
PYSIDE_TRIM_PREFIXES: tuple[str, ...] = (
    "QtWebEngine",
    "Qt6WebEngine",
    "Qt6Quick",
    "QtQuick",
    "Qt6Qml",
    "QtQml",
    "Qt63D",
    "Qt3D",
    "Qt6Designer",
    "QtDesigner",
    "Qt6Charts",
    "QtCharts",
    "Qt6Graphs",
    "QtGraphs",
    "Qt6Multimedia",
    "QtMultimedia",
    "Qt6Pdf",
    "QtPdf",
    "Qt6Bluetooth",
    "QtBluetooth",
    "Qt6Location",
    "QtLocation",
    "Qt6Positioning",
    "QtPositioning",
    "Qt6RemoteObjects",
    "QtRemoteObjects",
    "Qt6Scxml",
    "QtScxml",
    "Qt6Sensors",
    "QtSensors",
    "Qt6SerialBus",
    "QtSerialBus",
    "Qt6SpatialAudio",
    "QtSpatialAudio",
    "Qt6Sql",
    "QtSql",
    "Qt6Test",
    "QtTest",
    "Qt6WebChannel",
    "QtWebChannel",
    "Qt6WebSockets",
    "QtWebSockets",
    "Qt6VirtualKeyboard",
    "QtVirtualKeyboard",
    "Qt6WebView",
    "QtWebView",
    "Qt6DataVisualization",
    "QtDataVisualization",
    "Qt6Labs",
    "QtLabs",
    "Qt6ShaderTools",
    "Qt6Help",
    "QtHelp",
    "Qt6UiTools",
    "QtUiTools",
    "Qt6StateMachine",
    "QtStateMachine",
    "Qt6TextToSpeech",
    "QtTextToSpeech",
    "Qt6CanvasPainter",
    "QtCanvasPainter",
    "Qt6HttpServer",
    "QtHttpServer",
    "Qt6Nfc",
    "QtNfc",
    "Qt6NetworkAuth",
    "QtNetworkAuth",
    "Qt6SerialPort",
    "QtSerialPort",
    "Qt6PrintSupport",
    "QtPrintSupport",
    "Qt6DBus",
    "QtDBus",
    "Qt6Concurrent",
    "QtConcurrent",
    "avcodec-",
    "avformat-",
    "avutil-",
    "swresample-",
    "swscale-",
    "qml",
)
PYSIDE_TRIM_DIR_NAMES: frozenset[str] = frozenset(
    {"translations", "doc", "include", "qml", "resources"}
)
# Files that must never be removed even if a broad trim rule matches.
KEEP_ALLOWLIST: frozenset[str] = frozenset(
    {
        "openvts_live",
        "qfluentwidgets",
        "qasync",
        "shiboken6",
        "sherpa_onnx",
        "numpy",
        "pip",
        "sounddevice.py",
        "soundfile.py",
        "_sounddevice_data",
        "_soundfile_data",
        "PySide6/Qt6Core.dll",
        "PySide6/Qt6Gui.dll",
        "PySide6/Qt6Widgets.dll",
        "PySide6/Qt6Svg.dll",
        "PySide6/Qt6SvgWidgets.dll",
        "PySide6/Qt6Network.dll",
        "PySide6/Qt6OpenGL.dll",
        "PySide6/Qt6OpenGLWidgets.dll",
        "PySide6/QtCore.pyd",
        "PySide6/QtGui.pyd",
        "PySide6/QtWidgets.pyd",
        "PySide6/QtSvg.pyd",
        "PySide6/QtSvgWidgets.pyd",
        "PySide6/QtNetwork.pyd",
        "PySide6/QtOpenGL.pyd",
        "PySide6/QtOpenGLWidgets.pyd",
    }
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def read_project_version(pyproject_path: str | Path) -> str:
    path = Path(pyproject_path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Unable to read project.version from {path}")
    return version.strip()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def directory_size_bytes(path: str | Path) -> int:
    target = Path(path)
    if not target.exists():
        return 0
    total = 0
    for item in target.rglob("*"):
        with contextlib.suppress(OSError):
            if item.is_file():
                total += item.stat().st_size
    return total


def _run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _check_result(command: Sequence[str], result: subprocess.CompletedProcess[str]) -> None:
    if result.returncode != 0:
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        tail = "\n".join(output.strip().splitlines()[-30:])
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(map(str, command))}\n{tail}"
        )


def find_csc(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for candidate in CSC_CANDIDATES:
        candidates.append(candidate)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("找不到 .NET Framework 4.x csc.exe，无法编译启动器。")


def _makensis_from_registry() -> list[Path]:
    """Read the NSIS install directory from HKLM (32-bit and native registry views)."""
    results: list[Path] = []
    try:
        import winreg
    except ImportError:
        return results
    for key_name in (r"SOFTWARE\WOW6432Node\NSIS", r"SOFTWARE\NSIS"):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_name) as key:
                value, _kind = winreg.QueryValueEx(key, "")
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            results.append(Path(value.strip()) / "makensis.exe")
    return results


def find_makensis(explicit: str | Path | None = None) -> Path | None:
    """Locate local NSIS v3.13 makensis.exe (--makensis, env, PATH, standard dirs, registry)."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for env_name in ("OPENVTS_MAKENSIS_PATH", "NSIS_HOME"):
        env_override = os.environ.get(env_name)
        if not env_override:
            continue
        override_path = Path(env_override)
        if override_path.suffix.lower() == ".exe":
            candidates.append(override_path)
        else:
            candidates.append(override_path / "makensis.exe")
    which = shutil.which("makensis.exe") or shutil.which("makensis")
    if which:
        candidates.append(Path(which))
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    program_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    candidates.append(Path(program_files_x86) / "NSIS" / "makensis.exe")
    candidates.append(Path(program_files) / "NSIS" / "makensis.exe")
    candidates.extend(_makensis_from_registry())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Icon & launcher compilation
# ---------------------------------------------------------------------------


def generate_icon(output_path: str | Path) -> Path:
    target = Path(output_path)
    result = _run([sys.executable, str(GENERATE_ICON_SCRIPT), "--output", str(target)])
    _check_result([sys.executable, str(GENERATE_ICON_SCRIPT)], result)
    if not target.is_file():
        raise RuntimeError(f"Icon generator did not produce {target}")
    return target


def generate_version_info(path: str | Path, version: str) -> Path:
    target = Path(path)
    four_part = to_four_part_version(version)
    target.write_text(
        "using System.Reflection;\n"
        f'[assembly: AssemblyVersion("{four_part}")]\n'
        f'[assembly: AssemblyFileVersion("{four_part}")]\n'
        f'[assembly: AssemblyInformationalVersion("{version}")]\n',
        encoding="utf-8",
    )
    return target


def to_four_part_version(version: str) -> str:
    """Convert x.y.z into the 4-part version required by VIProductVersion / AssemblyVersion."""
    numeric_parts = [str(int(part)) for part in version.split(".")[:3] if part.isdigit()]
    if not numeric_parts:
        numeric_parts = ["0", "1", "0"]
    while len(numeric_parts) < 3:
        numeric_parts.append("0")
    return ".".join(numeric_parts[:3] + ["0"])


def installer_asset_name(version: str, *, lite: bool = False) -> str:
    """Return the NSIS installer file name for the full or Lite build."""
    prefix = f"{LITE_FOLDER_NAME}-Setup" if lite else f"{RELEASE_FOLDER_NAME}-Setup"
    return f"{prefix}-{version}.exe"


def compile_launcher(
    *,
    csc_path: Path,
    icon_path: Path,
    output_path: Path,
    version: str,
    build_dir: Path,
) -> Path:
    version_file = generate_version_info(build_dir / "VersionInfo.cs", version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(csc_path),
        "/nologo",
        "/target:winexe",
        "/platform:x64",
        "/optimize+",
        f"/out:{output_path}",
        f"/win32icon:{icon_path}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        "/r:System.Core.dll",
        str(version_file),
        str(LAUNCHER_SOURCE),
    ]
    result = _run(command)
    _check_result(command, result)
    if not output_path.is_file():
        raise RuntimeError(f"Launcher compilation did not produce {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Manifest, layout verification & clean data audit
# ---------------------------------------------------------------------------


def generate_release_manifest(
    version: str,
    *,
    build_timestamp: str | None = None,
    python_version: str = "3.11.9",
    layout: str = "packaged",
    flavor: str = "lite",
    repo: str = DEFAULT_REPO,
    assets: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    timestamp = build_timestamp or datetime.now(UTC).isoformat(timespec="seconds")
    release_base = f"https://github.com/{repo}/releases/download/v{version}"
    normalized_flavor = "full" if str(flavor or "").strip().lower() == "full" else "lite"
    update: dict[str, Any] = {
        "repo": repo,
        "releases_api_url": f"https://api.github.com/repos/{repo}/releases/latest",
        "manifest_url": (
            f"https://github.com/{repo}/releases/latest/download/release_manifest.json"
        ),
        "lite_installer_asset": f"{LITE_FOLDER_NAME}-Setup-{version}.exe",
        "release_base_url": release_base,
    }
    if normalized_flavor == "full":
        update["installer_asset"] = f"{RELEASE_FOLDER_NAME}-Setup-{version}.exe"
        update["portable_asset"] = f"{RELEASE_FOLDER_NAME}-{version}-win64-portable.zip"
    elif assets:
        for asset in assets:
            kind = asset.get("kind")
            name = asset.get("name")
            if kind == "installer" and name:
                update["installer_asset"] = str(name)
            elif kind == "portable" and name:
                update["portable_asset"] = str(name)
    manifest: dict[str, Any] = {
        "schema": 1,
        "name": RELEASE_FOLDER_NAME,
        "version": version,
        "layout": layout,
        "flavor": normalized_flavor,
        "build_timestamp": timestamp,
        "python_version": python_version,
        "python_executable": "runtime/python/python.exe",
        "update": update,
    }
    if assets:
        manifest["assets"] = [dict(asset) for asset in assets]
        for asset in manifest["assets"]:
            kind = asset.get("kind")
            if kind == "installer" and "installer" not in manifest:
                manifest["installer"] = dict(asset)
            elif kind == "portable" and "portable" not in manifest:
                manifest["portable"] = dict(asset)
            elif kind == "lite-installer" and "lite_installer" not in manifest:
                manifest["lite_installer"] = dict(asset)
    return manifest


RELEASE_FILE_MANIFEST_REL = Path("runtime") / "app" / "release_files.json"
_RELEASE_MANIFEST_EXCLUDED_DIRS = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "temp",
    "tempdir",
    ".downloads",
    ".tmp",
}
_RELEASE_MANIFEST_EXCLUDED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".tmp",
    ".part",
    ".bak",
    ".log",
    ".swp",
    ".swo",
    ".state.json",
    ".lock",
)


def _is_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _release_manifest_path_excluded(rel: Path) -> bool:
    posix = rel.as_posix().replace("\\", "/").lower()
    if posix == "nakalive.exe":
        return False
    parts = [part.lower() for part in Path(posix).parts]
    if not parts or parts[0] not in {"runtime", "skills"}:
        return True
    if posix == RELEASE_FILE_MANIFEST_REL.as_posix().lower():
        return True
    if any(part in _RELEASE_MANIFEST_EXCLUDED_DIRS for part in parts):
        return True
    name = parts[-1]
    if name in {".ds_store", "thumbs.db", "desktop.ini"}:
        return True
    if name.startswith(("~", ".openvts-")):
        return True
    return name.endswith(_RELEASE_MANIFEST_EXCLUDED_SUFFIXES)


def generate_release_file_manifest(release_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Build a relative-path -> size/sha256 manifest of the entry exe, runtime/ and skills/."""
    target = Path(release_dir)
    files: dict[str, dict[str, Any]] = {}
    entry_exe = target / PRIMARY_EXE_NAME
    if entry_exe.is_file() and not _is_reparse_point(entry_exe):
        files[PRIMARY_EXE_NAME] = {
            "size": int(entry_exe.stat().st_size),
            "sha256": sha256_file(entry_exe),
        }
    for top in ("runtime", "skills"):
        base = target / top
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True, followlinks=False):
            current = Path(dirpath)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name.lower() not in _RELEASE_MANIFEST_EXCLUDED_DIRS
                and not _is_reparse_point(current / name)
            )
            for filename in sorted(filenames):
                file_path = current / filename
                rel = file_path.relative_to(target)
                if _release_manifest_path_excluded(rel):
                    continue
                if _is_reparse_point(file_path) or not file_path.is_file():
                    continue
                files[rel.as_posix()] = {
                    "size": int(file_path.stat().st_size),
                    "sha256": sha256_file(file_path),
                }
    return dict(sorted(files.items()))


def verify_release_file_manifest(release_dir: str | Path) -> list[str]:
    target = Path(release_dir)
    manifest_path = target / RELEASE_FILE_MANIFEST_REL
    if not manifest_path.is_file() or _is_reparse_point(manifest_path):
        return [f"missing or invalid release file manifest: {RELEASE_FILE_MANIFEST_REL.as_posix()}"]
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"unable to read release file manifest: {exc}"]
    raw_files = parsed.get("files") if isinstance(parsed, dict) else None
    if not isinstance(raw_files, dict) or not raw_files:
        return ["release file manifest has no files mapping"]
    problems: list[str] = []
    for raw_rel, meta in raw_files.items():
        rel = str(raw_rel or "").replace("\\", "/").strip("/")
        parts = rel.split("/")
        rel_path = Path(*parts) if rel else Path("")
        if (
            not rel
            or rel.startswith("/")
            or ":" in rel
            or any(part in {"", ".", ".."} for part in parts)
            or _release_manifest_path_excluded(rel_path)
        ):
            problems.append(f"unsafe or excluded manifest path: {rel}")
            continue
        if not isinstance(meta, dict):
            problems.append(f"invalid manifest metadata: {rel}")
            continue
        file_path = target / rel_path
        if not file_path.is_file() or _is_reparse_point(file_path):
            problems.append(f"manifest file missing or link: {rel}")
            continue
        try:
            if int(file_path.stat().st_size) != int(meta.get("size", -1)):
                problems.append(f"manifest size mismatch: {rel}")
                continue
            if sha256_file(file_path) != str(meta.get("sha256", "")).lower():
                problems.append(f"manifest sha256 mismatch: {rel}")
        except (OSError, TypeError, ValueError) as exc:
            problems.append(f"manifest verify error: {rel} ({exc})")
    return problems


def write_release_file_manifest(
    release_dir: str | Path, *, version: str | None = None
) -> dict[str, Any]:
    """Write and verify the per-file build manifest used for safe old-program reclaim."""
    target = Path(release_dir)
    if version is None:
        with contextlib.suppress(OSError, ValueError):
            release_meta = json.loads(
                (target / "runtime" / "app" / "release_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            if isinstance(release_meta, dict):
                version = str(release_meta.get("version", "") or "")
    files = generate_release_file_manifest(target)
    manifest = {
        "schema": 1,
        "name": RELEASE_FOLDER_NAME,
        "version": str(version or ""),
        "files": files,
    }
    manifest_path = target / RELEASE_FILE_MANIFEST_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    problems = verify_release_file_manifest(target)
    if problems:
        raise RuntimeError(f"release file manifest verification failed: {problems[:3]}")
    return {
        "path": str(manifest_path),
        "files": len(files),
        "bytes": sum(int(meta["size"]) for meta in files.values()),
        "manifest": manifest,
    }


def build_asset_entry(
    path: str | Path,
    *,
    name: str,
    kind: str,
    version: str,
    repo: str = DEFAULT_REPO,
) -> dict[str, Any]:
    """Build a release asset entry with URL, byte size and SHA-256 digest."""
    target = Path(path)
    return {
        "name": name,
        "url": f"https://github.com/{repo}/releases/download/v{version}/{name}",
        "size": target.stat().st_size,
        "sha256": sha256_file(target),
        "kind": kind,
    }


def write_sha256sums(output_path: str | Path, assets: Sequence[dict[str, Any]]) -> Path:
    """Write a sha256sum-compatible checksum file for the release artifacts."""
    target = Path(output_path)
    lines = [
        f"{asset['sha256']}  {asset['name']}"
        for asset in assets
        if asset.get("sha256") and asset.get("name")
    ]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def write_release_metadata(
    *,
    build_dir: Path,
    dist_dir: Path,
    version: str,
    repo: str = DEFAULT_REPO,
    lite_only: bool = False,
) -> dict[str, Any]:
    """Write release_manifest.json + SHA256SUMS.txt into both build_dir and the output dir.

    When ``lite_only=True`` (used by normal Lite builds), only the Lite online installer
    is registered even if legacy Full/portable files happen to exist in ``dist_dir``.
    """
    candidates: list[tuple[Path, str, str]] = []
    if not lite_only:
        candidates.extend(
            [
                (dist_dir / f"{RELEASE_FOLDER_NAME}-Setup-{version}.exe", "installer", "installer"),
                (
                    dist_dir / f"{RELEASE_FOLDER_NAME}-{version}-win64-portable.zip",
                    "portable",
                    "portable",
                ),
            ]
        )
    candidates.append(
        (dist_dir / installer_asset_name(version, lite=True), "lite-installer", "lite-installer")
    )
    assets: list[dict[str, Any]] = []
    for path, kind, _label in candidates:
        if not path.is_file():
            continue
        assets.append(
            build_asset_entry(path, name=path.name, kind=kind, version=version, repo=repo)
        )
    manifest = generate_release_manifest(version, flavor="lite", repo=repo, assets=assets)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    manifest_path = build_dir / "release_manifest.json"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    sums_path = write_sha256sums(build_dir / "SHA256SUMS.txt", assets)
    dist_manifest_path = dist_dir / "release_manifest.json"
    dist_manifest_path.write_text(manifest_text, encoding="utf-8")
    dist_sums_path = write_sha256sums(dist_dir / "SHA256SUMS.txt", assets)
    return {
        "manifest_path": str(manifest_path),
        "sha256sums_path": str(sums_path),
        "dist_manifest_path": str(dist_manifest_path),
        "dist_sha256sums_path": str(dist_sums_path),
        "assets": assets,
    }


def verify_release_root(
    release_dir: str | Path,
    *,
    expected: Iterable[str] = RELEASE_ROOT_ITEMS,
) -> list[str]:
    target = Path(release_dir)
    expected_set = set(expected)
    if not target.is_dir():
        return [f"release directory does not exist: {target}"]
    actual = {entry.name for entry in target.iterdir()}
    problems: list[str] = []
    missing = sorted(expected_set - actual)
    extra = sorted(actual - expected_set)
    if missing:
        problems.append(f"missing root items: {missing}")
    if extra:
        problems.append(f"unexpected root items: {extra}")
    manifest_path = target / RELEASE_FILE_MANIFEST_REL
    if manifest_path.exists():
        problems.extend(verify_release_file_manifest(target))
    return problems


def audit_clean_data_dir(data_dir: str | Path) -> list[str]:
    target = Path(data_dir)
    if not target.is_dir():
        return [f"data directory does not exist: {target}"]
    entries = sorted(entry.name for entry in target.iterdir())
    if entries:
        return [f"release data directory must be empty, found: {entries}"]
    return []


def verify_portable_zip(zip_path: str | Path) -> list[str]:
    target = Path(zip_path)
    if not target.is_file():
        return [f"portable zip does not exist: {target}"]
    problems: list[str] = []
    tops: set[str] = set()
    children: set[str] = set()
    with zipfile.ZipFile(target) as archive:
        for name in archive.namelist():
            parts = [part for part in name.replace("\\", "/").split("/") if part]
            if not parts:
                continue
            tops.add(parts[0])
            if len(parts) >= 2:
                children.add(parts[1])
    if tops != {RELEASE_FOLDER_NAME}:
        problems.append(f"unexpected zip root entries: {sorted(tops)}")
    if children != set(RELEASE_ROOT_ITEMS):
        problems.append(f"unexpected {RELEASE_FOLDER_NAME} entries in zip: {sorted(children)}")
    return problems


# ---------------------------------------------------------------------------
# Safe trimming logic
# ---------------------------------------------------------------------------


def _normalize_rel_path(rel_path: str | Path) -> str:
    return Path(rel_path).as_posix().replace("\\", "/").strip("/")


def should_trim(rel_path: str | Path) -> bool:
    """Return True when a path inside runtime/python should be trimmed from the stage.

    Keep-allowlist rules always win, so critical Qt modules / packages are never removed.
    """
    rel = _normalize_rel_path(rel_path)
    if not rel:
        return False
    for allowed in KEEP_ALLOWLIST:
        if rel == allowed or rel.startswith(allowed + "/"):
            return False
    parts = rel.split("/")
    name = parts[-1]
    if parts and parts[0].lower() == "scripts":
        return True
    if any(part in TRIM_EXACT_DIR_NAMES for part in parts[:-1]) or name in TRIM_EXACT_DIR_NAMES:
        return True
    suffix = Path(name).suffix.lower()
    if suffix in TRIM_FILE_SUFFIXES:
        return True
    if parts[0] == "Lib" and len(parts) > 2 and parts[1] == "site-packages":
        site_rel = parts[2:]
        top = site_rel[0]
        if top == "PySide6":
            if len(site_rel) == 1:
                return False
            pyside_name = site_rel[-1]
            for part in site_rel[1:-1]:
                if part in PYSIDE_TRIM_DIR_NAMES:
                    return True
            if any(part == "resources" for part in site_rel[1:-1]):
                return True
            if pyside_name in PYSIDE_TRIM_EXACT_NAMES:
                return True
            return any(pyside_name.startswith(prefix) for prefix in PYSIDE_TRIM_PREFIXES)
        # Remove test directories shipped inside third-party site-packages.
        if any(part in {"tests", "test"} for part in site_rel[1:-1]):
            return True
        if top not in KEEP_ALLOWLIST and len(site_rel) > 2 and any(
            part in {"tests", "test"} for part in site_rel[:-1]
        ):
            return True
        if (
            top.endswith((".dist-info", ".egg-info"))
            and len(site_rel) > 2
            and any(part in {"tests", "test"} for part in site_rel[1:-1])
        ):
            return True
    return False


def trim_staged_runtime(
    staged_python_dir: str | Path,
    *,
    apply: bool = True,
) -> dict[str, Any]:
    """Safely trim the staged runtime/python directory (never the dev python_embeded)."""
    target = Path(staged_python_dir).resolve()
    source = DEFAULT_PYTHON_SOURCE.resolve()
    if target == source or source in target.parents or target == ROOT.resolve():
        raise ValueError(f"Refusing to trim source or repo directory: {target}")
    before = directory_size_bytes(target)
    removed_files = 0
    removed_dirs = 0
    freed = 0
    # Collect top-most matching paths first so directories are removed as a unit.
    candidates: list[tuple[Path, bool]] = []
    for entry in sorted(target.rglob("*"), key=lambda p: (len(p.parts), str(p))):
        rel = entry.relative_to(target)
        if not should_trim(rel):
            continue
        candidates.append((entry, entry.is_dir()))
    selected: list[Path] = []
    selected_set: set[Path] = set()
    for entry, is_dir in candidates:
        if any(parent in selected_set for parent in entry.parents):
            continue
        selected.append(entry)
        selected_set.add(entry)
        try:
            if is_dir:
                size = directory_size_bytes(entry)
                files = sum(1 for item in entry.rglob("*") if item.is_file())
                removed_files += files
                removed_dirs += 1
            else:
                size = entry.stat().st_size if entry.exists() else 0
                removed_files += 1
        except OSError:
            size = 0
        freed += size
        if apply:
            with contextlib.suppress(OSError):
                if is_dir:
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink()
    after = directory_size_bytes(target) if apply else before - freed
    pruned_empty_dirs = 0
    if apply:
        site_packages = target / "Lib" / "site-packages"
        if site_packages.is_dir():
            for directory in sorted(
                (item for item in site_packages.rglob("*") if item.is_dir()),
                key=lambda item: len(item.parts),
                reverse=True,
            ):
                if directory == site_packages:
                    continue
                try:
                    if not any(directory.iterdir()):
                        directory.rmdir()
                        pruned_empty_dirs += 1
                except OSError:
                    continue
    return {
        "path": str(target),
        "before_bytes": before,
        "after_bytes": after,
        "freed_bytes": before - after,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "pruned_empty_dirs": pruned_empty_dirs,
        "applied": apply,
    }


# ---------------------------------------------------------------------------
# Staging the 4-item release directory
# ---------------------------------------------------------------------------


def _validate_safe_remove(path: Path, parent: Path, expected_name: str) -> None:
    resolved = path.resolve()
    if resolved.parent != parent.resolve() or resolved.name != expected_name:
        raise ValueError(f"Refusing to remove unexpected path: {resolved}")


def build_openvts_wheel(
    *,
    python_exe: Path,
    version: str,
    build_dir: Path,
) -> Path:
    """Build a pure-Python openvts_live wheel from a clean source copy."""
    wheel_dir = build_dir / "wheels"
    if wheel_dir.exists():
        shutil.rmtree(wheel_dir, ignore_errors=True)
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel_src = build_dir / "_wheel_src"
    if wheel_src.exists():
        shutil.rmtree(wheel_src, ignore_errors=True)
    wheel_src.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "src", wheel_src / "src")
    for extra in ("pyproject.toml", "README.md", "LICENSE"):
        source_file = ROOT / extra
        if source_file.is_file():
            shutil.copy2(source_file, wheel_src / extra)

    wheel_cmd = [
        str(python_exe),
        "-m",
        "pip",
        "wheel",
        "--disable-pip-version-check",
        "--no-deps",
        "--no-build-isolation",
        "--no-index",
        "-w",
        str(wheel_dir),
        str(wheel_src),
    ]
    result = _run(wheel_cmd, cwd=wheel_src)
    _check_result(wheel_cmd, result)
    wheels = sorted(wheel_dir.glob(f"openvts_live-{version}-*.whl"))
    if not wheels:
        wheels = sorted(wheel_dir.glob("openvts_live-*.whl"))
    if not wheels:
        raise RuntimeError(f"pip wheel did not produce an openvts_live wheel in {wheel_dir}")
    return wheels[0]


def _install_openvts_package(
    *,
    staged_python: Path,
    staged_site_packages: Path,
    version: str,
    build_dir: Path,
) -> tuple[str, Path]:
    """Build a wheel from a clean source copy and install it non-editable into the stage."""
    python_exe = staged_python / "python.exe"
    wheel = build_openvts_wheel(
        python_exe=python_exe,
        version=version,
        build_dir=build_dir,
    )
    wheel_src = build_dir / "_wheel_src"

    # Remove any editable install leftovers from the staged copy before installing.
    for pattern in ("__editable__.openvts_live-*.pth", "__editable___openvts_live*.pth"):
        for pth in staged_site_packages.glob(pattern):
            with contextlib.suppress(OSError):
                pth.unlink()
    for dist_info in staged_site_packages.glob("openvts_live-*.dist-info"):
        shutil.rmtree(dist_info, ignore_errors=True)
    staged_pkg = staged_site_packages / "openvts_live"
    if staged_pkg.exists():
        shutil.rmtree(staged_pkg, ignore_errors=True)

    install_cmd = [
        str(python_exe),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--no-deps",
        "--no-index",
        "--upgrade",
        "--target",
        str(staged_site_packages),
        str(wheel),
    ]
    result = _run(install_cmd, cwd=wheel_src)
    _check_result(install_cmd, result)
    shutil.rmtree(wheel_src, ignore_errors=True)
    if not (staged_site_packages / "openvts_live" / "__init__.py").is_file():
        raise RuntimeError("openvts_live was not installed into the staged site-packages")
    return wheel.name, wheel


def _file_url_to_local_path(url: str) -> Path | None:
    text = str(url or "").strip()
    if not text.lower().startswith("file://"):
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme.lower() != "file":
        return None
    raw_path = urllib.request.url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw_path = f"\\\\{parsed.netloc}{raw_path}"
    if not raw_path:
        return None
    return Path(os.path.abspath(raw_path))


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        p_norm = os.path.normcase(os.path.abspath(str(path)))
        r_norm = os.path.normcase(os.path.abspath(str(root)))
        if p_norm != r_norm and os.path.commonpath([p_norm, r_norm]) != r_norm:
            return False
        p_real = os.path.normcase(os.path.realpath(str(path)))
        r_real = os.path.normcase(os.path.realpath(str(root)))
        return p_real == r_real or os.path.commonpath([p_real, r_real]) == r_real
    except (OSError, ValueError):
        return False


def scrub_staged_site_packages_provenance(
    staged_site_packages: str | Path,
    *,
    release_root: str | Path,
) -> dict[str, list[str]]:
    """Remove external/editable direct_url provenance and openvts_live editable leftovers."""
    site_dir = Path(staged_site_packages).expanduser().absolute()
    root_dir = Path(release_root).expanduser().absolute()
    removed_direct_url: list[str] = []
    removed_editable: list[str] = []
    if not site_dir.is_dir() or _is_reparse_point(site_dir):
        return {
            "removed_direct_url": removed_direct_url,
            "removed_editable": removed_editable,
        }

    for dist_info in sorted(site_dir.glob("*.dist-info"), key=lambda p: p.name.lower()):
        if not dist_info.is_dir() or _is_reparse_point(dist_info):
            continue
        direct_url = dist_info / "direct_url.json"
        if not direct_url.is_file() or _is_reparse_point(direct_url):
            continue
        try:
            parsed = json.loads(direct_url.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue
        dir_info = parsed.get("dir_info")
        is_editable = isinstance(dir_info, dict) and bool(dir_info.get("editable"))
        local_target = _file_url_to_local_path(str(parsed.get("url") or ""))
        points_outside = bool(
            local_target is not None and not _path_is_within(local_target, root_dir)
        )
        if is_editable or points_outside:
            with contextlib.suppress(OSError):
                direct_url.unlink()
                removed_direct_url.append(f"{dist_info.name}/direct_url.json")

    for pattern in ("__editable__.openvts_live*", "__editable___openvts_live*"):
        for leftover in sorted(site_dir.glob(pattern), key=lambda p: p.name.lower()):
            if _is_reparse_point(leftover) or not leftover.is_file():
                continue
            with contextlib.suppress(OSError):
                leftover.unlink()
                removed_editable.append(leftover.name)

    return {
        "removed_direct_url": removed_direct_url,
        "removed_editable": removed_editable,
    }


def stage_release(
    *,
    version: str,
    dist_dir: Path,
    build_dir: Path,
    python_source: Path,
    launcher_exe: Path,
    icon_path: Path,
    trim: bool = True,
    soxr_dir: Path | None = None,
    moss_directml_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage <output>/NakaLive/ with strictly 4 root items (NakaLive.exe, data, skills, runtime)."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    release_dir = dist_dir / RELEASE_FOLDER_NAME
    if release_dir.exists():
        _validate_safe_remove(release_dir, dist_dir, RELEASE_FOLDER_NAME)
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True)

    runtime_dir = release_dir / "runtime"
    staged_python = runtime_dir / "python"
    staged_app = runtime_dir / "app"
    staged_assets = runtime_dir / "assets"
    staged_python.parent.mkdir(parents=True, exist_ok=True)
    staged_app.mkdir(parents=True, exist_ok=True)
    staged_assets.mkdir(parents=True, exist_ok=True)

    python_source_bytes = directory_size_bytes(python_source)
    print(f"[stage] copying embedded Python ({python_source_bytes / 1048576:.1f} MB)...")
    shutil.copytree(python_source, staged_python, dirs_exist_ok=True)

    staged_site_packages = staged_python / "Lib" / "site-packages"
    print("[stage] building + installing openvts_live wheel into staged runtime...")
    wheel_name, wheel_path = _install_openvts_package(
        staged_python=staged_python,
        staged_site_packages=staged_site_packages,
        version=version,
        build_dir=build_dir,
    )
    provenance_scrub = scrub_staged_site_packages_provenance(
        staged_site_packages,
        release_root=release_dir,
    )
    staged_scripts_dir = staged_python / "Scripts"
    if staged_scripts_dir.is_dir():
        shutil.rmtree(staged_scripts_dir, ignore_errors=True)

    shutil.copy2(ROOT / "scripts" / "launch_app.py", staged_app / "launch_app.py")
    shutil.copy2(ROOT / "scripts" / "storage_common.ps1", staged_app / "storage_common.ps1")
    shutil.copy2(ROOT / "scripts" / "bootstrap_portable.ps1", staged_app / "bootstrap_portable.ps1")
    shutil.copy2(ROOT / "scripts" / "bootstrap_voicelab.ps1", staged_app / "bootstrap_voicelab.ps1")
    shutil.copy2(
        ROOT / "scripts" / "bootstrap_cosyvoice.ps1", staged_app / "bootstrap_cosyvoice.ps1"
    )
    # 0.7.8 起已彻底移除未获再分发授权的 vendor/voice-mixer；
    # IndexTTS 2.5 (xhigh) 等各档位权重与运行时默认不随发布包打包或分发，
    # 由用户在应用内确认许可后按需下载或从本地目录导入。
    shutil.copy2(ROOT / "pyproject.toml", staged_app / "pyproject.toml")
    shutil.copy2(wheel_path, staged_app / wheel_name)

    pth_path = staged_python / "python311._pth"
    pth_path.write_text("\r\n".join(PACKAGED_PTH_LINES) + "\r\n", encoding="utf-8", newline="")

    stamp_payload = {
        "schema": 1,
        "pyproject_sha256": sha256_file(staged_app / "pyproject.toml"),
        "python_version": "3.11.9",
        "extras": list(RUNTIME_EXTRAS),
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (staged_python / ".env_stamp.json").write_text(
        json.dumps(stamp_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = generate_release_manifest(version, flavor="full")
    (staged_app / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    skills_source = ROOT / "skills"
    if skills_source.is_dir():
        shutil.copytree(skills_source, release_dir / "skills")
    else:
        (release_dir / "skills").mkdir()

    # Release data/ must be 100% clean/empty: never copy the developer's data folder.
    data_dir = release_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_problems = audit_clean_data_dir(data_dir)
    if data_problems:
        raise RuntimeError(f"Release data directory is not clean: {data_problems}")

    shutil.copy2(icon_path, staged_assets / "openvts-live.ico")
    license_source = ROOT / "LICENSE"
    if license_source.is_file():
        shutil.copy2(license_source, staged_assets / "LICENSE")

    # Stage optional app-private native deps under runtime/deps/ (never modifies shared env).
    staged_deps_info: dict[str, Any] = {}
    if soxr_dir is not None and soxr_dir.is_dir():
        dst_soxr = runtime_dir / "deps" / "soxr"
        dst_soxr.mkdir(parents=True, exist_ok=True)
        dll_src = soxr_dir / "soxr.dll"
        if not dll_src.is_file():
            dll_src = soxr_dir / "bin" / "x64" / "soxr.dll"
        if not dll_src.is_file():
            raise RuntimeError(f"--soxr-dir missing x64 soxr.dll: {soxr_dir}")
        shutil.copy2(dll_src, dst_soxr / "soxr.dll")
        lic_src = None
        for cand in (soxr_dir / "licenses" / "soxr.txt", soxr_dir / "soxr.txt"):
            if cand.is_file():
                lic_src = cand
                break
        if lic_src is not None:
            (dst_soxr / "licenses").mkdir(parents=True, exist_ok=True)
            shutil.copy2(lic_src, dst_soxr / "licenses" / "soxr.txt")
        staged_deps_info["soxr"] = {
            "dll_sha256": sha256_file(dst_soxr / "soxr.dll"),
            "dll_bytes": (dst_soxr / "soxr.dll").stat().st_size,
            "license": "LGPL-2.1-or-later",
        }
        print(f"[stage] bundled private soxr.dll ({staged_deps_info['soxr']['dll_bytes']} B)")

    if moss_directml_dir is not None and moss_directml_dir.is_dir():
        dst_dml = runtime_dir / "deps" / "moss_directml"
        ort_src = moss_directml_dir / "onnxruntime"
        if not (ort_src / "capi" / "DirectML.dll").is_file():
            raise RuntimeError(
                f"--moss-directml-dir missing onnxruntime/capi/DirectML.dll: {moss_directml_dir}"
            )
        dst_dml.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            ort_src,
            dst_dml / "onnxruntime",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            dirs_exist_ok=True,
        )
        for dist_info in moss_directml_dir.glob("onnxruntime_directml-*.dist-info"):
            if dist_info.is_dir():
                shutil.copytree(dist_info, dst_dml / dist_info.name, dirs_exist_ok=True)
        staged_deps_info["moss_directml"] = {
            "directml_dll_sha256": sha256_file(dst_dml / "onnxruntime" / "capi" / "DirectML.dll"),
            "size_bytes": directory_size_bytes(dst_dml),
            "license": "MIT",
        }
        print(
            "[stage] bundled isolated moss_directml "
            f"({staged_deps_info['moss_directml']['size_bytes'] / 1048576:.1f} MB)"
        )

    trim_stats: dict[str, Any] = {}
    if trim:
        print("[stage] trimming staged runtime/python (PySide6 bloat + caches)...")
        trim_stats = trim_staged_runtime(staged_python)
        print(
            "[stage] trimmed "
            f"{trim_stats['freed_bytes'] / 1048576:.1f} MB "
            f"({trim_stats['removed_files']} files, {trim_stats['removed_dirs']} dirs)"
        )

    shutil.copy2(launcher_exe, release_dir / PRIMARY_EXE_NAME)

    file_manifest_info = write_release_file_manifest(release_dir, version=version)

    problems = verify_release_root(release_dir)
    for required in (
        Path("runtime") / "app" / "storage_common.ps1",
        Path("runtime") / "app" / "bootstrap_voicelab.ps1",
        Path("runtime") / "app" / "bootstrap_cosyvoice.ps1",
    ):
        if not (release_dir / required).is_file():
            problems.append(f"missing release runtime file: {required.as_posix()}")
    if problems:
        raise RuntimeError(f"Release root verification failed: {problems}")

    return {
        "release_dir": str(release_dir),
        "version": version,
        "python_source_bytes": python_source_bytes,
        "runtime_python_bytes_before_trim": trim_stats.get("before_bytes", python_source_bytes),
        "runtime_python_bytes_after_trim": trim_stats.get("after_bytes", python_source_bytes),
        "trim": trim_stats,
        "provenance_scrub": provenance_scrub,
        "wheel": wheel_name,
        "manifest": manifest,
        "file_manifest": file_manifest_info,
        "bundled_deps": staged_deps_info,
        "release_bytes": directory_size_bytes(release_dir),
    }


def verify_lite_release(release_dir: str | Path) -> list[str]:
    """Validate the Lite portable layout: 4 root items, bundled wheel, no runtime/python."""
    target = Path(release_dir)
    problems = verify_release_root(target)
    if not target.is_dir():
        return problems
    if (target / "runtime" / "python").exists():
        problems.append("lite release must not contain runtime/python")
    if (target / "runtime" / "app" / "vendor" / "voice-mixer").exists():
        problems.append("lite release must not bundle runtime/app/vendor/voice-mixer")
    for required in (
        Path("runtime") / "app" / "launch_app.py",
        Path("runtime") / "app" / "storage_common.ps1",
        Path("runtime") / "app" / "bootstrap_portable.ps1",
        Path("runtime") / "app" / "bootstrap_voicelab.ps1",
        Path("runtime") / "app" / "bootstrap_cosyvoice.ps1",
        Path("runtime") / "app" / "pyproject.toml",
        Path("runtime") / "app" / "release_manifest.json",
        Path("runtime") / "assets" / "openvts-live.ico",
    ):
        if not (target / required).is_file():
            problems.append(f"missing lite runtime file: {required.as_posix()}")
    app_dir = target / "runtime" / "app"
    if not app_dir.is_dir() or not list(app_dir.glob("openvts_live-*.whl")):
        problems.append("lite release must bundle runtime/app/openvts_live-*.whl")
    data_dir = target / "data"
    if data_dir.is_dir():
        problems.extend(audit_clean_data_dir(data_dir))
    return problems


def resolve_wheel_build_python(python_source: Path | None = None) -> Path:
    """Return the Python executable used only to build the pure-Python app wheel.

    Normal Lite builds do not require a private/embedded Python source; when omitted,
    the current interpreter (sys.executable) is used.
    """
    if python_source is not None:
        candidate = Path(python_source).expanduser().resolve()
        exe = candidate / "python.exe" if candidate.is_dir() else candidate
        if not exe.is_file():
            raise FileNotFoundError(f"wheel build Python not found: {exe}")
        return exe
    return Path(sys.executable).resolve()


def stage_lite_release(
    *,
    version: str,
    dist_dir: Path,
    build_dir: Path,
    python_source: Path | None = None,
    launcher_exe: Path,
    icon_path: Path,
) -> dict[str, Any]:
    """Stage <output>/NakaLive-Lite/ with strictly 4 root items and no runtime/python."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    release_dir = dist_dir / LITE_FOLDER_NAME
    if release_dir.exists():
        _validate_safe_remove(release_dir, dist_dir, LITE_FOLDER_NAME)
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True)

    runtime_dir = release_dir / "runtime"
    staged_app = runtime_dir / "app"
    staged_assets = runtime_dir / "assets"
    staged_app.mkdir(parents=True, exist_ok=True)
    staged_assets.mkdir(parents=True, exist_ok=True)

    wheel_python = resolve_wheel_build_python(python_source)
    print("[stage-lite] building openvts_live wheel (no runtime/python staged)...")
    wheel_path = build_openvts_wheel(
        python_exe=wheel_python,
        version=version,
        build_dir=build_dir,
    )

    shutil.copy2(ROOT / "scripts" / "launch_app.py", staged_app / "launch_app.py")
    shutil.copy2(ROOT / "scripts" / "storage_common.ps1", staged_app / "storage_common.ps1")
    shutil.copy2(ROOT / "scripts" / "bootstrap_portable.ps1", staged_app / "bootstrap_portable.ps1")
    shutil.copy2(ROOT / "scripts" / "bootstrap_voicelab.ps1", staged_app / "bootstrap_voicelab.ps1")
    shutil.copy2(
        ROOT / "scripts" / "bootstrap_cosyvoice.ps1", staged_app / "bootstrap_cosyvoice.ps1"
    )
    # 0.7.8 起已彻底移除未获再分发授权的 vendor/voice-mixer，Lite 包不再复制任何 vendor/voice-mixer 文件；
    # 各档位模型权重与运行时默认不随 Lite 包打包或分发，由用户在应用内按需下载。
    shutil.copy2(ROOT / "pyproject.toml", staged_app / "pyproject.toml")
    shutil.copy2(wheel_path, staged_app / wheel_path.name)

    manifest = generate_release_manifest(version, flavor="lite")
    (staged_app / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    shutil.copy2(icon_path, staged_assets / "openvts-live.ico")
    license_source = ROOT / "LICENSE"
    if license_source.is_file():
        shutil.copy2(license_source, staged_assets / "LICENSE")

    skills_source = ROOT / "skills"
    if skills_source.is_dir():
        shutil.copytree(skills_source, release_dir / "skills")
    else:
        (release_dir / "skills").mkdir()

    data_dir = release_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_problems = audit_clean_data_dir(data_dir)
    if data_problems:
        raise RuntimeError(f"Release data directory is not clean: {data_problems}")

    shutil.copy2(launcher_exe, release_dir / PRIMARY_EXE_NAME)

    file_manifest_info = write_release_file_manifest(release_dir, version=version)

    problems = verify_lite_release(release_dir)
    if problems:
        raise RuntimeError(f"Lite release verification failed: {problems}")

    return {
        "release_dir": str(release_dir),
        "version": version,
        "layout": "lite",
        "wheel": wheel_path.name,
        "includes_runtime_python": False,
        "manifest": manifest,
        "file_manifest": file_manifest_info,
        "release_bytes": directory_size_bytes(release_dir),
    }


def verify_staged_imports(release_dir: Path) -> dict[str, Any]:
    """Verify every required runtime module and real entry point imports from the stage.

    Distinguishes missing modules from incompatible dependency versions (for example
    ``mcp < 2.0`` lacking ``mcp.server.mcpserver.MCPServer``) and does not require
    optional TTS/STT model files to be present.
    """
    runtime_python = release_dir / "runtime" / "python" / "python.exe"
    code = (
        "import importlib, importlib.metadata as md, json, re\n"
        "modules = " + repr(list(REQUIRED_RUNTIME_MODULES)) + "\n"
        "min_mcp_major = " + repr(MCP_MIN_MAJOR_VERSION) + "\n"
        "missing = []\n"
        "incompatible = []\n"
        "imported = {}\n"
        "for name in modules:\n"
        "    try:\n"
        "        imported[name] = importlib.import_module(name)\n"
        "    except Exception as exc:\n"
        "        missing.append(name + ': ' + str(exc))\n"
        "mcp_version = ''\n"
        "try:\n"
        "    mcp_version = md.version('mcp')\n"
        "except Exception as exc:\n"
        "    incompatible.append('mcp metadata missing: ' + str(exc))\n"
        "else:\n"
        "    m = re.match(r'^(\\d+)', str(mcp_version).strip())\n"
        "    if m is None:\n"
        "        incompatible.append(f'mcp version unparseable: {mcp_version!r} (requires >={min_mcp_major}.0)')\n"
        "    elif int(m.group(1)) < min_mcp_major:\n"
        "        incompatible.append(f'mcp=={mcp_version} is incompatible (requires >={min_mcp_major}.0 with mcp.server.mcpserver.MCPServer)')\n"
        "mcp_srv = imported.get('mcp.server.mcpserver')\n"
        "if mcp_srv is not None and not hasattr(mcp_srv, 'MCPServer'):\n"
        "    incompatible.append('mcp.server.mcpserver missing MCPServer attribute')\n"
        "app_mcp = imported.get('openvts_live.mcp_server.server')\n"
        "if app_mcp is not None and not hasattr(app_mcp, 'create_mcp_server'):\n"
        "    incompatible.append('openvts_live.mcp_server.server missing create_mcp_server attribute')\n"
        "cli_mod = imported.get('openvts_live.cli')\n"
        "if cli_mod is not None and not hasattr(cli_mod, 'run_doctor'):\n"
        "    incompatible.append('openvts_live.cli missing run_doctor attribute')\n"
        "import openvts_live\n"
        "from openvts_live.tts.capabilities import TTS_CAPABILITIES\n"
        "from openvts_live.tts.factory import create_tts_engine\n"
        "print(json.dumps({'missing': missing, 'incompatible': incompatible, "
        "'mcp_version': mcp_version, 'openvts_live_file': openvts_live.__file__, "
        "'tts_tiers': sorted(TTS_CAPABILITIES.keys())}))\n"
    )
    env = dict(os.environ)
    env["OPENVTS_APP_ROOT"] = str(release_dir)
    env["OPENVTS_PACKAGED"] = "1"
    result = _run(
        [str(runtime_python), "-c", code],
        cwd=release_dir / "runtime" / "app",
        env=env,
        timeout=120,
    )
    _check_result([str(runtime_python), "-c", "verify_imports"], result)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    if payload.get("incompatible"):
        raise RuntimeError(
            f"Staged runtime has incompatible dependencies: {payload['incompatible']}"
        )
    if payload.get("missing"):
        raise RuntimeError(f"Staged runtime is missing modules: {payload['missing']}")
    module_file = Path(payload["openvts_live_file"]).resolve()
    site_root = (release_dir / "runtime" / "python" / "Lib" / "site-packages").resolve()
    if site_root not in module_file.parents:
        raise RuntimeError(f"openvts_live must import from staged site-packages, got {module_file}")
    if (release_dir / "runtime" / "app" / "vendor" / "voice-mixer").exists():
        raise RuntimeError("Staged release must not bundle runtime/app/vendor/voice-mixer")
    return payload


# ---------------------------------------------------------------------------
# Portable zip & installer
# ---------------------------------------------------------------------------


def build_portable_zip(
    release_dir: str | Path,
    zip_path: str | Path,
    *,
    root_name: str = RELEASE_FOLDER_NAME,
    compress_level: int = 6,
) -> dict[str, Any]:
    source = Path(release_dir)
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    file_count = 0
    dir_count = 0
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compress_level
    ) as archive:
        archive.writestr(root_name + "/", b"")
        dir_count += 1
        for root, dirs, files in os.walk(source):
            dirs.sort()
            files.sort()
            root_path = Path(root)
            rel_root = root_path.relative_to(source)
            if rel_root != Path("."):
                arc_dir = f"{root_name}/{rel_root.as_posix().rstrip('/')}/"
                archive.writestr(arc_dir, b"")
                dir_count += 1
            for filename in files:
                file_path = root_path / filename
                rel_file = file_path.relative_to(source).as_posix()
                archive.write(file_path, f"{root_name}/{rel_file}")
                file_count += 1
    return {
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "file_count": file_count,
        "dir_entries": dir_count,
    }


def compile_installer(
    *,
    makensis_path: Path,
    release_dir: Path,
    output_dir: Path,
    icon_path: Path,
    license_path: Path,
    version: str,
    changelog_path: Path | None = None,
    lite: bool = False,
) -> dict[str, Any]:
    version_4 = to_four_part_version(version)
    resolved_changelog = changelog_path if changelog_path is not None else CHANGELOG_FILE
    command = [
        str(makensis_path),
        "/V2",
        f"/DVERSION={version}",
        f"/DVERSION_4={version_4}",
        f"/DSOURCE_DIR={release_dir}",
        f"/DOUTPUT_DIR={output_dir}",
        f"/DICON_FILE={icon_path}",
        f"/DLICENSE_FILE={license_path}",
        f"/DCHANGELOG_FILE={resolved_changelog}",
    ]
    if lite:
        command.append("/DLITE_BUILD=1")
    command.append(str(INSTALLER_SCRIPT))
    result = _run(command, cwd=INSTALLER_SCRIPT.parent)
    _check_result(command, result)
    installer_path = output_dir / installer_asset_name(version, lite=lite)
    if not installer_path.is_file():
        raise RuntimeError(f"NSIS (makensis.exe) did not produce {installer_path}")
    return {
        "path": str(installer_path),
        "size_bytes": installer_path.stat().st_size,
        "compiler": str(makensis_path),
        "lite": lite,
    }


# ---------------------------------------------------------------------------
# Smoke self-checks
# ---------------------------------------------------------------------------


def _run_exe_json(exe: Path, args: Sequence[str], *, timeout: float = 60.0) -> tuple[int, Any]:
    result = _run([str(exe), *args], timeout=timeout)
    payload: Any = None
    lines = [line for line in (result.stdout or "").splitlines() if line.strip()]
    if lines:
        with contextlib.suppress(ValueError):
            payload = json.loads(lines[-1])
    return result.returncode, payload


def _smoke_gui_launch(exe: Path, *, smoke_ms: int = 1500) -> dict[str, Any]:
    event_name = f"Local\\OpenVTS_Live_BuildSmoke_{os.getpid()}_{int(time.time() * 1000)}"
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_event = kernel32.CreateEventW
    create_event.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    create_event.restype = ctypes.c_void_p
    wait_for = kernel32.WaitForSingleObject
    wait_for.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    wait_for.restype = ctypes.c_uint
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int

    handle = create_event(None, 1, 0, event_name)
    if not handle:
        return {"ok": False, "error": "CreateEventW failed", "exit_code": None, "signaled": False}
    env = dict(os.environ)
    env["OPENVTS_READY_EVENT"] = event_name
    temp_data = Path(tempfile.mkdtemp(prefix="openvts_gui_smoke_"))
    try:
        result = subprocess.run(
            [
                str(exe),
                "--no-vts",
                "--skip-models",
                "--smoke-exit-ms",
                str(smoke_ms),
                "--data-dir",
                str(temp_data),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=90,
        )
        wait_result = wait_for(handle, 5000)
        signaled = wait_result == 0
        return {
            "ok": result.returncode == 0 and signaled,
            "exit_code": result.returncode,
            "signaled": signaled,
            "stdout": result.stdout[-400:],
            "stderr": result.stderr[-400:],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "exit_code": None, "signaled": False}
    finally:
        close_handle(handle)
        shutil.rmtree(temp_data, ignore_errors=True)


# ---------------------------------------------------------------------------
# Win32 layout audit (zero overlap / in-bounds verification)
# ---------------------------------------------------------------------------


class _WinRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _WinPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _rects_overlap(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return not (
        first["right"] <= second["left"]
        or second["right"] <= first["left"]
        or first["bottom"] <= second["top"]
        or second["bottom"] <= first["top"]
    )


def find_layout_problems(
    client_size: tuple[int, int],
    parents: dict[int, list[dict[str, Any]]],
    *,
    right_margin: int = 20,
) -> list[str]:
    """Return overlap / out-of-bounds problems for a snapshot of sibling controls."""
    width, height = int(client_size[0]), int(client_size[1])
    problems: list[str] = []
    for parent_id, children in parents.items():
        visible = [
            child
            for child in children
            if child.get("visible", True)
            and child.get("width", 0) > 0
            and child.get("height", 0) > 0
        ]
        for child in visible:
            label = child.get("label") or child.get("text") or child.get("class")
            if (
                child["left"] < 0
                or child["top"] < 0
                or child["right"] > width
                or child["bottom"] > height
            ):
                problems.append(
                    "out-of-bounds: {label} ({left},{top},{right},{bottom})".format(
                        label=label,
                        left=child["left"],
                        top=child["top"],
                        right=child["right"],
                        bottom=child["bottom"],
                    )
                )
            text = str(child.get("text") or "")
            if text in {"关闭", "稍后再说"} and child["right"] > width - right_margin:
                problems.append(
                    "right-margin: button {!r} right={} clientWidth={}".format(
                        text, child["right"], width
                    )
                )
        for index in range(len(visible)):
            first = visible[index]
            for other_index in range(index + 1, len(visible)):
                second = visible[other_index]
                if _rects_overlap(first, second):
                    problems.append(
                        "overlap: {!r} {} vs {!r} {} (parent={})".format(
                            first.get("text") or first.get("class"),
                            (
                                first["left"],
                                first["top"],
                                first["right"],
                                first["bottom"],
                            ),
                            second.get("text") or second.get("class"),
                            (
                                second["left"],
                                second["top"],
                                second["right"],
                                second["bottom"],
                            ),
                            parent_id,
                        )
                    )
    return problems


def _win32_find_window(pid: int, title_fragment: str) -> int | None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    found: list[int] = []

    def _callback(hwnd: Any, _lparam: Any) -> bool:
        if not hwnd or not user32.IsWindowVisible(hwnd):
            return True
        window_pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
        if int(window_pid.value) != int(pid):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        if title_fragment in buffer.value:
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(enum_proc(_callback), 0)
    return found[0] if found else None


def _win32_collect_layout(form_hwnd: int) -> dict[str, Any]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_WinRect)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_WinPoint)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_WinRect)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.EnumChildWindows.argtypes = [wintypes.HWND, enum_proc, wintypes.LPARAM]
    user32.EnumChildWindows.restype = wintypes.BOOL

    client = _WinRect()
    user32.GetClientRect(form_hwnd, ctypes.byref(client))
    origin = _WinPoint(0, 0)
    user32.ClientToScreen(form_hwnd, ctypes.byref(origin))
    client_size = (client.right - client.left, client.bottom - client.top)

    handles: list[int] = []

    def _collect(hwnd: Any, _lparam: Any) -> bool:
        if hwnd:
            handles.append(int(hwnd))
        return True

    user32.EnumChildWindows(form_hwnd, enum_proc(_collect), 0)
    controls: list[dict[str, Any]] = []
    parents: dict[int, list[dict[str, Any]]] = {}
    for hwnd in handles:
        cls_buffer = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls_buffer, 256)
        class_name = cls_buffer.value
        if "WindowsForms10" not in class_name:
            continue
        if not user32.IsWindowVisible(hwnd):
            continue
        length = user32.GetWindowTextLengthW(hwnd)
        text = ""
        if length > 0:
            text_buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, text_buffer, length + 1)
            text = text_buffer.value
        rect = _WinRect()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            continue
        left = rect.left - origin.x
        top = rect.top - origin.y
        right = rect.right - origin.x
        bottom = rect.bottom - origin.y
        if right <= left or bottom <= top:
            continue
        parent = user32.GetParent(hwnd)
        parent_id = int(parent) if parent else 0
        short_class = class_name.split(".")[1] if "." in class_name else class_name
        control = {
            "hwnd": hwnd,
            "parent": parent_id,
            "class": short_class,
            "text": text,
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "width": right - left,
            "height": bottom - top,
            "visible": True,
        }
        controls.append(control)
        parents.setdefault(parent_id, []).append(control)
    return {"client_size": client_size, "controls": controls, "parents": parents}


def audit_manager_layout(
    exe: Path,
    *,
    mode: str = "manage",
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Launch the native manager and verify zero overlapping / out-of-bounds controls."""
    if os.name != "nt":
        return {"ok": True, "skipped": True, "problems": [], "controls": 0}
    temp_data: Path | None = None
    if mode == "prompt":
        temp_data = Path(tempfile.mkdtemp(prefix="openvts_layout_prompt_"))
        launch_args = [str(exe), "--data-dir", str(temp_data)]
    else:
        launch_args = [str(exe), "--manage"]
    proc = subprocess.Popen(launch_args, cwd=str(exe.parent))
    window: int | None = None
    try:
        deadline = time.monotonic() + timeout
        last_count = -1
        stable_since = time.monotonic()
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return {
                    "ok": False,
                    "problems": [f"launcher exited early with code {proc.returncode}"],
                    "controls": 0,
                }
            if window is None:
                window = _win32_find_window(proc.pid, "环境管理")
                if window is not None:
                    stable_since = time.monotonic()
                    last_count = -1
            else:
                snapshot = _win32_collect_layout(window)
                count = len(snapshot["controls"])
                if count != last_count:
                    last_count = count
                    stable_since = time.monotonic()
                elif count >= 8 and time.monotonic() - stable_since >= 0.4:
                    problems = find_layout_problems(
                        tuple(snapshot["client_size"]), snapshot["parents"]
                    )
                    return {
                        "ok": not problems,
                        "problems": problems,
                        "client_size": list(snapshot["client_size"]),
                        "controls": count,
                        "control_details": snapshot["controls"],
                    }
            time.sleep(0.15)
        return {
            "ok": False,
            "problems": ["manager window layout did not stabilize in time"],
            "controls": max(0, last_count),
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=10)
        if temp_data is not None:
            shutil.rmtree(temp_data, ignore_errors=True)



def run_smoke_checks(
    release_dir: str | Path,
    *,
    version: str,
    skip_gui: bool = False,
) -> dict[str, Any]:
    release = Path(release_dir)
    exe = release / PRIMARY_EXE_NAME
    report: dict[str, Any] = {"ok": False, "checks": {}}

    root_problems = verify_release_root(release)
    report["checks"]["root_4_items"] = {"ok": not root_problems, "problems": root_problems}

    probe = _run([str(exe), "--probe-ready"], timeout=60)
    report["checks"]["probe_ready"] = {"ok": probe.returncode == 0, "exit_code": probe.returncode}

    check_code, check_payload = _run_exe_json(exe, ["--check"])
    python_path = ""
    if isinstance(check_payload, dict):
        python_path = str(check_payload.get("python") or "")
    expected_python = str((release / "runtime" / "python" / "python.exe").resolve())
    actual_python = ""
    if python_path:
        with contextlib.suppress(OSError):
            actual_python = str(Path(python_path).resolve())
    check_ok = (
        check_code == 0
        and isinstance(check_payload, dict)
        and check_payload.get("ready") is True
        and check_payload.get("layout") == "packaged"
        and actual_python.lower() == expected_python.lower()
    )
    report["checks"]["check"] = {
        "ok": check_ok,
        "exit_code": check_code,
        "payload": check_payload,
        "expected_python": expected_python,
    }

    model_code, model_payload = _run_exe_json(exe, ["--model-status"])
    model_ok = (
        model_code == 0
        and isinstance(model_payload, dict)
        and model_payload.get("status") == "ok"
    )
    report["checks"]["model_status"] = {
        "ok": model_ok,
        "exit_code": model_code,
        "payload": model_payload,
    }

    if not skip_gui:
        report["checks"]["gui_smoke"] = _smoke_gui_launch(exe)
        report["checks"]["layout_manage"] = audit_manager_layout(exe, mode="manage")
        report["checks"]["layout_prompt"] = audit_manager_layout(exe, mode="prompt")

    data_problems = audit_clean_data_dir(release / "data")
    report["checks"]["data_clean"] = {"ok": not data_problems, "problems": data_problems}

    report["ok"] = all(
        bool(item.get("ok"))
        for item in report["checks"].values()
        if isinstance(item, dict)
    )
    return report


def run_lite_smoke_checks(release_dir: str | Path) -> dict[str, Any]:
    """Headless smoke checks for the Lite layout (no runtime/python, no network)."""
    release = Path(release_dir)
    exe = release / PRIMARY_EXE_NAME
    report: dict[str, Any] = {"ok": False, "checks": {}}

    problems = verify_lite_release(release)
    report["checks"]["lite_layout"] = {"ok": not problems, "problems": problems}
    report["checks"]["runtime_python_absent"] = {
        "ok": not (release / "runtime" / "python").exists()
    }

    wheel_files = sorted((release / "runtime" / "app").glob("openvts_live-*.whl"))
    report["checks"]["bundled_wheel"] = {
        "ok": bool(wheel_files),
        "wheel": wheel_files[0].name if wheel_files else "",
    }

    probe = _run([str(exe), "--probe-ready"], timeout=60)
    report["checks"]["probe_ready_missing"] = {
        "ok": probe.returncode != 0,
        "exit_code": probe.returncode,
    }

    check_code, check_payload = _run_exe_json(exe, ["--check"])
    payload_ok = (
        check_code == 1
        and isinstance(check_payload, dict)
        and check_payload.get("ready") is False
        and check_payload.get("portable_python") is False
        and check_payload.get("missing_runtime") is True
        and check_payload.get("maintenance_needed") is True
        and check_payload.get("layout") == "packaged"
    )
    report["checks"]["check_missing_runtime"] = {
        "ok": payload_ok,
        "exit_code": check_code,
        "payload": check_payload,
    }
    report["ok"] = all(
        bool(item.get("ok"))
        for item in report["checks"].values()
        if isinstance(item, dict)
    )
    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the NakaLive Windows Lite online installer release"
    )
    parser.add_argument(
        "--mode",
        choices=("lite", "full", "all"),
        default="lite",
        help=(
            "Build mode: lite (online installer without runtime/python, default). "
            "full and all are disabled to avoid shipping large bundled packages."
        ),
    )
    parser.add_argument("--version", default=None, help="Release version (default: pyproject.toml)")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "Output directory for release deliverables "
            "(default: release/ in workspace layout, dist/ standalone)"
        ),
    )
    parser.add_argument(
        "--build-dir", default=str(DEFAULT_BUILD_DIR), help="Intermediate build directory"
    )
    parser.add_argument(
        "--python-source",
        default=None,
        help=(
            "Optional Python source directory or python.exe override used only to build "
            "the pure-Python app wheel (default: current sys.executable; no private Python "
            "source required)."
        ),
    )
    parser.add_argument("--makensis", default=None, help="Explicit path to NSIS makensis.exe")
    parser.add_argument(
        "--skip-installer", action="store_true", help="Do not build the NSIS installer"
    )
    parser.add_argument(
        "--skip-zip", action="store_true", help="Deprecated no-op (portable full zip disabled)"
    )
    parser.add_argument("--skip-smoke", action="store_true", help="Do not run smoke self-checks")
    parser.add_argument(
        "--skip-gui-smoke", action="store_true", help="Skip the live GUI smoke launch"
    )
    parser.add_argument("--soxr-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--moss-directml-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-trim", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    mode = str(args.mode)
    if mode != "lite":
        print(
            f"ERROR: --mode {mode} is disabled; normal releases build only the "
            "Lite online installer (--mode lite) without runtime/python, third-party "
            "runtime libraries, or models.",
            file=sys.stderr,
        )
        return 2
    started = time.monotonic()
    output_dir = Path(args.output_dir).expanduser().resolve()
    build_dir = Path(args.build_dir).expanduser().resolve()
    python_source = Path(args.python_source).expanduser().resolve() if args.python_source else None
    version = args.version or read_project_version(ROOT / "pyproject.toml")

    if python_source is not None:
        try:
            wheel_python = resolve_wheel_build_python(python_source)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        wheel_python = Path(sys.executable).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "version": version,
        "mode": mode,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "build_dir": str(build_dir),
        "python_source": str(python_source) if python_source is not None else None,
        "wheel_build_python": str(wheel_python),
    }

    print(f"[1/5] generating icon ({version})...")
    icon_path = generate_icon(build_dir / "openvts-live.ico")
    report["icon_bytes"] = icon_path.stat().st_size

    print("[2/5] compiling native launcher (csc.exe x64 winexe)...")
    csc_path = find_csc()
    built_exe = compile_launcher(
        csc_path=csc_path,
        icon_path=icon_path,
        output_path=build_dir / PRIMARY_EXE_NAME,
        version=version,
        build_dir=build_dir,
    )
    report["launcher_bytes"] = built_exe.stat().st_size
    print(f"      launcher: {built_exe.stat().st_size / 1024:.1f} KB")

    makensis: Path | None = None
    if not args.skip_installer:
        makensis = find_makensis(args.makensis)
        if makensis is None:
            raise RuntimeError(
                "找不到 NSIS 编译器 (makensis.exe)。请安装 NSIS 3.x "
                "(例如 winget install --id NSIS.NSIS -e) 或用 --makensis 指定路径；"
                "推荐使用 C:\\Program Files (x86)\\NSIS\\makensis.exe (v3.13)。"
            )

    report["stage"] = None
    report["imports"] = None
    report["portable_zip"] = None
    report["installer"] = None
    report["smoke"] = None

    print(
        f"[3/5] staging {LITE_FOLDER_NAME} ({len(RELEASE_ROOT_ITEMS)} root items, "
        "no runtime/python)..."
    )
    lite_stage = stage_lite_release(
        version=version,
        dist_dir=output_dir,
        build_dir=build_dir,
        python_source=python_source,
        launcher_exe=built_exe,
        icon_path=icon_path,
    )
    lite_release_dir = Path(lite_stage["release_dir"])
    report["lite_stage"] = lite_stage
    print(f"      lite portable dir: {lite_stage['release_bytes'] / 1024:.1f} KB")

    print("[4/5] compiling Lite NSIS installer (makensis.exe)...")
    if makensis is not None:
        lite_installer_info = compile_installer(
            makensis_path=makensis,
            release_dir=lite_release_dir,
            output_dir=output_dir,
            icon_path=icon_path,
            license_path=ROOT / "LICENSE",
            version=version,
            lite=True,
        )
        report["lite_installer"] = lite_installer_info
        print(
            f"      lite installer: {lite_installer_info['size_bytes'] / 1048576:.2f} MB"
        )
    else:
        report["lite_installer"] = None

    print("[5/5] running lite smoke self-checks...")
    if not args.skip_smoke:
        lite_smoke = run_lite_smoke_checks(lite_release_dir)
        report["lite_smoke"] = lite_smoke
        for name, item in lite_smoke["checks"].items():
            print(f"      lite/{name}: {'OK' if item.get('ok') else 'FAIL'}")
        if not lite_smoke["ok"]:
            print(json.dumps(lite_smoke, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1
    else:
        report["lite_smoke"] = None

    release_meta = write_release_metadata(
        build_dir=build_dir, dist_dir=output_dir, version=version, lite_only=True
    )
    report["release_metadata"] = release_meta
    print(
        "      release manifest: "
        f"{len(release_meta['assets'])} asset(s) with SHA-256 -> "
        f"{release_meta['manifest_path']}"
    )

    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    report_path = build_dir / "lite_release_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Build complete in {report['elapsed_seconds']:.1f}s. Report: {report_path}")
    print(f"Lite release directory: {output_dir / LITE_FOLDER_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

