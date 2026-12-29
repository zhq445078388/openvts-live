"""Portable one-click launcher, single-instance guard and runtime auto-maintainer.

This module is intentionally stdlib-only until runtime dependencies are ensured so it can
run under the bundled ``python_embeded`` interpreter before any packages are installed.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import ctypes
import hashlib
import importlib
import importlib.util
import io
import ipaddress
import json
import os
import platform
import queue
import re
import shutil
import signal
import stat as stat_module
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Shield against OpenMP duplicate DLL aborts (libiomp5md.dll) when numpy,
# PyTorch, ONNX Runtime, and PySide6 are loaded in the same Windows process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _detect_layout() -> tuple[Path, bool]:
    """Resolve the app root for both the source repo and the packaged 4-item layout."""
    resolved_self = Path(__file__).resolve()
    env_root = os.environ.get("OPENVTS_APP_ROOT")
    if env_root and str(env_root).strip():
        root = Path(str(env_root).strip()).expanduser().resolve()
    elif resolved_self.parent.name == "app" and resolved_self.parent.parent.name == "runtime":
        root = resolved_self.parents[2]
    else:
        root = resolved_self.parent.parent
    packaged = (
        resolved_self.parent.name == "app" and resolved_self.parent.parent.name == "runtime"
    ) or (
        bool(env_root and str(env_root).strip())
        and (root / "runtime" / "app" / "launch_app.py").resolve() == resolved_self
    )
    return root, packaged


def _detect_workspace_dir(repo_root: Path) -> Path | None:
    """Return the sibling workspace/ root when running inside the workspace-wrapper layout."""
    parent = repo_root.parent
    if (parent / "workspace").is_dir() and (parent / "AGENTS.md").is_file():
        return parent / "workspace"
    return None


ROOT, IS_PACKAGED = _detect_layout()
WORKSPACE_DIR = None if IS_PACKAGED else _detect_workspace_dir(ROOT)
SRC_DIR = ROOT / "src"
APP_DIR = ROOT / "runtime" / "app" if IS_PACKAGED else ROOT
if IS_PACKAGED:
    PORTABLE_DIR = ROOT / "runtime" / "python"
elif WORKSPACE_DIR is not None:
    PORTABLE_DIR = WORKSPACE_DIR / "python_embeded"
else:
    PORTABLE_DIR = ROOT / "python_embeded"
ENV_STAMP_PATH = PORTABLE_DIR / ".env_stamp.json"
PTH_FILENAME = "python311._pth"


def _default_src_rel() -> str:
    if IS_PACKAGED:
        return ""
    try:
        return os.path.relpath(SRC_DIR, PORTABLE_DIR)
    except ValueError:
        return r"..\src"


DEFAULT_SRC_REL = _default_src_rel()
DEFAULT_DATA_DIR = (
    WORKSPACE_DIR / "data"
    if (WORKSPACE_DIR is not None and not IS_PACKAGED)
    else ROOT / "data"
)
PYPROJECT_PATH = APP_DIR / "pyproject.toml"
RELEASE_MANIFEST_PATH = (
    ROOT / "runtime" / "app" / "release_manifest.json"
    if IS_PACKAGED
    else ROOT / "release_manifest.json"
)
LAUNCHER_PREFS_REL = Path("runtime") / "launcher_prefs.json"
SPLASH_HIDE_EVENT_ENV = "OPENVTS_HIDE_SPLASH_EVENT"
MODEL_BUNDLE_IDS: tuple[str, ...] = ("sensevoice", "silero_vad")
INSTANCE_LOCK_REL = Path("runtime") / "instance.json"
INSTANCE_MARKER = "openvts-live"
LOG_DISPLAY_PATH = r"data\logs\launch.log"

RUNTIME_EXTRAS: tuple[str, ...] = ("desktop", "audio", "danmaku")
EDITABLE_SPEC = ".[" + ",".join(RUNTIME_EXTRAS) + "]"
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
    "numpy",
    "sounddevice",
    "sherpa_onnx",
    "soundfile",
    "aiohttp",
)

CN_PYPI_MIRRORS: tuple[str, ...] = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    "https://mirrors.cloud.tencent.com/pypi/simple/",
)
OFFICIAL_PYPI_INDEX = "https://pypi.org/simple"

CN_GITHUB_MIRROR_PREFIXES: tuple[str, ...] = (
    "https://gh-proxy.com/",
)
GITHUB_HOSTS = {
    "github.com",
    "raw.githubusercontent.com",
    "codeload.github.com",
    "objects.githubusercontent.com",
    "gist.githubusercontent.com",
}

POPUP_TITLE_RUNNING = "OpenVTS-Live 正在运行"
POPUP_TITLE_ERROR = "OpenVTS-Live 启动失败"
MB_YESNO = 0x00000004
MB_ICONWARNING = 0x00000030
MB_DEFBUTTON2 = 0x00000100
MB_SETFOREGROUND = 0x00010000
MB_OK = 0x00000000
MB_ICONERROR = 0x00000010
IDYES = 6

class LaunchError(RuntimeError):
    """Raised for expected, user-facing startup failures."""


# ---------------------------------------------------------------------------
# Small cross-platform helpers
# ---------------------------------------------------------------------------


def safe_print(message: str = "", *, stream: str = "stdout", end: str = "\n") -> None:
    """Write to stdout/stderr without crashing when launched under pythonw."""
    target = getattr(sys, stream, None)
    if target is None:
        return
    try:
        target.write(message + end)
        target.flush()
    except UnicodeEncodeError:
        with contextlib.suppress(Exception):
            enc = getattr(target, "encoding", None) or "utf-8"
            buf = getattr(target, "buffer", None)
            if buf is not None:
                buf.write((message + end).encode(enc, errors="replace"))
                buf.flush()
    except Exception:
        with contextlib.suppress(Exception):
            enc = getattr(target, "encoding", None) or "utf-8"
            buf = getattr(target, "buffer", None)
            if buf is not None:
                buf.write((message + end).encode(enc, errors="replace"))
                buf.flush()


def ensure_src_on_path() -> None:
    """Make ``src/openvts_live`` importable even before an editable install exists."""
    if SRC_DIR.is_dir():
        src = str(SRC_DIR)
        if src not in sys.path:
            sys.path.insert(0, src)


def is_windowless() -> bool:
    """Return True when running without an attached console (pythonw.exe)."""
    if sys.stdout is None or sys.stderr is None:
        return True
    exe_name = Path(sys.executable).name.lower()
    return exe_name in {"pythonw.exe", "pythonw"}


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _is_portable_interpreter() -> bool:
    try:
        exe = Path(sys.executable).resolve()
        portable = PORTABLE_DIR.resolve()
    except OSError:
        return False
    return exe.parent == portable or portable in exe.parents


def _subprocess_extra_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


# ---------------------------------------------------------------------------
# Install-root storage confinement (stdlib-only; mirrors storage_policy.py)
# ---------------------------------------------------------------------------

_STORAGE_CACHE_SUBDIRS: tuple[str, ...] = (
    "pip",
    "uv",
    "torch",
    "xdg",
    "modelscope",
    "matplotlib",
    "numba",
    "triton",
    "torchinductor",
)
_STORAGE_REDIRECT_KEYS: tuple[str, ...] = (
    "PIP_TARGET",
    "PIP_PREFIX",
    "PIP_ROOT",
    "PIP_BUILD_TRACKER",
    "PYTHONHOME",
)
_ACTIVE_STORAGE_DATA_DIR: Path | None = None


def _active_storage_data_dir() -> Path:
    return _ACTIVE_STORAGE_DATA_DIR if _ACTIVE_STORAGE_DATA_DIR is not None else DEFAULT_DATA_DIR


def _format_storage_bytes(value: int | float) -> str:
    amount = max(0.0, float(value))
    if amount >= 1024**3:
        return f"{amount / 1024**3:.2f} GB"
    if amount >= 1024**2:
        return f"{amount / 1024**2:.1f} MB"
    if amount >= 1024:
        return f"{amount / 1024:.1f} KB"
    return f"{int(amount)} B"


def _storage_paths_for_data_dir(data_dir: str | Path) -> dict[str, Path]:
    data = Path(data_dir).expanduser().absolute()
    cache = data / "cache"
    runtime = data / "runtime"
    tts_runtime = data / "tts_runtime"
    hf_home = tts_runtime / "hf_cache"
    return {
        "install_root": ROOT,
        "data_dir": data,
        "temp_dir": data / "temp",
        "cache_dir": cache,
        "pip_cache_dir": cache / "pip",
        "uv_cache_dir": cache / "uv",
        "uv_python_dir": runtime / "python",
        "uv_tool_dir": cache / "uv-tools",
        "uv_tool_bin_dir": runtime / "uv-tools-bin",
        "torch_cache_dir": cache / "torch",
        "xdg_cache_dir": cache / "xdg",
        "modelscope_cache_dir": cache / "modelscope",
        "matplotlib_cache_dir": cache / "matplotlib",
        "numba_cache_dir": cache / "numba",
        "triton_cache_dir": cache / "triton",
        "torchinductor_cache_dir": cache / "torchinductor",
        "python_user_base": runtime / "python-user",
        "pip_config_file": cache / "pip" / "pip.ini",
        "tts_runtime_dir": tts_runtime,
        "hf_home": hf_home,
        "hf_hub_cache": hf_home / "hub",
        "nltk_data_dir": tts_runtime / "nltk_data",
        "stt_models_dir": data / "models" / "stt",
        "updates_dir": runtime / "updates",
        "logs_dir": data / "logs",
        "runtime_dir": runtime,
        "state_path": runtime / "storage_migration.json",
        "lock_path": runtime / "storage_migration.lock",
    }


def _storage_env_overrides(data_dir: str | Path) -> dict[str, str]:
    """Return process-local env overrides; must match storage_policy.py exactly."""
    paths = _storage_paths_for_data_dir(data_dir)
    hf_hub = str(paths["hf_hub_cache"])
    return {
        "TEMP": str(paths["temp_dir"]),
        "TMP": str(paths["temp_dir"]),
        "TMPDIR": str(paths["temp_dir"]),
        "PIP_CACHE_DIR": str(paths["pip_cache_dir"]),
        "PIP_CONFIG_FILE": str(paths["pip_config_file"]),
        "UV_CACHE_DIR": str(paths["uv_cache_dir"]),
        "UV_PYTHON_INSTALL_DIR": str(paths["uv_python_dir"]),
        "UV_TOOL_DIR": str(paths["uv_tool_dir"]),
        "UV_TOOL_BIN_DIR": str(paths["uv_tool_bin_dir"]),
        "HF_HOME": str(paths["hf_home"]),
        "HF_HUB_CACHE": hf_hub,
        "HUGGINGFACE_HUB_CACHE": hf_hub,
        "TRANSFORMERS_CACHE": hf_hub,
        "PYTORCH_TRANSFORMERS_CACHE": hf_hub,
        "PYTORCH_PRETRAINED_BERT_CACHE": hf_hub,
        "HF_DATASETS_CACHE": str(paths["hf_home"] / "datasets"),
        "HF_MODULES_CACHE": str(paths["hf_home"] / "modules"),
        "HF_ASSETS_CACHE": str(paths["hf_home"] / "assets"),
        "MODELSCOPE_CACHE": str(paths["modelscope_cache_dir"]),
        "MODELSCOPE_CACHE_DIR": str(paths["modelscope_cache_dir"]),
        "TORCH_HOME": str(paths["torch_cache_dir"]),
        "TORCH_HUB_DIR": str(paths["torch_cache_dir"] / "hub"),
        "XDG_CACHE_HOME": str(paths["xdg_cache_dir"] / "cache"),
        "XDG_DATA_HOME": str(paths["xdg_cache_dir"] / "data"),
        "MPLCONFIGDIR": str(paths["matplotlib_cache_dir"]),
        "NUMBA_CACHE_DIR": str(paths["numba_cache_dir"]),
        "TRITON_CACHE_DIR": str(paths["triton_cache_dir"]),
        "TORCHINDUCTOR_CACHE_DIR": str(paths["torchinductor_cache_dir"]),
        "PYTHONUSERBASE": str(paths["python_user_base"]),
        "NLTK_DATA": str(paths["nltk_data_dir"]),
        "VOICELAB_CACHE_DIR": str(paths["tts_runtime_dir"] / ".cache"),
    }


def prepare_storage_layout(
    data_dir: str | Path, *, purpose: str = "准备存储目录"
) -> dict[str, Path]:
    """Create managed directories inside the install data root, never falling back."""
    paths = _storage_paths_for_data_dir(data_dir)
    _assert_no_reparse_ancestors(paths["data_dir"], purpose=purpose)
    dirs: list[Path] = [
        paths["data_dir"],
        paths["runtime_dir"],
        paths["logs_dir"],
        paths["temp_dir"],
        paths["cache_dir"],
        paths["uv_python_dir"],
        paths["uv_tool_dir"],
        paths["uv_tool_bin_dir"],
        paths["python_user_base"],
        paths["tts_runtime_dir"],
        paths["hf_home"],
        paths["hf_hub_cache"],
        paths["nltk_data_dir"],
        paths["stt_models_dir"],
        paths["updates_dir"],
    ]
    dirs.extend(paths["cache_dir"] / sub for sub in _STORAGE_CACHE_SUBDIRS)
    try:
        for directory in dirs:
            _assert_no_reparse_ancestors(directory, purpose=purpose)
            directory.mkdir(parents=True, exist_ok=True)
        pip_cfg = paths["pip_config_file"]
        pip_cfg.parent.mkdir(parents=True, exist_ok=True)
        if not pip_cfg.exists():
            pip_cfg.write_text("[global]\n", encoding="utf-8")
    except OSError as exc:
        failed = getattr(exc, "filename", None) or str(paths["data_dir"])
        free_text = _format_storage_bytes(_available_storage_bytes(paths["data_dir"]))
        raise LaunchError(
            f"无法{purpose}，目标位置不可写：{failed}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc
    assert_storage_writable(paths["data_dir"], purpose=purpose)
    assert_storage_writable(paths["temp_dir"], purpose=purpose)
    return paths


def assert_storage_writable(target: str | Path, *, purpose: str = "写入") -> None:
    path = Path(target)
    _assert_no_reparse_ancestors(path, purpose=purpose)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        free_text = _format_storage_bytes(_available_storage_bytes(path))
        raise LaunchError(
            f"目标位置不可写，无法{purpose}。目标位置：{path}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc
    probe = path / f".openvts-write-probe-{os.getpid()}-{int(time.time() * 1000)}"
    try:
        with probe.open("wb") as handle:
            handle.write(b"ok")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        with contextlib.suppress(OSError):
            probe.unlink(missing_ok=True)
        free_text = _format_storage_bytes(_available_storage_bytes(path))
        raise LaunchError(
            f"目标位置不可写，无法{purpose}。目标位置：{path}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc


def _available_storage_bytes(target: str | Path) -> int:
    candidate = Path(target)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return 0
        candidate = parent
    try:
        return int(shutil.disk_usage(str(candidate)).free)
    except OSError:
        return 0


def _is_reparse_or_symlink(path: str | Path) -> bool:
    candidate = Path(path)
    try:
        if candidate.is_symlink():
            return True
        st = os.lstat(candidate)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat_module, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _find_reparse_ancestor(path: str | Path) -> Path | None:
    candidate = Path(os.path.abspath(str(path)))
    for node in reversed([candidate, *candidate.parents]):
        if _is_reparse_or_symlink(node):
            return node
    return None


def _assert_no_reparse_ancestors(path: str | Path, *, purpose: str = "写入") -> None:
    bad = _find_reparse_ancestor(path)
    if bad is not None:
        free_text = _format_storage_bytes(_available_storage_bytes(path))
        raise LaunchError(
            f"目标位置不可写，无法{purpose}。目标路径包含符号链接或目录联接点：{bad}"
            f"（目标：{Path(path)}）；可用：{free_text}。为防止写入其他磁盘已停止。"
        )


def _collect_inherited_hf_roots() -> list[str]:
    candidates: list[Path] = []
    existing = os.environ.get("OPENVTS_INHERITED_HF_ROOTS", "") or ""
    for item in existing.split(os.pathsep):
        if item.strip():
            candidates.append(Path(item.strip()).expanduser())
    for key in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    ):
        raw = os.environ.get(key, "").strip()
        if raw:
            path = Path(raw).expanduser()
            candidates.append(path)
            if path.name.lower() != "hub":
                candidates.append(path / "hub")
    for key, suffixes in (
        ("HF_HOME", ("", "hub")),
        ("XDG_CACHE_HOME", ("huggingface", "huggingface/hub")),
    ):
        raw = os.environ.get(key, "").strip()
        if raw:
            base = Path(raw).expanduser()
            for suffix in suffixes:
                candidates.append(base / suffix if suffix else base)
    home_raw = os.environ.get("USERPROFILE", "").strip() or os.environ.get("HOME", "").strip()
    home = Path(home_raw).expanduser() if home_raw else Path.home()
    candidates.extend(
        [home / ".cache" / "huggingface" / "hub", home / ".cache" / "huggingface"]
    )
    results: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(str(candidate)))
        if key not in seen:
            seen.add(key)
            results.append(os.path.abspath(str(candidate)))
    return results


def assert_storage_space(
    target: str | Path,
    required_bytes: int,
    *,
    purpose: str = "写入",
    reserve_bytes: int = 0,
) -> None:
    needed = max(0, int(required_bytes)) + max(0, int(reserve_bytes))
    free = _available_storage_bytes(target)
    if free < needed:
        raise LaunchError(
            f"磁盘空间不足，无法{purpose}。目标位置：{Path(target)}；"
            f"需要：{_format_storage_bytes(needed)}；可用：{_format_storage_bytes(free)}。"
            "请清理空间或更换安装位置后重试。"
        )


def _min_storage_free_bytes(default_bytes: int = 512 * 1024 * 1024) -> int:
    raw = os.environ.get("OPENVTS_STORAGE_REQUIRED_BYTES", "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            return max(0, int(raw))
    return default_bytes


def apply_storage_environment(
    data_dir: str | Path,
    *,
    create: bool = True,
    purpose: str = "启动应用",
) -> dict[str, str | None]:
    """Confine this process and all children to install-root temp/cache directories."""
    if create:
        prepare_storage_layout(data_dir, purpose=purpose)
    overrides = _storage_env_overrides(data_dir)
    overrides["OPENVTS_INHERITED_HF_ROOTS"] = os.pathsep.join(_collect_inherited_hf_roots())
    undo: dict[str, str | None] = {}
    for key in (*overrides, *_STORAGE_REDIRECT_KEYS):
        undo[key] = os.environ.get(key)
    for key in _STORAGE_REDIRECT_KEYS:
        os.environ.pop(key, None)
    os.environ.update(overrides)
    with contextlib.suppress(Exception):
        tempfile.tempdir = None
    return undo


def restore_storage_environment(undo: dict[str, str | None]) -> None:
    for key, previous in undo.items():
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    with contextlib.suppress(Exception):
        tempfile.tempdir = None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


# ---------------------------------------------------------------------------
# Process inspection / single-instance lock
# ---------------------------------------------------------------------------


def _normalize_exe(value: Any) -> str:
    if not value:
        return ""
    try:
        return os.path.normcase(os.path.normpath(str(value)))
    except (TypeError, ValueError):
        return str(value).lower()


def _win32_query_process(pid: int) -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE
        query_image = kernel32.QueryFullProcessImageNameW
        query_image.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        query_image.restype = wintypes.BOOL
        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL
        get_times = kernel32.GetProcessTimes
        get_times.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        get_times.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL

        process_query_limited = 0x1000
        still_active = 259
        handle = open_process(process_query_limited, False, int(pid))
        if not handle:
            last_error = ctypes.get_last_error()
            alive = last_error == 5  # ERROR_ACCESS_DENIED: process exists.
            return {"pid": int(pid), "alive": alive, "exe": "", "create_time": None}
        try:
            exit_code = wintypes.DWORD()
            if not get_exit_code(handle, ctypes.byref(exit_code)):
                return {"pid": int(pid), "alive": False, "exe": "", "create_time": None}
            if exit_code.value != still_active:
                return {"pid": int(pid), "alive": False, "exe": "", "create_time": None}
            create_time: float | None = None
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            if get_times(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel_time),
                ctypes.byref(user_time),
            ):
                filetime = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                create_time = filetime / 10_000_000.0 - 11644473600.0
            size = wintypes.DWORD(32768)
            buffer = ctypes.create_unicode_buffer(size.value)
            exe = ""
            if query_image(handle, 0, buffer, ctypes.byref(size)):
                exe = buffer.value
            return {
                "pid": int(pid),
                "alive": True,
                "exe": exe,
                "create_time": create_time,
            }
        finally:
            close_handle(handle)
    except Exception:
        return None


def _query_process_cim(pid: int) -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    script = (
        f"$p = Get-CimInstance Win32_Process -Filter \"ProcessId={int(pid)}\" | "
        "Select-Object -First 1; "
        "if ($null -ne $p) { "
        "$ct = $null; try { $ct = [double]([DateTimeOffset]$p.CreationDate).ToUnixTimeSeconds() } "
        "catch { }; "
        "[pscustomobject]@{ pid = [int]$p.ProcessId; exe = [string]$p.ExecutablePath; "
        "cmdline = [string]$p.CommandLine; create_time = $ct } | ConvertTo-Json -Compress }"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            **_subprocess_extra_kwargs(),
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        raw = json.loads(result.stdout.strip())
    except ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        proc_pid = int(raw.get("pid"))
    except (TypeError, ValueError):
        return None
    create_time = raw.get("create_time")
    try:
        create_time = float(create_time) if create_time is not None else None
    except (TypeError, ValueError):
        create_time = None
    return {
        "pid": proc_pid,
        "alive": True,
        "exe": str(raw.get("exe") or ""),
        "cmdline": str(raw.get("cmdline") or ""),
        "create_time": create_time,
    }


def _posix_process_create_time(pid: int) -> float | None:
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rest = stat_text[stat_text.rfind(")") + 2 :].split()
        start_ticks = int(rest[19])
        clock_ticks = float(os.sysconf("SC_CLK_TCK"))
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("btime "):
                return float(line.split()[1]) + start_ticks / clock_ticks
    except Exception:
        return None
    return None


def _posix_process_info(pid: int) -> dict[str, Any]:
    alive = is_process_alive(pid)
    exe = ""
    cmdline = ""
    create_time: float | None = None
    if alive:
        with contextlib.suppress(OSError):
            exe = os.readlink(f"/proc/{pid}/exe")
        with contextlib.suppress(OSError):
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            cmdline = raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
        create_time = _posix_process_create_time(pid)
    return {
        "pid": int(pid),
        "alive": alive,
        "exe": exe,
        "cmdline": cmdline,
        "create_time": create_time,
    }


def get_process_info(pid: int) -> dict[str, Any] | None:
    """Return process metadata (alive, exe, create_time, optional cmdline) or None."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if os.name != "nt":
        return _posix_process_info(pid)
    info = _win32_query_process(pid)
    if info is not None and not info.get("alive"):
        return info
    if info is not None and info.get("exe") and info.get("create_time") is not None:
        return info
    cim = _query_process_cim(pid)
    if cim is not None:
        return cim
    return info or {"pid": pid, "alive": False, "exe": "", "create_time": None}


def is_process_alive(pid: int) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        info = get_process_info(pid)
        return bool(info and info.get("alive"))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # A terminated-but-unreaped (zombie) process still answers kill(0); treat it as exited.
    with contextlib.suppress(OSError, IndexError):
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        if stat_text[stat_text.rfind(")") + 2 :].split()[0] in ("Z", "X"):
            return False
    return True


def current_process_create_time() -> float | None:
    info = get_process_info(os.getpid())
    if info and info.get("create_time") is not None:
        return float(info["create_time"])
    if os.name != "nt":
        return _posix_process_create_time(os.getpid())
    return None


def make_instance_record(
    *,
    pid: int | None = None,
    exe: str | None = None,
    create_time: float | None = None,
) -> dict[str, Any]:
    actual_pid = os.getpid() if pid is None else int(pid)
    info = get_process_info(actual_pid) or {}
    if create_time is None:
        create_time = info.get("create_time")
        if create_time is None and actual_pid == os.getpid():
            create_time = current_process_create_time()
    if exe is None:
        exe = info.get("exe") or sys.executable
    return {
        "pid": actual_pid,
        "create_time": create_time,
        "exe": str(exe),
        "marker": INSTANCE_MARKER,
        "started_at": _utc_now_iso(),
    }


def read_instance_record(lock_path: str | Path) -> dict[str, Any] | None:
    try:
        raw = Path(lock_path).read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_instance_record(lock_path: str | Path, record: dict[str, Any]) -> None:
    _atomic_write_json(Path(lock_path), record)


def cleanup_instance_lock(lock_path: str | Path, *, owner_pid: int | None = None) -> bool:
    """Delete instance.json only when it still belongs to ``owner_pid`` (default: us)."""
    owner = os.getpid() if owner_pid is None else int(owner_pid)
    path = Path(lock_path)
    record = read_instance_record(path)
    if record is None or record.get("marker") != INSTANCE_MARKER:
        return False
    try:
        record_pid = int(record.get("pid"))
    except (TypeError, ValueError):
        return False
    if record_pid != owner:
        return False
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _cmdline_looks_like_openvts(cmdline: str) -> bool:
    """Match our launcher/app by program name or arguments, not by interpreter path.

    A venv living under an ``openvts-live`` checkout puts "openvts" into *every*
    Python command line, so the interpreter path (argv[0]) only counts when its
    basename itself is an OpenVTS executable.
    """
    text = cmdline.strip().lower()
    if not text:
        return False
    if text.startswith('"'):
        end = text.find('"', 1)
        argv0, rest = (text[1:end], text[end + 1 :]) if end > 0 else (text[1:], "")
    else:
        argv0, _, rest = text.partition(" ")
    prog = argv0.replace("\\", "/").rsplit("/", 1)[-1]
    if prog.startswith("openvts"):
        return True
    return "launch_app.py" in rest or "openvts" in rest


def is_openvts_instance(record: dict[str, Any] | None) -> bool:
    """Verify a lockfile record still refers to our live OpenVTS-Live process."""
    if not isinstance(record, dict) or record.get("marker") != INSTANCE_MARKER:
        return False
    try:
        pid = int(record.get("pid"))
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    live = get_process_info(pid)
    if not live or not live.get("alive"):
        return False

    rec_exe = _normalize_exe(record.get("exe"))
    live_exe = _normalize_exe(live.get("exe"))
    if not rec_exe:
        return False
    if live_exe:
        if rec_exe != live_exe:
            return False
    elif os.name == "nt":
        # Windows provides the image path (QueryFullProcessImageNameW / CIM); fail closed if absent.
        return False

    rec_ct = record.get("create_time")
    live_ct = live.get("create_time")
    if rec_ct is None and live_ct is not None:
        # The live process has a start time but the record doesn't: PID reuse can't be
        # ruled out, so don't fall back to the (weaker) command-line heuristic.
        return False
    ct_available = False
    if rec_ct is not None and live_ct is not None:
        try:
            if abs(float(rec_ct) - float(live_ct)) > 2.0:
                return False
            ct_available = True
        except (TypeError, ValueError):
            return False

    cmdline = str(live.get("cmdline") or "").lower()
    cmdline_matches = _cmdline_looks_like_openvts(cmdline)
    if cmdline and not cmdline_matches:
        return False
    return ct_available or cmdline_matches


def format_restart_prompt(pid: int) -> str:
    return (
        f"检测到 OpenVTS-Live 已经在运行（进程 PID：{pid}）。\n\n"
        "如果继续启动，将先关闭之前的程序再重新打开。\n\n"
        "是否关闭旧程序并重新启动？"
    )


def _win32_message_box(body: str, title: str, flags: int) -> int | None:
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        message_box = user32.MessageBoxW
        message_box.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
        message_box.restype = ctypes.c_int
        return int(message_box(None, body, title, flags))
    except Exception:
        return None


def _console_restart_prompt(pid: int) -> bool:
    prompt = (
        f"检测到 OpenVTS-Live 已经在运行（进程 PID：{pid}）。\n"
        "是否关闭旧程序并重新启动？ [y/N]: "
    )
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def ask_restart_confirmation(
    pid: int,
    *,
    interactive: str = "console",
    prompt_fn: Callable[[int], bool] | None = None,
    popup_fn: Callable[[int], bool] | None = None,
) -> bool:
    """Ask whether to close the running instance; defaults safely to No."""
    mode = interactive if interactive in {"gui", "console", "none"} else "console"
    if mode == "none":
        return False
    if mode == "gui":
        signal_hide_splash()
        if popup_fn is not None:
            return bool(popup_fn(pid))
        flags = MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND
        result = _win32_message_box(format_restart_prompt(pid), POPUP_TITLE_RUNNING, flags)
        if result is None:
            return _console_restart_prompt(pid)
        return result == IDYES
    if prompt_fn is not None:
        return bool(prompt_fn(pid))
    return _console_restart_prompt(pid)


def _request_tree_terminate(pid: int, *, force: bool) -> None:
    if os.name == "nt":
        command = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            command.append("/F")
        with contextlib.suppress(Exception):
            subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                **_subprocess_extra_kwargs(),
            )
        return
    with contextlib.suppress(Exception):
        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)


def _identity_matches_expected(pid: int, expected_record: dict[str, Any] | None) -> bool:
    if expected_record is None:
        return is_process_alive(pid)
    try:
        if int(expected_record.get("pid")) != int(pid):
            return False
    except (TypeError, ValueError):
        return False
    return is_openvts_instance(expected_record)


def terminate_instance(
    pid: int,
    *,
    timeout: float = 3.0,
    expected_record: dict[str, Any] | None = None,
) -> bool:
    """Gracefully terminate the old instance tree, falling back to /F after re-verification."""
    if not _identity_matches_expected(pid, expected_record):
        return True
    _request_tree_terminate(pid, force=False)
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if not is_process_alive(pid):
            return True
        if expected_record is not None and not _identity_matches_expected(pid, expected_record):
            return True
        time.sleep(0.1)
    if not is_process_alive(pid):
        return True
    if not _identity_matches_expected(pid, expected_record):
        return True
    _request_tree_terminate(pid, force=True)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not is_process_alive(pid):
            return True
        time.sleep(0.1)
    return not is_process_alive(pid)


_INSTANCE_ACQUIRE_THREAD_LOCK = threading.Lock()


def _acquire_win32_mutex(lock_path: Path) -> int | None:
    """Wait on a path-scoped Win32 named mutex; None means use the file-lock fallback."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_mutex = kernel32.CreateMutexW
        create_mutex.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        create_mutex.restype = wintypes.HANDLE
        wait = kernel32.WaitForSingleObject
        wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        wait.restype = wintypes.DWORD
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL

        digest = hashlib.sha1(str(lock_path.resolve()).encode("utf-8")).hexdigest()
        handle = create_mutex(None, False, f"Local\\OpenVTSLiveLauncher_{digest}")
        if not handle:
            return None
        result = wait(handle, 15000)
        if result in (0x00000000, 0x00000080):
            return int(handle)
        close_handle(handle)
        if result == 0x00000102:
            raise LaunchError("另一个 OpenVTS-Live 启动流程正在进行中，请稍后重试。")
        return None
    except LaunchError:
        raise
    except Exception:
        return None


def _release_win32_mutex(handle: int) -> None:
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        release = kernel32.ReleaseMutex
        release.argtypes = [wintypes.HANDLE]
        release.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        release(handle)
        close_handle(handle)
    except Exception:
        pass


@contextlib.contextmanager
def _file_lock_guard(lock_path: Path) -> Iterator[None]:
    guard_path = lock_path.with_name(lock_path.name + ".guard")
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    handle = guard_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


@contextlib.contextmanager
def _instance_guard(lock_path: Path) -> Iterator[None]:
    """Serialize the check-and-acquire critical section across threads and processes."""
    with _INSTANCE_ACQUIRE_THREAD_LOCK:
        if os.name == "nt":
            mutex_handle = _acquire_win32_mutex(lock_path)
            if mutex_handle is not None:
                try:
                    yield
                finally:
                    _release_win32_mutex(mutex_handle)
                return
        with _file_lock_guard(lock_path):
            yield


def acquire_instance_lock(
    lock_path: str | Path,
    *,
    replace_existing: bool = False,
    abort_if_running: bool = False,
    interactive: str = "none",
    prompt_fn: Callable[[int], bool] | None = None,
    popup_fn: Callable[[int], bool] | None = None,
    kill_fn: Callable[[int], bool] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[bool, str, int | None]:
    """Inspect an existing lockfile and acquire a fresh lock for this process.

    Returns ``(should_continue, status, existing_pid)`` where status is one of
    ``acquired``, ``replaced``, ``aborted`` or ``declined``.
    """
    path = Path(lock_path)
    say = emit or (lambda message: safe_print(message))
    with _instance_guard(path):
        existing = read_instance_record(path)
        replaced_pid: int | None = None

        if existing is not None and is_openvts_instance(existing):
            pid = int(existing["pid"])
            if abort_if_running:
                say(f"OpenVTS-Live 已在运行（PID：{pid}），已跳过启动。")
                return False, "aborted", pid
            if not replace_existing:
                confirmed = ask_restart_confirmation(
                    pid,
                    interactive=interactive,
                    prompt_fn=prompt_fn,
                    popup_fn=popup_fn,
                )
                if not confirmed:
                    say("已保留正在运行的 OpenVTS-Live 实例，本次启动已取消。")
                    return False, "declined", pid
            if is_openvts_instance(existing):
                if kill_fn is None:
                    killed = terminate_instance(pid, expected_record=existing)
                else:
                    killed = bool(kill_fn(pid))
                if not killed:
                    raise LaunchError(
                        f"无法关闭正在运行的旧程序（PID：{pid}），请手动关闭后重试。"
                    )
                old_record = read_instance_record(path)
                if old_record is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        if int(old_record.get("pid")) == pid:
                            with contextlib.suppress(OSError):
                                path.unlink()
                replaced_pid = pid

        write_instance_record(path, make_instance_record())
        return True, ("replaced" if replaced_pid is not None else "acquired"), replaced_pid


# ---------------------------------------------------------------------------
# Mirror selection / auto-maintenance helpers
# ---------------------------------------------------------------------------


def _normalize_mirror_mode(mode: str | None) -> str:
    value = (mode or os.environ.get("OPENVTS_MIRROR_MODE") or "auto").strip().lower()
    return value if value in {"auto", "cn", "global"} else "auto"


def probe_url(url: str, timeout: float = 5.0) -> bool:
    """Quick HTTPS reachability probe. TLS certificate verification stays enabled."""
    try:
        request = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": "OpenVTS-Live-Launcher/0.1"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            return 200 <= status < 400
    except Exception:
        return False


def select_pypi_mirrors(
    mode: str | None = None,
    explicit_index: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[str]:
    """Return an ordered PyPI index fallback chain based on mode / explicit override."""
    override = explicit_index if explicit_index is not None else os.environ.get("OPENVTS_PIP_INDEX")
    if override and str(override).strip():
        return [_require_https_url(str(override), label="OPENVTS_PIP_INDEX")]
    normalized = _normalize_mirror_mode(mode)
    cn_mirrors = list(CN_PYPI_MIRRORS)
    official = [OFFICIAL_PYPI_INDEX]
    if normalized == "cn":
        return _dedupe(cn_mirrors + official)
    if normalized == "global":
        return _dedupe(official + cn_mirrors)
    if probe_fn is not None:
        try:
            official_ok = bool(probe_fn(OFFICIAL_PYPI_INDEX))
        except Exception:
            official_ok = False
        ordered = (official + cn_mirrors) if official_ok else (cn_mirrors + official)
        return _dedupe(ordered)
    return _dedupe(official + cn_mirrors)


_MIRROR_UNSAFE_RE = re.compile(r"[=\s\x00-\x1f\x7f]")
_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:key|api_key|apikey|token|access_token|auth|secret|sig|signature|"
    r"sessdata|password)=)[^&#\s]+"
)


def _redact_url_for_error(value: str) -> str:
    text = str(value or "")
    text = re.sub(r"(?i)(https?://)[^/?#@\s]+@", r"\1***@", text)
    return _SECRET_QUERY_RE.sub(r"\1***", text)


def _is_blocked_host_literal(host: str) -> bool:
    normalized = str(host or "").lower().strip("[]").rstrip(".")
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True
    try:
        literal = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return not literal.is_global


def _require_https_url(value: str, *, label: str) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"{label} 必须是有效的 https:// 地址（不能包含空白或控制字符）。")
    parts = urllib.parse.urlsplit(text)
    if parts.scheme.lower() != "https" or not parts.netloc or not parts.hostname:
        raise ValueError(f"{label} 必须使用 https:// 地址：{_redact_url_for_error(text)}")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{label} 不能包含用户名或密码。")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"{label} 的端口无效：{_redact_url_for_error(text)}") from exc
    if _is_blocked_host_literal(parts.hostname):
        raise ValueError(f"{label} 不能指向本机或内网地址。")
    return text


def _normalize_mirror_prefix(prefix: str) -> str:
    value = str(prefix).strip()
    if not value:
        return ""
    if "://" not in value:
        value = "https://" + value
    if _MIRROR_UNSAFE_RE.search(value):
        raise ValueError("GitHub 镜像地址不能包含 '='、空白或控制字符。")
    parts = urllib.parse.urlsplit(value)
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise ValueError(f"GitHub 镜像地址必须使用 https://：{_redact_url_for_error(value)}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("GitHub 镜像地址不能包含用户名或密码。")
    if _is_blocked_host_literal(parts.hostname or ""):
        raise ValueError("GitHub 镜像地址不能指向本机或内网地址。")
    if not value.endswith("/"):
        value += "/"
    return value


def _strip_url_userinfo(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    with contextlib.suppress(ValueError):
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _github_mirror_prefixes(explicit_mirror: str | None = None) -> list[str]:
    explicit = (
        explicit_mirror
        if explicit_mirror is not None
        else os.environ.get("OPENVTS_GITHUB_MIRROR")
    )
    if explicit and str(explicit).strip():
        normalized = _normalize_mirror_prefix(str(explicit))
        return [normalized] if normalized else []
    return [_normalize_mirror_prefix(prefix) for prefix in CN_GITHUB_MIRROR_PREFIXES]


def rewrite_github_url_candidates(
    url: str,
    mode: str | None = None,
    explicit_mirror: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[str]:
    """Return ordered HTTPS candidates for a GitHub URL (official + CN mirror prefixes)."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in GITHUB_HOSTS:
        return [url]
    clean_url = _strip_url_userinfo(url)
    normalized = _normalize_mirror_mode(mode)
    explicit = (
        explicit_mirror
        if explicit_mirror is not None
        else os.environ.get("OPENVTS_GITHUB_MIRROR")
    )
    prefixes = _github_mirror_prefixes(explicit_mirror)
    mirrored = [prefix + clean_url for prefix in prefixes]
    if explicit and str(explicit).strip():
        return _dedupe(mirrored + [clean_url])
    if normalized == "cn":
        return _dedupe(mirrored + [clean_url])
    if normalized == "global":
        return _dedupe([clean_url] + mirrored)
    if probe_fn is not None:
        try:
            official_ok = bool(probe_fn(clean_url))
        except Exception:
            official_ok = False
        ordered = ([clean_url] + mirrored) if official_ok else (mirrored + [clean_url])
        return _dedupe(ordered)
    return _dedupe([clean_url] + mirrored)


def build_git_mirror_args(
    mode: str | None = None,
    explicit_mirror: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
) -> list[str]:
    """Build per-command ``git -c url.<mirror>.insteadOf=...`` args (never edits global config)."""
    normalized = _normalize_mirror_mode(mode)
    explicit = (
        explicit_mirror
        if explicit_mirror is not None
        else os.environ.get("OPENVTS_GITHUB_MIRROR")
    )
    prefix = ""
    if explicit and str(explicit).strip():
        prefix = _normalize_mirror_prefix(str(explicit))
    elif normalized == "global":
        return []
    elif normalized == "cn":
        prefix = _normalize_mirror_prefix(CN_GITHUB_MIRROR_PREFIXES[0])
    else:
        if probe_fn is not None:
            try:
                if probe_fn("https://github.com/"):
                    return []
            except Exception:
                pass
        prefix = _normalize_mirror_prefix(CN_GITHUB_MIRROR_PREFIXES[0])
    if not prefix:
        return []
    base = f"{prefix}https://github.com/"
    return ["-c", f"url.{base}.insteadOf=https://github.com/"]


def ensure_embed_pth(pth_path: str | Path, src_rel: str = DEFAULT_SRC_REL) -> bool:
    """Deterministically configure ``python311._pth``; returns True when content changed."""
    path = Path(pth_path)
    required = ["python311.zip", ".", r"Lib\site-packages"]
    if src_rel:
        required.append(src_rel)
    required.append("import site")
    desired = "\r\n".join(required) + "\r\n"
    current: str | None = None
    with contextlib.suppress(OSError):
        current = path.read_text(encoding="utf-8")
    if current is not None:
        existing_lines = [line.strip() for line in current.splitlines() if line.strip()]
        if existing_lines == required:
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(desired, encoding="utf-8", newline="")
    return True


def normalize_extras(extras: str | Iterable[str] | None = None) -> list[str]:
    if extras is None:
        return list(RUNTIME_EXTRAS)
    if isinstance(extras, str):
        items = [part.strip() for part in extras.split(",")]
    else:
        items = [str(part).strip() for part in extras]
    result: list[str] = []
    for item in items:
        if item and item not in result:
            result.append(item)
    return result


def _refresh_site_packages_paths() -> None:
    """Process newly installed .pth files (e.g. pywin32) without restarting Python."""
    import site

    site_packages = PORTABLE_DIR / "Lib" / "site-packages"
    if site_packages.is_dir():
        with contextlib.suppress(Exception):
            site.addsitedir(str(site_packages))


def missing_required_modules(modules: Iterable[str] = REQUIRED_RUNTIME_MODULES) -> list[str]:
    ensure_src_on_path()
    _refresh_site_packages_paths()
    importlib.invalidate_caches()
    missing: list[str] = []
    for name in modules:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, AttributeError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is None:
            missing.append(name)
    return missing


def verify_required_imports(modules: Iterable[str] = REQUIRED_RUNTIME_MODULES) -> list[str]:
    ensure_src_on_path()
    _refresh_site_packages_paths()
    importlib.invalidate_caches()
    failed: list[str] = []
    for name in modules:
        sink_out = io.StringIO()
        sink_err = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
                importlib.import_module(name)
        except Exception:
            failed.append(name)
    return failed


def compute_env_stamp(
    pyproject_path: str | Path,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    *,
    python_version: str | None = None,
) -> dict[str, Any]:
    path = Path(pyproject_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema": 1,
        "pyproject_sha256": digest,
        "python_version": python_version or platform.python_version(),
        "extras": normalize_extras(extras),
    }


def save_env_stamp(
    stamp_path: str | Path,
    pyproject_path: str | Path,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    *,
    python_version: str | None = None,
) -> dict[str, Any]:
    payload = compute_env_stamp(pyproject_path, extras, python_version=python_version)
    payload["updated_at"] = _utc_now_iso()
    _atomic_write_json(Path(stamp_path), payload)
    return payload


def is_env_maintenance_needed(
    stamp_path: str | Path,
    pyproject_path: str | Path,
    required_modules: Iterable[str] = REQUIRED_RUNTIME_MODULES,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    *,
    python_version: str | None = None,
    module_checker: Callable[[Iterable[str]], list[str]] | None = None,
) -> bool:
    """Return True when the runtime stamp is missing, drifted or imports are broken."""
    try:
        current = compute_env_stamp(pyproject_path, extras, python_version=python_version)
    except OSError:
        return True
    try:
        raw = Path(stamp_path).read_text(encoding="utf-8")
        stamp = json.loads(raw)
    except (OSError, ValueError):
        return True
    if not isinstance(stamp, dict):
        return True
    if stamp.get("pyproject_sha256") != current["pyproject_sha256"]:
        return True
    if str(stamp.get("python_version")) != str(current["python_version"]):
        return True
    if sorted(normalize_extras(stamp.get("extras"))) != sorted(current["extras"]):
        return True
    checker = module_checker or missing_required_modules
    return bool(checker(required_modules))


def build_pip_install_command(
    index_url: str,
    *,
    python_executable: str | Path | None = None,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    pyproject_path: str | Path | None = None,
) -> list[str]:
    extras_list = normalize_extras(extras)
    if "dev" in extras_list:
        raise ValueError("The 'dev' extra is not allowed for end-user runtime maintenance")
    python = str(python_executable or sys.executable)
    pip_cache_dir = str(_storage_paths_for_data_dir(_active_storage_data_dir())["pip_cache_dir"])
    if IS_PACKAGED:
        requirements = load_dependency_specs(pyproject_path or PYPROJECT_PATH, extras_list)
        if not requirements:
            raise ValueError("无法从打包配置中读取运行依赖清单。")
        return [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--progress-bar",
            "off",
            "--index-url",
            str(index_url),
            "--cache-dir",
            pip_cache_dir,
            *requirements,
        ]
    spec = ".[" + ",".join(extras_list) + "]"
    return [
        python,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--progress-bar",
        "off",
        "--index-url",
        str(index_url),
        "--cache-dir",
        pip_cache_dir,
        "-e",
        spec,
    ]


def build_maintain_commands(
    index_urls: Iterable[str],
    *,
    python_executable: str | Path | None = None,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    pyproject_path: str | Path | None = None,
) -> list[list[str]]:
    return [
        build_pip_install_command(
            url,
            python_executable=python_executable,
            extras=extras,
            pyproject_path=pyproject_path,
        )
        for url in index_urls
    ]


_PIP_DOWNLOADING_RE = re.compile(
    r"^\s*Downloading\s+(?P<target>\S+)(?:\s+\((?P<size>[^)]+)\))?",
    re.IGNORECASE,
)


def _format_pip_dl_line(line: str) -> str | None:
    """Convert a raw pip output line into a concise live status marker."""
    stripped = line.strip()
    if not stripped:
        return None
    match = _PIP_DOWNLOADING_RE.match(stripped)
    if match:
        raw_target = match.group("target").split("?", 1)[0].split("#", 1)[0]
        fname = raw_target.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] or raw_target
        size_str = (match.group("size") or "").strip()
        if size_str:
            return f"[PIP_DL] file={fname} size={size_str}"
        return f"[PIP_DL] file={fname} size="
    if stripped.startswith("Collecting "):
        return stripped[:120]
    if stripped.startswith("Installing collected packages:"):
        return stripped[:160]
    return None


class _ProcessTreeGuard:
    """Best-effort OS job object (Windows) or process group (POSIX) for killing descendants."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc
        self._lock = threading.Lock()
        self._job: int | None = None
        self._pgid: int | None = None
        if os.name == "nt":
            self._job = _attach_windows_job_object(proc)
        else:
            with contextlib.suppress(OSError, AttributeError):
                self._pgid = os.getpgid(proc.pid)

    def terminate(self) -> None:
        with self._lock:
            job = self._job
            self._job = None
            pgid = self._pgid
        if os.name == "nt":
            if job is not None:
                _terminate_and_close_windows_job(job)
            else:
                with contextlib.suppress(Exception):
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(self._proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        **_subprocess_extra_kwargs(),
                    )
        else:
            with contextlib.suppress(OSError, ProcessLookupError):
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
        with contextlib.suppress(Exception):
            if self._proc.poll() is None:
                self._proc.kill()

    def close(self) -> None:
        with self._lock:
            job = self._job
            self._job = None
        if os.name == "nt" and job is not None:
            _close_windows_job_handle(job)


def _windows_job_api() -> Any | None:
    if os.name != "nt":
        return None
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _attach_windows_job_object(proc: subprocess.Popen[str]) -> int | None:
    if os.name != "nt":
        return None
    raw_handle = getattr(proc, "_handle", None)
    if not isinstance(raw_handle, int):
        return None
    try:
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = _windows_job_api()
        if kernel32 is None:
            return None
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = 0x2000
        # JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            kernel32.CloseHandle(job)
            return None
        if not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(raw_handle)):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _terminate_and_close_windows_job(job: int) -> None:
    try:
        from ctypes import wintypes

        kernel32 = _windows_job_api()
        if kernel32 is not None:
            handle = wintypes.HANDLE(job)
            kernel32.TerminateJobObject(handle, 1)
            kernel32.CloseHandle(handle)
    except Exception:
        pass


def _close_windows_job_handle(job: int) -> None:
    try:
        from ctypes import wintypes

        kernel32 = _windows_job_api()
        if kernel32 is not None:
            kernel32.CloseHandle(wintypes.HANDLE(job))
    except Exception:
        pass


def _kill_process_tree(
    proc: subprocess.Popen[str],
    guard: _ProcessTreeGuard | None = None,
) -> None:
    """Terminate proc and any descendants holding inherited pipes open."""
    if guard is not None:
        guard.terminate()
        return
    if os.name == "nt":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                **_subprocess_extra_kwargs(),
            )
    else:
        with contextlib.suppress(OSError, ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            proc.kill()


def _run_streaming_pip(
    command: list[str],
    *,
    cwd: str,
    timeout: float,
    say: Callable[[str], None],
) -> tuple[int, str]:
    """Run pip with live line-by-line stdout streaming and timeout enforcement."""
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    extra_kwargs = _subprocess_extra_kwargs()
    if os.name != "nt":
        extra_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **extra_kwargs,
    )
    guard = _ProcessTreeGuard(proc)
    lines: list[str] = []
    line_queue: queue.Queue[str | None] = queue.Queue()
    timed_out = False

    def _reader() -> None:
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line_queue.put(raw_line)
        except (OSError, ValueError):
            pass
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    killed = False
    deadline = time.monotonic() + max(0.05, float(timeout))
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                raw_line = line_queue.get(timeout=remaining)
            except queue.Empty:
                timed_out = True
                break
            if raw_line is None:
                break
            lines.append(raw_line)
            status_line = _format_pip_dl_line(raw_line)
            if status_line is not None:
                say(status_line)
        if timed_out:
            killed = True
            _kill_process_tree(proc, guard)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        else:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
                killed = True
                _kill_process_tree(proc, guard)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
    except BaseException:
        if not killed:
            killed = True
            _kill_process_tree(proc, guard)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        raise
    finally:
        if (timed_out or proc.poll() is None) and not killed:
            _kill_process_tree(proc, guard)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        else:
            guard.close()
        reader.join(timeout=0.2)
        if not reader.is_alive():
            with contextlib.suppress(Exception):
                if proc.stdout is not None:
                    proc.stdout.close()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output="".join(lines))
    return int(proc.returncode or 0), "".join(lines)


def run_pip_install_with_fallback(
    *,
    python_executable: str | Path | None = None,
    extras: str | Iterable[str] = RUNTIME_EXTRAS,
    mirror_mode: str | None = None,
    explicit_index: str | None = None,
    probe_fn: Callable[[str], bool] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    emit: Callable[[str], None] | None = None,
    timeout: float = 1800.0,
    stamp_path: str | Path | None = None,
    pyproject_path: str | Path | None = None,
    required_modules: Iterable[str] | None = None,
    verify_fn: Callable[[], list[str]] | None = None,
    python_version: str | None = None,
) -> tuple[bool, str]:
    """Install runtime extras through the mirror fallback chain and write the env stamp."""
    extras_list = normalize_extras(extras)
    if "dev" in extras_list:
        raise ValueError("The 'dev' extra is not allowed for end-user runtime maintenance")
    say = emit or (lambda message: safe_print(message))
    space_target = PORTABLE_DIR if PORTABLE_DIR.exists() else ROOT
    if python_executable:
        exe_parent = Path(str(python_executable)).expanduser().parent
        if exe_parent.exists():
            space_target = exe_parent
    try:
        assert_storage_space(
            space_target,
            _min_storage_free_bytes(),
            purpose="安装运行依赖",
        )
    except LaunchError as exc:
        return False, str(exc)
    effective_mode = _normalize_mirror_mode(mirror_mode)
    effective_override = (
        explicit_index if explicit_index is not None else os.environ.get("OPENVTS_PIP_INDEX")
    )
    pyproject_file = Path(pyproject_path) if pyproject_path is not None else PYPROJECT_PATH
    indexes = select_pypi_mirrors(
        effective_mode,
        explicit_index=effective_override,
        probe_fn=probe_fn or probe_url,
    )
    errors: list[str] = []
    selected_index = indexes[-1]
    succeeded = False
    for position, index in enumerate(indexes, start=1):
        command = build_pip_install_command(
            index,
            python_executable=python_executable,
            extras=extras_list,
            pyproject_path=pyproject_file,
        )
        say(f"正在准备运行依赖（下载源 {position}/{len(indexes)}：{index}）...")
        try:
            if run_fn is not None:
                result = run_fn(
                    command,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    **_subprocess_extra_kwargs(),
                )
                rc = int(getattr(result, "returncode", 1))
                output_text = str(
                    getattr(result, "stderr", "") or getattr(result, "stdout", "") or ""
                )
            else:
                rc, output_text = _run_streaming_pip(
                    command,
                    cwd=str(ROOT),
                    timeout=timeout,
                    say=say,
                )
        except Exception as exc:
            errors.append(f"{index}: {exc}")
            say("该下载源不可用，正在尝试备用镜像...")
            continue
        if rc == 0:
            selected_index = index
            succeeded = True
            break
        tail = output_text.strip().splitlines()[-1] if output_text.strip() else ""
        errors.append(f"{index}: exit={rc} {tail}".strip())
        say("当前镜像下载失败，正在尝试下一个镜像...")
    if not succeeded:
        summary = " | ".join(errors[-3:]) if errors else "未知网络错误"
        return False, f"运行依赖安装失败：{summary}"

    module_list = (
        tuple(required_modules)
        if required_modules is not None
        else REQUIRED_RUNTIME_MODULES
    )
    missing = (
        list(verify_fn())
        if verify_fn is not None
        else verify_required_imports(module_list)
    )
    if missing:
        return False, f"依赖安装后仍无法导入：{', '.join(missing)}"

    stamp_file = Path(stamp_path) if stamp_path is not None else ENV_STAMP_PATH
    save_env_stamp(stamp_file, pyproject_file, extras_list, python_version=python_version)
    return True, f"运行依赖已就绪（下载源：{selected_index}）"


def find_bundled_openvts_wheel(app_dir: str | Path | None = None) -> Path | None:
    """Locate the staged openvts_live wheel bundled in runtime/app (packaged layout)."""
    directory = Path(app_dir) if app_dir is not None else APP_DIR
    if not directory.is_dir():
        return None
    wheels = sorted(directory.glob("openvts_live-*.whl"))
    if not wheels:
        return None
    expected = current_app_version()
    for wheel in wheels:
        if f"-{expected}-" in wheel.name:
            return wheel
    return wheels[-1]


def _packaged_site_packages() -> Path:
    return (PORTABLE_DIR / "Lib" / "site-packages").resolve()


def _is_bundled_wheel_sys_path(entry: str) -> bool:
    if not entry or not str(entry).lower().endswith(".whl"):
        return False
    try:
        candidate = Path(entry).resolve()
        app_root = APP_DIR.resolve()
    except OSError:
        return False
    return (
        candidate.parent == app_root
        and candidate.name.lower().startswith("openvts_live-")
    )


def _strip_bundled_wheel_sys_path() -> None:
    """Remove only packaged bundled .whl entries; never touch unrelated paths."""
    cleaned = [entry for entry in sys.path if not _is_bundled_wheel_sys_path(entry)]
    if len(cleaned) != len(sys.path):
        sys.path[:] = cleaned


def _installed_openvts_version() -> str | None:
    try:
        import importlib.metadata

        if IS_PACKAGED:
            site_root = _packaged_site_packages()
            if not site_root.is_dir():
                return None
            for dist in importlib.metadata.distributions(path=[str(site_root)]):
                name = str(dist.metadata.get("Name") or "").replace("_", "-").lower()
                if name == "openvts-live":
                    return dist.version
            return None
        return importlib.metadata.version("openvts-live")
    except Exception:
        return None


def _openvts_importable() -> bool:
    """Verify the installed package strictly from real site-packages.

    The check runs against an isolated copy of ``sys.path``/``sys.modules`` so a
    bundled wheel entry or a partially imported package left by early storage
    helpers can never masquerade as an installed distribution.  Previous module
    state is restored afterwards so callers that only inspect readiness do not
    contaminate later real imports.
    """
    saved_path = list(sys.path)
    prior_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "openvts_live" or name.startswith("openvts_live.")
    }
    try:
        site_root = None
        if IS_PACKAGED:
            site_root = _packaged_site_packages()
            site_init = site_root / "openvts_live" / "__init__.py"
            if not site_init.is_file():
                return False
            filtered = [
                entry
                for entry in sys.path
                if not _is_bundled_wheel_sys_path(entry)
            ]
            filtered = [
                entry
                for entry in filtered
                if os.path.normcase(os.path.normpath(entry))
                not in {
                    os.path.normcase(os.path.normpath(str(site_root))),
                    os.path.normcase(os.path.normpath(str(SRC_DIR))),
                }
            ]
            sys.path[:] = [str(site_root), *filtered]
        for name in list(sys.modules):
            if name == "openvts_live" or name.startswith("openvts_live."):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()
        import openvts_live

        module_file = getattr(openvts_live, "__file__", None)
        if not module_file or not Path(module_file).is_file():
            return False
        if not hasattr(openvts_live, "__version__"):
            return False
        if str(getattr(openvts_live, "__version__", "")) != str(current_app_version()):
            return False
        if IS_PACKAGED:
            try:
                resolved = Path(module_file).resolve()
            except OSError:
                return False
            if site_root is None or site_root not in resolved.parents:
                return False
        return True
    except Exception:
        return False
    finally:
        for name in list(sys.modules):
            if name == "openvts_live" or name.startswith("openvts_live."):
                sys.modules.pop(name, None)
        sys.modules.update(prior_modules)
        sys.path[:] = saved_path


WHEEL_STAMP_FILENAME = ".openvts_wheel_sha256"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _purge_openvts_modules() -> None:
    """Clear import caches and loaded openvts_live modules after wheel replacement."""
    importlib.invalidate_caches()
    for mod_name in list(sys.modules):
        if mod_name == "openvts_live" or mod_name.startswith("openvts_live."):
            sys.modules.pop(mod_name, None)


def _prefer_bundled_openvts_wheel() -> Path | None:
    """Place the packaged bundled wheel ahead of stale site-packages on sys.path."""
    if not IS_PACKAGED:
        return None
    wheel = find_bundled_openvts_wheel()
    if wheel is None or not wheel.is_file():
        return None
    wheel_str = str(wheel.resolve())
    wheel_norm = os.path.normcase(os.path.normpath(wheel_str))
    loaded = sys.modules.get("openvts_live")
    loaded_file = str(getattr(loaded, "__file__", "") or "") if loaded is not None else ""
    loaded_norm = os.path.normcase(os.path.normpath(loaded_file)) if loaded_file else ""
    already_from_wheel = bool(loaded_norm) and loaded_norm.startswith(wheel_norm)
    if not sys.path or os.path.normcase(os.path.normpath(sys.path[0])) != wheel_norm:
        sys.path[:] = [
            entry
            for entry in sys.path
            if os.path.normcase(os.path.normpath(entry)) != wheel_norm
        ]
        sys.path.insert(0, wheel_str)
    if not already_from_wheel:
        _purge_openvts_modules()
    return wheel


def ensure_packaged_openvts_package(
    *, emit: Callable[[str], None] | None = None
) -> bool:
    """Reinstall the bundled openvts_live wheel when missing, outdated, broken, or replaced."""
    if not IS_PACKAGED:
        return True
    say = emit or (lambda message: safe_print(message))
    _strip_bundled_wheel_sys_path()

    def _record_failure(message: str) -> None:
        with contextlib.suppress(Exception):
            log_launch_failure(
                message,
                data_dir=_active_storage_data_dir(),
                context="maintain",
            )

    wheel = find_bundled_openvts_wheel()
    if wheel is None:
        message = "未找到内置应用组件安装包（openvts_live-*.whl），无法安全启动，请重新安装。"
        _record_failure(message)
        say(message)
        return False
    expected_version = current_app_version()
    stamp_path = PORTABLE_DIR / WHEEL_STAMP_FILENAME
    current_wheel_sha = ""
    with contextlib.suppress(OSError):
        current_wheel_sha = _file_sha256(wheel)
    recorded_wheel_sha = ""
    with contextlib.suppress(OSError):
        if stamp_path.is_file():
            recorded_wheel_sha = stamp_path.read_text(encoding="utf-8").strip()

    installed_version = _installed_openvts_version()
    version_ok = installed_version == expected_version
    sha_ok = (
        bool(recorded_wheel_sha)
        and bool(current_wheel_sha)
        and recorded_wheel_sha == current_wheel_sha
    )
    if version_ok and sha_ok and _openvts_importable():
        return True
    say(f"正在恢复应用组件（{wheel.name}）...")
    try:
        assert_storage_writable(PORTABLE_DIR, purpose="恢复应用组件")
        assert_storage_space(
            PORTABLE_DIR,
            _min_storage_free_bytes(256 * 1024 * 1024),
            purpose="恢复应用组件",
        )
    except LaunchError as exc:
        _record_failure(str(exc))
        say(str(exc))
        return False
    pip_cache_dir = str(_storage_paths_for_data_dir(_active_storage_data_dir())["pip_cache_dir"])
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--no-index",
        "--no-deps",
        "--force-reinstall",
        "--cache-dir",
        pip_cache_dir,
        str(wheel),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            **_subprocess_extra_kwargs(),
        )
    except Exception as exc:
        message = f"应用组件恢复失败：{redact_sensitive_text(str(exc))}"
        _record_failure(message)
        say(message)
        return False
    if int(getattr(result, "returncode", 1)) != 0:
        tail = str(getattr(result, "stderr", "") or getattr(result, "stdout", "") or "").strip()
        lines = tail.splitlines()
        detail = lines[-1] if lines else f"exit={getattr(result, 'returncode', '?')}"
        message = f"应用组件恢复失败：{redact_sensitive_text(detail)}"
        _record_failure(message)
        say(message)
        return False
    _purge_openvts_modules()
    _strip_bundled_wheel_sys_path()
    verified_version = _installed_openvts_version()
    if verified_version != expected_version or not _openvts_importable():
        message = (
            f"应用组件恢复后校验失败（期望版本 {expected_version}，"
            f"当前版本 {verified_version or '未安装'}），请重新安装。"
        )
        _record_failure(message)
        say(message)
        return False
    if current_wheel_sha:
        with contextlib.suppress(OSError):
            stamp_path.write_text(current_wheel_sha, encoding="utf-8")
    say(f"应用组件已恢复（{expected_version}）。")
    return True


def maintain_runtime(
    *,
    emit: Callable[[str], None] | None = None,
    data_dir: str | Path | None = None,
) -> int:
    say = emit or (lambda message: safe_print(message))
    target_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    policy: Any | None = None
    lock_token: str | None = None
    try:
        policy = _load_storage_policy_for_startup_lock()
        try:
            lock_token = policy.acquire_operation_lock(
                target_data_dir, "dependency_maintain", info="maintain"
            )
        except Exception as exc:
            raise LaunchError(str(exc)) from exc
        prepare_storage_layout(target_data_dir, purpose="准备运行环境")
        space_target = PORTABLE_DIR if PORTABLE_DIR.exists() else ROOT
        assert_storage_space(
            space_target,
            _min_storage_free_bytes(),
            purpose="安装运行依赖",
        )
        if target_data_dir.resolve() != space_target.resolve():
            assert_storage_space(
                target_data_dir,
                _min_storage_free_bytes(),
                purpose="准备运行依赖缓存",
            )
    except LaunchError as exc:
        if policy is not None and lock_token is not None:
            with contextlib.suppress(Exception):
                policy.release_operation_lock(target_data_dir, lock_token)
        message = redact_sensitive_text(str(exc), data_dir=target_data_dir)
        with contextlib.suppress(Exception):
            log_launch_failure(message, data_dir=target_data_dir, context="maintain")
        say(message)
        return 1
    try:
        pth_path = PORTABLE_DIR / PTH_FILENAME
        if pth_path.exists():
            with contextlib.suppress(OSError):
                ensure_embed_pth(pth_path, DEFAULT_SRC_REL)
        if IS_PACKAGED and not ensure_packaged_openvts_package(emit=say):
            return 1
        say("正在检查并自动维护运行依赖（首次准备可能需要几分钟，请保持联网）...")
        ok, detail = run_pip_install_with_fallback(emit=say)
        if ok:
            say(detail)
            _ensure_optional_audio_decoder(target_data_dir, emit=say)
            with contextlib.suppress(Exception):
                policy.cleanup_install_artifacts(target_data_dir, respect_lock=False)
            return 0
        with contextlib.suppress(Exception):
            log_launch_failure(detail, data_dir=target_data_dir, context="maintain")
        say(f"运行依赖准备失败：{detail}")
        return 1
    finally:
        if policy is not None and lock_token is not None:
            with contextlib.suppress(Exception):
                policy.release_operation_lock(target_data_dir, lock_token)


def _portable_decoder_python_executable() -> str | None:
    try:
        raw = Path(sys.executable)
        name = raw.name.lower()
        if name in {"pythonw.exe", "pythonw"}:
            sibling = raw.with_name("python.exe" if name == "pythonw.exe" else "python")
            if sibling.is_file():
                raw = sibling
        exe = raw.resolve()
        portable = PORTABLE_DIR.resolve()
    except OSError:
        return None
    if exe.parent != portable and portable not in exe.parents:
        return None
    if not exe.is_file():
        return None
    return str(exe)


def _ensure_optional_audio_decoder(
    data_dir: str | Path,
    *,
    emit: Callable[[str], None] | None = None,
    timeout: float = 45.0,
) -> bool:
    say = emit or (lambda message: safe_print(message))
    python_exe = _portable_decoder_python_executable()
    if not python_exe:
        return False
    try:
        ensure_src_on_path()
        _refresh_site_packages_paths()
        from openvts_live.storage import audio_decoder as decoder_mod
    except Exception as exc:
        with contextlib.suppress(Exception):
            say(
                "可选音频解码组件检查跳过："
                + redact_sensitive_text(str(exc), data_dir=data_dir)
            )
        return False
    attempted: dict[str, bool] = {"value": False}

    def _progress(stage: str, _fraction: float | None, detail: str) -> None:
        if stage in {"prepare", "source", "download", "install", "retry", "verify"}:
            attempted["value"] = True
        if detail:
            with contextlib.suppress(Exception):
                say(detail)

    try:
        status = decoder_mod.ensure_audio_decoder_best_effort(
            data_dir,
            python_executable=python_exe,
            progress=_progress,
            total_timeout=timeout,
        )
    except Exception as exc:
        with contextlib.suppress(Exception):
            say(
                "可选音频解码组件暂未就绪（不影响 WAV 与基础功能）："
                + redact_sensitive_text(str(exc), data_dir=data_dir)
            )
        return False
    if status.ready:
        with contextlib.suppress(Exception):
            _refresh_site_packages_paths()
        if status.repaired or attempted["value"]:
            version_text = f"（PyAV {status.version}）" if status.version else ""
            say(f"音频解码组件已就绪{version_text}。")
        return True
    with contextlib.suppress(Exception):
        say("可选音频解码组件尚未就绪；不影响 WAV 与基础功能，导入 M4A 时可一键修复。")
    return False


# ---------------------------------------------------------------------------
# Launcher preferences, model manager, updater and splash signaling
# ---------------------------------------------------------------------------


def signal_named_event(event_name: str | None) -> bool:
    """Signal a Windows named event (used to dismiss the native splash screen)."""
    if os.name != "nt" or not event_name or not str(event_name).strip():
        return False
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_event = kernel32.OpenEventW
        open_event.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        open_event.restype = wintypes.HANDLE
        create_event = kernel32.CreateEventW
        create_event.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        create_event.restype = wintypes.HANDLE
        set_event = kernel32.SetEvent
        set_event.argtypes = [wintypes.HANDLE]
        set_event.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        name = str(event_name).strip()
        handle = open_event(0x0002, False, name)
        if not handle:
            handle = create_event(None, True, False, name)
        if not handle:
            return False
        try:
            return bool(set_event(handle))
        finally:
            close_handle(handle)
    except Exception:
        return False


def signal_hide_splash() -> bool:
    """Hide the native splash screen before showing any Win32 dialog."""
    return signal_named_event(os.environ.get(SPLASH_HIDE_EVENT_ENV))


def launcher_prefs_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / LAUNCHER_PREFS_REL


def load_launcher_prefs(data_dir: str | Path) -> dict[str, Any]:
    prefs: dict[str, Any] = {"schema": 1, "mirror_mode": "auto", "skip_model_prompt": False}
    try:
        raw = json.loads(launcher_prefs_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return prefs
    if isinstance(raw, dict):
        mode = str(raw.get("mirror_mode") or "").strip().lower()
        if mode in {"auto", "cn", "global"}:
            prefs["mirror_mode"] = mode
        prefs["skip_model_prompt"] = bool(raw.get("skip_model_prompt", False))
    return prefs


def save_launcher_prefs(
    data_dir: str | Path,
    updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prefs = load_launcher_prefs(data_dir)
    for key, value in (updates or {}).items():
        if key == "mirror_mode":
            mode = str(value or "").strip().lower()
            prefs["mirror_mode"] = mode if mode in {"auto", "cn", "global"} else "auto"
        elif key == "skip_model_prompt":
            prefs["skip_model_prompt"] = bool(value)
        elif key in prefs:
            prefs[key] = value
    _atomic_write_json(launcher_prefs_path(data_dir), prefs)
    return prefs


def resolve_effective_mirror_mode(cli_mode: str | None, data_dir: str | Path) -> str:
    """Resolve mirror mode (CLI > env > launcher_prefs.json) and persist CLI overrides."""
    if cli_mode is not None and str(cli_mode).strip():
        mode = str(cli_mode).strip().lower()
        mode = mode if mode in {"auto", "cn", "global"} else "auto"
        os.environ["OPENVTS_MIRROR_MODE"] = mode
        with contextlib.suppress(OSError):
            save_launcher_prefs(data_dir, {"mirror_mode": mode})
        return mode
    env_mode = os.environ.get("OPENVTS_MIRROR_MODE")
    if env_mode and env_mode.strip():
        return _normalize_mirror_mode(env_mode)
    prefs = load_launcher_prefs(data_dir)
    mode = _normalize_mirror_mode(prefs.get("mirror_mode"))
    os.environ["OPENVTS_MIRROR_MODE"] = mode
    return mode


def parse_pref_updates(pairs: Sequence[str]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in str(pair):
            raise ValueError("偏好设置格式应为 KEY=VALUE。")
        key, raw_value = str(pair).split("=", 1)
        key = key.strip()
        value = raw_value.strip()
        if not key:
            raise ValueError("偏好设置缺少键名。")
        if key == "mirror_mode":
            mode = value.lower()
            if mode not in {"auto", "cn", "global"}:
                raise ValueError("镜像模式只能是 auto、cn 或 global。")
            updates[key] = mode
        elif key == "skip_model_prompt":
            updates[key] = value.lower() in {"1", "true", "yes", "on"}
        else:
            updates[key] = value
    return updates


def _read_project_version(pyproject_path: str | Path) -> str:
    try:
        raw = Path(pyproject_path).read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
    with contextlib.suppress(Exception):
        import tomllib

        data = tomllib.loads(raw)
        project = data.get("project")
        if isinstance(project, dict):
            version = project.get("version")
            if isinstance(version, str) and version.strip():
                return version.strip()
    match = re.search(r'(?m)^\s*version\s*=\s*["\']([^"\']+)["\']', raw)
    return match.group(1) if match else "0.0.0"


def current_app_version() -> str:
    """Return the packaged release version or the pyproject version in source mode."""
    for manifest in (RELEASE_MANIFEST_PATH, ROOT / "runtime" / "app" / "release_manifest.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and str(data.get("version") or "").strip():
            return str(data["version"]).strip()
    return _read_project_version(PYPROJECT_PATH)


def load_dependency_specs(
    pyproject_path: str | Path,
    extras: str | Iterable[str] | None = None,
) -> list[str]:
    """Read project + optional dependency specs from pyproject.toml (for packaged repair)."""
    path = Path(pyproject_path)
    try:
        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    project = data.get("project")
    if not isinstance(project, dict):
        return []
    extras_list = normalize_extras(extras)
    specs: list[str] = [str(item) for item in project.get("dependencies", []) or []]
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for extra in extras_list:
            specs.extend(str(item) for item in optional.get(extra, []) or [])
    return _dedupe(specs)


def _load_storage_policy_for_startup_lock() -> Any:
    """Load stdlib-only storage_policy before wheel restore without purging app modules."""
    if IS_PACKAGED:
        wheel = find_bundled_openvts_wheel()
        if wheel is not None and wheel.is_file():
            try:
                import types
                import zipfile

                with zipfile.ZipFile(wheel) as archive:
                    source = archive.read(
                        "openvts_live/storage/storage_policy.py"
                    ).decode("utf-8")
                module_name = "_openvts_storage_policy_startup_lock"
                module = types.ModuleType(module_name)
                module.__file__ = f"{wheel}!/openvts_live/storage/storage_policy.py"
                sys.modules[module_name] = module
                try:
                    exec(compile(source, module.__file__, "exec"), module.__dict__)
                except Exception:
                    sys.modules.pop(module_name, None)
                    raise
                return module
            except Exception:
                pass
    try:
        return importlib.import_module("openvts_live.storage.storage_policy")
    except Exception:
        pass
    import types

    candidates = [
        SRC_DIR / "openvts_live" / "storage" / "storage_policy.py",
        PORTABLE_DIR
        / "Lib"
        / "site-packages"
        / "openvts_live"
        / "storage"
        / "storage_policy.py",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            module_name = "_openvts_storage_policy_startup_lock"
            module = types.ModuleType(module_name)
            module.__file__ = str(path)
            source = path.read_text(encoding="utf-8")
            sys.modules[module_name] = module
            try:
                exec(compile(source, str(path), "exec"), module.__dict__)
            except Exception:
                sys.modules.pop(module_name, None)
                raise
            return module
        except Exception:
            continue
    raise RuntimeError("找不到 storage_policy，无法获取启动维护锁")


_MISSING_MODULE = object()


def _exec_isolated_storage_module(
    module_name: str,
    source: str,
    origin: str,
    *,
    policy_source: str | None = None,
    policy_origin: str | None = None,
) -> Any:
    """Execute a stdlib-ish storage submodule without importing storage/__init__.

    The temporary ``openvts_live.storage`` package aliases exist only while the
    module executes, so early maintenance cannot pollute real package imports or
    put the bundled wheel on ``sys.path``.
    """
    import types

    alias_names = (
        "openvts_live",
        "openvts_live.storage",
        "openvts_live.storage.storage_policy",
    )
    saved = {name: sys.modules.get(name, _MISSING_MODULE) for name in alias_names}
    private_name = f"_openvts_isolated_{module_name}"
    policy_name = "_openvts_isolated_storage_policy"
    created_private: list[str] = []
    try:
        package = types.ModuleType("openvts_live")
        package.__path__ = []
        package.__package__ = "openvts_live"
        storage_package = types.ModuleType("openvts_live.storage")
        storage_package.__path__ = []
        storage_package.__package__ = "openvts_live.storage"
        sys.modules["openvts_live"] = package
        sys.modules["openvts_live.storage"] = storage_package
        if policy_source is not None:
            policy_module = types.ModuleType(policy_name)
            policy_module.__file__ = policy_origin or origin
            policy_module.__package__ = "openvts_live.storage"
            sys.modules[policy_name] = policy_module
            created_private.append(policy_name)
            sys.modules["openvts_live.storage.storage_policy"] = policy_module
            exec(compile(policy_source, policy_module.__file__, "exec"), policy_module.__dict__)
        module = types.ModuleType(private_name)
        module.__file__ = origin
        module.__package__ = "openvts_live.storage"
        sys.modules[private_name] = module
        created_private.append(private_name)
        exec(compile(source, origin, "exec"), module.__dict__)
        return module
    except Exception:
        for name in created_private:
            sys.modules.pop(name, None)
        raise
    finally:
        for name, previous in saved.items():
            if previous is _MISSING_MODULE:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _load_packaged_storage_module(module_name: str) -> Any:
    """Load storage helpers from bundled wheel/site-packages without sys.path mutation."""
    import zipfile

    last_error: Exception | None = None
    member = f"openvts_live/storage/{module_name}.py"
    policy_member = "openvts_live/storage/storage_policy.py"
    wheels: list[Path] = []
    preferred = find_bundled_openvts_wheel()
    if preferred is not None and preferred.is_file():
        wheels.append(preferred)
    if APP_DIR.is_dir():
        wheels.extend(sorted(APP_DIR.glob("openvts_live-*.whl"), reverse=True))
    seen_wheels: set[str] = set()
    for wheel in wheels:
        key = os.path.normcase(os.path.normpath(str(wheel)))
        if key in seen_wheels:
            continue
        seen_wheels.add(key)
        try:
            with zipfile.ZipFile(wheel) as archive:
                names = set(archive.namelist())
                if member not in names:
                    continue
                source = archive.read(member).decode("utf-8")
                policy_source = (
                    archive.read(policy_member).decode("utf-8")
                    if module_name != "storage_policy" and policy_member in names
                    else None
                )
            return _exec_isolated_storage_module(
                module_name,
                source,
                f"{wheel}!/{member}",
                policy_source=policy_source,
                policy_origin=f"{wheel}!/{policy_member}",
            )
        except Exception as exc:
            last_error = exc

    site_packages = _packaged_site_packages()
    site_file = site_packages / "openvts_live" / "storage" / f"{module_name}.py"
    if site_file.is_file():
        try:
            policy_file = site_file.with_name("storage_policy.py")
            policy_source = (
                policy_file.read_text(encoding="utf-8")
                if module_name != "storage_policy" and policy_file.is_file()
                else None
            )
            return _exec_isolated_storage_module(
                module_name,
                site_file.read_text(encoding="utf-8"),
                str(site_file),
                policy_source=policy_source,
                policy_origin=str(policy_file),
            )
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise ModuleNotFoundError(f"找不到存储模块 openvts_live.storage.{module_name}")


def _load_storage_module(module_name: str) -> Any:
    """Load openvts_live.storage.<name> without exposing bundled wheels on sys.path."""
    if IS_PACKAGED:
        return _load_packaged_storage_module(module_name)
    if SRC_DIR.is_dir():
        src = str(SRC_DIR)
        if src not in sys.path:
            sys.path.insert(0, src)
    try:
        return importlib.import_module(f"openvts_live.storage.{module_name}")
    except Exception:
        candidates = [
            SRC_DIR / "openvts_live" / "storage" / f"{module_name}.py",
            PORTABLE_DIR
            / "Lib"
            / "site-packages"
            / "openvts_live"
            / "storage"
            / f"{module_name}.py",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            spec = importlib.util.spec_from_file_location(f"_openvts_{module_name}", path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
        raise


def resolve_model_dirs(data_dir: str | Path) -> tuple[Path, Path]:
    """Resolve the TTS / STT model folders from config.yaml or the default data layout."""
    data_path = Path(data_dir)
    default_tts = data_path / "tts_runtime"
    default_stt = data_path / "models" / "stt"
    values: dict[str, str] = {}
    config_path = data_path / "config.yaml"
    if config_path.is_file():
        with contextlib.suppress(OSError):
            raw = config_path.read_text(encoding="utf-8", errors="replace")
            for key in ("tts_runtime_dir", "tts_models_dir", "stt_models_dir"):
                match = re.search(rf"(?m)^\s*{key}\s*:\s*(.+?)\s*$", raw)
                if match:
                    values[key] = _extract_yaml_scalar(match.group(1))

    def _resolve(value: str, fallback: Path, default_rel: Path) -> Path:
        if not value:
            return fallback
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        with contextlib.suppress(OSError):
            is_repo_default = path in {
                (ROOT / "data" / default_rel).resolve(),
                (DEFAULT_DATA_DIR / default_rel).resolve(),
            }
            is_custom_data = data_path.resolve() != DEFAULT_DATA_DIR.resolve()
            if is_repo_default and is_custom_data:
                return fallback
        return path

    return (
        _resolve(values.get("tts_runtime_dir", ""), default_tts, Path("tts_runtime")),
        _resolve(values.get("stt_models_dir", ""), default_stt, Path("models") / "stt"),
    )


TTS_TIER_MODES: tuple[str, ...] = ("low", "medium", "high", "xhigh")


def load_tts_engine_mode(data_dir: str | Path) -> str:
    """Read ``audio.tts_tier`` from config.yaml safely (stdlib fallback, default low)."""
    config_path = Path(data_dir) / "config.yaml"
    if not config_path.is_file():
        return "low"
    with contextlib.suppress(Exception):
        raw = config_path.read_text(encoding="utf-8", errors="replace")
        in_audio = False
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            if indent == 0:
                in_audio = stripped.startswith("audio:")
                continue
            if in_audio:
                match = re.match(r"^\s+tts_tier\s*:\s*(.+?)\s*$", line)
                if match:
                    val = _extract_yaml_scalar(match.group(1)).strip().lower()
                    if val in TTS_TIER_MODES:
                        return val
    return "low"


def set_tts_engine_mode(data_dir: str | Path, mode: str) -> dict[str, Any]:
    """Update ``audio.tts_tier`` cleanly via AssetRepository without losing other settings."""
    normalized = str(mode or "").strip().lower()
    if normalized not in TTS_TIER_MODES:
        raise ValueError(f"不支持的语音档位：{mode!r}（可选：{', '.join(TTS_TIER_MODES)}）")
    if IS_PACKAGED:
        _prefer_bundled_openvts_wheel()
    else:
        ensure_src_on_path()
    data_path = Path(data_dir)
    from openvts_live.storage.repository import AssetRepository

    repo = AssetRepository(data_path)
    config = repo.load_config()
    previous = str(getattr(config.audio, "tts_tier", "low") or "low")
    config.audio.tts_tier = normalized  # type: ignore[assignment]
    saved_path = repo.save_config(config)
    return {
        "status": "ok",
        "tts_tier": normalized,
        "tts_engine": normalized,
        "previous_tts_tier": previous,
        "config_path": str(saved_path),
    }


def build_zipvoice_status(data_dir: str | Path) -> dict[str, Any]:
    """Build read-only status for the low-tier OpenVoice V2 + MeloTTS runtime."""
    tts_runtime_dir, _ = resolve_model_dirs(data_dir)
    tts_tier = load_tts_engine_mode(data_dir)
    try:
        downloader = _load_storage_module("model_downloader")
        status = dict(downloader.voicelab_runtime_status(tts_runtime_dir))
    except Exception as exc:
        return {
            "status": "unavailable",
            "ready": False,
            "runtime_dir": str(tts_runtime_dir),
            "summary_zh": "低档语音引擎状态暂不可用",
            "license_notice": (
                "OpenVoice V2 pretrained weights (myshell-ai/OpenVoiceV2) may carry "
                "non-commercial restrictions."
            ),
            "download_bytes": 0,
            "zipvoice_download_mb": 0,
            "tts_tier": tts_tier,
            "tts_engine": tts_tier,
            "error": redact_sensitive_text(str(exc), data_dir=data_dir),
        }
    status["status"] = "ok"
    status["download_bytes"] = 0
    status["zipvoice_download_mb"] = 0
    status["tts_tier"] = tts_tier
    status["tts_engine"] = tts_tier
    return status


def build_hardware_probe(data_dir: str | Path) -> dict[str, Any]:
    """Probe 64-bit GPU VRAM, CPU cores, RAM, tier recommendation, and runtime status."""
    hw_mod = _load_storage_module("hardware")
    report = dict(hw_mod.probe_hardware())
    zv_status = build_zipvoice_status(data_dir)
    report["zipvoice_status"] = zv_status
    report["tts_tier"] = zv_status.get("tts_tier", "low")
    report["tts_engine"] = zv_status.get("tts_engine", "low")
    report["zipvoice_download_mb"] = 0
    report["data_dir"] = str(Path(data_dir))
    return report


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        if ".downloads" in item.parts:
            continue
        with contextlib.suppress(OSError):
            total += item.stat().st_size
    return total


def normalize_model_bundle_selection(raw: str | None) -> tuple[list[str], str]:
    """Map --bundles values to (bundle ids, model_downloader only selector)."""
    if not raw or not str(raw).strip():
        return list(MODEL_BUNDLE_IDS), "all"
    items = [part.strip().lower() for part in str(raw).split(",") if part.strip()]
    allowed = set(MODEL_BUNDLE_IDS) | {"all", "both", "stt"}
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise ValueError(f"不支持的语音模型：{', '.join(invalid)}")
    if "all" in items or "both" in items:
        return list(MODEL_BUNDLE_IDS), "all"
    if "stt" in items:
        return ["sensevoice", "silero_vad"], "stt"
    selected = [bundle_id for bundle_id in MODEL_BUNDLE_IDS if bundle_id in items]
    if not selected:
        return list(MODEL_BUNDLE_IDS), "all"
    if set(selected) <= {"sensevoice", "silero_vad"}:
        return selected, "stt"
    return selected, "all"


def _mirror_mode_label(mode: str | None) -> str:
    normalized = _normalize_mirror_mode(mode)
    return {"auto": "自动选择最快源", "cn": "国内镜像优先", "global": "官方直连优先"}.get(
        normalized, normalized
    )


def build_model_status(data_dir: str | Path, *, mirror_mode: str | None = None) -> dict[str, Any]:
    """Build the read-only voice model status report."""
    downloader = _load_storage_module("model_downloader")
    tts_dir, stt_dir = resolve_model_dirs(data_dir)
    readiness = downloader.get_voice_model_readiness(tts_dir, stt_dir)
    ready_map = {
        "sensevoice": bool(readiness.get("stt_ready")),
        "silero_vad": bool(readiness.get("vad_ready")),
    }
    bundles: list[dict[str, Any]] = []
    missing_download_bytes = 0
    for bundle_id in MODEL_BUNDLE_IDS:
        bundle = downloader.BUNDLES_BY_ID.get(bundle_id)
        if bundle is None:
            continue
        ready = ready_map.get(bundle_id, False)
        size = int(bundle.archive_size or 0)
        if not ready:
            missing_download_bytes += size
        bundles.append(
            {
                "id": bundle_id,
                "label_zh": bundle.label_zh,
                "kind": bundle.kind,
                "target": bundle.target,
                "ready": ready,
                "status_zh": "已就绪" if ready else "未下载",
                "download_bytes": size,
            }
        )
    tts_bytes = _dir_size_bytes(tts_dir)
    stt_bytes = _dir_size_bytes(stt_dir)
    if mirror_mode is not None and str(mirror_mode).strip():
        resolved_mode = _normalize_mirror_mode(mirror_mode)
    else:
        pref_mode = load_launcher_prefs(data_dir).get("mirror_mode")
        resolved_mode = _normalize_mirror_mode(os.environ.get("OPENVTS_MIRROR_MODE") or pref_mode)
    return {
        "status": "ok",
        "mirror_mode": resolved_mode,
        "mirror_label": _mirror_mode_label(resolved_mode),
        "data_dir": str(Path(data_dir)),
        "tts_dir": str(tts_dir),
        "stt_dir": str(stt_dir),
        "tts_ready": bool(readiness.get("tts_ready")),
        "stt_ready": bool(readiness.get("stt_ready")),
        "vad_ready": bool(readiness.get("vad_ready")),
        "all_ready": bool(readiness.get("all_ready")),
        "missing_bundles": list(readiness.get("missing_bundles") or []),
        "summary_zh": readiness.get("summary_zh", ""),
        "tts_status_zh": readiness.get("tts_status_zh", "未下载"),
        "stt_status_zh": readiness.get("stt_status_zh", "未下载"),
        "bundles": bundles,
        "tts_installed_bytes": tts_bytes,
        "stt_installed_bytes": stt_bytes,
        "installed_bytes": tts_bytes + stt_bytes,
        "missing_download_bytes": missing_download_bytes,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "layout": "packaged" if IS_PACKAGED else "source",
    }


def _run_download_models(
    data_dir: Path,
    *,
    bundles_raw: str | None = None,
    json_progress: bool = False,
    mirror_mode: str | None = None,
) -> int:
    try:
        _selected, only = normalize_model_bundle_selection(bundles_raw)
    except ValueError as exc:
        if json_progress:
            _print_json_line({"type": "error", "message": str(exc)})
        else:
            safe_print(str(exc), stream="stderr")
        return 2
    resolved_mode = _normalize_mirror_mode(mirror_mode or os.environ.get("OPENVTS_MIRROR_MODE"))
    tts_dir, stt_dir = resolve_model_dirs(data_dir)
    last_line = {"text": ""}

    def _emit_human(message: str) -> None:
        if not message or message == last_line["text"]:
            return
        last_line["text"] = message
        safe_print(message)

    def _progress(bundle_id: str, label_zh: str, done: int, total: int, stage: str) -> None:
        if json_progress:
            percent = round(min(100.0, done * 100.0 / total), 2) if total > 0 else 0.0
            _print_json_line(
                {
                    "type": "progress",
                    "bundle": bundle_id,
                    "label": label_zh,
                    "stage": stage,
                    "done": int(done),
                    "total": int(total),
                    "percent": percent,
                    "mirror_mode": resolved_mode,
                }
            )
            return
        if stage == "downloading":
            if total > 0:
                pct = int(min(100, max(0, done * 100 // total)))
                _emit_human(
                    f"正在下载{label_zh}… {pct}% ({done / 1048576:.0f} / {total / 1048576:.0f} MB)"
                )
            else:
                _emit_human(f"正在下载{label_zh}… 已下载 {done / 1048576:.0f} MB")
        elif stage == "extracting":
            _emit_human(f"正在解压{label_zh}…")
        elif stage == "verifying":
            _emit_human(f"正在检查{label_zh}…")
        elif stage == "installing":
            _emit_human(f"正在启用{label_zh}…")
        elif stage == "done":
            _emit_human(f"{label_zh}已就绪")

    started = {
        "type": "status",
        "stage": "starting",
        "message": f"正在准备下载语音模型（{_mirror_mode_label(resolved_mode)}）...",
        "mirror_mode": resolved_mode,
    }
    if json_progress:
        _print_json_line(started)
    else:
        safe_print(started["message"])
    try:
        downloader = _load_storage_module("model_downloader")
        report = downloader.download_missing_voice_models(
            tts_dir=tts_dir,
            stt_dir=stt_dir,
            only=only,
            mirror_mode=resolved_mode,
            progress_callback=_progress,
        )
    except Exception as exc:
        message = redact_sensitive_text(str(exc), data_dir=data_dir)
        if json_progress:
            _print_json_line({"type": "error", "message": message})
        else:
            safe_print(f"语音模型下载失败：{message}", stream="stderr")
        return 1
    if json_progress:
        _print_json_line(
            {
                "type": "done",
                "success": bool(report.get("success")),
                "cancelled": bool(report.get("cancelled")),
                "downloaded": list(report.get("downloaded") or []),
                "skipped": list(report.get("skipped") or []),
                "failed": list(report.get("failed") or []),
                "readiness": report.get("readiness") or {},
                "message": report.get("message_zh", ""),
                "mirror_mode": resolved_mode,
            }
        )
    else:
        safe_print(str(report.get("message_zh") or ""))
        readiness = report.get("readiness") or {}
        safe_print(
            f"说话声音：{readiness.get('tts_status_zh', '未下载')}；"
            f"听音识别：{readiness.get('stt_status_zh', '未下载')}"
        )
    return 0 if report.get("success") else 1


def _run_check_update(data_dir: Path, *, update_url: str | None = None) -> int:
    try:
        updater = _load_storage_module("updater")
    except Exception as exc:
        message = redact_sensitive_text(str(exc), data_dir=data_dir)
        _print_json_line(
            {
                "status": "error",
                "update_available": False,
                "current_version": current_app_version(),
                "latest_version": None,
                "message": f"更新组件不可用：{message}",
            }
        )
        return 1
    current = current_app_version()
    mode = os.environ.get("OPENVTS_MIRROR_MODE") or "auto"
    try:
        report = updater.check_for_update(current, mode=mode, update_url=update_url)
    except Exception as exc:
        report = {
            "status": "error",
            "update_available": False,
            "current_version": current,
            "latest_version": None,
            "message": redact_sensitive_text(str(exc), data_dir=data_dir),
        }
    report.setdefault("current_version", current)
    report["app_version"] = current
    report["layout"] = "packaged" if IS_PACKAGED else "source"
    _print_json_line(report)
    return (
        0
        if report.get("status")
        in {"up_to_date", "update_available", "offline", "unavailable", "rate_limited"}
        else 1
    )


def _run_download_update(
    data_dir: Path,
    *,
    update_url: str | None = None,
    json_progress: bool = False,
    dest_dir: str | None = None,
) -> int:
    def _emit(payload: dict[str, Any]) -> None:
        if json_progress:
            _print_json_line(payload)
        else:
            message = payload.get("message") or payload.get("path") or ""
            if message:
                safe_print(str(message))

    try:
        updater = _load_storage_module("updater")
    except Exception as exc:
        _emit({"type": "error", "message": f"更新组件不可用：{redact_sensitive_text(str(exc))}"})
        return 1
    current = current_app_version()
    mode = os.environ.get("OPENVTS_MIRROR_MODE") or "auto"
    _emit({"type": "status", "stage": "checking", "message": "正在检查最新版本..."})
    info = updater.check_for_update(current, mode=mode, update_url=update_url)
    asset = info.get("asset")
    if not info.get("update_available") or not isinstance(asset, dict):
        message = str(info.get("message") or "当前没有可用更新。")
        _emit(
            {
                "type": "done",
                "success": False,
                "status": info.get("status"),
                "version": info.get("latest_version"),
                "message": message,
            }
        )
        return 0 if info.get("status") in {"up_to_date", "unavailable"} else 1

    out_dir = Path(dest_dir).expanduser() if dest_dir else (data_dir / "runtime" / "updates")
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    last_percent = [-1]

    def _on_progress(done: int, total: int) -> None:
        percent = round(min(100.0, done * 100.0 / total), 2) if total > 0 else 0.0
        if json_progress:
            _print_json_line(
                {
                    "type": "progress",
                    "stage": "downloading",
                    "done": int(done),
                    "total": int(total),
                    "percent": percent,
                    "version": info.get("latest_version"),
                    "filename": asset.get("name"),
                }
            )
            return
        if int(percent) != last_percent[0]:
            last_percent[0] = int(percent)
            if total > 0:
                safe_print(
                    f"正在下载更新 {info.get('latest_version')}… {int(percent)}% "
                    f"({done / 1048576:.1f} / {total / 1048576:.1f} MB)"
                )
            else:
                safe_print(f"正在下载更新… {done / 1048576:.1f} MB")

    try:
        result = updater.download_update(asset, out_dir, mode=mode, progress_callback=_on_progress)
    except Exception as exc:
        message = redact_sensitive_text(str(exc), data_dir=data_dir)
        _emit({"type": "error", "message": message})
        return 1
    _emit(
        {
            "type": "done",
            "success": True,
            "status": "downloaded",
            "path": result["path"],
            "filename": result["filename"],
            "bytes": result["bytes"],
            "sha256": result["sha256"],
            "version": info.get("latest_version"),
            "verified_sha256": bool(result.get("verified_sha256")),
            "message": f"更新包已下载：{result['filename']}",
        }
    )
    return 0


# ---------------------------------------------------------------------------
# Secret redaction, logging and popups
# ---------------------------------------------------------------------------


_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|apikey|(?:^|_)key(?:$|_)|token|secret|password|passwd|cookie|auth|credential)"
)
_REDACT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?i)(https?://)[^:/@\s]+:[^@\s]+@", r"\1***@"),
    (r"(?i)(https?://[^\s\"'<>?#]+)\?[^\s\"'<>]*", r"\1"),
    (r"(?i)(Bearer\s+)[A-Za-z0-9._~+/\-=]{6,}", r"\1***"),
    (r"sk-[A-Za-z0-9_\-]{6,}", "***"),
    (
        r"(?i)((?:api[_-]?key|apikey|token|secret|password|passwd|authorization|cookie)"
        r"\s*[:=]\s*)([\"'])(.*?)\2",
        r"\1\2***\2",
    ),
    (
        r"(?i)((?:api[_-]?key|apikey|token|secret|password|passwd|authorization|cookie)"
        r"\s*[:=]\s*)([^\s\"',;}{]+)",
        r"\1***",
    ),
    (
        r"(?i)([?&](?:key|api_key|apikey|token|access_token|auth|secret|sig|signature|"
        r"sessdata|password)=)([^&\s]+)",
        r"\1***",
    ),
)
_NON_SECRET_VALUES = {"true", "false", "none", "null", "~", "yes", "no", "[]", "{}"}


def _collect_env_secrets() -> set[str]:
    secrets: set[str] = set()
    for key, value in os.environ.items():
        if not value or len(value) < 4 or value.strip().lower() in _NON_SECRET_VALUES:
            continue
        if _SENSITIVE_KEY_RE.search(key):
            secrets.add(value)
    return secrets


def _collect_config_secrets(config_path: Path | None) -> set[str]:
    secrets: set[str] = set()
    if config_path is None or not config_path.is_file():
        return secrets
    try:
        raw = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return secrets
    for line in raw.splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*:\s*(.+?)\s*$", line)
        if not match or not _SENSITIVE_KEY_RE.search(match.group(1)):
            continue
        value = _extract_yaml_scalar(match.group(2))
        if len(value) >= 4 and value.lower() not in _NON_SECRET_VALUES:
            secrets.add(value)
    return secrets


def _extract_yaml_scalar(raw_value: str) -> str:
    value = raw_value.strip()
    if not value or value.startswith("#"):
        return ""
    if value[0] in {"'", '"'}:
        quote = value[0]
        end = value.find(quote, 1)
        return value[1:end] if end != -1 else value[1:]
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def redact_sensitive_text(text: str, *, data_dir: str | Path | None = None) -> str:
    """Redact env/config secrets and common token patterns from logs and dialogs."""
    if not text:
        return text
    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    secrets = _collect_env_secrets() | _collect_config_secrets(base_dir / "config.yaml")
    redacted = str(text)
    for secret in sorted(secrets, key=len, reverse=True):
        redacted = redacted.replace(secret, "***")
    for pattern, replacement in _REDACT_PATTERNS:
        redacted = re.sub(pattern, replacement, redacted)
    return redacted


def log_launch_failure(
    message: str,
    *,
    data_dir: str | Path | None = None,
    exc_info: str | None = None,
    context: str = "startup error",
) -> Path:
    """Append a redacted failure entry to ``<data_dir>/logs/launch.log`` (never root)."""
    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    logs_dir = base_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "launch.log"
    safe_message = redact_sensitive_text(message, data_dir=base_dir)
    safe_trace = redact_sensitive_text(exc_info, data_dir=base_dir) if exc_info else ""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    entry = f"[{timestamp}] [version={current_app_version()}] {context}: {safe_message}"
    if safe_trace:
        entry += "\n" + safe_trace.rstrip()
    _rotate_launch_log(log_path, len(entry.encode("utf-8")) + 1)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(entry + "\n")
    return log_path


def _rotate_launch_log(path: Path, incoming_bytes: int) -> None:
    """Bound launch.log growth (1 MiB active + two backups) before appending."""
    try:
        if not path.is_file():
            return
        if path.stat().st_size + max(0, int(incoming_bytes)) <= 1024 * 1024:
            return
        for index in range(2, 0, -1):
            source = path if index == 1 else path.with_name(f"{path.name}.{index - 1}")
            destination = path.with_name(f"{path.name}.{index}")
            if not source.exists():
                continue
            with contextlib.suppress(OSError):
                if destination.exists():
                    destination.unlink()
                os.replace(source, destination)
    except OSError:
        pass


def format_error_body(cause: str, log_display: str = LOG_DISPLAY_PATH) -> str:
    clean = " ".join(str(cause).split()) or "未知错误"
    if len(clean) > 240:
        clean = clean[:237] + "..."
    return f"软件未能正常启动，请查看日志：{log_display}\n\n原因：{clean}"


def show_error_popup(body: str, title: str = POPUP_TITLE_ERROR) -> None:
    signal_hide_splash()
    if os.name == "nt":
        result = _win32_message_box(body, title, MB_OK | MB_ICONERROR | MB_SETFOREGROUND)
        if result is not None:
            return
    safe_print(f"{title}: {body}", stream="stderr")


def _handle_failure(
    exc: BaseException,
    *,
    data_dir: Path,
    windowless: bool,
    show_popup: bool = True,
) -> int:
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    cause = redact_sensitive_text(str(exc) or exc.__class__.__name__, data_dir=data_dir)
    log_path = data_dir / "logs" / "launch.log"
    log_error = ""
    try:
        log_launch_failure(cause, data_dir=data_dir, exc_info=trace)
    except Exception as log_exc:
        log_error = (
            redact_sensitive_text(str(log_exc), data_dir=data_dir)
            or log_exc.__class__.__name__
        )
    if show_popup and windowless:
        if log_error:
            show_error_popup(f"软件未能正常启动。\n\n原因：{cause}\n\n日志无法写入：{log_path}\n错误：{log_error}")
        else:
            show_error_popup(format_error_body(cause))
    else:
        safe_print(f"OpenVTS-Live 启动失败：{cause}", stream="stderr")
        if log_error:
            safe_print(f"日志无法写入：{log_path}（{log_error}）", stream="stderr")
        else:
            safe_print(f"日志：{log_path}", stream="stderr")
    return 1


# ---------------------------------------------------------------------------
# Data initialization, check mode and GUI launch
# ---------------------------------------------------------------------------


DATA_SUBDIRS: tuple[str, ...] = (
    "logs",
    "runtime",
    "short_term",
    "vaults",
    "voices",
    "personas",
    "voicepacks",
    "models",
    "tts_runtime",
    "models/stt",
)


def resolve_data_dir(raw: str | None = None) -> Path:
    if not raw:
        return DEFAULT_DATA_DIR
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def ensure_data_layout(
    data_dir: str | Path,
    *,
    provider: str = "deepseek",
    vts_profile: str = "ios",
) -> dict[str, Any]:
    """Ensure data subdirectories and a default config.yaml without overwriting existing ones."""
    data_path = Path(data_dir)
    cfg_path = data_path / "config.yaml"
    if not cfg_path.exists():
        with contextlib.suppress(Exception):
            migration_module = _load_storage_module("storage_migration")
            migration_module.adopt_legacy_config_if_fresh(data_path, app_root=ROOT)
    for rel in DATA_SUBDIRS:
        (data_path / rel).mkdir(parents=True, exist_ok=True)
    try:
        prepare_storage_layout(data_path, purpose="准备数据目录")
    except LaunchError:
        raise
    created_config = False
    if not cfg_path.exists():
        ensure_src_on_path()
        try:
            from openvts_live.cli import run_init
        except Exception as exc:  # pragma: no cover - depends on installed runtime
            raise LaunchError(f"无法加载初始化模块：{exc}") from exc
        # Always pass the resolved data path; never use the relative "data" shorthand here,
        # because main() runs os.chdir(ROOT) and workspace-wrapper mode keeps data outside ROOT.
        init_arg: str | Path = str(data_path)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = run_init(
                data_dir=init_arg,
                provider=provider,
                vts_profile=vts_profile,
                force=False,
            )
        if rc != 0:
            raise LaunchError(f"初始化本地配置失败（退出码 {rc}）：{cfg_path}")
        created_config = True
    return {
        "data_dir": str(data_path),
        "config_path": str(cfg_path),
        "created_config": created_config,
    }


def _print_json_line(payload: dict[str, Any]) -> None:
    target = sys.stdout
    if target is None:
        return
    try:
        target.write(json.dumps(payload, ensure_ascii=False) + "\n")
        target.flush()
    except UnicodeEncodeError:
        target.write(json.dumps(payload, ensure_ascii=True) + "\n")
        target.flush()


def _runtime_ready() -> bool:
    try:
        return not is_env_maintenance_needed(
            ENV_STAMP_PATH,
            PYPROJECT_PATH,
            REQUIRED_RUNTIME_MODULES,
            RUNTIME_EXTRAS,
        )
    except Exception:
        return False


def _run_check_mode(data_dir: Path) -> int:
    ensure_src_on_path()
    config_path = data_dir / "config.yaml"
    try:
        needed = is_env_maintenance_needed(
            ENV_STAMP_PATH,
            PYPROJECT_PATH,
            REQUIRED_RUNTIME_MODULES,
            RUNTIME_EXTRAS,
        )
        missing = missing_required_modules(REQUIRED_RUNTIME_MODULES)
    except Exception as exc:
        payload = {
            "status": "error",
            "ready": False,
            "error": redact_sensitive_text(str(exc), data_dir=data_dir),
            "config_exists": config_path.is_file(),
            "layout": "packaged" if IS_PACKAGED else "source",
        }
        _print_json_line(payload)
        return 1

    ready = (not needed) and (not missing)
    payload: dict[str, Any] = {
        "status": "ok" if ready else "not_ready",
        "ready": ready,
        "maintenance_needed": needed,
        "missing_modules": missing,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "portable_python": _is_portable_interpreter(),
        "data_dir": str(data_dir),
        "config_path": str(config_path),
        "config_exists": config_path.is_file(),
        "app_root": str(ROOT),
        "layout": "packaged" if IS_PACKAGED else "source",
        "app_version": current_app_version(),
        "storage_root": str(data_dir),
        "storage_temp": str(_storage_paths_for_data_dir(data_dir)["temp_dir"]),
        "storage_cache": str(_storage_paths_for_data_dir(data_dir)["cache_dir"]),
    }
    _print_json_line(payload)
    return 0 if ready else 1


def launch_gui(
    data_dir: Path,
    *,
    connect_vts: bool = True,
    vts_profile: str | None = None,
    smoke_exit_ms: int | None = None,
) -> int:
    """Launch the Fluent desktop GUI; ``smoke_exit_ms`` is a test-only auto-close hook."""
    ensure_src_on_path()
    with contextlib.suppress(Exception):
        from openvts_live.logging_setup import install_runtime_crash_diagnostics

        install_runtime_crash_diagnostics(data_dir / "logs")
    if smoke_exit_ms and smoke_exit_ms > 0:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([sys.argv[0] if sys.argv else "OpenVTS-Live"])
        QTimer.singleShot(int(smoke_exit_ms), app.quit)
    from openvts_live.ui import launch_desktop_app

    return int(
        launch_desktop_app(
            data_dir=data_dir,
            connect_vts=connect_vts,
            vts_profile=vts_profile,
        )
    )


def _run_shutdown_instance(data_dir: Path) -> int:
    """Terminate the verified OpenVTS-Live instance recorded in this data directory.

    Used by the Windows installer/uninstaller before replacing or removing files. Only a
    process matching the lock record's PID, executable path, creation time and cmdline is
    ever terminated (see is_openvts_instance / terminate_instance).
    """
    lock_path = data_dir / INSTANCE_LOCK_REL
    record = read_instance_record(lock_path)
    if record is None:
        _print_json_line({"status": "ok", "terminated": False, "reason": "not_running"})
        return 0
    if not is_openvts_instance(record):
        _print_json_line({"status": "ok", "terminated": False, "reason": "stale_or_mismatch"})
        return 0
    try:
        pid = int(record.get("pid"))
    except (TypeError, ValueError):
        _print_json_line({"status": "ok", "terminated": False, "reason": "invalid_record"})
        return 0
    terminated = terminate_instance(pid, expected_record=record)
    if terminated:
        cleanup_instance_lock(lock_path, owner_pid=pid)
        _print_json_line({"status": "ok", "terminated": True, "pid": pid})
        return 0
    _print_json_line({"status": "error", "terminated": False, "pid": pid})
    return 1


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch_app.py",
        description="OpenVTS-Live portable launcher and runtime auto-maintainer",
    )
    parser.add_argument(
        "--probe-ready",
        action="store_true",
        help="Exit 0 silently when the portable runtime is ready, otherwise exit 1",
    )
    parser.add_argument(
        "--maintain",
        action="store_true",
        help="Install/repair runtime dependencies using the mirror fallback chain",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print a read-only JSON readiness status without opening the UI",
    )
    parser.add_argument(
        "--model-status",
        action="store_true",
        help="Print a read-only JSON report of installed voice models",
    )
    parser.add_argument(
        "--hardware-probe",
        action="store_true",
        help="Print a read-only JSON report of 64-bit GPU VRAM, CPU, RAM, and voice-tier hint",
    )
    parser.add_argument(
        "--zipvoice-status",
        action="store_true",
        help="Print a read-only JSON report of the OpenVoice V2 + MeloTTS low-tier runtime",
    )
    parser.add_argument(
        "--set-tts-engine",
        choices=("low", "medium", "high", "xhigh"),
        default=None,
        help="Persist audio.tts_tier in config.yaml (low, medium, high, or xhigh)",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download missing voice models with automatic mirror switching",
    )
    parser.add_argument(
        "--bundles",
        default=None,
        help="Comma-separated STT/VAD model bundles: sensevoice,silero_vad",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        help="Emit JSONL progress events to stdout",
    )
    parser.add_argument(
        "--check-update",
        action="store_true",
        help="Print a read-only JSON report about the latest application release",
    )
    parser.add_argument(
        "--download-update",
        action="store_true",
        help="Download the latest update package with mirror fallback and SHA-256 verification",
    )
    parser.add_argument(
        "--update-url",
        default=None,
        help="Override the update metadata URL (https only)",
    )
    parser.add_argument(
        "--download-dest",
        default=None,
        help="Destination directory for downloaded update packages",
    )
    parser.add_argument(
        "--mirror-mode",
        choices=("auto", "cn", "global"),
        default=None,
        help="Download mirror mode: auto / cn / global",
    )
    parser.add_argument(
        "--set-prefs",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Persist launcher preferences (mirror_mode, skip_model_prompt)",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip the voice model prompt (consumed by the native launcher)",
    )
    parser.add_argument(
        "--no-vts",
        action="store_true",
        help="Launch without connecting to VTube Studio",
    )
    parser.add_argument(
        "--console",
        action="store_true",
        help="Stay attached to the console and use the [y/N] restart prompt",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Do not run automatic dependency maintenance",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Close an already running instance without prompting",
    )
    parser.add_argument(
        "--abort-if-running",
        action="store_true",
        help="Exit 0 immediately when another instance is already running",
    )
    parser.add_argument(
        "--shutdown-instance",
        action="store_true",
        help="Terminate the verified OpenVTS-Live instance recorded in data/runtime/instance.json",
    )
    parser.add_argument(
        "--migrate-storage",
        action="store_true",
        help="Safely migrate recognised legacy models/caches into the install data directory",
    )
    parser.add_argument(
        "--storage-report",
        action="store_true",
        help="Print a read-only JSON report of managed storage locations and usage",
    )
    parser.add_argument(
        "--cleanup-storage",
        action="store_true",
        help="Safely clean app-owned temp/cache/update leftovers without touching user data",
    )
    parser.add_argument(
        "--cleanup-install-caches",
        action="store_true",
        help="Clean app-owned temp and package caches after a successful installation",
    )
    parser.add_argument(
        "--uninstall-clean-downloads",
        action="store_true",
        help="Uninstaller-only cleanup of app-downloaded models and caches",
    )
    parser.add_argument(
        "--migration-blocker",
        action="store_true",
        help="Read-only JSON check for unresolved external legacy config paths",
    )
    parser.add_argument("--data-dir", default=None, help="Local data directory (default: ./data)")
    parser.add_argument(
        "--vts-profile",
        choices=("ios", "vbridger"),
        default=None,
        help="Override VTS tracking profile",
    )
    parser.add_argument("--smoke-exit-ms", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def _maintain_hint_command() -> str:
    if IS_PACKAGED:
        return r"runtime\python\python.exe runtime\app\launch_app.py --maintain"
    if WORKSPACE_DIR is not None:
        return (
            f"{WORKSPACE_DIR.name}\\python_embeded\\python.exe "
            f"{ROOT.name}\\scripts\\launch_app.py --maintain"
        )
    return r"python_embeded\python.exe scripts\launch_app.py --maintain"


_INHERITED_SYSTEM_TEMP: str | None = None


def _run_storage_migration(
    data_dir: str | Path,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    module = _load_storage_module("storage_migration")
    return dict(
        module.migrate_storage(
            data_dir,
            app_root=ROOT,
            progress=progress,
            legacy_system_temp=_INHERITED_SYSTEM_TEMP,
        )
    )


def _run_uninstall_clean_downloads(data_dir: str | Path) -> int:
    """Uninstaller entry point: clean app-downloaded models/caches only."""
    try:
        module = _load_storage_module("storage_migration")
        report = module.cleanup_uninstall_downloads(data_dir, app_root=ROOT)
    except Exception as exc:
        safe_print(redact_sensitive_text(f"清理已下载模型和缓存失败：{exc}", data_dir=data_dir))
        return 1
    message = str(report.get("message_zh") or "").strip()
    if message:
        safe_print(message)
    status = str(report.get("status", ""))
    if status == "partial" or report.get("errors"):
        return 1
    if status == "skipped":
        return 2
    if int(report.get("removed_files", 0)) == 0:
        return 3
    return 0


def _sync_storage_migration(
    data_dir: str | Path,
    *,
    emit: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Run legacy migration in CLI-console paths; never abort on non-fatal skips."""
    try:
        report = _run_storage_migration(data_dir)
    except Exception as exc:
        if emit is not None:
            detail = redact_sensitive_text(str(exc), data_dir=data_dir)
            with contextlib.suppress(Exception):
                log_launch_failure(detail, data_dir=data_dir, context="storage-migration")
            emit(f"检查旧版存储资源失败（已跳过）：{detail}")
        return None
    message = str(report.get("message_zh") or "").strip()
    if emit is not None and message and report.get("status") not in {"noop", "busy"}:
        emit(message)
    return report


def _migration_blocker_info(data_dir: str | Path) -> tuple[bool, str, list[dict[str, Any]]]:
    try:
        module = _load_storage_module("storage_migration")
        blockers = list(module.migration_blockers(data_dir, app_root=ROOT) or [])
        message = str(module.migration_block_message(data_dir, app_root=ROOT) or "")
    except Exception:
        return False, "", []
    return bool(blockers), message, blockers


def _dispatch_main(args: argparse.Namespace, data_dir: Path, windowless: bool) -> int:
    mirror_mode = resolve_effective_mirror_mode(args.mirror_mode, data_dir)

    if args.migrate_storage:
        try:
            report = _run_storage_migration(data_dir, progress=None)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return (
            0
            if report.get("status") in {"ok", "noop"} and not report.get("blockers")
            else 1
        )

    if args.migration_blocker:
        blocked, message, blockers = _migration_blocker_info(data_dir)
        _print_json_line(
            {
                "status": "blocked" if blocked else "ok",
                "blocked": blocked,
                "message": message,
                "blockers": blockers,
            }
        )
        return 1 if blocked else 0

    if args.storage_report:
        try:
            policy = _load_storage_module("storage_policy")
            report = policy.storage_overview(data_dir, app_root=ROOT)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.cleanup_install_caches:
        try:
            policy = _load_storage_module("storage_policy")
            report = policy.cleanup_install_artifacts(data_dir, app_root=ROOT)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.cleanup_storage:
        try:
            policy = _load_storage_module("storage_policy")
            report = policy.cleanup_storage(data_dir, app_root=ROOT)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0 if not report.get("errors") else 1

    if args.set_prefs:
        try:
            updates = parse_pref_updates(args.set_prefs)
            prefs = save_launcher_prefs(data_dir, updates)
        except (ValueError, OSError) as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 2
        if "mirror_mode" in updates:
            os.environ["OPENVTS_MIRROR_MODE"] = str(prefs.get("mirror_mode") or "auto")
        _print_json_line(
            {"status": "ok", "prefs": prefs, "path": str(launcher_prefs_path(data_dir))}
        )
        return 0

    if args.shutdown_instance:
        return _run_shutdown_instance(data_dir)

    if args.hardware_probe:
        _prefer_bundled_openvts_wheel()
        try:
            report = build_hardware_probe(data_dir)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.zipvoice_status:
        _prefer_bundled_openvts_wheel()
        try:
            report = build_zipvoice_status(data_dir)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.set_tts_engine:
        _prefer_bundled_openvts_wheel()
        try:
            report = set_tts_engine_mode(data_dir, args.set_tts_engine)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.model_status:
        try:
            report = build_model_status(data_dir, mirror_mode=mirror_mode)
        except Exception as exc:
            _print_json_line(
                {
                    "status": "error",
                    "message": redact_sensitive_text(str(exc), data_dir=data_dir),
                }
            )
            return 1
        _print_json_line(report)
        return 0

    if args.check_update:
        return _run_check_update(data_dir, update_url=args.update_url)

    if args.download_update:
        _sync_storage_migration(
            data_dir,
            emit=None if args.json_progress else (lambda m: safe_print(m)),
        )
        blocked, block_message, _blockers = _migration_blocker_info(data_dir)
        if blocked:
            if args.json_progress:
                _print_json_line({"type": "error", "message": block_message})
            else:
                safe_print(block_message, stream="stderr")
            return 1
        return _run_download_update(
            data_dir,
            update_url=args.update_url,
            json_progress=bool(args.json_progress),
            dest_dir=args.download_dest,
        )

    if args.download_models:
        _sync_storage_migration(
            data_dir,
            emit=None if args.json_progress else (lambda m: safe_print(m)),
        )
        blocked, block_message, _blockers = _migration_blocker_info(data_dir)
        if blocked:
            if args.json_progress:
                _print_json_line({"type": "error", "message": block_message})
            else:
                safe_print(block_message, stream="stderr")
            return 1
        return _run_download_models(
            data_dir,
            bundles_raw=args.bundles,
            json_progress=bool(args.json_progress),
            mirror_mode=mirror_mode,
        )

    if args.probe_ready:
        return 0 if _runtime_ready() else 1

    if args.maintain:
        if not _is_portable_interpreter():
            safe_print(f"请使用便携版 Python 运行维护：{_maintain_hint_command()}", stream="stderr")
            return 2
        _sync_storage_migration(data_dir, emit=lambda m: safe_print(m))
        blocked, block_message, _blockers = _migration_blocker_info(data_dir)
        if blocked:
            safe_print(block_message, stream="stderr")
            return 1
        try:
            return maintain_runtime(data_dir=data_dir)
        except Exception as exc:
            return _handle_failure(
                exc,
                data_dir=data_dir,
                windowless=windowless,
                show_popup=False,
            )

    if args.check:
        return _run_check_mode(data_dir)

    lock_path = data_dir / INSTANCE_LOCK_REL
    try:
        interactive = "gui" if windowless else "console"
        should_continue, _status, _existing_pid = acquire_instance_lock(
            lock_path,
            replace_existing=bool(args.replace_existing),
            abort_if_running=bool(args.abort_if_running),
            interactive=interactive,
            emit=lambda message: safe_print(message),
        )
        if not should_continue:
            return 0
        atexit.register(cleanup_instance_lock, lock_path)
        try:
            need_restore = IS_PACKAGED and _is_portable_interpreter()
            maintenance_policy: Any | None = None
            maintenance_token: str | None = None

            def _ensure_startup_maintenance_lock(info: str) -> None:
                nonlocal maintenance_policy, maintenance_token
                if maintenance_token is not None:
                    return
                try:
                    maintenance_policy = _load_storage_policy_for_startup_lock()
                    maintenance_token = maintenance_policy.acquire_operation_lock(
                        data_dir, "dependency_maintain", info=info
                    )
                except Exception as exc:
                    raise LaunchError(f"无法启动运行环境维护：{exc}") from exc

            try:
                if need_restore:
                    _ensure_startup_maintenance_lock("gui_restore")
                    if not ensure_packaged_openvts_package(
                        emit=lambda message: safe_print(message),
                    ):
                        raise LaunchError(
                            "应用组件更新或恢复失败，请尝试运行「修复运行环境」或重新安装。"
                        )
                need_maint = is_env_maintenance_needed(
                    ENV_STAMP_PATH,
                    PYPROJECT_PATH,
                    REQUIRED_RUNTIME_MODULES,
                    RUNTIME_EXTRAS,
                )
                if need_maint and args.no_install:
                    raise LaunchError(
                        "运行环境尚未就绪，且已指定 --no-install（已跳过自动维护）。"
                    )
                if need_maint and not _is_portable_interpreter():
                    raise LaunchError(
                        "自动维护仅允许在便携版 Python 中运行。请使用："
                        f"{_maintain_hint_command()}"
                    )
                if need_maint:
                    _ensure_startup_maintenance_lock("gui_startup")
                    safe_print(
                        "检测到运行环境尚未就绪，正在自动维护（首次准备可能需要几分钟，请保持联网）..."
                    )
                    ok, detail = run_pip_install_with_fallback(
                        emit=lambda message: safe_print(message),
                    )
                    if not ok:
                        raise LaunchError(detail)
                    with contextlib.suppress(Exception):
                        maintenance_policy.cleanup_install_artifacts(
                            data_dir, respect_lock=False
                        )
                    safe_print("运行环境已就绪。")
                if (
                    not args.no_install
                    and not args.smoke_exit_ms
                    and _portable_decoder_python_executable()
                ):
                    try:
                        _ensure_startup_maintenance_lock("audio_decoder")
                    except LaunchError as exc:
                        safe_print(f"可选音频解码组件自动补齐已跳过：{exc}")
                    else:
                        _ensure_optional_audio_decoder(data_dir, emit=safe_print)
            finally:
                if maintenance_policy is not None and maintenance_token is not None:
                    with contextlib.suppress(Exception):
                        maintenance_policy.release_operation_lock(data_dir, maintenance_token)
            ensure_data_layout(data_dir)
            return launch_gui(
                data_dir,
                connect_vts=not args.no_vts,
                vts_profile=args.vts_profile,
                smoke_exit_ms=args.smoke_exit_ms or None,
            )
        finally:
            cleanup_instance_lock(lock_path)
            atexit.unregister(cleanup_instance_lock)
    except Exception as exc:
        return _handle_failure(
            exc,
            data_dir=data_dir,
            windowless=windowless,
            show_popup=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    global _INHERITED_SYSTEM_TEMP, _ACTIVE_STORAGE_DATA_DIR
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    ensure_src_on_path()
    os.chdir(ROOT)
    data_dir = resolve_data_dir(args.data_dir)
    windowless = is_windowless()

    if args.uninstall_clean_downloads:
        return _run_uninstall_clean_downloads(data_dir)

    if args.maintain and not _is_portable_interpreter():
        safe_print(f"请使用便携版 Python 运行维护：{_maintain_hint_command()}", stream="stderr")
        return 2

    read_only = bool(
        args.check
        or args.probe_ready
        or args.model_status
        or args.hardware_probe
        or args.zipvoice_status
        or args.check_update
        or args.storage_report
        or args.shutdown_instance
        or args.migration_blocker
    )
    with contextlib.suppress(Exception):
        _INHERITED_SYSTEM_TEMP = tempfile.gettempdir()
    undo: dict[str, str | None] = {}
    previous_active_data_dir = _ACTIVE_STORAGE_DATA_DIR
    try:
        undo = apply_storage_environment(
            data_dir,
            create=not read_only,
            purpose="准备安装目录内的存储空间",
        )
        _ACTIVE_STORAGE_DATA_DIR = data_dir
        if _INHERITED_SYSTEM_TEMP:
            undo.setdefault(
                "OPENVTS_INHERITED_SYSTEM_TEMP",
                os.environ.get("OPENVTS_INHERITED_SYSTEM_TEMP"),
            )
            os.environ["OPENVTS_INHERITED_SYSTEM_TEMP"] = _INHERITED_SYSTEM_TEMP
    except LaunchError as exc:
        cli_storage_command = (
            args.maintain
            or args.migrate_storage
            or args.cleanup_storage
            or args.cleanup_install_caches
        )
        if cli_storage_command:
            safe_print(str(exc), stream="stderr")
            return 1
        if args.storage_report:
            _print_json_line(
                {"status": "error", "message": redact_sensitive_text(str(exc), data_dir=data_dir)}
            )
            return 1
        return _handle_failure(exc, data_dir=data_dir, windowless=windowless, show_popup=True)
    try:
        return _dispatch_main(args, data_dir, windowless)
    finally:
        _ACTIVE_STORAGE_DATA_DIR = previous_active_data_dir
        if undo:
            restore_storage_environment(undo)


if __name__ == "__main__":
    raise SystemExit(main())
