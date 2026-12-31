"""Install-root storage policy, capacity guards, usage reporting and safe cleanup.

All application-controlled writes (logs, temp files, downloads, caches, models and
managed Python environments) stay under the application's data root.  Environment
overrides are applied to the current process and inherited by children only; the
system/user environment is never changed on disk.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MIN_RUNTIME_FREE_BYTES = 512 * 1024 * 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

CACHE_SUBDIRS: tuple[str, ...] = (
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

# Directories under data/ that hold user-facing data and must never be removed by
# any automated cleanup.  Kept here so cleanup tests and the UI share one contract.
USER_DATA_DIRS: tuple[str, ...] = (
    "voices",
    "personas",
    "voicepacks",
    "vaults",
    "short_term",
    "logs",
    "models",
    "tts_runtime",
)

_APP_TEMP_NAME_RE = re.compile(
    r"^(?:openvts-bootstrap-|openvts-web-mock-|ovts-voicelab-|ovts-cosy-|ovts-uv-|ovts-indextts25-)"
    r"[0-9a-fA-F]{32}$|^ovts_indextts25_probe_\d+$"
)
_PARTIAL_SUFFIXES = (".part", ".download", ".part.state.json", ".part.state.json.tmp")


class StorageError(RuntimeError):
    """Base class for user-actionable storage failures."""

    code = "storage_error"


class StorageUnavailableError(StorageError):
    """Target directory is missing, read-only or not writable."""

    code = "storage_unwritable"


class StorageSpaceError(StorageError):
    """Target volume does not have enough free space for the operation."""

    code = "storage_insufficient_space"


class StorageBusyError(StorageError):
    """Another install/download/update/cleanup operation currently holds the lock."""

    code = "storage_busy"


@dataclass(frozen=True)
class StoragePaths:
    install_root: Path
    data_dir: Path
    temp_dir: Path
    cache_dir: Path
    pip_cache_dir: Path
    uv_cache_dir: Path
    uv_python_dir: Path
    uv_tool_dir: Path
    uv_tool_bin_dir: Path
    torch_cache_dir: Path
    xdg_cache_dir: Path
    modelscope_cache_dir: Path
    matplotlib_cache_dir: Path
    numba_cache_dir: Path
    triton_cache_dir: Path
    torchinductor_cache_dir: Path
    python_user_base: Path
    pip_config_file: Path
    tts_runtime_dir: Path
    voice_deps_dir: Path
    hf_home: Path
    hf_hub_cache: Path
    nltk_data_dir: Path
    stt_models_dir: Path
    updates_dir: Path
    logs_dir: Path
    runtime_dir: Path
    state_path: Path
    lock_path: Path


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def format_bytes(value: int | float) -> str:
    """Format a byte count in compact binary units (used in user-facing messages)."""
    amount = max(0.0, float(value))
    if amount >= GIB:
        return f"{amount / GIB:.2f} GB"
    if amount >= MIB:
        return f"{amount / MIB:.1f} MB"
    if amount >= 1024:
        return f"{amount / 1024:.1f} KB"
    return f"{int(amount)} B"


def is_reparse_or_symlink(path: str | Path) -> bool:
    """Return True for symlinks, NTFS junctions and other reparse points."""
    candidate = Path(path)
    try:
        if candidate.is_symlink():
            return True
        st = os.lstat(candidate)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attrs & reparse_flag)


def is_within(path: str | Path, root: str | Path) -> bool:
    """Case-aware containment check without resolving links."""
    try:
        path_abs = os.path.abspath(str(path))
        root_abs = os.path.abspath(str(root))
        path_norm = os.path.normcase(path_abs)
        root_norm = os.path.normcase(root_abs)
        if path_norm == root_norm:
            return True
        return os.path.commonpath([path_norm, root_norm]) == root_norm
    except (OSError, ValueError):
        return False


def find_reparse_ancestor(path: str | Path) -> Path | None:
    """Return the first existing symlink/junction in ``path`` or any ancestor."""
    candidate = Path(os.path.abspath(str(path)))
    chain = list(reversed([candidate, *candidate.parents]))
    for node in chain:
        if is_reparse_or_symlink(node):
            return node
    return None


def assert_no_reparse_ancestors(path: str | Path, *, purpose: str = "写入") -> None:
    """Reject writes when the target or any parent is a symlink/junction."""
    bad = find_reparse_ancestor(path)
    if bad is not None:
        free_text = format_bytes(available_bytes(path))
        raise StorageUnavailableError(
            f"目标位置不可写，无法{purpose}。目标路径包含符号链接或目录联接点：{bad}"
            f"（目标：{Path(path)}）；可用：{free_text}。为防止写入其他磁盘已停止。"
        )


def collect_inherited_hf_roots(env: dict[str, str] | None = None) -> list[str]:
    """Capture HuggingFace cache roots from the pre-confinement environment."""
    source = os.environ if env is None else env
    candidates: list[Path] = []
    existing = str(source.get("OPENVTS_INHERITED_HF_ROOTS", "") or "")
    for raw_item in existing.split(os.pathsep):
        item = raw_item.strip()
        if item:
            candidates.append(Path(item).expanduser())
    for key in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    ):
        raw = str(source.get(key, "") or "").strip()
        if raw:
            path = Path(raw).expanduser()
            candidates.append(path)
            if path.name.lower() != "hub":
                candidates.append(path / "hub")
    for key, suffixes in (
        ("HF_HOME", ("", "hub")),
        ("XDG_CACHE_HOME", ("huggingface", "huggingface/hub")),
    ):
        raw = str(source.get(key, "") or "").strip()
        if not raw:
            continue
        base = Path(raw).expanduser()
        for suffix in suffixes:
            candidates.append(base / suffix if suffix else base)
    home_raw = str(source.get("USERPROFILE", "") or source.get("HOME", "") or "").strip()
    home = Path(home_raw).expanduser() if home_raw else Path.home()
    candidates.extend(
        [home / ".cache" / "huggingface" / "hub", home / ".cache" / "huggingface"]
    )
    results: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            absolute = os.path.abspath(str(candidate))
        except OSError:
            continue
        key = os.path.normcase(absolute)
        if key not in seen:
            seen.add(key)
            results.append(absolute)
    return results


def inherited_hf_roots(
    env: dict[str, str] | None = None,
    *,
    exclude_root: str | Path | None = None,
) -> list[Path]:
    """Return existing read-only candidate shared HuggingFace cache roots."""
    roots: list[Path] = []
    for raw in collect_inherited_hf_roots(env):
        candidate = Path(raw)
        if exclude_root is not None and is_within(candidate, exclude_root):
            continue
        if candidate.is_dir() and not is_reparse_or_symlink(candidate):
            roots.append(candidate)
    return roots


def relative_to_root(path: str | Path, root: str | Path) -> Path | None:
    """Return a normalized relative path when ``path`` is inside ``root``."""
    try:
        return Path(os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(root))))
    except (OSError, ValueError):
        return None


def _packaged_install_root() -> Path | None:
    """Infer the packaged install root from the running interpreter, if any."""
    try:
        exe = Path(sys.executable).resolve()
    except OSError:
        return None
    if exe.parent.name.lower() != "python" or exe.parent.parent.name.lower() != "runtime":
        return None
    if len(exe.parents) < 3:
        return None
    return exe.parents[2]


def infer_install_root(data_dir: str | Path, *, app_root: str | Path | None = None) -> Path:
    """Best-effort install root without trusting stale absolute paths for writes."""
    if app_root is not None and str(app_root).strip():
        return Path(str(app_root).strip()).expanduser().absolute()
    packaged = _packaged_install_root()
    if packaged is not None:
        return packaged
    env_root = os.environ.get("OPENVTS_APP_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().absolute()
    data = Path(data_dir).expanduser().absolute()
    if data.name.lower() == "data":
        return data.parent
    return data


def resolve_storage_paths(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
) -> StoragePaths:
    """Compute every managed location under one data root."""
    data = Path(data_dir).expanduser().absolute()
    install_root = infer_install_root(data, app_root=app_root)
    cache = data / "cache"
    runtime = data / "runtime"
    tts_runtime = data / "tts_runtime"
    hf_home = tts_runtime / "hf_cache"
    return StoragePaths(
        install_root=install_root,
        data_dir=data,
        temp_dir=data / "temp",
        cache_dir=cache,
        pip_cache_dir=cache / "pip",
        uv_cache_dir=cache / "uv",
        uv_python_dir=runtime / "python",
        uv_tool_dir=cache / "uv-tools",
        uv_tool_bin_dir=runtime / "uv-tools-bin",
        torch_cache_dir=cache / "torch",
        xdg_cache_dir=cache / "xdg",
        modelscope_cache_dir=cache / "modelscope",
        matplotlib_cache_dir=cache / "matplotlib",
        numba_cache_dir=cache / "numba",
        triton_cache_dir=cache / "triton",
        torchinductor_cache_dir=cache / "torchinductor",
        python_user_base=runtime / "python-user",
        pip_config_file=cache / "pip" / "pip.ini",
        tts_runtime_dir=tts_runtime,
        voice_deps_dir=tts_runtime / "deps",
        hf_home=hf_home,
        hf_hub_cache=hf_home / "hub",
        nltk_data_dir=tts_runtime / "nltk_data",
        stt_models_dir=data / "models" / "stt",
        updates_dir=runtime / "updates",
        logs_dir=data / "logs",
        runtime_dir=runtime,
        state_path=runtime / "storage_migration.json",
        lock_path=runtime / "storage_migration.lock",
    )


def managed_directories(paths: StoragePaths) -> tuple[Path, ...]:
    return (
        paths.data_dir,
        paths.runtime_dir,
        paths.logs_dir,
        paths.temp_dir,
        paths.cache_dir,
        paths.pip_cache_dir,
        paths.uv_cache_dir,
        paths.uv_python_dir,
        paths.uv_tool_dir,
        paths.uv_tool_bin_dir,
        paths.torch_cache_dir,
        paths.xdg_cache_dir,
        paths.modelscope_cache_dir,
        paths.matplotlib_cache_dir,
        paths.numba_cache_dir,
        paths.triton_cache_dir,
        paths.torchinductor_cache_dir,
        paths.python_user_base,
        paths.tts_runtime_dir,
        paths.voice_deps_dir,
        paths.hf_home,
        paths.hf_hub_cache,
        paths.nltk_data_dir,
        paths.stt_models_dir,
        paths.updates_dir,
    )


def ensure_writable(target: str | Path, *, purpose: str = "写入") -> None:
    """Create ``target`` and verify a small probe file can be written and removed."""
    path = Path(target)
    assert_no_reparse_ancestors(path, purpose=purpose)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        free_text = format_bytes(available_bytes(path))
        raise StorageUnavailableError(
            f"目标位置不可写，无法{purpose}。目标位置：{path}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc
    if not path.is_dir():
        raise StorageUnavailableError(
            f"目标位置不可写，无法{purpose}。目标位置：{path}（路径不是文件夹）。"
        )
    probe = path / f".openvts-write-probe-{os.getpid()}-{int(time.time() * 1000)}"
    try:
        with probe.open("wb") as handle:
            handle.write(b"ok")
        probe.unlink(missing_ok=True)
    except OSError as exc:
        with contextlib.suppress(OSError):
            probe.unlink(missing_ok=True)
        free_text = format_bytes(available_bytes(path))
        raise StorageUnavailableError(
            f"目标位置不可写，无法{purpose}。目标位置：{path}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc


def available_bytes(path: str | Path) -> int:
    """Return free bytes on the volume that hosts ``path`` (or its nearest parent)."""
    candidate = Path(path)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return 0
        candidate = parent
    try:
        return int(shutil.disk_usage(str(candidate)).free)
    except OSError:
        return 0


def total_bytes(path: str | Path) -> int:
    candidate = Path(path)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return 0
        candidate = parent
    try:
        return int(shutil.disk_usage(str(candidate)).total)
    except OSError:
        return 0


def check_space(
    target: str | Path,
    required_bytes: int,
    *,
    purpose: str = "写入",
    reserve_bytes: int = 0,
) -> None:
    """Fail safely when the target volume cannot hold the planned write."""
    needed = max(0, int(required_bytes)) + max(0, int(reserve_bytes))
    free = available_bytes(target)
    if free < needed:
        raise StorageSpaceError(
            f"磁盘空间不足，无法{purpose}。目标位置：{Path(target)}；"
            f"需要：{format_bytes(needed)}；可用：{format_bytes(free)}。"
            "请清理空间或更换安装位置后重试。"
        )


def ensure_storage_ready(
    target: str | Path,
    required_bytes: int = 0,
    *,
    purpose: str = "写入",
    reserve_bytes: int = 0,
) -> None:
    """Validate writability and free space together; never falls back elsewhere."""
    ensure_writable(target, purpose=purpose)
    check_space(target, required_bytes, purpose=purpose, reserve_bytes=reserve_bytes)


def ensure_storage_layout(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
) -> StoragePaths:
    """Create managed directories and fail with an explicit target on error."""
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    assert_no_reparse_ancestors(paths.data_dir, purpose="准备存储目录")
    try:
        for directory in managed_directories(paths):
            assert_no_reparse_ancestors(directory, purpose="准备存储目录")
            directory.mkdir(parents=True, exist_ok=True)
        paths.pip_config_file.parent.mkdir(parents=True, exist_ok=True)
        if not paths.pip_config_file.exists():
            paths.pip_config_file.write_text("[global]\n", encoding="utf-8")
    except OSError as exc:
        failed = getattr(exc, "filename", None) or str(paths.data_dir)
        free_text = format_bytes(available_bytes(paths.data_dir))
        raise StorageUnavailableError(
            f"无法准备存储目录，目标位置不可写：{failed}（{exc.strerror or exc}）。"
            f"可用：{free_text}。请检查磁盘是否只读或目录权限后重试。"
        ) from exc
    ensure_writable(paths.data_dir, purpose="准备存储目录")
    ensure_writable(paths.temp_dir, purpose="准备临时目录")
    return paths


def _minimal_system_path() -> str:
    """Return a minimal OS system PATH free of external/dev Python directories."""
    entries: list[str] = []
    if os.name == "nt":
        sys_root = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR") or r"C:\Windows"
        prog_files = os.environ.get("PROGRAMFILES") or r"C:\Program Files"
        entries.extend(
            (
                os.path.join(sys_root, "System32"),
                sys_root,
                os.path.join(sys_root, "System32", "Wbem"),
                os.path.join(sys_root, "System32", "WindowsPowerShell", "v1.0"),
            )
        )
        nvsmi_dir = os.path.join(prog_files, "NVIDIA Corporation", "NVSMI")
        if os.path.isdir(nvsmi_dir):
            entries.append(nvsmi_dir)
    else:
        entries.extend(("/usr/bin", "/bin"))
    deduped: list[str] = []
    seen: set[str] = set()
    for item in entries:
        if not item:
            continue
        key = os.path.normcase(item)
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return os.pathsep.join(deduped)


def storage_env_overrides(paths: StoragePaths) -> dict[str, str]:
    """Return process-local environment overrides that confine third-party writes."""
    hf_hub = str(paths.hf_hub_cache)
    overrides = {
        "TEMP": str(paths.temp_dir),
        "TMP": str(paths.temp_dir),
        "TMPDIR": str(paths.temp_dir),
        "PIP_CACHE_DIR": str(paths.pip_cache_dir),
        "PIP_CONFIG_FILE": str(paths.pip_config_file),
        "UV_CACHE_DIR": str(paths.uv_cache_dir),
        "UV_PYTHON_INSTALL_DIR": str(paths.uv_python_dir),
        "UV_TOOL_DIR": str(paths.uv_tool_dir),
        "UV_TOOL_BIN_DIR": str(paths.uv_tool_bin_dir),
        "HF_HOME": str(paths.hf_home),
        "HF_HUB_CACHE": hf_hub,
        "HUGGINGFACE_HUB_CACHE": hf_hub,
        "TRANSFORMERS_CACHE": hf_hub,
        "PYTORCH_TRANSFORMERS_CACHE": hf_hub,
        "PYTORCH_PRETRAINED_BERT_CACHE": hf_hub,
        "HF_DATASETS_CACHE": str(paths.hf_home / "datasets"),
        "HF_MODULES_CACHE": str(paths.hf_home / "modules"),
        "HF_ASSETS_CACHE": str(paths.hf_home / "assets"),
        "MODELSCOPE_CACHE": str(paths.modelscope_cache_dir),
        "MODELSCOPE_CACHE_DIR": str(paths.modelscope_cache_dir),
        "TORCH_HOME": str(paths.torch_cache_dir),
        "TORCH_HUB_DIR": str(paths.torch_cache_dir / "hub"),
        "XDG_CACHE_HOME": str(paths.xdg_cache_dir / "cache"),
        "XDG_DATA_HOME": str(paths.xdg_cache_dir / "data"),
        "MPLCONFIGDIR": str(paths.matplotlib_cache_dir),
        "NUMBA_CACHE_DIR": str(paths.numba_cache_dir),
        "TRITON_CACHE_DIR": str(paths.triton_cache_dir),
        "TORCHINDUCTOR_CACHE_DIR": str(paths.torchinductor_cache_dir),
        "PYTHONUSERBASE": str(paths.python_user_base),
        "PYTHONNOUSERSITE": "1",
        "NLTK_DATA": str(paths.nltk_data_dir),
        "VOICELAB_CACHE_DIR": str(paths.tts_runtime_dir / ".cache"),
        "OPENVTS_VOICE_DEPS_DIR": str(paths.voice_deps_dir),
        "PATH": _minimal_system_path(),
    }
    return overrides


# Names that can redirect pip/python imports away from the selected runtime/venv.
_REDIRECTING_ENV_KEYS: tuple[str, ...] = (
    "PIP_TARGET",
    "PIP_PREFIX",
    "PIP_ROOT",
    "PIP_BUILD_TRACKER",
    "PYTHONHOME",
    "PYTHONPATH",
)


def apply_storage_environment(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    env: dict[str, str] | None = None,
    create: bool = True,
    purpose: str = "启动应用",
) -> tuple[StoragePaths, dict[str, str | None]]:
    """Apply install-root confinement to the current (or supplied) environment.

    Returns the resolved paths and an undo mapping compatible with ``restore_environment``.
    """
    paths = ensure_storage_layout(data_dir, app_root=app_root) if create else resolve_storage_paths(
        data_dir, app_root=app_root
    )
    target_env = env if env is not None else os.environ
    undo: dict[str, str | None] = {}
    overrides = storage_env_overrides(paths)
    inherited_hf = collect_inherited_hf_roots(target_env)
    overrides["OPENVTS_INHERITED_HF_ROOTS"] = os.pathsep.join(inherited_hf)
    for key in (*overrides, *_REDIRECTING_ENV_KEYS):
        if key not in undo:
            undo[key] = target_env.get(key)
    for key in _REDIRECTING_ENV_KEYS:
        target_env.pop(key, None)
    target_env.update(overrides)
    if env is None:
        with contextlib.suppress(Exception):
            tempfile.tempdir = None
    return paths, undo


def restore_environment(
    undo: dict[str, str | None],
    *,
    env: dict[str, str] | None = None,
) -> None:
    target_env = env if env is not None else os.environ
    for key, previous in undo.items():
        if previous is None:
            target_env.pop(key, None)
        else:
            target_env[key] = previous
    if env is None:
        with contextlib.suppress(Exception):
            tempfile.tempdir = None


def safe_tree_size(root: str | Path) -> int:
    """Sum file sizes below ``root`` without following symlinks or junctions."""
    total = 0
    root_path = Path(root)
    if not root_path.exists() or is_reparse_or_symlink(root_path):
        return 0
    stack = [root_path]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink() or is_reparse_or_symlink(entry.path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
    return total


def _safe_child_entries(root: Path) -> list[Path]:
    try:
        return sorted(root.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        return []


def safe_remove_under(root: str | Path, allowed_root: str | Path) -> dict[str, Any]:
    """Delete ``root`` only when it is a real directory strictly under ``allowed_root``.

    Links/junctions are never followed or removed.  Returns a report describing what
    was removed or skipped.
    """
    target = Path(root)
    allowed = Path(allowed_root)
    result: dict[str, Any] = {
        "path": str(target),
        "removed": False,
        "bytes": 0,
        "files": 0,
        "dirs": 0,
        "skipped": [],
    }
    same_as_allowed = os.path.normcase(os.path.abspath(target)) == os.path.normcase(
        os.path.abspath(allowed)
    )
    if not is_within(target, allowed) or same_as_allowed:
        result["skipped"].append({"path": str(target), "reason": "outside_allowed_root"})
        return result
    if not target.exists() and not is_reparse_or_symlink(target):
        result["removed"] = True
        return result
    if is_reparse_or_symlink(target):
        result["skipped"].append({"path": str(target), "reason": "reparse_point"})
        return result

    def _walk(path: Path) -> tuple[int, int, int, list[dict[str, str]]]:
        size = 0
        files = 0
        dirs = 0
        skipped: list[dict[str, str]] = []
        try:
            entries = list(os.scandir(path))
        except OSError as exc:
            return 0, 0, 0, [{"path": str(path), "reason": f"read_error:{exc}"}]
        for entry in entries:
            entry_path = Path(entry.path)
            try:
                if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                    skipped.append({"path": str(entry_path), "reason": "reparse_point"})
                    continue
                if entry.is_dir(follow_symlinks=False):
                    sub_size, sub_files, sub_dirs, sub_skipped = _walk(entry_path)
                    size += sub_size
                    files += sub_files
                    dirs += sub_dirs
                    skipped.extend(sub_skipped)
                    if not sub_skipped:
                        with contextlib.suppress(OSError):
                            os.rmdir(entry_path)
                            dirs += 1
                elif entry.is_file(follow_symlinks=False):
                    file_size = entry.stat(follow_symlinks=False).st_size
                    os.unlink(entry_path)
                    size += file_size
                    files += 1
            except OSError as exc:
                skipped.append({"path": str(entry_path), "reason": f"delete_failed:{exc}"})
        return size, files, dirs, skipped

    if target.is_dir():
        size, files, dirs, skipped = _walk(target)
        result["bytes"] = size
        result["files"] = files
        result["dirs"] = dirs
        result["skipped"] = skipped
        if skipped:
            result["removed"] = False
        else:
            with contextlib.suppress(OSError):
                os.rmdir(target)
                result["removed"] = True
    else:
        try:
            size = target.stat().st_size
            os.unlink(target)
            result.update(removed=True, bytes=size, files=1)
        except OSError as exc:
            result["skipped"].append({"path": str(target), "reason": f"delete_failed:{exc}"})
    return result


_OPERATION_KIND_LABELS = {
    "cleanup": "安全清理",
    "voice_install": "语音组件安装",
    "model_download": "语音模型下载",
    "indextts25_models": "超高档 IndexTTS 2.5 模型下载",
    "update_download": "更新包下载",
    "storage_migration": "旧版资源迁移",
    "dependency_maintain": "运行环境维护",
}


def operation_lock_path(data_dir: str | Path) -> Path:
    return resolve_storage_paths(data_dir).runtime_dir / "storage_operation.lock"


def _operation_pid_state(pid: int) -> str:
    """Return 'alive', 'dead' only when confirmed, or 'unknown' when undecidable."""
    if pid <= 0:
        return "unknown"
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                error = ctypes.get_last_error()
                return "dead" if error == 87 else "unknown"
            try:
                exit_code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return "unknown"
                return "alive" if int(exit_code.value) == 259 else "dead"
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return "unknown"
    try:
        os.kill(pid, 0)
        return "alive"
    except ProcessLookupError:
        return "dead"
    except OSError:
        return "unknown"


def _operation_pid_alive(pid: int) -> bool:
    return _operation_pid_state(pid) == "alive"


def _process_parent_map() -> dict[int, int]:
    """Return a pid -> parent pid snapshot for ancestry validation."""
    parents: dict[int, int] = {}
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessEntry32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260),
                ]

            kernel32 = ctypes.windll.kernel32
            kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            kernel32.Process32FirstW.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessEntry32W),
            ]
            kernel32.Process32FirstW.restype = wintypes.BOOL
            kernel32.Process32NextW.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessEntry32W),
            ]
            kernel32.Process32NextW.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
            if snapshot in (0, None) or snapshot == ctypes.c_void_p(-1).value:
                return parents
            try:
                entry = _ProcessEntry32W()
                entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
                ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
                while ok:
                    parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                    ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
            finally:
                kernel32.CloseHandle(snapshot)
        except Exception:
            return parents
        return parents
    proc = Path("/proc")
    if proc.is_dir():
        for item in proc.iterdir():
            if not item.name.isdigit():
                continue
            try:
                raw = (item / "stat").read_text(encoding="utf-8", errors="replace")
                after = raw.rsplit(")", 1)[1].split()
                parents[int(item.name)] = int(after[1])
            except (OSError, IndexError, ValueError):
                continue
    return parents


def _is_ancestor_pid(ancestor_pid: int) -> bool:
    """True when ``ancestor_pid`` is this process or one of its ancestors."""
    if ancestor_pid <= 0:
        return False
    current = os.getpid()
    if ancestor_pid == current:
        return True
    parents = _process_parent_map()
    seen: set[int] = set()
    while current in parents and current not in seen:
        seen.add(current)
        parent = parents[current]
        if parent == ancestor_pid:
            return True
        if parent <= 0 or parent == current:
            break
        current = parent
    return False


def _validate_inherited_operation_lock(
    data_dir: str | Path, env: dict[str, str] | None = None
) -> str | None:
    """Validate a lock token inherited from a parent OpenVTS process."""
    source = os.environ if env is None else env
    inherited = str(source.get("OPENVTS_OPERATION_LOCK_TOKEN", "") or "").strip()
    if not inherited:
        return None
    lock_path = operation_lock_path(data_dir)
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if str(raw.get("token", "")) != inherited:
        return None
    try:
        owner_pid = int(raw.get("pid", 0))
    except (TypeError, ValueError):
        return None
    if not _is_ancestor_pid(owner_pid):
        return None
    return inherited


def running_processes_under(root: str | Path) -> list[str]:
    """Return executable paths of live processes rooted under ``root`` (read-only)."""
    root_abs = os.path.abspath(str(root))
    found: list[str] = []
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.QueryFullProcessImageNameW.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPWSTR,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            parents = _process_parent_map()
            if not parents or os.getpid() not in parents:
                return ["<无法枚举活动进程>"]
            for pid in parents:
                if pid <= 0:
                    continue
                handle = kernel32.OpenProcess(0x1000, False, int(pid))
                if not handle:
                    continue
                try:
                    buffer = ctypes.create_unicode_buffer(32768)
                    size = wintypes.DWORD(len(buffer))
                    if kernel32.QueryFullProcessImageNameW(
                        handle, 0, buffer, ctypes.byref(size)
                    ):
                        path = buffer.value
                        if path and is_within(path, root_abs):
                            found.append(path)
                finally:
                    kernel32.CloseHandle(handle)
        except Exception:
            return found
        return found
    proc = Path("/proc")
    if proc.is_dir():
        for item in proc.iterdir():
            if not item.name.isdigit():
                continue
            try:
                target = os.readlink(item / "exe")
            except OSError:
                continue
            if target and is_within(target, root_abs):
                found.append(target)
    else:
        return ["<无法枚举活动进程>"]
    return found


def acquire_operation_lock(
    data_dir: str | Path,
    kind: str,
    *,
    info: str = "",
    stale_seconds: float = 21600.0,
) -> str:
    """Acquire the cross-process storage operation lock; raises StorageBusyError if busy."""
    inherited = _validate_inherited_operation_lock(data_dir)
    if inherited is not None:
        return inherited
    paths = resolve_storage_paths(data_dir)
    lock_path = paths.runtime_dir / "storage_operation.lock"
    ensure_writable(paths.runtime_dir, purpose="创建存储操作锁")
    token = uuid.uuid4().hex
    for attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if attempt == 0:
                try:
                    raw = json.loads(lock_path.read_text(encoding="utf-8"))
                    pid = int(raw.get("pid", 0))
                    other_kind = str(raw.get("kind", "unknown"))
                except (OSError, ValueError, TypeError):
                    pid = 0
                    other_kind = "unknown"
                # Only a confirmed-dead owner may be recovered immediately.  A live or
                # indeterminate owner (including malformed/unreadable locks) is never stolen.
                if _operation_pid_state(pid) == "dead":
                    with contextlib.suppress(OSError):
                        lock_path.unlink()
                    continue
                label = _OPERATION_KIND_LABELS.get(other_kind, other_kind)
                raise StorageBusyError(
                    f"当前有{label}任务正在进行，请等待完成后再操作。目标位置：{paths.data_dir}"
                ) from None
            raise StorageBusyError(f"无法获取存储操作锁：{lock_path}") from None
        except OSError as exc:
            raise StorageUnavailableError(
                f"无法创建存储操作锁，目标位置不可写：{lock_path}（{exc}）。"
            ) from exc
        payload = {
            "pid": os.getpid(),
            "kind": kind,
            "info": info,
            "token": token,
            "created_epoch": time.time(),
        }
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return token
    raise StorageBusyError("无法获取存储操作锁")


def release_operation_lock(data_dir: str | Path, token: str) -> None:
    lock_path = operation_lock_path(data_dir)
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if str(raw.get("token", "")) != token:
        return
    try:
        if int(raw.get("pid", -1)) != os.getpid():
            return
    except (TypeError, ValueError):
        return
    with contextlib.suppress(OSError):
        lock_path.unlink()


@contextmanager
def storage_operation_lock(
    data_dir: str | Path,
    kind: str,
    *,
    info: str = "",
) -> Iterator[str]:
    token = acquire_operation_lock(data_dir, kind, info=info)
    try:
        yield token
    finally:
        release_operation_lock(data_dir, token)


def _cleanup_storage_impl(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    include_caches: bool = True,
    include_temp: bool = True,
    include_updates: bool = True,
    include_partials: bool = True,
    include_stale_system_temp: bool = False,
    min_partial_age_seconds: float = 3600.0,
    stale_system_temp_age_seconds: float = 86400.0,
    reason: str = "safe_cleanup",
) -> dict[str, Any]:
    """Safely remove only app-owned, regenerable files under the managed root."""
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    started = time.time()
    report: dict[str, Any] = {
        "status": "ok",
        "reason": reason,
        "started_at": utc_now_iso(),
        "data_dir": str(paths.data_dir),
        "freed_bytes": 0,
        "removed_files": 0,
        "removed_dirs": 0,
        "cleaned": [],
        "skipped": [],
        "errors": [],
    }

    def _record(path: Path, allowed: Path, label: str) -> None:
        outcome = safe_remove_under(path, allowed)
        report["freed_bytes"] += int(outcome.get("bytes", 0))
        report["removed_files"] += int(outcome.get("files", 0))
        report["removed_dirs"] += int(outcome.get("dirs", 0))
        skipped = list(outcome.get("skipped") or [])
        if skipped:
            for item in skipped:
                report["skipped"].append({**item, "category": label})
        elif outcome.get("removed"):
            report["cleaned"].append({"category": label, "path": str(path)})
        elif path.exists():
            report["errors"].append({"path": str(path), "message": "无法完整删除，已保留剩余文件"})

    def _clean_children(root: Path, allowed: Path, label: str) -> None:
        if is_reparse_or_symlink(root):
            report["skipped"].append(
                {"path": str(root), "reason": "reparse_point", "category": label}
            )
            return
        if not root.is_dir():
            return
        for child in _safe_child_entries(root):
            _record(child, allowed, label)

    if not paths.data_dir.is_dir():
        report["status"] = "noop"
        report["finished_at"] = utc_now_iso()
        return report

    if include_temp:
        _clean_children(paths.temp_dir, paths.data_dir, "temp")
    if include_caches:
        for subdir in CACHE_SUBDIRS:
            cache_dir = paths.cache_dir / subdir
            _clean_children(cache_dir, paths.data_dir, f"cache:{subdir}")
    if include_updates:
        _clean_children(paths.updates_dir, paths.data_dir, "updates")
    if include_partials:
        model_roots = (paths.tts_runtime_dir / "models", paths.stt_models_dir)
        for model_root in model_roots:
            if not model_root.is_dir() or is_reparse_or_symlink(model_root):
                continue
            stack = [model_root]
            while stack:
                current = stack.pop()
                for child in _safe_child_entries(current):
                    if is_reparse_or_symlink(child):
                        report["skipped"].append(
                            {"path": str(child), "reason": "reparse_point", "category": "partial"}
                        )
                        continue
                    if child.is_dir():
                        if child.name.startswith(".openvts-staging-"):
                            _record(child, paths.data_dir, "staging")
                        else:
                            stack.append(child)
                    elif child.name.lower().endswith(_PARTIAL_SUFFIXES):
                        try:
                            age = time.time() - child.stat().st_mtime
                        except OSError:
                            continue
                        if age >= max(0.0, float(min_partial_age_seconds)):
                            _record(child, paths.data_dir, "partial")
                        else:
                            report["skipped"].append(
                                {
                                    "path": str(child),
                                    "reason": "recent_partial_kept",
                                    "category": "partial",
                                }
                            )
    if include_stale_system_temp:
        system_temp = Path(tempfile.gettempdir())
        try:
            same_as_managed = os.path.normcase(os.path.abspath(system_temp)) == os.path.normcase(
                os.path.abspath(paths.temp_dir)
            )
        except OSError:
            same_as_managed = True
        if not same_as_managed and system_temp.is_dir():
            cutoff = time.time() - max(0.0, float(stale_system_temp_age_seconds))
            for child in _safe_child_entries(system_temp):
                if not _APP_TEMP_NAME_RE.match(child.name):
                    continue
                if is_reparse_or_symlink(child) or not child.is_dir():
                    report["skipped"].append(
                        {"path": str(child), "reason": "reparse_point", "category": "system_temp"}
                    )
                    continue
                try:
                    if child.stat().st_mtime > cutoff:
                        continue
                except OSError:
                    continue
                _record(child, system_temp, "system_temp")

    report["finished_at"] = utc_now_iso()
    report["elapsed_seconds"] = round(time.time() - started, 3)
    report["status"] = "partial" if (report["errors"] or report["skipped"]) else "ok"
    if report["freed_bytes"] or reason != "startup_stale_temp":
        with contextlib.suppress(OSError):
            _update_state(paths.state_path, {"last_cleanup": report})
    return report


def cleanup_storage(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    include_caches: bool = True,
    include_temp: bool = True,
    include_updates: bool = True,
    include_partials: bool = True,
    include_stale_system_temp: bool = False,
    min_partial_age_seconds: float = 3600.0,
    stale_system_temp_age_seconds: float = 86400.0,
    reason: str = "safe_cleanup",
    respect_lock: bool = True,
    busy_ok: bool = False,
) -> dict[str, Any]:
    """Run safe cleanup under the shared operation lock (refuses while installs/downloads run)."""
    if not respect_lock:
        return _cleanup_storage_impl(
            data_dir,
            app_root=app_root,
            include_caches=include_caches,
            include_temp=include_temp,
            include_updates=include_updates,
            include_partials=include_partials,
            include_stale_system_temp=include_stale_system_temp,
            min_partial_age_seconds=min_partial_age_seconds,
            stale_system_temp_age_seconds=stale_system_temp_age_seconds,
            reason=reason,
        )
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    try:
        token = acquire_operation_lock(paths.data_dir, "cleanup", info=reason)
    except StorageBusyError as exc:
        if busy_ok:
            return {
                "status": "busy",
                "busy": True,
                "reason": reason,
                "data_dir": str(paths.data_dir),
                "message_zh": str(exc),
                "freed_bytes": 0,
                "removed_files": 0,
                "removed_dirs": 0,
                "cleaned": [],
                "skipped": [],
                "errors": [],
                "finished_at": utc_now_iso(),
            }
        raise
    try:
        return _cleanup_storage_impl(
            data_dir,
            app_root=app_root,
            include_caches=include_caches,
            include_temp=include_temp,
            include_updates=include_updates,
            include_partials=include_partials,
            include_stale_system_temp=include_stale_system_temp,
            min_partial_age_seconds=min_partial_age_seconds,
            stale_system_temp_age_seconds=stale_system_temp_age_seconds,
            reason=reason,
        )
    finally:
        release_operation_lock(paths.data_dir, token)


def cleanup_install_artifacts(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    respect_lock: bool = True,
) -> dict[str, Any]:
    """Post-install cleanup: temp, pip/uv caches, update packages and stale partials."""
    return cleanup_storage(
        data_dir,
        app_root=app_root,
        include_caches=True,
        include_temp=True,
        include_updates=True,
        include_partials=True,
        min_partial_age_seconds=0.0,
        reason="post_install",
        respect_lock=respect_lock,
        busy_ok=True,
    )


def _scan_usage(target: Path) -> dict[str, Any]:
    if not target.exists():
        return {"path": str(target), "exists": False, "bytes": 0}
    if is_reparse_or_symlink(target):
        return {"path": str(target), "exists": True, "bytes": 0, "skipped": "reparse_point"}
    return {"path": str(target), "exists": True, "bytes": safe_tree_size(target)}


def read_config_path_values(config_path: Path) -> dict[str, str]:
    """Read audio path keys from config.yaml without requiring PyYAML."""
    values: dict[str, str] = {}
    if not config_path.is_file():
        return values
    try:
        text = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for line in text.splitlines():
        match = re.match(
            r"^\s*(tts_runtime_dir|stt_models_dir|data_dir|token_path)\s*:\s*(.+?)\s*$",
            line,
        )
        if not match:
            continue
        raw = match.group(2).strip()
        if raw and raw[0] in {"'", '"'}:
            quote = raw[0]
            end = raw.find(quote, 1)
            value = raw[1:end] if end != -1 else raw[1:]
        else:
            value = re.split(r"\s+#", raw, maxsplit=1)[0].strip()
        if value:
            values[match.group(1)] = value
    return values


def resolve_config_path(raw: str, *, install_root: Path) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = install_root / candidate
    return Path(os.path.abspath(str(candidate)))


def shared_cache_locations(
    *,
    data_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return read-only shared pip/uv/HF cache locations for display only."""
    source = os.environ if env is None else env
    managed_root = Path(data_dir) if data_dir is not None else None
    raw_candidates: list[tuple[str, str, Path, str]] = []
    home_raw = str(source.get("USERPROFILE", "") or source.get("HOME", "") or "").strip()
    home = Path(home_raw) if home_raw else Path.home()
    if os.name == "nt":
        local_raw = str(source.get("LOCALAPPDATA", "") or "").strip()
        local_root = Path(local_raw) if local_raw else home / "AppData" / "Local"
        default_pip = local_root / "pip"
        default_uv = local_root / "uv"
        default_hf = home / ".cache" / "huggingface"
    else:
        xdg_raw = str(source.get("XDG_CACHE_HOME", "") or "").strip()
        xdg_root = Path(xdg_raw) if xdg_raw else home / ".cache"
        default_pip = xdg_root / "pip"
        default_uv = xdg_root / "uv"
        default_hf = home / ".cache" / "huggingface"
    note = "共享缓存：仅展示位置与占用，不会自动删除或清理，请勿在应用中无差别清空"
    raw_candidates.extend(
        [
            ("shared_pip", "共享 pip 缓存", default_pip, note),
            ("shared_uv", "共享 uv 缓存", default_uv, note),
            ("shared_hf", "共享 HuggingFace 缓存", default_hf, note),
        ]
    )
    for raw, item_id, label in (
        (source.get("PIP_CACHE_DIR", ""), "shared_pip_custom", "共享 pip 缓存（环境指定）"),
        (source.get("UV_CACHE_DIR", ""), "shared_uv_custom", "共享 uv 缓存（环境指定）"),
    ):
        text = str(raw or "").strip()
        if text:
            raw_candidates.append((item_id, label, Path(text).expanduser(), note))
    inherited = str(source.get("OPENVTS_INHERITED_HF_ROOTS", "") or "")
    for index, raw in enumerate(item for item in inherited.split(os.pathsep) if item.strip()):
        raw_candidates.append(
            (
                f"shared_hf_legacy_{index}",
                "共享 HuggingFace 缓存（历史/自定义）",
                Path(raw.strip()).expanduser(),
                note,
            )
        )
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    for item_id, label, path, item_note in raw_candidates:
        try:
            absolute = Path(os.path.abspath(str(path)))
        except (OSError, ValueError):
            continue
        if managed_root is not None and is_within(absolute, managed_root):
            continue
        key = os.path.normcase(str(absolute))
        if key in seen:
            continue
        if item_id.startswith("shared_hf_legacy_") and any(
            is_within(absolute, Path(existing["path"]))
            for existing in items
            if existing.get("id") == "shared_hf"
        ):
            continue
        seen.add(key)
        items.append(
            {
                "id": item_id,
                "label_zh": label,
                "path": str(absolute),
                "note_zh": item_note,
            }
        )
    return items


def storage_overview(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    include_sizes: bool = True,
) -> dict[str, Any]:
    """Build the structured usage snapshot consumed by the storage management UI."""
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    config_path = paths.data_dir / "config.yaml"
    configured = read_config_path_values(config_path)

    def _cfg_path(key: str, fallback: Path) -> Path:
        raw = configured.get(key, "")
        if raw:
            normalized = raw.strip().replace("\\", "/").removeprefix("./").rstrip("/").lower()
            default_rel = {
                "tts_runtime_dir": "data/tts_runtime",
                "stt_models_dir": "data/models/stt",
            }.get(key)
            if default_rel and normalized == default_rel:
                return fallback
            candidate = resolve_config_path(raw, install_root=paths.install_root)
            if candidate.exists() or os.path.isabs(raw):
                return candidate
        return fallback

    tts_runtime = _cfg_path("tts_runtime_dir", paths.tts_runtime_dir)
    stt_models = _cfg_path("stt_models_dir", paths.stt_models_dir)
    indextts25_dir = tts_runtime / "indextts25"

    items_spec: list[tuple[str, str, Path, str]] = [
        ("tts_runtime", "语音运行时、模型与缓存", tts_runtime, "models"),
        ("stt_models", "听音识别模型", stt_models, "models"),
        ("indextts25_runtime", "超高档语音（IndexTTS 2.5 Q8_0）", indextts25_dir, "models"),
        ("pip_cache", "pip 下载缓存", paths.pip_cache_dir, "cache"),
        ("uv_cache", "uv 下载缓存", paths.uv_cache_dir, "cache"),
        ("temp", "临时文件与解压目录", paths.temp_dir, "temp"),
        ("update_packages", "已下载的更新安装包", paths.updates_dir, "updates"),
        ("logs", "运行日志", paths.logs_dir, "logs"),
        ("user_voices", "声线与试听素材", paths.data_dir / "voices", "user"),
        ("user_personas", "人设", paths.data_dir / "personas", "user"),
        ("user_voicepacks", "声音包", paths.data_dir / "voicepacks", "user"),
        ("user_memory", "长期记忆库", paths.data_dir / "vaults", "user"),
    ]
    items: list[dict[str, Any]] = []
    for item_id, label, target, category in items_spec:
        usage = _scan_usage(target) if include_sizes else {
            "path": str(target),
            "exists": target.exists(),
            "bytes": 0,
        }
        items.append(
            {
                "id": item_id,
                "label_zh": label,
                "category": category,
                "path": str(target),
                "exists": bool(usage.get("exists")),
                "bytes": int(usage.get("bytes", 0)),
                "size_text": format_bytes(int(usage.get("bytes", 0))),
                "outside_data_dir": not is_within(target, paths.data_dir),
                "skipped": usage.get("skipped", ""),
            }
        )

    shared_items: list[dict[str, Any]] = []
    for spec in shared_cache_locations(data_dir=paths.data_dir):
        target = Path(spec["path"])
        usage = _scan_usage(target) if include_sizes else {
            "path": str(target),
            "exists": target.exists(),
            "bytes": 0,
        }
        shared_items.append(
            {
                "id": spec["id"],
                "label_zh": spec["label_zh"],
                "category": "shared",
                "is_shared": True,
                "note_zh": spec["note_zh"],
                "path": str(target),
                "exists": bool(usage.get("exists")),
                "bytes": int(usage.get("bytes", 0)),
                "size_text": format_bytes(int(usage.get("bytes", 0))),
                "skipped": usage.get("skipped", ""),
            }
        )

    config_paths: list[dict[str, Any]] = []
    for key, raw in configured.items():
        resolved = resolve_config_path(raw, install_root=paths.install_root)
        config_paths.append(
            {
                "key": key,
                "raw": raw,
                "resolved": str(resolved),
                "outside_data_dir": not is_within(resolved, paths.data_dir),
            }
        )

    state = read_storage_state(paths.state_path)
    write_ok = False
    write_error = "数据目录尚未创建"
    if paths.data_dir.is_dir():
        bad_ancestor = find_reparse_ancestor(paths.data_dir)
        if bad_ancestor is not None:
            write_error = f"目标路径包含符号链接或目录联接点：{bad_ancestor}"
        elif os.access(paths.data_dir, os.W_OK):
            write_ok = True
            write_error = ""
        else:
            write_error = "当前用户不可写或磁盘只读"
    return {
        "status": "ok",
        "install_root": str(paths.install_root),
        "data_dir": str(paths.data_dir),
        "within_install_root": is_within(paths.data_dir, paths.install_root),
        "writable": write_ok,
        "write_error": write_error,
        "available_bytes": available_bytes(paths.data_dir),
        "available_text": format_bytes(available_bytes(paths.data_dir)),
        "total_bytes": total_bytes(paths.data_dir),
        "locations": {
            "temp": str(paths.temp_dir),
            "cache": str(paths.cache_dir),
            "pip_cache": str(paths.pip_cache_dir),
            "uv_cache": str(paths.uv_cache_dir),
            "uv_python": str(paths.uv_python_dir),
            "torch_cache": str(paths.torch_cache_dir),
            "hf_home": str(paths.hf_home),
            "modelscope_cache": str(paths.modelscope_cache_dir),
            "updates": str(paths.updates_dir),
            "logs": str(paths.logs_dir),
        },
        "items": items,
        "shared_items": shared_items,
        "shared_caches": shared_items,
        "config_paths": config_paths,
        "migration": state.get("migration"),
        "last_cleanup": state.get("last_cleanup"),
    }


def read_storage_state(state_path: str | Path) -> dict[str, Any]:
    path = Path(state_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _update_state(state_path: Path, updates: dict[str, Any]) -> None:
    state = read_storage_state(state_path)
    state.update(updates)
    state["schema"] = 1
    state["updated_at"] = utc_now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def write_storage_state(state_path: str | Path, key: str, value: Any) -> None:
    """Atomically persist one section (``migration`` / ``last_cleanup``)."""
    _update_state(Path(state_path), {key: value})


__all__ = [
    "CACHE_SUBDIRS",
    "GIB",
    "MIB",
    "MIN_RUNTIME_FREE_BYTES",
    "USER_DATA_DIRS",
    "StorageError",
    "StorageBusyError",
    "StoragePaths",
    "StorageSpaceError",
    "StorageUnavailableError",
    "apply_storage_environment",
    "acquire_operation_lock",
    "assert_no_reparse_ancestors",
    "available_bytes",
    "check_space",
    "collect_inherited_hf_roots",
    "cleanup_install_artifacts",
    "cleanup_storage",
    "ensure_storage_layout",
    "ensure_storage_ready",
    "ensure_writable",
    "find_reparse_ancestor",
    "format_bytes",
    "infer_install_root",
    "inherited_hf_roots",
    "is_reparse_or_symlink",
    "is_within",
    "managed_directories",
    "read_config_path_values",
    "read_storage_state",
    "release_operation_lock",
    "relative_to_root",
    "resolve_config_path",
    "resolve_storage_paths",
    "restore_environment",
    "safe_remove_under",
    "safe_tree_size",
    "shared_cache_locations",
    "storage_env_overrides",
    "storage_operation_lock",
    "storage_overview",
    "total_bytes",
    "utc_now_iso",
    "write_storage_state",
]
