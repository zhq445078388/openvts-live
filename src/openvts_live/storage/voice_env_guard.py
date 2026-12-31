"""App-private voice dependency root, environment isolation, and readiness guard.

Import-time dependencies are restricted strictly to the Python standard library;
OpenVTS modules are imported lazily inside functions to avoid circular imports
and keep early bootstrap / UI status checks lightweight.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import platform
import re
import stat
import struct
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATUS_PASS = "pass"
STATUS_DEGRADED = "degraded"
STATUS_MISSING = "missing"
STATUS_UNVERIFIED = "unverified"

VOICE_RUNTIME_DIR_NAME = "tts_runtime"
VOICE_DEPS_DIR_NAME = "deps"
VOICE_DEPENDENCY_MANIFEST_NAME = "voice-dependencies.json"
VOICE_ENV_SCHEMA_VERSION = 1

VOXCPM_REFERENCE_RATE_HZ = 24000
VOXCPM_ENCODER_RATE_HZ = 16000
VOXCPM_SOXR_FALLBACK_EXACT = (
    "VoxCPM AudioVAE encoder libsoxr resampling unavailable; falling back to linear resampling"
)
_VOXCPM_SOXR_FALLBACK_SUBSTR = "libsoxr resampling unavailable; falling back to linear resampling"
INDEXTTS25_SOXR_FALLBACK_EXACT = (
    "audio libsoxr resampling unavailable; falling back to fallback resampling: "
    "library was not found"
)
_INDEXTTS25_SOXR_FALLBACK_SUBSTR = (
    "libsoxr resampling unavailable; falling back to fallback resampling"
)

_REQUIRED_SOXR_EXPORTS: tuple[str, ...] = (
    "soxr_oneshot",
    "soxr_create",
    "soxr_io_spec",
    "soxr_quality_spec",
    "soxr_runtime_spec",
)
_OPTIONAL_SOXR_EXPORTS: tuple[str, ...] = (
    "soxr_process",
    "soxr_delete",
    "soxr_clear",
)
_REQUIRED_NLTK_RESOURCES: tuple[str, ...] = (
    "corpora/cmudict",
    "taggers/averaged_perceptron_tagger",
    "taggers/averaged_perceptron_tagger_eng",
)

_SAFE_COMPONENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_PROBE_SENTINEL = "__OPENVTS_PY_PROBE_JSON__:"

_STRIPPED_ENV_KEYS_UPPER: frozenset[str] = frozenset(
    {
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_ROOT",
        "PIP_BUILD_TRACKER",
    }
)

_VALID_TIERS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
_PYTHON_DEPENDENT_TIERS: frozenset[str] = frozenset({"low", "medium", "high"})

_PE_MACHINE_MAP: dict[int, str] = {
    0x8664: "x64",
    0x014C: "x86",
    0xAA64: "arm64",
}
_PYTHON_DLL_IMPORT_RE = re.compile(r"^python3(\d+)?\.dll$")
_UTF16LE_VENV_LAUNCHER_MARKER = "python-launcher-for-windows".encode("utf-16le")
_UTF16LE_PYVENV_CFG_MARKER = "pyvenv.cfg".encode("utf-16le")
_PRIVATE_PYTHON_PROBE_SENTINEL = "__OPENVTS_PRIVATE_PY_PROBE__:"
_PRIVATE_PYTHON_PROBE_TIMEOUT_S = 8.0
_PRIVATE_PYTHON_PROBE_SCRIPT = (
    "import json, sys\n"
    "try:\n"
    "    sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
    "except Exception:\n"
    "    pass\n"
    "payload = {\n"
    "    'executable': sys.executable,\n"
    "    'implementation': getattr(sys.implementation, 'name', ''),\n"
    "    'version': [int(sys.version_info[0]), int(sys.version_info[1]), "
    "int(sys.version_info[2])],\n"
    "    'prefix': sys.prefix,\n"
    "}\n"
    f"print({_PRIVATE_PYTHON_PROBE_SENTINEL!r} + json.dumps(payload, ensure_ascii=True))\n"
)
_PRIVATE_PYTHON_REPAIR_HINT_ZH = (
    "私有 Python 缺失或无效，请通过应用安装/修复流程恢复 runtime/python。"
)
_PRIVATE_PYTHON_CACHE_LOCK = threading.Lock()
_PRIVATE_PYTHON_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Internal path & safety helpers (stdlib-only)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _is_reparse_or_symlink(path: str | Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attrs & reparse_flag)


def _find_reparse_ancestor(path: str | Path) -> Path | None:
    candidate = Path(os.path.abspath(str(path)))
    for node in reversed([candidate, *candidate.parents]):
        if _is_reparse_or_symlink(node):
            return node
    return None


def _is_within(path: str | Path, root: str | Path) -> bool:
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


def _is_within_lexical_and_real(path: str | Path, root: str | Path) -> bool:
    if not _is_within(path, root):
        return False
    try:
        path_real = os.path.realpath(str(path))
        root_real = os.path.realpath(str(root))
    except OSError:
        return False
    return _is_within(path_real, root_real)


def _rel_posix(path: str | Path, root: str | Path) -> str | None:
    """Return a POSIX-style relative path if ``path`` is inside ``root``."""
    if not _is_within(path, root):
        return None
    try:
        rel = os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(root)))
    except (OSError, ValueError):
        return None
    if rel in (".", ""):
        return "."
    parts = Path(rel).parts
    if any(p == ".." for p in parts):
        return None
    return Path(rel).as_posix()


def _is_safe_relative_manifest_path(raw: str) -> bool:
    text = str(raw or "").strip()
    if not text:
        return True
    # Reject drive letters, UNC paths, leading slashes, or traversal.
    if text.startswith(("/", "\\")) or ":" in text:
        return False
    if os.path.isabs(text):
        return False
    parts = re.split(r"[\\/]+", text)
    return not any(p == ".." for p in parts)


def _resolve_runtime_relative_prefix(
    rt_root: Path,
    data_path: Path,
    install_root: Path,
) -> tuple[str, str]:
    """Compute a portable, traversal-free relative prefix and base label for ``rt_root``."""
    rel_data = _rel_posix(rt_root, data_path)
    if rel_data is not None and _is_safe_relative_manifest_path(rel_data):
        return rel_data, "data_dir"
    rel_install = _rel_posix(rt_root, install_root)
    if rel_install is not None and _is_safe_relative_manifest_path(rel_install):
        return rel_install, "install_root"
    return ".", "runtime_root"


def _join_rel_prefix(prefix: str, child: str) -> str:
    clean_prefix = str(prefix or "").strip().rstrip("/")
    clean_child = str(child or "").strip().lstrip("/")
    if not clean_prefix or clean_prefix == ".":
        return clean_child or "."
    if not clean_child or clean_child == ".":
        return clean_prefix
    return f"{clean_prefix}/{clean_child}"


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


def _sanitize_token(raw: str, default: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("-", str(raw or "").strip().lower()).strip("-_")
    if not cleaned:
        return default
    return cleaned[:24]


def _default_arch_label() -> str:
    mach = (platform.machine() or "").strip().lower()
    if mach in ("amd64", "x86_64", "x64"):
        return "x64"
    if mach in ("x86", "i386", "i686"):
        return "x86"
    if mach in ("arm64", "aarch64"):
        return "arm64"
    return _sanitize_token(mach, "any")


def _infer_install_root_fallback(data_dir: str | Path, install_root: str | Path | None) -> Path:
    if install_root is not None and str(install_root).strip():
        return Path(str(install_root).strip()).expanduser().absolute()
    try:
        from openvts_live.storage.storage_policy import infer_install_root

        return infer_install_root(data_dir)
    except Exception:
        data = Path(data_dir).expanduser().absolute()
        return data.parent if data.name.lower() == "data" else data


def _minimal_system_path(
    base_env: Mapping[str, str],
    *,
    private_dir: str | Path | None = None,
) -> str:
    entries: list[str] = []
    if private_dir is not None and str(private_dir).strip():
        entries.append(os.path.abspath(str(Path(private_dir).expanduser())))
    if os.name == "nt":
        sys_root = ""
        prog_files = ""
        for k, v in base_env.items():
            ku = k.upper()
            if ku in ("SYSTEMROOT", "WINDIR") and str(v).strip() and not sys_root:
                sys_root = str(v).strip()
            elif ku == "PROGRAMFILES" and str(v).strip() and not prog_files:
                prog_files = str(v).strip()
        if not sys_root:
            sys_root = os.environ.get("SYSTEMROOT") or os.environ.get("WINDIR") or r"C:\Windows"
        if not prog_files:
            prog_files = os.environ.get("PROGRAMFILES") or r"C:\Program Files"
        win_dirs = [
            os.path.join(sys_root, "System32"),
            sys_root,
            os.path.join(sys_root, "System32", "Wbem"),
            os.path.join(sys_root, "System32", "WindowsPowerShell", "v1.0"),
        ]
        nvsmi_dir = os.path.join(prog_files, "NVIDIA Corporation", "NVSMI")
        if os.path.isdir(nvsmi_dir):
            win_dirs.append(nvsmi_dir)
        entries.extend(win_dirs)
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


def _pop_case_insensitive(mapping: dict[str, str], keys_upper: frozenset[str]) -> None:
    to_remove = [k for k in mapping if k.upper() in keys_upper]
    for k in to_remove:
        mapping.pop(k, None)


def _set_env_ci(mapping: dict[str, str], key: str, value: str) -> None:
    target_upper = key.upper()
    stale = [k for k in mapping if k.upper() == target_upper and k != key]
    for k in stale:
        mapping.pop(k, None)
    mapping[key] = value


def _atomic_write_json_file(target_path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write JSON to ``target_path`` while preserving prior bytes on failure."""
    parent = target_path.parent
    bad = _find_reparse_ancestor(parent)
    if bad is not None:
        raise ValueError(f"Cannot write JSON under reparse/symlink path: {bad}")
    parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse_or_symlink(target_path):
        raise ValueError(f"Refusing to overwrite symlink/reparse file: {target_path}")

    previous_bytes: bytes | None = None
    if target_path.is_file():
        with contextlib.suppress(OSError):
            previous_bytes = target_path.read_bytes()

    serialized = json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        if previous_bytes is not None:
            with contextlib.suppress(OSError):
                target_path.write_bytes(previous_bytes)
        raise
    return target_path


# ---------------------------------------------------------------------------
# Public roots, configured runtime path resolution, fingerprints & slots
# ---------------------------------------------------------------------------


def voice_runtime_root(data_dir: str | Path) -> Path:
    """Return ``<data_dir>/tts_runtime``."""
    return Path(data_dir).expanduser().absolute() / VOICE_RUNTIME_DIR_NAME


def voice_deps_root_for_runtime(runtime_dir: str | Path) -> Path:
    """Return ``<runtime_dir>/deps`` for an explicit or resolved runtime root."""
    return Path(runtime_dir).expanduser().absolute() / VOICE_DEPS_DIR_NAME


def voice_dependency_manifest_path_for_runtime(runtime_dir: str | Path) -> Path:
    """Return ``<runtime_dir>/deps/voice-dependencies.json``."""
    return voice_deps_root_for_runtime(runtime_dir) / VOICE_DEPENDENCY_MANIFEST_NAME


def voice_deps_root(data_dir: str | Path) -> Path:
    """Return the app-private voice dependency root ``<data_dir>/tts_runtime/deps``."""
    return voice_deps_root_for_runtime(voice_runtime_root(data_dir))


def voice_dependency_manifest_path(data_dir: str | Path) -> Path:
    """Return ``<data_dir>/tts_runtime/deps/voice-dependencies.json``."""
    return voice_dependency_manifest_path_for_runtime(voice_runtime_root(data_dir))


def resolve_voice_runtime_dir(
    data_dir: str | Path,
    *,
    audio_config: Any = None,
    runtime_dir: str | Path | None = None,
    install_root: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the active voice runtime directory without silently replacing explicit settings.

    Returns a JSON-serializable metadata dict containing ``path``, ``source``,
    ``exists``, ``inside_install_root``, ``configured_missing``, ``default_path``,
    ``default_exists``, and ``migration_hint``.
    """
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    default_rt = voice_runtime_root(data_path)

    raw = ""
    source = "default"
    if runtime_dir is not None and str(runtime_dir).strip():
        raw = str(runtime_dir).strip()
        source = "explicit_arg"
    elif audio_config is not None:
        cfg_raw = str(getattr(audio_config, "tts_runtime_dir", "") or "").strip()
        if cfg_raw:
            raw = cfg_raw
            source = "audio_config"

    if raw:
        cand = Path(raw).expanduser()
        if cand.is_absolute():
            resolved = Path(os.path.abspath(str(cand)))
        else:
            resolved = Path(os.path.abspath(str(resolved_install / cand)))
    else:
        resolved = default_rt

    exists = resolved.is_dir()
    default_exists = default_rt.is_dir()
    inside_install_root = _is_within_lexical_and_real(
        resolved, resolved_install
    ) or _is_within_lexical_and_real(resolved, data_path)
    reparse_ancestor = _find_reparse_ancestor(resolved)
    unsafe_reparse = reparse_ancestor is not None
    blocked = bool((not inside_install_root) or unsafe_reparse)
    blocked_reason = (
        "outside_install_root"
        if not inside_install_root
        else ("unsafe_reparse" if unsafe_reparse else "")
    )
    is_custom_path = os.path.normcase(str(resolved)) != os.path.normcase(str(default_rt))
    configured_missing = bool(source != "default" and is_custom_path and not exists)

    migration_hint = ""
    if not inside_install_root:
        if configured_missing and default_exists:
            migration_hint = (
                f"配置的语音运行目录不存在且位于当前安装目录之外（{resolved}），"
                f"只读预检与诊断不会从外部旧路径加载（当前安装目录已存在 {default_rt}）；"
                "请运行 --migrate-storage 迁移存储或手动更新配置"
                "（不会自动改写原配置或创建外部旧目录）。"
            )
        elif configured_missing:
            migration_hint = (
                f"配置的语音运行目录不存在且位于当前安装目录之外（{resolved}），"
                "只读预检与诊断不会从外部旧路径加载；"
                "请运行 --migrate-storage 迁移存储或手动更新配置（不会自动创建外部旧目录）。"
            )
        else:
            migration_hint = (
                f"配置的语音运行目录位于当前安装目录之外（{resolved}），"
                "只读预检与诊断不会从外部旧路径加载，修复模式也不会修改外部目录；"
                "请运行 --migrate-storage 迁移存储或手动更新配置。"
            )
    elif unsafe_reparse:
        migration_hint = (
            f"配置的语音运行目录包含符号链接或目录联接点（{reparse_ancestor}），"
            "只读预检与诊断不会从不安全路径加载；"
            "请改用当前安装目录内的常规目录或运行 --migrate-storage 迁移存储。"
        )
    elif configured_missing:
        if default_exists:
            migration_hint = (
                f"配置的语音运行目录不存在（{resolved}），但当前安装目录已存在 {default_rt}；"
                "请运行 --migrate-storage 迁移存储或手动更新配置（不会自动改写原配置）。"
            )
        else:
            migration_hint = (
                f"配置的语音运行目录不存在（{resolved}）；请确认目录或重新安装对应语音档位。"
            )

    return {
        "path": str(resolved),
        "source": source,
        "raw": raw,
        "exists": exists,
        "inside_install_root": inside_install_root,
        "unsafe_reparse": unsafe_reparse,
        "reparse_ancestor": str(reparse_ancestor) if reparse_ancestor is not None else "",
        "blocked": blocked,
        "blocked_reason": blocked_reason,
        "configured_missing": configured_missing,
        "default_path": str(default_rt),
        "default_exists": default_exists,
        "migration_hint": migration_hint,
    }


def _is_packaged_layout(install_root: Path) -> bool:
    marker = install_root / "runtime" / "app" / "launch_app.py"
    return marker.is_file() and _find_reparse_ancestor(marker) is None


def _is_private_python_expected(install_root: Path) -> tuple[bool, bool]:
    packaged_layout = _is_packaged_layout(install_root)
    py_dir = install_root / "runtime" / "python"
    has_private_py_dir = py_dir.exists() or _is_reparse_or_symlink(py_dir)
    return packaged_layout, bool(packaged_layout or has_private_py_dir)


def resolve_runtime_probe_gate(
    data_dir: str | Path,
    *,
    audio_config: Any = None,
    runtime_dir: str | Path | None = None,
    install_root: str | Path | None = None,
) -> dict[str, Any]:
    """Lightweight read-only gate deciding whether UI/runtime probing must be blocked.

    Combines :func:`resolve_voice_runtime_dir` with cached private-Python
    validation when the install layout expects ``<install>/runtime/python``
    (packaged layout or existing ``runtime/python`` directory). Never runs
    tier probes or writes to disk.
    """
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    rt_meta = resolve_voice_runtime_dir(
        data_path,
        audio_config=audio_config,
        runtime_dir=runtime_dir,
        install_root=resolved_install,
    )
    rt_blocked = bool(rt_meta.get("blocked"))
    rt_blocked_reason = str(rt_meta.get("blocked_reason") or "")
    migration_hint = str(rt_meta.get("migration_hint") or "").strip()
    if rt_blocked and not migration_hint:
        migration_hint = (
            f"配置的语音运行目录不受当前安装目录允许（{rt_meta.get('path', '')}）；"
            "请运行 --migrate-storage 迁移存储或手动更新配置。"
        )

    packaged_layout, private_python_expected = _is_private_python_expected(resolved_install)
    if private_python_expected:
        private_py = _check_private_python(resolved_install)
    else:
        default_name = "python.exe" if os.name == "nt" else "python"
        default_cand = resolved_install / "runtime" / "python" / default_name
        private_py = {
            "status": STATUS_UNVERIFIED,
            "valid": False,
            "exists": False,
            "state": "not_expected",
            "path": str(default_cand),
            "relative_base": "install_root",
            "relative_path": _rel_posix(default_cand, resolved_install)
            or f"runtime/python/{default_name}",
            "reason_zh": "",
            "repair_hint": "",
            "probe_detail": "",
        }

    private_py_valid = (
        bool(private_py.get("valid"))
        if "valid" in private_py
        else (private_py.get("status") == STATUS_PASS)
    )
    private_py_blocked = bool(private_python_expected and not private_py_valid)
    blocked = bool(rt_blocked or private_py_blocked)

    if rt_blocked:
        blocked_reason = rt_blocked_reason or "outside_install_root"
        repair_hint = str(private_py.get("repair_hint") or "").strip() if private_py_blocked else ""
        hint_zh = migration_hint
    elif private_py_blocked:
        py_state = str(private_py.get("state") or "")
        blocked_reason = (
            "private_python_missing" if py_state == "missing" else "private_python_invalid"
        )
        migration_hint = ""
        repair_hint = str(private_py.get("repair_hint") or _PRIVATE_PYTHON_REPAIR_HINT_ZH).strip()
        hint_zh = repair_hint
    else:
        blocked_reason = ""
        repair_hint = ""
        hint_zh = migration_hint

    return {
        "blocked": blocked,
        "blocked_reason": blocked_reason,
        "migration_hint": migration_hint,
        "repair_hint": repair_hint,
        "hint_zh": hint_zh,
        "path": str(rt_meta.get("path") or ""),
        "runtime": rt_meta,
        "private_python": private_py,
        "packaged_layout": packaged_layout,
        "private_python_expected": private_python_expected,
    }


def component_fingerprint(
    *,
    version: str = "",
    arch: str = "",
    backend: str = "",
    sha256: str = "",
    extra: str = "",
) -> str:
    """Return a deterministic short hex fingerprint for component slot sharing/partitioning."""
    payload = {
        "version": str(version or "").strip(),
        "arch": str(arch or "").strip().lower(),
        "backend": str(backend or "").strip().lower(),
        "sha256": str(sha256 or "").strip().lower(),
        "extra": str(extra or "").strip(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _validate_component_id(component_id: str) -> str:
    comp_raw = str(component_id or "").strip()
    if (
        not comp_raw
        or ".." in comp_raw
        or "/" in comp_raw
        or "\\" in comp_raw
        or ":" in comp_raw
        or not _SAFE_COMPONENT_ID_RE.match(comp_raw)
    ):
        raise ValueError(f"Invalid voice dependency component_id: {component_id!r}")
    return comp_raw


def resolve_runtime_component_slot(
    runtime_dir: str | Path,
    component_id: str,
    *,
    version: str = "",
    arch: str = "",
    backend: str = "",
    sha256: str = "",
    extra: str = "",
    create: bool = False,
) -> Path:
    """Resolve an isolated slot under ``<runtime_dir>/deps/<component_id>/<arch>-<backend>-<fp>``.

    Rejects path traversal, drive letters, unsafe characters, and symlink/reparse ancestors.
    """
    comp_raw = _validate_component_id(component_id)
    deps_root = voice_deps_root_for_runtime(runtime_dir)
    bad_root = _find_reparse_ancestor(deps_root)
    if bad_root is not None:
        raise ValueError(f"Voice deps root contains symlink or reparse point: {bad_root}")

    safe_arch = _sanitize_token(arch, "any")
    safe_backend = _sanitize_token(backend, "default")
    fp = component_fingerprint(
        version=version,
        arch=arch,
        backend=backend,
        sha256=sha256,
        extra=extra,
    )
    slot_name = f"{safe_arch}-{safe_backend}-{fp}"
    slot = deps_root / comp_raw / slot_name

    if not _is_within(slot, deps_root):
        raise ValueError(f"Resolved component slot escapes voice deps root: {slot}")

    bad_slot = _find_reparse_ancestor(slot)
    if bad_slot is not None:
        raise ValueError(f"Resolved component slot contains symlink or reparse point: {bad_slot}")

    if create:
        slot.mkdir(parents=True, exist_ok=True)
        if _is_reparse_or_symlink(slot) or not _is_within(slot, deps_root):
            raise ValueError(f"Created component slot failed containment verification: {slot}")

    return slot


def resolve_component_slot(
    data_dir: str | Path,
    component_id: str,
    *,
    version: str = "",
    arch: str = "",
    backend: str = "",
    sha256: str = "",
    extra: str = "",
    create: bool = False,
) -> Path:
    """Resolve an isolated slot under ``<data_dir>/tts_runtime/deps/<component_id>/<slot>``."""
    return resolve_runtime_component_slot(
        voice_runtime_root(data_dir),
        component_id,
        version=version,
        arch=arch,
        backend=backend,
        sha256=sha256,
        extra=extra,
        create=create,
    )


def component_slot_payload_dir(slot_dir: str | Path, *, payload_subdir: str = "payload") -> Path:
    """Return the payload directory inside a resolved component slot."""
    slot = Path(slot_dir).expanduser().absolute()
    sub = str(payload_subdir or "").strip()
    if not sub or sub == ".":
        return slot
    if not _is_safe_relative_manifest_path(sub):
        raise ValueError(f"Unsafe payload_subdir: {payload_subdir!r}")
    payload = slot / sub
    if not _is_within(payload, slot):
        raise ValueError(f"Payload directory escapes slot: {payload}")
    return payload


def write_component_slot_metadata(
    slot_dir: str | Path,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically write ``slot.json`` inside a component slot directory."""
    slot = Path(slot_dir).expanduser().absolute()
    payload = dict(metadata)
    payload.setdefault("schema_version", VOICE_ENV_SCHEMA_VERSION)
    payload["updated_at"] = _utc_now_iso()
    return _atomic_write_json_file(slot / "slot.json", payload)


def activate_component_slot(
    runtime_dir: str | Path,
    component_id: str,
    slot_dir: str | Path,
    *,
    payload_subdir: str = "payload",
    fingerprint: str = "",
    arch: str = "",
    backend: str = "",
    version: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``slot.json`` and atomically update ``<runtime_dir>/deps/<component_id>/current.json``.

    Stores strictly relative paths and preserves any existing valid ``current.json`` on error.
    """
    comp_raw = _validate_component_id(component_id)
    deps_root = voice_deps_root_for_runtime(runtime_dir)
    comp_root = deps_root / comp_raw
    slot = Path(slot_dir).expanduser().absolute()
    if not _is_within(slot, comp_root) or slot == comp_root:
        raise ValueError(f"Slot escapes component root: {slot}")
    bad = _find_reparse_ancestor(slot)
    if bad is not None:
        raise ValueError(f"Slot contains symlink or reparse point: {bad}")

    payload_dir = component_slot_payload_dir(slot, payload_subdir=payload_subdir)
    if not payload_dir.is_dir() or _is_reparse_or_symlink(payload_dir):
        raise ValueError(f"Component slot payload directory missing or unsafe: {payload_dir}")

    slot_rel = _rel_posix(slot, comp_root)
    payload_rel = _rel_posix(payload_dir, comp_root)
    if (
        not slot_rel
        or not payload_rel
        or not _is_safe_relative_manifest_path(slot_rel)
        or not _is_safe_relative_manifest_path(payload_rel)
    ):
        raise ValueError(f"Failed to compute safe relative slot paths for {slot}")

    slot_meta: dict[str, Any] = {
        "schema_version": VOICE_ENV_SCHEMA_VERSION,
        "component_id": comp_raw,
        "slot": slot_rel,
        "payload_subdir": str(payload_subdir or "payload"),
        "fingerprint": str(fingerprint or ""),
        "arch": str(arch or ""),
        "backend": str(backend or ""),
        "version": str(version or ""),
    }
    if metadata:
        for k, v in metadata.items():
            if k not in slot_meta:
                slot_meta[k] = v
    write_component_slot_metadata(slot, slot_meta)

    pointer_payload: dict[str, Any] = {
        "schema_version": VOICE_ENV_SCHEMA_VERSION,
        "component_id": comp_raw,
        "slot": slot_rel,
        "payload_rel": payload_rel,
        "fingerprint": str(fingerprint or ""),
        "arch": str(arch or ""),
        "backend": str(backend or ""),
        "version": str(version or ""),
        "updated_at": _utc_now_iso(),
    }
    return _atomic_write_json_file(comp_root / "current.json", pointer_payload)


def locate_active_component_slot(
    runtime_dir: str | Path,
    component_id: str,
) -> dict[str, Any] | None:
    """Return active slot metadata and verified paths for ``component_id``, or ``None``."""
    try:
        comp_raw = _validate_component_id(component_id)
    except ValueError:
        return None
    rt_root = Path(runtime_dir).expanduser().absolute()
    deps_root = voice_deps_root_for_runtime(rt_root)
    comp_root = deps_root / comp_raw
    pointer_path = comp_root / "current.json"
    if not pointer_path.is_file() or _find_reparse_ancestor(pointer_path) is not None:
        return None
    try:
        parsed = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    slot_rel = str(parsed.get("slot") or "").strip()
    payload_rel = str(parsed.get("payload_rel") or "").strip()
    if (
        not slot_rel
        or not payload_rel
        or not _is_safe_relative_manifest_path(slot_rel)
        or not _is_safe_relative_manifest_path(payload_rel)
    ):
        return None
    slot_dir = (comp_root / slot_rel).absolute()
    payload_dir = (comp_root / payload_rel).absolute()
    if not _is_within(slot_dir, comp_root) or not _is_within(payload_dir, comp_root):
        return None
    if not payload_dir.is_dir():
        return None
    if _find_reparse_ancestor(payload_dir) is not None:
        return None

    slot_meta: dict[str, Any] = {}
    slot_meta_path = slot_dir / "slot.json"
    if slot_meta_path.is_file() and _find_reparse_ancestor(slot_meta_path) is None:
        with contextlib.suppress(OSError, json.JSONDecodeError):
            raw_meta = json.loads(slot_meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict):
                slot_meta = raw_meta

    return {
        "component_id": comp_raw,
        "slot_name": slot_rel,
        "slot_dir": slot_dir,
        "payload_dir": payload_dir,
        "relative_slot_path": f"{VOICE_DEPS_DIR_NAME}/{comp_raw}/{slot_rel}",
        "relative_payload_path": f"{VOICE_DEPS_DIR_NAME}/{comp_raw}/{payload_rel}",
        "fingerprint": str(parsed.get("fingerprint") or slot_meta.get("fingerprint") or ""),
        "arch": str(parsed.get("arch") or slot_meta.get("arch") or ""),
        "backend": str(parsed.get("backend") or slot_meta.get("backend") or ""),
        "version": str(parsed.get("version") or slot_meta.get("version") or ""),
        "metadata": slot_meta,
    }


def discover_runtime_dep_slots(
    runtime_dir: str | Path,
    *,
    relative_prefix: str = VOICE_RUNTIME_DIR_NAME,
) -> list[dict[str, Any]]:
    """Discover all valid active dependency slots under ``<runtime_dir>/deps``."""
    deps_root = voice_deps_root_for_runtime(runtime_dir)
    if not deps_root.is_dir() or _find_reparse_ancestor(deps_root) is not None:
        return []
    found: list[dict[str, Any]] = []
    with contextlib.suppress(OSError):
        for entry in sorted(deps_root.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir() or _is_reparse_or_symlink(entry):
                continue
            active = locate_active_component_slot(runtime_dir, entry.name)
            if active is None:
                continue
            found.append(
                {
                    "id": f"slot:{active['component_id']}",
                    "component_id": active["component_id"],
                    "category": "dependency_slot",
                    "status": STATUS_PASS,
                    "slot": active["slot_name"],
                    "relative_path": _join_rel_prefix(
                        relative_prefix, active["relative_payload_path"]
                    ),
                    "fingerprint": active["fingerprint"],
                    "arch": active["arch"],
                    "backend": active["backend"],
                    "version": active["version"],
                }
            )
    return found


# ---------------------------------------------------------------------------
# Private NLTK dictionary validation (stdlib-only)
# ---------------------------------------------------------------------------


def _dir_has_nonempty_file(directory: Path) -> bool:
    if not directory.is_dir() or _find_reparse_ancestor(directory) is not None:
        return False
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink() or _is_reparse_or_symlink(entry.path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif (
                    entry.is_file(follow_symlinks=False)
                    and entry.stat(follow_symlinks=False).st_size > 0
                ):
                    return True
            except OSError:
                continue
    return False


def check_private_nltk_data(runtime_dir: str | Path) -> dict[str, Any]:
    """Verify required NLTK dictionaries exist non-empty under ``<runtime_dir>/nltk_data``.

    Strictly stdlib-only and never consults ``HOME`` / ``USERPROFILE`` caches.
    """
    rt_root = Path(runtime_dir).expanduser().absolute()
    nltk_dir = rt_root / "nltk_data"
    exists = nltk_dir.is_dir() and _find_reparse_ancestor(nltk_dir) is None
    found: list[str] = []
    missing: list[str] = []
    for rel in _REQUIRED_NLTK_RESOURCES:
        res_dir = nltk_dir / rel
        res_zip = nltk_dir / f"{rel}.zip"
        has_dir = exists and _dir_has_nonempty_file(res_dir)
        has_zip = False
        if exists and not has_dir and res_zip.is_file() and _find_reparse_ancestor(res_zip) is None:
            with contextlib.suppress(OSError):
                has_zip = res_zip.stat().st_size > 0
        if has_dir or has_zip:
            found.append(rel)
        else:
            missing.append(rel)
    ok = len(missing) == 0
    reason_zh = (
        ""
        if ok
        else (
            f"应用私有 NLTK 词典缺失（{', '.join(missing)}），"
            "请修复语音运行时中的私有 nltk_data（不回退到用户目录缓存）。"
        )
    )
    return {
        "ok": ok,
        "ready": ok,
        "nltk_data_dir": str(nltk_dir),
        "exists": exists,
        "required": list(_REQUIRED_NLTK_RESOURCES),
        "found": found,
        "missing": missing,
        "reason_zh": reason_zh,
    }


# ---------------------------------------------------------------------------
# Environment sanitization & isolated Python probing
# ---------------------------------------------------------------------------


def sanitize_dependency_env(
    data_dir: str | Path,
    env: Mapping[str, str] | None = None,
    *,
    private_dir: str | Path | None = None,
    runtime_dir: str | Path | None = None,
) -> dict[str, str]:
    """Return a sanitized copy of ``env`` confined to app-private directories.

    Never mutates the caller's mapping. Strips global/user Python and pip redirect
    variables, sets ``PYTHONNOUSERSITE=1``, isolates ``HOME``/``USERPROFILE``/
    ``APPDATA``/``LOCALAPPDATA``/``XDG_CONFIG_HOME`` under app-private ``private_home``,
    applies app-private cache/model/deps overrides from ``storage_policy``, and
    replaces ``PATH`` with a minimal system plus optional ``private_dir`` PATH.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    cleaned: dict[str, str] = {str(k): str(v) for k, v in source.items()}
    data_path = Path(data_dir).expanduser().absolute()
    rt_root = (
        Path(runtime_dir).expanduser().absolute()
        if runtime_dir is not None and str(runtime_dir).strip()
        else voice_runtime_root(data_path)
    )

    # Apply app-private cache/HF/NLTK/torch/XDG/temp overrides via storage_policy.
    try:
        from openvts_live.storage.storage_policy import (
            resolve_storage_paths,
            storage_env_overrides,
        )

        paths = resolve_storage_paths(data_path)
        overrides = storage_env_overrides(paths)
        for key, value in overrides.items():
            _set_env_ci(cleaned, key, value)
    except Exception:
        hf_home = rt_root / "hf_cache"
        cache = data_path / "cache"
        fallback_overrides = {
            "TEMP": str(data_path / "temp"),
            "TMP": str(data_path / "temp"),
            "TMPDIR": str(data_path / "temp"),
            "HF_HOME": str(hf_home),
            "HF_HUB_CACHE": str(hf_home / "hub"),
            "HUGGINGFACE_HUB_CACHE": str(hf_home / "hub"),
            "TRANSFORMERS_CACHE": str(hf_home / "hub"),
            "NLTK_DATA": str(rt_root / "nltk_data"),
            "TORCH_HOME": str(cache / "torch"),
            "MODELSCOPE_CACHE": str(cache / "modelscope"),
            "XDG_CACHE_HOME": str(cache / "xdg" / "cache"),
            "XDG_DATA_HOME": str(cache / "xdg" / "data"),
            "OPENVTS_VOICE_DEPS_DIR": str(rt_root / VOICE_DEPS_DIR_NAME),
        }
        for key, value in fallback_overrides.items():
            _set_env_ci(cleaned, key, value)

    # Ensure explicit runtime_dir overrides NLTK/HF/deps consistently.
    hf_home = rt_root / "hf_cache"
    _set_env_ci(cleaned, "HF_HOME", str(hf_home))
    _set_env_ci(cleaned, "HF_HUB_CACHE", str(hf_home / "hub"))
    _set_env_ci(cleaned, "HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    _set_env_ci(cleaned, "TRANSFORMERS_CACHE", str(hf_home / "hub"))
    _set_env_ci(cleaned, "NLTK_DATA", str(rt_root / "nltk_data"))
    _set_env_ci(cleaned, "OPENVTS_VOICE_DEPS_DIR", str(voice_deps_root_for_runtime(rt_root)))

    # Isolate HOME / USERPROFILE / APPDATA / LOCALAPPDATA / XDG_CONFIG_HOME.
    private_home = rt_root / "private_home"
    _set_env_ci(cleaned, "HOME", str(private_home))
    _set_env_ci(cleaned, "USERPROFILE", str(private_home))
    _set_env_ci(cleaned, "APPDATA", str(private_home / "AppData" / "Roaming"))
    _set_env_ci(cleaned, "LOCALAPPDATA", str(private_home / "AppData" / "Local"))
    _set_env_ci(cleaned, "XDG_CONFIG_HOME", str(private_home / ".config"))

    # Strip Python/pip redirection variables (including PYTHONUSERBASE set by overrides).
    _pop_case_insensitive(cleaned, _STRIPPED_ENV_KEYS_UPPER)
    _set_env_ci(cleaned, "PYTHONNOUSERSITE", "1")
    _set_env_ci(
        cleaned,
        "PATH",
        _minimal_system_path(source, private_dir=private_dir),
    )
    return cleaned


_PYTHON_PROBE_SCRIPT = (
    "import importlib, importlib.metadata, json, os, sys\n"
    "try:\n"
    "    if hasattr(sys.stdout, 'reconfigure'):\n"
    "        sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
    "except Exception:\n"
    "    pass\n"
    "def _within(p, root):\n"
    "    try:\n"
    "        pa = os.path.normcase(os.path.abspath(str(p)))\n"
    "        ra = os.path.normcase(os.path.abspath(str(root)))\n"
    "        return pa == ra or os.path.commonpath([pa, ra]) == ra\n"
    "    except Exception:\n"
    "        return False\n"
    "allowed_root = os.environ.pop('OPENVTS_PROBE_ALLOWED_ROOT', '').strip()\n"
    "extra_raw = os.environ.pop('OPENVTS_PROBE_EXTRA_SYS_PATH', '').strip()\n"
    "nltk_dir = os.environ.pop('OPENVTS_PROBE_NLTK_DATA_DIR', '').strip()\n"
    "if allowed_root:\n"
    "    kept_finders = []\n"
    "    for f in list(sys.meta_path):\n"
    "        cls_name = type(f).__name__.lower()\n"
    "        mod_name = str(getattr(type(f), '__module__', '') or '').lower()\n"
    "        is_editable = ('editable' in cls_name or 'editable' in mod_name)\n"
    "        if not is_editable:\n"
    "            kept_finders.append(f)\n"
    "            continue\n"
    "        mapping = getattr(f, 'MAPPING', None) or getattr(f, '_mapping', None)\n"
    "        if isinstance(mapping, dict) and mapping:\n"
    "            vals = [str(v) for v in mapping.values() if v]\n"
    "            if vals and all(_within(v, allowed_root) for v in vals):\n"
    "                kept_finders.append(f)\n"
    "            continue\n"
    "        ffile = getattr(sys.modules.get(getattr(type(f), '__module__', '')), '__file__', '')\n"
    "        if ffile and _within(ffile, allowed_root):\n"
    "            kept_finders.append(f)\n"
    "    sys.meta_path[:] = kept_finders\n"
    "    importlib.invalidate_caches()\n"
    "if extra_raw:\n"
    "    try:\n"
    "        extras = json.loads(extra_raw)\n"
    "    except Exception:\n"
    "        extras = []\n"
    "    for p in reversed(extras):\n"
    "        if not isinstance(p, str) or not os.path.isdir(p):\n"
    "            continue\n"
    "        if allowed_root and not _within(p, allowed_root):\n"
    "            continue\n"
    "        if p not in sys.path:\n"
    "            sys.path.insert(0, p)\n"
    "    importlib.invalidate_caches()\n"
    "if nltk_dir:\n"
    "    os.environ['NLTK_DATA'] = nltk_dir\n"
    "    try:\n"
    "        import nltk\n"
    "        if hasattr(nltk, 'data') and hasattr(nltk.data, 'path'):\n"
    "            nltk.data.path = [nltk_dir]\n"
    "    except Exception:\n"
    "        pass\n"
    "mods = sys.argv[1:]\n"
    "versions = {}\n"
    "module_files = {}\n"
    "module_paths = {}\n"
    "errors = {}\n"
    "providers = []\n"
    "torch_gpu = {}\n"
    "for name in mods:\n"
    "    try:\n"
    "        m = importlib.import_module(name)\n"
    "        ver = getattr(m, '__version__', None)\n"
    "        if not ver:\n"
    "            try:\n"
    "                ver = importlib.metadata.version(name)\n"
    "            except Exception:\n"
    "                ver = 'unknown'\n"
    "        versions[name] = str(ver)\n"
    "        mfile = getattr(m, '__file__', None)\n"
    "        module_files[name] = str(mfile) if mfile else ''\n"
    "        mpath = getattr(m, '__path__', None)\n"
    "        module_paths[name] = [str(x) for x in mpath] if mpath is not None else []\n"
    "    except Exception as exc:\n"
    "        errors[name] = f'{type(exc).__name__}: {exc}'\n"
    "try:\n"
    "    ort = sys.modules.get('onnxruntime')\n"
    "    if ort is None and 'onnxruntime' in mods and 'onnxruntime' not in errors:\n"
    "        ort = importlib.import_module('onnxruntime')\n"
    "    if ort is not None and hasattr(ort, 'get_available_providers'):\n"
    "        providers = [str(p) for p in ort.get_available_providers()]\n"
    "except Exception as exc:\n"
    "    errors.setdefault('onnxruntime_providers', f'{type(exc).__name__}: {exc}')\n"
    "try:\n"
    "    t_mod = sys.modules.get('torch')\n"
    "    if t_mod is not None:\n"
    "        hip_v = str(getattr(getattr(t_mod, 'version', None), 'hip', None) or '')\n"
    "        cuda_v = str(getattr(getattr(t_mod, 'version', None), 'cuda', None) or '')\n"
    "        cuda_m = getattr(t_mod, 'cuda', None)\n"
    "        cuda_ok = bool(cuda_m is not None and callable(getattr(cuda_m, 'is_available', None)) and cuda_m.is_available())\n"
    "        dev_cnt = 0\n"
    "        dev_name = ''\n"
    "        if cuda_ok:\n"
    "            try:\n"
    "                dev_cnt = int(cuda_m.device_count())\n"
    "                if dev_cnt > 0:\n"
    "                    dev_name = str(cuda_m.get_device_name(0))\n"
    "            except Exception:\n"
    "                pass\n"
    "        dml_ok = False\n"
    "        try:\n"
    "            import torch_directml as _dml\n"
    "            dml_ok = bool(callable(getattr(_dml, 'is_available', None)) and _dml.is_available())\n"
    "        except Exception:\n"
    "            pass\n"
    "        if cuda_ok and hip_v:\n"
    "            t_be = 'rocm'\n"
    "        elif cuda_ok:\n"
    "            t_be = 'cuda'\n"
    "        elif dml_ok:\n"
    "            t_be = 'directml'\n"
    "        else:\n"
    "            t_be = 'cpu'\n"
    "        torch_gpu = {\n"
    "            'available': bool(cuda_ok or dml_ok),\n"
    "            'backend': t_be,\n"
    "            'cuda_available': cuda_ok,\n"
    "            'cuda_version': cuda_v,\n"
    "            'hip_version': hip_v,\n"
    "            'device_count': dev_cnt,\n"
    "            'device_name': dev_name,\n"
    "            'directml_available': dml_ok,\n"
    "        }\n"
    "except Exception as exc:\n"
    "    torch_gpu = {'available': False, 'backend': 'cpu', 'error': f'{type(exc).__name__}: {exc}'}\n"
    "payload = {\n"
    "    'modules': versions,\n"
    "    'module_files': module_files,\n"
    "    'module_paths': module_paths,\n"
    "    'errors': errors,\n"
    "    'providers': providers,\n"
    "    'torch_gpu': torch_gpu,\n"
    "    'sys_executable': sys.executable,\n"
    "    'sys_prefix': sys.prefix,\n"
    "    'sys_path': list(sys.path),\n"
    "}\n"
    f"print({_PROBE_SENTINEL!r} + json.dumps(payload, ensure_ascii=True))\n"
)


def probe_python_runtime(
    python_exe: str | Path,
    modules: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
    data_dir: str | Path | None = None,
    extra_sys_path: Sequence[str | Path] | None = None,
    allowed_module_root: str | Path | None = None,
    nltk_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run an isolated ``python -I`` subprocess to verify module imports, origins, and ORT."""
    exe_path = Path(python_exe).expanduser()
    requested = [str(m).strip() for m in modules if str(m).strip()]
    base_result: dict[str, Any] = {
        "ok": False,
        "modules": {},
        "module_files": {},
        "module_paths": {},
        "origin_errors": {},
        "errors": {},
        "sys_path": [],
        "providers": [],
        "torch_gpu": {},
        "python_exe": str(exe_path),
        "sys_executable": "",
        "sys_prefix": "",
        "returncode": None,
    }
    if not exe_path.is_file():
        base_result["errors"]["python_exe"] = f"Interpreter not found: {exe_path}"
        return base_result

    if data_dir is not None:
        child_env = sanitize_dependency_env(
            data_dir,
            env=env,
            private_dir=exe_path.parent,
        )
    else:
        source = os.environ if env is None else env
        child_env = {str(k): str(v) for k, v in source.items()}
        _pop_case_insensitive(child_env, _STRIPPED_ENV_KEYS_UPPER)
        _set_env_ci(child_env, "PYTHONNOUSERSITE", "1")
        _set_env_ci(
            child_env,
            "PATH",
            _minimal_system_path(source, private_dir=exe_path.parent),
        )

    allowed_root_path: Path | None = None
    if allowed_module_root is not None and str(allowed_module_root).strip():
        allowed_root_path = Path(str(allowed_module_root).strip()).expanduser().absolute()
        child_env["OPENVTS_PROBE_ALLOWED_ROOT"] = str(allowed_root_path)

    if extra_sys_path:
        validated_extras: list[str] = []
        for raw_p in extra_sys_path:
            if not raw_p or not str(raw_p).strip():
                continue
            cand = Path(str(raw_p).strip()).expanduser().absolute()
            if not cand.is_dir() or _find_reparse_ancestor(cand) is not None:
                continue
            if allowed_root_path is not None and not _is_within(cand, allowed_root_path):
                continue
            validated_extras.append(str(cand))
        if validated_extras:
            child_env["OPENVTS_PROBE_EXTRA_SYS_PATH"] = json.dumps(
                validated_extras, ensure_ascii=True
            )

    if nltk_data_dir is not None and str(nltk_data_dir).strip():
        nltk_abs = str(Path(str(nltk_data_dir).strip()).expanduser().absolute())
        child_env["OPENVTS_PROBE_NLTK_DATA_DIR"] = nltk_abs
        _set_env_ci(child_env, "NLTK_DATA", nltk_abs)

    cmd = [str(exe_path), "-I", "-c", _PYTHON_PROBE_SCRIPT, *requested]
    run_kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": float(timeout),
        "env": child_env,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except subprocess.TimeoutExpired:
        base_result["errors"]["timeout"] = f"Probe timed out after {timeout}s"
        return base_result
    except OSError as exc:
        base_result["errors"]["os_error"] = str(exc)
        return base_result

    base_result["returncode"] = proc.returncode
    parsed: dict[str, Any] | None = None
    stdout_text = proc.stdout or ""
    for line in reversed(stdout_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith(_PROBE_SENTINEL):
            raw_json = stripped[len(_PROBE_SENTINEL) :].strip()
            with contextlib.suppress(json.JSONDecodeError, ValueError):
                candidate = json.loads(raw_json)
                if isinstance(candidate, dict):
                    parsed = candidate
                    break
    if parsed is None and stdout_text.strip():
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            candidate = json.loads(stdout_text.strip())
            if isinstance(candidate, dict):
                parsed = candidate

    if parsed is None:
        stderr_snippet = (proc.stderr or "").strip()[:500]
        base_result["errors"]["probe"] = (
            stderr_snippet or f"Subprocess exited with code {proc.returncode} without JSON output"
        )
        return base_result

    mods_out = parsed.get("modules") if isinstance(parsed.get("modules"), dict) else {}
    mod_files_out = (
        parsed.get("module_files") if isinstance(parsed.get("module_files"), dict) else {}
    )
    mod_paths_out = (
        parsed.get("module_paths") if isinstance(parsed.get("module_paths"), dict) else {}
    )
    errs_out = dict(parsed.get("errors")) if isinstance(parsed.get("errors"), dict) else {}
    sys_path_out = parsed.get("sys_path") if isinstance(parsed.get("sys_path"), list) else []
    providers_out = parsed.get("providers") if isinstance(parsed.get("providers"), list) else []
    torch_gpu_out = parsed.get("torch_gpu") if isinstance(parsed.get("torch_gpu"), dict) else {}

    origin_errors: dict[str, str] = {}
    if allowed_root_path is not None:
        for name in requested:
            if name not in mods_out:
                continue
            mfile = str(mod_files_out.get(name) or "").strip()
            mpaths = [
                str(p).strip()
                for p in (mod_paths_out.get(name) or [])
                if str(p).strip()
            ]
            origins: list[str] = []
            if mfile:
                origins.append(mfile)
            origins.extend(mpaths)
            for orig in origins:
                if not _is_within(orig, allowed_root_path) or _find_reparse_ancestor(orig):
                    msg = f"Module '{name}' resolved outside allowed root ({orig})"
                    origin_errors[name] = msg
                    errs_out[f"origin:{name}"] = msg
                    break

    all_loaded = all(name in mods_out for name in requested)
    ok = bool(proc.returncode == 0 and all_loaded and not errs_out and not origin_errors)

    base_result.update(
        {
            "ok": ok,
            "modules": {str(k): str(v) for k, v in mods_out.items()},
            "module_files": {str(k): str(v) for k, v in mod_files_out.items()},
            "module_paths": {
                str(k): [str(x) for x in v] if isinstance(v, list) else []
                for k, v in mod_paths_out.items()
            },
            "origin_errors": origin_errors,
            "errors": {str(k): str(v) for k, v in errs_out.items()},
            "sys_path": [str(p) for p in sys_path_out],
            "providers": [str(p) for p in providers_out],
            "torch_gpu": dict(torch_gpu_out),
            "sys_executable": str(parsed.get("sys_executable") or ""),
            "sys_prefix": str(parsed.get("sys_prefix") or ""),
        }
    )
    return base_result


# ---------------------------------------------------------------------------
# CosyVoice3 backend evaluator & CLI probe
# ---------------------------------------------------------------------------


def _parse_cosyvoice3_backends_output(text: str) -> list[dict[str, str]]:
    """Parse ``cosyvoice-cli --list-backends`` output independently of engine internals."""
    entries: list[dict[str, str]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.lower().startswith(("available", "backends", "name")):
            continue
        if ":" in s:
            name, desc = s.split(":", 1)
            entries.append({"name": name.strip(), "description": desc.strip()})
        elif " - " in s:
            name, desc = s.split(" - ", 1)
            entries.append({"name": name.strip(), "description": desc.strip()})
        else:
            parts = s.split(None, 1)
            entries.append({"name": parts[0], "description": parts[1] if len(parts) > 1 else ""})
    return entries


def _classify_backend_entries(entries: Sequence[Mapping[str, Any]]) -> set[str]:
    found: set[str] = set()
    for entry in entries:
        name = str(entry.get("name") or "").strip().lower()
        desc = str(entry.get("description") or "").strip().lower()
        combined = f"{name} {desc}"
        if "vulkan" in combined or name in ("vk", "ggml-vulkan"):
            found.add("vulkan")
        elif "cuda" in combined or name in ("ggml-cuda",):
            found.add("cuda")
        elif "cpu" in combined or name in ("ggml-cpu",):
            found.add("cpu")
    return found


def _inspect_local_gpu_hardware(
    hardware_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize the current machine's discrete GPU vendor & TTS GPU support."""
    try:
        from openvts_live.storage.hardware import probe_hardware

        hw = dict(hardware_report) if isinstance(hardware_report, Mapping) else probe_hardware()
    except Exception:
        hw = {}
    best_gpu = hw.get("best_gpu")
    adapters = [
        a
        for a in (hw.get("adapters") or [])
        if isinstance(a, Mapping) and not a.get("is_virtual_filtered")
    ]
    vendors: set[str] = set()
    has_discrete = False
    for a in adapters:
        if a.get("is_discrete"):
            has_discrete = True
            v = str(a.get("vendor") or "").strip().upper()
            if v:
                vendors.add(v)
    if isinstance(best_gpu, Mapping) and not best_gpu.get("is_virtual_filtered"):
        v = str(best_gpu.get("vendor") or "").strip().upper()
        if best_gpu.get("is_discrete") or hw.get("gpu_supported"):
            has_discrete = True
            if v:
                vendors.add(v)
    gpu_supported = bool(hw.get("gpu_supported", False))
    return {
        "report": hw,
        "gpu_supported": gpu_supported,
        "gpu_support_reason": str(hw.get("gpu_support_reason") or "").strip(),
        "has_discrete_gpu": bool(has_discrete or gpu_supported),
        "has_nvidia": "NVIDIA" in vendors,
        "has_amd": "AMD" in vendors,
        "vendors": sorted(vendors),
    }


def evaluate_cosyvoice3_backend(
    status: Mapping[str, Any],
    *,
    requested_backend: str = "vulkan",
    entries: Sequence[Mapping[str, Any]] | None = None,
    hardware_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure evaluation of CosyVoice3 GGML backend readiness (CPU vs Vulkan/CUDA)."""
    req = str(requested_backend or status.get("ggml_backend") or "vulkan").strip().lower()
    if req not in ("vulkan", "cuda", "cpu"):
        req = "vulkan"

    runtime_ready = bool(status.get("runtime_ready", status.get("ready", False)))
    model_ready = bool(status.get("model_ready", True))
    frontend_ready = bool(status.get("frontend_ready", True))

    available: set[str] = set()
    parsed_entries: list[dict[str, str]] = []
    hw_mismatch_reason = ""
    if entries is not None:
        parsed_entries = [
            {
                "name": str(e.get("name") or "").strip(),
                "description": str(e.get("description") or "").strip(),
            }
            for e in entries
            if isinstance(e, Mapping)
        ]
        available = _classify_backend_entries(parsed_entries)
    else:
        hw_info = _inspect_local_gpu_hardware(hardware_report)
        if runtime_ready:
            available.add("cpu")
        if bool(status.get("has_vulkan_dll")):
            if hw_info["has_discrete_gpu"]:
                available.add("vulkan")
            elif req == "vulkan":
                hw_mismatch_reason = (
                    "检测到 ggml-vulkan.dll，但当前机器为纯 CPU 环境（无可用独立显卡），"
                    "不可按 Vulkan GPU 就绪报告。"
                )
        if bool(status.get("has_cuda_dll")):
            if hw_info["has_nvidia"]:
                available.add("cuda")
            elif req == "cuda":
                hw_mismatch_reason = (
                    "检测到 ggml-cuda.dll，但当前机器未检测到 NVIDIA 显卡（可能为 AMD 显卡或纯 CPU），"
                    "不可按 CUDA GPU 就绪报告。"
                )

    avail_sorted = sorted(available)
    base_runtime_present = bool(runtime_ready or available)

    if not base_runtime_present or not model_ready or not frontend_ready:
        missing_parts: list[str] = []
        if not base_runtime_present:
            missing_parts.append("GGML 运行时文件")
        if not model_ready:
            missing_parts.append("GGUF 模型权重")
        if not frontend_ready:
            missing_parts.append("前端 ONNX 文件")
        return {
            "status": STATUS_MISSING,
            "requested_backend": req,
            "active_backend": "none",
            "available_backends": avail_sorted,
            "entries": parsed_entries,
            "reason_zh": f"CosyVoice3 缺少必要组件：{'、'.join(missing_parts)}。",
            "action_zh": "请安装或修复高档语音（CosyVoice3 量化版）组件。",
        }

    if req == "cpu":
        if "cpu" in available or runtime_ready:
            return {
                "status": STATUS_PASS,
                "requested_backend": "cpu",
                "active_backend": "cpu",
                "available_backends": avail_sorted,
                "entries": parsed_entries,
                "reason_zh": "CosyVoice3 CPU 后端已就绪。",
                "action_zh": "",
            }
        return {
            "status": STATUS_MISSING,
            "requested_backend": "cpu",
            "active_backend": "none",
            "available_backends": avail_sorted,
            "entries": parsed_entries,
            "reason_zh": "未检测到 CosyVoice3 CPU 运行时后端。",
            "action_zh": "请重新安装高档语音运行时。",
        }

    # Requested GPU backend: vulkan or cuda
    if req in available:
        return {
            "status": STATUS_PASS,
            "requested_backend": req,
            "active_backend": req,
            "available_backends": avail_sorted,
            "entries": parsed_entries,
            "reason_zh": f"CosyVoice3 {req.upper()} 后端已就绪。",
            "action_zh": "",
        }

    if "cpu" in available or runtime_ready:
        return {
            "status": STATUS_DEGRADED,
            "requested_backend": req,
            "active_backend": "cpu",
            "available_backends": avail_sorted,
            "entries": parsed_entries,
            "reason_zh": hw_mismatch_reason
            or (
                f"请求的 CosyVoice3 {req.upper()} GPU 后端不可用，"
                "当前仅检测到 CPU 后端（已降级，不可按 GPU 就绪报告）。"
            ),
            "action_zh": (
                f"请检查显卡硬件与驱动并补齐适配当前机器的 {req.upper()} GGML 后端，或显式切换为 CPU 后端。"
            ),
        }

    return {
        "status": STATUS_MISSING,
        "requested_backend": req,
        "active_backend": "none",
        "available_backends": avail_sorted,
        "entries": parsed_entries,
        "reason_zh": f"CosyVoice3 {req.upper()} 后端与 CPU 运行时均不可用。",
        "action_zh": "请重新安装高档语音（CosyVoice3 量化版）运行时。",
    }


def probe_cosyvoice3_backends(
    bin_dir: str | Path,
    *,
    requested_backend: str = "vulkan",
    env: Mapping[str, str] | None = None,
    data_dir: str | Path | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Probe ``cosyvoice-cli --backend-path <bin_dir> --list-backends`` with sanitized env."""
    bin_path = Path(bin_dir).expanduser()
    cli_name = "cosyvoice-cli.exe" if os.name == "nt" else "cosyvoice-cli"
    cli_exe = bin_path / cli_name
    if not cli_exe.is_file():
        alt = bin_path / "cosyvoice-cli.exe"
        if alt.is_file():
            cli_exe = alt
    if not cli_exe.is_file():
        res = evaluate_cosyvoice3_backend(
            {"runtime_ready": False},
            requested_backend=requested_backend,
            entries=[],
        )
        res["returncode"] = None
        res["cli_exe"] = str(cli_exe)
        return res

    if data_dir is not None:
        child_env = sanitize_dependency_env(data_dir, env=env, private_dir=bin_path)
    else:
        source = os.environ if env is None else env
        child_env = {str(k): str(v) for k, v in source.items()}
        _pop_case_insensitive(child_env, _STRIPPED_ENV_KEYS_UPPER)
        _set_env_ci(child_env, "PYTHONNOUSERSITE", "1")
        _set_env_ci(child_env, "PATH", _minimal_system_path(source, private_dir=bin_path))

    cmd = [str(cli_exe), "--backend-path", str(bin_path.resolve()), "--list-backends"]
    run_kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": float(timeout),
        "env": child_env,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "status": STATUS_UNVERIFIED,
            "requested_backend": str(requested_backend or "vulkan").strip().lower(),
            "active_backend": "unknown",
            "available_backends": [],
            "entries": [],
            "reason_zh": f"探测 CosyVoice3 后端失败：{exc}",
            "action_zh": "请确认 cosyvoice-cli 可执行且运行目录完整。",
            "returncode": None,
            "cli_exe": str(cli_exe),
        }

    entries = _parse_cosyvoice3_backends_output(proc.stdout or "")
    has_vk = (bin_path / "ggml-vulkan.dll").is_file()
    has_cuda = (bin_path / "ggml-cuda.dll").is_file()
    status_stub = {
        "runtime_ready": proc.returncode == 0,
        "model_ready": True,
        "frontend_ready": True,
        "has_vulkan_dll": has_vk,
        "has_cuda_dll": has_cuda,
        "ggml_backend": requested_backend,
    }
    result = evaluate_cosyvoice3_backend(
        status_stub,
        requested_backend=requested_backend,
        entries=entries,
    )
    result["returncode"] = proc.returncode
    result["cli_exe"] = str(cli_exe)
    return result


# ---------------------------------------------------------------------------
# Candidate-only audio.cpp / VoxCPM2 resampler probe (read-only, offline)
# ---------------------------------------------------------------------------


def _inspect_pe_arch(path: str | Path) -> str:
    """Return ``'x64'``, ``'x86'``, ``'arm64'``, or ``'unknown'`` from a PE header."""
    p = Path(path)
    try:
        with p.open("rb") as handle:
            dos = handle.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                return "unknown"
            (e_lfanew,) = struct.unpack_from("<I", dos, 0x3C)
            handle.seek(e_lfanew)
            pe_hdr = handle.read(6)
            if len(pe_hdr) < 6 or pe_hdr[:4] != b"PE\x00\x00":
                return "unknown"
            (machine,) = struct.unpack_from("<H", pe_hdr, 4)
            return _PE_MACHINE_MAP.get(machine, "unknown")
    except (OSError, struct.error, ValueError):
        return "unknown"


def _inspect_pe_dll_exports(path: str | Path) -> dict[str, Any]:
    """Safely parse a PE DLL header, sections, and export name table without loading it."""
    p = Path(path)
    result: dict[str, Any] = {
        "pe_valid": False,
        "arch": "unknown",
        "pe_format": "",
        "exports": [],
        "error": "",
    }
    try:
        if not p.is_file() or _find_reparse_ancestor(p) is not None:
            result["error"] = "file_missing_or_unsafe"
            return result
        file_size = p.stat().st_size
        if file_size < 64:
            result["error"] = "file_too_small"
            return result
        with p.open("rb") as handle:
            dos = handle.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                result["error"] = "invalid_dos_signature"
                return result
            (e_lfanew,) = struct.unpack_from("<I", dos, 0x3C)
            if e_lfanew < 64 or e_lfanew + 24 > file_size:
                result["error"] = "invalid_pe_offset"
                return result
            handle.seek(e_lfanew)
            pe_sig = handle.read(4)
            if pe_sig != b"PE\x00\x00":
                result["error"] = "invalid_pe_signature"
                return result
            coff = handle.read(20)
            if len(coff) < 20:
                result["error"] = "truncated_coff_header"
                return result
            machine, num_sections, _ts, _sym_ptr, _sym_cnt, opt_size, _chars = struct.unpack(
                "<HHIIIHH", coff
            )
            arch = _PE_MACHINE_MAP.get(machine, "unknown")
            result["arch"] = arch
            if opt_size < 96 or e_lfanew + 24 + opt_size > file_size:
                result["error"] = "missing_or_truncated_optional_header"
                return result
            opt_hdr = handle.read(opt_size)
            if len(opt_hdr) < opt_size:
                result["error"] = "truncated_optional_header"
                return result
            (magic,) = struct.unpack_from("<H", opt_hdr, 0)
            if magic == 0x10B:
                pe_format = "PE32"
                dd_count_off = 92
                dd_start_off = 96
            elif magic == 0x20B:
                pe_format = "PE32+"
                dd_count_off = 108
                dd_start_off = 112
            else:
                result["error"] = f"unknown_optional_magic:0x{magic:x}"
                return result
            result["pe_format"] = pe_format
            if opt_size < dd_start_off + 8:
                result["error"] = "optional_header_missing_data_directories"
                return result
            (num_rva_and_sizes,) = struct.unpack_from("<I", opt_hdr, dd_count_off)
            export_rva, export_size = (
                struct.unpack_from("<II", opt_hdr, dd_start_off)
                if num_rva_and_sizes >= 1
                else (0, 0)
            )
            if num_sections == 0 or num_sections > 128:
                result["error"] = "invalid_section_count"
                return result
            sec_table_size = num_sections * 40
            if e_lfanew + 24 + opt_size + sec_table_size > file_size:
                result["error"] = "truncated_section_table"
                return result
            sec_raw = handle.read(sec_table_size)
            if len(sec_raw) < sec_table_size:
                result["error"] = "truncated_section_table"
                return result
            sections: list[tuple[int, int, int, int]] = []
            for idx in range(num_sections):
                off = idx * 40
                vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", sec_raw, off + 8)
                sections.append((vaddr, vsize, rptr, rsize))

            result["pe_valid"] = True

            def _rva_to_offset(rva: int) -> int | None:
                if rva <= 0:
                    return None
                for vaddr, vsize, rptr, rsize in sections:
                    span = max(vsize, rsize)
                    if span <= 0:
                        continue
                    if vaddr <= rva < vaddr + span:
                        delta = rva - vaddr
                        if delta < rsize and rptr + delta < file_size:
                            return rptr + delta
                return None

            if export_rva == 0 or export_size == 0:
                result["error"] = "no_export_directory"
                return result

            exp_off = _rva_to_offset(export_rva)
            if exp_off is None or exp_off + 40 > file_size:
                result["error"] = "invalid_export_directory_rva"
                return result
            handle.seek(exp_off)
            exp_dir = handle.read(40)
            if len(exp_dir) < 40:
                result["error"] = "truncated_export_directory"
                return result
            (num_names,) = struct.unpack_from("<I", exp_dir, 24)
            (addr_of_names_rva,) = struct.unpack_from("<I", exp_dir, 32)
            if num_names == 0 or addr_of_names_rva == 0:
                result["error"] = "empty_export_names"
                return result
            capped_names = min(int(num_names), 65536)
            names_off = _rva_to_offset(addr_of_names_rva)
            if names_off is None or names_off + capped_names * 4 > file_size:
                result["error"] = "invalid_export_names_table"
                return result
            handle.seek(names_off)
            name_rvas_raw = handle.read(capped_names * 4)
            name_rvas = struct.unpack(f"<{capped_names}I", name_rvas_raw)
            exports: list[str] = []
            for nrva in name_rvas:
                noff = _rva_to_offset(nrva)
                if noff is None:
                    continue
                handle.seek(noff)
                chunk = handle.read(256)
                nul = chunk.find(b"\x00")
                raw_name = chunk[:nul] if nul >= 0 else chunk
                if raw_name:
                    exports.append(raw_name.decode("ascii", errors="replace"))
            result["exports"] = exports
            return result
    except (OSError, struct.error, ValueError) as exc:
        result["error"] = f"pe_parse_error:{exc}"
        return result


def _find_first_file(root: Path, names: Sequence[str]) -> Path | None:
    search_dirs = [root, root / "bin", root / "runtime"]
    lower_names = tuple(n.lower() for n in names)
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for target in names:
            cand = directory / target
            if cand.is_file():
                return cand
        with contextlib.suppress(OSError):
            for entry in directory.iterdir():
                if entry.is_file() and entry.name.lower() in lower_names:
                    return entry
    return None


def probe_audio_cpp_resampler(
    runtime_dir: str | Path | None,
    *,
    log_text: str | None = None,
    reference_rate_hz: int = VOXCPM_REFERENCE_RATE_HZ,
    encoder_rate_hz: int = VOXCPM_ENCODER_RATE_HZ,
) -> dict[str, Any]:
    """Inspect an isolated audio.cpp candidate runtime for libsoxr resampler safety.

    Candidate-only offline static PE probe: never loads or executes DLLs, never
    copies/downloads files, and never returns ``STATUS_PASS`` (at most
    ``STATUS_UNVERIFIED`` when a valid x64 PE DLL exports all required ``soxr_*``
    symbols without runtime verification evidence).
    """
    ref_hz = int(reference_rate_hz)
    enc_hz = int(encoder_rate_hz)
    resampling_required = ref_hz != enc_hz

    log_str = str(log_text or "")
    log_lower = log_str.lower()
    fallback_warning_detected = (
        VOXCPM_SOXR_FALLBACK_EXACT in log_str
        or _VOXCPM_SOXR_FALLBACK_SUBSTR in log_lower
        or INDEXTTS25_SOXR_FALLBACK_EXACT in log_str
        or _INDEXTTS25_SOXR_FALLBACK_SUBSTR in log_lower
    )

    rt_path = Path(runtime_dir).expanduser() if runtime_dir and str(runtime_dir).strip() else None
    rt_exists = bool(rt_path is not None and rt_path.is_dir())
    runtime_exe = (
        _find_first_file(rt_path, ("audiocpp.dll", "audiocpp_server.exe", "audiocpp_cli.exe"))
        if rt_exists and rt_path is not None
        else None
    )
    if runtime_exe is None and rt_exists and rt_path is not None and (rt_path / "libs").is_dir():
        runtime_exe = _find_first_file(
            rt_path / "libs", ("audiocpp.dll", "audiocpp_server.exe", "audiocpp_cli.exe")
        )
    soxr_dll = (
        _find_first_file(rt_path, ("soxr.dll", "libsoxr.dll"))
        if rt_exists and rt_path is not None
        else None
    )
    if soxr_dll is None and rt_exists and rt_path is not None and (rt_path / "libs").is_dir():
        soxr_dll = _find_first_file(rt_path / "libs", ("soxr.dll", "libsoxr.dll"))

    runtime_arch = _inspect_pe_arch(runtime_exe) if runtime_exe is not None else "unknown"
    has_soxr_dll = soxr_dll is not None
    pe_info = _inspect_pe_dll_exports(soxr_dll) if soxr_dll is not None else None
    soxr_arch = str(pe_info["arch"]) if pe_info is not None else "missing"
    pe_valid = bool(pe_info and pe_info["pe_valid"])
    exported_set = set(pe_info["exports"]) if pe_info is not None else set()
    matched_required = [sym for sym in _REQUIRED_SOXR_EXPORTS if sym in exported_set]
    missing_exports = [sym for sym in _REQUIRED_SOXR_EXPORTS if sym not in exported_set]
    matched_optional = [sym for sym in _OPTIONAL_SOXR_EXPORTS if sym in exported_set]
    exports_valid = bool(pe_valid and not missing_exports)
    pe_error = str(pe_info.get("error") or "") if pe_info is not None else ""

    result: dict[str, Any] = {
        "status": STATUS_MISSING,
        "reason_zh": "",
        "action_zh": "",
        "has_soxr_dll": has_soxr_dll,
        "soxr_arch": soxr_arch,
        "pe_valid": pe_valid,
        "soxr_pe_valid": pe_valid,
        "exports_valid": exports_valid,
        "soxr_exports_valid": exports_valid,
        "matched_exports": matched_required + matched_optional,
        "missing_exports": missing_exports,
        "soxr_missing_exports": missing_exports,
        "pe_error": pe_error,
        "runtime_arch": runtime_arch,
        "reference_rate_hz": ref_hz,
        "encoder_rate_hz": enc_hz,
        "resampling_required": resampling_required,
        "fallback_warning_detected": fallback_warning_detected,
        "warning_zh": "",
        "runtime_exe": str(runtime_exe) if runtime_exe is not None else "",
        "soxr_path": str(soxr_dll) if soxr_dll is not None else "",
    }

    if fallback_warning_detected:
        result["status"] = STATUS_DEGRADED
        result["warning_zh"] = (
            f"日志检测到 libsoxr 不可用，{ref_hz} Hz -> {enc_hz} Hz 重采样已回退为线性插值。"
        )
        result["reason_zh"] = (
            "检测到 VoxCPM AudioVAE 编码器 libsoxr 重采样回退告警（linear resampling），"
            "候选运行时重采样质量已降级。"
        )
        result["action_zh"] = (
            "请在隔离的 audio.cpp 候选目录中提供有效 x64 libsoxr DLL（含 soxr_* 导出符号），"
            "或准备 16 kHz 参考音频副本后再执行真实运行时验证与试听。"
        )
        return result

    if not rt_exists or runtime_exe is None:
        result["status"] = STATUS_MISSING
        result["reason_zh"] = (
            "未找到隔离的 audio.cpp 候选运行时（audiocpp.dll / audiocpp_cli.exe）。"
        )
        result["action_zh"] = "该引擎为未集成候选组件，如需离线评估请先准备隔离运行时目录。"
        return result

    def _validate_present_dll() -> tuple[bool, str, str, str]:
        if not pe_valid:
            return (
                False,
                f"soxr DLL 不是有效的 PE 动态库（{pe_error or 'invalid_pe'}），"
                "无法安全加载 libsoxr。",
                f"检测到损坏或伪造的 soxr DLL（{pe_error or 'invalid_pe'}），"
                "拒绝视为有效 libsoxr。",
                "请替换为完整有效的 x64 libsoxr DLL（禁止使用空文件或截断 PE 头）。",
            )
        if soxr_arch != "x64" or (runtime_arch != "unknown" and soxr_arch != runtime_arch):
            return (
                False,
                f"soxr DLL 架构（{soxr_arch}）与预期 x64 / 运行时架构（{runtime_arch}）不匹配。",
                (
                    f"检测到 soxr DLL 架构不兼容（DLL={soxr_arch}，runtime={runtime_arch}），"
                    f"{ref_hz} Hz -> {enc_hz} Hz 无法安全加载 libsoxr。"
                ),
                "请替换为与运行时一致的 x64 版 soxr.dll/libsoxr.dll。",
            )
        if not exports_valid:
            missing_str = ", ".join(missing_exports)
            return (
                False,
                f"soxr DLL 缺少必需导出符号（{missing_str}），疑似非 libsoxr 动态库重命名。",
                (
                    f"静态 PE 导出表校验失败：DLL 缺少必需 libsoxr 导出符号（{missing_str}），"
                    "不可视为有效 libsoxr。"
                ),
                "请提供真正的 x64 libsoxr 动态库（需导出 soxr_oneshot/soxr_create 等符号）。",
            )
        return True, "", "", ""

    if resampling_required:
        if not has_soxr_dll:
            result["status"] = STATUS_DEGRADED
            result["warning_zh"] = (
                f"参考音频为 {ref_hz} Hz 而编码器需要 {enc_hz} Hz，缺少 soxr.dll/libsoxr.dll "
                "将触发线性重采样回退。"
            )
            result["reason_zh"] = (
                f"audio.cpp 候选目录缺少 soxr.dll/libsoxr.dll，{ref_hz} Hz -> {enc_hz} Hz "
                "重采样将回退至线性插值。"
            )
            result["action_zh"] = (
                "请向隔离的 audio.cpp 目录补充有效 x64 libsoxr DLL 后再验证。"
            )
            return result

        dll_ok, warn_msg, reason_msg, action_msg = _validate_present_dll()
        if not dll_ok:
            result["status"] = STATUS_DEGRADED
            result["warning_zh"] = warn_msg
            result["reason_zh"] = reason_msg
            result["action_zh"] = action_msg
            return result

        result["status"] = STATUS_UNVERIFIED
        result["reason_zh"] = (
            f"静态 PE 校验通过（x64，{soxr_dll.name if soxr_dll else 'soxr.dll'} 含全部必需 "
            "soxr_* 导出符号），但仍缺少真实运行时加载与重采样试听证据；状态保持未验证。"
        )
        result["action_zh"] = "需在隔离环境中执行真实音频重采样验证与试听后方可评估准入。"
        return result

    # Reference rate matches encoder rate (e.g. 16 kHz -> 16 kHz): no 24->16 resampling needed.
    if has_soxr_dll:
        dll_ok, warn_msg, reason_msg, action_msg = _validate_present_dll()
        if not dll_ok:
            result["status"] = STATUS_DEGRADED
            result["warning_zh"] = warn_msg
            result["reason_zh"] = (
                f"参考采样率已为 {ref_hz} Hz（免 24->16 kHz 重采样），"
                f"但目录中的 soxr DLL 静态校验失败：{reason_msg}"
            )
            result["action_zh"] = action_msg
            return result

    result["status"] = STATUS_UNVERIFIED
    result["warning_zh"] = ""
    result["reason_zh"] = (
        f"参考采样率与编码器采样率一致（{ref_hz} Hz），无需 24->16 kHz 重采样；"
        "但候选引擎尚未通过真实运行时验证与试听，状态保持未验证（不宣称 DLL 已修复）。"
    )
    result["action_zh"] = "该引擎为未集成候选组件，不会影响已集成语音档位。"
    return result


def prepare_voxcpm16k_reference_copy(
    source_wav: str | Path,
    dest_dir: str | Path,
    *,
    target_rate_hz: int = VOXCPM_ENCODER_RATE_HZ,
) -> dict[str, Any]:
    """Create an antialiased 16 kHz mono reference WAV copy without modifying the original.

    Off-by-default candidate helper. Uses lazy imports for ``numpy``/``soundfile`` so
    ``voice_env_guard`` stays stdlib-only at import time.
    """
    src = Path(source_wav).expanduser().absolute()
    if not src.is_file() or _find_reparse_ancestor(src) is not None:
        raise FileNotFoundError(f"Source reference WAV missing or unsafe: {src}")
    dst_target = Path(dest_dir).expanduser().absolute()
    is_explicit_wav = dst_target.suffix.lower() == ".wav"
    dst_root = dst_target.parent if is_explicit_wav else dst_target
    bad_dst = _find_reparse_ancestor(dst_root)
    if bad_dst is not None:
        raise ValueError(f"Destination directory contains symlink/reparse point: {bad_dst}")
    target_sr = int(target_rate_hz)
    if target_sr <= 0:
        raise ValueError(f"Invalid target_rate_hz: {target_rate_hz!r}")

    import numpy as np
    import soundfile as sf

    from openvts_live.tts.reference_import import _resample_antialiased_mono

    source_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    samples, orig_sr = sf.read(str(src), dtype="float32", always_2d=False)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1, dtype=np.float32)
    orig_rate = int(orig_sr)
    if orig_rate != target_sr:
        out_arr = _resample_antialiased_mono(arr, orig_rate, target_sr)
        method = "antialiased_mono_resample"
    else:
        out_arr = np.ascontiguousarray(arr, dtype=np.float32)
        method = "copy_mono_same_rate"

    dst_root.mkdir(parents=True, exist_ok=True)
    out_path = dst_target if is_explicit_wav else (dst_root / f"{src.stem}_{target_sr}hz.wav")
    if os.path.normcase(str(out_path)) == os.path.normcase(str(src)):
        out_path = dst_root / f"{src.stem}_{target_sr}hz_copy.wav"

    fd, tmp_name = tempfile.mkstemp(prefix=".voxcpm16k.", suffix=".wav", dir=str(dst_root))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), out_arr, target_sr, subtype="PCM_16")
        os.replace(tmp_path, out_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise

    output_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "source_path": str(src),
        "output_path": str(out_path),
        "source_sha256": source_sha,
        "output_sha256": output_sha,
        "source_rate_hz": orig_rate,
        "target_sr": target_sr,
        "output_rate_hz": target_sr,
        "method": method,
        "original_modified": False,
    }


# ---------------------------------------------------------------------------
# Per-tier readiness & full voice environment audit
# ---------------------------------------------------------------------------


def _normalize_tier(tier: str) -> str:
    norm = str(tier or "low").strip().lower()
    return norm if norm in _VALID_TIERS else "low"


def clear_private_python_cache() -> None:
    """Clear the in-process private Python validation cache (primarily for tests)."""
    with _PRIVATE_PYTHON_CACHE_LOCK:
        _PRIVATE_PYTHON_CACHE.clear()


def _file_identity_digest(path: Path, file_size: int) -> str:
    """Compute a fast content fingerprint (full SHA-256 <= 256 KiB, else head+tail)."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        if file_size <= 262144:
            hasher.update(handle.read())
        else:
            hasher.update(handle.read(65536))
            handle.seek(max(0, file_size - 65536))
            hasher.update(handle.read(65536))
    return hasher.hexdigest()


def _pyvenv_cfg_identity(candidate: Path, private_root: Path) -> tuple[Any, ...]:
    """Capture adjacent ``pyvenv.cfg`` and embedded ``python*._pth`` identity."""
    entries: list[tuple[str, bool, int, int, str]] = []
    seen_paths: set[str] = set()
    for cfg_dir in (candidate.parent, candidate.parent.parent):
        if not _is_within(cfg_dir, private_root):
            continue
        cfg_path = cfg_dir / "pyvenv.cfg"
        key = os.path.normcase(os.path.abspath(str(cfg_path)))
        if key not in seen_paths:
            seen_paths.add(key)
            try:
                if cfg_path.is_file() and _find_reparse_ancestor(cfg_path) is None:
                    st = cfg_path.stat()
                    digest = _file_identity_digest(cfg_path, st.st_size)
                    entries.append((key, True, int(st.st_size), int(st.st_mtime_ns), digest))
                else:
                    entries.append((key, False, 0, 0, ""))
            except OSError:
                entries.append((key, False, 0, 0, ""))
        try:
            pth_files = sorted(cfg_dir.glob("python*._pth"))
        except OSError:
            pth_files = []
        for pth_path in pth_files:
            pkey = os.path.normcase(os.path.abspath(str(pth_path)))
            if pkey in seen_paths:
                continue
            seen_paths.add(pkey)
            try:
                if pth_path.is_file() and _find_reparse_ancestor(pth_path) is None:
                    pst = pth_path.stat()
                    pdigest = _file_identity_digest(pth_path, pst.st_size)
                    entries.append((pkey, True, int(pst.st_size), int(pst.st_mtime_ns), pdigest))
                else:
                    entries.append((pkey, False, 0, 0, ""))
            except OSError:
                entries.append((pkey, False, 0, 0, ""))
    return tuple(entries)


def _inspect_windows_python_pe(path: Path) -> dict[str, Any]:
    """Safely validate a Windows PE executable and Python identity without executing it."""
    result: dict[str, Any] = {
        "ok": False,
        "state": "invalid_format",
        "arch": "unknown",
        "pe_format": "",
        "pe_kind": "",
        "imports": [],
        "detail": "",
    }
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        result["state"] = "invalid_executable"
        result["detail"] = f"stat_error:{exc}"
        return result

    if file_size == 0:
        result["state"] = "empty"
        result["detail"] = "zero_bytes"
        return result
    if file_size < 64:
        result["state"] = "invalid_format"
        result["detail"] = "file_too_small_for_pe"
        return result

    try:
        with path.open("rb") as handle:
            dos = handle.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                result["state"] = "invalid_format"
                result["detail"] = "invalid_dos_signature"
                return result
            (e_lfanew,) = struct.unpack_from("<I", dos, 0x3C)
            if e_lfanew < 64 or e_lfanew + 24 > file_size:
                result["state"] = "invalid_format"
                result["detail"] = "invalid_pe_offset"
                return result
            handle.seek(e_lfanew)
            pe_sig = handle.read(4)
            if pe_sig != b"PE\x00\x00":
                result["state"] = "invalid_format"
                result["detail"] = "invalid_pe_signature"
                return result
            coff = handle.read(20)
            if len(coff) < 20:
                result["state"] = "invalid_format"
                result["detail"] = "truncated_coff_header"
                return result
            machine, num_sections, _ts, _sym_ptr, _sym_cnt, opt_size, characteristics = (
                struct.unpack("<HHIIIHH", coff)
            )
            arch = _PE_MACHINE_MAP.get(machine, "unknown")
            result["arch"] = arch
            is_dll = bool(characteristics & 0x2000)
            is_exe_image = bool(characteristics & 0x0002)
            if is_dll or not is_exe_image:
                result["state"] = "non_interpreter"
                result["detail"] = "pe_is_dll_or_non_executable"
                return result
            if opt_size < 96 or e_lfanew + 24 + opt_size > file_size:
                result["state"] = "invalid_format"
                result["detail"] = "missing_or_truncated_optional_header"
                return result
            opt_hdr = handle.read(opt_size)
            if len(opt_hdr) < opt_size:
                result["state"] = "invalid_format"
                result["detail"] = "truncated_optional_header"
                return result
            (magic,) = struct.unpack_from("<H", opt_hdr, 0)
            if magic == 0x10B:
                pe_format = "PE32"
                dd_count_off = 92
                dd_start_off = 96
            elif magic == 0x20B:
                pe_format = "PE32+"
                dd_count_off = 108
                dd_start_off = 112
            else:
                result["state"] = "invalid_format"
                result["detail"] = f"unknown_optional_magic:0x{magic:x}"
                return result
            result["pe_format"] = pe_format
            if opt_size < dd_start_off + 8:
                result["state"] = "invalid_format"
                result["detail"] = "optional_header_missing_data_directories"
                return result
            if arch == "unknown":
                result["state"] = "invalid_executable"
                result["detail"] = f"unsupported_pe_machine:0x{machine:x}"
                return result
            if (arch in ("x64", "arm64") and magic != 0x20B) or (
                arch == "x86" and magic != 0x10B
            ):
                result["state"] = "invalid_format"
                result["detail"] = f"pe_format_arch_mismatch:{pe_format}:{arch}"
                return result
            host_arch = _default_arch_label()
            if host_arch in ("x64", "x86", "arm64") and arch != host_arch:
                result["state"] = "invalid_executable"
                result["detail"] = f"arch_mismatch:{arch}!={host_arch}"
                return result
            if num_sections == 0 or num_sections > 128:
                result["state"] = "invalid_format"
                result["detail"] = "invalid_section_count"
                return result
            sec_table_size = num_sections * 40
            if e_lfanew + 24 + opt_size + sec_table_size > file_size:
                result["state"] = "invalid_format"
                result["detail"] = "truncated_section_table"
                return result
            sec_raw = handle.read(sec_table_size)
            if len(sec_raw) < sec_table_size:
                result["state"] = "invalid_format"
                result["detail"] = "truncated_section_table"
                return result
            sections: list[tuple[int, int, int, int]] = []
            for idx in range(num_sections):
                off = idx * 40
                vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", sec_raw, off + 8)
                if rsize > 0 and (rptr > file_size or rptr + rsize > file_size):
                    result["state"] = "invalid_format"
                    result["detail"] = f"section_out_of_bounds:{idx}"
                    return result
                sections.append((vaddr, vsize, rptr, rsize))

            def _rva_to_offset(rva: int) -> int | None:
                if rva <= 0:
                    return None
                for vaddr, vsize, rptr, rsize in sections:
                    span = max(vsize, rsize)
                    if span <= 0:
                        continue
                    if vaddr <= rva < vaddr + span:
                        delta = rva - vaddr
                        if delta < rsize and rptr + delta < file_size:
                            return rptr + delta
                return None

            (num_rva_and_sizes,) = struct.unpack_from("<I", opt_hdr, dd_count_off)
            import_rva, import_size = (
                struct.unpack_from("<II", opt_hdr, dd_start_off + 8)
                if num_rva_and_sizes >= 2 and opt_size >= dd_start_off + 16
                else (0, 0)
            )
            imported_dlls: list[str] = []
            if import_rva > 0 and import_size > 0:
                imp_off = _rva_to_offset(import_rva)
                if imp_off is not None:
                    for desc_idx in range(512):
                        entry_off = imp_off + desc_idx * 20
                        if entry_off + 20 > file_size:
                            break
                        handle.seek(entry_off)
                        desc = handle.read(20)
                        if len(desc) < 20:
                            break
                        orig_first_thunk, _ts, _fwd, name_rva, first_thunk = struct.unpack(
                            "<IIIII", desc
                        )
                        if (
                            orig_first_thunk == 0
                            and _ts == 0
                            and _fwd == 0
                            and name_rva == 0
                            and first_thunk == 0
                        ):
                            break
                        name_off = _rva_to_offset(name_rva)
                        if name_off is None:
                            continue
                        handle.seek(name_off)
                        raw_name = handle.read(256)
                        nul = raw_name.find(b"\x00")
                        if nul > 0:
                            dll_name = (
                                raw_name[:nul].decode("ascii", errors="ignore").strip().lower()
                            )
                            if dll_name:
                                imported_dlls.append(dll_name)
            result["imports"] = imported_dlls
            if any(_PYTHON_DLL_IMPORT_RE.match(dll) for dll in imported_dlls):
                result["ok"] = True
                result["state"] = "valid"
                result["pe_kind"] = "python_dll_import"
                result["detail"] = "python_dll_import"
                return result

            scan_cap = min(file_size, 4 * 1024 * 1024)
            handle.seek(0)
            raw_lower = handle.read(scan_cap).lower()
            has_launcher = (
                b"python-launcher-for-windows" in raw_lower
                or _UTF16LE_VENV_LAUNCHER_MARKER in raw_lower
            )
            has_pyvenv = (
                b"pyvenv.cfg" in raw_lower
                or _UTF16LE_PYVENV_CFG_MARKER in raw_lower
            )
            if has_launcher and has_pyvenv:
                result["ok"] = True
                result["state"] = "valid"
                result["pe_kind"] = "venv_launcher"
                result["detail"] = "venv_launcher"
                return result

            result["state"] = "non_interpreter"
            result["detail"] = "pe_missing_python_identity"
            return result
    except (OSError, struct.error, ValueError) as exc:
        result["state"] = "invalid_format"
        result["detail"] = f"pe_parse_error:{exc}"
        return result


def _run_private_python_probe(candidate: Path, private_root: Path) -> tuple[bool, str, str]:
    """Execute a minimal isolated ``-I -c`` launch probe against ``candidate``."""
    child_env = {str(k): str(v) for k, v in os.environ.items()}
    _pop_case_insensitive(child_env, _STRIPPED_ENV_KEYS_UPPER)
    _set_env_ci(child_env, "PYTHONNOUSERSITE", "1")
    _set_env_ci(child_env, "PYTHONIOENCODING", "utf-8")
    _set_env_ci(child_env, "HF_HUB_OFFLINE", "1")
    _set_env_ci(child_env, "TRANSFORMERS_OFFLINE", "1")
    _set_env_ci(
        child_env,
        "PATH",
        _minimal_system_path(os.environ, private_dir=candidate.parent),
    )
    cmd = [str(candidate), "-I", "-c", _PRIVATE_PYTHON_PROBE_SCRIPT]
    run_kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": _PRIVATE_PYTHON_PROBE_TIMEOUT_S,
        "env": child_env,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        proc = subprocess.run(cmd, **run_kwargs)
    except subprocess.TimeoutExpired:
        return False, "probe_failed", f"timeout:{_PRIVATE_PYTHON_PROBE_TIMEOUT_S}s"
    except OSError as exc:
        return False, "invalid_executable", f"os_error:{exc}"

    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip().splitlines()
        err_hint = stderr_tail[-1][:160] if stderr_tail else ""
        detail = f"returncode:{proc.returncode}" + (f":{err_hint}" if err_hint else "")
        return False, "probe_failed", detail

    parsed: dict[str, Any] | None = None
    for line in reversed((proc.stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith(_PRIVATE_PYTHON_PROBE_SENTINEL):
            raw_json = stripped[len(_PRIVATE_PYTHON_PROBE_SENTINEL) :].strip()
            with contextlib.suppress(json.JSONDecodeError, ValueError):
                obj = json.loads(raw_json)
                if isinstance(obj, dict):
                    parsed = obj
                    break
    if parsed is None:
        return False, "probe_failed", "invalid_probe_json"

    impl = str(parsed.get("implementation") or "").strip().lower()
    if impl != "cpython":
        return False, "non_interpreter", f"unsupported_implementation:{impl or 'unknown'}"

    ver_raw = parsed.get("version")
    if not isinstance(ver_raw, list) or len(ver_raw) < 2:
        return False, "probe_failed", "missing_version_info"
    try:
        major, minor = int(ver_raw[0]), int(ver_raw[1])
    except (TypeError, ValueError):
        return False, "probe_failed", "invalid_version_info"
    if (major, minor) < (3, 11):
        return False, "invalid_executable", f"python_version_too_old:{major}.{minor}"

    reported_exe_raw = str(parsed.get("executable") or "").strip()
    if not reported_exe_raw:
        return False, "probe_failed", "missing_sys_executable"
    reported_exe = Path(reported_exe_raw).expanduser().absolute()
    cand_norm = os.path.normcase(os.path.abspath(str(candidate)))
    rep_norm = os.path.normcase(os.path.abspath(str(reported_exe)))
    if rep_norm != cand_norm and not _is_within(reported_exe, private_root):
        return False, "unsafe_path", f"executable_escaped_private_root:{reported_exe}"

    patch = int(ver_raw[2]) if len(ver_raw) >= 3 else 0
    return True, "valid", f"cpython:{major}.{minor}.{patch}"


def _format_private_python_reason(state: str, *, explicit: bool = False) -> str:
    if state == "valid":
        return "应用私有 Python 解释器位于安装目录 runtime/python 内且已通过启动校验。"
    if state == "missing":
        return (
            "未检测到应用私有 Python 解释器（<install>/runtime/python），"
            "不借用全局或开发机 Python 宣称发布就绪。"
        )
    if state == "empty":
        return "应用私有 Python 解释器为空文件（0 字节），无法执行语音运行环境。"
    if state == "invalid_format":
        return "应用私有 Python 文件格式无效（非合法可执行程序），无法作为 Python 解释器运行。"
    if state == "non_interpreter":
        return "检测到 <install>/runtime/python 下的文件并非 Python 解释器程序，已拒绝执行。"
    if state == "unsafe_path":
        if explicit:
            return (
                "当前指定的 Python 解释器不在 <install>/runtime/python 私有目录内，"
                "不能借用开发机或全局 Python 作为发布就绪证明。"
            )
        return "应用私有 Python 路径包含符号链接、联接点或越界路径，已拒绝使用。"
    if state == "invalid_executable":
        return "应用私有 Python 无法作为受支持的 Python 3.11+ 可执行文件启动。"
    return "应用私有 Python 启动探针校验失败，环境未就绪。"


def _validate_private_python_candidate(
    candidate: Path,
    private_root: Path,
    install_root: Path,
    *,
    explicit: bool = False,
) -> dict[str, Any]:
    rel_path = _rel_posix(candidate, install_root) or ""
    if not rel_path and not explicit:
        rel_path = "runtime/python/python.exe" if os.name == "nt" else "runtime/python/python"

    def _build(
        *,
        valid: bool,
        exists: bool,
        state: str,
        probe_detail: str = "",
    ) -> dict[str, Any]:
        return {
            "status": STATUS_PASS if valid else STATUS_UNVERIFIED,
            "valid": valid,
            "exists": exists,
            "state": state,
            "path": str(candidate),
            "relative_base": "install_root",
            "relative_path": rel_path,
            "reason_zh": _format_private_python_reason(state, explicit=explicit),
            "repair_hint": "" if valid else _PRIVATE_PYTHON_REPAIR_HINT_ZH,
            "probe_detail": probe_detail,
        }

    if not _is_within(candidate, private_root) or _find_reparse_ancestor(candidate) is not None:
        return _build(
            valid=False,
            exists=bool(candidate.is_file() or _is_reparse_or_symlink(candidate)),
            state="unsafe_path",
            probe_detail="outside_or_reparse",
        )

    if not candidate.is_file():
        return _build(valid=False, exists=False, state="missing", probe_detail="file_missing")

    try:
        st = candidate.stat()
    except OSError as exc:
        return _build(
            valid=False,
            exists=True,
            state="invalid_executable",
            probe_detail=f"stat_error:{exc}",
        )

    if st.st_size == 0:
        return _build(valid=False, exists=True, state="empty", probe_detail="zero_bytes")

    try:
        digest = _file_identity_digest(candidate, int(st.st_size))
    except OSError as exc:
        return _build(
            valid=False,
            exists=True,
            state="invalid_executable",
            probe_detail=f"read_error:{exc}",
        )

    cache_key = (
        os.path.normcase(os.path.abspath(str(candidate))),
        os.path.normcase(os.path.abspath(str(private_root))),
        int(st.st_size),
        int(st.st_mtime_ns),
        digest,
        _pyvenv_cfg_identity(candidate, private_root),
    )
    with _PRIVATE_PYTHON_CACHE_LOCK:
        cached = _PRIVATE_PYTHON_CACHE.get(cache_key)
    if cached is not None:
        res = dict(cached)
        res["path"] = str(candidate)
        res["relative_path"] = rel_path
        return res

    if os.name == "nt":
        pe_info = _inspect_windows_python_pe(candidate)
        if not pe_info.get("ok"):
            res = _build(
                valid=False,
                exists=True,
                state=str(pe_info.get("state") or "invalid_format"),
                probe_detail=str(pe_info.get("detail") or ""),
            )
            with _PRIVATE_PYTHON_CACHE_LOCK:
                _PRIVATE_PYTHON_CACHE[cache_key] = dict(res)
            return res

    ok, probe_state, probe_detail = _run_private_python_probe(candidate, private_root)
    res = _build(
        valid=ok,
        exists=True,
        state=probe_state,
        probe_detail=probe_detail,
    )
    with _PRIVATE_PYTHON_CACHE_LOCK:
        _PRIVATE_PYTHON_CACHE[cache_key] = dict(res)
    return res


def _discover_private_python_candidates(private_root: Path) -> list[Path]:
    if os.name == "nt":
        return [
            private_root / "python.exe",
            private_root / "Scripts" / "python.exe",
            private_root / "pythonw.exe",
            private_root / "Scripts" / "pythonw.exe",
            private_root / "python",
        ]
    return [
        private_root / "python",
        private_root / "bin" / "python3",
        private_root / "bin" / "python",
        private_root / "Scripts" / "python.exe",
        private_root / "python.exe",
    ]


def _check_private_python(
    install_root: Path,
    *,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Validate an app-private Python interpreter under ``<install_root>/runtime/python``."""
    private_root = install_root / "runtime" / "python"

    if python_executable is not None and str(python_executable).strip():
        explicit_exe = Path(str(python_executable).strip()).expanduser().absolute()
        return _validate_private_python_candidate(
            explicit_exe,
            private_root,
            install_root,
            explicit=True,
        )

    candidates = _discover_private_python_candidates(private_root)
    first_invalid: dict[str, Any] | None = None
    for cand in candidates:
        if not (cand.exists() or _is_reparse_or_symlink(cand)):
            continue
        res = _validate_private_python_candidate(
            cand,
            private_root,
            install_root,
            explicit=False,
        )
        if res.get("valid"):
            return res
        if first_invalid is None:
            first_invalid = res

    if first_invalid is not None:
        return first_invalid

    default_cand = candidates[0]
    default_rel = _rel_posix(default_cand, install_root) or (
        "runtime/python/python.exe" if os.name == "nt" else "runtime/python/python"
    )
    return {
        "status": STATUS_UNVERIFIED,
        "valid": False,
        "exists": False,
        "state": "missing",
        "path": str(default_cand),
        "relative_base": "install_root",
        "relative_path": default_rel,
        "reason_zh": _format_private_python_reason("missing"),
        "repair_hint": _PRIVATE_PYTHON_REPAIR_HINT_ZH,
        "probe_detail": "file_missing",
    }


def _safe_call_gpt_sovits_status(
    runtime_dir: Path,
    audio_config: Any = None,
) -> dict[str, Any]:
    from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

    def _opt(name: str) -> Any:
        return getattr(audio_config, name, None) if audio_config is not None else None

    return dict(
        gpt_sovits_runtime_status(
            runtime_dir,
            model_dir=_opt("tts_gpt_sovits_model_dir"),
            offline_dir=_opt("tts_gpt_sovits_offline_dir"),
            code_dir=_opt("tts_gpt_sovits_code_dir"),
            python_exe=_opt("tts_gpt_sovits_python_exe"),
            pydeps_dir=_opt("tts_gpt_sovits_pydeps_dir"),
            verify_sha256=False,
        )
    )


def _safe_call_cosyvoice3_status(runtime_dir: Path) -> dict[str, Any]:
    from openvts_live.storage.cosyvoice3_assets import cosyvoice3_runtime_status

    return dict(cosyvoice3_runtime_status(runtime_dir))


def _safe_call_indextts25_status(runtime_dir: Path, audio_config: Any = None) -> dict[str, Any]:
    from openvts_live.storage.indextts25_assets import indextts25_runtime_status

    backend = (
        str(getattr(audio_config, "tts_indextts25_backend", "cpu") or "cpu").strip().lower()
        if audio_config is not None
        else "cpu"
    )
    if backend not in ("cpu", "vulkan"):
        backend = "cpu"
    return dict(indextts25_runtime_status(runtime_dir, backend=backend))


def _probe_failure_detail(probe: Mapping[str, Any]) -> str:
    errors = probe.get("errors")
    if isinstance(errors, Mapping) and errors:
        return "; ".join(f"{k}: {v}" for k, v in errors.items())
    return f"probe returncode={probe.get('returncode')!r}"


def _record_deep_probe(
    tier_result: dict[str, Any],
    *,
    probe_name: str,
    probe: Mapping[str, Any],
    failure_status: str,
    reason: str,
    action: str,
) -> dict[str, Any]:
    updated = dict(tier_result)
    detail = dict(updated.get("detail") or {})
    detail["deep_probe"] = {
        "name": probe_name,
        "ok": bool(probe.get("ok")),
        "modules": dict(probe.get("modules") or {}),
        "module_files": dict(probe.get("module_files") or {}),
        "module_paths": dict(probe.get("module_paths") or {}),
        "origin_errors": dict(probe.get("origin_errors") or {}),
        "errors": dict(probe.get("errors") or {}),
        "providers": list(probe.get("providers") or []),
        "torch_gpu": dict(probe.get("torch_gpu") or {}),
        "sys_executable": str(probe.get("sys_executable") or ""),
    }
    updated["detail"] = detail
    if not probe.get("ok"):
        updated["status"] = failure_status
        updated["reasons"] = [
            *list(updated.get("reasons") or []),
            f"{reason}：{_probe_failure_detail(probe)}",
        ]
        updated["actions"] = [*list(updated.get("actions") or []), action]
    return updated


_TORCH_DIST_INFO_RE = re.compile(r"^torch-(.+)\.dist-info$", re.IGNORECASE)
_TORCH_DIRECTML_DIST_RE = re.compile(r"^torch[-_]directml-.+\.dist-info$", re.IGNORECASE)
_TORCH_EXT_MODULE_WIN_RE = re.compile(r"^torch(?:\.[^/\\.]+)?\.pyd$", re.IGNORECASE)
_TORCH_EXT_MODULE_POSIX_RE = re.compile(r"^torch(?:\.[^/\\.]+)?\.so$")
_TORCH_STATIC_READ_LIMIT = 64 * 1024
_TORCH_RECORD_READ_LIMIT = 512 * 1024


def _extract_static_python_str_assignments(text: str) -> dict[str, tuple[bool, str | None]]:
    """Safely parse top-level string/None constant assignments via ``ast.parse`` (zero exec)."""
    found: dict[str, tuple[bool, str | None]] = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return found

    def _const_val(node: ast.AST | None) -> tuple[bool, str | None]:
        if isinstance(node, ast.Constant):
            if node.value is None:
                return True, None
            if isinstance(node.value, str):
                return True, node.value
        return False, None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            ok, val = _const_val(stmt.value)
            if not ok:
                continue
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("__version__", "cuda", "hip"):
                    found[tgt.id] = (True, val)
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in ("__version__", "cuda", "hip")
        ):
            ok, val = _const_val(stmt.value)
            if ok:
                found[stmt.target.id] = (True, val)
    return found


def _collect_private_torch_search_dirs(
    install_root: Path,
    runtime_dir: Path,
    *,
    python_exe: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
) -> list[Path]:
    """Return existing, confined private package directories in worker import order."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path, *, require_confined: bool = True) -> None:
        try:
            cand = path.expanduser().absolute()
        except OSError:
            return
        if not cand.is_dir() or _find_reparse_ancestor(cand) is not None:
            return
        if require_confined and not (
            _is_within_lexical_and_real(cand, install_root)
            or _is_within_lexical_and_real(cand, runtime_dir)
        ):
            return
        key = os.path.normcase(os.path.abspath(str(cand)))
        if key not in seen:
            seen.add(key)
            candidates.append(cand)

    # 1. Isolated GPT-SoVITS pydeps_dir has top sys.path precedence in the worker.
    if pydeps_dir is not None and str(pydeps_dir).strip():
        _add(Path(str(pydeps_dir).strip()))
    _add(runtime_dir / "gpt_sovits_v2proplus" / "pydeps")

    # 2. Private Python interpreter site-packages & embeddable ._pth entries.
    py_roots: list[Path] = []
    if python_exe is not None and str(python_exe).strip():
        py_p = Path(str(python_exe).strip()).expanduser()
        if py_p.is_absolute() and py_p.is_file() and _find_reparse_ancestor(py_p) is None:
            py_roots.append(py_p.parent)
            if (py_p.parent.parent / "pyvenv.cfg").is_file() or _is_within_lexical_and_real(
                py_p.parent.parent, install_root
            ):
                py_roots.append(py_p.parent.parent)
    py_roots.append(install_root / "runtime" / "python")

    for root in py_roots:
        if not root.is_dir() or _find_reparse_ancestor(root) is not None:
            continue
        _add(root / "Lib" / "site-packages")
        posix_lib = root / "lib"
        if posix_lib.is_dir() and _find_reparse_ancestor(posix_lib) is None:
            with contextlib.suppress(OSError):
                for sub in sorted(posix_lib.glob("python*/site-packages")):
                    _add(sub)
        # Honor Windows embeddable python3*._pth relative entries confined to install/runtime.
        with contextlib.suppress(OSError):
            for pth in sorted(root.glob("python*._pth")):
                if not pth.is_file() or _is_reparse_or_symlink(pth):
                    continue
                for raw_line in pth.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or line.startswith("import "):
                        continue
                    _add((root / line).resolve())

    return candidates


def _inspect_torch_native_libs(search_dir: Path, dist_info: Path | None) -> str:
    """Inspect ``torch/lib`` filenames or wheel ``RECORD`` for CUDA/ROCm native libraries."""
    names: list[str] = []
    lib_dir = search_dir / "torch" / "lib"
    if lib_dir.is_dir() and _find_reparse_ancestor(lib_dir) is None:
        with contextlib.suppress(OSError):
            for item in lib_dir.iterdir():
                names.append(item.name.lower())
    if not names and dist_info is not None:
        rec = dist_info / "RECORD"
        if rec.is_file() and _find_reparse_ancestor(rec) is None:
            with contextlib.suppress(OSError):
                raw = rec.read_bytes()[:_TORCH_RECORD_READ_LIMIT].decode(
                    "utf-8", errors="ignore"
                )
                for line in raw.splitlines():
                    first = line.split(",", 1)[0].strip().lower()
                    if first:
                        names.append(first)
    joined = "\n".join(names)
    if any(tok in joined for tok in ("amdhip", "hipblas", "torch_hip", "rocblas", "miopen")):
        return "rocm"
    if any(tok in joined for tok in ("cudart", "cublas", "torch_cuda", "cudnn", "nvrtc")):
        return "cuda"
    return ""


def _is_valid_torch_extension_filename(filename: str) -> bool:
    """Return True only for platform-valid CPython extension filenames for ``torch``.

    On Windows (``os.name == "nt"``), CPython's ``importlib.machinery.EXTENSION_SUFFIXES``
    accepts only ``.pyd`` / ``.cp*-win_*.pyd`` and ignores ``.so`` files.
    On POSIX platforms, only ``.so`` extension modules are accepted.
    """
    if os.name == "nt":
        return bool(_TORCH_EXT_MODULE_WIN_RE.match(filename))
    return bool(_TORCH_EXT_MODULE_POSIX_RE.match(filename))


def _has_importable_torch_module(sdir: Path) -> bool:
    """Return True if ``sdir`` provides a regular importable ``torch`` package or module."""
    init_py = sdir / "torch" / "__init__.py"
    if init_py.is_file() and _find_reparse_ancestor(init_py) is None:
        return True
    torch_py = sdir / "torch.py"
    if torch_py.is_file() and _find_reparse_ancestor(torch_py) is None:
        return True
    with contextlib.suppress(OSError):
        for entry in sorted(sdir.iterdir(), key=lambda p: p.name.lower()):
            if (
                entry.is_file()
                and _is_valid_torch_extension_filename(entry.name)
                and _find_reparse_ancestor(entry) is None
            ):
                return True
    return False


def _resolve_importable_torch_dir(search_dirs: Sequence[Path]) -> Path | None:
    """Locate the first search directory that actually provides an importable ``torch``.

    Mirrors Python's import precedence (PEP 420): regular packages (``torch/__init__.py``)
    and single-file / platform-valid extension modules (``torch.py``, ``torch*.pyd`` on
    Windows or ``torch*.so`` on POSIX) anywhere on ``sys.path`` take precedence over
    namespace-only ``torch/version.py`` layouts, while orphan ``torch-*.dist-info``
    directories without a ``torch`` package are ignored.
    """
    for sdir in search_dirs:
        if _has_importable_torch_module(sdir):
            return sdir
    for sdir in search_dirs:
        version_py = sdir / "torch" / "version.py"
        if version_py.is_file() and _find_reparse_ancestor(version_py) is None:
            return sdir
    return None


def _inspect_private_torch_wheel(
    install_root: Path,
    runtime_dir: Path,
    *,
    python_exe: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Pure-file inspection of private PyTorch wheel metadata (zero ``import torch``)."""
    search_dirs = _collect_private_torch_search_dirs(
        install_root,
        runtime_dir,
        python_exe=python_exe,
        pydeps_dir=pydeps_dir,
    )
    has_directml = False
    for sdir in search_dirs:
        if (sdir / "torch_directml").is_dir():
            has_directml = True
            break
        with contextlib.suppress(OSError):
            for entry in sdir.iterdir():
                if entry.is_dir() and _TORCH_DIRECTML_DIST_RE.match(entry.name):
                    has_directml = True
                    break
        if has_directml:
            break

    resolved_dir = _resolve_importable_torch_dir(search_dirs)
    if resolved_dir is None:
        return {
            "found": False,
            "backend": "missing",
            "version": "",
            "cuda_version": "",
            "hip_version": "",
            "has_directml": has_directml,
            "evidence": "torch_not_found",
            "source": "",
            "search_dirs_checked": bool(search_dirs),
        }

    sdir = resolved_dir
    torch_dir = sdir / "torch"
    version_py = torch_dir / "version.py"
    init_py = torch_dir / "__init__.py"
    torch_py = sdir / "torch.py"
    has_version_py = version_py.is_file() and _find_reparse_ancestor(version_py) is None
    has_init_py = init_py.is_file() and _find_reparse_ancestor(init_py) is None
    has_torch_py = torch_py.is_file() and _find_reparse_ancestor(torch_py) is None

    torch_dist_info: Path | None = None
    dist_info_ver = ""
    metadata_ver = ""
    with contextlib.suppress(OSError):
        for entry in sorted(sdir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir() or _is_reparse_or_symlink(entry):
                continue
            m = _TORCH_DIST_INFO_RE.match(entry.name)
            if not m:
                continue
            meta_file = entry / "METADATA"
            if meta_file.is_file() and _find_reparse_ancestor(meta_file) is None:
                raw_meta = meta_file.read_bytes()[:_TORCH_STATIC_READ_LIMIT].decode(
                    "utf-8", errors="ignore"
                )
                pkg_name = ""
                pkg_ver = ""
                for line in raw_meta.splitlines():
                    if not line.strip():
                        break
                    low = line.lower()
                    if low.startswith("name:"):
                        pkg_name = line.split(":", 1)[1].strip().lower()
                    elif low.startswith("version:"):
                        pkg_ver = line.split(":", 1)[1].strip()
                if pkg_name and pkg_name != "torch":
                    continue
                torch_dist_info = entry
                dist_info_ver = m.group(1).strip()
                metadata_ver = pkg_ver
                break
            torch_dist_info = entry
            dist_info_ver = m.group(1).strip()
            break

    version_py_ver = ""
    cuda_declared = False
    hip_declared = False
    cuda_val = ""
    hip_val = ""
    if has_version_py:
        with contextlib.suppress(OSError):
            vtext = version_py.read_bytes()[:_TORCH_STATIC_READ_LIMIT].decode(
                "utf-8", errors="ignore"
            )
            assigns = _extract_static_python_str_assignments(vtext)
            if "__version__" in assigns and assigns["__version__"][1]:
                version_py_ver = str(assigns["__version__"][1]).strip()
            if "cuda" in assigns:
                cuda_declared = True
                raw_c = assigns["cuda"][1]
                cuda_val = str(raw_c).strip() if raw_c else ""
                if cuda_val.lower() == "none":
                    cuda_val = ""
            if "hip" in assigns:
                hip_declared = True
                raw_h = assigns["hip"][1]
                hip_val = str(raw_h).strip() if raw_h else ""
                if hip_val.lower() == "none":
                    hip_val = ""

    init_ver = ""
    entry_py = init_py if has_init_py else (torch_py if has_torch_py else None)
    if entry_py is not None and not (version_py_ver or cuda_val or hip_val):
        with contextlib.suppress(OSError):
            itext = entry_py.read_bytes()[:_TORCH_STATIC_READ_LIMIT].decode(
                "utf-8", errors="ignore"
            )
            iassigns = _extract_static_python_str_assignments(itext)
            if "__version__" in iassigns and iassigns["__version__"][1]:
                init_ver = str(iassigns["__version__"][1]).strip()
            if not cuda_declared and "cuda" in iassigns:
                cuda_declared = True
                raw_c = iassigns["cuda"][1]
                cuda_val = str(raw_c).strip() if raw_c else ""
                if cuda_val.lower() == "none":
                    cuda_val = ""
            if not hip_declared and "hip" in iassigns:
                hip_declared = True
                raw_h = iassigns["hip"][1]
                hip_val = str(raw_h).strip() if raw_h else ""
                if hip_val.lower() == "none":
                    hip_val = ""

    version_str = version_py_ver or metadata_ver or init_ver or dist_info_ver
    ver_low = version_str.lower()

    if hip_val or "+rocm" in ver_low or "+hip" in ver_low:
        detected_be = "rocm"
        evidence = "rocm_wheel"
    elif cuda_val or "+cu" in ver_low:
        detected_be = "cuda"
        evidence = "cuda_wheel"
    elif "+cpu" in ver_low:
        detected_be = "cpu"
        evidence = "cpu_only_wheel"
    elif has_version_py and cuda_declared and hip_declared and not cuda_val and not hip_val:
        detected_be = "cpu"
        evidence = "cpu_only_version_py"
    else:
        lib_be = _inspect_torch_native_libs(sdir, torch_dist_info)
        if lib_be in ("rocm", "cuda"):
            detected_be = lib_be
            evidence = f"{lib_be}_native_libs"
        elif torch_dist_info is not None and version_str:
            detected_be = "cpu"
            evidence = "cpu_only_metadata"
        else:
            detected_be = "unknown"
            evidence = "unverified_torch_metadata"

    return {
        "found": True,
        "backend": detected_be,
        "version": version_str,
        "cuda_version": cuda_val,
        "hip_version": hip_val,
        "has_directml": has_directml,
        "evidence": evidence,
        "source": str(sdir),
        "search_dirs_checked": bool(search_dirs),
    }


def _evaluate_static_medium_torch_wheel(
    wheel_info: Mapping[str, Any],
    *,
    req_be: str,
    resolved_be: str,
    hw_info: Mapping[str, Any],
) -> tuple[str, str, str, str, str]:
    """Match pure-file private PyTorch wheel metadata against requested/host GPU backend."""
    w_found = bool(wheel_info.get("found", False))
    w_be = str(wheel_info.get("backend") or "missing").strip().lower()
    w_ver = str(wheel_info.get("version") or "").strip() or "unknown"
    w_dml = bool(wheel_info.get("has_directml", False))
    action_zh = (
        "请在应用私有语音运行时中安装适配当前显卡的 GPU 版 PyTorch，或切回标准档（CPU）。"
    )

    if resolved_be == "directml":
        if w_found and w_dml:
            return STATUS_PASS, "directml", "verified_static", "", ""
        if w_found:
            return (
                STATUS_DEGRADED,
                "cpu",
                "gpu_backend_mismatch",
                "当前应用私有 Python 环境缺少 torch-directml，不可按 DirectML GPU 就绪报告。",
                action_zh,
            )
        return (
            STATUS_UNVERIFIED,
            "cpu",
            "unverified",
            "未在应用私有 Python 环境中检测到 PyTorch / DirectML 安装元数据，不可按 DirectML 就绪报告。",
            action_zh,
        )

    if resolved_be == "rocm":
        if w_be == "rocm":
            return STATUS_PASS, "rocm", "verified_static", "", ""
        if w_be == "cpu":
            return (
                STATUS_DEGRADED,
                "cpu",
                "cpu_only",
                f"当前应用私有 Python 安装的是纯 CPU 版 PyTorch（{w_ver}），"
                "不支持 AMD ROCm GPU，不可按 ROCm 就绪报告。",
                action_zh,
            )
        if w_be == "cuda":
            return (
                STATUS_DEGRADED,
                "cpu",
                "gpu_backend_mismatch",
                f"当前应用私有 Python 安装的是 NVIDIA CUDA 版 PyTorch（{w_ver}），"
                "与当前 AMD ROCm 显卡不匹配，不可按 ROCm 就绪报告。",
                action_zh,
            )
        return (
            STATUS_UNVERIFIED,
            "cpu",
            "unverified",
            "未在应用私有 Python 环境中检测到有效的 AMD ROCm PyTorch wheel 元数据，"
            "不可仅凭文件存在按 GPU 就绪报告。",
            action_zh,
        )

    if resolved_be == "cuda":
        if w_be == "cuda":
            return STATUS_PASS, "cuda", "verified_static", "", ""
        if w_be == "cpu":
            return (
                STATUS_DEGRADED,
                "cpu",
                "cpu_only",
                f"当前应用私有 Python 安装的是纯 CPU 版 PyTorch（{w_ver}），"
                "不支持 NVIDIA CUDA GPU，不可按 CUDA 就绪报告。",
                action_zh,
            )
        if w_be == "rocm":
            return (
                STATUS_DEGRADED,
                "cpu",
                "gpu_backend_mismatch",
                f"当前应用私有 Python 安装的是 AMD ROCm 版 PyTorch（{w_ver}），"
                "与当前 NVIDIA CUDA 显卡不匹配，不可按 CUDA 就绪报告。",
                action_zh,
            )
        return (
            STATUS_UNVERIFIED,
            "cpu",
            "unverified",
            "未在应用私有 Python 环境中检测到有效的 NVIDIA CUDA PyTorch wheel 元数据，"
            "不可仅凭文件存在按 GPU 就绪报告。",
            action_zh,
        )

    # resolved_be == "auto" (e.g., dual-vendor host with both AMD & NVIDIA)
    if w_be == "rocm" and hw_info.get("has_amd"):
        return STATUS_PASS, "rocm", "verified_static", "", ""
    if w_be == "cuda" and hw_info.get("has_nvidia"):
        return STATUS_PASS, "cuda", "verified_static", "", ""
    if w_be == "cpu":
        return (
            STATUS_DEGRADED,
            "cpu",
            "cpu_only",
            f"当前应用私有 Python 安装的是纯 CPU 版 PyTorch（{w_ver}），"
            "中档 GPU 加速不可用，不可按 GPU 就绪报告。",
            action_zh,
        )
    if w_be in ("rocm", "cuda"):
        return (
            STATUS_DEGRADED,
            "cpu",
            "gpu_backend_mismatch",
            f"当前应用私有 Python 中的 PyTorch 后端（{w_be}/{w_ver}）与本机显卡不匹配，"
            "不可按 GPU 就绪报告。",
            action_zh,
        )
    return (
        STATUS_UNVERIFIED,
        "cpu",
        "unverified",
        f"未在应用私有 Python 环境中检测到适配当前显卡（{req_be}）的 GPU 版 PyTorch wheel 元数据，"
        "不可仅凭文件存在按 GPU 就绪报告。",
        action_zh,
    )


def check_tier_readiness(
    tier: str,
    data_dir: str | Path,
    *,
    audio_config: Any = None,
    deep: bool = False,
    candidate_dirs: Mapping[str, str | Path] | None = None,
    install_root: str | Path | None = None,
    runtime_dir: str | Path | None = None,
    hardware_report: Mapping[str, Any] | None = None,
    _cached_gsv_status: Mapping[str, Any] | None = None,
    _private_python_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate readiness of one voice tier independently of other tiers."""
    del candidate_dirs  # Candidates never block integrated tiers.
    norm = _normalize_tier(tier)
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    rt_meta = resolve_voice_runtime_dir(
        data_path,
        audio_config=audio_config,
        runtime_dir=runtime_dir,
        install_root=resolved_install,
    )
    runtime_dir = Path(rt_meta["path"])

    reasons: list[str] = []
    actions: list[str] = []
    components: list[dict[str, Any]] = []

    from openvts_live.tts.engine import is_unsupported_jp_language

    req_lang_raw = (
        str(getattr(audio_config, "tts_language", "") or "ZH").strip()
        if audio_config is not None
        else "ZH"
    )
    jp_unsupported = is_unsupported_jp_language(req_lang_raw)
    jp_reason_zh = "当前版本（0.7.8）暂不开放日语（JP）语音合成，仅支持中文（ZH）与英语（EN）。"
    jp_action_zh = "请将语音输出语言切换为中文（ZH）或英语（EN）。"

    if norm in ("low", "medium"):
        gsv_st = (
            dict(_cached_gsv_status)
            if _cached_gsv_status is not None
            else _safe_call_gpt_sovits_status(runtime_dir, audio_config=audio_config)
        )
        gsv_ready = bool(gsv_st.get("ready"))
        req_be = (
            str(getattr(audio_config, "tts_gpt_sovits_gpu_backend", "auto") or "auto")
            .strip()
            .lower()
            if audio_config is not None
            else "auto"
        )
        components.append(
            {
                "id": "gpt_sovits_v2proplus",
                "status": STATUS_PASS if gsv_ready else STATUS_MISSING,
                "backend": "cpu" if norm == "low" else req_be,
                "weights_ready": bool(gsv_st.get("weights_ready")),
                "code_ready": bool(gsv_st.get("code_ready")),
                "python_exe": str(gsv_st.get("python_exe") or ""),
            }
        )
        if gsv_ready and jp_unsupported:
            reasons.append(jp_reason_zh)
            actions.append(jp_action_zh)
            return {
                "status": STATUS_DEGRADED,
                "tier": norm,
                "engine": "gpt_sovits_v2proplus",
                "backend": "cpu" if norm == "low" else req_be,
                "reasons": reasons,
                "actions": actions,
                "components": components,
                "detail": {
                    "gpt_sovits": gsv_st,
                    "language_supported": False,
                    "jp_unsupported": True,
                },
            }
        if gsv_ready:
            gsv_pydeps = (
                gsv_st.get("pydeps_dir")
                or (
                    getattr(audio_config, "tts_gpt_sovits_pydeps_dir", None)
                    if audio_config is not None
                    else None
                )
            )
            torch_wheel = _inspect_private_torch_wheel(
                resolved_install,
                runtime_dir,
                python_exe=_private_python_path or gsv_st.get("python_exe"),
                pydeps_dir=gsv_pydeps,
            )
            if bool(torch_wheel.get("search_dirs_checked")) and not bool(
                torch_wheel.get("found", False)
            ):
                components[0]["status"] = STATUS_MISSING
                components[0]["backend"] = "none"
                reasons.append(
                    "未在应用私有 Python 环境中检测到可导入的 PyTorch（torch）包，"
                    "GPT-SoVITS v2ProPlus 运行依赖缺失。"
                )
                actions.append(
                    "请在应用私有语音运行时中修复安装 PyTorch（torch）及 GPT-SoVITS 运行依赖，"
                    "不要借用开发机 Python。"
                )
                return {
                    "status": STATUS_MISSING,
                    "tier": norm,
                    "engine": "gpt_sovits_v2proplus",
                    "backend": "none",
                    "reasons": reasons,
                    "actions": actions,
                    "components": components,
                    "detail": {
                        "gpt_sovits": gsv_st,
                        "language_supported": True,
                        "jp_unsupported": False,
                        "requested_backend": "cpu" if norm == "low" else req_be,
                        "gpu_backend_status": "missing",
                        "gpu_backend_verified_static": False,
                        "gpu_wheel_check": torch_wheel,
                    },
                }
            if norm == "medium" and req_be != "cpu":
                hw_info = _inspect_local_gpu_hardware(hardware_report)
                gpu_hw_error = ""
                if req_be == "cuda" and not hw_info["has_nvidia"]:
                    gpu_hw_error = (
                        "中档配置要求 NVIDIA CUDA，但当前机器未检测到 NVIDIA 显卡"
                        "（可能为 AMD 显卡或纯 CPU），不可按 CUDA 就绪报告。"
                    )
                elif req_be == "rocm" and not hw_info["has_amd"]:
                    gpu_hw_error = (
                        "中档配置要求 AMD ROCm，但当前机器未检测到 AMD 显卡"
                        "（可能为 NVIDIA 显卡或纯 CPU），不可按 ROCm 就绪报告。"
                    )
                elif not hw_info["has_discrete_gpu"] or (
                    not hw_info["gpu_supported"] and req_be != "directml"
                ):
                    gpu_hw_error = (
                        hw_info["gpu_support_reason"]
                        or "当前机器未检测到受支持的独立显卡（纯 CPU 或不支持的显卡），"
                        "中档 GPU 加速不可用，不可按 GPU 就绪报告。"
                    )
                if gpu_hw_error:
                    components[0]["status"] = STATUS_DEGRADED
                    components[0]["backend"] = "cpu"
                    reasons.append(gpu_hw_error)
                    actions.append(
                        "请切回标准档（CPU），或在配备对应显卡的机器上重新安装适配当前显卡的 PyTorch 运行时。"
                    )
                    return {
                        "status": STATUS_DEGRADED,
                        "tier": norm,
                        "engine": "gpt_sovits_v2proplus",
                        "backend": "cpu",
                        "reasons": reasons,
                        "actions": actions,
                        "components": components,
                        "detail": {
                            "gpt_sovits": gsv_st,
                            "language_supported": True,
                            "jp_unsupported": False,
                            "requested_backend": req_be,
                            "gpu_hardware_compatible": False,
                        },
                    }
                resolved_be = req_be
                if req_be == "auto":
                    if hw_info["has_amd"] and not hw_info["has_nvidia"]:
                        resolved_be = "rocm"
                    elif hw_info["has_nvidia"] and not hw_info["has_amd"]:
                        resolved_be = "cuda"
                (
                    wheel_status,
                    wheel_backend,
                    gpu_be_status,
                    wheel_reason,
                    wheel_action,
                ) = _evaluate_static_medium_torch_wheel(
                    torch_wheel,
                    req_be=req_be,
                    resolved_be=resolved_be,
                    hw_info=hw_info,
                )
                if wheel_status != STATUS_PASS:
                    components[0]["status"] = wheel_status
                    components[0]["backend"] = "cpu"
                    reasons.append(wheel_reason)
                    actions.append(wheel_action)
                    return {
                        "status": wheel_status,
                        "tier": norm,
                        "engine": "gpt_sovits_v2proplus",
                        "backend": "cpu",
                        "reasons": reasons,
                        "actions": actions,
                        "components": components,
                        "detail": {
                            "gpt_sovits": gsv_st,
                            "language_supported": True,
                            "jp_unsupported": False,
                            "requested_backend": req_be,
                            "resolved_backend": resolved_be,
                            "gpu_hardware_compatible": True,
                            "gpu_backend_status": gpu_be_status,
                            "gpu_backend_verified_static": False,
                            "gpu_wheel_check": torch_wheel,
                        },
                    }
                components[0]["backend"] = wheel_backend
                return {
                    "status": STATUS_PASS,
                    "tier": norm,
                    "engine": "gpt_sovits_v2proplus",
                    "backend": wheel_backend,
                    "reasons": [],
                    "actions": [],
                    "components": components,
                    "detail": {
                        "gpt_sovits": gsv_st,
                        "language_supported": True,
                        "jp_unsupported": False,
                        "requested_backend": req_be,
                        "resolved_backend": wheel_backend,
                        "gpu_hardware_compatible": True,
                        "gpu_backend_status": gpu_be_status,
                        "gpu_backend_verified_static": True,
                        "gpu_wheel_check": torch_wheel,
                    },
                }
            return {
                "status": STATUS_PASS,
                "tier": norm,
                "engine": "gpt_sovits_v2proplus",
                "backend": "cpu" if norm == "low" else req_be,
                "reasons": [],
                "actions": [],
                "components": components,
                "detail": {
                    "gpt_sovits": gsv_st,
                    "language_supported": True,
                    "jp_unsupported": False,
                    "requested_backend": "cpu" if norm == "low" else req_be,
                },
            }
        reasons.append(str(gsv_st.get("reason_zh") or "GPT-SoVITS v2ProPlus 运行时未就绪。"))
        actions.append(
            "请配置或安装 GPT-SoVITS v2ProPlus 权重、精简推理源码（repo/GPT_SoVITS）与私有解释器。"
        )
        if jp_unsupported:
            reasons.append(jp_reason_zh)
            actions.append(jp_action_zh)
        return {
            "status": STATUS_MISSING,
            "tier": norm,
            "engine": "gpt_sovits_v2proplus",
            "backend": "none",
            "reasons": reasons,
            "actions": actions,
            "components": components,
            "detail": {
                "gpt_sovits": gsv_st,
                "language_supported": not jp_unsupported,
                "jp_unsupported": jp_unsupported,
            },
        }

    if norm == "high":
        c3_st = _safe_call_cosyvoice3_status(runtime_dir)
        gsv_st = (
            dict(_cached_gsv_status)
            if _cached_gsv_status is not None
            else _safe_call_gpt_sovits_status(runtime_dir, audio_config=audio_config)
        )
        c3_ready = bool(c3_st.get("ready"))
        c3_files_ready = bool(c3_st.get("files_ready", c3_ready))
        gpt_anchor_ready = bool(gsv_st.get("ready"))

        req_backend = (
            str(getattr(audio_config, "tts_cosyvoice3_backend", "") or "").strip().lower()
            if audio_config is not None
            else ""
        ) or str(c3_st.get("ggml_backend") or "vulkan").strip().lower()

        has_backend_metadata = any(
            key in c3_st for key in ("ggml_backend", "has_vulkan_dll", "has_cuda_dll")
        )
        if deep and c3_st.get("bin_dir"):
            backend_eval = probe_cosyvoice3_backends(
                c3_st["bin_dir"],
                requested_backend=req_backend,
                data_dir=data_path,
            )
        elif has_backend_metadata:
            backend_eval = evaluate_cosyvoice3_backend(
                c3_st,
                requested_backend=req_backend,
                hardware_report=hardware_report,
            )
        else:
            backend_eval = {
                "status": STATUS_PASS if c3_ready else STATUS_MISSING,
                "requested_backend": req_backend,
                "active_backend": "unknown",
                "available_backends": [],
                "entries": [],
                "reason_zh": "",
                "action_zh": "",
            }

        components.extend(
            [
                {
                    "id": "cosyvoice3_gguf",
                    "status": (
                        str(backend_eval.get("status") or STATUS_PASS)
                        if c3_files_ready
                        else STATUS_MISSING
                    ),
                    "backend": backend_eval.get("active_backend", "none"),
                    "required": True,
                },
                {
                    "id": "gpt_sovits_anchor_generator",
                    "status": STATUS_PASS if gpt_anchor_ready else STATUS_MISSING,
                    "backend": "cpu",
                    "required": False,
                    "note_zh": "仅多轨/内置音色捏声（无定稿 24 kHz 参考音时）需要 GPT-SoVITS v2ProPlus",
                },
            ]
        )

        if not c3_files_ready and not c3_ready:
            reasons.append(
                str(c3_st.get("summary_zh") or "高档语音（CosyVoice3 量化版）尚未安装或组件不完整。")
            )
            actions.append("请安装或修复 CosyVoice3 量化版运行时与模型（支持断点续传）。")
            if jp_unsupported:
                reasons.append(jp_reason_zh)
                actions.append(jp_action_zh)
            return {
                "status": STATUS_MISSING,
                "tier": norm,
                "engine": "cosyvoice3",
                "backend": str(backend_eval.get("active_backend") or "none"),
                "reasons": reasons,
                "actions": actions,
                "components": components,
                "detail": {
                    "cosyvoice3": c3_st,
                    "gpt_sovits_anchor": gsv_st,
                    "language_supported": not jp_unsupported,
                    "jp_unsupported": jp_unsupported,
                    "backend_eval": backend_eval,
                },
            }

        if jp_unsupported:
            reasons.append(jp_reason_zh)
            actions.append(jp_action_zh)
            return {
                "status": STATUS_DEGRADED,
                "tier": norm,
                "engine": "cosyvoice3",
                "backend": str(backend_eval.get("active_backend") or req_backend),
                "reasons": reasons,
                "actions": actions,
                "components": components,
                "detail": {
                    "cosyvoice3": c3_st,
                    "gpt_sovits_anchor": gsv_st,
                    "language_supported": False,
                    "jp_unsupported": True,
                    "backend_eval": backend_eval,
                },
            }

        if backend_eval.get("status") != STATUS_PASS:
            reasons.append(str(backend_eval.get("reason_zh") or "高档语音请求后端不可用。"))
            if backend_eval.get("action_zh"):
                actions.append(str(backend_eval["action_zh"]))
            return {
                "status": str(backend_eval.get("status") or STATUS_DEGRADED),
                "tier": norm,
                "engine": "cosyvoice3",
                "backend": str(backend_eval.get("active_backend") or "cpu"),
                "reasons": reasons,
                "actions": actions,
                "components": components,
                "detail": {
                    "cosyvoice3": c3_st,
                    "gpt_sovits_anchor": gsv_st,
                    "language_supported": True,
                    "jp_unsupported": False,
                    "backend_eval": backend_eval,
                },
            }

        return {
            "status": STATUS_PASS,
            "tier": norm,
            "engine": "cosyvoice3",
            "backend": str(backend_eval.get("active_backend") or req_backend),
            "reasons": [],
            "actions": [],
            "components": components,
            "detail": {
                "cosyvoice3": c3_st,
                "gpt_sovits_anchor": gsv_st,
                "language_supported": True,
                "jp_unsupported": False,
                "backend_eval": backend_eval,
            },
        }

    # xhigh tier: IndexTTS 2.5 Q8_0 (audio.cpp native runtime)
    ist = _safe_call_indextts25_status(runtime_dir, audio_config=audio_config)
    i_ready = bool(ist.get("ready"))
    req_backend = str(ist.get("backend") or "cpu").strip().lower() or "cpu"
    root_raw = str(ist.get("root_dir") or "").strip()
    root_path = (
        Path(root_raw).expanduser().absolute() if root_raw else (runtime_dir / "indextts25")
    )
    root_confined = (
        _is_within(root_path, data_path) or _is_within(root_path, resolved_install)
    ) and _find_reparse_ancestor(root_path) is None
    dep_diag: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        from openvts_live.storage.indextts25_assets import diagnose_indextts25_private_deps

        dep_diag = dict(
            diagnose_indextts25_private_deps(
                runtime_dir,
                backend=req_backend,
                status=ist if isinstance(ist, Mapping) and "model_ready" in ist else None,
            )
        )

    if i_ready and not root_confined:
        comp_status = STATUS_UNVERIFIED
    elif not i_ready:
        comp_status = STATUS_MISSING
    elif req_backend == "vulkan" and not bool(ist.get("vulkan_verified", False)):
        comp_status = STATUS_UNVERIFIED
    elif dep_diag.get("status") == STATUS_DEGRADED:
        comp_status = STATUS_DEGRADED
    else:
        comp_status = STATUS_PASS

    components.append(
        {
            "id": "indextts25_gguf",
            "status": comp_status,
            "backend": req_backend if i_ready else "none",
        }
    )

    if i_ready and not root_confined:
        reasons.append(
            f"超高档 IndexTTS 2.5 运行目录位于应用数据目录之外（{root_path}），无法保证隔离与便携性。"
        )
        actions.append("请将 IndexTTS 2.5 资源迁移或重新安装至 data/tts_runtime/indextts25。")
        return {
            "status": STATUS_UNVERIFIED,
            "tier": norm,
            "engine": "indextts25_gguf",
            "backend": req_backend,
            "reasons": reasons,
            "actions": actions,
            "components": components,
            "detail": {
                "indextts25": ist,
                "deps": dep_diag,
                "root_confined": False,
                "language_supported": not jp_unsupported,
                "jp_unsupported": jp_unsupported,
            },
        }

    if i_ready and jp_unsupported:
        reasons.append(jp_reason_zh)
        actions.append(jp_action_zh)
        return {
            "status": STATUS_DEGRADED,
            "tier": norm,
            "engine": "indextts25_gguf",
            "backend": req_backend,
            "reasons": reasons,
            "actions": actions,
            "components": components,
            "detail": {
                "indextts25": ist,
                "deps": dep_diag,
                "root_confined": True,
                "language_supported": False,
                "jp_unsupported": True,
            },
        }

    if i_ready and req_backend == "vulkan" and not bool(ist.get("vulkan_verified", False)):
        reasons.append(
            "超高档 IndexTTS 2.5 Vulkan 后端为实验性选项，当前仅通过静态文件校验，尚未完成真实运行时验证。"
        )
        actions.append("稳定离线/高音质合成请切回 cpu 后端，或在受支持独显上完成实测验证。")
        return {
            "status": STATUS_UNVERIFIED,
            "tier": norm,
            "engine": "indextts25_gguf",
            "backend": req_backend,
            "reasons": reasons,
            "actions": actions,
            "components": components,
            "detail": {
                "indextts25": ist,
                "deps": dep_diag,
                "root_confined": True,
                "language_supported": True,
                "jp_unsupported": False,
            },
        }

    if i_ready and dep_diag.get("status") == STATUS_DEGRADED:
        reasons.append(
            str(dep_diag.get("reason_zh") or "超高档 IndexTTS 2.5 私有依赖存在降级告警。")
        )
        if dep_diag.get("action_zh"):
            actions.append(str(dep_diag["action_zh"]))
        return {
            "status": STATUS_DEGRADED,
            "tier": norm,
            "engine": "indextts25_gguf",
            "backend": req_backend,
            "reasons": reasons,
            "actions": actions,
            "components": components,
            "detail": {
                "indextts25": ist,
                "deps": dep_diag,
                "root_confined": True,
                "language_supported": True,
                "jp_unsupported": False,
            },
        }

    if i_ready:
        return {
            "status": STATUS_PASS,
            "tier": norm,
            "engine": "indextts25_gguf",
            "backend": req_backend,
            "reasons": [],
            "actions": [],
            "components": components,
            "detail": {
                "indextts25": ist,
                "deps": dep_diag,
                "root_confined": True,
                "language_supported": True,
                "jp_unsupported": False,
            },
        }

    reasons.append(
        str(ist.get("summary_zh") or "超高档 IndexTTS 2.5 Q8_0 尚未安装。")
    )
    actions.append("请在语音安装界面安装或离线导入超高档 IndexTTS 2.5 Q8_0 组件。")
    if jp_unsupported:
        reasons.append(jp_reason_zh)
        actions.append(jp_action_zh)
    return {
        "status": STATUS_MISSING,
        "tier": norm,
        "engine": "indextts25_gguf",
        "backend": "none",
        "reasons": reasons,
        "actions": actions,
        "components": components,
        "detail": {
            "indextts25": ist,
            "deps": dep_diag,
            "root_confined": root_confined,
            "language_supported": not jp_unsupported,
            "jp_unsupported": jp_unsupported,
        },
    }


def _inspect_manifest_state(
    data_dir: Path,
    *,
    runtime_dir: Path | None = None,
    install_root: Path | None = None,
) -> dict[str, Any]:
    rt_root = runtime_dir if runtime_dir is not None else voice_runtime_root(data_dir)
    manifest_path = voice_dependency_manifest_path_for_runtime(rt_root)
    resolved_install = _infer_install_root_fallback(data_dir, install_root)
    rt_prefix, _ = _resolve_runtime_relative_prefix(rt_root, data_dir, resolved_install)
    rel_display = (
        _rel_posix(manifest_path, data_dir)
        or _rel_posix(manifest_path, resolved_install)
        or _join_rel_prefix(rt_prefix, f"{VOICE_DEPS_DIR_NAME}/{VOICE_DEPENDENCY_MANIFEST_NAME}")
    )
    if not manifest_path.is_file():
        return {
            "exists": False,
            "valid": False,
            "status": STATUS_MISSING,
            "path": rel_display,
            "schema_version": None,
            "error": "manifest_missing",
        }
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "exists": True,
            "valid": False,
            "status": STATUS_DEGRADED,
            "path": rel_display,
            "schema_version": None,
            "error": f"invalid_json: {exc}",
        }
    if not isinstance(parsed, dict) or not isinstance(parsed.get("components"), list):
        return {
            "exists": True,
            "valid": False,
            "status": STATUS_DEGRADED,
            "path": rel_display,
            "schema_version": parsed.get("schema_version") if isinstance(parsed, dict) else None,
            "error": "invalid_schema",
        }
    try:
        _validate_manifest_payload(parsed)
    except ValueError as exc:
        return {
            "exists": True,
            "valid": False,
            "status": STATUS_DEGRADED,
            "path": rel_display,
            "schema_version": parsed.get("schema_version"),
            "error": f"unsafe_manifest: {exc}",
        }
    for key in ("runtime_root", "deps_root"):
        val = parsed.get(key)
        if val is not None and not _is_safe_relative_manifest_path(str(val)):
            return {
                "exists": True,
                "valid": False,
                "status": STATUS_DEGRADED,
                "path": rel_display,
                "schema_version": parsed.get("schema_version"),
                "error": f"unsafe_path:{key}",
            }
    from openvts_live.storage.hardware import compute_hardware_fingerprint

    current_hw_fp = compute_hardware_fingerprint()
    stored_hw_fp = str(parsed.get("hardware_fingerprint") or "").strip()
    if stored_hw_fp:
        if stored_hw_fp != current_hw_fp:
            return {
                "exists": True,
                "valid": False,
                "status": STATUS_UNVERIFIED,
                "path": rel_display,
                "schema_version": parsed.get("schema_version"),
                "error": f"hardware_fingerprint_mismatch:{stored_hw_fp}!={current_hw_fp}",
                "hardware_fingerprint": stored_hw_fp,
                "current_hardware_fingerprint": current_hw_fp,
                "hardware_verified": False,
                "hardware_fingerprint_missing": False,
            }
        return {
            "exists": True,
            "valid": True,
            "status": STATUS_PASS,
            "path": rel_display,
            "schema_version": parsed.get("schema_version"),
            "error": "",
            "hardware_fingerprint": stored_hw_fp,
            "current_hardware_fingerprint": current_hw_fp,
            "hardware_verified": True,
            "hardware_fingerprint_missing": False,
        }

    # Legacy manifest lacking hardware_fingerprint: never allow it to certify GPU tiers!
    parsed_tiers = parsed.get("tiers")
    claims_gpu_ready = False
    if isinstance(parsed_tiers, Mapping):
        for gpu_tier_key in ("medium", "high"):
            t_entry = parsed_tiers.get(gpu_tier_key)
            if not isinstance(t_entry, Mapping):
                continue
            t_status = str(t_entry.get("status") or "").strip().lower()
            t_backend = str(t_entry.get("backend") or "").strip().lower()
            if t_status == STATUS_PASS and t_backend not in ("", "cpu", "none"):
                claims_gpu_ready = True
                break
    if claims_gpu_ready:
        return {
            "exists": True,
            "valid": False,
            "status": STATUS_UNVERIFIED,
            "path": rel_display,
            "schema_version": parsed.get("schema_version"),
            "error": "hardware_fingerprint_missing",
            "hardware_fingerprint": "",
            "current_hardware_fingerprint": current_hw_fp,
            "hardware_verified": False,
            "hardware_fingerprint_missing": True,
        }
    return {
        "exists": True,
        "valid": True,
        "status": STATUS_PASS,
        "path": rel_display,
        "schema_version": parsed.get("schema_version"),
        "error": "",
        "hardware_fingerprint": "",
        "current_hardware_fingerprint": current_hw_fp,
        "hardware_verified": False,
        "hardware_fingerprint_missing": True,
    }


def _collect_environment_components(
    data_path: Path,
    install_root: Path,
    private_python: Mapping[str, Any],
    tiers: Mapping[str, Mapping[str, Any]],
    *,
    runtime_dir: Path | None = None,
    blocked: bool = False,
    blocked_status: str = STATUS_UNVERIFIED,
) -> list[dict[str, Any]]:
    rt_root = runtime_dir if runtime_dir is not None else voice_runtime_root(data_path)
    rt_prefix, rt_rel_base = _resolve_runtime_relative_prefix(rt_root, data_path, install_root)
    cache_dir = data_path / "cache"
    cache_rel_path = (
        (_rel_posix(cache_dir, install_root) or "cache")
        if rt_rel_base == "install_root"
        else "cache"
    )
    if blocked:
        return [
            {
                "id": "app_private_python",
                "category": "interpreter",
                "status": str(private_python.get("status") or STATUS_UNVERIFIED),
                "relative_base": "install_root",
                "relative_path": str(
                    private_python.get("relative_path") or "runtime/python/python.exe"
                ),
                "arch": _default_arch_label(),
            },
            {
                "id": "moss_tts_nano_models",
                "category": "model",
                "status": blocked_status,
                "relative_path": _join_rel_prefix(rt_prefix, "moss_nano"),
            },
            {
                "id": "cosyvoice3_ggml_runtime",
                "category": "native_runtime",
                "status": blocked_status,
                "relative_path": _join_rel_prefix(rt_prefix, "cosyvoice3_gguf"),
            },
            {
                "id": "indextts25_gguf",
                "category": "native_runtime",
                "status": blocked_status,
                "relative_path": _join_rel_prefix(rt_prefix, "indextts25"),
            },
            {
                "id": "hf_cache",
                "category": "frontend_cache",
                "status": blocked_status,
                "relative_path": _join_rel_prefix(rt_prefix, "hf_cache"),
            },
            {
                "id": "nltk_data",
                "category": "frontend_dictionary",
                "status": blocked_status,
                "relative_path": _join_rel_prefix(rt_prefix, "nltk_data"),
                "found": [],
                "missing": [],
            },
            {
                "id": "runtime_cache",
                "category": "runtime_cache",
                "status": STATUS_PASS if cache_dir.is_dir() else STATUS_UNVERIFIED,
                "relative_path": cache_rel_path,
            },
        ]

    hf_home = rt_root / "hf_cache"
    nltk_check = check_private_nltk_data(rt_root)

    moss_slot = locate_active_component_slot(rt_root, "moss_tts_nano")
    moss_rel_path = (
        _join_rel_prefix(rt_prefix, moss_slot["relative_payload_path"])
        if moss_slot is not None
        else _join_rel_prefix(rt_prefix, "moss_nano")
    )

    entries: list[dict[str, Any]] = [
        {
            "id": "app_private_python",
            "category": "interpreter",
            "status": str(private_python.get("status") or STATUS_UNVERIFIED),
            "relative_base": "install_root",
            "relative_path": str(
                private_python.get("relative_path") or "runtime/python/python.exe"
            ),
            "arch": _default_arch_label(),
        },
        {
            "id": "moss_tts_nano_models",
            "category": "model",
            "status": (
                STATUS_PASS
                if bool(((tiers.get("low") or {}).get("detail") or {}).get("moss", {}).get("ready"))
                else STATUS_MISSING
            ),
            "relative_path": moss_rel_path,
        },
        {
            "id": "cosyvoice3_ggml_runtime",
            "category": "native_runtime",
            "status": (
                STATUS_PASS
                if bool(
                    ((tiers.get("high") or {}).get("detail") or {})
                    .get("cosyvoice3", {})
                    .get("ready")
                )
                else STATUS_MISSING
            ),
            "relative_path": _join_rel_prefix(rt_prefix, "cosyvoice3_gguf"),
        },
        {
            "id": "indextts25_gguf",
            "category": "native_runtime",
            "status": str((tiers.get("xhigh") or {}).get("status") or STATUS_MISSING),
            "relative_path": _join_rel_prefix(rt_prefix, "indextts25"),
        },
        {
            "id": "hf_cache",
            "category": "frontend_cache",
            "status": STATUS_PASS if hf_home.is_dir() else STATUS_UNVERIFIED,
            "relative_path": _join_rel_prefix(rt_prefix, "hf_cache"),
        },
        {
            "id": "nltk_data",
            "category": "frontend_dictionary",
            "status": STATUS_PASS if nltk_check["ok"] else STATUS_MISSING,
            "relative_path": _join_rel_prefix(rt_prefix, "nltk_data"),
            "found": list(nltk_check["found"]),
            "missing": list(nltk_check["missing"]),
        },
        {
            "id": "runtime_cache",
            "category": "runtime_cache",
            "status": STATUS_PASS if cache_dir.is_dir() else STATUS_UNVERIFIED,
            "relative_path": cache_rel_path,
        },
    ]
    entries.extend(discover_runtime_dep_slots(rt_root, relative_prefix=rt_prefix))
    return entries


def check_voice_environment(
    data_dir: str | Path,
    *,
    active_tier: str | None = None,
    audio_config: Any = None,
    install_root: str | Path | None = None,
    runtime_dir: str | Path | None = None,
    deep: bool = False,
    candidate_dirs: Mapping[str, str | Path] | None = None,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Audit app-private Python, all four voice tiers, candidate probes, and manifest."""
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    rt_meta = resolve_voice_runtime_dir(
        data_path,
        audio_config=audio_config,
        runtime_dir=runtime_dir,
        install_root=resolved_install,
    )
    rt_root = Path(rt_meta["path"])
    deps_root = voice_deps_root_for_runtime(rt_root)

    private_python = _check_private_python(
        resolved_install,
        python_executable=python_executable,
    )
    private_py_ok = private_python["status"] == STATUS_PASS
    rt_blocked = bool(
        rt_meta.get("blocked")
        or not rt_meta.get("inside_install_root")
        or rt_meta.get("unsafe_reparse")
    )
    blocked_status = STATUS_MISSING if not rt_meta["exists"] else STATUS_UNVERIFIED

    tiers: dict[str, dict[str, Any]] = {}
    if rt_blocked:
        blocked_reason_zh = (
            f"配置的语音运行目录位于当前安装目录之外（{rt_root}），已阻止从外部旧路径探测或加载。"
            if not rt_meta["inside_install_root"]
            else (
                f"配置的语音运行目录包含符号链接或目录联接点（{rt_meta['reparse_ancestor']}），"
                "已阻止探测或加载。"
            )
        )
        blocked_action = (
            str(rt_meta.get("migration_hint") or "").strip()
            or "请运行 --migrate-storage 迁移存储或手动更新配置。"
        )
        for t in _VALID_TIERS:
            tier_reasons = [blocked_reason_zh]
            if not private_py_ok and t in _PYTHON_DEPENDENT_TIERS:
                tier_reasons.append(private_python["reason_zh"])
            tiers[t] = {
                "tier": t,
                "status": blocked_status,
                "engine": "",
                "backend": "blocked",
                "reasons": tier_reasons,
                "actions": [blocked_action],
                "detail": {
                    "blocked": True,
                    "blocked_reason": str(rt_meta.get("blocked_reason") or ""),
                    "runtime_dir": str(rt_root),
                    "inside_install_root": bool(rt_meta["inside_install_root"]),
                    "unsafe_reparse": bool(rt_meta["unsafe_reparse"]),
                },
            }
    else:
        shared_gsv_status: dict[str, Any] | None = None
        for t in _VALID_TIERS:
            if t in ("low", "medium", "high") and shared_gsv_status is None:
                shared_gsv_status = _safe_call_gpt_sovits_status(
                    rt_root, audio_config=audio_config
                )
            tier_res = check_tier_readiness(
                t,
                data_path,
                audio_config=audio_config,
                deep=deep,
                candidate_dirs=candidate_dirs,
                install_root=resolved_install,
                runtime_dir=rt_root,
                _cached_gsv_status=shared_gsv_status if t in ("low", "medium", "high") else None,
                _private_python_path=private_python.get("path") if private_py_ok else None,
            )
            # Never claim release readiness by borrowing dev/global Python.
            if (
                not private_py_ok
                and t in _PYTHON_DEPENDENT_TIERS
                and tier_res["status"] == STATUS_PASS
            ):
                tier_res = dict(tier_res)
                tier_res["status"] = STATUS_UNVERIFIED
                tier_res["reasons"] = [*tier_res.get("reasons", []), private_python["reason_zh"]]
                py_repair = str(private_python.get("repair_hint") or _PRIVATE_PYTHON_REPAIR_HINT_ZH)
                tier_res["actions"] = [
                    *tier_res.get("actions", []),
                    py_repair,
                ]
            if rt_meta["configured_missing"] and rt_meta["migration_hint"]:
                tier_res = dict(tier_res)
                if rt_meta["migration_hint"] not in tier_res.get("actions", []):
                    tier_res["actions"] = [*tier_res.get("actions", []), rt_meta["migration_hint"]]
            tiers[t] = tier_res

    # Deep probes execute real imports in the private interpreter/venv (not just
    # file presence or exit codes) and can certify or downgrade installed tiers.
    if deep and private_py_ok and not rt_blocked:
        if any(tiers[tier_name]["status"] != STATUS_MISSING for tier_name in ("low", "medium")):
            private_py = Path(str(private_python.get("path") or ""))
            probe_kwargs: dict[str, Any] = {
                "data_dir": data_path,
                "timeout": 45.0,
            }
            if isinstance(shared_gsv_status, Mapping):
                gsv_pydeps_raw = str(shared_gsv_status.get("pydeps_dir") or "").strip()
                if gsv_pydeps_raw:
                    gsv_pydeps_p = Path(gsv_pydeps_raw).expanduser().absolute()
                    if (
                        gsv_pydeps_p.is_dir()
                        and _find_reparse_ancestor(gsv_pydeps_p) is None
                        and (
                            _is_within_lexical_and_real(gsv_pydeps_p, resolved_install)
                            or _is_within_lexical_and_real(gsv_pydeps_p, rt_root)
                        )
                    ):
                        probe_kwargs["extra_sys_path"] = [gsv_pydeps_p]
            gsv_probe = probe_python_runtime(
                private_py,
                ("torch", "numpy", "soundfile", "transformers"),
                **probe_kwargs,
            )
            for tier_name in ("low", "medium"):
                if tiers[tier_name]["status"] != STATUS_MISSING:
                    tiers[tier_name] = _record_deep_probe(
                        tiers[tier_name],
                        probe_name="gpt_sovits_python_deps",
                        probe=gsv_probe,
                        failure_status=STATUS_MISSING,
                        reason="应用私有 Python 无法导入 GPT-SoVITS v2ProPlus 运行依赖",
                        action=(
                            "请在应用私有语音运行时中修复 torch/numpy/soundfile/transformers，"
                            "不要借用开发机 Python。"
                        ),
                    )
            # For medium GPU tier, importing CPU-only or wrong-vendor PyTorch is NOT GPU-ready.
            med_cur = tiers["medium"]
            med_cur_detail = dict(med_cur.get("detail") or {})
            req_med_be = str(
                med_cur_detail.get("requested_backend") or med_cur.get("backend") or "auto"
            ).strip().lower()
            if (
                gsv_probe.get("ok")
                and med_cur["status"] != STATUS_MISSING
                and req_med_be != "cpu"
                and bool(med_cur_detail.get("gpu_hardware_compatible", True))
                and not bool(med_cur_detail.get("jp_unsupported", False))
            ):
                med = dict(med_cur)
                med_detail = dict(med_cur_detail)
                torch_gpu = gsv_probe.get("torch_gpu")
                torch_ver_str = str(
                    (gsv_probe.get("modules") or {}).get("torch") or ""
                ).strip().lower()
                gpu_verified = False
                gpu_fail_reason = ""
                gpu_fail_code = "cpu_only"
                actual_gpu_be = "cpu"
                if isinstance(torch_gpu, Mapping) and torch_gpu:
                    tg_avail = bool(torch_gpu.get("available", False))
                    tg_be = str(torch_gpu.get("backend") or "cpu").strip().lower()
                    if req_med_be == "rocm":
                        if tg_avail and tg_be == "rocm":
                            gpu_verified = True
                            actual_gpu_be = "rocm"
                        else:
                            gpu_fail_code = "cpu_only" if tg_be == "cpu" else "gpu_backend_mismatch"
                            gpu_fail_reason = (
                                "当前应用私有 Python 中的 PyTorch 不支持 AMD ROCm GPU"
                                f"（实测后端={tg_be}，torch={torch_ver_str or 'unknown'}），"
                                "不可按 ROCm 就绪报告。"
                            )
                    elif req_med_be == "cuda":
                        if tg_avail and tg_be == "cuda":
                            gpu_verified = True
                            actual_gpu_be = "cuda"
                        else:
                            gpu_fail_code = "cpu_only" if tg_be == "cpu" else "gpu_backend_mismatch"
                            gpu_fail_reason = (
                                "当前应用私有 Python 中的 PyTorch 不支持 NVIDIA CUDA GPU"
                                f"（实测后端={tg_be}，torch={torch_ver_str or 'unknown'}），"
                                "不可按 CUDA 就绪报告。"
                            )
                    elif req_med_be == "directml":
                        if tg_avail and tg_be == "directml":
                            gpu_verified = True
                            actual_gpu_be = "directml"
                        else:
                            gpu_fail_code = "gpu_backend_mismatch"
                            gpu_fail_reason = (
                                "当前应用私有 Python 中的 PyTorch 不支持 DirectML GPU，"
                                "不可按 DirectML 就绪报告。"
                            )
                    else:  # auto
                        if tg_avail and tg_be in ("rocm", "cuda", "directml"):
                            gpu_verified = True
                            actual_gpu_be = tg_be
                        else:
                            gpu_fail_code = "cpu_only" if tg_be == "cpu" else "gpu_backend_mismatch"
                            gpu_fail_reason = (
                                "当前应用私有 Python 中的 PyTorch 仅具备 CPU 能力"
                                f"（实测后端={tg_be}，torch={torch_ver_str or 'unknown'}），"
                                "中档 GPU 加速不可用，不可按 GPU 就绪报告。"
                            )
                elif "+cpu" in torch_ver_str or (
                    torch_ver_str
                    and not any(tok in torch_ver_str for tok in ("+cu", "+rocm", "+hip"))
                ):
                    gpu_fail_code = "cpu_only"
                    gpu_fail_reason = (
                        f"当前应用私有 Python 安装的是纯 CPU 版 PyTorch（{torch_ver_str}），"
                        "中档 GPU 加速不可用，不可按 GPU 就绪报告。"
                    )
                else:
                    gpu_verified = True
                    actual_gpu_be = str(
                        med_detail.get("resolved_backend") or med.get("backend") or req_med_be
                    )

                if gpu_verified:
                    med["status"] = STATUS_PASS
                    med["backend"] = actual_gpu_be
                    med["reasons"] = []
                    med["actions"] = []
                    med_detail["gpu_runtime_verified"] = True
                    med_detail["gpu_backend_status"] = "verified_runtime"
                    comps = [dict(c) for c in (med.get("components") or [])]
                    if comps:
                        comps[0]["status"] = STATUS_PASS
                        comps[0]["backend"] = actual_gpu_be
                    med["components"] = comps
                    med["detail"] = med_detail
                    tiers["medium"] = med
                else:
                    med["status"] = STATUS_DEGRADED
                    med["backend"] = "cpu"
                    med["reasons"] = [gpu_fail_reason]
                    med["actions"] = [
                        "请在应用私有语音运行时中安装适配本机显卡的 GPU 版 PyTorch，或切回标准档（CPU）。",
                    ]
                    med_detail["gpu_runtime_verified"] = False
                    med_detail["gpu_backend_status"] = gpu_fail_code
                    comps = [dict(c) for c in (med.get("components") or [])]
                    if comps:
                        comps[0]["status"] = STATUS_DEGRADED
                        comps[0]["backend"] = "cpu"
                    med["components"] = comps
                    med["detail"] = med_detail
                    tiers["medium"] = med

        # OpenVoice V2 / MeloTTS has been removed; high tier CosyVoice3 uses native C++ GGUF.

        xhigh = tiers["xhigh"]
        idx_detail = (xhigh.get("detail") or {}).get("indextts25")
        if isinstance(idx_detail, Mapping):
            existing_resampler = idx_detail.get("resampler")
            idx_cpu_raw = idx_detail.get("runtime_cpu_dir") or idx_detail.get("runtime_dir")
            resampler_probe: dict[str, Any] | None = None
            if isinstance(existing_resampler, Mapping) and existing_resampler.get("status"):
                resampler_probe = dict(existing_resampler)
            elif idx_cpu_raw:
                idx_rt_dir = Path(str(idx_cpu_raw)).expanduser().absolute()
                if idx_rt_dir.is_dir() and _find_reparse_ancestor(idx_rt_dir) is None:
                    resampler_probe = probe_audio_cpp_resampler(
                        idx_rt_dir,
                        reference_rate_hz=24000,
                        encoder_rate_hz=16000,
                    )
            if resampler_probe is not None:
                updated_xh = dict(xhigh)
                detail_xh = dict(updated_xh.get("detail") or {})
                detail_xh["resampler_probe"] = resampler_probe
                updated_xh["detail"] = detail_xh
                if resampler_probe.get("fallback_warning_detected"):
                    updated_xh["status"] = STATUS_DEGRADED
                    updated_xh["reasons"] = [
                        *list(updated_xh.get("reasons") or []),
                        str(resampler_probe.get("reason_zh") or "检测到 libsoxr 重采样回退告警。"),
                    ]
                    if resampler_probe.get("action_zh"):
                        updated_xh["actions"] = [
                            *list(updated_xh.get("actions") or []),
                            str(resampler_probe["action_zh"]),
                        ]
                tiers["xhigh"] = updated_xh

    cand_map = dict(candidate_dirs or {})
    voxcpm_dir = cand_map.get("voxcpm2") or cand_map.get("audio_cpp")
    if voxcpm_dir is not None:
        voxcpm_probe = probe_audio_cpp_resampler(voxcpm_dir)
        voxcpm_entry = {
            "integrated": False,
            "blocks_tiers": False,
            **voxcpm_probe,
        }
    else:
        voxcpm_entry = {
            "integrated": False,
            "blocks_tiers": False,
            "status": STATUS_UNVERIFIED,
            "reason_zh": "VoxCPM2 为未集成候选引擎，不影响已集成语音档位。",
            "action_zh": "",
            "reference_rate_hz": VOXCPM_REFERENCE_RATE_HZ,
            "encoder_rate_hz": VOXCPM_ENCODER_RATE_HZ,
        }

    candidates: dict[str, dict[str, Any]] = {
        "voxcpm2": voxcpm_entry,
        "index25": {
            "integrated": True,
            "blocks_tiers": False,
            "tier": "xhigh",
            "status": str((tiers.get("xhigh") or {}).get("status") or STATUS_MISSING),
            "reason_zh": "IndexTTS 2.5 Q8_0 已集成至超高档（xhigh）。",
            "action_zh": "",
        },
    }

    rt_prefix, rt_rel_base = _resolve_runtime_relative_prefix(rt_root, data_path, resolved_install)
    if rt_blocked:
        manifest_state = {
            "exists": False,
            "valid": False,
            "status": blocked_status,
            "path": str(rt_root / VOICE_DEPS_DIR_NAME / VOICE_DEPENDENCY_MANIFEST_NAME),
            "schema_version": None,
            "error": f"blocked:{rt_meta.get('blocked_reason') or 'outside_install_root'}",
        }
    else:
        manifest_state = _inspect_manifest_state(
            data_path,
            runtime_dir=rt_root,
            install_root=resolved_install,
        )
        # Reconcile cross-machine hardware fingerprint invalidation or legacy
        # fingerprint-less manifest with GPU tier readiness (CPU tiers stay independent).
        if manifest_state.get("exists") and not manifest_state.get("hardware_verified", False):
            hw_fp_missing = bool(manifest_state.get("hardware_fingerprint_missing", False))
            fp_reason = (
                "旧版语音环境清单缺少硬件指纹，GPU 档位不可仅凭本地文件/旧印章直接报就绪，需在本机重新验证。"
                if hw_fp_missing
                else "检测到跨机或显卡硬件变更（硬件指纹不匹配），GPU 档位需在本机重新验证或修复后才可启用。"
            )
            fp_action = "请运行语音环境修复或在设置页重新校验/安装适配当前显卡的运行时（标准档 CPU 可独立使用）。"
            has_gpu_tier_installed = False
            for gpu_tier_name in ("medium", "high"):
                t_info = tiers.get(gpu_tier_name)
                if not isinstance(t_info, Mapping):
                    continue
                t_status = str(t_info.get("status") or "")
                t_backend = str(t_info.get("backend") or "").strip().lower()
                t_detail = t_info.get("detail") or {}
                req_gpu_be = str(
                    t_detail.get("requested_backend")
                    or (t_detail.get("backend_eval") or {}).get("requested_backend")
                    or t_backend
                ).strip().lower()
                if t_status != STATUS_MISSING and req_gpu_be not in ("", "cpu", "none"):
                    has_gpu_tier_installed = True
                if t_status != STATUS_PASS or t_backend in ("", "cpu", "none"):
                    continue
                # Live deep verification on this machine may confirm GPU runtime capability.
                live_verified = False
                if gpu_tier_name == "medium":
                    live_verified = bool(t_detail.get("gpu_runtime_verified", False))
                elif gpu_tier_name == "high":
                    be_eval = t_detail.get("backend_eval") or {}
                    live_verified = bool(deep and be_eval.get("entries"))
                if not live_verified:
                    updated_t = dict(t_info)
                    updated_t["status"] = STATUS_UNVERIFIED
                    updated_t["backend"] = "cpu"
                    updated_t["reasons"] = [*list(updated_t.get("reasons") or []), fp_reason]
                    updated_t["actions"] = [*list(updated_t.get("actions") or []), fp_action]
                    upd_detail = dict(t_detail)
                    upd_detail["hardware_fingerprint_verified"] = False
                    updated_t["detail"] = upd_detail
                    comps = [dict(c) for c in (updated_t.get("components") or [])]
                    if comps:
                        comps[0]["status"] = STATUS_UNVERIFIED
                        comps[0]["backend"] = "cpu"
                    updated_t["components"] = comps
                    tiers[gpu_tier_name] = updated_t
            if hw_fp_missing and has_gpu_tier_installed and manifest_state.get("valid", False):
                manifest_state = dict(manifest_state)
                manifest_state["valid"] = False
                manifest_state["status"] = STATUS_UNVERIFIED
                manifest_state["error"] = "hardware_fingerprint_missing"
    components = _collect_environment_components(
        data_path,
        resolved_install,
        private_python,
        tiers,
        runtime_dir=rt_root,
        blocked=rt_blocked,
        blocked_status=blocked_status,
    )

    # Compute overall_status scoped to active_tier when given; otherwise missing
    # optional tiers must never fail installed tiers.
    if active_tier is not None and str(active_tier).strip():
        scoped_tier = _normalize_tier(active_tier)
        overall_status = tiers[scoped_tier]["status"]
    else:
        # When no active_tier is scoped, medium shares GPT-SoVITS weights with low:
        # a CPU-only low installation should not degrade overall_status solely because
        # optional GPU PyTorch for medium is absent or unverified.
        installed_statuses = [
            info["status"]
            for t_name, info in tiers.items()
            if info["status"] != STATUS_MISSING
            and not (
                t_name == "medium"
                and tiers["low"]["status"] == STATUS_PASS
                and info["status"] in (STATUS_DEGRADED, STATUS_UNVERIFIED)
                and not bool((info.get("detail") or {}).get("jp_unsupported", False))
            )
        ]
        if not installed_statuses:
            overall_status = STATUS_MISSING
        elif STATUS_DEGRADED in installed_statuses:
            overall_status = STATUS_DEGRADED
        elif STATUS_UNVERIFIED in installed_statuses:
            overall_status = STATUS_UNVERIFIED
        else:
            overall_status = STATUS_PASS

    ready_tiers = [t for t, info in tiers.items() if info["status"] == STATUS_PASS]
    degraded_tiers = [t for t, info in tiers.items() if info["status"] == STATUS_DEGRADED]
    unverified_tiers = [t for t, info in tiers.items() if info["status"] == STATUS_UNVERIFIED]
    private_repair_hint = (
        str(private_python.get("repair_hint") or _PRIVATE_PYTHON_REPAIR_HINT_ZH)
        if not private_py_ok
        else ""
    )
    summary_parts = [f"overall={overall_status}"]
    if rt_blocked and rt_meta.get("migration_hint"):
        summary_parts.append(str(rt_meta["migration_hint"]))
    elif not private_py_ok and private_repair_hint:
        summary_parts.append(private_repair_hint)
    if ready_tiers:
        summary_parts.append(f"就绪档位：{','.join(ready_tiers)}")
    if degraded_tiers:
        summary_parts.append(f"降级档位：{','.join(degraded_tiers)}")
    if unverified_tiers:
        summary_parts.append(f"未验证档位：{','.join(unverified_tiers)}")
    if not ready_tiers and not degraded_tiers and not unverified_tiers and not rt_blocked:
        summary_parts.append("尚未安装任何语音档位")

    return {
        "schema_version": VOICE_ENV_SCHEMA_VERSION,
        "install_root": str(resolved_install),
        "data_dir": str(data_path),
        "runtime_root": str(rt_root),
        "runtime_root_relative": rt_prefix,
        "relative_base": rt_rel_base,
        "runtime_dir_meta": rt_meta,
        "runtime_blocked": rt_blocked,
        "blocked": rt_blocked,
        "blocked_reason": str(rt_meta.get("blocked_reason") or ""),
        "migration_hint": str(rt_meta.get("migration_hint") or ""),
        "repair_hint": private_repair_hint,
        "deps_root": str(deps_root),
        "private_python": private_python,
        "tiers": tiers,
        "ready_tiers": ready_tiers,
        "degraded_tiers": degraded_tiers,
        "unverified_tiers": unverified_tiers,
        "candidates": candidates,
        "components": components,
        "manifest": manifest_state,
        "overall_status": overall_status,
        "summary_zh": "；".join(summary_parts),
    }


def evaluate_tier_with_guard(
    tier: str,
    data_dir: str | Path,
    *,
    audio_config: Any = None,
    install_root: str | Path | None = None,
    runtime_dir: str | Path | None = None,
    deep: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Evaluate one tier through the unified private-Python + dependency environment guard."""
    norm = _normalize_tier(tier)
    report = check_voice_environment(
        data_dir,
        active_tier=norm,
        audio_config=audio_config,
        install_root=install_root,
        runtime_dir=runtime_dir,
        deep=deep,
    )
    tier_info = report["tiers"][norm]
    ready = bool(tier_info.get("status") == STATUS_PASS)
    reasons = [str(r) for r in (tier_info.get("reasons") or []) if str(r).strip()]
    first_reason = "" if ready else (reasons[0] if reasons else str(report.get("summary_zh") or ""))
    return ready, first_reason, report


# ---------------------------------------------------------------------------
# Portable manifest write, stamp refresh & offline atomic repair
# ---------------------------------------------------------------------------


_VALID_MANIFEST_RELATIVE_BASES: frozenset[str] = frozenset({"data_dir", "install_root"})


def _validate_manifest_payload(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("Manifest payload must be a mapping")
    if "schema_version" not in payload:
        raise ValueError("Manifest payload missing schema_version")
    if "relative_base" in payload:
        rel_base = payload["relative_base"]
        if not isinstance(rel_base, str) or rel_base not in _VALID_MANIFEST_RELATIVE_BASES:
            raise ValueError(f"Manifest relative_base is invalid: {rel_base!r}")
    for path_key in ("runtime_root", "deps_root"):
        if path_key in payload and not _is_safe_relative_manifest_path(str(payload[path_key])):
            raise ValueError(f"Manifest path must be relative without traversal: {path_key}")
    caches = payload.get("caches")
    if isinstance(caches, Mapping):
        for ck, cv in caches.items():
            if not _is_safe_relative_manifest_path(str(cv)):
                raise ValueError(f"Manifest cache path must be relative: {ck}={cv!r}")
    private_py = payload.get("private_python")
    if isinstance(private_py, Mapping):
        if "relative_base" in private_py:
            py_base = private_py["relative_base"]
            if not isinstance(py_base, str) or py_base != "install_root":
                raise ValueError(f"Manifest private_python.relative_base is invalid: {py_base!r}")
        if "relative_path" in private_py:
            py_rel = private_py["relative_path"]
            if not isinstance(py_rel, str) or not _is_safe_relative_manifest_path(py_rel):
                raise ValueError(f"Manifest private_python.relative_path is unsafe: {py_rel!r}")
    components = payload.get("components")
    if not isinstance(components, list):
        raise ValueError("Manifest payload components must be a list")
    for comp in components:
        if not isinstance(comp, Mapping):
            raise ValueError("Manifest component entry must be a mapping")
        comp_id = str(comp.get("id") or "")
        if "relative_base" in comp:
            comp_base = comp["relative_base"]
            if not isinstance(comp_base, str) or comp_base not in _VALID_MANIFEST_RELATIVE_BASES:
                raise ValueError(f"Manifest component relative_base is invalid: {comp_base!r}")
            if comp_id == "app_private_python" and comp_base != "install_root":
                raise ValueError(
                    "Manifest app_private_python relative_base must be "
                    f"'install_root': {comp_base!r}"
                )
        rel = comp.get("relative_path")
        if rel is not None and not _is_safe_relative_manifest_path(str(rel)):
            raise ValueError(f"Manifest component path must be relative: {rel!r}")


def _build_default_manifest_payload(
    data_dir: str | Path,
    *,
    install_root: str | Path | None = None,
    audio_config: Any = None,
    runtime_dir: str | Path | None = None,
    env_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if env_report is None:
        env_report = check_voice_environment(
            data_dir,
            audio_config=audio_config,
            install_root=install_root,
            runtime_dir=runtime_dir,
        )
    from openvts_live.storage.hardware import compute_hardware_fingerprint

    hw_fp = compute_hardware_fingerprint()
    rt_prefix = str(env_report.get("runtime_root_relative") or VOICE_RUNTIME_DIR_NAME)
    rt_rel_base = str(env_report.get("relative_base") or "data_dir")
    cache_prefix = (
        (
            _rel_posix(
                Path(env_report["data_dir"]) / "cache",
                Path(env_report["install_root"]),
            )
            or "cache"
        )
        if rt_rel_base == "install_root"
        else "cache"
    )
    return {
        "schema_version": VOICE_ENV_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "relative_base": rt_rel_base,
        "hardware_fingerprint": hw_fp,
        "runtime_root": rt_prefix,
        "deps_root": _join_rel_prefix(rt_prefix, VOICE_DEPS_DIR_NAME),
        "caches": {
            "hf_home": _join_rel_prefix(rt_prefix, "hf_cache"),
            "hf_hub_cache": _join_rel_prefix(rt_prefix, "hf_cache/hub"),
            "nltk_data": _join_rel_prefix(rt_prefix, "nltk_data"),
            "torch_cache": _join_rel_prefix(cache_prefix, "torch"),
            "modelscope_cache": _join_rel_prefix(cache_prefix, "modelscope"),
            "xdg_cache": _join_rel_prefix(cache_prefix, "xdg"),
        },
        "private_python": {
            "status": env_report["private_python"]["status"],
            "exists": bool(env_report["private_python"]["exists"]),
            "relative_base": "install_root",
            "relative_path": str(env_report["private_python"]["relative_path"]),
        },
        "tiers": {
            tier: {
                "status": info["status"],
                "engine": info["engine"],
                "backend": info["backend"],
            }
            for tier, info in env_report["tiers"].items()
        },
        "candidates": {
            name: {
                "integrated": bool(info.get("integrated", False)),
                "status": info["status"],
            }
            for name, info in env_report["candidates"].items()
        },
        "components": env_report["components"],
    }


def write_voice_dependency_manifest(
    data_dir: str | Path,
    payload: Mapping[str, Any] | None = None,
    *,
    install_root: str | Path | None = None,
    audio_config: Any = None,
    runtime_dir: str | Path | None = None,
    env_report: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``voice-dependencies.json`` with relative paths and rollback on error."""
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    rt_meta = resolve_voice_runtime_dir(
        data_path,
        audio_config=audio_config,
        runtime_dir=runtime_dir,
        install_root=resolved_install,
    )
    rt_root = Path(rt_meta["path"])
    deps_root = voice_deps_root_for_runtime(rt_root)
    bad = _find_reparse_ancestor(deps_root)
    if bad is not None:
        raise ValueError(f"Cannot write voice manifest under reparse/symlink path: {bad}")

    manifest_payload = (
        dict(payload)
        if payload is not None
        else _build_default_manifest_payload(
            data_path,
            install_root=resolved_install,
            audio_config=audio_config,
            runtime_dir=rt_root,
            env_report=env_report,
        )
    )
    _validate_manifest_payload(manifest_payload)

    deps_root.mkdir(parents=True, exist_ok=True)
    manifest_path = deps_root / VOICE_DEPENDENCY_MANIFEST_NAME
    if _is_reparse_or_symlink(manifest_path):
        raise ValueError(f"Refusing to overwrite symlink/reparse manifest: {manifest_path}")

    previous_bytes: bytes | None = None
    if manifest_path.is_file():
        with contextlib.suppress(OSError):
            previous_bytes = manifest_path.read_bytes()

    serialized = json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".voice-deps.",
        suffix=".tmp",
        dir=str(deps_root),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, manifest_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        if previous_bytes is not None:
            with contextlib.suppress(OSError):
                manifest_path.write_bytes(previous_bytes)
        raise

    return manifest_path


_SHIM_SHEBANG_PATH_RE = re.compile(rb"#![ \t]*\"?([A-Za-z]:[\\/][^\"'\r\n\x00]+)")
_SHIM_PYTHON_PATH_RE = re.compile(
    rb"([A-Za-z]:[\\/][^\"'\r\n\x00<>|*?;]*?python[^\"'\r\n\x00<>|*?;]*)",
    re.IGNORECASE,
)
_SHIM_SCRIPT_ABS_PATH_RE = re.compile(rb"([A-Za-z]:[\\/][^\"'\r\n\x00<>|*?;]+)")
_SHIM_MAX_INSPECT_BYTES = 4 * 1024 * 1024


def _preflight_repair_targets(
    rt_root: Path,
    resolved_install: Path,
    *,
    rt_meta: Mapping[str, Any],
    audio_config: Any = None,
) -> tuple[str, str] | None:
    """Validate all repair write targets before creating dirs or writing files."""
    del audio_config
    default_hint = (
        str(rt_meta.get("migration_hint") or "").strip()
        or (
            f"配置的语音运行目录位于当前安装目录之外（{rt_root}），修复模式不会修改外部目录；"
            "请运行 --migrate-storage 迁移存储或手动更新配置。"
        )
    )
    if not _is_within_lexical_and_real(rt_root, resolved_install):
        return f"configured_runtime_dir_outside_install_root:{rt_root}", default_hint

    deps_root = voice_deps_root_for_runtime(rt_root)
    manifest_path = voice_dependency_manifest_path_for_runtime(rt_root)
    vl_stamp = rt_root / ".voicelab_ready.json"
    indextts25_root = rt_root / "indextts25"
    indextts25_stamp = indextts25_root / "ready.json"

    targets: tuple[tuple[str, Path], ...] = (
        ("runtime_root", rt_root),
        ("deps_root", deps_root),
        ("manifest_path", manifest_path),
        ("voicelab_stamp", vl_stamp),
        ("indextts25_root", indextts25_root),
        ("indextts25_stamp", indextts25_stamp),
    )
    for label, target in targets:
        bad = _find_reparse_ancestor(target)
        if bad is not None:
            return f"reparse_target:{label}:{bad}", ""
        if not _is_within_lexical_and_real(target, resolved_install):
            return f"write_target_outside_install_root:{label}:{target}", default_hint
    return None


def _is_stale_script_shim(file_path: Path, install_root: Path) -> bool:
    suffix = file_path.suffix.lower()
    if suffix not in (".exe", ".cmd", ".bat"):
        return False
    try:
        if file_path.stat(follow_symlinks=False).st_size > _SHIM_MAX_INSPECT_BYTES:
            return False
        raw = file_path.read_bytes()
    except OSError:
        return False
    raw_low = raw.lower()
    if b"python_embeded" in raw_low:
        return True
    if suffix == ".exe" and b"python" not in raw_low:
        return False
    for pattern in (_SHIM_SHEBANG_PATH_RE, _SHIM_PYTHON_PATH_RE):
        for match in pattern.finditer(raw):
            cand = match.group(1).decode("utf-8", errors="ignore").strip().strip('"\' ')
            if cand and not _is_within(cand, install_root):
                return True
    if suffix in (".cmd", ".bat"):
        for match in _SHIM_SCRIPT_ABS_PATH_RE.finditer(raw):
            cand = match.group(1).decode("utf-8", errors="ignore").strip().strip('"\' ')
            if not cand:
                continue
            if cand.lower().startswith("c:\\windows") or cand.lower().startswith("c:/windows"):
                continue
            if not _is_within(cand, install_root):
                return True
    return False


def _cleanup_private_install_residue(install_root: Path) -> list[str]:
    """Conservatively remove stale Scripts shims and external direct_url provenance."""
    actions: list[str] = []
    runtime_py = install_root / "runtime" / "python"
    if (
        not runtime_py.is_dir()
        or _find_reparse_ancestor(runtime_py) is not None
        or not _is_within_lexical_and_real(runtime_py, install_root)
    ):
        return actions

    removed_shims = 0
    scripts_dir = runtime_py / "Scripts"
    if (
        scripts_dir.is_dir()
        and _find_reparse_ancestor(scripts_dir) is None
        and _is_within_lexical_and_real(scripts_dir, install_root)
    ):
        with contextlib.suppress(OSError):
            for entry in sorted(scripts_dir.iterdir(), key=lambda p: p.name.lower()):
                if _is_reparse_or_symlink(entry) or not entry.is_file():
                    continue
                if _is_stale_script_shim(entry, install_root):
                    with contextlib.suppress(OSError):
                        entry.unlink()
                        removed_shims += 1
    if removed_shims > 0:
        actions.append(f"removed_stale_script_shims:{removed_shims}")

    removed_direct_urls = 0
    removed_editable = 0
    site_packages = runtime_py / "Lib" / "site-packages"
    if (
        site_packages.is_dir()
        and _find_reparse_ancestor(site_packages) is None
        and _is_within_lexical_and_real(site_packages, install_root)
    ):
        with contextlib.suppress(OSError):
            for dist_info in sorted(
                site_packages.glob("*.dist-info"), key=lambda p: p.name.lower()
            ):
                if not dist_info.is_dir() or _is_reparse_or_symlink(dist_info):
                    continue
                direct_url = dist_info / "direct_url.json"
                if not direct_url.is_file() or _is_reparse_or_symlink(direct_url):
                    continue
                try:
                    parsed = json.loads(direct_url.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                dir_info = parsed.get("dir_info")
                is_editable = isinstance(dir_info, dict) and bool(dir_info.get("editable"))
                url_raw = str(parsed.get("url") or "").strip()
                local_target = _file_url_to_local_path(url_raw)
                points_outside = bool(
                    local_target is not None
                    and not _is_within_lexical_and_real(local_target, install_root)
                )
                if is_editable or points_outside:
                    with contextlib.suppress(OSError):
                        direct_url.unlink()
                        removed_direct_urls += 1

            for pattern in ("__editable__.openvts_live*", "__editable___openvts_live*"):
                for leftover in sorted(site_packages.glob(pattern), key=lambda p: p.name.lower()):
                    if _is_reparse_or_symlink(leftover) or not leftover.is_file():
                        continue
                    with contextlib.suppress(OSError):
                        leftover.unlink()
                        removed_editable += 1

    if removed_direct_urls > 0:
        actions.append(f"removed_stale_direct_url:{removed_direct_urls}")
    if removed_editable > 0:
        actions.append(f"removed_stale_editable:{removed_editable}")
    return actions


def _refresh_ready_stamps_portable(
    rt_root: Path,
    install_root: Path,
    *,
    audio_config: Any = None,
) -> list[str]:
    """Atomically rewrite stale absolute path fields in existing voice ready stamps."""
    actions: list[str] = []
    private_py = _check_private_python(install_root)
    rel_private_py = str(private_py.get("relative_path") or "runtime/python/python.exe")

    vl_stamp = rt_root / ".voicelab_ready.json"
    if vl_stamp.is_file() and _find_reparse_ancestor(vl_stamp) is None:
        try:
            parsed = json.loads(vl_stamp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, dict):
            updated = dict(parsed)
            changed = False
            desired_vl = {
                "python_exe": rel_private_py,
                "checkpoints_dir": "checkpoints",
                "hf_home": "hf_cache",
                "nltk_data": "nltk_data",
                "target_dir": ".",
            }
            for key, rel_val in desired_vl.items():
                if key in updated:
                    cur = str(updated.get(key) or "").strip()
                    if cur != rel_val and (
                        os.path.isabs(cur) or ":" in cur or "\\" in cur or not cur
                    ):
                        updated[key] = rel_val
                        changed = True
            if changed:
                _atomic_write_json_file(vl_stamp, updated)
                actions.append("refreshed_voicelab_stamp")

    del audio_config
    return actions


def repair_voice_environment(
    data_dir: str | Path,
    *,
    install_root: str | Path | None = None,
    audio_config: Any = None,
    runtime_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Offline repair for voice dependency layout, portable stamps, and manifest.

    Creates ``<tts_runtime>/deps`` if missing, atomically refreshes stale absolute
    paths in existing ready stamps, cleans stale app-private install residue, and
    rebuilds ``voice-dependencies.json``. Never modifies model weights, user
    configs, presets, or any runtime/venv path outside the current install root.
    Honest status: ``pass`` only when both manifest AND environment overall_status
    are ``pass``; ``unverified`` when manifest is repaired but environment is not
    yet verified/ready; ``degraded`` on failure or external/unsafe write targets.
    """
    data_path = Path(data_dir).expanduser().absolute()
    resolved_install = _infer_install_root_fallback(data_path, install_root)
    rt_meta = resolve_voice_runtime_dir(
        data_path,
        audio_config=audio_config,
        runtime_dir=runtime_dir,
        install_root=resolved_install,
    )
    rt_root = Path(rt_meta["path"])
    deps_root = voice_deps_root_for_runtime(rt_root)
    manifest_path = voice_dependency_manifest_path_for_runtime(rt_root)
    actions: list[str] = []

    preflight_err = _preflight_repair_targets(
        rt_root,
        resolved_install,
        rt_meta=rt_meta,
        audio_config=audio_config,
    )
    if preflight_err is not None:
        err_msg, hint_msg = preflight_err
        return {
            "status": STATUS_DEGRADED,
            "manifest_repaired": False,
            "environment_repaired": False,
            "repaired": False,
            "preserved_previous": True,
            "manifest_path": str(manifest_path),
            "actions": [],
            "error": err_msg,
            "migration_hint": hint_msg,
            "environment": None,
        }

    prior_state = _inspect_manifest_state(
        data_path,
        runtime_dir=rt_root,
        install_root=resolved_install,
    )
    if not deps_root.is_dir():
        deps_root.mkdir(parents=True, exist_ok=True)
        actions.append("created_voice_deps_dir")

    try:
        residue_actions = _cleanup_private_install_residue(resolved_install)
        actions.extend(residue_actions)
        stamp_actions = _refresh_ready_stamps_portable(
            rt_root,
            resolved_install,
            audio_config=audio_config,
        )
        actions.extend(stamp_actions)
        repair_active_tier = (
            str(getattr(audio_config, "tts_tier", "") or "").strip() or None
            if audio_config is not None
            else None
        )
        env_report = check_voice_environment(
            data_path,
            active_tier=repair_active_tier,
            audio_config=audio_config,
            install_root=resolved_install,
            runtime_dir=rt_root,
        )
        write_voice_dependency_manifest(
            data_path,
            install_root=resolved_install,
            audio_config=audio_config,
            runtime_dir=rt_root,
            env_report=env_report,
        )
        if not prior_state["exists"]:
            actions.append("created_manifest")
        elif not prior_state["valid"]:
            actions.append("rebuilt_corrupt_manifest")
        else:
            actions.append("updated_manifest")
    except Exception as exc:
        return {
            "status": STATUS_DEGRADED,
            "manifest_repaired": False,
            "environment_repaired": False,
            "repaired": False,
            "preserved_previous": bool(prior_state["exists"]),
            "manifest_path": str(manifest_path),
            "actions": actions,
            "error": str(exc),
            "migration_hint": rt_meta.get("migration_hint", ""),
            "environment": None,
        }

    # Refresh manifest status metadata on the already-computed report without re-probing.
    env_report = dict(env_report)
    env_report["manifest"] = _inspect_manifest_state(
        data_path, runtime_dir=rt_root, install_root=resolved_install
    )
    manifest_repaired = True
    environment_repaired = bool(
        manifest_repaired and env_report.get("overall_status") == STATUS_PASS
    )
    repaired = bool(manifest_repaired and environment_repaired)
    final_status = STATUS_PASS if environment_repaired else STATUS_UNVERIFIED
    return {
        "status": final_status,
        "manifest_repaired": manifest_repaired,
        "environment_repaired": environment_repaired,
        "repaired": repaired,
        "preserved_previous": False,
        "manifest_path": str(manifest_path),
        "actions": actions,
        "error": "",
        "migration_hint": rt_meta.get("migration_hint", ""),
        "repair_hint": str(env_report.get("repair_hint") or ""),
        "environment": env_report,
    }


__all__ = [
    "STATUS_DEGRADED",
    "STATUS_MISSING",
    "STATUS_PASS",
    "STATUS_UNVERIFIED",
    "VOICE_DEPENDENCY_MANIFEST_NAME",
    "VOICE_DEPS_DIR_NAME",
    "VOICE_ENV_SCHEMA_VERSION",
    "VOICE_RUNTIME_DIR_NAME",
    "VOXCPM_ENCODER_RATE_HZ",
    "VOXCPM_REFERENCE_RATE_HZ",
    "VOXCPM_SOXR_FALLBACK_EXACT",
    "activate_component_slot",
    "check_private_nltk_data",
    "check_tier_readiness",
    "check_voice_environment",
    "clear_private_python_cache",
    "component_fingerprint",
    "component_slot_payload_dir",
    "discover_runtime_dep_slots",
    "evaluate_cosyvoice3_backend",
    "evaluate_tier_with_guard",
    "locate_active_component_slot",
    "prepare_voxcpm16k_reference_copy",
    "probe_audio_cpp_resampler",
    "probe_cosyvoice3_backends",
    "probe_python_runtime",
    "repair_voice_environment",
    "resolve_component_slot",
    "resolve_runtime_component_slot",
    "resolve_runtime_probe_gate",
    "resolve_voice_runtime_dir",
    "sanitize_dependency_env",
    "voice_dependency_manifest_path",
    "voice_dependency_manifest_path_for_runtime",
    "voice_deps_root",
    "voice_deps_root_for_runtime",
    "voice_runtime_root",
    "write_component_slot_metadata",
    "write_voice_dependency_manifest",
]
