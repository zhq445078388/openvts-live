"""Safe, idempotent startup migration of legacy OpenVTS-Live resources.

Recognised legacy resources are copied into the current install-root data directory via
staged, checksum-verified writes, and configuration is switched only after verification.
Old sources are retained by default.  Only a trusted installer/registry handoff whose
migrated targets pass full verification, with no active process or other reference and
an unchanged per-file manifest, may have its redundant files reclaimed individually;
user assets, unknown files, links and shared/custom locations are always kept.
"""

from __future__ import annotations

import configparser
import contextlib
import hashlib
import io
import json
import locale
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from openvts_live.storage.storage_policy import (
    StorageBusyError,
    StorageError,
    StoragePaths,
    acquire_operation_lock,
    cleanup_storage,
    ensure_storage_layout,
    ensure_storage_ready,
    find_reparse_ancestor,
    format_bytes,
    is_reparse_or_symlink,
    is_within,
    read_storage_state,
    release_operation_lock,
    resolve_config_path,
    resolve_storage_paths,
    running_processes_under,
    safe_remove_under,
    safe_tree_size,
    storage_overview,
    utc_now_iso,
    write_storage_state,
)

ProgressCallback = Callable[[int, str], None]

CONFIG_KEYS = ("data_dir", "token_path", "tts_runtime_dir", "stt_models_dir")
_TTS_MARKERS = (
    ".voicelab_ready.json",
    "checkpoints",
    "hf_cache",
    "nltk_data",
    "sources",
    "models",
    "indextts25",
    "install.log",
)
_STT_MARKERS = ("model.int8.onnx", "model.onnx", "tokens.txt", "silero_vad.onnx")
_LOCK_STALE_SECONDS = 1800.0


class _MigrationAbort(RuntimeError):
    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _same_path(left: str | Path, right: str | Path) -> bool:
    return _norm(left) == _norm(right)


def _load_config_yaml(config_path: Path) -> tuple[str, dict[str, Any]] | None:
    if not config_path.is_file():
        return None
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        import yaml

        parsed = yaml.safe_load(raw_text)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    return raw_text, parsed


def _extract_config_value(parsed: dict[str, Any], key: str) -> str:
    if key in {"tts_runtime_dir", "stt_models_dir"}:
        audio = parsed.get("audio")
        if isinstance(audio, dict):
            value = audio.get(key)
            return str(value).strip() if value is not None else ""
        return ""
    if key == "data_dir":
        value = parsed.get(key)
        return str(value).strip() if value is not None else ""
    if key == "token_path":
        vts = parsed.get("vts")
        if isinstance(vts, dict):
            value = vts.get("token_path")
            return str(value).strip() if value is not None else ""
        return ""
    return ""


_REMOVED_QWEN_KEY_RE = re.compile(r"^\s*(tts_qwen_[A-Za-z0-9_]+)\s*:")


def _strip_removed_qwen_config_lines(raw_text: str) -> tuple[str, list[str]]:
    """Strip removed legacy ``tts_qwen_*`` scalar lines while keeping comments and other keys."""
    kept: list[str] = []
    removed: list[str] = []
    for line in raw_text.splitlines(keepends=True):
        m = _REMOVED_QWEN_KEY_RE.match(line)
        if m:
            removed.append(m.group(1))
            continue
        kept.append(line)
    return "".join(kept), removed


def _write_config_updates(
    config_path: Path,
    updates: dict[str, str],
    *,
    backup_dir: Path,
) -> tuple[bool, str]:
    """Atomically replace selected top-level/audio scalar keys, keeping comments."""
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"无法读取配置文件：{exc}"
    cleaned_text, removed_qwen = _strip_removed_qwen_config_lines(raw_text)
    if not updates and not removed_qwen:
        return True, ""
    lines = cleaned_text.splitlines(keepends=True)
    pending = dict(updates)
    rewritten: list[str] = []
    for line in lines:
        match = re.match(r"^(\s*)([A-Za-z0-9_]+)\s*:\s*.*?(\r?\n)?$", line)
        if match and match.group(2) in pending:
            key = match.group(2)
            indent = match.group(1)
            newline = match.group(3) or ""
            value = json.dumps(pending.pop(key), ensure_ascii=False)
            rewritten.append(f"{indent}{key}: {value}{newline}")
            continue
        rewritten.append(line)
    if pending:
        # Insert missing audio-scoped keys at the end of the top-level audio block.
        audio_start = None
        for idx, line in enumerate(rewritten):
            if re.match(r"^audio\s*:\s*(?:#.*)?(?:\r?\n)?$", line):
                audio_start = idx
                break
        if audio_start is None:
            return False, f"配置缺少 audio 区块，无法写入字段：{', '.join(sorted(pending))}"
        insert_at = len(rewritten)
        for idx in range(audio_start + 1, len(rewritten)):
            stripped = rewritten[idx].strip()
            if stripped and not rewritten[idx][:1].isspace() and not stripped.startswith("#"):
                insert_at = idx
                break
        newline = "\r\n" if any(line.endswith("\r\n") for line in lines) else "\n"
        inserted = [
            f"  {key}: {json.dumps(value, ensure_ascii=False)}{newline}"
            for key, value in pending.items()
        ]
        rewritten[insert_at:insert_at] = inserted
    new_text = "".join(rewritten)
    try:
        import yaml

        parsed = yaml.safe_load(new_text)
        if not isinstance(parsed, dict):
            return False, "更新后的配置格式无效"
    except Exception as exc:
        return False, f"更新后的配置无法解析：{exc}"
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = backup_dir / f"config.yaml.{stamp}.bak"
        shutil.copy2(config_path, backup)
        tmp = config_path.with_name(f"{config_path.name}.migrate.{os.getpid()}.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, config_path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            config_path.with_name(f"{config_path.name}.migrate.{os.getpid()}.tmp").unlink()
        return False, f"写入配置文件失败：{exc}"
    return True, ""


def _legacy_data_subpath_kind(source: Path, kind: str) -> str:
    """Return ``app_data``, ``custom`` or ``other`` for a legacy source path."""
    parts = [part.lower() for part in source.parts]
    if kind == "tts_runtime":
        for idx, part in enumerate(parts):
            if part == "tts_runtime" and idx >= 1 and parts[idx - 1] == "data":
                return "app_data"
        return "custom"
    if kind == "stt_models":
        for idx in range(len(parts) - 2):
            if parts[idx] == "data" and parts[idx + 1] == "models" and parts[idx + 2] == "stt":
                return "app_data"
        return "custom"
    return "other"


def _recognized_resource(source: Path, kind: str) -> bool:
    if not source.is_dir() or is_reparse_or_symlink(source):
        return False
    try:
        names = {entry.name for entry in source.iterdir()}
    except OSError:
        return False
    if kind == "tts_runtime":
        if any(name in names for name in _TTS_MARKERS):
            return True
        gsv_dir = source / "gpt_sovits_v2proplus"
        if gsv_dir.is_dir() and not is_reparse_or_symlink(gsv_dir):
            with contextlib.suppress(OSError):
                return any(gsv_dir.iterdir())
        return False
    if kind == "stt_models":
        if any(name in names for name in _STT_MARKERS):
            return True
        for entry in source.iterdir():
            if entry.is_dir() and not is_reparse_or_symlink(entry):
                with contextlib.suppress(OSError):
                    if any((entry / name).is_file() for name in _STT_MARKERS):
                        return True
        return False
    return False


def _resolve_allowed_hf_file_link(
    root: Path, entry_path: Path, rel_posix: str
) -> Path | None:
    """Allow only file symlinks inside the same repo's restricted blobs directory."""
    parts = rel_posix.split("/")
    if len(parts) < 5:
        return None
    if parts[0].lower() != "hf_cache" or parts[1].lower() != "hub":
        return None
    if not parts[2].lower().startswith("models--") or parts[3].lower() != "snapshots":
        return None
    try:
        if entry_path.is_dir():
            return None
        resolved = Path(os.path.realpath(entry_path))
        blobs_dir = root / parts[0] / parts[1] / parts[2] / "blobs"
        if not is_within(resolved, blobs_dir):
            return None
        if not resolved.is_file() or is_reparse_or_symlink(resolved):
            return None
        return resolved
    except OSError:
        return None


def _collect_files(
    root: Path,
    *,
    exclude_rel: set[str] | None = None,
    allow_hf_links: bool = False,
) -> dict[str, Any]:
    """Enumerate regular files without following links/junctions (except restricted HF blobs)."""
    excluded = {item.replace("\\", "/").strip("/").lower() for item in (exclude_rel or set())}
    files: list[dict[str, Any]] = []
    dirs: list[str] = []
    links: list[str] = []
    materialized_links = 0
    if is_reparse_or_symlink(root):
        return {
            "files": [],
            "dirs": [],
            "links": [str(root)],
            "unsafe_root": True,
            "materialized_links": 0,
            "materialized_paths": [],
            "materialized_blob_rels": [],
            "deduplicated_blob_files": 0,
            "deduplicated_links": 0,
        }
    stack: list[tuple[Path, str]] = [(root, "")]
    while stack:
        current, rel_prefix = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda item: item.name.lower())
        except OSError as exc:
            raise _MigrationAbort("error", f"读取目录失败：{current}（{exc}）") from exc
        for entry in entries:
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            rel_posix = rel.replace("\\", "/")
            if rel_posix.lower() in excluded:
                continue
            entry_path = Path(entry.path)
            try:
                if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                    if allow_hf_links:
                        resolved = _resolve_allowed_hf_file_link(root, entry_path, rel_posix)
                        if resolved is not None:
                            st = resolved.stat()
                            blob_rel = Path(os.path.relpath(resolved, root)).as_posix()
                            files.append(
                                {
                                    "rel": rel_posix,
                                    "path": resolved,
                                    "size": int(st.st_size),
                                    "mtime_ns": int(st.st_mtime_ns),
                                    "linked_from": rel_posix,
                                    "blob_rel": blob_rel,
                                }
                            )
                            materialized_links += 1
                            continue
                    links.append(rel_posix)
                    continue
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(rel_posix)
                    stack.append((entry_path, rel_posix))
                elif entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    files.append(
                        {
                            "rel": rel_posix,
                            "path": entry_path,
                            "size": int(st.st_size),
                            "mtime_ns": int(st.st_mtime_ns),
                        }
                    )
            except OSError as exc:
                raise _MigrationAbort("error", f"读取文件信息失败：{entry_path}（{exc}）") from exc
    materialized_paths: list[str] = []
    materialized_blob_rels: list[str] = []
    deduplicated_blob_files = 0
    deduplicated_links = 0
    if allow_hf_links:
        blob_primary: dict[str, str] = {}
        referenced_blob_keys: dict[str, str] = {}
        for item in files:
            if not item.get("linked_from"):
                continue
            blob_rel = str(item["blob_rel"])
            blob_key = blob_rel.lower()
            materialized_paths.append(item["rel"])
            if blob_key not in referenced_blob_keys:
                referenced_blob_keys[blob_key] = blob_rel
                materialized_blob_rels.append(blob_rel)
            if blob_key in blob_primary:
                item["hardlink_to"] = blob_primary[blob_key]
                deduplicated_links += 1
            else:
                blob_primary[blob_key] = item["rel"]
        if referenced_blob_keys:
            filtered: list[dict[str, Any]] = []
            for item in files:
                if (
                    not item.get("linked_from")
                    and item["rel"].lower() in referenced_blob_keys
                ):
                    deduplicated_blob_files += 1
                    continue
                filtered.append(item)
            files = filtered
    files.sort(key=lambda item: item["rel"])
    materialized_paths.sort()
    materialized_blob_rels.sort()
    return {
        "files": files,
        "dirs": sorted(dirs),
        "links": links,
        "unsafe_root": False,
        "materialized_links": materialized_links,
        "materialized_paths": materialized_paths,
        "materialized_blob_rels": materialized_blob_rels,
        "deduplicated_blob_files": deduplicated_blob_files,
        "deduplicated_links": deduplicated_links,
    }


def _assert_managed_destination(dest: Path, paths: StoragePaths) -> None:
    if not is_within(dest, paths.data_dir):
        raise _MigrationAbort("blocked", f"目标位置不在安装目录内：{dest}")
    relative = Path(
        os.path.relpath(os.path.abspath(str(dest)), os.path.abspath(str(paths.data_dir)))
    )
    current = paths.data_dir
    for part in relative.parts:
        current = current / part
        if current.exists() and is_reparse_or_symlink(current):
            raise _MigrationAbort("blocked", f"目标路径包含链接或联接点，已拒绝写入：{current}")


def _copy_file_verified(src: Path, dst: Path, expected_size: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    written = 0
    buf_size = 4 * 1024 * 1024
    with src.open("rb") as reader, dst.open("wb") as writer:
        while True:
            chunk = reader.read(buf_size)
            if not chunk:
                break
            writer.write(chunk)
            digest.update(chunk)
            written += len(chunk)
    if written != expected_size:
        raise _MigrationAbort("verification_failed", f"文件大小校验失败：{src}")
    return digest.hexdigest()


def _copy_dir_staged(
    source: Path,
    dest: Path,
    paths: StoragePaths,
    *,
    exclude_rel: set[str] | None = None,
    progress: ProgressCallback | None = None,
    allow_hf_links: bool = False,
) -> dict[str, Any]:
    """Copy/merge ``source`` into ``dest`` via staging with full verification."""
    _assert_managed_destination(dest, paths)
    if find_reparse_ancestor(source) is not None:
        raise _MigrationAbort(
            "skipped_reparse",
            f"源路径或其父级包含符号链接或目录联接点，已停止迁移且未修改配置：{source}",
        )
    listing = _collect_files(source, exclude_rel=exclude_rel, allow_hf_links=allow_hf_links)
    if listing["unsafe_root"]:
        raise _MigrationAbort("skipped_reparse", f"源路径是链接或联接点，已跳过：{source}")
    if listing["links"]:
        raise _MigrationAbort(
            "skipped_reparse",
            "源目录包含符号链接或目录联接点，已停止迁移且未修改配置：" + str(listing["links"][0]),
        )
    files: list[dict[str, Any]] = listing["files"]
    if not files and not listing["dirs"]:
        raise _MigrationAbort("empty", f"源目录为空：{source}")
    if dest.exists() and (is_reparse_or_symlink(dest) or not dest.is_dir()):
        raise _MigrationAbort("conflict", f"目标位置已被其他文件占用：{dest}")

    source_hashes: dict[str, str] = {}
    source_file_hashes: dict[str, str] = {}

    def _source_hash(item: dict[str, Any]) -> str:
        key = str(item["path"])
        if key not in source_file_hashes:
            source_file_hashes[key] = _sha256_file(item["path"])
        return source_file_hashes[key]

    to_copy: list[dict[str, Any]] = []
    already_present_bytes = 0
    conflicts: list[str] = []
    for item in files:
        rel = item["rel"]
        target = dest / Path(*rel.split("/"))
        if target.exists() or is_reparse_or_symlink(target):
            if is_reparse_or_symlink(target) or not target.is_file():
                conflicts.append(rel)
                continue
            try:
                if target.stat().st_size != item["size"]:
                    conflicts.append(rel)
                    continue
            except OSError:
                conflicts.append(rel)
                continue
            source_hash = _source_hash(item)
            dest_hash = _sha256_file(target)
            if source_hash != dest_hash:
                conflicts.append(rel)
                continue
            source_hashes[rel] = source_hash
            if not item.get("hardlink_to"):
                already_present_bytes += item["size"]
        else:
            to_copy.append(item)
    if conflicts:
        shown = ", ".join(conflicts[:5])
        suffix = "…" if len(conflicts) > 5 else ""
        raise _MigrationAbort(
            "conflict", f"目标位置已有不同内容，已保留原文件未覆盖：{shown}{suffix}"
        )

    physical_to_copy = [item for item in to_copy if not item.get("hardlink_to")]
    link_to_copy = [item for item in to_copy if item.get("hardlink_to")]
    physical_rel_set = {item["rel"] for item in physical_to_copy}
    required = sum(item["size"] for item in physical_to_copy)
    try:
        ensure_storage_ready(dest.parent, required, purpose=f"迁移到 {dest}")
    except StorageError as exc:
        status = getattr(exc, "code", "storage_error")
        raise _MigrationAbort(status, str(exc)) from exc

    staging = dest.parent / f".openvts-staging-migrate-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    placed: list[Path] = []
    copied_bytes = 0
    try:
        staging.mkdir(parents=True, exist_ok=False)
        total = max(1, required)
        done = 0
        for idx, item in enumerate(physical_to_copy, start=1):
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            digest = _copy_file_verified(item["path"], staged, item["size"])
            source_hashes[rel] = digest
            copied_bytes += item["size"]
            done += item["size"]
            if progress is not None:
                percent = int(100 * done / total)
                progress(
                    percent,
                    f"正在迁移 {source.name}：{rel}（{idx}/{len(physical_to_copy)}）",
                )
        for item in link_to_copy:
            rel = item["rel"]
            primary_rel = str(item["hardlink_to"])
            staged = staging / Path(*rel.split("/"))
            staged.parent.mkdir(parents=True, exist_ok=True)
            primary = (
                staging / Path(*primary_rel.split("/"))
                if primary_rel in physical_rel_set
                else dest / Path(*primary_rel.split("/"))
            )
            if not primary.is_file() or is_reparse_or_symlink(primary):
                raise _MigrationAbort(
                    "verification_failed", f"HF 同一 blob 主副本缺失：{primary_rel}"
                )
            try:
                os.link(primary, staged)
            except OSError as exc:
                raise _MigrationAbort(
                    "io_error", f"无法为同一 HF blob 创建去重硬链接：{rel}（{exc}）"
                ) from exc
            source_hashes[rel] = source_hashes.get(primary_rel) or _source_hash(item)
        # Re-check sources were not modified while copying.
        for item in to_copy:
            try:
                st = item["path"].stat()
            except OSError as exc:
                raise _MigrationAbort(
                    "changed_during_copy", f"源文件已变化：{item['rel']}"
                ) from exc
            if int(st.st_size) != item["size"] or int(st.st_mtime_ns) != item["mtime_ns"]:
                raise _MigrationAbort(
                    "changed_during_copy", f"源文件在迁移过程中发生变化：{item['path']}"
                )
        # Place verified files atomically.  Re-check destination right before rename.
        dest.mkdir(parents=True, exist_ok=True)
        for rel_dir in listing["dirs"]:
            target_dir = dest / Path(*rel_dir.split("/"))
            if target_dir.exists() and is_reparse_or_symlink(target_dir):
                raise _MigrationAbort("conflict", f"目标目录包含链接或联接点：{target_dir}")
            target_dir.mkdir(parents=True, exist_ok=True)
        for item in [*physical_to_copy, *link_to_copy]:
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            target = dest / Path(*rel.split("/"))
            if target.exists() or is_reparse_or_symlink(target):
                if is_reparse_or_symlink(target) or not target.is_file():
                    raise _MigrationAbort("conflict", f"目标位置在迁移期间被占用：{target}")
                if (
                    target.stat().st_size != item["size"]
                    or _sha256_file(target) != source_hashes[rel]
                ):
                    raise _MigrationAbort("conflict", f"目标文件在迁移期间出现不同内容：{target}")
                staged.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            placed.append(target)
        # Final size verification; staged copies were hash-verified before the atomic rename
        # and pre-existing destination files were hash-verified above.
        for item in files:
            rel = item["rel"]
            target = dest / Path(*rel.split("/"))
            if not target.is_file() or target.stat().st_size != item["size"]:
                raise _MigrationAbort("verification_failed", f"落盘后校验失败：{target}")
    except _MigrationAbort:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise _MigrationAbort("io_error", f"迁移写入失败：{exc}") from exc
    finally:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "status": "migrated",
        "bytes": copied_bytes,
        "already_present_bytes": already_present_bytes,
        "files": len(files),
        "copied_files": len(to_copy),
        "verified": True,
        "manifest": {
            item["rel"]: {
                "size": item["size"],
                "mtime_ns": item["mtime_ns"],
                "sha256": source_hashes[item["rel"]],
            }
            for item in files
        },
        "skipped_links": [],
        "materialized_links": int(listing.get("materialized_links", 0)),
        "materialized_paths": list(listing.get("materialized_paths", [])),
        "materialized_blob_rels": list(listing.get("materialized_blob_rels", [])),
        "deduplicated_blob_files": int(listing.get("deduplicated_blob_files", 0)),
        "deduplicated_links": int(listing.get("deduplicated_links", 0)),
    }


_USER_DATA_EXCLUDED_TOPLEVEL = {
    "tts_runtime",
    "models",
    "cache",
    "temp",
    "logs",
    "runtime",
    ".downloads",
    "config.yaml",
}
_LEGACY_RUNTIME_IMPORT_FILES: tuple[str, ...] = ("ui_prefs.json",)


def _legacy_ui_prefs_file(runtime_dir: Path) -> Path | None:
    if not runtime_dir.is_dir() or is_reparse_or_symlink(runtime_dir):
        return None
    prefs_path = runtime_dir / "ui_prefs.json"
    if not prefs_path.is_file() or is_reparse_or_symlink(prefs_path):
        return None
    return prefs_path


def _copy_user_data_staged(
    legacy_data_root: Path,
    dest_data_root: Path,
    paths: StoragePaths,
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Import user config assets from a trusted legacy root without overwriting newer data."""
    _assert_managed_destination(dest_data_root, paths)
    files: list[dict[str, Any]] = []
    dirs: list[str] = []
    skipped_links: list[str] = []
    try:
        top_entries = sorted(os.scandir(legacy_data_root), key=lambda item: item.name.lower())
    except OSError as exc:
        raise _MigrationAbort("error", f"无法读取旧数据目录：{legacy_data_root}（{exc}）") from exc
    for entry in top_entries:
        name = entry.name
        if name.lower() in _USER_DATA_EXCLUDED_TOPLEVEL:
            if name.lower() == "runtime":
                runtime_path = Path(entry.path)
                if (
                    entry.is_symlink()
                    or is_reparse_or_symlink(runtime_path)
                    or not entry.is_dir(follow_symlinks=False)
                ):
                    continue
                for rel_name in _LEGACY_RUNTIME_IMPORT_FILES:
                    prefs_path = runtime_path / rel_name
                    rel = f"{name}/{rel_name}"
                    if prefs_path.is_symlink() or is_reparse_or_symlink(prefs_path):
                        skipped_links.append(rel)
                        continue
                    try:
                        if prefs_path.is_file():
                            st = prefs_path.stat(follow_symlinks=False)
                            if name not in dirs:
                                dirs.append(name)
                            files.append(
                                {
                                    "rel": rel,
                                    "path": prefs_path,
                                    "size": int(st.st_size),
                                    "mtime_ns": int(st.st_mtime_ns),
                                }
                            )
                    except OSError as exc:
                        raise _MigrationAbort(
                            "error", f"读取旧用户数据失败：{prefs_path}（{exc}）"
                        ) from exc
            continue
        entry_path = Path(entry.path)
        if entry.is_symlink() or is_reparse_or_symlink(entry_path):
            skipped_links.append(name)
            continue
        try:
            if entry.is_dir(follow_symlinks=False):
                listing = _collect_files(entry_path)
                skipped_links.extend(f"{name}/{item}" for item in listing["links"])
                dirs.extend([name, *(f"{name}/{item}" for item in listing["dirs"])])
                files.extend(
                    {
                        **item,
                        "rel": f"{name}/{item['rel']}",
                    }
                    for item in listing["files"]
                )
            elif entry.is_file(follow_symlinks=False):
                st = entry.stat(follow_symlinks=False)
                files.append(
                    {
                        "rel": name,
                        "path": entry_path,
                        "size": int(st.st_size),
                        "mtime_ns": int(st.st_mtime_ns),
                    }
                )
        except _MigrationAbort:
            raise
        except OSError as exc:
            raise _MigrationAbort("error", f"读取旧用户数据失败：{entry_path}（{exc}）") from exc
    files.sort(key=lambda item: item["rel"])

    missing: list[dict[str, Any]] = []
    conflicts: list[str] = []
    verified_existing = 0
    for item in files:
        rel = item["rel"]
        target = dest_data_root / Path(*rel.split("/"))
        if target.exists() or is_reparse_or_symlink(target):
            if is_reparse_or_symlink(target) or not target.is_file():
                conflicts.append(rel)
                continue
            try:
                if target.stat().st_size == item["size"] and _sha256_file(target) == _sha256_file(
                    item["path"]
                ):
                    verified_existing += 1
                else:
                    conflicts.append(rel)
            except OSError:
                conflicts.append(rel)
        else:
            missing.append(item)

    required = sum(item["size"] for item in missing)
    if required:
        try:
            ensure_storage_ready(
                dest_data_root, required, purpose=f"迁移用户数据到 {dest_data_root}"
            )
        except StorageError as exc:
            raise _MigrationAbort(getattr(exc, "code", "storage_error"), str(exc)) from exc

    staging = dest_data_root / f".openvts-staging-user-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    placed: list[Path] = []
    copied_bytes = 0
    try:
        if missing:
            staging.mkdir(parents=True, exist_ok=False)
        total = max(1, required)
        done = 0
        for idx, item in enumerate(missing, start=1):
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            _copy_file_verified(item["path"], staged, item["size"])
            copied_bytes += item["size"]
            done += item["size"]
            if progress is not None:
                progress(
                    int(100 * done / total), f"正在导入用户数据：{rel}（{idx}/{len(missing)}）"
                )
        for rel_dir in dirs:
            target_dir = dest_data_root / Path(*rel_dir.split("/"))
            if target_dir.exists() and is_reparse_or_symlink(target_dir):
                conflicts.append(rel_dir)
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
        for item in missing:
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            target = dest_data_root / Path(*rel.split("/"))
            if target.exists() or is_reparse_or_symlink(target):
                conflicts.append(rel)
                staged.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            placed.append(target)
    except _MigrationAbort:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise _MigrationAbort("io_error", f"导入用户数据失败：{exc}") from exc
    finally:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "status": "migrated",
        "bytes": copied_bytes,
        "files": len(files),
        "copied_files": len(missing),
        "verified": True,
        "kept_source": True,
        "conflicts": conflicts,
        "skipped_links": skipped_links,
        "verified_existing": verified_existing,
        "reason": "用户配置与素材已导入并保留旧目录原件",
    }


def _copy_single_file_staged(
    source: Path,
    dest: Path,
    paths: StoragePaths,
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    _assert_managed_destination(dest, paths)
    if is_reparse_or_symlink(source):
        raise _MigrationAbort("skipped_reparse", f"源文件是链接或联接点，已跳过：{source}")
    try:
        st = source.stat()
    except OSError as exc:
        raise _MigrationAbort("error", f"无法读取旧文件：{source}（{exc}）") from exc
    if dest.exists() or is_reparse_or_symlink(dest):
        if is_reparse_or_symlink(dest) or not dest.is_file():
            raise _MigrationAbort("conflict", f"目标位置已被其他文件占用：{dest}")
        if dest.stat().st_size != st.st_size or _sha256_file(dest) != _sha256_file(source):
            raise _MigrationAbort("conflict", f"目标位置已有不同内容，已保留原文件：{dest}")
        return {
            "status": "migrated",
            "bytes": 0,
            "files": 1,
            "verified": True,
            "already_present": True,
        }
    try:
        ensure_storage_ready(dest.parent, int(st.st_size), purpose=f"迁移文件到 {dest}")
    except StorageError as exc:
        raise _MigrationAbort(getattr(exc, "code", "storage_error"), str(exc)) from exc
    staging = dest.parent / f".openvts-staging-file-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        staging.mkdir(parents=True, exist_ok=True)
        staged = staging / dest.name
        _copy_file_verified(source, staged, int(st.st_size))
        if progress is not None:
            progress(100, f"正在导入文件：{source.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, dest)
    except OSError as exc:
        raise _MigrationAbort("io_error", f"导入文件失败：{exc}") from exc
    finally:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)
    return {"status": "migrated", "bytes": int(st.st_size), "files": 1, "verified": True}


def _copy_hf_snapshot_verified(
    source: Path,
    dest: Path,
    expected: dict[str, tuple[int, str]],
    paths: StoragePaths,
    *,
    label: str = "",
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Import a HuggingFace snapshot as regular files after full pinned SHA-256 verification."""
    _assert_managed_destination(dest, paths)
    if find_reparse_ancestor(source) is not None:
        raise _MigrationAbort("skipped_reparse", f"共享模型快照路径包含链接：{source}")
    repo_root: Path | None = None
    for parent in (source, *source.parents):
        if parent.name.lower().startswith("models--"):
            repo_root = parent
            break
    blobs_dir = repo_root / "blobs" if repo_root is not None else None
    allowed_rels = set(expected)
    stack: list[tuple[Path, str]] = [(source, "")]
    while stack:
        current, prefix = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            raise _MigrationAbort("error", f"读取共享模型目录失败：{current}（{exc}）") from exc
        for entry in entries:
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            entry_path = Path(entry.path)
            if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                if entry_path.is_dir() or rel not in allowed_rels or blobs_dir is None:
                    raise _MigrationAbort(
                        "skipped_reparse",
                        f"共享模型快照包含不允许的目录链接或未知链接：{rel}",
                    )
                resolved = Path(os.path.realpath(entry_path))
                if (
                    not is_within(resolved, blobs_dir)
                    or not resolved.is_file()
                    or is_reparse_or_symlink(resolved)
                ):
                    raise _MigrationAbort(
                        "skipped_reparse", f"共享模型文件链接越界（仅允许同仓库 blobs）：{rel}"
                    )
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append((entry_path, rel))
    resolved_sources: dict[str, tuple[Path, int, str]] = {}
    for rel, (size, sha) in expected.items():
        parts = rel.split("/")
        current = source
        for part in parts[:-1]:
            current = current / part
            if not current.is_dir() or is_reparse_or_symlink(current):
                raise _MigrationAbort("skipped_reparse", f"共享模型子目录是链接或缺失：{rel}")
        src = current / parts[-1]
        if is_reparse_or_symlink(src):
            if src.is_dir() or blobs_dir is None:
                raise _MigrationAbort("skipped_reparse", f"共享模型文件链接无效：{rel}")
            resolved = Path(os.path.realpath(src))
            if (
                not is_within(resolved, blobs_dir)
                or not resolved.is_file()
                or is_reparse_or_symlink(resolved)
            ):
                raise _MigrationAbort(
                    "skipped_reparse", f"共享模型文件链接越界（仅允许同仓库 blobs）：{rel}"
                )
            src = resolved
        elif not src.is_file():
            raise _MigrationAbort("verification_failed", f"共享模型缺少固定清单文件：{rel}")
        try:
            if int(src.stat().st_size) != int(size):
                raise _MigrationAbort("verification_failed", f"共享模型文件大小不符：{rel}")
        except OSError as exc:
            raise _MigrationAbort("error", f"无法读取共享模型文件：{rel}（{exc}）") from exc
        resolved_sources[rel] = (src, int(size), str(sha))

    to_copy: list[str] = []
    conflicts: list[str] = []
    verified_existing = 0
    for rel, (_src, size, sha) in resolved_sources.items():
        target = dest / Path(*rel.split("/"))
        if target.exists() or is_reparse_or_symlink(target):
            if is_reparse_or_symlink(target) or not target.is_file():
                conflicts.append(rel)
                continue
            try:
                if target.stat().st_size == size and _sha256_file(target) == sha:
                    verified_existing += 1
                else:
                    conflicts.append(rel)
            except OSError:
                conflicts.append(rel)
        else:
            to_copy.append(rel)
    if conflicts:
        raise _MigrationAbort(
            "conflict", f"目标位置已有不同内容，已保留原文件：{conflicts[0]}"
        )
    required = sum(resolved_sources[rel][1] for rel in to_copy)
    if required:
        try:
            ensure_storage_ready(
                dest.parent,
                required,
                purpose=f"导入共享模型{label}",
                reserve_bytes=16 * 1024 * 1024,
            )
        except StorageError as exc:
            raise _MigrationAbort(getattr(exc, "code", "storage_error"), str(exc)) from exc

    staging = dest.parent / f".openvts-staging-hf-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    placed: list[Path] = []
    copied_bytes = 0
    try:
        if to_copy:
            staging.mkdir(parents=True, exist_ok=False)
        total = max(1, required)
        done = 0
        for index, rel in enumerate(to_copy, start=1):
            src, size, expected_sha = resolved_sources[rel]
            staged = staging / Path(*rel.split("/"))
            staged.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            written = 0
            with src.open("rb") as reader, staged.open("wb") as writer:
                while True:
                    chunk = reader.read(1024 * 1024)
                    if not chunk:
                        break
                    writer.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
            if written != size or digest.hexdigest() != expected_sha:
                raise _MigrationAbort(
                    "verification_failed", f"共享模型固定 SHA-256 校验失败：{rel}"
                )
            copied_bytes += size
            done += size
            if progress is not None:
                progress(
                    int(100 * done / total),
                    f"正在校验并导入共享模型{label}：{rel}（{index}/{len(to_copy)}）",
                )
        for rel in to_copy:
            staged = staging / Path(*rel.split("/"))
            target = dest / Path(*rel.split("/"))
            if target.exists() or is_reparse_or_symlink(target):
                size, sha = resolved_sources[rel][1], resolved_sources[rel][2]
                if (
                    is_reparse_or_symlink(target)
                    or not target.is_file()
                    or target.stat().st_size != size
                    or _sha256_file(target) != sha
                ):
                    raise _MigrationAbort("conflict", f"目标文件在导入期间发生变化：{target}")
                staged.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            placed.append(target)
        for rel, (_src, size, sha) in resolved_sources.items():
            target = dest / Path(*rel.split("/"))
            if (
                not target.is_file()
                or target.stat().st_size != size
                or _sha256_file(target) != sha
            ):
                raise _MigrationAbort("verification_failed", f"落盘后固定 SHA-256 校验失败：{rel}")
    except _MigrationAbort:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        for path in placed:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise _MigrationAbort("io_error", f"导入共享模型失败：{exc}") from exc
    finally:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)
    return {
        "status": "migrated",
        "bytes": copied_bytes,
        "files": len(expected),
        "verified": True,
        "kept_source": True,
        "verified_existing": verified_existing,
    }


def _venv_base_python() -> Path:
    base = getattr(sys, "_base_executable", "") or sys.executable
    candidate = Path(str(base))
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


_POSIX_VENV_PYTHON_LINK_RE = re.compile(r"^bin/python(?:\d+(?:\.\d+)?)?$")


def _allowed_posix_venv_symlink(
    root: Path,
    link_path: Path,
    rel_posix: str,
    base_python: Path | None,
) -> str | None:
    """Return the raw target for a safe standard POSIX venv symlink."""
    if os.name == "nt":
        return None
    try:
        raw_target = os.readlink(link_path)
        resolved = Path(os.path.realpath(link_path))
    except OSError:
        return None
    if rel_posix == "lib64":
        lib_dir = root / "lib"
        try:
            if (
                raw_target in {"lib", os.path.join(".", "lib")}
                and lib_dir.is_dir()
                and not is_reparse_or_symlink(lib_dir)
                and resolved == Path(os.path.realpath(lib_dir))
            ):
                return raw_target
        except OSError:
            return None
        return None
    if not _POSIX_VENV_PYTHON_LINK_RE.fullmatch(rel_posix):
        return None
    if base_python is None:
        return None
    try:
        if not base_python.is_file():
            return None
        base_resolved = Path(os.path.realpath(base_python))
        if resolved != base_resolved or not resolved.is_file():
            return None
    except OSError:
        return None
    return raw_target


def _collect_venv_entries(source: Path, base_python: Path | None) -> dict[str, Any]:
    """Enumerate a venv without following links, allowing only standard POSIX links."""
    if os.name == "nt":
        listing = _collect_files(source)
        return {**listing, "symlinks": []}
    files: list[dict[str, Any]] = []
    symlinks: list[dict[str, Any]] = []
    dirs: list[str] = []
    links: list[str] = []
    if is_reparse_or_symlink(source):
        return {
            "files": [],
            "symlinks": [],
            "dirs": [],
            "links": [str(source)],
            "unsafe_root": True,
        }
    stack: list[tuple[Path, str]] = [(source, "")]
    while stack:
        current, rel_prefix = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda item: item.name.lower())
        except OSError as exc:
            raise _MigrationAbort("error", f"读取目录失败：{current}（{exc}）") from exc
        for entry in entries:
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            rel_posix = rel.replace("\\", "/")
            entry_path = Path(entry.path)
            try:
                if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                    raw_target = _allowed_posix_venv_symlink(
                        source, entry_path, rel_posix, base_python
                    )
                    if raw_target is None:
                        links.append(rel_posix)
                    else:
                        symlinks.append({"rel": rel_posix, "target": raw_target})
                    continue
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(rel_posix)
                    stack.append((entry_path, rel_posix))
                elif entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    files.append(
                        {
                            "rel": rel_posix,
                            "path": entry_path,
                            "size": int(st.st_size),
                            "mtime_ns": int(st.st_mtime_ns),
                        }
                    )
            except OSError as exc:
                raise _MigrationAbort("error", f"读取文件信息失败：{entry_path}（{exc}）") from exc
    files.sort(key=lambda item: item["rel"])
    symlinks.sort(key=lambda item: item["rel"])
    return {
        "files": files,
        "symlinks": symlinks,
        "dirs": sorted(dirs),
        "links": links,
        "unsafe_root": False,
    }


def _default_validate_venv(venv_dir: Path, base_python: Path) -> tuple[bool, str]:
    """Validate a relocated venv without executing any code from the migrated source."""
    if is_reparse_or_symlink(venv_dir):
        return False, "虚拟环境目录是链接或联接点"
    cfg = venv_dir / "pyvenv.cfg"
    if not cfg.is_file():
        return False, "虚拟环境缺少 pyvenv.cfg"
    python = venv_dir / "Scripts" / "python.exe"
    if not python.exists():
        python = venv_dir / "bin" / "python"
    if not python.exists() or not python.is_file():
        return False, "虚拟环境缺少 Python 可执行文件"
    if is_reparse_or_symlink(python):
        if os.name == "nt":
            return False, "虚拟环境 Python 可执行文件是链接或联接点"
        if not base_python.is_file():
            return False, f"当前受信任的 Python 不存在：{base_python}"
        try:
            if not os.path.samefile(python, base_python):
                return False, "虚拟环境 Python 链接未指向当前受信任的 Python 运行时"
        except OSError as exc:
            return False, f"虚拟环境 Python 链接校验失败：{exc}"
    try:
        cfg_text = cfg.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return False, f"无法读取 pyvenv.cfg：{exc}"
    home_value = ""
    for line in cfg_text.splitlines():
        if "=" in line and line.split("=", 1)[0].strip().lower() == "home":
            home_value = line.split("=", 1)[1].strip()
            break
    if not home_value or not _same_path(Path(home_value), base_python.parent):
        return False, "pyvenv.cfg 未指向当前受信任的 Python 运行时"
    if not base_python.is_file():
        return False, f"当前受信任的 Python 不存在：{base_python}"
    trusted_hashes: set[str] = set()
    for candidate in (
        base_python,
        base_python.parent / "Lib" / "venv" / "scripts" / "nt" / "python.exe",
        base_python.parent / "Lib" / "venv" / "scripts" / "posix" / "python",
    ):
        if candidate.is_file():
            with contextlib.suppress(OSError):
                trusted_hashes.add(_sha256_file(candidate))
    try:
        if not trusted_hashes or _sha256_file(python) not in trusted_hashes:
            return False, "虚拟环境 Python 可执行文件与受信任运行时启动器不一致"
    except OSError as exc:
        return False, f"虚拟环境可执行文件校验失败：{exc}"
    # Ensure the staged configuration resolves to this new directory and no copied
    # python launcher entry point is required by the engine path.
    hook_folders = [venv_dir / "Lib" / "site-packages", venv_dir / "Lib"]
    posix_lib = venv_dir / "lib"
    if posix_lib.is_dir() and not is_reparse_or_symlink(posix_lib):
        try:
            for child in sorted(posix_lib.iterdir()):
                if (
                    child.is_dir()
                    and not is_reparse_or_symlink(child)
                    and child.name.lower().startswith("python")
                ):
                    hook_folders.append(child / "site-packages")
        except OSError:
            pass
    for name in ("sitecustomize.py", "usercustomize.py"):
        for folder in hook_folders:
            hook = folder / name
            if hook.exists() or hook.is_symlink():
                return False, f"虚拟环境包含启动钩子文件 {name}，已拒绝自动迁移"
    try:
        if not _same_path(venv_dir.resolve(), venv_dir.absolute()):
            return False, "虚拟环境路径解析异常"
    except OSError:
        return False, "虚拟环境路径校验失败"
    return True, ""


def _relocate_venv(
    source: Path,
    dest: Path,
    paths: StoragePaths,
    *,
    progress: ProgressCallback | None = None,
    validator: Callable[[Path, Path], tuple[bool, str]] | None = None,
    base_python: Path | None = None,
) -> dict[str, Any]:
    """Relocate a venv with metadata rewriting and an offline interpreter check."""
    _assert_managed_destination(dest, paths)
    if dest.exists() or is_reparse_or_symlink(dest):
        raise _MigrationAbort("conflict", f"目标虚拟环境已存在，已保留原环境：{dest}")
    base_exe = base_python or _venv_base_python()
    base_dir = base_exe.parent
    listing = _collect_venv_entries(source, base_exe)
    if listing["unsafe_root"] or not (source / "pyvenv.cfg").is_file():
        raise _MigrationAbort("kept_incompatible", f"虚拟环境结构不完整或为链接：{source}")
    links = listing["links"]
    if links:
        raise _MigrationAbort(
            "kept_incompatible", f"虚拟环境包含链接或联接点，不能安全迁移：{links[0]}"
        )
    files = listing["files"]
    symlinks = listing.get("symlinks", [])
    total_bytes = sum(item["size"] for item in files)
    try:
        ensure_storage_ready(dest.parent, total_bytes, purpose=f"迁移虚拟环境到 {dest}")
    except StorageError as exc:
        raise _MigrationAbort(getattr(exc, "code", "storage_error"), str(exc)) from exc

    staging = dest.parent / f".openvts-staging-venv-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        staging.mkdir(parents=True, exist_ok=False)
        for rel_dir in listing.get("dirs", []):
            (staging / Path(*rel_dir.split("/"))).mkdir(parents=True, exist_ok=True)
        source_manifest: dict[str, dict[str, Any]] = {}
        for item in files:
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            digest = _copy_file_verified(item["path"], staged, item["size"])
            source_manifest[rel] = {
                "size": item["size"],
                "mtime_ns": item["mtime_ns"],
                "sha256": digest,
            }
        for item in symlinks:
            rel = item["rel"]
            staged = staging / Path(*rel.split("/"))
            staged.parent.mkdir(parents=True, exist_ok=True)
            if staged.exists() or staged.is_symlink():
                raise _MigrationAbort("verification_failed", f"虚拟环境暂存链接冲突：{rel}")
            os.symlink(item["target"], staged)
            source_manifest[rel] = {
                "type": "symlink",
                "target": item["target"],
                "size": 0,
            }
        # Rewrite only small text metadata; never touch binaries or unknown absolute paths.
        old_prefix = os.path.abspath(str(source))
        new_prefix = os.path.abspath(str(dest))
        old_norm = os.path.normcase(old_prefix)
        for item in files:
            rel = item["rel"]
            lower = rel.lower()
            cfg_path = staging / Path(*rel.split("/"))
            if lower == "pyvenv.cfg":
                raw = cfg_path.read_text(encoding="utf-8", errors="replace")
                lines = raw.splitlines()
                out: list[str] = []
                for line in lines:
                    key = line.split("=", 1)[0].strip().lower() if "=" in line else ""
                    if key == "home":
                        out.append(f"home = {base_dir}")
                    elif key == "executable":
                        out.append(f"executable = {base_exe}")
                    elif key == "command":
                        out.append(line.replace(old_prefix, new_prefix))
                    else:
                        out.append(line)
                cfg_path.write_text("\n".join(out) + "\n", encoding="utf-8")
            elif item["size"] <= 1_048_576 and lower.endswith(
                (".pth", ".txt", ".cfg", ".json", ".bat", ".ps1", ".sh")
            ):
                try:
                    raw = cfg_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if old_prefix in raw or old_norm in raw.lower():
                    updated = raw.replace(old_prefix, new_prefix)
                    cfg_path.write_text(updated, encoding="utf-8")
        target_manifest: dict[str, dict[str, Any]] = {}
        for rel, meta in source_manifest.items():
            if meta.get("type") == "symlink":
                link_path = staging / Path(*rel.split("/"))
                try:
                    staged_target = os.readlink(link_path)
                except OSError as exc:
                    raise _MigrationAbort(
                        "verification_failed", f"虚拟环境链接校验失败：{rel}（{exc}）"
                    ) from exc
                if not link_path.is_symlink() or staged_target != meta["target"]:
                    raise _MigrationAbort("verification_failed", f"虚拟环境链接校验失败：{rel}")
                target_manifest[rel] = {
                    "type": "symlink",
                    "target": staged_target,
                    "size": 0,
                }
                continue
            target_path = staging / Path(*rel.split("/"))
            st = target_path.stat()
            target_manifest[rel] = {
                "size": int(st.st_size),
                "sha256": _sha256_file(target_path),
            }
        check = validator or _default_validate_venv
        ok, detail = check(staging, base_exe)
        if not ok:
            raise _MigrationAbort(
                "kept_incompatible", f"虚拟环境迁移校验失败，已保留旧环境：{detail}"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, dest)
        return {
            "status": "migrated",
            "bytes": total_bytes,
            "files": len(files) + len(symlinks),
            "verified": True,
            "manifest": source_manifest,
            "target_manifest": target_manifest,
            "base_python": str(base_exe),
        }
    except _MigrationAbort:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)
        raise
    except OSError as exc:
        with contextlib.suppress(Exception):
            shutil.rmtree(staging, ignore_errors=True)
        raise _MigrationAbort("io_error", f"虚拟环境迁移失败：{exc}") from exc


def _pid_state(pid: int) -> str:
    """Return 'alive', confirmed 'dead', or 'unknown' (never guessed)."""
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


def _acquire_lock(paths: StoragePaths) -> tuple[bool, str]:
    lock_path = paths.lock_path
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"无法创建迁移锁目录：{exc}"
    for attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if attempt == 0:
                try:
                    raw = json.loads(lock_path.read_text(encoding="utf-8"))
                    pid = int(raw.get("pid", 0))
                except (OSError, ValueError, TypeError):
                    pid = 0
                if _pid_state(pid) == "dead":
                    with contextlib.suppress(OSError):
                        lock_path.unlink()
                    continue
                return False, "另一进程正在迁移旧版资源，本次跳过"
            return False, "无法获取迁移锁"
        except OSError as exc:
            return False, f"无法写入迁移锁：{exc}"
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "created_epoch": time.time()}, handle)
        return True, ""
    return False, "无法获取迁移锁"


def _release_lock(paths: StoragePaths) -> None:
    with contextlib.suppress(OSError):
        paths.lock_path.unlink()


def _stale_app_temp_cleanup(
    data_dir: Path,
    *,
    legacy_system_temp: str | Path | None,
    min_age_seconds: float = 86400.0,
) -> dict[str, Any]:
    if legacy_system_temp is None:
        return {}
    import tempfile as _tempfile

    original = _tempfile.tempdir
    try:
        _tempfile.tempdir = str(legacy_system_temp)
        report = cleanup_storage(
            data_dir,
            include_caches=False,
            include_temp=False,
            include_updates=False,
            include_partials=False,
            include_stale_system_temp=True,
            stale_system_temp_age_seconds=min_age_seconds,
            reason="startup_stale_temp",
            respect_lock=False,
        )
    finally:
        _tempfile.tempdir = original
    return report


def _managed_destinations(paths: StoragePaths) -> dict[str, Path]:
    return {
        "tts_runtime": paths.tts_runtime_dir,
        "stt_models": paths.stt_models_dir,
    }


def _cleanup_stale_staging(paths: StoragePaths) -> dict[str, Any]:
    """Remove our own leftover staging directories from a previously interrupted run."""
    result: dict[str, Any] = {"freed_bytes": 0, "removed_files": 0, "removed_dirs": 0}
    parents = (
        paths.data_dir,
        paths.data_dir / "models",
        paths.data_dir / "models" / "stt",
        paths.tts_runtime_dir,
        paths.tts_runtime_dir / "models",
    )
    for parent in parents:
        if not parent.is_dir() or is_reparse_or_symlink(parent):
            continue
        try:
            children = list(parent.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.name.startswith(
                (
                    ".openvts-staging-migrate-",
                    ".openvts-staging-venv-",
                    ".openvts-staging-user-",
                    ".openvts-staging-file-",
                )
            ):
                continue
            if is_reparse_or_symlink(child):
                continue
            outcome = safe_remove_under(child, paths.data_dir)
            result["freed_bytes"] += int(outcome.get("bytes", 0))
            result["removed_files"] += int(outcome.get("files", 0))
            result["removed_dirs"] += int(outcome.get("dirs", 0))
    return result


def _handoff_path(paths: StoragePaths) -> Path:
    return paths.runtime_dir / "installer_handoff.ini"


def _consumed_roots_path(paths: StoragePaths) -> Path:
    return paths.runtime_dir / "storage_consumed_roots.json"


def _read_consumed_legacy_roots(paths: StoragePaths) -> list[dict[str, str]]:
    path = _consumed_roots_path(paths)
    if not path.is_file() or is_reparse_or_symlink(path):
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    consumed: list[dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        data_dir = str(entry.get("legacy_data", "") or "").strip()
        install_dir = str(entry.get("legacy_root", "") or "").strip()
        if data_dir or install_dir:
            consumed.append(
                {
                    "legacy_data": data_dir,
                    "legacy_root": install_dir,
                    "source": str(entry.get("source", "") or ""),
                    "consumed_at": str(entry.get("consumed_at", "") or ""),
                    "reason": str(entry.get("reason", "") or ""),
                }
            )
    return consumed


def _is_consumed_legacy_root(
    consumed: list[dict[str, str]], legacy_data: Path, legacy_root: Path
) -> bool:
    data_key = _norm(legacy_data)
    root_key = _norm(legacy_root)
    for entry in consumed:
        if entry.get("legacy_data") and _norm(entry["legacy_data"]) == data_key:
            return True
        if entry.get("legacy_root") and _norm(entry["legacy_root"]) == root_key:
            return True
    return False


def _record_consumed_legacy_root(
    paths: StoragePaths, root: dict[str, str], *, reason: str
) -> bool:
    """Persist one-shot consumption of a trusted handoff/registry legacy root."""
    legacy_data = Path(os.path.abspath(str(root.get("data_dir", ""))))
    legacy_root = Path(os.path.abspath(str(root.get("install_dir", "") or legacy_data.parent)))
    consumed = _read_consumed_legacy_roots(paths)
    if _is_consumed_legacy_root(consumed, legacy_data, legacy_root):
        return True
    consumed.append(
        {
            "legacy_data": str(legacy_data),
            "legacy_root": str(legacy_root),
            "source": str(root.get("source", "") or ""),
            "consumed_at": utc_now_iso(),
            "reason": reason,
        }
    )
    state_path = _consumed_roots_path(paths)
    tmp = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        if find_reparse_ancestor(state_path) is not None:
            return False
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(
            json.dumps(consumed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(tmp, state_path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return False
    return True


def _read_handoff_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        if os.name == "nt":
            return raw.decode("mbcs", errors="replace")
        return raw.decode(locale.getpreferredencoding(False), errors="replace")


def _rewrite_handoff_after_consumption(paths: StoragePaths, consumed_root: dict[str, str]) -> None:
    """Drop consumed legacy entries from installer_handoff.ini atomically."""
    path = _handoff_path(paths)
    if not path.is_file() or is_reparse_or_symlink(path):
        return
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(_read_handoff_text(path))
    except (OSError, configparser.Error):
        return
    consumed_data = _norm(
        Path(os.path.abspath(str(consumed_root.get("data_dir", "") or "")))
    )
    consumed_install = _norm(
        Path(os.path.abspath(str(consumed_root.get("install_dir", "") or "")))
    )
    removed = False
    for section in list(parser.sections()):
        data = parser[section]
        candidates = (
            data.get("previous_install_dir", "").strip(),
            data.get("previous_data_dir", "").strip(),
            data.get("preserved_data_dir", "").strip(),
        )
        matches = False
        for raw in candidates:
            if not raw:
                continue
            candidate = Path(os.path.abspath(raw.strip('"')))
            if _norm(candidate) in {consumed_data, consumed_install}:
                matches = True
                break
            if (
                _norm(candidate.parent) == consumed_install
                and _norm(candidate / "data") == consumed_data
            ):
                matches = True
                break
        if matches:
            parser.remove_section(section)
            removed = True
    if not removed:
        return
    try:
        if not parser.sections():
            path.unlink(missing_ok=True)
            return
        output = io.StringIO()
        parser.write(output)
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        tmp.write_text(output.getvalue(), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            if "tmp" in locals():
                tmp.unlink(missing_ok=True)


def _registry_discovery_enabled() -> bool:
    if os.name != "nt":
        return False
    try:
        exe = Path(sys.executable).resolve()
        packaged_runtime = (
            exe.parent.name.lower() == "python" and exe.parent.parent.name.lower() == "runtime"
        )
    except OSError:
        packaged_runtime = False
    return packaged_runtime or os.environ.get("OPENVTS_ENABLE_REGISTRY_LEGACY_DISCOVERY") == "1"


def _registry_write_enabled() -> bool:
    """Only the packaged runtime may clear HKCU pointers; tests/dev never write it."""
    if os.name != "nt":
        return False
    try:
        exe = Path(sys.executable).resolve()
    except OSError:
        return False
    return exe.parent.name.lower() == "python" and exe.parent.parent.name.lower() == "runtime"


def _clear_consumed_registry_entries(consumed_roots: list[dict[str, str]]) -> int:
    """Delete only the legacy-preserved HKCU pointers for consumed roots."""
    if not consumed_roots or not _registry_write_enabled():
        return 0
    try:
        import winreg
    except ImportError:
        return 0
    target_keys: set[str] = set()
    for root in consumed_roots:
        for raw in (
            root.get("legacy_data", ""),
            root.get("legacy_root", ""),
            root.get("data_dir", ""),
            root.get("install_dir", ""),
        ):
            text = str(raw or "").strip()
            if text:
                target_keys.add(_norm(text))
    if not target_keys:
        return 0
    deleted = 0
    app_key = r"Software\OpenVTS-Live"
    for value_name in ("PreservedDataDir", "PreviousInstallDir"):
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                app_key,
                0,
                winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE,
            ) as key:
                raw, _kind = winreg.QueryValueEx(key, value_name)
                value = str(raw or "").strip().strip('"')
                if not value:
                    continue
                candidate = Path(os.path.abspath(value))
                if _norm(candidate) in target_keys:
                    winreg.DeleteValue(key, value_name)
                    deleted += 1
        except OSError:
            continue
    return deleted


def _consume_trusted_legacy_root(paths: StoragePaths, root: dict[str, str], *, reason: str) -> bool:
    """One-shot handoff: persist consumption, then clear handoff and HKCU pointers."""
    if not _record_consumed_legacy_root(paths, root, reason=reason):
        return False
    _rewrite_handoff_after_consumption(paths, root)
    _clear_consumed_registry_entries([root])
    return True


def _read_installer_handoff(paths: StoragePaths) -> list[dict[str, str]]:
    path = _handoff_path(paths)
    if not path.is_file() or is_reparse_or_symlink(path):
        return []
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(_read_handoff_text(path))
    except (OSError, configparser.Error):
        return []
    entries: list[dict[str, str]] = []
    for section in parser.sections():
        data = parser[section]
        entries.append(
            {
                "previous_install_dir": data.get("previous_install_dir", "").strip(),
                "previous_data_dir": data.get("previous_data_dir", "").strip(),
                "preserved_data_dir": data.get("preserved_data_dir", "").strip(),
                "from_version": data.get("from_version", "").strip(),
            }
        )
    return entries


def _registry_candidates() -> list[dict[str, str]]:
    """Read previous install/preserved-data locations from HKCU (read-only)."""
    if not _registry_discovery_enabled():
        return []
    try:
        import winreg
    except ImportError:
        return []

    def _query(subkey: str, name: str) -> str:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, name)
                return str(value or "").strip()
        except OSError:
            return ""

    entries: list[dict[str, str]] = []
    uninstall = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live"
    app_paths = r"Software\Microsoft\Windows\CurrentVersion\App Paths\OpenVTS-Live.exe"
    app_key = r"Software\OpenVTS-Live"
    for raw, source in (
        (_query(uninstall, "InstallLocation"), "registry_uninstall"),
        (_query(uninstall, "DisplayIcon").split(",", 1)[0], "registry_uninstall"),
        (_query(app_paths, ""), "registry_app_paths"),
        (_query(app_paths, "Path"), "registry_app_paths"),
    ):
        cleaned = raw.strip().strip('"')
        if not cleaned:
            continue
        candidate = Path(cleaned)
        if candidate.name.lower().endswith(".exe"):
            candidate = candidate.parent
        entries.append(
            {
                "source": source,
                "install_dir": str(candidate),
                "data_dir": str(candidate / "data"),
            }
        )
    for name, source in (
        ("PreservedDataDir", "registry_preserved"),
        ("PreviousInstallDir", "registry_previous"),
    ):
        raw = _query(app_key, name)
        if not raw:
            continue
        candidate = Path(raw.strip().strip('"'))
        if source == "registry_previous":
            entries.append(
                {
                    "source": source,
                    "install_dir": str(candidate),
                    "data_dir": str(candidate / "data"),
                }
            )
        else:
            entries.append(
                {
                    "source": source,
                    "install_dir": str(candidate.parent),
                    "data_dir": str(candidate),
                }
            )
    return entries


def _looks_like_app_data(data_dir: Path) -> bool:
    for name in (
        "config.yaml",
        "tts_runtime",
        "models",
        "voices",
        "personas",
        "voicepacks",
        "vaults",
        "short_term",
    ):
        candidate = data_dir / name
        if candidate.is_file() or candidate.is_dir():
            return True
    return False


def discover_trusted_legacy_roots(
    paths: StoragePaths,
    *,
    registry_candidates: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Discover previous install data roots from installer handoff and HKCU metadata.

    These roots are trusted for read-only import and, only after full target/ownership
    verification, manifest-based reclamation of redundant files.  Nothing is bulk-deleted
    and user assets or unknown files remain untouched.
    """
    raw_candidates: list[dict[str, str]] = []
    for entry in _read_installer_handoff(paths):
        prev_install = entry.get("previous_install_dir", "")
        prev_data = entry.get("previous_data_dir", "")
        preserved = entry.get("preserved_data_dir", "")
        if prev_install:
            install_path = Path(prev_install)
            raw_candidates.append(
                {
                    "source": "installer_handoff",
                    "install_dir": str(install_path),
                    "data_dir": str(install_path / "data"),
                }
            )
        if prev_data:
            raw_candidates.append(
                {
                    "source": "installer_handoff",
                    "install_dir": str(Path(prev_data).parent),
                    "data_dir": prev_data,
                }
            )
        if preserved:
            raw_candidates.append(
                {
                    "source": "installer_handoff_preserved",
                    "install_dir": str(Path(preserved).parent),
                    "data_dir": preserved,
                }
            )
    if registry_candidates is None:
        registry_candidates = _registry_candidates()
    raw_candidates.extend(registry_candidates)

    roots: list[dict[str, str]] = []
    seen: set[str] = set()
    current_data_norm = _norm(paths.data_dir)
    consumed = _read_consumed_legacy_roots(paths)
    for candidate in raw_candidates:
        data_text = str(candidate.get("data_dir", "")).strip()
        if not data_text:
            continue
        legacy_data = Path(os.path.abspath(data_text))
        key = _norm(legacy_data)
        if key == current_data_norm or key in seen:
            continue
        if is_within(legacy_data, paths.data_dir) or is_within(paths.data_dir, legacy_data):
            continue
        if not legacy_data.is_dir() or find_reparse_ancestor(legacy_data) is not None:
            continue
        if not _looks_like_app_data(legacy_data):
            continue
        install_text = str(candidate.get("install_dir", "") or legacy_data.parent)
        install_dir = Path(os.path.abspath(install_text))
        if _is_consumed_legacy_root(consumed, legacy_data, install_dir):
            continue
        seen.add(key)
        roots.append(
            {
                "data_dir": str(legacy_data),
                "install_dir": str(install_dir),
                "source": str(candidate.get("source", "unknown")),
            }
        )
    return roots


def _is_fresh_data_dir(data_dir: Path) -> bool:
    for name in ("presets.json", "vts.token"):
        if (data_dir / name).exists():
            return False
    for dirname in ("voices", "personas", "voicepacks", "vaults", "short_term", "vts_models"):
        folder = data_dir / dirname
        if folder.is_dir() and not is_reparse_or_symlink(folder):
            try:
                if any(folder.iterdir()):
                    return False
            except OSError:
                return False
    config_path = data_dir / "config.yaml"
    if config_path.is_file():
        loaded = _load_config_yaml(config_path)
        if loaded is None:
            return False
        parsed = loaded[1]
        if str(parsed.get("active_preset_id") or "").strip():
            return False
        llm = parsed.get("llm")
        if isinstance(llm, dict) and str(llm.get("api_key") or "").strip():
            return False
    return True


def adopt_legacy_config_if_fresh(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    registry_candidates: list[dict[str, str]] | None = None,
    trusted_roots: list[dict[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Adopt the previous install's config on a fresh install location (atomic + backup)."""
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    config_path = paths.data_dir / "config.yaml"
    if config_path.exists() and not _is_fresh_data_dir(paths.data_dir):
        return None
    current_text: str | None = None
    if config_path.is_file():
        with contextlib.suppress(OSError):
            current_text = config_path.read_text(encoding="utf-8")
    roots = (
        trusted_roots
        if trusted_roots is not None
        else discover_trusted_legacy_roots(paths, registry_candidates=registry_candidates)
    )
    for root_index, root in enumerate(roots):
        legacy_cfg = Path(root["data_dir"]) / "config.yaml"
        if not legacy_cfg.is_file() or is_reparse_or_symlink(legacy_cfg):
            continue
        try:
            legacy_text = legacy_cfg.read_text(encoding="utf-8")
        except OSError:
            continue
        if current_text is not None and current_text == legacy_text:
            return None
        try:
            import yaml

            if not isinstance(yaml.safe_load(legacy_text), dict):
                continue
        except Exception:
            continue
        try:
            adopted_text, _removed_qwen = _strip_removed_qwen_config_lines(legacy_text)
            paths.data_dir.mkdir(parents=True, exist_ok=True)
            backup_dir = paths.runtime_dir / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = ""
            if config_path.is_file():
                stamp = time.strftime("%Y%m%d-%H%M%S")
                backup = backup_dir / f"config.yaml.pre_adopt.{stamp}.bak"
                shutil.copy2(config_path, backup)
                backup_path = str(backup)
            tmp = config_path.with_name(f"{config_path.name}.adopt.{os.getpid()}.tmp")
            tmp.write_text(adopted_text, encoding="utf-8")
            os.replace(tmp, config_path)
        except OSError:
            continue
        return {
            "source": str(legacy_cfg),
            "dest": str(config_path),
            "bytes": len(adopted_text.encode("utf-8")),
            "backup": backup_path,
            "trusted_root_index": root_index,
            "trusted_root_source": root.get("source", ""),
            "reason": "新安装目录尚无用户数据，已采用旧安装配置",
        }
    return None


def _has_importable_user_data(legacy_data: Path) -> bool:
    try:
        entries = list(os.scandir(legacy_data))
    except OSError:
        return False
    for entry in entries:
        if entry.name.lower() in _USER_DATA_EXCLUDED_TOPLEVEL:
            if (
                entry.name.lower() == "runtime"
                and _legacy_ui_prefs_file(Path(entry.path)) is not None
            ):
                return True
            continue
        if entry.is_symlink() or is_reparse_or_symlink(entry.path):
            continue
        try:
            if entry.is_dir(follow_symlinks=False):
                if next(os.scandir(entry.path), None) is not None:
                    return True
            elif entry.is_file(follow_symlinks=False):
                return True
        except OSError:
            continue
    return False



def plan_storage_migration(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    legacy_system_temp: str | Path | None = None,
    registry_candidates: list[dict[str, str]] | None = None,
    trusted_roots: list[dict[str, str]] | None = None,
    include_sizes: bool = True,
) -> dict[str, Any]:
    """Inspect config/legacy/trusted-installer/shared-cache paths without writing anything."""
    del legacy_system_temp
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    config_path = paths.data_dir / "config.yaml"
    loaded = _load_config_yaml(config_path)
    parsed = loaded[1] if loaded is not None else {}
    dests = _managed_destinations(paths)
    items: list[dict[str, Any]] = []
    config_migrate_sources: set[str] = set()
    if trusted_roots is None:
        trusted_roots = discover_trusted_legacy_roots(
            paths, registry_candidates=registry_candidates
        )
    trusted_data_paths = [Path(root["data_dir"]) for root in trusted_roots]

    raw_data_dir = _extract_config_value(parsed, "data_dir")
    if raw_data_dir and Path(raw_data_dir).expanduser().is_absolute():
        source = resolve_config_path(raw_data_dir, install_root=paths.install_root)
        if not _same_path(source, paths.data_dir) and not is_within(source, paths.data_dir):
            legacy_like = source.name.lower() == "data" or _looks_like_app_data(source)
            if legacy_like:
                items.append(
                    {
                        "key": "data_dir",
                        "kind": "data_dir",
                        "raw": raw_data_dir,
                        "source": str(source),
                        "dest": str(paths.data_dir),
                        "action": "repoint",
                        "ownership": "legacy_readonly",
                        "bytes": 0,
                        "reason": "将配置中的旧数据目录改为当前安装目录",
                    }
                )

    raw_token = _extract_config_value(parsed, "token_path")
    if raw_token and Path(raw_token).expanduser().is_absolute():
        source = resolve_config_path(raw_token, install_root=paths.install_root)
        token_dest = paths.data_dir / "vts.token"
        if not _same_path(source, token_dest) and not is_within(source, paths.data_dir):
            under_data_parent = any(part.lower() == "data" for part in source.parent.parts)
            in_trusted = any(is_within(source, root) for root in trusted_data_paths)
            if under_data_parent or in_trusted:
                action = "migrate" if source.is_file() else "repoint"
                items.append(
                    {
                        "key": "token_path",
                        "kind": "token",
                        "raw": raw_token,
                        "source": str(source),
                        "dest": str(token_dest),
                        "action": action,
                        "ownership": "legacy_readonly",
                        "bytes": int(source.stat().st_size) if source.is_file() else 0,
                        "reason": "将旧认证令牌安全复制到当前数据目录",
                    }
                )
    for key in ("tts_runtime_dir", "stt_models_dir"):
        raw = _extract_config_value(parsed, key)
        if not raw:
            continue
        source = resolve_config_path(raw, install_root=paths.install_root)
        kind = {
            "tts_runtime_dir": "tts_runtime",
            "stt_models_dir": "stt_models",
        }[key]
        dest = dests[kind]
        if _same_path(source, dest):
            continue
        if not is_within(dest, paths.data_dir):
            continue
        if is_within(source, paths.data_dir) and not _same_path(source, dest):
            items.append(
                {
                    "key": key,
                    "kind": kind,
                    "raw": raw,
                    "source": str(source),
                    "dest": str(dest),
                    "action": "keep_custom",
                    "ownership": "custom",
                    "reason": "路径位于当前数据目录内自定义位置，保留原样",
                }
            )
            continue
        source_exists = source.exists()
        subpath_kind = _legacy_data_subpath_kind(source, kind)
        if not source_exists:
            action = "repoint" if subpath_kind == "app_data" else "keep_custom"
            items.append(
                {
                    "key": key,
                    "kind": kind,
                    "raw": raw,
                    "source": str(source),
                    "dest": str(dest),
                    "action": action,
                    "ownership": "legacy_readonly" if subpath_kind == "app_data" else "custom",
                    "reason": (
                        "旧路径已不存在，仅将配置改回安装目录内默认位置"
                        if action == "repoint"
                        else "外部自定义路径不存在，保持配置不变"
                    ),
                }
            )
            continue
        if subpath_kind == "custom":
            items.append(
                {
                    "key": key,
                    "kind": kind,
                    "raw": raw,
                    "source": str(source),
                    "dest": str(dest),
                    "action": "keep_custom",
                    "ownership": "custom",
                    "reason": "外部自定义路径，不迁移、不删除",
                }
            )
            continue
        if not _recognized_resource(source, kind):
            items.append(
                {
                    "key": key,
                    "kind": kind,
                    "raw": raw,
                    "source": str(source),
                    "dest": str(dest),
                    "action": "keep_custom",
                    "ownership": "unknown",
                    "reason": "未识别为旧版 OpenVTS-Live 资源，保留原路径与原件",
                }
            )
            continue
        config_migrate_sources.add(_norm(source))
        items.append(
            {
                "key": key,
                "kind": kind,
                "raw": raw,
                "source": str(source),
                "dest": str(dest),
                "action": "migrate",
                "ownership": "legacy_readonly",
                "bytes": safe_tree_size(source),
                "reason": "旧版资源仅复制导入，原始来源始终保留",
            }
        )

    current_text: str | None = None
    if config_path.is_file():
        with contextlib.suppress(OSError):
            current_text = config_path.read_text(encoding="utf-8")
    if _is_fresh_data_dir(paths.data_dir):
        for root_index, root in enumerate(trusted_roots):
            legacy_cfg = Path(root["data_dir"]) / "config.yaml"
            if not legacy_cfg.is_file() or is_reparse_or_symlink(legacy_cfg):
                continue
            try:
                legacy_text = legacy_cfg.read_text(encoding="utf-8")
            except OSError:
                continue
            if current_text == legacy_text:
                break
            items.append(
                {
                    "key": "legacy_config",
                    "kind": "config",
                    "action": "adopt_config",
                    "source": str(legacy_cfg),
                    "dest": str(config_path),
                    "ownership": "legacy_readonly",
                    "trusted_root_index": root_index,
                    "bytes": len(legacy_text.encode("utf-8")),
                    "reason": "新安装目录尚无用户数据，采用旧安装配置",
                }
            )
            break

    for index, root in enumerate(trusted_roots):
        legacy_data = Path(root["data_dir"])
        if _has_importable_user_data(legacy_data):
            items.append(
                {
                    "key": f"legacy_user_data:{index}",
                    "kind": "user_data",
                    "action": "import_user_data",
                    "source": str(legacy_data),
                    "dest": str(paths.data_dir),
                    "ownership": "legacy_readonly",
                    "bytes": 0,
                    "reason": (
                        f"从受信任旧安装目录导入用户配置与素材（来源：{root['source']}），"
                        "保留用户资产原件"
                    ),
                }
            )
        trusted_model_dirs = (
            ("tts_runtime", Path("tts_runtime")),
            ("stt_models", Path("models") / "stt"),
        )
        for kind, rel in trusted_model_dirs:
            source = legacy_data / rel
            if not source.exists() or find_reparse_ancestor(source) is not None:
                continue
            if _norm(source) in config_migrate_sources:
                continue
            if not _recognized_resource(source, kind):
                continue
            items.append(
                {
                    "key": f"legacy_{kind}:{index}",
                    "kind": kind,
                    "action": "migrate",
                    "source": str(source),
                    "dest": str(dests[kind]),
                    "ownership": "legacy_readonly",
                    "bytes": safe_tree_size(source) if include_sizes else 0,
                    "reason": (
                        f"从受信任旧安装目录只读导入（来源：{root['source']}）；"
                        "校验通过后可按清单回收已校验旧副本"
                    ),
                }
            )
    for item in items:
        if "trusted_root_index" in item or not item.get("source"):
            continue
        source = Path(str(item["source"]))
        for root_index, root in enumerate(trusted_roots):
            if is_within(source, root["data_dir"]):
                item["trusted_root_index"] = root_index
                item["trusted_root_source"] = root.get("source", "")
                break
    return {
        "items": items,
        "config_exists": config_path.is_file(),
        "paths": paths,
        "trusted_roots": trusted_roots,
    }


def _summarize(items: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "items_total": len(items),
        "migrated": 0,
        "repointed": 0,
        "kept_custom": 0,
        "kept_incompatible": 0,
        "conflicts": 0,
        "skipped": 0,
        "errors": 0,
        "migrated_bytes": 0,
        "freed_bytes": 0,
    }
    for item in items:
        status = str(item.get("status", ""))
        if status == "migrated":
            summary["migrated"] += 1
            summary["migrated_bytes"] += int(item.get("bytes", 0))
        elif status == "repointed":
            summary["repointed"] += 1
        elif status == "kept_custom":
            summary["kept_custom"] += 1
        elif status in {"kept_incompatible", "kept_external"}:
            summary["kept_incompatible"] += 1
        elif status == "conflict":
            summary["conflicts"] += 1
        elif status in {
            "error",
            "io_error",
            "verification_failed",
            "config_update_failed",
            "storage_unwritable",
            "storage_insufficient_space",
            "storage_error",
            "blocked",
            "skipped_reparse",
        }:
            summary["errors"] += 1
        elif status.startswith(("skipped", "empty", "changed_")):
            summary["skipped"] += 1
        summary["freed_bytes"] += int(item.get("freed_bytes", 0))
    return summary


class StorageMigrationIncomplete(StorageError):
    """Legacy migration left config pointing to an external legacy path."""

    code = "storage_migration_incomplete"


def migration_blockers(
    data_dir: str | Path,
    report: dict[str, Any] | None = None,
    *,
    app_root: str | Path | None = None,
    paths: StoragePaths | None = None,
    registry_candidates: list[dict[str, str]] | None = None,
    trusted_roots: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Return unresolved external legacy config paths that must block installs/startup."""
    paths = paths or resolve_storage_paths(data_dir, app_root=app_root)
    config_path = paths.data_dir / "config.yaml"
    loaded = _load_config_yaml(config_path)
    parsed = loaded[1] if loaded is not None else {}
    if report is None:
        report = read_storage_state(paths.state_path).get("migration") or {}
    items = list(report.get("items") or [])
    if trusted_roots is None:
        trusted_roots = discover_trusted_legacy_roots(
            paths, registry_candidates=registry_candidates
        )
    trusted_data_dirs = [Path(root["data_dir"]) for root in trusted_roots]
    blockers: list[dict[str, str]] = []
    for key in ("tts_runtime_dir", "stt_models_dir"):
        raw = _extract_config_value(parsed, key)
        if not raw or not Path(raw).expanduser().is_absolute():
            continue
        source = resolve_config_path(raw, install_root=paths.install_root)
        if is_within(source, paths.data_dir):
            continue
        kind = {
            "tts_runtime_dir": "tts_runtime",
            "stt_models_dir": "stt_models",
        }[key]
        recognized_legacy = _legacy_data_subpath_kind(source, kind) == "app_data"
        in_trusted_root = any(is_within(source, root) for root in trusted_data_dirs)
        if not (recognized_legacy or in_trusted_root):
            continue
        reason = "旧版资源尚未完成迁移"
        for item in items:
            if item.get("key") == key or (
                item.get("source") and _same_path(item.get("source", ""), source)
            ):
                status = str(item.get("status", ""))
                if status and status not in {"migrated", "repointed", "kept_custom"}:
                    reason = str(item.get("reason") or status)
                    break
        if not reason or reason == "旧版资源尚未完成迁移":
            report_msg = str(report.get("message_zh") or "").strip()
            if report and report.get("status") not in {None, "ok", "noop"} and report_msg:
                reason = report_msg
        blockers.append({"key": key, "path": str(source), "reason": reason})
    raw_data_cfg = _extract_config_value(parsed, "data_dir")
    if raw_data_cfg and Path(raw_data_cfg).expanduser().is_absolute():
        source = resolve_config_path(raw_data_cfg, install_root=paths.install_root)
        if not is_within(source, paths.data_dir) and (
            source.name.lower() == "data" or _looks_like_app_data(source)
        ):
            blockers.append(
                {"key": "data_dir", "path": str(source), "reason": "配置仍指向旧数据目录"}
            )
    raw_token_cfg = _extract_config_value(parsed, "token_path")
    if raw_token_cfg and Path(raw_token_cfg).expanduser().is_absolute():
        source = resolve_config_path(raw_token_cfg, install_root=paths.install_root)
        under_data = any(part.lower() == "data" for part in source.parent.parts)
        in_trusted = any(is_within(source, root) for root in trusted_data_dirs)
        if not is_within(source, paths.data_dir) and (under_data or in_trusted):
            blockers.append(
                {"key": "token_path", "path": str(source), "reason": "认证令牌配置仍指向其他磁盘"}
            )
    return blockers


def _format_blocker_message(blockers: list[dict[str, str]]) -> str:
    if not blockers:
        return ""
    details = "；".join(
        f"{item['key']} -> {item['path']}（{item['reason']}）" for item in blockers[:3]
    )
    more = f" 等 {len(blockers)} 项" if len(blockers) > 3 else ""
    return (
        "旧版资源迁移未完成，配置仍指向其他磁盘，已停止继续安装或启动以免写回旧盘："
        f"{details}{more}。请先处理目标磁盘空间、权限、文件冲突或链接问题后重试。"
    )


def migration_block_message(
    data_dir: str | Path,
    report: dict[str, Any] | None = None,
    *,
    app_root: str | Path | None = None,
    paths: StoragePaths | None = None,
    registry_candidates: list[dict[str, str]] | None = None,
) -> str:
    blockers = migration_blockers(
        data_dir,
        report,
        app_root=app_root,
        paths=paths,
        registry_candidates=registry_candidates,
    )
    return _format_blocker_message(blockers)


def _attach_blockers(
    report: dict[str, Any],
    paths: StoragePaths,
    *,
    registry_candidates: list[dict[str, str]] | None = None,
    trusted_roots: list[dict[str, str]] | None = None,
) -> None:
    blockers = migration_blockers(
        paths.data_dir,
        report,
        paths=paths,
        registry_candidates=registry_candidates,
        trusted_roots=trusted_roots,
    )
    report["blockers"] = blockers
    report["blocked"] = bool(blockers)
    if blockers:
        report["blocker_message"] = _format_blocker_message(blockers)


_RECLAIM_FAILURE_STATUSES = {
    "conflict",
    "kept_incompatible",
    "skipped_reparse",
    "storage_unwritable",
    "storage_insufficient_space",
    "storage_error",
    "blocked",
    "error",
    "io_error",
    "verification_failed",
    "config_update_failed",
    "changed_during_copy",
}

_LEGACY_CACHE_SUBDIRS = (
    "pip",
    "uv",
    "torch",
    "xdg",
    "modelscope",
    "matplotlib",
    "numba",
    "triton",
    "torchinductor",
    "uv-tools",
)

_USER_DOCUMENT_SUFFIXES = (
    ".txt",
    ".md",
    ".markdown",
    ".doc",
    ".docx",
    ".pdf",
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".opus",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".psd",
    ".xlsx",
    ".xls",
    ".ppt",
    ".pptx",
    ".csv",
    ".dat",
    ".db",
    ".sqlite",
    ".sqlite3",
)
_CACHE_ARTIFACT_SUFFIXES = (
    ".whl",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".exe",
    ".msi",
    ".msix",
    ".part",
    ".tmp",
    ".lock",
    ".json",
    ".bin",
    ".onnx",
    ".safetensors",
    ".pt",
    ".pth",
    ".model",
    ".node",
    ".pickle",
    ".pkl",
    ".npy",
    ".npz",
    ".wasm",
    ".dll",
    ".so",
    ".pyd",
    ".dylib",
    ".o",
    ".obj",
    ".a",
    ".lib",
    ".c",
    ".h",
    ".cpp",
)
_MODEL_FILE_SUFFIXES = (
    ".pth",
    ".pt",
    ".onnx",
    ".safetensors",
    ".bin",
    ".model",
    ".ckpt",
    ".h5",
    ".pb",
    ".tflite",
    ".pkl",
    ".pickle",
    ".npy",
    ".npz",
    ".msgpack",
    ".fst",
    ".arpa",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".py",
    ".pyx",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".dll",
    ".pyd",
    ".so",
    ".dylib",
    ".exe",
    ".whl",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".c",
    ".h",
    ".cpp",
    ".cu",
    ".cuh",
    ".html",
    ".htm",
    ".xml",
)
_MODEL_EXACT_SUFFIXLESS_FILES = {
    "tokens.txt",
    "vocab.txt",
    "merges.txt",
    "requirements.txt",
    "cmvn.txt",
}
_VENV_FILE_SUFFIXES = (
    ".exe",
    ".dll",
    ".pyd",
    ".py",
    ".pyc",
    ".pyo",
    ".ps1",
    ".bat",
    ".cmd",
    ".sh",
    ".csh",
    ".fish",
    ".cfg",
    ".json",
    ".txt",
    ".pth",
    ".so",
    ".dylib",
    ".lib",
    ".h",
)
_VENV_EXTENSIONLESS_NAMES = {
    "activate",
    "deactivate",
    "pip",
    "pip3",
    "metadata",
    "record",
    "wheel",
    "installer",
    "python",
    "python3",
}


def _looks_like_user_document(rel: str) -> bool:
    normalized = rel.replace("\\", "/").strip("/").lower()
    name = normalized.rsplit("/", 1)[-1]
    if name.endswith(_USER_DOCUMENT_SUFFIXES):
        return True
    return name.startswith(
        ("user-", "user_", "custom-", "custom_", "my-", "my_", "keep-", "keep_", "用户", "我的")
    )


def _is_reclaimable_app_file(kind: str, rel: str) -> bool:
    """Return True only for files recognisably owned by this app in a model/venv."""
    normalized = rel.replace("\\", "/").strip("/").lower()
    if not normalized:
        return False
    parts = normalized.split("/")
    if kind == "stt_models":
        return normalized in {
            "model.int8.onnx",
            "model.onnx",
            "tokens.txt",
            "silero_vad.onnx",
            "vad/silero_vad.onnx",
            "config.json",
            "configuration.json",
            "am.mvn",
            "cmvn.txt",
        }
    if kind == "tts_runtime":
        allowed_dirs = {
            "checkpoints",
            "models",
            "indextts25",
            "sources",
            "src",
            "hf_cache",
            "nltk_data",
            "tools",
            ".cache",
        }
        allowed_files = {
            ".voicelab_ready.json",
            "install.log",
        }
        if len(parts) == 1:
            return parts[0] in allowed_files
        if parts[0] not in allowed_dirs:
            return False
        if _looks_like_user_document(normalized):
            return False
        name = parts[-1]
        if name in _MODEL_EXACT_SUFFIXLESS_FILES:
            return True
        if (
            len(parts) >= 5
            and parts[1] == "hub"
            and parts[2].startswith("models--")
            and parts[3] in {"blobs", "refs"}
        ):
            return True
        return name.endswith(_MODEL_FILE_SUFFIXES)
    return False


def _is_reclaimable_cache_file(cache_name: str, rel: str) -> bool:
    normalized = rel.replace("\\", "/").strip("/").lower()
    if not normalized or _looks_like_user_document(normalized):
        return False
    parts = normalized.split("/")
    top = parts[0]
    if cache_name == "pip":
        if top in {"pip.ini", "selfcheck.json", "wheels", "wheels-v0"}:
            return True
        if top.startswith("http") or top.startswith("wheels-v"):
            return True
        return normalized.endswith((".whl", ".tar.gz", ".zip", ".part", ".tmp"))
    if cache_name == "uv":
        prefixes = (
            "archive-v",
            "built-wheels-v",
            "environments-v",
            "wheels-v",
            "simple-v",
            "sdists-v",
            "git-v",
            "interpreter-v",
            "symlinks-v",
            "cache-v",
            "source-build-v",
        )
        if top.startswith(prefixes):
            return True
        return normalized.endswith((".whl", ".tar.gz", ".zip", ".part", ".tmp"))
    if cache_name == "torch":
        return top in {"hub", "checkpoints", "extensions"} or normalized.endswith(
            (".pth", ".pt", ".bin", ".json")
        )
    if cache_name == "modelscope":
        return top in {"hub", "models"} or normalized.endswith(
            (".bin", ".safetensors", ".json", ".model", ".onnx", ".tar", ".gz", ".zip")
        )
    if cache_name in {"temp", "updates"}:
        return normalized.endswith(_CACHE_ARTIFACT_SUFFIXES)
    if top in {"tex.cache", "fontlist-v390.json"}:
        return True
    if top in {"cache", "data", "config", "uv", "tools", "bin"}:
        return normalized.endswith(_CACHE_ARTIFACT_SUFFIXES)
    return normalized.endswith(_CACHE_ARTIFACT_SUFFIXES)


def _target_manifest_verified(
    dest_dir: Path, manifest: dict[str, dict[str, Any]]
) -> tuple[bool, str]:
    if not manifest:
        return False, "缺少来源清单，保留原件"
    for rel, meta in manifest.items():
        target = dest_dir / Path(*rel.split("/"))
        if (
            find_reparse_ancestor(target) is not None
            or is_reparse_or_symlink(target)
            or not target.is_file()
        ):
            return False, f"目标文件缺失或为链接：{rel}"
        try:
            if int(target.stat().st_size) != int(meta.get("size", -1)):
                return False, f"目标文件大小不符：{rel}"
            if _sha256_file(target) != str(meta.get("sha256", "")):
                return False, f"目标文件哈希不符：{rel}"
        except OSError as exc:
            return False, f"目标文件校验失败：{rel}（{exc}）"
    return True, ""


def _target_venv_verified(dest_dir: Path, entry: dict[str, Any]) -> tuple[bool, str]:
    if find_reparse_ancestor(dest_dir) is not None or is_reparse_or_symlink(dest_dir):
        return False, "目标虚拟环境路径包含链接或联接点"
    base_python_text = str(entry.get("base_python", "") or "")
    if not base_python_text or not Path(base_python_text).is_file():
        return False, "缺少受信任基础解释器信息，保留原件"
    ok, detail = _default_validate_venv(dest_dir, Path(base_python_text))
    if not ok:
        return False, f"目标虚拟环境校验失败：{detail}"
    manifest = entry.get("target_manifest") or entry.get("manifest") or {}
    if not manifest:
        return False, "缺少虚拟环境目标校验清单，保留原件"
    for rel, meta in manifest.items():
        target = dest_dir / Path(*rel.split("/"))
        if meta.get("type") == "symlink":
            if find_reparse_ancestor(target.parent) is not None or not target.is_symlink():
                return False, f"目标虚拟环境链接缺失或异常：{rel}"
            try:
                if os.readlink(target) != str(meta.get("target", "")):
                    return False, f"目标虚拟环境链接目标不符：{rel}"
            except OSError as exc:
                return False, f"目标虚拟环境链接校验失败：{rel}（{exc}）"
            continue
        if (
            find_reparse_ancestor(target) is not None
            or is_reparse_or_symlink(target)
            or not target.is_file()
        ):
            return False, f"目标虚拟环境文件缺失或为链接：{rel}"
        try:
            if int(target.stat().st_size) != int(meta.get("size", -1)):
                return False, f"目标虚拟环境文件大小不符：{rel}"
            if _sha256_file(target) != str(meta.get("sha256", "")):
                return False, f"目标虚拟环境文件哈希不符：{rel}"
        except OSError as exc:
            return False, f"目标虚拟环境文件校验失败：{rel}（{exc}）"
    return True, ""


def _source_manifest_unchanged(
    source_dir: Path,
    manifest: dict[str, dict[str, Any]],
    *,
    exclude_rel: set[str] | None = None,
    allow_hf_links: bool = False,
    base_python: Path | None = None,
    verified_cache: dict[tuple[str, int, int], str] | None = None,
) -> tuple[bool, list[dict[str, Any]], str]:
    try:
        if base_python is not None:
            listing = _collect_venv_entries(source_dir, base_python)
        else:
            listing = _collect_files(
                source_dir,
                exclude_rel=exclude_rel,
                allow_hf_links=allow_hf_links,
            )
    except _MigrationAbort as exc:
        return False, [], exc.reason
    if listing["unsafe_root"] or listing["links"]:
        return False, [], "来源含链接或联接点，保留原件"
    files = list(listing["files"])
    file_map = {item["rel"]: item for item in files}
    symlink_map = {item["rel"]: item for item in listing.get("symlinks", [])}
    if set(file_map) | set(symlink_map) != set(manifest.keys()):
        return False, [], "来源文件集合已变化，保留原件"
    for rel, meta in manifest.items():
        if meta.get("type") == "symlink":
            link_item = symlink_map.get(rel)
            if link_item is None or str(link_item.get("target", "")) != str(
                meta.get("target", "")
            ):
                return False, [], f"来源链接已变化，保留原件：{rel}"
            continue
        item = file_map.get(rel)
        if item is None:
            return False, [], f"来源文件集合已变化，保留原件：{rel}"
        size_val = int(item["size"])
        mtime_val = int(item["mtime_ns"])
        if size_val != int(meta.get("size", -1)) or mtime_val != int(meta.get("mtime_ns", -1)):
            return False, [], f"来源文件已修改，保留原件：{item['rel']}"
        expected_sha = str(meta.get("sha256", ""))
        cache_key = (_norm(item["path"]), size_val, mtime_val)
        if verified_cache is not None and verified_cache.get(cache_key) == expected_sha:
            continue
        try:
            actual_sha = _sha256_file(item["path"])
            if actual_sha != expected_sha:
                return False, [], f"来源文件哈希已变化，保留原件：{item['rel']}"
            if verified_cache is not None:
                verified_cache[cache_key] = actual_sha
        except OSError as exc:
            return False, [], f"来源校验失败：{item['rel']}（{exc}）"
    return True, files, ""


def _delete_manifest_files(
    source_dir: Path,
    manifest: dict[str, dict[str, Any]],
    allowed_root: Path,
    *,
    verified_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    freed = 0
    removed = 0
    failed: list[str] = []
    if find_reparse_ancestor(source_dir) is not None or is_reparse_or_symlink(source_dir):
        return {"freed_bytes": 0, "removed_files": 0, "failed": list(manifest)}
    for rel in manifest:
        meta = manifest[rel]
        path = source_dir / Path(*rel.split("/"))
        if not is_within(path, allowed_root):
            failed.append(rel)
            continue
        current = path.parent
        bad_ancestor = False
        while is_within(current, allowed_root) and not _same_path(current, allowed_root):
            if is_reparse_or_symlink(current):
                bad_ancestor = True
                break
            parent = current.parent
            if parent == current:
                break
            current = parent
        if bad_ancestor:
            failed.append(rel)
            continue
        if meta.get("type") == "symlink":
            try:
                if not path.is_symlink() or os.readlink(path) != str(meta.get("target", "")):
                    failed.append(rel)
                    continue
                path.unlink()
                removed += 1
            except OSError:
                failed.append(rel)
            continue
        if is_reparse_or_symlink(path) or not path.is_file():
            failed.append(rel)
            continue
        try:
            stat_result = path.stat()
            size = int(stat_result.st_size)
            mtime_val = int(stat_result.st_mtime_ns)
            expected_sha = str(meta.get("sha256", ""))
            if size != int(meta.get("size", -1)) or mtime_val != int(meta.get("mtime_ns", -1)):
                failed.append(rel)
                continue
            cache_key = (_norm(path), size, mtime_val)
            sha_ok = (
                verified_cache is not None
                and verified_cache.get(cache_key) == expected_sha
            )
            if not sha_ok and _sha256_file(path) != expected_sha:
                failed.append(rel)
                continue
            path.unlink()
            freed += size
            removed += 1
        except OSError:
            failed.append(rel)
    return {"freed_bytes": freed, "removed_files": removed, "failed": failed}


def _prune_empty_dirs(root: Path) -> int:
    removed = 0

    def _walk(directory: Path) -> None:
        nonlocal removed
        if not directory.is_dir() or is_reparse_or_symlink(directory):
            return
        try:
            entries = list(os.scandir(directory))
        except OSError:
            return
        for entry in entries:
            entry_path = Path(entry.path)
            if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                continue
            if entry.is_dir(follow_symlinks=False):
                _walk(entry_path)
        try:
            if not any(os.scandir(directory)):
                os.rmdir(directory)
                removed += 1
        except OSError:
            pass

    if root.is_dir() and not is_reparse_or_symlink(root):
        _walk(root)
    return removed


def _valid_install_manifest(install_root: Path) -> bool:
    manifest_path = install_root / "runtime" / "app" / "release_manifest.json"
    if (
        not manifest_path.is_file()
        or is_reparse_or_symlink(manifest_path)
        or find_reparse_ancestor(manifest_path) is not None
    ):
        return False
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(parsed, dict)
        and str(parsed.get("name", "")) in {"NakaLive", "OpenVTS-Live"}
        and bool(str(parsed.get("version", "")).strip())
    )


def _load_program_file_manifest(install_root: Path) -> dict[str, dict[str, Any]] | None:
    """Load an optional per-file build manifest; legacy releases do not have one."""
    candidates = [install_root / "runtime" / "app" / "release_files.json"]
    parsed_candidates: list[dict[str, Any]] = []
    release_manifest = install_root / "runtime" / "app" / "release_manifest.json"
    if (
        release_manifest.is_file()
        and not is_reparse_or_symlink(release_manifest)
        and find_reparse_ancestor(release_manifest) is None
    ):
        with contextlib.suppress(OSError, ValueError):
            parsed_release = json.loads(release_manifest.read_text(encoding="utf-8"))
            if isinstance(parsed_release, dict):
                parsed_candidates.append(parsed_release)
    for manifest_path in candidates:
        if (
            not manifest_path.is_file()
            or is_reparse_or_symlink(manifest_path)
            or find_reparse_ancestor(manifest_path) is not None
        ):
            continue
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(parsed, dict):
            parsed_candidates.insert(0, parsed)
    for parsed in parsed_candidates:
        raw_files = parsed.get("files") if isinstance(parsed.get("files"), dict) else None
        if not raw_files:
            continue
        manifest: dict[str, dict[str, Any]] = {}
        valid = True
        for raw_rel, raw_meta in raw_files.items():
            rel = str(raw_rel or "").replace("\\", "/").strip("/")
            parts = rel.split("/")
            is_root_entry = len(parts) == 1 and parts[0].lower() in {
                "nakalive.exe",
                "openvts-live.exe",
            }
            if (
                not rel
                or rel.startswith("/")
                or ":" in rel
                or any(part in {"", ".", ".."} for part in parts)
                or (not is_root_entry and parts[0] not in {"runtime", "skills"})
                or rel == "runtime/app/release_files.json"
                or not isinstance(raw_meta, dict)
            ):
                valid = False
                break
            try:
                size = int(raw_meta.get("size", -1))
            except (TypeError, ValueError):
                valid = False
                break
            sha = str(raw_meta.get("sha256", raw_meta.get("sha", "")) or "").lower()
            if size < 0 or not re.fullmatch(r"[0-9a-f]{64}", sha):
                valid = False
                break
            manifest[rel] = {"size": size, "sha256": sha}
        if valid and manifest:
            return manifest
    return None


def _reclaim_old_program_files(legacy_root: Path, current_install_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "freed_bytes": 0,
        "removed_files": 0,
        "removed_dirs": 0,
        "kept": [],
        "failed": [],
        "reclaimed": False,
    }
    if _same_path(legacy_root, current_install_root):
        result["kept"].append("与原安装同目录，跳过旧程序回收")
        return result
    if is_within(legacy_root, current_install_root) or is_within(
        current_install_root, legacy_root
    ):
        result["kept"].append("新旧安装目录互相包含，跳过旧程序回收")
        return result
    if not (
        (current_install_root / "NakaLive.exe").is_file()
        or (current_install_root / "OpenVTS-Live.exe").is_file()
    ) or not _valid_install_manifest(current_install_root):
        result["kept"].append("新安装目录证据不足，保留旧程序文件")
        return result
    if not (
        (legacy_root / "NakaLive.exe").is_file()
        or (legacy_root / "OpenVTS-Live.exe").is_file()
    ) or not _valid_install_manifest(legacy_root):
        result["kept"].append("旧安装程序清单不足，保留旧程序文件")
        return result
    targets: list[Path] = []
    for name in ("NakaLive.exe", "OpenVTS-Live.exe", "uninst.exe"):
        candidate = legacy_root / name
        if is_reparse_or_symlink(candidate):
            result["kept"].append(f"旧程序入口是链接，保留：{name}")
            return result
        if candidate.is_file():
            targets.append(candidate)
    file_manifest = _load_program_file_manifest(legacy_root)
    for dirname in ("runtime", "skills"):
        base = legacy_root / dirname
        if not base.exists():
            continue
        if file_manifest is None:
            result["kept"].append(
                f"旧版本缺少逐文件构建清单，完整保留旧程序目录：{dirname}"
            )
            continue
        if find_reparse_ancestor(base) is not None:
            result["kept"].append(f"旧程序目录含链接，保留：{dirname}")
            return result
        try:
            listing = _collect_files(base)
        except _MigrationAbort as exc:
            result["kept"].append(f"旧程序目录无法验证，保留：{exc.reason}")
            return result
        if listing["links"]:
            result["kept"].append(f"旧程序目录含链接，保留：{dirname}")
            return result
        manifest_rels = {
            rel for rel in file_manifest if rel == dirname or rel.startswith(dirname + "/")
        }
        if not manifest_rels:
            result["kept"].append(
                f"逐文件构建清单未覆盖旧程序目录，完整保留：{dirname}"
            )
            continue
        listed_paths = {legacy_root / Path(*rel.split("/")) for rel in manifest_rels}
        manifest_meta_path = legacy_root / "runtime" / "app" / "release_files.json"
        unknown = [
            item["rel"]
            for item in listing["files"]
            if item["path"] not in listed_paths
            and item["path"] != manifest_meta_path
        ]
        if unknown:
            shown = ", ".join(unknown[:5])
            result["kept"].append(
                f"旧程序目录存在未列入逐文件清单的文件，保留：{dirname}（{shown}）"
            )
        modified_or_missing = False
        for rel in sorted(manifest_rels):
            meta = file_manifest[rel]
            path = legacy_root / Path(*rel.split("/"))
            if not path.exists() and not is_reparse_or_symlink(path):
                continue
            if (
                is_reparse_or_symlink(path)
                or find_reparse_ancestor(path) is not None
                or not path.is_file()
            ):
                result["kept"].append(f"旧程序文件为链接/异常项，保留：{rel}")
                modified_or_missing = True
                continue
            try:
                st = path.stat()
                if (
                    int(st.st_size) != int(meta["size"])
                    or _sha256_file(path) != str(meta["sha256"])
                ):
                    result["kept"].append(f"旧程序文件已被修改，保留：{rel}")
                    modified_or_missing = True
                    continue
            except OSError as exc:
                result["kept"].append(f"旧程序文件无法校验，保留：{rel}（{exc}）")
                modified_or_missing = True
                continue
            targets.append(path)
        manifest_meta = manifest_meta_path if dirname == "runtime" else None
        if (
            manifest_meta is not None
            and not unknown
            and not modified_or_missing
            and manifest_meta not in targets
            and manifest_meta.is_file()
            and not is_reparse_or_symlink(manifest_meta)
            and find_reparse_ancestor(manifest_meta) is None
        ):
            targets.append(manifest_meta)
    for path in targets:
        if (
            not is_within(path, legacy_root)
            or is_reparse_or_symlink(path)
            or find_reparse_ancestor(path) is not None
        ):
            result["kept"].append(f"旧程序路径校验失败，保留：{path}")
            continue
        try:
            size = int(path.stat().st_size)
            path.unlink()
            result["freed_bytes"] += size
            result["removed_files"] += 1
        except OSError:
            result["failed"].append(str(path))
            result["kept"].append(f"旧程序文件删除失败，保留：{path}")
    for dirname in ("runtime", "skills"):
        base = legacy_root / dirname
        if base.is_dir() and not is_reparse_or_symlink(base):
            result["removed_dirs"] += _prune_empty_dirs(base)
    if (legacy_root / "data").exists():
        result["kept"].append("旧 data 目录保留（仅回收符合条件且已校验的清单文件）")
    allowed_top = {"NakaLive.exe", "OpenVTS-Live.exe", "uninst.exe", "runtime", "skills", "data"}
    try:
        unknown = sorted(e.name for e in os.scandir(legacy_root) if e.name not in allowed_top)
    except OSError:
        unknown = []
    if unknown:
        result["kept"].append("旧目录中的未知/用户文件保留：" + ", ".join(unknown[:5]))
    result["reclaimed"] = bool(result["removed_files"])
    return result


def _reclaim_legacy_caches(legacy_data: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "freed_bytes": 0,
        "removed_files": 0,
        "removed_dirs": 0,
        "kept": [],
        "failed": [],
        "targets": [],
    }
    targets: list[tuple[str, Path]] = []
    cache_root = legacy_data / "cache"
    if cache_root.exists() and (
        is_reparse_or_symlink(cache_root) or find_reparse_ancestor(cache_root) is not None
    ):
        result["kept"].append(f"旧缓存路径含链接/联接点，保留：{cache_root}")
    if (
        cache_root.is_dir()
        and not is_reparse_or_symlink(cache_root)
        and find_reparse_ancestor(cache_root) is None
    ):
        for name in _LEGACY_CACHE_SUBDIRS:
            candidate = cache_root / name
            if (
                candidate.is_dir()
                and not is_reparse_or_symlink(candidate)
                and find_reparse_ancestor(candidate) is None
            ):
                targets.append((name, candidate))
            elif candidate.exists() and (
                is_reparse_or_symlink(candidate)
                or find_reparse_ancestor(candidate) is not None
            ):
                result["kept"].append(f"旧缓存含链接/联接点，保留：{candidate}")
    for cache_name, candidate in (
        ("temp", legacy_data / "temp"),
        ("updates", legacy_data / "runtime" / "updates"),
    ):
        if (
            candidate.is_dir()
            and not is_reparse_or_symlink(candidate)
            and find_reparse_ancestor(candidate) is None
        ):
            targets.append((cache_name, candidate))
        elif candidate.exists() and (
            is_reparse_or_symlink(candidate) or find_reparse_ancestor(candidate) is not None
        ):
            result["kept"].append(f"旧缓存含链接/联接点，保留：{candidate}")
    for cache_name, target in targets:
        try:
            listing = _collect_files(target)
        except _MigrationAbort as exc:
            result["kept"].append(f"旧缓存无法验证，保留 {target.name}：{exc.reason}")
            continue
        if listing["unsafe_root"] or listing["links"]:
            result["kept"].append(f"旧缓存含链接/联接点，保留：{target}")
            continue
        freed = 0
        removed = 0
        failed = False
        kept_user_files: list[str] = []
        for item in listing["files"]:
            path = item["path"]
            rel = str(item["rel"])
            if not _is_reclaimable_cache_file(cache_name, rel):
                kept_user_files.append(rel)
                continue
            if (
                not is_within(path, legacy_data)
                or is_reparse_or_symlink(path)
                or find_reparse_ancestor(path) is not None
            ):
                failed = True
                result["failed"].append(str(path))
                continue
            try:
                size = int(path.stat().st_size)
                path.unlink()
                freed += size
                removed += 1
            except OSError:
                failed = True
                result["failed"].append(str(path))
        dirs = _prune_empty_dirs(target)
        result["freed_bytes"] += freed
        result["removed_files"] += removed
        result["removed_dirs"] += dirs
        result["targets"].append(
            {"path": str(target), "freed_bytes": freed, "removed_files": removed, "failed": failed}
        )
        if kept_user_files:
            shown = ", ".join(sorted(kept_user_files)[:5])
            result["kept"].append(
                f"旧缓存包含非应用/用户文件，已保留：{target}（{shown}）"
            )
        if failed:
            result["kept"].append(f"旧缓存部分文件未能删除，已保留：{target}")
    return result


def _other_install_references(
    paths: StoragePaths,
    trusted_roots: list[dict[str, str]],
    registry_candidates: list[dict[str, str]] | None,
    target_data_root: Path,
    target_install_root: Path,
) -> list[str]:
    refs: list[str] = []
    active_sources = {"registry_uninstall", "registry_app_paths"}
    current_data = Path(os.path.abspath(str(paths.data_dir)))
    current_install = Path(os.path.abspath(str(paths.install_root)))
    for candidate in registry_candidates or []:
        if not isinstance(candidate, dict):
            continue
        source = str(candidate.get("source", "") or "")
        cdata = str(candidate.get("data_dir", "") or "").strip()
        cinst = str(candidate.get("install_dir", "") or "").strip()
        if cdata and _same_path(cdata, current_data):
            continue
        if cinst and _same_path(cinst, current_install):
            continue
        values = [value for value in (cdata, cinst) if value]
        points_to_target = any(
            is_within(value, target_install_root)
            or _same_path(value, target_data_root)
            or _same_path(value, target_install_root)
            for value in values
        )
        if points_to_target and source not in active_sources:
            continue
        if points_to_target and source in active_sources:
            refs.append(f"活动卸载注册表仍指向旧安装位置：{cinst or cdata}")
            continue
        for value in values:
            candidate_path = Path(os.path.abspath(value))
            if is_within(candidate_path, target_install_root):
                refs.append(f"注册表候选仍引用旧安装位置：{value}")
    for root in trusted_roots:
        other_data = Path(os.path.abspath(root["data_dir"]))
        if _same_path(other_data, target_data_root):
            continue
        if is_within(other_data, target_install_root):
            refs.append(f"其他安装数据目录位于旧根：{other_data}")
            continue
        loaded = _load_config_yaml(other_data / "config.yaml")
        if loaded is None:
            continue
        parsed = loaded[1]
        for key in CONFIG_KEYS:
            raw = _extract_config_value(parsed, key)
            if not raw:
                continue
            resolved = resolve_config_path(raw, install_root=other_data.parent)
            if is_within(resolved, target_install_root):
                refs.append(f"其他安装配置引用旧位置：{other_data / 'config.yaml'}（{key}）")
    loaded_current = _load_config_yaml(paths.data_dir / "config.yaml")
    if loaded_current is not None:
        parsed = loaded_current[1]
        for key in CONFIG_KEYS:
            raw = _extract_config_value(parsed, key)
            if not raw:
                continue
            resolved = resolve_config_path(raw, install_root=paths.install_root)
            if is_within(resolved, target_install_root):
                refs.append(f"当前配置仍引用旧位置：{key}")
    return refs


def _reclaim_trusted_legacy_after_migration(
    report: dict[str, Any],
    paths: StoragePaths,
    trusted_roots: list[dict[str, str]],
    registry_candidates: list[dict[str, str]] | None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if registry_candidates is None:
        registry_candidates = _registry_candidates()
    if not trusted_roots:
        return {
            "status": "ok",
            "partial": False,
            "runs": [],
            "freed_bytes": 0,
            "removed_files": 0,
            "removed_dirs": 0,
            "kept": [],
            "failed": [],
        }
    config_failed = bool(report.get("config_error")) or any(
        entry.get("status") == "config_update_failed" for entry in report.get("items", [])
    )
    blockers = list(report.get("blockers") or [])
    for root_index, root in enumerate(trusted_roots):
        legacy_data = Path(root["data_dir"])
        legacy_root = Path(os.path.abspath(root.get("install_dir", "") or legacy_data.parent))
        run: dict[str, Any] = {
            "trusted_root_index": root_index,
            "source": root.get("source", ""),
            "legacy_data": str(legacy_data),
            "legacy_root": str(legacy_root),
            "freed_bytes": 0,
            "removed_files": 0,
            "removed_dirs": 0,
            "items": [],
            "program": {},
            "caches": {},
            "kept": [],
            "failed": [],
            "status": "ok",
            "handoff_consumed": False,
        }
        runs.append(run)
        root_items = [
            entry
            for entry in report.get("items", [])
            if entry.get("trusted_root_index") == root_index
        ]

        def _keep(scope: str, path: str, reason: str, target_run: dict[str, Any] = run) -> None:
            target_run["kept"].append({"scope": scope, "path": path, "reason": reason})

        root_source = str(root.get("source", ""))
        if not (
            root_source.startswith("installer_handoff")
            or root_source.startswith("registry_")
        ):
            _keep("root", str(legacy_root), "缺少可信安装器换盘交接或注册表证据，保留旧文件")
            continue
        if (
            is_within(legacy_data, paths.install_root)
            or is_within(paths.install_root, legacy_data)
            or is_within(legacy_root, paths.install_root)
            or is_within(paths.install_root, legacy_root)
        ):
            _keep("root", str(legacy_root), "旧根与当前安装目录重叠，保留旧文件")
            continue
        if config_failed or blockers:
            _keep("root", str(legacy_root), "迁移尚未全部成功或配置仍引用旧位置，保留旧文件")
            continue
        if not any(entry.get("status") in {"migrated", "repointed"} for entry in root_items):
            _keep("root", str(legacy_root), "没有已完成的目标迁移项，证据不足")
            continue
        failed_items = [
            entry for entry in root_items if entry.get("status") in _RECLAIM_FAILURE_STATUSES
        ]
        if failed_items:
            first_failed = failed_items[0]
            _keep(
                "root",
                str(legacy_root),
                f"存在未完成迁移项（{first_failed.get('key')}={first_failed.get('status')}），保留旧文件",
            )
            continue

        # The handoff/registry pointer is one-shot: consume it once migration and config
        # switching have completed, before any deletion, so a retry or a later reinstall at
        # the old location can never replay automatic reclaim.
        consumed = _consume_trusted_legacy_root(
            paths, root, reason="migration_completed_before_reclaim"
        )
        run["handoff_consumed"] = consumed
        if not consumed:
            _keep(
                "root",
                str(legacy_root),
                "无法记录一次性交接消费状态，保留旧文件",
            )
            continue

        active_processes = running_processes_under(legacy_root)
        if active_processes:
            _keep(
                "root",
                str(legacy_root),
                f"旧安装仍有活动进程：{active_processes[0]}，保留旧文件",
            )
            continue
        other_refs = _other_install_references(
            paths, trusted_roots, registry_candidates, legacy_data, legacy_root
        )
        if other_refs:
            _keep("root", str(legacy_root), other_refs[0] + "，保留旧文件")
            continue

        ordered_items = sorted(
            root_items,
            key=lambda entry: len(Path(str(entry.get("source", ""))).parts),
            reverse=True,
        )
        reclaim_plans: list[
            tuple[dict[str, Any], Path, dict[str, dict[str, Any]], bool]
        ] = []
        block_root_reclaim = False
        for entry in ordered_items:
            kind = str(entry.get("kind", ""))
            status = str(entry.get("status", ""))
            if status != "migrated":
                continue
            if kind == "user_data":
                _keep("item", str(entry.get("source", "")), "用户数据/素材保留，不自动删除")
                continue
            if kind not in {"tts_runtime", "stt_models"}:
                continue
            source = Path(str(entry.get("source", "")))
            dest = Path(str(entry.get("dest", "")))
            manifest = entry.get("manifest") or {}
            if not manifest:
                _keep("item", str(source), "缺少来源清单，保留原件")
                block_root_reclaim = True
                continue
            base_python_path: Path | None = None
            target_ok, target_reason = _target_manifest_verified(dest, manifest)
            if not target_ok:
                _keep("item", str(source), target_reason)
                block_root_reclaim = True
                continue
            exclude_rel = None
            in_lock_verified: dict[tuple[str, int, int], str] = {}
            unchanged, _files, source_reason = _source_manifest_unchanged(
                source,
                manifest,
                exclude_rel=exclude_rel,
                allow_hf_links=kind == "tts_runtime",
                base_python=base_python_path,
                verified_cache=in_lock_verified,
            )
            if not unchanged:
                _keep("item", str(source), source_reason)
                block_root_reclaim = True
                continue
            materialized_paths = set(entry.get("materialized_paths") or [])
            delete_manifest: dict[str, dict[str, Any]] = {}
            preserved_user_files: list[str] = []
            for rel, meta in manifest.items():
                if rel in materialized_paths:
                    continue
                if not _is_reclaimable_app_file(kind, rel):
                    preserved_user_files.append(rel)
                    continue
                delete_manifest[rel] = meta
            if materialized_paths:
                _keep(
                    "item",
                    str(source),
                    "旧来源含 HF 链接快照与引用 blobs，保留原链接与 blob 文件",
                )
            if preserved_user_files:
                shown = ", ".join(sorted(preserved_user_files)[:5])
                _keep(
                    "item",
                    str(source),
                    f"旧目录含未识别/用户文件，保留：{shown}",
                )
                entry["preserved_user_files"] = sorted(preserved_user_files)[:50]
            if delete_manifest or not materialized_paths:
                reclaim_plans.append(
                    (entry, source, delete_manifest, bool(materialized_paths), in_lock_verified)
                )
            else:
                src_exists = source.exists()
                entry.update(
                    reclaimed_bytes=0,
                    reclaimed_files=0,
                    removed_dirs=0,
                    freed_bytes=int(entry.get("freed_bytes", 0)),
                    kept_source=src_exists,
                    source_dir_exists=src_exists,
                    kept_all_source_files=True,
                    reclaimed_rel_paths=[],
                    reclaim_state="none",
                    reclaimed=False,
                    reclaim_reason="旧来源仅含 HF 链接快照与 blobs，已完整保留",
                )

        if block_root_reclaim:
            _keep(
                "root",
                str(legacy_root),
                "旧模型/venv 未全部通过目标完整校验，跳过旧程序与缓存回收",
            )
            continue

        for entry, source, delete_manifest, had_links, in_lock_verified in reclaim_plans:
            if delete_manifest:
                outcome = _delete_manifest_files(
                    source,
                    delete_manifest,
                    source,
                    verified_cache=in_lock_verified,
                )
            else:
                outcome = {"freed_bytes": 0, "removed_files": 0, "failed": []}
            dirs_removed = _prune_empty_dirs(source) if outcome["removed_files"] else 0
            freed = int(outcome["freed_bytes"])
            removed_files = int(outcome["removed_files"])
            failed_rels = list(outcome["failed"])
            failed_set = set(failed_rels)
            reclaimed_rel_paths = (
                sorted(rel for rel in delete_manifest if rel not in failed_set)
                if removed_files
                else []
            )
            src_exists = source.exists()
            kept_all_files = removed_files == 0
            if failed_rels:
                reclaim_state = "error"
            elif removed_files == 0:
                reclaim_state = "none"
            elif src_exists or had_links or entry.get("preserved_user_files"):
                reclaim_state = "partial"
            else:
                reclaim_state = "all"

            entry["reclaimed_bytes"] = freed
            entry["reclaimed_files"] = removed_files
            entry["removed_dirs"] = dirs_removed
            entry["freed_bytes"] = int(entry.get("freed_bytes", 0)) + freed
            entry["kept_source"] = src_exists
            entry["source_dir_exists"] = src_exists
            entry["kept_all_source_files"] = kept_all_files
            entry["reclaimed_rel_paths"] = reclaimed_rel_paths[:50]
            entry["reclaim_state"] = reclaim_state
            entry["reclaimed"] = bool(freed and not failed_rels)

            base_reason = str(entry.get("reason", "")).strip()
            for stale_suffix in (
                "；校验通过后可按清单回收已校验旧副本",
                "；保留原目录",
                "，保留原目录",
            ):
                if base_reason.endswith(stale_suffix):
                    base_reason = base_reason[: -len(stale_suffix)].rstrip("；，")

            if failed_rels:
                if removed_files:
                    reclaim_reason = (
                        f"已按清单回收 {removed_files} 个旧副本（{format_bytes(freed)}），"
                        f"另有 {len(failed_rels)} 个未能删除并已保留：{failed_rels[0]}"
                    )
                else:
                    reclaim_reason = (
                        f"未能删除 {len(failed_rels)} 个旧文件，已全部保留：{failed_rels[0]}"
                    )
                entry["reclaim_reason"] = reclaim_reason
                entry["reason"] = f"{base_reason}；{reclaim_reason}" if base_reason else reclaim_reason
                run["failed"].append(
                    {
                        "scope": "item",
                        "path": str(source),
                        "files": failed_rels[:50],
                    }
                )
            elif reclaim_state == "none":
                reclaim_reason = "目标完整校验通过，本次未回收旧副本"
                if had_links:
                    reclaim_reason += "；旧 HF 链接快照与引用 blobs 保持原样"
                if entry.get("preserved_user_files"):
                    reclaim_reason += "；混杂的未识别/用户文件已保留"
                entry["reclaim_reason"] = reclaim_reason
                entry["reason"] = (
                    f"{base_reason}；未回收旧副本（源目录与文件均保留）"
                    if base_reason
                    else reclaim_reason
                )
            elif reclaim_state == "partial":
                reclaim_reason = (
                    f"目标完整校验通过、无活动引用且来源未变化，"
                    f"已按清单回收 {removed_files} 个已校验旧副本（{format_bytes(freed)}），"
                    "源目录仍在（其余文件已保留）"
                )
                if had_links:
                    reclaim_reason += "；旧 HF 链接快照与引用 blobs 保持原样"
                if entry.get("preserved_user_files"):
                    reclaim_reason += "；混杂的未识别/用户文件已保留"
                entry["reclaim_reason"] = reclaim_reason
                entry["reason"] = (
                    f"{base_reason}；已按清单回收 {removed_files} 个已校验旧副本"
                    f"（{format_bytes(freed)}），源目录仍在（其余文件已保留）"
                    if base_reason
                    else reclaim_reason
                )
            else:
                reclaim_reason = (
                    f"目标完整校验通过、无活动引用且来源未变化，"
                    f"已按清单回收全部 {removed_files} 个已校验旧副本（{format_bytes(freed)}），"
                    "源目录已移除"
                )
                entry["reclaim_reason"] = reclaim_reason
                entry["reason"] = (
                    f"{base_reason}；已按清单回收全部 {removed_files} 个已校验旧副本"
                    f"（{format_bytes(freed)}），源目录已移除"
                    if base_reason
                    else reclaim_reason
                )
            run["items"].append(
                {
                    "key": entry.get("key"),
                    "path": str(source),
                    "freed_bytes": freed,
                    "removed_files": removed_files,
                    "removed_dirs": dirs_removed,
                    "source_dir_exists": src_exists,
                    "kept_all_source_files": kept_all_files,
                    "reclaim_state": reclaim_state,
                    "reclaimed_rel_paths": reclaimed_rel_paths[:50],
                    "failed": failed_rels,
                }
            )
            run["freed_bytes"] += freed
            run["removed_files"] += int(outcome["removed_files"])
            run["removed_dirs"] += dirs_removed
            if outcome["failed"]:
                run["status"] = "partial"
                break

        if run["status"] == "partial":
            continue

        cache_outcome = _reclaim_legacy_caches(legacy_data)
        run["caches"] = cache_outcome
        run["freed_bytes"] += int(cache_outcome.get("freed_bytes", 0))
        run["removed_files"] += int(cache_outcome.get("removed_files", 0))
        run["removed_dirs"] += int(cache_outcome.get("removed_dirs", 0))
        for reason in cache_outcome.get("kept", []):
            _keep("cache", str(legacy_data), reason)
        if cache_outcome.get("failed"):
            run["status"] = "partial"
            run["failed"].append(
                {
                    "scope": "cache",
                    "path": str(legacy_data),
                    "files": list(cache_outcome.get("failed") or [])[:50],
                }
            )
            continue

        program_outcome = _reclaim_old_program_files(legacy_root, paths.install_root)
        run["program"] = program_outcome
        run["freed_bytes"] += int(program_outcome.get("freed_bytes", 0))
        run["removed_files"] += int(program_outcome.get("removed_files", 0))
        run["removed_dirs"] += int(program_outcome.get("removed_dirs", 0))
        for reason in program_outcome.get("kept", []):
            _keep("program", str(legacy_root), reason)
        if program_outcome.get("failed"):
            run["status"] = "partial"
            run["failed"].append(
                {
                    "scope": "program",
                    "path": str(legacy_root),
                    "files": list(program_outcome.get("failed") or [])[:50],
                }
            )

        if not run["freed_bytes"] and not run["kept"]:
            _keep("root", str(legacy_root), "未找到可证明独占且冗余的旧文件，全部保留")

    failed = [
        {"legacy_root": run["legacy_root"], **failure}
        for run in runs
        for failure in run.get("failed", [])
    ]
    return {
        "status": "partial" if failed else "ok",
        "partial": bool(failed),
        "runs": runs,
        "freed_bytes": sum(int(run["freed_bytes"]) for run in runs),
        "removed_files": sum(int(run["removed_files"]) for run in runs),
        "removed_dirs": sum(int(run["removed_dirs"]) for run in runs),
        "kept": [
            {"legacy_root": run["legacy_root"], **keep}
            for run in runs
            for keep in run.get("kept", [])
        ],
        "failed": failed,
    }


def migrate_storage(
    data_dir: str | Path,
    *,
    app_root: str | Path | None = None,
    progress: ProgressCallback | None = None,
    validator: Callable[[Path, Path], tuple[bool, str]] | None = None,
    legacy_system_temp: str | Path | None = None,
    cleanup_stale_temp: bool = True,
    registry_candidates: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Copy/verify legacy resources without deleting old sources; block unsafe external configs."""
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    report: dict[str, Any] = {
        "schema": 1,
        "status": "noop",
        "message_zh": "",
        "started_at": utc_now_iso(),
        "finished_at": "",
        "data_dir": str(paths.data_dir),
        "install_root": str(paths.install_root),
        "items": [],
        "summary": _summarize([]),
    }
    try:
        ensure_storage_layout(paths.data_dir, app_root=paths.install_root)
    except StorageError as exc:
        report["status"] = getattr(exc, "code", "storage_error")
        report["message_zh"] = str(exc)
        report["finished_at"] = utc_now_iso()
        return report

    acquired, lock_reason = _acquire_lock(paths)
    if not acquired:
        report["status"] = "busy"
        report["message_zh"] = lock_reason
        report["finished_at"] = utc_now_iso()
        return report
    op_token: str | None = None
    try:
        try:
            op_token = acquire_operation_lock(paths.data_dir, "storage_migration")
        except StorageBusyError as exc:
            report["status"] = "busy"
            report["message_zh"] = str(exc)
            report["finished_at"] = utc_now_iso()
            return report
        staging_cleanup = _cleanup_stale_staging(paths)
        if staging_cleanup.get("freed_bytes"):
            report["staging_cleanup"] = staging_cleanup

        trusted_roots = discover_trusted_legacy_roots(
            paths, registry_candidates=registry_candidates
        )
        adopted: dict[str, Any] | None = None
        try:
            adopted = adopt_legacy_config_if_fresh(
                paths.data_dir,
                app_root=paths.install_root,
                registry_candidates=registry_candidates,
                trusted_roots=trusted_roots,
            )
        except Exception:
            adopted = None
        if adopted:
            report["items"].append(
                {
                    "key": "legacy_config",
                    "kind": "config",
                    "source": adopted["source"],
                    "dest": adopted["dest"],
                    "status": "migrated",
                    "ownership": "legacy_readonly",
                    "verified": True,
                    "kept_source": True,
                    "trusted_root_index": adopted.get("trusted_root_index"),
                    "trusted_root_source": adopted.get("trusted_root_source", ""),
                    "bytes": int(adopted.get("bytes", 0)),
                    "reason": adopted["reason"],
                }
            )

        plan = plan_storage_migration(
            paths.data_dir,
            app_root=paths.install_root,
            registry_candidates=registry_candidates,
            trusted_roots=trusted_roots,
        )
        planned = [item for item in plan.get("items", []) if item.get("action") != "keep_custom"]
        custom_items = [
            item for item in plan.get("items", []) if item.get("action") == "keep_custom"
        ]
        for item in custom_items:
            report["items"].append({**item, "status": "kept_custom"})
        if not planned:
            report["summary"] = _summarize(report["items"])
            if adopted:
                report["status"] = "ok"
                report["message_zh"] = adopted["reason"]
            else:
                report["status"] = "noop"
                report["message_zh"] = "没有需要迁移的旧版资源"
        else:
            required_total = sum(
                int(item.get("bytes", 0))
                for item in planned
                if item.get("action") == "migrate" and item.get("kind") != "shared_model"
            )
            try:
                ensure_storage_ready(
                    paths.data_dir,
                    required_total,
                    purpose="迁移旧版语音资源",
                    reserve_bytes=32 * 1024 * 1024 if required_total else 0,
                )
            except StorageError as exc:
                report["status"] = getattr(exc, "code", "storage_error")
                report["message_zh"] = str(exc)
                for item in planned:
                    report["items"].append(
                        {
                            **item,
                            "status": getattr(exc, "code", "storage_error"),
                            "reason": str(exc),
                        }
                    )
                report["summary"] = _summarize(report["items"])
                _attach_blockers(
                    report,
                    paths,
                    registry_candidates=registry_candidates,
                    trusted_roots=trusted_roots,
                )
                report["finished_at"] = utc_now_iso()
                with contextlib.suppress(OSError):
                    write_storage_state(paths.state_path, "migration", report)
                return report

            config_path = paths.data_dir / "config.yaml"
            loaded_after = _load_config_yaml(config_path)
            _ = loaded_after
            backup_dir = paths.runtime_dir / "backups"
            config_updates: dict[str, str] = {}

            for item in planned:
                if item.get("action") == "adopt_config":
                    continue
                entry = {**item}
                report["items"].append(entry)
                source = Path(item["source"])
                dest = Path(item["dest"])
                if item.get("action") == "repoint":
                    if item.get("key") in CONFIG_KEYS:
                        config_updates[str(item["key"])] = str(dest)
                    entry.update(status="repointed", verified=False)
                    continue
                if item.get("kind") == "user_data":
                    try:
                        result = _copy_user_data_staged(source, dest, paths, progress=progress)
                    except _MigrationAbort as exc:
                        entry.update(status=exc.status, reason=exc.reason)
                        continue
                    entry.update(result)
                    conflicts = list(result.get("conflicts") or [])
                    skipped_links = list(result.get("skipped_links") or [])
                    if conflicts:
                        reason = (
                            "用户数据存在冲突，已保留现有文件且未覆盖；"
                            f"涉及：{', '.join(conflicts[:5])}"
                        )
                        if skipped_links:
                            reason += (
                                "；另有链接/联接点未导入并保留原件："
                                f"{', '.join(skipped_links[:5])}"
                            )
                        entry.update(
                            status="conflict",
                            kept_source=True,
                            reason=reason,
                        )
                    elif skipped_links:
                        entry.update(
                            status="skipped_reparse",
                            kept_source=True,
                            reason=(
                                "旧用户数据包含链接/联接点，未导入这些条目并保留原件；"
                                f"涉及：{', '.join(skipped_links[:5])}"
                            ),
                        )
                    else:
                        entry.update(status="migrated", kept_source=True)
                    continue
                if item.get("kind") == "shared_model":
                    entry.update(
                        status="skipped",
                        kept_source=True,
                        reason="共享缓存模型迁移清单已停用，保留原缓存",
                    )
                    continue
                if item.get("kind") == "token":
                    try:
                        result = _copy_single_file_staged(source, dest, paths, progress=progress)
                    except _MigrationAbort as exc:
                        entry.update(status=exc.status, reason=exc.reason)
                        continue
                    entry.update(result)
                    entry.update(status="migrated", kept_source=True)
                    if item.get("key") in CONFIG_KEYS:
                        config_updates[str(item["key"])] = str(dest)
                    continue
                try:
                    result = _copy_dir_staged(
                        source,
                        dest,
                        paths,
                        exclude_rel=set(),
                        progress=progress,
                        allow_hf_links=item.get("kind") == "tts_runtime",
                    )
                except _MigrationAbort as exc:
                    entry.update(status=exc.status, reason=exc.reason)
                    continue
                entry.update(result)
                entry.update(status="migrated", kept_source=True)
                entry.setdefault("reason", "已复制并校验，原始来源按要求保留")
                if item.get("key") in CONFIG_KEYS:
                    config_updates[str(item["key"])] = str(dest)

            if config_updates:
                if not config_path.is_file():
                    config_ok, config_error = False, "配置文件不存在，无法更新迁移后的路径"
                else:
                    config_ok, config_error = _write_config_updates(
                        config_path, config_updates, backup_dir=backup_dir
                    )
                if not config_ok:
                    report["config_error"] = config_error
                    for entry in report["items"]:
                        if entry.get("status") in {"migrated", "repointed"} and entry.get(
                            "key"
                        ) in CONFIG_KEYS:
                            entry["verified_copy"] = True
                            entry["status"] = "config_update_failed"
                            entry["reason"] = config_error
                    report["status"] = "partial"

            _attach_blockers(
                report,
                paths,
                registry_candidates=registry_candidates,
                trusted_roots=trusted_roots,
            )
            reclaim_report = _reclaim_trusted_legacy_after_migration(
                report,
                paths,
                plan.get("trusted_roots", []),
                registry_candidates,
            )
            report["reclaim"] = reclaim_report
            reclaim_bytes = int(reclaim_report.get("freed_bytes", 0))
            reclaim_failures = len(reclaim_report.get("failed") or [])

            summary = _summarize(report["items"])
            summary["freed_bytes"] = max(int(summary.get("freed_bytes", 0)), reclaim_bytes)
            summary["reclaim_failures"] = reclaim_failures
            if reclaim_failures:
                summary["errors"] = int(summary.get("errors", 0)) + reclaim_failures
            report["summary"] = summary
            if reclaim_failures:
                report["status"] = "partial"
            if report.get("status") != "partial":
                if summary["errors"] or summary["conflicts"]:
                    report["status"] = "partial"
                elif summary["migrated"] or summary["repointed"]:
                    report["status"] = "ok"
                else:
                    report["status"] = "noop"
            parts = []
            if summary["migrated"]:
                migrated_text = format_bytes(summary["migrated_bytes"])
                parts.append(f"已迁移 {summary['migrated']} 项（{migrated_text}）")
            if summary["repointed"]:
                parts.append(f"已修正旧路径配置 {summary['repointed']} 项")
            if summary["kept_custom"]:
                parts.append(f"保留自定义/外部路径 {summary['kept_custom']} 项")
            if summary["kept_incompatible"]:
                parts.append(f"保留不兼容旧环境 {summary['kept_incompatible']} 项")
            if summary["conflicts"]:
                parts.append(f"冲突未覆盖 {summary['conflicts']} 项")
            if summary["errors"]:
                parts.append(f"失败/未完成 {summary['errors']} 项")
            reclaim_removed = int(reclaim_report.get("removed_files", 0))
            if reclaim_bytes or reclaim_removed:
                parts.append(f"已按清单回收旧文件 {format_bytes(reclaim_bytes)}")
            if reclaim_failures:
                if reclaim_bytes or reclaim_removed:
                    parts.append(f"旧文件回收部分失败，保留 {reclaim_failures} 项")
                else:
                    parts.append(f"旧文件回收失败 {reclaim_failures} 项（已保留未删除文件）")
            elif not reclaim_bytes and not reclaim_removed and summary["migrated"]:
                parts.append("旧来源文件均已保留")
            report["message_zh"] = "；".join(parts) or "没有需要迁移的旧版资源"

        if cleanup_stale_temp and report["status"] not in {"busy"}:
            temp_report = _stale_app_temp_cleanup(
                paths.data_dir, legacy_system_temp=legacy_system_temp
            )
            if temp_report:
                report["startup_cleanup"] = temp_report
                cleaned_bytes = int(temp_report.get("freed_bytes", 0))
                if cleaned_bytes:
                    note = f"已清理无用残留临时文件 {format_bytes(cleaned_bytes)}"
                    report["message_zh"] = (
                        f"{report['message_zh']}；{note}" if report["message_zh"] else note
                    )
        _attach_blockers(
            report,
            paths,
            registry_candidates=registry_candidates,
            trusted_roots=trusted_roots,
        )
        report["finished_at"] = utc_now_iso()
        report["summary"] = _summarize(report["items"])
        if report.get("reclaim"):
            report["summary"]["freed_bytes"] = max(
                int(report["summary"].get("freed_bytes", 0)),
                int(report["reclaim"].get("freed_bytes", 0)),
            )
            reclaim_failures = len(report["reclaim"].get("failed") or [])
            report["summary"]["reclaim_failures"] = reclaim_failures
            if reclaim_failures:
                report["summary"]["errors"] = (
                    int(report["summary"].get("errors", 0)) + reclaim_failures
                )
                report["status"] = "partial"
        cleaned_bytes_total = 0
        if report.get("staging_cleanup"):
            cleaned_bytes_total += int(report["staging_cleanup"].get("freed_bytes", 0))
        if report.get("startup_cleanup"):
            cleaned_bytes_total += int(report["startup_cleanup"].get("freed_bytes", 0))
        if cleaned_bytes_total:
            report["summary"]["cleaned_bytes"] = cleaned_bytes_total
        with contextlib.suppress(OSError):
            previous_state = read_storage_state(paths.state_path).get("migration") or {}
            preserve_previous = (
                report["status"] == "noop"
                and not report["items"]
                and previous_state.get("status") in {"ok", "partial"}
                and bool(previous_state.get("items"))
            )
            if not preserve_previous:
                write_storage_state(paths.state_path, "migration", report)
        return report
    finally:
        if op_token is not None:
            release_operation_lock(paths.data_dir, op_token)
        _release_lock(paths)


def migrate_legacy_venv_only(
    source: str | Path,
    dest: str | Path,
    *,
    data_dir: str | Path,
    validator: Callable[[Path, Path], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Utility used by tests/troubleshooting to relocate one venv safely."""
    paths = resolve_storage_paths(data_dir)
    try:
        result = _relocate_venv(Path(source), Path(dest), paths, validator=validator)
    except _MigrationAbort as exc:
        return {"status": exc.status, "reason": exc.reason, "verified": False}
    return {**result, "status": "migrated"}


def needs_migration(plan: dict[str, Any]) -> bool:
    return any(item.get("action") != "keep_custom" for item in plan.get("items", []))


def cleanup_uninstall_downloads(
    data_dir: str | Path, *, app_root: str | Path | None = None
) -> dict[str, Any]:
    """Uninstaller-only cleanup of app-downloaded TTS/STT models and app caches.

    Preserves user data, custom/unknown files, external/shared caches and links.  Never
    removes the data directory recursively.
    """
    paths = resolve_storage_paths(data_dir, app_root=app_root)
    report: dict[str, Any] = {
        "schema": 1,
        "status": "ok",
        "data_dir": str(paths.data_dir),
        "freed_bytes": 0,
        "removed_files": 0,
        "removed_dirs": 0,
        "kept": [],
        "errors": [],
        "message_zh": "",
    }
    if not paths.data_dir.exists():
        report["message_zh"] = "未找到数据目录，无需清理已下载的模型和应用缓存。"
        return report
    bad_ancestor = find_reparse_ancestor(paths.data_dir)
    if bad_ancestor is not None or is_reparse_or_symlink(paths.data_dir):
        report["status"] = "skipped"
        report["message_zh"] = (
            "数据目录包含符号链接或目录联接点，已停止清理并保留所有模型与缓存："
            f"{bad_ancestor or paths.data_dir}"
        )
        return report
    if not paths.data_dir.is_dir():
        report["status"] = "skipped"
        report["message_zh"] = f"数据路径不是文件夹，未清理：{paths.data_dir}"
        return report
    try:
        token = acquire_operation_lock(paths.data_dir, "uninstall_cleanup")
    except StorageBusyError as exc:
        report["status"] = "skipped"
        report["message_zh"] = f"检测到其他存储任务正在进行，未清理已下载模型和缓存：{exc}"
        return report
    except StorageError as exc:
        report["status"] = "skipped"
        report["message_zh"] = f"无法获取卸载清理锁，未清理已下载模型和缓存：{exc}"
        return report
    kept_keys: set[str] = set()
    unsafe_reparse = False

    def _keep(reason: str) -> None:
        if reason not in kept_keys:
            kept_keys.add(reason)
            report["kept"].append(reason)

    def _clean_tree(target: Path, predicate: Any, *, keep_reason: str) -> None:
        nonlocal unsafe_reparse
        if not target.exists():
            return
        if find_reparse_ancestor(target) is not None or is_reparse_or_symlink(target):
            unsafe_reparse = True
            _keep(f"{keep_reason}路径含链接/联接点，已保留：{target}")
            return
        if not target.is_dir():
            return
        stack: list[tuple[Path, str]] = [(target, "")]
        while stack:
            current, prefix = stack.pop()
            try:
                entries = sorted(os.scandir(current), key=lambda item: item.name.lower())
            except OSError as exc:
                report["errors"].append(f"无法读取 {current}：{exc}")
                continue
            for entry in entries:
                entry_path = Path(entry.path)
                rel = f"{prefix}/{entry.name}" if prefix else entry.name
                rel_posix = rel.replace("\\", "/")
                try:
                    if entry.is_symlink() or is_reparse_or_symlink(entry_path):
                        _keep(f"{keep_reason}含链接/联接点，已保留：{entry_path}")
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((entry_path, rel_posix))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if not predicate(rel_posix):
                        _keep(f"{keep_reason}保留未识别/用户文件：{entry_path}")
                        continue
                    if (
                        not is_within(entry_path, paths.data_dir)
                        or find_reparse_ancestor(entry_path) is not None
                    ):
                        _keep(f"{keep_reason}路径校验失败，已保留：{entry_path}")
                        continue
                    size = int(entry_path.stat().st_size)
                    entry_path.unlink()
                    report["freed_bytes"] += size
                    report["removed_files"] += 1
                except OSError as exc:
                    report["errors"].append(f"无法删除 {entry_path}：{exc}")
        with contextlib.suppress(OSError):
            report["removed_dirs"] += _prune_empty_dirs(target)

    try:
        for subdir in (
            "checkpoints",
            "models",
            "sources",
            "src",
            "hf_cache",
            "nltk_data",
            "tools",
            ".cache",
        ):
            _clean_tree(
                paths.tts_runtime_dir / subdir,
                lambda rel, name=subdir: _is_reclaimable_app_file(
                    "tts_runtime", f"{name}/{rel}"
                ),
                keep_reason="TTS 模型/缓存：",
            )
        for name in (".voicelab_ready.json", "install.log"):
            ready_file = paths.tts_runtime_dir / name
            if not ready_file.is_file():
                continue
            if (
                is_reparse_or_symlink(ready_file)
                or find_reparse_ancestor(ready_file) is not None
            ):
                if find_reparse_ancestor(ready_file.parent) is not None:
                    unsafe_reparse = True
                _keep(f"TTS 模型/缓存：保留链接：{ready_file}")
                continue
            try:
                size = int(ready_file.stat().st_size)
                ready_file.unlink()
                report["freed_bytes"] += size
                report["removed_files"] += 1
            except OSError as exc:
                report["errors"].append(f"无法删除 {ready_file}：{exc}")
        _clean_tree(
            paths.stt_models_dir,
            lambda rel: _is_reclaimable_app_file("stt_models", rel),
            keep_reason="STT 模型：",
        )
        for cache_name in _LEGACY_CACHE_SUBDIRS:
            _clean_tree(
                paths.cache_dir / cache_name,
                lambda rel, name=cache_name: _is_reclaimable_cache_file(name, rel),
                keep_reason=f"应用缓存（{cache_name}）：",
            )
        _clean_tree(
            paths.temp_dir,
            lambda rel: _is_reclaimable_cache_file("temp", rel),
            keep_reason="临时文件：",
        )
        _clean_tree(
            paths.updates_dir,
            lambda rel: _is_reclaimable_cache_file("updates", rel),
            keep_reason="更新包缓存：",
        )
    finally:
        release_operation_lock(paths.data_dir, token)

    if report["errors"]:
        report["status"] = "partial"
        report["message_zh"] = (
            "部分已下载模型或缓存未能清理，已保留剩余文件："
            + str(report["errors"][0])
        )
    elif unsafe_reparse:
        if report["removed_files"] == 0:
            report["status"] = "skipped"
            report["message_zh"] = (
                "检测到目录链接或目录联接点，已安全跳过清理并保留所有模型与缓存。"
            )
        else:
            report["status"] = "partial"
            report["message_zh"] = (
                "已清理部分已下载模型和缓存，但检测到链接/目录联接点，"
                "其余文件已安全保留。"
            )
    elif report["removed_files"] == 0:
        report["message_zh"] = "未发现可清理的已下载模型或应用缓存，未删除任何文件。"
    else:
        extras = []
        if report["kept"]:
            extras.append(f"保留用户/未识别文件或链接 {len(report['kept'])} 处")
        suffix = "；" + "；".join(extras) if extras else ""
        report["message_zh"] = (
            f"已清理已下载的模型和应用缓存：移除 {report['removed_files']} 个文件，"
            f"释放 {format_bytes(report['freed_bytes'])}{suffix}。"
        )
    return report


def snapshot_storage(data_dir: str | Path, *, app_root: str | Path | None = None) -> dict[str, Any]:
    return storage_overview(data_dir, app_root=app_root, include_sizes=True)


def shared_snapshot_roots(env: Iterable[tuple[str, str]] | None = None) -> list[Path]:
    """Return standard shared HuggingFace cache roots (read-only discovery)."""
    values: dict[str, str]
    if env is None:
        values = {key: os.environ.get(key, "") for key in (
            "TRANSFORMERS_CACHE",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "USERPROFILE",
            "HOME",
        )}
    else:
        values = dict(env)
    roots: list[Path] = []
    for key in (
        "TRANSFORMERS_CACHE",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
    ):
        raw = values.get(key, "").strip()
        if raw:
            roots.append(Path(raw).expanduser() / "hub" if Path(raw).name != "hub" else Path(raw))
    hf_home = values.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    cache = values.get("XDG_CACHE_HOME", "").strip()
    home_raw = values.get("USERPROFILE", "").strip() or values.get("HOME", "").strip()
    home = Path(home_raw) if home_raw else Path.home()
    roots.append((Path(cache).expanduser() if cache else home / ".cache") / "huggingface" / "hub")
    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = _norm(root)
        if key not in seen:
            seen.add(key)
            deduped.append(root)
    return deduped


__all__ = [
    "CONFIG_KEYS",
    "StorageMigrationIncomplete",
    "adopt_legacy_config_if_fresh",
    "discover_trusted_legacy_roots",
    "migrate_legacy_venv_only",
    "migrate_storage",
    "migration_block_message",
    "migration_blockers",
    "needs_migration",
    "plan_storage_migration",
    "shared_snapshot_roots",
    "snapshot_storage",
]
