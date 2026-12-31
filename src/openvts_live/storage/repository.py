"""Atomic local asset repository for OpenVTS-Live."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import tempfile
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    DEFAULT_SHORT_TERM_MAX_KB,
    SHORT_TERM_SIZE_OPTIONS_KB,
    CharacterPreset,
    LongTermVaultMeta,
    RolePersona,
    VoicePack,
    VoiceTrackSourceType,
    VTSModelProfile,
    normalize_vault_key,
    suggest_unique_vault_name,
)
from openvts_live.models.config import AppConfig, rebase_default_config_paths
from openvts_live.storage.voicemixer_catalog import (
    BUILTIN_VOICE_IDS,
    BUILTIN_VOICE_PACKS,
    resolve_legacy_voice_id,
)

logger = get_logger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VOICEPACK_MANIFEST_NAME = "manifest.json"
MAX_IMPORT_FILE_BYTES = 10 * 1024 * 1024


class VaultAlreadyExistsError(FileExistsError):
    """Raised when attempting to create a long-term vault that already exists."""

    def __init__(
        self,
        existing_filename: str,
        suggested_name: str,
        *,
        vault_key: str | None = None,
    ) -> None:
        self.existing_filename = existing_filename
        self.suggested_name = suggested_name
        self.vault_key = vault_key or existing_filename.removesuffix(".db")
        super().__init__(
            f"已存在同名长期记忆库「{existing_filename}」，已阻止覆盖；"
            f"建议改用「{suggested_name}.db」或直接挂载已有库。"
        )


class BuiltinAssetError(ValueError):
    """Raised when attempting to mutate or delete an immutable built-in asset."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_asset_id(asset_id: str, kind: str) -> str:
    cleaned = asset_id.strip()
    if not cleaned or ".." in cleaned or not _SAFE_ID_RE.match(cleaned):
        raise ValueError(f"非法的 {kind} ID：{asset_id!r}")
    return cleaned


def _atomic_write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text atomically via a same-directory temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    """Write binary payload atomically via same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


def _ensure_import_file_size(source: Path) -> None:
    """Reject oversized import files before reading them into memory."""
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise ValueError(f"无法读取导入文件：{exc}") from exc
    if size > MAX_IMPORT_FILE_BYTES:
        raise ValueError(
            f"导入文件过大（{size} 字节，超过上限 {MAX_IMPORT_FILE_BYTES} 字节）。"
        )


def _read_zip_member_text(zf: zipfile.ZipFile, member_name: str) -> str:
    """Read a UTF-8 zip member with a bounded uncompressed-size cap."""
    info = zf.getinfo(member_name)
    if info.file_size > MAX_IMPORT_FILE_BYTES:
        raise ValueError(
            f"压缩包内文件过大（{info.file_size} 字节，超过上限 {MAX_IMPORT_FILE_BYTES} 字节）。"
        )
    with zf.open(member_name) as handle:
        raw = handle.read(MAX_IMPORT_FILE_BYTES + 1)
    if len(raw) > MAX_IMPORT_FILE_BYTES:
        raise ValueError(
            f"压缩包内文件过大（超过上限 {MAX_IMPORT_FILE_BYTES} 字节）。"
        )
    return raw.decode("utf-8")


def _next_available_id(base: str, taken: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in taken:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _unique_copy_name(base: str, existing_names: list[str]) -> str:
    taken = {name.strip().lower() for name in existing_names if name.strip()}
    candidate = f"{base}（副本）"
    suffix = 2
    while candidate.lower() in taken:
        candidate = f"{base}（副本{suffix}）"
        suffix += 1
    return candidate


def _normalize_fact_entries(raw_facts: Any) -> list[dict[str, Any]]:
    from openvts_live.memory.categories import normalize_memory_category

    if raw_facts is None:
        return []
    if not isinstance(raw_facts, list):
        raise ValueError("记忆库事实列表格式无效。")
    facts: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_facts, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx} 条记忆格式无效。")
        content = str(item.get("content", "")).strip()
        if not content:
            raise ValueError(f"第 {idx} 条记忆内容不能为空。")
        try:
            category = normalize_memory_category(str(item.get("category", "fact")))
        except ValueError as exc:
            raise ValueError(f"第 {idx} 条记忆维度无效：{exc}") from exc
        importance = item.get("importance", 3)
        if isinstance(importance, bool) or not isinstance(importance, int):
            raise ValueError(f"第 {idx} 条记忆重要度应为 1-5 的整数。")
        if not 1 <= importance <= 5:
            raise ValueError(f"第 {idx} 条记忆重要度应为 1-5 的整数。")
        source_note = item.get("source_note", "")
        if not isinstance(source_note, str):
            raise ValueError(f"第 {idx} 条记忆来源备注应为文本。")
        facts.append(
            {
                "content": content,
                "category": category,
                "importance": importance,
                "source_note": source_note.strip(),
            }
        )
    return facts


def _normalize_viewer_entries(raw_viewers: Any) -> list[dict[str, Any]]:
    if raw_viewers is None:
        return []
    if not isinstance(raw_viewers, list):
        raise ValueError("观众档案列表格式无效。")
    viewers: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_viewers, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx} 位观众档案格式无效。")
        platform = str(item.get("platform", "")).strip()
        user_id = str(item.get("user_id", "")).strip()
        if not platform or not user_id:
            raise ValueError(f"第 {idx} 位观众档案缺少平台或观众 ID。")
        interaction_count = item.get("interaction_count", 0)
        if isinstance(interaction_count, bool) or not isinstance(interaction_count, int):
            raise ValueError(f"第 {idx} 位观众互动次数应为非负整数。")
        if interaction_count < 0:
            raise ValueError(f"第 {idx} 位观众互动次数应为非负整数。")
        gift_tags = item.get("gift_tags", [])
        preferences = item.get("preferences", [])
        if not isinstance(gift_tags, list) or not all(isinstance(tag, str) for tag in gift_tags):
            raise ValueError(f"第 {idx} 位观众礼物标签格式无效。")
        if not isinstance(preferences, list) or not all(
            isinstance(pref, str) for pref in preferences
        ):
            raise ValueError(f"第 {idx} 位观众偏好列表格式无效。")
        viewers.append(
            {
                "platform": platform,
                "user_id": user_id,
                "nickname": str(item.get("nickname", "")).strip(),
                "interaction_count": interaction_count,
                "gift_tags": [str(tag) for tag in gift_tags],
                "preferences": [str(pref) for pref in preferences],
                "notes": str(item.get("notes", "")).strip(),
            }
        )
    return viewers


def _normalize_vault_payload(
    raw: Any,
    *,
    fallback_name: str | None = None,
    require_header: bool = True,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("记忆库文件格式无效。")
    if require_header:
        if raw.get("schema_version") != 1 or raw.get("kind") != "openvts_vault":
            raise ValueError("记忆库文件缺少有效的 schema_version/kind 标识。")
    else:
        if raw.get("schema_version") not in (None, 1):
            raise ValueError("记忆库数据版本不受支持。")
        if raw.get("kind") not in (None, "openvts_vault"):
            raise ValueError("记忆库数据类型不受支持。")
    raw_name = raw.get("name", fallback_name)
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("记忆库名称不能为空。")
    key = normalize_vault_key(raw_name)
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ValueError("记忆库用途说明应为文本。")
    payload: dict[str, Any] = {
        "name": key,
        "description": description.strip(),
        "facts": _normalize_fact_entries(raw.get("facts")),
        "viewers": _normalize_viewer_entries(raw.get("viewers")),
    }
    if require_header:
        payload = {
            "schema_version": 1,
            "kind": "openvts_vault",
            **payload,
        }
    return payload


def _init_vault_schema(
    conn: sqlite3.Connection,
    description: str = "",
    *,
    is_builtin: bool = False,
) -> None:
    """Create viewer profile, long-term memory, and FTS5 sync schema on a SQLite DB."""
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS _vault_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS viewer_profiles (
            platform TEXT NOT NULL,
            user_id TEXT NOT NULL,
            nickname TEXT NOT NULL DEFAULT '',
            interaction_count INTEGER NOT NULL DEFAULT 0,
            gift_tags TEXT NOT NULL DEFAULT '[]',
            preferences TEXT NOT NULL DEFAULT '[]',
            notes TEXT NOT NULL DEFAULT '',
            last_seen TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (platform, user_id)
        );

        CREATE TABLE IF NOT EXISTS long_term_memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'fact',
            importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
            source_note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            last_accessed TEXT NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            category,
            content='long_term_memories',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS long_term_memories_ai
        AFTER INSERT ON long_term_memories BEGIN
            INSERT INTO memories_fts(rowid, content, category)
            VALUES (new.id, new.content, new.category);
        END;

        CREATE TRIGGER IF NOT EXISTS long_term_memories_ad
        AFTER DELETE ON long_term_memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, category)
            VALUES ('delete', old.id, old.content, old.category);
        END;

        CREATE TRIGGER IF NOT EXISTS long_term_memories_au
        AFTER UPDATE ON long_term_memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, category)
            VALUES ('delete', old.id, old.content, old.category);
            INSERT INTO memories_fts(rowid, content, category)
            VALUES (new.id, new.content, new.category);
        END;
        """
    )
    _ensure_vault_source_note_column(conn)
    if description:
        conn.execute(
            "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('description', ?)",
            (description,),
        )
    if is_builtin:
        conn.execute(
            "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('is_builtin', '1')"
        )
    conn.commit()


def _ensure_vault_source_note_column(conn: sqlite3.Connection) -> None:
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(long_term_memories)").fetchall()
    }
    if "source_note" not in columns:
        conn.execute(
            "ALTER TABLE long_term_memories "
            "ADD COLUMN source_note TEXT NOT NULL DEFAULT ''"
        )


def _sanitize_voice_pack_for_transfer(
    pack: VoicePack,
    *,
    force_custom: bool = False,
    include_assets: bool = False,
) -> VoicePack:
    """Return a copy of ``pack`` stripped of host absolute paths.

    When ``include_assets=True`` (portable full export), preserves relative
    ``managed_media`` metadata and sanitized ``frozen_profiles`` so originals,
    effective WAVs, and confirmed features travel with the preset.
    When ``include_assets=False`` (config-only), strips those references too.
    """
    from openvts_live.storage.voice_assets import (
        sanitize_frozen_profile_meta,
        sanitize_icl_anchor_meta,
        sanitize_managed_media_entry,
    )

    sanitized_tracks = []
    for track in pack.tracks:
        track_updates: dict[str, Any] = {
            "file_paths": [],
            "original_file_paths": [],
        }
        if include_assets:
            cleaned_media = []
            for entry in track.managed_media or ():
                if isinstance(entry, dict):
                    with contextlib.suppress(ValueError):
                        cleaned_media.append(sanitize_managed_media_entry(entry))
            track_updates["managed_media"] = cleaned_media
        else:
            track_updates["managed_media"] = []
        sanitized_tracks.append(track.model_copy(update=track_updates))

    updates: dict[str, Any] = {"tracks": sanitized_tracks}
    if include_assets:
        from openvts_live.storage.voice_vectors import sanitize_engine_vector_profiles

        updates["frozen_profiles"] = {
            str(k): sanitize_frozen_profile_meta(v)
            for k, v in (pack.frozen_profiles or {}).items()
            if isinstance(v, dict)
        }
        updates["engine_vector_profiles"] = sanitize_engine_vector_profiles(
            getattr(pack, "engine_vector_profiles", None)
        )
        updates["icl_anchor"] = sanitize_icl_anchor_meta(getattr(pack, "icl_anchor", None))
    else:
        updates["frozen_profiles"] = {}
        updates["engine_vector_profiles"] = {}
        updates["icl_anchor"] = None
    if force_custom:
        updates["is_builtin"] = False
    return pack.model_copy(update=updates)


def _entry_slot_index(entry: dict[str, Any], fallback: int) -> int:
    raw_slot = entry.get("slot_index")
    if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) and raw_slot >= 0:
        return int(raw_slot)
    return int(fallback)


def _index_bundle_media_entries(
    bundle_dir: Path | None,
    managed_media: Sequence[Any],
    *,
    strict_effective: bool,
    use_stat_cache: bool = False,
) -> tuple[dict[int, tuple[dict[str, Any], Path]], dict[int, tuple[dict[str, Any], Path]], bool]:
    """Return ``(orig_by_slot, eff_by_slot, had_invalid_effective)``."""
    from openvts_live.storage.voice_assets import (
        verify_bundle_media,
        verify_effective_denoised_media,
    )

    orig_by_slot: dict[int, tuple[dict[str, Any], Path]] = {}
    eff_by_slot: dict[int, tuple[dict[str, Any], Path]] = {}
    had_invalid_effective = False
    if bundle_dir is None:
        return orig_by_slot, eff_by_slot, had_invalid_effective
    next_orig = 0
    next_eff = 0
    for raw_entry in managed_media or ():
        if not isinstance(raw_entry, dict):
            continue
        entry = dict(raw_entry)
        role = str(entry.get("role") or "effective").strip().lower()
        if role == "original":
            verified = verify_bundle_media(bundle_dir, entry, use_stat_cache=use_stat_cache)
            if verified is None:
                next_orig += 1
                continue
            slot = _entry_slot_index(entry, next_orig)
            next_orig = max(next_orig + 1, slot + 1)
            entry["slot_index"] = slot
            orig_by_slot[slot] = (entry, verified)
        else:
            verified = (
                verify_effective_denoised_media(bundle_dir, entry, use_stat_cache=use_stat_cache)
                if strict_effective
                else verify_bundle_media(bundle_dir, entry, use_stat_cache=use_stat_cache)
            )
            if verified is None:
                had_invalid_effective = True
                next_eff += 1
                continue
            slot = _entry_slot_index(entry, next_eff)
            next_eff = max(next_eff + 1, slot + 1)
            entry["slot_index"] = slot
            eff_by_slot[slot] = (entry, verified)
    return orig_by_slot, eff_by_slot, had_invalid_effective


def _is_under_reference_cache(path: Path, data_dir: Path) -> bool:
    try:
        cache_root = (data_dir / "cache" / "reference_denoise").resolve()
        resolved = path.resolve()
        return resolved == cache_root or cache_root in resolved.parents
    except OSError:
        return False


class AssetRepository:
    """Local filesystem repository managing Personas, Voices, Vaults, Presets, and Config."""

    def __init__(self, base_dir: str | Path = "data") -> None:
        import threading

        self.base_dir = Path(base_dir)
        self.config_path = self.base_dir / "config.yaml"
        self.presets_path = self.base_dir / "presets.json"
        self.personas_dir = self.base_dir / "personas"
        self.voices_dir = self.base_dir / "voices"
        self.vaults_dir = self.base_dir / "vaults"
        self.short_term_dir = self.base_dir / "short_term"
        self._voice_locks_guard = threading.Lock()
        self._voice_locks: dict[str, threading.RLock] = {}
        self._ensure_layout()

    def _voice_lock(self, voice_id: str) -> Any:
        """Return a reentrant per-voice lock protecting bundle RMW and GC."""
        import threading

        key = str(voice_id or "").strip()
        with self._voice_locks_guard:
            lock = self._voice_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._voice_locks[key] = lock
            return lock

    def tts_engine_hooks(self) -> dict[str, Any]:
        """Return all repo-bound anchor/vector resolver & saver hooks for TTS engines."""
        cv3_resolver, cv3_saver = self.make_engine_vector_hooks("cosyvoice3_prompt")
        anc_resolver, anc_saver = self.make_anchor_vector_hooks("cosyvoice3_anchor_prompt")
        moss_resolver, moss_saver = self.make_anchor_vector_hooks("moss_nano_prompt_codes")
        ov2_resolver, ov2_saver = self.make_engine_vector_hooks("openvoice_v2")
        gpt_ge_resolver, gpt_ge_saver = self.make_engine_vector_hooks("gpt_sovits_v2pp_ge")
        return {
            "icl_anchor_resolver": self.resolve_icl_anchor_path,
            "vector_resolver": cv3_resolver,
            "vector_saver": cv3_saver,
            "anchor_vector_resolver": anc_resolver,
            "anchor_vector_saver": anc_saver,
            "ov2_vector_resolver": ov2_resolver,
            "ov2_vector_saver": ov2_saver,
            "moss_codes_resolver": moss_resolver,
            "moss_codes_saver": moss_saver,
            "gpt_ge_resolver": gpt_ge_resolver,
            "gpt_ge_saver": gpt_ge_saver,
        }

    def _ensure_layout(self) -> None:
        for directory in (
            self.base_dir,
            self.personas_dir,
            self.voices_dir,
            self.vaults_dir,
            self.short_term_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def voice_bundle_dir(self, voice_id: str) -> Path:
        """Return the self-contained directory ``voices/<voice_id>/`` for one voice pack."""
        from openvts_live.storage.voice_assets import voice_bundle_dir

        safe_id = _validate_asset_id(voice_id, "voice")
        return voice_bundle_dir(self.voices_dir, safe_id)

    def _project_bundle_features_to_runtime(
        self, pack: VoicePack, *, use_stat_cache: bool = False
    ) -> None:
        """Ensure confirmed features stored inside ``voices/<id>/features/`` are readable.

        Restores any missing projection under ``voices/_features/`` so the TTS
        engine finds the frozen feature even if the global directory
        was cleared or does not exist on a fresh machine.
        """
        if not pack.frozen_profiles:
            return
        from openvts_live.storage.voice_assets import copy_or_hardlink_file
        from openvts_live.tts.voice_features import (
            FrozenFeatureError,
            frozen_feature_path,
            load_and_verify_frozen_feature,
        )

        try:
            bundle_feat_dir = self.voice_bundle_dir(pack.id) / "features"
        except ValueError:
            return
        if not bundle_feat_dir.is_dir():
            return
        runtime_feat_dir = self.frozen_features_dir()
        feat_cache = getattr(self, "_verified_feature_stat_cache", None)
        if feat_cache is None:
            feat_cache = {}
            self._verified_feature_stat_cache = feat_cache
        for meta in pack.frozen_profiles.values():
            if not isinstance(meta, dict):
                continue
            fid = str(meta.get("feature_id") or "").strip().lower()
            if not fid:
                continue
            try:
                src = frozen_feature_path(bundle_feat_dir, fid)
                dst = frozen_feature_path(runtime_feat_dir, fid)
            except FrozenFeatureError:
                continue
            if not src.is_file() or src.is_symlink():
                continue
            if dst.is_file() and not dst.is_symlink():
                if use_stat_cache:
                    try:
                        dst_st = dst.stat()
                        dst_key = (
                            fid,
                            int(dst_st.st_size),
                            int(dst_st.st_mtime_ns),
                            int(getattr(dst_st, "st_dev", 0)),
                            int(getattr(dst_st, "st_ino", 0)),
                        )
                        if feat_cache.get(dst_key) is True:
                            continue
                    except OSError:
                        pass
                try:
                    load_and_verify_frozen_feature(dst)
                    if use_stat_cache:
                        with contextlib.suppress(OSError):
                            dst_st = dst.stat()
                            feat_cache[
                                (
                                    fid,
                                    int(dst_st.st_size),
                                    int(dst_st.st_mtime_ns),
                                    int(getattr(dst_st, "st_dev", 0)),
                                    int(getattr(dst_st, "st_ino", 0)),
                                )
                            ] = True
                    continue
                except FrozenFeatureError:
                    pass
            try:
                load_and_verify_frozen_feature(src)
                copy_or_hardlink_file(src, dst)
            except (FrozenFeatureError, OSError):
                continue

    def resolve_voice_pack_references(
        self, pack: VoicePack, *, strict_verify: bool = True
    ) -> VoicePack:
        """Resolve voice pack track paths, preferring self-contained bundle media."""
        return self._resolve_voice_pack_references(pack, use_stat_cache=not strict_verify)

    def _resolve_voice_pack_references(
        self, pack: VoicePack, *, use_stat_cache: bool = False
    ) -> VoicePack:
        self._project_bundle_features_to_runtime(pack, use_stat_cache=use_stat_cache)
        if not any(track.source_type == VoiceTrackSourceType.FILES for track in pack.tracks):
            return pack
        from openvts_live.tts import reference_import

        try:
            bundle_dir = self.voice_bundle_dir(pack.id)
        except ValueError:
            bundle_dir = None
        cache_dir = reference_import.reference_cache_dir(self.base_dir)
        changed = False
        resolved_tracks = []
        for track in pack.tracks:
            if track.source_type != VoiceTrackSourceType.FILES:
                resolved_tracks.append(track)
                continue
            denoise_on = bool(getattr(track, "denoise", True))
            orig_by_slot, eff_by_slot, had_invalid_eff = _index_bundle_media_entries(
                bundle_dir,
                track.managed_media or (),
                strict_effective=denoise_on,
                use_stat_cache=use_stat_cache,
            )
            if orig_by_slot or eff_by_slot:
                all_slots = sorted(set(orig_by_slot) | set(eff_by_slot))
                missing_indices = [
                    s for s in all_slots if s not in orig_by_slot and s in eff_by_slot
                ]
                if denoise_on:
                    eff_strs = [str(eff_by_slot[s][1]) for s in sorted(eff_by_slot)]
                else:
                    eff_strs = [str(orig_by_slot[s][1]) for s in sorted(orig_by_slot)]
                if orig_by_slot and missing_indices:
                    orig_list = [
                        str(orig_by_slot[s][1]) if s in orig_by_slot else ""
                        for s in all_slots
                    ]
                elif orig_by_slot:
                    orig_list = [str(orig_by_slot[s][1]) for s in sorted(orig_by_slot)]
                else:
                    orig_list = list(track.original_file_paths or track.file_paths)
                partial_missing = bool(orig_by_slot and missing_indices)
                legacy_missing = bool(track.original_missing_legacy) or (
                    not orig_by_slot and bool(eff_by_slot)
                )
                updates: dict[str, Any] = {}
                if eff_strs != list(track.file_paths):
                    updates["file_paths"] = eff_strs
                if orig_list != list(track.original_file_paths):
                    updates["original_file_paths"] = orig_list
                if partial_missing != bool(getattr(track, "partial_original_missing", False)):
                    updates["partial_original_missing"] = partial_missing
                if missing_indices != list(getattr(track, "missing_original_indices", ())):
                    updates["missing_original_indices"] = missing_indices
                if legacy_missing != bool(getattr(track, "original_missing_legacy", False)):
                    updates["original_missing_legacy"] = legacy_missing
                if updates:
                    changed = True
                    resolved_tracks.append(track.model_copy(update=updates))
                else:
                    resolved_tracks.append(track)
                continue
            if track.managed_media and had_invalid_eff and denoise_on:
                if list(track.file_paths):
                    changed = True
                    resolved_tracks.append(track.model_copy(update={"file_paths": []}))
                else:
                    resolved_tracks.append(track)
                continue
            # Fallback only for legacy/unsaved tracks without managed bundle media yet.
            if not track.managed_media:
                try:
                    single = pack.model_copy(update={"tracks": [track]})
                    resolved_single = reference_import.resolve_voice_pack_paths(single, cache_dir)
                    new_track = resolved_single.tracks[0]
                    if new_track != track:
                        changed = True
                    resolved_tracks.append(new_track)
                    continue
                except Exception:
                    logger.debug("Voice reference cache resolution skipped", exc_info=True)
            resolved_tracks.append(track)
        return pack.model_copy(update={"tracks": resolved_tracks}) if changed else pack

    # ------------------------------------------------------------------
    # AppConfig
    # ------------------------------------------------------------------
    def load_config(self) -> AppConfig:
        if not self.config_path.exists():
            config = AppConfig(data_dir=str(self.base_dir))
        else:
            config = AppConfig.load_yaml(self.config_path)
        return rebase_default_config_paths(config, self.base_dir)

    def save_config(self, config: AppConfig) -> Path:
        payload = config.model_dump(mode="json")
        rendered = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
        return _atomic_write_text(self.config_path, rendered)

    # ------------------------------------------------------------------
    # RolePersona CRUD + .role.yaml import/export
    # ------------------------------------------------------------------
    def _persona_path(self, persona_id: str) -> Path:
        safe_id = _validate_asset_id(persona_id, "persona")
        return self.personas_dir / f"{safe_id}.yaml"

    def list_personas(self) -> list[RolePersona]:
        self._ensure_layout()
        personas: list[RolePersona] = []
        for file_path in sorted(self.personas_dir.glob("*.yaml")):
            try:
                raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    personas.append(RolePersona.model_validate(raw))
            except Exception as exc:
                logger.warning("Skipping invalid persona file %s: %s", file_path, exc)
        personas.sort(key=lambda item: (item.name.lower(), item.id))
        return personas

    def get_persona(self, persona_id: str) -> RolePersona | None:
        path = self._persona_path(persona_id)
        if not path.exists():
            return None
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return RolePersona.model_validate(raw)

    def save_persona(self, persona: RolePersona) -> Path:
        existing = self.get_persona(persona.id)
        if existing is not None and existing.is_builtin and not persona.is_builtin:
            raise BuiltinAssetError(
                f"内置人设「{existing.name}」保存时必须保留内置标记。"
            )
        path = self._persona_path(persona.id)
        rendered = yaml.safe_dump(
            persona.model_dump(mode="json"),
            allow_unicode=True,
            sort_keys=False,
        )
        return _atomic_write_text(path, rendered)

    def delete_persona(self, persona_id: str) -> bool:
        existing = self.get_persona(persona_id)
        if existing is not None and existing.is_builtin:
            raise BuiltinAssetError(f"内置人设「{existing.name}」为只读，无法删除。")
        path = self._persona_path(persona_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def export_persona_yaml(self, persona_id: str, dest_path: str | Path) -> Path:
        persona = self.get_persona(persona_id)
        if persona is None:
            raise FileNotFoundError(f"找不到人设：{persona_id}")
        exported = persona.model_copy(update={"is_builtin": False})
        target = Path(dest_path)
        rendered = yaml.safe_dump(
            exported.model_dump(mode="json"),
            allow_unicode=True,
            sort_keys=False,
        )
        return _atomic_write_text(target, rendered)

    def parse_persona_yaml(self, src_path: str | Path) -> RolePersona:
        source = Path(src_path)
        _ensure_import_file_size(source)
        try:
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("YAML 顶层必须是对象。")
            persona = RolePersona.model_validate(raw)
            _validate_asset_id(persona.id, "persona")
            return persona
        except Exception as exc:
            raise ValueError(f"人设文件格式无效：{exc}") from exc

    def import_persona_yaml(self, src_path: str | Path, *, overwrite: bool = False) -> RolePersona:
        persona = self.parse_persona_yaml(src_path).model_copy(update={"is_builtin": False})
        existing = self.get_persona(persona.id)
        if (existing is not None and not overwrite) or (
            existing is not None and existing.is_builtin
        ):
            existing_ids = {item.id for item in self.list_personas()}
            candidate = _next_available_id(persona.id, existing_ids)
            persona = persona.model_copy(update={"id": candidate})
        self.save_persona(persona)
        return persona

    def copy_persona(self, persona_id: str, new_name: str) -> RolePersona:
        original = self.get_persona(persona_id)
        if original is None:
            raise FileNotFoundError(f"找不到人设：{persona_id}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("人设名称不能为空。")
        existing_names = [item.name for item in self.list_personas()]
        if any(name.strip().lower() == cleaned.lower() for name in existing_names):
            raise ValueError(f"已存在同名人设「{cleaned}」，请换一个名字避免混淆。")
        copied = RolePersona.model_validate(
            {
                **original.model_dump(mode="json"),
                "id": self.generate_id("persona"),
                "name": cleaned,
                "is_builtin": False,
            }
        )
        self.save_persona(copied)
        return copied

    # ------------------------------------------------------------------
    # VoicePack CRUD + .voicepack export/import (no raw audio included)
    # ------------------------------------------------------------------
    def _voice_path(self, voice_id: str) -> Path:
        safe_id = _validate_asset_id(voice_id, "voice")
        return self.voices_dir / f"{safe_id}.json"

    def list_voice_pack_summaries(self) -> list[VoicePack]:
        """Load voice pack metadata from JSON only (zero media SHA-256 or NPZ loading)."""
        self._ensure_layout()
        builtin_overrides: dict[str, VoicePack] = {}
        persisted_builtins: list[VoicePack] = []
        custom: list[VoicePack] = []
        for file_path in sorted(self.voices_dir.glob("*.json")):
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                pack = VoicePack.model_validate(raw)
                # Gracefully migrate legacy Kokoro built-in voice IDs on load.
                migrated_tracks = [
                    track.model_copy(
                        update={"voice_id": resolve_legacy_voice_id(track.voice_id)}
                    )
                    if track.source_type == "builtin" and track.voice_id
                    else track
                    for track in pack.tracks
                ]
                pack = pack.model_copy(update={"tracks": migrated_tracks})
                if pack.id in BUILTIN_VOICE_IDS:
                    if pack.is_builtin:
                        builtin_overrides[pack.id] = pack.model_copy(deep=True)
                    continue
                if pack.is_builtin:
                    persisted_builtins.append(pack.model_copy(deep=True))
                else:
                    custom.append(pack)
            except Exception as exc:
                logger.warning("Skipping invalid voice pack file %s: %s", file_path, exc)
        persisted_builtins.sort(key=lambda item: (item.name.lower(), item.id))
        custom.sort(key=lambda item: (item.name.lower(), item.id))
        builtins = [
            builtin_overrides.get(pack.id, pack).model_copy(deep=True)
            for pack in BUILTIN_VOICE_PACKS
        ]
        return builtins + persisted_builtins + custom

    def list_voice_packs(self, *, strict_verify: bool = False) -> list[VoicePack]:
        packs = self.list_voice_pack_summaries()
        return [
            self._resolve_voice_pack_references(pack, use_stat_cache=not strict_verify)
            for pack in packs
        ]

    def get_voice_pack(self, voice_id: str) -> VoicePack | None:
        path = self._voice_path(voice_id)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            pack = VoicePack.model_validate(raw)
            migrated_tracks = [
                track.model_copy(
                    update={"voice_id": resolve_legacy_voice_id(track.voice_id)}
                )
                if track.source_type == "builtin" and track.voice_id
                else track
                for track in pack.tracks
            ]
            pack = pack.model_copy(update={"tracks": migrated_tracks})
            if voice_id not in BUILTIN_VOICE_IDS or pack.is_builtin:
                return self._resolve_voice_pack_references(pack)
        for builtin in BUILTIN_VOICE_PACKS:
            if builtin.id == voice_id:
                return self._resolve_voice_pack_references(builtin.model_copy(deep=True))
        return None

    def _materialize_voice_bundle(
        self,
        pack: VoicePack,
        *,
        strict_media: bool = False,
        read_only: bool = False,
        _rollback_out: list[Any] | None = None,
    ) -> tuple[VoicePack, list[str]]:
        """Persist raw originals, per-track effective WAVs, and features into ``voices/<id>/``."""
        from openvts_live.storage.voice_assets import (
            VOICE_BUNDLE_SUBDIRS,
            copy_or_hardlink_file,
            file_sha256,
            gc_orphan_bundle_files,
            is_valid_effective_wav,
            safe_basename,
            store_bundle_media_atomic,
            verify_bundle_media,
        )
        from openvts_live.tts import reference_import
        from openvts_live.tts.voice_features import (
            FrozenFeatureError,
            frozen_feature_path,
            load_and_verify_frozen_feature,
        )

        has_files = any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
        has_frozen = bool(pack.frozen_profiles)
        has_vectors = bool(getattr(pack, "engine_vector_profiles", None))
        has_anchor = bool(getattr(pack, "icl_anchor", None))
        if not has_files and not has_frozen and not has_vectors and not has_anchor:
            return pack, []

        bundle_dir = self.voice_bundle_dir(pack.id)
        cache_dir = reference_import.reference_cache_dir(self.base_dir)
        runtime_feat_dir = self.frozen_features_dir()
        warnings: list[str] = []
        fatal_errors: list[str] = []

        def _norm_key(p: Path) -> str:
            return os.path.normcase(os.path.abspath(str(p)))

        preexisting_files: set[str] = set()
        preexisting_dirs: set[str] = set()
        if bundle_dir.exists() and not bundle_dir.is_symlink() and bundle_dir.is_dir():
            preexisting_dirs.add(_norm_key(bundle_dir))
            for root, dirs, files in os.walk(bundle_dir):
                root_p = Path(root)
                for dname in dirs:
                    preexisting_dirs.add(_norm_key(root_p / dname))
                for fname in files:
                    preexisting_files.add(_norm_key(root_p / fname))
        if (
            runtime_feat_dir.exists()
            and not runtime_feat_dir.is_symlink()
            and runtime_feat_dir.is_dir()
        ):
            preexisting_dirs.add(_norm_key(runtime_feat_dir))
            for fp in runtime_feat_dir.iterdir():
                if fp.is_file() and not fp.is_symlink():
                    preexisting_files.add(_norm_key(fp))

        newly_written: list[Path] = []
        newly_written_keys: set[str] = set()
        ref_rels: set[str] = set()
        ref_fids: set[str] = set()
        new_tracks = []

        def _record_created_file(path: Path) -> None:
            key = _norm_key(path)
            if key not in preexisting_files and key not in newly_written_keys:
                newly_written_keys.add(key)
                newly_written.append(path)

        def _rollback_new_files() -> None:
            for created in reversed(newly_written):
                if _norm_key(created) in preexisting_files:
                    continue
                with contextlib.suppress(OSError):
                    created.unlink(missing_ok=True)
            if bundle_dir.is_dir() and not bundle_dir.is_symlink():
                for sub in VOICE_BUNDLE_SUBDIRS:
                    sub_dir = bundle_dir / sub
                    if _norm_key(sub_dir) not in preexisting_dirs and sub_dir.is_dir():
                        with contextlib.suppress(OSError):
                            sub_dir.rmdir()
                if _norm_key(bundle_dir) not in preexisting_dirs:
                    with contextlib.suppress(OSError):
                        bundle_dir.rmdir()

        try:
            for track in pack.tracks:
                if track.source_type != VoiceTrackSourceType.FILES:
                    new_tracks.append(track)
                    continue

                denoise_on = bool(getattr(track, "denoise", True))
                # Index existing verified entries already stored inside this bundle by slot.
                orig_by_slot, existing_eff_by_slot, _had_invalid_eff = _index_bundle_media_entries(
                    bundle_dir,
                    track.managed_media or (),
                    strict_effective=True,
                )

                raw_orig_sources = list(track.original_file_paths or track.file_paths)
                raw_eff_sources = list(track.file_paths or ())
                slot_count = max(
                    len(raw_orig_sources),
                    len(raw_eff_sources) if denoise_on else 0,
                    max(orig_by_slot.keys(), default=-1) + 1,
                    max(existing_eff_by_slot.keys(), default=-1) + 1,
                )

                # Materialize any missing original source files per slot index
                # (never shift indices and never disguise cache WAV as original).
                for idx in range(len(raw_orig_sources)):
                    if idx in orig_by_slot:
                        continue
                    raw_src = raw_orig_sources[idx]
                    if not raw_src:
                        continue
                    src_path = Path(raw_src)
                    if not src_path.is_file():
                        warnings.append(
                            f"原始参考文件缺失（槽位 {idx + 1}）：{safe_basename(raw_src)}"
                        )
                        continue
                    if _is_under_reference_cache(src_path, self.base_dir):
                        # Only processed cache WAV exists -> store as effective only!
                        if not is_valid_effective_wav(src_path):
                            warnings.append(
                                f"缓存参考音频格式无效（槽位 {idx + 1}）：{safe_basename(raw_src)}"
                            )
                            continue
                        try:
                            eff_entry, eff_dest = store_bundle_media_atomic(
                                bundle_dir,
                                src_path,
                                role="effective",
                                source_name=src_path.name,
                                denoise_applied=True,
                                slot_index=idx,
                            )
                            _record_created_file(eff_dest)
                            existing_eff_by_slot[idx] = (eff_entry, eff_dest)
                        except (OSError, ValueError) as exc:
                            msg = f"保留已处理参考音频失败（槽位 {idx + 1}）：{exc}"
                            warnings.append(msg)
                            fatal_errors.append(msg)
                        continue
                    try:
                        orig_entry, orig_dest = store_bundle_media_atomic(
                            bundle_dir,
                            src_path,
                            role="original",
                            source_name=src_path.name,
                            denoise_applied=False,
                            slot_index=idx,
                        )
                        _record_created_file(orig_dest)
                        orig_by_slot[idx] = (orig_entry, orig_dest)
                    except (OSError, ValueError) as exc:
                        msg = f"保存原始参考音频失败（槽位 {idx + 1}）：{exc}"
                        warnings.append(msg)
                        fatal_errors.append(msg)

                # Materialize per-track effective reference WAVs aligned by slot index.
                eff_by_slot: dict[int, tuple[dict[str, Any], Path]] = {}
                if denoise_on:
                    existing_eff_by_sha = {
                        str(e.get("sha256") or ""): (e, p)
                        for e, p in existing_eff_by_slot.values()
                        if e.get("sha256")
                    }
                    for idx in range(slot_count):
                        orig_pair = orig_by_slot.get(idx)
                        src_sha = str(orig_pair[0]["sha256"]) if orig_pair is not None else ""
                        raw_eff = raw_eff_sources[idx] if idx < len(raw_eff_sources) else ""
                        raw_orig_str = raw_orig_sources[idx] if idx < len(raw_orig_sources) else ""

                        # Prefer existing verified effective entry at the same slot first
                        # when no replacement path was provided.
                        if not raw_eff:
                            if idx in existing_eff_by_slot:
                                eff_by_slot[idx] = existing_eff_by_slot[idx]
                            continue

                        eff_path = Path(raw_eff)
                        if not eff_path.is_file():
                            if idx in existing_eff_by_slot:
                                eff_by_slot[idx] = existing_eff_by_slot[idx]
                            continue
                        try:
                            eff_sha = file_sha256(eff_path)
                        except OSError as exc:
                            msg = f"读取有效参考音频失败（槽位 {idx + 1}）：{exc}"
                            warnings.append(msg)
                            fatal_errors.append(msg)
                            continue

                        # Reuse an existing verified denoised effective entry when exact bytes match
                        slot_existing = existing_eff_by_slot.get(idx)
                        if slot_existing is not None and slot_existing[0].get("sha256") == eff_sha:
                            reused_entry = dict(slot_existing[0])
                            reused_entry["slot_index"] = idx
                            if src_sha and not reused_entry.get("source_sha256"):
                                reused_entry["source_sha256"] = src_sha
                            eff_by_slot[idx] = (reused_entry, slot_existing[1])
                            continue
                        if eff_sha in existing_eff_by_sha:
                            matched_entry, matched_path = existing_eff_by_sha[eff_sha]
                            reused_entry = dict(matched_entry)
                            reused_entry["slot_index"] = idx
                            if src_sha and not reused_entry.get("source_sha256"):
                                reused_entry["source_sha256"] = src_sha
                            eff_by_slot[idx] = (reused_entry, matched_path)
                            continue

                        if not is_valid_effective_wav(eff_path):
                            warnings.append(
                                f"有效参考音频不是有效的 24kHz 单声道 PCM16 WAV（槽位 {idx + 1}）："
                                f"{safe_basename(raw_eff)}"
                            )
                            continue
                        distinct_from_missing_orig = (
                            orig_pair is None
                            and bool(raw_orig_str)
                            and str(raw_orig_str) != str(raw_eff)
                        )
                        is_denoised = (
                            _is_under_reference_cache(eff_path, self.base_dir)
                            or (bool(src_sha) and eff_sha != src_sha)
                            or distinct_from_missing_orig
                        )
                        if not is_denoised:
                            warnings.append(
                                f"有效参考音频尚未完成降噪处理（槽位 {idx + 1}）："
                                f"{safe_basename(raw_eff)}"
                            )
                            continue
                        try:
                            stored_eff, stored_eff_path = store_bundle_media_atomic(
                                bundle_dir,
                                eff_path,
                                role="effective",
                                source_name=eff_path.name,
                                denoise_applied=True,
                                source_sha256=src_sha,
                                slot_index=idx,
                            )
                            _record_created_file(stored_eff_path)
                            eff_by_slot[idx] = (stored_eff, stored_eff_path)
                        except (OSError, ValueError) as exc:
                            msg = f"保存有效参考音频失败（槽位 {idx + 1}）：{exc}"
                            warnings.append(msg)
                            fatal_errors.append(msg)

                    # Check cache for any original slot lacking a denoised effective entry.
                    for idx in sorted(orig_by_slot):
                        if idx in eff_by_slot:
                            continue
                        orig_entry, orig_p = orig_by_slot[idx]
                        src_sha = str(orig_entry.get("sha256") or "")
                        cached = reference_import.find_cached_output(
                            orig_p, cache_dir, source_hash=src_sha
                        )
                        if cached is not None and is_valid_effective_wav(cached):
                            with contextlib.suppress(OSError, ValueError):
                                stored_eff, stored_eff_path = store_bundle_media_atomic(
                                    bundle_dir,
                                    cached,
                                    role="effective",
                                    source_name=str(orig_entry.get("source_name") or cached.name),
                                    denoise_applied=True,
                                    source_sha256=src_sha,
                                    slot_index=idx,
                                )
                                _record_created_file(stored_eff_path)
                                eff_by_slot[idx] = (stored_eff, stored_eff_path)

                    # Keep verified existing effective entries at missing slots.
                    for idx, pair in existing_eff_by_slot.items():
                        if idx not in eff_by_slot and idx not in orig_by_slot:
                            eff_by_slot[idx] = pair

                orig_entries = [orig_by_slot[s][0] for s in sorted(orig_by_slot)]
                eff_entries = [eff_by_slot[s][0] for s in sorted(eff_by_slot)]
                combined_media = orig_entries + eff_entries
                for entry in combined_media:
                    rel = str(entry.get("rel_path") or "")
                    if rel:
                        ref_rels.add(rel)

                all_slots = sorted(
                    set(orig_by_slot)
                    | set(eff_by_slot)
                    | {
                        idx
                        for idx in range(len(raw_orig_sources))
                        if raw_orig_sources[idx]
                    }
                )
                missing_orig_indices = [
                    idx
                    for idx in all_slots
                    if idx not in orig_by_slot
                    and (
                        idx in eff_by_slot
                        or (idx < len(raw_orig_sources) and bool(raw_orig_sources[idx]))
                    )
                ]
                # Only mark slots missing when there is actually a surviving effective
                # entry or original path declaration that could not be materialized.
                has_any_orig = bool(orig_by_slot)
                has_any_eff = bool(eff_by_slot)
                if not has_any_orig and not has_any_eff:
                    # Nothing could be materialized from disk; preserve track unchanged
                    # so migrate_voice_pack_bundle reports migrated=False + warnings.
                    new_tracks.append(track)
                    continue
                legacy_missing = bool(track.original_missing_legacy) or (
                    not has_any_orig and has_any_eff
                )
                partial_missing = bool(has_any_orig and missing_orig_indices)

                if denoise_on:
                    eff_file_strs = [
                        str(p)
                        for s in sorted(eff_by_slot)
                        if (p := verify_bundle_media(bundle_dir, eff_by_slot[s][0])) is not None
                    ]
                else:
                    eff_file_strs = [
                        str(p)
                        for s in sorted(orig_by_slot)
                        if (p := verify_bundle_media(bundle_dir, orig_by_slot[s][0])) is not None
                    ]
                if has_any_orig and partial_missing:
                    orig_file_strs = [
                        str(orig_by_slot[s][1]) if s in orig_by_slot else ""
                        for s in all_slots
                    ]
                elif has_any_orig:
                    orig_file_strs = [str(orig_by_slot[s][1]) for s in sorted(orig_by_slot)]
                else:
                    orig_file_strs = list(track.original_file_paths)

                new_tracks.append(
                    track.model_copy(
                        update={
                            "managed_media": combined_media,
                            "original_missing_legacy": legacy_missing,
                            "partial_original_missing": partial_missing,
                            "missing_original_indices": missing_orig_indices,
                            "file_paths": eff_file_strs,
                            "original_file_paths": orig_file_strs,
                        }
                    )
                )

            if strict_media and fatal_errors:
                raise ValueError(
                    "声线音频未能完整入包（原索引与已有资产未改动）：" + "；".join(fatal_errors)
                )

            # Sync confirmed frozen features into voices/<id>/features/ (authoritative durable copy)
            bundle_feat_dir = bundle_dir / "features"
            for meta in (pack.frozen_profiles or {}).values():
                if not isinstance(meta, dict):
                    continue
                fid = str(meta.get("feature_id") or "").strip().lower()
                if not fid:
                    continue
                ref_fids.add(fid)
                try:
                    bundle_fp = frozen_feature_path(bundle_feat_dir, fid)
                    runtime_fp = frozen_feature_path(runtime_feat_dir, fid)
                except FrozenFeatureError:
                    continue
                if bundle_fp.is_file() and not bundle_fp.is_symlink():
                    with contextlib.suppress(FrozenFeatureError, OSError):
                        load_and_verify_frozen_feature(bundle_fp)
                        if not read_only and not runtime_fp.is_file():
                            copy_or_hardlink_file(bundle_fp, runtime_fp)
                            _record_created_file(runtime_fp)
                        continue
                if runtime_fp.is_file() and not runtime_fp.is_symlink():
                    with contextlib.suppress(FrozenFeatureError, OSError):
                        load_and_verify_frozen_feature(runtime_fp)
                        copy_or_hardlink_file(runtime_fp, bundle_fp)
                        _record_created_file(bundle_fp)
                        continue
                warnings.append(f"固定声线特征文件缺失：{fid}")

            # Keep active finalized ICL anchor relative path and frozen feature ID safe from GC,
            # and report missing/corrupt anchor WAVs explicitly (never silently lose them).
            clean_anchor = None
            raw_anchor = getattr(pack, "icl_anchor", None)
            if isinstance(raw_anchor, dict):
                from openvts_live.storage.voice_assets import (
                    file_sha256,
                    sanitize_icl_anchor_meta,
                )

                clean_anchor = sanitize_icl_anchor_meta(raw_anchor)
                if clean_anchor is None:
                    msg = "定稿 ICL 元数据无效或已损坏。"
                    if strict_media:
                        fatal_errors.append(msg)
                    else:
                        warnings.append(msg)
                else:
                    ref_rels.add(clean_anchor["rel_path"])
                    anchor_fid = str(clean_anchor.get("feature_id") or "").strip().lower()
                    if anchor_fid:
                        ref_fids.add(anchor_fid)
                    anchor_fp = bundle_dir / clean_anchor["rel_path"]
                    if not anchor_fp.is_file() or anchor_fp.is_symlink():
                        msg = f"定稿 ICL 音频缺失：{clean_anchor['rel_path']}"
                        if strict_media:
                            fatal_errors.append(msg)
                        else:
                            warnings.append(msg)
                    elif clean_anchor.get("sha256") and (
                        file_sha256(anchor_fp) != clean_anchor["sha256"]
                    ):
                        msg = f"定稿 ICL 音频完整性校验失败：{clean_anchor['rel_path']}"
                        if strict_media:
                            fatal_errors.append(msg)
                        else:
                            warnings.append(msg)

            # Keep engine-isolated vector/prompt artifacts safe from GC and verify integrity.
            ref_vector_rels: set[str] = set()
            from openvts_live.storage.voice_vectors import (
                sanitize_engine_vector_profiles,
                verify_engine_vector_file,
            )

            clean_vectors = sanitize_engine_vector_profiles(
                getattr(pack, "engine_vector_profiles", None)
            )
            for space_key, vmeta in clean_vectors.items():
                vrel = str(vmeta.get("artifact_rel_path") or "")
                if not vrel:
                    continue
                ref_vector_rels.add(vrel)
                if verify_engine_vector_file(bundle_dir, vmeta) is None:
                    msg = f"引擎向量缓存缺失或已损坏（{space_key}）：{vrel}"
                    if strict_media:
                        fatal_errors.append(msg)
                    else:
                        warnings.append(msg)

            if strict_media and fatal_errors:
                raise ValueError(
                    "声线音频未能完整入包（原索引与已有资产未改动）：" + "；".join(fatal_errors)
                )

            updated_pack = pack.model_copy(
                update={
                    "tracks": new_tracks,
                    "icl_anchor": clean_anchor,
                    "engine_vector_profiles": clean_vectors,
                }
            )
            if not read_only:
                if bundle_dir.is_dir():
                    gc_orphan_bundle_files(bundle_dir, ref_rels, ref_fids, ref_vector_rels)
                sanitized_manifest = _sanitize_voice_pack_for_transfer(
                    updated_pack, include_assets=True
                )
                manifest_payload = {
                    "schema_version": 3,
                    "kind": "openvts_voice_bundle",
                    "voice_pack": sanitized_manifest.model_dump(mode="json"),
                }
                manifest_path = bundle_dir / _VOICEPACK_MANIFEST_NAME
                _atomic_write_text(
                    manifest_path,
                    json.dumps(manifest_payload, ensure_ascii=False, indent=2),
                )
                _record_created_file(manifest_path)
            if _rollback_out is not None:
                _rollback_out.append(_rollback_new_files)
            return updated_pack, warnings
        except Exception:
            _rollback_new_files()
            raise

    def migrate_voice_pack_bundle(
        self, voice_id: str
    ) -> tuple[VoicePack | None, bool, list[str]]:
        """Losslessly migrate an older voice pack into ``voices/<voice_id>/`` on demand.

        Never fakes success: missing legacy source files are returned in ``warnings``.
        """
        pack = self.get_voice_pack(voice_id)
        if pack is None:
            return None, False, [f"找不到声线：{voice_id}"]
        has_files = any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
        if (
            not has_files
            and not pack.frozen_profiles
            and not getattr(pack, "engine_vector_profiles", None)
            and not getattr(pack, "icl_anchor", None)
        ):
            return pack, False, []
        migrated_pack, warnings = self._materialize_voice_bundle(pack, strict_media=False)
        changed = migrated_pack != pack
        if changed:
            path = self._voice_path(migrated_pack.id)
            _atomic_write_text(
                path,
                json.dumps(migrated_pack.model_dump(mode="json"), ensure_ascii=False, indent=2),
            )
        return migrated_pack, changed, warnings

    def save_voice_pack(self, pack: VoicePack, *, materialize_bundle: bool = True) -> Path:
        with self._voice_lock(pack.id):
            if pack.id in BUILTIN_VOICE_IDS and not pack.is_builtin:
                raise BuiltinAssetError(
                    f"基础内置声线「{pack.name}」保存时必须保留内置标记。"
                )
            existing = self.get_voice_pack(pack.id)
            if existing is not None and existing.is_builtin and not pack.is_builtin:
                raise BuiltinAssetError(
                    f"内置声线「{existing.name}」保存时必须保留内置标记。"
                )
            target_pack = pack
            has_bundle = (
                any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
                or bool(pack.frozen_profiles)
                or bool(getattr(pack, "engine_vector_profiles", None))
                or bool(getattr(pack, "icl_anchor", None))
            )
            if materialize_bundle and has_bundle:
                target_pack, _warnings = self._materialize_voice_bundle(pack, strict_media=True)
            path = self._voice_path(target_pack.id)
            payload = json.dumps(
                target_pack.model_dump(mode="json"), ensure_ascii=False, indent=2
            )
            saved_path = _atomic_write_text(path, payload)
            if materialize_bundle and not has_bundle:
                from openvts_live.storage.voice_assets import remove_voice_bundle_dir

                safe_id = _validate_asset_id(target_pack.id, "voice")
                remove_voice_bundle_dir(self.voices_dir / safe_id)
                with contextlib.suppress(Exception):
                    self.gc_orphan_frozen_features()
            return saved_path

    def remove_voice_pack_override(self, voice_id: str) -> bool:
        """Remove a saved user override for a base built-in voice pack."""
        if voice_id not in BUILTIN_VOICE_IDS:
            raise ValueError(f"仅基础内置声线支持清除覆盖：{voice_id}")
        path = self._voice_path(voice_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def frozen_features_dir(self) -> Path:
        """Return the protected content-addressed frozen voice features directory."""
        from openvts_live.tts.voice_features import frozen_features_dir

        return frozen_features_dir(self.base_dir)

    def _referenced_frozen_feature_ids(self) -> set[str]:
        """Collect every ``feature_id`` still referenced by persisted voice packs."""
        active_ids: set[str] = set()
        for file_path in sorted(self.voices_dir.glob("*.json")):
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            frozen_map = raw.get("frozen_profiles")
            if not isinstance(frozen_map, dict):
                continue
            for meta in frozen_map.values():
                if not isinstance(meta, dict):
                    continue
                fid = str(meta.get("feature_id") or "").strip().lower()
                if fid:
                    active_ids.add(fid)
        return active_ids

    def gc_orphan_frozen_features(self) -> list[Path]:
        """Remove ``.ovts_voice.npz`` blobs no longer referenced by any voice pack."""
        from openvts_live.tts.voice_features import gc_orphan_features

        return gc_orphan_features(
            self.frozen_features_dir(),
            self._referenced_frozen_feature_ids(),
        )

    def update_voice_pack_frozen_profile(
        self,
        voice_id: str,
        engine_family: str,
        feature_ref_dict: dict[str, Any],
        *,
        expected_recipe_digest: str | None = None,
    ) -> VoicePack | None:
        """Atomically persist a frozen profile on an existing pack if still matching.

        Returns the updated pack, or ``None`` if the pack was deleted or its
        current file-track recipe no longer matches ``expected_recipe_digest``.
        """
        from openvts_live.storage.voice_assets import has_declared_file_tracks

        pack = self.get_voice_pack(voice_id)
        if pack is None:
            return None
        if not has_declared_file_tracks(pack):
            logger.info(
                "Skipping frozen profile write-back for builtin-only voice %s",
                voice_id,
            )
            return None
        if expected_recipe_digest:
            from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
            from openvts_live.tts.voice_features import compute_recipe_digest

            tracks: list[dict[str, Any]] = []
            for tr in getattr(pack, "tracks", ()) or ():
                src_type = str(getattr(tr, "source_type", "") or "").lower()
                if src_type and src_type != "files":
                    continue
                weight = float(getattr(tr, "weight", 0.0) or 0.0)
                if weight <= 0.0:
                    continue
                file_paths = list(
                    getattr(tr, "file_paths", ()) or getattr(tr, "files", ()) or ()
                )
                if not file_paths:
                    continue
                denoise_on = bool(getattr(tr, "denoise", True))
                ref_text = str(
                    getattr(tr, "reference_text", "") or getattr(tr, "ref_text", "") or ""
                ).strip()
                for fp in file_paths:
                    tracks.append(
                        {
                            "path": str(fp),
                            "weight": weight,
                            "denoise": denoise_on,
                            "ref_text": ref_text,
                        }
                    )
            live_digest = (
                compute_recipe_digest(tracks, denoise_version=DENOISE_ALGO_VERSION)
                if tracks
                else ""
            )
            if live_digest != expected_recipe_digest:
                logger.info(
                    "Skipping stale frozen profile write-back for voice %s "
                    "(expected=%s live=%s)",
                    voice_id,
                    expected_recipe_digest,
                    live_digest,
                )
                return None
        next_profiles = dict(pack.frozen_profiles or {})
        next_profiles[str(engine_family)] = dict(feature_ref_dict)
        updated = pack.model_copy(update={"frozen_profiles": next_profiles})
        self.save_voice_pack(updated)
        return updated

    def delete_voice_pack(self, voice_id: str) -> bool:
        if voice_id in BUILTIN_VOICE_IDS:
            raise BuiltinAssetError("内置声线为只读，无法删除。")
        existing = self.get_voice_pack(voice_id)
        if existing is not None and existing.is_builtin:
            raise BuiltinAssetError(f"内置声线「{existing.name}」为只读，无法删除。")
        safe_id = _validate_asset_id(voice_id, "voice")
        path = self.voices_dir / f"{safe_id}.json"
        bundle_dir = self.voices_dir / safe_id
        existed = path.exists() or bundle_dir.exists()
        if not existed:
            return False
        path.unlink(missing_ok=True)
        from openvts_live.storage.voice_assets import remove_voice_bundle_dir

        remove_voice_bundle_dir(bundle_dir)
        sidecar = self.base_dir / "voicepacks" / f"{safe_id}.voicepack.json"
        sidecar.unlink(missing_ok=True)
        try:
            self.gc_orphan_frozen_features()
        except Exception:
            logger.debug("Orphan frozen feature GC skipped", exc_info=True)
        return True

    def _collect_portable_voice_assets(
        self, pack: VoicePack
    ) -> tuple[VoicePack, dict[str, list[dict[str, Any]]], bool]:
        """Materialize and collect verified raw originals, effective WAVs, and features."""
        from openvts_live.storage.voice_assets import (
            MAX_PORTABLE_BUNDLE_BYTES,
            file_sha256,
            has_declared_file_tracks,
            verify_bundle_media,
        )
        from openvts_live.tts.voice_features import (
            FrozenFeatureError,
            frozen_feature_path,
            load_and_verify_frozen_feature,
        )

        has_files = any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
        has_vectors = bool(getattr(pack, "engine_vector_profiles", None))
        has_anchor = bool(getattr(pack, "icl_anchor", None))
        if not has_files and not pack.frozen_profiles and not has_vectors and not has_anchor:
            return pack, {"media": [], "features": [], "vectors": []}, False

        rollback_cbs: list[Any] = []
        materialized, _warnings = self._materialize_voice_bundle(
            pack,
            strict_media=True,
            read_only=True,
            _rollback_out=rollback_cbs,
        )
        try:
            bundle_dir = self.voice_bundle_dir(materialized.id)
            media_items: list[dict[str, Any]] = []
            seen_rels: set[str] = set()
            total_bytes = 0
            for track in materialized.tracks:
                if track.source_type != VoiceTrackSourceType.FILES:
                    continue
                for entry in track.managed_media or ():
                    if not isinstance(entry, dict):
                        continue
                    rel = str(entry.get("rel_path") or "")
                    if not rel or rel in seen_rels:
                        continue
                    verified = verify_bundle_media(bundle_dir, entry)
                    if verified is None:
                        raise ValueError(f"完整导出失败：托管音频文件缺失或已损坏（{rel}）。")
                    try:
                        raw = verified.read_bytes()
                    except OSError as exc:
                        raise ValueError(
                            f"完整导出失败：无法读取托管音频文件（{rel}）：{exc}"
                        ) from exc
                    total_bytes += len(raw)
                    if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                        raise ValueError(
                            f"声线导出包总大小超过上限（{MAX_PORTABLE_BUNDLE_BYTES} 字节）。"
                        )
                    seen_rels.add(rel)
                    media_item: dict[str, Any] = {
                        "rel_path": rel,
                        "role": str(entry.get("role") or "effective"),
                        "blob_id": str(entry.get("blob_id") or entry.get("sha256") or ""),
                        "ext": str(entry.get("ext") or ""),
                        "sha256": str(entry.get("sha256") or ""),
                        "size_bytes": len(raw),
                        "source_name": str(entry.get("source_name") or ""),
                        "denoise_applied": bool(entry.get("denoise_applied", False)),
                        "source_sha256": str(entry.get("source_sha256") or ""),
                        "bytes": raw,
                    }
                    raw_slot = entry.get("slot_index")
                    if (
                        isinstance(raw_slot, int)
                        and not isinstance(raw_slot, bool)
                        and raw_slot >= 0
                    ):
                        media_item["slot_index"] = int(raw_slot)
                    media_items.append(media_item)

            # Collect finalized ICL anchor neutral WAV (anchors/<sha256>.wav) if present.
            anchor_meta = getattr(materialized, "icl_anchor", None)
            if isinstance(anchor_meta, dict):
                from openvts_live.storage.voice_assets import (
                    sanitize_icl_anchor_meta,
                    validate_archive_member_path,
                )

                clean_anchor = sanitize_icl_anchor_meta(anchor_meta)
                if clean_anchor is not None:
                    a_rel = validate_archive_member_path(
                        clean_anchor["rel_path"], expected_prefix="anchors"
                    )
                    if a_rel not in seen_rels:
                        a_path = bundle_dir / a_rel
                        if not a_path.is_file() or a_path.is_symlink():
                            raise ValueError(
                                f"完整导出失败：定稿 ICL 音频缺失（{a_rel}）。"
                            )
                        a_sha = file_sha256(a_path)
                        if clean_anchor["sha256"] and a_sha != clean_anchor["sha256"]:
                            raise ValueError(
                                f"完整导出失败：定稿 ICL 音频完整性校验失败（{a_rel}）。"
                            )
                        raw_a = a_path.read_bytes()
                        total_bytes += len(raw_a)
                        if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                            raise ValueError(
                                f"声线导出包总大小超过上限（{MAX_PORTABLE_BUNDLE_BYTES} 字节）。"
                            )
                        seen_rels.add(a_rel)
                        media_items.append(
                            {
                                "rel_path": a_rel,
                                "role": "anchor",
                                "blob_id": a_sha,
                                "ext": clean_anchor["ext"],
                                "sha256": a_sha,
                                "size_bytes": len(raw_a),
                                "source_name": f"icl_anchor{clean_anchor['ext']}",
                                "denoise_applied": False,
                                "source_sha256": a_sha,
                                "bytes": raw_a,
                            }
                        )

            feature_items: list[dict[str, Any]] = []
            seen_fids: set[str] = set()
            bundle_feat_dir = bundle_dir / "features"
            for meta in (materialized.frozen_profiles or {}).values():
                if not isinstance(meta, dict):
                    continue
                fid = str(meta.get("feature_id") or "").strip().lower()
                if not fid or fid in seen_fids:
                    continue
                try:
                    fp = frozen_feature_path(bundle_feat_dir, fid)
                    load_and_verify_frozen_feature(fp)
                except FrozenFeatureError as exc:
                    raise ValueError(
                        f"完整导出失败：固定声线特征缺失或已损坏（{fid}）。"
                    ) from exc
                try:
                    raw = fp.read_bytes()
                except OSError as exc:
                    raise ValueError(
                        f"完整导出失败：无法读取固定声线特征文件（{fid}）：{exc}"
                    ) from exc
                total_bytes += len(raw)
                if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                    raise ValueError(
                        f"声线导出包总大小超过上限（{MAX_PORTABLE_BUNDLE_BYTES} 字节）。"
                    )
                seen_fids.add(fid)
                feature_items.append(
                    {
                        "rel_path": f"features/{fp.name}",
                        "feature_id": fid,
                        "sha256": file_sha256(fp),
                        "size_bytes": len(raw),
                        "bytes": raw,
                    }
                )
            vector_items: list[dict[str, Any]] = []
            seen_vrels: set[str] = set()
            from openvts_live.storage.voice_vectors import (
                sanitize_engine_vector_profiles,
                verify_engine_vector_file,
            )

            clean_vectors = sanitize_engine_vector_profiles(
                getattr(materialized, "engine_vector_profiles", None)
            )
            for space_key, vmeta in clean_vectors.items():
                vrel = str(vmeta.get("artifact_rel_path") or "")
                if not vrel or vrel in seen_vrels:
                    continue
                vp = verify_engine_vector_file(bundle_dir, vmeta)
                if vp is None:
                    raise ValueError(
                        f"完整导出失败：引擎向量文件缺失或已损坏（{space_key}：{vrel}）。"
                    )
                try:
                    raw_v = vp.read_bytes()
                except OSError as exc:
                    raise ValueError(
                        f"完整导出失败：无法读取引擎向量文件（{vrel}）：{exc}"
                    ) from exc
                total_bytes += len(raw_v)
                if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                    raise ValueError(
                        f"声线导出包总大小超过上限（{MAX_PORTABLE_BUNDLE_BYTES} 字节）。"
                    )
                seen_vrels.add(vrel)
                vector_items.append(
                    {
                        **vmeta,
                        "rel_path": vrel,
                        "bytes": raw_v,
                    }
                )
            has_any = bool(media_items or feature_items or vector_items)
            if not has_any and (
                has_declared_file_tracks(materialized)
                or materialized.frozen_profiles
                or clean_vectors
            ):
                raise ValueError(
                    "完整导出失败：当前声线缺少可导出的参考音频与固定特征；"
                    "请补齐素材或显式选择「仅导出配置」。"
                )
            return (
                materialized,
                {"media": media_items, "features": feature_items, "vectors": vector_items},
                has_any,
            )
        finally:
            for cb in rollback_cbs:
                cb()

    def voice_pack_has_portable_assets(self, voice_id: str) -> bool:
        """Return True when ``voice_id`` contains reusable file audio or frozen features."""
        pack = self.get_voice_pack(voice_id)
        if pack is None:
            return False
        return (
            bool(pack.frozen_profiles)
            or bool(getattr(pack, "engine_vector_profiles", None))
            or bool(getattr(pack, "icl_anchor", None))
            or any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
        )

    def _serialize_portable_assets_b64(
        self, assets: dict[str, list[dict[str, Any]]]
    ) -> dict[str, Any]:
        from openvts_live.storage.voice_assets import encode_b64

        return {
            "schema_version": 1,
            "media": [
                {
                    k: v
                    for k, v in item.items()
                    if k != "bytes"
                }
                | {"data_b64": encode_b64(item["bytes"])}
                for item in assets.get("media", [])
            ],
            "features": [
                {
                    k: v
                    for k, v in item.items()
                    if k != "bytes"
                }
                | {"data_b64": encode_b64(item["bytes"])}
                for item in assets.get("features", [])
            ],
            "vectors": [
                {
                    k: v
                    for k, v in item.items()
                    if k != "bytes"
                }
                | {"data_b64": encode_b64(item["bytes"])}
                for item in assets.get("vectors", [])
            ],
        }

    def _validate_portable_assets_b64(
        self, raw_assets: Any
    ) -> dict[str, list[dict[str, Any]]]:
        from openvts_live.storage.voice_assets import (
            MAX_BUNDLE_ENTRIES,
            MAX_PORTABLE_BUNDLE_BYTES,
            decode_b64_checked,
            validate_archive_member_path,
        )

        if raw_assets is None:
            return {"media": [], "features": [], "vectors": []}
        if not isinstance(raw_assets, dict):
            raise ValueError("内嵌声线资源格式无效。")
        media_raw = raw_assets.get("media") or []
        feat_raw = raw_assets.get("features") or []
        vec_raw = raw_assets.get("vectors") or []
        if (
            not isinstance(media_raw, list)
            or not isinstance(feat_raw, list)
            or not isinstance(vec_raw, list)
        ):
            raise ValueError("内嵌声线资源列表格式无效。")
        if len(media_raw) + len(feat_raw) + len(vec_raw) > MAX_BUNDLE_ENTRIES:
            raise ValueError("内嵌声线资源数量超过上限。")

        total_bytes = 0
        media_out: list[dict[str, Any]] = []
        for item in media_raw:
            if not isinstance(item, dict):
                raise ValueError("内嵌音频条目无效。")
            rel = validate_archive_member_path(str(item.get("rel_path") or ""))
            payload = decode_b64_checked(item.get("data_b64"))
            total_bytes += len(payload)
            if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                raise ValueError("内嵌声线资源总大小超过上限。")
            media_out.append(
                {
                    **{k: v for k, v in item.items() if k != "data_b64"},
                    "rel_path": rel,
                    "bytes": payload,
                }
            )

        feat_out: list[dict[str, Any]] = []
        for item in feat_raw:
            if not isinstance(item, dict):
                raise ValueError("内嵌特征条目无效。")
            rel = validate_archive_member_path(
                str(item.get("rel_path") or ""), expected_prefix="features"
            )
            payload = decode_b64_checked(item.get("data_b64"))
            total_bytes += len(payload)
            if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                raise ValueError("内嵌声线资源总大小超过上限。")
            feat_out.append(
                {
                    **{k: v for k, v in item.items() if k != "data_b64"},
                    "rel_path": rel,
                    "bytes": payload,
                }
            )

        vec_out: list[dict[str, Any]] = []
        for item in vec_raw:
            if not isinstance(item, dict):
                raise ValueError("内嵌向量条目无效。")
            rel = validate_archive_member_path(
                str(item.get("rel_path") or item.get("artifact_rel_path") or ""),
                expected_prefix="vectors",
            )
            payload = decode_b64_checked(item.get("data_b64"))
            total_bytes += len(payload)
            if total_bytes > MAX_PORTABLE_BUNDLE_BYTES:
                raise ValueError("内嵌声线资源总大小超过上限。")
            vec_out.append(
                {
                    **{k: v for k, v in item.items() if k != "data_b64"},
                    "rel_path": rel,
                    "bytes": payload,
                }
            )

        self._verify_portable_asset_blobs(
            {"media": media_out, "features": feat_out, "vectors": vec_out}
        )
        return {"media": media_out, "features": feat_out, "vectors": vec_out}

    @staticmethod
    def _verify_portable_asset_blobs(assets: dict[str, list[dict[str, Any]]]) -> None:
        """Verify SHA-256 on every media blob and ``allow_pickle=False`` integrity on features."""
        import hashlib

        from openvts_live.storage.voice_assets import validate_archive_member_path
        from openvts_live.tts.voice_features import load_and_verify_frozen_feature

        for item in assets.get("media", []):
            rel = validate_archive_member_path(str(item.get("rel_path") or ""))
            data = item.get("bytes")
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError(f"导出包音频文件为空：{rel}")
            actual_sha = hashlib.sha256(data).hexdigest()
            expected_sha = str(item.get("sha256") or item.get("blob_id") or "").strip().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f"导出包音频完整性校验失败：{rel}")
            expected_size = item.get("size_bytes")
            if expected_size is not None and int(expected_size) != len(data):
                raise ValueError(f"导出包音频大小不匹配：{rel}")

        for item in assets.get("features", []):
            rel = validate_archive_member_path(
                str(item.get("rel_path") or ""), expected_prefix="features"
            )
            data = item.get("bytes")
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError(f"导出包特征文件为空：{rel}")
            actual_sha = hashlib.sha256(data).hexdigest()
            expected_sha = str(item.get("sha256") or "").strip().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f"导出包特征完整性校验失败：{rel}")
            fd, tmp_name = tempfile.mkstemp(prefix=".ovts_verify_", suffix=".npz")
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                load_and_verify_frozen_feature(tmp_path)
            finally:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

        from openvts_live.storage.voice_vectors import (
            validate_vector_payload_bytes,
            validate_vector_rel_path,
        )

        for item in assets.get("vectors", []):
            rel = validate_vector_rel_path(
                str(item.get("rel_path") or item.get("artifact_rel_path") or "")
            )
            space = rel.split("/")[1]
            data = item.get("bytes")
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError(f"导出包向量文件为空：{rel}")
            actual_sha = hashlib.sha256(data).hexdigest()
            expected_sha = str(item.get("sha256") or "").strip().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f"导出包向量完整性校验失败：{rel}")
            expected_size = item.get("size_bytes")
            if expected_size is not None and int(expected_size) != len(data):
                raise ValueError(f"导出包向量大小不匹配：{rel}")
            validate_vector_payload_bytes(space, bytes(data))

    def install_portable_voice_assets(
        self,
        pack: VoicePack,
        assets: dict[str, list[dict[str, Any]]] | None,
    ) -> VoicePack:
        """Install verified portable media and features into ``voices/<pack.id>/``."""
        if not assets or (
            not assets.get("media")
            and not assets.get("features")
            and not assets.get("vectors")
        ):
            return pack
        from openvts_live.storage.voice_assets import (
            VOICE_BUNDLE_SUBDIRS,
            copy_or_hardlink_file,
            store_bundle_media_bytes_atomic,
            validate_archive_member_path,
        )
        from openvts_live.tts.voice_features import frozen_feature_path

        self._verify_portable_asset_blobs(assets)
        bundle_dir = self.voice_bundle_dir(pack.id)
        runtime_feat_dir = self.frozen_features_dir()

        def _norm_key(p: Path) -> str:
            return os.path.normcase(os.path.abspath(str(p)))

        preexisting_files: set[str] = set()
        preexisting_dirs: set[str] = set()
        if bundle_dir.exists() and not bundle_dir.is_symlink() and bundle_dir.is_dir():
            preexisting_dirs.add(_norm_key(bundle_dir))
            for root, dirs, files in os.walk(bundle_dir):
                root_p = Path(root)
                for dname in dirs:
                    preexisting_dirs.add(_norm_key(root_p / dname))
                for fname in files:
                    preexisting_files.add(_norm_key(root_p / fname))
        if (
            runtime_feat_dir.exists()
            and not runtime_feat_dir.is_symlink()
            and runtime_feat_dir.is_dir()
        ):
            preexisting_dirs.add(_norm_key(runtime_feat_dir))
            for fp in runtime_feat_dir.iterdir():
                if fp.is_file() and not fp.is_symlink():
                    preexisting_files.add(_norm_key(fp))

        newly_written: list[Path] = []
        newly_written_keys: set[str] = set()

        def _record_created(path: Path) -> None:
            key = _norm_key(path)
            if key not in preexisting_files and key not in newly_written_keys:
                newly_written_keys.add(key)
                newly_written.append(path)

        def _rollback_install() -> None:
            for created in reversed(newly_written):
                if _norm_key(created) in preexisting_files:
                    continue
                with contextlib.suppress(OSError):
                    created.unlink(missing_ok=True)
            if bundle_dir.is_dir() and not bundle_dir.is_symlink():
                for sub in VOICE_BUNDLE_SUBDIRS:
                    sub_dir = bundle_dir / sub
                    if _norm_key(sub_dir) not in preexisting_dirs and sub_dir.is_dir():
                        with contextlib.suppress(OSError):
                            sub_dir.rmdir()
                if _norm_key(bundle_dir) not in preexisting_dirs:
                    with contextlib.suppress(OSError):
                        bundle_dir.rmdir()

        stored_by_rel: dict[str, tuple[dict[str, Any], Path]] = {}
        try:
            for item in assets.get("media", []):
                rel = validate_archive_member_path(str(item["rel_path"]))
                if rel.startswith("effective/"):
                    role = "effective"
                elif rel.startswith("anchors/"):
                    role = "anchor"
                else:
                    role = "original"
                ext = str(item.get("ext") or Path(rel).suffix)
                raw_slot = item.get("slot_index")
                slot_val = (
                    int(raw_slot)
                    if isinstance(raw_slot, int)
                    and not isinstance(raw_slot, bool)
                    and raw_slot >= 0
                    else None
                )
                entry, dest = store_bundle_media_bytes_atomic(
                    bundle_dir,
                    bytes(item["bytes"]),
                    role=role,
                    ext=ext,
                    expected_sha256=str(item.get("sha256") or item.get("blob_id") or "") or None,
                    source_name=str(item.get("source_name") or ""),
                    denoise_applied=bool(item.get("denoise_applied", False)),
                    source_sha256=str(item.get("source_sha256") or ""),
                    slot_index=slot_val,
                )
                _record_created(dest)
                stored_by_rel[rel] = (entry, dest)

            feat_dir = bundle_dir / "features"
            if assets.get("features"):
                feat_dir.mkdir(parents=True, exist_ok=True)
            for item in assets.get("features", []):
                rel = validate_archive_member_path(
                    str(item["rel_path"]), expected_prefix="features"
                )
                fname = rel.split("/", 1)[1]
                fid = fname[: -len(".ovts_voice.npz")].lower()
                dest = frozen_feature_path(feat_dir, fid)
                _atomic_write_bytes(dest, bytes(item["bytes"]))
                _record_created(dest)
                runtime_dest = frozen_feature_path(runtime_feat_dir, fid)
                copy_or_hardlink_file(dest, runtime_dest)
                _record_created(runtime_dest)
            from openvts_live.storage.voice_vectors import validate_vector_rel_path

            for item in assets.get("vectors", []):
                rel = validate_vector_rel_path(
                    str(item.get("rel_path") or item.get("artifact_rel_path") or "")
                )
                dest = bundle_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(dest, bytes(item["bytes"]))
                _record_created(dest)
        except Exception:
            _rollback_install()
            raise

        # Bind pack tracks to the newly installed local bundle paths preserving slot alignment.
        from openvts_live.storage.voice_assets import is_valid_effective_wav

        new_tracks = []
        for track in pack.tracks:
            if track.source_type != VoiceTrackSourceType.FILES:
                new_tracks.append(track)
                continue
            denoise_on = bool(getattr(track, "denoise", True))
            rebuilt_media: list[dict[str, Any]] = []
            orig_by_slot: dict[int, Path] = {}
            eff_by_slot: dict[int, Path] = {}
            next_orig = 0
            next_eff = 0
            for entry in track.managed_media or ():
                if not isinstance(entry, dict):
                    continue
                rel = str(entry.get("rel_path") or "")
                hit = stored_by_rel.get(rel)
                if hit is None:
                    continue
                stored_entry, stored_path = hit
                stored_entry = dict(stored_entry)
                if stored_entry["role"] == "original":
                    slot = _entry_slot_index(entry, next_orig)
                    next_orig = max(next_orig + 1, slot + 1)
                    stored_entry["slot_index"] = slot
                    orig_by_slot[slot] = stored_path
                    rebuilt_media.append(stored_entry)
                else:
                    slot = _entry_slot_index(entry, next_eff)
                    next_eff = max(next_eff + 1, slot + 1)
                    stored_entry["slot_index"] = slot
                    if (
                        not denoise_on
                        or (
                            bool(stored_entry.get("denoise_applied", False))
                            and is_valid_effective_wav(stored_path)
                        )
                    ):
                        eff_by_slot[slot] = stored_path
                    rebuilt_media.append(stored_entry)
            all_slots = sorted(set(orig_by_slot) | set(eff_by_slot))
            missing_indices = [
                s for s in all_slots if s not in orig_by_slot and s in eff_by_slot
            ]
            partial_missing = bool(orig_by_slot and missing_indices)
            if orig_by_slot and partial_missing:
                orig_paths = [
                    str(orig_by_slot[s]) if s in orig_by_slot else ""
                    for s in all_slots
                ]
            else:
                orig_paths = [str(orig_by_slot[s]) for s in sorted(orig_by_slot)]
            active_paths = (
                [str(eff_by_slot[s]) for s in sorted(eff_by_slot)]
                if denoise_on
                else [str(orig_by_slot[s]) for s in sorted(orig_by_slot)]
            )
            new_tracks.append(
                track.model_copy(
                    update={
                        "managed_media": rebuilt_media,
                        "file_paths": active_paths,
                        "original_file_paths": orig_paths,
                        "original_missing_legacy": (
                            bool(track.original_missing_legacy)
                            or (not orig_by_slot and bool(eff_by_slot))
                        ),
                        "partial_original_missing": partial_missing,
                        "missing_original_indices": missing_indices,
                    }
                )
            )
        return pack.model_copy(update={"tracks": new_tracks})

    def resolve_icl_anchor_path(self, pack: VoicePack) -> Path | None:
        """Resolve and verify the bundled neutral WAV for ``pack.icl_anchor``."""
        raw_anchor = getattr(pack, "icl_anchor", None)
        if not isinstance(raw_anchor, dict):
            return None
        from openvts_live.storage.voice_assets import file_sha256, sanitize_icl_anchor_meta

        clean = sanitize_icl_anchor_meta(raw_anchor)
        if clean is None or not clean.get("enabled", True):
            return None
        try:
            bundle_dir = self.voice_bundle_dir(pack.id)
        except ValueError:
            return None
        path = bundle_dir / clean["rel_path"]
        if not path.is_file() or path.is_symlink():
            return None
        if clean["sha256"] and file_sha256(path) != clean["sha256"]:
            return None
        return path

    def save_icl_anchor_to_voice_pack(
        self,
        pack: VoicePack,
        *,
        wav_bytes: bytes,
        ref_text: str,
        sample_rate: int = 24000,
        duration_sec: float = 0.0,
        stability_mode: str = "balanced",
        engine_family: str = "gpt_sovits_v2proplus",
        seed: int | None = None,
        source_sample_rate: int | None = None,
        resample_method: str = "",
        feature_ref_dict: Mapping[str, Any] | None = None,
        source_recipe_digest: str = "",
        confirmed_at: str = "",
    ) -> VoicePack:
        """Atomically store a neutral synthesized WAV + exact transcript as finalized full ICL.

        Preserves original reference tracks, track weights, editable parameters, and
        any existing non-anchor ``frozen_profiles`` entries untouched.
        """
        from datetime import UTC, datetime

        from openvts_live.storage.voice_assets import (
            bundle_rel_path,
            sanitize_frozen_profile_meta,
            sanitize_icl_anchor_meta,
            store_bundle_media_bytes_atomic,
            validate_neutral_pcm_wav_bytes,
        )
        from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
        from openvts_live.tts.voice_features import compute_recipe_digest

        clean_text = (ref_text or "").strip()
        if not clean_text:
            raise ValueError("定稿 ICL 需要准确一致的朗读文本。")
        if not wav_bytes:
            raise ValueError("定稿 ICL 需要有效的中性试听 WAV 音频。")
        # Validate WAV structure, frames, and integrity BEFORE touching disk or preset.
        validated_sr, _n_frames, validated_dur = validate_neutral_pcm_wav_bytes(wav_bytes)
        _ = sample_rate, duration_sec

        import hashlib

        wav_sha = hashlib.sha256(bytes(wav_bytes)).hexdigest()
        anchor_text_sha = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        anchor_recipe_digest = compute_recipe_digest(
            [
                {
                    "source_sha256": wav_sha,
                    "weight": 1.0,
                    "denoise": False,
                    "ref_text": clean_text,
                }
            ],
            denoise_version=DENOISE_ALGO_VERSION,
        )

        bundle_dir = self.voice_bundle_dir(pack.id)
        expected_dest = bundle_dir / bundle_rel_path("anchor", wav_sha, ".wav")
        existed_before = expected_dest.is_file()
        entry, dest_path = store_bundle_media_bytes_atomic(
            bundle_dir,
            wav_bytes,
            role="anchor",
            ext=".wav",
            source_name="icl_anchor.wav",
            denoise_applied=False,
        )

        # Always drop any previous anchor-derived prompt entries
        # (*_icl_anchor, icl_anchor_frozen, cosyvoice3_anchor_prompt, moss_nano_prompt_codes)
        # so re-finalizing with a new WAV/text NEVER reuses a stale derived prompt cache
        # while keeping mix-recipe openvoice_v2 / cosyvoice3_prompt vectors completely intact.
        next_profiles = {
            str(k): dict(v)
            for k, v in (pack.frozen_profiles or {}).items()
            if not str(k).endswith("_icl_anchor") and str(k) != "icl_anchor_frozen"
        }
        next_engine_vectors = {
            str(k): dict(v)
            for k, v in (getattr(pack, "engine_vector_profiles", None) or {}).items()
            if str(k) not in ("cosyvoice3_anchor_prompt", "moss_nano_prompt_codes")
        }
        anchor_fid = ""
        if isinstance(feature_ref_dict, Mapping):
            sanitized_feat = sanitize_frozen_profile_meta(feature_ref_dict)
            feat_text_sha = str(sanitized_feat.get("ref_text_sha256") or "").strip().lower()
            feat_recipe = str(sanitized_feat.get("recipe_digest") or "").strip().lower()
            if (
                sanitized_feat.get("clone_mode") == "icl"
                and sanitized_feat.get("feature_id")
                and feat_text_sha == anchor_text_sha
                and feat_recipe == anchor_recipe_digest
            ):
                next_profiles["icl_anchor_frozen"] = sanitized_feat
                anchor_fid = str(sanitized_feat["feature_id"]).strip().lower()

        raw_anchor: dict[str, Any] = {
            "schema_version": 1,
            "anchor_kind": "neutral_wav_and_text",
            "enabled": True,
            "rel_path": entry["rel_path"],
            "sha256": entry["sha256"],
            "ext": ".wav",
            "size_bytes": len(wav_bytes),
            "sample_rate": int(validated_sr),
            "duration_sec": round(max(0.0, float(validated_dur)), 3),
            "ref_text": clean_text,
            "ref_text_sha256": anchor_text_sha,
            "anchor_recipe_digest": anchor_recipe_digest,
            "engine_family": str(engine_family or "gpt_sovits_v2proplus").strip() or "gpt_sovits_v2proplus",
            "stability_mode": str(stability_mode or "balanced").strip().lower() or "balanced",
            "confirmed_at": confirmed_at or datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if seed is not None:
            raw_anchor["seed"] = int(seed)
        if source_sample_rate is not None:
            raw_anchor["source_sample_rate"] = int(source_sample_rate)
        if resample_method:
            raw_anchor["resample_method"] = str(resample_method).strip()
        if anchor_fid:
            raw_anchor["feature_id"] = anchor_fid
        if source_recipe_digest:
            raw_anchor["source_recipe_digest"] = str(source_recipe_digest).strip().lower()
        clean_anchor = sanitize_icl_anchor_meta(raw_anchor)
        if clean_anchor is None:
            if not existed_before:
                with contextlib.suppress(OSError):
                    dest_path.unlink(missing_ok=True)
            raise ValueError("定稿 ICL 元数据校验失败。")

        updated = pack.model_copy(
            update={
                "icl_anchor": clean_anchor,
                "frozen_profiles": next_profiles,
                "engine_vector_profiles": next_engine_vectors,
            }
        )
        try:
            self.save_voice_pack(updated)
        except Exception:
            if not existed_before:
                with contextlib.suppress(OSError):
                    dest_path.unlink(missing_ok=True)
            raise
        self._notify_anchor_finalized(updated, clean_anchor)
        return updated

    def register_anchor_finalized_listener(self, listener: Any) -> None:
        """Subscribe a reusable callback ``(pack, anchor_meta)`` for finalized anchor events."""
        listeners = getattr(self, "_anchor_finalized_listeners", None)
        if listeners is None:
            listeners = []
            self._anchor_finalized_listeners = listeners
        if listener not in listeners:
            listeners.append(listener)

    def _notify_anchor_finalized(self, pack: VoicePack, anchor_meta: Mapping[str, Any]) -> None:
        for listener in list(getattr(self, "_anchor_finalized_listeners", ()) or ()):
            with contextlib.suppress(Exception):
                listener(pack, dict(anchor_meta))

    def clear_icl_anchor_from_voice_pack(self, pack: VoicePack) -> VoicePack:
        """Exit finalized full ICL while keeping original tracks, weights, and old features."""
        next_profiles = {
            str(k): dict(v)
            for k, v in (pack.frozen_profiles or {}).items()
            if not str(k).endswith("_icl_anchor") and str(k) != "icl_anchor_frozen"
        }
        next_engine_vectors = {
            str(k): dict(v)
            for k, v in (getattr(pack, "engine_vector_profiles", None) or {}).items()
            if str(k) not in ("cosyvoice3_anchor_prompt", "moss_nano_prompt_codes")
        }
        updated = pack.model_copy(
            update={
                "icl_anchor": None,
                "frozen_profiles": next_profiles,
                "engine_vector_profiles": next_engine_vectors,
            }
        )
        self.save_voice_pack(updated)
        return updated

    def resolve_dry_stem_paths(self, pack: VoicePack) -> list[dict[str, Any]]:
        """Resolve ordered verified dry-stem files from ``voices/<id>/`` (duplicates kept)."""
        from openvts_live.storage.voice_assets import verify_bundle_media

        bundle_dir = self.voice_bundle_dir(pack.id)
        out: list[dict[str, Any]] = []
        for pos, track in enumerate(pack.tracks):
            if track.source_type != VoiceTrackSourceType.FILES:
                continue
            denoise_on = bool(getattr(track, "denoise", True))
            managed = list(track.managed_media or ())
            eff_by_slot: dict[int, tuple[dict[str, Any], Path]] = {}
            orig_by_slot: dict[int, tuple[dict[str, Any], Path]] = {}
            next_eff = 0
            next_orig = 0
            for raw_entry in managed:
                if not isinstance(raw_entry, dict):
                    continue
                role = str(raw_entry.get("role") or "effective").strip().lower()
                verified = verify_bundle_media(bundle_dir, raw_entry)
                if verified is None:
                    continue
                slot = _entry_slot_index(raw_entry, next_eff if role == "effective" else next_orig)
                if role == "effective":
                    eff_by_slot[slot] = (raw_entry, verified)
                    next_eff = max(next_eff + 1, slot + 1)
                elif role == "original":
                    orig_by_slot[slot] = (raw_entry, verified)
                    next_orig = max(next_orig + 1, slot + 1)
            all_slots = sorted(set(eff_by_slot) | set(orig_by_slot))
            for slot in all_slots:
                chosen = eff_by_slot.get(slot) if denoise_on else (
                    orig_by_slot.get(slot) or eff_by_slot.get(slot)
                )
                if chosen is None:
                    chosen = orig_by_slot.get(slot)
                if chosen is None:
                    continue
                entry, path = chosen
                out.append(
                    {
                        "track_pos": pos,
                        "track_index": int(track.index),
                        "slot_index": slot,
                        "weight": float(track.weight),
                        "denoise": denoise_on,
                        "stem_id": str(entry.get("sha256") or entry.get("blob_id") or ""),
                        "path": path,
                    }
                )
        return out

    def save_engine_vector_profile(
        self,
        voice_id: str,
        *,
        engine_space: str,
        payload: bytes,
        model_version: str,
        preprocess_version: str = "v2",
        ext: str | None = None,
        expected_recipe_digest: str | None = None,
    ) -> VoicePack | None:
        """Persist an engine-specific vector without overwriting any other engine space."""
        from openvts_live.storage.voice_vectors import (
            collect_ordered_stem_ids,
            compute_preset_recipe_digest,
            store_engine_vector_atomic,
        )

        with self._voice_lock(voice_id):
            pack = self.get_voice_pack(voice_id)
            if pack is None:
                return None
            live_digest = compute_preset_recipe_digest(pack, preprocess_version=preprocess_version)
            if expected_recipe_digest and live_digest != expected_recipe_digest:
                logger.info(
                    "Skipping stale engine vector write-back for voice %s space=%s",
                    voice_id,
                    engine_space,
                )
                return None
            bundle_dir = self.voice_bundle_dir(pack.id)
            meta, dest = store_engine_vector_atomic(
                bundle_dir,
                engine_space=engine_space,
                payload=payload,
                model_version=model_version,
                preprocess_version=preprocess_version,
                recipe_digest=live_digest,
                target_vocal_register=getattr(pack, "target_vocal_register", None),
                source_stem_ids=collect_ordered_stem_ids(pack),
                ext=ext,
            )
            next_vectors = {
                str(k): dict(v)
                for k, v in (getattr(pack, "engine_vector_profiles", None) or {}).items()
            }
            next_vectors[meta["engine_space"]] = meta
            updated = pack.model_copy(update={"engine_vector_profiles": next_vectors})
            try:
                self.save_voice_pack(updated, materialize_bundle=True)
            except Exception:
                with contextlib.suppress(OSError):
                    dest.unlink(missing_ok=True)
                raise
            return updated

    def resolve_engine_vector(
        self,
        voice_id: str,
        *,
        engine_space: str,
        model_version: str,
        preprocess_version: str = "v2",
    ) -> tuple[Path | None, str]:
        """Look up a compatible persisted vector for ``engine_space`` only."""
        from openvts_live.storage.voice_vectors import resolve_compatible_engine_vector

        pack = self.get_voice_pack(voice_id)
        if pack is None:
            return None, "voice_not_found"
        return resolve_compatible_engine_vector(
            self.voice_bundle_dir(pack.id),
            pack,
            engine_space=engine_space,
            model_version=model_version,
            preprocess_version=preprocess_version,
        )

    def make_engine_vector_hooks(
        self,
        engine_space: str,
    ) -> tuple[Any, Any]:
        """Build ``(vector_resolver, vector_saver)`` hooks bound to ``engine_space``.

        Safe for preview/draft profiles (returns ``(None, 'ephemeral')`` and skips
        persistence). ``vector_saver`` enforces ``expected_recipe_digest`` so late
        async extractions never overwrite a modified or switched voice pack.
        """
        from openvts_live.storage.voice_vectors import (
            compute_preset_recipe_digest,
            resolve_compatible_engine_vector,
        )

        def _is_persisted(vp: Any) -> str | None:
            pid = str(getattr(vp, "id", "") or "").strip()
            if not pid or pid.startswith(("preview_", "draft_")):
                return None
            if self.get_voice_pack(pid) is None:
                return None
            return pid

        def _resolver(
            voice_profile: Any,
            model_version: str,
            preprocess_version: str = "v2",
        ) -> tuple[Path | None, str]:
            pid = _is_persisted(voice_profile)
            if pid is None:
                return None, "ephemeral_profile"
            stored = self.get_voice_pack(pid)
            if stored is None:
                return None, "voice_not_found"
            # Verify against live caller recipe so unsaved edits never hit stale cache.
            live_digest = compute_preset_recipe_digest(
                voice_profile, preprocess_version=preprocess_version
            )
            stored_digest = compute_preset_recipe_digest(
                stored, preprocess_version=preprocess_version
            )
            if live_digest != stored_digest:
                return None, "unsaved_recipe_change"
            return resolve_compatible_engine_vector(
                self.voice_bundle_dir(stored.id),
                stored,
                engine_space=engine_space,
                model_version=model_version,
                preprocess_version=preprocess_version,
            )

        def _saver(
            voice_profile: Any,
            payload: bytes,
            model_version: str,
            preprocess_version: str = "v2",
            expected_recipe_digest: str | None = None,
        ) -> VoicePack | None:
            pid = _is_persisted(voice_profile)
            if pid is None:
                return None
            return self.save_engine_vector_profile(
                pid,
                engine_space=engine_space,
                payload=payload,
                model_version=model_version,
                preprocess_version=preprocess_version,
                expected_recipe_digest=expected_recipe_digest,
            )

        return _resolver, _saver

    def save_anchor_vector_profile(
        self,
        voice_id: str,
        *,
        engine_space: str = "cosyvoice3_anchor_prompt",
        payload: bytes,
        model_version: str,
        preprocess_version: str = "v2",
        expected_anchor_digest: str | None = None,
    ) -> VoicePack | None:
        """Persist a finalized-anchor prompt artifact separately from mix-recipe vectors."""
        from openvts_live.storage.voice_vectors import (
            compute_anchor_recipe_digest,
            store_engine_vector_atomic,
        )

        with self._voice_lock(voice_id):
            pack = self.get_voice_pack(voice_id)
            if pack is None:
                return None
            anchor = getattr(pack, "icl_anchor", None)
            live_digest = compute_anchor_recipe_digest(
                anchor, preprocess_version=preprocess_version
            )
            if not live_digest:
                return None
            if expected_anchor_digest and live_digest != expected_anchor_digest:
                return None
            bundle_dir = self.voice_bundle_dir(pack.id)
            meta, dest = store_engine_vector_atomic(
                bundle_dir,
                engine_space=engine_space,
                payload=payload,
                model_version=model_version,
                preprocess_version=preprocess_version,
                recipe_digest=live_digest,
                target_vocal_register=None,
                source_stem_ids=(
                    [str(anchor.get("sha256") or "")] if isinstance(anchor, dict) else []
                ),
            )
            next_vectors = {
                str(k): dict(v)
                for k, v in (getattr(pack, "engine_vector_profiles", None) or {}).items()
            }
            next_vectors[meta["engine_space"]] = meta
            updated = pack.model_copy(update={"engine_vector_profiles": next_vectors})
            try:
                self.save_voice_pack(updated, materialize_bundle=True)
            except Exception:
                with contextlib.suppress(OSError):
                    dest.unlink(missing_ok=True)
                raise
            return updated

    def make_anchor_vector_hooks(
        self,
        engine_space: str = "cosyvoice3_anchor_prompt",
    ) -> tuple[Any, Any]:
        """Build ``(anchor_resolver, anchor_saver)`` hooks strictly for finalized anchors."""
        from openvts_live.storage.voice_vectors import (
            compute_anchor_recipe_digest,
            sanitize_engine_vector_meta,
            verify_engine_vector_file,
        )

        def _resolver(
            voice_profile: Any,
            model_version: str,
            preprocess_version: str = "v2",
        ) -> tuple[Path | None, str]:
            pid = str(getattr(voice_profile, "id", "") or "").strip()
            if not pid:
                return None, "missing_voice_id"
            stored = self.get_voice_pack(pid)
            if stored is None:
                return None, "voice_not_found"
            live_anchor = getattr(voice_profile, "icl_anchor", None)
            stored_anchor = getattr(stored, "icl_anchor", None)
            live_digest = compute_anchor_recipe_digest(
                live_anchor, preprocess_version=preprocess_version
            )
            stored_digest = compute_anchor_recipe_digest(
                stored_anchor, preprocess_version=preprocess_version
            )
            if not stored_digest or (live_digest and live_digest != stored_digest):
                return None, "anchor_digest_mismatch"
            profiles = getattr(stored, "engine_vector_profiles", None) or {}
            raw_meta = profiles.get(engine_space)
            clean = sanitize_engine_vector_meta(raw_meta, expected_space=engine_space)
            if clean is None:
                return None, "missing_anchor_vector"
            if clean["model_version"] != str(model_version).strip():
                return None, "model_version_mismatch"
            if clean["preprocess_version"] != str(preprocess_version).strip():
                return None, "preprocess_version_mismatch"
            if clean["recipe_digest"] != stored_digest:
                return None, "anchor_recipe_mismatch"
            verified = verify_engine_vector_file(self.voice_bundle_dir(stored.id), clean)
            if verified is None:
                return None, "artifact_missing_or_corrupt"
            return verified, "hit"

        def _saver(
            voice_profile: Any,
            payload: bytes,
            model_version: str,
            preprocess_version: str = "v2",
            expected_anchor_digest: str | None = None,
        ) -> VoicePack | None:
            pid = str(getattr(voice_profile, "id", "") or "").strip()
            if not pid:
                return None
            return self.save_anchor_vector_profile(
                pid,
                engine_space=engine_space,
                payload=payload,
                model_version=model_version,
                preprocess_version=preprocess_version,
                expected_anchor_digest=expected_anchor_digest,
            )

        return _resolver, _saver

    def resolve_or_rebuild_engine_vector(
        self,
        voice_id: str,
        *,
        engine_space: str,
        model_version: str,
        preprocess_version: str = "v2",
        builder: Any | None = None,
        ext: str | None = None,
        require_exit_finalized_anchor: bool = False,
    ) -> dict[str, Any]:
        """Resolve an engine-isolated vector, or rebuild strictly from bundled dry stems."""
        from openvts_live.storage.voice_vectors import (
            compute_preset_recipe_digest,
            resolve_compatible_engine_vector,
        )

        pack = self.get_voice_pack(voice_id)
        if pack is None:
            return {
                "status": "error",
                "space": engine_space,
                "path": None,
                "reason": "voice_not_found",
                "warning": f"找不到声线包：{voice_id}",
                "pack": None,
            }
        anchor = getattr(pack, "icl_anchor", None)
        if require_exit_finalized_anchor and isinstance(anchor, dict) and anchor.get("enabled"):
            return {
                "status": "finalized_anchor_conflict",
                "space": engine_space,
                "path": None,
                "reason": "finalized_anchor_active",
                "warning": (
                    "当前声线已启用定稿锚点；如需调整权重/音域或重建混音向量，请先退出定稿。"
                ),
                "pack": pack,
            }
        hit_path, reason = resolve_compatible_engine_vector(
            self.voice_bundle_dir(pack.id),
            pack,
            engine_space=engine_space,
            model_version=model_version,
            preprocess_version=preprocess_version,
        )
        if hit_path is not None:
            return {
                "status": "hit",
                "space": engine_space,
                "path": hit_path,
                "reason": "hit",
                "warning": "",
                "pack": pack,
            }
        stems = self.resolve_dry_stem_paths(pack)
        has_file_tracks = any(t.source_type == VoiceTrackSourceType.FILES for t in pack.tracks)
        if has_file_tracks and not stems:
            return {
                "status": "missing_stems",
                "space": engine_space,
                "path": None,
                "reason": reason,
                "warning": "缺少随包预处理干声文件，无法重建当前档位向量；已保留原声线状态。",
                "pack": pack,
            }
        if builder is None:
            return {
                "status": "missing_env",
                "space": engine_space,
                "path": None,
                "reason": reason,
                "warning": "当前档位运行环境或提取接口未就绪；已保留原声线状态。",
                "pack": pack,
            }
        expected_digest = compute_preset_recipe_digest(pack, preprocess_version=preprocess_version)
        try:
            payload = builder(stems, pack)
            if not isinstance(payload, (bytes, bytearray)) or not payload:
                raise ValueError("引擎向量构建器返回了空数据。")
            updated = self.save_engine_vector_profile(
                pack.id,
                engine_space=engine_space,
                payload=bytes(payload),
                model_version=model_version,
                preprocess_version=preprocess_version,
                ext=ext,
                expected_recipe_digest=expected_digest,
            )
            if updated is None:
                return {
                    "status": "error",
                    "space": engine_space,
                    "path": None,
                    "reason": "recipe_changed_during_rebuild",
                    "warning": "重建期间声线配方已变化，已丢弃过期结果。",
                    "pack": self.get_voice_pack(pack.id),
                }
            new_path, _ = resolve_compatible_engine_vector(
                self.voice_bundle_dir(updated.id),
                updated,
                engine_space=engine_space,
                model_version=model_version,
                preprocess_version=preprocess_version,
            )
            return {
                "status": "rebuilt",
                "space": engine_space,
                "path": new_path,
                "reason": reason,
                "warning": "",
                "pack": updated,
            }
        except Exception as exc:
            return {
                "status": "error",
                "space": engine_space,
                "path": None,
                "reason": f"rebuild_failed:{type(exc).__name__}",
                "warning": f"重建 {engine_space} 向量失败：{exc}（已保留原声线状态与其余档向量）。",
                "pack": self.get_voice_pack(pack.id),
            }

    def export_voice_pack(
        self,
        voice_id: str,
        dest_path: str | Path,
        *,
        include_assets: bool = True,
    ) -> Path:
        """Export a VoicePack as a self-contained ``.voicepack`` zip (or JSON).

        Default ``include_assets=True`` bundles raw originals (incl. pseudo-WAV),
        per-track effective WAVs, and confirmed frozen features with relative
        bundle paths only (zero host paths, unrelated files, or secrets).
        Pass ``include_assets=False`` for config-only compatibility.
        """
        pack = self.get_voice_pack(voice_id)
        if pack is None:
            raise FileNotFoundError(f"找不到声线包：{voice_id}")
        assets: dict[str, list[dict[str, Any]]] = {"media": [], "features": [], "vectors": []}
        has_assets = False
        if include_assets:
            pack, assets, has_assets = self._collect_portable_voice_assets(pack)
        sanitized = _sanitize_voice_pack_for_transfer(
            pack, include_assets=bool(include_assets and has_assets)
        )
        manifest_obj = sanitized.model_dump(mode="json")
        if include_assets and has_assets:
            manifest_obj["portable_format"] = 3
            manifest_obj["includes_voice_assets"] = True
            manifest_obj["assets_manifest"] = [
                {k: v for k, v in item.items() if k != "bytes"}
                for item in (
                    assets["media"] + assets["features"] + assets.get("vectors", [])
                )
            ]

        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".json":
            from openvts_live.storage.voice_assets import MAX_PORTABLE_TEXT_FILE_BYTES

            if include_assets and has_assets:
                manifest_obj["portable_assets"] = self._serialize_portable_assets_b64(assets)
            manifest_text = json.dumps(manifest_obj, ensure_ascii=False, indent=2)
            encoded_len = len(manifest_text.encode("utf-8"))
            if encoded_len > MAX_PORTABLE_TEXT_FILE_BYTES:
                raise ValueError(
                    f"导出文件过大（{encoded_len} 字节，超过上限 "
                    f"{MAX_PORTABLE_TEXT_FILE_BYTES} 字节）。"
                )
            return _atomic_write_text(target, manifest_text)

        manifest_text = json.dumps(manifest_obj, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(_VOICEPACK_MANIFEST_NAME, manifest_text)
                if include_assets and has_assets:
                    for item in assets["media"]:
                        zf.writestr(item["rel_path"], item["bytes"])
                    for item in assets["features"]:
                        zf.writestr(item["rel_path"], item["bytes"])
                    for item in assets.get("vectors", []):
                        zf.writestr(item["rel_path"], item["bytes"])
            os.replace(tmp_name, target)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return target

    def parse_voice_pack_bundle(self, src_path: str | Path) -> dict[str, Any]:
        """Read and verify a ``.voicepack`` zip or JSON file without modifying the repo."""
        from openvts_live.storage.voice_assets import (
            MAX_BUNDLE_ENTRIES,
            MAX_PORTABLE_BUNDLE_BYTES,
            MAX_PORTABLE_FILE_BYTES,
            MAX_PORTABLE_TEXT_FILE_BYTES,
            validate_archive_member_path,
        )

        source = Path(src_path)
        try:
            size = source.stat().st_size
        except OSError as exc:
            raise ValueError(f"无法读取导入文件：{exc}") from exc
        if size > MAX_PORTABLE_TEXT_FILE_BYTES:
            raise ValueError(
                f"导入文件过大（{size} 字节，超过上限 {MAX_PORTABLE_TEXT_FILE_BYTES} 字节）。"
            )
        assets: dict[str, list[dict[str, Any]]] = {"media": [], "features": [], "vectors": []}
        try:
            if zipfile.is_zipfile(source):
                with zipfile.ZipFile(source, "r") as zf:
                    infos = zf.infolist()
                    if len(infos) > MAX_BUNDLE_ENTRIES:
                        raise ValueError("声线包内文件数量超过安全上限。")
                    names = {info.filename for info in infos if not info.is_dir()}
                    if _VOICEPACK_MANIFEST_NAME in names:
                        manifest_name = _VOICEPACK_MANIFEST_NAME
                    else:
                        json_candidates = [
                            n for n in sorted(names) if n.lower().endswith(".json")
                        ]
                        if not json_candidates:
                            raise ValueError("声线包缺少 manifest.json")
                        manifest_name = json_candidates[0]
                    total_uncompressed = 0
                    for info in infos:
                        if info.is_dir():
                            continue
                        # Reject symlinks inside zip (Unix mode bits 0120000).
                        if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                            raise ValueError("声线包内不允许包含符号链接。")
                        if info.filename == manifest_name:
                            continue
                        total_uncompressed += int(info.file_size)
                        if (
                            info.file_size > MAX_PORTABLE_FILE_BYTES
                            or total_uncompressed > MAX_PORTABLE_BUNDLE_BYTES
                        ):
                            raise ValueError("声线包解压后大小超过安全上限。")
                    raw_text = _read_zip_member_text(zf, manifest_name)
                    raw = json.loads(raw_text)
                    if not isinstance(raw, dict):
                        raise ValueError("声线 manifest 必须是对象。")
                    manifest_by_rel = {
                        str(entry.get("rel_path") or ""): entry
                        for entry in (raw.get("assets_manifest") or [])
                        if isinstance(entry, dict)
                    }
                    expected_rels = set(manifest_by_rel.keys())
                    for name in sorted(names):
                        if name == manifest_name:
                            continue
                        safe_rel = validate_archive_member_path(name)
                        meta = manifest_by_rel.get(safe_rel, {})
                        data = zf.read(name)
                        if safe_rel.startswith("features/"):
                            assets["features"].append({**meta, "rel_path": safe_rel, "bytes": data})
                        elif safe_rel.startswith("vectors/"):
                            assets["vectors"].append({**meta, "rel_path": safe_rel, "bytes": data})
                        else:
                            assets["media"].append({**meta, "rel_path": safe_rel, "bytes": data})
                    present_rels = {
                        i["rel_path"]
                        for i in (assets["media"] + assets["features"] + assets["vectors"])
                    }
                    missing = expected_rels - present_rels
                    if missing:
                        raise ValueError(f"声线包缺少声明的资源文件：{', '.join(sorted(missing))}")
                    self._verify_portable_asset_blobs(assets)
            else:
                raw_text = source.read_text(encoding="utf-8")
                raw = json.loads(raw_text)
                if not isinstance(raw, dict):
                    raise ValueError("声线文件顶层必须是对象。")
                if "portable_assets" in raw:
                    assets = self._validate_portable_assets_b64(raw.get("portable_assets"))
                elif size > MAX_IMPORT_FILE_BYTES:
                    raise ValueError(
                        f"导入文件过大（{size} 字节，超过上限 {MAX_IMPORT_FILE_BYTES} 字节）。"
                    )
            has_assets = bool(assets["media"] or assets["features"] or assets.get("vectors"))
            pack_raw = {
                k: v
                for k, v in raw.items()
                if k
                not in (
                    "portable_format",
                    "includes_voice_assets",
                    "assets_manifest",
                    "portable_assets",
                )
            }
            pack = _sanitize_voice_pack_for_transfer(
                VoicePack.model_validate(pack_raw),
                force_custom=True,
                include_assets=has_assets,
            )
            _validate_asset_id(pack.id, "voice")
            return {
                "pack": pack,
                "assets": assets,
                "includes_voice_assets": has_assets,
            }
        except Exception as exc:
            raise ValueError(f"声线文件格式无效：{exc}") from exc

    def parse_voice_pack_file(self, src_path: str | Path) -> VoicePack:
        """Read a .voicepack zip or .voice.json file without persisting it."""
        return self.parse_voice_pack_bundle(src_path)["pack"]

    def import_voice_pack(self, src_path: str | Path, *, overwrite: bool = False) -> VoicePack:
        """Import a ``.voicepack`` zip or JSON file, restoring bundled originals & features."""
        bundle = self.parse_voice_pack_bundle(src_path)
        pack: VoicePack = bundle["pack"]
        assets: dict[str, list[dict[str, Any]]] = bundle["assets"]
        all_packs = self.list_voice_packs()
        existing_ids = {item.id for item in all_packs}
        builtin_ids = {item.id for item in all_packs if item.is_builtin}
        blocked = existing_ids | builtin_ids | set(BUILTIN_VOICE_IDS)
        is_blocked_builtin = pack.id in builtin_ids or pack.id in BUILTIN_VOICE_IDS
        if pack.id in blocked and (not overwrite or is_blocked_builtin):
            base_id = f"custom_{pack.id}" if pack.id in builtin_ids else pack.id
            candidate = _next_available_id(base_id, blocked)
            pack = pack.model_copy(update={"id": candidate, "is_builtin": False})
        if assets.get("media") or assets.get("features") or assets.get("vectors"):
            try:
                pack = self.install_portable_voice_assets(pack, assets)
                self.save_voice_pack(pack, materialize_bundle=True)
            except Exception:
                from openvts_live.storage.voice_assets import remove_voice_bundle_dir

                if pack.id not in existing_ids:
                    remove_voice_bundle_dir(self.voices_dir / pack.id)
                self.gc_orphan_frozen_features()
                raise
        else:
            self.save_voice_pack(pack, materialize_bundle=False)
        return self._resolve_voice_pack_references(pack)

    def copy_voice_pack(self, voice_id: str, new_name: str) -> VoicePack:
        original = self.get_voice_pack(voice_id)
        if original is None:
            raise FileNotFoundError(f"找不到声线：{voice_id}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("声线名称不能为空。")
        existing_names = [item.name for item in self.list_voice_packs()]
        if any(name.strip().lower() == cleaned.lower() for name in existing_names):
            raise ValueError(f"已存在同名声音「{cleaned}」，请换一个名字避免混淆。")
        new_id = self.generate_id("voice")
        src_bundle = self.voice_bundle_dir(voice_id)
        dst_bundle = self.voice_bundle_dir(new_id)
        if src_bundle.is_dir():
            from openvts_live.storage.voice_assets import copy_voice_bundle_dir

            copy_voice_bundle_dir(src_bundle, dst_bundle)
        copied = VoicePack.model_validate(
            {
                **original.model_dump(mode="json"),
                "id": new_id,
                "name": cleaned,
                "is_builtin": False,
            }
        )
        self.save_voice_pack(copied)
        return self.get_voice_pack(new_id) or copied

    # ------------------------------------------------------------------
    # Long-term SQLite Vaults (atomic duplicate protection)
    # ------------------------------------------------------------------
    def _existing_vault_files(self) -> dict[str, Path]:
        """Map normalized lowercase vault key -> on-disk ``.db`` path."""
        self._ensure_layout()
        found: dict[str, Path] = {}
        for db_path in sorted(self.vaults_dir.glob("*.db")):
            if not db_path.is_file():
                continue
            try:
                key = normalize_vault_key(db_path.name)
            except ValueError:
                key = db_path.stem.strip().lower()
            found[key] = db_path
        return found

    def vault_name_conflict(self, name: str) -> tuple[str, str] | None:
        """Check whether ``name`` collides with an existing vault.

        Returns ``(existing_filename, suggested_name)`` on collision, else ``None``.
        Raises ``ValueError`` if ``name`` is invalid or unsafe.
        """
        key = normalize_vault_key(name)
        existing = self._existing_vault_files()
        if key in existing:
            suggested = suggest_unique_vault_name(key, existing.keys())
            return existing[key].name, suggested
        return None

    def _read_vault_meta(self, db_path: Path) -> tuple[str, bool]:
        try:
            with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
                rows = dict(
                    conn.execute(
                        "SELECT key, value FROM _vault_meta "
                        "WHERE key IN ('description', 'is_builtin')"
                    ).fetchall()
                )
                return str(rows.get("description", "")), str(rows.get("is_builtin", "0")) == "1"
        except sqlite3.Error:
            return "", False

    def list_long_term_vaults(self) -> list[LongTermVaultMeta]:
        vaults: list[LongTermVaultMeta] = []
        for key, db_path in sorted(self._existing_vault_files().items()):
            description, is_builtin = self._read_vault_meta(db_path)
            vaults.append(
                LongTermVaultMeta(
                    id=key,
                    filename=db_path.name,
                    path=str(db_path.resolve()),
                    description=description,
                    is_builtin=is_builtin,
                )
            )
        return vaults

    def get_long_term_vault(self, vault_id_or_name: str) -> LongTermVaultMeta | None:
        try:
            key = normalize_vault_key(vault_id_or_name)
        except ValueError:
            return None
        db_path = self._existing_vault_files().get(key)
        if db_path is None:
            return None
        description, is_builtin = self._read_vault_meta(db_path)
        return LongTermVaultMeta(
            id=key,
            filename=db_path.name,
            path=str(db_path.resolve()),
            description=description,
            is_builtin=is_builtin,
        )

    def create_long_term_vault(
        self,
        name: str,
        description: str = "",
        *,
        is_builtin: bool = False,
    ) -> LongTermVaultMeta:
        """Create a brand-new SQLite long-term memory vault atomically.

        Guarantees an existing vault is NEVER truncated or overwritten by checking
        normalized names AND opening the target file with ``O_CREAT | os.O_EXCL``.
        """
        key = normalize_vault_key(name)
        existing = self._existing_vault_files()
        if key in existing:
            suggested = suggest_unique_vault_name(key, existing.keys())
            raise VaultAlreadyExistsError(
                existing[key].name,
                suggested_name=suggested,
                vault_key=key,
            )

        target_path = self.vaults_dir / f"{key}.db"
        try:
            fd = os.open(
                str(target_path),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError as exc:
            existing_after = self._existing_vault_files()
            existing_name = existing_after[key].name if key in existing_after else target_path.name
            suggested = suggest_unique_vault_name(key, set(existing_after.keys()) | {key})
            raise VaultAlreadyExistsError(
                existing_name,
                suggested_name=suggested,
                vault_key=key,
            ) from exc
        else:
            os.close(fd)

        try:
            with contextlib.closing(sqlite3.connect(str(target_path))) as conn:
                _init_vault_schema(
                    conn,
                    description=description.strip(),
                    is_builtin=is_builtin,
                )
        except Exception:
            # Remove only the brand-new empty file we just created.
            with contextlib.suppress(OSError):
                target_path.unlink()
            raise

        return LongTermVaultMeta(
            id=key,
            filename=target_path.name,
            path=str(target_path.resolve()),
            description=description.strip(),
            is_builtin=is_builtin,
        )

    def _require_vault_path(self, vault_id: str) -> Path:
        meta = self.get_long_term_vault(vault_id)
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        return Path(meta.path)

    def delete_long_term_vault(self, vault_id: str, *, force: bool = False) -> bool:
        meta = self.get_long_term_vault(vault_id)
        if meta is None:
            return False
        if meta.is_builtin:
            raise BuiltinAssetError(f"内置记忆库「{meta.filename}」为只读，无法删除。")
        mounted = self.get_vault_mounted_presets(meta.id)
        if mounted and not force:
            names = "、".join(p.name for p in mounted)
            raise ValueError(f"记忆库「{meta.filename}」正被预设挂载（{names}），无法删除。")
        db_path = Path(meta.path)
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{db_path}{suffix}")
            if candidate.exists():
                candidate.unlink()
        return True

    def get_vault_mounted_presets(self, vault_id: str) -> list[CharacterPreset]:
        try:
            target_key = normalize_vault_key(vault_id)
        except ValueError:
            return []
        result: list[CharacterPreset] = []
        for preset in self.list_presets():
            try:
                if normalize_vault_key(preset.long_term_vault_id) == target_key:
                    result.append(preset)
            except ValueError:
                if preset.long_term_vault_id == vault_id:
                    result.append(preset)
        return result

    def add_vault_fact(
        self,
        vault_id: str,
        content: str,
        *,
        category: str = "fact",
        importance: int = 3,
        source_note: str = "",
    ) -> int:
        from openvts_live.memory.categories import normalize_memory_category

        text = content.strip()
        if not text:
            raise ValueError("记忆内容不能为空。")
        canonical_category = normalize_memory_category(category)
        clamped_importance = max(1, min(5, int(importance)))
        if not isinstance(source_note, str):
            raise ValueError("记忆来源备注应为文本。")
        db_path = self._require_vault_path(vault_id)
        now = _utc_now_iso()
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            _ensure_vault_source_note_column(conn)
            cursor = conn.execute(
                """
                INSERT INTO long_term_memories
                    (content, category, importance, source_note, created_at, last_accessed,
                     access_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (text, canonical_category, clamped_importance, source_note.strip(), now, now),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def list_vault_facts(
        self,
        vault_id: str,
        *,
        query: str = "",
        limit: int = 200,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        from openvts_live.memory.store import _escape_like

        db_path = self._require_vault_path(vault_id)
        needle = query.strip()
        category_filter: str | None = None
        if category is not None and str(category).strip():
            from openvts_live.memory.categories import normalize_memory_category

            category_filter = normalize_memory_category(str(category))
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            _ensure_vault_source_note_column(conn)
            conn.row_factory = sqlite3.Row
            rows: list[sqlite3.Row] = []
            if needle:
                category_clause = " AND m.category = ?" if category_filter else ""
                category_params: tuple[Any, ...] = (
                    (category_filter,) if category_filter else ()
                )
                try:
                    escaped = needle.replace('"', '""')
                    rows = conn.execute(
                        f"""
                        SELECT m.id, m.content, m.category, m.importance, m.source_note,
                               m.created_at, m.last_accessed, m.access_count
                        FROM memories_fts f
                        JOIN long_term_memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ?{category_clause}
                        ORDER BY m.importance DESC, m.id DESC
                        LIMIT ?
                        """,
                        (f'"{escaped}"', *category_params, limit),
                    ).fetchall()
                except sqlite3.Error:
                    rows = []
                if not rows:
                    like = f"%{_escape_like(needle)}%"
                    category_clause = " AND (category = ?)" if category_filter else ""
                    rows = conn.execute(
                        f"""
                        SELECT id, content, category, importance, source_note,
                               created_at, last_accessed, access_count
                        FROM long_term_memories
                        WHERE (content LIKE ? ESCAPE '\\' OR category LIKE ? ESCAPE '\\')
                        {category_clause}
                        ORDER BY importance DESC, id DESC
                        LIMIT ?
                        """,
                        (like, like, *category_params, limit),
                    ).fetchall()
            else:
                category_clause = "WHERE category = ? " if category_filter else ""
                rows = conn.execute(
                    f"""
                    SELECT id, content, category, importance, source_note,
                           created_at, last_accessed, access_count
                    FROM long_term_memories
                    {category_clause}
                    ORDER BY importance DESC, id DESC
                    LIMIT ?
                    """,
                    (*((category_filter,) if category_filter else ()), limit),
                ).fetchall()
            return [dict(row) for row in rows]

    def delete_vault_fact(
        self,
        vault_id: str,
        fact_id: int,
    ) -> bool:
        db_path = self._require_vault_path(vault_id)
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("PRAGMA foreign_keys=ON;")
            cursor = conn.execute("DELETE FROM long_term_memories WHERE id = ?", (int(fact_id),))
            conn.commit()
            return cursor.rowcount > 0

    def upsert_viewer_profile(
        self,
        vault_id: str,
        platform: str,
        user_id: str,
        *,
        nickname: str = "",
        interaction_count: int = 1,
        gift_tags: list[str] | None = None,
        preferences: list[str] | None = None,
        notes: str = "",
    ) -> None:
        db_path = self._require_vault_path(vault_id)
        now = _utc_now_iso()
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute(
                """
                INSERT INTO viewer_profiles
                    (platform, user_id, nickname, interaction_count, gift_tags,
                     preferences, notes, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(platform, user_id) DO UPDATE SET
                    nickname = excluded.nickname,
                    interaction_count = excluded.interaction_count,
                    gift_tags = excluded.gift_tags,
                    preferences = excluded.preferences,
                    notes = excluded.notes,
                    last_seen = excluded.last_seen
                """,
                (
                    platform.strip(),
                    user_id.strip(),
                    nickname.strip(),
                    max(0, int(interaction_count)),
                    json.dumps(gift_tags or [], ensure_ascii=False),
                    json.dumps(preferences or [], ensure_ascii=False),
                    notes.strip(),
                    now,
                ),
            )
            conn.commit()

    def list_viewer_profiles(self, vault_id: str) -> list[dict[str, Any]]:
        db_path = self._require_vault_path(vault_id)
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT platform, user_id, nickname, interaction_count,
                       gift_tags, preferences, notes, last_seen
                FROM viewer_profiles
                ORDER BY interaction_count DESC, last_seen DESC
                """
            ).fetchall()
            profiles: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["gift_tags"] = json.loads(item["gift_tags"] or "[]")
                item["preferences"] = json.loads(item["preferences"] or "[]")
                profiles.append(item)
            return profiles

    def delete_viewer_profile(
        self,
        vault_id: str,
        platform: str,
        user_id: str,
    ) -> bool:
        db_path = self._require_vault_path(vault_id)
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            cursor = conn.execute(
                "DELETE FROM viewer_profiles WHERE platform = ? AND user_id = ?",
                (platform.strip(), user_id.strip()),
            )
            conn.commit()
            return cursor.rowcount > 0

    def vault_stats(self, vault_id: str) -> dict[str, int]:
        db_path = self._require_vault_path(vault_id)
        try:
            with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
                facts = int(conn.execute("SELECT COUNT(*) FROM long_term_memories").fetchone()[0])
                viewers = int(conn.execute("SELECT COUNT(*) FROM viewer_profiles").fetchone()[0])
                return {"facts": facts, "viewers": viewers}
        except sqlite3.Error:
            return {"facts": 0, "viewers": 0}

    def reset_vault_contents(
        self,
        vault_id: str,
        *,
        description: str | None = None,
        is_builtin: bool | None = None,
        facts: Sequence[dict[str, Any]] | None = None,
        viewers: Sequence[dict[str, Any]] | None = None,
    ) -> LongTermVaultMeta:
        """Atomically clear and optionally re-seed a vault in one FK-safe transaction.

        memory_embeddings (and consolidation_batches when present) are cleared
        together with facts/viewers; any failure rolls back the entire reset.
        """
        meta = self.get_long_term_vault(vault_id)
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        normalized_facts = _normalize_fact_entries(list(facts)) if facts is not None else []
        normalized_viewers = _normalize_viewer_entries(list(viewers)) if viewers is not None else []
        db_path = Path(meta.path)
        next_description = meta.description if description is None else description.strip()
        next_is_builtin = meta.is_builtin if is_builtin is None else bool(is_builtin)
        now = _utc_now_iso()
        with contextlib.closing(
            sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
        ) as conn:
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE")
            try:
                _ensure_vault_source_note_column(conn)
                tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if "memory_embeddings" in tables:
                    conn.execute("DELETE FROM memory_embeddings")
                conn.execute("DELETE FROM long_term_memories")
                conn.execute("DELETE FROM viewer_profiles")
                if "consolidation_batches" in tables:
                    conn.execute("DELETE FROM consolidation_batches")
                for fact in normalized_facts:
                    conn.execute(
                        """
                        INSERT INTO long_term_memories
                            (content, category, importance, source_note, created_at,
                             last_accessed, access_count)
                        VALUES (?, ?, ?, ?, ?, ?, 0)
                        """,
                        (
                            fact["content"],
                            fact["category"],
                            fact["importance"],
                            fact.get("source_note", ""),
                            now,
                            now,
                        ),
                    )
                for viewer in normalized_viewers:
                    conn.execute(
                        """
                        INSERT INTO viewer_profiles
                            (platform, user_id, nickname, interaction_count, gift_tags,
                             preferences, notes, last_seen)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(platform, user_id) DO UPDATE SET
                            nickname = excluded.nickname,
                            interaction_count = excluded.interaction_count,
                            gift_tags = excluded.gift_tags,
                            preferences = excluded.preferences,
                            notes = excluded.notes,
                            last_seen = excluded.last_seen
                        """,
                        (
                            viewer["platform"],
                            viewer["user_id"],
                            viewer["nickname"],
                            viewer["interaction_count"],
                            json.dumps(viewer["gift_tags"], ensure_ascii=False),
                            json.dumps(viewer["preferences"], ensure_ascii=False),
                            viewer["notes"],
                            now,
                        ),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('description', ?)",
                    (next_description,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('is_builtin', ?)",
                    ("1" if next_is_builtin else "0",),
                )
                conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
        refreshed = self.get_long_term_vault(meta.id)
        if refreshed is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        return refreshed

    def _build_vault_bundle(self, vault_id: str) -> dict[str, Any]:
        from openvts_live.memory.categories import normalize_memory_category

        meta = self.get_long_term_vault(vault_id)
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        facts = sorted(
            self.list_vault_facts(meta.id, limit=1_000_000),
            key=lambda item: int(item["id"]),
        )
        viewers = self.list_viewer_profiles(meta.id)
        return {
            "schema_version": 1,
            "kind": "openvts_vault",
            "name": meta.id,
            "description": meta.description,
            "facts": [
                {
                    "content": str(item["content"]),
                    "category": normalize_memory_category(str(item["category"])),
                    "importance": max(1, min(5, int(item["importance"]))),
                    "source_note": str(item.get("source_note", "")),
                }
                for item in facts
            ],
            "viewers": [
                {
                    "platform": str(viewer["platform"]),
                    "user_id": str(viewer["user_id"]),
                    "nickname": str(viewer["nickname"]),
                    "interaction_count": int(viewer["interaction_count"]),
                    "gift_tags": list(viewer["gift_tags"]),
                    "preferences": list(viewer["preferences"]),
                    "notes": str(viewer["notes"]),
                }
                for viewer in viewers
            ],
        }

    def export_vault_json(self, vault_id: str, dest_path: str | Path) -> Path:
        """Export a long-term memory vault with all facts and viewer profiles as JSON."""
        payload = self._build_vault_bundle(vault_id)
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
        return _atomic_write_text(Path(dest_path), rendered)

    def parse_vault_bundle(self, src_path: str | Path) -> dict[str, Any]:
        """Parse and validate a `.vault.json` bundle without modifying the repository."""
        source = Path(src_path)
        _ensure_import_file_size(source)
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"记忆库文件格式无效：{exc}") from exc
        return _normalize_vault_payload(raw, require_header=True)

    def copy_long_term_vault(self, vault_id: str, new_name: str) -> LongTermVaultMeta:
        """Copy a vault atomically with SQLite backup (preserving embeddings and timestamps)."""
        original = self.get_long_term_vault(vault_id)
        if original is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        key = normalize_vault_key(new_name)
        existing = self._existing_vault_files()
        if key in existing:
            suggested = suggest_unique_vault_name(key, existing.keys())
            raise VaultAlreadyExistsError(
                existing[key].name,
                suggested_name=suggested,
                vault_key=key,
            )
        target_path = self.vaults_dir / f"{key}.db"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{key}.",
            suffix=".db.tmp",
            dir=self.vaults_dir,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with contextlib.closing(
                sqlite3.connect(str(original.path))
            ) as src_conn, contextlib.closing(sqlite3.connect(str(tmp_path))) as backup_conn:
                src_conn.backup(backup_conn)
            with contextlib.closing(sqlite3.connect(str(tmp_path))) as dst_conn:
                dst_conn.execute("PRAGMA journal_mode=DELETE;")
                dst_conn.execute("PRAGMA foreign_keys=ON;")
                dst_conn.execute(
                    "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('description', ?)",
                    (original.description,),
                )
                dst_conn.execute(
                    "INSERT OR REPLACE INTO _vault_meta (key, value) VALUES ('is_builtin', '0')"
                )
                dst_conn.commit()
            if target_path.exists():
                suggested = suggest_unique_vault_name(key, existing.keys() | {key})
                raise VaultAlreadyExistsError(
                    target_path.name,
                    suggested_name=suggested,
                    vault_key=key,
                )
            for suffix in ("-wal", "-shm", "-journal"):
                with contextlib.suppress(OSError):
                    Path(f"{tmp_path}{suffix}").unlink()
            os.replace(tmp_path, target_path)
        except Exception:
            for suffix in ("", "-wal", "-shm", "-journal"):
                with contextlib.suppress(OSError):
                    Path(f"{tmp_path}{suffix}").unlink()
            raise
        return LongTermVaultMeta(
            id=key,
            filename=target_path.name,
            path=str(target_path.resolve()),
            description=original.description,
            is_builtin=False,
        )

    # ------------------------------------------------------------------
    # CharacterPreset CRUD (fresh repo starts with 0 presets)
    # ------------------------------------------------------------------
    def _save_presets_list(self, presets: list[CharacterPreset]) -> Path:
        payload = json.dumps(
            [item.model_dump(mode="json") for item in presets],
            ensure_ascii=False,
            indent=2,
        )
        return _atomic_write_text(self.presets_path, payload)

    def list_presets(self) -> list[CharacterPreset]:
        if not self.presets_path.exists():
            return []
        try:
            raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse presets.json: %s", exc)
            return []
        if not isinstance(raw, list):
            return []
        return [CharacterPreset.model_validate(item) for item in raw]

    def get_preset(self, preset_id: str) -> CharacterPreset | None:
        for preset in self.list_presets():
            if preset.id == preset_id:
                return preset
        return None

    def save_preset(self, preset: CharacterPreset) -> Path:
        _validate_asset_id(preset.id, "preset")
        existing = {item.id: item for item in self.list_presets()}
        existing_target = existing.get(preset.id)
        if (
            existing_target is not None
            and existing_target.is_builtin
            and not preset.is_builtin
        ):
            raise BuiltinAssetError(
                f"内置预设「{existing_target.name}」保存时必须保留内置标记。"
            )
        presets = list(existing.values())
        replaced = False
        for idx, existing in enumerate(presets):
            if existing.id == preset.id:
                presets[idx] = preset
                replaced = True
                break
        if not replaced:
            presets.append(preset)
        return self._save_presets_list(presets)

    def delete_preset(self, preset_id: str) -> bool:
        presets = self.list_presets()
        target = next((item for item in presets if item.id == preset_id), None)
        if target is None:
            return False
        if target.is_builtin:
            raise BuiltinAssetError(f"内置预设「{target.name}」为只读，无法删除。")
        filtered = [item for item in presets if item.id != preset_id]
        self._save_presets_list(filtered)
        config = self.load_config()
        if config.active_preset_id == preset_id:
            config.active_preset_id = filtered[0].id if filtered else None
            self.save_config(config)
        return True

    def copy_preset(
        self,
        preset_id: str,
        new_name: str,
        *,
        copy_persona: bool = True,
        copy_voice: bool = True,
        copy_vault: bool = True,
    ) -> CharacterPreset:
        """Deep-copy a preset, optionally duplicating its persona, voice pack, and vault."""
        all_presets = self.list_presets()
        original = next((item for item in all_presets if item.id == preset_id), None)
        if original is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("预设名称不能为空。")
        if any(
            item.name.strip().lower() == cleaned.lower()
            for item in all_presets
        ):
            raise ValueError(f"已存在同名预设「{cleaned}」，请换一个名字避免混淆。")

        persona = self.get_persona(original.persona_id) if copy_persona else None
        voice = self.get_voice_pack(original.voice_pack_id) if copy_voice else None
        vault = self.get_long_term_vault(original.long_term_vault_id) if copy_vault else None
        if copy_persona and persona is None:
            raise FileNotFoundError(f"找不到人设：{original.persona_id}")
        if copy_voice and voice is None:
            raise FileNotFoundError(f"找不到声线：{original.voice_pack_id}")
        if copy_vault and vault is None:
            raise FileNotFoundError(f"找不到长期记忆库：{original.long_term_vault_id}")

        created_persona_id: str | None = None
        created_voice_id: str | None = None
        created_vault_id: str | None = None
        try:
            persona_id = original.persona_id
            if copy_persona and persona is not None:
                copied_persona = self.copy_persona(
                    persona.id,
                    _unique_copy_name(
                        persona.name,
                        [item.name for item in self.list_personas()],
                    ),
                )
                persona_id = copied_persona.id
                created_persona_id = copied_persona.id

            voice_pack_id = original.voice_pack_id
            if copy_voice and voice is not None:
                copied_voice = self.copy_voice_pack(
                    voice.id,
                    _unique_copy_name(
                        voice.name,
                        [item.name for item in self.list_voice_packs()],
                    ),
                )
                voice_pack_id = copied_voice.id
                created_voice_id = copied_voice.id

            long_term_vault_id = original.long_term_vault_id
            if copy_vault and vault is not None:
                existing_vault_keys = self._existing_vault_files().keys()
                vault_name = suggest_unique_vault_name(f"{vault.id}_copy", existing_vault_keys)
                copied_vault = self.copy_long_term_vault(vault.id, vault_name)
                long_term_vault_id = copied_vault.id
                created_vault_id = copied_vault.id

            copied = CharacterPreset.model_validate(
                {
                    **original.model_dump(mode="json"),
                    "id": self.generate_id("preset"),
                    "name": cleaned,
                    "is_builtin": False,
                    "persona_id": persona_id,
                    "voice_pack_id": voice_pack_id,
                    "long_term_vault_id": long_term_vault_id,
                }
            )
            self.save_preset(copied)
            return copied
        except Exception:
            if created_vault_id is not None:
                with contextlib.suppress(Exception):
                    self.delete_long_term_vault(created_vault_id, force=True)
            if created_voice_id is not None:
                with contextlib.suppress(Exception):
                    self.delete_voice_pack(created_voice_id)
            if created_persona_id is not None:
                with contextlib.suppress(Exception):
                    self.delete_persona(created_persona_id)
            raise

    def render_preset_yaml(
        self,
        preset_id: str,
        *,
        include_components: bool = True,
        include_memory: bool = True,
        include_voice_assets: bool = True,
    ) -> str:
        """Render a self-contained .preset.yaml bundle without writing to disk.

        ``include_memory=False`` keeps the embedded memory library's name and
        description but drops its fan memories (facts) and viewer profiles, so a
        shared preset never leaks the audience's personal notes.
        ``include_voice_assets=True`` (default) embeds raw originals, per-track
        effective WAVs, and confirmed frozen features so the preset restores
        completely on a fresh machine without external files or global caches.
        """
        preset = self.get_preset(preset_id)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        persona = self.get_persona(preset.persona_id) if include_components else None
        voice = self.get_voice_pack(preset.voice_pack_id) if include_components else None
        voice_assets: dict[str, list[dict[str, Any]]] = {"media": [], "features": []}
        has_voice_assets = False
        if voice is not None and include_voice_assets:
            voice, voice_assets, has_voice_assets = self._collect_portable_voice_assets(voice)
        vault_bundle = (
            self._build_vault_bundle(preset.long_term_vault_id)
            if include_components
            and self.get_long_term_vault(preset.long_term_vault_id) is not None
            else None
        )
        payload: dict[str, Any] = {
            "schema_version": 1,
            "kind": "openvts_preset",
            "preset": {
                "name": preset.name,
                "persona_id": preset.persona_id,
                "voice_pack_id": preset.voice_pack_id,
                "long_term_vault_id": preset.long_term_vault_id,
                "pitch_shift": preset.pitch_shift,
                "speed": preset.speed,
                "short_term_max_kb": preset.short_term_max_kb,
                "consolidation_model_override": preset.consolidation_model_override,
                "notes": preset.notes,
            },
            "persona": (
                persona.model_copy(update={"is_builtin": False}).model_dump(mode="json")
                if persona is not None
                else None
            ),
            "voice_pack": (
                _sanitize_voice_pack_for_transfer(
                    voice,
                    force_custom=True,
                    include_assets=bool(include_voice_assets and has_voice_assets),
                ).model_dump(mode="json")
                if voice is not None
                else None
            ),
            "vault": (
                {
                    "name": vault_bundle["name"],
                    "description": vault_bundle["description"],
                    "facts": vault_bundle["facts"] if include_memory else [],
                    "viewers": vault_bundle["viewers"] if include_memory else [],
                }
                if vault_bundle is not None
                else None
            ),
        }
        if include_voice_assets and has_voice_assets:
            payload["portable_voice_assets"] = self._serialize_portable_assets_b64(voice_assets)
        rendered = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
        from openvts_live.storage.voice_assets import MAX_PORTABLE_TEXT_FILE_BYTES

        encoded_len = len(rendered.encode("utf-8"))
        if encoded_len > MAX_PORTABLE_TEXT_FILE_BYTES:
            raise ValueError(
                f"导出文件过大（{encoded_len} 字节，超过上限 "
                f"{MAX_PORTABLE_TEXT_FILE_BYTES} 字节）。"
            )
        return rendered

    def export_preset_yaml(
        self,
        preset_id: str,
        dest_path: str | Path,
        *,
        include_components: bool = True,
        include_memory: bool = True,
        include_voice_assets: bool = True,
    ) -> Path:
        """Export a self-contained .preset.yaml bundle with optional embedded components.

        Pass ``include_memory=False`` to omit fan memories and viewer profiles.
        Pass ``include_voice_assets=False`` for config-only voice export.
        """
        rendered = self.render_preset_yaml(
            preset_id,
            include_components=include_components,
            include_memory=include_memory,
            include_voice_assets=include_voice_assets,
        )
        return _atomic_write_text(Path(dest_path), rendered)

    def parse_preset_bundle(self, src_path: str | Path) -> dict[str, Any]:
        """Parse and validate a self-contained .preset.yaml bundle without persisting it."""
        from openvts_live.storage.voice_assets import MAX_PORTABLE_TEXT_FILE_BYTES

        source = Path(src_path)
        try:
            size = source.stat().st_size
        except OSError as exc:
            raise ValueError(f"无法读取导入文件：{exc}") from exc
        if size > MAX_PORTABLE_TEXT_FILE_BYTES:
            raise ValueError(
                f"导入文件过大（{size} 字节，超过上限 {MAX_PORTABLE_TEXT_FILE_BYTES} 字节）。"
            )
        try:
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"预设文件格式无效：{exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("预设文件格式无效：顶层必须是对象。")
        if raw.get("schema_version") != 1 or raw.get("kind") != "openvts_preset":
            raise ValueError("预设文件缺少有效的 schema_version/kind 标识。")
        raw_preset = raw.get("preset")
        if not isinstance(raw_preset, dict):
            raise ValueError("预设文件缺少 preset 字段。")
        portable_voice_assets: dict[str, list[dict[str, Any]]] = {
            "media": [],
            "features": [],
            "vectors": [],
        }
        if raw.get("portable_voice_assets") is not None:
            portable_voice_assets = self._validate_portable_assets_b64(
                raw.get("portable_voice_assets")
            )
        elif size > MAX_IMPORT_FILE_BYTES:
            raise ValueError(
                f"导入文件过大（{size} 字节，超过上限 {MAX_IMPORT_FILE_BYTES} 字节）。"
            )

        name = raw_preset.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("预设名称不能为空。")
        pitch_raw = raw_preset.get("pitch_shift", 0.0)
        if (
            isinstance(pitch_raw, bool)
            or not isinstance(pitch_raw, (int, float))
            or not -6.0 <= float(pitch_raw) <= 6.0
        ):
            raise ValueError("音调微调应为 -6.0 到 6.0 之间的数值。")
        speed_raw = raw_preset.get("speed", 1.0)
        if (
            isinstance(speed_raw, bool)
            or not isinstance(speed_raw, (int, float))
            or not 0.5 <= float(speed_raw) <= 2.0
        ):
            raise ValueError("语速应为 0.5 到 2.0 之间的数值。")
        short_term_max_kb = raw_preset.get("short_term_max_kb", DEFAULT_SHORT_TERM_MAX_KB)
        if (
            isinstance(short_term_max_kb, bool)
            or not isinstance(short_term_max_kb, int)
            or short_term_max_kb not in SHORT_TERM_SIZE_OPTIONS_KB
        ):
            allowed = "、".join(f"{size}K" for size in SHORT_TERM_SIZE_OPTIONS_KB)
            raise ValueError(f"短期记忆自动整理阈值必须是以下之一：{allowed}。")
        override = raw_preset.get("consolidation_model_override")
        if override is not None and not isinstance(override, str):
            raise ValueError("整理模型名应为文本或留空。")
        notes_raw = raw_preset.get("notes", "")
        if not isinstance(notes_raw, str):
            raise ValueError("预设备注应为文本。")

        persona_payload: dict[str, Any] | None = None
        if raw.get("persona") is not None:
            try:
                persona = RolePersona.model_validate(raw["persona"]).model_copy(
                    update={"is_builtin": False}
                )
                _validate_asset_id(persona.id, "persona")
            except Exception as exc:
                raise ValueError(f"预设中的人设数据无效：{exc}") from exc
            persona_payload = persona.model_dump(mode="json")

        voice_payload: dict[str, Any] | None = None
        if raw.get("voice_pack") is not None:
            has_voice_assets = bool(
                portable_voice_assets.get("media")
                or portable_voice_assets.get("features")
                or portable_voice_assets.get("vectors")
            )
            try:
                voice_pack = _sanitize_voice_pack_for_transfer(
                    VoicePack.model_validate(raw["voice_pack"]),
                    force_custom=True,
                    include_assets=has_voice_assets,
                )
                _validate_asset_id(voice_pack.id, "voice")
            except Exception as exc:
                raise ValueError(f"预设中的声线数据无效：{exc}") from exc
            voice_payload = voice_pack.model_dump(mode="json")

        vault_payload: dict[str, Any] | None = None
        if raw.get("vault") is not None:
            fallback_name = raw_preset.get("long_term_vault_id") or name
            try:
                vault_payload = _normalize_vault_payload(
                    raw["vault"],
                    fallback_name=str(fallback_name),
                    require_header=False,
                )
            except ValueError as exc:
                raise ValueError(f"预设中的记忆库数据无效：{exc}") from exc

        def _optional_asset_id(key: str, kind: str) -> str | None:
            value = raw_preset.get(key)
            if value is None:
                return None
            if not isinstance(value, str):
                raise ValueError(f"预设中的 {key} 必须是文本。")
            stripped = value.strip()
            if not stripped:
                return None
            try:
                if kind == "vault":
                    return normalize_vault_key(stripped)
                return _validate_asset_id(stripped, kind)
            except ValueError as exc:
                raise ValueError(f"预设中的 {key} 无效：{exc}") from exc

        return {
            "schema_version": 1,
            "kind": "openvts_preset",
            "preset": {
                "name": name.strip(),
                "persona_id": _optional_asset_id("persona_id", "persona"),
                "voice_pack_id": _optional_asset_id("voice_pack_id", "voice"),
                "long_term_vault_id": _optional_asset_id("long_term_vault_id", "vault"),
                "pitch_shift": float(pitch_raw),
                "speed": float(speed_raw),
                "short_term_max_kb": short_term_max_kb,
                "consolidation_model_override": (
                    override.strip() or None if isinstance(override, str) else None
                ),
                "notes": notes_raw.strip(),
            },
            "persona": persona_payload,
            "voice_pack": voice_payload,
            "portable_voice_assets": portable_voice_assets,
            "vault": vault_payload,
        }

    def generate_id(self, prefix: str = "item") -> str:
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", prefix) or "item"
        return f"{safe_prefix}_{uuid.uuid4().hex[:8]}"

    # ------------------------------------------------------------------
    # Per-VTS-model tuning profiles (vts_models/<safe_id>.yaml)
    # ------------------------------------------------------------------
    def _vts_models_dir(self) -> Path:
        return self.base_dir / "vts_models"

    def _model_profile_path(self, profile_id: str) -> Path:
        safe_id = _validate_asset_id(profile_id, "vts_model")
        return self._vts_models_dir() / f"{safe_id}.yaml"

    def save_model_profile(self, profile: VTSModelProfile) -> Path:
        """Atomically persist one ``VTSModelProfile`` under ``vts_models/``."""
        target = self._model_profile_path(profile.id)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = yaml.safe_dump(
            profile.model_dump(mode="json"),
            allow_unicode=True,
            sort_keys=False,
        )
        return _atomic_write_text(target, rendered)

    def get_model_profile(self, profile_id: str) -> VTSModelProfile | None:
        """Load one ``VTSModelProfile`` by ID, or return ``None`` if absent."""
        path = self._model_profile_path(profile_id)
        if not path.is_file():
            return None
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read VTS model profile %s: %s", path, exc)
            return None
        if not isinstance(raw, dict):
            return None
        return VTSModelProfile.model_validate(raw)

    def list_model_profiles(self) -> list[VTSModelProfile]:
        """List all saved ``VTSModelProfile`` entries sorted by ``model_name``."""
        directory = self._vts_models_dir()
        if not directory.is_dir():
            return []
        profiles: list[VTSModelProfile] = []
        for path in sorted(directory.glob("*.yaml")):
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    profiles.append(VTSModelProfile.model_validate(raw))
            except Exception as exc:
                logger.warning("Skipping invalid VTS model profile %s: %s", path, exc)
        profiles.sort(key=lambda p: (p.model_name.lower(), p.id))
        return profiles

    def find_model_profile(
        self,
        *,
        model_id: str = "",
        model_name: str = "",
    ) -> VTSModelProfile | None:
        """Match a saved profile by exact ``model_id`` first, then case-insensitive name."""
        id_key = (model_id or "").strip()
        name_key = (model_name or "").strip().lower()
        if not id_key and not name_key:
            return None
        profiles = self.list_model_profiles()
        if id_key:
            for profile in profiles:
                if profile.model_id and profile.model_id == id_key:
                    return profile
        if name_key:
            for profile in profiles:
                if profile.model_name.strip().lower() == name_key:
                    return profile
        return None

    def delete_model_profile(self, profile_id: str) -> bool:
        """Delete a saved ``VTSModelProfile`` YAML file."""
        path = self._model_profile_path(profile_id)
        if not path.is_file():
            return False
        path.unlink()
        return True

    # ------------------------------------------------------------------
    # Per-preset short-term scratchpad buffer
    # ------------------------------------------------------------------
    def _short_term_path(self, preset_id: str) -> Path:
        safe_id = _validate_asset_id(preset_id, "preset")
        return self.short_term_dir / f"{safe_id}.json"

    def load_short_term_buffer(self, preset_id: str) -> list[dict[str, Any]]:
        path = self._short_term_path(preset_id)
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read short-term buffer %s: %s", path, exc)
            return []
        if isinstance(raw, dict):
            entries = raw.get("entries", [])
            return entries if isinstance(entries, list) else []
        return raw if isinstance(raw, list) else []

    def save_short_term_buffer(
        self,
        preset_id: str,
        entries: list[dict[str, Any]],
    ) -> Path:
        path = self._short_term_path(preset_id)
        payload = json.dumps(
            {
                "preset_id": preset_id,
                "updated_at": _utc_now_iso(),
                "entries": entries,
            },
            ensure_ascii=False,
            indent=2,
        )
        return _atomic_write_text(path, payload)

    def append_short_term_entry(
        self,
        preset_id: str,
        text: str,
        *,
        role: str = "user",
        max_items: int = 200,
    ) -> list[dict[str, Any]]:
        entries = self.load_short_term_buffer(preset_id)
        entries.append(
            {
                "role": role,
                "text": text,
                "timestamp": _utc_now_iso(),
            }
        )
        limit = max(1, int(max_items))
        if len(entries) > limit:
            entries = entries[-limit:]
        self.save_short_term_buffer(preset_id, entries)
        return entries

    def clear_short_term_buffer(self, preset_id: str) -> None:
        path = self._short_term_path(preset_id)
        if path.exists():
            path.unlink()


__all__ = [
    "AssetRepository",
    "BuiltinAssetError",
    "VaultAlreadyExistsError",
]
