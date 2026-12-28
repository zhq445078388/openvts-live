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
from collections.abc import Sequence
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


def _sanitize_voice_pack_for_transfer(pack: VoicePack, *, force_custom: bool = False) -> VoicePack:
    """Return a copy of ``pack`` with raw local reference audio paths stripped."""
    sanitized_tracks = [
        track.model_copy(update={"file_paths": [], "original_file_paths": []})
        for track in pack.tracks
    ]
    updates: dict[str, Any] = {"tracks": sanitized_tracks}
    if force_custom:
        updates["is_builtin"] = False
    return pack.model_copy(update=updates)


class AssetRepository:
    """Local filesystem repository managing Personas, Voices, Vaults, Presets, and Config."""

    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.config_path = self.base_dir / "config.yaml"
        self.presets_path = self.base_dir / "presets.json"
        self.personas_dir = self.base_dir / "personas"
        self.voices_dir = self.base_dir / "voices"
        self.vaults_dir = self.base_dir / "vaults"
        self.short_term_dir = self.base_dir / "short_term"
        self._ensure_layout()

    def _ensure_layout(self) -> None:
        for directory in (
            self.base_dir,
            self.personas_dir,
            self.voices_dir,
            self.vaults_dir,
            self.short_term_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _resolve_voice_pack_references(self, pack: VoicePack) -> VoicePack:
        if not any(track.source_type == VoiceTrackSourceType.FILES for track in pack.tracks):
            return pack
        try:
            from openvts_live.tts import reference_import

            return reference_import.resolve_voice_pack_paths(
                pack, reference_import.reference_cache_dir(self.base_dir)
            )
        except Exception:
            logger.debug("Voice reference cache resolution skipped", exc_info=True)
            return pack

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

    def list_voice_packs(self) -> list[VoicePack]:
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
        return [
            self._resolve_voice_pack_references(pack)
            for pack in (builtins + persisted_builtins + custom)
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

    def save_voice_pack(self, pack: VoicePack) -> Path:
        if pack.id in BUILTIN_VOICE_IDS and not pack.is_builtin:
            raise BuiltinAssetError(
                f"基础内置声线「{pack.name}」保存时必须保留内置标记。"
            )
        existing = self.get_voice_pack(pack.id)
        if existing is not None and existing.is_builtin and not pack.is_builtin:
            raise BuiltinAssetError(
                f"内置声线「{existing.name}」保存时必须保留内置标记。"
            )
        path = self._voice_path(pack.id)
        payload = json.dumps(pack.model_dump(mode="json"), ensure_ascii=False, indent=2)
        return _atomic_write_text(path, payload)

    def remove_voice_pack_override(self, voice_id: str) -> bool:
        """Remove a saved user override for a base built-in voice pack."""
        if voice_id not in BUILTIN_VOICE_IDS:
            raise ValueError(f"仅基础内置声线支持清除覆盖：{voice_id}")
        path = self._voice_path(voice_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def delete_voice_pack(self, voice_id: str) -> bool:
        if voice_id in BUILTIN_VOICE_IDS:
            raise BuiltinAssetError("内置声线为只读，无法删除。")
        existing = self.get_voice_pack(voice_id)
        if existing is not None and existing.is_builtin:
            raise BuiltinAssetError(f"内置声线「{existing.name}」为只读，无法删除。")
        safe_id = _validate_asset_id(voice_id, "voice")
        path = self.voices_dir / f"{safe_id}.json"
        if not path.exists():
            return False
        path.unlink()
        sidecar = self.base_dir / "voicepacks" / f"{safe_id}.voicepack.json"
        sidecar.unlink(missing_ok=True)
        return True

    def export_voice_pack(self, voice_id: str, dest_path: str | Path) -> Path:
        """Export a VoicePack as ``.voicepack`` zip (or JSON) without raw reference audio."""
        pack = self.get_voice_pack(voice_id)
        if pack is None:
            raise FileNotFoundError(f"找不到声线包：{voice_id}")
        sanitized = _sanitize_voice_pack_for_transfer(pack)
        manifest_text = json.dumps(sanitized.model_dump(mode="json"), ensure_ascii=False, indent=2)

        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".json":
            return _atomic_write_text(target, manifest_text)

        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(_VOICEPACK_MANIFEST_NAME, manifest_text)
            os.replace(tmp_name, target)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return target

    def parse_voice_pack_file(self, src_path: str | Path) -> VoicePack:
        """Read a .voicepack zip or .voice.json file without persisting it."""
        source = Path(src_path)
        _ensure_import_file_size(source)
        try:
            if zipfile.is_zipfile(source):
                with zipfile.ZipFile(source, "r") as zf:
                    names = set(zf.namelist())
                    if _VOICEPACK_MANIFEST_NAME in names:
                        raw_text = _read_zip_member_text(zf, _VOICEPACK_MANIFEST_NAME)
                    else:
                        json_candidates = [
                            n for n in sorted(names) if n.lower().endswith(".json")
                        ]
                        if not json_candidates:
                            raise ValueError("声线包缺少 manifest.json")
                        raw_text = _read_zip_member_text(zf, json_candidates[0])
            else:
                raw_text = source.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
            pack = _sanitize_voice_pack_for_transfer(
                VoicePack.model_validate(raw),
                force_custom=True,
            )
            _validate_asset_id(pack.id, "voice")
            return pack
        except Exception as exc:
            raise ValueError(f"声线文件格式无效：{exc}") from exc

    def import_voice_pack(self, src_path: str | Path, *, overwrite: bool = False) -> VoicePack:
        """Import a ``.voicepack`` zip or JSON file with raw audio paths stripped."""
        pack = self.parse_voice_pack_file(src_path)
        all_packs = self.list_voice_packs()
        existing_ids = {item.id for item in all_packs}
        builtin_ids = {item.id for item in all_packs if item.is_builtin}
        blocked = existing_ids | builtin_ids | set(BUILTIN_VOICE_IDS)
        is_blocked_builtin = pack.id in builtin_ids or pack.id in BUILTIN_VOICE_IDS
        if pack.id in blocked and (not overwrite or is_blocked_builtin):
            base_id = f"custom_{pack.id}" if pack.id in builtin_ids else pack.id
            candidate = _next_available_id(base_id, blocked)
            pack = pack.model_copy(update={"id": candidate, "is_builtin": False})
        self.save_voice_pack(pack)
        return pack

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
        copied = VoicePack.model_validate(
            {
                **original.model_dump(mode="json"),
                "id": self.generate_id("voice"),
                "name": cleaned,
                "is_builtin": False,
            }
        )
        self.save_voice_pack(copied)
        return copied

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
        existing_target = self.get_preset(preset.id)
        if (
            existing_target is not None
            and existing_target.is_builtin
            and not preset.is_builtin
        ):
            raise BuiltinAssetError(
                f"内置预设「{existing_target.name}」保存时必须保留内置标记。"
            )
        presets = self.list_presets()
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
        original = self.get_preset(preset_id)
        if original is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("预设名称不能为空。")
        if any(
            item.name.strip().lower() == cleaned.lower()
            for item in self.list_presets()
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
    ) -> str:
        """Render a self-contained .preset.yaml bundle without writing to disk.

        ``include_memory=False`` keeps the embedded memory library's name and
        description but drops its fan memories (facts) and viewer profiles, so a
        shared preset never leaks the audience's personal notes.
        """
        preset = self.get_preset(preset_id)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        persona = self.get_persona(preset.persona_id) if include_components else None
        voice = self.get_voice_pack(preset.voice_pack_id) if include_components else None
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
                _sanitize_voice_pack_for_transfer(voice, force_custom=True).model_dump(
                    mode="json"
                )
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
        return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)

    def export_preset_yaml(
        self,
        preset_id: str,
        dest_path: str | Path,
        *,
        include_components: bool = True,
        include_memory: bool = True,
    ) -> Path:
        """Export a self-contained .preset.yaml bundle with optional embedded components.

        Pass ``include_memory=False`` to omit fan memories and viewer profiles.
        """
        rendered = self.render_preset_yaml(
            preset_id,
            include_components=include_components,
            include_memory=include_memory,
        )
        return _atomic_write_text(Path(dest_path), rendered)

    def parse_preset_bundle(self, src_path: str | Path) -> dict[str, Any]:
        """Parse and validate a self-contained .preset.yaml bundle without persisting it."""
        source = Path(src_path)
        _ensure_import_file_size(source)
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
            try:
                voice_pack = _sanitize_voice_pack_for_transfer(
                    VoicePack.model_validate(raw["voice_pack"]),
                    force_custom=True,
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
