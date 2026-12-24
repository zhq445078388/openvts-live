"""Unified memory & RAG service implementing ``MemoryConsolidationBackend``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from openvts_live.memory.categories import memory_category_label
from openvts_live.memory.consolidator import (
    ConsolidationLLMCallable,
    MemoryConsolidator,
)
from openvts_live.memory.rag import LoreRAGStore
from openvts_live.memory.store import (
    Embedder,
    LongTermVaultStore,
    ShortTermEntry,
    ShortTermMemoryStore,
    _ensure_within,
    validate_memory_id,
)
from openvts_live.models.assets import CharacterPreset, normalize_vault_key

logger = logging.getLogger(__name__)


def _canonical_commit_items(items: Sequence[dict[str, Any]]) -> list[str]:
    return sorted(
        json.dumps(dict(item), ensure_ascii=False, sort_keys=True, default=str)
        for item in items
    )


def _stable_commit_key(
    preset_id: str,
    vault_id: str,
    facts: Sequence[dict[str, Any]],
    viewer_updates: Sequence[dict[str, Any]],
    marked_ids: Sequence[str],
) -> str:
    seed = json.dumps(
        {
            "preset_id": preset_id,
            "vault_id": vault_id,
            "facts": _canonical_commit_items(facts),
            "viewer_updates": _canonical_commit_items(viewer_updates),
            "mark_consolidated_ids": sorted(str(item) for item in marked_ids),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


class MemoryService:
    """Facade uniting persistent short-term memory, long-term vaults, Lore RAG, and consolidation.

    Satisfies the ``openvts_live.mcp_server.protocols.MemoryConsolidationBackend`` protocol.
    """

    def __init__(
        self,
        base_dir: str | Path = "data",
        *,
        vault_path_resolver: Callable[[str], Path] | None = None,
        llm_callback: ConsolidationLLMCallable | None = None,
        embedder: Embedder | None = None,
        failure_backoff_seconds: float = 30.0,
        lore_db_path: str | Path | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.short_term_dir = self.base_dir / "short_term"
        self.vaults_dir = self.base_dir / "vaults"
        self.vaults_dir.mkdir(parents=True, exist_ok=True)
        self.lore_db_path = (
            Path(lore_db_path) if lore_db_path is not None else self.base_dir / "lore.db"
        )

        self._vault_path_resolver = vault_path_resolver
        self._embedder = embedder
        self._vaults: dict[str, LongTermVaultStore] = {}
        self._presets: dict[str, CharacterPreset] = {}

        self.short_term = ShortTermMemoryStore(self.short_term_dir)
        self.lore = LoreRAGStore(self.lore_db_path)
        self.consolidator = MemoryConsolidator(
            self.short_term,
            self.get_vault,
            llm_callback=llm_callback,
            embedder=embedder,
            failure_backoff_seconds=failure_backoff_seconds,
        )

    def register_preset(self, preset: CharacterPreset) -> None:
        """Register preset metadata so MCP commits resolve the preset's mounted vault."""
        safe_id = validate_memory_id(preset.id, "preset")
        normalize_vault_key(preset.long_term_vault_id)
        self._presets[safe_id] = preset

    def get_vault(self, vault_id: str) -> LongTermVaultStore:
        """Resolve and cache a ``LongTermVaultStore`` for ``vault_id``."""
        key = normalize_vault_key(vault_id)
        cached = self._vaults.get(key)
        if cached is not None:
            return cached

        if self._vault_path_resolver is not None:
            db_path = Path(self._vault_path_resolver(key))
        else:
            candidate = self.vaults_dir / f"{key}.db"
            db_path = _ensure_within(self.vaults_dir, candidate, "vault")

        store = LongTermVaultStore(db_path)
        self._vaults[key] = store
        return store

    def _resolve_vault_id_for_preset(self, preset_id: str) -> str:
        safe_id = validate_memory_id(preset_id, "preset")
        preset = self._presets.get(safe_id)
        if preset is not None:
            return normalize_vault_key(preset.long_term_vault_id)
        return normalize_vault_key(safe_id)

    # ------------------------------------------------------------------
    # Live runtime helpers
    # ------------------------------------------------------------------
    def record_interaction(
        self,
        preset: CharacterPreset,
        *,
        role: str,
        content: str,
        speaker: str = "",
        platform: str = "",
        user_id: str = "",
        nickname: str = "",
        gift_tags: Sequence[str] | None = None,
        preferences: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        schedule_consolidation: bool = True,
    ) -> ShortTermEntry:
        """Persist one interaction and optionally update viewer profile and consolidation."""
        self.register_preset(preset)
        entry = self.short_term.append_entry(
            preset.id,
            role=role,
            content=content,
            speaker=speaker,
            platform=platform,
            user_id=user_id,
            metadata=metadata,
        )

        if platform.strip() and user_id.strip():
            vault = self.get_vault(preset.long_term_vault_id)
            vault.upsert_viewer_interaction(
                platform,
                user_id,
                nickname=nickname or speaker,
                gift_tags=gift_tags,
                preferences=preferences,
                increment_count=True,
            )

        if schedule_consolidation:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                self.consolidator.maybe_schedule(preset)

        return entry

    def amend_interaction(
        self,
        preset: CharacterPreset,
        entry_id: str,
        *,
        content: str,
        metadata_updates: dict[str, Any] | None = None,
    ) -> bool:
        """Rewrite a pending short-term entry (no-op once it has been consolidated)."""
        try:
            return self.short_term.update_pending_entry(
                preset.id,
                entry_id,
                content=content,
                metadata_updates=metadata_updates,
            )
        except Exception:
            logger.exception("Failed to amend short-term entry %s", entry_id)
            return False

    def build_context_block(
        self,
        preset_id: str,
        vault_id: str,
        query: str,
        *,
        short_term_limit: int = 12,
        long_term_top_k: int = 5,
        lore_top_k: int = 3,
        platform: str = "",
        user_id: str = "",
    ) -> dict[str, str]:
        """Build concise prompt-ready memory context strings across all three layers."""
        safe_preset = validate_memory_id(preset_id, "preset")
        recent = self.short_term.list_recent(safe_preset, limit=short_term_limit)
        short_term_lines = []
        for item in recent:
            who = item.speaker or item.role
            short_term_lines.append(f"[{who}] {item.content}")

        vault = self.get_vault(vault_id)
        memories = vault.search(
            query,
            top_k=long_term_top_k,
            embedder=self._embedder,
            update_access=True,
        )
        long_term_lines = [
            f"- [{memory_category_label(rec.category)}·重要{rec.importance}] {rec.content}"
            for rec in memories
        ]

        viewer_text = ""
        if platform.strip() and user_id.strip():
            profile = vault.get_viewer_profile(platform, user_id)
            if profile is not None:
                parts = [
                    f"{profile.nickname or profile.user_id} ({profile.platform})",
                    f"interactions={profile.interaction_count}",
                ]
                if profile.gift_tags:
                    parts.append(f"gifts={', '.join(profile.gift_tags)}")
                if profile.preferences:
                    parts.append(f"prefs={', '.join(profile.preferences)}")
                if profile.notes:
                    parts.append(f"notes={profile.notes}")
                viewer_text = " | ".join(parts)

        lore_chunks = self.lore.search(query, top_k=lore_top_k, embedder=self._embedder)
        lore_lines = [
            f"[{chunk.source_name}#{chunk.chunk_index}] {chunk.content}" for chunk in lore_chunks
        ]

        return {
            "short_term_text": "\n".join(short_term_lines),
            "long_term_text": "\n".join(long_term_lines),
            "viewer_text": viewer_text,
            "lore_text": "\n".join(lore_lines),
        }

    # ------------------------------------------------------------------
    # MemoryConsolidationBackend protocol implementation
    # ------------------------------------------------------------------
    async def get_pending_short_term(
        self,
        preset_id: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Fetch unconsolidated short-term entries for ``preset_id``."""
        safe_id = validate_memory_id(preset_id, "preset")
        items = self.short_term.get_pending(safe_id, limit=limit)
        total_pending = self.short_term.count_pending(safe_id)
        return {
            "preset_id": safe_id,
            "items": [entry.to_dict() for entry in items],
            "count": len(items),
            "total_pending": total_pending,
            "delegation_pending": self.consolidator.is_delegation_pending(safe_id),
        }

    async def commit_long_term(
        self,
        preset_id: str,
        facts: list[dict[str, Any]],
        viewer_updates: list[dict[str, Any]] | None = None,
        mark_consolidated_ids: list[str] | None = None,
        vault_id: str | None = None,
    ) -> dict[str, Any]:
        """Commit consolidated facts and viewer updates into a target long-term vault."""
        safe_id = validate_memory_id(preset_id, "preset")
        explicit_vault = vault_id is not None and bool(vault_id.strip())
        if explicit_vault:
            target_vault_id = normalize_vault_key(vault_id or "")
            if target_vault_id not in self._vaults:
                if self._vault_path_resolver is not None:
                    candidate_path = Path(self._vault_path_resolver(target_vault_id))
                else:
                    candidate_path = _ensure_within(
                        self.vaults_dir,
                        self.vaults_dir / f"{target_vault_id}.db",
                        "vault",
                    )
                if not candidate_path.exists():
                    raise FileNotFoundError(f"找不到长期记忆库：{target_vault_id}")
        else:
            target_vault_id = self._resolve_vault_id_for_preset(safe_id)
        vault = self.get_vault(target_vault_id)

        for item in facts:
            if not isinstance(item, dict):
                raise ValueError(f"Each fact entry must be a dict, got {type(item).__name__}")
        for update in viewer_updates or []:
            if not isinstance(update, dict):
                raise ValueError(
                    f"Each viewer update entry must be a dict, got {type(update).__name__}"
                )

        updates = viewer_updates or []
        batch_key = _stable_commit_key(
            safe_id,
            target_vault_id,
            facts,
            updates,
            mark_consolidated_ids or [],
        )
        committed, applied_viewers, already_applied = vault.apply_consolidation_batch(
            batch_key,
            facts,
            updates,
            embedder=self._embedder,
        )
        marked = 0
        if mark_consolidated_ids:
            marked = self.short_term.mark_consolidated(safe_id, mark_consolidated_ids)

        preset = self._presets.get(safe_id)
        threshold_bytes = preset.short_term_max_kb * 1024 if preset is not None else 1
        if self.short_term.pending_bytes(safe_id) < threshold_bytes:
            self.consolidator.clear_delegation_pending(safe_id)

        return {
            "ok": True,
            "preset_id": safe_id,
            "vault_id": target_vault_id,
            "facts_committed": len(committed),
            "viewer_updates_applied": applied_viewers,
            "consolidated_ids_marked": marked,
            "already_applied": already_applied,
        }

    async def search_memory(
        self,
        vault_id: str,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Hybrid-search committed long-term memories inside ``vault_id``."""
        key = normalize_vault_key(vault_id)
        vault = self.get_vault(key)
        hits = vault.search(query, top_k=top_k, embedder=self._embedder, update_access=True)
        return {
            "vault_id": key,
            "query": query,
            "results": [rec.to_dict() for rec in hits],
            "count": len(hits),
        }

    async def search_short_term(
        self,
        preset_id: str,
        query: str | None = None,
        speaker: str | None = None,
        user_id: str | None = None,
        platform: str | None = None,
        limit: int = 10,
        context_window: int = 2,
    ) -> dict[str, Any]:
        """Pure-local short-term search with optional chronological context turns."""
        safe_id = validate_memory_id(preset_id, "preset")
        items = self.short_term.search_entries(
            safe_id,
            query=query,
            speaker=speaker,
            user_id=user_id,
            platform=platform,
            limit=limit,
            context_window=context_window,
        )
        matched_count = sum(1 for item in items if item.get("is_match"))
        return {
            "preset_id": safe_id,
            "query": (query or "").strip(),
            "items": items,
            "count": len(items),
            "matched_count": matched_count,
        }

    async def get_viewer_context(
        self,
        preset_id: str,
        vault_id: str,
        platform: str,
        user_id: str,
        short_term_limit: int = 6,
    ) -> dict[str, Any]:
        """Return a compact viewer profile + recent utterances + related facts snapshot."""
        safe_preset = validate_memory_id(preset_id, "preset")
        vault_key = normalize_vault_key(vault_id)
        vault = self.get_vault(vault_key)
        platform_clean = platform.strip()
        user_clean = user_id.strip()

        profile = (
            vault.get_viewer_profile(platform_clean, user_clean)
            if platform_clean and user_clean
            else None
        )
        recent_utterances = (
            self.short_term.search_entries(
                safe_preset,
                user_id=user_clean,
                platform=platform_clean,
                limit=short_term_limit,
                context_window=0,
            )
            if platform_clean and user_clean
            else []
        )

        query_parts: list[str] = []
        if profile is not None:
            query_parts.extend(
                part
                for part in (
                    profile.nickname,
                    profile.notes,
                    *profile.preferences,
                    *profile.gift_tags,
                )
                if str(part).strip()
            )
        query_parts.extend(
            str(item.get("content", "")) for item in recent_utterances[-3:] if item.get("content")
        )
        related_query = " ".join(query_parts)[:400].strip()
        related_facts = (
            vault.search(
                related_query,
                top_k=5,
                embedder=self._embedder,
                update_access=False,
            )
            if related_query
            else []
        )
        return {
            "viewer_profile": profile.to_dict() if profile is not None else None,
            "recent_utterances": recent_utterances,
            "related_facts": [record.to_dict() for record in related_facts],
        }

    async def close(self) -> None:
        """Cancel background consolidation tasks and close all SQLite connections."""
        await self.consolidator.close()
        for vault in self._vaults.values():
            vault.close()
        self._vaults.clear()
        self.short_term.close()
        self.lore.close()
