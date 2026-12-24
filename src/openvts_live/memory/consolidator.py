"""Async background consolidation from preset short-term memory to shared long-term vaults."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from openvts_live.memory.categories import normalize_memory_category
from openvts_live.memory.store import Embedder, LongTermVaultStore, ShortTermMemoryStore
from openvts_live.models.assets import CharacterPreset

logger = logging.getLogger(__name__)

ConsolidationLLMCallable = Callable[[str, list[dict[str, Any]]], Awaitable[dict[str, Any]]]


@dataclass(slots=True)
class ConsolidationResult:
    """Outcome summary of one consolidation attempt."""

    preset_id: str
    triggered: bool
    status: str
    facts_committed: int = 0
    viewer_updates_applied: int = 0
    consolidated_ids_marked: int = 0
    error: str | None = None


def parse_consolidation_payload(
    raw: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strictly validate and parse LLM consolidation output.

    Raises ``ValueError`` when ``raw`` is not a dict, when neither ``"facts"`` nor
    ``"viewer_updates"`` is present as a ``list``, or when a non-empty list yields
    zero valid entries after parsing.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict payload from consolidator, got {type(raw).__name__}")

    raw_facts = raw.get("facts")
    raw_updates = raw.get("viewer_updates")
    has_facts_list = isinstance(raw_facts, list)
    has_updates_list = isinstance(raw_updates, list)
    if not has_facts_list and not has_updates_list:
        raise ValueError(
            "Consolidation payload must include 'facts' or 'viewer_updates' as a JSON array."
        )

    facts: list[dict[str, Any]] = []
    if has_facts_list:
        for item in raw_facts:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    facts.append({"content": text, "category": "fact", "importance": 3})
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("content", "")).strip()
            if not text:
                continue
            raw_category = str(item.get("category") or "").strip() or "fact"
            category = normalize_memory_category(raw_category)
            try:
                raw_imp = int(item.get("importance", 3))
            except (TypeError, ValueError):
                raw_imp = 3
            importance = max(1, min(5, raw_imp))
            facts.append({"content": text, "category": category, "importance": importance})
        if raw_facts and not facts:
            raise ValueError("Consolidation payload 'facts' contained no valid entries.")

    viewer_updates: list[dict[str, Any]] = []
    if has_updates_list:
        for item in raw_updates:
            if not isinstance(item, dict):
                continue
            platform = str(item.get("platform", "")).strip()
            user_id = str(item.get("user_id", "")).strip()
            if not platform or not user_id:
                continue
            gifts_raw = item.get("gift_tags")
            prefs_raw = item.get("preferences")
            gift_tags = [str(x).strip() for x in gifts_raw] if isinstance(gifts_raw, list) else None
            preferences = (
                [str(x).strip() for x in prefs_raw] if isinstance(prefs_raw, list) else None
            )
            notes_raw = item.get("notes")
            notes = str(notes_raw).strip() or None if notes_raw is not None else None
            viewer_updates.append(
                {
                    "platform": platform,
                    "user_id": user_id,
                    "nickname": str(item.get("nickname", "") or "").strip(),
                    "gift_tags": gift_tags,
                    "preferences": preferences,
                    "notes": notes,
                    "increment_count": bool(item.get("increment_count", False)),
                }
            )
        if raw_updates and not viewer_updates:
            raise ValueError("Consolidation payload 'viewer_updates' contained no valid entries.")

    return facts, viewer_updates


def apply_viewer_updates(
    vault: LongTermVaultStore,
    viewer_updates: list[dict[str, Any]],
) -> int:
    """Apply parsed viewer updates to ``vault``; returns number of profiles updated."""
    applied = 0
    for update in viewer_updates:
        platform = str(update.get("platform", "")).strip()
        user_id = str(update.get("user_id", "")).strip()
        if not platform or not user_id:
            continue
        gifts_raw = update.get("gift_tags")
        prefs_raw = update.get("preferences")
        gift_tags = [str(x) for x in gifts_raw] if isinstance(gifts_raw, list) else None
        preferences = [str(x) for x in prefs_raw] if isinstance(prefs_raw, list) else None
        notes_raw = update.get("notes")
        vault.upsert_viewer_interaction(
            platform,
            user_id,
            nickname=str(update.get("nickname", "") or ""),
            gift_tags=gift_tags,
            preferences=preferences,
            notes=str(notes_raw) if notes_raw is not None else None,
            increment_count=bool(update.get("increment_count", False)),
        )
        applied += 1
    return applied


class MemoryConsolidator:
    """Single-flight async memory consolidator keyed by ``preset_id``."""

    def __init__(
        self,
        short_term_store: ShortTermMemoryStore,
        vault_resolver: Callable[[str], LongTermVaultStore],
        *,
        llm_callback: ConsolidationLLMCallable | None = None,
        embedder: Embedder | None = None,
        failure_backoff_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._short_term = short_term_store
        self._vault_resolver = vault_resolver
        self._llm_callback = llm_callback
        self._embedder = embedder
        self._failure_backoff_seconds = max(0.0, failure_backoff_seconds)
        self._clock = clock

        self._tasks: dict[str, asyncio.Task[ConsolidationResult]] = {}
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._locks: dict[str, asyncio.Lock] = {}
        self._delegation_pending: set[str] = set()
        self._backoff_until: dict[str, float] = {}
        self._last_error: dict[str, str] = {}

    def clear_backoff(self, preset_id: str | None = None) -> None:
        """Clear failure backoff for one preset or all presets."""
        if preset_id is None:
            self._backoff_until.clear()
        else:
            self._backoff_until.pop(preset_id, None)

    def set_llm_callback(self, callback: ConsolidationLLMCallable | None) -> None:
        self._llm_callback = callback
        if callback is not None:
            self.clear_backoff()

    def is_delegation_pending(self, preset_id: str) -> bool:
        return preset_id in self._delegation_pending

    def clear_delegation_pending(self, preset_id: str) -> None:
        self._delegation_pending.discard(preset_id)

    def in_flight(self, preset_id: str) -> bool:
        task = self._tasks.get(preset_id)
        return task is not None and not task.done()

    def last_error(self, preset_id: str) -> str | None:
        return self._last_error.get(preset_id)

    def _get_lock(self, preset_id: str) -> asyncio.Lock:
        lock = self._locks.get(preset_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[preset_id] = lock
        return lock

    def maybe_schedule(
        self,
        preset: CharacterPreset,
    ) -> asyncio.Task[ConsolidationResult] | None:
        """Schedule background consolidation once pending text reaches ``short_term_max_kb``.

        External MCP consolidation tools remain available at all times regardless of
        whether a background LLM callback is configured.
        """
        threshold_bytes = preset.short_term_max_kb * 1024
        pending_size = self._short_term.pending_bytes(preset.id)
        if pending_size < threshold_bytes:
            if pending_size == 0:
                self._delegation_pending.discard(preset.id)
            return None

        self._delegation_pending.add(preset.id)

        if self._llm_callback is None:
            logger.debug(
                "Preset %s reached %d/%d pending bytes; awaiting MCP consolidation",
                preset.id,
                pending_size,
                threshold_bytes,
            )
            return None

        existing = self._tasks.get(preset.id)
        if existing is not None and not existing.done():
            return existing

        backoff_until = self._backoff_until.get(preset.id, 0.0)
        if self._clock() < backoff_until:
            logger.debug("Preset %s consolidation skipped due to failure backoff", preset.id)
            return None

        task = asyncio.create_task(
            self.consolidate_now(preset),
            name=f"memory-consolidate-{preset.id}",
        )
        self._tasks[preset.id] = task

        def _on_done(done_task: asyncio.Task[ConsolidationResult], pid: str = preset.id) -> None:
            if self._tasks.get(pid) is done_task:
                self._tasks.pop(pid, None)

        task.add_done_callback(_on_done)
        return task

    async def consolidate_now(
        self,
        preset: CharacterPreset,
        *,
        force: bool = False,
    ) -> ConsolidationResult:
        """Execute one single-flight consolidation pass for ``preset``."""
        lock = self._get_lock(preset.id)
        if lock.locked():
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=False,
                status="in_flight",
            )

        async with lock:
            current_task = asyncio.current_task()
            if current_task is not None:
                self._active_tasks.add(current_task)
            try:
                return await self._consolidate_locked(preset, force=force)
            finally:
                if current_task is not None:
                    self._active_tasks.discard(current_task)

    async def _consolidate_locked(
        self,
        preset: CharacterPreset,
        *,
        force: bool = False,
    ) -> ConsolidationResult:
        threshold_bytes = preset.short_term_max_kb * 1024
        pending_size = self._short_term.pending_bytes(preset.id)
        if pending_size == 0:
            self._delegation_pending.discard(preset.id)
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=False,
                status="idle",
            )

        if not force and pending_size < threshold_bytes:
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=False,
                status="skipped",
            )

        entries = self._short_term.get_pending_up_to_bytes(
            preset.id,
            max_bytes=threshold_bytes,
        )
        if not entries:
            self._delegation_pending.discard(preset.id)
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=False,
                status="idle",
            )

        if self._llm_callback is None:
            msg = "No consolidation LLM callback configured."
            logger.warning("Preset %s consolidation skipped: %s", preset.id, msg)
            self._last_error[preset.id] = msg
            self._backoff_until[preset.id] = self._clock() + self._failure_backoff_seconds
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=True,
                status="failed",
                error=msg,
            )

        payload_entries = [entry.to_dict() for entry in entries]
        try:
            raw_result = await self._llm_callback(preset.id, payload_entries)
            facts, viewer_updates = parse_consolidation_payload(raw_result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = str(exc)
            logger.warning(
                "Consolidation failed for preset %s (leaving %d entries pending): %s",
                preset.id,
                len(entries),
                msg,
            )
            self._last_error[preset.id] = msg
            self._backoff_until[preset.id] = self._clock() + self._failure_backoff_seconds
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=True,
                status="failed",
                error=msg,
            )

        entry_ids = [entry.id for entry in entries]
        batch_seed = f"{preset.id}|{'|'.join(sorted(entry_ids))}"
        batch_key = hashlib.sha256(batch_seed.encode("utf-8")).hexdigest()
        try:
            vault = self._vault_resolver(preset.long_term_vault_id)
            committed, updated_viewers, already_applied = vault.apply_consolidation_batch(
                batch_key,
                facts,
                viewer_updates,
                embedder=self._embedder,
            )
            marked = self._short_term.mark_consolidated(preset.id, entry_ids)
        except Exception as exc:
            msg = str(exc)
            logger.warning(
                "Consolidation commit failed for preset %s (leaving entries pending): %s",
                preset.id,
                msg,
            )
            self._last_error[preset.id] = msg
            self._backoff_until[preset.id] = self._clock() + self._failure_backoff_seconds
            return ConsolidationResult(
                preset_id=preset.id,
                triggered=True,
                status="failed",
                error=msg,
            )

        self._last_error.pop(preset.id, None)
        self._backoff_until.pop(preset.id, None)
        if self._short_term.pending_bytes(preset.id) < threshold_bytes:
            self._delegation_pending.discard(preset.id)

        if already_applied:
            logger.info(
                "Skipped duplicate consolidation batch for preset %s; marked %d entries",
                preset.id,
                marked,
            )
        else:
            logger.info(
                "Consolidated preset %s: %d facts, %d viewer updates, %d entries marked",
                preset.id,
                len(committed),
                updated_viewers,
                marked,
            )
        return ConsolidationResult(
            preset_id=preset.id,
            triggered=True,
            status="committed",
            facts_committed=len(committed),
            viewer_updates_applied=updated_viewers,
            consolidated_ids_marked=marked,
        )

    async def close(self) -> None:
        """Cancel and await all active background and direct consolidation tasks."""
        current = asyncio.current_task()
        combined: set[asyncio.Task[Any]] = set(self._tasks.values()) | set(self._active_tasks)
        combined.discard(current)  # type: ignore[arg-type]
        self._tasks.clear()
        for task in combined:
            if not task.done():
                task.cancel()
        for task in combined:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._active_tasks.difference_update(combined)
