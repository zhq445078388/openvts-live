"""Tests for persistent short-term memory, long-term vaults, consolidation, and Lore RAG."""

from __future__ import annotations

import asyncio
import sqlite3
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from openvts_live.mcp_server.protocols import MemoryConsolidationBackend
from openvts_live.memory import (
    HAS_SQLITE_VEC,
    LongTermVaultStore,
    LoreRAGStore,
    MemoryConsolidator,
    MemoryService,
    ShortTermMemoryStore,
    build_fts_query,
    parse_consolidation_payload,
)
from openvts_live.models.assets import CharacterPreset
from openvts_live.storage.repository import AssetRepository


def _make_preset(
    preset_id: str = "luna_main",
    vault_id: str = "shared_vault",
    *,
    short_term_max_kb: int = 8,
) -> CharacterPreset:
    return CharacterPreset(
        id=preset_id,
        name="Luna",
        persona_id="persona_luna",
        voice_pack_id="voice_luna",
        long_term_vault_id=vault_id,
        short_term_max_kb=short_term_max_kb,
    )


def _fake_topic_embedder(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic 4-D topic embedder for exercising NumPy cosine similarity fallback."""
    topics = (
        ("coffee", "espresso", "latte", "cafe", "咖啡", "拿铁", "浓缩"),
        ("cat", "kitten", "meow", "purr", "猫", "小猫", "喵"),
        ("music", "guitar", "piano", "song", "音乐", "吉他", "钢琴"),
        ("space", "star", "galaxy", "orbit", "星空", "宇宙", "银河"),
    )
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vec = [
            float(sum(1 for kw in group if kw in low))
            for group in topics
        ]
        if all(v == 0.0 for v in vec):
            vec = [0.01, 0.01, 0.01, 0.01]
        vectors.append(vec)
    return vectors


async def test_restart_persistence_and_repository_compatibility(tmp_path: Path) -> None:
    preset = _make_preset()
    svc = MemoryService(tmp_path)
    svc.record_interaction(
        preset,
        role="user",
        speaker="Alice",
        platform="bilibili",
        user_id="u_1001",
        content="今天喝了一杯冰拿铁！",
        gift_tags=["小电视"],
        preferences=["咖啡"],
        schedule_consolidation=False,
    )
    svc.get_vault(preset.long_term_vault_id).add_memory(
        "Alice likes iced latte during evening streams.",
        category="preference",
        importance=4,
    )
    svc.get_vault(preset.long_term_vault_id).upsert_viewer_interaction(
        "bilibili",
        "u_1001",
        notes="Regular night viewer",
        increment_count=False,
    )
    await svc.close()

    # AssetRepository must still read the vault cleanly (schema compatibility).
    repo = AssetRepository(tmp_path)
    vaults = repo.list_long_term_vaults()
    assert [v.id for v in vaults] == ["shared_vault"]
    vault_path = Path(vaults[0].path)
    with sqlite3.connect(vault_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
    assert {"_vault_meta", "viewer_profiles", "long_term_memories", "memories_fts"} <= tables

    # Reopen MemoryService on the same directory and confirm all three stores survived.
    reopened = MemoryService(tmp_path)
    try:
        recent = reopened.short_term.list_recent(preset.id, limit=10)
        assert len(recent) == 1
        assert recent[0].content == "今天喝了一杯冰拿铁！"
        assert recent[0].platform == "bilibili"
        assert recent[0].consolidated is False

        memories = reopened.get_vault(preset.long_term_vault_id).list_memories()
        assert len(memories) == 1
        assert "iced latte" in memories[0].content

        profile = reopened.get_vault(preset.long_term_vault_id).get_viewer_profile(
            "bilibili", "u_1001"
        )
        assert profile is not None
        assert profile.nickname == "Alice"
        assert profile.interaction_count == 1
        assert profile.gift_tags == ["小电视"]
        assert profile.preferences == ["咖啡"]
        assert profile.notes == "Regular night viewer"
    finally:
        await reopened.close()


async def test_mcp_protocol_compliance_and_methods(tmp_path: Path) -> None:
    preset = _make_preset()
    svc = MemoryService(tmp_path)
    assert isinstance(svc, MemoryConsolidationBackend)

    try:
        svc.register_preset(preset)
        e1 = svc.short_term.append_entry(
            preset.id, role="user", speaker="Bob", content="记住我喜欢吉他"
        )
        e2 = svc.short_term.append_entry(
            preset.id, role="assistant", speaker="Luna", content="好呀！"
        )

        pending = await svc.get_pending_short_term(preset.id, limit=10)
        assert pending["preset_id"] == preset.id
        assert pending["count"] == 2
        assert pending["total_pending"] == 2
        assert {item["id"] for item in pending["items"]} == {e1.id, e2.id}

        committed = await svc.commit_long_term(
            preset.id,
            facts=[
                {"content": "Bob plays acoustic guitar.", "category": "fact", "importance": 4},
                {"content": "Bob经常在晚间来听歌。", "category": "preference", "importance": 3},
            ],
            viewer_updates=[
                {
                    "platform": "youtube",
                    "user_id": "yt_99",
                    "nickname": "Bob",
                    "preferences": ["guitar"],
                }
            ],
            mark_consolidated_ids=[e1.id],
        )
        assert committed["ok"] is True
        assert committed["vault_id"] == preset.long_term_vault_id
        assert committed["facts_committed"] == 2
        assert committed["viewer_updates_applied"] == 1
        assert committed["consolidated_ids_marked"] == 1

        pending_after = await svc.get_pending_short_term(preset.id)
        assert pending_after["total_pending"] == 1
        assert pending_after["items"][0]["id"] == e2.id

        found = await svc.search_memory(preset.long_term_vault_id, "acoustic guitar", top_k=5)
        assert found["count"] >= 1
        assert "guitar" in found["results"][0]["content"]
    finally:
        await svc.close()


def test_cjk_and_punctuation_safe_fts_search(tmp_path: Path) -> None:
    vault = LongTermVaultStore(tmp_path / "vault.db")
    lore = LoreRAGStore(tmp_path / "lore.db")
    try:
        vault.add_memory("主播最喜欢的甜点是草莓千层蛋糕。", category="preference", importance=4)
        vault.add_memory("昨晚和观众一起通关了星露谷物语。", category="event", importance=3)
        vault.add_memory(
            'Special quote: "hello world" (alpha/beta)*test!',
            category="fact",
            importance=2,
        )

        # Chinese query must succeed via CJK bigram/LIKE fallback even under unicode61.
        hits_zh = vault.search("草莓千层", top_k=3)
        assert len(hits_zh) >= 1
        assert "草莓千层蛋糕" in hits_zh[0].content
        assert hits_zh[0].access_count == 1

        # Punctuation / FTS5 operators must never raise OperationalError.
        for nasty_query in [
            '"unclosed quote',
            "AND OR NOT ( ) * : ^ -",
            'hello" AND (alpha OR beta)*',
            "'''",
            "   ",
        ]:
            assert isinstance(build_fts_query(nasty_query), str)
            results = vault.search(nasty_query, top_k=5)
            assert isinstance(results, list)

        # Verify lore CJK search as well.
        lore.ingest_text(
            "星月王国的古老图书馆收藏着失落的潮汐编年史。\n\n普通集市出售面包与奶酪。",
            source_name="worldbook.txt",
            chunk_chars=30,
            overlap_chars=5,
        )
        lore_hits = lore.search("潮汐编年史", top_k=2)
        assert len(lore_hits) >= 1
        assert "潮汐编年史" in lore_hits[0].content
        assert lore.search('"broken (FTS*)', top_k=2) == []
    finally:
        vault.close()
        lore.close()


def test_hybrid_vector_ranking_numpy_fallback(tmp_path: Path) -> None:
    vault = LongTermVaultStore(tmp_path / "vec_vault.db")
    try:
        assert vault.has_sqlite_vec == HAS_SQLITE_VEC
        vault.add_memory(
            "She adopted a playful orange kitten.",
            category="event",
            importance=3,
            embedder=_fake_topic_embedder,
        )
        vault.add_memory(
            "Favorite morning drink is dark espresso.",
            category="preference",
            importance=3,
            embedder=_fake_topic_embedder,
        )
        vault.add_memory(
            "Weekend plans include practicing piano.",
            category="topic",
            importance=5,
            embedder=_fake_topic_embedder,
        )

        # Pure semantic match: "latte" does not appear lexically in "espresso",
        # so the topic embedder's cosine similarity must surface the coffee memory #1.
        hits = vault.search("latte", top_k=3, embedder=_fake_topic_embedder)
        assert len(hits) >= 1
        assert "espresso" in hits[0].content

        # Chinese semantic cross-match: "小猫" matches "kitten" purely via vector similarity.
        hits_zh = vault.search("小猫", top_k=2, embedder=_fake_topic_embedder)
        assert len(hits_zh) >= 1
        assert "kitten" in hits_zh[0].content
    finally:
        vault.close()


async def test_consolidation_llm_api_single_flight(tmp_path: Path) -> None:
    preset = _make_preset(short_term_max_kb=8)
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_llm(preset_id: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {
            "facts": [
                {
                    "content": f"Summarized {len(entries)} messages for {preset_id}",
                    "category": "fact",
                    "importance": 4,
                },
                {
                    "content": "Viewer enjoys midnight jazz.",
                    "category": "preference",
                    "importance": 99,
                },
                "Plain string fallback fact",
                {"content": ""},  # skipped
                123,  # skipped
            ],
            "viewer_updates": [
                {
                    "platform": "bilibili",
                    "user_id": "v1",
                    "nickname": "JazzFan",
                    "preferences": ["jazz"],
                },
                {"platform": "", "user_id": "bad"},  # skipped
            ],
        }

    svc = MemoryService(tmp_path, llm_callback=fake_llm)
    try:
        for i in range(10):
            svc.record_interaction(
                preset,
                role="user",
                speaker="JazzFan",
                content=f"msg {i} " + ("x" * 820),
                schedule_consolidation=False,
            )

        task1 = svc.consolidator.maybe_schedule(preset)
        task2 = svc.consolidator.maybe_schedule(preset)
        assert task1 is not None
        assert task1 is task2  # single-flight task reuse

        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert svc.consolidator.in_flight(preset.id) is True

        concurrent_result = await svc.consolidator.consolidate_now(preset, force=True)
        assert concurrent_result.status == "in_flight"

        release.set()
        result = await task1
        assert calls == 1
        assert result.status == "committed"
        assert result.facts_committed == 3
        assert result.viewer_updates_applied == 1
        # Each entry is 826 content bytes + 7 speaker bytes = 833 bytes.
        # Under the 8 KiB (8192 B) cap, 9 entries fit (7497 B) and 10 overflow (8330 B).
        assert result.consolidated_ids_marked == 9
        assert svc.short_term.count_pending(preset.id) == 1

        stored = svc.get_vault(preset.long_term_vault_id).list_memories()
        assert len(stored) == 3
        assert any(rec.importance == 5 for rec in stored)  # clamped from 99 -> 5

        profile = svc.get_vault(preset.long_term_vault_id).get_viewer_profile("bilibili", "v1")
        assert profile is not None
        assert profile.preferences == ["jazz"]
    finally:
        await svc.close()


async def test_consolidation_mcp_external_always_available_without_llm(tmp_path: Path) -> None:
    preset = _make_preset(short_term_max_kb=8)
    svc = MemoryService(tmp_path, llm_callback=None)
    try:
        for i in range(10):
            svc.record_interaction(
                preset,
                role="user",
                speaker="Viewer",
                content=f"hello {i} " + ("y" * 820),
                schedule_consolidation=True,
            )

        assert svc.consolidator.is_delegation_pending(preset.id) is True
        pending = await svc.get_pending_short_term(preset.id, limit=20)
        assert pending["total_pending"] == 10
        assert pending["delegation_pending"] is True

        ids = [item["id"] for item in pending["items"]]
        await svc.commit_long_term(
            preset.id,
            facts=[{"content": "External MCP summarized 10 messages."}],
            mark_consolidated_ids=ids,
        )
        assert svc.short_term.count_pending(preset.id) == 0
        assert svc.consolidator.is_delegation_pending(preset.id) is False
    finally:
        await svc.close()


async def test_consolidation_failure_and_malformed_output_keep_pending(tmp_path: Path) -> None:
    preset = _make_preset(short_term_max_kb=8)
    now_value = 100.0
    call_count = 0

    async def failing_llm(_pid: str, _entries: list[dict[str, Any]]) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("transient API outage")
        return "not-a-dict"

    short_term = ShortTermMemoryStore(tmp_path / "short_term")
    vault = LongTermVaultStore(tmp_path / "vault.db")
    consolidator = MemoryConsolidator(
        short_term,
        lambda _vid: vault,
        llm_callback=failing_llm,
        failure_backoff_seconds=30.0,
        clock=lambda: now_value,
    )
    try:
        for i in range(10):
            short_term.append_entry(preset.id, role="user", content=f"turn {i} " + ("z" * 820))

        res1 = await consolidator.consolidate_now(preset)
        assert res1.status == "failed"
        assert "outage" in (consolidator.last_error(preset.id) or "")
        assert short_term.count_pending(preset.id) == 10

        # Inside backoff window: maybe_schedule must skip.
        assert consolidator.maybe_schedule(preset) is None

        # After backoff window expires, malformed non-dict output also leaves entries pending.
        now_value += 31.0
        task = consolidator.maybe_schedule(preset)
        assert task is not None
        res2 = await task
        assert res2.status == "failed"
        assert short_term.count_pending(preset.id) == 10

        # Direct parser tolerance check.
        facts, updates = parse_consolidation_payload(
            {"facts": ["ok", {"content": ""}], "viewer_updates": "bad"}
        )
        assert facts == [{"content": "ok", "category": "fact", "importance": 3}]
        assert updates == []
    finally:
        await consolidator.close()
        short_term.close()
        vault.close()


def test_large_file_streaming_lore_ingestion_and_idempotency(tmp_path: Path) -> None:
    lore_file = tmp_path / "huge_world_lore.txt"
    target_bytes = 6 * 1024 * 1024  # 6 MiB synthetic document
    written = 0
    needle_line = "SECRET_ANCHOR: The Obsidian Spire awakens only during the crimson eclipse.\n"
    line_template = (
        "Chapter archive entry {:06d}: wandering scholars recorded tides and lanterns.\n"
    )
    with lore_file.open("w", encoding="utf-8") as fh:
        idx = 0
        while written < target_bytes:
            line = needle_line if idx == 40000 else line_template.format(idx)
            fh.write(line)
            written += len(line.encode("utf-8"))
            idx += 1

    store = LoreRAGStore(tmp_path / "lore.db")
    try:
        tracemalloc.start()
        try:
            count_first = store.ingest_text_file(
                lore_file,
                source_name="archive.txt",
                chunk_chars=800,
                overlap_chars=120,
                batch_size=32,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert count_first > 5000
        # Streaming ingestion must use far less Python RAM than the raw 6 MiB file.
        assert peak_bytes < target_bytes // 2

        # Re-ingesting the same source_name must replace idempotently without duplicating chunks.
        count_second = store.ingest_text_file(
            lore_file,
            source_name="archive.txt",
            chunk_chars=800,
            overlap_chars=120,
            batch_size=64,
        )
        assert count_second == count_first
        assert store.count_chunks("archive.txt") == count_first

        hits = store.search("Obsidian Spire crimson eclipse", top_k=3)
        assert len(hits) >= 1
        assert "SECRET_ANCHOR" in hits[0].content
    finally:
        store.close()


async def test_path_traversal_rejection_and_context_block(tmp_path: Path) -> None:
    svc = MemoryService(tmp_path)
    try:
        for bad_id in ["../evil", "..\\evil", "foo/bar", ".hidden", "CON", "a..b"]:
            with pytest.raises(ValueError):
                svc.get_vault(bad_id)
            with pytest.raises(ValueError):
                await svc.search_memory(bad_id, "test")

        for bad_preset in ["../evil", "..\\evil", "foo/bar", ".hidden", ""]:
            with pytest.raises(ValueError):
                svc.short_term.append_entry(bad_preset, role="user", content="x")
            with pytest.raises(ValueError):
                await svc.get_pending_short_term(bad_preset)
            with pytest.raises(ValueError):
                await svc.commit_long_term(bad_preset, facts=[])

        preset = _make_preset()
        svc.record_interaction(
            preset,
            role="user",
            speaker="Mia",
            platform="twitch",
            user_id="t_1",
            content="Do you remember my favorite song?",
            preferences=["synthwave"],
            schedule_consolidation=False,
        )
        svc.get_vault(preset.long_term_vault_id).add_memory(
            "Mia loves retro synthwave music.",
            category="preference",
            importance=5,
        )
        svc.lore.ingest_text(
            "Luna broadcasts from an orbital radio station above the clouds.",
            source_name="bio.md",
        )
        ctx = svc.build_context_block(
            preset.id,
            preset.long_term_vault_id,
            "synthwave orbital radio",
            platform="twitch",
            user_id="t_1",
        )
        assert "favorite song" in ctx["short_term_text"]
        assert "synthwave" in ctx["long_term_text"]
        assert "Mia (twitch)" in ctx["viewer_text"]
        assert "orbital radio station" in ctx["lore_text"]
    finally:
        await svc.close()
