"""Tests for local short-term fast search, viewer context, 7 memory dimensions, and inspector UI."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

import pytest

from openvts_live.llm.agent import build_default_stage_tools
from openvts_live.mcp_server import (
    MemoryConsolidationBackend,
    StubMemoryBackend,
    create_mcp_server,
)
from openvts_live.memory import (
    MEMORY_CATEGORIES,
    LongTermVaultStore,
    MemoryService,
    ShortTermMemoryStore,
    memory_category_color,
    memory_category_label,
    normalize_memory_category,
    parse_consolidation_payload,
)
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.runtime.orchestrator import _CONSOLIDATION_SYSTEM_PROMPT
from openvts_live.storage.repository import AssetRepository


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _extract_payload(result: Any) -> dict[str, Any]:
    assert not result.is_error
    if isinstance(result.structured_content, dict):
        return result.structured_content
    import json

    return json.loads(result.content[0].text)


def _make_preset(preset_id: str = "streamer_preset") -> CharacterPreset:
    return CharacterPreset(
        id=preset_id,
        name="小星直播",
        persona_id="star",
        voice_pack_id="builtin_female",
        long_term_vault_id="shared_vault",
        short_term_max_kb=8,
    )


def test_search_entries_cjk_case_filters_and_context_window(tmp_path: Path) -> None:
    store = ShortTermMemoryStore(tmp_path / "short_term")
    try:
        store.append_entry(
            "p1",
            role="user",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            content="今天喝了抹茶拿铁",
        )
        store.append_entry("p1", role="assistant", speaker="小星", content="听起来不错")
        store.append_entry(
            "p1",
            role="user",
            speaker="Bob",
            platform="bilibili",
            user_id="u2",
            content="我也喜欢 Matcha Latte",
        )
        store.append_entry("p1", role="assistant", speaker="小星", content="那就一起喝")
        store.append_entry(
            "p1",
            role="user",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            content="明天继续聊这个",
        )
        store.append_entry(
            "p1",
            role="user",
            speaker="Charlie",
            platform="douyin",
            user_id="u3",
            content="完全无关的消息",
        )

        cjk = store.search_entries("p1", query="抹茶", context_window=2)
        assert [item["content"] for item in cjk] == [
            "今天喝了抹茶拿铁",
            "听起来不错",
            "我也喜欢 Matcha Latte",
        ]
        assert [item["is_match"] for item in cjk] == [True, False, False]
        assert all(isinstance(item["is_match"], bool) for item in cjk)

        ascii_case = store.search_entries("p1", query="matcha", context_window=1)
        assert [item["content"] for item in ascii_case] == [
            "听起来不错",
            "我也喜欢 Matcha Latte",
            "那就一起喝",
        ]
        assert [item["is_match"] for item in ascii_case] == [False, True, False]

        by_speaker = store.search_entries("p1", speaker="ali", context_window=0)
        assert [item["content"] for item in by_speaker] == [
            "今天喝了抹茶拿铁",
            "明天继续聊这个",
        ]
        assert all(item["is_match"] for item in by_speaker)

        by_viewer = store.search_entries(
            "p1",
            user_id="u1",
            platform="bilibili",
            context_window=0,
        )
        assert [item["content"] for item in by_viewer] == [
            "今天喝了抹茶拿铁",
            "明天继续聊这个",
        ]
        assert store.search_entries("p1", user_id="u1", platform="douyin") == []
        assert store.search_entries("p1", query="不存在的词", context_window=2) == []

        recent = store.search_entries("p1", limit=2, context_window=0)
        assert [item["content"] for item in recent] == ["明天继续聊这个", "完全无关的消息"]
        assert all(item["is_match"] for item in recent)

        blank_filters = store.search_entries(
            "p1",
            query="喝",
            user_id="",
            platform="   ",
            context_window=0,
        )
        assert [item["content"] for item in blank_filters] == [
            "今天喝了抹茶拿铁",
            "那就一起喝",
        ]
    finally:
        store.close()


def test_search_entries_dedupe_escaping_caps_and_truncation(tmp_path: Path) -> None:
    store = ShortTermMemoryStore(tmp_path / "short_term")
    try:
        for idx in range(1, 6):
            store.append_entry("p1", role="user", speaker=f"S{idx}", content=f"turn {idx}")
        store.append_entry("p1", role="user", speaker="S1", content="match one")
        store.append_entry("p1", role="user", speaker="S3", content="match two")

        windowed = store.search_entries("p1", query="match", context_window=2)
        assert len(windowed) == 4
        assert sum(1 for item in windowed if item["is_match"]) == 2
        contents = [item["content"] for item in windowed]
        assert contents == ["turn 4", "turn 5", "match one", "match two"]

        store.append_entry("p1", role="user", content="100%完成")
        store.append_entry("p1", role="user", content="100X完成")
        percent = store.search_entries("p1", query="100%", context_window=0)
        assert [item["content"] for item in percent] == ["100%完成"]

        store.append_entry("p1", role="user", content="a_b 标识")
        store.append_entry("p1", role="user", content="axb 标识")
        underscore = store.search_entries("p1", query="a_b", context_window=0)
        assert [item["content"] for item in underscore] == ["a_b 标识"]

        store.append_entry("p1", role="user", content="back\\slash")
        assert len(store.search_entries("p1", query="back\\slash", context_window=0)) == 1
    finally:
        store.close()

    capped = ShortTermMemoryStore(tmp_path / "capped")
    try:
        for idx in range(40):
            capped.append_entry("p1", role="user", speaker="A", content=f"durable match {idx}")
        result = capped.search_entries("p1", query="durable", limit=100, context_window=0)
        assert len(result) == 30
        assert sum(1 for item in result if item["is_match"]) == 30
        assert [item["content"] for item in result][-1] == "durable match 39"

        one = capped.search_entries("p1", query="durable", limit=1, context_window=99)
        assert sum(1 for item in one if item["is_match"]) == 1
        assert len(one) == 6
        assert [item["is_match"] for item in one] == [False, False, False, False, False, True]

        zero_limit = capped.search_entries("p1", query="durable", limit=0, context_window=0)
        assert len(zero_limit) == 1
        assert zero_limit[0]["content"] == "durable match 39"
    finally:
        capped.close()

    truncated = ShortTermMemoryStore(tmp_path / "truncated")
    try:
        long_content = "长" * 350
        truncated.append_entry("p1", role="user", content=long_content)
        rows = truncated.search_entries("p1", query="长", context_window=0)
        assert len(rows) == 1
        assert len(rows[0]["content"]) <= 300
        assert rows[0]["content"].endswith("…")
    finally:
        truncated.close()


async def test_memory_service_search_short_term_and_viewer_context(tmp_path: Path) -> None:
    preset = _make_preset()
    role = RolePersona(id="star", name="小星", system_prompt="主播")
    repo = AssetRepository(tmp_path)
    repo.save_persona(role)
    repo.create_long_term_vault("shared_vault")
    repo.save_preset(preset)

    svc = MemoryService(tmp_path)
    try:
        svc.register_preset(preset)
        svc.record_interaction(
            preset,
            role="user",
            content="我喜欢抹茶和吉他",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            preferences=["抹茶"],
            schedule_consolidation=False,
        )
        svc.record_interaction(
            preset,
            role="assistant",
            content="我也喜欢抹茶",
            speaker="小星",
            schedule_consolidation=False,
        )
        svc.record_interaction(
            preset,
            role="user",
            content="Bob 喜欢篮球",
            speaker="Bob",
            platform="bilibili",
            user_id="u2",
            schedule_consolidation=False,
        )
        svc.record_interaction(
            preset,
            role="user",
            content="下次还聊抹茶",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            schedule_consolidation=False,
        )
        vault = svc.get_vault(preset.long_term_vault_id)
        vault.add_memory("Alice 喜欢抹茶拿铁", category="preference", importance=4)
        vault.add_memory("Alice 会弹吉他", category="fact", importance=3)
        vault.add_memory("Bob 喜欢篮球", category="preference", importance=2)
        vault.upsert_viewer_interaction(
            "bilibili",
            "u1",
            nickname="Alice",
            preferences=["抹茶"],
            notes="晚间常客",
            increment_count=False,
        )

        searched = await svc.search_short_term(
            preset.id,
            query="抹茶",
            platform="bilibili",
            limit=5,
            context_window=1,
        )
        assert searched["preset_id"] == preset.id
        assert searched["query"] == "抹茶"
        assert searched["matched_count"] == 2
        assert searched["count"] == len(searched["items"])
        assert any(item["is_match"] for item in searched["items"])
        assert any(item["is_match"] is False for item in searched["items"])

        context = await svc.get_viewer_context(
            preset.id,
            preset.long_term_vault_id,
            "bilibili",
            "u1",
            short_term_limit=2,
        )
        assert set(context) == {"viewer_profile", "recent_utterances", "related_facts"}
        assert context["viewer_profile"] is not None
        assert context["viewer_profile"]["nickname"] == "Alice"
        assert context["viewer_profile"]["platform"] == "bilibili"
        assert [item["content"] for item in context["recent_utterances"]] == [
            "我喜欢抹茶和吉他",
            "下次还聊抹茶",
        ]
        assert all(item["user_id"] == "u1" for item in context["recent_utterances"])
        related_contents = [item["content"] for item in context["related_facts"]]
        assert len(related_contents) <= 5
        assert any("抹茶" in content for content in related_contents[:2])

        empty = await svc.get_viewer_context(
            preset.id,
            preset.long_term_vault_id,
            "bilibili",
            "nobody",
        )
        assert empty == {
            "viewer_profile": None,
            "recent_utterances": [],
            "related_facts": [],
        }

        with pytest.raises(ValueError):
            await svc.search_short_term("../evil", query="抹茶")
        with pytest.raises(ValueError):
            await svc.get_viewer_context("../evil", preset.long_term_vault_id, "bilibili", "u1")
    finally:
        await svc.close()


async def test_mcp_and_agent_register_17_tools_and_fast_memory(tmp_path: Path) -> None:
    preset = _make_preset()
    repo = AssetRepository(tmp_path)
    repo.save_persona(RolePersona(id="star", name="小星", system_prompt="主播"))
    repo.create_long_term_vault("shared_vault")
    repo.save_preset(preset)

    svc = MemoryService(tmp_path)
    try:
        svc.register_preset(preset)
        svc.record_interaction(
            preset,
            role="user",
            content="Alice 今晚聊抹茶",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            schedule_consolidation=False,
        )
        svc.get_vault(preset.long_term_vault_id).add_memory(
            "Alice 喜欢抹茶",
            category="preference",
            importance=4,
        )

        server = create_mcp_server(memory_backend=svc)
        tools = await server.list_tools()
        names = {tool.name for tool in tools}
        assert len(tools) == 38
        assert {"memory_search_short_term", "memory_get_viewer_context"}.issubset(names)

        short = _extract_payload(
            await server.call_tool(
                "memory_search_short_term",
                {
                    "preset_id": preset.id,
                    "query": "抹茶",
                    "speaker": "Alice",
                    "platform": "bilibili",
                    "limit": 5,
                    "context_window": 1,
                },
            )
        )
        assert short["matched_count"] == 1
        assert short["items"][0]["content"] == "Alice 今晚聊抹茶"
        assert short["items"][0]["is_match"] is True

        viewer = _extract_payload(
            await server.call_tool(
                "memory_get_viewer_context",
                {
                    "preset_id": preset.id,
                    "vault_id": preset.long_term_vault_id,
                    "platform": "bilibili",
                    "user_id": "u1",
                    "short_term_limit": 4,
                },
            )
        )
        assert viewer["viewer_profile"] is not None
        assert viewer["recent_utterances"][0]["content"] == "Alice 今晚聊抹茶"
        assert any("抹茶" in fact["content"] for fact in viewer["related_facts"])

        registry = build_default_stage_tools(memory_backend=svc)
        tool_names = {definition.name for definition in registry.list_definitions()}
        assert {"memory_search_short_term", "memory_get_viewer_context"}.issubset(tool_names)
        agent_short = await registry.invoke(
            "memory_search_short_term",
            {"preset_id": preset.id, "query": "Alice"},
        )
        assert agent_short["matched_count"] >= 1
        agent_viewer = await registry.invoke(
            "memory_get_viewer_context",
            {
                "preset_id": preset.id,
                "vault_id": preset.long_term_vault_id,
                "platform": "bilibili",
                "user_id": "u1",
            },
        )
        assert agent_viewer["viewer_profile"]["user_id"] == "u1"
        with pytest.raises(ValueError):
            await registry.invoke("memory_search_short_term", {"preset_id": ""})
        with pytest.raises(ValueError):
            await registry.invoke(
                "memory_get_viewer_context",
                {
                    "preset_id": preset.id,
                    "vault_id": preset.long_term_vault_id,
                    "platform": "",
                    "user_id": "u1",
                },
            )
    finally:
        await svc.close()

    stub = StubMemoryBackend(
        pending_by_preset={
            "p1": [
                {"id": "s1", "role": "user", "speaker": "Bob", "platform": "bilibili",
                 "user_id": "u2", "content": "before"},
                {"id": "s2", "role": "user", "speaker": "Bob", "platform": "bilibili",
                 "user_id": "u2", "content": "Matcha time"},
                {"id": "s3", "role": "assistant", "speaker": "小星", "platform": "",
                 "user_id": "", "content": "after"},
            ]
        },
        long_term_by_preset={
            "shared_vault": [{"content": "Bob likes matcha", "category": "preference"}]
        },
        viewer_profiles_by_vault={
            "shared_vault": [
                {
                    "platform": "bilibili",
                    "user_id": "u2",
                    "nickname": "Bob",
                    "preferences": ["matcha"],
                    "notes": "夜猫子",
                }
            ]
        },
    )
    assert isinstance(stub, MemoryConsolidationBackend)
    stub_short = await stub.search_short_term(
        "p1",
        query="matcha",
        platform="bilibili",
        user_id="u2",
        context_window=1,
    )
    assert [item["id"] for item in stub_short["items"]] == ["s1", "s2", "s3"]
    assert [item["is_match"] for item in stub_short["items"]] == [False, True, False]
    stub_viewer = await stub.get_viewer_context(
        "p1",
        "shared_vault",
        "bilibili",
        "u2",
    )
    assert stub_viewer["viewer_profile"]["nickname"] == "Bob"
    assert len(stub_viewer["recent_utterances"]) == 2
    assert len(stub_viewer["related_facts"]) == 1
    stub_blank_filters = await stub.search_short_term(
        "p1",
        query="matcha",
        user_id="",
        platform="   ",
        context_window=0,
    )
    assert [item["id"] for item in stub_blank_filters["items"]] == ["s2"]
    stub_id_only = await stub.search_short_term("p1", query="s1", context_window=0)
    assert stub_id_only["matched_count"] == 0

    no_needle_stub = StubMemoryBackend(
        long_term_by_preset={"v": [{"content": "unrelated fact"}]}
    )
    no_needle_context = await no_needle_stub.get_viewer_context(
        "p1",
        "v",
        "bilibili",
        "nobody",
    )
    assert no_needle_context == {
        "viewer_profile": None,
        "recent_utterances": [],
        "related_facts": [],
    }

    default_server = create_mcp_server()
    default_short = _extract_payload(
        await default_server.call_tool("memory_search_short_term", {"preset_id": "empty"})
    )
    assert default_short["count"] == 0
    default_viewer = _extract_payload(
        await default_server.call_tool(
            "memory_get_viewer_context",
            {
                "preset_id": "empty",
                "vault_id": "empty",
                "platform": "bilibili",
                "user_id": "u1",
            },
        )
    )
    assert default_viewer == {
        "viewer_profile": None,
        "recent_utterances": [],
        "related_facts": [],
    }


async def test_memory_categories_strict_roundtrip_context_and_prompt(tmp_path: Path) -> None:
    assert MEMORY_CATEGORIES == (
        ("fact", "事实", "#0067c0"),
        ("preference", "偏好", "#7c3aed"),
        ("event", "事件", "#0891b2"),
        ("relationship", "关系", "#ec4899"),
        ("topic", "话题", "#059669"),
        ("gag", "直播间梗", "#d97706"),
        ("promise", "承诺待办", "#e11d48"),
    )
    for key, label, color in MEMORY_CATEGORIES:
        assert normalize_memory_category(key) == key
        assert normalize_memory_category(f"  {label}  ") == key
        assert normalize_memory_category(key.upper()) == key
        assert memory_category_label(key) == label
        assert memory_category_label(label) == label
        assert memory_category_color(key) == color
    for bad in ("", "  ", "unknown", "偏好设置"):
        with pytest.raises(ValueError):
            normalize_memory_category(bad)
        with pytest.raises(ValueError):
            memory_category_label(bad)

    repo = AssetRepository(tmp_path / "repo")
    vault = repo.create_long_term_vault("shared_vault")
    for idx, (key, _label, _color) in enumerate(MEMORY_CATEGORIES, start=1):
        repo.add_vault_fact(
            vault.id,
            f"事实内容 {key}",
            category=key,
            importance=idx if idx <= 5 else 5,
        )
    stored = repo.list_vault_facts(vault.id)
    assert {item["category"] for item in stored} == {key for key, _, _ in MEMORY_CATEGORIES}
    with pytest.raises(ValueError):
        repo.add_vault_fact(vault.id, "非法维度", category="viewer")

    store = LongTermVaultStore(tmp_path / "vault.db")
    try:
        for key, _label, _color in MEMORY_CATEGORIES:
            record = store.add_memory(f"记录 {key}", category=key, importance=3)
            assert record.category == key
        with pytest.raises(ValueError):
            store.add_memory("非法", category="note")
    finally:
        store.close()

    parsed_facts, _updates = parse_consolidation_payload(
        {
            "facts": [
                {"content": "中文维度", "category": "话题", "importance": 4},
                *[
                    {"content": f"条目 {key}", "category": key, "importance": 2}
                    for key, _, _ in MEMORY_CATEGORIES
                ],
            ]
        }
    )
    assert parsed_facts[0]["category"] == "topic"
    assert {fact["category"] for fact in parsed_facts[1:]} == {
        key for key, _, _ in MEMORY_CATEGORIES
    }
    with pytest.raises(ValueError):
        parse_consolidation_payload(
            {"facts": [{"content": "非法", "category": "summary", "importance": 3}]}
        )

    preset = _make_preset()
    repo.save_persona(RolePersona(id="star", name="小星", system_prompt="主播"))
    repo.save_preset(preset)
    svc = MemoryService(tmp_path / "svc")
    try:
        svc.register_preset(preset)
        await svc.commit_long_term(
            preset.id,
            facts=[
                {"content": "大家正在聊周末歌单", "category": "topic", "importance": 4},
                {"content": "主播答应周末唱新歌", "category": "promise", "importance": 5},
            ],
        )
        context = svc.build_context_block(
            preset.id,
            preset.long_term_vault_id,
            "周末歌单",
        )
        assert "- [话题·重要4] 大家正在聊周末歌单" in context["long_term_text"]
        assert "- [承诺待办·重要5] 主播答应周末唱新歌" in context["long_term_text"]
        with pytest.raises(ValueError):
            await svc.commit_long_term(
                preset.id,
                facts=[{"content": "非法", "category": "unknown", "importance": 3}],
            )
    finally:
        await svc.close()

    params = inspect.signature(MemoryService.build_context_block).parameters
    assert params["short_term_limit"].default == 12
    assert params["long_term_top_k"].default == 5
    assert params["lore_top_k"].default == 3

    for key, label, _color in MEMORY_CATEGORIES:
        assert key in _CONSOLIDATION_SYSTEM_PROMPT
        assert label in _CONSOLIDATION_SYSTEM_PROMPT
    assert "40" in _CONSOLIDATION_SYSTEM_PROMPT
    assert "topic=" in _CONSOLIDATION_SYSTEM_PROMPT
    assert "gag=" in _CONSOLIDATION_SYSTEM_PROMPT
    assert "promise=" in _CONSOLIDATION_SYSTEM_PROMPT
    assert "[]" in _CONSOLIDATION_SYSTEM_PROMPT


def test_list_vault_facts_escapes_like_wildcards(tmp_path: Path) -> None:
    from openvts_live.memory.store import _escape_like

    assert _escape_like("a\\b%c_d") == "a\\\\b\\%c\\_d"

    repo = AssetRepository(tmp_path / "vault_wildcards")
    vault = repo.create_long_term_vault("wild_vault")
    repo.add_vault_fact(vault.id, "完成度 100% 的主线")
    repo.add_vault_fact(vault.id, "完成度 100X 的主线")
    repo.add_vault_fact(vault.id, "变量 a_b 已确认")
    repo.add_vault_fact(vault.id, "变量 axb 已确认")

    percent = repo.list_vault_facts(vault.id, query="100%")
    assert [item["content"] for item in percent] == ["完成度 100% 的主线"]
    underscore = repo.list_vault_facts(vault.id, query="a_b")
    assert [item["content"] for item in underscore] == ["变量 a_b 已确认"]

    decoy = repo.create_long_term_vault("decoy_vault")
    repo.add_vault_fact(decoy.id, "完成度 100X 的主线")
    repo.add_vault_fact(decoy.id, "变量 axb 已确认")
    assert repo.list_vault_facts(decoy.id, query="100%") == []
    assert repo.list_vault_facts(decoy.id, query="a_b") == []


def test_vault_inspector_dimension_pills_and_manual_add(qt_app, tmp_path: Path) -> None:
    del qt_app
    from PySide6.QtWidgets import QLabel

    from openvts_live.ui.widgets.asset_dialogs import VaultInspectorDialog
    from openvts_live.ui.window import VaultLibraryPage

    repo = AssetRepository(tmp_path / "ui_data")
    vault = repo.create_long_term_vault("dimension_vault", "维度演示库")
    seed = [
        ("事实内容", "fact", 3),
        ("偏好内容", "preference", 4),
        ("事件内容", "event", 2),
        ("关系内容", "relationship", 3),
        ("话题内容", "topic", 5),
        ("直播间梗内容", "gag", 1),
        ("承诺内容", "promise", 5),
    ]
    for content, category, importance in seed:
        repo.add_vault_fact(vault.id, content, category=category, importance=importance)
    repo.save_persona(RolePersona(id="star", name="小星", system_prompt="主播"))
    repo.save_preset(_make_preset())

    dialog = VaultInspectorDialog(repo, vault)
    try:
        assert set(dialog.dimension_pills) == {
            "all",
            *(key for key, _, _ in MEMORY_CATEGORIES),
        }
        assert dialog.dimension_pills["all"].text() == "全部 7"
        for key, label, _color in MEMORY_CATEGORIES:
            assert dialog.dimension_pills[key].text() == f"{label} 1"
        assert dialog.facts_list.count() == 7

        dialog.dimension_pills["topic"].click()
        assert dialog.facts_list.count() == 1
        topic_item = dialog.facts_list.item(0)
        assert topic_item.data(257) == "topic"
        assert topic_item.data(258) == 5
        assert "话题" in topic_item.text()
        row_widget = dialog.facts_list.itemWidget(topic_item)
        assert row_widget is not None
        label_texts = [label.text() for label in row_widget.findChildren(QLabel)]
        assert "话题" in label_texts
        assert "重要 5" in label_texts
        assert "话题内容" in label_texts
        badge = next(label for label in row_widget.findChildren(QLabel) if label.text() == "话题")
        assert "#059669" in badge.styleSheet()

        dialog.dimension_pills["all"].click()
        assert dialog.facts_list.count() == 7

        changes: list[int] = []
        dialog.changed.connect(lambda: changes.append(1))
        dialog.new_fact_input.setText("新承诺待办")
        dialog.new_fact_category_combo.setCurrentIndex(
            dialog.new_fact_category_combo.findData("promise")
        )
        dialog.new_fact_importance_combo.setCurrentIndex(
            dialog.new_fact_importance_combo.findData(5)
        )
        dialog.add_fact_btn.click()
        assert dialog.new_fact_input.text() == ""
        assert changes
        facts = repo.list_vault_facts(vault.id)
        added = next(item for item in facts if item["content"] == "新承诺待办")
        assert added["category"] == "promise"
        assert added["importance"] == 5
        assert dialog.dimension_pills["all"].text() == "全部 8"
        assert dialog.dimension_pills["promise"].text() == "承诺待办 2"
        assert dialog.facts_list.count() == 8

        assert [
            dialog.new_fact_importance_combo.itemData(i)
            for i in range(dialog.new_fact_importance_combo.count())
        ] == [1, 2, 3, 4, 5]
        for content, category, importance in (
            ("手动话题", "topic", 4),
            ("手动直播间梗", "gag", 2),
        ):
            dialog.new_fact_input.setText(content)
            dialog.new_fact_category_combo.setCurrentIndex(
                dialog.new_fact_category_combo.findData(category)
            )
            dialog.new_fact_importance_combo.setCurrentIndex(
                dialog.new_fact_importance_combo.findData(importance)
            )
            dialog.add_fact_btn.click()
        stored_manual = {
            item["content"]: (item["category"], item["importance"])
            for item in repo.list_vault_facts(vault.id)
        }
        assert stored_manual["手动话题"] == ("topic", 4)
        assert stored_manual["手动直播间梗"] == ("gag", 2)
        assert dialog.dimension_pills["topic"].text() == "话题 2"
        assert dialog.dimension_pills["gag"].text() == "直播间梗 2"

        assert dialog.add_fact("手动事件", category="event", importance=1) is True
        assert dialog.dimension_pills["event"].text() == "事件 2"
        with pytest.raises(ValueError):
            dialog.add_fact("非法", category="unknown")

        dialog.dimension_pills["promise"].click()
        assert dialog.facts_list.count() == 2
        assert {dialog.facts_list.item(i).data(257) for i in range(2)} == {"promise"}
    finally:
        dialog.close()

    page = VaultLibraryPage(repo)
    cards = page.gallery.cards()
    assert len(cards) == 1
    card = cards[0]
    assert card.width() == 268
    assert card.height() == 184
    assert any("事实 11 条" in badge for badge in card.badges)
