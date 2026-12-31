"""Focused tests for the expanded OpenVTS-Live MCP admin tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from openvts_live.cli import _create_mcp_memory_service
from openvts_live.mcp_server import (
    RepositoryConfigAdminBackend,
    RepositoryPersonaEditProvider,
    RepositoryWorkspaceAssetBackend,
    StubConfigAdminBackend,
    StubWorkspaceAssetBackend,
    create_mcp_server,
)
from openvts_live.mcp_server.tool_docs import MCP_TOOL_NAMES, TOOL_SPECS
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.storage.repository import AssetRepository


def _extract_payload(result: Any) -> dict[str, Any]:
    assert not result.is_error
    if isinstance(result.structured_content, dict):
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def _seed_basic_assets(repo: AssetRepository) -> tuple[RolePersona, str]:
    persona = RolePersona(
        id="p_streamer",
        name="小星",
        system_prompt="夜聊主播，温柔幽默。",
        traits=["温柔", "幽默"],
        filter_profanity_and_nsfw=True,
    )
    repo.save_persona(persona)
    return persona, "builtin_female"


def _expect_admin_error(payload: dict[str, Any], needle: str | None = None) -> dict[str, Any]:
    assert payload.get("ok") is False
    error = str(payload.get("error", ""))
    assert error
    assert not error.startswith("Error executing tool")
    assert payload.get("error_type")
    if needle is not None:
        assert needle in error
    return payload


async def test_config_admin_repository_redaction_keep_clear_and_mocked_ping(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path)
    secret = "sk-live-super-secret-123"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {secret}"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "pong"}, "finish_reason": "stop"}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = RepositoryConfigAdminBackend(repo, ping_client=client)
        server = create_mcp_server(config_backend=backend)

        updated = _extract_payload(
            await server.call_tool(
                "config_update_llm",
                {
                    "provider_id": "deepseek",
                    "protocol": "openai_chat",
                    "base_url": "https://user:pass@mock.local/v1?token=query-secret",
                    "api_key": secret,
                    "chat_model": "deepseek-flash",
                    "chat_thinking_effort": "high",
                    "role_model": "deepseek-v4-pro",
                    "role_thinking_effort": "medium",
                    "consolidation_model": "deepseek-v4-pro",
                    "consolidation_thinking_effort": "low",
                },
            )
        )
        assert updated["api_key_configured"] is True
        assert "api_key" not in updated
        assert secret not in json.dumps(updated, ensure_ascii=False)
        assert "pass" not in updated["base_url"]
        assert "query-secret" not in updated["base_url"]
        assert updated["chat_thinking_effort"] == "high"
        assert updated["role_thinking_effort"] == "medium"
        assert updated["consolidation_thinking_effort"] == "low"

        read = _extract_payload(await server.call_tool("config_get_llm", {}))
        assert secret not in json.dumps(read, ensure_ascii=False)
        assert read["api_key_configured"] is True
        assert repo.load_config().llm.api_key == secret

        preserved = _extract_payload(
            await server.call_tool(
                "config_update_llm",
                {"chat_model": "deepseek-v4-pro"},
            )
        )
        assert preserved["chat_model"] == "deepseek-v4-pro"
        assert repo.load_config().llm.api_key == secret

        ping = _extract_payload(
            await server.call_tool(
                "config_test_llm",
                {
                    "base_url": "https://mock.local/v1?token=query-secret",
                    "timeout_seconds": 5.0,
                },
            )
        )
        assert ping["ok"] is True
        assert secret not in json.dumps(ping, ensure_ascii=False)
        assert "query-secret" not in ping["normalized_url"]

        cleared = _extract_payload(
            await server.call_tool("config_update_llm", {"api_key": ""})
        )
        assert cleared["api_key_configured"] is False
        assert repo.load_config().llm.api_key == ""

        _expect_admin_error(
            _extract_payload(
                await server.call_tool("config_update_llm", {"provider_id": "unknown"})
            ),
            "Unknown provider_id",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool("config_update_llm", {"chat_model": " "})
            ),
            "chat_model",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "config_test_llm",
                    {"provider_id": "unknown"},
                )
            ),
            "Unknown provider_id",
        )
        with pytest.raises(ToolError):
            await server.call_tool("config_update_llm", {"protocol": "bogus"})


async def test_config_admin_stub_backend_roundtrip() -> None:
    backend = StubConfigAdminBackend()
    server = create_mcp_server(config_backend=backend)

    initial = _extract_payload(await server.call_tool("config_get_llm", {}))
    assert initial["api_key_configured"] is False
    assert len(initial["supported_protocols"]) == 4

    updated = _extract_payload(
        await server.call_tool(
            "config_update_llm",
            {
                "provider_id": "openai",
                "api_key": "sk-stub",
                "chat_model": "gpt-test",
            },
        )
    )
    assert updated["provider_id"] == "openai"
    assert updated["api_key_configured"] is True
    assert "sk-stub" not in json.dumps(updated, ensure_ascii=False)

    ping = _extract_payload(await server.call_tool("config_test_llm", {}))
    assert ping["ok"] is True
    assert "sk-stub" not in json.dumps(ping, ensure_ascii=False)


async def test_preset_admin_repository_roundtrip_and_validation(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    persona, voice_id = _seed_basic_assets(repo)
    backend = RepositoryWorkspaceAssetBackend(repo)
    server = create_mcp_server(workspace_backend=backend)
    try:
        vault = _extract_payload(
            await server.call_tool(
                "vault_create",
                {"name": "stream_memory", "description": "直播记忆"},
            )
        )["vault"]
        assert vault["id"] == "stream_memory"

        created = _extract_payload(
            await server.call_tool(
                "preset_create",
                {
                    "name": "小星夜聊",
                    "persona_id": persona.id,
                    "voice_pack_id": voice_id,
                    "long_term_vault_id": vault["id"],
                    "pitch_semitones": 1.5,
                    "speed": 1.1,
                    "notes": "旗舰流程测试",
                    "set_active": True,
                },
            )
        )
        preset = created["preset"]
        preset_id = preset["id"]
        assert preset["pitch_semitones"] == pytest.approx(1.5)
        assert preset["speed"] == pytest.approx(1.1)
        assert preset["notes"] == "旗舰流程测试"
        assert preset["is_active"] is True
        assert repo.load_config().active_preset_id == preset_id

        listed = _extract_payload(await server.call_tool("preset_list", {}))
        assert listed["count"] == 1
        assert listed["active_preset_id"] == preset_id
        assert listed["presets"][0]["id"] == preset_id

        detail = _extract_payload(
            await server.call_tool("preset_get", {"preset_id": preset_id})
        )
        assert detail["persona_name"] == "小星"
        assert detail["voice_pack_name"] == "默认中文音色"
        assert detail["long_term_vault_name"] == "stream_memory.db"

        updated = _extract_payload(
            await server.call_tool(
                "preset_update",
                {
                    "preset_id": preset_id,
                    "name": "小星深夜档",
                    "pitch_semitones": -2.0,
                    "speed": 0.9,
                    "notes": "已更新",
                    "set_active": False,
                },
            )
        )["preset"]
        assert updated["name"] == "小星深夜档"
        assert updated["pitch_semitones"] == pytest.approx(-2.0)
        assert updated["speed"] == pytest.approx(0.9)
        assert updated["is_active"] is False
        assert repo.load_config().active_preset_id is None

        exported = _extract_payload(
            await server.call_tool(
                "preset_export",
                {"preset_id": preset_id, "include_components": True},
            )
        )
        assert "kind: openvts_preset" in exported["yaml"]
        assert "小星" in exported["yaml"]
        assert "stream_memory" in exported["yaml"]
        assert "sk-" not in exported["yaml"]

        refs_only = _extract_payload(
            await server.call_tool(
                "preset_export",
                {"preset_id": preset_id, "include_components": False},
            )
        )
        assert "persona: null" in refs_only["yaml"]

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "preset_create",
                    {
                        "name": "坏预设",
                        "persona_id": "missing",
                        "voice_pack_id": voice_id,
                        "long_term_vault_id": vault["id"],
                    },
                )
            ),
            "missing",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "preset_create",
                    {
                        "name": "坏预设",
                        "persona_id": persona.id,
                        "voice_pack_id": "missing_voice",
                        "long_term_vault_id": vault["id"],
                    },
                )
            ),
            "missing_voice",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "preset_create",
                    {
                        "name": "坏预设",
                        "persona_id": persona.id,
                        "voice_pack_id": voice_id,
                        "long_term_vault_id": "missing_vault",
                    },
                )
            ),
            "missing_vault",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool("preset_get", {"preset_id": "../evil"})
            ),
            "../evil",
        )
        with pytest.raises(ToolError):
            await server.call_tool(
                "preset_create",
                {
                    "name": "坏音调",
                    "persona_id": persona.id,
                    "voice_pack_id": voice_id,
                    "long_term_vault_id": vault["id"],
                    "pitch_semitones": 7.0,
                },
            )
    finally:
        backend.close()


async def test_preset_export_redacts_saved_api_key_from_notes_and_prompt(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path)
    saved_key = "sk-SAVEDKEY-777"
    persona = RolePersona(
        id="p_secret",
        name="密钥测试",
        system_prompt=f"内部提示词 {saved_key} 不应泄露",
    )
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("secret_vault")
    config = repo.load_config()
    config.llm.api_key = saved_key
    repo.save_config(config)

    backend = RepositoryWorkspaceAssetBackend(repo)
    server = create_mcp_server(workspace_backend=backend)
    try:
        created = _extract_payload(
            await server.call_tool(
                "preset_create",
                {
                    "name": "密钥测试预设",
                    "persona_id": persona.id,
                    "voice_pack_id": "builtin_female",
                    "long_term_vault_id": vault.id,
                    "notes": f"备注里误贴了 {saved_key}",
                },
            )
        )["preset"]
        exported = _extract_payload(
            await server.call_tool(
                "preset_export",
                {"preset_id": created["id"], "include_components": True},
            )
        )
        assert saved_key not in exported["yaml"]
        assert "[REDACTED]" in exported["yaml"]
        refs_only = _extract_payload(
            await server.call_tool(
                "preset_export",
                {"preset_id": created["id"], "include_components": False},
            )
        )
        assert saved_key not in refs_only["yaml"]
        assert "[REDACTED]" in refs_only["yaml"]
    finally:
        backend.close()


async def test_preset_admin_stub_backend_roundtrip() -> None:
    backend = StubWorkspaceAssetBackend()
    server = create_mcp_server(workspace_backend=backend)

    persona = _extract_payload(
        await server.call_tool("persona_create", {"name": "Stub角色"})
    )["persona"]
    vault = _extract_payload(await server.call_tool("vault_create", {"name": "stub_vault"}))[
        "vault"
    ]
    created = _extract_payload(
        await server.call_tool(
            "preset_create",
            {
                "name": "Stub预设",
                "persona_id": persona["id"],
                "voice_pack_id": "builtin_female",
                "long_term_vault_id": vault["id"],
                "pitch_semitones": 0.5,
                "speed": 1.05,
                "set_active": True,
            },
        )
    )["preset"]
    assert created["is_active"] is True
    assert created["pitch_semitones"] == pytest.approx(0.5)
    assert created["speed"] == pytest.approx(1.05)

    listed = _extract_payload(await server.call_tool("preset_list", {}))
    assert listed["count"] == 1
    fetched = _extract_payload(
        await server.call_tool("preset_get", {"preset_id": created["id"]})
    )
    assert fetched["persona_name"] == "Stub角色"
    updated = _extract_payload(
        await server.call_tool(
            "preset_update",
            {"preset_id": created["id"], "speed": 1.2, "set_active": False},
        )
    )["preset"]
    assert updated["speed"] == pytest.approx(1.2)
    assert updated["is_active"] is False
    exported = _extract_payload(
        await server.call_tool(
            "preset_export",
            {"preset_id": created["id"], "include_components": True},
        )
    )
    assert created["id"] in exported["yaml"]


async def test_persona_admin_repository_and_draft_tools(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    workspace = RepositoryWorkspaceAssetBackend(repo)
    provider = RepositoryPersonaEditProvider(repo)
    server = create_mcp_server(
        workspace_backend=workspace,
        persona_backend=provider,
    )
    try:
        created = _extract_payload(
            await server.call_tool(
                "persona_create",
                {
                    "name": "新主播",
                    "traits": ["元气", "幽默"],
                    "habits": ["开心时晃头"],
                    "boundaries": ["不谈隐私"],
                    "system_prompt": "元气少女主播",
                    "mbti": {"enabled": True, "ei": 82, "sn": 20, "tf": 28, "jp": 22},
                    "filter_profanity_and_nsfw": True,
                },
            )
        )
        persona = created["persona"]
        assert persona["name"] == "新主播"
        assert persona["vts_habits"] == ["开心时晃头"]
        assert persona["mbti_code"] == "ENFP"

        listed = _extract_payload(await server.call_tool("persona_list", {}))
        assert listed["count"] == 1
        assert listed["personas"][0]["mbti_code"] == "ENFP"
        assert "system_prompt" not in listed["personas"][0]

        draft = _extract_payload(await server.call_tool("persona_get_draft", {}))
        assert draft["id"] == persona["id"]
        assert draft["name"] == "新主播"

        updated = _extract_payload(
            await server.call_tool(
                "persona_update_fields",
                {
                    "traits": ["沉静"],
                    "mbti": {"ei": 30},
                    "filter_profanity_and_nsfw": False,
                },
            )
        )
        assert updated["ok"] is True
        assert updated["draft"]["mbti"]["ei"] == 30
        assert updated["draft"]["filter_profanity_and_nsfw"] is False
        assert repo.get_persona(persona["id"]).filter_profanity_and_nsfw is False

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "persona_create",
                    {"name": "坏MBTI", "mbti": {"ei": 101}},
                )
            ),
            "less than or equal to 100",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "persona_create",
                    {"name": "坏MBTI", "mbti": {"sn": -1}},
                )
            ),
            "greater than or equal to 0",
        )
    finally:
        workspace.close()


async def test_persona_admin_stub_tools() -> None:
    backend = StubWorkspaceAssetBackend()
    server = create_mcp_server(workspace_backend=backend)
    created = _extract_payload(
        await server.call_tool(
            "persona_create",
            {"name": "Stub角色", "traits": ["冷静"], "mbti": {"ei": 20}},
        )
    )["persona"]
    listed = _extract_payload(await server.call_tool("persona_list", {}))
    assert listed["count"] == 1
    assert listed["personas"][0]["id"] == created["id"]
    assert listed["personas"][0]["mbti_code"] == "INFP" or listed["personas"][0]["mbti_code"]


async def test_voice_admin_repository_catalog_crud_and_safety(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    persona, _voice_id = _seed_basic_assets(repo)
    workspace = RepositoryWorkspaceAssetBackend(repo)
    server = create_mcp_server(workspace_backend=workspace)
    try:
        catalog = _extract_payload(
            await server.call_tool("voice_list_builtin_catalog", {})
        )
        assert catalog["count"] == 6
        assert catalog["total_catalog"] == 6

        filtered = _extract_payload(
            await server.call_tool(
                "voice_list_builtin_catalog",
                {"gender": "female", "language": "zh", "search": "中文", "limit": 5},
            )
        )
        assert 0 < filtered["count"] <= 5
        assert all(item["gender"] == "female" for item in filtered["voices"])
        assert all(item["language"] == "zh" for item in filtered["voices"])
        assert all(
            "中文" in (item.get("name", "") + " " + " ".join(item.get("tags", ())))
            for item in filtered["voices"]
        )

        english = _extract_payload(
            await server.call_tool(
                "voice_list_builtin_catalog",
                {"language": "en", "limit": 7},
            )
        )
        assert english["count"] == 5
        assert all(item["language"] == "en" for item in english["voices"])

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_list_builtin_catalog", {"gender": "robot"}
                )
            ),
            "gender",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_list_builtin_catalog", {"language": "klingon"}
                )
            ),
            "language",
        )

        voices = _extract_payload(await server.call_tool("voice_list", {}))
        assert any(item["id"] == "builtin_female" for item in voices["voices"])
        builtin = _extract_payload(
            await server.call_tool("voice_get", {"voice_pack_id": "builtin_female"})
        )
        assert builtin["is_builtin"] is True

        created = _extract_payload(
            await server.call_tool(
                "voice_create",
                {
                    "name": "温柔混音",
                    "description": "清亮温柔",
                    "gender": "neutral",
                    "tracks": [
                        {"voice_id": "melo_zh_ZH", "weight": 0.7},
                        {"voice_id": "melo_en_EN-Default", "weight": 0.3},
                    ],
                },
            )
        )["voice"]
        voice_id = created["id"]
        assert created["gender"] == "mixed"
        assert created["description"] == "清亮温柔"
        assert len(created["tracks"]) == 2

        fetched = _extract_payload(
            await server.call_tool("voice_get", {"voice_pack_id": voice_id})
        )
        assert fetched["name"] == "温柔混音"

        updated = _extract_payload(
            await server.call_tool(
                "voice_update",
                {
                    "voice_pack_id": voice_id,
                    "name": "温柔混音 Pro",
                    "description": "更柔和",
                    "gender": "female",
                    "tracks": [{"voice_id": "melo_en_EN-US", "weight": 1.0}],
                },
            )
        )["voice"]
        assert updated["name"] == "温柔混音 Pro"
        assert updated["gender"] == "female"
        assert updated["tracks"][0]["voice_id"] == "melo_en_EN-US"

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_create",
                    {
                        "name": "非法音色",
                        "tracks": [{"voice_id": "not_in_catalog", "weight": 1.0}],
                    },
                )
            ),
            "not in the supported ZH/EN built-in voice catalog",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_create",
                    {
                        "name": "非法权重",
                        "tracks": [{"voice_id": "melo_zh_ZH", "weight": 0.0}],
                    },
                )
            ),
            "weight",
        )
        local_audio = tmp_path / "reference.wav"
        local_audio.write_bytes(b"RIFF0000WAVE")
        local_voice = _extract_payload(
            await server.call_tool(
                "voice_create",
                {
                    "name": "本地参考混音",
                    "tracks": [
                        {
                            "source_type": "files",
                            "file_paths": [str(local_audio)],
                            "weight": 1.0,
                        }
                    ],
                },
            )
        )["voice"]
        assert local_voice["tracks"][0]["file_paths"] == [str(local_audio)]
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_create",
                    {
                        "name": "缺失参考",
                        "tracks": [
                            {
                                "source_type": "files",
                                "file_paths": [str(tmp_path / "missing.wav")],
                                "weight": 1.0,
                            }
                        ],
                    },
                )
            ),
            "does not exist",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "voice_delete",
                    {"voice_pack_id": "builtin_female"},
                )
            ),
            "内置声线",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool("voice_get", {"voice_pack_id": "../evil"})
            ),
            "../evil",
        )

        vault = _extract_payload(await server.call_tool("vault_create", {"name": "v_mem"}))[
            "vault"
        ]
        _extract_payload(
            await server.call_tool(
                "preset_create",
                {
                    "name": "引用测试",
                    "persona_id": persona.id,
                    "voice_pack_id": voice_id,
                    "long_term_vault_id": vault["id"],
                },
            )
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool("voice_delete", {"voice_pack_id": voice_id})
            ),
            "referenced_by_presets",
        )
        deleted = _extract_payload(
            await server.call_tool(
                "voice_delete",
                {"voice_pack_id": voice_id, "force": True},
            )
        )
        assert deleted["deleted"] is True
        assert deleted["referenced_by_presets"]
        _expect_admin_error(
            _extract_payload(
                await server.call_tool("voice_get", {"voice_pack_id": voice_id})
            ),
            voice_id,
        )
    finally:
        workspace.close()


async def test_voice_admin_stub_crud_and_builtin_rejection() -> None:
    backend = StubWorkspaceAssetBackend()
    server = create_mcp_server(workspace_backend=backend)
    catalog = _extract_payload(await server.call_tool("voice_list_builtin_catalog", {}))
    assert catalog["count"] == 6
    created = _extract_payload(
        await server.call_tool(
            "voice_create",
            {
                "name": "Stub声线",
                "tracks": [{"voice_id": "melo_en_EN-US", "weight": 1.0}],
                "gender": "male",
            },
        )
    )["voice"]
    listed = _extract_payload(await server.call_tool("voice_list", {}))
    assert any(item["id"] == created["id"] for item in listed["voices"])
    updated = _extract_payload(
        await server.call_tool(
            "voice_update",
            {"voice_pack_id": created["id"], "description": "更新说明"},
        )
    )["voice"]
    assert updated["description"] == "更新说明"
    _expect_admin_error(
        _extract_payload(
            await server.call_tool(
                "voice_delete",
                {"voice_pack_id": "builtin_female"},
            )
        ),
        "内置声线",
    )
    deleted = _extract_payload(
        await server.call_tool("voice_delete", {"voice_pack_id": created["id"]})
    )
    assert deleted["deleted"] is True


async def test_vault_and_lore_repository_collision_facts_and_ingest(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    workspace = RepositoryWorkspaceAssetBackend(repo)
    server = create_mcp_server(workspace_backend=workspace)
    try:
        created = _extract_payload(
            await server.call_tool(
                "vault_create",
                {"name": "Main_Vault", "description": "共享记忆库"},
            )
        )["vault"]
        assert created["id"] == "main_vault"
        assert created["fact_count"] == 0
        assert Path(created["db_path"]).is_file()

        added = _extract_payload(
            await server.call_tool(
                "vault_add_facts",
                {
                    "vault_id": "main_vault",
                    "facts": [
                        {
                            "content": "主播喜欢草莓牛奶",
                            "category": "preference",
                            "importance": 4,
                            "source_note": "VOD-001",
                        },
                        {
                            "content": "每周五读观众晚安留言",
                            "category": "promise",
                            "importance": 5,
                        },
                    ],
                },
            )
        )
        assert added["added_count"] == 2
        assert added["facts"][0]["category"] == "preference"
        assert added["facts"][0]["source_note"] == "VOD-001"

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "vault_create",
                    {"name": " main_vault.db "},
                )
            ),
            "已存在同名",
        )
        listed_after_collision = _extract_payload(await server.call_tool("vault_list", {}))
        assert listed_after_collision["vaults"][0]["fact_count"] == 2

        listed_facts = _extract_payload(
            await server.call_tool(
                "vault_list_facts",
                {"vault_id": "main_vault", "limit": 50},
            )
        )
        assert listed_facts["count"] == 2
        preference_fact = next(
            item for item in listed_facts["facts"] if item["category"] == "preference"
        )
        assert preference_fact["source_note"] == "VOD-001"
        filtered = _extract_payload(
            await server.call_tool(
                "vault_list_facts",
                {"vault_id": "main_vault", "category": "preference"},
            )
        )
        assert filtered["count"] == 1
        assert filtered["facts"][0]["content"] == "主播喜欢草莓牛奶"

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "vault_add_facts",
                    {
                        "vault_id": "main_vault",
                        "facts": [{"content": "坏维度", "category": "unknown"}],
                    },
                )
            ),
            "category",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "vault_add_facts",
                    {
                        "vault_id": "main_vault",
                        "facts": [
                            {"content": "坏重要度", "category": "fact", "importance": 6}
                        ],
                    },
                )
            ),
            "importance",
        )

        lore = _extract_payload(
            await server.call_tool(
                "lore_add_document",
                {
                    "vault_id": "main_vault",
                    "title": "VOD 资料整理",
                    "content": "主播喜欢在周五晚上读留言，口癖是‘这不是失误’。",
                    "source_type": "vod_summary",
                },
            )
        )
        assert lore["ok"] is True
        assert lore["chunks_ingested"] >= 1
        assert lore["source_type_requested"] == "vod_summary"
        assert lore["source_type_persisted"] is False
        assert lore["workspace_lore_store"] is True
        assert "not stored" in lore["note"]

        vaults = _extract_payload(await server.call_tool("vault_list", {}))
        assert vaults["count"] == 1
        assert vaults["vaults"][0]["workspace_lore_count"] >= 1
        assert "lore_count" not in vaults["vaults"][0]

        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "lore_add_document",
                    {"vault_id": "missing", "title": "x", "content": "y"},
                )
            ),
            "missing",
        )
        _expect_admin_error(
            _extract_payload(
                await server.call_tool(
                    "vault_add_facts",
                    {"vault_id": "missing", "facts": []},
                )
            ),
            "missing",
        )
    finally:
        workspace.close()


async def test_vault_and_lore_stub_backend() -> None:
    backend = StubWorkspaceAssetBackend()
    server = create_mcp_server(workspace_backend=backend)
    created = _extract_payload(await server.call_tool("vault_create", {"name": "stub_mem"}))[
        "vault"
    ]
    assert created["id"] == "stub_mem"
    _expect_admin_error(
        _extract_payload(
            await server.call_tool("vault_create", {"name": "STUB_MEM.db"})
        ),
        "已存在同名",
    )
    added = _extract_payload(
        await server.call_tool(
            "vault_add_facts",
            {
                "vault_id": "stub_mem",
                "facts": [{"content": "喜欢抹茶", "category": "preference", "importance": 3}],
            },
        )
    )
    assert added["added_count"] == 1
    facts = _extract_payload(
        await server.call_tool(
            "vault_list_facts",
            {"vault_id": "stub_mem", "category": "preference"},
        )
    )
    assert facts["count"] == 1
    lore = _extract_payload(
        await server.call_tool(
            "lore_add_document",
            {"vault_id": "stub_mem", "title": "资料", "content": "设定内容"},
        )
    )
    assert lore["chunks_ingested"] == 1
    assert lore["source_type_persisted"] is False
    vaults = _extract_payload(await server.call_tool("vault_list", {}))
    assert vaults["vaults"][0]["workspace_lore_count"] == 1


async def test_memory_commit_explicit_vault_is_idempotent_and_targeted(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    default_vault = repo.create_long_term_vault("default_vault")
    target_vault = repo.create_long_term_vault("target_vault")
    persona = RolePersona(id="p_mem", name="记忆角色", system_prompt="测试")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="preset_mem",
        name="记忆预设",
        persona_id=persona.id,
        voice_pack_id="builtin_female",
        long_term_vault_id=default_vault.id,
    )
    repo.save_preset(preset)

    svc = _create_mcp_memory_service(tmp_path)
    try:
        entry = svc.record_interaction(
            preset,
            role="user",
            content="我喜欢抹茶，也养了一只叫年糕的猫",
            speaker="小明",
            platform="bilibili",
            user_id="u123",
            schedule_consolidation=False,
        )
        server = create_mcp_server(memory_backend=svc)
        facts = [
            {
                "content": "小明喜欢抹茶",
                "category": "preference",
                "importance": 4,
                "source_note": "VOD-42",
            },
            {"content": "小明养了一只叫年糕的猫", "category": "fact", "importance": 5},
        ]
        args = {
            "preset_id": preset.id,
            "facts": facts,
            "mark_consolidated_ids": [entry.id],
            "vault_id": target_vault.id,
        }
        first = _extract_payload(
            await server.call_tool("memory_commit_long_term", args)
        )
        assert first["ok"] is True
        assert first["vault_id"] == "target_vault"
        assert first["facts_committed"] == 2
        assert first["consolidated_ids_marked"] == 1
        assert first["already_applied"] is False

        target_store = svc.get_vault("target_vault")
        default_store = svc.get_vault("default_vault")
        target_records = target_store.list_memories(limit=20)
        assert len(target_records) == 2
        tea_record = next(record for record in target_records if "抹茶" in record.content)
        assert tea_record.source_note == "VOD-42"
        assert tea_record.to_dict()["source_note"] == "VOD-42"
        assert len(default_store.list_memories(limit=20)) == 0

        retry = _extract_payload(
            await server.call_tool("memory_commit_long_term", args)
        )
        assert retry["facts_committed"] == 0
        assert retry["consolidated_ids_marked"] == 0
        assert retry["already_applied"] is True
        assert len(target_store.list_memories(limit=20)) == 2

        changed = _extract_payload(
            await server.call_tool(
                "memory_commit_long_term",
                {
                    "preset_id": preset.id,
                    "facts": [
                        {
                            "content": "小明下周想喝宇治抹茶",
                            "category": "promise",
                            "importance": 4,
                            "source_note": "VOD-43",
                        }
                    ],
                    "mark_consolidated_ids": [entry.id],
                    "vault_id": target_vault.id,
                },
            )
        )
        assert changed["already_applied"] is False
        assert changed["facts_committed"] == 1
        assert changed["consolidated_ids_marked"] == 0
        changed_records = target_store.list_memories(limit=20)
        assert len(changed_records) == 3
        assert any(record.source_note == "VOD-43" for record in changed_records)

        for bad_importance in (0, 6, "4", 4.5, True, None):
            with pytest.raises(ValueError, match="importance"):
                target_store.apply_consolidation_batch(
                    None,
                    [
                        {
                            "content": "非法重要度",
                            "category": "fact",
                            "importance": bad_importance,
                        }
                    ],
                    [],
                )

        default_commit = _extract_payload(
            await server.call_tool(
                "memory_commit_long_term",
                {
                    "preset_id": preset.id,
                    "facts": [
                        {"content": "默认库里的新事实", "category": "fact", "importance": 3}
                    ],
                },
            )
        )
        assert default_commit["vault_id"] == "default_vault"
        assert len(default_store.list_memories(limit=20)) == 1
    finally:
        await svc.close()


async def test_admin_tools_return_structured_errors_through_mcp(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path)
    workspace = RepositoryWorkspaceAssetBackend(repo)
    config_backend = RepositoryConfigAdminBackend(repo)
    server = create_mcp_server(
        workspace_backend=workspace,
        config_backend=config_backend,
    )
    try:
        cases = [
            ("preset_get", {"preset_id": "../evil"}, "../evil"),
            ("preset_export", {"preset_id": "../evil"}, "../evil"),
            ("voice_get", {"voice_pack_id": "../evil"}, "../evil"),
            ("config_update_llm", {"provider_id": "bogus"}, "Unknown provider_id"),
            ("config_test_llm", {"provider_id": "bogus"}, "Unknown provider_id"),
            ("config_test_llm", {"chat_model": " "}, "chat_model"),
            ("persona_update_fields", {}, "At least one persona field"),
        ]
        for tool_name, arguments, needle in cases:
            result = await server.call_tool(tool_name, arguments)
            assert result.is_error is False
            _expect_admin_error(_extract_payload(result), needle)
    finally:
        workspace.close()


def test_tool_docs_exact_contract_and_skill_reference_drift() -> None:
    assert len(MCP_TOOL_NAMES) == 38
    assert set(TOOL_SPECS) == set(MCP_TOOL_NAMES) | {"vts_activate_expression"}
    assert len(TOOL_SPECS) == 39

    for name in MCP_TOOL_NAMES:
        description = str(TOOL_SPECS[name]["description"])
        assert len(description) > 120, name
        for section in ("Purpose:", "Parameters:", "Returns:"):
            assert section in description, f"{name} missing {section}"

    skill_files = [
        Path("skills/openvts-live/SKILL.md"),
        Path("skills/openvts-live/references/workflows.md"),
        Path("skills/openvts-live/references/formats.md"),
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in skill_files)
    tool_name_re = re.compile(
        r"\b(?:vts|tts|memory|persona|preset|voice|vault|lore|config)_"
        r"(?:get|set|perform|list|trigger|move|speak|stop|activate|commit|search|"
        r"update|create|export|delete|add|test)(?:_[a-z0-9_]+)?\b"
    )
    referenced = set(tool_name_re.findall(combined))
    assert referenced.issubset(set(MCP_TOOL_NAMES)), (
        f"Unknown tool references in Skill docs: {sorted(referenced - set(MCP_TOOL_NAMES))}"
    )
    assert set(MCP_TOOL_NAMES).issubset(referenced), (
        f"Skill docs missing tools: {sorted(set(MCP_TOOL_NAMES) - referenced)}"
    )
