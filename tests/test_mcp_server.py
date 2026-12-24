"""Tests for the OpenVTS-Live always-on MCP server (``mcp`` 2.x ``MCPServer``)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from starlette.applications import Starlette

from openvts_live.mcp_server import (
    ConfigAdminBackend,
    MemoryConsolidationBackend,
    PersonaEditProvider,
    RepositoryConfigAdminBackend,
    RepositoryPersonaEditProvider,
    RepositoryWorkspaceAssetBackend,
    StubConfigAdminBackend,
    StubMemoryBackend,
    StubPersonaEditProvider,
    StubTTSBackend,
    StubVTSBackend,
    StubWorkspaceAssetBackend,
    TTSBackend,
    VTSBackend,
    WorkspaceAssetBackend,
    create_mcp_server,
    create_streamable_http_app,
    run_stdio,
)
from openvts_live.models.assets import CharacterPreset, MBTIProfile, RolePersona
from openvts_live.models.config import MCPConfig
from openvts_live.storage.repository import AssetRepository

EXPECTED_TOOLS = {
    "vts_get_state",
    "vts_set_emotion",
    "vts_perform_action",
    "vts_set_parameters",
    "vts_list_parameters",
    "vts_trigger_hotkey",
    "vts_move_model",
    "tts_speak",
    "tts_stop",
    "tts_get_status",
    "memory_get_pending_short_term",
    "memory_commit_long_term",
    "memory_search",
    "memory_search_short_term",
    "memory_get_viewer_context",
    "persona_get_draft",
    "persona_update_fields",
    "config_get_llm",
    "config_update_llm",
    "config_test_llm",
    "preset_list",
    "preset_get",
    "preset_create",
    "preset_update",
    "preset_export",
    "persona_list",
    "persona_create",
    "voice_list_builtin_catalog",
    "voice_list",
    "voice_get",
    "voice_create",
    "voice_update",
    "voice_delete",
    "vault_list",
    "vault_create",
    "vault_list_facts",
    "vault_add_facts",
    "lore_add_document",
}


def _extract_payload(result: Any) -> dict[str, Any]:
    """Extract dict payload from a ``CallToolResult``."""
    assert not result.is_error
    if isinstance(result.structured_content, dict):
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


def test_stub_backends_satisfy_runtime_protocols() -> None:
    assert isinstance(StubVTSBackend(), VTSBackend)
    assert isinstance(StubTTSBackend(), TTSBackend)
    assert isinstance(StubMemoryBackend(), MemoryConsolidationBackend)
    assert isinstance(StubPersonaEditProvider(), PersonaEditProvider)
    assert isinstance(StubConfigAdminBackend(), ConfigAdminBackend)
    assert isinstance(StubWorkspaceAssetBackend(), WorkspaceAssetBackend)


def test_zero_print_calls_in_mcp_server_package() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "openvts_live" / "mcp_server"
    py_files = list(pkg_dir.glob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                is_print = isinstance(func, ast.Name) and func.id == "print"
                is_attr_print = isinstance(func, ast.Attribute) and func.attr == "print"
                assert not (is_print or is_attr_print), f"Found forbidden print() call in {py_file}"


async def test_tool_listing_and_schemas() -> None:
    server = create_mcp_server(config=MCPConfig(server_name="test-openvts"))
    tools = await server.list_tools()
    by_name = {tool.name: tool for tool in tools}

    assert set(by_name) == EXPECTED_TOOLS
    assert len(tools) == 38

    for tool in tools:
        assert tool.description
        assert tool.input_schema.get("type") == "object"

    emotion_schema = by_name["vts_set_emotion"].input_schema
    assert emotion_schema["required"] == ["emotion"]
    assert "EmotionName" in emotion_schema["$defs"]
    assert "happy" in emotion_schema["$defs"]["EmotionName"]["enum"]

    action_schema = by_name["vts_perform_action"].input_schema
    assert "ActionName" in action_schema["$defs"]
    assert "nod" in action_schema["$defs"]["ActionName"]["enum"]


async def test_vts_state_resource() -> None:
    vts = StubVTSBackend(model_name="TestAvatar")
    server = create_mcp_server(vts_backend=vts)

    resources = await server.list_resources()
    uris = {str(res.uri) for res in resources}
    assert "vts://state" in uris

    contents = await server.read_resource("vts://state")
    items = list(contents)
    assert len(items) == 1
    assert items[0].mime_type == "application/json"

    payload = json.loads(items[0].content)
    assert payload["connected"] is True
    assert payload["model_name"] == "TestAvatar"
    assert payload["active_emotion"] == "neutral"
    assert isinstance(payload["available_parameters"], list)
    assert isinstance(payload["hotkeys"], list)


async def test_vts_tools_end_to_end() -> None:
    vts = StubVTSBackend()
    server = create_mcp_server(vts_backend=vts)

    state = _extract_payload(await server.call_tool("vts_get_state", {}))
    assert state["connected"] is True
    assert state["active_emotion"] == "neutral"

    emo = _extract_payload(
        await server.call_tool(
            "vts_set_emotion",
            {"emotion": "happy", "intensity": 0.9, "duration": 2.5},
        )
    )
    assert emo == {"ok": True, "emotion": "happy", "intensity": 0.9, "duration": 2.5}

    act = _extract_payload(
        await server.call_tool(
            "vts_perform_action",
            {"action": "nod", "intensity": 0.6, "duration": 1.2, "repeat": 2},
        )
    )
    assert act == {"ok": True, "action": "nod", "intensity": 0.6, "duration": 1.2, "repeat": 2}

    params = _extract_payload(
        await server.call_tool(
            "vts_set_parameters",
            {"params": {"MouthOpen": 0.75, "FaceAngleX": 12.0}, "duration": 0.3, "hold": 1.5},
        )
    )
    assert params["ok"] is True
    assert params["applied"] == {"MouthOpen": 0.75, "FaceAngleX": 12.0}

    all_params = _extract_payload(
        await server.call_tool("vts_list_parameters", {"include_custom": True})
    )
    base_params = _extract_payload(
        await server.call_tool("vts_list_parameters", {"include_custom": False})
    )
    assert all_params["count"] > base_params["count"]
    assert any(p["name"] == "ParamBlush" for p in all_params["parameters"])
    assert not any(p["name"] == "ParamBlush" for p in base_params["parameters"])

    hk_ok = _extract_payload(
        await server.call_tool("vts_trigger_hotkey", {"hotkey_id_or_name": "Wave"})
    )
    assert hk_ok["ok"] is True
    assert hk_ok["hotkey_id"] == "hk_wave"

    hk_miss = _extract_payload(
        await server.call_tool("vts_trigger_hotkey", {"hotkey_id_or_name": "NonExistent"})
    )
    assert hk_miss["ok"] is False
    assert hk_miss["matched"] is False

    moved_rel = _extract_payload(
        await server.call_tool(
            "vts_move_model",
            {"x": 0.25, "y": -0.1, "rotation": 5.0, "relative": True},
        )
    )
    assert moved_rel["position"]["x"] == pytest.approx(0.25)
    assert moved_rel["position"]["y"] == pytest.approx(-0.1)
    assert moved_rel["position"]["rotation"] == pytest.approx(5.0)

    moved_abs = _extract_payload(
        await server.call_tool(
            "vts_move_model",
            {"x": 0.0, "y": 0.0, "rotation": 0.0, "size": 10.0, "relative": False},
        )
    )
    assert moved_abs["position"] == {"x": 0.0, "y": 0.0, "rotation": 0.0, "size": 10.0}

    # Resource reflects mutated state
    updated = json.loads(list(await server.read_resource("vts://state"))[0].content)
    assert updated["active_emotion"] == "happy"
    assert "nod" in updated["active_actions"]


async def test_tts_tools_end_to_end() -> None:
    tts = StubTTSBackend()
    server = create_mcp_server(tts_backend=tts)

    speak = _extract_payload(
        await server.call_tool(
            "tts_speak",
            {
                "text": "Hello stream!",
                "emotion": "happy",
                "voice": "default",
                "speed": 1.15,
                "interrupt": True,
                "wait_done": False,
            },
        )
    )
    assert speak["ok"] is True
    assert speak["text"] == "Hello stream!"
    assert speak["speed"] == pytest.approx(1.15)
    assert speak["utterance_id"].startswith("utt_")

    status = _extract_payload(await server.call_tool("tts_get_status", {}))
    assert status["speaking"] is True
    assert status["last_text"] == "Hello stream!"
    assert status["queue_size"] == 1

    stopped = _extract_payload(await server.call_tool("tts_stop", {"fade_ms": 200}))
    assert stopped == {"ok": True, "stopped": True, "fade_ms": 200}

    status_after = _extract_payload(await server.call_tool("tts_get_status", {}))
    assert status_after["speaking"] is False
    assert status_after["queue_size"] == 0
    assert status_after["stop_count"] == 1


async def test_memory_tools_end_to_end() -> None:
    memory = StubMemoryBackend(
        pending_by_preset={
            "alice": [
                {"id": "st_1", "text": "Viewer bob likes matcha latte"},
                {"id": "st_2", "text": "Alice promised to play indie RPG tonight"},
            ]
        }
    )
    server = create_mcp_server(memory_backend=memory)

    pending = _extract_payload(
        await server.call_tool(
            "memory_get_pending_short_term",
            {"preset_id": "alice", "limit": 10},
        )
    )
    assert pending["count"] == 2
    assert pending["total_pending"] == 2

    commit = _extract_payload(
        await server.call_tool(
            "memory_commit_long_term",
            {
                "preset_id": "alice",
                "facts": [{"summary": "Bob loves matcha latte", "topic": "viewer_pref"}],
                "viewer_updates": [{"viewer_id": "bob", "tags": ["matcha"]}],
                "mark_consolidated_ids": ["st_1"],
            },
        )
    )
    assert commit == {
        "ok": True,
        "preset_id": "alice",
        "vault_id": "alice",
        "facts_committed": 1,
        "viewer_updates_applied": 1,
        "consolidated_ids_marked": 1,
        "already_applied": False,
    }

    pending_after = _extract_payload(
        await server.call_tool("memory_get_pending_short_term", {"preset_id": "alice"})
    )
    assert pending_after["count"] == 1
    assert pending_after["items"][0]["id"] == "st_2"

    search = _extract_payload(
        await server.call_tool(
            "memory_search",
            {"vault_id": "alice", "query": "matcha", "top_k": 5},
        )
    )
    assert search["count"] == 1
    assert "matcha" in search["results"][0]["summary"].lower()


async def test_persona_tools_end_to_end() -> None:
    persona = StubPersonaEditProvider(
        {"id": "draft-1", "name": "小星", "traits": ["温柔"], "system_prompt": "夜聊主播"}
    )
    server = create_mcp_server(persona_backend=persona)

    initial = _extract_payload(await server.call_tool("persona_get_draft", {}))
    assert initial["id"] == "draft-1"
    assert initial["name"] == "小星"
    assert initial["traits"] == ["温柔"]
    assert initial["mbti"] is None

    updated = _extract_payload(
        await server.call_tool(
            "persona_update_fields",
            {
                "traits": ["温柔", "幽默", "温柔"],
                "vts_habits": ["微笑歪头"],
                "mbti": {"enabled": True, "ei": 28, "sn": 22, "tf": 20, "jp": 30},
                "mode": "merge",
            },
        )
    )
    assert updated["ok"] is True
    assert set(updated["updated_fields"]) == {"traits", "vts_habits", "mbti"}
    assert updated["draft"]["traits"] == ["温柔", "幽默"]
    assert updated["draft"]["system_prompt"] == "夜聊主播"
    assert updated["draft"]["mbti"]["ei"] == 28

    replaced = _extract_payload(
        await server.call_tool(
            "persona_update_fields",
            {
                "system_prompt": "新的设定",
                "traits": ["理性"],
                "mbti": {"enabled": False},
                "mode": "replace",
            },
        )
    )
    assert replaced["draft"]["system_prompt"] == "新的设定"
    assert replaced["draft"]["traits"] == ["理性"]
    assert replaced["draft"]["mbti"]["enabled"] is False
    assert replaced["draft"]["mbti"]["ei"] == 28

    after = _extract_payload(await server.call_tool("persona_get_draft", {}))
    assert after == replaced["draft"]


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("vts_set_emotion", {"emotion": "nonexistent_emotion"}),
        ("vts_set_emotion", {"emotion": "happy", "intensity": 1.5}),
        ("vts_set_emotion", {"emotion": "happy", "intensity": -0.1}),
        ("vts_perform_action", {"action": "backflip"}),
        ("vts_perform_action", {"action": "nod", "repeat": 0}),
        ("vts_perform_action", {"action": "nod", "duration": -0.5}),
        ("vts_set_parameters", {"params": {}}),
        ("vts_set_parameters", {"params": {"MouthOpen": 0.5}, "ease": "bounce"}),
        ("vts_trigger_hotkey", {"hotkey_id_or_name": "   "}),
        ("vts_move_model", {"rotation": 400.0}),
        ("tts_speak", {"text": "   "}),
        ("tts_speak", {"text": "hello", "speed": 3.0}),
        ("tts_stop", {"fade_ms": -1}),
        ("memory_get_pending_short_term", {"preset_id": "", "limit": 10}),
        ("memory_get_pending_short_term", {"preset_id": "alice", "limit": 0}),
        ("memory_commit_long_term", {"preset_id": "  ", "facts": []}),
        ("memory_search", {"vault_id": "alice", "query": "", "top_k": 5}),
        ("memory_search", {"vault_id": "alice", "query": "matcha", "top_k": 100}),
        ("memory_search_short_term", {"preset_id": "", "query": "matcha"}),
        ("memory_search_short_term", {"preset_id": "alice", "limit": 0}),
        ("memory_search_short_term", {"preset_id": "alice", "limit": 31}),
        ("memory_search_short_term", {"preset_id": "alice", "context_window": -1}),
        ("memory_search_short_term", {"preset_id": "alice", "context_window": 6}),
        (
            "memory_get_viewer_context",
            {"preset_id": "", "vault_id": "alice", "platform": "bilibili", "user_id": "u1"},
        ),
        (
            "memory_get_viewer_context",
            {"preset_id": "alice", "vault_id": "alice", "platform": " ", "user_id": "u1"},
        ),
        (
            "memory_get_viewer_context",
            {"preset_id": "alice", "vault_id": "alice", "platform": "bilibili", "user_id": " "},
        ),
        (
            "memory_get_viewer_context",
            {
                "preset_id": "alice",
                "vault_id": "alice",
                "platform": "bilibili",
                "user_id": "u1",
                "short_term_limit": 0,
            },
        ),
        (
            "memory_get_viewer_context",
            {
                "preset_id": "alice",
                "vault_id": "alice",
                "platform": "bilibili",
                "user_id": "u1",
                "short_term_limit": 31,
            },
        ),
    ],
)
async def test_invalid_inputs_rejected(tool_name: str, arguments: dict[str, Any]) -> None:
    server = create_mcp_server()
    with pytest.raises(ToolError):
        await server.call_tool(tool_name, arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"mbti": {"ei": 101}},
        {"mbti": {"ei": -1}},
        {"mbti": {"enabled": "yes"}},
        {"name": "   "},
    ],
)
async def test_persona_update_invalid_inputs_return_structured_errors(
    arguments: dict[str, Any],
) -> None:
    server = create_mcp_server()
    payload = _extract_payload(
        await server.call_tool("persona_update_fields", arguments)
    )
    assert payload["ok"] is False
    assert payload["error"]
    assert not payload["error"].startswith("Error executing tool")


def test_streamable_http_app_construction() -> None:
    cfg = MCPConfig(server_name="http-test", transport="streamable-http")
    server = create_mcp_server(config=cfg)
    app = create_streamable_http_app(server, host="127.0.0.1", streamable_http_path="/mcp")
    assert isinstance(app, Starlette)
    route_paths = {getattr(route, "path", "") for route in app.routes}
    assert "/mcp" in route_paths


def test_run_stdio_binds_logging_to_stderr_and_never_touches_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = create_mcp_server(config=MCPConfig(server_name="stdio-test", transport="stdio"))
    with patch.object(server, "run") as mock_run:
        run_stdio(server, log_level="INFO")
        mock_run.assert_called_once_with(transport="stdio")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Starting MCP server 'stdio-test' over stdio" in captured.err


def test_subprocess_import_and_setup_emits_zero_stdout_bytes() -> None:
    code = (
        "import sys\n"
        "from openvts_live.logging_setup import configure_logging\n"
        "from openvts_live.mcp_server import create_mcp_server\n"
        "configure_logging(level='DEBUG', stream=sys.stderr)\n"
        "srv = create_mcp_server()\n"
        "assert srv.name == 'openvts-live'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=True,
    )
    assert proc.stdout == b""


async def test_repository_persona_provider_persists_mcp_edits_to_disk(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    repo.save_persona(
        RolePersona(
            id="star",
            name="小星",
            system_prompt="夜聊主播",
            traits=["温柔"],
            mbti=MBTIProfile(enabled=True, ei=28, sn=22, tf=20, jp=30),
        )
    )
    provider = RepositoryPersonaEditProvider(repo)
    assert isinstance(provider, PersonaEditProvider)
    server = create_mcp_server(persona_backend=provider)

    initial = _extract_payload(await server.call_tool("persona_get_draft", {}))
    assert initial["id"] == "star"
    assert initial["name"] == "小星"
    assert initial["traits"] == ["温柔"]
    assert initial["mbti"] == {
        "enabled": True,
        "ei": 28,
        "sn": 22,
        "tf": 20,
        "jp": 30,
    }

    updated = _extract_payload(
        await server.call_tool(
            "persona_update_fields",
            {
                "system_prompt": "新增口癖",
                "traits": ["幽默", "温柔"],
                "vts_habits": ["歪头"],
                "mbti": {"ei": 80},
                "mode": "merge",
            },
        )
    )
    assert updated["ok"] is True
    assert set(updated["updated_fields"]) == {
        "system_prompt",
        "traits",
        "vts_habits",
        "mbti",
    }
    assert updated["draft"]["system_prompt"] == "夜聊主播\n\n新增口癖"
    assert updated["draft"]["traits"] == ["温柔", "幽默"]
    assert updated["draft"]["vts_habits"] == ["歪头"]
    assert updated["draft"]["mbti"]["ei"] == 80
    assert updated["draft"]["mbti"]["sn"] == 22

    reloaded = AssetRepository(tmp_path).get_persona("star")
    assert reloaded is not None
    assert reloaded.system_prompt == "夜聊主播\n\n新增口癖"
    assert reloaded.traits == ["温柔", "幽默"]
    assert reloaded.vts_habits == ["歪头"]
    assert reloaded.mbti == MBTIProfile(enabled=True, ei=80, sn=22, tf=20, jp=30)

    replaced = _extract_payload(
        await server.call_tool(
            "persona_update_fields",
            {
                "system_prompt": "新的设定",
                "traits": ["理性"],
                "mbti": {"enabled": False},
                "mode": "replace",
            },
        )
    )
    assert replaced["draft"]["system_prompt"] == "新的设定"
    assert replaced["draft"]["traits"] == ["理性"]
    assert replaced["draft"]["mbti"]["enabled"] is False
    assert replaced["draft"]["mbti"]["ei"] == 80

    disk_after_replace = AssetRepository(tmp_path).get_persona("star")
    assert disk_after_replace is not None
    assert disk_after_replace.system_prompt == "新的设定"
    assert disk_after_replace.traits == ["理性"]
    assert disk_after_replace.mbti == MBTIProfile(enabled=False, ei=80, sn=22, tf=20, jp=30)

    unchanged = _extract_payload(
        await server.call_tool("persona_update_fields", {"traits": ["理性"]})
    )
    assert unchanged["updated_fields"] == []
    assert _extract_payload(await server.call_tool("persona_get_draft", {})) == replaced["draft"]


async def test_repository_persona_provider_active_preset_and_empty_repo(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    provider = RepositoryPersonaEditProvider(repo)
    assert isinstance(provider, PersonaEditProvider)
    server = create_mcp_server(persona_backend=provider)

    blank = _extract_payload(await server.call_tool("persona_get_draft", {}))
    assert blank["id"] == "draft"
    assert blank["name"] == ""

    missing_name = _extract_payload(
        await server.call_tool("persona_update_fields", {"traits": ["元气"]})
    )
    assert missing_name["ok"] is False
    assert "name" in missing_name["error"] or "人设" in missing_name["error"]
    assert repo.list_personas() == []

    created = _extract_payload(
        await server.call_tool(
            "persona_update_fields",
            {"name": "新角色", "traits": ["元气"], "system_prompt": "初次见面"},
        )
    )
    assert created["ok"] is True
    assert created["updated_fields"] == ["name", "system_prompt", "traits"]
    personas = repo.list_personas()
    assert len(personas) == 1
    assert personas[0].name == "新角色"
    assert personas[0].traits == ["元气"]
    assert created["draft"]["id"] == personas[0].id

    repo.save_persona(RolePersona(id="alpha", name="A角色", system_prompt="A"))
    repo.save_persona(RolePersona(id="beta", name="B角色", system_prompt="B"))
    vault = repo.create_long_term_vault("active_vault")
    repo.save_preset(
        CharacterPreset(
            id="active_preset",
            name="当前预设",
            persona_id="beta",
            voice_pack_id="builtin_female",
            long_term_vault_id=vault.id,
        )
    )
    cfg = repo.load_config()
    cfg.active_preset_id = "active_preset"
    repo.save_config(cfg)

    active_provider = RepositoryPersonaEditProvider(repo)
    assert active_provider.get_persona_draft()["id"] == "beta"

    explicit = active_provider.get_draft(persona_id="alpha")
    assert explicit["id"] == "alpha"
    with pytest.raises(ValueError, match="找不到人设"):
        active_provider.get_draft(persona_id="missing")
    result = active_provider.update_fields({"traits": ["冷静"]}, persona_id="alpha")
    assert result["draft"]["id"] == "alpha"
    assert repo.get_persona("alpha").traits == ["冷静"]
    assert active_provider._persona_id is None
    assert active_provider.get_persona_draft()["id"] == "beta"

    default_result = active_provider.update_fields({"traits": ["稳重"]})
    assert default_result["draft"]["id"] == "beta"
    assert repo.get_persona("beta").traits == ["稳重"]
    assert active_provider._persona_id == "beta"


async def test_cli_mcp_passes_repository_persona_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openvts_live import cli as cli_mod
    from openvts_live import mcp_server as mcp_mod

    repo = AssetRepository(tmp_path)
    repo.save_persona(RolePersona(id="cli_star", name="小星", system_prompt="夜聊主播"))

    captured: dict[str, Any] = {}

    class _DummyMCPServer:
        name = "dummy-openvts-mcp"

        async def run_stdio_async(self) -> None:
            return

    def _fake_create_mcp_server(
        *,
        vts_backend: Any,
        tts_backend: Any = None,
        memory_backend: Any = None,
        persona_backend: Any = None,
        config_backend: Any = None,
        workspace_backend: Any = None,
        tts_tier: str = "low",
    ) -> _DummyMCPServer:
        captured["persona_backend"] = persona_backend
        captured["memory_backend"] = memory_backend
        captured["vts_backend"] = vts_backend
        captured["config_backend"] = config_backend
        captured["workspace_backend"] = workspace_backend
        captured["tts_tier"] = tts_tier
        return _DummyMCPServer()

    monkeypatch.setattr(mcp_mod, "create_mcp_server", _fake_create_mcp_server)

    rc = await cli_mod._run_mcp_command(
        transport="stdio",
        host="127.0.0.1",
        port=8765,
        vts_url="ws://127.0.0.1:8001",
        mock_vts=True,
        vts_profile=None,
        data_dir=tmp_path,
        headless_audio=True,
        no_subtitles=True,
    )
    assert rc == 0
    provider = captured["persona_backend"]
    assert isinstance(provider, RepositoryPersonaEditProvider)
    assert provider.get_persona_draft()["id"] == "cli_star"
    assert captured["memory_backend"] is not None
    assert isinstance(captured["config_backend"], RepositoryConfigAdminBackend)
    assert isinstance(captured["workspace_backend"], RepositoryWorkspaceAssetBackend)
    provider.update_fields({"traits": ["温柔"]})
    assert AssetRepository(tmp_path).get_persona("cli_star").traits == ["温柔"]
