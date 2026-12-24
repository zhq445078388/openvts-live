"""Tests for local WebDebugServer, OBS subtitle route, and CLI init/web commands."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

from openvts_live.cli import _build_parser, _run_mcp_command, _run_web_command, main
from openvts_live.models.config import AppConfig, VTSConfig, load_app_config
from openvts_live.web import WebDebugServer


def _tcp_can_connect(host: str, port: int, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def _send_raw_http(host: str, port: int, raw_request: bytes) -> tuple[int, str]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(raw_request)
        await writer.drain()
        data = await asyncio.wait_for(reader.read(), timeout=3.0)
    finally:
        writer.close()
        with contextlib.suppress(ConnectionError, OSError):
            await writer.wait_closed()
    text = data.decode("utf-8", errors="replace")
    status_line = text.split("\r\n", 1)[0]
    status_code = int(status_line.split(" ", 2)[1])
    return status_code, text


async def test_web_debug_console_and_obs_subtitle_routes() -> None:
    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        subtitle_host="127.0.0.1",
        subtitle_port=9123,
    )
    async with server:
        assert server.is_running
        assert server.actual_port is not None and server.actual_port > 0
        async with httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
            root_resp = await client.get("/")
            assert root_resp.status_code == 200
            assert "text/html" in root_resp.headers["content-type"]
            body = root_resp.text
            # 100% offline: zero external HTTP(S) CDN references.
            assert "http://" not in body
            assert "https://" not in body
            assert "/obs-subtitle" in body
            for label in ("neutral", "happy", "surprised", "shy", "angry"):
                assert label in body
            for label in ("nod", "shake", "sway_lr", "bounce_ud"):
                assert label in body

            sub_resp = await client.get("/obs-subtitle")
            assert sub_resp.status_code == 200
            assert "text/html" in sub_resp.headers["content-type"]
            assert "ws://127.0.0.1:9123" in sub_resp.text
            assert "subtitle-box" in sub_resp.text

            override_resp = await client.get("/obs-subtitle?font_size=36&max_width=900")
            assert override_resp.status_code == 200
            assert "font-size: 36px !important;" in override_resp.text
            assert "max-width: 900px !important;" in override_resp.text

            # Out-of-bounds and invalid values are safely clamped or ignored.
            clamp_resp = await client.get("/obs-subtitle?font_size=999&max_width=10")
            assert clamp_resp.status_code == 200
            assert "font-size: 96px !important;" in clamp_resp.text
            assert "max-width: 320px !important;" in clamp_resp.text

            bad_resp = await client.get(
                "/obs-subtitle?font_size=<script>alert(1)</script>&max_width=abc"
            )
            assert bad_resp.status_code == 200
            assert "<script>alert(1)</script>" not in bad_resp.text
            assert "obs-query-overrides" not in bad_resp.text


async def test_api_status_redacts_secrets_and_never_leaks_keys() -> None:
    secret_key = "sk-verysecretvalue123456"

    async def status_provider() -> dict[str, Any]:
        return {
            "vts_connected": True,
            "api_key": secret_key,
            "api_key_configured": True,
            "nested": {
                "authorization": "Bearer topsecret-bearer-token",
                "endpoint": "https://example.com/v1?api_key=querysecret&ok=1",
                "note": f"oops leaked {secret_key}",
            },
        }

    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        subtitle_port=8765,
        status_provider=status_provider,
    )
    async with server, httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
        resp = await client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["subtitle_ws_url"] == "ws://127.0.0.1:8765"
        status = data["status"]
        assert status["vts_connected"] is True
        assert status["api_key_configured"] is True
        assert status["api_key"] == "[REDACTED]"
        assert status["nested"]["authorization"] == "[REDACTED]"
        assert "querysecret" not in json.dumps(data)
        assert secret_key not in json.dumps(data)
        assert "topsecret-bearer-token" not in json.dumps(data)


async def test_api_action_dispatch_and_http_validation_errors() -> None:
    recorded: list[dict[str, Any]] = []

    async def action_handler(payload: dict[str, Any]) -> dict[str, Any]:
        recorded.append(payload)
        return {"handled": payload["action"]}

    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        action_handler=action_handler,
        max_header_bytes=2048,
        max_body_bytes=512,
    )
    async with server:
        async with httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
            for payload in (
                {"action": "emotion", "emotion": "happy"},
                {"action": "motion", "name": "nod"},
                {"action": "speak", "text": "你好世界"},
                {"action": "stop"},
                {"action": "message", "user": "观众A", "text": "晚上好"},
            ):
                resp = await client.post("/api/action", json=payload)
                assert resp.status_code == 200
                data = resp.json()
                assert data == {"ok": True, "result": {"handled": payload["action"]}}

            assert [item["action"] for item in recorded] == [
                "emotion",
                "motion",
                "speak",
                "stop",
                "message",
            ]

            # Malformed JSON -> 400
            bad_json = await client.post(
                "/api/action",
                content=b"{not valid json",
                headers={"Content-Type": "application/json"},
            )
            assert bad_json.status_code == 400

            # Non-object JSON -> 400
            list_json = await client.post("/api/action", json=["emotion"])
            assert list_json.status_code == 400

            # Unsupported action -> 400
            unsupported = await client.post("/api/action", json={"action": "shell_exec"})
            assert unsupported.status_code == 400

            # Oversized body -> 413
            oversized = await client.post(
                "/api/action",
                json={"action": "speak", "text": "x" * 1024},
            )
            assert oversized.status_code == 413

            # Wrong method -> 405
            wrong_method_get = await client.get("/api/action")
            assert wrong_method_get.status_code == 405
            assert wrong_method_get.headers["allow"] == "POST"

            wrong_method_post = await client.post("/api/status")
            assert wrong_method_post.status_code == 405
            assert wrong_method_post.headers["allow"] == "GET"

            # Unknown route -> 404
            missing = await client.get("/does-not-exist")
            assert missing.status_code == 404

        # Oversized headers -> 413
        assert server.actual_port is not None
        huge_headers = (
            b"GET /api/status HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"X-Pad: " + b"a" * 3000 + b"\r\n\r\n"
        )
        code, _ = await _send_raw_http("127.0.0.1", server.actual_port, huge_headers)
        assert code == 413


async def test_auth_token_enforcement_and_non_loopback_requirement() -> None:
    with pytest.raises(ValueError, match="auth_token"):
        WebDebugServer(host="0.0.0.0", port=0)

    # Non-loopback with token is permitted to construct.
    non_loopback = WebDebugServer(host="0.0.0.0", port=0, auth_token="remote-secret")
    assert not non_loopback.is_running

    async def action_handler(payload: dict[str, Any]) -> dict[str, Any]:
        return {"ok_action": payload["action"]}

    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        auth_token="s3cr3t-token",
        action_handler=action_handler,
    )
    async with server, httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
        unauth = await client.post("/api/action", json={"action": "stop"})
        assert unauth.status_code == 401
        assert unauth.headers["www-authenticate"] == "Bearer"

        wrong = await client.post(
            "/api/action",
            json={"action": "stop"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong.status_code == 401

        ok = await client.post(
            "/api/action",
            json={"action": "stop"},
            headers={"Authorization": "Bearer s3cr3t-token"},
        )
        assert ok.status_code == 200
        assert ok.json() == {"ok": True, "result": {"ok_action": "stop"}}


async def test_stop_releases_port_with_no_dangling_tasks() -> None:
    baseline = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
    server = WebDebugServer(host="127.0.0.1", port=0)
    await server.start()
    bound_port = server.actual_port
    assert bound_port is not None
    assert _tcp_can_connect("127.0.0.1", bound_port)

    async with httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
        resp = await client.get("/api/status")
        assert resp.status_code == 200

    await server.stop()
    assert not server.is_running
    assert server.actual_port is None
    assert not _tcp_can_connect("127.0.0.1", bound_port)

    # Confirm no dangling client or server tasks remain.
    await asyncio.sleep(0.05)
    remaining = {
        t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
    }
    assert remaining - baseline == set()


def test_cli_init_creates_dirs_and_respects_force(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "workspace_data"
    rc = main(
        [
            "init",
            "--data-dir",
            str(data_dir),
            "--provider",
            "deepseek",
            "--vts-profile",
            "vbridger",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "config.yaml" in out

    for rel in ("short_term", "vaults", "tts_runtime", "models/stt"):
        assert (data_dir / rel).is_dir()

    cfg_path = data_dir / "config.yaml"
    assert cfg_path.is_file()
    cfg = load_app_config(cfg_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.llm.provider_id == "deepseek"
    assert cfg.llm.api_key == ""
    assert cfg.vts.tracking_profile == "vbridger"

    # Sentinel content must be preserved without --force.
    sentinel = "# custom user config\n"
    cfg_path.write_text(sentinel, encoding="utf-8")
    rc_refuse = main(["init", "--data-dir", str(data_dir), "--provider", "openai"])
    assert rc_refuse == 1
    refuse_out = capsys.readouterr().out
    assert "--force" in refuse_out
    assert cfg_path.read_text(encoding="utf-8") == sentinel

    # Overwriting succeeds with --force.
    rc_force = main(
        [
            "init",
            "--data-dir",
            str(data_dir),
            "--provider",
            "openai",
            "--vts-profile",
            "ios",
            "--force",
        ]
    )
    assert rc_force == 0
    new_cfg = load_app_config(cfg_path)
    assert new_cfg.llm.provider_id == "openai"
    assert new_cfg.vts.tracking_profile == "ios"


def test_cli_parser_supports_web_init_and_existing_commands() -> None:
    parser = _build_parser()

    init_args = parser.parse_args(
        [
            "init",
            "--data-dir",
            "./custom",
            "--provider",
            "ollama",
            "--vts-profile",
            "ios",
            "--force",
        ]
    )
    assert init_args.command == "init"
    assert init_args.data_dir == "./custom"
    assert init_args.provider == "ollama"
    assert init_args.vts_profile == "ios"
    assert init_args.force is True

    web_args = parser.parse_args(
        [
            "web",
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--subtitle-port",
            "9001",
            "--data-dir",
            "./custom",
            "--mock-vts",
        ]
    )
    assert web_args.command == "web"
    assert web_args.host == "127.0.0.1"
    assert web_args.port == 9000
    assert web_args.subtitle_port == 9001
    assert web_args.data_dir == "./custom"
    assert web_args.mock_vts is True

    # Ensure existing subcommands remain intact.
    assert parser.parse_args(["doctor", "--skip-vts"]).command == "doctor"
    assert parser.parse_args(["ui", "--no-vts"]).command == "ui"
    assert parser.parse_args(["mcp", "--mock-vts"]).command == "mcp"
    assert parser.parse_args(["subtitle-html"]).command == "subtitle-html"


async def test_run_web_command_mock_vts_smoke_and_clean_shutdown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = asyncio.create_task(
        _run_web_command(
            host="127.0.0.1",
            port=0,
            subtitle_port=0,
            data_dir=tmp_path,
            mock_vts=True,
        )
    )
    url = ""
    try:
        for _ in range(50):
            out = capsys.readouterr().out
            for line in out.splitlines():
                if line.startswith("OpenVTS-Live Web Debug Console:"):
                    url = line.split(": ", 1)[1].strip().rstrip("/")
                    break
            if url:
                break
            await asyncio.sleep(0.05)

        assert url.startswith("http://127.0.0.1:")
        async with httpx.AsyncClient(base_url=url, timeout=5.0) as client:
            st = await client.get("/api/status")
            assert st.status_code == 200
            assert st.json()["status"]["mock_vts"] is True

            emo = await client.post("/api/action", json={"action": "emotion", "emotion": "happy"})
            assert emo.status_code == 200
            assert emo.json()["result"]["emotion"] == "happy"

            # Verify 'shake' alias maps cleanly to canonical 'shake_head'.
            mot = await client.post("/api/action", json={"action": "motion", "name": "shake"})
            assert mot.status_code == 200
            assert mot.json()["result"]["action"] == "shake_head"

            msg = await client.post(
                "/api/action",
                json={"action": "message", "user": "Tester", "text": "hi"},
            )
            assert msg.status_code == 200
            assert msg.json()["result"]["accepted"] is True
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _write_custom_vts_config(data_dir: Path) -> VTSConfig:
    vts_cfg = VTSConfig(
        host="127.0.0.1",
        port=8123,
        plugin_name="CustomPlugin",
        plugin_developer="CustomDev",
        token_path=str(data_dir / "custom_vts.token"),
        timeout_seconds=9.5,
        auto_reconnect=False,
    )
    AppConfig(data_dir=str(data_dir), vts=vts_cfg).save_yaml(data_dir / "config.yaml")
    return vts_cfg


async def test_p2_2_cli_mcp_uses_saved_vts_config_and_url_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.mcp_server as mcp_mod
    import openvts_live.vts.client as vts_client_mod

    saved = _write_custom_vts_config(tmp_path)
    captured: list[dict[str, Any]] = []

    class _FakeVTSClient:
        is_connected = False
        is_authenticated = False
        is_connecting = False
        auto_reconnect = False

        def __init__(self, config: Any = None, **kwargs: Any) -> None:
            captured.append({"config": config, **kwargs})

        async def connect(self, **kwargs: Any) -> None:
            raise ConnectionError("mock offline")

        async def close(self) -> None:
            pass

    class _FakeMCPServer:
        name = "fake-mcp"

        async def run_streamable_http_async(self, **kwargs: Any) -> None:
            del kwargs

    monkeypatch.setattr(vts_client_mod, "VTSClient", _FakeVTSClient)
    monkeypatch.setattr(mcp_mod, "create_mcp_server", lambda **kwargs: _FakeMCPServer())

    rc = await _run_mcp_command(
        transport="http",
        host="127.0.0.1",
        port=0,
        vts_url="ws://10.0.0.9:9999",
        mock_vts=False,
        data_dir=tmp_path,
        headless_audio=True,
        no_subtitles=True,
    )

    assert rc == 0
    assert len(captured) == 1
    config_arg = captured[0]["config"]
    assert isinstance(config_arg, VTSConfig)
    assert config_arg.plugin_name == saved.plugin_name
    assert config_arg.plugin_developer == saved.plugin_developer
    assert config_arg.token_path == saved.token_path
    assert config_arg.timeout_seconds == saved.timeout_seconds
    assert config_arg.auto_reconnect == saved.auto_reconnect
    effective_host = captured[0].get("host") or config_arg.host
    effective_port = captured[0].get("port") or config_arg.port
    assert effective_host == "10.0.0.9"
    assert effective_port == 9999


async def test_p2_2_cli_web_uses_saved_vts_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.vts.client as vts_client_mod
    import openvts_live.web as web_mod

    saved = _write_custom_vts_config(tmp_path)
    captured: list[dict[str, Any]] = []
    servers: list[Any] = []

    class _FakeVTSClient:
        is_connected = False
        is_authenticated = False
        is_connecting = False
        auto_reconnect = False

        def __init__(self, config: Any = None, **kwargs: Any) -> None:
            captured.append({"config": config, **kwargs})

        async def connect(self, **kwargs: Any) -> None:
            raise ConnectionError("mock offline")

        async def close(self) -> None:
            pass

    class _FakeWebDebugServer:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.started = asyncio.Event()
            self.stopped = False
            self.base_url = "http://127.0.0.1:0"
            self.obs_subtitle_url = "http://127.0.0.1:0/subtitle"
            self.subtitle_ws_url = "ws://127.0.0.1:0"
            servers.append(self)

        async def start(self) -> None:
            self.started.set()

        async def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(vts_client_mod, "VTSClient", _FakeVTSClient)
    monkeypatch.setattr(web_mod, "WebDebugServer", _FakeWebDebugServer)

    task = asyncio.create_task(
        _run_web_command(
            host="127.0.0.1",
            port=0,
            subtitle_port=0,
            data_dir=tmp_path,
            mock_vts=False,
        )
    )
    try:
        for _ in range(200):
            if servers:
                break
            await asyncio.sleep(0.02)
        assert servers, "web command did not reach WebDebugServer startup"
        await asyncio.wait_for(servers[0].started.wait(), timeout=2.0)

        assert len(captured) == 1
        config_arg = captured[0]["config"]
        assert isinstance(config_arg, VTSConfig)
        assert config_arg.host == saved.host
        assert config_arg.port == saved.port
        assert config_arg.plugin_name == saved.plugin_name
        assert config_arg.plugin_developer == saved.plugin_developer
        assert config_arg.token_path == saved.token_path
        assert config_arg.timeout_seconds == saved.timeout_seconds
        assert config_arg.auto_reconnect == saved.auto_reconnect
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_p1_non_ascii_bearer_returns_401_not_dropped_socket() -> None:
    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        auth_token="ascii-secret",
        action_handler=lambda payload: {"action": payload["action"]},
    )
    async with server:
        assert server.actual_port is not None
        raw = (
            b"POST /api/action HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer \xe9\xe9\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 17\r\n\r\n"
            b'{"action":"stop"}'
        )
        code, resp_text = await _send_raw_http("127.0.0.1", server.actual_port, raw)
        assert code == 401
        assert "Unauthorized" in resp_text


async def test_p1_content_type_enforces_application_json_415() -> None:
    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        action_handler=lambda payload: {"action": payload["action"]},
    )
    async with server, httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
        plain = await client.post(
            "/api/action",
            content=b'{"action":"stop"}',
            headers={"Content-Type": "text/plain"},
        )
        assert plain.status_code == 415

        missing_ct = await client.post(
            "/api/action",
            content=b'{"action":"stop"}',
        )
        assert missing_ct.status_code == 415

        with_charset = await client.post(
            "/api/action",
            content=b'{"action":"stop"}',
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
        assert with_charset.status_code == 200
        assert with_charset.json()["ok"] is True


async def test_p1_slow_drip_header_timeout_and_concurrent_client_cap() -> None:
    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        read_timeout=0.35,
        max_concurrent_clients=1,
    )
    async with server:
        assert server.actual_port is not None
        reader, writer = await asyncio.open_connection("127.0.0.1", server.actual_port)
        try:
            writer.write(b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            await writer.drain()
            await asyncio.sleep(0.05)

            # Second concurrent client must be rejected immediately with 503.
            code_busy, _ = await _send_raw_http(
                "127.0.0.1",
                server.actual_port,
                b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            assert code_busy == 503

            # Read server response concurrently so 408 is captured as soon as the deadline fires.
            read_task = asyncio.create_task(reader.read(4096))
            # Drip bytes faster than read_timeout per chunk, but exceed total deadline.
            for _ in range(6):
                await asyncio.sleep(0.1)
                if read_task.done():
                    break
                try:
                    writer.write(b"X-Drip: 1\r\n")
                    await writer.drain()
                except (ConnectionError, OSError):
                    break

            data = await asyncio.wait_for(read_task, timeout=1.5)
            text = data.decode("utf-8", errors="replace")
            assert text.startswith("HTTP/1.1 408 ")
        finally:
            writer.close()
            if writer.transport is not None:
                writer.transport.abort()


async def test_p2_body_timeout_and_type_error_and_strict_content_length() -> None:
    async def bad_handler(payload: dict[str, Any]) -> dict[str, Any]:
        intensity = float(payload["intensity"])  # raises TypeError on None, ValueError on str
        return {"intensity": intensity}

    server = WebDebugServer(
        host="127.0.0.1",
        port=0,
        read_timeout=0.25,
        action_handler=bad_handler,
    )
    async with server:
        assert server.actual_port is not None
        async with httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
            null_resp = await client.post(
                "/api/action",
                json={"action": "emotion", "intensity": None},
            )
            assert null_resp.status_code == 400

            bad_num = await client.post(
                "/api/action",
                json={"action": "emotion", "intensity": "not-a-number"},
            )
            assert bad_num.status_code == 400

        # Non-digit Content-Length values (+10, 1_0) -> 400
        for bad_len in (b"+10", b"1_0"):
            raw = (
                b"POST /api/action HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + bad_len + b"\r\n\r\n"
            )
            code, _ = await _send_raw_http("127.0.0.1", server.actual_port, raw)
            assert code == 400

        # Incomplete body stalled past read_timeout -> 408
        raw_stalled = (
            b"POST /api/action HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 50\r\n\r\n"
            b'{"action":"stop"'
        )
        code_timeout, _ = await _send_raw_http("127.0.0.1", server.actual_port, raw_stalled)
        assert code_timeout == 408


async def test_p2_hyphenated_secret_keys_redacted_in_status() -> None:
    async def status_provider() -> dict[str, Any]:
        return {
            "x-api-key": "raw-header-secret",
            "api-key": "dash-api-secret",
            "auth-token": "dash-token-secret",
            "safe_field": "ok",
        }

    server = WebDebugServer(host="127.0.0.1", port=0, status_provider=status_provider)
    async with server, httpx.AsyncClient(base_url=server.base_url, timeout=5.0) as client:
        resp = await client.get("/api/status")
        assert resp.status_code == 200
        status = resp.json()["status"]
        assert status["x-api-key"] == "[REDACTED]"
        assert status["api-key"] == "[REDACTED]"
        assert status["auth-token"] == "[REDACTED]"
        assert status["safe_field"] == "ok"


async def test_p2_cli_web_rejects_non_loopback_without_token_early(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_WEB_TOKEN", raising=False)
    rc = await _run_web_command(
        host="0.0.0.0",
        port=0,
        subtitle_port=0,
        data_dir=tmp_path,
        mock_vts=True,
        auth_token=None,
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "non-loopback" in err


def test_p2_cli_init_refuses_overwrite_without_creating_subdirs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "existing_only_cfg"
    data_dir.mkdir()
    cfg_path = data_dir / "config.yaml"
    cfg_path.write_text("# keep me\n", encoding="utf-8")

    rc = main(["init", "--data-dir", str(data_dir)])
    assert rc == 1
    assert "--force" in capsys.readouterr().out
    assert cfg_path.read_text(encoding="utf-8") == "# keep me\n"
    for rel in ("short_term", "vaults", "tts_runtime", "models/stt"):
        assert not (data_dir / rel).exists()
