"""End-to-end M1 integration tests wiring VTS, MCP, PySide6 UI, and CLI."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from openvts_live.cli import main as cli_main
from openvts_live.mcp_server import VTSBackend, create_mcp_server
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.storage.repository import AssetRepository
from openvts_live.vts import MockVTSServer, VTSClient, VTSController


def _extract_payload(result: Any) -> Any:
    if isinstance(result, tuple):
        content, structured = result
        if structured is not None:
            return structured.get("result", structured)
        return json.loads(content[0].text)
    if isinstance(result, dict):
        return result.get("result", result)
    if hasattr(result, "structured_content") and result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    if isinstance(result, list) and result and hasattr(result[0], "text"):
        return json.loads(result[0].text)
    return result


async def test_vts_controller_satisfies_vts_backend_protocol() -> None:
    controller = VTSController()
    assert isinstance(controller, VTSBackend)


async def test_mcp_to_mock_vts_end_to_end(tmp_path: Path) -> None:
    mock = MockVTSServer(host="127.0.0.1", port=0)
    await mock.start()
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=tmp_path / "vts_token.txt",
        auto_reconnect=False,
    )
    controller = VTSController(client=client, fps=60.0)

    try:
        await client.connect()
        await client.authenticate()
        assert isinstance(controller, VTSBackend)
        await controller.start()

        server = create_mcp_server(vts_backend=controller)

        # Smile emotion -> MouthSmile should rise above neutral.
        emo_res = _extract_payload(
            await server.call_tool(
                "vts_set_emotion",
                {"emotion": EmotionName.SMILE.value, "intensity": 1.0, "duration": 2.0},
            )
        )
        assert emo_res["ok"] is True
        assert emo_res["emotion"] == "smile"

        # Sway L/R + Bounce U/D actions -> FaceAngleZ and FacePositionY deltas.
        sway_res = _extract_payload(
            await server.call_tool(
                "vts_perform_action",
                {
                    "action": ActionName.SWAY_LR.value,
                    "intensity": 1.0,
                    "duration": 1.2,
                    "repeat": 2,
                },
            )
        )
        bounce_res = _extract_payload(
            await server.call_tool(
                "vts_perform_action",
                {
                    "action": ActionName.BOUNCE_UD.value,
                    "intensity": 1.0,
                    "duration": 1.2,
                    "repeat": 2,
                },
            )
        )
        assert sway_res["ok"] is True
        assert bounce_res["ok"] is True

        move_res = _extract_payload(
            await server.call_tool(
                "vts_move_model",
                {"x": 0.15, "y": -0.05, "rotation": 5.0, "duration": 0.3, "relative": True},
            )
        )
        assert move_res["ok"] is True
        assert len(mock.move_requests) == 1

        # Wait long enough for multiple 60Hz ticks to stream to MockVTSServer.
        await asyncio.sleep(0.55)

        state_contents = list(await server.read_resource("vts://state"))
        state_json = json.loads(state_contents[0].content)
        assert state_json["connected"] is True
        assert state_json["authenticated"] is True
        assert state_json["model_loaded"] is True
        assert state_json["active_emotion"] == "smile"
        assert "sway_lr" in state_json["active_actions"]
        assert "bounce_ud" in state_json["active_actions"]

        assert len(mock.inject_frames) >= 5
        assert all(f.face_found is True for f in mock.inject_frames)

        max_smile = max(f.values.get("MouthSmile", 0.0) for f in mock.inject_frames)
        max_abs_angle_z = max(abs(f.values.get("FaceAngleZ", 0.0)) for f in mock.inject_frames)
        max_abs_pos_y = max(abs(f.values.get("FacePositionY", 0.0)) for f in mock.inject_frames)
        assert max_smile > 0.35
        assert max_abs_angle_z > 2.0
        assert max_abs_pos_y > 0.5

        current_frame = controller.get_current_frame()
        assert current_frame.get("MouthSmile", 0.0) > 0.35
        assert "FaceAngleZ" in current_frame
        assert "FacePositionY" in current_frame
    finally:
        await controller.stop()
        await client.close()
        await mock.stop()


async def test_main_window_mirrors_vts_controller_offscreen(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import OpenVTSMainWindow

    app = QApplication.instance() or QApplication([])
    del app

    repo = AssetRepository(base_dir=tmp_path)
    persona = RolePersona(id="role-test-avatar", name="TestAvatar", system_prompt="Be cheerful.")
    repo.save_persona(persona)
    voices = repo.list_voice_packs()
    assert voices
    vault = repo.create_long_term_vault("main", description="test vault")
    preset = CharacterPreset(
        id="preset-m1-int",
        name="M1 Integration Preset",
        persona_id=persona.id,
        voice_pack_id=voices[0].id,
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)

    controller = VTSController(client=None, fps=60.0)
    controller.mixer.set_emotion("smile", intensity=1.0, duration=5.0)
    for _ in range(30):
        controller.mixer.tick(dt=1.0 / 60.0)
    expected_smile = controller.get_current_frame()["MouthSmile"]
    assert expected_smile > 0.5

    window = OpenVTSMainWindow(repo=repo, vts_controller=controller)
    try:
        window.home_page.open_running(preset)
        rv = window.home_page.running_view
        assert "未连接 VTS" in rv.status_vts.text()

        # Simulate mirror timer ticks pulling from controller.get_current_frame().
        for _ in range(15):
            rv.avatar_mirror._on_tick()
        mirrored = rv.avatar_mirror.current_frame()
        assert mirrored["MouthSmile"] > 0.45

        # While the controller loop is stopped, quick-action buttons fall back to local demo.
        rv._on_check_action("sway_lr")
        assert rv.avatar_mirror._demo_action == "sway_lr"
        assert "sway_lr" not in controller.mixer.active_actions

        # Once the controller loop is running, quick-action buttons dispatch into the mixer.
        await controller.start()
        try:
            rv._on_check_action("sway_lr")
            if rv._background_tasks:
                await asyncio.gather(*list(rv._background_tasks))
            assert "sway_lr" in controller.mixer.active_actions
        finally:
            await controller.stop()
    finally:
        window.close()


def test_cli_doctor_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["doctor", "--skip-vts", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["python"]["ok"] is True
    assert payload["vts"]["status"] == "skipped"
    assert payload["vts"]["tracking_profile"] in ("ios", "vbridger")

    with pytest.raises(SystemExit) as mcp_help:
        cli_main(["mcp", "--help"])
    assert mcp_help.value.code == 0
    mcp_out = capsys.readouterr().out
    assert "--transport" in mcp_out
    assert "--mock-vts" in mcp_out
    assert "--vts-profile" in mcp_out

    with pytest.raises(SystemExit) as ui_help:
        cli_main(["ui", "--help"])
    assert ui_help.value.code == 0
    ui_out = capsys.readouterr().out
    assert "--data-dir" in ui_out
    assert "--no-vts" in ui_out
    assert "--vts-profile" in ui_out

    from openvts_live.cli import _build_parser

    parser = _build_parser()
    parsed_mcp = parser.parse_args(["mcp", "--vts-profile", "vbridger"])
    assert parsed_mcp.vts_profile == "vbridger"
    parsed_ui = parser.parse_args(["ui", "--vts-profile", "vbridger"])
    assert parsed_ui.vts_profile == "vbridger"


async def test_first_run_slow_allow_auth_succeeds(tmp_path: Path) -> None:
    """First-run auth succeeds even when token approval exceeds open_timeout."""
    from websockets.exceptions import ConnectionClosed

    mock = MockVTSServer(host="127.0.0.1", port=0)

    async def _delayed_handler(ws: Any) -> None:
        authenticated = False
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                msg = json.loads(raw)
                mock.raw_requests.append(msg)
                if msg.get("messageType") == "AuthenticationTokenRequest":
                    await asyncio.sleep(0.4)
                response, authenticated = mock._dispatch(msg, authenticated)
                await ws.send(json.dumps(response, ensure_ascii=False))
        except ConnectionClosed:
            return

    mock._handle_connection = _delayed_handler  # type: ignore[method-assign]
    await mock.start()
    token_path = tmp_path / "slow_auth_token.txt"
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=token_path,
        auto_reconnect=False,
    )
    try:
        await client.connect(open_timeout=0.1, auth_timeout=2.0)
        assert client.is_connected is True
        assert client.is_authenticated is True
        assert token_path.exists()
    finally:
        await client.close()
        await mock.stop()


async def test_stalled_inject_times_out_subsecond_without_log_flood(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stalled InjectParameterDataRequest times out <=1.0s and logs WARNING only once."""
    import logging
    import time

    from websockets.exceptions import ConnectionClosed

    from openvts_live.vts.client import VTSConnectionError

    mock = MockVTSServer(host="127.0.0.1", port=0)

    async def _stalled_handler(ws: Any) -> None:
        authenticated = False
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                msg = json.loads(raw)
                mock.raw_requests.append(msg)
                if msg.get("messageType") == "InjectParameterDataRequest":
                    await asyncio.sleep(2.5)
                    continue
                response, authenticated = mock._dispatch(msg, authenticated)
                await ws.send(json.dumps(response, ensure_ascii=False))
        except ConnectionClosed:
            return

    mock._handle_connection = _stalled_handler  # type: ignore[method-assign]
    await mock.start()
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=tmp_path / "stall_token.txt",
        timeout_seconds=5.0,
        auto_reconnect=False,
    )
    controller = VTSController(client=client, fps=60.0, inject_timeout=0.2)
    try:
        await client.connect(open_timeout=1.0, auth_timeout=2.0)
        start = time.monotonic()
        with pytest.raises(VTSConnectionError, match="Timed out"):
            await client.inject_parameters([])
        elapsed = time.monotonic() - start
        assert elapsed <= 1.0

        with caplog.at_level(logging.WARNING, logger="openvts_live.vts.mixer"):
            await controller.start()
            await asyncio.sleep(0.65)
            await controller.stop()

        warnings = [
            rec for rec in caplog.records
            if rec.name == "openvts_live.vts.mixer"
            and "VTS parameter injection failed" in rec.getMessage()
        ]
        assert len(warnings) == 1
    finally:
        await controller.stop()
        await client.close()
        await mock.stop()


async def test_mid_session_disconnect_and_reconnect_callbacks(tmp_path: Path) -> None:
    """VTSController fires on_connection_change(False) on drop and (True) on reconnect."""
    mock = MockVTSServer(host="127.0.0.1", port=0)
    await mock.start()
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=tmp_path / "reconnect_token.txt",
        auto_reconnect=True,
    )
    events: list[bool] = []
    controller = VTSController(
        client=client,
        fps=60.0,
        on_connection_change=events.append,
        reconnect_min_delay=0.1,
        reconnect_max_delay=0.2,
    )
    try:
        await client.connect(open_timeout=1.0, auth_timeout=2.0)
        controller._was_connected = True
        await controller.start()

        # Simulate mid-session socket drop.
        assert client._ws is not None
        await client._ws.close()

        # Wait for disconnect notification and subsequent reconnect.
        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            if False in events and True in events:
                break
            await asyncio.sleep(0.05)

        assert False in events
        assert True in events
        assert events.index(False) < events.index(True)
    finally:
        await controller.stop()
        await client.close()
        await mock.stop()


async def test_controller_does_not_interrupt_inflight_authentication() -> None:
    class _AuthenticatingClient:
        auto_reconnect = True

        def __init__(self) -> None:
            self.is_connected = True
            self.is_authenticated = False
            self.connect_calls = 0

        async def connect(self, **kwargs: object) -> None:
            self.connect_calls += 1

    client = _AuthenticatingClient()
    controller = VTSController(
        client=client,  # type: ignore[arg-type]
        fps=60.0,
        reconnect_min_delay=0.05,
        reconnect_max_delay=0.1,
    )
    try:
        await controller.start()
        await asyncio.sleep(0.25)
        assert client.connect_calls == 0

        # Once the socket drops, background reconnect resumes normally.
        client.is_connected = False
        deadline = asyncio.get_running_loop().time() + 1.0
        while client.connect_calls == 0 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        assert client.connect_calls >= 1
    finally:
        await controller.stop()


async def test_controller_skips_reconnect_during_slow_initial_handshake() -> None:
    """Reconnect loop must not start a duplicate connect while a slow handshake is in flight."""

    class _SlowConnectClient:
        auto_reconnect = True

        def __init__(self) -> None:
            self.is_connected = False
            self.is_authenticated = False
            self.is_connecting = False
            self.connect_calls = 0

        async def connect(self, **kwargs: object) -> None:
            del kwargs
            self.connect_calls += 1
            self.is_connecting = True
            try:
                await asyncio.sleep(1.5)
            finally:
                self.is_connecting = False
            self.is_connected = True
            self.is_authenticated = True

    client = _SlowConnectClient()
    controller = VTSController(
        client=client,  # type: ignore[arg-type]
        fps=60.0,
        reconnect_min_delay=0.1,
        reconnect_max_delay=0.2,
    )
    handshake = asyncio.create_task(client.connect())
    try:
        await asyncio.sleep(0)
        assert client.is_connecting is True
        await controller.start()
        await asyncio.sleep(0.5)
        assert client.connect_calls == 1
    finally:
        if not handshake.done():
            handshake.cancel()
            with pytest.raises(asyncio.CancelledError):
                await handshake
        await controller.stop()


async def test_client_guards_concurrent_connect_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent VTSClient.connect calls serialize instead of closing the in-flight socket."""
    import openvts_live.vts.client as client_mod

    connect_calls = 0

    class _FakeWS:
        def __init__(self) -> None:
            self.closed = False

        async def send(self, raw: str) -> None:
            del raw

        async def close(self) -> None:
            self.closed = True

        def __aiter__(self) -> object:
            return self

        async def __anext__(self) -> str:
            await asyncio.sleep(10.0)
            raise StopAsyncIteration

    async def _fake_connect(uri: str, **kwargs: object) -> _FakeWS:
        nonlocal connect_calls
        del uri, kwargs
        connect_calls += 1
        await asyncio.sleep(0.2)
        return _FakeWS()

    monkeypatch.setattr(client_mod, "connect", _fake_connect)
    client = client_mod.VTSClient(auto_reconnect=False)
    try:
        await asyncio.gather(
            client.connect(auto_authenticate=False),
            client.connect(auto_authenticate=False),
        )
        assert connect_calls == 1
        assert client.is_connected is True
        assert client.is_connecting is False
    finally:
        await client.close()


async def test_fail_pending_skips_cancelled_and_avoids_unretrieved_warning() -> None:
    """_fail_pending safely skips done/cancelled futures and avoids unretrieved warnings."""
    loop = asyncio.get_running_loop()
    client = VTSClient(auto_reconnect=False)

    f_done: asyncio.Future[dict[str, Any]] = loop.create_future()
    f_done.set_result({"ok": True})
    f_cancelled: asyncio.Future[dict[str, Any]] = loop.create_future()
    f_cancelled.cancel()
    f_pending: asyncio.Future[dict[str, Any]] = loop.create_future()

    client._pending["done"] = f_done
    client._pending["cancelled"] = f_cancelled
    client._pending["pending"] = f_pending

    client._fail_pending(RuntimeError("boom"))
    assert client._pending == {}
    assert f_done.result() == {"ok": True}
    assert f_cancelled.cancelled()
    with pytest.raises(RuntimeError, match="boom"):
        await f_pending


async def test_mcp_stub_and_controller_expose_tracking_profile() -> None:
    """StubVTSBackend and VTSController both report tracking_profile in state snapshots."""
    from openvts_live.mcp_server.protocols import StubVTSBackend

    stub_default = StubVTSBackend()
    assert (await stub_default.get_state()).tracking_profile == "ios"

    stub_vb = StubVTSBackend(tracking_profile="vbridger")
    assert (await stub_vb.get_state()).tracking_profile == "vbridger"

    controller = VTSController(tracking_profile="vbridger")
    await controller.set_lipsync_level(0.5)
    frame = controller.mixer.tick(dt=0.05)
    assert frame["MouthOpen"] > 0.0
    state = await controller.get_state()
    assert state.tracking_profile == "vbridger"


async def test_cli_mock_vts_uses_uri_and_forwards_data_dir_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``openvts-live mcp --mock-vts`` avoids mock_server.url crash and honors --data-dir."""
    from openvts_live import cli as cli_mod
    from openvts_live import mcp_server as mcp_mod
    from openvts_live.models.config import AppConfig

    cfg = AppConfig()
    cfg.vts.tracking_profile = "vbridger"
    cfg.vts.vbridger_auto_create_missing = False
    cfg.save_yaml(tmp_path / "config.yaml")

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
        captured["backend"] = vts_backend
        captured["tts_backend"] = tts_backend
        captured["memory_backend"] = memory_backend
        captured["persona_backend"] = persona_backend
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
    backend = captured["backend"]
    assert backend.tracking_profile == "vbridger"
    assert backend._profile_adapter.auto_create_missing is False
    assert captured["tts_backend"] is not None
    assert captured["memory_backend"] is not None
    assert captured["persona_backend"] is not None

    # Doctor also honors --data-dir.
    rc_doc = cli_main(["doctor", "--data-dir", str(tmp_path), "--skip-vts", "--json"])
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["vts"]["tracking_profile"] == "vbridger"

