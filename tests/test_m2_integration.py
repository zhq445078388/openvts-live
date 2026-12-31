"""End-to-end M2 integration tests: TTS, lip-sync, OBS subtitles, UI, CLI, and hygiene."""

from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
import websockets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from openvts_live.cli import main as cli_main
from openvts_live.mcp_server import create_mcp_server
from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import AppConfig
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts import (
    AudioPlayer,
    SubtitleBroadcaster,
    SyntheticFallbackTTSEngine,
    TTSService,
)
from openvts_live.vts import MockVTSServer, VTSClient, VTSController


class _ToneSynth:
    def __init__(self) -> None:
        self._fb = SyntheticFallbackTTSEngine()

    async def synthesize_async(self, text: str, **kwargs: Any) -> Any:
        from openvts_live.tts.engine import SynthesizedAudio

        speed = float(kwargs.get("speed", 1.0))
        pcm = self._fb.synthesize(text, speed=speed)
        dur = float(pcm.size) / float(self._fb.default_sample_rate)
        return SynthesizedAudio(
            samples=pcm,
            sample_rate=self._fb.default_sample_rate,
            duration_sec=dur,
            text=text,
            engine_name="test-tone",
        )

    def reload(self) -> bool:
        return True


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


def _make_multitrack_voice_pack(voice_id: str = "custom_m2_voice") -> VoicePack:
    return VoicePack(
        id=voice_id,
        name="M2 混合声线",
        is_builtin=False,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=0.65,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_018",
                weight=0.35,
            ),
        ],
    )


async def _wait_for_frames(
    mock: MockVTSServer,
    predicate: Any,
    timeout: float = 2.5,
) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if any(predicate(f) for f in mock.inject_frames):
            return True
        await asyncio.sleep(0.02)
    return False


async def _drain_ws_events(ws: Any, duration: float = 0.2) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    deadline = loop.time() + duration
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            events.append(json.loads(raw))
        except TimeoutError:
            break
    return events


async def test_mcp_tts_to_vts_ios_and_obs_subtitles_e2e(tmp_path: Path) -> None:
    """iOS E2E: MCP tts_speak -> VoicePack + pitch_shift -> MouthOpen -> subtitles."""
    mock = MockVTSServer(host="127.0.0.1", port=0)
    await mock.start()
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=tmp_path / "vts_token.txt",
        auto_reconnect=False,
    )
    broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
    controller = VTSController(client=client, fps=60.0, tracking_profile="ios")
    engine = _ToneSynth()
    player = AudioPlayer(headless=True)
    tts = TTSService(
        synthesizer=engine,
        player=player,
        subtitle_broadcaster=broadcaster,
        realtime=True,
    )
    tts.set_active_voice_profile(
        _make_multitrack_voice_pack(),
        pitch_shift=3.0,
        speaker_name="星璃",
    )
    tts.set_lipsync_callback(controller.set_lipsync_level_sync)

    try:
        await client.connect(auto_authenticate=True, open_timeout=2.0, auth_timeout=5.0)
        await controller.start()
        await broadcaster.start()
        await tts.start()

        server = create_mcp_server(vts_backend=controller, tts_backend=tts)

        async with websockets.connect(broadcaster.ws_url) as ws:
            speak_res = _extract_payload(
                await server.call_tool(
                    "tts_speak",
                    {
                        "text": "你好，今天开始直播啦。",
                        "emotion": "smile",
                        "speed": 1.2,
                        "wait_done": True,
                    },
                )
            )
            assert speak_res["ok"] is True
            assert speak_res["completed"] is True
            assert speak_res["interrupted"] is False

            events = await _drain_ws_events(ws, duration=0.25)

        event_types = [e.get("type") for e in events]
        assert "subtitle_start" in event_types
        assert "subtitle_end" in event_types
        start_ev = next(e for e in events if e.get("type") == "subtitle_start")
        assert start_ev.get("text") == "你好，今天开始直播啦。"
        assert start_ev.get("speaker") == "星璃"

        peak_mouth = max((f.values.get("MouthOpen", 0.0) for f in mock.inject_frames), default=0.0)
        assert peak_mouth > 0.1, f"Expected MouthOpen > 0.1 during speech, got {peak_mouth}"

        # Allow 60Hz release smoothing to settle back to 0.0 after playback completes.
        await asyncio.sleep(0.9)
        final_mouth = mock.inject_frames[-1].values.get("MouthOpen", 0.0)
        assert final_mouth < 0.02, f"Expected MouthOpen to relax to ~0.0, got {final_mouth}"
    finally:
        await tts.close()
        await broadcaster.stop()
        await controller.stop()
        await client.close()
        await mock.stop()


async def test_mcp_tts_to_vts_vbridger_e2e(tmp_path: Path) -> None:
    """Full VBridger pipeline animates JawOpen and relaxes cleanly after speech."""
    mock = MockVTSServer(host="127.0.0.1", port=0)
    await mock.start()
    client = VTSClient(
        host=mock.host,
        port=mock.port,
        token_path=tmp_path / "vts_token.txt",
        auto_reconnect=False,
    )
    controller = VTSController(
        client=client,
        fps=60.0,
        tracking_profile="vbridger",
        vbridger_auto_create_missing=True,
    )
    engine = _ToneSynth()
    player = AudioPlayer(headless=True)
    tts = TTSService(synthesizer=engine, player=player, realtime=True)
    tts.set_active_voice_profile(
        _make_multitrack_voice_pack(),
        pitch_shift=-2.0,
        speaker_name="星璃",
    )
    tts.set_lipsync_callback(controller.set_lipsync_level_sync)

    try:
        await client.connect(auto_authenticate=True, open_timeout=2.0, auth_timeout=5.0)
        await controller.start()
        await tts.start()

        server = create_mcp_server(vts_backend=controller, tts_backend=tts)
        res = _extract_payload(
            await server.call_tool(
                "tts_speak",
                {"text": "测试口型参数驱动。", "speed": 1.2, "wait_done": True},
            )
        )
        assert res["ok"] is True
        assert res["completed"] is True

        peak_jaw = max((f.values.get("JawOpen", 0.0) for f in mock.inject_frames), default=0.0)
        assert peak_jaw > 0.05, f"Expected JawOpen > 0.05 in vbridger mode, got {peak_jaw}"

        await asyncio.sleep(0.9)
        final_jaw = mock.inject_frames[-1].values.get("JawOpen", 0.0)
        assert final_jaw < 0.02, f"Expected JawOpen to relax to ~0.0, got {final_jaw}"
    finally:
        await tts.close()
        await controller.stop()
        await client.close()
        await mock.stop()


async def test_mcp_tts_interrupt_and_stop_clears_mouth_and_subtitles(tmp_path: Path) -> None:
    """Mid-speech tts_stop and interrupt=True cancel, reset mouth to 0, clear subtitles."""
    broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
    lipsync_events: list[float] = []
    engine = _ToneSynth()
    player = AudioPlayer(headless=True)
    tts = TTSService(
        synthesizer=engine,
        player=player,
        subtitle_broadcaster=broadcaster,
        realtime=True,
    )
    tts.set_lipsync_callback(lipsync_events.append)

    try:
        await broadcaster.start()
        await tts.start()
        server = create_mcp_server(tts_backend=tts)

        async with websockets.connect(broadcaster.ws_url) as ws:
            # 1) Start a long utterance without waiting, interrupt via tts_stop.
            await server.call_tool(
                "tts_speak",
                {
                    "text": "这是一段比较长的测试语音，用来验证中途打断和立刻闭嘴清除字幕。",
                    "wait_done": False,
                },
            )
            await asyncio.sleep(0.25)
            stop_res = _extract_payload(await server.call_tool("tts_stop", {"fade_ms": 40}))
            assert stop_res["ok"] is True
            assert stop_res["stopped"] is True
            assert lipsync_events[-1] == 0.0

            events = await _drain_ws_events(ws, duration=0.25)
            assert any(e.get("type") == "subtitle_clear" for e in events)

            # 2) Test interrupt=True replaces an active utterance cleanly.
            await server.call_tool(
                "tts_speak",
                {
                    "text": "第一段语音应该很快被下一句打断掉，不能继续播完。",
                    "wait_done": False,
                },
            )
            await asyncio.sleep(0.15)
            res2 = _extract_payload(
                await server.call_tool(
                    "tts_speak",
                    {
                        "text": "新的一句。",
                        "interrupt": True,
                        "speed": 1.6,
                        "wait_done": True,
                    },
                )
            )
            assert res2["ok"] is True
            assert res2["completed"] is True
            assert lipsync_events[-1] == 0.0
    finally:
        await tts.close()
        await broadcaster.stop()


async def test_headless_realtime_false_service_callback_pipeline(tmp_path: Path) -> None:
    """AudioPlayer(headless=True) with realtime=False runs fast and drives subtitle callback."""
    lipsync: list[float] = []
    subtitles: list[str] = []
    engine = _ToneSynth()
    player = AudioPlayer(headless=True)
    tts = TTSService(
        synthesizer=engine,
        player=player,
        realtime=False,
    )
    tts.set_lipsync_callback(lipsync.append)
    tts.set_subtitle_callback(subtitles.append)
    tts.set_active_voice_profile(
        _make_multitrack_voice_pack(),
        pitch_shift=3.0,
        speaker_name="测试角色",
    )

    try:
        await tts.start()
        res = await tts.speak("快速无头播放测试。", wait_done=True)
        assert res["ok"] is True
        assert res["completed"] is True
        assert max(lipsync, default=0.0) > 0.1
        assert lipsync[-1] == 0.0
        assert subtitles == ["快速无头播放测试。"]
    finally:
        await tts.close()


def test_desktop_ui_settings_roundtrip_and_preset_mounts_tts(tmp_path: Path) -> None:
    """Offscreen Qt: SettingsDialog round-trip, preset mounts TTS, VoiceMixer saves sidecar."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.settings_dialog import SettingsDialog
    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog
    from openvts_live.ui.window import OpenVTSMainWindow

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)

    # 1) AppConfig backwards compatibility without audio section.
    legacy_cfg = tmp_path / "legacy.yaml"
    legacy_cfg.write_text("log_level: INFO\n", encoding="utf-8")
    loaded_legacy = AppConfig.load_yaml(legacy_cfg)
    assert loaded_legacy.audio.output_device == ""
    assert loaded_legacy.audio.subtitle_port == 8765
    assert loaded_legacy.audio.subtitle_enabled is True

    # 2) SettingsDialog audio device & OBS subtitle port round-trip.
    cfg = repo.load_config()
    cfg.audio.output_device = "CABLE Input (VB-Audio Virtual Cable)"
    cfg.audio.subtitle_port = 9123
    repo.save_config(cfg)

    dlg = SettingsDialog(repo, initial_config=cfg)
    assert dlg.audio_device_combo.currentData() == "CABLE Input (VB-Audio Virtual Cable)"
    assert dlg.subtitle_port_spin.value() == 9123
    dlg.subtitle_port_spin.setValue(9456)
    dlg._on_save()
    saved = repo.load_config()
    assert saved.audio.output_device == "CABLE Input (VB-Audio Virtual Cable)"
    assert saved.audio.subtitle_port == 9456

    # 3) VoiceMixerDialog saves VoicePack cleanly via AssetRepository.
    mixer_pack = _make_multitrack_voice_pack("custom_sidecar_test")
    mixer_dlg = VoiceMixerDialog(repo, initial_pack=mixer_pack, data_dir=tmp_path)
    mixer_dlg._on_save()
    assert mixer_dlg.saved_pack is not None
    persisted_pack = repo.get_voice_pack(mixer_dlg.saved_pack.id)
    assert persisted_pack is not None
    assert persisted_pack.name == mixer_pack.name
    assert len(persisted_pack.tracks) == len(mixer_pack.tracks)

    # 4) OpenVTSMainWindow mounts preset VoicePack + pitch_shift onto TTSService and cleans up.
    repo.save_voice_pack(mixer_pack)
    persona = RolePersona(id="persona_m2", name="星璃", system_prompt="元气主播")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="preset_m2",
        name="星璃开播",
        persona_id=persona.id,
        voice_pack_id=mixer_pack.id,
        long_term_vault_id="vault_m2",
        pitch_shift=2.5,
    )
    repo.save_preset(preset)

    controller = VTSController(fps=60.0)
    win = OpenVTSMainWindow(repo=repo, vts_controller=controller)
    assert win.tts_service._player.headless is True  # type: ignore[union-attr]

    win.home_page.open_running(preset)
    assert win.tts_service._voice_profile is not None
    assert win.tts_service._voice_profile.id == mixer_pack.id
    assert win.tts_service._pitch_shift == pytest.approx(2.5)
    assert win.tts_service._speaker_name == "星璃开播"
    assert win.home_page.running_view.test_speak_btn.text() == "试说一句"

    # Live subtitle update propagates through Qt signal.
    win.home_page.running_view.set_subtitle_text("实时字幕预览测试")
    app.processEvents()
    assert "实时字幕预览测试" in win.home_page.running_view.subtitle_label.text()

    win.close()


def test_cli_doctor_and_subtitle_html_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI smoke checks for doctor --skip-vts and subtitle-html."""
    rc_doc = cli_main(["doctor", "--data-dir", str(tmp_path), "--skip-vts"])
    assert rc_doc == 0
    doc_out = capsys.readouterr().out
    assert "Audio output devices:" in doc_out
    assert "TTS (" in doc_out
    assert "OpenVoice V2 TTS" not in doc_out

    rc_json = cli_main(["doctor", "--data-dir", str(tmp_path), "--skip-vts", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert "audio" in payload and "output_device_count" in payload["audio"]
    assert "tts" in payload and "ready" in payload["tts"]

    out_html = tmp_path / "obs_subtitles.html"
    rc_html = cli_main(["subtitle-html", "--output", str(out_html), "--port", "9123"])
    assert rc_html == 0
    written_path = capsys.readouterr().out.strip()
    assert Path(written_path) == out_html
    html = out_html.read_text(encoding="utf-8")
    assert "ws://127.0.0.1:9123" in html
    assert "https://" not in html and "http://" not in html


def test_zero_print_calls_in_tts_and_mcp_server() -> None:
    """AST hygiene check: zero print() calls in src/openvts_live/tts and mcp_server."""
    offenders: list[str] = []
    for folder in (Path("src/openvts_live/tts"), Path("src/openvts_live/mcp_server")):
        for py_file in sorted(folder.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    offenders.append(f"{py_file}:{node.lineno}")
    assert not offenders, f"Forbidden print() calls found: {offenders}"


async def test_stop_during_subtitle_start_window_skips_play(tmp_path: Path) -> None:
    """P1-1 regression: stop() during subtitle_start await prevents play() from running."""
    entered = asyncio.Event()
    release = asyncio.Event()
    published_types: list[str] = []
    play_called = False

    class _SlowStartBroadcaster:
        async def publish(self, event_type: str, **_kwargs: Any) -> None:
            published_types.append(event_type)
            if event_type == "subtitle_start":
                entered.set()
                await release.wait()

    class _RecordingPlayer(AudioPlayer):
        async def play(self, *args: Any, **kwargs: Any) -> bool:
            nonlocal play_called
            play_called = True
            return True

    engine = _ToneSynth()
    tts = TTSService(
        synthesizer=engine,
        player=_RecordingPlayer(headless=True),
        subtitle_broadcaster=_SlowStartBroadcaster(),  # type: ignore[arg-type]
        realtime=False,
    )
    try:
        await tts.start()
        speak_task = asyncio.create_task(tts.speak("将被打断的语音。", wait_done=True))
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        stop_task = asyncio.create_task(tts.stop(fade_ms=0))
        await asyncio.sleep(0.05)
        release.set()

        speak_res, stop_res = await asyncio.gather(speak_task, stop_task)
        assert stop_res["ok"] is True
        assert speak_res["completed"] is False
        assert speak_res["interrupted"] is True
        assert play_called is False
        assert "subtitle_clear" in published_types
    finally:
        await tts.close()


async def test_subtitle_broadcaster_stalled_client_times_out_and_isolates() -> None:
    """P1-1b regression: slow OBS client times out concurrently without blocking healthy client."""
    received: list[str] = []

    class _HealthyClient:
        async def send(self, data: str) -> None:
            received.append(data)

    class _StalledClient:
        async def send(self, data: str) -> None:
            del data
            await asyncio.sleep(10.0)

    broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
    healthy = _HealthyClient()
    stalled = _StalledClient()
    broadcaster._clients.add(healthy)  # type: ignore[arg-type]
    broadcaster._clients.add(stalled)  # type: ignore[arg-type]

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await broadcaster.publish("subtitle_start", text="并发广播测试", send_timeout=0.1)
    elapsed = loop.time() - t0

    assert elapsed < 1.0
    assert len(received) == 1
    assert "并发广播测试" in received[0]
    assert healthy in broadcaster._clients  # type: ignore[comparison-overlap]
    assert stalled not in broadcaster._clients  # type: ignore[comparison-overlap]


def test_voice_mixer_preview_reject_and_accept_never_leaks_qthread(tmp_path: Path) -> None:
    """P1-2 regression: rejecting or accepting during preview stops & cleans up QThread safely."""
    import time

    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets import voice_picker as vp_mod

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)
    pack = _make_multitrack_voice_pack("preview_cancel_voice")

    for close_mode in ("reject", "accept"):
        dlg = vp_mod.VoiceMixerDialog(repo, initial_pack=pack, data_dir=tmp_path)
        dlg._on_preview()
        if close_mode == "reject":
            dlg.reject()
        else:
            dlg.accept()
        deadline = time.monotonic() + 3.0
        while dlg._preview_worker is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert dlg._preview_worker is None
    assert not vp_mod._ACTIVE_PREVIEW_WORKERS


def test_delete_voice_pack_removes_stale_sidecar(tmp_path: Path) -> None:
    """P2-1 regression: deleting a VoicePack also removes its .voicepack.json sidecar."""
    repo = AssetRepository(base_dir=tmp_path)
    pack = _make_multitrack_voice_pack("sidecar_cleanup_voice")
    repo.save_voice_pack(pack)
    sidecar = tmp_path / "voicepacks" / f"{pack.id}.voicepack.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text('{"voice_id": "sidecar_cleanup_voice"}', encoding="utf-8")

    assert sidecar.is_file()
    assert repo.delete_voice_pack(pack.id) is True
    assert not sidecar.exists()

