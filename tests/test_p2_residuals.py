"""Regression tests for the six verified P2 residuals (P2-1..P2-6)."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from openvts_live.cli import _build_parser, _run_mcp_command
from openvts_live.llm.agent import AgentTurnResult, ToolEvent
from openvts_live.llm.client import DirectLLMClient, LLMMessage
from openvts_live.llm.sniffer import _build_probe_request, sniff_and_ping_llm
from openvts_live.memory import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import (
    AppConfig,
    AudioConfig,
    LLMConfig,
    LLMProtocol,
    LLMTaskSlotConfig,
    VTSConfig,
)
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository


def _make_cfg(data_dir: Path) -> AppConfig:
    return AppConfig(
        data_dir=str(data_dir),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="sk-p2-test-key",
        ),
        audio=AudioConfig(
            tts_runtime_dir=str(data_dir / "tts_runtime"),
            stt_models_dir=str(data_dir / "models" / "stt"),
        ),
    )


def _make_preset_persona() -> tuple[CharacterPreset, RolePersona]:
    persona = RolePersona(id="p-p2", name="小星", system_prompt="你是活泼的虚拟主播。")
    preset = CharacterPreset(
        id="preset-p2",
        name="小星直播间",
        persona_id=persona.id,
        voice_pack_id="voice-p2",
        long_term_vault_id="vault-p2",
    )
    return preset, persona


# ---------------------------------------------------------------------------
# P2-1: CLI mcp --vts-url default honors saved vts.host / vts.port
# ---------------------------------------------------------------------------


def test_p2_1_mcp_parser_vts_url_defaults_to_none() -> None:
    parser = _build_parser()
    assert parser.parse_args(["mcp"]).vts_url is None
    assert parser.parse_args(["mcp", "--vts-url", "ws://10.0.0.9:9999"]).vts_url == (
        "ws://10.0.0.9:9999"
    )


async def test_p2_1_mcp_omitted_vts_url_honors_saved_host_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.mcp_server as mcp_mod
    import openvts_live.vts.client as vts_client_mod

    saved_vts = VTSConfig(
        host="10.1.2.3",
        port=8234,
        plugin_name="SavedPlugin",
        plugin_developer="SavedDev",
        token_path=str(tmp_path / "saved.token"),
        auto_reconnect=False,
    )
    AppConfig(data_dir=str(tmp_path), vts=saved_vts).save_yaml(tmp_path / "config.yaml")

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
        vts_url=None,
        mock_vts=False,
        data_dir=tmp_path,
        headless_audio=True,
        no_subtitles=True,
    )

    assert rc == 0
    assert len(captured) == 1
    config_arg = captured[0]["config"]
    assert isinstance(config_arg, VTSConfig)
    assert config_arg.host == "10.1.2.3"
    assert config_arg.port == 8234
    assert captured[0].get("host") is None
    assert captured[0].get("port") is None
    effective_host = captured[0].get("host") or config_arg.host
    effective_port = captured[0].get("port") or config_arg.port
    assert (effective_host, effective_port) == ("10.1.2.3", 8234)


# ---------------------------------------------------------------------------
# P2-2: query-string URLs + Gemini models/ prefix parity in sniffer & client
# ---------------------------------------------------------------------------


def test_p2_2_sniffer_build_probe_request_preserves_query_and_models_prefix() -> None:
    url, _, _ = _build_probe_request(
        "https://generativelanguage.googleapis.com/v1beta?alt=json",
        "k",
        LLMProtocol.GEMINI_NATIVE,
        "models/gemini-2.5-flash",
    )
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent?alt=json"
    )
    assert "/v1beta/v1beta" not in url
    assert "/models/models/" not in url

    url, _, _ = _build_probe_request(
        "https://generativelanguage.googleapis.com?alt=json",
        "k",
        LLMProtocol.GEMINI_NATIVE,
        "gemini-2.5-flash",
    )
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent?alt=json"
    )

    for protocol, suffix in (
        (LLMProtocol.OPENAI_CHAT, "/chat/completions"),
        (LLMProtocol.OPENAI_RESPONSES, "/responses"),
        (LLMProtocol.ANTHROPIC_MESSAGES, "/v1/messages"),
    ):
        probe_url, _, _ = _build_probe_request(
            "https://api.example.com/v1?api-version=2024-10-21",
            "k",
            protocol,
            "m1",
        )
        assert probe_url == f"https://api.example.com/v1{suffix}?api-version=2024-10-21"


async def test_p2_2_sniffer_ping_with_query_url_and_gemini_models_prefix() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "hi"}]}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await sniff_and_ping_llm(
            base_url="https://generativelanguage.googleapis.com/v1beta?alt=json",
            api_key="k",
            protocol=LLMProtocol.GEMINI_NATIVE,
            model="models/gemini-2.5-flash",
            provider_id="gemini",
            client=client,
        )

    assert result.ok is True
    assert seen == [
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent?alt=json"
    ]


async def test_p2_2_direct_client_gemini_query_url_and_models_prefix() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "Clean!"}]},
                    }
                ]
            },
        )

    cfg = LLMConfig(
        provider_id="gemini",
        protocol=LLMProtocol.GEMINI_NATIVE,
        base_url="https://generativelanguage.googleapis.com/v1beta?alt=json",
        api_key="gm-secret-key",
        chat=LLMTaskSlotConfig(model="models/gemini-2.5-flash"),
    )
    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        response = await client.complete([LLMMessage(role="user", content="hi")])

    assert response.text == "Clean!"
    assert seen == [
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent?alt=json"
    ]
    assert "/v1beta/v1beta" not in seen[0]


# ---------------------------------------------------------------------------
# P2-3: VTSClient.connect() runs close() on CancelledError
# ---------------------------------------------------------------------------


async def test_p2_3_cancel_during_authenticate_closes_socket_and_clears_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.vts.client as vts_client_mod

    closed: list[bool] = []

    class _FakeWS:
        async def send(self, raw: str) -> None:
            del raw

        async def close(self) -> None:
            closed.append(True)

        def __aiter__(self) -> Any:
            async def _gen() -> Any:
                await asyncio.sleep(3600)
                if False:  # pragma: no cover - makes this an async generator
                    yield ""

            return _gen()

    async def _fake_connect(uri: str, **kwargs: Any) -> _FakeWS:
        del uri, kwargs
        return _FakeWS()

    monkeypatch.setattr(vts_client_mod, "connect", _fake_connect)

    client = vts_client_mod.VTSClient(
        host="127.0.0.1",
        port=1,
        token_path=tmp_path / "vts.token",
        auto_reconnect=False,
    )
    auth_started = asyncio.Event()

    async def _hanging_authenticate(*, timeout: float | None = None) -> None:
        del timeout
        auth_started.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(client, "authenticate", _hanging_authenticate)

    task = asyncio.create_task(
        client.connect(auto_authenticate=True, open_timeout=1.0, auth_timeout=30.0)
    )
    await asyncio.wait_for(auth_started.wait(), timeout=2.0)
    assert client.is_connected is True
    assert client.is_connecting is True

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert closed == [True]
    assert client.is_connected is False
    assert client.is_connecting is False


# ---------------------------------------------------------------------------
# P2-4: start_microphone stale-model reload, input_device recreation, truthfulness
# ---------------------------------------------------------------------------


class _FakeReadyASR:
    backend_name = "sensevoice-sherpa-onnx"

    @property
    def is_ready(self) -> bool:
        return True

    def transcribe(self, samples: Any, sample_rate: int = 16000) -> Any:
        del samples, sample_rate
        raise AssertionError("not used in this test")


class _FakeSileroVAD:
    backend_name = "silero-vad"

    def accept_waveform(self, samples_16k: Any) -> list[Any]:
        del samples_16k
        return []

    def flush(self) -> list[Any]:
        return []

    def reset(self) -> None:
        pass


class _FakeCapture:
    def __init__(self, device: Any = None) -> None:
        self.device = device
        self.started = False
        self.stopped = False

    def start(self, *, loop: Any = None) -> None:
        del loop
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    async def read_chunk(self) -> tuple[Any, int]:
        await asyncio.sleep(3600)
        return None, 16000

    def get_status(self) -> dict[str, Any]:
        return {"device": self.device}


async def test_p2_4_start_microphone_reloads_stale_asr_and_vad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod

    cfg = _make_cfg(tmp_path)
    preset, persona = _make_preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    orch = LiveSessionOrchestrator(
        config=cfg, preset=preset, persona=persona, memory_service=memory
    )
    assert orch.stt_service.asr.is_ready is False
    assert orch.stt_service.vad.backend_name == "energy-vad"

    calls: list[tuple[str, str]] = []
    captures: list[_FakeCapture] = []

    def _fake_create_asr(models_dir: Any, **kwargs: Any) -> _FakeReadyASR:
        del kwargs
        calls.append(("asr", str(models_dir)))
        return _FakeReadyASR()

    def _fake_create_vad(models_dir: Any, **kwargs: Any) -> _FakeSileroVAD:
        del kwargs
        calls.append(("vad", str(models_dir)))
        return _FakeSileroVAD()

    def _fake_capture(*, device: Any = None, **kwargs: Any) -> _FakeCapture:
        del kwargs
        cap = _FakeCapture(device=device)
        captures.append(cap)
        return cap

    monkeypatch.setattr(
        orch_mod,
        "get_stt_model_status",
        lambda _d: {"asr_ready": True, "vad_ready": True, "ready": True},
    )
    monkeypatch.setattr(orch_mod, "create_asr", _fake_create_asr)
    monkeypatch.setattr(orch_mod, "create_vad", _fake_create_vad)
    monkeypatch.setattr(orch_mod, "MicStreamCapture", _fake_capture)

    try:
        started = await orch.start_microphone()
        assert started is True
        assert isinstance(orch.stt_service.asr, _FakeReadyASR)
        assert orch.stt_service.asr.is_ready is True
        assert isinstance(orch.stt_service.vad, _FakeSileroVAD)
        assert calls == [
            ("asr", str(tmp_path / "models" / "stt")),
            ("vad", str(tmp_path / "models" / "stt")),
        ]
        assert len(captures) == 1
        assert captures[0].device is None
        assert captures[0].started is True
    finally:
        await orch.stop_microphone()
        await orch.close()
        await memory.close()


async def test_p2_4_start_microphone_recreates_capture_when_input_device_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod

    cfg = _make_cfg(tmp_path)
    preset, persona = _make_preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    orch = LiveSessionOrchestrator(
        config=cfg, preset=preset, persona=persona, memory_service=memory
    )
    captures: list[_FakeCapture] = []

    def _fake_capture(*, device: Any = None, **kwargs: Any) -> _FakeCapture:
        del kwargs
        cap = _FakeCapture(device=device)
        captures.append(cap)
        return cap

    monkeypatch.setattr(
        orch_mod,
        "get_stt_model_status",
        lambda _d: {"asr_ready": True, "vad_ready": False, "ready": True},
    )
    monkeypatch.setattr(orch_mod, "create_asr", lambda *_a, **_k: _FakeReadyASR())
    monkeypatch.setattr(orch_mod, "MicStreamCapture", _fake_capture)

    try:
        assert await orch.start_microphone() is True
        assert len(captures) == 1
        assert captures[0].device is None
        await orch.stop_microphone()

        orch.config.audio.input_device = "USB Mic Test"
        assert await orch.start_microphone() is True
        assert len(captures) == 2
        assert captures[1].device == "USB Mic Test"
        assert captures[0] is not captures[1]
        await orch.stop_microphone()

        # Unchanged device while stopped keeps the same capture instance.
        assert await orch.start_microphone() is True
        assert len(captures) == 2
    finally:
        await orch.stop_microphone()
        await orch.close()
        await memory.close()


async def test_p2_4_start_microphone_fails_truthfully_when_asr_stays_unready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod

    cfg = _make_cfg(tmp_path)
    preset, persona = _make_preset_persona()
    memory = MemoryService(base_dir=tmp_path)
    hints: list[str] = []
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        on_status_change=hints.append,
    )

    monkeypatch.setattr(
        orch_mod,
        "get_stt_model_status",
        lambda _d: {"asr_ready": True, "vad_ready": True, "ready": True},
    )
    # create_asr still yields an unready backend (e.g. corrupted download).
    monkeypatch.setattr(orch_mod, "create_asr", lambda *_a, **_k: _UnreadyASR())
    try:
        started = await orch.start_microphone()
        assert started is False
        assert orch.stt_service.asr.is_ready is False
        assert any("尚未就绪" in hint for hint in hints)
    finally:
        await orch.close()
        await memory.close()


class _UnreadyASR:
    backend_name = "noop"
    is_ready = False

    def transcribe(self, samples: Any, sample_rate: int = 16000) -> Any:
        del samples, sample_rate
        return None


async def test_p2_4_reload_voice_models_hot_reloads_tts_and_idle_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod

    cfg = _make_cfg(tmp_path)
    preset, persona = _make_preset_persona()
    memory = MemoryService(base_dir=tmp_path)

    class _FakeSynth:
        def __init__(self) -> None:
            self.reload_calls = 0

        def reload(self) -> bool:
            self.reload_calls += 1
            return True

        def is_real_model_ready(self) -> bool:
            return self.reload_calls > 0

    class _FakeTTS:
        def __init__(self) -> None:
            self._synthesizer = _FakeSynth()
            self._speaking_state_callback = None

        def set_speaking_state_callback(self, cb: Any) -> None:
            self._speaking_state_callback = cb

    tts = _FakeTTS()
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
    )
    monkeypatch.setattr(
        orch_mod,
        "get_stt_model_status",
        lambda _d: {"asr_ready": True, "vad_ready": True, "ready": True},
    )
    monkeypatch.setattr(orch_mod, "create_asr", lambda *_a, **_k: _FakeReadyASR())
    monkeypatch.setattr(orch_mod, "create_vad", lambda *_a, **_k: _FakeSileroVAD())

    try:
        # While STT is running, only TTS reloads.
        orch.stt_service._running = True
        report = orch.reload_voice_models()
        assert report["tts_reloaded"] is True
        assert report["tts_ready"] is True
        assert report["asr_reloaded"] is False
        assert report["vad_reloaded"] is False
        assert orch.stt_service.asr.is_ready is False

        # Once idle, newly downloaded ASR/VAD are picked up.
        orch.stt_service._running = False
        report = orch.reload_voice_models()
        assert report["asr_reloaded"] is True
        assert report["vad_reloaded"] is True
        assert report["asr_backend"] == "sensevoice-sherpa-onnx"
        assert report["vad_backend"] == "silero-vad"
        assert orch.stt_service.asr.is_ready is True
    finally:
        await orch.close()
        await memory.close()


# ---------------------------------------------------------------------------
# P2-5: stale-orchestrator guards, stale error-hint clear, cancel re-check
# ---------------------------------------------------------------------------


async def test_p2_5_home_page_guards_stale_orchestrator_callbacks(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import HomePresetsPage

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    ensure_builtin_assets(repo)
    preset = repo.list_presets()[0]

    page = HomePresetsPage(repo)
    page.open_running(preset)
    stale_orch = page._orchestrator
    assert stale_orch is not None
    stale_turn_cb = stale_orch._on_turn_result
    stale_tool_cb = stale_orch._on_tool_event
    stale_status_cb = stale_orch._on_status_change

    page.open_running(preset)
    current_orch = page._orchestrator
    assert current_orch is not None and current_orch is not stale_orch

    page.running_view.set_status_hint("保持当前提示")
    app.processEvents()
    log_count = page.running_view.log_list.count()
    subtitle_before = page.running_view.subtitle_label.text()

    stale_status_cb("过期状态提示")
    stale_tool_cb(ToolEvent(call_id="call-1", name="vts_set_emotion", ok=True))
    stale_turn_cb(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            user_name="观众",
            content="旧消息",
        ),
        AgentTurnResult(text="老 orchestrator 的回复", finish_reason="stop"),
    )
    app.processEvents()

    assert page.running_view.hint_label.text() == "保持当前提示"
    assert page.running_view.tool_status_label.text() == ""
    assert page.running_view.subtitle_label.text() == subtitle_before
    assert page.running_view.log_list.count() == log_count

    page.stop_preset()
    await asyncio.sleep(0.05)
    app.processEvents()


def test_p2_5_good_turn_clears_stale_llm_error_hint(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import HomePresetsPage

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    page = HomePresetsPage(repo)

    class _HintOrch:
        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, Any]:
            return {"asr_ready": True, "vad_ready": True}

    page._orchestrator = _HintOrch()  # type: ignore[assignment]
    event = StreamEvent(
        platform=Platform.TEST,
        event_type=EventType.TEST_MESSAGE,
        priority=EventPriority.P2_DANMAKU,
        user_name="主播",
        content="你好",
    )

    page.running_view.set_status_hint("大模型调用失败：timeout")
    app.processEvents()
    assert page.running_view.hint_label.text() == "大模型调用失败：timeout"

    page._on_orchestrator_turn_result(event, AgentTurnResult(text="你好呀", finish_reason="stop"))
    app.processEvents()
    assert page.running_view.hint_label.text() == ""

    page.running_view.set_status_hint("大模型调用失败：timeout")
    app.processEvents()
    page._on_orchestrator_turn_result(
        event, AgentTurnResult(finish_reason="error", error="boom")
    )
    app.processEvents()
    assert page.running_view.hint_label.text() == "大模型调用失败：timeout"

    page.running_view.set_status_hint("大模型调用失败：timeout")
    app.processEvents()
    page._on_orchestrator_turn_result(event, AgentTurnResult(finish_reason="cancelled"))
    app.processEvents()
    assert page.running_view.hint_label.text() == "大模型调用失败：timeout"
    page.close()


async def test_p2_5_toggle_mic_ignores_stale_orchestrator(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import HomePresetsPage

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    page = HomePresetsPage(repo)

    gate = asyncio.Event()

    class _SlowOrch:
        async def start_microphone(self) -> bool:
            await gate.wait()
            return True

        async def stop_microphone(self) -> None:
            pass

    page._orchestrator = _SlowOrch()  # type: ignore[assignment]
    page.running_view.set_mic_active(False)
    page._on_toggle_mic(True)
    await asyncio.sleep(0.01)
    page._orchestrator = None  # switched away before await completes
    gate.set()
    await asyncio.sleep(0.05)
    app.processEvents()
    assert page.running_view.mic_toggle_btn.isChecked() is False
    page.close()


async def test_p2_5_cancel_event_rechecked_after_speech_style_before_speak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset, persona = _make_preset_persona()
    cfg = _make_cfg(tmp_path)
    memory = MemoryService(base_dir=tmp_path)

    class _FakeAgent:
        registry = None

        async def run_turn(self, event: Any, **kwargs: Any) -> AgentTurnResult:
            del event, kwargs
            return AgentTurnResult(text="这是一句会被取消的回复", finish_reason="stop")

    class _FakeTTS:
        def __init__(self) -> None:
            self.spoken: list[str] = []
            self._speaking_state_callback = None

        def set_speaking_state_callback(self, cb: Any) -> None:
            self._speaking_state_callback = cb

        async def speak(self, text: str, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            self.spoken.append(text)
            return {}

        async def stop(self, fade_ms: int = 60) -> dict[str, Any]:
            del fade_ms
            return {}

    tts = _FakeTTS()
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        tts_service=tts,  # type: ignore[arg-type]
        memory_service=memory,
        agent=_FakeAgent(),  # type: ignore[arg-type]
    )

    async def _resolve_then_cancel() -> str:
        orch.cancel_current_turn()
        return "normal"

    monkeypatch.setattr(orch, "_resolve_reply_speech_style", _resolve_then_cancel)

    try:
        result = await orch.handle_event(
            StreamEvent(
                platform=Platform.TEST,
                event_type=EventType.TEST_MESSAGE,
                priority=EventPriority.P2_DANMAKU,
                user_name="主播",
                content="说句话",
            )
        )
        assert result.text == "这是一句会被取消的回复"
        assert tts.spoken == []
    finally:
        await orch.close()
        await memory.close()


def test_p2_5_settings_tab3_hint_points_to_vts_tab(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel

    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    dlg = SettingsDialog(repo)
    tab2 = dlg.tabs.widget(2)
    assert tab2 is not None
    assert dlg.audio_device_combo in tab2.findChildren(type(dlg.audio_device_combo))
    assert dlg.mic_device_combo in tab2.findChildren(type(dlg.mic_device_combo))
    texts = [label.text() for label in dlg.findChildren(QLabel)]
    assert not any("「VTS 与 MCP」页签" in text for text in texts)
    assert not any("可在本页上方调整" in text for text in texts)
    dlg.close()


# ---------------------------------------------------------------------------
# P2-6: PingResult.normalized_url redaction on failure paths
# ---------------------------------------------------------------------------


async def test_p2_6_ping_failures_redact_normalized_url() -> None:
    api_key = "sk-TOP-SECRET-4242"
    base_url = "https://alice:hunter2@api.example.com/v1?api_key=sk-TOP-SECRET-4242&x=1"

    def http_error_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(401, json={"error": {"message": "denied"}})

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def network_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    for handler in (http_error_handler, timeout_handler, network_error_handler):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await sniff_and_ping_llm(
                base_url=base_url,
                api_key=api_key,
                protocol=LLMProtocol.OPENAI_CHAT,
                model="m1",
                client=client,
            )
        assert result.ok is False
        assert api_key not in result.normalized_url
        assert "hunter2" not in result.normalized_url
        assert "[REDACTED]" in result.normalized_url

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_error_handler)) as client:
        empty_model = await sniff_and_ping_llm(
            base_url=base_url,
            api_key=api_key,
            protocol=LLMProtocol.OPENAI_CHAT,
            model="   ",
            client=client,
        )
    assert empty_model.ok is False
    assert api_key not in empty_model.normalized_url
    assert "hunter2" not in empty_model.normalized_url
    assert "[REDACTED]" in empty_model.normalized_url


# ---------------------------------------------------------------------------
# Review Round 1 regressions: P2-1 (UI write-back), P2-7, P2-8
# ---------------------------------------------------------------------------


def test_review_p2_1_settings_dialog_ping_result_does_not_write_redacted_url(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.llm.sniffer import PingResult
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    dlg = SettingsDialog(repo)
    real_url = "https://user:pass@relay.example/v1?api_key=SECRET123"
    dlg.base_url_edit.setText(real_url)
    dlg._apply_ping_result(
        PingResult(
            ok=True,
            normalized_url="https://[REDACTED]@relay.example/v1?api_key=[REDACTED]",
            message="连接成功",
        )
    )
    assert dlg.base_url_edit.text() == real_url
    assert "[REDACTED]" not in dlg.base_url_edit.text()
    dlg.close()


async def test_review_p2_7_refresh_voice_pack_state_reloads_off_gui_thread(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.window import HomePresetsPage

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    page = HomePresetsPage(repo)
    main_ident = threading.get_ident()
    calls: list[int] = []

    class _Orch:
        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, Any]:
            return {"asr_ready": True, "vad_ready": True}

        def reload_voice_models(self) -> dict[str, Any]:
            calls.append(threading.get_ident())
            return {"tts_reloaded": True}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

    page._orchestrator = _Orch()  # type: ignore[assignment]
    page.refresh_voice_pack_state()
    worker = page._reload_worker
    assert worker is not None
    assert worker.wait(5000)
    for _ in range(30):
        app.processEvents()
        if calls:
            break
        await asyncio.sleep(0.01)
    assert len(calls) == 1
    assert calls[0] != main_ident
    page.stop_preset()
    await asyncio.sleep(0.05)
    app.processEvents()
    page.close()


def test_review_p2_7_settings_saved_only_reloads_tts_when_dir_changed(
    tmp_path: Path,
) -> None:
    from openvts_live.models.config import AppConfig, AudioConfig
    from openvts_live.ui.window import OpenVTSMainWindow

    cfg = AppConfig(
        data_dir=str(tmp_path),
        audio=AudioConfig(tts_runtime_dir="D:/tts_runtime"),
    )
    reloads: list[bool] = []
    refresh_calls: list[bool] = []

    class _Home:
        running_view = SimpleNamespace(refresh_status=lambda: None)

        def on_config_updated(self, _cfg: object) -> None:
            pass

        def refresh_voice_pack_state(self, *, reload_models: bool = True) -> None:
            refresh_calls.append(reload_models)

    fake = SimpleNamespace(
        vts_controller=None,
        tts_service=None,
        memory_service=None,
        _tts_models_dir="D:/tts_runtime",
        home_page=_Home(),
    )
    fake._reload_tts_engine = lambda: reloads.append(True)  # type: ignore[attr-defined]

    OpenVTSMainWindow._on_settings_saved(fake, cfg)  # type: ignore[arg-type]
    assert reloads == []
    assert refresh_calls == [False]

    cfg2 = cfg.model_copy(deep=True)
    cfg2.audio.tts_runtime_dir = "D:/tts_runtime2"
    OpenVTSMainWindow._on_settings_saved(fake, cfg2)  # type: ignore[arg-type]
    assert reloads == [True]
    assert refresh_calls == [False, True]


async def test_review_p2_7_send_text_and_consolidate_ignore_stale_orchestrator(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.window import HomePresetsPage

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    running = RunningViewWidget(repo)
    hints: list[str] = []
    running.set_status_hint = hints.append  # type: ignore[method-assign]
    gate = asyncio.Event()

    async def slow_consolidate(preset: Any, force: bool = True) -> Any:
        del preset, force
        await gate.wait()
        raise RuntimeError("late consolidate failure")

    class _SlowOrch:
        preset = SimpleNamespace(id="p1")
        memory_service = SimpleNamespace(
            consolidator=SimpleNamespace(consolidate_now=slow_consolidate)
        )

        def is_llm_configured(self) -> bool:
            return True

        async def handle_user_text(self, text: str) -> Any:
            del text
            await gate.wait()
            raise RuntimeError("late send failure")

    class _FakeHome:
        _orchestrator: Any = None
        running_view = running

        def _schedule_task(self, coro_factory: Any) -> bool:
            asyncio.get_running_loop().create_task(coro_factory())
            return True

    _FakeHome.repo = repo  # type: ignore[attr-defined]
    fake = _FakeHome()
    fake._orchestrator = _SlowOrch()
    HomePresetsPage._on_send_text(fake, "hello")  # type: ignore[arg-type]
    await asyncio.sleep(0.01)
    fake._orchestrator = None
    gate.set()
    await asyncio.sleep(0.05)
    assert hints == []

    gate2 = asyncio.Event()

    async def slow_consolidate2(preset: Any, force: bool = True) -> Any:
        del preset, force
        await gate2.wait()
        raise RuntimeError("late consolidate failure 2")

    class _SlowOrch2:
        preset = SimpleNamespace(id="p1")
        memory_service = SimpleNamespace(
            consolidator=SimpleNamespace(consolidate_now=slow_consolidate2)
        )

    fake._orchestrator = _SlowOrch2()
    HomePresetsPage._on_consolidate_requested(fake, "p1")  # type: ignore[arg-type]
    await asyncio.sleep(0.01)
    fake._orchestrator = None
    gate2.set()
    await asyncio.sleep(0.05)
    assert hints == []
    running.close()


def test_review_p2_8_sniffer_strips_model_and_redacts_new_secret_keys() -> None:
    from openvts_live.llm.sniffer import redact_secret
    from openvts_live.storage.model_downloader import _redact_error

    url, _, _ = _build_probe_request(
        "https://generativelanguage.googleapis.com/v1beta",
        "k",
        LLMProtocol.GEMINI_NATIVE,
        "  models/gemini-2.5-flash  ",
    )
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    redacted = redact_secret(
        "https://x.test/?apikey=SECRET1&password=SECRET2&other=keep"
    )
    assert "SECRET1" not in redacted
    assert "SECRET2" not in redacted
    assert "other=keep" in redacted
    dl_redacted = _redact_error("https://x.test/?apikey=SECRET1&password=SECRET2")
    assert "SECRET1" not in dl_redacted
    assert "SECRET2" not in dl_redacted


def test_review_p2_8_zero_byte_model_files_are_ignored(tmp_path: Path) -> None:
    from openvts_live.stt.asr import find_sensevoice_models
    from openvts_live.stt.vad import find_silero_model

    (tmp_path / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    (tmp_path / "model.int8.onnx").write_bytes(b"")
    assert find_sensevoice_models(tmp_path) is None

    (tmp_path / "model.int8.onnx").write_bytes(b"m")
    (tmp_path / "tokens.txt").write_bytes(b"")
    assert find_sensevoice_models(tmp_path) is None
    (tmp_path / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    assert find_sensevoice_models(tmp_path) is not None

    silero_dir = tmp_path / "stt2"
    silero_dir.mkdir()
    (silero_dir / "silero_vad.onnx").write_bytes(b"")
    assert find_silero_model(silero_dir) is None
    (silero_dir / "silero_vad.onnx").write_bytes(b"v")
    assert find_silero_model(silero_dir) is not None


def test_review_r3_running_view_advanced_toggle_uses_ascii_arrows(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.running_view import RunningViewWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    view = RunningViewWidget(repo)
    assert view.advanced_toggle_btn.text() == "高级 >"
    assert "▸" not in view.advanced_toggle_btn.text()
    view.advanced_toggle_btn.setChecked(True)
    assert view.advanced_toggle_btn.text() == "高级 v"
    assert "▾" not in view.advanced_toggle_btn.text()
    view.advanced_toggle_btn.setChecked(False)
    assert view.advanced_toggle_btn.text() == "高级 >"
    view.close()

