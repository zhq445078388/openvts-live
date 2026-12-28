"""Tests for expressive speech styles and explicit action duration semantics."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from openvts_live.llm.agent import build_default_stage_tools
from openvts_live.llm.client import DirectLLMClient
from openvts_live.mcp_server import create_mcp_server
from openvts_live.mcp_server.protocols import (
    StubMemoryBackend,
    StubTTSBackend,
    StubVTSBackend,
)
from openvts_live.mcp_server.tool_docs import MCP_SERVER_INSTRUCTIONS, TOOL_SPECS
from openvts_live.memory import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, LLMConfig, LLMProtocol, MCPConfig
from openvts_live.models.vts import (
    RECOMMENDED_ACTION_DURATIONS,
    ActionName,
    EmotionName,
    VTSActiveActionState,
    VTSStateSnapshot,
    format_avatar_state_context,
    format_recommended_action_durations,
    suggested_speech_style,
)
from openvts_live.runtime import LiveSessionOrchestrator
from openvts_live.tts.service import TTSService
from openvts_live.tts.speech_style import (
    SPEECH_STYLE_IDS,
    SPEECH_STYLES,
    apply_speech_style,
    normalize_speech_style,
)
from openvts_live.vts import MotionMixer, VTSController
from openvts_live.vts.profiles import VBRIDGER_ONLY_PARAMETERS, VTSProfileAdapter

SAMPLE_RATE = 24000


def _tone_mix(sample_rate: int = SAMPLE_RATE, duration_sec: float = 1.0) -> np.ndarray:
    t = np.arange(int(round(sample_rate * duration_sec)), dtype=np.float64) / sample_rate
    signal = 0.45 * np.sin(2.0 * np.pi * 300.0 * t) + 0.45 * np.sin(2.0 * np.pi * 4200.0 * t)
    return signal.astype(np.float32)


def _band_energy(
    samples: np.ndarray,
    low_hz: float,
    high_hz: float | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> float:
    spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64))
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    mask = freqs >= low_hz
    if high_hz is not None:
        mask &= freqs <= high_hz
    return float(power[mask].sum())


def _db(ratio: float) -> float:
    return 10.0 * float(np.log10(max(ratio, 1e-30)))


def _extract_numeric_bounds(prop: dict[str, Any]) -> dict[str, float]:
    keys = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    bounds = {key: prop[key] for key in keys if key in prop}
    for sub in prop.get("anyOf", []):
        if isinstance(sub, dict):
            for key in keys:
                if key in sub:
                    bounds[key] = sub[key]
    return bounds


def _extract_payload(result: Any) -> dict[str, Any]:
    assert not result.is_error
    if isinstance(result.structured_content, dict):
        return result.structured_content
    assert result.content
    return json.loads(result.content[0].text)


@dataclass(slots=True)
class _ToneAudio:
    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    engine_name: str = "tone-test"
    voice_id: str = "tone_voice"


class _ToneSynthesizer:
    def __init__(self) -> None:
        self.raw_samples = _tone_mix(SAMPLE_RATE, 0.5)
        self.calls: list[str] = []

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
    ) -> _ToneAudio:
        del voice_profile, voice_id, speed, pitch_shift
        self.calls.append(text)
        return _ToneAudio(
            samples=self.raw_samples.copy(),
            sample_rate=SAMPLE_RATE,
            duration_sec=0.5,
        )


class _RecordingPlayer:
    def __init__(self) -> None:
        self.headless = True
        self.played: list[np.ndarray] = []

    @property
    def device(self) -> None:
        return None

    async def play(
        self,
        samples: Any,
        sample_rate: int,
        on_lipsync: Any = None,
        on_progress: Any = None,
        realtime: bool = True,
    ) -> bool:
        del sample_rate, on_lipsync, on_progress, realtime
        self.played.append(np.asarray(samples, dtype=np.float32).copy())
        return True

    async def stop(self, fade_ms: int = 120) -> None:
        del fade_ms


class _SpyTTSService(TTSService):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.speak_calls: list[dict[str, Any]] = []

    async def speak(self, text: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.speak_calls.append(
            {"text": text, "speech_style": kwargs.get("speech_style", "normal")}
        )
        return await super().speak(text, *args, **kwargs)


async def _wait_for_playback(
    player: _RecordingPlayer,
    *,
    expected_count: int,
) -> None:
    for _ in range(300):
        if len(player.played) >= expected_count:
            await asyncio.sleep(0)
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for auto-speak playback")


def _make_config(data_dir: Path) -> AppConfig:
    return AppConfig(
        data_dir=str(data_dir),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="sk-test-speech-style",
        ),
    )


def _make_preset_and_persona() -> tuple[CharacterPreset, RolePersona]:
    persona = RolePersona(id="persona-speech", name="小璃", system_prompt="你是活泼的虚拟主播。")
    preset = CharacterPreset(
        id="preset-speech",
        name="小璃直播间",
        persona_id=persona.id,
        voice_pack_id="voice-speech",
        long_term_vault_id="vault-speech",
    )
    return preset, persona


def _openai_text_response(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}
            ]
        },
    )


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_speech_style_metadata_and_normal_passthrough() -> None:
    assert SPEECH_STYLE_IDS == ("normal", "tongue_out", "cheek_puff")
    assert [info.label for info in SPEECH_STYLES] == ["正常", "吐舌含糊", "鼓腮闷声"]
    assert normalize_speech_style(None) == "normal"
    assert normalize_speech_style("") == "normal"
    assert normalize_speech_style("tongue_out") == "tongue_out"
    with pytest.raises(ValueError):
        normalize_speech_style("whisper")

    signal = _tone_mix()
    normal = apply_speech_style(signal, SAMPLE_RATE, "normal")
    assert np.array_equal(normal, signal)
    assert normal.dtype == np.float32
    assert normal is not signal

    empty = apply_speech_style(np.zeros(0, dtype=np.float32), SAMPLE_RATE, "cheek_puff")
    assert empty.size == 0
    silence = apply_speech_style(np.zeros(2400, dtype=np.float32), SAMPLE_RATE, "tongue_out")
    assert np.all(silence == 0.0)
    with pytest.raises(ValueError):
        apply_speech_style(signal, 0, "normal")
    with pytest.raises(ValueError):
        apply_speech_style(signal, SAMPLE_RATE, "bogus")


def test_tongue_out_vs_cheek_puff_acoustic_separation() -> None:
    signal = _tone_mix()
    normal = apply_speech_style(signal, SAMPLE_RATE, "normal")
    tongue = apply_speech_style(signal, SAMPLE_RATE, "tongue_out")
    cheek = apply_speech_style(signal, SAMPLE_RATE, "cheek_puff")

    for output in (tongue, cheek):
        assert output.dtype == np.float32
        assert output.shape == signal.shape
        assert bool(np.all(np.isfinite(output)))
        assert float(np.max(np.abs(output))) <= 1.0
    assert float(np.max(np.abs(cheek))) <= 0.98

    normal_high = _band_energy(normal, 2000.0)
    tongue_high = _band_energy(tongue, 2000.0)
    cheek_high = _band_energy(cheek, 2000.0)

    tongue_high_db = _db(tongue_high / normal_high)
    cheek_high_db = _db(cheek_high / normal_high)
    assert -12.0 <= tongue_high_db <= -2.0
    assert cheek_high_db <= -12.0
    assert _db(tongue_high / cheek_high) >= 12.0

    normal_low = _band_energy(normal, 250.0, 600.0)
    tongue_low_db = _db(_band_energy(tongue, 250.0, 600.0) / normal_low)
    cheek_low_db = _db(_band_energy(cheek, 250.0, 600.0) / normal_low)
    assert -3.0 <= tongue_low_db <= 4.0
    assert cheek_low_db >= 0.5

    input_rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    tongue_rms = float(np.sqrt(np.mean(tongue.astype(np.float64) ** 2)))
    cheek_rms = float(np.sqrt(np.mean(cheek.astype(np.float64) ** 2)))
    assert tongue_rms == pytest.approx(input_rms, rel=0.02)
    assert 0.75 <= cheek_rms / input_rms <= 0.86

    t = np.arange(SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    vowel_only = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    styled_vowel = apply_speech_style(vowel_only, SAMPLE_RATE, "tongue_out")
    interior = slice(2400, -2400)
    assert float(np.max(np.abs(styled_vowel[interior] - vowel_only[interior]))) < 0.005

    assert np.array_equal(apply_speech_style(signal, SAMPLE_RATE, "tongue_out"), tongue)


async def test_tts_service_applies_speech_style_before_playback() -> None:
    synth = _ToneSynthesizer()
    player = _RecordingPlayer()
    service = TTSService(synth, player=player, realtime=False)  # type: ignore[arg-type]
    await service.start()
    try:
        first = await service.speak("正常一句", wait_done=True)
        second = await service.speak("吐舌一句", wait_done=True, speech_style="tongue_out")
        third = await service.speak("鼓腮一句", wait_done=True, speech_style="cheek_puff")
        status = await service.get_status()
    finally:
        await service.close()

    assert first["speech_style"] == "normal"
    assert second["speech_style"] == "tongue_out"
    assert third["speech_style"] == "cheek_puff"
    assert status["last_speech_style"] == "cheek_puff"

    assert len(player.played) == 3
    raw, tongue, cheek = player.played
    assert np.array_equal(raw, synth.raw_samples)
    raw_high = _band_energy(raw, 2000.0)
    tongue_high = _band_energy(tongue, 2000.0)
    cheek_high = _band_energy(cheek, 2000.0)
    assert _db(tongue_high / raw_high) < -2.0
    assert _db(cheek_high / raw_high) <= -12.0
    assert _db(tongue_high / cheek_high) >= 12.0

    with pytest.raises(ValueError):
        await service.speak("不存在的效果", speech_style="bogus")  # type: ignore[arg-type]


async def test_stub_mcp_and_live_agent_speech_style_wiring() -> None:
    stub = StubTTSBackend()
    record = await stub.speak("你好", speech_style="tongue_out")
    assert record["speech_style"] == "tongue_out"
    assert stub.last_speech_style == "tongue_out"
    assert (await stub.get_status())["last_speech_style"] == "tongue_out"

    server = create_mcp_server(tts_backend=stub)
    payload = _extract_payload(
        await server.call_tool("tts_speak", {"text": "鼓腮", "speech_style": "cheek_puff"})
    )
    assert payload["speech_style"] == "cheek_puff"
    assert stub.last_speech_style == "cheek_puff"
    with pytest.raises(ToolError):
        await server.call_tool("tts_speak", {"text": "无效", "speech_style": "bogus"})

    stub_agent = StubTTSBackend()
    registry = build_default_stage_tools(tts_backend=stub_agent)
    await registry.invoke("tts_speak", {"text": "大舌头", "speech_style": "tongue_out"})
    assert stub_agent.last_speech_style == "tongue_out"
    assert stub_agent.utterances[-1]["speech_style"] == "tongue_out"


def test_avatar_state_context_includes_speech_style_hints() -> None:
    cases = (
        (ActionName.TONGUE_OUT, "tongue_out", "当前正在吐舌", "大舌头含糊效果"),
        (ActionName.SILLY_FACE, "tongue_out", "当前正在吐舌", "大舌头含糊效果"),
        (ActionName.CHEEK_PUFF, "cheek_puff", "当前正在鼓腮", "闷声含糊效果"),
    )
    for action, style, phrase, effect in cases:
        snapshot = VTSStateSnapshot(
            tracking_profile="vbridger",
            active_actions=[action],
            active_action_details=[
                VTSActiveActionState(action=action, hold=True, intensity=0.9)
            ],
        )
        ctx = format_avatar_state_context(snapshot)
        assert f'tts_speak(speech_style="{style}")' in ctx
        assert phrase in ctx
        assert effect in ctx
        assert f"{action.value}（持续保持中）" in ctx
        assert suggested_speech_style(snapshot) == style

    neutral = format_avatar_state_context(VTSStateSnapshot())
    assert "tts_speak(" not in neutral
    assert suggested_speech_style(VTSStateSnapshot()) is None

    transient = VTSStateSnapshot(
        active_action_details=[
            VTSActiveActionState(
                action=ActionName.TONGUE_OUT,
                remaining_sec=0.4,
                intensity=0.7,
                hold=False,
            )
        ]
    )
    assert suggested_speech_style(transient) == "tongue_out"

    both = VTSStateSnapshot(active_actions=[ActionName.TONGUE_OUT, ActionName.CHEEK_PUFF])
    assert suggested_speech_style(both) == "cheek_puff"
    both_ctx = format_avatar_state_context(both)
    assert 'speech_style="tongue_out"' in both_ctx
    assert 'speech_style="cheek_puff"' in both_ctx


def test_recommended_action_durations_cover_all_actions() -> None:
    expected = {
        ActionName.NOD: 1.0,
        ActionName.SHAKE_HEAD: 1.2,
        ActionName.TILT_HEAD: 1.5,
        ActionName.SWAY_LR: 2.0,
        ActionName.BOUNCE_UD: 1.4,
        ActionName.SHIVER: 1.2,
        ActionName.SURPRISE_JUMP: 0.9,
        ActionName.WINK: 0.8,
        ActionName.TONGUE_OUT: 1.6,
        ActionName.POUT: 2.0,
        ActionName.CHEEK_PUFF: 2.0,
        ActionName.SILLY_FACE: 1.8,
    }
    assert set(RECOMMENDED_ACTION_DURATIONS) == set(ActionName)
    assert expected == RECOMMENDED_ACTION_DURATIONS
    table = format_recommended_action_durations()
    for action, seconds in expected.items():
        assert f"{action.value}={seconds:.1f}s" in table


def test_mixer_perform_action_duration_semantics() -> None:
    for action in ActionName:
        mixer = MotionMixer(idle_enabled=False)
        mixer.perform_action(action)
        details = mixer.active_action_details()
        assert len(details) == 1
        assert details[0]["action"] == action.value
        assert details[0]["remaining_sec"] == pytest.approx(RECOMMENDED_ACTION_DURATIONS[action])
        assert details[0]["hold"] is False
        mixer.tick(dt=RECOMMENDED_ACTION_DURATIONS[action] - 0.05)
        assert mixer.active_actions == [action]
        mixer.tick(dt=0.1)
        assert mixer.active_actions == []

    held = MotionMixer(idle_enabled=False)
    held.perform_action(ActionName.TONGUE_OUT, intensity=0.9, duration=0)
    frame: dict[str, float] = {}
    for _ in range(300):
        frame = held.tick(dt=1.0 / 60.0)
    assert held.active_actions == [ActionName.TONGUE_OUT]
    details = held.active_action_details()
    assert len(details) == 1
    assert details[0]["hold"] is True
    assert details[0]["remaining_sec"] is None
    assert frame["TongueOut"] > 0.5

    timed = MotionMixer(idle_enabled=False)
    timed.perform_action(ActionName.NOD, intensity=0.8, duration=1.0)
    timed.tick(dt=0.9)
    assert timed.active_actions == [ActionName.NOD]
    timed.tick(dt=0.2)
    assert timed.active_actions == []

    with pytest.raises(ValueError):
        timed.perform_action(ActionName.NOD, duration=-0.1)


async def test_controller_duration_zero_hold_and_timed_clear_with_state_context() -> None:
    controller = VTSController(client=None, tracking_profile="vbridger")
    held = await controller.perform_action(ActionName.TONGUE_OUT, intensity=0.9, duration=0)
    assert held["duration"] == 0.0
    for _ in range(180):
        controller.mixer.tick(dt=1.0 / 60.0)
    state = await controller.get_state()
    assert state.active_actions == [ActionName.TONGUE_OUT]
    detail = state.active_action_details[0]
    assert detail.hold is True
    assert detail.remaining_sec is None
    ctx = format_avatar_state_context(state)
    assert "tongue_out（持续保持中）" in ctx
    assert 'tts_speak(speech_style="tongue_out")' in ctx

    await controller.perform_action(
        ActionName.CHEEK_PUFF,
        intensity=0.9,
        duration=0,
        clear_previous=True,
    )
    for _ in range(180):
        controller.mixer.tick(dt=1.0 / 60.0)
    state = await controller.get_state()
    assert state.active_actions == [ActionName.CHEEK_PUFF]
    assert state.active_action_details[0].hold is True
    ctx = format_avatar_state_context(state)
    assert "cheek_puff（持续保持中）" in ctx
    assert 'tts_speak(speech_style="cheek_puff")' in ctx
    assert controller.mixer.cheek_puff_closure > 0.99

    controller.mixer.clear_actions()
    await controller.perform_action(ActionName.NOD, intensity=0.8, duration=1.0)
    controller.mixer.tick(dt=0.9)
    assert ActionName.NOD in controller.mixer.active_actions
    controller.mixer.tick(dt=0.2)
    assert controller.mixer.active_actions == []


async def test_stub_mcp_and_agent_duration_contracts() -> None:
    stub = StubVTSBackend()
    default_record = await stub.perform_action(ActionName.NOD, intensity=0.7)
    assert default_record["duration"] == 1.0
    state = await stub.get_state()
    assert state.active_action_details[0].remaining_sec == pytest.approx(1.0)
    assert state.active_action_details[0].hold is False

    hold_record = await stub.perform_action(ActionName.WINK, intensity=0.8, duration=0)
    assert hold_record["duration"] == 0.0
    state = await stub.get_state()
    wink_detail = next(d for d in state.active_action_details if d.action is ActionName.WINK)
    assert wink_detail.hold is True
    assert wink_detail.remaining_sec is None

    with pytest.raises(ValueError):
        await stub.perform_action(ActionName.NOD, duration=-0.1)

    server = create_mcp_server(vts_backend=StubVTSBackend())
    default_payload = _extract_payload(
        await server.call_tool("vts_perform_action", {"action": "nod"})
    )
    assert default_payload["duration"] == 1.0
    hold_payload = _extract_payload(
        await server.call_tool("vts_perform_action", {"action": "tongue_out", "duration": 0})
    )
    assert hold_payload["duration"] == 0.0
    timed_payload = _extract_payload(
        await server.call_tool("vts_perform_action", {"action": "nod", "duration": 1.0})
    )
    assert timed_payload["duration"] == 1.0
    with pytest.raises(ToolError):
        await server.call_tool("vts_perform_action", {"action": "nod", "duration": -0.1})

    agent_vts = StubVTSBackend()
    registry = build_default_stage_tools(vts_backend=agent_vts)
    default_agent = await registry.invoke("vts_perform_action", {"action": "nod"})
    assert default_agent["duration"] == 1.0
    hold_agent = await registry.invoke(
        "vts_perform_action", {"action": "cheek_puff", "duration": 0}
    )
    assert hold_agent["duration"] == 0.0
    state = await agent_vts.get_state()
    cheek_detail = next(
        d for d in state.active_action_details if d.action is ActionName.CHEEK_PUFF
    )
    assert cheek_detail.hold is True
    assert cheek_detail.remaining_sec is None


async def test_tool_docs_and_schemas_cover_speech_styles_and_durations() -> None:
    table = format_recommended_action_durations()
    action_spec = TOOL_SPECS["vts_perform_action"]
    duration_param = action_spec["parameters"]["duration"]
    assert duration_param["minimum"] == 0.0
    assert duration_param["maximum"] == 60.0
    assert "exclusiveMinimum" not in duration_param
    assert "duration=0" in action_spec["description"]
    assert "持续保持中" in action_spec["description"]
    assert "duration=0" in MCP_SERVER_INSTRUCTIONS

    for action in ActionName:
        token = f"{action.value}={RECOMMENDED_ACTION_DURATIONS[action]:.1f}s"
        assert token in table
        assert token in action_spec["description"]
        assert token in duration_param["description"]
        assert token in MCP_SERVER_INSTRUCTIONS

    tts_spec = TOOL_SPECS["tts_speak"]
    for style in ("normal", "tongue_out", "cheek_puff"):
        assert style in tts_spec["description"]
        assert style in tts_spec["parameters"]["speech_style"]["description"]
        assert style in MCP_SERVER_INSTRUCTIONS
    assert tts_spec["parameters"]["speech_style"]["enum"] == list(SPEECH_STYLE_IDS)

    server = create_mcp_server(config=MCPConfig(server_name="test-speech-bounds"))
    mcp_by_name = {tool.name: tool for tool in await server.list_tools()}
    registry = build_default_stage_tools(
        vts_backend=StubVTSBackend(),
        tts_backend=StubTTSBackend(),
        memory_backend=StubMemoryBackend(),
    )
    definitions = {definition.name: definition for definition in registry.list_definitions()}

    for prop in (
        mcp_by_name["vts_perform_action"].input_schema["properties"]["duration"],
        definitions["vts_perform_action"].parameters["properties"]["duration"],
    ):
        assert _extract_numeric_bounds(prop) == {"minimum": 0.0, "maximum": 60.0}
    for prop in (
        mcp_by_name["tts_speak"].input_schema["properties"]["speech_style"],
        definitions["tts_speak"].parameters["properties"]["speech_style"],
    ):
        assert set(prop["enum"]) == set(SPEECH_STYLE_IDS)


async def test_orchestrator_auto_applies_speech_style_for_held_poses(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    controller = VTSController(client=None, tracking_profile="vbridger")
    llm_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        llm_requests.append(json.loads(request.content.decode("utf-8")))
        return _openai_text_response("好的呀，我这就说。")

    llm_client = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    synth = _ToneSynthesizer()
    player = _RecordingPlayer()
    tts = _SpyTTSService(synth, player=player, realtime=False)  # type: ignore[arg-type]
    await tts.start()
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=controller,
        tts_service=tts,
        memory_service=memory,
        llm_client=llm_client,
    )
    try:
        await orch.handle_user_text("第一句")
        await _wait_for_playback(player, expected_count=1)
        assert tts.speak_calls[-1]["speech_style"] == "normal"
        assert np.array_equal(player.played[-1], synth.raw_samples)

        await controller.perform_action(ActionName.TONGUE_OUT, intensity=0.9, duration=0)
        await orch.handle_user_text("第二句")
        await _wait_for_playback(player, expected_count=2)
        assert tts.speak_calls[-1]["speech_style"] == "tongue_out"
        raw_high = _band_energy(synth.raw_samples, 2000.0)
        assert _db(_band_energy(player.played[-1], 2000.0) / raw_high) < -2.0
        user_msg = llm_requests[-1]["messages"][1]["content"]
        assert 'tts_speak(speech_style="tongue_out")' in user_msg
        assert "tongue_out（持续保持中）" in user_msg

        await controller.perform_action(
            ActionName.CHEEK_PUFF,
            intensity=0.9,
            duration=0,
            clear_previous=True,
        )
        await orch.handle_user_text("第三句")
        await _wait_for_playback(player, expected_count=3)
        assert tts.speak_calls[-1]["speech_style"] == "cheek_puff"
        assert _db(_band_energy(player.played[-1], 2000.0) / raw_high) <= -12.0
        user_msg = llm_requests[-1]["messages"][1]["content"]
        assert 'tts_speak(speech_style="cheek_puff")' in user_msg
        assert "cheek_puff（持续保持中）" in user_msg
    finally:
        await orch.close()
        await tts.close()
        await llm_client.aclose()
        await memory.close()


def test_ios_mode_emits_zero_vb_parameters_for_zero_duration_held_poses() -> None:
    ios = VTSProfileAdapter("ios")
    for action in (
        ActionName.TONGUE_OUT,
        ActionName.CHEEK_PUFF,
        ActionName.SILLY_FACE,
        ActionName.POUT,
        ActionName.WINK,
    ):
        mixer = MotionMixer(idle_enabled=False)
        mixer.set_lipsync_level(0.85)
        mixer.set_emotion(EmotionName.HAPPY, intensity=0.8)
        mixer.perform_action(action, intensity=1.0, duration=0)
        for _ in range(60):
            raw = mixer.tick(dt=1.0 / 60.0)
            lip = mixer.lipsync_level * (1.0 - mixer.cheek_puff_closure)
            frame = ios.translate_frame(
                raw,
                lip_level=lip,
                emotion=mixer.active_emotion,
                emotion_intensity=mixer.emotion_intensity,
                elapsed_t=mixer.current_time,
            )
            leaked = set(frame) & VBRIDGER_ONLY_PARAMETERS
            assert not leaked, f"ios leaked VB params for {action.value}: {sorted(leaked)}"
            assert "MouthOpen" in frame


def test_ui_exposes_compact_speech_style_selectors(qt_app, tmp_path: Path, monkeypatch) -> None:
    del qt_app
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QWidget

    from openvts_live.models.assets import VoiceTrackSourceType
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import voice_picker as vp_mod
    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.voice_picker import PREVIEW_BUTTON_LABELS, VoiceMixerDialog

    started: list[str] = []
    stopped: list[str] = []

    class _FakePreviewWorker(QWidget):
        finished_preview = Signal(bool, str)
        finished = Signal()

        def __init__(self, pack, *, speech_style="normal", **kwargs) -> None:
            super().__init__(None)
            self.pack = pack
            self.speech_style = speech_style
            self.kwargs = kwargs
            self._running = False

        def start(self) -> None:
            self._running = True
            started.append(self.speech_style)

        def isRunning(self) -> bool:
            return self._running

        def request_stop(self) -> None:
            if self._running:
                stopped.append(self.speech_style)
            self._running = False
            self.finished.emit()

        def wait(self, _ms: int = 0) -> bool:
            self._running = False
            self.finished.emit()
            return True

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _FakePreviewWorker)

    repo = AssetRepository(tmp_path / "speech_style_ui")
    mixer = VoiceMixerDialog(repo)
    assert set(mixer._preview_buttons) == set(SPEECH_STYLE_IDS)
    assert [mixer._preview_buttons[style_id].text() for style_id in SPEECH_STYLE_IDS] == [
        "试听（正常）",
        "试听（吐舌）",
        "试听（鼓嘴）",
    ]
    assert not hasattr(mixer, "preview_btn")

    # Configure one track so audition starts cleanly
    mixer._tracks[0].source_type = VoiceTrackSourceType.BUILTIN
    mixer._tracks[0].voice_id = "zf_001"
    mixer._tracks[0].label = "zf_001"
    mixer._rebuild_track_rows()

    # Clicking directly starts a modal preview; changing style is blocked until it ends
    mixer._preview_buttons["normal"].click()
    assert started == ["normal"]
    assert mixer._preview_buttons["normal"].text() == "停止试听"
    assert mixer._preview_buttons["tongue_out"].text() == "试听（吐舌）"
    assert mixer._preview_buttons["cheek_puff"].text() == "试听（鼓嘴）"
    progress = mixer._preview_progress_dialog
    assert progress is not None and progress.isVisible()

    # Mid-preview switch does not overlap; the modal dialog must be cancelled first
    mixer._preview_buttons["tongue_out"].click()
    assert stopped == []
    assert started == ["normal"]
    progress.cancel_btn.click()
    assert stopped == ["normal"]
    assert mixer._preview_worker is None
    assert mixer._preview_buttons["normal"].text() == "试听（正常）"

    mixer._preview_buttons["tongue_out"].click()
    assert started == ["normal", "tongue_out"]
    progress = mixer._preview_progress_dialog
    assert progress is not None
    progress.cancel_btn.click()
    assert stopped == ["normal", "tongue_out"]
    assert mixer._preview_worker is None

    mixer._preview_buttons["cheek_puff"].click()
    assert started == ["normal", "tongue_out", "cheek_puff"]
    assert mixer._preview_buttons["cheek_puff"].text() == "停止试听"
    progress = mixer._preview_progress_dialog
    assert progress is not None
    progress.cancel_btn.click()
    assert stopped == ["normal", "tongue_out", "cheek_puff"]
    assert [mixer._preview_buttons[sid].text() for sid in SPEECH_STYLE_IDS] == [
        PREVIEW_BUTTON_LABELS[sid] for sid in SPEECH_STYLE_IDS
    ]

    # Worker finishing resets all labels cleanly
    mixer._preview_buttons["normal"].click()
    active_worker = mixer._preview_worker
    active_worker._running = False
    active_worker.finished_preview.emit(True, "试听完成")
    active_worker.finished.emit()
    assert [mixer._preview_buttons[sid].text() for sid in SPEECH_STYLE_IDS] == [
        PREVIEW_BUTTON_LABELS[sid] for sid in SPEECH_STYLE_IDS
    ]
    assert mixer.preview_status_label.text() == "试听完成"
    mixer.close()

    running = RunningViewWidget(repo)
    assert set(running._style_buttons) == set(SPEECH_STYLE_IDS)
    running.advanced_toggle_btn.click()
    running._style_buttons["tongue_out"].click()
    assert running._speech_style == "tongue_out"
    assert running._style_buttons["tongue_out"].isChecked() is True
    running.close()
