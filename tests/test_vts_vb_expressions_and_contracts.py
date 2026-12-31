"""Tests for VBridger expressive actions, dual-profile isolation, and MCP/LiveAgent contracts."""

from __future__ import annotations

import asyncio
import math
import re
import time
from pathlib import Path
from typing import Any

import pytest

from openvts_live.llm.agent import build_default_stage_tools
from openvts_live.mcp_server import create_mcp_server
from openvts_live.mcp_server.protocols import (
    StubMemoryBackend,
    StubTTSBackend,
    StubVTSBackend,
)
from openvts_live.mcp_server.tool_docs import (
    AGENT_EXTRA_TOOL_NAMES,
    MCP_SERVER_INSTRUCTIONS,
    MCP_TOOL_NAMES,
    TOOL_SPECS,
)
from openvts_live.models.assets import RolePersona
from openvts_live.models.config import MCPConfig, VTSConfig
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.runtime.orchestrator import build_persona_system_prompt
from openvts_live.vts import (
    MockVTSServer,
    MotionMixer,
    VTSClient,
    VTSController,
    evaluate_action,
)
from openvts_live.vts.profiles import (
    OFFLINE_VBRIDGER_PARAMETERS,
    VBRIDGER_CUSTOM_PARAMETER_SPECS,
    VBRIDGER_ONLY_PARAMETERS,
    VBRIDGER_PARAMETER_BOUNDS,
    VTSProfileAdapter,
)

NEW_EXPRESSIVE_ACTIONS: tuple[ActionName, ...] = (
    ActionName.TONGUE_OUT,
    ActionName.POUT,
    ActionName.CHEEK_PUFF,
    ActionName.SILLY_FACE,
    ActionName.WINK,
)
ALL_ACTION_VALUES = {action.value for action in ActionName}


def _sample_curve(
    action: ActionName,
    *,
    duration: float = 1.0,
    intensity: float = 1.0,
    steps: int = 120,
) -> list[dict[str, float]]:
    return [
        evaluate_action(
            action,
            elapsed=(duration * index) / steps,
            duration=duration,
            intensity=intensity,
            repeat=1,
        )
        for index in range(steps + 1)
    ]


def _peak(series: list[dict[str, float]], param: str) -> float:
    return max(abs(sample.get(param, 0.0)) for sample in series)


def _min(series: list[dict[str, float]], param: str) -> float:
    return min(sample.get(param, 0.0) for sample in series)


def _max(series: list[dict[str, float]], param: str) -> float:
    return max(sample.get(param, 0.0) for sample in series)


def test_vb_parameter_specs_filters_and_action_enum_complete() -> None:
    spec_names = {spec.name for spec in VBRIDGER_CUSTOM_PARAMETER_SPECS}
    assert {"CheekPuff", "TongueOut"}.issubset(spec_names)
    for spec in VBRIDGER_CUSTOM_PARAMETER_SPECS:
        if spec.name in {"CheekPuff", "TongueOut"}:
            assert spec.min == 0.0
            assert spec.max == 1.0
            assert spec.default_value == 0.0
            assert spec.added is True

    assert {"CheekPuff", "TongueOut"}.issubset(VBRIDGER_ONLY_PARAMETERS)
    assert {"CheekPuff", "TongueOut"}.issubset(set(OFFLINE_VBRIDGER_PARAMETERS))
    assert VBRIDGER_PARAMETER_BOUNDS["CheekPuff"] == (0.0, 1.0)
    assert VBRIDGER_PARAMETER_BOUNDS["TongueOut"] == (0.0, 1.0)

    assert len(ActionName) == 12
    assert {
        "tongue_out",
        "pout",
        "cheek_puff",
        "silly_face",
        "wink",
    }.issubset(ALL_ACTION_VALUES)


@pytest.mark.parametrize("action", NEW_EXPRESSIVE_ACTIONS)
def test_new_expressive_action_curves_are_smooth_and_bounded(action: ActionName) -> None:
    series = _sample_curve(action, duration=1.0, intensity=1.0, steps=120)
    assert evaluate_action(action, elapsed=0.0, duration=1.0, intensity=1.0) != {}
    assert evaluate_action(action, elapsed=0.0, duration=1.0, intensity=0.0) == {}
    assert evaluate_action(action, elapsed=1.0, duration=1.0, intensity=1.0) == {}
    assert all(math.isfinite(value) for sample in series for value in sample.values())

    keys = sorted({key for sample in series for key in sample})
    for key in keys:
        values = [sample.get(key, 0.0) for sample in series]
        assert abs(values[0]) < 1e-6
        assert abs(values[-1]) < 1e-6
        step_deltas = [abs(b - a) for a, b in zip(values, values[1:], strict=False)]
        limit = 3.0 if key.startswith(("FaceAngle", "BodyAngle")) else 0.2
        assert max(step_deltas) < limit

    if action == ActionName.TONGUE_OUT:
        assert 0.8 <= _max(series, "TongueOut") <= 1.0
        assert 0.35 - 1e-6 <= _max(series, "JawOpen") <= 0.55 + 1e-6
        assert _max(series, "MouthOpen") > 0.15
        assert _peak(series, "FaceAngleZ") >= 4.0
    elif action == ActionName.POUT:
        assert 0.65 - 1e-6 <= _max(series, "MouthPucker") <= 0.95 + 1e-6
        assert 0.4 - 1e-6 <= _max(series, "MouthShrug") <= 0.6 + 1e-6
        assert 0.25 - 1e-6 <= _max(series, "CheekPuff") <= 0.4 + 1e-6
        assert _min(series, "MouthSmile") <= -0.2
        assert _min(series, "Brows") <= -0.12
        assert _peak(series, "FaceAngleZ") >= 3.5
    elif action == ActionName.CHEEK_PUFF:
        assert 0.8 <= _max(series, "CheekPuff") <= 1.0
        assert 0.18 - 1e-6 <= _max(series, "MouthPucker") <= 0.25 + 1e-6
        assert _max(series, "MouthOpen") == 0.0
        assert _max(series, "JawOpen") == 0.0
        assert _peak(series, "FaceAngleY") >= 3.0
    elif action == ActionName.SILLY_FACE:
        assert 0.85 <= _max(series, "TongueOut") <= 1.0
        assert _max(series, "MouthX") >= 0.5
        assert _min(series, "MouthX") <= -0.5
        assert 0.75 <= _max(series, "EyeSquintLeft") <= 0.85
        assert 0.4 <= _max(series, "JawOpen") <= 0.5
        assert _min(series, "EyeOpenLeft") <= -0.99
        assert _peak(series, "FaceAngleZ") >= 7.0
    else:
        assert _max(series, "EyeSquintLeft") == pytest.approx(0.6, abs=0.02)
        assert _max(series, "MouthSmile") == pytest.approx(0.5, abs=0.02)
        assert _peak(series, "FaceAngleZ") == pytest.approx(7.0, abs=0.05)
        assert _min(series, "EyeOpenLeft") <= -0.99
        assert "EyeOpenRight" not in series[len(series) // 2]


def test_mixer_standard_and_vb_peak_frames_for_expressive_actions() -> None:
    ios = VTSProfileAdapter("ios")
    vbridger = VTSProfileAdapter("vbridger")

    for action in NEW_EXPRESSIVE_ACTIONS:
        mixer = MotionMixer(idle_enabled=False)
        mixer.perform_action(action, intensity=1.0, duration=1.0, repeat=1)
        ios_peak: dict[str, float] = {}
        vb_peak: dict[str, float] = {}
        for _ in range(80):
            raw = mixer.tick(dt=1.0 / 60.0)
            ios_frame = ios.translate_frame(
                raw,
                lip_level=0.0,
                emotion=EmotionName.NEUTRAL,
                emotion_intensity=0.0,
                elapsed_t=mixer.current_time,
            )
            vb_frame = vbridger.translate_frame(
                raw,
                lip_level=0.0,
                emotion=EmotionName.NEUTRAL,
                emotion_intensity=0.0,
                elapsed_t=mixer.current_time,
            )
            assert not (set(ios_frame) & VBRIDGER_ONLY_PARAMETERS)
            for key, value in ios_frame.items():
                ios_peak[key] = max(ios_peak.get(key, float("-inf")), abs(value))
            for key in VBRIDGER_ONLY_PARAMETERS:
                if key in vb_frame:
                    vb_peak[key] = max(vb_peak.get(key, 0.0), vb_frame[key])

        # ios graceful standard fallbacks remain visible for every expressive action.
        assert any(value > 0.05 for key, value in ios_peak.items() if key != "EyeOpenLeft")
        if action in (ActionName.TONGUE_OUT, ActionName.SILLY_FACE):
            assert ios_peak.get("MouthOpen", 0.0) > 0.1
            assert ios_peak.get("FaceAngleZ", 0.0) > 2.0
        if action == ActionName.POUT:
            assert ios_peak.get("FaceAngleZ", 0.0) > 2.0
            assert "MouthSmile" in ios_peak
        if action == ActionName.CHEEK_PUFF:
            assert ios_peak.get("FaceAngleY", 0.0) > 1.5
        if action in (ActionName.SILLY_FACE, ActionName.WINK):
            assert ios_peak.get("EyeOpenLeft", 0.0) >= 0.68

        # vbridger drives exact ARKit/VB channels.
        if action == ActionName.TONGUE_OUT:
            assert vb_peak["TongueOut"] >= 0.9
            assert 0.3 <= vb_peak["JawOpen"] <= 0.6
        elif action == ActionName.POUT:
            assert vb_peak["MouthPucker"] >= 0.8
            assert vb_peak["MouthShrug"] >= 0.5
            assert vb_peak["CheekPuff"] >= 0.3
        elif action == ActionName.CHEEK_PUFF:
            assert vb_peak["CheekPuff"] >= 0.9
            assert 0.15 <= vb_peak["MouthPucker"] <= 0.3
            assert vb_peak.get("JawOpen", 0.0) <= 0.05
        elif action == ActionName.SILLY_FACE:
            assert vb_peak["TongueOut"] >= 0.9
            assert vb_peak["MouthX"] >= 0.5
            assert vb_peak["EyeSquintLeft"] >= 0.7
            assert vb_peak["JawOpen"] >= 0.4
        else:
            assert vb_peak["EyeSquintLeft"] >= 0.55


def test_wink_and_silly_face_close_only_left_eye_without_idle_blink() -> None:
    for action in (ActionName.WINK, ActionName.SILLY_FACE):
        mixer = MotionMixer(idle_enabled=False)
        mixer.perform_action(action, intensity=1.0, duration=0.6, repeat=1)
        min_left = 2.0
        min_right = 2.0
        for _ in range(40):
            frame = mixer.tick(dt=1.0 / 60.0)
            min_left = min(min_left, frame["EyeOpenLeft"])
            min_right = min(min_right, frame["EyeOpenRight"])
        assert min_left <= 0.01
        assert min_right >= 0.68


def test_ios_adapter_blocks_all_vb_params_for_all_12_actions_and_8_emotions() -> None:
    ios = VTSProfileAdapter("ios")
    mixer = MotionMixer(idle_enabled=False)

    for emotion in EmotionName:
        mixer.set_emotion(emotion, intensity=1.0)
        for action in ActionName:
            mixer.clear_actions()
            mixer.perform_action(action, intensity=1.0, duration=0.8, repeat=2)
            for _ in range(36):
                raw = mixer.tick(dt=1.0 / 60.0)
                frame = ios.translate_frame(
                    raw,
                    lip_level=0.8,
                    emotion=emotion,
                    emotion_intensity=1.0,
                    elapsed_t=mixer.current_time,
                )
                assert not (set(frame) & VBRIDGER_ONLY_PARAMETERS), (
                    f"ios leaked VB params for {emotion.value}/{action.value}: "
                    f"{sorted(set(frame) & VBRIDGER_ONLY_PARAMETERS)}"
                )
                assert "MouthOpen" in frame

    # Explicit vts_set_parameters overrides are the only allowed VB channel in ios mode.
    mixer_explicit = MotionMixer(idle_enabled=False)
    mixer_explicit.set_parameters({"TongueOut": 0.7, "CheekPuff": 0.5}, duration=0.0, hold=0.5)
    raw = mixer_explicit.tick(dt=0.01)
    frame = ios.translate_frame(
        raw,
        lip_level=0.0,
        emotion=EmotionName.NEUTRAL,
        emotion_intensity=0.0,
        elapsed_t=mixer_explicit.current_time,
        override_keys=set(mixer_explicit.active_override_keys),
    )
    assert frame["TongueOut"] == pytest.approx(0.7)
    assert frame["CheekPuff"] == pytest.approx(0.5)
    assert "JawOpen" not in frame
    assert "MouthPucker" not in frame

    # Once the explicit override expires, ios stops emitting VB parameters again.
    for _ in range(70):
        raw = mixer_explicit.tick(dt=1.0 / 60.0)
    frame_after = ios.translate_frame(
        raw,
        lip_level=0.0,
        emotion=EmotionName.NEUTRAL,
        emotion_intensity=0.0,
        elapsed_t=mixer_explicit.current_time,
        override_keys=set(mixer_explicit.active_override_keys),
    )
    assert not (set(frame_after) & VBRIDGER_ONLY_PARAMETERS)


async def test_ios_controller_live_discovers_without_creating_and_never_emits_vb_params(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "ios.token"
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=token_file,
        auto_reconnect=False,
        timeout_seconds=2.0,
    ) as client:
        config = VTSConfig(
            host=server.host,
            port=server.port,
            token_path=str(token_file),
            timeout_seconds=2.0,
        )
        controller = VTSController(client=client, config=config, fps=120.0)
        controller.mixer.idle_enabled = False
        assert controller.tracking_profile == "ios"

        specs = await controller.discover_parameters()
        assert specs
        assert server.created_parameters == []
        assert not any(
            msg.get("messageType") == "ParameterCreationRequest"
            for msg in server.raw_requests
        )

        async with controller:
            for index, action in enumerate(ActionName):
                emotion = list(EmotionName)[index % len(EmotionName)]
                await controller.set_emotion(emotion, intensity=1.0)
                before = len(server.inject_frames)
                await controller.perform_action(action, intensity=1.0, duration=0.08)
                deadline = time.monotonic() + 1.0
                while len(server.inject_frames) <= before and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert len(server.inject_frames) > before
            for emotion in EmotionName:
                await controller.set_emotion(emotion, intensity=1.0)
                await asyncio.sleep(0.03)

        assert len(server.inject_frames) >= 12
        for frame in server.inject_frames:
            assert not (set(frame.values) & VBRIDGER_ONLY_PARAMETERS)
        assert server.created_parameters == []
        assert not any(
            msg.get("messageType") == "ParameterCreationRequest"
            for msg in server.raw_requests
        )


async def test_vbridger_controller_creates_cheek_puff_and_tongue_out_and_drives_all_five_actions(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "vbridger.token"
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=token_file,
        auto_reconnect=False,
        timeout_seconds=2.0,
    ) as client:
        # Simulate a model initially missing both newly completed VB parameters.
        server.default_parameters = [
            item
            for item in server.default_parameters
            if item.get("name") not in {"CheekPuff", "TongueOut"}
        ]
        config = VTSConfig(
            host=server.host,
            port=server.port,
            token_path=str(token_file),
            timeout_seconds=2.0,
        )
        controller = VTSController(
            client=client,
            config=config,
            fps=120.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        controller.mixer.idle_enabled = False
        assert controller.tracking_profile == "vbridger"

        specs = await controller.discover_parameters()
        spec_names = {spec.name for spec in specs}
        assert {"CheekPuff", "TongueOut"}.issubset(spec_names)
        created_names = {entry["name"] for entry in server.created_parameters}
        assert {"CheekPuff", "TongueOut"}.issubset(created_names)
        assert {
            "JawOpen",
            "MouthX",
            "MouthPucker",
            "MouthShrug",
            "BrowInnerUp",
            "EyeSquintLeft",
            "EyeSquintRight",
        }.issubset(created_names)
        assert all(
            entry["addedBy"] == client.plugin_name for entry in server.created_parameters
        )

        # Second discovery is idempotent (no duplicate creation requests).
        created_before = len(server.created_parameters)
        await controller.discover_parameters()
        assert len(server.created_parameters) == created_before

        action_windows: dict[ActionName, list[dict[str, float]]] = {}
        async with controller:
            for action in NEW_EXPRESSIVE_ACTIONS:
                await controller.set_emotion(EmotionName.NEUTRAL, intensity=0.0)
                before = len(server.inject_frames)
                await controller.perform_action(action, intensity=1.0, duration=0.18)
                deadline = time.monotonic() + 1.5
                while controller.mixer.active_actions and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.03)
                captured = [frame.values for frame in server.inject_frames[before:]]
                assert captured
                action_windows[action] = captured

        frames = [frame.values for frame in server.inject_frames]
        for values in frames:
            for name, (lo, hi) in VBRIDGER_PARAMETER_BOUNDS.items():
                if name in values:
                    assert lo - 1e-6 <= values[name] <= hi + 1e-6

        tongue_frames = action_windows[ActionName.TONGUE_OUT]
        assert max(row.get("TongueOut", 0.0) for row in tongue_frames) >= 0.7
        assert max(row.get("JawOpen", 0.0) for row in tongue_frames) >= 0.3

        pout_frames = action_windows[ActionName.POUT]
        assert max(row.get("MouthPucker", 0.0) for row in pout_frames) >= 0.6
        assert max(row.get("MouthShrug", 0.0) for row in pout_frames) >= 0.35
        assert max(row.get("CheekPuff", 0.0) for row in pout_frames) >= 0.2
        assert min(row.get("MouthSmile", 0.0) for row in pout_frames) <= -0.1

        cheek_frames = action_windows[ActionName.CHEEK_PUFF]
        assert max(row.get("CheekPuff", 0.0) for row in cheek_frames) >= 0.7
        assert max(row.get("JawOpen", 0.0) for row in cheek_frames) <= 0.05
        assert max(row.get("MouthOpen", 0.0) for row in cheek_frames) <= 0.01

        silly_frames = action_windows[ActionName.SILLY_FACE]
        assert max(row.get("TongueOut", 0.0) for row in silly_frames) >= 0.75
        assert max(abs(row.get("MouthX", 0.0)) for row in silly_frames) >= 0.4
        assert max(row.get("EyeSquintLeft", 0.0) for row in silly_frames) >= 0.6
        assert max(row.get("JawOpen", 0.0) for row in silly_frames) >= 0.3

        wink_frames = action_windows[ActionName.WINK]
        assert min(row.get("EyeOpenLeft", 1.0) for row in wink_frames) <= 0.05
        wink_low = min(wink_frames, key=lambda row: row.get("EyeOpenLeft", 1.0))
        assert wink_low.get("EyeOpenRight", 0.0) >= 0.68
        assert max(row.get("EyeSquintLeft", 0.0) for row in wink_frames) >= 0.45
        assert max(row.get("MouthSmile", 0.0) for row in wink_frames) >= 0.35


async def test_mcp_tool_contracts_full_descriptions_and_instructions() -> None:
    server = create_mcp_server(config=MCPConfig(server_name="test-contracts"))
    tools = await server.list_tools()
    by_name = {tool.name: tool for tool in tools}

    assert len(tools) == len(MCP_TOOL_NAMES)
    assert set(by_name) == set(MCP_TOOL_NAMES)
    assert len(TOOL_SPECS) == len(MCP_TOOL_NAMES) + 1
    assert set(MCP_TOOL_NAMES).issubset(TOOL_SPECS)
    assert set(AGENT_EXTRA_TOOL_NAMES) == {"vts_activate_expression"}

    assert server.instructions == MCP_SERVER_INSTRUCTIONS
    instructions = server.instructions
    for required in (
        "vts_*",
        "tts_*",
        "memory_*",
        "persona_*",
        "'ios'",
        "'vbridger'",
        "tracking_profile",
        "tongue_out",
        "pout",
        "cheek_puff",
        "silly_face",
        "wink",
        "memory_search_short_term",
        "memory_get_viewer_context",
        "tts_speak",
        "tts_stop",
        "return",
        "offline",
    ):
        assert required in instructions, f"MCP instructions missing {required!r}"

    for name in MCP_TOOL_NAMES:
        tool = by_name[name]
        spec = TOOL_SPECS[name]
        description = str(spec["description"])
        if name != "tts_speak":
            assert tool.description == description
        else:
            # Default low tier is MOSS-TTS-Nano (ZH/EN only).
            assert "ZH/EN" in tool.description
        assert len(description) > 120
        for section in ("Purpose:", "Parameters:", "Returns:"):
            assert section in description, f"{name} description missing {section}"

        properties = tool.input_schema.get("properties", {})
        parameter_specs = spec["parameters"]
        expected_params = set(parameter_specs) - (
            {"emotion", "emotion_intensity"} if name == "tts_speak" else set()
        )
        assert set(properties) == expected_params, (
            f"Schema params mismatch for {name}: {set(properties)} != {expected_params}"
        )
        for parameter_name, prop in properties.items():
            assert prop.get("description"), f"{name}.{parameter_name} missing description"
            assert prop["description"] == parameter_specs[parameter_name]["description"]

    # Expressive enum values are exposed by both MCP and shared metadata.
    action_schema = by_name["vts_perform_action"].input_schema
    assert set(action_schema["$defs"]["ActionName"]["enum"]) == ALL_ACTION_VALUES
    assert "vts_get_state" in by_name
    assert "tracking_profile" in by_name["vts_get_state"].description
    assert "vts_activate_expression" not in by_name


async def test_live_agent_uses_exact_same_tool_specs_as_mcp() -> None:
    server = create_mcp_server(config=MCPConfig(server_name="test-parity"))
    mcp_by_name = {tool.name: tool for tool in await server.list_tools()}

    registry = build_default_stage_tools(
        vts_backend=StubVTSBackend(),
        tts_backend=StubTTSBackend(),
        memory_backend=StubMemoryBackend(),
    )
    definitions = {definition.name: definition for definition in registry.list_definitions()}
    runtime_tool_names = {
        name
        for name in MCP_TOOL_NAMES
        if name.startswith(("vts_", "tts_", "memory_"))
    }
    expected_agent_names = runtime_tool_names | {"vts_activate_expression"}
    assert set(definitions) == expected_agent_names

    for name, definition in definitions.items():
        spec = TOOL_SPECS[name]
        if name != "tts_speak":
            assert definition.description == spec["description"]
            if name in mcp_by_name:
                assert definition.description == mcp_by_name[name].description
        else:
            assert "emotion" not in definition.parameters.get("properties", {})
            assert "emotion_intensity" not in definition.parameters.get("properties", {})
        properties = definition.parameters.get("properties", {})
        expected_params = set(spec["parameters"]) - (
            {"emotion", "emotion_intensity"} if name == "tts_speak" else set()
        )
        assert set(properties) == expected_params, (
            f"LiveAgent schema params mismatch for {name}"
        )
        for parameter_name, prop in properties.items():
            assert prop.get("description")
            assert prop["description"] == spec["parameters"][parameter_name]["description"]

    action_enum = definitions["vts_perform_action"].parameters["properties"]["action"]["enum"]
    assert set(action_enum) == ALL_ACTION_VALUES
    assert definitions["vts_activate_expression"].description == TOOL_SPECS[
        "vts_activate_expression"
    ]["description"]


def test_persona_prompt_mentions_expressive_actions_in_one_compact_line() -> None:
    persona = RolePersona(id="p1", name="小璃", system_prompt="元气少女主播")
    prompt = build_persona_system_prompt(persona)
    action_lines = [line for line in prompt.splitlines() if "tongue_out" in line]
    assert len(action_lines) == 1
    action_line = action_lines[0]
    assert "vts_perform_action" in action_line
    for action in (
        "nod",
        "shake_head",
        "tilt_head",
        "tongue_out",
        "pout",
        "cheek_puff",
        "silly_face",
        "wink",
    ):
        assert action in action_line
    assert "ios / vbridger" in action_line


def _extract_numeric_bounds(prop: dict[str, Any]) -> dict[str, float]:
    keys = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    bounds = {key: prop[key] for key in keys if key in prop}
    for sub in prop.get("anyOf", []):
        if isinstance(sub, dict):
            for key in keys:
                if key in sub:
                    bounds[key] = sub[key]
    return bounds


async def test_tool_numeric_bounds_match_across_tool_specs_mcp_and_live_agent() -> None:
    server = create_mcp_server(config=MCPConfig(server_name="test-bounds"))
    mcp_by_name = {tool.name: tool for tool in await server.list_tools()}
    registry = build_default_stage_tools(
        vts_backend=StubVTSBackend(),
        tts_backend=StubTTSBackend(),
        memory_backend=StubMemoryBackend(),
    )
    definitions = {definition.name: definition for definition in registry.list_definitions()}

    checked = 0
    for name, spec in TOOL_SPECS.items():
        for parameter_name, parameter_spec in spec["parameters"].items():
            expected = {
                key: parameter_spec[key]
                for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
                if key in parameter_spec
            }
            if not expected:
                continue
            if name in definitions and parameter_name in definitions[name].parameters["properties"]:
                prop = definitions[name].parameters["properties"][parameter_name]
                assert _extract_numeric_bounds(prop) == expected, (
                    f"LiveAgent bounds mismatch for {name}.{parameter_name}: {prop}"
                )
                checked += 1
            if (
                name in mcp_by_name
                and parameter_name in mcp_by_name[name].input_schema["properties"]
            ):
                prop = mcp_by_name[name].input_schema["properties"][parameter_name]
                assert _extract_numeric_bounds(prop) == expected, (
                    f"MCP bounds mismatch for {name}.{parameter_name}: {prop}"
                )
                checked += 1
    assert checked >= 30

    # Low-tier MCP schema hides emotion & emotion_intensity; high exposes them.
    # xhigh without an active synthesizer/voice route conservatively hides native emotion.
    low_tts_props = mcp_by_name["tts_speak"].input_schema["properties"]
    assert "emotion" not in low_tts_props
    assert "emotion_intensity" not in low_tts_props
    high_cfg = MCPConfig(server_name="test-bounds-high")
    high_server = create_mcp_server(config=high_cfg, tts_tier="high")
    high_tools = {t.name: t for t in await high_server.list_tools()}
    high_props = high_tools["tts_speak"].input_schema["properties"]
    assert "emotion" in high_props
    assert "emotion_intensity" in high_props
    assert _extract_numeric_bounds(high_props["emotion_intensity"]) == {
        "minimum": 0.0,
        "maximum": 1.0,
    }
    xhigh_cfg = MCPConfig(server_name="test-bounds-xhigh")
    xhigh_server = create_mcp_server(config=xhigh_cfg, tts_tier="xhigh")
    xhigh_tools = {t.name: t for t in await xhigh_server.list_tools()}
    xhigh_props = xhigh_tools["tts_speak"].input_schema["properties"]
    # IndexTTS 2.5 (xhigh) exposes native 8-dim emotion & emotion_intensity [0.0, 1.0].
    assert "emotion" in xhigh_props
    assert "emotion_intensity" in xhigh_props
    assert _extract_numeric_bounds(xhigh_props["emotion_intensity"]) == {
        "minimum": 0.0,
        "maximum": 1.0,
    }

    expected_critical_bounds = {
        ("vts_set_emotion", "duration"): {"minimum": 0.0, "maximum": 300.0},
        ("vts_perform_action", "duration"): {
            "minimum": 0.0,
            "maximum": 60.0,
        },
        ("vts_set_parameters", "duration"): {"minimum": 0.0, "maximum": 60.0},
        ("vts_set_parameters", "hold"): {"minimum": 0.0, "maximum": 300.0},
        ("vts_move_model", "duration"): {"minimum": 0.0, "maximum": 60.0},
    }
    for (name, parameter_name), bounds in expected_critical_bounds.items():
        prop = definitions[name].parameters["properties"][parameter_name]
        assert _extract_numeric_bounds(prop) == bounds


async def test_memory_get_viewer_context_contract_keys_match_live_and_stub(
    tmp_path: Path,
) -> None:
    from openvts_live.memory.service import MemoryService
    from openvts_live.models.assets import CharacterPreset
    from openvts_live.storage.repository import AssetRepository

    description = TOOL_SPECS["memory_get_viewer_context"]["description"]
    match = re.search(r"Returns: \{([^}]*)\}", description)
    assert match is not None
    documented_keys = {
        part.split(":", 1)[0].strip()
        for part in match.group(1).split(",")
        if part.strip()
    }
    assert documented_keys == {
        "viewer_profile",
        "recent_utterances",
        "related_facts",
    }
    assert "viewer_profile: object|null" in description
    assert "{profile:" not in description
    assert "related_facts: [...]}" in description

    stub = StubMemoryBackend(
        pending_by_preset={
            "p1": [
                {
                    "id": "m1",
                    "content": "Alice 喜欢抹茶",
                    "role": "user",
                    "speaker": "Alice",
                    "platform": "bilibili",
                    "user_id": "u1",
                }
            ]
        },
        viewer_profiles_by_vault={
            "v1": [
                {
                    "platform": "bilibili",
                    "user_id": "u1",
                    "nickname": "Alice",
                    "preferences": ["抹茶"],
                    "gift_tags": [],
                }
            ]
        },
    )
    stub_payload = await stub.get_viewer_context("p1", "v1", "bilibili", "u1")
    assert set(stub_payload) == documented_keys
    assert stub_payload["viewer_profile"] is not None

    base = tmp_path / "mem_data"
    repo = AssetRepository(base)
    repo.save_persona(RolePersona(id="persona1", name="小星", system_prompt="主播"))
    repo.create_long_term_vault("v1")
    preset = CharacterPreset(
        id="p1",
        name="测试预设",
        persona_id="persona1",
        voice_pack_id="builtin_female",
        long_term_vault_id="v1",
    )
    repo.save_preset(preset)
    service = MemoryService(base)
    try:
        service.register_preset(preset)
        service.record_interaction(
            preset,
            role="user",
            content="Alice 喜欢抹茶",
            speaker="Alice",
            platform="bilibili",
            user_id="u1",
            preferences=["抹茶"],
            schedule_consolidation=False,
        )
        live_payload = await service.get_viewer_context("p1", "v1", "bilibili", "u1")
        assert set(live_payload) == documented_keys
        assert live_payload["viewer_profile"] is not None
        assert live_payload["viewer_profile"]["nickname"] == "Alice"
    finally:
        await service.close()
