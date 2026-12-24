"""Offline end-to-end tests for VTSClient, MotionMixer, VTSController, and MockVTSServer."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from pathlib import Path

import pytest

from openvts_live.models.config import VTSConfig
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.vts import (
    DEFAULT_BASE_VALUES,
    MockVTSServer,
    MotionMixer,
    VTSAPIError,
    VTSClient,
    VTSController,
    evaluate_action,
    evaluate_emotion,
)


def _sample_action_series(
    action: ActionName,
    *,
    duration: float = 1.2,
    intensity: float = 0.8,
    repeat: int = 1,
    steps: int = 120,
) -> list[dict[str, float]]:
    return [
        evaluate_action(
            action,
            elapsed=(duration * i) / steps,
            duration=duration,
            intensity=intensity,
            repeat=repeat,
        )
        for i in range(steps)
    ]


async def test_auth_token_persist_reuse_and_no_token_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    token_file = tmp_path / "tokens" / "vts.token"
    caplog.set_level(logging.DEBUG, logger="openvts_live.vts")

    async with MockVTSServer() as server:
        # First connection acquires and persists token.
        async with VTSClient(
            host=server.host,
            port=server.port,
            token_path=token_file,
            timeout_seconds=2.0,
        ) as client:
            assert client.is_connected
            assert client.is_authenticated
            assert server.token_request_count == 1
            assert server.auth_request_count == 1

        assert token_file.is_file()
        saved_token = token_file.read_text(encoding="utf-8").strip()
        assert saved_token
        assert saved_token in server.valid_tokens
        assert saved_token not in caplog.text

        # Second connection reuses persisted token without re-requesting.
        async with VTSClient(
            host=server.host,
            port=server.port,
            token_path=token_file,
            timeout_seconds=2.0,
        ) as client2:
            assert client2.is_authenticated
            assert server.token_request_count == 1
            assert server.auth_request_count == 2

        # Revoking token triggers clean re-acquisition and overwrites saved token.
        server.revoke_token(saved_token)
        async with VTSClient(
            host=server.host,
            port=server.port,
            token_path=token_file,
            timeout_seconds=2.0,
        ) as client3:
            assert client3.is_authenticated
            assert server.token_request_count == 2
            new_token = token_file.read_text(encoding="utf-8").strip()
            assert new_token != saved_token
            assert new_token not in caplog.text


async def test_60hz_loop_continuous_injection_prevents_timeout(tmp_path: Path) -> None:
    token_file = tmp_path / "vts.token"
    async with MockVTSServer() as server:
        config = VTSConfig(
            host=server.host,
            port=server.port,
            token_path=str(token_file),
            timeout_seconds=2.0,
        )
        async with VTSClient(config=config) as client:
            controller = VTSController(client=client, config=config, fps=60.0)
            await controller.set_emotion(EmotionName.SMILE, intensity=0.9)
            async with controller:
                deadline = time.monotonic() + 1.5
                while len(server.inject_frames) < 12 and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)

            frames = server.inject_frames
            assert len(frames) >= 12
            assert all(f.face_found is True for f in frames)
            assert all(f.mode == "set" for f in frames)
            assert all("MouthSmile" in f.values and "EyeOpenLeft" in f.values for f in frames)

            intervals = [
                b.timestamp - a.timestamp for a, b in zip(frames, frames[1:], strict=False)
            ]
            assert max(intervals) < 0.5, f"Exceeded VTS timeout safety margin: {max(intervals)}"
            assert frames[-1].values["MouthSmile"] > 0.3


async def test_controller_offline_preview_mode() -> None:
    captured: list[dict[str, float]] = []
    controller = VTSController(client=None, fps=60.0, on_frame=captured.append)
    await controller.set_emotion(EmotionName.HAPPY, intensity=1.0)
    await controller.perform_action(ActionName.NOD, intensity=0.8, duration=0.5, repeat=1)

    async with controller:
        await asyncio.sleep(0.15)

    assert len(captured) >= 3
    latest = controller.get_current_frame()
    assert latest["MouthSmile"] > 0.2
    state = await controller.get_state()
    assert state.connected is False
    assert state.authenticated is False
    assert state.active_emotion == EmotionName.HAPPY
    assert ActionName.NOD in state.active_actions

    # Offline fallback parameter list still works.
    params = await controller.list_parameters(include_custom=False)
    assert any(p.name == "MouthSmile" for p in params)
    # Offline hotkey/expression/move fail gracefully.
    assert (await controller.trigger_hotkey("Wave"))["offline"] is True
    assert (await controller.activate_expression("blush.exp3.json", True))["offline"] is True
    assert (await controller.move_model(x=0.1))["offline"] is True


def test_all_eight_emotions_and_auto_return() -> None:
    assert len(EmotionName) == 8
    for emotion in EmotionName:
        offsets = evaluate_emotion(emotion, intensity=1.0)
        if emotion == EmotionName.NEUTRAL:
            assert offsets == {}
        else:
            assert offsets, f"Emotion {emotion} produced empty offsets"
            assert any(abs(v) > 0.05 for v in offsets.values())

    # Verify smooth transition and auto-return to neutral via MotionMixer.
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=10.0)
    mixer.set_emotion(EmotionName.SMILE, intensity=1.0, duration=0.8)
    for _ in range(30):
        frame = mixer.tick(dt=1.0 / 60.0)
    assert frame["MouthSmile"] > 0.75
    assert frame["EyeOpenLeft"] < 0.90

    # Advance past duration and allow exponential decay back to neutral.
    for _ in range(90):
        frame = mixer.tick(dt=1.0 / 60.0)
    assert mixer.active_emotion == EmotionName.NEUTRAL
    assert math.isclose(frame["MouthSmile"], DEFAULT_BASE_VALUES["MouthSmile"], abs_tol=0.03)
    assert math.isclose(frame["EyeOpenLeft"], DEFAULT_BASE_VALUES["EyeOpenLeft"], abs_tol=0.03)

    # Spot-check distinct signatures across remaining emotions.
    assert evaluate_emotion(EmotionName.HAPPY)["MouthSmile"] == 1.0
    assert evaluate_emotion(EmotionName.SAD)["Brows"] < -0.2
    assert evaluate_emotion(EmotionName.ANGRY)["Brows"] < -0.3
    assert evaluate_emotion(EmotionName.SURPRISED)["MouthOpen"] > 0.4
    assert evaluate_emotion(EmotionName.SHY)["EyeLeftX"] < -0.3
    assert evaluate_emotion(EmotionName.THINKING)["EyeLeftY"] > 0.3


@pytest.mark.parametrize(
    ("action", "expected_param", "min_abs_peak"),
    [
        (ActionName.SWAY_LR, "FaceAngleZ", 6.0),
        (ActionName.BOUNCE_UD, "FacePositionY", 1.0),
        (ActionName.NOD, "FaceAngleY", 8.0),
        (ActionName.SHAKE_HEAD, "FaceAngleX", 10.0),
        (ActionName.TILT_HEAD, "FaceAngleZ", 10.0),
        (ActionName.SHIVER, "FacePositionX", 0.3),
        (ActionName.SURPRISE_JUMP, "FacePositionY", 1.5),
    ],
)
def test_all_seven_gestures_and_return_to_zero(
    action: ActionName,
    expected_param: str,
    min_abs_peak: float,
) -> None:
    series = _sample_action_series(action, duration=1.0, intensity=0.8, repeat=2, steps=120)
    values = [sample.get(expected_param, 0.0) for sample in series]
    assert max(abs(v) for v in values) >= min_abs_peak
    assert abs(values[0]) < 0.05
    assert evaluate_action(action, elapsed=1.0, duration=1.0, intensity=0.8) == {}

    # Confirm mixer composites additively and retires gesture cleanly.
    mixer = MotionMixer(idle_enabled=False)
    mixer.perform_action(action, intensity=0.8, duration=0.6, repeat=2)
    assert mixer.active_actions == [action]
    peak = 0.0
    for _ in range(30):
        f = mixer.tick(dt=1.0 / 60.0)
        peak = max(peak, abs(f[expected_param] - DEFAULT_BASE_VALUES.get(expected_param, 0.0)))
    assert peak >= min_abs_peak * 0.7

    # Finish gesture and verify retirement + return to baseline.
    for _ in range(15):
        f = mixer.tick(dt=1.0 / 60.0)
    assert mixer.active_actions == []
    base_val = DEFAULT_BASE_VALUES.get(expected_param, 0.0)
    assert math.isclose(f[expected_param], base_val, abs_tol=1e-4)


def test_nod_and_shake_head_respect_repeat_count() -> None:
    nod_single = _sample_action_series(ActionName.NOD, duration=1.0, repeat=1, steps=200)
    nod_triple = _sample_action_series(ActionName.NOD, duration=1.0, repeat=3, steps=200)

    def _count_dips(series: list[dict[str, float]]) -> int:
        ys = [s["FaceAngleY"] for s in series]
        dips = 0
        for i in range(1, len(ys) - 1):
            if ys[i] < ys[i - 1] and ys[i] < ys[i + 1] and ys[i] < -2.0:
                dips += 1
        return dips

    assert _count_dips(nod_single) == 1
    assert _count_dips(nod_triple) == 3

    shake_series = _sample_action_series(ActionName.SHAKE_HEAD, duration=1.0, repeat=3, steps=300)
    xs = [s["FaceAngleX"] for s in shake_series]
    zero_crossings = sum(
        1 for a, b in zip(xs, xs[1:], strict=False) if (a < 0.0 <= b) or (a > 0.0 >= b)
    )
    assert zero_crossings >= 4


def test_idle_blink_breathing_and_gaze_drift() -> None:
    assert math.isclose(DEFAULT_BASE_VALUES["EyeOpenLeft"], 0.70, abs_tol=1e-6)
    assert math.isclose(DEFAULT_BASE_VALUES["EyeOpenRight"], 0.70, abs_tol=1e-6)

    mixer = MotionMixer(
        idle_enabled=True,
        seed=42,
        blink_min_interval=0.5,
        blink_max_interval=0.6,
        blink_duration=0.16,
    )
    min_eye = 1.0
    breath_ys: list[float] = []
    gaze_xs: list[float] = []
    for _ in range(600):  # 10 seconds at 60Hz
        frame = mixer.tick(dt=1.0 / 60.0)
        min_eye = min(min_eye, frame["EyeOpenLeft"])
        breath_ys.append(frame["FacePositionY"])
        gaze_xs.append(frame["EyeLeftX"])

    assert min_eye < 0.15, "Expected at least one full natural blink"
    assert (max(breath_ys) - min(breath_ys)) > 0.25
    # Random saccades + occasional glance-away stay bounded with calm fixational holds.
    gaze_span = max(gaze_xs) - min(gaze_xs)
    assert 0.04 <= gaze_span <= 0.45
    steady_frames = sum(
        1 for a, b in zip(gaze_xs, gaze_xs[1:], strict=False) if abs(b - a) < 1e-6
    )
    assert steady_frames > len(gaze_xs) * 0.60, "Expected calm resting holds between saccades"

    # Legacy fixed-plateau idle mode remains available via organic_idle=False.
    legacy = MotionMixer(idle_enabled=True, organic_idle=False, fidget_enabled=False, seed=42)
    legacy_xs = [legacy.tick(dt=1.0 / 60.0)["EyeLeftX"] for _ in range(600)]
    legacy_span = max(legacy_xs) - min(legacy_xs)
    assert 0.04 <= legacy_span <= 0.09


def test_lipsync_tracks_rms_and_preserves_mouth_smile() -> None:
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=12.0)
    mixer.set_emotion(EmotionName.SMILE, intensity=1.0)
    for _ in range(45):
        frame = mixer.tick(dt=1.0 / 60.0)
    smile_baseline = frame["MouthSmile"]
    assert smile_baseline > 0.8

    # Fast attack on loud RMS.
    mixer.set_lipsync_level(0.9)
    for _ in range(6):
        attack_frame = mixer.tick(dt=1.0 / 60.0)
    assert attack_frame["MouthOpen"] > 0.65
    assert math.isclose(attack_frame["MouthSmile"], smile_baseline, abs_tol=0.05)

    # Slow release when audio drops to silence (still partially open right after 6 frames).
    mixer.set_lipsync_level(0.0)
    for _ in range(6):
        release_mid = mixer.tick(dt=1.0 / 60.0)
    assert 0.10 < release_mid["MouthOpen"] < attack_frame["MouthOpen"]
    assert math.isclose(release_mid["MouthSmile"], smile_baseline, abs_tol=0.05)

    # Fully closed after settling.
    for _ in range(90):
        release_end = mixer.tick(dt=1.0 / 60.0)
    assert release_end["MouthOpen"] < 0.01
    assert math.isclose(release_end["MouthSmile"], smile_baseline, abs_tol=0.05)


def test_set_parameters_tween_hold_and_expiration() -> None:
    mixer = MotionMixer(idle_enabled=False)
    mixer.tick(dt=1.0 / 60.0)
    mixer.set_parameters(
        {"FaceAngleZ": 20.0, "CustomBlush": 0.8},
        duration=0.4,
        hold=0.5,
        ease="ease_in_out",
    )

    # Mid-tween (~0.2s): should be close to halfway.
    for _ in range(12):
        mid = mixer.tick(dt=1.0 / 60.0)
    assert 7.0 < mid["FaceAngleZ"] < 13.0
    assert 0.25 < mid["CustomBlush"] < 0.55

    # After duration (0.4s) during hold (0.5s): exact target held.
    for _ in range(24):
        held = mixer.tick(dt=1.0 / 60.0)
    assert math.isclose(held["FaceAngleZ"], 20.0, abs_tol=0.01)
    assert math.isclose(held["CustomBlush"], 0.8, abs_tol=0.01)
    assert "CustomBlush" in mixer.active_override_keys

    # Past duration + hold (0.9s): overrides cleanly expire.
    for _ in range(30):
        expired = mixer.tick(dt=1.0 / 60.0)
    assert mixer.active_override_keys == []
    assert math.isclose(expired["FaceAngleZ"], 0.0, abs_tol=1e-4)
    assert "CustomBlush" not in expired


async def test_end_to_end_vts_api_commands(tmp_path: Path) -> None:
    token_file = tmp_path / "vts.token"
    async with MockVTSServer() as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=token_file,
        timeout_seconds=2.0,
    ) as client:
        controller = VTSController(client=client, fps=30.0)

        model = await client.get_current_model()
        assert model["modelLoaded"] is True
        assert model["modelName"] == "Hiyori Mock"

        all_params = await controller.list_parameters(include_custom=True)
        default_only = await controller.list_parameters(include_custom=False)
        assert any(p.name == "CustomBlush" and p.added for p in all_params)
        assert not any(p.added for p in default_only)
        assert len(all_params) > len(default_only)

        # Trigger hotkey by ID, exact name, and case-insensitive name.
        await controller.trigger_hotkey("hk-wave-01")
        await controller.trigger_hotkey("ToggleGlasses")
        await controller.trigger_hotkey("wave")
        assert [h["hotkeyID"] for h in server.triggered_hotkeys] == [
            "hk-wave-01",
            "hk-glasses-02",
            "hk-wave-01",
        ]

        # Activate and deactivate expression.
        await controller.activate_expression("blush.exp3.json", active=True)
        exprs = await client.list_expressions()
        assert any(e.file == "blush.exp3.json" and e.active for e in exprs)
        await controller.activate_expression("blush.exp3.json", active=False)
        assert len(server.expression_events) == 2

        # Unknown expression raises VTSAPIError.
        with pytest.raises(VTSAPIError):
            await controller.activate_expression("missing.exp3.json", active=True)

        # Relative and absolute model moves.
        await controller.move_model(x=0.2, y=-0.1, rotation=5.0, size=10.0, duration=0.3)
        await controller.move_model(x=0.0, y=0.0, duration=0.2, relative=False)
        assert len(server.move_requests) == 2
        assert server.move_requests[0]["valuesAreRelativeToModel"] is True
        assert server.move_requests[0]["positionX"] == 0.2
        assert server.move_requests[1]["valuesAreRelativeToModel"] is False
        assert server.model_position["positionX"] == 0.0

        # State snapshot merges live VTS metadata and mixer state.
        await controller.set_emotion(EmotionName.SHY, intensity=0.6)
        await controller.perform_action(ActionName.TILT_HEAD, intensity=0.7, duration=1.0)
        state = await controller.get_state()
        assert state.connected is True
        assert state.authenticated is True
        assert state.model_loaded is True
        assert state.model_id == "mock-model-001"
        assert state.active_emotion == EmotionName.SHY
        assert state.active_actions == [ActionName.TILT_HEAD]
        assert len(state.hotkeys) == 2
        assert len(state.expressions) == 2
        assert state.tracking_profile == "ios"


async def test_default_ios_profile_emits_no_vbridger_params_or_creation_requests(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "vts.token"
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=token_file,
        auto_reconnect=False,
    ) as client:
        controller = VTSController(client=client, fps=60.0)
        assert controller.tracking_profile == "ios"
        await controller.set_lipsync_level(0.75)
        await controller.set_emotion(EmotionName.SURPRISED, intensity=0.9)
        async with controller:
            deadline = time.monotonic() + 1.5
            while len(server.inject_frames) < 5 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

        assert server.created_parameters == []
        assert not any(
            msg.get("messageType") == "ParameterCreationRequest"
            for msg in server.raw_requests
        )
        assert server.inject_frames
        last_values = server.inject_frames[-1].values
        assert "MouthOpen" in last_values
        assert "VoiceVolume" in last_values
        for vb_param in (
            "JawOpen",
            "MouthFunnel",
            "MouthPucker",
            "MouthPuckerWiden",
            "MouthPressLipOpen",
            "MouthShrug",
            "MouthX",
        ):
            assert vb_param not in last_values


async def test_vbridger_clean_vts_auto_creates_missing_params_and_synthesizes_frames(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "vts.token"
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=token_file,
        auto_reconnect=False,
    ) as client:
        controller = VTSController(
            client=client,
            fps=60.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        await controller.set_lipsync_level(0.85)
        await controller.set_emotion(EmotionName.SURPRISED, intensity=0.8)
        async with controller:
            deadline = time.monotonic() + 1.5
            while len(server.inject_frames) < 8 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

        created_names = {entry["name"] for entry in server.created_parameters}
        assert {
            "JawOpen",
            "MouthX",
            "MouthFunnel",
            "MouthPucker",
            "MouthPressLipOpen",
            "MouthShrug",
            "BrowInnerUp",
            "EyeSquintLeft",
            "EyeSquintRight",
        }.issubset(created_names)
        # Every newly created parameter is recorded under our plugin name.
        assert all(
            entry["addedBy"] == client.plugin_name for entry in server.created_parameters
        )

        last = server.inject_frames[-1].values
        assert last["JawOpen"] > 0.2
        assert 0.0 <= last["MouthFunnel"] <= 1.0
        assert -1.0 <= last["MouthPucker"] <= 1.0
        assert -1.3 <= last["MouthPressLipOpen"] <= 1.3
        assert 0.0 <= last["MouthShrug"] <= 1.0
        assert -1.0 <= last["MouthX"] <= 1.0
        assert last["MouthFunnel"] > 0.1
        assert last["BrowInnerUp"] > 0.1

        state = await controller.get_state()
        assert state.tracking_profile == "vbridger"


async def test_vbridger_preseeded_chuier_and_pucker_widen_adapt_without_overwrite(
    tmp_path: Path,
) -> None:
    # 1) Pre-seeded parameters matching local custom_parameters.json / 垂耳兔2.vtube.json
    chuier_params = [
        {
            "name": "JawOpen",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "JawOpen",
        },
        {
            "name": "MouthX",
            "added": True,
            "addedBy": "VBridger",
            "min": -0.8,
            "max": 0.8,
            "defaultValue": 0.0,
            "explanation": "MouthX",
        },
        {
            "name": "MouthFunnel",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthFunnel",
        },
        {
            "name": "MouthPucker",
            "added": True,
            "addedBy": "VBridger",
            "min": -1.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthPucker",
        },
        {
            "name": "MouthPressLipOpen",
            "added": True,
            "addedBy": "VBridger",
            "min": -1.3,
            "max": 1.3,
            "defaultValue": 0.0,
            "explanation": "MouthPressLipOpen",
        },
        {
            "name": "MouthShrug",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthShrug",
        },
        {
            "name": "BrowInnerUp",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "BrowInnerUp",
        },
        {
            "name": "EyeSquintLeft",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "EyeSquintLeft",
        },
        {
            "name": "EyeSquintRight",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "EyeSquintRight",
        },
    ]
    async with MockVTSServer(preseeded_custom_params=chuier_params) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "chuier.token",
        auto_reconnect=False,
    ) as client:
        controller = VTSController(
            client=client,
            fps=60.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        await controller.set_lipsync_level(0.7)
        async with controller:
            deadline = time.monotonic() + 1.5
            while len(server.inject_frames) < 6 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

        created_names = {entry["name"] for entry in server.created_parameters}
        assert created_names == {"TongueOut"}
        assert all(
            entry["addedBy"] == client.plugin_name for entry in server.created_parameters
        )
        assert "MouthPucker" in server.inject_frames[-1].values
        assert "MouthPuckerWiden" not in server.inject_frames[-1].values

    # 2) Alternate VBridger model using MouthPuckerWiden & MouthShrugUpper/Lower
    alt_params = [
        {
            "name": "MouthPuckerWiden",
            "added": True,
            "addedBy": "VBridger",
            "min": -1.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthPuckerWiden",
        },
        {
            "name": "MouthShrugUpper",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthShrugUpper",
        },
    ]
    async with MockVTSServer(preseeded_custom_params=alt_params) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "alt.token",
        auto_reconnect=False,
    ) as client:
        controller = VTSController(
            client=client,
            fps=60.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        await controller.set_lipsync_level(0.6)
        async with controller:
            deadline = time.monotonic() + 1.5
            while len(server.inject_frames) < 6 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

        created_names = {entry["name"] for entry in server.created_parameters}
        assert "MouthPucker" not in created_names
        assert "MouthShrug" not in created_names
        last = server.inject_frames[-1].values
        assert "MouthPuckerWiden" in last
        assert "MouthShrugUpper" in last


async def test_vbridger_foreign_owner_inject_rejection_falls_back_without_spam(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    foreign = [
        {
            "name": "MouthFunnel",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "MouthFunnel",
        },
        {
            "name": "JawOpen",
            "added": True,
            "addedBy": "VBridger",
            "min": 0.0,
            "max": 1.0,
            "defaultValue": 0.0,
            "explanation": "JawOpen",
        },
    ]
    with caplog.at_level(logging.WARNING):
        async with MockVTSServer(
            preseeded_custom_params=foreign,
            reject_foreign_custom_inject=True,
        ) as server, VTSClient(
            host=server.host,
            port=server.port,
            token_path=tmp_path / "fallback.token",
            auto_reconnect=False,
        ) as client:
            controller = VTSController(
                client=client,
                fps=60.0,
                tracking_profile="vbridger",
                vbridger_auto_create_missing=True,
            )
            await controller.set_lipsync_level(0.8)
            async with controller:
                deadline = time.monotonic() + 1.5
                while len(server.inject_frames) < 8 and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)

    assert len(server.inject_frames) >= 8
    last = server.inject_frames[-1].values
    assert "MouthOpen" in last
    assert "MouthFunnel" not in last
    assert "JawOpen" not in last
    # Our own newly created params (e.g. MouthPressLipOpen) stay writable.
    assert "MouthPressLipOpen" in last
    fallback_warnings = [
        rec for rec in caplog.records if "falling back to confirmed-writable" in rec.getMessage()
    ]
    assert len(fallback_warnings) == 1


async def test_runtime_hot_switch_between_ios_and_vbridger(tmp_path: Path) -> None:
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "switch.token",
        auto_reconnect=False,
    ) as client:
        controller = VTSController(client=client, fps=60.0, tracking_profile="ios")
        await controller.set_lipsync_level(0.7)
        async with controller:
            await asyncio.sleep(0.12)
            assert server.created_parameters == []
            assert "JawOpen" not in server.inject_frames[-1].values

            controller.set_tracking_profile("vbridger")
            assert controller.tracking_profile == "vbridger"
            deadline = time.monotonic() + 1.5
            while (
                not any("JawOpen" in f.values for f in server.inject_frames)
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.02)
            assert any("JawOpen" in f.values for f in server.inject_frames)

            start_count = len(server.inject_frames)
            controller.set_tracking_profile("ios")
            assert controller.tracking_profile == "ios"
            await asyncio.sleep(0.12)
            post_switch = server.inject_frames[start_count:]
            assert post_switch
            assert "JawOpen" not in post_switch[-1].values


async def test_create_custom_parameter_handles_duplicates_gracefully(tmp_path: Path) -> None:
    async with MockVTSServer(
        preseeded_custom_params=[
            {
                "name": "ExistingCustom",
                "added": True,
                "addedBy": "VBridger",
                "min": 0.0,
                "max": 1.0,
                "defaultValue": 0.0,
                "explanation": "Already here",
            }
        ]
    ) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "dup.token",
        auto_reconnect=False,
    ) as client:
        ok_dup = await client.create_custom_parameter(
            "ExistingCustom",
            min_value=0.0,
            max_value=1.0,
        )
        assert ok_dup is False
        ok_new = await client.create_custom_parameter(
            "BrandNewParam",
            min_value=-1.0,
            max_value=1.0,
            explanation="Safe custom param",
        )
        assert ok_new is True
        info = await client.get_input_parameters()
        assert "ExistingCustom" in info.custom_ids
        assert info.custom_owners["ExistingCustom"] == "VBridger"
        assert "BrandNewParam" in info.custom_ids
        assert info.custom_owners["BrandNewParam"] == client.plugin_name


async def test_vbridger_sync_failure_obeys_cooldown_and_keeps_live_ios_tracking(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failed discovery warns once, obeys cooldown, and emits safe iOS params live."""
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "sync_fail.token",
        auto_reconnect=False,
    ) as client:
        orig_get_params = client.get_input_parameters
        calls = 0
        fail_enabled = True

        async def _flaky_get_params(timeout: float = 5.0):
            nonlocal calls
            calls += 1
            if fail_enabled:
                raise RuntimeError("temporary discovery outage")
            return await orig_get_params(timeout=timeout)

        client.get_input_parameters = _flaky_get_params  # type: ignore[method-assign]
        controller = VTSController(
            client=client,
            fps=60.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        controller._profile_adapter.sync_retry_cooldown = 60.0
        await controller.set_lipsync_level(0.75)

        with caplog.at_level(logging.WARNING):
            async with controller:
                deadline = time.monotonic() + 1.5
                while len(server.inject_frames) < 10 and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)

                # Only one attempt during cooldown; loop kept streaming standard params.
                assert calls == 1
                assert len(server.inject_frames) >= 10
                last_live = server.inject_frames[-1].values
                assert "MouthOpen" in last_live
                assert "EyeOpenLeft" in last_live
                assert "JawOpen" not in last_live
                assert "MouthFunnel" not in last_live
                assert "MouthPucker" not in last_live

                # Offline preview translation still exposes canonical VBridger keys.
                preview_frame = controller.get_current_frame()
                assert "JawOpen" in preview_frame

                sync_warnings = [
                    rec
                    for rec in caplog.records
                    if "Could not query VTS input parameters" in rec.getMessage()
                ]
                assert len(sync_warnings) == 1

                # Once cooldown expires and VTS recovers, sync succeeds cleanly.
                fail_enabled = False
                controller._profile_adapter.sync_retry_cooldown = 0.0
                deadline = time.monotonic() + 1.5
                while (
                    not any("JawOpen" in f.values for f in server.inject_frames)
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.02)
                assert calls == 2
                assert any("JawOpen" in f.values for f in server.inject_frames)


async def test_vbridger_concurrent_sync_is_single_flight(tmp_path: Path) -> None:
    """Overlapping sync_tracking_profile calls serialize and avoid duplicate RPCs."""
    async with MockVTSServer(preseeded_custom_params=[]) as server, VTSClient(
        host=server.host,
        port=server.port,
        token_path=tmp_path / "singleflight.token",
        auto_reconnect=False,
    ) as client:
        orig_get_params = client.get_input_parameters
        get_calls = 0

        async def _slow_get_params(timeout: float = 5.0):
            nonlocal get_calls
            get_calls += 1
            await asyncio.sleep(0.1)
            return await orig_get_params(timeout=timeout)

        client.get_input_parameters = _slow_get_params  # type: ignore[method-assign]
        controller = VTSController(
            client=client,
            fps=60.0,
            tracking_profile="vbridger",
            vbridger_auto_create_missing=True,
        )
        await asyncio.gather(
            controller.sync_tracking_profile(),
            controller.sync_tracking_profile(),
        )
        assert get_calls == 1
        creation_reqs = [
            msg
            for msg in server.raw_requests
            if msg.get("messageType") == "ParameterCreationRequest"
        ]
        created_names = [msg["data"]["parameterName"] for msg in creation_reqs]
        assert len(created_names) == len(set(created_names))


def test_handle_inject_error_ignores_unrelated_foreign_params() -> None:
    """Fallback only activates when foreign custom params are present in the rejected batch."""
    from openvts_live.vts.client import VTSInputParameterList
    from openvts_live.vts.profiles import VTSProfileAdapter

    adapter = VTSProfileAdapter(profile="vbridger")
    adapter._plugin_name = "OpenVTS-Live"
    adapter.discovered = VTSInputParameterList(
        default_ids={"MouthOpen"},
        custom_ids={"JawOpen"},
        custom_owners={"JawOpen": "VBridger"},
    )
    err = VTSAPIError(450, "Some unrelated API error")
    assert adapter.handle_inject_error(err, frame_ids={"MouthOpen"}) is False
    assert adapter.blocked_params == set()
    assert adapter.handle_inject_error(err, frame_ids={"MouthOpen", "JawOpen"}) is True
    assert adapter.blocked_params == {"JawOpen"}
