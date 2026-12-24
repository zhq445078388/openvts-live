"""Avatar state feedback tests: live state block, held poses, clear_previous, cheek_puff clamp."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from openvts_live.llm.agent import LiveAgent, _compose_system_prompt, build_default_stage_tools
from openvts_live.llm.client import DirectLLMClient
from openvts_live.mcp_server.protocols import StubVTSBackend
from openvts_live.mcp_server.server import create_mcp_server
from openvts_live.memory import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, LLMConfig, LLMProtocol
from openvts_live.models.vts import (
    ActionName,
    EmotionName,
    VTSActiveActionState,
    VTSStateSnapshot,
    format_avatar_state_context,
)
from openvts_live.runtime import LiveSessionOrchestrator
from openvts_live.vts import (
    VBRIDGER_ONLY_PARAMETERS,
    MotionMixer,
    VTSController,
    VTSProfileAdapter,
)


def test_format_avatar_state_context_neutral_idle_ios_and_vbridger() -> None:
    ios_ctx = format_avatar_state_context(VTSStateSnapshot())
    assert "- 追踪模式：ios（标准表情动作模式）" in ios_ctx
    assert "- 当前表情：neutral（自然平静）" in ios_ctx
    assert "- 进行中动作：无" in ios_ctx
    assert "临时参数覆盖" not in ios_ctx
    assert "clear_previous" not in ios_ctx
    assert "持续保持中" not in ios_ctx

    vb_ctx = format_avatar_state_context(VTSStateSnapshot(tracking_profile="vbridger"))
    assert "- 追踪模式：vbridger（支持吐舌头/嘟嘴/鼓腮/做鬼脸/眨眼等表情动作）" in vb_ctx
    assert "- 当前表情：neutral（自然平静）" in vb_ctx
    assert "- 进行中动作：无" in vb_ctx


def test_format_avatar_state_context_emotion_hold_and_timed_states() -> None:
    holding = format_avatar_state_context(
        VTSStateSnapshot(
            active_emotion=EmotionName.ANGRY,
            emotion_intensity=0.8,
            emotion_remaining_sec=None,
        )
    )
    expected = (
        "- 当前表情：angry（强度 0.80，持续保持中；"
        '可延续/切换，回正可调 vts_set_emotion("neutral")）'
    )
    assert expected in holding

    timed = format_avatar_state_context(
        VTSStateSnapshot(
            tracking_profile="vbridger",
            active_emotion=EmotionName.ANGRY,
            emotion_intensity=0.6,
            emotion_remaining_sec=3.2,
        )
    )
    assert "- 当前表情：angry（强度 0.60，剩余 3.2s 后自动回正）" in timed
    assert "持续保持中" not in timed


def test_format_avatar_state_context_actions_overrides_and_held_pose() -> None:
    ctx = format_avatar_state_context(
        VTSStateSnapshot(
            tracking_profile="vbridger",
            active_actions=[ActionName.WINK, ActionName.TONGUE_OUT],
            active_action_details=[
                VTSActiveActionState(
                    action=ActionName.WINK, remaining_sec=0.94, intensity=0.7, hold=False
                ),
                VTSActiveActionState(
                    action=ActionName.TONGUE_OUT, remaining_sec=0.56, intensity=0.7, hold=False
                ),
            ],
            active_overrides=["TongueOut"],
        )
    )
    assert "wink（剩余 0.9s）" in ctx
    assert "tongue_out（剩余 0.6s）" in ctx
    assert "clear_previous=true" in ctx
    assert "- 临时参数覆盖：TongueOut" in ctx

    held = format_avatar_state_context(
        VTSStateSnapshot(
            active_actions=[ActionName.WINK],
            active_action_details=[
                VTSActiveActionState(
                    action=ActionName.WINK, remaining_sec=None, intensity=0.8, hold=True
                )
            ],
        )
    )
    assert "wink（持续保持中）" in held
    assert "剩余" not in held

    fallback = format_avatar_state_context(
        VTSStateSnapshot(active_actions=[ActionName.NOD, ActionName.WINK])
    )
    assert "nod" in fallback and "wink" in fallback
    assert "clear_previous=true" in fallback


def test_mixer_active_action_details_and_emotion_remaining_sec() -> None:
    mixer = MotionMixer(idle_enabled=False)
    mixer.set_emotion(EmotionName.ANGRY, intensity=0.8, duration=5.0)
    assert mixer.emotion_remaining_sec == pytest.approx(5.0)
    mixer.tick(dt=1.0)
    assert mixer.emotion_remaining_sec == pytest.approx(4.0)

    mixer.perform_action(ActionName.WINK, intensity=0.7, duration=2.0)
    mixer.tick(dt=0.5)
    assert mixer.active_action_details() == [
        {
            "action": "wink",
            "remaining_sec": 1.5,
            "intensity": 0.7,
            "hold": False,
        }
    ]
    mixer.tick(dt=1.5)
    assert mixer.active_action_details() == []
    assert mixer.active_actions == []

    mixer.set_emotion(EmotionName.SAD, intensity=0.5, duration=0)
    assert mixer.emotion_remaining_sec is None
    mixer.tick(dt=10.0)
    assert mixer.active_emotion == EmotionName.SAD

    mixer.set_emotion(EmotionName.SAD, intensity=0.5, duration=None)
    assert mixer.emotion_remaining_sec == pytest.approx(4.5)
    mixer.tick(dt=4.6)
    assert mixer.active_emotion == EmotionName.NEUTRAL

    mixer.set_emotion(EmotionName.ANGRY, intensity=0.8, duration=2.0)
    mixer.tick(dt=2.1)
    assert mixer.active_emotion == EmotionName.NEUTRAL
    assert mixer.emotion_remaining_sec is None


async def test_compose_system_prompt_and_agent_run_turn_include_avatar_state() -> None:
    snapshot = VTSStateSnapshot(
        tracking_profile="vbridger",
        active_emotion=EmotionName.ANGRY,
        emotion_intensity=0.8,
        active_actions=[ActionName.WINK],
        active_action_details=[
            VTSActiveActionState(
                action=ActionName.WINK, remaining_sec=0.9, intensity=0.7, hold=False
            )
        ],
        active_overrides=["TongueOut"],
    )
    state_ctx = format_avatar_state_context(snapshot)

    composed = _compose_system_prompt(
        "主播基础设定",
        rag_context="观众喜欢轻音乐",
        short_term_context="观众：晚上好",
        avatar_state_context=state_ctx,
    )
    assert "## 当前形象状态" in composed
    assert state_ctx in composed
    assert "当前表情：angry（强度 0.80" in composed
    assert "wink（剩余 0.9s）" in composed
    assert "不需要每轮强行回正" in composed
    assert "## 当前形象状态" not in _compose_system_prompt("主播基础设定")

    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "好的"},
                    }
                ]
            },
        )

    cfg = LLMConfig(
        protocol=LLMProtocol.OPENAI_CHAT,
        base_url="https://mock.local/v1",
        api_key="k",
    )
    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        agent = LiveAgent(client)
        result = await agent.run_turn(
            "在吗",
            system_prompt="你是主播",
            avatar_state_context=state_ctx,
        )
    assert result.text == "好的"
    # Dynamic Layer-2 avatar state now lives in the trailing user message to keep the
    # system message byte-identical across turns for KV prefix caching.
    system_msg = requests[0]["messages"][0]["content"]
    user_msg = requests[0]["messages"][1]["content"]
    assert "## 当前形象状态" not in system_msg
    assert "## 当前形象状态" in user_msg
    assert "当前表情：angry" in user_msg
    assert "wink（剩余 0.9s）" in user_msg
    assert "临时参数覆盖：TongueOut" in user_msg


async def test_held_pose_action_stays_active_past_1_5s_and_clears_with_clear_previous() -> None:
    controller = VTSController(client=None, tracking_profile="vbridger")
    await controller.perform_action(ActionName.WINK, intensity=0.8, duration=1.5, hold=True)
    for _ in range(150):  # 2.5s > 1.5s motion cycle
        controller.mixer.tick(dt=1.0 / 60.0)
    assert controller.mixer.active_actions == [ActionName.WINK]
    frame = controller.mixer.tick(dt=1.0 / 60.0)
    assert frame["EyeOpenLeft"] <= 0.05  # held at the steady wink pose

    ctx = format_avatar_state_context(await controller.get_state())
    assert "wink（持续保持中）" in ctx
    assert "剩余" not in ctx

    # The model replaces the held wink with a held tongue_out via clear_previous=True.
    await controller.perform_action(
        ActionName.TONGUE_OUT,
        intensity=0.9,
        duration=1.5,
        hold=True,
        clear_previous=True,
    )
    assert controller.mixer.active_actions == [ActionName.TONGUE_OUT]
    ctx2 = format_avatar_state_context(await controller.get_state())
    assert "tongue_out（持续保持中）" in ctx2
    assert "wink" not in ctx2

    for _ in range(150):
        controller.mixer.tick(dt=1.0 / 60.0)
    raw = controller.mixer.tick(dt=1.0 / 60.0)
    assert controller.mixer.active_actions == [ActionName.TONGUE_OUT]
    assert raw["TongueOut"] >= 0.8

    # A normal (non-held) action still retires after its own cycle.
    controller.mixer.clear_actions()
    controller.mixer.perform_action(ActionName.WINK, intensity=0.8, duration=1.0)
    for _ in range(90):
        controller.mixer.tick(dt=1.0 / 60.0)
    assert controller.mixer.active_actions == []


async def test_orchestrator_injects_live_avatar_state_every_turn(tmp_path: Path) -> None:
    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="sk-test-state",
        ),
    )
    persona = RolePersona(id="p-state", name="小星", system_prompt="你是活泼的虚拟主播。")
    preset = CharacterPreset(
        id="preset-state",
        name="小星直播间",
        persona_id=persona.id,
        voice_pack_id="voice-state",
        long_term_vault_id="vault-state",
    )
    memory = MemoryService(base_dir=tmp_path)
    controller = VTSController(client=None, tracking_profile="vbridger")
    llm_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_requests.append(body)
        last = body["messages"][-1]
        if last["role"] == "user":
            if "content: 你好" in last["content"]:
                calls = [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {
                            "name": "vts_set_emotion",
                            "arguments": json.dumps({"emotion": "angry", "intensity": 0.8}),
                        },
                    },
                    {
                        "id": "tc2",
                        "type": "function",
                        "function": {
                            "name": "vts_perform_action",
                            "arguments": json.dumps(
                                {
                                    "action": "wink",
                                    "intensity": 0.8,
                                    "duration": 1.5,
                                    "hold": True,
                                }
                            ),
                        },
                    },
                ]
            else:
                calls = [
                    {
                        "id": "tc3",
                        "type": "function",
                        "function": {
                            "name": "vts_perform_action",
                            "arguments": json.dumps(
                                {
                                    "action": "tongue_out",
                                    "intensity": 0.9,
                                    "duration": 1.5,
                                    "hold": True,
                                    "clear_previous": True,
                                }
                            ),
                        },
                    }
                ]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {"role": "assistant", "content": "", "tool_calls": calls},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "好呀！"},
                    }
                ]
            },
        )

    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=controller,
        memory_service=memory,
        llm_client=llm,
        auto_speak=False,
    )
    try:
        await orch.handle_user_text("你好", user_name="观众甲")
        turn1_system = llm_requests[0]["messages"][0]["content"]
        turn1_user = llm_requests[0]["messages"][1]["content"]
        assert "## 当前形象状态" not in turn1_system
        assert "## 当前形象状态" in turn1_user
        assert "当前表情：neutral" in turn1_user
        assert "追踪模式：vbridger" in turn1_user
        # Default duration applies naturally (angry=3.5s) while held wink persists.
        assert controller.mixer.active_emotion == EmotionName.ANGRY
        assert controller.mixer.active_actions == [ActionName.WINK]
        assert controller.mixer.emotion_remaining_sec == pytest.approx(3.5)

        await orch.handle_user_text("现在还生气吗？", user_name="观众乙")
        turn2_requests = [
            req for req in llm_requests if req["messages"][-1]["role"] == "user"
        ]
        turn2_system = turn2_requests[-1]["messages"][0]["content"]
        turn2_user = turn2_requests[-1]["messages"][1]["content"]
        # System message is byte-identical across turns for KV prefix caching.
        assert turn2_system == turn1_system
        assert "## 当前形象状态" in turn2_user
        assert "当前表情：angry（强度 0.80，剩余 3.5s 后自动回正）" in turn2_user
        assert "wink（持续保持中）" in turn2_user
        assert "clear_previous=true" in turn2_user
        assert "不需要每轮强行回正" in turn2_user

        # Turn 2's clear_previous=True replaced the held wink with held tongue_out.
        assert controller.mixer.active_actions == [ActionName.TONGUE_OUT]
        assert controller.mixer.active_emotion == EmotionName.ANGRY
        after_turn2 = format_avatar_state_context(await controller.get_state())
        assert "tongue_out（持续保持中）" in after_turn2
        assert "wink" not in after_turn2
    finally:
        await orch.close()
        await llm.aclose()
        await memory.close()


def test_perform_action_clear_previous_replaces_and_default_blends() -> None:
    mixer = MotionMixer(idle_enabled=False)
    mixer.perform_action(ActionName.NOD, intensity=0.8, duration=5.0)
    mixer.perform_action(ActionName.WINK, intensity=0.8, duration=5.0)
    assert mixer.active_actions == [ActionName.NOD, ActionName.WINK]
    mixer.perform_action(ActionName.POUT, intensity=0.8, duration=5.0, clear_previous=True)
    assert mixer.active_actions == [ActionName.POUT]
    assert mixer.active_action_details()[0]["action"] == "pout"


async def test_clear_previous_and_hold_across_controller_mcp_and_agent() -> None:
    controller = VTSController(client=None, tracking_profile="vbridger")
    await controller.perform_action(ActionName.NOD, intensity=0.8, duration=5.0)
    await controller.perform_action(ActionName.WINK, intensity=0.8, duration=5.0)
    assert controller.mixer.active_actions == [ActionName.NOD, ActionName.WINK]
    await controller.perform_action(
        ActionName.POUT, intensity=0.8, duration=5.0, clear_previous=True
    )
    assert controller.mixer.active_actions == [ActionName.POUT]

    vts = StubVTSBackend()
    server = create_mcp_server(vts_backend=vts)
    await server.call_tool("vts_perform_action", {"action": "nod"})
    await server.call_tool("vts_perform_action", {"action": "wink", "hold": True})
    assert vts.active_actions == [ActionName.NOD, ActionName.WINK]
    await server.call_tool(
        "vts_perform_action",
        {"action": "tongue_out", "hold": True, "clear_previous": True},
    )
    assert vts.active_actions == [ActionName.TONGUE_OUT]
    state = await vts.get_state()
    assert state.active_action_details[0].action == ActionName.TONGUE_OUT
    assert state.active_action_details[0].hold is True
    assert state.active_action_details[0].remaining_sec is None

    registry = build_default_stage_tools(vts_backend=vts)
    definitions = {d.name: d for d in registry.list_definitions()}
    props = definitions["vts_perform_action"].parameters["properties"]
    assert "hold" in props and "clear_previous" in props
    await registry.invoke(
        "vts_perform_action",
        {"action": "pout", "hold": True, "clear_previous": True},
    )
    assert vts.active_actions == [ActionName.POUT]


async def test_controller_get_state_reports_details_and_overrides() -> None:
    controller = VTSController(client=None, tracking_profile="vbridger")
    await controller.set_emotion(EmotionName.ANGRY, intensity=0.8)
    await controller.perform_action(ActionName.WINK, intensity=0.7, duration=2.0, hold=True)
    await controller.set_parameters({"TongueOut": 0.6}, duration=0.0, hold=5.0)
    snap = await controller.get_state()
    assert snap.active_emotion == EmotionName.ANGRY
    assert snap.emotion_intensity == pytest.approx(0.8)
    assert snap.emotion_remaining_sec == pytest.approx(3.5)
    assert snap.active_actions == [ActionName.WINK]
    assert len(snap.active_action_details) == 1
    detail = snap.active_action_details[0]
    assert detail.action == ActionName.WINK
    assert detail.hold is True
    assert detail.remaining_sec is None
    assert detail.intensity == pytest.approx(0.7)
    assert snap.active_overrides == ["TongueOut"]

    ctx = format_avatar_state_context(snap)
    assert "- 临时参数覆盖：TongueOut" in ctx
    assert "wink（持续保持中）" in ctx

    await controller.set_emotion(EmotionName.ANGRY, intensity=0.8, duration=0)
    hold_snap = await controller.get_state()
    assert hold_snap.emotion_remaining_sec is None


def test_cheek_puff_suppresses_mouth_and_jaw_during_lipsync_and_restores() -> None:
    mixer = MotionMixer(idle_enabled=False)
    mixer.set_lipsync_level(0.9)
    mixer.perform_action(ActionName.TONGUE_OUT, intensity=1.0, duration=3.0)
    for _ in range(30):
        frame = mixer.tick(dt=1.0 / 60.0)
    assert frame["MouthOpen"] > 0.75
    assert frame["JawOpen"] > 0.3
    assert mixer.cheek_puff_closure == 0.0

    mixer.perform_action(ActionName.CHEEK_PUFF, intensity=1.0, duration=1.0)
    for _ in range(30):  # mid-action (~0.5s)
        frame = mixer.tick(dt=1.0 / 60.0)
    assert mixer.cheek_puff_closure == pytest.approx(1.0, abs=1e-6)
    assert frame["CheekPuff"] > 0.7
    assert frame["MouthOpen"] == pytest.approx(0.0, abs=1e-6)
    assert frame["JawOpen"] == pytest.approx(0.0, abs=1e-6)

    for _ in range(35):  # past the 1.0s cheek_puff cycle, tongue_out still active
        frame = mixer.tick(dt=1.0 / 60.0)
    assert ActionName.CHEEK_PUFF not in mixer.active_actions
    assert mixer.cheek_puff_closure == 0.0
    assert frame["MouthOpen"] > 0.75
    assert frame["JawOpen"] > 0.3


def test_vbridger_cheek_puff_also_closes_synthesized_speech_jaw() -> None:
    controller = VTSController(client=None, tracking_profile="vbridger")
    controller.mixer.idle_enabled = False
    controller.mixer.set_lipsync_level(0.9)
    for _ in range(30):
        controller.mixer.tick(dt=1.0 / 60.0)
    before = controller.get_current_frame()
    assert before["JawOpen"] > 0.25

    controller.mixer.perform_action(ActionName.CHEEK_PUFF, intensity=1.0, duration=1.0)
    for _ in range(30):
        controller.mixer.tick(dt=1.0 / 60.0)
    during = controller.get_current_frame()
    assert during["CheekPuff"] > 0.7
    assert during["JawOpen"] <= 0.02
    assert during["MouthOpen"] <= 0.02

    for _ in range(45):
        controller.mixer.tick(dt=1.0 / 60.0)
    after = controller.get_current_frame()
    assert controller.mixer.cheek_puff_closure == 0.0
    assert after["JawOpen"] > 0.25


def test_ios_mode_emits_zero_vb_parameters_with_state_feedback() -> None:
    ios = VTSProfileAdapter("ios")
    mixer = MotionMixer(idle_enabled=False)
    mixer.set_lipsync_level(0.8)
    mixer.set_emotion(EmotionName.ANGRY, intensity=0.8)
    for action in (
        ActionName.CHEEK_PUFF,
        ActionName.TONGUE_OUT,
        ActionName.POUT,
        ActionName.SILLY_FACE,
        ActionName.WINK,
    ):
        mixer.clear_actions()
        mixer.perform_action(
            action,
            intensity=1.0,
            duration=0.8,
            hold=action is ActionName.WINK,
        )
        for _ in range(30):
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

    snap = VTSStateSnapshot(
        tracking_profile="ios",
        active_emotion=EmotionName.ANGRY,
        emotion_intensity=0.8,
        active_actions=mixer.active_actions,
        active_action_details=[
            VTSActiveActionState(action=ActionName.WINK, hold=True, intensity=1.0)
        ],
    )
    ctx = format_avatar_state_context(snap)
    assert "追踪模式：ios" in ctx
    assert "vbridger" not in ctx
