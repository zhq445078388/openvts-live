"""Focused tests for OpenVTS-Live v0.2.1 unified addendum features (Sections A-E)."""

from __future__ import annotations

import asyncio
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from openvts_live.llm.client import DirectLLMClient
from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    ThinkingHabitsConfig,
)
from openvts_live.models.config import AppConfig, DanmakuConfig, LLMConfig, LLMProtocol
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
from openvts_live.storage.repository import AssetRepository
from openvts_live.vts.mixer import (
    DANMAKU_POSITION_GAZE,
    THINKING_HABIT_LABELS,
    MotionMixer,
    pick_thinking_habit,
)


def _ensure_qt_app() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------------------
# Section A: 3x3 Danmaku position & immediate look-at
# ---------------------------------------------------------------------------


def test_danmaku_position_config_and_gaze_offsets(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=str(tmp_path))
    assert cfg.danmaku.danmaku_position == "top_right"
    legacy = DanmakuConfig.model_validate({"enabled": True})
    assert legacy.danmaku_position == "top_right"

    cfg.danmaku.danmaku_position = "mid_left"
    cfg_path = tmp_path / "cfg.yaml"
    cfg.save_yaml(cfg_path)
    reloaded = AppConfig.load_yaml(cfg_path)
    assert reloaded.danmaku.danmaku_position == "mid_left"

    mixer = MotionMixer(idle_enabled=False)
    mixer.set_attention_gaze("mid_left")
    for _ in range(30):
        frame = mixer.tick(dt=1.0 / 60.0)
    assert frame["FaceAngleX"] < -8.0
    assert frame["EyeLeftX"] < -0.35

    mixer.clear_attention_gaze()
    for _ in range(60):
        frame = mixer.tick(dt=1.0 / 60.0)
    assert abs(frame["FaceAngleX"]) < 1.0
    assert "off" in DANMAKU_POSITION_GAZE and DANMAKU_POSITION_GAZE["off"] == {}


async def test_orchestrator_immediate_look_at_and_thinking_habits_cancel(tmp_path: Path) -> None:
    gaze_events: list[tuple[str, float]] = []
    thinking_events: list[str] = []
    cleared_count = 0
    llm_started = asyncio.Event()
    llm_release = asyncio.Event()

    class _MockVTSBackend:
        def __init__(self) -> None:
            self.mixer = MotionMixer(idle_enabled=False)

        def set_attention_gaze(self, position: str | None) -> None:
            gaze_events.append((str(position), time.monotonic()))
            self.mixer.set_attention_gaze(position)

        def clear_attention_gaze(self) -> None:
            nonlocal cleared_count
            cleared_count += 1
            self.mixer.clear_attention_gaze()

        def trigger_thinking_habit(self, habit_name: str | None, *, duration: float = 1.35) -> None:
            del duration
            if habit_name:
                thinking_events.append(habit_name)

        def clear_thinking_habit(self) -> None:
            pass

        async def get_state(self) -> Any:
            from openvts_live.models.vts import VTSStateSnapshot

            return VTSStateSnapshot()

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        llm_started.set()
        await llm_release.wait()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "好呀！"}}
                ]
            },
        )

    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.local/v1",
            api_key="sk-test",
        ),
        danmaku=DanmakuConfig(danmaku_position="bottom_left"),
    )
    persona = RolePersona(
        id="p-th",
        name="小璃",
        system_prompt="测试",
        thinking_habits=ThinkingHabitsConfig(
            brow_raise=100,
            look_up=0,
            tilt_head=0,
            pout_think=0,
            nod_think=0,
            glance_side=0,
        ),
    )
    preset = CharacterPreset(
        id="preset-th",
        name="小璃",
        persona_id=persona.id,
        voice_pack_id="v1",
        long_term_vault_id="vault1",
    )
    backend = _MockVTSBackend()
    async with DirectLLMClient(cfg.llm, transport=httpx.MockTransport(slow_handler)) as llm:
        orch = LiveSessionOrchestrator(
            config=cfg,
            preset=preset,
            persona=persona,
            vts_backend=backend,  # type: ignore[arg-type]
            llm_client=llm,
            auto_speak=False,
        )
        t0 = time.monotonic()
        dm_task = asyncio.create_task(
            orch.handle_event(
                StreamEvent(
                    platform=Platform.BILIBILI,
                    event_type=EventType.DANMAKU,
                    priority=EventPriority.P2_DANMAKU,
                    content="晚上好！",
                )
            )
        )
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)
        assert gaze_events and gaze_events[0][0] == "bottom_left"
        assert (gaze_events[0][1] - t0) < 0.1
        # Wait long enough for the 0.45s thinking micro-action to fire.
        await asyncio.sleep(0.55)
        assert thinking_events and thinking_events[0] == "brow_raise"
        llm_release.set()
        res = await dm_task
        assert not res.cancelled
        assert cleared_count >= 1

        # Mic event looks forward attentively.
        gaze_events.clear()
        mic_task = asyncio.create_task(
            orch.handle_event(
                StreamEvent(
                    platform=Platform.MICROPHONE,
                    event_type=EventType.SPEECH,
                    priority=EventPriority.P0_MIC,
                    content="听到吗？",
                )
            )
        )
        await mic_task
        assert gaze_events and gaze_events[0][0] == "front"
        await orch.close()


# ---------------------------------------------------------------------------
# Section B: ThinkingHabitsConfig & anti-repeat picker & UI round-trip
# ---------------------------------------------------------------------------


def test_thinking_habits_picker_and_persona_editor_round_trip(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    zero = ThinkingHabitsConfig(
        brow_raise=0, look_up=0, tilt_head=0, pout_think=0, nod_think=0, glance_side=0
    )
    assert pick_thinking_habit(zero) is None

    rng = random.Random(123)
    two_only = ThinkingHabitsConfig(
        brow_raise=50, look_up=50, tilt_head=0, pout_think=0, nod_think=0, glance_side=0
    )
    last = None
    for _ in range(20):
        picked = pick_thinking_habit(two_only, last_habit=last, rng=rng)
        assert picked in ("brow_raise", "look_up")
        assert picked != last
        last = picked
    assert len(THINKING_HABIT_LABELS) == 6

    repo = AssetRepository(base_dir=tmp_path)
    editor = PersonaEditorWidget(repo)
    try:
        custom = RolePersona(
            id="p-custom",
            name="测试人设",
            thinking_habits=ThinkingHabitsConfig(
                brow_raise=77, look_up=11, tilt_head=88, pout_think=5, nod_think=44, glance_side=22
            ),
        )
        editor.load_persona(custom)
        rebuilt = editor.build_persona()
        assert rebuilt.thinking_habits == custom.thinking_habits
    finally:
        editor.close()


# ---------------------------------------------------------------------------

async def test_r2_p0_3_stop_during_chunk0_synthesis_does_not_deadlock() -> None:
    from openvts_live.tts.playback import AudioPlayer
    from openvts_live.tts.service import TTSService

    synth_started = asyncio.Event()
    synth_block = asyncio.Event()
    calls: list[str] = []

    class _HangingFirstSynth:
        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
        ) -> Any:
            del voice_profile, voice_id, speed, pitch_shift
            calls.append(text)
            if len(calls) == 1:
                synth_started.set()
                await synth_block.wait()
            return type(
                "_A",
                (),
                {
                    "samples": np.zeros(1600, dtype=np.float32),
                    "sample_rate": 16000,
                    "duration_sec": 0.1,
                    "engine_name": "fake-ok",
                    "voice_id": "v1",
                },
            )()

    service = TTSService(
        _HangingFirstSynth(),  # type: ignore[arg-type]
        player=AudioPlayer(headless=True),
        realtime=False,
    )
    await service.start()
    try:
        t1 = asyncio.create_task(service.speak("第一句卡在合成里", wait_done=True))
        await asyncio.wait_for(synth_started.wait(), timeout=2.0)
        # stop() must return promptly without deadlocking on chunk_queue.get()!
        await asyncio.wait_for(service.stop(fade_ms=0), timeout=1.5)
        r1 = await asyncio.wait_for(t1, timeout=1.5)
        assert r1["interrupted"] is True
        assert r1["completed"] is False

        # Subsequent speak() must succeed cleanly (worker loop NOT wedged!).
        r2 = await asyncio.wait_for(service.speak("第二句正常播完", wait_done=True), timeout=2.0)
        assert r2["completed"] is True
        assert r2["interrupted"] is False
    finally:
        await service.close()


def test_r2_p1_1_wizard_and_mcp_preserve_thinking_habits(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.mcp_server.protocols import RepositoryPersonaEditProvider
    from openvts_live.ui.widgets.asset_dialogs import PersonaWizardDialog

    repo = AssetRepository(base_dir=tmp_path)
    wiz = PersonaWizardDialog(repo)
    try:
        wiz.name_edit.setText("新角色")
        assert wiz.editor is not None
        wiz.editor._thinking_sliders["tilt_head"].setValue(91)
        wiz.editor._thinking_sliders["pout_think"].setValue(7)
        built = wiz.build_persona()
        assert built.thinking_habits.tilt_head == 91
        assert built.thinking_habits.pout_think == 7
    finally:
        wiz.close()

    # MCP patch updating traits preserves custom thinking_habits (and can patch them directly).
    repo.save_persona(built)
    provider = RepositoryPersonaEditProvider(repo, persona_id=built.id)
    out = provider.update_fields({"traits": ["温柔"]}, mode="merge")
    assert out["ok"] is True
    reloaded = repo.get_persona(built.id)
    assert reloaded is not None
    assert reloaded.thinking_habits.tilt_head == 91
    assert reloaded.thinking_habits.pout_think == 7

    provider.update_fields({"thinking_habits": {"brow_raise": 88}}, mode="merge")
    reloaded2 = repo.get_persona(built.id)
    assert reloaded2 is not None
    assert reloaded2.thinking_habits.brow_raise == 88
    assert reloaded2.thinking_habits.tilt_head == 91



def test_r2_p2_guards_and_paralinguistic_aliases() -> None:
    from openvts_live.tts.rich_text import parse_rich_text, strip_rich_text

    # P2-1: non-numeric / NaN weights never crash pick_thinking_habit.
    bad = {"brow_raise": "abc", "look_up": float("nan"), "tilt_head": True, "nod_think": 25}
    assert pick_thinking_habit(bad) == "nod_think"

    # P2-7: expression-only tags (微笑/害羞) map strictly to VTS emotion cues (no white noise),
    # while vocal cue variants parse as paralinguistic cues (never leak verbatim).
    for expr_cue, expected_emo in (("微笑", "smile"), ("害羞", "shy")):
        segs = parse_rich_text(f"你好<{expr_cue}/>呀")
        assert any(
            s.kind == "cue" and s.cue_kind == "emotion" and s.cue_name == expected_emo
            for s in segs
        ), f"Missing VTS emotion cue for {expr_cue}"
        assert not any(s.kind == "paralinguistic" for s in segs)
        assert strip_rich_text(f"你好<{expr_cue}/>呀") == "你好呀"

    for cue in ("笑哭", "笑死", "哭"):
        segs = parse_rich_text(f"你好<{cue}/>呀")
        assert any(s.kind == "paralinguistic" for s in segs), f"Missing alias for {cue}"
        assert strip_rich_text(f"你好<{cue}/>呀") == "你好呀"


