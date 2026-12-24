"""Regression tests for emotion lip-sync ducking, surprised mouth hold, and emotion durations."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from openvts_live.mcp_server.protocols import RepositoryPersonaEditProvider, StubVTSBackend
from openvts_live.models.assets import (
    CharacterPreset,
    EmotionDurationsConfig,
    FaceParamsConfig,
    RolePersona,
)
from openvts_live.models.config import AppConfig
from openvts_live.models.persona_patch import apply_persona_patch, normalize_persona_draft
from openvts_live.models.vts import (
    DEFAULT_SURPRISED_MOUTH_HOLD_SEC,
    RECOMMENDED_EMOTION_DURATIONS,
    ActionName,
    EmotionName,
    format_recommended_emotion_durations,
)
from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
from openvts_live.storage.repository import AssetRepository
from openvts_live.vts.mixer import MotionMixer, VTSController
from openvts_live.vts.primitives import DEFAULT_BASE_VALUES, EMOTION_OFFSETS
from openvts_live.vts.profiles import (
    VBRIDGER_ONLY_PARAMETERS,
    VTSProfileAdapter,
    synthesize_vbridger_values,
)


def _ensure_qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _tick_for(mixer: MotionMixer, seconds: float, fps: float = 60.0) -> dict[str, float]:
    steps = max(1, int(round(seconds * fps)))
    dt = seconds / steps
    frame = mixer.get_current_frame()
    for _ in range(steps):
        frame = mixer.tick(dt=dt)
    return frame


def test_surprised_silent_keeps_open_gasp_and_vbridger_floors() -> None:
    assert EMOTION_OFFSETS[EmotionName.SURPRISED]["MouthOpen"] == pytest.approx(0.55)
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=20.0)
    mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=5.0)
    frame = _tick_for(mixer, 0.5)

    assert mixer.speech_mouth_duck == 0.0
    assert frame["MouthOpen"] == pytest.approx(0.55, abs=0.02)
    assert frame["EyeOpenLeft"] == pytest.approx(
        DEFAULT_BASE_VALUES["EyeOpenLeft"] + 0.15, abs=0.02
    )
    assert frame["Brows"] == pytest.approx(DEFAULT_BASE_VALUES["Brows"] + 0.45, abs=0.02)

    vb = synthesize_vbridger_values(
        base_frame=frame,
        lip_level=0.0,
        emotion=EmotionName.SURPRISED,
        emotion_intensity=1.0,
        elapsed_t=mixer.current_time,
        speech_mouth_duck=mixer.speech_mouth_duck,
    )
    assert vb["JawOpen"] >= 0.36
    assert vb["MouthFunnel"] >= 0.18
    assert vb["MouthPressLipOpen"] >= 0.30


def test_surprised_mouth_hold_075s_then_yields_to_lipsync_and_expires() -> None:
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=20.0)
    vb_adapter = VTSProfileAdapter("vbridger")
    assert mixer.surprised_mouth_hold_sec == pytest.approx(DEFAULT_SURPRISED_MOUTH_HOLD_SEC)
    assert pytest.approx(0.75) == DEFAULT_SURPRISED_MOUTH_HOLD_SEC

    # Trigger SURPRISED with default duration (2.0s) while speaking softly (RMS 0.15).
    mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=None)
    assert mixer.emotion_remaining_sec == pytest.approx(2.0)
    mixer.set_lipsync_level(0.15)

    # t = 0.30s: still inside 0.75s hold -> iconic open-mouth gasp stays elevated!
    frame_hold = _tick_for(mixer, 0.30)
    assert mixer.speech_mouth_duck == pytest.approx(0.0, abs=1e-4)
    assert frame_hold["MouthOpen"] >= 0.45
    vb_hold = vb_adapter.translate_frame(
        frame_hold,
        lip_level=mixer.lipsync_level,
        emotion=mixer.active_emotion,
        emotion_intensity=mixer.emotion_intensity,
        elapsed_t=mixer.current_time,
        speech_mouth_duck=mixer.speech_mouth_duck,
    )
    assert vb_hold["JawOpen"] >= 0.36
    assert vb_hold["MouthFunnel"] >= 0.18

    # Advance past 0.75s hold to t = 1.05s while speaking with alternating syllables.
    _tick_for(mixer, 0.75)
    assert mixer.active_emotion == EmotionName.SURPRISED
    assert mixer.speech_mouth_duck > 0.85

    mouth_samples: list[float] = []
    jaw_samples: list[float] = []
    funnel_samples: list[float] = []
    press_samples: list[float] = []
    eye_samples: list[float] = []
    brow_samples: list[float] = []

    for level in (0.0, 0.40, 0.05, 0.65):
        mixer.set_lipsync_level(level)
        raw = _tick_for(mixer, 0.18)
        vb_frame = vb_adapter.translate_frame(
            raw,
            lip_level=mixer.lipsync_level,
            emotion=mixer.active_emotion,
            emotion_intensity=mixer.emotion_intensity,
            elapsed_t=mixer.current_time,
            speech_mouth_duck=mixer.speech_mouth_duck,
        )
        mouth_samples.append(raw["MouthOpen"])
        jaw_samples.append(vb_frame["JawOpen"])
        funnel_samples.append(vb_frame["MouthFunnel"])
        press_samples.append(vb_frame["MouthPressLipOpen"])
        eye_samples.append(raw["EyeOpenLeft"])
        brow_samples.append(raw["Brows"])

    # Mouth, JawOpen, MouthFunnel, and MouthPressLipOpen must modulate clearly.
    assert min(mouth_samples) < 0.30, f"MouthOpen stayed locked: {mouth_samples}"
    assert max(mouth_samples) - min(mouth_samples) > 0.30
    assert min(jaw_samples) < 0.25, f"JawOpen stayed locked: {jaw_samples}"
    assert max(jaw_samples) - min(jaw_samples) > 0.18
    assert min(funnel_samples) < 0.14, f"MouthFunnel stayed locked: {funnel_samples}"
    assert min(press_samples) < 0.10, f"MouthPressLipOpen stayed locked: {press_samples}"
    assert max(press_samples) - min(press_samples) > 0.10

    # Eyes and brows stay surprised throughout speaking.
    assert min(eye_samples) > DEFAULT_BASE_VALUES["EyeOpenLeft"] + 0.10
    assert min(brow_samples) > DEFAULT_BASE_VALUES["Brows"] + 0.35

    # Wait until total time >= 2.2s (here ~2.37s) -> default 2.0s expires to NEUTRAL.
    _tick_for(mixer, 0.60)
    assert mixer.active_emotion == EmotionName.NEUTRAL
    assert mixer.emotion_remaining_sec is None


def test_surprised_mouth_hold_zero_yields_immediately_and_recovers_on_silence() -> None:
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=20.0)
    mixer.set_emotion_durations({"surprised_mouth_hold_sec": 0.0, "surprised": 5.0})
    assert mixer.surprised_mouth_hold_sec == 0.0

    mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=None)
    mixer.set_lipsync_level(0.15)
    frame_speaking = _tick_for(mixer, 0.25)

    assert mixer.speech_mouth_duck > 0.95
    assert frame_speaking["MouthOpen"] < 0.25, (
        f"Expected immediate yield at hold=0.0, got {frame_speaking['MouthOpen']}"
    )

    # Silence after speaking smoothly relaxes mouth back toward open gasp while still SURPRISED.
    mixer.set_lipsync_level(0.0)
    frame_silent = _tick_for(mixer, 1.2)
    assert mixer.active_emotion == EmotionName.SURPRISED
    assert mixer.speech_mouth_duck < 0.05
    assert frame_silent["MouthOpen"] > 0.48


def test_l2_action_mouth_open_is_not_attenuated_by_speech_duck() -> None:
    mixer = MotionMixer(idle_enabled=False, emotion_transition_speed=20.0)
    mixer.set_emotion_durations({"surprised_mouth_hold_sec": 0.0})
    mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=5.0)
    mixer.set_lipsync_level(0.10)
    mixer.perform_action(ActionName.SILLY_FACE, intensity=1.0, duration=2.0, hold=True)
    frame = _tick_for(mixer, 0.5)

    # L1 SURPRISED MouthOpen (0.55) is ducked, while L2 SILLY_FACE MouthOpen (0.45) persists!
    assert mixer.speech_mouth_duck > 0.95
    assert frame["MouthOpen"] >= 0.40, (
        f"L2 action MouthOpen should not be ducked: {frame['MouthOpen']}"
    )


def test_ios_mode_stays_free_of_vbridger_params_during_surprised_speech() -> None:
    ios = VTSProfileAdapter("ios")
    mixer = MotionMixer(idle_enabled=False)
    mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0)
    mixer.set_lipsync_level(0.30)
    for _ in range(90):
        raw = mixer.tick(dt=1.0 / 60.0)
        frame = ios.translate_frame(
            raw,
            lip_level=mixer.lipsync_level,
            emotion=mixer.active_emotion,
            emotion_intensity=mixer.emotion_intensity,
            elapsed_t=mixer.current_time,
            speech_mouth_duck=mixer.speech_mouth_duck,
        )
        assert not (set(frame) & VBRIDGER_ONLY_PARAMETERS)


def test_emotion_duration_semantics_and_validation() -> None:
    assert set(RECOMMENDED_EMOTION_DURATIONS) == {
        e for e in EmotionName if e != EmotionName.NEUTRAL
    }
    doc_text = format_recommended_emotion_durations()
    assert "surprised=2.0s" in doc_text
    assert "smile=5.0s" in doc_text

    mixer = MotionMixer(idle_enabled=False)
    # duration=None -> uses default (SURPRISED = 2.0s)
    mixer.set_emotion(EmotionName.SURPRISED, intensity=0.8, duration=None)
    assert mixer.emotion_remaining_sec == pytest.approx(2.0)
    _tick_for(mixer, 2.05)
    assert mixer.active_emotion == EmotionName.NEUTRAL

    # duration=0 -> holds indefinitely
    mixer.set_emotion(EmotionName.SURPRISED, intensity=0.8, duration=0)
    assert mixer.emotion_remaining_sec is None
    _tick_for(mixer, 15.0)
    assert mixer.active_emotion == EmotionName.SURPRISED

    # explicit duration=3.5 -> expires after 3.5s
    mixer.set_emotion(EmotionName.SMILE, intensity=0.9, duration=3.5)
    assert mixer.emotion_remaining_sec == pytest.approx(3.5)
    _tick_for(mixer, 3.0)
    assert mixer.active_emotion == EmotionName.SMILE
    _tick_for(mixer, 0.6)
    assert mixer.active_emotion == EmotionName.NEUTRAL

    # Negative / NaN / inf rejected cleanly
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration must be >= 0"):
            mixer.set_emotion(EmotionName.HAPPY, duration=bad)


async def test_stub_backend_emotion_duration_semantics() -> None:
    stub = StubVTSBackend()
    res_default = await stub.set_emotion(EmotionName.SURPRISED, intensity=0.9, duration=None)
    assert res_default["duration"] == pytest.approx(2.0)

    res_hold = await stub.set_emotion(EmotionName.SURPRISED, intensity=0.9, duration=0)
    assert res_hold["duration"] == 0.0

    with pytest.raises(ValueError, match="duration must be >= 0"):
        await stub.set_emotion(EmotionName.HAPPY, duration=-0.5)

    # NEUTRAL validates duration and normalizes returned duration to None.
    res_neutral = await stub.set_emotion(EmotionName.NEUTRAL, intensity=0.0, duration=5.0)
    assert res_neutral["duration"] is None
    for bad in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration must be >= 0"):
            await stub.set_emotion(EmotionName.NEUTRAL, duration=bad)


async def test_controller_and_mixer_neutral_validate_duration() -> None:
    ctrl = VTSController(fps=60.0)
    res_neutral = await ctrl.set_emotion(EmotionName.NEUTRAL, intensity=0.0, duration=3.0)
    assert res_neutral["duration"] is None
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration must be >= 0"):
            ctrl.mixer.set_emotion(EmotionName.NEUTRAL, duration=bad)
        with pytest.raises(ValueError, match="duration must be >= 0"):
            await ctrl.set_emotion(EmotionName.NEUTRAL, duration=bad)


def test_emotion_durations_model_patch_and_mcp_preservation(tmp_path: Path) -> None:
    # Defaults match RECOMMENDED_EMOTION_DURATIONS and DEFAULT_SURPRISED_MOUTH_HOLD_SEC.
    cfg = EmotionDurationsConfig()
    for emotion, expected in RECOMMENDED_EMOTION_DURATIONS.items():
        assert getattr(cfg, emotion.value) == pytest.approx(expected)
    assert cfg.surprised_mouth_hold_sec == pytest.approx(0.75)

    # Legacy persona JSON/dict without emotion_durations loads cleanly with defaults.
    legacy = RolePersona.model_validate({"id": "legacy", "name": "旧人设"})
    assert legacy.emotion_durations == EmotionDurationsConfig()

    # Partial merge via apply_persona_patch preserves untouched fields.
    draft = normalize_persona_draft(legacy.model_dump(mode="json"))
    patched, updated = apply_persona_patch(
        draft,
        {"emotion_durations": {"surprised": 1.2, "surprised_mouth_hold_sec": 0.45}},
    )
    assert updated == ["emotion_durations"]
    assert patched["emotion_durations"]["surprised"] == pytest.approx(1.2)
    assert patched["emotion_durations"]["surprised_mouth_hold_sec"] == pytest.approx(0.45)
    assert patched["emotion_durations"]["smile"] == pytest.approx(5.0)

    # Bad values rejected cleanly.
    with pytest.raises(ValueError):
        apply_persona_patch(draft, {"emotion_durations": {"surprised": 0.1}})
    with pytest.raises(ValueError):
        apply_persona_patch(draft, {"emotion_durations": {"surprised_mouth_hold_sec": -0.2}})
    with pytest.raises(ValueError):
        apply_persona_patch(draft, {"emotion_durations": {"unknown_key": 3.0}})

    # RepositoryPersonaEditProvider preserves & partial-merges emotion_durations.
    repo = AssetRepository(base_dir=tmp_path)
    custom = RolePersona(
        id="p-mcp",
        name="小星",
        emotion_durations=EmotionDurationsConfig(
            smile=7.5,
            surprised=1.5,
            surprised_mouth_hold_sec=0.35,
        ),
    )
    repo.save_persona(custom)
    provider = RepositoryPersonaEditProvider(repo, persona_id="p-mcp")
    provider.update_fields({"traits": ["活泼"]}, mode="merge")
    reloaded = repo.get_persona("p-mcp")
    assert reloaded is not None
    assert reloaded.emotion_durations.smile == pytest.approx(7.5)
    assert reloaded.emotion_durations.surprised == pytest.approx(1.5)
    assert reloaded.emotion_durations.surprised_mouth_hold_sec == pytest.approx(0.35)

    provider.update_fields({"emotion_durations": {"angry": 6.0}}, mode="merge")
    reloaded2 = repo.get_persona("p-mcp")
    assert reloaded2 is not None
    assert reloaded2.emotion_durations.angry == pytest.approx(6.0)
    assert reloaded2.emotion_durations.surprised == pytest.approx(1.5)
    assert reloaded2.emotion_durations.surprised_mouth_hold_sec == pytest.approx(0.35)


def test_emotion_durations_editor_dialog_and_wizard_roundtrip(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.ui.widgets.asset_dialogs import PersonaEditDialog, PersonaWizardDialog
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    repo = AssetRepository(base_dir=tmp_path)
    persona = RolePersona(
        id="p-ed-ui",
        name="时长测试",
        face_params=FaceParamsConfig(eye_open_idle=0.62, mouth_open_scale=1.20),
        emotion_durations=EmotionDurationsConfig(
            smile=8.0,
            surprised=1.5,
            angry=45.0,  # > 30s slider max: must be preserved if untouched
            surprised_mouth_hold_sec=7.25,  # > 5s slider max: must be preserved if untouched
        ),
    )
    repo.save_persona(persona)

    editor = PersonaEditorWidget(repo)
    try:
        editor.load_persona(persona)
        assert editor._emotion_duration_sliders["smile"].value() == 80
        assert editor._emotion_duration_labels["smile"].text() == "8.0 s"
        assert editor._emotion_duration_labels["angry"].text() == "45.0 s"
        assert editor.surprised_mouth_hold_value.text() == "7.25 s"

        built = editor.build_persona()
        assert built.emotion_durations.smile == pytest.approx(8.0)
        assert built.emotion_durations.surprised == pytest.approx(1.5)
        assert built.emotion_durations.angry == pytest.approx(45.0)
        assert built.emotion_durations.surprised_mouth_hold_sec == pytest.approx(7.25)

        # Interactively changing the slider clears the over-max preservation.
        editor._emotion_duration_sliders["angry"].setValue(60)
        editor.surprised_mouth_hold_slider.setValue(40)
        built2 = editor.build_persona()
        assert built2.emotion_durations.angry == pytest.approx(6.0)
        assert built2.emotion_durations.surprised_mouth_hold_sec == pytest.approx(0.40)

        editor.reset_draft()
        assert editor._emotion_duration_sliders["surprised"].value() == 20
        assert editor.surprised_mouth_hold_slider.value() == 75
        assert editor.surprised_mouth_hold_value.text() == "0.75 s"
    finally:
        editor.close()

    edit_dlg = PersonaEditDialog(repo, persona)
    try:
        edit_dlg.editor._emotion_duration_sliders["surprised"].setValue(10)
        edit_dlg.editor.surprised_mouth_hold_slider.setValue(50)
        updated = edit_dlg.build_persona()
        assert updated.emotion_durations.surprised == pytest.approx(1.0)
        assert updated.emotion_durations.surprised_mouth_hold_sec == pytest.approx(0.50)
        assert updated.emotion_durations.angry == pytest.approx(45.0)
    finally:
        edit_dlg.close()

    wiz = PersonaWizardDialog(repo)
    try:
        wiz.name_edit.setText("向导角色")
        wiz.editor._emotion_duration_sliders["happy"].setValue(65)
        wiz.editor.surprised_mouth_hold_slider.setValue(90)
        created = wiz.build_persona()
        assert created.emotion_durations.happy == pytest.approx(6.5)
        assert created.emotion_durations.surprised_mouth_hold_sec == pytest.approx(0.90)
    finally:
        wiz.close()


def test_orchestrator_applies_and_hot_reloads_emotion_durations(tmp_path: Path) -> None:
    repo = AssetRepository(base_dir=tmp_path)
    cfg = AppConfig(data_dir=str(tmp_path))
    ctrl = VTSController(fps=60.0)
    preset = CharacterPreset(
        id="pr-ed",
        name="测试预设",
        persona_id="p-ed",
        voice_pack_id="vp-ed",
        long_term_vault_id="vt-ed",
    )
    persona = RolePersona(
        id="p-ed",
        name="小星",
        emotion_durations=EmotionDurationsConfig(
            surprised=1.0,
            surprised_mouth_hold_sec=0.25,
        ),
    )
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=ctrl,
        repo=repo,
    )
    try:
        ctrl.mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=None)
        assert ctrl.mixer.emotion_remaining_sec == pytest.approx(1.0)
        assert ctrl.mixer.surprised_mouth_hold_sec == pytest.approx(0.25)
        _tick_for(ctrl.mixer, 1.1)
        assert ctrl.mixer.active_emotion == EmotionName.NEUTRAL

        # Hot-reload via update_persona().
        orch.update_persona(
            persona.model_copy(
                update={
                    "emotion_durations": EmotionDurationsConfig(
                        surprised=3.0,
                        surprised_mouth_hold_sec=0.90,
                    )
                }
            )
        )
        ctrl.mixer.set_emotion(EmotionName.SURPRISED, intensity=1.0, duration=None)
        assert ctrl.mixer.emotion_remaining_sec == pytest.approx(3.0)
        assert ctrl.mixer.surprised_mouth_hold_sec == pytest.approx(0.90)
    finally:
        orch.detach_callbacks()
