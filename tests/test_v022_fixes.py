"""Regression tests for OpenVTS-Live EyeOpen 0.70 and FaceParamsConfig (v0.2.2+ retained)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from openvts_live.mcp_server.protocols import (
    RepositoryPersonaEditProvider,
    apply_persona_patch,
    normalize_persona_draft,
)
from openvts_live.models.assets import CharacterPreset, FaceParamsConfig, RolePersona
from openvts_live.models.vts import EmotionName
from openvts_live.storage.repository import AssetRepository
from openvts_live.vts.mixer import DEFAULT_BASE_VALUES, MotionMixer, VTSController
from openvts_live.vts.primitives import EMOTION_OFFSETS


def test_idle_eye_open_070_and_surprised_crosses_080() -> None:
    from openvts_live.ui.widgets.avatar_mirror import DEFAULT_FRAME

    assert math.isclose(DEFAULT_BASE_VALUES["EyeOpenLeft"], 0.70, abs_tol=1e-6)
    assert math.isclose(DEFAULT_BASE_VALUES["EyeOpenRight"], 0.70, abs_tol=1e-6)
    assert math.isclose(DEFAULT_FRAME["EyeOpenLeft"], 0.70, abs_tol=1e-6)
    assert math.isclose(DEFAULT_FRAME["EyeOpenRight"], 0.70, abs_tol=1e-6)

    surprised_eye = (
        DEFAULT_BASE_VALUES["EyeOpenLeft"] + EMOTION_OFFSETS[EmotionName.SURPRISED]["EyeOpenLeft"]
    )
    assert surprised_eye == pytest.approx(0.85)
    assert surprised_eye > 0.80


def test_face_params_model_patch_and_mcp_preservation(tmp_path: Path) -> None:
    # Default & legacy backward compatibility
    legacy = RolePersona.model_validate({"id": "p-legacy", "name": "旧人设"})
    assert legacy.face_params.eye_open_idle == pytest.approx(0.70)
    assert legacy.face_params.mouth_open_scale == pytest.approx(1.00)

    # Partial merge via persona_patch
    draft = normalize_persona_draft(legacy.model_dump(mode="json"))
    patched, updated = apply_persona_patch(draft, {"face_params": {"eye_open_idle": 0.58}})
    assert updated == ["face_params"]
    assert patched["face_params"] == {"eye_open_idle": 0.58, "mouth_open_scale": 1.0}

    # RepositoryPersonaEditProvider preserves face_params across unrelated edits
    repo = AssetRepository(base_dir=tmp_path)
    p = RolePersona(
        id="p-fp",
        name="参数测试",
        face_params=FaceParamsConfig(eye_open_idle=0.62, mouth_open_scale=1.35),
    )
    repo.save_persona(p)
    provider = RepositoryPersonaEditProvider(repo, persona_id="p-fp")
    res = provider.update_fields({"name": "参数测试改名"}, mode="merge")
    assert res["ok"] is True
    reloaded = repo.get_persona("p-fp")
    assert reloaded is not None
    assert reloaded.face_params.eye_open_idle == pytest.approx(0.62)
    assert reloaded.face_params.mouth_open_scale == pytest.approx(1.35)

    # Partial update through MCP preserves untouched sibling field
    provider.update_fields({"face_params": {"mouth_open_scale": 1.60}}, mode="merge")
    reloaded2 = repo.get_persona("p-fp")
    assert reloaded2 is not None
    assert reloaded2.face_params.eye_open_idle == pytest.approx(0.62)
    assert reloaded2.face_params.mouth_open_scale == pytest.approx(1.60)


def _ensure_qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_face_params_editor_dialog_and_wizard_roundtrip(tmp_path: Path) -> None:
    _ensure_qt_app()
    from openvts_live.ui.widgets.asset_dialogs import PersonaEditDialog, PersonaWizardDialog
    from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget

    repo = AssetRepository(base_dir=tmp_path)
    persona = RolePersona(
        id="p-ui",
        name="界面测试",
        face_params=FaceParamsConfig(eye_open_idle=0.55, mouth_open_scale=1.45),
    )
    repo.save_persona(persona)

    editor = PersonaEditorWidget(repo)
    try:
        editor.load_persona(persona)
        assert editor.eye_open_idle_slider.value() == 55
        assert editor.eye_open_idle_value.text() == "0.55"
        assert editor.mouth_open_scale_slider.value() == 145
        assert editor.mouth_open_scale_value.text() == "1.45×"
        built = editor.build_persona()
        assert built.face_params.eye_open_idle == pytest.approx(0.55)
        assert built.face_params.mouth_open_scale == pytest.approx(1.45)

        editor.reset_draft()
        assert editor.eye_open_idle_slider.value() == 70
        assert editor.mouth_open_scale_slider.value() == 100
    finally:
        editor.close()

    edit_dlg = PersonaEditDialog(repo, persona)
    try:
        edit_dlg.editor.eye_open_idle_slider.setValue(64)
        edit_dlg.editor.mouth_open_scale_slider.setValue(125)
        updated = edit_dlg.build_persona()
        assert updated.face_params.eye_open_idle == pytest.approx(0.64)
        assert updated.face_params.mouth_open_scale == pytest.approx(1.25)
    finally:
        edit_dlg.close()

    wiz = PersonaWizardDialog(repo)
    try:
        wiz.name_edit.setText("向导角色")
        wiz.editor.eye_open_idle_slider.setValue(58)
        wiz.editor.mouth_open_scale_slider.setValue(130)
        created = wiz.build_persona()
        assert created.face_params.eye_open_idle == pytest.approx(0.58)
        assert created.face_params.mouth_open_scale == pytest.approx(1.30)
    finally:
        wiz.close()


def test_motion_mixer_and_orchestrator_face_params_runtime(tmp_path: Path) -> None:
    # Default (0.70, 1.00) matches plain MotionMixer bit-identically.
    m_base = MotionMixer(idle_enabled=False, seed=7)
    m_default = MotionMixer(idle_enabled=False, seed=7)
    m_default.set_face_params(0.70, 1.00)
    m_base.set_lipsync_level(0.5)
    m_default.set_lipsync_level(0.5)
    assert m_base.tick(dt=1.0 / 60.0) == m_default.tick(dt=1.0 / 60.0)

    # Custom (0.60, 1.50): eye shifts to 0.60, mouth scales by 1.50 clamped to 1.0.
    mixer = MotionMixer(idle_enabled=False, seed=7)
    mixer.set_face_params(0.60, 1.50)
    frame_idle = mixer.tick(dt=1.0 / 60.0)
    assert frame_idle["EyeOpenLeft"] == pytest.approx(0.60)
    assert frame_idle["EyeOpenRight"] == pytest.approx(0.60)

    mixer.set_lipsync_level(0.5)
    for _ in range(30):
        frame_talk = mixer.tick(dt=1.0 / 60.0)
    assert frame_talk["MouthOpen"] > 0.70

    mixer.set_lipsync_level(0.9)
    for _ in range(30):
        frame_loud = mixer.tick(dt=1.0 / 60.0)
    assert frame_loud["MouthOpen"] == pytest.approx(1.0)

    # Blink still closes eyes cleanly to ~0.0 with custom eye_open_idle.
    blink_mixer = MotionMixer(
        idle_enabled=True,
        seed=42,
        blink_min_interval=0.4,
        blink_max_interval=0.5,
        blink_duration=0.16,
    )
    blink_mixer.set_face_params(0.60, 1.20)
    min_eye = 1.0
    for _ in range(180):
        min_eye = min(min_eye, blink_mixer.tick(dt=1.0 / 60.0)["EyeOpenLeft"])
    assert min_eye < 0.05

    # VTSController forwards set_face_params & orchestrator applies on init/update.
    ctrl = VTSController(mixer=MotionMixer(idle_enabled=False))
    from openvts_live.runtime.orchestrator import LiveSessionOrchestrator

    repo = AssetRepository(base_dir=tmp_path)
    cfg = repo.load_config()
    p1 = RolePersona(
        id="p-orch",
        name="运行角色",
        face_params=FaceParamsConfig(eye_open_idle=0.52, mouth_open_scale=1.40),
    )
    preset = CharacterPreset(
        id="preset-orch",
        name="测试预设",
        persona_id=p1.id,
        voice_pack_id="vp-default",
        long_term_vault_id="vault-default",
    )
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=p1,
        repo=repo,
        vts_backend=ctrl,
    )
    assert ctrl.mixer.tick(dt=1.0 / 60.0)["EyeOpenLeft"] == pytest.approx(0.52)
    p2 = p1.model_copy(
        update={"face_params": FaceParamsConfig(eye_open_idle=0.66, mouth_open_scale=0.80)}
    )
    orch.update_persona(p2)
    assert ctrl.mixer.tick(dt=1.0 / 60.0)["EyeOpenLeft"] == pytest.approx(0.66)


