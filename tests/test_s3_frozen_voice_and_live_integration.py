"""S3 regression tests: VoicePack frozen persistence, freeze UI/reuse, and live integration."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import AppConfig, AudioConfig
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime.orchestrator import (
    LiveSessionOrchestrator,
    _StreamingReplySpeaker,
    _TurnSpeechState,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.storage_policy import USER_DATA_DIRS
from openvts_live.tts import reference_import as ref_import
from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.progress import TTSProgressEvent
from openvts_live.tts.qwen_tts_engine import QwenTTSEngine
from openvts_live.tts.service import TTSService
from openvts_live.tts.voice_features import (
    QWEN_ENGINE_FAMILY,
    compute_model_fingerprint,
    compute_recipe_digest,
    frozen_feature_path,
    frozen_features_dir,
    save_frozen_feature_atomic,
)
from openvts_live.ui.widgets import voice_picker as vp
from openvts_live.ui.widgets.wizard import PresetWizardWidget


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(predicate, timeout_sec: float = 5.0) -> None:
    app = _qapp()
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def _write_dummy_wav(path: Path, seed: int = 1, sr: int = 24000, duration: float = 0.2) -> Path:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.01 * rng.standard_normal(t.size)
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm16.tobytes())
    return path


class _FakeQwenFreezeClient:
    """In-process stub implementing synthesize + freeze_voice_feature + preview cache."""

    def __init__(self, base_model_id: str = "stub/qwen-base") -> None:
        self.base_model_id = base_model_id
        self.preview_cache: dict[tuple[str, str], np.ndarray] = {}
        self.freeze_calls: list[dict[str, Any]] = []
        self.synth_calls: list[dict[str, Any]] = []
        self.fail_next_freeze: str | None = None
        self.freeze_block_event: threading.Event | None = None
        self.freeze_started_event: threading.Event | None = None
        self._cancelled = False

    def close(self) -> None:
        pass

    def cancel_inflight(self) -> None:
        self._cancelled = True
        if self.freeze_block_event is not None:
            self.freeze_block_event.set()

    def soft_cancel_inflight(self, grace_sec: float = 5.0) -> bool:
        del grace_sec
        self.cancel_inflight()
        return True

    def request(self, req: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.synth_calls.append(dict(req))
        if req.get("cmd") == "freeze_voice_feature":
            return self._handle_freeze(req, kwargs.get("progress_event_callback"))
        return self._handle_synth(req)

    def _handle_synth(self, req: dict[str, Any]) -> dict[str, Any]:
        import wave

        model_fp = compute_model_fingerprint(str(req.get("model_id") or self.base_model_id))
        recipe = str(req.get("recipe_digest") or "")
        frozen_path = str(req.get("frozen_feature_path") or "")
        if frozen_path:
            from openvts_live.tts.voice_features import load_and_verify_frozen_feature

            load_and_verify_frozen_feature(
                frozen_path,
                expected_model_fingerprint=str(req.get("expected_model_fingerprint") or "") or None,
                expected_engine_family=QWEN_ENGINE_FAMILY,
            )
            frozen_loaded = True
        else:
            if recipe:
                self.preview_cache[(model_fp, recipe)] = np.linspace(
                    0.1, 0.8, 16, dtype=np.float32
                )
            frozen_loaded = False

        out = Path(str(req["output_path"]))
        sr = 24000
        sig = (0.2 * np.sin(2.0 * np.pi * 240.0 * np.arange(sr // 5) / sr) * 32767.0).astype(
            np.int16
        )
        with wave.open(str(out), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(sig.tobytes())
        return {
            "ok": True,
            "wav_path": str(out),
            "sample_rate": sr,
            "clone_mode": "x_vector_only",
            "frozen_loaded": frozen_loaded,
            "cache_hit": frozen_loaded,
            "preview_feature_ready": bool(recipe and not frozen_loaded),
            "model_fingerprint": model_fp,
            "backend": "cpu",
            "device": "cpu",
        }

    def _handle_freeze(self, req: dict[str, Any], emit: Any) -> dict[str, Any]:
        self._cancelled = False
        self.freeze_calls.append(dict(req))
        if self.freeze_started_event is not None:
            self.freeze_started_event.set()
        if callable(emit):
            emit(
                TTSProgressEvent(
                    stage="reference",
                    message="正在提取参考音频音色特征…",
                    progress=0.4,
                )
            )
        if self.freeze_block_event is not None:
            self.freeze_block_event.wait(timeout=5.0)
        if self._cancelled:
            return {"ok": False, "error": "cancelled"}
        if self.fail_next_freeze is not None:
            msg = self.fail_next_freeze
            self.fail_next_freeze = None
            return {"ok": False, "error": msg}

        model_id = str(req.get("model_id") or self.base_model_id)
        model_fp = compute_model_fingerprint(model_id)
        recipe = str(req.get("recipe_digest") or "")
        cached = self.preview_cache.get((model_fp, recipe))
        reused = cached is not None
        emb = cached if cached is not None else np.linspace(0.2, 0.9, 16, dtype=np.float32)
        ref, dest = save_frozen_feature_atomic(
            req["output_dir"],
            ref_spk_embedding=emb,
            engine_family=QWEN_ENGINE_FAMILY,
            model_id=str(req.get("logical_model_id") or model_id),
            model_fingerprint=model_fp,
            recipe_digest=recipe,
            clone_mode="x_vector_only",
            denoise_version=DENOISE_ALGO_VERSION,
            track_summary=str(req.get("track_summary") or ""),
        )
        if callable(emit):
            emit(
                TTSProgressEvent(
                    stage="serialize",
                    message="正在保存并校验固定声线…",
                    progress=0.9,
                )
            )
        return {
            "ok": True,
            "feature_ref": ref.to_dict(),
            "feature_path": str(dest),
            "reused_preview": reused,
            "model_fingerprint": model_fp,
            "recipe_digest": recipe,
            "clone_mode": "x_vector_only",
            "elapsed_ms": 2.5,
        }


def _make_stub_qwen_engine(
    tmp_path: Path,
    client: _FakeQwenFreezeClient,
    *,
    base_model_id: str = "stub/qwen-base",
) -> QwenTTSEngine:
    return QwenTTSEngine(
        runtime_dir=tmp_path / "tts_runtime",
        features_dir=frozen_features_dir(tmp_path),
        base_model_id=base_model_id,
        model_mode="auto",
        worker_client=client,
    )


def _configure_xhigh(repo: AssetRepository, base_model_id: str = "stub/qwen-base") -> AppConfig:
    cfg = AppConfig(
        data_dir=str(repo.base_dir),
        audio=AudioConfig(
            tts_tier="xhigh",
            tts_runtime_dir=str(repo.base_dir / "tts_runtime"),
            tts_qwen_base_model_id=base_model_id,
            tts_qwen_model_mode="auto",
            output_device="",
        ),
    )
    repo.save_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# 1. Repository persistence, dedup/GC, export privacy, migration, old-pack upgrade
# ---------------------------------------------------------------------------
def test_repository_frozen_persistence_dedup_gc_and_export_privacy(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    assert "voices" in USER_DATA_DIRS
    features_dir = repo.frozen_features_dir()
    assert features_dir == tmp_path / "voices" / "_features"

    emb = np.linspace(0.1, 0.5, 16, dtype=np.float32)
    ref, blob = save_frozen_feature_atomic(
        features_dir,
        ref_spk_embedding=emb,
        model_id="stub/qwen-base",
        model_fingerprint=compute_model_fingerprint("stub/qwen-base"),
        recipe_digest="a" * 32,
        clone_mode="x_vector_only",
    )
    assert blob.is_file()

    # Old pack without frozen_profiles still loads cleanly
    legacy_path = repo.voices_dir / "legacy_v1.json"
    legacy_path.write_text(
        json.dumps(
            {
                "id": "legacy_v1",
                "name": "旧声线",
                "is_builtin": False,
                "gender": "female",
                "tracks": [
                    {
                        "index": 0,
                        "source_type": "builtin",
                        "voice_id": "zh_female_sweet",
                        "weight": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_legacy = repo.get_voice_pack("legacy_v1")
    assert loaded_legacy is not None and loaded_legacy.frozen_profiles == {}

    # Save pack with frozen profile -> copy shares exact feature blob
    wav = _write_dummy_wav(tmp_path / "raw.wav")
    pack = VoicePack(
        id="v_frozen_a",
        name="固定声线A",
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: ref.to_dict()},
    )
    repo.save_voice_pack(pack)
    copied = repo.copy_voice_pack("v_frozen_a", "固定声线B")
    assert copied.frozen_profiles == pack.frozen_profiles
    assert len(list(features_dir.glob("*.ovts_voice.npz"))) == 1

    # Portable full export (default include_assets=True) carries frozen_profiles & features
    # with zero host absolute paths; config-only (include_assets=False) strips them.
    vp_zip = tmp_path / "out.voicepack"
    vp_json = tmp_path / "out.json"
    repo.export_voice_pack("v_frozen_a", vp_zip)
    repo.export_voice_pack("v_frozen_a", vp_json)
    exported_json = json.loads(vp_json.read_text(encoding="utf-8"))
    assert exported_json["tracks"][0]["file_paths"] == []
    assert exported_json["tracks"][0]["original_file_paths"] == []
    assert QWEN_ENGINE_FAMILY in exported_json["frozen_profiles"]
    assert "portable_assets" in exported_json
    with zipfile.ZipFile(vp_zip, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        names = set(zf.namelist())
    assert QWEN_ENGINE_FAMILY in manifest["frozen_profiles"]
    assert f"features/{ref.feature_id}.ovts_voice.npz" in names

    # Config-only export strips frozen_profiles and managed_media
    vp_cfg_zip = tmp_path / "out_cfg.voicepack"
    repo.export_voice_pack("v_frozen_a", vp_cfg_zip, include_assets=False)
    with zipfile.ZipFile(vp_cfg_zip, "r") as zf:
        cfg_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert cfg_manifest["frozen_profiles"] == {}
    assert cfg_manifest["tracks"][0]["managed_media"] == []

    persona = RolePersona(id="p1", name="角色1")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("vault_a")
    preset = CharacterPreset(
        id="pr1",
        name="预设1",
        persona_id=persona.id,
        voice_pack_id="v_frozen_a",
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)
    preset_yaml_cfg = repo.render_preset_yaml(preset.id, include_voice_assets=False)
    assert ref.feature_id not in preset_yaml_cfg
    assert "frozen_profiles: {}" in preset_yaml_cfg
    preset_yaml_full = repo.render_preset_yaml(preset.id, include_voice_assets=True)
    assert ref.feature_id in preset_yaml_full
    assert "portable_voice_assets" in preset_yaml_full

    # Import of config-only JSON strips forged frozen_profiles (no bundled feature blob)
    forged_json = tmp_path / "forged.json"
    forged_json.write_text(
        json.dumps(
            {
                **pack.model_dump(mode="json"),
                "id": "forged_v",
                "name": "伪造导入",
            }
        ),
        encoding="utf-8",
    )
    imported = repo.import_voice_pack(forged_json)
    assert imported.frozen_profiles == {}

    # Deleting one sharing copy retains the other copy's independent bundle & feature;
    # deleting the last copy cleans up runtime projection in voices/_features/.
    assert repo.delete_voice_pack("v_frozen_a") is True
    assert blob.is_file()
    copied_bundle_feat = (
        repo.voice_bundle_dir(copied.id) / "features" / f"{ref.feature_id}.ovts_voice.npz"
    )
    assert copied_bundle_feat.is_file()
    assert repo.delete_voice_pack(copied.id) is True
    assert not blob.exists()
    assert not repo.voice_bundle_dir(copied.id).exists()


def test_update_frozen_profile_stale_guard_and_v1_cache_upgrade(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path)
    wav = _write_dummy_wav(tmp_path / "ref.wav")
    pack = VoicePack(
        id="v_old",
        name="旧文件包",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack)

    # Stale expected_recipe_digest must be rejected
    assert (
        repo.update_voice_pack_frozen_profile(
            "v_old",
            QWEN_ENGINE_FAMILY,
            {"feature_id": "1" * 32},
            expected_recipe_digest="0" * 32,
        )
        is None
    )
    assert repo.get_voice_pack("v_old").frozen_profiles == {}

    # Matching digest upgrades atomically
    digest = compute_recipe_digest(
        [{"path": str(wav), "weight": 1.0, "denoise": False, "ref_text": ""}],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    updated = repo.update_voice_pack_frozen_profile(
        "v_old",
        QWEN_ENGINE_FAMILY,
        {"feature_id": "2" * 32, "recipe_digest": digest},
        expected_recipe_digest=digest,
    )
    assert updated is not None
    assert updated.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"] == "2" * 32

    # Legacy v1 reference denoise cache is ignored (v2 required)
    cache_dir = ref_import.reference_cache_dir(tmp_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_hash = ref_import.file_sha256(wav)
    v1_file = cache_dir / f"{src_hash}_v1.wav"
    ref_import.write_pcm16_mono_wav(v1_file, np.zeros(2400, dtype=np.float32), 24000)
    assert ref_import.find_cached_output(wav, cache_dir) is None
    assert ref_import.CACHE_FORMAT_VERSION == "v2"
    assert "v1" in ref_import.LEGACY_CACHE_FORMAT_VERSIONS


# ---------------------------------------------------------------------------
# 2. UI: VoiceMixerDialog save + Wizard Step 3 Next (preview reuse, cancel, retry, guards)
# ---------------------------------------------------------------------------
def test_preview_dep_detector_excludes_frozen_and_reference_errors() -> None:
    for msg in (
        "参考音频原件缺失且未保存固定声线特征，请重新导入参考音频或更换声线。",
        "已固化的声线特征文件缺失，请重新导入参考音频或更换声线。",
        "已固化的声线特征完整性校验失败（文件可能已损坏），请重新提取。",
        "当前语音模型版本已变化，原有固定声线特征不兼容；请补充参考音频重新固化或切换声线。",
    ):
        assert vp._VoicePreviewWorker._looks_like_missing_runtime_dep(msg) is False
    assert (
        vp._VoicePreviewWorker._looks_like_missing_runtime_dep("No module named 'qwen_tts'")
        is True
    )


def test_mixer_save_reuses_preview_feature_and_no_lora_copy(tmp_path: Path) -> None:
    _qapp()
    repo = AssetRepository(tmp_path)
    _configure_xhigh(repo)
    wav = _write_dummy_wav(tmp_path / "voice.wav")
    client = _FakeQwenFreezeClient()
    engine = _make_stub_qwen_engine(tmp_path, client)

    pack = VoicePack(
        id="v_mix",
        name="混音测试",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    # Run preview first so worker caches the preview feature for this recipe
    preview_res = engine.synthesize("你好测试", voice_profile=pack)
    assert preview_res.engine_name != ENGINE_NAME_FALLBACK

    dlg = vp.VoiceMixerDialog(
        repo,
        initial_pack=pack,
        synthesizer_provider=lambda: engine,
    )
    try:
        dlg._on_save()
        # Triggering duplicate save while running must not spawn a second freeze call
        dlg._on_save()
        if dlg._freeze_progress_dialog is not None:
            assert "lora" not in dlg._freeze_progress_dialog.windowTitle().lower()
            assert "lora" not in dlg._freeze_progress_dialog.stage_label.text().lower()
            assert "lora" not in dlg._freeze_progress_dialog.hint_label.text().lower()
        _wait_until(lambda: dlg.saved_pack is not None)
        assert len(client.freeze_calls) == 1
        assert "复用" in dlg.freeze_status_message
        saved = repo.get_voice_pack("v_mix")
        assert saved is not None
        assert QWEN_ENGINE_FAMILY in saved.frozen_profiles
        fid = saved.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"]
        assert frozen_feature_path(repo.frozen_features_dir(), fid).is_file()

        # Move original file away and restart engine -> still synthesizes via frozen feature
        wav.unlink()
        restarted_engine = _make_stub_qwen_engine(tmp_path, _FakeQwenFreezeClient())
        reloaded_pack = AssetRepository(tmp_path).get_voice_pack("v_mix")
        assert reloaded_pack is not None
        res_after_move = restarted_engine.synthesize("重启测试", voice_profile=reloaded_pack)
        assert res_after_move.engine_name != ENGINE_NAME_FALLBACK
        assert "固定声线" in res_after_move.synthesis_mode_detail
    finally:
        dlg.close()


def test_mixer_save_changed_weight_denoise_and_different_engine_invalidates_reuse(
    tmp_path: Path,
) -> None:
    _qapp()
    repo = AssetRepository(tmp_path)
    _configure_xhigh(repo)
    wav1 = _write_dummy_wav(tmp_path / "a.wav", seed=1)
    wav2 = _write_dummy_wav(tmp_path / "b.wav", seed=2)
    client = _FakeQwenFreezeClient()
    engine = _make_stub_qwen_engine(tmp_path, client)

    pack = VoicePack(
        id="v_recipe",
        name="双轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav1)],
                original_file_paths=[str(wav1)],
                weight=0.5,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav2)],
                original_file_paths=[str(wav2)],
                weight=0.5,
                denoise=False,
            ),
        ],
    )
    # Preview with 50/50
    engine.synthesize("试听", voice_profile=pack)

    # Change weight -> must NOT reuse preview
    dlg = vp.VoiceMixerDialog(repo, initial_pack=pack, synthesizer_provider=lambda: engine)
    try:
        dlg._tracks[0].weight = 80
        dlg._tracks[1].weight = 20
        dlg._on_save()
        _wait_until(lambda: dlg.saved_pack is not None)
        assert "复用" not in dlg.freeze_status_message
    finally:
        dlg.close()

    # Toggling denoise changes recipe digest
    d_off = compute_recipe_digest(
        [{"path": str(wav1), "weight": 1.0, "denoise": False}],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    d_on = compute_recipe_digest(
        [{"path": str(wav1), "weight": 1.0, "denoise": True}],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    assert d_off != d_on

    # Non-matching preview engine (different base_model_id) must NOT match
    other_engine = _make_stub_qwen_engine(
        tmp_path,
        _FakeQwenFreezeClient(base_model_id="stub/other-base"),
        base_model_id="stub/other-base",
    )
    assert vp._is_matching_qwen_freeze_engine(other_engine, repo.load_config().audio) is False


def test_mixer_save_cancel_preserves_old_pack_and_retry_recovers(tmp_path: Path) -> None:
    _qapp()
    repo = AssetRepository(tmp_path)
    _configure_xhigh(repo)
    wav = _write_dummy_wav(tmp_path / "orig.wav")
    old_pack = VoicePack(
        id="v_keep",
        name="旧名字",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(old_pack)

    # 1) Cancel mid-freeze leaves old pack intact on disk
    client = _FakeQwenFreezeClient()
    client.freeze_started_event = threading.Event()
    client.freeze_block_event = threading.Event()
    engine = _make_stub_qwen_engine(tmp_path, client)
    dlg = vp.VoiceMixerDialog(repo, initial_pack=old_pack, synthesizer_provider=lambda: engine)
    try:
        dlg.name_edit.setText("不应覆盖的名字")
        dlg._on_save()
        assert client.freeze_started_event.wait(timeout=3.0)
        dlg._on_freeze_cancel_requested()
        _wait_until(lambda: dlg._freeze_worker is None)
        assert dlg.saved_pack is None
        on_disk = repo.get_voice_pack("v_keep")
        assert on_disk is not None and on_disk.name == "旧名字"
        assert on_disk.frozen_profiles == {}
    finally:
        client.freeze_block_event.set()
        dlg.close()

    # 2) Failure -> Retry succeeds cleanly
    retry_client = _FakeQwenFreezeClient()
    retry_client.fail_next_freeze = "模拟临时错误"
    retry_engine = _make_stub_qwen_engine(tmp_path, retry_client)
    dlg2 = vp.VoiceMixerDialog(
        repo, initial_pack=old_pack, synthesizer_provider=lambda: retry_engine
    )
    try:
        dlg2._on_save()
        _wait_until(
            lambda: dlg2._freeze_progress_dialog is not None
            and dlg2._freeze_progress_dialog._failure_mode
        )
        assert repo.get_voice_pack("v_keep").frozen_profiles == {}
        dlg2._freeze_progress_dialog.retry_btn.click()
        _wait_until(lambda: dlg2.saved_pack is not None)
        assert QWEN_ENGINE_FAMILY in repo.get_voice_pack("v_keep").frozen_profiles
    finally:
        dlg2.close()


def test_wizard_step3_next_freezes_and_handles_missing_corrupt_no_model(tmp_path: Path) -> None:
    _qapp()
    repo = AssetRepository(tmp_path)
    _configure_xhigh(repo)
    wav = _write_dummy_wav(tmp_path / "wiz.wav")
    pack = VoicePack(
        id="v_wiz",
        name="向导声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack)

    client = _FakeQwenFreezeClient()
    engine = _make_stub_qwen_engine(tmp_path, client)
    # Preview first
    engine.synthesize("向导试听", voice_profile=pack)

    wizard = PresetWizardWidget(repo, skip_choice=True)
    wizard.voice_picker.set_synthesizer_provider(lambda: engine)
    try:
        wizard.voice_picker.refresh()
        wizard.voice_picker.select_voice("v_wiz")
        wizard._go_to_step(3)
        wizard._on_next()
        _wait_until(lambda: wizard._current_step == 4)
        reloaded = repo.get_voice_pack("v_wiz")
        assert reloaded is not None and QWEN_ENGINE_FAMILY in reloaded.frozen_profiles

        # Corrupt saved blob payload and remove original file -> step 3 blocks (no silent swap)
        fid = reloaded.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"]
        blob = frozen_feature_path(repo.frozen_features_dir(), fid)
        orig_bytes = bytearray(blob.read_bytes())
        orig_bytes[len(orig_bytes) // 2] ^= 0xFF
        blob.write_bytes(bytes(orig_bytes))
        wav.unlink()
        wizard._go_to_step(3)
        wizard._on_next()
        assert wizard._current_step == 3

        # Restore intact blob, then switch to incompatible model fingerprint -> also blocked
        orig_bytes[len(orig_bytes) // 2] ^= 0xFF
        blob.write_bytes(bytes(orig_bytes))
        _configure_xhigh(repo, base_model_id="stub/other")
        other_engine = _make_stub_qwen_engine(
            tmp_path,
            _FakeQwenFreezeClient(base_model_id="stub/other"),
            base_model_id="stub/other",
        )
        wizard.voice_picker.set_synthesizer_provider(lambda: other_engine)
        wizard._on_next()
        assert wizard._current_step == 3

        # Restore matching config; editing only name in VoiceMixerDialog preserves frozen_profiles
        _configure_xhigh(repo, base_model_id="stub/qwen-base")
        dlg_rename = vp.VoiceMixerDialog(
            repo,
            initial_pack=reloaded,
            synthesizer_provider=lambda: engine,
        )
        try:
            dlg_rename.name_edit.setText("向导声线改名")
            dlg_rename._on_save()
            assert dlg_rename.saved_pack is not None
            assert dlg_rename.saved_pack.name == "向导声线改名"
            assert dlg_rename.saved_pack.frozen_profiles == reloaded.frozen_profiles
        finally:
            dlg_rename.close()
    finally:
        wizard.close()

    # Non-xhigh tier & no-model compatibility: advances immediately without error
    low_repo = AssetRepository(tmp_path / "low_env")
    low_cfg = AppConfig(
        data_dir=str(low_repo.base_dir),
        audio=AudioConfig(tts_tier="low", tts_runtime_dir=str(low_repo.base_dir / "rt")),
    )
    low_repo.save_config(low_cfg)
    low_wav = _write_dummy_wav(tmp_path / "low_env" / "l.wav")
    low_repo.save_voice_pack(
        VoicePack(
            id="v_low",
            name="低档声线",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(low_wav)],
                    original_file_paths=[str(low_wav)],
                    weight=1.0,
                    denoise=False,
                )
            ],
        )
    )
    wiz_low = PresetWizardWidget(low_repo, skip_choice=True)
    try:
        wiz_low.voice_picker.refresh()
        wiz_low.voice_picker.select_voice("v_low")
        wiz_low._go_to_step(3)
        wiz_low._on_next()
        assert wiz_low._current_step == 4
    finally:
        wiz_low.close()

    # No model on xhigh -> skips gracefully without crashing or fabricating frozen_profiles
    nomodel_repo = AssetRepository(tmp_path / "nomodel")
    _configure_xhigh(nomodel_repo, base_model_id="missing/model")
    nm_wav = _write_dummy_wav(tmp_path / "nomodel" / "n.wav")
    nomodel_repo.save_voice_pack(
        VoicePack(
            id="v_nm",
            name="无模型声线",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(nm_wav)],
                    original_file_paths=[str(nm_wav)],
                    weight=1.0,
                    denoise=False,
                )
            ],
        )
    )
    wiz_nm = PresetWizardWidget(nomodel_repo, skip_choice=True)
    try:
        wiz_nm.voice_picker.refresh()
        wiz_nm.voice_picker.select_voice("v_nm")
        wiz_nm._go_to_step(3)
        wiz_nm._on_next()
        assert wiz_nm._current_step == 4
        assert nomodel_repo.get_voice_pack("v_nm").frozen_profiles == {}
    finally:
        wiz_nm.close()


# ---------------------------------------------------------------------------
# 3. Live integration: first sentence soft cap, ack cache, stale cancel, player close
# ---------------------------------------------------------------------------
def test_live_orchestrator_ack_cache_keying_cold_skip_and_first_sentence_cap(
    tmp_path: Path,
) -> None:
    class _StubSynth:
        def __init__(self, *, ready: bool = True, heavy: bool = False) -> None:
            self.ready = ready
            self.calls: list[str] = []
            if heavy:
                self.freeze_voice_feature = lambda *a, **k: {}

        def is_real_model_ready(self, **kwargs: Any) -> bool:
            del kwargs
            return self.ready

        async def synthesize_async(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            del kwargs
            self.calls.append(text)
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v1",
                text=text,
                engine_name="stub",
            )

    class _StubPlayer:
        def __init__(self) -> None:
            self.closed = False

        async def play(self, samples: Any, sample_rate: int, **kwargs: Any) -> bool:
            del samples, sample_rate
            start_cb = kwargs.get("on_playback_start")
            if callable(start_cb):
                start_cb()
            progress_cb = kwargs.get("on_progress")
            if callable(progress_cb):
                progress_cb(1.0)
            return True

        async def stop(self, fade_ms: int = 0) -> None:
            del fade_ms

        async def close(self) -> None:
            self.closed = True

    async def _run() -> None:
        repo = AssetRepository(tmp_path)
        persona = RolePersona(id="p1", name="P1", ack_fillers=["嗯？", "我在听"])
        pack = VoicePack(
            id="v1",
            name="V1",
            frozen_profiles={QWEN_ENGINE_FAMILY: {"feature_id": "a" * 32}},
        )
        repo.save_persona(persona)
        repo.save_voice_pack(pack)
        vault = repo.create_long_term_vault("vt1")
        preset = CharacterPreset(
            id="pr1",
            name="PR1",
            persona_id=persona.id,
            voice_pack_id=pack.id,
            long_term_vault_id=vault.id,
        )
        cfg = AppConfig(
            data_dir=str(tmp_path),
            audio=AudioConfig(tts_tier="xhigh", ack_filler_delay_ms=10),
        )
        synth = _StubSynth(ready=True, heavy=True)
        player = _StubPlayer()
        tts = TTSService(
            synthesizer=synth,  # type: ignore[arg-type]
            player=player,  # type: ignore[arg-type]
            voice_profile=pack,
            tts_tier="xhigh",
            realtime=False,
        )
        prebaked_calls: list[str] = []
        live_speak_calls: list[str] = []
        orig_prebaked = tts.speak_prebaked
        orig_speak = tts.speak

        async def _spy_prebaked(samples: Any, sr: int, **kwargs: Any) -> dict[str, Any]:
            prebaked_calls.append(str(kwargs.get("display_text") or ""))
            return await orig_prebaked(samples, sr, **kwargs)

        async def _spy_speak(text: str, **kwargs: Any) -> dict[str, Any]:
            live_speak_calls.append(text)
            return await orig_speak(text, **kwargs)

        tts.speak_prebaked = _spy_prebaked  # type: ignore[method-assign]
        tts.speak = _spy_speak  # type: ignore[method-assign]

        orch = LiveSessionOrchestrator(
            config=cfg,
            preset=preset,
            persona=persona,
            repo=repo,
            tts_service=tts,
        )
        try:
            # 1. First sentence soft cap <= 12
            state = _TurnSpeechState()
            speaker = _StreamingReplySpeaker(orch, asyncio.Event(), state, soft_cap_chars=40)
            assert speaker._segmenter.first_sentence_soft_cap_chars == 12
            small_speaker = _StreamingReplySpeaker(orch, asyncio.Event(), state, soft_cap_chars=8)
            assert small_speaker._segmenter.first_sentence_soft_cap_chars == 8

            # 2. Cold/heavy cache miss skips uncached ack (doesn't steal body GPU lock)
            await orch._run_ack_filler(0.0, state)
            assert prebaked_calls == []
            assert live_speak_calls == []

            # 3. Idle pre-bake populates cache -> 0ms speak_prebaked on mic turn
            warmed = await orch.warm_ack_fillers()
            assert warmed == 2
            await orch._run_ack_filler(0.0, state)
            assert len(prebaked_calls) == 1
            assert live_speak_calls == []

            # 4. Changing frozen voice ID / pitch invalidates cache lookup (no wrong voice!)
            p_before = orch._ack_cache_prefix()
            tts._pitch_shift = 2.0
            assert orch._ack_cache_prefix() != p_before
            await orch._run_ack_filler(0.0, state)
            assert len(prebaked_calls) == 1  # skipped instead of wrong voice!
            tts._pitch_shift = 0.0
            tts._voice_profile = pack.model_copy(
                update={"frozen_profiles": {QWEN_ENGINE_FAMILY: {"feature_id": "b" * 32}}}
            )
            assert orch._ack_cache_prefix() != p_before

            # 5. Prepared queue makes _tts_is_busy() True
            tts._voice_profile = pack
            tts._prepared_queue.append(object())  # type: ignore[arg-type]
            assert orch._tts_is_busy() is True
            tts._prepared_queue.clear()

            # 6. Stale cancelled ack task never emits
            ev = StreamEvent(
                platform=Platform.MICROPHONE,
                event_type=EventType.SPEECH,
                priority=EventPriority.P0_MIC,
                user_id="u",
                user_name="U",
                content="hi",
            )
            state2 = _TurnSpeechState(cancel_event=asyncio.Event())
            orch._active_cancel_event = state2.cancel_event
            task = orch._start_ack_filler(ev, state2)
            assert task is not None
            orch.cancel_current_turn()
            await asyncio.sleep(0.03)
            assert len(prebaked_calls) == 1
        finally:
            await orch.close()
            await tts.close()
        assert player.closed is True

    asyncio.run(_run())


def test_factory_and_call_paths_propagate_features_dir_when_runtime_separated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openvts_live.tts.factory import create_tts_engine

    data_dir = tmp_path / "custom_data"
    ext_runtime = tmp_path / "elsewhere" / "my_qwen_rt"
    ext_runtime.mkdir(parents=True)
    repo = AssetRepository(data_dir)
    expected_features_dir = repo.frozen_features_dir()
    assert expected_features_dir == data_dir / "voices" / "_features"

    cfg = AppConfig(
        data_dir=str(data_dir),
        audio=AudioConfig(
            tts_tier="xhigh",
            tts_runtime_dir=str(ext_runtime),
            tts_qwen_base_model_id="stub/qwen-base",
            tts_qwen_model_mode="auto",
        ),
    )
    repo.save_config(cfg)

    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")
    engine = create_tts_engine(cfg.audio, features_dir=expected_features_dir)
    assert engine.features_dir == expected_features_dir
    assert engine._resolve_features_dir() == expected_features_dir
    assert engine._resolve_features_dir() != frozen_features_dir(ext_runtime.parent)

    # Preview cache key isolates different features_dir roots
    key_a = vp._build_preview_engine_cache_key(
        audio_config=cfg.audio,
        models_dir=ext_runtime,
        speed_multiplier=1.0,
        features_dir=expected_features_dir,
    )
    key_b = vp._build_preview_engine_cache_key(
        audio_config=cfg.audio,
        models_dir=ext_runtime,
        speed_multiplier=1.0,
        features_dir=tmp_path / "other_data" / "voices" / "_features",
    )
    assert key_a != key_b

    # _is_matching_qwen_freeze_engine rejects engine bound to a different features_dir
    assert (
        vp._is_matching_qwen_freeze_engine(
            engine, cfg.audio, features_dir=expected_features_dir
        )
        is True
    )
    assert (
        vp._is_matching_qwen_freeze_engine(
            engine, cfg.audio, features_dir=tmp_path / "other_data" / "voices" / "_features"
        )
        is False
    )

    # Restart with original wav removed and separated runtime dir -> frozen feature still loads
    wav = _write_dummy_wav(data_dir / "ref.wav")
    real_digest = compute_recipe_digest(
        [{"path": str(wav), "weight": 1.0, "denoise": False, "ref_text": ""}],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    ref, blob = save_frozen_feature_atomic(
        expected_features_dir,
        ref_spk_embedding=np.linspace(0.1, 0.7, 16, dtype=np.float32),
        engine_family=QWEN_ENGINE_FAMILY,
        model_id="stub/qwen-base",
        model_fingerprint=compute_model_fingerprint("stub/qwen-base"),
        recipe_digest=real_digest,
        clone_mode="x_vector_only",
    )
    assert blob.is_file()
    pack = VoicePack(
        id="v_sep",
        name="分离路径声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                original_file_paths=[str(wav)],
                weight=1.0,
                denoise=False,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: ref.to_dict()},
    )
    repo.save_voice_pack(pack)
    wav.unlink()

    restarted_engine = create_tts_engine(cfg.audio, features_dir=expected_features_dir)
    stub_client = _FakeQwenFreezeClient()
    restarted_engine._injected_client = stub_client
    restarted_engine._worker_client = stub_client
    restarted_pack = AssetRepository(data_dir).get_voice_pack("v_sep")
    res = restarted_engine.synthesize("重启复用", voice_profile=restarted_pack)
    assert res.engine_name != ENGINE_NAME_FALLBACK
    assert "固定声线" in res.synthesis_mode_detail

    # Orchestrator switch_tts_tier propagates repo.frozen_features_dir()
    captured: list[Any] = []
    import openvts_live.tts.factory as factory_mod

    orig_create = factory_mod.create_tts_engine

    def _spy_create(audio_cfg: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("features_dir"))
        return orig_create(audio_cfg, **kwargs)

    monkeypatch.setattr(factory_mod, "create_tts_engine", _spy_create)
    persona = RolePersona(id="p_sep", name="PSep")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("vt_sep")
    preset = CharacterPreset(
        id="pr_sep",
        name="PRSep",
        persona_id=persona.id,
        voice_pack_id=pack.id,
        long_term_vault_id=vault.id,
    )
    orch = LiveSessionOrchestrator(config=cfg, preset=preset, persona=persona, repo=repo)
    orch.switch_tts_tier("xhigh")
    assert captured == [expected_features_dir]


def test_tts_service_close_invokes_player_close_once() -> None:
    class _CountingPlayer:
        def __init__(self) -> None:
            self.close_calls = 0

        async def stop(self, fade_ms: int = 0) -> None:
            del fade_ms

        async def close(self) -> None:
            self.close_calls += 1

    class _NoopSynth:
        async def synthesize_async(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            del kwargs
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.0,
                voice_id="v",
                text=text,
                engine_name="stub",
            )

    async def _run() -> None:
        player = _CountingPlayer()
        svc = TTSService(
            synthesizer=_NoopSynth(),  # type: ignore[arg-type]
            player=player,  # type: ignore[arg-type]
            realtime=False,
        )
        await svc.close()
        assert player.close_calls == 1

    asyncio.run(_run())
