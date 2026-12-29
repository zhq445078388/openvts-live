"""End-to-end tests for self-contained portable voice preset bundles (A -> B recovery)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import wave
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
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts import reference_import as ref_import
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.voice_features import (
    QWEN_ENGINE_FAMILY,
    compute_model_fingerprint,
    load_and_verify_frozen_feature,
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


def _write_wav(path: Path, freq: float = 220.0, sr: int = 24000, duration: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm16.tobytes())
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _StubQwenWorker:
    def __init__(self, model_id: str = "stub/qwen-base") -> None:
        self.model_id = model_id
        self.synth_requests: list[dict[str, Any]] = []
        self.freeze_calls = 0

    def close(self) -> None:
        pass

    def cancel_inflight(self) -> None:
        pass

    def soft_cancel_inflight(self, grace_sec: float = 5.0) -> bool:
        del grace_sec
        return True

    def request(self, req: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        if req.get("cmd") == "freeze_voice_feature":
            self.freeze_calls += 1
            model_fp = compute_model_fingerprint(str(req.get("model_id") or self.model_id))
            ref, dest = save_frozen_feature_atomic(
                req["output_dir"],
                ref_spk_embedding=np.linspace(0.15, 0.85, 16, dtype=np.float32),
                engine_family=QWEN_ENGINE_FAMILY,
                model_id=self.model_id,
                model_fingerprint=model_fp,
                recipe_digest=str(req.get("recipe_digest") or ""),
                clone_mode="multitrack_blend",
                track_summary=str(req.get("track_summary") or ""),
            )
            return {
                "ok": True,
                "feature_ref": ref.to_dict(),
                "feature_path": str(dest),
                "reused_preview": False,
                "model_fingerprint": model_fp,
                "recipe_digest": str(req.get("recipe_digest") or ""),
                "clone_mode": "multitrack_blend",
                "elapsed_ms": 1.0,
            }
        self.synth_requests.append(dict(req))
        fp = str(req.get("frozen_feature_path") or "")
        frozen_loaded = False
        if fp:
            load_and_verify_frozen_feature(
                fp,
                expected_model_fingerprint=str(req.get("expected_model_fingerprint") or "") or None,
                expected_engine_family=QWEN_ENGINE_FAMILY,
            )
            frozen_loaded = True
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
            "clone_mode": "multitrack_blend",
            "frozen_loaded": frozen_loaded,
            "cache_hit": frozen_loaded,
            "model_fingerprint": compute_model_fingerprint(self.model_id),
            "backend": "cpu",
            "device": "cpu",
        }


def test_end_to_end_portable_voice_and_preset_A_to_empty_B_with_reedit_and_tiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qapp()
    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")

    # --- Source environment A ---
    ext_dir = tmp_path / "external_secret_recordings"
    raw_wav_1 = _write_wav(ext_dir / "主音色.wav", freq=210.0)
    # Pseudo-WAV container (non-PCM raw bytes with .wav suffix) must keep exact bytes!
    pseudo_wav_2 = ext_dir / "伪WAV_AAC容器.wav"
    pseudo_bytes = b"\x00\x00\x00\x1cftypM4A \x00\x00\x00\x00M4A mp42" + bytes(range(128))
    pseudo_wav_2.write_bytes(pseudo_bytes)
    unrelated_wav = _write_wav(ext_dir / "无关录音.wav", freq=880.0)

    hash_raw_1 = _sha256(raw_wav_1)
    hash_pseudo_2 = _sha256(pseudo_wav_2)

    data_a = tmp_path / "data_A"
    rt_a = tmp_path / "rt_A"
    rt_a.mkdir(parents=True)
    repo_a = AssetRepository(data_a)
    cfg_a = AppConfig(
        data_dir=str(data_a),
        audio=AudioConfig(
            tts_tier="xhigh",
            tts_runtime_dir=str(rt_a),
            tts_qwen_base_model_id="stub/qwen-base",
            tts_qwen_model_mode="auto",
        ),
    )
    repo_a.save_config(cfg_a)

    # Create denoised effective WAVs for both tracks (distinct per-track, never summed!)
    cache_a = ref_import.reference_cache_dir(data_a)
    eff_1 = _write_wav(cache_a / f"{hash_raw_1}_v2.wav", freq=211.0)
    eff_2 = _write_wav(cache_a / f"{hash_pseudo_2}_v2.wav", freq=333.0)
    hash_eff_1 = _sha256(eff_1)
    hash_eff_2 = _sha256(eff_2)
    assert hash_eff_1 != hash_eff_2

    # Confirmed Qwen frozen feature stored initially in runtime _features/
    ref, _blob_a = save_frozen_feature_atomic(
        repo_a.frozen_features_dir(),
        ref_spk_embedding=np.linspace(0.1, 0.9, 16, dtype=np.float32),
        engine_family=QWEN_ENGINE_FAMILY,
        model_id="stub/qwen-base",
        model_fingerprint=compute_model_fingerprint("stub/qwen-base"),
        recipe_digest="deadbeef" * 4,
        clone_mode="multitrack_blend",
        track_summary=f"{raw_wav_1}, {pseudo_wav_2}",
    )

    pack_a = VoicePack(
        id="v_portable",
        name="双轨可携带声线",
        gender=VoiceGender.FEMALE,
        description="A 环境确认的原创双轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(eff_1)],
                original_file_paths=[str(raw_wav_1)],
                weight=0.7,
                reference_text="第一轨参考台词",
                denoise=True,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(eff_2)],
                original_file_paths=[str(pseudo_wav_2)],
                weight=0.3,
                reference_text="第二轨参考台词",
                denoise=True,
            ),
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: ref.to_dict()},
    )
    repo_a.save_voice_pack(pack_a)

    persona_a = RolePersona(id="p_a", name="角色A")
    repo_a.save_persona(persona_a)
    vault_a = repo_a.create_long_term_vault("vault_a")
    preset_a = CharacterPreset(
        id="preset_a",
        name="预设A",
        persona_id=persona_a.id,
        voice_pack_id=pack_a.id,
        long_term_vault_id=vault_a.id,
        pitch_shift=1.0,
        speed=1.05,
    )
    repo_a.save_preset(preset_a)

    # Confirm preset directory is self-contained with originals/, effective/, features/
    bundle_a = repo_a.voice_bundle_dir("v_portable")
    assert (bundle_a / "manifest.json").is_file()
    assert (bundle_a / "originals" / f"{hash_raw_1}.wav").is_file()
    assert (bundle_a / "originals" / f"{hash_pseudo_2}.wav").is_file()
    assert (bundle_a / "effective" / f"{hash_eff_1}.wav").is_file()
    assert (bundle_a / "effective" / f"{hash_eff_2}.wav").is_file()
    assert (bundle_a / "features" / f"{ref.feature_id}.ovts_voice.npz").is_file()

    # Export full .voicepack, .voice.json, and .preset.yaml
    export_dir = tmp_path / "exports"
    vp_zip = export_dir / "voice.voicepack"
    vp_json = export_dir / "voice.voice.json"
    pr_yaml = export_dir / "preset.preset.yaml"
    repo_a.export_voice_pack("v_portable", vp_zip)
    repo_a.export_voice_pack("v_portable", vp_json)
    repo_a.export_preset_yaml("preset_a", pr_yaml)

    # Ensure NO host absolute paths and NO unrelated recordings leaked!
    with zipfile.ZipFile(vp_zip, "r") as zf:
        zip_manifest_text = zf.read("manifest.json").decode("utf-8")
        zip_names = set(zf.namelist())
    assert "external_secret_recordings" not in zip_manifest_text
    assert unrelated_wav.name not in zip_manifest_text
    assert all(unrelated_wav.name not in n for n in zip_names)
    assert f"originals/{hash_raw_1}.wav" in zip_names
    assert f"originals/{hash_pseudo_2}.wav" in zip_names
    assert f"effective/{hash_eff_1}.wav" in zip_names
    assert f"effective/{hash_eff_2}.wav" in zip_names
    assert f"features/{ref.feature_id}.ovts_voice.npz" in zip_names

    pr_yaml_text = pr_yaml.read_text(encoding="utf-8")
    assert "external_secret_recordings" not in pr_yaml_text
    assert unrelated_wav.name not in pr_yaml_text

    # Also verify wiping global _features/ and cache/ in A still recovers from bundle_a!
    shutil.rmtree(ext_dir)
    shutil.rmtree(cache_a)
    shutil.rmtree(repo_a.frozen_features_dir())
    recovered_a = AssetRepository(data_a).get_voice_pack("v_portable")
    assert recovered_a is not None
    assert (repo_a.frozen_features_dir() / f"{ref.feature_id}.ovts_voice.npz").is_file()

    # Destroy ALL of data_A completely before importing into empty data_B!
    shutil.rmtree(data_a)

    # --- Completely empty destination environment B ---
    data_b = tmp_path / "data_B"
    rt_b = tmp_path / "rt_B"
    rt_b.mkdir(parents=True)
    repo_b = AssetRepository(data_b)
    cfg_b = AppConfig(
        data_dir=str(data_b),
        audio=AudioConfig(
            tts_tier="xhigh",
            tts_runtime_dir=str(rt_b),
            tts_qwen_base_model_id="stub/qwen-base",
            tts_qwen_model_mode="auto",
        ),
    )
    repo_b.save_config(cfg_b)

    # 1) Import .voicepack into empty B
    imported = repo_b.import_voice_pack(vp_zip)
    assert imported.name == "双轨可携带声线"
    assert len(imported.tracks) == 2
    assert imported.tracks[0].weight == pytest.approx(0.7, abs=1e-4)
    assert imported.tracks[1].weight == pytest.approx(0.3, abs=1e-4)
    assert imported.tracks[0].reference_text == "第一轨参考台词"
    assert imported.tracks[1].reference_text == "第二轨参考台词"
    assert imported.tracks[0].denoise is True
    assert imported.tracks[1].denoise is True
    assert imported.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"] == ref.feature_id

    # Verify raw original bytes (incl. pseudo-WAV!) are byte-for-byte identical in B
    b_bundle = repo_b.voice_bundle_dir(imported.id)
    assert _sha256(b_bundle / "originals" / f"{hash_raw_1}.wav") == hash_raw_1
    assert (b_bundle / "originals" / f"{hash_pseudo_2}.wav").read_bytes() == pseudo_bytes
    assert _sha256(b_bundle / "effective" / f"{hash_eff_1}.wav") == hash_eff_1
    assert _sha256(b_bundle / "effective" / f"{hash_eff_2}.wav") == hash_eff_2

    # 2) Re-import full .preset.yaml via PresetWizardWidget (must preserve FILES tracks + assets!)
    wizard = PresetWizardWidget(repo_b, skip_choice=True)
    try:
        assert wizard.import_from_file(pr_yaml, review=False) is True
        staged = wizard._staged_import
        assert staged is not None
        staged_vp = staged["voice_pack"]
        assert staged_vp is not None
        assert len(staged_vp.tracks) == 2
        assert all(t.source_type == VoiceTrackSourceType.FILES for t in staged_vp.tracks)
        assert staged_vp.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"] == ref.feature_id
        wizard.preset_name_input.setText("导入预设B")
        wizard._on_save_preset()
        presets_b = repo_b.list_presets()
        assert len(presets_b) == 1
        vp_from_preset = repo_b.get_voice_pack(presets_b[0].voice_pack_id)
        assert vp_from_preset is not None
        pf_bundle = repo_b.voice_bundle_dir(vp_from_preset.id)
        assert _sha256(pf_bundle / "originals" / f"{hash_pseudo_2}.wav") == hash_pseudo_2
    finally:
        wizard.close()

    # 3) Re-editing in B: rename only preserves everything; toggle denoise OFF->ON uses RAW origin
    denoise_inputs: list[list[str]] = []

    def _spy_process(paths, cache_dir, **_kwargs):
        denoise_inputs.append([str(p) for p in paths])
        src = Path(paths[0])
        out = Path(cache_dir) / f"{_sha256(src)}_v2.wav"
        _write_wav(out, freq=215.0)
        return [out]

    monkeypatch.setattr(vp.reference_import_mod, "process_reference_track", _spy_process)
    stub = _StubQwenWorker()
    engine = create_tts_engine(cfg_b.audio, features_dir=repo_b.frozen_features_dir())
    engine._injected_client = stub
    engine._worker_client = stub

    dlg = vp.VoiceMixerDialog(repo_b, initial_pack=imported, synthesizer_provider=lambda: engine)
    try:
        # Must NOT re-denoise on open (reuses bundle effective WAVs!)
        _qapp().processEvents()
        assert denoise_inputs == []
        # Toggle track 0 denoise OFF -> uses raw original bytes
        dlg._on_track_denoise_toggled(dlg._tracks[0].uid, False)
        assert dlg._tracks[0].import_state == "disabled"
        # Toggle track 0 denoise back ON -> must pass RAW original (NOT effective WAV!)
        dlg._on_track_denoise_toggled(dlg._tracks[0].uid, True)
        _wait_until(lambda: len(denoise_inputs) == 1)
        assert "originals" in denoise_inputs[0][0]
        assert "effective" not in denoise_inputs[0][0]
        assert _sha256(Path(denoise_inputs[0][0])) == hash_raw_1
        # Wait for track 0 re-import to settle, then adjust weights 70/30 -> 60/40 and save
        _wait_until(lambda: dlg._tracks[0].import_state == "ready")
        dlg._tracks[0].weight = 60
        dlg._tracks[1].weight = 40
        dlg.name_edit.setText("调整后声线")
        dlg._on_save()
        _wait_until(lambda: dlg.saved_pack is not None)
        assert stub.freeze_calls == 1
        saved_after_edit = repo_b.get_voice_pack(imported.id)
        assert saved_after_edit is not None
        assert saved_after_edit.name == "调整后声线"
        assert saved_after_edit.tracks[0].reference_text == "第一轨参考台词"
    finally:
        dlg.close()

    # 4) Cross-tier switching xhigh -> low -> medium -> high -> xhigh + restart
    for tier in ("low", "medium", "high", "xhigh"):
        cfg_b.audio.tts_tier = tier  # type: ignore[assignment]
        repo_b.save_config(cfg_b)
        loaded = AssetRepository(data_b).get_voice_pack(imported.id)
        assert loaded is not None
        assert loaded.frozen_profiles == saved_after_edit.frozen_profiles
        assert len(loaded.tracks[0].file_paths) == 1
        assert Path(loaded.tracks[0].file_paths[0]).is_file()

    # Restart on xhigh -> reuses confirmed frozen feature with ZERO freeze calls!
    restarted_stub = _StubQwenWorker()
    restarted_engine = create_tts_engine(cfg_b.audio, features_dir=repo_b.frozen_features_dir())
    restarted_engine._injected_client = restarted_stub
    restarted_engine._worker_client = restarted_stub
    res = restarted_engine.synthesize(
        "切档回切重启", voice_profile=AssetRepository(data_b).get_voice_pack(imported.id)
    )
    assert res.engine_name != ENGINE_NAME_FALLBACK
    assert restarted_stub.freeze_calls == 0
    assert restarted_stub.synth_requests[0].get("frozen_feature_path")


def test_legacy_processed_only_low_tier_no_model_and_corrupt_import_guards(
    tmp_path: Path,
) -> None:
    _qapp()
    repo = AssetRepository(tmp_path / "repo")

    # 1. Legacy pack with missing external original -> migrate reports warning, never fakes ok
    missing_src = tmp_path / "gone" / "old.wav"
    old_missing = VoicePack(
        id="v_missing",
        name="缺失旧包",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(missing_src)],
                original_file_paths=[str(missing_src)],
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(old_missing, materialize_bundle=False)
    _p, migrated, warnings = repo.migrate_voice_pack_bundle("v_missing")
    assert migrated is False
    assert warnings and "缺失" in warnings[0]

    # 2. Legacy pack pointing ONLY at cache/reference_denoise/ -> flagged original_missing_legacy
    cache_dir = ref_import.reference_cache_dir(repo.base_dir)
    cached_only = _write_wav(cache_dir / f"{'a' * 64}_v2.wav", freq=260.0)
    legacy_cache_pack = VoicePack(
        id="v_cache_only",
        name="仅缓存旧包",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(cached_only)],
                original_file_paths=[str(cached_only)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(legacy_cache_pack)
    loaded_legacy = repo.get_voice_pack("v_cache_only")
    assert loaded_legacy is not None
    assert loaded_legacy.tracks[0].original_missing_legacy is True
    assert not any(
        e.get("role") == "original" for e in loaded_legacy.tracks[0].managed_media
    )

    # VoiceMixerDialog must refuse recursive denoising when original_missing_legacy is True
    dlg = vp.VoiceMixerDialog(repo, initial_pack=loaded_legacy)
    try:
        uid = dlg._tracks[0].uid
        dlg._on_track_denoise_toggled(uid, True)
        assert "缺少原始录音" in dlg._tracks[0].import_detail
        assert uid not in dlg._import_threads
    finally:
        dlg.close()

    # 3. Low-tier / no-Qwen save still preserves raw original + effective WAV without blocking
    low_wav = _write_wav(tmp_path / "low_ref.wav", freq=180.0)
    low_pack = VoicePack(
        id="v_low_durable",
        name="低档持久声线",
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
    repo.save_voice_pack(low_pack)
    low_hash = _sha256(low_wav)
    low_wav.unlink()
    reloaded_low = repo.get_voice_pack("v_low_durable")
    assert reloaded_low is not None
    assert _sha256(Path(reloaded_low.tracks[0].file_paths[0])) == low_hash
    assert reloaded_low.frozen_profiles == {}

    # 4. Corrupt / traversal / missing-member imports must fail cleanly without touching repo
    existing_ids = {p.id for p in repo.list_voice_packs()}
    bad_zip = tmp_path / "bad_traversal.voicepack"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"id": "evil", "name": "恶意", "tracks": []}),
        )
        zf.writestr("../escape.wav", b"nope")
    with pytest.raises(ValueError):
        repo.import_voice_pack(bad_zip)
    assert {p.id for p in repo.list_voice_packs()} == existing_ids

    tampered_zip = tmp_path / "tampered.voicepack"
    repo.export_voice_pack("v_low_durable", tampered_zip)
    tampered_out = tmp_path / "tampered_modified.voicepack"
    with zipfile.ZipFile(tampered_zip, "r") as zin, zipfile.ZipFile(tampered_out, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.startswith("originals/"):
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            zout.writestr(info, data)
    with pytest.raises(ValueError):
        repo.import_voice_pack(tampered_out)
    assert {p.id for p in repo.list_voice_packs()} == existing_ids

    # 5. Name/ID conflict import creates collision-free ID without overwriting existing pack
    good_zip = tmp_path / "good.voicepack"
    repo.export_voice_pack("v_low_durable", good_zip)
    imported_dup = repo.import_voice_pack(good_zip)
    assert imported_dup.id != "v_low_durable"
    assert repo.get_voice_pack("v_low_durable") is not None
