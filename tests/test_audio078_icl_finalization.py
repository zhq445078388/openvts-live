"""Regression tests for ICL anchor finalization, bundle isolation, and legacy read-only compat."""

from __future__ import annotations

import io
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_assets import (
    gc_orphan_bundle_files,
    sanitize_icl_anchor_meta,
    validate_archive_member_path,
)
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.tts.voice_features import (
    compute_model_fingerprint,
    save_frozen_feature_atomic,
)


def _make_wav_bytes(freq: float = 220.0, duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _write_wav(
    path: Path, freq: float = 220.0, duration_sec: float = 0.25, sr: int = 24000
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_make_wav_bytes(freq=freq, duration_sec=duration_sec, sr=sr))
    return path





# ---------------------------------------------------------------------------
# 3. Repository preservation, dedup, export/import, migration, & legacy compat
# ---------------------------------------------------------------------------


def test_icl_anchor_preserves_originals_export_import_config_only_and_gc(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path / "data1")
    ref_a = _write_wav(tmp_path / "a.wav", freq=220.0)
    ref_b = _write_wav(tmp_path / "b.wav", freq=330.0)
    old_feat, _ = save_frozen_feature_atomic(
        repo.frozen_features_dir(),
        ref_spk_embedding=np.ones((4,), dtype=np.float32) * 0.5,
        ref_text="",
        model_fingerprint="id:old",
        clone_mode="multitrack_blend",
    )
    pack = VoicePack(
        id="mix_preset",
        name="双轨预设",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_a)],
                weight=0.6,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_b)],
                weight=0.4,
                denoise=False,
            ),
        ],
        frozen_profiles={"qwen3_tts": old_feat.to_dict()},
    )
    repo.save_voice_pack(pack)

    import hashlib

    from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
    from openvts_live.tts.voice_features import compute_recipe_digest

    anchor_wav_bytes = _make_wav_bytes(freq=440.0, duration_sec=0.4)
    anchor_sha = hashlib.sha256(anchor_wav_bytes).hexdigest()
    anchor_recipe = compute_recipe_digest(
        [
            {
                "source_sha256": anchor_sha,
                "weight": 1.0,
                "denoise": False,
                "ref_text": "这是定稿句子。",
            }
        ],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    icl_feat, _ = save_frozen_feature_atomic(
        repo.frozen_features_dir(),
        ref_spk_embedding=np.ones((4,), dtype=np.float32),
        ref_code=np.arange(6, dtype=np.int64).reshape(2, 3),
        ref_text="这是定稿句子。",
        model_fingerprint="id:new",
        recipe_digest=anchor_recipe,
        clone_mode="icl",
    )
    saved = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack("mix_preset"),
        wav_bytes=anchor_wav_bytes,
        ref_text="这是定稿句子。",
        sample_rate=24000,
        duration_sec=0.4,
        feature_ref_dict=icl_feat.to_dict(),
    )
    # Original tracks, weights, and old frozen feature must remain intact!
    assert [t.weight for t in saved.tracks] == [0.6, 0.4]
    assert "qwen3_tts" in saved.frozen_profiles
    assert "icl_anchor_frozen" in saved.frozen_profiles

    # Deduplication: saving identical WAV bytes reuses the exact same blob.
    first_rel = saved.icl_anchor["rel_path"]
    saved_again = repo.save_icl_anchor_to_voice_pack(
        saved,
        wav_bytes=anchor_wav_bytes,
        ref_text="这是定稿句子。",
        sample_rate=24000,
        duration_sec=0.4,
        feature_ref_dict=icl_feat.to_dict(),
    )
    assert saved_again.icl_anchor["rel_path"] == first_rel
    anchor_dir = repo.voice_bundle_dir("mix_preset") / "anchors"
    assert len(list(anchor_dir.glob("*.wav"))) == 1

    # Full portable .voicepack zip export -> import into fresh repo (simulated new machine).
    zip_path = tmp_path / "mix_preset.voicepack"
    repo.export_voice_pack("mix_preset", zip_path, include_assets=True)
    repo2 = AssetRepository(tmp_path / "data2_new_machine")
    imported = repo2.import_voice_pack(zip_path)
    assert imported.icl_anchor is not None
    assert imported.icl_anchor["rel_path"] == first_rel
    assert imported.icl_anchor["ref_text"] == "这是定稿句子。"
    assert "qwen3_tts" in imported.frozen_profiles
    assert "icl_anchor_frozen" in imported.frozen_profiles
    assert repo2.resolve_icl_anchor_path(imported) is not None
    # Verify no host absolute path leaked inside manifest.
    assert "data1" not in json.dumps(imported.icl_anchor, ensure_ascii=False)

    # Full JSON export -> import also works cleanly.
    json_path = tmp_path / "mix_preset.json"
    repo.export_voice_pack("mix_preset", json_path, include_assets=True)
    repo3 = AssetRepository(tmp_path / "data3_json")
    imported_json = repo3.import_voice_pack(json_path)
    assert imported_json.icl_anchor is not None
    assert repo3.resolve_icl_anchor_path(imported_json) is not None

    # Config-only export MUST NOT include audio, voiceprint, or anchor transcript!
    cfg_only_path = tmp_path / "mix_preset_cfg.json"
    repo.export_voice_pack("mix_preset", cfg_only_path, include_assets=False)
    cfg_raw = json.loads(cfg_only_path.read_text(encoding="utf-8"))
    assert cfg_raw.get("icl_anchor") is None
    assert cfg_raw.get("frozen_profiles") == {}
    assert "portable_assets" not in cfg_raw

    # Exiting finalized ICL clears only icl_anchor & qwen3_tts_icl_anchor and GCs anchor blob.
    cleared = repo.clear_icl_anchor_from_voice_pack(saved_again)
    assert cleared.icl_anchor is None
    assert "qwen3_tts_icl_anchor" not in cleared.frozen_profiles
    assert "qwen3_tts" in cleared.frozen_profiles
    assert [t.weight for t in cleared.tracks] == [0.6, 0.4]
    assert list(anchor_dir.glob("*.wav")) == []

    # Invalid/traversal anchor paths are strictly rejected.
    bad_anchor = {"rel_path": "../evil.wav", "ref_text": "x", "sha256": "a" * 64}
    assert sanitize_icl_anchor_meta(bad_anchor) is None
    with pytest.raises(ValueError):
        validate_archive_member_path("anchors/../../escape.wav", expected_prefix="anchors")

    # Legacy VoicePack JSON without icl_anchor stays compatible (no auto-migration).
    legacy = VoicePack.model_validate({"id": "old_pack", "name": "旧预设", "tracks": []})
    assert legacy.icl_anchor is None

    # Orphan GC removes unreferenced files inside anchors/.
    orphan = anchor_dir / ("f" * 64 + ".wav")
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"old")
    gc_orphan_bundle_files(repo.voice_bundle_dir("mix_preset"), [], [])
    assert not orphan.exists()

    # Invalid finalization input must never corrupt original preset.
    before = repo.get_voice_pack("mix_preset")
    with pytest.raises(ValueError):
        repo.save_icl_anchor_to_voice_pack(before, wav_bytes=b"", ref_text="ok")
    assert repo.get_voice_pack("mix_preset") == before


# ---------------------------------------------------------------------------
# 4. UI workflow test (offscreen Qt)
# ---------------------------------------------------------------------------


def test_voice_editor_icl_finalize_invalidate_reopen_and_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(tmp_path / "ui_data")
    ref_wav = _write_wav(tmp_path / "ui_ref.wav", freq=220.0)
    ref_wav2 = _write_wav(tmp_path / "ui_ref2.wav", freq=330.0)
    pack = VoicePack(
        id="ui_voice",
        name="界面测试声音",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=0.5,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav2)],
                weight=0.5,
                denoise=False,
            ),
        ],
    )
    repo.save_voice_pack(pack)
    monkeypatch.setattr(
        "openvts_live.storage.hardware.probe_hardware",
        lambda: {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}},
    )

    dlg = VoiceMixerDialog(
        repo,
        data_dir=tmp_path / "ui_data",
        initial_pack=repo.resolve_voice_pack_references(pack),
        hardware_report={
            "allowed_tiers": ["low", "medium", "high", "xhigh"],
            "tier_restrictions": {},
        },
    )
    try:
        idx_xhigh = dlg.preview_tier_combo.findData("xhigh")
        if idx_xhigh >= 0:
            dlg.preview_tier_combo.setCurrentIndex(idx_xhigh)
            dlg._preview_tier_hint = "xhigh"
            assert dlg.finalize_icl_btn.isEnabled() is False
        idx = dlg.preview_tier_combo.findData("high")
        if idx >= 0:
            dlg.preview_tier_combo.setCurrentIndex(idx)
        assert dlg.finalize_icl_btn.isEnabled() is False
        assert dlg.exit_icl_btn.isVisible() is False

        # Simulate a verified neutral GPT-SoVITS v2ProPlus preview candidate (sole voice designer).
        samples = (0.3 * np.sin(2.0 * np.pi * 220.0 * np.arange(4800) / 24000.0)).astype(
            np.float32
        )
        dlg._preview_tier_hint = "low"
        dlg._preview_icl_candidate = {
            "raw_samples": samples,
            "raw_sample_rate": 24000,
            "ref_text": "你好，今天过得怎么样？",
            "duration_sec": 0.2,
            "stability_mode": "balanced",
            "engine_family": "gpt_sovits_v2proplus",
        }
        dlg._preview_icl_recipe_digest = dlg._current_icl_recipe_digest()
        dlg._refresh_icl_controls()
        assert dlg.finalize_icl_btn.isEnabled() is True

        # Modifying multi-track weight ratio invalidates the candidate immediately!
        dlg._tracks[0].weight = 80
        dlg._tracks[1].weight = 20
        dlg._refresh_icl_controls()
        assert dlg.finalize_icl_btn.isEnabled() is False
        assert dlg.finalize_icl_from_candidate() is None

        # Restore matching digest and finalize cleanly.
        dlg._tracks[0].weight = 50
        dlg._tracks[1].weight = 50
        dlg._preview_icl_candidate = {
            "raw_samples": samples,
            "raw_sample_rate": 24000,
            "ref_text": "你好，今天过得怎么样？",
            "duration_sec": 0.2,
            "stability_mode": "balanced",
            "engine_family": "gpt_sovits_v2proplus",
        }
        dlg._preview_icl_recipe_digest = dlg._current_icl_recipe_digest()
        updated = dlg.finalize_icl_from_candidate()
        assert updated is not None and updated.icl_anchor is not None
        assert dlg.exit_icl_btn.isHidden() is False

        # Simulate reopen: finalized state persists cleanly.
        reopened = VoiceMixerDialog(
            repo,
            data_dir=tmp_path / "ui_data",
            initial_pack=repo.resolve_voice_pack_references(repo.get_voice_pack("ui_voice")),
            hardware_report={
                "allowed_tiers": ["low", "medium", "high", "xhigh"],
                "tier_restrictions": {},
            },
        )
        try:
            assert reopened._icl_anchor is not None
            assert reopened.exit_icl_btn.isHidden() is False
            reopened._on_exit_icl_clicked()
            assert reopened._icl_anchor is None
            assert repo.get_voice_pack("ui_voice").icl_anchor is None
        finally:
            reopened.close()
    finally:
        dlg.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# 5. Stage-3 round-2 targeted regressions (verify/1 #1-#4)
# ---------------------------------------------------------------------------


def test_refinalize_invalidates_stale_icl_feature_and_isolates_sibling_preset(
    tmp_path: Path,
) -> None:
    """verify/1 #1 & #3: re-finalize (same text/new WAV or new text) never reuses stale cache."""
    import hashlib

    from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
    from openvts_live.tts.voice_features import compute_recipe_digest

    repo = AssetRepository(tmp_path / "data")
    ref_wav = _write_wav(tmp_path / "orig.wav", freq=220.0)
    old_xvec, _ = save_frozen_feature_atomic(
        repo.frozen_features_dir(),
        ref_spk_embedding=np.ones((4,), dtype=np.float32) * 0.4,
        ref_text="",
        model_fingerprint="id:old",
        clone_mode="x_vector_only",
    )
    pack_a = VoicePack(
        id="preset_a",
        name="预设A",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=0.7,
                denoise=False,
            )
        ],
        frozen_profiles={"qwen3_tts": old_xvec.to_dict()},
    )
    pack_b = VoicePack(
        id="preset_b",
        name="预设B（共享特征对照）",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
        frozen_profiles={"qwen3_tts": old_xvec.to_dict()},
    )
    repo.save_voice_pack(pack_a)
    repo.save_voice_pack(pack_b)

    wav1 = _make_wav_bytes(freq=330.0, duration_sec=0.3, sr=24000)
    wav1_sha = hashlib.sha256(wav1).hexdigest()
    recipe1 = compute_recipe_digest(
        [{"source_sha256": wav1_sha, "weight": 1.0, "denoise": False, "ref_text": "你好呀。"}],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    model_fp = compute_model_fingerprint("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    feat1, feat1_path = save_frozen_feature_atomic(
        repo.frozen_features_dir(),
        ref_spk_embedding=np.ones((4,), dtype=np.float32),
        ref_code=np.arange(6, dtype=np.int64).reshape(2, 3),
        ref_text="你好呀。",
        model_fingerprint=model_fp,
        recipe_digest=recipe1,
        clone_mode="icl",
    )

    saved1 = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack("preset_a"),
        wav_bytes=wav1,
        ref_text="你好呀。",
        feature_ref_dict=feat1.to_dict(),
    )
    assert "icl_anchor_frozen" in saved1.frozen_profiles
    assert "qwen3_tts" in saved1.frozen_profiles

    # Sibling preset also bound to wav1/feat1 must stay completely untouched.
    saved_b = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack("preset_b"),
        wav_bytes=wav1,
        ref_text="你好呀。",
        feature_ref_dict=feat1.to_dict(),
    )

    engine = Indextts25TTSEngine(
        runtime_dir=tmp_path / "runtime",
        icl_anchor_resolver=repo.resolve_icl_anchor_path,
    )

    # Sanity: saved1 anchor resolves cleanly on IndexTTS 2.5 regardless of legacy engine_family.
    anc1 = engine._resolve_icl_anchor(saved1)
    assert anc1 is not None
    assert anc1[0].read_bytes() == wav1
    assert anc1[1] == "你好呀。"

    # Case 1a: Re-finalize with SAME text + DIFFERENT WAV (UI path: feature_ref_dict=None).
    wav2 = _make_wav_bytes(freq=550.0, duration_sec=0.35, sr=24000)
    saved2 = repo.save_icl_anchor_to_voice_pack(
        saved1,
        wav_bytes=wav2,
        ref_text="你好呀。",
        feature_ref_dict=None,
    )
    assert saved2.icl_anchor["sha256"] != saved1.icl_anchor["sha256"]
    assert "qwen3_tts_icl_anchor" not in saved2.frozen_profiles
    assert "qwen3_tts" in saved2.frozen_profiles
    assert [t.weight for t in saved2.tracks] == [0.7]

    anc2 = engine._resolve_icl_anchor(saved2)
    assert anc2 is not None
    assert anc2[0].read_bytes() == wav2
    assert anc2[1] == "你好呀。"

    # Case 1b: Re-finalize with DIFFERENT text -> old cache dropped & new text persisted.
    saved3 = repo.save_icl_anchor_to_voice_pack(
        saved2,
        wav_bytes=wav2,
        ref_text="明天见呀。",
        feature_ref_dict=feat1.to_dict(),  # mismatched stale feature must be rejected!
    )
    assert "qwen3_tts_icl_anchor" not in saved3.frozen_profiles
    anc3 = engine._resolve_icl_anchor(saved3)
    assert anc3 is not None
    assert anc3[0].read_bytes() == wav2
    assert anc3[1] == "明天见呀。"

    # Case 1c: Legacy frozen_profiles entry does not break anchor resolution.
    poisoned = saved2.model_copy(
        update={
            "frozen_profiles": {
                **saved2.frozen_profiles,
                "qwen3_tts_icl_anchor": feat1.to_dict(),
            }
        }
    )
    anc_p = engine._resolve_icl_anchor(poisoned)
    assert anc_p is not None and anc_p[0].read_bytes() == wav2

    # Reopen preset_a keeps latest saved3; sibling preset_b & shared valid assets stay intact!
    reopened_a = repo.get_voice_pack("preset_a")
    assert reopened_a is not None and reopened_a.icl_anchor["ref_text"] == "明天见呀。"
    reopened_b = repo.get_voice_pack("preset_b")
    assert reopened_b is not None
    assert reopened_b.icl_anchor["sha256"] == saved_b.icl_anchor["sha256"]
    assert repo.resolve_icl_anchor_path(reopened_b) is not None
    assert feat1_path.is_file()

    # Exiting preset_a does not disturb preset_b or original tracks/old feature.
    cleared_a = repo.clear_icl_anchor_from_voice_pack(reopened_a)
    assert cleared_a.icl_anchor is None
    assert "qwen3_tts" in cleared_a.frozen_profiles
    assert repo.resolve_icl_anchor_path(repo.get_voice_pack("preset_b")) is not None


def test_save_icl_anchor_rejects_invalid_and_truncated_wavs_without_damage(
    tmp_path: Path,
) -> None:
    """verify/1 #2: non-WAV/truncated/silent/stereo/8-bit inputs rejected; last anchor safe."""
    from openvts_live.storage.voice_assets import validate_neutral_pcm_wav_bytes

    repo = AssetRepository(tmp_path / "data")
    ref_wav = _write_wav(tmp_path / "orig.wav", freq=220.0)
    pack = VoicePack(
        id="wav_guard",
        name="WAV 校验预设",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack)
    good_wav = _make_wav_bytes(freq=440.0, duration_sec=0.3, sr=24000)
    saved = repo.save_icl_anchor_to_voice_pack(pack, wav_bytes=good_wav, ref_text="正常定稿。")
    persisted_before = repo.get_voice_pack("wav_guard")

    # Build stereo WAV, 8-bit WAV, and all-zero silent WAV.
    buf_stereo = io.BytesIO()
    with wave.open(buf_stereo, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(400, dtype="<i2").tobytes())

    buf_8bit = io.BytesIO()
    with wave.open(buf_8bit, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(24000)
        wf.writeframes(bytes([128] * 200))

    buf_silent = io.BytesIO()
    with wave.open(buf_silent, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(2400, dtype="<i2").tobytes())

    for bad in (
        b"NOT_A_VALID_WAV_AT_ALL",
        good_wav[:44],
        good_wav[:120],
        buf_stereo.getvalue(),
        buf_8bit.getvalue(),
        buf_silent.getvalue(),
    ):
        with pytest.raises(ValueError):
            validate_neutral_pcm_wav_bytes(bad)
        with pytest.raises(ValueError):
            repo.save_icl_anchor_to_voice_pack(saved, wav_bytes=bad, ref_text="坏音频")

    # Last valid finalized preset & anchor WAV must remain byte-for-byte unchanged!
    after = repo.get_voice_pack("wav_guard")
    assert after == persisted_before
    assert repo.resolve_icl_anchor_path(after).read_bytes() == good_wav


def test_non_strict_migrate_warns_on_missing_or_corrupt_icl_anchor(tmp_path: Path) -> None:
    """verify/1 #4: migrate_voice_pack_bundle must warn clearly instead of losing anchor."""
    repo = AssetRepository(tmp_path / "data")
    ref_wav = _write_wav(tmp_path / "orig.wav", freq=220.0)
    pack = VoicePack(
        id="mig_guard",
        name="迁移告警预设",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack)
    good_wav = _make_wav_bytes(freq=440.0, duration_sec=0.3, sr=24000)
    saved = repo.save_icl_anchor_to_voice_pack(pack, wav_bytes=good_wav, ref_text="迁移测试。")
    anchor_path = repo.resolve_icl_anchor_path(saved)
    assert anchor_path is not None and anchor_path.is_file()

    # Corrupt anchor WAV -> non-strict migrate must warn clearly.
    anchor_path.write_bytes(b"tampered")
    _migrated, _changed, warns_corrupt = repo.migrate_voice_pack_bundle("mig_guard")
    assert any("定稿 ICL 音频完整性校验失败" in w for w in warns_corrupt)

    # Strict save must reject tampered anchor WAV.
    with pytest.raises(ValueError):
        repo.save_voice_pack(saved)

    # Delete anchor WAV -> non-strict migrate must warn clearly.
    anchor_path.unlink()
    _migrated2, _changed2, warns_missing = repo.migrate_voice_pack_bundle("mig_guard")
    assert any("定稿 ICL 音频缺失" in w for w in warns_missing)
