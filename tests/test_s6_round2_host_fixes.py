"""Independent regression tests for S6 Round 2 host fixes (#1, #2, #3)."""

from __future__ import annotations

import json
import os
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
from openvts_live.tts.voice_features import compute_recipe_digest

QWEN_ENGINE_FAMILY = "qwen3_tts"  # legacy preset test fixture key
from openvts_live.ui.widgets import voice_picker as vp


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_wav(path: Path, *, duration: float = 0.15, sr: int = 24000, freq: float = 220.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    pcm16 = np.clip(0.2 * np.sin(2.0 * np.pi * freq * t) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm16.tobytes())
    return path


def _write_sized_wav(path: Path, *, total_bytes: int, fill_byte: int = 0x11) -> Path:
    """Create a real WAV file of exact ``total_bytes`` (unpatched real-size boundary test)."""
    assert total_bytes > 44 and (total_bytes - 44) % 2 == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    data_bytes = total_bytes - 44
    import struct

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        total_bytes - 8,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        24000,
        48000,
        2,
        16,
        b"data",
        data_bytes,
    )
    chunk = bytes([fill_byte]) * (1024 * 1024)
    remaining = data_bytes
    with path.open("wb") as handle:
        handle.write(header)
        while remaining > 0:
            n = min(remaining, len(chunk))
            handle.write(chunk if n == len(chunk) else chunk[:n])
            remaining -= n
    assert path.stat().st_size == total_bytes
    return path


def test_s6_r2_migrate_voice_pack_bundle_contract_and_frozen_guard(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")

    # 1. Missing voice pack returns 3-tuple (None, False, [msg]) — never bare None.
    res_missing = repo.migrate_voice_pack_bundle("does_not_exist")
    assert isinstance(res_missing, tuple) and len(res_missing) == 3
    pack_m, changed_m, warns_m = res_missing
    assert pack_m is None
    assert changed_m is False
    assert warns_m and "找不到声线" in warns_m[0]

    # 2. Existing builtin-only pack returns 3-tuple (pack, False, []).
    builtin_pack = VoicePack(
        id="v_builtin_clean",
        name="纯内置声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(builtin_pack)
    res_builtin = repo.migrate_voice_pack_bundle("v_builtin_clean")
    assert isinstance(res_builtin, tuple) and len(res_builtin) == 3
    pack_b, changed_b, warns_b = res_builtin
    assert pack_b is not None and pack_b.id == "v_builtin_clean"
    assert changed_b is False
    assert warns_b == []

    # 3. update_voice_pack_frozen_profile guards remain intact:
    #    - refuses builtin-only pack
    #    - refuses stale recipe digest on file-track pack
    assert (
        repo.update_voice_pack_frozen_profile(
            "v_builtin_clean",
            QWEN_ENGINE_FAMILY,
            {"feature_id": "a" * 32},
        )
        is None
    )
    assert repo.get_voice_pack("v_builtin_clean").frozen_profiles == {}

    wav = _write_wav(tmp_path / "file.wav")
    file_pack = VoicePack(
        id="v_file_guard",
        name="文件声线",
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
    repo.save_voice_pack(file_pack)
    assert (
        repo.update_voice_pack_frozen_profile(
            "v_file_guard",
            QWEN_ENGINE_FAMILY,
            {"feature_id": "b" * 32},
            expected_recipe_digest="0" * 32,
        )
        is None
    )
    saved_fp = repo.get_voice_pack("v_file_guard")
    assert saved_fp is not None and saved_fp.frozen_profiles == {}
    real_digest = compute_recipe_digest(
        [
            {
                "path": saved_fp.tracks[0].file_paths[0],
                "weight": 1.0,
                "denoise": False,
                "ref_text": "",
            }
        ],
        denoise_version=DENOISE_ALGO_VERSION,
    )
    updated = repo.update_voice_pack_frozen_profile(
        "v_file_guard",
        QWEN_ENGINE_FAMILY,
        {"feature_id": "c" * 32, "recipe_digest": real_digest},
        expected_recipe_digest=real_digest,
    )
    assert updated is not None
    assert updated.frozen_profiles[QWEN_ENGINE_FAMILY]["feature_id"] == "c" * 32


def test_s6_r2_zero_weight_track_does_not_block_preview_or_freeze_and_preserves_on_save(
    tmp_path: Path,
) -> None:
    _qapp()
    repo = AssetRepository(tmp_path / "data")
    valid_wav = _write_wav(tmp_path / "active.wav")
    zero_m4a = tmp_path / "unused_zero.m4a"
    zero_m4a.write_bytes(b"fake_m4a_content")

    dlg = vp.VoiceMixerDialog(repo)
    try:
        t0, t1 = dlg._tracks[0], dlg._tracks[1]
        t0.source_type = VoiceTrackSourceType.FILES
        t0.file_paths = [str(valid_wav)]
        t0.active_paths = [str(valid_wav)]
        t0.import_state = "ready"
        t0.denoise = True
        t0.weight = 100

        t1.source_type = VoiceTrackSourceType.FILES
        t1.file_paths = [str(zero_m4a)]
        t1.active_paths = []
        t1.import_state = "idle"
        t1.denoise = True
        t1.reference_text = "保留的零权重参数"
        t1.weight = 0

        # Zero-weight track must NOT block audition or freeze of valid active track.
        assert dlg._validate_denoise_ready_for_action(action_label="试听") is None
        assert dlg._validate_denoise_ready_for_action(action_label="固化") is None
        # Save still guards unready denoise=True track so no fake effective WAV is written.
        assert dlg._validate_denoise_ready_for_action(action_label="保存") is not None

        # When user explicitly chooses original on the zero-weight track, saving preserves
        # its original file bytes and parameters (weight=0, reference_text, denoise=False).
        t1.denoise = False
        t1.import_state = "disabled"
        dlg.name_edit.setText("含零权重轨")
        dlg._on_save()
        assert dlg.saved_pack is not None
        saved_id = dlg.saved_pack.id
    finally:
        dlg.close()

    reloaded = repo.get_voice_pack(saved_id)
    assert reloaded is not None
    assert len(reloaded.tracks) == 2
    zero_tr = reloaded.tracks[1]
    assert zero_tr.weight == 0.0
    assert zero_tr.denoise is False
    assert zero_tr.reference_text == "保留的零权重参数"
    assert zero_tr.original_file_paths and Path(zero_tr.original_file_paths[0]).is_file()
    assert Path(zero_tr.original_file_paths[0]).read_bytes() == b"fake_m4a_content"


def test_s6_r2_real_50m5_and_70m_save_and_three_format_exports_preserve_targets(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path / "data")
    persona = RolePersona(id="p_big", name="大文件角色")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("vt_big")

    small_wav = _write_wav(tmp_path / "small.wav", duration=0.1)
    wav_50m5 = _write_sized_wav(tmp_path / "big_50m5.wav", total_bytes=52_953_088, fill_byte=0x22)
    wav_35a = _write_sized_wav(
        tmp_path / "big_35a.wav", total_bytes=35 * 1024 * 1024, fill_byte=0x33
    )
    wav_35b = _write_sized_wav(
        tmp_path / "big_35b.wav", total_bytes=35 * 1024 * 1024, fill_byte=0x44
    )

    sentinel_zip = tmp_path / "target.voicepack"
    sentinel_json = tmp_path / "target.voice.json"
    sentinel_yaml = tmp_path / "target.preset.yaml"
    sentinel = b"KEEP_EXISTING_EXPORT_TARGET"
    for p in (sentinel_zip, sentinel_json, sentinel_yaml):
        p.write_bytes(sentinel)

    # 1. Seed a valid small voice pack, then attempt overwriting it with 50.5 MiB + small file.
    base_pack = VoicePack(
        id="v_guard_big",
        name="原有效声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(small_wav)],
                original_file_paths=[str(small_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(base_pack)
    index_path = repo.voices_dir / "v_guard_big.json"
    index_before = index_path.read_bytes()
    orig_dir = repo.voice_bundle_dir("v_guard_big") / "originals"
    orig_files_before = {p.name: p.read_bytes() for p in orig_dir.iterdir()}

    new_small = _write_wav(tmp_path / "new_small.wav", duration=0.12, freq=330.0)
    overwrite_pack = VoicePack(
        id="v_guard_big",
        name="尝试覆盖超限",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(new_small), str(wav_50m5)],
                original_file_paths=[str(new_small), str(wav_50m5)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(overwrite_pack)
    # Original index, original bundle assets, and no leaked new_small orphan file!
    assert index_path.read_bytes() == index_before
    assert {p.name: p.read_bytes() for p in orig_dir.iterdir()} == orig_files_before

    # 2. Unmaterialized 50.5 MiB pack -> all 3 FULL exports MUST raise & keep sentinels intact.
    pack_50m5 = VoicePack(
        id="v_50m5",
        name="超50M单文件",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav_50m5)],
                original_file_paths=[str(wav_50m5)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack_50m5, materialize_bundle=False)
    preset_50m5 = CharacterPreset(
        id="pr_50m5",
        name="超50M预设",
        persona_id=persona.id,
        voice_pack_id=pack_50m5.id,
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset_50m5)

    with pytest.raises(ValueError, match="超过上限"):
        repo.export_voice_pack(pack_50m5.id, sentinel_zip, include_assets=True)
    with pytest.raises(ValueError, match="超过上限"):
        repo.export_voice_pack(pack_50m5.id, sentinel_json, include_assets=True)
    with pytest.raises(ValueError, match="超过上限"):
        repo.export_preset_yaml(preset_50m5.id, sentinel_yaml, include_voice_assets=True)
    assert sentinel_zip.read_bytes() == sentinel
    assert sentinel_json.read_bytes() == sentinel
    assert sentinel_yaml.read_bytes() == sentinel

    # Explicit config-only export succeeds and clearly carries no voice assets.
    cfg_json = tmp_path / "cfg_only.voice.json"
    repo.export_voice_pack(pack_50m5.id, cfg_json, include_assets=False)
    cfg_payload = json.loads(cfg_json.read_text(encoding="utf-8"))
    assert cfg_payload.get("includes_voice_assets") is None
    assert cfg_payload["tracks"][0]["file_paths"] == []

    # 3. Real 35 + 35 = 70 MiB (> 64 MiB bundle limit) -> all 3 FULL exports raise & keep sentinels.
    pack_70m = VoicePack(
        id="v_70m",
        name="双文件70M",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav_35a), str(wav_35b)],
                original_file_paths=[str(wav_35a), str(wav_35b)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(pack_70m)
    preset_70m = CharacterPreset(
        id="pr_70m",
        name="70M预设",
        persona_id=persona.id,
        voice_pack_id=pack_70m.id,
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset_70m)

    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_voice_pack(pack_70m.id, sentinel_zip, include_assets=True)
    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_voice_pack(pack_70m.id, sentinel_json, include_assets=True)
    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_preset_yaml(preset_70m.id, sentinel_yaml, include_voice_assets=True)
    assert sentinel_zip.read_bytes() == sentinel
    assert sentinel_json.read_bytes() == sentinel
    assert sentinel_yaml.read_bytes() == sentinel

    # 4. Empty-asset FILES track (config-only / legacy missing) -> full export refuses cleanly.
    empty_pack = VoicePack(
        id="v_empty_assets",
        name="仅配置缺素材",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                original_file_paths=[],
                weight=1.0,
            )
        ],
    )
    repo.save_voice_pack(empty_pack, materialize_bundle=False)
    with pytest.raises(ValueError, match="缺少可导出的参考音频与固定特征"):
        repo.export_voice_pack(empty_pack.id, sentinel_zip, include_assets=True)
    with pytest.raises(ValueError, match="缺少可导出的参考音频与固定特征"):
        repo.export_voice_pack(empty_pack.id, sentinel_json, include_assets=True)
    assert sentinel_zip.read_bytes() == sentinel
    assert sentinel_json.read_bytes() == sentinel

    # 5. Missing/corrupted managed_media file -> full export refuses & keeps sentinel intact.
    for p in orig_dir.iterdir():
        p.unlink()
    with pytest.raises(ValueError, match="托管音频文件缺失或已损坏"):
        repo.export_voice_pack("v_guard_big", sentinel_zip, include_assets=True)
    assert sentinel_zip.read_bytes() == sentinel

    # 6. Normal control: valid pack exports all 3 formats cleanly.
    ok_pack = VoicePack(
        id="v_ok_export",
        name="正常导出",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(small_wav)],
                original_file_paths=[str(small_wav)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(ok_pack)
    ok_zip = tmp_path / "ok.voicepack"
    repo.export_voice_pack(ok_pack.id, ok_zip, include_assets=True)
    with zipfile.ZipFile(ok_zip, "r") as zf:
        assert any(n.startswith("originals/") for n in zf.namelist())
