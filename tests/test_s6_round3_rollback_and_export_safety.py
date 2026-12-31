"""S6 Round-3 dedicated regression tests: dedup-safe rollback & read-only export integrity."""

from __future__ import annotations

import hashlib
import os
import struct
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage import voice_assets as va
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.voice_features import (
    compute_model_fingerprint,
    save_frozen_feature_atomic,
)

QWEN_ENGINE_FAMILY = "qwen3_tts"  # legacy preset test fixture key


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_tree_sha256(root: Path) -> dict[str, str]:
    """Return relative-path -> SHA-256 map for every file under ``root``."""
    if not root.exists():
        return {}
    snap: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in sorted(filenames):
            fp = Path(dirpath) / fname
            rel = fp.relative_to(root).as_posix()
            snap[rel] = _sha256(fp)
    return dict(sorted(snap.items()))


def _write_wav(
    path: Path,
    *,
    duration: float = 0.15,
    sr: int = 24000,
    freq: float = 220.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    pcm16 = np.clip(0.25 * np.sin(2.0 * np.pi * freq * t) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm16.tobytes())
    return path


def _write_sized_wav(path: Path, *, total_bytes: int, fill_byte: int = 0x22) -> Path:
    """Create a real PCM16 24kHz mono WAV of exact ``total_bytes`` (no monkeypatch)."""
    assert total_bytes > 44 and (total_bytes - 44) % 2 == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    data_bytes = total_bytes - 44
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


def _seed_frozen_feature(repo: AssetRepository) -> dict[str, object]:
    ref, _dest = save_frozen_feature_atomic(
        repo.frozen_features_dir(),
        ref_spk_embedding=np.linspace(0.1, 0.9, 16, dtype=np.float32),
        engine_family=QWEN_ENGINE_FAMILY,
        model_id="stub/qwen-base",
        model_fingerprint=compute_model_fingerprint("stub/qwen-base"),
        recipe_digest="ab12" * 8,
        clone_mode="single_ref",
        track_summary="good_0.wav",
    )
    return ref.to_dict()


def test_s6_r3_preexisting_dedup_good0_preserved_on_50m5_and_io_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce S6-R2 rollback data loss and verify zero loss across all reference shapes."""
    data_dir = tmp_path / "data"
    repo = AssetRepository(data_dir)

    good_0 = _write_wav(tmp_path / "ext" / "good_0.wav", freq=220.0)
    eff_0 = _write_wav(tmp_path / "ext" / "eff_0.wav", freq=330.0)
    # Exact same content as good_0 / eff_0 at different external paths
    good_0_copy = tmp_path / "alt_dir" / "good_0_alias.wav"
    good_0_copy.parent.mkdir(parents=True, exist_ok=True)
    good_0_copy.write_bytes(good_0.read_bytes())
    eff_0_copy = tmp_path / "alt_dir" / "eff_0_alias.wav"
    eff_0_copy.write_bytes(eff_0.read_bytes())

    new_small = _write_wav(tmp_path / "ext" / "new_small.wav", freq=440.0)
    new_small_copy = tmp_path / "alt_dir" / "new_small_alias.wav"
    new_small_copy.write_bytes(new_small.read_bytes())
    w50m5 = _write_sized_wav(tmp_path / "ext" / "w50m5.wav", total_bytes=52_953_088, fill_byte=0x22)

    frozen_dict = _seed_frozen_feature(repo)
    initial_pack = VoicePack(
        id="v_existing",
        name="原合法声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(eff_0)],
                original_file_paths=[str(good_0)],
                weight=1.0,
                denoise=True,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: frozen_dict},
    )
    repo.save_voice_pack(initial_pack)

    # Confirm originals/, effective/, features/, manifest.json, and voices/v_existing.json all exist
    bundle_dir = repo.voice_bundle_dir("v_existing")
    assert list((bundle_dir / "originals").iterdir())
    assert list((bundle_dir / "effective").iterdir())
    assert list((bundle_dir / "features").iterdir())
    assert (bundle_dir / "manifest.json").is_file()
    assert (repo.voices_dir / "v_existing.json").is_file()

    snapshot_before = _snapshot_tree_sha256(repo.voices_dir)

    # Case A: Exact S6-R2 repro — [good_0.wav, w50m5.wav] (managed_media=[])
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(
            VoicePack(
                id="v_existing",
                name="超限更新A",
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[str(good_0), str(w50m5)],
                        original_file_paths=[str(good_0), str(w50m5)],
                        weight=1.0,
                        denoise=False,
                    )
                ],
                frozen_profiles={QWEN_ENGINE_FAMILY: frozen_dict},
            )
        )
    assert _snapshot_tree_sha256(repo.voices_dir) == snapshot_before

    # Case B: Same content at different path + genuinely new file + 50.5 MiB
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(
            VoicePack(
                id="v_existing",
                name="超限更新B",
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[str(eff_0_copy), str(new_small), str(w50m5)],
                        original_file_paths=[str(good_0_copy), str(new_small), str(w50m5)],
                        weight=1.0,
                        denoise=True,
                    )
                ],
                frozen_profiles={QWEN_ENGINE_FAMILY: frozen_dict},
            )
        )
    assert _snapshot_tree_sha256(repo.voices_dir) == snapshot_before

    # Case C: Same-track duplicate refs & cross-track refs (pre-existing + new) + 50.5 MiB
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(
            VoicePack(
                id="v_existing",
                name="超限更新C",
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[
                            str(good_0),
                            str(good_0_copy),
                            str(new_small),
                            str(new_small_copy),
                        ],
                        original_file_paths=[
                            str(good_0),
                            str(good_0_copy),
                            str(new_small),
                            str(new_small_copy),
                        ],
                        weight=0.5,
                        denoise=False,
                    ),
                    VoiceTrack(
                        index=1,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[str(good_0_copy), str(new_small_copy), str(w50m5)],
                        original_file_paths=[str(good_0_copy), str(new_small_copy), str(w50m5)],
                        weight=0.5,
                        denoise=False,
                    ),
                ],
                frozen_profiles={QWEN_ENGINE_FAMILY: frozen_dict},
            )
        )
    assert _snapshot_tree_sha256(repo.voices_dir) == snapshot_before

    # Case D: Updating loaded pack (with managed_media intact) by appending 50.5 MiB slot
    loaded_existing = repo.get_voice_pack("v_existing")
    assert loaded_existing is not None
    appended_track = loaded_existing.tracks[0].model_copy(
        update={
            "file_paths": list(loaded_existing.tracks[0].file_paths) + [str(w50m5)],
            "original_file_paths": (
                list(loaded_existing.tracks[0].original_file_paths) + [str(w50m5)]
            ),
        }
    )
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(loaded_existing.model_copy(update={"tracks": [appended_track]}))
    assert _snapshot_tree_sha256(repo.voices_dir) == snapshot_before

    # Case E: Read/write OSError on slot 2 after reusing good_0 & creating new_small
    io_fail_wav = _write_wav(tmp_path / "ext" / "io_fail.wav", freq=550.0)
    real_store = va.store_bundle_media_atomic

    def _fail_on_io_wav(bundle_d: str | Path, src_path: str | Path, **kwargs: object):
        if Path(src_path).name == "io_fail.wav":
            raise OSError("Simulated disk I/O error")
        return real_store(bundle_d, src_path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(va, "store_bundle_media_atomic", _fail_on_io_wav)
    with pytest.raises(ValueError, match="Simulated disk I/O error"):
        repo.save_voice_pack(
            VoicePack(
                id="v_existing",
                name="IO失败更新",
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[str(good_0), str(new_small), str(io_fail_wav)],
                        original_file_paths=[str(good_0), str(new_small), str(io_fail_wav)],
                        weight=1.0,
                        denoise=False,
                    )
                ],
                frozen_profiles={QWEN_ENGINE_FAMILY: frozen_dict},
            )
        )
    monkeypatch.undo()
    assert _snapshot_tree_sha256(repo.voices_dir) == snapshot_before

    # Cold restart: fresh AssetRepository instance still loads & exports cleanly!
    repo_restarted = AssetRepository(data_dir)
    reloaded = repo_restarted.get_voice_pack("v_existing")
    assert reloaded is not None
    assert reloaded.name == "原合法声线"
    assert Path(reloaded.tracks[0].original_file_paths[0]).read_bytes() == good_0.read_bytes()
    assert Path(reloaded.tracks[0].file_paths[0]).read_bytes() == eff_0.read_bytes()
    assert QWEN_ENGINE_FAMILY in reloaded.frozen_profiles

    out_zip = tmp_path / "restarted_ok.voicepack"
    repo_restarted.export_voice_pack("v_existing", out_zip, include_assets=True)
    repo_b = AssetRepository(tmp_path / "clean_b")
    imported_b = repo_b.import_voice_pack(out_zip)
    assert Path(imported_b.tracks[0].original_file_paths[0]).read_bytes() == good_0.read_bytes()
    assert Path(imported_b.tracks[0].file_paths[0]).read_bytes() == eff_0.read_bytes()
    assert QWEN_ENGINE_FAMILY in imported_b.frozen_profiles


def test_s6_r3_brand_new_pack_failure_leaves_zero_residual_files_or_dirs(tmp_path: Path) -> None:
    """When a brand-new pack fails mid-save, no newly created files or empty bundle dirs remain."""
    repo = AssetRepository(tmp_path / "data")
    new_small = _write_wav(tmp_path / "new_small.wav", freq=280.0)
    w50m5 = _write_sized_wav(tmp_path / "w50m5.wav", total_bytes=52_953_088, fill_byte=0x23)

    snap_before = _snapshot_tree_sha256(repo.voices_dir)
    with pytest.raises(ValueError, match="超过上限"):
        repo.save_voice_pack(
            VoicePack(
                id="v_brand_new",
                name="新建失败",
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.FILES,
                        file_paths=[str(new_small), str(w50m5)],
                        original_file_paths=[str(new_small), str(w50m5)],
                        weight=1.0,
                        denoise=False,
                    )
                ],
            )
        )
    assert _snapshot_tree_sha256(repo.voices_dir) == snap_before
    assert not repo.voice_bundle_dir("v_brand_new").exists()
    assert not (repo.voices_dir / "v_brand_new.json").exists()


def test_s6_r3_readonly_export_failures_preserve_bundle_index_and_targets(
    tmp_path: Path,
) -> None:
    """Failed read-only exports (50.5 MiB / 70 MiB) leave bundle, index & targets intact."""
    data_dir = tmp_path / "data"
    repo = AssetRepository(data_dir)
    persona = RolePersona(id="p_exp", name="导出角色")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("vt_exp")

    good_0 = _write_wav(tmp_path / "good_0.wav", freq=220.0)
    new_small = _write_wav(tmp_path / "new_small.wav", freq=350.0)
    w50m5 = _write_sized_wav(tmp_path / "w50m5.wav", total_bytes=52_953_088, fill_byte=0x24)
    w35a = _write_sized_wav(tmp_path / "w35a.wav", total_bytes=35 * 1024 * 1024, fill_byte=0x35)
    w35b = _write_sized_wav(tmp_path / "w35b.wav", total_bytes=35 * 1024 * 1024, fill_byte=0x36)

    # Seed valid bundle on disk first so originals/<sha_good_0>.wav + manifest.json exist
    base_pack = VoicePack(
        id="v_ro_exp",
        name="原导出声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(good_0)],
                original_file_paths=[str(good_0)],
                weight=1.0,
                denoise=False,
            )
        ],
    )
    repo.save_voice_pack(base_pack)
    preset = CharacterPreset(
        id="pr_ro_exp",
        name="导出预设",
        persona_id=persona.id,
        voice_pack_id=base_pack.id,
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)

    sentinel_zip = tmp_path / "old.voicepack"
    sentinel_json = tmp_path / "old.voice.json"
    sentinel_yaml = tmp_path / "old.preset.yaml"
    sentinel_bytes = b"OLD_EXPORT_TARGET_SHA_GUARD"
    for p in (sentinel_zip, sentinel_json, sentinel_yaml):
        p.write_bytes(sentinel_bytes)
    sentinel_sha = _sha256(sentinel_zip)

    # Subcase A: Unmaterialized index referencing [good_0 (dedup), new_small (new), w50m5 (>50 MiB)]
    repo.save_voice_pack(
        VoicePack(
            id="v_ro_exp",
            name="未物化超50M",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(good_0), str(new_small), str(w50m5)],
                    original_file_paths=[str(good_0), str(new_small), str(w50m5)],
                    weight=1.0,
                    denoise=False,
                )
            ],
        ),
        materialize_bundle=False,
    )
    snap_a = _snapshot_tree_sha256(repo.voices_dir)

    with pytest.raises(ValueError, match="超过上限"):
        repo.export_voice_pack("v_ro_exp", sentinel_zip, include_assets=True)
    with pytest.raises(ValueError, match="超过上限"):
        repo.export_voice_pack("v_ro_exp", sentinel_json, include_assets=True)
    with pytest.raises(ValueError, match="超过上限"):
        repo.export_preset_yaml("pr_ro_exp", sentinel_yaml, include_voice_assets=True)

    assert _snapshot_tree_sha256(repo.voices_dir) == snap_a
    for p in (sentinel_zip, sentinel_json, sentinel_yaml):
        assert _sha256(p) == sentinel_sha

    # Subcase B: Unmaterialized index referencing [good_0 (dedup), w35a, w35b] (>64 MiB bundle)
    repo.save_voice_pack(
        VoicePack(
            id="v_ro_exp",
            name="未物化超64M",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(good_0), str(w35a), str(w35b)],
                    original_file_paths=[str(good_0), str(w35a), str(w35b)],
                    weight=1.0,
                    denoise=False,
                )
            ],
        ),
        materialize_bundle=False,
    )
    snap_b = _snapshot_tree_sha256(repo.voices_dir)

    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_voice_pack("v_ro_exp", sentinel_zip, include_assets=True)
    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_voice_pack("v_ro_exp", sentinel_json, include_assets=True)
    with pytest.raises(ValueError, match="总大小超过上限"):
        repo.export_preset_yaml("pr_ro_exp", sentinel_yaml, include_voice_assets=True)

    # Bundle dir MUST NOT retain w35a/w35b AND MUST still contain pre-existing good_0 & manifest!
    assert _snapshot_tree_sha256(repo.voices_dir) == snap_b
    for p in (sentinel_zip, sentinel_json, sentinel_yaml):
        assert _sha256(p) == sentinel_sha


def test_s6_r3_install_portable_voice_assets_rollback_preserves_preexisting_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-install failure rolls back only newly written files, never pre-existing dedup blobs."""
    repo = AssetRepository(tmp_path / "data")
    good_0 = _write_wav(tmp_path / "good_0.wav", freq=220.0)
    new_1 = _write_wav(tmp_path / "new_1.wav", freq=330.0)
    fail_2 = _write_wav(tmp_path / "fail_2.wav", freq=440.0)

    repo.save_voice_pack(
        VoicePack(
            id="v_inst",
            name="已有资产",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(good_0)],
                    original_file_paths=[str(good_0)],
                    weight=1.0,
                    denoise=False,
                )
            ],
        )
    )
    snap_before = _snapshot_tree_sha256(repo.voices_dir)

    b0, s0 = good_0.read_bytes(), _sha256(good_0)
    b1, s1 = new_1.read_bytes(), _sha256(new_1)
    b2, s2 = fail_2.read_bytes(), _sha256(fail_2)
    assets = {
        "media": [
            {
                "rel_path": f"originals/{s0}.wav",
                "role": "original",
                "blob_id": s0,
                "sha256": s0,
                "ext": ".wav",
                "size_bytes": len(b0),
                "bytes": b0,
            },
            {
                "rel_path": f"originals/{s1}.wav",
                "role": "original",
                "blob_id": s1,
                "sha256": s1,
                "ext": ".wav",
                "size_bytes": len(b1),
                "bytes": b1,
            },
            {
                "rel_path": f"originals/{s2}.wav",
                "role": "original",
                "blob_id": s2,
                "sha256": s2,
                "ext": ".wav",
                "size_bytes": len(b2),
                "bytes": b2,
            },
        ],
        "features": [],
    }
    real_store_bytes = va.store_bundle_media_bytes_atomic
    calls = 0

    def _fail_third(bundle_d: str | Path, payload: bytes, **kwargs: object):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("Simulated write error during install")
        return real_store_bytes(bundle_d, payload, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(va, "store_bundle_media_bytes_atomic", _fail_third)
    loaded = repo.get_voice_pack("v_inst")
    assert loaded is not None
    with pytest.raises(OSError, match="Simulated write error during install"):
        repo.install_portable_voice_assets(loaded, assets)

    assert _snapshot_tree_sha256(repo.voices_dir) == snap_before


def test_s6_r3_success_path_dedup_still_works_and_roundtrips(tmp_path: Path) -> None:
    """Normal control: identical audio via different paths / tracks deduplicates cleanly."""
    data_dir = tmp_path / "data"
    repo = AssetRepository(data_dir)
    good_0 = _write_wav(tmp_path / "dir_a" / "good_0.wav", freq=240.0)
    good_0_copy = tmp_path / "dir_b" / "good_0_same_content.wav"
    good_0_copy.parent.mkdir(parents=True, exist_ok=True)
    good_0_copy.write_bytes(good_0.read_bytes())

    pack = VoicePack(
        id="v_dedup_ok",
        name="正常去重声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(good_0), str(good_0_copy)],
                original_file_paths=[str(good_0), str(good_0_copy)],
                weight=0.6,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(good_0_copy)],
                original_file_paths=[str(good_0_copy)],
                weight=0.4,
                denoise=False,
            ),
        ],
    )
    repo.save_voice_pack(pack)
    orig_dir = repo.voice_bundle_dir("v_dedup_ok") / "originals"
    orig_files = list(orig_dir.iterdir())
    assert len(orig_files) == 1
    assert _sha256(orig_files[0]) == _sha256(good_0)

    # Cold restart + full export + import into clean repo B
    repo_restarted = AssetRepository(data_dir)
    out_zip = tmp_path / "dedup_ok.voicepack"
    repo_restarted.export_voice_pack("v_dedup_ok", out_zip, include_assets=True)
    with zipfile.ZipFile(out_zip, "r") as zf:
        orig_members = [n for n in zf.namelist() if n.startswith("originals/")]
        assert len(orig_members) == 1

    repo_b = AssetRepository(tmp_path / "clean_b")
    imported = repo_b.import_voice_pack(out_zip)
    assert len(imported.tracks) == 2
    assert Path(imported.tracks[0].original_file_paths[0]).read_bytes() == good_0.read_bytes()
    assert Path(imported.tracks[1].original_file_paths[0]).read_bytes() == good_0.read_bytes()
