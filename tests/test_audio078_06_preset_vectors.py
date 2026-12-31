"""Tests for multi-tier dry-stem persistence, target vocal register & engine-isolated vectors."""

from __future__ import annotations

import io
import json
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_assets import file_sha256, store_bundle_media_bytes_atomic
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_COSYVOICE3_PROMPT,
    ENGINE_SPACE_OPENVOICE_V2,
    build_stem_recipe_snapshot,
    compute_preset_recipe_digest,
    gc_orphan_vector_files,
    resolve_compatible_engine_vector,
    store_engine_vector_atomic,
    validate_vector_payload_bytes,
)


def _make_pcm16_wav_bytes(freq: float = 440.0, dur_sec: float = 0.25, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    pcm = (np.sin(2.0 * np.pi * freq * t) * 0.2 * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_npz_bytes(vec: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, emb=vec.astype(np.float32))
    return buf.getvalue()


def _make_gguf_stub_bytes(tag: bytes = b"TEST_PROMPT") -> bytes:
    return b"GGUF" + b"\x03\x00\x00\x00" + tag + b"\x00" * 32


def _seed_multitrack_pack(
    repo: AssetRepository,
    *,
    voice_id: str = "voice_multi",
    target_vocal_register: str | None = "high",
    weights: tuple[float, float, float] = (0.7, 0.3, 0.0),
) -> VoicePack:
    """Create a pack with 2 tracks + duplicate source + zero-weight track + effective stems."""
    bundle_dir = repo.voice_bundle_dir(voice_id)
    wav_a = _make_pcm16_wav_bytes(330.0)
    wav_b = _make_pcm16_wav_bytes(520.0)

    e_a_orig, p_a_orig = store_bundle_media_bytes_atomic(
        bundle_dir, wav_a, role="original", ext=".wav", source_name="stem_a.wav", slot_index=0
    )
    e_a_eff, p_a_eff = store_bundle_media_bytes_atomic(
        bundle_dir,
        wav_a,
        role="effective",
        ext=".wav",
        source_name="stem_a.wav",
        denoise_applied=True,
        source_sha256=e_a_orig["sha256"],
        slot_index=0,
    )
    # Duplicate stem A in slot 1 of track 0 to verify duplicate retention & ordering.
    e_a_orig_dup, _ = store_bundle_media_bytes_atomic(
        bundle_dir, wav_a, role="original", ext=".wav", source_name="stem_a_dup.wav", slot_index=1
    )
    e_a_eff_dup, _ = store_bundle_media_bytes_atomic(
        bundle_dir,
        wav_a,
        role="effective",
        ext=".wav",
        source_name="stem_a_dup.wav",
        denoise_applied=True,
        source_sha256=e_a_orig_dup["sha256"],
        slot_index=1,
    )
    e_b_orig, p_b_orig = store_bundle_media_bytes_atomic(
        bundle_dir, wav_b, role="original", ext=".wav", source_name="stem_b.wav", slot_index=0
    )
    e_b_eff, p_b_eff = store_bundle_media_bytes_atomic(
        bundle_dir,
        wav_b,
        role="effective",
        ext=".wav",
        source_name="stem_b.wav",
        denoise_applied=True,
        source_sha256=e_b_orig["sha256"],
        slot_index=0,
    )

    pack = VoicePack(
        id=voice_id,
        name="多轨测试声线",
        gender=VoiceGender.FEMALE,
        target_vocal_register=target_vocal_register,  # type: ignore[arg-type]
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(p_a_eff), str(p_a_eff)],
                original_file_paths=[str(p_a_orig), str(p_a_orig)],
                weight=weights[0],
                denoise=True,
                managed_media=[e_a_orig, e_a_eff, e_a_orig_dup, e_a_eff_dup],
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(p_b_eff)],
                original_file_paths=[str(p_b_orig)],
                weight=weights[1],
                denoise=True,
                managed_media=[e_b_orig, e_b_eff],
            ),
            VoiceTrack(
                index=2,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_female_1",
                weight=weights[2],  # explicit zero weight MUST persist!
            ),
        ],
    )
    repo.save_voice_pack(pack)
    return repo.get_voice_pack(voice_id) or pack


def test_legacy_pack_loads_losslessly_and_register_is_independent(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    legacy_raw = {
        "id": "voice_legacy",
        "name": "旧版声线",
        "gender": "male",
        "tracks": [
            {"index": 0, "source_type": "builtin", "voice_id": "zh_male_1", "weight": 1.0}
        ],
    }
    legacy_path = repo.voices_dir / "voice_legacy.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps(legacy_raw, ensure_ascii=False), encoding="utf-8")

    loaded = repo.get_voice_pack("voice_legacy")
    assert loaded is not None
    assert loaded.gender == VoiceGender.MALE
    assert loaded.target_vocal_register is None
    assert loaded.engine_vector_profiles == {}

    # Register is strictly independent from gender and CharacterPreset.pitch_shift.
    with_reg = loaded.model_copy(update={"target_vocal_register": "low"})
    repo.save_voice_pack(with_reg)
    reloaded = repo.get_voice_pack("voice_legacy")
    assert reloaded is not None
    assert reloaded.gender == VoiceGender.MALE
    assert reloaded.target_vocal_register == "low"

    snap = build_stem_recipe_snapshot(reloaded)
    assert snap["target_vocal_register"] == "low"
    assert snap["gender"] == "male"


def test_placeholder_and_cross_space_vectors_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_vector_payload_bytes(ENGINE_SPACE_OPENVOICE_V2, b"")
    with pytest.raises(ValueError):
        validate_vector_payload_bytes(ENGINE_SPACE_COSYVOICE3_PROMPT, b"NOT_GGUF_PAYLOAD")
    with pytest.raises(ValueError):
        validate_vector_payload_bytes("legacy_unknown_space", _make_gguf_stub_bytes())

    repo = AssetRepository(tmp_path / "data")
    pack = _seed_multitrack_pack(repo)
    digest = compute_preset_recipe_digest(pack, preprocess_version="v2")
    cv3_meta, cv3_path = store_engine_vector_atomic(
        repo.voice_bundle_dir(pack.id),
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        payload=_make_gguf_stub_bytes(b"CV3_ONLY"),
        model_version="cosyvoice3-2512@v0.2.1",
        preprocess_version="v2",
        recipe_digest=digest,
        target_vocal_register=pack.target_vocal_register,
    )
    assert cv3_path.is_file()
    # Poison a pack by putting CV3 metadata under openvoice_v2 key -> MUST be rejected!
    poisoned = pack.model_copy(
        update={
            "engine_vector_profiles": {
                ENGINE_SPACE_OPENVOICE_V2: dict(cv3_meta),
            }
        }
    )
    hit, reason = resolve_compatible_engine_vector(
        repo.voice_bundle_dir(pack.id),
        poisoned,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="cosyvoice3-2512@v0.2.1",
        preprocess_version="v2",
    )
    assert hit is None
    assert reason == "wrong_space"

    # Unknown/legacy space lookup fails safely and GC never deletes legacy space folders.
    legacy_dir = repo.voice_bundle_dir(pack.id) / "vectors" / "legacy_space"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = legacy_dir / "old_user_blob.bin"
    legacy_file.write_bytes(b"LEGACY_KEEP")
    gc_orphan_vector_files(repo.voice_bundle_dir(pack.id), [cv3_meta["artifact_rel_path"]])
    assert legacy_file.is_file()
    hit_unk, reason_unk = resolve_compatible_engine_vector(
        repo.voice_bundle_dir(pack.id),
        pack,
        engine_space="legacy_space",
        model_version="v1",
        preprocess_version="v2",
    )
    assert hit_unk is None and reason_unk == "unknown_space"

    # Placeholder flag is strictly rejected.
    ph_meta = {**cv3_meta, "is_placeholder": True}
    ph_pack = pack.model_copy(
        update={"engine_vector_profiles": {ENGINE_SPACE_COSYVOICE3_PROMPT: ph_meta}}
    )
    hit2, reason2 = resolve_compatible_engine_vector(
        repo.voice_bundle_dir(pack.id),
        ph_pack,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
        preprocess_version="v2",
    )
    assert hit2 is None
    assert reason2 == "placeholder_rejected"


def test_tier_hot_switch_invalidation_rebuild_and_isolation(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    pack = _seed_multitrack_pack(repo, weights=(0.6, 0.4, 0.0), target_vocal_register="high")

    ov2_builds = 0
    cv3_builds = 0

    def _build_ov2(stems: list[dict[str, Any]], vp: VoicePack) -> bytes:
        nonlocal ov2_builds
        ov2_builds += 1
        # Duplicate stems preserved (2 from track 0 + 1 from track 1 = 3).
        assert len(stems) == 3
        assert vp.tracks[2].weight == 0.0
        return _make_npz_bytes(np.array([0.1, 0.2, float(ov2_builds)]))

    def _build_cv3(stems: list[dict[str, Any]], vp: VoicePack) -> bytes:
        nonlocal cv3_builds
        cv3_builds += 1
        assert len(stems) == 3
        _ = vp
        return _make_gguf_stub_bytes(f"CV3_{cv3_builds}".encode())

    # Standard (no vector) -> Medium (build OV2) -> High (build CV3) -> Standard -> High (HIT!)
    r_med1 = repo.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2",
        builder=_build_ov2,
    )
    assert r_med1["status"] == "rebuilt" and ov2_builds == 1

    r_high1 = repo.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
        builder=_build_cv3,
    )
    assert r_high1["status"] == "rebuilt" and cv3_builds == 1

    # Returning to Medium & High hits persisted caches (ZERO rebuilds, NO cross-overwrite).
    r_med2 = repo.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2",
        builder=_build_ov2,
    )
    r_high2 = repo.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
        builder=_build_cv3,
    )
    assert r_med2["status"] == "hit" and ov2_builds == 1
    assert r_high2["status"] == "hit" and cv3_builds == 1

    # Missing env / unknown space returns explicit missing_env warning, never uses CV3 prompt!
    r_miss_env = repo.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space="unsupported_legacy_space",
        model_version="v1",
        builder=None,
    )
    assert r_miss_env["status"] == "missing_env"
    assert r_miss_env["path"] is None

    # Restart (fresh repo instance) still hits BOTH caches.
    repo2 = AssetRepository(tmp_path / "data")
    assert repo2.resolve_engine_vector(
        pack.id, engine_space=ENGINE_SPACE_OPENVOICE_V2, model_version="openvoice-v2"
    )[1] == "hit"
    assert repo2.resolve_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
    )[1] == "hit"

    # Changing target_vocal_register invalidates cache cleanly.
    cur = repo2.get_voice_pack(pack.id)
    assert cur is not None
    repo2.save_voice_pack(cur.model_copy(update={"target_vocal_register": "mid"}))
    assert repo2.resolve_engine_vector(
        pack.id, engine_space=ENGINE_SPACE_OPENVOICE_V2, model_version="openvoice-v2"
    )[1] == "register_mismatch"
    assert repo2.resolve_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
    )[1] == "register_mismatch"

    # Rebuild OV2 only -> CV3 remains stale until rebuilt on next high switch (no cross-overwrite).
    r_med3 = repo2.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2",
        builder=_build_ov2,
    )
    assert r_med3["status"] == "rebuilt" and ov2_builds == 2
    assert repo2.resolve_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
    )[1] == "register_mismatch"

    # Changing zero-weight track slider invalidates recipe digest too!
    cur2 = repo2.get_voice_pack(pack.id)
    assert cur2 is not None
    t2 = cur2.tracks[2].model_copy(update={"weight": 0.25})
    repo2.save_voice_pack(cur2.model_copy(update={"tracks": [cur2.tracks[0], cur2.tracks[1], t2]}))
    assert repo2.resolve_engine_vector(
        pack.id, engine_space=ENGINE_SPACE_OPENVOICE_V2, model_version="openvoice-v2"
    )[1] == "recipe_mismatch"

    # Failed builder leaves prior pack & other vectors completely untouched.
    def _boom_builder(_stems: Any, _vp: Any) -> bytes:
        raise RuntimeError("boom")

    r_err = repo2.resolve_or_rebuild_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2",
        builder=_boom_builder,
    )
    assert r_err["status"] == "error"
    assert ENGINE_SPACE_COSYVOICE3_PROMPT in (
        repo2.get_voice_pack(pack.id).engine_vector_profiles  # type: ignore[union-attr]
    )


def test_finalized_anchor_conflict_and_missing_stems_guard(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    pack = _seed_multitrack_pack(repo)
    anchor_wav = _make_pcm16_wav_bytes(660.0)
    anchored = repo.save_icl_anchor_to_voice_pack(
        pack, wav_bytes=anchor_wav, ref_text="已定稿参考文案。"
    )
    r_conflict = repo.resolve_or_rebuild_engine_vector(
        anchored.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        model_version="cosyvoice3-2512@v0.2.1",
        require_exit_finalized_anchor=True,
    )
    assert r_conflict["status"] == "finalized_anchor_conflict"
    assert "退出定稿" in r_conflict["warning"]

    # Deleting both effective & original dry stems yields explicit missing_stems warning.
    cleared = repo.clear_icl_anchor_from_voice_pack(anchored)
    bdir = repo.voice_bundle_dir(cleared.id)
    for sub in ("effective", "originals"):
        for f in (bdir / sub).glob("*"):
            f.unlink()
    r_miss = repo.resolve_or_rebuild_engine_vector(
        cleared.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2",
        builder=lambda _s, _v: _make_npz_bytes(np.array([1.0, 2.0])),
    )
    assert r_miss["status"] == "missing_stems"
    assert "干声" in r_miss["warning"]


def test_three_format_full_and_config_only_export_import_to_empty_dir(tmp_path: Path) -> None:
    repo_src = AssetRepository(tmp_path / "src_data")
    pack = _seed_multitrack_pack(repo_src, weights=(0.8, 0.2, 0.0), target_vocal_register="low")
    # Save BOTH OV2 and CV3 vectors + approved anchor WAV.
    repo_src.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        payload=_make_npz_bytes(np.array([0.5, -0.5, 0.25])),
        model_version="openvoice-v2",
    )
    repo_src.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        payload=_make_gguf_stub_bytes(b"CV3_EXPORT"),
        model_version="cosyvoice3-2512@v0.2.1",
    )
    cur = repo_src.get_voice_pack(pack.id)
    assert cur is not None
    repo_src.save_icl_anchor_to_voice_pack(
        cur, wav_bytes=_make_pcm16_wav_bytes(392.0), ref_text="导出测试锚点。"
    )
    persona = RolePersona(id="p_exp", name="导出角色")
    repo_src.save_persona(persona)
    vault = repo_src.create_long_term_vault("vault_exp")
    preset = CharacterPreset(
        id="pre_exp",
        name="导出预设",
        persona_id=persona.id,
        voice_pack_id=pack.id,
        long_term_vault_id=vault.id,
        pitch_shift=1.5,
    )
    repo_src.save_preset(preset)

    out = tmp_path / "exports"
    vp_zip = repo_src.export_voice_pack(pack.id, out / "full.voicepack", include_assets=True)
    vp_json = repo_src.export_voice_pack(pack.id, out / "full.voice.json", include_assets=True)
    vp_yaml = repo_src.export_preset_yaml(
        preset.id, out / "full.preset.yaml", include_voice_assets=True
    )

    # Full zip contains BOTH vectors + stems + anchor.
    with zipfile.ZipFile(vp_zip, "r") as zf:
        names = set(zf.namelist())
        assert any(n.startswith("vectors/openvoice_v2/") for n in names)
        assert any(n.startswith("vectors/cosyvoice3_prompt/") for n in names)
        assert any(n.startswith("effective/") for n in names)
        assert any(n.startswith("anchors/") for n in names)

    # Import all 3 full bundles into a COMPLETELY EMPTY repo -> both vectors hit immediately!
    repo_dst = AssetRepository(tmp_path / "dst_data")
    imp_zip = repo_dst.import_voice_pack(vp_zip)
    imp_json = repo_dst.import_voice_pack(vp_json)
    parsed_yaml = repo_dst.parse_preset_bundle(vp_yaml)
    yaml_pack = VoicePack.model_validate(parsed_yaml["voice_pack"])
    yaml_pack = yaml_pack.model_copy(update={"id": "voice_yaml_imp"})
    yaml_pack = repo_dst.install_portable_voice_assets(
        yaml_pack, parsed_yaml["portable_voice_assets"]
    )
    repo_dst.save_voice_pack(yaml_pack)

    for p in (imp_zip, imp_json, repo_dst.get_voice_pack(yaml_pack.id)):
        assert p is not None
        assert p.target_vocal_register == "low"
        assert p.tracks[2].weight == 0.0
        assert p.icl_anchor is not None and p.icl_anchor["ref_text"] == "导出测试锚点。"
        assert repo_dst.resolve_engine_vector(
            p.id, engine_space=ENGINE_SPACE_OPENVOICE_V2, model_version="openvoice-v2"
        )[1] == "hit"
        assert repo_dst.resolve_engine_vector(
            p.id,
            engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
            model_version="cosyvoice3-2512@v0.2.1",
        )[1] == "hit"

    # Config-only exports MUST leak ZERO recordings, vectors, anchors, or local paths!
    cfg_zip = repo_src.export_voice_pack(pack.id, out / "cfg.voicepack", include_assets=False)
    cfg_json = repo_src.export_voice_pack(pack.id, out / "cfg.voice.json", include_assets=False)
    cfg_yaml = repo_src.export_preset_yaml(
        preset.id, out / "cfg.preset.yaml", include_voice_assets=False
    )

    with zipfile.ZipFile(cfg_zip, "r") as zf:
        assert zf.namelist() == ["manifest.json"]
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["engine_vector_profiles"] == {}
        assert manifest["frozen_profiles"] == {}
        assert manifest["icl_anchor"] is None
        assert manifest["target_vocal_register"] == "low"
        assert manifest["tracks"][2]["weight"] == 0.0
        assert manifest["tracks"][0]["file_paths"] == []
        assert manifest["tracks"][0]["managed_media"] == []

    cj_text = cfg_json.read_text(encoding="utf-8")
    assert "vectors/" not in cj_text and "portable_assets" not in cj_text
    assert str(tmp_path) not in cj_text

    cy_data = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    assert "portable_voice_assets" not in cy_data
    assert cy_data["voice_pack"]["engine_vector_profiles"] == {}
    assert cy_data["voice_pack"]["target_vocal_register"] == "low"
    assert cy_data["voice_pack"]["tracks"][2]["weight"] == 0.0
    assert str(tmp_path) not in cfg_yaml.read_text(encoding="utf-8")
    _ = file_sha256


def test_cosyvoice3_host_hooks_persist_hit_rebuild_and_stale_guard(tmp_path: Path) -> None:
    import httpx

    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.denoise import DENOISE_ALGO_VERSION

    repo = AssetRepository(tmp_path / "data")
    pack = _seed_multitrack_pack(repo, weights=(0.6, 0.4, 0.0), target_vocal_register="high")
    # Pre-seed an OpenVoice V2 vector to confirm CV3 host wiring never overwrites it.
    repo.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        payload=_make_npz_bytes(np.array([0.3, 0.7])),
        model_version="openvoice-v2",
        preprocess_version=DENOISE_ALGO_VERSION,
    )

    bridge_calls = 0
    extract_calls = 0
    gguf_loads = 0

    class _CountingBridge:
        backend_name = "openvoice-v2-melo"

        def generate_neutral_reference(
            self,
            text: str,
            *,
            out_wav: Path,
            out_meta: Path,
            fingerprint: str = "",
            **_kw: Any,
        ) -> Path:
            nonlocal bridge_calls
            bridge_calls += 1
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(_make_pcm16_wav_bytes(440.0))
            out_meta.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
            return out_wav

    class _FakeNativeWorker:
        def __init__(self) -> None:
            self._q: list[tuple[dict[str, Any], bytes]] = []
            self.alive = True
            self.proc = None

        def is_alive(self) -> bool:
            return self.alive

        def send(self, hdr: dict[str, Any], _payload: bytes = b"") -> None:
            nonlocal extract_calls, gguf_loads
            if hdr.get("cmd") == "synth":
                req_id = hdr.get("req_id", "")
                saved = ""
                if hdr.get("prompt_gguf"):
                    gguf_loads += 1
                    hit = True
                else:
                    extract_calls += 1
                    hit = False
                    saved = str(hdr.get("save_prompt_gguf") or "")
                    if saved:
                        Path(saved).write_bytes(_make_gguf_stub_bytes(f"VEC_{extract_calls}".encode()))
                pcm = np.full(1200, 0.05, dtype="<f4").tobytes()
                self._q.append(({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm))
                self._q.append(
                    (
                        {
                            "type": "done",
                            "req_id": req_id,
                            "ok": True,
                            "cancelled": False,
                            "prompt_cache_hit": hit,
                            "saved_prompt_gguf": saved,
                        },
                        b"",
                    )
                )

        def send_cancel(self, _req_id: str) -> None:
            pass

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            return self._q.pop(0) if self._q else None

        def stderr_tail(self) -> str:
            return ""

        def close(self, **_kw: Any) -> None:
            self.alive = False

    def _new_eng() -> CosyVoice3TTSEngine:
        res_hook, save_hook = repo.make_engine_vector_hooks(ENGINE_SPACE_COSYVOICE3_PROMPT)
        return CosyVoice3TTSEngine(
            runtime_dir=tmp_path / "rt",
            native_worker_factory=_FakeNativeWorker,
            neutral_reference_generator=_CountingBridge(),
            vector_resolver=res_hook,
            vector_saver=save_hook,
        )

    # 1. First synthesis rebuilds & persists CV3 vector into voices/<id>/vectors/cosyvoice3_prompt/
    eng1 = _new_eng()
    eng1.synthesize("第一句冷启提取", voice_profile=repo.get_voice_pack(pack.id), stream=False)
    assert bridge_calls == 1 and extract_calls == 1
    assert eng1.runtime_status()["vector_cache_rebuilds"] == 1
    # 2. Second sentence hits memory/persisted cache (ZERO bridge / ZERO extract).
    eng1.synthesize("第二句命中缓存", voice_profile=repo.get_voice_pack(pack.id), stream=False)
    assert bridge_calls == 1 and extract_calls == 1
    assert eng1.runtime_status()["vector_cache_hits"] == 1

    # 3. Cold restart + clearing runtime refs_dir STILL hits persisted preset vector!
    eng2 = _new_eng()
    eng2.synthesize("重启命中随包向量", voice_profile=repo.get_voice_pack(pack.id), stream=False)
    # 1st gguf load validates persisted artifact on sentence 2; 2nd happens on cold restart.
    assert bridge_calls == 1 and extract_calls == 1 and gguf_loads == 2
    assert eng2.runtime_status()["vector_cache_hits"] == 1

    # 4. Corrupt persisted CV3 vector auto-rebuilds from bridge/stems; OV2 stays intact!
    cur = repo.get_voice_pack(pack.id)
    assert cur is not None
    cv3_rel = cur.engine_vector_profiles[ENGINE_SPACE_COSYVOICE3_PROMPT]["artifact_rel_path"]
    (repo.voice_bundle_dir(pack.id) / cv3_rel).write_bytes(b"CORRUPT")
    eng3 = _new_eng()
    eng3.synthesize("损坏后自愈重建", voice_profile=repo.get_voice_pack(pack.id), stream=False)
    # Neutral OpenVoice V2 bridge WAV in refs_dir is still valid (not recomputed);
    # only the corrupted CV3 prompt artifact is re-extracted and re-persisted.
    assert bridge_calls == 1 and extract_calls == 2
    reloaded = repo.get_voice_pack(pack.id)
    assert reloaded is not None
    assert ENGINE_SPACE_OPENVOICE_V2 in reloaded.engine_vector_profiles

    # 5. Stale async write-back guard drops mismatched recipe digest cleanly.
    _res_h, save_h = repo.make_engine_vector_hooks(ENGINE_SPACE_COSYVOICE3_PROMPT)
    stale_ret = save_h(
        reloaded,
        _make_gguf_stub_bytes(b"STALE"),
        "cosyvoice3-2512@v0.2.1",
        DENOISE_ALGO_VERSION,
        "0" * 64,
    )
    assert stale_ret is None


def test_ui_editor_and_both_import_wizards_preserve_register_and_vectors(tmp_path: Path) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.asset_dialogs import VoiceWizardDialog
    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog
    from openvts_live.ui.widgets.wizard import PresetWizardWidget

    _app = QApplication.instance() or QApplication([])
    repo_src = AssetRepository(tmp_path / "ui_src")
    pack = _seed_multitrack_pack(repo_src, weights=(0.7, 0.3, 0.0), target_vocal_register="mid")
    repo_src.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        payload=_make_npz_bytes(np.array([0.2, 0.8])),
        model_version="openvoice-v2",
    )
    repo_src.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        payload=_make_gguf_stub_bytes(b"UI_CV3"),
        model_version="cosyvoice3-2512@v0.2.1",
    )
    cur = repo_src.get_voice_pack(pack.id)
    assert cur is not None

    # 1. VoiceMixerDialog echoes target_vocal_register, marks dirty on change, keeps vectors.
    dlg = VoiceMixerDialog(repo_src, initial_pack=cur)
    assert dlg._selected_target_register() == "mid"
    assert dlg.has_unsaved_changes() is False
    dlg.target_register_combo.setCurrentIndex(dlg.target_register_combo.findData("high"))
    assert dlg.has_unsaved_changes() is True
    built = dlg._build_pack_from_state(voice_id=cur.id, name=cur.name)
    assert built is not None
    assert built.target_vocal_register == "high"
    assert set(built.engine_vector_profiles.keys()) == {
        ENGINE_SPACE_OPENVOICE_V2,
        ENGINE_SPACE_COSYVOICE3_PROMPT,
    }
    repo_src.save_voice_pack(built)
    dlg.deleteLater()

    # Reopen echoes "high".
    reopened = repo_src.get_voice_pack(cur.id)
    assert reopened is not None and reopened.target_vocal_register == "high"
    dlg2 = VoiceMixerDialog(repo_src, initial_pack=reopened)
    assert dlg2._selected_target_register() == "high"
    dlg2.deleteLater()

    # 2. VoiceWizardDialog preserves register, vectors, and dry stems on .voicepack import.
    out_vp = repo_src.export_voice_pack(cur.id, tmp_path / "ui.voicepack", include_assets=True)
    repo_dst = AssetRepository(tmp_path / "ui_dst")
    vw = VoiceWizardDialog(repo_dst, skip_choice=True)
    vw._apply_import_file(out_vp)
    vw_pack = vw.build_voice_pack()
    assert vw_pack.target_vocal_register == "high"
    assert set(vw_pack.engine_vector_profiles.keys()) == {
        ENGINE_SPACE_OPENVOICE_V2,
        ENGINE_SPACE_COSYVOICE3_PROMPT,
    }
    assert any(
        t.managed_media for t in vw_pack.tracks if t.source_type == VoiceTrackSourceType.FILES
    )
    vw.deleteLater()

    # 3. PresetImportWizard preserves register, vectors, and dry stems on .preset.yaml import.
    persona = RolePersona(id="p_ui", name="UI角色")
    repo_src.save_persona(persona)
    vault = repo_src.create_long_term_vault("v_ui")
    preset = CharacterPreset(
        id="pre_ui",
        name="UI预设",
        persona_id=persona.id,
        voice_pack_id=cur.id,
        long_term_vault_id=vault.id,
    )
    repo_src.save_preset(preset)
    out_yaml = repo_src.export_preset_yaml(
        preset.id, tmp_path / "ui.preset.yaml", include_voice_assets=True
    )
    pw = PresetWizardWidget(repo_dst)
    pw._apply_import_bundle(repo_dst.parse_preset_bundle(out_yaml))
    staged_vp = pw._staged_import["voice_pack"]
    assert staged_vp is not None
    assert staged_vp.target_vocal_register == "high"
    assert set(staged_vp.engine_vector_profiles.keys()) == {
        ENGINE_SPACE_OPENVOICE_V2,
        ENGINE_SPACE_COSYVOICE3_PROMPT,
    }
    pw.deleteLater()
