"""Independent host regression tests for S6 Round 1 fixes (#2 host, #3, #5, #7, #8)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import AppConfig, AudioConfig
from openvts_live.runtime.orchestrator import LiveSessionOrchestrator, _TurnSpeechState
from openvts_live.storage import voice_assets as va
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.service import TTSService
from openvts_live.tts.voice_features import (
    QWEN_ENGINE_FAMILY,
    compute_model_fingerprint,
    save_frozen_feature_atomic,
)
from openvts_live.ui.widgets import asset_dialogs as ad
from openvts_live.ui.widgets import voice_picker as vp
from openvts_live.ui.widgets.wizard import PresetWizardWidget


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_wav(
    path: Path,
    *,
    freq: float = 220.0,
    sr: int = 24000,
    channels: int = 1,
    duration: float = 0.2,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    mono = 0.25 * np.sin(2.0 * np.pi * freq * t)
    data = mono if channels == 1 else np.stack([mono for _ in range(channels)], axis=1)
    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm16.tobytes())
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _xhigh_audio_cfg(tmp_path: Path) -> AudioConfig:
    runtime_dir = tmp_path / "runtime"
    model_dir = runtime_dir / "qwen_base"
    model_dir.mkdir(parents=True, exist_ok=True)
    return AudioConfig(
        tts_tier="xhigh",
        tts_runtime_dir=str(runtime_dir),
        tts_qwen_model_mode="auto",
        tts_qwen_base_model_id="stub/qwen-base",
    )


def _seed_frozen_feature(repo: AssetRepository, *, model_id: str = "stub/qwen-base"):
    features_dir = repo.frozen_features_dir()
    model_fp = compute_model_fingerprint(model_id)
    ref, dest = save_frozen_feature_atomic(
        features_dir,
        ref_spk_embedding=np.linspace(0.1, 0.9, 16, dtype=np.float32),
        engine_family=QWEN_ENGINE_FAMILY,
        model_id=model_id,
        model_fingerprint=model_fp,
        recipe_digest="abcd" * 8,
        clone_mode="single_ref",
        track_summary="ref.wav",
    )
    return ref, dest


def _fake_qwen_engine(model_id: str = "stub/qwen-base") -> Any:
    return SimpleNamespace(
        base_model_id=model_id,
        _injected_client=object(),
        model_mode="auto",
    )


# ---------------------------------------------------------------------------
# Issue #2 (Host side): builtin switch clears stale frozen profile while
# positive-weight FILES tracks with missing/empty paths keep valid features.
# ---------------------------------------------------------------------------


def test_s6_issue2_builtin_switch_clears_frozen_and_keeps_missing_orig_file_track(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _qapp()
    repo = AssetRepository(tmp_path / "data")
    audio_cfg = _xhigh_audio_cfg(tmp_path)
    ref, feat_path = _seed_frozen_feature(repo)
    stub_engine = _fake_qwen_engine()

    # Patch runtime readiness so _inspect_frozen_voice_state takes the ready-model path.
    monkeypatch.setattr(
        "openvts_live.tts.qwen_tts_engine.qwen_tts_runtime_status",
        lambda *_a, **_k: {"ready": True},
    )
    monkeypatch.setattr(
        "openvts_live.storage.qwen_models.find_model",
        lambda *_a, **_k: Path(audio_cfg.tts_runtime_dir) / "qwen_base",
    )
    monkeypatch.setattr(vp, "_is_matching_qwen_freeze_engine", lambda *_a, **_k: True)

    # 1. Positive-weight FILES track with EMPTY file_paths + valid frozen feature -> already_frozen
    file_no_orig_pack = VoicePack(
        id="v_file_empty_paths",
        name="文件缺原件",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                original_file_paths=[],
                weight=1.0,
                denoise=True,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: ref.to_dict()},
    )
    assert va.has_declared_file_tracks(file_no_orig_pack) is True
    state_keep = vp._inspect_frozen_voice_state(
        repo, audio_cfg, file_no_orig_pack, shared_engine=stub_engine
    )
    assert state_keep["status"] == "already_frozen"

    # 2. Positive-weight FILES track with EMPTY file_paths + NO frozen feature
    # -> unrecoverable_missing_files
    file_empty_no_feat = file_no_orig_pack.model_copy(update={"frozen_profiles": {}})
    state_missing = vp._inspect_frozen_voice_state(
        repo, audio_cfg, file_empty_no_feat, shared_engine=stub_engine
    )
    assert state_missing["status"] == "unrecoverable_missing_files"

    # 3. Pure builtin pack with leftover stale frozen_profiles -> not_applicable
    stale_builtin = VoicePack(
        id="v_stale_builtin",
        name="陈旧内置",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zf_001",
                weight=1.0,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: ref.to_dict()},
    )
    assert va.has_declared_file_tracks(stale_builtin) is False
    state_builtin = vp._inspect_frozen_voice_state(
        repo, audio_cfg, stale_builtin, shared_engine=stub_engine
    )
    assert state_builtin["status"] == "not_applicable"

    # 4. In VoiceMixerDialog: file track -> builtin track clears frozen_profiles & stale bundle
    wav = _write_wav(tmp_path / "src.wav", freq=260.0)
    file_pack = VoicePack(
        id="v_switch_to_builtin",
        name="切换测试",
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
    repo.save_voice_pack(file_pack)
    bundle_dir = repo.voice_bundle_dir("v_switch_to_builtin")
    assert bundle_dir.is_dir()

    dlg = vp.VoiceMixerDialog(repo, initial_pack=repo.get_voice_pack("v_switch_to_builtin"))
    try:
        assert QWEN_ENGINE_FAMILY in dlg._initial_frozen_profiles
        # Simulate user switching the sole track from FILES -> BUILTIN
        t = dlg._tracks[0]
        t.source_type = VoiceTrackSourceType.BUILTIN
        t.voice_id = "zf_001"
        t.file_paths = []
        t.active_paths = []
        t.managed_media = []
        built = dlg._build_pack_from_state(voice_id="v_switch_to_builtin", name="切换测试")
        assert built is not None
        assert built.frozen_profiles == {}
        dlg._on_save()
    finally:
        dlg.close()

    reloaded = repo.get_voice_pack("v_switch_to_builtin")
    assert reloaded is not None
    assert reloaded.frozen_profiles == {}
    assert not bundle_dir.exists()
    assert not feat_path.exists()

    # 5. Loading a file-track pack with missing originals and valid feature -> rename preserves it
    ref2, _feat2 = _seed_frozen_feature(repo)
    file_no_orig_pack = file_no_orig_pack.model_copy(
        update={"frozen_profiles": {QWEN_ENGINE_FAMILY: ref2.to_dict()}}
    )
    repo.save_voice_pack(file_no_orig_pack)
    dlg_rename = vp.VoiceMixerDialog(repo, initial_pack=repo.get_voice_pack("v_file_empty_paths"))
    try:
        assert QWEN_ENGINE_FAMILY in dlg_rename._initial_frozen_profiles
        dlg_rename.name_edit.setText("文件缺原件（改名）")
        built_rename = dlg_rename._build_pack_from_state(
            voice_id="v_file_empty_paths", name="文件缺原件（改名）"
        )
        assert built_rename is not None
        assert QWEN_ENGINE_FAMILY in built_rename.frozen_profiles
    finally:
        dlg_rename.close()

    # 6. update_voice_pack_frozen_profile refuses to write onto builtin-only pack
    repo.save_voice_pack(
        VoicePack(
            id="v_pure_builtin",
            name="纯内置",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.BUILTIN,
                    voice_id="zf_001",
                    weight=1.0,
                )
            ],
        )
    )
    assert (
        repo.update_voice_pack_frozen_profile(
            "v_pure_builtin",
            QWEN_ENGINE_FAMILY,
            ref2.to_dict(),
        )
        is None
    )
    assert repo.get_voice_pack("v_pure_builtin").frozen_profiles == {}

    # 7. VoiceWizardDialog.build_voice_pack strips stale imported frozen profiles for builtin-only
    wiz = ad.VoiceWizardDialog(repo, skip_choice=True)
    try:
        wiz.name_edit.setText("纯内置向导")
        wiz._imported_frozen_profiles = {QWEN_ENGINE_FAMILY: ref2.to_dict()}
        wiz.mixer_panel.set_tracks(
            [
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.BUILTIN,
                    voice_id="zf_001",
                    weight=1.0,
                )
            ]
        )
        built_wiz = wiz.build_voice_pack()
        assert built_wiz.frozen_profiles == {}
    finally:
        wiz.close()


# ---------------------------------------------------------------------------
# Issue #3: pending/failed/cancelled denoise cannot persist fake effective WAV
# ---------------------------------------------------------------------------


def test_s6_issue3_denoise_guards_save_preview_wizard_and_repo(tmp_path: Path) -> None:
    _qapp()
    repo = AssetRepository(tmp_path / "data")
    raw_48k = _write_wav(tmp_path / "raw_48k.wav", sr=48000, channels=2, freq=220.0)
    denoised_24k = _write_wav(tmp_path / "denoised_24k.wav", sr=24000, channels=1, freq=330.0)
    pseudo_m4a = tmp_path / "clip.m4a"
    pseudo_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00fake")

    # Seed an existing valid voice pack to verify rollback/non-overwrite on blocked save.
    valid_orig = _write_wav(tmp_path / "existing_orig.wav", sr=48000, channels=1, freq=180.0)
    valid_eff = _write_wav(tmp_path / "existing_eff.wav", sr=24000, channels=1, freq=190.0)
    existing = VoicePack(
        id="v_existing",
        name="原声音",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(valid_eff)],
                original_file_paths=[str(valid_orig)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(existing)
    existing_before = repo.get_voice_pack("v_existing")
    assert existing_before is not None

    dlg = vp.VoiceMixerDialog(repo, initial_pack=existing_before)
    try:
        t = dlg._tracks[0]
        t.file_paths = [str(raw_48k)]
        t.slot_original_paths = [str(raw_48k)]
        t.slot_effective_paths = []
        t.managed_media = []
        t.active_paths = []
        t.denoise = True

        # running -> blocked
        t.import_state = "running"
        assert dlg._effective_paths_for_track(t) == []
        assert dlg._validate_denoise_ready_for_action(action_label="保存") is not None
        dlg._on_save()
        assert dlg.saved_pack is None
        dlg._on_preview()
        assert "降噪" in dlg.preview_status_label.text()

        # failed -> blocked
        t.import_state = "failed"
        assert dlg._effective_paths_for_track(t) == []
        dlg._on_save()
        assert dlg.saved_pack is None

        # cancelled -> idle with recovery buttons visible, save still blocked
        dlg._on_track_import_result(t.uid, t.import_generation, "cancelled", [], "已取消", "")
        assert t.import_state == "idle"
        assert t.import_detail == "降噪已取消"
        assert dlg._track_import_widgets[0].retry_btn.isHidden() is False
        assert dlg._track_import_widgets[0].original_btn.isHidden() is False
        dlg._on_save()
        assert dlg.saved_pack is None

        # invalid format (48k stereo) returned as outcome="ok" -> rejected as failed
        dlg._on_track_import_result(t.uid, t.import_generation, "ok", [str(raw_48k)], "ok", "")
        assert t.import_state == "failed"
        assert t.active_paths == []
        dlg._on_save()
        assert dlg.saved_pack is None

        # valid 24k mono PCM16 WAV -> ready and allowed
        dlg._on_track_import_result(
            t.uid, t.import_generation, "ok", [str(denoised_24k)], "ok", ""
        )
        assert t.import_state == "ready"
        assert dlg._effective_paths_for_track(t) == [str(denoised_24k)]
    finally:
        dlg.close()

    # Original pack on disk was never overwritten by blocked saves
    after_blocked = repo.get_voice_pack("v_existing")
    assert after_blocked is not None
    assert after_blocked.tracks[0].managed_media == existing_before.tracks[0].managed_media

    # Repository guard: saving raw .m4a / raw 48k WAV with denoise=True MUST NOT create effective/
    bad_pack = VoicePack(
        id="v_bad_eff",
        name="未降噪误存",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(pseudo_m4a)],
                original_file_paths=[str(pseudo_m4a)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(bad_pack)
    bundle_bad = repo.voice_bundle_dir("v_bad_eff")
    eff_dir = bundle_bad / "effective"
    assert not eff_dir.exists() or list(eff_dir.iterdir()) == []
    reloaded_bad = repo.get_voice_pack("v_bad_eff")
    assert reloaded_bad is not None
    assert reloaded_bad.tracks[0].file_paths == []
    assert reloaded_bad.tracks[0].original_file_paths  # raw original preserved!

    # Reopening in VoiceMixerDialog must NOT falsely report ready / reused
    dlg_bad = vp.VoiceMixerDialog(repo, initial_pack=reloaded_bad)
    try:
        assert dlg_bad._tracks[0].import_state != "ready"
        assert "已复用预设内参考音频" not in dlg_bad._tracks[0].import_detail
    finally:
        dlg_bad.close()

    # Wizard step 3 blocks advancing with denoise=True and unprocessed raw 48k WAV
    wiz = PresetWizardWidget(repo)
    try:
        wiz._go_to_step(3)
        wiz.voice_picker.refresh()
        wiz.voice_picker.select_voice("v_bad_eff")
        wiz._on_next()
        assert wiz.current_step() == 3
    finally:
        wiz.close()

    # Tampered bundle entry with role=effective & denoise_applied=False is rejected on load
    tampered_pack = VoicePack(
        id="v_tampered_eff",
        name="伪有效",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(raw_48k)],
                original_file_paths=[str(raw_48k)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(tampered_pack)
    fake_entry, _fake_dest = va.store_bundle_media_atomic(
        repo.voice_bundle_dir("v_tampered_eff"),
        raw_48k,
        role="effective",
        denoise_applied=False,
    )
    raw_json_path = repo.voices_dir / "v_tampered_eff.json"
    raw_json = json.loads(raw_json_path.read_text(encoding="utf-8"))
    raw_json["tracks"][0]["managed_media"].append(fake_entry)
    raw_json_path.write_text(json.dumps(raw_json, ensure_ascii=False), encoding="utf-8")

    reloaded_tampered = repo.get_voice_pack("v_tampered_eff")
    assert reloaded_tampered is not None
    assert reloaded_tampered.tracks[0].file_paths == []
    dlg_t = vp.VoiceMixerDialog(repo, initial_pack=reloaded_tampered)
    try:
        assert dlg_t._tracks[0].import_state != "ready"
        assert "已复用预设内参考音频" not in dlg_t._tracks[0].import_detail
    finally:
        dlg_t.close()


# ---------------------------------------------------------------------------
# Issue #5: ack cache invalidated on builtin recipe edits & in-flight warmup
# ---------------------------------------------------------------------------


def test_s6_issue5_ack_cache_builtin_ratio_and_inflight_warmup(tmp_path: Path) -> None:
    class _ControllableSynth:
        def __init__(self) -> None:
            self.calls = 0
            self.gate: asyncio.Event | None = None
            self.entered = asyncio.Event()
            self.marker = 1.0

        def is_real_model_ready(self, voice_profile: Any = None) -> bool:
            del voice_profile
            return True

        async def synthesize_async(self, text: str, **_kwargs: Any) -> Any:
            del text
            self.calls += 1
            self.entered.set()
            if self.gate is not None:
                await self.gate.wait()
            return SimpleNamespace(
                samples=np.full(240, self.marker, dtype=np.float32),
                sample_rate=24000,
                engine_name="stub_real",
            )

    class _StubPlayer:
        def is_playing(self) -> bool:
            return False

        async def play_async(self, *_a: Any, **_k: Any) -> None:
            pass

        def stop(self, fade_ms: int = 0) -> None:
            del fade_ms

        async def close(self) -> None:
            pass

    def _make_builtin_pack(w1: float, w2: float, *, v1: str = "zf_001", v2: str = "zf_002"):
        return VoicePack(
            id="v_builtin_mix",
            name="内置混音",
            tracks=[
                VoiceTrack(
                    index=0, source_type=VoiceTrackSourceType.BUILTIN, voice_id=v1, weight=w1
                ),
                VoiceTrack(
                    index=1, source_type=VoiceTrackSourceType.BUILTIN, voice_id=v2, weight=w2
                ),
            ],
        )

    async def _run() -> None:
        repo = AssetRepository(tmp_path)
        persona = RolePersona(id="p1", name="P1", ack_fillers=["嗯？", "我在听"])
        pack_50_50 = _make_builtin_pack(0.5, 0.5)
        repo.save_persona(persona)
        repo.save_voice_pack(pack_50_50)
        vault = repo.create_long_term_vault("vt1")
        preset = CharacterPreset(
            id="pr1",
            name="PR1",
            persona_id=persona.id,
            voice_pack_id=pack_50_50.id,
            long_term_vault_id=vault.id,
        )
        cfg = AppConfig(
            data_dir=str(tmp_path),
            audio=AudioConfig(tts_tier="high", ack_filler_delay_ms=10),
        )
        synth = _ControllableSynth()
        player = _StubPlayer()
        tts = TTSService(
            synthesizer=synth,  # type: ignore[arg-type]
            player=player,  # type: ignore[arg-type]
            voice_profile=pack_50_50,
            tts_tier="high",
            realtime=False,
        )
        prebaked: list[float] = []

        async def _spy_prebaked(samples: Any, sr: int, **kwargs: Any) -> dict[str, Any]:
            del sr, kwargs
            prebaked.append(float(samples[0]))
            return {"status": "completed"}

        tts.speak_prebaked = _spy_prebaked  # type: ignore[method-assign]
        orch = LiveSessionOrchestrator(
            config=cfg,
            preset=preset,
            persona=persona,
            repo=repo,
            tts_service=tts,
        )
        try:
            # 1. Warm with 50/50 builtin mix -> cache hit plays marker=1.0
            assert await orch.warm_ack_fillers() == 2
            p_50_50 = orch._ack_cache_prefix()
            await orch._run_ack_filler(0.0, _TurnSpeechState())
            assert prebaked == [1.0]

            # 2. Change SAME pack ID's builtin ratio 50/50 -> 90/10 -> MUST NOT hit old cache!
            pack_90_10 = _make_builtin_pack(0.9, 0.1)
            tts._voice_profile = pack_90_10
            p_90_10 = orch._ack_cache_prefix()
            assert p_90_10 != p_50_50
            await orch._run_ack_filler(0.0, _TurnSpeechState())
            assert prebaked == [1.0]

            # 3. Swap builtin voice ID -> prefix changes again
            pack_swap = _make_builtin_pack(0.9, 0.1, v1="zm_001")
            tts._voice_profile = pack_swap
            assert orch._ack_cache_prefix() != p_90_10

            # 4. Normal control: re-warm with 90/10 -> plays marker=2.0
            tts._voice_profile = pack_90_10
            synth.marker = 2.0
            assert await orch.warm_ack_fillers() == 2
            await orch._run_ack_filler(0.0, _TurnSpeechState())
            assert prebaked == [1.0, 2.0]

            # 5. In-flight warmup must NOT resurrect stale audio even after A -> B -> A!
            synth.gate = asyncio.Event()
            synth.entered.clear()
            synth.marker = 99.0
            orch.clear_ack_cache()
            task = asyncio.create_task(orch.warm_ack_fillers())
            await synth.entered.wait()
            orch.invalidate_ack_cache(cancel_warmup=False)
            synth.gate.set()
            assert await task == 0
            assert len(orch._ack_cache) == 0

            # 6. Window._on_voice_pack_updated calls invalidate_ack_cache
            from openvts_live.ui.window import OpenVTSMainWindow

            called: list[str] = []

            class _FakeWin:
                def __init__(self) -> None:
                    self.tts_service = SimpleNamespace(
                        set_active_voice_profile=lambda *_a, **_k: called.append("set_vp")
                    )
                    self.home_page = SimpleNamespace(
                        _orchestrator=SimpleNamespace(
                            preset=preset,
                            invalidate_ack_cache=lambda: called.append("invalidate_ack"),
                        )
                    )

            OpenVTSMainWindow._on_voice_pack_updated(_FakeWin(), pack_90_10)  # type: ignore[arg-type]
            assert called == ["set_vp", "invalidate_ack"]
        finally:
            await orch.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Issue #7: JSON/YAML Base64 capacity alignment & pre-write guard
# ---------------------------------------------------------------------------


def test_s6_issue7_json_yaml_base64_capacity_roundtrip_and_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unpatched constants must comfortably hold Base64 expansion of full 64 MiB bundle.
    assert va.MAX_PORTABLE_B64_BYTES == ((va.MAX_PORTABLE_BUNDLE_BYTES + 2) // 3) * 4
    assert va.MAX_PORTABLE_TEXT_FILE_BYTES >= va.MAX_PORTABLE_B64_BYTES + va.MAX_PORTABLE_META_BYTES

    # Verify real 49 MiB single-file Base64 fits under MAX_PORTABLE_TEXT_FILE_BYTES.
    single_49m_b64 = ((49 * 1024 * 1024 + 2) // 3) * 4
    assert single_49m_b64 < va.MAX_PORTABLE_TEXT_FILE_BYTES

    repo_a = AssetRepository(tmp_path / "a")
    repo_b = AssetRepository(tmp_path / "b")
    wav = _write_wav(tmp_path / "cap.wav", sr=24000, channels=1, duration=0.15)
    raw_len = wav.stat().st_size
    b64_len = ((raw_len + 2) // 3) * 4
    assert b64_len > raw_len

    # Set bundle cap strictly BETWEEN raw_len and b64_len (exact Base64 inflation boundary!)
    monkeypatch.setattr(va, "MAX_PORTABLE_BUNDLE_BYTES", raw_len + 512)
    monkeypatch.setattr(va, "MAX_PORTABLE_FILE_BYTES", raw_len + 512)
    patched_b64_cap = ((va.MAX_PORTABLE_BUNDLE_BYTES + 2) // 3) * 4
    monkeypatch.setattr(va, "MAX_PORTABLE_B64_BYTES", patched_b64_cap)
    monkeypatch.setattr(va, "MAX_PORTABLE_TEXT_FILE_BYTES", patched_b64_cap + 64 * 1024)

    pack = VoicePack(
        id="v_cap",
        name="容量边界",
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
    repo_a.save_voice_pack(pack)
    persona = RolePersona(id="p_cap", name="角色")
    repo_a.save_persona(persona)
    vault = repo_a.create_long_term_vault("vt_cap")
    preset = CharacterPreset(
        id="pr_cap",
        name="预设",
        persona_id=persona.id,
        voice_pack_id=pack.id,
        long_term_vault_id=vault.id,
    )
    repo_a.save_preset(preset)

    out_json = tmp_path / "cap.voice.json"
    out_yaml = tmp_path / "cap.preset.yaml"
    repo_a.export_voice_pack(pack.id, out_json)
    repo_a.export_preset_yaml(preset.id, out_yaml)
    assert out_json.stat().st_size > va.MAX_PORTABLE_BUNDLE_BYTES
    assert out_yaml.stat().st_size > va.MAX_PORTABLE_BUNDLE_BYTES

    # Both MUST round-trip into clean repo B without failing "导入文件过大"
    imported = repo_b.import_voice_pack(out_json)
    assert Path(imported.tracks[0].original_file_paths[0]).read_bytes() == wav.read_bytes()
    parsed_preset = repo_b.parse_preset_bundle(out_yaml)
    assert len(parsed_preset["portable_voice_assets"]["media"]) == 1

    # Export exceeding MAX_PORTABLE_TEXT_FILE_BYTES MUST fail BEFORE overwriting existing file
    sentinel = b"KEEP_OLD_FILE_INTACT"
    out_json.write_bytes(sentinel)
    out_yaml.write_bytes(sentinel)
    monkeypatch.setattr(va, "MAX_PORTABLE_TEXT_FILE_BYTES", 1024)
    with pytest.raises(ValueError, match="导出文件过大"):
        repo_a.export_voice_pack(pack.id, out_json)
    with pytest.raises(ValueError, match="导出文件过大"):
        repo_a.export_preset_yaml(preset.id, out_yaml)
    assert out_json.read_bytes() == sentinel
    assert out_yaml.read_bytes() == sentinel

    # Oversized config-only JSON/YAML without portable assets remain rejected
    from openvts_live.storage import repository as repo_mod

    monkeypatch.setattr(repo_mod, "MAX_IMPORT_FILE_BYTES", 256)
    monkeypatch.setattr(va, "MAX_PORTABLE_TEXT_FILE_BYTES", 1024 * 1024)
    big_cfg_json = tmp_path / "big_cfg.json"
    big_cfg_json.write_text(
        json.dumps({"id": "v_x", "name": "x", "description": "a" * 512, "tracks": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="过大"):
        repo_b.parse_voice_pack_bundle(big_cfg_json)

    big_cfg_yaml = tmp_path / "big_cfg.preset.yaml"
    big_cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "kind": "openvts_preset",
                "preset": {"name": "p", "notes": "a" * 512},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="过大"):
        repo_b.parse_preset_bundle(big_cfg_yaml)


# ---------------------------------------------------------------------------
# Issue #8: partial missing multi-file track preserves slot alignment & audio
# ---------------------------------------------------------------------------


def test_s6_issue8_partial_missing_multifile_track_alignment_and_roundtrip(
    tmp_path: Path,
) -> None:
    _qapp()
    repo_a = AssetRepository(tmp_path / "a")
    repo_b = AssetRepository(tmp_path / "b")

    missing_0 = tmp_path / "missing_0.wav"
    live_1 = _write_wav(tmp_path / "live_1.wav", sr=48000, channels=1, freq=210.0)
    eff_0 = _write_wav(tmp_path / "eff_0.wav", sr=24000, channels=1, freq=310.0)
    eff_1 = _write_wav(tmp_path / "eff_1.wav", sr=24000, channels=1, freq=410.0)
    sha_live_1 = _sha256(live_1)
    sha_eff_0 = _sha256(eff_0)
    sha_eff_1 = _sha256(eff_1)

    pack = VoicePack(
        id="v_partial",
        name="部分缺原件双文件轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(eff_0), str(eff_1)],
                original_file_paths=[str(missing_0), str(live_1)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo_a.save_voice_pack(pack)
    loaded = repo_a.get_voice_pack("v_partial")
    assert loaded is not None
    tr = loaded.tracks[0]
    assert tr.partial_original_missing is True
    assert tr.missing_original_indices == [0]
    assert tr.original_missing_legacy is False
    assert len(tr.file_paths) == 2
    assert len(tr.original_file_paths) == 2
    assert tr.original_file_paths[0] == ""
    assert _sha256(Path(tr.original_file_paths[1])) == sha_live_1
    assert _sha256(Path(tr.file_paths[0])) == sha_eff_0
    assert _sha256(Path(tr.file_paths[1])) == sha_eff_1

    # Check exact slot_index & source_sha256 provenance (NO shifted hash!)
    orig_entries = [e for e in tr.managed_media if e["role"] == "original"]
    eff_entries = sorted(
        [e for e in tr.managed_media if e["role"] == "effective"],
        key=lambda e: e["slot_index"],
    )
    assert len(orig_entries) == 1 and orig_entries[0]["slot_index"] == 1
    assert [e["slot_index"] for e in eff_entries] == [0, 1]
    assert eff_entries[0]["source_sha256"] == ""
    assert eff_entries[1]["source_sha256"] == sha_live_1

    # Reopen in VoiceMixerDialog -> both effective files retained, limitation shown
    dlg = vp.VoiceMixerDialog(repo_a, initial_pack=loaded)
    try:
        st = dlg._tracks[0]
        assert st.partial_original_missing is True
        assert st.missing_original_indices == [0]
        assert st.import_state == "ready"
        assert len(st.active_paths) == 2
        assert "部分缺原件" in st.label
        assert "部分原始录音缺失" in st.import_detail
        # Toggling denoise ON must NOT recursively denoise or drop surviving effective WAVs
        dlg._on_track_denoise_toggled(st.uid, True)
        assert len(st.active_paths) == 2
        assert st.uid not in dlg._import_threads
        # Re-saving after rename keeps BOTH effective WAVs and exact hashes
        dlg.name_edit.setText("部分缺原件（改名）")
        dlg._on_save()
        assert dlg.saved_pack is not None
    finally:
        dlg.close()

    resaved = repo_a.get_voice_pack("v_partial")
    assert resaved is not None
    assert len(resaved.tracks[0].file_paths) == 2
    assert resaved.tracks[0].partial_original_missing is True
    assert resaved.tracks[0].missing_original_indices == [0]

    # Export .voicepack -> delete A originals -> import into clean repo B
    zp = tmp_path / "partial.voicepack"
    repo_a.export_voice_pack("v_partial", zp)
    with zipfile.ZipFile(zp, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert manifest["tracks"][0]["partial_original_missing"] is True
    assert manifest["tracks"][0]["missing_original_indices"] == [0]
    live_1.unlink()
    eff_0.unlink()
    eff_1.unlink()

    imported = repo_b.import_voice_pack(zp)
    itr = imported.tracks[0]
    assert itr.partial_original_missing is True
    assert itr.missing_original_indices == [0]
    assert len(itr.file_paths) == 2
    assert itr.original_file_paths[0] == ""
    assert _sha256(Path(itr.original_file_paths[1])) == sha_live_1
    assert _sha256(Path(itr.file_paths[0])) == sha_eff_0
    assert _sha256(Path(itr.file_paths[1])) == sha_eff_1

    # Normal control: both originals present -> not partial missing, both hashes aligned
    ok_0 = _write_wav(tmp_path / "ok_0.wav", sr=48000, channels=1, freq=180.0)
    ok_1 = _write_wav(tmp_path / "ok_1.wav", sr=48000, channels=1, freq=220.0)
    ok_e0 = _write_wav(tmp_path / "ok_e0.wav", sr=24000, channels=1, freq=280.0)
    ok_e1 = _write_wav(tmp_path / "ok_e1.wav", sr=24000, channels=1, freq=320.0)
    ok_pack = VoicePack(
        id="v_complete",
        name="完整双文件轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ok_e0), str(ok_e1)],
                original_file_paths=[str(ok_0), str(ok_1)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo_b.save_voice_pack(ok_pack)
    ok_loaded = repo_b.get_voice_pack("v_complete")
    assert ok_loaded is not None
    otr = ok_loaded.tracks[0]
    assert otr.partial_original_missing is False
    assert otr.missing_original_indices == []
    ok_effs = sorted(
        [e for e in otr.managed_media if e["role"] == "effective"],
        key=lambda e: e["slot_index"],
    )
    assert ok_effs[0]["source_sha256"] == _sha256(ok_0)
    assert ok_effs[1]["source_sha256"] == _sha256(ok_1)


def test_s6_issue3_clean_24k_bypass_and_identical_output_not_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean 24kHz mono PCM16 WAV passing v2 bypass (even byte-identical) must succeed."""
    from openvts_live.tts import reference_import as ri

    _qapp()
    repo = AssetRepository(tmp_path / "data")
    cache_dir = ri.cache_dir_for_repository(repo)

    # 1. Real v2 clean-audio bypass (0.3s quiet floor + 0.7s clean tone, SNR >= 35 dB)
    sr = 24000
    t = np.linspace(0.0, 0.7, int(sr * 0.7), endpoint=False)
    clean_sig = np.concatenate(
        [
            np.zeros(int(sr * 0.3), dtype=np.float32),
            (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32),
        ]
    )
    clean_wav = tmp_path / "clean_quiet_24k.wav"
    ri.write_pcm16_mono_wav(clean_wav, clean_sig, sr)
    outs = ri.process_reference_track([str(clean_wav)], cache_dir)
    assert len(outs) == 1 and va.is_valid_effective_wav(outs[0])

    clean_pack = VoicePack(
        id="v_clean_v2",
        name="干净音v2",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(outs[0])],
                original_file_paths=[str(clean_wav)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(clean_pack)
    loaded_clean = repo.get_voice_pack("v_clean_v2")
    assert loaded_clean is not None
    assert loaded_clean.tracks[0].file_paths
    assert va.is_valid_effective_wav(loaded_clean.tracks[0].file_paths[0])

    # 2. Byte-identical processed output in cache/ (simulates exact bit-for-bit bypass)
    ident_src = _write_wav(tmp_path / "ident_clean.wav", sr=24000, channels=1, freq=260.0)
    ident_src_sha = _sha256(ident_src)
    ident_cache_out = ri.cache_output_path(ident_src, cache_dir, source_hash=ident_src_sha)
    ident_cache_out.parent.mkdir(parents=True, exist_ok=True)
    ident_cache_out.write_bytes(ident_src.read_bytes())
    assert _sha256(ident_cache_out) == ident_src_sha
    assert va.is_valid_effective_wav(ident_cache_out)

    dlg = vp.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        dlg.name_edit.setText("字节相同干净音")
        tr_state = dlg._tracks[0]
        tr_state.source_type = VoiceTrackSourceType.FILES
        tr_state.file_paths = [str(ident_src)]
        tr_state.slot_original_paths = [str(ident_src)]
        tr_state.denoise = True
        dlg._on_track_import_result(
            tr_state.uid,
            tr_state.import_generation,
            "ok",
            [str(ident_cache_out)],
            "ok",
            "",
        )
        assert tr_state.import_state == "ready"
        assert dlg._effective_paths_for_track(tr_state) == [str(ident_cache_out)]
        dlg._on_save()
        assert dlg.saved_pack is not None
        saved_id = dlg.saved_pack.id
    finally:
        dlg.close()

    # Delete external cache & verify persisted bundle remains ready & reusable on reopen
    ident_cache_out.unlink()
    reloaded = repo.get_voice_pack(saved_id)
    assert reloaded is not None
    rtr = reloaded.tracks[0]
    assert len(rtr.file_paths) == 1
    assert Path(rtr.file_paths[0]).parent == repo.voice_bundle_dir(saved_id) / "effective"
    assert _sha256(Path(rtr.file_paths[0])) == ident_src_sha
    assert any(
        e["role"] == "effective" and e["denoise_applied"] is True for e in rtr.managed_media
    )

    dlg_reopen = vp.VoiceMixerDialog(repo, initial_pack=reloaded)
    try:
        assert dlg_reopen._tracks[0].import_state == "ready"
        assert "已复用预设内参考音频" in dlg_reopen._tracks[0].import_detail
        dlg_reopen.name_edit.setText("字节相同干净音（改名）")
        dlg_reopen._on_save()
        assert dlg_reopen.saved_pack is not None
    finally:
        dlg_reopen.close()

    # Wizard step 3 with status="needs_freeze" MUST allow byte-identical verified effective WAV
    wiz = PresetWizardWidget(repo)
    launched: list[str] = []
    try:
        monkeypatch.setattr(
            "openvts_live.ui.widgets.wizard._inspect_frozen_voice_state",
            lambda *_a, **_k: {
                "status": "needs_freeze",
                "features_dir": str(repo.frozen_features_dir()),
                "recipe_digest": "abcd" * 8,
            },
        )
        monkeypatch.setattr(
            wiz,
            "_launch_step3_freeze",
            lambda p, **_k: launched.append(p.id),
        )
        wiz._go_to_step(3)
        wiz.voice_picker.refresh()
        wiz.voice_picker.select_voice(saved_id)
        wiz._on_next()
        assert launched == [saved_id]

        # Negative control: raw unprocessed file with identical sha (NOT in cache, NOT verified)
        # MUST still be blocked!
        raw_unproc = _write_wav(tmp_path / "raw_unproc.wav", sr=24000, channels=1, freq=300.0)
        unproc_pack = VoicePack(
            id="v_raw_unproc",
            name="未处理同哈希原件",
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=[str(raw_unproc)],
                    original_file_paths=[str(raw_unproc)],
                    weight=1.0,
                    denoise=True,
                )
            ],
        )
        repo.save_voice_pack(unproc_pack, materialize_bundle=False)
        wiz.voice_picker.refresh()
        wiz.voice_picker.select_voice("v_raw_unproc")
        launched.clear()
        wiz._on_next()
        assert launched == []
        assert wiz.current_step() == 3
    finally:
        wiz.close()
