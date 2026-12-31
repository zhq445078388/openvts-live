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
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.tts.progress import TTSProgressEvent
from openvts_live.tts.service import TTSService
from openvts_live.tts.voice_features import (
    compute_model_fingerprint,
    compute_recipe_digest,
    frozen_feature_path,
    frozen_features_dir,
    save_frozen_feature_atomic,
)

# Legacy engine_family key retained read-only for backward compatibility.
QWEN_ENGINE_FAMILY = "qwen3_tts"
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
    ext_runtime = tmp_path / "elsewhere" / "my_xhigh_rt"
    ext_runtime.mkdir(parents=True)
    repo = AssetRepository(data_dir)
    expected_features_dir = repo.frozen_features_dir()
    assert expected_features_dir == data_dir / "voices" / "_features"

    cfg = AppConfig(
        data_dir=str(data_dir),
        audio=AudioConfig(
            tts_tier="xhigh",
            tts_runtime_dir=str(ext_runtime),
        ),
    )
    repo.save_config(cfg)

    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")
    engine = create_tts_engine(cfg.audio, features_dir=expected_features_dir, data_dir=data_dir)
    assert isinstance(engine, Indextts25TTSEngine)
    assert engine.data_dir == data_dir
    assert engine.runtime_dir == ext_runtime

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

    # Orchestrator switch_tts_tier propagates repo.frozen_features_dir()
    wav = _write_dummy_wav(data_dir / "ref.wav")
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
    )
    repo.save_voice_pack(pack)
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
