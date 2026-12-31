"""Stage 6 Round-1 regression tests for the 3 verified defects in u8lvu70w8nhkjhtc95b77rtw.

All tests run purely offline with CPU-only fakes and offscreen Qt.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    RolePersona,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.indextts25_engine import ENGINE_NAME_INDEXTTS25, Indextts25TTSEngine
from openvts_live.tts.service import TTSService
from openvts_live.ui.widgets.asset_dialogs import VoiceWizardDialog
from openvts_live.ui.widgets.wizard import PresetWizardWidget

LONG_FIVE_CHUNK_TEXT = (
    "第一句话足够长以便单独切分出来播放吧。"
    "第二句话也要足够长以便单独切分出来测试。"
    "第三句话继续保持长度确保不会和前面合并。"
    "第四句话同样保持足够长度来填满队列缓冲。"
    "第五句话用来验证生产者会被永久阻塞住的。"
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_tone_wav(duration_sec: float = 1.2, sr: int = 24000, freq: float = 240.0) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _make_anchor_pack(
    repo: AssetRepository,
    *,
    pack_id: str,
    name: str,
    wav_bytes: bytes,
    ref_text: str,
    with_file_track: bool = False,
) -> tuple[VoicePack, str]:
    sha = hashlib.sha256(wav_bytes).hexdigest()
    rel = f"anchors/{sha}.wav"
    bundle_dir = repo.voice_bundle_dir(pack_id)
    anchor_fp = bundle_dir / rel
    anchor_fp.parent.mkdir(parents=True, exist_ok=True)
    anchor_fp.write_bytes(wav_bytes)
    tracks: list[VoiceTrack] = []
    if with_file_track:
        raw_fp = bundle_dir / "originals" / f"{sha}.wav"
        raw_fp.parent.mkdir(parents=True, exist_ok=True)
        raw_fp.write_bytes(wav_bytes)
        tracks.append(
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(raw_fp)],
                original_file_paths=[str(raw_fp)],
                reference_text=ref_text,
                weight=1.0,
                denoise=False,
            )
        )
    else:
        tracks.append(
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="Vivian",
                weight=1.0,
            )
        )
    pack = VoicePack(
        id=pack_id,
        name=name,
        is_builtin=False,
        tracks=tracks,
        icl_anchor={
            "schema_version": 1,
            "anchor_kind": "neutral_wav_and_text",
            "enabled": True,
            "rel_path": rel,
            "sha256": sha,
            "ext": ".wav",
            "ref_text": ref_text,
            "ref_text_sha256": hashlib.sha256(ref_text.encode("utf-8")).hexdigest(),
            "engine_family": "qwen3_tts",
            "stability_mode": "balanced",
            "confirmed_at": "2026-12-29T12:00:00+00:00",
            "size_bytes": len(wav_bytes),
            "sample_rate": 24000,
            "duration_sec": round(len(wav_bytes) / (2 * 24000), 3),
        },
        frozen_profiles={},
    )
    repo.save_voice_pack(pack, materialize_bundle=True)
    return repo.get_voice_pack(pack_id) or pack, sha




# ---------------------------------------------------------------------------
# Defect #1: bounded chunk_queue early exit must stop producer & never hang
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_queue_chunk1_truncated_stops_producer_and_next_utterance_plays() -> None:
    synth_calls: list[str] = []
    played_calls: list[int] = []

    class _Synth:
        def is_real_model_ready(self) -> bool:
            return True

        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            synth_calls.append(text)
            await asyncio.sleep(0.01)
            is_trunc = len(synth_calls) == 2
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
                truncated=is_trunc,
            )

    class _Player:
        headless = False

        async def play(self, samples: Any, _sr: int, **kw: Any) -> bool:
            cb = kw.get("on_playback_start")
            if callable(cb):
                cb()
            played_calls.append(int(samples.size))
            await asyncio.sleep(0.03)
            return True

        async def stop(self, **_kw: Any) -> None:
            return

    svc = TTSService(_Synth(), player=_Player(), realtime=False, tts_tier="xhigh")
    await svc.start()
    try:
        r1 = await asyncio.wait_for(svc.speak(LONG_FIVE_CHUNK_TEXT, wait_done=True), timeout=2.0)
        assert r1["ok"] is False
        assert r1["status"] == "truncated"
        assert r1["truncated"] is True
        # Chunk 0 played, chunk 1 truncated -> producer must stop early (< 5 chunks synthesized).
        assert len(played_calls) == 1
        assert len(synth_calls) < 5

        r2 = await asyncio.wait_for(svc.speak("下一句。", wait_done=True), timeout=2.0)
        assert r2["ok"] is True
        assert r2["status"] == "completed"
        assert len(played_calls) == 2
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_live_queue_chunk0_fallback_stops_producer_and_next_utterance_plays() -> None:
    synth_calls: list[str] = []
    played_calls: list[int] = []

    class _Synth:
        def is_real_model_ready(self) -> bool:
            return False

        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            synth_calls.append(text)
            await asyncio.sleep(0.01)
            eng = "synthetic-fallback" if len(synth_calls) == 1 else ENGINE_NAME_INDEXTTS25
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v",
                text=text,
                engine_name=eng,
            )

    class _Player:
        headless = False

        async def play(self, samples: Any, _sr: int, **kw: Any) -> bool:
            cb = kw.get("on_playback_start")
            if callable(cb):
                cb()
            played_calls.append(int(samples.size))
            return True

        async def stop(self, **_kw: Any) -> None:
            return

    svc = TTSService(_Synth(), player=_Player(), realtime=False, tts_tier="xhigh")
    await svc.start()
    try:
        r1 = await asyncio.wait_for(svc.speak(LONG_FIVE_CHUNK_TEXT, wait_done=True), timeout=2.0)
        assert r1["ok"] is False
        assert r1["status"] == "model_missing"
        assert len(played_calls) == 0
        assert len(synth_calls) < 5

        r2 = await asyncio.wait_for(svc.speak("恢复播放。", wait_done=True), timeout=2.0)
        assert r2["ok"] is True
        assert r2["status"] == "completed"
        assert len(played_calls) == 1
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_live_queue_player_failure_stops_producer_and_next_utterance_plays() -> None:
    synth_calls: list[str] = []
    play_count = 0

    class _Synth:
        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            synth_calls.append(text)
            await asyncio.sleep(0.01)
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
            )

    class _Player:
        headless = False

        async def play(self, _samples: Any, _sr: int, **kw: Any) -> bool:
            nonlocal play_count
            play_count += 1
            cb = kw.get("on_playback_start")
            if callable(cb):
                cb()
            await asyncio.sleep(0.03)
            # Fail only on the very first chunk of utterance 1.
            return play_count != 1

        async def stop(self, **_kw: Any) -> None:
            return

    svc = TTSService(_Synth(), player=_Player(), realtime=False, tts_tier="xhigh")
    await svc.start()
    try:
        r1 = await asyncio.wait_for(svc.speak(LONG_FIVE_CHUNK_TEXT, wait_done=True), timeout=2.0)
        assert r1["completed"] is False
        assert r1["interrupted"] is True
        assert len(synth_calls) < 5

        r2 = await asyncio.wait_for(svc.speak("第二条正常。", wait_done=True), timeout=2.0)
        assert r2["ok"] is True
        assert r2["status"] == "completed"
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_live_queue_early_abort_does_not_cancel_next_prefetched_utterance() -> None:
    class _Synth:
        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            await asyncio.sleep(0.01)
            trunc = "截断" in text
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="v",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
                truncated=trunc,
            )

    class _Player:
        headless = False

        async def play(self, _samples: Any, _sr: int, **kw: Any) -> bool:
            cb = kw.get("on_playback_start")
            if callable(cb):
                cb()
            await asyncio.sleep(0.02)
            return True

        async def stop(self, **_kw: Any) -> None:
            return

    svc = TTSService(
        _Synth(),
        player=_Player(),
        realtime=False,
        tts_tier="xhigh",
        prefetch_maxsize=1,
    )
    await svc.start()
    try:
        t1 = asyncio.create_task(
            svc.speak(
                "第一句正常的开头。这里会触断截断。第三句不要再合成。第四句也不要再合成。第五句也不要再合成。",
                wait_done=True,
            )
        )
        t2 = asyncio.create_task(svc.speak("后面排队的一定要播完。", wait_done=True))
        r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=3.0)
        assert r1["status"] == "truncated"
        assert r2["status"] == "completed"
    finally:
        await svc.close()


# ---------------------------------------------------------------------------
# Defect #2: UI wizards must preserve icl_anchor on full import & clear on config-only
# ---------------------------------------------------------------------------


def test_ui_wizards_full_and_config_only_import_preserve_and_isolate_icl_anchor(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    repo_a = AssetRepository(tmp_path / "host_a")
    repo_b = AssetRepository(tmp_path / "host_b")

    wav_bytes = _make_tone_wav(1.2, 24000, 260.0)
    ref_text = "晚上好，欢迎来到直播间。"
    pack_a, sha_a = _make_anchor_pack(
        repo_a,
        pack_id="anchor_src",
        name="定稿声线A",
        wav_bytes=wav_bytes,
        ref_text=ref_text,
        with_file_track=True,
    )
    persona_a = RolePersona(
        id="persona_src",
        name="主播人设A",
        is_builtin=False,
        system_prompt="你是一个友好的主播。",
    )
    repo_a.save_persona(persona_a)
    vault_a = repo_a.create_long_term_vault("记忆库A", description="test")
    from openvts_live.models.assets import CharacterPreset

    preset_a = CharacterPreset(
        id="preset_src",
        name="定稿预设A",
        persona_id=persona_a.id,
        voice_pack_id=pack_a.id,
        long_term_vault_id=vault_a.id,
    )
    repo_a.save_preset(preset_a)

    # Export all 3 formats (full + config-only)
    full_zip = tmp_path / "full.voicepack"
    full_json = tmp_path / "full.voice.json"
    full_yaml = tmp_path / "full.preset.yaml"
    cfg_zip = tmp_path / "cfg.voicepack"
    cfg_json = tmp_path / "cfg.voice.json"
    cfg_yaml = tmp_path / "cfg.preset.yaml"

    repo_a.export_voice_pack(pack_a.id, full_zip, include_assets=True)
    repo_a.export_voice_pack(pack_a.id, full_json, include_assets=True)
    repo_a.export_preset_yaml(
        preset_a.id,
        full_yaml,
        include_components=True,
        include_memory=True,
        include_voice_assets=True,
    )
    repo_a.export_voice_pack(pack_a.id, cfg_zip, include_assets=False)
    repo_a.export_voice_pack(pack_a.id, cfg_json, include_assets=False)
    repo_a.export_preset_yaml(
        preset_a.id,
        cfg_yaml,
        include_components=True,
        include_memory=True,
        include_voice_assets=False,
    )

    # (a) VoiceWizardDialog: full .voicepack -> accept -> reopen -> full ICL request
    for idx, src_file in enumerate((full_zip, full_json)):
        vw = VoiceWizardDialog(repo_b, skip_choice=True)
        try:
            vw._apply_import_file(src_file)
            vw.name_edit.setText(f"导入声线_{idx}")
            vw.accept()
            created = vw.created_voice
            assert created is not None
        finally:
            vw.close()

        reloaded = repo_b.get_voice_pack(created.id)
        assert reloaded is not None
        assert reloaded.icl_anchor is not None
        assert reloaded.icl_anchor["sha256"] == sha_a
        assert reloaded.icl_anchor["ref_text"] == ref_text
        assert reloaded.icl_anchor["stability_mode"] == "balanced"
        anchor_path = repo_b.voice_bundle_dir(reloaded.id) / reloaded.icl_anchor["rel_path"]
        assert anchor_path.is_file()
        assert hashlib.sha256(anchor_path.read_bytes()).hexdigest() == sha_a

        eng = Indextts25TTSEngine(
            runtime_dir=tmp_path / "rt_b",
            icl_anchor_resolver=repo_b.resolve_icl_anchor_path,
        )
        resolved_anchor = eng._resolve_icl_anchor(reloaded)
        assert resolved_anchor is not None
        assert resolved_anchor[0] == anchor_path.resolve()
        assert resolved_anchor[1] == ref_text

    # (b) Same VoiceWizardDialog: full import followed by config-only must NOT leak old anchor!
    vw_seq = VoiceWizardDialog(repo_b, skip_choice=True)
    try:
        vw_seq._apply_import_file(full_zip)
        assert vw_seq.build_voice_pack().icl_anchor is not None
        for cfg_file in (cfg_zip, cfg_json):
            vw_seq._apply_import_file(cfg_file)
            cfg_built = vw_seq.build_voice_pack()
            assert cfg_built.icl_anchor is None
            assert cfg_built.frozen_profiles == {}
    finally:
        vw_seq.close()

    # (c) PresetWizardWidget: full .preset.yaml -> save -> reopen -> full ICL request
    pw = PresetWizardWidget(repo_b, skip_choice=True)
    try:
        assert pw.import_from_file(full_yaml, review=False) is True
        pw.preset_name_input.setText("导入完整预设")
        pw._on_save_preset()
        presets = [p for p in repo_b.list_presets() if p.name == "导入完整预设"]
        assert len(presets) == 1
        vp_reloaded = repo_b.get_voice_pack(presets[0].voice_pack_id)
        assert vp_reloaded is not None
        assert vp_reloaded.icl_anchor is not None
        assert vp_reloaded.icl_anchor["sha256"] == sha_a
        assert vp_reloaded.icl_anchor["ref_text"] == ref_text
        anchor_fp = repo_b.voice_bundle_dir(vp_reloaded.id) / vp_reloaded.icl_anchor["rel_path"]
        assert anchor_fp.is_file()
        assert hashlib.sha256(anchor_fp.read_bytes()).hexdigest() == sha_a

        eng = Indextts25TTSEngine(
            runtime_dir=tmp_path / "rt_b",
            icl_anchor_resolver=repo_b.resolve_icl_anchor_path,
        )
        resolved_anchor = eng._resolve_icl_anchor(vp_reloaded)
        assert resolved_anchor is not None
        assert resolved_anchor[0] == anchor_fp.resolve()
        assert resolved_anchor[1] == ref_text

        # Follow with config-only .preset.yaml in same wizard: must NOT reuse old anchor.
        assert pw.import_from_file(cfg_yaml, review=False) is True
        staged = pw._staged_import
        assert staged is not None
        assert staged["voice_pack"].icl_anchor is None
        assert staged["voice_pack"].frozen_profiles == {}
    finally:
        pw.close()


# ---------------------------------------------------------------------------
# Defect #3: builtin-only track + icl_anchor validation, warnings, and GC
# ---------------------------------------------------------------------------


def test_builtin_track_with_icl_anchor_validates_warns_and_gcs_on_refinalize(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path / "data")
    wav1 = _make_tone_wav(1.2, 24000, 220.0)
    wav2 = _make_tone_wav(1.2, 24000, 330.0)
    pack, sha1 = _make_anchor_pack(
        repo,
        pack_id="builtin_only_anchor",
        name="内置轨定稿",
        wav_bytes=wav1,
        ref_text="第一段定稿。",
        with_file_track=False,
    )
    bundle_dir = repo.voice_bundle_dir(pack.id)
    anchor1 = bundle_dir / "anchors" / f"{sha1}.wav"
    assert anchor1.is_file()

    # Tampered anchor -> migrate warns explicitly, strict save raises ValueError.
    anchor1.write_bytes(b"corrupted_bytes")
    _, _, warn_tamper = repo.migrate_voice_pack_bundle(pack.id)
    assert any("完整性校验失败" in w for w in warn_tamper)
    with pytest.raises(ValueError, match="完整性校验失败"):
        repo.save_voice_pack(pack, materialize_bundle=True)

    # Missing anchor -> migrate warns explicitly, strict save raises ValueError.
    anchor1.unlink()
    _, _, warn_missing = repo.migrate_voice_pack_bundle(pack.id)
    assert any("定稿 ICL 音频缺失" in w for w in warn_missing)
    with pytest.raises(ValueError, match="定稿 ICL 音频缺失"):
        repo.save_voice_pack(pack, materialize_bundle=True)

    # Re-finalize with wav2 -> new anchor kept, old anchor GC'd, manifest updated.
    sha2 = hashlib.sha256(wav2).hexdigest()
    anchor2 = bundle_dir / "anchors" / f"{sha2}.wav"
    anchor1.write_bytes(wav1)  # Restore stale old anchor so GC must delete it
    anchor2.write_bytes(wav2)
    ref_text2 = "第二段定稿。"
    updated = pack.model_copy(
        update={
            "icl_anchor": {
                **dict(pack.icl_anchor or {}),
                "rel_path": f"anchors/{sha2}.wav",
                "sha256": sha2,
                "ref_text": ref_text2,
                "ref_text_sha256": hashlib.sha256(ref_text2.encode("utf-8")).hexdigest(),
            }
        }
    )
    repo.save_voice_pack(updated, materialize_bundle=True)
    assert anchor2.is_file()
    assert not anchor1.exists(), "Old orphan anchor WAV must be GC'd on re-finalization"
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["voice_pack"]["icl_anchor"]["sha256"] == sha2
