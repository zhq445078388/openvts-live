"""Regression tests for WavMark-off OV2, shared OV2 vector persistence, and anchor prewarm."""

from __future__ import annotations

import io
import json
import sys
import types
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from openvts_live.models.assets import (
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_assets import store_bundle_media_bytes_atomic
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT,
    ENGINE_SPACE_COSYVOICE3_PROMPT,
    ENGINE_SPACE_OPENVOICE_V2,
)
from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
from openvts_live.tts.voicemixer_engine import (
    OPENVOICE_V2_VECTOR_MODEL_VERSION,
    OpenVoiceMixerTTSEngine,
)


def _wav_bytes(freq: float = 440.0, dur: float = 0.25, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    pcm = (np.sin(2.0 * np.pi * freq * t) * 0.2 * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _gguf_bytes(tag: bytes) -> bytes:
    return b"GGUF\x03\x00\x00\x00" + tag + b"\x00" * 32


def _seed_pack(repo: AssetRepository, voice_id: str = "voice_wm_test") -> VoicePack:
    bdir = repo.voice_bundle_dir(voice_id)
    wb = _wav_bytes(330.0)
    e_o, p_o = store_bundle_media_bytes_atomic(
        bdir, wb, role="original", ext=".wav", source_name="src_a.wav", slot_index=0
    )
    e_e, p_e = store_bundle_media_bytes_atomic(
        bdir,
        wb,
        role="effective",
        ext=".wav",
        source_name="src_a.wav",
        denoise_applied=True,
        source_sha256=e_o["sha256"],
        slot_index=0,
    )
    vp = VoicePack(
        id=voice_id,
        name="无水印测试声线",
        gender=VoiceGender.FEMALE,
        target_vocal_register="mid",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(p_e)],
                original_file_paths=[str(p_o)],
                weight=1.0,
                denoise=True,
                managed_media=[e_o, e_e],
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_female_1",
                weight=0.0,
            ),
        ],
    )
    repo.save_voice_pack(vp)
    return repo.get_voice_pack(voice_id) or vp


def test_voicelab_disables_wavmark_and_never_imports_wavmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "wavmark", raising=False)
    monkeypatch.delitem(sys.modules, "voicelab", raising=False)

    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "empty_rt")
    assert legacy.is_real_model_ready() is False
    assert "wavmark" not in sys.modules
    assert "voicelab" not in sys.modules

    # CosyVoice3 neutral-bridge fingerprint carries watermark-off marker.
    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path / "empty_rt")
    fp1, _ = cv3._voice_fingerprint(None, "zh_female_1", "你好。")
    vp = VoicePack(
        id="v_fp",
        name="fp",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="zh_female_1",
                weight=1.0,
            )
        ],
    )
    fp_vp, _ = cv3._voice_fingerprint(vp, None, "你好。")
    assert fp_vp != fp1
    assert cv3.runtime_status()["openvoice_watermark_enabled"] is False


def test_ov2_shared_vector_persists_reuses_and_rebuilds_without_torch(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    pack = _seed_pack(repo)
    assert repo.resolve_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version=OPENVOICE_V2_VECTOR_MODEL_VERSION,
    )[0] is None

    extract_calls = 0

    class _FakeStorage:
        def list_recordings(self, _spk: str) -> list[Path]:
            return []

    class _FakeBackend:
        device = "cpu"
        torch_device = "cpu"

        def synthesize(
            self,
            text: str,
            mix_entries: Any,
            *,
            target_se_override: Any = None,
            target_se_saver: Any = None,
            **_kw: Any,
        ) -> Any:
            nonlocal extract_calls
            if target_se_override is None:
                extract_calls += 1
                if callable(target_se_saver):
                    target_se_saver(np.array([0.25, 0.75, float(extract_calls)], dtype=np.float32))
            out_wav = tmp_path / "ov2_out.wav"
            out_wav.write_bytes(_wav_bytes(440.0))
            return types.SimpleNamespace(
                cached=False, item=types.SimpleNamespace(audio_path=str(out_wav))
            )

    # 0.7.8: OpenVoiceMixerTTSEngine is retired (no _preset_ready_cache / legacy vendor).
    e_low = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt", device="cpu")
    assert not hasattr(e_low, "_preset_ready_cache")
    assert e_low.is_real_model_ready() is False
    st_ov2 = e_low.runtime_status()
    assert st_ov2["ready"] is False
    assert st_ov2["removed"] is True
    assert st_ov2["openvoice_watermark_enabled"] is False
    res_ov2 = e_low.synthesize("第一句", voice_profile=repo.get_voice_pack(pack.id))
    assert res_ov2.engine_name == "synthetic-fallback"
    assert res_ov2.samples.size == 0

    # Repository-level engine vector hooks still persist/reuse NPZ without torch
    # and keep engine spaces isolated from CosyVoice3 prompt space.
    vr, vs = repo.make_engine_vector_hooks(ENGINE_SPACE_OPENVOICE_V2)
    buf = io.BytesIO()
    np.savez(buf, tgt_se=np.array([0.25, 0.75, 1.0], dtype=np.float32))
    vs(
        repo.get_voice_pack(pack.id),
        buf.getvalue(),
        model_version=OPENVOICE_V2_VECTOR_MODEL_VERSION,
        preprocess_version=DENOISE_ALGO_VERSION,
    )
    hit_path, hit_status = vr(
        repo.get_voice_pack(pack.id),
        model_version=OPENVOICE_V2_VECTOR_MODEL_VERSION,
        preprocess_version=DENOISE_ALGO_VERSION,
    )
    assert hit_status == "hit" and hit_path is not None and hit_path.is_file()

    # Persisted vector exists on disk and is readable with allow_pickle=False.
    vec_p, st = repo.resolve_engine_vector(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version=OPENVOICE_V2_VECTOR_MODEL_VERSION,
        preprocess_version=DENOISE_ALGO_VERSION,
    )
    assert st == "hit" and vec_p is not None
    with np.load(str(vec_p), allow_pickle=False) as arc:
        assert "tgt_se" in arc.files and np.allclose(arc["tgt_se"], [0.25, 0.75, 1.0])

    # Confirm CV3 prompt space does NOT contain or overwrite OV2 vector.
    assert (
        ENGINE_SPACE_OPENVOICE_V2
        in (repo.get_voice_pack(pack.id).engine_vector_profiles)  # type: ignore[union-attr]
    )
    assert (
        ENGINE_SPACE_COSYVOICE3_PROMPT
        not in (repo.get_voice_pack(pack.id).engine_vector_profiles)  # type: ignore[union-attr]
    )


def test_finalized_anchor_prewarm_zero_per_sentence_reads_hashes_and_listener(
    tmp_path: Path,
) -> None:
    repo = AssetRepository(tmp_path / "data")
    pack = _seed_pack(repo)
    # Pre-seed mix-recipe vectors to prove anchor prewarm never overwrites them.
    ov2_buf = io.BytesIO()
    np.savez(ov2_buf, tgt_se=np.array([0.1, 0.9], dtype=np.float32))
    repo.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        payload=ov2_buf.getvalue(),
        model_version=OPENVOICE_V2_VECTOR_MODEL_VERSION,
    )
    repo.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        payload=_gguf_bytes(b"MIX_PROMPT"),
        model_version="cosyvoice3-2512@v0.2.1",
    )

    events: list[tuple[str, str]] = []
    repo.register_anchor_finalized_listener(
        lambda vp, meta: events.append((vp.id, str(meta["sha256"])))
    )

    anchored = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack(pack.id) or pack,
        wav_bytes=_wav_bytes(660.0),
        ref_text="已定稿的无水印中性参考。",
    )
    assert len(events) == 1 and events[0][0] == anchored.id

    extracts = 0
    gguf_loads = 0

    class _FakeNativeWorker:
        def __init__(self) -> None:
            self._q: list[tuple[dict[str, Any], bytes]] = []
            self._loaded_ggufs: set[str] = set()
            self.alive = True
            self.proc = None

        def is_alive(self) -> bool:
            return self.alive

        def send(self, hdr: dict[str, Any], _payload: bytes = b"") -> None:
            nonlocal extracts, gguf_loads
            cmd = hdr.get("cmd")
            req_id = hdr.get("req_id", "")
            if cmd == "prepare_prompt":
                gp = str(hdr.get("prompt_gguf") or "")
                if gp:
                    if gp not in self._loaded_ggufs:
                        self._loaded_ggufs.add(gp)
                        gguf_loads += 1
                    hit = True
                    saved = ""
                else:
                    extracts += 1
                    hit = False
                    saved = str(hdr.get("save_prompt_gguf") or "")
                    if saved:
                        Path(saved).write_bytes(_gguf_bytes(b"ANCHOR_PROMPT"))
                self._q.append(
                    (
                        {
                            "type": "prompt_ready",
                            "req_id": req_id,
                            "ok": True,
                            "cache_hit": hit,
                            "saved_prompt_gguf": saved,
                        },
                        b"",
                    )
                )
            elif cmd == "synth":
                gp = str(hdr.get("prompt_gguf") or "")
                if gp:
                    if gp not in self._loaded_ggufs:
                        self._loaded_ggufs.add(gp)
                        gguf_loads += 1
                    hit = True
                else:
                    extracts += 1
                    hit = False
                pcm = np.full(1200, 0.05, dtype="<f4").tobytes()
                self._q.append(
                    ({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm)
                )
                self._q.append(
                    (
                        {
                            "type": "done",
                            "req_id": req_id,
                            "ok": True,
                            "cancelled": False,
                            "prompt_cache_hit": hit,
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

    def _make_cv3() -> CosyVoice3TTSEngine:
        vr, vs = repo.make_engine_vector_hooks(ENGINE_SPACE_COSYVOICE3_PROMPT)
        ar, a_s = repo.make_anchor_vector_hooks(ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT)
        eng = CosyVoice3TTSEngine(
            runtime_dir=tmp_path / "rt",
            native_worker_factory=_FakeNativeWorker,
            icl_anchor_resolver=repo.resolve_icl_anchor_path,
            vector_resolver=vr,
            vector_saver=vs,
            anchor_vector_resolver=ar,
            anchor_vector_saver=a_s,
        )
        return eng

    # 1. Background prewarm once on finalization.
    eng1 = _make_cv3()
    pw = eng1.prewarm_anchor_prompt(anchored)
    assert pw["status"] == "ready"
    assert extracts == 1
    st0 = eng1.runtime_status()
    assert st0["anchor_cache_rebuilds"] == 1
    reads_after_pw = st0["ref_wav_reads"]
    hashes_after_pw = st0["ref_wav_hashes"]
    ext_after_pw = st0["frontend_extractions"]

    # 2. Live sentences 1, 2, 3 perform ZERO WAV reads, ZERO hashes, ZERO frontend extractions!
    cur = repo.get_voice_pack(anchored.id)
    assert cur is not None
    for i in range(3):
        eng1.synthesize(f"直播第{i + 1}句", voice_profile=cur, stream=False)
    st1 = eng1.runtime_status()
    assert st1["ref_wav_reads"] == reads_after_pw
    assert st1["ref_wav_hashes"] == hashes_after_pw
    assert st1["frontend_extractions"] == ext_after_pw
    assert st1["anchor_cache_hits"] == 3

    # 3. Cold restart loads persisted anchor prompt (ZERO WAV read / ZERO hash / ZERO extract!).
    eng2 = _make_cv3()
    eng2.synthesize("冷启动直用", voice_profile=cur, stream=False)
    st2 = eng2.runtime_status()
    assert st2["ref_wav_reads"] == 0
    assert st2["ref_wav_hashes"] == 0
    assert st2["frontend_extractions"] == 0
    assert st2["anchor_cache_hits"] == 1
    # Isolated native worker per engine instance: eng1 loads persisted GGUF once after prewarm,
    # eng2 (cold restart with fresh worker) loads persisted GGUF once (zero WAV reads/extracts).
    assert gguf_loads == 2

    # 4. Mix-recipe OV2 & CV3 vectors remained completely untouched!
    assert ENGINE_SPACE_OPENVOICE_V2 in cur.engine_vector_profiles
    assert ENGINE_SPACE_COSYVOICE3_PROMPT in cur.engine_vector_profiles
    assert ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT in cur.engine_vector_profiles

    # 5. Re-finalizing with a new WAV drops ONLY stale anchor prompt (keeps mix vectors!).
    re_anchored = repo.save_icl_anchor_to_voice_pack(
        cur, wav_bytes=_wav_bytes(740.0), ref_text="更新后的定稿文案。"
    )
    assert ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT not in re_anchored.engine_vector_profiles
    assert ENGINE_SPACE_OPENVOICE_V2 in re_anchored.engine_vector_profiles
    assert ENGINE_SPACE_COSYVOICE3_PROMPT in re_anchored.engine_vector_profiles
    assert len(events) == 2
