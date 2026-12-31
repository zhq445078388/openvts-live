"""Stage 4 targeted remediation regressions for OpenVTS-Live 3-tier voice workflow.

Covers cross-family review findings #1-#12, verify P2 #3 (`_last_vector_path` sync),
concurrent repo vector RMW+GC, CV3 streaming fallback rules, and MeloTTS Chinese
short-question double-split prevention. All tests run purely on CPU/offscreen/mocks.
"""

from __future__ import annotations

import inspect
import io
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from openvts_live.models.assets import (
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import AudioConfig
from openvts_live.storage.cosyvoice3_assets import CosyVoice3SourceConfig
from openvts_live.storage.moss_nano_assets import MossNanoSourceConfig
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT,
    ENGINE_SPACE_MOSS_NANO_PROMPT_CODES,
    compute_anchor_recipe_digest,
    compute_preset_recipe_digest,
    serialize_moss_prompt_codes_npz,
)
from openvts_live.tts.cosyvoice3_engine import (
    ENGINE_NAME_COSYVOICE3,
    CosyVoice3TTSEngine,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.moss_nano_engine import (
    ENGINE_NAME_MOSS_NANO,
    MOSS_NANO_SAMPLE_RATE,
    MossNanoStreamChunk,
    MossNanoTTSEngine,
)
from openvts_live.tts.service import TTSService
from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker
from openvts_live.ui.widgets.voice_picker import (
    _build_preview_engine_cache_key,
    _VoicePreviewWorker,
)


def _builtin_track(voice_id: str, weight: float = 1.0) -> VoiceTrack:
    return VoiceTrack(
        index=0, source_type=VoiceTrackSourceType.BUILTIN, voice_id=voice_id, weight=weight
    )


def _make_wav_bytes(sr: int = 24000, duration_sec: float = 0.25) -> bytes:
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)
    pcm = (0.2 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_moss_npz() -> bytes:
    codes = np.arange(64, dtype=np.int32).reshape(4, 16) % 128
    return serialize_moss_prompt_codes_npz(
        codes,
        encoder_fp={"spec": {"num_quantizers": 16, "codebook_size": 1024}},
        preprocessing={"sample_rate": 24000, "resample_method": "numpy_bandlimited_sinc_v1"},
        source_wav_sha256="a" * 64,
        ref_text_sha256="b" * 64,
        watermark_status="finalized_anchor",
    )


def _make_gguf_payload(tag: bytes = b"TEST") -> bytes:
    return b"GGUF" + b"\x03\x00\x00\x00" + tag.ljust(16, b"\x00")


class _StubPlayer:
    def __init__(self, *, headless: bool = True) -> None:
        self.headless = headless
        self.played: list[tuple[np.ndarray, int]] = []

    async def play(self, samples: np.ndarray, sample_rate: int, **_kwargs: Any) -> bool:
        self.played.append((np.asarray(samples, dtype=np.float32), int(sample_rate)))
        return True

    async def stop(self, fade_ms: int = 0) -> None:
        _ = fade_ms


# ---------------------------------------------------------------------------
# #1: MOSS is_real_model_ready + status aliases + non-headless preview worker
# ---------------------------------------------------------------------------


def test_fix1_moss_is_real_model_ready_and_aliases(tmp_path: Path) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path)
    assert hasattr(eng, "is_real_model_ready")
    assert eng.is_real_model_ready() is False
    assert eng.is_real_model_ready(voice_profile=object()) is False
    assert callable(getattr(eng, "runtime_status", None))
    assert callable(getattr(eng, "get_status", None))
    st = eng.get_status()
    assert st["ready"] is False
    assert eng.runtime_status()["ready"] is False

    with patch.object(eng, "_resolve_status", return_value={"ready": True}):
        assert eng.is_real_model_ready() is True

    # Non-headless preview worker on unready MOSS must emit install_needed (no AttributeError)
    pack = VoicePack(
        id="v_moss_nh",
        name="非headlessMOSS",
        tracks=[_builtin_track("b1", 1.0)],
    )
    worker = _VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=False,
        audio_config=AudioConfig(tts_tier="low", tts_runtime_dir=str(tmp_path)),
        shared_engine=eng,
        use_engine_cache=False,
    )
    install_events: list[tuple[str, str]] = []
    results: list[tuple[bool, str]] = []
    worker.install_needed.connect(lambda t, r: install_events.append((t, r)))
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    with patch.object(eng, "_resolve_status", return_value={"ready": False}):
        worker._run_wrapper()
    assert install_events and install_events[0][0] == "low"
    assert results and results[0][0] is False


# ---------------------------------------------------------------------------
# #2: MOSS synthesize_async + TTSService missing-attr guard + 5 live paths
# ---------------------------------------------------------------------------


def test_fix2_service_supports_kwarg_guards_missing_synthesize_async() -> None:
    class _BareSynth:
        pass

    svc = TTSService(synthesizer=_BareSynth(), player=_StubPlayer())  # type: ignore[arg-type]
    assert svc._synthesizer_supports_kwarg("emotion") is False
    assert svc._synthesizer_supports_kwarg("cancel_check") is False


@pytest.mark.asyncio
async def test_fix2_moss_synthesize_async_and_service_paths(tmp_path: Path) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path)
    assert inspect.iscoroutinefunction(getattr(eng, "synthesize_async", None))

    def _fake_stream(text: str, **_kwargs: Any):
        pcm = np.full(2400, 0.1, dtype=np.float32)
        yield MossNanoStreamChunk(
            samples=pcm,
            sample_rate=MOSS_NANO_SAMPLE_RATE,
            chunk_index=0,
            elapsed_sec=0.01,
            is_final=True,
            engine_name=ENGINE_NAME_MOSS_NANO,
        )

    with patch.object(eng, "synthesize_stream", side_effect=_fake_stream):
        res = await eng.synthesize_async("你好世界", speed=1.0, pitch_shift=0.5, emotion="happy")
        assert res.samples.size == 2400
        assert res.engine_name == ENGINE_NAME_MOSS_NANO

        player = _StubPlayer(headless=True)
        svc = TTSService(synthesizer=eng, player=player, tts_tier="low", realtime=False)
        await svc.start()
        try:
            # Plain
            r1 = await svc.speak("你好世界", wait_done=True)
            assert r1["ok"] is True
            # Non-zero pitch_shift (forces buffered _synthesize_chunk path)
            svc.set_active_voice_profile(None, pitch_shift=1.5)
            r2 = await svc.speak("测试变调路径", wait_done=True)
            assert r2["ok"] is True
            # Non-normal speech_style (forces buffered _synthesize_chunk path)
            r3 = await svc.speak("测试风格路径", speech_style="tongue_out", wait_done=True)
            assert r3["ok"] is True
            # Rich text emotion tag (programmatic prosody path)
            r4 = await svc.speak("<情绪=开心>今天真不错", wait_done=True)
            assert r4["ok"] is True
        finally:
            await svc.close()

    # Unready MOSS fallback via OV2 path must not crash synthesize_async
    from unittest.mock import create_autospec

    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    fake_fb = create_autospec(OpenVoiceMixerTTSEngine, instance=True)
    fake_fb.synthesize.side_effect = lambda text, **_kw: SynthesizedAudio(
        samples=np.full(1200, 0.05, dtype=np.float32),
        sample_rate=22050,
        duration_sec=1200 / 22050.0,
        voice_id="v1",
        text=text,
        engine_name=ENGINE_NAME_FALLBACK,
    )
    fake_fb.close.return_value = None
    eng_unready = MossNanoTTSEngine(runtime_dir=tmp_path, legacy_fallback=fake_fb)
    with patch.object(
        eng_unready, "_resolve_status", return_value={"ready": False, "reason_zh": "未安装"}
    ):
        out = await eng_unready.synthesize_async("回退测试")
        assert out.samples.size > 0


# ---------------------------------------------------------------------------
# #3 & #12: Preview cache key includes repo identity & new MOSS/CV3 fields
# ---------------------------------------------------------------------------


def test_fix3_and_fix12_preview_cache_key_and_window_signature(tmp_path: Path) -> None:
    cfg_a = AudioConfig(
        tts_tier="high", tts_cosyvoice3_backend="vulkan", tts_cosyvoice3_chunk_tokens=50
    )
    cfg_b = AudioConfig(
        tts_tier="high", tts_cosyvoice3_backend="cpu", tts_cosyvoice3_chunk_tokens=50
    )
    cfg_c = AudioConfig(
        tts_tier="high", tts_cosyvoice3_backend="vulkan", tts_cosyvoice3_chunk_tokens=30
    )
    k_a = _build_preview_engine_cache_key(
        audio_config=cfg_a, models_dir=tmp_path, speed_multiplier=1.0, repo_dir=tmp_path / "r1"
    )
    k_b = _build_preview_engine_cache_key(
        audio_config=cfg_b, models_dir=tmp_path, speed_multiplier=1.0, repo_dir=tmp_path / "r1"
    )
    k_c = _build_preview_engine_cache_key(
        audio_config=cfg_c, models_dir=tmp_path, speed_multiplier=1.0, repo_dir=tmp_path / "r1"
    )
    k_repo2 = _build_preview_engine_cache_key(
        audio_config=cfg_a, models_dir=tmp_path, speed_multiplier=1.0, repo_dir=tmp_path / "r2"
    )
    assert k_a != k_b
    assert k_a != k_c
    assert k_a != k_repo2

    g1 = AudioConfig(tts_tier="low", tts_gpt_sovits_threads=0, tts_gpt_sovits_model_dir="")
    g2 = AudioConfig(tts_tier="low", tts_gpt_sovits_threads=4, tts_gpt_sovits_model_dir="")
    g3 = AudioConfig(tts_tier="low", tts_gpt_sovits_offline_dir=str(tmp_path / "weights"))
    g4 = AudioConfig(tts_tier="low", tts_gpt_sovits_code_dir=str(tmp_path / "repo"))
    g5 = AudioConfig(tts_tier="low", tts_gpt_sovits_python_exe=str(tmp_path / "python.exe"))
    g6 = AudioConfig(tts_tier="low", tts_gpt_sovits_pydeps_dir=str(tmp_path / "pydeps"))
    g7 = AudioConfig(tts_tier="medium", tts_gpt_sovits_gpu_backend="rocm")
    g8 = AudioConfig(tts_tier="low", tts_gpt_sovits_chunk_length=24)
    g9 = AudioConfig(tts_tier="low", tts_gpt_sovits_seed=777)
    g_variants = (g1, g2, g3, g4, g5, g6, g7, g8, g9)
    keys = [
        _build_preview_engine_cache_key(audio_config=c, models_dir=tmp_path, speed_multiplier=1.0)
        for c in g_variants
    ]
    assert len(set(keys)) == len(g_variants)

    from openvts_live.ui.window import OpenVTSMainWindow

    sigs = [
        OpenVTSMainWindow._build_tts_engine_signature(c)
        for c in (cfg_a, cfg_b, cfg_c, *g_variants)
    ]
    assert len(set(sigs)) == 3 + len(g_variants)


def test_fix3_preview_worker_and_cli_inject_repo_hooks(tmp_path: Path) -> None:
    sig = inspect.signature(_VoicePreviewWorker.__init__)
    assert "repo" in sig.parameters

    cli_src = Path("src/openvts_live/cli.py").read_text(encoding="utf-8")
    assert cli_src.count("tts_engine_hooks") >= 2 or (
        cli_src.count("icl_anchor_resolver=") >= 2
        and cli_src.count("moss_codes_resolver=") >= 2
    )


# ---------------------------------------------------------------------------
# #4: High CV3 preview worker produces icl_candidate for single plain text
# ---------------------------------------------------------------------------


def test_fix4_cv3_preview_worker_emits_icl_candidate(tmp_path: Path) -> None:
    from openvts_live.ui.widgets import voice_picker as vp_mod

    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path, language="ZH")
    raw = np.full(4800, 0.12, dtype=np.float32)

    def _fake_synth(text: str, **_kw: Any) -> SynthesizedAudio:
        return SynthesizedAudio(
            samples=raw.copy(),
            sample_rate=24000,
            duration_sec=0.2,
            voice_id="v1",
            text=text,
            engine_name=ENGINE_NAME_COSYVOICE3,
            raw_samples=raw.copy(),
            raw_sample_rate=24000,
        )

    pack = VoicePack(
        id="v1",
        name="高档测试",
        tracks=[_builtin_track("b1", 1.0)],
    )
    worker = _VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=True,
        audio_config=AudioConfig(tts_tier="high", tts_runtime_dir=str(tmp_path)),
        shared_engine=cv3,
        preview_text="大家好，欢迎来到今天的直播间。",
        use_engine_cache=False,
    )
    with (
        patch.object(cv3, "is_real_model_ready", return_value=True),
        patch.object(cv3, "synthesize", side_effect=_fake_synth),
        patch.object(vp_mod, "_has_cached_melotts_chinese", return_value=True),
    ):
        worker._run_wrapper()
    # Stage 7 invariant: GPT-SoVITS v2ProPlus is the SOLE voice designer;
    # non-GPT (CosyVoice3) preview output must NEVER be emitted as an ICL candidate.
    assert worker.icl_candidate is None
    assert "GPT-SoVITS" in worker.icl_candidate_blocked_reason


# ---------------------------------------------------------------------------
# #5 & #6: MOSS readiness/install + high CV3 requires OV2 bridge readiness
# ---------------------------------------------------------------------------


def test_fix5_and_fix6_readiness_and_packaging_contracts(tmp_path: Path) -> None:
    from openvts_live.storage.model_downloader import get_voice_model_readiness
    from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    install_valid_private_python(tmp_path)
    rt_dir = tmp_path / "data" / "tts_runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)

    cfg_low = AudioConfig(tts_tier="low", tts_runtime_dir=str(rt_dir))
    cfg_med = AudioConfig(tts_tier="medium", tts_runtime_dir=str(rt_dir))
    cfg_high = AudioConfig(tts_tier="high", tts_runtime_dir=str(rt_dir))

    # Only legacy MOSS/OV2 ready (GPT-SoVITS missing) -> low & medium MUST stay NOT ready!
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": False, "weights_ready": False, "code_ready": False},
        ),
        patch(
            "openvts_live.storage.moss_nano_assets.moss_nano_runtime_status",
            return_value={
                "ready": True,
                "encode_ready": True,
                "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
            },
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": True, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("low", cfg_low)[0] is False
        assert tts_tier_runtime_ready("medium", cfg_med)[0] is False
        gm = get_voice_model_readiness(tmp_path, tmp_path / "stt")
        assert gm["tts_ready"] is False

    # GPT-SoVITS ready -> low & medium ready even without legacy MOSS/OV2!
    with (
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False, "cosyvoice_ready": False},
        ),
    ):
        assert tts_tier_runtime_ready("low", cfg_low)[0] is True
        assert tts_tier_runtime_ready("medium", cfg_med)[0] is True
        gm_ok = get_voice_model_readiness(tmp_path, tmp_path / "stt")
        assert gm_ok["tts_ready"] is True

    # CV3 ready + Vulkan GPU available WITHOUT OV2 bridge:
    # - ZH/EN MUST report ready (legacy OV2 bridge is decoupled for ZH/EN).
    # - JP MUST stay degraded until legacy OV2 bridge is ready.
    # - ZH requesting Vulkan without Vulkan DLL MUST stay degraded (no fake GPU ready).
    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={
                "ready": True,
                "ggml_backend": "vulkan",
                "has_vulkan_dll": True,
            },
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False},
        ),
    ):
        cfg_high_zh = cfg_high.model_copy(update={"tts_language": "ZH"})
        ok_high_zh, _msg_high_zh = tts_tier_runtime_ready("high", cfg_high_zh)
        assert ok_high_zh is True

        cfg_high_en = cfg_high.model_copy(update={"tts_language": "EN"})
        ok_high_en, _msg_high_en = tts_tier_runtime_ready("high", cfg_high_en)
        assert ok_high_en is True

        cfg_high_jp = cfg_high.model_copy(update={"tts_language": "JP"})
        ok_high_jp, msg_high_jp = tts_tier_runtime_ready("high", cfg_high_jp)
        assert ok_high_jp is False
        assert "日语" in msg_high_jp or "JP" in msg_high_jp or "暂不支持" in msg_high_jp

    with (
        patch(
            "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
            return_value={
                "ready": True,
                "ggml_backend": "vulkan",
                "has_vulkan_dll": False,
            },
        ),
        patch(
            "openvts_live.storage.model_downloader.voicelab_runtime_status",
            return_value={"ready": False, "gpu_available": False},
        ),
    ):
        ok_high_nogpu, msg_high_nogpu = tts_tier_runtime_ready("high", cfg_high)
        assert ok_high_nogpu is False
        assert "VULKAN" in msg_high_nogpu or "CPU" in msg_high_nogpu

    # Launcher & release packaging must include moss-nano extras/modules (#5)
    launch_src = Path("scripts/launch_app.py").read_text(encoding="utf-8")
    build_src = Path("scripts/build_windows_release.py").read_text(encoding="utf-8")
    assert "moss-nano" in launch_src
    assert "onnxruntime" in launch_src
    assert "sentencepiece" in launch_src
    assert "moss-nano" in build_src
    assert "onnxruntime" in build_src
    assert "sentencepiece" in build_src


# ---------------------------------------------------------------------------
# #7: MOSS non-finalized mix LRU cache key includes recipe digest
# ---------------------------------------------------------------------------


def test_fix7_moss_mix_cache_key_tracks_recipe_digest(tmp_path: Path) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path, language="ZH")
    codec_dir = tmp_path / "codec"
    codec_dir.mkdir(parents=True, exist_ok=True)
    encode_calls = 0

    def _fake_encode(*_args: Any, **_kwargs: Any):
        nonlocal encode_calls
        encode_calls += 1
        return np.full((4, 4), encode_calls, dtype=np.int64), _make_moss_npz()

    from unittest.mock import create_autospec

    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    fake_legacy = create_autospec(OpenVoiceMixerTTSEngine, instance=True)
    fake_legacy.synthesize.side_effect = lambda text, **_kw: SynthesizedAudio(
        samples=np.full(2400, 0.1, dtype=np.float32),
        sample_rate=24000,
        duration_sec=0.1,
        voice_id="preview_voice",
        text=text,
        engine_name="openvoice_v2",
    )
    fake_legacy.close.return_value = None
    eng._legacy_fallback = fake_legacy
    eng._loaded_model_dir = tmp_path
    eng._codec_meta = {
        "sample_rate": 24000,
        "codec_config": {"num_quantizers": 16, "codebook_size": 1024},
    }
    eng._encoder_fp = {
        "digest": "e" * 64,
        "spec": {"num_quantizers": 16, "codebook_size": 1024},
    }

    pack_a = VoicePack(
        id="preview_voice",
        name="A",
        tracks=[_builtin_track("voice_a", 1.0)],
    )
    pack_b = VoicePack(
        id="preview_voice",
        name="B",
        tracks=[_builtin_track("voice_b", 1.0)],
    )
    with (
        patch.object(
            eng,
            "_ensure_meta_and_encoder_fp",
            return_value=(tmp_path, eng._codec_meta, eng._encoder_fp),
        ),
        patch.object(eng, "_encode_wav_to_codes", side_effect=_fake_encode),
    ):
        codes_1, hit_1 = eng._resolve_prompt_codes(voice_profile=pack_a, voice_id="preview_voice")
        codes_2, hit_2 = eng._resolve_prompt_codes(voice_profile=pack_a, voice_id="preview_voice")
        codes_3, hit_3 = eng._resolve_prompt_codes(voice_profile=pack_b, voice_id="preview_voice")
    assert hit_1 is False
    assert hit_2 is True
    assert hit_3 is False
    assert encode_calls == 2
    assert not np.array_equal(codes_1, codes_3)


# ---------------------------------------------------------------------------
# #8: Concurrent vector profile saves + GC preserve both spaces & files
# ---------------------------------------------------------------------------


def test_fix8_concurrent_anchor_vector_saves_do_not_drop_files(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    pack = VoicePack(
        id="voice_conc_1",
        name="并发测试",
        tracks=[_builtin_track("b1", 1.0)],
    )
    saved = repo.save_icl_anchor_to_voice_pack(
        pack,
        wav_bytes=_make_wav_bytes(),
        ref_text="你好，欢迎来到直播间。",
        sample_rate=24000,
        duration_sec=0.25,
        stability_mode="balanced",
    )
    anchor_digest = compute_anchor_recipe_digest(saved.icl_anchor, preprocess_version="v2")
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _save_cv3() -> None:
        try:
            barrier.wait(timeout=5)
            for i in range(6):
                repo.save_anchor_vector_profile(
                    saved.id,
                    engine_space=ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT,
                    payload=_make_gguf_payload(f"CV{i}".encode()),
                    model_version="cv3_test",
                    preprocess_version="v2",
                    expected_anchor_digest=anchor_digest,
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _save_moss() -> None:
        try:
            barrier.wait(timeout=5)
            for _i in range(6):
                repo.save_anchor_vector_profile(
                    saved.id,
                    engine_space=ENGINE_SPACE_MOSS_NANO_PROMPT_CODES,
                    payload=_make_moss_npz(),
                    model_version="moss_codec_v1",
                    preprocess_version="v2",
                    expected_anchor_digest=anchor_digest,
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_save_cv3)
    t2 = threading.Thread(target=_save_moss)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert errors == []

    reloaded = repo.get_voice_pack(saved.id)
    assert reloaded is not None
    profiles = reloaded.engine_vector_profiles or {}
    assert ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT in profiles
    assert ENGINE_SPACE_MOSS_NANO_PROMPT_CODES in profiles
    bdir = repo.voice_bundle_dir(saved.id)
    for sp in (ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT, ENGINE_SPACE_MOSS_NANO_PROMPT_CODES):
        rel = profiles[sp]["artifact_rel_path"]
        assert (bdir / rel).is_file()


# ---------------------------------------------------------------------------
# #9: UI ICL recipe digest includes built-in tracks & invalidates on edits
# ---------------------------------------------------------------------------


def test_fix9_builtin_track_recipe_digest_changes() -> None:
    p1 = VoicePack(
        id="v1",
        name="n",
        tracks=[_builtin_track("a", 0.6)],
    )
    p2 = VoicePack(
        id="v1",
        name="n",
        tracks=[_builtin_track("b", 0.6)],
    )
    p3 = VoicePack(
        id="v1",
        name="n",
        tracks=[_builtin_track("a", 0.9)],
    )
    assert compute_preset_recipe_digest(p1) != compute_preset_recipe_digest(p2)
    assert compute_preset_recipe_digest(p1) != compute_preset_recipe_digest(p3)

    vp_src = Path("src/openvts_live/ui/widgets/voice_picker.py").read_text(encoding="utf-8")
    assert "def _current_icl_recipe_digest" in vp_src
    # Must not silently skip built-in tracks by checking `!= VoiceTrackSourceType.FILES: continue`
    idx = vp_src.index("def _current_icl_recipe_digest")
    snippet = vp_src[idx : idx + 1000]
    assert "compute_preset_recipe_digest" in snippet


# ---------------------------------------------------------------------------
# #10: CV3 synthesize_stream fallback rules + verify P2 #3 _last_vector_path
# ---------------------------------------------------------------------------


def test_fix10_cv3_stream_fallback_rules_and_last_vector_path(tmp_path: Path) -> None:
    eng = CosyVoice3TTSEngine(runtime_dir=tmp_path, language="ZH")
    fake_fb = SynthesizedAudio(
        samples=np.full(1200, 0.08, dtype=np.float32),
        sample_rate=22050,
        duration_sec=1200 / 22050.0,
        voice_id="v1",
        text="你好",
        engine_name=ENGINE_NAME_FALLBACK,
        warnings=("OpenVoice V2 回退",),
    )

    # Case A: _ensure_native_worker() fails BEFORE any chunk is emitted -> fallback with warning
    with (
        patch.object(eng, "is_real_model_ready", return_value=True),
        patch.object(eng, "_ensure_native_worker", side_effect=RuntimeError("DLL load failed")),
        patch.object(eng, "_fallback_synthesize", return_value=fake_fb) as fb_mock,
    ):
        chunks = list(eng.synthesize_stream("你好[laughter]"))
    assert len(chunks) == 1
    assert chunks[0].is_final is True
    assert chunks[0].engine_name == ENGINE_NAME_FALLBACK
    assert any("回退" in w for w in chunks[0].warnings)
    assert fb_mock.called

    # Case B: user cancelled -> must NOT fall back
    with (
        patch.object(eng, "is_real_model_ready", return_value=True),
        patch.object(eng, "_ensure_native_worker", side_effect=RuntimeError("aborted")),
        patch.object(eng, "_fallback_synthesize", return_value=fake_fb) as fb_cancel,
    ):
        chunks_cancel = list(eng.synthesize_stream("你好", cancel_check=lambda: True))
    assert chunks_cancel == []
    assert not fb_cancel.called

    # Verify P2 #3: anchor persisted hit must sync _last_vector_path (zero HTTP)
    expected_vec = tmp_path / "expected_anchor.prompt_speech.gguf"
    expected_vec.write_bytes(b"GGUF_STUB")
    pack = VoicePack(
        id="v_anc",
        name="锚点",
        icl_anchor={
            "enabled": True,
            "sha256": "a" * 64,
            "ref_text": "测试",
            "ref_text_sha256": "b" * 64,
            "stability_mode": "balanced",
        },
        tracks=[_builtin_track("b1", 1.0)],
    )
    eng._anchor_vector_resolver = lambda _vp, _mv, _pv: (expected_vec, "ok")
    eng._last_vector_path = str(tmp_path / "stale_other.prompt_speech.gguf")
    gguf_path, rk, _dig, is_anc = eng._try_resolve_native_prompt(
        voice_profile=pack, reference_wav=None
    )
    assert is_anc is True
    assert rk == "persisted_vector"
    assert Path(gguf_path) == expected_vec.resolve()
    assert Path(eng._last_vector_path) == expected_vec.resolve()


# ---------------------------------------------------------------------------
# #11: AudioConfig source/offline/allow_http fields flow into installer configs
# ---------------------------------------------------------------------------


def test_fix11_audio_config_source_fields_mapped_to_installer(tmp_path: Path) -> None:
    audio_cfg = AudioConfig(
        tts_tier="high",
        tts_cosyvoice3_backend="cpu",
        tts_cosyvoice3_offline_dir=str(tmp_path / "c3_off"),
        tts_cosyvoice3_model_url="http://127.0.0.1:8080/model.gguf",
        tts_cosyvoice3_model_sha256="1" * 64,
        tts_cosyvoice3_allow_http=True,
        tts_moss_nano_base_url="http://127.0.0.1:8081",
        tts_moss_nano_offline_dir=str(tmp_path / "moss_off"),
        tts_moss_nano_allow_http=True,
    )
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="high",
        audio_config=audio_cfg,
    )
    env = worker._source_env_for_child({})
    c3_cfg = CosyVoice3SourceConfig.from_env_and_mapping({"mirror_mode": "auto"}, env=env)
    assert c3_cfg.ggml_backend == "cpu"
    assert c3_cfg.offline_dir == str(tmp_path / "c3_off")
    assert c3_cfg.model_url == "http://127.0.0.1:8080/model.gguf"
    assert c3_cfg.model_sha256 == "1" * 64
    assert c3_cfg.allow_insecure_http is True

    moss_cfg = MossNanoSourceConfig.from_env(
        base_url=env.get("OPENVTS_MOSS_NANO_BASE_URL", ""),
        offline_dir=env.get("OPENVTS_MOSS_NANO_OFFLINE_DIR", ""),
        allow_insecure_http=env.get("OPENVTS_MOSS_NANO_ALLOW_HTTP", "") == "1",
    )
    assert moss_cfg.base_url == "http://127.0.0.1:8081"
    assert moss_cfg.offline_dir == str(tmp_path / "moss_off")
    assert moss_cfg.allow_insecure_http is True

    # Without opt-in, plain HTTP must still be rejected
    strict_cfg = MossNanoSourceConfig(base_url="http://127.0.0.1:8081", allow_insecure_http=False)
    with pytest.raises(ValueError, match="HTTP"):
        strict_cfg.candidate_urls_for(
            SimpleNamespace(
                subdir="MOSS-TTS-Nano-100M-ONNX",
                filename="tokenizer.model",
                repo_id="r",
                revision="rev",
                size_bytes=1,
                sha256="a" * 64,
                required_for_live=True,
                required_for_encode=False,
            )  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# MeloTTS Chinese short-question double-split helper regression
# ---------------------------------------------------------------------------


def test_fix_melotts_zh_split_preserves_question_and_bounds_long_text() -> None:
    from openvts_live.tts.voicemixer_engine import split_text_for_voicemixer

    short_q = "桌子上这只橙色的杯子，是谁的？"
    pieces = split_text_for_voicemixer(short_q)
    assert pieces == ["桌子上这只橙色的杯子，是谁的？"]

    short_q2 = "明天早上天气预报说有小雨，你带伞了吗？"
    assert split_text_for_voicemixer(short_q2) == [short_q2]

    long_p = (
        "刚才聊完了新版本的主要改动，接下来咱们看看现场演示的效果，大家有什么想问的都可以发在弹幕里。"
        "如果有卡顿或者听不清的地方，也麻烦随时告诉我好吗？"
    )
    long_pieces = split_text_for_voicemixer(long_p, max_chars=80)
    assert len(long_pieces) == 2
    assert long_pieces[0].endswith("。")
    assert long_pieces[1].endswith("？")
    assert "".join(long_pieces) == long_p

    # Non-empty sentence without strong punctuation longer than max_chars still splits boundedly
    no_strong = "甲" * 40 + "，" + "乙" * 40 + "，" + "丙" * 40
    bounded = split_text_for_voicemixer(no_strong, max_chars=60)
    assert len(bounded) >= 2
    assert all(len(p) <= 60 for p in bounded)


@pytest.mark.asyncio
async def test_fix_service_does_not_soft_cancel_after_normal_stream_completion() -> None:
    """Regression caught during Stage 4 real CV3 capture: completed utterance must not stop next."""

    class _StreamSynth:
        def __init__(self) -> None:
            self.soft_cancels = 0

        def supports_incremental_streaming(self, **_kw: Any) -> bool:
            return True

        def synthesize_stream(self, _text: str, **_kw: Any):
            yield SimpleNamespace(
                samples=np.full(1200, 0.05, dtype=np.float32),
                sample_rate=24000,
                chunk_index=0,
                elapsed_sec=0.01,
                is_final=True,
                truncated=False,
                engine_name=ENGINE_NAME_COSYVOICE3,
                warnings=(),
            )

        def soft_cancel_inflight(self) -> None:
            self.soft_cancels += 1

    synth = _StreamSynth()
    svc = TTSService(
        synthesizer=synth,  # type: ignore[arg-type]
        player=_StubPlayer(headless=True),
        tts_tier="high",
        realtime=False,
    )
    await svc.start()
    try:
        r1 = await svc.speak("你好世界", wait_done=True)
        r2 = await svc.speak("第二句话", wait_done=True)
        assert r1["ok"] is True and r1["completed"] is True
        assert r2["ok"] is True and r2["completed"] is True
        assert synth.soft_cancels == 0
    finally:
        await svc.close()


def test_fix_cv3_single_wav_track_uses_track_reference_text(tmp_path: Path) -> None:
    """Single WAV track without icl_anchor must honor its own reference_text."""
    wav_path = tmp_path / "single.wav"
    wav_path.write_bytes(_make_wav_bytes())
    eng = CosyVoice3TTSEngine(runtime_dir=tmp_path, language="ZH")
    pack = VoicePack(
        id="v_single",
        name="单轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav_path)],
                reference_text="自定义参考文本。",
                weight=1.0,
                denoise=False,
            )
        ],
    )
    resolved_wav, resolved_pt, kind, used_bridge = eng._resolve_reference_wav_and_text(
        voice_profile=pack,
        voice_id=None,
        reference_wav=None,
        prompt_text=None,
        language="ZH",
    )
    assert resolved_wav.is_file()
    assert kind == "single_wav_track"
    assert used_bridge is False
    assert resolved_pt == "自定义参考文本。"
