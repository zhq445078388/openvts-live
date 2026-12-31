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
# #2: TTSService missing-attr guard
# ---------------------------------------------------------------------------


def test_fix2_service_supports_kwarg_guards_missing_synthesize_async() -> None:
    class _BareSynth:
        pass

    svc = TTSService(synthesizer=_BareSynth(), player=_StubPlayer())  # type: ignore[arg-type]
    assert svc._synthesizer_supports_kwarg("emotion") is False
    assert svc._synthesizer_supports_kwarg("cancel_check") is False


# ---------------------------------------------------------------------------
# #3 & #12: Preview cache key includes repo identity & new CV3 fields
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
    ):
        worker._run_wrapper()
    # Stage 7 invariant: GPT-SoVITS v2ProPlus is the SOLE voice designer;
    # non-GPT (CosyVoice3) preview output must NEVER be emitted as an ICL candidate.
    assert worker.icl_candidate is None
    assert "GPT-SoVITS" in worker.icl_candidate_blocked_reason


# ---------------------------------------------------------------------------
# #5 & #6: MOSS readiness/install + high CV3 requires OV2 bridge readiness
# ---------------------------------------------------------------------------


def test_fix5_and_fix6_readiness_and_packaging_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage.model_downloader import get_voice_model_readiness
    from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
            patch_gpu_hardware,
        )

    patch_gpu_hardware(monkeypatch, vendor="AMD")
    install_valid_private_python(tmp_path)
    install_fake_gpu_torch_for_host(tmp_path)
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

    # Launcher & release packaging must omit retired moss-nano extra
    launch_src = Path("scripts/launch_app.py").read_text(encoding="utf-8")
    build_src = Path("scripts/build_windows_release.py").read_text(encoding="utf-8")
    assert "moss-nano" not in launch_src
    assert "moss-nano" not in build_src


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

    # Without opt-in, plain HTTP must still be rejected
    from openvts_live.storage.cosyvoice3_assets import (
        CosyVoice3ValidationError,
        _validate_download_url,
    )

    with pytest.raises(CosyVoice3ValidationError, match="http"):
        _validate_download_url("http://127.0.0.1:8080/model.gguf", allow_insecure_http=False)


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
