"""Comprehensive Round 2 regression tests covering all Review P1 (6) & P2 (13) fixes."""

from __future__ import annotations

import asyncio
import json
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.tts.capabilities import TTS_CAPABILITIES
from openvts_live.tts.cosyvoice_engine import (
    COSYVOICE_CHUNK_SILENCE_SEC,
    COSYVOICE_REQUIRED_MODEL_FILES,
    DEFAULT_PROMPT_TEXT_EN,
    ENGINE_NAME_COSYVOICE2,
    SPEAKER_ONLY_KEYS,
    CosyVoiceTTSEngine,
    _extract_speech_numpy,
    apply_local_wetext_frontend,
    apply_onnxruntime_provider_shim,
    is_cosyvoice_runtime_ready,
)
from openvts_live.tts.cosyvoice_prosody import (
    EMOTION_ALIASES,
    build_cosyvoice_instruction,
    clamp_emotion_intensity,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.gpu_runtime import (
    GLOBAL_TTS_ENGINE_LOCK,
    get_shared_cuda_stream_context,
)
from openvts_live.tts.rich_text import (
    _EMOTION_ALIASES as RT_EMOTION_ALIASES,
)
from openvts_live.tts.rich_text import (
    _effective_segment_params,
    parse_rich_text,
    synthesize_rich_text_async,
)
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import _GLOBAL_ENGINE_LOCK


def _make_complete_cosyvoice_runtime(root: Path) -> tuple[Path, Path]:
    src = root / "src" / "CosyVoice"
    (src / "cosyvoice" / "cli").mkdir(parents=True)
    (src / "cosyvoice" / "cli" / "cosyvoice.py").write_text("# stub\n", encoding="utf-8")
    matcha_marker = src / "third_party" / "Matcha-TTS" / "matcha" / "utils" / "utils.py"
    matcha_marker.parent.mkdir(parents=True)
    matcha_marker.write_text("# stub\n", encoding="utf-8")

    model = root / "models" / "CosyVoice2-0.5B"
    model.mkdir(parents=True)
    for fname in COSYVOICE_REQUIRED_MODEL_FILES:
        (model / fname).write_bytes(b"stub")
    (model / "CosyVoice-BlankEN").mkdir()
    return src, model


# ---------------------------------------------------------------------------
# P1-1: UI install worker passes -WithCosyVoice & release stages script
# ---------------------------------------------------------------------------


def test_p1_1_install_worker_and_release_staging() -> None:
    from openvts_live.ui.widgets.settings_dialog import _VoiceLabInstallWorker

    w_low = _VoiceLabInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        device_mode="cpu",
        with_cosyvoice=False,
    )
    cmd_low = w_low._build_command(Path("C:/app/bootstrap_voicelab.ps1"), "C:/py/python.exe")
    assert "-WithCosyVoice" not in cmd_low

    w_high = _VoiceLabInstallWorker(
        runtime_dir="C:/rt",
        python_exe="C:/py/python.exe",
        cancel_event=threading.Event(),
        device_mode="gpu",
        with_cosyvoice=True,
    )
    cmd_high = w_high._build_command(Path("C:/app/bootstrap_voicelab.ps1"), "C:/py/python.exe")
    assert "-WithCosyVoice" in cmd_high
    assert "-DeviceMode" in cmd_high and "gpu" in cmd_high

    build_src = Path("scripts/build_windows_release.py").read_text(encoding="utf-8")
    assert build_src.count("bootstrap_cosyvoice.ps1") >= 4


# ---------------------------------------------------------------------------
# P1-2: instruct2 reuses cached speaker-only tensors, updates instruction tokens
# ---------------------------------------------------------------------------


def test_p1_2_instruct2_caches_speaker_tensors_and_refreshes_instruction(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), np.sin(np.linspace(0, 100, 24000)).astype(np.float32) * 0.2, 24000)

    class _SpyFrontend:
        def __init__(self) -> None:
            self.spk2info: dict[str, Any] = {}
            self.device = torch.device("cpu")
            self.prompt_extractions = 0

        def _extract_text_token(self, text: str):
            tok = torch.tensor([[ord(c) % 1000 for c in text[:16]] or [0]], dtype=torch.int32)
            return tok, torch.tensor([tok.shape[1]], dtype=torch.int32)

        def text_normalize(self, text: str, split: bool = True, text_frontend: bool = True):
            _ = (split, text_frontend)
            return [text]

    class _SpyInnerModel:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.tts_speech_token_dict: dict[str, Any] = {}
            self.llm_end_dict: dict[str, Any] = {}
            self.hift_cache_dict: dict[str, Any] = {}
            self.tts_calls: list[dict[str, Any]] = []

        def tts(self, **kwargs: Any):
            self.tts_calls.append(kwargs)
            yield {"tts_speech": torch.ones((1, 2400), dtype=torch.float32) * 0.1}

    class _RealisticCosy:
        def __init__(self) -> None:
            self.sample_rate = 24000
            self.frontend = _SpyFrontend()
            self.model = _SpyInnerModel()
            self.add_spk_calls = 0
            self.raw_instruct2_calls = 0

        def add_zero_shot_spk(self, prompt_text: str, prompt_wav: str, cache_key: str) -> bool:
            _ = (prompt_text, prompt_wav)
            self.add_spk_calls += 1
            self.frontend.prompt_extractions += 1
            t_tok, t_len = self.frontend._extract_text_token(prompt_text)
            self.frontend.spk2info[cache_key] = {
                "prompt_text": t_tok,
                "prompt_text_len": t_len,
                "llm_prompt_speech_token": torch.ones((1, 4), dtype=torch.int32),
                "llm_prompt_speech_token_len": torch.tensor([4], dtype=torch.int32),
                "flow_prompt_speech_token": torch.ones((1, 4), dtype=torch.int32),
                "flow_prompt_speech_token_len": torch.tensor([4], dtype=torch.int32),
                "prompt_speech_feat": torch.ones((1, 8, 80), dtype=torch.float32),
                "prompt_speech_feat_len": torch.tensor([8], dtype=torch.int32),
                "llm_embedding": torch.ones((1, 192), dtype=torch.float32),
                "flow_embedding": torch.ones((1, 192), dtype=torch.float32),
            }
            return True

        def inference_zero_shot(
            self, tts_text: str, prompt_text: str, prompt_wav: str,
            zero_shot_spk_id: str = "", stream: bool = False, speed: float = 1.0,
        ):
            _ = (prompt_text, prompt_wav, stream, speed)
            yield {"tts_speech": torch.ones((1, 2400), dtype=torch.float32) * 0.1}

        def inference_instruct2(self, *_a: Any, **_kw: Any):
            self.raw_instruct2_calls += 1
            raise AssertionError("Must use cached speaker tensors, not raw inference_instruct2")

    model = _RealisticCosy()
    eng = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="cpu", backend_model=model)

    eng.synthesize("第一句", reference_wav=ref_wav, emotion="happy", emotion_intensity=0.2)
    eng.synthesize("第二句", reference_wav=ref_wav, emotion="angry", emotion_intensity=0.9)
    eng.synthesize("第三句", reference_wav=ref_wav, emotion="neutral")

    # Extraction happened ONCE across all 3 utterances!
    assert model.add_spk_calls == 1
    assert model.frontend.prompt_extractions == 1
    assert model.raw_instruct2_calls == 0
    assert len(model.model.tts_calls) == 2

    c0, c1 = model.model.tts_calls[0], model.model.tts_calls[1]
    assert "llm_prompt_speech_token" not in c0
    assert "llm_prompt_speech_token_len" not in c0
    assert all(k in c0 for k in SPEAKER_ONLY_KEYS)
    assert not torch.equal(c0["prompt_text"], c1["prompt_text"])

    # Persisted .spk.pt was written and is reused across a fresh engine instance.
    pt_files = list((tmp_path / "cosyvoice_refs").glob("*.spk.pt"))
    assert len(pt_files) == 1

    model2 = _RealisticCosy()
    eng2 = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="cpu", backend_model=model2)
    eng2.synthesize("重启后复用", reference_wav=ref_wav, emotion="gentle", emotion_intensity=0.8)
    assert model2.add_spk_calls == 0
    assert len(model2.model.tts_calls) == 1


# ---------------------------------------------------------------------------
# P1-3: Shared process-global CUDA stream reused per device
# ---------------------------------------------------------------------------


def test_p1_3_shared_cuda_stream_context_reuses_stream() -> None:
    created: list[Any] = []
    wrapped: list[Any] = []

    class _FakeStream:
        def __init__(self, dev: Any) -> None:
            self.dev = dev
            created.append(self)

    fake_torch = SimpleNamespace(
        device=lambda d: d,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            Stream=_FakeStream,
            stream=lambda s: wrapped.append(s) or s,
        ),
    )
    s1 = get_shared_cuda_stream_context("cuda:99", torch_module=fake_torch)
    s2 = get_shared_cuda_stream_context("cuda:99", torch_module=fake_torch)
    assert s1 is s2
    assert len(created) == 1


# ---------------------------------------------------------------------------
# P1-4: Partial local wetext FST support & no-op missing language
# ---------------------------------------------------------------------------


def test_p1_4_partial_wetext_fsts_supported(tmp_path: Path) -> None:
    wt_dir = tmp_path / "wetext"
    zh = wt_dir / "zh" / "tn"
    zh.mkdir(parents=True)
    (zh / "tagger.fst").write_bytes(b"fst")
    (zh / "verbalizer.fst").write_bytes(b"fst")

    class _FakeNorm:
        def __init__(self, **kw: Any) -> None:
            self.lang = kw.get("lang")

        def normalize(self, text: str) -> str:
            return f"[{self.lang}]{text}"

    fake_model = SimpleNamespace(frontend=SimpleNamespace(text_frontend=""))
    assert (
        apply_local_wetext_frontend(
            fake_model, wt_dir, wetext_mod=SimpleNamespace(Normalizer=_FakeNorm)
        )
        is True
    )
    assert fake_model.frontend.text_frontend == "wetext"
    assert fake_model.frontend.zh_tn_model.normalize("123") == "[zh]123"
    assert fake_model.frontend.en_tn_model.normalize("hello") == "hello"


# ---------------------------------------------------------------------------
# P1-5: Honest capabilities + EN prompt/instruction + JP safe delegation
# ---------------------------------------------------------------------------


def test_p1_5_language_contract_en_and_jp_fallback(tmp_path: Path) -> None:
    assert TTS_CAPABILITIES["high"].supported_languages == ("ZH", "EN")
    assert TTS_CAPABILITIES["low"].supported_languages == ("ZH", "EN")
    assert TTS_CAPABILITIES["medium"].supported_languages == ("ZH", "EN")

    en_inst = build_cosyvoice_instruction(emotion="happy", intensity=0.9, language="EN")
    assert en_inst is not None
    assert "cheerful" in en_inst.lower()
    assert en_inst.endswith("<|endofprompt|>")

    fb_calls: list[dict[str, Any]] = []

    class _FakeFB:
        language = "JP"

        def synthesize(self, text: str, **kw: Any) -> SynthesizedAudio:
            fb_calls.append({"text": text, **kw})
            return SynthesizedAudio(
                samples=np.ones(800, dtype=np.float32) * 0.1,
                sample_rate=22050,
                duration_sec=800 / 22050,
                text=text,
                engine_name="openvoice-v2-melo",
            )

        def set_language(self, lang: str) -> None:
            self.language = lang

        def close(self) -> None:
            pass

    model_calls = 0

    class _NeverCalledModel:
        sample_rate = 24000
        frontend = SimpleNamespace(spk2info={})

        def add_zero_shot_spk(self, *_a: Any):
            nonlocal model_calls
            model_calls += 1

        def inference_zero_shot(self, *_a: Any, **_kw: Any):
            nonlocal model_calls
            model_calls += 1
            return iter(())

    eng_jp = CosyVoiceTTSEngine(
        runtime_dir=tmp_path,
        language="JP",
        device="cpu",
        backend_model=_NeverCalledModel(),
        fallback_engine=_FakeFB(),
    )
    res_jp = eng_jp.synthesize("こんにちは2025年")
    assert res_jp.engine_name == "synthetic-fallback"
    assert res_jp.samples.size == 0
    assert "日语" in res_jp.synthesis_mode_detail
    assert model_calls == 0
    assert len(fb_calls) == 0

    eng_en = CosyVoiceTTSEngine(runtime_dir=tmp_path, language="EN", device="cpu")
    assert eng_en.default_prompt_text == DEFAULT_PROMPT_TEXT_EN


# ---------------------------------------------------------------------------
# P1-6: Shared readiness check, corrupted cache regen, >30s trim, error fallback
# ---------------------------------------------------------------------------


def test_p1_6_readiness_corrupted_cache_trim_and_error_fallback(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    ready, src_ok, model_ok = is_cosyvoice_runtime_ready(rt)
    assert not ready and not src_ok and not model_ok

    src, model = _make_complete_cosyvoice_runtime(rt)
    assert is_cosyvoice_runtime_ready(rt) == (True, True, True)
    st = voicelab_runtime_status(rt)
    assert st["legacy_cosyvoice2_ready"] is True
    assert st["cosyvoice3_ready"] is False

    # Missing campplus.onnx MUST mark runtime unready.
    (model / "campplus.onnx").unlink()
    assert is_cosyvoice_runtime_ready(rt) == (False, True, False)
    assert voicelab_runtime_status(rt)["legacy_cosyvoice2_ready"] is False
    (model / "campplus.onnx").write_bytes(b"stub")

    # Missing Matcha-TTS marker MUST mark source unready.
    matcha_marker = src / "third_party" / "Matcha-TTS" / "matcha" / "utils" / "utils.py"
    matcha_marker.unlink()
    assert is_cosyvoice_runtime_ready(rt) == (False, False, True)
    matcha_marker.write_text("# stub\n", encoding="utf-8")

    # Corrupted cached WAV/JSON auto-regenerates atomically.
    refs = rt / "cosyvoice_refs"
    refs.mkdir(parents=True)
    bridge_calls = 0

    class _Bridge:
        def synthesize(self, text: str, **_kw: Any) -> SynthesizedAudio:
            nonlocal bridge_calls
            bridge_calls += 1
            return SynthesizedAudio(
                samples=np.ones(22050, dtype=np.float32) * 0.1,
                sample_rate=22050,
                duration_sec=1.0,
                text=text,
                engine_name="openvoice-v2-melo",
            )

        def close(self) -> None:
            pass

    class _BoomOnInferModel:
        sample_rate = 24000
        frontend = SimpleNamespace(spk2info={})

        def add_zero_shot_spk(self, *_a: Any):
            self.frontend.spk2info[_a[2]] = {"ok": True}

        def inference_zero_shot(self, *_a: Any, **_kw: Any):
            raise RuntimeError("simulated CUDA boom")

    class _FB:
        def synthesize(self, text: str, **_kw: Any) -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.ones(1000, dtype=np.float32) * 0.1,
                sample_rate=22050,
                duration_sec=1000 / 22050,
                text=text,
                engine_name="openvoice-v2-melo",
            )

        def close(self) -> None:
            pass

    eng = CosyVoiceTTSEngine(
        runtime_dir=rt,
        device="cpu",
        backend_model=_BoomOnInferModel(),
        fallback_engine=_FB(),
        reference_synthesizer_factory=_Bridge,
    )
    fp, _ = eng._voice_fingerprint(None, "melo_zh_ZH", eng.default_prompt_text, language="ZH")
    (refs / f"{fp}.wav").write_bytes(b"CORRUPT" * 30)
    (refs / f"{fp}.json").write_text("{bad json", encoding="utf-8")

    # Corrupted cache gets regenerated AND simulated inference error falls back to OpenVoice!
    res = eng.synthesize("测试异常回退", voice_id="melo_zh_ZH")
    assert bridge_calls == 1
    assert json.loads((refs / f"{fp}.json").read_text(encoding="utf-8"))["fingerprint"] == fp
    assert res.engine_name == "openvoice-v2-melo"
    assert "回退" in res.synthesis_mode_detail

    # >30s reference WAV gets trimmed cleanly to <=28s.
    long_wav = tmp_path / "long35s.wav"
    sf.write(str(long_wav), np.zeros(35 * 16000, dtype=np.float32), 16000)
    resolved_ref, _key = eng._resolve_reference_wav(
        voice_profile=None,
        voice_id=None,
        reference_wav=long_wav,
        prompt_text=eng.default_prompt_text,
    )
    info = sf.info(str(resolved_ref))
    assert info.duration <= 28.5


# ---------------------------------------------------------------------------
# P2-1, P2-2, P2-3, P2-4, P2-5, P2-6, P2-8, P2-9, P2-13
# ---------------------------------------------------------------------------


def test_p2_1_stream_no_silence_and_speed_fallback(tmp_path: Path) -> None:
    chunks = [
        {"tts_speech": np.ones(1000, dtype=np.float32) * 0.2},
        {"tts_speech": np.ones(1000, dtype=np.float32) * 0.2},
    ]
    joined_stream = _extract_speech_numpy(iter(chunks), 24000, join_silence_sec=0.0)
    assert joined_stream.size == 2000

    joined_non_stream = _extract_speech_numpy(
        iter(chunks), 24000, join_silence_sec=COSYVOICE_CHUNK_SILENCE_SEC
    )
    assert joined_non_stream.size == 2000 + int(round(COSYVOICE_CHUNK_SILENCE_SEC * 24000))

    seen_stream: list[bool] = []

    class _StreamSpyModel:
        sample_rate = 24000
        frontend = SimpleNamespace(spk2info={})

        def add_zero_shot_spk(self, *_a: Any):
            self.frontend.spk2info[_a[2]] = {"ok": True}

        def inference_zero_shot(
            self, _t: str, _pt: str, _pw: str, zero_shot_spk_id: str = "",
            stream: bool = False, speed: float = 1.0,
        ):
            _ = (zero_shot_spk_id, speed)
            seen_stream.append(stream)
            yield {"tts_speech": np.ones(1200, dtype=np.float32) * 0.2}

    eng = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="cpu", backend_model=_StreamSpyModel())
    ref = tmp_path / "r.wav"
    sf.write(str(ref), np.zeros(24000, dtype=np.float32), 24000)
    eng.synthesize("加速流式测试", reference_wav=ref, stream=True, speed=1.3)
    assert seen_stream[-1] is False


def test_p2_2_p2_3_native_emotion_skips_double_dsp_and_alias_parity() -> None:
    # P2-3: 平静 maps to calm consistently.
    assert EMOTION_ALIASES["平静"] == "calm"
    assert RT_EMOTION_ALIASES["平静"] == "calm"

    # P2-2: VTS cue receives inline intensity 0.9 instead of fixed 0.78.
    segs = parse_rich_text("<情绪=开心:0.9>太棒啦！</>")
    cues = [s for s in segs if s.kind == "cue"]
    assert len(cues) == 1
    assert cues[0].cue_intensity == pytest.approx(0.9)

    # P2-2: apply_emotion_prosody=False prevents double volume/speed/pitch modulation.
    text_seg = next(s for s in segs if s.kind == "text")
    vol_native, spd_native, pitch_native, _, stress_native = _effective_segment_params(
        text_seg.style,
        base_speed=1.0,
        base_pitch_shift=0.0,
        base_speech_style="normal",
        apply_emotion_prosody=False,
    )
    assert vol_native == pytest.approx(1.0)
    assert spd_native == pytest.approx(1.0)
    assert pitch_native == pytest.approx(0.0)
    assert stress_native is False

    vol_legacy, spd_legacy, pitch_legacy, _, _ = _effective_segment_params(
        text_seg.style,
        base_speed=1.0,
        base_pitch_shift=0.0,
        base_speech_style="normal",
        apply_emotion_prosody=True,
    )
    assert vol_legacy > 1.0 and spd_legacy > 1.0 and pitch_legacy > 0.0

    # End-to-end check with native-emotion synth: pitch_shift passed is 0.0.
    captured: list[dict[str, Any]] = []

    class _NativeSynth:
        async def synthesize_async(
            self, text: str, *, speed: float = 1.0, pitch_shift: float = 0.0,
            emotion: str | None = None, emotion_intensity: float | None = None, **_kw: Any,
        ) -> SynthesizedAudio:
            captured.append(
                {
                    "text": text,
                    "speed": speed,
                    "pitch_shift": pitch_shift,
                    "emotion": emotion,
                    "emotion_intensity": emotion_intensity,
                }
            )
            return SynthesizedAudio(
                samples=np.ones(2400, dtype=np.float32) * 0.2,
                sample_rate=24000,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE2,
            )

    asyncio.run(synthesize_rich_text_async(_NativeSynth(), "<情绪=开心:0.9>你好</>"))
    assert captured[0]["pitch_shift"] == pytest.approx(0.0)
    assert captured[0]["speed"] == pytest.approx(1.0)
    assert captured[0]["emotion"] == "happy"
    assert captured[0]["emotion_intensity"] == pytest.approx(0.9)


def test_p2_4_p2_5_p2_9_service_payload_intensity_nan_and_shared_lock() -> None:
    from openvts_live.tts import cosyvoice_engine as cv_mod

    assert _GLOBAL_ENGINE_LOCK is not GLOBAL_TTS_ENGINE_LOCK
    assert cv_mod.GLOBAL_TTS_ENGINE_LOCK is GLOBAL_TTS_ENGINE_LOCK
    assert clamp_emotion_intensity(float("nan")) == pytest.approx(0.7)

    class _MaybeBoomSynth:
        def __init__(self) -> None:
            self.fail = False

        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            if self.fail:
                raise RuntimeError("boom")
            return SynthesizedAudio(
                samples=np.ones(2400, dtype=np.float32) * 0.2,
                sample_rate=24000,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE2,
            )

    async def _run() -> None:
        synth = _MaybeBoomSynth()
        svc = TTSService(synth, realtime=False, tts_tier="high")

        ok_res = await svc.speak("完成", emotion="happy", emotion_intensity=0.88, wait_done=True)
        assert ok_res["emotion_intensity"] == pytest.approx(0.88)

        nan_res = await svc.speak(
            "NaN", emotion="happy", emotion_intensity=float("nan"), wait_done=True
        )
        assert nan_res["emotion_intensity"] == pytest.approx(0.7)

        synth.fail = True
        err_res = await svc.speak("失败", emotion="sad", emotion_intensity=0.33, wait_done=True)
        assert err_res["status"] == "error"
        assert err_res["emotion_intensity"] == pytest.approx(0.33)

        # Queued drain carries emotion_intensity.
        fut = asyncio.get_running_loop().create_future()
        from openvts_live.tts.service import _UtteranceRequest

        svc._queue.append(
            _UtteranceRequest(
                utterance_id="utt_q",
                text="queued",
                emotion="calm",
                emotion_intensity=0.45,
                voice=None,
                speed=1.0,
                speech_style="normal",
                interrupt=False,
                generation=svc._generation,
                done_future=fut,
                enqueued_at=0.0,
            )
        )
        svc._drain_queue("interrupted")
        drained = await fut
        assert drained["emotion_intensity"] == pytest.approx(0.45)
        await svc.close()

    asyncio.run(_run())


def test_p2_6_onnx_shim_forces_cpu_on_rocm_and_tunes_threads() -> None:
    seen: list[dict[str, Any]] = []

    class _FakeOpts:
        def __init__(self) -> None:
            self.intra_op_num_threads = 1

    class _FakeSession:
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            seen.append(
                {
                    "path": path,
                    "providers": providers,
                    "threads": getattr(sess_options, "intra_op_num_threads", None),
                }
            )

    fake_ort = types.SimpleNamespace(
        InferenceSession=_FakeSession,
        SessionOptions=_FakeOpts,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert apply_onnxruntime_provider_shim(fake_ort, backend="rocm", intra_op_threads=6) is True
    fake_ort.InferenceSession("speech_tokenizer_v2.onnx", providers=["CUDAExecutionProvider"])
    assert seen[-1]["providers"] == ["CPUExecutionProvider"]
    assert seen[-1]["threads"] == 6


def test_p2_8_p2_9_p2_13_missing_file_punct_only_and_generator_cleanup(tmp_path: Path) -> None:
    # P2-8: Missing custom voice file raises FileNotFoundError instead of silently falling back.
    missing_vp = VoicePack(
        id="vp_missing",
        name="缺失",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(tmp_path / "does_not_exist.wav")],
                weight=1.0,
            )
        ],
    )

    class _StubModel:
        sample_rate = 24000
        frontend = SimpleNamespace(spk2info={})
        model = SimpleNamespace(
            lock=threading.Lock(),
            tts_speech_token_dict={},
            llm_end_dict={},
            hift_cache_dict={},
        )

        def add_zero_shot_spk(self, *_a: Any):
            self.frontend.spk2info[_a[2]] = {"ok": True}

        def inference_zero_shot(self, *_a: Any, **_kw: Any):
            self.model.tts_speech_token_dict["leaked_uuid"] = [1, 2, 3]
            self.model.llm_end_dict["leaked_uuid"] = False
            self.model.hift_cache_dict["leaked_uuid"] = None
            yield {"tts_speech": np.ones(100, dtype=np.float32) * 0.1}
            raise RuntimeError("mid-stream abort")

    eng = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="cpu", backend_model=_StubModel())
    with pytest.raises(FileNotFoundError):
        eng.synthesize("测试缺失音色", voice_profile=missing_vp)

    # P2-9: Punctuation-only text returns clean no-op without error audio.
    noop = eng.synthesize("...！！？？")
    assert noop.samples.size == 0
    assert noop.engine_name == ENGINE_NAME_COSYVOICE2

    # P2-13: Generator abort prunes leaked session UUID keys.
    ref = tmp_path / "r.wav"
    sf.write(str(ref), np.zeros(24000, dtype=np.float32), 24000)
    res = eng.synthesize("触发中断清理", reference_wav=ref)
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert eng._model.model.tts_speech_token_dict == {}
    assert eng._model.model.llm_end_dict == {}
    assert eng._model.model.hift_cache_dict == {}

    # Generator close() is called even on consumer exception.
    closed_flag = False

    def _boom_gen():
        nonlocal closed_flag
        try:
            yield {"tts_speech": np.ones(50, dtype=np.float32)}
            raise RuntimeError("boom")
        finally:
            closed_flag = True

    with pytest.raises(RuntimeError):
        _extract_speech_numpy(_boom_gen(), 24000)
    assert closed_flag is True


# ---------------------------------------------------------------------------
# P2-R1: bootstrap_cosyvoice.ps1 skip check matches all 6 required files + dir
# ---------------------------------------------------------------------------


def test_p2_r1_bootstrap_cosyvoice_skip_check_and_ast() -> None:
    import shutil
    import subprocess

    from openvts_live.tts.cosyvoice_engine import COSYVOICE_REQUIRED_MODEL_DIRS

    ps1 = Path("scripts/bootstrap_cosyvoice.ps1")
    text = ps1.read_text(encoding="utf-8")

    # Skip check must cover all 6 required files and CosyVoice-BlankEN dir.
    for fname in COSYVOICE_REQUIRED_MODEL_FILES:
        assert fname in text, f"Missing required model file check: {fname}"
    for dname in COSYVOICE_REQUIRED_MODEL_DIRS:
        assert dname in text, f"Missing required model dir check: {dname}"
    assert "MissingModelItems" in text
    assert "repairing via ModelScope" in text

    # Parse cleanly with PowerShell AST parser (0 errors).
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if pwsh is not None:
        parse_cmd = (
            f"$tokens=$null; $errs=$null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile("
            f"'{ps1.resolve()}', [ref]$tokens, [ref]$errs) | Out-Null; "
            f"if ($errs.Count -gt 0) "
            f"{{ $errs | ForEach-Object {{ Write-Error $_.ToString() }}; exit 1 }}"
        )
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-Command", parse_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"PS1 AST parse errors: {proc.stderr or proc.stdout}"


# ---------------------------------------------------------------------------
# P2-R2: TTSService tracks async dispose threads & join_pending_disposes waits
# ---------------------------------------------------------------------------


def test_p2_r2_replace_synthesizer_tracks_and_joins_dispose_threads() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _SlowOldEngine:
        async def synthesize_async(self, text: str, **_kw: Any) -> Any:
            return None

        def close(self) -> None:
            started.set()
            release.wait(timeout=3.0)
            finished.set()

    class _NewEngine:
        async def synthesize_async(self, text: str, **_kw: Any) -> Any:
            return None

        def close(self) -> None:
            pass

    svc = TTSService(_SlowOldEngine())
    svc.replace_synthesizer(_NewEngine(), async_close=True)
    assert started.wait(timeout=2.0), "Background dispose thread did not start"
    assert not finished.is_set()
    assert len(svc._dispose_threads) == 1

    # Unblock and ensure join_pending_disposes() waits for clean completion and prunes.
    timer = threading.Timer(0.05, release.set)
    timer.start()
    try:
        svc.join_pending_disposes(timeout=3.0)
    finally:
        timer.cancel()

    assert finished.is_set()
    assert svc._dispose_threads == []

    # Replacing again with a fast engine prunes any completed entries.
    svc.replace_synthesizer(_NewEngine(), async_close=True)
    svc.join_pending_disposes(timeout=2.0)
    assert svc._dispose_threads == []


# ---------------------------------------------------------------------------
# P2-R3: Explicit multi-GPU device index context & shared stream alignment
# ---------------------------------------------------------------------------


def test_p2_r3_torch_cuda_device_context_and_stream_alignment() -> None:
    from openvts_live.tts.gpu_runtime import (
        _SHARED_CUDA_STREAMS,
        torch_cuda_device_context,
    )

    calls: list[tuple[str, Any]] = []
    cur_dev = {"idx": 0}
    stream_devs: list[Any] = []

    class _FakeStream:
        def __init__(self, dev: Any) -> None:
            self.dev = dev
            stream_devs.append(dev)

    def _set_device(idx: int) -> None:
        calls.append(("set_device", idx))
        cur_dev["idx"] = idx

    fake_torch = SimpleNamespace(
        device=lambda d: d,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: cur_dev["idx"],
            set_device=_set_device,
            Stream=_FakeStream,
            stream=lambda s: s,
        ),
    )

    # rocm:1 enters GPU 1 and restores GPU 0 on exit.
    with torch_cuda_device_context("rocm:1", torch_module=fake_torch):
        assert cur_dev["idx"] == 1
    assert cur_dev["idx"] == 0
    assert calls == [("set_device", 1), ("set_device", 0)]

    # cuda:1 behaves identically.
    calls.clear()
    with torch_cuda_device_context("cuda:1", torch_module=fake_torch):
        assert cur_dev["idx"] == 1
    assert cur_dev["idx"] == 0
    assert calls == [("set_device", 1), ("set_device", 0)]

    # CPU is a safe no-op.
    calls.clear()
    with torch_cuda_device_context("cpu", torch_module=fake_torch):
        assert cur_dev["idx"] == 0
    assert calls == []

    # Shared stream normalizes rocm:1 -> cuda:1 and reuses the same stream object.
    _SHARED_CUDA_STREAMS.pop("cuda:1", None)
    try:
        s_rocm = get_shared_cuda_stream_context("rocm:1", torch_module=fake_torch)
        s_cuda = get_shared_cuda_stream_context("cuda:1", torch_module=fake_torch)
        assert s_rocm is s_cuda
        assert stream_devs == ["cuda:1"]
    finally:
        _SHARED_CUDA_STREAMS.pop("cuda:1", None)
