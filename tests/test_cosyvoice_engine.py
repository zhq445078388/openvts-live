"""Offline unit tests for CosyVoiceTTSEngine, shims, bridge cache, rich-text, and wiring."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
from openvts_live.tts.cosyvoice_engine import (
    ENGINE_NAME_COSYVOICE2,
    FP16_PEAK_CEILING,
    CosyVoiceTTSEngine,
    apply_fp16_peak_guard,
    apply_local_wetext_frontend,
    apply_onnxruntime_provider_shim,
    apply_torchaudio_load_wav_shim,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.gpu_runtime import detect_torch_gpu_runtime
from openvts_live.tts.rich_text import parse_rich_text, synthesize_rich_text_async
from openvts_live.tts.service import TTSService


def _fake_torch(
    *,
    version: str,
    cuda_available: bool,
    cuda_ver: str | None = None,
    hip_ver: str | None = None,
    gpu_name: str = "AMD Radeon AI PRO R9700",
) -> SimpleNamespace:
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return cuda_available

        @staticmethod
        def device_count() -> int:
            return 1 if cuda_available else 0

        @staticmethod
        def get_device_name(_idx: int) -> str:
            return gpu_name

        @staticmethod
        def get_device_properties(_idx: int) -> SimpleNamespace:
            return SimpleNamespace(
                name=gpu_name,
                total_memory=32 * 1024**3,
                gcnArchName="gfx1201",
            )

        @staticmethod
        def mem_get_info(_idx: int) -> tuple[int, int]:
            return (30 * 1024**3, 32 * 1024**3)

        @staticmethod
        def empty_cache() -> None:
            pass

    return SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=cuda_ver, hip=hip_ver),
        cuda=_Cuda,
    )


class _FakeCosyModel:
    def __init__(self, sample_rate: int = 24000, peak: float = 0.5) -> None:
        self.sample_rate = sample_rate
        self.peak = peak
        self.frontend = SimpleNamespace(spk2info={})
        self.added_spks: list[tuple[str, str, str]] = []
        self.calls: list[dict[str, Any]] = []

    def add_zero_shot_spk(self, prompt_text: str, prompt_wav: str, cache_key: str) -> bool:
        self.added_spks.append((prompt_text, prompt_wav, cache_key))
        self.frontend.spk2info[cache_key] = {"ok": True}
        return True

    def _chunk(self, dur_s: float = 0.12) -> np.ndarray:
        n = max(16, int(round(self.sample_rate * dur_s)))
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        return (self.peak * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    def inference_zero_shot(
        self,
        tts_text: str,
        prompt_text: str,
        prompt_wav: str,
        zero_shot_spk_id: str = "",
        stream: bool = False,
        speed: float = 1.0,
    ):
        self.calls.append(
            {
                "mode": "zero_shot",
                "text": tts_text,
                "spk_id": zero_shot_spk_id,
                "stream": stream,
                "speed": speed,
            }
        )
        yield {"tts_speech": self._chunk(0.10)}
        yield {"tts_speech": self._chunk(0.10)}

    def inference_instruct2(
        self,
        tts_text: str,
        instruct_text: str,
        prompt_wav: str,
        stream: bool = False,
        speed: float = 1.0,
    ):
        self.calls.append(
            {
                "mode": "instruct2",
                "text": tts_text,
                "instruct": instruct_text,
                "prompt_wav": prompt_wav,
                "stream": stream,
                "speed": speed,
            }
        )
        yield {"tts_speech": self._chunk(0.15)}


class _FakeBridgeSynth:
    def __init__(self) -> None:
        self.calls: int = 0
        self.closed: bool = False

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
    ) -> SynthesizedAudio:
        _ = (voice_profile, voice_id, speed)
        self.calls += 1
        sr = 22050
        n = sr // 2
        t = np.arange(n, dtype=np.float32) / float(sr)
        samples = (0.3 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
        return SynthesizedAudio(
            samples=samples,
            sample_rate=sr,
            duration_sec=0.5,
            text=text,
            engine_name="openvoice-v2-melo",
        )

    def close(self) -> None:
        self.closed = True


def test_device_resolution_fp16_policy_and_directml_fallback(tmp_path: Path) -> None:
    rocm_rt = detect_torch_gpu_runtime(
        torch_module=_fake_torch(
            version="2.13.0+rocm10.0.0", cuda_available=True, hip_ver="7.15"
        ),
        directml_module=None,
    )
    eng_rocm = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="gpu", gpu_runtime=rocm_rt)
    assert eng_rocm.device == "cuda:0"
    assert eng_rocm.gpu_backend == "rocm"
    assert eng_rocm.effective_fp16 is True

    eng_fp32 = CosyVoiceTTSEngine(
        runtime_dir=tmp_path, device="gpu", fp16=False, gpu_runtime=rocm_rt
    )
    assert eng_fp32.effective_fp16 is False

    cpu_rt = detect_torch_gpu_runtime(
        torch_module=_fake_torch(version="2.3.1+cpu", cuda_available=False),
        directml_module=None,
    )
    eng_cpu = CosyVoiceTTSEngine(
        runtime_dir=tmp_path, device="gpu", fp16=True, gpu_runtime=cpu_rt
    )
    assert eng_cpu.device == "cpu"
    assert eng_cpu.used_cpu_fallback is True
    assert eng_cpu.effective_fp16 is False

    # DirectML must fall back cleanly to CPU with warning.
    dml_mod = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        device_name=lambda _i: "AMD Radeon RX 7900 XTX",
    )
    dml_rt = detect_torch_gpu_runtime(
        torch_module=_fake_torch(version="2.4.1+cpu", cuda_available=False),
        directml_module=dml_mod,
    )
    eng_dml = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="gpu", gpu_runtime=dml_rt)
    assert eng_dml.device == "cpu"
    assert eng_dml.gpu_backend == "cpu"
    assert eng_dml.used_cpu_fallback is True
    assert "DirectML" in eng_dml.fallback_reason
    assert eng_dml.effective_fp16 is False


def test_onnxruntime_and_load_wav_shims_and_wetext(tmp_path: Path) -> None:
    seen_providers: list[Any] = []

    class _FakeSession:
        def __init__(self, path: str, providers: list[str] | None = None, **_kw: Any) -> None:
            _ = path
            seen_providers.append(providers)

    fake_ort = types.SimpleNamespace(
        InferenceSession=_FakeSession,
        get_available_providers=lambda: ["AzureExecutionProvider", "CPUExecutionProvider"],
    )
    assert apply_onnxruntime_provider_shim(fake_ort) is True
    # Idempotent second call.
    assert apply_onnxruntime_provider_shim(fake_ort) is True
    fake_ort.InferenceSession("m.onnx", providers=["CUDAExecutionProvider"])
    assert seen_providers[-1] == ["CPUExecutionProvider"]
    fake_ort.InferenceSession(
        "m.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    assert seen_providers[-1] == ["CPUExecutionProvider"]

    # load_wav shim uses soundfile + torchaudio.functional.resample.
    resampled: list[tuple[int, int]] = []
    fake_sf = SimpleNamespace(
        read=lambda wav, dtype, always_2d: (np.ones((22050, 2), dtype=np.float32) * 0.2, 22050)
    )
    fake_torch = SimpleNamespace(from_numpy=lambda arr: arr)
    fake_ta = SimpleNamespace(
        functional=SimpleNamespace(
            resample=lambda sig, orig_freq, new_freq: (
                resampled.append((orig_freq, new_freq)) or sig
            )
        )
    )
    file_utils_mod = types.SimpleNamespace(load_wav=None)
    frontend_mod = types.SimpleNamespace(load_wav=None)
    assert (
        apply_torchaudio_load_wav_shim(
            file_utils_mod=file_utils_mod,
            frontend_mod=frontend_mod,
            soundfile_mod=fake_sf,
            torch_mod=fake_torch,
            torchaudio_mod=fake_ta,
        )
        is True
    )
    out = file_utils_mod.load_wav("dummy.wav", 16000)
    assert out.shape[0] == 1
    assert resampled == [(22050, 16000)]
    assert frontend_mod.load_wav is file_utils_mod.load_wav

    # Local wetext FST loading without network.
    wt_dir = tmp_path / "wetext"
    for lang in ("zh", "en"):
        d = wt_dir / lang / "tn"
        d.mkdir(parents=True)
        (d / "tagger.fst").write_bytes(b"fst")
        (d / "verbalizer.fst").write_bytes(b"fst")

    wt_calls: list[dict[str, Any]] = []

    class _FakeNormalizer:
        def __init__(self, **kwargs: Any) -> None:
            wt_calls.append(kwargs)

    fake_model = SimpleNamespace(frontend=SimpleNamespace(text_frontend=""))
    assert (
        apply_local_wetext_frontend(
            fake_model, wt_dir, wetext_mod=SimpleNamespace(Normalizer=_FakeNormalizer)
        )
        is True
    )
    assert fake_model.frontend.text_frontend == "wetext"
    assert len(wt_calls) == 2


def test_bridge_cache_zero_shot_vs_instruct2_peak_guard_and_unload(tmp_path: Path) -> None:
    model = _FakeCosyModel(sample_rate=24000, peak=0.995)
    bridge = _FakeBridgeSynth()
    rocm_rt = detect_torch_gpu_runtime(
        torch_module=_fake_torch(
            version="2.13.0+rocm10.0.0", cuda_available=True, hip_ver="7.15"
        ),
        directml_module=None,
    )
    eng = CosyVoiceTTSEngine(
        runtime_dir=tmp_path,
        device="gpu",
        gpu_runtime=rocm_rt,
        backend_model=model,
        reference_synthesizer_factory=lambda: bridge,
        postprocess_options={
            "trim_silence": False,
            "dc_offset": False,
            "fade": False,
            "normalize": False,
            "limiter": False,
        },
    )

    # First neutral call synthesizes & caches ref WAV and registers spk2info once.
    res1 = eng.synthesize("你好呀，今天过得怎么样？", voice_id="melo_zh_ZH")
    assert res1.engine_name == ENGINE_NAME_COSYVOICE2
    assert res1.sample_rate == 24000
    assert float(np.max(np.abs(res1.samples))) <= FP16_PEAK_CEILING + 1e-5
    assert res1.duration_sec > 0.25  # includes 0.08s chunk silence join
    assert bridge.calls == 1
    assert bridge.closed is True
    assert len(model.added_spks) == 1
    assert model.calls[-1]["mode"] == "zero_shot"

    # Second neutral call reuses disk cache + in-memory spk2info.
    res2 = eng.synthesize("再来一句话测试缓存！", voice_id="melo_zh_ZH")
    assert res2.engine_name == ENGINE_NAME_COSYVOICE2
    assert bridge.calls == 1
    assert len(model.added_spks) == 1
    assert model.calls[-1]["mode"] == "zero_shot"

    # Emotional call routes to inference_instruct2 with intensity & speed hints.
    res3 = eng.synthesize(
        "太棒啦！",
        voice_id="melo_zh_ZH",
        emotion="开心",
        emotion_intensity=0.9,
        speed=1.2,
    )
    assert res3.engine_name == ENGINE_NAME_COSYVOICE2
    assert model.calls[-1]["mode"] == "instruct2"
    assert "十分开心" in model.calls[-1]["instruct"]
    assert "不要" not in model.calls[-1]["instruct"]
    assert "稍快" in model.calls[-1]["instruct"]
    assert model.calls[-1]["instruct"].endswith("<|endofprompt|>")
    assert model.calls[-1]["speed"] == pytest.approx(1.2)

    # Check disk cache files created.
    wavs = list((tmp_path / "cosyvoice_refs").glob("*.wav"))
    metas = list((tmp_path / "cosyvoice_refs").glob("*.json"))
    assert len(wavs) == 1 and len(metas) == 1
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta["source_engine"] == "openvoice-v2-melo"

    # Unload clears spk2info and internal cache.
    eng.unload()
    assert model.frontend.spk2info == {}
    assert eng.runtime_status()["cached_speakers"] == 0

    # Peak guard handles NaN/Inf and clips > ceiling.
    noisy = np.array([0.0, float("nan"), float("inf"), -1.5, 0.5], dtype=np.float32)
    guarded = apply_fp16_peak_guard(noisy, ceiling=0.95)
    assert np.all(np.isfinite(guarded))
    assert float(np.max(np.abs(guarded))) <= 0.95 + 1e-6


def test_direct_file_voice_profile_skips_bridge(tmp_path: Path) -> None:
    ref_wav = tmp_path / "custom_voice.wav"
    import soundfile as sf

    sf.write(str(ref_wav), np.zeros(24000, dtype=np.float32), 24000)
    vp = VoicePack(
        id="vp_custom",
        name="自定义",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    bridge = _FakeBridgeSynth()
    eng = CosyVoiceTTSEngine(
        runtime_dir=tmp_path,
        device="cpu",
        backend_model=_FakeCosyModel(),
        reference_synthesizer_factory=lambda: bridge,
    )
    res = eng.synthesize("直接用自定义参考音频。", voice_profile=vp)
    assert res.engine_name == ENGINE_NAME_COSYVOICE2
    assert bridge.calls == 0


def test_missing_weights_falls_back_cleanly_to_openvoice_engine(tmp_path: Path) -> None:
    class _FakeFallback:
        def __init__(self) -> None:
            self.calls = 0

        def synthesize(self, text: str, **_kw: Any) -> SynthesizedAudio:
            self.calls += 1
            return SynthesizedAudio(
                samples=np.ones(1000, dtype=np.float32) * 0.1,
                sample_rate=22050,
                duration_sec=1000 / 22050,
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="OpenVoice V2 + MeloTTS（ZH，CPU）",
            )

        def close(self) -> None:
            pass

    fb = _FakeFallback()
    eng = CosyVoiceTTSEngine(runtime_dir=tmp_path, device="cpu", fallback_engine=fb)
    assert eng.is_real_model_ready() is False
    st = eng.runtime_status()
    assert st["using_openvoice_fallback"] is True

    res = eng.synthesize("测试回退")
    assert fb.calls == 1
    assert res.engine_name == "openvoice-v2-melo"
    assert "回退" in res.synthesis_mode_detail
    eng.close()
    # P2-7: post-close calls must be rejected without calling or recreating fallback engine.
    after_close = eng.synthesize("关闭后")
    assert after_close.engine_name == ENGINE_NAME_FALLBACK
    assert after_close.samples.size == 0
    assert fb.calls == 1


def test_rich_text_parses_inline_emotion_intensity_and_propagates_to_service() -> None:
    segs = parse_rich_text(
        "<情绪=开心:0.9>太棒啦！</><停顿=0.3/><情绪=温柔|强度=0.25>慢慢来。</><强度=0.6>好的</>"
    )
    text_segs = [s for s in segs if s.kind == "text"]
    assert len(text_segs) == 3
    assert text_segs[0].style.emotion == "happy"
    assert text_segs[0].style.emotion_intensity == pytest.approx(0.9)
    assert text_segs[1].style.emotion == "gentle"
    assert text_segs[1].style.emotion_intensity == pytest.approx(0.25)
    assert text_segs[2].style.emotion is None
    assert text_segs[2].style.emotion_intensity == pytest.approx(0.6)

    # Backward compatibility: <情绪=开心> keeps emotion_intensity as None (uses default).
    legacy = [s for s in parse_rich_text("<情绪=开心>你好</>") if s.kind == "text"]
    assert legacy[0].style.emotion == "happy"
    assert legacy[0].style.emotion_intensity is None

    class _CaptureSynth:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            emotion: str | None = None,
            emotion_intensity: float | None = None,
        ) -> SynthesizedAudio:
            self.calls.append(
                {
                    "text": text,
                    "speed": speed,
                    "emotion": emotion,
                    "emotion_intensity": emotion_intensity,
                }
            )
            sr = 24000
            return SynthesizedAudio(
                samples=np.ones(sr // 10, dtype=np.float32) * 0.2,
                sample_rate=sr,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE2,
            )

    async def _run() -> None:
        synth = _CaptureSynth()
        svc = TTSService(synth, realtime=False, tts_tier="high")
        await svc.speak(
            "<情绪=开心:0.9>你好</><情绪=温柔|强度=0.2>世界</>",
            emotion="calm",
            emotion_intensity=0.5,
            wait_done=True,
        )
        # Segment inline emotion/intensity override utterance defaults.
        assert synth.calls[0]["emotion"] == "happy"
        assert synth.calls[0]["emotion_intensity"] == pytest.approx(0.9)
        assert synth.calls[1]["emotion"] == "gentle"
        assert synth.calls[1]["emotion_intensity"] == pytest.approx(0.2)

        # Plain utterance passes utterance-level emotion + emotion_intensity directly.
        await svc.speak("普通句子", emotion="surprised", emotion_intensity=0.85, wait_done=True)
        assert synth.calls[-1]["emotion"] == "surprised"
        assert synth.calls[-1]["emotion_intensity"] == pytest.approx(0.85)
        st = await svc.get_status()
        assert st["tts_tier"] == "high"
        assert st["last_emotion_intensity"] == pytest.approx(0.85)
        await svc.close()

        # Direct synthesize_rich_text_async fallback to base_emotion_intensity.
        synth2 = _CaptureSynth()
        await synthesize_rich_text_async(
            synth2,
            "<情绪=开心>嘿</>",
            base_emotion_intensity=0.42,
        )
        assert synth2.calls[0]["emotion"] == "happy"
        assert synth2.calls[0]["emotion_intensity"] == pytest.approx(0.42)

    asyncio.run(_run())


def test_config_fp16_and_orchestrator_hot_tier_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw

    rtx_4060 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=8192 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4060)

    cfg = AppConfig()
    assert cfg.audio.tts_cosyvoice_fp16 is None
    cfg.audio.tts_cosyvoice_fp16 = True
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    p = tmp_path / "cfg.yaml"
    cfg.save_yaml(p)
    reloaded = AppConfig.load_yaml(p)
    assert reloaded.audio.tts_cosyvoice_fp16 is True

    # Hot tier switching via TTSService.replace_synthesizer + orchestrator.switch_tts_tier.
    from openvts_live.memory.service import MemoryService
    from openvts_live.models.assets import CharacterPreset, RolePersona

    async def _run() -> None:
        closed_flags: list[bool] = []

        class _DisposableSynth:
            async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
                return SynthesizedAudio(
                    samples=np.zeros(100, dtype=np.float32),
                    sample_rate=24000,
                    duration_sec=100 / 24000,
                    text=text,
                )

            def close(self) -> None:
                closed_flags.append(True)

        class _DummyLLM:
            async def complete(self, *_a: Any, **_kw: Any) -> Any:
                raise NotImplementedError

        mem = MemoryService(base_dir=tmp_path / "data" / "mem")
        persona = RolePersona(id="p1", name="小璃")
        preset = CharacterPreset(
            id="pre1",
            name="小璃",
            persona_id="p1",
            voice_pack_id="v1",
            long_term_vault_id="vt1",
        )
        svc = TTSService(_DisposableSynth(), realtime=False, tts_tier="low")
        orch = LiveSessionOrchestrator(
            config=reloaded,
            preset=preset,
            persona=persona,
            memory_service=mem,
            llm_client=_DummyLLM(),  # type: ignore[arg-type]
            tts_service=svc,
        )
        try:
            from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine

            orch.switch_tts_tier("high")
            assert closed_flags == [True]
            assert isinstance(svc._synthesizer, CosyVoice3TTSEngine)
            assert orch.config.audio.tts_tier == "high"
            assert orch.agent.tts_capabilities.tier == "high"
            speak_def = next(
                d for d in orch.tool_registry.list_definitions() if d.name == "tts_speak"
            )
            # Runtime dir is empty in unit test, so effective capability is conservatively gated.
            assert "emotion_intensity" not in speak_def.parameters["properties"]

            orch.switch_tts_tier("low")
            assert orch.config.audio.tts_tier == "low"
            speak_low = next(
                d for d in orch.tool_registry.list_definitions() if d.name == "tts_speak"
            )
            assert "emotion" not in speak_low.parameters["properties"]
            assert "emotion_intensity" not in speak_low.parameters["properties"]
        finally:
            await orch.close()
            await mem.close()
            await svc.close()

    asyncio.run(_run())
