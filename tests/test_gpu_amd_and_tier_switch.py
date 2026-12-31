"""Tests for AMD ROCm / NVIDIA CUDA / DirectML GPU detection and medium/low tier switching."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from openvts_live.models.config import AppConfig
from openvts_live.tts.capabilities import get_tts_capabilities
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.gpu_runtime import (
    detect_torch_gpu_runtime,
    format_gpu_backend_label,
    normalize_device_preference,
    resolve_inference_device,
    rocm_conv_inference_context,
    suggest_amd_rocm_arch,
)
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import (
    OpenVoiceMixerTTSEngine,
    clear_melo_bert_device_caches,
)


def _make_fake_torch(
    *,
    version: str,
    cuda_available: bool,
    cuda_ver: str | None = None,
    hip_ver: str | None = None,
    devices: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    dev_list = devices or []
    empty_cache_calls: list[bool] = []

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return cuda_available

        @staticmethod
        def device_count() -> int:
            return len(dev_list)

        @staticmethod
        def get_device_name(idx: int) -> str:
            return str(dev_list[idx]["name"])

        @staticmethod
        def get_device_properties(idx: int) -> SimpleNamespace:
            d = dev_list[idx]
            return SimpleNamespace(
                name=d["name"],
                total_memory=int(d.get("total_bytes", 0)),
                gcnArchName=d.get("gcn_arch"),
            )

        @staticmethod
        def mem_get_info(idx: int) -> tuple[int, int]:
            d = dev_list[idx]
            total = int(d.get("total_bytes", 0))
            free = int(d.get("free_bytes", total))
            return (free, total)

        @staticmethod
        def empty_cache() -> None:
            empty_cache_calls.append(True)

    return SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=cuda_ver, hip=hip_ver),
        cuda=_FakeCuda,
        _empty_cache_calls=empty_cache_calls,
    )


def _make_fake_directml(names: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        is_available=lambda: bool(names),
        device_count=lambda: len(names),
        device_name=lambda idx: names[idx],
        device=lambda idx=0: f"privateuseone:{idx}",
    )


def test_detect_amd_rocm_dual_r9700_and_device_resolution() -> None:
    gb = 1024 * 1024 * 1024
    fake_torch = _make_fake_torch(
        version="2.13.0+rocm10.0.0",
        cuda_available=True,
        cuda_ver=None,
        hip_ver="7.15.26333",
        devices=[
            {
                "name": "AMD Radeon AI PRO R9700",
                "total_bytes": 32 * gb,
                "free_bytes": 31 * gb,
                "gcn_arch": "gfx1201:sramecc-:xnack-",
            },
            {
                "name": "AMD Radeon AI PRO R9700",
                "total_bytes": 32 * gb,
                "free_bytes": 32 * gb,
                "gcn_arch": "gfx1201",
            },
        ],
    )
    rt = detect_torch_gpu_runtime(torch_module=fake_torch, directml_module=None)
    assert rt.available is True
    assert rt.backend == "rocm"
    assert rt.vendor == "AMD"
    assert rt.rocm_available is True
    assert rt.cuda_available is False
    assert rt.device == "cuda:0"
    assert rt.device_count == 2
    assert rt.gpu_name == "AMD Radeon AI PRO R9700"
    assert rt.hip_version == "7.15.26333"
    assert rt.gcn_arch == "gfx1201"
    assert rt.vram_total_mb == 32768
    assert rt.vram_free_mb == 31744

    # Resolving gpu / auto / rocm:0 / rocm:1 / cuda:1 all work cleanly on ROCm.
    r_gpu = resolve_inference_device("gpu", runtime=rt)
    assert r_gpu.device == "cuda:0"
    assert r_gpu.backend == "rocm"
    assert r_gpu.used_cpu_fallback is False

    r_rocm1 = resolve_inference_device("rocm:1", runtime=rt)
    assert r_rocm1.device == "cuda:1"
    assert r_rocm1.backend == "rocm"

    r_cuda1 = resolve_inference_device("cuda:1", runtime=rt)
    assert r_cuda1.device == "cuda:1"
    assert r_cuda1.backend == "rocm"

    r_cpu = resolve_inference_device("cpu", runtime=rt)
    assert r_cpu.device == "cpu"
    assert r_cpu.backend == "cpu"
    assert r_cpu.used_cpu_fallback is False


def test_detect_nvidia_cuda_and_strict_rocm_rejection() -> None:
    gb = 1024 * 1024 * 1024
    fake_torch = _make_fake_torch(
        version="2.9.0+cu130",
        cuda_available=True,
        cuda_ver="13.0",
        hip_ver=None,
        devices=[
            {
                "name": "NVIDIA GeForce RTX 4060 Ti",
                "total_bytes": 8 * gb,
                "free_bytes": 7 * gb,
            }
        ],
    )
    rt = detect_torch_gpu_runtime(torch_module=fake_torch, directml_module=None)
    assert rt.available is True
    assert rt.backend == "cuda"
    assert rt.vendor == "NVIDIA"
    assert rt.cuda_available is True
    assert rt.rocm_available is False
    assert rt.device == "cuda:0"

    r_gpu = resolve_inference_device("gpu", runtime=rt)
    assert r_gpu.device == "cuda:0"
    assert r_gpu.backend == "cuda"
    assert format_gpu_backend_label(r_gpu.backend, r_gpu.vendor) == "NVIDIA CUDA"

    # Requesting AMD ROCm explicitly on an NVIDIA box falls back or fails in strict mode.
    r_fb = resolve_inference_device("rocm:0", fallback_to_cpu=True, runtime=rt)
    assert r_fb.device == "cpu"
    assert r_fb.used_cpu_fallback is True
    with pytest.raises(RuntimeError, match="AMD ROCm"):
        resolve_inference_device("rocm:0", fallback_to_cpu=False, runtime=rt)


def test_detect_directml_fallback_filters_virtual_and_prefers_discrete() -> None:
    fake_torch = _make_fake_torch(version="2.4.1+cpu", cuda_available=False)
    fake_dml = _make_fake_directml(
        [
            "Microsoft Basic Render Driver",
            "Intel(R) UHD Graphics 770",
            "AMD Radeon RX 7900 XTX",
        ]
    )
    rt = detect_torch_gpu_runtime(torch_module=fake_torch, directml_module=fake_dml)
    assert rt.available is True
    assert rt.backend == "directml"
    assert rt.vendor == "AMD"
    assert rt.directml_available is True
    assert rt.device == "privateuseone:2"
    assert rt.gpu_name == "AMD Radeon RX 7900 XTX"
    assert len(rt.devices) == 2  # Microsoft Basic Render filtered out

    # Logical selection (gpu / gpu:0 / directml) picks surviving primary (privateuseone:2),
    # gpu:1 picks surviving secondary (Intel UHD, privateuseone:1), and directml:2 matches raw idx.
    for pref in ("gpu", "gpu:0", "directml", "directml:2"):
        resolved = resolve_inference_device(pref, runtime=rt)
        assert resolved.device == "privateuseone:2", pref
        assert resolved.used_cpu_fallback is False, pref
        assert resolved.gpu_name == "AMD Radeon RX 7900 XTX", pref

    r_gpu1 = resolve_inference_device("gpu:1", runtime=rt)
    assert r_gpu1.device == "privateuseone:1"
    assert r_gpu1.gpu_name == "Intel(R) UHD Graphics 770"

    r_raw0 = resolve_inference_device("directml:0", fallback_to_cpu=True, runtime=rt)
    assert r_raw0.device == "cpu"
    assert r_raw0.used_cpu_fallback is True


def test_cpu_only_fallback_and_strict_error() -> None:
    fake_torch = _make_fake_torch(version="2.3.1+cpu", cuda_available=False)
    rt = detect_torch_gpu_runtime(torch_module=fake_torch, directml_module=None)
    assert rt.available is False
    assert rt.backend == "cpu"
    assert "CPU" in rt.reason

    resolved = resolve_inference_device("gpu", fallback_to_cpu=True, runtime=rt)
    assert resolved.device == "cpu"
    assert resolved.used_cpu_fallback is True

    with pytest.raises(RuntimeError, match="AMD ROCm"):
        resolve_inference_device("gpu", fallback_to_cpu=False, runtime=rt)


def test_normalize_device_preference_and_amd_arch_mapping() -> None:
    assert normalize_device_preference(None) == "auto"
    assert normalize_device_preference("自动") == "auto"
    assert normalize_device_preference("CPU") == "cpu"
    assert normalize_device_preference("GPU") == "gpu"
    assert normalize_device_preference("cuda") == "cuda:0"
    assert normalize_device_preference("cuda:1") == "cuda:1"
    assert normalize_device_preference("rocm") == "rocm:0"
    assert normalize_device_preference("hip:1") == "rocm:1"
    assert normalize_device_preference("dml") == "directml"
    assert normalize_device_preference("directml") == "directml"
    assert normalize_device_preference("directml:2") == "directml:2"
    assert normalize_device_preference("privateuseone:2") == "directml:2"
    with pytest.raises(ValueError):
        normalize_device_preference("tpu:0")
    with pytest.raises(ValueError):
        normalize_device_preference("rocm:abc")

    assert suggest_amd_rocm_arch("AMD Radeon RX 9060") == "gfx1200"
    assert suggest_amd_rocm_arch("AMD Radeon RX 9060 XT") == "gfx1200"
    assert suggest_amd_rocm_arch("AMD Radeon RX9060XT") == "gfx1200"
    assert suggest_amd_rocm_arch("AMD Radeon AI PRO R9700") == "gfx1201"
    assert suggest_amd_rocm_arch("AMD Radeon RX 9070 XT") == "gfx1201"
    assert suggest_amd_rocm_arch("AMD Radeon RX9070XT") == "gfx1201"
    assert suggest_amd_rocm_arch("AMD Radeon RX 7900 XTX") == "gfx1100"
    assert suggest_amd_rocm_arch("AMD Radeon RX7900XTX") == "gfx1100"
    assert suggest_amd_rocm_arch("AMD Radeon RX 7800 XT") == "gfx1101"
    assert suggest_amd_rocm_arch("AMD Radeon RX 7600") == "gfx1102"
    assert suggest_amd_rocm_arch("AMD Radeon 8060S Graphics") == "gfx1151"
    assert suggest_amd_rocm_arch("NVIDIA GeForce RTX 4090") is None


def test_clear_melo_bert_caches_is_noop_and_voicemixer_stub_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "voicelab", raising=False)
    monkeypatch.delitem(sys.modules, "openvoice", raising=False)
    monkeypatch.delitem(sys.modules, "melo", raising=False)

    # 0.7.8: MeloTTS / OpenVoice V2 removed; clear_melo_bert_device_caches is a safe no-op.
    clear_melo_bert_device_caches()

    eng = OpenVoiceMixerTTSEngine(device="cpu")
    assert eng.is_real_model_ready() is False
    st = eng.runtime_status()
    assert st["ready"] is False
    assert st["removed"] is True
    out = eng.synthesize("你好", voice_id="melo_zh_ZH")
    assert len(out.samples) == 0
    assert out.blend_fallback_reason
    assert "已移除" in out.synthesis_mode_detail
    assert "voicelab" not in sys.modules
    assert "openvoice" not in sys.modules
    assert "melo" not in sys.modules


def test_factory_maps_low_to_cpu_and_medium_to_gpu_with_device_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")

    # Low tier ALWAYS uses CPU even if tts_device or VOICELAB_DEVICE is set.
    cfg.audio.tts_tier = "low"
    cfg.audio.tts_device = "rocm:1"
    monkeypatch.setenv("VOICELAB_DEVICE", "cuda:1")
    low_eng = create_tts_engine(cfg.audio)
    assert low_eng.requested_device == "cpu"

    # Medium tier honors tts_device when specified.
    cfg.audio.tts_tier = "medium"
    cfg.audio.tts_device = "rocm:1"
    med_eng_pinned = create_tts_engine(cfg.audio)
    assert med_eng_pinned.requested_device == "rocm:1"

    # Medium tier falls back to VOICELAB_DEVICE when tts_device is auto.
    cfg.audio.tts_device = "auto"
    med_eng_env = create_tts_engine(cfg.audio)
    assert med_eng_env.requested_device == "cuda:1"

    # Medium tier defaults to "gpu" when neither override is set.
    monkeypatch.delenv("VOICELAB_DEVICE", raising=False)
    med_eng_default = create_tts_engine(cfg.audio)
    assert med_eng_default.requested_device == "gpu"


def test_four_tier_zh_en_routing_without_vendor_voicemixer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine

    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")
    monkeypatch.delitem(sys.modules, "voicelab", raising=False)
    monkeypatch.delitem(sys.modules, "openvoice", raising=False)

    expected_map = (
        ("low", GptSovitsV2ProPlusEngine),
        ("medium", GptSovitsV2ProPlusEngine),
        ("high", CosyVoice3TTSEngine),
        ("xhigh", Indextts25TTSEngine),
    )
    for tier, expected_cls in expected_map:
        for lang in ("ZH", "EN"):
            cfg = AppConfig()
            cfg.audio.tts_tier = tier  # type: ignore[assignment]
            cfg.audio.tts_language = lang  # type: ignore[assignment]
            cfg.audio.tts_runtime_dir = str(tmp_path / f"rt_{tier}_{lang}")
            eng = create_tts_engine(cfg.audio)
            assert isinstance(eng, expected_cls)
            assert not isinstance(eng, OpenVoiceMixerTTSEngine)

    assert "voicelab" not in sys.modules
    assert "openvoice" not in sys.modules


@pytest.mark.asyncio
async def test_medium_tier_enables_streaming_chunk_pipeline() -> None:
    from openvts_live.tts.engine import SynthesizedAudio

    class _ChunkSpy:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        async def synthesize_async(
            self,
            text: str,
            **_kwargs: Any,
        ) -> SynthesizedAudio:
            self.chunks.append(text)
            sr = 22050
            return SynthesizedAudio(
                samples=np.zeros(int(0.04 * sr), dtype=np.float32),
                sample_rate=sr,
                duration_sec=0.04,
                text=text,
                engine_name="openvoice-v2-melo",
            )

    text = "第一句话说完以后稍微停一下，接着说第二句话！第三句话也马上接上。"
    spy = _ChunkSpy()
    svc = TTSService(spy, realtime=False, tts_tier="medium")
    assert get_tts_capabilities("medium").supports_streaming is True
    await svc.speak(text, wait_done=True)
    await svc.close()
    assert len(spy.chunks) >= 2


def test_rocm_conv_inference_context_scoping_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cudnn = SimpleNamespace(enabled=True)
    fake_torch = SimpleNamespace(backends=SimpleNamespace(cudnn=cudnn))

    # ROCm disables cudnn.enabled inside the block and restores it on normal exit.
    monkeypatch.delenv("OPENVTS_ROCM_USE_MIOPEN", raising=False)
    with rocm_conv_inference_context("rocm", torch_module=fake_torch):
        assert cudnn.enabled is False
    assert cudnn.enabled is True

    # Restores even when an exception is raised inside the block.
    with (
        pytest.raises(RuntimeError, match="boom"),
        rocm_conv_inference_context("rocm", torch_module=fake_torch),
    ):
        assert cudnn.enabled is False
        raise RuntimeError("boom")
    assert cudnn.enabled is True

    # CUDA and CPU never touch cudnn.enabled (CPU never even imports torch).
    with rocm_conv_inference_context("cuda", torch_module=fake_torch):
        assert cudnn.enabled is True
    with rocm_conv_inference_context("cpu", torch_module=None):
        assert cudnn.enabled is True

    # Opt-in env var keeps MIOpen enabled on ROCm.
    monkeypatch.setenv("OPENVTS_ROCM_USE_MIOPEN", "1")
    with rocm_conv_inference_context("rocm", torch_module=fake_torch):
        assert cudnn.enabled is True
    assert cudnn.enabled is True


def test_legacy_jp_explicitly_rejected_without_silent_downgrade(
    tmp_path: Path,
) -> None:
    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.engine import UNSUPPORTED_JP_TTS_MESSAGE
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine

    # low / medium GPT-SoVITS raises explicit error for JP / ja / ja-JP (both synthesize and anchor)
    for jp_code in ("JP", "ja", "ja-JP"):
        gsv = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "rt", tier="medium", language=jp_code)
        assert gsv.language == "JP"
        with pytest.raises(RuntimeError, match="日语"):
            gsv.synthesize("こんにちは")
        with pytest.raises(RuntimeError, match="日语"):
            gsv.synthesize_neutral_anchor("こんにちは", None)

    # high CosyVoice3 and xhigh IndexTTS 2.5 return explicit error with no OpenVoice fallback
    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path / "rt", language="JP")
    cv3_out = cv3.synthesize("こんにちは")
    assert len(cv3_out.samples) == 0
    assert cv3_out.blend_fallback_reason == UNSUPPORTED_JP_TTS_MESSAGE
    assert cv3._get_fallback_engine() is None

    idx = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="JP")
    idx_out = idx.synthesize("こんにちは")
    assert len(idx_out.samples) == 0
    assert idx_out.blend_fallback_reason == UNSUPPORTED_JP_TTS_MESSAGE
    assert idx._get_fallback_engine() is None


def test_high_and_xhigh_failure_fallback_uses_supported_engine_or_explicit_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import cosyvoice3_assets
    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine

    cv3 = CosyVoice3TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    idx = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")

    # When no supported fallback engine is ready, both return None (never OpenVoiceMixerTTSEngine)
    monkeypatch.setattr(GptSovitsV2ProPlusEngine, "is_real_model_ready", lambda self: False)
    monkeypatch.setattr(CosyVoice3TTSEngine, "is_real_model_ready", lambda self: False)
    monkeypatch.setattr(cosyvoice3_assets, "is_cosyvoice3_ready", lambda _rt: False)
    assert cv3._get_fallback_engine() is None
    assert idx._get_fallback_engine() is None

    # When GPT-SoVITS is ready, high and xhigh fall back to GPT-SoVITS and refresh language on switch
    monkeypatch.setattr(GptSovitsV2ProPlusEngine, "is_real_model_ready", lambda self: True)
    cv3_fb = cv3._get_fallback_engine(language="ZH")
    idx_fb = idx._get_fallback_engine(language="ZH")
    assert isinstance(cv3_fb, GptSovitsV2ProPlusEngine)
    assert isinstance(idx_fb, GptSovitsV2ProPlusEngine)
    assert not isinstance(cv3_fb, OpenVoiceMixerTTSEngine)
    assert not isinstance(idx_fb, OpenVoiceMixerTTSEngine)
    assert cv3_fb.language == "ZH"
    assert idx_fb.language == "ZH"

    # Cached fallback must refresh language on ZH -> EN and EN -> ZH
    assert cv3._get_fallback_engine(language="EN") is cv3_fb
    assert cv3_fb.language == "EN"
    assert cv3._get_fallback_engine(language="ZH") is cv3_fb
    assert cv3_fb.language == "ZH"
    assert idx._get_fallback_engine(language="EN") is idx_fb
    assert idx_fb.language == "EN"
    assert idx._get_fallback_engine(language="ZH") is idx_fb
    assert idx_fb.language == "ZH"

    # xhigh priority & re-selection: CosyVoice3 preferred when ready; if cached CosyVoice3 becomes unready, downgrade to GPT-SoVITS
    idx2 = Indextts25TTSEngine(runtime_dir=tmp_path / "rt", language="ZH")
    cv3_ready_state = {"ready": True}
    monkeypatch.setattr(cosyvoice3_assets, "is_cosyvoice3_ready", lambda _rt: cv3_ready_state["ready"])
    monkeypatch.setattr(CosyVoice3TTSEngine, "is_real_model_ready", lambda self: cv3_ready_state["ready"])
    first_fb = idx2._get_fallback_engine(language="ZH")
    assert isinstance(first_fb, CosyVoice3TTSEngine)
    assert first_fb.language == "ZH"
    assert idx2._get_fallback_engine(language="EN") is first_fb
    assert first_fb.language == "EN"

    cv3_ready_state["ready"] = False
    second_fb = idx2._get_fallback_engine(language="EN")
    assert isinstance(second_fb, GptSovitsV2ProPlusEngine)
    assert second_fb.language == "EN"


def test_retired_voicemixer_close_and_concurrent_synthesize_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import threading

    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    eng = OpenVoiceMixerTTSEngine(device="cpu")
    eng.close()
    assert eng._closed is True

    result_box: list[Any] = []

    def _run_synth() -> None:
        result_box.append(eng.synthesize("你好", voice_id="melo_zh_ZH"))

    t = threading.Thread(target=_run_synth)
    t.start()
    t.join(timeout=5)
    assert len(result_box) == 1
    assert result_box[0].engine_name != "openvoice-v2-melo"
    assert len(result_box[0].samples) == 0
    assert "已移除" in result_box[0].synthesis_mode_detail
    # Retired stub must never mutate user HF_ENDPOINT.
    assert os.environ.get("HF_ENDPOINT") == "https://hf-mirror.com"


def test_gpu_runtime_cache_and_stamp_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage.model_downloader import voicelab_runtime_status
    from openvts_live.tts import gpu_runtime

    calls = {"n": 0}
    fake_rt = gpu_runtime.TorchGPURuntime(
        available=True,
        backend="rocm",
        vendor="AMD",
        device="cuda:0",
        gpu_name="AMD Radeon AI PRO R9700",
        device_count=1,
    )

    def _fake_uncached(**_kw: Any) -> gpu_runtime.TorchGPURuntime:
        calls["n"] += 1
        return fake_rt

    gpu_runtime.invalidate_gpu_runtime_cache()
    monkeypatch.setattr(gpu_runtime, "_detect_torch_gpu_runtime_uncached", _fake_uncached)

    assert gpu_runtime.detect_torch_gpu_runtime() is fake_rt
    assert gpu_runtime.detect_torch_gpu_runtime() is fake_rt
    assert calls["n"] == 1
    gpu_runtime.invalidate_gpu_runtime_cache()
    assert gpu_runtime.detect_torch_gpu_runtime() is fake_rt
    assert calls["n"] == 2

    # 0.7.8: voicelab_runtime_status always reports legacy OpenVoice V2 as removed
    # while leaving pre-existing .voicelab_ready.json and checkpoints untouched.
    import importlib.util
    import json

    rt_dir = tmp_path / "rt"
    conv = rt_dir / "checkpoints" / "converter"
    ses = rt_dir / "checkpoints" / "base_speakers" / "ses"
    conv.mkdir(parents=True)
    ses.mkdir(parents=True)
    (conv / "config.json").write_text("{}", encoding="utf-8")
    (conv / "checkpoint.pth").write_bytes(b"ckpt")
    (ses / "zh.pth").write_bytes(b"zh")
    stamp_path = rt_dir / ".voicelab_ready.json"
    stamp_path.write_text(
        json.dumps(
            {
                "ready": True,
                "gpu_available": True,
                "gpu_backend": "rocm",
                "gpu_name": "AMD Radeon AI PRO R9700",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "torch" else orig_find_spec(name, *a, **kw),
    )
    monkeypatch.setattr(
        gpu_runtime,
        "detect_torch_gpu_runtime",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("should not probe torch")),
    )
    status = voicelab_runtime_status(rt_dir)
    assert status["ready"] is False
    assert status["removed"] is True
    assert "已移除" in status["summary_zh"]
    # Legacy files remain preserved on disk.
    assert stamp_path.exists()
    assert (conv / "checkpoint.pth").read_bytes() == b"ckpt"


def test_hardware_honest_recommendations_and_badge_fallback() -> None:
    from openvts_live.storage import hardware as hw
    from openvts_live.ui.widgets.running_view import format_tts_tier_badge

    gb = 1024 * 1024 * 1024
    _, text_rx6000 = hw.recommend_voice_tier(
        {
            "name": "AMD Radeon RX 6800 XT",
            "vendor": "AMD",
            "is_discrete": True,
            "is_virtual_filtered": False,
            "dedicated_vram_mb": 16 * 1024,
        },
        cpu_cores=8,
        ram_mb=16 * 1024,
    )
    assert "RDNA 3+" in text_rx6000 and "低档" in text_rx6000

    _, text_arc = hw.recommend_voice_tier(
        {
            "name": "Intel(R) Arc(TM) A770 Graphics",
            "vendor": "Intel",
            "is_discrete": True,
            "is_virtual_filtered": False,
            "dedicated_vram_mb": 16 * 1024,
        },
        cpu_cores=8,
        ram_mb=16 * 1024,
    )
    assert "Intel" in text_arc and "低档" in text_arc
    assert gb > 0

    label_unknown, _ = format_tts_tier_badge("medium", "ZH")
    assert "中档" in label_unknown
    label_cpu, _ = format_tts_tier_badge("medium", "ZH", active_device="cpu")
    assert "CPU 回退" in label_cpu
    label_gpu, _ = format_tts_tier_badge("medium", "ZH", active_device="cuda:0")
    assert "中档 GPU" in label_gpu


@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_voicelab_checkonly_both_shells_live(shell_name: str) -> None:
    import json
    import shutil
    import subprocess

    shell_path = shutil.which(shell_name)
    if not shell_path:
        pytest.skip(f"{shell_name} not installed")

    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    proc = subprocess.run(
        [
            shell_path,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-CheckOnly",
            "-PythonExe",
            sys.executable,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    # 0.7.8 retired stub returns exit code 1 with structured JSON notice.
    assert proc.returncode == 1, proc.stderr or proc.stdout
    assert proc.stderr == "", proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ready"] is False
    assert payload["removed"] is True
    assert payload["checkpoints_ready"] is False
    assert "0.7.8 移除" in payload["summary_zh"]


def test_bootstrap_voicelab_retired_stub_guards() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    raw = script.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "bootstrap_voicelab.ps1 must keep UTF-8 BOM for PS 5.1"
    text = raw.decode("utf-8-sig")
    assert "#requires -Version 5.1" in text
    for param_name in (
        "$TargetDir",
        "$PythonExe",
        "$DataRoot",
        "$DeviceMode",
        "$MirrorMode",
        "$WithCosyVoice",
        "$CheckOnly",
    ):
        assert param_name in text
    assert "0.7.8 移除" in text
    assert "exit 1" in text
    assert "Remove-Item" not in text
    assert "Invoke-WebRequest" not in text
    assert "pip install" not in text.lower()
    assert "unidic" not in text.lower()


def test_settings_device_hint_honors_pinned_unavailable_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openvts_live.tts import gpu_runtime
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    single_rocm = gpu_runtime.TorchGPURuntime(
        available=True,
        backend="rocm",
        vendor="AMD",
        device="cuda:0",
        gpu_name="AMD Radeon AI PRO R9700",
        device_count=1,
        vram_total_mb=32768,
        devices=(
            gpu_runtime.GPUDeviceEntry(
                index=0,
                torch_device="cuda:0",
                name="AMD Radeon AI PRO R9700",
                vendor="AMD",
                backend="rocm",
                vram_total_mb=32768,
            ),
        ),
    )
    monkeypatch.setattr(gpu_runtime, "detect_torch_gpu_runtime", lambda **_kw: single_rocm)
    monkeypatch.delenv("VOICELAB_DEVICE", raising=False)

    captured: list[str] = []
    cfg = AppConfig()
    cfg.audio.tts_tier = "medium"
    cfg.audio.tts_device = "rocm:1"
    fake_dlg = SimpleNamespace(
        _config=cfg,
        tts_tier_combo=SimpleNamespace(currentData=lambda: "medium"),
        tts_device_status_label=SimpleNamespace(setText=lambda s: captured.append(s)),
    )
    SettingsDialog._refresh_tts_device_hint(fake_dlg)  # type: ignore[arg-type]
    assert captured
    assert "rocm:1" in captured[-1]
    assert "回退到 CPU" in captured[-1]


def test_settings_dialog_xhigh_hint_reports_indextts25_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from openvts_live.tts import gpu_runtime as gr_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    monkeypatch.setattr(
        gr_mod,
        "detect_torch_gpu_runtime",
        lambda *_a, **_kw: gr_mod.TorchGPURuntime(
            available=False,
            backend="cpu",
            vendor="CPU",
            device="cpu",
            gpu_name=None,
            device_count=0,
            vram_total_mb=None,
            vram_free_mb=None,
            reason="CPU only in main env",
        ),
    )
    monkeypatch.setattr(
        sd_mod,
        "indextts25_runtime_status",
        lambda *_a, **_kw: {
            "ready": True,
            "status": "pass",
            "backend": "cpu",
            "reasons": (),
            "actions": (),
        },
    )

    captured: list[str] = []
    cfg = AppConfig()
    cfg.audio.tts_tier = "xhigh"
    fake_dlg = SimpleNamespace(
        _config=cfg,
        tts_tier_combo=SimpleNamespace(currentData=lambda: "xhigh"),
        tts_device_status_label=SimpleNamespace(setText=lambda s: captured.append(s)),
    )
    SettingsDialog._refresh_tts_device_hint(fake_dlg)  # type: ignore[arg-type]
    assert captured
    hint = captured[-1]
    assert "IndexTTS 2.5" in hint
    assert "已就绪" in hint

    monkeypatch.setattr(
        sd_mod,
        "indextts25_runtime_status",
        lambda *_a, **_kw: {
            "ready": True,
            "status": "unverified",
            "backend": "vulkan",
            "reasons": ("Vulkan 后端尚未实测验证",),
            "actions": (),
        },
    )
    SettingsDialog._refresh_tts_device_hint(fake_dlg)  # type: ignore[arg-type]
    assert "未验证" in captured[-1]


@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_voicelab_ast_and_non_destructive_exit_both_shells(
    shell_name: str, tmp_path: Path
) -> None:
    import shutil
    import subprocess

    shell_path = shutil.which(shell_name)
    if not shell_path:
        pytest.skip(f"{shell_name} not installed")

    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    script_ps = str(script).replace("'", "''")
    ast_check = tmp_path / "ast_check.ps1"
    ast_check.write_text(
        f"$tokens = $null; $errors = $null\n"
        f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{script_ps}', [ref]$tokens, [ref]$errors)\n"
        f"if ($errors.Count -gt 0) {{ throw ($errors | Out-String) }}\n",
        encoding="utf-8",
    )
    ast_proc = subprocess.run(
        [shell_path, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ast_check)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert ast_proc.returncode == 0, ast_proc.stderr or ast_proc.stdout

    # Seed legacy user assets & config and verify invoking retired stub preserves them untouched.
    target_dir = tmp_path / "tts_runtime"
    data_root = tmp_path / "data_root"
    (target_dir / "checkpoints").mkdir(parents=True)
    legacy_ckpt = target_dir / "checkpoints" / "legacy.pth"
    legacy_ckpt.write_bytes(b"legacy-weights")
    (data_root / "voices" / "custom_user").mkdir(parents=True)
    user_wav = data_root / "voices" / "custom_user" / "ref.wav"
    user_wav.write_bytes(b"RIFF-user-voice")
    user_cfg = data_root / "config.json"
    user_cfg.write_text('{"tts_language": "JP"}', encoding="utf-8")

    proc = subprocess.run(
        [
            shell_path,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-TargetDir",
            str(target_dir),
            "-DataRoot",
            str(data_root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr or proc.stdout
    assert "[ERROR]" in proc.stdout
    assert "0.7.8 移除" in proc.stdout
    assert legacy_ckpt.read_bytes() == b"legacy-weights"
    assert user_wav.read_bytes() == b"RIFF-user-voice"
    assert user_cfg.read_text(encoding="utf-8") == '{"tts_language": "JP"}'


@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_checkonly_does_not_invoke_python_or_create_files_both_shells(
    shell_name: str, tmp_path: Path
) -> None:
    import json
    import shutil
    import subprocess

    shell_path = shutil.which(shell_name)
    if not shell_path:
        pytest.skip(f"{shell_name} not installed")

    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    target_dir = tmp_path / "rt_checkonly"
    proc = subprocess.run(
        [
            shell_path,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-CheckOnly",
            "-TargetDir",
            str(target_dir),
            "-PythonExe",
            str(tmp_path / "nonexistent_python.exe"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr or proc.stdout
    assert proc.stderr == "", proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ready"] is False
    assert payload["removed"] is True
    assert not target_dir.exists()


def test_format_voicelab_install_error_skips_traceback_header_and_points_to_log(
    tmp_path: Path,
) -> None:
    from openvts_live.ui.widgets.settings_dialog import _format_voicelab_install_error

    rt_dir = tmp_path / "tts_runtime"
    rt_dir.mkdir(parents=True)
    log_path = rt_dir / "install.log"
    log_path.write_text("log", encoding="utf-8")

    msg = _format_voicelab_install_error(
        [
            "[PROGRESS] 65% Installing pinned OpenVoice and MeloTTS from source...",
            "Traceback (most recent call last):",
            '  File "<string>", line 1, in <module>',
            "ModuleNotFoundError: No module named 'openvoice'",
            "[ERROR] Traceback (most recent call last):",
        ],
        last_error="Traceback (most recent call last):",
        exit_code=1,
        runtime_dir=str(rt_dir),
    )
    assert "安装失败：" in msg
    assert "Traceback (most recent call last):" not in msg
    assert "ModuleNotFoundError: No module named 'openvoice'" in msg
    assert "install.log" in msg
    assert str(rt_dir) in msg

    msg_only_header = _format_voicelab_install_error(
        [
            "[ERROR] Traceback (most recent call last):",
            "System.Management.Automation.RemoteException",
        ],
        last_error="System.Management.Automation.RemoteException",
        exit_code=1,
        runtime_dir=str(rt_dir),
    )
    assert "Traceback (most recent call last):" not in msg_only_header
    assert "RemoteException" not in msg_only_header
    assert "退出码 1" in msg_only_header
    assert "install.log" in msg_only_header

    # Preserve an already-informative error message without duplicating install.log.
    msg_existing = _format_voicelab_install_error(
        [],
        last_error=f"UniDic download failed（详看日志：{log_path}）",
        exit_code=1,
        runtime_dir=str(rt_dir),
    )
    assert msg_existing.count("install.log") == 1

    # Early failure where install.log was never created must not point at a nonexistent file.
    missing_rt = tmp_path / "never_created"
    msg_no_log = _format_voicelab_install_error(
        [],
        last_error="Specified PythonExe not found: C:\\missing\\python.exe",
        exit_code=1,
        runtime_dir=str(missing_rt),
    )
    assert "Specified PythonExe not found" in msg_no_log
    assert "install.log" not in msg_no_log


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows taskkill /T /F process-tree cancellation",
)
def test_voicelab_install_worker_cancel_kills_process_tree() -> None:
    import shutil
    import subprocess
    import threading
    import time

    from openvts_live.ui.widgets.settings_dialog import _VoiceLabInstallWorker

    shell = shutil.which("powershell.exe")
    if not shell:
        pytest.skip("PowerShell not available")

    py_cmd = f'& "{sys.executable}" -c "import time; time.sleep(15)"'
    proc = subprocess.Popen(
        [shell, "-NoProfile", "-Command", py_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    worker = _VoiceLabInstallWorker(
        runtime_dir="",
        python_exe=sys.executable,
        cancel_event=threading.Event(),
    )
    worker._proc = proc
    try:
        time.sleep(0.4)
        assert proc.poll() is None
        started = time.monotonic()
        worker.request_cancel()
        assert proc.stdout is not None
        _ = proc.stdout.read()
        proc.wait(timeout=4)
        elapsed = time.monotonic() - started
        assert elapsed < 4.0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_bootstrap_voicelab_removed_unidic_and_openvoice_downloads() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    text = script.read_text(encoding="utf-8-sig")
    assert "installUnidicCode" not in text
    assert "unidic" not in text.lower()
    assert "myshell-ai/OpenVoice" not in text
    assert "GPT-SoVITS v2ProPlus" in text
    assert "CosyVoice3" in text
    assert "IndexTTS 2.5" in text
