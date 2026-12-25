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


def test_clear_melo_bert_caches_and_engine_switch_device(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seed synthetic MeloTTS BERT global caches across ZH/JP/EN modules.
    zh_mod = types.ModuleType("melo.text.chinese_bert")
    zh_mod.models = {"bert-base-chinese": object()}  # type: ignore[attr-defined]
    jp_mod = types.ModuleType("melo.text.japanese_bert")
    jp_mod.models = {"tohoku-nlp/bert": object()}  # type: ignore[attr-defined]
    en_mod = types.ModuleType("melo.text.english_bert")
    en_mod.model = object()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "melo.text.chinese_bert", zh_mod)
    monkeypatch.setitem(sys.modules, "melo.text.japanese_bert", jp_mod)
    monkeypatch.setitem(sys.modules, "melo.text.english_bert", en_mod)

    clear_melo_bert_device_caches()
    assert zh_mod.models == {}  # type: ignore[attr-defined]
    assert jp_mod.models == {}  # type: ignore[attr-defined]
    assert en_mod.model is None  # type: ignore[attr-defined]

    # Repopulate and verify engine.switch_device(cpu -> rocm -> cpu) clears them.
    zh_mod.models["k"] = object()  # type: ignore[attr-defined]
    en_mod.model = object()  # type: ignore[attr-defined]

    gb = 1024 * 1024 * 1024
    fake_torch = _make_fake_torch(
        version="2.13.0+rocm10.0.0",
        cuda_available=True,
        hip_ver="7.15.26333",
        devices=[{"name": "AMD Radeon AI PRO R9700", "total_bytes": 32 * gb}],
    )
    rocm_rt = detect_torch_gpu_runtime(torch_module=fake_torch, directml_module=None)

    eng = OpenVoiceMixerTTSEngine(device="cpu", gpu_runtime=rocm_rt)
    assert eng.device == "cpu"
    assert eng.gpu_backend == "cpu"

    info_gpu = eng.switch_device("gpu", strict=True)
    assert info_gpu["device"] == "cuda:0"
    assert info_gpu["backend"] == "rocm"
    assert info_gpu["vendor"] == "AMD"
    assert info_gpu["gpu_name"] == "AMD Radeon AI PRO R9700"
    assert info_gpu["backend_label"] == "AMD ROCm"
    assert zh_mod.models == {}  # type: ignore[attr-defined]
    assert en_mod.model is None  # type: ignore[attr-defined]

    zh_mod.models["gpu_bert"] = object()  # type: ignore[attr-defined]
    info_cpu = eng.switch_device("cpu")
    assert info_cpu["device"] == "cpu"
    assert info_cpu["backend"] == "cpu"
    assert zh_mod.models == {}  # type: ignore[attr-defined]


def test_factory_maps_low_to_cpu_and_medium_to_gpu_with_device_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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


def test_vendored_voicelab_engine_cache_key_isolates_cpu_and_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    if importlib.util.find_spec("scipy") is None:
        scipy_mod = types.ModuleType("scipy")
        ndimage_mod = types.ModuleType("scipy.ndimage")
        ndimage_mod.minimum_filter1d = lambda arr, *_a, **_kw: arr  # type: ignore[attr-defined]
        ndimage_mod.uniform_filter1d = lambda arr, *_a, **_kw: arr  # type: ignore[attr-defined]
        scipy_mod.ndimage = ndimage_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "scipy", scipy_mod)
        monkeypatch.setitem(sys.modules, "scipy.ndimage", ndimage_mod)

    vendor_dir = Path(__file__).resolve().parents[1] / "vendor" / "voice-mixer"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from voicelab import config as vl_config
    from voicelab import storage as vl_storage
    from voicelab.embeddings import MixEntry
    from voicelab.engine import OpenVoiceEngine, _normalize_device_string

    assert _normalize_device_string("rocm:1") == "cuda:1"
    assert _normalize_device_string("gpu") == "cuda:0"
    assert _normalize_device_string("cpu") == "cpu"

    # Verify cache_key differs between device="cpu" and device="cuda:0".
    orig_voices = vl_config.VOICES_DIR
    orig_synth = vl_config.SYNTHETIC_DIR
    try:
        vl_config.VOICES_DIR = tmp_path / "voices"
        vl_config.SYNTHETIC_DIR = tmp_path / "synthetic"
        spk_dir = vl_storage.speaker_dir("spk_a", create=True)
        wav_path = spk_dir / "sample.wav"
        wav_path.write_bytes(b"RIFF0000WAVEfmt ")

        seen_keys: list[str] = []

        orig_find_cached = vl_storage.find_cached

        def _capture_find_cached(folder: str, cache_key: str) -> Any:
            seen_keys.append(cache_key)
            return SimpleNamespace(audio_path=wav_path, metadata={"cache_key": cache_key})

        vl_storage.find_cached = _capture_find_cached  # type: ignore[assignment]
        try:
            eng_cpu = OpenVoiceEngine(device="cpu")
            eng_gpu = OpenVoiceEngine(device="cuda:0")
            eng_cpu.synthesize(
                "你好",
                [MixEntry(speaker="spk_a", weight=1.0)],
                language="ZH",
                backend="melo",
            )
            eng_gpu.synthesize(
                "你好",
                [MixEntry(speaker="spk_a", weight=1.0)],
                language="ZH",
                backend="melo",
            )
        finally:
            vl_storage.find_cached = orig_find_cached  # type: ignore[assignment]

        assert len(seen_keys) == 2
        assert seen_keys[0] != seen_keys[1]
    finally:
        vl_config.VOICES_DIR = orig_voices
        vl_config.SYNTHETIC_DIR = orig_synth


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


def test_hf_mirror_fallback_retries_auto_injected_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import wave

    from openvts_live.tts import voicemixer_engine as vm

    wav_path = tmp_path / "out.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 100)

    class FileMetadataError(OSError):
        pass

    class _FakeStorage:
        @staticmethod
        def list_recordings(_speaker_id: str) -> list[str]:
            return [str(wav_path)]

    class _FakeEmbeddings:
        class MixEntry:
            def __init__(self, speaker: str, weight: float) -> None:
                self.speaker = speaker
                self.weight = weight

    # Stub already-imported huggingface_hub and transformers.utils.hub modules.
    hf_const = types.ModuleType("huggingface_hub.constants")
    hf_const.ENDPOINT = "https://hf-mirror.com"  # type: ignore[attr-defined]
    hf_const.HUGGINGFACE_CO_URL_TEMPLATE = (  # type: ignore[attr-defined]
        "https://hf-mirror.com/{repo_id}/resolve/{revision}/{filename}"
    )
    hf_dl = types.ModuleType("huggingface_hub.file_download")
    hf_dl.ENDPOINT = "https://hf-mirror.com"  # type: ignore[attr-defined]
    hf_dl.HUGGINGFACE_CO_URL_TEMPLATE = (  # type: ignore[attr-defined]
        "https://hf-mirror.com/{repo_id}/resolve/{revision}/{filename}"
    )
    hf_api = types.ModuleType("huggingface_hub.hf_api")
    hf_api.ENDPOINT = "https://hf-mirror.com"  # type: ignore[attr-defined]
    hf_api._api = object()  # type: ignore[attr-defined]
    tr_hub = types.ModuleType("transformers.utils.hub")
    tr_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT = "https://hf-mirror.com"  # type: ignore[attr-defined]
    tr_hub.HUGGINGFACE_CO_PREFIX = (  # type: ignore[attr-defined]
        "https://hf-mirror.com/{model_id}/resolve/{revision}/{filename}"
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hf_const)
    monkeypatch.setitem(sys.modules, "huggingface_hub.file_download", hf_dl)
    monkeypatch.setitem(sys.modules, "huggingface_hub.hf_api", hf_api)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", tr_hub)

    class _FlakyMirrorEngine:
        def __init__(self, fail_times: int) -> None:
            self.device = "cpu"
            self.calls: list[str] = []
            self.seen_module_endpoints: list[str] = []
            self._fail_times = fail_times

        def synthesize(self, _text: str, _mix: Any, **_kwargs: Any) -> Any:
            endpoint = os.environ.get("HF_ENDPOINT", "")
            self.calls.append(endpoint)
            self.seen_module_endpoints.append(hf_dl.ENDPOINT)  # type: ignore[attr-defined]
            if len(self.calls) <= self._fail_times:
                raise FileMetadataError(
                    "We couldn't connect to 'https://hf-mirror.com' (308 Permanent Redirect)"
                )
            return SimpleNamespace(item=SimpleNamespace(audio_path=wav_path))

    # Case 1: module-level auto-injected HF_ENDPOINT triggers fallback on a rebuilt engine.
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setattr(vm, "_AUTO_INJECTED_HF_ENDPOINT", "https://hf-mirror.com")
    flaky = _FlakyMirrorEngine(fail_times=1)
    eng_first = OpenVoiceMixerTTSEngine(
        device="cpu",
        backend_engine=flaky,
        storage_mod=_FakeStorage,
        embeddings_mod=_FakeEmbeddings,
    )
    eng_rebuilt = OpenVoiceMixerTTSEngine(
        device="cpu",
        backend_engine=flaky,
        storage_mod=_FakeStorage,
        embeddings_mod=_FakeEmbeddings,
    )
    assert eng_first is not eng_rebuilt
    res = eng_rebuilt.synthesize("你好", voice_id="melo_zh_ZH")
    assert res.engine_name == "openvoice-v2-melo"
    assert flaky.calls == ["https://hf-mirror.com", "https://huggingface.co"]
    assert flaky.seen_module_endpoints == ["https://hf-mirror.com", "https://huggingface.co"]
    assert os.environ.get("HF_ENDPOINT") == "https://huggingface.co"
    assert hf_const.ENDPOINT == "https://huggingface.co"  # type: ignore[attr-defined]
    assert hf_const.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://huggingface.co/")  # type: ignore[attr-defined]
    assert hf_dl.ENDPOINT == "https://huggingface.co"  # type: ignore[attr-defined]
    assert hf_dl.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://huggingface.co/")  # type: ignore[attr-defined]
    assert hf_api.ENDPOINT == "https://huggingface.co"  # type: ignore[attr-defined]
    assert hf_api._api is None  # type: ignore[attr-defined]
    assert tr_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT == "https://huggingface.co"  # type: ignore[attr-defined]
    assert tr_hub.HUGGINGFACE_CO_PREFIX.startswith("https://huggingface.co/")  # type: ignore[attr-defined]
    assert vm._AUTO_INJECTED_HF_ENDPOINT is None

    # Case 2: explicit user HF_ENDPOINT is NOT silently overridden.
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setattr(vm, "_AUTO_INJECTED_HF_ENDPOINT", None)
    hf_dl.ENDPOINT = "https://hf-mirror.com"  # type: ignore[attr-defined]
    flaky_user = _FlakyMirrorEngine(fail_times=1)
    eng_user = OpenVoiceMixerTTSEngine(
        device="cpu",
        backend_engine=flaky_user,
        storage_mod=_FakeStorage,
        embeddings_mod=_FakeEmbeddings,
    )
    res_user = eng_user.synthesize("你好", voice_id="melo_zh_ZH")
    assert res_user.engine_name != "openvoice-v2-melo"
    assert flaky_user.calls == ["https://hf-mirror.com"]
    assert os.environ.get("HF_ENDPOINT") == "https://hf-mirror.com"
    assert hf_dl.ENDPOINT == "https://hf-mirror.com"  # type: ignore[attr-defined]


def test_directml_melotts_receives_string_device(monkeypatch: pytest.MonkeyPatch) -> None:
    vendor_dir = Path(__file__).resolve().parents[1] / "vendor" / "voice-mixer"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from voicelab.engine import OpenVoiceEngine

    imported_dml = {"called": False}

    class _FakeTorchDevice:
        def __repr__(self) -> str:
            return "device(type='privateuseone', index=0)"

    fake_dml = types.ModuleType("torch_directml")
    fake_dml.device = lambda idx=0: _FakeTorchDevice()  # type: ignore[attr-defined]

    orig_import = __import__

    def _spy_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch_directml":
            imported_dml["called"] = True
            return fake_dml
        return orig_import(name, *args, **kwargs)

    seen_device: list[Any] = []
    fake_melo_api = types.ModuleType("melo.api")

    class _FakeTTS:
        def __init__(self, language: str, device: Any) -> None:
            # Mirrors pinned MeloTTS melo/api.py:32 (`if 'cuda' in device:`)
            _ = "cuda" in device
            seen_device.append((language, device))

    fake_melo_api.TTS = _FakeTTS  # type: ignore[attr-defined]
    fake_melo = types.ModuleType("melo")
    fake_melo.api = fake_melo_api  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch_directml", fake_dml)
    monkeypatch.setitem(sys.modules, "melo", fake_melo)
    monkeypatch.setitem(sys.modules, "melo.api", fake_melo_api)
    monkeypatch.setattr("builtins.__import__", _spy_import)

    eng = OpenVoiceEngine(device="directml:0")
    model = eng._tts_model("ZH")
    assert isinstance(model, _FakeTTS)
    assert imported_dml["called"] is True
    assert seen_device == [("ZH", "privateuseone:0")]


def test_safe_torch_load_prefers_weights_only_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pickle

    vendor_dir = Path(__file__).resolve().parents[1] / "vendor" / "voice-mixer"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from voicelab import embeddings as vl_embeddings
    from voicelab import engine as vl_engine

    calls: list[Any] = []

    def _fake_load(path: Any, map_location: Any = None, weights_only: Any = None) -> str:
        calls.append(weights_only)
        if weights_only is True:
            raise pickle.UnpicklingError("legacy global")
        return "loaded"

    fake_torch = SimpleNamespace(load=_fake_load)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    dummy = tmp_path / "m.pth"
    dummy.write_bytes(b"data")

    assert vl_engine._safe_torch_load(dummy, map_location="cpu") == "loaded"
    assert calls == [True, False]

    calls.clear()
    assert vl_embeddings._safe_torch_load(dummy, map_location="cpu") == "loaded"
    assert calls == [True, False]


def test_closed_engine_race_and_stale_close_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from openvts_live.tts import voicemixer_engine as vm

    zh_mod = types.ModuleType("melo.text.chinese_bert")
    zh_mod.models = {"active": object()}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "melo.text.chinese_bert", zh_mod)

    class _FakeSubEngine:
        def __init__(self) -> None:
            self.closed_count = 0
            self._tts_models: dict[str, Any] = {"ZH": object()}
            self._converter = object()
            self._qwen_worker = None

        def close(self) -> None:
            self.closed_count += 1

    old_eng = OpenVoiceMixerTTSEngine(device="cpu")
    new_eng = OpenVoiceMixerTTSEngine(device="cpu")

    old_sub = _FakeSubEngine()
    new_sub = _FakeSubEngine()
    old_eng._engine = old_sub
    new_eng._engine = new_sub

    monkeypatch.setattr(vm, "_LAST_ACTIVE_ENGINE_ID", id(new_eng))
    monkeypatch.setattr(vm, "_LAST_ACTIVE_TORCH_DEVICE", "cuda:0")

    # Stale old_eng.close() must NOT clear global BERT cache or new_eng ownership.
    old_eng.close()
    assert old_eng._closed is True
    assert old_eng._engine is None
    assert old_sub._tts_models == {}
    assert "active" in zh_mod.models  # type: ignore[attr-defined]
    assert id(new_eng) == vm._LAST_ACTIVE_ENGINE_ID
    assert vm._LAST_ACTIVE_TORCH_DEVICE == "cuda:0"

    # Calling synthesize on a closed engine under concurrency returns cancelled fallback.
    result_box: list[Any] = []
    old_eng._injected_engine = object()  # ensure is_real_model_ready() passes pre-lock

    def _run_synth() -> None:
        result_box.append(old_eng.synthesize("你好", voice_id="melo_zh_ZH"))

    t = threading.Thread(target=_run_synth)
    t.start()
    t.join(timeout=5)
    assert len(result_box) == 1
    assert result_box[0].engine_name != "openvoice-v2-melo"
    assert "已关闭" in result_box[0].synthesis_mode_detail

    # Active owner close DOES clear global BERT cache and device ownership.
    new_eng.close()
    assert new_sub.closed_count == 1
    assert zh_mod.models == {}  # type: ignore[attr-defined]
    assert vm._LAST_ACTIVE_ENGINE_ID is None
    assert vm._LAST_ACTIVE_TORCH_DEVICE is None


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

    # voicelab_runtime_status uses .voicelab_ready.json GPU metadata without importing torch.
    import json

    rt_dir = tmp_path / "rt"
    conv = rt_dir / "checkpoints" / "converter"
    ses = rt_dir / "checkpoints" / "base_speakers" / "ses"
    conv.mkdir(parents=True)
    ses.mkdir(parents=True)
    (conv / "config.json").write_text("{}", encoding="utf-8")
    (conv / "checkpoint.pth").write_bytes(b"ckpt")
    (ses / "zh.pth").write_bytes(b"zh")
    (rt_dir / ".voicelab_ready.json").write_text(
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
    monkeypatch.setattr(
        gpu_runtime,
        "detect_torch_gpu_runtime",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("should not probe torch")),
    )
    status = voicelab_runtime_status(rt_dir)
    assert status["ready"] is True
    assert status["gpu_available"] is True
    assert status["gpu_backend"] == "rocm"
    assert status["gpu_name"] == "AMD Radeon AI PRO R9700"
    assert "AMD ROCm" in status["summary_zh"]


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
    assert "DirectML" in text_rx6000 and "回退" in text_rx6000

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
    assert "DirectML" in text_arc and "回退" in text_arc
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
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "gpu_available" in payload
    assert "gpu_backend" in payload
    assert "torch_version" in payload
    assert payload["python_version"] != ""


def test_bootstrap_voicelab_script_guards_p1_5_6_7() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_voicelab.ps1"
    text = script.read_text(encoding="utf-8")
    # P1-2: Base64 probe invocation avoids PS 5.1 quote stripping.
    assert "ToBase64String" in text
    assert "base64.b64decode" in text
    # P1-5: RX 9060 -> gfx1200 before gfx1201 and (?![0-9]) boundary.
    assert text.index("$result.rocm_arch = 'gfx1200'") < text.index(
        "$result.rocm_arch = 'gfx1201'"
    )
    assert "(?![0-9])" in text
    # P1-6: keep logic checks backend match and re-probes before CPU fallback.
    assert "$existingTorch.gpu_backend -eq $targetAccel" in text
    assert "$postFailTorch = Get-TorchGpuStatus" in text
    # P1-7: captures pre-existing HF_ENDPOINT.
    assert "$preExistingHfEndpoint" in text
    assert "$hasPreExistingHfEndpoint" in text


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
