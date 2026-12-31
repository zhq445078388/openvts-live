"""Unit tests for v0.7.9 TTS hot-path optimizations and AMD ROCm / NVIDIA CUDA compatibility."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from openvts_live.tts import audio_resample
from openvts_live.tts.cosyvoice3_engine import (
    DEFAULT_COSYVOICE3_CHUNK_TOKENS,
    CosyVoice3TTSEngine,
    clear_cosyvoice3_probe_caches,
)
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
from openvts_live.tts.gpt_sovits_native_worker import (
    DEFAULT_SEMANTIC_HISTORY_WINDOW,
    GptSovitsWorkerHolder,
    _is_bad_audio_output,
    _verify_weights_with_fast_cache,
    probe_gpt_sovits_gpu_device,
)
from openvts_live.tts.indextts25_engine import (
    Indextts25TTSEngine,
    default_indextts25_threads,
)
from openvts_live.tts.native_ipc import (
    NativePipeClient,
    build_no_http_worker_env,
    read_ipc_frame,
    write_ipc_frame,
)
from openvts_live.tts.postprocess import postprocess_audio

# ---------------------------------------------------------------------------
# 1. AMD ROCm / NVIDIA CUDA / CPU env & FP16 probe compatibility
# ---------------------------------------------------------------------------


def test_build_no_http_worker_env_miopen_only_on_rocm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    env_auto = build_no_http_worker_env(tmp_path, backend="auto")
    assert "MIOPEN_FIND_MODE" not in env_auto

    env_cuda = build_no_http_worker_env(tmp_path, backend="cuda")
    assert "MIOPEN_FIND_MODE" not in env_cuda

    env_rocm = build_no_http_worker_env(tmp_path, backend="rocm")
    assert env_rocm.get("MIOPEN_FIND_MODE") == "FAST"

    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    env_rocm_user = build_no_http_worker_env(tmp_path, backend="rocm")
    assert env_rocm_user.get("MIOPEN_FIND_MODE") == "NORMAL"


def _make_fake_torch(*, is_rocm: bool, fp16_ok: bool = True, cuda_available: bool = True) -> Any:
    """Build a minimal fake torch module to test probe_gpt_sovits_gpu_device offline."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "float32", device: str = "cuda:0") -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.dtype = dtype
            self.device = device

        def __matmul__(self, other: _FakeTensor) -> _FakeTensor:
            if not fp16_ok and self.dtype == "float16":
                return _FakeTensor(
                    np.full((4, 4), np.nan, dtype=np.float32),
                    dtype=self.dtype,
                    device=self.device,
                )
            return _FakeTensor(self._arr @ other._arr, dtype=self.dtype, device=self.device)

        def isfinite(self) -> _FakeTensor:
            return _FakeTensor(
                np.isfinite(self._arr).astype(np.float32), dtype="bool", device=self.device
            )

        def transpose(self, *_a: Any) -> _FakeTensor:
            return self

        def view(self, *_a: Any) -> _FakeTensor:
            return self

        def all(self) -> _FakeTensor:
            return _FakeTensor(
                np.array([1.0 if bool(np.all(self._arr)) else 0.0]),
                dtype="bool",
                device=self.device,
            )

        def item(self) -> Any:
            return bool(self._arr.flat[0]) if self.dtype == "bool" else float(self._arr.flat[0])

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    class _FakeLayer:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.device = "cpu"
            self.dtype = "float32"

        def to(self, device: Any = None, dtype: Any = None) -> _FakeLayer:
            if device is not None:
                self.device = str(device)
            if dtype is not None:
                self.dtype = str(dtype)
            return self

        def __call__(self, x: _FakeTensor) -> _FakeTensor:
            arr = (
                np.ones((1, 16, 16), dtype=np.float32)
                if (fp16_ok or self.dtype != "float16")
                else np.full((1, 16, 16), np.nan, dtype=np.float32)
            )
            return _FakeTensor(arr, dtype=self.dtype, device=self.device)

    mod = types.SimpleNamespace()
    mod.float16 = "float16"
    mod.float32 = "float32"
    mod.no_grad = _FakeNoGrad
    mod.version = types.SimpleNamespace(
        hip="6.2.41133" if is_rocm else None,
        cuda=None if is_rocm else "12.4",
    )
    mod.device = lambda d: str(d)
    mod.randn = lambda shape, device="cuda:0", dtype="float32": _FakeTensor(
        np.ones(shape, dtype=np.float32), dtype=str(dtype), device=str(device)
    )
    mod.ones = lambda shape, device="cuda:0", dtype="float32": _FakeTensor(
        np.ones(shape, dtype=np.float32), dtype=str(dtype), device=str(device)
    )
    mod.isfinite = lambda t: _FakeTensor(
        np.isfinite(t._arr).astype(np.float32), dtype="bool", device=t.device
    )
    mod.matmul = lambda a, b: _FakeTensor(
        np.ones((1, 16, 16), dtype=np.float32)
        if (fp16_ok or a.dtype != "float16")
        else np.full((1, 16, 16), np.nan, dtype=np.float32),
        dtype=a.dtype,
        device=a.device,
    )
    mod.nn = types.SimpleNamespace(
        Conv1d=_FakeLayer,
        ConvTranspose1d=_FakeLayer,
        Linear=_FakeLayer,
        functional=types.SimpleNamespace(
            conv1d=lambda x, w: _FakeTensor(
                np.ones((1, 4, 4), dtype=np.float32), dtype=x.dtype, device=x.device
            )
            if (fp16_ok or x.dtype != "float16")
            else _FakeTensor(
                np.full((1, 4, 4), np.nan, dtype=np.float32), dtype=x.dtype, device=x.device
            )
        ),
    )
    sdpa_calls: list[tuple[str, bool]] = []
    mod.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            enable_flash_sdp=lambda v: sdpa_calls.append(("flash", bool(v))),
            enable_mem_efficient_sdp=lambda v: sdpa_calls.append(("mem_efficient", bool(v))),
            enable_math_sdp=lambda v: sdpa_calls.append(("math", bool(v))),
        )
    )
    mod._sdpa_calls = sdpa_calls
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        device_count=lambda: 1 if cuda_available else 0,
        get_device_name=lambda idx=0: (
            "AMD Radeon RX 7900 XTX" if is_rocm else "NVIDIA GeForce RTX 4090"
        ),
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            gcnArchName="gfx1201" if is_rocm else "", major=8, minor=9
        ),
        synchronize=lambda: None,
    )
    return mod


def test_probe_nvidia_cuda_native_fp16_and_sdpa_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    monkeypatch.delenv("OPENVTS_GSV_FORCE_FP32", raising=False)
    monkeypatch.delenv("OPENVTS_GPT_SOVITS_FORCE_FP32", raising=False)
    fake_torch = _make_fake_torch(is_rocm=False, fp16_ok=True)
    audit = probe_gpt_sovits_gpu_device(
        requested_device="cuda", requested_backend="auto", torch_module=fake_torch
    )
    assert audit["actual_backend"] == "cuda"
    assert audit["precision"] == "fp16"
    assert audit["fp16_probe_passed"] is True
    assert audit["sdpa_backend"] == "default"
    assert fake_torch._sdpa_calls == []
    assert "MIOPEN_FIND_MODE" not in os.environ

    # Force FP32 override works on NVIDIA CUDA too
    monkeypatch.setenv("OPENVTS_GSV_FORCE_FP32", "1")
    audit_fp32 = probe_gpt_sovits_gpu_device(
        requested_device="cuda", requested_backend="auto", torch_module=fake_torch
    )
    assert audit_fp32["precision"] == "fp32"
    assert audit_fp32["fp16_fallback_reason"] == "forced_fp32"


def test_probe_amd_rocm_sets_miopen_sdpa_and_fp16_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    monkeypatch.delenv("OPENVTS_GSV_FORCE_FP32", raising=False)
    fake_torch_ok = _make_fake_torch(is_rocm=True, fp16_ok=True)
    audit_ok = probe_gpt_sovits_gpu_device(
        requested_device="rocm", requested_backend="auto", torch_module=fake_torch_ok
    )
    assert audit_ok["actual_backend"] == "rocm"
    assert audit_ok["precision"] == "fp16"
    if sys.platform == "win32":
        # The RDNA4 SDPA MATH workaround is scoped to Windows ROCm.
        assert audit_ok["sdpa_backend"] == "math"
        assert ("flash", False) in fake_torch_ok._sdpa_calls
        assert ("math", True) in fake_torch_ok._sdpa_calls
    else:
        assert audit_ok["sdpa_backend"] == "default"
        assert fake_torch_ok._sdpa_calls == []
    assert os.environ.get("MIOPEN_FIND_MODE") == "FAST"

    # When FP16 probe fails (NaN), stay on GPU ROCm with FP32 (do NOT falsely fall back to CPU)
    fake_torch_nan = _make_fake_torch(is_rocm=True, fp16_ok=False)
    audit_nan = probe_gpt_sovits_gpu_device(
        requested_device="rocm", requested_backend="auto", torch_module=fake_torch_nan
    )
    assert audit_nan["actual_backend"] == "rocm"
    assert audit_nan["used_cpu_fallback"] is False
    assert audit_nan["precision"] == "fp32"
    assert audit_nan["fp16_probe_passed"] is False


def test_probe_cpu_stays_fp32_without_gpu_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVTS_GSV_FORCE_FP32", raising=False)
    fake_torch = _make_fake_torch(is_rocm=False, cuda_available=False)
    audit = probe_gpt_sovits_gpu_device(
        requested_device="cpu", requested_backend="cpu", torch_module=fake_torch
    )
    assert audit["actual_backend"] == "cpu"
    assert audit["precision"] == "fp32"
    assert audit["used_cpu_fallback"] is False


def test_bad_audio_output_detection() -> None:
    t = np.linspace(0.0, 0.2, 6400, dtype=np.float32)
    good = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    assert _is_bad_audio_output(good)[0] is False

    nan_wav = good.copy()
    nan_wav[10] = np.nan
    assert _is_bad_audio_output(nan_wav)[0] is True

    inf_wav = good.copy()
    inf_wav[10] = np.inf
    assert _is_bad_audio_output(inf_wav)[0] is True

    silent = np.zeros(4000, dtype=np.float32)
    assert _is_bad_audio_output(silent)[0] is True


# ---------------------------------------------------------------------------
# 2. Portable weight cache (relative paths only) & GE cache in worker
# ---------------------------------------------------------------------------


def test_weight_verify_fast_cache_uses_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts import gpt_sovits_native_worker as worker_mod

    wdir = tmp_path / "weights"
    sub = wdir / "sub"
    sub.mkdir(parents=True)
    f1 = sub / "model.bin"
    f1.write_bytes(b"hello-weights-v079")

    sha = hashlib.sha256(b"hello-weights-v079").hexdigest()
    pinned = {"sub/model.bin": (18, sha)}

    calls: list[Path] = []

    def _counting_verify(d: Path, *, verify_sha256: bool = True) -> dict[str, Any]:
        if verify_sha256:
            calls.append(d)
        return {"ok": True, "digests": {"sub/model.bin": sha}}

    import openvts_live.storage.gpt_sovits_assets as gsv_assets_mod

    monkeypatch.setattr(gsv_assets_mod, "PINNED_V2PROPLUS_WEIGHTS", pinned)
    monkeypatch.setattr(worker_mod, "PINNED_V2PROPLUS_WEIGHTS", pinned)
    monkeypatch.setattr(worker_mod, "verify_gpt_sovits_weights", _counting_verify)

    d1 = _verify_weights_with_fast_cache(wdir, verify_sha256=True)
    assert d1["ok"] is True
    assert len(calls) == 1

    cache_file = wdir / ".weights_verified_cache.json"
    assert cache_file.is_file()
    raw = cache_file.read_text(encoding="utf-8")
    # Strict portability check: no absolute path string written into cache file
    assert str(tmp_path) not in raw
    parsed = json.loads(raw)
    assert "sub/model.bin" in parsed["files"]

    # Second verification hits cache without recomputing sha256
    d2 = _verify_weights_with_fast_cache(wdir, verify_sha256=True)
    assert d2.get("fast_cache_hit") is True
    assert len(calls) == 1


def test_worker_resolve_ge_mix_caches_by_key(tmp_path: Path) -> None:
    from openvts_live.storage.voice_vectors import serialize_gpt_sovits_ge_npz

    holder = GptSovitsWorkerHolder(weights_dir=tmp_path, code_dir=tmp_path)
    ge = np.ones((1, 1024, 1), dtype=np.float32) * 0.25
    npz_bytes = serialize_gpt_sovits_ge_npz(
        ge,
        recipe_digest="a" * 64,
        s2g_sha256="b" * 64,
        sv_sha256="c" * 64,
    )
    arr1, hit1 = holder.resolve_ge_mix(ge_cache_key="k1", payload=npz_bytes)
    assert hit1 is False
    assert arr1.shape == (1, 1024, 1)

    # Subsequent call with empty payload hits worker in-memory cache
    arr2, hit2 = holder.resolve_ge_mix(ge_cache_key="k1", payload=b"")
    assert hit2 is True
    assert np.allclose(arr1, arr2)


def test_gpt_sovits_engine_medium_defaults_fp16(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENVTS_GSV_FORCE_FP32", raising=False)
    monkeypatch.delenv("OPENVTS_GPT_SOVITS_FORCE_FP32", raising=False)
    eng = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path, tier="medium", device="gpu")
    assert eng.precision == "fp16"

    monkeypatch.setenv("OPENVTS_GSV_FORCE_FP32", "1")
    eng_fp32 = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path, tier="medium", device="gpu")
    assert eng_fp32.precision == "fp32"

    eng_cpu = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path, tier="low", device="cpu")
    assert eng_cpu.precision == "fp32"


# ---------------------------------------------------------------------------
# 3. Native IPC write coalescing & read_frame(timeout=...) deadlock guard
# ---------------------------------------------------------------------------


def test_write_ipc_frame_coalesces_small_payload() -> None:
    writes: list[bytes] = []

    class _CountingStream(io.BytesIO):
        def write(self, b: Any) -> int:
            writes.append(bytes(b))
            return super().write(b)

    import threading

    buf = _CountingStream()
    write_ipc_frame(buf, threading.Lock(), {"type": "chunk", "idx": 1}, b"\x00\x01\x02\x03")
    assert len(writes) == 1
    buf.seek(0)
    frame = read_ipc_frame(buf)
    assert frame is not None
    hdr, payload = frame
    assert hdr["type"] == "chunk"
    assert payload == b"\x00\x01\x02\x03"


def test_native_pipe_client_read_frame_timeout_kills_hung_worker() -> None:
    # Spawn a tiny Python child that sends ready frame, then sleeps forever without replying.
    script = (
        "import json, struct, sys, time; "
        "hdr = json.dumps({'type': 'ready', 'ok': True}).encode('utf-8'); "
        "sys.stdout.buffer.write(struct.pack('>I', len(hdr)) + hdr + struct.pack('>I', 0)); "
        "sys.stdout.buffer.flush(); "
        "time.sleep(30)"
    )
    client = NativePipeClient(
        [sys.executable, "-u", "-c", script],
        env=dict(os.environ),
        startup_timeout_sec=10.0,
        name="test-hung-worker",
    )
    try:
        assert client.ready.get("type") == "ready"
        with pytest.raises(TimeoutError):
            client.read_frame(timeout=0.15)
        assert not client.is_alive()
    finally:
        client.kill()


# ---------------------------------------------------------------------------
# 4. CosyVoice3 chunk_tokens=20 & CLI / vulkaninfo probe caches
# ---------------------------------------------------------------------------


def test_cosyvoice3_default_chunk_tokens_and_probe_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_COSYVOICE3_CHUNK_TOKENS == 20
    clear_cosyvoice3_probe_caches()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "cosyvoice-cli.exe"
    cli.write_bytes(b"fake-cli")

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        calls.append(list(cmd))
        if cmd[0] == "vulkaninfo":
            out = (
                "GPU0:\n"
                "\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
                "\tdeviceName = RX 7900\n"
            )
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        out = "Available backends:\n  Vulkan0: AMD RX 7900\n  CPU: CPU\n"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr("openvts_live.tts.cosyvoice3_engine.subprocess.run", _fake_run)
    eng = CosyVoice3TTSEngine(runtime_dir=tmp_path)
    assert eng.chunk_tokens == 20

    # _probe_backends cached across repeated calls
    b1 = eng._probe_backends(bin_dir)
    b2 = eng._probe_backends(bin_dir)
    assert b1 == b2
    assert sum(1 for c in calls if str(cli) in c[0]) == 1

    # _select_vulkan_gpu_index cached across repeated calls
    v1 = eng._select_vulkan_gpu_index()
    v2 = eng._select_vulkan_gpu_index()
    assert v1 == ("0", "RX 7900")
    assert v2 == v1
    assert sum(1 for c in calls if c[0] == "vulkaninfo") == 1


# ---------------------------------------------------------------------------
# 5. IndexTTS 2.5 threads default, ref cache & disconnect retry
# ---------------------------------------------------------------------------


def test_indextts25_default_threads_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVTS_INDEXTTS25_THREADS", raising=False)
    expected = max(4, min((os.cpu_count() or 8) // 2, 8))
    assert default_indextts25_threads() == expected

    monkeypatch.setenv("OPENVTS_INDEXTTS25_THREADS", "6")
    assert default_indextts25_threads() == 6


def test_indextts25_synthesize_disconnect_restarts_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF0000WAVEfmt ")

    eng = Indextts25TTSEngine(runtime_dir=None, threads=4)
    monkeypatch.setattr(
        eng,
        "_prepare_reference_wav",
        lambda **_kw: (ref_wav, "explicit_wav", False, []),
    )

    t = np.linspace(0.0, 0.25, 5512, dtype=np.float32)
    pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype("<f4").tobytes()

    created_workers: list[Any] = []
    stop_calls = 0

    class _FakeWorker:
        def __init__(self, idx: int, fail_eof: bool) -> None:
            self.idx = idx
            self.fail_eof = fail_eof
            self.req_id = ""
            self._step = 0

        def send(self, msg: dict[str, Any]) -> None:
            self.req_id = str(msg.get("req_id") or "")
            self._step = 0

        def read_frame(self, timeout: float | None = None) -> tuple[dict[str, Any], bytes] | None:
            if self.fail_eof:
                return None
            self._step += 1
            if self._step == 1:
                return ({"type": "chunk", "req_id": self.req_id, "sample_rate": 22050}, pcm)
            return ({"type": "done", "req_id": self.req_id, "ok": True}, b"")

        def stderr_tail(self) -> str:
            return "mock-eof"

    def _fake_ensure() -> Any:
        idx = len(created_workers)
        w = _FakeWorker(idx=idx, fail_eof=(idx == 0))
        created_workers.append(w)
        return w

    def _fake_stop() -> None:
        nonlocal stop_calls
        stop_calls += 1

    monkeypatch.setattr(eng, "is_real_model_ready", lambda **_kw: True)
    monkeypatch.setattr(eng, "_ensure_native_worker", _fake_ensure)
    monkeypatch.setattr(eng, "_stop_server_locked", _fake_stop)

    res = eng.synthesize("你好世界")
    assert len(created_workers) == 2
    assert stop_calls >= 1
    assert res.samples.size > 0


def test_indextts25_cached_sha256_and_ref_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"fake-wav-bytes")
    eng = Indextts25TTSEngine(runtime_dir=tmp_path)

    sha_calls = 0

    def _fake_sha(_p: Path) -> str:
        nonlocal sha_calls
        sha_calls += 1
        return "deadbeef"

    monkeypatch.setattr("openvts_live.tts.indextts25_engine.file_sha256", _fake_sha)
    assert eng._cached_file_sha256(wav) == "deadbeef"
    assert eng._cached_file_sha256(wav) == "deadbeef"
    assert sha_calls == 1

    prep_calls = 0

    def _fake_prep(raw_wav: Path, _runtime_dir: Path, **_kw: Any) -> dict[str, Any]:
        nonlocal prep_calls
        prep_calls += 1
        return {"ref_path": str(raw_wav), "used_derived_copy": False, "warning_zh": ""}

    monkeypatch.setattr(
        "openvts_live.tts.indextts25_engine.prepare_indextts25_reference_for_runtime",
        _fake_prep,
    )
    monkeypatch.setattr(
        eng,
        "_resolve_raw_reference_wav",
        lambda **_kw: (wav, "explicit_wav", False),
    )
    p1, _, _, _ = eng._prepare_reference_wav(
        voice_profile=None, voice_id=None, reference_wav=wav, language="ZH"
    )
    p2, _, _, _ = eng._prepare_reference_wav(
        voice_profile=None, voice_id=None, reference_wav=wav, language="ZH"
    )
    assert p1 == p2 == wav
    assert prep_calls == 1


# ---------------------------------------------------------------------------
# 6. Audio resample decoupling & postprocess collect_stats=False
# ---------------------------------------------------------------------------


def test_audio_resample_standalone_and_postprocess_skip_stats() -> None:
    src = np.sin(np.linspace(0.0, 20.0, 2400, dtype=np.float32)).reshape(-1, 1)
    out = audio_resample.resample_bandlimited_multichannel(src, 24000, 32000)
    assert out.shape[1] == 1
    assert abs(out.shape[0] - 3200) <= 2

    mono = src[:, 0]
    y_with, stats_with = postprocess_audio(mono, 24000, collect_stats=True)
    y_without, stats_without = postprocess_audio(mono, 24000, collect_stats=False)
    assert np.allclose(y_with, y_without)
    assert "rms_before_dbfs" in stats_with
    assert stats_with["rms_before_dbfs"] is not None
    assert stats_without["rms_before_dbfs"] is None


# ---------------------------------------------------------------------------
# 7. Factory defaults, Service event-driven bridge & Orchestrator tier switch
# ---------------------------------------------------------------------------


def test_factory_defaults_high_and_xhigh(tmp_path: Path) -> None:
    hardware_report = {
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4060",
            "vendor": "NVIDIA",
            "dedicated_vram_mb": 8192,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
        "cpu_cores": 8,
        "ram_mb": 16384,
    }
    cfg_high = types.SimpleNamespace(
        tts_tier="high",
        tts_runtime_dir=str(tmp_path),
        tts_language="ZH",
        tts_device="cpu",
        tts_fallback_to_cpu=True,
    )
    eng_high = create_tts_engine(cfg_high, hardware_report=hardware_report)
    assert isinstance(eng_high, CosyVoice3TTSEngine)
    assert eng_high.chunk_tokens == 20

    cfg_xhigh = types.SimpleNamespace(
        tts_tier="xhigh",
        tts_runtime_dir=str(tmp_path),
        tts_language="ZH",
        tts_device="cpu",
        tts_fallback_to_cpu=True,
    )
    eng_xhigh = create_tts_engine(cfg_xhigh, hardware_report=hardware_report)
    assert isinstance(eng_xhigh, Indextts25TTSEngine)
    assert eng_xhigh.threads >= 4


def test_service_bounded_bridge_put_wakes_on_event() -> None:
    from openvts_live.tts.service import TTSService

    svc = TTSService.__new__(TTSService)
    svc._closing = False

    async def _run() -> bool:
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=1)
        q.put_nowait(("chunk", 1))
        space_evt = asyncio.Event()
        prepared = types.SimpleNamespace(stop_event=types.SimpleNamespace(is_set=lambda: False))

        async def _consumer() -> None:
            await asyncio.sleep(0.01)
            await q.get()
            space_evt.set()

        consumer_task = asyncio.create_task(_consumer())
        ok = await svc._bounded_bridge_put(q, ("chunk", 2), prepared, space_evt=space_evt)
        await consumer_task
        return ok and q.qsize() == 1

    assert asyncio.run(_run()) is True


def test_orchestrator_switch_tts_tier_cancels_warmup_and_joins_dispose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.runtime.orchestrator import LiveSessionOrchestrator

    orch = LiveSessionOrchestrator.__new__(LiveSessionOrchestrator)
    orch.config = types.SimpleNamespace(
        data_dir=tmp_path,
        audio=types.SimpleNamespace(tts_tier="medium", tts_runtime_dir=str(tmp_path)),
    )
    orch.repo = None
    invalidate_mock = MagicMock()
    refresh_mock = MagicMock()
    orch.invalidate_ack_cache = invalidate_mock
    orch.refresh_tts_capabilities = refresh_mock

    tts_svc = MagicMock()
    orch.tts_service = tts_svc

    fake_engine = object()
    monkeypatch.setattr(
        "openvts_live.tts.factory.create_tts_engine", lambda *_a, **_kw: fake_engine
    )

    orch.switch_tts_tier("high")
    invalidate_mock.assert_called_once_with(cancel_warmup=True)
    tts_svc.replace_synthesizer.assert_called_once_with(fake_engine)
    tts_svc.join_pending_disposes.assert_called_once_with(timeout=5.0)
    refresh_mock.assert_called_once_with("high")


def test_default_semantic_history_window_constant() -> None:
    assert DEFAULT_SEMANTIC_HISTORY_WINDOW >= 32
