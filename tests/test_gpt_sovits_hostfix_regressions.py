"""Distinguishing regression tests for Stage 3b GPT-SoVITS host fixes.

Covers:
1. Lazy PEP 562 imports in openvts_live.tts (no eager httpx/factory/cosyvoice3 load
   on ``python -m openvts_live.tts.gpt_sovits_native_worker``; public API preserved).
2. Worker env GPU visibility for rocm/auto/cuda vs strict CPU isolation.
3. Worker reference WAV loading uses soundfile (works even when torchaudio.load raises TorchCodec ImportError).
4. Hardware tier downgrade never reverse-upgrades medium/high up to xhigh on CPU-only hosts.
5. gpt_ge_resolver (path, reason) tuple cache hit on fresh engine + unexpected errors NOT swallowed.
6. resample_32k_to_24k_rawgain pure-NumPy fallback returns 1D mono shape (24000,) with rawgain intact.
7. synthesize(apply_postprocess=True, seed=...) handles postprocess_audio tuple return and forwards per-call seed.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.storage.gpt_sovits_assets import compute_gpt_sovits_ge_model_version
from openvts_live.storage.hardware import resolve_allowed_tts_tier
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_vectors import (
    compute_preset_recipe_digest,
    serialize_gpt_sovits_ge_npz,
)
from openvts_live.tts.gpt_sovits_engine import (
    GPT_SOVITS_SAMPLE_RATE,
    GptSovitsV2ProPlusEngine,
    encode_pcm16_wav_bytes,
    resample_32k_to_24k_rawgain,
)
from openvts_live.tts.gpt_sovits_native_worker import GptSovitsWorkerHolder
from openvts_live.tts.native_ipc import build_no_http_worker_env


def _make_voice_pack(tmp_path: Path, pack_id: str = "vp_reg") -> VoicePack:
    wav = tmp_path / f"{pack_id}_a.wav"
    t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
    wav.write_bytes(encode_pcm16_wav_bytes(0.2 * np.sin(2 * math.pi * 220 * t), 24000))
    return VoicePack(
        id=pack_id,
        name="Reg Voice",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                weight=1.0,
            )
        ],
    )


class _SimplePipeWorker:
    def __init__(self, s2g_sha: str = "a" * 64, sv_sha: str = "b" * 64) -> None:
        self.ready = {
            "type": "ready",
            "actual_backend": "cpu",
            "actual_device": "cpu",
            "actual_device_name": "CPU",
            "used_cpu_fallback": False,
            "fallback_reason": "",
            "module_placement": {},
            "weight_digests": {
                "v2Pro/s2Gv2ProPlus.pth": s2g_sha,
                "sv/pretrained_eres2netv2w24s4ep4.ckpt": sv_sha,
            },
        }
        self._s2g_sha = s2g_sha
        self._sv_sha = sv_sha
        self._q: deque[tuple[dict[str, Any], bytes]] = deque()
        self.sent_cmds: list[dict[str, Any]] = []
        self.extract_calls = 0
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def send_cancel(self, req_id: str) -> None:
        _ = req_id

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        _ = payload
        self.sent_cmds.append(dict(header))
        cmd = header.get("cmd")
        req_id = header.get("req_id")
        if cmd == "extract_ge":
            self.extract_calls += 1
            ge = np.linspace(0.1, 0.9, 1024, dtype=np.float32).reshape(1, 1024, 1)
            blob = serialize_gpt_sovits_ge_npz(
                ge,
                recipe_digest=str(header["recipe_digest"]),
                s2g_sha256=self._s2g_sha,
                sv_sha256=self._sv_sha,
            )
            self._q.append(({"type": "ge_result", "req_id": req_id}, blob))
        elif cmd == "synthesize_stream":
            t = np.arange(3200, dtype=np.float32) / float(GPT_SOVITS_SAMPLE_RATE)
            pcm = (0.25 * np.sin(2.0 * math.pi * 240.0 * t)).astype(np.float32)
            self._q.append(
                (
                    {
                        "type": "chunk",
                        "req_id": req_id,
                        "chunk_index": 0,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "is_final": True,
                        "tokens": 10,
                    },
                    pcm.tobytes(),
                )
            )
            self._q.append(
                (
                    {
                        "type": "done",
                        "req_id": req_id,
                        "cancelled": False,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                    },
                    b"",
                )
            )

    def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
        return self._q.popleft() if self._q else None

    def close(self) -> None:
        self._alive = False

    def kill(self) -> None:
        self._alive = False


def test_tts_package_lazy_import_keeps_worker_free_of_httpx_and_preserves_api() -> None:
    code = (
        "import sys; "
        "import openvts_live.tts.gpt_sovits_native_worker as w; "
        "assert 'httpx' not in sys.modules, 'httpx leaked'; "
        "assert 'openvts_live.tts.factory' not in sys.modules, 'factory leaked'; "
        "assert 'openvts_live.tts.cosyvoice3_engine' not in sys.modules, 'cv3 leaked'; "
        "import openvts_live.tts as tts; "
        "assert callable(tts.create_tts_engine); "
        "assert 'GptSovitsV2ProPlusEngine' in tts.__all__; "
        "assert hasattr(tts, 'postprocess_audio'); "
        "assert callable(w.main); "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "LAZY_OK" in proc.stdout


def test_worker_env_rocm_auto_visibility_vs_cpu_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)

    env_cpu = build_no_http_worker_env(tmp_path, backend="cpu")
    assert env_cpu["CUDA_VISIBLE_DEVICES"] == ""
    assert env_cpu["HIP_VISIBLE_DEVICES"] == ""
    assert env_cpu["ROCR_VISIBLE_DEVICES"] == ""
    assert env_cpu["GGML_VK_DISABLE"] == "1"

    env_cuda = build_no_http_worker_env(tmp_path, backend="cuda")
    assert env_cuda["CUDA_VISIBLE_DEVICES"] == "0"
    assert env_cuda["HIP_VISIBLE_DEVICES"] == ""
    assert env_cuda["ROCR_VISIBLE_DEVICES"] == ""

    env_rocm = build_no_http_worker_env(tmp_path, backend="rocm")
    assert env_rocm["HIP_VISIBLE_DEVICES"] == "0,1"
    assert env_rocm["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert env_rocm["MIOPEN_FIND_MODE"] == "FAST"

    env_auto = build_no_http_worker_env(tmp_path, backend="auto")
    assert env_auto["CUDA_VISIBLE_DEVICES"] == "0"
    assert env_auto["HIP_VISIBLE_DEVICES"] == "0,1"
    assert env_auto["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert "MIOPEN_FIND_MODE" not in env_auto


def test_engine_passes_rocm_auto_cuda_cpu_env_backend_to_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openvts_live.tts.gpt_sovits_engine as eng_mod

    seen: list[str] = []

    def _fake_build(dll_dir: Path, *, private_tmp_dir: Path | None = None, backend: str = "cpu") -> dict[str, str]:
        _ = dll_dir, private_tmp_dir
        seen.append(backend)
        return {}

    class _FakeClient:
        ready: dict[str, Any] = {"actual_backend": "cpu", "actual_device": "cpu"}

        def is_alive(self) -> bool:
            return True

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "build_no_http_worker_env", _fake_build)
    monkeypatch.setattr(eng_mod, "NativePipeClient", lambda *a, **kw: _FakeClient())
    monkeypatch.setattr(
        eng_mod,
        "gpt_sovits_runtime_status",
        lambda *a, **kw: {
            "ready": True,
            "weights_dir": str(tmp_path),
            "code_dir": str(tmp_path),
            "python_exe": sys.executable,
            "pydeps_dir": "",
            "reason_zh": "ok",
            "s2g_sha256": "a" * 64,
            "sv_sha256": "b" * 64,
        },
    )

    for tier, dev, req_be, expected_env_be in (
        ("low", "cpu", "rocm", "cpu"),
        ("medium", "gpu", "rocm", "rocm"),
        ("medium", "gpu", "auto", "auto"),
        ("medium", "gpu", "cuda", "cuda"),
        ("medium", "gpu", "cpu", "cpu"),
    ):
        eng = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path, tier=tier, device=dev, gpu_backend=req_be)
        eng._ensure_worker()
        eng.close()
        assert seen[-1] == expected_env_be


def test_worker_extract_ge_uses_soundfile_not_torchaudio_load(tmp_path: Path) -> None:
    wav_path = tmp_path / "stereo_24k.wav"
    t = np.linspace(0.0, 0.1, 2400, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * math.pi * 220 * t), 0.1 * np.sin(2 * math.pi * 330 * t)], axis=1)
    sf.write(str(wav_path), stereo, 24000, subtype="PCM_16")

    class _ArrTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)
            self.shape = self.arr.shape

        def float(self) -> _ArrTensor:
            return self

        def mean(self, dim: int, keepdim: bool = False) -> _ArrTensor:
            return _ArrTensor(self.arr.mean(axis=dim, keepdims=keepdim))

        def abs(self) -> _ArrTensor:
            return _ArrTensor(np.abs(self.arr))

        def max(self) -> _ArrTensor:
            return _ArrTensor(np.asarray(np.max(self.arr)))

        def __gt__(self, other: float) -> bool:
            return bool(float(self.arr) > other)

        def size(self, dim: int) -> int:
            return int(self.arr.shape[dim])

        def to(self, *args: Any, **kwargs: Any) -> _ArrTensor:
            _ = args, kwargs
            return self

        def unsqueeze(self, dim: int) -> _ArrTensor:
            return _ArrTensor(np.expand_dims(self.arr, axis=dim))

        def detach(self) -> _ArrTensor:
            return self

        def cpu(self) -> _ArrTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __getitem__(self, key: Any) -> _ArrTensor:
            return _ArrTensor(self.arr[key])

        def __mul__(self, other: Any) -> _ArrTensor:
            rhs = other.arr if isinstance(other, _ArrTensor) else other
            return _ArrTensor(self.arr * rhs)

        def __add__(self, other: Any) -> _ArrTensor:
            rhs = other.arr if isinstance(other, _ArrTensor) else other
            return _ArrTensor(self.arr + rhs)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    def _boom_load(*args: Any, **kwargs: Any) -> Any:
        _ = args, kwargs
        raise ImportError("TorchCodec is required for load_with_torchcodec")

    resampled_srs: list[tuple[int, int]] = []

    def _fake_resample(wav: _ArrTensor, src_sr: int, dst_sr: int) -> _ArrTensor:
        resampled_srs.append((src_sr, dst_sr))
        return wav

    holder = GptSovitsWorkerHolder(weights_dir=tmp_path, code_dir=tmp_path)
    holder.vits_sr = 32000
    holder.hps = {"data": {"filter_length": 2048, "hop_length": 640, "win_length": 2048}}
    holder.device_obj = "cpu"
    holder.model_dtype = np.float32
    holder.torch = types.SimpleNamespace(
        float32=np.float32,
        from_numpy=lambda arr: _ArrTensor(arr),
        no_grad=_NoGrad,
        LongTensor=lambda data: _ArrTensor(np.asarray(data)),
        unsqueeze=lambda t, dim: t.unsqueeze(dim),
    )
    holder.torchaudio = types.SimpleNamespace(
        load=_boom_load,
        functional=types.SimpleNamespace(resample=_fake_resample),
    )
    holder._spectrogram_torch = lambda wav, *a, **kw: _ArrTensor(np.ones((1, 1025, 12), dtype=np.float32))
    holder._Kaldi = types.SimpleNamespace(fbank=lambda *a, **kw: _ArrTensor(np.ones((10, 80), dtype=np.float32)))
    holder._commons = types.SimpleNamespace(sequence_mask=lambda *a, **kw: _ArrTensor(np.ones((1, 12), dtype=np.float32)))
    holder.sv_net = types.SimpleNamespace(forward3=lambda fb: _ArrTensor(np.ones((1, 20480), dtype=np.float32)))
    holder.vits_model = types.SimpleNamespace(
        ref_enc=lambda *a, **kw: _ArrTensor(np.full((1, 1024, 1), 0.25, dtype=np.float32)),
        sv_emb=lambda x: _ArrTensor(np.full((1, 1024), 0.5, dtype=np.float32)),
        prelu=lambda x: x,
    )

    ge = holder._extract_ge_for_wav(wav_path)
    assert ge.shape == (1, 1024, 1)
    assert np.allclose(ge, 0.75)
    assert resampled_srs == [(24000, 32000), (32000, 16000)]
    # Stem cache hit
    _ = holder._extract_ge_for_wav(wav_path)
    assert hashlib.sha256(wav_path.read_bytes()).hexdigest() in holder._stem_ge_cache


def test_resolve_allowed_tts_tier_never_upgrades_on_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", raising=False)

    hw_cpu_only = {
        "best_gpu": None,
        "cpu_cores": 8,
        "ram_mb": 16384,
        "allowed_tiers": ["low", "xhigh"],
        "tier_restrictions": {"medium": "无独显", "high": "无独显"},
    }
    assert resolve_allowed_tts_tier("medium", hardware_report=hw_cpu_only)[:2] == ("low", True)
    assert resolve_allowed_tts_tier("high", hardware_report=hw_cpu_only)[:2] == ("low", True)
    assert resolve_allowed_tts_tier("xhigh", hardware_report=hw_cpu_only)[:2] == ("xhigh", False)
    assert resolve_allowed_tts_tier("low", hardware_report=hw_cpu_only)[:2] == ("low", False)

    hw_no_high = {
        "best_gpu": None,
        "cpu_cores": 8,
        "ram_mb": 16384,
        "allowed_tiers": ["low", "medium", "xhigh"],
        "tier_restrictions": {"high": "显存不足"},
    }
    assert resolve_allowed_tts_tier("high", hardware_report=hw_no_high)[:2] == ("medium", True)

    hw_no_xhigh = {
        "best_gpu": None,
        "cpu_cores": 4,
        "ram_mb": 4096,
        "allowed_tiers": ["low", "medium", "high"],
        "tier_restrictions": {"xhigh": "内存不足"},
    }
    assert resolve_allowed_tts_tier("xhigh", hardware_report=hw_no_xhigh)[:2] == ("high", True)


def test_gpt_ge_resolver_tuple_hits_persistent_cache_and_does_not_swallow_errors(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    vp = _make_voice_pack(tmp_path)
    repo.save_voice_pack(vp)
    hooks = repo.tts_engine_hooks()

    from openvts_live.storage.gpt_sovits_assets import PINNED_V2PROPLUS_WEIGHTS

    s2g = PINNED_V2PROPLUS_WEIGHTS["v2Pro/s2Gv2ProPlus.pth"][1]
    sv = PINNED_V2PROPLUS_WEIGHTS["sv/pretrained_eres2netv2w24s4ep4.ckpt"][1]
    worker1 = _SimplePipeWorker(s2g, sv)
    eng1 = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: worker1,
        gpt_ge_resolver=hooks["gpt_ge_resolver"],
        gpt_ge_saver=hooks["gpt_ge_saver"],
    )
    _npz1, hit1, _meta1 = eng1.extract_or_blend_ge(vp)
    assert hit1 is False
    assert worker1.extract_calls == 1
    eng1.close()

    # Fresh engine instance with NO mem cache MUST hit persistent repository cache via (path, reason) tuple!
    vp_reloaded = repo.get_voice_pack(vp.id)
    worker2 = _SimplePipeWorker(s2g, sv)
    eng2 = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: worker2,
        gpt_ge_resolver=hooks["gpt_ge_resolver"],
        gpt_ge_saver=hooks["gpt_ge_saver"],
    )
    _npz2, hit2, _meta2 = eng2.extract_or_blend_ge(vp_reloaded)
    assert hit2 is True
    assert worker2.extract_calls == 0
    eng2.close()

    # Unexpected resolver exception MUST propagate (not swallowed).
    def _broken_resolver(*args: Any, **kwargs: Any) -> Any:
        _ = args, kwargs
        raise RuntimeError("resolver_boom")

    eng3 = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: _SimplePipeWorker(s2g, sv),
        gpt_ge_resolver=_broken_resolver,
    )
    with pytest.raises(RuntimeError, match="resolver_boom"):
        eng3.extract_or_blend_ge(vp_reloaded)
    eng3.close()

    # Unexpected saver exception MUST propagate (not swallowed).
    def _broken_saver(*args: Any, **kwargs: Any) -> Any:
        _ = args, kwargs
        raise RuntimeError("saver_boom")

    eng4 = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: _SimplePipeWorker(s2g, sv),
        gpt_ge_saver=_broken_saver,
    )
    with pytest.raises(RuntimeError, match="saver_boom"):
        eng4.extract_or_blend_ge(vp)
    eng4.close()

    # Corrupted cached .gsv_ge.npz (ValueError) must re-extract cleanly.
    bad_file = tmp_path / "bad.gsv_ge.npz"
    bad_file.write_bytes(b"corrupt")
    worker5 = _SimplePipeWorker(s2g, sv)
    eng5 = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: worker5,
        gpt_ge_resolver=lambda *a, **kw: (bad_file, "ok"),
    )
    _npz5, hit5, _meta5 = eng5.extract_or_blend_ge(vp)
    assert hit5 is False
    assert worker5.extract_calls == 1
    eng5.close()


def test_resample_32k_to_24k_rawgain_numpy_fallback_returns_1d_mono(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "scipy.signal", None)
    t = np.arange(32000, dtype=np.float32) / 32000.0
    quiet = (0.18 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
    out24, method = resample_32k_to_24k_rawgain(quiet, src_sr=32000)
    assert method == "numpy_bandlimited_sinc_v1"
    assert out24.shape == (24000,)
    assert out24.dtype == np.float32
    assert 0.15 <= float(np.max(np.abs(out24))) <= 0.21


def test_synthesize_handles_postprocess_tuple_and_forwards_per_call_seed(tmp_path: Path) -> None:
    vp = _make_voice_pack(tmp_path)
    worker = _SimplePipeWorker()
    eng = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        seed=42,
        worker_factory=lambda: worker,
    )
    audio = eng.synthesize("你好，种子与后处理测试。", voice_profile=vp, seed=2025, apply_postprocess=True)
    assert isinstance(audio.samples, np.ndarray)
    assert audio.samples.ndim == 1
    assert audio.duration_sec > 0.0
    synth_cmds = [c for c in worker.sent_cmds if c.get("cmd") == "synthesize_stream"]
    assert len(synth_cmds) == 1
    assert synth_cmds[0]["seed"] == 2025
    assert eng.seed == 42  # Per-call seed must not mutate engine default
    # Also ensure compute_preset_recipe_digest import stays valid
    assert len(compute_preset_recipe_digest(vp)) == 64
    assert compute_gpt_sovits_ge_model_version("a" * 64, "b" * 64).startswith("gsv-v2pp-ge:")


def test_worker_main_isolates_binary_ipc_from_stdout_prints() -> None:
    """Library print('pypinyin结果 ...') must go to stderr, never corrupting binary IPC stdout."""
    code = """
import sys
import openvts_live.tts.gpt_sovits_native_worker as w

class _StubHolder:
    def __init__(self, **kw):
        self.gpu_audit = {
            "actual_backend": "cpu",
            "actual_device": "cpu",
            "actual_device_name": "CPU",
            "used_cpu_fallback": False,
            "fallback_reason": "",
        }
        self.module_placement = {}
        self.vits_sr = 32000

    def load(self):
        print("pypinyin结果 [d, h]", flush=True)
        return {"type": "ready", "sample_rate": 32000, "actual_backend": "cpu", "actual_device": "cpu"}

w.GptSovitsWorkerHolder = _StubHolder
raise SystemExit(w.main(["--weights-dir", "w", "--code-dir", "c"]))
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    # Send shutdown right away after reading ready frame
    import threading

    from openvts_live.tts.native_ipc import read_ipc_frame, write_ipc_frame

    frame = read_ipc_frame(proc.stdout)
    assert frame is not None
    hdr, _payload = frame
    assert hdr["type"] == "ready"
    write_ipc_frame(proc.stdin, threading.Lock(), {"cmd": "shutdown"})
    proc.stdin.close()
    rc = proc.wait(timeout=15)
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
    assert rc == 0
    assert "pypinyin" in stderr_txt
