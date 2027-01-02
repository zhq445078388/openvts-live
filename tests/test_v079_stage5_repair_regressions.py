"""Stage 5 contrast regression tests for all 7 code defects found in Stage 4 independent review."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import struct
import threading
import types
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from openvts_live.models.config import AppConfig, AudioConfig
from openvts_live.storage import (
    cosyvoice3_assets,
    gpt_sovits_assets,
    gpt_sovits_installer,
    hardware,
    indextts25_assets,
    resumable_download,
    voice_env_guard,
)
from openvts_live.storage._io_utils import atomic_write_json
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_vectors import serialize_gpt_sovits_ge_npz
from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
from openvts_live.tts.gpt_sovits_native_worker import (
    GptSovitsFp16StreamAbortedError,
    GptSovitsWorkerCorruptedError,
    GptSovitsWorkerHolder,
    _dispatch_worker_ipc_request,
    probe_gpt_sovits_gpu_device,
)
from openvts_live.tts.native_ipc import read_ipc_frame


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Helpers for Defect 1 (IndexTTS 2.5 fake GGUF + PE runtime)
# ---------------------------------------------------------------------------


def _build_minimal_valid_indextts25_gguf(marker: bytes = b"V1") -> bytes:
    """Build a tiny valid GGUF v3 binary that passes inspect_indextts25_gguf."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", 0)  # tensor_count
    buf += struct.pack("<Q", 1)  # kv_count
    key = b"general.architecture"
    val = b"indextts25-" + marker
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # STRING
    buf += struct.pack("<Q", len(val)) + val
    buf += b"\x00" * 64 + marker
    return bytes(buf)


def _build_minimal_pe64_bytes(marker: bytes = b"PE1") -> bytes:
    """Build a minimal valid PE32+ x64 binary accepted by validate_indextts25_runtime."""
    buf = bytearray(256)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", buf, 0x84, 0x8664)  # IMAGE_FILE_MACHINE_AMD64
    struct.pack_into("<H", buf, 0x98, 0x20B)  # PE32+ magic
    buf[0xD0 : 0xD0 + len(marker)] = marker
    return bytes(buf)


def _build_fake_indextts25_offline_dir(
    base: Path, *, tag: str
) -> tuple[Path, bytes, bytes]:
    base.mkdir(parents=True, exist_ok=True)
    gguf_bytes = _build_minimal_valid_indextts25_gguf(tag.encode("ascii"))
    model_file = base / indextts25_assets.INDEXTTS25_MODEL_FILENAME
    model_file.write_bytes(gguf_bytes)

    pe_bytes = _build_minimal_pe64_bytes(tag.encode("ascii"))
    zip_path = base / indextts25_assets.DEFAULT_CPU_RUNTIME_ZIP_FILENAME
    with zipfile.ZipFile(zip_path, "w") as zf:
        for req_rel in indextts25_assets.REQUIRED_CPU_RUNTIME_FILES:
            zf.writestr(req_rel, pe_bytes)
    return base, gguf_bytes, zip_path.read_bytes()


# ---------------------------------------------------------------------------
# Defect 1: IndexTTS 2.5 preserves sole backup when commit+restore or outer rollback fail
# ---------------------------------------------------------------------------


def test_defect1_indextts25_commit_and_restore_failure_preserves_backup_and_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_dir = tmp_path / "tts_runtime"
    off_v1, gguf_v1, zip_v1 = _build_fake_indextts25_offline_dir(tmp_path / "off_v1", tag="V1_OLD")
    cfg_v1 = indextts25_assets.Indextts25SourceConfig(
        offline_dir=str(off_v1),
        model_size_bytes=len(gguf_v1),
        model_sha256=_sha256_bytes(gguf_v1),
        cpu_runtime_size_bytes=len(zip_v1),
        cpu_runtime_sha256=_sha256_bytes(zip_v1),
        verify_hashes=True,
    )
    st_v1 = indextts25_assets.install_indextts25_assets(
        rt_dir, source_config=cfg_v1, license_acknowledged=True
    )
    assert st_v1["ready"] is True
    stamp_path = indextts25_assets.indextts25_ready_stamp_path(rt_dir)
    stamp_v1_raw = stamp_path.read_text(encoding="utf-8")
    final_model = (
        indextts25_assets.indextts25_root_dir(rt_dir)
        .joinpath(*indextts25_assets.INDEXTTS25_MODELS_SUBDIR_PARTS)
        / indextts25_assets.INDEXTTS25_MODEL_FILENAME
    )
    assert final_model.read_bytes() == gguf_v1

    # Prepare v2 update with different model bytes so reuse is skipped and swap runs.
    off_v2, gguf_v2, zip_v2 = _build_fake_indextts25_offline_dir(tmp_path / "off_v2", tag="V2_NEW_LONG")
    cfg_v2 = indextts25_assets.Indextts25SourceConfig(
        offline_dir=str(off_v2),
        model_size_bytes=len(gguf_v2),
        model_sha256=_sha256_bytes(gguf_v2),
        cpu_runtime_size_bytes=len(zip_v2),
        cpu_runtime_sha256=_sha256_bytes(zip_v2),
        verify_hashes=True,
    )

    real_replace = indextts25_assets._replace_with_retry
    model_swap_calls = {"n": 0}

    def _fail_commit_and_restore(src: Path, dst: Path, **kw: Any) -> None:
        if Path(src).name == indextts25_assets.INDEXTTS25_MODEL_FILENAME or Path(dst).name == indextts25_assets.INDEXTTS25_MODEL_FILENAME:
            model_swap_calls["n"] += 1
            if model_swap_calls["n"] == 2:
                raise OSError("simulated commit failure (AV lock)")
            if model_swap_calls["n"] == 3:
                raise OSError("simulated backup restore failure (handle still locked)")
        return real_replace(src, dst, **kw)

    monkeypatch.setattr(indextts25_assets, "_replace_with_retry", _fail_commit_and_restore)
    with pytest.raises(OSError) as exc_info:
        indextts25_assets.install_indextts25_assets(
            rt_dir, source_config=cfg_v2, license_acknowledged=True
        )

    # Backup directory & old model file MUST be preserved and locatable from the error message!
    root = indextts25_assets.indextts25_root_dir(rt_dir)
    backup_dirs = list(root.glob(".backup_*"))
    assert len(backup_dirs) == 1
    bak_model = backup_dirs[0] / indextts25_assets.INDEXTTS25_MODEL_FILENAME
    assert bak_model.is_file()
    assert bak_model.read_bytes() == gguf_v1
    assert str(bak_model) in str(exc_info.value) or str(backup_dirs[0]) in str(exc_info.value)

    # Stamp stays untouched (v1) and runtime_status honestly reports not ready while model is in backup.
    assert stamp_path.read_text(encoding="utf-8") == stamp_v1_raw
    assert indextts25_assets.indextts25_runtime_status(rt_dir)["ready"] is False

    # Restoring from the preserved backup recovers the exact original v1 installation & stamp match.
    monkeypatch.setattr(indextts25_assets, "_replace_with_retry", real_replace)
    shutil.move(str(bak_model), str(final_model))
    restored = indextts25_assets.indextts25_runtime_status(rt_dir, verify_model_hash=True)
    assert restored["ready"] is True
    assert final_model.read_bytes() == gguf_v1


def test_defect1_indextts25_outer_rollback_restore_failure_preserves_backup_and_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_dir = tmp_path / "tts_runtime"
    off_v1, gguf_v1, zip_v1 = _build_fake_indextts25_offline_dir(tmp_path / "off_v1", tag="V1_OLD")
    cfg_v1 = indextts25_assets.Indextts25SourceConfig(
        offline_dir=str(off_v1),
        model_size_bytes=len(gguf_v1),
        model_sha256=_sha256_bytes(gguf_v1),
        cpu_runtime_size_bytes=len(zip_v1),
        cpu_runtime_sha256=_sha256_bytes(zip_v1),
        verify_hashes=True,
    )
    assert indextts25_assets.install_indextts25_assets(
        rt_dir, source_config=cfg_v1, license_acknowledged=True
    )["ready"] is True
    stamp_path = indextts25_assets.indextts25_ready_stamp_path(rt_dir)
    stamp_v1_raw = stamp_path.read_text(encoding="utf-8")
    final_model = (
        indextts25_assets.indextts25_root_dir(rt_dir)
        .joinpath(*indextts25_assets.INDEXTTS25_MODELS_SUBDIR_PARTS)
        / indextts25_assets.INDEXTTS25_MODEL_FILENAME
    )

    off_v2, gguf_v2, zip_v2 = _build_fake_indextts25_offline_dir(tmp_path / "off_v2", tag="V2_NEW_LONG")
    cfg_v2 = indextts25_assets.Indextts25SourceConfig(
        offline_dir=str(off_v2),
        model_size_bytes=len(gguf_v2),
        model_sha256=_sha256_bytes(gguf_v2),
        cpu_runtime_size_bytes=len(zip_v2),
        cpu_runtime_sha256=_sha256_bytes(zip_v2),
        verify_hashes=True,
    )

    # Model swap succeeds, then CPU runtime swap fails, and outer rollback of model fails.
    real_replace = indextts25_assets._replace_with_retry
    state = {"cpu_failed": False}

    def _fail_cpu_and_outer_model_restore(src: Path, dst: Path, **kw: Any) -> None:
        src_p, dst_p = Path(src), Path(dst)
        if dst_p.name == indextts25_assets.INDEXTTS25_RUNTIME_CPU_SUBDIR and not state["cpu_failed"]:
            state["cpu_failed"] = True
            raise OSError("simulated later CPU runtime swap failure")
        if (
            state["cpu_failed"]
            and src_p.name == indextts25_assets.INDEXTTS25_MODEL_FILENAME
            and ".backup_" in str(src_p)
        ):
            raise OSError("simulated outer rollback restore failure")
        return real_replace(src, dst, **kw)

    monkeypatch.setattr(indextts25_assets, "_replace_with_retry", _fail_cpu_and_outer_model_restore)
    with pytest.raises(OSError) as exc_info:
        indextts25_assets.install_indextts25_assets(
            rt_dir, source_config=cfg_v2, license_acknowledged=True
        )

    root = indextts25_assets.indextts25_root_dir(rt_dir)
    backup_dirs = list(root.glob(".backup_*"))
    assert len(backup_dirs) == 1
    bak_model = backup_dirs[0] / indextts25_assets.INDEXTTS25_MODEL_FILENAME
    assert bak_model.is_file()
    assert bak_model.read_bytes() == gguf_v1
    assert str(backup_dirs[0]) in str(exc_info.value)
    assert stamp_path.read_text(encoding="utf-8") == stamp_v1_raw

    # Recovering the preserved backup restores original v1 installation cleanly.
    monkeypatch.setattr(indextts25_assets, "_replace_with_retry", real_replace)
    shutil.move(str(bak_model), str(final_model))
    restored = indextts25_assets.indextts25_runtime_status(rt_dir, verify_model_hash=True)
    assert restored["ready"] is True


# ---------------------------------------------------------------------------
# Helpers for Defects 2 & 3 (GptSovitsWorkerHolder real request paths)
# ---------------------------------------------------------------------------


class _MiniTensor:
    def __init__(self, arr: np.ndarray, dtype: str = "float32") -> None:
        self._arr = np.asarray(arr, dtype=np.float32)
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def dim(self) -> int:
        return self._arr.ndim

    def numel(self) -> int:
        return int(self._arr.size)

    def unsqueeze(self, dim: int) -> _MiniTensor:
        return _MiniTensor(np.expand_dims(self._arr, axis=dim), dtype=self.dtype)

    def transpose(self, d0: int, d1: int) -> _MiniTensor:
        axes = list(range(self._arr.ndim))
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return _MiniTensor(np.transpose(self._arr, axes), dtype=self.dtype)

    def detach(self) -> _MiniTensor:
        return self

    def cpu(self) -> _MiniTensor:
        return self

    def to(self, device: Any = None, dtype: Any = None) -> _MiniTensor:
        _ = device
        return _MiniTensor(self._arr.copy(), dtype=str(dtype or self.dtype))

    def numpy(self) -> np.ndarray:
        return self._arr

    def __getitem__(self, item: Any) -> _MiniTensor:
        return _MiniTensor(self._arr[item], dtype=self.dtype)


def _make_mini_torch() -> Any:
    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    class _Gen:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def manual_seed(self, seed: int) -> None:
            _ = seed

    mod = types.SimpleNamespace()
    mod.float16 = "float16"
    mod.float32 = "float32"
    mod.no_grad = _NoGrad
    mod.Generator = _Gen
    mod.manual_seed = lambda _s: None
    mod.LongTensor = lambda vals: _MiniTensor(np.asarray(vals, dtype=np.float32), dtype="int64")
    mod.from_numpy = lambda arr: _MiniTensor(np.asarray(arr, dtype=np.float32))
    mod.cat = lambda seq, dim=-1: _MiniTensor(
        np.concatenate([t._arr for t in seq], axis=dim), dtype=seq[0].dtype
    )
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        manual_seed_all=lambda _s: None,
    )
    return mod


def _build_loaded_holder(
    tmp_path: Path,
    *,
    backend: str,
    precision: str,
    anchor_plan: list[Any] | None = None,
    stream_chunk_plan: list[Any] | None = None,
) -> GptSovitsWorkerHolder:
    """Create a real GptSovitsWorkerHolder configured with controlled stub models."""
    torch_mod = _make_mini_torch()
    holder = GptSovitsWorkerHolder(
        weights_dir=tmp_path / "weights",
        code_dir=tmp_path / "code",
        requested_device="cpu" if backend == "cpu" else "cuda:0",
        requested_backend=backend,
        verify_sha256=False,
    )
    holder.torch = torch_mod
    holder.device_obj = "cpu" if backend == "cpu" else "cuda:0"
    holder.model_dtype = torch_mod.float16 if precision == "fp16" else torch_mod.float32
    holder.precision = precision
    holder.gpu_audit = {
        "actual_backend": backend,
        "actual_device": "cpu" if backend == "cpu" else "cuda:0",
        "actual_device_name": "CPU" if backend == "cpu" else f"Fake {backend.upper()} GPU",
        "precision": precision,
        "used_cpu_fallback": False,
        "fallback_reason": "",
        "fp16_fallback_reason": "",
    }
    dtype_name = "float16" if precision == "fp16" else "float32"
    holder.module_placement = {
        "bert": {"device": holder.device_obj, "dtype": dtype_name},
        "t2s": {"device": holder.device_obj, "dtype": dtype_name},
        "vits": {"device": holder.device_obj, "dtype": dtype_name},
        "sv": {"device": "cpu", "dtype": "float32"},
    }

    class _StubModel:
        def __init__(self) -> None:
            self.dtype = holder.model_dtype

        def to(self, device: Any = None, dtype: Any = None) -> _StubModel:
            _ = device
            if dtype is not None:
                self.dtype = dtype
            return self

        def eval(self) -> _StubModel:
            return self

    class _StubFrontend:
        def __init__(self) -> None:
            self.bert_model = _StubModel()
            self.dtype = holder.model_dtype

        def build_inputs(self, text: str) -> tuple[Any, Any, str, dict[str, Any]]:
            return (
                _MiniTensor(np.arange(4, dtype=np.float32)),
                _MiniTensor(np.ones((4, 16), dtype=np.float32), dtype=self.dtype),
                text,
                {"lang": "ZH"},
            )

    class _StubT2S(_StubModel):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def infer_panel_naive(self, *args: Any, streaming_mode: bool = False, **kwargs: Any):
            _ = args, kwargs
            self.calls += 1
            if not streaming_mode:
                yield _MiniTensor(np.ones((1, 8), dtype=np.float32)), 8
                return
            plan = stream_chunk_plan or ["good", "good"]
            for idx, _item in enumerate(plan):
                is_final = idx == len(plan) - 1
                yield _MiniTensor(np.ones((1, 16), dtype=np.float32)), is_final

    class _StubVits(_StubModel):
        upsample_rates = (10, 8, 2, 2)
        semantic_frame_rate = "25hz"

        def ge_to512(self, x: _MiniTensor) -> _MiniTensor:
            return x

    holder.frontend = _StubFrontend()  # type: ignore[assignment]
    holder.t2s_model = _StubT2S()
    holder.vits_model = _StubVits()

    good_t = np.linspace(0.0, 0.25, 6400, dtype=np.float32)
    good_wav = (0.3 * np.sin(2.0 * math.pi * 330.0 * good_t)).astype(np.float32)

    anchor_idx = {"i": 0}
    a_plan = list(anchor_plan or ["good"])

    def _fake_decode_whole(*args: Any, **kwargs: Any) -> np.ndarray:
        _ = args, kwargs
        step = a_plan[min(anchor_idx["i"], len(a_plan) - 1)]
        anchor_idx["i"] += 1
        if isinstance(step, Exception):
            raise step
        if step == "nan":
            arr = good_wav.copy()
            arr[10] = np.nan
            return arr
        return good_wav.copy()

    stream_idx = {"i": 0}
    s_plan = list(stream_chunk_plan or ["good", "good"])

    def _fake_decode_stream(*args: Any, **kwargs: Any) -> tuple[_MiniTensor, _MiniTensor, Any]:
        _ = args, kwargs
        step = s_plan[min(stream_idx["i"], len(s_plan) - 1)]
        stream_idx["i"] += 1
        if isinstance(step, Exception):
            raise step
        if step == "nan":
            pcm = np.full(10240, np.nan, dtype=np.float32)
        elif step == "inf":
            pcm = np.full(10240, np.inf, dtype=np.float32)
        elif step == "silence":
            pcm = np.zeros(10240, dtype=np.float32)
        else:
            t = np.arange(10240, dtype=np.float32) / 32000.0
            pcm = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        return (
            _MiniTensor(pcm.reshape(1, 1, -1), dtype=holder.model_dtype),
            _MiniTensor(np.ones((1, 1, 32), dtype=np.float32), dtype=holder.model_dtype),
            None,
        )

    holder._decode_whole_with_ge = _fake_decode_whole  # type: ignore[method-assign]
    holder._decode_streaming_with_ge = _fake_decode_stream  # type: ignore[method-assign]
    holder._sola_algorithm = lambda frags, _ov, search_len=320: frags[1]  # type: ignore[method-assign]
    return holder


def _dispatch_and_read_all(
    holder: GptSovitsWorkerHolder,
    hdr: dict[str, Any],
    payload: bytes = b"",
) -> list[tuple[dict[str, Any], bytes]]:
    buf = io.BytesIO()
    _dispatch_worker_ipc_request(
        holder,
        hdr,
        payload,
        out_stream=buf,
        out_lock=threading.Lock(),
        is_req_cancelled=lambda _rid: False,
    )
    buf.seek(0)
    frames: list[tuple[dict[str, Any], bytes]] = []
    while True:
        frame = read_ipc_frame(buf)
        if frame is None:
            break
        frames.append(frame)
    return frames


def _sample_ge_npz() -> bytes:
    ge = np.ones((1, 1024, 1), dtype=np.float32) * 0.2
    return serialize_gpt_sovits_ge_npz(
        ge,
        recipe_digest="a" * 64,
        s2g_sha256="b" * 64,
        sv_sha256="c" * 64,
    )


# ---------------------------------------------------------------------------
# Defect 2: GptSovitsWorkerHolder.precision initialization & consistency
# ---------------------------------------------------------------------------


def test_defect2_worker_holder_precision_init_anchor_stream_retry_status_and_unload(
    tmp_path: Path,
) -> None:
    # Unloaded holder must already define precision="fp32" (never AttributeError).
    fresh = GptSovitsWorkerHolder(weights_dir=tmp_path, code_dir=tmp_path)
    assert hasattr(fresh, "precision")
    assert fresh.precision == "fp32"

    ge_npz = _sample_ge_npz()

    # 1. CPU anchor + status
    cpu_holder = _build_loaded_holder(tmp_path, backend="cpu", precision="fp32")
    cpu_anchor_frames = _dispatch_and_read_all(
        cpu_holder,
        {"cmd": "synthesize_anchor", "req_id": "anc_cpu", "text": "你好世界。", "ge_cache_key": "k"},
        ge_npz,
    )
    assert len(cpu_anchor_frames) == 1
    assert cpu_anchor_frames[0][0]["type"] == "anchor_result"
    assert cpu_anchor_frames[0][0]["precision"] == "fp32"
    assert cpu_anchor_frames[0][0]["actual_backend"] == "cpu"
    cpu_status = _dispatch_and_read_all(cpu_holder, {"cmd": "status", "req_id": "st_cpu"})[0][0]
    assert cpu_status["type"] == "status"
    assert cpu_status["precision"] == "fp32"

    # 2. CUDA & ROCm FP16 anchor + status
    for gpu_be in ("cuda", "rocm"):
        gpu_holder = _build_loaded_holder(tmp_path, backend=gpu_be, precision="fp16")
        anc_frames = _dispatch_and_read_all(
            gpu_holder,
            {"cmd": "synthesize_anchor", "req_id": f"anc_{gpu_be}", "text": "测试锚点。", "ge_cache_key": "k"},
            ge_npz,
        )
        assert anc_frames[0][0]["type"] == "anchor_result"
        assert anc_frames[0][0]["precision"] == "fp16"
        assert anc_frames[0][0]["actual_backend"] == gpu_be
        st_frame = _dispatch_and_read_all(gpu_holder, {"cmd": "status", "req_id": f"st_{gpu_be}"})[0][0]
        assert st_frame["precision"] == "fp16"

    # 3. FP16 stream chunk-0 bad output (NaN) -> downgrades to FP32 and retries cleanly
    retry_nan_holder = _build_loaded_holder(
        tmp_path, backend="rocm", precision="fp16", stream_chunk_plan=["nan", "good"]
    )
    retry_frames = _dispatch_and_read_all(
        retry_nan_holder,
        {"cmd": "synthesize_stream", "req_id": "s_nan0", "text": "首块重试。", "ge_cache_key": "k"},
        ge_npz,
    )
    assert retry_frames[-1][0]["type"] == "done"
    assert retry_frames[-1][0]["precision"] == "fp32"
    assert retry_nan_holder.precision == "fp32"
    assert "stream_nan_or_inf" in retry_frames[-1][0]["fp16_fallback_reason"]
    st_after = _dispatch_and_read_all(retry_nan_holder, {"cmd": "status", "req_id": "st_nan0"})[0][0]
    assert st_after["precision"] == "fp32"

    # 4. FP16 stream chunk-0 exception -> downgrades to FP32 and retries cleanly
    retry_exc_holder = _build_loaded_holder(
        tmp_path,
        backend="cuda",
        precision="fp16",
        stream_chunk_plan=[RuntimeError("fp16 kernel boom"), "good"],
    )
    exc_frames = _dispatch_and_read_all(
        retry_exc_holder,
        {"cmd": "synthesize_stream", "req_id": "s_exc0", "text": "首块异常重试。", "ge_cache_key": "k"},
        ge_npz,
    )
    assert exc_frames[-1][0]["type"] == "done"
    assert exc_frames[-1][0]["precision"] == "fp32"
    assert retry_exc_holder.precision == "fp32"

    # 5. unload() resets precision to fp32
    gpu_holder.unload()
    assert gpu_holder.precision == "fp32"
    assert gpu_holder.model_dtype is None


# ---------------------------------------------------------------------------
# Defect 3: Late-chunk FP16 bad audio / exception aborts without bad chunk or replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_second_chunk",
    ["nan", "inf", "silence", RuntimeError("HIP stream chunk2 failure")],
    ids=["nan", "inf", "silence", "exception"],
)
def test_defect3_fp16_late_chunk_failure_aborts_honestly_and_recovers_in_fp32(
    tmp_path: Path, bad_second_chunk: Any
) -> None:
    ge_npz = _sample_ge_npz()
    holder = _build_loaded_holder(
        tmp_path,
        backend="rocm",
        precision="fp16",
        stream_chunk_plan=["good", bad_second_chunk, "good"],
    )

    frames = _dispatch_and_read_all(
        holder,
        {"cmd": "synthesize_stream", "req_id": "late_1", "text": "有效首块加坏第二块。", "ge_cache_key": "k"},
        ge_npz,
    )
    chunk_frames = [(h, p) for h, p in frames if h.get("type") == "chunk"]
    done_frames = [h for h, _p in frames if h.get("type") == "done"]
    err_frames = [h for h, _p in frames if h.get("type") == "error"]

    # Chunk 0 was emitted ONCE (no replay) and bad chunk 1 was NEVER emitted as normal speech!
    assert len(chunk_frames) == 1
    assert chunk_frames[0][0]["chunk_index"] == 0
    pcm0 = np.frombuffer(chunk_frames[0][1], dtype="<f4")
    assert pcm0.size > 0 and np.all(np.isfinite(pcm0)) and float(np.max(np.abs(pcm0))) > 0.05

    # Stream aborted honestly via error frame (never falsely reported done) and model switched to FP32.
    assert done_frames == []
    assert len(err_frames) == 1
    err = err_frames[0]
    assert err["aborted"] is True
    assert err["fp16_downgraded"] is True
    assert err["precision"] == "fp32"
    assert err["chunk_count"] == 1
    assert err["fp16_fallback_reason"].startswith("stream_late_")

    # Worker state & status command agree on FP32 downgrade.
    assert holder.precision == "fp32"
    assert holder.model_dtype == holder.torch.float32
    assert holder.gpu_audit["precision"] == "fp32"
    assert all(holder.module_placement[m]["dtype"] == "float32" for m in ("bert", "t2s", "vits"))
    st = _dispatch_and_read_all(holder, {"cmd": "status", "req_id": "st_after"})[0][0]
    assert st["precision"] == "fp32"
    assert st["fp16_fallback_reason"] == err["fp16_fallback_reason"]

    # Direct stream_synthesize call also raises GptSovitsFp16StreamAbortedError on late failure.
    holder_direct = _build_loaded_holder(
        tmp_path,
        backend="cuda",
        precision="fp16",
        stream_chunk_plan=["good", bad_second_chunk],
    )
    direct_emitted: list[np.ndarray] = []
    with pytest.raises(GptSovitsFp16StreamAbortedError) as direct_exc:
        holder_direct.stream_synthesize(
            text="直接调用测试。",
            ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
            cancel_check=lambda: False,
            emit_chunk=lambda pcm, _m: direct_emitted.append(pcm.copy()),
        )
    assert len(direct_emitted) == 1
    assert direct_exc.value.precision == "fp32"
    assert holder_direct.precision == "fp32"

    # Subsequent request on the downgraded holder succeeds cleanly in FP32.
    holder._decode_streaming_with_ge = lambda *a, **kw: (  # type: ignore[method-assign]
        _MiniTensor(
            (0.25 * np.sin(2.0 * math.pi * 440.0 * (np.arange(10240, dtype=np.float32) / 32000.0))).reshape(1, 1, -1),
            dtype=holder.model_dtype,
        ),
        _MiniTensor(np.ones((1, 1, 32), dtype=np.float32), dtype=holder.model_dtype),
        None,
    )
    next_frames = _dispatch_and_read_all(
        holder,
        {"cmd": "synthesize_stream", "req_id": "after_fp32", "text": "后续恢复正常。", "ge_cache_key": "k"},
        b"",
    )
    assert next_frames[-1][0]["type"] == "done"
    assert next_frames[-1][0]["precision"] == "fp32"
    assert sum(1 for h, _ in next_frames if h.get("type") == "chunk") >= 2

    # Engine consuming the worker's aborted error frame syncs precision -> fp32 and raises RuntimeError.
    class _ReplayingWorker:
        def __init__(self, queued: list[tuple[dict[str, Any], bytes]]) -> None:
            self._q = list(queued)
            self.ready = {
                "type": "ready",
                "actual_backend": "rocm",
                "actual_device": "cuda:0",
                "actual_device_name": "Fake ROCM GPU",
                "precision": "fp16",
                "supports_ge_cache": True,
            }

        def is_alive(self) -> bool:
            return True

        def send(self, hdr: dict[str, Any], payload: bytes = b"") -> None:
            _ = payload
            rid = str(hdr.get("req_id") or "")
            self._q = [({**h, "req_id": rid}, p) for h, p in self._q]

        def read_frame(self, timeout: float | None = None) -> tuple[dict[str, Any], bytes] | None:
            _ = timeout
            return self._q.pop(0) if self._q else None

        def kill(self) -> None:
            pass

    replay_worker = _ReplayingWorker(frames)
    eng = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path,
        tier="medium",
        device="gpu",
        worker_factory=lambda: replay_worker,
    )
    eng.extract_or_blend_ge = lambda *_a, **_k: (  # type: ignore[method-assign]
        ge_npz,
        True,
        {"recipe_digest": "a" * 64},
    )
    eng_chunks: list[Any] = []
    with pytest.raises(RuntimeError, match="流式合成失败"):
        for ch in eng.synthesize_stream("有效首块加坏第二块。"):
            eng_chunks.append(ch)
    assert len(eng_chunks) == 1
    assert eng.precision == "fp32"
    assert eng.runtime_device_info()["precision"] == "fp32"
    assert eng.runtime_device_info()["fp16_fallback_reason"] == err["fp16_fallback_reason"]


# ---------------------------------------------------------------------------
# Defect 4: GPT-SoVITS portable ready stamp + legacy absolute-path relocation
# ---------------------------------------------------------------------------


def _populate_portable_gsv_install(install_root: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    """Build a complete self-contained <install_root> with private Python & GPT-SoVITS assets."""
    py_dir = install_root / "runtime" / "python"
    py_dir.mkdir(parents=True, exist_ok=True)
    py_exe = py_dir / "python.exe"
    py_exe.write_bytes(b"MZ-fake-private-python")

    rt_dir = install_root / "data" / "tts_runtime"
    gsv_root = rt_dir / "gpt_sovits_v2proplus"
    weights_dir = gsv_root / "weights"
    code_dir = gsv_root / "repo"
    pydeps_dir = gsv_root / "pydeps"
    pydeps_dir.mkdir(parents=True, exist_ok=True)
    torch_dir = pydeps_dir / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    (torch_dir / "__init__.py").write_text("__version__ = '2.6.0+cpu'\n", encoding="utf-8")

    digests: dict[str, str] = {}
    for spec in gpt_sovits_assets.DEFAULT_GPT_SOVITS_FILES:
        fp = weights_dir / spec.rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = f"weight:{spec.rel_path}".encode()
        fp.write_bytes(payload)
        digests[spec.rel_path] = _sha256_bytes(payload)

    for rel in gpt_sovits_assets.REQUIRED_LEAN_CODE_FILES:
        fp = code_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("# lean\n", encoding="utf-8")

    return rt_dir, gsv_root, py_exe, digests


def test_defect4_gpt_sovits_portable_and_legacy_stamps_survive_drive_copy_and_delete_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    monkeypatch.delenv("OPENVTS_GPT_SOVITS_PYTHON_EXE", raising=False)
    monkeypatch.delenv("OPENVTS_GPT_SOVITS_PYDEPS_DIR", raising=False)
    monkeypatch.delenv("OPENVTS_GPT_SOVITS_CODE_DIR", raising=False)

    install_a = tmp_path / "disk_a" / "NakaLive"
    rt_a, root_a, py_a, digests = _populate_portable_gsv_install(install_a)
    cfg = gpt_sovits_assets.GptSovitsSourceConfig(
        verify_sha256=True,
        file_sha256_overrides=dict(digests),
        file_size_overrides={
            spec.rel_path: (root_a / "weights" / spec.rel_path).stat().st_size
            for spec in gpt_sovits_assets.DEFAULT_GPT_SOVITS_FILES
        },
    )

    monkeypatch.setattr(
        gpt_sovits_assets,
        "probe_gpt_sovits_python_runtime",
        lambda *_a, **_k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )
    monkeypatch.setattr(
        gpt_sovits_installer,
        "probe_gpt_sovits_python_runtime",
        lambda *_a, **_k: {
            "python_exists": True,
            "python_ready": True,
            "missing_python_deps": [],
            "python_error": "",
        },
    )
    monkeypatch.setattr(
        gpt_sovits_installer,
        "probe_gpt_sovits_hardware_for_install",
        lambda *_a, **_k: gpt_sovits_installer.GptSovitsHardwareProbeResult(
            tier="low",
            requested_backend="cpu",
            actual_backend="cpu",
            gpu_supported=False,
            used_cpu_fallback=False,
            detail="cpu ok",
        ),
    )

    # 1. Formal install entry writes portable stamp under A (must contain NO absolute path to A).
    res_a = gpt_sovits_installer.install_gpt_sovits_assets(
        rt_a, tier="low", source_config=cfg, allow_host_fallback=False
    )
    assert res_a["ready"] is True
    stamp_a_text = (root_a / gpt_sovits_assets.GPT_SOVITS_READY_STAMP_NAME).read_text(encoding="utf-8")
    assert "disk_a" not in stamp_a_text
    stamp_a_data = json.loads(stamp_a_text)
    assert stamp_a_data["python_exe"] == ""
    assert stamp_a_data["python_exe_rel"] == "runtime/python/python.exe"
    assert stamp_a_data["python_exe_base"] == "install_root"
    assert stamp_a_data["pydeps_dir"] == ""
    assert stamp_a_data["pydeps_rel_dir"] == "pydeps"
    assert stamp_a_data["code_dir"] == ""
    assert stamp_a_data["code_rel_dir"] == "repo"

    # 2. Copy entire directory A -> B, then DELETE A completely!
    install_b = tmp_path / "disk_b" / "PortableNakaLive"
    shutil.copytree(install_a, install_b)
    shutil.rmtree(install_a)
    assert not install_a.exists()

    rt_b = install_b / "data" / "tts_runtime"
    root_b = rt_b / "gpt_sovits_v2proplus"
    st_b = gpt_sovits_assets.gpt_sovits_runtime_status(
        rt_b, source_config=cfg, verify_sha256=False, allow_host_fallback=False
    )
    assert st_b["ready"] is True
    assert st_b["ready_stamp_valid"] is True
    for key in ("runtime_dir", "weights_dir", "code_dir", "python_exe", "pydeps_dir"):
        p = Path(st_b[key]).resolve()
        assert p.is_relative_to(install_b.resolve()), f"{key}={p} escaped install_b"
        assert "disk_a" not in str(p)

    # 3. Engine worker launch & neutral anchor entry on B launch strictly with B paths.
    launched_cmds: list[list[str]] = []

    class _FakePipeClient:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            launched_cmds.append(list(cmd))
            self.ready = {
                "type": "ready",
                "actual_backend": "cpu",
                "actual_device": "cpu",
                "actual_device_name": "CPU",
                "precision": "fp32",
                "supports_ge_cache": True,
            }
            self._last_req = ""

        def is_alive(self) -> bool:
            return True

        def send(self, hdr: dict[str, Any], payload: bytes = b"") -> None:
            _ = payload
            self._last_req = str(hdr.get("req_id") or "")

        def read_frame(self, timeout: float | None = None) -> tuple[dict[str, Any], bytes]:
            _ = timeout
            wav = (0.2 * np.sin(np.linspace(0.0, 20.0, 3200, dtype=np.float32))).astype("<f4")
            return (
                {
                    "type": "anchor_result",
                    "req_id": self._last_req,
                    "sample_rate": 32000,
                    "precision": "fp32",
                    "actual_backend": "cpu",
                    "actual_device": "cpu",
                },
                wav.tobytes(),
            )

        def kill(self) -> None:
            pass

    monkeypatch.setattr("openvts_live.tts.gpt_sovits_engine.NativePipeClient", _FakePipeClient)
    eng_b = GptSovitsV2ProPlusEngine(runtime_dir=rt_b, tier="low", device="cpu")
    monkeypatch.setattr(
        eng_b,
        "runtime_status",
        lambda *, verify_sha256=False: gpt_sovits_assets.gpt_sovits_runtime_status(
            rt_b, source_config=cfg, verify_sha256=verify_sha256, allow_host_fallback=False
        ),
    )
    monkeypatch.setattr(
        eng_b,
        "extract_or_blend_ge",
        lambda *_a, **_k: (_sample_ge_npz(), True, {"recipe_digest": "a" * 64}),
    )
    assert eng_b.is_ready() is True
    wav24, sr24, wav_bytes, meta = eng_b.synthesize_neutral_anchor("搬盘锚点测试。", None)
    assert sr24 == 24000 and wav24.size > 0 and len(wav_bytes) > 44
    assert len(launched_cmds) == 1
    cmd_b = launched_cmds[0]
    assert Path(cmd_b[0]).resolve().is_relative_to(install_b.resolve())
    assert all("disk_a" not in part for part in cmd_b)
    assert str((root_b / "weights").resolve()) in cmd_b or str(root_b / "weights") in cmd_b
    assert str((root_b / "repo").resolve()) in cmd_b or str(root_b / "repo") in cmd_b

    # 4. Legacy stamp written with A's absolute paths must ALSO smoothly pass on B after A is gone!
    legacy_stamp = {
        "schema_version": gpt_sovits_assets.GPT_SOVITS_READY_SCHEMA_VERSION,
        "engine_family": gpt_sovits_assets.GPT_SOVITS_ENGINE_FAMILY,
        "weights_rel_dir": "weights",
        "code_rel_dir": "repo",
        "source_repo": gpt_sovits_assets.GPT_SOVITS_UPSTREAM_REPO,
        "source_revision": gpt_sovits_assets.GPT_SOVITS_UPSTREAM_REVISION,
        "code_commit": "",
        "digests": digests,
        "python_exe": str(py_a),
        "pydeps_dir": str(root_a / "pydeps"),
        "code_dir": str(root_a / "repo"),
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    atomic_write_json(root_b / gpt_sovits_assets.GPT_SOVITS_READY_STAMP_NAME, legacy_stamp)
    st_legacy = gpt_sovits_assets.gpt_sovits_runtime_status(
        rt_b, source_config=cfg, verify_sha256=False, allow_host_fallback=False
    )
    assert st_legacy["ready"] is True
    assert st_legacy["ready_stamp_valid"] is True
    assert Path(st_legacy["python_exe"]).resolve().is_relative_to(install_b.resolve())
    monkeypatch.setattr(
        gpt_sovits_assets,
        "verify_gpt_sovits_weights",
        lambda *_a, **_k: {"ok": True, "missing": [], "corrupt": [], "verified": {}, "digests": digests},
    )
    assert gpt_sovits_assets.remove_stale_gpt_sovits_ready_stamp(root_b) is False


# ---------------------------------------------------------------------------
# Defect 5: Cross-machine hardware fingerprint + GPU tier + doctor + worker consistency
# ---------------------------------------------------------------------------


def _make_hw_reports() -> dict[str, dict[str, Any]]:
    amd = hardware.RawAdapterDescriptor(
        name="AMD Radeon AI PRO R9700",
        vendor_id=0x1002,
        device_id=0x7551,
        dedicated_vram_bytes=32 * 1024**3,
        shared_system_memory_bytes=16 * 1024**3,
    )
    nv = hardware.RawAdapterDescriptor(
        name="NVIDIA GeForce RTX 4090",
        vendor_id=0x10DE,
        device_id=0x2684,
        dedicated_vram_bytes=24 * 1024**3,
        shared_system_memory_bytes=16 * 1024**3,
    )
    return {
        "amd": hardware.probe_hardware(adapters=[amd], cpu_cores=16, ram_mb=65536),
        "nvidia": hardware.probe_hardware(adapters=[nv], cpu_cores=16, ram_mb=65536),
        "cpu": hardware.probe_hardware(adapters=[], cpu_cores=8, ram_mb=16384),
    }


def _populate_c3_files(rt_dir: Path, *, backend: str) -> None:
    c3_root = rt_dir / "cosyvoice3_gguf"
    bin_dir = c3_root / "runtime"
    if bin_dir.exists():
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    (c3_root / cosyvoice3_assets.DEFAULT_MODEL_FILENAME).write_bytes(b"GGUF-fake")
    (c3_root / cosyvoice3_assets.DEFAULT_SPEECH_TOKENIZER_FILENAME).write_bytes(b"onnx-tok")
    (c3_root / cosyvoice3_assets.DEFAULT_CAMPPLUS_FILENAME).write_bytes(b"onnx-cam")
    for req in cosyvoice3_assets.REQUIRED_RUNTIME_FILES:
        (bin_dir / req).write_bytes(b"MZ-fake")
    spec = cosyvoice3_assets.GGML_PACKAGE_SPECS[backend]
    for dll in spec["required_dlls"]:
        (bin_dir / dll).write_bytes(b"MZ-dll")
    for pat in spec["required_dll_globs"]:
        concrete = pat.replace("*", "x64")
        (bin_dir / concrete).write_bytes(b"MZ-glob")
    if backend == "cuda":
        (bin_dir / "cudart64_12.dll").write_bytes(b"MZ-cudart")
    atomic_write_json(
        c3_root / cosyvoice3_assets.COSYVOICE3_READY_STAMP_NAME,
        {
            "schema_version": cosyvoice3_assets.COSYVOICE3_READY_SCHEMA_VERSION,
            "ready": True,
            "ggml_backend": backend,
            "model_rel_path": cosyvoice3_assets.DEFAULT_MODEL_FILENAME,
            "speech_tokenizer_rel_path": cosyvoice3_assets.DEFAULT_SPEECH_TOKENIZER_FILENAME,
            "campplus_rel_path": cosyvoice3_assets.DEFAULT_CAMPPLUS_FILENAME,
            "runtime_rel_dir": "runtime",
        },
    )


def test_defect5_cross_machine_gpu_tiers_legacy_manifest_cpu_torch_and_doctor_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live import cli as cli_mod

    reports = _make_hw_reports()
    install_root = tmp_path / "NakaLive"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    (install_root / "runtime" / "python").mkdir(parents=True, exist_ok=True)
    private_py = install_root / "runtime" / "python" / "python.exe"
    private_py.write_bytes(b"MZ")
    rt_dir.mkdir(parents=True, exist_ok=True)

    # Stub private python + GPT-SoVITS file readiness so we isolate GPU & fingerprint logic cleanly.
    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )

    def _set_machine(kind: str) -> None:
        rep = reports[kind]
        monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(rep))
        monkeypatch.setattr(
            hardware,
            "compute_hardware_fingerprint",
            lambda _r=None: rep["hardware_fingerprint"],
        )

    def _fake_torch_probe(backend: str, version: str) -> dict[str, Any]:
        avail = backend in ("rocm", "cuda")
        return {
            "ok": True,
            "modules": {
                "torch": version,
                "numpy": "1.26.4",
                "soundfile": "0.13.1",
                "transformers": "4.49.0",
            },
            "module_files": {},
            "module_paths": {},
            "origin_errors": {},
            "errors": {},
            "providers": [],
            "torch_gpu": {
                "available": avail,
                "backend": backend if avail else "cpu",
                "cuda_available": avail,
                "hip_version": "7.1" if backend == "rocm" else "",
                "cuda_version": "12.4" if backend == "cuda" else "",
            },
            "returncode": 0,
            "sys_executable": str(private_py),
        }

    # --- Case 1: AMD install copied to NVIDIA ---
    _set_machine("amd")
    _populate_c3_files(rt_dir, backend="vulkan")
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(tts_tier="medium", tts_gpt_sovits_gpu_backend="rocm"),
    )

    _set_machine("nvidia")
    cfg_rocm = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="rocm",
    )
    env_amd_to_nv = voice_env_guard.check_voice_environment(
        data_dir, install_root=install_root, audio_config=cfg_rocm, deep=False
    )
    assert env_amd_to_nv["manifest"]["valid"] is False
    assert "hardware_fingerprint_mismatch" in env_amd_to_nv["manifest"]["error"]
    assert env_amd_to_nv["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert env_amd_to_nv["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert env_amd_to_nv["tiers"]["medium"]["backend"] == "cpu"
    assert env_amd_to_nv["tiers"]["high"]["status"] == voice_env_guard.STATUS_UNVERIFIED
    assert "low" in env_amd_to_nv["ready_tiers"]
    assert "medium" not in env_amd_to_nv["ready_tiers"]
    assert "high" not in env_amd_to_nv["ready_tiers"]

    # Worker probe on wrong-vendor torch (NVIDIA torch requested ROCm) agrees -> CPU fallback.
    nv_torch = types.SimpleNamespace(
        version=types.SimpleNamespace(hip=None, cuda="12.4"),
        cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i=0: "RTX 4090"),
        float32="float32",
    )
    worker_rocm_on_nv = probe_gpt_sovits_gpu_device(
        requested_device="gpu", requested_backend="rocm", torch_module=nv_torch
    )
    assert worker_rocm_on_nv["actual_backend"] == "cpu"
    assert worker_rocm_on_nv["used_cpu_fallback"] is True

    # --- Case 2: NVIDIA install (CUDA GSV + CUDA CosyVoice3) copied to AMD ---
    _set_machine("nvidia")
    _populate_c3_files(rt_dir, backend="cuda")
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(
            tts_tier="medium",
            tts_gpt_sovits_gpu_backend="cuda",
            tts_cosyvoice3_backend="cuda",
        ),
    )

    _set_machine("amd")
    c3_cuda_on_amd = cosyvoice3_assets.cosyvoice3_runtime_status(rt_dir)
    assert c3_cuda_on_amd["ready"] is False
    assert c3_cuda_on_amd["gpu_backend_compatible"] is False
    cfg_cuda = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="cuda",
        tts_cosyvoice3_backend="cuda",
    )
    env_nv_to_amd = voice_env_guard.check_voice_environment(
        data_dir, install_root=install_root, audio_config=cfg_cuda, deep=False
    )
    assert env_nv_to_amd["manifest"]["valid"] is False
    assert env_nv_to_amd["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert env_nv_to_amd["tiers"]["medium"]["backend"] == "cpu"
    assert env_nv_to_amd["tiers"]["high"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert env_nv_to_amd["tiers"]["high"]["backend"] == "cpu"
    assert env_nv_to_amd["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert env_nv_to_amd["ready_tiers"] == ["low"]

    # --- Case 3: AMD/NVIDIA install copied to pure CPU ---
    _set_machine("cpu")
    _populate_c3_files(rt_dir, backend="vulkan")
    assert cosyvoice3_assets.cosyvoice3_runtime_status(rt_dir)["ready"] is False
    env_to_cpu = voice_env_guard.check_voice_environment(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(
            tts_tier="medium",
            tts_runtime_dir=str(rt_dir),
            tts_gpt_sovits_gpu_backend="auto",
            tts_cosyvoice3_backend="vulkan",
        ),
        deep=False,
    )
    assert env_to_cpu["manifest"]["valid"] is False
    assert env_to_cpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert env_to_cpu["tiers"]["medium"]["backend"] == "cpu"
    assert env_to_cpu["tiers"]["high"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert env_to_cpu["tiers"]["high"]["backend"] == "cpu"
    assert env_to_cpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert env_to_cpu["ready_tiers"] == ["low"]

    # Explicit CPU CosyVoice3 backend can still pass independently on CPU-only machine.
    env_c3_cpu = voice_env_guard.check_voice_environment(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(
            tts_tier="high",
            tts_runtime_dir=str(rt_dir),
            tts_cosyvoice3_backend="cpu",
        ),
        deep=False,
    )
    assert env_c3_cpu["tiers"]["high"]["status"] == voice_env_guard.STATUS_PASS
    assert env_c3_cpu["tiers"]["high"]["backend"] == "cpu"

    # --- Case 4: Legacy schema manifest WITHOUT hardware_fingerprint cannot certify GPU tiers ---
    _set_machine("amd")
    _populate_c3_files(rt_dir, backend="vulkan")
    manifest_path = voice_env_guard.voice_dependency_manifest_path_for_runtime(rt_dir)
    atomic_write_json(
        manifest_path,
        {
            "schema_version": 1,
            "runtime_root": "tts_runtime",
            "deps_root": "tts_runtime/deps",
            "private_python": {
                "status": "pass",
                "exists": True,
                "relative_base": "install_root",
                "relative_path": "runtime/python/python.exe",
            },
            "tiers": {
                "low": {"status": "pass", "engine": "gpt_sovits_v2proplus", "backend": "cpu"},
                "medium": {"status": "pass", "engine": "gpt_sovits_v2proplus", "backend": "rocm"},
                "high": {"status": "pass", "engine": "cosyvoice3", "backend": "vulkan"},
            },
            "components": [
                {
                    "id": "app_private_python",
                    "relative_base": "install_root",
                    "relative_path": "runtime/python/python.exe",
                }
            ],
        },
    )
    env_legacy_nofp = voice_env_guard.check_voice_environment(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(
            tts_tier="medium",
            tts_runtime_dir=str(rt_dir),
            tts_gpt_sovits_gpu_backend="rocm",
            tts_cosyvoice3_backend="vulkan",
        ),
        deep=False,
    )
    assert env_legacy_nofp["manifest"]["valid"] is False
    assert env_legacy_nofp["manifest"]["error"] == "hardware_fingerprint_missing"
    assert env_legacy_nofp["tiers"]["medium"]["status"] == voice_env_guard.STATUS_UNVERIFIED
    assert env_legacy_nofp["tiers"]["high"]["status"] == voice_env_guard.STATUS_UNVERIFIED
    assert env_legacy_nofp["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert env_legacy_nofp["ready_tiers"] == ["low"]

    # --- Case 5: Importable CPU-only torch on GPU machine -> deep env_guard, doctor & worker all agree ---
    _set_machine("amd")
    voice_env_guard.write_voice_dependency_manifest(data_dir, install_root=install_root)
    monkeypatch.setattr(
        voice_env_guard,
        "probe_python_runtime",
        lambda *_a, **_k: _fake_torch_probe("cpu", "2.6.0+cpu"),
    )
    monkeypatch.setattr(
        voice_env_guard,
        "probe_cosyvoice3_backends",
        lambda *_a, **_k: voice_env_guard.evaluate_cosyvoice3_backend(
            {"runtime_ready": True, "model_ready": True, "frontend_ready": True},
            requested_backend="vulkan",
            entries=[{"name": "CPU", "description": "x64"}],
        ),
    )

    repo = AssetRepository(base_dir=data_dir)
    app_cfg_med = AppConfig(
        data_dir=str(data_dir),
        audio=AudioConfig(
            tts_tier="medium",
            tts_runtime_dir=str(rt_dir),
            tts_gpt_sovits_gpu_backend="auto",
        ),
    )
    repo.save_config(app_cfg_med)
    monkeypatch.setattr(
        cli_mod,
        "_probe_audio_and_tts",
        lambda *_a, **_k: (
            {"output_devices": 1, "input_devices": 1},
            {"ready": True, "status": "ok", "gpt_sovits_ready": True, "gpt_sovits_status": "ok"},
        ),
    )
    doc_med = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    ve_med = doc_med["voice_environment"]
    assert ve_med["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert ve_med["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert ve_med["tiers"]["medium"]["backend"] == "cpu"
    assert ve_med["ready_tiers"] == ["low"]
    assert doc_med["tts"]["effective_gate_ready"] is False
    assert doc_med["tts"]["ready"] is False
    assert doc_med["tts"]["active_tier_backend"] == "cpu"
    assert doc_med["tts"]["ready_tiers"] == ["low"]

    # Switch active_tier to low (CPU): doctor reports ready=True independently!
    app_cfg_low = app_cfg_med.model_copy(
        update={"audio": app_cfg_med.audio.model_copy(update={"tts_tier": "low"})}
    )
    repo.save_config(app_cfg_low)
    doc_low = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_low["tts"]["effective_gate_ready"] is True
    assert doc_low["tts"]["ready"] is True
    assert doc_low["tts"]["active_tier_backend"] == "cpu"

    # Worker probe with CPU-only torch agrees with doctor & env_guard.
    cpu_only_torch = types.SimpleNamespace(
        version=types.SimpleNamespace(hip=None, cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
    )
    worker_cpu_torch = probe_gpt_sovits_gpu_device(
        requested_device="gpu", requested_backend="auto", torch_module=cpu_only_torch
    )
    assert worker_cpu_torch["actual_backend"] == "cpu"
    assert worker_cpu_torch["used_cpu_fallback"] is True


# ---------------------------------------------------------------------------
# Defect 6: Cancel on final progress callback aborts commit in both hash & no-hash modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verify_hashes", [False, True], ids=["no_hash_fastpath", "with_hash"])
def test_defect6_cancel_on_final_progress_callback_never_commits_and_keeps_part(
    tmp_path: Path, verify_hashes: bool
) -> None:
    payload = b"resumable-download-cancel-on-final-callback-" * 1024
    expected_sha = _sha256_bytes(payload) if verify_hashes else ""

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload)), "accept-ranges": "bytes"},
            request=request,
        )

    dest = tmp_path / f"artifact_{verify_hashes}.bin"
    cancel_ev = threading.Event()
    progress_seen: list[tuple[int, int]] = []

    def _on_progress(_label: str, done: int, total: int, _src: str) -> None:
        progress_seen.append((done, total))
        if total > 0 and done >= total:
            cancel_ev.set()

    with pytest.raises(resumable_download.ResumableDownloadCancelled):
        resumable_download.download_file_resumable(
            ["https://mirror.example.invalid/model.bin"],
            dest,
            label="model.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            verify_hashes=verify_hashes,
            require_sha256=verify_hashes,
            cancel_event=cancel_ev,
            progress_callback=_on_progress,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
        )

    assert any(done >= len(payload) for done, _tot in progress_seen)
    assert not dest.exists()
    assert resumable_download.partial_file_path(dest).is_file()
    assert resumable_download.partial_file_path(dest).stat().st_size == len(payload)
    assert resumable_download.state_file_path(dest).is_file()


def test_defect6_wrong_sha256_still_rejected_and_cleans_corrupt_partial(
    tmp_path: Path,
) -> None:
    payload = b"corrupt-payload-bytes" * 256

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
            request=request,
        )

    dest = tmp_path / "bad_hash.bin"
    with pytest.raises(resumable_download.ResumableDownloadCorruptError):
        resumable_download.download_file_resumable(
            ["https://mirror.example.invalid/bad.bin"],
            dest,
            label="bad.bin",
            expected_size=len(payload),
            expected_sha256="0" * 64,
            verify_hashes=True,
            require_sha256=True,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_handler)),
        )
    assert not dest.exists()
    assert not resumable_download.partial_file_path(dest).exists()


# ---------------------------------------------------------------------------
# Defect 7: Startup preflight single-consume & stale/replaced dialog guard
# ---------------------------------------------------------------------------


def test_defect7_startup_preflight_manual_recheck_and_stale_dialog_never_close_or_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from openvts_live.ui.widgets import preflight_panel as pf_mod
    from openvts_live.ui.widgets.preflight_panel import (
        PreflightDialog,
        drain_active_preflight_workers,
    )
    from openvts_live.ui.window import OpenVTSMainWindow

    repo = AssetRepository(base_dir=tmp_path / "data")
    repo.save_config(AppConfig(data_dir=str(tmp_path / "data")))

    # Snapshot toggles from not-ready (startup) -> ready (user manual recheck).
    snap_state = {"ready": False}

    def _fake_collect(_repo: Any, *, vts_ready: bool = False, **_kw: Any) -> dict[str, Any]:
        del vts_ready
        if snap_state["ready"]:
            return {
                "llm_state": "ok",
                "llm_reason": "",
                "tts_ready": True,
                "tts_tier_ready": True,
                "stt_ready": True,
                "vts_ready": True,
                "in_devices": [{"name": "Mic"}],
                "vc_names": ["VB-Cable"],
            }
        return {
            "llm_state": "missing",
            "llm_reason": "未配置",
            "tts_ready": False,
            "tts_tier_ready": False,
            "stt_ready": False,
            "vts_ready": False,
            "in_devices": [],
            "vc_names": [],
        }

    monkeypatch.setattr(pf_mod, "collect_preflight_snapshot", _fake_collect)

    # Lightweight host exercising the real OpenVTSMainWindow startup preflight methods.
    class _SpyDialog(PreflightDialog):
        def __init__(self) -> None:
            super().__init__(repo, None, async_check=False)
            self.show_calls = 0
            self.close_calls = 0
            self.delete_later_calls = 0

        def show(self) -> None:
            self.show_calls += 1
            super().show()

        def close(self) -> bool:
            self.close_calls += 1
            return super().close()

        def deleteLater(self) -> None:  # noqa: N802
            self.delete_later_calls += 1
            super().deleteLater()

    created: list[_SpyDialog] = []

    class _Host:
        def __init__(self) -> None:
            self.repo = repo
            self._startup_preflight_shown = False
            self._startup_preflight_pending = None
            self._startup_preflight_pending_token = None
            self._startup_preflight_connection = None
            self._startup_preflight_token = 0
            self._open_preflight_dialog = None

        _clear_startup_preflight_pending = OpenVTSMainWindow._clear_startup_preflight_pending
        maybe_show_first_run_preflight = OpenVTSMainWindow.maybe_show_first_run_preflight
        _on_startup_preflight_snapshot = OpenVTSMainWindow._on_startup_preflight_snapshot

        def open_preflight_dialog(self, *, exec_dialog: bool = False) -> _SpyDialog:
            del exec_dialog
            self._clear_startup_preflight_pending()
            dlg = _SpyDialog()
            self._open_preflight_dialog = dlg
            created.append(dlg)
            return dlg

    host = _Host()
    try:
        # Path 1: First startup check is NOT ready -> dialog opens, startup decision consumed once.
        dlg1 = host.maybe_show_first_run_preflight()
        assert dlg1 is not None
        dlg1.panel.recheck(sync=True)
        app.processEvents()
        assert dlg1.show_calls == 1
        assert dlg1.close_calls == 0
        assert dlg1.delete_later_calls == 0
        assert host._startup_preflight_shown is True
        assert host._startup_preflight_pending is None

        # User fixes everything in the same window and clicks "重新检查" -> becomes ready!
        # Window MUST NOT auto-close or deleteLater!
        snap_state["ready"] = True
        dlg1.panel.recheck(sync=True)
        app.processEvents()
        assert dlg1.all_required_ready() is True
        assert dlg1.close_calls == 0
        assert dlg1.delete_later_calls == 0
        assert dlg1.show_calls == 1

        # Even a direct late callback invocation for dlg1 must be ignored.
        host._on_startup_preflight_snapshot(dlg1, True)
        host._on_startup_preflight_snapshot(dlg1, False)
        assert dlg1.close_calls == 0
        assert dlg1.delete_later_calls == 0
        assert dlg1.show_calls == 1

        # Path 2: Stale/replaced dialog receives late snapshot -> ZERO show/close/deleteLater calls!
        host2 = _Host()
        old_dlg = host2.maybe_show_first_run_preflight()
        assert old_dlg is not None
        assert host2._startup_preflight_pending is old_dlg
        # Open a newer dialog replacing old_dlg before old_dlg's snapshot arrives.
        new_dlg = host2.open_preflight_dialog(exec_dialog=False)
        assert new_dlg is not old_dlg
        assert host2._startup_preflight_pending is None

        # Late snapshot emitted from old_dlg (both via signal and direct callback) must be no-op.
        old_dlg.panel.snapshot_applied.emit(1, True)
        old_dlg.panel.snapshot_applied.emit(2, False)
        host2._on_startup_preflight_snapshot(old_dlg, True)
        host2._on_startup_preflight_snapshot(old_dlg, False)
        app.processEvents()
        assert old_dlg.show_calls == 0
        assert old_dlg.close_calls == 0
        assert old_dlg.delete_later_calls == 0
    finally:
        for d in created:
            d.panel.shutdown_worker()
            super(_SpyDialog, d).close()
            super(_SpyDialog, d).deleteLater()
        drain_active_preflight_workers(wait_ms=1000)
        app.processEvents()


# ---------------------------------------------------------------------------
# Stage 5 Round 2: Defect 1 (#5) fast-check vs doctor vs worker GPU torch wheel contrast
# ---------------------------------------------------------------------------


def _write_fake_torch_wheel(
    site_packages: Path,
    *,
    kind: str,
) -> None:
    """Write pure-file fake PyTorch wheel metadata (version.py + dist-info/METADATA)."""
    torch_dir = site_packages / "torch"
    if torch_dir.exists():
        shutil.rmtree(torch_dir)
    for old_di in list(site_packages.glob("torch-*.dist-info")):
        shutil.rmtree(old_di)
    if kind == "none":
        return
    torch_dir.mkdir(parents=True, exist_ok=True)
    if kind == "cpu":
        ver = "2.6.0+cpu"
        ver_py = (
            "from typing import Optional\n"
            f"__version__ = '{ver}'\n"
            "debug = False\n"
            "cuda: Optional[str] = None\n"
            "hip: Optional[str] = None\n"
        )
    elif kind == "rocm":
        ver = "2.11.0+rocm10.0.0"
        ver_py = (
            "from typing import Optional\n"
            f"__version__ = '{ver}'\n"
            "debug = False\n"
            "cuda: Optional[str] = None\n"
            "hip: Optional[str] = '10.0.0'\n"
        )
    elif kind == "cuda":
        ver = "2.6.0+cu126"
        ver_py = (
            "from typing import Optional\n"
            f"__version__ = '{ver}'\n"
            "debug = False\n"
            "cuda: Optional[str] = '12.6'\n"
            "hip: Optional[str] = None\n"
        )
    else:
        raise ValueError(f"Unknown fake torch kind: {kind}")

    (torch_dir / "__init__.py").write_text(f"__version__ = '{ver}'\n", encoding="utf-8")
    (torch_dir / "version.py").write_text(ver_py, encoding="utf-8")
    dist_info = site_packages / f"torch-{ver}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: torch\nVersion: {ver}\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("host_kind", "expected_gpu_be", "wrong_gpu_be"),
    [
        ("amd", "rocm", "cuda"),
        ("nvidia", "cuda", "rocm"),
    ],
    ids=["amd_rocm", "nvidia_cuda"],
)
def test_defect5_r2_fast_check_doctor_and_worker_match_on_cpu_vs_gpu_torch_wheels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    expected_gpu_be: str,
    wrong_gpu_be: str,
) -> None:
    import builtins

    from openvts_live import cli as cli_mod
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    reports = _make_hw_reports()
    host_rep = reports[host_kind]
    monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(host_rep))
    monkeypatch.setattr(
        hardware,
        "compute_hardware_fingerprint",
        lambda _r=None: host_rep["hardware_fingerprint"],
    )

    install_root = tmp_path / f"NakaLive_{host_kind}"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    private_py = py_dir / "python.exe"
    private_py.write_bytes(b"MZ")
    rt_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": False},
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )
    monkeypatch.setattr(
        cli_mod,
        "_probe_audio_and_tts",
        lambda *_a, **_k: (
            {"output_devices": 1, "input_devices": 1},
            {"ready": True, "status": "ok", "gpt_sovits_ready": True, "gpt_sovits_status": "ok"},
        ),
    )

    # Matching local hardware fingerprint manifest on the same install tree.
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=AudioConfig(
            tts_tier="medium",
            tts_runtime_dir=str(rt_dir),
            tts_gpt_sovits_gpu_backend="auto",
        ),
    )
    repo = AssetRepository(base_dir=data_dir)
    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="auto",
    )
    cfg_low = cfg_med.model_copy(update={"tts_tier": "low"})

    def _run_fast_check_no_torch_import(ac: AudioConfig) -> dict[str, Any]:
        real_import = builtins.__import__

        def _guard_import(name: str, *a: Any, **kw: Any) -> Any:
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("deep=False fast check must NEVER import torch")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", _guard_import)
        try:
            return voice_env_guard.check_voice_environment(
                data_dir,
                active_tier=ac.tts_tier,
                install_root=install_root,
                audio_config=ac,
                deep=False,
            )
        finally:
            monkeypatch.setattr(builtins, "__import__", real_import)

    def _make_probe_for(kind: str) -> dict[str, Any]:
        if kind == "cpu":
            return {
                "ok": True,
                "modules": {
                    "torch": "2.6.0+cpu",
                    "numpy": "1.26.4",
                    "soundfile": "0.13.1",
                    "transformers": "4.49.0",
                },
                "module_files": {},
                "module_paths": {},
                "origin_errors": {},
                "errors": {},
                "providers": [],
                "torch_gpu": {
                    "available": False,
                    "backend": "cpu",
                    "cuda_available": False,
                    "hip_version": "",
                    "cuda_version": "",
                },
                "returncode": 0,
                "sys_executable": str(private_py),
            }
        ver = "2.11.0+rocm10.0.0" if kind == "rocm" else "2.6.0+cu126"
        return {
            "ok": True,
            "modules": {
                "torch": ver,
                "numpy": "1.26.4",
                "soundfile": "0.13.1",
                "transformers": "4.49.0",
            },
            "module_files": {},
            "module_paths": {},
            "origin_errors": {},
            "errors": {},
            "providers": [],
            "torch_gpu": {
                "available": True,
                "backend": kind,
                "cuda_available": True,
                "hip_version": "10.0.0" if kind == "rocm" else "",
                "cuda_version": "12.6" if kind == "cuda" else "",
            },
            "returncode": 0,
            "sys_executable": str(private_py),
        }

    def _make_worker_torch(kind: str) -> Any:
        if kind == "cpu":
            return types.SimpleNamespace(
                version=types.SimpleNamespace(hip=None, cuda=None),
                cuda=types.SimpleNamespace(is_available=lambda: False),
                float32="float32",
            )

        class _GpuTensor(_MiniTensor):
            def __init__(self, arr: np.ndarray, *, device: Any = "cuda:0", dtype: str = "float32") -> None:
                super().__init__(arr, dtype=dtype)
                self.device = str(device or "cuda:0")

            def transpose(self, d0: int, d1: int) -> _GpuTensor:
                axes = list(range(self._arr.ndim))
                axes[d0], axes[d1] = axes[d1], axes[d0]
                return _GpuTensor(np.transpose(self._arr, axes), device=self.device, dtype=self.dtype)

            def to(self, device: Any = None, dtype: Any = None) -> _GpuTensor:
                return _GpuTensor(
                    self._arr.copy(),
                    device=str(device or self.device),
                    dtype=str(dtype or self.dtype),
                )

        class _IdentityOp:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.device = "cpu"
                self.dtype = "float32"

            def to(self, device: Any = None, dtype: Any = None) -> _IdentityOp:
                if device is not None:
                    self.device = str(device)
                if dtype is not None:
                    self.dtype = str(dtype)
                return self

            def __call__(self, x: _GpuTensor) -> _GpuTensor:
                return _GpuTensor(x._arr.copy(), device=self.device, dtype=self.dtype)

        t_mod = _make_mini_torch()
        t_mod.version = types.SimpleNamespace(
            hip="10.0.0" if kind == "rocm" else None,
            cuda="12.6" if kind == "cuda" else None,
        )
        t_mod.device = lambda d: str(d)
        t_mod.randn = lambda shape, device=None, dtype=None: _GpuTensor(
            np.ones(shape, dtype=np.float32),
            device=str(device or "cuda:0"),
            dtype=str(dtype or "float32"),
        )
        t_mod.matmul = lambda a, b: _GpuTensor(
            np.matmul(a._arr, b._arr),
            device=getattr(a, "device", "cuda:0"),
            dtype=a.dtype,
        )
        t_mod.isfinite = lambda x: types.SimpleNamespace(
            all=lambda: types.SimpleNamespace(item=lambda: bool(np.all(np.isfinite(x._arr))))
        )
        t_mod.nn = types.SimpleNamespace(
            Conv1d=_IdentityOp,
            ConvTranspose1d=_IdentityOp,
            Linear=_IdentityOp,
            functional=types.SimpleNamespace(),
        )
        t_mod.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _i=0: (
                "AMD Radeon AI PRO R9700" if kind == "rocm" else "NVIDIA GeForce RTX 4090"
            ),
            get_device_properties=lambda _i=0: types.SimpleNamespace(
                gcnArchName="gfx1201" if kind == "rocm" else "",
                major=9 if kind == "cuda" else 12,
                minor=0,
            ),
            synchronize=lambda: None,
            empty_cache=lambda: None,
        )
        return t_mod

    # --- A. Missing torch package in private site-packages -> BOTH low and medium missing ---
    _write_fake_torch_wheel(site_packages, kind="none")
    fast_missing = _run_fast_check_no_torch_import(cfg_med)
    assert fast_missing["manifest"]["valid"] is True
    assert fast_missing["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["backend"] == "none"
    assert fast_missing["tiers"]["medium"]["detail"]["gpu_backend_status"] == "missing"
    assert fast_missing["ready_tiers"] == []
    assert fast_missing["overall_status"] == voice_env_guard.STATUS_MISSING

    # --- B. CPU-only PyTorch wheel: fast check, install dialog, doctor & worker ALL reject medium ---
    _write_fake_torch_wheel(site_packages, kind="cpu")
    fast_cpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_cpu["manifest"]["valid"] is True
    assert fast_cpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_cpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert fast_cpu["tiers"]["medium"]["backend"] == "cpu"
    assert fast_cpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "cpu_only"
    assert fast_cpu["ready_tiers"] == ["low"]
    assert "medium" not in fast_cpu["ready_tiers"]

    # Production install dialog fast-check path agrees with guard (medium blocked, low ready).
    dlg_worker_med = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="medium",
        data_root=str(data_dir),
        audio_config=cfg_med,
    )
    attached_cpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_cpu_med["ready"] is False
    assert attached_cpu_med["guard"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert attached_cpu_med["guard"]["backend"] == "cpu"

    dlg_worker_low = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        audio_config=cfg_low,
    )
    attached_cpu_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_cpu_low["ready"] is True

    monkeypatch.setattr(
        voice_env_guard,
        "probe_python_runtime",
        lambda *_a, **_k: _make_probe_for("cpu"),
    )
    repo.save_config(AppConfig(data_dir=str(data_dir), audio=cfg_med))
    doc_cpu_med = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_cpu_med["voice_environment"]["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert (
        doc_cpu_med["voice_environment"]["tiers"]["medium"]["status"]
        == voice_env_guard.STATUS_DEGRADED
    )
    assert doc_cpu_med["voice_environment"]["tiers"]["medium"]["backend"] == "cpu"
    assert doc_cpu_med["voice_environment"]["ready_tiers"] == ["low"]
    assert doc_cpu_med["tts"]["ready"] is False
    assert doc_cpu_med["tts"]["effective_gate_ready"] is False

    repo.save_config(AppConfig(data_dir=str(data_dir), audio=cfg_low))
    doc_cpu_low = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_cpu_low["tts"]["ready"] is True
    assert doc_cpu_low["tts"]["effective_gate_ready"] is True

    worker_cpu = probe_gpt_sovits_gpu_device(
        requested_device="gpu",
        requested_backend="auto",
        torch_module=_make_worker_torch("cpu"),
    )
    assert worker_cpu["actual_backend"] == "cpu"
    assert worker_cpu["used_cpu_fallback"] is True

    # --- C. Wrong-vendor GPU wheel (CUDA on AMD / ROCm on NVIDIA) also rejected in fast check ---
    _write_fake_torch_wheel(site_packages, kind=wrong_gpu_be)
    fast_wrong = _run_fast_check_no_torch_import(cfg_med)
    assert fast_wrong["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_wrong["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert fast_wrong["tiers"]["medium"]["backend"] == "cpu"
    assert fast_wrong["tiers"]["medium"]["detail"]["gpu_backend_status"] == "gpu_backend_mismatch"
    assert fast_wrong["ready_tiers"] == ["low"]

    # --- D. Matching valid GPU wheel on same install tree: fast check, doctor & worker ALL pass ---
    _write_fake_torch_wheel(site_packages, kind=expected_gpu_be)
    fast_gpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_gpu["manifest"]["valid"] is True
    assert fast_gpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["backend"] == expected_gpu_be
    assert fast_gpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "verified_static"
    assert "low" in fast_gpu["ready_tiers"]
    assert "medium" in fast_gpu["ready_tiers"]

    attached_gpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_gpu_med["ready"] is True
    assert attached_gpu_med["guard"]["status"] == voice_env_guard.STATUS_PASS
    assert attached_gpu_med["guard"]["backend"] == expected_gpu_be

    monkeypatch.setattr(
        voice_env_guard,
        "probe_python_runtime",
        lambda *_a, **_k: _make_probe_for(expected_gpu_be),
    )
    repo.save_config(AppConfig(data_dir=str(data_dir), audio=cfg_med))
    doc_gpu_med = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_gpu_med["voice_environment"]["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert (
        doc_gpu_med["voice_environment"]["tiers"]["medium"]["status"]
        == voice_env_guard.STATUS_PASS
    )
    assert doc_gpu_med["voice_environment"]["tiers"]["medium"]["backend"] == expected_gpu_be
    assert "medium" in doc_gpu_med["voice_environment"]["ready_tiers"]
    assert doc_gpu_med["tts"]["ready"] is True
    assert doc_gpu_med["tts"]["effective_gate_ready"] is True
    assert doc_gpu_med["tts"]["active_tier_backend"] == expected_gpu_be

    worker_gpu = probe_gpt_sovits_gpu_device(
        requested_device="gpu",
        requested_backend="auto",
        torch_module=_make_worker_torch(expected_gpu_be),
    )
    assert worker_gpu["actual_backend"] == expected_gpu_be
    assert worker_gpu["used_cpu_fallback"] is False


# ---------------------------------------------------------------------------
# Stage 5 Round 2: Defect 2 (#2/#3) atomic FP32 downgrade failure & non-reuse contrast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failing_submodel", "bad_second_chunk"),
    [
        ("t2s", "nan"),
        ("t2s", RuntimeError("HIP kernel failure")),
        ("vits", "nan"),
        ("bert", "nan"),
    ],
    ids=["t2s_oom_on_nan", "t2s_oom_on_exc", "vits_oom_on_nan", "bert_oom_on_nan"],
)
def test_defect2_3_r2_fp32_downgrade_failure_never_fakes_fp32_or_reuses_half_converted_worker(
    tmp_path: Path,
    failing_submodel: str,
    bad_second_chunk: Any,
) -> None:
    ge_npz = _sample_ge_npz()
    holder = _build_loaded_holder(
        tmp_path,
        backend="rocm",
        precision="fp16",
        stream_chunk_plan=["good", bad_second_chunk, "good"],
    )

    def _boom_to(device: Any = None, dtype: Any = None) -> Any:
        _ = device, dtype
        raise RuntimeError(f"CUDA out of memory while converting {failing_submodel} to fp32")

    if failing_submodel == "t2s":
        holder.t2s_model.to = _boom_to  # type: ignore[method-assign]
    elif failing_submodel == "vits":
        holder.vits_model.to = _boom_to  # type: ignore[method-assign]
    else:
        assert holder.frontend is not None
        holder.frontend.bert_model.to = _boom_to  # type: ignore[method-assign]

    frames = _dispatch_and_read_all(
        holder,
        {
            "cmd": "synthesize_stream",
            "req_id": "downgrade_oom_1",
            "text": "首块有效加二块降级失败。",
            "ge_cache_key": "k",
        },
        ge_npz,
    )
    chunk_frames = [(h, p) for h, p in frames if h.get("type") == "chunk"]
    done_frames = [h for h, _p in frames if h.get("type") == "done"]
    err_frames = [h for h, _p in frames if h.get("type") == "error"]

    # 1. Chunk 0 emitted ONCE; bad chunk 1 NEVER emitted; no false done frame.
    assert len(chunk_frames) == 1
    assert chunk_frames[0][0]["chunk_index"] == 0
    pcm0 = np.frombuffer(chunk_frames[0][1], dtype="<f4")
    assert pcm0.size > 0 and np.all(np.isfinite(pcm0)) and float(np.max(np.abs(pcm0))) > 0.05
    assert done_frames == []
    assert len(err_frames) == 1

    # 2. Honest error frame: aborted=True, fallback_failed=True, never claims precision="fp32".
    err = err_frames[0]
    assert err["aborted"] is True
    assert err["fallback_failed"] is True
    assert err["fp16_downgraded"] is False
    assert err["worker_corrupted"] is True
    assert err["loaded"] is False
    assert err["precision"] == "fp16"
    assert err["chunk_count"] == 1
    assert "CUDA out of memory" in err["fallback_error"]

    # 3. Holder state & actual models unloaded and consistent (no half-converted survivor).
    assert holder.precision == "fp16"
    assert holder.gpu_audit["precision"] == "fp16"
    assert holder.loaded is False
    assert holder.corrupted is True
    assert holder.fallback_failed is True
    assert holder.frontend is None
    assert holder.t2s_model is None
    assert holder.vits_model is None
    assert holder.module_placement == {}

    # 4. Status request agrees with IPC error frame & real model state.
    st = _dispatch_and_read_all(holder, {"cmd": "status", "req_id": "st_after_oom"})[0][0]
    assert st["type"] == "status"
    assert st["loaded"] is False
    assert st["corrupted"] is True
    assert st["fallback_failed"] is True
    assert st["precision"] == "fp16"
    assert st["module_placement"] == {}
    assert "CUDA out of memory" in st["fallback_failure_error"]

    # 5. Subsequent direct request on the SAME corrupted holder is honestly rejected (zero chunks).
    with pytest.raises(GptSovitsWorkerCorruptedError):
        holder.stream_synthesize(
            text="不能复用损坏实例。",
            ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
            cancel_check=lambda: False,
            emit_chunk=lambda _pcm, _m: None,
        )
    reuse_frames = _dispatch_and_read_all(
        holder,
        {"cmd": "synthesize_stream", "req_id": "reuse_corrupt", "text": "二次请求。", "ge_cache_key": "k"},
        ge_npz,
    )
    assert [h for h, _ in reuse_frames if h.get("type") == "chunk"] == []
    assert len(reuse_frames) == 1
    assert reuse_frames[0][0]["type"] == "error"
    assert reuse_frames[0][0]["worker_corrupted"] is True
    assert reuse_frames[0][0]["fallback_failed"] is True
    assert reuse_frames[0][0]["loaded"] is False
    assert reuse_frames[0][0]["precision"] == "fp16"

    # 6. Engine side: discards & kills corrupted worker, never claims fp32, cleanly spawns fresh worker.
    good_pcm = (
        0.25 * np.sin(2.0 * math.pi * 440.0 * (np.arange(3200, dtype=np.float32) / 32000.0))
    ).astype("<f4").tobytes()

    class _TrackedReplayWorker:
        def __init__(self, queued: list[tuple[dict[str, Any], bytes]], *, prec: str) -> None:
            self._q = list(queued)
            self.killed = False
            self.send_count = 0
            self.ready = {
                "type": "ready",
                "actual_backend": "rocm",
                "actual_device": "cuda:0",
                "actual_device_name": "Fake ROCM GPU",
                "precision": prec,
                "supports_ge_cache": True,
            }

        def is_alive(self) -> bool:
            return not self.killed

        def send(self, hdr: dict[str, Any], payload: bytes = b"") -> None:
            _ = payload
            self.send_count += 1
            rid = str(hdr.get("req_id") or "")
            self._q = [({**h, "req_id": rid}, p) for h, p in self._q]

        def read_frame(self, timeout: float | None = None) -> tuple[dict[str, Any], bytes] | None:
            _ = timeout
            return self._q.pop(0) if self._q else None

        def kill(self) -> None:
            self.killed = True

    bad_worker = _TrackedReplayWorker(frames, prec="fp16")
    fresh_worker = _TrackedReplayWorker(
        [
            (
                {"type": "chunk", "chunk_index": 0, "tokens": 8, "is_final": True, "sample_rate": 32000},
                good_pcm,
            ),
            (
                {"type": "done", "cancelled": False, "chunk_count": 1, "sample_rate": 32000, "precision": "fp32"},
                b"",
            ),
        ],
        prec="fp32",
    )
    spawned: list[_TrackedReplayWorker] = []

    def _factory() -> _TrackedReplayWorker:
        w = bad_worker if not spawned else fresh_worker
        spawned.append(w)
        return w

    eng = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path,
        tier="medium",
        device="gpu",
        worker_factory=_factory,
    )
    eng.extract_or_blend_ge = lambda *_a, **_k: (  # type: ignore[method-assign]
        ge_npz,
        True,
        {"recipe_digest": "a" * 64},
    )

    chunks_req1: list[Any] = []
    with pytest.raises(RuntimeError, match="流式合成失败"):
        for ch in eng.synthesize_stream("首块有效加二块降级失败。"):
            chunks_req1.append(ch)
    assert len(chunks_req1) == 1
    assert bad_worker.killed is True
    assert eng._worker is None
    assert eng.precision == "fp16"
    assert eng.runtime_device_info()["precision"] == "fp16"
    assert eng.runtime_device_info()["fallback_failed"] is True
    assert eng.runtime_device_info()["worker_corrupted"] is True

    # Next request MUST spawn a brand new clean worker (bad_worker is NEVER reused).
    chunks_req2 = list(eng.synthesize_stream("后续请求重建干净实例。"))
    assert len(spawned) == 2
    assert bad_worker.send_count == 1
    assert fresh_worker.send_count == 1
    assert len(chunks_req2) == 1
    assert eng.precision == "fp32"


def test_defect2_3_r2_chunk0_fp32_downgrade_failure_aborts_honestly(tmp_path: Path) -> None:
    ge_npz = _sample_ge_npz()
    holder = _build_loaded_holder(
        tmp_path,
        backend="cuda",
        precision="fp16",
        stream_chunk_plan=["nan", "good"],
    )
    holder.t2s_model.to = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("OOM on chunk0"))  # type: ignore[method-assign]

    frames = _dispatch_and_read_all(
        holder,
        {"cmd": "synthesize_stream", "req_id": "c0_oom", "text": "首块降级失败。", "ge_cache_key": "k"},
        ge_npz,
    )
    assert [h for h, _ in frames if h.get("type") == "chunk"] == []
    assert len(frames) == 1
    err = frames[0][0]
    assert err["type"] == "error"
    assert err["aborted"] is True
    assert err["fallback_failed"] is True
    assert err["fp16_downgraded"] is False
    assert err["worker_corrupted"] is True
    assert err["loaded"] is False
    assert err["precision"] == "fp16"
    assert err["chunk_count"] == 0
    assert holder.loaded is False
    assert holder.corrupted is True
    assert holder.precision == "fp16"
    assert holder.gpu_audit["precision"] == "fp16"


# ---------------------------------------------------------------------------
# Stage 5 Round 3: Defect 5 orphan pydeps GPU dist-info vs CPU site-packages
# ---------------------------------------------------------------------------


def _write_orphan_torch_dist_info(target_dir: Path, *, kind: str) -> Path:
    """Write ONLY an orphan ``torch-*.dist-info/METADATA`` (no ``torch/`` package)."""
    torch_dir = target_dir / "torch"
    if torch_dir.exists():
        shutil.rmtree(torch_dir)
    for old_di in list(target_dir.glob("torch-*.dist-info")):
        shutil.rmtree(old_di)
    ver = "2.11.0+rocm10.0.0" if kind == "rocm" else "2.6.0+cu126"
    dist_info = target_dir / f"torch-{ver}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: torch\nVersion: {ver}\n",
        encoding="utf-8",
    )
    return dist_info


@pytest.mark.parametrize(
    ("host_kind", "expected_gpu_be"),
    [
        ("amd", "rocm"),
        ("nvidia", "cuda"),
    ],
    ids=["amd_rocm", "nvidia_cuda"],
)
def test_defect5_r3_orphan_pydeps_gpu_dist_info_never_shadows_cpu_site_packages_or_missing_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    expected_gpu_be: str,
) -> None:
    import builtins

    from openvts_live import cli as cli_mod
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    reports = _make_hw_reports()
    host_rep = reports[host_kind]
    monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(host_rep))
    monkeypatch.setattr(
        hardware,
        "compute_hardware_fingerprint",
        lambda _r=None: host_rep["hardware_fingerprint"],
    )

    install_root = tmp_path / f"NakaLive_r3_{host_kind}"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    pydeps_dir = rt_dir / "gpt_sovits_v2proplus" / "pydeps"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    pydeps_dir.mkdir(parents=True, exist_ok=True)
    site_packages.mkdir(parents=True, exist_ok=True)
    private_py = py_dir / "python.exe"
    private_py.write_bytes(b"MZ")

    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "pydeps_dir": str(pydeps_dir),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": False},
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )
    monkeypatch.setattr(
        cli_mod,
        "_probe_audio_and_tts",
        lambda *_a, **_k: (
            {"output_devices": 1, "input_devices": 1},
            {"ready": True, "status": "ok", "gpt_sovits_ready": True, "gpt_sovits_status": "ok"},
        ),
    )

    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="auto",
    )
    cfg_low = cfg_med.model_copy(update={"tts_tier": "low"})
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=cfg_med,
    )
    repo = AssetRepository(base_dir=data_dir)

    def _run_fast_check_no_torch_import(ac: AudioConfig) -> dict[str, Any]:
        real_import = builtins.__import__

        def _guard_import(name: str, *a: Any, **kw: Any) -> Any:
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("deep=False fast check must NEVER import torch")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", _guard_import)
        try:
            return voice_env_guard.check_voice_environment(
                data_dir,
                active_tier=ac.tts_tier,
                install_root=install_root,
                audio_config=ac,
                deep=False,
            )
        finally:
            monkeypatch.setattr(builtins, "__import__", real_import)

    dlg_worker_med = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="medium",
        data_root=str(data_dir),
        audio_config=cfg_med,
    )
    dlg_worker_low = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        audio_config=cfg_low,
    )

    # --- A. Orphan GPU dist-info in pydeps with NO torch package anywhere -> BOTH low & medium missing ---
    _write_orphan_torch_dist_info(pydeps_dir, kind=expected_gpu_be)
    _write_fake_torch_wheel(site_packages, kind="none")

    fast_orphan_only = _run_fast_check_no_torch_import(cfg_med)
    assert fast_orphan_only["manifest"]["valid"] is True
    assert fast_orphan_only["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_orphan_only["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_orphan_only["tiers"]["medium"]["backend"] == "none"
    assert fast_orphan_only["tiers"]["medium"]["detail"]["gpu_backend_status"] == "missing"
    assert fast_orphan_only["ready_tiers"] == []
    assert "low" not in fast_orphan_only["ready_tiers"]
    assert "medium" not in fast_orphan_only["ready_tiers"]

    attached_orphan_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_orphan_med["ready"] is False
    assert attached_orphan_med["guard"]["status"] == voice_env_guard.STATUS_MISSING
    assert attached_orphan_med["guard"]["backend"] == "none"
    attached_orphan_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_orphan_low["ready"] is False
    assert attached_orphan_low["guard"]["status"] == voice_env_guard.STATUS_MISSING
    assert attached_orphan_low["guard"]["backend"] == "none"

    # --- B. Exact counterexample: orphan same-vendor GPU dist-info in pydeps + CPU torch in site-packages ---
    _write_fake_torch_wheel(site_packages, kind="cpu")

    fast_shadowed = _run_fast_check_no_torch_import(cfg_med)
    assert fast_shadowed["manifest"]["valid"] is True
    assert fast_shadowed["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_shadowed["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert fast_shadowed["tiers"]["medium"]["backend"] == "cpu"
    assert fast_shadowed["tiers"]["medium"]["detail"]["gpu_backend_status"] == "cpu_only"
    assert fast_shadowed["ready_tiers"] == ["low"]
    assert "medium" not in fast_shadowed["ready_tiers"]

    attached_shadowed_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_shadowed_med["ready"] is False
    assert attached_shadowed_med["guard"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert attached_shadowed_med["guard"]["backend"] == "cpu"
    assert dlg_worker_low._attach_guard_summary({"ready": True})["ready"] is True

    monkeypatch.setattr(
        voice_env_guard,
        "probe_python_runtime",
        lambda *_a, **_k: {
            "ok": True,
            "modules": {
                "torch": "2.6.0+cpu",
                "numpy": "1.26.4",
                "soundfile": "0.13.1",
                "transformers": "4.49.0",
            },
            "module_files": {},
            "module_paths": {},
            "origin_errors": {},
            "errors": {},
            "providers": [],
            "torch_gpu": {
                "available": False,
                "backend": "cpu",
                "cuda_available": False,
                "hip_version": "",
                "cuda_version": "",
            },
            "returncode": 0,
            "sys_executable": str(private_py),
        },
    )
    repo.save_config(AppConfig(data_dir=str(data_dir), audio=cfg_med))
    doc_shadowed_med = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_shadowed_med["voice_environment"]["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert (
        doc_shadowed_med["voice_environment"]["tiers"]["medium"]["status"]
        == voice_env_guard.STATUS_DEGRADED
    )
    assert doc_shadowed_med["voice_environment"]["tiers"]["medium"]["backend"] == "cpu"
    assert doc_shadowed_med["voice_environment"]["ready_tiers"] == ["low"]
    assert "medium" not in doc_shadowed_med["voice_environment"]["ready_tiers"]
    assert doc_shadowed_med["tts"]["ready"] is False
    assert doc_shadowed_med["tts"]["effective_gate_ready"] is False

    repo.save_config(AppConfig(data_dir=str(data_dir), audio=cfg_low))
    doc_shadowed_low = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_shadowed_low["tts"]["ready"] is True
    assert doc_shadowed_low["tts"]["effective_gate_ready"] is True

    worker_cpu = probe_gpt_sovits_gpu_device(
        requested_device="gpu",
        requested_backend="auto",
        torch_module=types.SimpleNamespace(
            version=types.SimpleNamespace(hip=None, cuda=None),
            cuda=types.SimpleNamespace(is_available=lambda: False),
            float32="float32",
        ),
    )
    assert worker_cpu["actual_backend"] == "cpu"
    assert worker_cpu["used_cpu_fallback"] is True

    # --- C. Positive control: real same-vendor GPU torch package in pydeps takes precedence ---
    _write_fake_torch_wheel(pydeps_dir, kind=expected_gpu_be)
    fast_real_pydeps = _run_fast_check_no_torch_import(cfg_med)
    assert fast_real_pydeps["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_real_pydeps["tiers"]["medium"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_real_pydeps["tiers"]["medium"]["backend"] == expected_gpu_be
    assert fast_real_pydeps["tiers"]["medium"]["detail"]["gpu_backend_status"] == "verified_static"
    assert "low" in fast_real_pydeps["ready_tiers"]
    assert "medium" in fast_real_pydeps["ready_tiers"]
    attached_real_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_real_med["ready"] is True
    assert attached_real_med["guard"]["status"] == voice_env_guard.STATUS_PASS
    assert attached_real_med["guard"]["backend"] == expected_gpu_be


# ---------------------------------------------------------------------------
# Stage 6 Round 3: Edge Case 1 (platform-valid extension filtering) &
#                  Edge Case 2 (missing-torch orphan dist-info 4-way consistency)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host_kind", "expected_gpu_be"),
    [
        ("amd", "rocm"),
        ("nvidia", "cuda"),
    ],
    ids=["amd_rocm", "nvidia_cuda"],
)
def test_defect5_r4_invalid_platform_ext_torch_so_ignored_on_windows_and_never_fakes_gpu_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    expected_gpu_be: str,
) -> None:
    import builtins

    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    reports = _make_hw_reports()
    host_rep = reports[host_kind]
    monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(host_rep))
    monkeypatch.setattr(
        hardware,
        "compute_hardware_fingerprint",
        lambda _r=None: host_rep["hardware_fingerprint"],
    )

    install_root = tmp_path / f"NakaLive_r4_ext_{host_kind}"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    pydeps_dir = rt_dir / "gpt_sovits_v2proplus" / "pydeps"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    pydeps_dir.mkdir(parents=True, exist_ok=True)
    site_packages.mkdir(parents=True, exist_ok=True)
    private_py = py_dir / "python.exe"
    private_py.write_bytes(b"MZ")

    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "pydeps_dir": str(pydeps_dir),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": False},
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )

    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="auto",
    )
    cfg_low = cfg_med.model_copy(update={"tts_tier": "low"})
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=cfg_med,
    )

    def _run_fast_check_no_torch_import(ac: AudioConfig) -> dict[str, Any]:
        real_import = builtins.__import__

        def _guard_import(name: str, *a: Any, **kw: Any) -> Any:
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("deep=False fast check must NEVER import torch")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", _guard_import)
        try:
            return voice_env_guard.check_voice_environment(
                data_dir,
                active_tier=ac.tts_tier,
                install_root=install_root,
                audio_config=ac,
                deep=False,
            )
        finally:
            monkeypatch.setattr(builtins, "__import__", real_import)

    dlg_worker_med = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="medium",
        data_root=str(data_dir),
        audio_config=cfg_med,
    )
    dlg_worker_low = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        audio_config=cfg_low,
    )

    invalid_ext_name = "torch.so" if os.name == "nt" else "torch.pyd"

    # --- A. Invalid platform extension (torch.so on Windows) + orphan GPU dist-info in pydeps,
    #        real CPU-only torch in Lib/site-packages -> medium rejected, low independently ready ---
    _write_orphan_torch_dist_info(pydeps_dir, kind=expected_gpu_be)
    invalid_ext_path = pydeps_dir / invalid_ext_name
    invalid_ext_path.write_bytes(b"")
    _write_fake_torch_wheel(site_packages, kind="cpu")

    fast_cpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_cpu["manifest"]["valid"] is True
    assert fast_cpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_cpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert fast_cpu["tiers"]["medium"]["backend"] == "cpu"
    assert fast_cpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "cpu_only"
    assert fast_cpu["ready_tiers"] == ["low"]
    assert "medium" not in fast_cpu["ready_tiers"]

    attached_cpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_cpu_med["ready"] is False
    assert attached_cpu_med["guard"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert attached_cpu_med["guard"]["backend"] == "cpu"
    attached_cpu_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_cpu_low["ready"] is True
    assert attached_cpu_low["guard"]["status"] == voice_env_guard.STATUS_PASS

    # --- B. Same invalid extension + orphan GPU dist-info in pydeps, NO torch in site-packages -> missing ---
    _write_fake_torch_wheel(site_packages, kind="none")
    fast_missing = _run_fast_check_no_torch_import(cfg_med)
    assert fast_missing["manifest"]["valid"] is True
    assert fast_missing["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["backend"] == "none"
    assert fast_missing["tiers"]["medium"]["detail"]["gpu_backend_status"] == "missing"
    assert fast_missing["ready_tiers"] == []
    assert fast_missing["overall_status"] == voice_env_guard.STATUS_MISSING

    attached_missing_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_missing_med["ready"] is False
    assert attached_missing_med["guard"]["status"] == voice_env_guard.STATUS_MISSING
    attached_missing_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_missing_low["ready"] is False
    assert attached_missing_low["guard"]["status"] == voice_env_guard.STATUS_MISSING

    # --- C. Positive control: valid matching GPU torch wheel in pydeps passes fast check & dialog ---
    if invalid_ext_path.exists():
        invalid_ext_path.unlink()
    _write_fake_torch_wheel(pydeps_dir, kind=expected_gpu_be)
    fast_gpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_gpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["backend"] == expected_gpu_be
    assert fast_gpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "verified_static"
    assert "low" in fast_gpu["ready_tiers"]
    assert "medium" in fast_gpu["ready_tiers"]
    attached_gpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_gpu_med["ready"] is True
    assert attached_gpu_med["guard"]["status"] == voice_env_guard.STATUS_PASS
    assert attached_gpu_med["guard"]["backend"] == expected_gpu_be


@pytest.mark.parametrize(
    ("host_kind", "expected_gpu_be"),
    [
        ("amd", "rocm"),
        ("nvidia", "cuda"),
    ],
    ids=["amd_rocm", "nvidia_cuda"],
)
def test_defect5_r4_missing_torch_orphan_dist_info_four_way_consistent_low_and_medium_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    expected_gpu_be: str,
) -> None:
    import builtins
    import sys

    from openvts_live import cli as cli_mod
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    reports = _make_hw_reports()
    host_rep = reports[host_kind]
    monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(host_rep))
    monkeypatch.setattr(
        hardware,
        "compute_hardware_fingerprint",
        lambda _r=None: host_rep["hardware_fingerprint"],
    )

    install_root = tmp_path / f"NakaLive_r4_missing_{host_kind}"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    pydeps_dir = rt_dir / "gpt_sovits_v2proplus" / "pydeps"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    pydeps_dir.mkdir(parents=True, exist_ok=True)
    site_packages.mkdir(parents=True, exist_ok=True)
    private_py = py_dir / "python.exe"
    private_py.write_bytes(b"MZ")

    # Other GPT-SoVITS deps exist in site-packages; ONLY torch is missing (with orphan GPU dist-info in pydeps).
    for pkg_name, pkg_ver in (
        ("numpy", "1.26.4"),
        ("soundfile", "0.13.1"),
        ("transformers", "4.49.0"),
    ):
        pkg_dir = site_packages / pkg_name
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "__init__.py").write_text(f"__version__ = '{pkg_ver}'\n", encoding="utf-8")
    _write_orphan_torch_dist_info(pydeps_dir, kind=expected_gpu_be)
    _write_fake_torch_wheel(site_packages, kind="none")

    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "pydeps_dir": str(pydeps_dir),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": False},
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )
    monkeypatch.setattr(
        cli_mod,
        "_probe_audio_and_tts",
        lambda *_a, **_k: (
            {"output_devices": 1, "input_devices": 1},
            {"ready": True, "status": "ok", "gpt_sovits_ready": True, "gpt_sovits_status": "ok"},
        ),
    )

    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="auto",
    )
    cfg_low = cfg_med.model_copy(update={"tts_tier": "low"})
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=cfg_med,
    )
    repo = AssetRepository(base_dir=data_dir)

    # 1. Fast check (deep=False, zero import torch): low & medium BOTH missing, ready_tiers=[].
    real_import = builtins.__import__

    def _forbid_torch_import(name: str, *a: Any, **kw: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("deep=False fast check must NEVER import torch")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _forbid_torch_import)
    try:
        fast_med = voice_env_guard.check_voice_environment(
            data_dir,
            active_tier="medium",
            install_root=install_root,
            audio_config=cfg_med,
            deep=False,
        )
        fast_low = voice_env_guard.check_voice_environment(
            data_dir,
            active_tier="low",
            install_root=install_root,
            audio_config=cfg_low,
            deep=False,
        )
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)

    for rep in (fast_med, fast_low):
        assert rep["manifest"]["valid"] is True
        assert rep["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
        assert rep["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
        assert rep["ready_tiers"] == []
        assert rep["overall_status"] == voice_env_guard.STATUS_MISSING

    # 2. Install dialog (VoiceEngineInstallWorker): low & medium BOTH missing / ready=False.
    for tier_name, ac in (("medium", cfg_med), ("low", cfg_low)):
        dlg_worker = VoiceEngineInstallWorker(
            runtime_dir=str(rt_dir),
            python_exe=str(private_py),
            cancel_event=threading.Event(),
            tier=tier_name,
            data_root=str(data_dir),
            audio_config=ac,
        )
        attached = dlg_worker._attach_guard_summary({"ready": True})
        assert attached["ready"] is False
        assert attached["guard"]["status"] == voice_env_guard.STATUS_MISSING
        assert attached["guard"]["backend"] == "none"

    # 3. Doctor (deep=True, only torch missing while numpy/soundfile/transformers importable):
    #    low & medium BOTH missing, ready_tiers=[], tts.ready=False.
    monkeypatch.setattr(
        voice_env_guard,
        "probe_python_runtime",
        lambda *_a, **_k: {
            "ok": False,
            "modules": {
                "numpy": "1.26.4",
                "soundfile": "0.13.1",
                "transformers": "4.49.0",
            },
            "module_files": {},
            "module_paths": {},
            "origin_errors": {},
            "errors": {"torch": "ModuleNotFoundError: No module named 'torch'"},
            "providers": [],
            "torch_gpu": {},
            "returncode": 1,
            "sys_executable": str(private_py),
        },
    )
    for ac in (cfg_med, cfg_low):
        repo.save_config(AppConfig(data_dir=str(data_dir), audio=ac))
        doc = cli_mod.run_doctor(skip_vts=True, data_dir=data_dir)
        assert doc["voice_environment"]["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
        assert doc["voice_environment"]["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
        assert doc["voice_environment"]["ready_tiers"] == []
        assert doc["tts"]["ready"] is False
        assert doc["tts"]["effective_gate_ready"] is False

    # 4. Worker probe with ONLY torch isolated/missing: probe_passed=False AND used_cpu_fallback=True.
    saved_torch_mods = {
        k: v for k, v in sys.modules.items() if k == "torch" or k.startswith("torch.")
    }
    for k in list(saved_torch_mods):
        sys.modules.pop(k, None)

    def _missing_torch_import(name: str, *a: Any, **kw: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _missing_torch_import)
    try:
        worker_missing = probe_gpt_sovits_gpu_device(
            requested_device="gpu",
            requested_backend="auto",
            torch_module=None,
        )
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)
        sys.modules.update(saved_torch_mods)

    assert worker_missing["probe_passed"] is False
    assert worker_missing["used_cpu_fallback"] is True
    assert worker_missing["actual_backend"] == "cpu"


# ---------------------------------------------------------------------------
# Stage 6 Round 4: Cross-ABI extension (e.g. torch.cp310-win_amd64.pyd on 3.11)
# ---------------------------------------------------------------------------


def test_defect5_r5_has_importable_torch_module_follows_exact_cpython_abi_suffixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import importlib.machinery
    import sys

    real_import = builtins.__import__

    def _forbid_torch_import(name: str, *a: Any, **kw: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("_has_importable_torch_module must NEVER import torch")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _forbid_torch_import)

    # 1. Valid regular package (torch/__init__.py) -> True
    d_pkg = tmp_path / "pkg"
    (d_pkg / "torch").mkdir(parents=True)
    (d_pkg / "torch" / "__init__.py").write_text("__version__ = '2.6.0'\n", encoding="utf-8")
    assert voice_env_guard._has_importable_torch_module(d_pkg) is True

    # 2. Valid single-file module (torch.py) -> True
    d_py = tmp_path / "pyfile"
    d_py.mkdir()
    (d_py / "torch.py").write_text("__version__ = '2.6.0'\n", encoding="utf-8")
    assert voice_env_guard._has_importable_torch_module(d_py) is True

    # 3. Every exact CPython EXTENSION_SUFFIXES entry -> True
    for idx, suffix in enumerate(importlib.machinery.EXTENSION_SUFFIXES):
        d_ext = tmp_path / f"valid_ext_{idx}"
        d_ext.mkdir()
        (d_ext / f"torch{suffix}").write_bytes(b"")
        assert voice_env_guard._has_importable_torch_module(d_ext) is True

    # 4. Cross-platform extension (torch.so on Windows / torch.pyd on POSIX) -> False
    d_wrong_plat = tmp_path / "wrong_plat"
    d_wrong_plat.mkdir()
    wrong_plat_name = "torch.so" if os.name == "nt" else "torch.pyd"
    (d_wrong_plat / wrong_plat_name).write_bytes(b"")
    assert voice_env_guard._has_importable_torch_module(d_wrong_plat) is False

    # 5. Cross-ABI extension (e.g. torch.cp310-win_amd64.pyd on CPython 3.11) -> False
    d_wrong_abi = tmp_path / "wrong_abi"
    d_wrong_abi.mkdir()
    other_minor = 11 if sys.version_info.minor == 10 else 10
    if os.name == "nt":
        wrong_abi_name = f"torch.cp{sys.version_info.major}{other_minor}-win_amd64.pyd"
    else:
        wrong_abi_name = (
            f"torch.cpython-{sys.version_info.major}{other_minor}-x86_64-linux-gnu.so"
        )
    (d_wrong_abi / wrong_abi_name).write_bytes(b"")
    assert voice_env_guard._has_importable_torch_module(d_wrong_abi) is False


@pytest.mark.parametrize(
    ("host_kind", "expected_gpu_be"),
    [
        ("amd", "rocm"),
        ("nvidia", "cuda"),
    ],
    ids=["amd_rocm", "nvidia_cuda"],
)
def test_defect5_r5_cross_abi_pyd_ignored_and_never_fakes_gpu_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    expected_gpu_be: str,
) -> None:
    import builtins
    import sys

    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    reports = _make_hw_reports()
    host_rep = reports[host_kind]
    monkeypatch.setattr(hardware, "probe_hardware", lambda *_a, **_k: dict(host_rep))
    monkeypatch.setattr(
        hardware,
        "compute_hardware_fingerprint",
        lambda _r=None: host_rep["hardware_fingerprint"],
    )

    install_root = tmp_path / f"NakaLive_r5_abi_{host_kind}"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    pydeps_dir = rt_dir / "gpt_sovits_v2proplus" / "pydeps"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    pydeps_dir.mkdir(parents=True, exist_ok=True)
    site_packages.mkdir(parents=True, exist_ok=True)
    private_py = py_dir / "python.exe"
    private_py.write_bytes(b"MZ")

    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(private_py),
            "relative_base": "install_root",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": str(private_py),
            "pydeps_dir": str(pydeps_dir),
            "reason_zh": "ok",
        },
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": False},
    )
    monkeypatch.setattr(
        voice_env_guard,
        "_safe_call_indextts25_status",
        lambda _rt, audio_config=None: {"ready": False},
    )

    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(rt_dir),
        tts_gpt_sovits_gpu_backend="auto",
    )
    cfg_low = cfg_med.model_copy(update={"tts_tier": "low"})
    voice_env_guard.write_voice_dependency_manifest(
        data_dir,
        install_root=install_root,
        audio_config=cfg_med,
    )

    def _run_fast_check_no_torch_import(ac: AudioConfig) -> dict[str, Any]:
        real_import = builtins.__import__

        def _guard_import(name: str, *a: Any, **kw: Any) -> Any:
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("deep=False fast check must NEVER import torch")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", _guard_import)
        try:
            return voice_env_guard.check_voice_environment(
                data_dir,
                active_tier=ac.tts_tier,
                install_root=install_root,
                audio_config=ac,
                deep=False,
            )
        finally:
            monkeypatch.setattr(builtins, "__import__", real_import)

    dlg_worker_med = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="medium",
        data_root=str(data_dir),
        audio_config=cfg_med,
    )
    dlg_worker_low = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe=str(private_py),
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        audio_config=cfg_low,
    )

    other_minor = 11 if sys.version_info.minor == 10 else 10
    if os.name == "nt":
        cross_abi_ext_name = f"torch.cp{sys.version_info.major}{other_minor}-win_amd64.pyd"
    else:
        cross_abi_ext_name = (
            f"torch.cpython-{sys.version_info.major}{other_minor}-x86_64-linux-gnu.so"
        )

    # --- A. Cross-ABI extension (e.g. torch.cp310-win_amd64.pyd on 3.11) + orphan GPU dist-info
    #        in pydeps, real CPU-only torch in Lib/site-packages -> medium rejected, low ready ---
    _write_orphan_torch_dist_info(pydeps_dir, kind=expected_gpu_be)
    cross_abi_ext_path = pydeps_dir / cross_abi_ext_name
    cross_abi_ext_path.write_bytes(b"")
    _write_fake_torch_wheel(site_packages, kind="cpu")

    fast_cpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_cpu["manifest"]["valid"] is True
    assert fast_cpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_cpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert fast_cpu["tiers"]["medium"]["backend"] == "cpu"
    assert fast_cpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "cpu_only"
    assert fast_cpu["ready_tiers"] == ["low"]
    assert "medium" not in fast_cpu["ready_tiers"]

    attached_cpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_cpu_med["ready"] is False
    assert attached_cpu_med["guard"]["status"] == voice_env_guard.STATUS_DEGRADED
    assert attached_cpu_med["guard"]["backend"] == "cpu"
    attached_cpu_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_cpu_low["ready"] is True
    assert attached_cpu_low["guard"]["status"] == voice_env_guard.STATUS_PASS

    # --- B. Same cross-ABI extension + orphan GPU dist-info in pydeps, NO torch in site-packages ---
    _write_fake_torch_wheel(site_packages, kind="none")
    fast_missing = _run_fast_check_no_torch_import(cfg_med)
    assert fast_missing["manifest"]["valid"] is True
    assert fast_missing["tiers"]["low"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["status"] == voice_env_guard.STATUS_MISSING
    assert fast_missing["tiers"]["medium"]["backend"] == "none"
    assert fast_missing["tiers"]["medium"]["detail"]["gpu_backend_status"] == "missing"
    assert fast_missing["ready_tiers"] == []
    assert fast_missing["overall_status"] == voice_env_guard.STATUS_MISSING

    attached_missing_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_missing_med["ready"] is False
    assert attached_missing_med["guard"]["status"] == voice_env_guard.STATUS_MISSING
    assert attached_missing_med["guard"]["backend"] == "none"
    attached_missing_low = dlg_worker_low._attach_guard_summary({"ready": True})
    assert attached_missing_low["ready"] is False
    assert attached_missing_low["guard"]["status"] == voice_env_guard.STATUS_MISSING
    assert attached_missing_low["guard"]["backend"] == "none"

    # --- C. Positive control: valid matching GPU torch wheel in pydeps passes fast check & dialog ---
    if cross_abi_ext_path.exists():
        cross_abi_ext_path.unlink()
    _write_fake_torch_wheel(pydeps_dir, kind=expected_gpu_be)
    fast_gpu = _run_fast_check_no_torch_import(cfg_med)
    assert fast_gpu["tiers"]["low"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["status"] == voice_env_guard.STATUS_PASS
    assert fast_gpu["tiers"]["medium"]["backend"] == expected_gpu_be
    assert fast_gpu["tiers"]["medium"]["detail"]["gpu_backend_status"] == "verified_static"
    assert "low" in fast_gpu["ready_tiers"]
    assert "medium" in fast_gpu["ready_tiers"]
    attached_gpu_med = dlg_worker_med._attach_guard_summary({"ready": True})
    assert attached_gpu_med["ready"] is True
    assert attached_gpu_med["guard"]["status"] == voice_env_guard.STATUS_PASS
    assert attached_gpu_med["guard"]["backend"] == expected_gpu_be
