"""Resident, zero-port, binary anonymous-pipe worker for GPT-SoVITS v2ProPlus.

Runs in an isolated Python subprocess communicating strictly over stdin/stdout
length-prefixed binary frames (``openvts_live.tts.native_ipc``):
- ZERO HTTP, ZERO sockets, ZERO listening ports, ZERO outbound network.
- Enforces forbidden-module guard (blocks ``g2pw``, ``fast_langdetect``,
  ``langsegmenter``, ``cnhubert``) and SHA-256 verification of all 4 pinned
  v2ProPlus weights prior to ``torch.load``.
- Supports normalized multi-track ``ge_mix`` extraction/blending (zero-weight
  exclusion without disk reads, all-zero rejection, float64 weighted sum ->
  float32), true intra-sentence streaming (``chunk_length=16, overlap_length=2``
  + SOLA Hann crossfade), 3-point cooperative cancellation, and truthful GPU
  operator probing with explicit CPU FP32 fallback reporting.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import queue
import random
import socket
import sys
import threading
import time
import types
from collections import OrderedDict
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.gpt_sovits_assets import (
    PINNED_V2PROPLUS_WEIGHTS,
    sha256_file,
    verify_gpt_sovits_weights,
)
from openvts_live.storage.voice_vectors import (
    parse_and_validate_gpt_sovits_ge_npz,
    serialize_gpt_sovits_ge_npz,
)
from openvts_live.tts.gpt_sovits_frontend import (
    GptSovitsTextFrontend,
    assert_no_forbidden_modules_loaded,
    install_forbidden_module_guard,
    load_chinese2_no_g2pw,
)
from openvts_live.tts.native_ipc import (
    is_valid_speakable_text,
    read_ipc_frame,
    write_ipc_frame,
)

DEFAULT_CHUNK_LENGTH = 16
DEFAULT_OVERLAP_LENGTH = 2
DEFAULT_SOLA_SEARCH_LEN = 320
DEFAULT_SEED = 42
DEFAULT_SEMANTIC_HISTORY_WINDOW = 40
_WEIGHT_VERIFY_CACHE_NAME = ".weights_verified_cache.json"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def _is_gsv_force_fp32() -> bool:
    for key in ("OPENVTS_GSV_FORCE_FP32", "OPENVTS_GPT_SOVITS_FORCE_FP32"):
        if str(os.environ.get(key) or "").strip().lower() in _TRUTHY_ENV:
            return True
    return False


def _is_bad_audio_output(wav: np.ndarray, *, check_silence: bool = True) -> tuple[bool, str]:
    """Detect NaN/Inf or abnormal all-silence output (for FP16 -> FP32 safety fallback)."""
    if wav.size == 0:
        return False, ""
    if not np.all(np.isfinite(wav)):
        return True, "nan_or_inf"
    if check_silence and wav.size >= 1600 and float(np.max(np.abs(wav))) < 1e-5:
        return True, "abnormal_silence"
    return False, ""


def _verify_weights_with_fast_cache(
    weights_dir: Path,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Verify pinned v2ProPlus weights with a portable relative-path (size, mtime_ns) fast cache."""
    force_full = str(os.environ.get("OPENVTS_GSV_FORCE_FULL_SHA256") or "").strip().lower() in _TRUTHY_ENV
    cache_path = weights_dir / _WEIGHT_VERIFY_CACHE_NAME

    if verify_sha256 and not force_full and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            entries = cached.get("files") if isinstance(cached, dict) else None
            if isinstance(entries, dict):
                digests: dict[str, str] = {}
                all_match = True
                for rel_path, (exp_size, exp_sha) in PINNED_V2PROPLUS_WEIGHTS.items():
                    fp = weights_dir / rel_path
                    if not fp.is_file():
                        all_match = False
                        break
                    st = fp.stat()
                    rec = entries.get(rel_path)
                    if (
                        not isinstance(rec, dict)
                        or int(st.st_size) != int(exp_size)
                        or int(rec.get("size", -1)) != int(st.st_size)
                        or int(rec.get("mtime_ns", -1)) != int(st.st_mtime_ns)
                        or str(rec.get("sha256", "")).lower() != str(exp_sha).lower()
                    ):
                        all_match = False
                        break
                    digests[rel_path] = str(exp_sha).lower()
                if all_match:
                    fast_report = verify_gpt_sovits_weights(weights_dir, verify_sha256=False)
                    if fast_report.get("ok"):
                        fast_report["digests"] = digests
                        fast_report["fast_cache_hit"] = True
                        return fast_report
        except Exception:
            pass

    report = verify_gpt_sovits_weights(weights_dir, verify_sha256=verify_sha256)
    if report.get("ok") and verify_sha256:
        # Persist strictly relative paths + (size, mtime_ns, sha256) for portable installs.
        files_meta: dict[str, dict[str, Any]] = {}
        for rel_path, (_exp_size, exp_sha) in PINNED_V2PROPLUS_WEIGHTS.items():
            fp = weights_dir / rel_path
            if fp.is_file():
                with contextlib.suppress(OSError):
                    st = fp.stat()
                    files_meta[rel_path] = {
                        "size": int(st.st_size),
                        "mtime_ns": int(st.st_mtime_ns),
                        "sha256": str((report.get("digests") or {}).get(rel_path) or exp_sha).lower(),
                    }
        with contextlib.suppress(OSError):
            tmp_path = cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps({"schema": 1, "files": files_meta}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(cache_path)
    return report


def validate_and_normalize_weights(weights: Sequence[float]) -> tuple[list[int], list[float]]:
    """Validate finite non-negative weights, drop zeros, reject all-zero, normalize in float64."""
    if not weights:
        raise ValueError("empty weights")
    active_idx: list[int] = []
    active_w: list[float] = []
    for i, w in enumerate(weights):
        val = float(w)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"invalid weight[{i}]={w!r}")
        if val > 0.0:
            active_idx.append(i)
            active_w.append(val)
    if not active_idx:
        raise ValueError("all weights are zero")
    total = math.fsum(active_w)
    return active_idx, [w / total for w in active_w]


def blend_ge_arrays(
    tracks: Sequence[Any],
    weights: Sequence[float],
    *,
    extract_fn: Callable[[Any], np.ndarray],
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Extract and blend multi-track ``ge`` tensors with strict mathematical invariants.

    - Zero-weight tracks are excluded BEFORE calling ``extract_fn`` (never read).
    - All-zero or negative/non-finite weights raise ``ValueError``.
    - A single active track returns its ``float32`` tensor bit-identically.
    - Multiple active tracks are normalized and accumulated in ``float64`` (sorted
      by canonical track key / deterministic pairwise addition when equal-weight or
      commutative) then cast to ``float32``.
    - Multi-file tracks (a sequence of paths) are first equal-weight averaged in
      ``float64`` to form the track-level ``ge_track``.
    """
    if len(tracks) != len(weights):
        raise ValueError(
            f"tracks length ({len(tracks)}) != weights length ({len(weights)})"
        )
    active_pos, norm_w = validate_and_normalize_weights(weights)
    extracted_by_pos: dict[int, np.ndarray] = {}

    def _extract_track(item: Any) -> np.ndarray:
        if isinstance(item, (list, tuple)):
            if not item:
                raise ValueError("track contains no audio files")
            if len(item) == 1:
                return np.asarray(extract_fn(item[0]), dtype=np.float64)
            parts = [np.asarray(extract_fn(p), dtype=np.float64) for p in item]
            acc_t = np.zeros_like(parts[0], dtype=np.float64)
            inv_n = 1.0 / float(len(parts))
            for part in parts:
                acc_t += inv_n * part
            return acc_t
        return np.asarray(extract_fn(item), dtype=np.float64)

    if len(active_pos) == 1:
        pos0 = active_pos[0]
        g0 = _extract_track(tracks[pos0])
        g0_f32 = np.ascontiguousarray(g0, dtype=np.float32)
        extracted_by_pos[pos0] = g0_f32
        return g0_f32, extracted_by_pos

    # Extract each active track once; sort terms by (weight, flat hash) for
    # order-independent float64 accumulation so A:B=1:2 == B:A=2:1 bit-identically.
    weighted_terms: list[tuple[float, bytes, np.ndarray]] = []
    for pos, alpha in zip(active_pos, norm_w, strict=True):
        g64 = _extract_track(tracks[pos])
        g32 = np.ascontiguousarray(g64, dtype=np.float32)
        extracted_by_pos[pos] = g32
        term = alpha * g64
        digest = hashlib.sha256(np.ascontiguousarray(g64).tobytes()).digest()
        weighted_terms.append((alpha, digest, term))

    weighted_terms.sort(key=lambda item: (item[0], item[1]))
    acc = np.zeros_like(weighted_terms[0][2], dtype=np.float64)
    for _alpha, _digest, term in weighted_terms:
        acc += term
    return np.ascontiguousarray(acc, dtype=np.float32), extracted_by_pos


def _install_offline_socket_guard() -> None:
    """Hard-block all outbound socket.connect calls inside the inference worker."""

    def _blocked_connect(self: Any, address: Any) -> Any:
        _ = self
        raise RuntimeError(f"离线推理 worker 禁止网络访问：{address!r}")

    socket.socket.connect = _blocked_connect  # type: ignore[method-assign]


def _install_lean_import_shims(code_dir: Path, pydeps_dir: Path | None) -> None:
    """Configure ``sys.path`` and minimal side-module shims for lean GPT-SoVITS."""
    install_forbidden_module_guard()
    gsv_pkg = code_dir / "GPT_SoVITS"
    add_paths: list[str] = []
    if pydeps_dir is not None and pydeps_dir.is_dir():
        add_paths.append(str(pydeps_dir.resolve()))
    add_paths.extend(
        [
            str(code_dir.resolve()),
            str(gsv_pkg.resolve()),
            str((gsv_pkg / "eres2net").resolve()),
        ]
    )
    for p in reversed(add_paths):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Alias jieba -> jieba_fast so we avoid requiring compiled jieba_fast wheel.
    with contextlib.suppress(Exception):
        import jieba  # type: ignore[import-not-found]
        import jieba.posseg  # type: ignore[import-not-found]

        sys.modules.setdefault("jieba_fast", jieba)
        sys.modules.setdefault("jieba_fast.posseg", jieba.posseg)

    # Minimal stubs for unused WebUI i18n and v3/v4/v5 DiT imports in module/models.py.
    if "tools.i18n.i18n" not in sys.modules:
        i18n_mod = types.ModuleType("tools.i18n.i18n")

        class _PassthroughI18n:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _ = args, kwargs

            def __call__(self, value: str) -> str:
                return value

        i18n_mod.I18nAuto = _PassthroughI18n  # type: ignore[attr-defined]
        i18n_mod.scan_language_list = lambda: ["zh_CN"]  # type: ignore[attr-defined]
        tools_pkg = types.ModuleType("tools")
        tools_i18n = types.ModuleType("tools.i18n")
        tools_my_utils = types.ModuleType("tools.my_utils")
        tools_my_utils.load_audio = lambda *a, **kw: None  # type: ignore[attr-defined]
        sys.modules.setdefault("tools", tools_pkg)
        sys.modules.setdefault("tools.i18n", tools_i18n)
        sys.modules["tools.i18n.i18n"] = i18n_mod
        sys.modules.setdefault("tools.my_utils", tools_my_utils)

    if "f5_tts.model" not in sys.modules:
        f5_pkg = types.ModuleType("f5_tts")
        f5_model = types.ModuleType("f5_tts.model")
        f5_model.DiT = object  # type: ignore[attr-defined]
        sys.modules.setdefault("f5_tts", f5_pkg)
        sys.modules["f5_tts.model"] = f5_model


def configure_rocm_sdpa_if_needed(
    torch_mod: Any,
    device_obj: Any = None,
    *,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Select ``SDPBackend.MATH`` strictly on Windows AMD ROCm ``gfx1201`` (R9700).

    Verified on ``torch==2.11.0+rocm10.0.0`` + R9700 ``gfx1201`` Windows driver
    ``32.0.31036.5004``: default Flash/Efficient SDPA kernels raise
    ``hipErrorInvalidValue``, whereas ``MATH`` passes all FP32/FP16/BF16 causal
    and non-causal attention tests. Never mutates CPU, NVIDIA CUDA, Linux, or
    other AMD GPU architectures.
    """
    plat = str(platform_name or sys.platform).strip().lower()
    hip_ver = getattr(getattr(torch_mod, "version", None), "hip", None)
    dev_str = str(device_obj or "").strip().lower()
    if plat != "win32" or not hip_ver or dev_str.startswith("cpu"):
        return {"applied": False, "sdpa_backend": "default", "gpu_arch": ""}

    gpu_arch = ""
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and callable(getattr(cuda_mod, "get_device_properties", None)):
        dev_idx = 0
        if ":" in dev_str:
            with contextlib.suppress(ValueError):
                dev_idx = int(dev_str.split(":", 1)[1])
        with contextlib.suppress(Exception):
            props = cuda_mod.get_device_properties(dev_idx)
            gpu_arch = str(getattr(props, "gcnArchName", "") or "").strip()

    if not gpu_arch.lower().startswith("gfx1201"):
        return {"applied": False, "sdpa_backend": "default", "gpu_arch": gpu_arch}

    backends_cuda = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    if backends_cuda is not None:
        for fn_name, enabled in (
            ("enable_flash_sdp", False),
            ("enable_mem_efficient_sdp", False),
            ("enable_cudnn_sdp", False),
            ("enable_math_sdp", True),
        ):
            fn = getattr(backends_cuda, fn_name, None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    fn(enabled)
    return {"applied": True, "sdpa_backend": "math", "gpu_arch": gpu_arch}


def probe_gpt_sovits_gpu_device(
    requested_device: str = "cpu",
    requested_backend: str = "auto",
    *,
    torch_module: Any | None = None,
    directml_module: Any | None = None,
    force_fp32: bool | None = None,
) -> dict[str, Any]:
    """Run a real operator micro-probe (Conv1d + ConvTranspose1d + Linear + SDPA).

    Never claims GPU readiness solely from ``torch.cuda.is_available()`` or DXGI
    enumeration. Returns an explicit audit dictionary; on NVIDIA CUDA and AMD
    ROCm/HIP, probes FP16 first (unless ``force_fp32`` / ``OPENVTS_GSV_FORCE_FP32=1``)
    and falls back cleanly to GPU FP32 if FP16 fails. On any failure or CPU-only
    request, returns ``actual_backend="cpu"``, ``actual_device="cpu"``,
    ``precision="fp32"`` (CPU FP16 is strictly forbidden).
    """
    req_dev = str(requested_device or "cpu").strip().lower()
    req_be = str(requested_backend or "auto").strip().lower()
    eff_force_fp32 = _is_gsv_force_fp32() if force_fp32 is None else bool(force_fp32)

    if req_dev == "cpu" or req_be == "cpu":
        return {
            "requested_device": req_dev,
            "requested_backend": req_be,
            "actual_backend": "cpu",
            "actual_device": "cpu",
            "actual_device_name": "CPU",
            "precision": "fp32",
            "fp16_probe_passed": False,
            "fp16_fallback_reason": "",
            "used_cpu_fallback": False,
            "fallback_reason": "",
            "probe_passed": True,
            "cpu_mixed_ops_detected": False,
        }

    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as _torch

            torch_mod = _torch
        except Exception as exc:
            return {
                "requested_device": req_dev,
                "requested_backend": req_be,
                "actual_backend": "cpu",
                "actual_device": "cpu",
                "actual_device_name": "CPU",
                "precision": "fp32",
                "used_cpu_fallback": True,
                "fallback_reason": f"未安装 PyTorch（{exc}）",
                "probe_passed": False,
                "cpu_mixed_ops_detected": False,
            }

    def _run_op_probe(
        dev_obj: Any, dtype_obj: Any, *, use_math_sdpa: bool = False
    ) -> tuple[bool, str]:
        try:
            with torch_mod.no_grad():
                x = torch_mod.randn((1, 16, 32), device=dev_obj, dtype=dtype_obj)
                conv = torch_mod.nn.Conv1d(16, 16, kernel_size=3, padding=1).to(
                    device=dev_obj, dtype=dtype_obj
                )
                deconv = torch_mod.nn.ConvTranspose1d(16, 16, kernel_size=4, stride=2, padding=1).to(
                    device=dev_obj, dtype=dtype_obj
                )
                lin = torch_mod.nn.Linear(16, 16).to(device=dev_obj, dtype=dtype_obj)
                y = deconv(conv(x))
                q = lin(y.transpose(1, 2))
                sdpa = getattr(torch_mod.nn.functional, "scaled_dot_product_attention", None)
                if callable(sdpa):
                    q4 = q.view(1, 4, 16, 16)
                    sdpa_ctx: Any = contextlib.nullcontext()
                    if use_math_sdpa:
                        att_mod = getattr(getattr(torch_mod, "nn", None), "attention", None)
                        sdpa_kernel = getattr(att_mod, "sdpa_kernel", None)
                        sdp_backend = getattr(att_mod, "SDPBackend", None)
                        if callable(sdpa_kernel) and sdp_backend is not None and hasattr(sdp_backend, "MATH"):
                            sdpa_ctx = sdpa_kernel([sdp_backend.MATH])
                    with sdpa_ctx:
                        out_nc = sdpa(q4, q4, q4, is_causal=False)
                        out = sdpa(q4, q4, q4, is_causal=True)
                    if not bool(torch_mod.isfinite(out_nc).all().item()):
                        return False, "SDPA(non-causal) 探针输出含 NaN/Inf"
                else:
                    out = torch_mod.matmul(q, q.transpose(-1, -2))
                if str(getattr(out, "device", "cpu")).startswith("cpu"):
                    return False, "算子输出落在 CPU 而非目标 GPU 设备"
                if not bool(torch_mod.isfinite(out).all().item()):
                    return False, "算子探针输出含 NaN/Inf"
            return True, ""
        except Exception as exc:
            return False, f"GPU 算子探针失败：{type(exc).__name__}: {exc}"

    candidates: list[tuple[str, Any, str]] = []
    errors: list[str] = []

    hip_ver = getattr(getattr(torch_mod, "version", None), "hip", None)
    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_ok = bool(cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available())

    if req_be in ("auto", "rocm") and hip_ver and cuda_ok:
        dev_name = "AMD ROCm GPU"
        with contextlib.suppress(Exception):
            dev_name = str(cuda_mod.get_device_name(0))
        candidates.append(("rocm", torch_mod.device("cuda:0"), dev_name))
    elif req_be == "rocm":
        errors.append("PyTorch ROCm/HIP 不可用（torch.version.hip 为空或无可用设备）")

    if req_be in ("auto", "cuda") and not hip_ver and cuda_ok:
        dev_name = "NVIDIA CUDA GPU"
        with contextlib.suppress(Exception):
            dev_name = str(cuda_mod.get_device_name(0))
        candidates.append(("cuda", torch_mod.device("cuda:0"), dev_name))
    elif req_be == "cuda":
        errors.append("NVIDIA CUDA 不可用")

    if req_be in ("auto", "directml"):
        dml_mod = directml_module
        if dml_mod is None:
            with contextlib.suppress(Exception):
                import torch_directml as _dml  # type: ignore[import-not-found]

                dml_mod = _dml
        if dml_mod is not None and callable(getattr(dml_mod, "is_available", None)) and dml_mod.is_available():
            dev_name = "DirectML GPU"
            with contextlib.suppress(Exception):
                dev_name = str(dml_mod.device_name(0))
            candidates.append(("directml", dml_mod.device(0), dev_name))
        elif req_be == "directml":
            errors.append("torch-directml 未安装或无可用设备")

    for backend_name, dev_obj, dev_name in candidates:
        if backend_name == "rocm":
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
            sdpa_cfg = configure_rocm_sdpa_if_needed(torch_mod, dev_obj)
        else:
            sdpa_cfg = {"applied": False, "sdpa_backend": "default", "gpu_arch": ""}

        use_math_sdpa = bool(sdpa_cfg["applied"])
        fp16_dtype = getattr(torch_mod, "float16", None)
        fp16_err = ""
        if backend_name in ("cuda", "rocm") and not eff_force_fp32 and fp16_dtype is not None:
            fp16_ok, fp16_err = _run_op_probe(
                dev_obj, fp16_dtype, use_math_sdpa=use_math_sdpa
            )
            if fp16_ok:
                return {
                    "requested_device": req_dev,
                    "requested_backend": req_be,
                    "actual_backend": backend_name,
                    "actual_device": str(dev_obj),
                    "actual_device_name": dev_name,
                    "gpu_arch": str(sdpa_cfg.get("gpu_arch") or ""),
                    "sdpa_backend": str(sdpa_cfg.get("sdpa_backend") or "default"),
                    "precision": "fp16",
                    "fp16_probe_passed": True,
                    "fp16_fallback_reason": "",
                    "used_cpu_fallback": False,
                    "fallback_reason": "",
                    "probe_passed": True,
                    "cpu_mixed_ops_detected": False,
                }

        ok, err = _run_op_probe(
            dev_obj, torch_mod.float32, use_math_sdpa=use_math_sdpa
        )
        if ok:
            fp16_reason = "forced_fp32" if eff_force_fp32 else fp16_err
            return {
                "requested_device": req_dev,
                "requested_backend": req_be,
                "actual_backend": backend_name,
                "actual_device": str(dev_obj),
                "actual_device_name": dev_name,
                "gpu_arch": str(sdpa_cfg.get("gpu_arch") or ""),
                "sdpa_backend": str(sdpa_cfg.get("sdpa_backend") or "default"),
                "precision": "fp32",
                "fp16_probe_passed": False,
                "fp16_fallback_reason": fp16_reason,
                "used_cpu_fallback": False,
                "fallback_reason": "",
                "probe_passed": True,
                "cpu_mixed_ops_detected": False,
            }
        errors.append(f"{backend_name}({dev_name}): {err}")

    reason = "；".join(errors) if errors else "未检测到通过算子探针的 PyTorch GPU 后端"
    return {
        "requested_device": req_dev,
        "requested_backend": req_be,
        "actual_backend": "cpu",
        "actual_device": "cpu",
        "actual_device_name": "CPU",
        "precision": "fp32",
        "fp16_probe_passed": False,
        "fp16_fallback_reason": "",
        "used_cpu_fallback": True,
        "fallback_reason": reason,
        "probe_passed": False,
        "cpu_mixed_ops_detected": False,
    }


def _safe_torch_load(torch_mod: Any, path: Path, *, fix_gsv_header: bool = False) -> tuple[Any, str]:
    raw: Any = path
    if fix_gsv_header:
        with path.open("rb") as handle:
            head = handle.read(2)
            if head != b"PK":
                buf = BytesIO(b"PK" + handle.read())
                buf.seek(0)
                raw = buf
    try:
        obj = torch_mod.load(raw, map_location="cpu", weights_only=True)
        return obj, "weights_only=True"
    except Exception as exc:
        if isinstance(raw, BytesIO):
            raw.seek(0)
        obj = torch_mod.load(raw, map_location="cpu", weights_only=False)
        return obj, f"weights_only=False ({type(exc).__name__})"


def _set_seed(torch_mod: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
        with contextlib.suppress(Exception):
            cuda_mod.manual_seed_all(seed)


class GptSovitsFp32DowngradeFailedError(RuntimeError):
    """Raised when FP16->FP32 model conversion fails midway (e.g., GPU OOM).

    Half-converted models are immediately unloaded and the worker is marked
    corrupted so it can never be reused as a healthy FP32 worker.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        cause_error: str,
        precision: str = "fp16",
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.cause_error = str(cause_error)
        self.precision = str(precision or "fp16")


class GptSovitsWorkerCorruptedError(RuntimeError):
    """Raised when a request targets a worker invalidated by a failed FP32 downgrade."""


class GptSovitsFp16StreamAbortedError(RuntimeError):
    """Raised when FP16 streaming encounters a corrupt chunk or error after chunk 1 was emitted.

    When downgrade succeeds, models have been safely converted to FP32 for
    subsequent requests; when downgrade fails midway, ``fallback_failed=True``
    and the corrupted worker has been unloaded so it cannot be reused.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        fallback_reason: str,
        chunk_count: int,
        precision: str = "fp32",
        fallback_failed: bool = False,
        fallback_error: str = "",
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.fallback_reason = str(fallback_reason)
        self.chunk_count = int(chunk_count)
        self.precision = str(precision or "fp32")
        self.fallback_failed = bool(fallback_failed)
        self.fallback_error = str(fallback_error or "")


class GptSovitsWorkerHolder:
    """In-worker runtime holding verified v2ProPlus models, ge cache, and streaming synthesis."""

    def __init__(
        self,
        *,
        weights_dir: Path,
        code_dir: Path,
        pydeps_dir: Path | None = None,
        requested_device: str = "cpu",
        requested_backend: str = "auto",
        allow_cpu_fallback: bool = True,
        threads: int = 0,
        verify_sha256: bool = True,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.code_dir = Path(code_dir)
        self.pydeps_dir = Path(pydeps_dir) if pydeps_dir is not None else None
        self.requested_device = str(requested_device or "cpu").strip().lower()
        self.requested_backend = str(requested_backend or "auto").strip().lower()
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.threads = max(0, int(threads))
        self.verify_sha256 = bool(verify_sha256)

        self.torch: Any = None
        self.torchaudio: Any = None
        self.device_obj: Any = "cpu"
        self._sv_device: Any = "cpu"
        self.model_dtype: Any = None
        self.precision: str = "fp32"
        self.corrupted: bool = False
        self.fallback_failed: bool = False
        self.fallback_failure_error: str = ""
        self.gpu_audit: dict[str, Any] = {}
        self.module_placement: dict[str, dict[str, str]] = {}
        self.weight_digests: dict[str, str] = {}
        self.load_modes: dict[str, str] = {}

        self.frontend: GptSovitsTextFrontend | None = None
        self.t2s_model: Any = None
        self.vits_model: Any = None
        self.sv_net: Any = None
        self.hps: dict[str, Any] = {}
        self.vits_sr: int = 32000
        self._Kaldi: Any = None
        self._commons: Any = None
        self._spectrogram_torch: Any = None
        self._stem_ge_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max_stem_cache = 32
        self._ge_npz_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ge_tensor_cache: OrderedDict[str, Any] = OrderedDict()
        self._max_ge_cache = 32
        self._sola_window_cache: OrderedDict[tuple[int, str, str], tuple[Any, Any]] = OrderedDict()
        self._max_sola_cache = 16

    @property
    def loaded(self) -> bool:
        """True iff all synthesis submodels are loaded and the worker is not corrupted."""
        return bool(
            not self.corrupted
            and self.frontend is not None
            and self.t2s_model is not None
            and self.vits_model is not None
        )

    def _ensure_usable(self) -> None:
        if self.corrupted or self.fallback_failed:
            detail = self.fallback_failure_error or "fp32_downgrade_failed"
            raise GptSovitsWorkerCorruptedError(
                f"GPT-SoVITS worker 因 FP16->FP32 降级失败已损坏并卸载（{detail}），"
                "不可继续复用，请重新启动干净的 worker 实例。"
            )
        if not self.loaded:
            raise RuntimeError("GPT-SoVITS worker 模型尚未加载或已卸载。")

    def load(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.corrupted = False
        self.fallback_failed = False
        self.fallback_failure_error = ""
        _install_lean_import_shims(self.code_dir, self.pydeps_dir)
        _install_offline_socket_guard()

        # 1. Verify all 4 weights BEFORE loading any checkpoint (with portable fast-check cache).
        report = _verify_weights_with_fast_cache(
            self.weights_dir, verify_sha256=self.verify_sha256
        )
        if not report["ok"]:
            raise RuntimeError(
                f"GPT-SoVITS v2ProPlus 权重完整性校验失败：missing={report['missing']}, corrupt={report['corrupt']}"
            )
        self.weight_digests = dict(report["digests"])

        import tempfile

        if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
            inductor_dir = Path(tempfile.gettempdir()) / "openvts_torchinductor"
            with contextlib.suppress(OSError):
                inductor_dir.mkdir(parents=True, exist_ok=True)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
        os.environ.setdefault("USERNAME", "openvts")

        import torch
        import torchaudio
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.torchaudio = torchaudio
        if self.threads > 0:
            with contextlib.suppress(Exception):
                torch.set_num_threads(self.threads)

        # 2. Honest GPU operator probe (CPU path forces FP32).
        self.gpu_audit = probe_gpt_sovits_gpu_device(
            requested_device=self.requested_device,
            requested_backend=self.requested_backend,
            torch_module=torch,
        )
        if not self.allow_cpu_fallback and self.gpu_audit.get("used_cpu_fallback"):
            reason = str(self.gpu_audit.get("fallback_reason") or "GPU 算子探针未通过")
            raise RuntimeError(
                f"指定的 GPU 后端（{self.requested_backend}）不可用且禁止静默回退 CPU：{reason}"
            )
        self.device_obj = (
            torch.device("cpu")
            if self.gpu_audit["actual_backend"] == "cpu"
            else torch.device(self.gpu_audit["actual_device"])
            if self.gpu_audit["actual_backend"] in ("cuda", "rocm")
            else self._resolve_directml_device()
        )
        use_fp16 = (
            self.gpu_audit.get("actual_backend") in ("cuda", "rocm")
            and str(self.gpu_audit.get("precision") or "fp32").lower() == "fp16"
        )
        self.model_dtype = torch.float16 if use_fp16 else torch.float32
        self.precision = "fp16" if use_fp16 else "fp32"
        self.gpu_audit["precision"] = self.precision
        prec_tag = self.precision
        dtype_name = "float16" if use_fp16 else "float32"

        # 3. Load BERT strictly offline.
        bert_dir = self.weights_dir / "chinese-roberta-wwm-ext-large"
        tokenizer = AutoTokenizer.from_pretrained(str(bert_dir), local_files_only=True)
        bert_model = (
            AutoModelForMaskedLM.from_pretrained(str(bert_dir), local_files_only=True)
            .to(device=self.device_obj, dtype=self.model_dtype)
            .eval()
        )
        self.load_modes["bert_large"] = (
            f"transformers local_files_only=True {prec_tag} {self.gpu_audit['actual_device']}"
        )

        chinese2_mod = load_chinese2_no_g2pw(self.code_dir / "GPT_SoVITS")
        self.frontend = GptSovitsTextFrontend(
            chinese2_mod=chinese2_mod,
            tokenizer=tokenizer,
            bert_model=bert_model,
            device=self.device_obj,
            dtype=self.model_dtype,
        )

        # 4. Load T2S GPT (s1v3.ckpt).
        from AR.models.t2s_model import Text2SemanticDecoder

        dict_s1, self.load_modes["s1v3.ckpt"] = _safe_torch_load(
            torch, self.weights_dir / "s1v3.ckpt"
        )
        cfg_s1 = dict_s1["config"]
        t2s_model = Text2SemanticDecoder(config=cfg_s1, top_k=3)
        s1_weights = {
            (k[6:] if k.startswith("model.") else k): v
            for k, v in dict_s1["weight"].items()
        }
        t2s_model.load_state_dict(s1_weights)
        self.t2s_model = t2s_model.to(device=self.device_obj, dtype=self.model_dtype).eval()

        # 5. Load SoVITS v2ProPlus generator (s2Gv2ProPlus.pth).
        from module import commons
        from module.mel_processing import spectrogram_torch
        from module.models import SynthesizerTrn

        s2_path = self.weights_dir / "v2Pro/s2Gv2ProPlus.pth"
        dict_s2, self.load_modes["s2Gv2ProPlus.pth"] = _safe_torch_load(
            torch, s2_path, fix_gsv_header=True
        )
        hps = dict_s2["config"]
        hps["model"]["semantic_frame_rate"] = "25hz"
        hps["model"]["version"] = "v2ProPlus"
        upsample_ch = int(hps["model"].get("upsample_initial_channel", 0) or 0)
        if upsample_ch != 768:
            raise RuntimeError(
                f"s2Gv2ProPlus.pth 配置校验失败：期望 upsample_initial_channel=768，实际 {upsample_ch}"
            )
        self.hps = hps
        self.vits_sr = int(hps["data"]["sampling_rate"])
        vits_model = SynthesizerTrn(
            hps["data"]["filter_length"] // 2 + 1,
            hps["train"]["segment_size"] // hps["data"]["hop_length"],
            n_speakers=hps["data"]["n_speakers"],
            **hps["model"],
        )
        if hasattr(vits_model, "enc_q"):
            del vits_model.enc_q
        vits_model.load_state_dict(dict_s2["weight"], strict=False)
        self.vits_model = vits_model.to(device=self.device_obj, dtype=self.model_dtype).eval()

        # 6. Load ERes2NetV2 speaker encoder: prefer GPU FP32 when GPU is active, with CPU fallback.
        import kaldi as Kaldi
        from ERes2NetV2 import ERes2NetV2

        sv_state, self.load_modes["sv_eres2netv2"] = _safe_torch_load(
            torch, self.weights_dir / "sv/pretrained_eres2netv2w24s4ep4.ckpt"
        )
        sv_net = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
        sv_net.load_state_dict(sv_state)
        self._sv_device = torch.device("cpu")
        if self.gpu_audit.get("actual_backend") in ("cuda", "rocm"):
            try:
                sv_gpu = sv_net.to(device=self.device_obj, dtype=torch.float32).eval()
                with torch.no_grad():
                    dummy_fb = torch.zeros((1, 64, 80), device=self.device_obj, dtype=torch.float32)
                    sv_out = sv_gpu.forward3(dummy_fb)
                    if not bool(torch.isfinite(sv_out).all().item()):
                        raise RuntimeError("sv_net GPU probe produced NaN/Inf")
                self.sv_net = sv_gpu
                self._sv_device = self.device_obj
            except Exception as sv_exc:
                sys.stderr.write(
                    f"[gsv-worker] sv_net GPU placement failed ({sv_exc}); falling back to CPU FP32\n"
                )
                self.sv_net = sv_net.to(device=torch.device("cpu"), dtype=torch.float32).eval()
                self._sv_device = torch.device("cpu")
        else:
            self.sv_net = sv_net.to(device=torch.device("cpu"), dtype=torch.float32).eval()

        self._Kaldi = Kaldi
        self._commons = commons
        self._spectrogram_torch = spectrogram_torch

        assert_no_forbidden_modules_loaded()

        self.module_placement = {
            "bert": {"device": str(self.device_obj), "dtype": dtype_name},
            "t2s": {"device": str(self.device_obj), "dtype": dtype_name},
            "vits": {"device": str(self.device_obj), "dtype": dtype_name},
            "sv": {"device": str(self._sv_device), "dtype": "float32"},
        }

        warmup_sec = 0.0
        if (
            self.gpu_audit.get("actual_backend") in ("cuda", "rocm")
            and str(os.environ.get("OPENVTS_GSV_SKIP_WARMUP") or "").strip().lower() not in _TRUTHY_ENV
        ):
            warmup_sec = self._run_gpu_warmup()

        return {
            "type": "ready",
            "sample_rate": self.vits_sr,
            "load_sec": round(time.perf_counter() - t0, 3),
            "warmup_sec": round(warmup_sec, 3),
            "actual_backend": self.gpu_audit["actual_backend"],
            "actual_device": self.gpu_audit["actual_device"],
            "actual_device_name": self.gpu_audit["actual_device_name"],
            "precision": self.precision,
            "fp16_probe_passed": bool(self.gpu_audit.get("fp16_probe_passed", False)),
            "fp16_fallback_reason": str(self.gpu_audit.get("fp16_fallback_reason") or ""),
            "gpu_arch": str(self.gpu_audit.get("gpu_arch") or ""),
            "sdpa_backend": str(self.gpu_audit.get("sdpa_backend") or "default"),
            "used_cpu_fallback": bool(self.gpu_audit["used_cpu_fallback"]),
            "fallback_reason": str(self.gpu_audit.get("fallback_reason") or ""),
            "module_placement": self.module_placement,
            "cpu_mixed_ops_detected": bool(self.gpu_audit.get("cpu_mixed_ops_detected", False)),
            "weight_digests": self.weight_digests,
            "load_modes": self.load_modes,
            "supports_ge_cache": True,
        }

    def _invalidate_corrupted_models(
        self,
        *,
        reason: str,
        error: Exception,
        keep_precision: str,
    ) -> None:
        """Unload half-converted submodels after failed FP32 downgrade without faking FP32."""
        err_text = f"{type(error).__name__}: {error}"
        sys.stderr.write(
            f"[gsv-worker] FP16->FP32 downgrade FAILED ({reason}): {err_text}; "
            "unloading half-converted models and marking worker corrupted.\n"
        )
        self.frontend = None
        self.t2s_model = None
        self.vits_model = None
        self.sv_net = None
        self.model_dtype = None
        self.module_placement = {}
        self.corrupted = True
        self.fallback_failed = True
        self.fallback_failure_error = err_text
        self.precision = str(keep_precision or "fp16")
        if isinstance(self.gpu_audit, dict):
            self.gpu_audit["precision"] = self.precision
            self.gpu_audit["corrupted"] = True
            self.gpu_audit["fallback_failed"] = True
            self.gpu_audit["fallback_failure_error"] = err_text
            self.gpu_audit["fp16_fallback_reason"] = (
                f"{reason} (fp32_downgrade_failed: {err_text})"
            )
        self._ge_tensor_cache.clear()
        self._sola_window_cache.clear()
        cuda_mod = getattr(self.torch, "cuda", None) if self.torch is not None else None
        if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
            with contextlib.suppress(Exception):
                cuda_mod.empty_cache()

    def _downgrade_to_fp32(self, reason: str) -> bool:
        """Atomically downgrade loaded GPU models from FP16 to FP32 on runtime anomaly.

        Strictly two-phase: ``self.precision``, ``self.model_dtype``,
        ``self.gpu_audit["precision"]``, and ``self.module_placement`` are updated
        ONLY after every submodel completes ``.to(float32)`` cleanly. If any
        conversion raises, half-converted models are immediately unloaded and the
        worker is marked corrupted without falsely declaring FP32.
        """
        torch = self.torch
        if torch is None:
            return False
        fp16_dtype = getattr(torch, "float16", None)
        if self.precision != "fp16" and (fp16_dtype is None or self.model_dtype != fp16_dtype):
            return False
        sys.stderr.write(
            f"[gsv-worker] FP16 runtime anomaly ({reason}); downgrading GPU models to FP32.\n"
        )
        orig_precision = str(self.precision or "fp16")
        try:
            new_bert = None
            if (
                self.frontend is not None
                and getattr(self.frontend, "bert_model", None) is not None
            ):
                new_bert = self.frontend.bert_model.to(
                    device=self.device_obj, dtype=torch.float32
                ).eval()
            new_t2s = (
                self.t2s_model.to(device=self.device_obj, dtype=torch.float32).eval()
                if self.t2s_model is not None
                else None
            )
            new_vits = (
                self.vits_model.to(device=self.device_obj, dtype=torch.float32).eval()
                if self.vits_model is not None
                else None
            )
        except Exception as exc:
            self._invalidate_corrupted_models(
                reason=reason,
                error=exc,
                keep_precision=orig_precision,
            )
            raise GptSovitsFp32DowngradeFailedError(
                f"FP16->FP32 降级转换失败（{type(exc).__name__}: {exc}），"
                "已安全卸载半转换模型并标记 worker 不可复用，请重新加载干净实例。",
                reason=reason,
                cause_error=f"{type(exc).__name__}: {exc}",
                precision=self.precision,
            ) from exc

        # Phase 2: Atomic commit ONLY after ALL submodels converted cleanly.
        if self.frontend is not None:
            if new_bert is not None:
                self.frontend.bert_model = new_bert
            self.frontend.dtype = torch.float32
        if new_t2s is not None:
            self.t2s_model = new_t2s
        if new_vits is not None:
            self.vits_model = new_vits
        self.model_dtype = torch.float32
        self.precision = "fp32"
        self.gpu_audit["precision"] = "fp32"
        self.gpu_audit["fp16_fallback_reason"] = str(reason)
        for mod_key in ("bert", "t2s", "vits"):
            if mod_key in self.module_placement:
                self.module_placement[mod_key]["dtype"] = "float32"
        self._ge_tensor_cache.clear()
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
            with contextlib.suppress(Exception):
                cuda_mod.empty_cache()
        return True

    def unload(self) -> None:
        """Release loaded models and caches, resetting precision state to ``fp32``."""
        self.frontend = None
        self.t2s_model = None
        self.vits_model = None
        self.sv_net = None
        self.model_dtype = None
        self.precision = "fp32"
        self.corrupted = False
        self.fallback_failed = False
        self.fallback_failure_error = ""
        self.module_placement = {}
        if isinstance(self.gpu_audit, dict):
            self.gpu_audit["precision"] = "fp32"
            self.gpu_audit.pop("corrupted", None)
            self.gpu_audit.pop("fallback_failed", None)
            self.gpu_audit.pop("fallback_failure_error", None)
        self._ge_tensor_cache.clear()
        self._sola_window_cache.clear()
        cuda_mod = getattr(self.torch, "cuda", None) if self.torch is not None else None
        if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
            with contextlib.suppress(Exception):
                cuda_mod.empty_cache()

    def _run_gpu_warmup(self) -> float:
        """Lightweight post-load GPU kernel/MIOpen/allocator warmup (never emits audio)."""
        torch = self.torch
        if torch is None or self.vits_model is None:
            return 0.0
        tw0 = time.perf_counter()
        try:
            with torch.no_grad():
                dummy_codes = torch.zeros((1, 1, 8), device=self.device_obj, dtype=torch.long)
                dummy_phones = torch.ones((1, 4), device=self.device_obj, dtype=torch.long)
                dummy_ge = torch.zeros((1, 1024, 1), device=self.device_obj, dtype=self.model_dtype)
                wav_warm = self._decode_whole_with_ge(
                    dummy_codes,
                    dummy_phones,
                    dummy_ge,
                    noise_scale=0.5,
                    speed=1.0,
                    seed=DEFAULT_SEED,
                )
                bad, bad_reason = _is_bad_audio_output(wav_warm, check_silence=False)
                if bad and self.model_dtype == getattr(torch, "float16", None):
                    self._downgrade_to_fp32(f"warmup_{bad_reason}")
                del dummy_codes, dummy_phones, dummy_ge, wav_warm
        except GptSovitsFp32DowngradeFailedError:
            raise
        except Exception as exc:
            sys.stderr.write(f"[gsv-worker] GPU warmup warning (non-fatal): {exc}\n")
            if self.model_dtype == getattr(torch, "float16", None):
                self._downgrade_to_fp32(f"warmup_error:{type(exc).__name__}")
        finally:
            cuda_mod = getattr(torch, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
                with contextlib.suppress(Exception):
                    cuda_mod.empty_cache()
        return time.perf_counter() - tw0

    def _resolve_directml_device(self) -> Any:
        import torch_directml  # type: ignore[import-not-found]

        return torch_directml.device(0)

    def _extract_ge_for_wav(self, wav_path: str | Path) -> np.ndarray:
        """Extract single-file ``ge`` tensor in float64 with stem SHA-256 RAM cache."""
        p = Path(wav_path)
        if not p.is_file():
            raise FileNotFoundError(f"缺少参考音频文件：{p}")
        stem_sha = sha256_file(p)
        cached = self._stem_ge_cache.get(stem_sha)
        if cached is not None:
            self._stem_ge_cache.move_to_end(stem_sha)
            return cached

        torch = self.torch
        torchaudio = self.torchaudio
        import soundfile as sf

        data_np, sr = sf.read(str(p), dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.ascontiguousarray(data_np.T)).float()
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if int(sr) != self.vits_sr:
            wav = torchaudio.functional.resample(wav, int(sr), self.vits_sr)
        peak = wav.abs().max()
        if peak > 1.0:
            wav = wav / min(2.0, float(peak))

        spec = self._spectrogram_torch(
            wav,
            self.hps["data"]["filter_length"],
            self.vits_sr,
            self.hps["data"]["hop_length"],
            self.hps["data"]["win_length"],
            center=False,
        )
        wav16 = torchaudio.functional.resample(wav, self.vits_sr, 16000)
        with torch.no_grad():
            fbank = self._Kaldi.fbank(
                wav16, num_mel_bins=80, sample_frequency=16000, dither=0
            ).unsqueeze(0).to(device=self._sv_device, dtype=torch.float32)
            sv_raw = self.sv_net.forward3(fbank).to(device=self.device_obj, dtype=self.model_dtype)
            spec_dev = spec.to(device=self.device_obj, dtype=self.model_dtype)
            refer_lengths = torch.LongTensor([spec.size(2)]).to(self.device_obj)
            refer_mask = torch.unsqueeze(
                self._commons.sequence_mask(refer_lengths, spec.size(2)), 1
            ).to(device=self.device_obj, dtype=self.model_dtype)
            ge = self.vits_model.ref_enc(spec_dev[:, :704] * refer_mask, refer_mask)
            ge = ge + self.vits_model.sv_emb(sv_raw).unsqueeze(-1)
            ge = self.vits_model.prelu(ge)
        ge_np = ge.detach().cpu().numpy().astype(np.float64, copy=True)
        self._stem_ge_cache[stem_sha] = ge_np
        while len(self._stem_ge_cache) > self._max_stem_cache:
            self._stem_ge_cache.popitem(last=False)
        return ge_np

    def extract_and_blend_ge(
        self,
        *,
        tracks: list[list[str]],
        weights: list[float],
        recipe_digest: str,
    ) -> tuple[np.ndarray, bytes, dict[str, Any]]:
        ge_mix, per_track = blend_ge_arrays(
            tracks,
            weights,
            extract_fn=self._extract_ge_for_wav,
        )
        s2g_sha = self.weight_digests.get("v2Pro/s2Gv2ProPlus.pth") or PINNED_V2PROPLUS_WEIGHTS[
            "v2Pro/s2Gv2ProPlus.pth"
        ][1]
        sv_sha = self.weight_digests.get("sv/pretrained_eres2netv2w24s4ep4.ckpt") or PINNED_V2PROPLUS_WEIGHTS[
            "sv/pretrained_eres2netv2w24s4ep4.ckpt"
        ][1]
        track_map = {f"track_ge_{pos}": arr for pos, arr in per_track.items()}
        npz_bytes = serialize_gpt_sovits_ge_npz(
            ge_mix,
            recipe_digest=recipe_digest,
            s2g_sha256=s2g_sha,
            sv_sha256=sv_sha,
            track_ges=track_map,
            precision="fp32",
        )
        meta = {
            "ge_shape": list(ge_mix.shape),
            "ge_norm": round(float(np.linalg.norm(ge_mix)), 5),
            "active_tracks": sorted(per_track.keys()),
            "recipe_digest": recipe_digest,
            "s2g_sha256": s2g_sha,
            "sv_sha256": sv_sha,
        }
        return ge_mix, npz_bytes, meta

    def resolve_ge_mix(
        self,
        *,
        ge_cache_key: str = "",
        payload: bytes = b"",
        tracks: list[Any] | None = None,
        weights: list[Any] | None = None,
        recipe_digest: str = "",
    ) -> tuple[np.ndarray, bool]:
        """Resolve ge_mix from payload, in-memory worker cache, or raw tracks."""
        cache_key = str(ge_cache_key or "").strip()
        if payload:
            ge_mix, _ge_meta = parse_and_validate_gpt_sovits_ge_npz(payload)
            if cache_key:
                self._ge_npz_cache[cache_key] = ge_mix
                while len(self._ge_npz_cache) > 16:
                    self._ge_npz_cache.pop(next(iter(self._ge_npz_cache)))
            return ge_mix, False
        if cache_key and cache_key in self._ge_npz_cache:
            ge_mix = self._ge_npz_cache.pop(cache_key)
            self._ge_npz_cache[cache_key] = ge_mix
            return ge_mix, True
        ge_mix, _npz, _meta = self.extract_and_blend_ge(
            tracks=tracks or [],
            weights=weights or [],
            recipe_digest=recipe_digest or ("0" * 64),
        )
        if cache_key:
            self._ge_npz_cache[cache_key] = ge_mix
            while len(self._ge_npz_cache) > 16:
                self._ge_npz_cache.pop(next(iter(self._ge_npz_cache)))
        return ge_mix, False

    def _ge_tensor(self, ge_mix: np.ndarray, *, cache_key: str = "") -> Any:
        ck = str(cache_key or "").strip()
        if ck:
            full_key = f"{ck}:{self.device_obj}:{self.model_dtype}"
            cached = self._ge_tensor_cache.get(full_key)
            if cached is not None:
                return cached
            tensor = self.torch.from_numpy(np.ascontiguousarray(ge_mix, dtype=np.float32)).to(
                device=self.device_obj, dtype=self.model_dtype
            )
            self._ge_tensor_cache[full_key] = tensor
            while len(self._ge_tensor_cache) > 16:
                self._ge_tensor_cache.pop(next(iter(self._ge_tensor_cache)))
            return tensor
        return self.torch.from_numpy(np.ascontiguousarray(ge_mix, dtype=np.float32)).to(
            device=self.device_obj, dtype=self.model_dtype
        )

    def _get_sola_buffers(self, eff_overlap: int, device: Any, dtype: Any) -> tuple[Any, Any]:
        cache = getattr(self, "_sola_window_cache", None)
        if cache is None:
            cache = {}
            self._sola_window_cache = cache
        key = (int(eff_overlap), str(device), str(dtype))
        cached = cache.get(key)
        if cached is not None:
            return cached
        torch = self.torch
        window = torch.hann_window(eff_overlap * 2, device=device, dtype=dtype)
        if hasattr(torch, "ones"):
            ones = torch.ones((1, 1, eff_overlap), device=device, dtype=dtype)
        elif hasattr(torch, "from_numpy"):
            ones = torch.from_numpy(np.ones((1, 1, eff_overlap), dtype=np.float32))
        else:
            ones = None
        if ones is not None:
            cache[key] = (window, ones)
            while len(cache) > 16:
                cache.pop(next(iter(cache)))
        return window, ones

    def _decode_whole_with_ge(
        self,
        codes: Any,
        text_ids: Any,
        ge: Any,
        *,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        seed: int = DEFAULT_SEED,
    ) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional
        noise_gen = torch.Generator(device="cpu")
        noise_gen.manual_seed(int(seed))
        with torch.no_grad():
            y_lengths = torch.LongTensor([codes.size(2) * 2]).to(self.device_obj)
            text_lengths = torch.LongTensor([text_ids.size(-1)]).to(self.device_obj)
            quantized = self.vits_model.quantizer.decode(codes)
            quantized = F.interpolate(
                quantized, size=int(quantized.shape[-1] * 2), mode="nearest"
            )
            ge_512 = self.vits_model.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
            _, mean, log_std, y_mask, _, _ = self.vits_model.enc_p(
                quantized,
                y_lengths,
                text_ids,
                text_lengths,
                ge_512,
                speed=float(speed),
            )
            noise = torch.randn(mean.shape, dtype=torch.float32, generator=noise_gen).to(
                device=mean.device, dtype=mean.dtype
            )
            z_p = mean + noise * torch.exp(log_std) * float(noise_scale)
            z = self.vits_model.flow(z_p, y_mask, g=ge, reverse=True)
            audio = self.vits_model.dec((z * y_mask)[:, :, :], g=ge)
        wav = audio[0, 0].detach().cpu().numpy().astype(np.float32, copy=True)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1.0:
            wav = (wav / peak).astype(np.float32, copy=False)
        return wav

    def _decode_streaming_with_ge(
        self,
        codes: Any,
        text_ids: Any,
        ge: Any,
        *,
        ge_512: Any | None = None,
        noise_scale: float = 0.5,
        speed: float = 1.0,
        result_length: int | None = None,
        overlap_frames: Any | None = None,
        padding_length: int | None = None,
        noise_gen: Any | None = None,
    ) -> tuple[Any, Any, Any]:
        torch = self.torch
        F = torch.nn.functional
        with torch.no_grad():
            y_lengths = torch.LongTensor([codes.size(2) * 2]).to(self.device_obj)
            text_lengths = torch.LongTensor([text_ids.size(-1)]).to(self.device_obj)
            quantized = self.vits_model.quantizer.decode(codes)
            if self.vits_model.semantic_frame_rate == "25hz":
                quantized = F.interpolate(
                    quantized, size=int(quantized.shape[-1] * 2), mode="nearest"
                )
                if result_length is not None:
                    result_length *= 2
                if padding_length is not None:
                    padding_length *= 2
            if ge_512 is None:
                ge_512 = self.vits_model.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
            _, mean, log_std, y_mask, y_feat, y_mask_feat = self.vits_model.enc_p(
                quantized,
                y_lengths,
                text_ids,
                text_lengths,
                ge_512,
                speed=float(speed),
                result_length=result_length,
                overlap_frames=overlap_frames,
                padding_length=padding_length,
            )
            noise = torch.randn(mean.shape, dtype=torch.float32, generator=noise_gen).to(
                device=mean.device, dtype=mean.dtype
            )
            z_p = mean + noise * torch.exp(log_std) * float(noise_scale)
            z = self.vits_model.flow(z_p, y_mask, g=ge, reverse=True)
            audio = self.vits_model.dec((z * y_mask)[:, :, :], g=ge)
        return audio, y_feat, y_mask_feat

    def _sola_algorithm(
        self,
        audio_fragments: list[Any],
        overlap_len: int,
        search_len: int = DEFAULT_SOLA_SEARCH_LEN,
    ) -> Any:
        torch = self.torch
        F = torch.nn.functional
        if not audio_fragments:
            return torch.zeros((0,), dtype=torch.float32)
        dtype = audio_fragments[0].dtype
        fragments = [frag.float() for frag in audio_fragments]
        overlap_len = max(0, int(overlap_len))
        search_len = max(0, int(search_len))
        if overlap_len == 0 or len(fragments) == 1:
            return torch.cat(fragments, 0).to(dtype)

        for index in range(len(fragments) - 1):
            first = fragments[index]
            second = fragments[index + 1]
            eff_overlap = min(overlap_len, int(first.numel()), int(second.numel()))
            if eff_overlap <= 0:
                continue
            w1 = first[-eff_overlap:]
            w2 = second[: eff_overlap + search_len]
            window, ones = self._get_sola_buffers(eff_overlap, first.device, first.dtype)
            corr_norm = F.conv1d(w2.view(1, 1, -1), w1.view(1, 1, -1)).view(-1)
            corr_den = F.conv1d(w2.view(1, 1, -1) ** 2, ones).view(-1) + 1e-8
            best = int((corr_norm / corr_den.sqrt()).argmax().item())
            fragments[index] = first[:-eff_overlap]
            second_cut = second[best:].clone()
            second_cut[:eff_overlap] = (
                window[:eff_overlap] * second_cut[:eff_overlap]
                + window[eff_overlap:] * w1
            )
            fragments[index + 1] = second_cut
        return torch.cat(fragments, 0).to(dtype)

    def synthesize_anchor(
        self,
        *,
        text: str,
        ge_mix: np.ndarray,
        ge_cache_key: str = "",
        seed: int = DEFAULT_SEED,
        speed: float = 1.0,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        _fp32_retried: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Generate a deterministic 32 kHz rawgain neutral anchor waveform (ref_free=True)."""
        self._ensure_usable()
        assert self.frontend is not None
        torch = self.torch
        t0 = time.perf_counter()
        phone_ids, bert_feat, norm_text, fe_meta = self.frontend.build_inputs(text)
        _set_seed(torch, int(seed))
        try:
            with torch.no_grad():
                gen = self.t2s_model.infer_panel_naive(
                    phone_ids.unsqueeze(0),
                    torch.LongTensor([phone_ids.numel()]).to(self.device_obj),
                    None,
                    bert_feat.unsqueeze(0),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    temperature=float(temperature),
                    early_stop_num=50 * 20,
                    repetition_penalty=float(repetition_penalty),
                    streaming_mode=False,
                )
                y, idx = next(gen)
                codes = y[:, -idx:].unsqueeze(0) if y.dim() == 2 else y
            ge_t = self._ge_tensor(ge_mix, cache_key=ge_cache_key)
            wav32 = self._decode_whole_with_ge(
                codes,
                phone_ids.unsqueeze(0),
                ge_t,
                noise_scale=float(noise_scale),
                speed=speed,
                seed=seed,
            )
            bad, reason = _is_bad_audio_output(wav32)
            if bad and self.precision == "fp16" and not _fp32_retried:
                self._downgrade_to_fp32(f"anchor_{reason}")
                return self.synthesize_anchor(
                    text=text,
                    ge_mix=ge_mix,
                    ge_cache_key=ge_cache_key,
                    seed=seed,
                    speed=speed,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                    _fp32_retried=True,
                )
        except (GptSovitsFp32DowngradeFailedError, GptSovitsWorkerCorruptedError):
            raise
        except Exception as exc:
            if self.precision == "fp16" and not _fp32_retried:
                self._downgrade_to_fp32(f"anchor_error:{type(exc).__name__}: {exc}")
                return self.synthesize_anchor(
                    text=text,
                    ge_mix=ge_mix,
                    ge_cache_key=ge_cache_key,
                    seed=seed,
                    speed=speed,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                    _fp32_retried=True,
                )
            raise
        return wav32, {
            "sample_rate": self.vits_sr,
            "norm_text": norm_text,
            "t2s_tokens": int(y.shape[1]),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "seed": int(seed),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "temperature": float(temperature),
            "repetition_penalty": float(repetition_penalty),
            "noise_scale": float(noise_scale),
            "precision": self.precision,
            "actual_backend": self.gpu_audit["actual_backend"],
            "actual_device": self.gpu_audit["actual_device"],
            "actual_device_name": self.gpu_audit["actual_device_name"],
            "gpu_arch": str(self.gpu_audit.get("gpu_arch") or ""),
            "sdpa_backend": str(self.gpu_audit.get("sdpa_backend") or "default"),
            "used_cpu_fallback": bool(self.gpu_audit["used_cpu_fallback"]),
            "fallback_reason": str(self.gpu_audit.get("fallback_reason") or ""),
            "fp16_fallback_reason": str(self.gpu_audit.get("fp16_fallback_reason") or ""),
            **fe_meta,
        }

    def stream_synthesize(
        self,
        *,
        text: str,
        ge_mix: np.ndarray,
        ge_cache_key: str = "",
        seed: int = DEFAULT_SEED,
        speed: float = 1.0,
        chunk_length: int = DEFAULT_CHUNK_LENGTH,
        overlap_length: int = DEFAULT_OVERLAP_LENGTH,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
        repetition_penalty: float = 1.35,
        noise_scale: float = 0.5,
        cancel_check: Callable[[], bool],
        emit_chunk: Callable[[np.ndarray, dict[str, Any]], None],
        _fp32_retried: bool = False,
    ) -> dict[str, Any]:
        """True intra-sentence streaming with 3-point cooperative cancellation."""
        self._ensure_usable()
        assert self.frontend is not None
        torch = self.torch
        t0 = time.perf_counter()

        # Cancellation checkpoint 1 (before frontend/BERT)
        if cancel_check():
            return self._done_summary(t0=t0, cancelled=True, total_tokens=0, chunk_count=0)

        phone_ids, bert_feat, norm_text, fe_meta = self.frontend.build_inputs(text)

        # Cancellation checkpoint 1b (after frontend/BERT)
        if cancel_check():
            return self._done_summary(
                t0=t0, cancelled=True, total_tokens=0, chunk_count=0, norm_text=norm_text
            )

        _set_seed(torch, int(seed))
        ge_t = self._ge_tensor(ge_mix, cache_key=ge_cache_key)
        generator = self.t2s_model.infer_panel_naive(
            phone_ids.unsqueeze(0),
            torch.LongTensor([phone_ids.numel()]).to(self.device_obj),
            None,
            bert_feat.unsqueeze(0),
            top_k=int(top_k),
            top_p=float(top_p),
            temperature=float(temperature),
            early_stop_num=50 * 20,
            repetition_penalty=float(repetition_penalty),
            streaming_mode=True,
            chunk_length=int(chunk_length),
        )
        phones = phone_ids.unsqueeze(0)
        upsample_rate = math.prod(self.vits_model.upsample_rates) * (
            2 if self.vits_model.semantic_frame_rate == "25hz" else 1
        )
        overlap_size = math.ceil(int(overlap_length) * upsample_rate)
        history_window = max(
            DEFAULT_SEMANTIC_HISTORY_WINDOW,
            int(chunk_length) + int(overlap_length) + 16,
        )
        previous_tokens: list[Any] = []
        last_overlap_tail = None
        last_latent = None
        is_first_chunk = True
        total_tokens = 0
        chunk_count = 0
        cancelled = False
        noise_gen = torch.Generator(device="cpu")
        noise_gen.manual_seed(int(seed))

        try:
            with torch.no_grad():
                ge_512 = self.vits_model.ge_to512(ge_t.transpose(2, 1)).transpose(2, 1)
                for semantic_tokens, is_final in generator:
                    # Cancellation checkpoint 2 (after each T2S chunk)
                    if cancel_check():
                        cancelled = True
                        with contextlib.suppress(Exception):
                            generator.close()
                        break
                    if semantic_tokens is None and last_overlap_tail is not None:
                        tail = (
                            last_overlap_tail
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float32, copy=True)
                            if overlap_size > 0
                            else np.zeros((0,), dtype=np.float32)
                        )
                        last_overlap_tail = None
                        if tail.size > 0 and not cancel_check():
                            if self.precision == "fp16" and not bool(np.all(np.isfinite(tail))):
                                with contextlib.suppress(Exception):
                                    generator.close()
                                fb_reason = "stream_late_tail_non_finite"
                                self._downgrade_to_fp32(fb_reason)
                                raise GptSovitsFp16StreamAbortedError(
                                    f"FP16 流式尾块检测到 NaN/Inf，已中止当前损坏流并切换至 {self.precision.upper()}。",
                                    reason="non_finite",
                                    fallback_reason=fb_reason,
                                    chunk_count=chunk_count,
                                    precision=self.precision,
                                )
                            peak = float(np.max(np.abs(tail)))
                            if peak > 1.0:
                                tail = (tail / peak).astype(np.float32, copy=False)
                            emit_chunk(
                                tail,
                                {
                                    "chunk_index": chunk_count,
                                    "tokens": 0,
                                    "is_final": True,
                                    "sample_rate": self.vits_sr,
                                    "elapsed_sec": round(time.perf_counter() - t0, 4),
                                },
                            )
                            chunk_count += 1
                        break
                    if semantic_tokens is None:
                        break

                    previous_tokens.append(semantic_tokens)
                    accumulated = torch.cat(previous_tokens, dim=-1)
                    new_tokens = int(semantic_tokens.shape[-1])
                    total_tokens += new_tokens
                    overlap_len = int(overlap_length)
                    if not is_first_chunk and new_tokens < 10:
                        overlap_len = int(overlap_length) + (10 - new_tokens)
                    keep_len = max(history_window, new_tokens + overlap_len)
                    if int(accumulated.shape[-1]) > keep_len:
                        accumulated = accumulated[..., -keep_len:]
                    previous_tokens = [accumulated]
                    result_length = new_tokens + overlap_len if not is_first_chunk else None
                    overlap_frames = None
                    if last_latent is not None:
                        factor = 2 if self.vits_model.semantic_frame_rate == "25hz" else 1
                        overlap_frames = last_latent[:, :, -overlap_len * factor :]

                    audio_tensor, latent, _ = self._decode_streaming_with_ge(
                        accumulated.unsqueeze(0),
                        phones,
                        ge_t,
                        ge_512=ge_512,
                        noise_scale=float(noise_scale),
                        speed=speed,
                        result_length=result_length,
                        overlap_frames=overlap_frames,
                        padding_length=0,
                        noise_gen=noise_gen,
                    )

                    # Cancellation checkpoint 3 (after VITS decode, before emitting frame)
                    if cancel_check():
                        cancelled = True
                        with contextlib.suppress(Exception):
                            generator.close()
                        break

                    audio_chunk = audio_tensor.detach()[0, 0, :]
                    if overlap_len > int(overlap_length):
                        audio_chunk = audio_chunk[
                            -int((int(overlap_length) + new_tokens) * upsample_rate) :
                        ]
                    audio_out = audio_chunk
                    if is_first_chunk and not is_final:
                        is_first_chunk = False
                        audio_out = audio_out[:-overlap_size] if overlap_size > 0 else audio_out
                        last_overlap_tail = (
                            audio_chunk[-overlap_size:] if overlap_size > 0 else audio_chunk[:0]
                        )
                    elif is_first_chunk and is_final:
                        is_first_chunk = False
                        last_overlap_tail = None
                    elif not is_first_chunk and not is_final:
                        audio_out = self._sola_algorithm(
                            [last_overlap_tail, audio_out], overlap_size
                        )
                        audio_out = audio_out[:-overlap_size] if overlap_size > 0 else audio_out
                        last_overlap_tail = (
                            audio_chunk[-overlap_size:] if overlap_size > 0 else audio_chunk[:0]
                        )
                    elif not is_first_chunk and is_final:
                        audio_out = self._sola_algorithm(
                            [last_overlap_tail, audio_out], overlap_size
                        )
                        last_overlap_tail = None
                    last_latent = latent

                    pcm = audio_out.detach().cpu().numpy().astype(np.float32, copy=True)
                    bad, reason = _is_bad_audio_output(pcm)
                    if bad and self.precision == "fp16":
                        with contextlib.suppress(Exception):
                            generator.close()
                        if chunk_count == 0 and not _fp32_retried:
                            fb_reason = f"stream_{reason}"
                            try:
                                self._downgrade_to_fp32(fb_reason)
                            except GptSovitsFp32DowngradeFailedError as df_exc:
                                raise GptSovitsFp16StreamAbortedError(
                                    f"FP16 流式首块检测到异常音频（{reason}），且降级 FP32 失败"
                                    f"（{df_exc.cause_error}），已中止请求并卸载损坏模型。",
                                    reason=reason,
                                    fallback_reason=str(
                                        self.gpu_audit.get("fp16_fallback_reason") or fb_reason
                                    ),
                                    chunk_count=chunk_count,
                                    precision=self.precision,
                                    fallback_failed=True,
                                    fallback_error=df_exc.cause_error,
                                ) from df_exc
                            return self.stream_synthesize(
                                text=text,
                                ge_mix=ge_mix,
                                ge_cache_key=ge_cache_key,
                                seed=seed,
                                speed=speed,
                                chunk_length=chunk_length,
                                overlap_length=overlap_length,
                                top_k=top_k,
                                top_p=top_p,
                                temperature=temperature,
                                repetition_penalty=repetition_penalty,
                                noise_scale=noise_scale,
                                cancel_check=cancel_check,
                                emit_chunk=emit_chunk,
                                _fp32_retried=True,
                            )
                        fb_reason = f"stream_late_{reason}"
                        try:
                            self._downgrade_to_fp32(fb_reason)
                        except GptSovitsFp32DowngradeFailedError as df_exc:
                            raise GptSovitsFp16StreamAbortedError(
                                f"FP16 流式第 {chunk_count + 1} 块检测到异常音频（{reason}），"
                                f"且降级 FP32 失败（{df_exc.cause_error}），已中止当前损坏流并卸载损坏模型。",
                                reason=reason,
                                fallback_reason=str(
                                    self.gpu_audit.get("fp16_fallback_reason") or fb_reason
                                ),
                                chunk_count=chunk_count,
                                precision=self.precision,
                                fallback_failed=True,
                                fallback_error=df_exc.cause_error,
                            ) from df_exc
                        raise GptSovitsFp16StreamAbortedError(
                            f"FP16 流式第 {chunk_count + 1} 块检测到异常音频（{reason}），"
                            f"已中止当前损坏流并切换模型至 {self.precision.upper()} 供后续请求使用。",
                            reason=reason,
                            fallback_reason=fb_reason,
                            chunk_count=chunk_count,
                            precision=self.precision,
                        )
                    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
                    if peak > 1.0:
                        pcm = (pcm / peak).astype(np.float32, copy=False)
                    emit_chunk(
                        pcm,
                        {
                            "chunk_index": chunk_count,
                            "tokens": new_tokens,
                            "is_final": bool(is_final),
                            "sample_rate": self.vits_sr,
                            "elapsed_sec": round(time.perf_counter() - t0, 4),
                        },
                    )
                    chunk_count += 1
        except (
            GptSovitsFp16StreamAbortedError,
            GptSovitsFp32DowngradeFailedError,
            GptSovitsWorkerCorruptedError,
        ):
            raise
        except Exception as exc:
            if self.precision == "fp16":
                with contextlib.suppress(Exception):
                    generator.close()
                if chunk_count == 0 and not _fp32_retried:
                    fb_reason = f"stream_error:{type(exc).__name__}: {exc}"
                    try:
                        self._downgrade_to_fp32(fb_reason)
                    except GptSovitsFp32DowngradeFailedError as df_exc:
                        raise GptSovitsFp16StreamAbortedError(
                            f"FP16 流式首块发生异常（{type(exc).__name__}: {exc}），且降级 FP32 失败"
                            f"（{df_exc.cause_error}），已中止请求并卸载损坏模型。",
                            reason="exception",
                            fallback_reason=str(
                                self.gpu_audit.get("fp16_fallback_reason") or fb_reason
                            ),
                            chunk_count=chunk_count,
                            precision=self.precision,
                            fallback_failed=True,
                            fallback_error=df_exc.cause_error,
                        ) from df_exc
                    return self.stream_synthesize(
                        text=text,
                        ge_mix=ge_mix,
                        ge_cache_key=ge_cache_key,
                        seed=seed,
                        speed=speed,
                        chunk_length=chunk_length,
                        overlap_length=overlap_length,
                        top_k=top_k,
                        top_p=top_p,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        noise_scale=noise_scale,
                        cancel_check=cancel_check,
                        emit_chunk=emit_chunk,
                        _fp32_retried=True,
                    )
                fb_reason = f"stream_late_error:{type(exc).__name__}: {exc}"
                try:
                    self._downgrade_to_fp32(fb_reason)
                except GptSovitsFp32DowngradeFailedError as df_exc:
                    raise GptSovitsFp16StreamAbortedError(
                        f"FP16 流式第 {chunk_count + 1} 块发生异常（{type(exc).__name__}: {exc}），"
                        f"且降级 FP32 失败（{df_exc.cause_error}），已中止当前损坏流并卸载损坏模型。",
                        reason="exception",
                        fallback_reason=str(
                            self.gpu_audit.get("fp16_fallback_reason") or fb_reason
                        ),
                        chunk_count=chunk_count,
                        precision=self.precision,
                        fallback_failed=True,
                        fallback_error=df_exc.cause_error,
                    ) from df_exc
                raise GptSovitsFp16StreamAbortedError(
                    f"FP16 流式第 {chunk_count + 1} 块发生异常（{type(exc).__name__}: {exc}），"
                    f"已中止当前损坏流并切换模型至 {self.precision.upper()} 供后续请求使用。",
                    reason="exception",
                    fallback_reason=fb_reason,
                    chunk_count=chunk_count,
                    precision=self.precision,
                ) from exc
            raise

        return self._done_summary(
            t0=t0,
            cancelled=cancelled,
            total_tokens=total_tokens,
            chunk_count=chunk_count,
            norm_text=norm_text,
            extra=fe_meta,
        )

    def _done_summary(
        self,
        *,
        t0: float,
        cancelled: bool,
        total_tokens: int,
        chunk_count: int,
        norm_text: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gpu_audit = getattr(self, "gpu_audit", None) or {}
        out = {
            "cancelled": bool(cancelled),
            "t2s_tokens": int(total_tokens),
            "chunk_count": int(chunk_count),
            "sample_rate": int(self.vits_sr),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "norm_text": norm_text,
            "precision": self.precision,
            "actual_backend": gpu_audit.get("actual_backend", "cpu"),
            "actual_device": gpu_audit.get("actual_device", "cpu"),
            "actual_device_name": gpu_audit.get("actual_device_name", "CPU"),
            "used_cpu_fallback": bool(gpu_audit.get("used_cpu_fallback", False)),
            "fallback_reason": str(gpu_audit.get("fallback_reason") or ""),
            "fp16_fallback_reason": str(gpu_audit.get("fp16_fallback_reason") or ""),
            "module_placement": getattr(self, "module_placement", {}),
        }
        if extra:
            out.update(extra)
        return out


def _dispatch_worker_ipc_request(
    holder: GptSovitsWorkerHolder,
    hdr: dict[str, Any],
    payload: bytes,
    *,
    out_stream: Any,
    out_lock: threading.Lock,
    is_req_cancelled: Callable[[str], bool],
) -> None:
    """Dispatch a single decoded IPC request frame against ``holder``."""
    cmd = str(hdr.get("cmd") or "").strip().lower()
    req_id = str(hdr.get("req_id") or "")
    try:
        if cmd == "status":
            write_ipc_frame(
                out_stream,
                out_lock,
                {
                    "type": "status",
                    "req_id": req_id,
                    "loaded": holder.loaded,
                    "corrupted": holder.corrupted,
                    "fallback_failed": holder.fallback_failed,
                    "fallback_failure_error": holder.fallback_failure_error,
                    "precision": holder.precision,
                    "actual_backend": holder.gpu_audit.get("actual_backend", "cpu"),
                    "actual_device": holder.gpu_audit.get("actual_device", "cpu"),
                    "actual_device_name": holder.gpu_audit.get("actual_device_name", "CPU"),
                    "used_cpu_fallback": bool(holder.gpu_audit.get("used_cpu_fallback", False)),
                    "fallback_reason": str(holder.gpu_audit.get("fallback_reason") or ""),
                    "fp16_fallback_reason": str(
                        holder.gpu_audit.get("fp16_fallback_reason") or ""
                    ),
                    "module_placement": holder.module_placement,
                    "sample_rate": holder.vits_sr,
                },
            )
        elif cmd == "extract_ge":
            if holder.corrupted or holder.fallback_failed:
                holder._ensure_usable()
            tracks = hdr.get("tracks") or []
            weights = hdr.get("weights") or []
            recipe_digest = str(hdr.get("recipe_digest") or "")
            _ge_mix, npz_bytes, meta = holder.extract_and_blend_ge(
                tracks=tracks,
                weights=weights,
                recipe_digest=recipe_digest,
            )
            write_ipc_frame(
                out_stream,
                out_lock,
                {"type": "ge_result", "req_id": req_id, "meta": meta},
                npz_bytes,
            )
        elif cmd in ("synthesize_stream", "synthesize_anchor"):
            if holder.corrupted or holder.fallback_failed:
                holder._ensure_usable()
            text = str(hdr.get("text") or "").strip()
            if not is_valid_speakable_text(text):
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {
                        "type": "done",
                        "req_id": req_id,
                        "cancelled": False,
                        "t2s_tokens": 0,
                        "chunk_count": 0,
                        "sample_rate": holder.vits_sr,
                        "precision": holder.precision,
                    },
                )
                return
            ge_cache_key = str(hdr.get("ge_cache_key") or "").strip()
            ge_mix, _ge_cache_hit = holder.resolve_ge_mix(
                ge_cache_key=ge_cache_key,
                payload=payload,
                tracks=hdr.get("tracks") or [],
                weights=hdr.get("weights") or [],
                recipe_digest=str(hdr.get("recipe_digest") or ("0" * 64)),
            )
            seed = int(hdr.get("seed", DEFAULT_SEED))
            speed = float(hdr.get("speed", 1.0))
            top_k = int(hdr.get("top_k", 15))
            top_p = float(hdr.get("top_p", 1.0))
            temperature = float(hdr.get("temperature", 1.0))
            repetition_penalty = float(hdr.get("repetition_penalty", 1.35))
            noise_scale = float(hdr.get("noise_scale", 0.5))

            if cmd == "synthesize_anchor":
                wav32, meta = holder.synthesize_anchor(
                    text=text,
                    ge_mix=ge_mix,
                    ge_cache_key=ge_cache_key,
                    seed=seed,
                    speed=speed,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                )
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {"type": "anchor_result", "req_id": req_id, **meta},
                    np.ascontiguousarray(wav32, dtype="<f4").tobytes(),
                )
            else:
                chunk_length = int(hdr.get("chunk_length", DEFAULT_CHUNK_LENGTH))
                overlap_length = int(hdr.get("overlap_length", DEFAULT_OVERLAP_LENGTH))

                def _emit(
                    pcm: np.ndarray,
                    chunk_meta: dict[str, Any],
                    rid: str = req_id,
                ) -> None:
                    write_ipc_frame(
                        out_stream,
                        out_lock,
                        {"type": "chunk", "req_id": rid, **chunk_meta},
                        np.ascontiguousarray(pcm, dtype="<f4").tobytes(),
                    )

                summary = holder.stream_synthesize(
                    text=text,
                    ge_mix=ge_mix,
                    ge_cache_key=ge_cache_key,
                    seed=seed,
                    speed=speed,
                    chunk_length=chunk_length,
                    overlap_length=overlap_length,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    noise_scale=noise_scale,
                    cancel_check=lambda rid=req_id: is_req_cancelled(rid),
                    emit_chunk=_emit,
                )
                summary.update(
                    {
                        "seed": seed,
                        "top_k": top_k,
                        "top_p": top_p,
                        "temperature": temperature,
                        "repetition_penalty": repetition_penalty,
                        "noise_scale": noise_scale,
                    }
                )
                write_ipc_frame(
                    out_stream,
                    out_lock,
                    {"type": "done", "req_id": req_id, **summary},
                )
        else:
            write_ipc_frame(
                out_stream,
                out_lock,
                {"type": "error", "req_id": req_id, "error": f"未知指令：{cmd!r}"},
            )
    except Exception as exc:
        err_frame: dict[str, Any] = {
            "type": "error",
            "req_id": req_id,
            "error": f"{type(exc).__name__}: {exc}",
            "precision": holder.precision,
            "loaded": holder.loaded,
            "worker_corrupted": holder.corrupted,
            "fallback_failed": holder.fallback_failed,
            "actual_backend": holder.gpu_audit.get("actual_backend", "cpu"),
            "actual_device": holder.gpu_audit.get("actual_device", "cpu"),
            "actual_device_name": holder.gpu_audit.get("actual_device_name", "CPU"),
            "fp16_fallback_reason": str(holder.gpu_audit.get("fp16_fallback_reason") or ""),
        }
        if isinstance(exc, GptSovitsFp16StreamAbortedError):
            err_frame["aborted"] = True
            err_frame["fp16_downgraded"] = not exc.fallback_failed
            err_frame["fallback_failed"] = bool(exc.fallback_failed)
            if exc.fallback_error:
                err_frame["fallback_error"] = exc.fallback_error
            err_frame["chunk_count"] = exc.chunk_count
            err_frame["abort_reason"] = exc.reason
        elif isinstance(exc, GptSovitsFp32DowngradeFailedError):
            err_frame["aborted"] = True
            err_frame["fp16_downgraded"] = False
            err_frame["fallback_failed"] = True
            err_frame["fallback_error"] = exc.cause_error
            err_frame["abort_reason"] = exc.reason
        elif isinstance(exc, GptSovitsWorkerCorruptedError):
            err_frame["aborted"] = True
            err_frame["fp16_downgraded"] = False
            err_frame["fallback_failed"] = True
            err_frame["worker_corrupted"] = True
        write_ipc_frame(out_stream, out_lock, err_frame)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident zero-port GPT-SoVITS v2ProPlus worker")
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--pydeps-dir", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-backend", default="auto")
    parser.add_argument("--no-cpu-fallback", action="store_true", default=False)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)

    # Reserve raw binary IPC pipe on a duplicated fd and redirect both OS fd 1
    # and sys.stdout to stderr so library prints (e.g. chinese2.py "pypinyin结果",
    # jieba, transformers, MIOpen) can never corrupt the binary IPC stream.
    out_stream = sys.stdout.buffer
    try:
        raw_out_fd = os.dup(1)
        os.dup2(2, 1)
        out_stream = os.fdopen(raw_out_fd, "wb", buffering=0)
    except Exception:
        out_stream = sys.stdout.buffer
    sys.stdout = sys.stderr
    in_stream = sys.stdin.buffer
    out_lock = threading.Lock()

    holder = GptSovitsWorkerHolder(
        weights_dir=Path(args.weights_dir),
        code_dir=Path(args.code_dir),
        pydeps_dir=Path(args.pydeps_dir) if args.pydeps_dir else None,
        requested_device=args.device,
        requested_backend=args.gpu_backend,
        allow_cpu_fallback=not bool(args.no_cpu_fallback),
        threads=args.threads,
        verify_sha256=True,
    )
    try:
        ready_frame = holder.load()
    except Exception as exc:
        write_ipc_frame(
            out_stream,
            out_lock,
            {"type": "error", "error": f"{type(exc).__name__}: {exc}"},
        )
        return 1

    write_ipc_frame(out_stream, out_lock, ready_frame)

    work_q: queue.Queue[tuple[dict[str, Any], bytes] | None] = queue.Queue()
    cancel_lock = threading.Lock()
    cancelled_ids: set[str] = set()

    def _is_req_cancelled(req_id: str) -> bool:
        with cancel_lock:
            return req_id in cancelled_ids

    def _stdin_reader() -> None:
        while True:
            try:
                frame = read_ipc_frame(in_stream)
            except Exception:
                work_q.put(None)
                return
            if frame is None:
                work_q.put(None)
                return
            hdr, payload = frame
            cmd = str(hdr.get("cmd") or "").strip().lower()
            if cmd == "cancel":
                rid = str(hdr.get("req_id") or "")
                if rid:
                    with cancel_lock:
                        cancelled_ids.add(rid)
                continue
            if cmd == "shutdown":
                work_q.put(None)
                return
            work_q.put((hdr, payload))

    reader_thread = threading.Thread(
        target=_stdin_reader, name="gsv-ipc-reader", daemon=True
    )
    reader_thread.start()

    while True:
        item = work_q.get()
        if item is None:
            break
        hdr, payload = item
        req_id = str(hdr.get("req_id") or "")
        try:
            _dispatch_worker_ipc_request(
                holder,
                hdr,
                payload,
                out_stream=out_stream,
                out_lock=out_lock,
                is_req_cancelled=_is_req_cancelled,
            )
        finally:
            if req_id:
                with cancel_lock:
                    cancelled_ids.discard(req_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
