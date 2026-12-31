"""Focused tests for GPU runtime CUDA/ROCm BF16 and arch compatibility checks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from openvts_live.tts.gpu_runtime import (
    detect_torch_gpu_runtime,
    resolve_inference_device,
    select_torch_dtype_name,
)


def _make_fake_cuda_torch(
    *,
    version: str,
    cuda_available: bool = True,
    cuda_ver: str | None = "12.8",
    hip_ver: str | None = None,
    devices: list[dict[str, Any]] | None = None,
    arch_list: list[str] | None = None,
    bf16_native: bool = True,
    bf16_emulated: bool | None = None,
    supports_emulation_kwarg: bool = True,
) -> SimpleNamespace:
    dev_list = devices or []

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
            cc = d.get("cc")
            return SimpleNamespace(
                name=d["name"],
                total_memory=int(d.get("total_bytes", 16 * 1024**3)),
                gcnArchName=d.get("gcn_arch"),
                major=cc[0] if cc else None,
                minor=cc[1] if cc else None,
            )

        @staticmethod
        def get_device_capability(idx: int) -> tuple[int, int]:
            cc = dev_list[idx].get("cc")
            if not cc:
                raise RuntimeError("no cc")
            return (int(cc[0]), int(cc[1]))

        @staticmethod
        def mem_get_info(idx: int) -> tuple[int, int]:
            t = int(dev_list[idx].get("total_bytes", 16 * 1024**3))
            return (t, t)

        @staticmethod
        def get_arch_list() -> list[str]:
            return list(arch_list or [])

        @staticmethod
        def is_bf16_supported(*args: Any, **kwargs: Any) -> bool:
            if not supports_emulation_kwarg and "including_emulation" in kwargs:
                raise TypeError("unexpected keyword argument 'including_emulation'")
            if kwargs.get("including_emulation") is False:
                return bf16_native
            return bf16_native if bf16_emulated is None else bf16_emulated

    return SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=cuda_ver, hip=hip_ver),
        cuda=_FakeCuda,
    )


# ---------------------------------------------------------------------------
# Simulated NVIDIA CUDA & AMD ROCm dtype / arch compatibility checks
# ---------------------------------------------------------------------------


def test_sim_nvidia_rtx20_turing_no_bf16_falls_back_to_fp16() -> None:
    fake = _make_fake_cuda_torch(
        version="2.6.0+cu124",
        cuda_ver="12.4",
        devices=[{"name": "NVIDIA GeForce RTX 2080 Ti", "cc": (7, 5), "total_bytes": 11 * 1024**3}],
        arch_list=["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
        bf16_native=False,
        bf16_emulated=True,  # PyTorch >=2.4 emulation returns True unless including_emulation=False
    )
    rt = detect_torch_gpu_runtime(torch_module=fake, directml_module=None)
    assert rt.backend == "cuda"
    assert rt.vendor == "NVIDIA"
    assert rt.compute_capability == (7, 5)
    assert rt.bf16_supported is False
    assert rt.arch_compatible is True
    assert rt.recommended_dtype == "float16"
    d = rt.to_dict()
    assert d["compute_capability"] == "7.5"
    assert d["bf16_supported"] is False
    assert d["recommended_dtype"] == "float16"

    resolved = resolve_inference_device("auto", runtime=rt)
    assert resolved.to_dict()["recommended_dtype"] == "float16"
    # CPU explicit fallback resets recommended_dtype to float32
    assert resolve_inference_device("cpu", runtime=rt).to_dict()["recommended_dtype"] == "float32"


def test_sim_nvidia_rtx20_older_torch_without_emulation_kwarg() -> None:
    fake = _make_fake_cuda_torch(
        version="2.3.1+cu121",
        cuda_ver="12.1",
        devices=[{"name": "NVIDIA Tesla T4", "cc": (7, 5), "total_bytes": 15 * 1024**3}],
        arch_list=["sm_75", "sm_80", "sm_86"],
        bf16_native=False,
        bf16_emulated=True,
        supports_emulation_kwarg=False,
    )
    rt = detect_torch_gpu_runtime(torch_module=fake, directml_module=None)
    assert rt.bf16_supported is False
    assert rt.recommended_dtype == "float16"


def test_sim_nvidia_rtx40_ada_supports_bf16() -> None:
    fake = _make_fake_cuda_torch(
        version="2.7.0+cu128",
        cuda_ver="12.8",
        devices=[{"name": "NVIDIA GeForce RTX 4090", "cc": (8, 9), "total_bytes": 24 * 1024**3}],
        arch_list=["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
        bf16_native=True,
    )
    rt = detect_torch_gpu_runtime(torch_module=fake, directml_module=None)
    assert rt.compute_capability == (8, 9)
    assert rt.bf16_supported is True
    assert rt.arch_compatible is True
    assert rt.recommended_dtype == "bfloat16"


def test_sim_nvidia_rtx50_blackwell_cu124_incompatible_vs_cu128_ok() -> None:
    old_cu124 = _make_fake_cuda_torch(
        version="2.6.0+cu124",
        cuda_ver="12.4",
        devices=[{"name": "NVIDIA GeForce RTX 5090", "cc": (12, 0), "total_bytes": 32 * 1024**3}],
        arch_list=["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
        bf16_native=True,
    )
    rt_bad = detect_torch_gpu_runtime(torch_module=old_cu124, directml_module=None)
    assert rt_bad.arch_compatible is False
    assert rt_bad.to_dict()["arch_compatible"] is False

    new_cu128 = _make_fake_cuda_torch(
        version="2.7.0+cu128",
        cuda_ver="12.8",
        devices=[{"name": "NVIDIA GeForce RTX 5090", "cc": (12, 0), "total_bytes": 32 * 1024**3}],
        arch_list=["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
        bf16_native=True,
    )
    rt_ok = detect_torch_gpu_runtime(torch_module=new_cu128, directml_module=None)
    assert rt_ok.arch_compatible is True
    assert rt_ok.recommended_dtype == "bfloat16"


def test_sim_amd_rocm_arch_mismatch_and_cpu_dtype() -> None:
    rocm_bad = _make_fake_cuda_torch(
        version="2.13.0+rocm",
        cuda_ver=None,
        hip_ver="7.15",
        devices=[
            {
                "name": "AMD Radeon AI PRO R9700",
                "gcn_arch": "gfx1201:sramecc-:xnack-",
                "total_bytes": 32 * 1024**3,
            }
        ],
        arch_list=["gfx1100", "gfx1101"],
        bf16_native=True,
    )
    rt_bad = detect_torch_gpu_runtime(torch_module=rocm_bad, directml_module=None)
    assert rt_bad.backend == "rocm"
    assert rt_bad.arch_compatible is False
    assert rt_bad.recommended_dtype == "bfloat16"

    assert select_torch_dtype_name(backend="cpu") == "float32"
    assert select_torch_dtype_name(backend="directml") == "float32"
    assert select_torch_dtype_name(backend="cuda", compute_capability=(7, 5)) == "float16"
    assert select_torch_dtype_name(backend="cuda", compute_capability=(8, 6)) == "bfloat16"


def test_sim_nvidia_sm120a_empty_arch_and_zero_device_count() -> None:
    sm120a = _make_fake_cuda_torch(
        version="2.7.0+cu128",
        cuda_ver="12.8",
        devices=[{"name": "NVIDIA GeForce RTX 5090", "cc": (12, 0)}],
        arch_list=["sm_90", "sm_120a"],
        bf16_native=True,
    )
    rt_sm120a = detect_torch_gpu_runtime(torch_module=sm120a, directml_module=None)
    assert rt_sm120a.arch_compatible is True

    empty_arch = _make_fake_cuda_torch(
        version="2.7.0+cu128",
        cuda_ver="12.8",
        devices=[{"name": "NVIDIA GeForce RTX 5090", "cc": (12, 0)}],
        arch_list=[],
        bf16_native=True,
    )
    assert (
        detect_torch_gpu_runtime(torch_module=empty_arch, directml_module=None).arch_compatible
        is None
    )

    zero_dev = _make_fake_cuda_torch(
        version="2.7.0+cu128",
        cuda_available=True,
        cuda_ver="12.8",
        devices=[],
        arch_list=["sm_89"],
        bf16_native=True,
    )
    rt_zero = detect_torch_gpu_runtime(torch_module=zero_dev, directml_module=None)
    assert rt_zero.available is False
    assert rt_zero.backend == "cpu"
