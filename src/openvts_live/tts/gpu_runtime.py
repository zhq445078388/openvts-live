"""Runtime GPU backend detection and device resolution for NVIDIA CUDA and AMD ROCm/DirectML.

Designed to stay completely import-light (``torch`` and ``torch_directml`` are
only imported lazily inside probe functions) and deterministic under unit tests
via optional module injection.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

GPUBackend = Literal["cuda", "rocm", "directml", "cpu"]
GPUVendor = Literal["NVIDIA", "AMD", "Intel", "Unknown", "CPU"]

_SENTINEL = object()
_GPU_RUNTIME_CACHE_LOCK = threading.Lock()
_CACHED_GPU_RUNTIME: TorchGPURuntime | None = None
GLOBAL_TTS_ENGINE_LOCK = threading.RLock()
_SHARED_CUDA_STREAM_LOCK = threading.Lock()
_SHARED_CUDA_STREAMS: dict[str, Any] = {}
_VIRTUAL_NAME_RE = re.compile(
    r"microsoft\s+basic\s+render|basic\s+render\s+driver|oray|gameviewer|parsec|vmware|virtualbox|rdp",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class GPUDeviceEntry:
    """Single Torch-addressable GPU device."""

    index: int
    torch_device: str
    name: str
    vendor: GPUVendor
    backend: GPUBackend
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    gcn_arch: str | None = None
    compute_capability: tuple[int, int] | None = None
    bf16_supported: bool | None = None
    arch_compatible: bool | None = None
    recommended_dtype: Literal["bfloat16", "float16", "float32"] = "float32"

    def to_dict(self) -> dict[str, Any]:
        cc_str = (
            f"{self.compute_capability[0]}.{self.compute_capability[1]}"
            if self.compute_capability is not None
            else None
        )
        return {
            "index": self.index,
            "torch_device": self.torch_device,
            "name": self.name,
            "vendor": self.vendor,
            "backend": self.backend,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "gcn_arch": self.gcn_arch,
            "compute_capability": cc_str,
            "bf16_supported": self.bf16_supported,
            "arch_compatible": self.arch_compatible,
            "recommended_dtype": self.recommended_dtype,
        }


@dataclass(frozen=True, slots=True)
class TorchGPURuntime:
    """Snapshot of the active Python interpreter's PyTorch GPU capabilities."""

    available: bool
    backend: GPUBackend
    vendor: GPUVendor
    device: str
    gpu_name: str | None = None
    device_count: int = 0
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    torch_version: str | None = None
    cuda_version: str | None = None
    hip_version: str | None = None
    gcn_arch: str | None = None
    compute_capability: tuple[int, int] | None = None
    bf16_supported: bool | None = None
    arch_compatible: bool | None = None
    arch_list: tuple[str, ...] = field(default_factory=tuple)
    recommended_dtype: Literal["bfloat16", "float16", "float32"] = "float32"
    devices: tuple[GPUDeviceEntry, ...] = field(default_factory=tuple)
    reason: str = ""

    @property
    def cuda_available(self) -> bool:
        return self.available and self.backend == "cuda"

    @property
    def rocm_available(self) -> bool:
        return self.available and self.backend == "rocm"

    @property
    def directml_available(self) -> bool:
        return self.available and self.backend == "directml"

    def to_dict(self) -> dict[str, Any]:
        cc_str = (
            f"{self.compute_capability[0]}.{self.compute_capability[1]}"
            if self.compute_capability is not None
            else None
        )
        return {
            "available": self.available,
            "backend": self.backend,
            "vendor": self.vendor,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "device_count": self.device_count,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "hip_version": self.hip_version,
            "gcn_arch": self.gcn_arch,
            "compute_capability": cc_str,
            "bf16_supported": self.bf16_supported,
            "arch_compatible": self.arch_compatible,
            "arch_list": list(self.arch_list),
            "recommended_dtype": self.recommended_dtype,
            "cuda_available": self.cuda_available,
            "rocm_available": self.rocm_available,
            "directml_available": self.directml_available,
            "devices": [d.to_dict() for d in self.devices],
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ResolvedDevice:
    """Result of resolving a user/tier device preference against runtime GPU availability."""

    requested: str
    device: str
    backend: GPUBackend
    vendor: GPUVendor
    gpu_name: str | None
    used_cpu_fallback: bool
    fallback_reason: str
    runtime: TorchGPURuntime

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested,
            "device": self.device,
            "backend": self.backend,
            "vendor": self.vendor,
            "gpu_name": self.gpu_name,
            "used_cpu_fallback": self.used_cpu_fallback,
            "fallback_reason": self.fallback_reason,
            "gpu_available": self.runtime.available,
            "cuda_available": self.runtime.cuda_available,
            "rocm_available": self.runtime.rocm_available,
            "directml_available": self.runtime.directml_available,
            "vram_total_mb": self.runtime.vram_total_mb,
            "vram_free_mb": self.runtime.vram_free_mb,
            "torch_version": self.runtime.torch_version,
            "hip_version": self.runtime.hip_version,
            "cuda_version": self.runtime.cuda_version,
            "gcn_arch": self.runtime.gcn_arch,
            "compute_capability": (
                f"{self.runtime.compute_capability[0]}.{self.runtime.compute_capability[1]}"
                if self.runtime.compute_capability is not None
                else None
            ),
            "bf16_supported": self.runtime.bf16_supported,
            "arch_compatible": self.runtime.arch_compatible,
            "recommended_dtype": (
                self.runtime.recommended_dtype if self.backend != "cpu" else "float32"
            ),
            "devices": [d.to_dict() for d in self.runtime.devices],
        }


def _infer_vendor_from_name(name: str) -> GPUVendor:
    lower = (name or "").lower()
    if any(tok in lower for tok in ("amd", "radeon", "instinct", "gfx")):
        return "AMD"
    if any(tok in lower for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "NVIDIA"
    if any(tok in lower for tok in ("intel", "arc", "iris", "uhd")):
        return "Intel"
    return "Unknown"


def format_gpu_backend_label(backend: str, vendor: str = "") -> str:
    """Return a concise human-readable accelerator label."""
    key = (backend or "cpu").strip().lower()
    if key == "rocm":
        return "AMD ROCm"
    if key == "cuda":
        return "NVIDIA CUDA"
    if key == "directml":
        v = (vendor or "").strip()
        return f"{v} DirectML" if v and v not in ("Unknown", "CPU") else "DirectML"
    return "CPU"


def suggest_amd_rocm_arch(gpu_name: str) -> str | None:
    """Map common AMD Radeon/PRO GPU names to their ROCm GFX architecture target."""
    lower = (gpu_name or "").lower()
    if not lower or not any(tok in lower for tok in ("amd", "radeon", "instinct")):
        return None
    # RDNA 4 Navi 44 (gfx1200) — must match RX 9060 before gfx1201 models.
    if re.search(r"\brx\s*9060(?![0-9])", lower):
        return "gfx1200"
    # RDNA 4 Navi 48 (gfx1201)
    if re.search(r"\b(?:r9700|rx\s*9070|ai\s+pro\s+r9700)(?![0-9])", lower):
        return "gfx1201"
    # Ryzen AI Max / Strix Halo (gfx1151)
    if re.search(r"\b(?:8060s|8050s|strix\s*halo|ryzen\s+ai\s+max)(?![0-9])", lower):
        return "gfx1151"
    # RDNA 3 Navi 31 (gfx1100)
    if re.search(r"\b(?:rx\s*7900|w7900|w7800)(?![0-9])", lower):
        return "gfx1100"
    # RDNA 3 Navi 32 (gfx1101)
    if re.search(r"\b(?:rx\s*7800|rx\s*7700|w7700)(?![0-9])", lower):
        return "gfx1101"
    # RDNA 3 Navi 33 (gfx1102)
    if re.search(r"\b(?:rx\s*7600|w7600|w7500)(?![0-9])", lower):
        return "gfx1102"
    return None


def normalize_device_preference(value: str | None) -> str:
    """Normalize a requested inference device string.

    Accepted forms:
    - ``auto`` / ``自动`` / ``None`` / empty -> ``"auto"``
    - ``cpu`` -> ``"cpu"``
    - ``gpu`` -> ``"gpu"`` (any available CUDA, ROCm, or DirectML GPU)
    - ``gpu:<logical_idx>`` -> ``"gpu:<logical_idx>"``
    - ``cuda`` / ``cuda:<idx>`` -> ``"cuda:0"`` / ``"cuda:<idx>"``
    - ``rocm`` / ``rocm:<idx>`` / ``hip`` / ``hip:<idx>`` -> ``"rocm:0"`` / ``"rocm:<idx>"``
    - ``directml`` / ``dml`` -> ``"directml"`` (primary surviving DirectML device)
    - ``directml:<idx>`` / ``dml:<idx>`` / ``privateuseone:<idx>`` -> ``"directml:<idx>"`` (raw)
    """
    if value is None:
        return "auto"
    raw = str(value).strip()
    if not raw:
        return "auto"
    lower = raw.lower()
    if lower in ("auto", "自动"):
        return "auto"
    if lower == "cpu":
        return "cpu"
    if lower == "gpu":
        return "gpu"
    if lower in ("cuda",):
        return "cuda:0"
    if lower in ("rocm", "hip"):
        return "rocm:0"
    if lower in ("directml", "dml"):
        return "directml"

    for prefix, canonical in (
        ("gpu:", "gpu"),
        ("cuda:", "cuda"),
        ("rocm:", "rocm"),
        ("hip:", "rocm"),
        ("directml:", "directml"),
        ("dml:", "directml"),
        ("privateuseone:", "directml"),
    ):
        if lower.startswith(prefix):
            idx = lower[len(prefix) :].strip()
            if idx.isdigit():
                return f"{canonical}:{int(idx)}"
            raise ValueError(
                f"无效的推理设备索引：{value!r}（示例：auto、cpu、gpu、cuda:0、rocm:0）"
            )

    raise ValueError(
        f"不支持的推理设备：{value!r}（可选：auto、cpu、gpu、cuda:0、rocm:0、directml:0）"
    )


def select_torch_dtype_name(
    *,
    backend: str,
    bf16_supported: bool | None = None,
    compute_capability: tuple[int, int] | None = None,
) -> Literal["bfloat16", "float16", "float32"]:
    """Pick a safe Torch inference dtype name for ``backend`` and hardware BF16 capability.

    Pre-Ampere CUDA GPUs (e.g. Turing ``sm_75``: RTX 20xx / T4) lack native BF16 tensor
    cores; fall back to ``float16`` instead of emulated/unsupported ``bfloat16``.
    """
    key = (backend or "cpu").strip().lower()
    if key not in ("cuda", "rocm"):
        return "float32"
    if bf16_supported is True:
        return "bfloat16"
    if bf16_supported is False:
        return "float16"
    if key == "cuda" and compute_capability is not None:
        return "bfloat16" if int(compute_capability[0]) >= 8 else "float16"
    return "bfloat16"


def _probe_arch_list(cuda_api: Any) -> tuple[str, ...]:
    fn = getattr(cuda_api, "get_arch_list", None)
    if not callable(fn):
        return ()
    try:
        raw = fn()
        return tuple(str(x).strip().lower() for x in (raw or ()) if str(x).strip())
    except Exception:
        return ()


def _cuda_arch_matches(cc: tuple[int, int], arch_list: tuple[str, ...]) -> bool:
    """Return True if ``arch_list`` covers CUDA compute capability ``cc`` (incl. ``a`` suffix)."""
    maj_min = f"{cc[0]}{cc[1]}"
    valid_tags = {
        f"sm_{maj_min}",
        f"sm_{maj_min}a",
        f"compute_{maj_min}",
        f"compute_{maj_min}a",
    }
    return any(entry in valid_tags for entry in arch_list)


def _probe_device_capability_and_dtype(
    cuda_api: Any,
    props: Any,
    backend: GPUBackend,
    idx: int,
    gcn_arch: str | None,
    arch_list: tuple[str, ...],
) -> tuple[
    tuple[int, int] | None,
    bool | None,
    bool | None,
    Literal["bfloat16", "float16", "float32"],
]:
    cc: tuple[int, int] | None = None
    if props is not None:
        maj = getattr(props, "major", None)
        mino = getattr(props, "minor", None)
        if isinstance(maj, int) and isinstance(mino, int) and maj > 0:
            cc = (maj, mino)
    if cc is None:
        cap_fn = getattr(cuda_api, "get_device_capability", None)
        if callable(cap_fn):
            try:
                raw_cap = cap_fn(idx)
                if (
                    isinstance(raw_cap, (tuple, list))
                    and len(raw_cap) == 2
                    and isinstance(raw_cap[0], int)
                    and isinstance(raw_cap[1], int)
                    and raw_cap[0] > 0
                ):
                    cc = (raw_cap[0], raw_cap[1])
            except Exception:
                pass

    bf16_ok: bool | None = None
    bf16_fn = getattr(cuda_api, "is_bf16_supported", None)
    if callable(bf16_fn):
        try:
            bf16_ok = bool(bf16_fn(including_emulation=False))
        except TypeError:
            # Older PyTorch lacks including_emulation kwarg; on CUDA < sm_80 is_bf16_supported
            # may still report False, or guard explicitly with cc[0] >= 8.
            try:
                raw_bf16 = bool(bf16_fn())
                if backend == "cuda" and cc is not None:
                    bf16_ok = raw_bf16 and cc[0] >= 8
                else:
                    bf16_ok = raw_bf16
            except Exception:
                bf16_ok = None
        except Exception:
            bf16_ok = None
    if bf16_ok is None and backend == "cuda" and cc is not None:
        bf16_ok = cc[0] >= 8

    arch_ok: bool | None = None
    if backend == "cuda" and cc is not None and arch_list:
        arch_ok = _cuda_arch_matches(cc, arch_list)
    elif backend == "rocm" and gcn_arch and arch_list:
        gfx_entries = tuple(a.split(":", 1)[0] for a in arch_list if a.startswith("gfx"))
        if gfx_entries:
            arch_ok = gcn_arch.lower().split(":", 1)[0] in gfx_entries

    rec_dtype = select_torch_dtype_name(
        backend=backend,
        bf16_supported=bf16_ok,
        compute_capability=cc,
    )
    return cc, bf16_ok, arch_ok, rec_dtype


def _probe_cuda_or_rocm(
    torch_mod: Any,
) -> tuple[list[GPUDeviceEntry], GPUBackend | None, str | None, str | None, tuple[str, ...]]:
    version_obj = getattr(torch_mod, "version", None)
    hip_ver = getattr(version_obj, "hip", None)
    cuda_ver = getattr(version_obj, "cuda", None)
    hip_str = str(hip_ver) if hip_ver else None
    cuda_str = str(cuda_ver) if cuda_ver else None

    cuda_api = getattr(torch_mod, "cuda", None)
    if cuda_api is None:
        return [], None, cuda_str, hip_str, ()
    try:
        if not bool(cuda_api.is_available()):
            return [], None, cuda_str, hip_str, ()
        count = int(cuda_api.device_count())
    except Exception:
        return [], None, cuda_str, hip_str, ()

    if count <= 0:
        return [], None, cuda_str, hip_str, ()

    arch_list = _probe_arch_list(cuda_api)
    entries: list[GPUDeviceEntry] = []
    detected_backend: GPUBackend | None = None
    for idx in range(count):
        try:
            name = str(cuda_api.get_device_name(idx) or f"GPU {idx}").strip()
        except Exception:
            name = f"GPU {idx}"

        is_amd = bool(hip_str) or _infer_vendor_from_name(name) == "AMD"
        backend: GPUBackend = "rocm" if is_amd else "cuda"
        vendor: GPUVendor = "AMD" if is_amd else _infer_vendor_from_name(name)
        if vendor == "Unknown":
            vendor = "AMD" if is_amd else "NVIDIA"
        if detected_backend is None:
            detected_backend = backend

        total_mb: int | None = None
        free_mb: int | None = None
        gcn_arch: str | None = None
        props: Any = None

        try:
            props = cuda_api.get_device_properties(idx)
            total_bytes = int(getattr(props, "total_memory", 0) or 0)
            if total_bytes > 0:
                total_mb = total_bytes // (1024 * 1024)
            raw_gcn = getattr(props, "gcnArchName", None)
            if raw_gcn:
                gcn_arch = str(raw_gcn).split(":", 1)[0].strip() or None
        except Exception:
            pass

        try:
            mem_info = getattr(cuda_api, "mem_get_info", None)
            if callable(mem_info):
                free_bytes, total_bytes_mi = mem_info(idx)
                free_mb = int(free_bytes) // (1024 * 1024)
                if total_mb is None and int(total_bytes_mi) > 0:
                    total_mb = int(total_bytes_mi) // (1024 * 1024)
        except Exception:
            pass

        cc, bf16_ok, arch_ok, rec_dtype = _probe_device_capability_and_dtype(
            cuda_api, props, backend, idx, gcn_arch, arch_list
        )

        entries.append(
            GPUDeviceEntry(
                index=idx,
                torch_device=f"cuda:{idx}",
                name=name,
                vendor=vendor,
                backend=backend,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                gcn_arch=gcn_arch,
                compute_capability=cc,
                bf16_supported=bf16_ok,
                arch_compatible=arch_ok,
                recommended_dtype=rec_dtype,
            )
        )

    return entries, detected_backend, cuda_str, hip_str, arch_list


def _probe_directml(directml_mod: Any) -> list[GPUDeviceEntry]:
    if directml_mod is None:
        return []
    try:
        if not bool(directml_mod.is_available()):
            return []
        count = int(directml_mod.device_count())
    except Exception:
        return []

    if count <= 0:
        return []

    entries: list[GPUDeviceEntry] = []
    for idx in range(count):
        try:
            name = str(directml_mod.device_name(idx) or f"DirectML GPU {idx}").strip()
        except Exception:
            name = f"DirectML GPU {idx}"
        if _VIRTUAL_NAME_RE.search(name):
            continue
        vendor = _infer_vendor_from_name(name)
        entries.append(
            GPUDeviceEntry(
                index=idx,
                torch_device=f"privateuseone:{idx}",
                name=name,
                vendor=vendor,
                backend="directml",
            )
        )

    # Prefer AMD / NVIDIA discrete adapters before integrated Intel adapters.
    priority = {"AMD": 0, "NVIDIA": 0, "Intel": 1, "Unknown": 2, "CPU": 3}
    entries.sort(key=lambda e: (priority.get(e.vendor, 2), e.index))
    return entries


def invalidate_gpu_runtime_cache() -> None:
    """Clear the cached process-level PyTorch GPU runtime snapshot."""
    global _CACHED_GPU_RUNTIME
    with _GPU_RUNTIME_CACHE_LOCK:
        _CACHED_GPU_RUNTIME = None


def detect_torch_gpu_runtime(
    *,
    refresh: bool = False,
    torch_module: Any = _SENTINEL,
    directml_module: Any = _SENTINEL,
) -> TorchGPURuntime:
    """Inspect PyTorch GPU backends (NVIDIA CUDA, AMD ROCm/HIP, and DirectML fallback)."""
    global _CACHED_GPU_RUNTIME
    use_cache = torch_module is _SENTINEL and directml_module is _SENTINEL
    if use_cache and not refresh:
        with _GPU_RUNTIME_CACHE_LOCK:
            if _CACHED_GPU_RUNTIME is not None:
                return _CACHED_GPU_RUNTIME

    runtime = _detect_torch_gpu_runtime_uncached(
        torch_module=torch_module,
        directml_module=directml_module,
    )
    if use_cache:
        with _GPU_RUNTIME_CACHE_LOCK:
            _CACHED_GPU_RUNTIME = runtime
    return runtime


def _detect_torch_gpu_runtime_uncached(
    *,
    torch_module: Any = _SENTINEL,
    directml_module: Any = _SENTINEL,
) -> TorchGPURuntime:
    if torch_module is _SENTINEL:
        try:
            torch_mod: Any = importlib.import_module("torch")
        except Exception:
            return TorchGPURuntime(
                available=False,
                backend="cpu",
                vendor="CPU",
                device="cpu",
                reason="当前环境尚未安装 PyTorch，仅可使用 CPU。",
            )
    else:
        torch_mod = torch_module
        if torch_mod is None:
            return TorchGPURuntime(
                available=False,
                backend="cpu",
                vendor="CPU",
                device="cpu",
                reason="当前环境尚未安装 PyTorch，仅可使用 CPU。",
            )

    torch_ver = str(getattr(torch_mod, "__version__", "") or "") or None
    entries, backend, cuda_str, hip_str, arch_list = _probe_cuda_or_rocm(torch_mod)

    if entries and backend is not None:
        primary = entries[0]
        return TorchGPURuntime(
            available=True,
            backend=backend,
            vendor=primary.vendor,
            device=primary.torch_device,
            gpu_name=primary.name,
            device_count=len(entries),
            vram_total_mb=primary.vram_total_mb,
            vram_free_mb=primary.vram_free_mb,
            torch_version=torch_ver,
            cuda_version=cuda_str,
            hip_version=hip_str,
            gcn_arch=primary.gcn_arch,
            compute_capability=primary.compute_capability,
            bf16_supported=primary.bf16_supported,
            arch_compatible=primary.arch_compatible,
            arch_list=arch_list,
            recommended_dtype=primary.recommended_dtype,
            devices=tuple(entries),
            reason="",
        )

    # Secondary fallback: torch-directml (guarded against ABI/DLL mismatches).
    if directml_module is _SENTINEL:
        try:
            dml_mod: Any = importlib.import_module("torch_directml")
        except Exception:
            dml_mod = None
    else:
        dml_mod = directml_module

    dml_entries = _probe_directml(dml_mod)
    if dml_entries:
        primary = dml_entries[0]
        return TorchGPURuntime(
            available=True,
            backend="directml",
            vendor=primary.vendor,
            device=primary.torch_device,
            gpu_name=primary.name,
            device_count=len(dml_entries),
            torch_version=torch_ver,
            cuda_version=cuda_str,
            hip_version=hip_str,
            devices=tuple(dml_entries),
            reason="",
        )

    if hip_str:
        reason = f"检测到 ROCm 版 PyTorch（HIP {hip_str}），但未发现可用 AMD GPU。"
    elif cuda_str:
        reason = f"检测到 CUDA 版 PyTorch（CUDA {cuda_str}），但未发现可用 NVIDIA GPU。"
    else:
        reason = (
            f"当前 PyTorch（{torch_ver or 'unknown'}）为纯 CPU 版本，"
            "未启用 NVIDIA CUDA 或 AMD ROCm GPU 加速。"
        )
    return TorchGPURuntime(
        available=False,
        backend="cpu",
        vendor="CPU",
        device="cpu",
        torch_version=torch_ver,
        cuda_version=cuda_str,
        hip_version=hip_str,
        reason=reason,
    )


def resolve_inference_device(
    preference: str | None = "auto",
    *,
    fallback_to_cpu: bool = True,
    runtime: TorchGPURuntime | None = None,
) -> ResolvedDevice:
    """Resolve ``preference`` into a concrete Torch device with optional safe CPU fallback."""
    normalized = normalize_device_preference(preference)
    rt = runtime if runtime is not None else detect_torch_gpu_runtime()

    if normalized == "cpu":
        return ResolvedDevice(
            requested=normalized,
            device="cpu",
            backend="cpu",
            vendor="CPU",
            gpu_name=None,
            used_cpu_fallback=False,
            fallback_reason="",
            runtime=rt,
        )

    if normalized == "auto":
        if rt.available:
            return ResolvedDevice(
                requested=normalized,
                device=rt.device,
                backend=rt.backend,
                vendor=rt.vendor,
                gpu_name=rt.gpu_name,
                used_cpu_fallback=False,
                fallback_reason="",
                runtime=rt,
            )
        return ResolvedDevice(
            requested=normalized,
            device="cpu",
            backend="cpu",
            vendor="CPU",
            gpu_name=None,
            used_cpu_fallback=False,
            fallback_reason=rt.reason,
            runtime=rt,
        )

    matched: GPUDeviceEntry | None = None
    error_reason = rt.reason or "当前环境没有可用的 GPU（支持 NVIDIA CUDA 与 AMD ROCm）"

    if normalized == "gpu":
        if rt.available and rt.devices:
            matched = rt.devices[0]
    elif normalized.startswith("gpu:"):
        req_idx = int(normalized.split(":", 1)[1])
        # Logical index into surviving prioritized rt.devices (handles filtered virtual adapters).
        if 0 <= req_idx < len(rt.devices):
            matched = rt.devices[req_idx]
        if matched is None and rt.available:
            error_reason = (
                f"请求的 GPU 设备 {normalized} 不存在（当前检测到 {rt.device_count} 张卡）"
            )
    elif normalized.startswith("cuda:"):
        req_idx = int(normalized.split(":", 1)[1])
        # PyTorch ROCm also addresses AMD GPUs via cuda:<index>.
        matched = next(
            (d for d in rt.devices if d.backend in ("cuda", "rocm") and d.index == req_idx),
            None,
        )
        if matched is None and rt.available:
            error_reason = f"请求的设备 {normalized} 不可用（当前后端：{rt.backend}）"
    elif normalized.startswith("rocm:"):
        req_idx = int(normalized.split(":", 1)[1])
        matched = next(
            (d for d in rt.devices if d.backend == "rocm" and d.index == req_idx),
            None,
        )
        if matched is None:
            error_reason = (
                f"请求的 AMD ROCm 设备 {normalized} 不可用；"
                f"{rt.reason or f'当前后端为 {rt.backend}'}"
            )
    elif normalized == "directml":
        matched = next((d for d in rt.devices if d.backend == "directml"), None)
        if matched is None:
            error_reason = "请求的 DirectML 设备不可用。"
    elif normalized.startswith("directml:"):
        req_idx = int(normalized.split(":", 1)[1])
        matched = next(
            (d for d in rt.devices if d.backend == "directml" and d.index == req_idx),
            None,
        )
        if matched is None:
            error_reason = f"请求的 DirectML 设备 {normalized} 不可用。"

    if matched is not None:
        return ResolvedDevice(
            requested=normalized,
            device=matched.torch_device,
            backend=matched.backend,
            vendor=matched.vendor,
            gpu_name=matched.name,
            used_cpu_fallback=False,
            fallback_reason="",
            runtime=rt,
        )

    if fallback_to_cpu:
        return ResolvedDevice(
            requested=normalized,
            device="cpu",
            backend="cpu",
            vendor="CPU",
            gpu_name=None,
            used_cpu_fallback=True,
            fallback_reason=error_reason,
            runtime=rt,
        )

    raise RuntimeError(
        f"无法切换到 GPU 推理设备（{normalized}）：{error_reason}。"
        "请确认已安装匹配的 NVIDIA CUDA 或 AMD ROCm 版 PyTorch 并检查显卡驱动。"
    )


def clear_torch_gpu_cache(*, torch_module: Any = _SENTINEL) -> None:
    """Run Python GC and release cached GPU allocator memory (CUDA & ROCm)."""
    gc.collect()
    try:
        torch_mod = (
            importlib.import_module("torch") if torch_module is _SENTINEL else torch_module
        )
        if torch_mod is not None:
            cuda_api = getattr(torch_mod, "cuda", None)
            if cuda_api is not None and bool(cuda_api.is_available()):
                cuda_api.empty_cache()
    except Exception:
        pass


@contextlib.contextmanager
def rocm_conv_inference_context(
    backend: str,
    *,
    torch_module: Any = _SENTINEL,
) -> Iterator[None]:
    """Temporarily disable MIOpen (``torch.backends.cudnn.enabled``) for ROCm conv inference.

    On AMD ROCm (e.g. RDNA4 ``gfx1201``), MIOpen workspace=0 warnings can cause
    a 17x-46x slowdown on OpenVoice/MeloTTS inference. Set
    ``OPENVTS_ROCM_USE_MIOPEN=1`` to opt back in to MIOpen.
    """
    if (
        (backend or "").strip().lower() != "rocm"
        or os.environ.get("OPENVTS_ROCM_USE_MIOPEN", "").strip().lower()
        in ("1", "true", "yes", "on")
    ):
        yield
        return

    if torch_module is _SENTINEL:
        try:
            torch_mod: Any = importlib.import_module("torch")
        except Exception:
            yield
            return
    else:
        torch_mod = torch_module

    if torch_mod is None:
        yield
        return

    cudnn = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
    if cudnn is None or not hasattr(cudnn, "enabled"):
        yield
        return

    flags_fn = getattr(cudnn, "flags", None)
    if callable(flags_fn):
        with flags_fn(enabled=False):
            yield
        return

    prev_enabled = cudnn.enabled
    cudnn.enabled = False
    try:
        yield
    finally:
        cudnn.enabled = prev_enabled


def _parse_cuda_device_index(device: str | None) -> int | None:
    """Parse a CUDA/ROCm device index (``cuda:N`` / ``rocm:N`` / ``hip:N``), or ``None``."""
    raw = (device or "").strip().lower()
    if not raw:
        return None
    if raw in ("cuda", "rocm", "hip"):
        return 0
    for prefix in ("cuda:", "rocm:", "hip:"):
        if raw.startswith(prefix):
            idx_str = raw[len(prefix) :].strip()
            if idx_str.isdigit():
                return int(idx_str)
            return None
    return None


@contextlib.contextmanager
def torch_cuda_device_context(
    device: str,
    *,
    torch_module: Any = _SENTINEL,
) -> Iterator[None]:
    """Select the explicit CUDA/ROCm device index for the block and restore afterward.

    Safe no-op on CPU/DirectML or when PyTorch CUDA is unavailable.
    """
    idx = _parse_cuda_device_index(device)
    if idx is None:
        yield
        return

    if torch_module is _SENTINEL:
        try:
            torch_mod: Any = importlib.import_module("torch")
        except Exception:
            yield
            return
    else:
        torch_mod = torch_module

    if torch_mod is None:
        yield
        return
    cuda_api = getattr(torch_mod, "cuda", None)
    if cuda_api is None or not bool(getattr(cuda_api, "is_available", lambda: False)()):
        yield
        return

    current_fn = getattr(cuda_api, "current_device", None)
    set_fn = getattr(cuda_api, "set_device", None)
    if callable(current_fn) and callable(set_fn):
        prev_idx: int | None = None
        try:
            prev_idx = int(current_fn())
        except Exception:
            prev_idx = None
        switched = prev_idx is None or prev_idx != idx
        if switched:
            set_fn(idx)
        try:
            yield
        finally:
            if switched and prev_idx is not None:
                with contextlib.suppress(Exception):
                    set_fn(prev_idx)
        return

    device_ctx_fn = getattr(cuda_api, "device", None)
    if callable(device_ctx_fn):
        with device_ctx_fn(idx):
            yield
        return

    yield


def get_shared_cuda_stream_context(device: str, *, torch_module: Any = _SENTINEL) -> Any:
    """Return a ``torch.cuda.stream(...)`` context backed by a process-global stream.

    Reusing one CUDA/ROCm stream per device prevents per-model stream GEMM
    workspaces (observed ~76 MB/cycle on AMD RDNA4 ``gfx1201``) from leaking
    linearly across CosyVoice2 reloads.
    """
    if torch_module is _SENTINEL:
        try:
            torch_mod: Any = importlib.import_module("torch")
        except Exception:
            return contextlib.nullcontext()
    else:
        torch_mod = torch_module
    if torch_mod is None:
        return contextlib.nullcontext()
    cuda_api = getattr(torch_mod, "cuda", None)
    if cuda_api is None or not bool(getattr(cuda_api, "is_available", lambda: False)()):
        return contextlib.nullcontext()
    stream_cls = getattr(cuda_api, "Stream", None)
    stream_ctx_fn = getattr(cuda_api, "stream", None)
    if stream_cls is None or not callable(stream_ctx_fn):
        return contextlib.nullcontext()

    key = (device or "cuda:0").strip().lower()
    if key in ("cuda", "rocm", "hip"):
        key = "cuda:0"
    elif key.startswith("rocm:"):
        key = "cuda:" + key[5:]
    elif key.startswith("hip:"):
        key = "cuda:" + key[4:]
    with _SHARED_CUDA_STREAM_LOCK:
        stream = _SHARED_CUDA_STREAMS.get(key)
        if stream is None:
            stream = stream_cls(torch_mod.device(key))
            _SHARED_CUDA_STREAMS[key] = stream
    return stream_ctx_fn(stream)


__all__ = [
    "GLOBAL_TTS_ENGINE_LOCK",
    "GPUBackend",
    "GPUDeviceEntry",
    "GPUVendor",
    "ResolvedDevice",
    "TorchGPURuntime",
    "clear_torch_gpu_cache",
    "detect_torch_gpu_runtime",
    "format_gpu_backend_label",
    "get_shared_cuda_stream_context",
    "invalidate_gpu_runtime_cache",
    "normalize_device_preference",
    "resolve_inference_device",
    "rocm_conv_inference_context",
    "suggest_amd_rocm_arch",
    "torch_cuda_device_context",
]
