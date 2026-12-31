"""64-bit hardware and discrete GPU detection (stdlib + ctypes only).

Uses native Windows DXGI (``CreateDXGIFactory1`` -> ``IDXGIAdapter1::GetDesc1``)
to read 64-bit ``DedicatedVideoMemory`` without the 4 GB ``uint32`` overflow of
``Win32_VideoController.AdapterRAM``. Filters out software, virtual, and remote
display adapters and provides honest local voice-tier recommendations.

On non-Windows platforms this module degrades safely without raising errors.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DXGI_ADAPTER_FLAG_REMOTE = 1
DXGI_ADAPTER_FLAG_SOFTWARE = 2
DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002 as signed LONG

DISCRETE_MIN_VRAM_MB = 2048
MEDIUM_GPU_MIN_VRAM_MB = 4096
ENHANCED_GPU_MIN_VRAM_MB = 6144
ZIPVOICE_CPU_MIN_CORES = 4
ZIPVOICE_CPU_MIN_RAM_MB = 8192

# 4-tier hardware hard gates (DXGI reported MiB; xhigh uses CPU RAM baseline, no VRAM gate)
TIER_MEDIUM_MIN_VRAM_MB = 3584
TIER_HIGH_MIN_VRAM_MB = 4609
TIER_XHIGH_MIN_VRAM_MB = 0
TIER_XHIGH_MIN_RAM_MB = 8192
HARDWARE_TIER_GATE_OVERRIDE_ENV = "OPENVTS_IGNORE_HARDWARE_TIER_GATE"

_SUPPORTED_AMD_ROCM_ARCHES = frozenset(
    {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201"}
)
_TIER_GATE_ORDER: tuple[str, ...] = ("low", "medium", "high", "xhigh")

_NVIDIA_EXCLUDED_RE = re.compile(
    r"\bgtx\b"
    r"|\bgt\s*\d{3,4}\b"
    r"|\bmx\s*\d{3}\b"
    r"|\bquadro\s+[pmk]\d+\b"
    r"|\btesla\s+(?:p\d+|v\d+|k\d+|m\d+)\b"
    r"|\btitan\s+(?:x|xp|v|k|black|z)\b"
)
_NVIDIA_SUPPORTED_RE = re.compile(
    r"\brtx\s*(?:20|30|40|50)\d{2}\b"
    r"|\bquadro\s+rtx\b"
    r"|\brtx\s+a\d{3,4}\b"
    r"|\brtx\s+pro\b"
    r"|\brtx\s+\d{3,4}\s*(?:ada|blackwell)\b"
    r"|\btitan\s+rtx\b"
    r"|\btesla\s+t4\b"
    r"|\bl40s?\b"
    r"|\bl4\b"
    r"|\b(?:a2|a10g?|a16|a30|a40|a100|h100|h200|b100|b200|gb200)\b"
)

VENDOR_NAMES: dict[int, str] = {
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x1022: "AMD",
    0x8086: "Intel",
    0x1414: "Microsoft",
    0x15AD: "VMware",
    0x1AB8: "Parallels",
    0x80EE: "VirtualBox",
    0x1AF4: "VirtIO",
    0x1234: "QEMU",
    0x5853: "Xen",
    0x5143: "Qualcomm",
    0x106B: "Apple",
}

_VIRTUAL_ADAPTER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("microsoft_basic_render", re.compile(r"microsoft\s+basic\s+render|basic\s+render\s+driver")),
    ("oray", re.compile(r"oray|sunlogin|向日葵")),
    ("gameviewer", re.compile(r"gameviewer")),
    ("parsec", re.compile(r"parsec")),
    ("virtual", re.compile(r"virtual")),
    ("rdp", re.compile(r"\brdp|remote\s+display|remote\s+desktop")),
    ("vmware", re.compile(r"vmware")),
    ("virtualbox", re.compile(r"virtualbox|\bvbox\b")),
    ("citrix", re.compile(r"citrix")),
    ("mirage", re.compile(r"mirage")),
    ("spacedesk", re.compile(r"spacedesk")),
    ("teamviewer", re.compile(r"teamviewer")),
    ("anydesk", re.compile(r"anydesk")),
    ("todesk", re.compile(r"todesk")),
    ("rustdesk", re.compile(r"rustdesk")),
    ("luminoncore", re.compile(r"luminoncore")),
    ("iddsample", re.compile(r"iddsample")),
    ("superdisplay", re.compile(r"superdisplay")),
    ("duet_display", re.compile(r"duet\s+display")),
    ("splashtop", re.compile(r"splashtop")),
    ("hyper_v", re.compile(r"hyper-v")),
    ("displaylink", re.compile(r"displaylink")),
    ("indirect_display", re.compile(r"indirect\s+display")),
    ("parallels", re.compile(r"parallels")),
)

_INTEL_IGPU_RE = re.compile(r"\b(uhd|hd\s+graphics|iris|xe\s+graphics)\b")
_INTEL_ARC_DISCRETE_RE = re.compile(r"\barc\b.*\b[ab]\d{3}\b|\barc\b.*\bpro\b")
_AMD_APU_RE = re.compile(
    r"\bradeon(?:\(tm\))?\s+(?:graphics|vega\s*\d+|(?:6|7|8)\d0m)\b"
)
_AMD_DISCRETE_RE = re.compile(
    r"\bradeon\b.*\b(?:rx|pro|ai\s+pro|instinct|vii|w\d{4}|r\d{4})\b"
)
_PCI_VEN_RE = re.compile(r"VEN_([0-9A-Fa-f]{4})")
_PCI_DEV_RE = re.compile(r"DEV_([0-9A-Fa-f]{4})")

_DISPLAY_CLASS_REG_KEY = (
    r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
)


@dataclass(frozen=True, slots=True)
class RawAdapterDescriptor:
    """Raw adapter record read from DXGI, registry fallback, or test injection."""

    name: str
    vendor_id: int = 0
    device_id: int = 0
    dedicated_vram_bytes: int = 0
    dedicated_system_memory_bytes: int = 0
    shared_system_memory_bytes: int = 0
    flags: int = 0
    luid: tuple[int, int] | None = None


def classify_vendor(vendor_id: int, name: str) -> str:
    """Resolve a human-readable GPU vendor name from PCI vendor ID or adapter name."""
    mapped = VENDOR_NAMES.get(int(vendor_id) & 0xFFFF)
    if mapped:
        return mapped
    lower = (name or "").lower()
    if any(tok in lower for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "NVIDIA"
    if any(tok in lower for tok in ("amd", "radeon", "ati ")):
        return "AMD"
    if any(tok in lower for tok in ("intel", "uhd", "iris", "arc ")):
        return "Intel"
    if "microsoft" in lower:
        return "Microsoft"
    if "vmware" in lower:
        return "VMware"
    if "virtualbox" in lower or "vbox" in lower:
        return "VirtualBox"
    return "Unknown"


def detect_virtual_filter_reason(name: str, vendor_id: int, flags: int) -> str | None:
    """Return a non-empty filter reason when an adapter is software, remote, or virtual."""
    if int(flags) & DXGI_ADAPTER_FLAG_SOFTWARE:
        return "dxgi_software_flag"
    if int(flags) & DXGI_ADAPTER_FLAG_REMOTE:
        return "dxgi_remote_flag"
    if (int(vendor_id) & 0xFFFF) in {0x1414, 0x15AD, 0x1AB8, 0x80EE, 0x1AF4, 0x1234, 0x5853}:
        return "virtual_vendor_id"
    lower = (name or "").strip().lower()
    for reason, pattern in _VIRTUAL_ADAPTER_PATTERNS:
        if pattern.search(lower):
            return f"name:{reason}"
    return None


def is_discrete_gpu(
    name: str,
    vendor: str,
    dedicated_vram_mb: int,
    is_virtual_filtered: bool,
) -> bool:
    """Classify whether an adapter is a real discrete GPU."""
    if is_virtual_filtered:
        return False
    if int(dedicated_vram_mb) < DISCRETE_MIN_VRAM_MB:
        return False
    lower = (name or "").strip().lower()
    if vendor == "Intel":
        if _INTEL_IGPU_RE.search(lower):
            return False
        if "arc" in lower and not _INTEL_ARC_DISCRETE_RE.search(lower):
            return int(dedicated_vram_mb) >= 4096
        return not ("graphics" in lower and "arc" not in lower)
    if vendor == "AMD":
        if _AMD_DISCRETE_RE.search(lower):
            return True
        return not _AMD_APU_RE.search(lower)
    return vendor not in {
        "Microsoft",
        "VMware",
        "VirtualBox",
        "Parallels",
        "VirtIO",
        "QEMU",
        "Xen",
    }


def classify_adapter(raw: RawAdapterDescriptor) -> dict[str, Any]:
    """Convert a raw DXGI/fallback descriptor into the public JSON-ready dict."""
    name = (raw.name or "").strip()
    vendor_id = int(raw.vendor_id) & 0xFFFF
    device_id = int(raw.device_id) & 0xFFFF
    vram_bytes = max(0, int(raw.dedicated_vram_bytes))
    shared_bytes = max(0, int(raw.shared_system_memory_bytes))
    vram_mb = vram_bytes // (1024 * 1024)
    shared_mb = shared_bytes // (1024 * 1024)
    vendor = classify_vendor(vendor_id, name)
    filter_reason = detect_virtual_filter_reason(name, vendor_id, raw.flags)
    is_virtual = filter_reason is not None
    discrete = is_discrete_gpu(name, vendor, vram_mb, is_virtual)
    return {
        "name": name,
        "vendor": vendor,
        "vendor_id": f"0x{vendor_id:04X}",
        "device_id": f"0x{device_id:04X}",
        "dedicated_vram_mb": int(vram_mb),
        "dedicated_vram_bytes": int(vram_bytes),
        "shared_system_memory_mb": int(shared_mb),
        "flags": int(raw.flags),
        "is_discrete": bool(discrete),
        "is_virtual_filtered": bool(is_virtual),
        "filter_reason": filter_reason,
    }


def _dedupe_raw_adapters(adapters: Sequence[RawAdapterDescriptor]) -> list[RawAdapterDescriptor]:
    """Deduplicate DXGI adapter records that share the same non-zero AdapterLuid."""
    seen_luids: set[tuple[int, int]] = set()
    result: list[RawAdapterDescriptor] = []
    for adapter in adapters:
        luid = adapter.luid
        if luid is not None and luid != (0, 0):
            if luid in seen_luids:
                continue
            seen_luids.add(luid)
        result.append(adapter)
    return result


def enumerate_dxgi_adapters() -> list[RawAdapterDescriptor]:
    """Enumerate display adapters via native Windows DXGI using 64-bit VRAM sizes."""
    if os.name != "nt":
        return []
    from ctypes import wintypes

    class _LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class _DXGIAdapterDesc1(ctypes.Structure):
        _fields_ = [
            ("Description", wintypes.WCHAR * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
            ("Flags", wintypes.UINT),
        ]

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    iid_factory1 = _GUID(
        0x770AAE78,
        0xF26F,
        0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )

    dxgi = ctypes.WinDLL("dxgi")
    create_factory = dxgi.CreateDXGIFactory1
    create_factory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    create_factory.restype = ctypes.c_long

    factory = ctypes.c_void_p()
    hr = int(create_factory(ctypes.byref(iid_factory1), ctypes.byref(factory)))
    if hr < 0 or not factory.value:
        raise OSError(f"CreateDXGIFactory1 failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")

    release_proto = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)
    enum_proto = ctypes.WINFUNCTYPE(
        ctypes.c_long,
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
    )
    get_desc1_proto = ctypes.WINFUNCTYPE(
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.POINTER(_DXGIAdapterDesc1),
    )

    factory_vtbl = ctypes.cast(
        ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
        ctypes.POINTER(ctypes.c_void_p),
    )
    factory_release = release_proto(factory_vtbl[2])
    enum_adapters1 = enum_proto(factory_vtbl[12])

    collected: list[RawAdapterDescriptor] = []
    try:
        index = 0
        while index < 64:
            adapter = ctypes.c_void_p()
            ehr = int(enum_adapters1(factory, index, ctypes.byref(adapter)))
            if ehr == DXGI_ERROR_NOT_FOUND:
                break
            if ehr < 0:
                raise OSError(
                    f"IDXGIAdapter1::EnumAdapters1 failed with HRESULT 0x{ehr & 0xFFFFFFFF:08X}"
                )
            if not adapter.value:
                break
            adapter_vtbl = ctypes.cast(
                ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            adapter_release = release_proto(adapter_vtbl[2])
            get_desc1 = get_desc1_proto(adapter_vtbl[10])
            try:
                desc = _DXGIAdapterDesc1()
                dhr = int(get_desc1(adapter, ctypes.byref(desc)))
                if dhr >= 0:
                    collected.append(
                        RawAdapterDescriptor(
                            name=str(desc.Description or "").strip(),
                            vendor_id=int(desc.VendorId),
                            device_id=int(desc.DeviceId),
                            dedicated_vram_bytes=int(desc.DedicatedVideoMemory),
                            dedicated_system_memory_bytes=int(desc.DedicatedSystemMemory),
                            shared_system_memory_bytes=int(desc.SharedSystemMemory),
                            flags=int(desc.Flags),
                            luid=(int(desc.AdapterLuid.LowPart), int(desc.AdapterLuid.HighPart)),
                        )
                    )
            finally:
                adapter_release(adapter)
            index += 1
    finally:
        factory_release(factory)

    return _dedupe_raw_adapters(collected)


def _reg_value_to_int(value: Any) -> int:
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, (bytes, bytearray)) and len(value) in (4, 8):
        return int.from_bytes(value, byteorder="little", signed=False)
    return 0


def enumerate_registry_gpu_adapters() -> list[RawAdapterDescriptor]:
    """Windows fallback reading 64-bit ``HardwareInformation.qwMemorySize`` from registry."""
    if os.name != "nt":
        return []
    import winreg

    adapters: list[RawAdapterDescriptor] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_REG_KEY)
    except OSError:
        return []
    with root:
        for i in range(64):
            try:
                sub_name = winreg.EnumKey(root, i)
            except OSError:
                break
            if not (len(sub_name) == 4 and sub_name.isdigit()):
                continue
            try:
                sub_key = winreg.OpenKey(root, sub_name)
            except OSError:
                continue
            with sub_key:
                try:
                    desc, _ = winreg.QueryValueEx(sub_key, "DriverDesc")
                except OSError:
                    continue
                name = str(desc or "").strip()
                if not name:
                    continue
                vram_bytes = 0
                for field in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                    try:
                        val, _ = winreg.QueryValueEx(sub_key, field)
                    except OSError:
                        continue
                    vram_bytes = _reg_value_to_int(val)
                    if vram_bytes > 0:
                        break
                vendor_id = 0
                device_id = 0
                try:
                    match_id, _ = winreg.QueryValueEx(sub_key, "MatchingDeviceId")
                    text = str(match_id or "")
                    vm = _PCI_VEN_RE.search(text)
                    dm = _PCI_DEV_RE.search(text)
                    if vm:
                        vendor_id = int(vm.group(1), 16)
                    if dm:
                        device_id = int(dm.group(1), 16)
                except OSError:
                    pass
                adapters.append(
                    RawAdapterDescriptor(
                        name=name,
                        vendor_id=vendor_id,
                        device_id=device_id,
                        dedicated_vram_bytes=vram_bytes,
                    )
                )
    return adapters


def detect_cpu_cores() -> int:
    """Return logical CPU core count (at least 1)."""
    return max(1, int(os.cpu_count() or 1))


def detect_total_ram_mb() -> int:
    """Return total physical memory in MiB without third-party dependencies."""
    if os.name == "nt":
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            fn = kernel32.GlobalMemoryStatusEx
            fn.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
            fn.restype = wintypes.BOOL
            if fn(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
        except Exception:
            return 0
        return 0
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return (page_size * phys_pages) // (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def is_hardware_tier_gate_overridden(ignore_gate: bool | None = None) -> bool:
    """Return True when the developer override env var bypasses hardware tier gating."""
    if ignore_gate is not None:
        return bool(ignore_gate)
    return os.environ.get(HARDWARE_TIER_GATE_OVERRIDE_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _get_amd_rocm_arch(gpu_name: str) -> str | None:
    from openvts_live.tts.gpu_runtime import suggest_amd_rocm_arch

    return suggest_amd_rocm_arch(gpu_name)


def _effective_vram_mb_for_adapter(adapter: Mapping[str, Any] | None) -> int:
    if adapter is None or adapter.get("is_virtual_filtered"):
        return 0
    dedicated = max(0, int(adapter.get("dedicated_vram_mb") or 0))
    name = str(adapter.get("name") or "")
    vendor = str(adapter.get("vendor") or "").strip()
    if not vendor:
        vendor = classify_vendor(0, name)
    if vendor == "AMD" and _get_amd_rocm_arch(name) == "gfx1151":
        shared = max(0, int(adapter.get("shared_system_memory_mb") or 0))
        return max(dedicated, shared // 2)
    return dedicated


def is_supported_tts_gpu(adapter: Mapping[str, Any] | None) -> tuple[bool, str]:
    """Return ``(supported, reason_zh)`` for whether ``adapter`` qualifies for GPU TTS tiers."""
    if adapter is None:
        return False, "未检测到支持本地加速的独立显卡，仅支持低档纯 CPU 语音"
    if adapter.get("is_virtual_filtered"):
        return False, "检测到虚拟/远程显示适配器，仅支持低档纯 CPU 语音"
    name = str(adapter.get("name") or "").strip()
    lower = name.lower()
    vendor = str(adapter.get("vendor") or "").strip()
    if not vendor:
        vendor = classify_vendor(0, name)

    if vendor == "NVIDIA":
        if _NVIDIA_EXCLUDED_RE.search(lower):
            return (
                False,
                "NVIDIA GTX 10/16 系及更老显卡不满足本地高档语音推理硬件要求（需 RTX 20 系及以上）",
            )
        if _NVIDIA_SUPPORTED_RE.search(lower):
            return True, ""
        return (
            False,
            f"当前 NVIDIA 显卡（{name or '未知型号'}）不在支持列表中"
            "（需 RTX 20 系及以上或 SM 7.5+）",
        )

    if vendor == "AMD":
        arch = _get_amd_rocm_arch(name)
        if arch in _SUPPORTED_AMD_ROCM_ARCHES:
            return True, ""
        return (
            False,
            "当前 AMD 显卡不在 Windows ROCm RDNA 3+ 支持列表中"
            "（需 RX 7600 / PRO W7500 / RX 9060 / R9700 / Ryzen AI Max 及以上）",
        )

    if vendor == "Intel":
        return (
            False,
            "当前阶段暂不支持 Intel 显卡（含 Arc / 核显）加速，仅支持低档纯 CPU 语音",
        )

    return (
        False,
        f"当前显卡（{name or vendor or '未知'}）暂不支持本地 GPU 语音加速，仅支持低档纯 CPU 语音",
    )


def select_best_gpu(adapters: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the strongest real non-virtual GPU (preferring supported TTS GPUs)."""
    real = [item for item in adapters if not item.get("is_virtual_filtered")]
    if not real:
        return None
    return max(
        real,
        key=lambda item: (
            1 if is_supported_tts_gpu(item)[0] else 0,
            1 if item.get("is_discrete") else 0,
            _effective_vram_mb_for_adapter(item),
            int(item.get("dedicated_vram_mb") or 0),
            int(item.get("shared_system_memory_mb") or 0),
            str(item.get("name") or ""),
        ),
    )


def _format_tier_recommendation(
    *,
    best_gpu: Mapping[str, Any] | None,
    cpu_cores: int,
    ram_mb: int,
    gpu_supported: bool,
    gpu_support_reason: str,
    effective_vram_mb: int,
    recommended_tier: str,
) -> str:
    cores = max(1, int(cpu_cores))
    mem_mb = max(0, int(ram_mb))
    ram_gb = mem_mb / 1024.0
    if best_gpu is not None and gpu_supported:
        gpu_name = str(best_gpu.get("name") or "独立显卡")
        vendor = str(best_gpu.get("vendor") or "").strip()
        vram_gb = effective_vram_mb / 1024.0
        backend = (
            "AMD ROCm"
            if vendor == "AMD"
            else ("NVIDIA CUDA" if vendor == "NVIDIA" else "GPU")
        )
        xhigh_note = (
            "如需高表现力可按需切换超高档（IndexTTS 2.5 Q8_0 · audio.cpp CPU 慢速基线，单句约 20–30 秒）。"
            if mem_mb >= TIER_XHIGH_MIN_RAM_MB
            else "超高档（IndexTTS 2.5 Q8_0）需至少 8 GB 系统内存。"
        )
        if recommended_tier == "high":
            return (
                f"检测到支持的显卡 {gpu_name}（约 {vram_gb:.1f} GB 可用显存），"
                "推荐使用高档（CosyVoice3-0.5B-2512 量化版 · 原生情感合成，"
                f"支持中/英双语，定稿/单参考音直用，多轨捏声另需标准档 GPT-SoVITS，"
                f"{backend} / Vulkan 加速）；{xhigh_note}"
            )
        if recommended_tier == "medium":
            return (
                f"检测到支持的显卡 {gpu_name}（约 {vram_gb:.1f} GB 可用显存），"
                f"推荐使用中档（GPT-SoVITS v2ProPlus · {backend} FP32 加速）；"
                f"高档需约 4.5 GB+ 显存；{xhigh_note}"
            )
        return (
            f"检测到显卡 {gpu_name}（约 {vram_gb:.1f} GB 可用显存），"
            f"显存低于中档最低要求（3.5 GB），推荐使用默认低档（纯 CPU）；{xhigh_note}"
        )
    xhigh_cpu_note = (
        "内存满足超高档（IndexTTS 2.5 Q8_0 · audio.cpp CPU 慢速基线，单句约 20–30 秒）要求，可按需启用。"
        if mem_mb >= TIER_XHIGH_MIN_RAM_MB
        else "超高档（IndexTTS 2.5 Q8_0）需至少 8 GB 系统内存。"
    )
    if best_gpu is not None and gpu_support_reason:
        gpu_name = str(best_gpu.get("name") or "显卡")
        return (
            f"检测到 {gpu_name}，{gpu_support_reason}；"
            f"推荐使用默认低档（纯 CPU，{cores} 核 / {ram_gb:.0f} GB 内存）；{xhigh_cpu_note}"
        )
    if cores >= ZIPVOICE_CPU_MIN_CORES and mem_mb >= ZIPVOICE_CPU_MIN_RAM_MB:
        return (
            f"当前设备为纯 CPU 环境（{cores} 核 / {ram_gb:.0f} GB 内存），"
            f"推荐使用默认低档（纯 CPU 实时响应）；{xhigh_cpu_note}"
        )
    return (
        f"当前设备配置偏轻量（{cores} 核 / {ram_gb:.0f} GB 内存），"
        "推荐使用默认低档（仅需 CPU 即可运行）。"
    )


def evaluate_hardware_tts_tiers(
    best_gpu: Mapping[str, Any] | None,
    cpu_cores: int,
    ram_mb: int,
    *,
    available_tiers: Sequence[str] = _TIER_GATE_ORDER,
    ignore_gate: bool | None = None,
) -> dict[str, Any]:
    """Evaluate allowed TTS tiers, restrictions, and recommendation from hardware specs."""
    from openvts_live.tts.capabilities import TTS_CAPABILITIES

    ordered_available = tuple(t for t in _TIER_GATE_ORDER if t in set(available_tiers))
    if not ordered_available:
        ordered_available = ("low",)

    gpu_supported, gpu_support_reason = is_supported_tts_gpu(best_gpu)
    effective_vram_mb = _effective_vram_mb_for_adapter(best_gpu)
    gate_overridden = is_hardware_tier_gate_overridden(ignore_gate)

    allowed_list: list[str] = []
    if gate_overridden:
        allowed_list = list(_TIER_GATE_ORDER)
    else:
        allowed_list.append("low")
        if gpu_supported and effective_vram_mb >= TIER_MEDIUM_MIN_VRAM_MB:
            allowed_list.append("medium")
        if gpu_supported and effective_vram_mb >= TIER_HIGH_MIN_VRAM_MB:
            allowed_list.append("high")
        if max(0, int(ram_mb)) >= TIER_XHIGH_MIN_RAM_MB:
            allowed_list.append("xhigh")

    raw_allowed: tuple[str, ...] = tuple(allowed_list)
    allowed_tiers = tuple(t for t in ordered_available if t in raw_allowed)
    if not allowed_tiers and "low" in ordered_available:
        allowed_tiers = ("low",)
    max_tier = allowed_tiers[-1] if allowed_tiers else "low"

    gpu_name = str(best_gpu.get("name") or "").strip() if best_gpu is not None else ""
    vram_gb = effective_vram_mb / 1024.0
    ram_gb = max(0, int(ram_mb)) / 1024.0
    threshold_notes = {
        "medium": ("3.5 GB（标称 4 GB）", TIER_MEDIUM_MIN_VRAM_MB),
        "high": ("4.5 GB（标称 6 GB+）", TIER_HIGH_MIN_VRAM_MB),
    }
    tier_restrictions: dict[str, str] = {}
    for tier_key in ordered_available:
        if tier_key in allowed_tiers:
            continue
        if tier_key == "xhigh":
            tier_restrictions[tier_key] = (
                f"当前系统内存（约 {ram_gb:.1f} GB）低于超高档 IndexTTS 2.5 Q8_0 "
                "最低内存要求（需 ≥ 8 GB 内存，CPU 慢速基线）。"
            )
        elif not gpu_supported:
            tier_restrictions[tier_key] = gpu_support_reason
        else:
            label_req, _min_mb = threshold_notes.get(tier_key, ("更高显存", 0))
            dev_desc = (
                f"{gpu_name}（约 {vram_gb:.1f} GB 显存）"
                if gpu_name
                else f"约 {vram_gb:.1f} GB 显存"
            )
            tier_restrictions[tier_key] = (
                f"当前显卡 {dev_desc} 低于该档位最低显存要求（需 ≥ {label_req}）。"
            )

    # Recommend the highest real-time capable implemented tier (never auto-recommend
    # CPU-slow xhigh or unverified Vulkan acceleration as the default recommendation).
    realtime_allowed = [
        t
        for t in allowed_tiers
        if t != "xhigh"
        and t in TTS_CAPABILITIES
        and TTS_CAPABILITIES[t].implemented  # type: ignore[index]
    ]
    recommended_tier = realtime_allowed[-1] if realtime_allowed else "low"
    recommendation_text = _format_tier_recommendation(
        best_gpu=best_gpu,
        cpu_cores=cpu_cores,
        ram_mb=ram_mb,
        gpu_supported=gpu_supported,
        gpu_support_reason=gpu_support_reason,
        effective_vram_mb=effective_vram_mb,
        recommended_tier=recommended_tier,
    )
    return {
        "allowed_tiers": allowed_tiers,
        "max_tier": max_tier,
        "recommended_tier": recommended_tier,
        "tier_restrictions": tier_restrictions,
        "gpu_supported": gpu_supported,
        "gpu_support_reason": gpu_support_reason,
        "effective_vram_mb": effective_vram_mb,
        "gate_overridden": gate_overridden,
        "recommendation_text": recommendation_text,
    }


def recommend_voice_tier(
    best_gpu: dict[str, Any] | None,
    cpu_cores: int,
    ram_mb: int,
) -> tuple[str, str]:
    """Compute ``(recommended_tier, recommendation_text)`` in plain Chinese."""
    gate = evaluate_hardware_tts_tiers(best_gpu, cpu_cores, ram_mb)
    return str(gate["recommended_tier"]), str(gate["recommendation_text"])


def resolve_allowed_tts_tier(
    requested_tier: str,
    *,
    hardware_report: Mapping[str, Any] | None = None,
    ignore_gate: bool | None = None,
) -> tuple[str, bool, str]:
    """Resolve ``requested_tier`` against hardware hard gates and implementation status.

    Returns ``(effective_tier, downgraded, reason_zh)``.
    """
    from openvts_live.tts.capabilities import TTS_CAPABILITIES, normalize_tts_tier

    req = normalize_tts_tier(requested_tier)
    overridden = is_hardware_tier_gate_overridden(ignore_gate)

    report = probe_hardware() if hardware_report is None else hardware_report

    if "allowed_tiers" in report and "tier_restrictions" in report and not overridden:
        allowed_tiers = tuple(str(t) for t in report["allowed_tiers"])
        restrictions = dict(report["tier_restrictions"] or {})
    else:
        gate = evaluate_hardware_tts_tiers(
            report.get("best_gpu") if isinstance(report, Mapping) else None,
            int(report.get("cpu_cores") or 1) if isinstance(report, Mapping) else 1,
            int(report.get("ram_mb") or 0) if isinstance(report, Mapping) else 0,
            ignore_gate=overridden,
        )
        allowed_tiers = gate["allowed_tiers"]
        restrictions = gate["tier_restrictions"]

    req_caps = TTS_CAPABILITIES[req]
    if (overridden or req in allowed_tiers) and req_caps.implemented:
        return req, False, ""

    def _highest_implemented_at_or_below(candidates: Sequence[str], ceiling: str) -> str:
        ceil_idx = _TIER_GATE_ORDER.index(ceiling)
        valid = [
            t
            for idx, t in enumerate(_TIER_GATE_ORDER)
            if idx <= ceil_idx and t in candidates and TTS_CAPABILITIES[t].implemented  # type: ignore[index]
        ]
        return valid[-1] if valid else "low"

    if not overridden and req not in allowed_tiers:
        effective = _highest_implemented_at_or_below(allowed_tiers, req)
        reason = restrictions.get(req) or "当前硬件不满足所选语音档位要求。"
        if not req_caps.implemented:
            reason = f"{reason}（且该档位暂未接入）"
        return (
            effective,
            True,
            f"原配置选择了 {req} 档，因硬件受限已自动降级为 {effective} 档：{reason}",
        )

    # Hardware allows (or gate overridden), but tier is not yet implemented (e.g. high stub).
    effective = "low"
    return (
        effective,
        True,
        f"原配置选择了暂未开放的档位（{req_caps.label_zh}），已自动切回标准档（low）。",
    )


_HARDWARE_PROBE_CACHE_TTL_SEC = 60.0
_HARDWARE_PROBE_CACHE_LOCK = threading.Lock()
_HARDWARE_PROBE_CACHE: tuple[float, dict[str, Any]] | None = None


def clear_hardware_probe_cache() -> None:
    """Clear the in-process hardware probe TTL cache (for tests or hotplug events)."""
    global _HARDWARE_PROBE_CACHE
    with _HARDWARE_PROBE_CACHE_LOCK:
        _HARDWARE_PROBE_CACHE = None


def compute_hardware_fingerprint(report: Mapping[str, Any] | None = None) -> str:
    """Compute a stable fingerprint of the active GPU backend & identity.

    Used by portable ready stamps/caches so copying an install directory between
    AMD, NVIDIA, and CPU-only machines automatically invalidates stale GPU stamps.
    """
    src = probe_hardware() if report is None else report
    best = src.get("best_gpu") if isinstance(src, Mapping) else None
    if isinstance(best, Mapping):
        gpu_sig = {
            "vendor": str(best.get("vendor") or "").strip().lower(),
            "name": str(best.get("name") or "").strip().lower(),
            "vendor_id": str(best.get("vendor_id") or "").strip().lower(),
            "device_id": str(best.get("device_id") or "").strip().lower(),
            "vram_mb": int(best.get("dedicated_vram_mb") or best.get("vram_mb") or 0),
            "driver": str(best.get("driver_version") or "").strip().lower(),
            "supported": bool(best.get("is_supported_tts_gpu", src.get("gpu_supported", False))),
        }
    else:
        gpu_sig = {
            "vendor": "cpu",
            "name": "",
            "vendor_id": 0,
            "device_id": 0,
            "vram_mb": 0,
            "driver": "",
            "supported": False,
        }
    payload = {
        "platform": str(src.get("platform") or sys.platform) if isinstance(src, Mapping) else sys.platform,
        "detection_source": str(src.get("detection_source") or "") if isinstance(src, Mapping) else "",
        "gpu": gpu_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "hw:" + hashlib.sha256(raw).hexdigest()[:24]


def probe_hardware(
    *,
    adapters: Sequence[RawAdapterDescriptor] | None = None,
    cpu_cores: int | None = None,
    ram_mb: int | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Probe local GPUs (64-bit VRAM), CPU cores, RAM, and voice-tier hard gate."""
    global _HARDWARE_PROBE_CACHE
    use_cache = adapters is None and cpu_cores is None and ram_mb is None
    if use_cache and not force_refresh:
        now = time.monotonic()
        with _HARDWARE_PROBE_CACHE_LOCK:
            cached = _HARDWARE_PROBE_CACHE
        if cached is not None and (now - cached[0]) < _HARDWARE_PROBE_CACHE_TTL_SEC:
            base = dict(cached[1])
            gate = evaluate_hardware_tts_tiers(
                base.get("best_gpu"),
                int(base.get("cpu_cores") or 1),
                int(base.get("ram_mb") or 0),
            )
            base.update(
                {
                    "recommended_tier": gate["recommended_tier"],
                    "recommendation_text": gate["recommendation_text"],
                    "allowed_tiers": gate["allowed_tiers"],
                    "max_tier": gate["max_tier"],
                    "tier_restrictions": gate["tier_restrictions"],
                    "gpu_supported": gate["gpu_supported"],
                    "gpu_support_reason": gate["gpu_support_reason"],
                    "effective_vram_mb": gate["effective_vram_mb"],
                    "gate_overridden": gate["gate_overridden"],
                }
            )
            return base

    detection_source: str
    raw_adapters: list[RawAdapterDescriptor]
    if adapters is not None:
        detection_source = "injected"
        raw_adapters = _dedupe_raw_adapters(adapters)
    elif os.name != "nt":
        detection_source = "non_windows"
        raw_adapters = []
    else:
        try:
            raw_adapters = enumerate_dxgi_adapters()
            detection_source = "dxgi" if raw_adapters else "dxgi_empty"
        except Exception:
            raw_adapters = enumerate_registry_gpu_adapters()
            detection_source = "registry" if raw_adapters else "none"

    classified = [classify_adapter(raw) for raw in raw_adapters]
    best_gpu = select_best_gpu(classified)
    cores = detect_cpu_cores() if cpu_cores is None else max(1, int(cpu_cores))
    mem_mb = detect_total_ram_mb() if ram_mb is None else max(0, int(ram_mb))
    gate = evaluate_hardware_tts_tiers(best_gpu, cores, mem_mb)

    report = {
        "status": "ok",
        "platform": sys.platform,
        "detection_source": detection_source,
        "adapters": classified,
        "best_gpu": best_gpu,
        "cpu_cores": cores,
        "ram_mb": mem_mb,
        "recommended_tier": gate["recommended_tier"],
        "recommendation_text": gate["recommendation_text"],
        "allowed_tiers": gate["allowed_tiers"],
        "max_tier": gate["max_tier"],
        "tier_restrictions": gate["tier_restrictions"],
        "gpu_supported": gate["gpu_supported"],
        "gpu_support_reason": gate["gpu_support_reason"],
        "effective_vram_mb": gate["effective_vram_mb"],
        "gate_overridden": gate["gate_overridden"],
    }
    report["hardware_fingerprint"] = compute_hardware_fingerprint(report)
    if use_cache:
        with _HARDWARE_PROBE_CACHE_LOCK:
            _HARDWARE_PROBE_CACHE = (time.monotonic(), dict(report))
    return dict(report)


__all__ = [
    "DISCRETE_MIN_VRAM_MB",
    "DXGI_ADAPTER_FLAG_REMOTE",
    "DXGI_ADAPTER_FLAG_SOFTWARE",
    "ENHANCED_GPU_MIN_VRAM_MB",
    "HARDWARE_TIER_GATE_OVERRIDE_ENV",
    "MEDIUM_GPU_MIN_VRAM_MB",
    "RawAdapterDescriptor",
    "TIER_HIGH_MIN_VRAM_MB",
    "TIER_MEDIUM_MIN_VRAM_MB",
    "TIER_XHIGH_MIN_VRAM_MB",
    "VENDOR_NAMES",
    "ZIPVOICE_CPU_MIN_CORES",
    "ZIPVOICE_CPU_MIN_RAM_MB",
    "classify_adapter",
    "classify_vendor",
    "clear_hardware_probe_cache",
    "compute_hardware_fingerprint",
    "detect_cpu_cores",
    "detect_total_ram_mb",
    "detect_virtual_filter_reason",
    "enumerate_dxgi_adapters",
    "enumerate_registry_gpu_adapters",
    "evaluate_hardware_tts_tiers",
    "is_discrete_gpu",
    "is_hardware_tier_gate_overridden",
    "is_supported_tts_gpu",
    "probe_hardware",
    "recommend_voice_tier",
    "resolve_allowed_tts_tier",
    "select_best_gpu",
]
