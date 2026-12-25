"""64-bit hardware and discrete GPU detection (stdlib + ctypes only).

Uses native Windows DXGI (``CreateDXGIFactory1`` -> ``IDXGIAdapter1::GetDesc1``)
to read 64-bit ``DedicatedVideoMemory`` without the 4 GB ``uint32`` overflow of
``Win32_VideoController.AdapterRAM``. Filters out software, virtual, and remote
display adapters and provides honest local voice-tier recommendations.

On non-Windows platforms this module degrades safely without raising errors.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from collections.abc import Sequence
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


def select_best_gpu(adapters: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the strongest real non-virtual GPU (preferring discrete adapters)."""
    real = [item for item in adapters if not item.get("is_virtual_filtered")]
    if not real:
        return None
    return max(
        real,
        key=lambda item: (
            1 if item.get("is_discrete") else 0,
            int(item.get("dedicated_vram_mb") or 0),
            int(item.get("shared_system_memory_mb") or 0),
            str(item.get("name") or ""),
        ),
    )


def recommend_voice_tier(
    best_gpu: dict[str, Any] | None,
    cpu_cores: int,
    ram_mb: int,
) -> tuple[str, str]:
    """Compute ``(recommended_tier, recommendation_text)`` in plain Chinese."""
    cores = max(1, int(cpu_cores))
    mem_mb = max(0, int(ram_mb))
    ram_gb = mem_mb / 1024.0

    if (
        best_gpu is not None
        and not best_gpu.get("is_virtual_filtered")
        and bool(best_gpu.get("is_discrete"))
        and int(best_gpu.get("dedicated_vram_mb") or 0) >= MEDIUM_GPU_MIN_VRAM_MB
    ):
        gpu_name = str(best_gpu.get("name") or "独立显卡")
        vendor = str(best_gpu.get("vendor") or "").strip()
        vram_gb = int(best_gpu.get("dedicated_vram_mb") or 0) / 1024.0
        if vendor == "AMD":
            from openvts_live.tts.gpu_runtime import suggest_amd_rocm_arch

            rocm_arch = suggest_amd_rocm_arch(gpu_name)
            if rocm_arch:
                text = (
                    f"检测到独立显卡 {gpu_name}（约 {vram_gb:.1f} GB 显存），"
                    "推荐使用中档（OpenVoice V2 + MeloTTS · AMD ROCm GPU 加速，"
                    "支持中/英/日三语与多轨混音）；"
                    "也可随时切回低档纯 CPU 运行，高档全功能引擎将在后续版本接入。"
                )
            else:
                text = (
                    f"检测到 AMD 独立显卡 {gpu_name}（约 {vram_gb:.1f} GB 显存），"
                    "当前型号需手动配置 ROCm 或 DirectML 环境，未配置时将自动回退低档 CPU；"
                    "推荐使用中档（OpenVoice V2 + MeloTTS，支持中/英/日三语与多轨混音），"
                    "高档全功能引擎将在后续版本接入。"
                )
        elif vendor == "Intel":
            text = (
                f"检测到独立显卡 {gpu_name}（约 {vram_gb:.1f} GB 显存），"
                "中档可选 GPU 加速（需自行安装 DirectML 环境，否则将自动回退 CPU）；"
                "也可随时切回低档纯 CPU 运行，高档全功能引擎将在后续版本接入。"
            )
        elif vendor == "NVIDIA":
            text = (
                f"检测到独立显卡 {gpu_name}（约 {vram_gb:.1f} GB 显存），"
                "推荐使用中档（OpenVoice V2 + MeloTTS · NVIDIA CUDA GPU 加速，"
                "支持中/英/日三语与多轨混音）；"
                "也可随时切回低档纯 CPU 运行，高档全功能引擎将在后续版本接入。"
            )
        else:
            text = (
                f"检测到独立显卡 {gpu_name}（约 {vram_gb:.1f} GB 显存），"
                "推荐使用中档（OpenVoice V2 + MeloTTS · GPU 加速，支持中/英/日三语与多轨混音）；"
                "也可随时切回低档纯 CPU 运行，高档全功能引擎将在后续版本接入。"
            )
        return "medium", text

    if cores >= ZIPVOICE_CPU_MIN_CORES and mem_mb >= ZIPVOICE_CPU_MIN_RAM_MB:
        text = (
            f"当前设备为纯 CPU 环境（{cores} 核 / {ram_gb:.0f} GB 内存），"
            "推荐使用默认低档（OpenVoice V2 + MeloTTS，支持中/英/日三语与最多 12 轨融合）；"
            "有 NVIDIA / AMD 独立显卡的机器可启用中档 GPU 加速，高档引擎将在后续版本接入。"
        )
        return "low", text

    text = (
        f"当前设备配置偏轻量（{cores} 核 / {ram_gb:.0f} GB 内存），"
        "推荐使用默认低档（OpenVoice V2 + MeloTTS，仅需 CPU 即可运行）。"
    )
    return "low", text


def probe_hardware(
    *,
    adapters: Sequence[RawAdapterDescriptor] | None = None,
    cpu_cores: int | None = None,
    ram_mb: int | None = None,
) -> dict[str, Any]:
    """Probe local GPUs (64-bit VRAM), CPU cores, RAM, and voice-tier recommendation."""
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
    tier, recommendation_text = recommend_voice_tier(best_gpu, cores, mem_mb)

    return {
        "status": "ok",
        "platform": sys.platform,
        "detection_source": detection_source,
        "adapters": classified,
        "best_gpu": best_gpu,
        "cpu_cores": cores,
        "ram_mb": mem_mb,
        "recommended_tier": tier,
        "recommendation_text": recommendation_text,
    }


__all__ = [
    "DISCRETE_MIN_VRAM_MB",
    "DXGI_ADAPTER_FLAG_REMOTE",
    "DXGI_ADAPTER_FLAG_SOFTWARE",
    "ENHANCED_GPU_MIN_VRAM_MB",
    "MEDIUM_GPU_MIN_VRAM_MB",
    "RawAdapterDescriptor",
    "VENDOR_NAMES",
    "ZIPVOICE_CPU_MIN_CORES",
    "ZIPVOICE_CPU_MIN_RAM_MB",
    "classify_adapter",
    "classify_vendor",
    "detect_cpu_cores",
    "detect_total_ram_mb",
    "detect_virtual_filter_reason",
    "enumerate_dxgi_adapters",
    "enumerate_registry_gpu_adapters",
    "is_discrete_gpu",
    "probe_hardware",
    "recommend_voice_tier",
    "select_best_gpu",
]
