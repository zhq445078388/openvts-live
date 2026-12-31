"""Tests for 64-bit DXGI hardware & discrete GPU detection and CLI flags."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from openvts_live.storage import hardware as hw

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"
_GIB = 1024 * 1024 * 1024


def _load_launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location("launch_app_hw_test", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_large_vram_gpus_no_4gb_overflow() -> None:
    for vram_gb, name in (
        (12, "NVIDIA GeForce RTX 4070"),
        (16, "NVIDIA GeForce RTX 4080"),
        (24, "NVIDIA GeForce RTX 4090"),
        (32, "AMD Radeon AI PRO R9700"),
    ):
        vendor_id = 0x1002 if "AMD" in name else 0x10DE
        report = hw.probe_hardware(
            adapters=[
                hw.RawAdapterDescriptor(
                    name=name,
                    vendor_id=vendor_id,
                    device_id=0x1234,
                    dedicated_vram_bytes=vram_gb * _GIB,
                    flags=0,
                )
            ],
            cpu_cores=8,
            ram_mb=32768,
        )
        assert report["recommended_tier"] == "high"
        assert report["allowed_tiers"] == ("low", "medium", "high", "xhigh")
        assert report["max_tier"] == "xhigh"
        assert report["gpu_supported"] is True
        assert report["tier_restrictions"] == {}
        best = report["best_gpu"]
        assert best is not None
        assert best["dedicated_vram_mb"] == vram_gb * 1024
        assert best["dedicated_vram_bytes"] == vram_gb * _GIB
        assert best["is_discrete"] is True
        assert best["is_virtual_filtered"] is False
        assert f"{vram_gb:.1f} GB" in report["recommendation_text"]
        assert "IndexTTS 2.5" in report["recommendation_text"]
        if "AMD" in name:
            assert "AMD ROCm" in report["recommendation_text"]
        else:
            assert "NVIDIA CUDA" in report["recommendation_text"]
        assert "http://" not in report["recommendation_text"]
        assert "https://" not in report["recommendation_text"]


def test_virtual_and_remote_adapters_filtered_out() -> None:
    adapters = [
        hw.RawAdapterDescriptor(
            name="Microsoft Basic Render Driver",
            vendor_id=0x1414,
            device_id=0x008C,
            dedicated_vram_bytes=0,
            flags=hw.DXGI_ADAPTER_FLAG_SOFTWARE,
        ),
        hw.RawAdapterDescriptor(
            name="OrayIddDriver Device",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="向日葵虚拟显示器",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="GameViewer Virtual Display Adapter",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="Parsec Virtual Display Adapter",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="VMware SVGA 3D",
            vendor_id=0x15AD,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="Citrix Indirect Display Adapter",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="ToDesk Virtual Display",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
        hw.RawAdapterDescriptor(
            name="Spacedesk Graphics Adapter",
            vendor_id=0x0000,
            dedicated_vram_bytes=8 * _GIB,
        ),
    ]
    report = hw.probe_hardware(adapters=adapters, cpu_cores=8, ram_mb=16384)
    assert all(item["is_virtual_filtered"] is True for item in report["adapters"])
    assert all(item["is_discrete"] is False for item in report["adapters"])
    assert report["best_gpu"] is None
    assert report["recommended_tier"] == "low"


def test_dual_gpu_laptop_picks_rtx_4060_and_dedupes_luid() -> None:
    report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="Intel(R) Iris(R) Xe Graphics",
                vendor_id=0x8086,
                device_id=0xA7A0,
                dedicated_vram_bytes=128 * 1024 * 1024,
                shared_system_memory_bytes=8 * _GIB,
                luid=(1, 0),
            ),
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060 Laptop GPU",
                vendor_id=0x10DE,
                device_id=0x28E0,
                dedicated_vram_bytes=8 * _GIB,
                luid=(2, 0),
            ),
            # Duplicate monitor entry with identical LUID should collapse.
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060 Laptop GPU",
                vendor_id=0x10DE,
                device_id=0x28E0,
                dedicated_vram_bytes=8 * _GIB,
                luid=(2, 0),
            ),
            hw.RawAdapterDescriptor(
                name="Microsoft Basic Render Driver",
                vendor_id=0x1414,
                device_id=0x008C,
                flags=hw.DXGI_ADAPTER_FLAG_SOFTWARE,
                luid=(3, 0),
            ),
        ],
        cpu_cores=16,
        ram_mb=16384,
    )
    assert len(report["adapters"]) == 3
    assert report["best_gpu"] is not None
    assert report["best_gpu"]["name"] == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert report["best_gpu"]["vendor"] == "NVIDIA"
    assert report["best_gpu"]["dedicated_vram_mb"] == 8192
    assert report["best_gpu"]["is_discrete"] is True
    assert report["recommended_tier"] == "high"


def test_intel_and_amd_igpu_classification() -> None:
    report_intel = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="Intel(R) UHD Graphics 770",
                vendor_id=0x8086,
                dedicated_vram_bytes=4 * _GIB,  # even with large BIOS UMA reservation
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert report_intel["best_gpu"]["is_discrete"] is False
    assert report_intel["recommended_tier"] == "low"

    report_arc = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="Intel(R) Arc(TM) A770 Graphics",
                vendor_id=0x8086,
                dedicated_vram_bytes=16 * _GIB,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert report_arc["best_gpu"]["is_discrete"] is True
    assert report_arc["gpu_supported"] is False
    assert report_arc["allowed_tiers"] == ("low", "xhigh")
    assert report_arc["recommended_tier"] == "low"

    report_amd_apu = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="AMD Radeon 780M Graphics",
                vendor_id=0x1002,
                dedicated_vram_bytes=4 * _GIB,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert report_amd_apu["best_gpu"]["is_discrete"] is False
    assert report_amd_apu["recommended_tier"] == "low"


def test_cpu_only_tiers_zipvoice_cpu_and_kokoro_lite() -> None:
    mid = hw.probe_hardware(adapters=[], cpu_cores=4, ram_mb=16384)
    assert mid["best_gpu"] is None
    assert mid["recommended_tier"] == "low"
    assert "默认低档" in mid["recommendation_text"]
    assert "IndexTTS 2.5" in mid["recommendation_text"]

    low = hw.probe_hardware(adapters=[], cpu_cores=2, ram_mb=4096)
    assert low["best_gpu"] is None
    assert low["recommended_tier"] == "low"
    assert "默认低档" in low["recommendation_text"]


def test_non_windows_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    hw.clear_hardware_probe_cache()
    monkeypatch.setattr(hw, "enumerate_dxgi_adapters", lambda: [])
    monkeypatch.setattr(hw, "enumerate_registry_gpu_adapters", lambda: [])
    monkeypatch.setattr(hw, "detect_cpu_cores", lambda: 4)
    monkeypatch.setattr(hw, "detect_total_ram_mb", lambda: 8192)
    assert hw.enumerate_dxgi_adapters() == []
    assert hw.enumerate_registry_gpu_adapters() == []
    report = hw.probe_hardware()
    assert report["status"] == "ok"
    assert report["detection_source"] in ("non_windows", "dxgi_empty")
    assert report["adapters"] == []
    assert report["best_gpu"] is None
    assert report["recommended_tier"] == "low"


@pytest.mark.parametrize(
    ("name", "vendor_id", "vram_mb", "shared_mb", "expected_supported", "expected_allowed"),
    [
        # Excluded legacy NVIDIA
        ("NVIDIA GeForce GTX 1060 6GB", 0x10DE, 6144, 0, False, ("low",)),
        ("NVIDIA GeForce GTX 1660 SUPER", 0x10DE, 6144, 0, False, ("low",)),
        ("NVIDIA GeForce MX450", 0x10DE, 2048, 0, False, ("low",)),
        ("NVIDIA Quadro P4000", 0x10DE, 8192, 0, False, ("low",)),
        ("Tesla P100-PCIE-16GB", 0x10DE, 16384, 0, False, ("low",)),
        ("Tesla V100-SXM2-16GB", 0x10DE, 16384, 0, False, ("low",)),
        ("Tesla K80", 0x10DE, 12288, 0, False, ("low",)),
        ("NVIDIA TITAN Xp", 0x10DE, 12288, 0, False, ("low",)),
        # Supported NVIDIA boundary checks
        ("NVIDIA GeForce RTX 2050", 0x10DE, 3583, 0, True, ("low",)),
        ("NVIDIA GeForce RTX 2050", 0x10DE, 3584, 0, True, ("low", "medium")),
        ("NVIDIA GeForce RTX 2050", 0x10DE, 4096, 0, True, ("low", "medium")),
        ("NVIDIA GeForce RTX 2060", 0x10DE, 4608, 0, True, ("low", "medium")),
        ("NVIDIA GeForce RTX 2060", 0x10DE, 4609, 0, True, ("low", "medium", "high")),
        ("NVIDIA GeForce RTX 2060", 0x10DE, 6144, 0, True, ("low", "medium", "high")),
        ("NVIDIA GeForce RTX 4060", 0x10DE, 8192, 0, True, ("low", "medium", "high")),
        ("NVIDIA GeForce RTX 3080", 0x10DE, 10240, 0, True, ("low", "medium", "high")),
        ("NVIDIA GeForce RTX 3080", 0x10DE, 11263, 0, True, ("low", "medium", "high")),
        ("NVIDIA GeForce RTX 3060", 0x10DE, 11264, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA GeForce RTX 3060", 0x10DE, 12288, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA GeForce RTX 4070", 0x10DE, 12288, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA GeForce RTX 5090", 0x10DE, 32768, 0, True, ("low", "medium", "high", "xhigh")),
        ("Tesla T4", 0x10DE, 16384, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA L4", 0x10DE, 24576, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA L40S", 0x10DE, 49152, 0, True, ("low", "medium", "high", "xhigh")),
        ("Quadro RTX 6000", 0x10DE, 24576, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA RTX A5000", 0x10DE, 24576, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA RTX PRO 6000", 0x10DE, 98304, 0, True, ("low", "medium", "high", "xhigh")),
        (
            "NVIDIA RTX 4000 Ada Generation",
            0x10DE,
            20480,
            0,
            True,
            ("low", "medium", "high", "xhigh"),
        ),
        ("NVIDIA A100-SXM4-40GB", 0x10DE, 40960, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA H100 PCIe", 0x10DE, 81920, 0, True, ("low", "medium", "high", "xhigh")),
        ("NVIDIA B200", 0x10DE, 196608, 0, True, ("low", "medium", "high", "xhigh")),
        # AMD RDNA 2 / APU excluded vs RDNA 3+/4/Strix Halo supported
        ("AMD Radeon RX 6700 XT", 0x1002, 12288, 0, False, ("low",)),
        ("AMD Radeon 780M Graphics", 0x1002, 4096, 16384, False, ("low",)),
        ("AMD Radeon RX 7600", 0x1002, 8192, 0, True, ("low", "medium", "high")),
        ("AMD Radeon RX 7700 XT", 0x1002, 12288, 0, True, ("low", "medium", "high", "xhigh")),
        ("AMD Radeon AI PRO R9700", 0x1002, 32768, 0, True, ("low", "medium", "high", "xhigh")),
        (
            "AMD Radeon 8060S Graphics",
            0x1002,
            512,
            65536,
            True,
            ("low", "medium", "high", "xhigh"),
        ),
        # Intel excluded
        ("Intel(R) UHD Graphics 770", 0x8086, 4096, 0, False, ("low",)),
        ("Intel(R) Iris(R) Xe Graphics", 0x8086, 4096, 0, False, ("low",)),
        ("Intel(R) Arc(TM) A770 Graphics", 0x8086, 16384, 0, False, ("low",)),
    ],
)
def test_4tier_hardware_vram_hard_gate_matrix(
    name: str,
    vendor_id: int,
    vram_mb: int,
    shared_mb: int,
    expected_supported: bool,
    expected_allowed: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, raising=False)
    report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name=name,
                vendor_id=vendor_id,
                dedicated_vram_bytes=vram_mb * 1024 * 1024,
                shared_system_memory_bytes=shared_mb * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=32768,
    )
    # With 32 GB system RAM, xhigh (IndexTTS 2.5 CPU baseline) is allowed regardless of GPU.
    expected_with_ram = (
        expected_allowed if "xhigh" in expected_allowed else (*expected_allowed, "xhigh")
    )
    assert report["gpu_supported"] is expected_supported
    assert report["allowed_tiers"] == expected_with_ram
    assert report["max_tier"] == expected_with_ram[-1]
    for restricted_tier in ("low", "medium", "high", "xhigh"):
        if restricted_tier not in expected_with_ram:
            assert restricted_tier in report["tier_restrictions"]
            assert report["tier_restrictions"][restricted_tier]
        else:
            assert restricted_tier not in report["tier_restrictions"]


def test_strix_halo_selection_and_cpu_only_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, raising=False)
    # CPU-only with >= 8 GB RAM allows low + xhigh (IndexTTS 2.5 CPU baseline)
    cpu_report = hw.probe_hardware(adapters=[], cpu_cores=8, ram_mb=16384)
    assert cpu_report["allowed_tiers"] == ("low", "xhigh")
    assert cpu_report["gpu_supported"] is False
    assert cpu_report["max_tier"] == "xhigh"
    # CPU-only with < 8 GB RAM restricts xhigh
    low_ram_cpu = hw.probe_hardware(adapters=[], cpu_cores=8, ram_mb=4096)
    assert low_ram_cpu["allowed_tiers"] == ("low",)
    assert low_ram_cpu["max_tier"] == "low"

    # Strix Halo beats unsupported iGPU with larger carveout and uses half shared RAM
    halo_report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="AMD Radeon 780M Graphics",
                vendor_id=0x1002,
                dedicated_vram_bytes=2048 * 1024 * 1024,
                shared_system_memory_bytes=8192 * 1024 * 1024,
            ),
            hw.RawAdapterDescriptor(
                name="AMD Radeon 8060S Graphics",
                vendor_id=0x1002,
                dedicated_vram_bytes=512 * 1024 * 1024,
                shared_system_memory_bytes=65536 * 1024 * 1024,
            ),
        ],
        cpu_cores=16,
        ram_mb=65536,
    )
    assert halo_report["best_gpu"]["name"] == "AMD Radeon 8060S Graphics"
    assert halo_report["effective_vram_mb"] == 32768
    assert halo_report["allowed_tiers"] == ("low", "medium", "high", "xhigh")

    # Developer override bypasses gate while still reporting honest gpu_supported=False
    monkeypatch.setenv(hw.HARDWARE_TIER_GATE_OVERRIDE_ENV, "1")
    ov_report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce GTX 1660 SUPER",
                vendor_id=0x10DE,
                dedicated_vram_bytes=6144 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert ov_report["gate_overridden"] is True
    assert ov_report["gpu_supported"] is False
    assert ov_report["allowed_tiers"] == ("low", "medium", "high", "xhigh")
    assert ov_report["tier_restrictions"] == {}


def test_recommendation_text_distinguishes_high_and_medium() -> None:
    high_report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=8192 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert high_report["recommended_tier"] == "high"
    high_rec = str(high_report["recommendation_text"])
    assert "CosyVoice3-0.5B-2512" in high_rec
    assert "原生情感合成" in high_rec
    assert "中/英双语" in high_rec
    assert "MeloTTS" not in high_rec
    assert "IndexTTS 2.5" in high_rec

    med_report = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 2060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=4096 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    assert med_report["recommended_tier"] == "medium"
    med_rec = str(med_report["recommendation_text"])
    assert "GPT-SoVITS v2ProPlus" in med_rec
    assert "MOSS-TTS-Nano" not in med_rec
    assert "4.5 GB" in med_rec
    assert "IndexTTS 2.5" in med_rec


