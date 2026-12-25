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
        assert report["recommended_tier"] == "medium"
        best = report["best_gpu"]
        assert best is not None
        assert best["dedicated_vram_mb"] == vram_gb * 1024
        assert best["dedicated_vram_bytes"] == vram_gb * _GIB
        assert best["is_discrete"] is True
        assert best["is_virtual_filtered"] is False
        assert f"{vram_gb:.1f} GB" in report["recommendation_text"]
        assert "OpenVoice V2" in report["recommendation_text"]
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
    assert report["recommended_tier"] == "medium"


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
    assert report_arc["recommended_tier"] == "medium"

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
    assert "OpenVoice V2" in mid["recommendation_text"]
    assert "OpenVoice V2" in mid["recommendation_text"]

    low = hw.probe_hardware(adapters=[], cpu_cores=2, ram_mb=4096)
    assert low["best_gpu"] is None
    assert low["recommended_tier"] == "low"
    assert "OpenVoice V2" in low["recommendation_text"]


def test_non_windows_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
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


