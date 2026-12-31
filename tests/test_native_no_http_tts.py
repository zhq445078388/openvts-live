"""Unit tests for Stage 4 no-HTTP native TTS architecture & regression guards."""

from __future__ import annotations

import io
import threading
from pathlib import Path

from openvts_live.storage import cosyvoice3_assets, indextts25_assets, moss_nano_assets
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.tts.native_ipc import (
    float32_pcm_from_bytes,
    is_valid_speakable_text,
    read_ipc_frame,
    write_ipc_frame,
)


def test_native_ipc_roundtrip_and_eof() -> None:
    buf = io.BytesIO()
    lock = threading.Lock()
    write_ipc_frame(buf, lock, {"type": "chunk", "req_id": "r1"}, b"\x00\x00\x80\x3f\x00\x00\x00\xbf")
    buf.seek(0)
    frame = read_ipc_frame(buf)
    assert frame is not None
    hdr, payload = frame
    assert hdr == {"type": "chunk", "req_id": "r1"}
    arr = float32_pcm_from_bytes(payload)
    assert arr.shape == (2,)
    assert abs(float(arr[0]) - 1.0) < 1e-6
    assert abs(float(arr[1]) - (-0.5)) < 1e-6
    assert read_ipc_frame(buf) is None


def test_is_valid_speakable_text_guards_empty_and_punct() -> None:
    assert not is_valid_speakable_text("")
    assert not is_valid_speakable_text("   ...？！  ")
    assert not is_valid_speakable_text(None)
    assert is_valid_speakable_text("等会儿")
    assert is_valid_speakable_text("Hello 123")


def test_select_best_directml_adapter_skips_igpu_and_software() -> None:
    adapters = [
        {"dxgi_device_id": 0, "description": "Intel(R) Graphics", "vendor_id": "0x8086", "dedicated_vram_mib": 128.0, "is_software": False},
        {"dxgi_device_id": 1, "description": "AMD Radeon AI PRO R9700", "vendor_id": "0x1002", "dedicated_vram_mib": 32476.7, "is_software": False},
        {"dxgi_device_id": 2, "description": "Microsoft Basic Render Driver", "vendor_id": "0x1414", "dedicated_vram_mib": 0.0, "is_software": True},
    ]
    best = moss_nano_assets.select_best_directml_adapter(adapters)
    assert best is not None
    assert best["dxgi_device_id"] == 1
    assert "R9700" in best["description"]

    # Returns None when only integrated / software adapters exist.
    only_igpu = [adapters[0], adapters[2]]
    assert moss_nano_assets.select_best_directml_adapter(only_igpu) is None


def test_cv3_and_index_assets_do_not_require_http_servers() -> None:
    assert "cosyvoice-server.exe" not in cosyvoice3_assets.REQUIRED_RUNTIME_FILES
    assert "cosyvoice.dll" in cosyvoice3_assets.REQUIRED_RUNTIME_FILES
    assert "audiocpp_server.exe" not in indextts25_assets.REQUIRED_CPU_RUNTIME_FILES
    assert "audiocpp.dll" in indextts25_assets.REQUIRED_CPU_RUNTIME_FILES
    assert "lib-windows-x64-cpu-portable.zip" in indextts25_assets.DEFAULT_CPU_RUNTIME_ZIP_FILENAME
    assert "lib-windows-x64-vulkan-portable.zip" in indextts25_assets.DEFAULT_VULKAN_RUNTIME_ZIP_FILENAME


def test_indextts25_license_chinese_one_hundred_million_rmb() -> None:
    assert "1 亿元人民币" in indextts25_assets.INDEXTTS25_LICENSE_NOTICE_ZH
    assert "10 亿" not in indextts25_assets.INDEXTTS25_LICENSE_NOTICE_ZH


def test_indextts25_configurable_sources_preserve_hash_verification() -> None:
    cfg = indextts25_assets.Indextts25SourceConfig.from_env_and_mapping(
        {
            "cpu_runtime_url": "https://mirror.example.internal/audiocpp-cpu.zip",
            "cpu_runtime_sha256": "a" * 64,
            "cpu_runtime_size_bytes": 12345,
        },
        env={},
    )
    assert cfg.cpu_runtime_url == "https://mirror.example.internal/audiocpp-cpu.zip"
    assert cfg.cpu_runtime_sha256 == "a" * 64
    assert cfg.cpu_runtime_size_bytes == 12345
    assert cfg.verify_hashes is True


def test_indextts25_host_segment_splitting() -> None:
    segs = Indextts25TTSEngine._split_host_segments("第一句。第二句！……第三句？")
    assert segs == ["第一句。", "第二句！", "……第三句？"]
    assert Indextts25TTSEngine._split_host_segments("  。。。 ") == ["。。。"]


def test_no_standalone_qwen_tts_modules_remain() -> None:
    tts_dir = Path(__file__).resolve().parents[1] / "src" / "openvts_live" / "tts"
    names = {p.name.lower() for p in tts_dir.glob("*.py")}
    assert not any("qwen" in n for n in names), f"unexpected qwen tts files: {names}"
