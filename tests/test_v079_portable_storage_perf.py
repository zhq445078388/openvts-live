"""Regression tests for NakaLive v0.7.9 portable storage, GPU fingerprints, P0 fixes, and perf."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openvts_live.storage import (
    cosyvoice3_assets,
    gpt_sovits_assets,
    gpt_sovits_installer,
    hardware,
    indextts25_assets,
    resumable_download,
    storage_migration,
    voice_assets,
    voice_env_guard,
)
from openvts_live.storage._io_utils import (
    atomic_write_json,
    resolve_relative_under_root,
)
from openvts_live.storage.repository import AssetRepository


def _write_wav(path: Path, *, sample_rate: int = 24000, frames: int = 2400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * frames)


def test_indextts25_swap_dir_and_file_atomic_rolls_back_on_step2_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_dir = tmp_path / "runtime_cpu"
    old_dir.mkdir()
    (old_dir / "audiocpp.dll").write_bytes(b"OLD_RUNTIME_BYTES")
    new_dir = tmp_path / "staging_cpu"
    new_dir.mkdir()
    (new_dir / "audiocpp.dll").write_bytes(b"NEW_RUNTIME_BYTES")
    bak_dir = tmp_path / "backup" / "runtime_cpu"

    real_replace = indextts25_assets._replace_with_retry
    calls: list[tuple[str, str]] = []

    def fail_step2(src, dst, **kwargs):
        calls.append((Path(src).name, Path(dst).name))
        if len(calls) == 2:
            raise OSError("simulated AV lock on step 2")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(indextts25_assets, "_replace_with_retry", fail_step2)
    with pytest.raises(OSError, match="simulated AV lock"):
        indextts25_assets._swap_dir_atomic(new_dir, old_dir, bak_dir)

    assert (old_dir / "audiocpp.dll").read_bytes() == b"OLD_RUNTIME_BYTES"
    assert (new_dir / "audiocpp.dll").read_bytes() == b"NEW_RUNTIME_BYTES"

    # File swap rollback
    old_file = tmp_path / "model.gguf"
    old_file.write_bytes(b"OLD_MODEL_3_5GB")
    new_file = tmp_path / "staging_model.gguf"
    new_file.write_bytes(b"NEW_MODEL_3_5GB")
    bak_file = tmp_path / "backup" / "model.gguf"
    calls.clear()
    with pytest.raises(OSError, match="simulated AV lock"):
        indextts25_assets._swap_file_atomic(new_file, old_file, bak_file)

    assert old_file.read_bytes() == b"OLD_MODEL_3_5GB"
    assert new_file.read_bytes() == b"NEW_MODEL_3_5GB"


def test_atomic_write_json_cleans_temp_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "ready.json"
    target.write_text('{"ok": true}', encoding="utf-8")

    def boom(src, dst):
        raise OSError("replace blocked")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace blocked"):
        atomic_write_json(target, {"ok": False})

    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["ready.json"]


def test_resolve_relative_under_root_blocks_traversal_and_absolute(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    ok_path = resolve_relative_under_root(root, "models/a.gguf", "default.gguf")
    assert ok_path == (root / "models" / "a.gguf").resolve()

    for bad in ("../escape.gguf", "/etc/passwd", "C:\\Windows\\system32\\cmd.exe", ""):
        res = resolve_relative_under_root(root, bad, "default.gguf")
        assert res == (root / "default.gguf").resolve()
        assert res.is_relative_to(root.resolve())


def test_cosyvoice3_gguf_rejects_deep_nesting_and_overflow(tmp_path: Path) -> None:
    # Crafted GGUF with deeply nested array (depth > MAX_GGUF_NESTING_DEPTH)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", 0)  # tensor_count
    buf += struct.pack("<Q", 1)  # kv_count
    key = b"deep.arr"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 9)  # outer vtype = ARRAY
    for _ in range(12):
        buf += struct.pack("<I", 9)  # elem_type = ARRAY
        buf += struct.pack("<Q", 1)  # count = 1
    buf += struct.pack("<I", 4)  # leaf elem_type = UINT32
    buf += struct.pack("<Q", 1)
    buf += struct.pack("<I", 42)
    gguf_path = tmp_path / "deep.gguf"
    gguf_path.write_bytes(bytes(buf))
    with pytest.raises(cosyvoice3_assets.CosyVoice3ValidationError, match="深度"):
        cosyvoice3_assets.inspect_cosyvoice3_gguf(gguf_path)

    # Crafted GGUF with huge scalar array seek beyond file size
    buf2 = bytearray()
    buf2 += b"GGUF"
    buf2 += struct.pack("<I", 3)
    buf2 += struct.pack("<Q", 0)
    buf2 += struct.pack("<Q", 1)
    key2 = b"big.arr"
    buf2 += struct.pack("<Q", len(key2)) + key2
    buf2 += struct.pack("<I", 9)  # ARRAY
    buf2 += struct.pack("<I", 10)  # UINT64
    buf2 += struct.pack("<Q", 999_999)
    gguf_big = tmp_path / "big.gguf"
    gguf_big.write_bytes(bytes(buf2))
    with pytest.raises(cosyvoice3_assets.CosyVoice3ValidationError):
        cosyvoice3_assets.inspect_cosyvoice3_gguf(gguf_big)


def test_green_portable_copytree_to_new_location(tmp_path: Path) -> None:
    install_a = tmp_path / "disk_c" / "NakaLive"
    data_a = install_a / "data"
    rt_a = data_a / "tts_runtime"
    (install_a / "runtime" / "python").mkdir(parents=True)
    rt_a.mkdir(parents=True)

    # Set up IndexTTS 2.5 and CosyVoice3 relative stamps
    idx_root = rt_a / "indextts25"
    (idx_root / "models" / "IndexTTS2.5-GGUF").mkdir(parents=True)
    (idx_root / "models" / "IndexTTS2.5-GGUF" / "index-tts2_5-q8_0.gguf").write_bytes(b"g")
    (idx_root / "runtime_cpu").mkdir(parents=True)
    (idx_root / "runtime_cpu" / "audiocpp_server.exe").write_bytes(b"e")
    atomic_write_json(
        idx_root / "ready.json",
        {
            "ready": True,
            "model_rel_path": "models/IndexTTS2.5-GGUF/index-tts2_5-q8_0.gguf",
            "runtime_cpu_rel_dir": "runtime_cpu",
        },
    )

    c3_root = rt_a / "cosyvoice3_gguf"
    (c3_root / "runtime").mkdir(parents=True)
    (c3_root / "CosyVoice3-2512_Q4_K_M.gguf").write_bytes(b"c3")
    atomic_write_json(
        c3_root / ".cosyvoice3_ready.json",
        {
            "ready": True,
            "model_rel_path": "CosyVoice3-2512_Q4_K_M.gguf",
            "runtime_rel_dir": "runtime",
        },
    )

    # Set up voice pack with managed media
    repo_a = AssetRepository(data_a)
    src_wav = tmp_path / "sample.wav"
    _write_wav(src_wav, sample_rate=24000, frames=2400)
    from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType

    vp = VoicePack(
        id="v_green_test",
        name="Green Voice",
        tracks=[
            VoiceTrack(
                index=0,
                id="t1",
                name="main",
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(src_wav)],
                denoise=False,
            )
        ],
    )
    repo_a.save_voice_pack(vp)
    packs_a = repo_a.list_voice_packs()
    assert any(p.id == "v_green_test" for p in packs_a)

    # Write portable manifest under install_a
    voice_env_guard.write_voice_dependency_manifest(data_a, install_root=install_a)

    # Simulate copying the entire install dir to a new drive/path
    install_b = tmp_path / "disk_d" / "PortableNakaLive"
    shutil.copytree(install_a, install_b)
    data_b = install_b / "data"
    rt_b = data_b / "tts_runtime"

    # Paths must resolve strictly inside install_b, never back to install_a
    idx_paths = indextts25_assets.resolve_indextts25_asset_paths(rt_b)
    assert idx_paths["model_path"] is not None
    assert idx_paths["model_path"].is_relative_to(install_b.resolve())
    assert "disk_c" not in str(idx_paths["model_path"])

    c3_paths = cosyvoice3_assets.resolve_cosyvoice3_asset_paths(rt_b)
    assert c3_paths["model_path"] is not None
    assert c3_paths["model_path"].is_relative_to(install_b.resolve())

    voice_assets.clear_bundle_media_cache()
    repo_b = AssetRepository(data_b)
    summaries = repo_b.list_voice_pack_summaries()
    assert any(p.id == "v_green_test" for p in summaries)
    packs_b = repo_b.list_voice_packs()
    target_b = next(p for p in packs_b if p.id == "v_green_test")
    assert target_b.tracks[0].file_paths
    for fp in target_b.tracks[0].file_paths:
        assert Path(fp).resolve().is_relative_to(install_b.resolve())

    # Manifest must remain valid under the new path on the same machine
    env_b = voice_env_guard.check_voice_environment(data_b, install_root=install_b)
    assert env_b["manifest"]["valid"] is True


def test_gpu_fingerprint_invalidation_and_hardware_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    amd = hardware.RawAdapterDescriptor(
        name="AMD Radeon AI PRO R9700",
        vendor_id=0x1002,
        device_id=0x7550,
        dedicated_vram_bytes=32 * 1024**3,
        dedicated_system_memory_bytes=0,
        shared_system_memory_bytes=16 * 1024**3,
        flags=0,
    )
    nv = hardware.RawAdapterDescriptor(
        name="NVIDIA GeForce RTX 4090",
        vendor_id=0x10DE,
        device_id=0x2684,
        dedicated_vram_bytes=24 * 1024**3,
        dedicated_system_memory_bytes=0,
        shared_system_memory_bytes=16 * 1024**3,
        flags=0,
    )
    rep_amd = hardware.probe_hardware(adapters=[amd], cpu_cores=16, ram_mb=65536)
    rep_nv = hardware.probe_hardware(adapters=[nv], cpu_cores=16, ram_mb=65536)
    rep_cpu = hardware.probe_hardware(adapters=[], cpu_cores=8, ram_mb=16384)

    fp_amd = hardware.compute_hardware_fingerprint(rep_amd)
    fp_nv = hardware.compute_hardware_fingerprint(rep_nv)
    fp_cpu = hardware.compute_hardware_fingerprint(rep_cpu)
    assert len({fp_amd, fp_nv, fp_cpu}) == 3

    # TTL cache must reuse DXGI enumeration until cleared or force_refresh=True
    hardware.clear_hardware_probe_cache()
    enum_calls = {"n": 0}

    def fake_enum():
        enum_calls["n"] += 1
        return [amd]

    # Isolate the simulated Windows probe without mutating the process-global
    # os.name (which makes pathlib try to instantiate WindowsPath on POSIX).
    monkeypatch.setattr(
        hardware,
        "os",
        SimpleNamespace(name="nt", environ=os.environ),
    )
    monkeypatch.setattr(hardware, "detect_cpu_cores", lambda: 8)
    monkeypatch.setattr(hardware, "detect_total_ram_mb", lambda: 16384)
    monkeypatch.setattr(hardware, "enumerate_dxgi_adapters", fake_enum)
    r1 = hardware.probe_hardware()
    r2 = hardware.probe_hardware()
    assert enum_calls["n"] == 1
    assert r1["hardware_fingerprint"] == r2["hardware_fingerprint"]
    hardware.probe_hardware(force_refresh=True)
    assert enum_calls["n"] == 2
    hardware.clear_hardware_probe_cache()

    # Manifest written on AMD must invalidate cleanly when moved to NVIDIA / CPU-only
    install = tmp_path / "app"
    data = install / "data"
    (install / "runtime" / "python").mkdir(parents=True)
    (data / "tts_runtime").mkdir(parents=True)

    monkeypatch.setattr(hardware, "compute_hardware_fingerprint", lambda _r=None: fp_amd)
    voice_env_guard.write_voice_dependency_manifest(data, install_root=install)
    state_same = voice_env_guard._inspect_manifest_state(data, install_root=install)
    assert state_same["valid"] is True

    monkeypatch.setattr(hardware, "compute_hardware_fingerprint", lambda _r=None: fp_nv)
    state_nv = voice_env_guard._inspect_manifest_state(data, install_root=install)
    assert state_nv["valid"] is False
    assert state_nv["status"] == voice_env_guard.STATUS_UNVERIFIED
    assert "hardware_fingerprint_mismatch" in state_nv["error"]

    monkeypatch.setattr(hardware, "compute_hardware_fingerprint", lambda _r=None: fp_cpu)
    state_cpu = voice_env_guard._inspect_manifest_state(data, install_root=install)
    assert state_cpu["valid"] is False


def test_private_python_cache_invalidates_on_pth_change(tmp_path: Path) -> None:
    private_root = tmp_path / "runtime" / "python"
    private_root.mkdir(parents=True)
    py_exe = private_root / "python.exe"
    py_exe.write_bytes(b"MZ")
    pth = private_root / "python311._pth"
    pth.write_text("python311.zip\n.\n", encoding="utf-8")

    sig_before = voice_env_guard._pyvenv_cfg_identity(py_exe, private_root)
    pth.write_text("python311.zip\n.\nimport site\n", encoding="utf-8")
    sig_after = voice_env_guard._pyvenv_cfg_identity(py_exe, private_root)
    assert sig_before != sig_after


def test_fast_verify_skips_implicit_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "weight.bin"
    f.write_bytes(b"1234567890")
    monkeypatch.setattr(
        cosyvoice3_assets,
        "_sha256_file",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not hash")),
    )
    sz, sha = cosyvoice3_assets._verify_size_and_sha256(
        f, expected_size=10, expected_sha256="", verify_hashes=False
    )
    assert (sz, sha) == (10, "")

    monkeypatch.setattr(
        resumable_download,
        "_sha256_file",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not hash")),
    )
    rsz, rsha = resumable_download._verify_artifact(
        f,
        expected_size=10,
        expected_sha256="",
        verify_hashes=False,
        require_sha256=False,
        cancel_event=None,
    )
    assert (rsz, rsha) == (10, "")
    assert resumable_download._DEFAULT_READ_SIZE >= 512 * 1024
    assert resumable_download._STATE_FLUSH_BYTES >= 16 * 1024 * 1024


def test_gpt_sovits_download_hashes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"hello gpt-sovits single hash check"
    expected_sha = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "model.bin"

    def fake_seq(_client, _url, part_path: Path, **_kwargs):
        part_path.write_bytes(payload)

    hash_calls = {"n": 0}
    real_io_sha = gpt_sovits_installer._io_sha256_file

    def counted_sha(path, **kwargs):
        hash_calls["n"] += 1
        return real_io_sha(path, **kwargs)

    monkeypatch.setattr(gpt_sovits_installer, "_download_sequential", fake_seq)
    monkeypatch.setattr(gpt_sovits_installer, "_io_sha256_file", counted_sha)

    info = gpt_sovits_installer.download_file_resumable(
        ["https://example.invalid/model.bin"],
        dest,
        expected_size=len(payload),
        expected_sha256=expected_sha,
        client=MagicMock(),
    )
    assert info["sha256"] == expected_sha
    assert hash_calls["n"] == 1


def test_env_guard_dedupes_gsv_and_indextts25_and_guards_deep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = tmp_path / "app"
    data = install / "data"
    (install / "runtime" / "python").mkdir(parents=True)
    (data / "tts_runtime" / "indextts25" / "runtime_cpu").mkdir(parents=True)

    gsv_calls = {"n": 0}
    idx_calls = {"n": 0}
    probe_calls = {"n": 0}

    def fake_gsv(_rt, audio_config=None):
        gsv_calls["n"] += 1
        return {"ready": False, "reason_zh": "missing"}

    def fake_idx(_rt, audio_config=None):
        idx_calls["n"] += 1
        return {
            "ready": False,
            "model_ready": False,
            "cpu_runtime_ready": False,
            "vulkan_available": False,
            "vulkan_gpu_name": "",
            "soxr_status": "missing",
            "status": "missing",
            "reasons": [],
            "actions": [],
            "runtime_dir": str(data / "tts_runtime" / "indextts25"),
            "runtime_cpu_dir": str(data / "tts_runtime" / "indextts25" / "runtime_cpu"),
            "model_path": "",
            "runtime_vulkan_dir": "",
            "resampler": {"status": "missing", "fallback_warning_detected": False},
        }

    def fake_probe(*_a, **_k):
        probe_calls["n"] += 1
        return {"ok": True}

    monkeypatch.setattr(voice_env_guard, "_safe_call_gpt_sovits_status", fake_gsv)
    monkeypatch.setattr(voice_env_guard, "_safe_call_indextts25_status", fake_idx)
    monkeypatch.setattr(voice_env_guard, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(voice_env_guard, "probe_python_runtime", fake_probe)
    monkeypatch.setattr(
        voice_env_guard,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": voice_env_guard.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "valid",
            "path": str(install / "runtime" / "python" / "python.exe"),
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "ok",
        },
    )

    rep = voice_env_guard.check_voice_environment(data, install_root=install, deep=True)
    assert gsv_calls["n"] == 1
    assert idx_calls["n"] == 1
    assert probe_calls["n"] == 0
    assert rep["tiers"]["xhigh"]["detail"]["resampler_probe"]["status"] == "missing"


def test_storage_migration_reuses_trusted_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install = tmp_path / "app"
    data = install / "data"
    data.mkdir(parents=True)
    calls = {"n": 0}

    def fake_discover(*_a, **_k):
        calls["n"] += 1
        return []

    monkeypatch.setattr(storage_migration, "discover_trusted_legacy_roots", fake_discover)
    report = storage_migration.migrate_storage(data, app_root=install)
    assert report["status"] == "noop"
    assert calls["n"] == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell 5.1 parser only")
def test_storage_common_ps1_parses_cleanly_in_powershell_51() -> None:
    import subprocess

    ps_file = Path(__file__).resolve().parent.parent / "scripts" / "storage_common.ps1"
    cmd = (
        "$tokens = $null; $errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps_file}', [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.ToString() }; exit 1 }; "
        "Write-Output 'PS_PARSE_OK'"
    )
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "PS_PARSE_OK" in proc.stdout


def test_launch_app_model_status_no_sizes_skips_dir_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "launch_app.py"
    spec = importlib.util.spec_from_file_location("launch_app_v079_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(
        mod,
        "_dir_size_bytes",
        lambda _p: (_ for _ in ()).throw(AssertionError("should not scan dir sizes")),
    )
    fake_dl = SimpleNamespace(
        get_voice_model_readiness=lambda _t, _s, probe_tts=False: {
            "stt_ready": False,
            "vad_ready": False,
        },
        BUNDLES_BY_ID={},
    )
    monkeypatch.setattr(mod, "_load_storage_module", lambda _name: fake_dl)
    monkeypatch.setattr(
        mod,
        "build_voice_tier_status",
        lambda _d, **_kw: {
            "ready": False,
            "assets_ready": False,
            "language_supported": True,
            "jp_unsupported": False,
            "tts_tier": "low",
            "tts_language": "ZH",
            "status": "ok",
        },
    )
    status = mod.build_model_status(data_dir, include_sizes=False)
    assert status["all_ready"] is False


def test_gpt_sovits_weights_fast_check_skips_sha256_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wdir = tmp_path / "weights"
    spec = gpt_sovits_assets.GptSovitsFileSpec(
        rel_path="custom/model.ckpt",
        role="t2s_gpt",
        size_bytes=5,
        sha256="",
        is_weight=True,
    )
    target = wdir / "custom" / "model.ckpt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"12345")
    monkeypatch.setattr(
        gpt_sovits_assets,
        "sha256_file",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not hash")),
    )
    res = gpt_sovits_assets.verify_gpt_sovits_weights(
        wdir, verify_sha256=False, file_specs=(spec,)
    )
    assert res["ok"] is True
