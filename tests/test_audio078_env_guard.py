"""Fixture-level unit tests for OpenVTS voice dependency root and environment guard.

NOTE: These are offline fixture-level tests using ``tmp_path`` and ``monkeypatch``.
They validate path confinement, environment sanitization, PE/log probes, tier rules,
and atomic manifest repair logic; they are NOT real-model or GPU driver verification.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from openvts_live.storage import storage_policy
from openvts_live.storage import voice_env_guard as veg


def _make_minimal_pe(machine: int) -> bytes:
    """Build a minimal valid DOS+PE header with the given COFF Machine field."""
    e_lfanew = 0x40
    dos = bytearray(e_lfanew)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, e_lfanew)
    pe = b"PE\x00\x00" + struct.pack("<H", machine) + b"\x00" * 18
    return bytes(dos) + pe


def _write_pe(path: Path, machine: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_make_minimal_pe(machine))
    return path


def _make_pe_with_exports(machine: int, exports: list[str]) -> bytes:
    """Build a minimal valid PE32/PE32+ DLL image with an export name table."""
    is_pe64 = machine == 0x8664
    e_lfanew = 0x40
    opt_size = 0xF0 if is_pe64 else 0xE0
    sec_rva = 0x1000
    sec_raw = 0x200

    name_rvas: list[int] = []
    names_blob = bytearray()
    names_base_rva = sec_rva + 40 + 4 * len(exports)
    for sym in exports:
        name_rvas.append(names_base_rva + len(names_blob))
        names_blob.extend(sym.encode("ascii") + b"\x00")
    edata = bytearray(40)
    struct.pack_into("<I", edata, 24, len(exports))  # NumberOfNames
    struct.pack_into("<I", edata, 32, sec_rva + 40)  # AddressOfNames
    for rva in name_rvas:
        edata.extend(struct.pack("<I", rva))
    edata.extend(names_blob)

    dos = bytearray(e_lfanew)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, e_lfanew)

    coff = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x2002)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B if is_pe64 else 0x10B)
    dd_offset = 112 if is_pe64 else 96
    struct.pack_into("<I", opt, dd_offset - 4, 16)  # NumberOfRvaAndSizes
    struct.pack_into("<II", opt, dd_offset, sec_rva, len(edata))  # Export Directory

    sec_hdr = bytearray(40)
    sec_hdr[0:7] = b".edata\x00"
    struct.pack_into("<IIII", sec_hdr, 8, len(edata), sec_rva, len(edata), sec_raw)

    header = bytes(dos) + b"PE\x00\x00" + coff + bytes(opt) + bytes(sec_hdr)
    pad = b"\x00" * (sec_raw - len(header))
    return header + pad + bytes(edata)


def _write_pe_with_exports(path: Path, machine: int, exports: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_make_pe_with_exports(machine, exports))
    return path


def _make_private_python(install_root: Path) -> Path:
    try:
        from tests._voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )
    except ImportError:
        from _voice_private_python import (
            install_fake_gpu_torch_for_host,
            install_valid_private_python,
        )

    result = install_valid_private_python(install_root)
    install_fake_gpu_torch_for_host(install_root)
    return result


def _patch_all_tier_statuses(
    monkeypatch: pytest.MonkeyPatch,
    *,
    gpt_sovits: dict[str, Any] | None = None,
    moss: dict[str, Any] | None = None,
    voicelab: dict[str, Any] | None = None,
    cosyvoice3: dict[str, Any] | None = None,
    indextts25: dict[str, Any] | None = None,
) -> None:
    default_gsv = {
        "ready": False,
        "weights_ready": False,
        "code_ready": False,
        "python_exe": "",
        "reason_zh": "GPT-SoVITS v2ProPlus missing",
    }
    default_c3 = {
        "ready": False,
        "runtime_ready": False,
        "model_ready": False,
        "frontend_ready": False,
        "has_vulkan_dll": False,
        "has_cuda_dll": False,
        "ggml_backend": "vulkan",
        "summary_zh": "CosyVoice3 missing",
    }
    default_indextts25 = {
        "ready": False,
        "backend": "cpu",
        "root_dir": "",
        "summary_zh": "IndexTTS 2.5 missing",
    }
    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda runtime_dir, audio_config=None: dict(
            gpt_sovits if gpt_sovits is not None else default_gsv
        ),
    )
    monkeypatch.setattr(
        veg,
        "_safe_call_cosyvoice3_status",
        lambda runtime_dir: dict(cosyvoice3 if cosyvoice3 is not None else default_c3),
    )
    monkeypatch.setattr(
        veg,
        "_safe_call_indextts25_status",
        lambda runtime_dir, audio_config=None: dict(
            indextts25 if indextts25 is not None else default_indextts25
        ),
    )


# ---------------------------------------------------------------------------
# 1. Fingerprint sharing vs partitioning, safe slots, Chinese+space paths
# ---------------------------------------------------------------------------


def test_fingerprint_sharing_and_partitioning(tmp_path: Path) -> None:
    data_dir = tmp_path / "中文 安装目录" / "data"
    fp_a = veg.component_fingerprint(version="1.0.0", arch="x64", backend="cuda", sha256="abc")
    fp_b = veg.component_fingerprint(version="1.0.0", arch="x64", backend="cuda", sha256="abc")
    fp_cpu = veg.component_fingerprint(version="1.0.0", arch="x64", backend="cpu", sha256="abc")
    fp_v2 = veg.component_fingerprint(version="2.0.0", arch="x64", backend="cuda", sha256="abc")

    assert fp_a == fp_b
    assert fp_a != fp_cpu
    assert fp_a != fp_v2

    slot_a = veg.resolve_component_slot(
        data_dir,
        "onnxruntime",
        version="1.0.0",
        arch="x64",
        backend="cuda",
        sha256="abc",
        create=True,
    )
    slot_b = veg.resolve_component_slot(
        data_dir, "onnxruntime", version="1.0.0", arch="x64", backend="cuda", sha256="abc"
    )
    slot_cpu = veg.resolve_component_slot(
        data_dir, "onnxruntime", version="1.0.0", arch="x64", backend="cpu", sha256="abc"
    )
    assert slot_a == slot_b
    assert slot_a.is_dir()
    assert slot_a != slot_cpu
    assert veg._is_within(slot_a, veg.voice_deps_root(data_dir))


@pytest.mark.parametrize(
    "bad_id",
    ["", "../escape", "..\\escape", "a/b", "a\\b", "C:evil", "/abs/path", ".hidden"],
)
def test_resolve_component_slot_rejects_traversal(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(ValueError):
        veg.resolve_component_slot(tmp_path / "data", bad_id)


def test_storage_policy_exposes_voice_deps_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "OpenVTS 中文" / "data"
    paths = storage_policy.resolve_storage_paths(data_dir)
    assert paths.voice_deps_dir == paths.tts_runtime_dir / "deps"
    overrides = storage_policy.storage_env_overrides(paths)
    assert overrides["OPENVTS_VOICE_DEPS_DIR"] == str(paths.voice_deps_dir)


# ---------------------------------------------------------------------------
# 2. Environment sanitization & no caller mutation
# ---------------------------------------------------------------------------


def test_sanitize_dependency_env_strips_dev_vars_without_mutation(tmp_path: Path) -> None:
    data_dir = tmp_path / "中文 空间" / "data"
    private_dir = tmp_path / "中文 空间" / "runtime" / "python"
    caller_env = {
        "PATH": r"C:\DevPython;C:\Users\dev\AppData\Local\Programs\Python;/opt/dev/bin",
        "PYTHONPATH": r"C:\dev\site-packages",
        "PYTHONHOME": r"C:\DevPython",
        "PYTHONUSERBASE": r"C:\Users\dev\AppData\Roaming\Python",
        "PIP_TARGET": r"C:\bad\target",
        "PIP_PREFIX": r"C:\bad\prefix",
        "PIP_ROOT": r"C:\bad\root",
        "PIP_BUILD_TRACKER": r"C:\bad\tracker",
        "SYSTEMROOT": r"C:\Windows",
        "KEEP_ME": "yes",
    }
    snapshot_before = dict(caller_env)

    sanitized = veg.sanitize_dependency_env(data_dir, env=caller_env, private_dir=private_dir)

    assert caller_env == snapshot_before
    for stripped in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_ROOT",
        "PIP_BUILD_TRACKER",
    ):
        assert stripped not in sanitized
    assert sanitized["PYTHONNOUSERSITE"] == "1"
    assert "DevPython" not in sanitized["PATH"]
    assert "/opt/dev/bin" not in sanitized["PATH"]
    assert str(private_dir.absolute()) in sanitized["PATH"]
    assert sanitized["OPENVTS_VOICE_DEPS_DIR"] == str(veg.voice_deps_root(data_dir))
    assert sanitized["HF_HOME"].startswith(str(data_dir.absolute()))
    assert sanitized["NLTK_DATA"].startswith(str(data_dir.absolute()))
    assert sanitized["TORCH_HOME"].startswith(str(data_dir.absolute()))
    assert sanitized["KEEP_ME"] == "yes"


# ---------------------------------------------------------------------------
# 3 & 4. Candidate-only audio.cpp resampler probe (PE arch + 24kHz/16kHz + log)
# ---------------------------------------------------------------------------


def test_audio_cpp_probe_missing_runtime(tmp_path: Path) -> None:
    res = veg.probe_audio_cpp_resampler(tmp_path / "does_not_exist")
    assert res["status"] == veg.STATUS_MISSING
    assert res["has_soxr_dll"] is False
    assert res["reference_rate_hz"] == 24000
    assert res["encoder_rate_hz"] == 16000


def test_audio_cpp_probe_missing_dll_degraded(tmp_path: Path) -> None:
    rt = tmp_path / "audio_cpp"
    _write_pe(rt / "audiocpp_server.exe", 0x8664)
    res = veg.probe_audio_cpp_resampler(rt)
    assert res["status"] == veg.STATUS_DEGRADED
    assert res["runtime_arch"] == "x64"
    assert res["has_soxr_dll"] is False
    assert res["resampling_required"] is True
    assert res["warning_zh"]


def test_audio_cpp_probe_x86_dll_degraded(tmp_path: Path) -> None:
    rt = tmp_path / "audio_cpp"
    _write_pe(rt / "audiocpp_cli.exe", 0x8664)
    _write_pe(rt / "soxr.dll", 0x014C)
    res = veg.probe_audio_cpp_resampler(rt)
    assert res["status"] == veg.STATUS_DEGRADED
    assert res["runtime_arch"] == "x64"
    assert res["soxr_arch"] == "x86"


def test_audio_cpp_probe_x64_dll_is_unverified_never_pass(tmp_path: Path) -> None:
    rt = tmp_path / "audio_cpp"
    _write_pe(rt / "audiocpp_server.exe", 0x8664)
    _write_pe_with_exports(rt / "libsoxr.dll", 0x8664, list(veg._REQUIRED_SOXR_EXPORTS))
    res = veg.probe_audio_cpp_resampler(rt)
    assert res["status"] == veg.STATUS_UNVERIFIED
    assert res["status"] != veg.STATUS_PASS
    assert res["has_soxr_dll"] is True
    assert res["soxr_exports_valid"] is True
    assert res["soxr_arch"] == "x64"
    assert res["runtime_arch"] == "x64"


def test_audio_cpp_probe_log_warning_forces_degraded(tmp_path: Path) -> None:
    rt = tmp_path / "audio_cpp"
    _write_pe(rt / "audiocpp_server.exe", 0x8664)
    _write_pe_with_exports(rt / "soxr.dll", 0x8664, list(veg._REQUIRED_SOXR_EXPORTS))
    log = (
        "[warn] VoxCPM AudioVAE encoder libsoxr resampling unavailable; "
        "falling back to linear resampling: library was not found"
    )
    res = veg.probe_audio_cpp_resampler(rt, log_text=log)
    assert res["status"] == veg.STATUS_DEGRADED
    assert res["fallback_warning_detected"] is True


def test_audio_cpp_probe_16khz_no_resampling_warning(tmp_path: Path) -> None:
    rt = tmp_path / "audio_cpp"
    _write_pe(rt / "audiocpp_server.exe", 0x8664)
    res = veg.probe_audio_cpp_resampler(rt, reference_rate_hz=16000, encoder_rate_hz=16000)
    assert res["reference_rate_hz"] == 16000
    assert res["encoder_rate_hz"] == 16000
    assert res["resampling_required"] is False
    assert res["warning_zh"] == ""
    assert res["status"] == veg.STATUS_UNVERIFIED


# ---------------------------------------------------------------------------
# 5. CosyVoice3 backend evaluator
# ---------------------------------------------------------------------------


def test_evaluate_cosyvoice3_backend_gpu_vs_cpu() -> None:
    cpu_only_status = {
        "runtime_ready": True,
        "model_ready": True,
        "frontend_ready": True,
        "has_vulkan_dll": False,
        "has_cuda_dll": False,
    }
    vk_req = veg.evaluate_cosyvoice3_backend(cpu_only_status, requested_backend="vulkan")
    assert vk_req["status"] == veg.STATUS_DEGRADED
    assert vk_req["active_backend"] == "cpu"

    cuda_req = veg.evaluate_cosyvoice3_backend(cpu_only_status, requested_backend="cuda")
    assert cuda_req["status"] == veg.STATUS_DEGRADED
    assert cuda_req["active_backend"] == "cpu"

    cpu_req = veg.evaluate_cosyvoice3_backend(cpu_only_status, requested_backend="cpu")
    assert cpu_req["status"] == veg.STATUS_PASS
    assert cpu_req["active_backend"] == "cpu"

    vk_entries = [{"name": "CPU", "description": "x64"}, {"name": "Vulkan0", "description": "GPU"}]
    vk_ok = veg.evaluate_cosyvoice3_backend(
        cpu_only_status, requested_backend="vulkan", entries=vk_entries
    )
    assert vk_ok["status"] == veg.STATUS_PASS
    assert vk_ok["active_backend"] == "vulkan"


# ---------------------------------------------------------------------------
# 6. Tier independence & status rules
# ---------------------------------------------------------------------------


def test_tier_independence_and_fallback_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        from tests._voice_private_python import patch_gpu_hardware
    except ImportError:
        from _voice_private_python import patch_gpu_hardware

    patch_gpu_hardware(monkeypatch, vendor="AMD")
    data_dir = tmp_path / "app" / "data"

    # Low/medium GPT-SoVITS v2ProPlus ready + high missing => low/medium pass, high missing.
    # Provide a valid GPU torch wheel stub + matching AMD hardware report so medium GPU check
    # passes deterministically regardless of host GPU.
    torch_ver_py = (
        tmp_path
        / "app"
        / "runtime"
        / "python"
        / "Lib"
        / "site-packages"
        / "torch"
        / "version.py"
    )
    torch_ver_py.parent.mkdir(parents=True, exist_ok=True)
    torch_ver_py.write_text(
        "__version__ = '2.11.0+rocm10.0.0'\ncuda = None\nhip = '10.0.0'\n",
        encoding="utf-8",
    )
    amd_hw = {
        "gpu_supported": True,
        "gpu_support_reason": "",
        "best_gpu": {"vendor": "AMD", "is_discrete": True, "is_virtual_filtered": False},
        "adapters": [{"vendor": "AMD", "is_discrete": True, "is_virtual_filtered": False}],
    }
    _patch_all_tier_statuses(
        monkeypatch,
        gpt_sovits={
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )
    low = veg.check_tier_readiness("low", data_dir)
    medium = veg.check_tier_readiness("medium", data_dir, hardware_report=amd_hw)
    high = veg.check_tier_readiness("high", data_dir)
    assert low["status"] == veg.STATUS_PASS
    assert low["engine"] == "gpt_sovits_v2proplus"
    assert medium["status"] == veg.STATUS_PASS
    assert medium["engine"] == "gpt_sovits_v2proplus"
    assert medium["backend"] == "rocm"
    assert high["status"] == veg.STATUS_MISSING

    # GPT-SoVITS missing + legacy MOSS/OpenVoice ready => low/medium stay missing (no silent fallback).
    _patch_all_tier_statuses(
        monkeypatch,
        moss={"ready": True, "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]}},
        voicelab={"ready": True},
    )
    assert veg.check_tier_readiness("low", data_dir)["status"] == veg.STATUS_MISSING
    assert veg.check_tier_readiness("medium", data_dir)["status"] == veg.STATUS_MISSING

    # High CosyVoice3 ready without legacy OpenVoice bridge:
    # - ZH/EN regular path passes with optional GPT anchor generator.
    # - JP / ja / ja-JP path is explicitly degraded across all tiers (0.7.8 ZH/EN only).
    _patch_all_tier_statuses(
        monkeypatch,
        cosyvoice3={
            "ready": True,
            "runtime_ready": True,
            "model_ready": True,
            "frontend_ready": True,
            "has_vulkan_dll": True,
            "has_cuda_dll": False,
            "ggml_backend": "vulkan",
        },
        voicelab={"ready": False},
    )
    high_no_bridge = veg.check_tier_readiness("high", data_dir)
    assert high_no_bridge["status"] == veg.STATUS_PASS
    assert high_no_bridge["detail"]["language_supported"] is True
    assert high_no_bridge["detail"]["jp_unsupported"] is False
    assert "bridge_required" not in high_no_bridge["detail"]
    comp_map = {c["id"]: c for c in high_no_bridge["components"]}
    assert comp_map["cosyvoice3_gguf"]["required"] is True
    assert comp_map["gpt_sovits_anchor_generator"]["required"] is False
    from types import SimpleNamespace

    for jp_code in ("JP", "ja", "ja-JP"):
        high_jp = veg.check_tier_readiness(
            "high",
            data_dir,
            audio_config=SimpleNamespace(tts_language=jp_code, tts_cosyvoice3_backend="vulkan"),
        )
        assert high_jp["status"] == veg.STATUS_DEGRADED
        assert high_jp["detail"]["language_supported"] is False
        assert high_jp["detail"]["jp_unsupported"] is True
        assert "bridge_required" not in high_jp["detail"]

    # Missing CosyVoice3 even with legacy bridge ready must stay missing.
    _patch_all_tier_statuses(
        monkeypatch,
        cosyvoice3={"ready": False},
        voicelab={"ready": True},
    )
    assert veg.check_tier_readiness("high", data_dir)["status"] == veg.STATUS_MISSING

    # xhigh ready but root_dir outside data/install root => unverified.
    outside_root = tmp_path / "external_other_dir" / "indextts25"
    _patch_all_tier_statuses(
        monkeypatch,
        indextts25={
            "ready": True,
            "backend": "cpu",
            "root_dir": str(outside_root),
        },
    )
    xhigh_ext = veg.check_tier_readiness("xhigh", data_dir, install_root=tmp_path / "app")
    assert xhigh_ext["status"] == veg.STATUS_UNVERIFIED


# ---------------------------------------------------------------------------
# 7. Private-Python vs global/dev Python rule & full check_voice_environment
# ---------------------------------------------------------------------------


def test_private_python_rule_and_candidate_non_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "OpenVTS 中文安装"
    data_dir = install_root / "data"
    _patch_all_tier_statuses(
        monkeypatch,
        gpt_sovits={
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )

    # Without app-private interpreter, release readiness is unverified (never borrows dev Python).
    report_no_py = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        install_root=install_root,
        candidate_dirs={"voxcpm2": tmp_path / "missing_voxcpm"},
    )
    assert report_no_py["private_python"]["status"] == veg.STATUS_UNVERIFIED
    assert report_no_py["tiers"]["low"]["status"] == veg.STATUS_UNVERIFIED
    assert report_no_py["overall_status"] == veg.STATUS_UNVERIFIED
    assert report_no_py["candidates"]["voxcpm2"]["integrated"] is False
    assert report_no_py["candidates"]["index25"]["integrated"] is True

    # Passing an external Python outside <install>/runtime/python is also unverified.
    ext_py = tmp_path / "dev_python" / "python.exe"
    ext_py.parent.mkdir(parents=True, exist_ok=True)
    ext_py.write_bytes(b"dev")
    report_ext_py = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        install_root=install_root,
        python_executable=ext_py,
    )
    assert report_ext_py["private_python"]["status"] == veg.STATUS_UNVERIFIED
    assert report_ext_py["overall_status"] == veg.STATUS_UNVERIFIED

    # With app-private interpreter present, low passes even though
    # high/xhigh/candidates are missing.
    _make_private_python(install_root)
    report_ok = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        install_root=install_root,
        candidate_dirs={"voxcpm2": tmp_path / "missing_voxcpm"},
    )
    assert report_ok["private_python"]["status"] == veg.STATUS_PASS
    assert report_ok["tiers"]["low"]["status"] == veg.STATUS_PASS
    assert report_ok["tiers"]["high"]["status"] == veg.STATUS_MISSING
    assert report_ok["overall_status"] == veg.STATUS_PASS


def test_deep_probe_import_failure_downgrades_green_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    _make_private_python(install_root)
    _patch_all_tier_statuses(
        monkeypatch,
        gpt_sovits={
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )

    failed_probe = {
        "ok": False,
        "modules": {},
        "errors": {"torch": "ImportError: simulated missing module"},
        "providers": [],
        "returncode": 1,
        "sys_executable": "",
    }
    monkeypatch.setattr(veg, "probe_python_runtime", lambda *a, **k: dict(failed_probe))

    report = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        install_root=install_root,
        deep=True,
    )
    assert report["tiers"]["low"]["status"] == veg.STATUS_MISSING
    assert any("torch" in reason for reason in report["tiers"]["low"]["reasons"])
    assert report["overall_status"] == veg.STATUS_MISSING

    ok_probe = {
        "ok": True,
        "modules": {
            "torch": "2.3.1+cpu",
            "numpy": "1.26.4",
            "soundfile": "0.13.1",
            "transformers": "4.49.0",
        },
        "errors": {},
        "providers": [],
        "returncode": 0,
        "sys_executable": str(install_root / "runtime" / "python" / "python.exe"),
    }
    monkeypatch.setattr(veg, "probe_python_runtime", lambda *a, **k: dict(ok_probe))
    report_ok = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        install_root=install_root,
        deep=True,
    )
    assert report_ok["tiers"]["low"]["status"] == veg.STATUS_PASS


# ---------------------------------------------------------------------------
# 8. Atomic manifest repair, relative paths, rollback, and non-destructive guarantee
# ---------------------------------------------------------------------------


def test_manifest_repair_rebuilds_corrupt_and_uses_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "便携 语音目录"
    data_dir = install_root / "data"
    _make_private_python(install_root)
    _patch_all_tier_statuses(monkeypatch)

    # Pre-existing user config & model file must remain untouched.
    cfg_file = data_dir / "config.yaml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("user_setting: keep\n", encoding="utf-8")
    model_file = data_dir / "tts_runtime" / "moss_tts_nano" / "dummy.onnx"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(b"MODEL-BYTES")

    manifest_path = veg.voice_dependency_manifest_path(data_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("{corrupt json", encoding="utf-8")

    res = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert res["manifest_repaired"] is True
    assert res["environment_repaired"] is False
    assert res["repaired"] is False
    assert res["status"] == veg.STATUS_UNVERIFIED
    assert "rebuilt_corrupt_manifest" in res["actions"]

    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == veg.VOICE_ENV_SCHEMA_VERSION
    assert not os.path.isabs(parsed["runtime_root"])
    assert not os.path.isabs(parsed["deps_root"])
    for val in parsed["caches"].values():
        assert veg._is_safe_relative_manifest_path(val)
    for comp in parsed["components"]:
        assert veg._is_safe_relative_manifest_path(comp.get("relative_path", ""))

    # User config and model weights are untouched.
    assert cfg_file.read_text(encoding="utf-8") == "user_setting: keep\n"
    assert model_file.read_bytes() == b"MODEL-BYTES"


def test_manifest_write_failure_preserves_prior_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    _patch_all_tier_statuses(monkeypatch)

    manifest_path = veg.write_voice_dependency_manifest(data_dir, install_root=install_root)
    original_text = manifest_path.read_text(encoding="utf-8")

    def _boom(src: Any, dst: Any) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(veg.os, "replace", _boom)

    res = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert res["repaired"] is False
    assert res["preserved_previous"] is True
    assert manifest_path.read_text(encoding="utf-8") == original_text


# ---------------------------------------------------------------------------
# 9. Isolated python probe smoke test (stdlib-only)
# ---------------------------------------------------------------------------


def test_probe_python_runtime_stdlib_smoke(tmp_path: Path) -> None:
    res = veg.probe_python_runtime(
        sys.executable,
        ["json"],
        data_dir=tmp_path / "data",
        timeout=15.0,
    )
    assert res["ok"] is True
    assert "json" in res["modules"]
    assert res["errors"] == {}
    assert isinstance(res["sys_path"], list)
    assert isinstance(res["providers"], list)
    assert res["python_exe"] == str(Path(sys.executable))

    missing = veg.probe_python_runtime(tmp_path / "no_such_python", ["json"])
    assert missing["ok"] is False
    assert "python_exe" in missing["errors"]


def test_voice_bootstraps_do_not_fallback_to_global_python() -> None:
    """Static guard: installers must not silently select PATH/global Python."""
    root = Path(__file__).resolve().parents[1]
    for name in (
        "bootstrap_voicelab.ps1",
        "bootstrap_cosyvoice.ps1",
    ):
        text = (root / "scripts" / name).read_text(encoding="utf-8-sig")
        assert "Get-Command python" not in text, name
        assert "Get-Command py" not in text, name
        assert ".venv\\Scripts\\python.exe" not in text, name

    storage_common = (root / "scripts" / "storage_common.ps1").read_text(
        encoding="utf-8-sig"
    )
    assert "VoiceDepsDir = Join-Path $tts 'deps'" in storage_common
    assert "$env:OPENVTS_VOICE_DEPS_DIR" in storage_common
    assert "$env:PYTHONNOUSERSITE = '1'" in storage_common
