"""Round-6 targeted regression tests (P1/P2) for real private Python validation & unified gate.

Covers:
- P1: Layered private Python validation (missing, 0-byte empty, text garbage,
  non-interpreter PE without executing it, corrupt Python-like PE, valid root
  interpreter, and valid venv-layout interpreter) + file-identity cache and
  in-process invalidation.
- P2: Unified ``resolve_runtime_probe_gate`` across SettingsDialog,
  VoicePackPanel, RunningView, VoiceEngineInstallWorker,
  prompt_and_install_voice_engine, preflight, doctor, and repair_voice_environment;
  repair-vs-migration hint separation; source-mode non-blocking; STT/VAD
  preservation; external-path precedence when both issues exist.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from openvts_live import cli
from openvts_live.storage import model_downloader
from openvts_live.storage import voice_env_guard as veg
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets import preflight_panel

try:
    from tests._voice_private_python import install_valid_private_python
except ImportError:
    from _voice_private_python import install_valid_private_python


@pytest.fixture(autouse=True)
def _offline_env_and_clean_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    veg.clear_private_python_cache()


def _ensure_qapp() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_minimal_pe_exe(*, machine: int = 0x8664, extra_payload: bytes = b"") -> bytes:
    """Build a minimal structurally valid PE32/PE32+ executable with no Python imports."""
    is_pe64 = machine in (0x8664, 0xAA64)
    e_lfanew = 0x40
    opt_size = 0xF0 if is_pe64 else 0xE0
    sec_rva = 0x1000
    sec_raw = 0x200
    payload = extra_payload or b"\x90" * 64
    raw_size = ((len(payload) + 0x1FF) // 0x200) * 0x200

    dos = bytearray(e_lfanew)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, e_lfanew)

    pe_sig = b"PE\x00\x00"
    # characteristics = 0x0002 (IMAGE_FILE_EXECUTABLE_IMAGE), not DLL
    coff = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x0002)

    opt = bytearray(opt_size)
    if is_pe64:
        struct.pack_into("<H", opt, 0, 0x20B)
        struct.pack_into("<I", opt, 108, 16)
    else:
        struct.pack_into("<H", opt, 0, 0x10B)
        struct.pack_into("<I", opt, 92, 16)

    sec = bytearray(40)
    sec[0:8] = b".text\x00\x00\x00"
    struct.pack_into("<IIII", sec, 8, len(payload), sec_rva, raw_size, sec_raw)

    headers = bytes(dos) + pe_sig + coff + bytes(opt) + bytes(sec)
    pad = b"\x00" * max(0, sec_raw - len(headers))
    body = payload + b"\x00" * (raw_size - len(payload))
    return headers + pad + body


def _make_non_python_pe(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        sys_root = Path(os.environ.get("SYSTEMROOT") or r"C:\Windows")
        cmd_exe = sys_root / "System32" / "cmd.exe"
        if cmd_exe.is_file():
            shutil.copy2(cmd_exe, target)
            return target
    host_arch = veg._default_arch_label()
    machine = {"x64": 0x8664, "x86": 0x014C, "arm64": 0xAA64}.get(host_arch, 0x8664)
    target.write_bytes(_make_minimal_pe_exe(machine=machine))
    return target


def _make_packaged_repo(
    tmp_path: Path,
    *,
    tier: str = "low",
    with_valid_python: bool = False,
    venv_layout: bool = False,
) -> tuple[AssetRepository, Path, Path, Path]:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    stt_dir = data_dir / "models" / "stt"
    rt_dir.mkdir(parents=True, exist_ok=True)
    stt_dir.mkdir(parents=True, exist_ok=True)
    # Mark as packaged layout
    launch_marker = install_root / "runtime" / "app" / "launch_app.py"
    launch_marker.parent.mkdir(parents=True, exist_ok=True)
    launch_marker.write_text("# packaged marker\n", encoding="utf-8")

    if with_valid_python:
        install_valid_private_python(install_root, venv_layout=venv_layout)

    repo = AssetRepository(data_dir)
    cfg = repo.load_config()
    cfg.audio.tts_tier = tier  # type: ignore[assignment]
    cfg.audio.tts_runtime_dir = str(rt_dir)
    cfg.audio.stt_models_dir = str(stt_dir)
    repo.save_config(cfg)
    return repo, install_root, data_dir, rt_dir


# ---------------------------------------------------------------------------
# P1: Real private Python validation states & non-execution of non-Python PE
# ---------------------------------------------------------------------------


def test_r6_private_python_validation_states_and_pe_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_root = tmp_path / "app"
    py_name = "python.exe" if os.name == "nt" else "python"
    py_path = install_root / "runtime" / "python" / py_name

    # 1. Missing
    res_missing = veg._check_private_python(install_root)
    assert res_missing["status"] == veg.STATUS_UNVERIFIED
    assert res_missing["valid"] is False
    assert res_missing["exists"] is False
    assert res_missing["state"] == "missing"
    assert "runtime/python" in res_missing["repair_hint"]
    assert "--migrate-storage" not in res_missing["repair_hint"]

    # 2. 0-byte empty file
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"")
    res_empty = veg._check_private_python(install_root)
    assert res_empty["status"] == veg.STATUS_UNVERIFIED
    assert res_empty["valid"] is False
    assert res_empty["exists"] is True
    assert res_empty["state"] == "empty"
    assert "runtime/python" in res_empty["repair_hint"]
    assert "--migrate-storage" not in res_empty["repair_hint"]

    # 3. Text garbage
    py_path.write_bytes(b"stub-python-text-garbage")
    res_text = veg._check_private_python(install_root)
    assert res_text["status"] == veg.STATUS_UNVERIFIED
    assert res_text["valid"] is False
    assert res_text["exists"] is True
    if os.name == "nt":
        assert res_text["state"] == "invalid_format"
    else:
        assert res_text["state"] in ("invalid_format", "invalid_executable", "probe_failed")

    # 4. Non-interpreter PE (e.g. cmd.exe copy on Windows): MUST NOT execute it!
    if os.name == "nt":
        _make_non_python_pe(py_path)
        real_run = subprocess.run

        def _forbid_run(*_a: Any, **_kw: Any) -> Any:
            pytest.fail("Non-Python PE executable must be rejected statically without execution")

        monkeypatch.setattr(veg.subprocess, "run", _forbid_run)
        res_non_py = veg._check_private_python(install_root)
        monkeypatch.setattr(veg.subprocess, "run", real_run)
        assert res_non_py["status"] == veg.STATUS_UNVERIFIED
        assert res_non_py["valid"] is False
        assert res_non_py["state"] == "non_interpreter"
        assert "--migrate-storage" not in res_non_py["repair_hint"]

        # 5. Corrupt Python-like PE (has launcher markers but broken executable body)
        host_arch = veg._default_arch_label()
        machine = {"x64": 0x8664, "x86": 0x014C, "arm64": 0xAA64}.get(host_arch, 0x8664)
        py_path.write_bytes(
            _make_minimal_pe_exe(
                machine=machine,
                extra_payload=b"python-launcher-for-windows\x00pyvenv.cfg\x00",
            )
        )
        res_corrupt = veg._check_private_python(install_root)
        assert res_corrupt["status"] == veg.STATUS_UNVERIFIED
        assert res_corrupt["valid"] is False
        assert res_corrupt["state"] in ("invalid_executable", "probe_failed")

    # 6. Valid root private Python
    install_valid_private_python(install_root, venv_layout=False)
    res_valid = veg._check_private_python(install_root)
    assert res_valid["status"] == veg.STATUS_PASS
    assert res_valid["valid"] is True
    assert res_valid["exists"] is True
    assert res_valid["state"] == "valid"
    assert res_valid["repair_hint"] == ""

    # 7. Valid venv-layout private Python (runtime/python/Scripts/python.exe + pyvenv.cfg)
    venv_root = tmp_path / "app_venv"
    venv_exe = install_valid_private_python(venv_root, venv_layout=True)
    res_venv = veg._check_private_python(venv_root)
    assert res_venv["status"] == veg.STATUS_PASS
    assert res_venv["valid"] is True
    assert res_venv["state"] == "valid"
    assert Path(res_venv["path"]).resolve() == venv_exe.resolve()


# ---------------------------------------------------------------------------
# P1/P2: Shallow/deep guard, preflight, doctor, and repair entry behavior
# ---------------------------------------------------------------------------


def test_r6_guard_preflight_doctor_and_repair_reflect_private_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, install_root, data_dir, rt_dir = _make_packaged_repo(
        tmp_path, tier="low", with_valid_python=False
    )
    py_name = "python.exe" if os.name == "nt" else "python"
    py_path = install_root / "runtime" / "python" / py_name
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"not-valid-python")

    # Mock tier runtime statuses as ready so only private Python validity decides readiness.
    monkeypatch.setattr(
        veg,
        "_safe_call_moss_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
        },
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": True})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda _rt, verify_deps=True: {"ready": True, "summary_zh": "已就绪"},
    )
    from openvts_live.storage import gpt_sovits_assets

    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )
    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda _rt, **_k: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )
    monkeypatch.setattr(
        "openvts_live.storage.moss_nano_assets.moss_nano_runtime_status",
        lambda _rt, **_k: {
            "ready": True,
            "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
        },
    )
    monkeypatch.setattr(preflight_panel, "get_llm_probe_info", lambda _r, _c: ("ok", "", ""))
    monkeypatch.setattr(preflight_panel, "list_input_devices", lambda: [])
    monkeypatch.setattr(preflight_panel, "detect_virtual_cable_devices", lambda: [])
    monkeypatch.setattr(
        cli,
        "_probe_audio_devices_for_doctor",
        lambda: {"output_device_count": 1, "input_device_count": 1},
        raising=False,
    )

    # 1. Shallow & deep check_voice_environment downgrade low to unverified
    shallow = veg.check_voice_environment(data_dir, active_tier="low", deep=False)
    deep = veg.check_voice_environment(data_dir, active_tier="low", deep=True)
    for rep in (shallow, deep):
        assert rep["private_python"]["status"] == veg.STATUS_UNVERIFIED
        assert rep["private_python"]["valid"] is False
        assert rep["tiers"]["low"]["status"] == veg.STATUS_UNVERIFIED
        assert rep["overall_status"] == veg.STATUS_UNVERIFIED
        assert "--migrate-storage" not in rep["repair_hint"]
        assert "runtime/python" in rep["repair_hint"]

    # 2. tts_tier_runtime_ready & preflight snapshot
    cfg = repo.load_config()
    ok_tier, reason_tier = preflight_panel.tts_tier_runtime_ready(
        "low", cfg.audio, data_dir=data_dir
    )
    assert ok_tier is False
    assert "--migrate-storage" not in reason_tier

    hw_stub = {"recommended_tier": "low", "best_gpu": None, "vram_gb": 0.0, "gpus": []}
    snap = preflight_panel.collect_preflight_snapshot(
        repo, vts_ready=True, hardware_report=hw_stub
    )
    assert snap["tts_ready"] is False
    assert snap["tts_tier_ready"] is False

    # 3. doctor tts.ready is False and does not claim ready or migration
    doc_bad = cli.run_doctor(skip_vts=True, data_dir=data_dir)
    assert doc_bad["voice_environment"]["private_python"]["status"] == veg.STATUS_UNVERIFIED
    assert doc_bad["tts"]["ready"] is False
    assert "已就绪" not in doc_bad["tts"]["status"]
    assert "--migrate-storage" not in doc_bad["tts"]["status"]

    # 4. repair_voice_environment remains available and reports unverified (not pass)
    repair_res = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert repair_res["manifest_repaired"] is True
    assert repair_res["status"] == veg.STATUS_UNVERIFIED
    assert repair_res["environment_repaired"] is False
    assert Path(repair_res["manifest_path"]).is_file()

    # 5. Restoring a valid private Python immediately clears the block in-process
    install_valid_private_python(install_root, venv_layout=False)
    shallow_ok = veg.check_voice_environment(data_dir, active_tier="low", deep=False)
    assert shallow_ok["private_python"]["status"] == veg.STATUS_PASS
    assert shallow_ok["private_python"]["valid"] is True
    assert shallow_ok["tiers"]["low"]["status"] == veg.STATUS_PASS
    assert shallow_ok["overall_status"] == veg.STATUS_PASS

    ok_after, _ = preflight_panel.tts_tier_runtime_ready("low", cfg.audio, data_dir=data_dir)
    assert ok_after is True
    snap_ok = preflight_panel.collect_preflight_snapshot(
        repo, vts_ready=True, hardware_report=hw_stub
    )
    assert snap_ok["tts_ready"] is True
    assert snap_ok["tts_tier_ready"] is True


# ---------------------------------------------------------------------------
# P2: Real offscreen UI widgets (SettingsDialog, VoicePackPanel, RunningView,
#     VoiceEngineInstallWorker, prompt_and_install_voice_engine) + STT/VAD
# ---------------------------------------------------------------------------


def test_r6_ui_gates_block_invalid_private_python_and_preserve_stt_vad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    from openvts_live.storage import cosyvoice3_assets, indextts25_assets, moss_nano_assets
    from openvts_live.ui.widgets import running_view as rv_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod
    from openvts_live.ui.widgets import voice_pack_panel as vpp_mod

    repo, install_root, data_dir, rt_dir = _make_packaged_repo(
        tmp_path, tier="low", with_valid_python=False
    )
    py_name = "python.exe" if os.name == "nt" else "python"
    py_path = install_root / "runtime" / "python" / py_name
    _make_non_python_pe(py_path)

    probe_calls: list[str] = []

    def _rec_vl(*_a: Any, **_k: Any) -> dict[str, Any]:
        probe_calls.append("voicelab")
        return {"ready": True, "cosyvoice3_ready": True}

    def _rec_moss(*_a: Any, **_k: Any) -> dict[str, Any]:
        probe_calls.append("moss")
        return {"ready": True, "ep": {"has_cuda": False}, "deps": {"ok": True}}

    def _rec_indextts25(*_a: Any, **_k: Any) -> dict[str, Any]:
        probe_calls.append("indextts25")
        return {"ready": True, "backend": "cpu"}

    def _rec_c3(*_a: Any, **_k: Any) -> dict[str, Any]:
        probe_calls.append("cosyvoice3")
        return {"ready": True, "ggml_backend": "vulkan"}

    from openvts_live.storage import gpt_sovits_assets

    def _rec_gsv(*_a: Any, **_k: Any) -> dict[str, Any]:
        probe_calls.append("gpt_sovits")
        return {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        }

    monkeypatch.setattr(model_downloader, "voicelab_runtime_status", _rec_vl)
    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _rec_gsv)
    monkeypatch.setattr(moss_nano_assets, "moss_nano_runtime_status", _rec_moss)
    monkeypatch.setattr(indextts25_assets, "indextts25_runtime_status", _rec_indextts25)
    monkeypatch.setattr(vid_mod, "indextts25_runtime_status", _rec_indextts25)
    monkeypatch.setattr(cosyvoice3_assets, "cosyvoice3_runtime_status", _rec_c3)

    # 1. SettingsDialog
    dlg = sd_mod.SettingsDialog(repo)
    try:
        probe_calls.clear()
        status = dlg._refresh_voicelab_status()
        dlg._refresh_tts_device_hint()
        assert status["ready"] is False
        assert status["blocked"] is True
        assert status["blocked_reason"] == "private_python_invalid"
        assert "修复" in status["reason_zh"]
        assert "runtime/python" not in status["reason_zh"]
        assert "--migrate-storage" not in status["reason_zh"]
        assert "runtime/python" in status["detail_zh"]
        assert "迁移" not in dlg.voicelab_status_badge.text()
        assert "修复" in dlg.voicelab_status_badge.text()
        assert dlg.voicelab_status_badge.styleSheet() == sd_mod.MISSING_BADGE_STYLE
        assert "修复" in dlg.tts_device_status_label.text()
        assert "runtime/python" in dlg.tts_device_status_label.toolTip()
        assert "迁移" not in dlg.tts_device_status_label.text()

        # Install click blocked with repair hint, no confirmation dialog
        monkeypatch.setattr(
            sd_mod,
            "ask_confirm",
            lambda *_a, **_k: pytest.fail("ask_confirm must not open when private Python invalid"),
        )
        dlg._on_voicelab_install_clicked()
        assert "修复" in dlg.voicelab_progress_label.text()
        assert "runtime/python" not in dlg.voicelab_progress_label.text()
        assert "runtime/python" in dlg.voicelab_progress_label.toolTip()
        assert "--migrate-storage" not in dlg.voicelab_progress_label.text()
        assert probe_calls == []
    finally:
        dlg.close()
        dlg.deleteLater()

    # 2. VoicePackPanel: TTS blocked with repair hint, STT/VAD readiness preserved
    def _fake_voice_readiness(
        _tts_dir: Any, _stt_dir: Any, *, probe_tts: bool = True, audio_config: Any = None
    ) -> dict[str, Any]:
        _ = audio_config
        if probe_tts:
            probe_calls.append("readiness_tts")
        return {
            "tts_ready": bool(probe_tts),
            "stt_ready": True,
            "vad_ready": True,
            "stt_all_ready": True,
            "all_ready": bool(probe_tts),
            "stt_status_zh": "已就绪",
            "tts_status_zh": "已就绪" if probe_tts else "未检测",
        }

    monkeypatch.setattr(vpp_mod, "get_ui_voice_model_readiness", _fake_voice_readiness)
    panel = vpp_mod.VoicePackPanel(repo, show_badges=True)
    try:
        probe_calls.clear()
        panel.refresh_state()
        rd = panel.readiness()
        assert rd["tts_ready"] is False
        assert rd["all_ready"] is False
        assert rd["tts_probe_blocked"] is True
        assert rd["stt_ready"] is True
        assert rd["vad_ready"] is True
        assert "修复" in rd["tts_status_zh"]
        assert "迁移" not in rd["tts_status_zh"]
        assert "修复" in rd["hint_zh"]
        assert "--migrate-storage" not in rd["hint_zh"]
        assert "runtime/python" in rd["detail_zh"]
        assert "已就绪" in panel.hearing_badge.text()
        assert probe_calls == []
    finally:
        panel.close()
        panel.deleteLater()

    # 3. RunningView: _tts_ready False, chip shows repair (not migration)
    monkeypatch.setattr(rv_mod, "get_llm_probe_info", lambda _r, _c: ("ok", "", ""))
    monkeypatch.setattr(rv_mod, "get_ui_voice_model_readiness", _fake_voice_readiness)
    rv = rv_mod.RunningViewWidget(repo)
    try:
        probe_calls.clear()
        rv._refresh_llm_and_voice_chips()
        assert rv._tts_ready is False
        assert "修复" in rv.status_voice.text()
        assert "迁移" not in rv.status_voice.text()
        assert "runtime/python" in rv.status_voice.toolTip()
        assert probe_calls == []
    finally:
        rv.close()
        rv.deleteLater()

    # 4. VoiceEngineInstallWorker._check_status & prompt_and_install_voice_engine
    worker = vid_mod.VoiceEngineInstallWorker(
        tier="low",
        runtime_dir=str(rt_dir),
        data_root=data_dir,
        python_exe="",
        audio_config=repo.load_config().audio,
        cancel_event=threading.Event(),
    )
    w_status = worker._check_status()
    assert w_status["ready"] is False
    assert w_status["blocked"] is True
    assert w_status["blocked_reason"] == "private_python_invalid"
    assert "修复" in w_status["hint_zh"]
    assert "--migrate-storage" not in w_status["hint_zh"]
    assert "runtime/python" in w_status["detail_zh"]
    assert probe_calls == []

    monkeypatch.setattr(
        vid_mod,
        "ask_confirm",
        lambda *_a, **_k: pytest.fail("prompt_and_install_voice_engine must not ask_confirm"),
    )
    ok_prompt, msg_prompt = vid_mod.prompt_and_install_voice_engine(
        None,
        tier="low",
        runtime_dir=str(rt_dir),
        audio_config=repo.load_config().audio,
        data_dir=data_dir,
    )
    assert ok_prompt is False
    assert "修复" in msg_prompt
    assert "runtime/python" not in msg_prompt
    assert "--migrate-storage" not in msg_prompt
    assert probe_calls == []

    # 5. Restoring valid venv-layout private Python restores normal UI behavior
    shutil.rmtree(install_root / "runtime" / "python")
    install_valid_private_python(install_root, venv_layout=True)

    dlg_ok = sd_mod.SettingsDialog(repo)
    try:
        st_ok = dlg_ok._refresh_voicelab_status()
        assert st_ok.get("blocked") is not True
        assert "已就绪" in dlg_ok.voicelab_status_badge.text()
        assert dlg_ok.voicelab_status_badge.styleSheet() == sd_mod.READY_BADGE_STYLE
    finally:
        dlg_ok.close()
        dlg_ok.deleteLater()


# ---------------------------------------------------------------------------
# P1/P2: Source mode, external-path precedence, cache reuse & invalidation
# ---------------------------------------------------------------------------


def test_r6_source_mode_external_precedence_and_cache_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Source-like layout (no runtime/app/launch_app.py and no runtime/python) -> not blocked
    src_root = tmp_path / "source_checkout"
    src_data = src_root / "data"
    src_rt = src_data / "tts_runtime"
    src_rt.mkdir(parents=True, exist_ok=True)
    src_gate = veg.resolve_runtime_probe_gate(src_data, runtime_dir=src_rt)
    assert src_gate["packaged_layout"] is False
    assert src_gate["private_python_expected"] is False
    assert src_gate["blocked"] is False

    # External runtime path in source mode is STILL blocked with migration hint
    ext_rt = tmp_path / "old_external" / "tts_runtime"
    ext_rt.mkdir(parents=True, exist_ok=True)
    src_ext_gate = veg.resolve_runtime_probe_gate(src_data, runtime_dir=ext_rt)
    assert src_ext_gate["blocked"] is True
    assert src_ext_gate["blocked_reason"] == "outside_install_root"
    assert "--migrate-storage" in src_ext_gate["hint_zh"]

    # 2. Both external runtime path AND missing private Python -> external wins primary hint
    pkg_root = tmp_path / "packaged_app"
    pkg_data = pkg_root / "data"
    pkg_data.mkdir(parents=True, exist_ok=True)
    marker = pkg_root / "runtime" / "app" / "launch_app.py"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("# packaged\n", encoding="utf-8")

    both_gate = veg.resolve_runtime_probe_gate(pkg_data, runtime_dir=ext_rt)
    assert both_gate["blocked"] is True
    assert both_gate["blocked_reason"] == "outside_install_root"
    assert "--migrate-storage" in both_gate["hint_zh"]
    assert "--migrate-storage" in both_gate["migration_hint"]
    assert "runtime/python" in both_gate["repair_hint"]

    # 3. Cache reuse on repeated gate calls + automatic invalidation on file restore/delete
    internal_rt = pkg_data / "tts_runtime"
    internal_rt.mkdir(parents=True, exist_ok=True)
    py_name = "python.exe" if os.name == "nt" else "python"
    py_path = pkg_root / "runtime" / "python" / py_name
    py_path.parent.mkdir(parents=True, exist_ok=True)
    py_path.write_bytes(b"corrupt-text")

    gate_bad = veg.resolve_runtime_probe_gate(pkg_data, runtime_dir=internal_rt)
    assert gate_bad["blocked"] is True
    assert gate_bad["blocked_reason"] == "private_python_invalid"

    # Replace with valid private Python in-process (no manual cache clear!)
    install_valid_private_python(pkg_root, venv_layout=False)

    probe_count = 0
    real_probe = veg._run_private_python_probe

    def _counting_probe(candidate: Path, private_root: Path) -> tuple[bool, str, str]:
        nonlocal probe_count
        probe_count += 1
        return real_probe(candidate, private_root)

    monkeypatch.setattr(veg, "_run_private_python_probe", _counting_probe)

    for _ in range(5):
        gate_ok = veg.resolve_runtime_probe_gate(pkg_data, runtime_dir=internal_rt)
        assert gate_ok["blocked"] is False
        assert gate_ok["private_python"]["valid"] is True

    # Cached after the first real launch probe
    assert probe_count == 1

    # Deleting the file immediately invalidates and reports missing
    py_path.unlink()
    gate_deleted = veg.resolve_runtime_probe_gate(pkg_data, runtime_dir=internal_rt)
    assert gate_deleted["blocked"] is True
    assert gate_deleted["blocked_reason"] == "private_python_missing"
    assert gate_deleted["private_python"]["state"] == "missing"
