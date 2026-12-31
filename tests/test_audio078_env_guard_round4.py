"""Round-4 targeted regression tests (G1-G3) for env_guard.

Covers packaged interpreter gate, explicit manifest relative_base, and
external runtime read-only blocking. All tests are offline fixture-level
tests using ``tmp_path`` and ``monkeypatch``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from openvts_live import cli
from openvts_live.storage import model_downloader
from openvts_live.storage import voice_env_guard as veg
from openvts_live.ui.widgets import preflight_panel

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


@pytest.fixture(autouse=True)
def _restore_cwd() -> Any:
    cwd = os.getcwd()
    try:
        yield
    finally:
        os.chdir(cwd)


def _load_launcher_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "launch_app_r4",
        REPO_ROOT / "scripts" / "launch_app.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_private_python(install_root: Path) -> Path:
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    return install_valid_private_python(install_root)


# ---------------------------------------------------------------------------
# G1: Packaged-mode private interpreter gate for launch_app --check/--probe-ready
# ---------------------------------------------------------------------------


def test_g1_source_mode_preserves_ready_and_not_ready_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher_module()
    data_dir = tmp_path / "data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: [])

    gate = launcher._packaged_interpreter_gate()
    assert gate["enforced"] is False
    assert gate["ok"] is True
    assert launcher._runtime_ready() is True
    assert launcher.main(["--probe-ready", "--data-dir", str(data_dir)]) == 0
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 0

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["interpreter_ok"] is True
    assert payload["missing_runtime"] is False
    assert payload["layout"] == "source"
    assert not data_dir.exists()

    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: True)
    assert launcher._runtime_ready() is False
    assert launcher.main(["--probe-ready", "--data-dir", str(data_dir)]) == 1


def test_g1_packaged_missing_runtime_lite_blocks_check_and_probe_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher_module()
    pkg_root = tmp_path / "OpenVTS-Live-Lite"
    (pkg_root / "runtime" / "app").mkdir(parents=True)
    data_dir = pkg_root / "data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", True)
    monkeypatch.setattr(launcher, "ROOT", pkg_root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", pkg_root / "runtime" / "python")
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: [])

    gate = launcher._packaged_interpreter_gate()
    assert gate["enforced"] is True
    assert gate["ok"] is False
    assert gate["missing_runtime"] is True
    assert gate["portable_python"] is False
    assert "missing_private_python" in gate["error"]

    assert launcher._runtime_ready() is False
    assert launcher.main(["--probe-ready", "--data-dir", str(data_dir)]) == 1
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 1

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "not_ready"
    assert payload["ready"] is False
    assert payload["interpreter_ok"] is False
    assert "missing_private_python" in payload["interpreter_error"]
    assert payload["missing_runtime"] is True
    assert payload["maintenance_needed"] is True
    assert payload["portable_python"] is False
    assert payload["layout"] == "packaged"
    assert payload["expected_python"]
    assert not data_dir.exists()


def test_g1_packaged_external_python_and_unsafe_reparse_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher_module()
    pkg_root = tmp_path / "OpenVTS-Live"
    py_exe = _make_private_python(pkg_root)
    data_dir = pkg_root / "data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", True)
    monkeypatch.setattr(launcher, "ROOT", pkg_root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", pkg_root / "runtime" / "python")
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: [])

    # 1. Running with external Python even though runtime/python exists
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: False)
    gate_ext = launcher._packaged_interpreter_gate()
    assert gate_ext["ok"] is False
    assert gate_ext["missing_runtime"] is False
    assert gate_ext["portable_python"] is False
    assert "external_python" in gate_ext["error"]
    assert Path(gate_ext["expected_python"]).resolve() == py_exe.resolve()

    assert launcher._runtime_ready() is False
    assert launcher.main(["--probe-ready", "--data-dir", str(data_dir)]) == 1
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["ready"] is False
    assert payload["status"] == "not_ready"
    assert payload["interpreter_ok"] is False
    assert "external_python" in payload["interpreter_error"]
    assert payload["missing_runtime"] is False
    assert payload["portable_python"] is False
    assert payload["layout"] == "packaged"
    assert not data_dir.exists()

    # 2. Unsafe reparse/symlink private Python must also fail even if _is_portable_interpreter=True
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: True)
    monkeypatch.setattr(launcher, "_find_reparse_ancestor", lambda _p: py_exe)
    gate_unsafe = launcher._packaged_interpreter_gate()
    assert gate_unsafe["ok"] is False
    assert gate_unsafe["portable_python"] is False
    assert "unsafe_private_python" in gate_unsafe["error"]
    assert launcher._runtime_ready() is False


def test_g1_packaged_valid_private_interpreter_passes_and_candidates_not_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher_module()
    pkg_root = tmp_path / "OpenVTS-Live"
    py_exe = _make_private_python(pkg_root)
    data_dir = pkg_root / "data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", True)
    monkeypatch.setattr(launcher, "ROOT", pkg_root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", pkg_root / "runtime" / "python")
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: True)
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: [])

    gate = launcher._packaged_interpreter_gate()
    assert gate["ok"] is True
    assert gate["portable_python"] is True
    assert gate["missing_runtime"] is False
    assert gate["error"] == ""
    assert Path(gate["expected_python"]).resolve() == py_exe.resolve()

    assert launcher._runtime_ready() is True
    assert launcher.main(["--probe-ready", "--data-dir", str(data_dir)]) == 0
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["interpreter_ok"] is True
    assert payload["interpreter_error"] == ""
    assert payload["missing_runtime"] is False
    assert payload["portable_python"] is True
    assert payload["layout"] == "packaged"
    assert not data_dir.exists()

    req_lower = {m.lower() for m in launcher.REQUIRED_RUNTIME_MODULES}
    for forbidden in ("voxcpm", "voxcpm2", "indextts", "index25", "qwen_tts", "cosyvoice"):
        assert forbidden not in req_lower


# ---------------------------------------------------------------------------
# G2: Explicit manifest relative_base for private_python & app_private_python
# ---------------------------------------------------------------------------


def test_g2_manifest_and_check_emit_install_root_base_for_private_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)
    _make_private_python(install_root)

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    # 1. Default runtime under data_dir
    report = veg.check_voice_environment(data_dir, install_root=install_root)
    assert report["private_python"]["relative_base"] == "install_root"
    comp_map = {c["id"]: c for c in report["components"]}
    assert comp_map["app_private_python"]["relative_base"] == "install_root"
    assert comp_map["app_private_python"]["relative_path"].startswith("runtime/python/")

    manifest_path = veg.write_voice_dependency_manifest(data_dir, install_root=install_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["relative_base"] == "data_dir"
    assert manifest["private_python"]["relative_base"] == "install_root"
    assert manifest["private_python"]["relative_path"].startswith("runtime/python/")
    m_comps = {c["id"]: c for c in manifest["components"]}
    assert m_comps["app_private_python"]["relative_base"] == "install_root"

    # 2. Custom internal runtime inside data_dir
    custom_data_rt = data_dir / "custom_voice_rt"
    custom_data_rt.mkdir(parents=True)
    cfg_data = SimpleNamespace(tts_runtime_dir=str(custom_data_rt))
    m_data_path = veg.write_voice_dependency_manifest(
        data_dir, install_root=install_root, audio_config=cfg_data
    )
    m_data = json.loads(m_data_path.read_text(encoding="utf-8"))
    assert m_data["relative_base"] == "data_dir"
    assert m_data["runtime_root"] == "custom_voice_rt"
    assert m_data["private_python"]["relative_base"] == "install_root"
    assert {c["id"]: c for c in m_data["components"]}["app_private_python"][
        "relative_base"
    ] == "install_root"

    # 3. Custom internal runtime inside install_root
    custom_ir_rt = install_root / "portable_voice_rt"
    custom_ir_rt.mkdir(parents=True)
    cfg_ir = SimpleNamespace(tts_runtime_dir=str(custom_ir_rt))
    m_ir_path = veg.write_voice_dependency_manifest(
        data_dir, install_root=install_root, audio_config=cfg_ir
    )
    m_ir = json.loads(m_ir_path.read_text(encoding="utf-8"))
    assert m_ir["relative_base"] == "install_root"
    assert m_ir["runtime_root"] == "portable_voice_rt"
    assert m_ir["private_python"]["relative_base"] == "install_root"
    assert {c["id"]: c for c in m_ir["components"]}["app_private_python"][
        "relative_base"
    ] == "install_root"


def test_g2_legacy_manifest_without_relative_base_remains_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    deps_dir = data_dir / "tts_runtime" / "deps"
    deps_dir.mkdir(parents=True)
    legacy_payload = {
        "schema_version": 1,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "runtime_root": "tts_runtime",
        "deps_root": "tts_runtime/deps",
        "caches": {
            "hf_home": "tts_runtime/hf_cache",
            "nltk_data": "tts_runtime/nltk_data",
        },
        "private_python": {
            "status": "pass",
            "exists": True,
            "relative_path": "runtime/python/python.exe",
        },
        "components": [
            {
                "id": "app_private_python",
                "category": "interpreter",
                "status": "pass",
                "relative_path": "runtime/python/python.exe",
            },
            {
                "id": "moss_tts_nano_models",
                "category": "model",
                "status": "missing",
                "relative_path": "tts_runtime/moss_nano",
            },
        ],
    }
    veg._validate_manifest_payload(legacy_payload)
    manifest_file = deps_dir / veg.VOICE_DEPENDENCY_MANIFEST_NAME
    manifest_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    report = veg.check_voice_environment(data_dir, install_root=install_root)
    assert report["manifest"]["exists"] is True
    assert report["manifest"]["valid"] is True
    assert report["manifest"]["status"] == veg.STATUS_PASS


# ---------------------------------------------------------------------------
# G3: External existing runtime blocked in read-only check, doctor, preflight
# ---------------------------------------------------------------------------


def _make_external_ready_runtime(base: Path) -> Path:
    ext_rt = base / "old_external_install" / "data" / "tts_runtime"
    ext_rt.mkdir(parents=True)
    stamp = ext_rt / ".voicelab_ready.json"
    stamp.write_text(
        json.dumps(
            {
                "ready": True,
                "python_exe": r"Z:\OldMachine\runtime\python\python.exe",
                "checkpoints_dir": "checkpoints",
            }
        ),
        encoding="utf-8",
    )
    (ext_rt / "sentinel.txt").write_text("do-not-touch", encoding="utf-8")
    return ext_rt


def test_g3_check_voice_environment_blocks_existing_external_runtime_without_probing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "current_app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True)
    _make_private_python(install_root)
    ext_rt = _make_external_ready_runtime(tmp_path)

    cfg = SimpleNamespace(tts_runtime_dir=str(ext_rt), tts_qwen_venv_dir="")
    meta = veg.resolve_voice_runtime_dir(data_dir, audio_config=cfg, install_root=install_root)
    assert Path(meta["path"]).resolve() == ext_rt.resolve()
    assert meta["exists"] is True
    assert meta["inside_install_root"] is False
    assert meta["blocked"] is True
    assert "--migrate-storage" in meta["migration_hint"]
    assert "不会从外部旧路径加载" in meta["migration_hint"]

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Read-only check must NOT probe external runtime path")

    monkeypatch.setattr(veg, "check_tier_readiness", _forbid)
    monkeypatch.setattr(veg, "_safe_call_moss_status", _forbid)
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", _forbid)
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", _forbid)
    monkeypatch.setattr(veg, "_safe_call_indextts25_status", _forbid)
    monkeypatch.setattr(veg, "probe_python_runtime", _forbid)

    report = veg.check_voice_environment(
        data_dir,
        active_tier="low",
        audio_config=cfg,
        install_root=install_root,
        deep=True,
    )
    assert report["blocked"] is True
    assert report["runtime_blocked"] is True
    assert report["overall_status"] == veg.STATUS_UNVERIFIED
    assert Path(report["runtime_root"]).resolve() == ext_rt.resolve()
    assert Path(report["runtime_dir_meta"]["path"]).resolve() == ext_rt.resolve()
    assert "--migrate-storage" in report["migration_hint"]
    for tier_name in ("low", "medium", "high", "xhigh"):
        assert report["tiers"][tier_name]["status"] == veg.STATUS_UNVERIFIED
        assert report["tiers"][tier_name]["status"] != veg.STATUS_PASS
        assert any("--migrate-storage" in a for a in report["tiers"][tier_name]["actions"])
    assert not (ext_rt / "deps").exists()
    assert (ext_rt / "sentinel.txt").read_text(encoding="utf-8") == "do-not-touch"

    # Missing external runtime -> missing status, never created, never probed
    ext_missing = tmp_path / "missing_external" / "tts_runtime"
    cfg_missing = SimpleNamespace(tts_runtime_dir=str(ext_missing), tts_qwen_venv_dir="")
    rep_missing = veg.check_voice_environment(
        data_dir,
        audio_config=cfg_missing,
        install_root=install_root,
        deep=True,
    )
    assert rep_missing["blocked"] is True
    assert rep_missing["overall_status"] == veg.STATUS_MISSING
    assert rep_missing["tiers"]["low"]["status"] == veg.STATUS_MISSING
    assert not ext_missing.exists()


def test_g3_doctor_blocks_external_runtime_without_voicelab_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "current_app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True)
    _make_private_python(install_root)
    ext_rt = _make_external_ready_runtime(tmp_path)

    fake_cfg = SimpleNamespace(
        audio=SimpleNamespace(
            tts_runtime_dir=str(ext_rt),
            tts_tier="low",
            tts_qwen_venv_dir="",
            tts_moss_nano_model_dir="",
            stt_models_dir=str(data_dir / "models" / "stt"),
        ),
        llm=SimpleNamespace(
            provider_id="test",
            protocol="openai",
            base_url="",
            api_key="",
            chat=SimpleNamespace(model="test-model"),
        ),
        danmaku=SimpleNamespace(enabled=False),
    )
    monkeypatch.setattr(cli, "_resolve_saved_app_config", lambda _d: fake_cfg)
    monkeypatch.setattr(cli, "_resolve_saved_tracking_profile", lambda _d: "ios")
    monkeypatch.setattr(cli, "_probe_stt", lambda _d: {"ready": False, "status": "missing"})
    monkeypatch.setattr(
        cli,
        "_summarize_llm_config",
        lambda _c: {"provider_id": "test", "api_key_configured": False},
    )
    monkeypatch.setattr(cli, "_summarize_danmaku_config", lambda _c: {"enabled": False})
    monkeypatch.setattr(
        "openvts_live.tts.playback.list_output_devices",
        lambda: [SimpleNamespace(name="Speaker 1", is_virtual_cable=False, is_default=True)],
    )
    monkeypatch.setattr(
        "openvts_live.stt.capture.list_input_devices",
        lambda: [{"name": "Mic 1", "is_default": True}],
    )
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda *_a, **_k: pytest.fail(
            "doctor must NOT call voicelab_runtime_status on external path"
        ),
    )
    monkeypatch.setattr(
        veg,
        "check_tier_readiness",
        lambda *_a, **_k: pytest.fail(
            "doctor must NOT call check_tier_readiness on external path"
        ),
    )

    report = cli.run_doctor(skip_vts=True, data_dir=data_dir)
    assert report["audio"]["output_device_count"] == 1
    assert report["audio"]["input_device_count"] == 1
    tts = report["tts"]
    assert tts["ready"] is False
    assert tts["blocked"] is True
    assert tts["effective_gate_ready"] is False
    assert Path(tts["runtime_dir"]).resolve() == ext_rt.resolve()
    assert "--migrate-storage" in tts["migration_hint"]
    assert "已就绪" not in tts["status"]
    assert report["voice_environment"]["overall_status"] == veg.STATUS_UNVERIFIED


def test_g3_preflight_and_model_readiness_block_external_runtime_and_allow_internal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "current_app"
    data_dir = install_root / "data"
    stt_dir = data_dir / "models" / "stt"
    stt_dir.mkdir(parents=True)
    _make_private_python(install_root)
    ext_rt = _make_external_ready_runtime(tmp_path)

    # 1. model_downloader.get_voice_model_readiness(..., probe_tts=False)
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda *_a, **_k: pytest.fail("probe_tts=False must skip voicelab_runtime_status"),
    )
    readiness = model_downloader.get_voice_model_readiness(ext_rt, stt_dir, probe_tts=False)
    assert readiness["tts_ready"] is False
    assert readiness["tts_probe_skipped"] is True
    assert readiness["voice_env_guard"]["tts_probe_skipped"] is True
    assert readiness["stt_ready"] is False
    assert readiness["vad_ready"] is False

    # 2. preflight_panel.collect_preflight_snapshot with external existing runtime
    ext_cfg = SimpleNamespace(
        audio=SimpleNamespace(
            tts_runtime_dir=str(ext_rt),
            tts_tier="low",
            tts_qwen_venv_dir="",
            tts_moss_nano_model_dir="",
            stt_models_dir=str(stt_dir),
        ),
        llm=SimpleNamespace(provider_id="test"),
    )
    ext_repo = SimpleNamespace(base_dir=data_dir, load_config=lambda: ext_cfg)
    hw_stub = {
        "recommended_tier": "low",
        "best_gpu": None,
        "vram_gb": 0.0,
        "gpus": [],
    }
    monkeypatch.setattr(preflight_panel, "get_llm_probe_info", lambda _r, _c: ("ok", "", ""))
    monkeypatch.setattr(preflight_panel, "list_input_devices", lambda: [])
    monkeypatch.setattr(preflight_panel, "detect_virtual_cable_devices", lambda: [])
    monkeypatch.setattr(
        veg,
        "check_tier_readiness",
        lambda *_a, **_k: pytest.fail("preflight must NOT probe external runtime"),
    )

    snap_ext = preflight_panel.collect_preflight_snapshot(
        ext_repo,
        vts_ready=True,
        hardware_report=hw_stub,
    )
    assert snap_ext["tts_ready"] is False
    assert snap_ext["tts_tier_ready"] is False
    assert snap_ext["voice_env_guard"]["blocked"] is True
    assert "--migrate-storage" in snap_ext["voice_env_guard"]["migration_hint"]
    assert Path(snap_ext["voice_env_guard"]["runtime_dir"]).resolve() == ext_rt.resolve()
    assert not (ext_rt / "deps").exists()

    # 3. Internal default runtime continues normal preflight pass behavior
    int_rt = data_dir / "tts_runtime"
    int_rt.mkdir(parents=True)
    int_cfg = SimpleNamespace(
        audio=SimpleNamespace(
            tts_runtime_dir=str(int_rt),
            tts_tier="low",
            tts_qwen_venv_dir="",
            tts_moss_nano_model_dir="",
            stt_models_dir=str(stt_dir),
        ),
        llm=SimpleNamespace(provider_id="test"),
    )
    int_repo = SimpleNamespace(base_dir=data_dir, load_config=lambda: int_cfg)

    monkeypatch.undo()
    # Re-apply minimal mocks cleanly for internal runtime pass verification
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(preflight_panel, "get_llm_probe_info", lambda _r, _c: ("ok", "", ""))
    monkeypatch.setattr(preflight_panel, "list_input_devices", lambda: [])
    monkeypatch.setattr(preflight_panel, "detect_virtual_cable_devices", lambda: [])
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda _rt, **_k: {"ready": False, "summary_zh": "尚未安装"},
    )
    monkeypatch.setattr(
        "openvts_live.storage.moss_nano_assets.moss_nano_runtime_status",
        lambda _rt, **_k: {
            "ready": True,
            "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
        },
    )
    from openvts_live.storage import gpt_sovits_assets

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
        veg,
        "_safe_call_moss_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "ep": {"has_cuda": False, "providers": ["CPUExecutionProvider"]},
        },
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    snap_int = preflight_panel.collect_preflight_snapshot(
        int_repo,
        vts_ready=True,
        hardware_report=hw_stub,
    )
    assert snap_int["tts_ready"] is True
    assert snap_int["tts_tier_ready"] is True
    assert snap_int["voice_env_guard"]["blocked"] is False
    assert snap_int["voice_env_guard"]["status"] == veg.STATUS_PASS
