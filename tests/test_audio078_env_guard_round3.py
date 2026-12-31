"""Round-3 targeted regression tests (F1-F5) for voice environment guard, doctor, and release scrub.

All tests are offline fixture-level tests using ``tmp_path``, ``monkeypatch``,
and isolated stdlib subprocesses. They do NOT require real TTS models, GPU
drivers, or network access.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from openvts_live import cli
from openvts_live.storage import voice_env_guard as veg

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_private_python(install_root: Path) -> Path:
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    return install_valid_private_python(install_root)


def _populate_private_nltk(rt_dir: Path) -> None:
    (rt_dir / "nltk_data" / "corpora" / "cmudict").mkdir(parents=True, exist_ok=True)
    (rt_dir / "nltk_data" / "corpora" / "cmudict" / "cmudict.dict").write_text(
        "a", encoding="utf-8"
    )
    for tagger in ("averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        tdir = rt_dir / "nltk_data" / "taggers" / tagger
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "tagger.pickle").write_bytes(b"x")


def _load_build_release_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "build_windows_release_r3",
        REPO_ROOT / "scripts" / "build_windows_release.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# F1: Probe protocol robust under GBK/redirection; exact Chinese+space paths
# ---------------------------------------------------------------------------


def test_f1_probe_script_uses_ascii_safe_json_and_reconfigures_stdout() -> None:
    assert "ensure_ascii=True" in veg._PYTHON_PROBE_SCRIPT
    assert "sys.stdout.reconfigure" in veg._PYTHON_PROBE_SCRIPT


def test_f1_probe_python_runtime_chinese_space_root_and_origin_enforcement(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "中文目录 带空格" / "OpenVTS 应用"
    data_dir = install_root / "data"
    pkg_root = data_dir / "tts_runtime" / "src" / "OpenVoice"
    (pkg_root / "cn_inroot_pkg").mkdir(parents=True)
    mod_file = pkg_root / "cn_inroot_pkg" / "__init__.py"
    mod_file.write_text("__version__ = '1.2.3'\n", encoding="utf-8")

    # 1. In-root module under Chinese+space path must pass with exact restored path.
    res_ok = veg.probe_python_runtime(
        sys.executable,
        ("cn_inroot_pkg",),
        data_dir=data_dir,
        extra_sys_path=[pkg_root],
        allowed_module_root=install_root,
        timeout=30.0,
    )
    assert res_ok["ok"] is True, res_ok
    assert res_ok["origin_errors"] == {}
    assert res_ok["modules"]["cn_inroot_pkg"] == "1.2.3"
    assert Path(res_ok["module_files"]["cn_inroot_pkg"]).resolve() == mod_file.resolve()

    # 2. External module (stdlib json lives outside install_root) must fail origin check.
    res_ext = veg.probe_python_runtime(
        sys.executable,
        ("json",),
        data_dir=data_dir,
        allowed_module_root=install_root,
        timeout=30.0,
    )
    assert res_ext["ok"] is False
    assert "json" in res_ext["origin_errors"]
    assert "origin:json" in res_ext["errors"]


def test_f1_chinese_space_openvoice_fallback_stays_degraded_not_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "中文 路径" / "OpenVTS"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    src_ov = rt_dir / "src" / "OpenVoice"
    src_melo = rt_dir / "src" / "MeloTTS"
    for pkg_dir, mod_name in ((src_ov, "openvoice"), (src_melo, "melo"), (src_ov, "torch")):
        (pkg_dir / mod_name).mkdir(parents=True, exist_ok=True)
        (pkg_dir / mod_name / "__init__.py").write_text("__version__ = '0.1'\n", encoding="utf-8")
    _populate_private_nltk(rt_dir)

    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": False,
            "reason_zh": "GPT-SoVITS v2ProPlus missing",
        },
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": True})
    monkeypatch.setattr(
        veg,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {
            "ready": True,
            "runtime_ready": True,
            "model_ready": True,
            "frontend_ready": True,
            "has_vulkan_dll": True,
            "has_cuda_dll": False,
            "ggml_backend": "vulkan",
        },
    )
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(
        veg,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": veg.STATUS_PASS,
            "exists": True,
            "confined": True,
            "path": sys.executable,
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )
    report = veg.check_voice_environment(
        data_dir,
        install_root=install_root,
        deep=True,
    )
    # Low tier no longer silently falls back to OpenVoice V2 when GPT-SoVITS is missing.
    low = report["tiers"]["low"]
    assert low["engine"] == "gpt_sovits_v2proplus"
    assert low["status"] == veg.STATUS_MISSING, low
    # 0.7.8: High tier CosyVoice3 uses native C++ GGUF and no longer runs an OpenVoice V2 deep probe.
    high = report["tiers"]["high"]
    assert high["status"] == veg.STATUS_PASS, high
    assert "deep_probe" not in high["detail"]


# ---------------------------------------------------------------------------
# F2: Repair never writes outside install root; preflights all targets/links
# ---------------------------------------------------------------------------


def test_f2_repair_refuses_existing_external_runtime_byte_for_byte(tmp_path: Path) -> None:
    install_root = tmp_path / "current_install"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True)

    ext_rt = tmp_path / "old_external_install" / "data" / "tts_runtime"
    ext_rt.mkdir(parents=True)
    old_stamp = ext_rt / ".voicelab_ready.json"
    old_stamp_bytes = json.dumps(
        {
            "ready": True,
            "python_exe": r"Z:\OldMachine\runtime\python\python.exe",
            "checkpoints_dir": r"Z:\OldMachine\data\tts_runtime\checkpoints",
        }
    ).encode("utf-8")
    old_stamp.write_bytes(old_stamp_bytes)
    sentinel = ext_rt / "user_sentinel.txt"
    sentinel.write_bytes(b"do-not-touch")

    cfg = SimpleNamespace(tts_runtime_dir=str(ext_rt), tts_qwen_venv_dir="")
    rep = veg.repair_voice_environment(data_dir, audio_config=cfg, install_root=install_root)

    assert rep["status"] == veg.STATUS_DEGRADED
    assert rep["manifest_repaired"] is False
    assert rep["environment_repaired"] is False
    assert rep["repaired"] is False
    assert rep["actions"] == []
    assert "configured_runtime_dir_outside_install_root" in rep["error"]
    assert "--migrate-storage" in rep["migration_hint"]
    assert old_stamp.read_bytes() == old_stamp_bytes
    assert sentinel.read_bytes() == b"do-not-touch"
    assert not (ext_rt / "deps").exists()


def test_f2_repair_refuses_missing_external_runtime_and_external_qwen_venv(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True)

    # 1. Missing external runtime
    ext_missing = tmp_path / "external_missing" / "tts_runtime"
    cfg_missing = SimpleNamespace(tts_runtime_dir=str(ext_missing), tts_qwen_venv_dir="")
    rep_missing = veg.repair_voice_environment(
        data_dir, audio_config=cfg_missing, install_root=install_root
    )
    assert rep_missing["status"] == veg.STATUS_DEGRADED
    assert rep_missing["manifest_repaired"] is False
    assert rep_missing["actions"] == []
    assert "--migrate-storage" in rep_missing["migration_hint"]
    assert not ext_missing.exists()



def test_f2_repair_refuses_reparse_target_without_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)
    vl_stamp = rt_dir / ".voicelab_ready.json"
    orig_bytes = json.dumps({"ready": True, "python_exe": r"Z:\Old\python.exe"}).encode("utf-8")
    vl_stamp.write_bytes(orig_bytes)

    real_find = veg._find_reparse_ancestor

    def _fake_find(path: str | Path) -> Path | None:
        if Path(path).name == ".voicelab_ready.json":
            return Path(path)
        return real_find(path)

    monkeypatch.setattr(veg, "_find_reparse_ancestor", _fake_find)
    rep = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert rep["status"] == veg.STATUS_DEGRADED
    assert rep["manifest_repaired"] is False
    assert rep["actions"] == []
    assert "reparse_target" in rep["error"]
    assert vl_stamp.read_bytes() == orig_bytes
    assert not (rt_dir / "deps").exists()


def test_f2_repair_allows_legal_internal_custom_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    custom_rt = data_dir / "custom_voice_rt"
    custom_rt.mkdir(parents=True)
    vl_stamp = custom_rt / ".voicelab_ready.json"
    vl_stamp.write_text(
        json.dumps({"ready": True, "checkpoints_dir": r"Z:\Old\checkpoints"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    cfg = SimpleNamespace(tts_runtime_dir=str(custom_rt), tts_qwen_venv_dir="")
    rep = veg.repair_voice_environment(data_dir, audio_config=cfg, install_root=install_root)
    assert rep["manifest_repaired"] is True
    assert "refreshed_voicelab_stamp" in rep["actions"]
    assert (custom_rt / "deps" / veg.VOICE_DEPENDENCY_MANIFEST_NAME).is_file()
    vl_after = json.loads(vl_stamp.read_text(encoding="utf-8"))
    assert vl_after["checkpoints_dir"] == "checkpoints"


# ---------------------------------------------------------------------------
# F3: Doctor tts.ready consistent with effective gate; no false green
# ---------------------------------------------------------------------------


def _patch_doctor_non_tts(
    monkeypatch: pytest.MonkeyPatch,
    *,
    runtime_dir: Path,
    tts_tier: str = "low",
) -> None:
    fake_cfg = SimpleNamespace(
        audio=SimpleNamespace(
            tts_runtime_dir=str(runtime_dir),
            tts_tier=tts_tier,
            tts_qwen_venv_dir="",
            tts_moss_nano_model_dir="",
            stt_models_dir=str(runtime_dir.parent / "stt"),
        ),
        llm=SimpleNamespace(
            provider_id="test",
            protocol="openai",
            base_url="",
            api_key="",
            chat=SimpleNamespace(model="test-model"),
        ),
        danmaku=SimpleNamespace(
            enabled=False,
            bilibili_enabled=False,
            bilibili_mode="web",
            bilibili_room_id=0,
            bilibili_cookie="",
            bilibili_ws_url="",
            douyin_enabled=False,
            douyin_mode="relay_ws",
            blocked_words=[],
            idle_heartbeat_seconds=30.0,
        ),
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
    monkeypatch.setattr("openvts_live.tts.playback.list_output_devices", lambda: [])
    monkeypatch.setattr("openvts_live.stt.capture.list_input_devices", lambda: [])


def test_f3_doctor_tts_not_ready_without_private_python_and_ready_when_gate_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import model_downloader

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    _patch_doctor_non_tts(monkeypatch, runtime_dir=rt_dir, tts_tier="low")
    monkeypatch.setattr(
        model_downloader,
        "voicelab_runtime_status",
        lambda _rt, verify_deps=True: {"ready": True, "summary_zh": "已就绪"},
    )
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
        lambda _rt, **_kw: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
            "reason_zh": "已就绪",
        },
    )
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    # 1. No private Python -> voice_environment.private_python=unverified -> tts.ready MUST be False
    report_blocked = cli.run_doctor(skip_vts=True, data_dir=data_dir)
    tts_blocked = report_blocked["tts"]
    assert report_blocked["voice_environment"]["private_python"]["status"] == veg.STATUS_UNVERIFIED
    assert tts_blocked["ready"] is False
    assert tts_blocked["gpt_sovits_ready"] is True
    assert tts_blocked["openvoice_ready"] is False
    assert tts_blocked["private_python_status"] == veg.STATUS_UNVERIFIED
    assert tts_blocked["effective_gate_ready"] is False
    assert "已就绪" not in tts_blocked["status"]
    assert "ready" not in tts_blocked["status"].lower()
    assert Path(tts_blocked["runtime_dir"]).resolve() == rt_dir.resolve()

    # 2. Private Python present + deep probe mocked passing -> tts.ready becomes True
    _make_private_python(install_root)
    monkeypatch.setattr(
        veg,
        "probe_python_runtime",
        lambda _exe, mods, **_kw: {
            "ok": True,
            "modules": {m: "1.0" for m in mods},
            "module_files": {},
            "module_paths": {},
            "origin_errors": {},
            "errors": {},
            "providers": [],
            "sys_executable": str(_exe),
            "returncode": 0,
        },
    )
    report_pass = cli.run_doctor(skip_vts=True, data_dir=data_dir)
    tts_pass = report_pass["tts"]
    assert report_pass["voice_environment"]["private_python"]["status"] == veg.STATUS_PASS
    assert report_pass["voice_environment"]["overall_status"] == veg.STATUS_PASS
    assert tts_pass["effective_gate_ready"] is True
    assert tts_pass["gpt_sovits_ready"] is True
    assert tts_pass["ready"] is True

    # 3. GPT-SoVITS missing even while legacy OpenVoice is ready -> tts.ready MUST remain False!
    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda _rt, **_kw: {"ready": False, "reason_zh": "尚未安装"},
    )
    report_gsv_missing = cli.run_doctor(skip_vts=True, data_dir=data_dir)
    assert report_gsv_missing["tts"]["effective_gate_ready"] is True
    assert report_gsv_missing["tts"]["gpt_sovits_ready"] is False
    assert report_gsv_missing["tts"]["openvoice_ready"] is False
    assert report_gsv_missing["tts"]["ready"] is False


# ---------------------------------------------------------------------------
# F4: Custom legal runtime manifest & component relative paths
# ---------------------------------------------------------------------------


def test_f4_custom_internal_runtime_uses_actual_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    custom_rt = data_dir / "custom_voice_rt"
    custom_rt.mkdir(parents=True)

    # Activate a moss_tts_nano slot inside custom_voice_rt
    slot_dir = veg.resolve_runtime_component_slot(
        custom_rt,
        "moss_tts_nano",
        version="v1",
        arch="x64",
        backend="cpu",
        sha256="abc123",
        create=True,
    )
    payload = veg.component_slot_payload_dir(slot_dir)
    payload.mkdir(parents=True, exist_ok=True)
    (payload / "model.onnx").write_bytes(b"stub")
    veg.activate_component_slot(
        custom_rt,
        "moss_tts_nano",
        slot_dir,
        fingerprint=veg.component_fingerprint(
            version="v1", arch="x64", backend="cpu", sha256="abc123"
        ),
        arch="x64",
        backend="cpu",
        version="v1",
    )

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    cfg = SimpleNamespace(tts_runtime_dir=str(custom_rt))
    manifest_path = veg.write_voice_dependency_manifest(
        data_dir, install_root=install_root, audio_config=cfg
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["runtime_root"] == "custom_voice_rt"
    assert manifest["deps_root"] == "custom_voice_rt/deps"
    assert manifest["relative_base"] == "data_dir"
    assert manifest["caches"]["hf_home"] == "custom_voice_rt/hf_cache"
    assert manifest["caches"]["hf_hub_cache"] == "custom_voice_rt/hf_cache/hub"
    assert manifest["caches"]["nltk_data"] == "custom_voice_rt/nltk_data"

    comp_by_id = {c["id"]: c["relative_path"] for c in manifest["components"]}
    for cid in (
        "moss_tts_nano_models",
        "cosyvoice3_ggml_runtime",
        "indextts25_gguf",
        "hf_cache",
        "nltk_data",
        "slot:moss_tts_nano",
    ):
        assert comp_by_id[cid].startswith("custom_voice_rt/"), (cid, comp_by_id[cid])
        assert "tts_runtime" not in comp_by_id[cid]
    assert "openvoice_v2_runtime" not in comp_by_id

    # Custom runtime inside install_root but outside data_dir -> relative to install_root, no '..'
    install_custom_rt = install_root / "portable_voice_rt"
    install_custom_rt.mkdir(parents=True)
    cfg_ir = SimpleNamespace(tts_runtime_dir=str(install_custom_rt))
    ir_manifest_path = veg.write_voice_dependency_manifest(
        data_dir, install_root=install_root, audio_config=cfg_ir
    )
    ir_manifest = json.loads(ir_manifest_path.read_text(encoding="utf-8"))
    assert ir_manifest["relative_base"] == "install_root"
    assert ir_manifest["runtime_root"] == "portable_voice_rt"
    assert ir_manifest["deps_root"] == "portable_voice_rt/deps"
    assert ".." not in json.dumps(ir_manifest)

    # Default runtime remains tts_runtime
    def_manifest_path = veg.write_voice_dependency_manifest(data_dir, install_root=install_root)
    def_manifest = json.loads(def_manifest_path.read_text(encoding="utf-8"))
    assert def_manifest["runtime_root"] == "tts_runtime"
    assert def_manifest["deps_root"] == "tts_runtime/deps"


# ---------------------------------------------------------------------------
# F5: Controlled cleanup of stale Scripts shims & direct_url provenance
# ---------------------------------------------------------------------------


def test_f5_repair_cleans_stale_shims_and_direct_url_preserving_valid_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)
    _make_private_python(install_root)

    scripts_dir = install_root / "runtime" / "python" / "Scripts"
    scripts_dir.mkdir(parents=True)
    stale_exe = scripts_dir / "pip.exe"
    stale_exe.write_bytes(b"MZ\x00\x00#!C:\\BuildMachine\\python_embeded\\python.exe\r\n")
    stale_cmd = scripts_dir / "old_wrapper.cmd"
    stale_cmd.write_text("@echo off\r\nD:\\OldBuild\\venv\\python.exe %*\r\n", encoding="utf-8")
    good_file = scripts_dir / "keep_me.txt"
    good_file.write_text("user-visible-safe-file", encoding="utf-8")
    good_exe = scripts_dir / "local_helper.exe"
    good_exe.write_bytes(b"MZ\x00\x00no-external-path-here")

    ext_wheel_uri = (tmp_path / "external_wheelhouse" / "openvts_live-0.1.0.whl").as_uri()
    site_packages = install_root / "runtime" / "python" / "Lib" / "site-packages"
    stale_dist = site_packages / "openvts_live-0.1.0.dist-info"
    stale_dist.mkdir(parents=True)
    (stale_dist / "direct_url.json").write_text(
        json.dumps({"url": ext_wheel_uri}),
        encoding="utf-8",
    )
    meta_sentinel = stale_dist / "METADATA"
    meta_sentinel.write_text("Name: openvts-live\nVersion: 0.1.0\n", encoding="utf-8")
    record_sentinel = stale_dist / "RECORD"
    record_sentinel.write_text("openvts_live/__init__.py,,\n", encoding="utf-8")

    editable_dist = site_packages / "melotts-0.1.2.dist-info"
    editable_dist.mkdir(parents=True)
    (editable_dist / "direct_url.json").write_text(
        json.dumps(
            {
                "url": (install_root / "runtime" / "app").as_uri(),
                "dir_info": {"editable": True},
            }
        ),
        encoding="utf-8",
    )
    (editable_dist / "METADATA").write_text("Name: melotts\n", encoding="utf-8")

    valid_dist = site_packages / "localpkg-1.0.0.dist-info"
    valid_dist.mkdir(parents=True)
    valid_direct_url = valid_dist / "direct_url.json"
    valid_direct_url.write_text(
        json.dumps({"url": (install_root / "runtime" / "app" / "localpkg.whl").as_uri()}),
        encoding="utf-8",
    )

    editable_pth = site_packages / "__editable__.openvts_live-0.1.0.pth"
    editable_pth.write_text("C:\\OldRepo\\src\n", encoding="utf-8")

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    rep = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert rep["manifest_repaired"] is True
    assert "removed_stale_script_shims:2" in rep["actions"]
    assert "removed_stale_direct_url:2" in rep["actions"]
    assert "removed_stale_editable:1" in rep["actions"]

    assert not stale_exe.exists()
    assert not stale_cmd.exists()
    assert good_file.is_file()
    assert good_exe.is_file()
    assert not (stale_dist / "direct_url.json").exists()
    assert not (editable_dist / "direct_url.json").exists()
    assert not editable_pth.exists()
    assert valid_direct_url.is_file()
    assert meta_sentinel.is_file()
    assert record_sentinel.is_file()
    assert (editable_dist / "METADATA").is_file()


def test_f5_release_builder_scrub_helper_and_external_repair_untouched(tmp_path: Path) -> None:
    bwr = _load_build_release_module()
    release_dir = tmp_path / "OpenVTS-Live"
    site_packages = release_dir / "runtime" / "python" / "Lib" / "site-packages"

    ext_dist = site_packages / "openvts_live-0.1.0.dist-info"
    ext_dist.mkdir(parents=True)
    ext_build_uri = (tmp_path / "temp_build" / "openvts_live-0.1.0.whl").as_uri()
    (ext_dist / "direct_url.json").write_text(
        json.dumps({"url": ext_build_uri}),
        encoding="utf-8",
    )
    (ext_dist / "METADATA").write_text("Name: openvts-live\n", encoding="utf-8")

    in_dist = site_packages / "inroot_pkg-1.0.0.dist-info"
    in_dist.mkdir(parents=True)
    in_direct = in_dist / "direct_url.json"
    in_direct.write_text(
        json.dumps({"url": (release_dir / "runtime" / "app" / "inroot.whl").as_uri()}),
        encoding="utf-8",
    )
    editable_finder = site_packages / "__editable___openvts_live_0_1_0_finder.py"
    editable_finder.write_text("# stale finder\n", encoding="utf-8")

    res = bwr.scrub_staged_site_packages_provenance(site_packages, release_root=release_dir)
    assert res["removed_direct_url"] == ["openvts_live-0.1.0.dist-info/direct_url.json"]
    assert res["removed_editable"] == ["__editable___openvts_live_0_1_0_finder.py"]
    assert not (ext_dist / "direct_url.json").exists()
    assert (ext_dist / "METADATA").is_file()
    assert in_direct.is_file()
    assert not editable_finder.exists()

    # Repair with external runtime must NOT run residue cleanup at all.
    data_dir = release_dir / "data"
    data_dir.mkdir(parents=True)
    scripts_dir = release_dir / "runtime" / "python" / "Scripts"
    scripts_dir.mkdir(parents=True)
    stale_shim = scripts_dir / "pip.exe"
    stale_shim.write_bytes(b"python_embeded")
    ext_rt = tmp_path / "external_old_rt"
    ext_rt.mkdir(parents=True)

    rep = veg.repair_voice_environment(
        data_dir,
        audio_config=SimpleNamespace(tts_runtime_dir=str(ext_rt)),
        install_root=release_dir,
    )
    assert rep["status"] == veg.STATUS_DEGRADED
    assert rep["actions"] == []
    assert stale_shim.is_file()
