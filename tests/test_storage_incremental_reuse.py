"""Regression tests for whole-directory runtime/python same-volume reuse and incremental dependency updates."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILDER_PATH = ROOT / "scripts" / "build_windows_release.py"
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"
STORAGE_PS1 = ROOT / "scripts" / "storage_common.ps1"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_hashes(base: Path, rel_paths: list[str]) -> dict[str, str]:
    return {rel: _sha256(base / rel) for rel in rel_paths}


def _make_mock_pe(
    csc: Path,
    tmp_dir: Path,
    cs_body: str,
    out_exe: Path,
    *,
    product_name: str = "OpenVTS-Live",
    company_name: str = "OpenVTS-Live Contributors",
) -> Path:
    src = tmp_dir / f"mock_{out_exe.parent.name}_{out_exe.stem}.cs"
    attrs = (
        f'[assembly: System.Reflection.AssemblyProduct("{product_name}")]\n'
        f'[assembly: System.Reflection.AssemblyDescription("{product_name} Binary")]\n'
        f'[assembly: System.Reflection.AssemblyCompany("{company_name}")]\n'
    )
    lines = cs_body.splitlines(keepends=True)
    insert_at = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith("using "):
            insert_at = i + 1
        elif ln.strip():
            break
    body = "".join(lines[:insert_at]) + attrs + "".join(lines[insert_at:])
    src.write_text(body, encoding="utf-8")
    r = subprocess.run(
        [str(csc), "/nologo", "/target:exe", f"/out:{out_exe}", str(src)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert r.returncode == 0, f"csc failed: {r.stdout}\n{r.stderr}"
    return out_exe


def _build_legacy_070_tree(root: Path, csc: Path, tmp_dir: Path) -> tuple[list[str], list[str]]:
    """Build a realistic v0.7.0 legacy install (NO release_files.json) with runtime/python and user assets."""
    py_files = {
        "runtime/python/python.exe": b"MOCK-PYTHON-3119-EXE",
        "runtime/python/Lib/site-packages/demo_pkg/__init__.py": b"VERSION = '1.0.0'\n",
        "runtime/python/Lib/site-packages/big_wheel_blob.bin": b"BIG-PY-BLOB-" * 20000,
        "runtime/python/user_extra.txt": b"UNKNOWN-FILE-INSIDE-PYTHON",
    }
    user_files = {
        "data/config.yaml": b"tts_tier: high\nvoice: custom_voice\n",
        "data/voices/custom_voice/ref.wav": b"RIFF-CUSTOM-VOICE-DATA",
        "data/memory/episodes.sqlite": b"SQLITE-MEMORY-DB-BYTES",
        "data/tts_runtime/gpt_sovits_v2proplus/model.ckpt": b"WEIGHTS-CKPT-BYTES",
        "data/models/stt/ggml-small.bin": b"WEIGHTS-STT-BYTES",
        "data/tts_runtime/.downloads/model.gguf.part": b"DOWNLOAD-RESUME-CHUNK",
        "data/tts_runtime/.downloads/model.gguf.part.state.json": b'{"downloaded": 21}',
        "data/user_unknown_note.txt": b"UNKNOWN-DATA-NOTE",
        "runtime/custom/user_note.txt": b"UNKNOWN-RUNTIME-NOTE",
        "skills/custom_skill/README.md": b"# Custom User Skill\n",
    }
    prog_files = {
        "runtime/app/launch_app.py": b"# v0.7.0 launch_app\n",
        "runtime/app/release_manifest.json": json.dumps(
            {"schema": 1, "name": "OpenVTS-Live", "version": "0.7.0", "layout": "packaged"}
        ).encode("utf-8"),
    }
    for mapping in (py_files, user_files, prog_files):
        for rel, content in mapping.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(content)
    _make_mock_pe(
        csc,
        tmp_dir,
        "class L { static int Main() { return 0; } }",
        root / "OpenVTS-Live.exe",
    )
    return list(py_files.keys()), list(user_files.keys())


def _make_lite_stage(stage_dir: Path) -> None:
    (stage_dir / "runtime" / "app").mkdir(parents=True, exist_ok=True)
    (stage_dir / "skills").mkdir(parents=True, exist_ok=True)
    (stage_dir / "NakaLive.exe").write_bytes(b"new-nakalive-lite-exe")
    shutil.copy2(STORAGE_PS1, stage_dir / "runtime" / "app" / "storage_common.ps1")
    (stage_dir / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}),
        encoding="utf-8",
    )


def _run_storage_ps1(
    ps_exe: str, args: list[str], env_extra: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(env_extra)
    return subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(STORAGE_PS1),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell + csc same-volume reuse test")
def test_same_volume_whole_dir_python_reuse_without_copy_or_per_file_hash(
    tmp_path: Path,
) -> None:
    builder = _load_module("openvts_builder_inc_reuse_1", BUILDER_PATH)
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    legacy = tmp_path / "OpenVTS-Live-070"
    target = tmp_path / "NakaLive-New"
    stage = tmp_path / "stage_lite"
    py_rels, user_rels = _build_legacy_070_tree(legacy, csc, tmp_path)
    _make_lite_stage(stage)

    py_before = _snapshot_hashes(legacy, py_rels)
    user_before = _snapshot_hashes(legacy, user_rels)

    rogue_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  foreach (string s in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
        "    string p = Path.Combine(dir, s);\n"
        "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
        "  }\n"
        "  return 0;\n"
        "} }\n"
    )
    uninst = _make_mock_pe(csc, tmp_path, rogue_cs, legacy / "uninst.exe")
    idx_path = tmp_path / "txn_reuse.json"

    r = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyOpenVtsDir",
            str(legacy),
            "-UninstallLegacyRegUninstallString",
            f'"{uninst}"',
            "-UninstallLegacyTargetInstallDir",
            str(target),
            "-UninstallLegacyStageDir",
            str(stage),
            "-UninstallLegacyDeferCommit",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_path)},
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert "LEGACY_UNINSTALL_FINALIZING" in r.stdout

    # Inspect holdDir BEFORE commit: NO full copy of runtime/python, NO per-file hashes of runtime/python!
    ix = json.loads(idx_path.read_text(encoding="utf-8"))
    hold_dir = Path(ix["hold_dir"])
    assert hold_dir.is_dir()
    assert not (hold_dir / "legacy_program_backup" / "runtime" / "python").exists()
    assert not (hold_dir / "runtime_python_hold").exists()

    prog_manifest = json.loads(
        (hold_dir / "program_backup_manifest.json").read_text(encoding="utf-8")
    )
    assert prog_manifest.get("excluded_runtime_python") is True
    assert not any(
        str(entry.get("rel", "")).lower().startswith("runtime/python/")
        for entry in prog_manifest.get("files", [])
    )

    prot_manifest = json.loads(
        (hold_dir / "protected_assets_manifest.json").read_text(encoding="utf-8")
    )
    assert prot_manifest.get("python_runtime", {}).get("mode") == "whole_dir_move"
    assert prot_manifest.get("python_runtime", {}).get("state") == "reused_in_target"
    assert not any(
        str(entry.get("rel", "")).lower().startswith("runtime/python/")
        for entry in prot_manifest.get("files", [])
    )

    # runtime/python was moved as a whole directory into target_dir on the same volume!
    assert _snapshot_hashes(target, py_rels) == py_before
    # All user data (weights, config, voices, memory, .part resume, unknown files) preserved bit-for-bit!
    assert _snapshot_hashes(legacy, user_rels) == user_before

    # Commit transaction (simulate NSIS writing new uninst.exe first)
    (target / "uninst.exe").write_bytes(b"new-nakalive-uninst")
    r_commit = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyCommitPending",
            "-UninstallLegacyTargetInstallDir",
            str(target),
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_path)},
    )
    assert r_commit.returncode == 0, r_commit.stdout + "\n" + r_commit.stderr
    assert "LEGACY_COMMIT_OK" in r_commit.stdout
    assert not hold_dir.exists()
    assert not idx_path.exists()
    assert _snapshot_hashes(target, py_rels) == py_before
    assert _snapshot_hashes(legacy, user_rels) == user_before


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell + csc target-preservation test")
def test_target_existing_python_env_not_overwritten_and_unchanged_files_no_backup(
    tmp_path: Path,
) -> None:
    builder = _load_module("openvts_builder_inc_reuse_2", BUILDER_PATH)
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    legacy = tmp_path / "OpenVTS-Live-Keep"
    target = tmp_path / "NakaLive-HasPython"
    stage = tmp_path / "stage_lite_2"
    py_rels, user_rels = _build_legacy_070_tree(legacy, csc, tmp_path)
    _make_lite_stage(stage)

    # Pre-populate target with an existing runtime/python -> MUST NOT be overwritten!
    (target / "runtime" / "python").mkdir(parents=True, exist_ok=True)
    (target / "runtime" / "python" / "python.exe").write_bytes(b"EXISTING-TARGET-PYTHON")

    py_before = _snapshot_hashes(legacy, py_rels)
    user_before = _snapshot_hashes(legacy, user_rels)

    del_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  foreach (string s in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
        "    string p = Path.Combine(dir, s);\n"
        "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
        "  }\n"
        "  return 0;\n"
        "} }\n"
    )
    uninst = _make_mock_pe(csc, tmp_path, del_cs, legacy / "uninst.exe")
    idx_path = tmp_path / "txn_existing_target.json"

    r = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyOpenVtsDir",
            str(legacy),
            "-UninstallLegacyRegUninstallString",
            f'"{uninst}"',
            "-UninstallLegacyTargetInstallDir",
            str(target),
            "-UninstallLegacyStageDir",
            str(stage),
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_path)},
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert "LEGACY_UNINSTALL_OK" in r.stdout
    # Target's existing python env untouched; legacy's python env preserved in legacy dir!
    assert (target / "runtime" / "python" / "python.exe").read_bytes() == b"EXISTING-TARGET-PYTHON"
    assert _snapshot_hashes(legacy, py_rels) == py_before
    assert _snapshot_hashes(legacy, user_rels) == user_before

    # Unchanged files in UpgradeMerge produce NO duplicate backup flag!
    flag_file = tmp_path / "unchanged_backup.flag"
    r_merge = _run_storage_ps1(
        ps_exe,
        [
            "-UpgradeMergeInstallRoot",
            str(target),
            "-UpgradeMergeSourceRoot",
            str(stage),
            "-UpgradeMergeFlagFile",
            str(flag_file),
        ],
        {},
    )
    assert r_merge.returncode == 0, r_merge.stdout + "\n" + r_merge.stderr
    assert not flag_file.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell + csc rollback & legacy schema test")
def test_uninstall_failure_and_deferred_crash_restore_python_and_user_assets(
    tmp_path: Path,
) -> None:
    builder = _load_module("openvts_builder_inc_reuse_3", BUILDER_PATH)
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    # Case A: uninst.exe exits non-zero (17) -> rollback restores whole runtime/python + exe + all user assets!
    leg_fail = tmp_path / "Legacy-FailUninst"
    py_rels_a, user_rels_a = _build_legacy_070_tree(leg_fail, csc, tmp_path)
    py_before_a = _snapshot_hashes(leg_fail, py_rels_a)
    user_before_a = _snapshot_hashes(leg_fail, user_rels_a)
    exe_before_a = (leg_fail / "OpenVTS-Live.exe").read_bytes()
    fail_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  return 17;\n"
        "} }\n"
    )
    u_fail = _make_mock_pe(csc, tmp_path, fail_cs, leg_fail / "uninst.exe")
    idx_a = tmp_path / "txn_fail_a.json"
    r_a = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyOpenVtsDir",
            str(leg_fail),
            "-UninstallLegacyRegUninstallString",
            f'"{u_fail}"',
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_a)},
    )
    assert r_a.returncode == 14, r_a.stdout + "\n" + r_a.stderr
    assert (leg_fail / "OpenVTS-Live.exe").read_bytes() == exe_before_a
    assert _snapshot_hashes(leg_fail, py_rels_a) == py_before_a
    assert _snapshot_hashes(leg_fail, user_rels_a) == user_before_a
    assert not idx_a.exists()

    # Case B: DeferCommit moves runtime/python to target_dir, then crashes before commit ->
    # RecoverOnly MUST move runtime/python BACK to legacy_dir and clean up target_dir!
    leg_rb = tmp_path / "Legacy-DeferCrash"
    tgt_rb = tmp_path / "Target-DeferCrash"
    stage_rb = tmp_path / "stage_rb"
    py_rels_b, user_rels_b = _build_legacy_070_tree(leg_rb, csc, tmp_path)
    _make_lite_stage(stage_rb)
    py_before_b = _snapshot_hashes(leg_rb, py_rels_b)
    user_before_b = _snapshot_hashes(leg_rb, user_rels_b)
    exe_before_b = (leg_rb / "OpenVTS-Live.exe").read_bytes()
    ok_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  foreach (string s in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
        "    string p = Path.Combine(dir, s);\n"
        "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
        "  }\n"
        "  return 0;\n"
        "} }\n"
    )
    u_ok = _make_mock_pe(csc, tmp_path, ok_cs, leg_rb / "uninst.exe")
    idx_b = tmp_path / "txn_rb_b.json"
    r_b = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyOpenVtsDir",
            str(leg_rb),
            "-UninstallLegacyRegUninstallString",
            f'"{u_ok}"',
            "-UninstallLegacyTargetInstallDir",
            str(tgt_rb),
            "-UninstallLegacyStageDir",
            str(stage_rb),
            "-UninstallLegacyDeferCommit",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_b)},
    )
    assert r_b.returncode == 0, r_b.stdout + "\n" + r_b.stderr
    assert (tgt_rb / "runtime" / "python" / "python.exe").is_file()

    r_rec = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyRecoverOnly",
            "-UninstallLegacyTargetInstallDir",
            str(tgt_rb),
            "-UninstallLegacySkipRegistryCheck",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_b)},
    )
    assert r_rec.returncode == 20, r_rec.stdout + "\n" + r_rec.stderr
    assert (leg_rb / "OpenVTS-Live.exe").read_bytes() == exe_before_b
    assert _snapshot_hashes(leg_rb, py_rels_b) == py_before_b
    assert _snapshot_hashes(leg_rb, user_rels_b) == user_before_b
    assert not (tgt_rb / "runtime" / "python").exists()
    assert not idx_b.exists()

    # Case C: Old schema 3 manifest WITHOUT python_runtime field still recovers cleanly!
    leg_old = tmp_path / "Legacy-OldSchema"
    (leg_old / "data").mkdir(parents=True)
    tx_old = "11223344556677889900aabbccddeeff"
    hold_old = tmp_path / f".nakalive-preserve-{tx_old[:12]}"
    (hold_old / "data").mkdir(parents=True)
    (hold_old / "data" / "config.yaml").write_bytes(b"old-schema-config")
    (hold_old / "legacy_program_backup").mkdir(parents=True)
    (hold_old / "legacy_program_backup" / "OpenVTS-Live.exe").write_bytes(b"OLD-SCHEMA-EXE")
    cfg_sha = _sha256(hold_old / "data" / "config.yaml")
    (hold_old / "protected_assets_manifest.json").write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_old,
                "state": "uninstalling",
                "legacy_dir": str(leg_old),
                "hold_dir": str(hold_old),
                "files": [
                    {
                        "rel": "data/config.yaml",
                        "group": "data",
                        "size": len(b"old-schema-config"),
                        "sha256": cfg_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    jp_old = tmp_path / ".nakalive-preserve-journal.json"
    jp_old.write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_old,
                "state": "uninstalling",
                "legacy_dir": str(leg_old),
                "hold_dir": str(hold_old),
            }
        ),
        encoding="utf-8",
    )
    idx_old = tmp_path / "txn_old_schema.json"
    idx_old.write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_old,
                "state": "uninstalling",
                "legacy_dir": str(leg_old),
                "target_dir": "",
                "hold_dir": str(hold_old),
                "journal_path": str(jp_old),
                "pid": 0,
                "uninst_pid": 0,
            }
        ),
        encoding="utf-8",
    )
    r_old = _run_storage_ps1(
        ps_exe,
        [
            "-UninstallLegacyRecoverOnly",
            "-UninstallLegacyOpenVtsDir",
            str(leg_old),
            "-UninstallLegacySkipRegistryCheck",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_old)},
    )
    assert r_old.returncode == 20, r_old.stdout + "\n" + r_old.stderr
    assert (leg_old / "data" / "config.yaml").read_bytes() == b"old-schema-config"
    assert (leg_old / "OpenVTS-Live.exe").read_bytes() == b"OLD-SCHEMA-EXE"
    assert not hold_old.exists()


def test_incremental_deps_installs_only_missing_or_outdated_package(
    tmp_path: Path,
) -> None:
    launcher = _load_module("openvts_launcher_inc_deps_test", LAUNCHER_PATH)
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        (
            "[project]\n"
            'name = "openvts-live"\n'
            'version = "0.7.8"\n'
            "dependencies = [\n"
            '  "pydantic>=2.7",\n'
            '  "aiohttp>=3.10",\n'
            '  "websockets>=12.0",\n'
            '  "mcp>=2.0",\n'
            '  "PyYAML>=6.0",\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    stamp = tmp_path / ".env_stamp.json"

    # Case 1: 4 satisfied, 1 missing (websockets) -> pip install ONLY receives websockets>=12.0!
    installed_missing_one = {
        "pydantic": "2.9.2",
        "aiohttp": "3.11.0",
        "mcp": "2.1.0",
        "pyyaml": "6.0.2",
    }
    calls_1: list[list[str]] = []

    def _fake_run_1(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        calls_1.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    ok1, _detail1 = launcher.run_pip_install_with_fallback(
        python_executable="python.exe",
        extras=(),
        mirror_mode="official",
        probe_fn=lambda _u: True,
        run_fn=_fake_run_1,
        emit=lambda _m: None,
        stamp_path=stamp,
        pyproject_path=pyproject,
        required_modules=("json",),
        verify_fn=lambda: [],
        dist_version_fn=lambda name: installed_missing_one.get(name),
    )
    assert ok1 is True
    assert len(calls_1) == 1
    assert "websockets>=12.0" in calls_1[0]
    assert "pydantic>=2.7" not in calls_1[0]
    assert "aiohttp>=3.10" not in calls_1[0]
    assert "mcp>=2.0" not in calls_1[0]
    assert "PyYAML>=6.0" not in calls_1[0]

    # Case 2: 4 satisfied, 1 version too old (mcp==1.20.0) -> pip install ONLY receives mcp>=2.0!
    installed_old_mcp = {
        "pydantic": "2.9.2",
        "aiohttp": "3.11.0",
        "websockets": "13.1",
        "mcp": "1.20.0",
        "pyyaml": "6.0.2",
    }
    calls_2: list[list[str]] = []

    def _fake_run_2(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        calls_2.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    ok2, _detail2 = launcher.run_pip_install_with_fallback(
        python_executable="python.exe",
        extras=(),
        mirror_mode="official",
        probe_fn=lambda _u: True,
        run_fn=_fake_run_2,
        emit=lambda _m: None,
        stamp_path=stamp,
        pyproject_path=pyproject,
        required_modules=("json",),
        verify_fn=lambda: [],
        dist_version_fn=lambda name: installed_old_mcp.get(name),
    )
    assert ok2 is True
    assert len(calls_2) == 1
    assert "mcp>=2.0" in calls_2[0]
    assert "pydantic>=2.7" not in calls_2[0]
    assert "websockets>=12.0" not in calls_2[0]

    # Case 3: All 5 satisfied -> NO pip call at all, stamp still updated!
    installed_all = {
        "pydantic": "2.9.2",
        "aiohttp": "3.11.0",
        "websockets": "13.1",
        "mcp": "2.1.0",
        "pyyaml": "6.0.2",
    }
    calls_3: list[list[str]] = []
    stamp_all = tmp_path / ".env_stamp_all.json"
    ok3, detail3 = launcher.run_pip_install_with_fallback(
        python_executable="python.exe",
        extras=(),
        mirror_mode="official",
        probe_fn=lambda _u: True,
        run_fn=lambda cmd, **_kw: calls_3.append(list(cmd)) or SimpleNamespace(returncode=0, stdout="", stderr=""),
        emit=lambda _m: None,
        stamp_path=stamp_all,
        pyproject_path=pyproject,
        required_modules=("json",),
        verify_fn=lambda: [],
        dist_version_fn=lambda name: installed_all.get(name),
    )
    assert ok3 is True
    assert calls_3 == []
    assert "无需重新安装" in detail3
    assert stamp_all.is_file()

    # Case 4: Dist metadata exists, but import check reports broken 'yaml' -> PyYAML>=6.0 is selected!
    unsat_broken = launcher.filter_unsatisfied_dependency_specs(
        ["pydantic>=2.7", "PyYAML>=6.0"],
        dist_version_fn=lambda name: installed_all.get(name),
        broken_modules=["yaml"],
    )
    assert unsat_broken == ["PyYAML>=6.0"]
