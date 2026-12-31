"""Regression tests for install-root storage confinement, migration and safe cleanup."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from openvts_live.storage import model_downloader, storage_migration, storage_policy, updater

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"
LCS_PATH = ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PS_UTF8_PREAMBLE = "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)"


def _find_powershell() -> str | None:
    override = os.environ.get("OPENVTS_TEST_POWERSHELL", "").strip()
    if override:
        return override
    return shutil.which("powershell") or shutil.which("pwsh")


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _venv_site_packages(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Lib" / "site-packages"
    lib_dir = venv / "lib"
    if lib_dir.is_dir():
        candidates = sorted(
            path for path in lib_dir.glob("python*/site-packages") if path.is_dir()
        )
        if candidates:
            return candidates[0]
    return lib_dir / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"


@contextlib.contextmanager
def _block_path_write(path: Path) -> Iterator[None]:
    """Make replacing/deleting path fail (readonly file on Windows, parent dir on POSIX)."""
    if os.name == "nt":
        os.chmod(path, stat.S_IREAD)
        try:
            yield
        finally:
            if path.exists():
                os.chmod(path, stat.S_IWRITE)
    else:
        parent = path.parent
        mode = stat.S_IMODE(parent.stat().st_mode)
        os.chmod(parent, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        try:
            yield
        finally:
            os.chmod(parent, mode)


@contextlib.contextmanager
def _block_path_rename(path: Path) -> Iterator[None]:
    """Make moving/renaming path fail without blocking reads."""
    if os.name == "nt":
        with open(path, "rb"):
            yield
    else:
        parent = path.parent
        mode = stat.S_IMODE(parent.stat().st_mode)
        os.chmod(parent, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        try:
            yield
        finally:
            os.chmod(parent, mode)


def _stage_new_program_files(source_root: Path, target_root: Path) -> None:
    """Pre-stage new release program files (not the manifest) for delete-failure tests."""
    for top in ("runtime", "skills"):
        base = source_root / top
        if not base.is_dir():
            continue
        for src in sorted(base.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(source_root)
            if rel.as_posix() == "runtime/app/release_files.json":
                continue
            dst = target_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    source_exe = source_root / "OpenVTS-Live.exe"
    if source_exe.is_file():
        shutil.copy2(source_exe, target_root / "OpenVTS-Live.exe")


@pytest.fixture(scope="module")
def launcher_module() -> ModuleType:
    return _load_module("openvts_storage_launcher_tests", LAUNCHER_PATH)


@pytest.fixture(autouse=True)
def _isolate_hf_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "isolated_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    monkeypatch.delenv("OPENVTS_INHERITED_HF_ROOTS", raising=False)
    for key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_config(data_dir: Path, *, tts: str, stt: str, qwen_venv: str = "") -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    config = data_dir / "config.yaml"
    text = (
        "audio:\n"
        f"  tts_runtime_dir: {json.dumps(tts)}\n"
        f"  stt_models_dir: {json.dumps(stt)}\n"
        f"  tts_qwen_venv_dir: {json.dumps(qwen_venv)}\n"
        "  tts_tier: low\n"
    )
    config.write_text(text, encoding="utf-8")
    return config


def _make_legacy_install(tmp_path: Path, name: str = "C_old") -> dict[str, Path]:
    legacy_root = tmp_path / name / "OpenVTS-Live"
    legacy_data = legacy_root / "data"
    tts = legacy_data / "tts_runtime"
    stt = legacy_data / "models" / "stt"
    (tts / "checkpoints" / "converter").mkdir(parents=True)
    (tts / "checkpoints" / "converter" / "checkpoint.pth").write_bytes(b"openvoice-weights")
    (tts / "hf_cache" / "hub").mkdir(parents=True)
    (tts / "hf_cache" / "hub" / "blob.bin").write_bytes(b"hf-cache")
    (tts / ".voicelab_ready.json").write_text('{"ready": true}', encoding="utf-8")
    stt.mkdir(parents=True)
    (stt / "model.int8.onnx").write_bytes(b"sensevoice")
    (stt / "tokens.txt").write_bytes(b"tokens")
    (stt / "silero_vad.onnx").write_bytes(b"vad")
    (legacy_root / "OpenVTS-Live.exe").write_bytes(b"MZ-old")
    (legacy_data / "voices").mkdir(parents=True)
    (legacy_data / "voices" / "user-voice.wav").write_bytes(b"user-voice")
    audition = legacy_data / "voice-audition-1227"
    audition.mkdir(parents=True)
    (audition / "recording.wav").write_bytes(b"do-not-touch")
    return {
        "root": legacy_root,
        "data": legacy_data,
        "tts": tts,
        "stt": stt,
        "audition": audition,
    }


def _make_junction(link: Path, target: Path) -> bool:
    try:
        os.symlink(str(target), str(link), target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.returncode == 0 and link.exists()
    return False


def _make_file_symlink(link: Path, target: Path) -> bool:
    try:
        os.symlink(str(target), str(link))
        return True
    except (OSError, NotImplementedError):
        return False


def _tree_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        with contextlib.suppress(OSError):
            total += path.stat().st_size
    return total


# ---------------------------------------------------------------------------
# Environment confinement
# ---------------------------------------------------------------------------


def test_storage_env_overrides_parity_and_inherited_override(
    tmp_path: Path, launcher_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "D_install" / "data"
    policy = storage_policy.resolve_storage_paths(data_dir, app_root=tmp_path / "D_install")
    expected = storage_policy.storage_env_overrides(policy)
    assert launcher_module._storage_env_overrides(data_dir) == expected
    for key in (
        "TEMP",
        "TMP",
        "TMPDIR",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "TORCH_HOME",
        "MODELSCOPE_CACHE",
        "XDG_CACHE_HOME",
        "PYTHONUSERBASE",
    ):
        assert key in expected
        assert expected[key].startswith(str(data_dir))

    fake_c = tmp_path / "C_home"
    env = {
        "TEMP": str(fake_c / "temp"),
        "TMP": str(fake_c / "temp"),
        "PIP_CACHE_DIR": str(fake_c / "pip"),
        "PIP_TARGET": str(fake_c / "target"),
        "UV_CACHE_DIR": str(fake_c / "uv"),
        "UV_PYTHON_INSTALL_DIR": str(fake_c / "uv_python"),
        "HF_HOME": str(fake_c / "hf"),
        "HF_HUB_CACHE": str(fake_c / "hf_hub"),
        "HUGGINGFACE_HUB_CACHE": str(fake_c / "hf_hub2"),
        "TRANSFORMERS_CACHE": str(fake_c / "tf"),
        "TORCH_HOME": str(fake_c / "torch"),
        "MODELSCOPE_CACHE": str(fake_c / "ms"),
        "TMPDIR": str(fake_c / "tmpdir"),
        "PYTHONHOME": str(fake_c / "python"),
    }
    original_process_env = dict(os.environ)
    paths, undo = storage_policy.apply_storage_environment(data_dir, env=env)
    assert env["TEMP"].startswith(str(data_dir))
    assert env["HF_HUB_CACHE"] == env["HUGGINGFACE_HUB_CACHE"] == env["TRANSFORMERS_CACHE"]
    assert env["PIP_CACHE_DIR"].startswith(str(data_dir))
    assert "PIP_TARGET" not in env and "PYTHONHOME" not in env
    inherited_roots = env["OPENVTS_INHERITED_HF_ROOTS"]
    assert str(fake_c / "hf_hub") in inherited_roots
    assert str(fake_c / "hf_hub2") in inherited_roots
    assert paths.temp_dir.is_dir()
    assert dict(os.environ) == original_process_env
    storage_policy.restore_environment(undo, env=env)
    assert env["TEMP"] == str(fake_c / "temp")
    assert env["PIP_TARGET"] == str(fake_c / "target")
    assert "OPENVTS_INHERITED_HF_ROOTS" not in env

    launcher_hub = fake_c / "launcher_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(launcher_hub))
    launcher_undo = launcher_module.apply_storage_environment(data_dir, create=False)
    try:
        assert str(launcher_hub) in os.environ.get("OPENVTS_INHERITED_HF_ROOTS", "")
        assert os.environ["HF_HUB_CACHE"].startswith(str(data_dir))
    finally:
        launcher_module.restore_storage_environment(launcher_undo)
    assert os.environ.get("HF_HUB_CACHE") == str(launcher_hub)


def test_launcher_check_is_readonly_and_restores_environment(
    tmp_path: Path, launcher_module: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "missing_data"
    before_temp = os.environ.get("TEMP")
    before_hf = os.environ.get("HF_HOME")
    rc = launcher_module.main(["--check", "--data-dir", str(data_dir)])
    assert rc == 1
    assert not data_dir.exists()
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["storage_root"] == str(data_dir)
    assert payload["storage_temp"] == str(data_dir / "temp")
    assert os.environ.get("TEMP") == before_temp
    assert os.environ.get("HF_HOME") == before_hf


# ---------------------------------------------------------------------------
# Legacy migration from simulated old C install to new D install
# ---------------------------------------------------------------------------


def test_install_on_d_migrates_old_c_resources_and_stays_offline(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(
        data_d,
        tts=str(legacy["tts"]),
        stt=str(legacy["stt"]),
    )
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert report["summary"]["migrated"] == 2
    new_tts = data_d / "tts_runtime"
    new_stt = data_d / "models" / "stt"
    migrated_weight = new_tts / "checkpoints" / "converter" / "checkpoint.pth"
    assert migrated_weight.read_bytes() == b"openvoice-weights"
    assert (new_tts / "hf_cache" / "hub" / "blob.bin").read_bytes() == b"hf-cache"
    assert (new_stt / "model.int8.onnx").read_bytes() == b"sensevoice"
    loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == new_tts
    assert Path(loaded["audio"]["stt_models_dir"]) == new_stt
    # Legacy sources are copied/verified but never auto-deleted on migration.
    kept_weight = legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth")
    assert kept_weight.read_bytes() == b"openvoice-weights"
    assert legacy["stt"].joinpath("model.int8.onnx").read_bytes() == b"sensevoice"
    assert report["summary"]["freed_bytes"] == 0
    migrated_items = [i for i in report["items"] if i.get("status") == "migrated"]
    assert all(item.get("kept_source") for item in migrated_items)
    # User data and audition recordings are never deleted or moved by migration.
    assert legacy["audition"].joinpath("recording.wav").read_bytes() == b"do-not-touch"
    assert legacy["data"].joinpath("voices", "user-voice.wav").read_bytes() == b"user-voice"
    # With the old drive gone, the migrated data is still complete/offline.
    shutil.rmtree(tmp_path / "C_old")
    assert (new_tts / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    assert (new_stt / "silero_vad.onnx").is_file()
    state = json.loads((data_d / "runtime" / "storage_migration.json").read_text(encoding="utf-8"))
    assert state["migration"]["status"] == "ok"
    second = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert second["status"] == "noop"


def test_missing_legacy_absolute_path_is_repointed_without_touching_external(
    tmp_path: Path,
) -> None:
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(
        data_d,
        tts=str(tmp_path / "C_gone" / "data" / "tts_runtime"),
        stt=str(tmp_path / "custom_external" / "stt"),
    )
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok"
    loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_d / "tts_runtime"
    # External custom path (missing or not) is left verbatim.
    assert loaded["audio"]["stt_models_dir"] == str(tmp_path / "custom_external" / "stt")
    statuses = {item["key"]: item["status"] for item in report["items"]}
    assert statuses["tts_runtime_dir"] == "repointed"
    assert statuses["stt_models_dir"] == "kept_custom"


def test_migration_space_insufficient_reports_target_need_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    before = config.read_text(encoding="utf-8")
    monkeypatch.setattr(storage_policy, "available_bytes", lambda _path: 128)
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "storage_insufficient_space"
    message = report["message_zh"]
    assert "目标位置" in message and "需要" in message and "可用" in message
    assert str(data_d) in message
    assert config.read_text(encoding="utf-8") == before
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert not (data_d / "tts_runtime" / "checkpoints").exists()


def test_migration_unwritable_target_stops_safely(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    blocked_data = tmp_path / "D_install" / "data"
    blocked_data.parent.mkdir(parents=True)
    blocked_data.write_bytes(b"i-am-a-file")
    before = (legacy["tts"] / ".voicelab_ready.json").read_bytes()
    report = storage_migration.migrate_storage(
        blocked_data, app_root=tmp_path / "D_install", cleanup_stale_temp=False
    )
    assert report["status"] == "storage_unwritable"
    assert "目标位置不可写" in report["message_zh"]
    assert str(blocked_data) in report["message_zh"]
    assert (legacy["tts"] / ".voicelab_ready.json").read_bytes() == before
    with pytest.raises(storage_policy.StorageUnavailableError, match="目标位置不可写"):
        storage_policy.ensure_writable(blocked_data / "child")


def test_migration_conflict_keeps_existing_files_and_retry_is_idempotent(
    tmp_path: Path,
) -> None:
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    before_config = config.read_text(encoding="utf-8")
    dest_tts = data_d / "tts_runtime"
    dest_tts.mkdir(parents=True)
    conflict = dest_tts / ".voicelab_ready.json"
    conflict.write_text('{"user": true}', encoding="utf-8")
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    assert report["summary"]["conflicts"] == 1
    assert conflict.read_text(encoding="utf-8") == '{"user": true}'
    assert config.read_text(encoding="utf-8") == before_config
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert not (dest_tts / "checkpoints").exists()

    # Retry after resolving the conflict reuses identical files and completes.
    conflict.write_text('{"ready": true}', encoding="utf-8")
    retry = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert retry["status"] == "ok", retry
    migrated_weight = dest_tts / "checkpoints" / "converter" / "checkpoint.pth"
    assert migrated_weight.read_bytes() == b"openvoice-weights"
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert loaded["audio"]["tts_runtime_dir"] == str(dest_tts)


def test_migration_interrupted_staging_and_concurrent_lock(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    data_d.mkdir(parents=True, exist_ok=True)
    stale_stage = data_d / ".openvts-staging-migrate-999-deadbeef"
    stale_stage.mkdir()
    (stale_stage / "partial.bin").write_bytes(b"incomplete")
    lock = data_d / "runtime" / "storage_migration.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps({"pid": os.getpid(), "created_epoch": time.time() - 30000}),
        encoding="utf-8-sig",
    )
    busy = storage_migration.migrate_storage(data_d, app_root=install_d, cleanup_stale_temp=False)
    assert busy["status"] == "busy"
    assert stale_stage.exists()
    assert legacy["tts"].is_dir()
    assert config.read_text(encoding="utf-8")
    lock.unlink()
    retry = storage_migration.migrate_storage(data_d, app_root=install_d, cleanup_stale_temp=False)
    assert retry["status"] == "ok", retry
    assert not stale_stage.exists()
    assert retry["staging_cleanup"]["freed_bytes"] >= len(b"incomplete")
    leftover = list(data_d.glob(".openvts-staging-*"))
    assert leftover == []


# ---------------------------------------------------------------------------
# Links, shared caches and custom paths
# ---------------------------------------------------------------------------


def test_migration_and_cleanup_never_follow_links_outside(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"outside-secret")
    link_inside = legacy["tts"] / "checkpoints" / "link_out"
    if not _make_junction(link_inside, outside):
        pytest.skip("cannot create symlink/junction on this host")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    assert report["blockers"]
    item = next(i for i in report["items"] if i["key"] == "tts_runtime_dir")
    assert item["status"] == "skipped_reparse"
    assert "符号链接或目录联接点" in item["reason"]
    assert not (data_d / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").exists()
    assert not (data_d / "tts_runtime" / "checkpoints" / "link_out").exists()
    assert (outside / "secret.txt").read_bytes() == b"outside-secret"
    assert link_inside.exists()
    loaded_cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert loaded_cfg["audio"]["tts_runtime_dir"] == str(legacy["tts"])
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()

    # Removing the link and retrying completes migration without deleting old files.
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "rmdir", str(link_inside)], capture_output=True)
    else:
        link_inside.unlink()
    retry = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert retry["status"] == "ok", retry
    assert (data_d / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["audio"]["tts_runtime_dir"] == str(
        data_d / "tts_runtime"
    )

    # Cleanup must also skip a junction placed inside a managed cache directory.
    pip_cache = data_d / "cache" / "pip"
    pip_cache.mkdir(parents=True, exist_ok=True)
    (pip_cache / "wheel.whl").write_bytes(b"cache")
    link_cache = pip_cache / "escape"
    assert _make_junction(link_cache, outside)
    cleanup = storage_policy.cleanup_storage(data_d, app_root=install_d)
    assert not (pip_cache / "wheel.whl").exists()
    assert (outside / "secret.txt").read_bytes() == b"outside-secret"
    assert link_cache.exists()
    assert any(item["reason"] == "reparse_point" for item in cleanup["skipped"])


def test_source_root_link_is_not_migrated_or_deleted(tmp_path: Path) -> None:
    outside = tmp_path / "outside_tts"
    outside.mkdir()
    (outside / ".voicelab_ready.json").write_text('{"ready": true}', encoding="utf-8")
    (outside / "weights.bin").write_bytes(b"outside")
    link_source = tmp_path / "C_link" / "OpenVTS-Live" / "data" / "tts_runtime"
    link_source.parent.mkdir(parents=True)
    (link_source.parent.parent / "OpenVTS-Live.exe").write_bytes(b"MZ")
    if not _make_junction(link_source, outside):
        pytest.skip("cannot create symlink/junction on this host")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(link_source), stt=str(data_d / "models" / "stt"))
    before = config.read_text(encoding="utf-8")
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "noop"
    assert config.read_text(encoding="utf-8") == before
    assert (outside / "weights.bin").read_bytes() == b"outside"
    assert link_source.exists()


def test_external_custom_paths_and_shared_caches_are_preserved(tmp_path: Path) -> None:
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    custom_tts = tmp_path / "D_custom" / "my_models"
    custom_tts.mkdir(parents=True)
    (custom_tts / ".voicelab_ready.json").write_text('{"ready": true}', encoding="utf-8")
    (custom_tts / "weights.bin").write_bytes(b"custom-weights")
    config = _write_config(data_d, tts=str(custom_tts), stt=str(data_d / "models" / "stt"))
    before = config.read_text(encoding="utf-8")
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "noop"
    assert report["items"][0]["status"] == "kept_custom"
    assert config.read_text(encoding="utf-8") == before
    assert (custom_tts / "weights.bin").read_bytes() == b"custom-weights"

    # Shared pip/uv/HF caches and unrelated temp entries are never cleaned.
    fake_home = tmp_path / "fake_home"
    shared_pip = fake_home / "AppData" / "Local" / "pip" / "Cache"
    shared_uv = fake_home / "AppData" / "Local" / "uv" / "cache"
    shared_hf = fake_home / ".cache" / "huggingface" / "hub"
    for directory in (shared_pip, shared_uv, shared_hf):
        directory.mkdir(parents=True)
        (directory / "shared.bin").write_bytes(b"shared")
    fake_system_temp = tmp_path / "fake_system_temp"
    fake_system_temp.mkdir()
    stale_app_temp = fake_system_temp / ("ovts-uv-" + "a" * 32)
    stale_app_temp.mkdir()
    (stale_app_temp / "old.bin").write_bytes(b"old-temp")
    old_time = time.time() - 3 * 86400
    os.utime(stale_app_temp, (old_time, old_time))
    fresh_app_temp = fake_system_temp / ("openvts-bootstrap-" + "b" * 32)
    fresh_app_temp.mkdir()
    (fresh_app_temp / "active.bin").write_bytes(b"active")
    foreign_temp = fake_system_temp / "some-other-app"
    foreign_temp.mkdir()
    (foreign_temp / "keep.txt").write_bytes(b"keep")
    old_td = storage_migration._stale_app_temp_cleanup(data_d, legacy_system_temp=fake_system_temp)
    assert old_td["freed_bytes"] == len(b"old-temp")
    assert not stale_app_temp.exists()
    assert fresh_app_temp.joinpath("active.bin").is_file()
    assert foreign_temp.joinpath("keep.txt").is_file()
    for directory in (shared_pip, shared_uv, shared_hf):
        assert directory.joinpath("shared.bin").read_bytes() == b"shared"



# ---------------------------------------------------------------------------
# Cleanup boundaries
# ---------------------------------------------------------------------------


def test_cleanup_removes_only_owned_artifacts_and_keeps_user_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "D_install" / "data"
    paths = storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    (data_dir / "temp" / "junk.tmp").write_bytes(b"temp-junk")
    (data_dir / "temp" / "nested").mkdir()
    (data_dir / "temp" / "nested" / "x.bin").write_bytes(b"nested")
    (paths.pip_cache_dir / "wheel.whl").write_bytes(b"pip-wheel")
    (paths.uv_cache_dir / "archive.bin").write_bytes(b"uv-cache")
    (data_dir / "runtime" / "updates" / "OpenVTS-Live-Setup-0.7.2.exe").write_bytes(b"installer")
    staging = data_dir / "tts_runtime" / "models" / ".openvts-staging-migrate-1-dead"
    staging.mkdir(parents=True)
    (staging / "part.bin").write_bytes(b"stage")
    partial = data_dir / "tts_runtime" / "models" / "weights.safetensors.download"
    partial.write_bytes(b"partial")
    model_ok = data_dir / "tts_runtime" / "models" / "weights.safetensors"
    model_ok.write_bytes(b"real-model")
    stt_ok = data_dir / "models" / "stt" / "silero_vad.onnx"
    stt_ok.write_bytes(b"real-stt")
    voice = data_dir / "voices" / "voice.wav"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"user-voice")
    persona = data_dir / "personas" / "p.json"
    persona.parent.mkdir(parents=True)
    persona.write_text("[]", encoding="utf-8")
    audition = data_dir / "voice-audition-1227" / "recording.wav"
    audition.parent.mkdir(parents=True)
    audition.write_bytes(b"audition")
    config = data_dir / "config.yaml"
    config.write_text("audio: {}\n", encoding="utf-8")
    log = data_dir / "logs" / "launch.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("log", encoding="utf-8")
    unknown = data_dir / "my_notes.txt"
    unknown.write_text("user", encoding="utf-8")

    report = storage_policy.cleanup_storage(
        data_dir, app_root=tmp_path / "D_install", min_partial_age_seconds=0
    )
    assert report["status"] == "ok"
    assert report["freed_bytes"] > 0
    assert not (data_dir / "temp" / "junk.tmp").exists()
    assert not (paths.pip_cache_dir / "wheel.whl").exists()
    assert not (paths.uv_cache_dir / "archive.bin").exists()
    assert not (data_dir / "runtime" / "updates" / "OpenVTS-Live-Setup-0.7.2.exe").exists()
    assert not staging.exists()
    assert not partial.exists()
    for kept in (model_ok, stt_ok, voice, persona, audition, config, log, unknown):
        assert kept.exists(), kept
    state_path = data_dir / "runtime" / "storage_migration.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["last_cleanup"]["reason"] == "safe_cleanup"


# ---------------------------------------------------------------------------
# Capacity / read-only guards in downloaders and launcher
# ---------------------------------------------------------------------------


def test_model_downloader_and_updater_space_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage_policy, "available_bytes", lambda _path: 64)
    report = model_downloader.download_missing_voice_models(
        tts_dir=tmp_path / "tts",
        stt_dir=tmp_path / "stt",
        only="stt",
        mirror_mode="global",
        probe_fn=lambda _url: None,
        timeout_seconds=1.0,
    )
    assert report["success"] is False
    error_text = report["errors"]["sensevoice"]
    assert "磁盘空间不足" in error_text and "目标位置" in error_text
    assert "需要" in error_text and "可用" in error_text
    assert str(tmp_path / "stt") in error_text
    assert "磁盘空间不足" in report["message_zh"]

    asset = {
        "name": "OpenVTS-Live-Setup-0.9.0.exe",
        "url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.9.0/OpenVTS-Live-Setup-0.9.0.exe",
        "sha256": "a" * 64,
        "size": 1024 * 1024,
    }
    with pytest.raises(updater.UpdateError) as excinfo:
        updater.download_update(asset, tmp_path / "updates")
    text = str(excinfo.value)
    assert "磁盘空间不足" in text and str(tmp_path / "updates") in text


def test_launcher_space_writable_and_pip_guards(
    tmp_path: Path, launcher_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = tmp_path / "blocked_file"
    blocked.write_bytes(b"file")
    with pytest.raises(launcher_module.LaunchError, match="目标位置不可写"):
        launcher_module.assert_storage_writable(blocked / "dir", purpose="测试")
    monkeypatch.setattr(launcher_module, "_available_storage_bytes", lambda _path: 10)
    with pytest.raises(launcher_module.LaunchError) as excinfo:
        launcher_module.assert_storage_space(tmp_path, 2048, purpose="测试写入")
    message = str(excinfo.value)
    assert "目标位置" in message and "需要" in message and "可用" in message
    calls: list[Any] = []
    ok, detail = launcher_module.run_pip_install_with_fallback(
        run_fn=lambda *a, **k: calls.append(a),
        emit=lambda _m: None,
        mirror_mode="cn",
        probe_fn=lambda _url: False,
    )
    assert ok is False and "磁盘空间不足" in detail
    assert calls == []
    monkeypatch.setenv("OPENVTS_STORAGE_REQUIRED_BYTES", "12345")
    assert launcher_module._min_storage_free_bytes() == 12345


def test_launcher_cli_migrate_report_cleanup_and_env_restore(
    tmp_path: Path,
    launcher_module: ModuleType,
    capsys: pytest.CaptureFixture[str],
) -> None:
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_config(data_d, tts=str(legacy["tts"]), stt=data_d.joinpath("models", "stt").as_posix())
    before_temp = os.environ.get("TEMP")
    rc = launcher_module.main(["--migrate-storage", "--data-dir", str(data_d)])
    assert rc == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["status"] == "ok"
    assert os.environ.get("TEMP") == before_temp

    rc = launcher_module.main(["--storage-report", "--data-dir", str(data_d)])
    assert rc == 0
    overview = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert overview["data_dir"] == str(data_d)
    assert any(item["id"] == "tts_runtime" for item in overview["items"])
    assert overview["migration"]["status"] == "ok"

    (data_d / "cache" / "pip" / "x.whl").write_bytes(b"cache")
    (data_d / "temp" / "junk.tmp").write_bytes(b"temp")
    voice = data_d / "voices" / "keep.wav"
    voice.parent.mkdir(parents=True, exist_ok=True)
    voice.write_bytes(b"voice")
    rc = launcher_module.main(["--cleanup-storage", "--data-dir", str(data_d)])
    assert rc == 0
    cleanup = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert cleanup["freed_bytes"] >= 8
    assert not (data_d / "cache" / "pip" / "x.whl").exists()
    assert voice.is_file()
    assert os.environ.get("TEMP") == before_temp


# ---------------------------------------------------------------------------
# Windows scripts and launcher contract
# ---------------------------------------------------------------------------


def test_powershell_storage_common_helpers_sandboxed(tmp_path: Path) -> None:
    ps_exe = _find_powershell()
    assert ps_exe is not None
    common = (ROOT / "scripts" / "storage_common.ps1").resolve()
    data_root = tmp_path / "D_install" / "data"
    blocked = tmp_path / "blocked_file"
    blocked.write_bytes(b"file")
    script = tmp_path / "check_storage.ps1"
    common_literal = str(common).replace("'", "''")
    data_literal = str(data_root).replace("'", "''")
    blocked_literal = str(blocked / "sub").replace("'", "''")
    script_lines = [
        "$ErrorActionPreference = 'Stop'",
        PS_UTF8_PREAMBLE,
        f". '{common_literal}'",
        f"$dataRoot = '{data_literal}'",
        "$paths = Initialize-OpenVtsStorage -DataRoot $dataRoot "
        "-RequiredBytes 1024 -Purpose '测试'",
        "$badSpace = ''",
        "try {",
        "  Assert-OpenVtsStorageSpace -TargetDir $paths.DataRoot -RequiredBytes 999999999999 "
        "-Purpose '测试' | Out-Null",
        "} catch { $badSpace = $_.Exception.Message }",
        "$badWrite = ''",
        "try {",
        f"  Assert-OpenVtsStorageWritable -TargetDir '{blocked_literal}' "
        "-Purpose '测试' | Out-Null",
        "} catch { $badWrite = $_.Exception.Message }",
        "[IO.File]::WriteAllText((Join-Path $paths.PipCacheDir 'a.whl'), 'cache')",
        "[IO.File]::WriteAllText((Join-Path $paths.DataRoot 'keep.txt'), 'keep')",
        "$freed = Clear-OpenVtsAppCache -DataRoot $paths.DataRoot",
        "$result = [ordered]@{",
        "  temp = $env:TEMP",
        "  pip = $env:PIP_CACHE_DIR",
        "  hfHub = $env:HF_HUB_CACHE",
        "  uvPython = $env:UV_PYTHON_INSTALL_DIR",
        "  torch = $env:TORCH_HOME",
        "  modelscope = $env:MODELSCOPE_CACHE",
        "  badSpace = $badSpace",
        "  badWrite = $badWrite",
        "  freed = $freed",
        "  pipCleared = -not (Test-Path -LiteralPath (Join-Path $paths.PipCacheDir 'a.whl'))",
        "  keepPreserved = Test-Path -LiteralPath (Join-Path $paths.DataRoot 'keep.txt')",
        "}",
        "Write-Output ($result | ConvertTo-Json -Compress)",
    ]
    script.write_text("\n".join(script_lines) + "\n", encoding="utf-8-sig")
    result = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(payload["temp"]).is_relative_to(data_root)
    assert Path(payload["pip"]).is_relative_to(data_root)
    assert Path(payload["hfHub"]).is_relative_to(data_root)
    assert Path(payload["uvPython"]).is_relative_to(data_root)
    assert Path(payload["torch"]).is_relative_to(data_root)
    assert Path(payload["modelscope"]).is_relative_to(data_root)
    for token in ("目标位置", "需要", "可用"):
        assert token in payload["badSpace"]
    assert "目标位置不可写" in payload["badWrite"]
    assert payload["pipCleared"] and payload["keepPreserved"]
    assert payload["freed"] >= len(b"cache")


def test_powershell_51_and_7_utf8_chinese_output_without_external_codepage(
    tmp_path: Path,
) -> None:
    candidates: list[str] = []
    ps51 = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    if ps51.is_file():
        candidates.append(str(ps51))
    pwsh = shutil.which("pwsh")
    if pwsh and pwsh not in candidates:
        candidates.append(pwsh)
    assert candidates, "expected at least one PowerShell runtime"
    script = tmp_path / "encoding_probe.ps1"
    script.write_text(
        "\n".join(
            [
                "$ErrorActionPreference = 'Stop'",
                "[Console]::OutputEncoding = [System.Text.Encoding]::GetEncoding(936)",
                PS_UTF8_PREAMBLE,
                "$result = [ordered]@{ message = "
                "'目标位置不可写：需要 1 GB，可用 0 B（正在进行）' }",
                "Write-Output ($result | ConvertTo-Json -Compress)",
            ]
        )
        + "\n",
        encoding="utf-8-sig",
    )
    for exe in candidates:
        result = subprocess.run(
            [exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert result.returncode == 0, f"{exe}: {result.stdout}{result.stderr}"
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert "目标位置不可写" in payload["message"]
        assert "正在进行" in payload["message"]


def test_bootstrap_scripts_use_confined_storage_and_cleanup() -> None:
    scripts = {
        "bootstrap_portable.ps1": (
            "$TempDir = Join-Path $StoragePaths.TempDir",
            "--cleanup-install-caches",
            "[string]$DataDir",
            "--data-dir $DataRoot",
            "Enter-OpenVtsStorageOperation",
            "Exit-OpenVtsStorageOperation",
        ),
        "bootstrap_voicelab.ps1": (
            "Write-OpenVtsFailureLog",
            "-DataRoot $DataRoot",
            "removed = $true",
        ),
        "bootstrap_cosyvoice.ps1": (
            "Initialize-OpenVtsStorage",
            "Clear-OpenVtsAppCache",
            "-DataRoot $DataRoot",
            "Enter-OpenVtsStorageOperation",
            "[int64](4GB)",
        ),
    }
    for name, markers in scripts.items():
        raw = (ROOT / "scripts" / name).read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        assert "storage_common.ps1" in text
        for marker in markers:
            assert marker in text, (name, marker)
        assert "Resolve-OpenVtsDataRootForTarget" not in text, name
    portable = (ROOT / "scripts" / "bootstrap_portable.ps1").read_text(encoding="utf-8-sig")
    assert "$TempDir = Join-Path ([System.IO.Path]::GetTempPath())" not in portable
    common = (ROOT / "scripts" / "storage_common.ps1").read_bytes()
    assert common.startswith(b"\xef\xbb\xbf")
    assert common.count(b"\n") == common.count(b"\r\n")


@pytest.mark.skipif(os.name != "nt", reason="Windows .NET Framework csc.exe only")
def test_csharp_launcher_storage_contract_compiles(tmp_path: Path) -> None:
    text = LCS_PATH.read_text(encoding="utf-8")
    for token in (
        "internal static class StoragePolicy",
        "StoragePolicy.ApplyEnvironment",
        "StoragePolicy.EnsureReady",
        "public static bool EnsureWritable",
        "MinRuntimeFreeBytes",
        "PIP_CACHE_DIR",
        "PIP_CONFIG_FILE",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "MODELSCOPE_CACHE",
        "TORCH_HOME",
        "TEMP",
        "StoragePolicy.ApplyEnvironment(psi, layout)",
        "public static ProcessStartInfo CreateConsolePsi(",
        "ChildCommands.CreateConsolePsi(layout, checkArgs, mirrorMode)",
        "ChildCommands.CreateConsolePsi(layout, installArgs, mirrorMode)",
        ' -DataDir " + ProcessUtil.QuoteArg(layout.DataDir)',
    ):
        assert token in text, token
    # Verify unified delegation chain: CreateConsolePsi / CreateGuiPsi -> CreatePsi -> ApplyEnvironment
    create_psi_start = text.index("public static ProcessStartInfo CreatePsi(")
    create_console_start = text.index("public static ProcessStartInfo CreateConsolePsi(", create_psi_start)
    create_gui_start = text.index("public static ProcessStartInfo CreateGuiPsi(", create_console_start)
    run_capture_start = text.index("public static ChildResult RunCapture(", create_gui_start)
    create_psi_body = text[create_psi_start:create_console_start]
    create_console_body = text[create_console_start:create_gui_start]
    create_gui_body = text[create_gui_start:run_capture_start]
    assert "StoragePolicy.ApplyEnvironment(psi, layout);" in create_psi_body
    assert "CreatePsi(" in create_console_body
    assert "CreatePsi(" in create_gui_body
    # Verify every PowerShell bootstrap launch path also applies StoragePolicy.ApplyEnvironment
    ps_launches = [
        idx
        for idx in range(len(text))
        if text.startswith('psi.FileName = "powershell.exe";', idx)
    ]
    assert len(ps_launches) >= 2
    for idx in ps_launches:
        snippet = text[idx : idx + 1200]
        assert "layout.BootstrapPs1Path" in snippet
        assert "StoragePolicy.ApplyEnvironment(psi, layout);" in snippet
    # All Python/bootstrap child-process creation paths go through CreatePsi or the bootstrap blocks above
    assert text.count("StoragePolicy.ApplyEnvironment(psi, layout);") == 1 + len(ps_launches)
    builder = _load_module(
        "openvts_storage_builder_tests", ROOT / "scripts" / "build_windows_release.py"
    )
    csc = builder.find_csc()
    if not csc.is_file():
        pytest.skip("csc.exe not available")
    build_dir = tmp_path / "cs_build"
    build_dir.mkdir(parents=True)
    try:
        icon = builder.generate_icon(build_dir / "icon.ico")
        exe = builder.compile_launcher(
            csc_path=csc,
            icon_path=icon,
            output_path=build_dir / "OpenVTS-Live.exe",
            version="0.1.0",
            build_dir=build_dir,
        )
        assert exe.is_file() and exe.stat().st_size > 10000
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# UI: storage management tab and startup migration hook
# ---------------------------------------------------------------------------


def _wait_until(app: Any, predicate: Any, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting for UI task")


def test_storage_management_tab_shows_locations_usage_and_safe_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import (
        SettingsDialog,
        drain_active_settings_workers,
    )

    app = QApplication.instance() or QApplication([])
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    _write_config(data_dir, tts=str(legacy["tts"]), stt=str(data_dir / "models" / "stt"))
    storage_migration.migrate_storage(data_dir, app_root=install_d, cleanup_stale_temp=False)
    (data_dir / "cache" / "pip" / "wheel.whl").write_bytes(b"cache-bytes")
    (data_dir / "temp" / "junk.bin").write_bytes(b"temp-bytes")
    audition = data_dir / "voice-audition-1227" / "recording.wav"
    audition.parent.mkdir(parents=True)
    audition.write_bytes(b"audition")
    voice = data_dir / "voices" / "keep.wav"
    voice.parent.mkdir(parents=True, exist_ok=True)
    voice.write_bytes(b"voice")

    repo = AssetRepository(base_dir=data_dir)
    dlg = SettingsDialog(repo)
    assert dlg.tabs.count() == 5
    assert dlg.tabs.tabText(4) == "关于"
    assert dlg.tabs.tabText(3) == "存储管理"
    assert hasattr(dlg, "storage_cleanup_btn") and hasattr(dlg, "storage_migrate_btn")
    overview = dlg._refresh_storage_sync()
    assert overview["data_dir"] == str(data_dir)
    assert str(data_dir) in dlg.storage_data_label.text()
    assert "可用空间" in dlg.storage_space_label.text()
    assert dlg.storage_items_layout.count() >= 10
    assert "上次迁移" in dlg.storage_migration_label.text()
    assert "已迁移" in dlg.storage_migration_label.text()
    dlg._on_cleanup_storage()
    _wait_until(app, lambda: dlg.storage_cleanup_btn.isEnabled())
    assert not (data_dir / "cache" / "pip" / "wheel.whl").exists()
    assert not (data_dir / "temp" / "junk.bin").exists()
    assert voice.is_file() and audition.is_file()
    assert (data_dir / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    assert "清理" in dlg.storage_cleanup_label.text()
    dlg.close()
    dlg.deleteLater()
    drain_active_settings_workers(wait_ms=1500)
    app.processEvents()


def test_headless_startup_migration_hook_updates_config(tmp_path: Path) -> None:
    from openvts_live.ui.window import _run_startup_storage_migration

    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    config = _write_config(
        data_dir,
        tts=str(legacy["tts"]),
        stt=str(data_dir / "models" / "stt"),
    )
    report = _run_startup_storage_migration(data_dir)
    assert report is not None and report["status"] == "ok"
    loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_dir / "tts_runtime"
    assert (data_dir / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    assert legacy["audition"].joinpath("recording.wav").is_file()


# ---------------------------------------------------------------------------
# Repair round regressions: trusted discovery, HF roots, links, locks, UI
# ---------------------------------------------------------------------------


def _write_full_old_config(legacy: dict[str, Path], *, api_key: str = "sk-old-secret") -> None:
    old_data = legacy["data"]
    token = old_data / "vts.token"
    token.write_text("old-vts-token", encoding="utf-8")
    (old_data / "presets.json").write_text('[{"id": "old-preset"}]', encoding="utf-8")
    personas = old_data / "personas"
    personas.mkdir(parents=True, exist_ok=True)
    (personas / "p1.json").write_text('{"name": "旧人设"}', encoding="utf-8")
    config = old_data / "config.yaml"
    config.write_text(
        "llm:\n"
        f"  api_key: {json.dumps(api_key)}\n"
        "  provider_id: deepseek\n"
        "vts:\n"
        f"  token_path: {json.dumps(str(token))}\n"
        "audio:\n"
        f"  tts_runtime_dir: {json.dumps(str(legacy['tts']))}\n"
        f"  stt_models_dir: {json.dumps(str(legacy['stt']))}\n"
        '  tts_qwen_venv_dir: ""\n'
        f"data_dir: {json.dumps(str(old_data))}\n"
        "active_preset_id: old-preset\n",
        encoding="utf-8",
    )
    (old_data / "vts_models").mkdir(exist_ok=True)
    (old_data / "vts_models" / "model.json").write_text("[]", encoding="utf-8")


def _write_handoff(data_dir: Path, *, install_dir: Path, legacy_data: Path) -> None:
    handoff = data_dir / "runtime" / "installer_handoff.ini"
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_text(
        "[handoff]\n"
        f"previous_install_dir = {install_dir}\n"
        f"previous_data_dir = {legacy_data}\n"
        f"preserved_data_dir = {legacy_data}\n"
        "from_version = 0.7.2\n",
        encoding="utf-8",
    )


def _handoff_text(install_dir: Path, legacy_data: Path, from_version: str = "0.7.9") -> str:
    return (
        "[handoff]\n"
        f"previous_install_dir={install_dir}\n"
        f"previous_data_dir={legacy_data}\n"
        f"preserved_data_dir={legacy_data}\n"
        f"from_version={from_version}\n"
    )


def _encode_handoff(text: str, encoding_name: str) -> bytes:
    if encoding_name == "utf16le-bom":
        return b"\xff\xfe" + text.encode("utf-16le")
    if encoding_name == "utf16be-bom":
        return b"\xfe\xff" + text.encode("utf-16be")
    if encoding_name == "utf8":
        return text.encode("utf-8")
    if encoding_name == "utf8-bom":
        return text.encode("utf-8-sig")
    if encoding_name == "mbcs":
        if os.name != "nt":
            pytest.skip("mbcs is Windows-only")
        try:
            return text.encode("mbcs")
        except UnicodeEncodeError:
            pytest.skip("current Windows ANSI code page cannot encode the Chinese path")
    raise AssertionError(f"unknown handoff encoding: {encoding_name}")


@pytest.mark.parametrize(
    "encoding_name", ["utf16le-bom", "utf16be-bom", "utf8", "utf8-bom", "mbcs"]
)
def test_handoff_reader_and_rewrite_support_legacy_encodings_on_chinese_paths(
    tmp_path: Path, encoding_name: str
) -> None:
    legacy_root = tmp_path / "ai智能体" / "OpenVTS-Live"
    legacy_data = legacy_root / "data"
    legacy_data.mkdir(parents=True)
    install_root = tmp_path / "ai智能体" / "NakaLive"
    data_dir = install_root / "data"
    handoff = data_dir / "runtime" / "installer_handoff.ini"
    handoff.parent.mkdir(parents=True)
    payload = _encode_handoff(_handoff_text(legacy_root, legacy_data), encoding_name)
    handoff.write_bytes(payload)
    paths = storage_policy.resolve_storage_paths(data_dir, app_root=install_root)
    assert storage_migration._read_installer_handoff(paths) == [
        {
            "previous_install_dir": str(legacy_root),
            "previous_data_dir": str(legacy_data),
            "preserved_data_dir": str(legacy_data),
            "from_version": "0.7.9",
        }
    ]
    storage_migration._rewrite_handoff_after_consumption(
        paths,
        {"install_dir": str(legacy_root), "data_dir": str(legacy_data)},
    )
    assert not handoff.exists()


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe" + "[handoff]\n".encode("utf-16le") + b"A",
        b"\xff\xfe",
        b"\xfe\xff" + "[handoff]\n".encode("utf-16be") + b"A",
        b"\xff\xfe\x00\xd8",
    ],
    ids=["utf16le-truncated-tail", "utf16le-bom-only", "utf16be-truncated-tail", "lone-surrogate"],
)
def test_corrupt_utf16_handoff_is_safely_ignored_without_blocking_cleanup(
    tmp_path: Path, payload: bytes
) -> None:
    legacy_root = tmp_path / "legacy" / "OpenVTS-Live"
    legacy_data = legacy_root / "data"
    legacy_data.mkdir(parents=True)
    install_root = tmp_path / "NakaLive"
    data_dir = install_root / "data"
    handoff = data_dir / "runtime" / "installer_handoff.ini"
    handoff.parent.mkdir(parents=True)
    handoff.write_bytes(payload)
    paths = storage_policy.resolve_storage_paths(data_dir, app_root=install_root)

    assert storage_migration._read_installer_handoff(paths) == []
    storage_migration._rewrite_handoff_after_consumption(
        paths,
        {"install_dir": str(legacy_root), "data_dir": str(legacy_data)},
    )
    assert handoff.read_bytes() == payload


@pytest.mark.parametrize("encoding_name", ["utf16le-bom", "utf8", "mbcs"])
def test_handoff_rewrite_removes_only_consumed_section_and_writes_utf8(
    tmp_path: Path, encoding_name: str
) -> None:
    consumed_root = tmp_path / "ai智能体" / "OpenVTS-Live"
    kept_root = tmp_path / "备用目录" / "OpenVTS-Live"
    consumed_data = consumed_root / "data"
    kept_data = kept_root / "data"
    consumed_data.mkdir(parents=True)
    kept_data.mkdir(parents=True)
    install_root = tmp_path / "ai智能体" / "NakaLive"
    data_dir = install_root / "data"
    handoff = data_dir / "runtime" / "installer_handoff.ini"
    handoff.parent.mkdir(parents=True)
    text = (
        _handoff_text(consumed_root, consumed_data)
        + "\n[handoff_kept]\n"
        + f"previous_install_dir={kept_root}\n"
        + f"previous_data_dir={kept_data}\n"
        + f"preserved_data_dir={kept_data}\n"
        + "from_version=0.7.8\n"
    )
    handoff.write_bytes(_encode_handoff(text, encoding_name))
    paths = storage_policy.resolve_storage_paths(data_dir, app_root=install_root)
    storage_migration._rewrite_handoff_after_consumption(
        paths,
        {"install_dir": str(consumed_root), "data_dir": str(consumed_data)},
    )
    assert handoff.is_file()
    rewritten = handoff.read_bytes()
    assert not rewritten.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf"))
    decoded = rewritten.decode("utf-8")
    assert str(kept_data) in decoded
    assert str(consumed_data) not in decoded
    assert storage_migration._read_installer_handoff(paths) == [
        {
            "previous_install_dir": str(kept_root),
            "previous_data_dir": str(kept_data),
            "preserved_data_dir": str(kept_data),
            "from_version": "0.7.8",
        }
    ]


def test_trusted_handoff_migrates_old_c_install_into_fresh_d_data(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert not report["blockers"] and not report["blocked"]
    loaded = yaml.safe_load((data_d / "config.yaml").read_text(encoding="utf-8"))
    assert loaded["llm"]["api_key"] == "sk-old-secret"
    assert loaded["active_preset_id"] == "old-preset"
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_d / "tts_runtime"
    assert Path(loaded["audio"]["stt_models_dir"]) == data_d / "models" / "stt"
    assert Path(loaded["vts"]["token_path"]) == data_d / "vts.token"
    assert Path(loaded["data_dir"]) == data_d
    assert (data_d / "presets.json").read_text(encoding="utf-8") == '[{"id": "old-preset"}]'
    assert (data_d / "personas" / "p1.json").is_file()
    assert (data_d / "voices" / "user-voice.wav").read_bytes() == b"user-voice"
    assert (data_d / "vts.token").read_text(encoding="utf-8") == "old-vts-token"
    assert (data_d / "vts_models" / "model.json").is_file()
    assert (data_d / "voice-audition-1227" / "recording.wav").read_bytes() == b"do-not-touch"
    assert (data_d / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    assert (data_d / "models" / "stt" / "model.int8.onnx").is_file()
    # Old install/user data are retained intact.
    assert (legacy["data"] / "config.yaml").is_file()
    assert legacy["audition"].joinpath("recording.wav").is_file()
    # Subsequent runs are idempotent and produce no blockers.
    again = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert again["status"] in {"ok", "noop"}
    assert not again["blockers"]


def test_trusted_handoff_migrates_only_ui_prefs_and_preserves_conflicts(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    old_runtime = legacy["data"] / "runtime"
    old_runtime.mkdir(parents=True, exist_ok=True)
    old_prefs = '{"preflight_dismissed": true, "theme": "dark"}\n'
    (old_runtime / "ui_prefs.json").write_text(old_prefs, encoding="utf-8")
    (old_runtime / "instance.lock").write_text("locked", encoding="utf-8")
    (old_runtime / "startup.log").write_text("old log", encoding="utf-8")

    # Case 1: fresh destination imports ui_prefs.json only, skips other runtime files.
    install_d = tmp_path / "D_install_prefs"
    data_d = install_d / "data"
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    dest_prefs = data_d / "runtime" / "ui_prefs.json"
    assert dest_prefs.is_file()
    assert dest_prefs.read_text(encoding="utf-8") == old_prefs
    assert not (data_d / "runtime" / "instance.lock").exists()
    assert not (data_d / "runtime" / "startup.log").exists()
    # Legacy originals are preserved.
    assert (old_runtime / "ui_prefs.json").read_text(encoding="utf-8") == old_prefs

    # Case 2: identical content already present does not conflict.
    same_report = storage_migration._copy_user_data_staged(
        legacy["data"],
        data_d,
        storage_migration.resolve_storage_paths(data_d, app_root=install_d),
    )
    assert not same_report["conflicts"]
    assert same_report["verified_existing"] >= 1

    # Case 3: different destination prefs keep both source and destination intact.
    conflict_install = tmp_path / "D_install_conflict"
    conflict_data = conflict_install / "data"
    conflict_prefs = conflict_data / "runtime" / "ui_prefs.json"
    conflict_prefs.parent.mkdir(parents=True, exist_ok=True)
    new_prefs = '{"preflight_dismissed": false, "theme": "light"}\n'
    conflict_prefs.write_text(new_prefs, encoding="utf-8")
    conflict_result = storage_migration._copy_user_data_staged(
        legacy["data"],
        conflict_data,
        storage_migration.resolve_storage_paths(conflict_data, app_root=conflict_install),
    )
    assert "runtime/ui_prefs.json" in conflict_result["conflicts"]
    assert conflict_prefs.read_text(encoding="utf-8") == new_prefs
    assert (old_runtime / "ui_prefs.json").read_text(encoding="utf-8") == old_prefs
    assert not (conflict_data / "runtime" / "instance.lock").exists()
    assert not (conflict_data / "runtime" / "startup.log").exists()


def test_registry_discovered_preserved_data_reinstall_copies_without_old_exe(
    tmp_path: Path,
) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    # Simulate data-preserving uninstall: program files are gone, only data remains.
    (legacy["root"] / "OpenVTS-Live.exe").unlink()
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    registry = [
        {
            "source": "registry_preserved",
            "install_dir": str(legacy["root"]),
            "data_dir": str(legacy["data"]),
        }
    ]
    report = storage_migration.migrate_storage(
        data_d,
        app_root=install_d,
        cleanup_stale_temp=False,
        registry_candidates=registry,
    )
    assert report["status"] == "ok", report
    assert not report["blockers"]
    assert (data_d / "voices" / "user-voice.wav").read_bytes() == b"user-voice"
    assert (data_d / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth").is_file()
    loaded = yaml.safe_load((data_d / "config.yaml").read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_d / "tts_runtime"
    assert not legacy["tts"].exists()
    assert legacy["audition"].joinpath("recording.wav").read_bytes() == b"do-not-touch"
    assert legacy["data"].joinpath("voices", "user-voice.wav").read_bytes() == b"user-voice"
    assert report["reclaim"]["freed_bytes"] > 0



def test_shared_shape_and_ready_marker_never_authorize_deleting_source(tmp_path: Path) -> None:
    shared = tmp_path / "SharedModels" / "data" / "tts_runtime"
    (shared / "checkpoints").mkdir(parents=True)
    (shared / "checkpoints" / "shared.pt").write_bytes(b"shared-weights")
    (shared / ".voicelab_ready.json").write_text('{"ready": true}', encoding="utf-8")
    install_a = tmp_path / "D_install_a"
    install_b = tmp_path / "D_install_b"
    _write_config(
        install_a / "data",
        tts=str(shared),
        stt=str(install_a / "data" / "models" / "stt"),
    )
    _write_config(
        install_b / "data",
        tts=str(shared),
        stt=str(install_b / "data" / "models" / "stt"),
    )
    report = storage_migration.migrate_storage(
        install_a / "data", app_root=install_a, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    # The second installation still points to the shared source, which is intact.
    assert (shared / "checkpoints" / "shared.pt").read_bytes() == b"shared-weights"
    assert (shared / ".voicelab_ready.json").is_file()
    copied = install_a / "data" / "tts_runtime" / "checkpoints" / "shared.pt"
    assert copied.read_bytes() == b"shared-weights"
    # No recursive cleanup happened on either old or new root.
    assert report["summary"]["freed_bytes"] == 0



def test_failed_migration_blocks_startup_install_commands_and_explains_target(
    tmp_path: Path, launcher_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _make_legacy_install(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_bytes(b"keep")
    link = legacy["tts"] / "checkpoints" / "bad_link"
    if not _make_junction(link, outside):
        pytest.skip("cannot create symlink/junction on this host")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    before = config.read_text(encoding="utf-8")
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    assert report["blocked"] is True and report["blockers"]
    assert str(legacy["tts"]) in report["blocker_message"]
    assert "旧版资源迁移未完成" in report["blocker_message"]
    assert config.read_text(encoding="utf-8") == before
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert (outside / "keep.txt").read_bytes() == b"keep"

    # CLI status check reports blocked without writing/creating anything.
    rc = launcher_module.main(["--migration-blocker", "--data-dir", str(data_d)])
    assert rc == 1
    # download-models must be refused before touching the downloader.
    real_loader = launcher_module._load_storage_module
    called: list[str] = []

    def fake_loader(name: str) -> Any:
        if name == "model_downloader":
            called.append(name)
            return object()
        return real_loader(name)

    monkeypatch.setattr(launcher_module, "_load_storage_module", fake_loader)
    rc = launcher_module.main(["--download-models", "--data-dir", str(data_d)])
    assert rc == 1
    assert called == []
    assert config.read_text(encoding="utf-8") == before

    # Desktop startup raises a clear blocking error instead of running with C paths.
    from openvts_live.storage.storage_migration import StorageMigrationIncomplete
    from openvts_live.ui.window import launch_desktop_app

    with pytest.raises(StorageMigrationIncomplete) as excinfo:
        launch_desktop_app(data_dir=data_d)
    assert "旧版资源迁移未完成" in str(excinfo.value)
    assert str(legacy["tts"]) in str(excinfo.value)


def test_storage_operation_lock_mutual_exclusion_for_cleanup_and_downloaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "D_install" / "data"
    paths = storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    (data_dir / "temp" / "active.tmp").write_bytes(b"active-temp")
    (paths.pip_cache_dir / "active.whl").write_bytes(b"active-cache")
    token = storage_policy.acquire_operation_lock(data_dir, "voice_install")
    try:
        with pytest.raises(storage_policy.StorageBusyError, match="正在进行"):
            storage_policy.cleanup_storage(data_dir, app_root=tmp_path / "D_install")
        busy_report = storage_policy.cleanup_storage(
            data_dir, app_root=tmp_path / "D_install", busy_ok=True
        )
        assert busy_report["status"] == "busy" and busy_report["freed_bytes"] == 0
        assert (data_dir / "temp" / "active.tmp").is_file()
        assert (paths.pip_cache_dir / "active.whl").is_file()
        report = model_downloader.download_missing_voice_models(
            tts_dir=data_dir / "tts_runtime",
            stt_dir=data_dir / "models" / "stt",
            only="stt",
            mirror_mode="global",
            probe_fn=lambda _url: None,
            timeout_seconds=1.0,
        )
        assert report["success"] is False
        assert "正在进行" in report["message_zh"]
        with pytest.raises(updater.UpdateError, match="正在进行"):
            updater.download_update(
                {
                    "name": "OpenVTS-Live-Setup-0.9.0.exe",
                    "url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.9.0/Setup.exe",
                    "sha256": "a" * 64,
                    "size": 100,
                },
                data_dir / "runtime" / "updates",
            )
    finally:
        storage_policy.release_operation_lock(data_dir, token)
    cleaned = storage_policy.cleanup_storage(data_dir, app_root=tmp_path / "D_install")
    assert cleaned["freed_bytes"] >= len(b"active-temp") + len(b"active-cache")
    assert not (data_dir / "temp" / "active.tmp").exists()


def test_ancestor_junction_rejected_for_storage_layout_and_scripts(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "C_target"
    outside.mkdir()
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    data_dir.mkdir(parents=True)
    cache_junction = data_dir / "cache"
    if not _make_junction(cache_junction, outside):
        pytest.skip("cannot create symlink/junction on this host")
    with pytest.raises(storage_policy.StorageUnavailableError, match="符号链接或目录联接点"):
        storage_policy.ensure_storage_layout(data_dir, app_root=install_d)
    with pytest.raises(storage_policy.StorageUnavailableError, match="符号链接或目录联接点"):
        storage_policy.ensure_writable(cache_junction / "pip", purpose="测试")
    assert not (outside / "pip").exists()
    launcher = _load_module("openvts_ancestor_launcher_test", LAUNCHER_PATH)
    with pytest.raises(launcher.LaunchError, match="符号链接或目录联接点"):
        launcher.apply_storage_environment(data_dir, purpose="测试")
    assert not (outside / "pip").exists()
    assert not (outside / "temp").exists()


def test_archive_extraction_and_download_space_prechecks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"A" * 200_000
    archive_path = tmp_path / "sample.tar.bz2"
    member_path = tmp_path / "payload.bin"
    member_path.write_bytes(payload)
    with tarfile.open(archive_path, "w:bz2") as archive:
        archive.add(member_path, arcname="model.int8.onnx")
    archive_bytes = archive_path.read_bytes()
    bundle = dataclasses.replace(
        model_downloader.SENSEVOICE_BUNDLE,
        archive=True,
        archive_size=len(archive_bytes),
        sha256=_sha(archive_bytes),
        github_filename="sample.tar.bz2",
    )
    target_dir = tmp_path / "D_install" / "data" / "models" / "stt"
    downloads_dir = target_dir / ".downloads"
    downloads_dir.mkdir(parents=True)

    monkeypatch.setattr(
        model_downloader,
        "_download_with_retry",
        lambda _client, _url, dest, **_kwargs: Path(dest).write_bytes(archive_bytes),
    )
    monkeypatch.setattr(storage_policy, "available_bytes", lambda _path: 1024)
    with pytest.raises(model_downloader.ModelDownloadError) as excinfo:
        model_downloader._install_from_archive(
            bundle,
            target_dir,
            downloads_dir,
            "https://example.test/sample.tar.bz2",
            client=object(),  # type: ignore[arg-type]
            cancel_event=None,
            progress_callback=None,
            max_workers=1,
        )
    message = str(excinfo.value)
    assert "磁盘空间不足" in message and "目标位置" in message
    assert "需要" in message and "可用" in message
    assert not list(downloads_dir.glob("staging-*"))
    assert not (downloads_dir / "sample.tar.bz2").exists()
    assert not (target_dir / "model.int8.onnx").exists()

    # Bundle-level precheck accounts for archive + extraction factor.
    monkeypatch.setattr(storage_policy, "available_bytes", lambda _path: len(archive_bytes) * 2)
    with pytest.raises(model_downloader.ModelDownloadError) as excinfo2:
        model_downloader._install_bundle(
            bundle,
            target_dir,
            mirror_mode="global",
            cancel_event=None,
            progress_callback=None,
            client=object(),  # type: ignore[arg-type]
            probe_fn=lambda _url: None,
            max_workers=1,
        )
    assert "磁盘空间不足" in str(excinfo2.value)


def test_ui_storage_worker_failure_restores_buttons_and_queues_operations(
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import (
        SettingsDialog,
        drain_active_settings_workers,
    )

    app = QApplication.instance() or QApplication([])
    data_dir = tmp_path / "D_install" / "data"
    storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    repo = AssetRepository(base_dir=data_dir)
    dlg = SettingsDialog(repo)
    original = dlg._build_storage_overview
    calls: list[int] = []
    remaining_failures = {"count": 1}

    def flaky_overview() -> dict[str, Any]:
        calls.append(1)
        if remaining_failures["count"] > 0:
            remaining_failures["count"] -= 1
            raise RuntimeError("模拟存储失败")
        return original()

    dlg._build_storage_overview = flaky_overview  # type: ignore[method-assign]
    dlg._on_refresh_storage()
    _wait_until(app, lambda: dlg.storage_refresh_btn.isEnabled())
    assert "模拟存储失败" in dlg.storage_migration_label.text()
    assert "模拟存储失败" in dlg.storage_cleanup_label.text()

    calls.clear()
    dlg._on_refresh_storage()
    dlg._on_refresh_storage()
    _wait_until(app, lambda: dlg.storage_refresh_btn.isEnabled())
    assert len(calls) == 2

    class _FakeRunningWorker:
        def isRunning(self) -> bool:
            return True

    dlg._voicelab_worker = _FakeRunningWorker()  # type: ignore[assignment]
    dlg._on_cleanup_storage()
    assert "语音组件正在安装" in dlg.storage_cleanup_label.text()
    assert dlg.storage_cleanup_btn.isEnabled()
    dlg._voicelab_worker = None
    dlg.close()
    dlg.deleteLater()
    drain_active_settings_workers(wait_ms=1500)
    app.processEvents()


def test_ui_storage_migration_refreshes_config_signal_and_engine_rebuild(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import (
        SettingsDialog,
        drain_active_settings_workers,
    )
    from openvts_live.ui.window import OpenVTSMainWindow

    app = QApplication.instance() or QApplication([])
    legacy = _make_legacy_install(tmp_path)
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    _write_config(data_dir, tts=str(legacy["tts"]), stt=str(data_dir / "models" / "stt"))
    repo = AssetRepository(base_dir=data_dir)
    dlg = SettingsDialog(repo, initial_config=repo.load_config())
    emitted: list[Any] = []
    dlg.storage_migrated.connect(emitted.append)
    dlg._on_migrate_storage()
    _wait_until(app, lambda: dlg.storage_migrate_btn.isEnabled())
    assert emitted, "migration did not emit storage_migrated"
    assert Path(dlg._config.audio.tts_runtime_dir) == data_dir / "tts_runtime"
    assert "语音引擎" in dlg.storage_migration_label.text()

    handled: list[Any] = []

    class _FakeWindow:
        def __init__(self) -> None:
            self.repo = repo

        def _on_settings_saved(self, cfg: Any) -> None:
            handled.append(cfg)

        def _refresh_voice_readiness_ui(self) -> None:
            handled.append("refresh")

    fake_window = _FakeWindow()
    OpenVTSMainWindow._on_storage_migrated(fake_window, emitted[0])
    assert handled and handled[0] != "refresh"
    assert Path(handled[0].audio.tts_runtime_dir) == data_dir / "tts_runtime"
    assert "refresh" in handled
    dlg.close()
    dlg.deleteLater()
    drain_active_settings_workers(wait_ms=1500)
    app.processEvents()


def test_powershell_helper_rejects_junction_and_respects_operation_lock(
    tmp_path: Path,
) -> None:
    ps_exe = _find_powershell()
    assert ps_exe is not None
    outside = tmp_path / "C_target"
    outside.mkdir()
    data_dir = tmp_path / "D_install" / "data"
    (data_dir / "cache").mkdir(parents=True)
    junction = data_dir / "cache"
    # Replace the real directory with a junction to the outside root.
    junction.rmdir()
    if not _make_junction(junction, outside):
        pytest.skip("cannot create symlink/junction on this host")
    lock_root = tmp_path / "lock_data"
    storage_policy.ensure_storage_layout(lock_root)
    token = storage_policy.acquire_operation_lock(lock_root, "voice_install")
    try:
        common = (ROOT / "scripts" / "storage_common.ps1").resolve()
        script = tmp_path / "check_ps_junction_lock.ps1"
        common_lit = str(common).replace("'", "''")
        data_lit = str(data_dir).replace("'", "''")
        lock_lit = str(lock_root).replace("'", "''")
        lines = [
            "$ErrorActionPreference = 'Stop'",
            PS_UTF8_PREAMBLE,
            f". '{common_lit}'",
            "$badJunction = ''",
            "try {",
            f"  Assert-OpenVtsNoReparseAncestors -Path '{data_lit}\\cache\\pip' "
            "-Purpose '测试' | Out-Null",
            "} catch { $badJunction = $_.Exception.Message }",
            "$badLock = ''",
            "try {",
            f"  Enter-OpenVtsStorageOperation -DataRoot '{lock_lit}' "
            "-Kind 'voice_install' | Out-Null",
            "} catch { $badLock = $_.Exception.Message }",
            "$result = [ordered]@{ badJunction = $badJunction; badLock = $badLock }",
            "Write-Output ($result | ConvertTo-Json -Compress)",
        ]
        script.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        result = subprocess.run(
            [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert "符号链接或目录联接点" in payload["badJunction"]
        assert "正在进行" in payload["badLock"]
        assert not (outside / "pip").exists()
    finally:
        storage_policy.release_operation_lock(lock_root, token)


def test_csharp_and_installer_repair_contracts_compile_isolated(tmp_path: Path) -> None:
    cs_text = LCS_PATH.read_text(encoding="utf-8")
    for token in (
        "CheckReparseAncestors",
        "CheckMigrationAllowed",
        "OPENVTS_INHERITED_HF_ROOTS",
        "--migration-blocker",
        "StoragePolicy.CheckMigrationAllowed(layout, mirrorMode, out storageError)",
    ):
        assert token in cs_text, token
    nsi_path = ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"
    nsi_text = nsi_path.read_text(encoding="utf-8")
    for token in (
        "installer_handoff.ini",
        'WriteRegStr HKCU "Software\\OpenVTS-Live" "PreservedDataDir"',
        "WriteRegStr HKCU \"Software\\OpenVTS-Live\" \"PreviousInstallDir\"",
        "preserved_data_dir",
        "previous_install_dir",
    ):
        assert token in nsi_text, token
    assert 'EnableWindow $mui.DirectoryPage.Directory 0' not in nsi_text
    assert 'EnableWindow $mui.DirectoryPage.BrowseButton 0' not in nsi_text
    assert 'StrCpy $INSTDIR "$ExistingInstDir"' not in nsi_text
    assert "可选择的新的安装目录" not in nsi_text
    assert "新的安装目录" in nsi_text
    builder = _load_module(
        "openvts_storage_repair_builder_tests", ROOT / "scripts" / "build_windows_release.py"
    )
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("makensis not installed; NSIS source contract verified")
    src = tmp_path / "OpenVTS-Live"
    (src / "runtime" / "app").mkdir(parents=True)
    (src / "skills" / "openvts-live").mkdir(parents=True)
    (src / "data").mkdir(parents=True)
    (src / "NakaLive.exe").write_bytes(b"MZ" + b"\x00" * 512)
    (src / "runtime" / "app" / "launch_app.py").write_text("print(1)\n", encoding="utf-8")
    (src / "runtime" / "app" / "bootstrap_portable.ps1").write_text("# stub\n", encoding="utf-8")
    (src / "runtime" / "app" / "storage_common.ps1").write_text("# stub\n", encoding="utf-8")
    (src / "skills" / "openvts-live" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    icon = builder.generate_icon(tmp_path / "openvts-live.ico")
    info = builder.compile_installer(
        makensis_path=makensis,
        release_dir=src,
        output_dir=out_dir,
        icon_path=icon,
        license_path=ROOT / "LICENSE",
        version="0.1.0",
        lite=True,
    )
    installer = Path(info["path"])
    assert installer.is_file() and installer.stat().st_size > 10000


def test_voice_install_worker_blocks_unsafe_migration_and_respects_lock(
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    app = QApplication.instance() or QApplication([])
    legacy = _make_legacy_install(tmp_path)
    outside = tmp_path / "outside_worker"
    outside.mkdir()
    link = legacy["tts"] / "checkpoints" / "bad_link"
    if not _make_junction(link, outside):
        pytest.skip("cannot create symlink/junction on this host")
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    _write_config(data_dir, tts=str(legacy["tts"]), stt=str(data_dir / "models" / "stt"))
    storage_migration.migrate_storage(data_dir, app_root=install_d, cleanup_stale_temp=False)

    blocked_reports: list[dict[str, Any]] = []
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(data_dir / "tts_runtime"),
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        script_resolver=lambda _tier: tmp_path / "must_not_run.ps1",
    )
    worker.completed.connect(blocked_reports.append)
    worker.run()
    app.processEvents()
    assert blocked_reports and not blocked_reports[0]["success"]
    assert "旧版资源迁移未完成" in blocked_reports[0]["message_zh"]

    # With a clean config, an active storage operation lock refuses the installer.
    good_root = tmp_path / "D_good"
    good_data = good_root / "data"
    _write_config(
        good_data,
        tts=str(good_data / "tts_runtime"),
        stt=str(good_data / "models" / "stt"),
    )
    token = storage_policy.acquire_operation_lock(good_data, "model_download")
    try:
        locked_reports: list[dict[str, Any]] = []
        locked_worker = VoiceEngineInstallWorker(
            runtime_dir=str(good_data / "tts_runtime"),
            python_exe=sys.executable,
            cancel_event=threading.Event(),
            tier="low",
            data_root=str(good_data),
            script_resolver=lambda _tier: tmp_path / "must_not_run_lock.ps1",
        )
        locked_worker.completed.connect(locked_reports.append)
        locked_worker.run()
        app.processEvents()
        assert locked_reports and not locked_reports[0]["success"]
        assert "正在进行" in locked_reports[0]["message_zh"]
        assert not (tmp_path / "must_not_run_lock.ps1").exists()
    finally:
        storage_policy.release_operation_lock(good_data, token)


def test_launcher_ensure_data_layout_adopts_trusted_old_config_before_init(
    tmp_path: Path, launcher_module: ModuleType
) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy, api_key="sk-adopted-key")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    info = launcher_module.ensure_data_layout(data_d)
    assert info["config_path"] == str(data_d / "config.yaml")
    loaded = yaml.safe_load((data_d / "config.yaml").read_text(encoding="utf-8"))
    assert loaded["llm"]["api_key"] == "sk-adopted-key"
    assert loaded["active_preset_id"] == "old-preset"


def test_window_settings_saved_switches_active_engine_to_migrated_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.models.config import AppConfig
    from openvts_live.storage import hardware as hardware_mod
    from openvts_live.ui.window import OpenVTSMainWindow

    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    old_cfg = AppConfig()
    old_cfg.audio.tts_runtime_dir = str(tmp_path / "C_old" / "data" / "tts_runtime")
    new_cfg = old_cfg.model_copy(deep=True)
    new_cfg.audio.tts_runtime_dir = str(data_d / "tts_runtime")
    monkeypatch.setattr(hardware_mod, "probe_hardware", lambda: {"name": "test"})
    monkeypatch.setattr(
        hardware_mod,
        "resolve_allowed_tts_tier",
        lambda tier, hardware_report=None: (tier, False, ""),
    )
    rebuilt: list[Any] = []

    class _FakeService:
        _player = None

        def set_tts_tier(self, _tier: str) -> None:
            return None

    class _FakeHome:
        running_view = None
        _orchestrator = None

        def on_config_updated(self, _cfg: Any) -> None:
            return None

        def refresh_voice_pack_state(self, **_kwargs: Any) -> None:
            return None

    class _FakeWindow:
        def __init__(self) -> None:
            self.vts_controller = None
            self.tts_service = _FakeService()
            self._tts_models_dir = old_cfg.audio.tts_runtime_dir
            self._tts_engine_signature = OpenVTSMainWindow._build_tts_engine_signature(
                old_cfg.audio
            )
            self.home_page = _FakeHome()

        def _rebuild_tts_engine_for_config(self, audio_cfg: Any, **kwargs: Any) -> None:
            del kwargs
            rebuilt.append(audio_cfg)

        def _sync_main_tier_combos(self, _tier: str) -> None:
            return None

        def _reload_tts_engine(self) -> None:
            rebuilt.append("reload")

    fake_window = _FakeWindow()
    OpenVTSMainWindow._on_settings_saved(fake_window, new_cfg)
    assert rebuilt and rebuilt[0] != "reload"
    assert Path(rebuilt[0].tts_runtime_dir) == data_d / "tts_runtime"
    assert fake_window._tts_models_dir == str(data_d / "tts_runtime")


# ---------------------------------------------------------------------------
# Second repair round: automatic reclaim, linked HF snapshots, lock tokens
# ---------------------------------------------------------------------------


def _make_program_install(
    root: Path, *, version: str = "0.7.2", with_file_manifest: bool = False
) -> None:
    (root / "runtime" / "app").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "openvts-live").mkdir(parents=True, exist_ok=True)
    (root / "OpenVTS-Live.exe").write_bytes(b"MZ" + b"\x00" * 2048)
    (root / "runtime" / "app" / "launch_app.py").write_text("print(1)\n", encoding="utf-8")
    (root / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "OpenVTS-Live", "version": version, "layout": "packaged"}),
        encoding="utf-8",
    )
    (root / "runtime" / "python").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "python" / "python.exe").write_bytes(b"PY" * 4096)
    (root / "skills" / "openvts-live" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    if with_file_manifest:
        files: dict[str, dict[str, Any]] = {}
        for dirname in ("runtime", "skills"):
            for path in sorted((root / dirname).rglob("*")):
                if not path.is_file():
                    continue
                files[path.relative_to(root).as_posix()] = {
                    "size": path.stat().st_size,
                    "sha256": _sha(path.read_bytes()),
                }
        (root / "runtime" / "app" / "release_files.json").write_text(
            json.dumps({"files": files}, ensure_ascii=False),
            encoding="utf-8",
        )


def test_reclaim_releases_simulated_old_c_drive_usage_and_keeps_user_files(
    tmp_path: Path,
) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "old.whl").write_bytes(b"W" * 4096)
    (legacy["data"] / "temp").mkdir(exist_ok=True)
    (legacy["data"] / "temp" / "old.zip").write_bytes(b"T" * 2048)
    updates = legacy["data"] / "runtime" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    (updates / "old-setup.exe").write_bytes(b"S" * 1024)
    (legacy["root"] / "unknown-user-file.txt").write_text("keep", encoding="utf-8")
    shared_pip = tmp_path / "shared_pip_cache"
    shared_pip.mkdir()
    (shared_pip / "shared.whl").write_bytes(b"shared")
    old_before = _tree_bytes(legacy["root"])

    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert report["reclaim"]["freed_bytes"] >= 4096 + 2048 + 1024
    assert report["summary"]["freed_bytes"] == report["reclaim"]["freed_bytes"]
    # Verified duplicate models, app caches/temp and replaced old program files are released.
    assert not legacy["tts"].exists()
    assert not legacy["stt"].exists()
    assert not cache_dir.exists()
    assert not (legacy["data"] / "temp").exists()
    assert not (legacy["data"] / "runtime" / "updates").exists()
    assert not (legacy["root"] / "OpenVTS-Live.exe").exists()
    assert not (legacy["root"] / "runtime").exists()
    assert not (legacy["root"] / "skills").exists()
    # User assets and unknown data are never auto-deleted.
    assert legacy["audition"].joinpath("recording.wav").read_bytes() == b"do-not-touch"
    assert legacy["data"].joinpath("voices", "user-voice.wav").read_bytes() == b"user-voice"
    assert legacy["data"].joinpath("personas", "p1.json").is_file()
    assert legacy["data"].joinpath("config.yaml").is_file()
    assert legacy["data"].joinpath("vts.token").is_file()
    assert (legacy["root"] / "unknown-user-file.txt").read_text(encoding="utf-8") == "keep"
    assert (shared_pip / "shared.whl").read_bytes() == b"shared"
    old_after = _tree_bytes(legacy["root"])
    assert old_after < old_before
    # New D copy stays complete after the simulated old root disappears.
    shutil.rmtree(tmp_path / "C_old")
    migrated_checkpoint = data_d / "tts_runtime" / "checkpoints" / "converter" / "checkpoint.pth"
    assert migrated_checkpoint.read_bytes() == b"openvoice-weights"
    assert (data_d / "models" / "stt" / "model.int8.onnx").read_bytes() == b"sensevoice"
    assert (data_d / "voices" / "user-voice.wav").is_file()
    kept_reasons = [item["reason"] for item in report["reclaim"]["kept"]]
    assert any("用户数据" in reason for reason in kept_reasons)


def test_reclaim_requires_trusted_handoff_not_just_editable_config(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _make_program_install(legacy["root"], version="0.7.2")
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "old.whl").write_bytes(b"W" * 1024)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    # Deliberately no installer handoff and no registry candidate: only config.yaml
    # references the old path, which is not enough evidence to delete anything.
    _write_config(
        data_d,
        tts=str(legacy["tts"]),
        stt=str(legacy["stt"]),
    )
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert report["reclaim"]["freed_bytes"] == 0
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert (cache_dir / "old.whl").read_bytes() == b"W" * 1024
    assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
    assert (legacy["root"] / "runtime" / "app" / "launch_app.py").is_file()



def test_reclaim_fails_closed_for_active_process_shared_ref_or_failed_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _prepare(name: str) -> tuple[dict[str, Path], Path, Path]:
        legacy = _make_legacy_install(tmp_path / name)
        _write_full_old_config(legacy)
        install_d = tmp_path / name / "D_install"
        data_d = install_d / "data"
        _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
        return legacy, install_d, data_d

    # Active process under the old install blocks all automatic reclaim.
    legacy, install_d, data_d = _prepare("active")
    monkeypatch.setattr(
        storage_migration,
        "running_processes_under",
        lambda root: [str(Path(root) / "OpenVTS-Live.exe")],
    )
    active_report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert active_report["reclaim"]["freed_bytes"] == 0
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert legacy["stt"].joinpath("model.int8.onnx").is_file()
    monkeypatch.setattr(storage_migration, "running_processes_under", lambda root: [])

    # Another installation config referencing the old root blocks reclaim.
    legacy, install_d, data_d = _prepare("shared_ref")
    other_root = tmp_path / "shared_ref" / "OtherInstall"
    other_data = other_root / "data"
    other_data.mkdir(parents=True)
    _write_config(
        other_data,
        tts=str(legacy["tts"]),
        stt=str(other_data / "models" / "stt"),
    )
    other_registry = [
        {
            "source": "registry_previous",
            "install_dir": str(other_root),
            "data_dir": str(other_data),
        }
    ]
    shared_report = storage_migration.migrate_storage(
        data_d,
        app_root=install_d,
        cleanup_stale_temp=False,
        registry_candidates=other_registry,
    )
    assert shared_report["reclaim"]["freed_bytes"] == 0
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert any("其他安装配置" in item["reason"] for item in shared_report["reclaim"]["kept"])

    # Failed target verification keeps every old file (including cache/program).
    legacy, install_d, data_d = _prepare("verify_fail")
    monkeypatch.setattr(
        storage_migration,
        "_target_manifest_verified",
        lambda _dest, _manifest: (False, "模拟目标校验失败"),
    )
    failed_report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert failed_report["reclaim"]["freed_bytes"] == 0
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert any("模拟目标校验失败" in item["reason"] for item in failed_report["reclaim"]["kept"])


def test_reclaim_never_follows_cache_junction_into_shared_directory(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2")
    shared_pip = tmp_path / "shared_pip_store"
    shared_pip.mkdir()
    (shared_pip / "shared.whl").write_bytes(b"shared-pip-data")
    cache_root = legacy["data"] / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    if not _make_junction(cache_root / "pip", shared_pip):
        pytest.skip("cannot create directory junction on this host")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert (shared_pip / "shared.whl").read_bytes() == b"shared-pip-data"
    reasons = [str(item.get("reason", "")) for item in report["reclaim"]["kept"]]
    assert any("链接" in reason and "pip" in reason for reason in reasons)
    assert report["reclaim"]["freed_bytes"] > 0


def test_user_data_conflict_is_reported_and_never_overwritten(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_config(data_d, tts=str(data_d / "tts_runtime"), stt=str(data_d / "models" / "stt"))
    existing_persona = data_d / "personas" / "p1.json"
    existing_persona.parent.mkdir(parents=True, exist_ok=True)
    existing_persona.write_text('{"name": "新目录已有"}', encoding="utf-8")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    user_item = next(item for item in report["items"] if item.get("kind") == "user_data")
    assert user_item["status"] == "conflict"
    assert "personas/p1.json" in user_item["conflicts"]
    assert report["summary"]["conflicts"] >= 1
    assert "冲突" in report["message_zh"]
    assert existing_persona.read_text(encoding="utf-8") == '{"name": "新目录已有"}'
    legacy_persona = legacy["data"].joinpath("personas", "p1.json")
    assert legacy_persona.read_text(encoding="utf-8") == '{"name": "旧人设"}'
    # Non-conflicting user data is still imported; failed root reclaim stays conservative.
    assert (data_d / "voices" / "user-voice.wav").read_bytes() == b"user-voice"
    assert report["reclaim"]["freed_bytes"] == 0
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()


def test_user_data_skipped_link_is_reported_not_marked_migrated(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    outside = tmp_path / "outside_user_link"
    outside.mkdir()
    (outside / "secret.wav").write_bytes(b"outside-user-data")
    linked_dir = legacy["data"] / "voices" / "linked_voicepack"
    if not _make_junction(linked_dir, outside):
        pytest.skip("cannot create directory junction on this host")
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    user_item = next(item for item in report["items"] if item.get("kind") == "user_data")
    assert user_item["status"] == "skipped_reparse"
    assert any("linked_voicepack" in item for item in user_item["skipped_links"])
    assert report["summary"]["errors"] >= 1
    assert (data_d / "voices" / "user-voice.wav").read_bytes() == b"user-voice"
    assert not (data_d / "voices" / "linked_voicepack").exists()
    assert (outside / "secret.wav").read_bytes() == b"outside-user-data"
    assert report["reclaim"]["freed_bytes"] == 0
    old_checkpoint = legacy["tts"] / "checkpoints" / "converter" / "checkpoint.pth"
    assert old_checkpoint.is_file()


def test_old_tts_runtime_hf_file_symlink_is_materialized_and_offline(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    repo_dir = legacy["tts"] / "hf_cache" / "hub" / "models--org--demo"
    blob_bytes = b"hf-linked-model-bytes"
    blob_name = _sha(blob_bytes)
    blob = repo_dir / "blobs" / blob_name
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(blob_bytes)
    snapshot = repo_dir / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    relative_blob = os.path.relpath(blob, snapshot)
    if not _make_file_symlink(snapshot / "model.bin", Path(relative_blob)):
        pytest.skip("cannot create file symlink on this host")
    (snapshot / "config.json").write_text('{"ok": true}', encoding="utf-8")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    item = next(i for i in report["items"] if i["key"] == "tts_runtime_dir")
    assert item["materialized_links"] == 1
    target_file = (
        data_d
        / "tts_runtime"
        / "hf_cache"
        / "hub"
        / "models--org--demo"
        / "snapshots"
        / "rev1"
        / "model.bin"
    )
    assert target_file.is_file() and not target_file.is_symlink()
    assert target_file.read_bytes() == blob_bytes
    loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_d / "tts_runtime"
    # Config-only migration never auto-reclaims the old root.
    assert report["summary"]["freed_bytes"] == 0
    assert (snapshot / "model.bin").is_symlink()
    shutil.rmtree(tmp_path / "C_old")
    assert target_file.read_bytes() == blob_bytes


def test_hf_symlink_escape_or_directory_link_aborts_without_switch(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path / "escape")
    outside = tmp_path / "outside_hf_target"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"outside-secret")
    repo_dir = legacy["tts"] / "hf_cache" / "hub" / "models--org--demo"
    snapshot = repo_dir / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    if not _make_file_symlink(snapshot / "model.bin", outside / "secret.bin"):
        pytest.skip("cannot create file symlink on this host")
    install_d = tmp_path / "escape" / "D_install"
    data_d = install_d / "data"
    config = _write_config(data_d, tts=str(legacy["tts"]), stt=str(data_d / "models" / "stt"))
    before = config.read_text(encoding="utf-8")
    _make_program_install(legacy["root"], version="0.7.2")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "partial"
    assert report["blockers"]
    item = next(i for i in report["items"] if i["key"] == "tts_runtime_dir")
    assert item["status"] == "skipped_reparse"
    assert config.read_text(encoding="utf-8") == before
    assert (outside / "secret.bin").read_bytes() == b"outside-secret"
    # A reparse failure must block every reclaim path, including old program files.
    assert report["reclaim"]["freed_bytes"] == 0
    assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
    assert (legacy["root"] / "runtime" / "app" / "launch_app.py").is_file()
    old_checkpoint = legacy["tts"] / "checkpoints" / "converter" / "checkpoint.pth"
    assert old_checkpoint.is_file()
    copied_link = (
        data_d
        / "tts_runtime"
        / "hf_cache"
        / "hub"
        / "models--org--demo"
        / "snapshots"
        / "rev1"
        / "model.bin"
    )
    assert not copied_link.exists()

    legacy_dir = _make_legacy_install(tmp_path / "dirlink")
    repo2 = legacy_dir["tts"] / "hf_cache" / "hub" / "models--org--demo"
    (repo2 / "snapshots" / "rev1").mkdir(parents=True)
    if not _make_junction(repo2 / "snapshots" / "rev1" / "linked_dir", outside):
        pytest.skip("cannot create directory junction on this host")
    snapshot_rev = repo2 / "snapshots" / "rev1"
    (snapshot_rev / "ok.bin").write_bytes(b"ok")
    install2 = tmp_path / "dirlink" / "D_install"
    data2 = install2 / "data"
    config2 = _write_config(data2, tts=str(legacy_dir["tts"]), stt=str(data2 / "models" / "stt"))
    before2 = config2.read_text(encoding="utf-8")
    report2 = storage_migration.migrate_storage(
        data2, app_root=install2, cleanup_stale_temp=False
    )
    assert report2["status"] == "partial"
    assert config2.read_text(encoding="utf-8") == before2
    assert (outside / "secret.bin").read_bytes() == b"outside-secret"



def test_storage_report_is_strictly_read_only_zero_writes(
    tmp_path: Path, launcher_module: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "D_install" / "data"
    storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    _write_config(
        data_dir,
        tts=str(data_dir / "tts_runtime"),
        stt=str(data_dir / "models" / "stt"),
    )
    (data_dir / "temp" / "junk.tmp").write_bytes(b"junk")
    (data_dir / "cache" / "pip" / "x.whl").write_bytes(b"cache")
    (data_dir / "voices").mkdir(exist_ok=True)
    (data_dir / "voices" / "v.wav").write_bytes(b"voice")

    def _snapshot() -> dict[str, tuple[bool, int, int]]:
        return {
            str(item.relative_to(data_dir)): (
                item.is_dir(),
                item.stat().st_size,
                item.stat().st_mtime_ns,
            )
            for item in [data_dir, *data_dir.rglob("*")]
        }

    before = _snapshot()
    rc = launcher_module.main(["--storage-report", "--data-dir", str(data_dir)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["status"] == "ok" and payload["writable"] is True
    after = _snapshot()
    assert after == before
    missing = tmp_path / "never_created_data"
    rc = launcher_module.main(["--storage-report", "--data-dir", str(missing)])
    assert rc == 0
    assert not missing.exists()


def _spawn_sleeper() -> subprocess.Popen[Any]:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_operation_lock_live_pid_never_expires_and_independent_process_cannot_spoof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "D_install" / "data"
    paths = storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    sleeper = _spawn_sleeper()
    try:
        lock_path = paths.runtime_dir / "storage_operation.lock"
        lock_path.write_text(
            json.dumps(
                {
                    "pid": sleeper.pid,
                    "kind": "voice_install",
                    "info": "test",
                    "token": "secret-token",
                    "created_epoch": time.time() - 30000,
                }
            ),
            encoding="utf-8",
        )
        # A live PID keeps ownership even after the 6h stale threshold.
        with pytest.raises(storage_policy.StorageBusyError, match="正在进行"):
            storage_policy.acquire_operation_lock(data_dir, "cleanup")
        assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == "secret-token"

        # An independent process (sibling, not descendant of the owner) cannot spoof
        # the token through the inherited-token environment variable.
        attacker_code = (
            "from openvts_live.storage.storage_policy import "
            "acquire_operation_lock, StorageBusyError\n"
            "import sys\n"
            "try:\n"
            f"    acquire_operation_lock(r'{str(data_dir)}', 'cleanup')\n"
            "    print('ACQUIRED')\n"
            "except StorageBusyError as exc:\n"
            "    print('BUSY:' + str(exc))\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        env["OPENVTS_OPERATION_LOCK_TOKEN"] = "secret-token"
        attacker = subprocess.run(
            [sys.executable, "-c", attacker_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )
        assert attacker.returncode == 0, attacker.stdout + attacker.stderr
        assert attacker.stdout.strip().startswith("BUSY:"), attacker.stdout
        assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == "secret-token"

        # PowerShell helper also refuses to steal a live PID's lock after timeout.
        ps_exe = _find_powershell()
        if ps_exe is not None:
            common = (ROOT / "scripts" / "storage_common.ps1").resolve()
            ps_script = tmp_path / "check_live_lock.ps1"
            root_lit = str(data_dir).replace("'", "''")
            lines = [
                "$ErrorActionPreference = 'Stop'",
                PS_UTF8_PREAMBLE,
                f". '{str(common).replace(chr(39), chr(39) * 2)}'",
                "$msg = ''",
                "try {",
                f"  $rootLit = '{root_lit}'",
                "  Enter-OpenVtsStorageOperation -DataRoot $rootLit -Kind 'cleanup' | Out-Null",
                "} catch { $msg = $_.Exception.Message }",
                "Write-Output $msg",
            ]
            ps_script.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
            ps_env = os.environ.copy()
            ps_env.pop("OPENVTS_OPERATION_LOCK_TOKEN", None)
            ps_result = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=ps_env,
                timeout=60,
            )
            assert ps_result.returncode == 0, ps_result.stdout + ps_result.stderr
            assert "正在进行" in ps_result.stdout
            assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == "secret-token"
            # Even with the stolen token in the environment, an unrelated PowerShell
            # process is not an ancestor of the lock owner and must be rejected.
            ps_env["OPENVTS_OPERATION_LOCK_TOKEN"] = "secret-token"
            spoof_result = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=ps_env,
                timeout=60,
            )
            assert spoof_result.returncode == 0, spoof_result.stdout + spoof_result.stderr
            assert "正在进行" in spoof_result.stdout
            assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == "secret-token"
    finally:
        sleeper.kill()
        sleeper.wait(timeout=10)

    # Once the owner is dead and stale, the lock can be recovered.
    lock_path.write_text(
        json.dumps(
            {
                "pid": sleeper.pid,
                "kind": "voice_install",
                "token": "secret-token",
                "created_epoch": time.time() - 30000,
            }
        ),
        encoding="utf-8",
    )
    token = storage_policy.acquire_operation_lock(data_dir, "cleanup")
    storage_policy.release_operation_lock(data_dir, token)
    assert not lock_path.exists()

    migration_lock = paths.runtime_dir / "storage_migration.lock"
    migration_lock.write_text(
        json.dumps({"pid": sleeper.pid, "created_epoch": time.time()}), encoding="utf-8"
    )
    acquired, _reason = storage_migration._acquire_lock(paths)
    assert acquired
    storage_migration._release_lock(paths)
    migration_lock.write_text("{broken", encoding="utf-8")
    acquired_bad, _reason = storage_migration._acquire_lock(paths)
    assert acquired_bad is False
    assert migration_lock.read_text(encoding="utf-8") == "{broken"
    migration_lock.unlink(missing_ok=True)

    # A controlled child of the lock owner may inherit the token; releasing in the
    # child must not remove the parent's lock.
    data2 = tmp_path / "D_install2" / "data"
    storage_policy.ensure_storage_layout(data2, app_root=tmp_path / "D_install2")
    parent_token = storage_policy.acquire_operation_lock(data2, "voice_install")
    child_code = (
        "from openvts_live.storage.storage_policy import "
        "acquire_operation_lock, release_operation_lock\n"
        f"token = acquire_operation_lock(r'{str(data2)}', 'cleanup')\n"
        "print(token)\n"
        f"release_operation_lock(r'{str(data2)}', token)\n"
    )
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(ROOT / "src")
    child_env["OPENVTS_OPERATION_LOCK_TOKEN"] = parent_token
    child = subprocess.run(
        [sys.executable, "-c", child_code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env,
        timeout=30,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stdout.strip() == parent_token
    assert storage_policy.operation_lock_path(data2).is_file()
    storage_policy.release_operation_lock(data2, parent_token)
    assert not storage_policy.operation_lock_path(data2).exists()


def test_operation_lock_confirmed_dead_recovers_immediately_unknown_not_stolen(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "D_install" / "data"
    paths = storage_policy.ensure_storage_layout(data_dir, app_root=tmp_path / "D_install")
    lock_path = paths.runtime_dir / "storage_operation.lock"
    sleeper = _spawn_sleeper()
    sleeper.kill()
    sleeper.wait(timeout=10)

    # Confirmed dead PID recovers immediately even with a fresh timestamp.
    lock_path.write_text(
        json.dumps(
            {
                "pid": sleeper.pid,
                "kind": "voice_install",
                "token": "dead-token",
                "created_epoch": time.time(),
            }
        ),
        encoding="utf-8",
    )
    token = storage_policy.acquire_operation_lock(data_dir, "cleanup")
    storage_policy.release_operation_lock(data_dir, token)
    assert not lock_path.exists()

    # Malformed/undecidable owners are never stolen, regardless of file age.
    for content in (
        "{not-json",
        json.dumps({"pid": 0, "kind": "cleanup", "created_epoch": time.time()}),
        json.dumps({"pid": -7, "kind": "cleanup", "created_epoch": time.time()}),
        json.dumps({"kind": "cleanup", "created_epoch": time.time()}),
    ):
        lock_path.write_text(content, encoding="utf-8")
        old = time.time() - 40000
        os.utime(lock_path, (old, old))
        with pytest.raises(storage_policy.StorageBusyError):
            storage_policy.acquire_operation_lock(data_dir, "cleanup")
        assert lock_path.read_text(encoding="utf-8") == content

    ps_exe = _find_powershell()
    if ps_exe is not None:
        common = (ROOT / "scripts" / "storage_common.ps1").resolve()
        ps_script = tmp_path / "ps_lock_probe.ps1"
        root_lit = str(data_dir).replace("'", "''")
        ps_script.write_text(
            "\n".join(
                [
                    "$ErrorActionPreference = 'Stop'",
                    PS_UTF8_PREAMBLE,
                    f". '{str(common).replace(chr(39), chr(39) * 2)}'",
                    f"$rootLit = '{root_lit}'",
                    "try {",
                    "  Enter-OpenVtsStorageOperation -DataRoot $rootLit -Kind 'cleanup' | Out-Null",
                    "  Write-Output 'ACQUIRED'",
                    "} catch {",
                    "  Write-Output ('BUSY:' + $_.Exception.Message)",
                    "}",
                ]
            )
            + "\n",
            encoding="utf-8-sig",
        )
        env = os.environ.copy()
        env.pop("OPENVTS_OPERATION_LOCK_TOKEN", None)
        # Old malformed lock is undecidable, so PowerShell refuses it too.
        corrupt = '{broken'
        lock_path.write_text(corrupt, encoding="utf-8")
        old = time.time() - 40000
        os.utime(lock_path, (old, old))
        corrupt_ps = subprocess.run(
            [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
        assert corrupt_ps.returncode == 0, corrupt_ps.stdout + corrupt_ps.stderr
        assert "BUSY:" in corrupt_ps.stdout and "正在进行" in corrupt_ps.stdout
        assert lock_path.read_text(encoding="utf-8") == corrupt

        # Confirmed dead PID: PowerShell immediately recovers; the resulting lock is owned
        # by the exited probe process, which Python then also recovers immediately.
        lock_path.write_text(
            json.dumps(
                {
                    "pid": sleeper.pid,
                    "kind": "voice_install",
                    "token": "dead-token",
                    "created_epoch": time.time(),
                }
            ),
            encoding="utf-8",
        )
        dead_ps = subprocess.run(
            [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
        assert dead_ps.returncode == 0, dead_ps.stdout + dead_ps.stderr
        assert "ACQUIRED" in dead_ps.stdout, dead_ps.stdout
        assert lock_path.is_file()
        token = storage_policy.acquire_operation_lock(data_dir, "cleanup")
        storage_policy.release_operation_lock(data_dir, token)
        assert not lock_path.exists()


def test_real_worker_to_powershell_sandbox_nested_lock_and_final_cleanup(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    app = QApplication.instance() or QApplication([])
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    runtime_dir = data_dir / "tts_runtime"
    _write_config(
        data_dir,
        tts=str(runtime_dir),
        stt=str(data_dir / "models" / "stt"),
    )
    common = (ROOT / "scripts" / "storage_common.ps1").resolve()
    launcher = (ROOT / "scripts" / "launch_app.py").resolve()
    marker = tmp_path / "sandbox_worker_result.json"
    sandbox = tmp_path / "sandbox_voice_install.ps1"
    common_lit = str(common).replace("'", "''")
    launcher_lit = str(launcher).replace("'", "''")
    python_lit = str(sys.executable).replace("'", "''")
    marker_lit = str(marker).replace("'", "''")
    script_lines = [
        "param([string]$TargetDir='', [string]$PythonExe='', [string]$DeviceMode='', "
        "[string]$MirrorMode='auto', [string]$DataRoot='')",
        "$ErrorActionPreference = 'Stop'",
        PS_UTF8_PREAMBLE,
        f". '{common_lit}'",
        "$paths = Initialize-OpenVtsStorage -DataRoot $DataRoot -Purpose 'sandbox voice install'",
        "$nestedLock = ''",
        "try { $nestedLock = Enter-OpenVtsStorageOperation -DataRoot $DataRoot "
        "-Kind 'voice_install' } catch { throw $_ }",
        "$nestedOk = [string]::IsNullOrWhiteSpace($nestedLock)",
        "[IO.File]::WriteAllText((Join-Path $paths.TempDir 'junk.tmp'), 'junk')",
        "[IO.File]::WriteAllText((Join-Path $paths.PipCacheDir 'junk.whl'), 'cache')",
        f"& '{python_lit}' '{launcher_lit}' --cleanup-install-caches --data-dir $DataRoot *> $null",
        "$cleanupCode = $LASTEXITCODE",
        "$tok = [string]$env:OPENVTS_OPERATION_LOCK_TOKEN",
        "$result = [ordered]@{",
        "  nested = $nestedOk",
        "  cleanupCode = $cleanupCode",
        "  junkExists = Test-Path -LiteralPath (Join-Path $paths.TempDir 'junk.tmp')",
        "  cacheExists = Test-Path -LiteralPath (Join-Path $paths.PipCacheDir 'junk.whl')",
        "  tokenPresent = -not [string]::IsNullOrWhiteSpace($tok)",
        "}",
        f"[IO.File]::WriteAllText('{marker_lit}', ($result | ConvertTo-Json -Compress))",
        "if (-not $nestedOk -or $cleanupCode -ne 0) { exit 1 }",
        "exit 0",
    ]
    sandbox.write_text("\n".join(script_lines) + "\n", encoding="utf-8-sig")

    reports: list[dict[str, Any]] = []
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(runtime_dir),
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
        script_resolver=lambda _tier: sandbox,
    )
    worker._check_status = lambda: {  # type: ignore[method-assign]
        "ready": True,
        "deps_ready": True,
        "checkpoints_ready": True,
        "gpu_available": False,
        "target_dir": str(runtime_dir),
    }
    worker.completed.connect(reports.append)
    worker.start()
    worker.wait(60000)
    _wait_until(app, lambda: bool(reports), timeout=10.0)
    assert reports and reports[0]["success"] is True, reports
    assert marker.is_file(), "sandbox PowerShell script did not complete"
    sandbox_result = json.loads(marker.read_text(encoding="utf-8"))
    assert sandbox_result["nested"] is True
    assert sandbox_result["cleanupCode"] == 0
    assert sandbox_result["junkExists"] is False
    assert sandbox_result["cacheExists"] is False
    assert sandbox_result["tokenPresent"] is True
    assert not (data_dir / "temp" / "junk.tmp").exists()
    assert not (data_dir / "cache" / "pip" / "junk.whl").exists()
    assert not storage_policy.operation_lock_path(data_dir).exists()


def test_maintenance_lock_spans_dependency_install_and_final_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_module("openvts_maintain_lock_lifecycle", LAUNCHER_PATH)
    install_root = tmp_path / "D_install"
    data_dir = install_root / "data"
    portable = install_root / "runtime" / "python"
    portable.mkdir(parents=True)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "ROOT", install_root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", portable)
    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    observed: dict[str, bool] = {"lock_during_pip": False, "cleanup_blocked": False}

    def fake_pip(**_kwargs: Any) -> tuple[bool, str]:
        observed["lock_during_pip"] = storage_policy.operation_lock_path(data_dir).is_file()
        try:
            storage_policy.acquire_operation_lock(data_dir, "cleanup")
        except storage_policy.StorageBusyError:
            observed["cleanup_blocked"] = True
        (data_dir / "temp" / "maint.tmp").write_bytes(b"maint-temp")
        (data_dir / "cache" / "pip" / "maint.whl").write_bytes(b"maint-cache")
        return True, "ok"

    monkeypatch.setattr(launcher, "run_pip_install_with_fallback", fake_pip)
    rc = launcher.maintain_runtime(emit=lambda _m: None, data_dir=data_dir)
    assert rc == 0
    assert observed == {"lock_during_pip": True, "cleanup_blocked": True}
    assert not (data_dir / "temp" / "maint.tmp").exists()
    assert not (data_dir / "cache" / "pip" / "maint.whl").exists()
    assert not storage_policy.operation_lock_path(data_dir).exists()


def test_maintenance_lock_released_when_preflight_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_module("openvts_maintain_lock_preflight_fail", LAUNCHER_PATH)
    install_root = tmp_path / "D_install"
    data_dir = install_root / "data"
    portable = install_root / "runtime" / "python"
    portable.mkdir(parents=True)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "ROOT", install_root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", portable)
    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    messages: list[str] = []

    def fail_space(*_args: Any, **_kwargs: Any) -> None:
        raise launcher.LaunchError("磁盘空间不足，目标位置：D；需要：1 GB；可用：0 B")

    monkeypatch.setattr(launcher, "assert_storage_space", fail_space)
    rc = launcher.maintain_runtime(emit=messages.append, data_dir=data_dir)
    assert rc == 1
    assert any("磁盘空间不足" in message for message in messages)
    assert not storage_policy.operation_lock_path(data_dir).exists()


def test_consumed_handoff_blocks_reclaim_after_reinstall_at_old_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleared: list[dict[str, str]] = []
    monkeypatch.setattr(
        storage_migration,
        "_clear_consumed_registry_entries",
        lambda roots: cleared.extend(roots) or 0,
    )
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "old.whl").write_bytes(b"old-wheel")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    preserved_registry = [
        {
            "source": "registry_preserved",
            "install_dir": str(legacy["root"]),
            "data_dir": str(legacy["data"]),
        }
    ]
    report = storage_migration.migrate_storage(
        data_d,
        app_root=install_d,
        cleanup_stale_temp=False,
        registry_candidates=preserved_registry,
    )
    assert report["status"] == "ok", report
    assert report["reclaim"]["freed_bytes"] > 0
    assert not (legacy["root"] / "OpenVTS-Live.exe").exists()
    assert not legacy["tts"].exists()
    assert not (data_d / "runtime" / "installer_handoff.ini").exists()
    consumed_state = data_d / "runtime" / "storage_consumed_roots.json"
    assert consumed_state.is_file()
    consumed_entries = json.loads(consumed_state.read_text(encoding="utf-8"))
    assert any(
        str(entry.get("legacy_data", "")).lower() == str(legacy["data"]).lower()
        for entry in consumed_entries
    )
    assert any(
        str(entry.get("legacy_data") or entry.get("data_dir") or "").lower()
        == str(legacy["data"]).lower()
        for entry in cleared
    )

    # Simulate a valid second installation/reinstall at the old C location, with an
    # active uninstall registry entry pointing there again.
    _make_program_install(legacy["root"], version="0.8.0", with_file_manifest=True)
    new_checkpoint = legacy["tts"] / "checkpoints" / "converter" / "checkpoint.pth"
    new_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    new_checkpoint.write_bytes(b"new-reinstalled-c-model")
    (legacy["stt"]).mkdir(parents=True, exist_ok=True)
    (legacy["stt"] / "model.int8.onnx").write_bytes(b"new-reinstalled-stt")
    active_registry = [
        {
            "source": "registry_uninstall",
            "install_dir": str(legacy["root"]),
            "data_dir": str(legacy["data"]),
        },
        *preserved_registry,
    ]
    second = storage_migration.migrate_storage(
        data_d,
        app_root=install_d,
        cleanup_stale_temp=False,
        registry_candidates=active_registry,
    )
    assert second["status"] in {"ok", "noop"}, second
    assert second.get("reclaim", {}).get("freed_bytes", 0) == 0
    assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
    assert new_checkpoint.read_bytes() == b"new-reinstalled-c-model"
    assert (legacy["stt"] / "model.int8.onnx").read_bytes() == b"new-reinstalled-stt"


def test_active_uninstall_registry_at_old_root_blocks_reclaim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    monkeypatch.setattr(
        storage_migration,
        "_registry_candidates",
        lambda: [
            {
                "source": "registry_uninstall",
                "install_dir": str(legacy["root"]),
                "data_dir": str(legacy["data"]),
            }
        ],
    )
    report = storage_migration.migrate_storage(
        data_d,
        app_root=install_d,
        cleanup_stale_temp=False,
    )
    assert report["reclaim"]["freed_bytes"] == 0
    assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
    assert legacy["tts"].joinpath("checkpoints", "converter", "checkpoint.pth").is_file()
    assert any(
        "活动卸载注册表" in str(item.get("reason", ""))
        for item in report["reclaim"]["kept"]
    )


def test_partial_reclaim_failure_is_reported_consumed_and_retry_never_expands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        storage_migration, "_clear_consumed_registry_entries", lambda _roots: 0
    )
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "old.whl"
    cache_file.write_bytes(b"old-wheel")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    checkpoint = legacy["tts"] / "checkpoints" / "converter" / "checkpoint.pth"
    with _block_path_write(checkpoint):
        report = storage_migration.migrate_storage(
            data_d, app_root=install_d, cleanup_stale_temp=False
        )
        assert report["status"] == "partial", report
        assert report["summary"]["reclaim_failures"] >= 1
        assert report["summary"]["errors"] >= 1
        assert "回收部分失败" in report["message_zh"]
        assert report["reclaim"]["status"] == "partial"
        assert report["reclaim"]["failed"]
        assert checkpoint.is_file()
        assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
        assert cache_file.is_file()
        assert not (data_d / "runtime" / "installer_handoff.ini").exists()

        # A retry cannot expand deletion scope: the one-shot handoff was already consumed.
        added_later = legacy["tts"] / "added-later-user.txt"
        added_later.write_text("new user content", encoding="utf-8")
        retry = storage_migration.migrate_storage(
            data_d, app_root=install_d, cleanup_stale_temp=False
        )
        assert retry["status"] in {"ok", "noop"}, retry
        assert retry.get("reclaim", {}).get("freed_bytes", 0) == 0
        assert checkpoint.is_file()
        assert added_later.read_text(encoding="utf-8") == "new user content"
        assert (legacy["root"] / "OpenVTS-Live.exe").is_file()
        assert cache_file.is_file()


def test_program_without_file_manifest_preserves_runtime_skills_and_custom_files(
    tmp_path: Path,
) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2")
    custom_skill = legacy["root"] / "skills" / "custom-user-skill.md"
    custom_skill.write_text("user skill", encoding="utf-8")
    custom_runtime = legacy["root"] / "runtime" / "app" / "user-notes.txt"
    custom_runtime.write_text("user runtime note", encoding="utf-8")
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "old.whl").write_bytes(b"old-wheel")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert not (legacy["root"] / "OpenVTS-Live.exe").exists()
    assert custom_skill.read_text(encoding="utf-8") == "user skill"
    assert (legacy["root"] / "skills" / "openvts-live" / "SKILL.md").is_file()
    assert custom_runtime.read_text(encoding="utf-8") == "user runtime note"
    assert (legacy["root"] / "runtime" / "app" / "launch_app.py").is_file()
    reasons = [str(item.get("reason", "")) for item in report["reclaim"]["kept"]]
    assert any("逐文件构建清单" in reason for reason in reasons)
    assert not legacy["tts"].exists()
    assert not (cache_dir / "old.whl").exists()


def test_program_file_manifest_only_deletes_listed_unchanged_files(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    custom_skill = legacy["root"] / "skills" / "custom-user-skill.md"
    custom_skill.write_text("user skill", encoding="utf-8")
    modified_launcher = legacy["root"] / "runtime" / "app" / "launch_app.py"
    modified_launcher.write_text("print('user modified')\n", encoding="utf-8")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert not (legacy["root"] / "OpenVTS-Live.exe").exists()
    assert not (legacy["root"] / "runtime" / "python" / "python.exe").exists()
    assert not (legacy["root"] / "skills" / "openvts-live" / "SKILL.md").exists()
    assert custom_skill.read_text(encoding="utf-8") == "user skill"
    assert modified_launcher.read_text(encoding="utf-8") == "print('user modified')\n"
    assert (legacy["root"] / "runtime" / "app" / "release_files.json").is_file()
    reasons = [str(item.get("reason", "")) for item in report["reclaim"]["kept"]]
    assert any("未列入逐文件清单" in reason for reason in reasons)
    assert any("已被修改" in reason for reason in reasons)


def test_reclaim_models_and_caches_keep_mixed_user_files(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    tts_note = legacy["tts"] / "user-notes.txt"
    tts_note.write_text("keep tts note", encoding="utf-8")
    tts_image = legacy["tts"] / "checkpoints" / "user-diagram.png"
    tts_image.write_bytes(b"user-image")
    tts_important = legacy["tts"] / "models" / "Qwen3-TTS-12Hz-1.7B-Base" / "important"
    tts_important.parent.mkdir(parents=True, exist_ok=True)
    tts_important.write_text("keep extensionless", encoding="utf-8")
    tts_bak = legacy["tts"] / "checkpoints" / "checkpoint.pth.bak"
    tts_bak.write_text("keep backup", encoding="utf-8")
    tts_log = legacy["tts"] / "checkpoints" / "debug.log"
    tts_log.write_text("keep log", encoding="utf-8")
    stt_note = legacy["stt"] / "user-notes.txt"
    stt_note.write_text("keep stt note", encoding="utf-8")
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_note = cache_dir / "user-notes.txt"
    cache_note.write_text("keep cache note", encoding="utf-8")
    cache_important = cache_dir / "important"
    cache_important.write_text("keep cache unknown", encoding="utf-8")
    (cache_dir / "old.whl").write_bytes(b"old-wheel")
    temp_dir = legacy["data"] / "temp"
    temp_dir.mkdir(exist_ok=True)
    temp_note = temp_dir / "user-notes.txt"
    temp_note.write_text("keep temp note", encoding="utf-8")
    temp_log = temp_dir / "debug.log"
    temp_log.write_text("keep temp log", encoding="utf-8")
    (temp_dir / "old.zip").write_bytes(b"old-zip")
    updates = legacy["data"] / "runtime" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    updates_note = updates / "user-notes.txt"
    updates_note.write_text("keep updates note", encoding="utf-8")
    updates_bak = updates / "update.bak"
    updates_bak.write_text("keep update backup", encoding="utf-8")
    (updates / "old-setup.exe").write_bytes(b"old-setup")
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert tts_note.read_text(encoding="utf-8") == "keep tts note"
    assert tts_image.read_bytes() == b"user-image"
    assert tts_important.read_text(encoding="utf-8") == "keep extensionless"
    assert tts_bak.read_text(encoding="utf-8") == "keep backup"
    assert tts_log.read_text(encoding="utf-8") == "keep log"
    assert stt_note.read_text(encoding="utf-8") == "keep stt note"
    assert cache_note.read_text(encoding="utf-8") == "keep cache note"
    assert cache_important.read_text(encoding="utf-8") == "keep cache unknown"
    assert temp_note.read_text(encoding="utf-8") == "keep temp note"
    assert temp_log.read_text(encoding="utf-8") == "keep temp log"
    assert updates_note.read_text(encoding="utf-8") == "keep updates note"
    assert updates_bak.read_text(encoding="utf-8") == "keep update backup"
    assert not legacy["tts"].joinpath(
        "checkpoints", "converter", "checkpoint.pth"
    ).exists()
    assert not (legacy["stt"] / "model.int8.onnx").exists()
    assert not (cache_dir / "old.whl").exists()
    assert not (temp_dir / "old.zip").exists()
    assert not (updates / "old-setup.exe").exists()
    reasons = [str(item.get("reason", "")) for item in report["reclaim"]["kept"]]
    assert any("用户文件" in reason for reason in reasons)


def test_hf_same_blob_dedup_and_non_link_reclaim_still_happens(tmp_path: Path) -> None:
    legacy = _make_legacy_install(tmp_path)
    _write_full_old_config(legacy)
    _make_program_install(legacy["root"], version="0.7.2", with_file_manifest=True)
    cache_dir = legacy["data"] / "cache" / "pip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "old.whl").write_bytes(b"old-wheel")
    repo_dir = legacy["tts"] / "hf_cache" / "hub" / "models--org--demo"
    blob_bytes = b"HF-BLOB-" * 1250
    blob = repo_dir / "blobs" / "abc123"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(blob_bytes)
    snapshots: list[Path] = []
    for rev in ("rev1", "rev2"):
        snapshot = repo_dir / "snapshots" / rev
        snapshot.mkdir(parents=True)
        assert _make_file_symlink(
            snapshot / "model.bin",
            Path(os.path.relpath(blob, snapshot)),
        )
        snapshots.append(snapshot)
    expected_physical = storage_policy.safe_tree_size(legacy["tts"])
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _make_program_install(install_d, version="0.8.0")
    _write_handoff(data_d, install_dir=legacy["root"], legacy_data=legacy["data"])
    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    item = next(i for i in report["items"] if i.get("key") == "tts_runtime_dir")
    assert item["materialized_links"] == 2
    assert item["deduplicated_blob_files"] == 1
    assert item["deduplicated_links"] == 1
    assert item["bytes"] == expected_physical
    target_tts = data_d / "tts_runtime"
    target_repo = target_tts / "hf_cache" / "hub" / "models--org--demo"
    target1 = target_repo / "snapshots" / "rev1" / "model.bin"
    target2 = target_repo / "snapshots" / "rev2" / "model.bin"
    assert target1.read_bytes() == blob_bytes
    assert target2.read_bytes() == blob_bytes
    assert not target1.is_symlink() and not target2.is_symlink()
    assert os.stat(target1).st_ino == os.stat(target2).st_ino
    assert not (target_repo / "blobs" / "abc123").exists()
    # Non-link runtime files, old program and app caches are still reclaimed while the
    # linked HF snapshot and its blob stay untouched.
    assert report["reclaim"]["freed_bytes"] > 0
    assert not (legacy["tts"] / "checkpoints" / "converter" / "checkpoint.pth").exists()
    assert not (legacy["stt"] / "model.int8.onnx").exists()
    assert not (cache_dir / "old.whl").exists()
    assert not (legacy["root"] / "OpenVTS-Live.exe").exists()
    assert blob.read_bytes() == blob_bytes
    assert all((snapshot / "model.bin").is_symlink() for snapshot in snapshots)
    kept_reasons = [str(keep.get("reason", "")) for keep in report["reclaim"]["kept"]]
    assert any("HF 链接" in reason for reason in kept_reasons)
    shutil.rmtree(tmp_path / "C_old")
    assert target1.read_bytes() == blob_bytes
    assert target2.read_bytes() == blob_bytes


def test_storage_management_shows_shared_caches_read_only_with_open_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QApplication, QLabel
    from qfluentwidgets import PushButton

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import (
        SettingsDialog,
        drain_active_settings_workers,
    )

    app = QApplication.instance() or QApplication([])
    home = Path(os.environ["USERPROFILE"])
    if os.name == "nt":
        local = Path(os.environ["LOCALAPPDATA"])
        shared_pip = local / "pip"
        shared_uv = local / "uv"
    else:
        xdg_root = Path(os.environ.get("XDG_CACHE_HOME") or (home / ".cache"))
        shared_pip = xdg_root / "pip"
        shared_uv = xdg_root / "uv"
    shared_hf = home / ".cache" / "huggingface"
    (shared_pip).mkdir(parents=True)
    (shared_pip / "old.whl").write_bytes(b"pip-bytes")
    shared_uv.mkdir(parents=True)
    (shared_uv / "uv.bin").write_bytes(b"uv-bytes")
    (shared_hf / "hub").mkdir(parents=True)
    (shared_hf / "hub" / "model.bin").write_bytes(b"hf-bytes")
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    _write_config(data_dir, tts=str(data_dir / "tts_runtime"), stt=str(data_dir / "models" / "stt"))
    storage_policy.ensure_storage_layout(data_dir, app_root=install_d)
    repo = AssetRepository(base_dir=data_dir)
    dlg = SettingsDialog(repo)
    overview = dlg._refresh_storage_sync()
    shared = {item["id"]: item for item in overview["shared_items"]}
    assert shared["shared_pip"]["path"] == str(shared_pip)
    assert shared["shared_pip"]["bytes"] == len(b"pip-bytes")
    assert shared["shared_uv"]["bytes"] == len(b"uv-bytes")
    assert shared["shared_hf"]["path"] == str(shared_hf)
    assert "不会自动删除" in shared["shared_pip"]["note_zh"]
    labels = [label.text() for label in dlg.storage_shared_container.findChildren(QLabel)]
    combined = "\n".join(labels)
    assert str(shared_pip) in combined
    assert str(shared_uv) in combined
    assert str(shared_hf) in combined
    assert "不会自动删除" in combined
    buttons = dlg.storage_shared_container.findChildren(PushButton)
    button_texts = [button.text() for button in buttons]
    assert any("打开目录" in text for text in button_texts)
    assert not any("清空" in text for text in button_texts)
    opened: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toLocalFile()) or True,
    )
    dlg._open_storage_directory(str(shared_pip))
    assert len(opened) == 1 and Path(opened[0]) == shared_pip
    assert any(button.isEnabled() for button in buttons)
    dlg.close()
    dlg.deleteLater()
    drain_active_settings_workers(wait_ms=1500)
    app.processEvents()


def test_storage_management_displays_partial_reclaim_failure(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.settings_dialog import (
        SettingsDialog,
        drain_active_settings_workers,
    )

    app = QApplication.instance() or QApplication([])
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    _write_config(data_dir, tts=str(data_dir / "tts_runtime"), stt=str(data_dir / "models" / "stt"))
    storage_policy.ensure_storage_layout(data_dir, app_root=install_d)
    dlg = SettingsDialog(AssetRepository(base_dir=data_dir))
    overview = dlg._refresh_storage_sync()
    overview["migration"] = {
        "finished_at": "2026-12-27T00:00:00Z",
        "message_zh": "已迁移 1 项；旧文件回收部分失败，保留 1 项",
        "status": "partial",
        "items": [{"kind": "tts_runtime", "status": "migrated", "reason": "ok"}],
        "summary": {
            "migrated": 1,
            "freed_bytes": 128,
            "kept_custom": 0,
            "conflicts": 0,
            "errors": 1,
            "reclaim_failures": 1,
        },
        "reclaim": {
            "freed_bytes": 128,
            "removed_files": 1,
            "kept": [],
            "failed": [{"scope": "item", "path": "old", "files": ["checkpoint.pth"]}],
        },
    }
    dlg._apply_storage_overview(overview)
    text = dlg.storage_migration_label.text()
    assert "旧文件回收部分失败" in text
    assert "失败 1 项" in text
    dlg.close()
    dlg.deleteLater()
    drain_active_settings_workers(wait_ms=1500)
    app.processEvents()


def _make_uninstall_cleanup_fixture(tmp_path: Path) -> dict[str, Path]:
    install_d = tmp_path / "D_install"
    data_dir = install_d / "data"
    storage_policy.ensure_storage_layout(data_dir, app_root=install_d)
    tts = data_dir / "tts_runtime"
    stt = data_dir / "models" / "stt"
    checkpoint = tts / "checkpoints" / "converter" / "checkpoint.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"openvoice-downloaded")
    qwen_model = tts / "models" / "Qwen3-TTS-12Hz-1.7B-Base" / "model.safetensors"
    qwen_model.parent.mkdir(parents=True, exist_ok=True)
    qwen_model.write_bytes(b"qwen-downloaded")
    blob = tts / "hf_cache" / "hub" / "models--org--demo" / "blobs" / "blob1"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"hf-downloaded")
    snapshot = tts / "hf_cache" / "hub" / "models--org--demo" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    linked = _make_file_symlink(snapshot / "model.bin", Path(os.path.relpath(blob, snapshot)))
    if not linked:
        (snapshot / "model.bin").write_bytes(b"hf-downloaded")
    (tts / "nltk_data" / "corpora").mkdir(parents=True, exist_ok=True)
    (tts / "nltk_data" / "corpora" / "cmudict.zip").write_bytes(b"nltk-downloaded")
    stt.mkdir(parents=True, exist_ok=True)
    (stt / "model.int8.onnx").write_bytes(b"stt-downloaded")
    (stt / "tokens.txt").write_text("tokens", encoding="utf-8")
    (stt / "silero_vad.onnx").write_bytes(b"vad-downloaded")
    cache_pip = data_dir / "cache" / "pip"
    cache_pip.mkdir(parents=True, exist_ok=True)
    (cache_pip / "old.whl").write_bytes(b"pip-wheel")
    cache_uv = data_dir / "cache" / "uv" / "archive-v0"
    cache_uv.mkdir(parents=True, exist_ok=True)
    (cache_uv / "cached.bin").write_bytes(b"uv-cache")
    (data_dir / "temp" / "old.zip").write_bytes(b"temp-zip")
    updates = data_dir / "runtime" / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    (updates / "setup.exe").write_bytes(b"updates-exe")
    (tts / ".voicelab_ready.json").write_text("{\"ready\":true}", encoding="utf-8")

    user_files: dict[str, Path] = {
        "tts_note": tts / "user-notes.txt",
        "tts_model_note": tts / "models" / "Qwen3-TTS-12Hz-1.7B-Base" / "user-keep.bin",
        "tts_model_important": tts / "models" / "Qwen3-TTS-12Hz-1.7B-Base" / "important",
        "tts_checkpoint_image": tts / "checkpoints" / "user-diagram.png",
        "tts_checkpoint_bak": tts / "checkpoints" / "checkpoint.pth.bak",
        "tts_checkpoint_log": tts / "checkpoints" / "debug.log",
        "stt_note": stt / "user-notes.txt",
        "pip_note": cache_pip / "user-notes.txt",
        "pip_important": cache_pip / "important",
        "temp_note": data_dir / "temp" / "user-notes.txt",
        "temp_log": data_dir / "temp" / "debug.log",
        "updates_note": updates / "user-notes.txt",
        "updates_bak": updates / "update.bak",
        "voice": data_dir / "voices" / "my-voice.wav",
        "persona": data_dir / "personas" / "p1.json",
        "vault": data_dir / "vaults" / "memory.db",
        "config": data_dir / "config.yaml",
        "presets": data_dir / "presets.json",
        "unknown_root": data_dir / "custom-unknown.dat",
    }
    for key, path in user_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text("{}", encoding="utf-8")
        elif path.suffix == ".wav" or path.suffix == ".db":
            path.write_bytes(b"user-data")
        else:
            path.write_text(f"keep {key}", encoding="utf-8")
    return {
        "install_d": install_d,
        "data_dir": data_dir,
        "tts": tts,
        "stt": stt,
        "checkpoint": checkpoint,
        "qwen_model": qwen_model,
        "blob": blob,
        "cache_pip": cache_pip,
        "temp": data_dir / "temp",
        "updates": updates,
        **user_files,
    }


def test_uninstall_cleanup_python_only_removes_app_downloads_and_preserves_users(
    tmp_path: Path,
) -> None:
    fixture = _make_uninstall_cleanup_fixture(tmp_path)
    data_dir = fixture["data_dir"]
    external = tmp_path / "outside_shared_hf"
    external.mkdir()
    external_file = external / "shared.bin"
    external_file.write_bytes(b"external-shared")
    link_dir = fixture["tts"] / "hf_cache" / "linked_external"
    link_created = _make_junction(link_dir, external)
    report = storage_migration.cleanup_uninstall_downloads(
        data_dir, app_root=fixture["install_d"]
    )
    assert report["status"] == "ok", report
    assert report["freed_bytes"] > 0 and report["removed_files"] > 0
    for key in ("checkpoint", "qwen_model", "blob"):
        assert not fixture[key].exists(), key
    assert not (fixture["stt"] / "model.int8.onnx").exists()
    assert not (fixture["stt"] / "tokens.txt").exists()
    assert not (fixture["cache_pip"] / "old.whl").exists()
    assert not (fixture["temp"] / "old.zip").exists()
    assert not (fixture["updates"] / "setup.exe").exists()
    assert not (fixture["tts"] / ".voicelab_ready.json").exists()
    for key in (
        "tts_note",
        "tts_model_note",
        "tts_model_important",
        "tts_checkpoint_image",
        "tts_checkpoint_bak",
        "tts_checkpoint_log",
        "stt_note",
        "pip_note",
        "pip_important",
        "temp_note",
        "temp_log",
        "updates_note",
        "updates_bak",
        "voice",
        "persona",
        "vault",
        "config",
        "presets",
        "unknown_root",
    ):
        assert fixture[key].is_file(), key
    assert external_file.read_bytes() == b"external-shared"
    if link_created:
        assert link_dir.exists()

    # Active lock causes a safe skip with no further deletion.
    fixture["qwen_model"].parent.mkdir(parents=True, exist_ok=True)
    fixture["qwen_model"].write_bytes(b"new-download")
    token = storage_policy.acquire_operation_lock(data_dir, "voice_install")
    try:
        skipped = storage_migration.cleanup_uninstall_downloads(
            data_dir, app_root=fixture["install_d"]
        )
        assert skipped["status"] == "skipped"
        assert "正在进行" in skipped["message_zh"]
        assert fixture["qwen_model"].read_bytes() == b"new-download"
    finally:
        storage_policy.release_operation_lock(data_dir, token)

    launcher = _load_module("openvts_uninstall_cli_test", LAUNCHER_PATH)
    assert launcher.main(
        ["--uninstall-clean-downloads", "--data-dir", str(data_dir)]
    ) == 0
    assert launcher.main(
        ["--uninstall-clean-downloads", "--data-dir", str(data_dir)]
    ) == 3
    assert launcher.main(
        ["--uninstall-clean-downloads", "--data-dir", str(tmp_path / "missing")]
    ) == 3
    assert not (tmp_path / "missing").exists()


def test_gpt_sovits_only_handoff_migrates_weights_and_part_without_reclaim(
    tmp_path: Path,
) -> None:
    legacy_root = tmp_path / "C_old_078" / "OpenVTS-Live"
    legacy_data = legacy_root / "data"
    legacy_tts = legacy_data / "tts_runtime"
    gsv_weights = legacy_tts / "gpt_sovits_v2proplus" / "weights"
    gsv_weights.mkdir(parents=True)
    ckpt_bytes = b"gsv-s1v3-weights"
    part_bytes = b"gsv-partial-download"
    (gsv_weights / "s1v3.ckpt").write_bytes(ckpt_bytes)
    (gsv_weights / "s2Gv2ProPlus.pth.part").write_bytes(part_bytes)
    (legacy_root / "OpenVTS-Live.exe").write_bytes(b"MZ-078")
    _write_config(
        legacy_data,
        tts=str(legacy_tts),
        stt=str(legacy_data / "models" / "stt"),
    )

    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    _write_handoff(data_d, install_dir=legacy_root, legacy_data=legacy_data)

    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "ok", report
    assert not report["blockers"] and not report["blocked"]
    tts_item = next(
        item for item in report["items"] if item.get("key") == "tts_runtime_dir"
    )
    assert tts_item["status"] == "migrated"

    new_weights = data_d / "tts_runtime" / "gpt_sovits_v2proplus" / "weights"
    assert (new_weights / "s1v3.ckpt").read_bytes() == ckpt_bytes
    assert (new_weights / "s2Gv2ProPlus.pth.part").read_bytes() == part_bytes

    loaded = yaml.safe_load((data_d / "config.yaml").read_text(encoding="utf-8"))
    assert Path(loaded["audio"]["tts_runtime_dir"]) == data_d / "tts_runtime"
    # Deletion scope is not expanded: gpt_sovits_v2proplus files stay in the old root.
    assert (gsv_weights / "s1v3.ckpt").read_bytes() == ckpt_bytes
    assert (gsv_weights / "s2Gv2ProPlus.pth.part").read_bytes() == part_bytes

    # Second startup is idempotent.
    second = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert second["status"] == "noop", second
    assert not second["blockers"]


def test_external_custom_gpt_sovits_dir_is_preserved_not_migrated(
    tmp_path: Path,
) -> None:
    install_d = tmp_path / "D_install"
    data_d = install_d / "data"
    custom_tts = tmp_path / "D_custom" / "my_gsv_models"
    gsv_weights = custom_tts / "gpt_sovits_v2proplus" / "weights"
    gsv_weights.mkdir(parents=True)
    (gsv_weights / "s1v3.ckpt").write_bytes(b"custom-gsv-weights")
    (gsv_weights / "s2Gv2ProPlus.pth.part").write_bytes(b"custom-gsv-part")
    config = _write_config(
        data_d,
        tts=str(custom_tts),
        stt=str(data_d / "models" / "stt"),
    )
    before = config.read_text(encoding="utf-8")

    report = storage_migration.migrate_storage(
        data_d, app_root=install_d, cleanup_stale_temp=False
    )
    assert report["status"] == "noop", report
    assert not report["blockers"]
    assert report["items"][0]["key"] == "tts_runtime_dir"
    assert report["items"][0]["status"] == "kept_custom"
    assert config.read_text(encoding="utf-8") == before
    assert not (data_d / "tts_runtime" / "gpt_sovits_v2proplus").exists()
    assert (gsv_weights / "s1v3.ckpt").read_bytes() == b"custom-gsv-weights"
    assert (gsv_weights / "s2Gv2ProPlus.pth.part").read_bytes() == b"custom-gsv-part"


def test_uninstall_cleanup_powershell_fallback_sandboxed(tmp_path: Path) -> None:
    ps_exe = _find_powershell()
    assert ps_exe is not None
    common = (ROOT / "scripts" / "storage_common.ps1").resolve()
    fixture = _make_uninstall_cleanup_fixture(tmp_path)
    data_dir = fixture["data_dir"]
    # Simulate a Lite install that never prepared runtime/python at all.
    assert not (fixture["install_d"] / "runtime" / "python").exists()
    result = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (data_dir / "runtime" / "storage_operation.lock").exists()
    assert not fixture["checkpoint"].exists()
    assert not fixture["qwen_model"].exists()
    assert not (fixture["stt"] / "model.int8.onnx").exists()
    assert not (fixture["cache_pip"] / "old.whl").exists()
    for key in (
        "tts_note",
        "tts_model_note",
        "tts_model_important",
        "tts_checkpoint_bak",
        "tts_checkpoint_log",
        "stt_note",
        "pip_note",
        "pip_important",
        "temp_log",
        "updates_bak",
        "voice",
        "persona",
        "vault",
        "config",
    ):
        assert fixture[key].is_file(), key

    # Second run finds nothing to clean and exits with code 3 (accurate "none" prompt).
    none_result = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert none_result.returncode == 3, none_result.stdout + none_result.stderr

    # A linked data root is rejected before any file is touched.
    real_data = tmp_path / "real_linked_data"
    (real_data / "tts_runtime" / "checkpoints").mkdir(parents=True)
    protected = real_data / "tts_runtime" / "checkpoints" / "checkpoint.pth"
    protected.write_bytes(b"protected-by-link-check")
    linked_root = tmp_path / "linked_data_root"
    if not _make_junction(linked_root, real_data):
        pytest.skip("cannot create directory junction on this host")
    unsafe = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(linked_root),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert unsafe.returncode == 2, unsafe.stdout + unsafe.stderr
    assert protected.read_bytes() == b"protected-by-link-check"

    # Active operation lock: PS fallback must use the same lock and skip safely.
    new_model = fixture["qwen_model"]
    new_model.parent.mkdir(parents=True, exist_ok=True)
    new_model.write_bytes(b"locked-download")
    lock_token = storage_policy.acquire_operation_lock(data_dir, "voice_install")
    try:
        locked = subprocess.run(
            [
                ps_exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(common),
                "-UninstallCleanupDataRoot",
                str(data_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert locked.returncode == 2, locked.stdout + locked.stderr
        assert new_model.read_bytes() == b"locked-download"
    finally:
        storage_policy.release_operation_lock(data_dir, lock_token)
    unlocked = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert unlocked.returncode == 0, unlocked.stdout + unlocked.stderr
    assert not new_model.exists()

    # Intermediate junction data/tts_runtime -> external target must never be traversed.
    external_tts = tmp_path / "external_tts_shared"
    (external_tts / "checkpoints").mkdir(parents=True)
    external_checkpoint = external_tts / "checkpoints" / "checkpoint.pth"
    external_checkpoint.write_bytes(b"external-checkpoint")
    mid_data = tmp_path / "mid_junction_data"
    mid_data.mkdir()
    if not _make_junction(mid_data / "tts_runtime", external_tts):
        pytest.skip("cannot create directory junction on this host")
    mid = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(mid_data),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert mid.returncode == 2, mid.stdout + mid.stderr
    assert external_checkpoint.read_bytes() == b"external-checkpoint"
    py_mid = storage_migration.cleanup_uninstall_downloads(
        mid_data, app_root=tmp_path / "mid_install"
    )
    assert py_mid["status"] in {"skipped", "partial"}
    assert external_checkpoint.read_bytes() == b"external-checkpoint"

    # Junction in the lock path itself must be rejected before lock/cleanup writes.
    external_runtime = tmp_path / "external_runtime_shared"
    external_runtime.mkdir()
    external_lock = external_runtime / "storage_operation.lock"
    external_lock.write_text("external-lock", encoding="utf-8")
    lock_mid_data = tmp_path / "mid_lock_junction_data"
    (lock_mid_data / "tts_runtime" / "checkpoints").mkdir(parents=True)
    lock_mid_file = lock_mid_data / "tts_runtime" / "checkpoints" / "checkpoint.pth"
    lock_mid_file.write_bytes(b"keep-due-lock-path-link")
    if not _make_junction(lock_mid_data / "runtime", external_runtime):
        pytest.skip("cannot create directory junction on this host")
    lock_mid = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            "-UninstallCleanupDataRoot",
            str(lock_mid_data),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert lock_mid.returncode == 2, lock_mid.stdout + lock_mid.stderr
    assert external_lock.read_text(encoding="utf-8") == "external-lock"
    assert lock_mid_file.read_bytes() == b"keep-due-lock-path-link"
    py_lock_mid = storage_migration.cleanup_uninstall_downloads(
        lock_mid_data, app_root=tmp_path / "lock_mid_install"
    )
    assert py_lock_mid["status"] == "skipped"
    assert external_lock.read_text(encoding="utf-8") == "external-lock"
    assert lock_mid_file.read_bytes() == b"keep-due-lock-path-link"


def test_nsis_uninstaller_optional_model_cleanup_contract() -> None:
    nsi_path = ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"
    text = nsi_path.read_text(encoding="utf-8-sig")
    for token in (
        "同时删除已下载的模型和缓存",
        "勾选后重新安装需重新下载",
        "MUI_PAGE_CUSTOMFUNCTION_SHOW un.UnConfirmPageShow",
        "MUI_PAGE_CUSTOMFUNCTION_LEAVE un.UnConfirmPageLeave",
        "Function un.UnConfirmPageLeave",
        "/DELETEDOWNLOADEDMODELS",
        "0x00F1",
        "0x00F0",
        "StrCpy $DeleteDownloadedModels 0",
        "StrCpy $DeleteModelsFlag 0",
        "${If} $DeleteDownloadedModels == 1",
        "0x50012003",
        "Call un.CleanupDownloadedModels",
        "--uninstall-clean-downloads",
        "storage_common.ps1\" -UninstallCleanupDataRoot",
        "未能清理已下载的模型和缓存，已安全跳过并保留所有文件",
        "部分已下载的模型或缓存未能清理，已保留剩余文件",
        "未发现本安装可清理的已下载模型或应用缓存",
        "已清理已下载的模型和应用缓存；用户录音、人设、配置、外部及共享缓存已保留",
        "同时删除全部个人数据目录",
    ):
        assert token in text, token
    uninstall_index = text.index("Section Uninstall")
    cleanup_call = text.index("Call un.CleanupDownloadedModels", uninstall_index)
    section_text = text[uninstall_index:]
    program_removal = text.index("-UninstallRemoveProgramRoot", uninstall_index)
    uninst_removal = text.index('Delete "$INSTDIR\\uninst.exe"', uninstall_index)
    assert cleanup_call < program_removal < uninst_removal
    assert 'RMDir /r "$INSTDIR\\runtime"' not in section_text
    assert 'RMDir /r "$INSTDIR\\skills"' not in section_text
    assert "SendMessageW(p $DeleteModelsCheckHandle" not in section_text
    helper_start = text.index("Function un.CleanupDownloadedModels")
    helper_end = text.index("FunctionEnd", helper_start)
    helper_body = text[helper_start:helper_end]
    assert "RMDir /r" not in helper_body and "RMDir /r \"$INSTDIR\\data\"" not in helper_body
    show_start = text.index("Function un.UnConfirmPageShow")
    show_end = text.index("FunctionEnd", show_start)
    show_body = text[show_start:show_end]
    assert "CreateWindowExW" in show_body and "0x00F1" in show_body


def test_nsis_uninstaller_checkbox_probe_delivers_state_to_section(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Windows NSIS probe only")
    import ctypes
    from ctypes import wintypes

    builder = _load_module(
        "openvts_uninstall_probe_builder", ROOT / "scripts" / "build_windows_release.py"
    )
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("makensis not installed")
    nsi_text = (ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi").read_text(
        encoding="utf-8-sig"
    )

    def _extract_function(name: str) -> str:
        start = nsi_text.index(f"Function {name}")
        end = nsi_text.index("FunctionEnd", start) + len("FunctionEnd")
        return nsi_text[start:end]

    probe_nsi = tmp_path / "probe_uninstall_page.nsi"
    probe_nsi.write_text(
        "\n".join(
            [
                "Unicode true",
                'OutFile "' + str(tmp_path / "probe_setup.exe") + '"',
                'InstallDir "' + str(tmp_path / "probe_inst") + '"',
                "RequestExecutionLevel user",
                '!include "MUI2.nsh"',
                '!include "LogicLib.nsh"',
                '!include "FileFunc.nsh"',
                'Name "OpenVTSProbe"',
                "Var DeleteUserData",
                "Var DeleteModelsFlag",
                "Var DeleteDownloadedModels",
                "Var DeleteModelsCheckHandle",
                '!define MUI_UNCONFIRMPAGE_TEXT_TOP "probe confirmation"',
                "!define MUI_PAGE_CUSTOMFUNCTION_SHOW un.UnConfirmPageShow",
                "!define MUI_PAGE_CUSTOMFUNCTION_LEAVE un.UnConfirmPageLeave",
                "!insertmacro MUI_UNPAGE_CONFIRM",
                "!insertmacro MUI_UNPAGE_INSTFILES",
                '!insertmacro MUI_LANGUAGE "SimpChinese"',
                _extract_function("un.ParseDeleteUserData"),
                _extract_function("un.onInit"),
                _extract_function("un.UnConfirmPageShow"),
                _extract_function("un.UnConfirmPageLeave"),
                'Section "InstallProbe"',
                '  WriteUninstaller "' + str(tmp_path / "probe_uninst.exe") + '"',
                "SectionEnd",
                'Section "Uninstall"',
                "  StrCpy $DeleteDownloadedModels 0",
                "  ${If} $DeleteModelsFlag == 1",
                "    StrCpy $DeleteDownloadedModels 1",
                "  ${EndIf}",
                '  ReadEnvStr $0 "OPENVTS_PROBE_RESULT"',
                '  FileOpen $1 "$0" w',
                '  FileWrite $1 "$DeleteDownloadedModels"',
                "  FileClose $1",
                "  SetAutoClose true",
                "SectionEnd",
                "",
            ]
        ),
        encoding="utf-8-sig",
    )
    compile_result = subprocess.run(
        [str(makensis), "/V2", str(probe_nsi)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert compile_result.returncode == 0, compile_result.stdout + compile_result.stderr
    setup = tmp_path / "probe_setup.exe"
    uninst = tmp_path / "probe_uninst.exe"
    install_probe = subprocess.run(
        [str(setup), "/S"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert install_probe.returncode == 0, install_probe.stdout + install_probe.stderr
    assert uninst.is_file()

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetDlgCtrlID.argtypes = [wintypes.HWND]
    user32.GetDlgCtrlID.restype = ctypes.c_int
    user32.GetDlgItem.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetDlgItem.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL

    def _window_text(hwnd: int) -> str:
        buffer = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, buffer, len(buffer))
        return buffer.value

    def _window_class(hwnd: int) -> str:
        buffer = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buffer, len(buffer))
        return buffer.value

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    def _find_dialog() -> int:
        found: list[int] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @callback_type
        def _enum(hwnd: int, _lparam: int) -> bool:
            title = _window_text(hwnd)
            if (
                _window_class(hwnd) == "#32770"
                and title.startswith("OpenVTSProbe")
                and "卸载" in title
            ):
                found.append(int(hwnd))
            return True

        user32.EnumWindows(_enum, 0)
        return found[0] if found else 0

    def _child_controls(dialog: int) -> list[tuple[int, str, int]]:
        controls: list[tuple[int, str, int]] = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @callback_type
        def _enum_child(hwnd: int, _lparam: int) -> bool:
            if _window_class(hwnd) == "Button":
                style = user32.GetWindowLongPtrW(hwnd, -16)
                controls.append((int(hwnd), _window_text(hwnd), int(style)))
            return True

        user32.EnumChildWindows(dialog, _enum_child, 0)
        return controls

    def _wait_dialog_and_checkbox() -> tuple[int, tuple[int, str, int]]:
        deadline = time.time() + 15
        while time.time() < deadline:
            dialog = _find_dialog()
            if dialog:
                checkbox = next(
                    (
                        item
                        for item in _child_controls(dialog)
                        if (item[2] & 0xF) == 3
                    ),
                    None,
                )
                if checkbox is not None:
                    return dialog, checkbox
            time.sleep(0.1)
        raise AssertionError("probe uninstaller dialog/checkbox did not appear")

    def _kill_window_process(dialog: int) -> None:
        window_pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(dialog, ctypes.byref(window_pid))
        if not window_pid.value:
            return
        handle = kernel32.OpenProcess(0x0001, False, int(window_pid.value))
        if handle:
            try:
                kernel32.TerminateProcess(handle, 1)
            finally:
                kernel32.CloseHandle(handle)

    def _wait_window_closed(dialog: int, timeout: float = 15.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not user32.IsWindow(dialog):
                return True
            time.sleep(0.1)
        return False

    def _interactive_result(*, check_box: bool, cancel: bool = False) -> str | None:
        marker = tmp_path / f"probe_result_{time.time_ns()}.txt"
        env = dict(os.environ)
        env["OPENVTS_PROBE_RESULT"] = str(marker)
        proc = subprocess.Popen(
            [str(uninst)],
            cwd=tmp_path,
            env=env,
        )
        dialog = 0
        try:
            dialog, checkbox = _wait_dialog_and_checkbox()
            controls = _child_controls(dialog)
            checkbox_hwnd, _text, checkbox_style = checkbox
            assert checkbox_style & 0x00010000, "checkbox must have WS_TABSTOP"
            assert user32.SendMessageW(checkbox_hwnd, 0x00F0, 0, 0) == 0
            if check_box:
                user32.SendMessageW(checkbox_hwnd, 0x00F1, 1, 0)
                assert user32.SendMessageW(checkbox_hwnd, 0x00F0, 0, 0) == 1
            if cancel:
                cancel_button = user32.GetDlgItem(dialog, 2)
                if not cancel_button:
                    cancel_button = next(
                        (item[0] for item in controls if "取消" in item[1]), 0
                    )
                assert cancel_button
                user32.SendMessageW(cancel_button, 0x00F5, 0, 0)
                if not _wait_window_closed(dialog, timeout=5):
                    user32.SendMessageW(dialog, 0x0010, 0, 0)
                    _wait_window_closed(dialog, timeout=3)
                return marker.read_text(encoding="utf-8") if marker.is_file() else None
            action_button = user32.GetDlgItem(dialog, 1)
            if not action_button:
                action_button = next(
                    (item[0] for item in controls if "卸载" in item[1]), 0
                )
            assert action_button
            user32.SendMessageW(action_button, 0x00F5, 0, 0)
            assert _wait_window_closed(dialog), "probe uninstaller did not finish"
            deadline = time.time() + 5
            while time.time() < deadline and not marker.is_file():
                time.sleep(0.1)
            assert marker.is_file(), "Section did not write probe result"
            return marker.read_text(encoding="utf-8")
        finally:
            if dialog and user32.IsWindow(dialog):
                _kill_window_process(dialog)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)

    # Default unchecked interactive: LEAVE stores 0 and Section receives 0.
    assert _interactive_result(check_box=False) == "0"
    # Checked interactive: LEAVE reads BM_GETCHECK before destruction and Section gets 1.
    assert _interactive_result(check_box=True) == "1"
    # Cancel never reaches the Uninstall section.
    assert _interactive_result(check_box=True, cancel=True) is None

    # Silent default keeps the flag disabled; explicit token enables it.
    silent_marker = tmp_path / "probe_silent_default.txt"
    env = dict(os.environ)
    env["OPENVTS_PROBE_RESULT"] = str(silent_marker)
    silent = subprocess.run(
        [str(uninst), "/S"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert silent.returncode == 0, silent.stdout + silent.stderr
    deadline = time.time() + 15
    while time.time() < deadline and (
        not silent_marker.is_file() or not silent_marker.read_text(encoding="utf-8").strip()
    ):
        time.sleep(0.1)
    assert silent_marker.read_text(encoding="utf-8").strip() == "0"
    token_marker = tmp_path / "probe_silent_token.txt"
    env["OPENVTS_PROBE_RESULT"] = str(token_marker)
    token = subprocess.run(
        [str(uninst), "/S", "/DELETEDOWNLOADEDMODELS"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert token.returncode == 0, token.stdout + token.stderr
    deadline = time.time() + 15
    while time.time() < deadline and (
        not token_marker.is_file() or not token_marker.read_text(encoding="utf-8").strip()
    ):
        time.sleep(0.1)
    assert token_marker.read_text(encoding="utf-8").strip() == "1"


def _make_release_fixture(
    root: Path,
    version: str,
    *,
    include_runtime_python: bool,
    extra_files: dict[str, str] | None = None,
    include_manifest: bool = True,
) -> Path:
    (root / "runtime" / "app").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "assets").mkdir(parents=True, exist_ok=True)
    (root / "skills" / "openvts-live").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "NakaLive.exe").write_bytes(f"MZ-{version}".encode())
    (root / "runtime" / "app" / "launch_app.py").write_text(
        f"print('launch {version}')\n", encoding="utf-8"
    )
    shutil.copy2(
        ROOT / "scripts" / "storage_common.ps1",
        root / "runtime" / "app" / "storage_common.ps1",
    )
    (root / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "NakaLive", "version": version, "layout": "packaged"}),
        encoding="utf-8",
    )
    wheel_name = f"openvts_live-{version}-py3-none-any.whl"
    (root / "runtime" / "app" / wheel_name).write_bytes(f"wheel-{version}".encode())
    (root / "runtime" / "assets" / "openvts-live.ico").write_bytes(f"icon-{version}".encode())
    (root / "skills" / "openvts-live" / "SKILL.md").write_text(
        f"# skill {version}\n", encoding="utf-8"
    )
    if include_runtime_python:
        (root / "runtime" / "python").mkdir(parents=True, exist_ok=True)
        (root / "runtime" / "python" / "python.exe").write_bytes(f"python-{version}".encode())
        (root / "runtime" / "python" / "base_lib.py").write_text(
            f"VERSION = '{version}'\n", encoding="utf-8"
        )
    for rel, content in (extra_files or {}).items():
        target = root / Path(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    if include_manifest:
        builder = _load_module(
            "openvts_upgrade_release_builder", ROOT / "scripts" / "build_windows_release.py"
        )
        builder.write_release_file_manifest(root, version=version)
    return root


def _run_storage_common_ps(
    tmp_path: Path,
    args: list[str],
) -> subprocess.CompletedProcess[str]:
    ps_exe = _find_powershell()
    assert ps_exe is not None
    common = (ROOT / "scripts" / "storage_common.ps1").resolve()
    return subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(common),
            *args,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def _latest_upgrade_backup(install_root: Path) -> Path:
    backups = [
        path
        for path in (install_root / "data" / "runtime" / "upgrade-backups").glob("upgrade-*")
        if path.is_dir()
    ]
    assert backups, "expected an upgrade backup directory"
    return max(backups, key=lambda path: (path.stat().st_mtime_ns, path.name))


def test_powershell_upgrade_merge_manifest_conflicts_and_lite_preservation(
    tmp_path: Path,
) -> None:
    # Full-style upgrade from a release that already has a per-file manifest.
    old_root = _make_release_fixture(
        tmp_path / "full_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
        extra_files={
            "runtime/app/stale_old.py": "old stale official",
            "runtime/app/modified_old.py": "old official content",
        },
    )
    modified_launcher = old_root / "runtime" / "app" / "launch_app.py"
    modified_launcher.write_text("print('user modified launcher')\n", encoding="utf-8")
    modified_skill = old_root / "skills" / "openvts-live" / "SKILL.md"
    modified_skill.write_text("user modified skill\n", encoding="utf-8")
    modified_old = old_root / "runtime" / "app" / "modified_old.py"
    modified_old.write_text("user modified old official\n", encoding="utf-8")
    custom_skill = old_root / "skills" / "custom-user-skill.md"
    custom_skill.write_text("custom skill keep", encoding="utf-8")
    custom_runtime = old_root / "runtime" / "app" / "custom_tool.py"
    custom_runtime.write_text("custom runtime keep", encoding="utf-8")
    custom_asset = old_root / "runtime" / "assets" / "user-asset.dat"
    custom_asset.write_text("custom asset keep", encoding="utf-8")
    python_user = old_root / "runtime" / "python" / "user-note.txt"
    python_user.write_text("python user file", encoding="utf-8")
    voice_file = old_root / "data" / "voices" / "keep.wav"
    voice_file.parent.mkdir(parents=True)
    voice_file.write_bytes(b"user-voice")
    legacy_exe_kept = old_root / "OpenVTS-Live.exe"
    legacy_exe_kept.write_bytes(b"legacy-exe-do-not-delete")
    legacy_engine_kept = old_root / "data" / "tts_runtime" / "old_engine.bin"
    legacy_engine_kept.parent.mkdir(parents=True, exist_ok=True)
    legacy_engine_kept.write_bytes(b"legacy-engine-weights")
    new_full = _make_release_fixture(
        tmp_path / "full_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
        extra_files={"runtime/app/new_feature.py": "new feature"},
    )
    flag = tmp_path / "merge_backup.flag"
    merged = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_root),
            "-UpgradeMergeSourceRoot",
            str(new_full),
            "-UpgradeMergeFlagFile",
            str(flag),
        ],
    )
    assert merged.returncode == 0, merged.stdout + merged.stderr
    assert flag.is_file()
    assert modified_launcher.read_text(encoding="utf-8") == "print('launch 0.9.0')\n"
    assert modified_skill.read_text(encoding="utf-8") == "# skill 0.9.0\n"
    assert (old_root / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    assert not (old_root / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert not (old_root / "runtime" / "app" / "stale_old.py").exists()
    assert not modified_old.exists()
    new_feature = old_root / "runtime" / "app" / "new_feature.py"
    assert new_feature.read_text(encoding="utf-8") == "new feature"
    assert (old_root / "runtime" / "python" / "python.exe").read_bytes() == b"python-0.9.0"
    assert custom_skill.read_text(encoding="utf-8") == "custom skill keep"
    assert custom_runtime.read_text(encoding="utf-8") == "custom runtime keep"
    assert custom_asset.read_text(encoding="utf-8") == "custom asset keep"
    assert python_user.read_text(encoding="utf-8") == "python user file"
    assert voice_file.read_bytes() == b"user-voice"
    assert legacy_exe_kept.read_bytes() == b"legacy-exe-do-not-delete"
    assert legacy_engine_kept.read_bytes() == b"legacy-engine-weights"
    backup = _latest_upgrade_backup(old_root)
    backup_files = backup / "files"
    assert (backup / "RESTORE.txt").is_file()
    assert (backup_files / "runtime" / "app" / "launch_app.py").read_text(encoding="utf-8") == (
        "print('user modified launcher')\n"
    )
    assert (backup_files / "skills" / "openvts-live" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "user modified skill\n"
    assert (backup_files / "runtime" / "app" / "modified_old.py").read_text(
        encoding="utf-8"
    ) == "user modified old official\n"
    assert not (backup_files / "runtime" / "app" / "stale_old.py").exists()
    assert not (backup_files / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert not (backup_files / "NakaLive.exe").exists()
    assert not list(old_root.rglob(".openvts-upgrade-*"))
    target_manifest = json.loads(
        (old_root / "runtime" / "app" / "release_files.json").read_text(encoding="utf-8")
    )
    assert "runtime/app/new_feature.py" in target_manifest["files"]
    assert "runtime/app/stale_old.py" not in target_manifest["files"]

    # Lite-style upgrade from a manifest-less old package: official same-name program
    # files are replaced normally without persistent backups, runtime/python and unknown
    # files are preserved, and stale wheels are removed without accumulating copies.
    old_lite = _make_release_fixture(
        tmp_path / "lite_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
        include_manifest=False,
    )
    (old_lite / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").write_bytes(b"old-wheel")
    (old_lite / "runtime" / "app" / "launch_app.py").write_text(
        "print('old lite modified')\n", encoding="utf-8"
    )
    (old_lite / "skills" / "openvts-live" / "SKILL.md").write_text(
        "old lite skill modified\n", encoding="utf-8"
    )
    old_unknown = old_lite / "runtime" / "app" / "stale_unknown.py"
    old_unknown.write_text("unknown old file", encoding="utf-8")
    prepared_python = old_lite / "runtime" / "python" / "prepared.exe"
    prepared_python.parent.mkdir(parents=True)
    prepared_python.write_bytes(b"prepared-runtime")
    prepared_user = old_lite / "runtime" / "python" / "user.txt"
    prepared_user.write_text("prepared user", encoding="utf-8")
    new_lite = _make_release_fixture(
        tmp_path / "lite_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    merged_lite = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_lite),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert merged_lite.returncode == 0, merged_lite.stdout + merged_lite.stderr
    assert prepared_python.read_bytes() == b"prepared-runtime"
    assert prepared_user.read_text(encoding="utf-8") == "prepared user"
    assert old_unknown.read_text(encoding="utf-8") == "unknown old file"
    assert not (old_lite / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert (old_lite / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    assert (old_lite / "runtime/app/launch_app.py").read_text(encoding="utf-8") == (
        "print('launch 0.9.0')\n"
    )
    assert (old_lite / "skills/openvts-live/SKILL.md").read_text(encoding="utf-8") == (
        "# skill 0.9.0\n"
    )
    assert (old_lite / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    assert custom_skill.exists()  # unrelated full fixture untouched
    backups_root = old_lite / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in backups_root.glob("upgrade-*") if path.is_dir()]
    assert not list(old_lite.rglob(".openvts-upgrade-*"))


def test_powershell_upgrade_merge_rejects_intermediate_junction(tmp_path: Path) -> None:
    old_root = _make_release_fixture(
        tmp_path / "junction_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    shutil.rmtree(old_root / "skills")
    external = tmp_path / "external_skills_shared"
    (external / "openvts-live").mkdir(parents=True)
    sentinel = external / "openvts-live" / "SKILL.md"
    sentinel.write_text("external sentinel", encoding="utf-8")
    if not _make_junction(old_root / "skills", external):
        pytest.skip("cannot create directory junction on this host")
    new_src = _make_release_fixture(
        tmp_path / "junction_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    result = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_root),
            "-UpgradeMergeSourceRoot",
            str(new_src),
        ],
    )
    assert result.returncode != 0
    assert sentinel.read_text(encoding="utf-8") == "external sentinel"
    assert (old_root / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.8.0')\n"


def test_powershell_upgrade_merge_failure_preserves_original_and_retries(
    tmp_path: Path,
) -> None:
    old_root = _make_release_fixture(
        tmp_path / "retry_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    modified_launcher = old_root / "runtime" / "app" / "launch_app.py"
    modified_launcher.write_text("print('user launcher before retry')\n", encoding="utf-8")
    new_src = _make_release_fixture(
        tmp_path / "retry_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    with _block_path_write(modified_launcher):
        failed = _run_storage_common_ps(
            tmp_path,
            [
                "-UpgradeMergeInstallRoot",
                str(old_root),
                "-UpgradeMergeSourceRoot",
                str(new_src),
            ],
        )
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert modified_launcher.read_text(encoding="utf-8") == (
            "print('user launcher before retry')\n"
        )
        backup = _latest_upgrade_backup(old_root)
        assert (backup / "files" / "runtime" / "app" / "launch_app.py").read_text(
            encoding="utf-8"
        ) == "print('user launcher before retry')\n"
        error_log = old_root / "data" / "runtime" / "upgrade-backups" / "upgrade-error.log"
        assert error_log.is_file()
        assert error_log.read_text(encoding="utf-8").strip()

    retried = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_root),
            "-UpgradeMergeSourceRoot",
            str(new_src),
        ],
    )
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert modified_launcher.read_text(encoding="utf-8") == "print('launch 0.9.0')\n"
    assert (old_root / "runtime" / "python" / "python.exe").read_bytes() == b"python-0.9.0"
    assert len(list((old_root / "data" / "runtime" / "upgrade-backups").glob("upgrade-*"))) >= 2


def test_powershell_upgrade_merge_stale_delete_failure_recovers_on_retry(
    tmp_path: Path,
) -> None:
    old_root = _make_release_fixture(
        tmp_path / "stale_retry_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
        extra_files={"runtime/app/stale_old.py": "stale from 0.8.0"},
    )
    stale = old_root / "runtime" / "app" / "stale_old.py"
    manifest_path = old_root / "runtime" / "app" / "release_files.json"
    old_manifest = manifest_path.read_bytes()
    new_src = _make_release_fixture(
        tmp_path / "stale_retry_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    args = [
        "-UpgradeMergeInstallRoot",
        str(old_root),
        "-UpgradeMergeSourceRoot",
        str(new_src),
    ]
    def _run_blocked() -> None:
        failed = _run_storage_common_ps(tmp_path, args)
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert manifest_path.read_bytes() == old_manifest
        assert stale.is_file()

    # Make the final stale-file delete step fail after new files and the executable
    # are already in place. Windows blocks deletion via an open no-delete-share handle;
    # POSIX uses a read-only parent directory after pre-staging new program files.
    if os.name == "nt":
        with open(stale, "rb"):
            _run_blocked()
    else:
        _stage_new_program_files(new_src, old_root)
        with _block_path_write(stale):
            _run_blocked()
    retried = _run_storage_common_ps(tmp_path, args)
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert not stale.exists()
    assert not (old_root / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert (old_root / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    target_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "runtime/app/stale_old.py" not in target_manifest["files"]
    assert target_manifest["version"] == "0.9.0"


def test_powershell_upgrade_merge_protects_entry_exe_and_skips_identical(
    tmp_path: Path,
) -> None:
    old_root = _make_release_fixture(
        tmp_path / "exe_old" / "OpenVTS-Live", "0.8.0", include_runtime_python=True
    )
    old_exe = old_root / "NakaLive.exe"
    old_exe.write_bytes(b"MZ-user-modified-exe")
    new_src = _make_release_fixture(
        tmp_path / "exe_new" / "OpenVTS-Live", "0.9.0", include_runtime_python=True
    )
    flag = tmp_path / "exe_backup.flag"
    args = [
        "-UpgradeMergeInstallRoot",
        str(old_root),
        "-UpgradeMergeSourceRoot",
        str(new_src),
        "-UpgradeMergeFlagFile",
        str(flag),
    ]
    merged = _run_storage_common_ps(tmp_path, args)
    assert merged.returncode == 0, merged.stdout + merged.stderr
    assert old_exe.read_bytes() == b"MZ-0.9.0"
    assert flag.is_file()
    backup = _latest_upgrade_backup(old_root)
    assert (backup / "files" / "NakaLive.exe").read_bytes() == b"MZ-user-modified-exe"
    restore = (backup / "RESTORE.txt").read_text(encoding="utf-8")
    assert "NakaLive.exe" in restore
    assert "files\\NakaLive.exe" in restore

    # Re-running with the now-identical entry must not create another backup.
    retried = _run_storage_common_ps(tmp_path, args)
    assert retried.returncode == 0, retried.stdout + retried.stderr
    backups = [
        path
        for path in (old_root / "data" / "runtime" / "upgrade-backups").glob("upgrade-*")
        if path.is_dir()
    ]
    assert len(backups) == 1

    # Old manifest missing but this is clearly an existing install's standard entry:
    # treat as a normal upgrade, with no persistent backup left behind.
    old_no_manifest = _make_release_fixture(
        tmp_path / "exe_old_no_manifest" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
        include_manifest=False,
    )
    old_nm_exe = old_no_manifest / "NakaLive.exe"
    assert old_nm_exe.read_bytes() == b"MZ-0.8.0"
    new_lite = _make_release_fixture(
        tmp_path / "exe_new_lite" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    no_manifest_merged = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_no_manifest),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert no_manifest_merged.returncode == 0, no_manifest_merged.stdout + no_manifest_merged.stderr
    assert old_nm_exe.read_bytes() == b"MZ-0.9.0"
    nm_backups = old_no_manifest / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in nm_backups.glob("upgrade-*") if path.is_dir()]
    assert not list(old_no_manifest.rglob(".openvts-upgrade-*"))

    # Old manifest present with an unmodified official entry: normal upgrade, no backup.
    old_official = _make_release_fixture(
        tmp_path / "exe_old_official" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    merged_official = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_official),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert merged_official.returncode == 0, merged_official.stdout + merged_official.stderr
    assert (old_official / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    official_backups = old_official / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in official_backups.glob("upgrade-*") if path.is_dir()]
    assert not list(old_official.rglob(".openvts-upgrade-*"))

    # Legacy manifest that predates entry-exe hashing is still treated as a normal
    # upgrade (no reliable modification evidence, standard old-install entry).
    legacy_manifest_root = _make_release_fixture(
        tmp_path / "exe_old_legacy_manifest" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    legacy_manifest_path = legacy_manifest_root / "runtime" / "app" / "release_files.json"
    legacy_manifest = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
    legacy_manifest["files"].pop("NakaLive.exe", None)
    legacy_manifest_path.write_text(json.dumps(legacy_manifest), encoding="utf-8")
    legacy_merged = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(legacy_manifest_root),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert legacy_merged.returncode == 0, legacy_merged.stdout + legacy_merged.stderr
    assert (legacy_manifest_root / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    legacy_backups = legacy_manifest_root / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in legacy_backups.glob("upgrade-*") if path.is_dir()]

    # An unrelated directory with a non-install NakaLive.exe is still protected.
    stray_root = tmp_path / "stray_target" / "OpenVTS-Live"
    stray_root.mkdir(parents=True)
    stray_exe = stray_root / "NakaLive.exe"
    stray_exe.write_bytes(b"MZ-unrelated-custom-entry")
    stray_merged = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(stray_root),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert stray_merged.returncode == 0, stray_merged.stdout + stray_merged.stderr
    assert stray_exe.read_bytes() == b"MZ-0.9.0"
    stray_backup = _latest_upgrade_backup(stray_root)
    assert (
        stray_backup / "files" / "NakaLive.exe"
    ).read_bytes() == b"MZ-unrelated-custom-entry"


def test_powershell_upgrade_merge_repeated_normal_upgrades_accumulate_no_backups(
    tmp_path: Path,
) -> None:
    install_root = _make_release_fixture(
        tmp_path / "multi_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
        extra_files={"runtime/app/old_only.py": "old only"},
    )
    user_note = install_root / "skills" / "user-note.md"
    user_note.write_text("keep across upgrades", encoding="utf-8")
    unknown_ext = install_root / "runtime" / "app" / "notes.xyz"
    unknown_ext.write_text("keep unknown extension", encoding="utf-8")
    for version in ("0.9.0", "1.0.0", "1.1.0"):
        source_root = _make_release_fixture(
            tmp_path / f"multi_src_{version.replace('.', '_')}" / "OpenVTS-Live",
            version,
            include_runtime_python=True,
            extra_files={f"runtime/app/feature_{version.replace('.', '_')}.py": version},
        )
        merged = _run_storage_common_ps(
            tmp_path,
            [
                "-UpgradeMergeInstallRoot",
                str(install_root),
                "-UpgradeMergeSourceRoot",
                str(source_root),
            ],
        )
        assert merged.returncode == 0, merged.stdout + merged.stderr
        assert (install_root / "NakaLive.exe").read_bytes() == f"MZ-{version}".encode()
        assert (install_root / "runtime/app/launch_app.py").read_text(
            encoding="utf-8"
        ) == f"print('launch {version}')\n"
        if version == "0.9.0":
            assert not (install_root / "runtime/app/old_only.py").exists()
        backup_root = install_root / "data" / "runtime" / "upgrade-backups"
        assert not [path for path in backup_root.glob("upgrade-*") if path.is_dir()]
        assert not list(install_root.rglob(".openvts-upgrade-*"))
        assert user_note.read_text(encoding="utf-8") == "keep across upgrades"
        assert unknown_ext.read_text(encoding="utf-8") == "keep unknown extension"
    manifest = json.loads(
        (install_root / "runtime/app/release_files.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == "1.1.0"
    assert "NakaLive.exe" in manifest["files"]


def test_powershell_upgrade_merge_entry_replace_failure_keeps_original_and_retries(
    tmp_path: Path,
) -> None:
    old_root = _make_release_fixture(
        tmp_path / "exe_fail_old" / "OpenVTS-Live", "0.8.0", include_runtime_python=True
    )
    old_exe = old_root / "NakaLive.exe"
    old_exe.write_bytes(b"MZ-custom-exe-before-failure")
    new_src = _make_release_fixture(
        tmp_path / "exe_fail_new" / "OpenVTS-Live", "0.9.0", include_runtime_python=True
    )
    args = [
        "-UpgradeMergeInstallRoot",
        str(old_root),
        "-UpgradeMergeSourceRoot",
        str(new_src),
    ]
    with _block_path_write(old_exe):
        failed = _run_storage_common_ps(tmp_path, args)
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert old_exe.read_bytes() == b"MZ-custom-exe-before-failure"
        backup = _latest_upgrade_backup(old_root)
        saved_exe = backup / "files" / "NakaLive.exe"
        assert saved_exe.read_bytes() == b"MZ-custom-exe-before-failure"
        assert (backup / "RESTORE.txt").is_file()
        assert not list(old_root.rglob(".openvts-upgrade-*"))
    retried = _run_storage_common_ps(tmp_path, args)
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert old_exe.read_bytes() == b"MZ-0.9.0"
    assert not list(old_root.rglob(".openvts-upgrade-*"))

    # Official (unmodified) entry replacement failure keeps the original without
    # creating a persistent backup; clearing the obstacle lets retry succeed cleanly.
    official_root = _make_release_fixture(
        tmp_path / "exe_fail_official_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    official_exe = official_root / "NakaLive.exe"
    official_src = _make_release_fixture(
        tmp_path / "exe_fail_official_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    official_args = [
        "-UpgradeMergeInstallRoot",
        str(official_root),
        "-UpgradeMergeSourceRoot",
        str(official_src),
    ]
    with _block_path_write(official_exe):
        official_failed = _run_storage_common_ps(tmp_path, official_args)
        assert official_failed.returncode == 1, (
            official_failed.stdout + official_failed.stderr
        )
        assert official_exe.read_bytes() == b"MZ-0.8.0"
        official_backups = official_root / "data" / "runtime" / "upgrade-backups"
        assert not [path for path in official_backups.glob("upgrade-*") if path.is_dir()]
        assert (official_backups / "upgrade-error.log").is_file()
        assert not list(official_root.rglob(".openvts-upgrade-*"))
    official_retried = _run_storage_common_ps(tmp_path, official_args)
    assert official_retried.returncode == 0, (
        official_retried.stdout + official_retried.stderr
    )
    assert official_exe.read_bytes() == b"MZ-0.9.0"
    official_backups = official_root / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in official_backups.glob("upgrade-*") if path.is_dir()]
    assert not list(official_root.rglob(".openvts-upgrade-*"))


def test_powershell_upgrade_merge_directory_file_conflicts_backed_up(tmp_path: Path) -> None:
    old_root = _make_release_fixture(
        tmp_path / "dir_conflict_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
        extra_files={"runtime/app/legacy-slot": "legacy official slot"},
    )
    user_slot = old_root / "runtime" / "app" / "user-slot"
    user_slot.write_text("user slot file", encoding="utf-8")
    reverse_dir = old_root / "runtime" / "app" / "new_feature.py"
    reverse_dir.mkdir()
    (reverse_dir / "keep.txt").write_text("user dir data", encoding="utf-8")
    new_src = _make_release_fixture(
        tmp_path / "dir_conflict_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
        extra_files={
            "runtime/app/user-slot/newmod.py": "new module",
            "runtime/app/legacy-slot/newmod.py": "legacy new module",
            "runtime/app/new_feature.py": "new feature file",
        },
    )
    flag = tmp_path / "dir_conflict.flag"
    merged = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_root),
            "-UpgradeMergeSourceRoot",
            str(new_src),
            "-UpgradeMergeFlagFile",
            str(flag),
        ],
    )
    assert merged.returncode == 0, merged.stdout + merged.stderr
    assert flag.is_file()
    assert (
        old_root / "runtime/app/user-slot/newmod.py"
    ).read_text(encoding="utf-8") == "new module"
    assert (
        old_root / "runtime/app/legacy-slot/newmod.py"
    ).read_text(encoding="utf-8") == "legacy new module"
    assert (old_root / "runtime/app/new_feature.py").is_file()
    assert (
        old_root / "runtime/app/new_feature.py"
    ).read_text(encoding="utf-8") == "new feature file"
    backup_files = _latest_upgrade_backup(old_root) / "files"
    assert (backup_files / "runtime/app/user-slot").read_text(encoding="utf-8") == "user slot file"
    assert (
        backup_files / "runtime/app/legacy-slot"
    ).read_text(encoding="utf-8") == "legacy official slot"
    assert (
        backup_files / "runtime/app/new_feature.py/keep.txt"
    ).read_text(encoding="utf-8") == "user dir data"
    assert not (backup_files / "NakaLive.exe").exists()
    restore = (backup_files.parent / "RESTORE.txt").read_text(encoding="utf-8")
    for rel in ("runtime/app/user-slot", "runtime/app/legacy-slot", "runtime/app/new_feature.py"):
        assert rel in restore
    manifest = json.loads((old_root / "runtime/app/release_files.json").read_text(encoding="utf-8"))
    assert "runtime/app/user-slot/newmod.py" in manifest["files"]
    assert "runtime/app/legacy-slot/newmod.py" in manifest["files"]
    assert "runtime/app/new_feature.py" in manifest["files"]
    assert not list(old_root.rglob(".openvts-upgrade-*"))

    # Reverse root-entry conflict: a directory named NakaLive.exe becomes a file.
    exe_dir_old = _make_release_fixture(
        tmp_path / "dir_conflict_exe_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    exe_path = exe_dir_old / "NakaLive.exe"
    exe_path.unlink()
    exe_path.mkdir()
    (exe_path / "keep.txt").write_text("old exe dir data", encoding="utf-8")
    new_lite = _make_release_fixture(
        tmp_path / "dir_conflict_exe_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    exe_conflict = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(exe_dir_old),
            "-UpgradeMergeSourceRoot",
            str(new_lite),
        ],
    )
    assert exe_conflict.returncode == 0, exe_conflict.stdout + exe_conflict.stderr
    assert exe_path.is_file()
    assert exe_path.read_bytes() == b"MZ-0.9.0"
    exe_backup = _latest_upgrade_backup(exe_dir_old)
    assert (
        exe_backup / "files" / "NakaLive.exe" / "keep.txt"
    ).read_text(encoding="utf-8") == "old exe dir data"
    assert "NakaLive.exe" in (exe_backup / "RESTORE.txt").read_text(encoding="utf-8")


def test_powershell_upgrade_merge_backup_failure_before_modification_reports_path(
    tmp_path: Path,
) -> None:
    old_root = _make_release_fixture(
        tmp_path / "backup_fail_old" / "OpenVTS-Live", "0.8.0", include_runtime_python=True
    )
    modified_launcher = old_root / "runtime" / "app" / "launch_app.py"
    modified_launcher.write_text("print('user launch before failure')\n", encoding="utf-8")
    locked_slot = old_root / "runtime" / "app" / "locked-slot"
    locked_slot.write_text("locked slot file", encoding="utf-8")
    new_src = _make_release_fixture(
        tmp_path / "backup_fail_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
        extra_files={"runtime/app/locked-slot/newmod.py": "new module after retry"},
    )
    args = [
        "-UpgradeMergeInstallRoot",
        str(old_root),
        "-UpgradeMergeSourceRoot",
        str(new_src),
    ]
    with _block_path_rename(locked_slot):
        failed = _run_storage_common_ps(tmp_path, args)
        assert failed.returncode == 1, failed.stdout + failed.stderr
        assert modified_launcher.read_text(
            encoding="utf-8"
        ) == "print('user launch before failure')\n"
        assert locked_slot.is_file()
        assert locked_slot.read_text(encoding="utf-8") == "locked slot file"
        assert (old_root / "NakaLive.exe").read_bytes() == b"MZ-0.8.0"
        assert not list(old_root.rglob(".openvts-upgrade-*"))
        backup = _latest_upgrade_backup(old_root)
        saved_launcher = backup / "files" / "runtime" / "app" / "launch_app.py"
        assert saved_launcher.read_text(encoding="utf-8") == "print('user launch before failure')\n"
        assert not (backup / "files" / "NakaLive.exe").exists()
        failed_backup_slot = backup / "files" / "runtime" / "app" / "locked-slot"
        if failed_backup_slot.exists():
            # POSIX PowerShell may leave a copy behind after a failed move; the
            # original must still be intact and any partial copy must match exactly.
            assert failed_backup_slot.is_file()
            assert failed_backup_slot.read_bytes() == locked_slot.read_bytes()
        # Failure happened before the copy phase: no new official files were applied.
        assert (old_root / "runtime/app/openvts_live-0.8.0-py3-none-any.whl").is_file()
        assert not (old_root / "runtime/app/openvts_live-0.9.0-py3-none-any.whl").exists()
        assert (old_root / "runtime/python/python.exe").read_bytes() == b"python-0.8.0"
        restore = (backup / "RESTORE.txt").read_text(encoding="utf-8")
        assert "runtime/app/launch_app.py" in restore
        error_text = (
            old_root / "data" / "runtime" / "upgrade-backups" / "upgrade-error.log"
        ).read_text(encoding="utf-8")
        assert "locked-slot" in error_text
        assert "RESTORE" in error_text or "恢复" in error_text

    retried = _run_storage_common_ps(tmp_path, args)
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert modified_launcher.read_text(encoding="utf-8") == "print('launch 0.9.0')\n"
    assert (
        old_root / "runtime/app/locked-slot/newmod.py"
    ).read_text(encoding="utf-8") == "new module after retry"
    latest = _latest_upgrade_backup(old_root)
    assert (
        latest / "files" / "runtime" / "app" / "locked-slot"
    ).read_text(encoding="utf-8") == "locked slot file"
    assert "runtime/app/locked-slot" in (latest / "RESTORE.txt").read_text(encoding="utf-8")
    assert not list(old_root.rglob(".openvts-upgrade-*"))


def test_powershell_upgrade_merge_rejects_entry_junction(tmp_path: Path) -> None:
    old_root = _make_release_fixture(
        tmp_path / "entry_junction_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    (old_root / "NakaLive.exe").unlink()
    external = tmp_path / "external_entry"
    external.mkdir()
    sentinel = external / "keep.bin"
    sentinel.write_bytes(b"external entry data")
    if not _make_junction(old_root / "NakaLive.exe", external):
        pytest.skip("cannot create directory junction on this host")
    new_src = _make_release_fixture(
        tmp_path / "entry_junction_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    result = _run_storage_common_ps(
        tmp_path,
        [
            "-UpgradeMergeInstallRoot",
            str(old_root),
            "-UpgradeMergeSourceRoot",
            str(new_src),
        ],
    )
    assert result.returncode != 0
    assert sentinel.read_bytes() == b"external entry data"
    assert (old_root / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.8.0')\n"
    assert list(external.iterdir()) == [sentinel]


def test_powershell_uninstall_remove_program_files_manifest_aware(tmp_path: Path) -> None:
    full = _make_release_fixture(
        tmp_path / "uninstall_full" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    modified = full / "runtime" / "app" / "launch_app.py"
    modified.write_text("user modified launcher", encoding="utf-8")
    custom = full / "skills" / "custom-skill.md"
    custom.write_text("custom skill", encoding="utf-8")
    voice = full / "data" / "voices" / "keep.wav"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"voice")
    removed = _run_storage_common_ps(
        tmp_path, ["-UninstallRemoveProgramRoot", str(full)]
    )
    assert removed.returncode == 3, removed.stdout + removed.stderr
    assert modified.read_text(encoding="utf-8") == "user modified launcher"
    assert custom.read_text(encoding="utf-8") == "custom skill"
    assert voice.read_bytes() == b"voice"
    assert not (full / "runtime" / "app" / "release_manifest.json").exists()
    assert not (full / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").exists()
    assert not (full / "runtime" / "python" / "python.exe").exists()
    assert not (full / "runtime" / "app" / "release_files.json").exists()

    # A manifest-clean install is fully removed except preserved data.
    clean = _make_release_fixture(
        tmp_path / "uninstall_clean" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
    )
    (clean / "data" / "voices").mkdir(parents=True)
    (clean / "data" / "voices" / "keep.wav").write_bytes(b"voice")
    clean_removed = _run_storage_common_ps(
        tmp_path, ["-UninstallRemoveProgramRoot", str(clean)]
    )
    assert clean_removed.returncode == 0, clean_removed.stdout + clean_removed.stderr
    assert not (clean / "runtime" / "app" / "launch_app.py").exists()
    assert not (clean / "skills" / "openvts-live" / "SKILL.md").exists()
    assert (clean / "data" / "voices" / "keep.wav").read_bytes() == b"voice"

    # Old package without manifest: conservative keep, no recursive delete.
    old = _make_release_fixture(
        tmp_path / "uninstall_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
        include_manifest=False,
    )
    old_result = _run_storage_common_ps(
        tmp_path, ["-UninstallRemoveProgramRoot", str(old)]
    )
    assert old_result.returncode == 3
    assert (old / "runtime" / "app" / "launch_app.py").is_file()
    assert (old / "skills" / "openvts-live" / "SKILL.md").is_file()

    # Junction inside skills must not be followed when removing program files.
    linked = _make_release_fixture(
        tmp_path / "uninstall_linked" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    shutil.rmtree(linked / "skills")
    external = tmp_path / "external_uninstall_skills"
    (external / "openvts-live").mkdir(parents=True)
    sentinel = external / "openvts-live" / "SKILL.md"
    sentinel.write_text("external sentinel", encoding="utf-8")
    if not _make_junction(linked / "skills", external):
        pytest.skip("cannot create directory junction on this host")
    linked_result = _run_storage_common_ps(
        tmp_path, ["-UninstallRemoveProgramRoot", str(linked)]
    )
    assert linked_result.returncode == 3
    assert sentinel.read_text(encoding="utf-8") == "external sentinel"


def _run_upgrade_nsis_probe(
    tmp_path: Path,
    *,
    source_root: Path,
    target_root: Path,
    lite: bool,
    marker: Path,
) -> subprocess.CompletedProcess[str]:
    if os.name != "nt":
        pytest.skip("Windows NSIS probe only")
    builder = _load_module(
        "openvts_upgrade_probe_builder", ROOT / "scripts" / "build_windows_release.py"
    )
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("makensis not installed")
    nsi_text = (ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi").read_text(
        encoding="utf-8-sig"
    )

    def _extract(start_token: str, end_token: str) -> str:
        start = nsi_text.index(start_token)
        end = nsi_text.index(end_token, start) + len(end_token)
        return nsi_text[start:end]

    path_check = _extract("Function CheckInstallPathNoReparse", "FunctionEnd")
    upgrade_macro = _extract("!macro OpenVtsUpgradePayload", "!macroend")
    probe_dir = tmp_path / f"probe_{'lite' if lite else 'full'}_{time.time_ns()}"
    probe_dir.mkdir(parents=True)
    probe_nsi = probe_dir / "upgrade_probe.nsi"
    setup_exe = probe_dir / "upgrade_probe_setup.exe"
    source_lit = str(source_root).replace("'", "''")
    lines = [
        "Unicode true",
        f'OutFile "{setup_exe}"',
        f'InstallDir "{target_root}"',
        "RequestExecutionLevel user",
        '!include "LogicLib.nsh"',
        '!include "FileFunc.nsh"',
        "!insertmacro GetParent",
        '!define PRODUCT_EXE_NAME "NakaLive.exe"',
        "Var UpgradeStageDir",
        path_check,
        upgrade_macro,
        'Section "UpgradeProbe"',
        "  Call CheckInstallPathNoReparse",
        "  !insertmacro OpenVtsUpgradePayload",
        '  ReadEnvStr $0 "OPENVTS_PROBE_RESULT"',
        '  FileOpen $1 "$0" w',
        '  FileWrite $1 "OK"',
        "  FileClose $1",
        "SectionEnd",
        "",
    ]
    probe_nsi.write_text("\n".join(lines), encoding="utf-8-sig")
    defines = [f"/DSOURCE_DIR={source_lit}"]
    if lite:
        defines.append("/DLITE_BUILD=1")
    compile_result = subprocess.run(
        [str(makensis), "/V2", *defines, str(probe_nsi)],
        cwd=probe_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert compile_result.returncode == 0, compile_result.stdout + compile_result.stderr
    env = dict(os.environ)
    env["OPENVTS_PROBE_RESULT"] = str(marker)
    try:
        return subprocess.run(
            [str(setup_exe), "/S"],
            cwd=probe_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"silent NSIS upgrade probe hung: {exc}")


def test_nsis_upgrade_probe_actual_full_lite_conflicts_and_junction(tmp_path: Path) -> None:
    # Full upgrade through the real NSIS staging/merge macro.
    full_old = _make_release_fixture(
        tmp_path / "probe_full_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
        extra_files={"runtime/app/stale_old.py": "old stale official"},
    )
    (full_old / "NakaLive.exe").write_bytes(b"MZ-probe-user-exe-full")
    (full_old / "runtime" / "app" / "launch_app.py").write_text(
        "print('probe user modified')\n", encoding="utf-8"
    )
    custom_skill = full_old / "skills" / "custom-user.md"
    custom_skill.write_text("custom skill keep", encoding="utf-8")
    custom_python = full_old / "runtime" / "python" / "user-keep.txt"
    custom_python.write_text("python user keep", encoding="utf-8")
    voice = full_old / "data" / "voices" / "keep.wav"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"voice")
    full_new = _make_release_fixture(
        tmp_path / "probe_full_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
        extra_files={"runtime/app/new_feature.py": "new feature"},
    )
    marker_full = tmp_path / "probe_full_ok.txt"
    result_full = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=full_new,
        target_root=full_old,
        lite=False,
        marker=marker_full,
    )
    assert result_full.returncode == 0, result_full.stdout + result_full.stderr
    assert marker_full.read_text(encoding="utf-8") == "OK"
    assert (full_old / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.9.0')\n"
    assert not (full_old / "runtime" / "app" / "stale_old.py").exists()
    assert not (full_old / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert (full_old / "runtime" / "app" / "new_feature.py").is_file()
    assert (full_old / "runtime" / "python" / "python.exe").read_bytes() == b"python-0.9.0"
    assert custom_skill.read_text(encoding="utf-8") == "custom skill keep"
    assert custom_python.read_text(encoding="utf-8") == "python user keep"
    assert voice.read_bytes() == b"voice"
    assert (full_old / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    assert not list(full_old.glob("*.ovtsstage"))
    backup = _latest_upgrade_backup(full_old)
    assert (backup / "files" / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('probe user modified')\n"
    assert (backup / "files" / "NakaLive.exe").read_bytes() == b"MZ-probe-user-exe-full"
    assert "NakaLive.exe" in (backup / "RESTORE.txt").read_text(encoding="utf-8")
    assert (backup / "RESTORE.txt").is_file()

    # Lite upgrade with old manifest-less content and prepared runtime/python.
    lite_old = _make_release_fixture(
        tmp_path / "probe_lite_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
        include_manifest=False,
    )
    (lite_old / "runtime" / "python").mkdir(parents=True)
    prepared = lite_old / "runtime" / "python" / "prepared.exe"
    prepared.write_bytes(b"prepared-python")
    (lite_old / "runtime" / "app" / "launch_app.py").write_text(
        "print('lite modified')\n", encoding="utf-8"
    )
    lite_custom = lite_old / "runtime" / "app" / "custom.py"
    lite_custom.write_text("custom", encoding="utf-8")
    (lite_old / "runtime" / "app" / "lite-slot").write_text("lite old slot", encoding="utf-8")
    lite_feature_dir = lite_old / "runtime" / "app" / "lite-feature.py"
    lite_feature_dir.mkdir()
    (lite_feature_dir / "keep.txt").write_text("lite dir keep", encoding="utf-8")
    lite_new = _make_release_fixture(
        tmp_path / "probe_lite_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
        extra_files={
            "runtime/app/lite-slot/newmod.py": "lite nested module",
            "runtime/app/lite-feature.py": "lite feature file",
        },
    )
    marker_lite = tmp_path / "probe_lite_ok.txt"
    result_lite = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=lite_new,
        target_root=lite_old,
        lite=True,
        marker=marker_lite,
    )
    assert result_lite.returncode == 0, result_lite.stdout + result_lite.stderr
    assert marker_lite.read_text(encoding="utf-8") == "OK"
    assert prepared.read_bytes() == b"prepared-python"
    assert lite_custom.read_text(encoding="utf-8") == "custom"
    assert (lite_old / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    assert not (lite_old / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert (lite_old / "runtime/app/lite-slot/newmod.py").read_text(
        encoding="utf-8"
    ) == "lite nested module"
    assert (lite_old / "runtime/app/lite-feature.py").is_file()
    assert (lite_old / "runtime/app/lite-feature.py").read_text(
        encoding="utf-8"
    ) == "lite feature file"
    assert (lite_old / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    assert (lite_old / "runtime/app/launch_app.py").read_text(encoding="utf-8") == (
        "print('launch 0.9.0')\n"
    )
    lite_backup = _latest_upgrade_backup(lite_old)
    assert (lite_backup / "files" / "runtime" / "app" / "lite-slot").read_text(
        encoding="utf-8"
    ) == "lite old slot"
    assert (
        lite_backup / "files" / "runtime" / "app" / "lite-feature.py" / "keep.txt"
    ).read_text(encoding="utf-8") == "lite dir keep"
    assert not (lite_backup / "files" / "NakaLive.exe").exists()
    assert not (lite_backup / "files" / "runtime" / "app" / "launch_app.py").exists()
    lite_restore = (lite_backup / "RESTORE.txt").read_text(encoding="utf-8")
    for rel in ("runtime/app/lite-slot", "runtime/app/lite-feature.py"):
        assert rel in lite_restore
    assert "NakaLive.exe" not in lite_restore
    assert not list(lite_old.rglob(".openvts-upgrade-*"))

    # Junction in skills: helper preflight aborts before any change; external stays intact.
    junction_old = _make_release_fixture(
        tmp_path / "probe_junction_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    shutil.rmtree(junction_old / "skills")
    external = tmp_path / "probe_external_skills"
    (external / "openvts-live").mkdir(parents=True)
    sentinel = external / "openvts-live" / "SKILL.md"
    sentinel.write_text("external", encoding="utf-8")
    if not _make_junction(junction_old / "skills", external):
        pytest.skip("cannot create directory junction on this host")
    marker_junction = tmp_path / "probe_junction_ok.txt"
    result_junction = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=lite_new,
        target_root=junction_old,
        lite=True,
        marker=marker_junction,
    )
    assert result_junction.returncode != 0
    assert not marker_junction.exists()
    assert sentinel.read_text(encoding="utf-8") == "external"
    assert (junction_old / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.8.0')\n"


def test_nsis_upgrade_probe_cross_drive_target_with_existing_content(tmp_path: Path) -> None:
    # Full cross-drive upgrade into a target that already has an older install copy,
    # user files and conflicts.  The old source install must remain untouched.
    old_source = _make_release_fixture(
        tmp_path / "cross_full_old_source" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    old_source_voice = old_source / "data" / "voices" / "old-source.wav"
    old_source_voice.parent.mkdir(parents=True)
    old_source_voice.write_bytes(b"old-source-voice")
    full_target = _make_release_fixture(
        tmp_path / "cross_full_target" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    (full_target / "NakaLive.exe").write_bytes(b"MZ-cross-user-exe")
    (full_target / "runtime" / "app" / "launch_app.py").write_text(
        "print('target modified')\n", encoding="utf-8"
    )
    (full_target / "runtime" / "app" / "user-slot").write_text(
        "cross user slot", encoding="utf-8"
    )
    cross_reverse_dir = full_target / "runtime" / "app" / "new_feature.py"
    cross_reverse_dir.mkdir()
    (cross_reverse_dir / "keep.txt").write_text("cross dir keep", encoding="utf-8")
    target_voice = full_target / "data" / "voices" / "keep.wav"
    target_voice.parent.mkdir(parents=True)
    target_voice.write_bytes(b"target-voice")
    target_notes = full_target / "my-notes.txt"
    target_notes.write_text("personal notes", encoding="utf-8")
    target_custom = full_target / "runtime" / "app" / "my_tool.py"
    target_custom.write_text("print('my tool')\n", encoding="utf-8")
    new_full = _make_release_fixture(
        tmp_path / "cross_full_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=True,
        extra_files={
            "runtime/app/new_feature.py": "new feature",
            "runtime/app/user-slot/newmod.py": "cross nested module",
        },
    )
    marker_full = tmp_path / "cross_full_ok.txt"
    full_result = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=new_full,
        target_root=full_target,
        lite=False,
        marker=marker_full,
    )
    assert full_result.returncode == 0, full_result.stdout + full_result.stderr
    assert marker_full.read_text(encoding="utf-8") == "OK"
    assert (full_target / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.9.0')\n"
    assert (full_target / "runtime" / "app" / "new_feature.py").is_file()
    assert (full_target / "runtime" / "app" / "user-slot" / "newmod.py").read_text(
        encoding="utf-8"
    ) == "cross nested module"
    assert (full_target / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    assert (full_target / "runtime" / "app" / "my_tool.py").read_text(
        encoding="utf-8"
    ) == "print('my tool')\n"
    assert not (full_target / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").exists()
    assert (full_target / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    assert target_voice.read_bytes() == b"target-voice"
    assert target_notes.read_text(encoding="utf-8") == "personal notes"
    assert not list(full_target.glob("*.ovtsstage"))
    backup = _latest_upgrade_backup(full_target)
    assert (backup / "files" / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('target modified')\n"
    assert (backup / "files" / "NakaLive.exe").read_bytes() == b"MZ-cross-user-exe"
    assert (backup / "files" / "runtime" / "app" / "user-slot").read_text(
        encoding="utf-8"
    ) == "cross user slot"
    assert (
        backup / "files" / "runtime" / "app" / "new_feature.py" / "keep.txt"
    ).read_text(encoding="utf-8") == "cross dir keep"
    restore = (backup / "RESTORE.txt").read_text(encoding="utf-8")
    for rel in ("NakaLive.exe", "runtime/app/user-slot", "runtime/app/new_feature.py"):
        assert rel in restore
    assert (old_source / "runtime" / "app" / "launch_app.py").read_text(
        encoding="utf-8"
    ) == "print('launch 0.8.0')\n"
    assert (old_source / "NakaLive.exe").read_bytes() == b"MZ-0.8.0"
    assert (old_source / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl").is_file()
    assert old_source_voice.read_bytes() == b"old-source-voice"

    # Lite cross-drive upgrade into a directory without any old manifest: prepared
    # runtime, unknown files and user files must survive; conflicts are backed up.
    lite_target = tmp_path / "cross_lite_target" / "OpenVTS-Live"
    (lite_target / "runtime" / "app").mkdir(parents=True)
    (lite_target / "runtime" / "python").mkdir(parents=True)
    (lite_target / "skills" / "openvts-live").mkdir(parents=True)
    (lite_target / "data" / "voices").mkdir(parents=True)
    (lite_target / "runtime" / "app" / "launch_app.py").write_text(
        "print('lite target modified')\n", encoding="utf-8"
    )
    lite_custom = lite_target / "runtime" / "app" / "custom.py"
    lite_custom.write_text("custom keep", encoding="utf-8")
    lite_python = lite_target / "runtime" / "python" / "prepared.exe"
    lite_python.write_bytes(b"prepared-python")
    lite_voice = lite_target / "data" / "voices" / "keep.wav"
    lite_voice.write_bytes(b"lite-voice")
    lite_stale_wheel = lite_target / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl"
    lite_stale_wheel.write_bytes(b"stale-wheel")
    (lite_target / "runtime" / "app" / "lite-slot").write_text(
        "lite target slot", encoding="utf-8"
    )
    new_lite = _make_release_fixture(
        tmp_path / "cross_lite_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
        extra_files={"runtime/app/lite-slot/newmod.py": "lite target nested"},
    )
    marker_lite = tmp_path / "cross_lite_ok.txt"
    lite_result = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=new_lite,
        target_root=lite_target,
        lite=True,
        marker=marker_lite,
    )
    assert lite_result.returncode == 0, lite_result.stdout + lite_result.stderr
    assert marker_lite.read_text(encoding="utf-8") == "OK"
    assert lite_python.read_bytes() == b"prepared-python"
    assert lite_custom.read_text(encoding="utf-8") == "custom keep"
    assert lite_voice.read_bytes() == b"lite-voice"
    assert not lite_stale_wheel.exists()
    assert (lite_target / "runtime" / "app" / "openvts_live-0.9.0-py3-none-any.whl").is_file()
    assert (lite_target / "runtime" / "app" / "lite-slot" / "newmod.py").read_text(
        encoding="utf-8"
    ) == "lite target nested"
    assert (lite_target / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    assert (lite_target / "runtime/app/launch_app.py").read_text(encoding="utf-8") == (
        "print('launch 0.9.0')\n"
    )
    lite_backup = _latest_upgrade_backup(lite_target)
    assert not (
        lite_backup / "files" / "runtime" / "app" / "openvts_live-0.8.0-py3-none-any.whl"
    ).exists()
    assert not (lite_backup / "files" / "runtime" / "app" / "launch_app.py").exists()
    assert not (lite_backup / "files" / "NakaLive.exe").exists()
    assert (lite_backup / "files" / "runtime" / "app" / "lite-slot").read_text(
        encoding="utf-8"
    ) == "lite target slot"
    lite_restore = (lite_backup / "RESTORE.txt").read_text(encoding="utf-8")
    assert "runtime/app/lite-slot" in lite_restore
    assert "openvts_live-0.8.0-py3-none-any.whl" not in lite_restore
    assert "NakaLive.exe" not in lite_restore
    assert not list(lite_target.rglob(".openvts-upgrade-*"))


def test_nsis_upgrade_probe_repeated_normal_upgrades_accumulate_no_backups(
    tmp_path: Path,
) -> None:
    full_root = _make_release_fixture(
        tmp_path / "repeat_full_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=True,
    )
    for version in ("0.9.0", "1.0.0"):
        tag = version.replace(".", "_")
        source_root = _make_release_fixture(
            tmp_path / f"repeat_full_{tag}" / "OpenVTS-Live",
            version,
            include_runtime_python=True,
            extra_files={f"runtime/app/feature_{tag}.py": version},
        )
        marker = tmp_path / f"repeat_full_{tag}.ok"
        result = _run_upgrade_nsis_probe(
            tmp_path,
            source_root=source_root,
            target_root=full_root,
            lite=False,
            marker=marker,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert marker.read_text(encoding="utf-8") == "OK"
        assert (full_root / "NakaLive.exe").read_bytes() == f"MZ-{version}".encode()
        assert (full_root / "runtime/app/launch_app.py").read_text(
            encoding="utf-8"
        ) == f"print('launch {version}')\n"
    full_backups = full_root / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in full_backups.glob("upgrade-*") if path.is_dir()]
    assert not list(full_root.rglob(".openvts-upgrade-*"))
    assert not list(full_root.glob("*.ovtsstage"))

    lite_root = _make_release_fixture(
        tmp_path / "repeat_lite_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
        include_manifest=False,
    )
    (lite_root / "runtime" / "python").mkdir(parents=True)
    (lite_root / "runtime" / "python" / "prepared.exe").write_bytes(b"prepared")
    custom_tool = lite_root / "runtime" / "app" / "custom-user-tool.py"
    custom_tool.write_text("keep custom tool", encoding="utf-8")
    for version in ("0.9.0", "1.0.0"):
        tag = version.replace(".", "_")
        source_root = _make_release_fixture(
            tmp_path / f"repeat_lite_{tag}" / "OpenVTS-Live",
            version,
            include_runtime_python=False,
        )
        marker = tmp_path / f"repeat_lite_{tag}.ok"
        result = _run_upgrade_nsis_probe(
            tmp_path,
            source_root=source_root,
            target_root=lite_root,
            lite=True,
            marker=marker,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert marker.read_text(encoding="utf-8") == "OK"
        assert (lite_root / "NakaLive.exe").read_bytes() == f"MZ-{version}".encode()
        assert custom_tool.read_text(encoding="utf-8") == "keep custom tool"
        assert (lite_root / "runtime/python/prepared.exe").read_bytes() == b"prepared"
    lite_backups = lite_root / "data" / "runtime" / "upgrade-backups"
    assert not [path for path in lite_backups.glob("upgrade-*") if path.is_dir()]
    assert not list(lite_root.rglob(".openvts-upgrade-*"))
    assert not list(lite_root.glob("*.ovtsstage"))


def test_nsis_upgrade_probe_backup_failure_then_retry_succeeds(tmp_path: Path) -> None:
    old_root = _make_release_fixture(
        tmp_path / "probe_locked_old" / "OpenVTS-Live",
        "0.8.0",
        include_runtime_python=False,
    )
    locked = old_root / "runtime" / "app" / "locked-slot"
    locked.write_text("locked probe slot", encoding="utf-8")
    new_lite = _make_release_fixture(
        tmp_path / "probe_locked_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
        extra_files={"runtime/app/locked-slot/newmod.py": "unlocked module"},
    )
    marker = tmp_path / "probe_locked_ok.txt"
    with open(locked, "rb"):
        failed = _run_upgrade_nsis_probe(
            tmp_path,
            source_root=new_lite,
            target_root=old_root,
            lite=True,
            marker=marker,
        )
        assert failed.returncode != 0
        assert not marker.exists()
        assert locked.is_file()
        assert locked.read_text(encoding="utf-8") == "locked probe slot"
        assert not (old_root / "runtime" / "app" / "locked-slot" / "newmod.py").exists()
        assert (old_root / "NakaLive.exe").read_bytes() == b"MZ-0.8.0"
        error_text = (
            old_root / "data" / "runtime" / "upgrade-backups" / "upgrade-error.log"
        ).read_text(encoding="utf-8")
        assert "locked-slot" in error_text
        assert "RESTORE" in error_text or "恢复" in error_text
    retried = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=new_lite,
        target_root=old_root,
        lite=True,
        marker=marker,
    )
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert marker.read_text(encoding="utf-8") == "OK"
    assert (old_root / "runtime" / "app" / "locked-slot" / "newmod.py").read_text(
        encoding="utf-8"
    ) == "unlocked module"
    assert (old_root / "NakaLive.exe").read_bytes() == b"MZ-0.9.0"
    backup = _latest_upgrade_backup(old_root)
    assert (backup / "files" / "runtime" / "app" / "locked-slot").read_text(
        encoding="utf-8"
    ) == "locked probe slot"
    assert "runtime/app/locked-slot" in (backup / "RESTORE.txt").read_text(encoding="utf-8")


def test_nsis_upgrade_probe_rejects_junction_ancestor(tmp_path: Path) -> None:
    new_lite = _make_release_fixture(
        tmp_path / "ancestor_junction_new" / "OpenVTS-Live",
        "0.9.0",
        include_runtime_python=False,
    )
    real_parent = tmp_path / "ancestor_junction_real"
    real_install = real_parent / "OpenVTS-Live"
    real_install.mkdir(parents=True)
    sentinel = real_install / "keep.txt"
    sentinel.write_text("keep through alias", encoding="utf-8")
    alias_parent = tmp_path / "ancestor_junction_alias"
    if not _make_junction(alias_parent, real_parent):
        pytest.skip("cannot create directory junction on this host")
    marker = tmp_path / "ancestor_junction_marker.txt"
    result = _run_upgrade_nsis_probe(
        tmp_path,
        source_root=new_lite,
        target_root=alias_parent / "OpenVTS-Live",
        lite=True,
        marker=marker,
    )
    assert result.returncode != 0
    assert not marker.exists()
    assert sentinel.read_text(encoding="utf-8") == "keep through alias"
    assert list(real_install.iterdir()) == [sentinel]


def test_reclaim_report_fields_and_wording_distinguish_all_partial_none_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _make_pair(name: str, *, include_user_file: bool = False) -> tuple[Path, Path, dict[str, Any]]:
        old_root = tmp_path / name / "old_openvts"
        old_data = old_root / "data"
        new_root = tmp_path / name / "new_nakalive"
        new_data = new_root / "data"
        tts_src = old_data / "tts_runtime"
        tts_dst = new_data / "tts_runtime"
        wt = tts_src / "checkpoints" / "converter"
        wt.mkdir(parents=True)
        (wt / "checkpoint.pth").write_bytes(b"weight-bytes-12345")
        if include_user_file:
            (tts_src / "user_custom_note.txt").write_text("keep me", encoding="utf-8")
        tts_dst.mkdir(parents=True)
        shutil.copytree(tts_src, tts_dst, dirs_exist_ok=True)
        manifest = {}
        for fpath in sorted(p for p in tts_src.rglob("*") if p.is_file()):
            rel = fpath.relative_to(tts_src).as_posix()
            st = fpath.stat()
            manifest[rel] = {
                "type": "file",
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "sha256": storage_migration._sha256_file(fpath),
            }
        _make_program_install(new_root, version="0.8.0")
        entry = {
            "key": "legacy_tts_runtime:0",
            "kind": "tts_runtime",
            "action": "migrate",
            "source": str(tts_src),
            "dest": str(tts_dst),
            "status": "migrated",
            "verified": True,
            "kept_source": True,
            "trusted_root_index": 0,
            "trusted_root_source": "installer_handoff",
            "manifest": manifest,
            "reason": "从受信任旧安装目录只读导入（来源：installer_handoff）；校验通过后可按清单回收已校验旧副本",
        }
        report = {"status": "ok", "items": [entry], "summary": {"migrated": 1}}
        paths = storage_migration.resolve_storage_paths(new_data, app_root=new_root)
        trusted = [{"data_dir": str(old_data), "install_dir": str(old_root), "source": "installer_handoff"}]
        return old_root, tts_src, {"report": report, "paths": paths, "trusted": trusted, "entry": entry}

    # 1) Full reclaim: all files removed and empty source dir pruned.
    _old_all, src_all, ctx_all = _make_pair("reclaim_all", include_user_file=False)
    reclaim_all = storage_migration._reclaim_trusted_legacy_after_migration(
        ctx_all["report"], ctx_all["paths"], ctx_all["trusted"], None
    )
    e_all = ctx_all["entry"]
    assert reclaim_all["removed_files"] == 1
    assert not src_all.exists()
    assert e_all["kept_source"] is False
    assert e_all["source_dir_exists"] is False
    assert e_all["kept_all_source_files"] is False
    assert e_all["reclaim_state"] == "all"
    assert e_all["reclaimed_files"] == 1
    assert e_all["reclaimed_rel_paths"] == ["checkpoints/converter/checkpoint.pth"]
    assert "源目录已移除" in e_all["reason"]
    assert "保留原目录" not in e_all["reason"]
    assert "校验通过后可按清单回收" not in e_all["reason"]

    # 2) Partial reclaim: verified weight reclaimed while unknown user file & dir remain.
    _old_part, src_part, ctx_part = _make_pair("reclaim_partial", include_user_file=True)
    reclaim_part = storage_migration._reclaim_trusted_legacy_after_migration(
        ctx_part["report"], ctx_part["paths"], ctx_part["trusted"], None
    )
    e_part = ctx_part["entry"]
    assert reclaim_part["removed_files"] == 1
    assert src_part.exists()
    assert (src_part / "user_custom_note.txt").is_file()
    assert e_part["kept_source"] is True  # backward-compatible directory existence meaning
    assert e_part["source_dir_exists"] is True
    assert e_part["kept_all_source_files"] is False
    assert e_part["reclaim_state"] == "partial"
    assert e_part["reclaimed_rel_paths"] == ["checkpoints/converter/checkpoint.pth"]
    assert "源目录仍在" in e_part["reason"]
    assert "已按清单回收 1 个已校验旧副本" in e_part["reason"]
    assert "保留原目录" not in e_part["reason"]

    # 3) No reclaim: delete_manifest empty (no files deleted).
    _old_none, src_none, ctx_none = _make_pair("reclaim_none", include_user_file=False)
    monkeypatch.setattr(storage_migration, "_is_reclaimable_app_file", lambda _k, _r: False)
    reclaim_none = storage_migration._reclaim_trusted_legacy_after_migration(
        ctx_none["report"], ctx_none["paths"], ctx_none["trusted"], None
    )
    e_none = ctx_none["entry"]
    assert reclaim_none["removed_files"] == 0
    assert src_none.exists()
    assert e_none["kept_source"] is True
    assert e_none["source_dir_exists"] is True
    assert e_none["kept_all_source_files"] is True
    assert e_none["reclaim_state"] == "none"
    assert e_none["reclaimed_rel_paths"] == []
    assert "未回收旧副本" in e_none["reason"]
    assert "已按清单回收" not in e_none["reason"]
    monkeypatch.undo()

    # 4) Error branch (total failure: 0 removed, 1 failed).
    _old_err0, src_err0, ctx_err0 = _make_pair("reclaim_err0", include_user_file=False)
    monkeypatch.setattr(
        storage_migration,
        "_delete_manifest_files",
        lambda _src, man, _allowed, verified_cache=None: {"freed_bytes": 0, "removed_files": 0, "failed": sorted(man.keys())},
    )
    reclaim_err0 = storage_migration._reclaim_trusted_legacy_after_migration(
        ctx_err0["report"], ctx_err0["paths"], ctx_err0["trusted"], None
    )
    e_err0 = ctx_err0["entry"]
    assert reclaim_err0["status"] == "partial"
    assert e_err0["reclaim_state"] == "error"
    assert e_err0["kept_source"] is True
    assert e_err0["source_dir_exists"] is True
    assert e_err0["kept_all_source_files"] is True
    assert e_err0["reclaimed_rel_paths"] == []
    assert "未能删除 1 个旧文件" in e_err0["reason"]
    assert "保留原目录" not in e_err0["reason"]

    # 5) Error branch (partial failure: 1 removed, 1 failed).
    _old_err1, src_err1, ctx_err1 = _make_pair("reclaim_err1", include_user_file=False)
    monkeypatch.setattr(
        storage_migration,
        "_delete_manifest_files",
        lambda _src, man, _allowed, verified_cache=None: {
            "freed_bytes": 18,
            "removed_files": 1,
            "failed": ["other_locked.bin"],
        },
    )
    reclaim_err1 = storage_migration._reclaim_trusted_legacy_after_migration(
        ctx_err1["report"], ctx_err1["paths"], ctx_err1["trusted"], None
    )
    e_err1 = ctx_err1["entry"]
    assert reclaim_err1["status"] == "partial"
    assert e_err1["reclaim_state"] == "error"
    assert e_err1["kept_source"] is True
    assert e_err1["source_dir_exists"] is True
    assert e_err1["kept_all_source_files"] is False
    assert e_err1["reclaimed_rel_paths"] == ["checkpoints/converter/checkpoint.pth"]
    assert "已按清单回收 1 个旧副本" in e_err1["reason"]
    assert "另有 1 个未能删除并已保留" in e_err1["reason"]
    assert "保留原目录" not in e_err1["reason"]

