"""Regression tests for launcher MCP 2.x version gate, upgrade safety, and offline startup."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"


def _load_launcher() -> ModuleType:
    name = "openvts_launch_app_mcp_gate_tests"
    spec = importlib.util.spec_from_file_location(name, LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _FakeCompleted:
    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


def _write_matching_stamp(launcher: ModuleType, tmp_path: Path) -> tuple[Path, Path]:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "openvts-live"\ndependencies = ["mcp>=2.0"]\n', encoding="utf-8")
    stamp = tmp_path / ".env_stamp.json"
    payload = launcher.compute_env_stamp(pyproject, launcher.RUNTIME_EXTRAS)
    stamp.write_text(json.dumps(payload), encoding="utf-8")
    return pyproject, stamp


def test_launcher_required_modules_include_real_mcp_and_cli_entries() -> None:
    launcher = _load_launcher()
    req = set(launcher.REQUIRED_RUNTIME_MODULES)
    assert "mcp.server.mcpserver" in req
    assert "openvts_live.mcp_server.server" in req
    assert "openvts_live.cli" in req
    assert launcher.MCP_MIN_MAJOR_VERSION >= 2


def test_incompatible_mcp_v1_blocks_matching_stamp_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_launcher()
    pyproject, stamp = _write_matching_stamp(launcher, tmp_path)

    # Even if find_spec/missing_required_modules reports empty AND stamp matches,
    # an incompatible mcp 1.x version must trigger maintenance instead of bypassing.
    monkeypatch.setattr(launcher, "missing_required_modules", lambda _mods: [])
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "1.30.0" if name == "mcp" else None)

    issues = launcher.incompatible_runtime_dependencies(launcher.REQUIRED_RUNTIME_MODULES)
    assert len(issues) == 1
    assert "mcp==1.30.0" in issues[0]
    assert "与模型文件缺失无关" in issues[0]

    assert (
        launcher.is_env_maintenance_needed(
            stamp, pyproject, launcher.REQUIRED_RUNTIME_MODULES, launcher.RUNTIME_EXTRAS
        )
        is True
    )


def test_compatible_mcp_v2_with_matching_stamp_allows_offline_no_reinstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_launcher()
    pyproject, stamp = _write_matching_stamp(launcher, tmp_path)

    monkeypatch.setattr(launcher, "missing_required_modules", lambda _mods: [])
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "2.4.1" if name == "mcp" else None)

    assert launcher.incompatible_runtime_dependencies(launcher.REQUIRED_RUNTIME_MODULES) == []
    assert (
        launcher.is_env_maintenance_needed(
            stamp, pyproject, launcher.REQUIRED_RUNTIME_MODULES, launcher.RUNTIME_EXTRAS
        )
        is False
    )


def test_missing_mcp_metadata_rejected_distinctly(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = _load_launcher()
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda _name: None)

    issues = launcher.incompatible_runtime_dependencies(("mcp",))
    assert len(issues) == 1
    assert "未安装或元数据缺失" in issues[0]
    assert "与模型文件缺失无关" in issues[0]


def test_run_pip_install_does_not_write_stamp_when_mcp_stays_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_launcher()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "openvts-live"\n', encoding="utf-8")
    stamp = tmp_path / ".env_stamp.json"

    # Simulate a stale mirror returning rc=0 while leaving mcp==1.30.0 installed.
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "1.30.0" if name == "mcp" else None)

    ok, detail = launcher.run_pip_install_with_fallback(
        python_executable="python.exe",
        mirror_mode="official",
        probe_fn=lambda _url: False,
        run_fn=lambda _cmd, **_kw: _FakeCompleted(0),
        emit=lambda _m: None,
        stamp_path=stamp,
        pyproject_path=pyproject,
        required_modules=("json", "mcp"),
    )
    assert ok is False
    assert "非语音模型缺失" in detail
    assert "mcp==1.30.0" in detail
    assert not stamp.exists()


def test_cli_check_reports_incompatible_mcp_separately_from_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher()
    pyproject, stamp = _write_matching_stamp(launcher, tmp_path)
    data_dir = tmp_path / "empty_data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "PYPROJECT_PATH", pyproject)
    monkeypatch.setattr(launcher, "ENV_STAMP_PATH", stamp)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda _mods: [])
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "1.27.2" if name == "mcp" else None)

    rc = launcher.main(["--check", "--data-dir", str(data_dir)])
    assert rc == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "not_ready"
    assert payload["ready"] is False
    assert payload["maintenance_needed"] is True
    assert payload["models_required_for_ready"] is False
    assert payload["missing_modules"] == []
    assert any("mcp==1.27.2" in msg for msg in payload["incompatible_dependencies"])
    assert not data_dir.exists()


def test_cli_check_passes_with_mcp_v2_and_zero_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    launcher = _load_launcher()
    pyproject, stamp = _write_matching_stamp(launcher, tmp_path)
    data_dir = tmp_path / "empty_data"

    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "PYPROJECT_PATH", pyproject)
    monkeypatch.setattr(launcher, "ENV_STAMP_PATH", stamp)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda _mods: [])
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "2.4.1" if name == "mcp" else None)

    rc = launcher.main(["--check", "--data-dir", str(data_dir)])
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["maintenance_needed"] is False
    assert payload["models_required_for_ready"] is False
    assert payload["incompatible_dependencies"] == []
    assert not data_dir.exists()


def test_verify_required_imports_rejects_missing_entry_attr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_launcher()
    fake_mod = SimpleNamespace()
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "2.4.1" if name == "mcp" else None)
    monkeypatch.setattr(launcher.importlib, "import_module", lambda _name: fake_mod)

    failed = launcher.verify_required_imports(("mcp.server.mcpserver",))
    assert "mcp.server.mcpserver.MCPServer" in failed


def test_main_uses_root_as_cwd_during_execution_and_restores_caller_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    launcher = _load_launcher()
    pyproject, stamp = _write_matching_stamp(launcher, tmp_path)
    data_dir = tmp_path / "empty_data"
    caller_cwd = Path.cwd().resolve()
    observed_cwds: list[Path] = []

    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "PYPROJECT_PATH", pyproject)
    monkeypatch.setattr(launcher, "ENV_STAMP_PATH", stamp)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda _mods: [])
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "2.4.1" if name == "mcp" else None)

    orig_dispatch = launcher._dispatch_main

    def _spy_dispatch(*args: Any, **kwargs: Any) -> int:
        observed_cwds.append(Path(os.getcwd()).resolve())
        return orig_dispatch(*args, **kwargs)

    monkeypatch.setattr(launcher, "_dispatch_main", _spy_dispatch)

    # Normal success path (--check -> 0)
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 0
    assert observed_cwds == [tmp_path.resolve()]
    assert Path(os.getcwd()).resolve() == caller_cwd

    # Early-return path (--maintain on non-portable interpreter -> 2)
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: False)
    assert launcher.main(["--maintain", "--data-dir", str(data_dir)]) == 2
    assert Path(os.getcwd()).resolve() == caller_cwd

    # Error-exit path (incompatible mcp -> 1)
    monkeypatch.setattr(launcher, "_installed_dist_version", lambda name: "1.27.2" if name == "mcp" else None)
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 1
    assert Path(os.getcwd()).resolve() == caller_cwd

    # Uncaught exception path still restores caller cwd
    def _boom(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("boom during dispatch")

    monkeypatch.setattr(launcher, "_dispatch_main", _boom)
    with pytest.raises(RuntimeError, match="boom during dispatch"):
        launcher.main(["--check", "--data-dir", str(data_dir)])
    assert Path(os.getcwd()).resolve() == caller_cwd
