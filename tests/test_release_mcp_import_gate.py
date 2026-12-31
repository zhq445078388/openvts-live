"""Regression tests for MCP 2.x version constraint and release staged import gate."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = ROOT / "pyproject.toml"
UV_LOCK_PATH = ROOT / "uv.lock"
BUILDER_PATH = ROOT / "scripts" / "build_windows_release.py"


def _load_builder() -> ModuleType:
    name = "openvts_build_windows_release_mcp_gate_tests"
    spec = importlib.util.spec_from_file_location(name, BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_pkg(site_root: Path, dotted: str, body: str = "") -> None:
    parts = dotted.split(".")
    cur = site_root
    for part in parts[:-1]:
        cur = cur / part
        cur.mkdir(parents=True, exist_ok=True)
        init = cur / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
    target = cur / parts[-1]
    target.mkdir(parents=True, exist_ok=True)
    (target / "__init__.py").write_text(body, encoding="utf-8")


def _write_dist_info(site_root: Path, name: str, version: str) -> None:
    dist_info = site_root / f"{name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )


def _populate_minimal_stage(
    release_dir: Path,
    builder: ModuleType,
    *,
    mcp_version: str = "2.4.0",
    include_mcpserver: bool = True,
    mcpserver_has_class: bool = True,
    app_mcp_has_factory: bool = True,
    cli_has_doctor: bool = True,
) -> Path:
    site_root = release_dir / "runtime" / "python" / "Lib" / "site-packages"
    app_dir = release_dir / "runtime" / "app"
    app_dir.mkdir(parents=True, exist_ok=True)

    # Intentionally omit all TTS/STT model directories and vendor/voice-mixer to prove
    # missing models and removed vendor code do not fail the dependency/import gate.
    for mod in builder.REQUIRED_RUNTIME_MODULES:
        if mod in {
            "mcp.server.mcpserver",
            "openvts_live.mcp_server.server",
            "openvts_live.cli",
            "openvts_live.tts.capabilities",
            "openvts_live.tts.factory",
        }:
            continue
        _write_pkg(site_root, mod)

    _write_dist_info(site_root, "mcp", mcp_version)
    if include_mcpserver:
        body = "class MCPServer:\n    pass\n" if mcpserver_has_class else ""
        _write_pkg(site_root, "mcp.server.mcpserver", body)

    app_mcp_body = "def create_mcp_server():\n    return object()\n" if app_mcp_has_factory else ""
    _write_pkg(site_root, "openvts_live.mcp_server.server", app_mcp_body)

    cli_body = "def run_doctor():\n    return {}\n" if cli_has_doctor else ""
    _write_pkg(site_root, "openvts_live.cli", cli_body)

    _write_pkg(
        site_root,
        "openvts_live.tts.capabilities",
        "TTS_CAPABILITIES = {'low': None, 'medium': None, 'high': None, 'xhigh': None}\n",
    )
    _write_pkg(
        site_root,
        "openvts_live.tts.factory",
        "def create_tts_engine(*args, **kwargs):\n    return None\n",
    )
    return site_root


def _run_gate_with_isolated_site(
    builder: ModuleType,
    release_dir: Path,
    site_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # Execute the exact generated probe script against ONLY the staged site-packages
        # (zero bleed from host site-packages).
        probe_code = cmd[2]
        wrapped = (
            "import sys\n"
            f"sys.path[:] = [{str(site_root)!r}] + [p for p in sys.path if 'site-packages' not in p.lower() and 'dist-packages' not in p.lower()]\n"
            + probe_code
        )
        env = dict(kwargs.get("env") or os.environ)
        env["PYTHONNOUSERSITE"] = "1"
        return subprocess.run(
            [sys.executable, "-I", "-c", wrapped],
            cwd=kwargs.get("cwd"),
            env=env,
            capture_output=True,
            text=True,
            timeout=kwargs.get("timeout", 30),
            check=False,
        )

    monkeypatch.setattr(builder, "_run", _fake_run)
    return builder.verify_staged_imports(release_dir)


def test_pyproject_and_uv_lock_require_mcp_v2() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    mcp_deps = [d for d in deps if re.match(r"^mcp(?:\b|[<>=!~])", d.strip())]
    assert len(mcp_deps) == 1
    assert mcp_deps[0] == "mcp>=2.0"

    lock_text = UV_LOCK_PATH.read_text(encoding="utf-8")
    assert '{ name = "mcp", specifier = ">=2.0" }' in lock_text
    assert '{ name = "mcp", specifier = ">=1.6" }' not in lock_text
    mcp_pkg = re.search(
        r'\[\[package\]\]\s*\nname = "mcp"\s*\nversion = "([^"]+)"',
        lock_text,
    )
    assert mcp_pkg is not None
    assert int(mcp_pkg.group(1).split(".", 1)[0]) >= 2


def test_builder_required_modules_include_real_mcp_and_cli_entries() -> None:
    builder = _load_builder()
    req = set(builder.REQUIRED_RUNTIME_MODULES)
    assert "mcp.server.mcpserver" in req
    assert "openvts_live.mcp_server.server" in req
    assert "openvts_live.cli" in req
    assert builder.MCP_MIN_MAJOR_VERSION >= 2


def test_verify_staged_imports_passes_with_mcp_v2_and_no_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    release_dir = tmp_path / "OpenVTS-Live"
    site_root = _populate_minimal_stage(release_dir, builder, mcp_version="2.4.0")

    payload = _run_gate_with_isolated_site(builder, release_dir, site_root, monkeypatch)
    assert payload["missing"] == []
    assert payload["incompatible"] == []
    assert payload["mcp_version"] == "2.4.0"


def test_verify_staged_imports_rejects_mcp_v1_without_mcpserver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    release_dir = tmp_path / "OpenVTS-Live"
    site_root = _populate_minimal_stage(
        release_dir,
        builder,
        mcp_version="1.30.0",
        include_mcpserver=False,
    )

    with pytest.raises(RuntimeError, match=r"incompatible dependencies.*mcp==1\.30\.0"):
        _run_gate_with_isolated_site(builder, release_dir, site_root, monkeypatch)


def test_verify_staged_imports_rejects_mcp_v1_even_if_submodule_stubbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    release_dir = tmp_path / "OpenVTS-Live"
    site_root = _populate_minimal_stage(
        release_dir,
        builder,
        mcp_version="1.27.2",
        include_mcpserver=True,
    )

    with pytest.raises(RuntimeError, match=r"incompatible dependencies.*mcp==1\.27\.2"):
        _run_gate_with_isolated_site(builder, release_dir, site_root, monkeypatch)


def test_verify_staged_imports_rejects_missing_entry_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    release_dir = tmp_path / "OpenVTS-Live"
    site_root = _populate_minimal_stage(
        release_dir,
        builder,
        mcp_version="2.4.0",
        mcpserver_has_class=False,
        app_mcp_has_factory=False,
        cli_has_doctor=False,
    )

    with pytest.raises(RuntimeError, match=r"incompatible dependencies.*MCPServer"):
        _run_gate_with_isolated_site(builder, release_dir, site_root, monkeypatch)


def test_verify_staged_imports_rejects_missing_mcp_server_module_distinctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder()
    release_dir = tmp_path / "OpenVTS-Live"
    site_root = _populate_minimal_stage(
        release_dir,
        builder,
        mcp_version="2.4.0",
        include_mcpserver=False,
    )

    with pytest.raises(RuntimeError, match=r"missing modules.*mcp\.server\.mcpserver"):
        _run_gate_with_isolated_site(builder, release_dir, site_root, monkeypatch)
