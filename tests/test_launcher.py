"""Tests for the portable launcher, single-instance guard and CN mirror maintenance."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
PS1_PATH = ROOT / "scripts" / "bootstrap_portable.ps1"
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"


def _load_launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location("openvts_launch_app", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["openvts_launch_app"] = module
    spec.loader.exec_module(module)
    return module


launcher = _load_launcher()


@contextlib.contextmanager
def _sleeping_child() -> Iterator[subprocess.Popen[Any]]:
    # The trailing "launch_app.py" argument makes the stand-in look like our launcher on
    # platforms where the command line is inspected (POSIX /proc), as a real instance would.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "launch_app.py"])
    try:
        time.sleep(0.3)
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


def _live_record(pid: int) -> dict[str, Any]:
    info = launcher.get_process_info(pid)
    assert info is not None and info.get("alive")
    return {
        "pid": pid,
        "create_time": info.get("create_time"),
        "exe": info.get("exe"),
        "marker": "openvts-live",
    }


class _FakeCompleted:
    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = ""


# ---------------------------------------------------------------------------
# PowerShell bootstrap static checks
# ---------------------------------------------------------------------------


def test_repo_root_has_no_legacy_bat_launchers() -> None:
    assert not list(ROOT.glob("*.bat"))


def test_bootstrap_ps1_syntax_and_required_content() -> None:
    assert PS1_PATH.is_file()
    raw = PS1_PATH.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    markers = (
        "[1/4]",
        "[2/4]",
        "[3/4]",
        "[4/4]",
        "python-3.11.9-embed-amd64.zip",
        "python_embeded",
        "python311._pth",
        "Lib\\site-packages",
        "..\\src",
        "import site",
        "get-pip.py",
        "--maintain",
        "npmmirror.com",
        "mirrors.huaweicloud.com",
        "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b",
        "python311.dll",
        "python311.zip",
        "python_embeded.bak",
        "python_embeded.new.",
        "Get-RedactedText",
        "Resolve-HttpsMirrorPrefix",
        "Resolve-HttpsIndexUrl",
        "Test-ExtractedPython",
    )
    for marker in markers:
        assert marker in text
    assert "ghfast.top" not in text
    assert "$getPipUrls += ($explicitPrefix + $rawGithub)" in text
    for forbidden in (
        "ServerCertificateValidationCallback",
        "SkipCertificateCheck",
        "TrustAllCerts",
    ):
        assert forbidden not in text

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    assert ps_exe is not None
    parser_script = (
        "$errors = $null; $tokens = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{PS1_PATH}', "
        "[ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; exit 1 } "
        "else { Write-Output 'AST_OK' }"
    )
    result = subprocess.run(
        [ps_exe, "-NoProfile", "-Command", parser_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "AST_OK" in result.stdout


def test_gitignore_ignores_python_embeded_runtime() -> None:
    raw = (ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines()]
    assert "python_embeded/" in lines
    assert "runtime/" not in lines


def test_bootstrap_ps1_helpers_validate_https_redact_and_check_core_files(tmp_path: Path) -> None:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    assert ps_exe is not None
    helper_script = tmp_path / "check_helpers.ps1"
    helper_script.write_text(
        f"$ErrorActionPreference = 'Stop'\n"
        f"$path = '{PS1_PATH}'\n"
        "$tokens = $null; $errors = $null\n"
        "$ast = [System.Management.Automation.Language.Parser]::ParseFile("
        "$path, [ref]$tokens, [ref]$errors)\n"
        "if ($errors.Count -gt 0) { throw 'parse errors' }\n"
        "$names = @('Get-RedactedText', 'Resolve-HttpsMirrorPrefix', "
        "'Resolve-HttpsIndexUrl', 'Test-ExtractedPython')\n"
        "foreach ($fn in $ast.FindAll({ param($node) "
        "$node -is [System.Management.Automation.Language.FunctionDefinitionAst] "
        "-and $names -contains $node.Name }, $true)) { Invoke-Expression $fn.Extent.Text }\n"
        "$redacted = Get-RedactedText -Text "
        "'https://user:pass@example.test/x?token=abc123&a=1'\n"
        "if ($redacted -ne 'https://***@example.test/x?token=***&a=1') "
        "{ throw \"redact mismatch: $redacted\" }\n"
        "if ((Resolve-HttpsMirrorPrefix -Value 'proxy.example') -ne 'https://proxy.example/')"
        " { throw 'prefix normalisation failed' }\n"
        "if ((Resolve-HttpsIndexUrl -Value 'https://mirror.example/simple') "
        "-ne 'https://mirror.example/simple') { throw 'index normalisation failed' }\n"
        "$badRejected = $false\n"
        "try { Resolve-HttpsMirrorPrefix -Value 'http://proxy.example/' | Out-Null } "
        "catch { $badRejected = $true }\n"
        "if (-not $badRejected) { throw 'http mirror was not rejected' }\n"
        "$eqRejected = $false\n"
        "try { Resolve-HttpsMirrorPrefix -Value 'https://proxy.example/?a=b' | Out-Null } "
        "catch { $eqRejected = $true }\n"
        "if (-not $eqRejected) { throw 'equals mirror was not rejected' }\n"
        "$badIndexRejected = $false\n"
        "try { Resolve-HttpsIndexUrl -Value 'http://pypi.example/simple' | Out-Null } "
        "catch { $badIndexRejected = $true }\n"
        "if (-not $badIndexRejected) { throw 'http index was not rejected' }\n"
        "$PythonCoreFiles = @('python.exe', 'pythonw.exe', 'python311.dll', 'python311.zip')\n"
        "$dir = Join-Path $PSScriptRoot 'pyfiles'\n"
        "New-Item -ItemType Directory -Force -Path $dir | Out-Null\n"
        "foreach ($name in $PythonCoreFiles) "
        "{ Set-Content -LiteralPath (Join-Path $dir $name) -Value 'x' }\n"
        "if (-not (Test-ExtractedPython -Directory $dir)) { throw 'core check failed' }\n"
        "Remove-Item -LiteralPath (Join-Path $dir 'python311.dll') -Force\n"
        "if (Test-ExtractedPython -Directory $dir) { throw 'missing core not detected' }\n"
        "Write-Output 'HELPERS_OK'\n",
        encoding="utf-8-sig",
    )
    result = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(helper_script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HELPERS_OK" in result.stdout


# ---------------------------------------------------------------------------
# Embedded Python config, mirrors and maintenance
# ---------------------------------------------------------------------------


def test_ensure_embed_pth_idempotent_and_required_lines(tmp_path: Path) -> None:
    pth = tmp_path / "python311._pth"
    assert launcher.ensure_embed_pth(pth) is True
    lines = [line.strip() for line in pth.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines == [
        "python311.zip",
        ".",
        r"Lib\site-packages",
        launcher.DEFAULT_SRC_REL,
        "import site",
    ]
    first_bytes = pth.read_bytes()
    assert launcher.ensure_embed_pth(pth) is False
    assert pth.read_bytes() == first_bytes


def test_select_pypi_mirrors_modes_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    cn = launcher.select_pypi_mirrors("cn")
    assert cn[0] == "https://pypi.tuna.tsinghua.edu.cn/simple"
    assert cn[-1] == "https://pypi.org/simple"
    assert set(launcher.CN_PYPI_MIRRORS).issubset(cn)

    glob = launcher.select_pypi_mirrors("global")
    assert glob[0] == "https://pypi.org/simple"

    auto_ok = launcher.select_pypi_mirrors("auto", probe_fn=lambda _url: True)
    assert auto_ok[0] == "https://pypi.org/simple"
    auto_bad = launcher.select_pypi_mirrors("auto", probe_fn=lambda _url: False)
    assert auto_bad[0] == "https://pypi.tuna.tsinghua.edu.cn/simple"
    assert auto_bad[-1] == "https://pypi.org/simple"

    override = launcher.select_pypi_mirrors(
        "auto",
        explicit_index="https://mirror.example/simple",
        probe_fn=lambda _url: True,
    )
    assert override == ["https://mirror.example/simple"]

    monkeypatch.setenv("OPENVTS_PIP_INDEX", "https://env.example/simple")
    assert launcher.select_pypi_mirrors("cn") == ["https://env.example/simple"]
    monkeypatch.delenv("OPENVTS_PIP_INDEX")
    with pytest.raises(ValueError):
        launcher.select_pypi_mirrors("auto", explicit_index="http://pypi.example/simple")
    monkeypatch.setenv("OPENVTS_PIP_INDEX", "ftp://pypi.example/simple")
    with pytest.raises(ValueError):
        launcher.select_pypi_mirrors("cn")


def test_github_url_rewrites_and_git_mirror_args(tmp_path: Path) -> None:
    url = "https://github.com/example/repo/archive/refs/heads/main.zip"
    assert launcher.rewrite_github_url_candidates("https://example.com/a.zip") == [
        "https://example.com/a.zip"
    ]

    glob = launcher.rewrite_github_url_candidates(url, "global")
    assert glob[0] == url
    proxy_prefix = "https://gh-proxy.com/https://github.com/"
    assert any(candidate.startswith(proxy_prefix) for candidate in glob)
    cn = launcher.rewrite_github_url_candidates(url, "cn")
    assert cn[0].startswith("https://gh-proxy.com/")
    assert cn[-1] == url
    auto_bad = launcher.rewrite_github_url_candidates(url, "auto", probe_fn=lambda _u: False)
    assert auto_bad[0].startswith("https://gh-proxy.com/")
    auto_ok = launcher.rewrite_github_url_candidates(url, "auto", probe_fn=lambda _u: True)
    assert auto_ok[0] == url
    explicit = launcher.rewrite_github_url_candidates(
        url, "global", explicit_mirror="https://proxy.example/"
    )
    assert explicit[0] == "https://proxy.example/" + url

    assert launcher.CN_GITHUB_MIRROR_PREFIXES == ("https://gh-proxy.com/",)
    for bad_mirror in ("http://proxy.example/", "ftp://proxy.example/"):
        with pytest.raises(ValueError):
            launcher.rewrite_github_url_candidates(url, "auto", explicit_mirror=bad_mirror)
        with pytest.raises(ValueError):
            launcher.build_git_mirror_args("auto", explicit_mirror=bad_mirror)
    with pytest.raises(ValueError):
        launcher.build_git_mirror_args("auto", explicit_mirror="https://proxy.example/?a=b")
    with pytest.raises(ValueError):
        launcher.build_git_mirror_args("auto", explicit_mirror="https://proxy.example/a b/")
    with pytest.raises(ValueError):
        launcher.build_git_mirror_args("auto", explicit_mirror="https://user:pass@proxy.example/")
    schemeless_args = launcher.build_git_mirror_args("global", explicit_mirror="proxy.example")
    assert (
        "url.https://proxy.example/https://github.com/.insteadOf=https://github.com/"
        in schemeless_args[1]
    )
    userinfo_url = "https://alice:topsecret@github.com/example/repo/archive/main.zip"
    clean_candidates = launcher.rewrite_github_url_candidates(userinfo_url, "cn")
    assert all("alice" not in item and "topsecret" not in item for item in clean_candidates)
    assert clean_candidates[0].startswith(
        "https://gh-proxy.com/https://github.com/example/repo/archive/main.zip"
    )

    assert launcher.build_git_mirror_args("global") == []
    args = launcher.build_git_mirror_args("cn")
    assert args[0] == "-c"
    assert args[1].startswith("url.https://")
    assert args[1].endswith(".insteadOf=https://github.com/")
    explicit_args = launcher.build_git_mirror_args(
        "global", explicit_mirror="https://proxy.example/"
    )
    expected_key = "url.https://proxy.example/https://github.com/.insteadOf=https://github.com/"
    assert expected_key in explicit_args[1]

    git = shutil.which("git")
    assert git is not None
    fake_global = tmp_path / "gitconfig_global"
    env = dict(os.environ)
    env["GIT_CONFIG_GLOBAL"] = str(fake_global)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    result = subprocess.run(
        [git, *args, "config", "--get", "url.https://gh-proxy.com/https://github.com/.insteadOf"],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "https://github.com/"
    assert not fake_global.exists()


def test_env_stamp_drift_detection_and_maintain_commands(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    stamp = tmp_path / ".env_stamp.json"
    checker_ok = lambda _modules: []  # noqa: E731

    assert launcher.is_env_maintenance_needed(
        stamp, pyproject, ("json",), launcher.RUNTIME_EXTRAS, module_checker=checker_ok
    ) is True

    payload = launcher.compute_env_stamp(pyproject, launcher.RUNTIME_EXTRAS)
    stamp.write_text(json.dumps(payload), encoding="utf-8")
    assert launcher.is_env_maintenance_needed(
        stamp, pyproject, ("json",), launcher.RUNTIME_EXTRAS, module_checker=checker_ok
    ) is False

    pyproject.write_text("[project]\nname = 'demo2'\n", encoding="utf-8")
    assert launcher.is_env_maintenance_needed(
        stamp, pyproject, ("json",), launcher.RUNTIME_EXTRAS, module_checker=checker_ok
    ) is True

    pyproject.write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    stamp.write_text(json.dumps(dict(payload, python_version="3.10.11")), encoding="utf-8")
    assert launcher.is_env_maintenance_needed(
        stamp, pyproject, ("json",), launcher.RUNTIME_EXTRAS, module_checker=checker_ok
    ) is True

    stamp.write_text(json.dumps(dict(payload, extras=["desktop", "audio"])), encoding="utf-8")
    assert launcher.is_env_maintenance_needed(
        stamp, pyproject, ("json",), launcher.RUNTIME_EXTRAS, module_checker=checker_ok
    ) is True

    stamp.write_text(json.dumps(payload), encoding="utf-8")
    assert launcher.is_env_maintenance_needed(
        stamp,
        pyproject,
        ("json",),
        launcher.RUNTIME_EXTRAS,
        module_checker=lambda _modules: ["numpy"],
    ) is True

    commands = launcher.build_maintain_commands(launcher.select_pypi_mirrors("cn"))
    assert len(commands) == len(launcher.CN_PYPI_MIRRORS) + 1
    for command in commands:
        joined = " ".join(command)
        assert "-m pip install" in joined
        assert "--index-url" in joined
        assert ".[desktop,audio,danmaku,moss-nano]" in joined
        assert "dev" not in joined
        assert "--trusted-host" not in joined
    with pytest.raises(ValueError):
        launcher.build_pip_install_command("https://pypi.org/simple", extras=("desktop", "dev"))


def test_run_pip_install_with_fallback_tries_next_mirror_and_writes_stamp(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    stamp = tmp_path / ".env_stamp.json"
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> _FakeCompleted:
        calls.append(list(cmd))
        if len(calls) == 1:
            return _FakeCompleted(1, "network timeout")
        return _FakeCompleted(0)

    ok, _detail = launcher.run_pip_install_with_fallback(
        python_executable="python_embeded/python.exe",
        mirror_mode="cn",
        probe_fn=lambda _url: False,
        run_fn=fake_run,
        emit=lambda _message: None,
        stamp_path=stamp,
        pyproject_path=pyproject,
        required_modules=("json",),
        verify_fn=lambda: [],
    )
    assert ok is True
    assert len(calls) == 2
    assert "https://pypi.tuna.tsinghua.edu.cn/simple" in calls[0]
    assert "https://mirrors.aliyun.com/pypi/simple/" in calls[1]
    for cmd in calls:
        joined = " ".join(cmd)
        assert "dev" not in joined
        assert "--trusted-host" not in joined
    saved = json.loads(stamp.read_text(encoding="utf-8"))
    assert saved["extras"] == ["desktop", "audio", "danmaku", "moss-nano"]
    assert saved["pyproject_sha256"]


def test_maintain_requires_portable_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: False)
    assert launcher.main(["--maintain"]) == 2


# ---------------------------------------------------------------------------
# Data init, check mode and failure redaction
# ---------------------------------------------------------------------------


def test_ensure_data_layout_creates_config_and_preserves_existing(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    info = launcher.ensure_data_layout(data_dir)
    config = data_dir / "config.yaml"
    assert config.is_file()
    assert info["created_config"] is True
    for rel in (
        "logs",
        "runtime",
        "short_term",
        "vaults",
        "voices",
        "personas",
        "tts_runtime",
        "models/stt",
    ):
        assert (data_dir / rel).is_dir()

    config.write_text("sentinel: keep-me\n", encoding="utf-8")
    info2 = launcher.ensure_data_layout(data_dir)
    assert info2["created_config"] is False
    assert config.read_text(encoding="utf-8") == "sentinel: keep-me\n"


def test_ensure_data_layout_never_writes_into_repo_data_in_workspace_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "openvts-live"
    fake_root.mkdir()
    workspace_data = tmp_path / "workspace" / "data"
    monkeypatch.chdir(fake_root)
    monkeypatch.setattr(launcher, "ROOT", fake_root)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", workspace_data)
    assert launcher.DEFAULT_DATA_DIR.resolve() != (launcher.ROOT / "data").resolve()

    info = launcher.ensure_data_layout(launcher.DEFAULT_DATA_DIR)
    assert info["created_config"] is True
    assert info["config_path"] == str(workspace_data / "config.yaml")
    assert (workspace_data / "config.yaml").is_file()
    assert not (fake_root / "data").exists()


def test_failure_logging_redacts_secrets_and_never_writes_root(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "config.yaml").write_text(
        'llm:\n  api_key: "sk-config-secret-1234567890"\n',
        encoding="utf-8",
    )
    secret_env = "env-secret-value-987654321"
    os.environ["OPENVTS_TEST_API_KEY"] = secret_env
    try:
        message = (
            f"boom {secret_env} sk-config-secret-1234567890 "
            "Bearer eyJhbGciOiJIUzI1NiJ9.super-secret "
            "https://example.test/x?token=query-secret-123"
        )
        log_path = launcher.log_launch_failure(
            message,
            data_dir=data_dir,
            exc_info=f"Traceback: {secret_env}",
        )
    finally:
        os.environ.pop("OPENVTS_TEST_API_KEY", None)
    assert log_path == data_dir / "logs" / "launch.log"
    assert log_path.is_file()
    content = log_path.read_text(encoding="utf-8")
    for secret in (
        secret_env,
        "sk-config-secret-1234567890",
        "eyJhbGciOiJIUzI1NiJ9",
        "query-secret-123",
    ):
        assert secret not in content
    assert "***" in content
    assert not (ROOT / "launch.log").exists()

    body = launcher.format_error_body("boom")
    assert "软件未能正常启动，请查看日志：data\\logs\\launch.log" in body
    assert "原因：boom" in body


def test_redaction_handles_userinfo_quoted_values_and_yaml_comments(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "config.yaml").write_text(
        "llm:\n"
        "  api_key: sk-raw-secret-123456 # inline comment\n"
        "danmaku:\n"
        '  cookie: "a=1; b=2 secret" # trailing comment\n',
        encoding="utf-8",
    )
    text = (
        "proxy https://user:pass@example.test/path "
        'Cookie: "a=1; b=2 secret" '
        "api_key=sk-raw-secret-123456"
    )
    redacted = launcher.redact_sensitive_text(text, data_dir=data_dir)
    assert "user:pass" not in redacted
    assert "https://***@example.test/path" in redacted
    assert "a=1; b=2 secret" not in redacted
    assert 'Cookie: "***"' in redacted
    assert "sk-raw-secret-123456" not in redacted


def test_cli_check_is_read_only_and_reports_config_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: [])

    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["config_exists"] is False
    assert "created_config" not in payload
    assert not data_dir.exists()

    data_dir.mkdir()
    config = data_dir / "config.yaml"
    config.write_text("sentinel: keep\n", encoding="utf-8")
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 0
    lines_existing = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload_existing = json.loads(lines_existing[-1])
    assert payload_existing["config_exists"] is True
    assert config.read_text(encoding="utf-8") == "sentinel: keep\n"
    assert not (data_dir / "logs").exists()

    monkeypatch.setattr(launcher, "missing_required_modules", lambda *_a, **_k: ["PySide6"])
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 1
    lines2 = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload2 = json.loads(lines2[-1])
    assert payload2["ready"] is False
    assert "PySide6" in payload2["missing_modules"]

    def _raise_check(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("check boom")

    monkeypatch.setattr(launcher, "is_env_maintenance_needed", _raise_check)
    assert launcher.main(["--check", "--data-dir", str(data_dir)]) == 1
    lines3 = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    payload3 = json.loads(lines3[-1])
    assert payload3["status"] == "error"
    assert payload3["config_exists"] is True
    assert not (data_dir / "logs").exists()


def test_probe_ready_mode_reflects_runtime_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "_runtime_ready", lambda: True)
    assert launcher.main(["--probe-ready"]) == 0
    monkeypatch.setattr(launcher, "_runtime_ready", lambda: False)
    assert launcher.main(["--probe-ready"]) == 1


def test_main_refuses_launch_when_no_install_and_maintenance_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: True)
    monkeypatch.setattr(launcher, "launch_gui", lambda *_a, **_k: pytest.fail("must not launch"))
    assert launcher.main(["--data-dir", str(data_dir), "--no-install"]) == 1
    assert (data_dir / "logs" / "launch.log").is_file()
    assert not (data_dir / "runtime" / "instance.json").exists()
    assert not (ROOT / "launch.log").exists()


def test_main_blocks_auto_maintenance_for_non_portable_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: True)
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: False)
    monkeypatch.setattr(
        launcher,
        "run_pip_install_with_fallback",
        lambda **_kwargs: pytest.fail("must not install with non-portable Python"),
    )
    monkeypatch.setattr(launcher, "launch_gui", lambda *_a, **_k: pytest.fail("must not launch"))
    assert launcher.main(["--data-dir", str(data_dir)]) == 1
    log_text = (data_dir / "logs" / "launch.log").read_text(encoding="utf-8")
    assert "自动维护仅允许在便携版 Python 中运行" in log_text
    assert "python_embeded" in log_text
    assert not (data_dir / "runtime" / "instance.json").exists()


# ---------------------------------------------------------------------------
# Single-instance lock
# ---------------------------------------------------------------------------


def test_instance_record_and_owner_only_cleanup(tmp_path: Path) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    record = launcher.make_instance_record()
    assert record["pid"] == os.getpid()
    assert record["marker"] == "openvts-live"
    assert record["exe"]
    assert record["create_time"] is not None
    launcher.write_instance_record(lock, record)

    assert launcher.cleanup_instance_lock(lock, owner_pid=record["pid"] + 1) is False
    assert lock.exists()
    assert launcher.cleanup_instance_lock(lock) is True
    assert not lock.exists()
    assert launcher.cleanup_instance_lock(lock) is False


def test_is_openvts_instance_verifies_live_pid_and_rejects_mismatches() -> None:
    with _sleeping_child() as child:
        record = _live_record(child.pid)
        assert launcher.is_openvts_instance(record) is True
        wrong_time = dict(record, create_time=(record["create_time"] or 0.0) + 100.0)
        assert launcher.is_openvts_instance(wrong_time) is False
        assert launcher.is_openvts_instance(dict(record, create_time=None)) is False
        assert launcher.is_openvts_instance(dict(record, exe=str(ROOT / "other.exe"))) is False
        assert launcher.is_openvts_instance(dict(record, marker="other")) is False
        assert launcher.is_openvts_instance(dict(record, pid=99999999)) is False
    assert launcher.is_openvts_instance(record) is False


def test_is_openvts_instance_fails_closed_when_recorded_exe_is_empty() -> None:
    with _sleeping_child() as child:
        record = _live_record(child.pid)
        assert launcher.is_openvts_instance(dict(record, exe="")) is False
        assert launcher.is_openvts_instance(dict(record, exe="   ")) is False
        assert launcher.is_openvts_instance(dict(record, exe=None)) is False


def test_is_openvts_instance_fails_closed_when_live_exe_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = str(launcher.PORTABLE_DIR / "python.exe")
    record = {"pid": 4242, "exe": exe, "create_time": 123.0, "marker": "openvts-live"}
    monkeypatch.setattr(
        launcher,
        "get_process_info",
        lambda _pid: {
            "pid": 4242,
            "alive": True,
            "exe": "",
            "cmdline": 'pythonw.exe "F:\\repo\\scripts\\launch_app.py"',
            "create_time": 123.0,
        },
    )
    assert launcher.is_openvts_instance(record) is (os.name != "nt")


def test_is_openvts_instance_fails_closed_without_ct_or_cmdline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = str(launcher.PORTABLE_DIR / "python.exe")
    record = {"pid": 4242, "exe": exe, "create_time": None, "marker": "openvts-live"}

    def fake_info(cmdline: str, create_time: float | None = None) -> dict[str, Any]:
        return {
            "pid": 4242,
            "alive": True,
            "exe": exe,
            "cmdline": cmdline,
            "create_time": create_time,
        }

    monkeypatch.setattr(launcher, "get_process_info", lambda _pid: fake_info(""))
    assert launcher.is_openvts_instance(record) is False
    assert launcher.is_openvts_instance(dict(record, create_time=123.0)) is False
    monkeypatch.setattr(
        launcher,
        "get_process_info",
        lambda _pid: fake_info('pythonw.exe "F:\\repo\\scripts\\launch_app.py"'),
    )
    assert launcher.is_openvts_instance(record) is True
    monkeypatch.setattr(
        launcher,
        "get_process_info",
        lambda _pid: fake_info("python -m openvts_live"),
    )
    assert launcher.is_openvts_instance(record) is True
    monkeypatch.setattr(
        launcher,
        "get_process_info",
        lambda _pid: fake_info("python unrelated_tool.py"),
    )
    assert launcher.is_openvts_instance(record) is False


def test_stale_lockfile_overwritten_silently(tmp_path: Path) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    with _sleeping_child() as child:
        dead_pid = child.pid
    launcher.write_instance_record(
        lock,
        {
            "pid": dead_pid,
            "create_time": 1.0,
            "exe": "C:\\missing\\python.exe",
            "marker": "openvts-live",
        },
    )
    should_continue, status, existing_pid = launcher.acquire_instance_lock(
        lock, interactive="none", emit=lambda _message: None
    )
    assert (should_continue, status, existing_pid) == (True, "acquired", None)
    assert launcher.read_instance_record(lock)["pid"] == os.getpid()
    launcher.cleanup_instance_lock(lock)


def test_live_instance_abort_decline_and_replace(tmp_path: Path) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    with _sleeping_child() as child:
        launcher.write_instance_record(lock, _live_record(child.pid))

        cont, status, pid = launcher.acquire_instance_lock(
            lock,
            abort_if_running=True,
            interactive="console",
            prompt_fn=lambda _p: pytest.fail("must not prompt when aborting"),
            emit=lambda _message: None,
        )
        assert (cont, status, pid) == (False, "aborted", child.pid)
        assert launcher.is_process_alive(child.pid)
        assert launcher.read_instance_record(lock)["pid"] == child.pid

        cont, status, pid = launcher.acquire_instance_lock(
            lock,
            interactive="console",
            prompt_fn=lambda _p: False,
            emit=lambda _message: None,
        )
        assert (cont, status, pid) == (False, "declined", child.pid)
        assert launcher.is_process_alive(child.pid)

        cont, status, pid = launcher.acquire_instance_lock(
            lock,
            interactive="gui",
            popup_fn=lambda _p: True,
            emit=lambda _message: None,
        )
        assert (cont, status, pid) == (True, "replaced", child.pid)
        assert not launcher.is_process_alive(child.pid)
        assert launcher.read_instance_record(lock)["pid"] == os.getpid()
        launcher.cleanup_instance_lock(lock)


def test_acquire_rechecks_identity_after_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    with _sleeping_child() as child:
        record = _live_record(child.pid)
        launcher.write_instance_record(lock, record)
        kill_calls: list[int] = []
        identity_valid = {"value": True}
        real_get_process_info = launcher.get_process_info

        def fake_get_process_info(pid: int) -> dict[str, Any] | None:
            info = real_get_process_info(pid)
            if (
                info
                and info.get("alive")
                and int(pid) == child.pid
                and not identity_valid["value"]
            ):
                info = dict(info, create_time=(info.get("create_time") or 0.0) + 50.0)
            return info

        monkeypatch.setattr(launcher, "get_process_info", fake_get_process_info)

        def prompt(_pid: int) -> bool:
            identity_valid["value"] = False
            return True

        cont, status, pid = launcher.acquire_instance_lock(
            lock,
            interactive="console",
            prompt_fn=prompt,
            kill_fn=lambda target_pid: kill_calls.append(target_pid) or True,
            emit=lambda _message: None,
        )
        assert (cont, status, pid) == (True, "acquired", None)
        assert kill_calls == []
        assert child.poll() is None
        assert launcher.read_instance_record(lock)["pid"] == os.getpid()
        launcher.cleanup_instance_lock(lock)


def test_acquire_passes_expected_record_to_terminate_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    with _sleeping_child() as child:
        record = _live_record(child.pid)
        launcher.write_instance_record(lock, record)
        captured: dict[str, Any] = {}

        def fake_terminate(
            pid: int,
            *,
            timeout: float = 3.0,
            expected_record: dict[str, Any] | None = None,
        ) -> bool:
            captured["pid"] = pid
            captured["expected_record"] = expected_record
            return True

        monkeypatch.setattr(launcher, "terminate_instance", fake_terminate)
        cont, status, pid = launcher.acquire_instance_lock(
            lock, replace_existing=True, emit=lambda _message: None
        )
        assert (cont, status, pid) == (True, "replaced", child.pid)
        assert captured == {"pid": child.pid, "expected_record": record}
        launcher.cleanup_instance_lock(lock)


def test_terminate_instance_rechecks_identity_before_graceful_and_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    record = {"pid": 4321, "create_time": 1.0, "exe": "x", "marker": "openvts-live"}
    monkeypatch.setattr(
        launcher,
        "_request_tree_terminate",
        lambda _pid, *, force: calls.append(force),
    )
    monkeypatch.setattr(launcher, "is_process_alive", lambda _pid: True)

    monkeypatch.setattr(launcher, "is_openvts_instance", lambda _record: False)
    assert launcher.terminate_instance(4321, timeout=0.0, expected_record=record) is True
    assert calls == []

    states = iter([True, False])
    monkeypatch.setattr(launcher, "is_openvts_instance", lambda _record: next(states, False))
    assert launcher.terminate_instance(4321, timeout=0.0, expected_record=record) is True
    assert calls == [False]


def test_acquire_instance_lock_serializes_concurrent_calls(tmp_path: Path) -> None:
    lock = tmp_path / "runtime" / "instance.json"
    barrier = threading.Barrier(2)

    def worker() -> tuple[bool, str, int | None]:
        barrier.wait(timeout=5)
        return launcher.acquire_instance_lock(
            lock, abort_if_running=True, emit=lambda _message: None
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker), pool.submit(worker)]
        results = [future.result(timeout=20) for future in futures]
    assert sorted(status for _cont, status, _pid in results) == ["aborted", "acquired"]
    aborted = next(result for result in results if result[1] == "aborted")
    assert aborted[0] is False
    assert aborted[2] == os.getpid()
    assert launcher.read_instance_record(lock)["pid"] == os.getpid()
    launcher.cleanup_instance_lock(lock)


def test_win32_named_mutex_serializes_critical_section(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Win32 named mutex only")
    lock = tmp_path / "runtime" / "instance.json"
    barrier = threading.Barrier(2)
    events: list[str] = []

    def worker(tag: str) -> None:
        barrier.wait(timeout=5)
        handle = launcher._acquire_win32_mutex(lock)
        assert handle is not None
        try:
            events.append(f"{tag}-enter")
            time.sleep(0.15)
            events.append(f"{tag}-exit")
        finally:
            launcher._release_win32_mutex(handle)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, "a"), pool.submit(worker, "b")]
        for future in futures:
            future.result(timeout=20)
    assert events in (
        ["a-enter", "a-exit", "b-enter", "b-exit"],
        ["b-enter", "b-exit", "a-enter", "a-exit"],
    )


def test_cli_abort_if_running_exits_without_killing(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    lock = data_dir / "runtime" / "instance.json"
    with _sleeping_child() as child:
        launcher.write_instance_record(lock, _live_record(child.pid))
        assert launcher.main(["--data-dir", str(data_dir), "--abort-if-running"]) == 0
        assert launcher.is_process_alive(child.pid)
        assert launcher.read_instance_record(lock)["pid"] == child.pid


def test_cli_shutdown_instance_terminates_verified_instance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    lock = data_dir / "runtime" / "instance.json"
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "launch_app.py"]
    )
    try:
        time.sleep(0.3)
        record = _live_record(proc.pid)
        launcher.write_instance_record(lock, record)
        rc = launcher.main(["--shutdown-instance", "--data-dir", str(data_dir)])
        assert rc == 0
        assert not launcher.is_process_alive(proc.pid)
        assert not lock.exists()
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["terminated"] is True
        assert payload["pid"] == proc.pid
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


def test_cli_shutdown_instance_is_noop_when_not_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "missing_data"
    assert launcher.main(["--shutdown-instance", "--data-dir", str(data_dir)]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {"status": "ok", "terminated": False, "reason": "not_running"}
    assert not data_dir.exists()

    stale_dir = tmp_path / "stale_data"
    lock = stale_dir / "runtime" / "instance.json"
    launcher.write_instance_record(
        lock,
        {"pid": 99999999, "create_time": 1.0, "exe": "missing.exe", "marker": "openvts-live"},
    )
    assert launcher.main(["--shutdown-instance", "--data-dir", str(stale_dir)]) == 0
    payload2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload2 == {"status": "ok", "terminated": False, "reason": "stale_or_mismatch"}


def test_cli_replace_existing_kills_old_instance_and_cleans_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    lock = data_dir / "runtime" / "instance.json"
    launched: list[dict[str, Any]] = []
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)

    def fake_launch(data_dir_arg: Path, **kwargs: Any) -> int:
        launched.append({"data_dir": data_dir_arg, **kwargs})
        return 0

    monkeypatch.setattr(launcher, "launch_gui", fake_launch)
    with _sleeping_child() as child:
        launcher.write_instance_record(lock, _live_record(child.pid))
        rc = launcher.main(["--data-dir", str(data_dir), "--replace-existing", "--no-vts"])
        assert rc == 0
        assert not launcher.is_process_alive(child.pid)
    assert launched
    assert launched[-1]["data_dir"] == data_dir
    assert launched[-1]["connect_vts"] is False
    assert (data_dir / "config.yaml").is_file()
    assert not lock.exists()
