"""Isolated regressions for failure logging, Notepad confirmation, and wheel repair
(introduced in v0.7.3).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
LAUNCHER_PY = SCRIPTS / "launch_app.py"
LAUNCHER_CS = ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
DEFAULT_CSC = Path(r"C:\WINDOWS\Microsoft.NET\Framework64\v4.0.30319\csc.exe")


def _find_powershell() -> str | None:
    override = os.environ.get("OPENVTS_TEST_POWERSHELL", "").strip()
    if override:
        return override
    if sys.platform == "win32":
        return shutil.which("powershell.exe") or shutil.which("pwsh")
    return shutil.which("pwsh")


def _find_csc() -> str | None:
    if DEFAULT_CSC.is_file():
        return str(DEFAULT_CSC)
    return shutil.which("csc")


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _clean_fixture_env(**updates: str) -> dict[str, str]:
    """Return an isolated subprocess env that never inherits host Python encoding state."""
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "PYTHONLEGACYWINDOWSSTDIO",
    ):
        env.pop(key, None)
    env.update(updates)
    return env


def _write_python_version_shim(directory: Path, version: str) -> Path:
    """Write a tiny Windows command shim for deterministic bootstrap version checks."""
    path = directory / f"python_{version.replace('.', '_')}.cmd"
    path.write_text(f"@echo off\r\necho {version}\r\nexit /b 0\r\n", encoding="ascii")
    return path


def _copy_packaged_launcher(root: Path, launcher_source: Path | None = None) -> Path:
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    target = app_dir / "launch_app.py"
    shutil.copy2(launcher_source or LAUNCHER_PY, target)
    shutil.copy2(ROOT / "pyproject.toml", app_dir / "pyproject.toml")
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"name": "OpenVTS-Live", "version": "0.7.4", "layout": "packaged"}),
        encoding="utf-8",
    )
    return target


def _build_openvts_wheel(
    path: Path,
    version: str = "0.7.4",
    *,
    stub_mcp_server_entry: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"openvts_live-{version}.dist-info"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted((ROOT / "src" / "openvts_live").rglob("*.py")):
            if "__pycache__" in source.parts:
                continue
            rel = source.relative_to(ROOT / "src" / "openvts_live").as_posix()
            if rel == "__init__.py":
                continue
            if stub_mcp_server_entry and rel in ("mcp_server/__init__.py", "mcp_server/server.py"):
                continue
            archive.write(source, f"openvts_live/{rel}")
        init_source = (ROOT / "src" / "openvts_live" / "__init__.py").read_text(
            encoding="utf-8"
        )
        if f'__version__ = "{version}"' not in init_source:
            init_source = f'__version__ = "{version}"\n'
        archive.writestr("openvts_live/__init__.py", init_source)
        if stub_mcp_server_entry:
            archive.writestr(
                "openvts_live/mcp_server/__init__.py",
                "from openvts_live.mcp_server.server import create_mcp_server\n"
                '__all__ = ["create_mcp_server"]\n',
            )
            archive.writestr(
                "openvts_live/mcp_server/server.py",
                "from mcp.server.mcpserver import MCPServer\n\n"
                "def create_mcp_server():\n"
                "    return MCPServer()\n",
            )
        archive.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: openvts-live\nVersion: {version}\n",
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: openvts-tests\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{dist_info}/RECORD", "")
    return path


def _build_stub_wheel(
    directory: Path, dist_name: str, version: str, module_name: str
) -> Path:
    normalized_dist = re.sub(r"[-_.]+", "_", dist_name).lower()
    normalized_ver = re.sub(r"[^A-Za-z0-9.]", "_", version)
    dist_info = f"{normalized_dist}-{normalized_ver}.dist-info"
    path = directory / f"{normalized_dist}-{normalized_ver}-py3-none-any.whl"
    package_file = module_name.replace(".", "/") + "/__init__.py"
    extra_files: dict[str, str] = {}
    if normalized_dist == "mcp" and version.startswith("2."):
        extra_files["mcp/server/__init__.py"] = ""
        extra_files["mcp/server/mcpserver.py"] = "class MCPServer:\n    pass\n"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(package_file, "")
        for rel, content in extra_files.items():
            archive.writestr(rel, content)
        archive.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n",
        )
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: openvts-tests\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n",
        )
        record_entries = [package_file, *extra_files.keys(), f"{dist_info}/METADATA", f"{dist_info}/WHEEL", f"{dist_info}/RECORD"]
        archive.writestr(
            f"{dist_info}/RECORD",
            "".join(f"{name},,\n" for name in record_entries),
        )
    return path


_CSHARP_PROBE_MAIN = r'''
internal static class OpenVtsDiagnosticsProbe
{
    private static Dictionary<string, string> values;

    private static string Arg(string key, string fallback)
    {
        string value;
        return values.TryGetValue(key, out value) ? value : fallback;
    }

    private static void Append(string path, string text)
    {
        File.AppendAllText(path, text, new UTF8Encoding(false));
    }

    private static void Main(string[] args)
    {
        values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string raw in args)
        {
            int eq = raw.IndexOf('=');
            if (eq > 0) values[raw.Substring(0, eq)] = raw.Substring(eq + 1);
        }
        string mode = Arg("mode", "report");
        string dataDir = Arg("dataDir", "");
        string resultFile = Arg("result", "");
        if (mode == "rolling")
        {
            string logsDir = Path.Combine(dataDir, "logs");
            string payload = new string('r', 600000);
            for (int i = 0; i < 4; i++) FailureLogging.AppendRollingLog(logsDir, payload);
            File.WriteAllText(resultFile, "ROLLING_OK\n", new UTF8Encoding(false));
            return;
        }
        if (mode == "sanitize")
        {
            string source = Arg("source", "");
            string text = Arg("text", "");
            File.WriteAllText(
                resultFile,
                "SOURCE=" + FailureLogging.SanitizeSource(source) +
                "\nTEXT=" + FailureLogging.SanitizeText(text) + "\n",
                new UTF8Encoding(false));
            return;
        }
        bool interactive = Arg("interactive", "1") == "1";
        bool okDecision = Arg("decision", "ok") == "ok";
        bool openOk = Arg("open", "ok") == "ok";
        int repeats = 1;
        int.TryParse(Arg("repeats", "1"), out repeats);
        int exitCode = 1;
        int.TryParse(Arg("exitCode", "1"), out exitCode);
        string action = Arg("action", "运行环境修复");
        string mirror = Arg("mirror", "cn");
        string stage = Arg("stage", "安装运行依赖");
        string cause = Arg("cause", "应用组件恢复后校验失败（期望版本 0.7.4，当前版本 0.7.4）");

        int confirmCount = 0;
        int openCount = 0;
        int notifyCount = 0;
        string dialogFile = resultFile + ".dialog";
        string openFile = resultFile + ".open";
        string notifyFile = resultFile + ".notify";
        foreach (string stale in new string[] { dialogFile, openFile, notifyFile, resultFile })
        {
            if (File.Exists(stale)) File.Delete(stale);
        }
        FailureLogging.ConfirmDialog = delegate(string title, string body)
        {
            confirmCount++;
            Append(dialogFile, title + "\n" + body + "\n---\n");
            return okDecision ? DialogResult.OK : DialogResult.Cancel;
        };
        FailureLogging.OpenLog = delegate(string path, out string error)
        {
            openCount++;
            Append(openFile, path + "\n");
            error = openOk ? "" : "模拟记事本启动失败";
            return openOk;
        };
        FailureLogging.Notify = delegate(string title, string body, bool error)
        {
            notifyCount++;
            Append(notifyFile, title + "\n" + body + "\n---\n");
        };

        List<string> writtenFlags = new List<string>();
        List<string> promptedFlags = new List<string>();
        List<string> fallbackFlags = new List<string>();
        List<string> logPaths = new List<string>();
        List<string> writeErrors = new List<string>();
        List<string> openErrors = new List<string>();
        for (int i = 0; i < repeats; i++)
        {
            FailureAttempt attempt = FailureLogging.NewAttempt(action, mirror);
            attempt.RecordStdout("正在尝试下载 Python 3.11.9 便携包：https://user:pass@mirror.example/python.zip?token=querysecret&x=1");
            attempt.RecordStdout("[PIP_DL] file=demo.whl size=1.0 MB");
            attempt.RecordStderr("stderr 详情：No module named 'pydantic'");
            attempt.RecordStderr("Authorization: Bearer eyJsecretToken123456");
            attempt.RecordStderr("Cookie: a=1; b=2 secret");
            attempt.SetStage(stage);
            attempt.SetExitCode(exitCode);
            attempt.SetCause(
                cause + " #" +
                (i + 1).ToString(System.Globalization.CultureInfo.InvariantCulture));
            attempt.SetSelectedSource("https://user:pass@mirror.example/python.zip?token=querysecret");
            FailureReportResult report = FailureLogging.Report(
                attempt, dataDir, "0.7.4", "packaged", interactive);
            logPaths.Add(report.LogPath ?? "");
            writtenFlags.Add(report.LogWritten ? "1" : "0");
            promptedFlags.Add(report.Prompted ? "1" : "0");
            fallbackFlags.Add(report.FallbackShown ? "1" : "0");
            writeErrors.Add(report.WriteError ?? "");
            openErrors.Add(report.OpenError ?? "");
        }
        StringBuilder builder = new StringBuilder();
        CultureInfo ci = System.Globalization.CultureInfo.InvariantCulture;
        builder.AppendLine("CONFIRM_COUNT=" + confirmCount.ToString(ci));
        builder.AppendLine("OPEN_COUNT=" + openCount.ToString(ci));
        builder.AppendLine("NOTIFY_COUNT=" + notifyCount.ToString(ci));
        builder.AppendLine("LOG_PATHS=" + string.Join("|", logPaths.ToArray()));
        builder.AppendLine("LOG_WRITTEN=" + string.Join(",", writtenFlags.ToArray()));
        builder.AppendLine("PROMPTED=" + string.Join(",", promptedFlags.ToArray()));
        builder.AppendLine("FALLBACK=" + string.Join(",", fallbackFlags.ToArray()));
        builder.AppendLine("WRITE_ERROR=" + string.Join("|", writeErrors.ToArray()));
        builder.AppendLine("OPEN_ERROR=" + string.Join("|", openErrors.ToArray()));
        string lastPath = logPaths.Count > 0 ? logPaths[logPaths.Count - 1] : "";
        builder.AppendLine("NOTEPAD_ARGS=" + FailureLogging.BuildNotepadArguments(lastPath));
        File.WriteAllText(resultFile, builder.ToString(), new UTF8Encoding(false));
    }
}
'''


@pytest.fixture(scope="module")
def csharp_probe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if sys.platform != "win32":
        pytest.skip("Windows .NET Framework csc.exe only")
    csc = _find_csc()
    if not csc:
        pytest.skip("csc.exe not available")
    source = LAUNCHER_CS.read_text(encoding="utf-8")
    start = source.index("    internal delegate DialogResult FailureConfirmHandler")
    end = source.index("    internal static class AppVersion")
    probe_source = (
        "using System;\nusing System.Collections.Generic;\nusing System.Diagnostics;\n"
        "using System.Globalization;\nusing System.IO;\nusing System.Text;\n"
        "using System.Text.RegularExpressions;\nusing System.Windows.Forms;\n"
        + source[start:end]
        + _CSHARP_PROBE_MAIN
    )
    build_dir = tmp_path_factory.mktemp("csharp_diag_probe")
    source_file = build_dir / "Probe.cs"
    source_file.write_text(probe_source, encoding="utf-8")
    exe = build_dir / "Probe.exe"
    result = subprocess.run(
        [
            csc,
            "/nologo",
            "/target:exe",
            "/platform:x64",
            f"/out:{exe}",
            "/r:System.dll",
            "/r:System.Drawing.dll",
            "/r:System.Windows.Forms.dll",
            "/r:System.Core.dll",
            str(source_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return exe


def _run_probe(probe: Path, *args: str) -> dict[str, str]:
    result = subprocess.run(
        [str(probe), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=True,
    )
    assert result.returncode == 0
    return {}


def _read_probe_result(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            data[key] = value
    return data


@pytest.mark.skipif(sys.platform != "win32", reason="Windows C# diagnostics probe only")
def test_csharp_failure_log_confirm_notepad_and_retry_isolated(
    csharp_probe: Path, tmp_path: Path
) -> None:
    data_dir = tmp_path / "D 盘 安装 测试" / "数据 目录"
    data_dir.mkdir(parents=True)
    result_file = tmp_path / "probe_result.txt"
    _run_probe(
        csharp_probe,
        "mode=report",
        f"dataDir={data_dir}",
        f"result={result_file}",
        "interactive=1",
        "decision=ok",
        "open=ok",
        "repeats=2",
        "mirror=cn",
    )
    info = _read_probe_result(result_file)
    assert info["CONFIRM_COUNT"] == "2"
    assert info["OPEN_COUNT"] == "2"
    assert info["LOG_WRITTEN"] == "1,1"
    paths = [Path(item) for item in info["LOG_PATHS"].split("|")]
    assert len(paths) == 2 and paths[0] != paths[1]
    assert all(path.is_file() for path in paths)
    assert all(path.parent == data_dir / "logs" for path in paths)
    assert "#2" in paths[1].read_text(encoding="utf-8")
    assert "#1" not in paths[1].read_text(encoding="utf-8")
    open_marker = result_file.parent / "probe_result.txt.open"
    opened = [Path(line) for line in open_marker.read_text(encoding="utf-8").splitlines()]
    assert opened == paths
    assert "\"" in info["NOTEPAD_ARGS"] and " " in info["NOTEPAD_ARGS"]
    assert "D 盘 安装 测试" in info["NOTEPAD_ARGS"]

    text = paths[0].read_text(encoding="utf-8")
    for required in (
        "time_utc:",
        "app_version: 0.7.4",
        "layout: packaged",
        "mirror_mode_selected: cn (国内源)",
        "action: 运行环境修复",
        "stage: 安装运行依赖",
        "exit_code: 1",
        "actual_sources:",
        "https://mirror.example/python.zip",
        "selected_source: https://mirror.example/python.zip",
        "No module named 'pydantic'",
    ):
        assert required in text, required
    for secret in (
        "user:pass",
        "querysecret",
        "eyJsecretToken123456",
        "b=2 secret",
    ):
        assert secret not in text
    assert "***" in text

    # Cancel/close must not open Notepad.
    cancel_result = tmp_path / "cancel_result.txt"
    _run_probe(
        csharp_probe,
        "mode=report",
        f"dataDir={data_dir}",
        f"result={cancel_result}",
        "interactive=1",
        "decision=cancel",
        "open=ok",
    )
    cancel = _read_probe_result(cancel_result)
    assert cancel["CONFIRM_COUNT"] == "1"
    assert cancel["OPEN_COUNT"] == "0"
    assert cancel["FALLBACK"] == "0"
    dialog_text = (tmp_path / "cancel_result.txt.dialog").read_text(encoding="utf-8")
    assert "是否使用系统记事本打开本次日志" in dialog_text
    assert str(Path(cancel["LOG_PATHS"])) in dialog_text

    # Non-interactive/silent mode must not prompt or open.
    silent_result = tmp_path / "silent_result.txt"
    _run_probe(
        csharp_probe,
        "mode=report",
        f"dataDir={data_dir}",
        f"result={silent_result}",
        "interactive=0",
        "decision=ok",
        "open=ok",
    )
    silent = _read_probe_result(silent_result)
    assert silent["CONFIRM_COUNT"] == "0"
    assert silent["OPEN_COUNT"] == "0"
    assert silent["PROMPTED"] == "0"
    assert Path(silent["LOG_PATHS"]).is_file()

    # Notepad failure must show an accurate manual fallback.
    open_fail_result = tmp_path / "open_fail_result.txt"
    _run_probe(
        csharp_probe,
        "mode=report",
        f"dataDir={data_dir}",
        f"result={open_fail_result}",
        "interactive=1",
        "decision=ok",
        "open=fail",
    )
    open_fail = _read_probe_result(open_fail_result)
    assert open_fail["OPEN_COUNT"] == "1"
    assert open_fail["FALLBACK"] == "1"
    notify_text = (tmp_path / "open_fail_result.txt.notify").read_text(encoding="utf-8")
    assert "无法使用系统记事本打开" in notify_text
    assert "模拟记事本启动失败" in notify_text
    assert str(Path(open_fail["LOG_PATHS"])) in notify_text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows C# diagnostics probe only")
def test_csharp_unwritable_log_reports_path_and_never_opens_notepad(
    csharp_probe: Path, tmp_path: Path
) -> None:
    data_dir = tmp_path / "只读 数据目录"
    (data_dir / "logs").parent.mkdir(parents=True)
    (data_dir / "logs").write_text("not a directory", encoding="utf-8")
    result_file = tmp_path / "unwritable.txt"
    _run_probe(
        csharp_probe,
        "mode=report",
        f"dataDir={data_dir}",
        f"result={result_file}",
        "interactive=1",
        "decision=ok",
        "open=ok",
    )
    info = _read_probe_result(result_file)
    assert info["LOG_WRITTEN"] == "0"
    assert info["OPEN_COUNT"] == "0"
    assert info["FALLBACK"] == "1"
    notify_text = (tmp_path / "unwritable.txt.notify").read_text(encoding="utf-8")
    assert "日志无法写入" in notify_text
    assert "只读 数据目录" in notify_text
    assert info["WRITE_ERROR"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows C# diagnostics probe only")
def test_csharp_rolling_log_is_size_bounded(csharp_probe: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "rolling 数据"
    data_dir.mkdir()
    result_file = tmp_path / "rolling.txt"
    _run_probe(
        csharp_probe,
        "mode=rolling",
        f"dataDir={data_dir}",
        f"result={result_file}",
    )
    logs = data_dir / "logs"
    assert (logs / "launcher.log").is_file()
    assert (logs / "launcher.log.1").is_file()
    assert (logs / "launcher.log.2").is_file()
    assert (logs / "launcher.log").stat().st_size <= 1024 * 1024
    assert not (logs / "launcher.log.3").exists()


def test_csharp_failure_logging_contract_and_compilation() -> None:
    source = LAUNCHER_CS.read_text(encoding="utf-8")
    for token in (
        "FailureLogging.Report(",
        "FailureLogging.NewAttempt(",
        "MessageBoxButtons.OKCancel",
        "notepad.exe",
        "launcher-failure-",
        "MaxRollingLogBytes",
        "actual_sources:",
        "mirror_mode_selected:",
        "exit_code:",
        "失败阶段：",
        "!options.IsNonInteractive()",
        "启动失败了。要自动检查并修复运行环境吗？",
    ):
        if token == "启动失败了。要自动检查并修复运行环境吗？":
            assert token not in source
        else:
            assert token in source, token
    if sys.platform != "win32":
        pytest.skip("Windows .NET Framework csc.exe only")
    csc = _find_csc()
    if not csc:
        pytest.skip("csc.exe unavailable")


def test_powershell_logging_redaction_rotation_and_unwritable_fallback(tmp_path: Path) -> None:
    shell = _find_powershell()
    if not shell:
        pytest.skip("PowerShell not available")
    data_dir = tmp_path / "D 盘 数据 日志"
    data_dir.mkdir()
    rotate_dir = tmp_path / "D 盘 轮转 日志"
    rotate_dir.mkdir()
    script = tmp_path / "probe_storage_log.ps1"
    common = (SCRIPTS / "storage_common.ps1").resolve()
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{common}'\n"
        f"$data = '{data_dir}'\n"
        "$source = Get-OpenVtsSourceDisplay -Url "
        "'https://user:pass@mirror.example/x?token=secret123&a=1'\n"  # noqa: E501
        "$red = Get-OpenVtsRedactedLogText -Text "
        "'https://u:p@proxy.example/p?token=abc Authorization: Bearer eyJsecret123 "
        "Cookie: a=1; b=2 secret API_KEY=sk-secret-123456'\n"  # noqa: E501
        "$saved = Write-OpenVtsFailureLog -DataRoot $data -Component 'bootstrap-test' "
        "-Stage '下载包' -Message 'No module named pydantic' -MirrorMode 'cn' -ExitCode 7 "
        "-ActualSources @('https://u:p@mirror.example/pkg.whl?sig=secret',"
        "'https://mirror2.example/file.zip?token=x')\n"  # noqa: E501
        f"$rotate = '{rotate_dir}'\n"
        "for ($i = 0; $i -lt 4; $i++) { $null = Write-OpenVtsDataLog "
        "-DataRoot $rotate -Component 'big' -Message ('x' * 600000) }\n"  # noqa: E501
        "$badRoot = Join-Path (Split-Path -Parent $data) 'logs-blocked-data'\n"
        "New-Item -ItemType Directory -Force -Path $badRoot | Out-Null\n"
        "Set-Content -LiteralPath (Join-Path $badRoot 'logs') -Value 'blocked'\n"
        "$badSaved = Write-OpenVtsDataLog -DataRoot $badRoot "
        "-Component 'bootstrap' -Message 'boom'\n"
        "$badErr = [string]$script:OpenVtsLastLogError\n"
        f"Write-Output ('SOURCE=' + $source)\n"
        f"Write-Output ('RED=' + $red)\n"
        f"Write-Output ('SAVED=' + $saved)\n"
        f"Write-Output ('BAD_SAVED=' + $badSaved)\n"
        f"Write-Output ('BAD_ERR=' + $badErr)\n",
        encoding="utf-8-sig",
    )
    env = _clean_fixture_env(OPENVTS_APP_VERSION="0.7.4")
    result = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout
    assert "SOURCE=https://mirror.example/x" in output
    assert "SAVED=True" in output
    assert "BAD_SAVED=False" in output
    assert "BAD_ERR=" in output
    red_line = next(line for line in output.splitlines() if line.startswith("RED="))
    secrets = ("user:pass", "u:p", "token=abc", "eyJsecret123", "b=2 secret", "sk-secret-123456")
    for secret in secrets:
        assert secret not in red_line
    assert "***" in red_line
    log = data_dir / "logs" / "launch.log"
    assert log.is_file()
    all_logs = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((data_dir / "logs").glob("launch.log*"))
    )
    assert "version=0.7.4" in all_logs
    assert "mirror_mode=cn (国内源)" in all_logs
    assert "stage=下载包" in all_logs
    assert "exit_code=7" in all_logs
    assert "actual_sources=" in all_logs
    assert "No module named pydantic" in all_logs
    for secret in ("user:pass", "u:p", "sig=secret", "token=x"):
        assert secret not in all_logs
    rotated_log = rotate_dir / "logs" / "launch.log"
    assert rotated_log.is_file() and (rotate_dir / "logs" / "launch.log.1").is_file()
    assert (rotate_dir / "logs" / "launch.log.2").is_file()
    assert rotated_log.stat().st_size <= 1024 * 1024


def test_python_launch_log_includes_version_redacts_and_rotates(tmp_path: Path) -> None:
    launcher = _load_module("ovts_launch_python_log_rotation", LAUNCHER_PY)
    data_dir = tmp_path / "data 日志"
    data_dir.mkdir()
    first = launcher.log_launch_failure(
        "失败 https://user:pass@example.test/x?token=secret123 Authorization: Bearer topsecret123",
        data_dir=data_dir,
        context="maintain",
    )
    assert first == data_dir / "logs" / "launch.log"
    content = first.read_text(encoding="utf-8")
    assert "[version=0.7.12]" in content
    assert "user:pass" not in content and "secret123" not in content
    assert "topsecret123" not in content
    for _ in range(4):
        launcher.log_launch_failure("x" * 600000, data_dir=data_dir, context="big")
    logs = data_dir / "logs"
    assert (logs / "launch.log.1").is_file()
    assert (logs / "launch.log.2").is_file()
    assert (logs / "launch.log").stat().st_size <= 1024 * 1024


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap fixture only")
def test_bootstrap_portable_failure_logs_utf8_child_and_handles_chinese_space_paths(
    tmp_path: Path,
) -> None:
    shell = _find_powershell()
    csc = _find_csc()
    if not shell or not csc:
        pytest.skip("Windows PowerShell/csc unavailable")
    install_root = tmp_path / "D 盘 安装 目录"
    app_dir = install_root / "runtime" / "app"
    python_dir = install_root / "runtime" / "python"
    app_dir.mkdir(parents=True)
    python_dir.mkdir(parents=True)
    for name in ("bootstrap_portable.ps1", "storage_common.ps1", "launch_app.py"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"name": "OpenVTS-Live", "version": "0.7.4"}), encoding="utf-8"
    )
    (app_dir / "openvts_live-0.7.4-py3-none-any.whl").write_bytes(b"fake-wheel")
    fake_source = tmp_path / "fake_python.cs"
    fake_source.write_text(
        "using System;\nusing System.IO;\nusing System.Linq;\nusing System.Text;\n"
        "class FakePython {\n"
        "  static int Main(string[] args) {\n"
        "    string utf8 = Environment.GetEnvironmentVariable(\"PYTHONUTF8\");\n"
        "    string io = Environment.GetEnvironmentVariable(\"PYTHONIOENCODING\");\n"
        "    if (utf8 != \"1\" || !string.Equals(io, \"utf-8\", "
        "StringComparison.OrdinalIgnoreCase)) {\n"
        "      Console.Error.WriteLine(\"missing utf8 env\"); return 9;\n"
        "    }\n"
        "    if (args.Length >= 3 && args[0] == \"-m\" && args[1] == \"pip\") "
        "{ Console.WriteLine(\"pip 99\"); return 0; }\n"  # noqa: E501
        "    if (args.Length >= 2 && args[0] == \"-c\") "
        "{ Console.WriteLine(\"3.11.9\"); return 0; }\n"  # noqa: E501
        "    if (args.Any(a => a.EndsWith(\"--maintain\", StringComparison.Ordinal))) {\n"
        "      string marker = Environment.GetEnvironmentVariable(\"OPENVTS_FAKE_MARKER\");\n"
        "      if (!string.IsNullOrEmpty(marker)) File.WriteAllText("
        "marker, string.Join(\"|\", args), new UTF8Encoding(false));\n"  # noqa: E501
        "      Console.OutputEncoding = new UTF8Encoding(false);\n"
        "      Console.WriteLine(\"主进程输出：准备运行依赖失败\");\n"
        "      Console.Error.WriteLine(\"stderr 详情：No module named 'pydantic'\");\n"
        "      return 7;\n"
        "    }\n"
        "    if (args.Any(a => a.EndsWith(\"--probe-ready\", StringComparison.Ordinal))) "
        "return 0;\n"
        "    return 0;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    fake_exe = python_dir / "python.exe"
    compiled = subprocess.run(
        [csc, "/nologo", "/target:exe", "/platform:x64", f"/out:{fake_exe}", str(fake_source)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    shutil.copy2(fake_exe, python_dir / "pythonw.exe")
    (python_dir / "python311.dll").write_bytes(b"")
    (python_dir / "python311.zip").write_bytes(b"")

    data_dir = install_root / "data"
    marker = tmp_path / "fake_python_args.txt"
    env = _clean_fixture_env()
    env.update(
        {
            "OPENVTS_APP_ROOT": str(install_root),
            "OPENVTS_PACKAGED": "1",
            "OPENVTS_MIRROR_MODE": "global",
            "OPENVTS_STORAGE_REQUIRED_BYTES": "1",
            "OPENVTS_FAKE_MARKER": str(marker),
            "OPENVTS_APP_VERSION": "0.7.4",
        }
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_portable.ps1"),
            "-DataDir",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "启动环境准备失败：" in result.stdout
    log = data_dir / "logs" / "launch.log"
    assert log.is_file()
    text = log.read_text(encoding="utf-8", errors="replace")
    for expected in (
        "version=0.7.4",
        "mirror_mode=global (海外源)",
        "stage=安装运行依赖与应用组件",
        "exit_code=1",
        "主进程输出：准备运行依赖失败",
        "stderr 详情：No module named 'pydantic'",
        "运行依赖安装/维护失败（退出码 7）",
        "actual_sources=(none recorded)",
    ):
        assert expected in text, expected
    assert "\ufffd" not in text
    assert marker.is_file()
    recorded_args = marker.read_text(encoding="utf-8")
    assert str(data_dir) in recorded_args


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap fixture only")
def test_bootstrap_portable_logs_first_run_without_python_and_reports_unwritable_log(
    tmp_path: Path,
) -> None:
    shell = _find_powershell()
    if not shell:
        pytest.skip("Windows PowerShell unavailable")
    install_root = tmp_path / "D 盘 无 Python"
    app_dir = install_root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_portable.ps1", "storage_common.ps1", "launch_app.py"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"name": "OpenVTS-Live", "version": "0.7.4"}), encoding="utf-8"
    )
    data_dir = install_root / "data"
    env = _clean_fixture_env()
    env.update(
        {
            "OPENVTS_APP_ROOT": str(install_root),
            "OPENVTS_PACKAGED": "1",
            "OPENVTS_MIRROR_MODE": "cn",
            "OPENVTS_STORAGE_REQUIRED_BYTES": "999999999999999",
            "OPENVTS_APP_VERSION": "0.7.4",
        }
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_portable.ps1"),
            "-DataDir",
            str(data_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
    )
    assert result.returncode == 1
    log = data_dir / "logs" / "launch.log"
    assert log.is_file()
    text = log.read_text(encoding="utf-8")
    assert "version=0.7.4" in text
    assert "mirror_mode=cn (国内源)" in text
    assert "stage=检查存储目录与空间" in text
    assert "exit_code=1" in text
    assert "磁盘空间不足" in text
    assert str(data_dir) in text
    assert "需要：" in text and "可用：" in text
    assert "请查看日志：" in result.stdout

    # Unwritable log destination must fail with an explicit fallback, not claim success.
    blocked_root = tmp_path / "D 盘 只读"
    blocked_app = blocked_root / "runtime" / "app"
    blocked_app.mkdir(parents=True)
    for name in ("bootstrap_portable.ps1", "storage_common.ps1", "launch_app.py"):
        shutil.copy2(SCRIPTS / name, blocked_app / name)
    blocked_data = blocked_root / "data"
    blocked_data.mkdir()
    (blocked_data / "logs").write_text("file blocking logs dir", encoding="utf-8")
    blocked_env = env.copy()
    blocked_env["OPENVTS_APP_ROOT"] = str(blocked_root)
    blocked = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(blocked_app / "bootstrap_portable.ps1"),
            "-DataDir",
            str(blocked_data),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=blocked_env,
    )
    assert blocked.returncode == 1
    assert "日志无法写入：" in blocked.stdout
    assert "请检查目标目录是否只读或磁盘空间是否充足" in blocked.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap fixture only")
def test_bootstrap_voicelab_low_space_failure_logs_to_app_data_directory(
    tmp_path: Path,
) -> None:
    shell = _find_powershell()
    if not shell:
        pytest.skip("Windows PowerShell unavailable")
    root = tmp_path / "D 盘 语音 安装"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_voicelab.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    env = _clean_fixture_env()
    env.update(
        {
            "OPENVTS_APP_ROOT": str(root),
            "OPENVTS_PACKAGED": "1",
            "OPENVTS_MIRROR_MODE": "cn",
            "OPENVTS_STORAGE_REQUIRED_BYTES": "999999999999999",
            "OPENVTS_APP_VERSION": "0.7.4",
        }
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_voicelab.ps1"),
            "-TargetDir",
            str(data_dir / "tts_runtime"),
            "-DataRoot",
            str(data_dir),
            "-MirrorMode",
            "cn",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 1
    assert "[ERROR]" in result.stdout
    log = data_dir / "logs" / "launch.log"
    assert log.is_file()
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "[voicelab]" in text
    assert "stage=legacy_retired" in text
    assert "exit_code=1" in text
    assert "OpenVoice V2" in text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap fixture only")
def test_bootstrap_cosyvoice_preflight_failures_log_to_app_data(tmp_path: Path) -> None:
    shell = _find_powershell()
    if not shell:
        pytest.skip("Windows PowerShell unavailable")
    cases = (
        (
            "cosyvoice",
            "bootstrap_cosyvoice.ps1",
            [
                "-PythonExe",
                sys.executable,
                "-MirrorMode",
                "global",
                "-SkipModels",
                "-SkipWetext",
            ],
            "[cosyvoice]",
            "mirror_mode=global (海外源)",
        ),
    )
    for component, script_name, extra_args, component_tag, mirror_line in cases:
        if component == "cosyvoice":
            python_311 = _write_python_version_shim(tmp_path, "3.11.9")
            extra_args = [
                "-PythonExe",
                str(python_311),
                "-MirrorMode",
                "global",
                "-SkipModels",
                "-SkipWetext",
            ]
        root = tmp_path / f"D 盘 {component} 安装"
        app_dir = root / "runtime" / "app"
        app_dir.mkdir(parents=True)
        for name in (script_name, "storage_common.ps1"):
            shutil.copy2(SCRIPTS / name, app_dir / name)
        data_dir = root / "data"
        env = _clean_fixture_env()
        env.update(
            {
                "OPENVTS_APP_ROOT": str(root),
                "OPENVTS_PACKAGED": "1",
                "OPENVTS_STORAGE_REQUIRED_BYTES": "999999999999999",
                "OPENVTS_APP_VERSION": "0.7.4",
            }
        )
        result = subprocess.run(
            [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(app_dir / script_name),
                "-TargetDir",
                str(data_dir / "tts_runtime"),
                "-DataRoot",
                str(data_dir),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            env=env,
        )
        assert result.returncode == 1, (component, result.stdout, result.stderr)
        log = data_dir / "logs" / "launch.log"
        assert log.is_file(), component
        text = log.read_text(encoding="utf-8", errors="replace")
        assert component_tag in text, component
        assert "version=0.7.4" in text, component
        assert mirror_line in text, component
        assert "exit_code=1" in text, component
        assert "磁盘空间不足" in text, component


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap fixture only")
def test_bootstrap_cosyvoice_rejects_python_312_and_logs_chinese_reason(
    tmp_path: Path,
) -> None:
    shell = _find_powershell()
    if not shell:
        pytest.skip("Windows PowerShell unavailable")
    root = tmp_path / "D 盘 cosyvoice 312 安装"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_cosyvoice.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    python_312 = _write_python_version_shim(tmp_path, "3.12.16")
    data_dir = root / "data"
    env = _clean_fixture_env()
    env.update(
        {
            "OPENVTS_APP_ROOT": str(root),
            "OPENVTS_PACKAGED": "1",
            "OPENVTS_STORAGE_REQUIRED_BYTES": "999999999999999",
            "OPENVTS_APP_VERSION": "0.7.4",
        }
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_cosyvoice.ps1"),
            "-TargetDir",
            str(data_dir / "tts_runtime"),
            "-DataRoot",
            str(data_dir),
            "-PythonExe",
            str(python_312),
            "-MirrorMode",
            "global",
            "-SkipModels",
            "-SkipWetext",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 1
    assert "[ERROR]" in result.stdout
    log = data_dir / "logs" / "launch.log"
    assert log.is_file()
    text = log.read_text(encoding="utf-8", errors="replace")
    for expected in (
        "[cosyvoice]",
        "version=0.7.4",
        "mirror_mode=global (海外源)",
        "stage=检查 Python 3.11 环境",
        "exit_code=1",
        "Python 3.11.x (detected: '3.12.16')",
        "actual_sources=(none recorded)",
    ):
        assert expected in text, expected
    assert "\ufffd" not in text


def test_packaged_storage_loader_does_not_pollute_sys_path_or_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Lite 打包"
    launcher_file = _copy_packaged_launcher(root)
    wheel = _build_openvts_wheel(
        root / "runtime" / "app" / "openvts_live-0.7.4-py3-none-any.whl"
    )
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    module = _load_module("ovts_packaged_storage_loader_test", launcher_file)
    before_path = list(sys.path)
    before_modules = {
        name: value
        for name, value in sys.modules.items()
        if name == "openvts_live" or name.startswith("openvts_live.")
    }
    policy = module._load_storage_module("storage_policy")
    migration = module._load_storage_module("storage_migration")
    assert str(wheel) in str(policy.__file__)
    assert str(wheel) in str(migration.__file__)
    assert hasattr(migration, "migrate_storage")
    assert sys.path == before_path
    assert str(wheel) not in sys.path
    for name, value in before_modules.items():
        assert sys.modules.get(name) is value
    assert (
        "openvts_live.storage" not in sys.modules
        or sys.modules["openvts_live.storage"] is before_modules.get("openvts_live.storage")
    )
    messages: list[str] = []
    report = module._sync_storage_migration(root / "data", emit=messages.append)
    assert report is not None and report.get("status") in {"noop", "ok"}
    assert str(wheel) not in sys.path


def test_csharp_failure_paths_wire_logging_reason_and_status() -> None:
    source = LAUNCHER_CS.read_text(encoding="utf-8")

    def method(prefix: str) -> str:
        start = source.index(prefix)
        brace = source.index("{", start)
        depth = 0
        for index in range(brace, len(source)):
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    return source[start : index + 1]
        raise AssertionError(prefix)

    stream = method("private void StartStreamTask(")
    assert "FailureLogging.NewAttempt(" in stream
    assert "attempt.RecordStdout(captured)" in stream
    assert "attempt.RecordStderr(captured)" in stream

    maintenance = method("private void FinishMaintenance(int code, bool runAutoLaunch)")
    assert "code == 0 && check != null && check.AllReady" in maintenance
    assert "attempt.SetStage(stage)" in maintenance
    assert "attempt.SetExitCode(code)" in maintenance
    assert "ReportAttempt(attempt, true)" in maintenance
    assert "失败阶段：" in maintenance
    assert "请检查网络连接后重试" not in maintenance

    bootstrap = method("private void StartBootstrap()")
    assert "attempt.RecordStdout(captured)" in bootstrap
    assert "attempt.RecordStderr(captured)" in bootstrap
    assert "BeginFailureAttempt(" in bootstrap

    show_failure = method("private void ShowFailure(string message)")
    assert "FailureLogging.Report(" in show_failure
    assert "失败阶段：" in show_failure

    runtime_labels = method("private void UpdateRuntimeLabels(CheckResult check)")
    assert "运行环境：需修复" in runtime_labels
    assert "缺少运行依赖：" in runtime_labels

    for method_prefix in (
        "private void FinishZipVoiceDownload(int code)",
        "private void FinishModelDownload(int code)",
        "private void FinishUpdateDownload(int code)",
    ):
        body = method(method_prefix)
        assert "ReportAttempt(attempt, true)" in body
        assert "失败阶段：" in body

    for preflight in (
        "private void StartMaintenance(bool runAutoLaunch)",
        "private void OnDownloadOrEnableZipVoice()",
    ):
        assert "BeginPreflightAttempt(" in method(preflight)
        assert "ReportAttempt(attempt, true)" in method(preflight)

    assert "options.IsNonInteractive()" in source
    assert "MessageBoxButtons.OKCancel" in source
    assert "explorer.exe" not in method("private void OnPoll(object sender, EventArgs e)")
    options = method("public static LauncherOptions Parse(string[] args)")
    assert 'flag == "--silent"' in options
    assert 'Environment.UserInteractive' in source
    assert 'OPENVTS_SILENT' in source


def test_openvts_importable_validates_real_site_packages_not_wheel_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Lite 校验"
    launcher_file = _copy_packaged_launcher(root)
    wheel = _build_openvts_wheel(
        root / "runtime" / "app" / "openvts_live-0.7.4-py3-none-any.whl"
    )
    site_pkg = root / "runtime" / "python" / "Lib" / "site-packages"
    pkg = site_pkg / "openvts_live"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.7.4"\n', encoding="utf-8")
    dist_info = site_pkg / "openvts_live-0.7.4.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: openvts-live\nVersion: 0.7.4\n", encoding="utf-8"
    )
    monkeypatch.delenv("OPENVTS_APP_ROOT", raising=False)
    module = _load_module("ovts_packaged_importable_test", launcher_file)
    monkeypatch.setattr(sys, "path", [str(wheel), *sys.path])
    assert module._installed_openvts_version() == "0.7.4"
    assert module._openvts_importable() is True

    shutil.rmtree(pkg)
    assert module._openvts_importable() is False
    pkg.mkdir()
    (pkg / "__init__.py").write_text('__version__ = "0.0.0"\n', encoding="utf-8")
    assert module._openvts_importable() is False
    (pkg / "__init__.py").write_text('__version__ = "0.7.4"\ndef broken(:\n', encoding="utf-8")
    assert module._openvts_importable() is False


_CSHARP_CHILD_COMMANDS_PROBE_MAIN = r'''
using System;
using System.Collections;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Threading;

internal static class ChildCommandsProbe
{
    private static void SetField(object target, string name, object value)
    {
        FieldInfo field = target.GetType().GetField(
            name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
        if (field == null) throw new InvalidOperationException("field not found: " + name);
        field.SetValue(target, value);
    }

    private static string ReadEnv(ProcessStartInfo psi, string key)
    {
        foreach (DictionaryEntry entry in psi.EnvironmentVariables)
        {
            if (string.Equals(
                Convert.ToString(entry.Key), key, StringComparison.OrdinalIgnoreCase))
            {
                return Convert.ToString(entry.Value) ?? "";
            }
        }
        return "";
    }

    private static void Main(string[] args)
    {
        string assemblyPath = args[0];
        string pythonExe = args[1];
        string launchApp = args[2];
        string dataDir = args[3];
        string rootDir = args[4];
        string resultFile = args[5];
        string utf8Env = "";
        string ioEnv = "";
        string outEncoding = "";
        string errEncoding = "";
        string stdout = "";
        string stderr = "";
        int exitCode = -1;
        try
        {
            Assembly assembly = Assembly.LoadFrom(assemblyPath);
            Type layoutType = assembly.GetType("OpenVTS.Launcher.AppLayout", true);
            object layout = Activator.CreateInstance(layoutType, true);
            SetField(layout, "RootDir", rootDir);
            SetField(layout, "PythonConsoleExe", pythonExe);
            SetField(layout, "LaunchAppPath", launchApp);
            SetField(layout, "DataDir", dataDir);
            SetField(layout, "IsPackaged", true);
            Type childCommands = assembly.GetType("OpenVTS.Launcher.ChildCommands", true);
            MethodInfo create = childCommands.GetMethod(
                "CreateConsolePsi", BindingFlags.Public | BindingFlags.Static);
            if (create == null) throw new MissingMethodException("CreateConsolePsi");
            object[] invokeArgs = new object[]
            {
                layout,
                new string[] { launchApp, "--maintain", "--data-dir", dataDir },
                "auto"
            };
            ProcessStartInfo psi = (ProcessStartInfo)create.Invoke(null, invokeArgs);
            utf8Env = ReadEnv(psi, "PYTHONUTF8");
            ioEnv = ReadEnv(psi, "PYTHONIOENCODING");
            outEncoding = psi.StandardOutputEncoding != null
                ? psi.StandardOutputEncoding.WebName : "";
            errEncoding = psi.StandardErrorEncoding != null
                ? psi.StandardErrorEncoding.WebName : "";
            using (Process process = Process.Start(psi))
            {
                if (process == null) throw new IOException("Process.Start returned null");
                Thread errThread = new Thread(delegate()
                {
                    try { stderr = process.StandardError.ReadToEnd(); } catch { }
                });
                errThread.IsBackground = true;
                errThread.Start();
                stdout = process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                errThread.Join(3000);
                exitCode = process.ExitCode;
            }
        }
        catch (Exception ex)
        {
            stderr = ex.GetType().Name + ": " + ex.Message;
        }
        StringBuilder builder = new StringBuilder();
        builder.AppendLine("PYTHONUTF8=" + utf8Env);
        builder.AppendLine("PYTHONIOENCODING=" + ioEnv);
        builder.AppendLine("OUT_ENCODING=" + outEncoding);
        builder.AppendLine("ERR_ENCODING=" + errEncoding);
        builder.AppendLine("EXIT_CODE=" + exitCode.ToString());
        builder.AppendLine("STDOUT_BEGIN");
        builder.Append(stdout);
        if (!stdout.EndsWith("\n")) builder.AppendLine();
        builder.AppendLine("STDOUT_END");
        builder.AppendLine("STDERR_BEGIN");
        builder.Append(stderr);
        if (!stderr.EndsWith("\n")) builder.AppendLine();
        builder.AppendLine("STDERR_END");
        File.WriteAllText(resultFile, builder.ToString(), new UTF8Encoding(false));
    }
}
'''


@pytest.fixture(scope="module")
def child_commands_probe(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    if sys.platform != "win32":
        pytest.skip("Windows csc.exe launcher probe only")
    csc = _find_csc()
    if not csc:
        pytest.skip("csc.exe not available")
    build_dir = tmp_path_factory.mktemp("child_commands_probe")
    launcher_exe = build_dir / "OpenVTSLauncherProbe.exe"
    compile_launcher = subprocess.run(
        [
            csc,
            "/nologo",
            "/target:exe",
            "/platform:x64",
            f"/out:{launcher_exe}",
            "/r:System.dll",
            "/r:System.Drawing.dll",
            "/r:System.Windows.Forms.dll",
            "/r:System.Core.dll",
            str(LAUNCHER_CS),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert compile_launcher.returncode == 0, (
        compile_launcher.stdout + compile_launcher.stderr
    )
    probe_source = build_dir / "ChildCommandsProbe.cs"
    probe_source.write_text(_CSHARP_CHILD_COMMANDS_PROBE_MAIN, encoding="utf-8")
    probe_exe = build_dir / "ChildCommandsProbe.exe"
    compile_probe = subprocess.run(
        [
            csc,
            "/nologo",
            "/target:exe",
            "/platform:x64",
            f"/out:{probe_exe}",
            "/r:System.dll",
            "/r:System.Core.dll",
            str(probe_source),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert compile_probe.returncode == 0, compile_probe.stdout + compile_probe.stderr
    return probe_exe, launcher_exe


def _run_child_commands_probe(
    probe: tuple[Path, Path],
    *,
    python_exe: Path,
    launch_app: Path,
    data_dir: Path,
    root: Path,
    result_file: Path,
    env: dict[str, str],
) -> dict[str, str]:
    probe_exe, launcher_exe = probe
    completed = subprocess.run(
        [
            str(probe_exe),
            str(launcher_exe),
            str(python_exe),
            str(launch_app),
            str(data_dir),
            str(root),
            str(result_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    raw = result_file.read_text(encoding="utf-8")
    info: dict[str, str] = {}
    for prefix in (
        "PYTHONUTF8=",
        "PYTHONIOENCODING=",
        "OUT_ENCODING=",
        "ERR_ENCODING=",
        "EXIT_CODE=",
    ):
        option_line = next(line for line in raw.splitlines() if line.startswith(prefix))
        info[prefix[:-1]] = option_line[len(prefix) :]
    for section in ("STDOUT", "STDERR"):
        begin = f"{section}_BEGIN\n"
        end = f"\n{section}_END"
        start = raw.index(begin) + len(begin)
        finish = raw.index(end, start)
        info[section] = raw[start:finish]
    return info


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ChildCommands probe only")
def test_csharp_child_commands_redirection_forces_utf8_for_real_python(
    child_commands_probe: tuple[Path, Path], tmp_path: Path
) -> None:
    root = tmp_path / "D 盘 ChildCommands"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    python_probe = app_dir / "maintain_probe.py"
    python_probe.write_text(
        "import os, pathlib, sys\n"
        "print('中文 stdout：准备运行依赖失败', flush=True)\n"
        "print(\"中文 stderr：真实失败原因 No module named 'pydantic'\", "
        "file=sys.stderr, flush=True)\n"
        "log_path = pathlib.Path(os.environ['OPENVTS_PROBE_LOG'])\n"
        "log_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "log_path.write_text('中文失败原因：应用组件恢复后校验失败（0.7.4）\\n', "
        "encoding='utf-8')\n"
        "raise SystemExit(7)\n",
        encoding="utf-8",
    )
    log_path = root / "data" / "logs" / "launch.log"
    env = _clean_fixture_env(OPENVTS_PROBE_LOG=str(log_path))
    assert "PYTHONUTF8" not in env and "PYTHONIOENCODING" not in env
    result_file = tmp_path / "child_commands_probe.txt"
    info = _run_child_commands_probe(
        child_commands_probe,
        python_exe=Path(sys.executable),
        launch_app=python_probe,
        data_dir=root / "data",
        root=root,
        result_file=result_file,
        env=env,
    )
    assert info["PYTHONUTF8"] == "1"
    assert info["PYTHONIOENCODING"].lower() == "utf-8"
    assert info["OUT_ENCODING"].lower() == "utf-8"
    assert info["ERR_ENCODING"].lower() == "utf-8"
    assert info["EXIT_CODE"] == "7"
    assert "中文 stdout：准备运行依赖失败" in info["STDOUT"]
    assert "中文 stderr：真实失败原因 No module named 'pydantic'" in info["STDERR"]
    assert "\ufffd" not in info["STDOUT"] + info["STDERR"]
    assert log_path.read_text(encoding="utf-8").strip() == (
        "中文失败原因：应用组件恢复后校验失败（0.7.4）"
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ChildCommands/venv probe only")
def test_csharp_child_commands_real_offline_maintain_failure_preserves_chinese(
    child_commands_probe: tuple[Path, Path], tmp_path: Path
) -> None:
    root, _wheelhouse, venv_dir = _make_offline_runtime_fixture(tmp_path)
    python_exe = venv_dir / "Scripts" / "python.exe"
    if not python_exe.is_file():
        pytest.skip("temporary venv did not produce the expected Windows layout")
    launcher_file = root / "runtime" / "app" / "launch_app.py"
    data_dir = root / "data-failure"
    log_path = data_dir / "logs" / "launch.log"
    env = _clean_fixture_env(
        OPENVTS_STORAGE_REQUIRED_BYTES="999999999999999",
        OPENVTS_MIRROR_MODE="cn",
        OPENVTS_APP_ROOT=str(root),
        OPENVTS_PACKAGED="1",
    )
    assert "PYTHONUTF8" not in env and "PYTHONIOENCODING" not in env
    result_file = tmp_path / "maintain_failure_probe.txt"
    info = _run_child_commands_probe(
        child_commands_probe,
        python_exe=python_exe,
        launch_app=launcher_file,
        data_dir=data_dir,
        root=root,
        result_file=result_file,
        env=env,
    )
    assert info["PYTHONUTF8"] == "1"
    assert info["PYTHONIOENCODING"].lower() == "utf-8"
    assert info["EXIT_CODE"] == "1"
    assert "磁盘空间不足" in info["STDOUT"]
    assert "运行依赖" in info["STDOUT"]
    assert "\ufffd" not in info["STDOUT"] + info["STDERR"]
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "[version=0.7.4]" in log_text
    assert "maintain:" in log_text
    assert "磁盘空间不足" in log_text
    assert "运行依赖" in log_text


_STUB_DEPENDENCIES = (
    ("pydantic", "2.7.0", "pydantic"),
    ("pyyaml", "6.0.1", "yaml"),
    ("httpx", "0.27.0", "httpx"),
    ("websockets", "13.0", "websockets"),
    ("mcp", "2.4.1", "mcp"),
    ("PySide6", "6.7.0", "PySide6"),
    ("PySide6-Fluent-Widgets", "1.7.0", "qfluentwidgets"),
    ("qasync", "0.27.0", "qasync"),
    ("numpy", "1.26.4", "numpy"),
    ("sounddevice", "0.4.6", "sounddevice"),
    ("sherpa-onnx", "1.10.0", "sherpa_onnx"),
    ("soundfile", "0.12.1", "soundfile"),
    ("aiohttp", "3.10.0", "aiohttp"),
    ("onnxruntime", "1.19.0", "onnxruntime"),
    ("sentencepiece", "0.2.0", "sentencepiece"),
)


def _make_offline_runtime_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "D 盘 Lite 安装 测试"
    launcher_file = _copy_packaged_launcher(root)
    app_dir = launcher_file.parent
    _build_openvts_wheel(
        app_dir / "openvts_live-0.7.4-py3-none-any.whl",
        stub_mcp_server_entry=True,
    )
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    for dist_name, version, module_name in _STUB_DEPENDENCIES:
        _build_stub_wheel(wheelhouse, dist_name, version, module_name)
    venv_dir = root / "runtime" / "python"
    created = subprocess.run(
        [sys.executable, "-m", "venv", str(venv_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=_clean_fixture_env(),
        check=False,
    )
    if created.returncode != 0:
        pytest.skip("unable to create an isolated temporary venv")
    return root, wheelhouse, venv_dir


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Lite runtime layout")
def test_real_packaged_maintain_installs_wheel_deps_and_repeats_offline(tmp_path: Path) -> None:
    root, wheelhouse, venv_dir = _make_offline_runtime_fixture(tmp_path)
    python_exe = venv_dir / "Scripts" / "python.exe"
    site_packages = venv_dir / "Lib" / "site-packages"
    if not python_exe.is_file() or not site_packages.is_dir():
        pytest.skip("temporary venv did not produce the expected Windows layout")
    data_dir = root / "data"
    env = _clean_fixture_env()
    env.update(
        {
            "OPENVTS_APP_ROOT": str(root),
            "OPENVTS_PACKAGED": "1",
            "OPENVTS_MIRROR_MODE": "cn",
            "OPENVTS_STORAGE_REQUIRED_BYTES": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": str(wheelhouse),
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INPUT": "1",
        }
    )
    launcher_file = root / "runtime" / "app" / "launch_app.py"

    first = subprocess.run(
        [
            str(python_exe),
            str(launcher_file),
            "--maintain",
            "--data-dir",
            str(data_dir),
            "--mirror-mode",
            "cn",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=env,
        check=False,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    assert "应用组件恢复后校验失败" not in first.stdout
    assert "应用组件已恢复（0.7.4）" in first.stdout
    assert "运行依赖已就绪" in first.stdout
    installed_init = site_packages / "openvts_live" / "__init__.py"
    assert installed_init.is_file()
    assert '__version__ = "0.7.4"' in installed_init.read_text(encoding="utf-8")
    probe = subprocess.run(
        [str(python_exe), str(launcher_file), "--probe-ready"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
        check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr

    # Repeated maintenance must not reinstall the same verified wheel or fail.
    second = subprocess.run(
        [
            str(python_exe),
            str(launcher_file),
            "--maintain",
            "--data-dir",
            str(data_dir),
            "--mirror-mode",
            "global",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=env,
        check=False,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert "正在恢复应用组件" not in second.stdout

    # Missing/corrupt/stale site-packages must be detected and restored from the bundled wheel.
    shutil.rmtree(site_packages / "openvts_live")
    missing = subprocess.run(
        [str(python_exe), str(launcher_file), "--maintain", "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=env,
        check=False,
    )
    assert missing.returncode == 0, missing.stdout + missing.stderr
    assert "正在恢复应用组件" in missing.stdout

    (site_packages / "openvts_live" / "__init__.py").write_text(
        '__version__ = "0.7.4"\ndef broken(:\n', encoding="utf-8"
    )
    corrupt = subprocess.run(
        [str(python_exe), str(launcher_file), "--maintain", "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=env,
        check=False,
    )
    assert corrupt.returncode == 0, corrupt.stdout + corrupt.stderr
    assert "正在恢复应用组件" in corrupt.stdout

    metadata = site_packages / "openvts_live-0.7.4.dist-info" / "METADATA"
    metadata.write_text(
        "Metadata-Version: 2.1\nName: openvts-live\nVersion: 0.7.3\n", encoding="utf-8"
    )
    stale = subprocess.run(
        [str(python_exe), str(launcher_file), "--maintain", "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=env,
        check=False,
    )
    assert stale.returncode == 0, stale.stdout + stale.stderr
    assert "正在恢复应用组件" in stale.stdout
    assert "Version: 0.7.4" in metadata.read_text(encoding="utf-8")

    # Negative regression: incompatible mcp 1.x in an offline wheelhouse must be refused.
    bad_dir = tmp_path / "bad_mcp_1x"
    bad_wheelhouse = bad_dir / "wheelhouse"
    bad_wheelhouse.mkdir(parents=True)
    for dist_name, version, module_name in _STUB_DEPENDENCIES:
        ver = "1.6.0" if dist_name == "mcp" else version
        _build_stub_wheel(bad_wheelhouse, dist_name, ver, module_name)
    bad_env = dict(env)
    bad_env["PIP_FIND_LINKS"] = str(bad_wheelhouse)
    bad_root = bad_dir / "app"
    bad_launcher = _copy_packaged_launcher(bad_root)
    _build_openvts_wheel(
        bad_launcher.parent / "openvts_live-0.7.4-py3-none-any.whl",
        stub_mcp_server_entry=True,
    )
    bad_venv = bad_root / "runtime" / "python"
    bad_create = subprocess.run(
        [sys.executable, "-m", "venv", str(bad_venv)],
        capture_output=True,
        text=True,
        timeout=120,
        env=_clean_fixture_env(),
        check=False,
    )
    if bad_create.returncode == 0:
        bad_env["OPENVTS_APP_ROOT"] = str(bad_root)
        rejected = subprocess.run(
            [
                str(bad_venv / "Scripts" / "python.exe"),
                str(bad_launcher),
                "--maintain",
                "--data-dir",
                str(bad_root / "data"),
                "--mirror-mode",
                "cn",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env=bad_env,
            check=False,
        )
        assert rejected.returncode != 0
        assert "mcp>=2.0" in (rejected.stdout + rejected.stderr)
