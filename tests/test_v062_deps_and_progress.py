"""Offline tests for v0.6.2 deps, [DL]/[PIP_DL] progress, .m4a decode, and auto-uv."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tomllib
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
LAUNCHER_PY = SCRIPTS / "launch_app.py"
LAUNCHER_CS = ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"


def _load_launch_app(name: str = "openvts_launch_app_v062_test") -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, LAUNCHER_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _make_fake_popen(
    captured: dict[str, Any],
    *,
    with_int_handle: bool,
    output_line: str = "Collecting mocked>=1.0\n",
) -> type:
    import io

    class _FakePopen:
        def __init__(self, command: list[str], **kwargs: Any) -> None:
            captured["command"] = list(command)
            captured["kwargs"] = kwargs
            self.pid = 424242
            self.returncode = 0
            self.stdout = io.StringIO(output_line)
            if with_int_handle:
                self._handle = 424242

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    return _FakePopen


def _parse_ps1_ast(shell: str, script_path: Path) -> None:
    cmd = (
        "$errors = $null; $tokens = $null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{script_path}', [ref]$tokens, [ref]$errors); "
        "if ($errors -and $errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
    )
    res = subprocess.run(
        [shell, "-NoProfile", "-Command", cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert res.returncode == 0, (
        f"{shell} AST errors in {script_path.name}:\n{res.stdout}\n{res.stderr}"
    )


def test_pyproject_pins_numpy_below_2() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    audio_deps = list(data["project"]["optional-dependencies"]["audio"])
    numpy_specs = [s for s in audio_deps if s.lower().startswith("numpy")]
    assert numpy_specs == ["numpy>=1.26,<2"]


def test_bootstrap_voicelab_pins_nltk_and_self_check() -> None:
    raw = (SCRIPTS / "bootstrap_voicelab.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")

    assert "removed = $true" in text
    assert "OpenVoice V2" in text
    assert "openvoice.api" not in text
    assert "melo.api" not in text
    assert "unidic-3.1.0.zip" not in text


def test_bootstrap_portable_and_cosyvoice_streaming_dl() -> None:
    portable_raw = (SCRIPTS / "bootstrap_portable.ps1").read_bytes()
    assert portable_raw.startswith(b"\xef\xbb\xbf")
    portable_text = portable_raw.decode("utf-8-sig")
    assert "function Invoke-StreamingDownload" in portable_text
    assert "[DL] file={0} received={1} total={2} speed_bps={3} pct={4}" in portable_text
    assert (
        "Invoke-StreamingDownload -Url $url -Destination $zipPath "
        "-Label 'python-3.11.9-embed-amd64.zip'"
    ) in portable_text
    assert "--progress-bar off" in portable_text
    assert "$env:PYTHONUNBUFFERED = '1'" in portable_text

    cosy_text = (SCRIPTS / "bootstrap_cosyvoice.ps1").read_text(encoding="utf-8-sig")
    assert "function Invoke-StreamingDownload" in cosy_text
    assert "[DL] file={0} received={1} total={2} speed_bps={3} pct={4}" in cosy_text
    assert "Invoke-StreamingDownload -Url $url -Destination $zipPath -Label $dlLabel" in cosy_text


@pytest.mark.parametrize(
    "script_name",
    [
        "bootstrap_portable.ps1",
        "bootstrap_voicelab.ps1",
        "bootstrap_cosyvoice.ps1",
    ],
)
def test_all_bootstrap_ps1_ast_valid(script_name: str) -> None:
    shells = [s for s in ("pwsh", "powershell.exe") if shutil.which(s)]
    if not shells:
        pytest.skip("No PowerShell available")
    script_path = SCRIPTS / script_name
    for shell in shells:
        _parse_ps1_ast(shell, script_path)


def test_launch_app_pip_progress_formatting_and_streaming() -> None:
    mod = _load_launch_app()

    cmd = mod.build_pip_install_command(
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        python_executable="python.exe",
        extras=("desktop",),
    )
    assert "--progress-bar" in cmd
    idx = cmd.index("--progress-bar")
    assert cmd[idx + 1] == "off"

    assert (
        mod._format_pip_dl_line(
            "  Downloading PySide6_Addons-6.12.1-cp39-abi3-win_amd64.whl (112.3 MB)"
        )
        == "[PIP_DL] file=PySide6_Addons-6.12.1-cp39-abi3-win_amd64.whl size=112.3 MB"
    )
    assert (
        mod._format_pip_dl_line(
            "Downloading https://files.example.org/pkgs/foo-1.0.whl?token=abc (4.2 MB)"
        )
        == "[PIP_DL] file=foo-1.0.whl size=4.2 MB"
    )
    assert mod._format_pip_dl_line("Collecting numpy>=1.26,<2") == "Collecting numpy>=1.26,<2"
    assert (
        mod._format_pip_dl_line("Installing collected packages: numpy, pydantic")
        == "Installing collected packages: numpy, pydantic"
    )
    assert mod._format_pip_dl_line("   ━━━━━━━━━━━━━━━━━━ 10.0/10.0 MB") is None

    emitted: list[str] = []
    snippet = (
        "import sys\n"
        "print('Collecting demo>=1.0', flush=True)\n"
        "print('Downloading demo-1.0-py3-none-any.whl (2.5 MB)', flush=True)\n"
        "print('Installing collected packages: demo', flush=True)\n"
        "print('Successfully installed demo-1.0', flush=True)\n"
    )
    rc, output = mod._run_streaming_pip(
        [sys.executable, "-c", snippet],
        cwd=str(ROOT),
        timeout=30.0,
        say=emitted.append,
    )
    assert rc == 0
    assert "Successfully installed demo-1.0" in output
    assert emitted == [
        "Collecting demo>=1.0",
        "[PIP_DL] file=demo-1.0-py3-none-any.whl size=2.5 MB",
        "Installing collected packages: demo",
    ]


def test_open_vts_launcher_cs_handles_dl_and_pip_dl() -> None:
    cs = LAUNCHER_CS.read_text(encoding="utf-8")
    assert 'TryParseKvLine(trimmed, "[DL] ", out dlKv)' in cs
    assert 'TryParseKvLine(trimmed, "[PIP_DL] ", out pipKv)' in cs
    assert "FormatBytes(" in cs
    assert "FormatSpeed(" in cs
    assert "正在安装组件（{0}/{1}）" in cs
    assert "正在下载运行组件：{0} / {1}（{2}）" in cs
    assert "正在下载运行组件：{0}（{1}）" in cs
    assert "progressRuntime.Indeterminate = false;" in cs
    assert r"([A-Za-z_][A-Za-z0-9_]*)=(.*?)(?=\s+[A-Za-z_][A-Za-z0-9_]*=|$)" in cs
    assert "MapMaintenanceDownloadProgress(" in cs
    assert "20.0 + (clamped * 35.0 / 100.0)" in cs
    assert "60.0 + (clamped * 18.0 / 100.0)" in cs
    assert "82.0 + (clamped * 14.0 / 100.0)" in cs
    assert 'btnClose.Text = showPrompt ? "退出程序" : "关闭";' in cs
    assert "稍后再说" not in cs
    assert "是否使用系统记事本打开本次日志？" in cs
    normalized = cs.replace("\r\n", "\n")
    assert (
        "pipDownloadCount = 0;\n            pipTotalCount = 15;\n            maintenanceStage = 0;"
        in normalized
    )



def test_run_streaming_pip_timeout_kills_child_tree_promptly() -> None:
    import time

    mod = _load_launch_app()
    snippet = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])\n"
        "print('Collecting hanging-pkg>=1.0', flush=True)\n"
        "time.sleep(15)\n"
    )
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        mod._run_streaming_pip(
            [sys.executable, "-c", snippet],
            cwd=str(ROOT),
            timeout=0.5,
            say=lambda _line: None,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5, f"_run_streaming_pip took too long to abort on timeout: {elapsed:.2f}s"


def test_run_streaming_pip_timeout_kills_orphan_descendant_holding_stdout(
    tmp_path: Path,
) -> None:
    import time

    mod = _load_launch_app()
    marker = tmp_path / "descendant_finished.txt"
    pid_file = tmp_path / "descendant.pid"
    child_code = (
        f"import pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(__import__('os').getpid())); "
        f"time.sleep(3); "
        f"pathlib.Path({str(marker)!r}).write_text('still-alive')"
    )
    parent_code = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"print('Collecting orphan-holder>=1.0', flush=True)"
    )
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        mod._run_streaming_pip(
            [sys.executable, "-c", parent_code],
            cwd=str(ROOT),
            timeout=0.5,
            say=lambda _line: None,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, (
        f"_run_streaming_pip blocked after parent exited with descendant holding stdout: "
        f"{elapsed:.2f}s"
    )
    # Give a moment to confirm the descendant was actually terminated and never finishes.
    time.sleep(0.3)
    assert not marker.exists(), "Orphan descendant survived timeout termination"
    if pid_file.exists():
        import os

        pid = int(pid_file.read_text().strip())
        if sys.platform == "win32":
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert str(pid) not in res.stdout
        else:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


def test_run_streaming_pip_delayed_job_attach_blocks_descendant_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    mod = _load_launch_app()
    original_attach = mod._attach_windows_job_object
    attach_calls: list[int] = []
    attach_done_at = tmp_path / "attach_done_ns.txt"

    def _delayed_attach(proc: Any) -> int | None:
        attach_calls.append(int(proc.pid))
        time.sleep(0.2)
        try:
            return original_attach(proc)
        finally:
            attach_done_at.write_text(str(time.time_ns()), encoding="utf-8")

    monkeypatch.setattr(mod, "_attach_windows_job_object", _delayed_attach)
    parent_started_at = tmp_path / "parent_started_ns.txt"
    marker = tmp_path / "delayed_descendant_finished.txt"
    pid_file = tmp_path / "delayed_descendant.pid"
    child_code = (
        f"import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"time.sleep(5); "
        f"pathlib.Path({str(marker)!r}).write_text('still-alive')"
    )
    parent_code = (
        f"import pathlib, subprocess, sys, time; "
        f"pathlib.Path({str(parent_started_at)!r}).write_text(str(time.time_ns())); "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"print('Collecting delayed-job-holder>=1.0', flush=True)"
    )
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        mod._run_streaming_pip(
            [sys.executable, "-c", parent_code],
            cwd=str(ROOT),
            timeout=1.5,
            say=lambda _line: None,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5, (
        f"_run_streaming_pip blocked after delayed Job Object attach: {elapsed:.2f}s"
    )
    if sys.platform == "win32":
        assert attach_calls, "delayed Job Object attach hook was not exercised"
        assert parent_started_at.exists(), "parent process never reached user code"
        assert int(parent_started_at.read_text(encoding="utf-8")) >= int(
            attach_done_at.read_text(encoding="utf-8")
        ), "parent started before Windows Job Object attach completed"
        assert pid_file.exists(), "descendant did not start after child resume"
    time.sleep(0.3)
    assert not marker.exists(), "descendant escaped Job Object termination"
    if pid_file.exists():
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        if sys.platform == "win32":
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert str(pid) not in res.stdout
        else:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


@pytest.mark.parametrize("with_int_handle", [False, True])
def test_run_streaming_pip_skips_windows_suspend_when_popen_is_mocked(
    monkeypatch: pytest.MonkeyPatch, with_int_handle: bool
) -> None:
    import os

    real_popen = subprocess.Popen
    mod = _load_launch_app()
    captured: dict[str, Any] = {}
    fake_popen = _make_fake_popen(captured, with_int_handle=with_int_handle)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    resume_calls: list[int] = []
    monkeypatch.setattr(mod, "_resume_windows_process_threads", resume_calls.append)
    win32_api_calls: list[int] = []
    monkeypatch.setattr(
        mod, "_windows_job_api", lambda: win32_api_calls.append(1) or None
    )
    rc, output = mod._run_streaming_pip(
        [sys.executable, "-c", "print('mocked')"],
        cwd=str(ROOT),
        timeout=5.0,
        say=lambda _line: None,
    )
    assert rc == 0
    assert "Collecting mocked>=1.0" in output
    assert mod._is_real_subprocess_popen(real_popen) is True
    assert mod._is_real_subprocess_popen(fake_popen) is False
    assert resume_calls == []
    assert win32_api_calls == []
    if os.name == "nt":
        creationflags = int(captured["kwargs"].get("creationflags", 0))
        assert creationflags & 0x00000004 == 0


@pytest.mark.parametrize("with_int_handle", [False, True])
def test_run_streaming_pip_skips_windows_suspend_when_popen_mocked_before_import(
    monkeypatch: pytest.MonkeyPatch, with_int_handle: bool
) -> None:
    import os

    real_popen = subprocess.Popen
    captured: dict[str, Any] = {}
    fake_popen = _make_fake_popen(
        captured,
        with_int_handle=with_int_handle,
        output_line="Collecting pre-import-mocked>=1.0\n",
    )
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    module_name = (
        "openvts_launch_app_v062_preimport_test_"
        f"{'handle' if with_int_handle else 'plain'}"
    )
    try:
        mod = _load_launch_app(module_name)
        assert mod._is_real_subprocess_popen(real_popen) is True
        assert mod._is_real_subprocess_popen(fake_popen) is False
        resume_calls: list[int] = []
        monkeypatch.setattr(mod, "_resume_windows_process_threads", resume_calls.append)
        win32_api_calls: list[int] = []
        monkeypatch.setattr(
            mod, "_windows_job_api", lambda: win32_api_calls.append(1) or None
        )
        rc, output = mod._run_streaming_pip(
            [sys.executable, "-c", "print('mocked')"],
            cwd=str(ROOT),
            timeout=5.0,
            say=lambda _line: None,
        )
    finally:
        sys.modules.pop(module_name, None)
    assert rc == 0
    assert "Collecting pre-import-mocked>=1.0" in output
    assert resume_calls == []
    assert win32_api_calls == []
    if os.name == "nt":
        creationflags = int(captured["kwargs"].get("creationflags", 0))
        assert creationflags & 0x00000004 == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object attach path")
@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_run_streaming_pip_attach_failure_reaps_suspended_child_and_closes_stdout(
    monkeypatch: pytest.MonkeyPatch, exc_type: type[BaseException]
) -> None:
    import contextlib

    mod = _load_launch_app()
    created: list[subprocess.Popen[str]] = []

    def _failing_attach(proc: subprocess.Popen[str]) -> int | None:
        created.append(proc)
        raise exc_type("injected attach failure")

    monkeypatch.setattr(mod, "_attach_windows_job_object", _failing_attach)
    snippet = (
        "import time\n"
        "print('Collecting attach-failure>=1.0', flush=True)\n"
        "time.sleep(30)\n"
    )
    try:
        with pytest.raises(exc_type, match="injected attach failure"):
            mod._run_streaming_pip(
                [sys.executable, "-c", snippet],
                cwd=str(ROOT),
                timeout=10.0,
                say=lambda _line: None,
            )
        assert created, "injected attach hook was not exercised"
        proc = created[0]
        assert proc.poll() is not None
        assert proc.stdout is not None
        assert proc.stdout.closed is True
    finally:
        for proc in created:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None and not proc.stdout.closed:
                with contextlib.suppress(Exception):
                    proc.stdout.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object resume path")
def test_run_streaming_pip_resume_failure_reaps_child_and_closes_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    mod = _load_launch_app()
    original_attach = mod._attach_windows_job_object
    created: list[subprocess.Popen[str]] = []

    def _capturing_attach(proc: subprocess.Popen[str]) -> int | None:
        created.append(proc)
        return original_attach(proc)

    def _failing_resume(_pid: int) -> None:
        raise RuntimeError("injected resume failure")

    monkeypatch.setattr(mod, "_attach_windows_job_object", _capturing_attach)
    monkeypatch.setattr(mod, "_resume_windows_process_threads", _failing_resume)
    snippet = (
        "import time\n"
        "print('Collecting resume-failure>=1.0', flush=True)\n"
        "time.sleep(30)\n"
    )
    try:
        with pytest.raises(RuntimeError, match="injected resume failure") as exc_info:
            mod._run_streaming_pip(
                [sys.executable, "-c", snippet],
                cwd=str(ROOT),
                timeout=10.0,
                say=lambda _line: None,
            )
        assert created, "attach hook was not exercised"
        proc = created[0]
        assert isinstance(exc_info.value, RuntimeError)
        assert exc_info.value.__traceback__ is not None
        assert proc.poll() is not None
        assert proc.stdout is not None
        assert proc.stdout.closed is True
    finally:
        for proc in created:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None and not proc.stdout.closed:
                with contextlib.suppress(Exception):
                    proc.stdout.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object attach path")
def test_attach_windows_job_object_closes_handle_on_exception_and_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    mod = _load_launch_app()

    class _FakeKernel32:
        def __init__(self, failure: BaseException) -> None:
            self.failure = failure
            self.closed: list[int] = []

        def CreateJobObjectW(self, *_args: Any) -> int:
            return 777

        def SetInformationJobObject(self, *_args: Any) -> int:
            return 1

        def AssignProcessToJobObject(self, *_args: Any) -> int:
            raise self.failure

        def CloseHandle(self, handle: Any) -> int:
            self.closed.append(int(handle))
            return 1

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert mod._is_real_subprocess_popen(type(proc)) is True
        fake_kernel = _FakeKernel32(RuntimeError("injected attach exception"))
        monkeypatch.setattr(mod, "_windows_job_api", lambda: fake_kernel)
        assert mod._attach_windows_job_object(proc) is None
        assert fake_kernel.closed == [777]

        fake_kernel = _FakeKernel32(KeyboardInterrupt("injected attach interrupt"))
        monkeypatch.setattr(mod, "_windows_job_api", lambda: fake_kernel)
        with pytest.raises(KeyboardInterrupt, match="injected attach interrupt"):
            mod._attach_windows_job_object(proc)
        assert fake_kernel.closed == [777]
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        if proc.stdout is not None and not proc.stdout.closed:
            with contextlib.suppress(Exception):
                proc.stdout.close()


def test_run_streaming_pip_timeout_degraded_without_job_object_does_not_block_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import os
    import signal
    import time

    mod = _load_launch_app()
    monkeypatch.setattr(mod, "_attach_windows_job_object", lambda _proc: None)
    pid_file = tmp_path / "orphan_degraded.pid"
    child_code = (
        f"import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"time.sleep(3.5)"
    )
    parent_code = (
        f"import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"print('Collecting degraded-holder>=1.0', flush=True)"
    )
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        mod._run_streaming_pip(
            [sys.executable, "-c", parent_code],
            cwd=str(ROOT),
            timeout=0.5,
            say=lambda _line: None,
        )
    elapsed = time.monotonic() - t0
    # Orphan child sleeps 3.5s holding stdout open; < 2.2s strictly proves we did not block
    # on pipe close while tolerating Windows taskkill overhead under full-suite CPU load.
    assert elapsed < 2.2, (
        f"_run_streaming_pip blocked on pipe close when Job Object was unavailable: {elapsed:.2f}s"
    )
    # Clean up the detached test child so no stray process lingers.
    if pid_file.exists():
        pid = int(pid_file.read_text().strip())
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        else:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


class _StubStorage:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.recordings: dict[str, list[Path]] = {}
        self.calls: list[dict[str, Any]] = []

    def list_recordings(self, speaker: str) -> list[Path]:
        return list(self.recordings.get(speaker, []))

    def add_recording(
        self,
        speaker: str,
        source_path: Path,
        original_filename: str | None = None,
        source: str = "upload",
        move: bool = False,
    ) -> Path:
        target_dir = self.root / speaker
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / (original_filename or source_path.name)
        if move:
            shutil.move(str(source_path), str(dest))
        else:
            dest.write_bytes(source_path.read_bytes())
        self.recordings.setdefault(speaker, []).append(dest)
        self.calls.append(
            {
                "speaker": speaker,
                "dest": dest,
                "original_filename": original_filename,
                "source": source,
                "move": move,
            }
        )
        return dest


def test_register_file_recording_transcodes_m4a_via_av(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    src = tmp_path / "sample.m4a"
    src.write_bytes(b"fake-m4a-bytes")

    class _FakeFrame:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_ndarray(self) -> np.ndarray:
            return self._arr

    class _FakeResampler:
        def __init__(self, format: str, layout: str, rate: int) -> None:
            assert format == "fltp"
            assert layout == "mono"
            assert rate == 24000

        def resample(self, frame: Any) -> list[_FakeFrame]:
            if frame is None:
                return []
            return [frame]

    class _FakeContainer:
        def __init__(self) -> None:
            self.streams = [types.SimpleNamespace(type="audio", channels=1)]

        def decode(self, _stream: Any) -> list[_FakeFrame]:
            pcm = (np.sin(np.linspace(0, 10, 4800)) * 0.4).astype(np.float32).reshape(1, -1)
            return [_FakeFrame(pcm)]

        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    fake_av = types.ModuleType("av")
    fake_av.open = lambda _path: _FakeContainer()  # type: ignore[attr-defined]
    fake_av.audio = types.SimpleNamespace(  # type: ignore[attr-defined]
        resampler=types.SimpleNamespace(AudioResampler=_FakeResampler)
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)

    eng = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    storage = _StubStorage(tmp_path / "voices")
    spk = eng._register_file_recording(storage, src)

    assert len(storage.calls) == 1
    dest = storage.calls[0]["dest"]
    assert dest.suffix == ".wav"
    assert storage.calls[0]["original_filename"] == "sample.wav"
    assert storage.calls[0]["move"] is True
    assert spk.startswith("f_")
    with wave.open(str(dest), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 4800


def test_register_file_recording_m4a_falls_back_to_soundfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    src = tmp_path / "voice.m4a"
    src.write_bytes(b"fake-m4a")

    broken_av = types.ModuleType("av")

    def _boom(_path: str) -> Any:
        raise RuntimeError("av decode failed")

    broken_av.open = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", broken_av)

    fake_sf = types.ModuleType("soundfile")
    stereo = np.stack(
        [
            np.full(1600, 0.25, dtype=np.float32),
            np.full(1600, -0.05, dtype=np.float32),
        ],
        axis=1,
    )
    fake_sf.read = lambda _path, dtype="float32", always_2d=False: (stereo, 16000)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    eng = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    storage = _StubStorage(tmp_path / "voices")
    eng._register_file_recording(storage, src)

    dest = storage.calls[0]["dest"]
    assert dest.suffix == ".wav"
    with wave.open(str(dest), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400


def test_register_file_recording_m4a_all_decoders_fail_raises_chinese_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    src = tmp_path / "corrupt.m4a"
    src.write_bytes(b"not-audio")

    def _fail(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("unsupported codec")

    broken_av = types.ModuleType("av")
    broken_av.open = _fail  # type: ignore[attr-defined]
    broken_sf = types.ModuleType("soundfile")
    broken_sf.read = _fail  # type: ignore[attr-defined]
    broken_ta = types.ModuleType("torchaudio")
    broken_ta.load = _fail  # type: ignore[attr-defined]
    broken_lr = types.ModuleType("librosa")
    broken_lr.load = _fail  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "av", broken_av)
    monkeypatch.setitem(sys.modules, "soundfile", broken_sf)
    monkeypatch.setitem(sys.modules, "torchaudio", broken_ta)
    monkeypatch.setitem(sys.modules, "librosa", broken_lr)

    eng = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    storage = _StubStorage(tmp_path / "voices")
    with pytest.raises(RuntimeError, match="无法解码参考音频文件") as exc_info:
        eng._register_file_recording(storage, src)
    msg = str(exc_info.value)
    assert ".m4a" in msg
    assert ".wav" in msg
    assert "重新检查 / 修复" in msg
