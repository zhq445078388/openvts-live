"""Source-contract and C# compilation tests for OpenVTSLauncher UX flow (P2-11, B1-17, B1-18)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_CS = ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
DEFAULT_CSC = Path(r"C:\WINDOWS\Microsoft.NET\Framework64\v4.0.30319\csc.exe")


@pytest.fixture(scope="module")
def launcher_src() -> str:
    return LAUNCHER_CS.read_text(encoding="utf-8")


def _extract_method(src: str, signature_prefix: str) -> str:
    start = src.find(signature_prefix)
    assert start != -1, f"Method not found: {signature_prefix}"
    brace_start = src.find("{", start)
    assert brace_start != -1
    depth = 0
    for idx in range(brace_start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed method body: {signature_prefix}")


def test_missing_models_prompt_chains_tts_when_not_ready(launcher_src: str) -> None:
    start_dl = _extract_method(launcher_src, "private void StartModelDownload()")
    assert "!lastModelStatus.TtsReady" in start_dl
    assert "OnDownloadOrEnableZipVoice()" in start_dl

    finish_dl = _extract_method(launcher_src, "private void FinishModelDownload(int code)")
    assert "!status.TtsReady" in finish_dl
    assert "OnDownloadOrEnableZipVoice()" in finish_dl

    finish_zv = _extract_method(launcher_src, "private void FinishZipVoiceDownload(int code)")
    assert "RefreshModelStatus(" in finish_zv
    assert "LaunchAppAndClose()" in finish_zv


def test_first_run_bootstrap_chains_missing_models_prompt(launcher_src: str) -> None:
    first_run_idx = launcher_src.find("internal sealed class FirstRunSetupForm")
    assert first_run_idx != -1
    first_run_block = launcher_src[first_run_idx : launcher_src.find("internal enum ManagerMode")]
    assert "PendingManagerMode" in first_run_block
    assert "RunModelStatus(" in first_run_block
    assert "TransitionToManager(ManagerMode.MissingModelsPrompt)" in first_run_block

    run_normal = _extract_method(
        launcher_src, "private static int RunNormalFlow(LauncherOptions options)"
    )
    assert "setup.PendingManagerMode != ManagerMode.None" in run_normal


def test_mirror_rotation_collapsible_ui_and_friendly_labels(launcher_src: str) -> None:
    next_mirror = _extract_method(launcher_src, "public static string NextMirror(string current)")
    assert 'normalized == "auto") return "cn"' in next_mirror
    assert 'normalized == "cn") return "global"' in next_mirror
    assert 'return "auto"' in next_mirror

    rotate = _extract_method(
        launcher_src, "private void RotateMirrorIfAutoOnRetry(ref bool failedFlag)"
    )
    assert "prefs.MirrorModeExplicit" in rotate
    assert "LauncherPrefs.NextMirror(mirrorMode)" in rotate

    assert "下载太慢？换个下载源" in launcher_src
    assert "ExpandMirrorSelector()" in launcher_src
    assert "mirrorExpanded = false" in launcher_src

    labels_match = re.search(
        r"MirrorLabels\s*=\s*new\s+string\[\]\s*\{(.*?)\};",
        launcher_src,
        flags=re.DOTALL,
    )
    assert labels_match is not None
    labels_body = labels_match.group(1)
    assert "自动选择" in labels_body
    assert "国内源" in labels_body
    assert "海外源" in labels_body
    for forbidden in ("(auto)", "(cn)", "(global)", "（auto）", "（cn）", "（global）"):
        assert forbidden not in labels_body
    # CLI help flag values must stay intact.
    assert "--mirror-mode <auto|cn|global>" in launcher_src


def test_mirror_auto_is_not_explicit_in_load_and_ui_handlers(launcher_src: str) -> None:
    load_fn = _extract_method(launcher_src, "public static LauncherPrefs Load(string path)")
    assert 'rawMode == "cn" || rawMode == "global"' in load_fn
    assert "prefs.MirrorModeExplicit = (rawMode == \"cn\" || rawMode == \"global\");" in load_fn
    assert "prefs.MirrorModeExplicit = true;" not in load_fn

    on_mirror = _extract_method(
        launcher_src, "private void OnMirrorChanged(object sender, EventArgs e)"
    )
    assert (
        'prefs.MirrorModeExplicit = (mirrorMode == "cn" || mirrorMode == "global");'
        in on_mirror
    )
    assert "prefs.MirrorModeExplicit = true;" not in on_mirror

    apply_override = _extract_method(
        launcher_src,
        "private static string ApplyMirrorOverride("
        "LauncherOptions options, LauncherPrefs prefs, AppLayout layout)",
    )
    assert (
        'prefs.MirrorModeExplicit = (prefs.MirrorMode == "cn" || prefs.MirrorMode == "global");'
        in apply_override
    )


def test_manage_mode_auto_update_check_and_copy(launcher_src: str) -> None:
    manager_idx = launcher_src.find("internal sealed class ManagerForm")
    assert manager_idx != -1
    on_shown = _extract_method(launcher_src[manager_idx:], "protected override void OnShown(")
    assert "mode == ManagerMode.Manage" in on_shown
    assert "autoUpdateCheckTriggered" in on_shown
    assert "StartUpdateCheck()" in on_shown

    assert "点击下方「下载并安装更新」（会自动保留个人数据）" in launcher_src
    assert (
        "无法确认这个更新包是否完整、安全。建议点「否」，稍后重新检查更新。" in launcher_src
    )


def test_zip_update_clear_steps_and_open_folder_button(launcher_src: str) -> None:
    assert "请解压后覆盖到新的目录使用" not in launcher_src
    assert "打开所在文件夹" in launcher_src
    zip_dialog = _extract_method(launcher_src, "private void ShowZipUpdateDialog(string fullPath)")
    assert 'explorer.FileName = "explorer.exe"' in zip_dialog
    assert '"/select,"' in zip_dialog
    # Preserve .exe installer handling.
    start_installer = _extract_method(
        launcher_src, "private void StartInstaller(string path, bool verifiedSha256)"
    )
    assert '.EndsWith(".exe"' in start_installer
    assert '"/CLOSEAPPLICATIONS"' in start_installer


def test_splash_slow_load_hint_and_failure_autorepair_prompt(launcher_src: str) -> None:
    on_poll = _extract_method(launcher_src, "private void OnPoll(object sender, EventArgs e)")
    assert "首次加载较慢，请稍候…" in on_poll
    assert "HasSmokeExitMs" in on_poll
    assert 'FailureLogging.NewAttempt("启动 OpenVTS-Live"' in on_poll
    assert "AddRelatedLogTail" in on_poll
    assert "FailureLogging.Report(" in on_poll
    assert "启动失败了。要自动检查并修复运行环境吗？" not in on_poll
    assert "explorer.exe" not in on_poll


def test_voice_install_confirm_dialog_simplified(launcher_src: str) -> None:
    method = _extract_method(launcher_src, "private void OnDownloadOrEnableZipVoice()")
    assert "--install-voice-tier" in method
    assert "--voice-tier" in method
    assert "bootstrap_voicelab.ps1" not in method
    assert "bootstrap_voicelab.ps1" not in launcher_src
    assert "预计下载大小" in method
    assert "支持语言：中文 / 英文（日语暂不开放）" in method
    assert "MessageBoxButtons.YesNo" in method
    assert "当前运行环境尚未就绪或缺少安装入口" in method
    assert "未找到安装脚本 bootstrap_voicelab.ps1" not in launcher_src
    assert "UniDic" not in method
    assert "MIT" not in method
    assert "Python 3.11.9" not in method
    assert "OpenVoice V2" not in launcher_src


def test_terminology_cleanup_pip_filtering_and_error_copy_button(launcher_src: str) -> None:
    for required in (
        "一键修复",
        "运行环境：已就绪",
        "运行环境：未安装",
        "正在准备运行环境…",
        "说话声音",
        "听音识别",
        "安装说话声音",
        "正在安装组件（{0}/{1}）",
        "复制错误信息",
        "当前运行环境尚未就绪或缺少安装入口",
    ):
        assert required in launcher_src, f"Missing required text: {required}"

    assert "统一单 Python 3.11.9 运行" not in launcher_src
    assert "统一 Python 3.11.9" not in launcher_src
    assert "检查/修复依赖" not in launcher_src
    assert "语音合成 (OpenVoice V2)" not in launcher_src

    maint = _extract_method(launcher_src, "private void HandleMaintenanceLine(string line)")
    assert '"[DL] "' in maint
    assert '"[PIP_DL] "' in maint
    assert '"[STAGE] "' in maint
    # Raw pip lines must not be truncated/shown verbatim to the user.
    assert "正在安装组件（{0}/{1}）" in maint
    assert "正在下载依赖 {0}" not in maint


def test_csc_compiles_launcher_cleanly(tmp_path: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("csc.exe compilation test only runs on Windows")

    csc_path = str(DEFAULT_CSC) if DEFAULT_CSC.is_file() else shutil.which("csc")
    if not csc_path:
        pytest.skip("C# compiler (csc.exe) not found on this machine")

    out_exe = tmp_path / "ovts_w1a_test.exe"
    cmd = [
        csc_path,
        "/nologo",
        "/target:winexe",
        "/platform:x64",
        "/optimize+",
        f"/out:{out_exe}",
        "/r:System.dll",
        "/r:System.Drawing.dll",
        "/r:System.Windows.Forms.dll",
        "/r:System.Core.dll",
        str(LAUNCHER_CS),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"csc failed:\n{result.stdout}\n{result.stderr}"
    assert out_exe.is_file()


def test_native_methods_drag_pinvoke_entry_points(launcher_src: str) -> None:
    native_block = _extract_method(launcher_src, "internal static class NativeMethods")

    def _get_dll_import_attr(method_name: str) -> str:
        match = re.search(
            rf"\[DllImport\s*\((.*?)\)\]\s*private\s+static\s+extern\s+[\w.]+\s+{method_name}\s*\(",
            native_block,
            flags=re.DOTALL,
        )
        assert match is not None, f"DllImport attribute not found for {method_name}"
        return match.group(1)

    send_attr = _get_dll_import_attr("SendMessageInternal")
    assert re.search(r'"user32\.dll"', send_attr)
    assert re.search(r'EntryPoint\s*=\s*"SendMessageW"', send_attr)
    assert re.search(r"CharSet\s*=\s*CharSet\.Unicode", send_attr)
    assert re.search(r"ExactSpelling\s*=\s*true", send_attr)

    release_attr = _get_dll_import_attr("ReleaseCaptureInternal")
    assert re.search(r'"user32\.dll"', release_attr)
    assert re.search(r'EntryPoint\s*=\s*"ReleaseCapture"', release_attr)
    assert re.search(r"ExactSpelling\s*=\s*true", release_attr)


def test_splash_form_not_topmost_and_no_focus_or_position_reset(launcher_src: str) -> None:
    fluent_ctor = _extract_method(launcher_src, "public FluentForm()")
    assert re.search(r"StartPosition\s*=\s*FormStartPosition\.CenterScreen\s*;", fluent_ctor)

    splash_block = _extract_method(launcher_src, "internal sealed class SplashForm : FluentForm")
    assert "TopMost" not in splash_block
    forbidden_patterns = (
        r"\bStartPosition\s*=",
        r"(?<!\.)\bLocation\s*=",
        r"\bthis\.Location\s*=",
        r"\bActivate\s*\(",
        r"\bBringToFront\s*\(",
        r"\bFocus\s*\(",
        r"\bSelect\s*\(",
    )
    for pattern in forbidden_patterns:
        assert not re.search(pattern, splash_block), f"Unexpected SplashForm pattern: {pattern}"

    set_status = _extract_method(
        splash_block, "private void SetStatus(string message, string detail, double percent)"
    )
    assert "TopMost" not in set_status
    for pattern in forbidden_patterns:
        assert not re.search(pattern, set_status), f"Unexpected SetStatus pattern: {pattern}"


def test_splash_form_enable_drag_targets_and_left_button_only(launcher_src: str) -> None:
    splash_ctor = _extract_method(
        launcher_src,
        "public SplashForm(AppLayout layout, LauncherOptions options, LauncherPrefs prefs, string mirrorMode)",
    )
    for target in ("this", "iconBox", "title", "version", "lblStatus", "lblDetail", "progress"):
        assert re.search(rf"\bEnableDrag\s*\(\s*{target}\s*\)\s*;", splash_ctor), (
            f"Missing EnableDrag({target}) in SplashForm constructor"
        )
    assert not re.search(r"\bEnableDrag\s*\(\s*closeButton\s*\)", splash_ctor)

    enable_drag = _extract_method(launcher_src, "protected void EnableDrag(Control target)")
    assert re.search(r"e\.Button\s*==\s*MouseButtons\.Left", enable_drag)
    assert re.search(r"NativeMethods\.ReleaseCapture\s*\(\s*\)\s*;", enable_drag)
    assert re.search(
        r"NativeMethods\.SendMessage\s*\(\s*Handle\s*,\s*0xA1\s*,\s*\(IntPtr\)\s*0x2\s*,\s*IntPtr\.Zero\s*\)\s*;",
        enable_drag,
    )
