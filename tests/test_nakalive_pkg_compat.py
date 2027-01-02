"""Regressions for NakaLive single-identity packaging and data-preserving uninstall-first legacy cleanup."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from openvts_live.storage import updater

ROOT = Path(__file__).resolve().parent.parent
BUILDER_PATH = ROOT / "scripts" / "build_windows_release.py"
NSI_PATH = ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"
PYPROJECT_PATH = ROOT / "pyproject.toml"
STORAGE_PS1 = ROOT / "scripts" / "storage_common.ps1"
LEGACY_SHIM_CS = ROOT / "packaging" / "windows" / "launcher" / "LegacyForwarder.cs"


def _load_builder() -> ModuleType:
    name = "openvts_build_windows_release_nakalive_uninstall_first"
    spec = importlib.util.spec_from_file_location(name, BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _encode_powershell_command(command: str) -> str:
    """Encode a command as UTF-16LE base64 so non-ASCII paths survive CP1252 consoles."""
    return base64.b64encode(command.encode("utf-16le")).decode("ascii")


_UNICODE_SHELL_LINK_CREATE_PS = r"""
$ErrorActionPreference = 'Stop'
if (-not ('OpenVtsLive.TestShellLink' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

namespace OpenVtsLive
{
    [ComImport]
    [Guid("00021401-0000-0000-C000-000000000046")]
    [ClassInterface(ClassInterfaceType.None)]
    public class TestShellLinkCom
    {
    }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("000214F9-0000-0000-C000-000000000046")]
    public interface ITestShellLinkW
    {
        void GetPath(IntPtr pszFile, int cchMaxPath, IntPtr pfd, int fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription(IntPtr pszName, int cchMaxName);
        void SetDescription(IntPtr pszName);
        void GetWorkingDirectory(IntPtr pszDir, int cchMaxPath);
        void SetWorkingDirectory(IntPtr pszDir);
        void GetArguments(IntPtr pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation(IntPtr pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, int dwReserved);
        void Resolve(IntPtr hwnd, int fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("0000010b-0000-0000-C000-000000000046")]
    public interface ITestPersistFile
    {
        void GetClassID(out Guid pClassID);
        [PreserveSig]
        int IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, uint dwMode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, [MarshalAs(UnmanagedType.Bool)] bool fRemember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string pszFileName);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string ppszFileName);
    }

    public static class TestShellLink
    {
        public static void Create(string path, string targetPath, string arguments)
        {
            object comObject = null;
            try
            {
                comObject = new TestShellLinkCom();
                ITestShellLinkW link = (ITestShellLinkW)comObject;
                link.SetPath(targetPath ?? string.Empty);
                link.SetArguments(arguments ?? string.Empty);
                ITestPersistFile file = (ITestPersistFile)comObject;
                file.Save(path, true);
            }
            finally
            {
                if (comObject != null)
                {
                    try { Marshal.FinalReleaseComObject(comObject); } catch (Exception) { }
                }
            }
        }
    }
}
'@
}
[OpenVtsLive.TestShellLink]::Create(
    $env:OPENVTS_TEST_LNK_PATH,
    $env:OPENVTS_TEST_LNK_TARGET,
    $env:OPENVTS_TEST_LNK_ARGS
)
"""


def _create_windows_shortcut(
    ps_exe: str,
    lnk_path: Path,
    target_exe: Path,
    lnk_args: str = "",
) -> subprocess.CompletedProcess[str]:
    """Create a .lnk via Unicode IShellLinkW/IPersistFile (never ANSI WScript.Shell)."""
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OPENVTS_TEST_LNK_PATH"] = str(lnk_path)
    env["OPENVTS_TEST_LNK_TARGET"] = str(target_exe)
    env["OPENVTS_TEST_LNK_ARGS"] = str(lnk_args)
    return subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            _encode_powershell_command(_UNICODE_SHELL_LINK_CREATE_PS),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )


def _snapshot_hashes(base: Path, rel_paths: list[str]) -> dict[str, str]:
    return {rel: _sha256(base / rel) for rel in rel_paths}


def _make_mock_uninst_exe(
    csc: Path,
    tmp_dir: Path,
    cs_body: str,
    out_exe: Path,
    *,
    product_name: str = "OpenVTS-Live",
    company_name: str = "OpenVTS-Live Contributors",
    with_version_attr: bool = True,
) -> Path:
    src = tmp_dir / f"mock_uninst_{out_exe.parent.name}_{out_exe.stem}.cs"
    if with_version_attr:
        attrs = (
            f'[assembly: System.Reflection.AssemblyProduct("{product_name}")]\n'
            f'[assembly: System.Reflection.AssemblyDescription("{product_name} Uninstaller")]\n'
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
    else:
        body = cs_body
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


def _write_legacy_pe_exe(csc: Path, tmp_dir: Path, out_exe: Path) -> Path:
    return _make_mock_uninst_exe(
        csc,
        tmp_dir,
        "class L { static int Main() { return 0; } }",
        out_exe,
        product_name="OpenVTS-Live",
        company_name="OpenVTS-Live Contributors",
    )


def test_single_identity_constants_and_legacy_shim_removed() -> None:
    builder = _load_builder()
    assert not LEGACY_SHIM_CS.exists()
    assert not hasattr(builder, "compile_legacy_forwarder")
    assert builder.RELEASE_FOLDER_NAME == "NakaLive"
    assert builder.LITE_FOLDER_NAME == "NakaLive-Lite"
    assert builder.PRIMARY_EXE_NAME == "NakaLive.exe"
    assert builder.RELEASE_ROOT_ITEMS == ("NakaLive.exe", "data", "skills", "runtime")
    assert "OpenVTS-Live.exe" not in builder.RELEASE_ROOT_ITEMS
    assert builder.installer_asset_name("0.7.8", lite=False) == "NakaLive-Setup-0.7.8.exe"
    assert builder.installer_asset_name("0.7.8", lite=True) == "NakaLive-Lite-Setup-0.7.8.exe"
    assert builder.DEFAULT_REPO == "OpenVTS-Live/OpenVTS-Live"

    pp = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    assert pp["project"]["version"] == "0.7.12"
    assert "mcp>=2.0" in pp["project"]["dependencies"]
    assert pp["project"]["scripts"]["nakalive"] == "openvts_live.cli:main"


def test_nsi_single_identity_and_uninstall_first_contract() -> None:
    text = NSI_PATH.read_text(encoding="utf-8")
    assert '!define PRODUCT_NAME "NakaLive"' in text
    assert '!define PRODUCT_EXE_NAME "NakaLive.exe"' in text
    assert '!define PRODUCT_UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\NakaLive"' in text
    assert '!define PRODUCT_DIR_REGKEY "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\NakaLive.exe"' in text
    assert '!define LEGACY_UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OpenVTS-Live"' in text
    assert '!define LEGACY_DIR_REGKEY "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\OpenVTS-Live.exe"' in text
    # Must NOT write legacy App Paths or stage OpenVTS-Live.exe
    assert 'WriteRegStr HKCU "${LEGACY_DIR_REGKEY}"' not in text
    assert 'File "${SOURCE_DIR}\\${LEGACY_EXE_NAME}"' not in text
    # Welcome page must NOT display legacy brand name
    welcome_lines = [ln for ln in text.splitlines() if "MUI_WELCOMEPAGE_TEXT" in ln]
    assert len(welcome_lines) == 2
    for wl in welcome_lines:
        assert "OpenVTS-Live" not in wl
        assert "中之姬" not in wl
    # Confirmation MUST occur BEFORE StopRunningOpenVTS in MainSection
    main_sec = text[text.index('Section "MainSection" SEC01'):]
    # Consolidated -InstallPreflight runs legacy recover, target uninstaller & shortcut guards
    # BEFORE legacy confirmation & non-legacy merge (covering fresh/upgrade/reinstall).
    assert "-InstallPreflight" in main_sec
    assert main_sec.index("-InstallPreflight") < main_sec.index("IDYES ovts_leg_confirmed")
    assert main_sec.index("-InstallPreflight") < main_sec.index("OpenVtsUpgradePayload")
    assert main_sec.index("-InstallPreflight") < main_sec.index("StopRunningOpenVTS")
    # ZERO blind Delete/RMDir of .lnk shortcuts anywhere in OpenVTS-Live.nsi!
    assert 'Delete "$DESKTOP\\OpenVTS-Live.lnk"' not in text
    assert 'Delete "$DESKTOP\\NakaLive.lnk"' not in text
    assert 'Delete "$SMPROGRAMS\\NakaLive\\NakaLive.lnk"' not in text
    assert 'Delete "$SMPROGRAMS\\OpenVTS-Live\\OpenVTS-Live.lnk"' not in text
    assert "-UninstallRemoveOwnedShortcutsForInstall" in main_sec
    uninst_sec = text[text.index('Section Uninstall'):]
    assert "-UninstallRemoveOwnedShortcuts" in uninst_sec
    assert 'Delete "$DESKTOP\\NakaLive.lnk"' not in uninst_sec
    assert main_sec.index("IDYES ovts_leg_confirmed") < main_sec.index("StopRunningOpenVTS")
    # Completed legacy upgrade MUST skip generic default-path handoff inference!
    assert "Var LegacyUpgradeCompleted" in text
    assert "StrCpy $LegacyUpgradeCompleted 1" in main_sec
    assert "${If} $LegacyUpgradeCompleted == 0" in main_sec
    # Late commit point: write & read-back verify handoff, THEN commit, THEN delete legacy App Paths
    assert "-UninstallLegacyDeferCommit" in main_sec
    assert "-UninstallLegacyCommitPending -UninstallLegacyRequireHandoff" in main_sec
    assert 'WriteINIStr "$INSTDIR\\data\\runtime\\installer_handoff.ini" "handoff" "previous_data_dir" "$LegacyInstDir\\data"' in main_sec
    assert 'ReadINIStr $3 "$INSTDIR\\data\\runtime\\installer_handoff.ini" "handoff" "previous_data_dir"' in main_sec
    assert 'ReadRegStr $5 HKCU "Software\\OpenVTS-Live" "PreservedDataDir"' in main_sec
    handoff_pos = main_sec.index('ReadRegStr $5 HKCU "Software\\OpenVTS-Live" "PreservedDataDir"')
    commit_pos = main_sec.index("-UninstallLegacyCommitPending -UninstallLegacyRequireHandoff")
    assert handoff_pos < commit_pos
    assert commit_pos < main_sec.index('DeleteRegKey HKCU "${LEGACY_DIR_REGKEY}"')
    # No /TIMEOUT= killing active recovery / verify / legacy uninstall / merge child processes
    for ln in text.splitlines():
        if "nsExec::ExecToStack" in ln and any(
            tok in ln
            for tok in (
                "-UninstallLegacyRecoverOnly",
                "-UninstallLegacyVerifyIdentityOnly",
                "-UninstallLegacyVerifyTargetUninstallerOnly",
                "-UninstallLegacyVerifyShortcutsOnly",
                "-UninstallRemoveOwnedShortcutsForInstall",
                "-UninstallLegacyDeferCommit",
                "-UninstallLegacyCommitPending",
                "-UpgradeMergeInstallRoot",
            )
        ):
            assert "/TIMEOUT=" not in ln, f"Transactional nsExec must not timeout-kill: {ln}"
    # CheckLegacyOpenVtsCandidate requires BOTH exe and uninst + non-empty UninstallString/DisplayName
    cand_macro = text[text.index("!macro CheckLegacyOpenVtsCandidate"):text.index("!macro CheckExistingInstallCandidate")]
    assert 'ReadRegStr $LegacyUninstStr HKCU "${LEGACY_UNINST_KEY}" "UninstallString"' in cand_macro
    assert 'IfFileExists "$0\\${LEGACY_EXE_NAME}" 0 ${suffix}_done' in cand_macro
    assert 'IfFileExists "$0\\uninst.exe" 0 ${suffix}_done' in cand_macro
    assert "0x400" in cand_macro
    # Safe env-var passing (no quote injection; register t r0 avoids System plugin stripping inner quotes) and stage-first transactional merge
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "$LegacyInstDir")' in text
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "$LegacyUninstStr")' not in text
    assert 't "$LegacyUninstStr"' not in text
    push0_pos = main_sec.index("Push $0")
    push1_pos = main_sec.index("Push $1", push0_pos)
    strcpy_pos = main_sec.index("StrCpy $0 $LegacyUninstStr", push1_pos)
    set_env_pos = main_sec.index(
        "System::Call 'kernel32::SetEnvironmentVariable(t \"OPENVTS_LEGACY_UNINST_STR\", t r0) i .r1'",
        strcpy_pos,
    )
    if_zero_pos = main_sec.index("${If} $1 == 0", set_env_pos)
    endif_pos = main_sec.index("${EndIf}", if_zero_pos)
    fail_block = main_sec[if_zero_pos:endif_pos]
    assert "Pop $1" in fail_block
    assert "Pop $0" in fail_block
    assert fail_block.index("Pop $1") < fail_block.index("Pop $0")
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")' in fail_block
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "")' in fail_block
    assert 'RMDir /r "$UpgradeStageDir"' in fail_block
    assert "SetErrorLevel 2" in fail_block
    assert "Abort" in fail_block
    pop1_after = main_sec.index("Pop $1", endif_pos)
    pop0_after = main_sec.index("Pop $0", pop1_after)
    verify_call_pos = main_sec.index(
        'nsExec::ExecToStack \'"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$UpgradeStageDir\\runtime\\app\\storage_common.ps1" -UninstallLegacyVerifyIdentityOnly\'',
        pop0_after,
    )
    assert push0_pos < push1_pos < strcpy_pos < set_env_pos < if_zero_pos < endif_pos < pop1_after < pop0_after < verify_call_pos
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_TARGET_DIR", t "$INSTDIR")' in text
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_STAGE_DIR", t "$UpgradeStageDir")' in text
    assert "-UninstallLegacyVerifyIdentityOnly" in text
    assert "IDYES ovts_leg_confirmed" in text
    assert "已取消安装，旧版 OpenVTS-Live 与所有数据未被改动。" in text
    # Real web URL unchanged
    assert '!define PRODUCT_WEB_SITE "https://github.com/OpenVTS-Live/OpenVTS-Live"' in text


def test_nsi_handoff_writes_seed_utf16le_bom() -> None:
    text = NSI_PATH.read_text(encoding="utf-8-sig")
    first = 'WriteINIStr "$INSTDIR\\data\\runtime\\installer_handoff.ini" "handoff" "previous_data_dir" "$LegacyInstDir\\data"'
    second = 'WriteINIStr "$INSTDIR\\data\\runtime\\installer_handoff.ini" "handoff" "previous_data_dir" "$LegacyDataDir"'
    assert first in text and second in text
    first_pos = text.index(first)
    second_pos = text.index(second)
    assert first_pos < second_pos
    first_open = text.rfind('FileOpen $9 "$INSTDIR\\data\\runtime\\installer_handoff.ini" w', 0, first_pos)
    assert first_open != -1
    first_block = text[first_open:first_pos]
    assert 'FileWriteUTF16LE /BOM $9 ""' in first_block
    assert 'ovts_leg_handoff_bom_open_fail' in first_block
    assert 'ovts_leg_handoff_bom_write_fail' in first_block
    assert 'Goto ovts_leg_commit_fail' in first_block
    second_open = text.rfind('FileOpen $9 "$INSTDIR\\data\\runtime\\installer_handoff.ini" w', first_pos, second_pos)
    assert second_open != -1
    second_block = text[second_open:second_pos]
    assert 'FileWriteUTF16LE /BOM $9 ""' in second_block
    assert text.count('FileWriteUTF16LE /BOM $9 ""') >= 2


def test_release_manifest_single_exe_and_excludes_data(tmp_path: Path) -> None:
    builder = _load_builder()
    stage = tmp_path / "NakaLive"
    (stage / "runtime" / "app").mkdir(parents=True)
    (stage / "skills").mkdir(parents=True)
    (stage / "data").mkdir(parents=True)
    (stage / "NakaLive.exe").write_bytes(b"MZ-primary")
    (stage / "runtime" / "app" / "launch_app.py").write_text("# stub\n", encoding="utf-8")
    (stage / "data" / "config.yaml").write_text("secret: keep\n", encoding="utf-8")

    files = builder.generate_release_file_manifest(stage)
    assert "NakaLive.exe" in files
    assert "OpenVTS-Live.exe" not in files
    assert "runtime/app/launch_app.py" in files
    assert not any(k.startswith("data/") for k in files)


def test_updater_flavor_matching_and_bad_sha256_rejected() -> None:
    full_a = updater.ReleaseAsset(
        name="NakaLive-Setup-0.8.0.exe",
        url="https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.8.0/NakaLive-Setup-0.8.0.exe",
        sha256="a" * 64,
        kind="installer",
    )
    lite_a = updater.ReleaseAsset(
        name="NakaLive-Lite-Setup-0.8.0.exe",
        url="https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.8.0/NakaLive-Lite-Setup-0.8.0.exe",
        sha256="b" * 64,
        kind="lite-installer",
    )
    junk = updater.ReleaseAsset(
        name="NakaLive-Setup-0.8.0.exe.sha256",
        url="https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.8.0/NakaLive-Setup-0.8.0.exe.sha256",
        kind="asset",
    )
    assert updater.select_update_asset([lite_a, full_a, junk]) is lite_a
    assert updater.select_update_asset([lite_a, full_a, junk], prefer_lite=False) is full_a
    assert updater.select_update_asset([lite_a, full_a, junk], prefer_lite=True) is lite_a
    assert updater.select_update_asset([junk]) is None

    with pytest.raises(updater.UpdateSecurityError):
        updater.parse_release_payload(
            {
                "version": "0.8.0",
                "assets": [
                    {
                        "name": "NakaLive-Setup-0.8.0.exe",
                        "browser_download_url": "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.8.0/NakaLive-Setup-0.8.0.exe",
                        "sha256": "invalid-sha",
                    }
                ],
            }
        )


def test_launcher_prefer_lite_wires_into_check_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "openvts_launch_app_flavor_uf_tests"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "launch_app.py")
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    sys.modules[name] = launcher
    spec.loader.exec_module(launcher)

    app_dir = tmp_path / "runtime" / "app"
    py_dir = tmp_path / "runtime" / "python"
    app_dir.mkdir(parents=True)
    py_dir.mkdir(parents=True)
    (py_dir / "python.exe").write_bytes(b"MZ")
    (app_dir / "release_manifest.json").write_text(
        json.dumps({"version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
    )
    monkeypatch.setattr(launcher, "IS_PACKAGED", True)
    monkeypatch.setattr(launcher, "APP_DIR", app_dir)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", py_dir)

    seen: list[bool | None] = []

    class _FakeUpdater:
        @staticmethod
        def check_for_update(_cur: str, **_kw: object) -> dict[str, object]:
            seen.append(_kw.get("prefer_lite"))  # type: ignore[arg-type]
            return {"status": "up_to_date", "update_available": False, "latest_version": "0.7.7", "asset": None, "message": "最新"}

    monkeypatch.setattr(launcher, "_load_storage_module", lambda _m: _FakeUpdater)
    assert launcher._run_check_update(tmp_path / "data") == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["install_flavor"] == "lite"
    assert launcher._run_download_update(tmp_path / "data", json_progress=True) == 0
    assert seen == [True, True]

    (app_dir / "release_manifest.json").write_text(
        json.dumps({"version": "0.7.7", "flavor": "full"}), encoding="utf-8"
    )
    assert launcher._run_check_update(tmp_path / "data") == 0
    assert seen == [True, True, False]


def _build_legacy_077_tree(root: Path, csc: Path | None = None, tmp_dir: Path | None = None) -> list[str]:
    files = {
        "OpenVTS-Live.exe": b"old-077-exe",
        "runtime/app/launch_app.py": b"# old launch\n",
        "runtime/app/release_manifest.json": json.dumps(
            {"schema": 1, "name": "OpenVTS-Live", "version": "0.7.7", "layout": "packaged"}
        ).encode("utf-8"),
        "runtime/python/user_notes.txt": b"USER-NOTE-INSIDE-RUNTIME-PYTHON",
        "runtime/python/Lib/extra.onnx.data": b"ONNX-EXTERNAL-DATA-INSIDE-PYTHON",
        "runtime/checkpoints/custom_extra.safetensors": b"UNIQUE-WEIGHT-IN-RUNTIME",
        "runtime/custom/notes.txt": b"UNKNOWN-USER-NOTES-IN-RUNTIME",
        "skills/openvts-live/my_custom_note.md": b"# Custom Note Inside Official Skill Dir\n",
        "skills/my_custom_skill.md": b"# Custom User Skill\n",
        "data/config.yaml": b"tts_tier: high\ncustom_ext: D:\\ext_models\n",
        "data/lore.db": b"SQLITE-FAKE-DB",
        "data/presets.json": b'{"p": 1}',
        "data/voices/user_voice.wav": b"RIFF-USER-VOICE",
        "data/personas/alice.yaml": b"name: alice\n",
        "data/models/stt/sensevoice.onnx": b"ONNX-STT-MODEL",
        "data/tts_runtime/gpt_sovits_v2proplus/weights/s1v3.ckpt": b"CKPT-GSV",
        "data/tts_runtime/old_unused_engine/legacy.pth": b"OLD-ENGINE-WEIGHT-MUST-KEEP",
        "data/tts_runtime/.downloads/big.gguf.part": b"PARTIAL-CHUNK-DATA",
        "data/tts_runtime/.downloads/big.gguf.part.state.json": b'{"done": 18}',
    }
    for rel, content in files.items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)
    if csc is not None and tmp_dir is not None:
        _write_legacy_pe_exe(csc, tmp_dir, root / "OpenVTS-Live.exe")
    return [
        r
        for r in files
        if r.startswith("data/")
        or r.startswith("runtime/checkpoints/")
        or r
        in (
            "runtime/custom/notes.txt",
            "runtime/python/user_notes.txt",
            "runtime/python/Lib/extra.onnx.data",
            "skills/openvts-live/my_custom_note.md",
            "skills/my_custom_skill.md",
        )
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell + csc uninstall-first test")
def test_uninstall_first_quarantine_protects_all_assets_even_against_rogue_uninstaller(
    tmp_path: Path,
) -> None:
    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    legacy = tmp_path / "OpenVTS-Live-077"
    protected_rels = _build_legacy_077_tree(legacy, csc, tmp_path)
    before = _snapshot_hashes(legacy, protected_rels)

    # Rogue uninstaller deletes OpenVTS-Live.exe, data/, runtime/, AND skills/!
    prior_manifest = legacy / "data" / "runtime" / "legacy_protected_manifest.json"
    prior_manifest.parent.mkdir(parents=True, exist_ok=True)
    prior_manifest.write_text('{"prior": true}', encoding="utf-8")
    rogue_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main(string[] args) {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  string exe = Path.Combine(dir, \"OpenVTS-Live.exe\");\n"
        "  if (File.Exists(exe)) File.Delete(exe);\n"
        "  foreach (string sub in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
        "    string p = Path.Combine(dir, sub);\n"
        "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
        "  }\n"
        "  return 0;\n"
        "} }\n"
    )
    uninst = _make_mock_uninst_exe(csc, tmp_path, rogue_cs, legacy / "uninst.exe")

    env = dict(os.environ)
    env["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / "txn_index_rogue.json")
    env["OPENVTS_LEGACY_DIR"] = str(legacy)
    env["OPENVTS_LEGACY_UNINST_STR"] = f'"{uninst}"'
    r = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert "LEGACY_UNINSTALL_OK" in r.stdout
    assert not (legacy / "OpenVTS-Live.exe").exists()
    after = _snapshot_hashes(legacy, protected_rels)
    assert after == before
    # Pre-existing legacy_protected_manifest.json MUST NOT be overwritten; a unique copy is written!
    assert prior_manifest.read_text(encoding="utf-8") == '{"prior": true}'
    extra_manifests = list((legacy / "data" / "runtime").glob("legacy_protected_manifest.*.json"))
    assert len(extra_manifests) == 1
    assert not (legacy.parent / ".nakalive-preserve-journal.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell uninstall-first negative tests")
def test_uninstall_first_rejects_untrusted_missing_failed_and_leftover_exe(
    tmp_path: Path,
) -> None:
    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    def _run_helper(legacy_dir: Path, uninst_str: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / f"txn_{legacy_dir.name}.json")
        env["OPENVTS_LEGACY_DIR"] = str(legacy_dir)
        env["OPENVTS_LEGACY_UNINST_STR"] = uninst_str
        return subprocess.run(
            [
                ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(STORAGE_PS1),
                "-UninstallLegacySkipRegistryCheck",
                "-UninstallLegacySkipProcessKill",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    # Neg 1: untrusted UninstallString pointing elsewhere
    d1 = tmp_path / "neg_untrusted"
    rels1 = _build_legacy_077_tree(d1, csc, tmp_path)
    before1 = _snapshot_hashes(d1, rels1)
    _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d1 / "uninst.exe")
    r1 = _run_helper(d1, r'"C:\evil\arbitrary.exe" /S')
    assert r1.returncode == 10
    assert _snapshot_hashes(d1, rels1) == before1

    # Neg 2: missing uninst.exe
    d2 = tmp_path / "neg_missing"
    rels2 = _build_legacy_077_tree(d2, csc, tmp_path)
    before2 = _snapshot_hashes(d2, rels2)
    r2 = _run_helper(d2, "")
    assert r2.returncode == 10
    assert _snapshot_hashes(d2, rels2) == before2

    # Neg 3: uninst.exe returns non-zero (failure/cancel) -> MUST restore ALL assets
    d3 = tmp_path / "neg_fail"
    rels3 = _build_legacy_077_tree(d3, csc, tmp_path)
    before3 = _snapshot_hashes(d3, rels3)
    u3 = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 5; } }", d3 / "uninst.exe")
    r3 = _run_helper(d3, f'"{u3}"')
    assert r3.returncode == 14
    assert _snapshot_hashes(d3, rels3) == before3
    assert (d3 / "OpenVTS-Live.exe").is_file()

    # Neg 4: uninst.exe exits 0 but leaves OpenVTS-Live.exe behind -> MUST restore & fail
    d4 = tmp_path / "neg_leftover"
    rels4 = _build_legacy_077_tree(d4, csc, tmp_path)
    before4 = _snapshot_hashes(d4, rels4)
    u4 = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d4 / "uninst.exe")
    r4 = _run_helper(d4, f'"{u4}"')
    assert r4.returncode == 16
    assert _snapshot_hashes(d4, rels4) == before4

    # Neg 5: orphan uninst.exe (missing OpenVTS-Live.exe) -> MUST reject exit 10
    d5 = tmp_path / "neg_orphan_uninst"
    rels5 = _build_legacy_077_tree(d5, csc, tmp_path)
    before5 = _snapshot_hashes(d5, rels5)
    (d5 / "OpenVTS-Live.exe").unlink()
    u5 = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d5 / "uninst.exe")
    r5 = _run_helper(d5, f'"{u5}"')
    assert r5.returncode == 10
    assert _snapshot_hashes(d5, rels5) == before5

    # Neg 6: empty UninstallString -> MUST reject exit 10 (never guess uninst.exe)
    d6 = tmp_path / "neg_empty_uninst_str"
    rels6 = _build_legacy_077_tree(d6, csc, tmp_path)
    before6 = _snapshot_hashes(d6, rels6)
    _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d6 / "uninst.exe")
    r6 = _run_helper(d6, "")
    assert r6.returncode == 10
    assert _snapshot_hashes(d6, rels6) == before6

    # Neg 7: reused directory with OpenVTS-Live.exe + uninst.exe but NO identity fingerprint -> exit 10
    d7 = tmp_path / "neg_reused_dir"
    d7.mkdir()
    (d7 / "OpenVTS-Live.exe").write_bytes(b"FAKE-APP")
    (d7 / "data").mkdir()
    (d7 / "data" / "other_app.txt").write_bytes(b"DO-NOT-TOUCH")
    u7 = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d7 / "uninst.exe")
    r7 = _run_helper(d7, f'"{u7}"')
    assert r7.returncode == 10
    assert (d7 / "data" / "other_app.txt").read_bytes() == b"DO-NOT-TOUCH"

    # Neg 8: DisplayName mismatch -> exit 10
    d8 = tmp_path / "neg_wrong_display"
    rels8 = _build_legacy_077_tree(d8, csc, tmp_path)
    before8 = _snapshot_hashes(d8, rels8)
    u8 = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", d8 / "uninst.exe")
    env8 = dict(os.environ)
    env8["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / "txn_d8.json")
    env8["OPENVTS_LEGACY_DIR"] = str(d8)
    env8["OPENVTS_LEGACY_UNINST_STR"] = f'"{u8}"'
    r8 = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacyDisplayName", "SomeOtherApp 2.0",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env8, timeout=60,
    )
    assert r8.returncode == 10
    assert _snapshot_hashes(d8, rels8) == before8

    # Neg 9: foreign uninst.exe replacing OpenVTS-Live's uninst.exe -> MUST reject exit 10!
    d9 = tmp_path / "neg_replaced_uninst"
    rels9 = _build_legacy_077_tree(d9, csc, tmp_path)
    before9 = _snapshot_hashes(d9, rels9)
    u9 = _make_mock_uninst_exe(
        csc,
        tmp_path,
        "class U { static int Main() { return 0; } }",
        d9 / "uninst.exe",
        product_name="EvilOtherApp",
    )
    r9 = _run_helper(d9, f'"{u9}"')
    assert r9.returncode == 10
    assert "uninst.exe" in r9.stdout
    assert _snapshot_hashes(d9, rels9) == before9

    # Neg 10: uninst.exe with NO product version info -> fail closed exit 10!
    d10 = tmp_path / "neg_unattributed_uninst"
    rels10 = _build_legacy_077_tree(d10, csc, tmp_path)
    before10 = _snapshot_hashes(d10, rels10)
    u10 = _make_mock_uninst_exe(
        csc,
        tmp_path,
        "class U { static int Main() { return 0; } }",
        d10 / "uninst.exe",
        with_version_attr=False,
    )
    r10 = _run_helper(d10, f'"{u10}"')
    assert r10.returncode == 10
    assert _snapshot_hashes(d10, rels10) == before10


@pytest.mark.skipif(os.name != "nt", reason="Windows fault-injection safety tests")
def test_uninstall_first_crash_recovery_empty_data_collision_and_merge_rollback(
    tmp_path: Path,
) -> None:
    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    # Fault A: Simulated crash mid-uninstall (leftover .nakalive-preserve-* + journal + index)
    # -> recovered via REAL entry path (no RecoverOnly shortcut), even with exe & registry gone!
    d_crash = tmp_path / "fault_crash"
    rels_c = _build_legacy_077_tree(d_crash)
    before_c = _snapshot_hashes(d_crash, rels_c)
    legacy_exe_bytes = (d_crash / "OpenVTS-Live.exe").read_bytes()
    tx_id_c = "deadbeef0123456789abcdef01234567"
    hold_dir = tmp_path / f".nakalive-preserve-{tx_id_c[:12]}"
    (hold_dir / "legacy_program_backup").mkdir(parents=True)
    shutil.copy2(d_crash / "OpenVTS-Live.exe", hold_dir / "legacy_program_backup" / "OpenVTS-Live.exe")
    shutil.move(str(d_crash / "data"), str(hold_dir / "data"))
    (hold_dir / "runtime_assets" / "runtime" / "custom").mkdir(parents=True, exist_ok=True)
    shutil.move(
        str(d_crash / "runtime" / "custom" / "notes.txt"),
        str(hold_dir / "runtime_assets" / "runtime" / "custom" / "notes.txt"),
    )
    (d_crash / "OpenVTS-Live.exe").unlink()
    manifest_files = []
    for rel, sha in before_c.items():
        if rel == "runtime/custom/notes.txt":
            sz = (hold_dir / "runtime_assets" / rel).stat().st_size
        elif rel.startswith("data/"):
            sz = (hold_dir / rel).stat().st_size
        else:
            sz = (d_crash / rel).stat().st_size
        manifest_files.append({"rel": rel, "group": "data" if rel.startswith("data/") else "runtime_asset", "size": sz, "sha256": sha})
    (hold_dir / "protected_assets_manifest.json").write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_id_c,
                "state": "uninstalling",
                "legacy_dir": str(d_crash),
                "hold_dir": str(hold_dir),
                "files": manifest_files,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / ".nakalive-preserve-journal.json").write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_id_c,
                "state": "uninstalling",
                "legacy_dir": str(d_crash),
                "hold_dir": str(hold_dir),
            }
        ),
        encoding="utf-8",
    )
    idx_c = tmp_path / "txn_fault_a.json"
    idx_c.write_text(
        json.dumps(
            {
                "schema": 3,
                "owner": "nakalive-legacy-upgrade",
                "tx_id": tx_id_c,
                "state": "uninstalling",
                "legacy_dir": str(d_crash),
                "target_dir": str(tmp_path / "other_target"),
                "hold_dir": str(hold_dir),
                "journal_path": str(tmp_path / ".nakalive-preserve-journal.json"),
                "pid": 0,
                "uninst_pid": 0,
            }
        ),
        encoding="utf-8",
    )
    env_c = dict(os.environ)
    env_c["OPENVTS_TXN_INDEX_PATH"] = str(idx_c)
    rec = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacyOpenVtsDir", str(d_crash),
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_c, timeout=60,
    )
    assert "LEGACY_RECOVER_OK" in rec.stdout, rec.stdout + "\n" + rec.stderr
    assert _snapshot_hashes(d_crash, rels_c) == before_c
    assert (d_crash / "OpenVTS-Live.exe").read_bytes() == legacy_exe_bytes
    assert not hold_dir.exists()
    assert not (tmp_path / ".nakalive-preserve-journal.json").exists()
    assert not idx_c.exists()

    # Fault B: Legacy uninstaller deletes data/ AND recreates EMPTY data/ + fails -> MUST restore ALL!
    d_empty = tmp_path / "fault_recreated_empty"
    rels_e = _build_legacy_077_tree(d_empty, csc, tmp_path)
    before_e = _snapshot_hashes(d_empty, rels_e)
    empty_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  Directory.CreateDirectory(Path.Combine(dir, \"data\"));\n"
        "  return 9;\n"
        "} }\n"
    )
    u_empty = _make_mock_uninst_exe(csc, tmp_path, empty_cs, d_empty / "uninst.exe")
    env_b = dict(os.environ)
    env_b["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / "txn_fault_b.json")
    r_empty = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacyOpenVtsDir", str(d_empty),
            "-UninstallLegacyRegUninstallString", f'"{u_empty}"',
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_b, timeout=60,
    )
    assert r_empty.returncode == 14
    assert _snapshot_hashes(d_empty, rels_e) == before_e

    # Fault C: Legacy uninstaller recreates colliding data/config.yaml + exits 0 -> MUST restore original & keep colliding copy!
    d_coll = tmp_path / "fault_collision"
    rels_cl = _build_legacy_077_tree(d_coll, csc, tmp_path)
    before_cl = _snapshot_hashes(d_coll, rels_cl)
    coll_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  Directory.CreateDirectory(Path.Combine(dir, \"data\"));\n"
        "  File.WriteAllText(Path.Combine(dir, \"data\", \"config.yaml\"), \"RECREATED-NEW\");\n"
        "  return 0;\n"
        "} }\n"
    )
    u_coll = _make_mock_uninst_exe(csc, tmp_path, coll_cs, d_coll / "uninst.exe")
    env_cl = dict(os.environ)
    env_cl["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / "txn_fault_c.json")
    r_coll = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacyOpenVtsDir", str(d_coll),
            "-UninstallLegacyRegUninstallString", f'"{u_coll}"',
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_cl, timeout=60,
    )
    assert r_coll.returncode == 0, r_coll.stdout + "\n" + r_coll.stderr
    assert _snapshot_hashes(d_coll, rels_cl) == before_cl
    recreated = list((d_coll / "data").glob("config.yaml.nakalive-recreated-*"))
    assert len(recreated) == 1 and recreated[0].read_text(encoding="utf-8") == "RECREATED-NEW"

    # Fault D: Transactional merge fails AFTER legacy uninst.exe succeeded -> MUST roll back legacy program + ALL data!
    d_merge = tmp_path / "fault_merge_rb"
    rels_m = _build_legacy_077_tree(d_merge, csc, tmp_path)
    before_m = _snapshot_hashes(d_merge, rels_m)
    exe_m_bytes = (d_merge / "OpenVTS-Live.exe").read_bytes()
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
    u_merge = _make_mock_uninst_exe(csc, tmp_path, del_cs, d_merge / "uninst.exe")
    # Build a valid stage dir whose file merge will fail due to a locked file in target_dir
    stage_dir = tmp_path / "stage_ok"
    (stage_dir / "runtime" / "app").mkdir(parents=True)
    (stage_dir / "skills").mkdir(parents=True)
    (stage_dir / "NakaLive.exe").write_bytes(b"new-exe")
    shutil.copy2(STORAGE_PS1, stage_dir / "runtime" / "app" / "storage_common.ps1")
    (stage_dir / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
    )
    (stage_dir / "runtime" / "app" / "locked_slot" / "newmod.py").parent.mkdir(parents=True)
    (stage_dir / "runtime" / "app" / "locked_slot" / "newmod.py").write_bytes(b"new")
    target_dir = tmp_path / "target_naka"
    (target_dir / "runtime" / "app").mkdir(parents=True)
    locked_target = target_dir / "runtime" / "app" / "locked_slot"
    locked_target.write_bytes(b"locked-conflict-file")
    env_m = dict(os.environ)
    env_m["OPENVTS_TXN_INDEX_PATH"] = str(tmp_path / "txn_fault_d.json")
    with open(locked_target, "rb"):
        r_merge = subprocess.run(
            [
                ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(STORAGE_PS1),
                "-UninstallLegacyOpenVtsDir", str(d_merge),
                "-UninstallLegacyRegUninstallString", f'"{u_merge}"',
                "-UninstallLegacyTargetInstallDir", str(target_dir),
                "-UninstallLegacyStageDir", str(stage_dir),
                "-UninstallLegacySkipRegistryCheck",
                "-UninstallLegacySkipProcessKill",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_m, timeout=60,
        )
    assert r_merge.returncode == 19, r_merge.stdout + "\n" + r_merge.stderr
    assert "已完整回滚旧版" in r_merge.stdout
    assert (d_merge / "OpenVTS-Live.exe").read_bytes() == exe_m_bytes
    assert _snapshot_hashes(d_merge, rels_m) == before_m
    assert not (tmp_path / ".nakalive-preserve-journal.json").exists()
    assert not (tmp_path / "txn_fault_d.json").exists()

    # Fault E: Incomplete stage dir -> exit 11 BEFORE touching legacy!
    bad_stage = tmp_path / "stage_incomplete"
    bad_stage.mkdir()
    r_bad_stage = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UninstallLegacyOpenVtsDir", str(d_merge),
            "-UninstallLegacyRegUninstallString", f'"{u_merge}"',
            "-UninstallLegacyTargetInstallDir", str(target_dir),
            "-UninstallLegacyStageDir", str(bad_stage),
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env_m, timeout=60,
    )
    assert r_bad_stage.returncode == 11
    assert (d_merge / "OpenVTS-Live.exe").read_bytes() == exe_m_bytes
    assert _snapshot_hashes(d_merge, rels_m) == before_m


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell Full<->Lite swap preservation test")
def test_full_to_lite_swap_and_reinstall_preserve_data_weights_and_part_files(
    tmp_path: Path,
) -> None:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        pytest.skip("PowerShell not available")

    inst = tmp_path / "NakaLive_inst"
    src_lite = tmp_path / "NakaLive_lite_stage"
    (inst / "runtime" / "python").mkdir(parents=True)
    (inst / "runtime" / "app").mkdir(parents=True)
    (inst / "skills").mkdir(parents=True)
    (inst / "NakaLive.exe").write_bytes(b"full-exe")
    (inst / "runtime" / "python" / "python.exe").write_bytes(b"PRIVATE-PY")
    protected_rels = [
        "data/config.yaml",
        "data/voices/v.wav",
        "data/tts_runtime/old_engine/m.pth",
        "data/tts_runtime/.downloads/x.gguf.part",
        "data/tts_runtime/.downloads/x.gguf.part.state.json",
        "runtime/python/python.exe",
    ]
    for rel in protected_rels:
        fp = inst / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(f"KEEP-{rel}".encode())
    before = _snapshot_hashes(inst, protected_rels)

    (src_lite / "runtime" / "app").mkdir(parents=True)
    (src_lite / "skills").mkdir(parents=True)
    (src_lite / "NakaLive.exe").write_bytes(b"lite-exe")
    (src_lite / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
    )
    fmap = {
        rel: {"size": (src_lite / rel).stat().st_size, "sha256": _sha256(src_lite / rel)}
        for rel in ("NakaLive.exe", "runtime/app/release_manifest.json")
    }
    (src_lite / "runtime" / "app" / "release_files.json").write_text(
        json.dumps({"schema": 1, "name": "NakaLive", "version": "0.7.8", "files": fmap}),
        encoding="utf-8",
    )

    r = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UpgradeMergeInstallRoot", str(inst),
            "-UpgradeMergeSourceRoot", str(src_lite),
            "-UpgradeMergeFlagFile", str(tmp_path / "flag"),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert (inst / "NakaLive.exe").read_bytes() == b"lite-exe"
    assert _snapshot_hashes(inst, protected_rels) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell Full->Lite manifest regression test")
def test_lite_upgrade_over_full_manifest_preserves_runtime_python_and_cleans_stale_app_file(
    tmp_path: Path,
) -> None:
    """Lite 升级覆盖含 runtime/python 条目的旧 Full 清单时，必须保留现用私有 Python 运行时，不产生运行时备份，且仍清理非运行时旧文件。"""
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        pytest.skip("PowerShell not available")

    inst = tmp_path / "NakaLive_full_inst"
    src_lite = tmp_path / "NakaLive_lite_stage"
    flag_file = tmp_path / "upgrade_backup.flag"

    # 构建旧 Full 安装目录及真实 release_manifest.json / release_files.json 格式
    old_files_bytes: dict[str, bytes] = {
        "NakaLive.exe": b"full-launcher-exe-r6",
        "runtime/app/obsolete_old.py": b"# stale app file to clean up\n",
        "runtime/python/python.exe": b"MOCK-PYTHON-EXE-R6",
        "runtime/python/pythonw.exe": b"MOCK-PYTHONW-EXE-R6",
        "runtime/python/Lib/site-packages/demo_dep/mod.py": b"VALUE = 42\n",
        "runtime/python/.env_stamp": b"r6-full-env-stamp\n",
        "runtime/python/Lib/site-packages/demo_dep-1.0.dist-info/RECORD": b"official-record-r6\n",
    }
    for rel, data in old_files_bytes.items():
        fp = inst / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(data)

    # 先按官方 r6 字节生成旧 Full 清单，再在磁盘上修改 RECORD 模拟用户/运行期改动
    old_manifest_files = {
        rel: {"size": len(data), "sha256": _sha256(inst / rel)}
        for rel, data in old_files_bytes.items()
    }
    old_release_manifest = inst / "runtime" / "app" / "release_manifest.json"
    old_release_manifest.write_text(
        json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "full"}),
        encoding="utf-8",
    )
    old_manifest_files["runtime/app/release_manifest.json"] = {
        "size": old_release_manifest.stat().st_size,
        "sha256": _sha256(old_release_manifest),
    }
    (inst / "runtime" / "app" / "release_files.json").write_text(
        json.dumps({"schema": 1, "name": "NakaLive", "version": "0.7.8", "files": old_manifest_files}),
        encoding="utf-8",
    )

    modified_record_rel = "runtime/python/Lib/site-packages/demo_dep-1.0.dist-info/RECORD"
    (inst / modified_record_rel).write_bytes(b"user-modified-record-content\n")

    python_rels = [
        "runtime/python/python.exe",
        "runtime/python/pythonw.exe",
        "runtime/python/Lib/site-packages/demo_dep/mod.py",
        "runtime/python/.env_stamp",
        modified_record_rel,
    ]
    python_before = _snapshot_hashes(inst, python_rels)

    # 构建新版在线 Lite 暂存载荷（清单不含 runtime/python/）
    (src_lite / "runtime" / "app").mkdir(parents=True)
    (src_lite / "skills").mkdir(parents=True)
    (src_lite / "NakaLive.exe").write_bytes(b"lite-launcher-exe-r8")
    lite_release_manifest = src_lite / "runtime" / "app" / "release_manifest.json"
    lite_release_manifest.write_text(
        json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}),
        encoding="utf-8",
    )
    lite_manifest_files = {
        rel: {"size": (src_lite / rel).stat().st_size, "sha256": _sha256(src_lite / rel)}
        for rel in ("NakaLive.exe", "runtime/app/release_manifest.json")
    }
    (src_lite / "runtime" / "app" / "release_files.json").write_text(
        json.dumps({"schema": 1, "name": "NakaLive", "version": "0.7.8", "files": lite_manifest_files}),
        encoding="utf-8",
    )

    r = subprocess.run(
        [
            ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(STORAGE_PS1),
            "-UpgradeMergeInstallRoot", str(inst),
            "-UpgradeMergeSourceRoot", str(src_lite),
            "-UpgradeMergeFlagFile", str(flag_file),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert (inst / "NakaLive.exe").read_bytes() == b"lite-launcher-exe-r8"

    # 1. runtime/python 下的 python.exe、pythonw.exe、依赖、环境戳与已修改文件全部原样保留
    for rel in python_rels:
        assert (inst / rel).is_file(), f"missing runtime/python file after Lite upgrade: {rel}"
    assert _snapshot_hashes(inst, python_rels) == python_before

    # 2. 不得为 runtime/python 子树生成任何备份文件或备份标记
    assert not flag_file.exists()
    backup_root = inst / "data" / "runtime" / "upgrade-backups"
    if backup_root.exists():
        backed_up_runtime = [
            p for p in backup_root.rglob("*")
            if p.is_file() and "runtime/python/" in p.as_posix().lower()
        ]
        assert backed_up_runtime == [], f"unexpected runtime/python backups: {backed_up_runtime}"

    # 3. 非 runtime/python 的真实过期应用文件仍应被正常清理
    assert not (inst / "runtime" / "app" / "obsolete_old.py").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows safety-fix-2 full discovery & registry tests")
def test_safety_fix_2_partial_uninstall_late_commit_spaced_reg_and_corrupt_guards(
    tmp_path: Path,
) -> None:
    import uuid
    import winreg

    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    def _run_ps(args: list[str], env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.update(env_extra)
        return subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(STORAGE_PS1), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _make_stage(stage_dir: Path) -> None:
        (stage_dir / "runtime" / "app").mkdir(parents=True, exist_ok=True)
        (stage_dir / "skills").mkdir(parents=True, exist_ok=True)
        (stage_dir / "NakaLive.exe").write_bytes(b"new-nakalive-exe")
        shutil.copy2(STORAGE_PS1, stage_dir / "runtime" / "app" / "storage_common.ps1")
        (stage_dir / "runtime" / "app" / "release_manifest.json").write_text(
            json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
        )

    # S1: Cross-dir target + NO registry + NO exe + partial uninstall (exe STILL present!)
    old_parent = tmp_path / "old drive"
    new_parent = tmp_path / "new drive"
    d_part = old_parent / "OpenVTS-Live"
    t_cross = new_parent / "NakaLive"
    old_parent.mkdir(parents=True)
    new_parent.mkdir(parents=True)
    rels_p = _build_legacy_077_tree(d_part)
    before_p = _snapshot_hashes(d_part, rels_p)
    orig_py_bytes = (d_part / "runtime" / "app" / "launch_app.py").read_bytes()
    orig_exe_bytes = (d_part / "OpenVTS-Live.exe").read_bytes()
    tx_p = "abcdef1234567890abcdef1234567890"
    hold_p = old_parent / f".nakalive-preserve-{tx_p[:12]}"
    (hold_p / "legacy_program_backup" / "runtime" / "app").mkdir(parents=True)
    shutil.copy2(d_part / "OpenVTS-Live.exe", hold_p / "legacy_program_backup" / "OpenVTS-Live.exe")
    shutil.copy2(d_part / "runtime" / "app" / "launch_app.py", hold_p / "legacy_program_backup" / "runtime" / "app" / "launch_app.py")
    prog_manifest = {
        "schema": 3,
        "owner": "nakalive-legacy-upgrade",
        "legacy_dir": str(d_part),
        "files": [
            {"rel": "OpenVTS-Live.exe", "size": len(orig_exe_bytes), "sha256": _sha256(hold_p / "legacy_program_backup" / "OpenVTS-Live.exe")},
            {"rel": "runtime/app/launch_app.py", "size": len(orig_py_bytes), "sha256": _sha256(hold_p / "legacy_program_backup" / "runtime" / "app" / "launch_app.py")},
        ],
    }
    (hold_p / "program_backup_manifest.json").write_text(json.dumps(prog_manifest), encoding="utf-8")
    shutil.move(str(d_part / "data"), str(hold_p / "data"))
    # Partial uninstall: OpenVTS-Live.exe STILL exists, but launch_app.py was deleted!
    (d_part / "runtime" / "app" / "launch_app.py").unlink()
    mfiles = [
        {"rel": r, "group": "data", "size": (hold_p / r).stat().st_size, "sha256": before_p[r]}
        for r in rels_p if r.startswith("data/")
    ]
    (hold_p / "protected_assets_manifest.json").write_text(
        json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_p, "state": "restoring", "legacy_dir": str(d_part), "hold_dir": str(hold_p), "files": mfiles}),
        encoding="utf-8",
    )
    jp_p = old_parent / ".nakalive-preserve-journal.json"
    jp_p.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_p, "state": "restoring", "legacy_dir": str(d_part), "hold_dir": str(hold_p)}), encoding="utf-8")
    idx_p = tmp_path / "txn_s1_index.json"
    idx_p.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_p, "state": "restoring", "legacy_dir": str(d_part), "target_dir": str(t_cross), "hold_dir": str(hold_p), "journal_path": str(jp_p), "pid": 0, "uninst_pid": 0}), encoding="utf-8")

    # S9: Non-legacy UpgradeMerge MUST refuse to run while txn is pending!
    stage_s1 = tmp_path / "stage_s1"
    _make_stage(stage_s1)
    r_block = _run_ps(["-UpgradeMergeInstallRoot", str(t_cross), "-UpgradeMergeSourceRoot", str(stage_s1)], {"OPENVTS_TXN_INDEX_PATH": str(idx_p)})
    assert r_block.returncode == 1
    assert not (t_cross / "NakaLive.exe").exists()

    # Run Step 0 via product recovery entry with ONLY new target_dir (simulating cross-drive restart!)
    r_s1 = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_cross), "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(idx_p)})
    assert r_s1.returncode == 20, r_s1.stdout + "\n" + r_s1.stderr
    assert (d_part / "runtime" / "app" / "launch_app.py").read_bytes() == orig_py_bytes
    assert (d_part / "OpenVTS-Live.exe").read_bytes() == orig_exe_bytes
    assert _snapshot_hashes(d_part, [r for r in rels_p if r.startswith("data/")]) == {r: before_p[r] for r in rels_p if r.startswith("data/")}
    assert not hold_p.exists() and not idx_p.exists() and not jp_p.exists()

    # S3a: Late commit point (-DeferCommit -> finalizing -> crash before commit -> rollback!)
    d_def = tmp_path / "late_commit_rb"
    rels_d = _build_legacy_077_tree(d_def, csc, tmp_path)
    before_d = _snapshot_hashes(d_def, rels_d)
    exe_d_bytes = (d_def / "OpenVTS-Live.exe").read_bytes()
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
    u_def = _make_mock_uninst_exe(csc, tmp_path, del_cs, d_def / "uninst.exe")
    t_def = tmp_path / "target_def"
    idx_def = tmp_path / "txn_def.json"
    r_def = _run_ps(
        [
            "-UninstallLegacyOpenVtsDir", str(d_def),
            "-UninstallLegacyRegUninstallString", f'"{u_def}"',
            "-UninstallLegacyTargetInstallDir", str(t_def),
            "-UninstallLegacyStageDir", str(stage_s1),
            "-UninstallLegacyDeferCommit",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_def)},
    )
    assert r_def.returncode == 0, r_def.stdout + "\n" + r_def.stderr
    assert "LEGACY_UNINSTALL_FINALIZING" in r_def.stdout
    assert idx_def.is_file()
    ix_def = json.loads(idx_def.read_text(encoding="utf-8"))
    assert ix_def["state"] == "finalizing"
    # Simulate crash BEFORE commit -> next startup rolls back cleanly!
    r_rb = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_def), "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(idx_def)})
    assert r_rb.returncode == 20, r_rb.stdout + "\n" + r_rb.stderr
    assert (d_def / "OpenVTS-Live.exe").read_bytes() == exe_d_bytes
    assert _snapshot_hashes(d_def, rels_d) == before_d
    assert not idx_def.exists()

    # S3b: DeferCommit followed by CommitPending -> committed -> cleanup leaves NakaLive.exe intact!
    r_def2 = _run_ps(
        [
            "-UninstallLegacyOpenVtsDir", str(d_def),
            "-UninstallLegacyRegUninstallString", f'"{u_def}"',
            "-UninstallLegacyTargetInstallDir", str(t_def),
            "-UninstallLegacyStageDir", str(stage_s1),
            "-UninstallLegacyDeferCommit",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(idx_def)},
    )
    assert r_def2.returncode == 0, r_def2.stdout + "\n" + r_def2.stderr
    # Simulate NSIS writing uninst.exe BEFORE calling commit
    (t_def / "uninst.exe").write_bytes(b"new-uninst-exe")
    r_commit = _run_ps(["-UninstallLegacyCommitPending", "-UninstallLegacyTargetInstallDir", str(t_def)], {"OPENVTS_TXN_INDEX_PATH": str(idx_def)})
    assert r_commit.returncode == 0, r_commit.stdout + "\n" + r_commit.stderr
    assert "LEGACY_COMMIT_OK" in r_commit.stdout
    assert (t_def / "NakaLive.exe").read_bytes() == b"new-nakalive-exe"
    assert not idx_def.exists()

    # S4: REAL isolated HKCU registry keys WITH SPACES + path WITH SPACES + in-place truncation (no hardlink!)
    uid = uuid.uuid4().hex[:8]
    base_reg = f"Software\\NakaLiveSafetyTest_{uid}"
    uk_sub = f"{base_reg}\\Uninstall\\OpenVTS-Live"
    ak_sub = f"{base_reg}\\App Paths\\OpenVTS-Live.exe"
    sk_sub = f"{base_reg}\\Software\\OpenVTS-Live"
    spaced_dir = tmp_path / "My Old OpenVTS Live"
    rels_sp = _build_legacy_077_tree(spaced_dir, csc, tmp_path)
    before_sp = _snapshot_hashes(spaced_dir, rels_sp)
    big_py = spaced_dir / "runtime" / "python" / "big_lib.bin"
    big_py.parent.mkdir(parents=True, exist_ok=True)
    big_py_data = b"INDEPENDENT-COPY-DATA-" * 15000  # > 256 KiB
    big_py.write_bytes(big_py_data)
    trunc_cs = (
        "using System; using System.IO;\n"
        "class U { static int Main() {\n"
        "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
        "  string big = Path.Combine(dir, \"runtime\", \"python\", \"big_lib.bin\");\n"
        "  if (File.Exists(big)) File.WriteAllBytes(big, new byte[0]);\n"
        "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
        "  return 17;\n"
        "} }\n"
    )
    u_sp = _make_mock_uninst_exe(csc, tmp_path, trunc_cs, spaced_dir / "uninst.exe")
    # Write isolated HKCU test keys (NEVER touching real OpenVTS-Live keys!)
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, uk_sub) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "OpenVTS-Live 0.7.7")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(spaced_dir))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{u_sp}"')
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, ak_sub) as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, str(spaced_dir / "OpenVTS-Live.exe"))
            winreg.SetValueEx(k, "Path", 0, winreg.REG_SZ, str(spaced_dir))
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, sk_sub) as k:
            winreg.SetValueEx(k, "TestSentinel", 0, winreg.REG_SZ, "KEEP-ME")

        r_sp = _run_ps(
            [
                "-UninstallLegacyOpenVtsDir", str(spaced_dir),
                "-UninstallLegacyRegUninstallString", f'"{u_sp}"',
                "-UninstallLegacyRegKey", f"HKCU:\\{uk_sub}",
                "-UninstallLegacyAppPathsRegKey", f"HKCU:\\{ak_sub}",
                "-UninstallLegacySoftwareRegKey", f"HKCU:\\{sk_sub}",
                "-UninstallLegacySkipProcessKill",
            ],
            {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_spaced.json")},
        )
        assert r_sp.returncode == 14, r_sp.stdout + "\n" + r_sp.stderr
        assert big_py.read_bytes() == big_py_data  # independent copy survived in-place truncation!
        assert _snapshot_hashes(spaced_dir, rels_sp) == before_sp
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, ak_sub) as k:
            assert winreg.QueryValueEx(k, "Path")[0] == str(spaced_dir)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sk_sub) as k:
            assert winreg.QueryValueEx(k, "TestSentinel")[0] == "KEEP-ME"
    finally:
        for sub in (uk_sub, ak_sub, sk_sub, f"{base_reg}\\Uninstall", f"{base_reg}\\App Paths", f"{base_reg}\\Software", base_reg):
            with contextlib.suppress(OSError):
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)

    # S5: Corrupt / forged persistent state guards -> ALL MUST abort with exit 18!
    corrupt_idx = tmp_path / "txn_corrupt.json"
    corrupt_idx.write_text("{not-valid-json", encoding="utf-8")
    r_ci = _run_ps(["-UninstallLegacyRecoverOnly"], {"OPENVTS_TXN_INDEX_PATH": str(corrupt_idx)})
    assert r_ci.returncode == 18

    bare_parent = tmp_path / "bare_scan"
    bare_hold = bare_parent / ".nakalive-preserve-112233445566"
    bare_hold.mkdir(parents=True)
    r_bare = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(bare_parent / "NakaLive")], {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_none_1.json")})
    assert r_bare.returncode == 18

    # Manifest completed vs journal restoring WITHOUT index -> STOP exit 18!
    mm_parent = tmp_path / "mismatch_scan"
    mm_leg = mm_parent / "OpenVTS-Live"
    mm_leg.mkdir(parents=True)
    mm_tx = "aabbccddeeff00112233445566778899"
    mm_hold = mm_parent / f".nakalive-preserve-{mm_tx[:12]}"
    mm_hold.mkdir(parents=True)
    (mm_hold / "protected_assets_manifest.json").write_text(
        json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": mm_tx, "state": "completed", "legacy_dir": str(mm_leg), "hold_dir": str(mm_hold), "files": []}),
        encoding="utf-8",
    )
    (mm_parent / ".nakalive-preserve-journal.json").write_text(
        json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": mm_tx, "state": "restoring", "legacy_dir": str(mm_leg), "hold_dir": str(mm_hold)}),
        encoding="utf-8",
    )
    r_mm = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(mm_parent / "NakaLive")], {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_none_2.json")})
    assert r_mm.returncode == 18

    # Forged hold_dir outside parent(legacy_dir) -> STOP exit 18!
    evil_hold = tmp_path / "evil_other" / ".nakalive-preserve-998877665544"
    evil_hold.mkdir(parents=True)
    (evil_hold / "protected_assets_manifest.json").write_text(
        json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": "998877665544", "state": "uninstalling", "legacy_dir": str(mm_leg), "hold_dir": str(evil_hold), "files": []}),
        encoding="utf-8",
    )
    forged_idx = tmp_path / "txn_forged.json"
    forged_idx.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": "998877665544", "state": "uninstalling", "legacy_dir": str(mm_leg), "hold_dir": str(evil_hold), "pid": 0, "uninst_pid": 0}), encoding="utf-8")
    r_fg = _run_ps(["-UninstallLegacyRecoverOnly"], {"OPENVTS_TXN_INDEX_PATH": str(forged_idx)})
    assert r_fg.returncode == 18

    # S6: Live pending transaction PID -> refuse re-entry exit 18 without killing child!
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        busy_idx = tmp_path / "txn_busy.json"
        busy_idx.write_text(
            json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": "111122223333", "state": "uninstalling", "legacy_dir": str(mm_leg), "hold_dir": str(mm_hold), "pid": sleeper.pid, "uninst_pid": 0}),
            encoding="utf-8",
        )
        r_busy = _run_ps(["-UninstallLegacyRecoverOnly"], {"OPENVTS_TXN_INDEX_PATH": str(busy_idx)})
        assert r_busy.returncode == 18
        assert "并发重入" in r_busy.stdout
        assert sleeper.poll() is None
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


@pytest.mark.skipif(os.name != "nt", reason="Windows safety-fix-3 & v0.7.7 identity tests")
def test_safety_fix_3_idempotent_cleanup_handoff_target_rollback_and_v077_manifest(
    tmp_path: Path,
) -> None:
    import uuid
    import winreg

    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    def _run_ps(args: list[str], env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.update(env_extra)
        return subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(STORAGE_PS1), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _run_ps_cmd(cmd: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [
                ps_exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                _encode_powershell_command(cmd),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _make_stage(stage_dir: Path) -> None:
        (stage_dir / "runtime" / "app").mkdir(parents=True, exist_ok=True)
        (stage_dir / "skills").mkdir(parents=True, exist_ok=True)
        (stage_dir / "NakaLive.exe").write_bytes(b"new-nakalive-exe-v078")
        shutil.copy2(STORAGE_PS1, stage_dir / "runtime" / "app" / "storage_common.ps1")
        (stage_dir / "runtime" / "app" / "release_manifest.json").write_text(
            json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
        )

    def _make_uninst_del_cs() -> str:
        return (
            "using System; using System.IO; using Microsoft.Win32;\n"
            "class U { static int Main() {\n"
            "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
            "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
            "  foreach (string s in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
            "    string p = Path.Combine(dir, s);\n"
            "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
            "  }\n"
            "  string uk = Environment.GetEnvironmentVariable(\"OPENVTS_LEGACY_UNINST_KEY\");\n"
            "  if (!string.IsNullOrEmpty(uk) && uk.Contains(\"NakaLiveSafetyTest3_\")) {\n"
            "    string sub = uk.Replace(\"HKCU:\\\\\", \"\").Replace(\"HKCU\\\\\", \"\");\n"
            "    Registry.CurrentUser.DeleteSubKeyTree(sub, false);\n"
            "  }\n"
            "  return 0;\n"
            "} }\n"
        )

    # T1: Idempotent terminal cleanup when hold_dir is ALREADY deleted (committed & rolled_back)!
    t1_parent = tmp_path / "t1_terminal"
    t1_leg = t1_parent / "OpenVTS-Live"
    t1_leg.mkdir(parents=True)
    sentinel = t1_leg / "keep.txt"
    sentinel.write_text("KEEP-ME", encoding="utf-8")
    for state in ("committed", "rolled_back"):
        tx = f"00112233445566778899aabbccdd{0 if state == 'committed' else 1:04x}"
        missing_hold = t1_parent / f".nakalive-preserve-{tx[:12]}"
        jp = t1_parent / ".nakalive-preserve-journal.json"
        idx = tmp_path / f"txn_t1_{state}.json"
        summary = {
            "schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx, "state": state,
            "legacy_dir": str(t1_leg), "target_dir": str(t1_parent / "NakaLive"),
            "hold_dir": str(missing_hold), "journal_path": str(jp), "pid": 0, "uninst_pid": 0,
        }
        jp.write_text(json.dumps(summary), encoding="utf-8")
        idx.write_text(json.dumps(summary), encoding="utf-8")
        r = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(idx)})
        assert r.returncode == 0, f"{state}: {r.stdout}\n{r.stderr}"
        assert "LEGACY_RECOVER_CLEANED" in r.stdout
        assert not jp.exists() and not idx.exists()
        assert sentinel.read_text(encoding="utf-8") == "KEEP-ME"

    # T1 negative: committed index + missing hold_dir + journal with DIFFERENT tx_id -> STOP exit 18!
    tx_a = "aaaa1111222233334444555566667777"
    tx_b = "bbbb1111222233334444555566667777"
    jp_mismatch = t1_parent / ".nakalive-preserve-journal.json"
    idx_mismatch = tmp_path / "txn_t1_mismatch.json"
    jp_mismatch.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_b, "state": "committed", "legacy_dir": str(t1_leg), "hold_dir": str(t1_parent / f".nakalive-preserve-{tx_b[:12]}")}), encoding="utf-8")
    idx_mismatch.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_a, "state": "committed", "legacy_dir": str(t1_leg), "hold_dir": str(t1_parent / f".nakalive-preserve-{tx_a[:12]}"), "journal_path": str(jp_mismatch), "pid": 0, "uninst_pid": 0}), encoding="utf-8")
    r_mm = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(idx_mismatch)})
    assert r_mm.returncode == 18 and jp_mismatch.exists()

    # T1 negative: uncommitted index + missing hold_dir -> STOP exit 18 with actionable RecoverDir hint!
    jp_mismatch.unlink()
    idx_lost = tmp_path / "txn_t1_lost_hold.json"
    idx_lost.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_a, "state": "uninstalling", "legacy_dir": str(t1_leg), "hold_dir": str(t1_parent / f".nakalive-preserve-{tx_a[:12]}"), "pid": 0, "uninst_pid": 0}), encoding="utf-8")
    r_lost = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(idx_lost)})
    assert r_lost.returncode == 18 and "-UninstallLegacyRecoverDir" in r_lost.stdout

    # T1 idempotent repeat commit when already committed (hold_dir gone, pointers left behind)
    idx_rep = tmp_path / "txn_t1_rep_commit.json"
    jp_rep = t1_parent / ".nakalive-preserve-journal.json"
    rep_sum = {"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": tx_a, "state": "committed", "legacy_dir": str(t1_leg), "hold_dir": str(t1_parent / f".nakalive-preserve-{tx_a[:12]}"), "journal_path": str(jp_rep), "pid": 0, "uninst_pid": 0}
    jp_rep.write_text(json.dumps(rep_sum), encoding="utf-8")
    idx_rep.write_text(json.dumps(rep_sum), encoding="utf-8")
    r_rep = _run_ps(["-UninstallLegacyCommitPending"], {"OPENVTS_TXN_INDEX_PATH": str(idx_rep)})
    assert r_rep.returncode == 0 and not jp_rep.exists() and not idx_rep.exists()

    # T2 + T3: Handoff required BEFORE commit + FULL target rollback (diff-dir AND same-dir!)
    stage_t3 = tmp_path / "stage_t3"
    _make_stage(stage_t3)
    uid = uuid.uuid4().hex[:8]
    base_reg = f"Software\\NakaLiveSafetyTest3_{uid}"
    old_uk = f"{base_reg}\\Uninstall\\OpenVTS-Live"
    old_ak = f"{base_reg}\\App Paths\\OpenVTS-Live.exe"
    old_sk = f"{base_reg}\\Software\\OpenVTS-Live"
    new_uk = f"{base_reg}\\Uninstall\\NakaLive"
    new_ak = f"{base_reg}\\App Paths\\NakaLive.exe"
    desk_dir = tmp_path / "desk_t3"
    prog_dir = tmp_path / "prog_t3"
    desk_dir.mkdir()
    prog_dir.mkdir()
    old_desk_lnk = desk_dir / "OpenVTS-Live.lnk"
    old_sm_dir = prog_dir / "OpenVTS-Live"
    old_sm_dir.mkdir()
    old_sm_lnk = old_sm_dir / "OpenVTS-Live.lnk"

    def _mk_lnk_t3(lnk_path: Path, target_exe: Path, lnk_args: str = "") -> None:
        lr = _create_windows_shortcut(ps_exe, lnk_path, target_exe, lnk_args)
        assert lr.returncode == 0, lr.stdout + "\n" + lr.stderr

    def _delete_test_reg_tree() -> None:
        for sub in (old_uk, old_ak, old_sk, new_uk, new_ak, f"{base_reg}\\Uninstall", f"{base_reg}\\App Paths", f"{base_reg}\\Software", base_reg):
            with contextlib.suppress(OSError):
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)

    base_env_t3 = {
        "OPENVTS_LEGACY_UNINST_KEY": f"HKCU:\\{old_uk}",
        "OPENVTS_LEGACY_APP_PATHS_KEY": f"HKCU:\\{old_ak}",
        "OPENVTS_LEGACY_SOFTWARE_KEY": f"HKCU:\\{old_sk}",
        "OPENVTS_NAKA_UNINST_KEY": f"HKCU:\\{new_uk}",
        "OPENVTS_NAKA_APP_PATHS_KEY": f"HKCU:\\{new_ak}",
        "OPENVTS_DESKTOP_DIR": str(desk_dir),
        "OPENVTS_PROGRAMS_DIR": str(prog_dir),
    }

    # T3a: Diff-dir upgrade -> partial NSIS writes -> handoff missing blocks commit -> recovery rolls back ALL!
    d_diff = tmp_path / "t3_diff_old"
    t_diff = tmp_path / "t3_diff_new"
    t_diff.mkdir()
    keep_in_target = t_diff / "user_existing_note.txt"
    keep_in_target.write_text("UNRELATED-KEEP", encoding="utf-8")
    rels_df = _build_legacy_077_tree(d_diff, csc, tmp_path)
    before_df = _snapshot_hashes(d_diff, rels_df)
    exe_df_bytes = (d_diff / "OpenVTS-Live.exe").read_bytes()
    _mk_lnk_t3(old_desk_lnk, d_diff / "OpenVTS-Live.exe")
    _mk_lnk_t3(old_sm_lnk, d_diff / "OpenVTS-Live.exe")
    old_desk_bytes = old_desk_lnk.read_bytes()
    old_sm_bytes = old_sm_lnk.read_bytes()
    u_df = _make_mock_uninst_exe(csc, tmp_path, _make_uninst_del_cs(), d_diff / "uninst.exe")
    uninst_df_bytes = u_df.read_bytes()
    idx_df = tmp_path / "txn_t3_diff.json"

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "OpenVTS-Live 0.7.7")
            winreg.SetValueEx(k, "Publisher", 0, winreg.REG_SZ, "OpenVTS-Live Contributors")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(d_diff))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{u_df}"')
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_ak) as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, str(d_diff / "OpenVTS-Live.exe"))
            winreg.SetValueEx(k, "Path", 0, winreg.REG_SZ, str(d_diff))

        env_df = dict(base_env_t3, OPENVTS_TXN_INDEX_PATH=str(idx_df))
        r_df = _run_ps(
            [
                "-UninstallLegacyOpenVtsDir", str(d_diff),
                "-UninstallLegacyRegUninstallString", f'"{u_df}"',
                "-UninstallLegacyTargetInstallDir", str(t_diff),
                "-UninstallLegacyStageDir", str(stage_t3),
                "-UninstallLegacyDeferCommit",
                "-UninstallLegacyBackupShortcuts",
                "-UninstallLegacySkipProcessKill",
            ],
            env_df,
        )
        assert r_df.returncode == 0, r_df.stdout + "\n" + r_df.stderr
        assert (t_diff / "NakaLive.exe").is_file()

        # Simulate NSIS partial writes: delete legacy lnk, write REAL COM NakaLive shortcuts, uninst.exe, HKCU keys
        def _mk_lnk(lnk_path: Path, target_exe: Path, lnk_args: str = "") -> None:
            lr = _create_windows_shortcut(ps_exe, lnk_path, target_exe, lnk_args)
            assert lr.returncode == 0, lr.stdout + "\n" + lr.stderr

        old_desk_lnk.unlink()
        old_sm_lnk.unlink()
        _make_mock_uninst_exe(csc, tmp_path, "class N { static int Main() { return 0; } }", t_diff / "uninst.exe", product_name="NakaLive", company_name="NakaLive Contributors")
        new_sm_dir = prog_dir / "NakaLive"
        new_sm_dir.mkdir()
        _mk_lnk(desk_dir / "NakaLive.lnk", t_diff / "NakaLive.exe")
        _mk_lnk(new_sm_dir / "NakaLive.lnk", t_diff / "NakaLive.exe")
        _mk_lnk(new_sm_dir / "NakaLive 更新与环境管理.lnk", t_diff / "NakaLive.exe", "--manage")
        _mk_lnk(new_sm_dir / "卸载 NakaLive.lnk", t_diff / "uninst.exe")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, new_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "NakaLive 0.7.8")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(t_diff))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{t_diff / "uninst.exe"}"')
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, new_ak) as k:
            winreg.SetValueEx(k, "Path", 0, winreg.REG_SZ, str(t_diff))

        # T2: Missing handoff MUST block CommitPending with -UninstallLegacyRequireHandoff!
        r_no_hf = _run_ps(["-UninstallLegacyCommitPending", "-UninstallLegacyRequireHandoff", "-UninstallLegacyTargetInstallDir", str(t_diff)], env_df)
        assert r_no_hf.returncode == 18 and idx_df.exists()

        # Write handoff & legacy_software reg key, THEN simulate crash before commit -> Step 0 rolls back ALL!
        hf_ini = t_diff / "data" / "runtime" / "installer_handoff.ini"
        hf_ini.parent.mkdir(parents=True, exist_ok=True)
        hf_ini.write_text(f"[handoff]\nprevious_install_dir={d_diff}\nprevious_data_dir={d_diff / 'data'}\npreserved_data_dir={d_diff / 'data'}\n", encoding="utf-8")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_sk) as k:
            winreg.SetValueEx(k, "PreservedDataDir", 0, winreg.REG_SZ, str(d_diff / "data"))
            winreg.SetValueEx(k, "PreviousInstallDir", 0, winreg.REG_SZ, str(d_diff))

        r_rb_df = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_diff)], env_df)
        assert r_rb_df.returncode == 20, r_rb_df.stdout + "\n" + r_rb_df.stderr
        assert (d_diff / "OpenVTS-Live.exe").read_bytes() == exe_df_bytes
        assert (d_diff / "uninst.exe").read_bytes() == uninst_df_bytes
        assert _snapshot_hashes(d_diff, rels_df) == before_df
        # Target additions MUST be undone; unrelated user file MUST remain!
        assert not (t_diff / "NakaLive.exe").exists()
        assert not (t_diff / "uninst.exe").exists()
        assert not hf_ini.exists()
        assert keep_in_target.read_text(encoding="utf-8") == "UNRELATED-KEEP"
        # Shortcuts: NakaLive removed, OpenVTS-Live restored!
        assert not (desk_dir / "NakaLive.lnk").exists()
        assert not new_sm_dir.exists()
        assert old_desk_lnk.read_bytes() == old_desk_bytes
        assert old_sm_lnk.read_bytes() == old_sm_bytes
        # Registry: NakaLive keys & newly created Software\OpenVTS-Live removed, legacy keys restored!
        for absent in (new_uk, new_ak, old_sk):
            with pytest.raises(FileNotFoundError):
                winreg.OpenKey(winreg.HKEY_CURRENT_USER, absent)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_uk) as k:
            assert winreg.QueryValueEx(k, "InstallLocation")[0] == str(d_diff)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_ak) as k:
            assert winreg.QueryValueEx(k, "Path")[0] == str(d_diff)

        # T3b: Same-dir upgrade -> partial NSIS writes overwrite uninst.exe & add NakaLive.exe -> rollback!
        _delete_test_reg_tree()
        d_same = tmp_path / "t3_same_dir"
        rels_sm = _build_legacy_077_tree(d_same, csc, tmp_path)
        before_sm = _snapshot_hashes(d_same, rels_sm)
        exe_sm_bytes = (d_same / "OpenVTS-Live.exe").read_bytes()
        u_sm = _make_mock_uninst_exe(csc, tmp_path, _make_uninst_del_cs(), d_same / "uninst.exe")
        uninst_sm_bytes = u_sm.read_bytes()
        idx_sm = tmp_path / "txn_t3_same.json"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "OpenVTS-Live 0.7.7")
            winreg.SetValueEx(k, "Publisher", 0, winreg.REG_SZ, "OpenVTS-Live Contributors")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(d_same))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{u_sm}"')
        _mk_lnk_t3(old_desk_lnk, d_same / "OpenVTS-Live.exe")
        _mk_lnk_t3(old_sm_lnk, d_same / "OpenVTS-Live.exe")
        env_sm = dict(base_env_t3, OPENVTS_TXN_INDEX_PATH=str(idx_sm))
        r_sm = _run_ps(
            [
                "-UninstallLegacyOpenVtsDir", str(d_same),
                "-UninstallLegacyRegUninstallString", f'"{u_sm}"',
                "-UninstallLegacyTargetInstallDir", str(d_same),
                "-UninstallLegacyStageDir", str(stage_t3),
                "-UninstallLegacyDeferCommit",
                "-UninstallLegacyBackupShortcuts",
                "-UninstallLegacySkipProcessKill",
            ],
            env_sm,
        )
        assert r_sm.returncode == 0, r_sm.stdout + "\n" + r_sm.stderr
        assert (d_same / "NakaLive.exe").is_file()
        # Overwrite uninst.exe with NakaLive's uninstaller + real COM shortcut + create NakaLive Uninstall reg key
        _make_mock_uninst_exe(csc, tmp_path, "class N { static int Main() { return 0; } }", d_same / "uninst.exe", product_name="NakaLive", company_name="NakaLive Contributors")
        _mk_lnk(desk_dir / "NakaLive.lnk", d_same / "NakaLive.exe")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, new_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "NakaLive 0.7.8")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(d_same))
        r_rb_sm = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(d_same)], env_sm)
        assert r_rb_sm.returncode == 20, r_rb_sm.stdout + "\n" + r_rb_sm.stderr
        assert not (d_same / "NakaLive.exe").exists()  # NO dual exe!
        assert (d_same / "OpenVTS-Live.exe").read_bytes() == exe_sm_bytes
        assert (d_same / "uninst.exe").read_bytes() == uninst_sm_bytes  # original OpenVTS-Live uninst restored!
        assert _snapshot_hashes(d_same, rels_sm) == before_sm
        assert not (desk_dir / "NakaLive.lnk").exists()
        with pytest.raises(FileNotFoundError):
            winreg.OpenKey(winreg.HKEY_CURRENT_USER, new_uk)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_uk) as k:
            assert winreg.QueryValueEx(k, "InstallLocation")[0] == str(d_same)

        # T5: Lost index + cross-drive non-default legacy dir via explicit RecoverDir & HKCU hint
        _delete_test_reg_tree()
        nd_parent = tmp_path / "nondefault_drive_mock"
        nd_leg = nd_parent / "CustomLegacy"
        nd_leg.mkdir(parents=True)
        (nd_leg / "data").mkdir()
        (nd_leg / "data" / "w.safetensors").write_bytes(b"WEIGHT-X")
        w_sha = _sha256(nd_leg / "data" / "w.safetensors")
        nd_tx = "cafebabe00112233445566778899aabb"
        nd_hold = nd_parent / f".nakalive-preserve-{nd_tx[:12]}"
        (nd_hold / "data").mkdir(parents=True)
        shutil.move(str(nd_leg / "data" / "w.safetensors"), str(nd_hold / "data" / "w.safetensors"))
        (nd_hold / "protected_assets_manifest.json").write_text(
            json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": nd_tx, "state": "uninstalling", "legacy_dir": str(nd_leg), "hold_dir": str(nd_hold), "files": [{"rel": "data/w.safetensors", "group": "data", "size": 8, "sha256": w_sha}]}),
            encoding="utf-8",
        )
        # No index, no journal — only explicit RecoverDir finds it safely!
        r_nd_bad = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyRecoverDir", "C:\\", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_missing_nd.json")})
        assert r_nd_bad.returncode == 18
        r_nd_ok = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyRecoverDir", str(nd_leg), "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_missing_nd.json")})
        assert r_nd_ok.returncode == 20, r_nd_ok.stdout + "\n" + r_nd_ok.stderr
        assert _sha256(nd_leg / "data" / "w.safetensors") == w_sha

        # T5b: No index + HKCU PreviousInstallDir hint finds it safely without disk scan!
        (nd_hold / "data").mkdir(parents=True, exist_ok=True)
        shutil.move(str(nd_leg / "data" / "w.safetensors"), str(nd_hold / "data" / "w.safetensors"))
        (nd_hold / "protected_assets_manifest.json").write_text(
            json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": nd_tx, "state": "uninstalling", "legacy_dir": str(nd_leg), "hold_dir": str(nd_hold), "files": [{"rel": "data/w.safetensors", "group": "data", "size": 8, "sha256": w_sha}]}),
            encoding="utf-8",
        )
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_sk) as k:
            winreg.SetValueEx(k, "PreviousInstallDir", 0, winreg.REG_SZ, str(nd_leg))
        r_nd_hint = _run_ps(["-UninstallLegacyRecoverOnly"], dict(base_env_t3, OPENVTS_TXN_INDEX_PATH=str(tmp_path / "txn_missing_nd2.json")))
        assert r_nd_hint.returncode == 20, r_nd_hint.stdout + "\n" + r_nd_hint.stderr
        assert _sha256(nd_leg / "data" / "w.safetensors") == w_sha
    finally:
        _delete_test_reg_tree()

    # T4: Recovery target reused by a DIFFERENT program -> MUST STOP exit 18 without overwriting!
    t4_parent = tmp_path / "t4_reused_target"
    t4_leg = t4_parent / "OpenVTS-Live"
    t4_leg.mkdir(parents=True)
    foreign_exe = t4_leg / "OpenVTS-Live.exe"
    foreign_exe.write_bytes(b"ANOTHER-PROGRAM-EXE")
    t4_tx = "fedcba9876543210fedcba9876543210"
    t4_hold = t4_parent / f".nakalive-preserve-{t4_tx[:12]}"
    (t4_hold / "legacy_program_backup").mkdir(parents=True)
    (t4_hold / "legacy_program_backup" / "OpenVTS-Live.exe").write_bytes(b"OLD-REAL-OVTS-EXE")
    (t4_hold / "protected_assets_manifest.json").write_text(
        json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": t4_tx, "state": "uninstalling", "legacy_dir": str(t4_leg), "hold_dir": str(t4_hold), "files": []}),
        encoding="utf-8",
    )
    t4_idx = tmp_path / "txn_t4.json"
    t4_idx.write_text(json.dumps({"schema": 3, "owner": "nakalive-legacy-upgrade", "tx_id": t4_tx, "state": "uninstalling", "legacy_dir": str(t4_leg), "hold_dir": str(t4_hold), "pid": 0, "uninst_pid": 0}), encoding="utf-8")
    r_t4 = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(t4_idx)})
    assert r_t4.returncode == 18 and foreign_exe.read_bytes() == b"ANOTHER-PROGRAM-EXE" and t4_hold.exists()

    # T4b: Foreign non-empty runtime/app/launch_app.py during crash recovery -> STOP exit 18!
    foreign_exe.unlink()
    foreign_py = t4_leg / "runtime" / "app" / "launch_app.py"
    foreign_py.parent.mkdir(parents=True)
    foreign_py.write_bytes(b"# DIFFERENT APP CODE\n")
    (t4_hold / "legacy_program_backup" / "runtime" / "app").mkdir(parents=True)
    (t4_hold / "legacy_program_backup" / "runtime" / "app" / "launch_app.py").write_bytes(b"# OLD OVTS CODE\n")
    r_t4b = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacySkipRegistryCheck"], {"OPENVTS_TXN_INDEX_PATH": str(t4_idx)})
    assert r_t4b.returncode == 18 and foreign_py.read_bytes() == b"# DIFFERENT APP CODE\n" and t4_hold.exists()

    # T6: Real official v0.7.7 26-item release_files.json + strict PE identity negatives!
    v077_ext = ROOT / "build" / "_tmp_firstinstall_1" / "upgrade077" / "extracted_v077_lite" / "$_59_"
    v077_rf = v077_ext / "runtime" / "app" / "release_files.json"
    if v077_rf.is_file():
        ps_check = (
            f". '{STORAGE_PS1}'; "
            f"$strict = Read-OpenVtsReleaseFileManifest -Path '{v077_rf}'; "
            f"$legacy = Read-OpenVtsReleaseFileManifest -Path '{v077_rf}' -AllowLegacyEntryExe; "
            "$relStrict = Test-OpenVtsManifestRelativePath -Rel 'OpenVTS-Live.exe'; "
            "$relLegacy = Test-OpenVtsManifestRelativePath -Rel 'OpenVTS-Live.exe' -AllowLegacyEntryExe; "
            "[ordered]@{ strict_null = ($null -eq $strict); legacy_count = $(if ($null -ne $legacy) { $legacy.Count } else { 0 }); "
            "has_ovts_exe = $(if ($null -ne $legacy) { $legacy.ContainsKey('openvts-live.exe') } else { $false }); "
            "rel_strict = $relStrict; rel_legacy = $relLegacy } | ConvertTo-Json -Compress"
        )
        r_m = _run_ps_cmd(ps_check)
        assert r_m.returncode == 0, r_m.stdout + "\n" + r_m.stderr
        md = json.loads(r_m.stdout.strip().splitlines()[-1])
        assert md["strict_null"] is True  # New-package read MUST still reject OpenVTS-Live.exe!
        assert md["rel_strict"] == ""
        assert md["legacy_count"] == 26  # Real 26-item v0.7.7 manifest loaded!
        assert md["has_ovts_exe"] is True
        assert md["rel_legacy"] == "OpenVTS-Live.exe"

        # Copy real v0.7.7 manifest into isolated temp dir + modified official file + unknown + weight
        v_dir = tmp_path / "real_v077_manifest_check"
        shutil.copytree(v077_ext, v_dir)
        # Modify an official file, add unknown file + weight
        (v_dir / "runtime" / "app" / "launch_app.py").write_bytes(b"# USER EDITED OFFICIAL FILE\n")
        (v_dir / "runtime" / "checkpoints" / "extra.safetensors").parent.mkdir(parents=True, exist_ok=True)
        (v_dir / "runtime" / "checkpoints" / "extra.safetensors").write_bytes(b"USER-WEIGHT")
        (v_dir / "skills" / "my_skill.md").write_text("# mine\n", encoding="utf-8")
        ps_prot = (
            f". '{STORAGE_PS1}'; "
            f"$items = @(Get-NakaLiveProtectedAssetFiles -LegacyDir '{v_dir}'); "
            "$rels = @($items | ForEach-Object { $_.rel }); "
            "$rels | ConvertTo-Json -Compress"
        )
        r_pr = _run_ps_cmd(ps_prot)
        assert r_pr.returncode == 0, r_pr.stdout + "\n" + r_pr.stderr
        prot_list = json.loads(r_pr.stdout.strip().splitlines()[-1])
        assert "runtime/app/launch_app.py" in prot_list  # modified official protected!
        assert "runtime/checkpoints/extra.safetensors" in prot_list  # weight protected!
        assert "skills/my_skill.md" in prot_list  # unlisted file protected!
        assert "OpenVTS-Live.exe" not in prot_list  # unmodified official excluded!
        assert "runtime/app/pyproject.toml" not in prot_list  # unmodified official excluded!

        # Corrupt manifest -> MUST fall back to FULL protection!
        (v_dir / "runtime" / "app" / "release_files.json").write_text("{corrupt", encoding="utf-8")
        r_pr2 = _run_ps_cmd(ps_prot)
        assert r_pr2.returncode == 0
        prot_full = json.loads(r_pr2.stdout.strip().splitlines()[-1])
        assert "runtime/app/pyproject.toml" in prot_full

    # T6b: PE negative checks (wrong CompanyName, OpenVTS-LiveOther, leftover launch_app.py + fake exe)
    bad_comp = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", tmp_path / "bad_comp_uninst.exe", product_name="OpenVTS-Live 安装程序", company_name="Evil Corp")
    bad_pref = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", tmp_path / "bad_pref_uninst.exe", product_name="OpenVTS-LiveOther", company_name="OpenVTS-Live Contributors")
    reused = tmp_path / "reused_with_launch"
    (reused / "runtime" / "app").mkdir(parents=True)
    (reused / "skills" / "openvts-live").mkdir(parents=True)
    (reused / "runtime" / "app" / "launch_app.py").write_text("# orphan\n", encoding="utf-8")
    (reused / "skills" / "openvts-live" / "SKILL.md").write_text("# orphan\n", encoding="utf-8")
    (reused / "OpenVTS-Live.exe").write_bytes(b"NOT-OPENVTS")
    ps_id = (
        f". '{STORAGE_PS1}'; "
        f"$r1 = Test-NakaLiveUninstallerIdentity -UninstExe '{bad_comp}' -DirFull '{tmp_path}'; "
        f"$r2 = Test-NakaLiveUninstallerIdentity -UninstExe '{bad_pref}' -DirFull '{tmp_path}'; "
        f"$fp = Test-NakaLiveDirFingerprint -DirFull '{reused}'; "
        "[ordered]@{ bad_comp_ok = $r1.ok; bad_pref_ok = $r2.ok; reused_fp = $fp } | ConvertTo-Json -Compress"
    )
    r_id = _run_ps_cmd(ps_id)
    assert r_id.returncode == 0, r_id.stdout + "\n" + r_id.stderr
    idd = json.loads(r_id.stdout.strip().splitlines()[-1])
    assert idd["bad_comp_ok"] is False
    assert idd["bad_pref_ok"] is False
    assert idd["reused_fp"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows safety-fix-4 regression tests")
def test_safety_fix_4_handoff_isolation_target_uninst_and_value_level_rollback(
    tmp_path: Path,
) -> None:
    import uuid
    import winreg

    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    def _run_ps(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(STORAGE_PS1), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _run_ps_cmd(cmd: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [
                ps_exe,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                _encode_powershell_command(cmd),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _mk_lnk(lnk_path: Path, target_exe: Path, lnk_args: str = "") -> None:
        r = _create_windows_shortcut(ps_exe, lnk_path, target_exe, lnk_args)
        assert r.returncode == 0, r.stdout + "\n" + r.stderr

    # 1. Dead uninst.exe manifest branch removed AND manifest still strictly rejects uninst.exe
    ps_src = STORAGE_PS1.read_text(encoding="utf-8")
    fn_start = ps_src.index("function Test-NakaLiveUninstallerIdentity")
    fn_end = ps_src.index("function Test-NakaLiveTargetUninstallerSafe")
    assert "ContainsKey('uninst.exe')" not in ps_src[fn_start:fn_end]
    r_man = _run_ps_cmd(
        f". '{STORAGE_PS1}'; "
        "[ordered]@{ "
        "u_strict = (Test-OpenVtsManifestRelativePath -Rel 'uninst.exe'); "
        "u_legacy = (Test-OpenVtsManifestRelativePath -Rel 'uninst.exe' -AllowLegacyEntryExe) "
        "} | ConvertTo-Json -Compress"
    )
    assert r_man.returncode == 0
    md = json.loads(r_man.stdout.strip().splitlines()[-1])
    assert md["u_strict"] == "" and md["u_legacy"] == ""

    # 2. Target uninst.exe preflight: reject foreign / blank / cross-dir OpenVTS-Live; allow NakaLive & same-dir OpenVTS-Live
    t_empty = tmp_path / "t_empty"
    t_empty.mkdir()
    assert _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_empty)]).returncode == 0

    t_foreign = tmp_path / "t_foreign"
    t_foreign.mkdir()
    foreign_uninst = _make_mock_uninst_exe(
        csc, tmp_path, "class F { static int Main() { return 0; } }", t_foreign / "uninst.exe",
        product_name="ThirdPartyCoolApp", company_name="ThirdParty Inc",
    )
    foreign_uninst_bytes = foreign_uninst.read_bytes()
    r_for = _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_foreign)])
    assert r_for.returncode == 11 and "TARGET_UNINST_ABORT" in r_for.stdout

    t_blank = tmp_path / "t_blank"
    t_blank.mkdir()
    _make_mock_uninst_exe(csc, tmp_path, "class B { static int Main() { return 0; } }", t_blank / "uninst.exe", with_version_attr=False)
    assert _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_blank)]).returncode == 11

    t_naka = tmp_path / "t_naka"
    t_naka.mkdir()
    _make_mock_uninst_exe(
        csc, tmp_path, "class N { static int Main() { return 0; } }", t_naka / "uninst.exe",
        product_name="NakaLive 安装程序", company_name="NakaLive Contributors",
    )
    assert _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_naka)]).returncode == 0

    t_ovts_other = tmp_path / "t_ovts_other"
    t_ovts_other.mkdir()
    _make_mock_uninst_exe(
        csc, tmp_path, "class O { static int Main() { return 0; } }", t_ovts_other / "uninst.exe",
        product_name="OpenVTS-Live 安装程序", company_name="OpenVTS-Live Contributors",
    )
    # Cross-dir OpenVTS-Live uninst.exe MUST be rejected; same-dir MUST be allowed!
    assert _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_ovts_other), "-UninstallLegacyOpenVtsDir", str(t_empty)]).returncode == 11
    assert _run_ps(["-UninstallLegacyVerifyTargetUninstallerOnly", "-UninstallLegacyTargetInstallDir", str(t_ovts_other), "-UninstallLegacyOpenVtsDir", str(t_ovts_other)]).returncode == 0

    # End-to-end: legacy upgrade targeting dir with foreign uninst.exe MUST abort exit 11 BEFORE touching legacy!
    leg_safe = tmp_path / "leg_untouched"
    rels_ls = _build_legacy_077_tree(leg_safe, csc, tmp_path)
    before_ls = _snapshot_hashes(leg_safe, rels_ls)
    u_ls = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", leg_safe / "uninst.exe")
    r_leg_for = _run_ps(
        [
            "-UninstallLegacyOpenVtsDir", str(leg_safe),
            "-UninstallLegacyRegUninstallString", f'"{u_ls}"',
            "-UninstallLegacyTargetInstallDir", str(t_foreign),
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        {"OPENVTS_TXN_INDEX_PATH": str(tmp_path / "txn_leg_for.json")},
    )
    assert r_leg_for.returncode == 11
    assert (leg_safe / "OpenVTS-Live.exe").is_file()
    assert _snapshot_hashes(leg_safe, rels_ls) == before_ls
    assert foreign_uninst.read_bytes() == foreign_uninst_bytes

    # 3. Value-level registry rollback + third-party shortcut conflict protection (both NEW & LEGACY paths!)
    uid = uuid.uuid4().hex[:8]
    base_reg = f"Software\\NakaLiveSafetyTest4_{uid}"
    old_uk = f"{base_reg}\\Uninstall\\OpenVTS-Live"
    old_ak = f"{base_reg}\\App Paths\\OpenVTS-Live.exe"
    old_sk = f"{base_reg}\\Software\\OpenVTS-Live"
    new_uk = f"{base_reg}\\Uninstall\\NakaLive"
    new_ak = f"{base_reg}\\App Paths\\NakaLive.exe"
    new_uk_sub = f"{new_uk}\\ChildThirdParty"
    desk_dir = tmp_path / "desk_t4"
    prog_dir = tmp_path / "prog_t4"
    desk_dir.mkdir()
    prog_dir.mkdir()
    notepad = Path(os.environ.get("WINDIR", r"C:\Windows")) / "notepad.exe"

    def _del_tree(sub: str) -> None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub, 0, winreg.KEY_ALL_ACCESS) as k:
                while True:
                    try:
                        child = winreg.EnumKey(k, 0)
                        _del_tree(f"{sub}\\{child}")
                    except OSError:
                        break
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass

    env_s4 = {
        "OPENVTS_LEGACY_UNINST_KEY": f"HKCU:\\{old_uk}",
        "OPENVTS_LEGACY_APP_PATHS_KEY": f"HKCU:\\{old_ak}",
        "OPENVTS_LEGACY_SOFTWARE_KEY": f"HKCU:\\{old_sk}",
        "OPENVTS_NAKA_UNINST_KEY": f"HKCU:\\{new_uk}",
        "OPENVTS_NAKA_APP_PATHS_KEY": f"HKCU:\\{new_ak}",
        "OPENVTS_DESKTOP_DIR": str(desk_dir),
        "OPENVTS_PROGRAMS_DIR": str(prog_dir),
    }

    stage_s4 = tmp_path / "stage_s4"
    (stage_s4 / "runtime" / "app").mkdir(parents=True)
    (stage_s4 / "skills").mkdir(parents=True)
    (stage_s4 / "NakaLive.exe").write_bytes(b"new-naka-s4")
    shutil.copy2(STORAGE_PS1, stage_s4 / "runtime" / "app" / "storage_common.ps1")
    (stage_s4 / "runtime" / "app" / "release_manifest.json").write_text(
        json.dumps({"name": "NakaLive", "version": "0.7.8", "flavor": "lite"}), encoding="utf-8"
    )

    def _uninst_del_cs() -> str:
        return (
            "using System; using System.IO; using Microsoft.Win32;\n"
            "class U { static int Main() {\n"
            "  string dir = AppDomain.CurrentDomain.BaseDirectory;\n"
            "  File.Delete(Path.Combine(dir, \"OpenVTS-Live.exe\"));\n"
            "  foreach (string s in new[] {\"data\", \"runtime\", \"skills\"}) {\n"
            "    string p = Path.Combine(dir, s);\n"
            "    if (Directory.Exists(p)) Directory.Delete(p, true);\n"
            "  }\n"
            "  string uk = Environment.GetEnvironmentVariable(\"OPENVTS_LEGACY_UNINST_KEY\");\n"
            "  if (!string.IsNullOrEmpty(uk) && uk.Contains(\"NakaLiveSafetyTest4_\")) {\n"
            "    string sub = uk.Replace(\"HKCU:\\\\\", \"\").Replace(\"HKCU\\\\\", \"\");\n"
            "    Registry.CurrentUser.DeleteSubKeyTree(sub, false);\n"
            "  }\n"
            "  return 0;\n"
            "} }\n"
        )

    try:
        # 3a: Value-level conflict on NEW key (partial write + third-party val + type mismatch + subkey)
        #     & PRE-EXISTING key (multi-type preserved, third-party edit kept) & third-party shortcut kept!
        d_s4 = tmp_path / "s4_old"
        t_s4 = tmp_path / "s4_new"
        t_s4.mkdir()
        _build_legacy_077_tree(d_s4, csc, tmp_path)
        u_s4 = _make_mock_uninst_exe(csc, tmp_path, _uninst_del_cs(), d_s4 / "uninst.exe")
        old_desk = desk_dir / "OpenVTS-Live.lnk"
        _mk_lnk(old_desk, d_s4 / "OpenVTS-Live.exe")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "OpenVTS-Live 0.7.7")
            winreg.SetValueEx(k, "Publisher", 0, winreg.REG_SZ, "OpenVTS-Live Contributors")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(d_s4))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{u_s4}"')
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, old_sk) as k:
            winreg.SetValueEx(k, "UserTheme", 0, winreg.REG_SZ, "dark")
            winreg.SetValueEx(k, "ExpandPath", 0, winreg.REG_EXPAND_SZ, r"%LOCALAPPDATA%\Custom")
            winreg.SetValueEx(k, "RawBin", 0, winreg.REG_BINARY, b"\x01\x02\x03")
            winreg.SetValueEx(k, "MultiVal", 0, winreg.REG_MULTI_SZ, ["a", "b"])
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "default-val")

        idx_s4 = tmp_path / "txn_s4.json"
        env_run = dict(env_s4, OPENVTS_TXN_INDEX_PATH=str(idx_s4))
        r_def = _run_ps(
            [
                "-UninstallLegacyOpenVtsDir", str(d_s4),
                "-UninstallLegacyRegUninstallString", f'"{u_s4}"',
                "-UninstallLegacyTargetInstallDir", str(t_s4),
                "-UninstallLegacyStageDir", str(stage_s4),
                "-UninstallLegacyDeferCommit",
                "-UninstallLegacyBackupShortcuts",
                "-UninstallLegacySkipProcessKill",
            ],
            env_run,
        )
        assert r_def.returncode == 0, r_def.stdout + "\n" + r_def.stderr

        # Simulate partial write on NEW Uninstall\NakaLive + third-party value + type-mismatched NoModify + subkey
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, new_uk) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "NakaLive 0.7.8")
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(t_s4))
            winreg.SetValueEx(k, "NoModify", 0, winreg.REG_SZ, "1")  # wrong type (REG_SZ vs REG_DWORD)!
            winreg.SetValueEx(k, "ThirdPartyFlag", 0, winreg.REG_SZ, "KEEP-ME")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, new_uk_sub) as k:
            winreg.SetValueEx(k, "Sub", 0, winreg.REG_SZ, "KEEP-SUB")
        # Simulate pre-existing Software\OpenVTS-Live: our PreservedDataDir + third-party edit & extra val
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_sk, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "PreservedDataDir", 0, winreg.REG_SZ, str(d_s4 / "data"))
            winreg.SetValueEx(k, "UserTheme", 0, winreg.REG_SZ, "third-party-light")
            winreg.SetValueEx(k, "ThirdPartyNote", 0, winreg.REG_SZ, "KEEP-NOTE")
        # Simulate third-party shortcut created at NakaLive.lnk pointing to notepad.exe!
        foreign_sc = desk_dir / "NakaLive.lnk"
        _mk_lnk(foreign_sc, notepad)
        foreign_sc_sha = _sha256(foreign_sc)
        # Also replace legacy shortcut OpenVTS-Live.lnk with notepad.exe? Test separately in 3b below so we also assert target conflict!

        r_rb = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_s4)], env_run)
        assert r_rb.returncode == 18, r_rb.stdout + "\n" + r_rb.stderr
        assert idx_s4.exists()  # hold_dir & index preserved on conflict!
        # Foreign shortcut MUST NOT be deleted!
        assert foreign_sc.is_file() and _sha256(foreign_sc) == foreign_sc_sha
        # NEW key: our matching values deleted; third-party, wrong-type, and subkey ALL preserved!
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, new_uk) as k:
            with pytest.raises(FileNotFoundError):
                winreg.QueryValueEx(k, "DisplayName")
            with pytest.raises(FileNotFoundError):
                winreg.QueryValueEx(k, "InstallLocation")
            assert winreg.QueryValueEx(k, "NoModify") == ("1", winreg.REG_SZ)
            assert winreg.QueryValueEx(k, "ThirdPartyFlag") == ("KEEP-ME", winreg.REG_SZ)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, new_uk_sub) as k:
            assert winreg.QueryValueEx(k, "Sub") == ("KEEP-SUB", winreg.REG_SZ)
        # PRE-EXISTING key: our PreservedDataDir deleted; third-party modified & extra values KEPT!
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_sk) as k:
            with pytest.raises(FileNotFoundError):
                winreg.QueryValueEx(k, "PreservedDataDir")
            assert winreg.QueryValueEx(k, "UserTheme")[0] == "third-party-light"
            assert winreg.QueryValueEx(k, "ThirdPartyNote")[0] == "KEEP-NOTE"
            assert winreg.QueryValueEx(k, "ExpandPath") == (r"%LOCALAPPDATA%\Custom", winreg.REG_EXPAND_SZ)
            assert winreg.QueryValueEx(k, "RawBin") == (b"\x01\x02\x03", winreg.REG_BINARY)
            assert winreg.QueryValueEx(k, "MultiVal") == (["a", "b"], winreg.REG_MULTI_SZ)
            assert winreg.QueryValueEx(k, "")[0] == "default-val"

        # 3b: Clean up conflicts (remove foreign values/subkey/shortcut, restore UserTheme), retry -> MUST succeed cleanly!
        _del_tree(new_uk_sub)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, new_uk, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, "NoModify")
            winreg.DeleteValue(k, "ThirdPartyFlag")
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_sk, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "UserTheme", 0, winreg.REG_SZ, "dark")
            winreg.DeleteValue(k, "ThirdPartyNote")
        foreign_sc.unlink()
        # Legacy shortcut conflict test: replace OpenVTS-Live.lnk with notepad.exe -> MUST NOT overwrite!
        _mk_lnk(old_desk, notepad)
        old_desk_foreign_sha = _sha256(old_desk)
        r_rb2 = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_s4)], env_run)
        assert r_rb2.returncode == 18 and _sha256(old_desk) == old_desk_foreign_sha and idx_s4.exists()
        # Remove foreign legacy shortcut -> retry succeeds exit 20, restores original OpenVTS-Live.lnk & deletes empty new_uk!
        old_desk.unlink()
        r_rb3 = _run_ps(["-UninstallLegacyRecoverOnly", "-UninstallLegacyTargetInstallDir", str(t_s4)], env_run)
        assert r_rb3.returncode == 20, r_rb3.stdout + "\n" + r_rb3.stderr
        assert not idx_s4.exists()
        assert old_desk.is_file()
        with pytest.raises(FileNotFoundError):
            winreg.OpenKey(winreg.HKEY_CURRENT_USER, new_uk)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, old_sk) as k:
            assert winreg.QueryValueEx(k, "ExpandPath") == (r"%LOCALAPPDATA%\Custom", winreg.REG_EXPAND_SZ)
            assert winreg.QueryValueEx(k, "RawBin") == (b"\x01\x02\x03", winreg.REG_BINARY)
            assert winreg.QueryValueEx(k, "MultiVal") == (["a", "b"], winreg.REG_MULTI_SZ)
            assert winreg.QueryValueEx(k, "")[0] == "default-val"
    finally:
        _del_tree(base_reg)


@pytest.mark.skipif(os.name != "nt", reason="Windows safety-fix-5 shortcut ownership tests")
def test_safety_fix_5_shortcut_ownership_preflight_install_and_uninstall(
    tmp_path: Path,
) -> None:
    builder = _load_builder()
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    csc = builder.find_csc()
    if not ps_exe or not csc.is_file():
        pytest.skip("PowerShell or csc.exe missing")

    def _run_ps(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [ps_exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(STORAGE_PS1), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )

    def _mk_lnk(lnk_path: Path, target_exe: Path, lnk_args: str = "") -> None:
        r = _create_windows_shortcut(ps_exe, lnk_path, target_exe, lnk_args)
        assert r.returncode == 0, r.stdout + "\n" + r.stderr

    def _reset_dirs(desk: Path, prog: Path) -> None:
        for d in (desk, prog):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    desk = tmp_path / "desk"
    prog = tmp_path / "prog"
    leg_dir = tmp_path / "OpenVTS-Live-077"
    old_naka = tmp_path / "NakaLive-old"
    new_naka = tmp_path / "NakaLive-new"
    leg_dir.mkdir()
    old_naka.mkdir()
    new_naka.mkdir()
    notepad = Path(os.environ.get("WINDIR", r"C:\Windows")) / "notepad.exe"
    base_env = {"OPENVTS_DESKTOP_DIR": str(desk), "OPENVTS_PROGRAMS_DIR": str(prog)}

    # 1. Positive: real 0.7.0/0.7.7 legacy shortcut contract (exact names & --manage arg) passes & cleans cleanly
    _reset_dirs(desk, prog)
    _mk_lnk(desk / "OpenVTS-Live.lnk", leg_dir / "OpenVTS-Live.exe")
    _mk_lnk(prog / "OpenVTS-Live" / "OpenVTS-Live.lnk", leg_dir / "OpenVTS-Live.exe")
    _mk_lnk(prog / "OpenVTS-Live" / "OpenVTS-Live 更新与环境管理.lnk", leg_dir / "OpenVTS-Live.exe", "--manage")
    _mk_lnk(prog / "OpenVTS-Live" / "卸载 OpenVTS-Live.lnk", leg_dir / "uninst.exe")
    env_leg = dict(base_env, OPENVTS_LEGACY_TARGET_DIR=str(new_naka), OPENVTS_LEGACY_DIR=str(leg_dir))
    assert _run_ps(["-UninstallLegacyVerifyShortcutsOnly"], env_leg).returncode == 0
    r_rm_leg = _run_ps(["-UninstallRemoveOwnedShortcutsForInstall"], env_leg)
    assert r_rm_leg.returncode == 0 and "removed=4" in r_rm_leg.stdout
    assert not (desk / "OpenVTS-Live.lnk").exists()
    assert not (prog / "OpenVTS-Live").exists()

    # 2. Positive: NakaLive cross-dir upgrade & same-version reinstall (OPENVTS_EXISTING_DIR) pass & clean cleanly
    _reset_dirs(desk, prog)
    _mk_lnk(desk / "NakaLive.lnk", old_naka / "NakaLive.exe")
    _mk_lnk(prog / "NakaLive" / "NakaLive.lnk", old_naka / "NakaLive.exe")
    _mk_lnk(prog / "NakaLive" / "NakaLive 更新与环境管理.lnk", old_naka / "NakaLive.exe", "--manage")
    _mk_lnk(prog / "NakaLive" / "卸载 NakaLive.lnk", old_naka / "uninst.exe")
    env_upg = dict(base_env, OPENVTS_LEGACY_TARGET_DIR=str(new_naka), OPENVTS_EXISTING_DIR=str(old_naka))
    assert _run_ps(["-UninstallLegacyVerifyShortcutsOnly"], env_upg).returncode == 0
    r_rm_upg = _run_ps(["-UninstallRemoveOwnedShortcutsForInstall"], env_upg)
    assert r_rm_upg.returncode == 0 and "removed=4" in r_rm_upg.stdout
    assert not (prog / "NakaLive").exists()

    # 3. Negative matrix: EVERY foreign / custom-arg / invalid / dir-conflict / parent-junction shortcut MUST abort exit 11!
    neg_cases: list[tuple[str, object]] = [
        ("foreign_naka_desk", lambda: _mk_lnk(desk / "NakaLive.lnk", notepad)),
        ("foreign_naka_manage", lambda: _mk_lnk(prog / "NakaLive" / "NakaLive 更新与环境管理.lnk", notepad, "--manage")),
        ("custom_arg_naka_manage", lambda: _mk_lnk(prog / "NakaLive" / "NakaLive 更新与环境管理.lnk", new_naka / "NakaLive.exe", "--manage --profile custom")),
        ("custom_arg_naka_main", lambda: _mk_lnk(desk / "NakaLive.lnk", new_naka / "NakaLive.exe", "--debug")),
        ("foreign_naka_uninst", lambda: _mk_lnk(prog / "NakaLive" / "卸载 NakaLive.lnk", notepad)),
        ("foreign_legacy_desk", lambda: _mk_lnk(desk / "OpenVTS-Live.lnk", notepad)),
        ("custom_arg_legacy_manage", lambda: _mk_lnk(prog / "OpenVTS-Live" / "OpenVTS-Live 更新与环境管理.lnk", leg_dir / "OpenVTS-Live.exe", "--manage --extra")),
        ("foreign_legacy_uninst", lambda: _mk_lnk(prog / "OpenVTS-Live" / "卸载 OpenVTS-Live.lnk", notepad)),
        ("corrupt_lnk", lambda: (desk / "NakaLive.lnk").write_bytes(b"NOT-A-VALID-LNK")),
        ("dir_conflict", lambda: (desk / "NakaLive.lnk").mkdir(parents=True)),
    ]
    for label, setup_fn in neg_cases:
        _reset_dirs(desk, prog)
        setup_fn()  # type: ignore[operator]
        r_pre = _run_ps(["-UninstallLegacyVerifyShortcutsOnly"], env_leg)
        assert r_pre.returncode == 11, f"{label}: expected 11, got {r_pre.returncode}: {r_pre.stdout}"
        r_rm = _run_ps(["-UninstallRemoveOwnedShortcutsForInstall"], env_leg)
        assert r_rm.returncode == 11, f"{label} remove: expected 11, got {r_rm.returncode}: {r_rm.stdout}"

    # 3b. Parent directory junction ($PROGRAMS\NakaLive -> junction_target) MUST abort exit 11!
    _reset_dirs(desk, prog)
    j_target = tmp_path / "junction_target"
    j_target.mkdir()
    (j_target / "NakaLive.lnk").write_bytes(b"DO-NOT-TOUCH")
    mkj = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(prog / "NakaLive"), str(j_target)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if mkj.returncode == 0:
        r_j = _run_ps(["-UninstallLegacyVerifyShortcutsOnly"], env_leg)
        assert r_j.returncode == 11, r_j.stdout
        assert (j_target / "NakaLive.lnk").read_bytes() == b"DO-NOT-TOUCH"
        subprocess.run(["cmd", "/c", "rmdir", str(prog / "NakaLive")], check=False)

    # 4. End-to-end legacy upgrade with foreign OpenVTS-Live.lnk MUST abort exit 11 BEFORE uninstalling legacy!
    _reset_dirs(desk, prog)
    leg_real = tmp_path / "leg_sc_guard"
    rels_lg = _build_legacy_077_tree(leg_real, csc, tmp_path)
    before_lg = _snapshot_hashes(leg_real, rels_lg)
    u_lg = _make_mock_uninst_exe(csc, tmp_path, "class U { static int Main() { return 0; } }", leg_real / "uninst.exe")
    _mk_lnk(desk / "OpenVTS-Live.lnk", notepad)
    for_sha = _sha256(desk / "OpenVTS-Live.lnk")
    r_lg = _run_ps(
        [
            "-UninstallLegacyOpenVtsDir", str(leg_real),
            "-UninstallLegacyRegUninstallString", f'"{u_lg}"',
            "-UninstallLegacyTargetInstallDir", str(new_naka),
            "-UninstallLegacyBackupShortcuts",
            "-UninstallLegacySkipRegistryCheck",
            "-UninstallLegacySkipProcessKill",
        ],
        dict(base_env, OPENVTS_TXN_INDEX_PATH=str(tmp_path / "txn_sc_guard.json")),
    )
    assert r_lg.returncode == 11, r_lg.stdout + "\n" + r_lg.stderr
    assert (leg_real / "OpenVTS-Live.exe").is_file()
    assert _snapshot_hashes(leg_real, rels_lg) == before_lg
    assert _sha256(desk / "OpenVTS-Live.lnk") == for_sha

    # 5. Uninstaller (-UninstallRemoveOwnedShortcuts) deletes ONLY owned NakaLive links; keeps foreign/custom/legacy!
    _reset_dirs(desk, prog)
    _mk_lnk(desk / "NakaLive.lnk", new_naka / "NakaLive.exe")
    _mk_lnk(prog / "NakaLive" / "NakaLive.lnk", new_naka / "NakaLive.exe", "--custom")  # custom arg -> KEEP!
    _mk_lnk(prog / "NakaLive" / "NakaLive 更新与环境管理.lnk", new_naka / "NakaLive.exe", "--manage")  # owned -> REMOVE!
    _mk_lnk(prog / "NakaLive" / "卸载 NakaLive.lnk", notepad)  # foreign -> KEEP!
    _mk_lnk(desk / "OpenVTS-Live.lnk", leg_dir / "OpenVTS-Live.exe")  # legacy -> KEEP on uninstall!
    r_un = _run_ps(["-UninstallRemoveOwnedShortcuts"], dict(base_env, OPENVTS_LEGACY_TARGET_DIR=str(new_naka)))
    assert r_un.returncode == 0, r_un.stdout + "\n" + r_un.stderr
    assert not (desk / "NakaLive.lnk").exists()
    assert not (prog / "NakaLive" / "NakaLive 更新与环境管理.lnk").exists()
    assert (prog / "NakaLive" / "NakaLive.lnk").is_file()
    assert (prog / "NakaLive" / "卸载 NakaLive.lnk").is_file()
    assert (prog / "NakaLive").is_dir()
    assert (desk / "OpenVTS-Live.lnk").is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows Unicode shell link readback regression")
def test_get_nakalive_shortcut_info_unicode_paths_and_missing_target(tmp_path: Path) -> None:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        pytest.skip("PowerShell missing")

    cn_dir = tmp_path / "中文 目录" / "NakaLive"
    missing_dir = cn_dir / "尚未创建的子目录 中文"
    manage_lnk = cn_dir / "NakaLive 更新与环境管理.lnk"
    uninst_lnk = cn_dir / "卸载 NakaLive.lnk"
    manage_target = missing_dir / "NakaLive.exe"
    uninst_target = missing_dir / "uninst.exe"

    r1 = _create_windows_shortcut(ps_exe, manage_lnk, manage_target, "--manage")
    assert r1.returncode == 0, r1.stdout + "\n" + r1.stderr
    r2 = _create_windows_shortcut(ps_exe, uninst_lnk, uninst_target, "")
    assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
    assert not manage_target.exists()
    assert not uninst_target.exists()

    out_file = tmp_path / "shortcut_readback.json"
    ps_cmd = "\n".join(
        [
            ". $env:OPENVTS_TEST_STORAGE_PS1",
            "$m = Get-NakaLiveShortcutInfo -Path $env:OPENVTS_TEST_LNK_MANAGE",
            "$u = Get-NakaLiveShortcutInfo -Path $env:OPENVTS_TEST_LNK_UNINST",
            "$payload = @{",
            "    manage = @{ exists = [bool]$m.exists; target = [string]$m.target; args = [string]$m.args }",
            "    uninst = @{ exists = [bool]$u.exists; target = [string]$u.target; args = [string]$u.args }",
            "}",
            "$json = $payload | ConvertTo-Json -Compress",
            "[System.IO.File]::WriteAllText($env:OPENVTS_TEST_LNK_OUT, $json, (New-Object System.Text.UTF8Encoding($false)))",
        ]
    )
    env = dict(os.environ)
    env["OPENVTS_TEST_STORAGE_PS1"] = str(STORAGE_PS1)
    env["OPENVTS_TEST_LNK_MANAGE"] = str(manage_lnk)
    env["OPENVTS_TEST_LNK_UNINST"] = str(uninst_lnk)
    env["OPENVTS_TEST_LNK_OUT"] = str(out_file)
    r = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            _encode_powershell_command(ps_cmd),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["manage"] == {
        "exists": True,
        "target": str(manage_target),
        "args": "--manage",
    }
    assert loaded["uninst"] == {
        "exists": True,
        "target": str(uninst_target),
        "args": "",
    }


def _run_handoff_ps_probe(
    tmp_path: Path,
    target: Path,
    legacy: Path,
    hold: Path,
    handoff: Path,
) -> dict[str, object]:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        pytest.skip("PowerShell missing")
    probe = tmp_path / "handoff_probe.ps1"
    probe.write_text(
        r"""
param([string]$Common, [string]$OutFile)
$ErrorActionPreference = 'Stop'
. $Common
$iniText = Read-NakaLiveIniText -Path $env:OPENVTS_PROBE_HANDOFF
$v = Test-NakaLiveHandoffVerified -TargetDir $env:OPENVTS_PROBE_TARGET -LegacyDir $env:OPENVTS_PROBE_LEGACY -SkipRegistryCheck
$r = Restore-NakaLiveTargetState -HoldDir $env:OPENVTS_PROBE_HOLD -SkipRegistryRestore -SkipShortcutRestore
$result = [ordered]@{
    raw_has_token = $iniText.Contains($env:OPENVTS_PROBE_TOKEN)
    verify_ok = [bool]$v.ok
    verify_reason = [string]$v.reason
    rollback_ok = [bool]$r.ok
    failed = @($r.failed)
    conflicts = @($r.conflicts)
    handoff_exists = (Test-Path -LiteralPath $env:OPENVTS_PROBE_HANDOFF)
}
$json = $result | ConvertTo-Json -Depth 8 -Compress
[System.IO.File]::WriteAllText($OutFile, $json, (New-Object System.Text.UTF8Encoding($false)))
""".lstrip(),
        encoding="utf-8-sig",
    )
    out_file = tmp_path / "handoff_probe_result.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENVTS_")}
    env.update(
        {
            "OPENVTS_PROBE_HANDOFF": str(handoff),
            "OPENVTS_PROBE_TARGET": str(target),
            "OPENVTS_PROBE_LEGACY": str(legacy),
            "OPENVTS_PROBE_HOLD": str(hold),
            "OPENVTS_PROBE_TOKEN": "ai智能体",
        }
    )
    r = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(probe),
            "-Common",
            str(STORAGE_PS1),
            "-OutFile",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    return json.loads(out_file.read_text(encoding="utf-8"))


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell handoff encoding regression")
def test_legacy_handoff_encodings_chinese_path_verify_and_rollback(tmp_path: Path) -> None:
    legacy = tmp_path / "ai智能体" / "OpenVTS-Live"
    legacy_data = legacy / "data"
    target = tmp_path / "ai智能体" / "NakaLive"
    legacy_data.mkdir(parents=True)
    (target / "data" / "runtime").mkdir(parents=True)
    handoff = target / "data" / "runtime" / "installer_handoff.ini"
    hold = tmp_path / ".nakalive-preserve-probe"
    hold.mkdir()
    manifest = {
        "schema": 4,
        "owner": "nakalive-legacy-upgrade",
        "tx_id": "a" * 32,
        "target_dir": str(target),
        "legacy_dir": str(legacy),
        "stage_version": "0.7.9",
        "is_same_dir": False,
        "target_dir_existed": True,
        "naka_sm_dir_existed": True,
        "files": [
            {
                "rel": "data/runtime/installer_handoff.ini",
                "existed": False,
                "orig_size": 0,
                "orig_sha256": "",
                "backup_rel": "",
                "stage_size": -1,
                "stage_sha256": "",
            }
        ],
        "registry": [],
        "shortcuts": [],
    }
    (hold / "target_rollback_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    text = (
        "[handoff]\n"
        f"previous_install_dir={legacy}\n"
        f"previous_data_dir={legacy_data}\n"
        f"preserved_data_dir={legacy_data}\n"
        "from_version=0.7.9\n"
    )
    variants: list[tuple[str, bytes]] = [
        ("utf16le-bom", b"\xff\xfe" + text.encode("utf-16le")),
        ("utf16be-bom", b"\xfe\xff" + text.encode("utf-16be")),
        ("utf8", text.encode("utf-8")),
        ("utf8-bom", text.encode("utf-8-sig")),
    ]
    with contextlib.suppress(UnicodeEncodeError):
        variants.append(("ansi", text.encode("mbcs")))

    for name, payload in variants:
        handoff.parent.mkdir(parents=True, exist_ok=True)
        handoff.write_bytes(payload)
        result = _run_handoff_ps_probe(tmp_path, target, legacy, hold, handoff)
        assert result["raw_has_token"] is True, name
        assert result["verify_ok"] is True, f"{name}: {result['verify_reason']}"
        assert result["verify_reason"] == "", name
        assert result["rollback_ok"] is True, f"{name}: {result['failed']}"
        assert result["failed"] == [], name
        assert result["conflicts"] == [], name
        assert result["handoff_exists"] is False, name

    foreign_legacy = tmp_path / "其他目录" / "OpenVTS-Live"
    foreign_text = (
        "[handoff]\n"
        f"previous_data_dir={foreign_legacy / 'data'}\n"
        f"preserved_data_dir={foreign_legacy / 'data'}\n"
    )
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_bytes(b"\xff\xfe" + foreign_text.encode("utf-16le"))
    result = _run_handoff_ps_probe(tmp_path, target, legacy, hold, handoff)
    assert result["verify_ok"] is False
    assert result["handoff_exists"] is True
    assert "target_added_foreign_kept/data/runtime/installer_handoff.ini" in result["conflicts"]


@pytest.mark.skipif(os.name != "nt", reason="Windows WritePrivateProfileStringW regression")
def test_win32_profile_api_roundtrips_chinese_path_after_utf16_bom(tmp_path: Path) -> None:
    import ctypes
    from ctypes import wintypes

    root = tmp_path / "ai智能体" / "OpenVTS-Live"
    ini = root / "data" / "runtime" / "installer_handoff.ini"
    ini.parent.mkdir(parents=True)
    ini.write_bytes(b"\xff\xfe")
    expected = {
        "previous_install_dir": str(root),
        "previous_data_dir": str(root / "data"),
        "preserved_data_dir": str(root / "data"),
        "from_version": "0.7.9",
    }
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    write_api = kernel32.WritePrivateProfileStringW
    write_api.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR]
    write_api.restype = wintypes.BOOL
    read_api = kernel32.GetPrivateProfileStringW
    read_api.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    read_api.restype = wintypes.DWORD

    for key, value in expected.items():
        assert write_api("handoff", key, value, str(ini)), ctypes.get_last_error()
    raw = ini.read_bytes()
    assert raw.startswith(b"\xff\xfe")
    decoded = raw[2:].decode("utf-16le")
    assert expected["previous_data_dir"] in decoded
    assert "??????" not in decoded
    for key, value in expected.items():
        buf = ctypes.create_unicode_buffer(32768)
        n = read_api("handoff", key, "", buf, len(buf), str(ini))
        assert n == len(value)
        assert buf.value == value


def _run_registry_restore_probe(tmp_path: Path, hold: Path) -> dict[str, object]:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        pytest.skip("PowerShell missing")
    probe = tmp_path / "registry_restore_probe.ps1"
    probe.write_text(
        r"""
param([string]$Common, [string]$OutFile)
$ErrorActionPreference = 'Stop'
. $Common
$r = Restore-NakaLiveTargetState -HoldDir $env:OPENVTS_PROBE_HOLD -SkipShortcutRestore
$result = [ordered]@{
    ok = [bool]$r.ok
    failed = @($r.failed)
    conflicts = @($r.conflicts)
}
$json = $result | ConvertTo-Json -Depth 8 -Compress
[System.IO.File]::WriteAllText($OutFile, $json, (New-Object System.Text.UTF8Encoding($false)))
""".lstrip(),
        encoding="utf-8-sig",
    )
    out_file = tmp_path / "registry_restore_probe.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENVTS_")}
    env["OPENVTS_PROBE_HOLD"] = str(hold)
    r = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(probe),
            "-Common",
            str(STORAGE_PS1),
            "-OutFile",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    return json.loads(out_file.read_text(encoding="utf-8"))


@pytest.mark.skipif(os.name != "nt", reason="Windows registry default-value rollback regression")
def test_registry_rollback_handles_empty_default_value_name(tmp_path: Path) -> None:
    import uuid
    import winreg

    uid = uuid.uuid4().hex[:10]
    base_rel = f"Software\\NakaLiveRegRollbackTest_{uid}"
    app_paths_rel = f"{base_rel}\\App Paths\\NakaLive.exe"
    ps_key = "HKCU:\\" + app_paths_rel
    target = tmp_path / "NakaLive"
    legacy = tmp_path / "OpenVTS-Live"
    target.mkdir()
    legacy.mkdir()

    def _write_manifest(hold: Path, *, existed: bool, orig_values: list[dict[str, str]]) -> None:
        hold.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 4,
            "owner": "nakalive-legacy-upgrade",
            "tx_id": "b" * 32,
            "target_dir": str(target),
            "legacy_dir": str(legacy),
            "stage_version": "0.7.12",
            "is_same_dir": False,
            "target_dir_existed": True,
            "naka_sm_dir_existed": True,
            "files": [],
            "registry": [
                {
                    "name": "naka_app_paths",
                    "ps_key": ps_key,
                    "reg_key": "HKCU\\" + app_paths_rel,
                    "existed": existed,
                    "backup_file": "",
                    "orig_values": orig_values,
                }
            ],
            "shortcuts": [],
        }
        (hold / "target_rollback_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )

    try:
        # Newly created naka_app_paths key: default value "" and Path must both be removed.
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, app_paths_rel) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(target / "NakaLive.exe"))
            winreg.SetValueEx(key, "Path", 0, winreg.REG_SZ, str(target))
        hold_new = tmp_path / "hold_new"
        _write_manifest(hold_new, existed=False, orig_values=[])
        result = _run_registry_restore_probe(tmp_path, hold_new)
        assert result["ok"] is True, result
        assert result["failed"] == [], result
        assert result["conflicts"] == [], result
        with pytest.raises(FileNotFoundError):
            winreg.OpenKey(winreg.HKEY_CURRENT_USER, app_paths_rel)

        # Pre-existing naka_app_paths key: rollback restores original default value "" and Path.
        orig_exe = str(tmp_path / "Old" / "NakaLive.exe")
        orig_dir = str(tmp_path / "Old")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, app_paths_rel) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, orig_exe)
            winreg.SetValueEx(key, "Path", 0, winreg.REG_SZ, orig_dir)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, app_paths_rel, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(target / "NakaLive.exe"))
            winreg.SetValueEx(key, "Path", 0, winreg.REG_SZ, str(target))
        hold_existing = tmp_path / "hold_existing"
        _write_manifest(
            hold_existing,
            existed=True,
            orig_values=[
                {"name": "", "kind": "String", "data": orig_exe},
                {"name": "Path", "kind": "String", "data": orig_dir},
            ],
        )
        result = _run_registry_restore_probe(tmp_path, hold_existing)
        assert result["ok"] is True, result
        assert result["failed"] == [], result
        assert result["conflicts"] == [], result
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, app_paths_rel) as key:
            assert winreg.QueryValueEx(key, "")[0] == orig_exe
            assert winreg.QueryValueEx(key, "Path")[0] == orig_dir
    finally:
        for sub in (app_paths_rel, f"{base_rel}\\App Paths", base_rel):
            with contextlib.suppress(OSError):
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)


def _extract_nsi_legacy_uninst_env_block(nsi_text: str) -> str:
    anchor = "System::Call 'kernel32::SetEnvironmentVariable(t \"OPENVTS_LEGACY_UNINST_STR\", t r0) i .r1'"
    anchor_pos = nsi_text.index(anchor)
    start = nsi_text.rindex("Push $0", 0, anchor_pos)
    if_pos = nsi_text.index("${If} $1 == 0", anchor_pos)
    endif_pos = nsi_text.index("${EndIf}", if_pos)
    pop1_pos = nsi_text.index("Pop $1", endif_pos)
    pop0_pos = nsi_text.index("Pop $0", pop1_pos)
    return nsi_text[start : pop0_pos + len("Pop $0")]


def test_nsi_legacy_uninst_str_register_passing_contract() -> None:
    text = NSI_PATH.read_text(encoding="utf-8")
    assert 't "$LegacyUninstStr"' not in text
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "$LegacyUninstStr")' not in text

    block = _extract_nsi_legacy_uninst_env_block(text)
    strcpy_pos = block.index("StrCpy $0 $LegacyUninstStr")
    call_pos = block.index(
        "System::Call 'kernel32::SetEnvironmentVariable(t \"OPENVTS_LEGACY_UNINST_STR\", t r0) i .r1'"
    )
    assert strcpy_pos < call_pos

    fail_start = block.index("${If} $1 == 0", call_pos)
    fail_end = block.index("${EndIf}", fail_start)
    fail_branch = block[fail_start:fail_end]
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_DIR", t "")' in fail_branch
    assert 'SetEnvironmentVariable(t "OPENVTS_LEGACY_UNINST_STR", t "")' in fail_branch
    assert 'RMDir /r "$UpgradeStageDir"' in fail_branch
    assert "SetErrorLevel 2" in fail_branch
    assert "Abort" in fail_branch


@pytest.mark.skipif(os.name != "nt", reason="Windows NSIS quoted UninstallString probe")
def test_nsis_quoted_legacy_uninst_str_reaches_x86_powershell(tmp_path: Path) -> None:
    import uuid
    import winreg

    builder = _load_builder()
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("makensis not installed")

    win_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    if sys.maxsize > 2**32:
        ps_x86 = win_dir / "SysWOW64" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    else:
        ps_x86 = win_dir / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if not ps_x86.is_file():
        pytest.skip(f"32-bit Windows PowerShell not found at {ps_x86}")

    nsi_text = NSI_PATH.read_text(encoding="utf-8")
    env_block = _extract_nsi_legacy_uninst_env_block(nsi_text)
    # Record the SetEnvironmentVariable return value ($1) right before the trailing Pop $1 restores it.
    tail_marker = "${EndIf}\n    Pop $1\n    Pop $0"
    if tail_marker not in env_block:
        tail_marker = "${EndIf}\r\n    Pop $1\r\n    Pop $0"
    assert tail_marker in env_block, "Unexpected formatting in extracted NSIS env block"
    probe_env_block = env_block.replace(
        tail_marker,
        tail_marker.replace("Pop $1", "StrCpy $R0 $1\n    Pop $1", 1),
        1,
    )

    uid = uuid.uuid4().hex[:12]
    reg_parent = "Software\\NakaLivePkgTestProbe"
    reg_subkey = f"{reg_parent}\\{uid}"
    expected_uninst_str = r'"C:\Program Files\OpenVTS Live\uninst.exe"'

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    probe_exe = tmp_path / "probe_quoted_uninst.exe"
    probe_nsi = tmp_path / "probe_quoted_uninst.nsi"
    rc_file = tmp_path / "setenv_rc.txt"
    ps_rc_file = tmp_path / "ps_rc.txt"
    out_file = tmp_path / "env_value.txt"
    ps1_file = tmp_path / "read_env.ps1"

    out_ps_literal = str(out_file).replace("'", "''")
    ps1_file.write_text(
        "$val = [Environment]::GetEnvironmentVariable('OPENVTS_LEGACY_UNINST_STR')\n"
        "if ($null -eq $val) { $val = '' }\n"
        "$utf8NoBom = New-Object System.Text.UTF8Encoding($false)\n"
        f"[System.IO.File]::WriteAllText('{out_ps_literal}', $val, $utf8NoBom)\n",
        encoding="utf-8",
    )

    probe_nsi.write_text(
        "\n".join(
            [
                "Unicode true",
                'Name "NakaLive Quoted UninstallString Probe"',
                f'OutFile "{probe_exe}"',
                "RequestExecutionLevel user",
                "SilentInstall silent",
                '!include "LogicLib.nsh"',
                "Var LegacyUninstStr",
                "Var UpgradeStageDir",
                "Section",
                f'  StrCpy $UpgradeStageDir "{stage_dir}"',
                f'  ReadRegStr $LegacyUninstStr HKCU "{reg_subkey}" "UninstallString"',
                probe_env_block,
                f'  FileOpen $R3 "{rc_file}" w',
                '  FileWrite $R3 "$R0"',
                "  FileClose $R3",
                f'  nsExec::ExecToStack \'"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{ps1_file}"\'',
                "  Pop $R1",
                "  Pop $R2",
                f'  FileOpen $R3 "{ps_rc_file}" w',
                '  FileWrite $R3 "$R1"',
                "  FileClose $R3",
                "SectionEnd",
                "",
            ]
        ),
        encoding="utf-8-sig",
    )

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_subkey) as key:
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, expected_uninst_str)

        compile_res = subprocess.run(
            [str(makensis), "/V2", str(probe_nsi)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        assert compile_res.returncode == 0, f"makensis failed: {compile_res.stdout}\n{compile_res.stderr}"

        run_res = subprocess.run(
            [str(probe_exe), "/S"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert run_res.returncode == 0, f"probe failed (rc={run_res.returncode}): {run_res.stdout}\n{run_res.stderr}"

        assert rc_file.is_file(), "SetEnvironmentVariable return code file was not created"
        set_env_rc = rc_file.read_text(encoding="utf-8").strip()
        assert set_env_rc == "1", f"SetEnvironmentVariable returned {set_env_rc!r}, expected '1'"

        assert ps_rc_file.is_file(), "PowerShell exit code file was not created"
        ps_rc = ps_rc_file.read_text(encoding="utf-8").strip()
        assert ps_rc == "0", f"x86 PowerShell exited with {ps_rc!r}, expected '0'"

        assert out_file.is_file(), "x86 PowerShell did not write OPENVTS_LEGACY_UNINST_STR output"
        actual = out_file.read_text(encoding="utf-8")
        assert len(actual) > 0, "OPENVTS_LEGACY_UNINST_STR received by x86 PowerShell was empty"
        assert actual.startswith('"') and actual.endswith('"'), (
            f"Surrounding quotes were stripped: {actual!r}"
        )
        assert actual == expected_uninst_str, (
            f"x86 PowerShell received {actual!r} (len={len(actual)}), "
            f"expected {expected_uninst_str!r} (len={len(expected_uninst_str)})"
        )
    finally:
        for sub in (reg_subkey, reg_parent):
            with contextlib.suppress(OSError):
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
