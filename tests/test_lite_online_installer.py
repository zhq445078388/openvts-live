"""Regression tests for the Lite Online Installer build, NSIS script, launcher and updater."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from openvts_live.storage import updater

ROOT = Path(__file__).resolve().parent.parent
BUILDER_PATH = ROOT / "scripts" / "build_windows_release.py"
LAUNCHER_PATH = ROOT / "scripts" / "launch_app.py"
LAUNCHER_CS_PATH = ROOT / "packaging" / "windows" / "launcher" / "OpenVTSLauncher.cs"
NSI_PATH = ROOT / "packaging" / "windows" / "installer" / "OpenVTS-Live.nsi"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    return _load_module("openvts_lite_build_release_tests", BUILDER_PATH)


@pytest.fixture(scope="module")
def launcher_module() -> ModuleType:
    return _load_module("openvts_lite_launch_app_tests", LAUNCHER_PATH)


def _make_minimal_source_tree(root: Path) -> Path:
    src = root / "src"
    (src / "runtime" / "app").mkdir(parents=True)
    (src / "skills" / "openvts-live").mkdir(parents=True)
    (src / "data").mkdir(parents=True)
    (src / "NakaLive.exe").write_bytes(b"MZ" + b"\x00" * 512)
    (src / "runtime" / "app" / "launch_app.py").write_text("print(1)\n", encoding="utf-8")
    (src / "runtime" / "app" / "storage_common.ps1").write_text("# stub\n", encoding="utf-8")
    (src / "runtime" / "app" / "bootstrap_portable.ps1").write_text("# stub\n", encoding="utf-8")
    (src / "skills" / "openvts-live" / "SKILL.md").write_text("# skill\n", encoding="utf-8")
    return src


def test_build_parser_mode_choices(builder: ModuleType) -> None:
    parser = builder.build_parser()
    defaults = parser.parse_args([])
    assert defaults.mode == "lite"
    assert defaults.python_source is None
    assert parser.parse_args(["--mode", "lite"]).mode == "lite"
    assert parser.parse_args(["--mode", "full"]).mode == "full"
    assert parser.parse_args(["--mode", "all"]).mode == "all"
    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "invalid"])


def test_resolve_wheel_build_python_uses_current_interpreter_by_default(
    builder: ModuleType, tmp_path: Path
) -> None:
    assert builder.resolve_wheel_build_python(None) == Path(sys.executable).resolve()
    py_dir = tmp_path / "py_override"
    py_dir.mkdir()
    py_exe = py_dir / "python.exe"
    py_exe.write_bytes(b"MZ")
    assert builder.resolve_wheel_build_python(py_dir) == py_exe.resolve()
    assert builder.resolve_wheel_build_python(py_exe) == py_exe.resolve()
    with pytest.raises(FileNotFoundError):
        builder.resolve_wheel_build_python(tmp_path / "missing_py")


@pytest.mark.parametrize("disabled_mode", ["full", "all"])
def test_full_and_all_modes_rejected_without_building_large_packages(
    builder: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    disabled_mode: str,
) -> None:
    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(f"must not run build steps for --mode {disabled_mode}")

    monkeypatch.setattr(builder, "generate_icon", fail_if_called)
    monkeypatch.setattr(builder, "compile_launcher", fail_if_called)
    monkeypatch.setattr(builder, "stage_release", fail_if_called)
    monkeypatch.setattr(builder, "stage_lite_release", fail_if_called)
    monkeypatch.setattr(builder, "build_portable_zip", fail_if_called)
    monkeypatch.setattr(builder, "compile_installer", fail_if_called)

    rc = builder.main(
        [
            "--mode",
            disabled_mode,
            "--output-dir",
            str(tmp_path / "release"),
            "--build-dir",
            str(tmp_path / "build"),
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert f"--mode {disabled_mode} is disabled" in err
    assert "Lite" in err


def test_installer_asset_name_full_and_lite(builder: ModuleType) -> None:
    assert builder.installer_asset_name("0.1.0") == "NakaLive-Setup-0.1.0.exe"
    assert builder.installer_asset_name("0.1.0", lite=True) == "NakaLive-Lite-Setup-0.1.0.exe"


def test_lite_stage_excludes_runtime_python_and_bundles_wheel(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_dir = tmp_path / "build"
    dist_dir = tmp_path / "release"
    python_source = tmp_path / "python_source"
    python_source.mkdir()
    (python_source / "python.exe").write_bytes(b"MZ")

    wheel_name = "openvts_live-0.1.0-py3-none-any.whl"

    def fake_build_wheel(*, python_exe: Path, version: str, build_dir: Path) -> Path:
        assert python_exe == python_source / "python.exe"
        assert version == "0.1.0"
        wheel_dir = build_dir / "wheels"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        wheel = wheel_dir / wheel_name
        wheel.write_bytes(b"fake-wheel-bytes")
        return wheel

    monkeypatch.setattr(builder, "build_openvts_wheel", fake_build_wheel)

    launcher = tmp_path / "NakaLive.exe"
    launcher.write_bytes(b"MZ-launcher")
    icon = tmp_path / "openvts-live.ico"
    icon.write_bytes(b"ico")

    info = builder.stage_lite_release(
        version="0.1.0",
        dist_dir=dist_dir,
        build_dir=build_dir,
        python_source=python_source,
        launcher_exe=launcher,
        icon_path=icon,
    )
    lite_dir = dist_dir / "NakaLive-Lite"
    assert Path(info["release_dir"]) == lite_dir
    assert info["includes_runtime_python"] is False
    assert info["wheel"] == wheel_name

    assert {entry.name for entry in lite_dir.iterdir()} == {
        "NakaLive.exe",
        "data",
        "skills",
        "runtime",
    }
    assert not (lite_dir / "runtime" / "python").exists()
    assert not (lite_dir / "runtime" / "python" / "python.exe").exists()
    assert not (lite_dir / "runtime" / "app" / "vendor" / "voice-mixer").exists()
    assert (lite_dir / "runtime" / "app" / wheel_name).read_bytes() == b"fake-wheel-bytes"
    for name in (
        "launch_app.py",
        "bootstrap_portable.ps1",
        "pyproject.toml",
        "release_manifest.json",
        "release_files.json",
    ):
        assert (lite_dir / "runtime" / "app" / name).is_file(), name
    assert (lite_dir / "runtime" / "assets" / "openvts-live.ico").is_file()
    assert (lite_dir / "data").is_dir() and not list((lite_dir / "data").iterdir())
    assert (lite_dir / "skills" / "openvts-live" / "SKILL.md").is_file()
    manifest = json.loads(
        (lite_dir / "runtime" / "app" / "release_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == "0.1.0"
    assert manifest["layout"] == "packaged"
    assert builder.verify_lite_release(lite_dir) == []

    vendor_injected = lite_dir / "runtime" / "app" / "vendor" / "voice-mixer"
    vendor_injected.mkdir(parents=True, exist_ok=True)
    problems = builder.verify_lite_release(lite_dir)
    assert any("vendor/voice-mixer" in item for item in problems)
    vendor_injected.rmdir()
    (lite_dir / "runtime" / "app" / "vendor").rmdir()

    (lite_dir / "runtime" / "python").mkdir()
    problems = builder.verify_lite_release(lite_dir)
    assert any("runtime/python" in item for item in problems)
    (lite_dir / "runtime" / "python").rmdir()

    wheel_path = lite_dir / "runtime" / "app" / wheel_name
    wheel_path.unlink()
    problems = builder.verify_lite_release(lite_dir)
    assert any("openvts_live-*.whl" in item for item in problems)


def test_lite_mode_main_does_not_run_full_staging(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "release"
    build_dir = tmp_path / "build"
    calls: list[str] = []
    seen_stage_python_source: list[Any] = []
    seen_metadata_lite_only: list[Any] = []

    def fake_generate_icon(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ico")
        return path

    def fake_compile_launcher(**kwargs: Any) -> Path:
        out = Path(kwargs["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MZ-launcher")
        return out

    def fake_find_makensis(explicit: Any = None) -> Path:
        fake = tmp_path / "makensis.exe"
        fake.write_bytes(b"fake")
        return fake

    def fake_stage_lite(**kwargs: Any) -> dict[str, Any]:
        calls.append("stage_lite")
        seen_stage_python_source.append(kwargs.get("python_source"))
        release_dir = Path(kwargs["dist_dir"]) / "NakaLive-Lite"
        (release_dir / "runtime" / "app").mkdir(parents=True, exist_ok=True)
        return {"release_dir": str(release_dir), "release_bytes": 1, "wheel": "w.whl"}

    def fake_compile_installer(**kwargs: Any) -> dict[str, Any]:
        calls.append("lite" if kwargs.get("lite") else "full")
        name = builder.installer_asset_name(kwargs["version"], lite=bool(kwargs.get("lite")))
        path = Path(kwargs["output_dir"]) / name
        path.write_bytes(b"setup")
        return {"path": str(path), "size_bytes": 5, "compiler": str(kwargs["makensis_path"])}

    def fake_lite_smoke(release_dir: str | Path) -> dict[str, Any]:
        calls.append("lite_smoke")
        return {"ok": True, "checks": {"lite_layout": {"ok": True}}}

    def fake_full_marker(*_args: Any, **_kwargs: Any) -> Any:
        calls.append("full")
        raise AssertionError("full build path must not run in default/lite mode")

    def fake_metadata(**kwargs: Any) -> dict[str, Any]:
        calls.append("metadata")
        seen_metadata_lite_only.append(kwargs.get("lite_only"))
        return {"assets": [], "manifest_path": str(Path(kwargs["build_dir"]) / "m.json")}

    monkeypatch.setattr(builder, "generate_icon", fake_generate_icon)
    monkeypatch.setattr(builder, "find_csc", lambda: tmp_path / "csc.exe")
    monkeypatch.setattr(builder, "compile_launcher", fake_compile_launcher)
    monkeypatch.setattr(builder, "find_makensis", fake_find_makensis)
    monkeypatch.setattr(builder, "stage_lite_release", fake_stage_lite)
    monkeypatch.setattr(builder, "compile_installer", fake_compile_installer)
    monkeypatch.setattr(builder, "run_lite_smoke_checks", fake_lite_smoke)
    monkeypatch.setattr(builder, "stage_release", fake_full_marker)
    monkeypatch.setattr(builder, "run_smoke_checks", fake_full_marker)
    monkeypatch.setattr(builder, "build_portable_zip", fake_full_marker)
    monkeypatch.setattr(builder, "write_release_metadata", fake_metadata)

    # Default invocation (no --mode and no --python-source) builds Lite only.
    rc = builder.main(
        [
            "--version",
            "0.1.0",
            "--output-dir",
            str(output_dir),
            "--build-dir",
            str(build_dir),
        ]
    )
    assert rc == 0
    assert "stage_lite" in calls
    assert "lite" in calls
    assert "lite_smoke" in calls
    assert "full" not in calls
    assert seen_stage_python_source == [None]
    assert seen_metadata_lite_only == [True]
    report_path = build_dir / "lite_release_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "lite"
    assert report["python_source"] is None
    assert report["wheel_build_python"] == str(Path(sys.executable).resolve())
    assert report["stage"] is None
    assert report["portable_zip"] is None
    assert report["installer"] is None
    assert report["lite_stage"]["wheel"] == "w.whl"
    assert report["lite_installer"]["size_bytes"] == 5


def test_compile_installer_lite_flag_and_output_name(
    builder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    captured: dict[str, Any] = {}

    class _Ok:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(command: Any, **kwargs: Any) -> _Ok:
        captured["command"] = list(command)
        captured["cwd"] = kwargs.get("cwd")
        is_lite = "/DLITE_BUILD=1" in command
        name = builder.installer_asset_name("0.2.0", lite=is_lite)
        (out_dir / name).write_bytes(b"setup")
        return _Ok()

    monkeypatch.setattr(builder, "_run", fake_run)
    lite_info = builder.compile_installer(
        makensis_path=Path(r"C:\NSIS\makensis.exe"),
        release_dir=tmp_path / "NakaLive-Lite",
        output_dir=out_dir,
        icon_path=tmp_path / "openvts-live.ico",
        license_path=tmp_path / "LICENSE",
        version="0.2.0",
        lite=True,
    )
    command = captured["command"]
    assert "/DLITE_BUILD=1" in command
    assert command[-1] == str(builder.INSTALLER_SCRIPT)
    assert lite_info["path"] == str(out_dir / "NakaLive-Lite-Setup-0.2.0.exe")
    assert lite_info["lite"] is True

    full_info = builder.compile_installer(
        makensis_path=Path(r"C:\NSIS\makensis.exe"),
        release_dir=tmp_path / "NakaLive",
        output_dir=out_dir,
        icon_path=tmp_path / "openvts-live.ico",
        license_path=tmp_path / "LICENSE",
        version="0.2.0",
    )
    assert "/DLITE_BUILD=1" not in captured["command"]
    assert full_info["path"] == str(out_dir / "NakaLive-Setup-0.2.0.exe")
    assert full_info["lite"] is False


def test_nsis_script_lite_branch_and_safety_guards() -> None:
    raw = NSI_PATH.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")

    assert "!ifdef LITE_BUILD" in text
    assert "!define PRODUCT_OUTFILE" in text
    assert 'OutFile "${OUTPUT_DIR}\\${PRODUCT_OUTFILE}"' in text
    assert "轻量在线安装版：安装包极小，首次启动将自动从国内镜像下载运行环境（只需一次）" in text
    assert "完成后运行 NakaLive" in text
    assert "首次启动会自动准备运行环境，只需一次。" in text
    assert "点击「完成」关闭安装程序。" in text
    assert text.count('MUI_WELCOMEPAGE_TEXT "') == 2
    assert text.count('MUI_FINISHPAGE_RUN_TEXT "') == 1
    assert text.count('MUI_FINISHPAGE_TEXT "') == 2

    # Shared safety guards must remain identical in both full and Lite builds.
    assert "Unicode True" in text
    assert "RequestExecutionLevel user" in text
    assert 'CRCCheck "on"' in text
    assert "SetCompressor /SOLID lzma" in text
    assert '!insertmacro MUI_LANGUAGE "SimpChinese"' in text
    assert text.count('RMDir /r "$INSTDIR\\data"') == 2
    assert "/DELETEUSERDATA" in text
    assert 'RMDir /r "$INSTDIR\\runtime"' not in text
    assert 'RMDir /r "$INSTDIR\\runtime\\app"' not in text
    assert 'RMDir /r "$INSTDIR\\runtime\\assets"' not in text
    assert 'RMDir /r "$INSTDIR\\skills"' not in text
    assert "!insertmacro OpenVtsUpgradePayload" in text
    assert "Function CheckInstallPathNoReparse" in text
    assert "-UninstallRemoveProgramRoot" in text
    assert 'File /r "${SOURCE_DIR}\\runtime\\*"' in text
    assert 'IfFileExists "$INSTDIR\\runtime\\python\\python.exe" ovts_est_size_done 0' in text
    assert "ovts_est_size_done:" in text
    assert "Function .onVerifyInstDir" in text
    assert "--shutdown-instance" in text


def test_release_metadata_includes_lite_installer_without_clobbering_full_assets(
    builder: ModuleType, tmp_path: Path
) -> None:
    dist_dir = tmp_path / "dist"
    build_dir = tmp_path / "build"
    dist_dir.mkdir()
    build_dir.mkdir()
    full_installer = dist_dir / "NakaLive-Setup-0.1.0.exe"
    portable = dist_dir / "NakaLive-0.1.0-win64-portable.zip"
    lite_installer = dist_dir / "NakaLive-Lite-Setup-0.1.0.exe"
    full_installer.write_bytes(b"full-installer")
    portable.write_bytes(b"portable")
    lite_installer.write_bytes(b"lite-installer")

    metadata = builder.write_release_metadata(
        build_dir=build_dir, dist_dir=dist_dir, version="0.1.0"
    )
    manifest = json.loads((dist_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert [asset["name"] for asset in manifest["assets"]] == [
        full_installer.name,
        portable.name,
        lite_installer.name,
    ]
    assert [asset["kind"] for asset in manifest["assets"]] == [
        "installer",
        "portable",
        "lite-installer",
    ]
    assert manifest["installer"]["name"] == full_installer.name
    assert manifest["portable"]["name"] == portable.name
    assert manifest["lite_installer"]["name"] == lite_installer.name
    assert manifest["update"]["installer_asset"] == full_installer.name
    assert manifest["update"]["lite_installer_asset"] == lite_installer.name
    sums = (dist_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert f"{metadata['assets'][2]['sha256']}  {lite_installer.name}" in sums

    lite_only_dist = tmp_path / "lite_dist"
    lite_only_build = tmp_path / "lite_build"
    lite_only_dist.mkdir()
    lite_only_build.mkdir()
    (lite_only_dist / full_installer.name).write_bytes(b"stale-full-installer")
    (lite_only_dist / portable.name).write_bytes(b"stale-portable")
    (lite_only_dist / lite_installer.name).write_bytes(b"lite-installer")
    builder.write_release_metadata(
        build_dir=lite_only_build, dist_dir=lite_only_dist, version="0.1.0", lite_only=True
    )
    lite_manifest = json.loads(
        (lite_only_dist / "release_manifest.json").read_text(encoding="utf-8")
    )
    assert lite_manifest["flavor"] == "lite"
    assert [asset["name"] for asset in lite_manifest["assets"]] == [lite_installer.name]
    assert "installer" not in lite_manifest
    assert "portable" not in lite_manifest
    assert "installer_asset" not in lite_manifest["update"]
    assert "portable_asset" not in lite_manifest["update"]
    assert lite_manifest["update"]["lite_installer_asset"] == lite_installer.name
    assert lite_manifest["lite_installer"]["kind"] == "lite-installer"


def test_updater_prefers_lite_installer_by_default_and_keeps_legacy_full() -> None:
    base = "https://github.com/OpenVTS-Live/OpenVTS-Live/releases/download/v0.2.0/"
    payload = {
        "tag_name": "v0.2.0",
        "assets": [
            {
                "name": "OpenVTS-Live-Lite-Setup-0.2.0.exe",
                "browser_download_url": base + "OpenVTS-Live-Lite-Setup-0.2.0.exe",
            },
            {
                "name": "OpenVTS-Live-Setup-0.2.0.exe",
                "browser_download_url": base + "OpenVTS-Live-Setup-0.2.0.exe",
            },
            {
                "name": "OpenVTS-Live-0.2.0-win64-portable.zip",
                "browser_download_url": base + "OpenVTS-Live-0.2.0-win64-portable.zip",
            },
        ],
    }
    info = updater.parse_release_payload(payload)
    # Default selection prefers the Lite online installer when both flavors exist.
    selected = updater.select_update_asset(info.assets)
    assert selected is not None
    assert selected.name == "OpenVTS-Live-Lite-Setup-0.2.0.exe"

    # Explicit legacy opt-in still selects the historical Full installer.
    legacy_selected = updater.select_update_asset(info.assets, prefer_lite=False)
    assert legacy_selected is not None
    assert legacy_selected.name == "OpenVTS-Live-Setup-0.2.0.exe"

    # Historical Full-only release assets remain recognized when Lite is absent.
    full_only_payload = {
        "tag_name": "v0.2.0",
        "assets": [payload["assets"][1], payload["assets"][2]],
    }
    full_only_info = updater.parse_release_payload(full_only_payload)
    full_only_selected = updater.select_update_asset(full_only_info.assets)
    assert full_only_selected is not None
    assert full_only_selected.name == "OpenVTS-Live-Setup-0.2.0.exe"

    lite_only_payload = {
        "tag_name": "v0.2.0",
        "assets": [payload["assets"][0]],
    }
    lite_info = updater.parse_release_payload(lite_only_payload)
    lite_selected = updater.select_update_asset(lite_info.assets)
    assert lite_selected is not None
    assert lite_selected.name == "OpenVTS-Live-Lite-Setup-0.2.0.exe"

    manifest_payload = {
        "version": "0.2.0",
        "lite_installer": {
            "name": "OpenVTS-Live-Lite-Setup-0.2.0.exe",
            "url": base + "OpenVTS-Live-Lite-Setup-0.2.0.exe",
            "sha256": "c" * 64,
            "size": 1234,
        },
    }
    manifest_info = updater.parse_release_payload(manifest_payload)
    manifest_selected = updater.select_update_asset(manifest_info.assets)
    assert manifest_selected is not None
    assert manifest_selected.kind == "lite-installer"
    assert manifest_selected.sha256 == "c" * 64


def test_launcher_cs_first_run_setup_contract() -> None:
    text = LAUNCHER_CS_PATH.read_text(encoding="utf-8")
    for token in (
        "public bool NeedsFirstRunSetup",
        "internal sealed class FirstRunSetupForm",
        "NakaLive 首次运行准备",
        "NakaLive 环境管理",
        "BootstrapDownloadSourceDetail",
        "正在使用海外官方源下载，请保持网络连接",
        "正在从海外源下载并安装所需组件",
        "EnableDrag",
        "这是第一次启动，需要联网准备运行环境",
        "自动下载运行环境（约 100–120 MB），完成后将引导语音设置，之后启动即可直接进入。",
        'psi.EnvironmentVariables["OPENVTS_APP_ROOT"] = layout.RootDir',
        'psi.EnvironmentVariables["OPENVTS_MIRROR_MODE"] = mirrorMode',
        "ProcessUtil.QuoteArg(layout.BootstrapPs1Path)",
        "btnRetry.Visible = true",
        "-NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File",
        "BuildMissingRuntimeCheckJson",
        r'\"missing_runtime\":true',
    ):
        assert token in text, token
    assert "OpenVTS-Live 首次运行准备" not in text
    assert "OpenVTS-Live 环境管理" not in text
    assert "layout.NeedsFirstRunSetup" in text
    assert "if (options.HasSmokeExitMs) return 0;" in text
    assert "cmd.exe" not in text.lower()


def test_launcher_refreshes_new_pth_paths_before_import_verify(
    launcher_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable = tmp_path / "python"
    site_packages = portable / "Lib" / "site-packages"
    fresh_pkg = site_packages / "freshpkg_ovts"
    fresh_pkg.mkdir(parents=True)
    (fresh_pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (site_packages / "ovts_fresh.pth").write_text("freshpkg_ovts\n", encoding="utf-8")

    monkeypatch.setattr(launcher_module, "PORTABLE_DIR", portable)
    monkeypatch.setattr(sys, "path", list(sys.path))
    sys.modules.pop("freshpkg_ovts", None)
    assert launcher_module.verify_required_imports(("freshpkg_ovts",)) == []
    sys.modules.pop("freshpkg_ovts", None)

    # missing_required_modules uses find_spec, so it needs the refreshed paths too.
    monkeypatch.setattr(sys, "path", list(sys.path))
    for entry in list(sys.path):
        if "site-packages" in entry and str(tmp_path) in entry:
            sys.path.remove(entry)
    assert launcher_module.missing_required_modules(("freshpkg_ovts",)) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows .NET Framework csc.exe only")
def test_compiled_launcher_reports_missing_runtime_json_in_lite_layout(
    builder: ModuleType, tmp_path: Path
) -> None:
    csc = builder.find_csc()
    if not csc.is_file():
        pytest.skip("csc.exe not available")
    build_dir = tmp_path / "build"
    icon = builder.generate_icon(build_dir / "openvts-live.ico")
    exe = builder.compile_launcher(
        csc_path=csc,
        icon_path=icon,
        output_path=build_dir / "OpenVTS-Live.exe",
        version="0.1.0",
        build_dir=build_dir,
    )
    lite_root = tmp_path / "OpenVTS-Live-Lite"
    (lite_root / "runtime" / "app").mkdir(parents=True)
    (lite_root / "runtime" / "app" / "launch_app.py").write_text("print(1)\n", encoding="utf-8")
    (lite_root / "runtime" / "app" / "bootstrap_portable.ps1").write_text(
        "# stub\n", encoding="utf-8"
    )
    shutil.copy2(exe, lite_root / "OpenVTS-Live.exe")

    check = subprocess.run(
        [str(lite_root / "OpenVTS-Live.exe"), "--check"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert check.returncode == 1
    lines = [line for line in check.stdout.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["status"] == "not_ready"
    assert payload["ready"] is False
    assert payload["maintenance_needed"] is True
    assert payload["missing_runtime"] is True
    assert payload["portable_python"] is False
    assert payload["layout"] == "packaged"
    assert payload["bootstrap_available"] is True
    assert payload["python_version"] is None
    assert payload["app_version"] == "0.1.0"
    assert payload["python"].endswith(r"runtime\python\python.exe")

    probe = subprocess.run(
        [str(lite_root / "OpenVTS-Live.exe"), "--probe-ready"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert probe.returncode == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows NSIS compiler only")
def test_nsis_lite_installer_compiles_with_local_makensis(
    builder: ModuleType, tmp_path: Path
) -> None:
    makensis = builder.find_makensis()
    if makensis is None:
        pytest.skip("NSIS makensis.exe not installed")
    src = _make_minimal_source_tree(tmp_path)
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
    installer_path = Path(info["path"])
    assert installer_path.name == "NakaLive-Lite-Setup-0.1.0.exe"
    assert installer_path.is_file() and installer_path.stat().st_size > 10000
    # The Lite installer must be far smaller than a full offline bundle.
    assert installer_path.stat().st_size < 2 * 1024 * 1024


def test_bootstrap_ps1_hashes_with_dotnet_without_get_filehash(tmp_path: Path) -> None:
    ps1_path = ROOT / "scripts" / "bootstrap_portable.ps1"
    raw = ps1_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert raw.count(b"\n") == raw.count(b"\r\n")
    text = raw.decode("utf-8-sig")
    assert "Get-FileHash" not in text
    assert "function Get-Sha256Hex {" in text
    assert "[System.Security.Cryptography.SHA256]::Create()" in text
    assert "Get-Sha256Hex -Path $ZipPath" in text

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    assert ps_exe is not None
    helper_script = tmp_path / "sha_helper.ps1"
    helper_script.write_text(
        f"$path = '{ps1_path}'\n"
        "$tokens = $null; $errors = $null\n"
        "$ast = [System.Management.Automation.Language.Parser]::ParseFile("
        "$path, [ref]$tokens, [ref]$errors)\n"
        "if ($errors.Count -gt 0) { throw 'parse errors' }\n"
        "foreach ($fn in $ast.FindAll({ param($node) "
        "$node -is [System.Management.Automation.Language.FunctionDefinitionAst] "
        "-and $node.Name -eq 'Get-Sha256Hex' }, $true)) { Invoke-Expression $fn.Extent.Text }\n"
        "$f = Join-Path $PSScriptRoot 'abc.txt'\n"
        "[System.IO.File]::WriteAllText($f, 'abc')\n"
        "$h = Get-Sha256Hex -Path $f\n"
        "Write-Output $h\n",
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
    assert "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" in result.stdout

