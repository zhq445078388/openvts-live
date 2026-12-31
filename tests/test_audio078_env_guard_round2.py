"""Round-2 regression tests (R1–R8) for the OpenVTS app-private voice environment guard.

All tests are offline fixture-level tests using ``tmp_path`` and ``monkeypatch``.
They do NOT execute real TTS models, GPU drivers, or network downloads.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from openvts_live.storage import moss_nano_assets, storage_policy
from openvts_live.storage import voice_env_guard as veg

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_private_python(install_root: Path) -> Path:
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    return install_valid_private_python(install_root)


def _make_pe_with_exports(machine: int, exports: list[str]) -> bytes:
    """Build a minimal valid PE32/PE32+ DLL image with an export name table."""
    is_pe64 = machine == 0x8664
    e_lfanew = 0x40
    opt_size = 0xF0 if is_pe64 else 0xE0
    sec_rva = 0x1000
    sec_raw = 0x200

    name_rvas: list[int] = []
    names_blob = bytearray()
    names_base_rva = sec_rva + 40 + 4 * len(exports)
    for sym in exports:
        name_rvas.append(names_base_rva + len(names_blob))
        names_blob.extend(sym.encode("ascii") + b"\x00")
    edata = bytearray(40)
    struct.pack_into("<I", edata, 24, len(exports))
    struct.pack_into("<I", edata, 32, sec_rva + 40)
    for rva in name_rvas:
        edata.extend(struct.pack("<I", rva))
    edata.extend(names_blob)

    dos = bytearray(e_lfanew)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, e_lfanew)

    coff = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x2002)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B if is_pe64 else 0x10B)
    dd_offset = 112 if is_pe64 else 96
    struct.pack_into("<I", opt, dd_offset - 4, 16)
    struct.pack_into("<II", opt, dd_offset, sec_rva, len(edata))

    sec_hdr = bytearray(40)
    sec_hdr[0:7] = b".edata\x00"
    struct.pack_into("<IIII", sec_hdr, 8, len(edata), sec_rva, len(edata), sec_raw)

    header = bytes(dos) + b"PE\x00\x00" + coff + bytes(opt) + bytes(sec_hdr)
    return header + b"\x00" * (sec_raw - len(header)) + bytes(edata)


# ---------------------------------------------------------------------------
# R1: Unified private-Python + dependency gate
# ---------------------------------------------------------------------------


def test_r1_tts_tier_runtime_ready_blocks_without_private_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )
    cfg = SimpleNamespace(
        tts_runtime_dir=str(rt_dir),
        tts_qwen_venv_dir="",
        tts_moss_nano_model_dir="",
    )

    # Without private Python under install_root/runtime/python -> blocked!
    ok_missing, reason_missing = tts_tier_runtime_ready("low", cfg, data_dir=data_dir)
    assert ok_missing is False
    assert reason_missing

    # Once private Python exists -> passes!
    _make_private_python(install_root)
    ok_present, reason_present = tts_tier_runtime_ready("low", cfg, data_dir=data_dir)
    assert ok_present is True
    assert reason_present == ""


# ---------------------------------------------------------------------------
# R2: Host + child env sanitization (PYTHONPATH + minimal PATH)
# ---------------------------------------------------------------------------


def test_r2_storage_policy_and_scripts_strip_pythonpath_and_minimize_path(tmp_path: Path) -> None:
    data_dir = tmp_path / "app" / "data"
    paths = storage_policy.resolve_storage_paths(data_dir)
    overrides = storage_policy.storage_env_overrides(paths)
    assert "PYTHONPATH" in storage_policy._REDIRECTING_ENV_KEYS
    assert "PATH" in overrides
    assert overrides["PYTHONNOUSERSITE"] == "1"

    env = {
        "PYTHONPATH": r"C:\polluted",
        "PYTHONHOME": r"C:\bad",
        "PATH": r"C:\Python311;C:\Windows\System32",
    }
    storage_policy.apply_storage_environment(data_dir, env=env)
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert r"C:\Python311" not in env.get("PATH", "")

    launch_text = (REPO_ROOT / "scripts" / "launch_app.py").read_text(encoding="utf-8")
    assert '"PYTHONPATH"' in launch_text
    assert "_minimal_system_path" in launch_text

    ps_common = (REPO_ROOT / "scripts" / "storage_common.ps1").read_text(encoding="utf-8")
    assert "PYTHONPATH" in ps_common
    sanitized = veg.sanitize_dependency_env(
        data_dir,
        env={
            "USERPROFILE": r"C:\Users\decoy",
            "HOME": r"C:\Users\decoy",
            "APPDATA": r"C:\Users\decoy\AppData\Roaming",
            "LOCALAPPDATA": r"C:\Users\decoy\AppData\Local",
            "PATH": r"C:\poison\bin;C:\Windows\System32",
            "PYTHONPATH": r"C:\poison\py",
        },
    )
    assert sanitized["USERPROFILE"].startswith(str(data_dir.resolve()))
    assert sanitized["HOME"].startswith(str(data_dir.resolve()))
    assert sanitized["APPDATA"].startswith(str(data_dir.resolve()))
    assert sanitized["LOCALAPPDATA"].startswith(str(data_dir.resolve()))
    assert "decoy" not in sanitized["NLTK_DATA"]
    assert r"C:\poison" not in sanitized["PATH"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell env probe")
def test_r2_storage_common_ps_sanitizes_child_env(tmp_path: Path) -> None:
    shell = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not shell:
        pytest.skip("PowerShell unavailable")
    script = tmp_path / "probe.ps1"
    script.write_text(
        "$ErrorActionPreference='Stop'\n"
        f". '{REPO_ROOT / 'scripts' / 'storage_common.ps1'}'\n"
        "$env:PYTHONPATH='C:\\poison\\py'\n"
        "$env:PATH='C:\\poison\\bin;C:\\Windows\\System32'\n"
        "$null = Initialize-OpenVtsStorage -DataRoot "
        f"'{tmp_path / 'data'}' -Purpose 'test' -SkipSpaceCheck\n"
        "Write-Output (([ordered]@{pythonpath=[bool]$env:PYTHONPATH; "
        "path=$env:PATH; nouser=$env:PYTHONNOUSERSITE}) | ConvertTo-Json -Compress)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["pythonpath"] is False
    assert r"C:\poison" not in payload["path"]
    assert payload["nouser"] == "1"


def test_r2_indextts25_env_sanitized(tmp_path: Path) -> None:
    from openvts_live.tts.indextts25_engine import _build_isolated_env

    bin_dir = tmp_path / "indextts25" / "bin"
    bin_dir.mkdir(parents=True)
    private_tmp = tmp_path / "data" / "temp" / "indextts25"
    private_tmp.mkdir(parents=True)

    env = _build_isolated_env(bin_dir, private_tmp, backend="cpu")
    assert env.get("HF_HUB_OFFLINE") == "1"
    assert env.get("TRANSFORMERS_OFFLINE") == "1"
    assert env.get("GGML_VK_VISIBLE_DEVICES") == ""
    assert Path(env["TEMP"]) == private_tmp.resolve()
    assert Path(env["TMP"]) == private_tmp.resolve()


def test_r2_poison_pythonpath_marker_not_triggered(tmp_path: Path) -> None:
    poison = tmp_path / "poison_py"
    (poison / "openvts_live").mkdir(parents=True)
    (poison / "openvts_live" / "__init__.py").write_text(
        "__version__ = '9.9.9-poison'\n", encoding="utf-8"
    )
    marker = tmp_path / "poison_marker.txt"
    (poison / "sitecustomize.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('poisoned', encoding='utf-8')\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "app" / "data"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(poison)
    env["PATH"] = str(poison) + os.pathsep + env.get("PATH", "")
    storage_policy.apply_storage_environment(data_dir, env=env)
    assert "PYTHONPATH" not in env
    proc = subprocess.run(
        [sys.executable, "-c", "import openvts_live; print(openvts_live.__version__)"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "9.9.9-poison" not in proc.stdout
    assert not marker.exists()


def test_r2_install_dialog_and_launcher_child_env_sanitized(tmp_path: Path) -> None:
    import threading

    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    _make_private_python(install_root)
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe="",
        cancel_event=threading.Event(),
        tier="low",
        data_root=str(data_dir),
    )
    child_env = worker._source_env_for_child(
        {
            "PYTHONPATH": r"C:\poison\py",
            "PYTHONHOME": r"C:\poison\home",
            "PATH": r"C:\poison\bin;C:\Windows\System32",
        }
    )
    assert "PYTHONPATH" not in child_env
    assert "PYTHONHOME" not in child_env
    assert child_env["PYTHONNOUSERSITE"] == "1"
    assert r"C:\poison\bin" not in child_env.get("PATH", "")

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "launch_app_round2", REPO_ROOT / "scripts" / "launch_app.py"
    )
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher_data = tmp_path / "launcher_app" / "data"
    before_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = r"C:\poison\py"
    undo = launcher.apply_storage_environment(launcher_data, create=True)
    try:
        assert "PYTHONPATH" not in os.environ
        assert r"C:\poison" not in os.environ.get("PATH", "")
        assert os.environ.get("PYTHONNOUSERSITE") == "1"
    finally:
        launcher.restore_storage_environment(undo)
        if before_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = before_pythonpath


# ---------------------------------------------------------------------------
# R3: MeloTTS non-editable + module origin validation
# ---------------------------------------------------------------------------


def test_r3_bootstrap_voicelab_no_editable_and_probe_rejects_external_origin(
    tmp_path: Path,
) -> None:
    script_text = (REPO_ROOT / "scripts" / "bootstrap_voicelab.ps1").read_text(encoding="utf-8-sig")
    # 0.7.8: legacy OpenVoice / MeloTTS bootstrap is retired and must not install GitHub archives.
    assert "removed = $true" in script_text
    assert "myshell-ai/OpenVoice" not in script_text
    assert "myshell-ai/MeloTTS" not in script_text

    allowed_root = tmp_path / "app"
    external_dir = tmp_path / "outside_dev_tree"
    mod_file = external_dir / "fake_ext_mod.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text("VALUE = 1\n", encoding="utf-8")

    # A module discovered outside allowed_module_root must fail origin validation.
    res_bad = veg.probe_python_runtime(
        sys.executable,
        ["openvts_live"],
        data_dir=allowed_root / "data",
        allowed_module_root=allowed_root,
        timeout=15.0,
    )
    assert res_bad["ok"] is False
    assert res_bad["origin_errors"]

    # Module resolved inside allowed_module_root must pass.
    inside_dir = allowed_root / "data" / "tts_runtime" / "src"
    inside_mod = inside_dir / "fake_in_mod.py"
    inside_mod.parent.mkdir(parents=True)
    inside_mod.write_text("VALUE = 2\n", encoding="utf-8")

    res_ok = veg.probe_python_runtime(
        sys.executable,
        ["fake_in_mod"],
        data_dir=allowed_root / "data",
        extra_sys_path=[inside_dir],
        allowed_module_root=allowed_root,
        timeout=15.0,
    )
    assert res_ok["ok"] is True
    assert not res_ok["origin_errors"]


def test_r3_refresh_rejects_existing_and_deleted_external_editable_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib
    import importlib.util

    from openvts_live.tts import voicemixer_engine as ve

    app = tmp_path / "app"
    rt = app / "data" / "tts_runtime"
    old = tmp_path / "old_dev_melotts"
    for base, pkg in ((rt / "src" / "MeloTTS", "melo"), (rt / "src" / "OpenVoice", "openvoice")):
        (base / pkg).mkdir(parents=True)
        (base / pkg / "__init__.py").write_text("# current private\n", encoding="utf-8")
    (old / "melo").mkdir(parents=True)
    (old / "melo" / "__init__.py").write_text("# stale external\n", encoding="utf-8")

    class _FakeEditableFinder:
        MAPPING = {"melo": str(old / "melo")}

        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            _ = path, target
            if fullname == "melo":
                return importlib.util.spec_from_file_location(
                    "melo",
                    old / "melo" / "__init__.py",
                    submodule_search_locations=[str(old / "melo")],
                )
            return None

    finder = _FakeEditableFinder()
    old_sys_path = list(sys.path)
    old_meta = list(sys.meta_path)
    saved_modules = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "melo" or k.startswith("melo.") or k == "openvoice" or k.startswith("openvoice.")
    }
    sys.meta_path.insert(0, finder)
    try:
        # 0.7.8: vendor/voice-mixer and OpenVoice/MeloTTS are removed;
        # refresh_voicelab_import_paths is a safe no-op that never injects
        # legacy MeloTTS/OpenVoice directories or imports those packages.
        ve.refresh_voicelab_import_paths(rt)
        assert str(rt / "src" / "MeloTTS") not in sys.path
        assert str(rt / "src" / "OpenVoice") not in sys.path
        assert "melo" not in sys.modules
        assert "openvoice" not in sys.modules
        ok, missing = ve.has_voicelab_python_deps(rt)
        assert ok is False
        assert "openvoice_v2_removed" in missing

        # Deleting the old external directory must not break the retired stub.
        shutil.rmtree(old)
        ve.refresh_voicelab_import_paths(rt)
        ok2, missing2 = ve.has_voicelab_python_deps(rt)
        assert ok2 is False
        assert "openvoice_v2_removed" in missing2
    finally:
        sys.path[:] = old_sys_path
        sys.meta_path[:] = old_meta
        for k in list(sys.modules):
            if (
                k == "melo"
                or k.startswith("melo.")
                or k == "openvoice"
                or k.startswith("openvoice.")
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        importlib.invalidate_caches()


# ---------------------------------------------------------------------------
# R4: NLTK private-only check & verify_deps=True
# ---------------------------------------------------------------------------


def test_r4_private_nltk_check_and_voicelab_verify_deps(tmp_path: Path) -> None:
    from openvts_live.storage.model_downloader import voicelab_runtime_status

    rt = tmp_path / "tts_runtime"
    (rt / "checkpoints" / "converter").mkdir(parents=True)
    (rt / "checkpoints" / "converter" / "config.json").write_text("{}", encoding="utf-8")
    (rt / "checkpoints" / "converter" / "checkpoint.pth").write_bytes(b"ckpt")
    (rt / ".voicelab_ready.json").write_text(
        json.dumps({"ready": True, "python_exe": "runtime/python/python.exe"}),
        encoding="utf-8",
    )

    nltk_missing = veg.check_private_nltk_data(rt)
    assert nltk_missing["ready"] is False
    assert "corpora/cmudict" in nltk_missing["missing"]

    # With verify_deps=True, missing private NLTK/deps must block ready even with stamp.
    st_strict = voicelab_runtime_status(rt, verify_deps=True)
    assert st_strict["ready"] is False

    # Populate private nltk_data -> check_private_nltk_data passes.
    (rt / "nltk_data" / "corpora" / "cmudict").mkdir(parents=True)
    (rt / "nltk_data" / "corpora" / "cmudict" / "cmudict.dict").write_text("a", encoding="utf-8")
    (rt / "nltk_data" / "taggers" / "averaged_perceptron_tagger").mkdir(parents=True)
    (
        rt / "nltk_data" / "taggers" / "averaged_perceptron_tagger" / "tagger.pickle"
    ).write_bytes(b"x")
    (rt / "nltk_data" / "taggers" / "averaged_perceptron_tagger_eng").mkdir(parents=True)
    (
        rt / "nltk_data" / "taggers" / "averaged_perceptron_tagger_eng" / "tagger.pickle"
    ).write_bytes(b"x")
    nltk_ok = veg.check_private_nltk_data(rt)
    assert nltk_ok["ready"] is True
    assert nltk_ok["missing"] == []


def test_r4_engine_uses_only_private_nltk_and_blocks_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts import voicemixer_engine as ve

    runtime = tmp_path / "app" / "data" / "tts_runtime"
    runtime.mkdir(parents=True)
    # 0.7.8: OpenVoiceMixerTTSEngine is a retired stub and never imports vendor/voice-mixer.
    engine = ve.OpenVoiceMixerTTSEngine(runtime_dir=runtime)
    assert engine.is_real_model_ready() is False
    status = engine.runtime_status()
    assert status["ready"] is False
    assert status["removed"] is True
    synth = engine.synthesize("你好")
    assert synth.samples.size == 0
    assert "已移除" in (synth.blend_fallback_reason or "")


# ---------------------------------------------------------------------------
# R5: Configured runtime path unified & no auto-create external missing path
# ---------------------------------------------------------------------------


def test_r5_resolve_voice_runtime_dir_and_no_autocreate_external_missing(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    data_dir.mkdir(parents=True)
    missing_ext = tmp_path / "external_drive" / "custom_tts_runtime"
    cfg = SimpleNamespace(tts_runtime_dir=str(missing_ext))

    meta = veg.resolve_voice_runtime_dir(data_dir, audio_config=cfg, install_root=install_root)
    assert Path(meta["path"]) == missing_ext.resolve()
    assert meta["inside_install_root"] is False
    assert meta["configured_missing"] is True

    rep = veg.repair_voice_environment(data_dir, audio_config=cfg, install_root=install_root)
    assert not missing_ext.exists()
    assert rep["manifest_repaired"] is False
    assert rep["repaired"] is False
    assert rep["migration_hint"]


# ---------------------------------------------------------------------------
# R6: Real deps slots wired to MOSS-TTS-Nano & honest repair semantics
# ---------------------------------------------------------------------------


def test_r6_moss_nano_slot_activation_and_honest_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    # Without active slot, moss_nano_root_dir falls back to legacy <rt>/moss_nano.
    assert moss_nano_assets.moss_nano_root_dir(rt_dir) == rt_dir / "moss_nano"

    # Activate a real slot under <rt>/deps/moss_tts_nano/<arch>-<backend>-<fp>/.
    slot_dir = veg.resolve_runtime_component_slot(
        rt_dir,
        moss_nano_assets.MOSS_NANO_COMPONENT_ID,
        version="test-v1",
        arch="x64",
        backend="cpu",
        sha256="fp32-test",
        create=True,
    )
    payload = veg.component_slot_payload_dir(slot_dir)
    payload.mkdir(parents=True, exist_ok=True)
    (payload / "model.onnx").write_bytes(b"onnx-stub")
    fp = veg.component_fingerprint(
        version="test-v1", arch="x64", backend="cpu", sha256="fp32-test"
    )
    veg.activate_component_slot(
        rt_dir,
        moss_nano_assets.MOSS_NANO_COMPONENT_ID,
        slot_dir,
        fingerprint=fp,
        arch="x64",
        backend="cpu",
        version="test-v1",
        metadata={"payload_files": ["model.onnx"]},
    )

    assert moss_nano_assets.moss_nano_root_dir(rt_dir) == payload
    discovered = veg.discover_runtime_dep_slots(rt_dir)
    assert any(
        entry["component_id"] == moss_nano_assets.MOSS_NANO_COMPONENT_ID
        and entry["relative_path"].endswith("payload")
        for entry in discovered
    )

    # Honest repair semantics: when a tier passes -> repaired=True, status=pass.
    _make_private_python(install_root)
    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "weights_ready": True,
            "code_ready": True,
            "python_exe": "python.exe",
        },
    )
    monkeypatch.setattr(
        veg,
        "_safe_call_moss_status",
        lambda _rt, audio_config=None: {
            "ready": True,
            "ep": {
                "has_cuda": True,
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            },
        },
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )
    rep_pass = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert rep_pass["manifest_repaired"] is True
    assert rep_pass["environment_repaired"] is True
    assert rep_pass["repaired"] is True
    assert rep_pass["status"] == veg.STATUS_PASS


def test_r6_moss_nano_real_import_uses_deps_slot_and_reuses_same_fingerprint(
    tmp_path: Path,
) -> None:
    rt = tmp_path / "app" / "data" / "tts_runtime"
    src = tmp_path / "moss_src"
    (src / moss_nano_assets.MOSS_NANO_TTS_DIRNAME).mkdir(parents=True)
    payload = b"moss-meta-v1"
    (src / moss_nano_assets.MOSS_NANO_TTS_DIRNAME / "meta.json").write_bytes(payload)
    import hashlib

    sha = hashlib.sha256(payload).hexdigest()
    specs = (
        moss_nano_assets.MossNanoFileSpec(
            subdir=moss_nano_assets.MOSS_NANO_TTS_DIRNAME,
            filename="meta.json",
            repo_id="repo/tts",
            revision="rev1",
            size_bytes=len(payload),
            sha256=sha,
            required_for_live=True,
            required_for_encode=False,
        ),
    )
    first = moss_nano_assets.import_moss_nano_from_local(src, rt, file_specs=specs)
    second = moss_nano_assets.import_moss_nano_from_local(src, rt, file_specs=specs)
    assert first["model_dir"] == second["model_dir"]
    model_rel = Path(first["model_dir"]).as_posix()
    assert "/deps/" in model_rel and moss_nano_assets.MOSS_NANO_COMPONENT_ID in model_rel
    assert first["slot"] is not None
    assert moss_nano_assets.moss_nano_runtime_status(rt)["model_dir"] == first["model_dir"]


# ---------------------------------------------------------------------------
# R7: Static PE export validation & off-by-default 16 kHz reference copy
# ---------------------------------------------------------------------------


def test_r7_static_pe_soxr_validation_rejects_fake_and_accepts_valid_as_unverified(
    tmp_path: Path,
) -> None:
    rt = tmp_path / "audio_cpp"
    rt.mkdir(parents=True)
    # Minimal valid x64 runtime exe
    exe_bytes = _make_pe_with_exports(0x8664, [])
    (rt / "audiocpp_server.exe").write_bytes(exe_bytes)

    # 1. Zero-byte soxr.dll -> DEGRADED
    dll = rt / "soxr.dll"
    dll.write_bytes(b"")
    r_zero = veg.probe_audio_cpp_resampler(rt)
    assert r_zero["status"] == veg.STATUS_DEGRADED
    assert r_zero["soxr_exports_valid"] is False

    # 2. Renamed x64 DLL without soxr_* exports -> DEGRADED
    dll.write_bytes(_make_pe_with_exports(0x8664, ["other_export_fn"]))
    r_fake = veg.probe_audio_cpp_resampler(rt)
    assert r_fake["status"] == veg.STATUS_DEGRADED
    assert r_fake["soxr_exports_valid"] is False
    assert r_fake["soxr_missing_exports"]

    # 3. x86 DLL even with exports -> DEGRADED
    dll.write_bytes(_make_pe_with_exports(0x014C, list(veg._REQUIRED_SOXR_EXPORTS)))
    r_x86 = veg.probe_audio_cpp_resampler(rt)
    assert r_x86["status"] == veg.STATUS_DEGRADED

    # 4. Valid x64 DLL with all 5 required soxr_* exports -> UNVERIFIED (never PASS)
    dll.write_bytes(_make_pe_with_exports(0x8664, list(veg._REQUIRED_SOXR_EXPORTS)))
    r_ok = veg.probe_audio_cpp_resampler(rt)
    assert r_ok["status"] == veg.STATUS_UNVERIFIED
    assert r_ok["status"] != veg.STATUS_PASS
    assert r_ok["soxr_exports_valid"] is True

    rt16 = tmp_path / "audio_cpp_16k"
    rt16.mkdir()
    (rt16 / "audiocpp_server.exe").write_bytes(_make_pe_with_exports(0x8664, []))
    r_16k = veg.probe_audio_cpp_resampler(
        rt16, reference_rate_hz=16000, encoder_rate_hz=16000
    )
    assert r_16k["resampling_required"] is False
    assert r_16k["status"] == veg.STATUS_UNVERIFIED


def test_r7_prepare_voxcpm16k_reference_copy_preserves_original(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")

    src = tmp_path / "ref_24k.wav"
    dst = tmp_path / "ref_16k.wav"
    samples = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(2400) / 24000.0)).astype(np.float32)
    sf.write(str(src), samples, 24000, subtype="PCM_16")
    orig_bytes = src.read_bytes()

    info = veg.prepare_voxcpm16k_reference_copy(src, dst)
    assert info["target_sr"] == 16000
    assert dst.is_file()
    out_data, out_sr = sf.read(str(dst))
    assert out_sr == 16000
    assert len(out_data) > 0
    # Original 24 kHz reference WAV must remain byte-for-byte untouched.
    assert src.read_bytes() == orig_bytes


# ---------------------------------------------------------------------------
# R8: Portable relative stamps & build_windows_release Scripts removal
# ---------------------------------------------------------------------------


def test_r8_repair_refreshes_stale_stamps_and_release_trims_scripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    vl_stamp = rt_dir / ".voicelab_ready.json"
    vl_stamp.write_text(
        json.dumps(
            {
                "ready": True,
                "python_exe": r"Z:\OldMachine\runtime\python\python.exe",
                "checkpoints_dir": r"Z:\OldMachine\data\tts_runtime\checkpoints",
                "hf_home": r"Z:\OldMachine\data\tts_runtime\hf_cache",
                "nltk_data": r"Z:\OldMachine\data\tts_runtime\nltk_data",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        veg, "_safe_call_moss_status", lambda _rt, audio_config=None: {"ready": False}
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(veg, "_safe_call_cosyvoice3_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg, "_safe_call_indextts25_status", lambda _rt, audio_config=None: {"ready": False}
    )

    rep = veg.repair_voice_environment(data_dir, install_root=install_root)
    assert "refreshed_voicelab_stamp" in rep["actions"]

    vl_after = json.loads(vl_stamp.read_text(encoding="utf-8"))
    assert not os.path.isabs(vl_after["checkpoints_dir"])
    assert not os.path.isabs(vl_after["hf_home"])
    assert not os.path.isabs(vl_after["nltk_data"])

    # Verify build_windows_release trims runtime/python/Scripts.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_windows_release", REPO_ROOT / "scripts" / "build_windows_release.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.should_trim("Scripts/pip.exe") is True
    assert mod.should_trim("Scripts") is True
