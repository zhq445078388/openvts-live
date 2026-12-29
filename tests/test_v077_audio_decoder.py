"""Isolated regressions for the v0.7.7 main-Python AAC/M4A decoder repair."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import threading
import time
import types
import venv
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog

from openvts_live.storage import audio_decoder as audio_decoder_mod
from openvts_live.storage.download_sources import (
    DownloadSourceSelection,
    read_saved_source_selection,
    save_source_selection,
    select_pypi_indexes,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts import reference_import as ref_mod
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine
from openvts_live.ui.widgets import voice_picker as vp_mod

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _pump(app: QApplication, predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _make_repo(tmp_path: Path) -> AssetRepository:
    return AssetRepository(base_dir=tmp_path / "data")


def _make_wav(
    path: Path,
    *,
    sample_rate: int = 24000,
    duration: float = 0.2,
    channels: int = 1,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    time_axis = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    mono = (0.2 * np.sin(2.0 * np.pi * 320.0 * time_axis)).astype(np.float32)
    if channels > 1:
        mono = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    pcm16 = (mono * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())
    return path


def _install_picker(monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]]) -> None:
    queue = list(results)

    class _Picker:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def exec(self) -> int:
            return int(QDialog.DialogCode.Accepted if queue else QDialog.DialogCode.Rejected)

        def selected_source(self) -> dict[str, Any] | None:
            return queue.pop(0) if queue else None

    monkeypatch.setattr(vp_mod, "TrackVoicePickerDialog", _Picker)


def _file_source(path: Path) -> dict[str, Any]:
    return {
        "source_type": vp_mod.VoiceTrackSourceType.FILES,
        "voice_id": None,
        "file_paths": [str(path)],
        "label": path.name,
    }


def _make_isolated_python(tmp_path: Path) -> Path:
    venv_dir = tmp_path / "isolated decoder venv"
    venv.create(venv_dir, with_pip=False, symlinks=False)
    if os.name == "nt":
        python_exe = venv_dir / "Scripts" / "python.exe"
    else:
        python_exe = venv_dir / "bin" / "python"
    assert python_exe.is_file()
    return python_exe


def _write_fake_av(
    site: Path,
    *,
    version: str = "12.3.0",
    broken: bool = False,
    missing_resampler: bool = False,
    missing_codec: bool = False,
) -> Path:
    av_dir = site / "av"
    (av_dir / "audio").mkdir(parents=True, exist_ok=True)
    init_source = (
        "raise ImportError('PyAV native decoder failed to load')\n"
        if broken
        else (
            f"__version__ = {version!r}\n"
            "from . import codec\n"
            "class AudioFrame:\n"
            "    def __init__(self, format='s16', layout='mono', samples=0):\n"
            "        self.format = format\n"
            "        self.layout = layout\n"
            "        self.samples = samples\n"
            "        self.sample_rate = 0\n"
            "def open(*_args, **_kwargs):\n"
            "    raise RuntimeError('stub open')\n"
        )
    )
    (av_dir / "__init__.py").write_text(init_source, encoding="utf-8")
    (av_dir / "audio" / "__init__.py").write_text("", encoding="utf-8")
    resampler_source = (
        "raise ImportError('resampler unavailable')\n"
        if missing_resampler
        else (
            "class AudioResampler:\n"
            "    def __init__(self, format='s16', layout='mono', rate=24000):\n"
            "        self.format = format\n"
            "        self.layout = layout\n"
            "        self.rate = rate\n"
            "    def resample(self, frame):\n"
            "        return [] if frame is None else [frame]\n"
        )
    )
    (av_dir / "audio" / "resampler.py").write_text(resampler_source, encoding="utf-8")
    codec_source = (
        "raise RuntimeError('AAC decoder unavailable')\n"
        if missing_codec
        else (
            "class Codec:\n"
            "    def __init__(self, name, mode):\n"
            "        self.name = name\n"
            "        self.mode = mode\n"
        )
    )
    (av_dir / "codec.py").write_text(codec_source, encoding="utf-8")
    return site


def _load_launch_app(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / "launch_app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_probe_audio_decoder_performs_real_availability_checks(tmp_path: Path) -> None:
    python_exe = _make_isolated_python(tmp_path)
    base_env = dict(os.environ)
    base_env.pop("PYTHONPATH", None)

    missing = audio_decoder_mod.probe_audio_decoder(python_exe, env=base_env)
    assert missing.ready is False
    assert "av" in missing.error

    ready_site = _write_fake_av(tmp_path / "ready site", version="12.3.0")
    ready = audio_decoder_mod.probe_audio_decoder(
        python_exe, env={**base_env, "PYTHONPATH": str(ready_site)}
    )
    assert ready.ready is True
    assert ready.version == "12.3.0"
    assert ready.error == ""

    old_site = _write_fake_av(tmp_path / "old site", version="11.9.0")
    old = audio_decoder_mod.probe_audio_decoder(
        python_exe, env={**base_env, "PYTHONPATH": str(old_site)}
    )
    assert old.ready is False
    assert old.version == "11.9.0"
    assert "12.0.0" in old.error

    broken_site = _write_fake_av(tmp_path / "broken site", broken=True)
    broken = audio_decoder_mod.probe_audio_decoder(
        python_exe, env={**base_env, "PYTHONPATH": str(broken_site)}
    )
    assert broken.ready is False
    assert "PyAV native decoder failed" in broken.error

    no_resampler_site = _write_fake_av(
        tmp_path / "no resampler site", missing_resampler=True
    )
    no_resampler = audio_decoder_mod.probe_audio_decoder(
        python_exe, env={**base_env, "PYTHONPATH": str(no_resampler_site)}
    )
    assert no_resampler.ready is False
    assert "resampler" in no_resampler.error.lower()

    no_codec_site = _write_fake_av(tmp_path / "no codec site", missing_codec=True)
    no_codec = audio_decoder_mod.probe_audio_decoder(
        python_exe, env={**base_env, "PYTHONPATH": str(no_codec_site)}
    )
    assert no_codec.ready is False
    assert "aac decoder" in no_codec.error.lower()


def test_select_pypi_indexes_respects_custom_env_and_mirror_modes(
    tmp_path: Path,
) -> None:
    custom = DownloadSourceSelection(
        mode="custom",
        custom_kind="pypi",
        custom_url="https://packages.example/simple/",
    )
    assert select_pypi_indexes(custom, env={}) == ["https://packages.example/simple/"]
    assert select_pypi_indexes(
        env={"OPENVTS_PIP_INDEX": "https://env.example/simple/"}
    ) == ["https://env.example/simple/"]

    cn = select_pypi_indexes(DownloadSourceSelection(mode="cn"), env={})
    assert cn[0] == "https://pypi.tuna.tsinghua.edu.cn/simple"
    assert cn[-1] == "https://pypi.org/simple"

    official_first = select_pypi_indexes(
        DownloadSourceSelection(mode="auto"),
        env={},
        probe_fn=lambda _url: True,
    )
    assert official_first[0] == "https://pypi.org/simple"

    cn_first = select_pypi_indexes(
        DownloadSourceSelection(mode="auto"),
        env={},
        probe_fn=lambda _url: False,
    )
    assert cn_first[0] == "https://pypi.tuna.tsinghua.edu.cn/simple"
    assert cn_first[-1] == "https://pypi.org/simple"

    with pytest.raises(ValueError):
        select_pypi_indexes(
            DownloadSourceSelection(
                mode="custom",
                custom_kind="pypi",
                custom_url="http://localhost:8000/simple",
            ).normalized(),
            env={},
        )

    assert select_pypi_indexes(env={"OPENVTS_MIRROR_MODE": "cn"})[0] == (
        "https://pypi.tuna.tsinghua.edu.cn/simple"
    )
    save_source_selection(
        tmp_path,
        DownloadSourceSelection(
            mode="custom",
            custom_kind="pypi",
            custom_url="https://saved.example/simple/",
        ),
    )
    saved = read_saved_source_selection(tmp_path, env={})
    assert select_pypi_indexes(saved, env={}) == ["https://saved.example/simple/"]


def test_repair_audio_decoder_custom_source_force_reinstalls_and_verifies(
    tmp_path: Path,
) -> None:
    custom_url = "https://custom.example/simple/"
    probes = iter(
        [
            audio_decoder_mod.AudioDecoderStatus(False, error="No module named 'av'"),
            audio_decoder_mod.AudioDecoderStatus(False, error="ImportError: broken DLL"),
            audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0"),
        ]
    )
    commands: list[list[str]] = []
    progress: list[tuple[str, float | None, str]] = []

    def fake_probe(*_args: Any, **_kwargs: Any) -> audio_decoder_mod.AudioDecoderStatus:
        return next(probes)

    def fake_run(command: list[str], **_kwargs: Any) -> tuple[int, str]:
        commands.append(list(command))
        return 0, "Successfully installed av-12.3.0"

    status = audio_decoder_mod.repair_audio_decoder(
        tmp_path,
        python_executable=sys.executable,
        source_selection=DownloadSourceSelection(
            mode="custom", custom_kind="pypi", custom_url=custom_url
        ),
        env={"OPENVTS_PIP_INDEX": ""},
        progress=lambda stage, fraction, detail: progress.append((stage, fraction, detail)),
        probe_fn=fake_probe,
        run_fn=fake_run,
        total_timeout=60.0,
    )

    assert status.ready is True
    assert status.repaired is True
    assert status.version == "12.3.0"
    assert status.source == custom_url
    assert len(commands) == 2
    for command in commands:
        assert command[0] == audio_decoder_mod.resolve_console_python_executable(sys.executable)
        assert command[command.index("--index-url") + 1] == custom_url
        assert "--no-deps" in command
        assert command[-1] == "av>=12.0.0"
        assert not any(
            token in {"torch", "torchaudio", "librosa", "soundfile"} for token in command
        )
    assert "--force-reinstall" not in commands[0]
    assert "--force-reinstall" in commands[1]
    stages = [stage for stage, _, _ in progress]
    assert "source" in stages
    assert "verify" in stages
    assert "retry" in stages
    assert stages[-1] == "done"


def test_repair_custom_source_failure_has_no_fallback_and_redacts_url(
    tmp_path: Path,
) -> None:
    secret_url = "https://custom.example/simple/?token=topsecret123"
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: Any) -> tuple[int, str]:
        commands.append(list(command))
        return (
            1,
            "ERROR: THOROUGH HASH MISMATCH: "
            "https://custom.example/simple/?token=topsecret123",
        )

    with pytest.raises(audio_decoder_mod.AudioDecoderInstallError) as exc_info:
        audio_decoder_mod.repair_audio_decoder(
            tmp_path,
            python_executable=sys.executable,
            source_selection=DownloadSourceSelection(
                mode="custom", custom_kind="pypi", custom_url=secret_url
            ),
            env={"OPENVTS_PIP_INDEX": ""},
            probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(
                False, error="No module named 'av'"
            ),
            run_fn=fake_run,
            total_timeout=60.0,
        )

    assert len(commands) == 1
    assert "topsecret123" not in str(exc_info.value)
    assert "topsecret123" not in exc_info.value.user_message
    assert "topsecret123" not in exc_info.value.technical_detail
    assert "hash mismatch" in exc_info.value.technical_detail.lower()
    assert "custom.example" in exc_info.value.technical_detail


def test_repair_mirror_fallback_reports_sources_and_does_not_accept_failed_install(
    tmp_path: Path,
) -> None:
    custom_selection = DownloadSourceSelection(mode="cn")
    indexes = select_pypi_indexes(custom_selection, env={})
    calls = 0
    commands: list[list[str]] = []
    progress: list[tuple[str, float | None, str]] = []
    probes = iter(
        [
            audio_decoder_mod.AudioDecoderStatus(False, error="No module named 'av'"),
            audio_decoder_mod.AudioDecoderStatus(True, version="12.4.0"),
        ]
    )

    def fake_run(command: list[str], **_kwargs: Any) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        commands.append(list(command))
        if calls == 1:
            return 1, "ERROR: THOROUGH HASH MISMATCH for wheel"
        return 0, "Successfully installed av-12.4.0"

    status = audio_decoder_mod.repair_audio_decoder(
        tmp_path,
        python_executable=sys.executable,
        source_selection=custom_selection,
        env={"OPENVTS_PIP_INDEX": ""},
        progress=lambda stage, fraction, detail: progress.append((stage, fraction, detail)),
        probe_fn=lambda *_a, **_k: next(probes),
        run_fn=fake_run,
        total_timeout=60.0,
    )

    assert status.ready is True
    assert status.source == indexes[1]
    assert len(commands) == 2
    assert commands[0][commands[0].index("--index-url") + 1] == indexes[0]
    assert commands[1][commands[1].index("--index-url") + 1] == indexes[1]
    details = [detail for _, _, detail in progress]
    assert any("1/" in detail for detail in details)
    assert any("2/" in detail for detail in details)
    assert any("下载源不可用" in detail for detail in details)


def test_ensure_audio_decoder_offline_skip_and_local_offline_pip_config(
    tmp_path: Path,
) -> None:
    missing = audio_decoder_mod.AudioDecoderStatus(False, error="No module named 'av'")
    pip_calls: list[list[str]] = []
    reachability_calls: list[str] = []
    progress: list[tuple[str, float | None, str]] = []

    skipped = audio_decoder_mod.ensure_audio_decoder_best_effort(
        tmp_path,
        python_executable=sys.executable,
        probe_fn=lambda *_a, **_k: missing,
        reachability_fn=lambda url: reachability_calls.append(url) or False,
        run_fn=lambda command, **_kwargs: pip_calls.append(list(command)) or (0, "ok"),
    )
    assert skipped.ready is False
    assert "不可达" in skipped.error
    assert reachability_calls and pip_calls == []

    probes = iter(
        [
            missing,
            missing,
            audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0"),
        ]
    )

    def fake_run(command: list[str], **_kwargs: Any) -> tuple[int, str]:
        pip_calls.append(list(command))
        return 0, "Successfully installed av-12.3.0"

    local = audio_decoder_mod.ensure_audio_decoder_best_effort(
        tmp_path,
        python_executable=sys.executable,
        env={"PIP_NO_INDEX": "1", "PIP_FIND_LINKS": str(tmp_path / "wheelhouse")},
        progress=lambda stage, fraction, detail: progress.append(
            (stage, fraction, detail)
        ),
        probe_fn=lambda *_a, **_k: next(probes),
        reachability_fn=lambda _url: pytest.fail("offline pip config must bypass reachability"),
        run_fn=fake_run,
        auto_filter_sources=True,
    )
    assert local.ready is True
    assert local.repaired is True
    assert len(pip_calls) == 1
    assert "--no-index" in pip_calls[0]
    offline_details = [detail for _, _, detail in progress if "离线" in detail]
    assert offline_details and "不访问网络" in offline_details[0]
    assert not any("pypi.org" in detail for _, _, detail in progress)


def _install_failing_decoder_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("decoder fallback failed")

    fake_av = types.ModuleType("av")
    fake_av.open = _fail  # type: ignore[attr-defined]
    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = _fail  # type: ignore[attr-defined]
    fake_ta = types.ModuleType("torchaudio")
    fake_ta.load = _fail  # type: ignore[attr-defined]
    fake_lr = types.ModuleType("librosa")
    fake_lr.load = _fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.setitem(sys.modules, "librosa", fake_lr)


def test_transcode_distinguishes_missing_decoder_from_unreadable_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_failing_decoder_modules(monkeypatch)
    source = tmp_path / "冰云云.m4a"
    source.write_bytes(b"not-valid-m4a")
    monkeypatch.setattr(
        audio_decoder_mod,
        "probe_audio_decoder",
        lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(
            False, error="ModuleNotFoundError: No module named 'av'"
        ),
    )
    with pytest.raises(audio_decoder_mod.AudioDecoderUnavailableError) as missing_info:
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav(
            source, tmp_path / "missing.wav", target_sr=24000
        )
    missing = missing_info.value
    assert isinstance(missing, RuntimeError)
    assert "无法解码参考音频文件" in str(missing)
    assert ".m4a" in str(missing)
    assert ".wav" in str(missing)
    assert "重新检查 / 修复" in str(missing)
    assert "缺少音频解码组件" in missing.user_message
    assert "decoder fallback failed" in missing.technical_detail
    assert not (tmp_path / "missing.wav").exists()

    monkeypatch.setattr(
        audio_decoder_mod,
        "probe_audio_decoder",
        lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0"),
    )
    with pytest.raises(audio_decoder_mod.AudioFileDecodeError) as file_info:
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav(
            source, tmp_path / "file.wav", target_sr=24000
        )
    file_error = file_info.value
    assert "无法读取" in file_error.user_message
    assert "缺少音频解码组件" not in file_error.user_message
    assert "decoder fallback failed" in file_error.technical_detail
    assert not (tmp_path / "file.wav").exists()


def test_pcm_wav_import_works_offline_without_decoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _make_wav(tmp_path / "离线 参考.wav", sample_rate=16000, channels=2)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    cache_dir = tmp_path / "data" / "cache" / "reference_denoise"

    def _must_not_probe(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("PCM WAV import must not probe or install PyAV")

    monkeypatch.setattr(audio_decoder_mod, "probe_audio_decoder", _must_not_probe)
    monkeypatch.setattr(audio_decoder_mod, "repair_audio_decoder", _must_not_probe)
    outputs = ref_mod.process_reference_track([source], cache_dir)

    assert len(outputs) == 1
    cached = outputs[0]
    assert cached.is_file()
    with wave.open(str(cached), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 24000
        assert handle.getnframes() > 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


def test_maintain_runtime_ensures_optional_decoder_after_core_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _load_launch_app("openvts_v077_maintain_test")
    install_root = tmp_path / "install"
    data_dir = install_root / "data"
    portable = install_root / "runtime" / "python"
    portable.mkdir(parents=True)
    (data_dir / "tts_runtime").mkdir(parents=True)
    (data_dir / "tts_runtime" / ".voicelab_ready.json").write_text(
        json.dumps({"ready": True, "av_ready": True}), encoding="utf-8"
    )
    (data_dir / "tts_runtime" / "qwen_tts_venv").mkdir(parents=True)
    (data_dir / "tts_runtime" / "qwen_tts_venv" / ".qwen_tts_ready.json").write_text(
        json.dumps({"ready": True, "pyav": True}), encoding="utf-8"
    )
    monkeypatch.setattr(launcher, "ROOT", install_root)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", portable)
    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(
        launcher, "run_pip_install_with_fallback", lambda **_kwargs: (True, "core ok")
    )
    ensured: list[Path] = []

    def fake_ensure(path: str | Path, **_kwargs: Any) -> bool:
        ensured.append(Path(path))
        return False

    monkeypatch.setattr(launcher, "_ensure_optional_audio_decoder", fake_ensure)
    rc = launcher.maintain_runtime(emit=lambda _message: None, data_dir=data_dir)
    assert rc == 0
    assert ensured == [data_dir]


def test_startup_optional_decoder_ensure_runs_without_env_stamp_drift_and_smoke_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _load_launch_app("openvts_v077_startup_decoder_test")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "runtime").mkdir()
    (data_dir / "runtime" / "launcher_prefs.json").write_text(
        json.dumps({"schema": 1, "mirror_mode": "auto"}), encoding="utf-8"
    )
    order: list[str] = []

    class _Policy:
        def acquire_operation_lock(self, *_args: Any, **_kwargs: Any) -> str:
            return "test-token"

        def release_operation_lock(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    monkeypatch.setattr(
        launcher, "acquire_instance_lock", lambda *_a, **_k: (True, "acquired", None)
    )
    monkeypatch.setattr(launcher, "cleanup_instance_lock", lambda *_a, **_k: None)
    monkeypatch.setattr(launcher, "ensure_data_layout", lambda *_a, **_k: None)
    monkeypatch.setattr(launcher, "_load_storage_policy_for_startup_lock", lambda: _Policy())
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    monkeypatch.setattr(
        launcher, "_portable_decoder_python_executable", lambda: sys.executable
    )
    monkeypatch.setattr(
        launcher,
        "_ensure_optional_audio_decoder",
        lambda *_a, **_k: order.append("decoder_ensure") or False,
    )
    monkeypatch.setattr(
        launcher, "launch_gui", lambda *_a, **_k: order.append("launch_gui") or 0
    )

    assert launcher.main(["--data-dir", str(data_dir), "--no-vts"]) == 0
    assert order == ["decoder_ensure", "launch_gui"]

    order.clear()
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: True)
    monkeypatch.setattr(launcher, "_is_portable_interpreter", lambda: True)
    monkeypatch.setattr(
        launcher,
        "run_pip_install_with_fallback",
        lambda **_k: order.append("core_install") or (True, "core ok"),
    )
    assert launcher.main(["--data-dir", str(data_dir), "--no-vts"]) == 0
    assert order == ["core_install", "decoder_ensure", "launch_gui"]

    order.clear()
    monkeypatch.setattr(launcher, "is_env_maintenance_needed", lambda *_a, **_k: False)
    assert launcher.main(["--data-dir", str(data_dir), "--no-vts", "--smoke-exit-ms", "10"]) == 0
    assert order == ["launch_gui"]


def _cache_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.full(480, 1200, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(samples.tobytes())
    return path


def test_voice_mixer_decoder_missing_repair_details_auto_retries_without_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    source = tmp_path / "冰云云.m4a"
    source.write_bytes(b"fake source bytes")
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    state: dict[str, Any] = {"ready": False, "import_calls": []}

    def fake_process(source_paths: Any, cache_dir: Any, **_kwargs: Any) -> list[Path]:
        paths = tuple(str(p) for p in source_paths)
        state["import_calls"].append(paths)
        if not state["ready"]:
            raise audio_decoder_mod.AudioDecoderUnavailableError(
                suffix=".m4a",
                source_name=source.name,
                technical_detail=(
                    "av: ModuleNotFoundError: No module named 'av'; "
                    "soundfile: Format not recognised; librosa: NoBackendError"
                ),
            )
        return [_cache_wav(Path(cache_dir) / "decoded_v1.wav")]

    repair_state: dict[str, Any] = {
        "calls": 0,
        "block": True,
        "entered": threading.Event(),
        "release": threading.Event(),
    }

    def fake_repair(data_root: Path, *, progress: Any = None, cancelled: Any = None) -> Any:
        del data_root
        repair_state["calls"] += 1
        if progress:
            progress("source", None, "正在使用下载源：https://custom.example/simple/")
        repair_state["entered"].set()
        while repair_state["block"] and not repair_state["release"].is_set():
            if cancelled and cancelled():
                raise audio_decoder_mod.AudioDecoderRepairCancelled("cancelled")
            time.sleep(0.01)
        if repair_state["block"] and cancelled and cancelled():
            raise audio_decoder_mod.AudioDecoderRepairCancelled("cancelled")
        state["ready"] = True
        if progress:
            progress("done", 1.0, "音频解码组件已就绪（PyAV 12.3.0）")
        return audio_decoder_mod.AudioDecoderStatus(
            ready=True,
            version="12.3.0",
            source="https://custom.example/simple/",
            repaired=True,
        )

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", fake_process)
    monkeypatch.setattr(audio_decoder_mod, "repair_audio_decoder", fake_repair)
    _install_picker(monkeypatch, [_file_source(source)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        track = mixer._tracks[0]
        widgets = mixer._track_import_widgets[0]
        assert track.import_error_kind == "decoder"
        assert "缺少音频解码组件" in widgets.status_label.text()
        assert "No module named" not in widgets.status_label.text()
        assert widgets.repair_btn.isHidden() is False
        assert widgets.retry_btn.isHidden() is False
        assert widgets.original_btn.isHidden() is False
        assert widgets.details_btn.isHidden() is False
        assert widgets.details_label.isHidden() is True

        widgets.details_btn.click()
        app.processEvents()
        assert widgets.details_label.isHidden() is False
        assert "No module named 'av'" in widgets.details_label.text()
        widgets.details_btn.click()
        app.processEvents()
        assert widgets.details_label.isHidden() is True

        widgets.repair_btn.click()
        assert repair_state["entered"].wait(2.0)
        assert _pump(app, lambda: track.decoder_repair_state == "running", 2.0)
        widgets.repair_btn.click()
        assert repair_state["calls"] == 1
        assert "正在" in widgets.status_label.text()

        repair_state["release"].set()
        assert _pump(app, lambda: track.import_state == "ready", 3.0)
        assert repair_state["calls"] == 1
        assert len(state["import_calls"]) == 2
        assert track.active_paths and Path(track.active_paths[0]).is_file()
        assert widgets.repair_btn.isHidden() is True
        assert widgets.retry_btn.isHidden() is True
        assert widgets.original_btn.isHidden() is True
        assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    finally:
        repair_state["release"].set()
        mixer.close()
        vp_mod.drain_active_import_threads(2000)
def _make_venv_with_pip(tmp_path: Path, name: str) -> Path:
    venv_dir = tmp_path / name
    venv.create(venv_dir, with_pip=True, symlinks=False)
    if os.name == "nt":
        python_exe = venv_dir / "Scripts" / "python.exe"
    else:
        python_exe = venv_dir / "bin" / "python"
    if not python_exe.is_file():
        pytest.skip("unable to create an isolated temporary venv with pip")
    return python_exe


def _clean_subprocess_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    cleared = {
        "PYTHONPATH",
        "PYTHONHOME",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "PIP_NO_INDEX",
        "PIP_FIND_LINKS",
        "OPENVTS_PIP_INDEX",
    }
    for key in list(env):
        if key.upper() in cleared:
            env.pop(key, None)
    env.update({key: str(value) for key, value in extra.items()})
    return env


def _build_fake_av_wheel(wheel_dir: Path, *, version: str = "12.3.0") -> Path:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    init_source = (
        f"__version__ = {version!r}\n"
        "from . import codec\n"
        "class AudioFrame:\n"
        "    def __init__(self, format='s16', layout='mono', samples=0):\n"
        "        self.format = format\n"
        "        self.layout = layout\n"
        "        self.samples = samples\n"
        "        self.sample_rate = 0\n"
        "def open(*_args, **_kwargs):\n"
        "    raise RuntimeError('stub open')\n"
    )
    resampler_source = (
        "class AudioResampler:\n"
        "    def __init__(self, format='s16', layout='mono', rate=24000):\n"
        "        self.format = format\n"
        "        self.layout = layout\n"
        "        self.rate = rate\n"
        "    def resample(self, frame):\n"
        "        return [] if frame is None else [frame]\n"
    )
    codec_source = (
        "class Codec:\n"
        "    def __init__(self, name, mode):\n"
        "        self.name = name\n"
        "        self.mode = mode\n"
    )
    files: dict[str, bytes] = {
        "av/__init__.py": init_source.encode("utf-8"),
        "av/audio/__init__.py": b"",
        "av/audio/resampler.py": resampler_source.encode("utf-8"),
        "av/codec.py": codec_source.encode("utf-8"),
        f"av-{version}.dist-info/METADATA": (
            f"Metadata-Version: 2.1\nName: av\nVersion: {version}\n".encode()
        ),
        f"av-{version}.dist-info/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record_lines: list[str] = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        record_lines.append(f"{name},sha256={digest.rstrip(b'=').decode()},{len(data)}")
    record_lines.append(f"av-{version}.dist-info/RECORD,,")
    files[f"av-{version}.dist-info/RECORD"] = (
        "\n".join(record_lines) + "\n"
    ).encode("utf-8")
    wheel = wheel_dir / f"av-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return wheel


def _write_simple_index(root: Path, wheel: Path, *, digest: str) -> str:
    index_dir = root / "simple" / "av"
    index_dir.mkdir(parents=True, exist_ok=True)
    target = root / wheel.name
    if not target.exists():
        shutil.copy2(wheel, target)
    href = f"../../{wheel.name}#sha256={digest}"
    (index_dir / "index.html").write_text(
        "<!doctype html><html><body>"
        f'<a href="{href}">{wheel.name}</a>'
        "</body></html>\n",
        encoding="utf-8",
    )
    return (root / "simple").as_uri() + "/"


def _site_packages_dir() -> Path:
    for candidate in site.getsitepackages():
        path = Path(candidate)
        if path.name.lower() in {"site-packages", "dist-packages"} and path.is_dir():
            return path
    for candidate in site.getsitepackages():
        path = Path(candidate)
        if path.is_dir():
            return path
    numpy_spec = importlib.util.find_spec("numpy")
    if numpy_spec is not None and numpy_spec.origin:
        return Path(numpy_spec.origin).parent.parent
    raise AssertionError("site-packages directory not found")


def _project_pythonpath() -> str:
    return os.pathsep.join([str(ROOT / "src"), str(_site_packages_dir())])


def test_optional_decoder_ensure_targets_main_portable_python_independently_of_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _load_launch_app("openvts_v077_optional_decoder_direct")
    root = tmp_path / "安装 根目录"
    portable = root / "runtime" / "python"
    portable.mkdir(parents=True)
    (portable / "python.exe").write_bytes(b"")
    (portable / "pythonw.exe").write_bytes(b"")
    data_dir = root / "data"
    qwen_dir = data_dir / "tts_runtime" / "qwen_tts_venv"
    qwen_dir.mkdir(parents=True)
    qwen_marker = qwen_dir / ".qwen_tts_ready.json"
    qwen_marker.write_text(
        json.dumps({"ready": True, "pyav": True}), encoding="utf-8"
    )
    voicelab_marker = data_dir / "tts_runtime" / ".voicelab_ready.json"
    voicelab_marker.write_text(
        json.dumps({"ready": True, "av_ready": True}), encoding="utf-8"
    )
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", portable)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ensure_src_on_path", lambda: None)
    monkeypatch.setattr(launcher, "_refresh_site_packages_paths", lambda: None)
    original_executable = sys.executable
    monkeypatch.setattr(launcher.sys, "executable", str(portable / "pythonw.exe"))

    calls: list[tuple[Path, dict[str, Any]]] = []
    status_box = [
        audio_decoder_mod.AudioDecoderStatus(
            True, version="12.3.0", repaired=True
        )
    ]

    def fake_ensure(data_root: str | Path, **kwargs: Any) -> Any:
        calls.append((Path(data_root), kwargs))
        callback = kwargs.get("progress")
        if callback:
            callback("prepare", None, "正在自动补齐")
        return status_box[0]

    monkeypatch.setattr(
        audio_decoder_mod, "ensure_audio_decoder_best_effort", fake_ensure
    )
    messages: list[str] = []
    assert launcher._ensure_optional_audio_decoder(data_dir, emit=messages.append) is True
    assert len(calls) == 1
    assert calls[0][0] == data_dir
    assert calls[0][1]["python_executable"] == str(portable / "python.exe")
    assert any("已就绪" in message and "12.3.0" in message for message in messages)
    assert qwen_marker.read_text(encoding="utf-8") == json.dumps(
        {"ready": True, "pyav": True}
    )
    assert voicelab_marker.is_file()

    status_box[0] = audio_decoder_mod.AudioDecoderStatus(
        False, error="下载源当前不可达"
    )
    messages.clear()
    assert launcher._ensure_optional_audio_decoder(data_dir, emit=messages.append) is False
    assert any("不影响 WAV 与基础功能" in message for message in messages)

    calls.clear()
    monkeypatch.setattr(launcher.sys, "executable", original_executable)
    assert launcher._ensure_optional_audio_decoder(data_dir, emit=messages.append) is False
    assert calls == []


def test_maintain_runtime_offline_decoder_attempt_does_not_block_ultra_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _load_launch_app("openvts_v077_maintain_offline_decoder")
    root = tmp_path / "安装 目录"
    portable = root / "runtime" / "python"
    portable.mkdir(parents=True)
    (portable / "python.exe").write_bytes(b"")
    data_dir = root / "data"
    qwen_dir = data_dir / "tts_runtime" / "qwen_tts_venv"
    qwen_dir.mkdir(parents=True)
    qwen_marker = qwen_dir / ".qwen_tts_ready.json"
    qwen_content = json.dumps({"ready": True, "pyav": True})
    qwen_marker.write_text(qwen_content, encoding="utf-8")
    voicelab_marker = data_dir / "tts_runtime" / ".voicelab_ready.json"
    voicelab_marker.write_text(
        json.dumps({"ready": True, "av_ready": True}), encoding="utf-8"
    )
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "PORTABLE_DIR", portable)
    monkeypatch.setattr(launcher, "DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(launcher, "IS_PACKAGED", False)
    monkeypatch.setattr(launcher, "ensure_src_on_path", lambda: None)
    monkeypatch.setattr(launcher, "_refresh_site_packages_paths", lambda: None)
    monkeypatch.setattr(launcher.sys, "executable", str(portable / "python.exe"))
    monkeypatch.setattr(
        launcher, "run_pip_install_with_fallback", lambda **_kwargs: (True, "core ok")
    )
    seen: list[tuple[Path, str]] = []

    def fake_ensure(data_root: str | Path, **kwargs: Any) -> Any:
        seen.append((Path(data_root), str(kwargs.get("python_executable") or "")))
        return audio_decoder_mod.AudioDecoderStatus(
            False, error="下载源当前不可达，已跳过自动安装"
        )

    monkeypatch.setattr(
        audio_decoder_mod, "ensure_audio_decoder_best_effort", fake_ensure
    )
    messages: list[str] = []
    rc = launcher.maintain_runtime(emit=messages.append, data_dir=data_dir)
    assert rc == 0
    assert seen == [(data_dir, str(portable / "python.exe"))]
    assert any("尚未就绪" in message for message in messages)
    assert qwen_marker.read_text(encoding="utf-8") == qwen_content
    assert voicelab_marker.is_file()


def test_real_pip_install_verifies_source_hash_and_configurable_index(
    tmp_path: Path,
) -> None:
    venv_py = _make_venv_with_pip(tmp_path, "隔离 pip 环境")
    wheel = _build_fake_av_wheel(tmp_path / "built wheel")
    good_digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    index_root = tmp_path / "local simple"
    wrong_index = _write_simple_index(index_root, wheel, digest="0" * 64)
    data_dir = tmp_path / "data"
    base_env = {
        "PIP_NO_INDEX": "",
        "PIP_FIND_LINKS": "",
        "PIP_INDEX_URL": "",
        "PIP_EXTRA_INDEX_URL": "",
        "OPENVTS_PIP_INDEX": "",
    }
    with pytest.raises(audio_decoder_mod.AudioDecoderInstallError) as exc_info:
        audio_decoder_mod.repair_audio_decoder(
            data_dir,
            python_executable=venv_py,
            indexes=[wrong_index],
            env=base_env,
            total_timeout=90.0,
            attempt_timeout=60.0,
            pip_timeout=20.0,
            probe_timeout=15.0,
        )
    assert "hash" in exc_info.value.technical_detail.lower()
    assert audio_decoder_mod.probe_audio_decoder(venv_py).ready is False

    good_index = _write_simple_index(index_root, wheel, digest=good_digest)
    status = audio_decoder_mod.repair_audio_decoder(
        data_dir,
        python_executable=venv_py,
        indexes=[good_index],
        env=base_env,
        total_timeout=90.0,
        attempt_timeout=60.0,
        pip_timeout=20.0,
        probe_timeout=15.0,
    )
    assert status.ready is True
    assert status.version == "12.3.0"
    assert status.repaired is True
    assert status.source == good_index
    assert importlib.util.find_spec("av") is None


def test_voice_mixer_repair_respects_storage_operation_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    source = tmp_path / "占用测试.m4a"
    source.write_bytes(b"locked source")
    repair_calls = 0

    def fake_process(*_args: Any, **_kwargs: Any) -> list[Path]:
        raise audio_decoder_mod.AudioDecoderUnavailableError(suffix=".m4a")

    def fake_repair(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal repair_calls
        repair_calls += 1
        return audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0", repaired=True)

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", fake_process)
    monkeypatch.setattr(audio_decoder_mod, "repair_audio_decoder", fake_repair)
    _install_picker(monkeypatch, [_file_source(source)])
    from openvts_live.storage.storage_policy import (
        acquire_operation_lock,
        release_operation_lock,
    )

    token = acquire_operation_lock(repo.base_dir, "voice_install", info="test")
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        widgets.repair_btn.click()
        assert _pump(
            app,
            lambda: not mixer._repair_is_active()
            and bool(mixer._tracks[0].decoder_repair_error),
            3.0,
        )
        assert repair_calls == 0
        assert "正在进行" in mixer._tracks[0].decoder_repair_error
        assert "语音组件安装" in mixer._tracks[0].import_error_detail
    finally:
        release_operation_lock(repo.base_dir, token)
    try:
        widgets = mixer._track_import_widgets[0]
        widgets.repair_btn.click()
        assert _pump(app, lambda: repair_calls == 1 and not mixer._repair_is_active(), 3.0)
    finally:
        with contextlib.suppress(RuntimeError):
            mixer._shutdown_import_tasks()
        mixer.close()
        vp_mod.drain_active_import_threads(2000)
def test_repair_and_best_effort_cancellation_respects_cancelled_check(
    tmp_path: Path,
) -> None:
    missing = audio_decoder_mod.AudioDecoderStatus(False, error="No module named 'av'")
    run_calls: list[list[str]] = []

    def must_not_run(command: list[str], **_kwargs: Any) -> tuple[int, str]:
        run_calls.append(list(command))
        raise AssertionError("cancelled repair must not start pip")

    with pytest.raises(audio_decoder_mod.AudioDecoderRepairCancelled):
        audio_decoder_mod.repair_audio_decoder(
            tmp_path,
            python_executable=sys.executable,
            probe_fn=lambda *_a, **_k: missing,
            run_fn=must_not_run,
            cancelled=lambda: True,
            env={"PIP_NO_INDEX": "1"},
        )
    best_effort = audio_decoder_mod.ensure_audio_decoder_best_effort(
        tmp_path,
        python_executable=sys.executable,
        probe_fn=lambda *_a, **_k: missing,
        run_fn=must_not_run,
        cancelled=lambda: True,
        env={"PIP_NO_INDEX": "1"},
    )
    assert best_effort.ready is False
    assert "取消" in best_effort.error
    assert run_calls == []


_M4A_ENCODE_SCRIPT = r"""
import array
import math
import random
import sys

import av

dest = sys.argv[1]
rate = 24000
count = int(rate * 0.6)
rng = random.Random(7)
samples = array.array(
    "f",
    (
        0.28 * math.sin(2.0 * math.pi * 440.0 * index / rate)
        + 0.04 * rng.uniform(-1.0, 1.0)
        for index in range(count)
    ),
)
frame = av.AudioFrame(format="fltp", layout="mono", samples=count)
frame.sample_rate = rate
frame.planes[0].update(samples.tobytes())
frame.pts = 0
container = av.open(dest, mode="w", format="mp4")
try:
    stream = container.add_stream("aac", rate=rate, layout="mono")
    stream.bit_rate = 64000
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
finally:
    container.close()
print("encoded")
"""


_MISSING_DECODER_SCRIPT = r"""
import json
import sys

from openvts_live.tts import reference_import

try:
    reference_import.process_reference_track([sys.argv[1]], sys.argv[2])
except Exception as exc:
    print(
        json.dumps(
            {
                "type": type(exc).__name__,
                "code": getattr(exc, "code", ""),
                "user": getattr(exc, "user_message", str(exc)),
            },
            ensure_ascii=False,
        )
    )
else:
    print(json.dumps({"type": "none"}, ensure_ascii=False))
"""


_IMPORT_DENOISE_SCRIPT = r"""
import json
import sys
import wave

import numpy as np

from openvts_live.tts import reference_import

outputs = reference_import.process_reference_track([sys.argv[1]], sys.argv[2])
output = outputs[0]
with wave.open(str(output), "rb") as handle:
    channels = handle.getnchannels()
    sampwidth = handle.getsampwidth()
    framerate = handle.getframerate()
    nframes = handle.getnframes()
    raw = handle.readframes(nframes)
samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
print(
    json.dumps(
        {
            "output": str(output),
            "channels": channels,
            "sampwidth": sampwidth,
            "framerate": framerate,
            "nframes": nframes,
            "rms": rms,
        },
        ensure_ascii=False,
    )
)
"""


def test_real_isolated_chinese_m4a_missing_av_to_repair_and_denoise_import(
    tmp_path: Path,
) -> None:
    wheel_source = os.environ.get("OPENVTS_TEST_AV_WHEEL", "").strip()
    if not wheel_source or not Path(wheel_source).is_file():
        pytest.skip(
            "set OPENVTS_TEST_AV_WHEEL to an offline PyAV wheel for real AAC/M4A validation"
        )
    if importlib.util.find_spec("av") is not None:
        pytest.skip("test environment already contains av; cannot simulate a missing decoder")

    venv_py = _make_venv_with_pip(tmp_path, "隔离 环境")
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    wheel = wheelhouse / Path(wheel_source).name
    shutil.copy2(wheel_source, wheel)
    install_wheel = subprocess.run(
        [
            str(venv_py),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--no-index",
            "--no-deps",
            str(wheel),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        env=_clean_subprocess_env(),
        check=False,
    )
    assert install_wheel.returncode == 0, install_wheel.stdout + install_wheel.stderr

    media = tmp_path / "中文 素材 目录" / "冰云云.m4a"
    media.parent.mkdir(parents=True)
    encoded = subprocess.run(
        [str(venv_py), "-c", _M4A_ENCODE_SCRIPT, str(media)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=_clean_subprocess_env(),
        check=False,
    )
    assert encoded.returncode == 0, encoded.stdout + encoded.stderr
    assert media.is_file() and media.stat().st_size > 1000
    original_hash = hashlib.sha256(media.read_bytes()).hexdigest()

    uninstall = subprocess.run(
        [str(venv_py), "-m", "pip", "uninstall", "-y", "av"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=_clean_subprocess_env(),
        check=False,
    )
    assert uninstall.returncode == 0, uninstall.stdout + uninstall.stderr
    missing = audio_decoder_mod.probe_audio_decoder(
        venv_py, env={"PYTHONPATH": ""}
    )
    assert missing.ready is False
    assert "av" in missing.error

    data_dir = tmp_path / "数据 目录"
    cache_dir = data_dir / "cache" / "reference_denoise"
    project_env = _clean_subprocess_env(
        PYTHONPATH=_project_pythonpath(),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    before = subprocess.run(
        [str(venv_py), "-c", _MISSING_DECODER_SCRIPT, str(media), str(cache_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=project_env,
        check=False,
    )
    assert before.returncode == 0, before.stdout + before.stderr
    before_payload = json.loads(before.stdout.strip().splitlines()[-1])
    assert before_payload["type"] == "AudioDecoderUnavailableError"
    assert before_payload["code"] == "decoder_missing"
    assert "缺少音频解码组件" in before_payload["user"]
    assert hashlib.sha256(media.read_bytes()).hexdigest() == original_hash
    if cache_dir.exists():
        assert list(cache_dir.glob("*.wav")) == []

    progress: list[tuple[str, float | None, str]] = []
    status = audio_decoder_mod.repair_audio_decoder(
        data_dir,
        python_executable=venv_py,
        progress=lambda stage, fraction, detail: progress.append(
            (stage, fraction, detail)
        ),
        env={
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": str(wheelhouse),
            "OPENVTS_PIP_INDEX": "",
        },
        total_timeout=120.0,
        attempt_timeout=90.0,
        pip_timeout=30.0,
        pip_retries=0,
        probe_timeout=20.0,
    )
    assert status.ready is True
    assert status.repaired is True
    assert tuple(int(part) for part in status.version.split(".")[:2]) >= (12, 0)
    assert "离线" in status.source
    details = " ".join(detail for _, _, detail in progress)
    assert "不访问网络" in details
    assert "pypi.org" not in details.lower()
    assert [stage for stage, _, _ in progress][-1] == "done"

    dist_script = (
        "import importlib.metadata as m, json; "
        "print(json.dumps(sorted(d.metadata['Name'].lower() for d in m.distributions())))"
    )
    dist_result = subprocess.run(
        [str(venv_py), "-c", dist_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=_clean_subprocess_env(),
        check=False,
    )
    assert dist_result.returncode == 0, dist_result.stdout + dist_result.stderr
    installed_names = set(json.loads(dist_result.stdout.strip().splitlines()[-1]))
    assert "av" in installed_names
    assert not {"torch", "torchaudio", "librosa", "soundfile"} & installed_names

    after = subprocess.run(
        [str(venv_py), "-c", _IMPORT_DENOISE_SCRIPT, str(media), str(cache_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=project_env,
        check=False,
    )
    assert after.returncode == 0, after.stdout + after.stderr
    imported = json.loads(after.stdout.strip().splitlines()[-1])
    output_wav = Path(imported["output"])
    assert output_wav.is_file()
    assert output_wav.parent == cache_dir
    assert output_wav.name == f"{original_hash}_{ref_mod.CACHE_FORMAT_VERSION}.wav"
    assert ref_mod.CACHE_FORMAT_VERSION == "v2"
    assert "v1" in ref_mod.LEGACY_CACHE_FORMAT_VERSIONS
    # Verify legacy v1 cache files are not treated as valid current cache hits.
    legacy_probe = tmp_path / "中文 素材 目录" / "旧版缓存测试.m4a"
    legacy_probe.write_bytes(b"legacy-cache-source")
    legacy_hash = hashlib.sha256(legacy_probe.read_bytes()).hexdigest()
    legacy_v1 = cache_dir / f"{legacy_hash}_v1.wav"
    ref_mod.write_pcm16_mono_wav(legacy_v1, np.zeros(2400, dtype=np.float32), 24000)
    assert ref_mod.find_cached_output(legacy_probe, cache_dir) is None
    assert imported["channels"] == 1
    assert imported["sampwidth"] == 2
    assert imported["framerate"] == 24000
    assert imported["nframes"] >= int(24000 * 0.5)
    assert imported["rms"] > 0.01
    assert hashlib.sha256(media.read_bytes()).hexdigest() == original_hash

    corrupt = tmp_path / "中文 素材 目录" / "损坏的参考.m4a"
    corrupt.write_bytes(b"not a valid m4a container")
    corrupt_hash = hashlib.sha256(corrupt.read_bytes()).hexdigest()
    corrupt_result = subprocess.run(
        [str(venv_py), "-c", _MISSING_DECODER_SCRIPT, str(corrupt), str(cache_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=project_env,
        check=False,
    )
    assert corrupt_result.returncode == 0, corrupt_result.stdout + corrupt_result.stderr
    corrupt_payload = json.loads(corrupt_result.stdout.strip().splitlines()[-1])
    assert corrupt_payload["type"] == "AudioFileDecodeError"
    assert corrupt_payload["code"] == "file_unreadable"
    assert "无法读取" in corrupt_payload["user"]
    assert "缺少音频解码组件" not in corrupt_payload["user"]
    assert not (cache_dir / f"{corrupt_hash}_{ref_mod.CACHE_FORMAT_VERSION}.wav").exists()
    assert list(cache_dir.glob(f"{corrupt_hash}_*.wav")) == []
    assert hashlib.sha256(corrupt.read_bytes()).hexdigest() == corrupt_hash


def test_voice_mixer_file_error_is_distinct_and_has_no_decoder_repair_button(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    source = tmp_path / "损坏.m4a"
    source.write_bytes(b"corrupt")

    def fake_process(*_args: Any, **_kwargs: Any) -> list[Path]:
        raise audio_decoder_mod.AudioFileDecodeError(
            suffix=".m4a",
            source_name=source.name,
            technical_detail="av: InvalidDataError: could not find codec parameters",
        )

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", fake_process)
    _install_picker(monkeypatch, [_file_source(source)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        track = mixer._tracks[0]
        widgets = mixer._track_import_widgets[0]
        assert track.import_error_kind == "file"
        assert "无法读取" in widgets.status_label.text()
        assert "缺少音频解码组件" not in widgets.status_label.text()
        assert widgets.repair_btn.isHidden() is True
        assert widgets.retry_btn.isHidden() is False
        assert widgets.original_btn.isHidden() is False
        assert widgets.details_btn.isHidden() is False
        widgets.details_btn.click()
        app.processEvents()
        assert "InvalidDataError" in widgets.details_label.text()

        widgets.original_btn.click()
        app.processEvents()
        assert track.denoise is False
        assert track.import_state == "disabled"
        assert widgets.repair_btn.isHidden() is True
    finally:
        mixer.close()
        vp_mod.drain_active_import_threads(2000)
def test_voice_mixer_repair_failure_can_retry_and_cancel_button_is_respected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    source = tmp_path / "重试.m4a"
    source.write_bytes(b"source")
    state = {"ready": False, "import_calls": 0}
    repair_state: dict[str, Any] = {
        "calls": 0,
        "fail_first": True,
        "block": False,
        "entered": threading.Event(),
        "release": threading.Event(),
    }

    def fake_process(*_args: Any, **_kwargs: Any) -> list[Path]:
        state["import_calls"] += 1
        if not state["ready"]:
            raise audio_decoder_mod.AudioDecoderUnavailableError(suffix=".m4a")
        return [_cache_wav(tmp_path / "data" / "cache" / "result.wav")]

    def fake_repair(_data_root: Path, *, progress: Any = None, cancelled: Any = None) -> Any:
        repair_state["calls"] += 1
        call_number = repair_state["calls"]
        repair_state["entered"].set()
        if repair_state["block"]:
            repair_state["release"].clear()
            while not repair_state["release"].is_set():
                if cancelled and cancelled():
                    raise audio_decoder_mod.AudioDecoderRepairCancelled("cancelled")
                time.sleep(0.01)
        if repair_state["fail_first"] and call_number == 1:
            raise audio_decoder_mod.AudioDecoderInstallError(
                source="https://custom.example/simple/",
                technical_detail="ERROR: THOROUGH HASH MISMATCH",
            )
        state["ready"] = True
        if progress:
            progress("done", 1.0, "音频解码组件已就绪")
        return audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0", repaired=True)

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", fake_process)
    monkeypatch.setattr(audio_decoder_mod, "repair_audio_decoder", fake_repair)
    _install_picker(monkeypatch, [_file_source(source)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        widgets.repair_btn.click()
        assert _pump(
            app,
            lambda: mixer._tracks[0].import_state == "failed"
            and mixer._tracks[0].decoder_repair_error,
            3.0,
        )
        track = mixer._tracks[0]
        assert repair_state["calls"] == 1
        assert state["import_calls"] == 1
        assert "修复失败" in widgets.status_label.text()
        assert widgets.repair_btn.isHidden() is False
        assert widgets.details_btn.isHidden() is False

        widgets.repair_btn.click()
        assert _pump(app, lambda: track.import_state == "ready", 3.0)
        assert repair_state["calls"] == 2
        assert state["import_calls"] == 2

        state["ready"] = False
        repair_state["fail_first"] = False
        repair_state["block"] = True
        repair_state["entered"].clear()
        repair_state["release"].clear()
        mixer._on_track_retry_clicked(track.uid)
        assert _pump(app, lambda: track.import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        widgets.repair_btn.click()
        assert repair_state["entered"].wait(2.0)
        assert _pump(app, lambda: track.decoder_repair_state == "running", 2.0)
        widgets = mixer._track_import_widgets[0]
        widgets.cancel_repair_btn.click()
        assert _pump(
            app,
            lambda: track.decoder_repair_state == "idle" and not mixer._repair_is_active(),
            3.0,
        )
        assert "取消" in track.import_detail
        assert state["import_calls"] == 3
        assert widgets.repair_btn.isHidden() is False
    finally:
        repair_state["release"].set()
        mixer.close()
        vp_mod.drain_active_import_threads(2000)
def test_voice_mixer_removed_or_switched_track_does_not_write_stale_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    first = tmp_path / "原素材.m4a"
    second = tmp_path / "新素材.m4a"
    third = tmp_path / "待移除.m4a"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    third.write_bytes(b"three")
    import_paths: list[tuple[str, ...]] = []
    repair_state: dict[str, Any] = {
        "calls": 0,
        "entered": threading.Event(),
        "release": threading.Event(),
    }

    def fake_process(source_paths: Any, *_args: Any, **_kwargs: Any) -> list[Path]:
        paths = tuple(str(p) for p in source_paths)
        import_paths.append(paths)
        raise audio_decoder_mod.AudioDecoderUnavailableError(suffix=".m4a")

    def fake_repair(_data_root: Path, *, progress: Any = None, cancelled: Any = None) -> Any:
        del progress
        del cancelled
        repair_state["calls"] += 1
        repair_state["entered"].set()
        while not repair_state["release"].is_set():
            time.sleep(0.01)
        return audio_decoder_mod.AudioDecoderStatus(True, version="12.3.0", repaired=True)

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", fake_process)
    monkeypatch.setattr(audio_decoder_mod, "repair_audio_decoder", fake_repair)
    _install_picker(monkeypatch, [_file_source(first)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        widgets.repair_btn.click()
        assert repair_state["entered"].wait(2.0)

        _install_picker(monkeypatch, [_file_source(second)])
        mixer._on_pick_track_voice(0)
        assert _pump(
            app,
            lambda: mixer._tracks[0].file_paths == [str(second)]
            and mixer._tracks[0].import_state == "failed",
            3.0,
        )
        widgets = mixer._track_import_widgets[0]
        assert mixer._repair_is_active() is True
        assert widgets.repair_btn.isEnabled() is False
        widgets.repair_btn.click()
        assert repair_state["calls"] == 1
        repair_state["release"].set()
        assert _pump(app, lambda: not mixer._repair_is_active(), 3.0)
        app.processEvents()
        assert mixer._tracks[0].file_paths == [str(second)]
        assert mixer._tracks[0].active_paths == []
        assert widgets.repair_btn.isEnabled() is True
        assert import_paths == [(str(first),), (str(second),)]

        repair_state["release"].clear()
        repair_state["entered"].clear()
        _install_picker(monkeypatch, [_file_source(third)])
        mixer._on_pick_track_voice(1)
        assert _pump(app, lambda: mixer._tracks[1].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[1]
        widgets.repair_btn.click()
        assert repair_state["entered"].wait(2.0)
        mixer._on_remove_track(1)
        repair_state["release"].set()
        assert _pump(app, lambda: not mixer._repair_is_active(), 3.0)
        app.processEvents()
        assert mixer.track_count() == 1
        assert mixer._tracks[0].file_paths == [str(second)]
        assert import_paths == [(str(first),), (str(second),), (str(third),)]
    finally:
        repair_state["release"].set()
        with contextlib.suppress(RuntimeError):
            mixer._shutdown_import_tasks()
        mixer.close()
        vp_mod.drain_active_import_threads(2000)


def test_decoder_explicit_local_intranet_pypi_policy_and_real_pip_hashes(
    tmp_path: Path,
) -> None:
    import functools
    import http.server

    # 1. Policy checks (no network/pip needed)
    local_url = "http://127.0.0.1:18080/simple/"
    lan_url = "http://192.168.1.10:8080/simple/"
    secret_lan = "http://192.168.1.10:8080/simple/?token=supersecret99"
    # Without explicit local opt-in, global policy still rejects HTTP/private IPs.
    with pytest.raises(audio_decoder_mod.AudioDecoderInstallError):
        audio_decoder_mod.repair_audio_decoder(
            tmp_path / "d1",
            python_executable=sys.executable,
            env={"OPENVTS_PIP_INDEX": local_url},
            probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(False, error="missing"),
            run_fn=lambda *_a, **_k: pytest.fail("must reject before invoking pip"),
        )
    # Even with opt-in, plain HTTP to a public internet host is rejected.
    with pytest.raises(audio_decoder_mod.AudioDecoderInstallError):
        audio_decoder_mod.repair_audio_decoder(
            tmp_path / "d2",
            python_executable=sys.executable,
            env={
                "OPENVTS_PIP_INDEX": "http://pypi.org/simple/",
                "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
            },
            probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(False, error="missing"),
            run_fn=lambda *_a, **_k: pytest.fail("must reject public plain HTTP"),
        )
    # Normal UI custom source config cannot enable HTTP intranet even when env flag is set.
    with pytest.raises(ValueError):
        DownloadSourceSelection(
            mode="custom", custom_kind="pypi", custom_url=lan_url
        ).normalized()
    # Global select_pypi_indexes remains unchanged (still rejects intranet HTTP).
    with pytest.raises(ValueError):
        select_pypi_indexes(env={"OPENVTS_PIP_INDEX": lan_url})
    # Custom intranet failure does not fall back and redacts URL tokens.
    seen_commands: list[list[str]] = []
    with pytest.raises(audio_decoder_mod.AudioDecoderInstallError) as err_info:
        audio_decoder_mod.repair_audio_decoder(
            tmp_path / "d3",
            python_executable=sys.executable,
            env={
                "OPENVTS_PIP_INDEX": secret_lan,
                "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
            },
            probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(False, error="missing"),
            run_fn=lambda cmd, **_k: (
                seen_commands.append(list(cmd)) or (1, f"ERROR: failed fetching {secret_lan}")
            ),
        )
    assert len(seen_commands) == 1
    assert "--trusted-host" in seen_commands[0]
    assert seen_commands[0][seen_commands[0].index("--trusted-host") + 1] == "192.168.1.10"
    assert "supersecret99" not in str(err_info.value)
    assert "supersecret99" not in err_info.value.technical_detail
    # HTTPS does not add --trusted-host.
    https_cmd = audio_decoder_mod.build_decoder_pip_command(
        sys.executable, "https://packages.example/simple/"
    )
    assert "--trusted-host" not in https_cmd

    # 2. Real pip verification against isolated local HTTP PEP 503 index + cached wheel
    wheel_env = os.environ.get("OPENVTS_TEST_AV_WHEEL", "").strip()
    if not wheel_env or not Path(wheel_env).is_file():
        pytest.skip("OPENVTS_TEST_AV_WHEEL not set for real local PEP 503 pip check")
    src_wheel = Path(wheel_env)
    wheel_sha = hashlib.sha256(src_wheel.read_bytes()).hexdigest()

    def _serve_index(root: Path, index_html: str):
        simple_dir = root / "simple" / "av"
        simple_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_wheel, simple_dir / src_wheel.name)
        (root / "simple" / "index.html").write_text(
            "<html><body><a href='av/'>av</a></body></html>", encoding="utf-8"
        )
        (simple_dir / "index.html").write_text(index_html, encoding="utf-8")

        class _QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        handler = functools.partial(_QuietHandler, directory=str(root))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        return server, thread, f"http://127.0.0.1:{port}/simple/"

    # 2a) Digest mismatch -> rejected, av NOT installed
    bad_root = tmp_path / "idx_bad"
    bad_html = (
        f"<html><body><a href='{src_wheel.name}#sha256={'0' * 64}'>"
        f"{src_wheel.name}</a></body></html>"
    )
    srv, th, bad_url = _serve_index(bad_root, bad_html)
    try:
        venv_bad = _make_venv_with_pip(tmp_path, "venv_bad_hash")
        with pytest.raises(audio_decoder_mod.AudioDecoderInstallError) as bad_exc:
            audio_decoder_mod.repair_audio_decoder(
                tmp_path / "data_bad",
                python_executable=venv_bad,
                env={
                    "OPENVTS_PIP_INDEX": bad_url,
                    "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
                },
                total_timeout=90.0,
                attempt_timeout=60.0,
                pip_timeout=20.0,
                pip_retries=0,
                probe_timeout=20.0,
            )
        assert "hash" in bad_exc.value.technical_detail.lower()
        assert audio_decoder_mod.probe_audio_decoder(venv_bad).ready is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)

    # 2b) Digest match -> installed and passes real probe
    ok_root = tmp_path / "idx_ok"
    ok_html = (
        f"<html><body><a href='{src_wheel.name}#sha256={wheel_sha}'>"
        f"{src_wheel.name}</a></body></html>"
    )
    srv, th, ok_url = _serve_index(ok_root, ok_html)
    try:
        venv_ok = _make_venv_with_pip(tmp_path, "venv_ok_hash")
        status_ok = audio_decoder_mod.repair_audio_decoder(
            tmp_path / "data_ok",
            python_executable=venv_ok,
            env={
                "OPENVTS_PIP_INDEX": ok_url,
                "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
            },
            total_timeout=90.0,
            attempt_timeout=60.0,
            pip_timeout=20.0,
            pip_retries=0,
            probe_timeout=20.0,
        )
        assert status_ok.ready is True
        assert status_ok.source == ok_url
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)

    # 2c) Missing digest -> installs per existing pip policy
    nodig_root = tmp_path / "idx_nodigest"
    nodig_html = f"<html><body><a href='{src_wheel.name}'>{src_wheel.name}</a></body></html>"
    srv, th, nodig_url = _serve_index(nodig_root, nodig_html)
    try:
        venv_nd = _make_venv_with_pip(tmp_path, "venv_no_digest")
        status_nd = audio_decoder_mod.repair_audio_decoder(
            tmp_path / "data_nodigest",
            python_executable=venv_nd,
            env={
                "OPENVTS_PIP_INDEX": nodig_url,
                "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
            },
            total_timeout=90.0,
            attempt_timeout=60.0,
            pip_timeout=20.0,
            pip_retries=0,
            probe_timeout=20.0,
        )
        assert status_nd.ready is True
        assert status_nd.source == nodig_url
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_offline_pip_configured_boolean_semantics_and_real_pip_index(
    tmp_path: Path,
) -> None:
    import functools
    import http.server

    # 1. Boolean parsing per pip semantics (without PIP_FIND_LINKS)
    for falsy in ("", "   ", "0", " 0 ", "false", "FALSE", "no", "No", "off"):
        assert audio_decoder_mod._offline_pip_configured({"PIP_NO_INDEX": falsy}) is False
        assert (
            audio_decoder_mod._offline_pip_configured(
                {"PIP_NO_INDEX": falsy, "PIP_FIND_LINKS": ""}
            )
            is False
        )
    assert audio_decoder_mod._offline_pip_configured({}) is False
    for truthy in ("1", " 1 ", "true", "TRUE", "yes", "Yes", "on"):
        assert audio_decoder_mod._offline_pip_configured({"PIP_NO_INDEX": truthy}) is True
    # Offline wheelhouse via PIP_FIND_LINKS always remains offline even if PIP_NO_INDEX is falsy.
    assert (
        audio_decoder_mod._offline_pip_configured(
            {"PIP_NO_INDEX": "0", "PIP_FIND_LINKS": str(tmp_path / "wheelhouse")}
        )
        is True
    )
    assert (
        audio_decoder_mod._offline_pip_configured(
            {"PIP_NO_INDEX": "false", "PIP_FIND_LINKS": str(tmp_path / "wheelhouse")}
        )
        is True
    )

    # 2. Command generation reflects PIP_NO_INDEX boolean value
    local_url = "http://127.0.0.1:18080/simple/"
    for falsy in ("0", "false", "no"):
        seen: list[list[str]] = []
        with pytest.raises(audio_decoder_mod.AudioDecoderInstallError):
            audio_decoder_mod.repair_audio_decoder(
                tmp_path / f"cmd_falsy_{falsy}",
                python_executable=sys.executable,
                env={
                    "PIP_NO_INDEX": falsy,
                    "PIP_FIND_LINKS": "",
                    "OPENVTS_PIP_INDEX": local_url,
                    "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
                },
                probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(
                    False, error="missing"
                ),
                run_fn=lambda cmd, _seen=seen, **_k: (_seen.append(list(cmd)) or (1, "boom")),
            )
        assert len(seen) == 1
        assert "--no-index" not in seen[0]
        assert "--index-url" in seen[0]
        assert seen[0][seen[0].index("--index-url") + 1] == local_url
    for truthy in ("1", "true", "yes"):
        seen = []
        with pytest.raises(audio_decoder_mod.AudioDecoderInstallError):
            audio_decoder_mod.repair_audio_decoder(
                tmp_path / f"cmd_truthy_{truthy}",
                python_executable=sys.executable,
                env={
                    "PIP_NO_INDEX": truthy,
                    "PIP_FIND_LINKS": "",
                    "OPENVTS_PIP_INDEX": local_url,
                    "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
                },
                probe_fn=lambda *_a, **_k: audio_decoder_mod.AudioDecoderStatus(
                    False, error="missing"
                ),
                run_fn=lambda cmd, _seen=seen, **_k: (_seen.append(list(cmd)) or (1, "offline")),
            )
        assert len(seen) == 1
        assert "--no-index" in seen[0]
        assert "--index-url" not in seen[0]

    # 3. Real pip run against isolated local HTTP PEP 503 index + cached wheel (no internet)
    wheel_env = os.environ.get("OPENVTS_TEST_AV_WHEEL", "").strip()
    if not wheel_env or not Path(wheel_env).is_file():
        pytest.skip("OPENVTS_TEST_AV_WHEEL not set for real local PEP 503 pip check")
    src_wheel = Path(wheel_env)
    wheel_sha = hashlib.sha256(src_wheel.read_bytes()).hexdigest()
    idx_root = tmp_path / "idx_bool"
    simple_dir = idx_root / "simple" / "av"
    simple_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_wheel, simple_dir / src_wheel.name)
    (idx_root / "simple" / "index.html").write_text(
        "<html><body><a href='av/'>av</a></body></html>", encoding="utf-8"
    )
    (simple_dir / "index.html").write_text(
        f"<html><body><a href='{src_wheel.name}#sha256={wheel_sha}'>"
        f"{src_wheel.name}</a></body></html>",
        encoding="utf-8",
    )

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

    handler = functools.partial(_QuietHandler, directory=str(idx_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        idx_url = f"http://127.0.0.1:{server.server_address[1]}/simple/"
        for falsy in ("0", "false", "no"):
            venv_py = _make_venv_with_pip(tmp_path, f"venv_no_idx_{falsy}")
            status = audio_decoder_mod.repair_audio_decoder(
                tmp_path / f"data_no_idx_{falsy}",
                python_executable=venv_py,
                env={
                    "PIP_NO_INDEX": falsy,
                    "PIP_FIND_LINKS": "",
                    "OPENVTS_PIP_INDEX": idx_url,
                    "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
                },
                total_timeout=90.0,
                attempt_timeout=60.0,
                pip_timeout=20.0,
                pip_retries=0,
                probe_timeout=20.0,
            )
            assert status.ready is True
            assert status.source == idx_url

        venv_off = _make_venv_with_pip(tmp_path, "venv_no_idx_1")
        with pytest.raises(audio_decoder_mod.AudioDecoderInstallError):
            audio_decoder_mod.repair_audio_decoder(
                tmp_path / "data_no_idx_1",
                python_executable=venv_off,
                env={
                    "PIP_NO_INDEX": "1",
                    "PIP_FIND_LINKS": "",
                    "OPENVTS_PIP_INDEX": idx_url,
                    "OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP": "1",
                },
                total_timeout=90.0,
                attempt_timeout=60.0,
                pip_timeout=20.0,
                pip_retries=0,
                probe_timeout=20.0,
            )
        assert audio_decoder_mod.probe_audio_decoder(venv_off).ready is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
