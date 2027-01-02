"""Regression coverage for v0.7.12 GPT-SoVITS fast-probe and bridge tier routing."""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig, AudioConfig
from openvts_live.storage import voice_env_guard
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.gpt_sovits_assets import (
    DEFAULT_GPT_SOVITS_FILES,
    REQUIRED_LEAN_CODE_FILES,
    GptSovitsSourceConfig,
    gpt_sovits_runtime_status,
    write_gpt_sovits_ready_stamp,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.cosyvoice3_engine import (
    CosyVoice3TTSEngine,
    OpenVoiceNeutralReferenceGenerator,
)
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets.voice_install_dialog import build_voice_install_confirm_copy

BRIDGE_FIRST_FRAME_ERROR = (
    "gpt-sovits-low 首帧异常: {'type': 'error', "
    "'error': \"ModuleNotFoundError: No module named 'torch'\"}; stderr="
)
BRIDGE_REASON = (
    "高档多轨/未定稿试听需要标准档 GPT-SoVITS v2ProPlus（低档/标准档）提供参考音桥接。"
    f"原始错误：{BRIDGE_FIRST_FRAME_ERROR}"
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path) -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "data" / "tts_runtime")
    repo.save_config(cfg)
    return repo


def _set_mixer_track_ready(mixer: Any, wav_path: Path) -> None:
    track = mixer._tracks[0]
    track.source_type = VoiceTrackSourceType.FILES
    track.file_paths = [str(wav_path)]
    track.active_paths = [str(wav_path)]
    track.import_state = "ready"
    track.denoise = False
    track.label = wav_path.name
    mixer._rebuild_track_rows()


def _write_wav(path: Path, *, freq: float = 220.0) -> Path:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (
        3000.0 * np.sin(2.0 * np.pi * freq * np.arange(2400, dtype=np.float32) / 24000.0)
    ).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(samples.tobytes())
    return path


def _two_track_pack(tmp_path: Path) -> VoicePack:
    ref_a = _write_wav(tmp_path / "ref_a.wav", freq=220.0)
    ref_b = _write_wav(tmp_path / "ref_b.wav", freq=330.0)
    return VoicePack(
        id="vp_v0712_bridge",
        name="双轨未定稿声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_a)],
                weight=1.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_b)],
                weight=1.0,
            ),
        ],
    )


def _populate_gpt_layout(
    install_root: Path,
    *,
    torch_in: Path | None = None,
    pth_lines: list[str] | None = None,
    write_stamp: bool = False,
) -> tuple[Path, Path, Path, GptSovitsSourceConfig, dict[str, str]]:
    rt = install_root / "data" / "tts_runtime"
    root = rt / "gpt_sovits_v2proplus"
    weights_dir = root / "weights"
    code_dir = root / "repo"
    pydeps_dir = root / "pydeps"
    pydeps_dir.mkdir(parents=True, exist_ok=True)

    py_dir = install_root / "runtime" / "python"
    py_dir.mkdir(parents=True, exist_ok=True)
    py_exe = py_dir / "python.exe"
    py_exe.write_bytes(b"MZ-private-python")
    if pth_lines is not None:
        (py_dir / "python311.dll").write_bytes(b"MZ-private-python-dll")
        (py_dir / "python311._pth").write_text("\n".join(pth_lines) + "\n", encoding="utf-8")
    app_dir = install_root / "runtime" / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "launch_app.py").write_text("# launch\n", encoding="utf-8")

    digests: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for spec in DEFAULT_GPT_SOVITS_FILES:
        target = weights_dir / spec.rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = f"v0712-weight:{spec.rel_path}".encode()
        target.write_bytes(payload)
        digests[spec.rel_path] = hashlib.sha256(payload).hexdigest()
        sizes[spec.rel_path] = len(payload)
    for rel in REQUIRED_LEAN_CODE_FILES:
        target = code_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# lean\n", encoding="utf-8")

    if torch_in is not None:
        torch_dir = torch_in / "torch"
        torch_dir.mkdir(parents=True, exist_ok=True)
        (torch_dir / "__init__.py").write_text("__version__ = '2.6.0+cpu'\n", encoding="utf-8")

    cfg = GptSovitsSourceConfig(
        verify_sha256=True,
        file_sha256_overrides=digests,
        file_size_overrides=sizes,
    )
    if write_stamp:
        write_gpt_sovits_ready_stamp(
            root,
            digests=digests,
            python_exe=str(py_exe),
            pydeps_dir=str(pydeps_dir),
            code_dir=str(code_dir),
            install_root=install_root,
            data_dir=install_root / "data",
        )
    return rt, root, py_exe, cfg, digests


def _pump_until(app: QApplication, predicate: Any, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def test_half_installed_gpt_sovits_fast_probe_rejects_missing_torch_without_stamp(
    tmp_path: Path,
) -> None:
    rt, _root, py_exe, cfg, _digests = _populate_gpt_layout(tmp_path / "app")
    assert py_exe.is_file()
    assert not (rt / "gpt_sovits_v2proplus" / ".gpt_sovits_ready.json").exists()

    status = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status["ready"] is False
    assert status["python_ready"] is False
    assert status["ready_stamp_valid"] is False
    assert status["python_deps_static_checked"] is True
    assert status["torch_static_found"] is False
    assert "torch" in status["missing_python_deps"]
    assert "torch" in status["reason_zh"]
    assert "标准档" in status["reason_zh"]

    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=rt,
        tier="low",
        source_config=cfg,
    )
    try:
        assert engine.is_real_model_ready() is False
        assert engine._worker is None
        with pytest.raises(RuntimeError, match="not_ready"):
            engine.synthesize("你好。", voice_profile=_two_track_pack(tmp_path))
        assert engine._worker is None
    finally:
        engine.close()


def test_complete_install_relative_stamp_survives_copy_delete_fast_probe(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "disk_a" / "NakaLive"
    pydeps = source_root / "data" / "tts_runtime" / "gpt_sovits_v2proplus" / "pydeps"
    _rt, _gsv_root, _py, cfg, _digests = _populate_gpt_layout(
        source_root, torch_in=pydeps, write_stamp=True
    )
    status_a = gpt_sovits_runtime_status(
        source_root / "data" / "tts_runtime",
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_a["ready"] is True
    assert status_a["ready_stamp_valid"] is True
    assert status_a["python_deps_static_checked"] is True
    assert status_a["torch_static_found"] is True

    dest_root = tmp_path / "disk_b" / "MovedNakaLive"
    shutil.copytree(source_root, dest_root)
    shutil.rmtree(source_root)
    status_b = gpt_sovits_runtime_status(
        dest_root / "data" / "tts_runtime",
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_b["ready"] is True
    assert status_b["ready_stamp_valid"] is True
    for key in ("runtime_dir", "weights_dir", "code_dir", "python_exe", "pydeps_dir"):
        assert Path(status_b[key]).resolve().is_relative_to(dest_root.resolve())
        assert "disk_a" not in str(status_b[key])


def test_embeddable_pth_controls_torch_visibility_in_both_probes(tmp_path: Path) -> None:
    install_root = tmp_path / "embeddable_app"
    site_packages = install_root / "runtime" / "python" / "Lib" / "site-packages"
    rt, _root, py_exe, cfg, _digests = _populate_gpt_layout(
        install_root,
        torch_in=site_packages,
        pth_lines=["."],
    )
    status_hidden = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_hidden["ready"] is False
    assert status_hidden["torch_static_found"] is False
    wheel_hidden = voice_env_guard._inspect_private_torch_wheel(
        install_root,
        rt,
        python_exe=py_exe,
        pydeps_dir=None,
    )
    assert wheel_hidden["found"] is False

    (py_exe.parent / "python311._pth").write_text(
        ".\nLib/site-packages\n",
        encoding="utf-8",
    )
    status_visible = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_visible["ready"] is True
    assert status_visible["torch_static_found"] is True
    wheel_visible = voice_env_guard._inspect_private_torch_wheel(
        install_root,
        rt,
        python_exe=py_exe,
        pydeps_dir=None,
    )
    assert wheel_visible["found"] is True


def test_ignored_exe_pth_is_not_merged_when_versioned_dll_pth_applies(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "dll_pth_app"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    rt, _root, py_exe, cfg, _digests = _populate_gpt_layout(
        install_root,
        torch_in=site_packages,
        pth_lines=["python311.zip", "."],
    )
    assert (py_dir / "python311.dll").is_file()
    assert (py_dir / "python311._pth").is_file()
    (py_dir / "python._pth").write_text(
        ".\nLib/site-packages\nimport site\n",
        encoding="utf-8",
    )
    status = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status["ready"] is False
    assert status["torch_static_found"] is False
    wheel = voice_env_guard._inspect_private_torch_wheel(
        install_root,
        rt,
        python_exe=py_exe,
        pydeps_dir=None,
    )
    assert wheel["found"] is False


def test_uncommented_import_site_enables_default_site_packages(tmp_path: Path) -> None:
    install_root = tmp_path / "import_site_app"
    py_dir = install_root / "runtime" / "python"
    site_packages = py_dir / "Lib" / "site-packages"
    rt, _root, py_exe, cfg, _digests = _populate_gpt_layout(
        install_root,
        torch_in=site_packages,
        pth_lines=["python311.zip", ".", "import site"],
    )
    assert not (py_dir / "python._pth").exists()
    assert "Lib/site-packages" not in (py_dir / "python311._pth").read_text(encoding="utf-8")
    status = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status["ready"] is True
    assert status["torch_static_found"] is True
    wheel = voice_env_guard._inspect_private_torch_wheel(
        install_root,
        rt,
        python_exe=py_exe,
        pydeps_dir=None,
    )
    assert wheel["found"] is True


def test_explicit_empty_pydeps_dir_does_not_use_unloaded_default_pydeps(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "custom_pydeps_app"
    default_pydeps = (
        install_root / "data" / "tts_runtime" / "gpt_sovits_v2proplus" / "pydeps"
    )
    rt, _root, py_exe, cfg, _digests = _populate_gpt_layout(
        install_root,
        torch_in=default_pydeps,
        pth_lines=["."],
    )
    control = gpt_sovits_runtime_status(
        rt,
        source_config=cfg,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert control["ready"] is True
    assert control["torch_static_found"] is True
    assert Path(control["pydeps_dir"]).resolve() == default_pydeps.resolve()

    custom_pydeps = install_root / "custom_pydeps"
    custom_pydeps.mkdir(parents=True, exist_ok=True)
    cfg_custom = replace(cfg, pydeps_dir=str(custom_pydeps))
    status = gpt_sovits_runtime_status(
        rt,
        source_config=cfg_custom,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status["ready"] is False
    assert status["python_ready"] is False
    assert status["torch_static_found"] is False
    assert "torch" in status["missing_python_deps"]
    assert Path(status["pydeps_dir"]).resolve() == custom_pydeps.resolve()
    search_dirs = {Path(item).resolve() for item in status["torch_search_dirs"]}
    assert default_pydeps.resolve() not in search_dirs
    assert custom_pydeps.resolve() in search_dirs
    wheel = voice_env_guard._inspect_private_torch_wheel(
        install_root,
        rt,
        python_exe=py_exe,
        pydeps_dir=str(custom_pydeps),
    )
    assert wheel["found"] is False


def test_custom_external_python_uses_its_own_site_packages_without_stamp(
    tmp_path: Path,
) -> None:
    install_root = tmp_path / "app"
    rt, _root, _private_py, cfg, _digests = _populate_gpt_layout(install_root)
    external_py = tmp_path / "custom_python" / "python.exe"
    external_py.parent.mkdir(parents=True, exist_ok=True)
    external_py.write_bytes(b"MZ-custom-python")
    external_torch = external_py.parent / "Lib" / "site-packages" / "torch"
    external_torch.mkdir(parents=True, exist_ok=True)
    (external_torch / "__init__.py").write_text("__version__ = '2.6.0'\n", encoding="utf-8")
    cfg_custom = replace(cfg, python_exe=str(external_py))

    status_ok = gpt_sovits_runtime_status(
        rt,
        source_config=cfg_custom,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_ok["ready"] is True
    assert status_ok["python_exe"] == str(external_py)
    assert status_ok["torch_static_found"] is True

    shutil.rmtree(external_torch)
    private_torch = install_root / "runtime" / "python" / "Lib" / "site-packages" / "torch"
    private_torch.mkdir(parents=True, exist_ok=True)
    (private_torch / "__init__.py").write_text("__version__ = '2.6.0'\n", encoding="utf-8")
    status_miss = gpt_sovits_runtime_status(
        rt,
        source_config=cfg_custom,
        verify_sha256=False,
        check_python_deps=False,
        allow_host_fallback=False,
    )
    assert status_miss["ready"] is False
    assert status_miss["torch_static_found"] is False


def test_neutral_reference_generator_wraps_bridge_dependency_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openvts_live.tts.gpt_sovits_engine as gsv_mod

    class _FakeBridge:
        engine_name = "gpt-sovits-v2proplus"

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def is_real_model_ready(self) -> bool:
            return True

        def runtime_status(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ready": True, "reason_zh": "ok"}

        def synthesize_neutral_anchor(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(BRIDGE_FIRST_FRAME_ERROR)

        def close(self) -> None:
            pass

    monkeypatch.setattr(gsv_mod, "GptSovitsV2ProPlusEngine", _FakeBridge)
    generator = OpenVoiceNeutralReferenceGenerator(runtime_dir=tmp_path / "rt")
    out_wav = tmp_path / "neutral.wav"
    with pytest.raises(RuntimeError) as exc_info:
        generator.generate_neutral_reference(
            "多轨未定稿测试。",
            out_wav=out_wav,
            out_meta=tmp_path / "neutral.json",
            voice_profile=_two_track_pack(tmp_path),
        )
    message = str(exc_info.value)
    assert "标准档 GPT-SoVITS v2ProPlus" in message
    assert "torch" in message
    assert "ModuleNotFoundError" in message
    assert "gpt-sovits-low 首帧异常" in message
    assert not out_wav.exists()


def test_high_and_xhigh_multitrack_bridge_failure_does_not_launch_duplicate_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openvts_live.tts.gpt_sovits_engine as gsv_mod

    class _FakeBridge:
        engine_name = "gpt-sovits-v2proplus"

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def is_real_model_ready(self) -> bool:
            return True

        def synthesize_neutral_anchor(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(BRIDGE_FIRST_FRAME_ERROR)

        def close(self) -> None:
            pass

    monkeypatch.setattr(gsv_mod, "GptSovitsV2ProPlusEngine", _FakeBridge)
    pack = _two_track_pack(tmp_path)
    rt = tmp_path / "tts_runtime"

    cosy = CosyVoice3TTSEngine(runtime_dir=rt)
    cosy_fallback_calls: list[Any] = []
    try:
        monkeypatch.setattr(cosy, "is_real_model_ready", lambda: True)
        monkeypatch.setattr(cosy, "_ensure_native_worker", lambda: object())
        monkeypatch.setattr(
            cosy,
            "_try_resolve_native_prompt",
            lambda **_kwargs: ("", "", "", False),
        )
        monkeypatch.setattr(
            cosy,
            "_get_fallback_engine",
            lambda **_kwargs: cosy_fallback_calls.append(True),
        )
        high_res = cosy.synthesize("多轨未定稿测试。", voice_profile=pack)
        assert high_res.samples.size == 0
        assert "标准档 GPT-SoVITS v2ProPlus" in high_res.synthesis_mode_detail
        assert "torch" in high_res.synthesis_mode_detail
        assert cosy_fallback_calls == []
    finally:
        cosy.close()

    xhigh = Indextts25TTSEngine(runtime_dir=rt)
    xhigh_fallback_calls: list[Any] = []
    try:
        monkeypatch.setattr(xhigh, "is_real_model_ready", lambda **_kwargs: True)
        monkeypatch.setattr(
            xhigh,
            "_get_fallback_engine",
            lambda **_kwargs: xhigh_fallback_calls.append(True),
        )
        xhigh_res = xhigh.synthesize("多轨未定稿测试。", voice_profile=pack)
        assert xhigh_res.samples.size == 0
        assert "标准档 GPT-SoVITS v2ProPlus" in xhigh_res.synthesis_mode_detail
        assert "ModuleNotFoundError" in xhigh_res.synthesis_mode_detail
        assert xhigh_fallback_calls == []
    finally:
        xhigh.close()


def _run_preview_worker(worker: vp_mod._VoicePreviewWorker) -> tuple[list[tuple[bool, str]], list[tuple[str, str]]]:
    app = _app()
    results: list[tuple[bool, str]] = []
    installs: list[tuple[str, str]] = []
    worker.finished_preview.connect(lambda ok, message: results.append((bool(ok), str(message))))
    worker.install_needed.connect(lambda tier, reason: installs.append((str(tier), str(reason))))
    worker.start()
    assert _pump_until(app, lambda: bool(results), timeout=8.0)
    worker.wait(5000)
    app.processEvents()
    return results, installs


def test_worker_routes_high_xhigh_bridge_failures_to_low_install(tmp_path: Path) -> None:
    app = _app()
    pack = _two_track_pack(tmp_path)
    rt = tmp_path / "tts_runtime"

    high_cfg = AudioConfig(tts_tier="high", tts_runtime_dir=str(rt))
    high_engine = CosyVoice3TTSEngine(runtime_dir=rt)
    high_engine.is_real_model_ready = lambda: True  # type: ignore[method-assign]
    high_engine.synthesize = lambda *_a, **_k: SynthesizedAudio(  # type: ignore[method-assign]
        samples=np.zeros(0, dtype=np.float32),
        engine_name=ENGINE_NAME_FALLBACK,
        synthesis_mode_detail=BRIDGE_FIRST_FRAME_ERROR,
    )
    try:
        high_worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=rt,
            audio_config=high_cfg,
            shared_engine=high_engine,
            use_engine_cache=False,
            headless=True,
            preview_text="你好。",
        )
        high_results, high_installs = _run_preview_worker(high_worker)
        assert high_results and high_results[-1][0] is False
        assert high_installs and high_installs[-1][0] == "low"
        assert "标准档 GPT-SoVITS v2ProPlus" in high_installs[-1][1]
        assert "No module named 'torch'" in high_installs[-1][1]
    finally:
        high_engine.close()

    xhigh_cfg = AudioConfig(tts_tier="xhigh", tts_runtime_dir=str(rt))
    xhigh_engine = Indextts25TTSEngine(runtime_dir=rt)
    xhigh_engine.is_real_model_ready = lambda **_k: True  # type: ignore[method-assign]
    xhigh_engine.synthesize = lambda *_a, **_k: SynthesizedAudio(  # type: ignore[method-assign]
        samples=np.zeros(0, dtype=np.float32),
        engine_name=ENGINE_NAME_FALLBACK,
        synthesis_mode_detail=BRIDGE_FIRST_FRAME_ERROR,
    )
    try:
        xhigh_worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=rt,
            audio_config=xhigh_cfg,
            shared_engine=xhigh_engine,
            use_engine_cache=False,
            headless=True,
            preview_text=(
                "第一段内容足够长以便进入分段试听流程，"
                "第二段内容也足够长以便继续验证超高档桥接错误归属。"
            ),
        )
        xhigh_results, xhigh_installs = _run_preview_worker(xhigh_worker)
        assert xhigh_results and xhigh_results[-1][0] is False
        assert xhigh_installs and xhigh_installs[-1][0] == "low"
        assert "超高档" in xhigh_installs[-1][1]
        assert "标准档" in xhigh_installs[-1][1]
    finally:
        xhigh_engine.close()

    exc_engine = CosyVoice3TTSEngine(runtime_dir=rt)
    exc_engine.is_real_model_ready = lambda: True  # type: ignore[method-assign]
    exc_engine.synthesize = lambda *_a, **_k: (_raise_bridge_module_not_found())  # type: ignore[method-assign]
    try:
        exc_worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=rt,
            audio_config=high_cfg,
            shared_engine=exc_engine,
            use_engine_cache=False,
            headless=False,
            preview_text="你好。",
        )
        exc_results, exc_installs = _run_preview_worker(exc_worker)
        assert exc_results and exc_results[-1][0] is False
        assert exc_installs and exc_installs[-1][0] == "low"
        assert "ModuleNotFoundError" in exc_installs[-1][1]
        assert "gpt-sovits-low" in exc_installs[-1][1]
        assert "标准档" in exc_installs[-1][1]
    finally:
        exc_engine.close()
    app.processEvents()


def _raise_bridge_module_not_found() -> Any:
    raise ModuleNotFoundError(BRIDGE_FIRST_FRAME_ERROR)


def _raise_missing_module(module_name: str) -> Any:
    raise ModuleNotFoundError(f"No module named '{module_name}'")


def _raise_import_error(module_name: str) -> Any:
    raise ImportError(f"cannot import name 'NativeModel' from '{module_name}'")


def _run_missing_module_preview(
    tmp_path: Path,
    *,
    tier: str,
    engine_kind: str,
    exc_factory: Any,
) -> tuple[list[tuple[bool, str]], list[tuple[str, str]]]:
    rt = tmp_path / "tts_runtime"
    cfg = AudioConfig(tts_tier=tier, tts_runtime_dir=str(rt))
    engine = (
        CosyVoice3TTSEngine(runtime_dir=rt)
        if engine_kind == "cosy"
        else Indextts25TTSEngine(runtime_dir=rt)
    )
    engine.is_real_model_ready = lambda **_k: True  # type: ignore[method-assign]
    engine.synthesize = lambda *_a, **_k: exc_factory()  # type: ignore[method-assign]
    try:
        worker = vp_mod._VoicePreviewWorker(
            _two_track_pack(tmp_path),
            models_dir=rt,
            audio_config=cfg,
            shared_engine=engine,
            use_engine_cache=False,
            headless=False,
            preview_text="你好。",
        )
        return _run_preview_worker(worker)
    finally:
        engine.close()


def _assert_active_tier_missing_dep_route(
    tmp_path: Path,
    *,
    tier: str,
    engine_kind: str,
    exc_factory: Any,
    expected_fragment: str,
) -> None:
    results, installs = _run_missing_module_preview(
        tmp_path,
        tier=tier,
        engine_kind=engine_kind,
        exc_factory=exc_factory,
    )
    assert results and results[-1][0] is False
    assert installs and installs[-1][0] == tier
    assert expected_fragment in installs[-1][1]
    assert "标准档 GPT-SoVITS v2ProPlus" not in installs[-1][1]


def test_worker_routes_own_missing_modules_back_to_active_tier(tmp_path: Path) -> None:
    app = _app()
    _assert_active_tier_missing_dep_route(
        tmp_path,
        tier="high",
        engine_kind="cosy",
        exc_factory=lambda: _raise_missing_module("cosyvoice"),
        expected_fragment="No module named 'cosyvoice'",
    )
    _assert_active_tier_missing_dep_route(
        tmp_path,
        tier="high",
        engine_kind="cosy",
        exc_factory=lambda: _raise_missing_module("torch"),
        expected_fragment="No module named 'torch'",
    )
    _assert_active_tier_missing_dep_route(
        tmp_path,
        tier="high",
        engine_kind="cosy",
        exc_factory=lambda: _raise_import_error("cosyvoice"),
        expected_fragment="ImportError: cannot import name 'NativeModel' from 'cosyvoice'",
    )
    _assert_active_tier_missing_dep_route(
        tmp_path,
        tier="xhigh",
        engine_kind="indextts",
        exc_factory=lambda: _raise_missing_module("indextts"),
        expected_fragment="No module named 'indextts'",
    )
    _assert_active_tier_missing_dep_route(
        tmp_path,
        tier="xhigh",
        engine_kind="indextts",
        exc_factory=lambda: _raise_missing_module("torch"),
        expected_fragment="No module named 'torch'",
    )
    app.processEvents()


def test_missing_dep_install_tier_requires_bridge_attribution_for_dependency_errors() -> None:
    high_tier, high_reason = vp_mod._resolve_missing_dep_install_tier(
        "high",
        "ModuleNotFoundError: No module named 'cosyvoice'",
        dependency_exception=True,
    )
    assert high_tier == "high"
    assert "cosyvoice" in high_reason
    xhigh_tier, xhigh_reason = vp_mod._resolve_missing_dep_install_tier(
        "xhigh",
        "ModuleNotFoundError: No module named 'indextts'",
        dependency_exception=True,
    )
    assert xhigh_tier == "xhigh"
    assert "indextts" in xhigh_reason
    bridge_tier, bridge_reason = vp_mod._resolve_missing_dep_install_tier(
        "high",
        f"ModuleNotFoundError: {BRIDGE_FIRST_FRAME_ERROR}",
        dependency_exception=True,
    )
    assert bridge_tier == "low"
    assert "标准档 GPT-SoVITS v2ProPlus" in bridge_reason
    assert "No module named 'torch'" in bridge_reason


class _InstallAwarePreviewWorker(QObject):
    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    warning_raised = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    behaviors: list[tuple[str, ...]] = []
    created: list[_InstallAwarePreviewWorker] = []

    def __init__(self, pack: Any, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = False
        self.behavior = self.behaviors.pop(0) if self.behaviors else ("ok",)
        self.created.append(self)

    def start(self) -> None:
        self._running = True
        if self.behavior[0] == "install":
            tier = self.behavior[1]
            reason = self.behavior[2] if len(self.behavior) > 2 else BRIDGE_REASON
            self.install_needed.emit(tier, reason)
            self._running = False
            self.finished_preview.emit(False, reason)
            self.finished.emit()
            return
        self._running = False
        self.finished_preview.emit(True, "试听完成")
        self.finished.emit()

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self) -> None:
        self._running = False
        self.finished_preview.emit(False, "试听已取消")
        self.finished.emit()


def test_mixer_and_picker_install_low_then_retry_success_or_stop_looping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    title, body = build_voice_install_confirm_copy("low", reason=BRIDGE_REASON)
    assert title == "安装 / 修复标准档语音（低档/标准档）"
    assert "标准档" in body
    assert "No module named 'torch'" in body

    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(dict(kwargs))
        return True, "已安装"

    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", fake_prompt)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _InstallAwarePreviewWorker)
    report = {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}}

    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [("install", "low", BRIDGE_REASON), ("ok",)]
    mixer_ref = _write_wav(tmp_path / "mixer_ref.wav", freq=220.0)
    mixer = vp_mod.VoiceMixerDialog(repo, hardware_report=report)
    mixer.preview_tier_combo.setCurrentIndex(mixer.preview_tier_combo.findData("high"))
    mixer._is_headless_mode = lambda: False  # type: ignore[method-assign]
    _set_mixer_track_ready(mixer, mixer_ref)
    try:
        mixer._on_preview("normal")
        assert _pump_until(
            app,
            lambda: len(_InstallAwarePreviewWorker.created) >= 2
            and "试听完成" in mixer.preview_status_label.text(),
        )
        assert prompts[-1]["tier"] == "low"
        assert "高档" in prompts[-1]["reason"]
        assert mixer.preview_tier_combo.currentData() == "high"
        assert "试听完成" in mixer.preview_status_label.text()
    finally:
        mixer._stop_preview_worker()
        mixer.close()

    prompts.clear()
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [
        ("install", "low", BRIDGE_REASON),
        ("install", "low", BRIDGE_REASON),
    ]
    mixer_fail = vp_mod.VoiceMixerDialog(repo, hardware_report=report)
    mixer_fail.preview_tier_combo.setCurrentIndex(mixer_fail.preview_tier_combo.findData("high"))
    mixer_fail._is_headless_mode = lambda: False  # type: ignore[method-assign]
    _set_mixer_track_ready(mixer_fail, mixer_ref)
    try:
        mixer_fail._on_preview("normal")
        assert _pump_until(
            app,
            lambda: len(_InstallAwarePreviewWorker.created) >= 2
            and "标准档" in mixer_fail.preview_status_label.text(),
        )
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "low"
        assert "正在开始试听" not in mixer_fail.preview_status_label.text()
        assert "安装完成，正在开始试听" not in mixer_fail.preview_status_label.text()
        assert "No module named 'torch'" in mixer_fail.preview_status_label.text()
        assert mixer_fail.install_engine_btn.isHidden() is False
        assert mixer_fail._last_install_needed is not None
        assert mixer_fail._last_install_needed[0] == "low"

        _InstallAwarePreviewWorker.behaviors = [("install", "low", BRIDGE_REASON)]
        mixer_fail._on_preview("normal")
        assert _pump_until(app, lambda: len(_InstallAwarePreviewWorker.created) >= 3)
        app.processEvents()
        assert len(prompts) == 1
        assert "正在开始试听" not in mixer_fail.preview_status_label.text()
        assert "No module named 'torch'" in mixer_fail.preview_status_label.text()

        prompts.clear()
        _InstallAwarePreviewWorker.created = []
        _InstallAwarePreviewWorker.behaviors = [("ok",)]
        mixer_fail.install_engine_btn.click()
        assert prompts and prompts[-1]["tier"] == "low"
    finally:
        mixer_fail._stop_preview_worker()
        mixer_fail.close()

    prompts.clear()
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [("install", "low", BRIDGE_REASON), ("ok",)]
    picker = vp_mod.VoicePickerWidget(repo)
    picker._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        picker.select_voice("builtin_female")
        picker._on_preview_clicked()
        assert _pump_until(
            app,
            lambda: len(_InstallAwarePreviewWorker.created) >= 2
            and "试听完成" in picker.preview_status_label.text(),
        )
        assert len(prompts) == 1
        assert prompts[0]["tier"] == "low"
        assert "试听完成" in picker.preview_status_label.text()
    finally:
        picker._stop_preview_worker()
        picker.close()

    prompts.clear()
    _InstallAwarePreviewWorker.created = []
    _InstallAwarePreviewWorker.behaviors = [
        ("install", "low", BRIDGE_REASON),
        ("install", "low", BRIDGE_REASON),
    ]
    picker_fail = vp_mod.VoicePickerWidget(repo)
    picker_fail._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        picker_fail.select_voice("builtin_female")
        picker_fail._on_preview_clicked()
        assert _pump_until(
            app,
            lambda: len(_InstallAwarePreviewWorker.created) >= 2
            and "标准档" in picker_fail.preview_status_label.text(),
        )
        assert len(prompts) == 1
        assert "正在开始试听" not in picker_fail.preview_status_label.text()
        assert "No module named 'torch'" in picker_fail.preview_status_label.text()

        _InstallAwarePreviewWorker.behaviors = [("install", "low", BRIDGE_REASON)]
        picker_fail._on_preview_clicked()
        assert _pump_until(app, lambda: len(_InstallAwarePreviewWorker.created) >= 3)
        app.processEvents()
        assert len(prompts) == 1
        assert "正在开始试听" not in picker_fail.preview_status_label.text()
    finally:
        picker_fail._stop_preview_worker()
        picker_fail.close()


def test_mixer_inline_install_targets_low_when_high_ready_but_bridge_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    prompts: list[dict[str, Any]] = []

    def fake_prompt(_parent: Any, **kwargs: Any) -> tuple[bool, str]:
        prompts.append(dict(kwargs))
        return True, "已安装"

    monkeypatch.setattr(vp_mod, "prompt_and_install_voice_engine", fake_prompt)
    from openvts_live.ui.widgets import preflight_panel

    def fake_tier_ready(tier: str, _audio_cfg: Any, **_kwargs: Any) -> tuple[bool, str]:
        if tier == "high":
            return True, ""
        if tier == "low":
            return False, "标准档 GPT-SoVITS 尚未就绪：缺少 torch"
        return False, ""

    monkeypatch.setattr(preflight_panel, "tts_tier_runtime_ready", fake_tier_ready)
    report = {"allowed_tiers": ["low", "medium", "high", "xhigh"], "tier_restrictions": {}}
    mixer = vp_mod.VoiceMixerDialog(repo, hardware_report=report)
    mixer.preview_tier_combo.setCurrentIndex(mixer.preview_tier_combo.findData("high"))
    mixer._is_headless_mode = lambda: False  # type: ignore[method-assign]
    try:
        mixer._last_install_needed = None
        assert mixer._engine_runtime_ready() is False
        mixer._refresh_install_engine_btn()
        assert mixer.install_engine_btn.isHidden() is False
        mixer.install_engine_btn.click()
        app.processEvents()
        assert prompts and prompts[-1]["tier"] == "low"
        assert "标准档" in prompts[-1]["reason"]
    finally:
        mixer._stop_preview_worker()
        mixer.close()
