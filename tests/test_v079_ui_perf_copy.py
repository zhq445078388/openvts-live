"""v0.7.9 UI responsiveness, lifecycle safety and plain-language copy regressions."""

from __future__ import annotations

import os
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def _app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_wav(path: Path, *, rate: int = 24000, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x10" * (rate // 10) * channels)
    return path


def test_settings_dialog_full_voice_probe_runs_off_gui_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    from openvts_live.models.config import AppConfig
    from openvts_live.storage import gpt_sovits_assets
    from openvts_live.storage import hardware as hw_mod
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.tts import gpu_runtime as gpu_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    repo = AssetRepository(base_dir=tmp_path / "data")
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)
    main_ident = threading.get_ident()
    gsv_calls: list[tuple[int, bool]] = []
    gpu_calls: list[int] = []

    def _fake_gsv(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        gsv_calls.append((threading.get_ident(), bool(kwargs.get("check_python_deps"))))
        return {"ready": False, "reason_zh": "缺少语音模型"}

    def _fake_gpu(*_args: Any, **_kwargs: Any):
        gpu_calls.append(threading.get_ident())
        return gpu_mod.TorchGPURuntime(
            available=False,
            backend="cpu",
            vendor="CPU",
            device="cpu",
            reason="当前使用 CPU 运行，未启用显卡加速。",
        )

    monkeypatch.setattr(gpt_sovits_assets, "gpt_sovits_runtime_status", _fake_gsv)
    monkeypatch.setattr(gpu_mod, "detect_torch_gpu_runtime", _fake_gpu)
    monkeypatch.setattr(
        hw_mod,
        "probe_hardware",
        lambda **_kw: {
            "allowed_tiers": ["low", "medium", "high", "xhigh"],
            "tier_restrictions": {},
            "best_gpu": None,
            "recommended_tier": "low",
        },
    )

    dlg = SettingsDialog(repo)
    try:
        assert dlg.wait_for_voice_environment_refresh(5000) is True
        # Switching tier must not block the GUI thread with the full dependency probe.
        med_idx = dlg.tts_tier_combo.findData("medium")
        assert med_idx >= 0
        dlg.tts_tier_combo.setCurrentIndex(med_idx)
        assert dlg.wait_for_voice_environment_refresh(5000) is True
    finally:
        dlg.close()
        dlg.deleteLater()
        sd_mod.drain_active_settings_workers(wait_ms=1000)
        _app().processEvents()

    full_probes = [(tid, flag) for tid, flag in gsv_calls if flag]
    assert full_probes, "full dependency probe should run for the async refresh"
    assert all(tid != main_ident for tid, _flag in full_probes)
    assert all(flag is False for tid, flag in gsv_calls if tid == main_ident)
    assert gpu_calls
    assert all(tid != main_ident for tid in gpu_calls)


def test_settings_dialog_stale_async_result_is_ignored(tmp_path: Path) -> None:
    _app()
    from openvts_live.models.config import AppConfig
    from openvts_live.storage import hardware as hw_mod
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.tts import gpu_runtime as gpu_mod
    from openvts_live.ui.widgets import settings_dialog as sd_mod
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    repo = AssetRepository(base_dir=tmp_path / "data")
    cfg = AppConfig()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            hw_mod,
            "probe_hardware",
            lambda **_kw: {
                "allowed_tiers": ["low", "medium", "high", "xhigh"],
                "tier_restrictions": {},
                "best_gpu": None,
                "recommended_tier": "low",
            },
        )
        dlg = SettingsDialog(repo)
        try:
            assert dlg.wait_for_voice_environment_refresh(5000) is True
            dlg._voice_env_seq = 50
            stale = {
                "runtime_dir": str(tmp_path / "tts_runtime"),
                "tier": "low",
                "gate": sd_mod._default_probe_gate(),
                "blocked": False,
                "gsv_st": {"ready": True, "reason_zh": ""},
                "c3_st": {"ready": False},
                "idx_status": None,
                "gpu_rt": gpu_mod.TorchGPURuntime(
                    available=False, backend="cpu", vendor="CPU", device="cpu"
                ),
                "hardware_report": {"allowed_tiers": ["low", "medium", "high", "xhigh"]},
                "tier_ready": None,
            }
            dlg._on_voice_env_status_ready(49, stale)
            assert "已就绪" not in dlg.voicelab_status_badge.text()

            fresh = dict(stale, gsv_st={"ready": False, "reason_zh": "缺少语音模型"})
            dlg._on_voice_env_status_ready(50, fresh)
            assert "尚未就绪" in dlg.voicelab_status_badge.text()
        finally:
            dlg.close()
            dlg.deleteLater()
            sd_mod.drain_active_settings_workers(wait_ms=1000)
            _app().processEvents()
    finally:
        monkeypatch.undo()


def test_ui_readiness_never_probes_retired_moss_nano(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    from openvts_live.storage import gpt_sovits_assets, moss_nano_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.voice_readiness import get_ui_voice_model_readiness
    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"
    tts_dir.mkdir()
    stt_dir.mkdir()
    (stt_dir / "model.int8.onnx").write_bytes(b"m")
    (stt_dir / "tokens.txt").write_text("t", encoding="utf-8")
    (stt_dir / "silero_vad.onnx").write_bytes(b"v")
    moss_called: list[str] = []
    monkeypatch.setattr(
        moss_nano_assets,
        "moss_nano_runtime_status",
        lambda *_a, **_k: (moss_called.append("moss"), {"ready": True})[1],
    )
    monkeypatch.setattr(
        gpt_sovits_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_k: {"ready": True, "weights_ready": True, "code_ready": True},
    )
    readiness = get_ui_voice_model_readiness(tts_dir, stt_dir)
    assert readiness["tts_ready"] is True
    assert readiness["stt_all_ready"] is True
    assert readiness["all_ready"] is True
    assert moss_called == []

    repo = AssetRepository(base_dir=tmp_path / "data")
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(tts_dir)
    cfg.audio.stt_models_dir = str(stt_dir)
    repo.save_config(cfg)
    panel = VoicePackPanel(repo)
    try:
        assert panel.readiness()["tts_ready"] is True
    finally:
        panel.close()
        panel.deleteLater()
    rv = RunningViewWidget(repo)
    try:
        rv.refresh_status()
        assert rv._tts_ready is True
    finally:
        rv.close()
        rv.deleteLater()
    assert moss_called == []


def test_preflight_worker_cancels_early_and_stop_is_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import preflight_panel as pf_mod
    from openvts_live.ui.widgets.preflight_panel import (
        PreflightCheckPanel,
        drain_active_preflight_workers,
    )

    repo = AssetRepository(base_dir=tmp_path / "data")
    release_first = threading.Event()
    started_first = threading.Event()
    calls = {"n": 0}

    class _FakeCollect:
        def __call__(
            self,
            _repo: Any,
            *,
            vts_ready: bool,
            cancel_event: threading.Event | None = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            del vts_ready
            calls["n"] += 1
            if calls["n"] == 1:
                started_first.set()
                # Deliberately ignore cancel_event to prove the UI stop path does not wait.
                release_first.wait(2.0)
                return {"cancelled": True}
            if cancel_event is not None and cancel_event.is_set():
                return {"cancelled": True}
            return {
                "llm_state": "ok",
                "llm_reason": "",
                "tts_ready": False,
                "tts_tier_ready": False,
                "stt_ready": False,
                "vts_ready": False,
                "in_devices": [],
                "vc_names": [],
            }

    collect = _FakeCollect()
    monkeypatch.setattr(pf_mod, "collect_preflight_snapshot", collect)
    panel = PreflightCheckPanel(repo, async_check=True)
    try:
        assert started_first.wait(2.0) is True
        t0 = time.perf_counter()
        panel.recheck()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.2, f"recheck blocked for {elapsed:.3f}s waiting on old worker"
        assert panel.wait_for_recheck(3000) is True
        for _ in range(5):
            app.processEvents()
        assert panel.summary_label.text() == "已就绪 1/6"
    finally:
        release_first.set()
        panel.close()
        panel.deleteLater()
        drain_active_preflight_workers(wait_ms=2000)
        app.processEvents()

    # A pre-cancelled worker exits before running or emitting any snapshot.
    worker = pf_mod._PreflightWorker(repo, 7, vts_ready=False)
    emitted: list[tuple[int, Any]] = []
    worker.snapshot_ready.connect(lambda gen, snap: emitted.append((gen, snap)))
    worker.request_cancel()
    worker.run()
    assert emitted == []


def test_invalidate_preview_engine_closes_in_background_and_blocks_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openvts_live.ui.widgets import voice_picker as vp_mod

    class _BlockingCloseEngine:
        def __init__(self) -> None:
            self.closed = False
            self.close_ident: int | None = None
            self.started = threading.Event()

        def close(self) -> None:
            self.started.set()
            self.close_ident = threading.get_ident()
            return None

    main_ident = threading.get_ident()
    gate = threading.Event()
    engine = _BlockingCloseEngine()

    def _close_with_gate() -> None:
        engine.started.set()
        gate.wait(2.0)
        engine.close_ident = threading.get_ident()
        engine.closed = True

    engine.close = _close_with_gate  # type: ignore[method-assign]
    vp_mod.invalidate_cached_preview_engine()
    entry = vp_mod._acquire_cached_preview_engine(("perf",), lambda: engine)
    assert entry.engine is engine
    vp_mod._release_cached_preview_engine(entry)

    t0 = time.perf_counter()
    vp_mod.invalidate_cached_preview_engine()
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.15, f"invalidate blocked the caller for {elapsed:.3f}s"
    assert engine.started.wait(1.0) is True
    assert engine.closed is False

    created: list[Any] = []
    factory_called = threading.Event()

    def _factory() -> Any:
        factory_called.set()
        eng = _BlockingCloseEngine()
        created.append(eng)
        return eng

    acquired: list[Any] = []

    def _acquire() -> None:
        acquired.append(vp_mod._acquire_cached_preview_engine(("perf2",), _factory))

    worker = threading.Thread(target=_acquire, daemon=True)
    worker.start()
    time.sleep(0.05)
    # New engine creation waits until the retired native engine has finished closing.
    assert factory_called.is_set() is False
    gate.set()
    worker.join(timeout=2.0)
    assert factory_called.is_set() is True
    assert acquired and acquired[0].engine is created[0]
    assert engine.closed is True
    assert engine.close_ident != main_ident
    vp_mod.invalidate_cached_preview_engine()
    assert vp_mod.wait_for_preview_engine_closes(2000) is True


def test_voice_mixer_opens_without_main_thread_hashing_and_verifies_async(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    from openvts_live.models.assets import VoiceGender, VoicePack, VoiceTrack, VoiceTrackSourceType
    from openvts_live.storage import voice_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    repo = AssetRepository(base_dir=tmp_path / "data")
    raw = _write_wav(tmp_path / "raw.wav", rate=48000, channels=1)
    eff = _write_wav(tmp_path / "eff.wav", rate=24000, channels=1)
    pack = VoicePack(
        id="v_perf_hash",
        name="哈希测试",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(eff)],
                original_file_paths=[str(raw)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    repo.save_voice_pack(pack)
    loaded = repo.get_voice_pack(pack.id)
    assert loaded is not None
    assert loaded.tracks[0].managed_media
    main_ident = threading.get_ident()
    hash_calls: list[int] = []
    real_sha = voice_assets._sha256_file

    def _spy_sha(path: Path) -> str:
        hash_calls.append(threading.get_ident())
        return real_sha(path)

    monkeypatch.setattr(voice_assets, "_sha256_file", _spy_sha)
    dlg = VoiceMixerDialog(repo, initial_pack=loaded, data_dir=repo.base_dir)
    try:
        # Constructor rendered the controls via metadata-only validation.
        assert dlg._tracks[0].import_state == "ready"
        assert all(tid != main_ident for tid in hash_calls)
        assert dlg.wait_for_bundle_media_verification(3000) is True
        assert hash_calls
        assert all(tid != main_ident for tid in hash_calls)
    finally:
        dlg.close()
        dlg.deleteLater()
        _app().processEvents()

    # Corrupted bytes with the same size are caught by the async full verification.
    bundle_dir = repo.voice_bundle_dir(loaded.id)
    entry = next(
        e for e in loaded.tracks[0].managed_media if str(e.get("role")) == "effective"
    )
    target = bundle_dir / str(entry["rel_path"])
    raw_bytes = bytearray(target.read_bytes())
    raw_bytes[-1] ^= 0xFF
    target.write_bytes(bytes(raw_bytes))
    dlg2 = VoiceMixerDialog(repo, initial_pack=loaded, data_dir=repo.base_dir)
    try:
        assert dlg2.wait_for_bundle_media_verification(3000) is True
        assert dlg2._tracks[0].import_state == "failed"
        assert "校验未通过" in dlg2._tracks[0].import_detail
    finally:
        dlg2.close()
        dlg2.deleteLater()
        _app().processEvents()


def test_settings_saved_refreshes_running_view_once(tmp_path: Path) -> None:
    from openvts_live.models.config import AppConfig, AudioConfig
    from openvts_live.ui.window import OpenVTSMainWindow

    cfg = AppConfig(
        data_dir=str(tmp_path),
        audio=AudioConfig(tts_runtime_dir="D:/tts_runtime"),
    )
    rv_refreshes: list[int] = []

    class _Home:
        def __init__(self) -> None:
            self.running_view = SimpleNamespace(
                refresh_status=lambda: rv_refreshes.append(1)
            )

        def on_config_updated(self, _cfg: object) -> None:
            pass

        def refresh_voice_pack_state(self, *, reload_models: bool = True) -> None:
            del reload_models
            self.running_view.refresh_status()

    fake = SimpleNamespace(
        vts_controller=None,
        tts_service=None,
        _tts_models_dir=cfg.audio.tts_runtime_dir,
        _hardware_report={"allowed_tiers": ["low"]},
        home_page=_Home(),
    )
    OpenVTSMainWindow._on_settings_saved(fake, cfg)  # type: ignore[arg-type]
    assert rv_refreshes == [1]


def test_startup_storage_migration_does_not_pre_discover_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import storage_migration as sm
    from openvts_live.ui import window as win_mod

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(
        sm,
        "plan_storage_migration",
        lambda *_a, **_k: pytest.fail("startup should not run a separate discovery pass"),
    )
    calls: list[Path] = []

    def _migrate(data_dir: Path, **_kwargs: Any) -> dict[str, Any]:
        calls.append(Path(data_dir))
        return {"status": "noop", "message_zh": ""}

    monkeypatch.setattr(sm, "migrate_storage", _migrate)
    report = win_mod._run_startup_storage_migration(tmp_path)
    assert report == {"status": "noop", "message_zh": ""}
    assert calls == [tmp_path]


def test_user_facing_copy_is_plain_and_keeps_legal_or_technical_details(
    tmp_path: Path,
) -> None:
    from openvts_live.ui.voice_copy import (
        VOICE_DATA_MIGRATION_HINT_ZH,
        VOICE_ENV_REPAIR_HINT_ZH,
        voice_gate_tooltip,
        voice_gate_user_hint,
    )
    from openvts_live.ui.widgets.voice_install_dialog import (
        _TIER_DESCRIPTIONS_ZH,
        TIER_FRIENDLY_ZH,
        build_voice_install_confirm_copy,
    )

    banned = (
        "NOT_FULLY_CLEARED",
        "R9700",
        "零 HTTP",
        "匿名管道",
        "GGML 1.x",
        "私有 Python",
        "--migrate-storage",
        "runtime/python",
        "已实测",
        "已禁止",
        "配方指纹",
        "0.7.8",
    )
    for text in [*TIER_FRIENDLY_ZH.values(), *_TIER_DESCRIPTIONS_ZH.values()]:
        assert all(word not in text for word in banned)
    for tier in ("low", "medium", "high", "xhigh"):
        _title, body = build_voice_install_confirm_copy(tier)
        assert all(word not in body for word in banned)
    xhigh_title, xhigh_body = build_voice_install_confirm_copy("xhigh")
    assert "超高档" in xhigh_title
    assert "许可" in xhigh_body

    private_gate = {
        "blocked": True,
        "blocked_reason": "private_python_invalid",
        "hint_zh": "私有 Python 缺失或无效，请通过应用安装/修复流程恢复 runtime/python。",
    }
    migration_gate = {
        "blocked": True,
        "blocked_reason": "outside_install_root",
        "hint_zh": "外部语音运行目录已阻断；请运行 --migrate-storage 迁移存储。",
    }
    assert voice_gate_user_hint(private_gate) == VOICE_ENV_REPAIR_HINT_ZH
    assert voice_gate_user_hint(migration_gate) == VOICE_DATA_MIGRATION_HINT_ZH
    assert "私有 Python" not in voice_gate_user_hint(private_gate)
    assert "--migrate-storage" not in voice_gate_user_hint(migration_gate)
    assert "runtime/python" in voice_gate_tooltip(private_gate)
    assert "--migrate-storage" in voice_gate_tooltip(migration_gate)

    # Voice editor tooltips keep engine details without exposing internal cache jargon.
    _app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.voice_picker import VoiceMixerDialog

    repo = AssetRepository(base_dir=tmp_path / "data")
    mixer = VoiceMixerDialog(repo)
    try:
        tip = mixer.blend_tip_label.toolTip()
        assert "GPT-SoVITS v2ProPlus" in tip
        assert "配方指纹" not in tip and "唯一捏声" not in tip
        assert "配方指纹" not in mixer.target_register_combo.toolTip()
    finally:
        mixer.close()
        mixer.deleteLater()
