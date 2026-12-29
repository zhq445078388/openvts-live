"""Isolated v0.7.6 regressions for per-track reference denoise import and persistence."""

from __future__ import annotations

import contextlib
import os
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QDialog

from openvts_live.models.assets import (
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import (
    AssetRepository,
    _sanitize_voice_pack_for_transfer,
)
from openvts_live.tts import reference_import as ref_mod
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets import wizard as wizard_mod
from openvts_live.ui.widgets.asset_dialogs import voice_track_summary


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


def _make_wav(
    path: Path,
    *,
    sample_rate: int = 24000,
    duration: float = 0.2,
    freq: float = 320.0,
    amplitude: float = 0.2,
    channels: int = 1,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    mono = (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    if channels > 1:
        mono = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    pcm16 = (mono * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())
    return path


def _make_repo(tmp_path: Path) -> AssetRepository:
    return AssetRepository(base_dir=tmp_path / "data")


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
        "source_type": VoiceTrackSourceType.FILES,
        "voice_id": None,
        "file_paths": [str(path)],
        "label": path.name,
    }


class _CapturePreviewWorker(QObject):
    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    warning_raised = Signal(str)
    finished = Signal()

    def __init__(self, pack: VoicePack, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = True
        self.stop_called = False

    def start(self) -> None:
        self._running = True

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self) -> None:
        self.stop_called = True
        self._running = False
        self.finished_preview.emit(False, "试听已取消")
        self.finished.emit()


def test_voice_track_defaults_legacy_pack_and_transfer_sanitize(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "旧录音.wav")
    track = VoiceTrack(
        index=0,
        source_type=VoiceTrackSourceType.FILES,
        file_paths=[str(src)],
    )
    assert track.denoise is True
    assert track.original_file_paths == [str(src)]
    assert track.source_file_paths == [str(src)]

    repo = _make_repo(tmp_path)
    legacy_path = repo.voices_dir / "legacy_voice.json"
    legacy_path.write_text(
        (
            '{"id":"legacy_voice","name":"旧声线","is_builtin":false,'
            '"gender":"female","tracks":[{"index":0,"source_type":"files",'
            f'"file_paths":["{str(src).replace(chr(92), chr(92) * 2)}"],"weight":1.0'
            "}]}"
        ),
        encoding="utf-8",
    )
    loaded = repo.get_voice_pack("legacy_voice")
    assert loaded is not None
    legacy_track = loaded.tracks[0]
    assert legacy_track.denoise is True
    assert legacy_track.file_paths == [str(src)]
    assert legacy_track.original_file_paths == [str(src)]

    exported = _sanitize_voice_pack_for_transfer(loaded)
    assert exported.tracks[0].file_paths == []
    assert exported.tracks[0].original_file_paths == []
    assert exported.tracks[0].denoise is True


def test_voice_track_summary_prefers_original_names_and_legacy_fallback() -> None:
    cached = "data/cache/reference_denoise/abc123_v1.wav"
    original = "我的 原录音.wav"
    pack = VoicePack(
        id="summary_voice",
        name="原文件名",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[cached],
                original_file_paths=[original],
            )
        ],
    )
    assert voice_track_summary(pack) == original

    multi_pack = VoicePack(
        id="summary_voice_multi",
        name="多文件",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[cached, "data/cache/reference_denoise/def456_v1.wav"],
                original_file_paths=[original, "第二段.wav"],
            )
        ],
    )
    assert voice_track_summary(multi_pack) == f"{original} 等 2 个文件"

    legacy_pack = SimpleNamespace(
        tracks=[
            SimpleNamespace(
                source_type=VoiceTrackSourceType.FILES,
                file_paths=["旧预设录音.wav"],
            )
        ]
    )
    assert voice_track_summary(legacy_pack) == "旧预设录音.wav"


def test_reference_import_decode_denoise_cache_reuse_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _make_wav(
        tmp_path / "中文 参考.wav",
        sample_rate=16000,
        duration=0.2,
        channels=2,
        amplitude=0.2,
    )
    cache_dir = ref_mod.reference_cache_dir(tmp_path / "data")
    calls: list[tuple[Any, ...]] = []
    events: list[tuple[str, float | None, str]] = []

    def fake_denoise(samples: np.ndarray, sample_rate: int, progress=None, cancelled=None):
        del cancelled
        calls.append((samples.dtype, samples.shape, sample_rate))
        assert progress is not None
        progress(0.2)
        progress(0.6)
        progress(1.0)
        return (samples * 0.5).astype(np.float32)

    outputs = ref_mod.process_reference_track(
        [src],
        cache_dir,
        progress=lambda stage, fraction, detail: events.append((stage, fraction, detail)),
        denoiser=fake_denoise,
    )
    assert len(outputs) == 1
    output = outputs[0]
    assert output.is_file()
    assert output.parent == cache_dir
    assert calls == [(np.dtype("float32"), (4800,), 24000)]
    with wave.open(str(output), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 24000
        assert handle.getnframes() == 4800
        frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    assert float(np.max(np.abs(frames.astype(np.float32) / 32768.0))) == pytest.approx(
        0.1, abs=0.01
    )
    stages = [stage for stage, _, _ in events]
    assert "decode" in stages
    assert stages.count("denoise") >= 3
    assert "write" in stages
    assert events[-1][0] == "done" and events[-1][1] == 1.0
    numeric_fractions = [fraction for _, fraction, _ in events if fraction is not None]
    assert numeric_fractions == sorted(numeric_fractions)
    assert all(0.0 <= fraction <= 1.0 for fraction in numeric_fractions)

    reuse_events: list[tuple[str, float | None, str]] = []
    reused = ref_mod.process_reference_track(
        [src],
        cache_dir,
        progress=lambda stage, fraction, detail: reuse_events.append((stage, fraction, detail)),
        denoiser=fake_denoise,
    )
    assert reused == [output]
    assert len(calls) == 1
    assert any(stage == "cache" for stage, _, _ in reuse_events)

    _make_wav(
        tmp_path / "中文 参考.wav",
        sample_rate=24000,
        duration=0.1,
        freq=440.0,
        amplitude=0.3,
    )
    invalidated = ref_mod.process_reference_track([src], cache_dir, denoiser=fake_denoise)
    assert len(calls) == 2
    assert invalidated[0] != output
    assert invalidated[0].is_file()
    assert ref_mod.find_cached_output(src, cache_dir) == invalidated[0]

    output.unlink()
    ref_mod.write_pcm16_mono_wav(output, np.zeros(1200, dtype=np.float32), 24000)
    assert ref_mod.is_valid_cached_wav(output) is True
    with output.open("wb") as handle:
        handle.write(b"broken")
    assert ref_mod.find_cached_output(src, cache_dir) == invalidated[0]

    monkeypatch.setattr(ref_mod, "CACHE_FORMAT_VERSION", "v3")
    upgraded = ref_mod.process_reference_track([src], cache_dir, denoiser=fake_denoise)
    assert len(calls) == 3
    assert upgraded[0] != invalidated[0]
    assert upgraded[0].name.endswith("_v3.wav")


def test_reference_import_cancel_and_nonwav_uses_project_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _make_wav(tmp_path / "录音.wav", duration=0.4)
    cache_dir = tmp_path / "cache"
    cancelled = threading.Event()

    def cancelling_denoise(samples, sample_rate, progress=None, cancelled=None):
        del samples, sample_rate, progress
        if cancelled is not None:
            assert cancelled() is True
        raise InterruptedError("stop")

    cancelled.set()
    with pytest.raises(InterruptedError):
        ref_mod.process_reference_track(
            [src],
            cache_dir,
            cancelled=cancelled.is_set,
            denoiser=cancelling_denoise,
        )
    assert not list(cache_dir.glob("*.wav"))

    m4a = tmp_path / "中文素材.m4a"
    m4a.write_bytes(b"fake-m4a-bytes")
    transcode_calls: list[tuple[str, str, int]] = []

    def fake_transcode(cls, source_path: Path, dest_wav: Path, target_sr: int = 24000) -> Path:
        del cls
        transcode_calls.append((Path(source_path).name, Path(dest_wav).suffix, int(target_sr)))
        _make_wav(dest_wav, sample_rate=24000, duration=0.1)
        return dest_wav

    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    monkeypatch.setattr(
        OpenVoiceMixerTTSEngine,
        "_transcode_audio_to_wav",
        classmethod(fake_transcode),
    )

    outputs = ref_mod.process_reference_track(
        [m4a],
        cache_dir,
        denoiser=lambda samples, sample_rate, progress=None, cancelled=None: samples,
    )
    assert outputs and outputs[0].is_file()
    assert transcode_calls == [("中文素材.m4a", ".wav", 24000)]
    assert not list(cache_dir.glob(".decode_*.wav"))


def test_reference_pack_resolution_and_repository_cache_fallback(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "原始.wav")
    repo = _make_repo(tmp_path)
    cache_dir = ref_mod.reference_cache_dir(repo.base_dir)
    cached = ref_mod.process_reference_track(
        [src],
        cache_dir,
        denoiser=lambda samples, sample_rate, progress=None, cancelled=None: samples,
    )[0]
    pack = VoicePack(
        id="voice_ref",
        name="参考声线",
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(src)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    resolved = ref_mod.resolve_voice_pack_paths(pack, cache_dir)
    assert resolved.tracks[0].file_paths == [str(cached)]
    assert resolved.tracks[0].original_file_paths == [str(src)]

    pack.tracks[0] = resolved.tracks[0]
    cached_bytes = cached.read_bytes()
    src_bytes = src.read_bytes()
    repo.save_voice_pack(pack)
    bundle_dir = repo.voice_bundle_dir("voice_ref")
    loaded = repo.get_voice_pack("voice_ref")
    assert loaded is not None
    loaded_eff = Path(loaded.tracks[0].file_paths[0])
    loaded_orig = Path(loaded.tracks[0].original_file_paths[0])
    assert loaded_eff.parent == bundle_dir / "effective"
    assert loaded_orig.parent == bundle_dir / "originals"
    assert loaded_eff.read_bytes() == cached_bytes
    assert loaded_orig.read_bytes() == src_bytes

    # Deleting external cache does NOT break the self-contained preset bundle.
    cached.unlink()
    reloaded_no_cache = repo.get_voice_pack("voice_ref")
    assert reloaded_no_cache is not None
    assert Path(reloaded_no_cache.tracks[0].file_paths[0]) == loaded_eff
    assert loaded_eff.read_bytes() == cached_bytes
    assert Path(reloaded_no_cache.tracks[0].original_file_paths[0]) == loaded_orig
    assert loaded_orig.read_bytes() == src_bytes

    # Pure cache helper still falls back to original when cache WAV is deleted.
    fallback_resolved = ref_mod.resolve_voice_pack_paths(resolved, cache_dir)
    assert fallback_resolved.tracks[0].file_paths == [str(src)]
    assert fallback_resolved.tracks[0].original_file_paths == [str(src)]

    computed = ref_mod.cache_output_path(src, cache_dir)
    ref_mod.write_pcm16_mono_wav(computed, np.zeros(600, dtype=np.float32), 24000)
    # Repository keeps self-contained bundle effective WAV even if external cache changes.
    recomputed = repo.get_voice_pack("voice_ref")
    assert recomputed is not None
    assert Path(recomputed.tracks[0].file_paths[0]) == loaded_eff
    assert loaded_eff.read_bytes() == cached_bytes
    assert Path(recomputed.tracks[0].original_file_paths[0]) == loaded_orig
    assert loaded_orig.read_bytes() == src_bytes
    # Pure cache helper resolves to the newly created external cache WAV.
    assert ref_mod.resolve_voice_pack_paths(resolved, cache_dir).tracks[0].file_paths == [
        str(computed)
    ]

    disabled = pack.model_copy(
        update={
            "tracks": [
                pack.tracks[0].model_copy(
                    update={"denoise": False, "file_paths": [str(src)]}
                )
            ]
        }
    )
    assert ref_mod.resolve_voice_pack_paths(disabled, cache_dir).tracks[0].file_paths == [
        str(src)
    ]


def test_voice_mixer_background_import_progress_persist_reopen_and_switch_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    src = _make_wav(
        tmp_path / "参考 中文.wav",
        sample_rate=16000,
        duration=0.2,
        channels=2,
    )
    original_bytes = src.read_bytes()
    entered = threading.Event()
    gate = threading.Event()
    calls: list[tuple[Any, ...]] = []

    def fake_denoise(samples, sample_rate, progress=None, cancelled=None):
        calls.append((samples.dtype, samples.shape, sample_rate))
        entered.set()
        if progress is not None:
            progress(0.4)
        gate.wait(2.0)
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        if progress is not None:
            progress(1.0)
        return (samples * 0.6).astype(np.float32)

    monkeypatch.setattr(ref_mod, "load_denoise_callable", lambda: fake_denoise)
    _install_picker(monkeypatch, [_file_source(src)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert entered.wait(2.0)
        assert _pump(
            app,
            lambda: "45%" in mixer._track_import_widgets[0].status_label.text(),
            2.0,
        )
        running_text = mixer._track_import_widgets[0].status_label.text()
        assert "降噪" in running_text
        assert "已用" in running_text
        checkbox = mixer._track_import_widgets[0].denoise_checkbox
        assert checkbox.isChecked() is True
        track = mixer._tracks[0]
        assert track.import_state == "running"
        assert track.active_paths == []

        gate.set()
        assert _pump(app, lambda: mixer._tracks[0].import_state == "ready", 3.0)
        assert calls == [(np.dtype("float32"), (4800,), 24000)]
        assert "已降噪就绪" in mixer._track_import_widgets[0].status_label.text()
        cached = Path(track.active_paths[0])
        assert cached.is_file()
        assert cached.parent == ref_mod.reference_cache_dir(repo.base_dir)
        assert src.read_bytes() == original_bytes
        with wave.open(str(cached), "rb") as handle:
            assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) == (
                1,
                2,
                24000,
            )

        cached_bytes = cached.read_bytes()
        mixer.name_edit.setText("中文降噪声线")
        mixer._on_save()
        saved = mixer.saved_pack
        assert saved is not None
        assert saved.tracks[0].denoise is True
        assert saved.tracks[0].file_paths == [str(cached)]
        assert saved.tracks[0].original_file_paths == [str(src)]
        bundle_dir = repo.voice_bundle_dir(saved.id)
        loaded = repo.get_voice_pack(saved.id)
        assert loaded is not None
        bundle_eff = Path(loaded.tracks[0].file_paths[0])
        bundle_orig = Path(loaded.tracks[0].original_file_paths[0])
        assert bundle_eff.parent == bundle_dir / "effective"
        assert bundle_orig.parent == bundle_dir / "originals"
        assert bundle_eff.read_bytes() == cached_bytes
        assert bundle_orig.read_bytes() == original_bytes

        captured: list[_CapturePreviewWorker] = []

        def _preview_factory(pack: VoicePack, **kwargs: Any) -> _CapturePreviewWorker:
            worker = _CapturePreviewWorker(pack, **kwargs)
            captured.append(worker)
            return worker

        monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _preview_factory)
        reopened = vp_mod.VoiceMixerDialog(repo, initial_pack=loaded, data_dir=repo.base_dir)
        try:
            assert reopened._tracks[0].import_state == "ready"
            assert reopened._tracks[0].active_paths == [str(bundle_eff)]
            assert reopened._track_import_widgets[0].denoise_checkbox.isChecked() is True
            reopened._on_preview("normal")
            assert captured and captured[-1].pack.tracks[0].file_paths == [str(bundle_eff)]
            reopened._stop_preview_worker()
            app.processEvents()

            reopened._track_import_widgets[0].denoise_checkbox.setChecked(False)
            app.processEvents()
            assert reopened._tracks[0].denoise is False
            assert reopened._tracks[0].import_state == "disabled"
            assert "已改用原文件" in reopened._track_import_widgets[0].status_label.text()
            fallback_pack = reopened._build_pack_from_state(
                voice_id=loaded.id, name=loaded.name
            )
            assert fallback_pack is not None
            assert fallback_pack.tracks[0].denoise is False
            assert fallback_pack.tracks[0].file_paths == [str(bundle_orig)]
            assert fallback_pack.tracks[0].original_file_paths == [str(bundle_orig)]
            reopened._on_preview("normal")
            assert captured[-1].pack.tracks[0].file_paths == [str(bundle_orig)]
            reopened._stop_preview_worker()
            app.processEvents()

            reopened._track_import_widgets[0].denoise_checkbox.setChecked(True)
            assert _pump(app, lambda: reopened._tracks[0].import_state == "ready", 3.0)
            assert len(calls) == 1
            assert Path(reopened._tracks[0].active_paths[0]).read_bytes() == cached_bytes
            reopened._track_import_widgets[0].denoise_checkbox.setChecked(False)
            app.processEvents()

            reopened.name_edit.setText("中文降噪声线")
            reopened._on_save()
            disabled_saved = reopened.saved_pack
            assert disabled_saved is not None
            disabled_loaded = repo.get_voice_pack(disabled_saved.id)
            assert disabled_loaded is not None
            assert disabled_loaded.tracks[0].denoise is False
            assert Path(disabled_loaded.tracks[0].file_paths[0]).parent == bundle_dir / "originals"
            assert Path(disabled_loaded.tracks[0].file_paths[0]).read_bytes() == original_bytes
        finally:
            reopened.close()
    finally:
        gate.set()
        with contextlib.suppress(RuntimeError):
            mixer._shutdown_import_tasks()
        mixer.close()
        vp_mod.drain_active_import_threads(2000)


def test_voice_mixer_import_failure_retry_and_use_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    src = _make_wav(tmp_path / "失败重试.wav")
    attempts = {"count": 0}
    lock = threading.Lock()

    def flaky_denoise(samples, sample_rate, progress=None, cancelled=None):
        del sample_rate, progress, cancelled
        with lock:
            attempts["count"] += 1
            current = attempts["count"]
        if current == 1:
            raise RuntimeError("模拟降噪失败")
        return samples

    monkeypatch.setattr(ref_mod, "load_denoise_callable", lambda: flaky_denoise)
    _install_picker(monkeypatch, [_file_source(src)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        assert "降噪失败" in widgets.status_label.text()
        assert "模拟降噪失败" in widgets.status_label.text()
        assert widgets.retry_btn.isHidden() is False
        assert widgets.original_btn.isHidden() is False
        failed_pack = mixer._build_pack_from_state(voice_id="v_fail", name="失败")
        assert failed_pack is not None
        assert failed_pack.tracks[0].denoise is True
        assert failed_pack.tracks[0].file_paths == []
        assert failed_pack.tracks[0].original_file_paths == [str(src)]

        widgets.retry_btn.click()
        assert _pump(app, lambda: mixer._tracks[0].import_state == "ready", 3.0)
        assert attempts["count"] == 2
        assert mixer._tracks[0].active_paths
        assert Path(mixer._tracks[0].active_paths[0]).is_file()

        src2 = _make_wav(tmp_path / "再失败.wav", freq=440.0)
        with lock:
            attempts["count"] = 0
        _install_picker(monkeypatch, [_file_source(src2)])
        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "failed", 3.0)
        widgets = mixer._track_import_widgets[0]
        widgets.original_btn.click()
        app.processEvents()
        assert mixer._tracks[0].denoise is False
        assert widgets.denoise_checkbox.isChecked() is False
        assert mixer._tracks[0].import_state == "disabled"
        assert widgets.retry_btn.isHidden() is True
        assert widgets.original_btn.isHidden() is True
        original_pack = mixer._build_pack_from_state(voice_id="v_orig", name="原文件")
        assert original_pack is not None
        assert original_pack.tracks[0].file_paths == [str(src2)]
        assert original_pack.tracks[0].denoise is False
    finally:
        mixer.close()
        vp_mod.drain_active_import_threads(2000)


def test_voice_mixer_stale_source_switch_multitrack_remove_and_close_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = _make_repo(tmp_path)
    slow = _make_wav(tmp_path / "慢速A.wav", amplitude=0.1)
    fast = _make_wav(tmp_path / "快速B.wav", amplitude=0.35)
    extra = _make_wav(tmp_path / "多轨C.wav", amplitude=0.65)
    slow_entered = threading.Event()
    slow_release = threading.Event()
    extra_entered = threading.Event()
    extra_release = threading.Event()

    def amplitude_denoise(samples, sample_rate, progress=None, cancelled=None):
        del sample_rate
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if progress is not None:
            progress(0.5)
        if peak < 0.17:
            slow_entered.set()
            while not slow_release.is_set():
                if cancelled is not None and cancelled():
                    raise InterruptedError("cancelled")
                time.sleep(0.01)
        elif peak > 0.5:
            extra_entered.set()
            while not extra_release.is_set():
                if cancelled is not None and cancelled():
                    raise InterruptedError("cancelled")
                time.sleep(0.01)
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        return samples

    monkeypatch.setattr(ref_mod, "load_denoise_callable", lambda: amplitude_denoise)
    _install_picker(monkeypatch, [_file_source(slow), _file_source(fast)])
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        mixer._on_pick_track_voice(0)
        assert slow_entered.wait(2.0)
        old_generation = mixer._tracks[0].import_generation

        mixer._on_pick_track_voice(0)
        assert _pump(app, lambda: mixer._tracks[0].import_state == "ready", 3.0)
        fast_cache = ref_mod.cache_output_path(fast, ref_mod.reference_cache_dir(repo.base_dir))
        assert mixer._tracks[0].active_paths == [str(fast_cache)]
        assert mixer._tracks[0].label == fast.name
        assert mixer._tracks[0].import_generation > old_generation
        slow_release.set()
        vp_mod.drain_active_import_threads(2000)
        app.processEvents()
        assert mixer._tracks[0].active_paths == [str(fast_cache)]
        assert mixer._tracks[0].import_state == "ready"

        mixer._on_add_track()
        _install_picker(monkeypatch, [_file_source(extra)])
        mixer._on_pick_track_voice(1)
        assert extra_entered.wait(2.0)
        assert _pump(app, lambda: mixer._tracks[1].import_state == "running", 2.0)
        mixer._on_remove_track(1)
        extra_release.set()
        app.processEvents()
        assert mixer.track_count() == 2
        assert mixer._tracks[0].active_paths == [str(fast_cache)]
        assert mixer._tracks[0].import_state == "ready"
        vp_mod.drain_active_import_threads(2000)

        slow_entered.clear()
        _install_picker(monkeypatch, [_file_source(slow)])
        mixer._on_pick_track_voice(0)
        assert slow_entered.wait(2.0)
        mixer.close()
        assert mixer._closing is True
        slow_release.set()
        vp_mod.drain_active_import_threads(2000)
        app.processEvents()
        assert mixer._tracks[0].import_state != "ready"
        assert mixer._tracks[0].active_paths == []
        assert len(vp_mod._ACTIVE_IMPORT_THREADS) == 0
    finally:
        slow_release.set()
        extra_release.set()
        with contextlib.suppress(RuntimeError):
            mixer._shutdown_import_tasks()
        with contextlib.suppress(RuntimeError):
            mixer.close()
        vp_mod.drain_active_import_threads(2000)


def test_wizard_preview_uses_persisted_denoised_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    src = _make_wav(tmp_path / "向导参考.wav")
    cache_dir = ref_mod.reference_cache_dir(repo.base_dir)
    cached = ref_mod.process_reference_track(
        [src],
        cache_dir,
        denoiser=lambda samples, sample_rate, progress=None, cancelled=None: samples,
    )[0]
    pack = VoicePack(
        id="voice_wizard",
        name="向导声线",
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(cached)],
                original_file_paths=[str(src)],
                weight=1.0,
                denoise=True,
            )
        ],
    )
    cached_bytes = cached.read_bytes()
    src_bytes = src.read_bytes()
    repo.save_voice_pack(pack)
    bundle_dir = repo.voice_bundle_dir(pack.id)
    # Remove external cache and original file to prove zero external dependency.
    cached.unlink()
    src.unlink()
    captured: list[_CapturePreviewWorker] = []

    def _factory(pack_arg: VoicePack, **kwargs: Any) -> _CapturePreviewWorker:
        worker = _CapturePreviewWorker(pack_arg, **kwargs)
        captured.append(worker)
        return worker

    monkeypatch.setattr(wizard_mod, "_VoicePreviewWorker", _factory)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _factory)
    wizard = wizard_mod.PresetWizardWidget(repo)
    try:
        wizard.voice_picker.select_voice(pack.id)
        wizard._on_preview_voice()
        assert captured
        wiz_eff = Path(captured[-1].pack.tracks[0].file_paths[0])
        wiz_orig = Path(captured[-1].pack.tracks[0].original_file_paths[0])
        assert wiz_eff.parent == bundle_dir / "effective"
        assert wiz_orig.parent == bundle_dir / "originals"
        assert wiz_eff.read_bytes() == cached_bytes
        assert wiz_orig.read_bytes() == src_bytes
        wizard._stop_preview_worker()
        app.processEvents()
    finally:
        wizard.close()
    picker = vp_mod.VoicePickerWidget(repo)
    try:
        picker.select_voice(pack.id)
        picker._on_preview_clicked()
        pick_eff = Path(captured[-1].pack.tracks[0].file_paths[0])
        assert pick_eff.parent == bundle_dir / "effective"
        assert pick_eff.read_bytes() == cached_bytes
        picker._stop_preview_worker()
        app.processEvents()
    finally:
        picker.close()


def test_wizard_embedded_voice_picker_preview_uses_preset_pitch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    captured: list[_CapturePreviewWorker] = []

    def _factory(pack: VoicePack, **kwargs: Any) -> _CapturePreviewWorker:
        worker = _CapturePreviewWorker(pack, **kwargs)
        captured.append(worker)
        return worker

    monkeypatch.setattr(wizard_mod, "_VoicePreviewWorker", _factory)
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _factory)
    wizard = wizard_mod.PresetWizardWidget(repo)
    try:
        wizard.set_pitch_shift(2.5)
        wizard.voice_picker.preview_btn.click()
        assert captured
        assert captured[-1].kwargs["pitch_shift"] == pytest.approx(2.5)
        wizard.voice_picker._stop_preview_worker()
        app.processEvents()

        wizard.set_pitch_shift(-1.5)
        wizard._on_preview_voice()
        assert captured[-1].kwargs["pitch_shift"] == pytest.approx(-1.5)
        wizard._stop_preview_worker()
        app.processEvents()
    finally:
        wizard.close()

    picker = vp_mod.VoicePickerWidget(repo)
    try:
        picker.select_voice("builtin_female")
        picker._on_preview_clicked()
        assert captured[-1].kwargs["pitch_shift"] == pytest.approx(0.0)
        picker._stop_preview_worker()
        app.processEvents()
    finally:
        picker.close()


def test_preview_worker_passes_preset_pitch_shift_once_to_engine(tmp_path: Path) -> None:
    class _PitchSpyEngine:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.closed = False

        def is_real_model_ready(self, **_kwargs: Any) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            self.calls.append(dict(kwargs))
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="pitch_test",
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="pitch-preview",
            )

        def close(self) -> None:
            self.closed = True

    engine = _PitchSpyEngine()
    pack = VoicePack(
        id="pitch_pack",
        name="音高测试",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    results: list[tuple[bool, str]] = []
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path / "rt",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="low"),
        shared_engine=engine,
        preview_text="试听",
        pitch_shift=2.5,
        use_engine_cache=False,
        parent=None,
    )
    worker.finished_preview.connect(lambda ok, message: results.append((bool(ok), str(message))))
    worker.run()
    assert results and results[0][0] is True
    assert len(engine.calls) == 1
    assert float(engine.calls[0]["pitch_shift"]) == pytest.approx(2.5)
    assert engine.closed is False

