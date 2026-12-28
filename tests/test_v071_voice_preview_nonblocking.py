"""Regression tests for v0.7.1 Fix B: non-blocking voice preview cancellation."""

from __future__ import annotations

import os
import sys
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.models.config import AppConfig
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts import playback as playback_mod
from openvts_live.tts import voicemixer_engine as vm_mod
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.gpu_runtime import TorchGPURuntime
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets.voice_picker import (
    PREVIEW_BUTTON_LABELS,
    TrackVoicePickerDialog,
    VoiceMixerDialog,
    VoicePickerWidget,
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
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    repo.save_config(cfg)
    return repo


@pytest.fixture(autouse=True)
def _clean_preview_state():
    vp_mod.invalidate_cached_preview_engine()
    vp_mod._ACTIVE_PREVIEW_WORKERS.clear()
    yield
    vp_mod.invalidate_cached_preview_engine()
    vp_mod._ACTIVE_PREVIEW_WORKERS.clear()


class _SlowFakePreviewWorker(QObject):
    """Fake worker whose old blocking ``wait`` would stall for two seconds."""

    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    def __init__(self, pack: VoicePack, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = False
        self.stop_called = False
        self.wait_called = False

    def start(self) -> None:
        self._running = True

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self) -> None:
        self.stop_called = True

    def wait(self, _timeout_ms: int = -1) -> bool:
        self.wait_called = True
        time.sleep(2.0)
        self._running = False
        return True

    def finish(self, ok: bool, message: str) -> None:
        self._running = False
        self.finished_preview.emit(ok, message)
        self.finished.emit()


def _timed_click(button: Any) -> float:
    started = time.perf_counter()
    button.click()
    return time.perf_counter() - started


def _fake_worker_factory(created: list[_SlowFakePreviewWorker]):
    def _factory(pack: VoicePack, **kwargs: Any) -> _SlowFakePreviewWorker:
        worker = _SlowFakePreviewWorker(pack, **kwargs)
        created.append(worker)
        return worker

    return _factory


def test_voice_mixer_dialog_stop_is_nonblocking_and_ignores_stale_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    created: list[_SlowFakePreviewWorker] = []
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _fake_worker_factory(created))
    repo = _make_repo(tmp_path)
    mixer = VoiceMixerDialog(repo, data_dir=tmp_path)
    try:
        mixer._tracks[0].source_type = VoiceTrackSourceType.BUILTIN
        mixer._tracks[0].voice_id = "melo_zh_ZH"
        mixer._tracks[0].label = "默认中文女声"
        mixer._rebuild_track_rows()

        mixer._preview_buttons["normal"].click()
        assert len(created) == 1
        old_worker = created[0]
        assert mixer._preview_buttons["normal"].text() == "停止试听"
        dialog = mixer._preview_progress_dialog
        assert dialog is not None and dialog.isVisible()

        # Programmatic duplicate activation is blocked while the modal dialog is open.
        elapsed = _timed_click(mixer._preview_buttons["normal"])
        assert elapsed < 0.2
        assert len(created) == 1
        assert old_worker.stop_called is False

        # Cancelling from the modal dialog is non-blocking and keeps the worker alive
        # until its thread really exits.
        elapsed = _timed_click(dialog.cancel_btn)
        assert elapsed < 0.2
        assert old_worker.stop_called is True
        assert old_worker.wait_called is False
        assert mixer._preview_worker is old_worker
        assert mixer._preview_buttons["normal"].text() == PREVIEW_BUTTON_LABELS["normal"]
        assert old_worker in vp_mod._ACTIVE_PREVIEW_WORKERS
        assert dialog._state == "ending"

        old_worker.finish(False, "试听已取消")
        assert mixer._preview_worker is None

        mixer._preview_buttons["normal"].click()
        assert len(created) == 2
        new_worker = created[1]
        assert mixer._preview_worker is new_worker

        old_worker.status_changed.emit("stale status")
        old_worker.finished_preview.emit(True, "试听完成（stale detail）")
        assert mixer._preview_buttons["normal"].text() == "停止试听"
        assert mixer.preview_status_label.text() == "正在准备语音引擎…"
        assert mixer.preview_status_label.toolTip() == ""

        old_worker.finished.emit()
        new_worker.finish(True, "试听完成（fresh detail）")
        assert mixer._preview_buttons["normal"].text() == PREVIEW_BUTTON_LABELS["normal"]
        assert mixer.preview_status_label.text() == "试听完成"
        assert mixer.preview_status_label.toolTip() == "fresh detail"
    finally:
        mixer.close()


def test_voice_picker_widget_stop_is_nonblocking_and_ignores_stale_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    created: list[_SlowFakePreviewWorker] = []
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _fake_worker_factory(created))
    repo = _make_repo(tmp_path)
    picker = VoicePickerWidget(repo)
    try:
        picker.preview_btn.click()
        assert len(created) == 1
        old_worker = created[0]
        assert picker.preview_btn.text() == "停止试听"
        dialog = picker._preview_progress_dialog
        assert dialog is not None and dialog.isVisible()

        elapsed = _timed_click(picker.preview_btn)
        assert elapsed < 0.2
        assert len(created) == 1
        assert old_worker.stop_called is False

        elapsed = _timed_click(dialog.cancel_btn)
        assert elapsed < 0.2
        assert old_worker.stop_called is True
        assert old_worker.wait_called is False
        assert picker._preview_worker is old_worker
        assert picker.preview_btn.text() == "试听"
        assert old_worker in vp_mod._ACTIVE_PREVIEW_WORKERS
        assert dialog._state == "ending"
        old_worker.finish(False, "试听已取消")
        assert picker._preview_worker is None

        picker.preview_btn.click()
        assert len(created) == 2
        new_worker = created[1]
        assert picker._preview_worker is new_worker

        old_worker.status_changed.emit("stale status")
        old_worker.finished_preview.emit(True, "试听完成（stale detail）")
        assert picker.preview_btn.text() == "停止试听"
        assert picker.preview_status_label.text() == "正在准备语音引擎…"

        old_worker.finished.emit()
        new_worker.finish(True, "试听完成（fresh detail）")
        assert picker.preview_btn.text() == "试听"
        assert picker.preview_status_label.text() == "试听完成"
        assert picker.preview_status_label.toolTip() == "fresh detail"
    finally:
        picker.close()


def test_track_voice_picker_dialog_init_and_tab_switch_no_attribute_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    slot_errors: list[BaseException] = []
    monkeypatch.setattr(
        sys,
        "excepthook",
        lambda _exc_type, exc_value, _exc_tb: slot_errors.append(exc_value),
    )
    repo = _make_repo(tmp_path)
    dialog = TrackVoicePickerDialog(repo=repo)
    try:
        dialog.tabs.setCurrentIndex(1)
        dialog.tabs.setCurrentIndex(0)
        app.processEvents()
        assert slot_errors == []
        assert dialog.preview_btn.text() == "试听"
        assert dialog.preview_status_label.text() == ""
    finally:
        dialog.close()


def test_track_voice_picker_dialog_stop_is_nonblocking_and_ignores_stale_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    created: list[_SlowFakePreviewWorker] = []
    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _fake_worker_factory(created))
    repo = _make_repo(tmp_path)
    dialog = TrackVoicePickerDialog(repo=repo)
    try:
        dialog.preview_btn.click()
        assert len(created) == 1
        old_worker = created[0]
        assert dialog.preview_btn.text() == "停止试听"
        progress_dialog = dialog._preview_progress_dialog
        assert progress_dialog is not None and progress_dialog.isVisible()

        elapsed = _timed_click(dialog.preview_btn)
        assert elapsed < 0.2
        assert len(created) == 1
        assert old_worker.stop_called is False

        elapsed = _timed_click(progress_dialog.cancel_btn)
        assert elapsed < 0.2
        assert old_worker.stop_called is True
        assert old_worker.wait_called is False
        assert dialog._preview_worker is old_worker
        assert dialog.preview_btn.text() == "试听"
        assert old_worker in vp_mod._ACTIVE_PREVIEW_WORKERS
        assert progress_dialog._state == "ending"
        old_worker.finish(False, "试听已取消")
        assert dialog._preview_worker is None

        dialog.preview_btn.click()
        assert len(created) == 2
        new_worker = created[1]
        assert dialog._preview_worker is new_worker

        old_worker.status_changed.emit("stale status")
        old_worker.finished_preview.emit(True, "试听完成（stale detail）")
        assert dialog.preview_btn.text() == "停止试听"
        assert dialog.preview_status_label.text() == "正在准备语音引擎…"

        old_worker.finished.emit()
        new_worker.finish(True, "试听完成（fresh detail）")
        assert dialog.preview_btn.text() == "试听"
        assert dialog.preview_status_label.text() == "试听完成"
        assert dialog.preview_status_label.toolTip() == "fresh detail"
    finally:
        dialog.close()


def test_preview_worker_forwards_controls_and_reports_stage_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    captured: dict[str, Any] = {}

    class _SupportingEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            captured.update(kwargs)
            progress_callback = kwargs.get("progress_callback")
            cancel_check = kwargs.get("cancel_check")
            if callable(cancel_check):
                captured["cancel_requested_before_synth"] = bool(cancel_check())
            if callable(progress_callback):
                progress_callback("正在准备中文参考音色（首次稍慢）…")
                progress_callback("正在合成试听音频…")
            return SynthesizedAudio(
                samples=np.zeros(1102, dtype=np.float32),
                sample_rate=22050,
                duration_sec=0.05,
                voice_id="v_test",
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="worker-detail",
            )

        def close(self) -> None:
            pass

    class _OkPlayer:
        last_error: str | None = None

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def play(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

    monkeypatch.setattr(playback_mod, "AudioPlayer", _OkPlayer)
    pack = VoicePack(
        id="v_worker_test",
        name="Worker Test",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=True,
        shared_engine=_SupportingEngine(),
    )
    statuses: list[str] = []
    results: list[tuple[bool, str]] = []
    worker.status_changed.connect(statuses.append)
    worker.finished_preview.connect(lambda ok, message: results.append((ok, message)))

    worker.run()

    assert callable(captured.get("cancel_check"))
    assert callable(captured.get("progress_callback"))
    assert captured["cancel_requested_before_synth"] is False
    assert statuses[0] == "正在准备语音引擎…"
    assert "正在准备中文参考音色（首次稍慢）…" in statuses
    assert "正在合成试听音频…" in statuses
    assert "正在播放试听…" in statuses
    assert results == [(True, "试听完成（worker-detail）")]


def test_preview_worker_recognizes_cancelled_result_without_opening_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _CancelResultEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(self, text: str, **_kwargs: Any) -> SynthesizedAudio:
            return vm_mod._CancelledSynthesizedAudio(
                text=text,
                voice_id="v_test",
                sample_rate=22050,
            )

        def close(self) -> None:
            pass

    class _MustNotOpenPlayer:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("AudioPlayer must not open for a cancelled preview")

    monkeypatch.setattr(playback_mod, "AudioPlayer", _MustNotOpenPlayer)
    pack = VoicePack(
        id="v_cancel_test",
        name="Cancel Test",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=False,
        shared_engine=_CancelResultEngine(),
    )
    results: list[tuple[bool, str]] = []
    worker.finished_preview.connect(lambda ok, message: results.append((ok, message)))

    worker.run()

    assert results == [(False, "试听已取消")]


def test_preview_worker_surfaces_honest_audio_open_failure_with_tooltip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _ExactSignatureEngine:
        def is_real_model_ready(self) -> bool:
            return True

        def synthesize(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            emotion: str | None = None,
        ) -> SynthesizedAudio:
            del voice_profile, voice_id, speed, pitch_shift, emotion
            return SynthesizedAudio(
                samples=np.ones(1102, dtype=np.float32) * 0.1,
                sample_rate=22050,
                duration_sec=0.05,
                voice_id="v_test",
                text=text,
                engine_name="openvoice-v2-melo",
                synthesis_mode_detail="exact-signature-detail",
            )

        def close(self) -> None:
            pass

    class _FailingPlayer:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.last_error = "device busy"

        async def play(self, *_args: Any, **_kwargs: Any) -> bool:
            return False

    monkeypatch.setattr(playback_mod, "AudioPlayer", _FailingPlayer)
    pack = VoicePack(
        id="v_audio_fail",
        name="Audio Fail",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=1.0,
            )
        ],
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path,
        headless=False,
        shared_engine=_ExactSignatureEngine(),
    )
    results: list[tuple[bool, str]] = []
    worker.finished_preview.connect(lambda ok, message: results.append((ok, message)))

    worker.run()

    assert results and results[0][0] is False
    display_text, tooltip_detail = vp_mod._split_preview_status(results[0][1])
    assert display_text == vp_mod._AUDIO_OPEN_ERROR_MESSAGE
    assert tooltip_detail == "device busy"


class _RecordingStream:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def abort(self) -> None:
        self.calls.append("abort")

    def close(self) -> None:
        self.calls.append("close")


def test_audio_player_close_stream_aborts_before_close() -> None:
    stream = _RecordingStream()
    AudioPlayer._close_stream(stream)
    assert stream.calls == ["abort", "close"]


@pytest.mark.asyncio
async def test_audio_player_non_headless_open_stream_failure_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingSoundDevice:
        @staticmethod
        def OutputStream(**_kwargs: Any) -> Any:
            raise RuntimeError("device busy")

    monkeypatch.setattr(playback_mod, "_sd", _FailingSoundDevice)
    player = AudioPlayer(headless=False)
    started: list[int] = []

    completed = await player.play(
        np.zeros(1600, dtype=np.float32),
        16000,
        on_playback_start=lambda: started.append(1),
        realtime=False,
    )

    assert completed is False
    assert player.last_error is not None
    assert "device busy" in player.last_error
    assert started == []
    assert player.is_playing is False


@pytest.mark.asyncio
async def test_audio_player_open_stream_exception_and_none_are_honest_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(playback_mod, "_sd", object())

    raising_player = AudioPlayer(headless=False)

    def _raise_open(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("no speaker")

    monkeypatch.setattr(raising_player, "_open_stream", _raise_open)
    completed = await raising_player.play(
        np.zeros(1600, dtype=np.float32),
        16000,
        realtime=False,
    )
    assert completed is False
    assert raising_player.last_error is not None
    assert "no speaker" in raising_player.last_error

    none_player = AudioPlayer(headless=False)
    monkeypatch.setattr(none_player, "_open_stream", lambda *_args, **_kwargs: None)
    completed = await none_player.play(
        np.zeros(1600, dtype=np.float32),
        16000,
        realtime=False,
    )
    assert completed is False
    assert none_player.last_error


@dataclass
class _FakeMixEntry:
    speaker: str
    weight: float = 1.0


class _FakeStorage:
    def __init__(
        self,
        root: Path,
        *,
        on_add: Callable[[str], None] | None = None,
    ) -> None:
        self.root = root
        self.on_add = on_add
        self.voices: dict[str, list[Path]] = {}

    def speaker_dir(self, speaker: str, create: bool = False) -> Path:
        path = self.root / speaker
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def list_recordings(self, speaker: str) -> list[Path]:
        return list(self.voices.get(speaker, []))

    def add_recording(
        self,
        speaker: str,
        source_path: Path,
        original_filename: str | None = None,
        source: str = "upload",
        move: bool = False,
    ) -> Path:
        del original_filename, source
        destination_dir = self.speaker_dir(speaker, create=True)
        dest = destination_dir / source_path.name
        if move:
            source_path.replace(dest)
        else:
            dest.write_bytes(source_path.read_bytes())
        self.voices.setdefault(speaker, []).append(dest)
        if self.on_add is not None:
            self.on_add(speaker)
        return dest


class _FakeMeloModel:
    def __init__(self, speakers: list[str]) -> None:
        self.hps = SimpleNamespace(
            data=SimpleNamespace(spk2id={name: index for index, name in enumerate(speakers)})
        )
        self.calls: list[tuple[str, int, float]] = []

    def tts_to_file(self, text: str, speaker_id: int, out_path: str, speed: float = 1.0) -> None:
        self.calls.append((text, speaker_id, speed))
        _write_test_wav(Path(out_path), _make_tone(0.1))


class _FakeBackend:
    def __init__(self, out_dir: Path, sample_rate: int = 22050) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.models = {
            "ZH": _FakeMeloModel(["ZH"]),
            "JP": _FakeMeloModel(["JP"]),
            "EN": _FakeMeloModel(["EN-Default", "EN-US", "EN-BR", "EN-AU", "EN_INDIA"]),
        }
        self.synth_calls: list[dict[str, Any]] = []

    def _tts_model(self, language: str) -> _FakeMeloModel:
        return self.models[language]

    def synthesize(self, text: str, mix: list[_FakeMixEntry], **kwargs: Any) -> Any:
        self.synth_calls.append(
            {
                "text": text,
                "mix": [(entry.speaker, entry.weight) for entry in mix],
                **kwargs,
            }
        )
        out_wav = self.out_dir / f"synth_{len(self.synth_calls)}.wav"
        _write_test_wav(out_wav, _make_tone(0.08, self.sample_rate), self.sample_rate)
        return SimpleNamespace(item=SimpleNamespace(audio_path=out_wav))


def _make_tone(duration_sec: float, sample_rate: int = 22050) -> np.ndarray:
    count = max(1, int(duration_sec * sample_rate))
    t = np.arange(count, dtype=np.float32) / float(sample_rate)
    return (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def _write_test_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> None:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


_CPU_RUNTIME = TorchGPURuntime(
    available=False,
    backend="cpu",
    vendor="CPU",
    device="cpu",
)
_LONG_TEXT = "你好世界，这是试听文本。" * 40


def _builtin_pack(*preset_ids: str) -> VoicePack:
    return VoicePack(
        id="v_mixer_cancel_test",
        name="Mixer Cancel Test",
        is_builtin=False,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=index,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id=preset_id,
                weight=1.0,
            )
            for index, preset_id in enumerate(preset_ids)
        ],
    )


def _make_engine(backend: Any, storage: Any) -> OpenVoiceMixerTTSEngine:
    return OpenVoiceMixerTTSEngine(
        backend_engine=backend,
        storage_mod=storage,
        embeddings_mod=SimpleNamespace(MixEntry=_FakeMixEntry),
        language="ZH",
        speed_multiplier=1.0,
        gpu_runtime=_CPU_RUNTIME,
    )


def test_engine_cancels_immediately_before_reference_clips(tmp_path: Path) -> None:
    storage = _FakeStorage(tmp_path / "voices")
    backend = _FakeBackend(tmp_path / "out")
    engine = _make_engine(backend, storage)
    progress: list[str] = []

    result = engine.synthesize(
        _LONG_TEXT,
        voice_profile=_builtin_pack("melo_zh_ZH", "melo_jp_JP"),
        cancel_check=lambda: True,
        progress_callback=progress.append,
    )

    assert isinstance(result, SynthesizedAudio)
    assert result.samples.size == 0
    assert getattr(result, "metadata", {}).get("cancelled") is True
    assert backend.models["ZH"].calls == []
    assert backend.models["JP"].calls == []
    assert backend.synth_calls == []
    assert progress == []


def test_engine_cancels_between_reference_clips(tmp_path: Path) -> None:
    cancel_event = threading.Event()
    storage = _FakeStorage(
        tmp_path / "voices",
        on_add=lambda _speaker: cancel_event.set(),
    )
    backend = _FakeBackend(tmp_path / "out")
    engine = _make_engine(backend, storage)
    progress: list[str] = []

    result = engine.synthesize(
        _LONG_TEXT,
        voice_profile=_builtin_pack("melo_zh_ZH", "melo_jp_JP"),
        cancel_check=cancel_event.is_set,
        progress_callback=progress.append,
    )

    assert result.samples.size == 0
    assert getattr(result, "metadata", {}).get("cancelled") is True
    assert len(backend.models["ZH"].calls) == 1
    assert backend.models["JP"].calls == []
    assert backend.synth_calls == []
    assert any("正在准备语音引擎" in message for message in progress)
    assert any("正在准备中文参考音色" in message for message in progress)


def test_engine_reports_per_stage_progress_on_success(tmp_path: Path) -> None:
    storage = _FakeStorage(tmp_path / "voices")
    backend = _FakeBackend(tmp_path / "out")
    engine = _make_engine(backend, storage)
    progress: list[str] = []

    result = engine.synthesize(
        _LONG_TEXT,
        voice_profile=_builtin_pack("melo_zh_ZH", "melo_jp_JP"),
        progress_callback=progress.append,
    )

    assert result.samples.size > 0
    assert len(backend.synth_calls) >= 2
    assert any("正在准备语音引擎" in message for message in progress)
    assert any("正在准备中文参考音色" in message for message in progress)
    assert any("正在准备日语参考音色" in message for message in progress)
    assert any(message == "正在合成试听音频…" for message in progress)


def test_engine_cancels_between_chunks_and_releases_global_lock(tmp_path: Path) -> None:
    storage = _FakeStorage(tmp_path / "voices")
    backend = _FakeBackend(tmp_path / "out")
    engine = _make_engine(backend, storage)
    pack = _builtin_pack("melo_zh_ZH")

    warm = engine.synthesize(_LONG_TEXT, voice_profile=pack)
    assert warm.samples.size > 0
    assert len(backend.synth_calls) >= 2
    backend.synth_calls.clear()

    progress: list[str] = []
    result = engine.synthesize(
        _LONG_TEXT,
        voice_profile=pack,
        cancel_check=lambda: len(backend.synth_calls) >= 1,
        progress_callback=progress.append,
    )

    assert result.samples.size == 0
    assert getattr(result, "metadata", {}).get("cancelled") is True
    assert len(backend.synth_calls) == 1
    assert progress.count("正在合成试听音频…") >= 1

    lock_acquired = threading.Event()

    def _probe_lock() -> None:
        with vm_mod._GLOBAL_ENGINE_LOCK:
            lock_acquired.set()

    probe = threading.Thread(target=_probe_lock, daemon=True)
    probe.start()
    probe.join(timeout=1.0)
    assert lock_acquired.is_set()
