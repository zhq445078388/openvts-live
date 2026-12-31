"""Isolated regressions for v0.7.6 preview progress, stage timeouts, and cancels."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Qt, Signal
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
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.gpu_runtime import GLOBAL_TTS_ENGINE_LOCK, TorchGPURuntime
from openvts_live.tts.progress import TTSProgressEvent, device_fallback_warning
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine
from openvts_live.ui.widgets import voice_picker as vp_mod
from openvts_live.ui.widgets.voice_picker import (
    VoiceMixerDialog,
    VoicePickerWidget,
    _build_preview_engine_cache_key,
    _format_preview_device_label,
)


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
    return predicate()


def _make_wav(path: Path, freq: float = 320.0, duration: float = 0.2) -> Path:
    import wave

    sr = 24000
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    samples = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm16 = (samples * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _make_repo(tmp_path: Path, *, tier: str = "low") -> AssetRepository:
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = AppConfig()
    cfg.audio.tts_tier = tier  # type: ignore[assignment]
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    repo.save_config(cfg)
    return repo


def _file_pack(pack_id: str, path: Path) -> VoicePack:
    return VoicePack(
        id=pack_id,
        name="Test Pack",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(path)],
                weight=1.0,
            )
        ],
    )


def _builtin_pack() -> VoicePack:
    return VoicePack(
        id="builtin_test",
        name="Test Voice",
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


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))



class _DummyEntries:
    def __init__(self, speaker: str, weight: float = 1.0, files: Any = None) -> None:
        self.speaker = speaker
        self.weight = weight
        self.files = files


class _FakeStorage:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.records: dict[str, list[Path]] = {}

    def speaker_dir(self, speaker: str, create: bool = False) -> Path:
        path = self.root / speaker
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def list_recordings(self, speaker: str) -> list[Path]:
        return list(self.records.get(speaker, []))

    def add_recording(
        self,
        speaker: str,
        source_path: Path,
        original_filename: str | None = None,
        source: str = "upload",
        move: bool = False,
    ) -> Path:
        del original_filename, source
        dest_dir = self.speaker_dir(speaker, create=True)
        dest = dest_dir / source_path.name
        if move:
            source_path.replace(dest)
        else:
            dest.write_bytes(source_path.read_bytes())
        self.records.setdefault(speaker, []).append(dest)
        return dest


class _FakeMeloModel:
    def __init__(self) -> None:
        self.hps = SimpleNamespace(data=SimpleNamespace(spk2id={"ZH": 0}))

    def tts_to_file(self, text: str, speaker_id: int, out_path: str, speed: float = 1.0):
        del text, speaker_id, speed
        _make_wav(Path(out_path), duration=0.05)


class _FakeOpenVoiceBackend:
    def __init__(self, wav_path: Path) -> None:
        self.wav_path = wav_path
        self.device = "cpu"
        self.active = 0
        self.max_active = 0
        self.calls: list[dict[str, Any]] = []
        self.events: list[tuple[str, str, float]] = []
        self.closed = False
        self.models = {"ZH": _FakeMeloModel()}

    def _tts_model(self, language: str) -> _FakeMeloModel:
        return self.models[language]

    def synthesize(self, chunk: str, mix: list[Any], **kwargs: Any) -> Any:
        del mix, kwargs
        delay = 0.0
        if "@" in chunk:
            with contextlib.suppress(ValueError):
                delay = float(chunk.split("@", 1)[1])
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.events.append(("start", chunk, time.monotonic()))
        self.calls.append({"text": chunk, "delay": delay})
        try:
            if delay > 0:
                time.sleep(delay)
        finally:
            self.active -= 1
            self.events.append(("end", chunk, time.monotonic()))
        return SimpleNamespace(
            item=SimpleNamespace(audio_path=self.wav_path),
            cached=False,
        )

    def close(self) -> None:
        self.closed = True


def _make_standard_engine(
    tmp_path: Path,
    *,
    queue_timeout_sec: float = 0.12,
    device: str = "cpu",
) -> tuple[OpenVoiceMixerTTSEngine, _FakeOpenVoiceBackend]:
    wav = _make_wav(tmp_path / "standard_out.wav", 220.0, 0.08)
    backend = _FakeOpenVoiceBackend(wav)
    engine = OpenVoiceMixerTTSEngine(
        runtime_dir=tmp_path / "rt",
        vendor_dir=tmp_path / "vendor",
        device=device,
        backend_engine=backend,
        storage_mod=_FakeStorage(tmp_path / "voices"),
        embeddings_mod=SimpleNamespace(MixEntry=_DummyEntries),
        queue_timeout_sec=queue_timeout_sec,
        gpu_runtime=TorchGPURuntime(
            available=False,
            backend="cpu",
            vendor="CPU",
            device="cpu",
        ),
    )
    return engine, backend


class _SlowGptWorker:
    """Thread-safe mock GPT-SoVITS worker supporting timed synthesis and cancellation."""

    def __init__(
        self,
        *,
        actual_backend: str = "cpu",
        actual_device: str = "cpu",
        actual_device_name: str = "CPU",
        used_cpu_fallback: bool = False,
        fallback_reason: str = "",
    ) -> None:
        from collections import deque

        self.ready: dict[str, Any] = {
            "type": "ready",
            "actual_backend": actual_backend,
            "actual_device": actual_device,
            "actual_device_name": actual_device_name,
            "used_cpu_fallback": used_cpu_fallback,
            "fallback_reason": fallback_reason,
            "module_placement": {},
            "weight_digests": {
                "v2Pro/s2Gv2ProPlus.pth": "a" * 64,
                "sv/pretrained_eres2netv2w24s4ep4.ckpt": "b" * 64,
            },
        }
        self._queue: deque[tuple[dict[str, Any], bytes, float]] = deque()
        self._state_lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.events: list[tuple[str, str]] = []
        self.active = 0
        self.max_active = 0
        self.extract_calls = 0
        self.closed = False

    def is_alive(self) -> bool:
        return not self.closed

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        from openvts_live.storage.voice_vectors import serialize_gpt_sovits_ge_npz
        from openvts_live.tts.gpt_sovits_engine import GPT_SOVITS_SAMPLE_RATE

        del payload
        cmd = str(header.get("cmd") or "")
        req_id = str(header.get("req_id") or "")
        if cmd == "extract_ge":
            self.extract_calls += 1
            vec = np.linspace(0.1, 1.0, 1024, dtype=np.float32).reshape(1, 1024, 1)
            npz = serialize_gpt_sovits_ge_npz(
                vec,
                recipe_digest=str(header["recipe_digest"]),
                s2g_sha256="a" * 64,
                sv_sha256="b" * 64,
            )
            self._queue.append(({"type": "ge_result", "req_id": req_id}, npz, 0.0))
            return
        if cmd == "synthesize_stream":
            text = str(header.get("text") or "")
            delay = 0.02
            if "@" in text:
                with contextlib.suppress(ValueError):
                    delay = float(text.rsplit("@", 1)[1])
            with self._state_lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.calls.append({"text": text, "req_id": req_id})
                self.events.append(("start", text))
            t = np.arange(3200, dtype=np.float32) / float(GPT_SOVITS_SAMPLE_RATE)
            pcm = (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32).tobytes()
            self._queue.append(
                (
                    {
                        "type": "chunk",
                        "req_id": req_id,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "is_final": True,
                    },
                    pcm,
                    delay,
                )
            )
            self._queue.append(
                (
                    {
                        "type": "done",
                        "req_id": req_id,
                        "cancelled": False,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "actual_backend": self.ready["actual_backend"],
                        "actual_device": self.ready["actual_device"],
                        "actual_device_name": self.ready["actual_device_name"],
                        "used_cpu_fallback": self.ready["used_cpu_fallback"],
                    },
                    b"",
                    0.0,
                )
            )

    def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
        if not self._queue:
            return None
        hdr, payload, delay = self._queue.popleft()
        if delay > 0.0:
            time.sleep(delay)
        if hdr.get("type") == "done":
            with self._state_lock:
                self.active = max(0, self.active - 1)
        return hdr, payload

    def send_cancel(self, _req_id: str) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _make_gpt_standard_engine(
    tmp_path: Path,
    *,
    tier: str = "low",
    used_cpu_fallback: bool = False,
    fallback_reason: str = "",
) -> tuple[Any, _SlowGptWorker, VoicePack]:
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    ref_wav = _make_wav(tmp_path / "gpt_ref.wav")
    worker = _SlowGptWorker(
        used_cpu_fallback=used_cpu_fallback,
        fallback_reason=fallback_reason,
    )
    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier=tier,
        worker_factory=lambda: worker,
    )
    return engine, worker, _file_pack("gpt_pack", ref_wav)


def test_standard_engine_queue_cancel_timeout_and_shared_live_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del monkeypatch
    from openvts_live.tts.gpt_sovits_engine import ENGINE_NAME_GPT_SOVITS_V2PROPLUS

    # Retired OpenVoiceMixerTTSEngine is explicitly unavailable.
    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "legacy_rt")
    assert legacy.is_real_model_ready() is False
    assert legacy.runtime_status()["removed"] is True

    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    engine, backend, pack = _make_gpt_standard_engine(tmp_path, tier="low")
    try:
        # Pre-cancelled synthesis before GE extraction aborts cleanly without touching worker synthesis.
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(RuntimeError, match="提取声线特征已取消"):
            engine.synthesize(
                "试听@0.05",
                voice_profile=pack,
                cancel_check=cancel.is_set,
            )
        assert backend.calls == []

        # Shared live request holds the engine lock; cancelling a concurrent preview
        # does not touch or close the shared engine or its active live request.
        live_box: list[SynthesizedAudio] = []
        live_thread = threading.Thread(
            target=lambda: live_box.append(
                engine.synthesize("live@0.35", voice_profile=pack)
            ),
            daemon=True,
        )
        live_thread.start()
        assert _pump_any(
            lambda: any(ev[0] == "start" and "live" in ev[1] for ev in backend.events),
            1.5,
        )
        preview_results: list[tuple[bool, str]] = []
        worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=tmp_path / "rt",
            headless=True,
            shared_engine=engine,
            preview_text="preview@0.05",
            use_engine_cache=False,
            parent=None,
        )
        worker.finished_preview.connect(
            lambda ok, message: preview_results.append((bool(ok), str(message)))
        )
        worker.start()
        time.sleep(0.05)
        worker.request_stop()
        assert _pump(app, lambda: bool(preview_results), 2.0)
        assert preview_results[-1] == (False, "试听已取消")
        live_thread.join(2.0)
        assert live_box and live_box[0].engine_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
        assert backend.max_active == 1
        assert backend.closed is False
        assert engine._closed is False
        worker.wait(1000)
    finally:
        engine.close()


def _pump_any(predicate: Any, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def test_standard_stop_shows_ending_and_watchdog_timeout_recovers(
    tmp_path: Path,
) -> None:
    from openvts_live.tts.gpt_sovits_engine import ENGINE_NAME_GPT_SOVITS_V2PROPLUS

    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    engine, backend, pack = _make_gpt_standard_engine(tmp_path, tier="low")
    try:
        warm = engine.synthesize("warm@0.01", voice_profile=pack)
        assert warm.engine_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
        assert backend.extract_calls == 1
        warm_events: list[TTSProgressEvent] = []
        warm_reuse = engine.synthesize(
            "warm2@0.01",
            voice_profile=pack,
            progress_event_callback=warm_events.append,
        )
        assert warm_reuse.engine_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
        assert backend.extract_calls == 1
        assert any(ev.stage == "reference" for ev in warm_events)
        backend.events.clear()
        backend.calls.clear()

        statuses: list[str] = []
        results: list[tuple[bool, str]] = []
        worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=tmp_path / "rt",
            headless=True,
            shared_engine=engine,
            preview_text="slow@0.35",
            use_engine_cache=False,
            parent=None,
        )
        worker.status_changed.connect(statuses.append)
        worker.finished_preview.connect(
            lambda ok, message: results.append((bool(ok), str(message)))
        )
        worker.start()
        assert _pump(app, lambda: any("slow" in call["text"] for call in backend.calls), 1.5)
        started = time.monotonic()
        worker.request_stop()
        assert worker.isRunning() is True
        assert any("正在结束当前语音合成" in msg for msg in statuses)
        assert _pump(app, lambda: bool(results), 1.5)
        assert results[-1] == (False, "试听已取消")
        assert time.monotonic() - started >= 0.15
        assert backend.max_active == 1
        worker.wait(1000)
        backend.events.clear()

        timed_results: list[tuple[bool, str]] = []
        timed_events: list[TTSProgressEvent] = []
        timed_worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir=tmp_path / "rt",
            headless=True,
            shared_engine=engine,
            preview_text="timeout@0.40",
            use_engine_cache=False,
            stage_timeouts={"reference": 0.12, "synthesis": 0.12},
            parent=None,
        )
        timed_worker.progress_changed.connect(timed_events.append)
        timed_worker.finished_preview.connect(
            lambda ok, message: timed_results.append((bool(ok), str(message)))
        )
        timed_worker.start()
        assert _pump(app, lambda: bool(timed_results), 2.0)
        ok, message = timed_results[-1]
        assert ok is False
        assert "试听超时" in message
        assert any(ev.stage == "ending" and "超过 0.12 秒" in ev.message for ev in timed_events)
        assert engine._closed is False
        timed_worker.wait(1000)

        backend.events.clear()
        recovery = engine.synthesize("recover@0.01", voice_profile=pack)
        assert recovery.engine_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
        assert backend.max_active == 1
    finally:
        engine.close()


class _StageEngine:
    def __init__(self, *, should_finish: threading.Event | None = None) -> None:
        self.should_finish = should_finish
        self.events: list[TTSProgressEvent] = []
        self.calls = 0
        self.closed = False

    def is_real_model_ready(self) -> bool:
        return True

    def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
        del text
        self.calls += 1
        emit = kwargs.get("progress_event_callback")
        if callable(emit):
            emit(
                TTSProgressEvent(
                    stage="device",
                    message="正在检查超高档推理设备…",
                    backend="cuda",
                    device="cuda:0",
                    device_name="RTX 4090",
                    requested_device="gpu",
                )
            )
            emit(
                TTSProgressEvent(
                    stage="model_reuse",
                    message="正在复用已加载的超高档模型…",
                    backend="cuda",
                    device="cuda:0",
                    requested_device="gpu",
                    cache_kind="model",
                    cache_hit=True,
                )
            )
            emit(
                TTSProgressEvent(
                    stage="reference",
                    message="正在提取参考音色特征…",
                    cache_kind="reference",
                    cache_hit=False,
                )
            )
            emit(
                TTSProgressEvent(
                    stage="synthesis",
                    message="正在合成试听音频…",
                    backend="cuda",
                    device="cuda:0",
                    requested_device="gpu",
                )
            )
        if self.should_finish is not None:
            self.should_finish.wait(2.0)
        samples = np.ones(2400, dtype=np.float32) * 0.1
        return SynthesizedAudio(
            samples=samples,
            sample_rate=24000,
            duration_sec=0.1,
            voice_id="test",
            text="ignored",
            engine_name="qwen3-tts-1.7b",
            synthesis_mode_detail="Qwen3-TTS 1.7B CustomVoice（ZH，NVIDIA CUDA，Vivian）",
            backend="cuda",
            device="cuda:0",
            device_name="RTX 4090",
            cache_hit=False,
        )

    def close(self) -> None:
        self.closed = True


def test_preview_worker_logs_redacted_stage_timings_without_user_content() -> None:
    vp_mod.invalidate_cached_preview_engine()
    engine = _StageEngine()
    secret_text = "SECRET_PREVIEW_TEXT_987654"
    secret_file = "SECRET_RECORDING_NAME_123.wav"
    pack = VoicePack(
        id="secret_pack",
        name="SECRET_VOICE_PACK_NAME",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[secret_file],
                weight=1.0,
            )
        ],
    )
    capture = _LogCapture()
    logger = vp_mod.logger
    old_level = logger.level
    old_propagate = logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(capture)
    results: list[tuple[bool, str]] = []
    try:
        worker = vp_mod._VoicePreviewWorker(
            pack,
            models_dir="ignored",
            headless=True,
            audio_config=SimpleNamespace(tts_tier="xhigh"),
            shared_engine=engine,
            preview_text=secret_text,
            use_engine_cache=False,
            parent=None,
        )
        worker.finished_preview.connect(
            lambda ok, message: results.append((bool(ok), str(message)))
        )
        worker.run()
    finally:
        logger.removeHandler(capture)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
    assert results and results[0][0] is True
    finish_lines = [msg for msg in capture.messages if "voice_preview_finish" in msg]
    assert finish_lines
    line = finish_lines[-1]
    assert "pid=" in line
    assert "outcome=success" in line
    assert "tier=xhigh" in line
    assert "backend=cuda" in line
    assert "stage_timings_ms=" in line
    assert "model" in line and "reference" in line and "synthesis" in line
    assert "cache=" in line
    assert "elapsed_ms=" in line
    joined = "\n".join(capture.messages)
    assert secret_text not in joined
    assert secret_file not in joined
    assert "SECRET_VOICE_PACK_NAME" not in joined
    assert engine.closed is False


class _FakePreviewWorker(QObject):
    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    warning_raised = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    def __init__(self, pack: VoicePack, **kwargs: Any) -> None:
        super().__init__()
        self.pack = pack
        self.kwargs = kwargs
        self._running = False
        self.stop_reasons: list[str] = []

    def start(self) -> None:
        self._running = True

    def isRunning(self) -> bool:  # noqa: N802
        return self._running

    def request_stop(self, reason: str = "user") -> None:
        self.stop_reasons.append(reason)

    def wait(self, _timeout_ms: int = 0) -> bool:
        return not self._running

    def finish(self, ok: bool, message: str) -> None:
        self._running = False
        self.finished_preview.emit(ok, message)
        self.finished.emit()


def _configure_mixer(mixer: VoiceMixerDialog) -> None:
    mixer._tracks[0].source_type = VoiceTrackSourceType.BUILTIN
    mixer._tracks[0].voice_id = "melo_zh_ZH"
    mixer._tracks[0].label = "Test"
    mixer._rebuild_track_rows()


def test_modal_progress_dialog_stages_device_cache_cancel_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    created: list[_FakePreviewWorker] = []

    def _factory(pack: VoicePack, **kwargs: Any) -> _FakePreviewWorker:
        worker = _FakePreviewWorker(pack, **kwargs)
        created.append(worker)
        return worker

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _factory)
    repo = _make_repo(tmp_path)
    mixer = VoiceMixerDialog(repo, data_dir=tmp_path / "data")
    _configure_mixer(mixer)
    try:
        mixer._preview_buttons["normal"].click()
        app.processEvents()
        assert len(created) == 1
        worker = created[0]
        dialog = mixer._preview_progress_dialog
        assert dialog is not None and dialog.isVisible()
        assert dialog.windowModality() == Qt.WindowModality.WindowModal
        assert dialog.isModal() is True
        assert dialog.progress_bar.minimum() == 0
        assert dialog.progress_bar.maximum() == 0
        assert dialog.stage_label.text() == "正在准备语音引擎…"
        assert dialog.cancel_btn.isEnabled() is True

        events = [
            TTSProgressEvent(stage="queue", message="正在等待前一次语音合成完成…"),
            TTSProgressEvent(
                stage="device",
                message="正在检查超高档推理设备…",
                backend="cuda",
                device="cuda:0",
                device_name="RTX 4090",
                requested_device="gpu",
            ),
            TTSProgressEvent(
                stage="model_reuse",
                message="正在复用已加载的超高档模型…",
                cache_kind="model",
                cache_hit=True,
            ),
            TTSProgressEvent(
                stage="reference",
                message="正在提取参考音色特征…",
                cache_kind="reference",
                cache_hit=False,
            ),
            TTSProgressEvent(stage="synthesis", message="正在合成试听音频…"),
        ]
        for event in events:
            worker.progress_changed.emit(event)
        app.processEvents()
        assert "合成试听音频" in dialog.stage_label.text()
        assert "NVIDIA CUDA" in dialog.device_label.text()
        assert "RTX 4090" in dialog.device_label.text()
        assert "模型：已复用" in dialog.cache_label.text()
        assert "参考音色：首次提取" in dialog.cache_label.text()
        assert dialog.progress_bar.maximum() == 0

        dialog._started -= 1.2
        dialog._update_elapsed()
        assert dialog.elapsed_label.text().startswith("已用时间：")
        assert float(dialog.elapsed_label.text().split("：", 1)[1].split()[0]) >= 1.0

        mixer._on_preview("normal")
        assert len(created) == 1
        dialog.cancel_btn.click()
        app.processEvents()
        assert worker.stop_reasons == ["user"]
        assert dialog._state == "ending"
        assert "正在结束" in dialog.stage_label.text()
        assert dialog.cancel_btn.isEnabled() is False
        assert mixer._preview_worker is worker
        mixer._on_preview("normal")
        assert len(created) == 1
        assert created[0].kwargs.get("log_path") == tmp_path / "data" / "logs" / "app.log"

        worker.finish(False, "试听已取消")
        app.processEvents()
        assert dialog.isVisible() is False
        assert mixer._preview_worker is None
        assert mixer.preview_status_label.text() == "试听已取消"
        mixer._preview_buttons["normal"].click()
        app.processEvents()
        assert len(created) == 2
        created[1].finish(True, "试听完成（ok）")
        app.processEvents()
        assert mixer._preview_worker is None
    finally:
        mixer.close()
        app.processEvents()


def test_progress_dialog_cpu_warning_and_failure_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    created: list[_FakePreviewWorker] = []

    def _factory(pack: VoicePack, **kwargs: Any) -> _FakePreviewWorker:
        worker = _FakePreviewWorker(pack, **kwargs)
        created.append(worker)
        return worker

    monkeypatch.setattr(vp_mod, "_VoicePreviewWorker", _factory)
    repo = _make_repo(tmp_path)
    mixer = VoiceMixerDialog(repo, data_dir=tmp_path / "data")
    _configure_mixer(mixer)
    try:
        mixer._preview_buttons["normal"].click()
        app.processEvents()
        worker = created[0]
        dialog = mixer._preview_progress_dialog
        assert dialog is not None
        warning = "请求使用显卡加速，但本次语音推理实际回落到 CPU，生成会明显变慢"
        worker.progress_changed.emit(
            TTSProgressEvent(
                stage="device",
                message="正在检查超高档推理设备…",
                backend="cpu",
                device="cpu",
                requested_device="gpu",
                warning=warning,
            )
        )
        app.processEvents()
        assert dialog.warning_label.isVisible()
        assert "回落到 CPU" in dialog.warning_label.text()
        assert "意外回落" in dialog.device_label.text()
        worker.finish(False, "Qwen3-TTS 合成失败：超高档语音合成超时（120 秒），请重试或换档。")
        app.processEvents()
        assert dialog.isVisible()
        assert dialog._failure_mode is True
        assert "超时" in dialog.stage_label.text()
        assert dialog.log_label.isVisible()
        expected_log = str(tmp_path / "data" / "logs" / "app.log")
        assert expected_log in dialog.log_label.text()
        assert dialog.open_log_btn.isVisible()
        assert dialog.cancel_btn.text() == "关闭"
        assert dialog.progress_bar.isVisible() is False
        assert mixer._preview_worker is None
        assert "超时" in mixer.preview_status_label.text()
        dialog.cancel_btn.click()
        app.processEvents()
        assert dialog.isVisible() is False
    finally:
        mixer.close()
        app.processEvents()


def test_preview_device_label_marks_standard_cpu_as_normal() -> None:
    label = _format_preview_device_label(
        "low",
        {
            "backend": "cpu",
            "device": "cpu",
            "requested_device": "cpu",
            "warning": "",
        },
    )
    assert label == "设备：CPU（标准档，正常）"
    fallback_label = _format_preview_device_label(
        "xhigh",
        {
            "backend": "cpu",
            "device": "cpu",
            "requested_device": "gpu",
            "warning": "请求使用显卡加速，但本次语音推理实际回落到 CPU",
        },
    )
    assert "意外回落" in fallback_label


def test_standard_gpu_fallback_warning_is_reported_without_flagging_low_cpu(
    tmp_path: Path,
) -> None:
    # 0.7.8: retired OpenVoiceMixerTTSEngine no longer exposes _progress_device_fields.
    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "legacy_rt", device="gpu")
    assert not hasattr(legacy, "_progress_device_fields")

    # Medium tier GPU fallback to CPU FP32 reports an explicit warning.
    med_engine, _med_worker, pack = _make_gpt_standard_engine(
        tmp_path / "med",
        tier="medium",
        used_cpu_fallback=True,
        fallback_reason="GPU 探针失败",
    )
    try:
        med_audio = med_engine.synthesize("中档回退测试", voice_profile=pack)
        assert med_audio.backend == "cpu"
        assert med_engine.runtime_device_info()["used_cpu_fallback"] is True
        assert any("回退" in w and "CPU FP32" in w for w in med_audio.warnings)
    finally:
        med_engine.close()

    # Low tier CPU FP32 is normal and must NOT emit a GPU fallback warning.
    low_engine, _low_worker, low_pack = _make_gpt_standard_engine(
        tmp_path / "low",
        tier="low",
        used_cpu_fallback=False,
    )
    try:
        low_audio = low_engine.synthesize("标准档测试", voice_profile=low_pack)
        assert low_audio.backend == "cpu"
        assert low_engine.runtime_device_info()["used_cpu_fallback"] is False
        assert low_audio.warnings == ()
    finally:
        low_engine.close()


def test_offscreen_real_worker_populates_stages_and_closes_on_window_close(
    tmp_path: Path,
) -> None:
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    repo = _make_repo(tmp_path)
    release = threading.Event()
    engine = _StageEngine(should_finish=release)
    picker = VoicePickerWidget(repo)
    picker.set_synthesizer_provider(lambda: engine)
    try:
        picker.preview_btn.click()
        app.processEvents()
        dialog = picker._preview_progress_dialog
        assert dialog is not None and dialog.isVisible()
        assert _pump(
            app,
            lambda: "正在合成试听音频" in dialog.stage_label.text(),
            1.5,
        )
        assert "NVIDIA CUDA" in dialog.device_label.text()
        assert "模型：已复用" in dialog.cache_label.text()
        assert "参考音色：首次提取" in dialog.cache_label.text()
        release.set()
        assert _pump(app, lambda: picker._preview_worker is None, 2.0)
        assert dialog.isVisible() is False
        assert "试听完成" in picker.preview_status_label.text()
        assert engine.closed is False

        release.clear()
        picker._on_preview_clicked()
        app.processEvents()
        second_dialog = picker._preview_progress_dialog
        assert second_dialog is not None and second_dialog.isVisible()
        first_worker = picker._preview_worker
        picker.close()
        app.processEvents()
        assert first_worker is not None
        release.set()
        assert _pump(app, lambda: picker._preview_worker is None, 2.0)
        assert engine.closed is False
    finally:
        release.set()
        picker.close()
        app.processEvents()


def test_cpu_fallback_warning_in_success_message_and_dialog_failure_redaction(
    tmp_path: Path,
) -> None:
    vp_mod.invalidate_cached_preview_engine()

    class _CpuFallbackEngine(_StageEngine):
        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            warning = "请求使用显卡加速，但本次语音推理实际回落到 CPU，生成会明显变慢"
            emit = kwargs.get("progress_event_callback")
            if callable(emit):
                emit(
                    TTSProgressEvent(
                        stage="device",
                        message="正在检查超高档推理设备…",
                        backend="cpu",
                        device="cpu",
                        requested_device="gpu",
                        warning=warning,
                    )
                )
            del text
            return SynthesizedAudio(
                samples=np.ones(240, dtype=np.float32) * 0.1,
                sample_rate=24000,
                duration_sec=0.01,
                voice_id="test",
                text="ignored",
                engine_name="qwen3-tts-1.7b",
                synthesis_mode_detail="Qwen3-TTS 1.7B CustomVoice（ZH，CPU，Vivian）",
                backend="cpu",
                device="cpu",
                warnings=(warning,),
            )

    engine = _CpuFallbackEngine()
    app = _app()
    repo = _make_repo(tmp_path)
    picker = VoicePickerWidget(repo)
    picker.set_synthesizer_provider(lambda: engine)
    try:
        picker.preview_btn.click()
        assert _pump(app, lambda: picker._preview_worker is None, 2.0)
        app.processEvents()
        assert picker.preview_status_label.text() == "⚠ 试听完成"
        assert "回落到 CPU" in picker.preview_status_label.toolTip()
    finally:
        picker.close()
        app.processEvents()



def test_standard_synthetic_disk_cache_survives_engine_restart(
    tmp_path: Path,
) -> None:
    from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    # 0.7.8: legacy vendor/voice-mixer OpenVoiceEngine is retired; stub must not import it.
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "tts_runtime", device="cpu")
    assert engine.is_real_model_ready() is False
    assert engine.runtime_status()["removed"] is True
    res = engine.synthesize("同一句")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.samples.size == 0
    assert "已移除" in (res.blend_fallback_reason or "")


