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
from openvts_live.tts.qwen_tts_engine import QwenTTSEngine, SubprocessQwenWorkerClient
from openvts_live.tts.qwen_tts_worker import QwenWorkerState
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


_FAKE_QWEN_WORKER = r'''
import hashlib
import json
import math
import os
import sys
import time
import wave
from pathlib import Path


def emit(req_id, stage, message="", **fields):
    payload = {"id": req_id, "event": "stage", "stage": stage, "message": message}
    payload.update({k: v for k, v in fields.items() if v is not None})
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def control():
    path = os.environ.get("FAKE_QWEN_CONTROL", "")
    if not path or not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_wav(path):
    sr = 24000
    n = 1200
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(
            b"".join(
                int(0.2 * 32767 * math.sin(2 * math.pi * 440 * i / sr)).to_bytes(
                    2, "little", signed=True
                )
                for i in range(n)
            )
        )


loaded_id = ""
prompt_cache = set()
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    cmd = req.get("cmd")
    if cmd == "ping":
        sys.stdout.write(json.dumps({"id": req_id, "ok": True, "pong": True}) + "\n")
        sys.stdout.flush()
        continue
    if cmd == "shutdown":
        sys.stdout.write(json.dumps({"id": req_id, "ok": True, "bye": True}) + "\n")
        sys.stdout.flush()
        break
    if cmd != "synthesize":
        sys.stdout.write(json.dumps({"id": req_id, "ok": False, "error": "bad cmd"}) + "\n")
        sys.stdout.flush()
        continue
    cfg = control()
    requested = os.environ.get("OPENVTS_QWEN_DEVICE", "gpu")
    backend = cfg.get("backend", "cuda")
    device = cfg.get("device", "cuda:0" if backend != "cpu" else "cpu")
    device_name = cfg.get("device_name", "Fake RTX 4090" if backend != "cpu" else "")
    warning = ""
    if requested != "cpu" and backend == "cpu":
        warning = "请求使用显卡加速，但本次语音推理实际回落到 CPU，生成会明显变慢"
    emit(req_id, "device", "正在检查超高档推理设备…", backend=backend, device=device,
         device_name=device_name, requested_device=requested, warning=warning)
    mode = str(req.get("mode") or "custom_voice")
    model_id = str(req.get("model_id") or "")
    model_reused = model_id == loaded_id
    if not model_reused:
        emit(req_id, "model_load", "正在加载超高档模型…", backend=backend, device=device,
             requested_device=requested, cache_kind="model", cache_hit=False, warning=warning)
        time.sleep(float(cfg.get("load_delay", 0.0)))
        loaded_id = model_id
        prompt_cache.clear()
        emit(req_id, "model_loaded", "超高档模型已加载…", backend=backend, device=device,
             requested_device=requested, cache_kind="model", cache_hit=False, warning=warning)
    else:
        emit(req_id, "model_reuse", "正在复用已加载的超高档模型…", backend=backend,
             device=device, requested_device=requested, cache_kind="model", cache_hit=True,
             warning=warning)
    cache_hit = False
    if mode == "voice_clone":
        keys = []
        for tr in req.get("tracks") or []:
            p = Path(str(tr.get("path") or ""))
            if p.is_file():
                keys.append(hashlib.sha256(p.read_bytes()).hexdigest())
        cache_hit = bool(keys) and all(k in prompt_cache for k in keys)
        emit(req_id, "reference",
             "正在复用已缓存的参考音色特征…" if cache_hit else "正在提取参考音色特征…",
             backend=backend, device=device, requested_device=requested,
             cache_kind="reference", cache_hit=cache_hit)
        if not cache_hit:
            time.sleep(float(cfg.get("ref_delay", 0.0)))
            prompt_cache.update(keys)
    emit(req_id, "synthesis", "正在合成试听音频…", backend=backend, device=device,
         requested_device=requested)
    time.sleep(float(cfg.get("synth_delay", 0.0)))
    out_path = Path(str(req.get("output_path") or ""))
    write_wav(out_path)
    resp = {
        "id": req_id,
        "ok": True,
        "wav_path": str(out_path),
        "sample_rate": 24000,
        "load_ms": 30.0,
        "synth_ms": 20.0,
        "model_mode": mode,
        "model_id": model_id,
        "speaker": "Vivian",
        "clone_mode": "x_vector_only" if mode == "voice_clone" else "",
        "cache_hit": cache_hit,
        "custom_model_loaded": mode == "custom_voice",
        "base_model_loaded": mode == "voice_clone",
        "backend": backend,
        "device": device,
        "requested_device": requested,
        "device_warning": warning,
        "device_name": device_name,
    }
    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
    sys.stdout.flush()
'''


def _write_control(path: Path, **values: Any) -> None:
    path.write_text(json.dumps(values), encoding="utf-8")


def test_qwen_stage_events_split_timeouts_cache_reuse_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_script = tmp_path / "fake_qwen_worker.py"
    worker_script.write_text(_FAKE_QWEN_WORKER, encoding="utf-8")
    control_path = tmp_path / "control.json"
    monkeypatch.setenv("FAKE_QWEN_CONTROL", str(control_path))
    mat_a = _make_wav(tmp_path / "materials" / "matA.wav", 240.0)
    mat_b = _make_wav(tmp_path / "materials" / "matB.wav", 400.0)
    pack_a = _file_pack("a", mat_a)
    pack_b = _file_pack("b", mat_b)

    client = SubprocessQwenWorkerClient(
        Path(os.sys.executable),
        device="gpu",
        worker_script=worker_script,
        request_timeout_sec=0.30,
        reference_timeout_sec=0.45,
        load_timeout_sec=1.2,
    )
    engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=client,
    )
    events: list[TTSProgressEvent] = []

    try:
        _write_control(control_path, load_delay=0.12, ref_delay=0.0, synth_delay=0.04)
        first = engine.synthesize(
            "试听", voice_profile=pack_a, progress_event_callback=events.append
        )
        assert first.engine_name == "qwen3-tts-1.7b"
        assert first.backend == "cuda"
        assert first.device == "cuda:0"
        assert any(e.stage == "device" and e.backend == "cuda" for e in events)
        assert any(e.stage == "model_load" and e.cache_hit is False for e in events)
        assert any(e.stage == "reference" and e.cache_hit is False for e in events)
        assert any(e.stage == "synthesis" for e in events)

        events.clear()
        _write_control(control_path, load_delay=0.0, ref_delay=0.0, synth_delay=0.04)
        repeat = engine.synthesize(
            "试听", voice_profile=pack_a, progress_event_callback=events.append
        )
        assert repeat.engine_name == "qwen3-tts-1.7b"
        assert any(e.stage == "model_reuse" and e.cache_hit is True for e in events)
        assert any(e.stage == "reference" and e.cache_hit is True for e in events)
        assert repeat.cache_hit is True

        events.clear()
        _write_control(control_path, load_delay=0.0, ref_delay=0.35, synth_delay=0.18)
        started = time.monotonic()
        switched = engine.synthesize(
            "试听", voice_profile=pack_b, progress_event_callback=events.append
        )
        switched_elapsed = time.monotonic() - started
        assert switched.engine_name == "qwen3-tts-1.7b"
        assert switched_elapsed > 0.30
        assert any(e.stage == "reference" and e.cache_hit is False for e in events)
        assert any(e.stage == "synthesis" for e in events)
        assert switched.cache_hit is False

        events.clear()
        _write_control(control_path, load_delay=0.0, ref_delay=0.0, synth_delay=0.45)
        logger = logging.getLogger("openvts_live.tts.qwen_tts_engine")
        capture = _LogCapture()
        old_level = logger.level
        logger.setLevel(logging.WARNING)
        old_propagate = logger.propagate
        logger.propagate = False
        logger.addHandler(capture)
        try:
            timed_out = engine.synthesize(
                "试听", voice_profile=pack_b, progress_event_callback=events.append
            )
        finally:
            logger.removeHandler(capture)
            logger.setLevel(old_level)
            logger.propagate = old_propagate
        assert timed_out.engine_name == ENGINE_NAME_FALLBACK
        assert "语音合成超时" in timed_out.synthesis_mode_detail
        assert "0.3" in timed_out.synthesis_mode_detail
        assert client.is_alive() is False
        assert client._loaded_modes == set()
        assert any("request timeout stage=synthesis" in msg for msg in capture.messages)

        events.clear()
        _write_control(control_path, load_delay=0.05, ref_delay=0.0, synth_delay=0.04)
        retry = engine.synthesize(
            "试听", voice_profile=pack_b, progress_event_callback=events.append
        )
        assert retry.engine_name == "qwen3-tts-1.7b"
        assert any(e.stage == "model_load" and e.cache_hit is False for e in events)
        assert retry.cache_hit is False
        assert client.is_alive() is True
    finally:
        engine.close()
        client.close()


@dataclass
class _PromptItem:
    ref_code: Any
    ref_spk_embedding: Any
    x_vector_only_mode: bool
    icl_mode: bool


class _FakeCuda:
    available = False

    @staticmethod
    def is_available() -> bool:
        return _FakeCuda.available

    @staticmethod
    def empty_cache() -> None:
        return None


class _FakeTorch:
    float32 = np.float32
    bfloat16 = np.float32
    Tensor = ()
    cuda = _FakeCuda

    class version:
        hip = None
        cuda = None


class _FakeQwenModel:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.prompt_calls = 0

    def get_supported_speakers(self) -> list[str]:
        return ["Vivian"]

    def create_voice_clone_prompt(
        self,
        ref_audio: str,
        ref_text: str | None = None,
        x_vector_only_mode: bool = False,
    ) -> list[_PromptItem]:
        del ref_audio, ref_text
        self.prompt_calls += 1
        return [
            _PromptItem(
                ref_code=None if x_vector_only_mode else [1, 2],
                ref_spk_embedding=np.array([1.0, 2.0], dtype=np.float32),
                x_vector_only_mode=bool(x_vector_only_mode),
                icl_mode=not x_vector_only_mode,
            )
        ]

    def generate_custom_voice(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        del kwargs
        return [np.ones(240, dtype=np.float32) * 0.2], 24000

    def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        del kwargs
        return [np.ones(240, dtype=np.float32) * 0.2], 24000


def test_qwen_worker_model_change_clears_prompt_cache_and_warns_cpu(
    tmp_path: Path,
) -> None:
    loads: list[str] = []
    events: list[dict[str, Any]] = []

    def _loader(mode: str, model_id: str, **_kwargs: Any) -> _FakeQwenModel:
        del mode
        loads.append(model_id)
        return _FakeQwenModel(model_id)

    state = QwenWorkerState(
        model_loader=_loader,
        prompt_item_cls=_PromptItem,
        torch_module=_FakeTorch,
        requested_device="gpu",
        progress_reporter=events.append,
    )
    wav = _make_wav(tmp_path / "ref.wav")
    out = tmp_path / "out.wav"
    req_base = {
        "cmd": "synthesize",
        "mode": "voice_clone",
        "text": "你好",
        "language": "ZH",
        "tracks": [{"path": str(wav), "weight": 1.0}],
        "output_path": str(out),
    }
    first = state.process_request({**req_base, "id": "1", "model_id": "pathA"})
    second = state.process_request({**req_base, "id": "2", "model_id": "pathA"})
    third = state.process_request({**req_base, "id": "3", "model_id": "pathB"})
    fourth = state.process_request({**req_base, "id": "4", "model_id": "pathA"})

    assert first["ok"] and second["ok"] and third["ok"] and fourth["ok"]
    assert loads == ["pathA", "pathB", "pathA"]
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert third["cache_hit"] is False
    assert fourth["cache_hit"] is False
    assert first["backend"] == "cpu"
    assert "回落到 CPU" in first["device_warning"]
    assert any(ev.get("stage") == "device" and ev.get("warning") for ev in events)

    cpu_state = QwenWorkerState(
        model_loader=_loader,
        prompt_item_cls=_PromptItem,
        torch_module=_FakeTorch,
        requested_device="cpu",
    )
    custom = cpu_state.process_request(
        {
            "id": "5",
            "cmd": "synthesize",
            "mode": "custom_voice",
            "text": "你好",
            "language": "ZH",
            "output_path": str(tmp_path / "custom.wav"),
        }
    )
    assert custom["ok"] is True
    assert custom["backend"] == "cpu"
    assert custom["device_warning"] == ""
    assert device_fallback_warning("cpu", "cpu") == ""
    assert device_fallback_warning("gpu", "cpu")


def test_qwen_100pct_material_filter_and_model_specific_engine_cache_key(
    tmp_path: Path,
) -> None:
    mat_a = _make_wav(tmp_path / "a.wav", 240.0)
    mat_b = _make_wav(tmp_path / "b.wav", 400.0)
    pack_ab = VoicePack(
        id="ab",
        name="AB",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(mat_a)],
                weight=1.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(mat_b)],
                weight=0.0,
            ),
        ],
    )
    pack_ba = VoicePack(
        id="ba",
        name="BA",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(mat_a)],
                weight=0.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(mat_b)],
                weight=1.0,
            ),
        ],
    )
    engine = QwenTTSEngine(runtime_dir=tmp_path / "rt")
    try:
        tracks_ab = engine._extract_file_tracks(pack_ab)
        tracks_ba = engine._extract_file_tracks(pack_ba)
        assert [t["path"] for t in tracks_ab] == [str(mat_a)]
        assert [t["path"] for t in tracks_ba] == [str(mat_b)]
    finally:
        engine.close()

    cfg_a = SimpleNamespace(
        tts_tier="xhigh",
        tts_runtime_dir=str(tmp_path / "rt"),
        tts_qwen_venv_dir="",
        tts_device="auto",
        tts_speed_multiplier=1.0,
        tts_language="ZH",
        tts_qwen_model_mode="auto",
        tts_qwen_speaker="",
        tts_qwen_model_id="org/CustomModel-A",
        tts_qwen_base_model_id="org/BaseModel-A",
        tts_cosyvoice_fp16=None,
        tts_postprocess={},
    )
    cfg_b = SimpleNamespace(**{**cfg_a.__dict__, "tts_qwen_model_id": "org/CustomModel-B"})
    key_a = _build_preview_engine_cache_key(
        audio_config=cfg_a,
        models_dir=tmp_path / "rt",
        speed_multiplier=1.0,
        hardware_report={"best_gpu": {"name": "RTX 4090"}},
    )
    key_b = _build_preview_engine_cache_key(
        audio_config=cfg_b,
        models_dir=tmp_path / "rt",
        speed_multiplier=1.0,
        hardware_report={"best_gpu": {"name": "RTX 4090"}},
    )
    assert key_a != key_b
    assert "org/CustomModel-A" in key_a


def test_qwen_engine_surfaces_cpu_fallback_warning_but_not_intentional_cpu(
    tmp_path: Path,
) -> None:
    wav_gpu = _make_wav(tmp_path / "qwen_gpu.wav")
    wav_cpu = _make_wav(tmp_path / "qwen_cpu.wav")

    class _CpuResponseClient:
        def __init__(self, requested: str, wav: Path) -> None:
            self.requested = requested
            self.wav = wav
            self.closed = False

        def request(self, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {
                "ok": True,
                "wav_path": str(self.wav),
                "sample_rate": 24000,
                "model_mode": payload.get("mode"),
                "speaker": "Vivian",
                "cache_hit": False,
                "custom_model_loaded": True,
                "base_model_loaded": False,
                "backend": "cpu",
                "device": "cpu",
                "requested_device": self.requested,
                "device_warning": (
                    "请求使用显卡加速，但本次语音推理实际回落到 CPU，生成会明显变慢"
                    if self.requested != "cpu"
                    else ""
                ),
            }

        def close(self) -> None:
            self.closed = True

    fallback_events: list[TTSProgressEvent] = []
    gpu_client = _CpuResponseClient("gpu", wav_gpu)
    gpu_engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=gpu_client,
    )
    result = gpu_engine.synthesize(
        "你好",
        progress_event_callback=fallback_events.append,
    )
    assert result.backend == "cpu"
    assert result.warnings and "回落到 CPU" in result.warnings[0]
    assert "⚠" in result.synthesis_mode_detail
    assert any(ev.warning and "回落到 CPU" in ev.warning for ev in fallback_events)

    cpu_client = _CpuResponseClient("cpu", wav_cpu)
    cpu_engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="cpu",
        worker_client=cpu_client,
    )
    cpu_result = cpu_engine.synthesize("你好")
    assert cpu_result.backend == "cpu"
    assert cpu_result.warnings == ()
    assert "⚠" not in cpu_result.synthesis_mode_detail


def test_qwen_shared_engine_cancel_does_not_stop_live_request(tmp_path: Path) -> None:
    app = _app()
    wav = _make_wav(tmp_path / "shared_qwen.wav")
    started = threading.Event()

    class _SlowClient:
        def __init__(self) -> None:
            self.closed = False

        def request(self, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            mode = str(payload.get("mode") or "custom_voice")
            if not started.is_set():
                started.set()
                time.sleep(0.35)
            return {
                "ok": True,
                "wav_path": str(wav),
                "sample_rate": 24000,
                "model_mode": mode,
                "speaker": "Vivian",
                "cache_hit": False,
                "custom_model_loaded": mode == "custom_voice",
                "base_model_loaded": mode == "voice_clone",
                "backend": "cuda",
                "device": "cuda:0",
                "requested_device": "gpu",
            }

        def close(self) -> None:
            self.closed = True

    client = _SlowClient()
    engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=client,
    )
    pack = _builtin_pack()
    live_results: list[SynthesizedAudio] = []
    live_thread = threading.Thread(
        target=lambda: live_results.append(engine.synthesize("你好", voice_profile=pack)),
        daemon=True,
    )
    live_thread.start()
    assert started.wait(1.0)
    preview_events: list[TTSProgressEvent] = []
    preview_results: list[tuple[bool, str]] = []
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir=tmp_path / "rt",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=engine,
        preview_text="你好",
        use_engine_cache=False,
        parent=None,
    )
    worker.progress_changed.connect(preview_events.append)
    worker.finished_preview.connect(
        lambda ok, message: preview_results.append((bool(ok), str(message)))
    )
    worker.start()
    assert _pump(app, lambda: any(ev.stage == "queue" for ev in preview_events), 1.0)
    worker.request_stop()
    assert _pump(app, lambda: bool(preview_results), 1.0)
    assert preview_results[-1] == (False, "试听已取消")
    live_thread.join(2.0)
    assert live_results and live_results[0].engine_name == "qwen3-tts-1.7b"
    assert client.closed is False
    assert engine._closed is False
    worker.wait(1000)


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


def test_standard_engine_queue_cancel_timeout_and_shared_live_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    engine, backend = _make_standard_engine(tmp_path)
    pack = _builtin_pack()
    try:
        lock_ready = threading.Event()
        release_lock = threading.Event()

        def _hold_lock() -> None:
            with GLOBAL_TTS_ENGINE_LOCK:
                lock_ready.set()
                release_lock.wait(2.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert lock_ready.wait(1.0)
        events: list[TTSProgressEvent] = []
        cancel = threading.Event()
        box: list[SynthesizedAudio] = []
        th = threading.Thread(
            target=lambda: box.append(
                engine.synthesize(
                    "试听@0.05",
                    voice_profile=pack,
                    cancel_check=cancel.is_set,
                    progress_event_callback=events.append,
                )
            ),
            daemon=True,
        )
        th.start()
        assert _pump_any(lambda: any(ev.stage == "queue" for ev in events), 1.0)
        cancel.set()
        th.join(1.0)
        assert not th.is_alive()
        assert box and getattr(box[0], "metadata", {}).get("cancelled") is True
        assert backend.calls == []
        release_lock.set()
        holder.join(1.0)

        lock_ready.clear()
        release_lock.clear()
        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert lock_ready.wait(1.0)
        started = time.monotonic()
        queued_out = engine.synthesize("试听@0.05", voice_profile=pack)
        assert time.monotonic() - started >= 0.10
        assert queued_out.engine_name == ENGINE_NAME_FALLBACK
        assert "等待前一次语音合成超时" in queued_out.synthesis_mode_detail
        release_lock.set()
        holder.join(1.0)

        # Shared live request holds the engine; a preview in queue can be cancelled
        # without touching or closing the shared engine or its active live request.
        live_box: list[SynthesizedAudio] = []
        live_thread = threading.Thread(
            target=lambda: live_box.append(
                engine.synthesize("live@0.35", voice_profile=pack)
            ),
            daemon=True,
        )
        live_thread.start()
        assert _pump_any(
            lambda: any(ev[0] == "start" and ev[1] == "live@0.35" for ev in backend.events),
            1.0,
        )
        preview_events: list[TTSProgressEvent] = []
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
        worker.progress_changed.connect(preview_events.append)
        worker.finished_preview.connect(
            lambda ok, message: preview_results.append((bool(ok), str(message)))
        )
        worker.start()
        assert _pump(
            app,
            lambda: any(ev.stage == "queue" for ev in preview_events),
            1.2,
        )
        started = time.monotonic()
        worker.request_stop()
        assert _pump(app, lambda: bool(preview_results), 1.0)
        assert time.monotonic() - started < 0.5
        assert preview_results[-1] == (False, "试听已取消")
        live_thread.join(2.0)
        assert live_box and live_box[0].engine_name == "openvoice-v2-melo"
        assert backend.max_active == 1
        assert backend.closed is False
        assert engine._closed is False
        assert not any(call["text"] == "preview@0.05" for call in backend.calls)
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
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    engine, backend = _make_standard_engine(tmp_path, queue_timeout_sec=0.5)
    pack = _builtin_pack()
    try:
        warm = engine.synthesize("warm@0.01", voice_profile=pack)
        assert warm.engine_name == "openvoice-v2-melo"
        warm_events: list[TTSProgressEvent] = []
        warm_reuse = engine.synthesize(
            "warm2@0.01",
            voice_profile=pack,
            progress_event_callback=warm_events.append,
        )
        assert warm_reuse.engine_name == "openvoice-v2-melo"
        assert any(ev.stage == "model_reuse" and ev.cache_hit is True for ev in warm_events)
        assert any(ev.stage == "reference" and ev.cache_hit is True for ev in warm_events)
        assert any(ev.stage == "synthesis" for ev in warm_events)
        backend.events.clear()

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
        assert _pump(app, lambda: any(call["text"] == "slow@0.35" for call in backend.calls), 1.5)
        started = time.monotonic()
        worker.request_stop()
        assert worker.isRunning() is True
        assert any("正在结束当前语音合成" in msg for msg in statuses)
        assert _pump(app, lambda: bool(results), 1.2)
        assert results[-1] == (False, "试听已取消")
        assert time.monotonic() - started >= 0.20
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
            stage_timeouts={"synthesis": 0.12},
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
        assert "合成试听音频" in message
        assert any(ev.stage == "ending" and "超过 0.12 秒" in ev.message for ev in timed_events)
        assert engine._closed is False
        timed_worker.wait(1000)

        backend.events.clear()
        recovery = engine.synthesize("recover@0.01", voice_profile=pack)
        assert recovery.engine_name == "openvoice-v2-melo"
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
    engine, backend = _make_standard_engine(tmp_path, device="gpu")
    try:
        fields = engine._progress_device_fields()
        assert fields["backend"] == "cpu"
        assert fields["requested_device"] == "gpu"
        assert "回落到 CPU" in fields["warning"]
    finally:
        engine.close()
    low_engine, _ = _make_standard_engine(tmp_path, device="cpu")
    try:
        low_fields = low_engine._progress_device_fields()
        assert low_fields["requested_device"] == "cpu"
        assert low_fields["warning"] == ""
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


def test_qwen_restart_clears_process_memory_and_reloads_from_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_script = tmp_path / "fake_qwen_worker.py"
    worker_script.write_text(_FAKE_QWEN_WORKER, encoding="utf-8")
    control_path = tmp_path / "control.json"
    monkeypatch.setenv("FAKE_QWEN_CONTROL", str(control_path))
    mat = _make_wav(tmp_path / "materials" / "matA.wav")
    pack = _file_pack("a", mat)
    _write_control(control_path, load_delay=0.08, ref_delay=0.04, synth_delay=0.03)

    def _run_once() -> tuple[list[TTSProgressEvent], list[TTSProgressEvent], bool]:
        client = SubprocessQwenWorkerClient(
            Path(os.sys.executable),
            device="gpu",
            worker_script=worker_script,
            request_timeout_sec=0.5,
            reference_timeout_sec=0.5,
            load_timeout_sec=1.2,
        )
        engine = QwenTTSEngine(
            runtime_dir=tmp_path / "rt",
            device="gpu",
            worker_client=client,
        )
        first_events: list[TTSProgressEvent] = []
        second_events: list[TTSProgressEvent] = []
        try:
            first = engine.synthesize(
                "同一句", voice_profile=pack, progress_event_callback=first_events.append
            )
            second = engine.synthesize(
                "同一句", voice_profile=pack, progress_event_callback=second_events.append
            )
            assert first.engine_name == "qwen3-tts-1.7b"
            assert second.engine_name == "qwen3-tts-1.7b"
            assert any(e.stage == "model_load" and e.cache_hit is False for e in first_events)
            assert any(e.stage == "model_reuse" and e.cache_hit is True for e in second_events)
            assert any(e.stage == "reference" and e.cache_hit is False for e in first_events)
            assert any(e.stage == "reference" and e.cache_hit is True for e in second_events)
            return first_events, second_events, client.is_alive()
        finally:
            engine.close()
            client.close()

    first_run_first, first_run_second, alive_before_close = _run_once()
    # The model file/worker script stays on disk; only process memory is discarded.
    assert worker_script.is_file() and mat.is_file()
    assert any(e.stage == "model_reuse" for e in first_run_second)
    assert alive_before_close is True

    second_run_first, second_run_second, _alive = _run_once()
    # New app process: model and prompt memory are cold again, then warm in-process.
    assert any(e.stage == "model_load" and e.cache_hit is False for e in second_run_first)
    assert any(e.stage == "reference" and e.cache_hit is False for e in second_run_first)
    assert any(e.stage == "model_reuse" and e.cache_hit is True for e in second_run_second)
    assert any(e.stage == "reference" and e.cache_hit is True for e in second_run_second)
    assert any(e.stage == "model_load" for e in first_run_first)


def test_standard_synthetic_disk_cache_survives_engine_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sys
    import types

    if importlib.util.find_spec("scipy") is None:
        scipy_mod = types.ModuleType("scipy")
        ndimage_mod = types.ModuleType("scipy.ndimage")
        ndimage_mod.minimum_filter1d = lambda arr, *_a, **_kw: arr  # type: ignore[attr-defined]
        ndimage_mod.uniform_filter1d = lambda arr, *_a, **_kw: arr  # type: ignore[attr-defined]
        scipy_mod.ndimage = ndimage_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "scipy", scipy_mod)
        monkeypatch.setitem(sys.modules, "scipy.ndimage", ndimage_mod)

    vendor_dir = Path(__file__).resolve().parents[1] / "vendor" / "voice-mixer"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))
    from voicelab import config as vl_config
    from voicelab import storage as vl_storage
    from voicelab.embeddings import MixEntry
    from voicelab.engine import OpenVoiceEngine

    orig_voices = vl_config.VOICES_DIR
    orig_synthetic = vl_config.SYNTHETIC_DIR
    orig_cache = vl_config.CACHE_DIR
    orig_embedding = vl_config.EMBEDDING_CACHE_DIR
    try:
        vl_config.VOICES_DIR = tmp_path / "voices"
        vl_config.SYNTHETIC_DIR = tmp_path / "synthetic"
        vl_config.CACHE_DIR = tmp_path / "cache"
        vl_config.EMBEDDING_CACHE_DIR = tmp_path / "cache" / "embeddings"
        speaker_dir = vl_storage.speaker_dir("spk_a", create=True)
        _make_wav(speaker_dir / "sample.wav")

        captured: list[tuple[str, str]] = []
        orig_find = vl_storage.find_cached

        def _capture(folder: str, cache_key: str) -> Any:
            captured.append((folder, cache_key))
            return None

        monkeypatch.setattr(vl_storage, "find_cached", _capture)
        engine_before_restart = OpenVoiceEngine(device="cpu")
        with pytest.raises((ImportError, RuntimeError, OSError)):
            engine_before_restart.synthesize(
                "同一句",
                [MixEntry(speaker="spk_a", weight=1.0)],
                language="ZH",
                backend="melo",
            )
        monkeypatch.setattr(vl_storage, "find_cached", orig_find)
        assert captured
        folder, cache_key = captured[0]
        cached_wav = _make_wav(tmp_path / "cached_standard.wav")
        vl_storage.save_synthetic(folder, cached_wav, {"cache_key": cache_key})

        engine_after_restart = OpenVoiceEngine(device="cpu")
        reused = engine_after_restart.synthesize(
            "同一句",
            [MixEntry(speaker="spk_a", weight=1.0)],
            language="ZH",
            backend="melo",
        )
        assert reused.cached is True
        assert reused.item.audio_path.is_file()
        # Different text is a cache miss and would need model initialization.
        with pytest.raises((ImportError, RuntimeError, OSError)):
            engine_after_restart.synthesize(
                "不同一句",
                [MixEntry(speaker="spk_a", weight=1.0)],
                language="ZH",
                backend="melo",
            )
    finally:
        vl_config.VOICES_DIR = orig_voices
        vl_config.SYNTHETIC_DIR = orig_synthetic
        vl_config.CACHE_DIR = orig_cache
        vl_config.EMBEDDING_CACHE_DIR = orig_embedding


def test_qwen_timeout_then_switching_to_standard_preview_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.invalidate_cached_preview_engine()
    worker_script = tmp_path / "fake_qwen_worker.py"
    worker_script.write_text(_FAKE_QWEN_WORKER, encoding="utf-8")
    control_path = tmp_path / "control.json"
    monkeypatch.setenv("FAKE_QWEN_CONTROL", str(control_path))
    _write_control(control_path, load_delay=0.02, ref_delay=0.0, synth_delay=0.50)
    mat = _make_wav(tmp_path / "materials" / "matA.wav")
    qwen_pack = _file_pack("qwen", mat)
    qwen_client = SubprocessQwenWorkerClient(
        Path(os.sys.executable),
        device="gpu",
        worker_script=worker_script,
        request_timeout_sec=0.20,
        reference_timeout_sec=0.50,
        load_timeout_sec=1.0,
    )
    qwen_engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=qwen_client,
    )
    qwen_results: list[tuple[bool, str]] = []
    qwen_worker = vp_mod._VoicePreviewWorker(
        qwen_pack,
        models_dir=tmp_path / "rt",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=qwen_engine,
        preview_text="试听",
        use_engine_cache=False,
        parent=None,
    )
    qwen_worker.finished_preview.connect(
        lambda ok, message: qwen_results.append((bool(ok), str(message)))
    )
    standard_engine: OpenVoiceMixerTTSEngine | None = None
    try:
        qwen_worker.start()
        assert _pump(app, lambda: bool(qwen_results), 2.0)
        assert qwen_results[-1][0] is False
        assert "超时" in qwen_results[-1][1]
        assert qwen_client.is_alive() is False
        qwen_worker.wait(1000)

        standard_engine, backend = _make_standard_engine(tmp_path, queue_timeout_sec=0.5)
        standard_pack = _builtin_pack()
        standard_results: list[tuple[bool, str]] = []
        standard_events: list[TTSProgressEvent] = []
        standard_worker = vp_mod._VoicePreviewWorker(
            standard_pack,
            models_dir=tmp_path / "rt",
            headless=True,
            audio_config=SimpleNamespace(tts_tier="low"),
            shared_engine=standard_engine,
            preview_text="标准档@0.02",
            use_engine_cache=False,
            parent=None,
        )
        standard_worker.progress_changed.connect(standard_events.append)
        standard_worker.finished_preview.connect(
            lambda ok, message: standard_results.append((bool(ok), str(message)))
        )
        started = time.monotonic()
        standard_worker.start()
        assert _pump(app, lambda: bool(standard_results), 2.0)
        assert time.monotonic() - started < 1.5
        assert standard_results[-1][0] is True
        assert backend.calls and backend.calls[-1]["text"] == "标准档@0.02"
        assert any(ev.stage == "synthesis" for ev in standard_events)
        standard_worker.wait(1000)
    finally:
        qwen_engine.close()
        qwen_client.close()
        if standard_engine is not None:
            standard_engine.close()

