"""Offline unit and integration tests for the pure-CPU STT pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.stt import (
    ASRResult,
    EchoGate,
    EnergyVAD,
    MicStreamCapture,
    NoopASR,
    STTService,
    create_vad,
    find_sensevoice_models,
    find_silero_model,
    get_stt_model_status,
    list_input_devices,
    parse_sensevoice_text,
    resample_linear,
)
from openvts_live.stt import capture as capture_mod


def _tone(duration_s: float, amplitude: float = 0.2, freq_hz: float = 440.0, sr: int = 16000):
    t = np.arange(round(duration_s * sr), dtype=np.float32) / float(sr)
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _silence(duration_s: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(round(duration_s * sr), dtype=np.float32)


class FakeASR:
    """Deterministic in-memory ASR backend for offline pipeline tests."""

    def __init__(self, responses: list[ASRResult] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[np.ndarray] = []

    @property
    def backend_name(self) -> str:
        return "fake-asr"

    @property
    def is_ready(self) -> bool:
        return True

    def transcribe(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        self.calls.append(np.asarray(samples_16k, dtype=np.float32).copy())
        if self._responses:
            return self._responses.pop(0)
        return ASRResult(
            text="你好世界",
            language="zh",
            emotion="HAPPY",
            duration_s=float(samples_16k.size) / float(sample_rate),
            backend=self.backend_name,
        )


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1000.0


def test_energy_vad_segments_speech_and_respects_min_silence() -> None:
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=300,
        max_speech_s=5.0,
        pre_roll_ms=60,
        sample_rate=16000,
    )

    # Leading silence + speech burst + short internal pause (< min_silence_ms) + speech.
    assert vad.accept_waveform(_silence(0.2)) == []
    assert vad.accept_waveform(_tone(0.3, amplitude=0.2)) == []
    assert vad.accept_waveform(_silence(0.1)) == []
    assert vad.accept_waveform(_tone(0.2, amplitude=0.2)) == []

    # Trailing silence reaching min_silence_ms emits exactly one combined segment.
    segments = vad.accept_waveform(_silence(0.32))
    assert len(segments) == 1
    seg = segments[0]
    assert seg.dtype == np.float32
    # Should include pre-roll (60ms) + speech/pause (~900ms) = ~0.96s.
    assert seg.size >= round(0.85 * 16000)


def test_energy_vad_rejects_short_blip_below_min_speech() -> None:
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=200,
        min_silence_ms=200,
        sample_rate=16000,
    )
    assert vad.accept_waveform(_tone(0.08, amplitude=0.3)) == []
    assert vad.accept_waveform(_silence(0.4)) == []
    assert vad.flush() == []


def test_energy_vad_respects_max_speech_s() -> None:
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=400,
        max_speech_s=1.0,
        pre_roll_ms=0,
        sample_rate=16000,
    )
    segments = vad.accept_waveform(_tone(2.2, amplitude=0.2))
    assert len(segments) == 2
    assert all(seg.size == 16000 for seg in segments)
    tail = vad.flush()
    assert len(tail) == 1
    assert tail[0].size == round(0.2 * 16000)


def test_energy_vad_flush_and_reset() -> None:
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=500,
        pre_roll_ms=40,
        sample_rate=16000,
    )
    assert vad.accept_waveform(_silence(0.1)) == []
    assert vad.accept_waveform(_tone(0.25, amplitude=0.25)) == []
    flushed = vad.flush()
    assert len(flushed) == 1
    assert flushed[0].size >= round(0.25 * 16000)

    # Reset discards buffered partial utterance before flush.
    vad.accept_waveform(_tone(0.25, amplitude=0.25))
    vad.reset()
    assert vad.flush() == []


def test_create_vad_falls_back_to_energy_vad_without_model(tmp_path: Path) -> None:
    vad = create_vad(tmp_path)
    assert isinstance(vad, EnergyVAD)
    assert vad.backend_name == "energy-vad"


def test_echo_gate_suppresses_during_tts_and_tail_cooldown() -> None:
    clock = FakeClock()
    gate = EchoGate(tail_cooldown_ms=350, barge_in_enabled=False, clock=clock)
    loud = _tone(0.1, amplitude=0.4)

    assert gate.should_accept(loud) == (True, False)

    assert gate.set_tts_speaking(True) is True
    assert gate.set_tts_speaking(True) is False  # Already speaking.
    assert gate.is_suppressed() is True
    assert gate.should_accept(loud) == (False, False)

    # TTS finishes -> still suppressed during tail cooldown.
    assert gate.set_tts_speaking(False) is False
    clock.advance(200)
    assert gate.is_in_cooldown() is True
    assert gate.should_accept(loud) == (False, False)

    # Past 350ms cooldown -> gate re-opens.
    clock.advance(200)
    assert gate.is_in_cooldown() is False
    assert gate.is_suppressed() is False
    assert gate.should_accept(loud) == (True, False)


def test_echo_gate_barge_in_threshold() -> None:
    clock = FakeClock()
    gate = EchoGate(
        tail_cooldown_ms=350,
        barge_in_enabled=True,
        barge_in_rms_threshold=0.2,
        clock=clock,
    )
    gate.set_tts_speaking(True)

    quiet = _tone(0.1, amplitude=0.05)  # RMS ~0.035 < 0.2
    loud = _tone(0.1, amplitude=0.5)  # RMS ~0.353 >= 0.2
    assert gate.should_accept(quiet) == (False, False)
    assert gate.should_accept(loud) == (True, True)
    status = gate.get_status()
    assert status["suppressed_chunks"] == 1
    assert status["barge_in_chunks"] == 1


@pytest.mark.asyncio
async def test_stt_service_emits_canonical_stream_event() -> None:
    received: list[StreamEvent] = []

    async def on_event(event: StreamEvent) -> None:
        received.append(event)

    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=200,
        pre_roll_ms=0,
        sample_rate=16000,
    )
    asr = FakeASR(
        [
            ASRResult(
                text="晚上好大家",
                language="zh",
                emotion="HAPPY",
                duration_s=0.5,
                backend="fake-asr",
            )
        ]
    )
    service = STTService(asr=asr, vad=vad, on_speech_event=on_event)

    await service.start()
    events = await service.feed_audio(_tone(0.3, amplitude=0.2), sample_rate=16000)
    assert events == []
    events = await service.feed_audio(_silence(0.24), sample_rate=16000)
    await service.stop()

    assert len(events) == 1
    assert len(received) == 1
    ev = received[0]
    assert ev.platform == Platform.MICROPHONE
    assert ev.event_type == EventType.SPEECH
    assert ev.priority == EventPriority.P0_MIC
    assert ev.user_name == "主播"
    assert ev.content == "晚上好大家"
    assert ev.metadata == {
        "language": "zh",
        "emotion": "HAPPY",
        "duration_s": 0.5,
        "asr_backend": "fake-asr",
        "vad_backend": "energy-vad",
        "barge_in": False,
    }


@pytest.mark.asyncio
async def test_stt_service_suppresses_tts_and_resets_vad_no_leaked_tail() -> None:
    clock = FakeClock()
    gate = EchoGate(tail_cooldown_ms=300, clock=clock)
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=200,
        pre_roll_ms=0,
        sample_rate=16000,
    )
    asr = FakeASR()
    service = STTService(asr=asr, vad=vad, echo_gate=gate)

    # Partial user utterance started before TTS began.
    await service.feed_audio(_tone(0.25, amplitude=0.2))
    # TTS begins -> must reset VAD so partial audio never leaks.
    service.set_tts_speaking(True)
    # Loud TTS playback during speaking must be suppressed.
    assert await service.feed_audio(_tone(0.4, amplitude=0.3)) == []
    service.set_tts_speaking(False)
    # Still within cooldown.
    clock.advance(100)
    assert await service.feed_audio(_tone(0.3, amplitude=0.3)) == []

    # After cooldown expires, silence alone must NOT flush any leaked prior utterance.
    clock.advance(400)
    assert await service.feed_audio(_silence(0.5)) == []
    assert await service.flush() == []
    assert asr.calls == []


@pytest.mark.asyncio
async def test_stt_service_drops_blank_transcriptions() -> None:
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=200,
        pre_roll_ms=0,
        sample_rate=16000,
    )
    asr = FakeASR([ASRResult(text="   \t\n  ", language="zh", backend="fake-asr")])
    received: list[StreamEvent] = []
    service = STTService(asr=asr, vad=vad, on_speech_event=received.append)

    await service.feed_audio(_tone(0.25, amplitude=0.2))
    emitted = await service.feed_audio(_silence(0.25))
    assert emitted == []
    assert received == []
    assert service.get_status()["dropped_blank_count"] == 1


@pytest.mark.asyncio
async def test_stt_service_barge_in_sets_metadata_flag() -> None:
    clock = FakeClock()
    gate = EchoGate(
        tail_cooldown_ms=350,
        barge_in_enabled=True,
        barge_in_rms_threshold=0.15,
        clock=clock,
    )
    vad = EnergyVAD(
        threshold_rms=0.05,
        min_speech_ms=100,
        min_silence_ms=200,
        pre_roll_ms=0,
        sample_rate=16000,
    )
    asr = FakeASR([ASRResult(text="等等", language="zh", backend="fake-asr")])
    service = STTService(asr=asr, vad=vad, echo_gate=gate)

    service.set_tts_speaking(True)
    # Loud user interruption passes EchoGate.
    await service.feed_audio(_tone(0.25, amplitude=0.4))
    service.set_tts_speaking(False)
    clock.advance(400)
    emitted = await service.feed_audio(_silence(0.25))
    assert len(emitted) == 1
    assert emitted[0].content == "等等"
    assert emitted[0].metadata["barge_in"] is True


@pytest.mark.asyncio
async def test_stt_service_stop_during_active_capture_leaves_no_dangling_tasks() -> None:
    class FakeCapture:
        def __init__(self) -> None:
            self.started = False
            self.stopped = False
            self._queue: asyncio.Queue[tuple[np.ndarray, int]] = asyncio.Queue()

        def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
            del loop
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        async def read_chunk(self) -> tuple[np.ndarray, int]:
            return await self._queue.get()

        def get_status(self) -> dict[str, Any]:
            return {"running": self.started and not self.stopped}

    fake_cap = FakeCapture()
    service = STTService(
        asr=FakeASR(),
        vad=EnergyVAD(sample_rate=16000),
        capture=fake_cap,  # type: ignore[arg-type]
    )

    await service.start()
    assert fake_cap.started is True
    assert service.get_status()["running"] is True
    await asyncio.sleep(0)

    await service.stop()
    assert fake_cap.stopped is True
    assert service.get_status()["running"] is False
    remaining = [t for t in asyncio.all_tasks() if t.get_name() == "openvts-stt-capture"]
    assert remaining == []


def test_get_stt_model_status_on_empty_dir(tmp_path: Path) -> None:
    status = get_stt_model_status(tmp_path)
    assert status["ready"] is False
    assert status["asr_ready"] is False
    assert status["vad_ready"] is False
    assert status["status"] == "missing_models"
    assert status["silero_vad"]["available"] is False
    assert status["silero_vad"]["backend"] == "energy-vad"
    assert status["sensevoice"]["available"] is False
    assert status["sensevoice"]["backend"] == "noop"
    assert status["message"]

    # Missing directory path also does not crash.
    missing = get_stt_model_status(tmp_path / "does_not_exist")
    assert missing["ready"] is False


def test_get_stt_model_status_degraded_when_only_sensevoice_present(tmp_path: Path) -> None:
    sv = tmp_path / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    sv.mkdir()
    (sv / "model.onnx").write_bytes(b"fp32")
    (sv / "tokens.txt").write_text("a 0\n", encoding="utf-8")

    status = get_stt_model_status(tmp_path)
    assert status["status"] == "degraded"
    assert status["asr_ready"] is True
    assert status["vad_ready"] is False
    assert status["ready"] is True
    assert status["sensevoice"]["available"] is True
    assert status["sensevoice"]["ready"] is True
    assert status["silero_vad"]["available"] is False
    assert status["silero_vad"]["ready"] is False
    assert status["silero_vad"]["backend"] == "energy-vad"
    assert "EnergyVAD" in status["message"]


def test_model_discovery_and_tag_parsing(tmp_path: Path) -> None:
    # Should ignore kokoro directories when scanning a shared models root.
    kokoro = tmp_path / "kokoro"
    kokoro.mkdir()
    (kokoro / "model.onnx").write_bytes(b"k")
    (kokoro / "tokens.txt").write_text("a 0\n", encoding="utf-8")
    assert find_sensevoice_models(tmp_path) is None

    sv = tmp_path / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    sv.mkdir()
    (sv / "model.onnx").write_bytes(b"fp32")
    int8 = sv / "model.int8.onnx"
    int8.write_bytes(b"int8")
    tokens = sv / "tokens.txt"
    tokens.write_text("a 0\n", encoding="utf-8")
    silero = tmp_path / "silero_vad.onnx"
    silero.write_bytes(b"vad")

    assert find_sensevoice_models(tmp_path) == (int8, tokens)
    assert find_silero_model(tmp_path) == silero

    text, lang, emotion = parse_sensevoice_text("<|zh|><|HAPPY|><|Speech|>你好啊！")
    assert text == "你好啊！"
    assert lang == "zh"
    assert emotion == "HAPPY"

    text2, lang2, emotion2 = parse_sensevoice_text("Hello world", lang="<|en|>", emotion="NEUTRAL")
    assert text2 == "Hello world"
    assert lang2 == "en"
    assert emotion2 == "NEUTRAL"

    noop = NoopASR()
    assert noop.is_ready is False
    res = noop.transcribe(_tone(0.1), sample_rate=16000)
    assert res.text == ""
    assert res.backend == "noop"


def test_list_input_devices_handles_portaudio_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenSD:
        @staticmethod
        def query_devices() -> Any:
            raise RuntimeError("PortAudio not initialized")

    monkeypatch.setattr(capture_mod, "_sd", BrokenSD())
    assert list_input_devices() == []


def test_list_input_devices_filters_input_only(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDefault:
        device = (1, 0)

    class FakeSD:
        default = FakeDefault()

        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            return [
                {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000.0},
                {"name": "USB Mic", "max_input_channels": 2, "default_samplerate": 48000.0},
            ]

    monkeypatch.setattr(capture_mod, "_sd", FakeSD())
    devices = list_input_devices()
    assert len(devices) == 1
    assert devices[0]["index"] == 1
    assert devices[0]["name"] == "USB Mic"
    assert devices[0]["is_default"] is True


def test_resample_linear_48k_to_16k() -> None:
    src = _tone(0.5, amplitude=0.5, freq_hz=440.0, sr=48000)
    dst = resample_linear(src, src_rate=48000, dst_rate=16000)
    assert dst.dtype == np.float32
    assert dst.shape == (8000,)
    expected = _tone(0.5, amplitude=0.5, freq_hz=440.0, sr=16000)
    assert np.allclose(dst, expected, atol=1e-5)

    # Stereo 2D input averages to mono.
    stereo = np.stack([src, src], axis=1)
    mono_dst = resample_linear(stereo, src_rate=48000, dst_rate=16000)
    assert mono_dst.shape == (8000,)
    assert np.allclose(mono_dst, expected, atol=1e-5)

    with pytest.raises(ValueError):
        resample_linear(src, src_rate=0, dst_rate=16000)


@pytest.mark.asyncio
async def test_mic_stream_capture_bounded_queue_drops_oldest() -> None:
    cap = MicStreamCapture(sample_rate=16000, max_queue_size=2)
    cap._push_bounded(np.full(4, 1.0, dtype=np.float32))
    cap._push_bounded(np.full(4, 2.0, dtype=np.float32))
    cap._push_bounded(np.full(4, 3.0, dtype=np.float32))

    assert cap.dropped_chunks == 1
    assert cap.queue.qsize() == 2
    first, sr1 = await cap.read_chunk()
    second, sr2 = await cap.read_chunk()
    assert sr1 == 16000 and sr2 == 16000
    assert float(first[0]) == 2.0
    assert float(second[0]) == 3.0
