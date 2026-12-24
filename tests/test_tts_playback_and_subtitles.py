"""Tests for lip-sync envelope, interruptible playback, OBS subtitles, and TTSService."""

from __future__ import annotations

import ast
import asyncio
import json
import math
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import connect

from openvts_live.mcp_server.protocols import TTSBackend
from openvts_live.tts.lipsync import LipSyncAnalyzer
from openvts_live.tts.playback import AudioPlayer, _is_virtual_cable, list_output_devices
from openvts_live.tts.service import TTSService, TTSSynthesizer
from openvts_live.tts.subtitles import SubtitleBroadcaster, render_obs_subtitle_html


def _sine_wave(
    duration_sec: float,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
) -> list[float]:
    count = int(duration_sec * sample_rate)
    two_pi_f = 2.0 * math.pi * freq_hz
    return [amplitude * math.sin(two_pi_f * i / sample_rate) for i in range(count)]


def _silence(duration_sec: float, sample_rate: int = 16000) -> list[float]:
    return [0.0] * int(duration_sec * sample_rate)


@dataclass(slots=True)
class FakeSynthesizedAudio:
    samples: list[float]
    sample_rate: int
    duration_sec: float
    voice_id: str
    text: str
    engine_name: str = "fake"


class FakeSynthesizer:
    """Fast local duck-typed synthesizer matching ``TTSSynthesizer``."""

    def __init__(
        self,
        duration_sec: float = 0.24,
        sample_rate: int = 16000,
        duration_by_text: dict[str, float] | None = None,
    ) -> None:
        self.duration_sec = duration_sec
        self.sample_rate = sample_rate
        self.duration_by_text = dict(duration_by_text) if duration_by_text else {}
        self.calls: list[dict[str, Any]] = []
        self.delay_sec: float = 0.0

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
    ) -> FakeSynthesizedAudio:
        self.calls.append(
            {
                "text": text,
                "voice_profile": voice_profile,
                "voice_id": voice_id,
                "speed": speed,
                "pitch_shift": pitch_shift,
            }
        )
        if self.delay_sec > 0.0:
            await asyncio.sleep(self.delay_sec)
        base_dur = self.duration_by_text.get(text, self.duration_sec)
        dur = max(0.04, base_dur / max(0.25, speed))
        samples = _sine_wave(dur, sample_rate=self.sample_rate, amplitude=0.6)
        return FakeSynthesizedAudio(
            samples=samples,
            sample_rate=self.sample_rate,
            duration_sec=dur,
            voice_id=voice_id or "fake_voice",
            text=text,
            engine_name="fake-tts",
        )


class TestLipSyncAnalyzer:
    def test_silence_stays_zero(self) -> None:
        analyzer = LipSyncAnalyzer()
        chunk = _silence(0.02, 16000)
        for _ in range(10):
            assert analyzer.compute_chunk_level(chunk) == 0.0

    def test_loud_sine_attacks_smoothly_and_releases_to_zero(self) -> None:
        analyzer = LipSyncAnalyzer()
        loud_chunk = _sine_wave(0.02, 16000, amplitude=0.6)
        silent_chunk = _silence(0.02, 16000)

        attack_levels = [analyzer.compute_chunk_level(loud_chunk) for _ in range(8)]
        assert attack_levels[0] > 0.0
        assert attack_levels[0] < attack_levels[-1]
        assert attack_levels[-1] > 0.5
        assert all(0.0 <= lvl <= 1.0 for lvl in attack_levels)

        release_levels = [analyzer.compute_chunk_level(silent_chunk) for _ in range(25)]
        assert release_levels[0] < attack_levels[-1]
        assert release_levels[-1] == 0.0
        for earlier, later in zip(release_levels, release_levels[1:], strict=False):
            assert later <= earlier

    def test_extract_frames_exact_20ms_count_and_non_mutating(self) -> None:
        analyzer = LipSyncAnalyzer(frame_ms=20.0)
        sample_rate = 16000
        # 0.2s silence + 0.4s sine + 0.4s silence = 1.0s => exact 50 frames.
        audio = (
            _silence(0.2, sample_rate)
            + _sine_wave(0.4, sample_rate, amplitude=0.55)
            + _silence(0.4, sample_rate)
        )
        frames = analyzer.extract_frames(audio, sample_rate)
        assert len(frames) == 50
        assert frames[0].timestamp_sec == pytest.approx(0.0)
        assert frames[1].timestamp_sec == pytest.approx(0.02)
        assert frames[-1].timestamp_sec == pytest.approx(0.98)
        assert all(f.level == 0.0 for f in frames[:10])
        assert max(f.level for f in frames[10:30]) > 0.5
        assert frames[-1].level == 0.0
        # Streaming state remains untouched
        assert analyzer.current_level == 0.0

    def test_array_input_and_reset(self) -> None:
        analyzer = LipSyncAnalyzer()
        buf = array("f", _sine_wave(0.02, 16000, amplitude=0.7))
        assert analyzer.compute_chunk_level(buf) > 0.3
        analyzer.reset()
        assert analyzer.current_level == 0.0

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(ValueError):
            LipSyncAnalyzer(frame_ms=0.0)
        with pytest.raises(ValueError):
            LipSyncAnalyzer(attack_alpha=0.0)
        with pytest.raises(ValueError):
            LipSyncAnalyzer(release_alpha=1.5)
        with pytest.raises(ValueError):
            LipSyncAnalyzer().extract_frames([0.1, 0.2], sample_rate=0)


class TestAudioPlayer:
    def test_list_output_devices_and_virtual_cable_detection(self) -> None:
        devices = list_output_devices()
        assert isinstance(devices, list)
        assert _is_virtual_cable("CABLE Input (VB-Audio Virtual Cable)")
        assert _is_virtual_cable("Voicemeeter Aux Input")
        assert not _is_virtual_cable("Speakers (Realtek High Definition Audio)")

    async def test_headless_playback_emits_20ms_lipsync_and_trailing_zero(self) -> None:
        player = AudioPlayer(headless=True, chunk_ms=20.0)
        player.set_device("CABLE Input")
        assert player.device == "CABLE Input"

        levels: list[float] = []
        progresses: list[float] = []
        samples = _sine_wave(0.20, sample_rate=16000, amplitude=0.6)

        completed = await player.play(
            samples,
            16000,
            on_lipsync=levels.append,
            on_progress=progresses.append,
            realtime=False,
        )
        assert completed is True
        # 10 chunks of 20ms + 1 guaranteed trailing 0.0
        assert len(levels) == 11
        assert max(levels[:-1]) > 0.5
        assert levels[-1] == 0.0
        assert len(progresses) == 10
        assert progresses[-1] == pytest.approx(1.0)
        assert player.is_playing is False

    async def test_stop_with_fade_interrupts_and_resets_lipsync_to_zero(self) -> None:
        player = AudioPlayer(headless=True, chunk_ms=20.0)
        levels: list[float] = []
        progresses: list[float] = []
        samples = _sine_wave(0.80, sample_rate=16000, amplitude=0.65)  # 40 chunks

        interrupted = False

        def on_progress(frac: float) -> None:
            nonlocal interrupted
            progresses.append(frac)
            if not interrupted and len(progresses) >= 4:
                interrupted = True
                asyncio.get_running_loop().create_task(player.stop(fade_ms=60))

        completed = await player.play(
            samples,
            16000,
            on_lipsync=levels.append,
            on_progress=on_progress,
            realtime=False,
        )
        assert completed is False
        assert len(progresses) < 40
        assert levels[-1] == 0.0
        assert player.is_playing is False

    async def test_stop_immediate_fade_zero(self) -> None:
        player = AudioPlayer(headless=True, chunk_ms=20.0)
        levels: list[float] = []
        samples = _sine_wave(0.60, sample_rate=16000, amplitude=0.65)

        stop_task_created = False

        def on_progress(_frac: float) -> None:
            nonlocal stop_task_created
            if not stop_task_created:
                stop_task_created = True
                asyncio.get_running_loop().create_task(player.stop(fade_ms=0))

        completed = await player.play(
            samples,
            16000,
            on_lipsync=levels.append,
            on_progress=on_progress,
            realtime=False,
        )
        assert completed is False
        assert levels[-1] == 0.0
        assert len(levels) < 10

    async def test_empty_audio_returns_true_and_emits_zero(self) -> None:
        player = AudioPlayer(headless=True)
        levels: list[float] = []
        completed = await player.play([], 16000, on_lipsync=levels.append, realtime=False)
        assert completed is True
        assert levels == [0.0]


class TestSubtitleBroadcaster:
    async def test_loopback_websocket_events_and_late_join(self) -> None:
        broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
        await broadcaster.start()
        try:
            assert broadcaster.is_running
            assert broadcaster.bound_port is not None and broadcaster.bound_port > 0
            assert broadcaster.ws_url == f"ws://127.0.0.1:{broadcaster.bound_port}"

            async with connect(broadcaster.ws_url) as ws:
                for _ in range(20):
                    if broadcaster.client_count == 1:
                        break
                    await asyncio.sleep(0.01)
                assert broadcaster.client_count == 1

                await broadcaster.publish(
                    "subtitle_start",
                    text="你好世界",
                    emotion="happy",
                    speaker="小爱",
                    progress=0.0,
                    duration_sec=1.2,
                )
                await broadcaster.publish(
                    "subtitle_progress",
                    text="你好世界",
                    emotion="happy",
                    speaker="小爱",
                    progress=0.5,
                    duration_sec=1.2,
                )
                await broadcaster.publish(
                    "subtitle_end",
                    text="你好世界",
                    emotion="happy",
                    speaker="小爱",
                    progress=1.0,
                    duration_sec=1.2,
                )
                await broadcaster.publish("subtitle_clear")

                received = [
                    json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0)) for _ in range(4)
                ]
                assert [msg["type"] for msg in received] == [
                    "subtitle_start",
                    "subtitle_progress",
                    "subtitle_end",
                    "subtitle_clear",
                ]
                assert received[0]["text"] == "你好世界"
                assert received[0]["emotion"] == "happy"
                assert received[0]["speaker"] == "小爱"
                assert received[1]["progress"] == pytest.approx(0.5)
                assert received[2]["progress"] == pytest.approx(1.0)

            # Late-connecting client receives last_event snapshot
            async with connect(broadcaster.ws_url) as late_ws:
                snapshot = json.loads(await asyncio.wait_for(late_ws.recv(), timeout=2.0))
                assert snapshot["type"] == "subtitle_clear"

            # Publish with disconnected clients must not raise
            await broadcaster.publish("subtitle_start", text="无人收听")
        finally:
            await broadcaster.stop()
            assert broadcaster.client_count == 0
            assert not broadcaster.is_running

    def test_render_obs_subtitle_html(self) -> None:
        ws_url = "ws://127.0.0.1:9999"
        html = render_obs_subtitle_html(ws_url)
        assert ws_url in html
        assert "background: transparent" in html
        assert "WebSocket" in html
        assert "http://" not in html
        assert "https://" not in html


class TestTTSService:
    async def test_protocol_compliance_fifo_and_hooks(self) -> None:
        synth = FakeSynthesizer(duration_sec=0.20, sample_rate=16000)
        player = AudioPlayer(headless=True, chunk_ms=20.0)
        broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
        await broadcaster.start()

        lipsync_levels: list[float] = []
        speaking_states: list[bool] = []
        service = TTSService(synth, player=player, subtitle_broadcaster=broadcaster, realtime=False)
        service.set_lipsync_callback(lipsync_levels.append)
        service.set_speaking_state_callback(speaking_states.append)
        service.set_active_voice_profile({"id": "prof-1"}, pitch_shift=2.0, speaker_name="星野")

        assert isinstance(synth, TTSSynthesizer)
        assert isinstance(service, TTSBackend)

        await service.start()
        try:
            async with connect(broadcaster.ws_url) as ws:
                first = await service.speak("第一句", emotion="happy", wait_done=False)
                assert first["ok"] is True
                assert first["queued"] is True
                assert first["utterance_id"].startswith("utt_")

                second_result = await service.speak("第二句", emotion="excited", wait_done=True)
                assert second_result["ok"] is True
                assert second_result["completed"] is True
                assert second_result["interrupted"] is False

                assert [c["text"] for c in synth.calls] == ["第一句", "第二句"]
                assert synth.calls[0]["voice_profile"] == {"id": "prof-1"}
                assert synth.calls[0]["pitch_shift"] == pytest.approx(2.0)

                assert speaking_states[0] is True
                assert speaking_states[-1] is False
                assert lipsync_levels[-1] == 0.0
                assert max(lipsync_levels) > 0.5

                events: list[dict[str, Any]] = []
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.1)
                    except TimeoutError:
                        break
                    events.append(json.loads(raw))

                types = [e["type"] for e in events]
                assert types.count("subtitle_start") == 2
                assert types.count("subtitle_end") == 2
                assert "subtitle_progress" in types
                assert events[0]["speaker"] == "星野"

                status = await service.get_status()
                assert status["speaking"] is False
                assert status["queue_size"] == 0
                assert status["last_text"] == "第二句"
                assert status["last_emotion"] == "excited"
                assert status["subtitle_clients"] == 1
                assert status["backend"] == "tts_service"
        finally:
            await service.close()
            await broadcaster.stop()

    async def test_interrupt_cancels_active_and_clears_pending_queue(self) -> None:
        synth = FakeSynthesizer(
            duration_sec=0.80,
            sample_rate=16000,
            duration_by_text={
                "正在播放的长句子": 1.50,
                "紧急插播": 0.12,
            },
        )
        player = AudioPlayer(headless=True, chunk_ms=20.0)
        broadcaster = SubtitleBroadcaster(host="127.0.0.1", port=0)
        await broadcaster.start()

        lipsync_levels: list[float] = []
        speaking_states: list[bool] = []
        active_started = asyncio.Event()
        service = TTSService(synth, player=player, subtitle_broadcaster=broadcaster, realtime=True)
        service.set_lipsync_callback(lipsync_levels.append)
        service.set_speaking_state_callback(speaking_states.append)
        service.set_subtitle_callback(
            lambda text: active_started.set() if text == "正在播放的长句子" else None
        )

        await service.start()
        try:
            async with connect(broadcaster.ws_url) as ws:
                task1 = asyncio.create_task(service.speak("正在播放的长句子", wait_done=True))
                await asyncio.wait_for(active_started.wait(), timeout=2.0)

                task2 = asyncio.create_task(service.speak("排队中将被清空", wait_done=True))
                queue_deadline = asyncio.get_running_loop().time() + 2.0
                while (await service.get_status())["queue_size"] < 1:
                    assert asyncio.get_running_loop().time() < queue_deadline
                    await asyncio.sleep(0)

                res3 = await service.speak(
                    "紧急插播",
                    emotion="surprised",
                    interrupt=True,
                    wait_done=True,
                )
                res1, res2 = await asyncio.gather(task1, task2)

                assert res1["interrupted"] is True
                assert res1["completed"] is False
                assert res2["interrupted"] is True
                assert res2["completed"] is False
                assert res3["completed"] is True
                assert res3["interrupted"] is False
                assert res3["text"] == "紧急插播"
                assert "排队中将被清空" not in [c["text"] for c in synth.calls]

                assert speaking_states[-1] is False
                assert lipsync_levels[-1] == 0.0

                events: list[dict[str, Any]] = []
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.1)
                    except TimeoutError:
                        break
                    events.append(json.loads(raw))

                event_types = [e["type"] for e in events]
                assert "subtitle_clear" in event_types
                assert event_types[-1] == "subtitle_end"
                assert events[-1]["text"] == "紧急插播"
        finally:
            await service.close()
            await broadcaster.stop()

    def test_no_print_calls_in_tts_modules(self) -> None:
        root = Path(__file__).resolve().parent.parent / "src" / "openvts_live" / "tts"
        for filename in ("lipsync.py", "playback.py", "subtitles.py", "service.py"):
            source = (root / filename).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=filename)
            prints = [
                node.lineno
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ]
            assert prints == [], f"Unexpected print() call(s) in {filename}: lines {prints}"
