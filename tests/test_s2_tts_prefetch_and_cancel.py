"""S2 self-verification tests: bounded cross-utterance prefetch, cancel/generation
isolation, subtitle/cue timing, prebaked ack playback, first-sentence segmentation,
and audio stream keep-alive.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import openvts_live.tts.playback as playback_mod
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.segmenter import SentenceSegmenter
from openvts_live.tts.service import TTSService


class _RecordingBroadcaster:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.client_count = 1

    async def publish(self, event_type: str, **payload: Any) -> None:
        self.events.append((event_type, dict(payload)))


class _TimedMockSynthesizer:
    """Async synthesizer tracking concurrency, order, and soft-cancel calls."""

    def __init__(
        self,
        *,
        synth_delay_sec: float = 0.08,
        audio_dur_sec: float = 0.14,
        sr: int = 16000,
    ) -> None:
        self.synth_delay_sec = float(synth_delay_sec)
        self.audio_dur_sec = float(audio_dur_sec)
        self.sr = int(sr)
        self.calls: list[str] = []
        self.active_count = 0
        self.max_concurrent = 0
        self.soft_cancel_count = 0
        self.hard_cancel_count = 0

    def is_real_model_ready(self) -> bool:
        return True

    def soft_cancel_inflight(self, grace_sec: float = 5.0) -> None:
        _ = grace_sec
        self.soft_cancel_count += 1

    def cancel_inflight(self) -> None:
        self.hard_cancel_count += 1

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
    ) -> SynthesizedAudio:
        _ = (voice_profile, speed, pitch_shift, emotion, emotion_intensity)
        self.calls.append(text)
        self.active_count += 1
        self.max_concurrent = max(self.max_concurrent, self.active_count)
        try:
            await asyncio.sleep(self.synth_delay_sec)
        finally:
            self.active_count -= 1
        n = max(1, int(round(self.sr * self.audio_dur_sec)))
        samples = np.full(n, 0.2, dtype=np.float32)
        return SynthesizedAudio(
            samples=samples,
            sample_rate=self.sr,
            duration_sec=self.audio_dur_sec,
            voice_id=voice_id or "test",
            text=text,
            engine_name="mock-streaming",
        )


def test_segmenter_first_sentence_soft_cap_and_reset() -> None:
    seg = SentenceSegmenter(soft_cap_chars=40, first_sentence_soft_cap_chars=12)

    # First sentence splits early at comma once >= 12 visible chars
    out1 = seg.feed("今天天气真的非常非常不错，我想带你去看看最新的模型效果，然后再一起聊聊天。")
    out1_all = out1 + seg.flush()
    assert len(out1_all) == 2
    assert out1_all[0] == "今天天气真的非常非常不错，"
    # Second sentence uses normal soft_cap_chars=40, so the inner comma did NOT split it early
    assert out1_all[1] == "我想带你去看看最新的模型效果，然后再一起聊聊天。"

    # After flush(), first_sentence_soft_cap_chars applies again for the new round
    out2 = seg.feed("第二轮开始啦我们聊点开心的，后面还有很多内容要接着说。") + seg.flush()
    assert out2[0] == "第二轮开始啦我们聊点开心的，"

    # Default (None) preserves legacy behavior
    legacy = SentenceSegmenter(soft_cap_chars=20)
    out_legacy = legacy.feed("一二三四五六七八九十十一十二，后面继续。") + legacy.flush()
    assert len(out_legacy) == 1


@pytest.mark.asyncio
async def test_audio_player_keep_stream_alive_reuse_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_streams: list[Any] = []

    class _FakeStream:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.active = True
            self.writes = 0
            self.closed = False
            self.aborted = False
            self.stopped = False
            created_streams.append(self)

        def start(self) -> None:
            self.active = True

        def write(self, data: Any) -> None:
            _ = data
            self.writes += 1

        def stop(self) -> None:
            self.stopped = True
            self.active = False

        def abort(self) -> None:
            self.aborted = True
            self.active = False

        def close(self) -> None:
            self.closed = True
            self.active = False

    fake_sd = SimpleNamespace(OutputStream=_FakeStream)
    monkeypatch.setattr(playback_mod, "_sd", fake_sd)

    player = AudioPlayer(headless=False, chunk_ms=20.0, keep_stream_alive_ms=150)
    samples = np.full(1600, 0.1, dtype=np.float32)

    # Two consecutive utterances at same device & rate reuse the exact same OutputStream
    assert await player.play(samples, 16000, realtime=False) is True
    assert await player.play(samples, 16000, realtime=False) is True
    assert len(created_streams) == 1
    assert created_streams[0].closed is False

    # Changing sample rate gracefully closes old stream and opens a new one
    assert await player.play(samples, 24000, realtime=False) is True
    assert len(created_streams) == 2
    assert created_streams[0].closed is True

    # Idle timer closes the cached stream cleanly
    await asyncio.sleep(0.25)
    assert created_streams[1].closed is True

    # close() also cleans up immediately
    assert await player.play(samples, 24000, realtime=False) is True
    assert len(created_streams) == 3
    await player.close()
    assert created_streams[2].closed is True


@pytest.mark.asyncio
async def test_tts_service_bounded_prefetch_overlaps_and_caps_depth() -> None:
    synth = _TimedMockSynthesizer(synth_delay_sec=0.09, audio_dur_sec=0.14)
    player = AudioPlayer(headless=True, chunk_ms=20.0)
    broadcaster = _RecordingBroadcaster()
    svc = TTSService(
        synth,
        player,
        broadcaster,
        realtime=True,
        tts_tier="xhigh",
        prefetch_maxsize=2,
    )

    try:
        t0 = time.monotonic()
        ids: list[str] = []
        for idx in range(6):
            res = await svc.speak(f"第{idx + 1}句话测试有界预生成")
            assert res["ok"] is True
            ids.append(res["utterance_id"])

        # Observe prefetch bound while utterance 1 is still playing
        await asyncio.sleep(0.20)
        st = await svc.get_status()
        assert st["prefetch_maxsize"] == 2
        assert st["prefetch_queue_size"] <= 2

        outcomes = [await svc.wait_utterance(uid, timeout=5.0) for uid in ids]
        elapsed = time.monotonic() - t0

        assert all(o is not None and o["completed"] is True for o in outcomes)
        # Strictly 1 active synth call at a time (GPU concurrency isolation)
        assert synth.max_concurrent == 1
        assert len(synth.calls) == 6

        # Serial would be ~6*(0.09+0.14) = 1.38s; pipelined should be ~0.09 + 6*0.14 = 0.93s
        assert elapsed < 1.22, (
            f"Prefetch pipeline did not overlap synthesis/playback: {elapsed:.3f}s"
        )

        # Check subtitle_start / subtitle_end pairing and strict FIFO order
        starts = [p["text"] for ev, p in broadcaster.events if ev == "subtitle_start"]
        ends = [p["text"] for ev, p in broadcaster.events if ev == "subtitle_end"]
        expected_texts = [f"第{idx + 1}句话测试有界预生成" for idx in range(6)]
        assert starts == expected_texts
        assert ends == expected_texts
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_tts_service_interrupt_drops_prefetched_audio_and_subtitles() -> None:
    synth = _TimedMockSynthesizer(synth_delay_sec=0.05, audio_dur_sec=0.30)
    player = AudioPlayer(headless=True, chunk_ms=20.0)
    broadcaster = _RecordingBroadcaster()
    emitted_subtitles: list[str] = []

    svc = TTSService(
        synth,
        player,
        broadcaster,
        realtime=True,
        tts_tier="xhigh",
        prefetch_maxsize=2,
        subtitle_callback=emitted_subtitles.append,
    )

    try:
        r1 = await svc.speak("第一句正在播放会被打断")
        r2 = await svc.speak("第二句已预生成但绝不能播放")
        r3 = await svc.speak("第三句已预生成也绝不能播放")
        r4 = await svc.speak("第四句排队中绝不能播放")

        # Wait until utterance 1 has started playing AND utterance 2 has been prefetched
        started_at = await svc.wait_playback_start(r1["utterance_id"], timeout=2.0)
        assert started_at is not None
        await asyncio.sleep(0.14)

        # Interrupt with new utterance
        r_new = await svc.speak("新的插话内容", interrupt=True, wait_done=True)
        assert r_new["completed"] is True

        o1 = await svc.wait_utterance(r1["utterance_id"], timeout=2.0)
        o2 = await svc.wait_utterance(r2["utterance_id"], timeout=2.0)
        o3 = await svc.wait_utterance(r3["utterance_id"], timeout=2.0)
        o4 = await svc.wait_utterance(r4["utterance_id"], timeout=2.0)

        assert o1 is not None and o1["interrupted"] is True
        for dropped in (o2, o3, o4):
            assert dropped is not None
            assert dropped["interrupted"] is True
            assert dropped["completed"] is False
            assert dropped["played_text"] == ""
            assert svc.get_playback_started_at(dropped["utterance_id"]) is None

        # Prefetched-but-dropped utterances NEVER emitted subtitle_start or subtitle_callback!
        started_subs = [p["text"] for ev, p in broadcaster.events if ev == "subtitle_start"]
        assert "第二句已预生成但绝不能播放" not in started_subs
        assert "第三句已预生成也绝不能播放" not in started_subs
        assert "第四句排队中绝不能播放" not in started_subs
        assert "第二句已预生成但绝不能播放" not in emitted_subtitles
        assert "新的插话内容" in started_subs
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_tts_service_prebaked_ack_and_long_queue_rapid_interrupt_stability() -> None:
    synth = _TimedMockSynthesizer(synth_delay_sec=0.06, audio_dur_sec=0.10)
    player = AudioPlayer(headless=True, chunk_ms=20.0)
    broadcaster = _RecordingBroadcaster()
    svc = TTSService(
        synth,
        player,
        broadcaster,
        realtime=True,
        tts_tier="xhigh",
        prefetch_maxsize=2,
    )

    try:
        # 1. Prebaked ack_filler plays in ~0ms synthesis wait without calling synthesizer
        ack_pcm = np.full(int(16000 * 0.12), 0.15, dtype=np.float32)
        t_ack0 = time.monotonic()
        ack_res = await svc.speak_prebaked(ack_pcm, 16000, display_text="嗯…")
        assert ack_res["ok"] is True and ack_res["prebaked"] is True
        # Queue real sentence right behind ack so it synthesizes while ack plays
        real_res = await svc.speak("马上就好")
        ack_start = await svc.wait_playback_start(ack_res["utterance_id"], timeout=1.0)
        assert ack_start is not None
        assert (ack_start - t_ack0) < 0.08
        ack_out = await svc.wait_utterance(ack_res["utterance_id"], timeout=2.0)
        real_out = await svc.wait_utterance(real_res["utterance_id"], timeout=2.0)
        assert ack_out is not None and ack_out["completed"] is True
        assert real_out is not None and real_out["completed"] is True
        assert synth.calls == ["马上就好"]  # ack did NOT call synthesizer

        # 2. Rapid repeated interrupts & long queue stress test (zero deadlocks, zero leaks)
        for round_idx in range(8):
            await svc.speak(f"长队列句子A-{round_idx}", interrupt=(round_idx > 0))
            await svc.speak(f"长队列句子B-{round_idx}")
            await asyncio.sleep(0.015)

        final = await svc.speak("最终收尾一句", interrupt=True, wait_done=True)
        assert final["completed"] is True
        st = await svc.get_status()
        assert st["queue_size"] == 0
        assert st["prefetch_queue_size"] == 0
        assert st["speaking"] is False
        assert st["voice_state"] == "idle"
        assert synth.soft_cancel_count >= 1 or synth.max_concurrent == 1
    finally:
        await svc.close()
