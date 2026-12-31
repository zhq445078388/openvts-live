"""S6 round-1 targeted regression tests for defects #1, #2 (engine), #4, #6, and #9."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.reference_import import stereo_to_mono_safe
from openvts_live.tts.service import TTSService


def _write_test_wav(
    path: Path, freq_hz: float = 220.0, dur_sec: float = 0.25, sr: int = 24000
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


class _RecordingBroadcaster:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.client_count = 1

    async def publish(self, event_type: str, **payload: Any) -> None:
        self.events.append((event_type, dict(payload)))


class _RecordingPlayer(AudioPlayer):
    """Headless AudioPlayer that records the voice marker value of every played chunk."""

    def __init__(self, *, chunk_ms: float = 20.0) -> None:
        super().__init__(headless=True, chunk_ms=chunk_ms)
        self.played_records: list[tuple[float, int, float]] = []

    async def play(self, samples: Any, sample_rate: int, **kwargs: Any) -> bool:
        arr = np.asarray(samples, dtype=np.float32).ravel()
        marker = float(arr[0]) if arr.size > 0 else 0.0
        self.played_records.append((time.monotonic(), int(arr.size), round(marker, 4)))
        return await super().play(samples, sample_rate, **kwargs)


class _MarkedDelaySynthesizer:
    """Controllable synthesizer encoding voice_profile['marker'] into audio samples."""

    def __init__(
        self,
        *,
        synth_delay_sec: float = 0.04,
        audio_dur_sec: float = 0.24,
        sr: int = 16000,
    ) -> None:
        self.synth_delay_sec = float(synth_delay_sec)
        self.audio_dur_sec = float(audio_dur_sec)
        self.sr = int(sr)
        self.calls: list[dict[str, Any]] = []
        self.soft_cancel_count = 0
        self.hard_cancel_count = 0
        self.block_on_call_index: int | None = None
        self.blocked_entered = asyncio.Event()
        self.unblock_event = asyncio.Event()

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
        _ = (speed, emotion, emotion_intensity)
        marker = float((voice_profile or {}).get("marker", 0.1))
        call_idx = len(self.calls)
        self.calls.append(
            {
                "text": text,
                "marker": marker,
                "pitch_shift": float(pitch_shift),
                "voice_id": voice_id,
            }
        )
        if self.block_on_call_index is not None and call_idx == self.block_on_call_index:
            self.blocked_entered.set()
            await self.unblock_event.wait()
        elif self.synth_delay_sec > 0:
            await asyncio.sleep(self.synth_delay_sec)
        n = max(1, int(round(self.sr * self.audio_dur_sec)))
        samples = np.full(n, marker, dtype=np.float32)
        return SynthesizedAudio(
            samples=samples,
            sample_rate=self.sr,
            duration_sec=self.audio_dur_sec,
            voice_id=voice_id or "test",
            text=text,
            engine_name="mock-marked",
        )


# ---------------------------------------------------------------------------
# Defect #1: Hot voice switch invalidates prefetched & in-flight synthesis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s6_1_hot_voice_switch_drops_prefetched_utterance_and_subtitles() -> None:
    """Reproduces #1 probe: prefetched B must never play old voice or emit subtitles."""
    synth = _MarkedDelaySynthesizer(synth_delay_sec=0.04, audio_dur_sec=0.28)
    player = _RecordingPlayer(chunk_ms=20.0)
    broadcaster = _RecordingBroadcaster()
    emitted_subtitles: list[str] = []

    svc = TTSService(
        synth,
        player,
        broadcaster,
        realtime=True,
        tts_tier="xhigh",
        prefetch_maxsize=2,
        voice_profile={"marker": 0.11},
        speaker_name="旧声线",
        subtitle_callback=emitted_subtitles.append,
    )

    try:
        r_a = await svc.speak("第一句正在播")
        r_b = await svc.speak("第二句已预取但切声线后绝不能播")

        started_a = await svc.wait_playback_start(r_a["utterance_id"], timeout=2.0)
        assert started_a is not None
        # Wait until B has definitely been prefetched under marker=0.11
        deadline = time.monotonic() + 2.0
        while len(synth.calls) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.06)
        assert len(synth.calls) == 2
        assert synth.calls[1]["marker"] == pytest.approx(0.11)

        # Hot-switch voice profile while A is playing and B is already prefetched
        t_switch = time.monotonic()
        svc.set_active_voice_profile({"marker": 0.77}, pitch_shift=1.5, speaker_name="新声线")

        r_c = await svc.speak("第三句全程使用新声线")

        out_a = await svc.wait_utterance(r_a["utterance_id"], timeout=3.0)
        out_b = await svc.wait_utterance(r_b["utterance_id"], timeout=3.0)
        out_c = await svc.wait_utterance(r_c["utterance_id"], timeout=3.0)

        assert out_a is not None and out_a["interrupted"] is True
        assert out_b is not None
        assert out_b["interrupted"] is True
        assert out_b["completed"] is False
        assert out_b["played_text"] == ""
        assert svc.get_playback_started_at(r_b["utterance_id"]) is None

        assert out_c is not None and out_c["completed"] is True and out_c["interrupted"] is False

        # No stale marker=0.11 audio started playing after the switch!
        played_after_switch = [m for ts, _n, m in player.played_records if ts >= t_switch]
        assert played_after_switch == [pytest.approx(0.77, abs=1e-3)]

        # Prefetched B never emitted subtitle_start or subtitle_callback; C used new speaker.
        starts = [p for ev, p in broadcaster.events if ev == "subtitle_start"]
        assert all(p["text"] != "第二句已预取但切声线后绝不能播" for p in starts)
        assert "第二句已预取但切声线后绝不能播" not in emitted_subtitles
        c_starts = [p for p in starts if p["text"] == "第三句全程使用新声线"]
        assert len(c_starts) == 1
        assert c_starts[0]["speaker"] == "新声线"
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_s6_1_hot_voice_switch_mid_multichunk_never_mixes_voices() -> None:
    """Switching voice mid-synthesis of a multi-chunk utterance cancels it cleanly."""
    synth = _MarkedDelaySynthesizer(synth_delay_sec=0.01, audio_dur_sec=0.10)
    # Block on chunk 1 of the multi-chunk utterance (call index 1)
    synth.block_on_call_index = 1
    player = _RecordingPlayer(chunk_ms=20.0)
    broadcaster = _RecordingBroadcaster()

    svc = TTSService(
        synth,
        player,
        broadcaster,
        realtime=True,
        tts_tier="xhigh",
        prefetch_maxsize=2,
        voice_profile={"marker": 0.22},
        pitch_shift=-1.0,
        speaker_name="原声",
    )

    # Long text that splits into >= 2 chunks under streaming tier
    multi_chunk_old = (
        "这是第一段需要分片合成的长句子，用来确认前半段和后半段不会混用不同声线。"
        "这是第二段紧跟着的长句子，如果在合成中途切换声线就必须整句作废。"
    )
    multi_chunk_new = (
        "这是切换后的全新多片句子，第一段就应当使用新声线合成。"
        "这是第二段，也必须从头到尾一致使用新声线并且完整播放。"
    )

    try:
        r_old = await svc.speak(multi_chunk_old)
        await asyncio.wait_for(synth.blocked_entered.wait(), timeout=2.0)

        # Hot-switch while chunk 1 of r_old is in flight
        svc.set_active_voice_profile({"marker": 0.66}, pitch_shift=2.0, speaker_name="新声")
        synth.block_on_call_index = None
        synth.unblock_event.set()

        r_new = await svc.speak(multi_chunk_new)
        out_old = await svc.wait_utterance(r_old["utterance_id"], timeout=3.0)
        out_new = await svc.wait_utterance(r_new["utterance_id"], timeout=3.0)

        assert out_old is not None and out_old["interrupted"] is True
        assert synth.soft_cancel_count >= 1
        assert out_new is not None and out_new["completed"] is True

        # Every chunk synthesized for r_new used marker=0.66 and pitch_shift=2.0
        new_calls = [c for c in synth.calls if c["marker"] == pytest.approx(0.66)]
        assert len(new_calls) >= 2
        assert all(c["pitch_shift"] == pytest.approx(2.0) for c in new_calls)

        # r_old never mixed 0.22 and 0.66 in its own synthesis calls
        old_calls = [c for c in synth.calls if c["text"] in multi_chunk_old]
        assert old_calls and all(c["marker"] == pytest.approx(0.22) for c in old_calls)
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_s6_1_hot_voice_switch_low_tier_no_prefetch_and_normal_control() -> None:
    """Low tier (prefetch=0) does not deadlock on hot switch; normal flow unaffected."""
    synth = _MarkedDelaySynthesizer(synth_delay_sec=0.02, audio_dur_sec=0.06)
    player = _RecordingPlayer(chunk_ms=20.0)
    svc = TTSService(
        synth,
        player,
        realtime=False,
        tts_tier="low",
        prefetch_maxsize=0,
        voice_profile={"marker": 0.33},
    )

    try:
        # Normal control without switching
        r1 = await svc.speak("正常第一句", wait_done=True)
        assert r1["completed"] is True
        assert player.played_records[-1][2] == pytest.approx(0.33, abs=1e-3)

        # Enqueue and immediately hot-switch before playback begins
        r_drop = await svc.speak("会被切走的句子")
        svc.set_active_voice_profile({"marker": 0.88}, speaker_name="新档")
        r_keep = await svc.speak("切换后的新句子", wait_done=True)

        out_drop = await svc.wait_utterance(r_drop["utterance_id"], timeout=2.0)
        assert out_drop is not None and out_drop["interrupted"] is True
        assert r_keep["completed"] is True
        assert player.played_records[-1][2] == pytest.approx(0.88, abs=1e-3)
    finally:
        await svc.close()


# ---------------------------------------------------------------------------
# Defect #6: Stereo-to-mono preserves active speech after >10s leading silence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "downmix_fn",
    [stereo_to_mono_safe],
    ids=["reference_import"],
)
def test_s6_6_stereo_to_mono_preserves_speech_after_long_leading_silence(
    downmix_fn: Any,
) -> None:
    """Downmix implementation preserves active speech after >10s silence."""
    sr = 48000
    lead_n = int(round(10.03 * sr))  # >10s leading silence (matches #6 review probe)
    speech_n = sr
    t = np.arange(speech_n, dtype=np.float32) / float(sr)
    speech = (
        0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1320.0 * t)
    ).astype(np.float32)

    expected_peak = float(np.max(np.abs(speech)))
    # 1. Phase-aligned stereo after 10.03s silence -> preserves speech via (L+R)/2
    aligned = np.zeros((lead_n + speech_n, 2), dtype=np.float32)
    aligned[lead_n:, 0] = speech
    aligned[lead_n:, 1] = speech
    out_aligned = downmix_fn(aligned, sr)
    assert out_aligned.shape == (lead_n + speech_n,)
    assert float(np.max(np.abs(out_aligned[lead_n:]))) == pytest.approx(expected_peak, abs=1e-4)
    assert np.allclose(out_aligned[lead_n:], speech, atol=1e-5)

    # 2. Delayed/comb-prone stereo after 10.03s silence -> selects stronger channel (no comb loss)
    delay_samples = 18  # ~0.375 ms inter-mic delay
    delayed = np.zeros((lead_n + speech_n, 2), dtype=np.float32)
    delayed[lead_n:, 0] = speech
    delayed[lead_n + delay_samples :, 1] = 0.8 * speech[:-delay_samples]
    out_delayed = downmix_fn(delayed, sr)
    assert out_delayed.shape == (lead_n + speech_n,)
    assert np.allclose(out_delayed[lead_n:], speech, atol=1e-5)

    # 3. Speech only on Right channel after 11s silence -> keeps Right channel
    right_only = np.zeros((sr * 11 + speech_n, 2), dtype=np.float32)
    right_only[sr * 11 :, 1] = speech
    out_right = downmix_fn(right_only, sr)
    assert np.allclose(out_right[sr * 11 :], speech, atol=1e-5)

    # 4. Short tail signal in the final <100ms remainder after 10.05s silence -> preserved
    rem_lead = int(round(10.05 * sr))
    rem_tail = int(round(0.03 * sr))
    tail_clip = np.zeros((rem_lead + rem_tail, 2), dtype=np.float32)
    tail_tone = 0.35 * np.sin(2.0 * np.pi * 600.0 * np.arange(rem_tail, dtype=np.float32) / sr)
    tail_clip[rem_lead:, 0] = tail_tone
    tail_clip[rem_lead:, 1] = tail_tone
    out_tail = downmix_fn(tail_clip, sr)
    assert float(np.max(np.abs(out_tail[rem_lead:]))) > 0.30

    # 5. Control: truly all-silent stereo still returns zeros
    silent = np.zeros((sr * 11, 2), dtype=np.float32)
    out_silent = downmix_fn(silent, sr)
    assert out_silent.shape == (sr * 11,)
    assert float(np.max(np.abs(out_silent))) == 0.0


