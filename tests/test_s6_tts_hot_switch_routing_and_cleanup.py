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

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.storage import qwen_models
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.qwen_tts_engine import (
    ENGINE_NAME_QWEN3_TTS,
    QwenTTSEngine,
    SubprocessQwenWorkerClient,
)
from openvts_live.tts.qwen_tts_worker import (
    QwenWorkerState,
    _stereo_to_mono_safe_local,
)
from openvts_live.tts.reference_import import stereo_to_mono_safe
from openvts_live.tts.service import TTSService
from openvts_live.tts.voice_features import (
    QWEN_ENGINE_FAMILY,
    FrozenVoiceRef,
    frozen_feature_path,
)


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
# Defects #2 (engine side) & #4: FILES declaration vs builtin + stale frozen
# ---------------------------------------------------------------------------


@dataclass
class _StubPromptItem:
    ref_code: Any = None
    ref_spk_embedding: Any = None
    x_vector_only_mode: bool = True
    icl_mode: bool = False
    ref_text: str | None = None


class _StubTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def to(self, *, dtype: Any = None, device: Any = None) -> _StubTensor:
        _ = device
        if dtype is not None:
            return _StubTensor(self._arr.astype(dtype))
        return self

    def detach(self) -> _StubTensor:
        return self

    def cpu(self) -> _StubTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _StubTorch:
    def __init__(self) -> None:
        self.float32 = np.float32
        self.int64 = np.int64

    @staticmethod
    def from_numpy(arr: np.ndarray) -> _StubTensor:
        return _StubTensor(np.asarray(arr))

    @staticmethod
    def manual_seed(seed: int) -> None:
        _ = seed


class _StubQwenMixedModel:
    """Stub supporting both custom_voice and voice_clone to assert exact routing."""

    def __init__(self) -> None:
        self.prompt_calls: list[dict[str, Any]] = []
        self.clone_calls: list[dict[str, Any]] = []
        self.custom_calls: list[dict[str, Any]] = []

    def create_voice_clone_prompt(
        self,
        *,
        ref_audio: Any,
        ref_text: str | None = None,
        x_vector_only_mode: bool = True,
    ) -> list[_StubPromptItem]:
        self.prompt_calls.append({"ref_text": ref_text, "x_vector_only_mode": x_vector_only_mode})
        if isinstance(ref_audio, tuple):
            wav, _sr = ref_audio
            val = float(np.mean(np.abs(wav))) + 0.25
        else:
            val = 0.35
        emb = np.full((1, 16), val, dtype=np.float32)
        return [_StubPromptItem(ref_spk_embedding=emb, x_vector_only_mode=True)]

    def generate_voice_clone(
        self,
        *,
        text: str,
        language: str,
        voice_clone_prompt: Any,
        **kwargs: Any,
    ) -> tuple[list[np.ndarray], int]:
        self.clone_calls.append({"text": text, "language": language, "kwargs": kwargs})
        _ = voice_clone_prompt
        t = np.arange(2400, dtype=np.float32) / 24000.0
        return [0.25 * np.sin(2.0 * np.pi * 240.0 * t)], 24000

    def generate_custom_voice(
        self,
        *,
        text: str,
        language: str,
        speaker: str,
        instruct: str = "",
        **kwargs: Any,
    ) -> tuple[list[np.ndarray], int]:
        self.custom_calls.append(
            {"text": text, "language": language, "speaker": speaker, "instruct": instruct}
        )
        t = np.arange(2400, dtype=np.float32) / 24000.0
        return [0.25 * np.sin(2.0 * np.pi * 320.0 * t)], 24000


class _InProcessWorkerClient:
    def __init__(self, state: QwenWorkerState) -> None:
        self.state = state
        self.requests: list[dict[str, Any]] = []

    def is_alive(self) -> bool:
        return True

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None = None,
        cancel_check: Any = None,
        progress_event_callback: Any = None,
    ) -> dict[str, Any]:
        _ = (timeout_sec, cancel_check, progress_event_callback)
        self.requests.append(dict(payload))
        return self.state.process_request(dict(payload))

    def close(self) -> None:
        return None


@dataclass
class _PackProxy:
    id: str
    name: str
    tracks: list[VoiceTrack]
    frozen_profiles: dict[str, Any] = field(default_factory=dict)


def test_s6_2_builtin_only_ignores_stale_frozen_profile_and_missing_feature(
    tmp_path: Path,
) -> None:
    """Switching a pack from FILES to builtin-only must ignore leftover frozen_profiles."""
    feat_dir = tmp_path / "voices" / "_features"
    ref_wav = _write_test_wav(tmp_path / "refs" / "orig.wav")

    stub_model = _StubQwenMixedModel()
    state = QwenWorkerState(
        requested_device="cpu",
        model_loader=lambda **_kw: stub_model,
        prompt_item_cls=_StubPromptItem,
        torch_module=_StubTorch(),
    )
    client = _InProcessWorkerClient(state)
    eng = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        features_dir=feat_dir,
        worker_client=client,
        model_mode="auto",
    )

    # First freeze a legitimate FILES pack to obtain a real frozen_ref
    file_pack = _PackProxy(
        id="vp_switch",
        name="原文件声线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    frozen = eng.freeze_voice_feature(file_pack)
    assert frozen["ok"] is True
    feature_ref: FrozenVoiceRef = frozen["feature_ref"]

    # Case A: Replace FILES track with BUILTIN track, keeping stale frozen_profiles
    builtin_with_stale_ref = _PackProxy(
        id="vp_switch",
        name="已切内置",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                builtin_voice_id="zh-CN-XiaoxiaoNeural",
                weight=1.0,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: feature_ref.to_dict()},
    )
    assert QwenTTSEngine._has_declared_file_tracks(builtin_with_stale_ref) is False
    mode, _spk, tracks, base_fb = eng._route_request(builtin_with_stale_ref, None)
    assert mode == "custom_voice"
    assert tracks == []
    assert base_fb is False

    res_a = eng.synthesize("切到内置音色后必须走内置", voice_profile=builtin_with_stale_ref)
    assert res_a.engine_name == ENGINE_NAME_QWEN3_TTS
    assert len(stub_model.custom_calls) == 1
    assert len(stub_model.clone_calls) == 0

    # Case B: Delete the old frozen blob AND keep zero-weight FILES + positive PRESET
    blob = frozen_feature_path(feat_dir, feature_ref.feature_id)
    blob.unlink()
    builtin_zero_files_missing_blob = _PackProxy(
        id="vp_switch",
        name="零权重文件加内置",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=0.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                builtin_voice_id="zh-CN-XiaoxiaoNeural",
                weight=1.0,
            ),
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: feature_ref.to_dict()},
    )
    assert QwenTTSEngine._has_declared_file_tracks(builtin_zero_files_missing_blob) is False
    res_b = eng.synthesize(
        "旧特征已删但当前仅内置轨也必须正常合成",
        voice_profile=builtin_zero_files_missing_blob,
    )
    assert res_b.engine_name == ENGINE_NAME_QWEN3_TTS
    assert len(stub_model.custom_calls) == 2
    assert len(stub_model.clone_calls) == 0


def test_s6_4_empty_file_paths_files_track_never_falls_back_to_custom_voice(
    tmp_path: Path,
) -> None:
    """Empty file_paths on a FILES track must never silently fall back to CustomVoice."""
    feat_dir = tmp_path / "voices" / "_features"
    stub_model = _StubQwenMixedModel()
    state = QwenWorkerState(
        requested_device="cpu",
        model_loader=lambda **_kw: stub_model,
        prompt_item_cls=_StubPromptItem,
        torch_module=_StubTorch(),
    )
    client = _InProcessWorkerClient(state)
    eng = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        features_dir=feat_dir,
        worker_client=client,
        model_mode="auto",
    )

    # Config-only / v0.7.6 legacy pack: positive-weight FILES track with empty file_paths
    legacy_empty = VoicePack(
        id="vp_legacy_empty",
        name="旧包空路径",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=1.0,
            )
        ],
    )
    assert QwenTTSEngine._has_declared_file_tracks(legacy_empty) is True
    mode, _spk, tracks, _fb = eng._route_request(legacy_empty, None)
    assert mode == "voice_clone"
    assert tracks == []

    res = eng.synthesize("空路径文件轨绝不能静默走内置", voice_profile=legacy_empty)
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.blend_fallback_reason == "reference_files_missing"
    assert len(stub_model.custom_calls) == 0
    assert len(client.requests) == 0


def test_s6_2_and_4_positive_files_track_with_valid_frozen_and_missing_originals_works(
    tmp_path: Path,
) -> None:
    """Shared boundary: positive FILES track with valid frozen feature works without originals."""
    feat_dir = tmp_path / "voices" / "_features"
    ref_wav = _write_test_wav(tmp_path / "refs" / "orig.wav")

    stub_model = _StubQwenMixedModel()
    state = QwenWorkerState(
        requested_device="cpu",
        model_loader=lambda **_kw: stub_model,
        prompt_item_cls=_StubPromptItem,
        torch_module=_StubTorch(),
    )
    client = _InProcessWorkerClient(state)
    eng = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        features_dir=feat_dir,
        worker_client=client,
        model_mode="auto",
    )

    pack = _PackProxy(
        id="vp_frozen_ok",
        name="固化后无原件",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    frozen = eng.freeze_voice_feature(pack)
    assert frozen["ok"] is True
    pack.frozen_profiles[QWEN_ENGINE_FAMILY] = frozen["feature_ref"].to_dict()

    # Delete original AND even empty out file_paths while keeping positive-weight FILES track
    ref_wav.unlink()
    pack.tracks[0].file_paths = []

    assert QwenTTSEngine._has_declared_file_tracks(pack) is True
    res = eng.synthesize("无原件但有有效特征仍可正常克隆", voice_profile=pack)
    assert res.engine_name == ENGINE_NAME_QWEN3_TTS
    assert "固定声线" in res.synthesis_mode_detail
    assert len(stub_model.clone_calls) == 1
    assert len(stub_model.custom_calls) == 0


# ---------------------------------------------------------------------------
# Defect #6: Stereo-to-mono preserves active speech after >10s leading silence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "downmix_fn",
    [stereo_to_mono_safe, _stereo_to_mono_safe_local],
    ids=["reference_import", "qwen_tts_worker"],
)
def test_s6_6_stereo_to_mono_preserves_speech_after_long_leading_silence(
    downmix_fn: Any,
) -> None:
    """Both downmix implementations preserve active speech after >10s silence."""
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


# ---------------------------------------------------------------------------
# Defect #9: Late temp WAV cleanup after soft-cancel / timeout / close
# ---------------------------------------------------------------------------


def _write_delayed_wav_worker_script(path: Path) -> Path:
    path.write_text(
        "import json, os, sys, time, wave\n"
        "from pathlib import Path\n"
        "\n"
        "def write_wav(out_path):\n"
        "    p = Path(out_path)\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    with wave.open(str(p), 'wb') as wf:\n"
        "        wf.setnchannels(1)\n"
        "        wf.setsampwidth(2)\n"
        "        wf.setframerate(24000)\n"
        "        wf.writeframes((b'\\x00\\x10') * 1200)\n"
        "\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    cmd = req.get('cmd')\n"
        "    if cmd == 'ping':\n"
        "        msg = {'id': req['id'], 'ok': True, 'pid': os.getpid()}\n"
        "        sys.stdout.write(json.dumps(msg) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif cmd == 'synthesize':\n"
        "        pre_sleep = float(req.get('pre_write_sleep', 0.30))\n"
        "        post_sleep = float(req.get('post_write_sleep', 0.0))\n"
        "        if pre_sleep > 0:\n"
        "            time.sleep(pre_sleep)\n"
        "        out_p = req.get('output_path')\n"
        "        if out_p:\n"
        "            write_wav(out_p)\n"
        "        if post_sleep > 0:\n"
        "            time.sleep(post_sleep)\n"
        "        resp = {\n"
        "            'id': req['id'],\n"
        "            'ok': True,\n"
        "            'pid': os.getpid(),\n"
        "            'wav_path': str(req.get('reported_wav_path') or out_p or ''),\n"
        "            'sample_rate': 24000,\n"
        "            'base_model_loaded': True,\n"
        "            'custom_model_loaded': True,\n"
        "            'backend': 'cpu',\n"
        "            'device': 'cpu',\n"
        "        }\n"
        "        sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif cmd == 'shutdown':\n"
        "        break\n",
        encoding="utf-8",
    )
    return path


def _wait_in_flight(client: SubprocessQwenWorkerClient, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with client._proc_lock:
            if client._in_flight and client._active_req_id is not None:
                return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for client request to enter active in-flight state")


def test_s6_9_soft_cancel_late_output_cleaned_on_next_request(tmp_path: Path) -> None:
    """Late WAV written after soft-cancel is deleted on drain while keeping warm PID."""
    script = _write_delayed_wav_worker_script(tmp_path / "late_wav_worker.py")
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    try:
        pid_before = int(client.request({"cmd": "ping"})["pid"])

        fd, tmp_wav_str = tempfile.mkstemp(
            prefix="openvts_qwen_out_", suffix=".wav", dir=str(tmp_path)
        )
        os.close(fd)
        tmp_wav = Path(tmp_wav_str)
        client.register_temp_output(tmp_wav)

        err_box: list[BaseException] = []

        def _run() -> None:
            try:
                client.request(
                    {
                        "cmd": "synthesize",
                        "mode": "custom_voice",
                        "output_path": str(tmp_wav),
                        "pre_write_sleep": 0.30,
                    }
                )
            except BaseException as exc:
                err_box.append(exc)

        th = threading.Thread(target=_run)
        th.start()
        _wait_in_flight(client)
        assert client.soft_cancel_inflight(grace_sec=3.0) is True
        th.join(timeout=2.0)
        assert err_box and type(err_box[0]).__name__ == "_WorkerCancelledError"

        # Simulate QwenTTSEngine.synthesize finally block deleting the initial 0-byte file
        if tmp_wav.is_file():
            tmp_wav.unlink()
        client.unregister_temp_output(tmp_wav)

        # Next request drains the late response & keeps warm PID; late WAV must be cleaned up!
        ping2 = client.request({"cmd": "ping"})
        assert ping2["ok"] is True
        assert int(ping2["pid"]) == pid_before
        assert not tmp_wav.exists(), "Late-written temp WAV leaked after next-request drain!"
    finally:
        client.close()


def test_s6_9_soft_cancel_late_output_cleaned_without_next_request(tmp_path: Path) -> None:
    """Late WAV written after soft-cancel is deleted even when NO next request arrives."""
    script = _write_delayed_wav_worker_script(tmp_path / "late_wav_no_next.py")
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    try:
        assert client.request({"cmd": "ping"})["ok"] is True

        fd, tmp_wav_str = tempfile.mkstemp(
            prefix="openvts_qwen_out_", suffix=".wav", dir=str(tmp_path)
        )
        os.close(fd)
        tmp_wav = Path(tmp_wav_str)
        client.register_temp_output(tmp_wav)

        err_box: list[BaseException] = []

        def _run() -> None:
            try:
                client.request(
                    {
                        "cmd": "synthesize",
                        "mode": "custom_voice",
                        "output_path": str(tmp_wav),
                        "pre_write_sleep": 0.25,
                    }
                )
            except BaseException as exc:
                err_box.append(exc)

        th = threading.Thread(target=_run)
        th.start()
        _wait_in_flight(client)
        assert client.soft_cancel_inflight(grace_sec=3.0) is True
        th.join(timeout=2.0)
        assert err_box and type(err_box[0]).__name__ == "_WorkerCancelledError"

        # Delete initial 0-byte file and DO NOT send any next request!
        if tmp_wav.is_file():
            tmp_wav.unlink()
        client.unregister_temp_output(tmp_wav)

        # Wait for the worker to finish its late write and for _pump_stdout to unlink it.
        assert client._discard_done_event.wait(timeout=3.0) is True
        assert not tmp_wav.exists(), "Late-written temp WAV leaked when no next request arrived!"
        assert client.is_alive() is True
    finally:
        client.close()


def test_s6_9_soft_cancel_late_output_cleaned_on_close(tmp_path: Path) -> None:
    """Calling close() while a soft-cancelled worker is still running cleans up late WAV."""
    script = _write_delayed_wav_worker_script(tmp_path / "late_wav_close.py")
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    assert client.request({"cmd": "ping"})["ok"] is True

    fd, tmp_wav_str = tempfile.mkstemp(
        prefix="openvts_qwen_out_", suffix=".wav", dir=str(tmp_path)
    )
    os.close(fd)
    tmp_wav = Path(tmp_wav_str)
    client.register_temp_output(tmp_wav)

    err_box: list[BaseException] = []

    def _run() -> None:
        try:
            client.request(
                {
                    "cmd": "synthesize",
                    "mode": "custom_voice",
                    "output_path": str(tmp_wav),
                    "pre_write_sleep": 0.20,
                    "post_write_sleep": 0.20,
                }
            )
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_run)
    th.start()
    _wait_in_flight(client)
    assert client.soft_cancel_inflight(grace_sec=3.0) is True
    th.join(timeout=2.0)
    assert err_box and type(err_box[0]).__name__ == "_WorkerCancelledError"

    if tmp_wav.is_file():
        tmp_wav.unlink()
    client.unregister_temp_output(tmp_wav)

    # Wait until the worker has written tmp_wav (mid-post_write_sleep), then close immediately!
    deadline = time.monotonic() + 2.0
    while not tmp_wav.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tmp_wav.exists()

    client.close()
    assert not tmp_wav.exists(), "Temp WAV leaked after client.close()!"
    time.sleep(0.25)
    assert not tmp_wav.exists(), "Worker re-created temp WAV after client.close()!"


def test_s6_9_soft_cancel_drain_timeout_and_request_timeout_cleanup(tmp_path: Path) -> None:
    """Drain timeout and hard request timeout both terminate worker and clean registered WAV."""
    script = _write_delayed_wav_worker_script(tmp_path / "late_wav_timeout.py")
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    try:
        # Part A: Soft-cancel drain timeout (worker writes at 0.08s then sleeps 2s > grace=0.2s)
        pid_a = int(client.request({"cmd": "ping"})["pid"])
        fd_a, wav_a_str = tempfile.mkstemp(
            prefix="openvts_qwen_out_", suffix=".wav", dir=str(tmp_path)
        )
        os.close(fd_a)
        wav_a = Path(wav_a_str)
        client.register_temp_output(wav_a)

        err_a: list[BaseException] = []

        def _run_a() -> None:
            try:
                client.request(
                    {
                        "cmd": "synthesize",
                        "mode": "custom_voice",
                        "output_path": str(wav_a),
                        "pre_write_sleep": 0.08,
                        "post_write_sleep": 2.0,
                    }
                )
            except BaseException as exc:
                err_a.append(exc)

        th_a = threading.Thread(target=_run_a)
        th_a.start()
        _wait_in_flight(client)
        assert client.soft_cancel_inflight(grace_sec=0.20) is True
        th_a.join(timeout=2.0)
        assert err_a and type(err_a[0]).__name__ == "_WorkerCancelledError"

        # Wait until worker re-writes wav_a during its long post_write_sleep
        deadline = time.monotonic() + 2.0
        while not wav_a.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert wav_a.exists()

        # Next request hits drain timeout -> kills worker, cleans wav_a, starts fresh worker PID
        ping_b = client.request({"cmd": "ping"})
        assert ping_b["ok"] is True
        assert int(ping_b["pid"]) != pid_a
        assert not wav_a.exists(), "Registered temp WAV leaked after soft-cancel drain timeout!"

        # Part B: Hard request timeout after worker writes file
        fd_b, wav_b_str = tempfile.mkstemp(
            prefix="openvts_qwen_out_", suffix=".wav", dir=str(tmp_path)
        )
        os.close(fd_b)
        wav_b = Path(wav_b_str)
        client.register_temp_output(wav_b)
        with pytest.raises(TimeoutError):
            client.request(
                {
                    "cmd": "synthesize",
                    "mode": "custom_voice",
                    "output_path": str(wav_b),
                    "pre_write_sleep": 0.05,
                    "post_write_sleep": 2.0,
                },
                timeout_sec=0.25,
            )
        assert not wav_b.exists(), "Registered temp WAV leaked after hard request timeout!"
    finally:
        client.close()


def test_s6_9_unregistered_output_path_never_deleted_and_engine_e2e_no_leak(
    tmp_path: Path,
) -> None:
    """Only client-registered temp paths are deleted; QwenTTSEngine soft-cancel leaves 0 leaks."""
    script = _write_delayed_wav_worker_script(tmp_path / "late_wav_unreg.py")
    client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    user_keep = tmp_path / "user_owned_keep.wav"
    rogue_keep = tmp_path / "rogue_reported_keep.wav"
    rogue_keep.write_bytes(b"KEEP_ME")
    try:
        assert client.request({"cmd": "ping"})["ok"] is True

        # Unregistered output_path + rogue reported wav_path -> neither may ever be deleted!
        err_box: list[BaseException] = []

        def _run_unreg() -> None:
            try:
                client.request(
                    {
                        "cmd": "synthesize",
                        "mode": "custom_voice",
                        "output_path": str(user_keep),
                        "reported_wav_path": str(rogue_keep),
                        "pre_write_sleep": 0.20,
                    }
                )
            except BaseException as exc:
                err_box.append(exc)

        th = threading.Thread(target=_run_unreg)
        th.start()
        _wait_in_flight(client)
        assert client.soft_cancel_inflight(grace_sec=3.0) is True
        th.join(timeout=2.0)
        assert err_box and type(err_box[0]).__name__ == "_WorkerCancelledError"

        assert client._discard_done_event.wait(timeout=3.0) is True
        assert user_keep.is_file(), "Unregistered output_path must NEVER be deleted!"
        assert rogue_keep.is_file() and rogue_keep.read_bytes() == b"KEEP_ME"
    finally:
        client.close()

    assert user_keep.is_file(), "Unregistered output_path must NEVER be deleted on close()!"
    assert rogue_keep.is_file() and rogue_keep.read_bytes() == b"KEEP_ME"

    # End-to-end through QwenTTSEngine + SubprocessQwenWorkerClient: zero leaked temp WAVs
    engine_client = SubprocessQwenWorkerClient(
        Path(sys.executable),
        worker_script=script,
        request_timeout_sec=10.0,
        load_timeout_sec=10.0,
    )
    eng = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        features_dir=tmp_path / "features",
        worker_client=engine_client,
        model_mode="custom_voice",
    )
    temp_dir = Path(tempfile.gettempdir())
    before_files = set(temp_dir.glob("openvts_qwen_out_*.wav"))
    try:
        assert engine_client.request({"cmd": "ping"})["ok"] is True

        res_box: list[SynthesizedAudio] = []

        def _run_eng() -> None:
            res_box.append(eng.synthesize("会被软取消的一句话"))

        # Inject pre_write_sleep via default 0.30s in worker script
        th_e = threading.Thread(target=_run_eng)
        th_e.start()
        _wait_in_flight(engine_client)
        eng.soft_cancel_inflight(grace_sec=3.0)
        th_e.join(timeout=3.0)
        assert res_box and res_box[0].engine_name == ENGINE_NAME_FALLBACK

        # Wait for late worker completion with NO next request
        assert engine_client._discard_done_event.wait(timeout=3.0) is True
        after_files = set(temp_dir.glob("openvts_qwen_out_*.wav"))
        assert after_files - before_files == set(), (
            f"Leaked openvts_qwen_out_*.wav after QwenTTSEngine soft-cancel: "
            f"{after_files - before_files}"
        )
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# S6 Round-2 Item #4: preview_model_id matches _route_request & synthesis
# ---------------------------------------------------------------------------


def test_s6_r2_preview_model_id_matches_route_request_and_synthesis_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """preview_model_id must stay aligned with _route_request across all track/mode combos."""
    monkeypatch.delenv("OPENVTS_QWEN_BASE_MODEL_ID", raising=False)
    monkeypatch.delenv("OPENVTS_QWEN_CUSTOM_MODEL_ID", raising=False)

    feat_dir = tmp_path / "voices" / "_features"
    ref_wav = _write_test_wav(tmp_path / "refs" / "valid_ref.wav")
    missing_wav = tmp_path / "refs" / "deleted_ref.wav"

    stub_model = _StubQwenMixedModel()
    state = QwenWorkerState(
        requested_device="cpu",
        model_loader=lambda **_kw: stub_model,
        prompt_item_cls=_StubPromptItem,
        torch_module=_StubTorch(),
    )
    client = _InProcessWorkerClient(state)

    def _make_engine(model_mode: str) -> QwenTTSEngine:
        return QwenTTSEngine(
            runtime_dir=tmp_path / "rt",
            features_dir=feat_dir,
            worker_client=client,
            model_mode=model_mode,
        )

    # Freeze one valid FILES pack to get a real frozen_ref on disk
    seed_pack = _PackProxy(
        id="vp_r2_seed",
        name="真实固化基线",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    seed_eng = _make_engine("auto")
    frozen = seed_eng.freeze_voice_feature(seed_pack)
    assert frozen["ok"] is True
    real_frozen_dict = frozen["feature_ref"].to_dict()

    # 1. Pure builtin + stale frozen_profiles (auto & base) -> preview=CUSTOM, route=custom_voice
    builtin_stale = _PackProxy(
        id="vp_r2_builtin_stale",
        name="纯内置残留特征",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                builtin_voice_id="zh-CN-XiaoxiaoNeural",
                weight=1.0,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: real_frozen_dict},
    )
    for mode_cfg, expect_base_fb in (("auto", False), ("base", True)):
        audio = SimpleNamespace(tts_qwen_model_mode=mode_cfg)
        eng = _make_engine(mode_cfg)
        assert QwenTTSEngine.preview_model_id(audio, builtin_stale) == qwen_models.CUSTOM
        route_mode, _spk, route_tracks, base_fb = eng._route_request(builtin_stale, None)
        assert route_mode == "custom_voice"
        assert route_tracks == []
        assert base_fb is expect_base_fb
        res = eng.synthesize("纯内置残留特征不误检Base", voice_profile=builtin_stale)
        assert res.engine_name == ENGINE_NAME_QWEN3_TTS
        assert client.requests[-1]["mode"] == "custom_voice"
        assert client.requests[-1]["model_id"] == qwen_models.CUSTOM

    # 2. Zero-weight FILES + positive BUILTIN + stale frozen -> preview=CUSTOM, route=custom_voice
    zero_files_builtin = _PackProxy(
        id="vp_r2_zero_files",
        name="零权重文件轨加内置",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=0.0,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                builtin_voice_id="zh-CN-XiaoxiaoNeural",
                weight=1.0,
            ),
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: real_frozen_dict},
    )
    audio_auto = SimpleNamespace(tts_qwen_model_mode="auto")
    eng_auto = _make_engine("auto")
    assert QwenTTSEngine.preview_model_id(audio_auto, zero_files_builtin) == qwen_models.CUSTOM
    assert eng_auto._route_request(zero_files_builtin, None)[0] == "custom_voice"
    res_zero = eng_auto.synthesize("零权重文件轨走内置", voice_profile=zero_files_builtin)
    assert res_zero.engine_name == ENGINE_NAME_QWEN3_TTS
    assert client.requests[-1]["mode"] == "custom_voice"
    assert client.requests[-1]["model_id"] == qwen_models.CUSTOM

    # 3. Positive FILES with empty file_paths & no frozen (auto & base) -> preview=BASE,
    #    route=voice_clone, synthesize reports reference_files_missing (never CustomVoice!)
    empty_files_pack = VoicePack(
        id="vp_r2_empty_files",
        name="空路径文件轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=1.0,
            )
        ],
    )
    missing_path_pack = VoicePack(
        id="vp_r2_missing_path",
        name="缺失路径文件轨",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(missing_wav)],
                weight=1.0,
            )
        ],
    )
    for pack in (empty_files_pack, missing_path_pack):
        for mode_cfg in ("auto", "base"):
            audio = SimpleNamespace(tts_qwen_model_mode=mode_cfg)
            eng = _make_engine(mode_cfg)
            assert QwenTTSEngine.preview_model_id(audio, pack) == qwen_models.BASE
            route_mode, _spk, route_tracks, base_fb = eng._route_request(pack, None)
            assert route_mode == "voice_clone"
            assert route_tracks == []
            assert base_fb is False
            req_before = len(client.requests)
            res_missing = eng.synthesize("空路径正权重文件轨提示缺件", voice_profile=pack)
            assert res_missing.engine_name == ENGINE_NAME_FALLBACK
            assert res_missing.blend_fallback_reason == "reference_files_missing"
            assert "参考音频原件缺失" in res_missing.synthesis_mode_detail
            assert len(client.requests) == req_before

    # 4. Positive FILES with valid frozen feature & missing originals -> preview=BASE,
    #    route=voice_clone, synthesize succeeds with frozen Base voice
    frozen_no_orig = _PackProxy(
        id="vp_r2_frozen_no_orig",
        name="有效特征无原件",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[],
                weight=1.0,
            )
        ],
        frozen_profiles={QWEN_ENGINE_FAMILY: real_frozen_dict},
    )
    assert QwenTTSEngine.preview_model_id(audio_auto, frozen_no_orig) == qwen_models.BASE
    assert eng_auto._route_request(frozen_no_orig, None)[0] == "voice_clone"
    res_frozen = eng_auto.synthesize("有效特征无原件正常合成", voice_profile=frozen_no_orig)
    assert res_frozen.engine_name == ENGINE_NAME_QWEN3_TTS
    assert "固定声线" in res_frozen.synthesis_mode_detail
    assert client.requests[-1]["mode"] == "voice_clone"
    assert client.requests[-1]["model_id"] == qwen_models.BASE

    # 5. Normal control: positive FILES with live WAV -> preview=BASE, route=voice_clone
    assert QwenTTSEngine.preview_model_id(audio_auto, seed_pack) == qwen_models.BASE
    assert eng_auto._route_request(seed_pack, None)[0] == "voice_clone"

    # 6. Explicit custom_voice mode (including whitespace/case) -> preview=CUSTOM & route=custom
    for raw_mode in ("custom_voice", " CUSTOM_VOICE "):
        audio_cv = SimpleNamespace(tts_qwen_model_mode=raw_mode)
        eng_cv = _make_engine(raw_mode)
        for pack in (seed_pack, frozen_no_orig, empty_files_pack):
            assert QwenTTSEngine.preview_model_id(audio_cv, pack) == qwen_models.CUSTOM
            assert eng_cv._route_request(pack, None)[0] == "custom_voice"
        res_cv = eng_cv.synthesize("明确custom_voice模式", voice_profile=seed_pack)
        assert res_cv.engine_name == ENGINE_NAME_QWEN3_TTS
        assert client.requests[-1]["mode"] == "custom_voice"
        assert client.requests[-1]["model_id"] == qwen_models.CUSTOM

    # 7. Custom model ID overrides on audio config are preserved and stripped
    audio_custom_ids = SimpleNamespace(
        tts_qwen_model_mode="auto",
        tts_qwen_base_model_id="  custom/base-repo  ",
        tts_qwen_model_id="  custom/cv-repo  ",
    )
    assert QwenTTSEngine.preview_model_id(audio_custom_ids, empty_files_pack) == "custom/base-repo"
    assert QwenTTSEngine.preview_model_id(audio_custom_ids, builtin_stale) == "custom/cv-repo"
