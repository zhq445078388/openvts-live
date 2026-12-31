"""Strict R-1 contract tests for MossNanoTTSEngine <-> OpenVoiceMixerTTSEngine."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec, patch

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.moss_nano_engine import MossNanoTTSEngine
from openvts_live.tts.progress import TTSProgressEvent
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine


def test_r1_ov2_signature_contract() -> None:
    """Lock the retired OpenVoiceMixerTTSEngine stub signature so legacy callers cannot drift."""
    assert not hasattr(OpenVoiceMixerTTSEngine, "synthesize_detailed")
    sig = inspect.signature(OpenVoiceMixerTTSEngine.synthesize)
    params = sig.parameters
    assert "text" in params
    assert "voice_profile" in params
    assert "voice_id" in params
    assert "on_progress" not in params
    # Accepts keyword passthrough (**_kwargs) for cancel_check / progress callbacks.
    assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    assert OpenVoiceMixerTTSEngine().is_real_model_ready() is False


def test_r1_missing_moss_fallback_calls_real_ov2_synthesize_with_progress_and_cancel(
    tmp_path: Path,
) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path / "empty_rt", language="ZH", device="cpu")
    events: list[TTSProgressEvent] = []
    calls: list[dict[str, Any]] = []

    legacy_mock = create_autospec(OpenVoiceMixerTTSEngine, instance=True)

    def _fake_synth(
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        cancel_check: Any = None,
        progress_callback: Any = None,
        progress_event_callback: Any = None,
    ) -> SynthesizedAudio:
        calls.append(
            {
                "text": text,
                "voice_profile": voice_profile,
                "voice_id": voice_id,
                "speed": speed,
                "pitch_shift": pitch_shift,
                "cancel_check": cancel_check,
                "progress_callback": progress_callback,
                "progress_event_callback": progress_event_callback,
            }
        )
        assert progress_event_callback is not None
        progress_event_callback(
            TTSProgressEvent(
                stage="synthesis",
                message="OV2 fallback synth",
                backend="cpu",
                device="cpu",
                device_name="CPU",
            )
        )
        return SynthesizedAudio(
            samples=np.full(2400, 0.05, dtype=np.float32),
            sample_rate=22050,
            duration_sec=2400 / 22050.0,
            voice_id="v_fb",
            text=text,
            engine_name="openvoice-v2-melo",
            backend="cpu",
            device="cpu",
            device_name="CPU",
            warnings=("ov2-warn",),
        )

    legacy_mock.synthesize.side_effect = _fake_synth
    eng._legacy_fallback = legacy_mock

    chunks = list(
        eng.synthesize_stream(
            "你好，回退测试。",
            voice_id="v_fb",
            speed=1.1,
            pitch_shift=0.5,
            on_progress=events.append,
        )
    )
    assert len(chunks) == 1
    assert chunks[0].is_final is True
    assert chunks[0].samples.size == 2400
    assert chunks[0].sample_rate == 22050
    assert chunks[0].engine_name == "openvoice-v2-melo"
    assert chunks[0].backend == "cpu"
    assert chunks[0].device == "cpu"
    assert any("尚未就绪" in w for w in chunks[0].warnings)
    assert "ov2-warn" in chunks[0].warnings
    assert len(events) == 1
    assert isinstance(events[0], TTSProgressEvent)
    assert events[0].stage == "synthesis"
    assert calls[0]["speed"] == 1.1
    assert calls[0]["pitch_shift"] == 0.5
    assert callable(calls[0]["cancel_check"])

    # Pre-cancelled fallback must not invoke legacy synthesize.
    legacy_mock.synthesize.reset_mock()
    cancelled_chunks = list(
        eng.synthesize_stream("不应合成", cancel_check=lambda: True, on_progress=events.append)
    )
    assert cancelled_chunks == []
    legacy_mock.synthesize.assert_not_called()


def test_r1_no_anchor_bridge_uses_real_ov2_synthesize_and_guards_empty_or_cancel(
    tmp_path: Path,
) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path, language="ZH", device="cpu")
    eng._loaded_model_dir = tmp_path
    eng._codec_meta = {
        "sample_rate": 24000,
        "codec_config": {"num_quantizers": 16, "codebook_size": 1024},
    }
    eng._encoder_fp = {
        "digest": "d" * 64,
        "spec": {"num_quantizers": 16, "codebook_size": 1024},
    }
    pack = VoicePack(
        id="bridge_test",
        name="NoAnchor",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="female_zh_gentle",
                weight=1.0,
            )
        ],
    )
    events: list[TTSProgressEvent] = []
    encode_calls = 0

    def _fake_encode(*_args: Any, **_kwargs: Any) -> tuple[np.ndarray, bytes]:
        nonlocal encode_calls
        encode_calls += 1
        return np.ones((4, 4), dtype=np.int64), b"NPZ"

    legacy_mock = create_autospec(OpenVoiceMixerTTSEngine, instance=True)

    def _bridge_synth(
        text: str,
        *,
        speed: float = 1.0,
        cancel_check: Any = None,
        progress_event_callback: Any = None,
        **_kw: Any,
    ) -> SynthesizedAudio:
        assert speed == 1.0
        assert callable(cancel_check)
        assert progress_event_callback is not None
        progress_event_callback(
            TTSProgressEvent(stage="reference", message="OV2 bridge ref", backend="cpu")
        )
        return SynthesizedAudio(
            samples=np.full(2400, 0.08, dtype=np.float32),
            sample_rate=24000,
            duration_sec=0.1,
            voice_id=pack.id,
            text=text,
            engine_name="openvoice-v2-melo",
        )

    legacy_mock.synthesize.side_effect = _bridge_synth
    eng._legacy_fallback = legacy_mock

    with (
        patch.object(
            eng,
            "_ensure_meta_and_encoder_fp",
            return_value=(tmp_path, eng._codec_meta, eng._encoder_fp),
        ),
        patch.object(eng, "_encode_wav_to_codes", side_effect=_fake_encode),
    ):
        codes1, hit1 = eng._resolve_prompt_codes(
            voice_profile=pack,
            voice_id=pack.id,
            cancel_check=lambda: False,
            on_progress=events.append,
        )
        codes2, hit2 = eng._resolve_prompt_codes(
            voice_profile=pack,
            voice_id=pack.id,
            cancel_check=lambda: False,
            on_progress=events.append,
        )
    assert hit1 is False and hit2 is True
    assert encode_calls == 1
    assert np.array_equal(codes1, codes2)
    assert len(events) == 1
    assert events[0].stage == "reference"

    # Empty OV2 audio must raise instead of encoding/caching silence.
    eng.clear_prompt_cache()
    legacy_mock.synthesize.side_effect = lambda text, **_kw: SynthesizedAudio(
        samples=np.zeros(0, dtype=np.float32),
        sample_rate=24000,
        duration_sec=0.0,
        text=text,
        engine_name="openvoice-v2-melo",
        synthesis_mode_detail="empty ref",
    )
    with (
        patch.object(
            eng,
            "_ensure_meta_and_encoder_fp",
            return_value=(tmp_path, eng._codec_meta, eng._encoder_fp),
        ),
        patch.object(eng, "_encode_wav_to_codes", side_effect=_fake_encode),
        pytest.raises(RuntimeError, match="空音频"),
    ):
        eng._resolve_prompt_codes(voice_profile=pack, voice_id=pack.id)
    assert encode_calls == 1
    assert len(eng._mem_codes) == 0


def test_r1_moss_ready_stream_on_progress_emits_valid_event(tmp_path: Path) -> None:
    """Catch the latent coerce_progress_event(stage=..., detail=...) TypeError."""
    eng = MossNanoTTSEngine(runtime_dir=tmp_path, language="ZH", device="cpu")
    eng.actual_backend = "cpu"
    eng.actual_device = "cpu"
    eng.actual_device_name = "CPU"
    events: list[TTSProgressEvent] = []

    with (
        patch.object(eng, "is_ready", return_value=True),
        patch.object(eng, "_ensure_live_sessions", return_value=None),
        patch.object(
            eng,
            "_resolve_prompt_codes",
            side_effect=InterruptedError("stop after progress"),
        ),
        pytest.raises(InterruptedError),
    ):
        list(eng.synthesize_stream("测试进度事件", on_progress=events.append))

    assert len(events) == 1
    assert isinstance(events[0], TTSProgressEvent)
    assert events[0].stage == "synthesis"
    assert "MOSS-TTS-Nano" in events[0].message
