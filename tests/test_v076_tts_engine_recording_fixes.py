"""Isolated regressions for v0.7.6 recording issues and preview engine fixes."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from openvts_live.models.assets import (
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.tts import playback as playback_mod
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.progress import TTSProgressEvent
from openvts_live.tts.qwen_tts_engine import QwenTTSEngine
from openvts_live.tts.qwen_tts_worker import _reference_audio
from openvts_live.tts.voicemixer_engine import (
    ENGINE_NAME_OPENVOICE_MELO,
    OpenVoiceMixerTTSEngine,
)


def _write_wav(
    path: Path,
    *,
    sr: int = 24000,
    duration: float = 0.2,
    freq: float = 220.0,
    amplitude: float = 0.25,
) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    samples = (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm16 = (samples * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _FakeMixEntry:
    def __init__(self, speaker: str, weight: float = 1.0) -> None:
        self.speaker = speaker
        self.weight = weight


class _DirStorage:
    """Minimal voicelab.storage-compatible recording store."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.added: list[dict[str, Any]] = []

    def speaker_dir(self, speaker: str, create: bool = False) -> Path:
        path = self.root / speaker
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def list_recordings(self, speaker: str) -> list[Path]:
        directory = self.speaker_dir(speaker)
        if not directory.is_dir():
            return []
        return sorted(
            p
            for p in directory.iterdir()
            if p.is_file()
            and p.suffix.lower()
            in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}
        )

    def add_recording(
        self,
        speaker: str,
        source_path: Path,
        original_filename: str | None = None,
        source: str = "upload",
        move: bool = False,
    ) -> Path:
        import shutil

        directory = self.speaker_dir(speaker, create=True)
        name = original_filename or source_path.name
        dest = directory / name
        counter = 1
        while dest.exists():
            dest = directory / f"{Path(name).stem}-{counter}{Path(name).suffix}"
            counter += 1
        if move:
            shutil.move(str(source_path), dest)
        else:
            shutil.copyfile(source_path, dest)
        self.added.append(
            {
                "speaker": speaker,
                "dest": dest,
                "original_filename": original_filename,
                "source": source,
                "move": move,
            }
        )
        return dest

    def remove_recording(self, speaker: str, filename: str) -> None:
        target = self.speaker_dir(speaker) / filename
        target.unlink(missing_ok=True)
        target.with_suffix(target.suffix + ".json").unlink(missing_ok=True)


class _FakeAvFrame:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def to_ndarray(self) -> np.ndarray:
        return self._arr


def _install_fake_av(
    monkeypatch: pytest.MonkeyPatch,
    *,
    single_frame_resample: bool = False,
) -> None:
    class _FakeResampler:
        def __init__(self, format: str, layout: str, rate: int) -> None:
            self.format = format
            self.layout = layout
            self.rate = rate

        def resample(self, frame: Any) -> Any:
            if frame is None:
                return None if single_frame_resample else []
            return frame if single_frame_resample else [frame]

    class _FakeContainer:
        def __init__(self) -> None:
            self.streams = [SimpleNamespace(type="audio")]

        def decode(self, _stream: Any) -> list[_FakeAvFrame]:
            if single_frame_resample:
                arr = (np.sin(np.linspace(0, 20, 2400)) * 0.2).astype(np.float32)
            else:
                pcm = (np.sin(np.linspace(0, 20, 4800)) * 12000).astype("<i2")
                arr = pcm.reshape(1, -1)
            return [_FakeAvFrame(arr)]

        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    fake_av = types.ModuleType("av")

    class _AudioResampler:
        def __new__(cls, **kwargs: Any) -> _FakeResampler:
            return _FakeResampler(**kwargs)

        def __init__(self, **kwargs: Any) -> None:  # pragma: no cover - __new__ handles it
            del kwargs

    fake_av.open = lambda _path: _FakeContainer()  # type: ignore[attr-defined]
    fake_av.AudioResampler = _AudioResampler  # type: ignore[attr-defined]
    fake_av.audio = SimpleNamespace(  # type: ignore[attr-defined]
        resampler=SimpleNamespace(AudioResampler=_AudioResampler)
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)


def test_legacy_raw_m4a_cache_is_replaced_with_transcoded_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_av(monkeypatch)
    m4a = tmp_path / "梅梁西路138号3楼.m4a"
    m4a.write_bytes(b"fake-m4a-legacy")
    checksum = _sha256(m4a)
    speaker_id = f"f_{checksum[:12]}"
    storage = _DirStorage(tmp_path / "voices")
    legacy_dir = storage.speaker_dir(speaker_id, create=True)
    legacy_raw = legacy_dir / "legacy.m4a"
    legacy_raw.write_bytes(m4a.read_bytes())

    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    resolved = engine._register_file_recording(storage, m4a)

    assert resolved == speaker_id
    assert legacy_raw.exists() is False
    recordings = storage.list_recordings(speaker_id)
    assert len(recordings) == 1
    assert recordings[0].suffix.lower() == ".wav"
    assert engine._is_valid_transcoded_wav(recordings[0]) is True
    with wave.open(str(recordings[0]), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 0
    assert len(storage.added) == 1
    assert storage.added[0]["move"] is True

    # Second registration reuses the freshly transcoded WAV without re-adding.
    assert engine._register_file_recording(storage, m4a) == speaker_id
    assert len(storage.added) == 1


def test_file_reference_cache_hit_uses_voicelab_16_char_checksum(tmp_path: Path) -> None:
    m4a = tmp_path / "track2.m4a"
    m4a.write_bytes(b"m4a-bytes")
    source_checksum = _sha256(m4a)
    speaker_id = f"f_{source_checksum[:12]}"
    storage = _DirStorage(tmp_path / "voices")
    wav = _write_wav(storage.speaker_dir(speaker_id, create=True) / "recording.wav")
    stored_checksum = _sha256(wav)
    embedding_dir = tmp_path / "embeddings"
    (embedding_dir / speaker_id).mkdir(parents=True)

    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    engine._voicelab_config = SimpleNamespace(EMBEDDING_CACHE_DIR=embedding_dir)

    # Source-file checksum is not the embedding cache key for transcoded M4A.
    (embedding_dir / speaker_id / f"{source_checksum[:16]}.pt").write_bytes(b"pt")
    assert engine._file_reference_is_cached(storage, m4a) is False

    # voicelab keys embeddings by the first 16 chars of the stored WAV checksum.
    (embedding_dir / speaker_id / f"{source_checksum[:16]}.pt").unlink()
    (embedding_dir / speaker_id / f"{stored_checksum[:16]}.pt").write_bytes(b"pt")
    assert engine._file_reference_is_cached(storage, m4a) is True

    # A full 64-char cache name is not a voicelab cache hit.
    (embedding_dir / speaker_id / f"{stored_checksum[:16]}.pt").unlink()
    (embedding_dir / speaker_id / f"{stored_checksum}.pt").write_bytes(b"pt")
    assert engine._file_reference_is_cached(storage, m4a) is False

    # Stale raw M4A cache is never reported as a cached usable reference.
    (embedding_dir / speaker_id / f"{stored_checksum[:16]}.pt").write_bytes(b"pt")
    wav.unlink()
    (storage.speaker_dir(speaker_id) / "legacy.m4a").write_bytes(b"raw")
    assert engine._file_reference_is_cached(storage, m4a) is False


def test_standard_cached_reference_emits_cache_hit_and_reuses_wav(
    tmp_path: Path,
) -> None:
    m4a = tmp_path / "track2.m4a"
    m4a.write_bytes(b"m4a-content")
    speaker_id = f"f_{_sha256(m4a)[:12]}"
    storage = _DirStorage(tmp_path / "voices")
    cached_wav = _write_wav(storage.speaker_dir(speaker_id, create=True) / "cached.wav")
    stored_checksum = _sha256(cached_wav)
    embedding_dir = tmp_path / "embeddings"
    (embedding_dir / speaker_id).mkdir(parents=True)
    (embedding_dir / speaker_id / f"{stored_checksum[:16]}.pt").write_bytes(b"pt")

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    synth_calls: list[dict[str, Any]] = []

    class _Backend:
        def synthesize(
            self,
            text: str,
            mix: list[Any],
            *,
            language: str = "ZH",
            speed: float = 1.0,
            tau: float = 0.3,
            base_speaker_key: str | None = None,
            backend: str | None = None,
            postprocess: dict[str, bool] | None = None,
        ) -> Any:
            del language, tau, base_speaker_key, backend, postprocess
            synth_calls.append(
                {
                    "text": text,
                    "mix": [(m.speaker, m.weight) for m in mix],
                    "speed": speed,
                }
            )
            out_wav = output_dir / f"out_{len(synth_calls)}.wav"
            _write_wav(out_wav, duration=0.15)
            return SimpleNamespace(item=SimpleNamespace(audio_path=out_wav), cached=False)

    engine = OpenVoiceMixerTTSEngine(
        backend_engine=_Backend(),
        storage_mod=storage,
        embeddings_mod=SimpleNamespace(MixEntry=_FakeMixEntry),
    )
    engine._voicelab_config = SimpleNamespace(EMBEDDING_CACHE_DIR=embedding_dir)
    pack = VoicePack(
        id="vp_cache",
        name="缓存测试",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(m4a)],
                weight=1.0,
            )
        ],
    )
    events: list[TTSProgressEvent] = []
    result = engine.synthesize(
        "试听",
        voice_profile=pack,
        progress_event_callback=events.append,
    )

    assert result.engine_name == ENGINE_NAME_OPENVOICE_MELO
    assert synth_calls and synth_calls[-1]["mix"] == [(speaker_id, 1.0)]
    assert storage.added == []
    assert cached_wav.is_file()
    ref_events = [ev for ev in events if ev.stage == "reference"]
    assert ref_events and ref_events[-1].cache_hit is True
    assert "复用已缓存" in ref_events[-1].message


def test_standard_synthesis_empty_exception_detail_is_not_truncated(
    tmp_path: Path,
) -> None:
    class NoBackendError(Exception):
        pass

    class _RaisingBackend:
        def synthesize(self, *_args: Any, **_kwargs: Any) -> Any:
            raise NoBackendError()

    ref_wav = _write_wav(tmp_path / "ref.wav")
    storage = _DirStorage(tmp_path / "voices")
    engine = OpenVoiceMixerTTSEngine(
        backend_engine=_RaisingBackend(),
        storage_mod=storage,
        embeddings_mod=SimpleNamespace(MixEntry=_FakeMixEntry),
    )
    pack = VoicePack(
        id="vp_bare",
        name="错误信息",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_wav)],
                weight=1.0,
            )
        ],
    )
    result = engine.synthesize("试听", voice_profile=pack)

    assert result.engine_name == ENGINE_NAME_FALLBACK
    detail = result.synthesis_mode_detail
    assert detail.startswith("语音引擎合成失败：")
    assert detail != "语音引擎合成失败："
    assert "NoBackendError" in detail
    assert "解码" in detail


def test_qwen_reference_audio_accepts_single_frame_resampler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_av(monkeypatch, single_frame_resample=True)
    m4a = tmp_path / "clip.m4a"
    m4a.write_bytes(b"fake")
    samples, sr = _reference_audio(m4a)
    assert sr == 24000
    assert isinstance(samples, np.ndarray)
    assert samples.size == 2400
    assert samples.dtype == np.float32
    assert float(np.max(np.abs(samples))) > 0.05


def test_qwen_reference_audio_decode_failure_has_actionable_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenAv:
        @staticmethod
        def open(_path: str) -> Any:
            raise RuntimeError()

    fake_av = types.ModuleType("av")
    fake_av.open = _BrokenAv.open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", fake_av)
    m4a = tmp_path / "broken.m4a"
    m4a.write_bytes(b"bad")
    with pytest.raises(ValueError, match="无法解码参考音频文件") as exc_info:
        _reference_audio(m4a)
    assert "RuntimeError" in str(exc_info.value)


def test_qwen_warm_preview_reuses_model_without_loading_message(tmp_path: Path) -> None:
    class _WarmClient:
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        def request(
            self,
            payload: dict[str, Any],
            *,
            cancel_check: Any = None,
            progress_event_callback: Any = None,
        ) -> dict[str, Any]:
            del cancel_check
            self.calls += 1
            if callable(progress_event_callback):
                progress_event_callback(
                    TTSProgressEvent(
                        stage="device",
                        message="正在检查超高档推理设备…",
                        backend="cuda",
                        device="cuda:0",
                        requested_device="gpu",
                    )
                )
                progress_event_callback(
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
                progress_event_callback(
                    TTSProgressEvent(
                        stage="synthesis",
                        message="正在合成试听音频…",
                        backend="cuda",
                        device="cuda:0",
                        requested_device="gpu",
                    )
                )
            out_path = Path(str(payload["output_path"]))
            _write_wav(out_path, duration=0.1)
            return {
                "ok": True,
                "wav_path": str(out_path),
                "sample_rate": 24000,
                "model_mode": payload.get("mode", "custom_voice"),
                "speaker": "Vivian",
                "clone_mode": "",
                "cache_hit": False,
                "custom_model_loaded": True,
                "base_model_loaded": False,
                "backend": "cuda",
                "device": "cuda:0",
                "requested_device": "gpu",
                "device_warning": "",
                "device_name": "Fake GPU",
            }

        def close(self) -> None:
            self.closed = True

    client = _WarmClient()
    engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=client,
    )
    events: list[TTSProgressEvent] = []
    messages: list[str] = []
    try:
        result = engine.synthesize(
            "试听",
            progress_callback=messages.append,
            progress_event_callback=events.append,
        )
    finally:
        engine.close()

    assert result.engine_name == "qwen3-tts-1.7b"
    assert client.calls == 1
    assert any(ev.stage == "model_reuse" and ev.cache_hit is True for ev in events)
    assert not any("正在加载本地超高档模型并合成声音" in ev.message for ev in events)
    assert not any("正在加载本地超高档模型并合成声音" in msg for msg in messages)


def test_qwen_synthesis_empty_exception_detail_is_not_truncated(tmp_path: Path) -> None:
    class NoBackendError(Exception):
        pass

    class _RaisingClient:
        def __init__(self) -> None:
            self.closed = False

        def request(self, payload: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
            del payload
            raise NoBackendError()

        def close(self) -> None:
            self.closed = True

    client = _RaisingClient()
    engine = QwenTTSEngine(
        runtime_dir=tmp_path / "rt",
        device="gpu",
        worker_client=client,
    )
    try:
        result = engine.synthesize("试听")
    finally:
        engine.close()

    assert result.engine_name == ENGINE_NAME_FALLBACK
    detail = result.synthesis_mode_detail
    assert detail.startswith("Qwen3-TTS 合成失败：")
    assert detail != "Qwen3-TTS 合成失败："
    assert "NoBackendError" in detail


class _FakeOutputStream:
    def __init__(self, *, write_delay: float = 0.0) -> None:
        self.calls: list[str] = []
        self.written_frames = 0
        self._write_delay = write_delay

    def start(self) -> None:
        self.calls.append("start")

    def write(self, data: Any) -> None:
        if self._write_delay:
            time.sleep(self._write_delay)
        self.written_frames += int(data.shape[0])
        self.calls.append("write")

    def stop(self) -> None:
        self.calls.append("stop")

    def abort(self) -> None:
        self.calls.append("abort")

    def close(self) -> None:
        self.calls.append("close")


@pytest.mark.asyncio
async def test_audio_player_natural_completion_drains_stream_before_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _FakeOutputStream()
    monkeypatch.setattr(playback_mod, "_sd", object())
    player = AudioPlayer(headless=False)
    monkeypatch.setattr(player, "_open_stream", lambda *_a, **_k: stream)
    samples = np.full(2400, 0.1, dtype=np.float32)

    completed = await player.play(samples, 24000, realtime=True)

    assert completed is True
    assert stream.written_frames == samples.size
    assert stream.calls[-2:] == ["stop", "close"]
    assert "abort" not in stream.calls


@pytest.mark.asyncio
async def test_audio_player_interrupted_playback_aborts_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _FakeOutputStream(write_delay=0.01)
    monkeypatch.setattr(playback_mod, "_sd", object())
    player = AudioPlayer(headless=False)
    monkeypatch.setattr(player, "_open_stream", lambda *_a, **_k: stream)
    samples = np.full(24000, 0.1, dtype=np.float32)

    task = asyncio.create_task(player.play(samples, 24000, realtime=True))
    await asyncio.sleep(0.03)
    await player.stop(fade_ms=0)
    completed = await task

    assert completed is False
    assert "abort" in stream.calls
    assert "stop" not in stream.calls
    assert stream.calls[-1] == "close"

