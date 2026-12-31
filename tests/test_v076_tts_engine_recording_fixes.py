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
    from openvts_live.tts import reference_import as ref_mod

    _install_fake_av(monkeypatch)
    m4a = tmp_path / "梅梁西路138号3楼.m4a"
    m4a.write_bytes(b"fake-m4a-legacy")
    cache_dir = tmp_path / "ref_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_cache = ref_mod.cache_output_path(m4a, cache_dir)
    # Seed a corrupt/raw legacy file at the cache path; it must be rejected and replaced.
    expected_cache.write_bytes(m4a.read_bytes())
    assert ref_mod.find_cached_output(m4a, cache_dir) is None

    denoise_calls = 0

    def _passthrough_denoise(samples: np.ndarray, sample_rate: int, **_kw: Any) -> np.ndarray:
        nonlocal denoise_calls
        denoise_calls += 1
        del sample_rate
        return samples

    outputs = ref_mod.process_reference_track([m4a], cache_dir, denoiser=_passthrough_denoise)
    assert len(outputs) == 1
    assert outputs[0] == expected_cache
    assert outputs[0].suffix.lower() == ".wav"
    assert ref_mod.is_valid_cached_wav(outputs[0]) is True
    with wave.open(str(outputs[0]), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 0
    assert denoise_calls == 1

    # Second run reuses the freshly transcoded WAV without re-running denoise.
    outputs2 = ref_mod.process_reference_track([m4a], cache_dir, denoiser=_passthrough_denoise)
    assert outputs2 == outputs
    assert denoise_calls == 1


def test_file_reference_cache_hit_uses_voicelab_16_char_checksum(tmp_path: Path) -> None:
    from openvts_live.tts import reference_import as ref_mod

    # 0.7.8: retired OpenVoiceMixerTTSEngine no longer exposes _file_reference_is_cached.
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    assert not hasattr(engine, "_file_reference_is_cached")

    # Active reference_import keys cache by full SHA-256 + CACHE_FORMAT_VERSION and validates WAV.
    m4a = tmp_path / "track2.m4a"
    m4a.write_bytes(b"m4a-bytes")
    cache_dir = tmp_path / "ref_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_hash = ref_mod.file_sha256(m4a)

    # Truncated 16-char filename is NOT a hit in reference_import.
    _write_wav(cache_dir / f"{source_hash[:16]}_{ref_mod.CACHE_FORMAT_VERSION}.wav")
    assert ref_mod.find_cached_output(m4a, cache_dir) is None

    # Exact content-hash + version path with valid 24kHz mono PCM WAV IS a hit.
    exact_wav = ref_mod.cache_output_path(m4a, cache_dir)
    _write_wav(exact_wav)
    assert ref_mod.find_cached_output(m4a, cache_dir) == exact_wav

    # Corrupt/raw M4A bytes at the cache path are never reported as a cached usable reference.
    exact_wav.write_bytes(b"raw-m4a-not-wav")
    assert ref_mod.find_cached_output(m4a, cache_dir) is None


def test_standard_cached_reference_emits_cache_hit_and_reuses_wav(
    tmp_path: Path,
) -> None:
    from openvts_live.tts import reference_import as ref_mod

    # Retired OpenVoiceMixerTTSEngine always returns unavailable fallback.
    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    legacy_res = legacy.synthesize("试听")
    assert legacy_res.engine_name == ENGINE_NAME_FALLBACK
    assert "已移除" in legacy_res.synthesis_mode_detail

    # Active reference_import emits stage="cache" and reuses valid cached 24kHz WAV without re-decoding.
    m4a = tmp_path / "track2.m4a"
    m4a.write_bytes(b"m4a-content")
    cache_dir = tmp_path / "ref_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_wav = ref_mod.cache_output_path(m4a, cache_dir)
    _write_wav(cached_wav, duration=0.15)
    original_bytes = cached_wav.read_bytes()

    progress_events: list[tuple[str, str]] = []

    def _must_not_denoise(*_a: Any, **_k: Any) -> np.ndarray:
        raise AssertionError("Cached WAV must be reused without invoking denoiser")

    outputs = ref_mod.process_reference_track(
        [m4a],
        cache_dir,
        progress=lambda stage, _frac, detail: progress_events.append((stage, detail)),
        denoiser=_must_not_denoise,
    )
    assert outputs == [cached_wav]
    assert cached_wav.read_bytes() == original_bytes
    assert any(stage == "cache" and "复用已有降噪缓存" in detail for stage, detail in progress_events)


def test_standard_synthesis_empty_exception_detail_is_not_truncated(
    tmp_path: Path,
) -> None:
    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    # Retired OpenVoiceMixerTTSEngine reports an explicit removal notice (never empty).
    ref_wav = _write_wav(tmp_path / "ref.wav")
    legacy = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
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
    legacy_res = legacy.synthesize("试听", voice_profile=pack)
    assert legacy_res.engine_name == ENGINE_NAME_FALLBACK
    assert "旧版 OpenVoice V2 + MeloTTS 引擎已移除" in legacy_res.synthesis_mode_detail

    # Active GPT-SoVITS engine surfaces non-empty worker error details without truncating.
    from collections import deque

    from openvts_live.storage.voice_vectors import serialize_gpt_sovits_ge_npz

    class _ErrorWorker:
        def __init__(self) -> None:
            self.ready: dict[str, Any] = {
                "type": "ready",
                "actual_backend": "cpu",
                "actual_device": "cpu",
                "actual_device_name": "CPU",
                "used_cpu_fallback": False,
                "fallback_reason": "",
                "module_placement": {},
                "weight_digests": {
                    "v2Pro/s2Gv2ProPlus.pth": "a" * 64,
                    "sv/pretrained_eres2netv2w24s4ep4.ckpt": "b" * 64,
                },
            }
            self._queue: deque[tuple[dict[str, Any], bytes]] = deque()

        def is_alive(self) -> bool:
            return True

        def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
            del payload
            cmd = str(header.get("cmd") or "")
            req_id = str(header.get("req_id") or "")
            if cmd == "extract_ge":
                vec = np.linspace(0.1, 1.0, 1024, dtype=np.float32).reshape(1, 1024, 1)
                npz = serialize_gpt_sovits_ge_npz(
                    vec,
                    recipe_digest=str(header["recipe_digest"]),
                    s2g_sha256="a" * 64,
                    sv_sha256="b" * 64,
                )
                self._queue.append(({"type": "ge_result", "req_id": req_id}, npz))
            elif cmd == "synthesize_stream":
                self._queue.append(
                    (
                        {
                            "type": "error",
                            "req_id": req_id,
                            "error": "NoBackendError: audio backend unavailable",
                        },
                        b"",
                    )
                )

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            if not self._queue:
                return None
            return self._queue.popleft()

        def send_cancel(self, _req_id: str) -> None:
            return None

        def close(self) -> None:
            return None

    eng = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: _ErrorWorker(),
    )
    with pytest.raises(RuntimeError) as exc_info:
        eng.synthesize("试听", voice_profile=pack)
    detail = str(exc_info.value)
    assert detail.startswith("GPT-SoVITS 流式合成失败：")
    assert "NoBackendError" in detail
    eng.close()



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

