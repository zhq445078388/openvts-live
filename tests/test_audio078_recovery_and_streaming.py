"""Regression tests for MP3 bad-frame recovery, Qwen token cap, hard-cap chunking,
bounded preview/live segmentation, and hang/cancel/timeout recovery.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from openvts_live.models.assets import (
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage import audio_decoder as audio_decoder_mod
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_assets import is_valid_effective_wav
from openvts_live.tts import reference_import as ref_mod
from openvts_live.tts.engine import ENGINE_NAME_FALLBACK, SynthesizedAudio
from openvts_live.tts.indextts25_engine import ENGINE_NAME_INDEXTTS25, Indextts25TTSEngine
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.progress import TTSProgressEvent
from openvts_live.tts.rich_text import parse_rich_text, split_rich_text_chunks
from openvts_live.tts.segmenter import SentenceSegmenter
from openvts_live.tts.service import TTSService
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine
from openvts_live.ui.widgets import voice_picker as vp_mod

try:
    import av as _av  # type: ignore[import-not-found]
except ImportError:
    _av = None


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
    return bool(predicate())


def _synth_mp3_bytes(
    *, duration_sec: float = 1.6, freq: float = 440.0, amplitude: float = 0.3
) -> bytes:
    assert _av is not None
    sr = 24000
    n_samples = int(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    pcm = (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    with _av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=sr)
        frame_size = 1152
        for start in range(0, n_samples, frame_size):
            chunk = pcm[start : start + frame_size]
            if chunk.size == 0:
                continue
            frame = _av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = sr
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return buf.getvalue()


def _inject_bad_mp3_bytes(mp3_bytes: bytes, *, garbage_len: int = 220) -> bytes:
    cut = len(mp3_bytes) // 2
    bad_frame = b"\xff\xfb\x90\x00" + (b"\xaa\x55\x13\x37" * ((garbage_len // 4) + 1))[:garbage_len]
    return mp3_bytes[:cut] + bad_frame + mp3_bytes[cut:]


def _make_wav(path: Path, *, sample_rate: int = 24000, duration: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    samples = (0.25 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
    pcm16 = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Real PyAV packet-tolerant MP3 recovery & corruption guards
# ---------------------------------------------------------------------------


@pytest.mark.skipif(_av is None, reason="PyAV is not installed in this interpreter")
def test_pyav_recovers_damaged_mp3_and_reuses_cache_with_warning(tmp_path: Path) -> None:
    clean_mp3 = _synth_mp3_bytes(duration_sec=1.8)
    damaged_mp3 = _inject_bad_mp3_bytes(clean_mp3)
    src = tmp_path / "damaged.mp3"
    src.write_bytes(damaged_mp3)
    orig_sha = hashlib.sha256(damaged_mp3).hexdigest()

    # A. OpenVoiceMixerTTSEngine transcoding path
    dest_wav = tmp_path / "recovered_vm.wav"
    out_wav, report = OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(
        src, dest_wav, target_sr=24000
    )
    assert out_wav == dest_wav
    assert is_valid_effective_wav(dest_wav)
    assert report["skipped_bad_packets"] >= 1
    assert "跳过" in report["warning"]
    assert "24kHz 单声道 WAV" in report["warning"]
    assert "不完整" in report["warning"]
    assert hashlib.sha256(src.read_bytes()).hexdigest() == orig_sha

    # C. reference_import with denoise + cache sidecar warning persistence
    denoise_calls = 0

    def _passthrough_denoiser(samples: np.ndarray, _sr: int, **_kw: Any) -> np.ndarray:
        nonlocal denoise_calls
        denoise_calls += 1
        return samples

    import_cache = tmp_path / "denoise_cache"
    outs1, warns1 = ref_mod.process_reference_track_with_report(
        [src], import_cache, denoiser=_passthrough_denoiser
    )
    assert len(outs1) == 1 and is_valid_effective_wav(outs1[0])
    assert denoise_calls == 1
    assert warns1 and "跳过" in warns1[0]

    outs2, warns2 = ref_mod.process_reference_track_with_report(
        [src], import_cache, denoiser=_passthrough_denoiser
    )
    assert outs2 == outs1
    assert denoise_calls == 1  # No duplicate transcode/denoise
    assert warns2 and "跳过" in warns2[0]


@pytest.mark.skipif(_av is None, reason="PyAV is not installed in this interpreter")
def test_pyav_rejects_corrupt_silent_and_recovers_pseudo_wav_and_clean_mp3(tmp_path: Path) -> None:
    # Completely corrupt bytes -> hard reject, no blank output
    garbage = tmp_path / "garbage.mp3"
    garbage.write_bytes(b"definitely not an audio file " * 80)
    dest_garbage = tmp_path / "out_garbage.wav"
    with pytest.raises(audio_decoder_mod.AudioFileDecodeError):
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(garbage, dest_garbage)
    assert not dest_garbage.exists()

    # All-silent MP3 -> hard reject as silent/no audio
    silent = tmp_path / "silent.mp3"
    silent.write_bytes(_synth_mp3_bytes(duration_sec=0.8, amplitude=0.0))
    dest_silent = tmp_path / "out_silent.wav"
    with pytest.raises(audio_decoder_mod.AudioFileDecodeError) as exc_info:
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(silent, dest_silent)
    assert exc_info.value.code == "no_audio"
    assert not dest_silent.exists()

    # Clean MP3 -> succeeds with zero skipped bad packets and no false bad-frame warning
    clean = tmp_path / "clean.mp3"
    clean.write_bytes(_synth_mp3_bytes(duration_sec=0.8))
    dest_clean = tmp_path / "out_clean.wav"
    _, report_clean = OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(clean, dest_clean)
    assert is_valid_effective_wav(dest_clean)
    assert report_clean["skipped_bad_packets"] == 0
    assert report_clean["warning"] == ""


def test_truncated_wav_header_is_rejected_by_all_validators(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "ok.wav", duration=0.5)
    assert is_valid_effective_wav(wav_path)
    assert ref_mod.is_valid_cached_wav(wav_path)
    assert OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(wav_path)

    trunc = tmp_path / "trunc.wav"
    trunc.write_bytes(wav_path.read_bytes()[:100])
    assert not is_valid_effective_wav(trunc)
    assert not ref_mod.is_valid_cached_wav(trunc)
    assert not OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(trunc)


def test_missing_decoder_vs_corrupt_file_are_distinguished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "bad.mp3"
    src.write_bytes(b"corrupt")
    dest = tmp_path / "out.wav"

    def _raise_missing(*_a: Any, **_kw: Any) -> Any:
        raise ImportError("No module named 'av'")

    monkeypatch.setattr(OpenVoiceMixerTTSEngine, "_decode_pyav_audio_to_samples", _raise_missing)
    monkeypatch.setattr(
        audio_decoder_mod,
        "probe_audio_decoder",
        lambda *_a, **_kw: audio_decoder_mod.AudioDecoderStatus(
            ready=False, error="No module named 'av'"
        ),
    )
    with pytest.raises(audio_decoder_mod.AudioDecoderUnavailableError):
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(src, dest)

    monkeypatch.setattr(
        audio_decoder_mod,
        "probe_audio_decoder",
        lambda *_a, **_kw: audio_decoder_mod.AudioDecoderStatus(ready=True, version="18.1.1"),
    )
    with pytest.raises(audio_decoder_mod.AudioFileDecodeError):
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav_with_report(src, dest)


# ---------------------------------------------------------------------------
# 2. User-visible warnings (VoiceMixerDialog UI + Qwen/VoiceMixer engines)
# ---------------------------------------------------------------------------


def test_voicemixer_dialog_shows_recovery_warning_and_clears_on_denoise_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app()
    vp_mod.drain_active_import_threads(1000)
    repo = AssetRepository(base_dir=tmp_path / "data")
    src = tmp_path / "partial.mp3"
    src.write_bytes(b"fake mp3")
    warning_text = (
        "参考音频（partial.mp3）存在损坏帧，已自动跳过 2 个损坏数据包并转换为 24kHz 单声道 WAV"
    )

    def _fake_process(
        _paths: Any,
        cache_dir: Any,
        warnings_out: list[str] | None = None,
        **_kw: Any,
    ) -> list[Path]:
        wav = _make_wav(Path(cache_dir) / "repaired.wav")
        if warnings_out is not None:
            warnings_out.append(warning_text)
        return [wav]

    monkeypatch.setattr(vp_mod.reference_import_mod, "process_reference_track", _fake_process)
    mixer = vp_mod.VoiceMixerDialog(repo, data_dir=repo.base_dir)
    try:
        track = mixer._tracks[0]
        track.source_type = VoiceTrackSourceType.FILES
        track.file_paths = [str(src)]
        track.denoise = True
        mixer._rebuild_track_rows()
        mixer._start_track_import(track.uid)
        assert _pump(app, lambda: track.import_state == "ready", 3.0)
        widgets = mixer._track_import_widgets[0]
        assert "⚠" in widgets.status_label.text()
        assert "跳过 2 个损坏数据包" in widgets.status_label.text()
        assert warning_text in widgets.status_label.toolTip()

        mixer._on_track_denoise_toggled(track.uid, False)
        app.processEvents()
        assert track.import_warning == ""
    finally:
        mixer.close()
        app.processEvents()



def test_voicemixer_transcode_helper_records_warning_and_stub_stays_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.tts.voicemixer_engine import _LAST_TRANSCODE_REPORT

    src = tmp_path / "damaged.mp3"
    src.write_bytes(b"fake damaged mp3 bytes")
    dest = tmp_path / "recovered.wav"
    calls = 0

    def _fake_transcode(
        _src: Path, out_wav: Path, target_sr: int = 24000
    ) -> tuple[Path, dict[str, Any]]:
        nonlocal calls
        calls += 1
        _make_wav(out_wav, sample_rate=target_sr, duration=0.3)
        return out_wav, {
            "converted_to_wav": True,
            "skipped_bad_packets": 2,
            "recovered_duration_sec": 0.3,
            "warning": "已跳过 2 个损坏数据包并自动转换为 24kHz 单声道 WAV",
        }

    monkeypatch.setattr(
        OpenVoiceMixerTTSEngine,
        "_transcode_audio_to_wav_with_report",
        staticmethod(_fake_transcode),
    )
    out_path = OpenVoiceMixerTTSEngine._transcode_audio_to_wav(src, dest, target_sr=24000)
    assert calls == 1
    assert out_path == dest
    assert OpenVoiceMixerTTSEngine._is_valid_transcoded_wav(dest)
    last_dest, last_report = _LAST_TRANSCODE_REPORT.value
    assert last_dest == str(dest)
    assert "跳过 2 个损坏数据包" in last_report["warning"]

    # 0.7.8: retired OpenVoiceMixerTTSEngine stub never loads vendor storage or claims ready.
    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path / "rt")
    assert engine.is_real_model_ready() is False
    assert engine.runtime_status()["removed"] is True



# ---------------------------------------------------------------------------
# 5. Unpunctuated hard-cap chunking & rich text integrity
# ---------------------------------------------------------------------------


def test_segmenter_and_rich_text_hard_cap_split_without_breaking_tags() -> None:
    unpunct_zh = (
        "这是一段没有任何标点符号的超级长句子用来测试硬上限切分是否正常工作确保不会拖垮首播延迟"
        * 2
    )
    seg = SentenceSegmenter(
        soft_cap_chars=40, first_sentence_soft_cap_chars=12, hard_cap_chars=60
    )
    out = seg.feed(unpunct_zh) + seg.flush()
    assert len(out) >= 2
    assert "".join(out) == unpunct_zh

    # Rich text span stays intact and is re-opened across hard-cap split
    tagged = f"<情绪=开心>{'快乐测试文本没有任何标点' * 8}</>"
    seg2 = SentenceSegmenter(soft_cap_chars=40, hard_cap_chars=50)
    out2 = seg2.feed(tagged) + seg2.flush()
    assert len(out2) >= 2
    for piece in out2:
        assert "<情绪=开心>" in piece
        parsed = parse_rich_text(piece)
        assert any(s.kind == "text" for s in parsed)

    # Event tag (<emotion=happy>) is also never split mid-tag
    tagged_ev = f"<emotion=happy>{'快乐测试文本没有任何标点' * 8}"
    seg3 = SentenceSegmenter(soft_cap_chars=40, hard_cap_chars=50)
    out3 = seg3.feed(tagged_ev) + seg3.flush()
    assert len(out3) >= 2
    assert "<emotion=happy>" in out3[0]
    assert all("<" not in p[1:] or ">" in p[p.index("<") :] for p in out3)

    # split_rich_text_chunks hard-caps unpunctuated text & preserves ASCII word boundaries
    chunks = split_rich_text_chunks(unpunct_zh, hard_cap_chars=60)
    assert len(chunks) >= 2
    rebuilt = "".join(s.text for ch in chunks for s in ch if s.kind == "text")
    assert rebuilt == unpunct_zh

    unpunct_en = " ".join(f"word{i:02d}" for i in range(30))
    en_chunks = split_rich_text_chunks(unpunct_en, hard_cap_chars=45)
    assert len(en_chunks) >= 2
    en_rebuilt = "".join(s.text for ch in en_chunks for s in ch if s.kind == "text")
    assert en_rebuilt == unpunct_en


# ---------------------------------------------------------------------------
# 6. Segmented preview (xhigh only), interrupt cleanup & bounded TTSService queue
# ---------------------------------------------------------------------------


def test_xhigh_preview_segments_plays_first_early_and_preserves_warm_cache_on_cancel(
    tmp_path: Path,
) -> None:
    vp_mod.invalidate_cached_preview_engine()
    pack = VoicePack(
        id="p1",
        name="Test",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="Vivian",
                weight=1.0,
            )
        ],
    )
    second_gate = threading.Event()
    calls: list[str] = []
    soft_cancels = 0
    hard_cancels = 0

    class _FakeXhigh(Indextts25TTSEngine):
        def __init__(self) -> None:
            super().__init__(runtime_dir=tmp_path / "rt")

        def is_real_model_ready(self, **_kw: Any) -> bool:
            return True

        def soft_cancel_inflight(self, grace_sec: float = 5.0) -> None:
            nonlocal soft_cancels
            _ = grace_sec
            soft_cancels += 1
            second_gate.set()

        def cancel_inflight(self) -> None:
            nonlocal hard_cancels
            hard_cancels += 1
            second_gate.set()

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            calls.append(text)
            if len(calls) >= 2:
                second_gate.wait(2.0)
            warn = ("已跳过 1 个坏包",) if len(calls) == 1 else ()
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="Vivian",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
                warnings=warn,
            )

    fake_engine = _FakeXhigh()
    events: list[TTSProgressEvent] = []
    results: list[tuple[bool, str]] = []
    long_text = (
        "第一段已经很长了足够提前开播，第二段会在后台慢慢合成等待播放，第三段排在最后确认顺序完整。"
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir="ignored",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=fake_engine,
        preview_text=long_text,
        use_engine_cache=False,
    )
    worker.progress_changed.connect(events.append)
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    t = threading.Thread(target=worker.run)
    t.start()
    assert _pump(_app(), lambda: any("正在播放试听第 1/" in e.message for e in events), 2.0)
    second_gate.set()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert len(calls) >= 2
    assert _pump(_app(), lambda: bool(results), 2.0)
    assert results[0][0] is True
    assert "已分" in results[0][1]
    assert "已跳过 1 个坏包" in results[0][1]

    # Now test user cancel during segment 2 -> calls soft_cancel_inflight and stops remaining!
    calls.clear()
    second_gate.clear()
    cancel_results: list[tuple[bool, str]] = []
    worker2 = vp_mod._VoicePreviewWorker(
        pack,
        models_dir="ignored",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=fake_engine,
        preview_text=long_text,
        use_engine_cache=False,
    )
    worker2.finished_preview.connect(lambda ok, msg: cancel_results.append((ok, msg)))
    t2 = threading.Thread(target=worker2.run)
    t2.start()
    assert _pump(_app(), lambda: len(calls) >= 2, 2.0)
    worker2.request_stop("user")
    t2.join(timeout=3.0)
    assert not t2.is_alive()
    assert _pump(_app(), lambda: bool(cancel_results), 2.0)
    assert soft_cancels >= 1
    assert hard_cancels == 0
    assert cancel_results[0][0] is False
    assert "取消" in cancel_results[0][1]


@pytest.mark.asyncio
async def test_tts_service_bounds_chunk_queue_and_passes_cancel_check() -> None:
    cancel_checks: list[Any] = []
    active_calls = 0

    class _CancelAwareSynth:
        def is_real_model_ready(self) -> bool:
            return True

        def soft_cancel_inflight(self, grace_sec: float = 5.0) -> None:
            _ = grace_sec

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            cancel_check: Any = None,
        ) -> SynthesizedAudio:
            nonlocal active_calls
            _ = (voice_profile, speed, pitch_shift)
            cancel_checks.append(cancel_check)
            active_calls += 1
            await asyncio.sleep(0.03)
            active_calls -= 1
            return SynthesizedAudio(
                samples=np.full(1600, 0.1, dtype=np.float32),
                sample_rate=16000,
                duration_sec=0.1,
                voice_id=voice_id or "v",
                text=text,
                engine_name="mock-xhigh",
            )

    svc = TTSService(
        _CancelAwareSynth(),
        AudioPlayer(headless=True, chunk_ms=20.0),
        tts_tier="xhigh",
        prefetch_maxsize=2,
    )
    try:
        long_text = (
            "第一句话很长需要切开。第二句话也要切开。"
            "第三句话继续切开。第四句话继续切开。第五句话继续切开。"
        )
        req_stub = SimpleNamespace(
            utterance_id="u1",
            text=long_text,
            emotion=None,
            emotion_intensity=None,
            voice=None,
            speed=1.0,
            speech_style="normal",
            interrupt=False,
            generation=svc._generation,
            done_future=asyncio.get_running_loop().create_future(),
            enqueued_at=time.monotonic(),
            prebaked_audio=None,
        )
        prepared = svc._build_prepared_utterance(req_stub)  # type: ignore[arg-type]
        assert len(prepared.chunks) >= 4
        assert prepared.chunk_queue.maxsize == 2

        res = await svc.speak(long_text)
        await asyncio.sleep(0.05)
        assert cancel_checks and callable(cancel_checks[0])
        old_check = cancel_checks[0]
        assert old_check() is False
        await svc.stop()
        assert old_check() is True
        outcome = await svc.wait_utterance(res["utterance_id"], timeout=2.0)
        assert outcome is not None and outcome["interrupted"] is True
    finally:
        await svc.close()


# ---------------------------------------------------------------------------
# 7. Per-segment voice consistency & anti-over-fragmentation (research/2)
# ---------------------------------------------------------------------------


def test_xhigh_preview_avoids_over_fragmenting_short_and_medium_text() -> None:
    # Short greeting -> 1 coherent chunk (not split)
    short_chunks = split_rich_text_chunks(
        "你好，很高兴见到你。",
        first_clause_min_chars=12,
        soft_split_min_chars=28,
        min_tail_chars=8,
        hard_cap_chars=70,
    )
    assert len(short_chunks) == 1

    # Medium two-sentence line ("晚上好，欢迎来到直播间。今天的声音听起来怎么样？")
    # must stay reasonably grouped (<= 2 chunks, never shattered into 4-char shards)
    medium_chunks = split_rich_text_chunks(
        "晚上好，欢迎来到直播间。今天的声音听起来怎么样？",
        first_clause_min_chars=12,
        soft_split_min_chars=28,
        min_tail_chars=8,
        hard_cap_chars=70,
    )
    assert len(medium_chunks) <= 2

    # Long multi-clause text splits naturally (2 chunks, not 3+ tiny fragments)
    long_chunks = split_rich_text_chunks(
        "第一段已经很长了足够提前开播，第二段会在后台慢慢合成等待播放，第三段排在最后确认顺序完整。",
        first_clause_min_chars=12,
        soft_split_min_chars=28,
        min_tail_chars=8,
        hard_cap_chars=70,
    )
    assert len(long_chunks) == 2

    # Long unpunctuated text splits at hard_cap_chars=70 into substantial chunks
    unpunct = "这是一段完全没有标点的测试文本用来检查硬上限切分是否合理" * 5
    unpunct_chunks = split_rich_text_chunks(
        unpunct,
        first_clause_min_chars=12,
        soft_split_min_chars=28,
        min_tail_chars=8,
        hard_cap_chars=70,
    )
    assert len(unpunct_chunks) == 2
    assert "".join(s.text for ch in unpunct_chunks for s in ch if s.kind == "text") == unpunct



def test_xhigh_preview_snapshots_pack_across_segments(tmp_path: Path) -> None:
    vp_mod.invalidate_cached_preview_engine()
    ref_a = _make_wav(tmp_path / "ref_a.wav", duration=0.25)
    pack = VoicePack(
        id="snap_pack",
        name="Snap",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(ref_a)],
                weight=0.8,
            )
        ],
    )
    seen_weights: list[float] = []
    seen_ids: list[str] = []

    class _SnapXhigh(Indextts25TTSEngine):
        def __init__(self) -> None:
            super().__init__(runtime_dir=tmp_path / "rt")

        def is_real_model_ready(self, **_kw: Any) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            vp = kwargs["voice_profile"]
            seen_ids.append(vp.id)
            seen_weights.append(vp.tracks[0].weight)
            # Simulate caller mutating original pack mid-preview!
            pack.tracks[0].weight = 0.1
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id=vp.id,
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
            )

    results: list[tuple[bool, str]] = []
    long_text = (
        "第一段已经很长了足够提前开播，第二段会在后台慢慢合成等待播放，第三段排在最后确认顺序完整。"
    )
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir="ignored",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=_SnapXhigh(),
        preview_text=long_text,
        use_engine_cache=False,
    )
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    t = threading.Thread(target=worker.run)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert _pump(_app(), lambda: bool(results), 2.0)
    assert results[0][0] is True
    assert len(seen_weights) == 2
    assert seen_weights == [0.8, 0.8]
    assert seen_ids == ["snap_pack", "snap_pack"]



# ---------------------------------------------------------------------------
# 8. Round 2 fixes: live warnings (plain + rich + dedup), truncation recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tts_service_delivers_plain_and_rich_warnings_without_subtitle_pollution() -> None:
    emitted_warnings: list[str] = []
    warn_msg = "参考音频存在损坏帧，已自动跳过 1 个损坏数据包并转换为 24kHz 单声道 WAV"

    class _WarningSynth:
        def is_real_model_ready(self) -> bool:
            return True

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            cancel_check: Any = None,
        ) -> SynthesizedAudio:
            _ = (voice_profile, speed, pitch_shift, cancel_check)
            return SynthesizedAudio(
                samples=np.full(1600, 0.1, dtype=np.float32),
                sample_rate=16000,
                duration_sec=0.1,
                voice_id=voice_id or "v",
                text=text,
                engine_name="mock-xhigh",
                warnings=(warn_msg,),
            )

    class _CaptureBroadcaster:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, Any]]] = []
            self.client_count = 1

        async def publish(self, event_type: str, **payload: Any) -> None:
            self.events.append((event_type, dict(payload)))

    broadcaster = _CaptureBroadcaster()
    svc = TTSService(
        _WarningSynth(),
        AudioPlayer(headless=True, chunk_ms=20.0),
        broadcaster,
        tts_tier="xhigh",
        warning_callback=emitted_warnings.append,
    )
    try:
        # Plain utterance -> warning delivered once, never inside subtitles or played_text
        r1 = await svc.speak("第一句普通文本", wait_done=True)
        assert r1["completed"] is True
        assert warn_msg in r1["warnings"]
        assert emitted_warnings == [warn_msg]
        # Second identical warning within cooldown is deduplicated (anti-spam)
        r2 = await svc.speak("第二句普通文本", wait_done=True)
        assert r2["completed"] is True
        assert warn_msg in r2["warnings"]
        assert emitted_warnings == [warn_msg]
        # Rich-text utterance preserves warnings through StitchedRichAudio without polluting text
        svc.set_active_voice_profile(None)  # switching profile clears dedup
        r3 = await svc.speak("<情绪=开心>第三句富文本内容</>", wait_done=True)
        assert r3["completed"] is True
        assert warn_msg in r3["warnings"]
        assert emitted_warnings == [warn_msg, warn_msg]
        st = await svc.get_status()
        assert st["last_warning"] == warn_msg
        assert st["warnings_count"] >= 3
        for _ev, payload in broadcaster.events:
            assert warn_msg not in str(payload.get("text") or "")
            assert warn_msg not in str(payload.get("played_text") or "")
    finally:
        await svc.close()



@pytest.mark.asyncio
async def test_live_and_preview_never_silently_play_truncated_audio(tmp_path: Path) -> None:
    played_calls: list[int] = []
    emitted_warnings: list[str] = []

    class _SpyPlayer(AudioPlayer):
        async def play(self, samples: Any, sample_rate: int, **kwargs: Any) -> bool:
            played_calls.append(int(samples.size))
            return await super().play(samples, sample_rate, **kwargs)

    class _TruncSecondChunkSynth:
        def __init__(self) -> None:
            self.idx = 0

        def is_real_model_ready(self) -> bool:
            return True

        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            cancel_check: Any = None,
        ) -> SynthesizedAudio:
            _ = (voice_profile, speed, pitch_shift, cancel_check)
            self.idx += 1
            trunc = self.idx >= 2
            return SynthesizedAudio(
                samples=np.full(1600, 0.1, dtype=np.float32),
                sample_rate=16000,
                duration_sec=0.1,
                voice_id=voice_id or "v",
                text=text,
                engine_name="mock-xhigh",
                warnings=("触顶截断",) if trunc else (),
                truncated=trunc,
            )

    svc = TTSService(
        _TruncSecondChunkSynth(),
        _SpyPlayer(headless=True, chunk_ms=20.0),
        tts_tier="xhigh",
        warning_callback=emitted_warnings.append,
    )
    try:
        orig_sentence = "晚上好，欢迎来到直播间。今天的声音听起来怎么样？"
        res = await svc.speak(orig_sentence, wait_done=True)
        # First intact sentence played, second truncated sentence was NOT played!
        assert len(played_calls) == 1
        assert res["ok"] is False
        assert res["completed"] is False
        assert res["truncated"] is True
        assert res["status"] == "truncated"
        assert res["played_text"] == "晚上好，欢迎来到直播间。"
        assert emitted_warnings
    finally:
        await svc.close()

    # xhigh preview must also refuse to play a truncated clip or report success!
    vp_mod.invalidate_cached_preview_engine()
    pack = VoicePack(
        id="p_trunc",
        name="Test",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="Vivian",
                weight=1.0,
            )
        ],
    )

    class _TruncPreviewXhigh(Indextts25TTSEngine):
        def __init__(self) -> None:
            super().__init__(runtime_dir=tmp_path / "rt")

        def is_real_model_ready(self, **_kw: Any) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            _ = kwargs
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="Vivian",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
                warnings=("触顶截断",),
                truncated=True,
            )

    prev_results: list[tuple[bool, str]] = []
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir="ignored",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=_TruncPreviewXhigh(),
        preview_text="晚上好，欢迎来到直播间。今天的声音听起来怎么样？",
        use_engine_cache=False,
    )
    worker.finished_preview.connect(lambda ok, msg: prev_results.append((ok, msg)))
    worker.run()
    assert _pump(_app(), lambda: bool(prev_results), 2.0)
    assert prev_results[0][0] is False
    assert "截断" in prev_results[0][1]
    assert worker._error_kind == "truncated"


def test_home_presets_page_surfaces_live_tts_warning_in_running_view(
    tmp_path: Path,
) -> None:
    from openvts_live.ui.window import HomePresetsPage

    app = _app()
    repo = AssetRepository(base_dir=tmp_path / "data")
    page = HomePresetsPage(repo)
    try:
        warn_msg = "参考音频（old_nondenoise.mp3）存在损坏帧，已自动跳过 1 个损坏数据包"
        page._tts_warning_signal.emit(warn_msg)
        app.processEvents()
        hint_text = page.running_view.hint_label.text()
        assert "⚠" in hint_text
        assert "跳过 1 个损坏数据包" in hint_text
    finally:
        page.close()
        app.processEvents()


# ---------------------------------------------------------------------------
# 9. Round 3 fixes: recovery timeout vs cancel, warning dedup, log labels
# ---------------------------------------------------------------------------



def test_xhigh_preview_deduplicates_same_warning_but_keeps_distinct_warnings(
    tmp_path: Path,
) -> None:
    dup_warn = "参考音频存在损坏帧，已自动跳过 1 个损坏数据包"
    other_warn = "第 1 段曾触发有限重试恢复"

    # Unit check on helper
    merged = vp_mod._merge_warning_detail(
        f"IndexTTS 2.5；⚠ {dup_warn}",
        [dup_warn, other_warn, dup_warn],
    )
    assert merged.count(dup_warn) == 1
    assert merged.count(other_warn) == 1

    # End-to-end segmented preview check
    vp_mod.invalidate_cached_preview_engine()
    pack = VoicePack(
        id="p_dedup",
        name="Test",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="Vivian",
                weight=1.0,
            )
        ],
    )

    class _DupWarnXhigh(Indextts25TTSEngine):
        def __init__(self) -> None:
            self.n = 0
            super().__init__(runtime_dir=tmp_path / "rt")

        def is_real_model_ready(self, **_kw: Any) -> bool:
            return True

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            _ = kwargs
            self.n += 1
            warns = (dup_warn, other_warn) if self.n == 1 else (dup_warn,)
            detail = f"IndexTTS 2.5；⚠ {dup_warn}"
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                voice_id="Vivian",
                text=text,
                engine_name=ENGINE_NAME_INDEXTTS25,
                synthesis_mode_detail=detail,
                warnings=warns,
            )

    results: list[tuple[bool, str]] = []
    worker = vp_mod._VoicePreviewWorker(
        pack,
        models_dir="ignored",
        headless=True,
        audio_config=SimpleNamespace(tts_tier="xhigh"),
        shared_engine=_DupWarnXhigh(),
        preview_text="第一段已经很长了足够提前开播，第二段会在后台慢慢合成等待播放，第三段排在最后确认顺序完整。",
        use_engine_cache=False,
    )
    worker.finished_preview.connect(lambda ok, msg: results.append((ok, msg)))
    worker.run()
    assert _pump(_app(), lambda: bool(results), 2.0)
    assert results[0][0] is True
    assert results[0][1].count(dup_warn) == 1
    assert results[0][1].count(other_warn) == 1

