"""Per-track reference audio preparation: decode, denoise, cache, and path resolution."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import uuid
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.tts.engine import describe_exception

TARGET_SAMPLE_RATE = 24000
CACHE_FORMAT_VERSION = "v2"
LEGACY_CACHE_FORMAT_VERSIONS: tuple[str, ...] = ("v1",)
REFERENCE_CACHE_PARTS: tuple[str, ...] = ("cache", "reference_denoise")
_STEREO_ALIGNED_CORR_THRESHOLD = 0.95

ProgressCallback = Callable[[str, float | None, str], None]
CancelCheck = Callable[[], bool]
DenoiseCallable = Callable[..., Any]

_DENOISE_IMPORT_LOCK = threading.Lock()
_LAST_TRANSCODE_REPORT = threading.local()


def reference_cache_dir(data_dir: str | Path) -> Path:
    """Return the cache directory for denoised 24 kHz reference WAV files."""
    return Path(data_dir).joinpath(*REFERENCE_CACHE_PARTS)


def cache_dir_for_repository(repo: Any) -> Path:
    base_dir = getattr(repo, "base_dir", None)
    if base_dir is None:
        base_dir = Path("data")
    return reference_cache_dir(base_dir)


def track_source_paths(track: VoiceTrack) -> list[str]:
    """Return the original user-selected file paths for a track."""
    return list(
        getattr(track, "original_file_paths", None)
        or getattr(track, "file_paths", None)
        or []
    )


def file_sha256(path: str | Path) -> str:
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def cache_output_path(
    source_path: str | Path,
    cache_dir: str | Path,
    *,
    source_hash: str | None = None,
) -> Path:
    digest = source_hash or file_sha256(source_path)
    return Path(cache_dir) / f"{digest}_{CACHE_FORMAT_VERSION}.wav"


def is_valid_cached_wav(path: str | Path) -> bool:
    cached = Path(path)
    try:
        if not cached.is_file():
            return False
        file_size = int(cached.stat().st_size)
        if file_size <= 44:
            return False
        with wave.open(str(cached), "rb") as handle:
            nchannels = int(handle.getnchannels())
            sampwidth = int(handle.getsampwidth())
            framerate = int(handle.getframerate())
            nframes = int(handle.getnframes())
            comptype = str(handle.getcomptype())
        return (
            nchannels == 1
            and sampwidth == 2
            and framerate == TARGET_SAMPLE_RATE
            and nframes > 0
            and comptype == "NONE"
            and file_size >= 44 + nframes * nchannels * sampwidth
        )
    except Exception:
        return False


def _cache_meta_path(cached_wav: Path) -> Path:
    return cached_wav.with_name(f"{cached_wav.stem}.meta.json")


def _write_cache_decode_meta(cached_wav: Path, info: dict[str, Any]) -> None:
    meta_path = _cache_meta_path(cached_wav)
    warning = str(info.get("warning") or "").strip()
    if not warning and int(info.get("skipped_bad_packets") or 0) <= 0:
        with contextlib.suppress(OSError):
            meta_path.unlink(missing_ok=True)
        return
    payload = {
        "source_sha256": str(info.get("source_sha256") or ""),
        "converted_to_wav": bool(info.get("converted_to_wav", False)),
        "skipped_bad_packets": int(info.get("skipped_bad_packets") or 0),
        "total_packets": int(info.get("total_packets") or 0),
        "recovered_duration_sec": float(info.get("recovered_duration_sec") or 0.0),
        "warning": warning,
        "reason": str(info.get("reason") or ""),
    }
    tmp = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, meta_path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _read_cache_decode_meta(cached_wav: Path, *, expected_sha256: str = "") -> dict[str, Any]:
    meta_path = _cache_meta_path(cached_wav)
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    if expected_sha256 and str(data.get("source_sha256") or "") not in ("", expected_sha256):
        return {}
    return data


def find_cached_output(
    source_path: str | Path,
    cache_dir: str | Path,
    *,
    source_hash: str | None = None,
) -> Path | None:
    source = Path(source_path)
    try:
        if not source.is_file():
            return None
        cached = cache_output_path(source, cache_dir, source_hash=source_hash)
    except OSError:
        return None
    return cached if is_valid_cached_wav(cached) else None


def _raise_if_cancelled(cancelled: CancelCheck | None) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("参考音频处理已取消")


def _notify(
    progress: ProgressCallback | None,
    stage: str,
    fraction: float | None,
    detail: str,
) -> None:
    if progress is None:
        return
    clamped = None if fraction is None else max(0.0, min(1.0, float(fraction)))
    with contextlib.suppress(Exception):
        progress(stage, clamped, detail)


def stereo_to_mono_safe(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert 1D mono or 2D ``(n_samples, channels)`` audio to mono without comb cancellation.

    When a stereo recording is phase-aligned (``zero_lag_corr >= 0.95``, e.g.
    dual-mono or coincident mics), averages both channels for +3 dB SNR.
    When channels have an inter-mic delay or phase divergence (e.g. handheld
    stereo phone recordings where ``(L+R)/2`` carves deep 1.5-6 kHz comb
    notches), selects the stronger channel instead of destructively summing.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D mono or 2D audio array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    channels = int(arr.shape[1])
    if channels == 1:
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)

    if channels == 2:
        n_samples = int(arr.shape[0])
        left = arr[:, 0].astype(np.float64, copy=False)
        right = arr[:, 1].astype(np.float64, copy=False)
        e_l_full = float(np.dot(left, left))
        e_r_full = float(np.dot(right, right))
        if e_l_full <= 1e-12 and e_r_full <= 1e-12:
            return np.zeros(n_samples, dtype=np.float32)
        if e_l_full <= 1e-12:
            return np.ascontiguousarray(arr[:, 1], dtype=np.float32)
        if e_r_full <= 1e-12:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32)

        sr = max(1, int(sample_rate))
        frame_len = max(256, int(round(sr * 0.1)))
        max_active_frames = 100  # Up to 10s of active frames across the full clip
        if n_samples <= frame_len:
            l_seg = left
            r_seg = right
        else:
            n_full = n_samples // frame_len
            full_end = n_full * frame_len
            l_blocks = left[:full_end].reshape(n_full, frame_len)
            r_blocks = right[:full_end].reshape(n_full, frame_len)
            frame_e = np.einsum("ij,ij->i", l_blocks, l_blocks) + np.einsum(
                "ij,ij->i", r_blocks, r_blocks
            )
            if full_end < n_samples:
                l_tail = left[full_end:]
                r_tail = right[full_end:]
                tail_e = float(np.dot(l_tail, l_tail) + np.dot(r_tail, r_tail))
                frame_e = np.append(frame_e, tail_e)
            peak_e = float(np.max(frame_e))
            active_idx = np.flatnonzero(frame_e >= max(1e-12, peak_e * 0.01))
            if active_idx.size == 0:
                active_idx = np.array([int(np.argmax(frame_e))], dtype=np.intp)
            elif active_idx.size > max_active_frames:
                top_order = np.argpartition(frame_e[active_idx], -max_active_frames)[
                    -max_active_frames:
                ]
                active_idx = np.sort(active_idx[top_order])
            l_seg = np.concatenate(
                [
                    left[int(i) * frame_len : min(n_samples, (int(i) + 1) * frame_len)]
                    for i in active_idx
                ]
            )
            r_seg = np.concatenate(
                [
                    right[int(i) * frame_len : min(n_samples, (int(i) + 1) * frame_len)]
                    for i in active_idx
                ]
            )

        e_l_seg = float(np.dot(l_seg, l_seg))
        e_r_seg = float(np.dot(r_seg, r_seg))
        if e_l_seg <= 1e-12 or e_r_seg <= 1e-12:
            chosen = arr[:, 0] if e_l_full >= e_r_full else arr[:, 1]
            return np.ascontiguousarray(chosen, dtype=np.float32)

        l_zero = l_seg - float(np.mean(l_seg))
        r_zero = r_seg - float(np.mean(r_seg))
        denom = float(np.linalg.norm(l_zero) * np.linalg.norm(r_zero))
        corr = float(np.dot(l_zero, r_zero) / denom) if denom > 1e-12 else 1.0
        if corr >= _STEREO_ALIGNED_CORR_THRESHOLD:
            return np.ascontiguousarray(0.5 * (left + right), dtype=np.float32)
        chosen = arr[:, 0] if e_l_full >= e_r_full else arr[:, 1]
        return np.ascontiguousarray(chosen, dtype=np.float32)

    # Multi-channel (>2): pick highest-energy channel if channels diverge, else mean.
    energies = np.sum(arr.astype(np.float64) ** 2, axis=0)
    dom = int(np.argmax(energies))
    return np.ascontiguousarray(arr[:, dom], dtype=np.float32)


def _resample_antialiased_mono(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D mono float32 audio with anti-aliasing low-pass when downsampling."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    out_len = max(1, int(round(arr.size * float(target_sr) / float(orig_sr))))
    if arr.size < 8:
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    sig = arr.astype(np.float64, copy=False)
    if orig_sr > target_sr:
        # Zero-phase cosine-tapered brick-wall low-pass below target Nyquist.
        n_fft = 1 << int(np.ceil(np.log2(sig.size + 64)))
        spec = np.fft.rfft(sig, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(orig_sr))
        f_pass = 0.43 * float(target_sr)
        f_stop = 0.49 * float(target_sr)
        mask = np.ones_like(freqs)
        trans = (freqs > f_pass) & (freqs < f_stop)
        if np.any(trans):
            t = (freqs[trans] - f_pass) / max(1.0, f_stop - f_pass)
            mask[trans] = 0.5 * (1.0 + np.cos(np.pi * t))
        mask[freqs >= f_stop] = 0.0
        sig = np.fft.irfft(spec * mask, n=n_fft)[: sig.size]

    from openvts_live.tts.pitch import _resample_cubic

    return np.ascontiguousarray(_resample_cubic(sig, out_len), dtype=np.float32)


def _resample_linear_mono(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    return _resample_antialiased_mono(samples, orig_sr, target_sr)


def _read_pcm_wav_samples(path: Path, target_sr: int) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    if not raw or frames <= 0:
        raise ValueError(f"音频为空：{path.name}")
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = np.where(values & 0x800000, values | ~0xFFFFFF, values)
        data = values.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的 WAV 位深：{width * 8} bit")
    if channels > 1:
        data = stereo_to_mono_safe(data.reshape(-1, channels), int(rate))
    else:
        data = data.astype(np.float32, copy=False)
    return _resample_antialiased_mono(data, int(rate), int(target_sr))


def _write_pcm16_mono_wav(dest_wav: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    if arr.size == 0:
        raise ValueError("Decoded audio contains zero samples")
    if not np.any(np.abs(arr) > 1e-6):
        raise ValueError("Decoded audio is silent")
    pcm16 = (arr * 32767.0).astype("<i2")
    with wave.open(str(dest_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def _normalize_pyav_audio_frame(out_frame: Any, *, is_stereo: bool) -> np.ndarray:
    """Normalize a PyAV resampled audio frame (planar or packed, any length) to float32."""
    raw = np.asarray(out_frame.to_ndarray())
    if raw.size == 0:
        return np.zeros((0, 2) if is_stereo else (0,), dtype=np.float32)
    if np.issubdtype(raw.dtype, np.signedinteger):
        scale = float(abs(np.iinfo(raw.dtype).min))
        arr = raw.astype(np.float32) / scale
    elif np.issubdtype(raw.dtype, np.unsignedinteger):
        half = float(np.iinfo(raw.dtype).max + 1) / 2.0
        arr = (raw.astype(np.float32) - half) / half
    else:
        arr = raw.astype(np.float32, copy=False)

    if not is_stereo:
        return arr.reshape(-1)

    fmt = getattr(out_frame, "format", None)
    is_planar = bool(getattr(fmt, "is_planar", False)) if fmt is not None else None
    if arr.ndim == 2:
        if is_planar is True:
            if arr.shape[0] >= 2:
                return np.ascontiguousarray(arr[:2, :].T, dtype=np.float32)
            ch = arr[0]
            return np.stack([ch, ch], axis=1).astype(np.float32, copy=False)
        if is_planar is False:
            if arr.shape[0] == 1:
                flat = arr.reshape(-1)
                n_pairs = flat.size // 2
                return flat[: n_pairs * 2].reshape(n_pairs, 2)
            if arr.shape[1] == 2:
                return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.shape[0] == 1:
            flat = arr.reshape(-1)
            n_pairs = flat.size // 2
            return flat[: n_pairs * 2].reshape(n_pairs, 2)
        if arr.shape[0] == 2 and arr.shape[1] != 2:
            return np.ascontiguousarray(arr.T, dtype=np.float32)
        if arr.shape[1] == 2:
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.shape[0] > 2:
            return np.ascontiguousarray(arr[:2, :].T, dtype=np.float32)
    flat = arr.reshape(-1)
    n_pairs = flat.size // 2
    if n_pairs == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return flat[: n_pairs * 2].reshape(n_pairs, 2)


def decode_pyav_audio_to_samples(
    source_path: Path,
    target_sr: int = 24000,
    *,
    max_consecutive_bad_packets: int = 64,
    max_total_packets: int = 200000,
    min_recovered_duration_sec: float = 0.25,
    max_bad_packet_ratio: float = 0.65,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode audio via PyAV ``demux`` with per-packet fault tolerance."""
    import av  # noqa: PLC0415

    ffmpeg_err_type = getattr(getattr(av, "error", None), "FFmpegError", None)
    recoverable_errors: tuple[type[BaseException], ...] = (
        (ffmpeg_err_type, ValueError, RuntimeError)
        if isinstance(ffmpeg_err_type, type) and issubclass(ffmpeg_err_type, BaseException)
        else (ValueError, RuntimeError)
    )

    chunks: list[np.ndarray] = []
    resampler: Any = None
    use_stereo = False
    total_packets = 0
    skipped_bad_packets = 0
    consecutive_bad = 0
    last_packet_error = ""
    aborted_too_many_bad = False

    def _collect_pyav(frames_out: Any, stereo_flag: bool) -> None:
        if frames_out is None:
            return
        if not isinstance(frames_out, (list, tuple)):
            frames_out = [frames_out]
        for out_frame in frames_out:
            norm = _normalize_pyav_audio_frame(out_frame, is_stereo=stereo_flag)
            if norm.size:
                chunks.append(norm)

    with av.open(str(source_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("no_audio_stream: 文件中没有可用的音轨")
        stream = audio_streams[0]
        stream_channels = int(
            getattr(stream, "channels", 0)
            or getattr(getattr(stream, "codec_context", None), "channels", 0)
            or 0
        )
        if callable(getattr(container, "demux", None)):
            for packet in container.demux(stream):
                pkt_size = int(getattr(packet, "size", 0) or 0)
                is_flush = (
                    pkt_size == 0
                    and getattr(packet, "dts", None) is None
                    and getattr(packet, "pts", None) is None
                )
                if not is_flush:
                    total_packets += 1
                    if total_packets > max_total_packets:
                        last_packet_error = f"exceeded max_total_packets={max_total_packets}"
                        aborted_too_many_bad = True
                        break
                try:
                    decoded_frames = packet.decode()
                except recoverable_errors as exc:
                    if is_flush:
                        continue
                    skipped_bad_packets += 1
                    consecutive_bad += 1
                    last_packet_error = describe_exception(exc)
                    if consecutive_bad > max_consecutive_bad_packets:
                        aborted_too_many_bad = True
                        break
                    continue
                if not is_flush:
                    consecutive_bad = 0
                for frame in decoded_frames:
                    if resampler is None:
                        frame_channels = int(
                            getattr(getattr(frame, "layout", None), "nb_channels", 0)
                            or stream_channels
                            or 1
                        )
                        use_stereo = frame_channels >= 2
                        resampler = av.audio.resampler.AudioResampler(
                            format="fltp",
                            layout="stereo" if use_stereo else "mono",
                            rate=target_sr,
                        )
                    _collect_pyav(resampler.resample(frame), use_stereo)
        else:
            for frame in container.decode(stream):
                if resampler is None:
                    frame_channels = int(
                        getattr(getattr(frame, "layout", None), "nb_channels", 0)
                        or stream_channels
                        or 1
                    )
                    use_stereo = frame_channels >= 2
                    resampler = av.audio.resampler.AudioResampler(
                        format="fltp",
                        layout="stereo" if use_stereo else "mono",
                        rate=target_sr,
                    )
                _collect_pyav(resampler.resample(frame), use_stereo)
        if resampler is not None:
            with contextlib.suppress(*recoverable_errors):
                _collect_pyav(resampler.resample(None), use_stereo)

    if not chunks:
        if skipped_bad_packets > 0 or aborted_too_many_bad:
            raise ValueError(
                "corrupt_audio: 文件已严重损坏，未能恢复出有效音频"
                f"（跳过 {skipped_bad_packets} 个坏包，{last_packet_error}）"
            )
        raise ValueError("no_audio_samples: PyAV decoded zero audio frames")

    combined = np.concatenate(chunks, axis=0)
    if not np.any(np.isfinite(combined)):
        raise ValueError("corrupt_audio: 解码结果全部为非法采样值")
    combined = np.nan_to_num(combined, nan=0.0, posinf=1.0, neginf=-1.0)
    mono = stereo_to_mono_safe(combined, target_sr)
    if mono.size == 0:
        raise ValueError("no_audio_samples: PyAV decoded zero audio frames")
    if float(np.max(np.abs(mono))) < 1e-7:
        if skipped_bad_packets > 0:
            raise ValueError("corrupt_audio: 损坏音频恢复后全为静音")
        raise ValueError("silent_audio: PyAV decoded silent audio")

    duration_sec = float(mono.size) / float(max(1, target_sr))
    bad_ratio = float(skipped_bad_packets) / float(max(1, total_packets))
    if aborted_too_many_bad and not chunks:
        raise ValueError(
            f"corrupt_audio: 连续损坏数据包过多（{consecutive_bad}），已中止解码"
        )
    if skipped_bad_packets > 0 and (
        duration_sec < min_recovered_duration_sec or bad_ratio > max_bad_packet_ratio
    ):
        raise ValueError(
            "corrupt_audio: 音频损坏过于严重，无法可靠恢复"
            f"（跳过 {skipped_bad_packets}/{max(1, total_packets)} 个数据包，"
            f"仅余 {duration_sec:.2f} 秒）"
        )

    is_pseudo_wav = source_path.suffix.lower() == ".wav"
    warning = ""
    reason = ""
    if skipped_bad_packets > 0:
        reason = "bad_frames_skipped"
        warning = (
            f"参考音频（{source_path.name}）存在损坏帧，已自动跳过 {skipped_bad_packets} "
            f"个损坏数据包并转换为 24kHz 单声道 WAV（约 {duration_sec:.2f} 秒），"
            "内容可能不完整，原文件已保留。"
        )
    elif is_pseudo_wav:
        reason = "pseudo_wav_converted"
        warning = (
            f"检测到参考音频（{source_path.name}）为非标准封装格式，"
            f"已自动转换为 24kHz 单声道 WAV（约 {duration_sec:.2f} 秒），原文件已保留。"
        )

    report: dict[str, Any] = {
        "converted_to_wav": True,
        "skipped_bad_packets": skipped_bad_packets,
        "total_packets": total_packets,
        "recovered_duration_sec": round(duration_sec, 3),
        "warning": warning,
        "reason": reason,
        "last_packet_error": last_packet_error,
    }
    return mono, report


def transcode_audio_to_wav_with_report(
    source_path: Path,
    dest_wav: Path,
    target_sr: int = 24000,
    *,
    pyav_decoder: Callable[..., tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Decode non-WAV / pseudo-WAV / stereo / damaged MP3 to mono 24 kHz PCM .wav."""
    errors: list[str] = []
    av_missing = False
    av_hard_reject: str | None = None
    decoder_fn = pyav_decoder or decode_pyav_audio_to_samples

    try:
        mono, report = decoder_fn(source_path, target_sr=target_sr)
        _write_pcm16_mono_wav(dest_wav, mono, target_sr)
        return dest_wav, report
    except ImportError as exc:
        av_missing = True
        errors.append(f"av: {describe_exception(exc)}")
    except Exception as exc:
        desc = describe_exception(exc)
        errors.append(f"av: {desc}")
        if desc.startswith(("no_audio_stream:", "silent_audio:", "corrupt_audio:")):
            av_hard_reject = desc

    if av_hard_reject is None or av_missing:
        try:
            import soundfile as sf  # noqa: PLC0415

            data, sr = sf.read(str(source_path), dtype="float32", always_2d=False)
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 2:
                arr = stereo_to_mono_safe(arr, int(sr))
            arr = _resample_antialiased_mono(arr, int(sr), target_sr)
            _write_pcm16_mono_wav(dest_wav, arr, target_sr)
            dur = round(float(arr.size) / float(max(1, target_sr)), 3)
            is_pseudo = source_path.suffix.lower() == ".wav"
            warn = (
                f"检测到参考音频（{source_path.name}）为非标准封装格式，"
                f"已自动转换为 24kHz 单声道 WAV（约 {dur:.2f} 秒），原文件已保留。"
                if is_pseudo
                else ""
            )
            return dest_wav, {
                "converted_to_wav": True,
                "skipped_bad_packets": 0,
                "total_packets": 0,
                "recovered_duration_sec": dur,
                "warning": warn,
                "reason": "pseudo_wav_converted" if is_pseudo else "transcoded_soundfile",
            }
        except Exception as exc:
            errors.append(f"soundfile: {describe_exception(exc)}")

        try:
            import torchaudio  # noqa: PLC0415

            wav_tensor, sr = torchaudio.load(str(source_path))
            if int(sr) != target_sr:
                wav_tensor = torchaudio.functional.resample(wav_tensor, int(sr), target_sr)
            arr_np = wav_tensor.detach().cpu().numpy().astype(np.float32)
            if arr_np.ndim == 2:
                arr = stereo_to_mono_safe(arr_np.T, target_sr)
            else:
                arr = arr_np.reshape(-1)
            _write_pcm16_mono_wav(dest_wav, arr, target_sr)
            dur = round(float(arr.size) / float(max(1, target_sr)), 3)
            return dest_wav, {
                "converted_to_wav": True,
                "skipped_bad_packets": 0,
                "total_packets": 0,
                "recovered_duration_sec": dur,
                "warning": "",
                "reason": "transcoded_torchaudio",
            }
        except Exception as exc:
            errors.append(f"torchaudio: {describe_exception(exc)}")

        try:
            import librosa  # noqa: PLC0415

            arr, _sr = librosa.load(str(source_path), sr=target_sr, mono=True)
            arr_f = np.asarray(arr, dtype=np.float32)
            _write_pcm16_mono_wav(dest_wav, arr_f, target_sr)
            dur = round(float(arr_f.size) / float(max(1, target_sr)), 3)
            return dest_wav, {
                "converted_to_wav": True,
                "skipped_bad_packets": 0,
                "total_packets": 0,
                "recovered_duration_sec": dur,
                "warning": "",
                "reason": "transcoded_librosa",
            }
        except Exception as exc:
            errors.append(f"librosa: {describe_exception(exc)}")

    with contextlib.suppress(OSError):
        dest_wav.unlink(missing_ok=True)
    detail = "; ".join(errors)
    from openvts_live.storage import audio_decoder as audio_decoder_mod

    if av_hard_reject is not None:
        if av_hard_reject.startswith("no_audio_stream:"):
            raise audio_decoder_mod.AudioFileDecodeError(
                suffix=source_path.suffix,
                source_name=source_path.name,
                technical_detail=detail,
                user_message="该文件不包含可用音轨，请更换包含语音的音频文件。",
                code="no_audio",
            )
        if av_hard_reject.startswith("silent_audio:"):
            raise audio_decoder_mod.AudioFileDecodeError(
                suffix=source_path.suffix,
                source_name=source_path.name,
                technical_detail=detail,
                user_message="该音频文件没有有效声音（全静音或无有效采样），请更换素材。",
                code="no_audio",
            )
        reason_text = av_hard_reject.split(":", 1)[1].strip() if ":" in av_hard_reject else ""
        raise audio_decoder_mod.AudioFileDecodeError(
            suffix=source_path.suffix,
            source_name=source_path.name,
            technical_detail=detail,
            user_message=(
                f"无法恢复该音频文件：{reason_text}。请确认文件完整后重试或改用 WAV。"
                if reason_text
                else "该音频文件已严重损坏，无法恢复出有效音频，请更换素材或改用 WAV。"
            ),
            code="file_corrupt",
        )

    decoder_status = audio_decoder_mod.probe_audio_decoder()
    if not decoder_status.ready:
        probe_detail = (
            f"decoder: {decoder_status.error}" if decoder_status.error else ""
        )
        technical = "; ".join(part for part in (detail, probe_detail) if part)
        raise audio_decoder_mod.AudioDecoderUnavailableError(
            suffix=source_path.suffix,
            source_name=source_path.name,
            technical_detail=technical,
            decoder_error=decoder_status.error,
        )
    raise audio_decoder_mod.AudioFileDecodeError(
        suffix=source_path.suffix,
        source_name=source_path.name,
        technical_detail=detail,
    )


def transcode_audio_to_wav(
    source_path: Path,
    dest_wav: Path,
    target_sr: int = 24000,
) -> Path:
    """Decode non-WAV / pseudo-WAV / stereo reference audio to mono 24 kHz PCM .wav."""
    out_path, report = transcode_audio_to_wav_with_report(
        source_path, dest_wav, target_sr=target_sr
    )
    _LAST_TRANSCODE_REPORT.value = (str(dest_wav), dict(report or {}))
    return out_path


def is_valid_transcoded_wav(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        file_size = int(path.stat().st_size)
        if file_size <= 44:
            return False
        with wave.open(str(path), "rb") as wf:
            nchannels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            framerate = int(wf.getframerate())
            nframes = int(wf.getnframes())
            comptype = str(wf.getcomptype())
        return (
            nchannels == 1
            and sampwidth == 2
            and framerate == 24000
            and nframes > 0
            and comptype == "NONE"
            and file_size >= 44 + nframes * nchannels * sampwidth
        )
    except Exception:
        return False


def _decode_with_project_transcoder(
    source_path: Path,
    target_sr: int,
    work_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_wav = work_dir / f".decode_{uuid.uuid4().hex}.wav"
    _LAST_TRANSCODE_REPORT.value = None
    try:
        transcode_audio_to_wav(
            source_path,
            temp_wav,
            target_sr=target_sr,
        )
        captured = getattr(_LAST_TRANSCODE_REPORT, "value", None)
        if isinstance(captured, tuple) and len(captured) == 2 and captured[0] == str(temp_wav):
            report = dict(captured[1] or {})
        else:
            report = {
                "converted_to_wav": True,
                "skipped_bad_packets": 0,
                "total_packets": 0,
                "recovered_duration_sec": 0.0,
                "warning": "",
                "reason": "transcoded_override",
            }
        return _read_pcm_wav_samples(temp_wav, target_sr), report
    finally:
        _LAST_TRANSCODE_REPORT.value = None
        with contextlib.suppress(OSError):
            temp_wav.unlink(missing_ok=True)


def decode_reference_audio_with_info(
    source_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    work_dir: str | Path | None = None,
    cancelled: CancelCheck | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode an audio file into mono float32 samples at ``target_sr`` plus recovery metadata."""
    source = Path(source_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"参考音频文件不存在：{source}")
    _raise_if_cancelled(cancelled)
    scratch_dir = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir())
    info: dict[str, Any] = {
        "converted_to_wav": False,
        "skipped_bad_packets": 0,
        "total_packets": 0,
        "recovered_duration_sec": 0.0,
        "warning": "",
        "reason": "",
    }
    if source.suffix.lower() == ".wav":
        try:
            samples = _read_pcm_wav_samples(source, target_sr)
        except Exception:
            samples, info = _decode_with_project_transcoder(source, target_sr, scratch_dir)
    else:
        samples, info = _decode_with_project_transcoder(source, target_sr, scratch_dir)
    _raise_if_cancelled(cancelled)
    if samples.size == 0:
        raise ValueError(f"参考音频为空：{source.name}")
    cleaned = np.nan_to_num(
        np.asarray(samples, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=1.0,
        neginf=-1.0,
    )
    if not info.get("recovered_duration_sec"):
        info["recovered_duration_sec"] = round(float(cleaned.size) / float(max(1, target_sr)), 3)
    return cleaned, info


def decode_reference_audio(
    source_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    work_dir: str | Path | None = None,
    cancelled: CancelCheck | None = None,
) -> np.ndarray:
    """Decode an audio file into mono float32 samples at ``target_sr``."""
    samples, _info = decode_reference_audio_with_info(
        source_path,
        target_sr=target_sr,
        work_dir=work_dir,
        cancelled=cancelled,
    )
    return samples


def load_denoise_callable() -> DenoiseCallable:
    """Lazily import the denoise implementation supplied by ``openvts_live.tts.denoise``."""
    with _DENOISE_IMPORT_LOCK:
        try:
            from openvts_live.tts import denoise as denoise_module
        except Exception as exc:
            raise RuntimeError("降噪模块不可用，请重试或改用原文件") from exc
        processor = getattr(denoise_module, "denoise", None)
        if not callable(processor):
            raise RuntimeError("降噪模块不可用：缺少 denoise 函数")
        return processor


def _normalize_denoised(samples: Any) -> np.ndarray:
    if samples is None:
        raise RuntimeError("降噪处理没有返回音频数据")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise RuntimeError("降噪处理返回了空音频")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def _run_denoiser(
    denoiser: DenoiseCallable,
    samples: np.ndarray,
    *,
    base_offset: float,
    span: float,
    total_files: int,
    file_index: int,
    progress: ProgressCallback | None,
    cancelled: CancelCheck | None,
) -> np.ndarray:
    last_percent = -1

    def _on_progress(value: Any) -> None:
        nonlocal last_percent
        _raise_if_cancelled(cancelled)
        try:
            frac = float(value)
        except (TypeError, ValueError):
            return
        frac = max(0.0, min(1.0, frac))
        percent = int(round(frac * 100.0))
        if percent == last_percent and percent not in (0, 100):
            return
        last_percent = percent
        overall = (file_index + base_offset + span * frac) / float(total_files)
        _notify(
            progress,
            "denoise",
            overall,
            f"片段 {file_index + 1}/{total_files} 降噪处理",
        )

    result = denoiser(
        samples,
        TARGET_SAMPLE_RATE,
        progress=_on_progress,
        cancelled=cancelled,
    )
    _raise_if_cancelled(cancelled)
    return _normalize_denoised(result)


def write_pcm16_mono_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    dest = Path(path)
    arr = _normalize_denoised(samples)
    pcm16 = (arr * 32767.0).astype("<i2")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest.with_name(f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with wave.open(str(temp_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(int(sample_rate))
            handle.writeframes(pcm16.tobytes())
        os.replace(temp_path, dest)
    finally:
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
    return dest


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def process_reference_track_with_report(
    source_paths: Sequence[str | Path],
    cache_dir: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
    denoiser: DenoiseCallable | None = None,
) -> tuple[list[Path], list[str]]:
    """Decode, denoise, and cache every reference file for one track, returning warnings."""
    sources = [Path(raw).expanduser() for raw in source_paths if str(raw).strip()]
    if not sources:
        raise ValueError("没有可处理的参考音频")
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    total = len(sources)
    outputs: list[Path] = []
    warnings: list[str] = []
    seen_warnings: set[str] = set()
    processor = denoiser

    def _add_warning(text: str) -> None:
        cleaned = str(text or "").strip()
        if cleaned and cleaned not in seen_warnings:
            seen_warnings.add(cleaned)
            warnings.append(cleaned)

    for index, source in enumerate(sources):
        _raise_if_cancelled(cancelled)
        if not source.is_file():
            raise FileNotFoundError(f"参考音频文件不存在：{source}")
        signature_before = _file_signature(source)
        digest = file_sha256(source)
        _raise_if_cancelled(cancelled)
        cached = find_cached_output(source, target_dir, source_hash=digest)
        if cached is not None:
            meta = _read_cache_decode_meta(cached, expected_sha256=digest)
            cached_warning = str(meta.get("warning") or "").strip()
            if cached_warning:
                _add_warning(cached_warning)
            detail = f"片段 {index + 1}/{total} 复用已有降噪缓存"
            if cached_warning:
                detail = f"{detail} · ⚠ {cached_warning}"
            _notify(
                progress,
                "cache",
                (index + 1) / float(total),
                detail,
            )
            outputs.append(cached)
            continue

        _notify(
            progress,
            "decode",
            None,
            f"片段 {index + 1}/{total} 解码参考音频",
        )
        samples, decode_info = decode_reference_audio_with_info(
            source,
            work_dir=target_dir,
            cancelled=cancelled,
        )
        decode_warning = str(decode_info.get("warning") or "").strip()
        if decode_warning:
            _add_warning(decode_warning)
            _notify(
                progress,
                "decode",
                None,
                f"片段 {index + 1}/{total}：{decode_warning}",
            )
        _raise_if_cancelled(cancelled)
        if _file_signature(source) != signature_before:
            raise RuntimeError("参考音频在降噪过程中被修改，请重试")
        if processor is None:
            processor = load_denoise_callable()
        _notify(
            progress,
            "denoise",
            (index + 0.15) / float(total),
            f"片段 {index + 1}/{total} 准备降噪",
        )
        denoised = _run_denoiser(
            processor,
            samples,
            base_offset=0.15,
            span=0.75,
            total_files=total,
            file_index=index,
            progress=progress,
            cancelled=cancelled,
        )
        _raise_if_cancelled(cancelled)
        if _file_signature(source) != signature_before:
            raise RuntimeError("参考音频在降噪过程中被修改，请重试")
        output = cache_output_path(source, target_dir, source_hash=digest)
        _notify(
            progress,
            "write",
            (index + 0.92) / float(total),
            f"片段 {index + 1}/{total} 写入 24kHz WAV",
        )
        write_pcm16_mono_wav(output, denoised, TARGET_SAMPLE_RATE)
        meta_to_save = dict(decode_info)
        meta_to_save["source_sha256"] = digest
        _write_cache_decode_meta(output, meta_to_save)
        _raise_if_cancelled(cancelled)
        outputs.append(output)
        done_detail = f"片段 {index + 1}/{total} 降噪完成"
        if decode_warning:
            done_detail = f"{done_detail} · ⚠ {decode_warning}"
        _notify(
            progress,
            "done",
            (index + 1) / float(total),
            done_detail,
        )

    _notify(progress, "done", 1.0, "参考音频降噪完成")
    return outputs, warnings


def process_reference_track(
    source_paths: Sequence[str | Path],
    cache_dir: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
    denoiser: DenoiseCallable | None = None,
    warnings_out: list[str] | None = None,
) -> list[Path]:
    """Decode, denoise, and cache every reference file for one track."""
    outputs, warnings = process_reference_track_with_report(
        source_paths,
        cache_dir,
        progress=progress,
        cancelled=cancelled,
        denoiser=denoiser,
    )
    if warnings_out is not None:
        warnings_out.extend(warnings)
    return outputs


def resolve_voice_pack_paths(pack: VoicePack, cache_dir: str | Path) -> VoicePack:
    """Return a copy whose denoise-enabled file tracks point at valid cache WAVs."""
    target_dir = Path(cache_dir)
    changed = False
    resolved_tracks: list[VoiceTrack] = []
    for track in pack.tracks:
        if track.source_type != VoiceTrackSourceType.FILES:
            resolved_tracks.append(track)
            continue
        sources = track_source_paths(track)
        if bool(getattr(track, "denoise", True)):
            effective: list[str] = []
            for raw in sources:
                cached = find_cached_output(raw, target_dir)
                effective.append(str(cached) if cached is not None else raw)
        else:
            effective = list(sources)
        updates = {
            "file_paths": effective,
            "original_file_paths": sources,
        }
        if updates["file_paths"] != list(track.file_paths) or (
            updates["original_file_paths"] != list(track.original_file_paths)
        ):
            changed = True
            resolved_tracks.append(track.model_copy(update=updates))
        else:
            resolved_tracks.append(track)
    return pack.model_copy(update={"tracks": resolved_tracks}) if changed else pack


__all__ = [
    "CACHE_FORMAT_VERSION",
    "LEGACY_CACHE_FORMAT_VERSIONS",
    "TARGET_SAMPLE_RATE",
    "cache_dir_for_repository",
    "cache_output_path",
    "decode_reference_audio",
    "decode_reference_audio_with_info",
    "file_sha256",
    "find_cached_output",
    "is_valid_cached_wav",
    "load_denoise_callable",
    "process_reference_track",
    "process_reference_track_with_report",
    "reference_cache_dir",
    "resolve_voice_pack_paths",
    "stereo_to_mono_safe",
    "track_source_paths",
    "write_pcm16_mono_wav",
]

