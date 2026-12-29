"""Per-track reference audio preparation: decode, denoise, cache, and path resolution."""

from __future__ import annotations

import contextlib
import hashlib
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

TARGET_SAMPLE_RATE = 24000
CACHE_FORMAT_VERSION = "v2"
LEGACY_CACHE_FORMAT_VERSIONS: tuple[str, ...] = ("v1",)
REFERENCE_CACHE_PARTS: tuple[str, ...] = ("cache", "reference_denoise")
_STEREO_ALIGNED_CORR_THRESHOLD = 0.95

ProgressCallback = Callable[[str, float | None, str], None]
CancelCheck = Callable[[], bool]
DenoiseCallable = Callable[..., Any]

_DENOISE_IMPORT_LOCK = threading.Lock()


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
        if not cached.is_file() or cached.stat().st_size <= 44:
            return False
        with wave.open(str(cached), "rb") as handle:
            return (
                handle.getnchannels() == 1
                and handle.getsampwidth() == 2
                and handle.getframerate() == TARGET_SAMPLE_RATE
                and handle.getnframes() > 0
            )
    except Exception:
        return False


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


def _decode_with_project_transcoder(
    source_path: Path,
    target_sr: int,
    work_dir: Path,
) -> np.ndarray:
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    work_dir.mkdir(parents=True, exist_ok=True)
    temp_wav = work_dir / f".decode_{uuid.uuid4().hex}.wav"
    try:
        OpenVoiceMixerTTSEngine._transcode_audio_to_wav(
            source_path,
            temp_wav,
            target_sr=target_sr,
        )
        return _read_pcm_wav_samples(temp_wav, target_sr)
    finally:
        with contextlib.suppress(OSError):
            temp_wav.unlink(missing_ok=True)


def decode_reference_audio(
    source_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
    work_dir: str | Path | None = None,
    cancelled: CancelCheck | None = None,
) -> np.ndarray:
    """Decode an audio file into mono float32 samples at ``target_sr``."""
    source = Path(source_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"参考音频文件不存在：{source}")
    _raise_if_cancelled(cancelled)
    scratch_dir = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir())
    if source.suffix.lower() == ".wav":
        try:
            samples = _read_pcm_wav_samples(source, target_sr)
        except Exception:
            samples = _decode_with_project_transcoder(source, target_sr, scratch_dir)
    else:
        samples = _decode_with_project_transcoder(source, target_sr, scratch_dir)
    _raise_if_cancelled(cancelled)
    if samples.size == 0:
        raise ValueError(f"参考音频为空：{source.name}")
    return np.nan_to_num(
        np.asarray(samples, dtype=np.float32).reshape(-1),
        nan=0.0,
        posinf=1.0,
        neginf=-1.0,
    )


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


def process_reference_track(
    source_paths: Sequence[str | Path],
    cache_dir: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
    denoiser: DenoiseCallable | None = None,
) -> list[Path]:
    """Decode, denoise, and cache every reference file for one track."""
    sources = [Path(raw).expanduser() for raw in source_paths if str(raw).strip()]
    if not sources:
        raise ValueError("没有可处理的参考音频")
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    total = len(sources)
    outputs: list[Path] = []
    processor = denoiser

    for index, source in enumerate(sources):
        _raise_if_cancelled(cancelled)
        if not source.is_file():
            raise FileNotFoundError(f"参考音频文件不存在：{source}")
        signature_before = _file_signature(source)
        digest = file_sha256(source)
        _raise_if_cancelled(cancelled)
        cached = find_cached_output(source, target_dir, source_hash=digest)
        if cached is not None:
            _notify(
                progress,
                "cache",
                (index + 1) / float(total),
                f"片段 {index + 1}/{total} 复用已有降噪缓存",
            )
            outputs.append(cached)
            continue

        _notify(
            progress,
            "decode",
            None,
            f"片段 {index + 1}/{total} 解码参考音频",
        )
        samples = decode_reference_audio(
            source,
            work_dir=target_dir,
            cancelled=cancelled,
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
        _raise_if_cancelled(cancelled)
        outputs.append(output)
        _notify(
            progress,
            "done",
            (index + 1) / float(total),
            f"片段 {index + 1}/{total} 降噪完成",
        )

    _notify(progress, "done", 1.0, "参考音频降噪完成")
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
    "file_sha256",
    "find_cached_output",
    "is_valid_cached_wav",
    "load_denoise_callable",
    "process_reference_track",
    "reference_cache_dir",
    "resolve_voice_pack_paths",
    "stereo_to_mono_safe",
    "track_source_paths",
    "write_pcm16_mono_wav",
]

