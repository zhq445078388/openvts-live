"""Self-contained per-voice preset bundle helpers (originals, effective WAVs, features).

Each saved voice pack owns an independently movable directory under
``<data_dir>/voices/<voice_id>/``:
- ``manifest.json`` — sanitized VoicePack metadata using relative bundle paths only
- ``originals/<sha256><ext>`` — exact raw source bytes (incl. pseudo-WAV containers)
- ``effective/<sha256>.wav`` — per-track effective 24 kHz mono reference WAVs
- ``features/<feature_id>.ovts_voice.npz`` — confirmed engine frozen features

Pure standard library (zero ``torch`` / ``pickle`` / PySide6 dependencies).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import math
import os
import re
import shutil
import tempfile
import threading
import wave
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

VOICE_BUNDLE_SUBDIRS: tuple[str, ...] = ("originals", "effective", "anchors", "features", "vectors")
MANAGED_MEDIA_DIR_PARTS: tuple[str, ...] = ("voices", "_media")
PORTABLE_VOICEPACK_FORMAT_VERSION = 3
MAX_PORTABLE_BUNDLE_BYTES = 64 * 1024 * 1024
MAX_PORTABLE_FILE_BYTES = 50 * 1024 * 1024
MAX_PORTABLE_B64_BYTES = ((MAX_PORTABLE_BUNDLE_BYTES + 2) // 3) * 4
MAX_PORTABLE_META_BYTES = 10 * 1024 * 1024
# Encoded JSON/YAML text cap aligned with MAX_PORTABLE_BUNDLE_BYTES after Base64 expansion.
MAX_PORTABLE_TEXT_FILE_BYTES = MAX_PORTABLE_B64_BYTES + MAX_PORTABLE_META_BYTES
MAX_BUNDLE_ENTRIES = 64

_SAFE_BLOB_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_FEATURE_FILE_RE = re.compile(r"^[0-9a-f]{16,64}\.ovts_voice\.npz$")
_ALLOWED_MEDIA_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".webm"}
)
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:Users|home|tmp|var|opt|mnt)/)[^,;\n]+")


def managed_media_dir(data_dir: str | Path) -> Path:
    """Legacy shared media path helper kept for cleanup/GC compatibility."""
    return Path(data_dir).joinpath(*MANAGED_MEDIA_DIR_PARTS)


def voice_bundle_dir(voices_dir: str | Path, voice_id: str) -> Path:
    """Return ``<voices_dir>/<voice_id>`` for one self-contained voice preset."""
    return Path(voices_dir) / str(voice_id)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    return _sha256_file(Path(path))


def safe_media_ext(filename_or_ext: str) -> str:
    raw = str(filename_or_ext or "").strip().lower()
    ext = Path(raw).suffix.lower() if ("." in raw and not raw.startswith(".")) else raw
    if ext not in _ALLOWED_MEDIA_EXTS:
        raise ValueError(f"不支持的参考音频格式：{raw!r}")
    return ext


def safe_basename(raw_path: str) -> str:
    """Return a clean basename without any host directory segments."""
    raw = str(raw_path or "").strip()
    if not raw:
        return ""
    normalized = raw.replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1][:160]


def sanitize_track_summary(summary: str) -> str:
    """Ensure ``track_summary`` contains basenames only, never host absolute paths."""
    raw = str(summary or "").strip()
    if not raw:
        return ""
    return _ABS_PATH_RE.sub(lambda m: safe_basename(m.group(0)), raw)[:320]


def sanitize_icl_anchor_meta(meta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and copy a finalized ICL anchor dict, stripping any host paths."""
    if not isinstance(meta, Mapping):
        return None
    rel_raw = str(meta.get("rel_path") or "").replace("\\", "/").strip()
    if not rel_raw:
        return None
    try:
        rel_path = validate_archive_member_path(rel_raw, expected_prefix="anchors")
    except ValueError:
        return None
    ref_text = str(meta.get("ref_text") or "").strip()
    if not ref_text:
        return None
    sha256 = str(meta.get("sha256") or "").strip().lower()
    if not _SAFE_BLOB_ID_RE.match(sha256):
        return None
    ext = safe_media_ext(str(meta.get("ext") or Path(rel_path).suffix or ".wav"))
    out: dict[str, Any] = {
        "schema_version": int(meta.get("schema_version", 1) or 1),
        "anchor_kind": str(meta.get("anchor_kind") or "neutral_wav_and_text").strip()
        or "neutral_wav_and_text",
        "enabled": bool(meta.get("enabled", True)),
        "rel_path": rel_path,
        "sha256": sha256,
        "ext": ext,
        "ref_text": ref_text,
        "ref_text_sha256": str(meta.get("ref_text_sha256") or "").strip().lower()
        or _sha256_bytes(ref_text.encode("utf-8")),
        "engine_family": str(meta.get("engine_family") or "indextts25_gguf").strip()
        or "indextts25_gguf",
        "stability_mode": str(meta.get("stability_mode") or "balanced").strip().lower()
        or "balanced",
        "confirmed_at": str(meta.get("confirmed_at") or "").strip(),
    }
    if meta.get("size_bytes") is not None:
        with contextlib.suppress(TypeError, ValueError):
            out["size_bytes"] = max(0, int(meta["size_bytes"]))
    if meta.get("sample_rate") is not None:
        with contextlib.suppress(TypeError, ValueError):
            out["sample_rate"] = max(0, int(meta["sample_rate"]))
    if meta.get("duration_sec") is not None:
        with contextlib.suppress(TypeError, ValueError):
            out["duration_sec"] = round(max(0.0, float(meta["duration_sec"])), 3)
    fid = str(meta.get("feature_id") or "").strip().lower()
    if fid:
        out["feature_id"] = fid
    digest = str(meta.get("source_recipe_digest") or "").strip().lower()
    if digest:
        out["source_recipe_digest"] = digest
    anchor_recipe = str(meta.get("anchor_recipe_digest") or "").strip().lower()
    if anchor_recipe:
        out["anchor_recipe_digest"] = anchor_recipe
    if meta.get("seed") is not None:
        with contextlib.suppress(TypeError, ValueError):
            out["seed"] = int(meta["seed"])
    if meta.get("source_sample_rate") is not None:
        with contextlib.suppress(TypeError, ValueError):
            ssr = int(meta["source_sample_rate"])
            if ssr >= 8000:
                out["source_sample_rate"] = ssr
    resample_method = str(meta.get("resample_method") or "").strip()
    if resample_method:
        out["resample_method"] = resample_method[:80]
    return out


def sanitize_frozen_profile_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a ``FrozenVoiceRef`` mapping while stripping any leaked host path."""
    cleaned: dict[str, Any] = {}
    for key, value in meta.items():
        if key == "track_summary":
            cleaned[key] = sanitize_track_summary(str(value or ""))
        elif isinstance(value, str) and _ABS_PATH_RE.search(value):
            cleaned[key] = safe_basename(value)
        else:
            cleaned[key] = value
    return cleaned


def has_declared_file_tracks(voice_profile: Any | None) -> bool:
    """Return True if ``voice_profile`` declares any finite positive-weight FILES track.

    Intentionally does NOT inspect whether ``file_paths`` is populated, so
    config-only / legacy packs with empty ``file_paths`` remain distinct from
    builtin-only packs.
    """
    if voice_profile is None:
        return False
    tracks = (
        voice_profile
        if isinstance(voice_profile, (list, tuple))
        else (getattr(voice_profile, "tracks", None) or ())
    )
    for track in tracks:
        try:
            raw_weight = float(getattr(track, "weight", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(raw_weight) or raw_weight <= 0.0:
            continue
        src_type = str(getattr(track, "source_type", "") or "").strip().lower()
        if src_type in ("files", "voicetracksourcetype.files"):
            return True
    return False


def validate_neutral_pcm_wav_bytes(wav_bytes: bytes) -> tuple[int, int, float]:
    """Validate that ``wav_bytes`` is a complete, non-empty, mono PCM16 WAV.

    Rejects non-WAV payloads, truncated headers/frames, wrong channel count or
    sample width, invalid sample rate, and all-zero silent blobs before any
    preset or bundle file is modified.

    Returns ``(sample_rate, n_frames, duration_sec)``.
    """
    import io
    import wave

    import numpy as np

    if not isinstance(wav_bytes, (bytes, bytearray)) or len(wav_bytes) < 44:
        raise ValueError("定稿 ICL 音频不是有效的 WAV 文件（数据过短）。")
    payload = bytes(wav_bytes)
    if payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError("定稿 ICL 音频不是有效的 WAV 文件（缺少 RIFF/WAVE 头）。")
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            sample_rate = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            comp_type = str(wf.getcomptype() or "NONE")
            if comp_type != "NONE":
                raise ValueError(f"定稿 ICL 音频必须是未压缩 PCM WAV（当前：{comp_type}）。")
            if channels != 1:
                raise ValueError(f"定稿 ICL 音频必须是单声道 WAV（当前声道数：{channels}）。")
            if sampwidth != 2:
                raise ValueError(
                    f"定稿 ICL 音频必须是 16-bit PCM WAV（当前位宽：{sampwidth * 8} bit）。"
                )
            if sample_rate < 8000:
                raise ValueError(f"定稿 ICL 音频采样率无效（{sample_rate} Hz）。")
            if n_frames <= 0:
                raise ValueError("定稿 ICL 音频不包含任何有效采样帧。")
            expected_bytes = n_frames * channels * sampwidth
            raw = wf.readframes(n_frames)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"定稿 ICL 音频 WAV 结构损坏或已截断：{exc}") from exc

    if len(raw) != expected_bytes:
        raise ValueError(
            f"定稿 ICL 音频 WAV 数据已截断（期望 {expected_bytes} 字节，实际 {len(raw)} 字节）。"
        )
    pcm = np.frombuffer(raw, dtype="<i2")
    if pcm.size != n_frames:
        raise ValueError("定稿 ICL 音频采样数量不完整。")
    if not np.any(pcm):
        raise ValueError("定稿 ICL 音频全为静音，无法作为定稿锚点。")
    duration_sec = float(n_frames) / float(sample_rate)
    return sample_rate, n_frames, duration_sec


def is_valid_effective_wav(path: str | Path) -> bool:
    """Return True if ``path`` is a readable 24 kHz mono PCM16 WAV with intact frames."""
    try:
        target = Path(path)
        if not target.is_file() or target.is_symlink():
            return False
        file_size = int(target.stat().st_size)
        if file_size <= 44:
            return False
        with wave.open(str(target), "rb") as handle:
            nchannels = int(handle.getnchannels())
            sampwidth = int(handle.getsampwidth())
            framerate = int(handle.getframerate())
            nframes = int(handle.getnframes())
            comptype = str(handle.getcomptype())
        expected_data_bytes = nframes * nchannels * sampwidth
        return (
            framerate == 24000
            and nchannels == 1
            and sampwidth == 2
            and nframes > 0
            and comptype == "NONE"
            and file_size >= 44 + expected_data_bytes
        )
    except Exception:
        return False


_MEDIA_VERIFY_CACHE_LOCK = threading.Lock()
_MEDIA_VERIFY_CACHE: dict[tuple[Any, ...], bool] = {}
_MEDIA_VERIFY_CACHE_MAX = 512


def clear_bundle_media_cache() -> None:
    """Clear the in-memory bundle media stat verification cache."""
    with _MEDIA_VERIFY_CACHE_LOCK:
        _MEDIA_VERIFY_CACHE.clear()


def _media_stat_cache_key(
    rel_key: str,
    expected_sha: str,
    st: os.stat_result,
    *,
    effective_wav_check: bool = False,
) -> tuple[Any, ...]:
    return (
        os.path.normcase(rel_key),
        expected_sha,
        int(st.st_size),
        int(st.st_mtime_ns),
        int(getattr(st, "st_dev", 0)),
        int(getattr(st, "st_ino", 0)),
        effective_wav_check,
    )


def verify_effective_denoised_media(
    bundle_dir: str | Path,
    entry: Mapping[str, Any],
    *,
    use_stat_cache: bool = False,
) -> Path | None:
    """Return the verified path only if ``entry`` is a denoised 24 kHz mono PCM16 WAV."""
    if not isinstance(entry, Mapping):
        return None
    if str(entry.get("role") or "").strip().lower() != "effective":
        return None
    if not bool(entry.get("denoise_applied", False)):
        return None
    verified = verify_bundle_media(bundle_dir, entry, use_stat_cache=use_stat_cache)
    if verified is None:
        return None
    if use_stat_cache:
        try:
            st = verified.stat()
            wkey = _media_stat_cache_key(
                str(entry.get("rel_path") or verified.name),
                str(entry.get("sha256") or entry.get("blob_id") or "").strip().lower(),
                st,
                effective_wav_check=True,
            )
            with _MEDIA_VERIFY_CACHE_LOCK:
                if _MEDIA_VERIFY_CACHE.get(wkey) is True:
                    return verified
        except OSError:
            return None
        ok = is_valid_effective_wav(verified)
        if ok:
            with _MEDIA_VERIFY_CACHE_LOCK:
                if len(_MEDIA_VERIFY_CACHE) >= _MEDIA_VERIFY_CACHE_MAX:
                    _MEDIA_VERIFY_CACHE.clear()
                _MEDIA_VERIFY_CACHE[wkey] = True
        return verified if ok else None
    if not is_valid_effective_wav(verified):
        return None
    return verified


def _inspect_wav_meta(path: Path) -> tuple[int, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            return int(handle.getframerate()), int(handle.getnchannels())
    except Exception:
        return 0, 0


def _atomic_write_bytes(dest: Path, data: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _role_subdir(role: str) -> str:
    if role == "effective":
        return "effective"
    if role == "anchor":
        return "anchors"
    return "originals"


def bundle_rel_path(role: str, blob_id: str, ext: str) -> str:
    clean_id = str(blob_id or "").strip().lower()
    if not _SAFE_BLOB_ID_RE.match(clean_id):
        raise ValueError(f"非法的托管音频 ID：{blob_id!r}")
    clean_ext = safe_media_ext(ext)
    return f"{_role_subdir(role)}/{clean_id}{clean_ext}"


def validate_archive_member_path(raw_path: str, *, expected_prefix: str = "") -> str:
    """Validate a safe relative bundle/archive path (rejects traversal/absolute paths)."""
    raw = str(raw_path or "")
    if not raw or "\x00" in raw or "\\" in raw or ":" in raw:
        raise ValueError(f"导出包包含非法文件路径：{raw_path!r}")
    if raw.startswith("/") or ".." in raw.split("/"):
        raise ValueError(f"导出包包含越界文件路径：{raw_path!r}")
    parts = raw.split("/")
    if len(parts) == 3 and parts[0] == "vectors":
        if expected_prefix and expected_prefix != "vectors":
            raise ValueError(f"导出包文件路径不在允许范围内：{raw_path!r}")
        from openvts_live.storage.voice_vectors import validate_vector_rel_path

        return validate_vector_rel_path(raw)
    if len(parts) != 2 or not parts[1]:
        raise ValueError(f"导出包文件路径层级无效：{raw_path!r}")
    prefix, name = parts[0], parts[1]
    allowed_prefixes = {expected_prefix} if expected_prefix else set(VOICE_BUNDLE_SUBDIRS) | {
        "media"
    }
    if prefix not in allowed_prefixes:
        raise ValueError(f"导出包文件路径不在允许范围内：{raw_path!r}")
    if prefix in ("originals", "effective", "media"):
        stem, dot, ext = name.partition(".")
        if not dot or not _SAFE_BLOB_ID_RE.match(stem.lower()):
            raise ValueError(f"导出包音频文件名无效：{name!r}")
        safe_media_ext(f".{ext.lower()}")
    elif prefix == "features" and not _SAFE_FEATURE_FILE_RE.match(name.lower()):
        raise ValueError(f"导出包特征文件名无效：{name!r}")
    return f"{prefix}/{name}"


def store_bundle_media_bytes_atomic(
    bundle_dir: str | Path,
    payload: bytes,
    *,
    role: str,
    ext: str,
    expected_sha256: str | None = None,
    source_name: str = "",
    denoise_applied: bool = False,
    source_sha256: str = "",
    slot_index: int | None = None,
) -> tuple[dict[str, Any], Path]:
    """Atomically store (or deduplicate-reuse) verified audio bytes inside ``bundle_dir``."""
    if role not in ("original", "effective", "anchor"):
        raise ValueError(f"未知的音频角色：{role!r}")
    if not payload:
        raise ValueError("参考音频内容为空。")
    if len(payload) > MAX_PORTABLE_FILE_BYTES:
        raise ValueError(
            f"参考音频过大（{len(payload)} 字节，超过上限 {MAX_PORTABLE_FILE_BYTES} 字节）。"
        )
    clean_ext = safe_media_ext(ext)
    digest = _sha256_bytes(payload)
    if expected_sha256 and digest != str(expected_sha256).strip().lower():
        raise ValueError("参考音频完整性校验失败（SHA-256 不匹配）。")
    rel = bundle_rel_path(role, digest, clean_ext)
    dest = Path(bundle_dir) / rel
    reused = False
    if dest.is_file() and not dest.is_symlink():
        try:
            if _sha256_file(dest) == digest:
                reused = True
        except OSError:
            reused = False
    if not reused:
        _atomic_write_bytes(dest, payload)
        if _sha256_file(dest) != digest:
            with contextlib.suppress(OSError):
                dest.unlink(missing_ok=True)
            raise ValueError("参考音频写入后校验失败。")
    sr, ch = _inspect_wav_meta(dest) if clean_ext == ".wav" else (0, 0)
    entry: dict[str, Any] = {
        "blob_id": digest,
        "ext": clean_ext,
        "sha256": digest,
        "size_bytes": len(payload),
        "role": role,
        "rel_path": rel,
        "source_name": safe_basename(source_name),
        "denoise_applied": bool(denoise_applied),
        "source_sha256": str(source_sha256 or (digest if role == "original" else "")).lower(),
        "sample_rate": sr,
        "channels": ch,
    }
    if slot_index is not None:
        entry["slot_index"] = max(0, int(slot_index))
    return entry, dest


def store_bundle_media_atomic(
    bundle_dir: str | Path,
    src_path: str | Path,
    *,
    role: str,
    source_name: str = "",
    denoise_applied: bool = False,
    source_sha256: str = "",
    slot_index: int | None = None,
) -> tuple[dict[str, Any], Path]:
    source = Path(src_path)
    if not source.is_file():
        raise FileNotFoundError(f"参考音频文件不存在：{safe_basename(str(source))}")
    size = source.stat().st_size
    if size <= 0:
        raise ValueError("参考音频文件为空。")
    if size > MAX_PORTABLE_FILE_BYTES:
        raise ValueError(
            f"参考音频过大（{size} 字节，超过上限 {MAX_PORTABLE_FILE_BYTES} 字节）。"
        )
    ext = safe_media_ext(source.suffix)
    return store_bundle_media_bytes_atomic(
        bundle_dir,
        source.read_bytes(),
        role=role,
        ext=ext,
        source_name=source_name or source.name,
        denoise_applied=denoise_applied,
        source_sha256=source_sha256,
        slot_index=slot_index,
    )


def verify_bundle_media(
    bundle_dir: str | Path,
    entry: Mapping[str, Any],
    *,
    use_stat_cache: bool = False,
) -> Path | None:
    """Return the verified path for one ``managed_media`` entry inside ``bundle_dir``."""
    if not isinstance(entry, Mapping):
        return None
    blob_id = str(entry.get("blob_id") or entry.get("sha256") or "").strip().lower()
    ext = str(entry.get("ext") or "").strip().lower()
    role = str(entry.get("role") or "effective").strip().lower()
    if role not in ("original", "effective"):
        role = "effective"
    rel_raw = str(entry.get("rel_path") or "").strip()
    try:
        rel = (
            validate_archive_member_path(rel_raw)
            if rel_raw
            else bundle_rel_path(role, blob_id, ext)
        )
    except ValueError:
        return None
    path = Path(bundle_dir) / rel
    if not path.is_file() or path.is_symlink():
        return None
    expected_sha = str(entry.get("sha256") or blob_id).strip().lower()
    expected_size = entry.get("size_bytes")
    try:
        st = path.stat()
        if expected_size is not None and int(expected_size) != st.st_size:
            return None
        ckey: tuple[Any, ...] | None = None
        if use_stat_cache:
            ckey = _media_stat_cache_key(
                str(rel).replace("\\", "/"), expected_sha, st, effective_wav_check=False
            )
            with _MEDIA_VERIFY_CACHE_LOCK:
                if _MEDIA_VERIFY_CACHE.get(ckey) is True:
                    return path
        if _sha256_file(path) != expected_sha:
            return None
        if ckey is not None:
            with _MEDIA_VERIFY_CACHE_LOCK:
                if len(_MEDIA_VERIFY_CACHE) >= _MEDIA_VERIFY_CACHE_MAX:
                    _MEDIA_VERIFY_CACHE.clear()
                _MEDIA_VERIFY_CACHE[ckey] = True
    except (OSError, ValueError, TypeError):
        return None
    return path


def sanitize_managed_media_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean transferable copy of a ``managed_media`` entry (zero host paths)."""
    blob_id = str(entry.get("blob_id") or entry.get("sha256") or "").strip().lower()
    if not _SAFE_BLOB_ID_RE.match(blob_id):
        raise ValueError(f"非法的托管音频 ID：{blob_id!r}")
    ext = safe_media_ext(str(entry.get("ext") or ""))
    expected_sha = str(entry.get("sha256") or blob_id).strip().lower()
    if not _SAFE_BLOB_ID_RE.match(expected_sha):
        raise ValueError(f"非法的托管音频 SHA-256：{expected_sha!r}")
    role = str(entry.get("role") or "effective").strip().lower()
    if role not in ("original", "effective"):
        role = "effective"
    rel_raw = str(entry.get("rel_path") or "").strip()
    rel = (
        validate_archive_member_path(rel_raw)
        if rel_raw
        else bundle_rel_path(role, blob_id, ext)
    )
    size_bytes = int(entry.get("size_bytes", 0) or 0)
    if size_bytes < 0 or size_bytes > MAX_PORTABLE_FILE_BYTES:
        raise ValueError("托管音频大小字段无效。")
    sanitized = {
        "blob_id": blob_id,
        "ext": ext,
        "sha256": expected_sha,
        "size_bytes": size_bytes,
        "role": role,
        "rel_path": rel,
        "source_name": safe_basename(str(entry.get("source_name") or "")),
        "denoise_applied": bool(entry.get("denoise_applied", False)),
        "source_sha256": str(entry.get("source_sha256") or "").strip().lower(),
        "sample_rate": max(0, int(entry.get("sample_rate", 0) or 0)),
        "channels": max(0, int(entry.get("channels", 0) or 0)),
    }
    raw_slot = entry.get("slot_index")
    if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) and raw_slot >= 0:
        sanitized["slot_index"] = int(raw_slot)
    return sanitized


def copy_or_hardlink_file(src: Path, dst: Path) -> Path:
    """Link or atomically copy ``src`` to ``dst`` without leaving partial files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not dst.is_symlink():
        try:
            if dst.stat().st_size == src.stat().st_size and _sha256_file(dst) == _sha256_file(src):
                return dst
        except OSError:
            pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            tmp_path.unlink(missing_ok=True)
            os.link(src, tmp_path)
        except OSError:
            shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def copy_voice_bundle_dir(src_dir: Path, dst_dir: Path) -> None:
    """Copy/hardlink all verified contents of one voice bundle directory into another."""
    if not src_dir.is_dir() or src_dir.is_symlink():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for sub in VOICE_BUNDLE_SUBDIRS:
        sub_src = src_dir / sub
        if not sub_src.is_dir() or sub_src.is_symlink():
            continue
        sub_dst = dst_dir / sub
        for entry in sorted(sub_src.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            copy_or_hardlink_file(entry, sub_dst / entry.name)


def remove_voice_bundle_dir(bundle_dir: Path) -> None:
    """Safely remove one voice preset directory without following symlinks."""
    if not bundle_dir.exists() or bundle_dir.is_symlink() or not bundle_dir.is_dir():
        return
    shutil.rmtree(bundle_dir, ignore_errors=True)


def gc_orphan_bundle_files(
    bundle_dir: str | Path,
    referenced_rel_paths: Iterable[str],
    referenced_feature_ids: Iterable[str],
    referenced_vector_rel_paths: Iterable[str] = (),
) -> list[Path]:
    """Remove unreferenced files inside one voice bundle's ``originals/effective/features``."""
    root = Path(bundle_dir)
    if not root.is_dir() or root.is_symlink():
        return []
    keep_rels = {str(r).replace("\\", "/").lower() for r in referenced_rel_paths if r}
    keep_fids = {str(f).strip().lower() for f in referenced_feature_ids if f}
    removed: list[Path] = []
    for sub in ("originals", "effective", "anchors"):
        sub_dir = root / sub
        if not sub_dir.is_dir() or sub_dir.is_symlink():
            continue
        for entry in sorted(sub_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            rel = f"{sub}/{entry.name}".lower()
            if rel in keep_rels:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()
                removed.append(entry)
    feat_dir = root / "features"
    if feat_dir.is_dir() and not feat_dir.is_symlink():
        for entry in sorted(feat_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            if not entry.name.lower().endswith(".ovts_voice.npz"):
                continue
            fid = entry.name[: -len(".ovts_voice.npz")].lower()
            if fid in keep_fids:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()
                removed.append(entry)
    from openvts_live.storage.voice_vectors import gc_orphan_vector_files

    removed.extend(gc_orphan_vector_files(root, referenced_vector_rel_paths))
    return removed


def encode_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decode_b64_checked(raw: Any, *, max_bytes: int = MAX_PORTABLE_FILE_BYTES) -> bytes:
    if not isinstance(raw, str) or not raw:
        raise ValueError("内嵌资源数据无效。")
    if len(raw) > ((max_bytes + 2) // 3) * 4 + 16:
        raise ValueError("内嵌资源大小超过安全上限。")
    try:
        decoded = base64.b64decode(raw.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("内嵌资源 Base64 格式无效。") from exc
    if len(decoded) > max_bytes:
        raise ValueError("内嵌资源解码后大小超过安全上限。")
    return decoded


__all__ = [
    "MANAGED_MEDIA_DIR_PARTS",
    "MAX_BUNDLE_ENTRIES",
    "MAX_PORTABLE_B64_BYTES",
    "MAX_PORTABLE_BUNDLE_BYTES",
    "MAX_PORTABLE_FILE_BYTES",
    "MAX_PORTABLE_META_BYTES",
    "MAX_PORTABLE_TEXT_FILE_BYTES",
    "PORTABLE_VOICEPACK_FORMAT_VERSION",
    "VOICE_BUNDLE_SUBDIRS",
    "bundle_rel_path",
    "copy_or_hardlink_file",
    "copy_voice_bundle_dir",
    "decode_b64_checked",
    "encode_b64",
    "file_sha256",
    "gc_orphan_bundle_files",
    "has_declared_file_tracks",
    "is_valid_effective_wav",
    "managed_media_dir",
    "remove_voice_bundle_dir",
    "safe_basename",
    "safe_media_ext",
    "sanitize_frozen_profile_meta",
    "sanitize_icl_anchor_meta",
    "sanitize_managed_media_entry",
    "sanitize_track_summary",
    "store_bundle_media_atomic",
    "store_bundle_media_bytes_atomic",
    "validate_archive_member_path",
    "validate_neutral_pcm_wav_bytes",
    "verify_bundle_media",
    "verify_effective_denoised_media",
    "voice_bundle_dir",
]
