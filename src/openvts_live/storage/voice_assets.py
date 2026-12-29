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
import wave
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

VOICE_BUNDLE_SUBDIRS: tuple[str, ...] = ("originals", "effective", "features")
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


def is_valid_effective_wav(path: str | Path) -> bool:
    """Return True if ``path`` is a readable 24 kHz mono PCM16 WAV with non-empty frames."""
    try:
        target = Path(path)
        if not target.is_file() or target.is_symlink():
            return False
        with wave.open(str(target), "rb") as handle:
            return (
                int(handle.getframerate()) == 24000
                and int(handle.getnchannels()) == 1
                and int(handle.getsampwidth()) == 2
                and int(handle.getnframes()) > 0
                and str(handle.getcomptype()) == "NONE"
            )
    except Exception:
        return False


def verify_effective_denoised_media(
    bundle_dir: str | Path, entry: Mapping[str, Any]
) -> Path | None:
    """Return the verified path only if ``entry`` is a denoised 24 kHz mono PCM16 WAV."""
    if not isinstance(entry, Mapping):
        return None
    if str(entry.get("role") or "").strip().lower() != "effective":
        return None
    if not bool(entry.get("denoise_applied", False)):
        return None
    verified = verify_bundle_media(bundle_dir, entry)
    if verified is None or not is_valid_effective_wav(verified):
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
    return "effective" if role == "effective" else "originals"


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
    if role not in ("original", "effective"):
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


def verify_bundle_media(bundle_dir: str | Path, entry: Mapping[str, Any]) -> Path | None:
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
        if expected_size is not None and int(expected_size) != path.stat().st_size:
            return None
        if _sha256_file(path) != expected_sha:
            return None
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
) -> list[Path]:
    """Remove unreferenced files inside one voice bundle's ``originals/effective/features``."""
    root = Path(bundle_dir)
    if not root.is_dir() or root.is_symlink():
        return []
    keep_rels = {str(r).replace("\\", "/").lower() for r in referenced_rel_paths if r}
    keep_fids = {str(f).strip().lower() for f in referenced_feature_ids if f}
    removed: list[Path] = []
    for sub in ("originals", "effective"):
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
    "sanitize_managed_media_entry",
    "sanitize_track_summary",
    "store_bundle_media_atomic",
    "store_bundle_media_bytes_atomic",
    "validate_archive_member_path",
    "verify_bundle_media",
    "verify_effective_denoised_media",
    "voice_bundle_dir",
]
