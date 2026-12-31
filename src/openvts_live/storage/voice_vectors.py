"""Engine-isolated vector / prompt cache persistence for multi-tier voice packs.

Each ``VoicePack`` stores portable preprocessed dry stems (``effective/``) and
raw originals (``originals/``) plus slider weights (including zero weights) and
optional ``target_vocal_register``. Engine-specific extracted representations
live strictly under ``voices/<voice_id>/vectors/<engine_space>/<artifact_id><ext>``:

- ``openvoice_v2``: tone-color embedding archive (``.ovts_vec.npz``) — unified across
  ``low``, ``medium``, and ``high`` voice mixing
- ``cosyvoice3_prompt``: CosyVoice3 speaker prompt cache (``.prompt_speech.gguf``)
- ``cosyvoice3_anchor_prompt``: CosyVoice3 finalized anchor prompt cache (``.prompt_speech.gguf``)
- ``moss_nano_prompt_codes``: MOSS-Audio-Tokenizer-Nano discrete RVQ prompt codes
  (``.moss_codes.npz``), shared across ``low`` (CPU) and ``medium`` (GPU/CPU fallback),
  decoupled from TTS LM / decoder / EP

Cross-space reuse is strictly forbidden (e.g., a ``cosyvoice3_prompt`` artifact
is never accepted when requesting ``openvoice_v2``). Unknown or legacy spaces
are rejected on lookup without deleting user data.
Placeholder or empty artifacts are rejected before persistence or lookup.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_SPACE_OPENVOICE_V2 = "openvoice_v2"
ENGINE_SPACE_COSYVOICE3_PROMPT = "cosyvoice3_prompt"
ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT = "cosyvoice3_anchor_prompt"
ENGINE_SPACE_MOSS_NANO_PROMPT_CODES = "moss_nano_prompt_codes"
ENGINE_SPACE_GPT_SOVITS_V2PP_GE = "gpt_sovits_v2pp_ge"
VOICE_VECTOR_SPACES: tuple[str, ...] = (
    ENGINE_SPACE_OPENVOICE_V2,
    ENGINE_SPACE_COSYVOICE3_PROMPT,
    ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT,
    ENGINE_SPACE_MOSS_NANO_PROMPT_CODES,
    ENGINE_SPACE_GPT_SOVITS_V2PP_GE,
)
VALID_TARGET_VOCAL_REGISTERS: tuple[str, ...] = ("auto", "low", "mid", "high")
ENGINE_VECTOR_SCHEMA_VERSION = 1

_SAFE_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")
_SAFE_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_EXT_BY_SPACE: dict[str, tuple[str, ...]] = {
    ENGINE_SPACE_OPENVOICE_V2: (".ovts_vec.npz",),
    ENGINE_SPACE_COSYVOICE3_PROMPT: (".prompt_speech.gguf",),
    ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT: (".prompt_speech.gguf",),
    ENGINE_SPACE_MOSS_NANO_PROMPT_CODES: (".moss_codes.npz",),
    ENGINE_SPACE_GPT_SOVITS_V2PP_GE: (".gsv_ge.npz",),
}
MOSS_NANO_CODES_SCHEMA_VERSION = 1
MOSS_NANO_CODES_FORMAT = "moss_audio_tokenizer_nano_prompt_codes_v1"
MOSS_NANO_DEFAULT_CODEBOOK_SIZE = 1024
MOSS_NANO_DEFAULT_RESAMPLE_METHOD = "numpy_bandlimited_sinc_v1"
GPT_SOVITS_GE_SCHEMA_VERSION = 1
GPT_SOVITS_GE_FORMAT = "gpt_sovits_v2pp_ge_v1"
_MAX_VECTOR_FILE_BYTES = 50 * 1024 * 1024


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_ext_for_space(engine_space: str) -> str:
    allowed = _ALLOWED_EXT_BY_SPACE.get(str(engine_space or "").strip().lower())
    if not allowed:
        raise ValueError(f"不支持的引擎向量空间：{engine_space!r}")
    return allowed[0]


def validate_vector_rel_path(raw_path: str, *, expected_space: str = "") -> str:
    """Validate ``vectors/<engine_space>/<artifact_id><ext>`` without traversal."""
    raw = str(raw_path or "").replace("\\", "/").strip()
    if not raw or "\x00" in raw or ":" in raw or raw.startswith("/"):
        raise ValueError(f"非法的向量文件路径：{raw_path!r}")
    parts = raw.split("/")
    if len(parts) != 3 or parts[0] != "vectors" or ".." in parts:
        raise ValueError(f"向量文件路径层级无效：{raw_path!r}")
    space = parts[1].strip().lower()
    if space not in VOICE_VECTOR_SPACES:
        raise ValueError(f"未知的引擎向量空间：{space!r}")
    if expected_space and space != str(expected_space).strip().lower():
        raise ValueError(f"向量文件空间不匹配（期望 {expected_space}，实际 {space}）。")
    fname = parts[2].lower()
    allowed_exts = _ALLOWED_EXT_BY_SPACE[space]
    matched_ext = next((ext for ext in allowed_exts if fname.endswith(ext)), None)
    if matched_ext is None:
        raise ValueError(f"向量文件扩展名与空间 {space} 不兼容：{parts[2]!r}")
    stem = fname[: -len(matched_ext)]
    if not _SAFE_ARTIFACT_ID_RE.match(stem):
        raise ValueError(f"向量文件 ID 无效：{parts[2]!r}")
    return f"vectors/{space}/{stem}{matched_ext}"


def validate_vector_payload_bytes(engine_space: str, payload: bytes) -> None:
    """Validate real persisted artifact bytes (rejects empty/placeholder/corrupt data)."""
    space = str(engine_space or "").strip().lower()
    if space not in VOICE_VECTOR_SPACES:
        raise ValueError(f"不支持的引擎向量空间：{engine_space!r}")
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        raise ValueError("引擎向量内容为空，拒绝写入占位数据。")
    data = bytes(payload)
    if len(data) > _MAX_VECTOR_FILE_BYTES:
        raise ValueError(f"引擎向量文件过大（{len(data)} 字节）。")
    if space in (ENGINE_SPACE_COSYVOICE3_PROMPT, ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT):
        if len(data) < 8 or data[:4] != b"GGUF":
            raise ValueError("CosyVoice3 prompt 缓存不是有效的 GGUF 文件。")
        return
    if space == ENGINE_SPACE_MOSS_NANO_PROMPT_CODES:
        parse_and_validate_moss_prompt_codes_npz(data)
        return
    if space == ENGINE_SPACE_GPT_SOVITS_V2PP_GE:
        parse_and_validate_gpt_sovits_ge_npz(data)
        return
    # NumPy NPZ archive (strictly allow_pickle=False, must contain >=1 non-empty numeric array).
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            names = list(archive.files)
            if not names:
                raise ValueError("向量 NPZ 不包含任何数组。")
            has_numeric = False
            for name in names:
                arr = archive[name]
                if arr.dtype == object:
                    raise ValueError(f"向量数组 {name!r} 禁止 object/pickle 类型。")
                if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"向量数组 {name!r} 含 NaN/Inf。")
                    has_numeric = True
            if not has_numeric:
                raise ValueError("向量 NPZ 缺少有效数值数组。")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"向量 NPZ 文件损坏或无法解析：{exc}") from exc


def compute_anchor_recipe_digest(
    anchor_meta: Mapping[str, Any] | None,
    *,
    preprocess_version: str = "v2",
) -> str:
    """Compute a deterministic digest binding an approved finalized anchor WAV & text."""
    if not isinstance(anchor_meta, Mapping) or not bool(anchor_meta.get("enabled", True)):
        return ""
    wav_sha = str(anchor_meta.get("sha256") or "").strip().lower()
    ref_text = str(anchor_meta.get("ref_text") or "").strip()
    text_sha = str(anchor_meta.get("ref_text_sha256") or "").strip().lower() or (
        _sha256_text(ref_text) if ref_text else ""
    )
    if not wav_sha or not text_sha:
        return ""
    payload = {
        "schema": "openvts_anchor_prompt_v1",
        "wav_sha256": wav_sha,
        "ref_text_sha256": text_sha,
        "preprocess_version": str(preprocess_version),
        "stability_mode": str(anchor_meta.get("stability_mode") or "balanced").strip().lower(),
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def compute_preset_recipe_digest(
    pack: Any,
    *,
    preprocess_version: str = "v2",
) -> str:
    """Compute an order-, duplicate-, zero-weight-, and register-sensitive recipe digest.

    Unlike legacy commutative digests, this preserves:
    - Track order & index
    - Zero-weight tracks and exact raw slider weights
    - Multi-file track membership and duplicate source files
    - Denoise toggle & preprocess version
    - ``target_vocal_register`` (independent of ``gender`` and ``pitch_shift``)
    """
    target_reg = getattr(pack, "target_vocal_register", None)
    clean_reg = str(target_reg).strip().lower() if target_reg else ""
    canonical_tracks: list[dict[str, Any]] = []
    for pos, track in enumerate(getattr(pack, "tracks", ()) or ()):
        src_type = str(getattr(track, "source_type", "") or "").strip().lower()
        if src_type.endswith(".files"):
            src_type = "files"
        elif src_type.endswith(".builtin"):
            src_type = "builtin"
        elif src_type.endswith(".empty"):
            src_type = "empty"
        raw_w = getattr(track, "weight", 0.0)
        try:
            weight = float(raw_w)
        except (TypeError, ValueError):
            weight = 0.0
        if not math.isfinite(weight):
            weight = 0.0
        denoise_on = bool(getattr(track, "denoise", True))
        ref_text = str(getattr(track, "reference_text", "") or "").strip()
        # Preserve ordered per-file stem IDs (including duplicates).
        managed = getattr(track, "managed_media", ()) or ()
        eff_by_slot: dict[int, str] = {}
        orig_by_slot: dict[int, str] = {}
        next_eff = 0
        next_orig = 0
        for raw_entry in managed:
            if not isinstance(raw_entry, Mapping):
                continue
            role = str(raw_entry.get("role") or "effective").strip().lower()
            sha = str(raw_entry.get("sha256") or raw_entry.get("blob_id") or "").strip().lower()
            if not sha:
                continue
            raw_slot = raw_entry.get("slot_index")
            if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) and raw_slot >= 0:
                slot = int(raw_slot)
            else:
                slot = next_eff if role == "effective" else next_orig
            if role == "effective":
                eff_by_slot[slot] = sha
                next_eff = max(next_eff + 1, slot + 1)
            elif role == "original":
                orig_by_slot[slot] = sha
                next_orig = max(next_orig + 1, slot + 1)
        all_slots = sorted(set(eff_by_slot.keys()) | set(orig_by_slot.keys()))
        stems = [
            {
                "slot": slot,
                "stem_id": eff_by_slot.get(slot, orig_by_slot.get(slot, "")),
                "source_sha256": orig_by_slot.get(slot, ""),
            }
            for slot in all_slots
        ]
        # Fallback to file_paths basenames/hashes only when managed_media is absent.
        if not stems and src_type == "files":
            for slot, raw_fp in enumerate(getattr(track, "file_paths", ()) or ()):
                fp = Path(str(raw_fp))
                if fp.is_file():
                    sid = _sha256_file(fp)
                    stems.append({"slot": slot, "stem_id": sid, "source_sha256": sid})
                else:
                    stems.append(
                        {
                            "slot": slot,
                            "stem_id": f"missing:{_sha256_text(str(raw_fp))[:16]}",
                            "source_sha256": "",
                        }
                    )
        canonical_tracks.append(
            {
                "pos": pos,
                "index": int(getattr(track, "index", pos)),
                "source_type": src_type,
                "voice_id": str(getattr(track, "voice_id", "") or ""),
                "weight": round(weight, 6),
                "denoise": denoise_on,
                "preprocess_version": str(preprocess_version) if denoise_on else "",
                "reference_text_sha256": _sha256_text(ref_text) if ref_text else "",
                "stems": stems,
            }
        )
    payload = {
        "schema": "openvts_preset_recipe_v1",
        "preprocess_version": str(preprocess_version),
        "target_vocal_register": clean_reg,
        "tracks": canonical_tracks,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(encoded)


def collect_ordered_stem_ids(pack: Any) -> list[str]:
    """Return ordered preprocessed dry-stem IDs across all file tracks (duplicates kept)."""
    ids: list[str] = []
    for track in getattr(pack, "tracks", ()) or ():
        managed = getattr(track, "managed_media", ()) or ()
        eff_by_slot: dict[int, str] = {}
        orig_by_slot: dict[int, str] = {}
        next_eff = 0
        next_orig = 0
        for raw_entry in managed:
            if not isinstance(raw_entry, Mapping):
                continue
            role = str(raw_entry.get("role") or "effective").strip().lower()
            sha = str(raw_entry.get("sha256") or raw_entry.get("blob_id") or "").strip().lower()
            if not _SAFE_SHA256_RE.match(sha):
                continue
            raw_slot = raw_entry.get("slot_index")
            if isinstance(raw_slot, int) and not isinstance(raw_slot, bool) and raw_slot >= 0:
                slot = int(raw_slot)
            else:
                slot = next_eff if role == "effective" else next_orig
            if role == "effective":
                eff_by_slot[slot] = sha
                next_eff = max(next_eff + 1, slot + 1)
            elif role == "original":
                orig_by_slot[slot] = sha
                next_orig = max(next_orig + 1, slot + 1)
        for slot in sorted(set(eff_by_slot.keys()) | set(orig_by_slot.keys())):
            ids.append(eff_by_slot.get(slot, orig_by_slot[slot]))
    return ids


def sanitize_engine_vector_meta(
    meta: Mapping[str, Any] | None,
    *,
    expected_space: str = "",
) -> dict[str, Any] | None:
    """Validate and copy one ``engine_vector_profiles`` entry (zero host paths)."""
    if not isinstance(meta, Mapping):
        return None
    if bool(meta.get("is_placeholder", False)):
        return None
    space = str(meta.get("engine_space") or expected_space or "").strip().lower()
    if space not in VOICE_VECTOR_SPACES:
        return None
    if expected_space and space != str(expected_space).strip().lower():
        return None
    rel_raw = str(meta.get("artifact_rel_path") or meta.get("rel_path") or "").strip()
    try:
        rel_path = validate_vector_rel_path(rel_raw, expected_space=space)
    except ValueError:
        return None
    artifact_id = str(meta.get("artifact_id") or "").strip().lower()
    if not _SAFE_ARTIFACT_ID_RE.match(artifact_id):
        return None
    sha256 = str(meta.get("sha256") or "").strip().lower()
    if not _SAFE_SHA256_RE.match(sha256):
        return None
    try:
        size_bytes = int(meta.get("size_bytes", 0) or 0)
    except (TypeError, ValueError):
        return None
    if size_bytes <= 0 or size_bytes > _MAX_VECTOR_FILE_BYTES:
        return None
    model_version = str(meta.get("model_version") or "").strip()
    preprocess_version = str(meta.get("preprocess_version") or "").strip()
    recipe_digest = str(meta.get("recipe_digest") or "").strip().lower()
    if not model_version or not preprocess_version or not _SAFE_SHA256_RE.match(recipe_digest):
        return None
    raw_reg = meta.get("target_vocal_register")
    clean_reg: str | None = None
    if raw_reg is not None and str(raw_reg).strip():
        cand = str(raw_reg).strip().lower()
        if cand in VALID_TARGET_VOCAL_REGISTERS:
            clean_reg = cand
    raw_stems = meta.get("source_stem_ids") or ()
    stem_ids = [
        str(s).strip().lower()
        for s in raw_stems
        if isinstance(s, str) and _SAFE_SHA256_RE.match(str(s).strip().lower())
    ]
    return {
        "schema_version": ENGINE_VECTOR_SCHEMA_VERSION,
        "engine_space": space,
        "artifact_id": artifact_id,
        "artifact_rel_path": rel_path,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "model_version": model_version,
        "preprocess_version": preprocess_version,
        "recipe_digest": recipe_digest,
        "target_vocal_register": clean_reg,
        "source_stem_ids": stem_ids,
        "created_at": str(meta.get("created_at") or "").strip(),
        "is_placeholder": False,
    }


def sanitize_engine_vector_profiles(
    profiles: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Sanitize a full ``engine_vector_profiles`` mapping (never keeps cross-space keys)."""
    if not isinstance(profiles, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for raw_key, raw_meta in profiles.items():
        space_key = str(raw_key or "").strip().lower()
        if space_key not in VOICE_VECTOR_SPACES or not isinstance(raw_meta, Mapping):
            continue
        cleaned = sanitize_engine_vector_meta(raw_meta, expected_space=space_key)
        if cleaned is not None:
            out[space_key] = cleaned
    return out


def store_engine_vector_atomic(
    bundle_dir: str | Path,
    *,
    engine_space: str,
    payload: bytes,
    model_version: str,
    preprocess_version: str,
    recipe_digest: str,
    target_vocal_register: str | None = None,
    source_stem_ids: Iterable[str] = (),
    ext: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Validate and atomically persist a real engine-specific vector/prompt artifact."""
    space = str(engine_space or "").strip().lower()
    if space not in VOICE_VECTOR_SPACES:
        raise ValueError(f"不支持的引擎向量空间：{engine_space!r}")
    validate_vector_payload_bytes(space, payload)
    data = bytes(payload)
    digest = _sha256_bytes(data)
    artifact_id = _sha256_text(
        f"{space}|{model_version}|{preprocess_version}|{recipe_digest}|{digest}"
    )[:32]
    chosen_ext = str(ext or default_ext_for_space(space)).strip().lower()
    if chosen_ext not in _ALLOWED_EXT_BY_SPACE[space]:
        raise ValueError(f"引擎空间 {space} 不支持扩展名 {chosen_ext!r}")
    rel_path = f"vectors/{space}/{artifact_id}{chosen_ext}"
    validate_vector_rel_path(rel_path, expected_space=space)
    dest = Path(bundle_dir) / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    reused = False
    if dest.is_file() and not dest.is_symlink():
        with contextlib.suppress(OSError):
            if dest.stat().st_size == len(data) and _sha256_file(dest) == digest:
                reused = True
    if not reused:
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
    clean_reg = str(target_vocal_register).strip().lower() if target_vocal_register else None
    meta = sanitize_engine_vector_meta(
        {
            "schema_version": ENGINE_VECTOR_SCHEMA_VERSION,
            "engine_space": space,
            "artifact_id": artifact_id,
            "artifact_rel_path": rel_path,
            "sha256": digest,
            "size_bytes": len(data),
            "model_version": str(model_version).strip(),
            "preprocess_version": str(preprocess_version).strip(),
            "recipe_digest": str(recipe_digest).strip().lower(),
            "target_vocal_register": clean_reg,
            "source_stem_ids": list(source_stem_ids),
            "created_at": _utc_now_iso(),
            "is_placeholder": False,
        },
        expected_space=space,
    )
    if meta is None:
        if not reused:
            with contextlib.suppress(OSError):
                dest.unlink(missing_ok=True)
        raise ValueError("引擎向量元数据校验失败。")
    return meta, dest


def verify_engine_vector_file(bundle_dir: str | Path, meta: Mapping[str, Any]) -> Path | None:
    """Return verified on-disk vector path, or ``None`` if missing/corrupt/unsafe."""
    clean = sanitize_engine_vector_meta(meta)
    if clean is None:
        return None
    target = Path(bundle_dir) / clean["artifact_rel_path"]
    if not target.is_file() or target.is_symlink():
        return None
    try:
        if int(target.stat().st_size) != int(clean["size_bytes"]):
            return None
        data = target.read_bytes()
        if _sha256_bytes(data) != clean["sha256"]:
            return None
        validate_vector_payload_bytes(clean["engine_space"], data)
    except Exception:
        return None
    return target


def resolve_compatible_engine_vector(
    bundle_dir: str | Path,
    pack: Any,
    *,
    engine_space: str,
    model_version: str,
    preprocess_version: str = "v2",
) -> tuple[Path | None, str]:
    """Resolve a persisted vector ONLY if space, model, preprocess, recipe & register match."""
    space = str(engine_space or "").strip().lower()
    if space not in VOICE_VECTOR_SPACES:
        return None, "unknown_space"
    profiles = getattr(pack, "engine_vector_profiles", None) or {}
    if not isinstance(profiles, Mapping):
        return None, "missing_entry"
    raw_entry = profiles.get(space)
    if not isinstance(raw_entry, Mapping):
        return None, "missing_entry"
    if bool(raw_entry.get("is_placeholder", False)):
        return None, "placeholder_rejected"
    entry_space = str(raw_entry.get("engine_space") or "").strip().lower()
    if entry_space != space:
        return None, "wrong_space"
    clean = sanitize_engine_vector_meta(raw_entry, expected_space=space)
    if clean is None:
        return None, "invalid_entry"
    if clean["model_version"] != str(model_version).strip():
        return None, "model_version_mismatch"
    if clean["preprocess_version"] != str(preprocess_version).strip():
        return None, "preprocess_version_mismatch"
    live_reg = (
        str(getattr(pack, "target_vocal_register", None) or "").strip().lower() or None
    )
    if clean["target_vocal_register"] != live_reg:
        return None, "register_mismatch"
    live_digest = compute_preset_recipe_digest(pack, preprocess_version=preprocess_version)
    if clean["recipe_digest"] != live_digest:
        return None, "recipe_mismatch"
    verified = verify_engine_vector_file(bundle_dir, clean)
    if verified is None:
        return None, "artifact_missing_or_corrupt"
    return verified, "hit"


def gc_orphan_vector_files(
    bundle_dir: str | Path,
    referenced_rel_paths: Iterable[str],
) -> list[Path]:
    """Remove unreferenced vector artifacts inside ``voices/<id>/vectors/<space>/``."""
    root = Path(bundle_dir) / "vectors"
    if not root.is_dir() or root.is_symlink():
        return []
    keep = {str(r).replace("\\", "/").lower() for r in referenced_rel_paths if r}
    removed: list[Path] = []
    for space_dir in sorted(root.iterdir()):
        if space_dir.is_symlink() or not space_dir.is_dir():
            continue
        # Never delete unknown/legacy engine-space directories from user bundles.
        if space_dir.name.lower() not in VOICE_VECTOR_SPACES:
            continue
        for entry in sorted(space_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            rel = f"vectors/{space_dir.name}/{entry.name}".lower()
            if rel in keep:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()
                removed.append(entry)
    return removed


def build_stem_recipe_snapshot(pack: Any) -> dict[str, Any]:
    """Return a sanitized portable snapshot of ordered dry stems, weights, and register."""
    target_reg = getattr(pack, "target_vocal_register", None)
    tracks_out: list[dict[str, Any]] = []
    for pos, track in enumerate(getattr(pack, "tracks", ()) or ()):
        stems: list[dict[str, Any]] = []
        for entry in getattr(track, "managed_media", ()) or ():
            if not isinstance(entry, Mapping):
                continue
            role = str(entry.get("role") or "effective").strip().lower()
            stems.append(
                {
                    "role": role,
                    "stem_id": str(entry.get("sha256") or entry.get("blob_id") or ""),
                    "source_sha256": str(entry.get("source_sha256") or ""),
                    "slot_index": entry.get("slot_index"),
                    "rel_path": str(entry.get("rel_path") or ""),
                    "denoise_applied": bool(entry.get("denoise_applied", False)),
                }
            )
        tracks_out.append(
            {
                "pos": pos,
                "index": int(getattr(track, "index", pos)),
                "source_type": str(getattr(track, "source_type", "")),
                "voice_id": getattr(track, "voice_id", None),
                "weight": float(getattr(track, "weight", 0.0)),
                "denoise": bool(getattr(track, "denoise", True)),
                "stems": stems,
            }
        )
    return {
        "target_vocal_register": str(target_reg).strip().lower() if target_reg else None,
        "gender": str(getattr(pack, "gender", "female")),
        "tracks": tracks_out,
    }


def compute_moss_encoder_fingerprint(
    codec_dir: str | Path,
    codec_meta: Mapping[str, Any],
    *,
    codebook_size: int = MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
) -> dict[str, Any]:
    """Fingerprint ONLY codec_encode graph, external weights, and codec_config.

    Deliberately excludes TTS LM weights, ``codec_decode*`` weights, and execution provider.
    """
    cdir = Path(codec_dir)
    files_map = codec_meta.get("files") or {}
    enc_file = str(files_map.get("encode") or "").strip()
    if not enc_file:
        raise ValueError("codec_browser_onnx_meta.json 缺少 files.encode 字段。")
    ext_map = codec_meta.get("external_data_files") or {}
    enc_ext = [str(x) for x in (ext_map.get(enc_file) or ())]
    file_hashes = {enc_file: _sha256_file(cdir / enc_file)}
    for ext_name in enc_ext:
        file_hashes[ext_name] = _sha256_file(cdir / ext_name)
    cfg = codec_meta.get("codec_config") or {}
    spec = {
        "encode_onnx": enc_file,
        "encode_external_data": enc_ext,
        "file_sha256": file_hashes,
        "sample_rate": int(cfg["sample_rate"]),
        "channels": int(cfg["channels"]),
        "downsample_rate": int(cfg["downsample_rate"]),
        "num_quantizers": int(cfg["num_quantizers"]),
        "codebook_size": int(codebook_size),
    }
    digest = _sha256_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return {"digest": digest, "spec": spec}


def moss_encoder_model_version(encoder_digest: str) -> str:
    """Stable vector ``model_version`` key decoupled from LM / decoder / EP."""
    clean = str(encoder_digest or "").strip().lower()
    if not _SAFE_SHA256_RE.match(clean):
        raise ValueError(f"无效的 MOSS encoder digest：{encoder_digest!r}")
    return f"moss-nano-enc:{clean[:24]}"


def serialize_moss_prompt_codes_npz(
    codes: np.ndarray,
    *,
    encoder_fp: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    source_wav_sha256: str,
    ref_text_sha256: str = "",
    watermark_status: str = "unknown",
) -> bytes:
    """Pack validated discrete RVQ codes + metadata into one pickle-free ``.moss_codes.npz``."""
    arr = np.ascontiguousarray(codes, dtype="<i4")
    spec = encoder_fp.get("spec") or {}
    q_exp = int(spec.get("num_quantizers", 16))
    cb_exp = int(spec.get("codebook_size", MOSS_NANO_DEFAULT_CODEBOOK_SIZE))
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] != q_exp:
        raise ValueError(f"MOSS prompt codes 维度无效：期望 (T>0, {q_exp})，实际 {arr.shape}")
    if int(arr.min()) < 0 or int(arr.max()) >= cb_exp:
        raise ValueError(
            f"MOSS prompt codes 超出码本范围：[{int(arr.min())}, {int(arr.max())}] "
            f"vs [0, {cb_exp - 1}]"
        )
    payload_sha = _sha256_bytes(arr.tobytes(order="C"))
    meta = {
        "schema_version": MOSS_NANO_CODES_SCHEMA_VERSION,
        "format": MOSS_NANO_CODES_FORMAT,
        "codes_shape": [int(arr.shape[0]), int(arr.shape[1])],
        "codes_dtype": "int32",
        "num_quantizers": q_exp,
        "codebook_size": cb_exp,
        "codes_payload_sha256": payload_sha,
        "source_wav": {
            "sha256": str(source_wav_sha256 or "").strip().lower(),
            "ref_text_sha256": str(ref_text_sha256 or "").strip().lower(),
            "watermark_status": str(watermark_status or "unknown").strip(),
        },
        "preprocessing": dict(preprocessing),
        "encoder_fingerprint": {
            "digest": str(encoder_fp.get("digest") or "").strip().lower(),
            "spec": dict(spec),
        },
        "decoupled_from": [
            "tts_lm_weights",
            "tts_lm_revision",
            "codec_decode_weights",
            "execution_provider",
        ],
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        codes=arr,
        meta_json=np.frombuffer(meta_bytes, dtype=np.uint8).copy(),
    )
    return buf.getvalue()


def parse_and_validate_moss_prompt_codes_npz(
    data: bytes,
    *,
    expected_encoder_digest: str | None = None,
    expected_num_quantizers: int | None = None,
    expected_codebook_size: int | None = None,
    expected_target_sr: int | None = None,
    expected_target_channels: int | None = None,
    expected_resample_method: str | None = None,
    expected_source_wav_sha256: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly parse and validate a ``.moss_codes.npz`` archive without touching any WAV."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            names = set(archive.files)
            if "codes" not in names or "meta_json" not in names:
                raise ValueError("MOSS prompt codes 缺少 codes 或 meta_json。")
            codes_raw = archive["codes"]
            meta_raw = archive["meta_json"]
            if codes_raw.dtype not in (np.dtype("<i4"), np.dtype("int32")):
                raise ValueError(f"MOSS prompt codes dtype 无效：{codes_raw.dtype}（期望 int32）。")
            if meta_raw.dtype != np.uint8 or meta_raw.ndim != 1 or meta_raw.size == 0:
                raise ValueError("MOSS prompt codes meta_json 格式无效。")
            codes = np.ascontiguousarray(codes_raw, dtype="<i4")
            meta_bytes = meta_raw.tobytes()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"MOSS prompt codes NPZ 文件损坏：{exc}") from exc

    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"MOSS prompt codes meta_json 损坏：{exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError("MOSS prompt codes meta_json 不是对象。")
    if meta.get("schema_version") != MOSS_NANO_CODES_SCHEMA_VERSION:
        raise ValueError(f"MOSS prompt codes schema 版本不兼容：{meta.get('schema_version')!r}")
    if meta.get("format") != MOSS_NANO_CODES_FORMAT:
        raise ValueError(f"MOSS prompt codes format 不兼容：{meta.get('format')!r}")
    if meta.get("codes_dtype") != "int32":
        raise ValueError(f"MOSS prompt codes 元数据 dtype 不匹配：{meta.get('codes_dtype')!r}")

    q_meta = int(meta.get("num_quantizers", 0) or 0)
    cb_meta = int(meta.get("codebook_size", 0) or 0)
    if q_meta <= 0 or cb_meta <= 0:
        raise ValueError("MOSS prompt codes 缺少有效的 num_quantizers/codebook_size。")
    exp_shape = meta.get("codes_shape")
    if (
        not isinstance(exp_shape, list)
        or len(exp_shape) != 2
        or list(codes.shape) != exp_shape
        or codes.shape[0] <= 0
        or codes.shape[1] != q_meta
    ):
        raise ValueError(f"MOSS prompt codes 形状不匹配：{list(codes.shape)} vs {exp_shape}")
    if int(codes.min()) < 0 or int(codes.max()) >= cb_meta:
        raise ValueError(
            f"MOSS prompt codes 超出码本范围：[{int(codes.min())}, {int(codes.max())}]"
        )
    actual_sha = _sha256_bytes(codes.tobytes(order="C"))
    if actual_sha != str(meta.get("codes_payload_sha256") or "").strip().lower():
        raise ValueError("MOSS prompt codes 载荷校验失败（可能损坏或被篡改）。")

    if expected_encoder_digest is not None:
        got_dig = str((meta.get("encoder_fingerprint") or {}).get("digest") or "").strip().lower()
        if got_dig != str(expected_encoder_digest).strip().lower():
            raise ValueError("MOSS prompt codes encoder 指纹不匹配，需重建。")
    if expected_num_quantizers is not None and q_meta != int(expected_num_quantizers):
        raise ValueError("MOSS prompt codes num_quantizers 不匹配。")
    if expected_codebook_size is not None and cb_meta != int(expected_codebook_size):
        raise ValueError("MOSS prompt codes codebook_size 不匹配。")
    pp = meta.get("preprocessing") or {}
    if expected_target_sr is not None and int(pp.get("target_sr", 0) or 0) != int(
        expected_target_sr
    ):
        raise ValueError("MOSS prompt codes 采样率预处理规格不匹配。")
    if expected_target_channels is not None and int(pp.get("target_channels", 0) or 0) != int(
        expected_target_channels
    ):
        raise ValueError("MOSS prompt codes 声道预处理规格不匹配。")
    if expected_resample_method is not None and str(pp.get("resample_method") or "") != str(
        expected_resample_method
    ):
        raise ValueError("MOSS prompt codes 重采样方法不匹配。")
    if expected_source_wav_sha256 is not None:
        got_wav = str((meta.get("source_wav") or {}).get("sha256") or "").strip().lower()
        if got_wav != str(expected_source_wav_sha256).strip().lower():
            raise ValueError("MOSS prompt codes 源参考 WAV 指纹不匹配。")
    return codes, meta


def serialize_gpt_sovits_ge_npz(
    ge_mix: np.ndarray,
    *,
    recipe_digest: str,
    s2g_sha256: str,
    sv_sha256: str,
    track_ges: Mapping[str, np.ndarray] | None = None,
    precision: str = "fp32",
) -> bytes:
    """Pack a validated GPT-SoVITS v2ProPlus ``ge_mix`` tensor into a pickle-free ``.gsv_ge.npz``."""
    arr = np.ascontiguousarray(ge_mix, dtype="<f4")
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] <= 0 or arr.shape[2] != 1:
        raise ValueError(f"GPT-SoVITS ge_mix 维度无效：期望 (1, C>0, 1)，实际 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("GPT-SoVITS ge_mix 含 NaN/Inf，拒绝写入。")
    if not np.any(arr):
        raise ValueError("GPT-SoVITS ge_mix 全为零，拒绝写入占位数据。")
    clean_recipe = str(recipe_digest or "").strip().lower()
    clean_s2g = str(s2g_sha256 or "").strip().lower()
    clean_sv = str(sv_sha256 or "").strip().lower()
    if not _SAFE_SHA256_RE.match(clean_recipe):
        raise ValueError(f"GPT-SoVITS ge_mix 缺少有效的 recipe_digest：{recipe_digest!r}")
    if not _SAFE_SHA256_RE.match(clean_s2g) or not _SAFE_SHA256_RE.match(clean_sv):
        raise ValueError("GPT-SoVITS ge_mix 缺少有效的 s2g_sha256 / sv_sha256 权重绑定。")

    arrays: dict[str, np.ndarray] = {"ge_mix": arr}
    track_keys: list[str] = []
    for key, val in (track_ges or {}).items():
        safe_key = re.sub(r"[^0-9A-Za-z_]+", "_", str(key or "")).strip("_")
        if not safe_key or safe_key in ("ge_mix", "meta_json"):
            continue
        t_arr = np.ascontiguousarray(val, dtype="<f4")
        if t_arr.shape != arr.shape or not np.all(np.isfinite(t_arr)):
            raise ValueError(f"GPT-SoVITS 单轨特征 {safe_key!r} 形状或数值无效。")
        full_key = safe_key if safe_key.startswith("track_ge_") else f"track_ge_{safe_key}"
        arrays[full_key] = t_arr
        track_keys.append(full_key)

    payload_sha = _sha256_bytes(arr.tobytes(order="C"))
    meta = {
        "schema_version": GPT_SOVITS_GE_SCHEMA_VERSION,
        "format": GPT_SOVITS_GE_FORMAT,
        "precision": str(precision or "fp32").strip().lower() or "fp32",
        "ge_shape": [int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])],
        "ge_dtype": "float32",
        "ge_mix_sha256": payload_sha,
        "recipe_digest": clean_recipe,
        "s2g_sha256": clean_s2g,
        "sv_sha256": clean_sv,
        "track_keys": track_keys,
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    arrays["meta_json"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def parse_and_validate_gpt_sovits_ge_npz(
    data: bytes,
    *,
    expected_recipe_digest: str | None = None,
    expected_s2g_sha256: str | None = None,
    expected_sv_sha256: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly parse and validate a ``.gsv_ge.npz`` archive (``allow_pickle=False``)."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            names = set(archive.files)
            if "ge_mix" not in names or "meta_json" not in names:
                raise ValueError("GPT-SoVITS ge 缓存缺少 ge_mix 或 meta_json。")
            ge_raw = archive["ge_mix"]
            meta_raw = archive["meta_json"]
            if ge_raw.dtype not in (np.dtype("<f4"), np.dtype("float32")):
                raise ValueError(f"GPT-SoVITS ge_mix dtype 无效：{ge_raw.dtype}（期望 float32）。")
            if meta_raw.dtype != np.uint8 or meta_raw.ndim != 1 or meta_raw.size == 0:
                raise ValueError("GPT-SoVITS ge meta_json 格式无效。")
            ge_mix = np.ascontiguousarray(ge_raw, dtype="<f4")
            if ge_mix.ndim != 3 or ge_mix.shape[0] != 1 or ge_mix.shape[1] <= 0 or ge_mix.shape[2] != 1:
                raise ValueError(f"GPT-SoVITS ge_mix 维度无效：{ge_mix.shape}")
            if not np.all(np.isfinite(ge_mix)) or not np.any(ge_mix):
                raise ValueError("GPT-SoVITS ge_mix 数值非法或全为零。")
            for name in names:
                if name in ("ge_mix", "meta_json"):
                    continue
                arr = archive[name]
                if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
                    raise ValueError(f"GPT-SoVITS ge 附加数组 {name!r} 类型非法。")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"GPT-SoVITS ge 附加数组 {name!r} 含 NaN/Inf。")
            meta_bytes = meta_raw.tobytes()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"GPT-SoVITS ge NPZ 文件损坏：{exc}") from exc

    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"GPT-SoVITS ge meta_json 损坏：{exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError("GPT-SoVITS ge meta_json 不是对象。")
    if meta.get("schema_version") != GPT_SOVITS_GE_SCHEMA_VERSION:
        raise ValueError(f"GPT-SoVITS ge schema 版本不兼容：{meta.get('schema_version')!r}")
    if meta.get("format") != GPT_SOVITS_GE_FORMAT:
        raise ValueError(f"GPT-SoVITS ge format 不兼容：{meta.get('format')!r}")
    if meta.get("ge_shape") != [int(ge_mix.shape[0]), int(ge_mix.shape[1]), int(ge_mix.shape[2])]:
        raise ValueError("GPT-SoVITS ge_mix 形状与元数据不匹配。")
    actual_sha = _sha256_bytes(ge_mix.tobytes(order="C"))
    if actual_sha != str(meta.get("ge_mix_sha256") or "").strip().lower():
        raise ValueError("GPT-SoVITS ge_mix 载荷校验失败（可能损坏或被篡改）。")
    recipe_in = str(meta.get("recipe_digest") or "").strip().lower()
    s2g_in = str(meta.get("s2g_sha256") or "").strip().lower()
    sv_in = str(meta.get("sv_sha256") or "").strip().lower()
    if not _SAFE_SHA256_RE.match(recipe_in) or not _SAFE_SHA256_RE.match(s2g_in) or not _SAFE_SHA256_RE.match(sv_in):
        raise ValueError("GPT-SoVITS ge 缺少有效的 recipe_digest / 权重 SHA-256 绑定。")
    if expected_recipe_digest is not None and recipe_in != str(expected_recipe_digest).strip().lower():
        raise ValueError("GPT-SoVITS ge recipe_digest 不匹配，需重新提取。")
    if expected_s2g_sha256 is not None and s2g_in != str(expected_s2g_sha256).strip().lower():
        raise ValueError("GPT-SoVITS ge s2g_sha256 权重指纹不匹配，需重新提取。")
    if expected_sv_sha256 is not None and sv_in != str(expected_sv_sha256).strip().lower():
        raise ValueError("GPT-SoVITS ge sv_sha256 权重指纹不匹配，需重新提取。")
    return ge_mix, meta


__all__ = [
    "ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT",
    "ENGINE_SPACE_COSYVOICE3_PROMPT",
    "ENGINE_SPACE_GPT_SOVITS_V2PP_GE",
    "ENGINE_SPACE_MOSS_NANO_PROMPT_CODES",
    "ENGINE_SPACE_OPENVOICE_V2",
    "ENGINE_VECTOR_SCHEMA_VERSION",
    "GPT_SOVITS_GE_FORMAT",
    "GPT_SOVITS_GE_SCHEMA_VERSION",
    "MOSS_NANO_CODES_FORMAT",
    "MOSS_NANO_CODES_SCHEMA_VERSION",
    "MOSS_NANO_DEFAULT_CODEBOOK_SIZE",
    "MOSS_NANO_DEFAULT_RESAMPLE_METHOD",
    "VALID_TARGET_VOCAL_REGISTERS",
    "VOICE_VECTOR_SPACES",
    "build_stem_recipe_snapshot",
    "collect_ordered_stem_ids",
    "compute_anchor_recipe_digest",
    "compute_moss_encoder_fingerprint",
    "compute_preset_recipe_digest",
    "default_ext_for_space",
    "gc_orphan_vector_files",
    "moss_encoder_model_version",
    "parse_and_validate_gpt_sovits_ge_npz",
    "parse_and_validate_moss_prompt_codes_npz",
    "resolve_compatible_engine_vector",
    "sanitize_engine_vector_meta",
    "sanitize_engine_vector_profiles",
    "serialize_gpt_sovits_ge_npz",
    "serialize_moss_prompt_codes_npz",
    "store_engine_vector_atomic",
    "validate_vector_payload_bytes",
    "validate_vector_rel_path",
    "verify_engine_vector_file",
]
