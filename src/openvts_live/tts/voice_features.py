"""Safe, content-addressed persistence for frozen TTS voice features.

Stores extracted speaker embeddings (and optional ICL codec tokens) as pure
NumPy ``.ovts_voice.npz`` archives under ``<data_dir>/voices/_features/``:
- Zero ``pickle`` / ``torch.load`` usage (always ``allow_pickle=False``).
- Compatible with both host Python (no ``torch``) and isolated worker venvs.
- Content-addressed deduplication via ``feature_id`` with atomic temp-file writes.
- Integrity checked via SHA-256 over canonical tensor shapes, dtypes, and bytes.
- Model compatibility tracked via configurable local ``model_fingerprint``
  (reads ``config.json`` + safetensors JSON headers without hardcoded URLs/hashes).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

FROZEN_FEATURE_SCHEMA_VERSION = 1
FROZEN_FEATURE_SUFFIX = ".ovts_voice.npz"
FROZEN_FEATURES_DIR_PARTS: tuple[str, ...] = ("voices", "_features")
DEFAULT_ENGINE_FAMILY = "indextts25_gguf"
DEFAULT_DOWNMIX_MODE = "safe_mono_v1"

CloneMode = Literal["x_vector_only", "icl", "multitrack_blend"]
_SAFE_FEATURE_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")
_MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024


class FrozenFeatureError(RuntimeError):
    """Base structured error for frozen voice feature verification/loading."""

    code: str = "frozen_feature_error"

    def __init__(self, message: str, *, user_message: str = "", code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.user_message = user_message or message


class FrozenFeatureMissingError(FrozenFeatureError):
    code = "frozen_feature_missing"


class FrozenFeatureCorruptError(FrozenFeatureError):
    code = "frozen_feature_corrupt"


class FrozenFeatureIncompatibleError(FrozenFeatureError):
    code = "frozen_feature_incompatible"


@dataclass(frozen=True, slots=True)
class FrozenVoiceRef:
    """Lightweight serializable pointer attached to a ``VoicePack``."""

    feature_id: str
    schema_version: int = FROZEN_FEATURE_SCHEMA_VERSION
    engine_family: str = DEFAULT_ENGINE_FAMILY
    model_id: str = ""
    model_fingerprint: str = ""
    recipe_digest: str = ""
    clone_mode: str = "x_vector_only"
    denoise_version: str = "v2"
    downmix_mode: str = DEFAULT_DOWNMIX_MODE
    ref_text_sha256: str = ""
    created_at: str = ""
    track_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FrozenVoiceRef:
        if not isinstance(raw, Mapping):
            raise FrozenFeatureCorruptError("FrozenVoiceRef must be a mapping")
        feature_id = str(raw.get("feature_id") or "").strip().lower()
        if not _SAFE_FEATURE_ID_RE.match(feature_id):
            raise FrozenFeatureCorruptError(f"Invalid frozen feature_id: {feature_id!r}")
        schema_version = int(raw.get("schema_version", FROZEN_FEATURE_SCHEMA_VERSION))
        if schema_version != FROZEN_FEATURE_SCHEMA_VERSION:
            raise FrozenFeatureIncompatibleError(
                f"Unsupported frozen feature schema_version={schema_version}",
                user_message="已保存的固定声线版本不兼容，请重新提取或更换参考素材。",
            )
        return cls(
            feature_id=feature_id,
            schema_version=schema_version,
            engine_family=str(raw.get("engine_family") or DEFAULT_ENGINE_FAMILY).strip(),
            model_id=str(raw.get("model_id") or "").strip(),
            model_fingerprint=str(raw.get("model_fingerprint") or "").strip(),
            recipe_digest=str(raw.get("recipe_digest") or "").strip(),
            clone_mode=str(raw.get("clone_mode") or "x_vector_only").strip(),
            denoise_version=str(raw.get("denoise_version") or "v2").strip(),
            downmix_mode=str(raw.get("downmix_mode") or DEFAULT_DOWNMIX_MODE).strip(),
            ref_text_sha256=str(raw.get("ref_text_sha256") or "").strip(),
            created_at=str(raw.get("created_at") or "").strip(),
            track_summary=str(raw.get("track_summary") or "").strip(),
        )


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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


def frozen_features_dir(data_dir: str | Path) -> Path:
    """Return ``<data_dir>/voices/_features`` (under protected user data dir)."""
    return Path(data_dir).joinpath(*FROZEN_FEATURES_DIR_PARTS)


def frozen_feature_path(features_dir: str | Path, feature_id: str) -> Path:
    """Resolve the validated archive path for ``feature_id`` inside ``features_dir``."""
    clean = str(feature_id or "").strip().lower()
    if not _SAFE_FEATURE_ID_RE.match(clean):
        raise FrozenFeatureCorruptError(f"Unsafe or malformed feature_id: {feature_id!r}")
    return Path(features_dir) / f"{clean}{FROZEN_FEATURE_SUFFIX}"


def _read_safetensors_header_bytes(weight_path: Path) -> bytes:
    with weight_path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            return b""
        header_len = int.from_bytes(raw_len, "little")
        if not 0 < header_len <= _MAX_SAFETENSORS_HEADER_BYTES:
            return b""
        header = stream.read(header_len)
        if len(header) != header_len:
            return b""
        return raw_len + header


def compute_model_fingerprint(model_id_or_dir: str | Path) -> str:
    """Compute a source-agnostic compatibility fingerprint for a model directory or ID.

    When ``model_id_or_dir`` points to a local directory (official install,
    custom mirror, or self-built snapshot), hashes ``config.json``,
    ``speech_tokenizer/config.json``, and safetensors JSON headers + file sizes.
    When given a logical model ID without a local directory (e.g. unit test
    stubs), returns a deterministic ``id:<sha256[:32]>`` token.
    """
    raw = str(model_id_or_dir or "").strip()
    if not raw:
        return ""
    folder = Path(raw).expanduser()
    if folder.is_dir():
        digest = hashlib.sha256()
        digest.update(b"openvts_model_fp_v1\0")
        hashed_any = False
        for rel in (
            "config.json",
            "speech_tokenizer/config.json",
            "preprocessor_config.json",
            "speech_tokenizer/preprocessor_config.json",
        ):
            fp = folder / rel
            if fp.is_file():
                digest.update(rel.encode("utf-8") + b"\0")
                digest.update(fp.read_bytes())
                hashed_any = True
        for rel in ("model.safetensors", "speech_tokenizer/model.safetensors"):
            fp = folder / rel
            if fp.is_file():
                try:
                    size = fp.stat().st_size
                    header = _read_safetensors_header_bytes(fp)
                except OSError:
                    continue
                digest.update(rel.encode("utf-8") + b"\0")
                digest.update(str(size).encode("ascii") + b"\0")
                digest.update(header)
                hashed_any = True
        if hashed_any:
            return f"dir:{digest.hexdigest()[:32]}"
    normalized = raw.replace("\\", "/").strip()
    return f"id:{_sha256_text(normalized)[:32]}"


def compute_recipe_digest(
    tracks: Sequence[Mapping[str, Any]],
    *,
    denoise_version: str = "v2",
    downmix_mode: str = DEFAULT_DOWNMIX_MODE,
) -> str:
    """Compute a deterministic digest of normalized tracks, weights, denoise, and ref_text.

    Any change to track weights, source file content, denoise setting/version,
    downmix policy, or single-track ICL transcript changes the returned digest.
    """
    raw_items: list[tuple[str, float, bool, str]] = []
    for tr in tracks:
        if not isinstance(tr, Mapping):
            continue
        try:
            weight = float(tr.get("weight", 1.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(weight) or weight <= 0.0:
            continue
        src_hash = str(tr.get("source_sha256") or "").strip().lower()
        if not src_hash:
            path_raw = str(tr.get("source_path") or tr.get("path") or "").strip()
            if path_raw and Path(path_raw).is_file():
                src_hash = _sha256_file(Path(path_raw))
            elif path_raw:
                src_hash = f"path:{_sha256_text(path_raw)}"
            else:
                continue
        denoise_on = bool(tr.get("denoise", True))
        ref_text = str(tr.get("ref_text") or tr.get("reference_text") or "").strip()
        raw_items.append((src_hash, weight, denoise_on, ref_text))

    if not raw_items:
        return ""

    total_w = sum(w for _, w, _, _ in raw_items)
    if total_w <= 0.0:
        total_w = float(len(raw_items))
    is_single = len(raw_items) == 1
    canonical_tracks = []
    for src_hash, weight, denoise_on, ref_text in raw_items:
        canonical_tracks.append(
            {
                "source_sha256": src_hash,
                "weight": round(weight / total_w, 6),
                "denoise": denoise_on,
                "denoise_version": str(denoise_version) if denoise_on else "",
                "ref_text_sha256": _sha256_text(ref_text) if (is_single and ref_text) else "",
            }
        )
    # Order-independent for multi-track weighted sum (matching commutative blending).
    if not is_single:
        canonical_tracks.sort(
            key=lambda item: (
                item["source_sha256"],
                item["denoise"],
                item["denoise_version"],
                item["weight"],
            )
        )
    payload = {
        "schema": FROZEN_FEATURE_SCHEMA_VERSION,
        "downmix_mode": str(downmix_mode),
        "tracks": canonical_tracks,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_text(encoded)[:32]


def compute_tensors_sha256(tensors: Mapping[str, np.ndarray]) -> str:
    """Compute canonical SHA-256 over sorted tensor names, dtypes, shapes, and raw bytes."""
    digest = hashlib.sha256()
    digest.update(b"openvts_tensors_v1\0")
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        header = f"{name}|{arr.dtype.str}|{','.join(str(d) for d in arr.shape)}\0"
        digest.update(header.encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def save_frozen_feature_atomic(
    features_dir: str | Path,
    *,
    ref_spk_embedding: np.ndarray,
    ref_code: np.ndarray | None = None,
    ref_text: str = "",
    engine_family: str = DEFAULT_ENGINE_FAMILY,
    model_id: str = "",
    model_fingerprint: str = "",
    recipe_digest: str = "",
    clone_mode: str = "x_vector_only",
    denoise_version: str = "v2",
    downmix_mode: str = DEFAULT_DOWNMIX_MODE,
    track_summary: str = "",
) -> tuple[FrozenVoiceRef, Path]:
    """Atomically write (or deduplicate-reuse) a verified ``.ovts_voice.npz`` archive."""
    emb = np.ascontiguousarray(np.asarray(ref_spk_embedding, dtype=np.float32))
    if emb.size == 0 or not np.all(np.isfinite(emb)):
        raise FrozenFeatureCorruptError("ref_spk_embedding must be non-empty and finite")

    tensors: dict[str, np.ndarray] = {"ref_spk_embedding": emb}
    code_arr: np.ndarray | None = None
    if ref_code is not None:
        raw_code_arr = np.asarray(ref_code)
        if raw_code_arr.size == 0:
            code_arr = None
        else:
            if raw_code_arr.dtype.kind not in ("i", "u"):
                raise FrozenFeatureCorruptError(
                    f"ref_code must be an integer tensor, got dtype={raw_code_arr.dtype}"
                )
            code_arr = np.ascontiguousarray(raw_code_arr, dtype=np.int64)
            tensors["ref_code"] = code_arr

    clean_ref_text = (ref_text or "").strip() if clone_mode == "icl" else ""
    ref_text_sha = _sha256_text(clean_ref_text) if clean_ref_text else ""
    tensor_sha = compute_tensors_sha256(tensors)

    id_input = "|".join(
        [
            str(engine_family),
            str(model_fingerprint),
            str(clone_mode),
            tensor_sha,
            ref_text_sha,
        ]
    )
    feature_id = _sha256_text(id_input)[:32]
    created_at = _utc_now_iso()

    manifest: dict[str, Any] = {
        "schema_version": FROZEN_FEATURE_SCHEMA_VERSION,
        "feature_id": feature_id,
        "engine_family": str(engine_family),
        "model_id": str(model_id),
        "model_fingerprint": str(model_fingerprint),
        "recipe_digest": str(recipe_digest),
        "clone_mode": str(clone_mode),
        "denoise_version": str(denoise_version),
        "downmix_mode": str(downmix_mode),
        "ref_text_sha256": ref_text_sha,
        "tensor_sha256": tensor_sha,
        "created_at": created_at,
        "track_summary": str(track_summary),
    }
    ref = FrozenVoiceRef.from_dict(manifest)

    root = Path(features_dir)
    root.mkdir(parents=True, exist_ok=True)
    dest = frozen_feature_path(root, feature_id)

    # Deduplicate: if an intact identical feature blob already exists, keep it untouched.
    if dest.is_file():
        try:
            existing = load_and_verify_frozen_feature(
                dest,
                expected_model_fingerprint=model_fingerprint or None,
                expected_engine_family=engine_family or None,
            )
            if existing["manifest"].get("tensor_sha256") == tensor_sha:
                return ref, dest
        except FrozenFeatureError:
            pass

    arrays_to_save: dict[str, np.ndarray] = {
        "manifest_utf8": np.frombuffer(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            dtype=np.uint8,
        ),
        "ref_spk_embedding": emb,
    }
    if code_arr is not None:
        arrays_to_save["ref_code"] = code_arr
    if clean_ref_text:
        arrays_to_save["ref_text_utf8"] = np.frombuffer(
            clean_ref_text.encode("utf-8"), dtype=np.uint8
        )

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{feature_id}.",
        suffix=".tmp.npz",
        dir=root,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays_to_save)
            handle.flush()
            os.fsync(handle.fileno())
        # Verify the newly written archive before atomic rename.
        load_and_verify_frozen_feature(
            tmp_path,
            expected_model_fingerprint=model_fingerprint or None,
            expected_engine_family=engine_family or None,
        )
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return ref, dest


def load_and_verify_frozen_feature(
    path: str | Path,
    *,
    expected_model_fingerprint: str | None = None,
    expected_engine_family: str | None = None,
) -> dict[str, Any]:
    """Load and cryptographically verify a ``.ovts_voice.npz`` archive (``allow_pickle=False``)."""
    archive_path = Path(path)
    if not archive_path.is_file():
        raise FrozenFeatureMissingError(
            f"Frozen voice feature not found: {archive_path}",
            user_message="已固化的声线特征文件缺失，请重新导入参考音频或更换声线。",
        )

    try:
        with np.load(str(archive_path), allow_pickle=False) as npz:
            if "manifest_utf8" not in npz or "ref_spk_embedding" not in npz:
                raise FrozenFeatureCorruptError(
                    "Frozen voice archive missing required arrays",
                    user_message="已固化的声线特征文件已损坏，请使用原参考音频重新保存。",
                )
            manifest_raw = bytes(np.asarray(npz["manifest_utf8"], dtype=np.uint8).tobytes())
            manifest = json.loads(manifest_raw.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise FrozenFeatureCorruptError("Manifest payload is not a JSON object")
            emb = np.ascontiguousarray(np.asarray(npz["ref_spk_embedding"], dtype=np.float32))
            ref_code = (
                np.ascontiguousarray(np.asarray(npz["ref_code"], dtype=np.int64))
                if "ref_code" in npz
                else None
            )
            ref_text = (
                bytes(np.asarray(npz["ref_text_utf8"], dtype=np.uint8).tobytes()).decode("utf-8")
                if "ref_text_utf8" in npz
                else ""
            )
    except FrozenFeatureError:
        raise
    except Exception as exc:
        raise FrozenFeatureCorruptError(
            f"Failed reading frozen voice archive {archive_path.name}: {exc}",
            user_message="已固化的声线特征文件已损坏，请使用原参考音频重新保存。",
        ) from exc

    feature_ref = FrozenVoiceRef.from_dict(manifest)

    if emb.size == 0 or not np.all(np.isfinite(emb)):
        raise FrozenFeatureCorruptError(
            "Frozen ref_spk_embedding is empty or non-finite",
            user_message="已固化的声线特征包含非法数值，请重新提取。",
        )

    tensors: dict[str, np.ndarray] = {"ref_spk_embedding": emb}
    if ref_code is not None:
        tensors["ref_code"] = ref_code
    actual_tensor_sha = compute_tensors_sha256(tensors)
    expected_tensor_sha = str(manifest.get("tensor_sha256") or "").strip().lower()
    if not expected_tensor_sha or actual_tensor_sha != expected_tensor_sha:
        raise FrozenFeatureCorruptError(
            "Frozen voice feature tensor SHA-256 mismatch",
            user_message="已固化的声线特征完整性校验失败（文件可能已损坏），请重新提取。",
        )

    if (
        expected_engine_family
        and feature_ref.engine_family
        and feature_ref.engine_family != expected_engine_family
    ):
        raise FrozenFeatureIncompatibleError(
            f"Engine mismatch: archive={feature_ref.engine_family!r}, "
            f"expected={expected_engine_family!r}",
            user_message="该固定声线与当前语音引擎不兼容，请使用原素材重新固化。",
        )

    if (
        expected_model_fingerprint
        and feature_ref.model_fingerprint
        and feature_ref.model_fingerprint != expected_model_fingerprint
    ):
        raise FrozenFeatureIncompatibleError(
            f"Model fingerprint mismatch: archive={feature_ref.model_fingerprint!r}, "
            f"active={expected_model_fingerprint!r}",
            user_message="当前语音模型版本已变化，原有固定声线特征不兼容；请补充参考音频重新固化或切换声线。",
        )

    return {
        "manifest": manifest,
        "feature_ref": feature_ref,
        "ref_spk_embedding": emb,
        "ref_code": ref_code,
        "ref_text": ref_text,
    }


def gc_orphan_features(
    features_dir: str | Path,
    referenced_feature_ids: Iterable[str],
) -> list[Path]:
    """Delete unreferenced ``.ovts_voice.npz`` blobs inside ``features_dir`` safely."""
    root = Path(features_dir)
    if not root.is_dir() or root.is_symlink():
        return []
    keep = {
        str(fid or "").strip().lower()
        for fid in referenced_feature_ids
        if str(fid or "").strip()
    }
    removed: list[Path] = []
    for entry in sorted(root.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        name = entry.name
        if not name.endswith(FROZEN_FEATURE_SUFFIX):
            continue
        fid = name[: -len(FROZEN_FEATURE_SUFFIX)].lower()
        if fid in keep:
            continue
        with contextlib.suppress(OSError):
            entry.unlink()
            removed.append(entry)
    return removed


__all__ = [
    "CloneMode",
    "DEFAULT_DOWNMIX_MODE",
    "FROZEN_FEATURES_DIR_PARTS",
    "FROZEN_FEATURE_SCHEMA_VERSION",
    "FROZEN_FEATURE_SUFFIX",
    "FrozenFeatureCorruptError",
    "FrozenFeatureError",
    "FrozenFeatureIncompatibleError",
    "FrozenFeatureMissingError",
    "FrozenVoiceRef",
    "DEFAULT_ENGINE_FAMILY",
    "compute_model_fingerprint",
    "compute_recipe_digest",
    "compute_tensors_sha256",
    "frozen_feature_path",
    "frozen_features_dir",
    "gc_orphan_features",
    "load_and_verify_frozen_feature",
    "save_frozen_feature_atomic",
]
