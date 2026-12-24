"""In-process OpenVoice V2 + MeloTTS low-tier TTS engine for OpenVTS-Live.

Runs the vendored headless ``voicelab.engine.OpenVoiceEngine`` directly inside
OpenVTS-Live's **single unified Python interpreter** under a thread ``RLock``
(zero second Python, zero FastAPI/uvicorn subprocess, zero loopback port).

Upstream weights notice:
OpenVoice V2 pretrained weights downloaded into ``<runtime_dir>/checkpoints/``
may carry non-commercial restrictions. Refer to ``vendor/voice-mixer/NOTICE.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage.runtime_paths import resolve_vendor_voicemixer_dir
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_VOICEMIXER_PRESET_ID,
    get_voicemixer_preset,
    resolve_legacy_voice_id,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SynthesizedAudio,
    _clamp_speed,
    _clamp_speed_multiplier,
)
from openvts_live.tts.pitch import shift_pitch_formant_preserving
from openvts_live.tts.postprocess import (
    normalize_postprocess_options,
    postprocess_audio,
)

logger = logging.getLogger(__name__)

ENGINE_NAME_OPENVOICE_MELO = "openvoice-v2-melo"
NOT_READY_MESSAGE = "低档语音引擎（OpenVoice V2 + MeloTTS）尚未安装"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("ZH", "EN", "JP")
_BASE_SPEAKER_BY_LANGUAGE: dict[str, str] = {
    "ZH": "ZH",
    "EN": "EN-Default",
    "JP": "JP",
}
MAX_TEXT_CHARS = 280
MAX_MIX_SOURCES = 12
READY_STAMP_FILENAME = ".voicelab_ready.json"
DEFAULT_TAU = 0.3

_STRONG_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])")
_SOFT_SPLIT_RE = re.compile(r"(?<=[，、,:：])")
_GLOBAL_ENGINE_LOCK = threading.RLock()


def _normalize_language(language: str | None) -> str:
    code = (language or "ZH").strip().upper()
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported OpenVoice+Melo output language {language!r}; "
            f"expected one of {SUPPORTED_LANGUAGES}"
        )
    return code


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    text = piece.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    for splitter in (_SOFT_SPLIT_RE.split, str.split):
        parts = [p.strip() for p in splitter(text) if p.strip()]
        if len(parts) <= 1:
            continue
        sep = " " if splitter is str.split else ""
        chunks: list[str] = []
        current = ""
        for part in parts:
            if len(part) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for idx in range(0, len(part), max_chars):
                    chunks.append(part[idx : idx + max_chars])
                continue
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks

    return [text[idx : idx + max_chars] for idx in range(0, len(text), max_chars)]


def split_text_for_voicemixer(text: str, max_chars: int = MAX_TEXT_CHARS) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters along natural boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(1, int(max_chars))
    if len(cleaned) <= limit:
        return [cleaned]

    sentences = [s.strip() for s in _STRONG_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_piece(sentence, limit))
            continue
        candidate = f"{current}{sentence}" if current else sentence
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _decode_wav_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes into finite contiguous mono float32 PCM + sample rate."""
    if not payload:
        raise ValueError("Empty WAV payload")

    try:
        import soundfile as sf  # noqa: PLC0415

        data, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        elif arr.ndim != 1:
            raise ValueError(f"Unsupported WAV array shape: {arr.shape}")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32), int(sr)
    except ImportError:
        pass

    with wave.open(io.BytesIO(payload), "rb") as wf:
        sample_rate = int(wf.getframerate())
        channels = int(wf.getnchannels())
        sample_width = int(wf.getsampwidth())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)

    if sample_width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        pcm = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32), sample_rate


def _read_wav_file(path: Path) -> tuple[np.ndarray, int]:
    return _decode_wav_bytes(path.read_bytes())


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_checkpoints(runtime_dir: Path | None) -> bool:
    if runtime_dir is None:
        return False
    conv_dir = runtime_dir / "checkpoints" / "converter"
    if not ((conv_dir / "config.json").is_file() and (conv_dir / "checkpoint.pth").is_file()):
        return False
    ses_dir = runtime_dir / "checkpoints" / "base_speakers" / "ses"
    return any(
        (ses_dir / name).is_file()
        for name in ("zh.pth", "jp.pth", "en-default.pth", "en-newest.pth")
    )


def _has_ready_stamp(runtime_dir: Path | None) -> bool:
    if runtime_dir is None:
        return False
    stamp_path = runtime_dir / READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return False
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("ready"))
    except (OSError, json.JSONDecodeError):
        return False


def _read_ready_stamp_hf_endpoint(runtime_dir: Path) -> str:
    stamp_path = runtime_dir / READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return ""
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            endpoint = str(data.get("hf_endpoint") or "").strip()
            if endpoint.startswith(("https://", "http://")):
                return endpoint
    except (OSError, json.JSONDecodeError):
        return ""
    return ""


def _configure_voicelab_env(runtime_dir: Path) -> dict[str, Path]:
    data_root = runtime_dir / "data"
    dirs = {
        "checkpoints": runtime_dir / "checkpoints",
        "voices": data_root / "voices",
        "synthetic": data_root / "synthetic",
        "cache": data_root / ".cache",
        "embedding_cache": data_root / ".cache" / "embeddings",
        "hf_cache": runtime_dir / "hf_cache",
        "nltk_data": runtime_dir / "nltk_data",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["VOICELAB_CHECKPOINTS_DIR"] = str(dirs["checkpoints"])
    os.environ["VOICELAB_VOICES_DIR"] = str(dirs["voices"])
    os.environ["VOICELAB_SYNTHETIC_DIR"] = str(dirs["synthetic"])
    os.environ["VOICELAB_CACHE_DIR"] = str(dirs["cache"])
    os.environ["HF_HOME"] = str(dirs["hf_cache"])
    os.environ["NLTK_DATA"] = str(dirs["nltk_data"])
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    endpoint = _read_ready_stamp_hf_endpoint(runtime_dir)
    if endpoint:
        os.environ.setdefault("HF_ENDPOINT", endpoint)
    return dirs


class OpenVoiceMixerTTSEngine:
    """In-process ``TTSSynthesizer`` backed by vendored ``voicelab.engine.OpenVoiceEngine``."""

    def __init__(
        self,
        runtime_dir: Path | str | None = None,
        vendor_dir: Path | str | None = None,
        *,
        language: str = "ZH",
        postprocess_options: Mapping[str, Any] | None = None,
        speed_multiplier: float = 1.0,
        tau: float = DEFAULT_TAU,
        default_sample_rate: int = 22050,
        backend_engine: Any | None = None,
        storage_mod: Any | None = None,
        embeddings_mod: Any | None = None,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).expanduser().resolve() if runtime_dir else None
        self.vendor_dir = (
            Path(vendor_dir).expanduser().resolve()
            if vendor_dir
            else resolve_vendor_voicemixer_dir().resolve()
        )
        self.language = _normalize_language(language)
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.tau = max(0.0, min(1.0, float(tau)))
        self.default_sample_rate = max(8000, int(default_sample_rate))

        # Optional dependency-injection hooks used by offline unit tests.
        self._injected_engine = backend_engine
        self._engine: Any | None = backend_engine
        self._storage: Any | None = storage_mod
        self._embeddings: Any | None = embeddings_mod
        self._voicelab_config: Any | None = None
        self._init_failed = False

        self._lock = threading.RLock()
        self._preset_ready_cache: set[str] = set()
        self._file_sha_to_speaker: dict[str, str] = {}

    def is_real_model_ready(self) -> bool:
        """Return ``True`` when the unified single-Python OpenVoice V2 + MeloTTS stack is ready."""
        if self._injected_engine is not None:
            return True
        if self._init_failed:
            return False
        if not (self.vendor_dir / "voicelab" / "engine.py").is_file():
            return False
        if not _has_checkpoints(self.runtime_dir):
            return False
        deps_ok = _has_module("torch") and _has_module("openvoice") and _has_module("melo")
        return deps_ok or _has_ready_stamp(self.runtime_dir)

    def _apply_voicelab_paths(self, cfg_mod: Any, dirs: dict[str, Path]) -> None:
        cfg_mod.CHECKPOINTS_DIR = dirs["checkpoints"]
        cfg_mod.CONVERTER_DIR = dirs["checkpoints"] / "converter"
        cfg_mod.BASE_SPEAKER_SE_DIR = dirs["checkpoints"] / "base_speakers" / "ses"
        cfg_mod.VOICES_DIR = dirs["voices"]
        cfg_mod.SYNTHETIC_DIR = dirs["synthetic"]
        cfg_mod.CACHE_DIR = dirs["cache"]
        cfg_mod.EMBEDDING_CACHE_DIR = dirs["embedding_cache"]

    def _ensure_backend(self) -> tuple[Any, Any, Any]:
        with self._lock:
            if self.runtime_dir is not None and self._injected_engine is None:
                dirs = _configure_voicelab_env(self.runtime_dir)
            else:
                dirs = None

            if (
                self._engine is not None
                and self._storage is not None
                and self._embeddings is not None
            ):
                if self._voicelab_config is not None and dirs is not None:
                    self._apply_voicelab_paths(self._voicelab_config, dirs)
                return self._engine, self._storage, self._embeddings

            if not (self.vendor_dir / "voicelab" / "engine.py").is_file():
                raise RuntimeError(f"Vendored voicelab not found under: {self.vendor_dir}")

            vendor_str = str(self.vendor_dir)
            if vendor_str not in sys.path:
                sys.path.insert(0, vendor_str)

            from voicelab import config as vl_config  # noqa: PLC0415
            from voicelab import embeddings as vl_embeddings  # noqa: PLC0415
            from voicelab import storage as vl_storage  # noqa: PLC0415
            from voicelab.engine import OpenVoiceEngine  # noqa: PLC0415

            if dirs is not None:
                self._apply_voicelab_paths(vl_config, dirs)

            self._voicelab_config = vl_config
            self._storage = vl_storage
            self._embeddings = vl_embeddings
            self._engine = OpenVoiceEngine(device="cpu")
            return self._engine, self._storage, self._embeddings

    def _ensure_preset_recording(
        self,
        engine: Any,
        storage_mod: Any,
        preset_id: str,
    ) -> str:
        if preset_id in self._preset_ready_cache:
            return preset_id

        existing = storage_mod.list_recordings(preset_id)
        if existing:
            self._preset_ready_cache.add(preset_id)
            return preset_id

        preset = get_voicemixer_preset(preset_id) or get_voicemixer_preset(
            DEFAULT_VOICEMIXER_PRESET_ID
        )
        assert preset is not None

        model = engine._tts_model(preset.language)
        spk2id = model.hps.data.spk2id
        if preset.speaker not in spk2id:
            raise ValueError(
                f"MeloTTS {preset.language} model missing speaker {preset.speaker!r}; "
                f"available: {sorted(spk2id.keys())}"
            )
        speaker_id = spk2id[preset.speaker]

        tmp_path: Path | None = None
        try:
            fd, raw_tmp = tempfile.mkstemp(prefix=f"melo-{preset.id}-", suffix=".wav")
            os.close(fd)
            tmp_path = Path(raw_tmp)
            logger.info(
                "Generating built-in MeloTTS reference clip %s (%s/%s)",
                preset.id,
                preset.language,
                preset.speaker,
            )
            model.tts_to_file(preset.preview_text, speaker_id, str(tmp_path), speed=1.0)
            storage_mod.add_recording(
                preset.id,
                tmp_path,
                original_filename=f"{preset.name}.wav",
                source="preset",
                move=True,
            )
            tmp_path = None
        except Exception:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            with contextlib.suppress(Exception):
                shutil.rmtree(storage_mod.speaker_dir(preset.id), ignore_errors=True)
            raise

        self._preset_ready_cache.add(preset.id)
        return preset.id

    def _register_file_recording(self, storage_mod: Any, file_path: Path) -> str:
        if not file_path.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {file_path}")
        checksum = _sha256_file(file_path)
        cached = self._file_sha_to_speaker.get(checksum)
        if cached and storage_mod.list_recordings(cached):
            return cached

        speaker_id = f"f_{checksum[:12]}"
        if not storage_mod.list_recordings(speaker_id):
            storage_mod.add_recording(
                speaker_id,
                file_path,
                original_filename=file_path.name,
                source="upload",
                move=False,
            )
        self._file_sha_to_speaker[checksum] = speaker_id
        return speaker_id

    def _resolve_mix_entries(
        self,
        engine: Any,
        storage_mod: Any,
        embeddings_mod: Any,
        voice_profile: Any | None,
        voice_id: str | None,
    ) -> list[Any]:
        weighted: dict[str, float] = {}

        if voice_profile is not None:
            tracks = list(getattr(voice_profile, "tracks", None) or ())
            for track in tracks:
                raw_weight = float(getattr(track, "weight", 0.0))
                if raw_weight <= 0.0:
                    continue
                src_type = str(getattr(track, "source_type", "")).lower()
                if src_type in ("files", "voicetracksourcetype.files"):
                    file_paths = list(getattr(track, "file_paths", None) or ())
                    valid_paths = [Path(p) for p in file_paths if p and Path(p).is_file()]
                    if not valid_paths:
                        continue
                    per_file_w = raw_weight / float(len(valid_paths))
                    for fp in valid_paths:
                        sid = self._register_file_recording(storage_mod, fp)
                        weighted[sid] = weighted.get(sid, 0.0) + per_file_w
                elif src_type in ("builtin", "voicetracksourcetype.builtin"):
                    preset_id = resolve_legacy_voice_id(getattr(track, "voice_id", None))
                    sid = self._ensure_preset_recording(engine, storage_mod, preset_id)
                    weighted[sid] = weighted.get(sid, 0.0) + raw_weight

        if not weighted:
            preset_id = resolve_legacy_voice_id(voice_id or DEFAULT_VOICEMIXER_PRESET_ID)
            sid = self._ensure_preset_recording(engine, storage_mod, preset_id)
            weighted[sid] = 1.0

        ordered = sorted(weighted.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ordered) > MAX_MIX_SOURCES:
            logger.warning(
                "Voice mix has %d sources; truncating to top %d by weight.",
                len(ordered),
                MAX_MIX_SOURCES,
            )
            ordered = ordered[:MAX_MIX_SOURCES]

        total = sum(w for _, w in ordered)
        mix_cls = embeddings_mod.MixEntry
        return [
            mix_cls(speaker=sid, weight=round(w / total, 6))
            for sid, w in sorted(ordered, key=lambda kv: kv[0])
        ]

    def _fallback_result(
        self,
        text: str,
        voice_id: str,
        reason: str = NOT_READY_MESSAGE,
    ) -> SynthesizedAudio:
        return SynthesizedAudio(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=self.default_sample_rate,
            duration_sec=0.0,
            voice_id=voice_id,
            text=text,
            engine_name=ENGINE_NAME_FALLBACK,
            blend_applied=False,
            blend_fallback_reason="",
            synthesis_mode_detail=reason,
        )

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
    ) -> SynthesizedAudio:
        """Synthesize ``text`` directly in-process with ``OpenVoice V2 + MeloTTS``.

        ``emotion`` is accepted to preserve the unified multi-tier TTS contract
        for future ``medium`` / ``high`` engines; the low-tier OpenVoice V2 +
        MeloTTS backend ignores it gracefully.
        """
        _ = emotion
        resolved_voice_id = (
            str(getattr(voice_profile, "id", "") or "")
            if voice_profile is not None
            else resolve_legacy_voice_id(voice_id)
        )
        chunks = split_text_for_voicemixer(text, MAX_TEXT_CHARS)
        if not chunks:
            engine_name = (
                ENGINE_NAME_OPENVOICE_MELO if self.is_real_model_ready() else ENGINE_NAME_FALLBACK
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.default_sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=text or "",
                engine_name=engine_name,
            )

        if not self.is_real_model_ready():
            return self._fallback_result(text, resolved_voice_id, NOT_READY_MESSAGE)

        effective_speed = _clamp_speed(float(speed) * self.speed_multiplier)

        with _GLOBAL_ENGINE_LOCK, self._lock:
            try:
                engine, storage_mod, embeddings_mod = self._ensure_backend()
                mix_entries = self._resolve_mix_entries(
                    engine, storage_mod, embeddings_mod, voice_profile, voice_id
                )
                blend_applied = len(mix_entries) > 1
                audio_parts: list[np.ndarray] = []
                sample_rate = self.default_sample_rate
                base_speaker_key = _BASE_SPEAKER_BY_LANGUAGE.get(self.language, self.language)
                for chunk in chunks:
                    result = engine.synthesize(
                        chunk,
                        mix_entries,
                        language=self.language,
                        speed=effective_speed,
                        tau=self.tau,
                        base_speaker_key=base_speaker_key,
                        backend="melo",
                        postprocess=self.postprocess_options,
                    )
                    part, sr = _read_wav_file(Path(result.item.audio_path))
                    sample_rate = sr
                    if part.size > 0:
                        audio_parts.append(part)

                samples = (
                    np.concatenate(audio_parts)
                    if audio_parts
                    else np.zeros(0, dtype=np.float32)
                )
            except Exception as exc:
                logger.warning("In-process OpenVoice+Melo synthesis failed: %s", exc)
                return self._fallback_result(
                    text,
                    resolved_voice_id,
                    f"低档语音引擎合成失败：{exc}",
                )

        if samples.size > 0 and abs(float(pitch_shift)) >= 1e-3:
            samples = shift_pitch_formant_preserving(samples, sample_rate, float(pitch_shift))
            if any(self.postprocess_options.values()):
                samples, _stats = postprocess_audio(samples, sample_rate, self.postprocess_options)

        samples = np.ascontiguousarray(
            np.clip(np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0),
            dtype=np.float32,
        )
        duration_sec = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
        mode_detail = (
            f"OpenVoice V2 + MeloTTS（{self.language}，{len(mix_entries)} 轨融合）"
            if blend_applied
            else f"OpenVoice V2 + MeloTTS（{self.language}）"
        )
        return SynthesizedAudio(
            samples=samples,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            voice_id=resolved_voice_id,
            text=text,
            engine_name=ENGINE_NAME_OPENVOICE_MELO,
            blend_applied=blend_applied,
            blend_fallback_reason="",
            synthesis_mode_detail=mode_detail,
        )

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
    ) -> SynthesizedAudio:
        """Non-blocking wrapper around ``synthesize`` using ``asyncio.to_thread``."""
        return await asyncio.to_thread(
            self.synthesize,
            text,
            voice_profile=voice_profile,
            voice_id=voice_id,
            speed=speed,
            pitch_shift=pitch_shift,
            emotion=emotion,
        )

    def set_language(self, language: str) -> str:
        """Switch the active output language (``ZH`` / ``EN`` / ``JP``) on this shared engine."""
        normalized = _normalize_language(language)
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self.language = normalized
        return normalized

    def set_postprocess_options(self, options: Mapping[str, Any] | None) -> dict[str, bool]:
        """Update the 5-stage post-processing switch map cleanly."""
        normalized = normalize_postprocess_options(options)
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self.postprocess_options = normalized
        return dict(normalized)

    def reload(self) -> bool:
        """Clear cached speaker registrations and re-initialize engine on next call."""
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self._preset_ready_cache.clear()
            self._file_sha_to_speaker.clear()
            self._init_failed = False
            if self._engine is not None and self._injected_engine is None:
                with contextlib.suppress(Exception):
                    self._engine.close()
                self._engine = None
        return self.is_real_model_ready()

    def close(self) -> None:
        """Release underlying engine resources cleanly."""
        with _GLOBAL_ENGINE_LOCK, self._lock:
            self._preset_ready_cache.clear()
            self._file_sha_to_speaker.clear()
            if self._engine is not None and self._injected_engine is None:
                with contextlib.suppress(Exception):
                    self._engine.close()
                self._engine = None


__all__ = [
    "DEFAULT_TAU",
    "ENGINE_NAME_OPENVOICE_MELO",
    "MAX_MIX_SOURCES",
    "MAX_TEXT_CHARS",
    "NOT_READY_MESSAGE",
    "OpenVoiceMixerTTSEngine",
    "READY_STAMP_FILENAME",
    "SUPPORTED_LANGUAGES",
    "split_text_for_voicemixer",
]
