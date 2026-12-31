"""Retired OpenVoice V2 + MeloTTS compatibility stub.

The unredistributable ``vendor/voice-mixer`` sidecar and OpenVoice V2 / MeloTTS
implementation have been removed in 0.7.8. Supported TTS engines are:
- ``low`` / ``medium``: GPT-SoVITS v2ProPlus (ZH / EN)
- ``high``: Fun-CosyVoice3-0.5B-2512 GGUF (ZH / EN)
- ``xhigh``: IndexTTS 2.5 Q8_0 (ZH / EN)

This module retains only lightweight symbol/class compatibility so legacy
imports or type checks fail gracefully with an explicit unavailable status.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SUPPORTED_TTS_LANGUAGES,
    SynthesizedAudio,
    normalize_tts_language,
)
from openvts_live.tts.reference_import import (
    _LAST_TRANSCODE_REPORT,
    decode_pyav_audio_to_samples,
    is_valid_transcoded_wav,
    transcode_audio_to_wav,
    transcode_audio_to_wav_with_report,
)
from openvts_live.tts.segmenter import split_text_for_tts

ENGINE_NAME_OPENVOICE_MELO = "openvoice-v2-melo"
OPENVOICE_V2_VECTOR_MODEL_VERSION = "openvoice-v2"
MAX_MIX_SOURCES: int = 4
MAX_TEXT_CHARS: int = 280
READY_STAMP_FILENAME = ".voicelab_ready.json"
SUPPORTED_LANGUAGES: tuple[str, ...] = SUPPORTED_TTS_LANGUAGES
NOT_READY_MESSAGE = (
    "旧版 OpenVoice V2 + MeloTTS 引擎已移除；"
    "请使用受支持的四档中/英文引擎（GPT-SoVITS v2ProPlus / CosyVoice3 / IndexTTS 2.5）。"
)

_GLOBAL_ENGINE_LOCK = threading.RLock()
_AUTO_INJECTED_HF_ENDPOINT: str | None = None


def _normalize_language(language: str | None) -> str:
    return normalize_tts_language(language, allow_legacy_jp=False)


def clear_melo_bert_device_caches() -> None:
    """No-op compatibility stub (MeloTTS has been removed)."""


def _configure_voicelab_env(runtime_dir: str | Path) -> dict[str, Path]:
    """Pure-Python runtime cache/env helper (never imports removed vendor/voice-mixer)."""
    global _AUTO_INJECTED_HF_ENDPOINT
    rt = Path(runtime_dir).expanduser().resolve()
    dirs: dict[str, Path] = {
        "runtime_dir": rt,
        "checkpoints": rt / "checkpoints",
        "voices": rt / "voices",
        "synthetic": rt / "synthetic",
        "cache": rt / "cache",
        "hf_home": rt / "cache" / "huggingface",
        "nltk_data": rt / "nltk_data",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["VOICELAB_CHECKPOINTS_DIR"] = str(dirs["checkpoints"])
    os.environ["VOICELAB_VOICES_DIR"] = str(dirs["voices"])
    os.environ["VOICELAB_SYNTHETIC_DIR"] = str(dirs["synthetic"])
    os.environ["VOICELAB_CACHE_DIR"] = str(dirs["cache"])
    os.environ["HF_HOME"] = str(dirs["hf_home"])
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ["NLTK_DATA"] = str(dirs["nltk_data"])
    os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = "1"

    nltk_mod = sys.modules.get("nltk")
    if nltk_mod is not None:
        nltk_data_obj = getattr(nltk_mod, "data", None)
        if nltk_data_obj is not None and hasattr(nltk_data_obj, "path"):
            nltk_data_obj.path = [str(dirs["nltk_data"])]

    stamp_path = rt / READY_STAMP_FILENAME
    stamp_endpoint = ""
    if stamp_path.is_file():
        with contextlib.suppress(Exception):
            payload = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                stamp_endpoint = str(payload.get("hf_endpoint") or "").strip().rstrip("/")

    if stamp_endpoint:
        current_ep = str(os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
        if not current_ep or (_AUTO_INJECTED_HF_ENDPOINT and current_ep == _AUTO_INJECTED_HF_ENDPOINT):
            os.environ["HF_ENDPOINT"] = stamp_endpoint
            _AUTO_INJECTED_HF_ENDPOINT = stamp_endpoint
            for mod_name in ("huggingface_hub.constants", "huggingface_hub.file_download"):
                mod = sys.modules.get(mod_name)
                if mod is not None:
                    setattr(mod, "ENDPOINT", stamp_endpoint)
                    setattr(
                        mod,
                        "HUGGINGFACE_CO_URL_TEMPLATE",
                        f"{stamp_endpoint}/{{repo_id}}/resolve/{{revision}}/{{filename}}",
                    )
            hf_api_mod = sys.modules.get("huggingface_hub.hf_api")
            if hf_api_mod is not None:
                setattr(hf_api_mod, "ENDPOINT", stamp_endpoint)
                api_obj = getattr(hf_api_mod, "api", None)
                if api_obj is not None and hasattr(api_obj, "endpoint"):
                    api_obj.endpoint = stamp_endpoint
            tf_hub_mod = sys.modules.get("transformers.utils.hub")
            if tf_hub_mod is not None:
                setattr(tf_hub_mod, "HUGGINGFACE_CO_RESOLVE_ENDPOINT", stamp_endpoint)
                setattr(
                    tf_hub_mod,
                    "HUGGINGFACE_CO_PREFIX",
                    f"{stamp_endpoint}/{{model_id}}/resolve/{{revision}}/{{filename}}",
                )
    return dirs


def refresh_voicelab_import_paths(runtime_dir: str | Path | None = None) -> None:
    """No-op compatibility stub (vendor/voice-mixer has been removed)."""
    _ = runtime_dir


def has_voicelab_python_deps(
    runtime_dir: str | Path | None = None,
    *,
    check_nltk: bool = False,
) -> tuple[bool, list[str]]:
    """Always report unavailable because OpenVoice V2 / voice-mixer is removed."""
    _ = (runtime_dir, check_nltk)
    return False, ["openvoice_v2_removed"]


def split_text_for_voicemixer(text: str, *, max_chars: int = 120) -> list[str]:
    """Compatibility text splitter delegating to the project's pure-Python segmenter."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    return split_text_for_tts(cleaned, max_chars=max_chars)


class OpenVoiceMixerTTSEngine:
    """Retired compatibility stub that always reports unavailable (never runs legacy vendor code)."""

    engine_name: str = ENGINE_NAME_OPENVOICE_MELO

    def __init__(
        self,
        runtime_dir: str | Path | None = None,
        *,
        language: str = "ZH",
        device: str = "cpu",
        fallback_to_cpu: bool = True,
        postprocess_options: Any | None = None,
        speed_multiplier: float = 1.0,
        **_kwargs: Any,
    ) -> None:
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self.language = str(language or "ZH").strip().upper() or "ZH"
        self.requested_device = str(device or "cpu").strip().lower()
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.postprocess_options = postprocess_options
        self.speed_multiplier = float(speed_multiplier)
        self._closed = False
        self._sample_rate = 24000

    def is_real_model_ready(self) -> bool:
        return False

    def runtime_status(self) -> dict[str, Any]:
        return {
            "ready": False,
            "removed": True,
            "engine": ENGINE_NAME_OPENVOICE_MELO,
            "language": self.language,
            "device": "cpu",
            "openvoice_watermark_enabled": False,
            "status": NOT_READY_MESSAGE,
        }

    def set_language(self, language: str) -> None:
        self.language = str(language or "ZH").strip().upper() or "ZH"

    def soft_cancel_inflight(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        **_kwargs: Any,
    ) -> SynthesizedAudio:
        resolved_voice_id = str(getattr(voice_profile, "id", "") or voice_id or "")
        return SynthesizedAudio(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=self._sample_rate,
            duration_sec=0.0,
            voice_id=resolved_voice_id,
            text=(text or "").strip(),
            engine_name=ENGINE_NAME_FALLBACK,
            blend_applied=False,
            blend_fallback_reason=NOT_READY_MESSAGE,
            synthesis_mode_detail=NOT_READY_MESSAGE,
            warnings=(NOT_READY_MESSAGE,),
        )

    @staticmethod
    def _decode_pyav_audio_to_samples(
        source_path: Path,
        target_sr: int = 24000,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return decode_pyav_audio_to_samples(source_path, target_sr=target_sr, **kwargs)

    @classmethod
    def _transcode_audio_to_wav_with_report(
        cls,
        source_path: Path,
        dest_wav: Path,
        target_sr: int = 24000,
    ) -> tuple[Path, dict[str, Any]]:
        return transcode_audio_to_wav_with_report(
            source_path,
            dest_wav,
            target_sr=target_sr,
            pyav_decoder=cls._decode_pyav_audio_to_samples,
        )

    @classmethod
    def _transcode_audio_to_wav(
        cls,
        source_path: Path,
        dest_wav: Path,
        target_sr: int = 24000,
    ) -> Path:
        out_path, report = cls._transcode_audio_to_wav_with_report(
            source_path, dest_wav, target_sr=target_sr
        )
        _LAST_TRANSCODE_REPORT.value = (str(dest_wav), dict(report or {}))
        return out_path

    @staticmethod
    def _is_valid_transcoded_wav(path: Path) -> bool:
        return is_valid_transcoded_wav(path)

    def _register_file_recording(self, storage: Any, audio_path: str | Path) -> str:
        """Compatibility reference-audio registration helper using pure-Python transcoding."""
        src = Path(audio_path)
        resolved_key = str(src.resolve()) if src.exists() else str(src)
        speaker = f"f_{hashlib.sha256(resolved_key.encode('utf-8')).hexdigest()[:16]}"
        if src.suffix.lower() == ".wav" and self._is_valid_transcoded_wav(src):
            storage.add_recording(
                speaker,
                src,
                original_filename=src.name,
                source="upload",
                move=False,
            )
            return speaker
        tmp_dir = Path(tempfile.mkdtemp(prefix="ovts_reg_"))
        tmp_wav = tmp_dir / f"{src.stem or 'recording'}.wav"
        try:
            self._transcode_audio_to_wav(src, tmp_wav, target_sr=24000)
            storage.add_recording(
                speaker,
                tmp_wav,
                original_filename=f"{src.stem or 'recording'}.wav",
                source="upload",
                move=True,
            )
            return speaker
        finally:
            with contextlib.suppress(OSError):
                tmp_wav.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                tmp_dir.rmdir()


__all__ = [
    "ENGINE_NAME_OPENVOICE_MELO",
    "MAX_MIX_SOURCES",
    "MAX_TEXT_CHARS",
    "NOT_READY_MESSAGE",
    "OPENVOICE_V2_VECTOR_MODEL_VERSION",
    "OpenVoiceMixerTTSEngine",
    "READY_STAMP_FILENAME",
    "SUPPORTED_LANGUAGES",
    "_AUTO_INJECTED_HF_ENDPOINT",
    "_GLOBAL_ENGINE_LOCK",
    "_LAST_TRANSCODE_REPORT",
    "_configure_voicelab_env",
    "_normalize_language",
    "clear_melo_bert_device_caches",
    "has_voicelab_python_deps",
    "refresh_voicelab_import_paths",
    "split_text_for_voicemixer",
]
