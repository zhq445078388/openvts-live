"""Pure-CPU SenseVoice-Small ASR backend wrapper and model status helpers."""

from __future__ import annotations

import importlib.util
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from openvts_live.stt.vad import find_silero_model

logger = logging.getLogger(__name__)

try:
    import sherpa_onnx as _sherpa_onnx
except ImportError:  # pragma: no cover - optional audio dependency
    _sherpa_onnx = None  # type: ignore[assignment]

_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_KNOWN_LANG_TAGS = frozenset({"zh", "en", "ja", "ko", "yue", "auto", "nospeech"})
_KNOWN_EMOTION_TAGS = frozenset(
    {
        "HAPPY",
        "SAD",
        "ANGRY",
        "NEUTRAL",
        "FEARFUL",
        "DISGUSTED",
        "SURPRISED",
        "EMO_UNKNOWN",
    }
)
# SenseVoice audio-event tags worth surfacing (plain "Speech"/"Event_UNK" are omitted).
_KNOWN_AUDIO_EVENT_TAGS: dict[str, str] = {
    "LAUGHTER": "Laughter",
    "APPLAUSE": "Applause",
    "CRY": "Cry",
    "COUGH": "Cough",
    "SNEEZE": "Sneeze",
    "BREATH": "Breath",
    "BGM": "BGM",
}


@dataclass(frozen=True, slots=True)
class ASRResult:
    """Normalized transcription result emitted by an ``ASRBackend``."""

    text: str
    language: str = ""
    emotion: str = ""
    duration_s: float = 0.0
    backend: str = ""
    audio_events: tuple[str, ...] = ()


@runtime_checkable
class ASRBackend(Protocol):
    """Protocol implemented by offline speech-to-text backends."""

    @property
    def backend_name(self) -> str:
        """Human-readable backend identifier."""
        ...

    @property
    def is_ready(self) -> bool:
        """Return ``True`` if the backend can actively transcribe audio."""
        ...

    def transcribe(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe a mono float32 waveform segment."""
        ...


def _normalize_tag(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    match = _TAG_RE.fullmatch(cleaned)
    return match.group(1).strip() if match else cleaned


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def parse_sensevoice_text(
    raw_text: str,
    *,
    lang: str = "",
    emotion: str = "",
) -> tuple[str, str, str]:
    """Strip inline SenseVoice ``<|tag|>`` markers while preserving language and emotion."""
    resolved_lang = _normalize_tag(lang)
    resolved_emotion = _normalize_tag(emotion)

    for tag in _TAG_RE.findall(raw_text):
        token = tag.strip()
        lowered = token.lower()
        upper = token.upper()
        if not resolved_lang and lowered in _KNOWN_LANG_TAGS:
            resolved_lang = lowered
        elif not resolved_emotion and upper in _KNOWN_EMOTION_TAGS:
            resolved_emotion = upper

    cleaned_text = _TAG_RE.sub("", raw_text).strip()
    return cleaned_text, resolved_lang, resolved_emotion


def extract_sensevoice_audio_events(raw_text: str, *, event: str = "") -> tuple[str, ...]:
    """Collect SenseVoice audio-event tags (Laughter/Applause/Cry/Cough …) in order.

    ``event`` is the recognizer's separate event field (e.g. sherpa-onnx ``result.event``);
    inline ``<|Laughter|>`` markers in ``raw_text`` are read as well. Plain ``Speech`` and
    unknown tags are ignored.
    """
    found: list[str] = []
    candidates = [_normalize_tag(event)] if event else []
    candidates.extend(tag.strip() for tag in _TAG_RE.findall(raw_text or ""))
    for token in candidates:
        canonical = _KNOWN_AUDIO_EVENT_TAGS.get(token.upper())
        if canonical and canonical not in found:
            found.append(canonical)
    return tuple(found)


def _pick_model_in_dir(directory: Path) -> tuple[Path, Path] | None:
    tokens_path = directory / "tokens.txt"
    if not _is_nonempty_file(tokens_path):
        return None
    for candidate_name in ("model.int8.onnx", "model.onnx"):
        candidate = directory / candidate_name
        if _is_nonempty_file(candidate):
            return candidate, tokens_path
    return None


def find_sensevoice_models(models_dir: str | Path | None) -> tuple[Path, Path] | None:
    """Auto-discover ``(model_path, tokens_path)`` for SenseVoice under ``models_dir``.

    Prefers ``model.int8.onnx`` over ``model.onnx``, and prefers directories whose
    name mentions ``sense`` when scanning a shared models root.
    """
    if models_dir is None:
        return None
    root = Path(models_dir)
    if not root.is_dir():
        return None

    direct = _pick_model_in_dir(root)
    if direct is not None:
        return direct

    candidate_dirs = sorted(
        {
            path.parent
            for name in ("model.int8.onnx", "model.onnx")
            for path in root.rglob(name)
            if path.is_file()
        }
    )

    preferred_dirs = [d for d in candidate_dirs if "sense" in d.name.lower()]
    fallback_dirs = [
        d
        for d in candidate_dirs
        if "sense" not in d.name.lower() and "kokoro" not in d.name.lower()
    ]

    for directory in (*preferred_dirs, *fallback_dirs):
        found = _pick_model_in_dir(directory)
        if found is not None:
            return found

    return None


def get_stt_model_status(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect local STT/VAD dependencies and model files without raising."""
    sherpa_available = importlib.util.find_spec("sherpa_onnx") is not None
    sounddevice_available = importlib.util.find_spec("sounddevice") is not None

    silero_path = find_silero_model(models_dir)
    sv_pair = find_sensevoice_models(models_dir)

    silero_ready = silero_path is not None and sherpa_available
    sensevoice_ready = sv_pair is not None and sherpa_available

    if sensevoice_ready and silero_ready:
        status = "ready"
        message = "STT 就绪: 已检测到 SenseVoice-Small 与 Silero VAD (Ready)"
    elif sensevoice_ready:
        status = "degraded"
        message = (
            "STT 部分就绪: 已检测到 SenseVoice-Small，缺少 silero_vad.onnx，"
            "将使用 EnergyVAD 兜底 (Degraded: using EnergyVAD fallback)"
        )
    elif not sherpa_available:
        status = "missing_models"
        message = (
            "STT 未就绪: 未安装 sherpa-onnx 依赖，将使用 NoopASR 与 EnergyVAD "
            "(Missing sherpa-onnx dependency)"
        )
    else:
        status = "missing_models"
        message = (
            "STT 未就绪: 缺少 SenseVoice 模型 (model.int8.onnx/model.onnx + tokens.txt)，"
            "当前将使用 NoopASR (Missing SenseVoice models)"
        )

    return {
        "models_dir": str(models_dir) if models_dir is not None else "",
        "sherpa_onnx_available": sherpa_available,
        "sounddevice_available": sounddevice_available,
        "silero_vad": {
            "available": silero_path is not None,
            "ready": silero_ready,
            "path": str(silero_path) if silero_path is not None else None,
            "backend": "silero-vad" if silero_ready else "energy-vad",
        },
        "sensevoice": {
            "available": sv_pair is not None,
            "ready": sensevoice_ready,
            "model_path": str(sv_pair[0]) if sv_pair is not None else None,
            "tokens_path": str(sv_pair[1]) if sv_pair is not None else None,
            "backend": "sensevoice-sherpa-onnx" if sensevoice_ready else "noop",
        },
        "asr_ready": sensevoice_ready,
        "vad_ready": silero_ready,
        "ready": sensevoice_ready,
        "status": status,
        "message": message,
    }


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


class NoopASR:
    """Safe offline stub returned when SenseVoice models are unavailable."""

    @property
    def backend_name(self) -> str:
        """Return backend identifier."""
        return "noop"

    @property
    def is_ready(self) -> bool:
        """Always ``False`` because no real ASR model is loaded."""
        return False

    def transcribe(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Return an empty transcription result without raising."""
        audio = _to_mono_float32(samples_16k)
        duration_s = float(audio.size) / float(sample_rate) if sample_rate > 0 else 0.0
        return ASRResult(
            text="",
            language="",
            emotion="",
            duration_s=duration_s,
            backend=self.backend_name,
        )


class SenseVoiceASR:
    """Pure-CPU SenseVoice-Small wrapper via ``sherpa_onnx.OfflineRecognizer``."""

    def __init__(
        self,
        model_path: str | Path,
        tokens_path: str | Path,
        *,
        language: str = "auto",
        use_itn: bool = True,
        num_threads: int = 2,
        sample_rate: int = 16000,
        provider: str = "cpu",
    ) -> None:
        if _sherpa_onnx is None:
            raise RuntimeError("sherpa-onnx is not installed; cannot initialize SenseVoiceASR")

        model_file = Path(model_path)
        tokens_file = Path(tokens_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"SenseVoice model not found: {model_file}")
        if not tokens_file.is_file():
            raise FileNotFoundError(f"SenseVoice tokens file not found: {tokens_file}")

        self.model_path = model_file
        self.tokens_path = tokens_file
        self.sample_rate = int(sample_rate)
        self._lock = threading.Lock()
        self._recognizer = _sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=int(num_threads),
            sample_rate=self.sample_rate,
            provider=provider,
            language=language,
            use_itn=bool(use_itn),
        )

    @property
    def backend_name(self) -> str:
        """Return backend identifier."""
        return "sensevoice-sherpa-onnx"

    @property
    def is_ready(self) -> bool:
        """Return ``True`` once the ONNX recognizer is initialized."""
        return True

    def transcribe(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """Transcribe a 16kHz mono float32 waveform segment on CPU."""
        audio = _to_mono_float32(samples_16k)
        rate = int(sample_rate) if sample_rate > 0 else self.sample_rate
        duration_s = float(audio.size) / float(rate) if rate > 0 else 0.0
        if audio.size == 0:
            return ASRResult(
                text="",
                language="",
                emotion="",
                duration_s=0.0,
                backend=self.backend_name,
            )

        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(rate, audio)
            self._recognizer.decode_stream(stream)
            result = stream.result

        raw_text = str(getattr(result, "text", "") or "")
        raw_lang = str(getattr(result, "lang", "") or "")
        raw_emotion = str(getattr(result, "emotion", "") or "")
        raw_event = str(getattr(result, "event", "") or "")
        text, language, emotion = parse_sensevoice_text(
            raw_text,
            lang=raw_lang,
            emotion=raw_emotion,
        )
        return ASRResult(
            text=text,
            language=language,
            emotion=emotion,
            duration_s=duration_s,
            backend=self.backend_name,
            audio_events=extract_sensevoice_audio_events(raw_text, event=raw_event),
        )


def create_asr(
    models_dir: str | Path | None = None,
    *,
    language: str = "auto",
    use_itn: bool = True,
    num_threads: int = 2,
    sample_rate: int = 16000,
) -> ASRBackend:
    """Create ``SenseVoiceASR`` when models are present, else return ``NoopASR``."""
    found = find_sensevoice_models(models_dir)
    if found is not None and _sherpa_onnx is not None:
        model_path, tokens_path = found
        try:
            asr = SenseVoiceASR(
                model_path,
                tokens_path,
                language=language,
                use_itn=use_itn,
                num_threads=num_threads,
                sample_rate=sample_rate,
            )
            logger.info("Initialized SenseVoiceASR from %s", model_path)
            return asr
        except Exception as exc:
            logger.warning(
                "Failed to load SenseVoiceASR from %s (%s); falling back to NoopASR",
                model_path,
                exc,
            )
    else:
        reason = (
            "sherpa-onnx not installed"
            if found is not None
            else f"SenseVoice models not found under {models_dir!r}"
        )
        logger.warning("Using NoopASR fallback (%s)", reason)
    return NoopASR()


__all__ = [
    "ASRBackend",
    "ASRResult",
    "NoopASR",
    "SenseVoiceASR",
    "create_asr",
    "find_sensevoice_models",
    "get_stt_model_status",
    "parse_sensevoice_text",
]
