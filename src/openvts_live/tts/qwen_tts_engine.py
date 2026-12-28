"""Ultra-high (``xhigh``) tier TTS engine backed by Qwen3-TTS 1.7B via isolated sidecar worker.

Runs ``Qwen3-TTS-12Hz-1.7B-CustomVoice`` (native ``instruct`` emotion control,
9 built-in speakers) and ``Qwen3-TTS-12Hz-1.7B-Base`` (zero-shot ICL & x-vector
voice cloning plus weighted multi-track x-vector blending) inside a dedicated
isolated Python venv subprocess so ``transformers==4.57.3`` / ``qwen-tts==0.1.1``
never conflict with the host interpreter's dependencies.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import inspect
import json
import logging
import math
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from openvts_live.storage import qwen_models as models
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SynthesizedAudio,
    _clamp_speed,
    _clamp_speed_multiplier,
    describe_exception,
)
from openvts_live.tts.gpu_runtime import (
    detect_torch_gpu_runtime,
    format_gpu_backend_label,
    normalize_device_preference,
)
from openvts_live.tts.pitch import (
    shift_pitch_formant_preserving,
    time_stretch_preserving_pitch,
)
from openvts_live.tts.postprocess import (
    normalize_postprocess_options,
    postprocess_audio,
)
from openvts_live.tts.progress import (
    PreviewQueueCancelled,
    PreviewQueueTimeout,
    TTSProgressEvent,
    acquire_locks_cancellable,
    coerce_progress_event,
    device_fallback_warning,
)
from openvts_live.tts.voicemixer_engine import _read_wav_file

logger = logging.getLogger(__name__)

ENGINE_NAME_QWEN3_TTS = "qwen3-tts-1.7b"
QWEN_READY_STAMP_FILENAME = ".qwen_tts_ready.json"
DEFAULT_QWEN_CUSTOM_MODEL_ID = models.CUSTOM
DEFAULT_QWEN_BASE_MODEL_ID = models.BASE
NOT_READY_MESSAGE = "超高档语音引擎（Qwen3-TTS 1.7B）尚未安装"
SUPPORTED_LANGUAGES: tuple[str, ...] = ("ZH", "EN", "JP")
VALID_MODEL_MODES: tuple[str, ...] = ("auto", "custom_voice", "base")
DEFAULT_EMOTION_INTENSITY = 0.7

QWEN_CUSTOM_SPEAKERS: dict[str, dict[str, str]] = {
    "Vivian": {
        "lang": "ZH",
        "gender": "female",
        "desc": "Bright, slightly edgy young female voice",
    },
    "Serena": {"lang": "ZH", "gender": "female", "desc": "Warm, gentle young female voice"},
    "Uncle_Fu": {"lang": "ZH", "gender": "male", "desc": "Seasoned, mellow low male voice"},
    "Dylan": {"lang": "ZH", "gender": "male", "desc": "Youthful Beijing male voice"},
    "Eric": {"lang": "ZH", "gender": "male", "desc": "Lively Chengdu male voice"},
    "Ryan": {"lang": "EN", "gender": "male", "desc": "Dynamic male voice with clear rhythm"},
    "Aiden": {"lang": "EN", "gender": "male", "desc": "Sunny American male voice"},
    "Ono_Anna": {"lang": "JP", "gender": "female", "desc": "Playful Japanese female voice"},
    "Sohee": {
        "lang": "EN",
        "gender": "female",
        "desc": "Warm expressive Korean/multilingual female voice",
    },
}

_DEFAULT_SPEAKER_BY_LANG: dict[str, str] = {
    "ZH": "Vivian",
    "EN": "Ryan",
    "JP": "Ono_Anna",
}

_EMOTION_ALIAS_MAP: dict[str, str] = {
    "neutral": "neutral",
    "normal": "neutral",
    "none": "neutral",
    "中性": "neutral",
    "正常": "neutral",
    "无": "neutral",
    "happy": "happy",
    "smile": "happy",
    "开心": "happy",
    "快乐": "happy",
    "高兴": "happy",
    "愉快": "happy",
    "微笑": "happy",
    "excited": "excited",
    "兴奋": "excited",
    "活泼": "excited",
    "激动": "excited",
    "元气": "excited",
    "gentle": "gentle",
    "温柔": "gentle",
    "柔和": "gentle",
    "轻柔": "gentle",
    "体贴": "gentle",
    "sad": "sad",
    "委屈": "sad",
    "难过": "sad",
    "伤心": "sad",
    "失落": "sad",
    "沮丧": "sad",
    "surprised": "surprised",
    "惊讶": "surprised",
    "吃惊": "surprised",
    "震惊": "surprised",
    "angry": "angry",
    "生气": "angry",
    "愤怒": "angry",
    "不满": "angry",
    "恼火": "angry",
    "shy": "shy",
    "害羞": "shy",
    "羞涩": "shy",
    "不好意思": "shy",
    "腼腆": "shy",
    "emphasis": "emphasis",
    "强调": "emphasis",
    "认真": "emphasis",
    "playful": "playful",
    "撒娇": "playful",
    "调皮": "playful",
    "俏皮": "playful",
    "thinking": "thinking",
    "思考": "thinking",
    "friendly": "friendly",
    "友好": "friendly",
    "亲切": "friendly",
    "热情": "friendly",
    "calm": "calm",
    "平静": "calm",
    "冷静": "calm",
    "沉稳": "calm",
    "从容": "calm",
    "平和": "calm",
    "serious": "serious",
    "严肃": "serious",
    "庄重": "serious",
    "郑重": "serious",
    "questioning": "questioning",
    "curious": "questioning",
    "疑问": "questioning",
    "好奇": "questioning",
    "疑惑": "questioning",
    "fearful": "fearful",
    "scared": "fearful",
    "afraid": "fearful",
    "nervous": "fearful",
    "害怕": "fearful",
    "恐惧": "fearful",
    "紧张": "fearful",
    "慌张": "fearful",
    "disgusted": "disgusted",
    "speechless": "disgusted",
    "嫌弃": "disgusted",
    "厌恶": "disgusted",
    "鄙视": "disgusted",
    "无语": "disgusted",
    "crying": "crying",
    "tearful": "crying",
    "sobbing": "crying",
    "哭腔": "crying",
    "哽咽": "crying",
    "啜泣": "crying",
    "委屈哭": "crying",
    "proud": "proud",
    "smug": "proud",
    "confident": "proud",
    "得意": "proud",
    "骄傲": "proud",
    "炫耀": "proud",
    "臭屁": "proud",
    "tired": "tired",
    "sleepy": "tired",
    "lazy": "tired",
    "exhausted": "tired",
    "疲惫": "tired",
    "困倦": "tired",
    "慵懒": "tired",
    "有气无力": "tired",
    "累": "tired",
    "embarrassed": "embarrassed",
    "awkward": "embarrassed",
    "尴尬": "embarrassed",
    "窘迫": "embarrassed",
    "社死": "embarrassed",
    "tsundere": "tsundere",
    "pouty": "tsundere",
    "傲娇": "tsundere",
    "闹别扭": "tsundere",
    "赌气": "tsundere",
    "嘴硬": "tsundere",
    "sarcastic": "sarcastic",
    "teasing": "sarcastic",
    "嘲讽": "sarcastic",
    "阴阳怪气": "sarcastic",
    "吐槽": "sarcastic",
    "调侃": "sarcastic",
}

_EMOTION_INSTRUCT_ZH: dict[str, str] = {
    "happy": "用开心愉快、带着笑意的语气说话",
    "excited": "用非常兴奋、元气满满、活泼热烈的语气说话",
    "gentle": "用温柔轻柔、温暖体贴的语气说话",
    "sad": "用委屈难过、低落轻声的语气说话",
    "surprised": "用惊讶吃惊、语气上扬的语气说话",
    "angry": "用生气愤怒、语气坚定锐利的语气说话",
    "shy": "用害羞羞涩、略带犹豫轻声的语气说话",
    "emphasis": "用认真强调、吐字清晰有力的语气说话",
    "playful": "用调皮俏皮、略带撒娇笑意的语气说话",
    "thinking": "用若有所思、缓慢思考的语气说话",
    "friendly": "用友好亲切、热情自然、让人如沐春风的语气说话",
    "calm": "用冷静沉稳、从容不迫、安定清晰的语气说话",
    "serious": "用严肃庄重、郑重认真的语气说话",
    "questioning": "用带着疑问和好奇、句尾微微上扬的语气说话",
    "fearful": "紧张害怕、略带发颤或压低声音但吐字清晰的语气",
    "disgusted": "略带嫌弃、无语、微皱眉头的吐槽语气，不要过度夸张",
    "crying": "带着明显哭腔和哽咽感、声音微颤地说话，保持自然不刻意做作",
    "proud": "得意洋洋、自信满满、带点小骄傲和轻快笑意的语气",
    "tired": "疲惫慵懒、略带困意和有气无力、语速偏慢放松的语气",
    "embarrassed": "有些尴尬窘迫、微带犹豫和干笑掩饰的语气",
    "tsundere": "带着点傲娇、嘴硬心软、微微赌气又不失可爱的语气",
    "sarcastic": "带着调侃、吐槽和轻微阴阳怪气的戏谑语气，保持自然分寸",
}

_EMOTION_INSTRUCT_EN: dict[str, str] = {
    "happy": "Speak happily with a bright, smiling tone",
    "excited": "Speak with high excitement, energy, and enthusiasm",
    "gentle": "Speak gently in a warm, soft, and caring tone",
    "sad": "Speak sadly with a low, sorrowful, and fragile tone",
    "surprised": "Speak in surprise with raised pitch and amazement",
    "angry": "Speak angrily with a sharp, firm, and intense tone",
    "shy": "Speak shyly in a soft, hesitant, bashful tone",
    "emphasis": "Speak seriously with clear emphasis and conviction",
    "playful": "Speak playfully in a teasing, cheerful, charming tone",
    "thinking": "Speak thoughtfully in a calm, pondering tone",
    "friendly": "Speak warmly in a friendly, welcoming, approachable tone",
    "calm": "Speak calmly in a steady, composed, reassuring tone",
    "serious": "Speak seriously in a solemn, earnest, dignified tone",
    "questioning": "Speak curiously with a questioning tone and rising inflection",
    "fearful": "Speak fearfully and nervously with a slightly trembling, tense tone",
    "disgusted": "Speak with mild disgust, annoyance, and an unimpressed, deadpan tone",
    "crying": "Speak with a tearful, choking-up voice on the verge of crying",
    "proud": "Speak proudly and smugly with bright confidence and a self-satisfied smile",
    "tired": "Speak in a tired, sleepy, languid, low-energy tone at a relaxed pace",
    "embarrassed": "Speak awkwardly and embarrassedly with slight hesitation",
    "tsundere": (
        "Speak in a pouty, tsundere tone—slightly prickly on the surface yet affectionate "
        "underneath"
    ),
    "sarcastic": "Speak in a teasing, witty, mildly sarcastic tone",
}

_EMOTION_INSTRUCT_JP: dict[str, str] = {
    "happy": "嬉しそうで明るく笑顔のトーンで話してください",
    "excited": "とても興奮して元気いっぱいのテンションで話してください",
    "gentle": "優しく穏やかで温かいトーンで話してください",
    "sad": "悲しそうで少し落ち込んだ弱々しいトーンで話してください",
    "surprised": "驚いた様子でトーンを上げて話してください",
    "angry": "怒った様子で強く鋭いトーンで話してください",
    "shy": "恥ずかしそうで少し控えめなトーンで話してください",
    "emphasis": "真剣に強調してハッキリと力強く話してください",
    "playful": "茶目っ気があって可愛らしくからかうように話してください",
    "thinking": "考え込むようにゆっくり落ち着いたトーンで話してください",
    "friendly": "親しみやすく温かい、フレンドリーなトーンで話してください",
    "calm": "冷静で落ち着いており、余裕のあるトーンで話してください",
    "serious": "真剣で重みのある、丁寧で厳粛なトーンで話してください",
    "questioning": "疑問や好奇心を込めて、語尾を軽く上げて話してください",
    "fearful": "怯えて少し震えた、緊張感のあるトーンで話してください",
    "disgusted": "少し呆れて嫌そうな、冷めたトーンで話してください",
    "crying": "涙声で声を震わせながら、少し言葉に詰まるように話してください",
    "proud": "得意げで自信満々に、ちょっと自慢するような明るいトーンで話してください",
    "tired": "疲れて眠そうに、力の抜けたゆったりしたトーンで話してください",
    "embarrassed": "気まずくて照れくさそうに、少し言葉を選びながら話してください",
    "tsundere": "ツンデレっぽく、少し拗ねて強がりながらも可愛らしいトーンで話してください",
    "sarcastic": "皮肉っぽく、少しからかうようなユーモラスなトーンで話してください",
}

_SPEAKING_STYLE_ALIASES: dict[str, str] = {
    "whisper": "whisper",
    "悄悄话": "whisper",
    "耳语": "whisper",
    "低语": "whisper",
    "breathy": "breathy",
    "气声": "breathy",
    "轻喘": "breathy",
}

_SPEAKING_STYLE_INSTRUCT_ZH: dict[str, str] = {
    "whisper": "用轻声耳语、贴近麦克风说悄悄话的语气说话",
    "breathy": "用轻柔带气声、呼吸感明显的语气说话",
}

_SPEAKING_STYLE_INSTRUCT_EN: dict[str, str] = {
    "whisper": "Speak in a soft, intimate whisper",
    "breathy": "Speak in a soft, airy, breathy voice",
}

_SPEAKING_STYLE_INSTRUCT_JP: dict[str, str] = {
    "whisper": "耳元で囁くような小さなウィスパーボイスで話してください",
    "breathy": "息を多めに含んだ柔らかくエアリーな声で話してください",
}

_INTENSITY_RE = re.compile(r"^\s*([^\s:：]+)\s*[:：]\s*([^\s]+)\s*$")
_ACTIVE_CLIENTS: weakref.WeakSet[SubprocessQwenWorkerClient] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


class _WorkerStructuredError(RuntimeError):
    """Raised when the worker returned a valid JSON ``ok: false`` error (do not restart)."""


class _WorkerCancelledError(RuntimeError):
    """Raised when an in-flight worker request was explicitly cancelled/aborted."""


def _ensure_atexit_cleanup() -> None:
    global _ATEXIT_REGISTERED
    if _ATEXIT_REGISTERED:
        return
    _ATEXIT_REGISTERED = True

    def _cleanup_all() -> None:
        for client in list(_ACTIVE_CLIENTS):
            with contextlib.suppress(Exception):
                client.close()

    atexit.register(_cleanup_all)


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    with contextlib.suppress(OSError):
        if proc.stdin is not None:
            proc.stdin.close()
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=2.0)
    for stream_name in ("stdout", "stderr"):
        stream = getattr(proc, stream_name, None)
        with contextlib.suppress(Exception):
            if stream is not None and not stream.closed:
                stream.close()


def _normalize_language(language: str | None) -> str:
    code = (language or "ZH").strip().upper()
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported Qwen3-TTS output language {language!r}; "
            f"expected one of {SUPPORTED_LANGUAGES}"
        )
    return code


def _normalize_model_mode(mode: str | None) -> str:
    raw = (mode or "auto").strip().lower()
    return raw if raw in VALID_MODEL_MODES else "auto"


def _normalize_intensity(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(0.0, min(1.0, num))


def _match_qwen_speaker(name: str | None) -> str | None:
    raw = (name or "").strip()
    if not raw:
        return None
    lower = raw.lower()
    cleaned = raw[5:] if lower.startswith(("qwen_", "qwen:")) else raw
    for spk in QWEN_CUSTOM_SPEAKERS:
        if spk.lower() == lower or spk.lower() == cleaned.lower():
            return spk
    return None


def _resolve_speaker_name(
    name: str | None,
    language: str,
    *,
    voice_profile: Any | None = None,
    configured_speaker: str = "",
) -> str:
    """Resolve the best Qwen CustomVoice speaker from override, VoicePack, or language."""
    # 1. Explicit per-call voice override matching a known Qwen speaker.
    matched = _match_qwen_speaker(name)
    if matched is not None:
        return matched

    # 2. Explicit configured speaker (non-empty setting) wins over pack heuristic.
    cfg_matched = _match_qwen_speaker(configured_speaker)
    if cfg_matched is not None:
        return cfg_matched

    # 3. Map built-in VoicePack gender/tracks/name to a matching Qwen speaker.
    if voice_profile is not None:
        raw_gender = str(getattr(voice_profile, "gender", "") or "").strip().lower()
        pack_name = str(getattr(voice_profile, "name", "") or "").lower()
        dominant_lang = language
        best_weight = -1.0
        for track in list(getattr(voice_profile, "tracks", None) or ()):
            src_type = str(getattr(track, "source_type", "") or "").strip().lower()
            if src_type not in ("builtin", "voicetracksourcetype.builtin"):
                continue
            vid = str(getattr(track, "voice_id", "") or "").lower()
            try:
                w = float(getattr(track, "weight", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(w) or w <= best_weight:
                continue
            if "melo_jp" in vid or vid.startswith("jp"):
                dominant_lang = "JP"
                best_weight = w
            elif "melo_en" in vid or vid.startswith("en"):
                dominant_lang = "EN"
                best_weight = w
            elif "melo_zh" in vid or vid.startswith("zh"):
                dominant_lang = "ZH"
                best_weight = w

        is_male = "male" in raw_gender and "female" not in raw_gender
        is_female = "female" in raw_gender
        if not is_male and not is_female:
            if any(tok in pack_name for tok in ("男声", "男", "male")):
                is_male = True
            elif any(tok in pack_name for tok in ("女声", "女", "female")):
                is_female = True

        energetic = any(
            tok in pack_name for tok in ("热血", "开黑", "活力", "元气", "少年", "sunny")
        )
        gentle = any(tok in pack_name for tok in ("温柔", "慵懒", "夜聊", "轻柔", "gentle", "warm"))
        if is_male:
            if dominant_lang == "EN":
                return "Aiden" if energetic else "Ryan"
            if dominant_lang == "JP":
                return "Ryan"
            return "Dylan" if energetic else "Uncle_Fu"
        if is_female:
            if dominant_lang == "JP":
                return "Ono_Anna"
            if dominant_lang == "EN":
                return "Sohee"
            return "Serena" if gentle else "Vivian"
        return _DEFAULT_SPEAKER_BY_LANG.get(dominant_lang, "Vivian")

    return _DEFAULT_SPEAKER_BY_LANG.get(language, "Vivian")


def build_qwen_emotion_instruct(
    emotion: str | None,
    *,
    language: str = "ZH",
    speed: float = 1.0,
    emotion_intensity: float | None = None,
    speaking_style: str | None = None,
) -> str:
    """Convert emotion, intensity, style, or free-form text into instruct.

    ``speed`` is accepted for signature backward-compatibility only; playback speed
    is applied once via ``time_stretch_preserving_pitch`` in ``QwenTTSEngine.synthesize``
    to avoid double-scaling slow/fast rates.
    """
    _ = speed
    lang = (language or "ZH").strip().upper()
    sep = ", " if lang == "EN" else ("、" if lang == "JP" else "，")

    style_raw = (speaking_style or "").strip()
    style_key = _SPEAKING_STYLE_ALIASES.get(style_raw.lower()) if style_raw else None
    style_hint = ""
    if style_key is not None:
        if lang == "EN":
            style_hint = _SPEAKING_STYLE_INSTRUCT_EN.get(style_key, "")
        elif lang == "JP":
            style_hint = _SPEAKING_STYLE_INSTRUCT_JP.get(style_key, "")
        else:
            style_hint = _SPEAKING_STYLE_INSTRUCT_ZH.get(style_key, "")

    raw = (emotion or "").strip()
    if not raw:
        return style_hint

    suffix_intensity: float | None = None
    token = raw
    match = _INTENSITY_RE.match(raw)
    if match:
        token = match.group(1).strip()
        try:
            parsed_suffix = float(match.group(2).strip())
            if math.isfinite(parsed_suffix):
                suffix_intensity = max(0.0, min(1.0, parsed_suffix))
        except ValueError:
            suffix_intensity = None

    canonical = _EMOTION_ALIAS_MAP.get(token.lower()) or _EMOTION_ALIAS_MAP.get(token)
    if canonical is None:
        # Preserve free-form natural-language instruction directly (append style cue).
        parts = [raw]
        if style_hint and style_hint not in raw:
            parts.append(style_hint)
        return sep.join(parts)

    if canonical == "neutral":
        return style_hint

    explicit_int = _normalize_intensity(emotion_intensity)
    effective_int = (
        explicit_int
        if explicit_int is not None
        else (suffix_intensity if suffix_intensity is not None else DEFAULT_EMOTION_INTENSITY)
    )

    if lang == "EN":
        base = _EMOTION_INSTRUCT_EN.get(canonical, "")
        if effective_int < 0.45:
            base = f"Slightly and subtly, {base[0].lower()}{base[1:]}"
        elif effective_int > 0.78:
            base = f"Strongly and vividly, {base[0].lower()}{base[1:]}"
    elif lang == "JP":
        base = _EMOTION_INSTRUCT_JP.get(canonical, "")
        if effective_int < 0.45:
            base = f"少し控えめに、{base}"
        elif effective_int > 0.78:
            base = f"とても感情を込めて、{base}"
    else:
        base = _EMOTION_INSTRUCT_ZH.get(canonical, "")
        if effective_int < 0.45:
            base = f"略微带一点情绪，{base}"
        elif effective_int > 0.78:
            if canonical == "embarrassed":
                base = f"明显地，{base}"
            else:
                base = f"非常强烈且富有感染力地，{base}"

    parts = [p for p in (base, style_hint) if p]
    return sep.join(parts)


def _resolve_venv_python(venv_dir: Path) -> Path:
    win_py = venv_dir / "Scripts" / "python.exe"
    if win_py.is_file():
        return win_py
    posix_py = venv_dir / "bin" / "python"
    if posix_py.is_file():
        return posix_py
    return win_py


def _discover_sidecar_transcript(audio_path: Path) -> str:
    """Auto-discover adjacent ``<stem>.txt`` or ``reference.txt`` sidecar transcript."""
    candidates = [audio_path.with_suffix(".txt")]
    if audio_path.stem.lower() == "reference":
        candidates.append(audio_path.parent / "reference.txt")
    for cand in candidates:
        if cand.is_file():
            with contextlib.suppress(OSError, UnicodeDecodeError):
                text = cand.read_text(encoding="utf-8").strip()
                if text:
                    return text
    return ""


def _read_ready_stamp(venv_dir: Path) -> dict[str, Any] | None:
    stamp_path = venv_dir / QWEN_READY_STAMP_FILENAME
    if not stamp_path.is_file():
        return None
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def qwen_tts_runtime_status(
    runtime_dir: str | Path = "./data/tts_runtime",
    venv_dir: str | Path | None = None,
    *,
    repos: tuple[str, ...] | None = None,
    hf_home: Path | None = None,
) -> dict[str, Any]:
    """Return read-only readiness status for the isolated Qwen3-TTS 1.7B venv."""
    resolved_venv = (
        Path(venv_dir).expanduser()
        if venv_dir and str(venv_dir).strip()
        else Path(runtime_dir).expanduser() / "qwen_tts_venv"
    )
    stamp = _read_ready_stamp(resolved_venv)
    expected_py = _resolve_venv_python(resolved_venv)
    stamp_py_raw = str(stamp.get("python_exe") or "").strip() if stamp else ""
    py_exe = Path(stamp_py_raw) if stamp_py_raw else expected_py
    stamp_py_matches = False
    if stamp_py_raw:
        with contextlib.suppress(OSError, ValueError):
            stamp_py_matches = os.path.normcase(os.path.abspath(stamp_py_raw)) == (
                os.path.normcase(os.path.abspath(str(expected_py)))
            )
    ready = bool(stamp and stamp.get("ready") and stamp_py_matches and expected_py.is_file())
    runtime = Path(runtime_dir).expanduser()
    if repos is None:
        repos = models.configured_repos()
    missing = tuple(repo for repo in repos if models.find_model(runtime, repo, hf_home) is None)
    external = any(repo not in models.FILES for repo in missing)
    hint = "自定义语音模型不完整，请检查本地目录或缓存。" if external else (
        models.missing_description(runtime, missing)
    )
    return {
        "ready": ready and not missing,
        "engine_ready": ready,
        "missing_models": missing,
        "model_hint": hint,
        "external_missing": external,
        "decoder_upgrade": bool(
            stamp and stamp.get("qwen_tts_version") and not stamp.get("pyav")
            and not (resolved_venv / "Lib/site-packages/av/__init__.py").is_file()
        ),
        "venv_dir": str(resolved_venv),
        "python_exe": str(expected_py if stamp_py_matches else py_exe),
        "qwen_tts_version": str(stamp.get("qwen_tts_version") or "") if stamp else "",
        "transformers_version": str(stamp.get("transformers_version") or "") if stamp else "",
        "gpu_backend": str(stamp.get("gpu_backend") or "") if stamp else "",
        "gpu_name": str(stamp.get("gpu_name") or "") if stamp else "",
        "hf_endpoint": str(stamp.get("hf_endpoint") or "") if stamp else "",
    }


def _worker_script_path() -> Path:
    return Path(__file__).resolve().with_name("qwen_tts_worker.py")


class SubprocessQwenWorkerClient:
    """Thread-safe JSON-lines client owning a single isolated Qwen3-TTS worker subprocess."""

    def __init__(
        self,
        python_exe: Path,
        *,
        device: str = "gpu",
        custom_model_id: str = "",
        base_model_id: str = "",
        hf_endpoint: str = "",
        hf_cache_dir: str | Path | None = None,
        worker_script: Path | None = None,
        request_timeout_sec: float = 120.0,
        reference_timeout_sec: float = 120.0,
        load_timeout_sec: float = 300.0,
    ) -> None:
        self._python_exe = Path(python_exe)
        self._device = device
        self._custom_model_id = custom_model_id
        self._base_model_id = base_model_id
        self._hf_endpoint = hf_endpoint
        self._hf_cache_dir = Path(hf_cache_dir) if hf_cache_dir else None
        self._worker_script = worker_script or _worker_script_path()
        self._request_timeout_sec = float(request_timeout_sec)
        self._reference_timeout_sec = float(reference_timeout_sec)
        self._load_timeout_sec = float(load_timeout_sec)
        self._lock = threading.RLock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._proc_holder: list[subprocess.Popen[str] | None] = [None]
        self._stderr_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stdout_queue: queue.Queue[Any] | None = None
        self._loaded_modes: set[str] = set()
        self._in_flight: bool = False
        self._cancelled_event = threading.Event()
        self._closed = False
        _ensure_atexit_cleanup()
        _ACTIVE_CLIENTS.add(self)
        holder = self._proc_holder
        self._finalizer = weakref.finalize(self, _finalize_holder, holder)

    @staticmethod
    def _drain_stderr(stream: Any) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                cleaned = line.rstrip()
                if cleaned:
                    logger.debug("[qwen-worker] %s", cleaned)
        except Exception:
            pass

    @staticmethod
    def _pump_stdout(stream: Any, out_queue: queue.Queue[Any]) -> None:
        if stream is None:
            out_queue.put(None)
            return
        try:
            for line in stream:
                out_queue.put(line)
        except BaseException as exc:
            with contextlib.suppress(Exception):
                out_queue.put(exc)
        finally:
            with contextlib.suppress(Exception):
                out_queue.put(None)

    def _start_locked(self) -> subprocess.Popen[str]:
        with self._proc_lock:
            if self._closed:
                raise RuntimeError("Qwen3-TTS worker client is closed")
            if self._cancelled_event.is_set():
                raise _WorkerCancelledError("Qwen3-TTS request cancelled")
            if self._proc is not None and self._proc.poll() is None:
                return self._proc

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        # Constructor > non-empty env > default precedence
        if self._device:
            env["OPENVTS_QWEN_DEVICE"] = self._device
        elif not env.get("OPENVTS_QWEN_DEVICE", "").strip():
            env["OPENVTS_QWEN_DEVICE"] = "gpu"
        if self._custom_model_id:
            env["OPENVTS_QWEN_CUSTOM_MODEL_ID"] = self._custom_model_id
        elif not env.get("OPENVTS_QWEN_CUSTOM_MODEL_ID", "").strip():
            env.pop("OPENVTS_QWEN_CUSTOM_MODEL_ID", None)
        if self._base_model_id:
            env["OPENVTS_QWEN_BASE_MODEL_ID"] = self._base_model_id
        elif not env.get("OPENVTS_QWEN_BASE_MODEL_ID", "").strip():
            env.pop("OPENVTS_QWEN_BASE_MODEL_ID", None)
        if self._hf_endpoint and not env.get("HF_ENDPOINT", "").strip():
            env["HF_ENDPOINT"] = self._hf_endpoint
        if self._hf_cache_dir is not None:
            env["HF_HOME"] = str(self._hf_cache_dir)

        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            kwargs["creationflags"] = create_no_window

        cmd = [str(self._python_exe), str(self._worker_script)]
        proc = subprocess.Popen(cmd, **kwargs)
        kill_now = False
        closed_now = False
        out_queue: queue.Queue[Any] | None = None
        with self._proc_lock:
            if self._cancelled_event.is_set() or self._closed:
                kill_now = True
                closed_now = self._closed
            else:
                self._proc = proc
                self._proc_holder[0] = proc
                self._loaded_modes.clear()
                out_queue: queue.Queue[Any] = queue.Queue()
                self._stdout_queue = out_queue
        if kill_now:
            _terminate_proc(proc)
            if closed_now:
                raise RuntimeError("Qwen3-TTS worker client is closed")
            raise _WorkerCancelledError("Qwen3-TTS request cancelled")
        self._stdout_thread = threading.Thread(
            target=type(self)._pump_stdout,
            args=(proc.stdout, out_queue),
            daemon=True,
            name="qwen-tts-worker-stdout",
        )
        self._stdout_thread.start()
        self._stderr_thread = threading.Thread(
            target=type(self)._drain_stderr,
            args=(proc.stderr,),
            daemon=True,
            name="qwen-tts-worker-stderr",
        )
        self._stderr_thread.start()
        return proc

    def is_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def cancel_inflight(self) -> None:
        """Immediately abort an in-flight request without killing an idle warm worker."""
        with self._proc_lock:
            if not self._in_flight:
                return
            self._cancelled_event.set()
            proc = self._proc
            self._proc = None
            self._proc_holder[0] = None
            self._loaded_modes.clear()
        _terminate_proc(proc)

    def _effective_timeout(self, msg: dict[str, Any], override: float | None) -> float:
        if override is not None:
            return float(override)
        if msg.get("cmd") == "synthesize":
            mode = str(msg.get("mode") or "custom_voice").strip().lower()
            model_key = "base" if mode == "voice_clone" else "custom_voice"
            if model_key not in self._loaded_modes:
                return self._load_timeout_sec
        return self._request_timeout_sec

    @staticmethod
    def _timeout_message(stage: str, budget: float) -> str:
        if stage == "model_load":
            return f"超高档模型加载超时（{budget:g} 秒），请检查显卡后端或重试。"
        if stage == "reference":
            return f"超高档参考音色特征提取超时（{budget:g} 秒），请重试或换档。"
        if stage == "synthesis":
            return f"超高档语音合成超时（{budget:g} 秒），请重试或换档。"
        if stage in ("model_reuse", "model_loaded"):
            return f"超高档模型准备超时（{budget:g} 秒），请重试或换档。"
        return f"超高档加载或合成超时（{budget:g} 秒），请换档重试。"

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> dict[str, Any]:
        req_id = str(payload.get("id") or uuid.uuid4().hex)
        msg = dict(payload)
        msg["id"] = req_id
        explicit_timeout = timeout_sec is not None

        with self._lock:
            with self._proc_lock:
                self._cancelled_event.clear()
                self._in_flight = True
            try:
                initial_timeout = self._effective_timeout(msg, timeout_sec)
                cold_model = False
                if msg.get("cmd") == "synthesize":
                    mode = str(msg.get("mode") or "custom_voice").strip().lower()
                    model_key = "base" if mode == "voice_clone" else "custom_voice"
                    cold_model = model_key not in self._loaded_modes
                proc = self._start_locked()
                assert proc.stdin is not None
                out_queue = self._stdout_queue
                if out_queue is None:
                    self._kill_locked()
                    raise RuntimeError("Qwen3-TTS worker stdout queue unavailable")
                if self._cancelled_event.is_set():
                    self._kill_locked()
                    raise _WorkerCancelledError("Qwen3-TTS request cancelled")
                try:
                    proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                except OSError as exc:
                    self._kill_locked()
                    if self._cancelled_event.is_set():
                        raise _WorkerCancelledError("Qwen3-TTS request cancelled") from exc
                    raise RuntimeError(f"Failed writing to Qwen3-TTS worker: {exc}") from exc
                started_at = time.monotonic()
                current_stage = ""
                current_budget = initial_timeout
                deadline = started_at + initial_timeout
                while True:
                    if self._cancelled_event.is_set() or (cancel_check and cancel_check()):
                        self._kill_locked()
                        raise _WorkerCancelledError("Qwen3-TTS request cancelled")
                    now = time.monotonic()
                    if now >= deadline:
                        self._kill_locked()
                        logger.warning(
                            "Qwen3-TTS request timeout stage=%s budget_s=%g elapsed_ms=%.0f "
                            "cmd=%s mode=%s worker_pid=%s",
                            current_stage or "unknown",
                            current_budget,
                            (now - started_at) * 1000.0,
                            msg.get("cmd"),
                            msg.get("mode"),
                            proc.pid,
                        )
                        raise TimeoutError(
                            self._timeout_message(current_stage, current_budget)
                        )
                    wait_s = min(0.05, max(0.0, deadline - now))
                    try:
                        item = out_queue.get_nowait() if wait_s <= 0.0 else out_queue.get(
                            timeout=wait_s
                        )
                    except queue.Empty:
                        continue
                    if item is None:
                        rc = proc.poll()
                        self._kill_locked()
                        if self._cancelled_event.is_set():
                            raise _WorkerCancelledError("Qwen3-TTS request cancelled")
                        raise RuntimeError(
                            f"Qwen3-TTS worker exited unexpectedly (returncode={rc})"
                        )
                    if isinstance(item, BaseException):
                        self._kill_locked()
                        raise RuntimeError(f"Qwen3-TTS worker read error: {item}") from item
                    raw_line = str(item).strip()
                    if not raw_line:
                        continue
                    try:
                        resp = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        self._kill_locked()
                        raise RuntimeError(
                            f"Malformed JSON from Qwen3-TTS worker: {raw_line[:200]!r}"
                        ) from exc
                    if not isinstance(resp, dict):
                        self._kill_locked()
                        raise RuntimeError("Qwen3-TTS worker returned non-object JSON")
                    resp_id = resp.get("id")
                    if resp_id is not None and str(resp_id) != req_id:
                        self._kill_locked()
                        raise RuntimeError(
                            "Qwen3-TTS worker protocol desync: "
                            f"expected id={req_id!r}, got {resp_id!r}"
                        )
                    if resp.get("event") == "stage":
                        event = coerce_progress_event(resp)
                        if not explicit_timeout:
                            now = time.monotonic()
                            if event.stage == "model_load":
                                current_stage = "model_load"
                                current_budget = self._load_timeout_sec
                                deadline = now + current_budget
                            elif event.stage == "reference":
                                current_stage = "reference"
                                current_budget = self._reference_timeout_sec
                                deadline = now + current_budget
                            elif event.stage == "synthesis":
                                current_stage = "synthesis"
                                current_budget = self._request_timeout_sec
                                deadline = now + current_budget
                            elif event.stage in ("model_reuse", "model_loaded"):
                                grace = max(
                                    self._reference_timeout_sec, self._request_timeout_sec
                                )
                                current_stage = event.stage
                                current_budget = grace
                                deadline = now + grace
                            elif event.stage == "engine" and cold_model and not current_stage:
                                current_stage = "model_load"
                                current_budget = self._load_timeout_sec
                                deadline = now + current_budget
                        if progress_event_callback is not None:
                            with contextlib.suppress(Exception):
                                progress_event_callback(event)
                        continue
                    if msg.get("cmd") == "synthesize":
                        if resp.get("custom_model_loaded"):
                            self._loaded_modes.add("custom_voice")
                        elif "custom_model_loaded" in resp:
                            self._loaded_modes.discard("custom_voice")
                        if resp.get("base_model_loaded"):
                            self._loaded_modes.add("base")
                        elif "base_model_loaded" in resp:
                            self._loaded_modes.discard("base")
                    elif msg.get("cmd") == "unload" and resp.get("ok"):
                        if not resp.get("custom_model_loaded"):
                            self._loaded_modes.discard("custom_voice")
                        if not resp.get("base_model_loaded"):
                            self._loaded_modes.discard("base")
                    return resp
            finally:
                with self._proc_lock:
                    self._in_flight = False

    def _kill_locked(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
            self._proc_holder[0] = None
            self._stdout_queue = None
            self._loaded_modes.clear()
        _terminate_proc(proc)

    def restart(self) -> None:
        self._cancelled_event.set()
        with self._lock:
            self._kill_locked()
            self._cancelled_event.clear()
            self._closed = False

    def close(self) -> None:
        self._closed = True
        self._cancelled_event.set()
        with self._proc_lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                if proc.stdin is not None:
                    proc.stdin.write(
                        json.dumps({"id": "shutdown", "cmd": "shutdown"}) + "\n"
                    )
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
        with self._proc_lock:
            proc_to_kill = self._proc
            self._proc = None
            self._proc_holder[0] = None
            self._loaded_modes.clear()
        _terminate_proc(proc_to_kill)
        if hasattr(self, "_finalizer"):
            self._finalizer.detach()
        _ACTIVE_CLIENTS.discard(self)


def _finalize_holder(holder: list[subprocess.Popen[str] | None]) -> None:
    proc = holder[0]
    holder[0] = None
    _terminate_proc(proc)


def _finalize_engine_client(client_holder: list[Any]) -> None:
    client = client_holder[0]
    client_holder[0] = None
    if client is not None and hasattr(client, "close"):
        with contextlib.suppress(Exception):
            client.close()


def _call_worker_request(
    client: Any,
    payload: dict[str, Any],
    *,
    cancel_check: Callable[[], bool] | None,
    progress_event_callback: Callable[[TTSProgressEvent], None] | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    try:
        signature = inspect.signature(client.request)
    except (TypeError, ValueError):
        return client.request(payload)
    params = signature.parameters
    accepts_kwargs = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if cancel_check is not None and (accepts_kwargs or "cancel_check" in params):
        kwargs["cancel_check"] = cancel_check
    if progress_event_callback is not None and (
        accepts_kwargs or "progress_event_callback" in params
    ):
        kwargs["progress_event_callback"] = progress_event_callback
    return client.request(payload, **kwargs)


class QwenTTSEngine:
    """Host-side ``TTSSynthesizer`` adapter for Qwen3-TTS 1.7B (``xhigh`` tier)."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path = "./data/tts_runtime",
        venv_dir: str | Path | None = None,
        language: str = "ZH",
        device: str = "gpu",
        fallback_to_cpu: bool = True,
        postprocess_options: Mapping[str, Any] | None = None,
        speed_multiplier: float = 1.0,
        model_mode: str = "auto",
        speaker: str = "",
        custom_model_id: str = "",
        base_model_id: str = "",
        hf_cache_dir: str | Path | None = None,
        default_sample_rate: int = 24000,
        worker_client: Any | None = None,
        request_timeout_sec: float = 120.0,
        reference_timeout_sec: float = 120.0,
        load_timeout_sec: float = 300.0,
        queue_timeout_sec: float = 120.0,
    ) -> None:
        self.runtime_dir = Path(runtime_dir).expanduser()
        self.venv_dir = (
            Path(venv_dir).expanduser()
            if venv_dir and str(venv_dir).strip()
            else self.runtime_dir / "qwen_tts_venv"
        )
        self.language = _normalize_language(language)
        self._requested_device = normalize_device_preference(device)
        if self._requested_device == "auto":
            self._requested_device = "gpu"
        self.fallback_to_cpu = bool(fallback_to_cpu)
        self.postprocess_options = normalize_postprocess_options(postprocess_options)
        self.speed_multiplier = _clamp_speed_multiplier(speed_multiplier)
        self.model_mode = _normalize_model_mode(model_mode)
        self.configured_speaker = (speaker or "").strip()
        self.speaker = (
            _match_qwen_speaker(self.configured_speaker)
            or _DEFAULT_SPEAKER_BY_LANG.get(self.language, "Vivian")
        )
        # Preserve explicit env override when caller leaves model IDs empty.
        env_custom = os.environ.get("OPENVTS_QWEN_CUSTOM_MODEL_ID", "").strip()
        env_base = os.environ.get("OPENVTS_QWEN_BASE_MODEL_ID", "").strip()
        self.custom_model_id = (
            (custom_model_id or "").strip() or env_custom or DEFAULT_QWEN_CUSTOM_MODEL_ID
        )
        self.base_model_id = (
            (base_model_id or "").strip() or env_base or DEFAULT_QWEN_BASE_MODEL_ID
        )
        self.hf_cache_dir = Path(hf_cache_dir).expanduser() if hf_cache_dir else None
        self.default_sample_rate = max(8000, int(default_sample_rate))
        self._request_timeout_sec = max(0.1, float(request_timeout_sec))
        self._reference_timeout_sec = max(0.1, float(reference_timeout_sec))
        self._load_timeout_sec = max(0.1, float(load_timeout_sec))
        self._queue_timeout_sec = max(0.1, float(queue_timeout_sec))

        self._injected_client = worker_client
        self._worker_client: Any | None = worker_client
        self._client_holder: list[Any] = [None]
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._in_flight_synth: int = 0
        self._closed = False
        self._cancelled = False
        self._cancel_requested = False
        self._last_worker_info: dict[str, Any] | None = None
        self._active_device: str | None = None
        self._finalizer = weakref.finalize(self, _finalize_engine_client, self._client_holder)

    @property
    def requested_device(self) -> str:
        return self._requested_device

    @property
    def active_device(self) -> str:
        if self._active_device:
            return self._active_device
        if self._requested_device == "cpu":
            return "cpu"
        stamp = _read_ready_stamp(self.venv_dir)
        if stamp:
            backend = str(stamp.get("gpu_backend") or "").strip().lower()
            if backend in ("cuda", "rocm"):
                idx = "0"
                if ":" in self._requested_device:
                    cand = self._requested_device.split(":", 1)[1]
                    if cand.isdigit():
                        idx = cand
                return f"cuda:{idx}"
            if backend == "cpu":
                return "cpu"
        rt = detect_torch_gpu_runtime()
        if rt.available:
            return rt.device
        return "cpu" if self.fallback_to_cpu else self._requested_device

    def is_real_model_ready(self, *, voice_profile: Any | None = None) -> bool:
        if self._injected_client is not None:
            return True
        repos: tuple[str, ...] = (self.base_model_id, self.custom_model_id)
        if voice_profile is not None:
            mode = self._route_request(voice_profile, None)[0]
            repos = (self.base_model_id if mode == "voice_clone" else self.custom_model_id,)
        return bool(qwen_tts_runtime_status(
            self.runtime_dir, self.venv_dir, repos=repos, hf_home=self.hf_cache_dir
        )["ready"])

    def _ensure_client_locked(self) -> Any:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Qwen3-TTS engine is closed")
            if self._worker_client is not None:
                return self._worker_client

        status = qwen_tts_runtime_status(self.runtime_dir, self.venv_dir, repos=())
        if not status["ready"]:
            raise RuntimeError(NOT_READY_MESSAGE)
        client = SubprocessQwenWorkerClient(
            Path(status["python_exe"]),
            device=self._requested_device,
            custom_model_id=self.custom_model_id,
            base_model_id=self.base_model_id,
            hf_endpoint=status["hf_endpoint"],
            hf_cache_dir=self.hf_cache_dir,
            request_timeout_sec=self._request_timeout_sec,
            reference_timeout_sec=self._reference_timeout_sec,
            load_timeout_sec=self._load_timeout_sec,
        )
        close_now = False
        with self._state_lock:
            if self._closed:
                close_now = True
            else:
                self._worker_client = client
                self._client_holder[0] = client
        if close_now:
            with contextlib.suppress(Exception):
                client.close()
            raise RuntimeError("Qwen3-TTS engine is closed")
        return client

    @staticmethod
    def preview_model_id(audio: Any, profile: Any) -> str:
        if getattr(audio, "tts_qwen_model_mode", "auto") != "custom_voice" and (
            QwenTTSEngine._extract_file_tracks(profile)
        ):
            return (getattr(audio, "tts_qwen_base_model_id", "")
                    or os.getenv("OPENVTS_QWEN_BASE_MODEL_ID") or models.BASE)
        return (getattr(audio, "tts_qwen_model_id", "")
                or os.getenv("OPENVTS_QWEN_CUSTOM_MODEL_ID") or models.CUSTOM)

    @staticmethod
    def _extract_file_tracks(voice_profile: Any | None) -> list[dict[str, Any]]:
        if voice_profile is None:
            return []
        raw_tracks = list(getattr(voice_profile, "tracks", None) or ())
        result: list[dict[str, Any]] = []
        for track in raw_tracks:
            try:
                raw_weight = float(getattr(track, "weight", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(raw_weight) or raw_weight <= 0.0:
                continue
            src_type = str(getattr(track, "source_type", "") or "").strip().lower()
            if src_type not in ("files", "voicetracksourcetype.files"):
                continue
            file_paths = list(getattr(track, "file_paths", None) or ())
            valid_paths = [Path(p) for p in file_paths if p and Path(p).is_file()]
            if not valid_paths:
                continue
            per_file_w = raw_weight / float(len(valid_paths))
            # Support VoiceTrack.reference_text (canonical) and legacy ref_text alias.
            track_ref_text = str(
                getattr(track, "reference_text", None)
                or getattr(track, "ref_text", None)
                or ""
            ).strip()
            for fp in valid_paths:
                ref_text = track_ref_text or _discover_sidecar_transcript(fp)
                result.append(
                    {
                        "path": str(fp),
                        "weight": per_file_w,
                        "ref_text": ref_text,
                    }
                )
        return result

    def _route_request(
        self,
        voice_profile: Any | None,
        voice_id: str | None,
    ) -> tuple[str, str, list[dict[str, Any]], bool]:
        """Return ``(mode, speaker, tracks, base_fallback_to_custom)``."""
        file_tracks = self._extract_file_tracks(voice_profile)
        requested_speaker = _resolve_speaker_name(
            voice_id,
            self.language,
            voice_profile=voice_profile,
            configured_speaker=self.configured_speaker,
        )

        if self.model_mode == "custom_voice":
            return "custom_voice", requested_speaker, [], False
        if self.model_mode == "base":
            if file_tracks:
                return "voice_clone", requested_speaker, file_tracks, False
            return "custom_voice", requested_speaker, [], True
        if file_tracks:
            return "voice_clone", requested_speaker, file_tracks, False
        return "custom_voice", requested_speaker, [], False

    def _fallback_result(self, text: str, voice_id: str, reason: str) -> SynthesizedAudio:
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

    def cancel_inflight(self) -> None:
        """Abort any in-flight synthesis immediately without killing an idle warm worker."""
        with self._state_lock:
            if self._in_flight_synth <= 0:
                return
            self._cancelled = True
            self._cancel_requested = True
            client = self._worker_client
        if client is not None and hasattr(client, "cancel_inflight"):
            with contextlib.suppress(Exception):
                client.cancel_inflight()

    def supports_native_emotion_for(
        self,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """Return True only when this request routes to Qwen3-TTS ``custom_voice``."""
        if self._closed or not self.is_real_model_ready():
            return False
        mode, _, _, _ = self._route_request(voice_profile, voice_id)
        return mode == "custom_voice"

    def supports_native_speaking_style_for(
        self,
        style: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
    ) -> bool:
        """Return True only for whisper/breathy when routing to ``custom_voice``."""
        if not self.supports_native_emotion_for(voice_profile=voice_profile, voice_id=voice_id):
            return False
        return (style or "").strip().lower() in ("whisper", "breathy")

    def synthesize(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
        speaking_style: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
    ) -> SynthesizedAudio:
        cleaned = (text or "").strip()
        resolved_voice_id = (
            str(getattr(voice_profile, "id", "") or "")
            if voice_profile is not None
            else str(voice_id or self.speaker)
        )
        if not cleaned:
            engine_name = (
                ENGINE_NAME_QWEN3_TTS if self.is_real_model_ready() else ENGINE_NAME_FALLBACK
            )
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=self.default_sample_rate,
                duration_sec=0.0,
                voice_id=resolved_voice_id,
                text=text or "",
                engine_name=engine_name,
            )

        warnings_list: list[str] = []
        warnings_seen: set[str] = set()

        def _record_warning(text: str) -> None:
            warning = str(text or "").strip()
            if not warning or warning in warnings_seen:
                return
            warnings_seen.add(warning)
            warnings_list.append(warning)
            logger.warning("Qwen3-TTS device fallback warning: %s", warning)

        def _emit(event: TTSProgressEvent | Mapping[str, Any] | str) -> None:
            normalized = coerce_progress_event(event)
            if normalized.warning:
                _record_warning(normalized.warning)
            if progress_event_callback is not None:
                with contextlib.suppress(Exception):
                    progress_event_callback(normalized)
            elif progress_callback is not None and normalized.message:
                with contextlib.suppress(Exception):
                    progress_callback(normalized.message)

        if self._injected_client is None:
            runtime = qwen_tts_runtime_status(self.runtime_dir, self.venv_dir, repos=())
            if not runtime["ready"]:
                return self._fallback_result(text, resolved_voice_id, NOT_READY_MESSAGE)
            stamp_backend = str(runtime.get("gpu_backend") or "").strip().lower()
            stamp_warning = (
                device_fallback_warning(self._requested_device, stamp_backend)
                if stamp_backend
                else ""
            )
            if stamp_warning:
                _emit(
                    TTSProgressEvent(
                        stage="device",
                        message="正在检查超高档推理设备…",
                        backend=stamp_backend,
                        requested_device=self._requested_device,
                        warning=stamp_warning,
                    )
                )

        if cancel_check is not None:
            with contextlib.suppress(Exception):
                if cancel_check():
                    return self._fallback_result(text, resolved_voice_id, "已取消")

        effective_speed = _clamp_speed(float(speed) * self.speed_multiplier)
        mode, speaker, tracks, base_fallback = self._route_request(voice_profile, voice_id)
        instruct = (
            build_qwen_emotion_instruct(
                emotion,
                language=self.language,
                speed=effective_speed,
                emotion_intensity=emotion_intensity,
                speaking_style=speaking_style,
            )
            if mode == "custom_voice"
            else ""
        )

        lock_cm = acquire_locks_cancellable(
            [self._lock],
            cancel_check=cancel_check,
            timeout_sec=self._queue_timeout_sec,
            on_wait=lambda: _emit(
                TTSProgressEvent(
                    stage="queue",
                    message="正在等待前一次语音合成完成…",
                    requested_device=self._requested_device,
                )
            ),
        )
        try:
            lock_cm.__enter__()
        except PreviewQueueCancelled:
            return self._fallback_result(text, resolved_voice_id, "已取消")
        except PreviewQueueTimeout:
            wait_message = (
                f"等待前一次语音合成超时（{self._queue_timeout_sec:g} 秒），请稍后重试。"
            )
            logger.warning(
                "Qwen3-TTS queue timeout budget_s=%g requested_device=%s",
                self._queue_timeout_sec,
                self._requested_device,
            )
            _emit(TTSProgressEvent(stage="queue", message=wait_message))
            return self._fallback_result(text, resolved_voice_id, wait_message)

        try:
            with self._state_lock:
                self._cancelled = False
                self._cancel_requested = False
                if self._closed:
                    return self._fallback_result(
                        text, resolved_voice_id, "语音引擎已关闭，本次合成已取消"
                    )
                self._in_flight_synth += 1

            fd, tmp_wav_str = tempfile.mkstemp(prefix="openvts_qwen_out_", suffix=".wav")
            os.close(fd)
            tmp_wav = Path(tmp_wav_str)
            try:
                req: dict[str, Any] = {
                    "cmd": "synthesize",
                    "mode": mode,
                    "text": cleaned,
                    "language": self.language,
                    "speaker": speaker,
                    "instruct": instruct,
                    "tracks": tracks,
                    "model_id": (
                        self.base_model_id if mode == "voice_clone" else self.custom_model_id
                    ),
                    "output_path": str(tmp_wav),
                }

                if self._injected_client is None:
                    folder = models.find_model(self.runtime_dir, req["model_id"], self.hf_cache_dir)
                    if folder is None:
                        return self._fallback_result(text, resolved_voice_id, "请先下载超高档模型")
                    req["model_id"] = str(folder)
                if progress_callback and progress_event_callback is None:
                    progress_callback("正在加载本地超高档模型并合成声音…")
                else:
                    _emit(
                        TTSProgressEvent(
                            stage="engine",
                            message="正在检查超高档模型与缓存…",
                            requested_device=self._requested_device,
                        )
                    )
                resp: dict[str, Any] | None = None
                last_exc: Exception | None = None
                for attempt in range(2):
                    try:
                        client = self._ensure_client_locked()
                        with self._state_lock:
                            cancelled_now = self._cancel_requested or self._closed
                        if cancelled_now:
                            raise _WorkerCancelledError("Qwen3-TTS request cancelled")
                        resp = _call_worker_request(
                            client,
                            req,
                            cancel_check=cancel_check,
                            progress_event_callback=_emit,
                        )
                        if not resp.get("ok"):
                            raise _WorkerStructuredError(
                                str(resp.get("error") or "Worker synthesis failed")
                            )
                        break
                    except _WorkerStructuredError as exc:
                        # Valid JSON ok:false (e.g. corrupt audio / bad params): never restart!
                        last_exc = exc
                        resp = None
                        break
                    except (_WorkerCancelledError, TimeoutError) as exc:
                        # Never retry after explicit cancellation or timeout.
                        last_exc = exc
                        resp = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        resp = None
                        with self._state_lock:
                            active_client = self._worker_client
                            is_cancelled = self._cancelled
                            is_closed = self._closed
                        if (
                            attempt == 0
                            and not is_cancelled
                            and not is_closed
                            and self._injected_client is None
                            and active_client is not None
                            and hasattr(active_client, "restart")
                        ):
                            logger.warning(
                                "Qwen3-TTS worker transport failed (%s); restarting once...", exc
                            )
                            with contextlib.suppress(Exception):
                                active_client.restart()
                            continue
                        break

                if resp is None or not resp.get("ok"):
                    if isinstance(last_exc, TimeoutError):
                        logger.warning(
                            "Qwen3-TTS synthesis timeout mode=%s requested_device=%s detail=%s",
                            mode,
                            self._requested_device,
                            str(last_exc),
                        )
                    elif isinstance(last_exc, _WorkerCancelledError):
                        logger.info("Qwen3-TTS synthesis cancelled mode=%s", mode)
                    else:
                        logger.warning(
                            "Qwen3-TTS synthesis failed mode=%s error_type=%s",
                            mode,
                            type(last_exc).__name__ if last_exc is not None else "unknown",
                        )
                    return self._fallback_result(
                        text,
                        resolved_voice_id,
                        f"Qwen3-TTS 合成失败：{describe_exception(last_exc)}"
                        if last_exc is not None
                        else "Qwen3-TTS 合成失败：未知错误",
                    )

                wav_path = Path(str(resp.get("wav_path") or tmp_wav))
                samples, sample_rate = _read_wav_file(wav_path)
                if wav_path != tmp_wav and wav_path.is_file():
                    with contextlib.suppress(OSError):
                        wav_path.unlink()

                if samples.size == 0 or not np.all(np.isfinite(samples)):
                    return self._fallback_result(
                        text,
                        resolved_voice_id,
                        "Qwen3-TTS 返回了空音频或非法采样值",
                    )

                self._last_worker_info = dict(resp)
                worker_dev = str(resp.get("device") or "")
                if worker_dev:
                    self._active_device = worker_dev
                worker_backend = str(resp.get("backend") or "").strip().lower()
                requested = str(resp.get("requested_device") or self._requested_device)
                device_warning = str(resp.get("device_warning") or "").strip()
                if not device_warning and worker_backend:
                    device_warning = device_fallback_warning(requested, worker_backend)
                if device_warning:
                    _record_warning(device_warning)
                    _emit(
                        TTSProgressEvent(
                            stage="device",
                            backend=worker_backend,
                            device=worker_dev,
                            device_name=str(resp.get("device_name") or ""),
                            requested_device=requested,
                            warning=device_warning,
                        )
                    )
            except Exception as exc:
                logger.warning(
                    "Qwen3-TTS audio result failed mode=%s error_type=%s",
                    mode,
                    type(exc).__name__,
                )
                return self._fallback_result(
                    text,
                    resolved_voice_id,
                    f"Qwen3-TTS 音频读取失败：{describe_exception(exc)}",
                )
            finally:
                with self._state_lock:
                    self._in_flight_synth = max(0, self._in_flight_synth - 1)
                if tmp_wav.is_file():
                    with contextlib.suppress(OSError):
                        tmp_wav.unlink()
        finally:
            lock_cm.__exit__(None, None, None)

        if samples.size > 0 and abs(effective_speed - 1.0) >= 0.02:
            samples = time_stretch_preserving_pitch(samples, sample_rate, effective_speed)
        if samples.size > 0 and abs(float(pitch_shift)) >= 1e-3:
            samples = shift_pitch_formant_preserving(samples, sample_rate, float(pitch_shift))
        if samples.size > 0 and any(self.postprocess_options.values()):
            samples, _stats = postprocess_audio(samples, sample_rate, self.postprocess_options)

        samples = np.ascontiguousarray(
            np.clip(np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0),
            dtype=np.float32,
        )
        if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-7:
            return self._fallback_result(
                text,
                resolved_voice_id,
                "Qwen3-TTS 合成结果为空或全静音",
            )

        duration_sec = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0
        blend_applied = mode == "voice_clone" and len(tracks) > 1
        actual_speaker = str(resp.get("speaker") or speaker)
        clone_mode = str(resp.get("clone_mode") or "")
        cache_hit = bool(resp.get("cache_hit", False))
        backend = str(resp.get("backend") or "cpu").strip().lower()
        backend_label = format_gpu_backend_label(backend)
        worker_device = str(resp.get("device") or "")
        worker_device_name = str(resp.get("device_name") or "")

        if mode == "custom_voice":
            emo_note = "原生情绪指令" if instruct else "默认语气"
            mode_detail = (
                f"Qwen3-TTS 1.7B CustomVoice（{self.language}，{backend_label}，"
                f"{actual_speaker}，{emo_note}）"
            )
            if base_fallback:
                mode_detail += "（未提供参考音频，已回退 CustomVoice）"
        else:
            clone_label = (
                f"{len(tracks)} 轨融合 x-vector"
                if blend_applied
                else ("ICL 零样本克隆" if clone_mode == "icl" else "x-vector 零样本克隆")
            )
            cache_note = "，命中缓存" if cache_hit else ""
            emo_note = (
                "，情绪由韵律/VTS 协同表达（Base 克隆模式不直接支持原生情绪指令）"
                if (emotion or "").strip()
                else ""
            )
            mode_detail = (
                f"Qwen3-TTS 1.7B Base（{self.language}，{backend_label}，"
                f"{clone_label}{cache_note}{emo_note}）"
            )

        if warnings_list:
            mode_detail = f"{mode_detail}；⚠ {'；'.join(warnings_list)}"

        return SynthesizedAudio(
            samples=samples,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            voice_id=resolved_voice_id,
            text=text,
            engine_name=ENGINE_NAME_QWEN3_TTS,
            blend_applied=blend_applied,
            blend_fallback_reason="",
            synthesis_mode_detail=mode_detail,
            backend=backend,
            device=worker_device,
            device_name=worker_device_name,
            cache_hit=cache_hit if mode == "voice_clone" else None,
            warnings=tuple(warnings_list),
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
        emotion_intensity: float | None = None,
        speaking_style: str | None = None,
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
            emotion_intensity=emotion_intensity,
            speaking_style=speaking_style,
        )

    def set_language(self, language: str) -> str:
        normalized = _normalize_language(language)
        with self._lock:
            self.language = normalized
            if not self.configured_speaker:
                self.speaker = _DEFAULT_SPEAKER_BY_LANG.get(normalized, "Vivian")
        return normalized

    def set_postprocess_options(self, options: Mapping[str, Any] | None) -> dict[str, bool]:
        normalized = normalize_postprocess_options(options)
        with self._lock:
            self.postprocess_options = normalized
        return dict(normalized)

    def switch_device(self, device: str, *, fallback_to_cpu: bool = True) -> dict[str, Any]:
        normalized = normalize_device_preference(device)
        if normalized == "auto":
            normalized = "gpu"
        self.cancel_inflight()
        with self._lock:
            self._requested_device = normalized
            self.fallback_to_cpu = bool(fallback_to_cpu)
            self._active_device = None
            old_client = None
            with self._state_lock:
                if self._worker_client is not None and self._injected_client is None:
                    old_client = self._worker_client
                    self._worker_client = None
                    self._client_holder[0] = None
            if old_client is not None:
                with contextlib.suppress(Exception):
                    old_client.close()
        return self.device_info()

    def device_info(self) -> dict[str, Any]:
        status = qwen_tts_runtime_status(
            self.runtime_dir, self.venv_dir, repos=(self.base_model_id, self.custom_model_id),
            hf_home=self.hf_cache_dir,
        )
        return {
            "engine": ENGINE_NAME_QWEN3_TTS,
            "requested_device": self._requested_device,
            "active_device": self.active_device,
            "ready": status["ready"] or self._injected_client is not None,
            "venv_dir": status["venv_dir"],
            "python_exe": status["python_exe"],
            "gpu_backend": status["gpu_backend"],
            "gpu_name": status["gpu_name"],
            "model_mode": self.model_mode,
            "speaker": self.speaker,
            "custom_model_id": self.custom_model_id,
            "base_model_id": self.base_model_id,
            "last_worker_info": self._last_worker_info,
        }

    def reload(self) -> bool:
        self.cancel_inflight()
        with self._lock:
            old_client = None
            with self._state_lock:
                self._closed = False
                self._cancelled = False
                self._cancel_requested = False
                self._active_device = None
                self._last_worker_info = None
                if self._worker_client is not None and self._injected_client is None:
                    old_client = self._worker_client
                    self._worker_client = None
                    self._client_holder[0] = None
            if old_client is not None:
                with contextlib.suppress(Exception):
                    old_client.close()
        return self.is_real_model_ready()

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._cancelled = True
            client = self._worker_client
            self._worker_client = None
            self._client_holder[0] = None
        if client is not None and hasattr(client, "close"):
            with contextlib.suppress(Exception):
                client.close()
        if hasattr(self, "_finalizer"):
            self._finalizer.detach()


__all__ = [
    "DEFAULT_EMOTION_INTENSITY",
    "DEFAULT_QWEN_BASE_MODEL_ID",
    "DEFAULT_QWEN_CUSTOM_MODEL_ID",
    "ENGINE_NAME_QWEN3_TTS",
    "NOT_READY_MESSAGE",
    "QWEN_CUSTOM_SPEAKERS",
    "QWEN_READY_STAMP_FILENAME",
    "QwenTTSEngine",
    "SubprocessQwenWorkerClient",
    "build_qwen_emotion_instruct",
    "qwen_tts_runtime_status",
]
