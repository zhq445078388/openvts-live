"""Prosody, emotion, intensity, and instruction builder for CosyVoice2-0.5B (`high` tier).

Ports and extends ``voice-platform/app/prosody.py`` with Chinese/English aliases
used across ``openvts-live`` and graceful non-crashing fallbacks for live speech.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable

logger = logging.getLogger(__name__)

PROMPT_END_MARKER = "<|endofprompt|>"
DEFAULT_EMOTION_INTENSITY = 0.7
MIN_COSYVOICE_SPEED = 0.5
MAX_COSYVOICE_SPEED = 2.0

# Canonical CosyVoice2 single-clause descriptive bodies (no negative tails).
_EMOTION_BODIES_ZH: dict[str, str] = {
    "friendly": "亲切热情、自然温暖",
    "calm": "沉稳清晰、平和",
    "gentle": "温柔耐心、轻柔",
    "happy": "开心愉悦、充满活力",
    "excited": "兴奋热烈、元气满满",
    "serious": "严肃认真、坚定有力",
    "emphasis": "认真强调、吐字清晰有力",
    "surprised": "惊讶吃惊",
    "questioning": "好奇疑问",
    "thinking": "若有所思、慢慢思考",
    "sad": "低落委屈、难过",
    "angry": "生气不满、坚定犀利",
    "shy": "害羞腼腆、轻柔",
    "playful": "俏皮撒娇、带点笑意",
    "fearful": "紧张害怕、压低声音",
    "disgusted": "嫌弃、无语吐槽",
    "crying": "带着哭腔和哽咽感",
    "proud": "得意自信、带点小骄傲",
    "tired": "疲惫困倦、有气无力",
    "embarrassed": "尴尬窘迫、略带犹豫",
    "tsundere": "傲娇、微微赌气又可爱",
    "sarcastic": "调侃吐槽、略带戏谑",
}

# Tailored mild (<0.4) and strong (>=0.75) bodies for natural grammar and contrast.
_EMOTION_BODIES_ZH_MILD: dict[str, str] = {
    "happy": "温和、带一点淡淡笑意",
    "excited": "兴奋、带点活力",
    "crying": "委屈、略带轻微哭腔",
    "disgusted": "嫌弃、有点无语",
    "proud": "得意、带点小自信",
    "tired": "疲惫、有点犯困",
    "embarrassed": "尴尬、有点不好意思",
    "tsundere": "傲娇、有点小别扭",
    "sarcastic": "调侃、轻轻吐槽",
    "playful": "俏皮、带点笑意",
}

_EMOTION_BODIES_ZH_STRONG: dict[str, str] = {
    "happy": "十分开心、充满喜悦和活力",
    "excited": "兴奋热烈、元气满满",
    "crying": "充满哭腔和明显哽咽感",
    "disgusted": "非常嫌弃、无语吐槽",
    "proud": "十分得意自信、骄傲满满",
    "tired": "十分疲惫困倦、有气无力",
    "embarrassed": "十分尴尬窘迫、微带犹豫",
    "tsundere": "十分傲娇、赌气嘴硬又可爱",
    "sarcastic": "十分戏谑、满带调侃吐槽",
}

# Canonical CosyVoice2 prompt templates (unified single-sentence framing).
EMOTION_TEMPLATES: dict[str, str | None] = {
    **{key: f"请用{body}的语气说话。" for key, body in _EMOTION_BODIES_ZH.items()},
    "neutral": None,
}

_EMOTION_BODIES_EN: dict[str, str] = {
    "friendly": "friendly, warm, welcoming",
    "calm": "calm, clear, steady",
    "gentle": "gentle, patient, soft",
    "happy": "cheerful, upbeat, happy",
    "excited": "excited, energetic, enthusiastic",
    "serious": "serious, clear, firm",
    "emphasis": "clear, emphatic, earnest",
    "surprised": "surprised, amazed",
    "questioning": "curious, questioning",
    "thinking": "thoughtful, pondering",
    "sad": "subdued, sad, low",
    "angry": "angry, firm, sharp",
    "shy": "shy, soft, hesitant",
    "playful": "playful, lighthearted, smiling",
    "fearful": "fearful, nervous, hushed",
    "disgusted": "unimpressed, annoyed, deadpan",
    "crying": "tearful, choking-up",
    "proud": "proud, confident, smug",
    "tired": "tired, sleepy, low-energy",
    "embarrassed": "embarrassed, awkward, hesitant",
    "tsundere": "tsundere, pouty, cute",
    "sarcastic": "teasing, witty, sarcastic",
}

_EMOTION_BODIES_EN_MILD: dict[str, str] = {
    "happy": "lightly cheerful, warmly smiling",
}

_EMOTION_BODIES_EN_STRONG: dict[str, str] = {
    "happy": "cheerful, joyful, energetic",
}


def _en_article(phrase: str) -> str:
    stripped = phrase.strip().lower()
    if stripped and stripped[0] in "aeiou":
        return "an"
    return "a"


# Canonical CosyVoice2 English prompt templates (unified single-sentence imperative framing).
EMOTION_TEMPLATES_EN: dict[str, str | None] = {
    **{
        key: f"Please speak in {_en_article(body)} {body} tone."
        for key, body in _EMOTION_BODIES_EN.items()
    },
    "neutral": None,
}

# Native speaking-style prompt templates (e.g. whisper / breathy).
SPEAKING_STYLE_ALIASES: dict[str, str] = {
    "whisper": "whisper",
    "悄悄话": "whisper",
    "耳语": "whisper",
    "低语": "whisper",
    "breathy": "breathy",
    "气声": "breathy",
    "轻喘": "breathy",
}

_SPEAKING_STYLE_BODIES_ZH: dict[str, str] = {
    "whisper": "轻声耳语、贴近麦克风说悄悄话",
    "breathy": "轻柔带气声、呼吸感自然",
}

SPEAKING_STYLE_TEMPLATES: dict[str, str] = {
    key: f"请用{body}的语气说话。" for key, body in _SPEAKING_STYLE_BODIES_ZH.items()
}

_SPEAKING_STYLE_BODIES_EN: dict[str, str] = {
    "whisper": "soft, intimate whisper",
    "breathy": "soft, airy, breathy",
}

SPEAKING_STYLE_TEMPLATES_EN: dict[str, str] = {
    "whisper": "Please speak in a soft, intimate whisper.",
    "breathy": "Please speak in a soft, airy, breathy tone.",
}

INTENSITY_HINTS_EN: tuple[tuple[float, str], ...] = (
    (0.4, "slightly"),
    (0.75, "naturally"),
    (1.01, "very"),
)
# Mapping from Chinese/English aliases across openvts-live -> canonical EMOTION_TEMPLATES keys.
EMOTION_ALIASES: dict[str, str] = {
    # friendly
    "friendly": "friendly",
    "友好": "friendly",
    "亲切": "friendly",
    "热情": "friendly",
    # calm
    "calm": "calm",
    "平静": "calm",
    "冷静": "calm",
    "沉稳": "calm",
    "从容": "calm",
    "平和": "calm",
    # gentle
    "gentle": "gentle",
    "温柔": "gentle",
    "柔和": "gentle",
    "轻柔": "gentle",
    "体贴": "gentle",
    # happy
    "happy": "happy",
    "smile": "happy",
    "开心": "happy",
    "快乐": "happy",
    "高兴": "happy",
    "愉快": "happy",
    "微笑": "happy",
    # excited
    "excited": "excited",
    "元气": "excited",
    "活泼": "excited",
    "兴奋": "excited",
    "激动": "excited",
    # serious
    "serious": "serious",
    "严肃": "serious",
    "庄重": "serious",
    "郑重": "serious",
    # emphasis
    "emphasis": "emphasis",
    "认真": "emphasis",
    "强调": "emphasis",
    # surprised
    "surprised": "surprised",
    "惊讶": "surprised",
    "吃惊": "surprised",
    "震惊": "surprised",
    # questioning
    "questioning": "questioning",
    "curious": "questioning",
    "疑问": "questioning",
    "好奇": "questioning",
    "疑惑": "questioning",
    # thinking
    "thinking": "thinking",
    "思考": "thinking",
    # sad
    "sad": "sad",
    "委屈": "sad",
    "伤心": "sad",
    "难过": "sad",
    "失落": "sad",
    "沮丧": "sad",
    # angry
    "angry": "angry",
    "生气": "angry",
    "愤怒": "angry",
    "不满": "angry",
    "恼火": "angry",
    # shy
    "shy": "shy",
    "害羞": "shy",
    "羞涩": "shy",
    "不好意思": "shy",
    "腼腆": "shy",
    # playful
    "playful": "playful",
    "撒娇": "playful",
    "调皮": "playful",
    "俏皮": "playful",
    # fearful
    "fearful": "fearful",
    "scared": "fearful",
    "afraid": "fearful",
    "nervous": "fearful",
    "害怕": "fearful",
    "恐惧": "fearful",
    "紧张": "fearful",
    "慌张": "fearful",
    # disgusted
    "disgusted": "disgusted",
    "speechless": "disgusted",
    "嫌弃": "disgusted",
    "厌恶": "disgusted",
    "鄙视": "disgusted",
    "无语": "disgusted",
    # crying
    "crying": "crying",
    "tearful": "crying",
    "sobbing": "crying",
    "哭腔": "crying",
    "哽咽": "crying",
    "啜泣": "crying",
    "委屈哭": "crying",
    # proud
    "proud": "proud",
    "smug": "proud",
    "confident": "proud",
    "得意": "proud",
    "骄傲": "proud",
    "炫耀": "proud",
    "臭屁": "proud",
    # tired
    "tired": "tired",
    "sleepy": "tired",
    "lazy": "tired",
    "exhausted": "tired",
    "疲惫": "tired",
    "困倦": "tired",
    "慵懒": "tired",
    "有气无力": "tired",
    "累": "tired",
    # embarrassed
    "embarrassed": "embarrassed",
    "awkward": "embarrassed",
    "尴尬": "embarrassed",
    "窘迫": "embarrassed",
    "社死": "embarrassed",
    # tsundere
    "tsundere": "tsundere",
    "pouty": "tsundere",
    "傲娇": "tsundere",
    "闹别扭": "tsundere",
    "赌气": "tsundere",
    "嘴硬": "tsundere",
    # sarcastic
    "sarcastic": "sarcastic",
    "teasing": "sarcastic",
    "嘲讽": "sarcastic",
    "阴阳怪气": "sarcastic",
    "吐槽": "sarcastic",
    "调侃": "sarcastic",
    # neutral
    "neutral": "neutral",
    "normal": "neutral",
    "none": "neutral",
    "中性": "neutral",
    "正常": "neutral",
    "无": "neutral",
}

INTENSITY_HINTS: tuple[tuple[float, str], ...] = (
    (0.4, "略微"),
    (0.75, "自然"),
    (1.01, "十分"),
)


def clamp_emotion_intensity(intensity: float | None) -> float:
    """Clamp ``intensity`` cleanly into ``[0.0, 1.0]`` (default ``0.7``)."""
    if intensity is None:
        return DEFAULT_EMOTION_INTENSITY
    try:
        value = float(intensity)
    except (TypeError, ValueError):
        return DEFAULT_EMOTION_INTENSITY
    if not math.isfinite(value):
        return DEFAULT_EMOTION_INTENSITY
    return max(0.0, min(1.0, value))


def clamp_cosyvoice_speed(speed: float | None) -> float:
    """Clamp CosyVoice2 speed into ``[0.5, 2.0]`` (default ``1.0``)."""
    if speed is None:
        return 1.0
    try:
        value = float(speed)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value):
        return 1.0
    return max(MIN_COSYVOICE_SPEED, min(MAX_COSYVOICE_SPEED, value))


def intensity_hint(intensity: float | None, *, language: str = "ZH") -> str:
    """Map an emotion intensity in ``[0.0, 1.0]`` to its 3-level wording."""
    value = clamp_emotion_intensity(intensity)
    table = INTENSITY_HINTS_EN if (language or "ZH").upper() == "EN" else INTENSITY_HINTS
    for threshold, hint in table:
        if value < threshold:
            return hint
    return table[-1][1]


def normalize_cosyvoice_emotion(
    emotion: str | None,
    *,
    strict: bool = False,
) -> str | None:
    """Resolve an arbitrary ZH/EN emotion label to a canonical key or ``None``.

    Returns ``None`` when ``emotion`` is empty or unrecognized (in non-strict mode,
    logging a warning instead of raising so live agent speech never crashes).
    """
    raw = (emotion or "").strip()
    if not raw:
        return None
    canonical = EMOTION_ALIASES.get(raw.lower())
    if canonical is not None:
        return canonical
    if strict:
        raise ValueError(f"不支持的情绪：{emotion}")
    logger.warning(
        "Unrecognized CosyVoice2 emotion %r; falling back gracefully to neutral.",
        emotion,
    )
    return None


def _ensure_prompt_end(instruction: str) -> str:
    cleaned = instruction.strip()
    if not cleaned:
        return ""
    if not cleaned.endswith(PROMPT_END_MARKER):
        cleaned = f"{cleaned}{PROMPT_END_MARKER}"
    return cleaned


def _format_emotion_body(canonical: str, intensity: float | None, *, is_en: bool) -> str:
    value = clamp_emotion_intensity(intensity)
    if is_en:
        body = _EMOTION_BODIES_EN[canonical]
        if value < 0.4:
            if canonical in _EMOTION_BODIES_EN_MILD:
                return f"slightly {_EMOTION_BODIES_EN_MILD[canonical]}"
            return f"slightly {body}"
        if value >= 0.75:
            if canonical in _EMOTION_BODIES_EN_STRONG:
                return f"very {_EMOTION_BODIES_EN_STRONG[canonical]}"
            return f"very {body}"
        return body

    body = _EMOTION_BODIES_ZH[canonical]
    if value < 0.4:
        if canonical in _EMOTION_BODIES_ZH_MILD:
            return f"略微{_EMOTION_BODIES_ZH_MILD[canonical]}"
        return f"略微{body}"
    if value >= 0.75:
        if canonical in _EMOTION_BODIES_ZH_STRONG:
            return _EMOTION_BODIES_ZH_STRONG[canonical]
        return f"十分{body}"
    return body


def build_cosyvoice_instruction(
    emotion: str | None = None,
    intensity: float | None = DEFAULT_EMOTION_INTENSITY,
    emphasis: Iterable[str] | None = None,
    speaking_style: str | None = None,
    speed: float = 1.0,
    instruction: str | None = None,
    *,
    language: str = "ZH",
    strict: bool = False,
) -> str | None:
    """Build a single-sentence CosyVoice2 ``inference_instruct2`` prompt.

    Intensity is folded directly into the sentence as a leading degree modifier
    and all extra cues are joined with commas inside one sentence before
    ``<|endofprompt|>`` to prevent multi-sentence prompt leakage.

    Returns ``None`` for purely neutral requests (no emotion, emphasis, speaking style,
    or custom instruction) so callers route to fast cached ``inference_zero_shot``.
    """
    if instruction is not None and str(instruction).strip():
        return _ensure_prompt_end(str(instruction))

    lang = (language or "ZH").strip().upper()
    is_en = lang == "EN"
    templates = EMOTION_TEMPLATES_EN if is_en else EMOTION_TEMPLATES

    canonical = normalize_cosyvoice_emotion(emotion, strict=strict)
    base = templates.get(canonical) if canonical is not None else None

    style_text = str(speaking_style).strip() if speaking_style else ""
    words = [str(w).strip() for w in (emphasis or ()) if str(w).strip()]

    # Purely neutral (no emotion template, style, or emphasis) -> zero_shot path.
    if not base and not style_text and not words:
        return None

    style_key = SPEAKING_STYLE_ALIASES.get(style_text.lower()) if style_text else None
    style_bodies = _SPEAKING_STYLE_BODIES_EN if is_en else _SPEAKING_STYLE_BODIES_ZH
    known_style_body = style_bodies.get(style_key) if style_key is not None else None

    tone_parts: list[str] = []
    if base and canonical is not None:
        tone_parts.append(_format_emotion_body(canonical, intensity, is_en=is_en))
    if known_style_body:
        tone_parts.append(known_style_body)

    clauses: list[str] = []
    if is_en:
        if tone_parts:
            if known_style_body == "soft, intimate whisper" and not base:
                clauses.append(f"Please speak in a {known_style_body}")
            else:
                phrase = ", ".join(tone_parts)
                clauses.append(f"Please speak in {_en_article(phrase)} {phrase} tone")
        else:
            clauses.append("Please speak clearly and naturally")
        if style_text and not known_style_body:
            clauses.append(f"in a {style_text} style")
        if words:
            joined = ", ".join(words[:8])
            clauses.append(f"emphasizing {joined}")
        sp = clamp_cosyvoice_speed(speed)
        if sp > 1.05:
            clauses.append("at a slightly faster, clear pace")
        elif sp < 0.95:
            clauses.append("at a slightly slower pace with natural pauses")
        sentence = ", ".join(clauses) + "."
    else:
        if tone_parts:
            phrase = "、".join(tone_parts)
            clauses.append(f"请用{phrase}的语气说话")
        else:
            clauses.append("请用自然清晰的语气说话")
        if style_text and not known_style_body:
            clauses.append(f"表达风格：{style_text}")
        if words:
            joined = "、".join(words[:8])
            clauses.append(f"重点突出“{joined}”")
        sp = clamp_cosyvoice_speed(speed)
        if sp > 1.05:
            clauses.append("语速稍快但清晰")
        elif sp < 0.95:
            clauses.append("语速稍慢、停顿自然")
        sentence = "，".join(clauses) + "。"

    return _ensure_prompt_end(sentence)


__all__ = [
    "DEFAULT_EMOTION_INTENSITY",
    "EMOTION_ALIASES",
    "EMOTION_TEMPLATES",
    "EMOTION_TEMPLATES_EN",
    "INTENSITY_HINTS",
    "INTENSITY_HINTS_EN",
    "MAX_COSYVOICE_SPEED",
    "MIN_COSYVOICE_SPEED",
    "PROMPT_END_MARKER",
    "SPEAKING_STYLE_ALIASES",
    "SPEAKING_STYLE_TEMPLATES",
    "SPEAKING_STYLE_TEMPLATES_EN",
    "build_cosyvoice_instruction",
    "clamp_cosyvoice_speed",
    "clamp_emotion_intensity",
    "intensity_hint",
    "normalize_cosyvoice_emotion",
]
