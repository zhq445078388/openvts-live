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

# Canonical CosyVoice2 natural-language prompt templates (short, non-theatrical).
EMOTION_TEMPLATES: dict[str, str | None] = {
    "friendly": "请用亲切、自然、热情但不过度夸张的语气说话。",
    "calm": "请用沉稳、清晰、平和的语气说话。",
    "gentle": "请用温柔、耐心、轻柔的语气说话。",
    "happy": "请用轻快、愉悦、有喜悦感的语气说话。",
    "excited": "请用非常兴奋、元气满满、活泼热烈的语气说话。",
    "serious": "请用严肃、明确、有力度但不喊叫的语气说话。",
    "emphasis": "请用认真强调、吐字清晰有力的语气说话。",
    "surprised": "请用自然惊讶的语气说话，避免夸张表演。",
    "questioning": "请体现疑问，突出疑问重点，句尾自然收束。",
    "thinking": "请用若有所思、缓慢思考的语气说话。",
    "sad": "请用低落、略带委屈和难过的语气说话，保持克制自然。",
    "angry": "请用生气、不满、语气坚定的方式说话，不要尖叫。",
    "shy": "请用害羞、略带腼腆和轻柔的语气说话，保持自然。",
    "playful": "请用俏皮、撒娇、带一点笑意的语气说话，不要过度表演。",
    "fearful": "紧张害怕、略带发颤或压低声音但吐字清晰的语气。",
    "disgusted": "略带嫌弃、无语、微皱眉头的吐槽语气，不要过度夸张。",
    "crying": "带着明显哭腔和哽咽感、声音微颤地说话，保持自然不刻意做作。",
    "proud": "得意洋洋、自信满满、带点小骄傲和轻快笑意的语气。",
    "tired": "疲惫慵懒、略带困意和有气无力、语速偏慢放松的语气。",
    "embarrassed": "有些尴尬窘迫、略带停顿和干笑掩饰的语气。",
    "tsundere": "带着点傲娇、嘴硬心软、微微赌气又不失可爱的语气。",
    "sarcastic": "带着调侃、吐槽和轻微阴阳怪气的戏谑语气，保持自然分寸。",
    "neutral": None,
}

# Canonical CosyVoice2 English prompt templates (used when language == "EN").
EMOTION_TEMPLATES_EN: dict[str, str | None] = {
    "friendly": "Please speak in a friendly, natural, warm tone without exaggerating.",
    "calm": "Please speak in a calm, clear, steady tone.",
    "gentle": "Please speak in a gentle, patient, soft tone.",
    "happy": "Please speak in a cheerful, upbeat, happy tone.",
    "excited": "Please speak with high excitement, energy, and enthusiasm.",
    "serious": "Please speak in a serious, clear, firm tone without shouting.",
    "emphasis": "Please speak seriously with clear emphasis and conviction.",
    "surprised": "Please speak in a naturally surprised tone without exaggerating.",
    "questioning": "Please speak with a natural questioning tone and clear focus.",
    "thinking": "Please speak thoughtfully in a calm, pondering tone.",
    "sad": "Please speak in a subdued, slightly sad, restrained tone.",
    "angry": "Please speak in a firm, dissatisfied, annoyed tone without screaming.",
    "shy": "Please speak in a shy, soft, slightly hesitant tone.",
    "playful": "Please speak in a playful, lighthearted tone with a hint of a smile.",
    "fearful": "Speak fearfully and nervously with a slightly trembling, tense tone.",
    "disgusted": "Speak with mild disgust, annoyance, and an unimpressed, deadpan tone.",
    "crying": "Speak with a tearful, choking-up voice on the verge of crying.",
    "proud": "Speak proudly and smugly with bright confidence and a self-satisfied smile.",
    "tired": "Speak in a tired, sleepy, languid, low-energy tone at a relaxed pace.",
    "embarrassed": "Speak awkwardly and embarrassedly with slight hesitation.",
    "tsundere": (
        "Speak in a pouty, tsundere tone—slightly prickly on the surface yet affectionate "
        "underneath."
    ),
    "sarcastic": "Speak in a teasing, witty, mildly sarcastic tone.",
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

SPEAKING_STYLE_TEMPLATES: dict[str, str] = {
    "whisper": "用轻声耳语、贴近麦克风说悄悄话的语气说话。",
    "breathy": "用轻柔带气声、呼吸感明显的语气说话。",
}

SPEAKING_STYLE_TEMPLATES_EN: dict[str, str] = {
    "whisper": "Speak in a soft, intimate whisper.",
    "breathy": "Speak in a soft, airy, breathy voice.",
}

INTENSITY_HINTS_EN: tuple[tuple[float, str], ...] = (
    (0.4, "Keep the emotion subtle and natural."),
    (0.75, "Use a natural, moderate emotional intensity."),
    (1.01, "Express the emotion clearly while staying natural."),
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
    (0.4, "语气轻微，保持自然，不要夸张。"),
    (0.75, "语气自然，情绪强度适中。"),
    (1.01, "情绪表达明显一些，但仍然自然、不要表演化。"),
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
    """Build a CosyVoice2 ``inference_instruct2`` prompt ending with ``<|endofprompt|>``.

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

    parts: list[str] = []
    if base:
        parts.append(base)
        parts.append(intensity_hint(intensity, language=lang))
    if style_text:
        style_key = SPEAKING_STYLE_ALIASES.get(style_text.lower())
        style_templates = SPEAKING_STYLE_TEMPLATES_EN if is_en else SPEAKING_STYLE_TEMPLATES
        if style_key is not None and style_key in style_templates:
            parts.append(style_templates[style_key])
        else:
            parts.append(f"Speaking style: {style_text}." if is_en else f"表达风格：{style_text}。")
    if words:
        if is_en:
            joined = ", ".join(words[:8])
            parts.append(f"Emphasize: {joined}.")
        else:
            joined = "、".join(words[:8])
            parts.append(f"重点突出“{joined}”。")

    sp = clamp_cosyvoice_speed(speed)
    if sp > 1.05:
        parts.append(
            "Speak slightly faster while staying clear." if is_en else "语速稍快，但要保持清晰。"
        )
    elif sp < 0.95:
        parts.append(
            "Speak slightly slower with natural pauses." if is_en else "语速稍慢，停顿自然。"
        )

    return _ensure_prompt_end(" ".join(part for part in parts if part))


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
