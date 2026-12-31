"""Pure-Python/NumPy inline rich-text speech parser, stitcher, and cue scheduler.

Supports compact inline control markup designed for low LLM token overhead, e.g.::

    <音量=3|速度=1.2>你好</><停顿=0.5/>我叫<速度=0.5>小</><音量=2|情绪=强调>云！</>

Plain text without markup bypasses stitching with zero behavioral change.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.tts.speech_style import apply_speech_style

logger = logging.getLogger(__name__)

_EPS = 1e-9
_TAG_RE = re.compile(r"<([^<>\n]{0,160})>")
_DURATION_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|秒)?\s*$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BOLD_RE = re.compile(r"\*\*([^\*\n]+)\*\*")
_MD_UNDERLINE_BOLD_RE = re.compile(r"__([^_\n]+)__")
_MD_INLINE_CODE_RE = re.compile(r"`([^`\n]*)`")
_HALLUCINATED_SELF_CLOSING_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_ -]{1,32}$")
_STAGE_ASTERISK_RE = re.compile(r"\*([\u4e00-\u9fff]{1,8})\*")
_STAGE_PAREN_RE = re.compile(
    r"[（(]\s*(?:"
    r"(?:轻|偷|窃|傻|苦|坏|抿嘴|咧嘴|捂嘴|捂脸|扑哧一?|噗嗤一?)?笑(?:了笑|一声|起来)?|"
    r"哈哈|嘿嘿|嘻嘻|偷乐|"
    r"(?:轻|长)?叹(?:了?一口?气|气)|吸气|深呼吸|深吸一口气|哼|唔|咳嗽|轻咳|清嗓子|"
    r"点头|点点头|点(?:了)?[一两三]?下头|"
    r"摇头|摇摇头|摇(?:了)?[一两三]?下头|"
    r"歪头|歪歪头|歪(?:了)?[一两三]?下头|"
    r"吐舌|吐吐舌|吐舌头|嘟嘴|嘟嘟嘴|鼓嘴|鼓鼓嘴|鼓腮|鼓腮帮子|做鬼脸|鬼脸|"
    r"眨眼|眨眨眼|眨(?:了)?[一两三]?下眼|"
    r"脸红|害羞|捂脸|捂嘴|托腮|挠头|耸肩|搓手|拍手|拍拍手|摆手|摆摆手|"
    r"挥手|挥挥手|挥(?:了)?[一两三]?下手|"
    r"蹦跳|蹦蹦跳跳|蹦(?:了)?[一两三]?下|跳(?:了)?[一两三]?下|跳起来|"
    r"转圈|转个圈|转(?:了)?[一两三]?圈|摇尾巴|伸懒腰|打哈欠|跺脚|颤抖|发抖"
    r")\s*[）)]"
)
_STRONG_SENTENCE_END_CHARS = frozenset("。！？!?；;…\n")
_SOFT_CLAUSE_END_CHARS = frozenset("，,、")
_TRAILING_CLOSERS = frozenset("”’」』\"'）)")
_CJK_PUNCT_MAP = {
    ",": "，",
    ".": "。",
    "!": "！",
    "?": "？",
    ";": "；",
    ":": "：",
}
_HALF_WIDTH_RUN_NEAR_CJK_RE = re.compile(
    r"(?<=[\u4e00-\u9fff])[,.!?;:]+|[,.!?;:]+(?=[ \t]*[\u4e00-\u9fff])"
)
_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|…{2,})")
_DUP_PUNCT_RE = re.compile(r"([，。！？；：、…])\1+")
_ELLIPSIS_TAIL_RE = re.compile(r"…[，。、；：]+")
_MULTI_SPACE_RE = re.compile(r"[ \t\u3000]{2,}")
_SPACE_AROUND_CJK_PUNCT_RE = re.compile(r"\s*([，。！？；：、…])\s*")
_DECIMAL_DOT_GUARD_RE = re.compile(r"(?<=\d)\.(?=\d)")

_MIN_VOLUME = 0.2
_MAX_VOLUME = 3.0
_MIN_SPEED = 0.5
_MAX_SPEED = 2.0
_MIN_PITCH = -4.0
_MAX_PITCH = 4.0
_MAX_PAUSE_SEC = 3.0
_MAX_DRAWL = 1.8

ExtendedSpeechStyle = Literal["normal", "tongue_out", "cheek_puff", "breathy", "whisper"]
ParalinguisticName = Literal["laugh", "chuckle", "sigh", "inhale", "hum"]

_ATTR_KEY_ALIASES: dict[str, str] = {
    "音量": "volume",
    "响度": "volume",
    "vol": "volume",
    "volume": "volume",
    "速度": "speed",
    "语速": "speed",
    "rate": "speed",
    "speed": "speed",
    "音调": "pitch",
    "音高": "pitch",
    "声调": "pitch",
    "pitch": "pitch",
    "情绪": "emotion",
    "情感": "emotion",
    "emo": "emotion",
    "emotion": "emotion",
    "强度": "emotion_intensity",
    "情绪强度": "emotion_intensity",
    "emotion_intensity": "emotion_intensity",
    "intensity": "emotion_intensity",
    "语气": "style",
    "口吻": "style",
    "style": "style",
    "重音": "stress",
    "强调": "stress",
    "stress": "stress",
    "emphasis": "stress",
    "拖音": "drawl",
    "拉长": "drawl",
    "drawl": "drawl",
    "stretch": "drawl",
}

_EMOTION_ALIASES: dict[str, str] = {
    "正常": "neutral",
    "normal": "neutral",
    "none": "neutral",
    "无": "neutral",
    "平静": "calm",
    "冷静": "calm",
    "沉稳": "calm",
    "从容": "calm",
    "平和": "calm",
    "calm": "calm",
    "友好": "friendly",
    "亲切": "friendly",
    "热情": "friendly",
    "friendly": "friendly",
    "neutral": "neutral",
    "中性": "neutral",
    "开心": "happy",
    "快乐": "happy",
    "高兴": "happy",
    "愉快": "happy",
    "happy": "happy",
    "smile": "happy",
    "微笑": "happy",
    "活泼": "excited",
    "兴奋": "excited",
    "激动": "excited",
    "元气": "excited",
    "excited": "excited",
    "温柔": "gentle",
    "柔和": "gentle",
    "轻柔": "gentle",
    "体贴": "gentle",
    "gentle": "gentle",
    "委屈": "sad",
    "难过": "sad",
    "伤心": "sad",
    "失落": "sad",
    "沮丧": "sad",
    "sad": "sad",
    "惊讶": "surprised",
    "吃惊": "surprised",
    "震惊": "surprised",
    "surprised": "surprised",
    "生气": "angry",
    "愤怒": "angry",
    "不满": "angry",
    "恼火": "angry",
    "angry": "angry",
    "害羞": "shy",
    "羞涩": "shy",
    "不好意思": "shy",
    "腼腆": "shy",
    "shy": "shy",
    "强调": "emphasis",
    "认真": "emphasis",
    "emphasis": "emphasis",
    "严肃": "serious",
    "庄重": "serious",
    "郑重": "serious",
    "serious": "serious",
    "撒娇": "playful",
    "调皮": "playful",
    "俏皮": "playful",
    "playful": "playful",
    "思考": "thinking",
    "thinking": "thinking",
    "疑问": "questioning",
    "好奇": "questioning",
    "疑惑": "questioning",
    "curious": "questioning",
    "questioning": "questioning",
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

_STYLE_ALIASES: dict[str, ExtendedSpeechStyle] = {
    "正常": "normal",
    "normal": "normal",
    "吐舌": "tongue_out",
    "吐舌含糊": "tongue_out",
    "大舌头": "tongue_out",
    "tongue_out": "tongue_out",
    "鼓嘴": "cheek_puff",
    "鼓腮": "cheek_puff",
    "鼓腮闷声": "cheek_puff",
    "cheek_puff": "cheek_puff",
    "气声": "breathy",
    "轻喘": "breathy",
    "breathy": "breathy",
    "悄悄话": "whisper",
    "耳语": "whisper",
    "低语": "whisper",
    "whisper": "whisper",
}

_VTS_EMOTION_ALIASES: dict[str, EmotionName] = {
    "正常": EmotionName.NEUTRAL,
    "平静": EmotionName.NEUTRAL,
    "neutral": EmotionName.NEUTRAL,
    "微笑": EmotionName.SMILE,
    "smile": EmotionName.SMILE,
    "开心": EmotionName.HAPPY,
    "高兴": EmotionName.HAPPY,
    "活泼": EmotionName.HAPPY,
    "兴奋": EmotionName.HAPPY,
    "happy": EmotionName.HAPPY,
    "excited": EmotionName.HAPPY,
    "委屈": EmotionName.SAD,
    "难过": EmotionName.SAD,
    "伤心": EmotionName.SAD,
    "sad": EmotionName.SAD,
    "生气": EmotionName.ANGRY,
    "愤怒": EmotionName.ANGRY,
    "angry": EmotionName.ANGRY,
    "惊讶": EmotionName.SURPRISED,
    "吃惊": EmotionName.SURPRISED,
    "surprised": EmotionName.SURPRISED,
    "害羞": EmotionName.SHY,
    "羞涩": EmotionName.SHY,
    "shy": EmotionName.SHY,
    "思考": EmotionName.THINKING,
    "thinking": EmotionName.THINKING,
}

_VTS_ACTION_ALIASES: dict[str, ActionName] = {
    "摇摆": ActionName.SWAY_LR,
    "晃动": ActionName.SWAY_LR,
    "sway_lr": ActionName.SWAY_LR,
    "蹦跳": ActionName.BOUNCE_UD,
    "上下晃": ActionName.BOUNCE_UD,
    "bounce_ud": ActionName.BOUNCE_UD,
    "点头": ActionName.NOD,
    "nod": ActionName.NOD,
    "摇头": ActionName.SHAKE_HEAD,
    "shake_head": ActionName.SHAKE_HEAD,
    "歪头": ActionName.TILT_HEAD,
    "侧头": ActionName.TILT_HEAD,
    "tilt_head": ActionName.TILT_HEAD,
    "发抖": ActionName.SHIVER,
    "抖动": ActionName.SHIVER,
    "shiver": ActionName.SHIVER,
    "吓一跳": ActionName.SURPRISE_JUMP,
    "惊跳": ActionName.SURPRISE_JUMP,
    "surprise_jump": ActionName.SURPRISE_JUMP,
    "吐舌": ActionName.TONGUE_OUT,
    "吐舌头": ActionName.TONGUE_OUT,
    "tongue_out": ActionName.TONGUE_OUT,
    "嘟嘴": ActionName.POUT,
    "pout": ActionName.POUT,
    "鼓嘴": ActionName.CHEEK_PUFF,
    "鼓腮": ActionName.CHEEK_PUFF,
    "cheek_puff": ActionName.CHEEK_PUFF,
    "鬼脸": ActionName.SILLY_FACE,
    "做鬼脸": ActionName.SILLY_FACE,
    "silly_face": ActionName.SILLY_FACE,
    "眨眼": ActionName.WINK,
    "wink": ActionName.WINK,
}

_PARALINGUISTIC_ALIASES: dict[str, ParalinguisticName] = {
    "笑": "laugh",
    "大笑": "laugh",
    "哈哈": "laugh",
    "笑哭": "laugh",
    "笑死": "laugh",
    "laugh": "laugh",
    "轻笑": "chuckle",
    "偷笑": "chuckle",
    "窃笑": "chuckle",
    "chuckle": "chuckle",
    "叹气": "sigh",
    "轻叹": "sigh",
    "哭": "sigh",
    "sigh": "sigh",
    "吸气": "inhale",
    "深呼吸": "inhale",
    "inhale": "inhale",
    "breath": "inhale",
    "哼": "hum",
    "唔": "hum",
    "hum": "hum",
}

# Pure facial/emotion tags that previously lived in _PARALINGUISTIC_ALIASES and must
# continue mapping strictly to VTS emotion cues (even without trailing '/').
_BARE_EXPRESSION_ONLY_ALIASES = frozenset({"微笑", "害羞"})


@dataclass(frozen=True, slots=True)
class _EmotionProsody:
    volume_mult: float = 1.0
    speed_mult: float = 1.0
    pitch_delta: float = 0.0
    stress: bool = False
    vts_emotion: EmotionName | None = None
    vts_intensity: float = 0.75


_EMOTION_PROSODY: dict[str, _EmotionProsody] = {
    "neutral": _EmotionProsody(1.0, 1.0, 0.0, False, None, 0.0),
    "calm": _EmotionProsody(0.96, 0.96, -0.1, False, EmotionName.NEUTRAL, 0.50),
    "friendly": _EmotionProsody(1.04, 1.02, 0.4, False, EmotionName.SMILE, 0.68),
    "happy": _EmotionProsody(1.08, 1.05, 0.7, False, EmotionName.HAPPY, 0.78),
    "excited": _EmotionProsody(1.18, 1.12, 1.1, False, EmotionName.HAPPY, 0.92),
    "gentle": _EmotionProsody(0.90, 0.93, -0.2, False, EmotionName.SMILE, 0.60),
    "sad": _EmotionProsody(0.85, 0.88, -0.8, False, EmotionName.SAD, 0.75),
    "surprised": _EmotionProsody(1.15, 1.08, 1.4, True, EmotionName.SURPRISED, 0.85),
    "angry": _EmotionProsody(1.22, 1.06, 0.3, True, EmotionName.ANGRY, 0.82),
    "shy": _EmotionProsody(0.86, 0.94, 0.5, False, EmotionName.SHY, 0.75),
    "emphasis": _EmotionProsody(1.15, 0.94, 0.4, True, None, 0.0),
    "playful": _EmotionProsody(1.06, 1.05, 0.9, False, EmotionName.SMILE, 0.72),
    "thinking": _EmotionProsody(0.96, 0.95, 0.0, False, EmotionName.THINKING, 0.70),
    "serious": _EmotionProsody(1.08, 0.94, -0.3, True, EmotionName.NEUTRAL, 0.78),
    "questioning": _EmotionProsody(1.02, 0.98, 0.6, False, EmotionName.THINKING, 0.72),
    "fearful": _EmotionProsody(0.92, 1.05, 0.4, False, EmotionName.SURPRISED, 0.65),
    "disgusted": _EmotionProsody(0.95, 0.95, -0.5, False, EmotionName.ANGRY, 0.50),
    "crying": _EmotionProsody(0.82, 0.85, -0.6, False, EmotionName.SAD, 0.90),
    "proud": _EmotionProsody(1.10, 1.02, 0.6, False, EmotionName.SMILE, 0.80),
    "tired": _EmotionProsody(0.84, 0.86, -0.7, False, EmotionName.SAD, 0.40),
    "embarrassed": _EmotionProsody(0.90, 0.93, 0.3, False, EmotionName.SHY, 0.72),
    "tsundere": _EmotionProsody(1.04, 1.04, 0.5, False, EmotionName.SHY, 0.68),
    "sarcastic": _EmotionProsody(1.02, 0.97, 0.2, False, EmotionName.SMILE, 0.62),
}

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on", "是", "强", "开"})


@dataclass(frozen=True, slots=True)
class RichTextStyle:
    """Active inline prosody and style state for a speech segment."""

    volume: float = 1.0
    speed: float = 1.0
    pitch: float = 0.0
    emotion: str | None = None
    emotion_intensity: float | None = None
    style: ExtendedSpeechStyle = "normal"
    stress: bool = False
    drawl: float = 1.0
    volume_explicit: bool = False
    style_explicit: bool = False

    def is_plain(self) -> bool:
        return (
            abs(self.volume - 1.0) < 1e-6
            and abs(self.speed - 1.0) < 1e-6
            and abs(self.pitch) < 1e-6
            and self.emotion is None
            and self.emotion_intensity is None
            and self.style == "normal"
            and not self.stress
            and abs(self.drawl - 1.0) < 1e-6
        )


@dataclass(frozen=True, slots=True)
class RichTextSegment:
    """Parsed element of a rich-text utterance."""

    kind: Literal["text", "pause", "cue", "paralinguistic"]
    text: str = ""
    style: RichTextStyle = field(default_factory=RichTextStyle)
    pause_sec: float = 0.0
    cue_kind: Literal["emotion", "action"] | None = None
    cue_name: str = ""
    cue_intensity: float = 0.8
    cue_duration: float | None = None
    paralinguistic: str = ""


@dataclass(frozen=True, slots=True)
class TimedStageCue:
    """Frame-aligned VTS emotion/action cue relative to stitched PCM start."""

    offset_sec: float
    kind: Literal["emotion", "action"]
    name: str
    intensity: float = 0.8
    duration: float | None = None


@dataclass(frozen=True, slots=True)
class StitchedRichAudio:
    """Stitched mono float32 PCM waveform with clean subtitle text and VTS cues."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    plain_text: str
    stage_cues: list[TimedStageCue]
    segment_count: int
    engine_name: str = ""
    voice_id: str = ""
    warnings: tuple[str, ...] = ()
    truncated: bool = False


def _clamp_float(raw: str, lo: float, hi: float, default: float) -> float:
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return max(lo, min(hi, value))


def _parse_duration_sec(raw: str) -> float | None:
    match = _DURATION_RE.match(raw)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    unit = (match.group(2) or "s").lower()
    if unit == "ms":
        value /= 1000.0
    return max(0.0, min(_MAX_PAUSE_SEC, value))


def _split_cue_value(raw: str) -> tuple[str, float]:
    """Parse ``开心`` or ``开心:0.7`` into ``(name, clamped_intensity)``."""
    cleaned = raw.strip()
    if ":" in cleaned or "：" in cleaned:
        sep = ":" if ":" in cleaned else "："
        name_part, val_part = cleaned.split(sep, 1)
        return name_part.strip(), _clamp_float(val_part, 0.0, 1.0, 0.8)
    return cleaned, 0.8


def has_rich_text_markup(text: str) -> bool:
    """Fast check returning ``True`` when ``text`` contains any ``<...>`` tag candidate."""
    if not text or "<" not in text:
        return False
    return _TAG_RE.search(text) is not None


def _apply_style_attributes(base: RichTextStyle, body: str) -> tuple[RichTextStyle, bool]:
    """Parse ``key=val|key=val`` attributes onto ``base``.

    Returns ``(updated_style, matched_any_known_attr)``.
    """
    volume = base.volume
    speed = base.speed
    pitch = base.pitch
    emotion = base.emotion
    emotion_intensity = base.emotion_intensity
    style = base.style
    stress = base.stress
    drawl = base.drawl
    volume_explicit = base.volume_explicit
    style_explicit = base.style_explicit
    matched = False

    for item in body.split("|"):
        token = item.strip()
        if not token:
            continue
        if "=" not in token:
            low_tok = token.lower()
            if low_tok in ("重音", "强调", "stress", "emphasis"):
                stress = True
                matched = True
            elif low_tok in ("拖音", "拉长", "drawl", "stretch"):
                drawl = max(drawl, 1.35)
                matched = True
            continue
        raw_key, raw_val = token.split("=", 1)
        key = _ATTR_KEY_ALIASES.get(raw_key.strip().lower())
        val = raw_val.strip()
        if key is None or not val:
            continue
        matched = True
        if key == "volume":
            parsed = _clamp_float(val, _MIN_VOLUME, _MAX_VOLUME, volume)
            volume = parsed
            volume_explicit = True
        elif key == "speed":
            speed = _clamp_float(val, _MIN_SPEED, _MAX_SPEED, speed)
        elif key == "pitch":
            pitch = _clamp_float(val.lstrip("+"), _MIN_PITCH, _MAX_PITCH, pitch)
            if val.startswith("-"):
                pitch = _clamp_float(val, _MIN_PITCH, _MAX_PITCH, pitch)
        elif key == "emotion":
            raw_emo_name = val
            inline_intensity: float | None = None
            if ":" in val or "：" in val:
                sep = ":" if ":" in val else "："
                name_part, val_part = val.split(sep, 1)
                raw_emo_name = name_part.strip()
                raw_int = val_part.strip()
                if raw_int:
                    try:
                        parsed_num = float(raw_int)
                        if math.isfinite(parsed_num):
                            inline_intensity = max(0.0, min(1.0, parsed_num))
                    except ValueError:
                        inline_intensity = None
            mapped = _EMOTION_ALIASES.get(raw_emo_name.lower())
            if mapped is not None:
                emotion = mapped
                if inline_intensity is not None:
                    emotion_intensity = inline_intensity
            elif inline_intensity is not None:
                emotion_intensity = inline_intensity
        elif key == "emotion_intensity":
            emotion_intensity = _clamp_float(
                val, 0.0, 1.0, emotion_intensity if emotion_intensity is not None else 0.7
            )
        elif key == "style":
            mapped_style = _STYLE_ALIASES.get(val.lower())
            if mapped_style is not None:
                style = mapped_style
                style_explicit = True
        elif key == "stress":
            stress = val.lower() in _TRUTHY_VALUES
        elif key == "drawl":
            if val.lower() in _TRUTHY_VALUES:
                drawl = 1.35
            elif val.lower() in ("0", "false", "no", "off", "否", "关"):
                drawl = 1.0
            else:
                drawl = _clamp_float(val, 1.0, _MAX_DRAWL, drawl)

    updated = RichTextStyle(
        volume=volume,
        speed=speed,
        pitch=pitch,
        emotion=emotion,
        emotion_intensity=emotion_intensity,
        style=style,
        stress=stress,
        drawl=drawl,
        volume_explicit=volume_explicit,
        style_explicit=style_explicit,
    )
    return updated, matched


def _try_parse_self_closing_event(
    raw_body: str, *, is_self_closing: bool = False
) -> RichTextSegment | None:
    """Parse inline events like ``停顿=0.5``, ``表情=开心``, ``动作=歪头``, or ``笑``."""
    cleaned = raw_body.strip()
    if not cleaned:
        return None

    low = cleaned.lower()
    para = _PARALINGUISTIC_ALIASES.get(low)
    if para is not None:
        return RichTextSegment(kind="paralinguistic", paralinguistic=para)

    if is_self_closing or low in _BARE_EXPRESSION_ONLY_ALIASES:
        vts_emo = _VTS_EMOTION_ALIASES.get(low)
        if vts_emo is not None:
            return RichTextSegment(
                kind="cue",
                cue_kind="emotion",
                cue_name=vts_emo.value,
                cue_intensity=0.75,
            )

    if "=" in cleaned:
        raw_key, raw_val = cleaned.split("=", 1)
        key = raw_key.strip().lower()
        val = raw_val.strip()
        if key in ("停顿", "暂停", "pause", "break"):
            dur = _parse_duration_sec(val)
            if dur is not None:
                return RichTextSegment(kind="pause", pause_sec=dur)
            return None
        if key in ("表情", "emotion", "emo") and "|" not in cleaned:
            name_raw, intensity = _split_cue_value(val)
            vts_emo = _VTS_EMOTION_ALIASES.get(name_raw.lower())
            if vts_emo is not None:
                return RichTextSegment(
                    kind="cue",
                    cue_kind="emotion",
                    cue_name=vts_emo.value,
                    cue_intensity=intensity,
                )
            return None
        if key in ("动作", "action", "act") and "|" not in cleaned:
            name_raw, intensity = _split_cue_value(val)
            vts_act = _VTS_ACTION_ALIASES.get(name_raw.lower())
            if vts_act is not None:
                return RichTextSegment(
                    kind="cue",
                    cue_kind="action",
                    cue_name=vts_act.value,
                    cue_intensity=intensity,
                )
            return None

    return None


_KNOWN_CLOSE_NAMES = frozenset(_ATTR_KEY_ALIASES) | {"span", "rich", "tag"}
_KNOWN_EVENT_KEYS = frozenset(
    {"停顿", "暂停", "pause", "break", "表情", "emotion", "emo", "动作", "action", "act"}
)


def _append_text_segment(
    segments: list[RichTextSegment],
    text_piece: str,
    style: RichTextStyle,
) -> None:
    if not text_piece:
        return
    if segments and segments[-1].kind == "text" and segments[-1].style == style:
        prev = segments[-1]
        segments[-1] = RichTextSegment(kind="text", text=prev.text + text_piece, style=style)
    else:
        segments.append(RichTextSegment(kind="text", text=text_piece, style=style))


def parse_rich_text(text: str) -> list[RichTextSegment]:
    """Parse inline rich-text speech markup into a flat ordered list of segments.

    Fault-tolerant rules:
    - Plain text without ``<...>`` returns a single plain segment immediately.
    - Unclosed span tags close cleanly at end of utterance.
    - Closing tags accept ``</>`` or known named closers (e.g. ``</音量>`` / ``</speed>``);
      extra closers are ignored without error.
    - Non-markup ``<...>`` sequences (such as math comparisons ``1 < 2 and 3 > 2`` or
      unrecognized ``<foo>`` / ``</foo>`` tokens) are preserved as literal spoken text.
    """
    if not text:
        return []
    if not has_rich_text_markup(text):
        return [RichTextSegment(kind="text", text=text)]

    segments: list[RichTextSegment] = []
    stack: list[RichTextStyle] = [RichTextStyle()]

    cursor = 0
    for match in _TAG_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            _append_text_segment(segments, text[cursor:start], stack[-1])
        cursor = end

        raw_match = match.group(0)
        raw_body = match.group(1).strip()
        if not raw_body:
            _append_text_segment(segments, raw_match, stack[-1])
            continue

        # Closing tag: </> or known named closer (e.g. </音量>, </speed>).
        if raw_body.startswith("/"):
            close_name = raw_body[1:].strip().lower()
            if not close_name or close_name in _KNOWN_CLOSE_NAMES:
                if len(stack) > 1:
                    stack.pop()
            else:
                _append_text_segment(segments, raw_match, stack[-1])
            continue

        is_self_closing = raw_body.endswith("/")
        body = raw_body[:-1].strip() if is_self_closing else raw_body

        # Try inline event first (pause / VTS emotion / VTS action / paralinguistic cue).
        event_seg = _try_parse_self_closing_event(body, is_self_closing=is_self_closing)
        if event_seg is not None:
            segments.append(event_seg)
            continue

        if is_self_closing:
            # Strip malformed known event/style self-closers (e.g. <停顿=bad/>, <停顿/>, <音量=2/>)
            # and LLM-hallucinated English action tags (e.g. <bounce ud/>, <tilt_head/>, <nod />),
            # while preserving math comparisons (1 < 2/>) and non-English unknown tokens (<未知/>).
            key_prefix = body.split("=", 1)[0].strip().lower()
            if (
                key_prefix in _KNOWN_EVENT_KEYS
                or key_prefix in _KNOWN_CLOSE_NAMES
                or _HALLUCINATED_SELF_CLOSING_RE.fullmatch(body)
            ):
                continue
            _append_text_segment(segments, raw_match, stack[-1])
            continue

        next_style, matched = _apply_style_attributes(stack[-1], body)
        if matched:
            # When entering an emotion span that maps to a VTS emotion, emit a subtle cue.
            if (
                next_style.emotion
                and next_style.emotion != stack[-1].emotion
                and next_style.emotion in _EMOTION_PROSODY
            ):
                prosody = _EMOTION_PROSODY[next_style.emotion]
                if prosody.vts_emotion is not None:
                    cue_int = (
                        next_style.emotion_intensity
                        if next_style.emotion_intensity is not None
                        else prosody.vts_intensity
                    )
                    segments.append(
                        RichTextSegment(
                            kind="cue",
                            cue_kind="emotion",
                            cue_name=prosody.vts_emotion.value,
                            cue_intensity=cue_int,
                        )
                    )
            stack.append(next_style)
        else:
            # Not a recognized markup tag (e.g. math like "1 < 2 and 3 > 2"): preserve verbatim.
            _append_text_segment(segments, raw_match, stack[-1])

    if cursor < len(text):
        _append_text_segment(segments, text[cursor:], stack[-1])

    return segments


def _strip_stage_parens(text: str) -> str:
    """Remove standalone parenthetical stage directions while keeping normal explanations."""
    if not text or ("（" not in text and "(" not in text):
        return text
    cleaned = _STAGE_PAREN_RE.sub("", text)
    if cleaned == text:
        return text
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def strip_rich_text(text: str) -> str:
    """Return only clean spoken text with rich-text tags and stage directions removed."""
    if not text:
        return ""
    if not has_rich_text_markup(text):
        return _strip_stage_parens(text)
    parts = [seg.text for seg in parse_rich_text(text) if seg.kind == "text" and seg.text]
    return _strip_stage_parens("".join(parts))


def _count_spoken_chars(text: str) -> int:
    """Count non-whitespace, non-punctuation characters for chunk sizing."""
    return sum(
        1
        for ch in text
        if not ch.isspace()
        and ch not in _STRONG_SENTENCE_END_CHARS
        and ch not in _SOFT_CLAUSE_END_CHARS
        and ch not in _TRAILING_CLOSERS
        and ch not in "：:.（）()"
    )


DEFAULT_CHUNK_HARD_CAP_CHARS = 60


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "_'-")


def _split_text_at_boundaries(
    text: str,
    *,
    is_first_chunk: bool,
    current_spoken_chars: int,
    remaining_after_segment: int,
    first_clause_min_chars: int,
    soft_split_min_chars: int,
    min_tail_chars: int,
    hard_cap_chars: int | None = DEFAULT_CHUNK_HARD_CAP_CHARS,
) -> list[tuple[str, bool]]:
    """Split a text segment into ``(piece, ends_chunk)`` tuples respecting prosody boundaries."""
    if not text:
        return []
    total_in_seg = _count_spoken_chars(text)
    pieces: list[tuple[str, bool]] = []
    start = 0
    acc_spoken = current_spoken_chars
    consumed_in_seg = 0
    first_mode = is_first_chunk
    hard_cap = max(1, int(hard_cap_chars)) if hard_cap_chars is not None else None
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        is_strong = ch in _STRONG_SENTENCE_END_CHARS
        is_soft = ch in _SOFT_CLAUSE_END_CHARS
        if not is_strong and not is_soft:
            if not ch.isspace() and ch not in _TRAILING_CLOSERS and ch not in "：:.（）()":
                acc_spoken += 1
                consumed_in_seg += 1
            remaining_total = (total_in_seg - consumed_in_seg) + remaining_after_segment
            if (
                hard_cap is not None
                and acc_spoken >= hard_cap
                and remaining_total >= min_tail_chars
            ):
                cut_idx = i + 1
                # Avoid splitting mid-word in ASCII/English text when possible.
                if cut_idx < n and _is_ascii_word_char(ch) and _is_ascii_word_char(text[cut_idx]):
                    # Prefer backing up to the most recent space within 20 chars.
                    space_idx = -1
                    search_lo = max(start + 1, i - 20)
                    for k in range(i, search_lo - 1, -1):
                        if text[k].isspace():
                            space_idx = k + 1
                            break
                    if space_idx > start:
                        back_removed = _count_spoken_chars(text[space_idx:cut_idx])
                        cut_idx = space_idx
                        consumed_in_seg -= back_removed
                    else:
                        # Single very long ASCII token: wait up to +24 chars before forced cut.
                        if acc_spoken < hard_cap + 24:
                            i += 1
                            continue
                piece = text[start:cut_idx]
                if piece:
                    pieces.append((piece, True))
                start = cut_idx
                i = cut_idx
                acc_spoken = 0
                first_mode = False
                continue
            i += 1
            continue

        # Consume consecutive sentence punctuation and trailing closing quotes/parens.
        j = i + 1
        while j < n and (
            text[j] in _STRONG_SENTENCE_END_CHARS
            or text[j] in _TRAILING_CLOSERS
            or (is_soft and text[j] in _SOFT_CLAUSE_END_CHARS)
        ):
            j += 1

        remaining_total = (total_in_seg - consumed_in_seg) + remaining_after_segment
        soft_threshold = first_clause_min_chars if first_mode else soft_split_min_chars
        can_flush_strong = is_strong and acc_spoken >= 1 and remaining_total >= min_tail_chars
        can_flush_soft = (
            is_soft
            and soft_threshold > 0
            and acc_spoken >= soft_threshold
            and remaining_total >= min_tail_chars
        )
        if can_flush_strong or can_flush_soft:
            piece = text[start:j]
            if piece:
                pieces.append((piece, True))
            start = j
            acc_spoken = 0
            first_mode = False
        i = j

    if start < n:
        pieces.append((text[start:], False))
    return pieces


def split_segments_into_chunks(
    segments: list[RichTextSegment],
    *,
    first_clause_min_chars: int = 6,
    soft_split_min_chars: int = 16,
    min_tail_chars: int = 4,
    hard_cap_chars: int | None = DEFAULT_CHUNK_HARD_CAP_CHARS,
) -> list[list[RichTextSegment]]:
    """Group parsed rich-text segments into natural playable sentence chunks.

    - Never splits inside ``<...>`` tags (operates on already-parsed segments).
    - Preserves each segment's exact ``RichTextStyle`` across chunk boundaries.
    - Flushes chunk 0 early at a soft clause comma when >= ``first_clause_min_chars``
      for snappy time-to-first-audio.
    - Splits subsequent long comma-joined clauses once >= ``soft_split_min_chars`` so
      background synthesis finishes before the current chunk finishes playing (no dead-air gaps).
    - Keeps tiny trailing tails (< ``min_tail_chars``) attached to avoid choppy clips.
    """
    if not segments:
        return []

    # Precompute spoken characters remaining strictly after each segment index.
    spoken_counts = [
        _count_spoken_chars(seg.text) if seg.kind == "text" else 0 for seg in segments
    ]
    suffix_spoken = [0] * len(segments)
    running = 0
    for idx in range(len(segments) - 1, -1, -1):
        suffix_spoken[idx] = running
        running += spoken_counts[idx]

    if running == 0:
        return [list(segments)]

    chunks: list[list[RichTextSegment]] = []
    cur_chunk: list[RichTextSegment] = []
    cur_spoken = 0

    for idx, seg in enumerate(segments):
        if seg.kind != "text":
            cur_chunk.append(seg)
            continue

        is_first_chunk = len(chunks) == 0
        split_pieces = _split_text_at_boundaries(
            seg.text,
            is_first_chunk=is_first_chunk,
            current_spoken_chars=cur_spoken,
            remaining_after_segment=suffix_spoken[idx],
            first_clause_min_chars=first_clause_min_chars,
            soft_split_min_chars=soft_split_min_chars,
            min_tail_chars=min_tail_chars,
            hard_cap_chars=hard_cap_chars,
        )
        for piece, ends_chunk in split_pieces:
            if piece:
                cur_chunk.append(RichTextSegment(kind="text", text=piece, style=seg.style))
                cur_spoken += _count_spoken_chars(piece)
            if ends_chunk and cur_chunk:
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_spoken = 0

    if cur_chunk:
        if chunks and not any(s.kind == "text" and s.text.strip() for s in cur_chunk):
            # Attach trailing non-text cues/pauses cleanly to the last playable chunk.
            chunks[-1].extend(cur_chunk)
        else:
            chunks.append(cur_chunk)

    return chunks if chunks else [list(segments)]


def split_rich_text_chunks(
    text: str,
    *,
    first_clause_min_chars: int = 6,
    soft_split_min_chars: int = 16,
    min_tail_chars: int = 4,
    hard_cap_chars: int | None = DEFAULT_CHUNK_HARD_CAP_CHARS,
) -> list[list[RichTextSegment]]:
    """Parse ``text`` and split it into natural streaming-ready segment chunks."""
    segments = parse_rich_text(text)
    return split_segments_into_chunks(
        segments,
        first_clause_min_chars=first_clause_min_chars,
        soft_split_min_chars=soft_split_min_chars,
        min_tail_chars=min_tail_chars,
        hard_cap_chars=hard_cap_chars,
    )


def normalize_spoken_text(text: str) -> str:
    """Lightweight pure-Python text normalization for natural OpenVoice V2 / MeloTTS G2P pauses.

    - Strips stray Markdown (``**``, ``__``, `` ` ``, leading ``#``).
    - Removes common inline stage-direction notes (e.g. ``*歪头*``, ``（笑）``).
    - Converts half-width punctuation next to CJK characters to full-width Chinese marks
      while preserving decimal numbers (e.g. ``3.14``) and pure English runs.
    - Collapses duplicate punctuation and redundant whitespace.
    """
    if not text:
        return ""
    out = _MD_HEADING_RE.sub("", text)
    out = _MD_BOLD_RE.sub(r"\1", out)
    out = _MD_UNDERLINE_BOLD_RE.sub(r"\1", out)
    out = _MD_INLINE_CODE_RE.sub(r"\1", out)
    out = _STAGE_ASTERISK_RE.sub("", out)
    out = _STAGE_PAREN_RE.sub("", out)

    # Protect decimal dots such as 3.14 before punctuation conversion.
    dot_sentinel = "\ue000"
    out = _DECIMAL_DOT_GUARD_RE.sub(dot_sentinel, out)
    out = _ELLIPSIS_RE.sub("…", out)

    def _replace_punct(match: re.Match[str]) -> str:
        return "".join(_CJK_PUNCT_MAP.get(ch, ch) for ch in match.group(0))

    out = _HALF_WIDTH_RUN_NEAR_CJK_RE.sub(_replace_punct, out)
    out = out.replace(dot_sentinel, ".")

    out = _DUP_PUNCT_RE.sub(r"\1", out)
    out = _ELLIPSIS_TAIL_RE.sub("…", out)
    out = _SPACE_AROUND_CJK_PUNCT_RE.sub(r"\1", out)
    out = _MULTI_SPACE_RE.sub(" ", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Pure-NumPy DSP helpers for stitching, soft limiting, and extended styles
# ---------------------------------------------------------------------------


def _as_mono_f32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)


def _bandpass_noise(
    length: int,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    seed: int = 20261223,
) -> np.ndarray:
    if length <= 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float64)
    rng = np.random.default_rng(seed + length)
    white = rng.standard_normal(length)
    n_fft = 1 << max(6, int(math.ceil(math.log2(max(length, 64) * 2))))
    spec = np.fft.rfft(white, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    mask = np.zeros_like(freqs)
    lo_edge = max(20.0, low_hz * 0.75)
    hi_edge = min(sample_rate * 0.48, high_hz * 1.15)
    in_band = (freqs >= lo_edge) & (freqs <= hi_edge)
    if np.any(in_band):
        lo_ramp = np.clip((freqs - lo_edge) / max(1.0, low_hz - lo_edge), 0.0, 1.0)
        hi_ramp = np.clip((hi_edge - freqs) / max(1.0, hi_edge - high_hz), 0.0, 1.0)
        mask = np.minimum(lo_ramp, hi_ramp)
    noise = np.fft.irfft(spec * mask, n=n_fft)[:length]
    rms = float(np.sqrt(np.mean(noise * noise))) if noise.size else 0.0
    if rms > _EPS:
        noise /= rms
    return noise


def _amplitude_envelope(signal: np.ndarray, sample_rate: int, win_ms: float = 18.0) -> np.ndarray:
    if signal.size == 0:
        return np.zeros(0, dtype=np.float64)
    win = max(3, int(round(sample_rate * win_ms / 1000.0)) | 1)
    win = min(win, signal.size if signal.size % 2 == 1 else max(1, signal.size - 1))
    if win <= 1:
        return np.abs(signal)
    kernel = np.hanning(win).astype(np.float64)
    total = float(kernel.sum())
    if total <= _EPS:
        return np.abs(signal)
    kernel /= total
    pad = win // 2
    padded = np.pad(signal * signal, (pad, pad), mode="reflect")
    return np.sqrt(np.maximum(np.convolve(padded, kernel, mode="valid")[: signal.size], 0.0))


def apply_extended_speech_style(
    samples: np.ndarray,
    sample_rate: int,
    style: ExtendedSpeechStyle | str = "normal",
) -> np.ndarray:
    """Apply ``normal``, ``tongue_out``, ``cheek_puff``, ``breathy``, or ``whisper``."""
    arr = _as_mono_f32(samples)
    if arr.size == 0 or sample_rate <= 0:
        return arr
    if style in ("normal", "tongue_out", "cheek_puff"):
        return apply_speech_style(arr, sample_rate, style)

    sig = arr.astype(np.float64, copy=True)
    input_rms = float(np.sqrt(np.mean(sig * sig)))
    if input_rms < 1e-6:
        return np.zeros(arr.size, dtype=np.float32)

    env = _amplitude_envelope(sig, sample_rate, win_ms=16.0)
    env_max = float(np.max(env))
    norm_env = env / env_max if env_max > _EPS else np.zeros_like(env)

    n_fft = 1 << max(6, int(math.ceil(math.log2(max(sig.size, 64) + 256))))
    spec = np.fft.rfft(sig, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    if style == "breathy":
        # Gentle high-frequency airiness + soft breath noise tracking voiced energy.
        tilt = 0.85 + 0.35 * np.clip((freqs - 1200.0) / 3000.0, 0.0, 1.0)
        filtered = np.fft.irfft(spec * tilt, n=n_fft)[: sig.size]
        air = _bandpass_noise(sig.size, sample_rate, 1600.0, 6200.0, seed=101)
        out = filtered * 0.88 + air * norm_env * (input_rms * 0.42)
        out_rms = float(np.sqrt(np.mean(out * out)))
        if out_rms > _EPS:
            out *= (input_rms * 0.92) / out_rms
        return np.clip(np.nan_to_num(out, nan=0.0), -1.0, 1.0).astype(np.float32)

    if style == "whisper":
        # Suppress strong low-frequency voicing, replace largely with envelope-shaped air.
        voicing_cut = np.clip((freqs - 700.0) / 1400.0, 0.08, 1.0)
        hf_soft = 1.0 / np.sqrt(1.0 + (freqs / 6500.0) ** 4)
        unvoiced = np.fft.irfft(spec * voicing_cut * hf_soft, n=n_fft)[: sig.size]
        air = _bandpass_noise(sig.size, sample_rate, 900.0, 5600.0, seed=202)
        out = unvoiced * 0.30 + air * norm_env * (input_rms * 1.15)
        out_rms = float(np.sqrt(np.mean(out * out)))
        if out_rms > _EPS:
            out *= (input_rms * 0.68) / out_rms
        return np.clip(np.nan_to_num(out, nan=0.0), -1.0, 1.0).astype(np.float32)

    return arr


def apply_stress_boost(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply modest energy gain and a crisp onset accent for emphasized spans."""
    arr = _as_mono_f32(samples)
    if arr.size == 0 or sample_rate <= 0:
        return arr
    out = arr.astype(np.float64, copy=True)
    attack_len = min(out.size, max(1, int(round(sample_rate * 0.08))))
    ramp = np.linspace(1.22, 1.08, attack_len, dtype=np.float64)
    out[:attack_len] *= ramp
    if out.size > attack_len:
        out[attack_len:] *= 1.08
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def apply_soft_limiter(
    samples: np.ndarray,
    *,
    threshold: float = 0.85,
    ceiling: float = 0.98,
) -> np.ndarray:
    """Apply a smooth ``tanh`` soft limiter so high-volume spans stay punchy without clipping."""
    arr = _as_mono_f32(samples)
    if arr.size == 0:
        return arr
    thresh = max(0.1, min(0.95, float(threshold)))
    ceil = max(thresh + 0.02, min(1.0, float(ceiling)))
    headroom = ceil - thresh
    x = arr.astype(np.float64, copy=False)
    mag = np.abs(x)
    over = mag > thresh
    if not np.any(over):
        return np.ascontiguousarray(np.clip(arr, -ceil, ceil), dtype=np.float32)
    out = x.copy()
    compressed = thresh + headroom * np.tanh((mag[over] - thresh) / headroom)
    out[over] = np.sign(x[over]) * compressed
    return np.ascontiguousarray(
        np.clip(np.nan_to_num(out, nan=0.0), -ceil, ceil),
        dtype=np.float32,
    )


def trim_segment_silence(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.008,
    margin_ms: float = 20.0,
) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping a small natural margin."""
    arr = _as_mono_f32(samples)
    if arr.size == 0 or sample_rate <= 0:
        return arr
    active = np.flatnonzero(np.abs(arr) >= float(threshold))
    if active.size == 0:
        return arr
    margin = max(0, int(round(sample_rate * margin_ms / 1000.0)))
    start = max(0, int(active[0]) - margin)
    end = min(arr.size, int(active[-1]) + 1 + margin)
    if end <= start:
        return arr
    return np.ascontiguousarray(arr[start:end], dtype=np.float32)


def crossfade_concat(
    chunks: list[tuple[np.ndarray, bool]],
    sample_rate: int,
    *,
    crossfade_ms: float = 15.0,
) -> np.ndarray:
    """Join ``(pcm, is_speech)`` chunks with raised-cosine crossfade between speech spans.

    Explicit silence pauses are concatenated with exact duration preserved (only a tiny
    2ms edge fade prevents clicks).
    """
    valid = [(_as_mono_f32(pcm), is_speech) for pcm, is_speech in chunks if pcm.size > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    if len(valid) == 1:
        return np.ascontiguousarray(valid[0][0], dtype=np.float32)

    xfade_target = max(1, int(round(sample_rate * crossfade_ms / 1000.0)))
    acc = valid[0][0].astype(np.float64, copy=True)
    prev_is_speech = valid[0][1]

    for next_pcm_f32, next_is_speech in valid[1:]:
        nxt = next_pcm_f32.astype(np.float64, copy=False)
        if prev_is_speech and next_is_speech:
            xfade = min(xfade_target, acc.size // 2, nxt.size // 2)
            if xfade > 1:
                t = np.linspace(0.0, 0.5 * math.pi, xfade, dtype=np.float64)
                fade_out = np.cos(t)
                fade_in = np.sin(t)
                blended = acc[-xfade:] * fade_out + nxt[:xfade] * fade_in
                acc = np.concatenate((acc[:-xfade], blended, nxt[xfade:]))
            else:
                acc = np.concatenate((acc, nxt))
        else:
            acc = np.concatenate((acc, nxt))
        prev_is_speech = next_is_speech

    return np.ascontiguousarray(np.nan_to_num(acc, nan=0.0), dtype=np.float32)


def synthesize_paralinguistic_cue(cue: str, sample_rate: int = 24000) -> np.ndarray:
    """Deprecated pure-NumPy cue generator (no longer used in live/preview playback).

    Kept only for backward compatibility with direct imports/unit tests. Playback
    uses verified engine-native paralinguistic tokens when available and falls back
    to VTS expression cues without injecting artificial noise or extra pauses.
    """
    sr = max(8000, int(sample_rate))
    name = _PARALINGUISTIC_ALIASES.get(cue.lower(), cue.lower())

    def _fade(sig: np.ndarray, ms: float = 12.0) -> np.ndarray:
        n = min(sig.size // 2, max(1, int(round(sr * ms / 1000.0))))
        if n <= 1:
            return sig
        ramp = np.sin(np.linspace(0.0, 0.5 * math.pi, n, dtype=np.float64))
        out = sig.copy()
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
        return out

    if name == "laugh":
        pulses: list[np.ndarray] = []
        for idx, dur_s in enumerate((0.085, 0.080, 0.095)):
            n = max(16, int(round(sr * dur_s)))
            air = _bandpass_noise(n, sr, 900.0, 3200.0, seed=300 + idx)
            env = np.sin(np.linspace(0.0, math.pi, n, dtype=np.float64)) ** 1.4
            pulses.append(_fade(air * env * (0.14 - idx * 0.02), ms=8.0))
            pulses.append(np.zeros(int(round(sr * 0.045)), dtype=np.float64))
        return np.ascontiguousarray(np.concatenate(pulses), dtype=np.float32)

    if name == "chuckle":
        pulses = []
        for idx, dur_s in enumerate((0.070, 0.075)):
            n = max(16, int(round(sr * dur_s)))
            air = _bandpass_noise(n, sr, 800.0, 2600.0, seed=400 + idx)
            env = np.sin(np.linspace(0.0, math.pi, n, dtype=np.float64)) ** 1.6
            pulses.append(_fade(air * env * 0.11, ms=8.0))
            pulses.append(np.zeros(int(round(sr * 0.04)), dtype=np.float64))
        return np.ascontiguousarray(np.concatenate(pulses), dtype=np.float32)

    if name == "sigh":
        n = max(32, int(round(sr * 0.42)))
        air = _bandpass_noise(n, sr, 500.0, 2400.0, seed=500)
        t = np.linspace(0.0, 1.0, n, dtype=np.float64)
        env = np.sin(math.pi * t) ** 0.9 * (1.15 - 0.55 * t)
        return np.ascontiguousarray(_fade(air * env * 0.10, ms=20.0), dtype=np.float32)

    if name == "inhale":
        n = max(32, int(round(sr * 0.28)))
        air = _bandpass_noise(n, sr, 1100.0, 4200.0, seed=600)
        t = np.linspace(0.0, 1.0, n, dtype=np.float64)
        env = (t**0.7) * np.sin(math.pi * t) ** 0.8
        return np.ascontiguousarray(_fade(air * env * 0.09, ms=16.0), dtype=np.float32)

    if name == "hum":
        n = max(32, int(round(sr * 0.30)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        f0 = 230.0 + 18.0 * np.sin(math.pi * t / max(1e-6, t[-1]))
        phase = 2.0 * math.pi * np.cumsum(f0) / float(sr)
        wave = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)
        env = np.sin(np.linspace(0.0, math.pi, n, dtype=np.float64)) ** 0.85
        return np.ascontiguousarray(_fade(wave * env * 0.12, ms=18.0), dtype=np.float32)

    return np.zeros(int(round(sr * 0.15)), dtype=np.float32)


def _effective_segment_params(
    seg_style: RichTextStyle,
    *,
    base_speed: float,
    base_pitch_shift: float,
    base_speech_style: str,
    apply_emotion_prosody: bool = True,
) -> tuple[float, float, float, ExtendedSpeechStyle, bool]:
    """Compute ``(volume, speed, pitch_shift, style, stress)`` for one text segment.

    When ``apply_emotion_prosody`` is ``False`` (native-emotion engines such as
    CosyVoice2), skip ``_EMOTION_PROSODY`` volume/speed/pitch/stress modulation so
    emotion is not double-applied; explicit user markup tags still apply.
    """
    prosody = (
        _EMOTION_PROSODY.get(seg_style.emotion or "neutral", _EMOTION_PROSODY["neutral"])
        if apply_emotion_prosody
        else _EMOTION_PROSODY["neutral"]
    )
    volume = (
        seg_style.volume
        if seg_style.volume_explicit
        else seg_style.volume * prosody.volume_mult
    )
    volume = max(_MIN_VOLUME, min(_MAX_VOLUME, volume))

    speed = float(base_speed) * seg_style.speed * prosody.speed_mult
    if seg_style.drawl > 1.0:
        speed /= max(1.0, min(_MAX_DRAWL, seg_style.drawl))
    speed = max(_MIN_SPEED, min(_MAX_SPEED, speed))

    pitch_shift = float(base_pitch_shift) + seg_style.pitch + prosody.pitch_delta
    pitch_shift = max(-6.0, min(6.0, pitch_shift))

    resolved_style: ExtendedSpeechStyle = (
        seg_style.style
        if seg_style.style_explicit
        else (base_speech_style if base_speech_style in _STYLE_ALIASES.values() else "normal")  # type: ignore[assignment]
    )
    stress = seg_style.stress or prosody.stress
    return volume, speed, pitch_shift, resolved_style, stress


def _synthesizer_accepts_kwarg(
    synthesizer: Any,
    kwarg: str,
    *,
    allow_var_keyword: bool = True,
) -> bool:
    """Return True if ``synthesizer.synthesize_async`` accepts ``kwarg`` (optionally via ``**kwargs``)."""
    fn = getattr(synthesizer, "synthesize_async", None)
    if fn is None:
        return False
    with contextlib.suppress(TypeError, ValueError):
        params = inspect.signature(fn).parameters
        if kwarg in params:
            return True
        if allow_var_keyword:
            return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return False


_NATIVE_SPEAKING_STYLES = frozenset({"whisper", "breathy"})


def _synthesizer_accepts_emotion(synthesizer: Any) -> bool:
    """Return True if ``synthesizer.synthesize_async`` accepts an ``emotion`` keyword."""
    return _synthesizer_accepts_kwarg(synthesizer, "emotion")


def _synthesizer_handles_native_emotion(
    synthesizer: Any,
    *,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
) -> bool:
    """Return True if ``synthesizer`` natively renders emotion for this request route."""
    hook = getattr(synthesizer, "supports_native_emotion_for", None)
    if callable(hook):
        return bool(hook(voice_profile=voice_profile, voice_id=voice_id))
    return _synthesizer_accepts_emotion(synthesizer)


def _synthesizer_handles_native_style(
    synthesizer: Any,
    style: str,
    *,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
) -> bool:
    """Return True if ``synthesizer`` natively renders ``style`` for this request route."""
    normalized = (style or "").strip().lower()
    if normalized not in _NATIVE_SPEAKING_STYLES:
        return False
    hook = getattr(synthesizer, "supports_native_speaking_style_for", None)
    if callable(hook):
        return bool(hook(normalized, voice_profile=voice_profile, voice_id=voice_id))
    return _synthesizer_handles_native_emotion(
        synthesizer, voice_profile=voice_profile, voice_id=voice_id
    ) and _synthesizer_accepts_kwarg(
        synthesizer, "speaking_style", allow_var_keyword=False
    )


def _native_paralinguistic_token(
    synthesizer: Any,
    cue_name: str,
    *,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
) -> str | None:
    """Return an engine-verified native inline token for ``cue_name``, or ``None``.

    Non-native engines (e.g. OpenVoice V2 + MeloTTS, IndexTTS 2.5 Q8_0,
    or fallback paths) MUST return ``None`` so bracket tokens are never read aloud
    and no artificial white noise is injected.
    """
    hook = getattr(synthesizer, "native_paralinguistic_token_for", None)
    if not callable(hook):
        return None
    token = hook(cue_name, voice_profile=voice_profile, voice_id=voice_id)
    if not token:
        return None
    cleaned = str(token).strip()
    return cleaned or None


def _paralinguistic_fallback_cue(cue_name: str) -> RichTextSegment | None:
    """Map a paralinguistic tag to a subtle VTS emotion cue with zero audio noise."""
    if cue_name in ("laugh", "chuckle"):
        return RichTextSegment(
            kind="cue",
            cue_kind="emotion",
            cue_name=EmotionName.HAPPY.value,
            cue_intensity=0.75,
            cue_duration=1.2,
        )
    if cue_name == "sigh":
        return RichTextSegment(
            kind="cue",
            cue_kind="emotion",
            cue_name=EmotionName.SAD.value,
            cue_intensity=0.45,
            cue_duration=1.5,
        )
    return None


def group_rich_text_segments(
    segments: list[RichTextSegment],
    *,
    synthesizer: Any | None = None,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
) -> list[tuple[str, Any]]:
    """Coalesce rich-text segments into ordered ``text_group`` / ``pause`` / ``cue`` items.

    Shared single source of truth for both buffered and streaming rich-text synthesis so
    native paralinguistic tokens never drift across explicit pauses and pure VTS cues
    never inject artificial noise or extra splits.
    """
    grouped_items: list[tuple[str, Any]] = []
    cur_text_parts: list[str] = []
    cur_has_speakable = False
    cur_visible_chars = 0
    cur_style: RichTextStyle | None = None
    cur_inline_cues: list[tuple[int, RichTextSegment]] = []
    pending_prefix_tokens: list[str] = []

    def _flush_text_group() -> None:
        nonlocal cur_text_parts, cur_has_speakable, cur_visible_chars, cur_style, cur_inline_cues
        if cur_style is None:
            return
        raw_joined = "".join(cur_text_parts)
        if cur_has_speakable:
            grouped_items.append(
                ("text_group", (raw_joined, cur_style, list(cur_inline_cues), cur_visible_chars))
            )
        else:
            for _pos, cue_seg in cur_inline_cues:
                grouped_items.append(("cue", cue_seg))
        cur_text_parts = []
        cur_has_speakable = False
        cur_visible_chars = 0
        cur_style = None
        cur_inline_cues = []

    for seg in segments:
        if seg.kind == "pause":
            pause_sec = max(0.0, min(_MAX_PAUSE_SEC, seg.pause_sec))
            if pause_sec > 0.0:
                _flush_text_group()
                # Do not let a prefix native token (e.g. "<笑/><停顿=0.5/>你好")
                # drift past an explicit pause away from its VTS cue position.
                pending_prefix_tokens.clear()
                grouped_items.append(("pause", pause_sec))
            continue

        if seg.kind == "cue":
            if seg.cue_kind is not None and seg.cue_name:
                if cur_style is not None:
                    cur_inline_cues.append((cur_visible_chars, seg))
                else:
                    grouped_items.append(("cue", seg))
            continue

        if seg.kind == "paralinguistic":
            cue_name = str(seg.paralinguistic)
            native_token = _native_paralinguistic_token(
                synthesizer,
                cue_name,
                voice_profile=voice_profile,
                voice_id=voice_id,
            )
            if native_token is not None:
                if cur_style is not None:
                    cur_text_parts.append(native_token)
                else:
                    pending_prefix_tokens.append(native_token)
            vts_cue = _paralinguistic_fallback_cue(cue_name)
            if vts_cue is not None:
                if cur_style is not None:
                    cur_inline_cues.append((cur_visible_chars, vts_cue))
                else:
                    grouped_items.append(("cue", vts_cue))
            continue

        if not seg.text:
            continue
        if cur_style is not None and seg.style != cur_style:
            _flush_text_group()
        if cur_style is None:
            cur_style = seg.style
            if pending_prefix_tokens:
                cur_text_parts.extend(pending_prefix_tokens)
                pending_prefix_tokens.clear()
        cur_text_parts.append(seg.text)
        if normalize_spoken_text(seg.text):
            cur_has_speakable = True
        cur_visible_chars += len(seg.text)

    _flush_text_group()
    # Any trailing native tokens without adjacent speakable text are dropped cleanly
    # so models never receive standalone bracket tokens (e.g. "[laughter]").
    pending_prefix_tokens.clear()
    return grouped_items


async def synthesize_rich_text_segments_async(
    synthesizer: Any,
    segments: list[RichTextSegment],
    *,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
    base_speed: float = 1.0,
    base_pitch_shift: float = 0.0,
    base_speech_style: str = "normal",
    base_emotion: str | None = None,
    base_emotion_intensity: float | None = None,
    default_sample_rate: int = 24000,
    crossfade_ms: float = 15.0,
    trim_silence: bool = True,
    cancel_check: Any = None,
) -> StitchedRichAudio:
    """Synthesize parsed rich-text segments into one stitched PCM buffer + timed stage cues."""
    plain_text = _strip_stage_parens(
        "".join(seg.text for seg in segments if seg.kind == "text" and seg.text)
    )
    pass_emotion = _synthesizer_accepts_emotion(synthesizer)
    pass_emotion_intensity = _synthesizer_accepts_kwarg(synthesizer, "emotion_intensity")
    pass_cancel_check = callable(cancel_check) and _synthesizer_accepts_kwarg(
        synthesizer, "cancel_check"
    )
    handles_native_emotion = _synthesizer_handles_native_emotion(
        synthesizer,
        voice_profile=voice_profile,
        voice_id=voice_id,
    )

    grouped_items = group_rich_text_segments(
        segments,
        synthesizer=synthesizer,
        voice_profile=voice_profile,
        voice_id=voice_id,
    )

    # First pass: synthesize speech groups so the real synthesizer sample rate is known
    # before materializing any leading pause buffers.
    pending_items: list[tuple[str, Any]] = []
    target_sample_rate = max(8000, int(default_sample_rate))
    sr_known = False
    engine_name = ""
    resolved_voice_id = voice_id or ""
    collected_warnings: list[str] = []
    seen_warnings: set[str] = set()
    any_truncated = False

    for item_kind, item_payload in grouped_items:
        if item_kind == "cue":
            pending_items.append(("cue", item_payload))
            continue

        if item_kind == "pause":
            pending_items.append(("pause", item_payload))
            continue

        raw_text, seg_style_obj, inline_cues, total_visible_chars = item_payload
        spoken = normalize_spoken_text(raw_text)
        if not spoken:
            for _pos, cue_seg in inline_cues:
                pending_items.append(("cue", cue_seg))
            continue

        volume, speed, pitch_shift, seg_style, stress = _effective_segment_params(
            seg_style_obj,
            base_speed=base_speed,
            base_pitch_shift=base_pitch_shift,
            base_speech_style=base_speech_style,
            apply_emotion_prosody=not handles_native_emotion,
        )
        synth_kwargs: dict[str, Any] = {
            "voice_profile": voice_profile,
            "voice_id": voice_id,
            "speed": speed,
            "pitch_shift": pitch_shift,
        }
        if pass_emotion:
            seg_emotion = seg_style_obj.emotion or base_emotion
            if seg_emotion:
                synth_kwargs["emotion"] = seg_emotion
        if pass_emotion_intensity:
            seg_intensity = (
                seg_style_obj.emotion_intensity
                if seg_style_obj.emotion_intensity is not None
                else base_emotion_intensity
            )
            if seg_intensity is not None:
                synth_kwargs["emotion_intensity"] = seg_intensity
        style_handled_natively = _synthesizer_handles_native_style(
            synthesizer,
            seg_style,
            voice_profile=voice_profile,
            voice_id=voice_id,
        )
        if style_handled_natively:
            synth_kwargs["speaking_style"] = seg_style
        if pass_cancel_check:
            if cancel_check():
                break
            synth_kwargs["cancel_check"] = cancel_check
        audio = await synthesizer.synthesize_async(spoken, **synth_kwargs)
        for warn in tuple(getattr(audio, "warnings", ()) or ()):
            cleaned_warn = str(warn or "").strip()
            if cleaned_warn and cleaned_warn not in seen_warnings:
                seen_warnings.add(cleaned_warn)
                collected_warnings.append(cleaned_warn)
        if bool(getattr(audio, "truncated", False)):
            any_truncated = True
        seg_sr = int(getattr(audio, "sample_rate", 0) or 0)
        if seg_sr > 0 and not sr_known:
            target_sample_rate = seg_sr
            sr_known = True

        raw = _as_mono_f32(getattr(audio, "samples", np.zeros(0, dtype=np.float32)))
        if getattr(audio, "engine_name", ""):
            engine_name = str(audio.engine_name)
        if getattr(audio, "voice_id", ""):
            resolved_voice_id = str(audio.voice_id)

        if raw.size == 0:
            for _pos, cue_seg in inline_cues:
                pending_items.append(("cue", cue_seg))
            continue
        effective_sr = seg_sr if seg_sr > 0 else target_sample_rate
        dsp_style: ExtendedSpeechStyle = "normal" if style_handled_natively else seg_style
        pending_items.append(
            (
                "speech",
                (raw, effective_sr, dsp_style, stress, volume, inline_cues, total_visible_chars),
            )
        )

    # Second pass: materialize all buffers at target_sample_rate and compute exact cue offsets.
    chunks: list[tuple[np.ndarray, bool]] = []
    stage_cues: list[TimedStageCue] = []
    sample_rate = target_sample_rate
    xfade_target = max(1, int(round(sample_rate * crossfade_ms / 1000.0)))
    cumulative_samples = 0
    prev_is_speech = False
    rendered_segments = 0

    def _append_chunk(pcm: np.ndarray, is_speech: bool) -> int:
        nonlocal cumulative_samples, prev_is_speech
        clean = _as_mono_f32(pcm)
        if clean.size == 0:
            return cumulative_samples
        if chunks and prev_is_speech and is_speech:
            overlap = min(xfade_target, cumulative_samples // 2, clean.size // 2)
            if overlap <= 1:
                overlap = 0
            start_sample = cumulative_samples - overlap
            cumulative_samples += clean.size - overlap
        else:
            start_sample = cumulative_samples
            cumulative_samples += clean.size
        chunks.append((clean, is_speech))
        prev_is_speech = is_speech
        return start_sample

    for kind, payload in pending_items:
        if kind == "cue":
            seg = payload
            offset = float(cumulative_samples) / float(sample_rate) if sample_rate > 0 else 0.0
            stage_cues.append(
                TimedStageCue(
                    offset_sec=offset,
                    kind=seg.cue_kind,
                    name=seg.cue_name,
                    intensity=seg.cue_intensity,
                    duration=seg.cue_duration,
                )
            )
            continue

        if kind == "pause":
            pause_samples = int(round(float(payload) * sample_rate))
            if pause_samples > 0:
                _append_chunk(np.zeros(pause_samples, dtype=np.float32), False)
                rendered_segments += 1
            continue

        raw, seg_sr, seg_style, stress, volume, inline_cues, total_visible_chars = payload
        if trim_silence:
            raw = trim_segment_silence(raw, seg_sr, threshold=0.008, margin_ms=20.0)
        if raw.size == 0:
            offset = float(cumulative_samples) / float(sample_rate) if sample_rate > 0 else 0.0
            for _pos, cue_seg in inline_cues:
                stage_cues.append(
                    TimedStageCue(
                        offset_sec=offset,
                        kind=cue_seg.cue_kind,
                        name=cue_seg.cue_name,
                        intensity=cue_seg.cue_intensity,
                        duration=cue_seg.cue_duration,
                    )
                )
            continue
        if seg_style != "normal":
            raw = apply_extended_speech_style(raw, seg_sr, seg_style)
        if stress:
            raw = apply_stress_boost(raw, seg_sr)
        if abs(volume - 1.0) > 1e-4:
            raw = raw * np.float32(volume)

        start_sample = _append_chunk(raw, True)
        seg_dur = float(raw.size) / float(sample_rate) if sample_rate > 0 else 0.0
        base_offset = float(start_sample) / float(sample_rate) if sample_rate > 0 else 0.0
        denom = max(1, int(total_visible_chars))
        for char_pos, cue_seg in inline_cues:
            frac = max(0.0, min(1.0, float(char_pos) / float(denom)))
            stage_cues.append(
                TimedStageCue(
                    offset_sec=base_offset + seg_dur * frac,
                    kind=cue_seg.cue_kind,
                    name=cue_seg.cue_name,
                    intensity=cue_seg.cue_intensity,
                    duration=cue_seg.cue_duration,
                )
            )
        rendered_segments += 1

    stitched = crossfade_concat(chunks, sample_rate, crossfade_ms=crossfade_ms)
    limited = apply_soft_limiter(stitched, threshold=0.85, ceiling=0.98)
    duration_sec = float(limited.size) / float(sample_rate) if sample_rate > 0 else 0.0

    # Clamp any trailing cue offset cleanly within the audio duration.
    clamped_cues = [
        TimedStageCue(
            offset_sec=max(0.0, min(duration_sec, cue.offset_sec)),
            kind=cue.kind,
            name=cue.name,
            intensity=cue.intensity,
            duration=cue.duration,
        )
        for cue in stage_cues
    ]

    return StitchedRichAudio(
        samples=limited,
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        plain_text=plain_text,
        stage_cues=clamped_cues,
        segment_count=rendered_segments,
        engine_name=engine_name,
        voice_id=resolved_voice_id,
        warnings=tuple(collected_warnings),
        truncated=any_truncated,
    )


async def synthesize_rich_text_async(
    synthesizer: Any,
    text: str,
    *,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
    base_speed: float = 1.0,
    base_pitch_shift: float = 0.0,
    base_speech_style: str = "normal",
    base_emotion: str | None = None,
    base_emotion_intensity: float | None = None,
    default_sample_rate: int = 24000,
    crossfade_ms: float = 15.0,
    trim_silence: bool = True,
) -> StitchedRichAudio:
    """Synthesize a rich-text utterance into one stitched PCM buffer + timed stage cues."""
    return await synthesize_rich_text_segments_async(
        synthesizer,
        parse_rich_text(text),
        voice_profile=voice_profile,
        voice_id=voice_id,
        base_speed=base_speed,
        base_pitch_shift=base_pitch_shift,
        base_speech_style=base_speech_style,
        base_emotion=base_emotion,
        base_emotion_intensity=base_emotion_intensity,
        default_sample_rate=default_sample_rate,
        crossfade_ms=crossfade_ms,
        trim_silence=trim_silence,
    )


__all__ = [
    "ExtendedSpeechStyle",
    "ParalinguisticName",
    "RichTextSegment",
    "RichTextStyle",
    "StitchedRichAudio",
    "TimedStageCue",
    "apply_extended_speech_style",
    "apply_soft_limiter",
    "apply_stress_boost",
    "crossfade_concat",
    "has_rich_text_markup",
    "normalize_spoken_text",
    "parse_rich_text",
    "split_rich_text_chunks",
    "split_segments_into_chunks",
    "strip_rich_text",
    "synthesize_paralinguistic_cue",
    "synthesize_rich_text_async",
    "synthesize_rich_text_segments_async",
    "trim_segment_silence",
]