"""Single-source capability table for the 4-tier TTS architecture (low / medium / high / xhigh).

- ``low``: OpenVoice V2 + MeloTTS on CPU (unified Python 3.11 in-process).
- ``medium``: OpenVoice V2 + MeloTTS on GPU (NVIDIA CUDA / AMD ROCm / DirectML,
  in-process with safe CPU fallback and low-latency sentence streaming).
- ``high``: CosyVoice2-0.5B + OpenVoice V2 in-process bridge on GPU (CUDA /
  AMD ROCm) with native emotion & intensity control, inline emotion tags,
  cached speaker prompt tensors, and safe fallback to OpenVoice V2.
- ``xhigh``: Qwen3-TTS 1.7B isolated sidecar on GPU (CUDA / AMD ROCm) with
  native emotion & intensity control, inline emotion tags, and ZH/EN/JP output.

Note: ``supports_streaming=True`` indicates sentence-level chunked streaming
playback (not intra-sentence token streaming).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TTSTier = Literal["low", "medium", "high", "xhigh"]
TTS_TIER_ORDER: tuple[TTSTier, ...] = ("low", "medium", "high", "xhigh")


@dataclass(frozen=True, slots=True)
class TTSCapabilities:
    """Declarative feature flags for one TTS tier."""

    tier: TTSTier
    label_zh: str
    implemented: bool
    supports_native_emotion: bool
    supports_inline_emotion_tag: bool
    supports_streaming: bool
    supports_rich_text_prosody: bool
    supports_speech_styles: bool
    supports_pitch_shift: bool
    supports_speed_control: bool
    supports_multitrack_voice_blend: bool
    supports_zero_shot_clone: bool
    supported_languages: tuple[str, ...]


TTS_CAPABILITIES: dict[TTSTier, TTSCapabilities] = {
    "low": TTSCapabilities(
        tier="low",
        label_zh="低档 · OpenVoice V2 + MeloTTS（CPU）",
        implemented=True,
        supports_native_emotion=False,
        supports_inline_emotion_tag=False,
        supports_streaming=False,
        supports_rich_text_prosody=True,
        supports_speech_styles=True,
        supports_pitch_shift=True,
        supports_speed_control=True,
        supports_multitrack_voice_blend=True,
        supports_zero_shot_clone=True,
        supported_languages=("ZH", "EN", "JP"),
    ),
    "medium": TTSCapabilities(
        tier="medium",
        label_zh="中档 · OpenVoice V2 + MeloTTS（GPU 加速）",
        implemented=True,
        supports_native_emotion=False,
        supports_inline_emotion_tag=False,
        supports_streaming=True,
        supports_rich_text_prosody=True,
        supports_speech_styles=True,
        supports_pitch_shift=True,
        supports_speed_control=True,
        supports_multitrack_voice_blend=True,
        supports_zero_shot_clone=True,
        supported_languages=("ZH", "EN", "JP"),
    ),
    "high": TTSCapabilities(
        tier="high",
        label_zh="高档 · CosyVoice2-0.5B + OpenVoice V2（原生情感 · GPU 加速）",
        implemented=True,
        supports_native_emotion=True,
        supports_inline_emotion_tag=True,
        supports_streaming=True,
        supports_rich_text_prosody=True,
        supports_speech_styles=True,
        supports_pitch_shift=True,
        supports_speed_control=True,
        supports_multitrack_voice_blend=True,
        supports_zero_shot_clone=True,
        supported_languages=("ZH", "EN"),
    ),
    "xhigh": TTSCapabilities(
        tier="xhigh",
        label_zh="超高档 · Qwen3-TTS 1.7B（GPU 独立引擎）",
        implemented=True,
        supports_native_emotion=True,
        supports_inline_emotion_tag=True,
        supports_streaming=True,
        supports_rich_text_prosody=True,
        supports_speech_styles=True,
        supports_pitch_shift=True,
        supports_speed_control=True,
        supports_multitrack_voice_blend=True,
        supports_zero_shot_clone=True,
        supported_languages=("ZH", "EN", "JP"),
    ),
}


def normalize_tts_tier(tier: str | None) -> TTSTier:
    """Normalize arbitrary user/config input to a valid ``TTSTier``."""
    raw = (tier or "low").strip().lower()
    if raw in TTS_CAPABILITIES:
        return raw  # type: ignore[return-value]
    return "low"


def get_tts_capabilities(tier: str | None = "low") -> TTSCapabilities:
    """Return the capability descriptor for ``tier`` (defaults safely to ``low``)."""
    return TTS_CAPABILITIES[normalize_tts_tier(tier)]


def format_tts_prompt_guidance(caps: TTSCapabilities) -> str:
    """Render concise capability-gated prompt guidance for ``LiveAgent``."""
    langs = "/".join(caps.supported_languages)
    lines = [
        f"当前语音档位：{caps.label_zh}（支持语言：{langs}）。",
    ]
    if caps.supports_inline_emotion_tag:
        lines.append(
            "语音富文本支持音量/速度/音调/情绪/强度/语气/重音/拖音及停顿/表情/动作/拟声标签，"
            "可使用 <情绪=开心:0.8> 或 <情绪=开心|强度=0.8> 细粒度控制情绪强度，"
            "也可传递 emotion 和 emotion_intensity（0.0-1.0，默认 0.7）参数驱动原生情感合成。"
        )
    else:
        lines.append(
            "当前语音引擎不支持原生情感合成；请优先用文字措辞、句内 <表情=.../>、"
            "<动作=.../> 与音量/速度/音调/停顿等韵律标签表达情绪"
            "（需要持续保持时再用 vts_set_emotion）。"
        )
    return "\n".join(lines)


def build_tts_speak_tool_description(caps: TTSCapabilities) -> str:
    """Render a capability-accurate ``tts_speak`` tool description for LLM/MCP callers."""
    langs = "/".join(caps.supported_languages)
    tag_fields = ["音量=0.2..3", "速度=0.5..2", "音调=-4..4"]
    if caps.supports_inline_emotion_tag:
        tag_fields.append(
            "情绪=开心/兴奋/友好/温柔/平静/冷静/严肃/强调/惊讶/疑问/思考/委屈/哭腔/生气/嫌弃/"
            "害羞/尴尬/撒娇/傲娇/得意/害怕/疲惫/嘲讽[:0.0..1.0]"
        )
        tag_fields.append("强度=0.0..1.0")
    tag_fields.extend(["语气=气声/悄悄话/吐舌/鼓嘴", "重音=1", "拖音=1.3"])
    tags_spec = "|".join(tag_fields)

    params = ["text (required non-empty string)"]
    if caps.supports_native_emotion:
        params.append(
            "emotion (optional string: neutral, happy, excited, friendly, gentle, calm, serious, "
            "emphasis, surprised, questioning, thinking, sad, angry, shy, playful, fearful, "
            "disgusted, crying, proud, tired, embarrassed, tsundere, sarcastic, or ZH aliases)"
        )
        params.append(
            "emotion_intensity (optional number 0.0-1.0, default 0.7 — controls native "
            "emotion expressiveness from mild <0.4 to expressive >=0.75)"
        )
    params.extend(
        [
            "voice (optional voice-pack id or name override)",
            "speed (number 0.5-2.0, default 1.0)",
            "interrupt (boolean, default false — stop current playback and clear pending queue)",
            "wait_done (boolean, default false — await completion when true, else enqueue)",
            "speech_style (enum: normal, tongue_out, cheek_puff; default normal — "
            "normal is untouched, tongue_out gives softened sibilants plus a subtle airy lisp "
            "while keeping vowels bright, cheek_puff gives a steep low-pass plus warm 260-550 Hz "
            "cavity resonance and softened attacks)",
        ]
    )
    ret_fields = [
        "ok: true",
        "utterance_id: str",
        "queued: bool",
        "queue_size: int",
        "text",
    ]
    if caps.supports_native_emotion:
        ret_fields.extend(["emotion", "emotion_intensity"])
    ret_fields.extend(
        [
            "voice",
            "speed",
            "speech_style",
            "interrupt",
            "wait_done",
        ]
    )
    emotion_note = ""
    if not caps.supports_native_emotion:
        emotion_note = (
            f" Active tier '{caps.tier}' ({langs}) focuses on clear prosody, pitch, "
            "speed, and stage cues."
        )
    return (
        "Purpose: Synthesize and queue/play speech audio for the avatar (OBS subtitles are "
        "automatically stripped of inline tags). Call once per spoken reply and do not repeat "
        f"the same text in your final assistant message. Supported languages: {langs}."
        f"{emotion_note}\n"
        f"Inline rich-text tags (optional, compact): <{tags_spec}>文本</>, plus inline "
        "<停顿=0.5/> <表情=开心/> <动作=歪头/> <笑/> <轻笑/> <叹气/> <吸气/> <哼/>.\n"
        f"Parameters: {'; '.join(params)}.\n"
        f"Returns: {{{', '.join(ret_fields)}}} (wait_done=true resolves with final playback "
        "result); empty text returns {ok: false, error: 'Empty text', utterance_id: null, "
        "queued: false, queue_size: int}. The offline StubTTSBackend returns the same core "
        "fields but omits queued/queue_size."
    )


__all__ = [
    "TTSTier",
    "TTSCapabilities",
    "TTS_CAPABILITIES",
    "TTS_TIER_ORDER",
    "build_tts_speak_tool_description",
    "format_tts_prompt_guidance",
    "get_tts_capabilities",
    "normalize_tts_tier",
]
