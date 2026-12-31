"""Single-source capability table for the 4-tier TTS architecture (low / medium / high / xhigh).

- ``low``: GPT-SoVITS v2ProPlus on CPU FP32 (direct streaming synthesis using
  blended ``ge_mix``; ZH/EN only).
- ``medium``: GPT-SoVITS v2ProPlus preferring GPU (with real operator probe) and
  explicit observable fallback to GPT-SoVITS CPU FP32 when GPU is unavailable.
  GPT-SoVITS v2ProPlus has NO native emotion, intensity, laughter, or breath cues.
- ``high``: Fun-CosyVoice3-0.5B-2512 quantized GGUF (``Lourdle/cosyvoice.cpp``)
  (Vulkan discrete GPU / CPU fallback; ZH/EN only) with native emotion,
  intensity control, inline emotion tags, cached ``prompt_speech.gguf`` speakers,
  incremental PCM streaming, and GPT-SoVITS anchor bridge for multi-track voices.
- ``xhigh``: IndexTTS 2.5 Q8_0 (``audio.cpp``) local native engine with
  8-dimensional native emotion vector + alpha intensity control, zero-shot
  reference cloning, segment-level streaming (NOT token-level), and ZH/EN
  language routing (CPU ZH verified; EN and non-R9700 Vulkan unverified).
  Does NOT support native paralinguistic cues (laughter/breath).

Note: ``supports_streaming=True`` indicates sentence- or segment-level chunked
streaming playback (not intra-sentence token streaming).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import Any, Literal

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
    supports_native_paralinguistic: bool = False
    route_mode: str = ""
    emotion_intensity_note: str = ""


TTS_CAPABILITIES: dict[TTSTier, TTSCapabilities] = {
    "low": TTSCapabilities(
        tier="low",
        label_zh="标准 · GPT-SoVITS v2ProPlus（CPU FP32 直出）",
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
        supported_languages=("ZH", "EN"),
        supports_native_paralinguistic=False,
    ),
    "medium": TTSCapabilities(
        tier="medium",
        label_zh="中档 · GPT-SoVITS v2ProPlus（GPU 优先 / 显式 CPU 回退）",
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
        supported_languages=("ZH", "EN"),
        supports_native_paralinguistic=False,
    ),
    "high": TTSCapabilities(
        tier="high",
        label_zh="高档 · CosyVoice3-0.5B-2512 量化版（原生情感 · Vulkan/CPU）",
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
        supports_native_paralinguistic=True,
    ),
    "xhigh": TTSCapabilities(
        tier="xhigh",
        label_zh="超高档 · IndexTTS 2.5 Q8_0（audio.cpp · 向量情绪/强度 · 分段输出）",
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
        supports_native_paralinguistic=False,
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


def _intensity_bucket_text(caps: TTSCapabilities, *, zh: bool = False) -> str:
    if caps.emotion_intensity_note:
        return caps.emotion_intensity_note
    if caps.tier == "xhigh":
        if zh:
            return "连续 0.0–1.0（emotion_alpha 向量强度）"
        return "continuous 0.0-1.0 (emotion_alpha vector strength)"
    if zh:
        return "<0.4 轻 / 0.4–0.75 中 / >=0.75 强"
    return "<0.4 subtle, 0.4-0.75 moderate, >=0.75 expressive"


def resolve_effective_tts_capabilities(
    base: TTSCapabilities | str | None,
    *,
    synthesizer: Any | None = None,
    voice_profile: Any | None = None,
    voice_id: str | None = None,
) -> TTSCapabilities:
    """Resolve conservative route-aware TTS capabilities for the active voice & engine.

    - For ``xhigh`` (IndexTTS 2.5 Q8_0), native 8-dim emotion vector & alpha are
      available whenever the synthesizer is ready; native paralinguistic cues
      (``<笑/>``/``<轻笑/>``/``<吸气/>``) are NOT supported.
    - Native paralinguistic cues are enabled ONLY when the tier supports them and
      the active synthesizer reports a native token.
    """
    caps = base if isinstance(base, TTSCapabilities) else get_tts_capabilities(base)
    native_emotion = bool(caps.supports_native_emotion)
    inline_emotion = bool(caps.supports_inline_emotion_tag)
    native_para = bool(caps.supports_native_paralinguistic)
    route_mode = caps.route_mode

    emo_hook = getattr(synthesizer, "supports_native_emotion_for", None) if synthesizer else None
    if callable(emo_hook):
        try:
            native_emotion = bool(
                emo_hook(voice_profile=voice_profile, voice_id=voice_id)
            )
        except Exception:
            native_emotion = False
        inline_emotion = native_emotion
        if caps.tier == "xhigh":
            route_mode = "indextts25_vector" if native_emotion else "fallback"
    elif caps.tier == "xhigh":
        route_mode = "indextts25_vector"

    para_hook = (
        getattr(synthesizer, "native_paralinguistic_token_for", None) if synthesizer else None
    )
    if not native_para:
        native_para = False
    elif callable(para_hook):
        supported_any = False
        for cue in ("laugh", "chuckle", "inhale"):
            with contextlib.suppress(Exception):
                if para_hook(cue, voice_profile=voice_profile, voice_id=voice_id):
                    supported_any = True
                    break
        native_para = supported_any

    intensity_note = ""
    if native_emotion:
        intensity_note = (
            "连续 0.0–1.0（emotion_alpha 向量强度）"
            if caps.tier == "xhigh"
            else "<0.4 轻 / 0.4–0.75 中 / >=0.75 强"
        )
    return replace(
        caps,
        supports_native_emotion=native_emotion,
        supports_inline_emotion_tag=inline_emotion,
        supports_native_paralinguistic=native_para,
        route_mode=route_mode,
        emotion_intensity_note=intensity_note,
    )


def format_tts_prompt_guidance(caps: TTSCapabilities) -> str:
    """Render concise capability-gated prompt guidance for ``LiveAgent``."""
    langs = "/".join(caps.supported_languages)
    route_suffix = ""
    if caps.tier == "xhigh":
        if caps.supports_native_emotion:
            route_suffix = "；支持原生 8 维情绪向量与连续强度（分段输出，不支持原生笑声/吸气）"
        else:
            route_suffix = "；当前超高档未就绪，按回退引擎能力处理"
    lines = [
        f"当前语音档位：{caps.label_zh}（支持语言：{langs}{route_suffix}）。",
    ]
    if caps.supports_inline_emotion_tag:
        bucket_zh = _intensity_bucket_text(caps, zh=True)
        para_note = (
            "；<笑/>/<轻笑/>/<吸气/> 仅在原生高档模型就绪时交由引擎原生表达"
            "（回退时仅保留表情，不拼人工白噪声），<微笑/>/<害羞/> 仅驱动表情"
            if caps.supports_native_paralinguistic
            else (
                "；当前引擎不支持原生笑声/吸气（不拼人工白噪声）："
                "<轻笑/> 仅表情，<吸气/> 丢弃，"
                "<微笑/>/<害羞/> 仅驱动表情"
            )
        )
        lines.append(
            "语音富文本支持音量/速度/音调/情绪/强度/语气/重音/拖音及停顿/表情/动作标签"
            f"{para_note}，"
            f"可使用 <情绪=开心:0.8> 或 <情绪=开心|强度=0.8> 控制原生情绪强度"
            f"（{bucket_zh}），"
            "也可传递 emotion 和 emotion_intensity（0.0-1.0，默认 0.7）参数驱动原生情感合成；"
            "<停顿=.../> 插入数字静音。"
        )
    else:
        lines.append(
            "当前语音路由不支持原生情感合成、原生情绪强度控制或原生笑声/吸气音效（不拼人工白噪声）："
            "纯文本 emotion / emotion_intensity 参数会被忽略；"
            "内联 <情绪=...> 仅退化为固定程序韵律（不按强度缩放）与仅表情提示；"
            "<轻笑/> 仅表情，<吸气/> 丢弃，"
            "<微笑/>/<害羞/> 仅驱动表情，<停顿=.../> 插入静音。"
            "请优先用文字措辞、句内 <表情=.../>、<动作=.../> 与音量/速度/音调/停顿等韵律"
            "标签表达情绪（需要持续保持时再用 vts_set_emotion）。"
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
        bucket_en = _intensity_bucket_text(caps, zh=False)
        params.append(
            "emotion (optional string: neutral, happy, excited, friendly, gentle, calm, serious, "
            "emphasis, surprised, questioning, thinking, sad, angry, shy, playful, fearful, "
            "disgusted, crying, proud, tired, embarrassed, tsundere, sarcastic, or ZH aliases)"
        )
        params.append(
            "emotion_intensity (optional number 0.0-1.0, default 0.7 — controls native "
            f"emotion expressiveness: {bucket_en})"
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
    if caps.tier == "xhigh" and caps.supports_native_emotion:
        emotion_note = (
            f" Active tier '{caps.tier}' ({langs}) uses IndexTTS 2.5 Q8_0 (segment-level output) "
            "with native 8-dim emotion_vector + emotion_alpha; does NOT support native laughter "
            "or breath audio (<轻笑/> expression cue only, <吸气/> dropped)."
        )
    elif not caps.supports_native_emotion:
        emotion_note = (
            f" Active tier '{caps.tier}' ({langs}) focuses on clear prosody, pitch, "
            "speed, and stage cues (no native emotion/intensity, laughter, or breath audio)."
        )
    event_tags = "<停顿=0.5/> (digital silence) <表情=开心/> <动作=歪头/> <微笑/> <害羞/>"
    if caps.supports_native_paralinguistic:
        event_tags += " <笑/> <轻笑/> <吸气/> (native only; no artificial noise on fallback)"
    else:
        event_tags += (
            " (<轻笑/> falls back to expression cue only; <吸气/> dropped with no audio/cue)"
        )
    return (
        "Purpose: Synthesize and queue/play speech audio for the avatar (OBS subtitles are "
        "automatically stripped of inline tags). Call once per spoken reply and do not repeat "
        f"the same text in your final assistant message. Supported languages: {langs}."
        f"{emotion_note}\n"
        f"Inline rich-text tags (optional, compact): <{tags_spec}>文本</>, plus inline "
        f"{event_tags}.\n"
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
    "resolve_effective_tts_capabilities",
]
