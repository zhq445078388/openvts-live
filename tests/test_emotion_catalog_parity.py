"""Cross-layer parity tests for the unified 23-emotion catalog & native whisper/breathy style."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from openvts_live.mcp_server.tool_docs import TOOL_SPECS
from openvts_live.tts.capabilities import (
    build_tts_speak_tool_description,
    get_tts_capabilities,
)
from openvts_live.tts.cosyvoice_engine import ENGINE_NAME_COSYVOICE2
from openvts_live.tts.cosyvoice_prosody import (
    EMOTION_ALIASES as COSY_ALIASES,
)
from openvts_live.tts.cosyvoice_prosody import (
    EMOTION_TEMPLATES as COSY_TEMPLATES_ZH,
)
from openvts_live.tts.cosyvoice_prosody import (
    EMOTION_TEMPLATES_EN as COSY_TEMPLATES_EN,
)
from openvts_live.tts.cosyvoice_prosody import (
    PROMPT_END_MARKER,
    build_cosyvoice_instruction,
    normalize_cosyvoice_emotion,
)
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.qwen_tts_engine import (
    _EMOTION_ALIAS_MAP as QWEN_ALIASES,
)
from openvts_live.tts.qwen_tts_engine import (
    _EMOTION_INSTRUCT_EN as QWEN_TEMPLATES_EN,
)
from openvts_live.tts.qwen_tts_engine import (
    _EMOTION_INSTRUCT_JP as QWEN_TEMPLATES_JP,
)
from openvts_live.tts.qwen_tts_engine import (
    _EMOTION_INSTRUCT_ZH as QWEN_TEMPLATES_ZH,
)
from openvts_live.tts.qwen_tts_engine import (
    ENGINE_NAME_QWEN3_TTS,
    build_qwen_emotion_instruct,
)
from openvts_live.tts.rich_text import (
    _EMOTION_ALIASES as RT_ALIASES,
)
from openvts_live.tts.rich_text import (
    _EMOTION_PROSODY as RT_PROSODY,
)
from openvts_live.tts.rich_text import (
    parse_rich_text,
    synthesize_rich_text_async,
)
from openvts_live.web.debug_server import render_debug_console_html

CANONICAL_23: tuple[str, ...] = (
    "neutral",
    "happy",
    "excited",
    "friendly",
    "gentle",
    "calm",
    "serious",
    "emphasis",
    "surprised",
    "questioning",
    "thinking",
    "sad",
    "angry",
    "shy",
    "playful",
    "fearful",
    "disgusted",
    "crying",
    "proud",
    "tired",
    "embarrassed",
    "tsundere",
    "sarcastic",
)

NON_NEUTRAL_22: tuple[str, ...] = tuple(e for e in CANONICAL_23 if e != "neutral")

SHARED_ZH_EN_ALIASES: list[tuple[str, str]] = [
    ("neutral", "neutral"),
    ("normal", "neutral"),
    ("none", "neutral"),
    ("中性", "neutral"),
    ("正常", "neutral"),
    ("无", "neutral"),
    ("happy", "happy"),
    ("smile", "happy"),
    ("开心", "happy"),
    ("快乐", "happy"),
    ("高兴", "happy"),
    ("愉快", "happy"),
    ("微笑", "happy"),
    ("excited", "excited"),
    ("兴奋", "excited"),
    ("激动", "excited"),
    ("活泼", "excited"),
    ("元气", "excited"),
    ("friendly", "friendly"),
    ("友好", "friendly"),
    ("亲切", "friendly"),
    ("热情", "friendly"),
    ("gentle", "gentle"),
    ("温柔", "gentle"),
    ("柔和", "gentle"),
    ("轻柔", "gentle"),
    ("体贴", "gentle"),
    ("calm", "calm"),
    ("冷静", "calm"),
    ("沉稳", "calm"),
    ("平静", "calm"),
    ("从容", "calm"),
    ("平和", "calm"),
    ("serious", "serious"),
    ("严肃", "serious"),
    ("庄重", "serious"),
    ("郑重", "serious"),
    ("emphasis", "emphasis"),
    ("强调", "emphasis"),
    ("认真", "emphasis"),
    ("surprised", "surprised"),
    ("惊讶", "surprised"),
    ("吃惊", "surprised"),
    ("震惊", "surprised"),
    ("questioning", "questioning"),
    ("curious", "questioning"),
    ("疑问", "questioning"),
    ("好奇", "questioning"),
    ("疑惑", "questioning"),
    ("thinking", "thinking"),
    ("思考", "thinking"),
    ("sad", "sad"),
    ("委屈", "sad"),
    ("难过", "sad"),
    ("伤心", "sad"),
    ("失落", "sad"),
    ("沮丧", "sad"),
    ("angry", "angry"),
    ("生气", "angry"),
    ("愤怒", "angry"),
    ("不满", "angry"),
    ("恼火", "angry"),
    ("shy", "shy"),
    ("害羞", "shy"),
    ("羞涩", "shy"),
    ("不好意思", "shy"),
    ("腼腆", "shy"),
    ("playful", "playful"),
    ("撒娇", "playful"),
    ("调皮", "playful"),
    ("俏皮", "playful"),
    ("fearful", "fearful"),
    ("scared", "fearful"),
    ("afraid", "fearful"),
    ("nervous", "fearful"),
    ("害怕", "fearful"),
    ("恐惧", "fearful"),
    ("紧张", "fearful"),
    ("慌张", "fearful"),
    ("disgusted", "disgusted"),
    ("speechless", "disgusted"),
    ("嫌弃", "disgusted"),
    ("厌恶", "disgusted"),
    ("鄙视", "disgusted"),
    ("无语", "disgusted"),
    ("crying", "crying"),
    ("tearful", "crying"),
    ("sobbing", "crying"),
    ("哭腔", "crying"),
    ("哽咽", "crying"),
    ("啜泣", "crying"),
    ("委屈哭", "crying"),
    ("proud", "proud"),
    ("smug", "proud"),
    ("confident", "proud"),
    ("得意", "proud"),
    ("骄傲", "proud"),
    ("炫耀", "proud"),
    ("臭屁", "proud"),
    ("tired", "tired"),
    ("sleepy", "tired"),
    ("lazy", "tired"),
    ("exhausted", "tired"),
    ("疲惫", "tired"),
    ("困倦", "tired"),
    ("慵懒", "tired"),
    ("有气无力", "tired"),
    ("累", "tired"),
    ("embarrassed", "embarrassed"),
    ("awkward", "embarrassed"),
    ("尴尬", "embarrassed"),
    ("窘迫", "embarrassed"),
    ("社死", "embarrassed"),
    ("tsundere", "tsundere"),
    ("pouty", "tsundere"),
    ("傲娇", "tsundere"),
    ("闹别扭", "tsundere"),
    ("赌气", "tsundere"),
    ("嘴硬", "tsundere"),
    ("sarcastic", "sarcastic"),
    ("teasing", "sarcastic"),
    ("嘲讽", "sarcastic"),
    ("阴阳怪气", "sarcastic"),
    ("吐槽", "sarcastic"),
    ("调侃", "sarcastic"),
]


def test_all_23_canonical_emotions_exist_across_all_layers() -> None:
    expected = set(CANONICAL_23)
    expected_non_neutral = set(NON_NEUTRAL_22)

    assert set(COSY_TEMPLATES_ZH) == expected
    assert set(COSY_TEMPLATES_EN) == expected
    assert set(RT_PROSODY) == expected

    assert set(QWEN_TEMPLATES_ZH) == expected_non_neutral
    assert set(QWEN_TEMPLATES_EN) == expected_non_neutral
    assert set(QWEN_TEMPLATES_JP) == expected_non_neutral

    for emo in NON_NEUTRAL_22:
        zh_cosy = build_cosyvoice_instruction(emo, language="ZH")
        en_cosy = build_cosyvoice_instruction(emo, language="EN")
        assert zh_cosy is not None and zh_cosy.endswith(PROMPT_END_MARKER)
        assert en_cosy is not None and en_cosy.endswith(PROMPT_END_MARKER)
        assert COSY_TEMPLATES_ZH[emo] in zh_cosy
        assert COSY_TEMPLATES_EN[emo] in en_cosy
        zh_body = zh_cosy[: -len(PROMPT_END_MARKER)]
        en_body = en_cosy[: -len(PROMPT_END_MARKER)]
        assert zh_body.startswith("请用") and zh_body.endswith("的语气说话。")
        assert zh_body.count("。") == 1 and " " not in zh_body
        assert en_body.startswith("Please speak in ") and en_body.endswith(" tone.")
        assert en_body.count(".") == 1
        assert "不要" not in zh_body and "without " not in en_body.lower()

        zh_qwen = build_qwen_emotion_instruct(emo, language="ZH")
        en_qwen = build_qwen_emotion_instruct(emo, language="EN")
        jp_qwen = build_qwen_emotion_instruct(emo, language="JP")
        assert zh_qwen and QWEN_TEMPLATES_ZH[emo] in zh_qwen
        assert en_qwen and QWEN_TEMPLATES_EN[emo] in en_qwen
        assert jp_qwen and QWEN_TEMPLATES_JP[emo] in jp_qwen


@pytest.mark.parametrize(("alias", "expected"), SHARED_ZH_EN_ALIASES)
def test_zh_en_alias_parity_across_rich_text_cosyvoice_and_qwen(
    alias: str, expected: str
) -> None:
    assert RT_ALIASES.get(alias.lower()) == expected
    assert COSY_ALIASES.get(alias.lower()) == expected
    assert normalize_cosyvoice_emotion(alias) == expected
    assert QWEN_ALIASES.get(alias.lower()) == expected


def test_dedicated_emotions_and_calm_unification() -> None:
    for layer_name, table in (
        ("rich_text", RT_ALIASES),
        ("cosyvoice", COSY_ALIASES),
        ("qwen", QWEN_ALIASES),
    ):
        assert table["平静"] == "calm", layer_name
        assert table["excited"] == "excited", layer_name
        assert table["emphasis"] == "emphasis", layer_name
        assert table["thinking"] == "thinking", layer_name

    assert build_cosyvoice_instruction("excited") != build_cosyvoice_instruction("happy")
    assert build_cosyvoice_instruction("emphasis") != build_cosyvoice_instruction("serious")
    assert build_cosyvoice_instruction("thinking") != build_cosyvoice_instruction("questioning")


def test_native_whisper_and_breathy_instruct_generation() -> None:
    # CosyVoice2: neutral/None + whisper/breathy MUST yield non-empty instruct2 prompts.
    for style, zh_kw, en_kw in (
        ("whisper", "耳语", "whisper"),
        ("悄悄话", "耳语", "whisper"),
        ("耳语", "耳语", "whisper"),
        ("breathy", "气声", "breathy"),
        ("气声", "气声", "breathy"),
        ("轻喘", "气声", "breathy"),
    ):
        zh = build_cosyvoice_instruction(emotion=None, speaking_style=style, language="ZH")
        en = build_cosyvoice_instruction(emotion="neutral", speaking_style=style, language="EN")
        assert zh is not None and zh_kw in zh and zh.endswith(PROMPT_END_MARKER)
        assert en is not None and en_kw in en and en.endswith(PROMPT_END_MARKER)

    # Qwen3-TTS: neutral/None + whisper/breathy MUST yield non-empty instruct strings (ZH/EN/JP).
    for style, zh_kw, en_kw, jp_kw in (
        ("whisper", "耳语", "whisper", "ウィスパー"),
        ("悄悄话", "耳语", "whisper", "ウィスパー"),
        ("breathy", "气声", "breathy", "エアリー"),
        ("气声", "气声", "breathy", "エアリー"),
    ):
        zh_q = build_qwen_emotion_instruct(None, language="ZH", speaking_style=style)
        en_q = build_qwen_emotion_instruct("neutral", language="EN", speaking_style=style)
        jp_q = build_qwen_emotion_instruct("neutral", language="JP", speaking_style=style)
        assert zh_kw in zh_q
        assert en_kw in en_q
        assert jp_kw in jp_q

    # Combining emotion + whisper keeps both cues.
    combo_cosy = build_cosyvoice_instruction("shy", speaking_style="whisper", language="ZH")
    assert combo_cosy is not None and "害羞" in combo_cosy and "耳语" in combo_cosy
    combo_qwen = build_qwen_emotion_instruct("shy", speaking_style="whisper", language="ZH")
    assert "害羞" in combo_qwen and "耳语" in combo_qwen


def test_rich_text_passes_whisper_breathy_natively_and_skips_dsp_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_synth_calls: list[dict[str, Any]] = []
    dsp_styles_called: list[str] = []

    import openvts_live.tts.rich_text as rt_mod

    orig_apply_style = rt_mod.apply_extended_speech_style

    def _spy_apply_style(samples: np.ndarray, sample_rate: int, style: str = "normal"):
        dsp_styles_called.append(style)
        return orig_apply_style(samples, sample_rate, style)

    monkeypatch.setattr(rt_mod, "apply_extended_speech_style", _spy_apply_style)

    class _NativeStyleSynth:
        async def synthesize_async(
            self,
            text: str,
            *,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
            emotion: str | None = None,
            emotion_intensity: float | None = None,
            speaking_style: str | None = None,
            **_kw: Any,
        ) -> SynthesizedAudio:
            captured_synth_calls.append(
                {
                    "text": text,
                    "emotion": emotion,
                    "speaking_style": speaking_style,
                }
            )
            return SynthesizedAudio(
                samples=np.sin(np.linspace(0, 40 * np.pi, 2400)).astype(np.float32) * 0.2,
                sample_rate=24000,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE2,
            )

    text = "<语气=悄悄话>秘密</><语气=气声>轻轻</><语气=吐舌>吐舌头</>"
    asyncio.run(synthesize_rich_text_async(_NativeStyleSynth(), text))

    assert captured_synth_calls[0]["speaking_style"] == "whisper"
    assert captured_synth_calls[1]["speaking_style"] == "breathy"
    # tongue_out stays on DSP and is NOT passed as native speaking_style.
    assert captured_synth_calls[2]["speaking_style"] is None
    assert dsp_styles_called == ["tongue_out"]


def test_rich_text_falls_back_to_dsp_whisper_for_legacy_synth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsp_styles_called: list[str] = []

    import openvts_live.tts.rich_text as rt_mod

    orig_apply_style = rt_mod.apply_extended_speech_style

    def _spy_apply_style(samples: np.ndarray, sample_rate: int, style: str = "normal"):
        dsp_styles_called.append(style)
        return orig_apply_style(samples, sample_rate, style)

    monkeypatch.setattr(rt_mod, "apply_extended_speech_style", _spy_apply_style)

    class _LegacySynth:
        async def synthesize_async(
            self,
            text: str,
            *,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            speed: float = 1.0,
            pitch_shift: float = 0.0,
        ) -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.sin(np.linspace(0, 40 * np.pi, 2400)).astype(np.float32) * 0.2,
                sample_rate=24000,
                duration_sec=0.1,
                text=text,
                engine_name=ENGINE_NAME_QWEN3_TTS,
            )

    asyncio.run(
        synthesize_rich_text_async(_LegacySynth(), "<语气=悄悄话>悄悄</><语气=气声>轻轻</>")
    )
    assert dsp_styles_called == ["whisper", "breathy"]


def test_docs_capabilities_and_debug_ui_list_all_23_emotions() -> None:
    high_desc = build_tts_speak_tool_description(get_tts_capabilities("high"))
    xhigh_desc = build_tts_speak_tool_description(get_tts_capabilities("xhigh"))
    mcp_desc = TOOL_SPECS["tts_speak"]["description"]
    mcp_emo_param = TOOL_SPECS["tts_speak"]["parameters"]["emotion"]["description"]
    debug_html = render_debug_console_html()

    for emo in CANONICAL_23:
        assert emo in high_desc, f"{emo} missing in high capabilities desc"
        assert emo in xhigh_desc, f"{emo} missing in xhigh capabilities desc"
        assert emo in mcp_desc, f"{emo} missing in MCP tts_speak description"
        assert emo in mcp_emo_param, f"{emo} missing in MCP tts_speak emotion param"
        assert f'value="{emo}"' in debug_html, f"{emo} missing in debug_server dropdown"


def test_new_emotions_emit_vts_cues_in_rich_text() -> None:
    segs = parse_rich_text("<情绪=哭腔>呜呜</><情绪=傲娇>哼才不是</>")
    cues = [s for s in segs if s.kind == "cue"]
    assert len(cues) == 2
    assert cues[0].cue_name == "sad"
    assert cues[0].cue_intensity == pytest.approx(0.90)
    assert cues[1].cue_name == "shy"
