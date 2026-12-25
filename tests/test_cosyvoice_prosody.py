"""Offline unit tests for CosyVoice2-0.5B prosody, emotion, intensity, and instruction builder."""

from __future__ import annotations

import logging

import pytest

from openvts_live.tts.cosyvoice_prosody import (
    EMOTION_TEMPLATES,
    PROMPT_END_MARKER,
    build_cosyvoice_instruction,
    clamp_cosyvoice_speed,
    clamp_emotion_intensity,
    intensity_hint,
    normalize_cosyvoice_emotion,
)


@pytest.mark.parametrize(
    "emotion",
    [
        "friendly",
        "calm",
        "gentle",
        "happy",
        "excited",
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
    ],
)
def test_all_canonical_emotions_produce_instruct_prompt(emotion: str) -> None:
    prompt = build_cosyvoice_instruction(emotion=emotion, intensity=0.7)
    assert prompt is not None
    assert prompt.endswith(PROMPT_END_MARKER)
    base = EMOTION_TEMPLATES[emotion]
    assert base is not None and base in prompt
    # Single-sentence imperative framing, zero leaky negative tails or ASCII spaces.
    body = prompt[: -len(PROMPT_END_MARKER)]
    assert body.startswith("请用") and body.endswith("的语气说话。")
    assert body.count("。") == 1
    assert " " not in body
    for forbidden in ("不要夸张", "不要表演化", "情绪表达明显一些", "语气轻微", "保持自然"):
        assert forbidden not in body


def test_neutral_and_empty_return_none() -> None:
    assert build_cosyvoice_instruction() is None
    assert build_cosyvoice_instruction(emotion=None) is None
    assert build_cosyvoice_instruction(emotion="") is None
    assert build_cosyvoice_instruction(emotion="neutral") is None
    assert build_cosyvoice_instruction(emotion="中性") is None
    assert build_cosyvoice_instruction(emotion="normal") is None
    assert build_cosyvoice_instruction(emotion="none") is None
    assert build_cosyvoice_instruction(emotion="neutral", speed=1.3) is None


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("开心", "happy"),
        ("快乐", "happy"),
        ("smile", "happy"),
        ("excited", "excited"),
        ("温柔", "gentle"),
        ("柔和", "gentle"),
        ("友好", "friendly"),
        ("亲切", "friendly"),
        ("平静", "calm"),
        ("冷静", "calm"),
        ("严肃", "serious"),
        ("认真", "emphasis"),
        ("强调", "emphasis"),
        ("思考", "thinking"),
        ("惊讶", "surprised"),
        ("吃惊", "surprised"),
        ("疑问", "questioning"),
        ("好奇", "questioning"),
        ("委屈", "sad"),
        ("伤心", "sad"),
        ("难过", "sad"),
        ("生气", "angry"),
        ("愤怒", "angry"),
        ("害羞", "shy"),
        ("撒娇", "playful"),
        ("中性", "neutral"),
        ("normal", "neutral"),
    ],
)
def test_zh_en_aliases(alias: str, expected: str) -> None:
    assert normalize_cosyvoice_emotion(alias) == expected


def test_intensity_bucketing_and_clamping() -> None:
    assert clamp_emotion_intensity(-0.5) == 0.0
    assert clamp_emotion_intensity(1.8) == 1.0
    assert clamp_emotion_intensity(None) == pytest.approx(0.7)
    assert clamp_emotion_intensity(float("nan")) == pytest.approx(0.7)
    assert clamp_emotion_intensity(float("inf")) == pytest.approx(0.7)

    mild = intensity_hint(0.2)
    moderate = intensity_hint(0.55)
    expressive = intensity_hint(0.9)
    assert mild != moderate
    assert moderate != expressive
    assert mild == "略微"
    assert moderate == "自然"
    assert expressive == "十分"

    p_low = build_cosyvoice_instruction("happy", intensity=0.1)
    p_mid = build_cosyvoice_instruction("happy", intensity=0.55)
    p_hi = build_cosyvoice_instruction("happy", intensity=0.95)
    assert p_low is not None and p_mid is not None and p_hi is not None
    assert len({p_low, p_mid, p_hi}) == 3
    assert "略微" in p_low and "淡淡笑意" in p_low
    assert "十分开心" in p_hi and "喜悦" in p_hi
    for p in (p_low, p_mid, p_hi):
        body = p[: -len(PROMPT_END_MARKER)]
        assert body.count("。") == 1
        assert " " not in body
        assert "不要" not in body


def test_speed_clamping_and_hints() -> None:
    assert clamp_cosyvoice_speed(0.1) == 0.5
    assert clamp_cosyvoice_speed(3.5) == 2.0
    assert clamp_cosyvoice_speed(float("nan")) == 1.0
    assert clamp_cosyvoice_speed(None) == 1.0

    fast = build_cosyvoice_instruction("happy", speed=1.25)
    slow = build_cosyvoice_instruction("gentle", speed=0.8)
    mid = build_cosyvoice_instruction("calm", speed=1.0)
    assert fast is not None and "稍快" in fast
    assert slow is not None and "稍慢" in slow
    assert mid is not None and "稍快" not in mid and "稍慢" not in mid


def test_emphasis_speaking_style_and_custom_instruction() -> None:
    p_emp = build_cosyvoice_instruction(emphasis=["今天", "特别", "好"])
    assert p_emp is not None
    assert "今天、特别、好" in p_emp
    assert " " not in p_emp
    assert p_emp.count("。") == 1
    assert p_emp.endswith(PROMPT_END_MARKER)

    p_style = build_cosyvoice_instruction(speaking_style="广播新闻")
    assert p_style is not None
    assert "表达风格：广播新闻。" in p_style
    assert " " not in p_style
    assert p_style.count("。") == 1
    assert p_style.endswith(PROMPT_END_MARKER)

    p_raw = build_cosyvoice_instruction(instruction="用轻轻耳语的方式朗读")
    assert p_raw == f"用轻轻耳语的方式朗读{PROMPT_END_MARKER}"

    p_raw_marked = build_cosyvoice_instruction(instruction=f"用沉稳语气说{PROMPT_END_MARKER}")
    assert p_raw_marked == f"用沉稳语气说{PROMPT_END_MARKER}"
    assert p_raw_marked.count(PROMPT_END_MARKER) == 1


def test_unknown_emotion_graceful_fallback_and_strict_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        res = build_cosyvoice_instruction(emotion="totally_unknown_mood")
    assert res is None
    assert any("totally_unknown_mood" in r.message for r in caplog.records)

    with pytest.raises(ValueError, match="不支持的情绪"):
        build_cosyvoice_instruction(emotion="totally_unknown_mood", strict=True)


def test_en_mild_happy_no_duplicate_modifier() -> None:
    prompt = build_cosyvoice_instruction("happy", intensity=0.2, language="EN")
    assert prompt == f"Please speak in a slightly cheerful, warmly smiling tone.{PROMPT_END_MARKER}"
    assert "slightly lightly" not in prompt
