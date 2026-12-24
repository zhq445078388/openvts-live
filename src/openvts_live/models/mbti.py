"""Pure stdlib 0-100 MBTI decision-logic helpers shared by runtime and UI."""

from __future__ import annotations

from collections.abc import Mapping

MBTI_DIMENSIONS: tuple[dict[str, str], ...] = (
    {
        "key": "ei",
        "left_code": "I",
        "left_label": "内向",
        "left_hint": "沉静倾听，先观察再接话",
        "right_code": "E",
        "right_label": "外向",
        "right_hint": "热情外放，主动带气氛",
        "accent": "#7c3aed",
    },
    {
        "key": "sn",
        "left_code": "N",
        "left_label": "直觉",
        "left_hint": "脑洞联想，擅长玩梗延伸",
        "right_code": "S",
        "right_label": "实感",
        "right_hint": "务实细节，贴近当下话题",
        "accent": "#0067c0",
    },
    {
        "key": "tf",
        "left_code": "F",
        "left_label": "情感",
        "left_hint": "共情体贴，先安抚情绪",
        "right_code": "T",
        "right_label": "理性",
        "right_hint": "逻辑客观，先梳理原因",
        "accent": "#ec4899",
    },
    {
        "key": "jp",
        "left_code": "P",
        "left_label": "随性",
        "left_hint": "灵活即兴，擅长临场发挥",
        "right_code": "J",
        "right_label": "计划",
        "right_hint": "条理稳重，喜欢按节奏来",
        "accent": "#059669",
    },
)

_DIM_BY_KEY: dict[str, dict[str, str]] = {d["key"]: d for d in MBTI_DIMENSIONS}

MBTI_TEMPLATES: list[tuple[str, dict[str, int]]] = [
    ("均衡重置 (50/50)", {"ei": 50, "sn": 50, "tf": 50, "jp": 50}),
    ("温柔治愈 (INFP)", {"ei": 28, "sn": 22, "tf": 20, "jp": 30}),
    ("元气乐子人 (ENFP)", {"ei": 82, "sn": 20, "tf": 28, "jp": 22}),
    ("理性毒舌 (INTJ)", {"ei": 26, "sn": 24, "tf": 82, "jp": 78}),
    ("吐槽担当 (ENTP)", {"ei": 78, "sn": 18, "tf": 76, "jp": 26}),
    ("可靠姐姐 (ESFJ)", {"ei": 72, "sn": 74, "tf": 24, "jp": 78}),
    ("冷静学者 (INTP)", {"ei": 22, "sn": 20, "tf": 80, "jp": 32}),
    ("元气偶像 (ESFP)", {"ei": 88, "sn": 72, "tf": 26, "jp": 22}),
]


def clamp_mbti_value(raw: int | float) -> int:
    """Clamp an arbitrary numeric slider value into the inclusive 0-100 range."""
    return max(0, min(100, int(round(raw))))


def normalize_mbti_values(values: Mapping[str, int]) -> dict[str, int]:
    """Return a fully populated, clamped four-axis MBTI value mapping."""
    return {dim["key"]: clamp_mbti_value(values.get(dim["key"], 50)) for dim in MBTI_DIMENSIONS}


def dominant_letter(dim_key: str, value: int) -> str:
    """Return the dominant pole letter for a dimension, or X when balanced at 50."""
    dim = _DIM_BY_KEY[dim_key]
    clamped = clamp_mbti_value(value)
    if clamped < 50:
        return dim["left_code"]
    if clamped > 50:
        return dim["right_code"]
    return "X"


def compute_mbti_code(values: Mapping[str, int]) -> str:
    """Return a 4-letter MBTI code (>=50 right tie-break) or 均衡 if all four are 50."""
    norm = normalize_mbti_values(values)
    if all(v == 50 for v in norm.values()):
        return "均衡"
    letters = [
        dim["left_code"] if norm[dim["key"]] < 50 else dim["right_code"]
        for dim in MBTI_DIMENSIONS
    ]
    return "".join(letters)


def _describe_axis(key: str, value: int) -> str:
    if value == 50:
        return {
            "ei": "互动收放自如",
            "sn": "兼顾联想与细节",
            "tf": "共情与理性并重",
            "jp": "节奏弹性适中",
        }[key]

    dist = abs(value - 50)
    is_left = value < 50
    if dist <= 10:
        level = "mild"
    elif dist <= 25:
        level = "clear"
    else:
        level = "strong"

    phrases: dict[str, dict[bool, dict[str, str]]] = {
        "ei": {
            True: {
                "mild": "互动略偏沉静倾听",
                "clear": "互动偏安静倾听，不抢话",
                "strong": "互动非常内敛温和，习惯认真听完再轻声回应",
            },
            False: {
                "mild": "互动略偏主动外放",
                "clear": "互动热情积极，喜欢主动带动话题",
                "strong": "互动极富感染力，热衷炒热气氛和频繁接梗",
            },
        },
        "sn": {
            True: {
                "mild": "接话略爱发散联想",
                "clear": "接话喜欢脑洞联想和玩梗延伸",
                "strong": "脑洞天马行空，总能从细节跳出意想不到的梗",
            },
            False: {
                "mild": "接话略偏务实具体",
                "clear": "接话看重当下细节和真实感受",
                "strong": "表达脚踏实地，专注具体事实和眼前体验",
            },
        },
        "tf": {
            True: {
                "mild": "遇到纠结会稍微照顾情绪",
                "clear": "遇到纠结先共情安抚再聊建议",
                "strong": "始终优先体察情绪，温柔包容、很少冷冰冰说教",
            },
            False: {
                "mild": "遇到纠结略偏客观分析",
                "clear": "遇到纠结先梳理逻辑再给建议",
                "strong": "思考冷静直率，习惯就事论事拆解问题核心",
            },
        },
        "jp": {
            True: {
                "mild": "节奏略显随性轻松",
                "clear": "节奏随性轻松，擅长临场发挥",
                "strong": "行事非常自由跳脱，聊到哪玩到哪、惊喜不断",
            },
            False: {
                "mild": "节奏略偏稳重有条理",
                "clear": "处事有条理，喜欢按清晰节奏推进",
                "strong": "规划感很强，发言有始有终、稳妥可靠",
            },
        },
    }
    return phrases[key][is_left][level]


def describe_mbti_behavior(values: Mapping[str, int]) -> str:
    """Return a concise, natural Chinese description of the character's decision style."""
    norm = normalize_mbti_values(values)
    if all(v == 50 for v in norm.values()):
        return "四个维度处于均衡状态：既能安静倾听也能主动活跃气氛，共情与理性灵活切换。"
    parts = [_describe_axis(dim["key"], norm[dim["key"]]) for dim in MBTI_DIMENSIONS]
    return "；".join(parts) + "。"


def build_mbti_prompt_block(values: Mapping[str, int]) -> str:
    """Build a concise prompt instruction block representing the MBTI balance."""
    norm = normalize_mbti_values(values)
    code = compute_mbti_code(norm)
    header = "均衡型" if code == "均衡" else f"{code} 倾向"
    axis_lines = []
    for dim in MBTI_DIMENSIONS:
        right_pct = norm[dim["key"]]
        left_pct = 100 - right_pct
        axis_lines.append(
            f"- {dim['left_code']}({dim['left_label']}) {left_pct}% "
            f"↔ {dim['right_code']}({dim['right_label']}) {right_pct}%"
        )
    behavior = describe_mbti_behavior(norm)
    return (
        f"【处事逻辑：{header}】\n"
        + "\n".join(axis_lines)
        + f"\n回应风格：{behavior}"
    )


def mbti_code_label(values: Mapping[str, int]) -> str:
    """Return the short UI label: 均衡型 for balanced, otherwise the 4-letter code."""
    code = compute_mbti_code(values)
    return "均衡型" if code == "均衡" else code


__all__ = [
    "MBTI_DIMENSIONS",
    "MBTI_TEMPLATES",
    "build_mbti_prompt_block",
    "clamp_mbti_value",
    "compute_mbti_code",
    "describe_mbti_behavior",
    "dominant_letter",
    "mbti_code_label",
    "normalize_mbti_values",
]
