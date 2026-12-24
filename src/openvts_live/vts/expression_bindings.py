"""Sniffing, merging, allowlist matching, and prompt formatting for preset VTS expressions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openvts_live.models.assets import (
    PresetExpressionBinding,
    PresetExpressionPersistence,
)
from openvts_live.models.vts import VTSExpressionInfo, VTSHotkeyInfo

_ONESHOT_TYPE_KEYWORDS: tuple[str, ...] = ("animation", "play", "move", "oneshot")


@dataclass(frozen=True, slots=True)
class CommonExpressionPreset:
    """Built-in auto-match rule for a common Live2D/VTuber expression or accessory."""

    aliases: tuple[str, ...]
    description: str
    default_persistence: PresetExpressionPersistence | None = None


# Curated common Live2D/VTuber expressions & accessories.
# Auto-matches ONLY real sniffed VTS entries (never injects fake files).
COMMON_VTS_EXPRESSION_PRESETS: tuple[CommonExpressionPreset, ...] = (
    CommonExpressionPreset(
        aliases=("高光消失", "去高光", "无高光", "no_highlight", "highlight_off", "nohighlight"),
        description="受到打击、黑化、发呆或装冷漠时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("眩晕", "圈圈眼", "蚊香眼", "晕头转向", "dizzy", "spiral", "晕"),
        description="被绕晕、犯迷糊、信息过载或被吐槽到懵掉时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("星星眼", "闪亮眼", "亮晶晶", "star_eye", "stareye", "star"),
        description="特别期待、兴奋、崇拜或发现惊喜时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("爱心眼", "心心眼", "桃心眼", "桃心", "heart_eye", "hearteye", "love"),
        description="非常喜欢、心动、表白或看到可爱事物时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("比心", "爱心手", "heart_hand", "hearthand"),
        description="感谢观众、撒糖互动或道别比心时触发",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("脸红", "害羞", "红晕", "羞涩", "blush", "shy"),
        description="被夸奖、害羞、尴尬或不好意思时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=(
            "黑脸",
            "阴沉",
            "额头黑线",
            "黑线",
            "阴影",
            "gloomy",
            "gloomy_face",
            "face_shadow",
            "shadow_face",
            "dark_face",
            "black_face",
        ),
        description="无语、气氛变冷、腹黑或受到打击时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("黑化", "病娇", "瞳孔缩小", "yandere"),
        description="开玩笑威胁、黑化整活或突然认真盯人时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("死鱼眼", "翻白眼", "白眼", "无语", "呆滞", "dead_eye", "speechless", "blank"),
        description="冷淡吐槽、无语、看透一切或摆烂时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("流泪", "泪目", "眼泪", "哭哭", "大哭", "tear", "crying", "cry", "哭"),
        description="感动、委屈、难过或笑出眼泪时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("委屈", "可怜", "瘪嘴", "呜呜", "pitiful", "aggrieved"),
        description="求安慰、撒娇卖惨或受了小委屈时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("流汗", "冒汗", "汗颜", "冷汗", "sweat", "汗"),
        description="紧张、尴尬、心虚或接不住梗时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("青筋", "生气", "发火", "暴怒", "angry", "anger", "怒"),
        description="假装生气、炸毛吐槽或被弹幕气到时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("问号", "疑惑", "困惑", "黑人问号", "question", "confused"),
        description="听不懂、好奇反问或表示一脸疑惑时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("感叹号", "惊叹", "震惊", "exclamation", "shocked", "shock"),
        description="突然想到好点子、被吓到或强烈震惊时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("惊讶", "吃惊", "吓一跳", "surprise", "surprised", "吓"),
        description="遇到意外、听到大消息或吓一跳时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("瞌睡", "睡觉", "打哈欠", "呼呼", "困倦", "sleepy", "sleep", "yawn", "困"),
        description="犯困、深夜陪聊、打哈欠或准备下播时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("吐舌", "略略略", "舌头", "tongue_out", "tongue"),
        description="调皮整活、做鬼脸或得意卖萌时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("鼓嘴", "鼓腮", "气鼓鼓", "嘟嘴", "cheek_puff", "pouting", "pout"),
        description="撒娇赌气、装可爱或不服气时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("眨眼", "winking", "wink", "抛媚眼"),
        description="俏皮打招呼、互动撩人或暗示心领神会时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("眯眼笑", "开心笑", "微笑", "开心", "smile", "happy", "笑"),
        description="开心、友好回应、感谢或气氛轻松愉快时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("思考", "歪头想", "沉思", "think", "thinking"),
        description="认真思考问题、回忆或组织语言时触发",
        default_persistence="persistent",
    ),
    CommonExpressionPreset(
        aliases=("猫耳", "cat_ears", "cat_ear", "catear", "neko"),
        description="切换猫耳装饰，卖萌或猫娘主题互动时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("兔耳", "bunny_ears", "bunny_ear", "bunnyear", "rabbit_ears", "rabbit_ear"),
        description="切换兔耳装饰，俏皮或主题互动时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("太阳眼镜", "太阳镜", "墨镜", "sunglasses"),
        description="切换墨镜装饰，耍帅、整活或装酷时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("眼镜", "glasses"),
        description="切换眼镜装饰，认真讲解、看书或知性模式时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("口罩", "masked", "mask"),
        description="切换口罩装饰，装病、神秘感或整活时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("耳机", "headphones", "headphone", "headsets", "headset"),
        description="切换耳机装饰，听歌、打游戏或电台模式时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("发夹", "发饰", "hairclip", "hairpin"),
        description="切换发饰装饰，换造型或观众点选穿搭时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("帽子", "hat", "cap"),
        description="切换帽子装饰，换装、出游主题或耍帅时开启",
        default_persistence="toggle",
    ),
    CommonExpressionPreset(
        aliases=("挥手", "招手", "wave"),
        description="开播打招呼、欢迎观众或下播道别时触发",
        default_persistence="oneshot",
    ),
)


def _iter_sorted_common_aliases() -> list[tuple[str, CommonExpressionPreset]]:
    pairs: list[tuple[str, CommonExpressionPreset]] = []
    for preset in COMMON_VTS_EXPRESSION_PRESETS:
        for alias in preset.aliases:
            pairs.append((alias.lower(), preset))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


_SORTED_COMMON_ALIASES: tuple[tuple[str, CommonExpressionPreset], ...] = tuple(
    _iter_sorted_common_aliases()
)


_ZH_NEGATION_PREFIXES: str = "不没别非无未莫勿"
_ZH_NEGATION_PREFIXES_2: tuple[str, ...] = ("不要", "没有", "不用", "不能", "不想", "不会")
_ZH_BLOCKED_COMPOUNDS: tuple[str, ...] = (
    "冷笑",
    "苦笑",
    "奸笑",
    "坏笑",
    "嬉笑",
    "嘲笑",
    "讥笑",
    "假笑",
    "强笑",
    "惨笑",
    "哭笑不得",
    "月亮眼",
)
_ZH_SINGLE_CHAR_BLOCKED_WORDS: tuple[str, ...] = (
    "高光",
    "微笑",
    "开心",
    "玩笑",
    *_ZH_BLOCKED_COMPOUNDS,
)


def _overlaps_compound(start: int, end: int, text: str, compounds: tuple[str, ...]) -> bool:
    for bad in compounds:
        pos = text.find(bad)
        while pos != -1:
            bad_end = pos + len(bad)
            if pos < end and bad_end > start:
                return True
            pos = text.find(bad, pos + 1)
    return False


def _is_zh_negated(idx: int, text: str) -> bool:
    if idx > 0 and text[idx - 1] in _ZH_NEGATION_PREFIXES:
        return True
    return idx >= 2 and text[idx - 2 : idx] in _ZH_NEGATION_PREFIXES_2


def _alias_matches(alias: str, text: str) -> bool:
    if not text or not alias:
        return False
    if alias.isascii():
        # Match ASCII aliases on non-alnum boundaries, allowing optional trailing digits
        # (e.g. "star2", "glasses2", "nohighlight2") while rejecting "start" / "star2d".
        idx = text.find(alias)
        while idx != -1:
            before_ok = idx == 0 or not text[idx - 1].isalnum()
            end = idx + len(alias)
            tail = end
            while tail < len(text) and text[tail].isdigit():
                tail += 1
            after_ok = tail == len(text) or not text[tail].isalnum()
            if before_ok and after_ok:
                return True
            idx = text.find(alias, idx + 1)
        return False
    if len(alias) == 1:
        # Guard 1-char Chinese aliases against longer words, negations, and ironic compounds.
        if text == alias:
            return True
        if len(text) > 2:
            return False
        idx = text.find(alias)
        while idx != -1:
            end = idx + len(alias)
            if not _is_zh_negated(idx, text) and not _overlaps_compound(
                idx, end, text, _ZH_SINGLE_CHAR_BLOCKED_WORDS
            ):
                return True
            idx = text.find(alias, idx + 1)
        return False
    idx = text.find(alias)
    while idx != -1:
        end = idx + len(alias)
        if not _is_zh_negated(idx, text) and not _overlaps_compound(
            idx, end, text, _ZH_BLOCKED_COMPOUNDS
        ):
            return True
        idx = text.find(alias, idx + 1)
    return False


def match_common_vts_expression(
    display_name: str,
    expression_file: str = "",
) -> tuple[str, PresetExpressionPersistence | None] | None:
    """Match a real sniffed expression/hotkey against ``COMMON_VTS_EXPRESSION_PRESETS``.

    Returns ``(description, default_persistence)`` using longest-alias-first matching,
    or ``None`` when no built-in common rule matches.
    """
    name_key = (display_name or "").strip().lower()
    stem_key = Path(expression_file).stem.strip().lower() if (expression_file or "").strip() else ""
    candidates = [c for c in (name_key, stem_key) if c]
    if not candidates:
        return None
    for alias, preset in _SORTED_COMMON_ALIASES:
        if any(_alias_matches(alias, cand) for cand in candidates):
            return preset.description, preset.default_persistence
    return None


def infer_hotkey_persistence(hotkey_type: str | None) -> PresetExpressionPersistence:
    """Infer default persistence mode from a VTS hotkey ``type`` string."""
    lowered = (hotkey_type or "").strip().lower()
    if any(keyword in lowered for keyword in _ONESHOT_TYPE_KEYWORDS):
        return "oneshot"
    return "toggle"


def _find_existing_match(
    existing: Sequence[PresetExpressionBinding],
    *,
    expression_file: str,
    hotkey_id: str,
    display_name: str,
) -> tuple[int, PresetExpressionBinding] | None:
    expr_key = expression_file.strip().lower()
    hk_key = hotkey_id.strip().lower()
    name_key = display_name.strip().lower()

    if expr_key:
        for idx, item in enumerate(existing):
            if item.expression_file and item.expression_file.strip().lower() == expr_key:
                return idx, item
    if hk_key:
        for idx, item in enumerate(existing):
            if item.hotkey_id and item.hotkey_id.strip().lower() == hk_key:
                return idx, item
    if name_key:
        for idx, item in enumerate(existing):
            if item.display_name.strip().lower() == name_key:
                return idx, item
    return None


def sniff_vts_expression_bindings(
    expressions: Sequence[VTSExpressionInfo],
    hotkeys: Sequence[VTSHotkeyInfo],
    existing: Sequence[PresetExpressionBinding] = (),
) -> list[PresetExpressionBinding]:
    """Merge VTS ``.exp3.json`` expressions and hotkeys into one deduplicated binding list.

    - ``.exp3.json`` expressions appear first (source badge: ``表情``, default ``persistent``).
      If a hotkey references the same ``file`` (case-insensitive), that row is enriched with
      ``hotkey_id`` / ``hotkey_name`` instead of duplicating it.
    - Remaining hotkeys appear next (source badge: ``热键``), defaulting to ``oneshot`` when
      ``hotkey.type`` hints at animation/play/move/oneshot, else ``toggle``.
    - Prior user edits (``description``, ``enabled``, ``persistence``) are preserved on
      re-sniff. Previously described entries temporarily missing from the current VTS model
      are kept at the end so switching models never wipes user descriptions.
    """
    existing_list = list(existing)
    matched_existing_indices: set[int] = set()
    hotkeys_by_file: dict[str, VTSHotkeyInfo] = {}
    used_hotkey_ids: set[str] = set()

    for hk in hotkeys:
        file_key = (hk.file or "").strip().lower()
        if file_key and file_key not in hotkeys_by_file:
            hotkeys_by_file[file_key] = hk

    merged: list[PresetExpressionBinding] = []
    seen_expr_files: set[str] = set()

    for expr in expressions:
        expr_file = (expr.file or "").strip()
        if not expr_file:
            continue
        file_key = expr_file.lower()
        if file_key in seen_expr_files:
            continue
        seen_expr_files.add(file_key)

        display_name = (expr.name or "").strip() or Path(expr_file).stem or expr_file
        linked_hk = hotkeys_by_file.get(file_key)
        hk_id = (linked_hk.hotkey_id or "").strip() if linked_hk is not None else ""
        hk_name = (linked_hk.name or "").strip() if linked_hk is not None else ""
        if hk_id:
            used_hotkey_ids.add(hk_id.lower())

        prev_match = _find_existing_match(
            existing_list,
            expression_file=expr_file,
            hotkey_id=hk_id,
            display_name=display_name,
        )
        description = ""
        enabled = False
        persistence: PresetExpressionPersistence = "persistent"
        if prev_match is not None:
            idx, prev = prev_match
            matched_existing_indices.add(idx)
            description = prev.description
            enabled = prev.enabled
            persistence = prev.persistence
        else:
            common = match_common_vts_expression(display_name, expr_file)
            if common is not None:
                description, _default_pers = common
                enabled = True
                # Keep .exp3.json entries as exact persistent switches by default.
                persistence = "persistent"

        merged.append(
            PresetExpressionBinding(
                display_name=display_name,
                expression_file=expr_file,
                hotkey_id=hk_id,
                hotkey_name=hk_name,
                description=description,
                enabled=enabled,
                persistence=persistence,
            )
        )

    for hk in hotkeys:
        hk_id = (hk.hotkey_id or "").strip()
        hk_name = (hk.name or "").strip()
        if not hk_id and not hk_name:
            continue
        if hk_id and hk_id.lower() in used_hotkey_ids:
            continue
        hk_file = (hk.file or "").strip()
        if hk_file and hk_file.lower() in seen_expr_files:
            continue
        if hk_id:
            used_hotkey_ids.add(hk_id.lower())

        display_name = hk_name or hk_id
        prev_match = _find_existing_match(
            existing_list,
            expression_file="",
            hotkey_id=hk_id,
            display_name=display_name,
        )
        description = ""
        enabled = False
        persistence = infer_hotkey_persistence(hk.type)
        if prev_match is not None:
            idx, prev = prev_match
            matched_existing_indices.add(idx)
            description = prev.description
            enabled = prev.enabled
            persistence = prev.persistence
        else:
            common = match_common_vts_expression(display_name, hk_file)
            if common is not None:
                description, common_pers = common
                enabled = True
                if persistence == "toggle" and common_pers == "oneshot":
                    persistence = "oneshot"

        merged.append(
            PresetExpressionBinding(
                display_name=display_name,
                expression_file="",
                hotkey_id=hk_id,
                hotkey_name=hk_name,
                description=description,
                enabled=enabled,
                persistence=persistence,
            )
        )

    # Preserve previously described entries temporarily absent from the active model.
    for idx, prev in enumerate(existing_list):
        if idx in matched_existing_indices:
            continue
        if prev.description.strip():
            merged.append(prev.model_copy(deep=True))

    return merged


def enabled_expression_bindings(
    bindings: Sequence[PresetExpressionBinding],
) -> list[PresetExpressionBinding]:
    """Return ONLY bindings that are checked AND have a non-empty description."""
    return [b for b in bindings if b.enabled and b.description.strip()]


def match_allowed_expression(
    bindings: Sequence[PresetExpressionBinding],
    expression_file: str,
) -> PresetExpressionBinding | None:
    """Match an ``expression_file`` (or display name mapped to one) against enabled entries."""
    target = (expression_file or "").strip().lower()
    if not target:
        return None
    allowed = [b for b in enabled_expression_bindings(bindings) if b.expression_file]
    for item in allowed:
        if item.expression_file.strip().lower() == target:
            return item
    for item in allowed:
        if item.display_name.strip().lower() == target:
            return item
    return None


def match_allowed_hotkey(
    bindings: Sequence[PresetExpressionBinding],
    hotkey_id_or_name: str,
) -> PresetExpressionBinding | None:
    """Match a ``hotkey_id_or_name`` against enabled entries carrying a hotkey identifier."""
    target = (hotkey_id_or_name or "").strip().lower()
    if not target:
        return None
    allowed = [
        b for b in enabled_expression_bindings(bindings) if b.hotkey_id or b.hotkey_name
    ]
    for item in allowed:
        if item.hotkey_id and item.hotkey_id.strip().lower() == target:
            return item
    for item in allowed:
        if item.hotkey_name and item.hotkey_name.strip().lower() == target:
            return item
    for item in allowed:
        if item.display_name.strip().lower() == target:
            return item
    return None


def toggle_hotkey_key(binding: PresetExpressionBinding) -> str:
    """Return canonical lowercase key used to track active ``toggle`` hotkeys."""
    return (binding.hotkey_id or binding.hotkey_name or binding.display_name).strip().lower()


def _format_binding_line(item: PresetExpressionBinding) -> str:
    if item.expression_file:
        call = (
            f'vts_activate_expression(expression_file="{item.expression_file}", '
            "active=true/false)"
        )
        if item.persistence == "persistent":
            hint = (
                f"（持续表情，打开后会一直保持，关闭须调 "
                f'vts_activate_expression(expression_file="{item.expression_file}", active=false)）'
            )
        elif item.persistence == "toggle":
            hk_ref = item.hotkey_name or item.hotkey_id
            if hk_ref:
                hint = f'（持续切换，再调一次 vts_trigger_hotkey("{hk_ref}") 可关闭）'
            else:
                hint = (
                    "（持续切换，关闭可调 "
                    f'vts_activate_expression(expression_file="{item.expression_file}", '
                    "active=false)）"
                )
        else:
            hint = "（单次播放，自动结束，无需关闭）"
        return f"- [表情] {item.display_name}：{item.description} → 调用 {call}{hint}"

    hk_ref = item.hotkey_id or item.hotkey_name or item.display_name
    call = f'vts_trigger_hotkey(hotkey_id_or_name="{hk_ref}")'
    if item.persistence == "persistent":
        hint = f'（持续表情，打开后会一直保持，关闭请再调 vts_trigger_hotkey("{hk_ref}")）'
    elif item.persistence == "toggle":
        hint = f'（持续切换，再调一次 vts_trigger_hotkey("{hk_ref}") 可关闭）'
    else:
        hint = "（单次播放，自动结束，无需关闭）"
    return f"- [热键] {item.display_name}：{item.description} → 调用 {call}{hint}"


def format_preset_expressions_prompt(bindings: Sequence[PresetExpressionBinding]) -> str:
    """Render static Layer-0 prompt guidance listing ONLY enabled preset expressions/hotkeys."""
    allowed = enabled_expression_bindings(bindings)
    if not allowed:
        return (
            "## 当前预设可用模型表情/热键\n"
            "当前预设未勾选启用任何自定义 VTS 模型表情或热键；"
            "请勿调用 vts_activate_expression 或 vts_trigger_hotkey，"
            "情绪与动作请改用内置 vts_set_emotion / vts_trigger_action / 富文本表情动作标签。"
        )
    lines = [
        "## 当前预设可用模型表情/热键（仅限以下已勾选条目）",
        "只允许调用下方列出的表情/热键，禁止猜测或调用未列出的名称：",
    ]
    for item in allowed:
        lines.append(_format_binding_line(item))
    return "\n".join(lines)


__all__ = [
    "COMMON_VTS_EXPRESSION_PRESETS",
    "CommonExpressionPreset",
    "enabled_expression_bindings",
    "format_preset_expressions_prompt",
    "infer_hotkey_persistence",
    "match_allowed_expression",
    "match_allowed_hotkey",
    "match_common_vts_expression",
    "sniff_vts_expression_bindings",
    "toggle_hotkey_key",
]
