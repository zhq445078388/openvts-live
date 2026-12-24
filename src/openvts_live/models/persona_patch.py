"""Pure persona-draft patch engine shared by the MCP server and desktop AI editor."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from openvts_live.models.assets import (
    PERSONA_SCENE_STYLE_KEYS,
    EmotionDurationsConfig,
    ExampleDialogue,
    FaceParamsConfig,
    MBTIProfile,
    ThinkingHabitsConfig,
)

PERSONA_PATCH_FIELDS: tuple[str, ...] = (
    "name",
    "system_prompt",
    "traits",
    "vts_habits",
    "boundaries",
    "filter_profanity_and_nsfw",
    "mbti",
    "thinking_habits",
    "face_params",
    "emotion_durations",
    "catchphrases",
    "example_dialogues",
    "scene_styles",
    "max_sentence_chars",
    "topic_pool",
    "ack_fillers",
    "error_fallback_lines",
)
PERSONA_PATCH_MODES: tuple[str, ...] = ("merge", "replace", "append")
# Free-form sentence lists: items may contain commas, so only newlines separate string input.
PERSONA_LINE_LIST_FIELDS: tuple[str, ...] = (
    "catchphrases",
    "topic_pool",
    "ack_fillers",
    "error_fallback_lines",
)

MAX_NAME_CHARS = 80
MAX_PROMPT_CHARS = 12_000
MAX_TAG_ITEMS = 32
MAX_TAG_CHARS = 40
MAX_RAW_TAG_INPUT_CHARS = 20_000
MAX_RAW_TAG_LIST_ITEMS = 128
MAX_LINE_ITEMS = 24
MAX_LINE_CHARS = 80
MAX_EXAMPLE_DIALOGUES = 8
MAX_EXAMPLE_USER_CHARS = 200
MAX_EXAMPLE_REPLY_CHARS = 400
MAX_SCENE_STYLE_CHARS = 200
MBTI_AXIS_KEYS: tuple[str, ...] = ("ei", "sn", "tf", "jp")
_TAG_SEPARATOR_RE = re.compile(r"[,，、;；\n\r]+")
_LINE_SEPARATOR_RE = re.compile(r"[\n\r]+")


def clean_line_list(raw: Any) -> list[str]:
    """Normalize sentence-list input (newline-separated string or list) without comma splitting."""
    if raw is None:
        return []
    if isinstance(raw, str):
        source_items: list[Any] = _LINE_SEPARATOR_RE.split(raw[:MAX_RAW_TAG_INPUT_CHARS])
    elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray, Mapping)):
        source_items = list(raw)[:MAX_RAW_TAG_LIST_ITEMS]
    else:
        raise ValueError("Sentence-list fields must be a string or a list of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in source_items:
        if item is None:
            continue
        for piece in _LINE_SEPARATOR_RE.split(str(item)[: MAX_LINE_CHARS * 4]):
            line = piece.strip()[:MAX_LINE_CHARS]
            if not line or line in seen:
                continue
            seen.add(line)
            cleaned.append(line)
            if len(cleaned) >= MAX_LINE_ITEMS:
                return cleaned
    return cleaned


def clean_example_dialogues(raw: Any) -> list[dict[str, str]]:
    """Normalize ``[{user, reply}]`` speech samples; entries without a reply are dropped."""
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Iterable):
        raise ValueError("example_dialogues must be a list of {user, reply} objects.")
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in list(raw)[:MAX_RAW_TAG_LIST_ITEMS]:
        if isinstance(item, ExampleDialogue):
            user, reply = item.user, item.reply
        elif isinstance(item, Mapping):
            unknown = sorted(set(item.keys()) - {"user", "reply"})
            if unknown:
                raise ValueError(
                    f"Unknown example_dialogues field(s): {', '.join(str(k) for k in unknown)}"
                )
            user = "" if item.get("user") is None else str(item.get("user"))
            reply = "" if item.get("reply") is None else str(item.get("reply"))
        else:
            raise ValueError("example_dialogues items must be {user, reply} objects.")
        user = user.strip()[:MAX_EXAMPLE_USER_CHARS]
        reply = reply.strip()[:MAX_EXAMPLE_REPLY_CHARS]
        if not reply or (user, reply) in seen:
            continue
        seen.add((user, reply))
        cleaned.append({"user": user, "reply": reply})
        if len(cleaned) >= MAX_EXAMPLE_DIALOGUES:
            break
    return cleaned


def clean_scene_styles(raw: Any, *, strict: bool = False) -> dict[str, str]:
    """Normalize ``{scene: style}``; only welcome/gift/roast/idle/farewell keys are kept."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("scene_styles must be an object mapping scene keys to text.")
    unknown = sorted(str(k) for k in raw if str(k) not in PERSONA_SCENE_STYLE_KEYS)
    if unknown and strict:
        raise ValueError(
            f"Unknown scene_styles key(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(PERSONA_SCENE_STYLE_KEYS)})"
        )
    cleaned: dict[str, str] = {}
    for key in PERSONA_SCENE_STYLE_KEYS:
        value = raw.get(key)
        if value is None:
            continue
        text = str(value).strip()[:MAX_SCENE_STYLE_CHARS]
        if text:
            cleaned[key] = text
    return cleaned


def normalize_sentence_cap(raw: Any) -> int | None:
    """Validate ``max_sentence_chars`` (``None``/0 = unset, else 4-200)."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("max_sentence_chars must be an integer between 4 and 200, or null.")
    if raw == 0:
        return None
    if raw < 4 or raw > 200:
        raise ValueError(f"max_sentence_chars must be between 4 and 200 (got {raw}).")
    return raw


def clean_tag_list(raw: Any) -> list[str]:
    """Normalize tag input (string or list) into a bounded, deduplicated list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        source_items: Iterable[Any] = [raw[:MAX_RAW_TAG_INPUT_CHARS]]
    elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray, Mapping)):
        source_items = list(raw)[:MAX_RAW_TAG_LIST_ITEMS]
    else:
        raise ValueError("Tag fields must be a string or a list of strings.")

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in source_items:
        if item is None:
            continue
        text = str(item)[: MAX_TAG_CHARS * 4]
        for piece in _TAG_SEPARATOR_RE.split(text):
            tag = piece.strip()[:MAX_TAG_CHARS]
            if not tag or tag in seen:
                continue
            seen.add(tag)
            cleaned.append(tag)
            if len(cleaned) >= MAX_TAG_ITEMS:
                return cleaned
    return cleaned


def _strict_mbti_patch(raw: Any) -> dict[str, Any]:
    if isinstance(raw, MBTIProfile):
        return raw.model_dump(mode="json")
    if not isinstance(raw, Mapping):
        raise ValueError("mbti must be an object.")
    allowed = {"enabled", *MBTI_AXIS_KEYS}
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown mbti field(s): {', '.join(str(k) for k in unknown)}")
    cleaned: dict[str, Any] = {}
    if "enabled" in raw:
        if not isinstance(raw["enabled"], bool):
            raise ValueError("mbti.enabled must be a boolean.")
        cleaned["enabled"] = raw["enabled"]
    for key in MBTI_AXIS_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"mbti.{key} must be an integer between 0 and 100.")
        if value < 0 or value > 100:
            raise ValueError(f"mbti.{key} must be between 0 and 100 (got {value}).")
        cleaned[key] = value
    return cleaned


def normalize_mbti_draft(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize an optional persisted MBTI draft value."""
    if raw is None:
        return None
    if isinstance(raw, MBTIProfile):
        return raw.model_dump(mode="json")
    if not isinstance(raw, Mapping):
        raise ValueError("mbti must be an object or null.")
    allowed = {"enabled", *MBTI_AXIS_KEYS}
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown mbti field(s): {', '.join(str(k) for k in unknown)}")
    profile = MBTIProfile.model_validate(dict(raw))
    return profile.model_dump(mode="json")


def normalize_persona_draft(current_draft: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a fully populated, copy-safe persona draft dict."""
    source = dict(current_draft or {})
    name = source.get("name")
    prompt = source.get("system_prompt")
    filter_raw = source.get("filter_profanity_and_nsfw", True)
    if filter_raw is None:
        filter_raw = True
    if not isinstance(filter_raw, bool):
        raise ValueError("filter_profanity_and_nsfw must be a boolean.")
    return {
        "id": str(source.get("id") or "draft").strip() or "draft",
        "name": (str(name) if name is not None else "").strip()[:MAX_NAME_CHARS],
        "system_prompt": (str(prompt) if prompt is not None else "")[:MAX_PROMPT_CHARS],
        "traits": clean_tag_list(source.get("traits") or []),
        "vts_habits": clean_tag_list(source.get("vts_habits") or []),
        "boundaries": clean_tag_list(source.get("boundaries") or []),
        "filter_profanity_and_nsfw": filter_raw,
        "mbti": normalize_mbti_draft(source.get("mbti")),
        "thinking_habits": (
            source["thinking_habits"].model_dump(mode="json")
            if isinstance(source.get("thinking_habits"), ThinkingHabitsConfig)
            else ThinkingHabitsConfig.model_validate(
                source["thinking_habits"]
                if isinstance(source.get("thinking_habits"), Mapping)
                else {}
            ).model_dump(mode="json")
        ),
        "face_params": (
            source["face_params"].model_dump(mode="json")
            if isinstance(source.get("face_params"), FaceParamsConfig)
            else FaceParamsConfig.model_validate(
                source["face_params"]
                if isinstance(source.get("face_params"), Mapping)
                else {}
            ).model_dump(mode="json")
        ),
        "emotion_durations": (
            source["emotion_durations"].model_dump(mode="json")
            if isinstance(source.get("emotion_durations"), EmotionDurationsConfig)
            else EmotionDurationsConfig.model_validate(
                source["emotion_durations"]
                if isinstance(source.get("emotion_durations"), Mapping)
                else {}
            ).model_dump(mode="json")
        ),
        "catchphrases": clean_line_list(source.get("catchphrases") or []),
        "example_dialogues": clean_example_dialogues(source.get("example_dialogues") or []),
        "scene_styles": clean_scene_styles(source.get("scene_styles") or {}),
        "max_sentence_chars": _lenient_sentence_cap(source.get("max_sentence_chars")),
        "topic_pool": clean_line_list(source.get("topic_pool") or []),
        "ack_fillers": clean_line_list(source.get("ack_fillers") or []),
        "error_fallback_lines": clean_line_list(source.get("error_fallback_lines") or []),
    }


def _lenient_sentence_cap(raw: Any) -> int | None:
    try:
        return normalize_sentence_cap(raw)
    except ValueError:
        return None


def _merge_mbti(current: dict[str, Any] | None, raw_patch: Any) -> dict[str, Any]:
    base = dict(current) if current is not None else MBTIProfile().model_dump(mode="json")
    merged = {**base, **_strict_mbti_patch(raw_patch)}
    profile = MBTIProfile.model_validate(merged)
    return profile.model_dump(mode="json")


def apply_persona_patch(
    current_draft: Mapping[str, Any] | None,
    patch: Mapping[str, Any],
    *,
    mode: str = "merge",
) -> tuple[dict[str, Any], list[str]]:
    """Apply a structured persona patch and return (new_draft, updated_fields).

    None values in patch are treated as not supplied. mode controls list/text
    merging: merge/append keep existing content and deduplicate, while replace
    overwrites the targeted field.
    """
    if mode not in PERSONA_PATCH_MODES:
        raise ValueError(f"Unsupported persona patch mode: {mode!r}")
    if not isinstance(patch, Mapping):
        raise ValueError("Persona patch must be a mapping.")
    unknown = sorted(set(patch.keys()) - set(PERSONA_PATCH_FIELDS))
    if unknown:
        raise ValueError(f"Unknown persona field(s): {', '.join(str(k) for k in unknown)}")

    draft = normalize_persona_draft(current_draft)
    updated: list[str] = []

    if patch.get("name") is not None:
        raw_name = patch["name"]
        if not isinstance(raw_name, str):
            raise ValueError("name must be a string.")
        name = raw_name.strip()[:MAX_NAME_CHARS]
        if not name:
            raise ValueError("name must not be empty.")
        if name != draft["name"]:
            draft["name"] = name
            updated.append("name")

    if patch.get("system_prompt") is not None:
        raw_prompt = patch["system_prompt"]
        if not isinstance(raw_prompt, str):
            raise ValueError("system_prompt must be a string.")
        new_prompt = raw_prompt.strip()[:MAX_PROMPT_CHARS]
        if mode == "replace":
            combined = new_prompt
        else:
            existing = draft["system_prompt"].strip()
            if not new_prompt or new_prompt in existing:
                combined = existing
            elif not existing:
                combined = new_prompt
            else:
                combined = f"{existing}\n\n{new_prompt}"
        combined = combined[:MAX_PROMPT_CHARS]
        if combined != draft["system_prompt"]:
            draft["system_prompt"] = combined
            updated.append("system_prompt")

    for field in ("traits", "vts_habits", "boundaries"):
        raw_value = patch.get(field)
        if raw_value is None:
            continue
        incoming = clean_tag_list(raw_value)
        merged = incoming if mode == "replace" else clean_tag_list([*draft[field], *incoming])
        if merged != draft[field]:
            draft[field] = merged
            updated.append(field)

    if patch.get("filter_profanity_and_nsfw") is not None:
        raw_filter = patch["filter_profanity_and_nsfw"]
        if not isinstance(raw_filter, bool):
            raise ValueError("filter_profanity_and_nsfw must be a boolean.")
        if raw_filter != draft["filter_profanity_and_nsfw"]:
            draft["filter_profanity_and_nsfw"] = raw_filter
            updated.append("filter_profanity_and_nsfw")

    if patch.get("mbti") is not None:
        merged_mbti = _merge_mbti(draft["mbti"], patch["mbti"])
        if merged_mbti != draft["mbti"]:
            draft["mbti"] = merged_mbti
            updated.append("mbti")

    if patch.get("thinking_habits") is not None:
        raw_th = patch["thinking_habits"]
        if isinstance(raw_th, ThinkingHabitsConfig):
            merged_th = raw_th.model_dump(mode="json")
        elif isinstance(raw_th, Mapping):
            merged_dict = {**draft["thinking_habits"], **dict(raw_th)}
            merged_th = ThinkingHabitsConfig.model_validate(merged_dict).model_dump(mode="json")
        else:
            raise ValueError("thinking_habits must be an object.")
        if merged_th != draft["thinking_habits"]:
            draft["thinking_habits"] = merged_th
            updated.append("thinking_habits")

    if patch.get("face_params") is not None:
        raw_fp = patch["face_params"]
        if isinstance(raw_fp, FaceParamsConfig):
            merged_fp = raw_fp.model_dump(mode="json")
        elif isinstance(raw_fp, Mapping):
            merged_dict = {**draft["face_params"], **dict(raw_fp)}
            merged_fp = FaceParamsConfig.model_validate(merged_dict).model_dump(mode="json")
        else:
            raise ValueError("face_params must be an object.")
        if merged_fp != draft["face_params"]:
            draft["face_params"] = merged_fp
            updated.append("face_params")

    if patch.get("emotion_durations") is not None:
        raw_ed = patch["emotion_durations"]
        if isinstance(raw_ed, EmotionDurationsConfig):
            merged_ed = raw_ed.model_dump(mode="json")
        elif isinstance(raw_ed, Mapping):
            merged_dict = {**draft["emotion_durations"], **dict(raw_ed)}
            merged_ed = EmotionDurationsConfig.model_validate(merged_dict).model_dump(
                mode="json"
            )
        else:
            raise ValueError("emotion_durations must be an object.")
        if merged_ed != draft["emotion_durations"]:
            draft["emotion_durations"] = merged_ed
            updated.append("emotion_durations")

    for field in PERSONA_LINE_LIST_FIELDS:
        raw_lines = patch.get(field)
        if raw_lines is None:
            continue
        incoming_lines = clean_line_list(raw_lines)
        merged_lines = (
            incoming_lines
            if mode == "replace"
            else clean_line_list([*draft[field], *incoming_lines])
        )
        if merged_lines != draft[field]:
            draft[field] = merged_lines
            updated.append(field)

    if patch.get("example_dialogues") is not None:
        incoming_examples = clean_example_dialogues(patch["example_dialogues"])
        merged_examples = (
            incoming_examples
            if mode == "replace"
            else clean_example_dialogues([*draft["example_dialogues"], *incoming_examples])
        )
        if merged_examples != draft["example_dialogues"]:
            draft["example_dialogues"] = merged_examples
            updated.append("example_dialogues")

    if patch.get("scene_styles") is not None:
        raw_scenes = patch["scene_styles"]
        clean_scene_styles(raw_scenes, strict=True)
        if mode == "replace":
            merged_scenes = clean_scene_styles(raw_scenes)
        else:
            # Merge per scene; an explicit empty string clears that scene.
            combined = dict(draft["scene_styles"])
            for key, value in dict(raw_scenes).items():
                combined[str(key)] = "" if value is None else str(value)
            merged_scenes = clean_scene_styles(combined)
        if merged_scenes != draft["scene_styles"]:
            draft["scene_styles"] = merged_scenes
            updated.append("scene_styles")

    if "max_sentence_chars" in patch and patch.get("max_sentence_chars") is not None:
        new_cap = normalize_sentence_cap(patch["max_sentence_chars"])
        if new_cap != draft["max_sentence_chars"]:
            draft["max_sentence_chars"] = new_cap
            updated.append("max_sentence_chars")

    return draft, updated


__all__ = [
    "MAX_NAME_CHARS",
    "MAX_PROMPT_CHARS",
    "MAX_TAG_CHARS",
    "MAX_TAG_ITEMS",
    "MBTI_AXIS_KEYS",
    "PERSONA_LINE_LIST_FIELDS",
    "PERSONA_PATCH_FIELDS",
    "PERSONA_PATCH_MODES",
    "apply_persona_patch",
    "clean_example_dialogues",
    "clean_line_list",
    "clean_scene_styles",
    "clean_tag_list",
    "normalize_sentence_cap",
    "normalize_mbti_draft",
    "normalize_persona_draft",
]
