"""In-process tool registry and bounded tool-calling live agent loop."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from openvts_live.llm.client import DirectLLMClient, LLMMessage, ToolDefinition
from openvts_live.mcp_server.protocols import (
    MemoryConsolidationBackend,
    TTSBackend,
    VTSBackend,
)
from openvts_live.mcp_server.tool_docs import TOOL_SPECS, apply_schema_descriptions
from openvts_live.models.assets import PresetExpressionBinding
from openvts_live.models.events import EventType, Platform, StreamEvent
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.tts.capabilities import (
    TTSCapabilities,
    TTSTier,
    build_tts_speak_tool_description,
    format_tts_prompt_guidance,
    get_tts_capabilities,
)
from openvts_live.tts.speech_style import SPEECH_STYLE_IDS
from openvts_live.vts.expression_bindings import (
    enabled_expression_bindings,
    format_preset_expressions_prompt,
    match_allowed_expression,
    match_allowed_hotkey,
)

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]

_DEFAULT_MAX_ROUNDS_FALLBACK = "刚才操作有点忙，我先把话题接回来啦！"
_DEFAULT_TIMEOUT_FALLBACK = "思考超时了一点点，我们继续聊吧！"
_FALLBACK_RNG = random.Random()


def pick_fallback_line(
    lines: Sequence[str] | None,
    default: str,
    *,
    rng: random.Random | None = None,
) -> str:
    """Pick a persona-provided local fallback line, else ``default``."""
    candidates = [line.strip() for line in (lines or ()) if isinstance(line, str) and line.strip()]
    if not candidates:
        return default
    return (rng or _FALLBACK_RNG).choice(candidates)


def _tool_definition(name: str, parameters: dict[str, Any]) -> ToolDefinition:
    """Build a ToolDefinition from the shared TOOL_SPECS single source of truth."""
    spec = TOOL_SPECS[name]
    return ToolDefinition(
        name=name,
        description=str(spec["description"]),
        parameters=apply_schema_descriptions(name, parameters),
    )


class ToolEvent(BaseModel):
    """Telemetry record emitted for each tool execution during an agent turn."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    ok: bool = True
    error: str | None = None
    duration_ms: float = 0.0


class AgentTurnResult(BaseModel):
    """Final result produced by a single ``LiveAgent.run_turn`` call."""

    text: str = ""
    tool_events: list[ToolEvent] = Field(default_factory=list)
    rounds_used: int = 0
    reached_max_rounds: bool = False
    cancelled: bool = False
    timed_out: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    finish_reason: str | None = None
    error: str | None = None
    # Every text delta forwarded to ``on_text_delta`` across all rounds (streaming mode only).
    streamed_text: str = ""
    # Filled by LiveSessionOrchestrator: event received -> first reply audio playing (the ack
    # filler does not count; may be set after ``on_turn_result`` fires — see ``on_turn_timing``)
    # and event received -> turn completion.
    first_audio_latency_ms: float | None = None
    turn_latency_ms: float | None = None


class ToolRegistry:
    """Lightweight in-process async registry for LLM-callable tools."""

    def __init__(self) -> None:
        self._definitions: dict[str, ToolDefinition] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(self, definition: ToolDefinition, handler: ToolHandler) -> None:
        """Register or replace a tool definition and its async handler."""
        name = definition.name.strip()
        if not name:
            raise ValueError("Tool name must not be empty")
        if name in self._definitions:
            logger.debug("Overwriting registered tool '%s'", name)
        self._definitions[name] = definition.model_copy(update={"name": name})
        self._handlers[name] = handler

    def has(self, name: str) -> bool:
        """Return whether a tool with ``name`` is registered."""
        return name in self._handlers

    def list_definitions(self) -> list[ToolDefinition]:
        """Return registered tool definitions in insertion order."""
        return [defn.model_copy(deep=True) for defn in self._definitions.values()]

    async def invoke(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke a registered tool handler by name."""
        handler = self._handlers.get(name)
        if handler is None:
            raise KeyError(f"Unknown tool: {name}")
        return await handler(dict(arguments or {}))


def _serialize_tool_result(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, BaseModel):
        return payload.model_dump_json()
    try:
        return json.dumps(payload, ensure_ascii=False, default=str)
    except TypeError:
        return json.dumps({"result": str(payload)}, ensure_ascii=False)


def _accumulate_usage(total: dict[str, int], delta: dict[str, int]) -> None:
    for key, value in delta.items():
        total[key] = total.get(key, 0) + value


_PAID_EVENT_TYPES = frozenset({EventType.GIFT, EventType.SUPERCHAT, EventType.MEMBERSHIP})


def _event_source_label(ev: StreamEvent) -> str:
    if ev.platform == Platform.MICROPHONE:
        return "【来源：电脑前的真人 · 麦克风】"
    if ev.platform == Platform.BILIBILI:
        if ev.event_type in _PAID_EVENT_TYPES:
            return "【来源：B站付费互动 · 观众】"
        return "【来源：B站弹幕 · 观众】"
    if ev.platform == Platform.DOUYIN:
        if ev.event_type in _PAID_EVENT_TYPES:
            return "【来源：抖音付费互动 · 观众】"
        return "【来源：抖音弹幕 · 观众】"
    if ev.platform == Platform.SYSTEM:
        if ev.event_type == EventType.IDLE_TICK:
            return "【来源：系统待机提示】"
        if ev.event_type == EventType.SYSTEM_NOTICE:
            return "【来源：系统提示】"
        return "【来源：直播间弹幕 · 观众】"
    if ev.platform == Platform.TEST:
        return "【来源：测试消息】"
    return f"【来源：{ev.platform.value}】"


VOCAL_EMOTION_LABELS: dict[str, str] = {
    "HAPPY": "听起来很开心",
    "SAD": "听起来有点难过",
    "ANGRY": "听起来有点生气",
    "FEARFUL": "听起来有点害怕",
    "DISGUSTED": "听起来有点嫌弃",
    "SURPRISED": "听起来很惊讶",
}

AUDIO_EVENT_LABELS: dict[str, str] = {
    "LAUGHTER": "笑声",
    "APPLAUSE": "掌声",
    "CRY": "哭腔",
    "COUGH": "咳嗽",
    "SNEEZE": "打喷嚏",
    "BREATH": "叹气声",
    "BGM": "背景音乐",
}


def format_vocal_emotion(raw: Any) -> str:
    """Map a SenseVoice emotion tag to a short Chinese tone hint ('' for neutral/unknown)."""
    if not isinstance(raw, str):
        return ""
    return VOCAL_EMOTION_LABELS.get(raw.strip().strip("<|>").upper(), "")


def format_audio_events(raw: Any) -> str:
    """Render SenseVoice audio-event tags as e.g. ``（伴随笑声）``; unknown tags are skipped."""
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return ""
    labels: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        label = AUDIO_EVENT_LABELS.get(item.strip().strip("<|>").upper())
        if label and label not in labels:
            labels.append(label)
    return f"（伴随{'、'.join(labels)}）" if labels else ""


def _format_event_prompt(event_or_prompt: StreamEvent | str) -> str:
    if isinstance(event_or_prompt, str):
        return event_or_prompt
    ev = event_or_prompt
    lines = [_event_source_label(ev)]
    if ev.user_name:
        lines.append(f"user: {ev.user_name}")
    if ev.gift_name:
        gift_desc = f"{ev.gift_name} x{ev.gift_count}"
        if ev.amount_cny is not None:
            gift_desc += f" ({ev.amount_cny:.2f} CNY)"
        lines.append(f"gift: {gift_desc}")
    elif ev.amount_cny is not None:
        lines.append(f"amount_cny: {ev.amount_cny:.2f}")
    if ev.content:
        lines.append(f"content: {ev.content}")
    metadata = ev.metadata if isinstance(ev.metadata, dict) else {}
    tone = format_vocal_emotion(metadata.get("emotion"))
    if tone:
        lines.append(f"语气：{tone}")
    audio_events = format_audio_events(metadata.get("audio_events"))
    if audio_events:
        lines.append(audio_events)
    return "\n".join(lines)


def _compose_dynamic_context(
    *,
    rag_context: str = "",
    short_term_context: str = "",
    avatar_state_context: str = "",
    time_context: str = "",
) -> str:
    """Build the volatile Layer-2 context block kept out of the cached system prefix."""
    sections: list[str] = []
    time_text = time_context.strip()
    if time_text:
        sections.append(f"## 当前时间\n{time_text}")
    rag = rag_context.strip()
    if rag:
        sections.append(
            "## 记忆与设定参考\n"
            "以下记忆与设定仅作背景参考，请自然融入对话，不要生硬复读条目、标签或“根据记忆”；"
            "若与观众最新发言冲突，以最新发言为准；不要编造未提及的事实。\n"
            f"{rag}"
        )
    short_term = short_term_context.strip()
    if short_term:
        sections.append(
            "## 最近对话窗口\n"
            "以下仅展示最近对话窗口；如需回查某位观众早先的发言或多人续接话题，"
            "请主动调用 memory_search_short_term 或 memory_get_viewer_context 再回答，不要靠猜。\n"
            f"{short_term}"
        )
    avatar_state = avatar_state_context.strip()
    if avatar_state:
        sections.append(
            "## 当前形象状态\n"
            f"{avatar_state}\n"
            "说明：请结合当前表情和动作自然决定是延续、切换还是回正；不需要每轮强行回正。"
        )
    return "\n\n".join(sections)


def _compose_system_prompt(
    system_prompt: str,
    *,
    rag_context: str = "",
    short_term_context: str = "",
    avatar_state_context: str = "",
    time_context: str = "",
) -> str:
    """Order prompt content strictly from most static (Layer 0/1) to dynamic (Layer 2)."""
    sections: list[str] = []
    base = system_prompt.strip()
    if base:
        sections.append(base)
    dynamic = _compose_dynamic_context(
        rag_context=rag_context,
        short_term_context=short_term_context,
        avatar_state_context=avatar_state_context,
        time_context=time_context,
    )
    if dynamic:
        sections.append(dynamic)
    return "\n\n".join(sections)


def _register_vts_tools(
    registry: ToolRegistry,
    vts: VTSBackend,
    *,
    allowed_vts_expressions: Sequence[PresetExpressionBinding] | None = None,
    on_toggle_hotkey_triggered: Callable[[PresetExpressionBinding], Any] | None = None,
) -> None:
    async def _get_state(_args: dict[str, Any]) -> dict[str, Any]:
        snapshot = await vts.get_state()
        return snapshot.model_dump(mode="json")

    registry.register(
        _tool_definition(
            "vts_get_state",
            parameters={"type": "object", "properties": {}},
        ),
        _get_state,
    )

    async def _set_emotion(args: dict[str, Any]) -> dict[str, Any]:
        return await vts.set_emotion(
            emotion=EmotionName(args["emotion"]),
            intensity=float(args.get("intensity", 0.8)),
            duration=float(args["duration"]) if args.get("duration") is not None else None,
        )

    registry.register(
        _tool_definition(
            "vts_set_emotion",
            parameters={
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": [e.value for e in EmotionName],
                    },
                    "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "duration": {"type": "number", "minimum": 0.0},
                },
                "required": ["emotion"],
            },
        ),
        _set_emotion,
    )

    async def _perform_action(args: dict[str, Any]) -> dict[str, Any]:
        duration_raw = args.get("duration")
        return await vts.perform_action(
            action=ActionName(args["action"]),
            intensity=float(args.get("intensity", 0.7)),
            duration=None if duration_raw is None else float(duration_raw),
            repeat=int(args.get("repeat", 1)),
            hold=bool(args.get("hold", False)),
            clear_previous=bool(args.get("clear_previous", False)),
        )

    registry.register(
        _tool_definition(
            "vts_perform_action",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [a.value for a in ActionName],
                    },
                    "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "duration": {"type": "number", "minimum": 0.0, "maximum": 60.0},
                    "repeat": {"type": "integer", "minimum": 1, "maximum": 20},
                    "hold": {"type": "boolean"},
                    "clear_previous": {"type": "boolean"},
                },
                "required": ["action"],
            },
        ),
        _perform_action,
    )

    async def _set_parameters(args: dict[str, Any]) -> dict[str, Any]:
        params = args.get("params")
        if not isinstance(params, dict) or not params:
            raise ValueError("params must be a non-empty object mapping parameter names to numbers")
        numeric = {str(k): float(v) for k, v in params.items()}
        return await vts.set_parameters(
            params=numeric,
            duration=float(args.get("duration", 0.4)),
            hold=float(args.get("hold", 3.0)),
            ease=str(args.get("ease", "ease_in_out")),
        )

    registry.register(
        _tool_definition(
            "vts_set_parameters",
            parameters={
                "type": "object",
                "properties": {
                    "params": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                    },
                    "duration": {"type": "number", "minimum": 0.0},
                    "hold": {"type": "number", "minimum": 0.0},
                    "ease": {
                        "type": "string",
                        "enum": ["linear", "ease_in", "ease_out", "ease_in_out"],
                    },
                },
                "required": ["params"],
            },
        ),
        _set_parameters,
    )

    async def _list_parameters(args: dict[str, Any]) -> dict[str, Any]:
        include_custom = bool(args.get("include_custom", True))
        specs = await vts.list_parameters(include_custom=include_custom)
        return {
            "parameters": [s.model_dump(mode="json") for s in specs],
            "count": len(specs),
            "include_custom": include_custom,
        }

    registry.register(
        _tool_definition(
            "vts_list_parameters",
            parameters={
                "type": "object",
                "properties": {
                    "include_custom": {"type": "boolean"},
                },
            },
        ),
        _list_parameters,
    )

    strict_mode = allowed_vts_expressions is not None
    enabled_bindings = (
        enabled_expression_bindings(allowed_vts_expressions)
        if allowed_vts_expressions is not None
        else []
    )
    has_enabled_hotkey = any(b.hotkey_id or b.hotkey_name for b in enabled_bindings)
    has_enabled_expr = any(b.expression_file for b in enabled_bindings)

    if not strict_mode or has_enabled_hotkey:
        async def _trigger_hotkey(args: dict[str, Any]) -> dict[str, Any]:
            target = str(args.get("hotkey_id_or_name", "")).strip()
            if not target:
                raise ValueError("hotkey_id_or_name must not be empty")
            matched: PresetExpressionBinding | None = None
            if strict_mode:
                matched = match_allowed_hotkey(allowed_vts_expressions or (), target)
                if matched is None:
                    return {
                        "ok": False,
                        "blocked": True,
                        "error": (
                            "该表情/热键未在当前预设中勾选启用，无法调用"
                            if enabled_bindings
                            else "当前预设未勾选启用任何 VTS 模型表情/热键"
                        ),
                    }
                target = matched.hotkey_id or matched.hotkey_name or target
            result = await vts.trigger_hotkey(hotkey_id_or_name=target)
            if (
                matched is not None
                and matched.persistence == "toggle"
                and on_toggle_hotkey_triggered is not None
            ):
                outcome = on_toggle_hotkey_triggered(matched)
                if inspect.isawaitable(outcome):
                    await outcome
            return result

        registry.register(
            _tool_definition(
                "vts_trigger_hotkey",
                parameters={
                    "type": "object",
                    "properties": {
                        "hotkey_id_or_name": {"type": "string"},
                    },
                    "required": ["hotkey_id_or_name"],
                },
            ),
            _trigger_hotkey,
        )

    if not strict_mode or has_enabled_expr:
        async def _activate_expression(args: dict[str, Any]) -> dict[str, Any]:
            expr_file = str(args.get("expression_file", "")).strip()
            if not expr_file:
                raise ValueError("expression_file must not be empty")
            if strict_mode:
                matched = match_allowed_expression(allowed_vts_expressions or (), expr_file)
                if matched is None:
                    return {
                        "ok": False,
                        "blocked": True,
                        "error": (
                            "该表情/热键未在当前预设中勾选启用，无法调用"
                            if enabled_bindings
                            else "当前预设未勾选启用任何 VTS 模型表情/热键"
                        ),
                    }
                expr_file = matched.expression_file
            return await vts.activate_expression(
                expression_file=expr_file,
                active=bool(args.get("active", True)),
            )

        registry.register(
            _tool_definition(
                "vts_activate_expression",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression_file": {"type": "string"},
                        "active": {"type": "boolean"},
                    },
                    "required": ["expression_file"],
                },
            ),
            _activate_expression,
        )

    async def _move_model(args: dict[str, Any]) -> dict[str, Any]:
        return await vts.move_model(
            x=float(args["x"]) if args.get("x") is not None else None,
            y=float(args["y"]) if args.get("y") is not None else None,
            rotation=float(args["rotation"]) if args.get("rotation") is not None else None,
            size=float(args["size"]) if args.get("size") is not None else None,
            duration=float(args.get("duration", 0.5)),
            relative=bool(args.get("relative", True)),
        )

    registry.register(
        _tool_definition(
            "vts_move_model",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "rotation": {"type": "number", "minimum": -360.0, "maximum": 360.0},
                    "size": {"type": "number", "minimum": -100.0, "maximum": 100.0},
                    "duration": {"type": "number", "minimum": 0.0},
                    "relative": {"type": "boolean"},
                },
            },
        ),
        _move_model,
    )


def _register_tts_tools(
    registry: ToolRegistry,
    tts: TTSBackend,
    caps: TTSCapabilities | None = None,
) -> None:
    resolved_caps = caps if caps is not None else get_tts_capabilities("low")

    async def _speak(args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text", "")).strip()
        if not text:
            raise ValueError("text must not be empty")
        kwargs: dict[str, Any] = {
            "text": text,
            "emotion": args.get("emotion") if resolved_caps.supports_native_emotion else None,
            "voice": args.get("voice"),
            "speed": float(args.get("speed", 1.0)),
            "interrupt": bool(args.get("interrupt", False)),
            "wait_done": bool(args.get("wait_done", False)),
            "speech_style": args.get("speech_style", "normal"),
        }
        if resolved_caps.supports_native_emotion and "emotion_intensity" in args:
            raw_int = args.get("emotion_intensity")
            if raw_int is not None:
                try:
                    val = float(raw_int)
                    if val == val and abs(val) != float("inf"):
                        val = max(0.0, min(1.0, val))
                        with contextlib.suppress(TypeError, ValueError):
                            params = inspect.signature(tts.speak).parameters
                            if "emotion_intensity" in params or any(
                                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                            ):
                                kwargs["emotion_intensity"] = val
                except (TypeError, ValueError):
                    pass
        return await tts.speak(**kwargs)

    properties: dict[str, Any] = {
        "text": {"type": "string"},
        "voice": {"type": "string"},
        "speed": {"type": "number", "minimum": 0.5, "maximum": 2.0},
        "interrupt": {"type": "boolean"},
        "wait_done": {"type": "boolean"},
        "speech_style": {
            "type": "string",
            "enum": list(SPEECH_STYLE_IDS),
        },
    }
    if resolved_caps.supports_native_emotion:
        properties["emotion"] = {"type": "string"}
        properties["emotion_intensity"] = {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        }

    speak_params = apply_schema_descriptions(
        "tts_speak",
        {
            "type": "object",
            "properties": properties,
            "required": ["text"],
        },
    )
    registry.register(
        ToolDefinition(
            name="tts_speak",
            description=build_tts_speak_tool_description(resolved_caps),
            parameters=speak_params,
        ),
        _speak,
    )

    async def _stop(args: dict[str, Any]) -> dict[str, Any]:
        return await tts.stop(fade_ms=int(args.get("fade_ms", 120)))

    registry.register(
        _tool_definition(
            "tts_stop",
            parameters={
                "type": "object",
                "properties": {
                    "fade_ms": {"type": "integer", "minimum": 0, "maximum": 10000},
                },
            },
        ),
        _stop,
    )

    async def _status(_args: dict[str, Any]) -> dict[str, Any]:
        return await tts.get_status()

    registry.register(
        _tool_definition(
            "tts_get_status",
            parameters={"type": "object", "properties": {}},
        ),
        _status,
    )


def _register_memory_tools(
    registry: ToolRegistry,
    memory: MemoryConsolidationBackend,
) -> None:
    async def _get_pending(args: dict[str, Any]) -> dict[str, Any]:
        preset_id = str(args.get("preset_id", "")).strip()
        if not preset_id:
            raise ValueError("preset_id must not be empty")
        return await memory.get_pending_short_term(
            preset_id=preset_id,
            limit=int(args.get("limit", 50)),
        )

    registry.register(
        _tool_definition(
            "memory_get_pending_short_term",
            parameters={
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["preset_id"],
            },
        ),
        _get_pending,
    )

    async def _commit_long_term(args: dict[str, Any]) -> dict[str, Any]:
        preset_id = str(args.get("preset_id", "")).strip()
        if not preset_id:
            raise ValueError("preset_id must not be empty")
        facts = args.get("facts")
        if not isinstance(facts, list):
            raise ValueError("facts must be a list of objects")
        return await memory.commit_long_term(
            preset_id=preset_id,
            facts=facts,
            viewer_updates=args.get("viewer_updates"),
            mark_consolidated_ids=args.get("mark_consolidated_ids"),
            vault_id=(
                str(args.get("vault_id")).strip()
                if args.get("vault_id") is not None and str(args.get("vault_id")).strip()
                else None
            ),
        )

    registry.register(
        _tool_definition(
            "memory_commit_long_term",
            parameters={
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string"},
                    "facts": {"type": "array", "items": {"type": "object"}},
                    "viewer_updates": {"type": "array", "items": {"type": "object"}},
                    "mark_consolidated_ids": {"type": "array", "items": {"type": "string"}},
                    "vault_id": {"type": "string"},
                },
                "required": ["preset_id", "facts"],
            },
        ),
        _commit_long_term,
    )

    async def _search(args: dict[str, Any]) -> dict[str, Any]:
        vault_id = str(args.get("vault_id", "")).strip()
        query = str(args.get("query", "")).strip()
        if not vault_id:
            raise ValueError("vault_id must not be empty")
        if not query:
            raise ValueError("query must not be empty")
        return await memory.search_memory(
            vault_id=vault_id,
            query=query,
            top_k=int(args.get("top_k", 5)),
        )

    registry.register(
        _tool_definition(
            "memory_search",
            parameters={
                "type": "object",
                "properties": {
                    "vault_id": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["vault_id", "query"],
            },
        ),
        _search,
    )

    async def _search_short_term(args: dict[str, Any]) -> dict[str, Any]:
        preset_id = str(args.get("preset_id", "")).strip()
        if not preset_id:
            raise ValueError("preset_id must not be empty")
        raw_limit = args.get("limit", 10)
        raw_window = args.get("context_window", 2)
        return await memory.search_short_term(
            preset_id=preset_id,
            query=None if args.get("query") is None else str(args.get("query")),
            speaker=None if args.get("speaker") is None else str(args.get("speaker")),
            user_id=None if args.get("user_id") is None else str(args.get("user_id")),
            platform=None if args.get("platform") is None else str(args.get("platform")),
            limit=10 if raw_limit is None else int(raw_limit),
            context_window=2 if raw_window is None else int(raw_window),
        )

    registry.register(
        _tool_definition(
            "memory_search_short_term",
            parameters={
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string"},
                    "query": {"type": "string"},
                    "speaker": {"type": "string"},
                    "user_id": {"type": "string"},
                    "platform": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                    "context_window": {"type": "integer", "minimum": 0, "maximum": 5},
                },
                "required": ["preset_id"],
            },
        ),
        _search_short_term,
    )

    async def _get_viewer_context(args: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, str] = {}
        for field in ("preset_id", "vault_id", "platform", "user_id"):
            value = str(args.get(field, "")).strip()
            if not value:
                raise ValueError(f"{field} must not be empty")
            cleaned[field] = value
        raw_limit = args.get("short_term_limit", 6)
        return await memory.get_viewer_context(
            preset_id=cleaned["preset_id"],
            vault_id=cleaned["vault_id"],
            platform=cleaned["platform"],
            user_id=cleaned["user_id"],
            short_term_limit=6 if raw_limit is None else int(raw_limit),
        )

    registry.register(
        _tool_definition(
            "memory_get_viewer_context",
            parameters={
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string"},
                    "vault_id": {"type": "string"},
                    "platform": {"type": "string"},
                    "user_id": {"type": "string"},
                    "short_term_limit": {"type": "integer", "minimum": 1, "maximum": 30},
                },
                "required": ["preset_id", "vault_id", "platform", "user_id"],
            },
        ),
        _get_viewer_context,
    )


def build_default_stage_tools(
    vts_backend: VTSBackend | None = None,
    tts_backend: TTSBackend | None = None,
    memory_backend: MemoryConsolidationBackend | None = None,
    *,
    tts_tier: TTSTier = "low",
    tts_capabilities: TTSCapabilities | None = None,
    allowed_vts_expressions: Sequence[PresetExpressionBinding] | None = None,
    on_toggle_hotkey_triggered: Callable[[PresetExpressionBinding], Any] | None = None,
) -> ToolRegistry:
    """Build an in-process ``ToolRegistry`` wired to provided backend protocols."""
    resolved_caps = (
        tts_capabilities if tts_capabilities is not None else get_tts_capabilities(tts_tier)
    )
    registry = ToolRegistry()
    if vts_backend is not None:
        _register_vts_tools(
            registry,
            vts_backend,
            allowed_vts_expressions=allowed_vts_expressions,
            on_toggle_hotkey_triggered=on_toggle_hotkey_triggered,
        )
    if tts_backend is not None:
        _register_tts_tools(registry, tts_backend, resolved_caps)
    if memory_backend is not None:
        _register_memory_tools(registry, memory_backend)
    return registry


async def _emit_tool_event(
    callback: Callable[[ToolEvent], Any] | None,
    event: ToolEvent,
) -> None:
    if callback is None:
        return
    outcome = callback(event)
    if inspect.isawaitable(outcome):
        await outcome


class LiveAgent:
    """Stateless single-turn tool-calling agent loop.

    Conversation memory is owned externally (in ``memory/``) and passed per turn
    via ``short_term_context`` and ``rag_context``.
    """

    def __init__(
        self,
        client: DirectLLMClient,
        registry: ToolRegistry | None = None,
        *,
        default_temperature: float = 0.7,
        default_max_tokens: int = 1024,
        tool_timeout_seconds: float = 15.0,
        turn_timeout_seconds: float | None = 60.0,
        tts_tier: TTSTier = "low",
        tts_capabilities: TTSCapabilities | None = None,
        allowed_vts_expressions: Sequence[PresetExpressionBinding] | None = None,
    ) -> None:
        self._client = client
        self._registry = registry if registry is not None else ToolRegistry()
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._tool_timeout_seconds = tool_timeout_seconds
        self._turn_timeout_seconds = turn_timeout_seconds
        self._tts_capabilities = (
            tts_capabilities if tts_capabilities is not None else get_tts_capabilities(tts_tier)
        )
        self._allowed_vts_expressions: list[PresetExpressionBinding] | None = (
            list(allowed_vts_expressions) if allowed_vts_expressions is not None else None
        )

    @property
    def tts_capabilities(self) -> TTSCapabilities:
        return self._tts_capabilities

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    async def run_turn(
        self,
        event_or_prompt: StreamEvent | str,
        *,
        system_prompt: str,
        short_term_context: str = "",
        rag_context: str = "",
        avatar_state_context: str = "",
        max_tool_rounds: int = 4,
        on_tool_event: Callable[[ToolEvent], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        model_override: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        on_text_delta: Callable[[str], Any] | None = None,
        time_context: str = "",
        fallback_lines: Sequence[str] | None = None,
    ) -> AgentTurnResult:
        """Execute a single bounded tool-calling turn.

        When ``on_text_delta`` is given and the client supports ``stream()``, every round is
        streamed and visible text deltas are forwarded as they arrive (tool rounds still work
        as before). If streaming fails before any delta arrived, that round is retried once
        with the non-streaming ``complete()``.
        """
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be >= 1")

        effective_timeout = (
            self._turn_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        effective_temp = self._default_temperature if temperature is None else temperature
        effective_max_tokens = self._default_max_tokens if max_tokens is None else max_tokens

        base_system = system_prompt.strip()
        tts_guidance = format_tts_prompt_guidance(self._tts_capabilities)
        static_parts = [p for p in (base_system, tts_guidance) if p]
        if self._allowed_vts_expressions is not None:
            static_parts.append(format_preset_expressions_prompt(self._allowed_vts_expressions))
        static_system = "\n\n".join(static_parts)
        dynamic_context = _compose_dynamic_context(
            rag_context=rag_context,
            short_term_context=short_term_context,
            avatar_state_context=avatar_state_context,
            time_context=time_context,
        )
        event_prompt = _format_event_prompt(event_or_prompt)
        user_prompt = f"{dynamic_context}\n\n{event_prompt}" if dynamic_context else event_prompt

        messages: list[LLMMessage] = []
        if static_system:
            messages.append(LLMMessage(role="system", content=static_system))
        messages.append(LLMMessage(role="user", content=user_prompt))

        tool_events: list[ToolEvent] = []
        total_usage: dict[str, int] = {}
        last_text = ""
        rounds_used = 0
        streamed_parts: list[str] = []
        stream_fn = getattr(self._client, "stream", None) if on_text_delta is not None else None
        use_stream = callable(stream_fn)

        def _streamed() -> str:
            return "".join(streamed_parts)

        def _spoken_or(fallback: str) -> str:
            streamed = _streamed()
            return streamed if streamed else fallback

        async def _request_round(tool_defs: list[ToolDefinition]) -> Any:
            request_kwargs: dict[str, Any] = {
                "tools": tool_defs or None,
                "task": "chat",
                "model_override": model_override,
                "temperature": effective_temp,
                "max_tokens": effective_max_tokens,
            }
            if not use_stream or on_text_delta is None:
                return await self._client.complete(messages, **request_kwargs)

            round_deltas = 0

            async def _forward(piece: str) -> None:
                nonlocal round_deltas
                if not piece:
                    return
                round_deltas += 1
                streamed_parts.append(piece)
                outcome = on_text_delta(piece)
                if inspect.isawaitable(outcome):
                    await outcome

            try:
                return await stream_fn(messages, on_text_delta=_forward, **request_kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if round_deltas or (cancel_event is not None and cancel_event.is_set()):
                    # Partial text already spoken, or the turn is being cancelled: no retry.
                    raise
                logger.warning(
                    "LLM streaming failed before any text arrived; retrying this round "
                    "without streaming: %s",
                    f"{type(exc).__name__}: {exc}",
                )
            response = await self._client.complete(messages, **request_kwargs)
            if response.text:
                await _forward(response.text)
            return response

        async def _execute_loop() -> AgentTurnResult:
            nonlocal last_text, rounds_used
            tool_defs = self._registry.list_definitions()
            last_finish_reason: str | None = None

            for round_idx in range(1, max_tool_rounds + 1):
                if cancel_event is not None and cancel_event.is_set():
                    return AgentTurnResult(
                        text=_spoken_or(last_text),
                        tool_events=tool_events,
                        rounds_used=rounds_used,
                        cancelled=True,
                        usage=total_usage,
                        finish_reason="cancelled",
                        streamed_text=_streamed(),
                    )

                response = await _request_round(tool_defs)
                rounds_used = round_idx
                _accumulate_usage(total_usage, response.usage)
                last_finish_reason = response.finish_reason
                if response.text:
                    last_text = response.text

                if not response.tool_calls:
                    return AgentTurnResult(
                        text=_spoken_or(response.text),
                        tool_events=tool_events,
                        rounds_used=rounds_used,
                        reached_max_rounds=False,
                        usage=total_usage,
                        finish_reason=response.finish_reason,
                        streamed_text=_streamed(),
                    )

                messages.append(
                    LLMMessage(
                        role="assistant",
                        content=response.text,
                        tool_calls=response.tool_calls,
                        thinking_blocks=response.thinking_blocks,
                        reasoning_content=response.reasoning_content,
                    )
                )

                for tc in response.tool_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        return AgentTurnResult(
                            text=_spoken_or(last_text),
                            tool_events=tool_events,
                            rounds_used=rounds_used,
                            cancelled=True,
                            usage=total_usage,
                            finish_reason="cancelled",
                            streamed_text=_streamed(),
                        )

                    started = time.perf_counter()
                    if tc.argument_error:
                        payload: Any = {"ok": False, "error": tc.argument_error}
                        tool_event = ToolEvent(
                            call_id=tc.id,
                            name=tc.name,
                            arguments=tc.arguments,
                            result=payload,
                            ok=False,
                            error=tc.argument_error,
                            duration_ms=0.0,
                        )
                    else:
                        try:
                            result = await asyncio.wait_for(
                                self._registry.invoke(tc.name, tc.arguments),
                                timeout=self._tool_timeout_seconds,
                            )
                            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                            payload = result
                            tool_event = ToolEvent(
                                call_id=tc.id,
                                name=tc.name,
                                arguments=tc.arguments,
                                result=result,
                                ok=True,
                                duration_ms=elapsed_ms,
                            )
                        except TimeoutError:
                            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                            err = (
                                f"Tool '{tc.name}' timed out after "
                                f"{self._tool_timeout_seconds:.1f}s"
                            )
                            logger.warning("%s", err)
                            payload = {"ok": False, "error": err}
                            tool_event = ToolEvent(
                                call_id=tc.id,
                                name=tc.name,
                                arguments=tc.arguments,
                                result=payload,
                                ok=False,
                                error=err,
                                duration_ms=elapsed_ms,
                            )
                        except Exception as exc:
                            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                            err = f"{type(exc).__name__}: {exc}"
                            logger.warning("Tool '%s' failed: %s", tc.name, err)
                            payload = {"ok": False, "error": err}
                            tool_event = ToolEvent(
                                call_id=tc.id,
                                name=tc.name,
                                arguments=tc.arguments,
                                result=payload,
                                ok=False,
                                error=err,
                                duration_ms=elapsed_ms,
                            )

                    tool_events.append(tool_event)
                    await _emit_tool_event(on_tool_event, tool_event)
                    messages.append(
                        LLMMessage(
                            role="tool",
                            content=_serialize_tool_result(payload),
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )

            logger.info(
                "LiveAgent reached max_tool_rounds=%d without final text turn",
                max_tool_rounds,
            )
            return AgentTurnResult(
                text=_spoken_or(
                    last_text
                    or pick_fallback_line(fallback_lines, _DEFAULT_MAX_ROUNDS_FALLBACK)
                ),
                tool_events=tool_events,
                rounds_used=rounds_used,
                reached_max_rounds=True,
                usage=total_usage,
                finish_reason=last_finish_reason or "max_tool_rounds",
                streamed_text=_streamed(),
            )

        try:
            if effective_timeout is not None and effective_timeout > 0:
                return await asyncio.wait_for(_execute_loop(), timeout=effective_timeout)
            return await _execute_loop()
        except TimeoutError:
            logger.warning("LiveAgent turn timed out after %.1fs", effective_timeout)
            return AgentTurnResult(
                text=_spoken_or(
                    last_text or pick_fallback_line(fallback_lines, _DEFAULT_TIMEOUT_FALLBACK)
                ),
                tool_events=tool_events,
                rounds_used=rounds_used,
                timed_out=True,
                usage=total_usage,
                finish_reason="timeout",
                streamed_text=_streamed(),
            )


__all__ = [
    "AgentTurnResult",
    "LiveAgent",
    "ToolEvent",
    "ToolHandler",
    "ToolRegistry",
    "build_default_stage_tools",
    "format_audio_events",
    "format_vocal_emotion",
    "pick_fallback_line",
]
