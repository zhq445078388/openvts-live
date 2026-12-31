"""Always-on MCP server built on the official ``mcp`` 2.x ``MCPServer`` SDK.

Supports in-process calls, Streamable HTTP ASGI hosting, and ``stdio`` transport.
All logging is strictly bound to ``sys.stderr``; zero ``print()`` calls exist here.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field
from starlette.applications import Starlette

from openvts_live.logging_setup import configure_logging, get_logger
from openvts_live.mcp_server.admin_providers import (
    ConfigAdminBackend,
    StubConfigAdminBackend,
    StubWorkspaceAssetBackend,
    WorkspaceAssetBackend,
)
from openvts_live.mcp_server.protocols import (
    MemoryConsolidationBackend,
    PersonaEditProvider,
    StubMemoryBackend,
    StubPersonaEditProvider,
    StubTTSBackend,
    StubVTSBackend,
    TTSBackend,
    VTSBackend,
)
from openvts_live.mcp_server.tool_docs import (
    MCP_SERVER_INSTRUCTIONS,
    MCP_TOOL_NAMES,
    get_parameter_description,
    get_tool_description,
)
from openvts_live.models.config import LLMProtocol, MCPConfig, ThinkingEffort
from openvts_live.models.vts import ActionName, EmotionName
from openvts_live.tts.capabilities import (
    TTSTier,
    build_tts_speak_tool_description,
    get_tts_capabilities,
    resolve_effective_tts_capabilities,
)
from openvts_live.tts.speech_style import SpeechStyle

logger = get_logger("mcp_server")

EaseCurve = Literal["linear", "ease_in", "ease_out", "ease_in_out"]
tool_desc = get_tool_description
param_desc = get_parameter_description


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


def _admin_error(exc: Exception) -> dict[str, Any]:
    return {
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }


def _admin_call(func: Any, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Surface actionable admin validation errors as structured MCP results."""
    try:
        return func(*args, **kwargs)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        return _admin_error(exc)


async def _admin_call_async(func: Any, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Async counterpart of _admin_call for network admin operations."""
    try:
        return await func(*args, **kwargs)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        return _admin_error(exc)


def create_mcp_server(
    vts_backend: VTSBackend | None = None,
    tts_backend: TTSBackend | None = None,
    memory_backend: MemoryConsolidationBackend | None = None,
    persona_backend: PersonaEditProvider | None = None,
    config_backend: ConfigAdminBackend | None = None,
    workspace_backend: WorkspaceAssetBackend | None = None,
    config: MCPConfig | None = None,
    *,
    tts_tier: TTSTier = "low",
) -> MCPServer:
    """Create and configure the OpenVTS-Live ``MCPServer`` instance."""
    cfg = config if config is not None else MCPConfig()
    vts: VTSBackend = vts_backend if vts_backend is not None else StubVTSBackend()
    tts: TTSBackend = tts_backend if tts_backend is not None else StubTTSBackend()
    tts_caps = resolve_effective_tts_capabilities(
        get_tts_capabilities(tts_tier),
        synthesizer=getattr(tts, "_synthesizer", None),
        voice_profile=getattr(tts, "_voice_profile", None),
    )
    memory: MemoryConsolidationBackend = (
        memory_backend if memory_backend is not None else StubMemoryBackend()
    )
    persona: PersonaEditProvider = (
        persona_backend if persona_backend is not None else StubPersonaEditProvider()
    )
    config_admin: ConfigAdminBackend = (
        config_backend if config_backend is not None else StubConfigAdminBackend()
    )
    workspace: WorkspaceAssetBackend = (
        workspace_backend if workspace_backend is not None else StubWorkspaceAssetBackend()
    )

    server = MCPServer(
        name=cfg.server_name,
        title="OpenVTS-Live MCP Server",
        description=MCP_SERVER_INSTRUCTIONS.splitlines()[0],
        instructions=MCP_SERVER_INSTRUCTIONS,
    )

    @server.resource(
        "vts://state",
        name="vts_state",
        title="VTube Studio State",
        description="JSON snapshot of current VTS connection, model, emotion, hotkeys, parameters.",
        mime_type="application/json",
    )
    async def read_vts_state() -> str:
        snapshot = await vts.get_state()
        return json.dumps(snapshot.model_dump(mode="json"), ensure_ascii=False)

    # ------------------------------------------------------------------
    # VTS Tools (7)
    # ------------------------------------------------------------------

    @server.tool(
        name="vts_get_state",
        description=tool_desc("vts_get_state"),
    )
    async def vts_get_state() -> dict[str, Any]:
        snapshot = await vts.get_state()
        return snapshot.model_dump(mode="json")

    @server.tool(
        name="vts_set_emotion",
        description=tool_desc("vts_set_emotion"),
    )
    async def vts_set_emotion(
        emotion: Annotated[
            EmotionName,
            Field(description=param_desc("vts_set_emotion", "emotion")),
        ],
        intensity: Annotated[
            float,
            Field(ge=0.0, le=1.0, description=param_desc("vts_set_emotion", "intensity")),
        ] = 0.8,
        duration: Annotated[
            float | None,
            Field(
                ge=0.0,
                le=300.0,
                description=param_desc("vts_set_emotion", "duration"),
            ),
        ] = None,
    ) -> dict[str, Any]:
        return await vts.set_emotion(emotion=emotion, intensity=intensity, duration=duration)

    @server.tool(
        name="vts_perform_action",
        description=tool_desc("vts_perform_action"),
    )
    async def vts_perform_action(
        action: Annotated[
            ActionName,
            Field(description=param_desc("vts_perform_action", "action")),
        ],
        intensity: Annotated[
            float,
            Field(ge=0.0, le=1.0, description=param_desc("vts_perform_action", "intensity")),
        ] = 0.7,
        duration: Annotated[
            float | None,
            Field(
                ge=0.0,
                le=60.0,
                description=param_desc("vts_perform_action", "duration"),
            ),
        ] = None,
        repeat: Annotated[
            int,
            Field(ge=1, le=20, description=param_desc("vts_perform_action", "repeat")),
        ] = 1,
        hold: Annotated[
            bool,
            Field(description=param_desc("vts_perform_action", "hold")),
        ] = False,
        clear_previous: Annotated[
            bool,
            Field(description=param_desc("vts_perform_action", "clear_previous")),
        ] = False,
    ) -> dict[str, Any]:
        return await vts.perform_action(
            action=action,
            intensity=intensity,
            duration=duration,
            repeat=repeat,
            hold=hold,
            clear_previous=clear_previous,
        )

    @server.tool(
        name="vts_set_parameters",
        description=tool_desc("vts_set_parameters"),
    )
    async def vts_set_parameters(
        params: Annotated[
            dict[str, float],
            Field(description=param_desc("vts_set_parameters", "params")),
        ],
        duration: Annotated[
            float,
            Field(
                ge=0.0,
                le=60.0,
                description=param_desc("vts_set_parameters", "duration"),
            ),
        ] = 0.4,
        hold: Annotated[
            float,
            Field(
                ge=0.0,
                le=300.0,
                description=param_desc("vts_set_parameters", "hold"),
            ),
        ] = 3.0,
        ease: Annotated[
            EaseCurve,
            Field(description=param_desc("vts_set_parameters", "ease")),
        ] = "ease_in_out",
    ) -> dict[str, Any]:
        if not params:
            raise ValueError("params must contain at least one parameter")
        return await vts.set_parameters(params=params, duration=duration, hold=hold, ease=ease)

    @server.tool(
        name="vts_list_parameters",
        description=tool_desc("vts_list_parameters"),
    )
    async def vts_list_parameters(
        include_custom: Annotated[
            bool,
            Field(description=param_desc("vts_list_parameters", "include_custom")),
        ] = True,
    ) -> dict[str, Any]:
        specs = await vts.list_parameters(include_custom=include_custom)
        return {
            "parameters": [spec.model_dump(mode="json") for spec in specs],
            "count": len(specs),
            "include_custom": include_custom,
        }

    @server.tool(
        name="vts_trigger_hotkey",
        description=tool_desc("vts_trigger_hotkey"),
    )
    async def vts_trigger_hotkey(
        hotkey_id_or_name: Annotated[
            str,
            Field(description=param_desc("vts_trigger_hotkey", "hotkey_id_or_name")),
        ],
    ) -> dict[str, Any]:
        cleaned = _require_non_empty(hotkey_id_or_name, "hotkey_id_or_name")
        return await vts.trigger_hotkey(hotkey_id_or_name=cleaned)

    @server.tool(
        name="vts_move_model",
        description=tool_desc("vts_move_model"),
    )
    async def vts_move_model(
        x: Annotated[
            float | None,
            Field(description=param_desc("vts_move_model", "x")),
        ] = None,
        y: Annotated[
            float | None,
            Field(description=param_desc("vts_move_model", "y")),
        ] = None,
        rotation: Annotated[
            float | None,
            Field(
                ge=-360.0,
                le=360.0,
                description=param_desc("vts_move_model", "rotation"),
            ),
        ] = None,
        size: Annotated[
            float | None,
            Field(
                ge=-100.0,
                le=100.0,
                description=param_desc("vts_move_model", "size"),
            ),
        ] = None,
        duration: Annotated[
            float,
            Field(
                ge=0.0,
                le=60.0,
                description=param_desc("vts_move_model", "duration"),
            ),
        ] = 0.5,
        relative: Annotated[
            bool,
            Field(description=param_desc("vts_move_model", "relative")),
        ] = True,
    ) -> dict[str, Any]:
        return await vts.move_model(
            x=x,
            y=y,
            rotation=rotation,
            size=size,
            duration=duration,
            relative=relative,
        )

    # ------------------------------------------------------------------
    # TTS Tools (3)
    # ------------------------------------------------------------------

    async def _invoke_tts_speak(
        *,
        text: str,
        voice: str | None,
        speed: float,
        interrupt: bool,
        wait_done: bool,
        speech_style: SpeechStyle,
        emotion: str | None = None,
        emotion_intensity: float | None = None,
    ) -> dict[str, Any]:
        cleaned = _require_non_empty(text, "text")
        speak_kwargs: dict[str, Any] = {
            "text": cleaned,
            "emotion": emotion if tts_caps.supports_native_emotion else None,
            "voice": voice,
            "speed": speed,
            "interrupt": interrupt,
            "wait_done": wait_done,
            "speech_style": speech_style,
        }
        if tts_caps.supports_native_emotion and emotion_intensity is not None:
            from openvts_live.tts.cosyvoice_prosody import clamp_emotion_intensity

            speak_kwargs["emotion_intensity"] = clamp_emotion_intensity(emotion_intensity)
        return await tts.speak(**speak_kwargs)

    if tts_caps.supports_native_emotion:

        @server.tool(
            name="tts_speak",
            description=build_tts_speak_tool_description(tts_caps),
        )
        async def tts_speak(
            text: Annotated[
                str,
                Field(description=param_desc("tts_speak", "text")),
            ],
            emotion: Annotated[
                str | None,
                Field(description=param_desc("tts_speak", "emotion")),
            ] = None,
            voice: Annotated[
                str | None,
                Field(description=param_desc("tts_speak", "voice")),
            ] = None,
            speed: Annotated[
                float,
                Field(
                    ge=0.5,
                    le=2.0,
                    description=param_desc("tts_speak", "speed"),
                ),
            ] = 1.0,
            interrupt: Annotated[
                bool,
                Field(description=param_desc("tts_speak", "interrupt")),
            ] = False,
            wait_done: Annotated[
                bool,
                Field(description=param_desc("tts_speak", "wait_done")),
            ] = False,
            speech_style: Annotated[
                SpeechStyle,
                Field(description=param_desc("tts_speak", "speech_style")),
            ] = "normal",
            emotion_intensity: Annotated[
                float | None,
                Field(
                    ge=0.0,
                    le=1.0,
                    description=param_desc("tts_speak", "emotion_intensity"),
                ),
            ] = None,
        ) -> dict[str, Any]:
            return await _invoke_tts_speak(
                text=text,
                emotion=emotion,
                voice=voice,
                speed=speed,
                interrupt=interrupt,
                wait_done=wait_done,
                speech_style=speech_style,
                emotion_intensity=emotion_intensity,
            )

    else:

        @server.tool(
            name="tts_speak",
            description=build_tts_speak_tool_description(tts_caps),
        )
        async def tts_speak(
            text: Annotated[
                str,
                Field(description=param_desc("tts_speak", "text")),
            ],
            voice: Annotated[
                str | None,
                Field(description=param_desc("tts_speak", "voice")),
            ] = None,
            speed: Annotated[
                float,
                Field(
                    ge=0.5,
                    le=2.0,
                    description=param_desc("tts_speak", "speed"),
                ),
            ] = 1.0,
            interrupt: Annotated[
                bool,
                Field(description=param_desc("tts_speak", "interrupt")),
            ] = False,
            wait_done: Annotated[
                bool,
                Field(description=param_desc("tts_speak", "wait_done")),
            ] = False,
            speech_style: Annotated[
                SpeechStyle,
                Field(description=param_desc("tts_speak", "speech_style")),
            ] = "normal",
        ) -> dict[str, Any]:
            return await _invoke_tts_speak(
                text=text,
                voice=voice,
                speed=speed,
                interrupt=interrupt,
                wait_done=wait_done,
                speech_style=speech_style,
            )

    @server.tool(
        name="tts_stop",
        description=tool_desc("tts_stop"),
    )
    async def tts_stop(
        fade_ms: Annotated[
            int,
            Field(
                ge=0,
                le=10_000,
                description=param_desc("tts_stop", "fade_ms"),
            ),
        ] = 120,
    ) -> dict[str, Any]:
        return await tts.stop(fade_ms=fade_ms)

    @server.tool(
        name="tts_get_status",
        description=tool_desc("tts_get_status"),
    )
    async def tts_get_status() -> dict[str, Any]:
        return await tts.get_status()

    # ------------------------------------------------------------------
    # Offline Memory Consolidation & Query Tools (5)
    # ------------------------------------------------------------------

    @server.tool(
        name="memory_get_pending_short_term",
        description=tool_desc("memory_get_pending_short_term"),
    )
    async def memory_get_pending_short_term(
        preset_id: Annotated[
            str,
            Field(
                description=param_desc(
                    "memory_get_pending_short_term",
                    "preset_id",
                )
            ),
        ],
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=500,
                description=param_desc("memory_get_pending_short_term", "limit"),
            ),
        ] = 50,
    ) -> dict[str, Any]:
        cleaned = _require_non_empty(preset_id, "preset_id")
        return await memory.get_pending_short_term(preset_id=cleaned, limit=limit)

    @server.tool(
        name="memory_commit_long_term",
        description=tool_desc("memory_commit_long_term"),
    )
    async def memory_commit_long_term(
        preset_id: Annotated[
            str,
            Field(description=param_desc("memory_commit_long_term", "preset_id")),
        ],
        facts: Annotated[
            list[dict[str, Any]],
            Field(description=param_desc("memory_commit_long_term", "facts")),
        ],
        viewer_updates: Annotated[
            list[dict[str, Any]] | None,
            Field(description=param_desc("memory_commit_long_term", "viewer_updates")),
        ] = None,
        mark_consolidated_ids: Annotated[
            list[str] | None,
            Field(
                description=param_desc(
                    "memory_commit_long_term",
                    "mark_consolidated_ids",
                )
            ),
        ] = None,
        vault_id: Annotated[
            str | None,
            Field(description=param_desc("memory_commit_long_term", "vault_id")),
        ] = None,
    ) -> dict[str, Any]:
        cleaned = _require_non_empty(preset_id, "preset_id")
        cleaned_vault = (
            _require_non_empty(vault_id, "vault_id") if vault_id is not None else None
        )
        return await memory.commit_long_term(
            preset_id=cleaned,
            facts=facts,
            viewer_updates=viewer_updates,
            mark_consolidated_ids=mark_consolidated_ids,
            vault_id=cleaned_vault,
        )

    @server.tool(
        name="memory_search",
        description=tool_desc("memory_search"),
    )
    async def memory_search(
        vault_id: Annotated[
            str,
            Field(description=param_desc("memory_search", "vault_id")),
        ],
        query: Annotated[
            str,
            Field(description=param_desc("memory_search", "query")),
        ],
        top_k: Annotated[
            int,
            Field(
                ge=1,
                le=50,
                description=param_desc("memory_search", "top_k"),
            ),
        ] = 5,
    ) -> dict[str, Any]:
        cleaned_vault = _require_non_empty(vault_id, "vault_id")
        cleaned_query = _require_non_empty(query, "query")
        return await memory.search_memory(vault_id=cleaned_vault, query=cleaned_query, top_k=top_k)

    @server.tool(
        name="memory_search_short_term",
        description=tool_desc("memory_search_short_term"),
    )
    async def memory_search_short_term(
        preset_id: Annotated[
            str,
            Field(description=param_desc("memory_search_short_term", "preset_id")),
        ],
        query: Annotated[
            str | None,
            Field(description=param_desc("memory_search_short_term", "query")),
        ] = None,
        speaker: Annotated[
            str | None,
            Field(description=param_desc("memory_search_short_term", "speaker")),
        ] = None,
        user_id: Annotated[
            str | None,
            Field(description=param_desc("memory_search_short_term", "user_id")),
        ] = None,
        platform: Annotated[
            str | None,
            Field(description=param_desc("memory_search_short_term", "platform")),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=30,
                description=param_desc("memory_search_short_term", "limit"),
            ),
        ] = 10,
        context_window: Annotated[
            int,
            Field(
                ge=0,
                le=5,
                description=param_desc("memory_search_short_term", "context_window"),
            ),
        ] = 2,
    ) -> dict[str, Any]:
        cleaned_preset = _require_non_empty(preset_id, "preset_id")
        return await memory.search_short_term(
            preset_id=cleaned_preset,
            query=query,
            speaker=speaker,
            user_id=user_id,
            platform=platform,
            limit=limit,
            context_window=context_window,
        )

    @server.tool(
        name="memory_get_viewer_context",
        description=tool_desc("memory_get_viewer_context"),
    )
    async def memory_get_viewer_context(
        preset_id: Annotated[
            str,
            Field(description=param_desc("memory_get_viewer_context", "preset_id")),
        ],
        vault_id: Annotated[
            str,
            Field(description=param_desc("memory_get_viewer_context", "vault_id")),
        ],
        platform: Annotated[
            str,
            Field(description=param_desc("memory_get_viewer_context", "platform")),
        ],
        user_id: Annotated[
            str,
            Field(description=param_desc("memory_get_viewer_context", "user_id")),
        ],
        short_term_limit: Annotated[
            int,
            Field(
                ge=1,
                le=30,
                description=param_desc(
                    "memory_get_viewer_context",
                    "short_term_limit",
                ),
            ),
        ] = 6,
    ) -> dict[str, Any]:
        cleaned_preset = _require_non_empty(preset_id, "preset_id")
        cleaned_vault = _require_non_empty(vault_id, "vault_id")
        cleaned_platform = _require_non_empty(platform, "platform")
        cleaned_user = _require_non_empty(user_id, "user_id")
        return await memory.get_viewer_context(
            preset_id=cleaned_preset,
            vault_id=cleaned_vault,
            platform=cleaned_platform,
            user_id=cleaned_user,
            short_term_limit=short_term_limit,
        )

    # ------------------------------------------------------------------
    # LLM Config Admin Tools (3)
    # ------------------------------------------------------------------

    @server.tool(name="config_get_llm", description=tool_desc("config_get_llm"))
    async def config_get_llm() -> dict[str, Any]:
        return _admin_call(config_admin.get_llm_config)

    @server.tool(name="config_update_llm", description=tool_desc("config_update_llm"))
    async def config_update_llm(
        provider_id: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "provider_id")),
        ] = None,
        protocol: Annotated[
            LLMProtocol | None,
            Field(description=param_desc("config_update_llm", "protocol")),
        ] = None,
        base_url: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "base_url")),
        ] = None,
        api_key: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "api_key")),
        ] = None,
        chat_model: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "chat_model")),
        ] = None,
        chat_thinking_effort: Annotated[
            ThinkingEffort | None,
            Field(description=param_desc("config_update_llm", "chat_thinking_effort")),
        ] = None,
        role_model: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "role_model")),
        ] = None,
        role_thinking_effort: Annotated[
            ThinkingEffort | None,
            Field(description=param_desc("config_update_llm", "role_thinking_effort")),
        ] = None,
        consolidation_model: Annotated[
            str | None,
            Field(description=param_desc("config_update_llm", "consolidation_model")),
        ] = None,
        consolidation_thinking_effort: Annotated[
            ThinkingEffort | None,
            Field(
                description=param_desc(
                    "config_update_llm",
                    "consolidation_thinking_effort",
                )
            ),
        ] = None,
    ) -> dict[str, Any]:
        return _admin_call(
            config_admin.update_llm_config,
            provider_id=provider_id,
            protocol=protocol,
            base_url=base_url,
            api_key=api_key,
            chat_model=chat_model,
            chat_thinking_effort=chat_thinking_effort,
            role_model=role_model,
            role_thinking_effort=role_thinking_effort,
            consolidation_model=consolidation_model,
            consolidation_thinking_effort=consolidation_thinking_effort,
        )

    @server.tool(name="config_test_llm", description=tool_desc("config_test_llm"))
    async def config_test_llm(
        provider_id: Annotated[
            str | None,
            Field(description=param_desc("config_test_llm", "provider_id")),
        ] = None,
        protocol: Annotated[
            LLMProtocol | None,
            Field(description=param_desc("config_test_llm", "protocol")),
        ] = None,
        base_url: Annotated[
            str | None,
            Field(description=param_desc("config_test_llm", "base_url")),
        ] = None,
        api_key: Annotated[
            str | None,
            Field(description=param_desc("config_test_llm", "api_key")),
        ] = None,
        chat_model: Annotated[
            str | None,
            Field(description=param_desc("config_test_llm", "chat_model")),
        ] = None,
        timeout_seconds: Annotated[
            float,
            Field(
                ge=1.0,
                le=120.0,
                description=param_desc("config_test_llm", "timeout_seconds"),
            ),
        ] = 10.0,
    ) -> dict[str, Any]:
        return await _admin_call_async(
            config_admin.test_llm,
            provider_id=provider_id,
            protocol=protocol,
            base_url=base_url,
            api_key=api_key,
            chat_model=chat_model,
            timeout_seconds=timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Preset Tools (5)
    # ------------------------------------------------------------------

    @server.tool(name="preset_list", description=tool_desc("preset_list"))
    async def preset_list() -> dict[str, Any]:
        return _admin_call(workspace.list_presets)

    @server.tool(name="preset_get", description=tool_desc("preset_get"))
    async def preset_get(
        preset_id: Annotated[
            str,
            Field(description=param_desc("preset_get", "preset_id")),
        ],
    ) -> dict[str, Any]:
        return _admin_call(workspace.get_preset, preset_id)

    @server.tool(name="preset_create", description=tool_desc("preset_create"))
    async def preset_create(
        name: Annotated[
            str,
            Field(description=param_desc("preset_create", "name")),
        ],
        persona_id: Annotated[
            str,
            Field(description=param_desc("preset_create", "persona_id")),
        ],
        voice_pack_id: Annotated[
            str,
            Field(description=param_desc("preset_create", "voice_pack_id")),
        ],
        long_term_vault_id: Annotated[
            str | None,
            Field(description=param_desc("preset_create", "long_term_vault_id")),
        ] = None,
        pitch_semitones: Annotated[
            float,
            Field(
                ge=-6.0,
                le=6.0,
                description=param_desc("preset_create", "pitch_semitones"),
            ),
        ] = 0.0,
        speed: Annotated[
            float,
            Field(
                ge=0.5,
                le=2.0,
                description=param_desc("preset_create", "speed"),
            ),
        ] = 1.0,
        notes: Annotated[
            str,
            Field(description=param_desc("preset_create", "notes")),
        ] = "",
        set_active: Annotated[
            bool,
            Field(description=param_desc("preset_create", "set_active")),
        ] = False,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.create_preset,
            name=name,
            persona_id=persona_id,
            voice_pack_id=voice_pack_id,
            long_term_vault_id=long_term_vault_id,
            pitch_semitones=pitch_semitones,
            speed=speed,
            notes=notes,
            set_active=set_active,
        )

    @server.tool(name="preset_update", description=tool_desc("preset_update"))
    async def preset_update(
        preset_id: Annotated[
            str,
            Field(description=param_desc("preset_update", "preset_id")),
        ],
        name: Annotated[
            str | None,
            Field(description=param_desc("preset_update", "name")),
        ] = None,
        persona_id: Annotated[
            str | None,
            Field(description=param_desc("preset_update", "persona_id")),
        ] = None,
        voice_pack_id: Annotated[
            str | None,
            Field(description=param_desc("preset_update", "voice_pack_id")),
        ] = None,
        long_term_vault_id: Annotated[
            str | None,
            Field(description=param_desc("preset_update", "long_term_vault_id")),
        ] = None,
        pitch_semitones: Annotated[
            float | None,
            Field(
                ge=-6.0,
                le=6.0,
                description=param_desc("preset_update", "pitch_semitones"),
            ),
        ] = None,
        speed: Annotated[
            float | None,
            Field(
                ge=0.5,
                le=2.0,
                description=param_desc("preset_update", "speed"),
            ),
        ] = None,
        notes: Annotated[
            str | None,
            Field(description=param_desc("preset_update", "notes")),
        ] = None,
        set_active: Annotated[
            bool | None,
            Field(description=param_desc("preset_update", "set_active")),
        ] = None,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.update_preset,
            preset_id,
            name=name,
            persona_id=persona_id,
            voice_pack_id=voice_pack_id,
            long_term_vault_id=long_term_vault_id,
            pitch_semitones=pitch_semitones,
            speed=speed,
            notes=notes,
            set_active=set_active,
        )

    @server.tool(name="preset_export", description=tool_desc("preset_export"))
    async def preset_export(
        preset_id: Annotated[
            str,
            Field(description=param_desc("preset_export", "preset_id")),
        ],
        include_components: Annotated[
            bool,
            Field(description=param_desc("preset_export", "include_components")),
        ] = True,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.export_preset,
            preset_id,
            include_components=include_components,
        )

    # ------------------------------------------------------------------
    # Persona Tools (4)
    # ------------------------------------------------------------------

    @server.tool(name="persona_list", description=tool_desc("persona_list"))
    async def persona_list() -> dict[str, Any]:
        return _admin_call(workspace.list_personas)

    @server.tool(name="persona_create", description=tool_desc("persona_create"))
    async def persona_create(
        name: Annotated[
            str,
            Field(description=param_desc("persona_create", "name")),
        ],
        traits: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_create", "traits")),
        ] = None,
        habits: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_create", "habits")),
        ] = None,
        boundaries: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_create", "boundaries")),
        ] = None,
        system_prompt: Annotated[
            str,
            Field(description=param_desc("persona_create", "system_prompt")),
        ] = "",
        mbti: Annotated[
            dict[str, Any] | None,
            Field(description=param_desc("persona_create", "mbti")),
        ] = None,
        filter_profanity_and_nsfw: Annotated[
            bool,
            Field(description=param_desc("persona_create", "filter_profanity_and_nsfw")),
        ] = True,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.create_persona,
            name=name,
            traits=traits,
            habits=habits,
            boundaries=boundaries,
            system_prompt=system_prompt,
            mbti=mbti,
            filter_profanity_and_nsfw=filter_profanity_and_nsfw,
        )

    @server.tool(
        name="persona_get_draft",
        description=tool_desc("persona_get_draft"),
    )
    async def persona_get_draft() -> dict[str, Any]:
        return _admin_call(persona.get_persona_draft)

    @server.tool(
        name="persona_update_fields",
        description=tool_desc("persona_update_fields"),
    )
    async def persona_update_fields(
        name: Annotated[
            str | None,
            Field(description=param_desc("persona_update_fields", "name")),
        ] = None,
        system_prompt: Annotated[
            str | None,
            Field(description=param_desc("persona_update_fields", "system_prompt")),
        ] = None,
        traits: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "traits")),
        ] = None,
        vts_habits: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "vts_habits")),
        ] = None,
        boundaries: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "boundaries")),
        ] = None,
        filter_profanity_and_nsfw: Annotated[
            bool | None,
            Field(
                description=param_desc(
                    "persona_update_fields",
                    "filter_profanity_and_nsfw",
                )
            ),
        ] = None,
        mbti: Annotated[
            dict[str, Any] | None,
            Field(description=param_desc("persona_update_fields", "mbti")),
        ] = None,
        catchphrases: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "catchphrases")),
        ] = None,
        example_dialogues: Annotated[
            list[dict[str, str]] | None,
            Field(description=param_desc("persona_update_fields", "example_dialogues")),
        ] = None,
        scene_styles: Annotated[
            dict[str, str] | None,
            Field(description=param_desc("persona_update_fields", "scene_styles")),
        ] = None,
        max_sentence_chars: Annotated[
            int | None,
            Field(description=param_desc("persona_update_fields", "max_sentence_chars")),
        ] = None,
        topic_pool: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "topic_pool")),
        ] = None,
        ack_fillers: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "ack_fillers")),
        ] = None,
        error_fallback_lines: Annotated[
            list[str] | None,
            Field(description=param_desc("persona_update_fields", "error_fallback_lines")),
        ] = None,
        mode: Annotated[
            Literal["merge", "replace", "append"],
            Field(description=param_desc("persona_update_fields", "mode")),
        ] = "merge",
    ) -> dict[str, Any]:
        patch: dict[str, Any] = {}
        supplied = {
            "name": name,
            "system_prompt": system_prompt,
            "traits": traits,
            "vts_habits": vts_habits,
            "boundaries": boundaries,
            "filter_profanity_and_nsfw": filter_profanity_and_nsfw,
            "mbti": mbti,
            "catchphrases": catchphrases,
            "example_dialogues": example_dialogues,
            "scene_styles": scene_styles,
            "max_sentence_chars": max_sentence_chars,
            "topic_pool": topic_pool,
            "ack_fillers": ack_fillers,
            "error_fallback_lines": error_fallback_lines,
        }
        for field_name, value in supplied.items():
            if value is not None:
                patch[field_name] = value
        if not patch:
            return _admin_error(ValueError("At least one persona field must be supplied."))
        return _admin_call(persona.update_persona_fields, patch, mode=mode)

    # ------------------------------------------------------------------
    # Voice Library Tools (6)
    # ------------------------------------------------------------------

    @server.tool(
        name="voice_list_builtin_catalog",
        description=tool_desc("voice_list_builtin_catalog"),
    )
    async def voice_list_builtin_catalog(
        gender: Annotated[
            str | None,
            Field(description=param_desc("voice_list_builtin_catalog", "gender")),
        ] = None,
        language: Annotated[
            str | None,
            Field(description=param_desc("voice_list_builtin_catalog", "language")),
        ] = None,
        search: Annotated[
            str | None,
            Field(description=param_desc("voice_list_builtin_catalog", "search")),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=7,
                description=param_desc("voice_list_builtin_catalog", "limit"),
            ),
        ] = 7,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.list_builtin_voice_catalog,
            gender=gender,
            language=language,
            search=search,
            limit=limit,
        )

    @server.tool(name="voice_list", description=tool_desc("voice_list"))
    async def voice_list() -> dict[str, Any]:
        return _admin_call(workspace.list_voices)

    @server.tool(name="voice_get", description=tool_desc("voice_get"))
    async def voice_get(
        voice_pack_id: Annotated[
            str,
            Field(description=param_desc("voice_get", "voice_pack_id")),
        ],
    ) -> dict[str, Any]:
        return _admin_call(workspace.get_voice, voice_pack_id)

    @server.tool(name="voice_create", description=tool_desc("voice_create"))
    async def voice_create(
        name: Annotated[
            str,
            Field(description=param_desc("voice_create", "name")),
        ],
        tracks: Annotated[
            list[dict[str, Any]],
            Field(description=param_desc("voice_create", "tracks")),
        ],
        description: Annotated[
            str,
            Field(description=param_desc("voice_create", "description")),
        ] = "",
        gender: Annotated[
            str,
            Field(description=param_desc("voice_create", "gender")),
        ] = "neutral",
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.create_voice,
            name=name,
            tracks=tracks,
            description=description,
            gender=gender,
        )

    @server.tool(name="voice_update", description=tool_desc("voice_update"))
    async def voice_update(
        voice_pack_id: Annotated[
            str,
            Field(description=param_desc("voice_update", "voice_pack_id")),
        ],
        name: Annotated[
            str | None,
            Field(description=param_desc("voice_update", "name")),
        ] = None,
        tracks: Annotated[
            list[dict[str, Any]] | None,
            Field(description=param_desc("voice_update", "tracks")),
        ] = None,
        description: Annotated[
            str | None,
            Field(description=param_desc("voice_update", "description")),
        ] = None,
        gender: Annotated[
            str | None,
            Field(description=param_desc("voice_update", "gender")),
        ] = None,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.update_voice,
            voice_pack_id,
            name=name,
            tracks=tracks,
            description=description,
            gender=gender,
        )

    @server.tool(name="voice_delete", description=tool_desc("voice_delete"))
    async def voice_delete(
        voice_pack_id: Annotated[
            str,
            Field(description=param_desc("voice_delete", "voice_pack_id")),
        ],
        force: Annotated[
            bool,
            Field(description=param_desc("voice_delete", "force")),
        ] = False,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.delete_voice,
            voice_pack_id,
            force=force,
        )

    # ------------------------------------------------------------------
    # Long-Term Vault & Lore Tools (5)
    # ------------------------------------------------------------------

    @server.tool(name="vault_list", description=tool_desc("vault_list"))
    async def vault_list() -> dict[str, Any]:
        return _admin_call(workspace.list_vaults)

    @server.tool(name="vault_create", description=tool_desc("vault_create"))
    async def vault_create(
        name: Annotated[
            str,
            Field(description=param_desc("vault_create", "name")),
        ],
        description: Annotated[
            str,
            Field(description=param_desc("vault_create", "description")),
        ] = "",
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.create_vault,
            name=name,
            description=description,
        )

    @server.tool(name="vault_list_facts", description=tool_desc("vault_list_facts"))
    async def vault_list_facts(
        vault_id: Annotated[
            str,
            Field(description=param_desc("vault_list_facts", "vault_id")),
        ],
        category: Annotated[
            str | None,
            Field(description=param_desc("vault_list_facts", "category")),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                le=500,
                description=param_desc("vault_list_facts", "limit"),
            ),
        ] = 50,
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.list_vault_facts,
            vault_id,
            category=category,
            limit=limit,
        )

    @server.tool(name="vault_add_facts", description=tool_desc("vault_add_facts"))
    async def vault_add_facts(
        vault_id: Annotated[
            str,
            Field(description=param_desc("vault_add_facts", "vault_id")),
        ],
        facts: Annotated[
            list[dict[str, Any]],
            Field(description=param_desc("vault_add_facts", "facts")),
        ],
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.add_vault_facts,
            vault_id,
            facts,
        )

    @server.tool(name="lore_add_document", description=tool_desc("lore_add_document"))
    async def lore_add_document(
        vault_id: Annotated[
            str,
            Field(description=param_desc("lore_add_document", "vault_id")),
        ],
        title: Annotated[
            str,
            Field(description=param_desc("lore_add_document", "title")),
        ],
        content: Annotated[
            str,
            Field(description=param_desc("lore_add_document", "content")),
        ],
        source_type: Annotated[
            str,
            Field(description=param_desc("lore_add_document", "source_type")),
        ] = "agent_notes",
    ) -> dict[str, Any]:
        return _admin_call(
            workspace.add_lore_document,
            vault_id=vault_id,
            title=title,
            content=content,
            source_type=source_type,
        )

    logger.debug(
        "Configured MCPServer '%s' with %d tools and resource vts://state",
        cfg.server_name,
        len(MCP_TOOL_NAMES),
    )
    return server


def run_stdio(server: MCPServer, *, log_level: str = "INFO") -> None:
    """Run the MCP server over ``stdio`` with logging strictly pinned to ``sys.stderr``."""
    configure_logging(level=log_level, stream=sys.stderr)
    logger.info("Starting MCP server '%s' over stdio", server.name)
    server.run(transport="stdio")


def create_streamable_http_app(
    server: MCPServer,
    *,
    host: str = "127.0.0.1",
    streamable_http_path: str = "/mcp",
    json_response: bool = False,
    stateless_http: bool = False,
) -> Starlette:
    """Build the Starlette ASGI app for Streamable HTTP transport."""
    return server.streamable_http_app(
        streamable_http_path=streamable_http_path,
        json_response=json_response,
        stateless_http=stateless_http,
        host=host,
    )


def run_streamable_http(
    server: MCPServer,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    streamable_http_path: str = "/mcp",
    log_level: str = "INFO",
) -> None:
    """Run the MCP server over Streamable HTTP."""
    configure_logging(level=log_level, stream=sys.stderr)
    logger.info(
        "Starting MCP server '%s' over Streamable HTTP at http://%s:%d%s",
        server.name,
        host,
        port,
        streamable_http_path,
    )
    asyncio.run(
        server.run_streamable_http_async(
            host=host,
            port=port,
            streamable_http_path=streamable_http_path,
        )
    )


__all__ = [
    "create_mcp_server",
    "create_streamable_http_app",
    "run_stdio",
    "run_streamable_http",
]
