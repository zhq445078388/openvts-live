"""Tests for DirectLLMClient and ToolRegistry/LiveAgent."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest

from openvts_live.llm.agent import (
    LiveAgent,
    ToolEvent,
    ToolRegistry,
    build_default_stage_tools,
)
from openvts_live.llm.client import (
    DirectLLMClient,
    LLMClientError,
    LLMMessage,
    ToolDefinition,
    resolve_task_slot,
)
from openvts_live.llm.sniffer import normalize_endpoint_url
from openvts_live.mcp_server.protocols import (
    StubMemoryBackend,
    StubTTSBackend,
    StubVTSBackend,
)
from openvts_live.models.config import LLMConfig, LLMProtocol, LLMTaskSlotConfig, ThinkingEffort
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.models.vts import ActionName, EmotionName


def _sample_tool() -> ToolDefinition:
    return ToolDefinition(
        name="vts_set_emotion",
        description="Set avatar emotion",
        parameters={
            "type": "object",
            "properties": {"emotion": {"type": "string"}},
            "required": ["emotion"],
        },
    )


# ---------------------------------------------------------------------------
# resolve_task_slot
# ---------------------------------------------------------------------------


def test_resolve_task_slot_reuse_separate_and_override() -> None:
    cfg = LLMConfig(
        chat=LLMTaskSlotConfig(model="chat-model", thinking_effort=ThinkingEffort.LOW),
        role_and_ingest=LLMTaskSlotConfig(
            model="ingest-model",
            thinking_effort=ThinkingEffort.HIGH,
        ),
        consolidation=LLMTaskSlotConfig(
            model="consolidate-model",
            thinking_effort=ThinkingEffort.MEDIUM,
        ),
        reuse_chat_model=True,
    )

    assert resolve_task_slot(cfg, "chat") == ("chat-model", ThinkingEffort.LOW)
    assert resolve_task_slot(cfg, "role_and_ingest") == ("chat-model", ThinkingEffort.HIGH)
    assert resolve_task_slot(cfg, "consolidation") == ("chat-model", ThinkingEffort.MEDIUM)
    assert resolve_task_slot(cfg, "role_and_ingest", model_override="custom-x") == (
        "custom-x",
        ThinkingEffort.HIGH,
    )

    separate = cfg.model_copy(update={"reuse_chat_model": False})
    assert resolve_task_slot(separate, "role_and_ingest") == ("ingest-model", ThinkingEffort.HIGH)
    assert resolve_task_slot(separate, "consolidation") == (
        "consolidate-model",
        ThinkingEffort.MEDIUM,
    )
    assert resolve_task_slot(separate, "consolidation", model_override="override-y") == (
        "override-y",
        ThinkingEffort.MEDIUM,
    )

    with pytest.raises(ValueError, match="Unknown LLM task slot"):
        resolve_task_slot(cfg, "unknown")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Wire protocol formatting & parsing (all 4 protocols)
# ---------------------------------------------------------------------------


async def test_openai_chat_protocol_text_tools_and_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-test",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "vts_set_emotion",
                                            "arguments": '{"emotion": "happy"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Yay, happy!"},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6},
            },
        )

    cfg = LLMConfig(
        provider_id="openai",
        protocol=LLMProtocol.OPENAI_CHAT,
        base_url="https://api.example.com",
        api_key="sk-secret-openai",
        chat=LLMTaskSlotConfig(model="gpt-test", thinking_effort=ThinkingEffort.HIGH),
    )

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        first = await client.complete(
            [
                LLMMessage(role="system", content="You are a VTuber."),
                LLMMessage(role="user", content="Smile!"),
            ],
            tools=[_sample_tool()],
        )
        assert first.text == ""
        assert first.finish_reason == "tool_calls"
        assert len(first.tool_calls) == 1
        assert first.tool_calls[0].id == "call_1"
        assert first.tool_calls[0].arguments == {"emotion": "happy"}
        assert first.usage["total_tokens"] == 17

        second = await client.complete(
            [
                LLMMessage(role="system", content="You are a VTuber."),
                LLMMessage(role="user", content="Smile!"),
                LLMMessage(role="assistant", tool_calls=first.tool_calls),
                LLMMessage(
                    role="tool",
                    tool_call_id="call_1",
                    name="vts_set_emotion",
                    content='{"ok": true}',
                ),
            ],
            tools=[_sample_tool()],
        )
        assert second.text == "Yay, happy!"
        assert second.usage["total_tokens"] == 26

    assert seen[0]["url"] == "https://api.example.com/v1/chat/completions"
    assert seen[0]["headers"]["authorization"] == "Bearer sk-secret-openai"
    assert seen[0]["body"]["reasoning_effort"] == "high"
    assert seen[0]["body"]["tools"][0]["function"]["name"] == "vts_set_emotion"
    assert seen[1]["body"]["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert seen[1]["body"]["messages"][3]["role"] == "tool"
    assert seen[1]["body"]["messages"][3]["tool_call_id"] == "call_1"


async def test_openai_responses_protocol_text_tools_and_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "resp-model",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "fc_1",
                            "name": "vts_set_emotion",
                            "arguments": '{"emotion": "smile"}',
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "resp-model",
                "status": "completed",
                "output_text": "Done via fallback text.",
                "output": [],
            },
        )

    cfg = LLMConfig(
        provider_id="openai",
        protocol=LLMProtocol.OPENAI_RESPONSES,
        base_url="https://api.example.com/v1",
        api_key="sk-secret-resp",
        chat=LLMTaskSlotConfig(model="resp-model", thinking_effort=ThinkingEffort.MEDIUM),
    )

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        first = await client.complete(
            [
                LLMMessage(role="system", content="Stay cheerful."),
                LLMMessage(role="user", content="Greet chat."),
            ],
            tools=[_sample_tool()],
        )
        assert first.tool_calls[0].id == "fc_1"
        assert first.tool_calls[0].arguments == {"emotion": "smile"}

        second = await client.complete(
            [
                LLMMessage(role="user", content="Greet chat."),
                LLMMessage(role="assistant", tool_calls=first.tool_calls),
                LLMMessage(role="tool", tool_call_id="fc_1", content='{"ok": true}'),
            ]
        )
        assert second.text == "Done via fallback text."

    assert seen[0]["url"] == "https://api.example.com/v1/responses"
    assert seen[0]["headers"]["authorization"] == "Bearer sk-secret-resp"
    assert seen[0]["body"]["instructions"] == "Stay cheerful."
    assert seen[0]["body"]["reasoning"] == {"effort": "medium"}
    assert seen[0]["body"]["tools"][0]["type"] == "function"
    assert seen[1]["body"]["input"][1]["type"] == "function_call"
    assert seen[1]["body"]["input"][2] == {
        "type": "function_call_output",
        "call_id": "fc_1",
        "output": '{"ok": true}',
    }


async def test_anthropic_messages_protocol_hoists_system_merges_tool_results_and_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "claude-test",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "text", "text": "Let me act."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "vts_set_emotion",
                            "input": {"emotion": "shy"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "vts_set_emotion",
                            "input": {"emotion": "happy"},
                        },
                    ],
                    "usage": {"input_tokens": 15, "output_tokens": 12},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "claude-test",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "All set!"}],
            },
        )

    cfg = LLMConfig(
        provider_id="anthropic",
        protocol=LLMProtocol.ANTHROPIC_MESSAGES,
        base_url="https://api.anthropic.com/v1",
        api_key="sk-ant-secret",
        chat=LLMTaskSlotConfig(model="claude-test", thinking_effort=ThinkingEffort.LOW),
    )

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        first = await client.complete(
            [
                LLMMessage(role="system", content="Persona A"),
                LLMMessage(role="system", content="Rule B"),
                LLMMessage(role="user", content="React twice"),
            ],
            tools=[_sample_tool()],
            max_tokens=512,
        )
        assert first.text == "Let me act."
        assert [tc.id for tc in first.tool_calls] == ["toolu_1", "toolu_2"]
        assert first.usage == {"input_tokens": 15, "output_tokens": 12, "total_tokens": 27}

        second = await client.complete(
            [
                LLMMessage(role="user", content="React twice"),
                LLMMessage(role="assistant", content=first.text, tool_calls=first.tool_calls),
                LLMMessage(role="tool", tool_call_id="toolu_1", content='{"ok": true}'),
                LLMMessage(role="tool", tool_call_id="toolu_2", content='{"ok": true}'),
            ]
        )
        assert second.text == "All set!"

    assert seen[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert seen[0]["headers"]["x-api-key"] == "sk-ant-secret"
    assert seen[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert seen[0]["body"]["system"] == "Persona A\n\nRule B"
    assert seen[0]["body"]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert seen[0]["body"]["max_tokens"] > 2048
    assert seen[0]["body"]["tools"][0]["input_schema"]["type"] == "object"
    # Parallel tool_result messages must be merged into a single user message.
    merged_user_msg = seen[1]["body"]["messages"][2]
    assert merged_user_msg["role"] == "user"
    assert len(merged_user_msg["content"]) == 2
    assert merged_user_msg["content"][0]["type"] == "tool_result"
    assert merged_user_msg["content"][1]["tool_use_id"] == "toolu_2"


async def test_gemini_native_protocol_header_auth_tools_and_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-test-v1",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"thought": True, "text": "internal secret thought"},
                                    {"text": "Hello!"},
                                    {
                                        "functionCall": {
                                            "name": "vts_set_emotion",
                                            "args": {"emotion": "surprised"},
                                        }
                                    },
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 9,
                        "candidatesTokenCount": 7,
                        "totalTokenCount": 16,
                        "thoughtsTokenCount": 4,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "Oh wow!"}]},
                    }
                ]
            },
        )

    cfg = LLMConfig(
        provider_id="gemini",
        protocol=LLMProtocol.GEMINI_NATIVE,
        base_url="https://generativelanguage.googleapis.com",
        api_key="gm-secret-key-999",
        chat=LLMTaskSlotConfig(model="models/gemini-test", thinking_effort=ThinkingEffort.MEDIUM),
    )

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        first = await client.complete(
            [
                LLMMessage(role="system", content="You are starry-eyed."),
                LLMMessage(role="user", content="Surprise!"),
            ],
            tools=[_sample_tool()],
        )
        assert first.text == "Hello!"
        assert "internal secret thought" not in first.text
        assert first.tool_calls[0].name == "vts_set_emotion"
        assert first.tool_calls[0].arguments == {"emotion": "surprised"}
        assert first.usage["thinking_tokens"] == 4

        second = await client.complete(
            [
                LLMMessage(role="user", content="Surprise!"),
                LLMMessage(role="assistant", tool_calls=first.tool_calls),
                LLMMessage(
                    role="tool",
                    tool_call_id=first.tool_calls[0].id,
                    name="vts_set_emotion",
                    content='{"ok": true}',
                ),
                LLMMessage(
                    role="tool",
                    tool_call_id="c2",
                    name="tts_speak",
                    content="spoken",
                ),
            ]
        )
        assert second.text == "Oh wow!"

    assert seen[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    )
    assert "gm-secret-key-999" not in seen[0]["url"]
    assert seen[0]["headers"]["x-goog-api-key"] == "gm-secret-key-999"
    assert seen[0]["body"]["systemInstruction"] == {"parts": [{"text": "You are starry-eyed."}]}
    assert seen[0]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 4096}
    assert seen[0]["body"]["tools"][0]["functionDeclarations"][0]["name"] == "vts_set_emotion"
    # Parallel function responses merged into a single user turn.
    fr_turn = seen[1]["body"]["contents"][2]
    assert fr_turn["role"] == "user"
    assert len(fr_turn["parts"]) == 2
    assert fr_turn["parts"][0]["functionResponse"]["response"] == {"ok": True}
    assert fr_turn["parts"][1]["functionResponse"]["response"] == {"result": "spoken"}


async def test_gemini_native_normalizes_openai_preset_base_url() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "Clean URL!"}]},
                    }
                ]
            },
        )

    cfg = LLMConfig(
        provider_id="gemini",
        protocol=LLMProtocol.GEMINI_NATIVE,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="gm-secret-key-999",
        chat=LLMTaskSlotConfig(model="gemini-4-neon"),
    )

    normalized, note = normalize_endpoint_url(cfg.base_url, cfg.protocol, cfg.provider_id)
    assert normalized == "https://generativelanguage.googleapis.com/v1beta"
    assert note is not None and "openai" in note.lower()

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        response = await client.complete([LLMMessage(role="user", content="hi")])
        assert response.text == "Clean URL!"

    assert seen_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent"
    ]
    assert "/openai" not in seen_urls[0]
    assert "/v1beta/v1beta" not in seen_urls[0]


async def test_error_redacts_api_key_and_malformed_tool_args_do_not_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-TOP-SECRET-TOKEN-12345"

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid key {secret} provided"}},
        )

    cfg = LLMConfig(
        protocol=LLMProtocol.OPENAI_CHAT,
        base_url="https://api.example.com/v1",
        api_key=secret,
        chat=LLMTaskSlotConfig(model="m1"),
    )
    async with DirectLLMClient(cfg, transport=httpx.MockTransport(error_handler)) as client:
        with pytest.raises(LLMClientError) as exc_info:
            await client.complete([LLMMessage(role="user", content="hi")])
    assert exc_info.value.status_code == 401
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    def non_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(non_json_handler)) as client:
        with pytest.raises(LLMClientError, match="non-JSON"):
            await client.complete([LLMMessage(role="user", content="hi")])

    def malformed_args_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "bad_1",
                                    "type": "function",
                                    "function": {
                                        "name": "vts_set_emotion",
                                        "arguments": "{not valid json",
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        )

    with caplog.at_level(logging.WARNING):
        async with DirectLLMClient(
            cfg, transport=httpx.MockTransport(malformed_args_handler)
        ) as client:
            resp = await client.complete([LLMMessage(role="user", content="hi")])

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].arguments == {}
    assert resp.tool_calls[0].raw_arguments == "{not valid json"
    assert resp.tool_calls[0].argument_error is not None
    assert "Malformed JSON" in resp.tool_calls[0].argument_error


# ---------------------------------------------------------------------------
# ToolRegistry, build_default_stage_tools, and LiveAgent
# ---------------------------------------------------------------------------


async def test_build_default_stage_tools_wires_all_stub_backends() -> None:
    empty_reg = build_default_stage_tools()
    assert empty_reg.list_definitions() == []
    with pytest.raises(KeyError):
        await empty_reg.invoke("nonexistent", {})

    vts = StubVTSBackend()
    tts = StubTTSBackend()
    memory = StubMemoryBackend(
        pending_by_preset={"p1": [{"id": "m1", "text": "likes tea"}]},
        long_term_by_preset={},
    )
    registry = build_default_stage_tools(vts_backend=vts, tts_backend=tts, memory_backend=memory)
    names = {d.name for d in registry.list_definitions()}
    assert {
        "vts_get_state",
        "vts_set_emotion",
        "vts_perform_action",
        "vts_set_parameters",
        "vts_list_parameters",
        "vts_trigger_hotkey",
        "vts_activate_expression",
        "vts_move_model",
        "tts_speak",
        "tts_stop",
        "tts_get_status",
        "memory_get_pending_short_term",
        "memory_commit_long_term",
        "memory_search",
        "memory_search_short_term",
        "memory_get_viewer_context",
    }.issubset(names)

    await registry.invoke("vts_set_emotion", {"emotion": "happy", "intensity": 0.9})
    assert vts.active_emotion == EmotionName.HAPPY

    await registry.invoke("vts_perform_action", {"action": "nod", "repeat": 2})
    assert ActionName.NOD in vts.active_actions

    await registry.invoke("vts_trigger_hotkey", {"hotkey_id_or_name": "Wave"})
    assert "hk_wave" in vts.triggered_hotkeys

    expr_res = await registry.invoke(
        "vts_activate_expression", {"expression_file": "blush.exp3.json", "active": True}
    )
    assert expr_res["ok"] is True

    await registry.invoke("tts_speak", {"text": "Hello stream!", "emotion": "happy"})
    assert tts.last_text == "Hello stream!"
    await registry.invoke("tts_stop", {"fade_ms": 50})
    assert tts.stop_count == 1

    pending = await registry.invoke("memory_get_pending_short_term", {"preset_id": "p1"})
    assert pending["count"] == 1
    await registry.invoke(
        "memory_commit_long_term",
        {
            "preset_id": "p1",
            "facts": [{"summary": "Viewer likes green tea"}],
            "mark_consolidated_ids": ["m1"],
        },
    )
    found = await registry.invoke("memory_search", {"vault_id": "p1", "query": "green tea"})
    assert found["count"] == 1


async def test_live_agent_multi_round_tool_dispatch_and_callbacks() -> None:
    turn_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        turn_calls.append(body)
        step = len(turn_calls)
        if step == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {
                                            "name": "vts_set_emotion",
                                            "arguments": '{"emotion": "happy"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        if step == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc2",
                                        "type": "function",
                                        "function": {
                                            "name": "tts_speak",
                                            "arguments": '{"text": "Thanks for the gift!"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 6},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Thank you so much, Alice!",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8},
            },
        )

    vts = StubVTSBackend()
    tts = StubTTSBackend()
    registry = build_default_stage_tools(vts_backend=vts, tts_backend=tts)
    cfg = LLMConfig(protocol=LLMProtocol.OPENAI_CHAT, base_url="https://mock.local/v1", api_key="k")

    events_seen: list[ToolEvent] = []

    async def on_tool(ev: ToolEvent) -> None:
        events_seen.append(ev)

    stream_event = StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.GIFT,
        priority=EventPriority.P1_PAID,
        user_name="Alice",
        gift_name="Rocket",
        gift_count=2,
        amount_cny=100.0,
        content="Go go!",
    )

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        agent = LiveAgent(client, registry)
        result = await agent.run_turn(
            stream_event,
            system_prompt="You are Hana.",
            rag_context="Hana loves rockets.",
            short_term_context="Chat was cheering.",
            on_tool_event=on_tool,
        )

    assert result.text == "Thank you so much, Alice!"
    assert result.rounds_used == 3
    assert result.reached_max_rounds is False
    assert result.cancelled is False
    assert [e.name for e in events_seen] == ["vts_set_emotion", "tts_speak"]
    assert all(e.ok for e in events_seen)
    assert vts.active_emotion == EmotionName.HAPPY
    assert tts.last_text == "Thanks for the gift!"
    assert result.usage["input_tokens"] == 45
    assert result.usage["output_tokens"] == 19
    # Verify RAG and short-term context are placed in the trailing user message so the
    # system prompt remains byte-identical across turns for KV prefix caching.
    sys_msg = turn_calls[0]["messages"][0]["content"]
    user_msg = turn_calls[0]["messages"][1]["content"]
    assert "Hana loves rockets." not in sys_msg
    assert "Chat was cheering." not in sys_msg
    assert "Hana loves rockets." in user_msg
    assert "Chat was cheering." in user_msg
    # Verify StreamEvent fields made it into user message.
    assert "Alice" in user_msg
    assert "Rocket x2" in user_msg


async def test_live_agent_max_rounds_cap_cancellation_and_timeout() -> None:
    def endless_tool_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "loop",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ]
            },
        )

    registry = ToolRegistry()

    async def ping(_args: dict[str, Any]) -> dict[str, Any]:
        return {"pong": True}

    registry.register(ToolDefinition(name="ping", description="ping"), ping)
    cfg = LLMConfig(protocol=LLMProtocol.OPENAI_CHAT, base_url="https://mock.local/v1", api_key="k")

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(endless_tool_handler)) as client:
        agent = LiveAgent(client, registry)
        capped = await agent.run_turn("loop", system_prompt="sys", max_tool_rounds=2)
        assert capped.reached_max_rounds is True
        assert capped.rounds_used == 2
        assert len(capped.tool_events) == 2
        assert capped.text != ""

        cancel_ev = asyncio.Event()
        cancel_ev.set()
        cancelled = await agent.run_turn("stop", system_prompt="sys", cancel_event=cancel_ev)
        assert cancelled.cancelled is True
        assert cancelled.rounds_used == 0

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return httpx.Response(200, json={"choices": [{"message": {"content": "late"}}]})

    async with DirectLLMClient(cfg, transport=httpx.MockTransport(slow_handler)) as client:
        agent = LiveAgent(client, registry, turn_timeout_seconds=0.05)
        timed_out = await agent.run_turn("wait", system_prompt="sys")
        assert timed_out.timed_out is True
        assert timed_out.text != ""


async def test_live_agent_handles_malformed_args_without_crashing() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "bad1",
                                        "type": "function",
                                        "function": {
                                            "name": "vts_set_emotion",
                                            "arguments": "{broken",
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Recovered!"}, "finish_reason": "stop"}]},
        )

    cfg = LLMConfig(protocol=LLMProtocol.OPENAI_CHAT, base_url="https://mock.local/v1", api_key="k")
    async with DirectLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
        agent = LiveAgent(client, build_default_stage_tools(vts_backend=StubVTSBackend()))
        result = await agent.run_turn("try", system_prompt="sys")

    assert result.text == "Recovered!"
    assert len(result.tool_events) == 1
    assert result.tool_events[0].ok is False
    assert "Malformed JSON" in (result.tool_events[0].error or "")
