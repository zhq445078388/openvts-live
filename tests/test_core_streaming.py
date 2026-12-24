"""R1: DirectLLMClient SSE streaming (4 protocols) and LiveAgent per-round streaming."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from openvts_live.llm.agent import LiveAgent, ToolRegistry
from openvts_live.llm.client import (
    DirectLLMClient,
    LLMClientError,
    LLMMessage,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)
from openvts_live.models.config import (
    LLMConfig,
    LLMProtocol,
    LLMTaskSlotConfig,
    ThinkingEffort,
)

SECRET = "sk-stream-secret-123"


def _sse(events: list[tuple[str | None, Any]]) -> bytes:
    lines: list[str] = []
    for name, data in events:
        if name:
            lines.append(f"event: {name}")
        payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        lines.append(f"data: {payload}")
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _cfg(protocol: LLMProtocol, effort: ThinkingEffort = ThinkingEffort.OFF) -> LLMConfig:
    return LLMConfig(
        provider_id="custom",
        protocol=protocol,
        base_url="https://api.example.com/v1",
        api_key=SECRET,
        chat=LLMTaskSlotConfig(model="m-test", thinking_effort=effort),
    )


def _messages() -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content="你是主播"),
        LLMMessage(role="user", content="你好"),
    ]


def _tool() -> ToolDefinition:
    return ToolDefinition(
        name="vts_set_emotion",
        description="set emotion",
        parameters={"type": "object", "properties": {"emotion": {"type": "string"}}},
    )


def _stream_response(body: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


async def test_openai_chat_stream_text_tool_calls_reasoning_and_usage() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["accept"] = request.headers.get("accept")
        seen["payload"] = json.loads(request.content)
        return _stream_response(
            _sse(
                [
                    (
                        None,
                        {"model": "m-live", "choices": [{"delta": {"reasoning_content": "想"}}]},
                    ),
                    (None, {"choices": [{"delta": {"content": "你好"}}]}),
                    (None, {"choices": [{"delta": {"content": "呀！"}}]}),
                    (
                        None,
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "function": {
                                                    "name": "vts_set_emotion",
                                                    "arguments": '{"emo',
                                                },
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                    ),
                    (
                        None,
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": 'tion": "happy"}'},
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        },
                    ),
                    (None, {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}),
                    (None, "[DONE]"),
                ]
            )
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_messages(), tools=[_tool()], on_text_delta=deltas.append)

    assert deltas == ["你好", "呀！"]
    assert resp.text == "你好呀！"
    assert resp.reasoning_content == "想"
    assert resp.finish_reason == "tool_calls"
    assert resp.raw_model == "m-live"
    assert resp.usage["total_tokens"] == 8
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].arguments == {"emotion": "happy"}
    assert seen["payload"]["stream"] is True
    assert "reasoning_effort" not in seen["payload"]  # OFF effort stays omitted
    assert seen["accept"] == "text/event-stream"
    assert seen["url"].endswith("/chat/completions")


async def test_anthropic_stream_thinking_text_and_tool_use_json() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return _stream_response(
            _sse(
                [
                    (
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {"model": "claude-x", "usage": {"input_tokens": 9}},
                        },
                    ),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "thinking_delta", "thinking": "嗯"},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "signature_delta", "signature": "sig=="},
                        },
                    ),
                    ("ping", {"type": "ping"}),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 1,
                            "content_block": {"type": "text", "text": ""},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 1,
                            "delta": {"type": "text_delta", "text": "好的，"},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 1,
                            "delta": {"type": "text_delta", "text": "马上笑。"},
                        },
                    ),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 2,
                            "content_block": {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "vts_set_emotion",
                                "input": {},
                            },
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 2,
                            "delta": {"type": "input_json_delta", "partial_json": '{"emotion":'},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 2,
                            "delta": {"type": "input_json_delta", "partial_json": ' "smile"}'},
                        },
                    ),
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "tool_use"},
                            "usage": {"output_tokens": 4},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
            )
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.ANTHROPIC_MESSAGES, ThinkingEffort.LOW),
        transport=httpx.MockTransport(handler),
    ) as client:
        resp = await client.stream(_messages(), tools=[_tool()], on_text_delta=deltas.append)

    assert deltas == ["好的，", "马上笑。"]
    assert resp.text == "好的，马上笑。"
    assert resp.finish_reason == "tool_use"
    assert resp.thinking_blocks == [{"type": "thinking", "thinking": "嗯", "signature": "sig=="}]
    assert resp.tool_calls[0].id == "toolu_1"
    assert resp.tool_calls[0].arguments == {"emotion": "smile"}
    assert resp.usage["input_tokens"] == 9 and resp.usage["output_tokens"] == 4
    assert seen["payload"]["stream"] is True
    assert seen["payload"]["thinking"]["type"] == "enabled"


async def test_openai_responses_stream_uses_completed_event() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return _stream_response(
            _sse(
                [
                    (
                        "response.output_text.delta",
                        {"type": "response.output_text.delta", "delta": "早"},
                    ),
                    (
                        "response.output_text.delta",
                        {"type": "response.output_text.delta", "delta": "上好"},
                    ),
                    (
                        "response.completed",
                        {
                            "type": "response.completed",
                            "response": {
                                "status": "completed",
                                "output": [
                                    {
                                        "type": "message",
                                        "content": [{"type": "output_text", "text": "早上好"}],
                                    },
                                    {
                                        "type": "function_call",
                                        "call_id": "fc_1",
                                        "name": "vts_set_emotion",
                                        "arguments": '{"emotion": "happy"}',
                                    },
                                ],
                            },
                        },
                    ),
                ]
            )
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.OPENAI_RESPONSES), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_messages(), on_text_delta=deltas.append)
    assert deltas == ["早", "上好"]
    assert resp.text == "早上好"
    assert resp.tool_calls[0].arguments == {"emotion": "happy"}


async def test_gemini_stream_url_skips_thoughts_and_keeps_signature() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return _stream_response(
            _sse(
                [
                    (
                        None,
                        {
                            "candidates": [
                                {"content": {"parts": [{"text": "内心独白", "thought": True}]}}
                            ]
                        },
                    ),
                    (None, {"candidates": [{"content": {"parts": [{"text": "晚上"}]}}]}),
                    (
                        None,
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {"text": "好！"},
                                            {
                                                "functionCall": {
                                                    "name": "vts_set_emotion",
                                                    "args": {"emotion": "happy"},
                                                },
                                                "thoughtSignature": "gsig",
                                            },
                                        ]
                                    },
                                    "finishReason": "STOP",
                                }
                            ],
                            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
                            "modelVersion": "gemini-x",
                        },
                    ),
                ]
            )
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.GEMINI_NATIVE), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_messages(), on_text_delta=deltas.append)
    assert ":streamGenerateContent" in seen["url"]
    assert "alt=sse" in seen["url"]
    assert "stream" not in seen["payload"]
    assert deltas == ["晚上", "好！"]
    assert resp.text == "晚上好！"
    assert resp.tool_calls[0].thought_signature == "gsig"
    assert resp.finish_reason == "STOP"
    assert resp.raw_model == "gemini-x"


async def test_stream_http_error_is_mapped_and_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"bad key {SECRET}"}})

    async with DirectLLMClient(
        _cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMClientError) as info:
            await client.stream(_messages())
    assert info.value.status_code == 401
    assert SECRET not in str(info.value)


async def test_stream_error_event_mid_stream_raises_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(
            _sse(
                [
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": "半句"},
                        },
                    ),
                    ("error", {"type": "error", "error": {"message": f"overloaded {SECRET}"}}),
                ]
            )
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.ANTHROPIC_MESSAGES), transport=httpx.MockTransport(handler)
    ) as client:
        with pytest.raises(LLMClientError) as info:
            await client.stream(_messages(), on_text_delta=deltas.append)
    assert deltas == ["半句"]
    assert "overloaded" in str(info.value)
    assert SECRET not in str(info.value)


async def test_stream_tolerates_gateway_answering_plain_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "整段回复"}, "finish_reason": "stop"}]},
        )

    deltas: list[str] = []
    async with DirectLLMClient(
        _cfg(LLMProtocol.OPENAI_CHAT), transport=httpx.MockTransport(handler)
    ) as client:
        resp = await client.stream(_messages(), on_text_delta=deltas.append)
    assert deltas == ["整段回复"]
    assert resp.text == "整段回复"


# ---------------------------------------------------------------------------
# LiveAgent streaming
# ---------------------------------------------------------------------------


class _ScriptedClient:
    """Fake client: each round is (deltas, tool_calls) or an Exception to raise."""

    def __init__(
        self,
        stream_rounds: list[Any],
        complete_rounds: list[LLMResponse] | None = None,
    ) -> None:
        self.stream_rounds = list(stream_rounds)
        self.complete_rounds = list(complete_rounds or [])
        self.stream_calls = 0
        self.complete_calls = 0

    async def stream(self, messages: Any, *, on_text_delta: Any = None, **_: Any) -> LLMResponse:
        self.stream_calls += 1
        item = self.stream_rounds.pop(0)
        if isinstance(item, Exception):
            raise item
        deltas, tool_calls = item
        for piece in deltas:
            if isinstance(piece, Exception):
                raise piece
            await on_text_delta(piece)
        return LLMResponse(text="".join(deltas), tool_calls=tool_calls)

    async def complete(self, messages: Any, **_: Any) -> LLMResponse:
        self.complete_calls += 1
        return self.complete_rounds.pop(0)


def _ping_registry() -> ToolRegistry:
    registry = ToolRegistry()

    async def _ping(_args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    registry.register(ToolDefinition(name="ping"), _ping)
    return registry


async def test_agent_streams_every_round_including_text_before_tool_calls() -> None:
    client = _ScriptedClient(
        [
            (["我看看～"], [ToolCall(id="c1", name="ping")]),
            (["好了，", "搞定。"], []),
        ]
    )
    agent = LiveAgent(client, registry=_ping_registry())  # type: ignore[arg-type]
    deltas: list[str] = []

    async def _on_delta(piece: str) -> None:
        deltas.append(piece)

    result = await agent.run_turn("hi", system_prompt="sys", on_text_delta=_on_delta)
    assert deltas == ["我看看～", "好了，", "搞定。"]
    assert result.text == "我看看～好了，搞定。"
    assert result.streamed_text == result.text
    assert result.rounds_used == 2
    assert [ev.name for ev in result.tool_events] == ["ping"]
    assert client.complete_calls == 0


async def test_agent_retries_round_with_complete_when_stream_fails_before_any_delta() -> None:
    client = _ScriptedClient(
        [LLMClientError("stream refused")],
        complete_rounds=[LLMResponse(text="整句兜底。")],
    )
    agent = LiveAgent(client)  # type: ignore[arg-type]
    deltas: list[str] = []
    result = await agent.run_turn("hi", system_prompt="sys", on_text_delta=deltas.append)
    assert client.stream_calls == 1 and client.complete_calls == 1
    assert deltas == ["整句兜底。"]
    assert result.text == "整句兜底。"


async def test_agent_does_not_retry_after_partial_deltas() -> None:
    client = _ScriptedClient([(["说到一半", LLMClientError("connection reset")], [])])
    agent = LiveAgent(client)  # type: ignore[arg-type]
    with pytest.raises(LLMClientError):
        await agent.run_turn("hi", system_prompt="sys", on_text_delta=lambda _p: None)
    assert client.complete_calls == 0


async def test_agent_without_stream_support_or_callback_uses_complete() -> None:
    class _CompleteOnly:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages: Any, **_: Any) -> LLMResponse:
            self.calls += 1
            return LLMResponse(text="老路径。")

    client = _CompleteOnly()
    agent = LiveAgent(client)  # type: ignore[arg-type]
    seen: list[str] = []
    result = await agent.run_turn("hi", system_prompt="sys", on_text_delta=seen.append)
    assert result.text == "老路径。" and result.streamed_text == "" and seen == []

    streaming = _ScriptedClient([], complete_rounds=[LLMResponse(text="不流式。")])
    agent2 = LiveAgent(streaming)  # type: ignore[arg-type]
    result2 = await agent2.run_turn("hi", system_prompt="sys")
    assert result2.text == "不流式。"
    assert streaming.stream_calls == 0


async def test_agent_timeout_and_max_rounds_fallback_use_persona_lines() -> None:
    class _Slow:
        async def complete(self, messages: Any, **_: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return LLMResponse(text="never")

    agent = LiveAgent(_Slow(), turn_timeout_seconds=0.05)  # type: ignore[arg-type]
    result = await agent.run_turn("hi", system_prompt="sys", fallback_lines=["人设兜底台词"])
    assert result.timed_out is True
    assert result.text == "人设兜底台词"

    looping = _ScriptedClient(
        [],
        complete_rounds=[
            LLMResponse(tool_calls=[ToolCall(id=f"c{i}", name="ping")]) for i in range(2)
        ],
    )
    agent2 = LiveAgent(looping, registry=_ping_registry())  # type: ignore[arg-type]
    result2 = await agent2.run_turn(
        "hi", system_prompt="sys", max_tool_rounds=2, fallback_lines=["只有这一句"]
    )
    assert result2.reached_max_rounds is True
    assert result2.text == "只有这一句"

    agent3 = LiveAgent(_Slow(), turn_timeout_seconds=0.05)  # type: ignore[arg-type]
    default_result = await agent3.run_turn("hi", system_prompt="sys")
    assert default_result.text == "思考超时了一点点，我们继续聊吧！"
