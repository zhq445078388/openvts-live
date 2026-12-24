"""Direct HTTP API client supporting OpenAI, Anthropic, and Gemini wire protocols.

No third-party client relays are used; requests are sent directly with ``httpx``
and API keys are never echoed in errors or logs.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, Literal
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field

from openvts_live.llm.sniffer import (
    ANTHROPIC_API_VERSION,
    _join_base_and_path,
    normalize_endpoint_url,
    redact_secret,
)
from openvts_live.models.config import LLMConfig, LLMProtocol, ThinkingEffort

logger = logging.getLogger(__name__)

TaskSlotName = Literal["chat", "role_and_ingest", "consolidation"]

_VERSION_SEGMENT_RE = re.compile(r"/v\d+(?:alpha|beta)?$")

_ANTHROPIC_THINKING_BUDGETS: dict[ThinkingEffort, int] = {
    ThinkingEffort.LOW: 2048,
    ThinkingEffort.MEDIUM: 8192,
    ThinkingEffort.HIGH: 16384,
}

_GEMINI_THINKING_BUDGETS: dict[ThinkingEffort, int] = {
    ThinkingEffort.OFF: 0,
    ThinkingEffort.LOW: 1024,
    ThinkingEffort.MEDIUM: 4096,
    ThinkingEffort.HIGH: 8192,
}


class LLMClientError(RuntimeError):
    """Raised when a direct LLM request fails due to configuration, network, or HTTP error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        protocol: LLMProtocol | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.protocol = protocol


class ToolDefinition(BaseModel):
    """Provider-agnostic function tool specification."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolCall(BaseModel):
    """Normalized tool call emitted by an LLM response."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    argument_error: str | None = None
    thought_signature: str | None = None


class LLMMessage(BaseModel):
    """Provider-agnostic conversation message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    thinking_blocks: list[dict[str, Any]] = Field(default_factory=list)
    reasoning_content: str | None = None


class LLMResponse(BaseModel):
    """Normalized LLM completion response."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    raw_model: str | None = None
    thinking_blocks: list[dict[str, Any]] = Field(default_factory=list)
    reasoning_content: str | None = None


def resolve_task_slot(
    config: LLMConfig,
    task: TaskSlotName,
    model_override: str | None = None,
) -> tuple[str, ThinkingEffort]:
    """Resolve ``(model, thinking_effort)`` for a task slot.

    Honors ``config.reuse_chat_model`` for non-chat slots and applies
    ``model_override`` when provided and non-empty.
    """
    if task == "chat":
        slot = config.chat
        resolved_model = slot.model.strip()
    elif task in ("role_and_ingest", "consolidation"):
        slot = getattr(config, task)
        if config.reuse_chat_model:
            resolved_model = config.chat.model.strip() or slot.model.strip()
        else:
            resolved_model = slot.model.strip() or config.chat.model.strip()
    else:
        raise ValueError(f"Unknown LLM task slot: {task!r}")

    if model_override and model_override.strip():
        resolved_model = model_override.strip()

    return resolved_model, slot.thinking_effort


def _redact_secret(text: str, api_key: str) -> str:
    """Remove any raw or URL-encoded API key material from error strings."""
    return redact_secret(text, api_key)


def _safe_parse_json_args(
    raw_args: Any,
    tool_name: str,
) -> tuple[dict[str, Any], str | None, str | None]:
    """Parse tool arguments safely without crashing the agent loop.

    Returns ``(parsed_dict, raw_string_if_available, error_message_if_invalid)``.
    """
    if raw_args is None or raw_args == "":
        return {}, None, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None, None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, raw_args, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Malformed JSON arguments for tool '%s': %s",
                tool_name,
                exc.msg,
            )
            return {}, raw_args, f"Malformed JSON arguments for tool '{tool_name}': {exc.msg}"
        if not isinstance(parsed, dict):
            err = f"Expected JSON object for tool '{tool_name}', got {type(parsed).__name__}"
            logger.warning("%s", err)
            return {}, raw_args, err
        return parsed, raw_args, None

    err = f"Unsupported argument type for tool '{tool_name}': {type(raw_args).__name__}"
    logger.warning("%s", err)
    return {}, str(raw_args), err


def _flatten_text_content(content: Any) -> str:
    """Extract concatenated text from a string or list of text blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "output_text", None):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _normalize_usage(raw: Any) -> dict[str, int]:
    """Normalize token usage metadata across provider schemas."""
    if not isinstance(raw, dict):
        return {}
    mapping = (
        ("input_tokens", ("input_tokens", "prompt_tokens", "promptTokenCount")),
        (
            "output_tokens",
            ("output_tokens", "completion_tokens", "candidatesTokenCount"),
        ),
        ("total_tokens", ("total_tokens", "totalTokenCount")),
        ("thinking_tokens", ("thoughtsTokenCount", "reasoning_tokens")),
    )
    usage: dict[str, int] = {}
    for target_key, source_keys in mapping:
        for src in source_keys:
            val = raw.get(src)
            if isinstance(val, int) and not isinstance(val, bool):
                usage[target_key] = val
                break
    if "total_tokens" not in usage and ("input_tokens" in usage or "output_tokens" in usage):
        usage["total_tokens"] = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return usage


def _extract_error_detail(response: httpx.Response, api_key: str) -> str:
    raw_detail = ""
    try:
        body = response.json()
    except ValueError:
        raw_detail = response.text.strip()
    else:
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                raw_detail = str(err.get("message") or err.get("code") or err.get("type") or "")
            elif isinstance(err, str):
                raw_detail = err
            elif body.get("message"):
                raw_detail = str(body["message"])
            else:
                raw_detail = response.text.strip()
        else:
            raw_detail = response.text.strip()
    return _redact_secret(raw_detail, api_key)[:300]


def _parse_tool_result_for_gemini(content: str) -> dict[str, Any]:
    """Gemini ``functionResponse.response`` requires a JSON object."""
    stripped = content.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except json.JSONDecodeError:
            pass
    return {"result": content}


TextDeltaCallback = Callable[[str], Any]


async def _emit_delta(callback: TextDeltaCallback | None, delta: str) -> None:
    if callback is None or not delta:
        return
    outcome = callback(delta)
    if inspect.isawaitable(outcome):
        await outcome


async def _iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str, str]]:
    """Yield ``(event_name, data)`` pairs from a ``text/event-stream`` line iterator."""
    event_name = ""
    data_lines: list[str] = []
    async for raw_line in lines:
        line = raw_line.rstrip("\r")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
            event_name = ""
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value.strip()
        elif field == "data":
            data_lines.append(value)
    if data_lines:
        yield event_name, "\n".join(data_lines)


class _SSEEventCounter:
    """Async-iterator wrapper counting SSE events (an empty 200 stream is an error)."""

    def __init__(self, events: AsyncIterator[tuple[str, str]]) -> None:
        self._events = events
        self.count = 0

    def __aiter__(self) -> _SSEEventCounter:
        return self

    async def __anext__(self) -> tuple[str, str]:
        item = await self._events.__anext__()
        self.count += 1
        return item


def _stream_error_detail(payload: Any, api_key: str) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            raw = str(err.get("message") or err.get("type") or err.get("code") or "")
        elif isinstance(err, str):
            raw = err
        else:
            raw = str(payload.get("message") or "")
    else:
        raw = str(payload)
    return _redact_secret(raw, api_key)[:300]


def _build_url_with_suffix(base_url: str, suffix: str) -> str:
    """Append a path suffix to a base URL while preserving any query string."""
    parsed = urlsplit(base_url)
    path = f"{parsed.path.rstrip('/')}/{suffix.lstrip('/')}"
    return _join_base_and_path(parsed.scheme, parsed.netloc, path, parsed.query)


class DirectLLMClient:
    """Direct HTTP client for OpenAI Chat/Responses, Anthropic Messages, and Gemini Native."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._config = config
        self._transport = transport
        self._timeout_seconds = timeout_seconds
        self._client: httpx.AsyncClient | None = None

    @property
    def config(self) -> LLMConfig:
        return self._config

    def update_config(self, config: LLMConfig) -> None:
        """Hot-update active LLM config (endpoint, protocol, API key, models, effort)."""
        self._config = config.model_copy(deep=True)

    async def __aenter__(self) -> DirectLLMClient:
        self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout_seconds,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if initialized."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        task: TaskSlotName = "chat",
        model_override: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Send a completion request using the configured wire protocol."""
        protocol, api_key, model, url, headers, payload = self._prepare_request(
            messages,
            tools=tools,
            task=task,
            model_override=model_override,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        client = self._get_client()
        try:
            response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            detail = _redact_secret(str(exc), api_key)
            raise LLMClientError(
                f"LLM request timed out ({protocol.value}): {detail}",
                protocol=protocol,
            ) from exc
        except httpx.RequestError as exc:
            detail = _redact_secret(str(exc), api_key)
            raise LLMClientError(
                f"LLM network error ({protocol.value}): {detail}",
                protocol=protocol,
            ) from exc

        if not (200 <= response.status_code < 300):
            detail = _extract_error_detail(response, api_key)
            suffix = f": {detail}" if detail else ""
            raise LLMClientError(
                f"LLM API error HTTP {response.status_code} ({protocol.value}){suffix}",
                status_code=response.status_code,
                protocol=protocol,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMClientError(
                f"LLM returned non-JSON response ({protocol.value}).",
                status_code=response.status_code,
                protocol=protocol,
            ) from exc

        if not isinstance(data, dict):
            raise LLMClientError(
                f"LLM returned unexpected JSON payload ({type(data).__name__}).",
                status_code=response.status_code,
                protocol=protocol,
            )

        return self._parse_response(data, protocol=protocol, requested_model=model)

    def _prepare_request(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[ToolDefinition] | None,
        task: TaskSlotName,
        model_override: str | None,
        temperature: float | None,
        max_tokens: int,
        stream: bool = False,
    ) -> tuple[LLMProtocol, str, str, str, dict[str, str], dict[str, Any]]:
        protocol = self._config.protocol
        api_key = self._config.api_key
        model, effort = resolve_task_slot(self._config, task, model_override=model_override)
        if not model:
            raise LLMClientError(
                f"No model configured for task slot '{task}'.",
                protocol=protocol,
            )

        normalized_base, _ = normalize_endpoint_url(
            self._config.base_url,
            protocol,
            self._config.provider_id,
        )
        if not normalized_base:
            raise LLMClientError("LLM base_url must not be empty.", protocol=protocol)

        url, headers, payload = self._build_request(
            normalized_base=normalized_base,
            api_key=api_key,
            protocol=protocol,
            model=model,
            effort=effort,
            messages=messages,
            tools=tools or (),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if stream:
            url, headers, payload = self._apply_stream_options(protocol, url, headers, payload)

        logger.debug(
            "LLM request protocol=%s task=%s model=%s effort=%s url=%s tools=%d stream=%s",
            protocol.value,
            task,
            model,
            effort.value,
            _redact_secret(url, api_key),
            len(tools or ()),
            stream,
        )
        return protocol, api_key, model, url, headers, payload

    @staticmethod
    def _apply_stream_options(
        protocol: LLMProtocol,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        stream_headers = {**headers, "Accept": "text/event-stream"}
        stream_payload = dict(payload)
        if protocol == LLMProtocol.GEMINI_NATIVE:
            parsed = urlsplit(url)
            path = parsed.path.replace(":generateContent", ":streamGenerateContent")
            query = f"{parsed.query}&alt=sse" if parsed.query else "alt=sse"
            return (
                _join_base_and_path(parsed.scheme, parsed.netloc, path, query),
                stream_headers,
                stream_payload,
            )
        stream_payload["stream"] = True
        return url, stream_headers, stream_payload

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        task: TaskSlotName = "chat",
        model_override: str | None = None,
        temperature: float | None = 0.7,
        max_tokens: int = 1024,
        on_text_delta: TextDeltaCallback | None = None,
    ) -> LLMResponse:
        """Stream a completion (SSE), calling ``on_text_delta`` for each visible text delta.

        Returns the same aggregated :class:`LLMResponse` that :meth:`complete` would,
        including tool calls, thinking blocks and reasoning content, so tool rounds work
        unchanged. Errors are mapped to :class:`LLMClientError` with secrets redacted.
        """
        protocol, api_key, model, url, headers, payload = self._prepare_request(
            messages,
            tools=tools,
            task=task,
            model_override=model_override,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        client = self._get_client()
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if not (200 <= response.status_code < 300):
                    await response.aread()
                    detail = _extract_error_detail(response, api_key)
                    suffix = f": {detail}" if detail else ""
                    raise LLMClientError(
                        f"LLM API error HTTP {response.status_code} ({protocol.value}){suffix}",
                        status_code=response.status_code,
                        protocol=protocol,
                    )
                content_type = response.headers.get("content-type", "").lower()
                if "event-stream" not in content_type and "json" in content_type:
                    # Some compatible gateways ignore ``stream`` and answer with plain JSON.
                    await response.aread()
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise LLMClientError(
                            f"LLM returned non-JSON response ({protocol.value}).",
                            status_code=response.status_code,
                            protocol=protocol,
                        ) from exc
                    if not isinstance(data, dict):
                        raise LLMClientError(
                            f"LLM returned unexpected JSON payload ({type(data).__name__}).",
                            status_code=response.status_code,
                            protocol=protocol,
                        )
                    parsed = self._parse_response(data, protocol=protocol, requested_model=model)
                    await _emit_delta(on_text_delta, parsed.text)
                    return parsed
                if "html" in content_type:
                    # e.g. a proxy / CDN challenge page answered with HTTP 200.
                    raise LLMClientError(
                        f"LLM returned an HTML page instead of a stream ({protocol.value}).",
                        status_code=response.status_code,
                        protocol=protocol,
                    )
                counter = _SSEEventCounter(_iter_sse_events(response.aiter_lines()))
                parsed_stream = await self._consume_stream(
                    counter,
                    protocol=protocol,
                    api_key=api_key,
                    requested_model=model,
                    on_text_delta=on_text_delta,
                )
                if counter.count == 0:
                    raise LLMClientError(
                        f"LLM stream contained no events ({protocol.value}).",
                        status_code=response.status_code,
                        protocol=protocol,
                    )
                return parsed_stream
        except httpx.TimeoutException as exc:
            detail = _redact_secret(str(exc), api_key)
            raise LLMClientError(
                f"LLM request timed out ({protocol.value}): {detail}",
                protocol=protocol,
            ) from exc
        except httpx.RequestError as exc:
            detail = _redact_secret(str(exc), api_key)
            raise LLMClientError(
                f"LLM network error ({protocol.value}): {detail}",
                protocol=protocol,
            ) from exc

    async def _consume_stream(
        self,
        events: AsyncIterator[tuple[str, str]],
        *,
        protocol: LLMProtocol,
        api_key: str,
        requested_model: str,
        on_text_delta: TextDeltaCallback | None,
    ) -> LLMResponse:
        if protocol == LLMProtocol.OPENAI_CHAT:
            return await self._consume_openai_chat_stream(
                events, api_key, requested_model, on_text_delta
            )
        if protocol == LLMProtocol.OPENAI_RESPONSES:
            return await self._consume_openai_responses_stream(
                events, api_key, requested_model, on_text_delta
            )
        if protocol == LLMProtocol.ANTHROPIC_MESSAGES:
            return await self._consume_anthropic_stream(
                events, api_key, requested_model, on_text_delta
            )
        if protocol == LLMProtocol.GEMINI_NATIVE:
            return await self._consume_gemini_stream(
                events, api_key, requested_model, on_text_delta
            )
        raise LLMClientError(f"Unsupported LLM protocol: {protocol}", protocol=protocol)

    @staticmethod
    def _decode_stream_json(data: str, protocol: LLMProtocol, api_key: str) -> Any:
        try:
            return json.loads(data)
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                f"LLM stream sent malformed JSON ({protocol.value}): "
                f"{_redact_secret(data, api_key)[:120]}",
                protocol=protocol,
            ) from exc

    async def _consume_openai_chat_stream(
        self,
        events: AsyncIterator[tuple[str, str]],
        api_key: str,
        requested_model: str,
        on_text_delta: TextDeltaCallback | None,
    ) -> LLMResponse:
        protocol = LLMProtocol.OPENAI_CHAT
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        saw_reasoning = False
        tool_slots: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: Any = None
        model_name: str | None = None
        async for _event, data in events:
            if data.strip() == "[DONE]":
                break
            chunk = self._decode_stream_json(data, protocol, api_key)
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise LLMClientError(
                    f"LLM stream error ({protocol.value}): "
                    f"{_stream_error_detail(chunk, api_key)}",
                    protocol=protocol,
                )
            if isinstance(chunk.get("model"), str):
                model_name = chunk["model"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                reasoning = delta.get("reasoning_content")
                if isinstance(reasoning, str):
                    saw_reasoning = True
                    reasoning_parts.append(reasoning)
                content = _flatten_text_content(delta.get("content"))
                if content:
                    text_parts.append(content)
                    await _emit_delta(on_text_delta, content)
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    raw_index = tc.get("index")
                    fn_probe = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    if isinstance(raw_index, int) and not isinstance(raw_index, bool):
                        index = raw_index
                    elif tool_slots and not tc.get("id") and not fn_probe.get("name"):
                        # Index-less continuation chunk: keep filling the current call.
                        index = max(tool_slots)
                    else:
                        index = max(tool_slots) + 1 if tool_slots else 0
                    slot = tool_slots.setdefault(index, {"id": None, "name": "", "args": []})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments") is not None:
                        slot["args"].append(str(fn["arguments"]))

        message: dict[str, Any] = {"content": "".join(text_parts)}
        if saw_reasoning:
            message["reasoning_content"] = "".join(reasoning_parts)
        if tool_slots:
            message["tool_calls"] = [
                {
                    "id": slot["id"] or f"call_{uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": "".join(slot["args"])},
                }
                for _idx, slot in sorted(tool_slots.items())
            ]
        data_dict: dict[str, Any] = {
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "model": model_name or requested_model,
        }
        if usage is not None:
            data_dict["usage"] = usage
        return self._parse_openai_chat(data_dict, requested_model)

    async def _consume_anthropic_stream(
        self,
        events: AsyncIterator[tuple[str, str]],
        api_key: str,
        requested_model: str,
        on_text_delta: TextDeltaCallback | None,
    ) -> LLMResponse:
        protocol = LLMProtocol.ANTHROPIC_MESSAGES
        blocks: dict[int, dict[str, Any]] = {}
        json_parts: dict[int, list[str]] = {}
        stop_reason: str | None = None
        usage: dict[str, Any] = {}
        model_name: str | None = None
        async for event_name, data in events:
            payload = self._decode_stream_json(data, protocol, api_key)
            if not isinstance(payload, dict):
                continue
            kind = str(payload.get("type") or event_name)
            if kind == "error":
                raise LLMClientError(
                    f"LLM stream error ({protocol.value}): "
                    f"{_stream_error_detail(payload, api_key)}",
                    protocol=protocol,
                )
            if kind == "message_start":
                message = payload.get("message") if isinstance(payload.get("message"), dict) else {}
                if isinstance(message.get("model"), str):
                    model_name = message["model"]
                if isinstance(message.get("usage"), dict):
                    usage.update(message["usage"])
            elif kind == "content_block_start":
                index = int(payload.get("index", len(blocks)))
                block = payload.get("content_block")
                blocks[index] = dict(block) if isinstance(block, dict) else {"type": "text"}
                if blocks[index].get("type") == "tool_use":
                    inline_input = blocks[index].get("input")
                    # Keep a complete inline input some gateways send without json deltas.
                    blocks[index]["input"] = inline_input if isinstance(inline_input, dict) else {}
                    json_parts[index] = []
                elif blocks[index].get("type") == "text":
                    initial = blocks[index].get("text")
                    if isinstance(initial, str) and initial:
                        await _emit_delta(on_text_delta, initial)
            elif kind == "content_block_delta":
                index = int(payload.get("index", 0))
                block = blocks.setdefault(index, {"type": "text", "text": ""})
                delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
                delta_type = delta.get("type")
                if delta_type == "text_delta":
                    piece = str(delta.get("text") or "")
                    block["text"] = str(block.get("text") or "") + piece
                    await _emit_delta(on_text_delta, piece)
                elif delta_type == "thinking_delta":
                    block["thinking"] = str(block.get("thinking") or "") + str(
                        delta.get("thinking") or ""
                    )
                elif delta_type == "signature_delta":
                    block["signature"] = str(block.get("signature") or "") + str(
                        delta.get("signature") or ""
                    )
                elif delta_type == "input_json_delta":
                    json_parts.setdefault(index, []).append(str(delta.get("partial_json") or ""))
            elif kind == "message_delta":
                delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                if isinstance(payload.get("usage"), dict):
                    usage.update(payload["usage"])
            elif kind == "message_stop":
                break

        content: list[dict[str, Any]] = []
        for index in sorted(blocks):
            block = blocks[index]
            if block.get("type") == "tool_use":
                raw_json = "".join(json_parts.get(index, []))
                if raw_json.strip():
                    block = {**block, "input": raw_json}
                else:
                    inline_input = block.get("input")
                    kept = inline_input if isinstance(inline_input, dict) else {}
                    block = {**block, "input": kept}
            content.append(block)
        data_dict: dict[str, Any] = {
            "content": content,
            "stop_reason": stop_reason,
            "usage": usage,
            "model": model_name or requested_model,
        }
        return self._parse_anthropic_messages(data_dict, requested_model)

    async def _consume_openai_responses_stream(
        self,
        events: AsyncIterator[tuple[str, str]],
        api_key: str,
        requested_model: str,
        on_text_delta: TextDeltaCallback | None,
    ) -> LLMResponse:
        protocol = LLMProtocol.OPENAI_RESPONSES
        text_parts: list[str] = []
        done_items: list[dict[str, Any]] = []
        final_response: dict[str, Any] | None = None
        async for event_name, data in events:
            if data.strip() == "[DONE]":
                break
            payload = self._decode_stream_json(data, protocol, api_key)
            if not isinstance(payload, dict):
                continue
            kind = str(payload.get("type") or event_name)
            if kind in ("error", "response.failed"):
                source = payload.get("response") if kind == "response.failed" else payload
                raise LLMClientError(
                    f"LLM stream error ({protocol.value}): "
                    f"{_stream_error_detail(source, api_key)}",
                    protocol=protocol,
                )
            if kind == "response.output_text.delta":
                piece = str(payload.get("delta") or "")
                text_parts.append(piece)
                await _emit_delta(on_text_delta, piece)
            elif kind == "response.output_item.done" and isinstance(payload.get("item"), dict):
                done_items.append(payload["item"])
            elif kind in ("response.completed", "response.incomplete") and isinstance(
                payload.get("response"), dict
            ):
                final_response = payload["response"]
                break

        if final_response is not None:
            parsed = self._parse_openai_responses(final_response, requested_model)
            if parsed.text or parsed.tool_calls or not text_parts:
                return parsed
        data_dict: dict[str, Any] = {"output": done_items, "model": requested_model}
        parsed = self._parse_openai_responses(data_dict, requested_model)
        if not parsed.text and text_parts:
            parsed = parsed.model_copy(update={"text": "".join(text_parts)})
        return parsed

    async def _consume_gemini_stream(
        self,
        events: AsyncIterator[tuple[str, str]],
        api_key: str,
        requested_model: str,
        on_text_delta: TextDeltaCallback | None,
    ) -> LLMResponse:
        protocol = LLMProtocol.GEMINI_NATIVE
        parts: list[dict[str, Any]] = []
        finish_reason: str | None = None
        usage: Any = None
        model_version: str | None = None
        async for _event, data in events:
            chunk = self._decode_stream_json(data, protocol, api_key)
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise LLMClientError(
                    f"LLM stream error ({protocol.value}): "
                    f"{_stream_error_detail(chunk, api_key)}",
                    protocol=protocol,
                )
            if isinstance(chunk.get("modelVersion"), str):
                model_version = chunk["modelVersion"]
            if chunk.get("usageMetadata"):
                usage = chunk["usageMetadata"]
            candidates = chunk.get("candidates") or []
            candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
            if candidate.get("finishReason"):
                finish_reason = str(candidate["finishReason"])
            content = candidate.get("content") if isinstance(candidate.get("content"), dict) else {}
            for part in content.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                parts.append(part)
                if "text" in part and not part.get("thought"):
                    piece = part.get("text")
                    if isinstance(piece, str):
                        await _emit_delta(on_text_delta, piece)

        data_dict: dict[str, Any] = {
            "candidates": [{"content": {"parts": parts}, "finishReason": finish_reason}],
            "modelVersion": model_version or requested_model,
        }
        if usage is not None:
            data_dict["usageMetadata"] = usage
        return self._parse_gemini_native(data_dict, requested_model)

    def _build_request(
        self,
        *,
        normalized_base: str,
        api_key: str,
        protocol: LLMProtocol,
        model: str,
        effort: ThinkingEffort,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if protocol == LLMProtocol.OPENAI_CHAT:
            return self._build_openai_chat(
                normalized_base, api_key, model, effort, messages, tools, temperature, max_tokens
            )
        if protocol == LLMProtocol.OPENAI_RESPONSES:
            return self._build_openai_responses(
                normalized_base, api_key, model, effort, messages, tools, temperature, max_tokens
            )
        if protocol == LLMProtocol.ANTHROPIC_MESSAGES:
            return self._build_anthropic_messages(
                normalized_base, api_key, model, effort, messages, tools, temperature, max_tokens
            )
        if protocol == LLMProtocol.GEMINI_NATIVE:
            return self._build_gemini_native(
                normalized_base, api_key, model, effort, messages, tools, temperature, max_tokens
            )
        raise LLMClientError(f"Unsupported LLM protocol: {protocol}", protocol=protocol)

    def _build_openai_chat(
        self,
        base: str,
        api_key: str,
        model: str,
        effort: ThinkingEffort,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role in ("system", "user"):
                wire_messages.append({"role": msg.role, "content": msg.content})
            elif msg.role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if (msg.content or not msg.tool_calls) else None,
                }
                if msg.reasoning_content is not None:
                    entry["reasoning_content"] = msg.reasoning_content
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                wire_messages.append(entry)
            elif msg.role == "tool":
                entry = {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
                if msg.name:
                    entry["name"] = msg.name
                wire_messages.append(entry)

        payload: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        is_deepseek = (
            self._config.provider_id == "deepseek"
            or "api.deepseek.com" in urlsplit(base).netloc.lower()
        )
        if effort == ThinkingEffort.OFF and is_deepseek:
            payload["thinking"] = {"type": "disabled"}
        elif effort not in (ThinkingEffort.AUTO, ThinkingEffort.OFF):
            payload["reasoning_effort"] = effort.value

        return _build_url_with_suffix(base, "/chat/completions"), headers, payload

    def _build_openai_responses(
        self,
        base: str,
        api_key: str,
        model: str,
        effort: ThinkingEffort,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        system_parts: list[str] = []
        input_items: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                input_items.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                if msg.content:
                    input_items.append({"role": "assistant", "content": msg.content})
                for tc in msg.tool_calls:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        }
                    )
            elif msg.role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.tool_call_id or "",
                        "output": msg.content,
                    }
                )

        payload: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "max_output_tokens": max_tokens,
        }
        if system_parts:
            payload["instructions"] = "\n\n".join(system_parts)
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in tools
            ]
        if effort not in (ThinkingEffort.AUTO, ThinkingEffort.OFF):
            payload["reasoning"] = {"effort": effort.value}

        return _build_url_with_suffix(base, "/responses"), headers, payload

    def _build_anthropic_messages(
        self,
        base: str,
        api_key: str,
        model: str,
        effort: ThinkingEffort,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": ANTHROPIC_API_VERSION,
        }
        if api_key:
            headers["x-api-key"] = api_key

        system_parts: list[str] = []
        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                wire_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                if msg.tool_calls:
                    blocks: list[dict[str, Any]] = []
                    for tb in msg.thinking_blocks:
                        blocks.append(dict(tb))
                    if msg.content:
                        blocks.append({"type": "text", "text": msg.content})
                    for tc in msg.tool_calls:
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }
                        )
                    wire_messages.append({"role": "assistant", "content": blocks})
                elif msg.thinking_blocks:
                    blocks = [dict(tb) for tb in msg.thinking_blocks]
                    if msg.content:
                        blocks.append({"type": "text", "text": msg.content})
                    wire_messages.append({"role": "assistant", "content": blocks})
                else:
                    wire_messages.append({"role": "assistant", "content": msg.content})
            elif msg.role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
                if (
                    wire_messages
                    and wire_messages[-1]["role"] == "user"
                    and isinstance(wire_messages[-1]["content"], list)
                    and wire_messages[-1]["content"]
                    and wire_messages[-1]["content"][0].get("type") == "tool_result"
                ):
                    wire_messages[-1]["content"].append(tool_block)
                else:
                    wire_messages.append({"role": "user", "content": [tool_block]})

        effective_max_tokens = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        thinking_budget = _ANTHROPIC_THINKING_BUDGETS.get(effort)
        if thinking_budget is not None:
            payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
            effective_max_tokens = max(max_tokens, thinking_budget + 256)
        elif effort == ThinkingEffort.OFF:
            payload["thinking"] = {"type": "disabled"}
            if temperature is not None:
                payload["temperature"] = temperature
        elif temperature is not None:
            payload["temperature"] = temperature

        payload["max_tokens"] = effective_max_tokens
        return _build_url_with_suffix(base, "/v1/messages"), headers, payload

    def _build_gemini_native(
        self,
        base: str,
        api_key: str,
        model: str,
        effort: ThinkingEffort,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
        temperature: float | None,
        max_tokens: int,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    fc_part: dict[str, Any] = {
                        "functionCall": {
                            "name": tc.name,
                            "args": tc.arguments,
                        }
                    }
                    if tc.thought_signature:
                        fc_part["thoughtSignature"] = tc.thought_signature
                    parts.append(fc_part)
                if not parts:
                    parts.append({"text": ""})
                contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                fr_part = {
                    "functionResponse": {
                        "name": msg.name or msg.tool_call_id or "tool",
                        "response": _parse_tool_result_for_gemini(msg.content),
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and contents[-1]["parts"]
                    and "functionResponse" in contents[-1]["parts"][0]
                ):
                    contents[-1]["parts"].append(fr_part)
                else:
                    contents.append({"role": "user", "parts": [fr_part]})

        effective_max_tokens = max_tokens
        gen_config: dict[str, Any] = {}
        if temperature is not None:
            gen_config["temperature"] = temperature
        thinking_budget = _GEMINI_THINKING_BUDGETS.get(effort)
        if thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}
            if thinking_budget > 0:
                effective_max_tokens = max(max_tokens, thinking_budget + 256)
        gen_config["maxOutputTokens"] = effective_max_tokens

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        clean_model = quote(model.removeprefix("models/"), safe="")
        gemini_base = (
            base
            if _VERSION_SEGMENT_RE.search(urlsplit(base).path.rstrip("/").lower())
            else _build_url_with_suffix(base, "/v1beta")
        )
        url = _build_url_with_suffix(gemini_base, f"/models/{clean_model}:generateContent")
        return url, headers, payload

    def _parse_response(
        self,
        data: dict[str, Any],
        *,
        protocol: LLMProtocol,
        requested_model: str,
    ) -> LLMResponse:
        if protocol == LLMProtocol.OPENAI_CHAT:
            return self._parse_openai_chat(data, requested_model)
        if protocol == LLMProtocol.OPENAI_RESPONSES:
            return self._parse_openai_responses(data, requested_model)
        if protocol == LLMProtocol.ANTHROPIC_MESSAGES:
            return self._parse_anthropic_messages(data, requested_model)
        if protocol == LLMProtocol.GEMINI_NATIVE:
            return self._parse_gemini_native(data, requested_model)
        raise LLMClientError(f"Unsupported LLM protocol: {protocol}", protocol=protocol)

    def _parse_openai_chat(self, data: dict[str, Any], requested_model: str) -> LLMResponse:
        choices = data.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        text = _flatten_text_content(message.get("content"))

        tool_calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            call_id = str(item.get("id") or f"call_{uuid4().hex[:12]}")
            args, raw_args, arg_err = _safe_parse_json_args(fn.get("arguments"), name)
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=args,
                    raw_arguments=raw_args,
                    argument_error=arg_err,
                )
            )

        raw_reasoning = message.get("reasoning_content")
        reasoning_content = raw_reasoning if isinstance(raw_reasoning, str) else None
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            usage=_normalize_usage(data.get("usage")),
            raw_model=data.get("model") or requested_model,
            reasoning_content=reasoning_content,
        )

    def _parse_openai_responses(self, data: dict[str, Any], requested_model: str) -> LLMResponse:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                chunk = _flatten_text_content(item.get("content"))
                if chunk:
                    text_parts.append(chunk)
            elif item_type == "function_call":
                name = str(item.get("name") or "")
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid4().hex[:12]}")
                args, raw_args, arg_err = _safe_parse_json_args(item.get("arguments"), name)
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        argument_error=arg_err,
                    )
                )

        text = "".join(text_parts)
        if not text and isinstance(data.get("output_text"), str):
            text = data["output_text"]

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=data.get("status"),
            usage=_normalize_usage(data.get("usage")),
            raw_model=data.get("model") or requested_model,
        )

    def _parse_anthropic_messages(self, data: dict[str, Any], requested_model: str) -> LLMResponse:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []

        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type in ("thinking", "redacted_thinking"):
                thinking_blocks.append(dict(block))
            elif block_type == "text":
                t = block.get("text")
                if isinstance(t, str):
                    text_parts.append(t)
            elif block_type == "tool_use":
                name = str(block.get("name") or "")
                call_id = str(block.get("id") or f"toolu_{uuid4().hex[:12]}")
                args, raw_args, arg_err = _safe_parse_json_args(block.get("input"), name)
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        argument_error=arg_err,
                    )
                )

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=data.get("stop_reason"),
            usage=_normalize_usage(data.get("usage")),
            raw_model=data.get("model") or requested_model,
            thinking_blocks=thinking_blocks,
        )

    def _parse_gemini_native(self, data: dict[str, Any], requested_model: str) -> LLMResponse:
        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        content = candidate.get("content") if isinstance(candidate.get("content"), dict) else {}

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                t = part.get("text")
                if isinstance(t, str):
                    text_parts.append(t)
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                name = str(fc.get("name") or "")
                call_id = str(fc.get("id") or f"call_{uuid4().hex[:12]}")
                args, raw_args, arg_err = _safe_parse_json_args(fc.get("args"), name)
                raw_sig = part.get("thoughtSignature") or part.get("thought_signature")
                thought_sig = str(raw_sig) if raw_sig is not None else None
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        argument_error=arg_err,
                        thought_signature=thought_sig,
                    )
                )

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=candidate.get("finishReason"),
            usage=_normalize_usage(data.get("usageMetadata")),
            raw_model=data.get("modelVersion") or requested_model,
        )


__all__ = [
    "DirectLLMClient",
    "LLMClientError",
    "LLMMessage",
    "LLMResponse",
    "TaskSlotName",
    "TextDeltaCallback",
    "ToolCall",
    "ToolDefinition",
    "resolve_task_slot",
]
