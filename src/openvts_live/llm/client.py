"""Direct HTTP API client supporting OpenAI, Anthropic, and Gemini wire protocols.

No third-party client relays are used; requests are sent directly with ``httpx``
and API keys are never echoed in errors or logs.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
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

        logger.debug(
            "LLM request protocol=%s task=%s model=%s effort=%s url=%s tools=%d",
            protocol.value,
            task,
            model,
            effort.value,
            _redact_secret(url, api_key),
            len(tools or ()),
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
    "ToolCall",
    "ToolDefinition",
    "resolve_task_slot",
]
