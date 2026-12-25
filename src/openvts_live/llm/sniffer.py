"""Smart LLM endpoint normalization and lightweight connectivity ping."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel

from openvts_live.logging_setup import get_logger
from openvts_live.models.config import LLMProtocol

logger = get_logger(__name__)

_REDUNDANT_SUFFIXES = (
    "/chat/completions",
    "/responses",
    "/models",
    "/messages",
)
_VERSION_SEGMENT_RE = re.compile(r"/v\d+(?:alpha|beta)?$")
ANTHROPIC_API_VERSION = "2023-06-01"


class PingResult(BaseModel):
    """Result returned by ``sniff_and_ping_llm``."""

    ok: bool
    status_code: int | None = None
    latency_ms: float | None = None
    normalized_url: str
    request_url: str | None = None
    adjustment_note: str | None = None
    message: str
    error_detail: str | None = None


def _join_base_and_path(scheme: str, netloc: str, path: str, query: str = "") -> str:
    clean_path = path.rstrip("/")
    return urlunsplit((scheme, netloc, clean_path, query, ""))


def _build_url_with_suffix(base_url: str, suffix: str) -> str:
    """Append a path suffix to a base URL while preserving any query string."""
    parsed = urlsplit(base_url)
    path = f"{parsed.path.rstrip('/')}/{suffix.lstrip('/')}"
    return _join_base_and_path(parsed.scheme, parsed.netloc, path, parsed.query)


def normalize_endpoint_url(
    raw_url: str,
    protocol: LLMProtocol,
    provider_id: str = "custom",
) -> tuple[str, str | None]:
    """Normalize a user-supplied LLM base URL for the target protocol.

    Strips redundant endpoint suffixes (``/chat/completions``, ``/responses``,
    ``/models``, ``/messages``), appends ``/v1`` (or ``/compatible-mode/v1`` for
    DashScope) when missing on OpenAI-compatible protocols, and strips trailing
    ``/v1`` for ``anthropic_messages`` base URLs.

    Returns ``(normalized_url, adjustment_note)``.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        return "", None

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme
    netloc = parsed.netloc
    path = parsed.path.rstrip("/")
    notes: list[str] = []

    lower_path = path.lower()
    for suffix in _REDUNDANT_SUFFIXES:
        if lower_path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            lower_path = path.lower()
            notes.append(f"已移除冗余后缀 {suffix}")
            break

    is_dashscope = provider_id == "dashscope" or netloc.lower().endswith("dashscope.aliyuncs.com")
    is_gemini_openai = provider_id == "gemini" or lower_path.endswith("/openai")

    if protocol == LLMProtocol.GEMINI_NATIVE:
        if lower_path.endswith("/openai"):
            path = path[: -len("/openai")].rstrip("/")
            lower_path = path.lower()
            notes.append("Gemini 原生协议已移除不兼容的 /openai 后缀")
    elif protocol == LLMProtocol.ANTHROPIC_MESSAGES:
        if lower_path.endswith("/v1"):
            path = path[:-3].rstrip("/")
            notes.append("Anthropic 协议 Base URL 已移除多余的 /v1")
    elif protocol in (LLMProtocol.OPENAI_CHAT, LLMProtocol.OPENAI_RESPONSES):
        if is_dashscope:
            if not path:
                path = "/compatible-mode/v1"
                notes.append("已自动补全 DashScope 路径 /compatible-mode/v1")
            elif lower_path.endswith("/compatible-mode") or not (
                _VERSION_SEGMENT_RE.search(lower_path) or is_gemini_openai
            ):
                path = f"{path}/v1"
                notes.append("已自动补全 /v1")
        elif not is_gemini_openai and not _VERSION_SEGMENT_RE.search(lower_path):
            path = f"{path}/v1"
            notes.append("已自动补全 /v1")

    normalized = _join_base_and_path(scheme, netloc, path, parsed.query)
    note = "；".join(notes) if notes else None
    return normalized, note


def _build_probe_request(
    base_url: str,
    api_key: str,
    protocol: LLMProtocol,
    model: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Build URL, headers, and minimal JSON payload for a live ping request."""
    base = base_url.rstrip("/")
    headers: dict[str, str] = {"Content-Type": "application/json"}

    if protocol == LLMProtocol.OPENAI_CHAT:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }
        if "api.deepseek.com" in urlsplit(base).netloc.lower():
            payload["thinking"] = {"type": "disabled"}
        return (
            _build_url_with_suffix(base, "/chat/completions"),
            headers,
            payload,
        )

    if protocol == LLMProtocol.OPENAI_RESPONSES:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return (
            _build_url_with_suffix(base, "/responses"),
            headers,
            {
                "model": model,
                "input": "hi",
                "max_output_tokens": 16,
            },
        )

    if protocol == LLMProtocol.ANTHROPIC_MESSAGES:
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = ANTHROPIC_API_VERSION
        # Anthropic 2026-10-21 API deprecates temperature / top_p / top_k.
        return (
            _build_url_with_suffix(base, "/v1/messages"),
            headers,
            {
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    # LLMProtocol.GEMINI_NATIVE
    if api_key:
        headers["x-goog-api-key"] = api_key
    clean_model = quote(model.strip().removeprefix("models/"), safe="")
    base_path_lower = urlsplit(base).path.rstrip("/").lower()
    gemini_base = (
        base
        if _VERSION_SEGMENT_RE.search(base_path_lower)
        else _build_url_with_suffix(base, "/v1beta")
    )
    return (
        _build_url_with_suffix(gemini_base, f"/models/{clean_model}:generateContent"),
        headers,
        {
            "contents": [{"parts": [{"text": "hi"}]}],
            "generationConfig": {"maxOutputTokens": 8},
        },
    )


def redact_secret(text: str, api_key: str = "") -> str:
    """Remove raw/encoded API keys, bearer tokens, query keys, and URL userinfo credentials."""
    if not text:
        return ""
    sanitized = text
    secret = (api_key or "").strip()
    if secret:
        sanitized = sanitized.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            sanitized = sanitized.replace(encoded, "[REDACTED]")
    sanitized = re.sub(
        r"(?i)(bearer\s+)[a-z0-9._\-+/=]+",
        r"\1[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)([?&](?:key|api_key|apikey|password|token|access_token|auth|secret|cookie|"
        r"sig|signature|sessdata)=)[^&#\s]+",
        r"\1[REDACTED]",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)([a-z][a-z0-9+.\-]*://)[^/\s:@?#]+:[^/\s@?#]+@",
        r"\1[REDACTED]@",
        sanitized,
    )
    return sanitized


def _extract_error_detail(response: httpx.Response, *, api_key: str = "") -> str:
    raw = ""
    try:
        body = response.json()
    except ValueError:
        raw = response.text.strip()[:240]
    else:
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("code") or err.get("type")
                if msg:
                    raw = str(msg)[:240]
            elif isinstance(err, str) and err:
                raw = err[:240]
            elif body.get("message"):
                raw = str(body["message"])[:240]
        if not raw:
            raw = response.text.strip()[:240]
    return redact_secret(raw, api_key)


def _format_http_error(status_code: int, detail: str, model: str) -> str:
    if status_code in (401, 403):
        return f"测试消息发送失败：{status_code} 鉴权失败，密钥不对或已过期，请重新复制粘贴"
    if status_code == 404:
        lower_detail = detail.lower()
        if "model" in lower_detail:
            return (
                "测试消息发送失败：404 模型或路径不匹配，"
                f"找不到对话模型「{model}」，请从下拉框里选一个，或检查接口地址"
            )
        return "测试消息发送失败：404 模型或路径不匹配，请检查接口地址与对话模型"
    if status_code in (400, 422):
        suffix = f"：{detail}" if detail else ""
        return f"测试消息发送失败：{status_code} 请求参数错误{suffix}"
    if status_code == 429:
        return "测试消息发送失败：429 额度用完或请求太频繁，请稍后再试或到服务商官网充值"
    if status_code >= 500:
        return f"测试消息发送失败：{status_code} 服务商那边暂时出错了，请稍后重试"
    suffix = f"：{detail}" if detail else ""
    return f"测试消息发送失败：HTTP {status_code}{suffix}"


def _candidate_base_urls(
    normalized_url: str,
    protocol: LLMProtocol,
) -> list[tuple[str, str | None]]:
    """Build ordered base URL candidates for 404 path recovery."""
    candidates: list[tuple[str, str | None]] = [(normalized_url, None)]
    if protocol in (LLMProtocol.OPENAI_CHAT, LLMProtocol.OPENAI_RESPONSES):
        parsed = urlsplit(normalized_url)
        path_lower = parsed.path.rstrip("/").lower()
        if path_lower.endswith("/v1"):
            stripped_path = parsed.path.rstrip("/")[:-3].rstrip("/")
            stripped = urlunsplit(
                (parsed.scheme, parsed.netloc, stripped_path, parsed.query, "")
            )
            if stripped and stripped != normalized_url:
                candidates.append((stripped, "原 /v1 路径返回 404，已自动回退为无 /v1 路径"))
        else:
            candidates.append(
                (
                    _build_url_with_suffix(normalized_url, "/v1"),
                    "原路径返回 404，已自动嗅探补全 /v1",
                )
            )
    return candidates


async def sniff_and_ping_llm(
    base_url: str,
    api_key: str,
    protocol: LLMProtocol,
    model: str,
    provider_id: str = "custom",
    *,
    timeout_seconds: float = 15.0,
    client: httpx.AsyncClient | None = None,
) -> PingResult:
    """Normalize an LLM endpoint and send a minimal live ping message.

    On HTTP 404 for OpenAI-compatible protocols, automatically retries the
    alternate ``/v1`` variant. An injectable ``client`` enables deterministic
    offline testing via ``httpx.MockTransport``.
    """
    normalized_url, adjust_note = normalize_endpoint_url(base_url, protocol, provider_id)
    if not normalized_url:
        return PingResult(
            ok=False,
            normalized_url="",
            message="测试消息发送失败：接口地址不能为空",
        )
    if not model.strip():
        return PingResult(
            ok=False,
            normalized_url=redact_secret(normalized_url, api_key),
            adjustment_note=adjust_note,
            message="测试消息发送失败：对话模型不能为空",
        )

    candidates = _candidate_base_urls(normalized_url, protocol)

    async def _run(http_client: httpx.AsyncClient) -> PingResult:
        last_result: PingResult | None = None
        for idx, (cand_base, sniff_note) in enumerate(candidates):
            req_url, headers, payload = _build_probe_request(cand_base, api_key, protocol, model)
            notes = [n for n in (adjust_note, sniff_note) if n]
            combined_note = "；".join(notes) if notes else None

            safe_req_url = redact_secret(req_url, api_key)
            logger.debug("Pinging LLM endpoint %s (protocol=%s)", safe_req_url, protocol.value)
            start = time.perf_counter()
            try:
                response = await http_client.post(req_url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                safe_err = redact_secret(str(exc), api_key)
                return PingResult(
                    ok=False,
                    normalized_url=redact_secret(cand_base, api_key),
                    request_url=safe_req_url,
                    adjustment_note=combined_note,
                    message="测试消息发送失败：请求超时，请检查网络或接口地址",
                    error_detail=safe_err,
                )
            except httpx.RequestError as exc:
                safe_err = redact_secret(str(exc), api_key)
                return PingResult(
                    ok=False,
                    normalized_url=redact_secret(cand_base, api_key),
                    request_url=safe_req_url,
                    adjustment_note=combined_note,
                    message="测试消息发送失败：连不上服务器，请检查网络或接口地址",
                    error_detail=safe_err,
                )

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            safe_cand_base = redact_secret(cand_base, api_key)
            if 200 <= response.status_code < 300:
                return PingResult(
                    ok=True,
                    status_code=response.status_code,
                    latency_ms=latency_ms,
                    normalized_url=safe_cand_base,
                    request_url=safe_req_url,
                    adjustment_note=combined_note,
                    message=f"连接成功（{response.status_code}，{latency_ms:.0f} ms）",
                )

            detail = _extract_error_detail(response, api_key=api_key)
            last_result = PingResult(
                ok=False,
                status_code=response.status_code,
                latency_ms=latency_ms,
                normalized_url=safe_cand_base,
                request_url=safe_req_url,
                adjustment_note=combined_note,
                message=_format_http_error(response.status_code, detail, model),
                error_detail=detail or None,
            )

            # Retry alternate /v1 variant only when path returned 404.
            if response.status_code == 404 and idx + 1 < len(candidates):
                logger.info(
                    "LLM ping got 404 at %s; retrying alternate /v1 variant",
                    safe_req_url,
                )
                continue
            return last_result

        assert last_result is not None
        return last_result

    if client is not None:
        return await _run(client)

    async with httpx.AsyncClient(timeout=timeout_seconds) as own_client:
        return await _run(own_client)


__all__ = [
    "ANTHROPIC_API_VERSION",
    "PingResult",
    "normalize_endpoint_url",
    "redact_secret",
    "sniff_and_ping_llm",
]
