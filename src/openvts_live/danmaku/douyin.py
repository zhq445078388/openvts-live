"""Async Douyin danmaku adapter supporting local WS relay and passive CDP observation."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from openvts_live.llm.sniffer import redact_secret
from openvts_live.models.events import (
    EventType,
    Platform,
    StreamEvent,
    default_priority_for,
)

logger = logging.getLogger(__name__)

MAX_PARSED_TEXT_CHARS = 2000

_TYPE_MAPPING: dict[str, EventType] = {
    "chat": EventType.DANMAKU,
    "danmaku": EventType.DANMAKU,
    "comment": EventType.DANMAKU,
    "gift": EventType.GIFT,
    "superchat": EventType.SUPERCHAT,
    "sc": EventType.SUPERCHAT,
    "member": EventType.MEMBERSHIP,
    "membership": EventType.MEMBERSHIP,
    "like": EventType.LIKE,
    "enter": EventType.ENTER,
    "join": EventType.ENTER,
    "follow": EventType.FOLLOW,
}

_DEFAULT_CONTENT: dict[EventType, str] = {
    EventType.ENTER: "进入了直播间",
    EventType.FOLLOW: "关注了直播间",
    EventType.LIKE: "点赞了直播间",
}


@runtime_checkable
class DouyinEventParser(Protocol):
    """Pluggable parser turning raw relay/CDP JSON dictionaries into ``StreamEvent`` objects."""

    def parse(self, raw: dict[str, Any]) -> StreamEvent | None:
        """Parse one normalized or plugin-specific event dictionary."""


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_int(value: Any, default: int = 1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, parsed)


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, (int, float)) and value > 0:
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=UTC)
        except (OSError, OverflowError, ValueError):
            pass
    if isinstance(value, str) and value.strip():
        raw_ts = value.strip()
        if raw_ts.endswith("Z"):
            raw_ts = f"{raw_ts[:-1]}+00:00"
        with contextlib.suppress(ValueError):
            parsed = datetime.fromisoformat(raw_ts)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed
    return datetime.now(UTC)


class DefaultDouyinEventParser:
    """Default parser for normalized Douyin relay / passive browser bridge event objects."""

    def parse(self, raw: dict[str, Any]) -> StreamEvent | None:
        if not isinstance(raw, dict):
            return None

        raw_type = (
            str(raw.get("type") or raw.get("event_type") or raw.get("event") or "").strip().lower()
        )
        event_type = _TYPE_MAPPING.get(raw_type)
        if event_type is None:
            return None

        user = raw.get("user") if isinstance(raw.get("user"), dict) else {}
        user_id = _as_optional_str(
            raw.get("user_id") or raw.get("uid") or user.get("id") or user.get("user_id")
        )
        user_name = str(
            raw.get("user_name")
            or raw.get("nickname")
            or raw.get("uname")
            or user.get("name")
            or user.get("nickname")
            or ""
        )

        content_raw = (
            raw.get("content") or raw.get("text") or raw.get("message") or raw.get("msg") or ""
        )
        content = str(content_raw).strip()[:MAX_PARSED_TEXT_CHARS]

        gift_name: str | None = None
        gift_count = 1
        amount_cny: float | None = None

        if event_type == EventType.GIFT:
            gift_name = _as_optional_str(raw.get("gift_name") or raw.get("gift"))
            gift_count = max(
                1, _as_int(raw.get("gift_count") or raw.get("count") or raw.get("num"), 1)
            )
            amount_cny = _as_optional_float(
                raw.get("amount_cny") if "amount_cny" in raw else raw.get("price")
            )
            if not content:
                content = f"送出 {gift_name or '礼物'} x{gift_count}"
        elif event_type in (EventType.SUPERCHAT, EventType.MEMBERSHIP):
            gift_name = _as_optional_str(raw.get("gift_name"))
            gift_count = max(1, _as_int(raw.get("gift_count") or raw.get("count"), 1))
            amount_cny = _as_optional_float(
                raw.get("amount_cny") if "amount_cny" in raw else raw.get("price")
            )
            if event_type == EventType.MEMBERSHIP and not content:
                content = f"开通 {gift_name or '会员'}"
        elif event_type == EventType.DANMAKU:
            if not content:
                return None
        else:
            if not content:
                content = _DEFAULT_CONTENT.get(event_type, "")

        dedupe_key = _as_optional_str(raw.get("dedupe_key") or raw.get("msg_id") or raw.get("id"))
        metadata: dict[str, Any] = {"raw_type": raw_type}
        if isinstance(raw.get("metadata"), dict):
            metadata.update(raw["metadata"])
        if event_type == EventType.GIFT:
            batch_combo = _as_optional_str(raw.get("batch_combo_id"))
            combo_id = _as_optional_str(raw.get("combo_id"))
            if batch_combo:
                metadata["batch_combo_id"] = batch_combo
            if combo_id:
                metadata["combo_id"] = combo_id

        return StreamEvent(
            platform=Platform.DOUYIN,
            event_type=event_type,
            priority=default_priority_for(event_type),
            timestamp=_parse_timestamp(raw.get("timestamp")),
            user_id=user_id,
            user_name=user_name,
            content=content,
            amount_cny=amount_cny,
            gift_name=gift_name,
            gift_count=gift_count,
            dedupe_key=dedupe_key,
            metadata=metadata,
        )


class DouyinAdapterConfig(BaseModel):
    """Configuration for ``DouyinDanmakuAdapter``."""

    mode: Literal["relay_ws", "cdp_bridge"] = "relay_ws"
    ws_url: str = "ws://127.0.0.1:9527"
    cdp_http_url: str = "http://127.0.0.1:9222"
    target_url_substring: str = "live.douyin.com"
    console_prefix: str = "[OPENVTS_DOUYIN]"
    reconnect_initial_seconds: float = Field(default=1.0, gt=0.0)
    reconnect_max_seconds: float = Field(default=30.0, gt=0.0)


class DouyinDanmakuAdapter:
    """Async Douyin adapter supporting local WS relay and passive read-only CDP observation.

    CDP mode strictly observes console events emitted by the user's own already-opened tab
    without navigating, injecting scripts, accessing credentials, or interacting with anti-bot
    challenges.
    """

    platform: Platform = Platform.DOUYIN

    def __init__(
        self,
        config: DouyinAdapterConfig | None = None,
        *,
        parser: DouyinEventParser | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or DouyinAdapterConfig()
        self._parser: DouyinEventParser = parser or DefaultDouyinEventParser()
        self._http_transport = http_transport
        self._on_event: Callable[[StreamEvent], Any] | None = None
        self._stop_event: asyncio.Event | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._running = False
        self._connected = False
        self._events_received = 0
        self._reconnect_count = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self, on_event: Callable[[StreamEvent], Any]) -> None:
        """Start receiving Douyin events in the background."""
        if self._running:
            return
        self._on_event = on_event
        self._stop_event = asyncio.Event()
        self._running = True
        self._last_error = None
        self._runner_task = asyncio.create_task(self._run_loop(), name="douyin-danmaku-adapter")

    async def stop(self) -> None:
        """Stop the adapter and cancel any active listener loop."""
        if not self._running and self._runner_task is None:
            return
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._runner_task
        self._runner_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._connected = False

    def get_status(self) -> dict[str, Any]:
        """Return non-sensitive runtime status snapshot."""
        return {
            "platform": self.platform.value,
            "mode": self.config.mode,
            "running": self._running,
            "connected": self._connected,
            "events_received": self._events_received,
            "reconnect_count": self._reconnect_count,
            "last_error": self._last_error,
        }

    async def _dispatch_event(self, event: StreamEvent) -> None:
        callback = self._on_event
        if callback is None:
            return
        self._events_received += 1
        try:
            result = callback(event)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Douyin event callback failed: %s", redact_secret(str(exc)))

    async def _emit_parsed_payload(self, payload: Any) -> None:
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                event = self._parser.parse(item)
            except Exception as exc:
                logger.warning("Douyin parser error: %s", redact_secret(str(exc)))
                continue
            if event is not None:
                await self._dispatch_event(event)

    async def _discover_cdp_ws_url(self) -> str:
        discovery_url = f"{self.config.cdp_http_url.rstrip('/')}/json"
        async with httpx.AsyncClient(transport=self._http_transport, timeout=10.0) as client:
            response = await client.get(discovery_url)
            response.raise_for_status()
            targets = response.json()

        if not isinstance(targets, list):
            raise RuntimeError("CDP /json endpoint did not return a target list")

        fallback_ws_url: str | None = None
        for target in targets:
            if not isinstance(target, dict):
                continue
            url = str(target.get("url") or "")
            ws_url = str(target.get("webSocketDebuggerUrl") or "")
            if not ws_url or self.config.target_url_substring not in url:
                continue
            if target.get("type") == "page":
                return ws_url
            if fallback_ws_url is None:
                fallback_ws_url = ws_url

        if fallback_ws_url:
            return fallback_ws_url
        safe_url = redact_secret(discovery_url)
        raise RuntimeError(
            f"No CDP target matching '{self.config.target_url_substring}' found at {safe_url}"
        )

    def _extract_console_payloads(self, message: dict[str, Any]) -> list[Any]:
        params = message.get("params")
        if not isinstance(params, dict):
            return []
        args = params.get("args")
        if not isinstance(args, list):
            return []

        prefix = self.config.console_prefix
        extracted: list[Any] = []
        idx = 0
        while idx < len(args):
            arg = args[idx]
            idx += 1
            if not isinstance(arg, dict) or arg.get("type") != "string":
                continue
            value = arg.get("value")
            if not isinstance(value, str):
                continue
            if not value.startswith(prefix):
                continue
            remainder = value[len(prefix) :].strip()
            if not remainder and idx < len(args):
                next_arg = args[idx]
                if (
                    isinstance(next_arg, dict)
                    and next_arg.get("type") == "string"
                    and isinstance(next_arg.get("value"), str)
                ):
                    remainder = next_arg["value"].strip()
                    idx += 1
            if not remainder:
                continue
            try:
                extracted.append(json.loads(remainder))
            except json.JSONDecodeError as exc:
                logger.debug("Skipping unparseable Douyin CDP console payload: %s", exc)
        return extracted

    async def _run_relay_session(self, stop_event: asyncio.Event) -> None:
        async with connect(self.config.ws_url) as ws:
            self._connected = True
            try:
                async for raw_message in ws:
                    if stop_event.is_set():
                        break
                    text = (
                        raw_message
                        if isinstance(raw_message, str)
                        else bytes(raw_message).decode("utf-8", errors="ignore")
                    )
                    try:
                        payload = json.loads(text)
                    except json.JSONDecodeError as exc:
                        logger.debug("Skipping invalid JSON from Douyin relay WS: %s", exc)
                        continue
                    await self._emit_parsed_payload(payload)
            finally:
                self._connected = False

    async def _run_cdp_session(self, stop_event: asyncio.Event) -> None:
        ws_url = await self._discover_cdp_ws_url()
        async with connect(ws_url) as ws:
            self._connected = True
            try:
                # Passive read-only subscription to console output only.
                await ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
                async for raw_message in ws:
                    if stop_event.is_set():
                        break
                    text = (
                        raw_message
                        if isinstance(raw_message, str)
                        else bytes(raw_message).decode("utf-8", errors="ignore")
                    )
                    try:
                        message = json.loads(text)
                    except json.JSONDecodeError as exc:
                        logger.debug("Skipping invalid JSON from CDP socket: %s", exc)
                        continue
                    if (
                        isinstance(message, dict)
                        and message.get("method") == "Runtime.consoleAPICalled"
                    ):
                        for payload in self._extract_console_payloads(message):
                            await self._emit_parsed_payload(payload)
                        continue
                    # Skip standard CDP command acknowledgement envelopes.
                    if (
                        isinstance(message, dict)
                        and "id" in message
                        and ("result" in message or "error" in message)
                    ):
                        continue
                    # Also accept direct custom plugin JSON messages (object or list).
                    await self._emit_parsed_payload(message)
            finally:
                self._connected = False

    async def _run_loop(self) -> None:
        assert self._stop_event is not None
        stop_event = self._stop_event
        delay = self.config.reconnect_initial_seconds
        first_attempt = True

        while not stop_event.is_set():
            if not first_attempt:
                self._reconnect_count += 1
            first_attempt = False

            try:
                if self.config.mode == "cdp_bridge":
                    await self._run_cdp_session(stop_event)
                else:
                    await self._run_relay_session(stop_event)
                if stop_event.is_set():
                    break
                delay = self.config.reconnect_initial_seconds
            except asyncio.CancelledError:
                raise
            except (
                ConnectionClosed,
                WebSocketException,
                httpx.HTTPError,
                OSError,
                RuntimeError,
            ) as exc:
                safe_msg = redact_secret(str(exc))
                self._last_error = safe_msg
                logger.warning(
                    "Douyin adapter disconnected (%s); reconnecting in %.2fs", safe_msg, delay
                )
            except Exception as exc:
                safe_msg = redact_secret(str(exc))
                self._last_error = safe_msg
                logger.error("Unexpected error in Douyin adapter: %s", safe_msg)

            if stop_event.is_set():
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
            delay = min(delay * 2.0, self.config.reconnect_max_seconds)

        self._connected = False
        self._running = False


__all__ = [
    "DefaultDouyinEventParser",
    "DouyinAdapterConfig",
    "DouyinDanmakuAdapter",
    "DouyinEventParser",
]
