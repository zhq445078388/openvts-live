"""Async Bilibili danmaku adapter supporting official Open Live and Web WS protocols."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import inspect
import json
import logging
import struct
import time
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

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

BILI_HEADER_STRUCT = struct.Struct("!IHHII")
BILI_HEADER_LEN = BILI_HEADER_STRUCT.size

OP_HEARTBEAT = 2
OP_HEARTBEAT_REPLY = 3
OP_MESSAGE = 5
OP_AUTH = 7
OP_AUTH_REPLY = 8

PROTO_JSON = 0
PROTO_INT = 1
PROTO_ZLIB = 2
PROTO_BROTLI = 3

MAX_DECOMPRESSED_BYTES = 8 * 1024 * 1024
MAX_NESTED_DEPTH = 4
MAX_PARSED_TEXT_CHARS = 2000
DEFAULT_WEB_WS_URL = "wss://broadcastlv.chat.bilibili.com/sub"

_GUARD_LEVEL_NAMES: dict[int, str] = {
    1: "总督",
    2: "提督",
    3: "舰长",
}

_brotli_warning_logged = False


@dataclass(slots=True)
class BilibiliPacket:
    """Decoded Bilibili binary WebSocket frame."""

    proto_ver: int
    operation: int
    seq: int
    body: bytes


def encode_bili_packet(
    operation: int,
    body: bytes | str | dict[str, Any] = b"",
    *,
    proto_ver: int = PROTO_JSON,
    seq: int = 1,
) -> bytes:
    """Encode a single Bilibili WebSocket packet with its 16-byte big-endian header."""
    if isinstance(body, dict):
        payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    elif isinstance(body, str):
        payload = body.encode("utf-8")
    else:
        payload = bytes(body)

    header = BILI_HEADER_STRUCT.pack(
        BILI_HEADER_LEN + len(payload),
        BILI_HEADER_LEN,
        proto_ver,
        operation,
        seq,
    )
    return header + payload


def _safe_zlib_decompress(data: bytes, max_bytes: int) -> bytes:
    """Decompress zlib data while enforcing a strict output byte ceiling."""
    if max_bytes <= 0:
        raise ValueError("zlib decompressed payload exceeds remaining budget")
    decompressor = zlib.decompressobj()
    try:
        output = decompressor.decompress(data, max_bytes + 1)
    except zlib.error as exc:
        raise ValueError(f"invalid zlib payload: {exc}") from exc
    if len(output) > max_bytes or decompressor.unconsumed_tail:
        raise ValueError(f"zlib decompressed payload exceeds limit ({max_bytes} bytes)")
    if not decompressor.eof:
        try:
            tail = decompressor.flush()
        except zlib.error as exc:
            raise ValueError(f"invalid zlib trailer: {exc}") from exc
        if len(output) + len(tail) > max_bytes:
            raise ValueError(f"zlib decompressed payload exceeds limit ({max_bytes} bytes)")
        output += tail
    return output


def _safe_brotli_decompress(data: bytes, max_bytes: int) -> bytes | None:
    """Decompress brotli data if optional ``brotli`` package is installed."""
    global _brotli_warning_logged
    try:
        import brotli  # type: ignore[import-not-found]
    except ImportError:
        if not _brotli_warning_logged:
            logger.warning(
                "Received brotli-compressed Bilibili frame (proto_ver=3), "
                "but optional package 'brotli' is not installed; skipping frame."
            )
            _brotli_warning_logged = True
        return None

    if max_bytes <= 0:
        raise ValueError("brotli decompressed payload exceeds remaining budget")

    decompressor = brotli.Decompressor()
    try:
        try:
            output = decompressor.process(data, output_buffer_limit=max_bytes + 1)
        except TypeError:
            if not _brotli_warning_logged:
                logger.warning(
                    "Installed 'brotli' lacks output_buffer_limit support; "
                    "skipping brotli-compressed frame to avoid unbounded decompression."
                )
                _brotli_warning_logged = True
            return None
    except Exception as exc:
        raise ValueError(f"invalid brotli payload: {exc}") from exc

    if len(output) > max_bytes:
        raise ValueError(f"brotli decompressed payload exceeds limit ({max_bytes} bytes)")
    return bytes(output)


def decode_bili_packets(
    data: bytes,
    *,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> list[BilibiliPacket]:
    """Decode one or more Bilibili WebSocket packets, recursively unpacking zlib/brotli frames.

    Raises ``ValueError`` when compressed payloads exceed ``max_decompressed_bytes``.
    Malformed trailing bytes and unknown protocol versions are skipped safely.
    """
    if _budget is None:
        _budget = [max_decompressed_bytes]

    packets: list[BilibiliPacket] = []
    pos = 0
    total = len(data)

    while pos + BILI_HEADER_LEN <= total:
        packet_len, header_len, proto_ver, operation, seq = BILI_HEADER_STRUCT.unpack_from(
            data, pos
        )
        if header_len < BILI_HEADER_LEN or packet_len < header_len or pos + packet_len > total:
            logger.debug(
                "Stopping Bilibili packet decode at offset %d "
                "(packet_len=%d, header_len=%d, len=%d)",
                pos,
                packet_len,
                header_len,
                total,
            )
            break

        body = data[pos + header_len : pos + packet_len]
        pos += packet_len

        if operation == OP_MESSAGE and proto_ver == PROTO_ZLIB:
            if _depth >= MAX_NESTED_DEPTH:
                logger.warning(
                    "Skipping zlib frame exceeding max nesting depth %d", MAX_NESTED_DEPTH
                )
                continue
            decompressed = _safe_zlib_decompress(body, _budget[0])
            _budget[0] -= len(decompressed)
            packets.extend(
                decode_bili_packets(
                    decompressed,
                    max_decompressed_bytes=max_decompressed_bytes,
                    _depth=_depth + 1,
                    _budget=_budget,
                )
            )
            continue

        if operation == OP_MESSAGE and proto_ver == PROTO_BROTLI:
            if _depth >= MAX_NESTED_DEPTH:
                logger.warning(
                    "Skipping brotli frame exceeding max nesting depth %d", MAX_NESTED_DEPTH
                )
                continue
            decompressed = _safe_brotli_decompress(body, _budget[0])
            if decompressed is None:
                continue
            _budget[0] -= len(decompressed)
            packets.extend(
                decode_bili_packets(
                    decompressed,
                    max_decompressed_bytes=max_decompressed_bytes,
                    _depth=_depth + 1,
                    _budget=_budget,
                )
            )
            continue

        packets.append(
            BilibiliPacket(
                proto_ver=proto_ver,
                operation=operation,
                seq=seq,
                body=body,
            )
        )

    return packets


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, (int, float)) and value > 0:
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=UTC)
        except (OSError, OverflowError, ValueError):
            pass
    return datetime.now(UTC)


def _make_event(
    event_type: EventType,
    *,
    user_id: str | None = None,
    user_name: str = "",
    content: str = "",
    amount_cny: float | None = None,
    gift_name: str | None = None,
    gift_count: int = 1,
    dedupe_key: str | None = None,
    timestamp: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> StreamEvent:
    return StreamEvent(
        platform=Platform.BILIBILI,
        event_type=event_type,
        priority=default_priority_for(event_type),
        timestamp=timestamp or datetime.now(UTC),
        user_id=user_id,
        user_name=user_name,
        content=content,
        amount_cny=None if amount_cny is None else max(0.0, amount_cny),
        gift_name=gift_name,
        gift_count=max(1, gift_count),
        dedupe_key=dedupe_key,
        metadata=metadata or {},
    )


def parse_bilibili_command(cmd_payload: dict[str, Any]) -> StreamEvent | None:
    """Parse a decoded Bilibili Web or Open Live command JSON object into a ``StreamEvent``."""
    if not isinstance(cmd_payload, dict):
        return None
    cmd = str(cmd_payload.get("cmd") or "").strip()
    if not cmd:
        return None

    # --- Web protocol commands ---
    if cmd == "DANMU_MSG" or cmd.startswith("DANMU_MSG:"):
        info = cmd_payload.get("info")
        if not isinstance(info, list) or len(info) < 2:
            return None
        content = str(info[1] or "").strip()[:MAX_PARSED_TEXT_CHARS]
        if not content:
            return None
        user_info = info[2] if len(info) > 2 and isinstance(info[2], list) else []
        user_id = _as_optional_str(user_info[0]) if len(user_info) > 0 else None
        user_name = str(user_info[1] or "") if len(user_info) > 1 else ""
        header_meta = info[0] if isinstance(info[0], list) else []
        ts_val = header_meta[4] if len(header_meta) > 4 else None
        dedupe_key: str | None = None
        if len(info) > 9 and isinstance(info[9], dict) and info[9].get("ct"):
            dedupe_key = f"dm:{info[9]['ct']}:{header_meta[4] if len(header_meta) > 4 else ''}"
        return _make_event(
            EventType.DANMAKU,
            user_id=user_id,
            user_name=user_name,
            content=content,
            dedupe_key=dedupe_key,
            timestamp=_parse_timestamp(ts_val),
            metadata={"cmd": cmd},
        )

    data = cmd_payload.get("data")
    if not isinstance(data, dict):
        return None

    if cmd == "SEND_GIFT":
        user_id = _as_optional_str(data.get("uid"))
        user_name = str(data.get("uname") or "")
        gift_name = _as_optional_str(data.get("giftName") or data.get("gift_name"))
        gift_count = max(1, _as_int(data.get("num"), 1))
        coin_type = str(data.get("coin_type") or "").strip().lower()
        total_coin = _as_float(data.get("total_coin"), 0.0)
        amount_cny = (total_coin / 1000.0) if coin_type == "gold" else 0.0
        content = f"送出 {gift_name or '礼物'} x{gift_count}"
        dedupe_key = _as_optional_str(data.get("rnd") or data.get("tid"))
        gift_meta: dict[str, Any] = {"cmd": cmd, "coin_type": coin_type}
        if data.get("batch_combo_id"):
            gift_meta["batch_combo_id"] = str(data["batch_combo_id"]).strip()
        if data.get("combo_id"):
            gift_meta["combo_id"] = str(data["combo_id"]).strip()
        return _make_event(
            EventType.GIFT,
            user_id=user_id,
            user_name=user_name,
            content=content,
            amount_cny=amount_cny,
            gift_name=gift_name,
            gift_count=gift_count,
            dedupe_key=dedupe_key,
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata=gift_meta,
        )

    if cmd == "SUPER_CHAT_MESSAGE":
        user_info = data.get("user_info") if isinstance(data.get("user_info"), dict) else {}
        user_id = _as_optional_str(data.get("uid") or user_info.get("uid"))
        user_name = str(user_info.get("uname") or data.get("uname") or "")
        content = str(data.get("message") or "").strip()[:MAX_PARSED_TEXT_CHARS]
        amount_cny = _as_float(data.get("price"), 0.0)
        dedupe_key = _as_optional_str(data.get("id"))
        return _make_event(
            EventType.SUPERCHAT,
            user_id=user_id,
            user_name=user_name,
            content=content,
            amount_cny=amount_cny,
            dedupe_key=dedupe_key,
            timestamp=_parse_timestamp(data.get("ts") or data.get("start_time")),
            metadata={"cmd": cmd},
        )

    if cmd == "GUARD_BUY":
        user_id = _as_optional_str(data.get("uid"))
        user_name = str(data.get("username") or data.get("uname") or "")
        guard_level = _as_int(data.get("guard_level"), 3)
        gift_name = _as_optional_str(data.get("gift_name")) or _GUARD_LEVEL_NAMES.get(
            guard_level, "舰长"
        )
        gift_count = max(1, _as_int(data.get("num"), 1))
        amount_cny = _as_float(data.get("price"), 0.0) / 1000.0
        content = f"开通 {gift_name} x{gift_count}"
        start_time = data.get("start_time")
        dedupe_key = f"guard:{user_id}:{start_time}:{gift_name}" if user_id and start_time else None
        return _make_event(
            EventType.MEMBERSHIP,
            user_id=user_id,
            user_name=user_name,
            content=content,
            amount_cny=amount_cny,
            gift_name=gift_name,
            gift_count=gift_count,
            dedupe_key=dedupe_key,
            timestamp=_parse_timestamp(start_time),
            metadata={"cmd": cmd, "guard_level": guard_level},
        )

    if cmd == "INTERACT_WORD":
        msg_type = _as_int(data.get("msg_type"), 1)
        event_type = EventType.FOLLOW if msg_type == 2 else EventType.ENTER
        user_id = _as_optional_str(data.get("uid"))
        user_name = str(data.get("uname") or "")
        content = "关注了直播间" if event_type == EventType.FOLLOW else "进入了直播间"
        return _make_event(
            event_type,
            user_id=user_id,
            user_name=user_name,
            content=content,
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata={"cmd": cmd, "msg_type": msg_type},
        )

    # --- Official Open Live commands ---
    if cmd == "LIVE_OPEN_PLATFORM_DM":
        content = str(data.get("msg") or "").strip()[:MAX_PARSED_TEXT_CHARS]
        if not content:
            return None
        return _make_event(
            EventType.DANMAKU,
            user_id=_as_optional_str(data.get("open_id") or data.get("uid")),
            user_name=str(data.get("uname") or ""),
            content=content,
            dedupe_key=_as_optional_str(data.get("msg_id")),
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata={"cmd": cmd, "room_id": data.get("room_id")},
        )

    if cmd == "LIVE_OPEN_PLATFORM_SEND_GIFT":
        gift_name = _as_optional_str(data.get("gift_name"))
        gift_count = max(1, _as_int(data.get("gift_num") or data.get("num"), 1))
        paid = bool(data.get("paid", True))
        if not paid:
            amount_cny = 0.0
        elif data.get("r_price") is not None:
            amount_cny = _as_float(data.get("r_price"), 0.0) / 1000.0
        elif data.get("total_coin") is not None:
            amount_cny = _as_float(data.get("total_coin"), 0.0) / 1000.0
        else:
            amount_cny = (_as_float(data.get("price"), 0.0) * gift_count) / 1000.0
        content = f"送出 {gift_name or '礼物'} x{gift_count}"
        open_gift_meta: dict[str, Any] = {
            "cmd": cmd,
            "paid": paid,
            "room_id": data.get("room_id"),
        }
        if data.get("batch_combo_id"):
            open_gift_meta["batch_combo_id"] = str(data["batch_combo_id"]).strip()
        if data.get("combo_id"):
            open_gift_meta["combo_id"] = str(data["combo_id"]).strip()
        return _make_event(
            EventType.GIFT,
            user_id=_as_optional_str(data.get("open_id") or data.get("uid")),
            user_name=str(data.get("uname") or ""),
            content=content,
            amount_cny=amount_cny,
            gift_name=gift_name,
            gift_count=gift_count,
            dedupe_key=_as_optional_str(data.get("msg_id")),
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata=open_gift_meta,
        )

    if cmd == "LIVE_OPEN_PLATFORM_SUPER_CHAT":
        raw_sc = str(data.get("message") or data.get("msg") or "")
        content = raw_sc.strip()[:MAX_PARSED_TEXT_CHARS]
        amount_raw = data.get("rmb") if data.get("rmb") is not None else data.get("price")
        amount_cny = _as_float(amount_raw, 0.0)
        return _make_event(
            EventType.SUPERCHAT,
            user_id=_as_optional_str(data.get("open_id") or data.get("uid")),
            user_name=str(data.get("uname") or ""),
            content=content,
            amount_cny=amount_cny,
            dedupe_key=_as_optional_str(data.get("msg_id") or data.get("message_id")),
            timestamp=_parse_timestamp(data.get("timestamp") or data.get("start_time")),
            metadata={"cmd": cmd, "room_id": data.get("room_id")},
        )

    if cmd == "LIVE_OPEN_PLATFORM_GUARD":
        user_info = data.get("user_info") if isinstance(data.get("user_info"), dict) else {}
        guard_level = _as_int(data.get("guard_level"), 3)
        guard_num = max(1, _as_int(data.get("guard_num"), 1))
        guard_unit = str(data.get("guard_unit") or "月")
        gift_name = _as_optional_str(data.get("guard_name")) or _GUARD_LEVEL_NAMES.get(
            guard_level, "舰长"
        )
        amount_cny = _as_float(data.get("price"), 0.0) / 1000.0
        content = f"开通 {gift_name} {guard_num}{guard_unit}"
        return _make_event(
            EventType.MEMBERSHIP,
            user_id=_as_optional_str(
                user_info.get("open_id") or data.get("open_id") or user_info.get("uid")
            ),
            user_name=str(user_info.get("uname") or data.get("uname") or ""),
            content=content,
            amount_cny=amount_cny,
            gift_name=gift_name,
            gift_count=guard_num,
            dedupe_key=_as_optional_str(data.get("msg_id")),
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata={"cmd": cmd, "guard_level": guard_level, "guard_unit": guard_unit},
        )

    if cmd == "LIVE_OPEN_PLATFORM_LIKE":
        like_text = str(data.get("like_text") or "点赞了直播间").strip()
        like_count = max(1, _as_int(data.get("like_count"), 1))
        content = f"{like_text} x{like_count}" if like_count > 1 else like_text
        return _make_event(
            EventType.LIKE,
            user_id=_as_optional_str(data.get("open_id") or data.get("uid")),
            user_name=str(data.get("uname") or ""),
            content=content,
            dedupe_key=_as_optional_str(data.get("msg_id")),
            timestamp=_parse_timestamp(data.get("timestamp")),
            metadata={"cmd": cmd, "like_count": like_count},
        )

    return None


def build_open_live_headers(
    body_bytes: bytes,
    access_key_id: str,
    access_key_secret: str,
    *,
    timestamp: int | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    """Build HMAC-SHA256 signed HTTP headers per the Bilibili Open Live API specification."""
    content_md5 = hashlib.md5(body_bytes).hexdigest()
    sig_timestamp = str(int(time.time()) if timestamp is None else timestamp)
    sig_nonce = uuid.uuid4().hex if nonce is None else nonce

    signed_headers = {
        "x-bili-accesskeyid": access_key_id,
        "x-bili-content-md5": content_md5,
        "x-bili-signature-method": "HMAC-SHA256",
        "x-bili-signature-nonce": sig_nonce,
        "x-bili-signature-version": "1.0",
        "x-bili-timestamp": sig_timestamp,
    }
    header_str = "\n".join(f"{key}:{signed_headers[key]}" for key in sorted(signed_headers))
    signature = hmac.new(
        access_key_secret.encode("utf-8"),
        header_str.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        **signed_headers,
        "Authorization": signature,
    }


class BilibiliAdapterConfig(BaseModel):
    """Configuration for ``BilibiliDanmakuAdapter``."""

    mode: Literal["open_live", "web"] = "web"
    room_id: int = 0
    ws_url: str = ""
    open_live_api_base: str = "https://live-open.biliapi.com"
    app_id: int = 0
    access_key_id: str = ""
    access_key_secret: str = ""
    auth_code: str = ""
    cookie: str = ""
    heartbeat_seconds: float = Field(default=25.0, gt=0.0)
    reconnect_initial_seconds: float = Field(default=1.0, gt=0.0)
    reconnect_max_seconds: float = Field(default=30.0, gt=0.0)


class BilibiliDanmakuAdapter:
    """Async Bilibili danmaku adapter supporting Web WS and official Open Live modes."""

    platform: Platform = Platform.BILIBILI

    def __init__(
        self,
        config: BilibiliAdapterConfig | None = None,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or BilibiliAdapterConfig()
        self._http_transport = http_transport
        self._on_event: Callable[[StreamEvent], Any] | None = None
        self._stop_event: asyncio.Event | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._running = False
        self._connected = False
        self._game_id: str | None = None
        self._popularity = 0
        self._events_received = 0
        self._reconnect_count = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _redact(self, text: str) -> str:
        sanitized = redact_secret(text)
        for secret in (
            self.config.access_key_id,
            self.config.access_key_secret,
            self.config.auth_code,
            self.config.cookie,
        ):
            sanitized = redact_secret(sanitized, secret)
        return sanitized

    def _record_error(self, message: str) -> str:
        sanitized = self._redact(message)
        self._last_error = sanitized
        return sanitized

    async def start(self, on_event: Callable[[StreamEvent], Any]) -> None:
        """Start consuming Bilibili events in the background."""
        if self._running:
            return
        self._on_event = on_event
        self._stop_event = asyncio.Event()
        self._running = True
        self._last_error = None
        self._runner_task = asyncio.create_task(self._run_loop(), name="bilibili-danmaku-adapter")

    async def stop(self) -> None:
        """Stop the adapter, cancel background tasks, and end any active Open Live session."""
        if not self._running and self._runner_task is None and not self._game_id:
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
        if self._game_id:
            game_id = self._game_id
            self._game_id = None
            await self._open_live_end(game_id)

    def get_status(self) -> dict[str, Any]:
        """Return non-sensitive runtime status snapshot."""
        return {
            "platform": self.platform.value,
            "mode": self.config.mode,
            "running": self._running,
            "connected": self._connected,
            "room_id": self.config.room_id,
            "popularity": self._popularity,
            "events_received": self._events_received,
            "reconnect_count": self._reconnect_count,
            "game_id_active": bool(self._game_id),
            "last_error": self._last_error,
        }

    async def _post_open_live(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.config.open_live_api_base.rstrip('/')}{path}"
        body_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = build_open_live_headers(
            body_bytes,
            self.config.access_key_id,
            self.config.access_key_secret,
        )
        async with httpx.AsyncClient(transport=self._http_transport, timeout=15.0) as client:
            response = await client.post(url, content=body_bytes, headers=headers)
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Open Live {path} returned non-object JSON")
        return data

    async def _open_live_start(self) -> tuple[str, str, str]:
        data = await self._post_open_live(
            "/v2/app/start",
            {"code": self.config.auth_code, "app_id": self.config.app_id},
        )
        if data.get("code") != 0:
            raise RuntimeError(
                self._redact(
                    f"Open Live /v2/app/start failed: code={data.get('code')} "
                    f"message={data.get('message', '')}"
                )
            )
        inner = data.get("data")
        if not isinstance(inner, dict):
            raise RuntimeError("Open Live /v2/app/start missing data object")
        game_info = inner.get("game_info") or {}
        ws_info = inner.get("websocket_info") or {}
        game_id = str(game_info.get("game_id") or "")
        wss_links = ws_info.get("wss_link") or []
        auth_body = str(ws_info.get("auth_body") or "")
        ws_url = self.config.ws_url or (str(wss_links[0]) if wss_links else "")
        if not ws_url or not auth_body:
            raise RuntimeError("Open Live /v2/app/start missing websocket_info fields")
        return game_id, ws_url, auth_body

    async def _open_live_heartbeat(self, game_id: str) -> None:
        try:
            data = await self._post_open_live("/v2/app/heartbeat", {"game_id": game_id})
            if data.get("code") != 0:
                logger.warning(
                    "Open Live heartbeat returned non-zero code=%s message=%s",
                    data.get("code"),
                    self._redact(str(data.get("message", ""))),
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Open Live heartbeat failed: %s", self._redact(str(exc)))

    async def _open_live_end(self, game_id: str) -> None:
        try:
            data = await self._post_open_live(
                "/v2/app/end",
                {"app_id": self.config.app_id, "game_id": game_id},
            )
            if data.get("code") != 0:
                logger.warning(
                    "Open Live /v2/app/end returned non-zero code=%s message=%s",
                    data.get("code"),
                    self._redact(str(data.get("message", ""))),
                )
        except Exception as exc:
            logger.warning("Open Live /v2/app/end failed: %s", self._redact(str(exc)))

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
            logger.warning("Bilibili event callback failed: %s", self._redact(str(exc)))

    async def _run_heartbeat_loop(
        self, ws: Any, stop_event: asyncio.Event, game_id: str | None
    ) -> None:
        seq = 2
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.config.heartbeat_seconds)
                return
            except TimeoutError:
                pass
            packet = encode_bili_packet(OP_HEARTBEAT, b"", proto_ver=PROTO_INT, seq=seq)
            seq += 1
            await ws.send(packet)
            if game_id:
                await self._open_live_heartbeat(game_id)

    async def _run_session(self, stop_event: asyncio.Event) -> None:
        additional_headers: dict[str, str] | None = None
        game_id: str | None = None

        if self.config.mode == "open_live":
            game_id, ws_url, auth_body = await self._open_live_start()
            self._game_id = game_id or None
            auth_payload: bytes | str | dict[str, Any] = auth_body
        else:
            ws_url = self.config.ws_url or DEFAULT_WEB_WS_URL
            auth_payload = {
                "uid": 0,
                "roomid": self.config.room_id,
                "protover": PROTO_ZLIB,
                "platform": "web",
                "type": 2,
            }
            if self.config.cookie:
                additional_headers = {"Cookie": self.config.cookie}

        connect_kwargs: dict[str, Any] = {"max_size": MAX_DECOMPRESSED_BYTES}
        if additional_headers:
            connect_kwargs["additional_headers"] = additional_headers

        try:
            async with connect(ws_url, **connect_kwargs) as ws:
                self._connected = True
                auth_packet = encode_bili_packet(OP_AUTH, auth_payload, proto_ver=PROTO_INT, seq=1)
                await ws.send(auth_packet)
                heartbeat_task = asyncio.create_task(
                    self._run_heartbeat_loop(ws, stop_event, self._game_id),
                    name="bilibili-danmaku-heartbeat",
                )
                try:
                    async for raw_message in ws:
                        if stop_event.is_set():
                            break
                        if isinstance(raw_message, str):
                            raw_bytes = raw_message.encode("utf-8")
                        else:
                            raw_bytes = bytes(raw_message)
                        try:
                            packets = decode_bili_packets(raw_bytes)
                        except ValueError as exc:
                            logger.warning(
                                "Dropped unsafe/invalid Bilibili frame: %s",
                                self._redact(str(exc)),
                            )
                            continue
                        for packet in packets:
                            await self._handle_packet(packet)
                finally:
                    heartbeat_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await heartbeat_task
        finally:
            self._connected = False
            if self._game_id and not stop_event.is_set():
                ended_id = self._game_id
                self._game_id = None
                await self._open_live_end(ended_id)

    async def _handle_packet(self, packet: BilibiliPacket) -> None:
        if packet.operation == OP_HEARTBEAT_REPLY:
            if len(packet.body) >= 4:
                self._popularity = struct.unpack_from("!I", packet.body, 0)[0]
            return

        if packet.operation == OP_AUTH_REPLY:
            logger.debug("Bilibili auth reply received: %s", packet.body[:120])
            return

        if packet.operation != OP_MESSAGE:
            return

        try:
            payload = json.loads(packet.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.debug("Skipping non-JSON Bilibili message frame: %s", exc)
            return

        if isinstance(payload, dict):
            event = parse_bilibili_command(payload)
            if event is not None:
                await self._dispatch_event(event)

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
                await self._run_session(stop_event)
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
                safe_msg = self._record_error(str(exc))
                logger.warning(
                    "Bilibili adapter disconnected (%s); reconnecting in %.2fs", safe_msg, delay
                )
            except Exception as exc:
                safe_msg = self._record_error(str(exc))
                logger.error("Unexpected error in Bilibili adapter: %s", safe_msg)

            if stop_event.is_set():
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
            delay = min(delay * 2.0, self.config.reconnect_max_seconds)

        self._connected = False
        self._running = False


__all__ = [
    "BILI_HEADER_LEN",
    "BILI_HEADER_STRUCT",
    "BilibiliAdapterConfig",
    "BilibiliDanmakuAdapter",
    "BilibiliPacket",
    "DEFAULT_WEB_WS_URL",
    "MAX_DECOMPRESSED_BYTES",
    "OP_AUTH",
    "OP_AUTH_REPLY",
    "OP_HEARTBEAT",
    "OP_HEARTBEAT_REPLY",
    "OP_MESSAGE",
    "PROTO_BROTLI",
    "PROTO_INT",
    "PROTO_JSON",
    "PROTO_ZLIB",
    "build_open_live_headers",
    "decode_bili_packets",
    "encode_bili_packet",
    "parse_bilibili_command",
]
