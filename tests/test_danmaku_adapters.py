"""Tests for Bilibili and Douyin danmaku adapters."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import struct
import zlib
from typing import Any

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

import openvts_live.danmaku.bilibili as bili_mod
from openvts_live.danmaku.bilibili import (
    BILI_HEADER_LEN,
    BILI_HEADER_STRUCT,
    OP_AUTH,
    OP_AUTH_REPLY,
    OP_HEARTBEAT,
    OP_HEARTBEAT_REPLY,
    OP_MESSAGE,
    PROTO_BROTLI,
    PROTO_INT,
    PROTO_JSON,
    PROTO_ZLIB,
    BilibiliAdapterConfig,
    BilibiliDanmakuAdapter,
    build_open_live_headers,
    decode_bili_packets,
    encode_bili_packet,
    parse_bilibili_command,
)
from openvts_live.danmaku.douyin import (
    DefaultDouyinEventParser,
    DouyinAdapterConfig,
    DouyinDanmakuAdapter,
)
from openvts_live.models.events import (
    EventPriority,
    EventType,
    Platform,
    StreamEvent,
    default_priority_for,
)


async def _wait_until(predicate: Any, *, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_bili_packet_roundtrip_and_nested_zlib() -> None:
    pkt1 = encode_bili_packet(OP_MESSAGE, {"cmd": "DANMU_MSG", "info": [[], "hello"]}, seq=7)
    pkt2 = encode_bili_packet(OP_HEARTBEAT_REPLY, struct.pack("!I", 42), proto_ver=PROTO_INT, seq=8)

    decoded = decode_bili_packets(pkt1 + pkt2)
    assert len(decoded) == 2
    assert decoded[0].operation == OP_MESSAGE
    assert decoded[0].proto_ver == PROTO_JSON
    assert decoded[0].seq == 7
    assert json.loads(decoded[0].body.decode("utf-8"))["info"][1] == "hello"
    assert decoded[1].operation == OP_HEARTBEAT_REPLY
    assert struct.unpack("!I", decoded[1].body)[0] == 42

    # Double-nested zlib compressed frames.
    inner_compressed = encode_bili_packet(
        OP_MESSAGE,
        zlib.compress(pkt1 + pkt1),
        proto_ver=PROTO_ZLIB,
        seq=2,
    )
    outer_compressed = encode_bili_packet(
        OP_MESSAGE,
        zlib.compress(inner_compressed),
        proto_ver=PROTO_ZLIB,
        seq=3,
    )
    unpacked = decode_bili_packets(outer_compressed)
    assert len(unpacked) == 2
    assert all(pkt.operation == OP_MESSAGE for pkt in unpacked)


def test_bili_packet_decompression_bomb_guard() -> None:
    huge_raw = b"A" * (128 * 1024)
    bomb_frame = encode_bili_packet(
        OP_MESSAGE,
        zlib.compress(huge_raw),
        proto_ver=PROTO_ZLIB,
        seq=1,
    )
    with pytest.raises(ValueError, match="exceeds"):
        decode_bili_packets(bomb_frame, max_decompressed_bytes=4096)

    # Cumulative budget guard across multiple frames in one batch.
    half = b"B" * 3000
    batch = encode_bili_packet(OP_MESSAGE, zlib.compress(half), proto_ver=PROTO_ZLIB) * 2
    with pytest.raises(ValueError, match="exceeds"):
        decode_bili_packets(batch, max_decompressed_bytes=4096)


def test_bili_packet_unknown_proto_truncated_and_brotli(caplog: pytest.LogCaptureFixture) -> None:
    unknown_frame = encode_bili_packet(OP_MESSAGE, b"raw-bytes", proto_ver=99, seq=5)
    truncated = BILI_HEADER_STRUCT.pack(100, BILI_HEADER_LEN, PROTO_JSON, OP_MESSAGE, 1) + b"abc"
    decoded = decode_bili_packets(unknown_frame + truncated)
    assert len(decoded) == 1
    assert decoded[0].proto_ver == 99
    assert decoded[0].body == b"raw-bytes"

    bili_mod._brotli_warning_logged = False
    brotli_frame = encode_bili_packet(OP_MESSAGE, b"\x0b\x00\x80hi\x03", proto_ver=PROTO_BROTLI)
    with caplog.at_level(logging.WARNING, logger="openvts_live.danmaku.bilibili"):
        first = decode_bili_packets(brotli_frame)
        second = decode_bili_packets(brotli_frame)
    assert first == []
    assert second == []
    brotli_warnings = [rec for rec in caplog.records if "brotli" in rec.message.lower()]
    assert len(brotli_warnings) == 1


def test_build_open_live_headers_signature() -> None:
    body = b'{"code":"abc","app_id":123}'
    headers = build_open_live_headers(
        body,
        access_key_id="ak-id",
        access_key_secret="ak-secret",
        timestamp=1700000000,
        nonce="fixed-nonce",
    )
    expected_md5 = hashlib.md5(body).hexdigest()
    sign_str = "\n".join(
        [
            "x-bili-accesskeyid:ak-id",
            f"x-bili-content-md5:{expected_md5}",
            "x-bili-signature-method:HMAC-SHA256",
            "x-bili-signature-nonce:fixed-nonce",
            "x-bili-signature-version:1.0",
            "x-bili-timestamp:1700000000",
        ]
    )
    expected_sig = hmac.new(b"ak-secret", sign_str.encode("utf-8"), hashlib.sha256).hexdigest()

    assert headers["x-bili-content-md5"] == expected_md5
    assert headers["x-bili-signature-method"] == "HMAC-SHA256"
    assert headers["x-bili-signature-version"] == "1.0"
    assert headers["x-bili-signature-nonce"] == "fixed-nonce"
    assert headers["x-bili-timestamp"] == "1700000000"
    assert headers["Authorization"] == expected_sig


def test_parse_bilibili_command_variants() -> None:
    dm = parse_bilibili_command(
        {
            "cmd": "DANMU_MSG:4:0:2:2:2:0",
            "info": [[0, 1, 25, 0, 1700000000], "你好呀", [1001, "测试观众"]],
        }
    )
    assert dm is not None
    assert dm.platform == Platform.BILIBILI
    assert dm.event_type == EventType.DANMAKU
    assert dm.user_id == "1001"
    assert dm.user_name == "测试观众"
    assert dm.content == "你好呀"

    silver_gift = parse_bilibili_command(
        {
            "cmd": "SEND_GIFT",
            "data": {
                "uid": 2,
                "uname": "银瓜子用户",
                "giftName": "辣条",
                "num": 5,
                "coin_type": "silver",
                "total_coin": 500,
            },
        }
    )
    assert silver_gift is not None
    assert silver_gift.event_type == EventType.GIFT
    assert silver_gift.amount_cny == 0.0
    assert silver_gift.gift_count == 5

    like = parse_bilibili_command(
        {
            "cmd": "LIVE_OPEN_PLATFORM_LIKE",
            "data": {
                "open_id": "oid-like",
                "uname": "点赞侠",
                "like_text": "为主播点赞了",
                "like_count": 3,
                "msg_id": "m-like",
            },
        }
    )
    assert like is not None
    assert like.event_type == EventType.LIKE
    assert like.priority == EventPriority.P3_IDLE
    assert like.content == "为主播点赞了 x3"

    assert parse_bilibili_command({"cmd": "UNKNOWN_CMD", "data": {}}) is None
    assert parse_bilibili_command({"cmd": "DANMU_MSG", "info": [[], "   "]}) is None


async def test_bilibili_web_adapter_lifecycle_events_and_reconnect() -> None:
    auth_payloads: list[dict[str, Any]] = []
    heartbeats = 0
    connection_count = 0
    received: list[StreamEvent] = []

    async def handler(ws: ServerConnection) -> None:
        nonlocal heartbeats, connection_count
        connection_count += 1
        current_conn = connection_count

        auth_raw = await ws.recv()
        assert isinstance(auth_raw, bytes)
        auth_pkts = decode_bili_packets(auth_raw)
        assert auth_pkts[0].operation == OP_AUTH
        auth_payloads.append(json.loads(auth_pkts[0].body.decode("utf-8")))
        await ws.send(encode_bili_packet(OP_AUTH_REPLY, {"code": 0}))

        if current_conn == 1:
            commands = [
                {
                    "cmd": "DANMU_MSG",
                    "info": [[0, 1, 25, 0, 1700000001], "第一条弹幕", [11, "小明"]],
                },
                {
                    "cmd": "SEND_GIFT",
                    "data": {
                        "uid": 12,
                        "uname": "小红",
                        "giftName": "小心心",
                        "num": 2,
                        "coin_type": "gold",
                        "total_coin": 2000,
                    },
                },
                {
                    "cmd": "SUPER_CHAT_MESSAGE",
                    "data": {
                        "id": 99,
                        "uid": 13,
                        "user_info": {"uname": "老板"},
                        "message": "加油主播",
                        "price": 30,
                    },
                },
                {
                    "cmd": "GUARD_BUY",
                    "data": {
                        "uid": 14,
                        "username": "舰长大人",
                        "gift_name": "舰长",
                        "num": 1,
                        "price": 198000,
                        "guard_level": 3,
                        "start_time": 1700000002,
                    },
                },
                {
                    "cmd": "INTERACT_WORD",
                    "data": {"uid": 15, "uname": "路人", "msg_type": 1},
                },
                {
                    "cmd": "INTERACT_WORD",
                    "data": {"uid": 16, "uname": "新粉", "msg_type": 2},
                },
            ]
            batch = b"".join(encode_bili_packet(OP_MESSAGE, cmd) for cmd in commands)
            await ws.send(
                encode_bili_packet(OP_MESSAGE, zlib.compress(batch), proto_ver=PROTO_ZLIB)
            )

            # Wait for at least one heartbeat before closing to trigger reconnect.
            hb_raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
            hb_pkts = decode_bili_packets(bytes(hb_raw))
            assert hb_pkts[0].operation == OP_HEARTBEAT
            heartbeats += 1
            await ws.send(
                encode_bili_packet(
                    OP_HEARTBEAT_REPLY, struct.pack("!I", 12345), proto_ver=PROTO_INT
                )
            )
            await asyncio.sleep(0.05)
            await ws.close()
        else:
            # Second connection confirms reconnect works cleanly.
            await ws.send(
                encode_bili_packet(
                    OP_MESSAGE,
                    {
                        "cmd": "DANMU_MSG",
                        "info": [[0, 1, 25, 0, 1700000010], "重连后弹幕", [20, "阿强"]],
                    },
                )
            )
            await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        adapter = BilibiliDanmakuAdapter(
            BilibiliAdapterConfig(
                mode="web",
                room_id=987654,
                ws_url=f"ws://127.0.0.1:{port}",
                heartbeat_seconds=0.1,
                reconnect_initial_seconds=0.05,
                reconnect_max_seconds=0.2,
            )
        )

        async def on_event(event: StreamEvent) -> None:
            received.append(event)

        await adapter.start(on_event)
        assert adapter.is_running
        await _wait_until(lambda: len(received) >= 7)
        await adapter.stop()

    assert not adapter.is_running
    assert auth_payloads[0]["roomid"] == 987654
    assert heartbeats >= 1
    assert connection_count >= 2

    types = [e.event_type for e in received]
    assert types == [
        EventType.DANMAKU,
        EventType.GIFT,
        EventType.SUPERCHAT,
        EventType.MEMBERSHIP,
        EventType.ENTER,
        EventType.FOLLOW,
        EventType.DANMAKU,
    ]
    assert received[1].amount_cny == pytest.approx(2.0)
    assert received[2].amount_cny == pytest.approx(30.0)
    assert received[3].amount_cny == pytest.approx(198.0)

    status = adapter.get_status()
    assert status["popularity"] == 12345
    assert status["events_received"] == 7
    assert status["reconnect_count"] >= 1


async def test_bilibili_open_live_adapter_hmac_and_redaction() -> None:
    secret = "super-secret-key-999"
    auth_code = "private-auth-code-888"
    api_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    received: list[StreamEvent] = []

    async def handler(ws: ServerConnection) -> None:
        auth_raw = await ws.recv()
        auth_pkts = decode_bili_packets(bytes(auth_raw))
        assert auth_pkts[0].operation == OP_AUTH
        assert json.loads(auth_pkts[0].body.decode("utf-8")) == {"auth_token": "tok-1"}
        await ws.send(encode_bili_packet(OP_AUTH_REPLY, {"code": 0}))

        events = [
            {
                "cmd": "LIVE_OPEN_PLATFORM_DM",
                "data": {"open_id": "u1", "uname": "观众A", "msg": "开放平台弹幕", "msg_id": "1"},
            },
            {
                "cmd": "LIVE_OPEN_PLATFORM_SEND_GIFT",
                "data": {
                    "open_id": "u2",
                    "uname": "观众B",
                    "gift_name": "火箭",
                    "gift_num": 1,
                    "paid": True,
                    "price": 10000,
                    "msg_id": "2",
                },
            },
            {
                "cmd": "LIVE_OPEN_PLATFORM_SUPER_CHAT",
                "data": {
                    "open_id": "u3",
                    "uname": "观众C",
                    "message": "开放SC",
                    "rmb": 50,
                    "msg_id": "3",
                },
            },
            {
                "cmd": "LIVE_OPEN_PLATFORM_GUARD",
                "data": {
                    "user_info": {"open_id": "u4", "uname": "观众D"},
                    "guard_level": 2,
                    "guard_num": 1,
                    "guard_unit": "月",
                    "price": 1998000,
                    "msg_id": "4",
                },
            },
        ]
        for ev in events:
            await ws.send(encode_bili_packet(OP_MESSAGE, ev))
        await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        def mock_dispatch(request: httpx.Request) -> httpx.Response:
            body_bytes = request.content
            headers = {k.lower(): v for k, v in request.headers.items()}
            payload = json.loads(body_bytes.decode("utf-8"))
            api_calls.append((request.url.path, headers, payload))

            expected = build_open_live_headers(
                body_bytes,
                "ak-123",
                secret,
                timestamp=int(headers["x-bili-timestamp"]),
                nonce=headers["x-bili-signature-nonce"],
            )
            assert headers["authorization"] == expected["Authorization"]
            assert headers["x-bili-content-md5"] == expected["x-bili-content-md5"]

            if request.url.path == "/v2/app/start":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "ok",
                        "data": {
                            "game_info": {"game_id": "game-xyz"},
                            "websocket_info": {
                                "auth_body": json.dumps({"auth_token": "tok-1"}),
                                "wss_link": [f"ws://127.0.0.1:{port}"],
                            },
                        },
                    },
                )
            if request.url.path == "/v2/app/end":
                return httpx.Response(200, json={"code": 0, "message": "ok", "data": {}})
            return httpx.Response(200, json={"code": 0, "message": "ok", "data": {}})

        adapter = BilibiliDanmakuAdapter(
            BilibiliAdapterConfig(
                mode="open_live",
                app_id=555,
                access_key_id="ak-123",
                access_key_secret=secret,
                auth_code=auth_code,
                heartbeat_seconds=10.0,
            ),
            http_transport=httpx.MockTransport(mock_dispatch),
        )
        await adapter.start(received.append)
        await _wait_until(lambda: len(received) == 4)
        await adapter.stop()

    assert [path for path, _, _ in api_calls] == ["/v2/app/start", "/v2/app/end"]
    assert api_calls[1][2] == {"app_id": 555, "game_id": "game-xyz"}
    assert [e.event_type for e in received] == [
        EventType.DANMAKU,
        EventType.GIFT,
        EventType.SUPERCHAT,
        EventType.MEMBERSHIP,
    ]
    assert received[1].amount_cny == pytest.approx(10.0)
    assert received[2].amount_cny == pytest.approx(50.0)
    assert received[3].amount_cny == pytest.approx(1998.0)
    status_json = json.dumps(adapter.get_status(), ensure_ascii=False)
    assert secret not in status_json
    assert auth_code not in status_json

    # Error path must also redact access_key_secret and auth_code.
    def fail_dispatch(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "code": 7001,
                "message": f"bad auth_code={auth_code} secret={secret}",
            },
        )

    failing = BilibiliDanmakuAdapter(
        BilibiliAdapterConfig(
            mode="open_live",
            app_id=555,
            access_key_id="ak-123",
            access_key_secret=secret,
            auth_code=auth_code,
            reconnect_initial_seconds=5.0,
        ),
        http_transport=httpx.MockTransport(fail_dispatch),
    )
    await failing.start(lambda _: None)
    await _wait_until(lambda: failing.get_status()["last_error"] is not None)
    await failing.stop()
    last_error = failing.get_status()["last_error"] or ""
    assert secret not in last_error
    assert auth_code not in last_error
    assert "[REDACTED]" in last_error


def test_default_douyin_event_parser_mappings() -> None:
    parser = DefaultDouyinEventParser()
    samples = [
        ({"type": "chat", "user_name": "a", "content": "hi"}, EventType.DANMAKU),
        ({"type": "danmaku", "nickname": "b", "text": "yo"}, EventType.DANMAKU),
        ({"type": "comment", "uname": "c", "message": "666"}, EventType.DANMAKU),
        (
            {
                "type": "gift",
                "user_name": "d",
                "gift_name": "玫瑰",
                "gift_count": 3,
                "amount_cny": 1.5,
            },
            EventType.GIFT,
        ),
        ({"type": "sc", "user_name": "e", "content": "顶", "price": 20}, EventType.SUPERCHAT),
        ({"type": "membership", "user_name": "f", "amount_cny": 19}, EventType.MEMBERSHIP),
        ({"type": "like", "user_name": "g"}, EventType.LIKE),
        ({"type": "join", "user_name": "h"}, EventType.ENTER),
        ({"type": "follow", "user_name": "i"}, EventType.FOLLOW),
    ]
    for raw, expected in samples:
        ev = parser.parse(raw)
        assert ev is not None
        assert ev.platform == Platform.DOUYIN
        assert ev.event_type == expected
        assert ev.priority == default_priority_for(expected)

    assert parser.parse({"type": "unknown"}) is None
    assert parser.parse({"type": "chat", "content": "   "}) is None


async def test_douyin_relay_ws_default_and_custom_parser() -> None:
    async def handler(ws: ServerConnection) -> None:
        await ws.send(json.dumps({"type": "danmaku", "user_name": "抖友", "content": "你好"}))
        await ws.send(
            json.dumps(
                [
                    {
                        "type": "gift",
                        "user_name": "大哥",
                        "gift_name": "墨镜",
                        "count": 2,
                        "amount_cny": 9.9,
                    },
                    {"type": "custom_ping", "msg": "自定义事件"},
                ]
            )
        )
        await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        ws_url = f"ws://127.0.0.1:{port}"

        received_default: list[StreamEvent] = []
        adapter_default = DouyinDanmakuAdapter(DouyinAdapterConfig(mode="relay_ws", ws_url=ws_url))
        await adapter_default.start(received_default.append)
        await _wait_until(lambda: len(received_default) == 2)
        await adapter_default.stop()

        assert [e.event_type for e in received_default] == [EventType.DANMAKU, EventType.GIFT]
        assert received_default[1].gift_name == "墨镜"
        assert received_default[1].gift_count == 2
        assert received_default[1].amount_cny == pytest.approx(9.9)

        class CustomParser:
            def parse(self, raw: dict[str, Any]) -> StreamEvent | None:
                if raw.get("type") == "custom_ping":
                    return StreamEvent(
                        platform=Platform.DOUYIN,
                        event_type=EventType.DANMAKU,
                        priority=EventPriority.P2_DANMAKU,
                        user_name="plugin",
                        content=str(raw.get("msg", "")),
                    )
                return None

        received_custom: list[StreamEvent] = []
        adapter_custom = DouyinDanmakuAdapter(
            DouyinAdapterConfig(mode="relay_ws", ws_url=ws_url),
            parser=CustomParser(),
        )
        await adapter_custom.start(received_custom.append)
        await _wait_until(lambda: len(received_custom) == 1)
        await adapter_custom.stop()

        assert received_custom[0].user_name == "plugin"
        assert received_custom[0].content == "自定义事件"


async def test_douyin_cdp_bridge_passive_observation() -> None:
    cdp_commands: list[dict[str, Any]] = []
    received: list[StreamEvent] = []

    async def handler(ws: ServerConnection) -> None:
        raw_cmd = await ws.recv()
        cmd = json.loads(raw_cmd)
        cdp_commands.append(cmd)
        await ws.send(json.dumps({"id": cmd["id"], "result": {}}))

        # Unrelated console log should be ignored.
        await ws.send(
            json.dumps(
                {
                    "method": "Runtime.consoleAPICalled",
                    "params": {
                        "type": "log",
                        "args": [{"type": "string", "value": "ordinary log"}],
                    },
                }
            )
        )
        # Prefixed single-arg JSON string.
        await ws.send(
            json.dumps(
                {
                    "method": "Runtime.consoleAPICalled",
                    "params": {
                        "type": "log",
                        "args": [
                            {
                                "type": "string",
                                "value": (
                                    "[OPENVTS_DOUYIN] "
                                    '{"type":"chat","user_name":"CDP1","content":"单参消息"}'
                                ),
                            }
                        ],
                    },
                }
            )
        )
        # Split prefix + JSON arg.
        await ws.send(
            json.dumps(
                {
                    "method": "Runtime.consoleAPICalled",
                    "params": {
                        "type": "log",
                        "args": [
                            {"type": "string", "value": "[OPENVTS_DOUYIN]"},
                            {
                                "type": "string",
                                "value": '{"type":"follow","user_name":"CDP2"}',
                            },
                        ],
                    },
                }
            )
        )
        # Direct custom plugin JSON message.
        await ws.send(json.dumps({"type": "like", "user_name": "CDP3"}))
        await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        def mock_cdp(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/json"
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "page",
                        "url": "https://example.com/",
                        "webSocketDebuggerUrl": "ws://127.0.0.1:1/wrong",
                    },
                    {
                        "type": "page",
                        "url": "https://live.douyin.com/123456",
                        "webSocketDebuggerUrl": f"ws://127.0.0.1:{port}/devtools/page/target",
                    },
                ],
            )

        adapter = DouyinDanmakuAdapter(
            DouyinAdapterConfig(
                mode="cdp_bridge",
                cdp_http_url="http://127.0.0.1:9222",
                target_url_substring="live.douyin.com",
            ),
            http_transport=httpx.MockTransport(mock_cdp),
        )
        await adapter.start(received.append)
        await _wait_until(lambda: len(received) == 3)
        await adapter.stop()

    assert cdp_commands == [{"id": 1, "method": "Runtime.enable"}]
    assert [e.event_type for e in received] == [
        EventType.DANMAKU,
        EventType.FOLLOW,
        EventType.LIKE,
    ]
    assert [e.user_name for e in received] == ["CDP1", "CDP2", "CDP3"]
    assert not adapter.is_running
