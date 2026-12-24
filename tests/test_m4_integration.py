"""M4 end-to-end integration tests: danmaku adapters -> scheduler -> orchestrator -> CLI + UI."""

from __future__ import annotations

import asyncio
import json
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from websockets.asyncio.server import serve

import openvts_live.danmaku as danmaku_pkg
from openvts_live.cli import _format_doctor_report, run_doctor
from openvts_live.danmaku import (
    BilibiliAdapterConfig,
    BilibiliDanmakuAdapter,
    DanmakuFilterConfig,
    DanmakuScheduler,
    DouyinAdapterConfig,
    DouyinDanmakuAdapter,
    SchedulerConfig,
    encode_bili_packet,
)
from openvts_live.danmaku.bilibili import OP_AUTH_REPLY, OP_MESSAGE, PROTO_JSON, PROTO_ZLIB
from openvts_live.llm import DirectLLMClient
from openvts_live.mcp_server.protocols import StubVTSBackend
from openvts_live.memory import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, DanmakuConfig, LLMConfig, LLMProtocol
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime import LiveSessionOrchestrator
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.playback import AudioPlayer
from openvts_live.tts.service import TTSService


@dataclass
class _FakeAudio:
    samples: np.ndarray
    sample_rate: int = 24000
    engine_name: str = "fake"


class _FakeSynthesizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
    ) -> _FakeAudio:
        del voice_profile, voice_id, speed, pitch_shift
        self.calls.append(text)
        return _FakeAudio(samples=np.zeros(400, dtype=np.float32), sample_rate=24000)


class _RecordingTTSService(TTSService):
    def __init__(self) -> None:
        synth = _FakeSynthesizer()
        player = AudioPlayer(headless=True)
        super().__init__(synthesizer=synth, player=player, realtime=False)
        self.stop_calls: list[int] = []
        self.synth = synth

    async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
        self.stop_calls.append(fade_ms)
        return await super().stop(fade_ms=fade_ms)


def _make_config(data_dir: Path, *, max_prompt_chars: int = 240) -> AppConfig:
    return AppConfig(
        data_dir=str(data_dir),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="sk-m4-test-key",
        ),
        danmaku=DanmakuConfig(
            enabled=True,
            danmaku_window_seconds=0.1,
            max_danmaku_batch_size=12,
            max_prompt_chars=max_prompt_chars,
            idle_heartbeat_seconds=0.0,
            per_user_cooldown_seconds=0.0,
            blocked_words=["违禁广告"],
        ),
    )


def _make_preset_and_persona() -> tuple[CharacterPreset, RolePersona]:
    persona = RolePersona(id="p-m4", name="小星", system_prompt="你是活泼的虚拟主播。")
    preset = CharacterPreset(
        id="preset-m4",
        name="小星直播间",
        persona_id=persona.id,
        voice_pack_id="voice-m4",
        long_term_vault_id="vault-m4",
    )
    return preset, persona


def test_danmaku_package_exports_and_config_backward_compat(tmp_path: Path) -> None:
    expected = {
        "DanmakuAdapter",
        "DanmakuFilterConfig",
        "SchedulerConfig",
        "AggregatedBatch",
        "DanmakuScheduler",
        "BilibiliAdapterConfig",
        "BilibiliDanmakuAdapter",
        "BilibiliPacket",
        "encode_bili_packet",
        "decode_bili_packets",
        "parse_bilibili_command",
        "build_open_live_headers",
        "DouyinAdapterConfig",
        "DouyinDanmakuAdapter",
        "DouyinEventParser",
        "DefaultDouyinEventParser",
    }
    assert expected <= set(danmaku_pkg.__all__)
    for name in expected:
        assert hasattr(danmaku_pkg, name)

    # Existing YAML config without danmaku section must load cleanly.
    yaml_path = tmp_path / "legacy.yaml"
    yaml_path.write_text("data_dir: data\nlog_level: INFO\n", encoding="utf-8")
    loaded = AppConfig.load_yaml(yaml_path)
    assert loaded.danmaku.enabled is False
    assert loaded.danmaku.bilibili_mode == "web"
    assert loaded.danmaku.douyin_mode == "relay_ws"


async def test_e2e_mock_bilibili_and_douyin_burst_and_paid_priority(tmp_path: Path) -> None:
    bili_done = asyncio.Event()
    douyin_done = asyncio.Event()

    async def bili_handler(ws: Any) -> None:
        # Expect OP_AUTH frame and reply OK.
        await ws.recv()
        await ws.send(encode_bili_packet(OP_AUTH_REPLY, {"code": 0}, proto_ver=PROTO_JSON))

        # Send a compressed burst of 35 danmaku + 1 SuperChat + 1 Gift.
        inner = bytearray()
        for i in range(35):
            msg = "666" if i < 12 else f"B站弹幕{i}-" + ("长" * 20)
            payload = {
                "cmd": "DANMU_MSG",
                "info": [[0, 1, 25, 16777215, 1700000000], msg, [1000 + i, f"B友{i}"]],
            }
            inner.extend(encode_bili_packet(OP_MESSAGE, payload, proto_ver=PROTO_JSON))
        packed_burst = encode_bili_packet(
            OP_MESSAGE,
            zlib.compress(bytes(inner)),
            proto_ver=PROTO_ZLIB,
        )
        await ws.send(packed_burst)

        sc_payload = {
            "cmd": "SUPER_CHAT_MESSAGE",
            "data": {
                "uid": 9001,
                "user_info": {"uname": "SC老板"},
                "message": "主播加油！",
                "price": 50,
            },
        }
        await ws.send(encode_bili_packet(OP_MESSAGE, sc_payload, proto_ver=PROTO_JSON))
        bili_done.set()
        await asyncio.sleep(5.0)

    async def douyin_handler(ws: Any) -> None:
        batch_msgs = [
            {
                "type": "chat",
                "user_id": f"dy-{i}",
                "user_name": f"抖友{i}",
                "content": "主播真棒" if i < 10 else f"抖弹幕{i}",
            }
            for i in range(25)
        ]
        batch_msgs.append(
            {
                "type": "gift",
                "user_id": "dy-vip",
                "user_name": "抖老板",
                "gift_name": "跑车",
                "gift_count": 2,
                "amount_cny": 120.0,
            }
        )
        await ws.send(json.dumps(batch_msgs, ensure_ascii=False))
        douyin_done.set()
        await asyncio.sleep(5.0)

    llm_events: list[StreamEvent] = []
    llm_prompts: list[str] = []

    def mock_llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        llm_prompts.append(user_msg)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-m4",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "谢谢大家的支持呀！"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    cfg = _make_config(tmp_path, max_prompt_chars=240)
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(mock_llm_handler))
    vts = StubVTSBackend()
    tts = _RecordingTTSService()

    async with (
        serve(bili_handler, "127.0.0.1", 0) as bili_srv,
        serve(douyin_handler, "127.0.0.1", 0) as dy_srv,
    ):
        bili_port = bili_srv.sockets[0].getsockname()[1]
        dy_port = dy_srv.sockets[0].getsockname()[1]

        bili_adapter = BilibiliDanmakuAdapter(
            BilibiliAdapterConfig(
                mode="web",
                room_id=12345,
                ws_url=f"ws://127.0.0.1:{bili_port}",
                heartbeat_seconds=10.0,
            )
        )
        dy_adapter = DouyinDanmakuAdapter(
            DouyinAdapterConfig(
                mode="relay_ws",
                ws_url=f"ws://127.0.0.1:{dy_port}",
            )
        )
        scheduler = DanmakuScheduler(
            config=SchedulerConfig(
                danmaku_window_seconds=0.15,
                paid_combo_window_seconds=0.05,
                max_danmaku_batch_size=12,
                max_prompt_chars=240,
                max_queue_size=200,
                idle_heartbeat_seconds=0.0,
                filter=DanmakuFilterConfig(per_user_cooldown_seconds=0.0),
            )
        )

        turns_done = asyncio.Event()

        def on_turn(ev: StreamEvent, _res: Any) -> None:
            llm_events.append(ev)
            if any(e.event_type == EventType.SUPERCHAT for e in llm_events) and any(
                e.event_type == EventType.GIFT for e in llm_events
            ):
                turns_done.set()

        orch = LiveSessionOrchestrator(
            config=cfg,
            preset=preset,
            persona=persona,
            vts_backend=vts,
            tts_service=tts,
            memory_service=memory,
            llm_client=llm,
            danmaku_scheduler=scheduler,
            danmaku_adapters=[bili_adapter, dy_adapter],
            on_turn_result=on_turn,
        )

        status = await orch.start_danmaku()
        assert status["scheduler_running"] is True
        assert {a["platform"] for a in status["adapters"]} == {"bilibili", "douyin"}

        await asyncio.wait_for(bili_done.wait(), timeout=3.0)
        await asyncio.wait_for(douyin_done.wait(), timeout=3.0)
        await asyncio.wait_for(turns_done.wait(), timeout=5.0)

        # Wait briefly for remaining P2 batches to flush.
        await asyncio.sleep(0.4)

        stats = orch.get_danmaku_status()["stats"]
        assert stats["received"] >= 62  # 35 bili + 1 SC + 25 douyin + 1 gift
        assert stats["deduped"] > 0

        # Paid events must be preserved and dispatched ahead of P2 batches.
        paid_indices = [i for i, e in enumerate(llm_events) if e.priority == EventPriority.P1_PAID]
        assert len(paid_indices) == 2
        for ev in llm_events:
            assert len(ev.content) <= 240
        assert any(ev.event_type == EventType.SUPERCHAT for ev in llm_events)
        assert any(ev.event_type == EventType.GIFT and ev.gift_name == "跑车" for ev in llm_events)

        await orch.close()
        assert bili_adapter.is_running is False
        assert dy_adapter.is_running is False
        assert scheduler.is_running is False
        await memory.close()
        await llm.aclose()


async def test_p0_mic_preemption_cancels_active_turn_and_stops_tts(tmp_path: Path) -> None:
    turn1_started = asyncio.Event()
    turn1_cancelled = asyncio.Event()
    processed_priorities: list[tuple[EventPriority, str]] = []
    done_event = asyncio.Event()

    async def slow_llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        if "慢弹幕" in user_msg:
            turn1_started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                turn1_cancelled.set()
                raise
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-p0",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "好的！"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(slow_llm_handler))
    tts = _RecordingTTSService()

    def on_turn(ev: StreamEvent, _res: Any) -> None:
        processed_priorities.append((ev.priority, ev.content))
        if len(processed_priorities) >= 3:
            done_event.set()

    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        tts_service=tts,
        memory_service=memory,
        llm_client=llm,
        on_turn_result=on_turn,
    )
    await orch.start_danmaku()
    try:
        # Start a slow P2 turn directly.
        slow_task = asyncio.create_task(
            orch.handle_event(
                StreamEvent(
                    platform=Platform.BILIBILI,
                    event_type=EventType.DANMAKU,
                    priority=EventPriority.P2_DANMAKU,
                    user_id="u1",
                    user_name="甲",
                    content="慢弹幕",
                )
            )
        )
        await asyncio.wait_for(turn1_started.wait(), timeout=2.0)

        # Queue P2 + P1 into scheduler, then preempt via STT P0_MIC.
        orch.submit_danmaku_event(
            StreamEvent(
                platform=Platform.BILIBILI,
                event_type=EventType.DANMAKU,
                priority=EventPriority.P2_DANMAKU,
                user_id="u2",
                user_name="乙",
                content="排队弹幕",
            )
        )
        orch.submit_danmaku_event(
            StreamEvent(
                platform=Platform.BILIBILI,
                event_type=EventType.SUPERCHAT,
                priority=EventPriority.P1_PAID,
                user_id="u3",
                user_name="老板",
                amount_cny=30.0,
                content="排队SC",
            )
        )
        mic_event = StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            user_id="host",
            user_name="主播",
            content="立刻打断播报",
        )
        await orch.stt_service._on_speech_event(mic_event)  # type: ignore[misc]

        await asyncio.wait_for(turn1_cancelled.wait(), timeout=2.0)
        await asyncio.wait_for(done_event.wait(), timeout=3.0)
        await asyncio.gather(slow_task, return_exceptions=True)

        assert 60 in tts.stop_calls
        # First completed scheduled turns: P0_MIC before P1_PAID before P2_DANMAKU.
        non_slow = [(p, c) for p, c in processed_priorities if "慢弹幕" not in c]
        assert non_slow[0][0] == EventPriority.P0_MIC
        assert non_slow[1][0] == EventPriority.P1_PAID
    finally:
        await orch.close()
        await memory.close()
        await llm.aclose()


async def test_orchestrator_update_config_refreshes_danmaku_filters(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.danmaku.blocked_words = []
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
    )
    try:
        ev = StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            user_id="u1",
            user_name="测试",
            content="这是一条广告词",
        )
        assert orch.submit_danmaku_event(ev) is True

        updated = cfg.model_copy(deep=True)
        updated.danmaku.blocked_words = ["广告词"]
        orch.update_config(updated)
        assert orch.submit_danmaku_event(ev) is False
    finally:
        await orch.close()
        await memory.close()
        await llm.aclose()


def test_doctor_danmaku_summary_redacts_all_secrets(tmp_path: Path) -> None:
    secret_key = "SUPER_SECRET_KEY_XYZ"
    secret_auth = "AUTH_CODE_SECRET_999"
    secret_cookie = "SESSDATA=COOKIE_SECRET_777"
    secret_url_token = "URL_SECRET_555"

    cfg = AppConfig(
        data_dir=str(tmp_path),
        danmaku=DanmakuConfig(
            enabled=True,
            bilibili_enabled=True,
            bilibili_mode="open_live",
            bilibili_room_id=654321,
            bilibili_ws_url=f"wss://example.com/sub?token={secret_url_token}",
            bilibili_app_id=98765,
            bilibili_access_key_id="AK_TEST_ID",
            bilibili_access_key_secret=secret_key,
            bilibili_auth_code=secret_auth,
            bilibili_cookie=secret_cookie,
            douyin_enabled=True,
            douyin_mode="cdp_bridge",
            blocked_words=["广告", "加微"],
        ),
    )
    cfg.save_yaml(tmp_path / "config.yaml")

    report = run_doctor(skip_vts=True, data_dir=tmp_path)
    formatted = _format_doctor_report(report)
    serialized = json.dumps(report, ensure_ascii=False)

    dm = report["danmaku"]
    assert dm["enabled"] is True
    assert dm["bilibili_enabled"] is True
    assert dm["bilibili_mode"] == "open_live"
    assert dm["bilibili_room_id"] == 654321
    assert dm["bilibili_credentials"] == "configured"
    assert dm["douyin_enabled"] is True
    assert dm["douyin_mode"] == "cdp_bridge"
    assert dm["blocked_words_count"] == 2
    assert "bilibili_credentials=configured" in formatted

    for secret in (secret_key, secret_auth, secret_cookie, secret_url_token):
        assert secret not in serialized
        assert secret not in formatted


def test_ui_settings_dialog_and_running_view_danmaku(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit

    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    repo = AssetRepository(base_dir=tmp_path)
    dlg = SettingsDialog(repo)
    assert dlg.bili_access_key_secret_edit.echoMode() == QLineEdit.EchoMode.Password
    assert dlg.bili_auth_code_edit.echoMode() == QLineEdit.EchoMode.Password

    dlg.dm_enabled_cb.setChecked(True)
    dlg.bili_enabled_cb.setChecked(True)
    dlg._set_combo_data(dlg.bili_mode_combo, "open_live")
    dlg.bili_room_id_spin.setValue(888777)
    dlg.bili_app_id_edit.setText("123456")
    dlg.bili_access_key_id_edit.setText("ak-demo")
    dlg.bili_access_key_secret_edit.setText("sk-demo-secret")
    dlg.bili_auth_code_edit.setText("auth-demo-code")
    dlg.douyin_enabled_cb.setChecked(True)
    dlg._set_combo_data(dlg.douyin_mode_combo, "cdp_bridge")
    dlg.douyin_ws_url_edit.setText("ws://127.0.0.1:9999")
    dlg.douyin_cdp_url_edit.setText("http://127.0.0.1:9333")
    dlg.dm_blocked_words_edit.setText("广告，加微, 刷屏")
    dlg.dm_idle_heartbeat_spin.setValue(30.0)

    saved = dlg.build_config()
    repo.save_config(saved)
    dlg.close()

    reloaded = SettingsDialog(repo)
    dm = repo.load_config().danmaku
    assert dm.enabled is True
    assert dm.bilibili_enabled is True
    assert dm.bilibili_mode == "open_live"
    assert dm.bilibili_room_id == 888777
    assert dm.bilibili_app_id == 123456
    assert dm.bilibili_access_key_id == "ak-demo"
    assert dm.bilibili_access_key_secret == "sk-demo-secret"
    assert dm.bilibili_auth_code == "auth-demo-code"
    assert dm.douyin_enabled is True
    assert dm.douyin_mode == "cdp_bridge"
    assert dm.douyin_ws_url == "ws://127.0.0.1:9999"
    assert dm.douyin_cdp_http_url == "http://127.0.0.1:9333"
    assert dm.blocked_words == ["广告", "加微", "刷屏"]
    assert dm.idle_heartbeat_seconds == pytest.approx(30.0)
    assert reloaded.bili_room_id_spin.value() == 888777
    reloaded.close()

    running = RunningViewWidget(repo)
    emitted: list[bool] = []
    running.toggle_danmaku_requested.connect(emitted.append)
    assert running.danmaku_status_label.text() == "弹幕: 未连接"
    assert running.danmaku_toggle_btn.text() == "连接弹幕"

    running.danmaku_toggle_btn.click()
    running.danmaku_toggle_btn.click()
    assert emitted == [True, False]

    running.set_danmaku_status(True, "bilibili / douyin")
    app.processEvents()
    assert emitted == [True, False]  # programmatic update must not re-emit
    assert running.danmaku_toggle_btn.text() == "断开弹幕"
    assert running.danmaku_status_label.text() == "弹幕: bilibili / douyin"

    running.stop_preset()
    assert running.danmaku_toggle_btn.text() == "连接弹幕"
    assert running.danmaku_status_label.text() == "弹幕: 未连接"
    running.close()


async def test_p1_1_real_platform_gift_combos_merge_despite_unique_dedupe_key() -> None:
    from openvts_live.danmaku import DefaultDouyinEventParser, parse_bilibili_command

    scheduler = DanmakuScheduler(
        config=SchedulerConfig(paid_combo_window_seconds=2.0, idle_heartbeat_seconds=0.0)
    )

    g1 = parse_bilibili_command(
        {
            "cmd": "SEND_GIFT",
            "data": {
                "uid": 1001,
                "uname": "舰长",
                "giftName": "辣条",
                "num": 1,
                "coin_type": "gold",
                "total_coin": 10000,
                "rnd": "unique-rnd-1",
            },
        }
    )
    g2 = parse_bilibili_command(
        {
            "cmd": "SEND_GIFT",
            "data": {
                "uid": 1001,
                "uname": "舰长",
                "giftName": "辣条",
                "num": 2,
                "coin_type": "gold",
                "total_coin": 20000,
                "rnd": "unique-rnd-2",
            },
        }
    )
    assert g1 is not None and g2 is not None
    assert g1.dedupe_key != g2.dedupe_key
    scheduler.submit(g1)
    scheduler.submit(g2)
    bili_batches = await scheduler.flush(force=True)
    assert len(bili_batches) == 1
    assert bili_batches[0].merged_event.gift_count == 3
    assert bili_batches[0].merged_event.amount_cny == pytest.approx(30.0)

    # Douyin gifts with unique msg_id and matching/distinct combo_id
    parser = DefaultDouyinEventParser()
    d1 = parser.parse(
        {
            "type": "gift",
            "user_id": "dy1",
            "user_name": "抖友",
            "gift_name": "鲜花",
            "gift_count": 1,
            "amount_cny": 5.0,
            "msg_id": "d-msg-1",
            "combo_id": "combo-A",
        }
    )
    d2 = parser.parse(
        {
            "type": "gift",
            "user_id": "dy1",
            "user_name": "抖友",
            "gift_name": "鲜花",
            "gift_count": 4,
            "amount_cny": 20.0,
            "msg_id": "d-msg-2",
            "combo_id": "combo-A",
        }
    )
    d3 = parser.parse(
        {
            "type": "gift",
            "user_id": "dy1",
            "user_name": "抖友",
            "gift_name": "鲜花",
            "gift_count": 2,
            "amount_cny": 10.0,
            "msg_id": "d-msg-3",
            "combo_id": "combo-B",
        }
    )
    assert d1 is not None and d2 is not None and d3 is not None
    scheduler.submit(d1)
    scheduler.submit(d2)
    scheduler.submit(d3)
    dy_batches = await scheduler.flush(force=True)
    assert len(dy_batches) == 2
    assert dy_batches[0].merged_event.gift_count == 5
    assert dy_batches[0].merged_event.amount_cny == pytest.approx(25.0)
    assert dy_batches[1].merged_event.gift_count == 2


async def test_p1_2_redaction_query_params_and_no_traceback_secret_leak(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from openvts_live.llm.sniffer import redact_secret

    sample = (
        "wss://host.local/sub?auth=A1&secret=S2&cookie=C3&sig=G4"
        "&signature=SG5&SESSDATA=SD6&token=T7"
    )
    masked = redact_secret(sample)
    for raw_val in ("A1", "S2", "C3", "G4", "SG5", "SD6", "T7"):
        assert f"={raw_val}" not in masked
    assert masked.count("[REDACTED]") == 7

    bili = BilibiliDanmakuAdapter(
        BilibiliAdapterConfig(
            access_key_id="AKID_SENSITIVE_123",
            access_key_secret="SECRET_SENSITIVE_456",
            auth_code="AUTHCODE_789",
            cookie="COOKIE_000",
        )
    )
    redacted_bili = bili._redact(
        "err ak=AKID_SENSITIVE_123 sk=SECRET_SENSITIVE_456 auth=AUTHCODE_789 ck=COOKIE_000"
    )
    for raw_val in ("AKID_SENSITIVE_123", "SECRET_SENSITIVE_456", "AUTHCODE_789", "COOKIE_000"):
        assert raw_val not in redacted_bili

    # Unexpected exception in adapter loop must not emit raw secret traceback.
    async def boom_bili(_stop: asyncio.Event) -> None:
        raise ValueError("raw boom SECRET_SENSITIVE_456")

    bili._run_session = boom_bili  # type: ignore[method-assign]
    with caplog.at_level(logging.ERROR):
        await bili.start(lambda _ev: None)
        await asyncio.sleep(0.05)
        await bili.stop()
    assert "SECRET_SENSITIVE_456" not in caplog.text
    assert "[REDACTED]" in (bili.get_status()["last_error"] or "")

    dy = DouyinDanmakuAdapter(
        DouyinAdapterConfig(
            mode="cdp_bridge",
            cdp_http_url="http://127.0.0.1:9222?token=CDP_TOK_999",
        ),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await dy._discover_cdp_ws_url()
    assert "CDP_TOK_999" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_p1_3_huge_p2_content_clamped_before_regex_and_dedupe() -> None:
    from openvts_live.danmaku import DefaultDouyinEventParser, parse_bilibili_command
    from openvts_live.danmaku.bilibili import MAX_PARSED_TEXT_CHARS

    huge = "x" * 100_000
    bili_ev = parse_bilibili_command(
        {
            "cmd": "DANMU_MSG",
            "info": [[0, 1, 25, 0, 1700000000], huge, [1, "u"]],
        }
    )
    assert bili_ev is not None
    assert len(bili_ev.content) <= MAX_PARSED_TEXT_CHARS

    dy_ev = DefaultDouyinEventParser().parse({"type": "chat", "user_id": "u1", "content": huge})
    assert dy_ev is not None
    assert len(dy_ev.content) <= MAX_PARSED_TEXT_CHARS

    scheduler = DanmakuScheduler(
        config=SchedulerConfig(max_prompt_chars=200, idle_heartbeat_seconds=0.0)
    )
    raw_event = StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.DANMAKU,
        priority=EventPriority.P2_DANMAKU,
        user_id="u1",
        user_name="u1",
        content="y" * 500_000,
    )
    assert scheduler.submit(raw_event) is True
    assert len(scheduler._p2_queue[0].content) <= 200
    for key in scheduler._dedupe_map:
        assert len(key) <= 210


async def test_p1_4_update_config_adapters_and_injected_scheduler_ownership(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cfg.danmaku.bilibili_enabled = False
    cfg.danmaku.douyin_enabled = False
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))

    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
    )
    try:
        updated = cfg.model_copy(deep=True)
        updated.danmaku.bilibili_enabled = True
        updated.danmaku.bilibili_room_id = 456
        orch.update_config(updated)
        assert orch._danmaku_adapters == []

        # Build check without network: verify build reflects room_id=456 via _danmaku_adapters
        from openvts_live.runtime.orchestrator import build_danmaku_adapters

        built = build_danmaku_adapters(orch.config.danmaku)
        assert len(built) == 1
        assert built[0].config.room_id == 456  # type: ignore[attr-defined]

        # Dirty flag set when active
        orch._danmaku_active = True
        updated2 = updated.model_copy(deep=True)
        updated2.danmaku.bilibili_room_id = 789
        orch.update_config(updated2)
        assert orch._danmaku_adapter_config_dirty is True
        await orch.stop_danmaku()
        assert orch._danmaku_adapter_config_dirty is False
        assert orch._danmaku_adapters == []
    finally:
        await orch.close()
        await memory.close()
        await llm.aclose()

    # Injected external scheduler ownership & callback restoration
    ext_sched = DanmakuScheduler(config=SchedulerConfig(idle_heartbeat_seconds=0.0))
    await ext_sched.start()
    memory2 = MemoryService(base_dir=tmp_path / "m2")
    llm2 = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    orch2 = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory2,
        llm_client=llm2,
        danmaku_scheduler=ext_sched,
    )
    assert ext_sched._on_batch == orch2._on_danmaku_batch
    assert ext_sched._on_preempt == orch2._on_danmaku_preempt
    await orch2.close()
    # Callbacks restored and externally-started scheduler remains running.
    assert ext_sched._on_batch is None
    assert ext_sched._on_preempt is None
    assert ext_sched.is_running is True
    await ext_sched.stop()
    await memory2.close()
    await llm2.aclose()


async def test_p1_5_all_adapters_fail_returns_inactive_and_resets_ui(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.running_view import RunningViewWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None

    class _FailingAdapter:
        platform = Platform.BILIBILI

        @property
        def is_running(self) -> bool:
            return False

        async def start(self, _on_event: Any) -> None:
            raise RuntimeError("connect failed ws://h/sub?token=TOP_SECRET_TOK")

        async def stop(self) -> None:
            pass

        def get_status(self) -> dict[str, Any]:
            return {"last_error": "ws://h/sub?auth=AUTH_SECRET_TOK"}

    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona()
    memory = MemoryService(base_dir=tmp_path)
    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
        danmaku_adapters=[_FailingAdapter()],
    )
    try:
        res = await orch.start_danmaku()
        assert res["active"] is False
        assert res["scheduler_running"] is False
        err_text = json.dumps(res, ensure_ascii=False)
        assert "TOP_SECRET_TOK" not in err_text
        assert "AUTH_SECRET_TOK" not in err_text
        assert "[REDACTED]" in err_text
    finally:
        await orch.close()
        await memory.close()
        await llm.aclose()

    # Verify UI _on_toggle_danmaku resets toggle on active=False and ignores stale orch.
    from openvts_live.ui.window import HomePresetsPage

    repo = AssetRepository(base_dir=tmp_path)
    running = RunningViewWidget(repo)

    class _FakeHome:
        _orchestrator: Any = None
        running_view = running

        def _schedule_task(self, coro_factory: Any) -> bool:
            asyncio.get_running_loop().create_task(coro_factory())
            return True

    fake_home = _FakeHome()
    hints: list[str] = []
    running.set_status_hint = hints.append  # type: ignore[method-assign]

    class _FailOrch:
        async def start_danmaku(self) -> dict[str, Any]:
            return {"active": False, "errors": {"bilibili": "连接超时"}, "adapters": []}

        async def stop_danmaku(self) -> None:
            pass

    fake_home._orchestrator = _FailOrch()
    running.set_danmaku_status(True, "连接中")
    HomePresetsPage._on_toggle_danmaku(fake_home, True)  # type: ignore[arg-type]
    await asyncio.sleep(0.05)
    app.processEvents()
    assert running.danmaku_toggle_btn.isChecked() is False
    assert running.danmaku_status_label.text() == "弹幕: 连接失败"
    assert any("弹幕连接失败" in h for h in hints)

    # Stale orchestrator guard
    gate = asyncio.Event()

    class _SlowOrch:
        async def start_danmaku(self) -> dict[str, Any]:
            await gate.wait()
            return {"active": True, "adapters": [{"platform": "bilibili", "is_running": True}]}

    running.set_danmaku_status(False, "已重置")
    fake_home._orchestrator = _SlowOrch()
    HomePresetsPage._on_toggle_danmaku(fake_home, True)  # type: ignore[arg-type]
    await asyncio.sleep(0.01)
    fake_home._orchestrator = None  # switched away before await completes
    gate.set()
    await asyncio.sleep(0.05)
    app.processEvents()
    assert running.danmaku_status_label.text() == "弹幕: 已重置"
    running.close()


def test_p2_1_brotli_without_output_buffer_limit_skips_frame(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import sys
    import types

    import openvts_live.danmaku.bilibili as bili_mod
    from openvts_live.danmaku.bilibili import PROTO_BROTLI, decode_bili_packets

    class _FakeDecompressor:
        def process(self, _data: bytes, **_kwargs: Any) -> bytes:
            raise TypeError("unexpected keyword argument 'output_buffer_limit'")

    def _forbidden_decompress(_data: bytes) -> bytes:
        raise AssertionError("unbounded brotli.decompress must not be called")

    fake_brotli = types.SimpleNamespace(
        Decompressor=_FakeDecompressor,
        decompress=_forbidden_decompress,
    )
    monkeypatch.setitem(sys.modules, "brotli", fake_brotli)
    bili_mod._brotli_warning_logged = False

    frame = encode_bili_packet(OP_MESSAGE, b"fake-brotli-bytes", proto_ver=PROTO_BROTLI)
    with caplog.at_level(logging.WARNING):
        pkts = decode_bili_packets(frame)
    assert pkts == []
    assert any("output_buffer_limit" in rec.message for rec in caplog.records)

