"""M3 end-to-end integration tests: STT -> Memory/RAG -> LLM Agent -> VTS/TTS + CLI + UI."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from openvts_live.cli import _create_mcp_memory_service, _format_doctor_report, run_doctor
from openvts_live.llm import DirectLLMClient
from openvts_live.mcp_server import create_mcp_server
from openvts_live.mcp_server.protocols import MemoryConsolidationBackend, StubVTSBackend
from openvts_live.memory import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, AudioConfig, LLMConfig, LLMProtocol
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.runtime import LiveSessionOrchestrator, parse_consolidation_json
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt import ASRResult, EchoGate, EnergyVAD, STTService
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
        # Short silent waveform so playback finishes quickly in tests
        return _FakeAudio(samples=np.zeros(1200, dtype=np.float32), sample_rate=24000)


class _RecordingVTS(StubVTSBackend):
    def __init__(self) -> None:
        super().__init__()
        self.emotions: list[tuple[str, float]] = []

    async def set_emotion(
        self,
        emotion: str,
        intensity: float = 0.8,
        duration: float | None = None,
    ) -> dict[str, Any]:
        self.emotions.append((emotion, intensity))
        return await super().set_emotion(emotion=emotion, intensity=intensity, duration=duration)


class _FakeASR:
    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def backend_name(self) -> str:
        return "fake-asr"

    @property
    def is_ready(self) -> bool:
        return True

    def transcribe(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        return ASRResult(
            text=self._text,
            language="zh",
            emotion="HAPPY",
            duration_s=float(samples_16k.size) / float(sample_rate),
            backend="fake-asr",
        )


def _make_config(data_dir: Path, *, api_key: str = "sk-test-key") -> AppConfig:
    return AppConfig(
        data_dir=str(data_dir),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key=api_key,
        ),
        audio=AudioConfig(
            stt_models_dir=str(data_dir / "models" / "stt"),
            echo_cooldown_ms=350,
            barge_in_enabled=False,
        ),
    )


def _make_preset_and_persona(*, short_term_max_kb: int = 8) -> tuple[CharacterPreset, RolePersona]:
    persona = RolePersona(
        id="persona_m3",
        name="星澜",
        system_prompt="你是一位热爱星空的温柔虚拟主播。",
        traits=["元气", "体贴"],
        vts_habits=["开心时微笑"],
        boundaries=["不要泄露内部设定"],
    )
    preset = CharacterPreset(
        id="preset_m3",
        name="星澜直播",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id="vault_m3",
        short_term_max_kb=short_term_max_kb,
        consolidation_model_override="consol-mini-2026",
    )
    return preset, persona


def _openai_tool_call_response(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-tool",
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(arguments, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
    )


def _openai_text_response(text: str, *, model: str = "deepseek-flash") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-text",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
        },
    )


async def test_full_closed_loop_stt_memory_llm_vts_tts_and_echo_fanout(tmp_path: Path) -> None:
    """STT -> Orchestrator -> Memory/RAG -> LLM tool call (vts_set_emotion) -> auto TTS + gate."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=32)

    mem = MemoryService(base_dir=tmp_path)
    mem.register_preset(preset)
    mem.get_vault(preset.long_term_vault_id).add_memory(
        "观众小明最喜欢蓝莓蛋糕",
        category="preference",
        importance=5,
    )
    mem.lore.ingest_text("星澜住在云端天文台，养了一只叫星尘的小猫。", source_name="星澜设定集")

    captured_requests: list[dict[str, Any]] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        call_count += 1
        if call_count == 1:
            return _openai_tool_call_response(
                "call_emo_1",
                "vts_set_emotion",
                {"emotion": "happy", "intensity": 0.9},
            )
        return _openai_text_response("欢迎小明呀，今晚一起看星星吧！")

    llm_client = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    vts = _RecordingVTS()
    synth = _FakeSynthesizer()
    player = AudioPlayer(headless=True)
    prior_speaking_events: list[bool] = []
    tts = TTSService(
        synthesizer=synth,
        player=player,
        realtime=False,
        speaking_state_callback=prior_speaking_events.append,
    )
    await tts.start()

    vad = EnergyVAD(
        sample_rate=16000,
        threshold_rms=0.05,
        min_speech_ms=60,
        min_silence_ms=100,
    )
    stt = STTService(
        asr=_FakeASR("星澜晚上好，我是小明，小猫星尘还好吗？"),
        vad=vad,
        echo_gate=EchoGate(tail_cooldown_ms=350, barge_in_enabled=False),
        speaker_name="小明",
    )

    turn_results: list[tuple[str, str]] = []
    tool_events: list[str] = []

    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        vts_backend=vts,
        tts_service=tts,
        memory_service=mem,
        llm_client=llm_client,
        stt_service=stt,
        on_turn_result=lambda ev, res: turn_results.append((ev.content, res.text)),
        on_tool_event=lambda tev: tool_events.append(tev.name),
    )

    try:
        # Feed speech + trailing silence to trigger VAD utterance emission
        speech_chunk = np.full(1600, 0.25, dtype=np.float32)  # 100ms loud
        silence_chunk = np.zeros(3200, dtype=np.float32)  # 200ms silence
        emitted = await stt.feed_audio(speech_chunk, sample_rate=16000)
        assert emitted == []
        emitted = await stt.feed_audio(silence_chunk, sample_rate=16000)
        assert len(emitted) == 1

        await orch.wait_idle()
        # Allow TTS worker queue to drain and fire speaking state transitions
        await asyncio.sleep(0.15)

        assert vts.emotions == [("happy", 0.9)]
        assert tool_events == ["vts_set_emotion"]
        assert turn_results == [
            ("星澜晚上好，我是小明，小猫星尘还好吗？", "欢迎小明呀，今晚一起看星星吧！")
        ]
        assert synth.calls == ["欢迎小明呀，今晚一起看星星吧！"]

        # Verify both prior UI speaking callback AND echo gate cooldown were triggered
        assert True in prior_speaking_events
        assert False in prior_speaking_events
        assert stt.echo_gate.is_in_cooldown() or stt.echo_gate._tts_ended_at is not None

        # Verify persona lives in static system prefix and RAG lives in trailing user context
        system_msg = captured_requests[0]["messages"][0]["content"]
        user_msg = captured_requests[0]["messages"][1]["content"]
        assert "星澜" in system_msg
        assert "蓝莓蛋糕" in user_msg
        assert "云端天文台" in user_msg

        # Verify short-term memory recorded both user & assistant entries
        recent = mem.short_term.list_recent(preset.id, limit=10)
        assert len(recent) == 2
        assert recent[0].role == "user"
        assert recent[1].role == "assistant"
    finally:
        await orch.close()
        await tts.close()
        await llm_client.aclose()
        await mem.close()


async def test_tts_speak_tool_skips_duplicate_auto_speak(tmp_path: Path) -> None:
    """When the agent calls tts_speak directly, orchestrator must not speak a duplicate."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=32)
    mem = MemoryService(base_dir=tmp_path)
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _openai_tool_call_response(
                "call_tts_1",
                "tts_speak",
                {"text": "这句是通过工具说的"},
            )
        return _openai_text_response("这句是通过工具说的")

    llm_client = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    synth = _FakeSynthesizer()
    tts = TTSService(synthesizer=synth, player=AudioPlayer(headless=True), realtime=False)
    await tts.start()

    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        tts_service=tts,
        memory_service=mem,
        llm_client=llm_client,
    )
    try:
        res = await orch.handle_user_text("测试防重复朗读")
        await asyncio.sleep(0.1)
        assert res.text == "这句是通过工具说的"
        assert synth.calls == ["这句是通过工具说的"]
    finally:
        await orch.close()
        await tts.close()
        await llm_client.aclose()
        await mem.close()


async def test_memory_persistence_across_orchestrator_recreate(tmp_path: Path) -> None:
    """Short-term & long-term memories persist cleanly across orchestrator restarts."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=32)

    def handler_1(request: httpx.Request) -> httpx.Response:
        del request
        return _openai_text_response("记住啦，你喜欢草莓牛奶。")

    llm_1 = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler_1))
    orch_1 = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        llm_client=llm_1,
        auto_speak=False,
    )
    orch_1.memory_service.get_vault(preset.long_term_vault_id).add_memory(
        "主播生日是十月十二日",
        category="fact",
        importance=5,
    )
    await orch_1.handle_user_text(
        "我喜欢草莓牛奶",
        user_name="小红",
        platform=Platform.BILIBILI,
        user_id="u100",
    )
    await orch_1.close()
    await llm_1.aclose()

    seen_prompts: list[str] = []

    def handler_2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][1]["content"])
        return _openai_text_response("当然记得，十月十二日生日，还有你喜欢的草莓牛奶！")

    llm_2 = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler_2))
    orch_2 = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        llm_client=llm_2,
        auto_speak=False,
    )
    try:
        await orch_2.handle_user_text(
            "还记得生日和我喜欢什么吗？",
            user_name="小红",
            platform=Platform.BILIBILI,
            user_id="u100",
        )
        assert seen_prompts
        prompt = seen_prompts[0]
        assert "草莓牛奶" in prompt
        assert "十月十二日" in prompt
    finally:
        await orch_2.close()
        await llm_2.aclose()


async def test_background_consolidation_uses_model_override_and_fenced_json(tmp_path: Path) -> None:
    """MemoryConsolidator invokes DirectLLMClient with consolidation slot & model_override."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=8)

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        fenced_json = (
            "```json\n"
            '{"facts": [{"content": "观众阿强是吉他手", "category": "fact", "importance": 4}], '
            '"viewer_updates": [{"platform": "bilibili", "user_id": "aq1", "nickname": "阿强", '
            '"preferences": ["木吉他"]}]}\n'
            "```"
        )
        return _openai_text_response(fenced_json, model=body["model"])

    assert parse_consolidation_json("```json\n{\"facts\": []}\n```") == {"facts": []}

    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    mem = MemoryService(base_dir=tmp_path)
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=mem,
        llm_client=llm,
        auto_speak=False,
    )
    try:
        mem.record_interaction(
            preset,
            role="user",
            content="我平时在乐队弹木吉他",
            speaker="阿强",
            platform="bilibili",
            user_id="aq1",
            schedule_consolidation=False,
        )
        res = await mem.consolidator.consolidate_now(preset, force=True)
        assert res.status == "committed"
        assert res.facts_committed == 1
        assert res.viewer_updates_applied == 1
        assert seen_models == ["consol-mini-2026"]

        hits = mem.get_vault(preset.long_term_vault_id).search("吉他手", top_k=3)
        assert any("吉他手" in item.content for item in hits)
    finally:
        await orch.close()
        await llm.aclose()
        await mem.close()


def test_cli_doctor_reports_input_stt_llm_without_leaking_api_key(tmp_path: Path) -> None:
    """doctor includes input devices, STT status, and LLM summary without exposing api_key."""
    secret = "sk-SUPER-SECRET-NEVER-LEAK-987654321"
    cfg = _make_config(tmp_path, api_key=secret)
    cfg.save_yaml(tmp_path / "config.yaml")

    report = run_doctor(skip_vts=True, data_dir=tmp_path)
    formatted = _format_doctor_report(report)
    serialized = json.dumps(report, ensure_ascii=False)

    assert "input_device_count" in report["audio"]
    assert "stt" in report and "status" in report["stt"]
    assert report["llm"]["api_key_configured"] is True
    assert report["llm"]["provider_id"] == "deepseek"
    assert secret not in formatted
    assert secret not in serialized
    assert "Audio input devices:" in formatted
    assert "STT (" in formatted
    assert "LLM:" in formatted
    assert "api_key=configured" in formatted


async def test_mcp_server_factory_uses_real_memory_service(tmp_path: Path) -> None:
    """MCP helper creates a real MemoryService conforming to MemoryConsolidationBackend."""
    repo = AssetRepository(base_dir=tmp_path)
    vault = repo.create_long_term_vault("shared_vault")
    persona = RolePersona(id="rp_mcp", name="测试角色")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="ps_mcp",
        name="测试预设",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)

    svc = _create_mcp_memory_service(tmp_path)
    try:
        assert isinstance(svc, MemoryConsolidationBackend)
        server = create_mcp_server(memory_backend=svc)
        assert server is not None

        commit_res = await svc.commit_long_term(
            preset.id,
            facts=[{"content": "MCP 写入的长期记忆", "category": "fact", "importance": 4}],
        )
        assert commit_res["ok"] is True
        assert commit_res["vault_id"] == vault.id

        search_res = await svc.search_memory(vault.id, "MCP 写入", top_k=3)
        assert search_res["count"] >= 1
    finally:
        await svc.close()


def test_ui_running_view_and_settings_dialog_m3_controls(tmp_path: Path) -> None:
    """Offscreen Qt: RunningView signals & SettingsDialog audio/echo persistence."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)

    sent_texts: list[str] = []
    mic_states: list[bool] = []
    running = RunningViewWidget(repo)
    running.send_text_requested.connect(sent_texts.append)
    running.toggle_mic_requested.connect(mic_states.append)

    running.test_input.setText("你好，星澜！")
    running.send_test_btn.click()
    assert sent_texts == ["你好，星澜！"]

    running.mic_toggle_btn.click()
    assert mic_states == [True]
    assert running.mic_toggle_btn.text() == "关闭麦克风"

    running.mic_toggle_btn.click()
    assert mic_states == [True, False]
    assert running.mic_toggle_btn.text() == "开启麦克风"

    running.set_orchestrator_active(True)
    running.show_turn_result("你好", "晚上好呀")
    running.show_tool_event("动作：vts_set_emotion")
    running.set_status_hint("提示：语音模型未下载")
    app.processEvents()
    assert "晚上好呀" in running.subtitle_label.text()
    assert "vts_set_emotion" in running.tool_status_label.text()
    assert "语音模型未下载" in running.hint_label.text()
    running.close()

    dlg = SettingsDialog(repo)
    dlg._populate_input_devices("USB Mic Test")
    dlg._set_combo_data(dlg.mic_device_combo, "USB Mic Test")
    dlg.echo_cooldown_spin.setValue(600)
    dlg.barge_in_checkbox.setChecked(True)
    dlg._on_save()
    dlg.close()

    saved = repo.load_config()
    assert saved.audio.input_device == "USB Mic Test"
    assert saved.audio.echo_cooldown_ms == 600
    assert saved.audio.barge_in_enabled is True

    reloaded = SettingsDialog(repo)
    assert reloaded.mic_device_combo.currentData() == "USB Mic Test"
    assert reloaded.echo_cooldown_spin.value() == 600
    assert reloaded.barge_in_checkbox.isChecked() is True
    reloaded.close()


# ---------------------------------------------------------------------------
# Review Round 1 (integrate/2) Regression Tests: P0-1..3 & P1-1..7
# ---------------------------------------------------------------------------


async def test_p0_1_consolidation_schema_validation_and_notes_preserve(tmp_path: Path) -> None:
    """Empty/invalid consolidation JSON fails without marking pending entries consolidated."""
    from openvts_live.memory import parse_consolidation_payload

    for bad_payload in (
        {},
        {"facts": "not-a-list"},
        {"facts": [{"wrong_key": "x"}]},
        {"viewer_updates": [{"wrong_key": "x"}]},
    ):
        try:
            parse_consolidation_payload(bad_payload)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for payload: {bad_payload!r}")

    # P2-2: empty string notes must become None so existing viewer notes are preserved
    _facts, updates = parse_consolidation_payload(
        {
            "facts": [],
            "viewer_updates": [
                {"platform": "bilibili", "user_id": "v1", "nickname": "阿明", "notes": ""}
            ],
        }
    )
    assert updates[0]["notes"] is None

    preset, _persona = _make_preset_and_persona(short_term_max_kb=8)
    mem = MemoryService(base_dir=tmp_path)
    try:
        mem.record_interaction(
            preset,
            role="user",
            content="这条不应该被静默丢弃",
            speaker="阿明",
            platform="bilibili",
            user_id="v1",
            schedule_consolidation=False,
        )

        async def _bad_llm(pid: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
            del pid, entries
            return {"unexpected": True}

        mem.consolidator.set_llm_callback(_bad_llm)
        res = await mem.consolidator.consolidate_now(preset, force=True)
        assert res.status == "failed"
        assert mem.short_term.count_pending(preset.id) == 1
    finally:
        await mem.close()


async def test_p1_1_llm_error_surfaces_on_mic_and_danmaku_paths(tmp_path: Path) -> None:
    """LLMClientError on mic and danmaku paths must surface status + error result, never vanish."""
    cfg = _make_config(tmp_path)
    cfg.danmaku.danmaku_window_seconds = 0.1
    cfg.danmaku.idle_heartbeat_seconds = 0.0
    preset, persona = _make_preset_and_persona(short_term_max_kb=8)
    memory = MemoryService(base_dir=tmp_path)

    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, json={"error": {"message": "boom sk-test-key"}}
        )

    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(error_handler))
    statuses: list[str] = []
    results: list[Any] = []
    turn_done = asyncio.Event()

    def _on_turn(_ev: Any, res: Any) -> None:
        results.append(res)
        turn_done.set()

    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
        auto_speak=False,
        on_status_change=statuses.append,
        on_turn_result=_on_turn,
    )
    try:
        mic_event = StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            user_name="主播",
            content="语音测试",
            metadata={"barge_in": False},
        )
        await orch._on_stt_speech_event(mic_event)
        await orch.wait_idle()

        assert len(results) == 1
        assert results[0].finish_reason == "error"
        assert results[0].cancelled is False
        assert "HTTP 500" in results[0].error
        assert any("大模型调用失败" in msg and "HTTP 500" in msg for msg in statuses)
        assert all("sk-test-key" not in msg for msg in statuses)
        assert all("sk-test-key" not in (res.error or "") for res in results)

        results.clear()
        statuses.clear()
        turn_done.clear()
        await orch.start_danmaku()
        assert orch.submit_danmaku_event(
            StreamEvent(
                platform=Platform.BILIBILI,
                event_type=EventType.DANMAKU,
                priority=EventPriority.P2_DANMAKU,
                user_id="u1",
                user_name="甲",
                content="弹幕测试",
            )
        )
        await asyncio.wait_for(turn_done.wait(), timeout=3.0)

        assert len(results) == 1
        assert results[0].finish_reason == "error"
        assert "HTTP 500" in results[0].error
        assert any("大模型调用失败" in msg and "HTTP 500" in msg for msg in statuses)
        assert all("sk-test-key" not in msg for msg in statuses)
    finally:
        await orch.close()
        await llm.aclose()
        await memory.close()


async def test_p2_8_p0_mic_preempts_inflight_turn_with_danmaku_off(tmp_path: Path) -> None:
    """With the danmaku scheduler off, a P0 mic utterance still cancels the active turn."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=8)
    memory = MemoryService(base_dir=tmp_path)
    turn_started = asyncio.Event()
    turn_cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        if "第一句" in user_msg:
            turn_started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                turn_cancelled.set()
                raise
        return _openai_text_response("收到")

    class _RecordingTTS:
        def __init__(self) -> None:
            self._speaking_state_callback: Any = None
            self.stop_calls: list[int] = []

        def set_speaking_state_callback(self, callback: Any) -> None:
            self._speaking_state_callback = callback

        async def stop(self, fade_ms: int = 120) -> None:
            self.stop_calls.append(fade_ms)

    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(handler))
    tts = _RecordingTTS()
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
        tts_service=tts,  # type: ignore[arg-type]
        auto_speak=False,
    )
    try:
        assert orch.danmaku_scheduler.is_running is False
        first_turn = asyncio.create_task(
            orch.handle_event(
                StreamEvent(
                    platform=Platform.TEST,
                    event_type=EventType.TEST_MESSAGE,
                    priority=EventPriority.P2_DANMAKU,
                    user_name="主播",
                    content="第一句",
                )
            )
        )
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)

        mic_event = StreamEvent(
            platform=Platform.MICROPHONE,
            event_type=EventType.SPEECH,
            priority=EventPriority.P0_MIC,
            user_name="主播",
            content="第二句",
            metadata={"barge_in": False},
        )
        await orch._on_stt_speech_event(mic_event)
        await asyncio.wait_for(turn_cancelled.wait(), timeout=2.0)

        first_result = await first_turn
        assert first_result.cancelled is True
        assert 60 in tts.stop_calls
        await orch.wait_idle()
    finally:
        await orch.close()
        await llm.aclose()
        await memory.close()


def test_p0_2_settings_dialog_close_during_inflight_ping(tmp_path: Path, monkeypatch) -> None:
    """Closing SettingsDialog while _PingWorker is running detaches cleanly without crash."""
    import time

    from PySide6.QtWidgets import QApplication

    import openvts_live.ui.widgets.settings_dialog as sd_mod
    from openvts_live.llm.sniffer import PingResult
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)

    async def _slow_ping(**kwargs: Any) -> PingResult:
        del kwargs
        time.sleep(0.15)
        return PingResult(ok=True, normalized_url="https://mock.local/v1", message="ok")

    monkeypatch.setattr(sd_mod, "sniff_and_ping_llm", _slow_ping)

    dlg = SettingsDialog(repo)
    dlg.base_url_edit.setText("https://mock.local/v1")
    dlg.chat_model_combo.setCurrentText("deepseek-flash")
    dlg._on_test_connection()
    # Close immediately while ping thread is still running
    dlg.reject()
    app.processEvents()
    # Drain background ping workers cleanly before test ends
    for w in list(sd_mod._ACTIVE_PING_WORKERS):
        w.wait(2000)
    app.processEvents()


async def test_p0_3_secret_redaction_in_sniffer_and_doctor(tmp_path: Path) -> None:
    """redact_secret, sniff_and_ping_llm, and doctor base_url never leak API keys/tokens."""
    from openvts_live.llm.sniffer import redact_secret, sniff_and_ping_llm

    secret = "sk-TOP+SECRET/TOKEN==12345"
    assert secret not in redact_secret(f"Authorization: Bearer {secret}")
    assert "pass123" not in redact_secret("https://user:pass123@api.example.com/v1?key=abcXYZ")
    assert "abcXYZ" not in redact_secret("https://user:pass123@api.example.com/v1?key=abcXYZ")

    def _err_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(400, json={"error": {"message": f"Invalid key {secret}"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as client:
        res = await sniff_and_ping_llm(
            "https://mock.local/v1?key=" + secret,
            secret,
            LLMProtocol.OPENAI_CHAT,
            "deepseek-flash",
            client=client,
        )
    assert res.ok is False
    assert secret not in (res.message or "")
    assert secret not in (res.error_detail or "")
    assert secret not in (res.request_url or "")

    cfg = _make_config(tmp_path, api_key=secret)
    cfg.llm.base_url = f"https://u:pw@mock.local/v1?api_key={secret}"
    cfg.save_yaml(tmp_path / "config.yaml")
    report = run_doctor(skip_vts=True, data_dir=tmp_path)
    assert secret not in report["llm"]["base_url"]
    assert "pw@" not in report["llm"]["base_url"]


async def test_p1_1_update_config_updates_llm_client_and_clears_backoff(tmp_path: Path) -> None:
    """Hot-updating config updates DirectLLMClient credentials and clears consolidation backoff."""
    cfg_empty = _make_config(tmp_path, api_key="")
    preset, persona = _make_preset_and_persona(short_term_max_kb=8)
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        return _openai_text_response("热更新生效啦！")

    llm = DirectLLMClient(cfg_empty.llm, transport=httpx.MockTransport(handler))
    mem = MemoryService(base_dir=tmp_path)
    orch = LiveSessionOrchestrator(
        config=cfg_empty,
        preset=preset,
        persona=persona,
        memory_service=mem,
        llm_client=llm,
        auto_speak=False,
    )
    try:
        mem.consolidator._backoff_until[preset.id] = 9e12
        cfg_new = _make_config(tmp_path, api_key="sk-hot-updated-999")
        cfg_new.llm.chat.model = "deepseek-v4-pro"
        orch.update_config(cfg_new)

        assert orch.llm_client.config.api_key == "sk-hot-updated-999"
        assert preset.id not in mem.consolidator._backoff_until
        res = await orch.handle_user_text("测试热更新")
        assert res.text == "热更新生效啦！"
        assert seen_auth == ["Bearer sk-hot-updated-999"]
    finally:
        await orch.close()
        await llm.aclose()
        await mem.close()


def test_p1_2_running_view_reads_sqlite_pending_count(tmp_path: Path) -> None:
    """RunningViewWidget displays live SQLite pending count when provider is attached."""
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.running_view import RunningViewWidget

    _ = QApplication.instance() or QApplication([])
    repo = AssetRepository(base_dir=tmp_path)
    vault = repo.create_long_term_vault("cnt_vault")
    persona = RolePersona(id="rp_cnt", name="计数角色")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="ps_cnt",
        name="计数预设",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id=vault.id,
        short_term_max_kb=16,
    )
    repo.save_preset(preset)

    running = RunningViewWidget(repo)
    running.load_preset(preset)
    running.set_short_term_count_provider(lambda: 4096)
    running.refresh_status()
    assert "待整理缓存：约 0.5 / 2 万字" in running.short_term_count_label.text()
    assert "K" not in running.short_term_count_label.text()
    running.close()


async def test_p1_3_barge_in_hangover_preserves_quiet_frames() -> None:
    """EchoGate keeps accepting quiet inter-syllable frames during active barge-in hangover."""
    now = [0.0]
    gate = EchoGate(
        tail_cooldown_ms=350,
        barge_in_enabled=True,
        barge_in_rms_threshold=0.15,
        barge_in_hangover_ms=600,
        clock=lambda: now[0],
    )
    gate.set_tts_speaking(True)
    loud = np.full(320, 0.3, dtype=np.float32)
    quiet = np.full(320, 0.01, dtype=np.float32)

    assert gate.should_accept(loud) == (True, True)
    now[0] += 0.25  # Within 600ms hangover window
    assert gate.should_accept(quiet) == (True, True)
    now[0] += 0.50  # Past 600ms since last loud frame
    assert gate.should_accept(quiet) == (False, False)


async def test_p1_4_close_awaits_direct_turn_and_detaches_callbacks(tmp_path: Path) -> None:
    """orchestrator.close() cancels/awaits active direct turns and detaches callbacks safely."""
    cfg = _make_config(tmp_path)
    preset, persona = _make_preset_and_persona(short_term_max_kb=32)
    turn_started = asyncio.Event()
    turn_cancelled = asyncio.Event()

    class _BlockingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            del request
            turn_started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                turn_cancelled.set()
                raise
            return _openai_text_response("should not finish")

    llm = DirectLLMClient(cfg.llm, transport=_BlockingTransport())
    prior_events: list[bool] = []
    tts = TTSService(
        synthesizer=_FakeSynthesizer(),
        player=AudioPlayer(headless=True),
        realtime=False,
        speaking_state_callback=prior_events.append,
    )
    orch = LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        tts_service=tts,
        llm_client=llm,
        auto_speak=False,
    )
    turn_task = asyncio.create_task(orch.handle_user_text("长时间请求"))
    await turn_started.wait()
    # Close must cancel and await the in-flight direct turn cleanly
    await orch.close()
    assert turn_cancelled.is_set()
    # Callback must be restored immediately (not left pointing to fanout wrapper)
    assert tts._speaking_state_callback == prior_events.append
    with __import__("contextlib").suppress(asyncio.CancelledError):
        await turn_task
    await llm.aclose()


async def test_p1_5_gemini_max_tokens_floor_and_thinking_signatures() -> None:
    """Gemini floors maxOutputTokens above thinkingBudget and preserves thoughtSignature."""
    from openvts_live.llm import LLMMessage
    from openvts_live.models.config import LLMTaskSlotConfig, ThinkingEffort

    # 1) Gemini native
    gem_cfg = LLMConfig(
        provider_id="custom",
        protocol=LLMProtocol.GEMINI_NATIVE,
        base_url="https://gem.local",
        api_key="gem-key",
        chat=LLMTaskSlotConfig(model="models/gemini-4-neon", thinking_effort=ThinkingEffort.MEDIUM),
    )
    gem_bodies: list[dict[str, Any]] = []
    gem_step = [0]

    def gem_handler(request: httpx.Request) -> httpx.Response:
        gem_bodies.append(json.loads(request.content.decode("utf-8")))
        gem_step[0] += 1
        if gem_step[0] == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {"name": "ping", "args": {}},
                                        "thoughtSignature": "sig-gem-xyz",
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "done"}]}}]},
        )

    async with DirectLLMClient(gem_cfg, transport=httpx.MockTransport(gem_handler)) as gem_client:
        r1 = await gem_client.complete([LLMMessage(role="user", content="hi")], max_tokens=512)
        assert gem_bodies[0]["generationConfig"]["maxOutputTokens"] >= 4096 + 256
        assert r1.tool_calls[0].thought_signature == "sig-gem-xyz"
        await gem_client.complete(
            [
                LLMMessage(role="user", content="hi"),
                LLMMessage(role="assistant", tool_calls=r1.tool_calls),
                LLMMessage(
                    role="tool",
                    name="ping",
                    tool_call_id=r1.tool_calls[0].id,
                    content="{}",
                ),
            ],
            max_tokens=512,
        )
        fc_part = gem_bodies[1]["contents"][1]["parts"][0]
        assert fc_part["thoughtSignature"] == "sig-gem-xyz"

    # 2) Anthropic thinking blocks preservation
    ant_cfg = LLMConfig(
        provider_id="anthropic",
        protocol=LLMProtocol.ANTHROPIC_MESSAGES,
        base_url="https://ant.local",
        api_key="ant-key",
        chat=LLMTaskSlotConfig(model="claude-sonnet-5-5", thinking_effort=ThinkingEffort.LOW),
    )
    ant_bodies: list[dict[str, Any]] = []
    ant_step = [0]

    def ant_handler(request: httpx.Request) -> httpx.Response:
        ant_bodies.append(json.loads(request.content.decode("utf-8")))
        ant_step[0] += 1
        if ant_step[0] == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "hmm", "signature": "sig-ant-123"},
                        {"type": "tool_use", "id": "tu_1", "name": "ping", "input": {}},
                    ],
                    "stop_reason": "tool_use",
                },
            )
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        )

    async with DirectLLMClient(ant_cfg, transport=httpx.MockTransport(ant_handler)) as ant_client:
        r1 = await ant_client.complete([LLMMessage(role="user", content="hi")])
        assert r1.thinking_blocks == [
            {"type": "thinking", "thinking": "hmm", "signature": "sig-ant-123"}
        ]
        await ant_client.complete(
            [
                LLMMessage(role="user", content="hi"),
                LLMMessage(
                    role="assistant",
                    tool_calls=r1.tool_calls,
                    thinking_blocks=r1.thinking_blocks,
                ),
                LLMMessage(role="tool", tool_call_id="tu_1", content="{}"),
            ]
        )
        asst_blocks = ant_bodies[1]["messages"][1]["content"]
        assert asst_blocks[0]["type"] == "thinking"
        assert asst_blocks[0]["signature"] == "sig-ant-123"


async def test_p1_7_idempotent_consolidation_retry_no_duplicates(tmp_path: Path) -> None:
    """Retry after mark_consolidated failure skips already-applied batch key."""
    preset, _persona = _make_preset_and_persona(short_term_max_kb=8)
    mem = MemoryService(base_dir=tmp_path)
    try:
        mem.record_interaction(
            preset,
            role="user",
            content="我养了一只橘猫叫年糕",
            speaker="小李",
            platform="bilibili",
            user_id="li1",
            schedule_consolidation=False,
        )

        async def _llm(pid: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
            del pid, entries
            return {
                "facts": [
                    {"content": "小李养了一只橘猫叫年糕", "category": "fact", "importance": 5}
                ],
                "viewer_updates": [
                    {
                        "platform": "bilibili",
                        "user_id": "li1",
                        "nickname": "小李",
                        "increment_count": True,
                    }
                ],
            }

        mem.consolidator.set_llm_callback(_llm)
        orig_mark = mem.short_term.mark_consolidated
        failed_once = [False]

        def _flaky_mark(pid: str, ids: list[str]) -> int:
            if not failed_once[0]:
                failed_once[0] = True
                raise RuntimeError("simulated crash before mark_consolidated")
            return orig_mark(pid, ids)

        mem.short_term.mark_consolidated = _flaky_mark  # type: ignore[method-assign]
        res1 = await mem.consolidator.consolidate_now(preset, force=True)
        assert res1.status == "failed"

        res2 = await mem.consolidator.consolidate_now(preset, force=True)
        assert res2.status == "committed"
        assert res2.facts_committed == 0  # skipped duplicate batch!
        assert mem.short_term.count_pending(preset.id) == 0

        vault = mem.get_vault(preset.long_term_vault_id)
        all_facts = vault.list_memories(limit=20)
        assert len(all_facts) == 1
        profile = vault.get_viewer_profile("bilibili", "li1")
        assert profile is not None
        assert profile.interaction_count == 2  # 1 record_interaction + 1 consolidation (not 3!)
    finally:
        await mem.close()
