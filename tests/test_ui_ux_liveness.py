"""Offline Qt tests for UX liveness improvements (U1–U7)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication

from openvts_live.llm.sniffer import PingResult
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets.model_adapter_page import ModelAdapterPage
from openvts_live.ui.widgets.preflight_panel import (
    VTS_AUTH_GUIDE,
    PreflightCheckPanel,
    get_llm_probe_state,
    is_preflight_dismissed,
    record_llm_probe_result,
    set_preflight_dismissed,
)
from openvts_live.ui.widgets.running_view import RunningViewWidget
from openvts_live.ui.widgets.settings_dialog import (
    TAB_LLM,
    TAB_VOICE,
    TAB_VTS,
    SettingsDialog,
)
from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel
from openvts_live.ui.widgets.vts_expressions_panel import PresetExpressionsWidget
from openvts_live.ui.window import HomePresetsPage, OpenVTSMainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


def _make_repo(tmp_path: Path) -> AssetRepository:
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    install_valid_private_python(tmp_path)
    repo = AssetRepository(base_dir=tmp_path)
    ensure_builtin_assets(repo)
    return repo


def _write_voicelab_ready(tts_dir: Path) -> None:
    tts_dir.mkdir(parents=True, exist_ok=True)
    (tts_dir / ".voicelab_ready.json").write_text(
        json.dumps({"ready": True}),
        encoding="utf-8",
    )
    conv = tts_dir / "checkpoints" / "converter"
    conv.mkdir(parents=True, exist_ok=True)
    (conv / "config.json").write_bytes(b"{}")
    (conv / "checkpoint.pth").write_bytes(b"CKPT")
    ses = tts_dir / "checkpoints" / "base_speakers" / "ses"
    ses.mkdir(parents=True, exist_ok=True)
    (ses / "zh.pth").write_bytes(b"SPK")


def test_u1_llm_and_voice_and_mcp_chips_honest(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    rv = RunningViewWidget(repo)

    # No API key -> 未配置 (not green).
    assert "未配置" in rv.status_llm.text()
    # No TTSService attached -> 未启动 (not green).
    assert "未启动" in rv.status_voice.text()
    # With TTSService attached but engine not installed -> 未安装 (not green).
    rv.set_tts_service(SimpleNamespace(
        set_speaking_state_callback=lambda _cb: None,
        set_voice_state_callback=lambda _cb: None,
        set_subtitle_callback=lambda _cb: None,
        set_lipsync_callback=lambda _cb: None,
        stop=lambda **_kw: None,
    ))  # type: ignore[arg-type]
    assert "未安装" in rv.status_voice.text()
    assert "#059669" not in rv.status_voice.styleSheet()
    # MCP chip hidden from main status row.
    assert rv.status_mcp.isHidden() is True

    # Key filled but never tested -> 未测试 (never green!).
    cfg = repo.load_config()
    cfg.llm.base_url = "https://api.example.com/v1"
    cfg.llm.api_key = "sk-test-key-123"
    cfg.llm.chat.model = "test-model"
    repo.save_config(cfg)
    rv.refresh_status()
    assert "未测试" in rv.status_llm.text()
    assert "#059669" not in rv.status_llm.styleSheet()

    # Probe succeeds -> 正常 (green).
    record_llm_probe_result(
        repo,
        provider_id=cfg.llm.provider_id,
        protocol=cfg.llm.protocol,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        model=cfg.llm.chat.model,
        ok=True,
    )
    rv.refresh_status()
    assert "正常" in rv.status_llm.text()
    assert "#059669" in rv.status_llm.styleSheet()

    # Raw API key never leaked into ui_prefs.json.
    prefs_text = (tmp_path / "runtime" / "ui_prefs.json").read_text(encoding="utf-8")
    assert "sk-test-key-123" not in prefs_text

    # Runtime turn failure -> 失败 with short reason (red).
    rv.set_llm_status("failed", "密钥无效 401")
    assert "失败" in rv.status_llm.text()
    assert "401" in rv.status_llm.text()
    assert "#b91c1c" in rv.status_llm.styleSheet()

    # Advanced panel shows plain-Chinese MCP label only when enabled.
    rv.advanced_toggle_btn.setChecked(True)
    assert rv.mcp_endpoint_label.isHidden() is False
    assert "外部 AI 助手接入" in rv.mcp_endpoint_label.text()
    assert "stdio" not in rv.mcp_endpoint_label.text()

    cfg.mcp.enabled = False
    repo.save_config(cfg)
    rv.refresh_status()
    assert rv.mcp_endpoint_label.isHidden() is True
    rv.close()


async def test_u1_danmaku_no_platform_warns_instead_of_ready(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    stopped = []
    hints: list[str] = []
    actions: list[tuple[str, str]] = []
    orig_set_hint = page.running_view.set_status_hint
    orig_set_action = page.running_view.set_hint_action

    def _capture_hint(text: str, *, action_text: str = "", action_tab: str = "") -> None:
        hints.append(text)
        orig_set_hint(text, action_text=action_text, action_tab=action_tab)

    def _capture_action(action_text: str, action_tab: str) -> None:
        actions.append((action_text, action_tab))
        orig_set_action(action_text, action_tab)

    page.running_view.set_status_hint = _capture_hint  # type: ignore[method-assign]
    page.running_view.set_hint_action = _capture_action  # type: ignore[method-assign]

    class _FakeOrch:
        async def start_danmaku(self) -> dict[str, object]:
            return {"active": True, "adapters": []}

        async def stop_danmaku(self) -> None:
            stopped.append(True)

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

    page._orchestrator = _FakeOrch()  # type: ignore[assignment]
    await page._connect_danmaku_async(page._orchestrator)  # type: ignore[arg-type]
    assert stopped == [True]
    assert "调度就绪" not in page.running_view.danmaku_status_label.text()
    assert page.running_view.is_danmaku_active() is False
    assert any("还没有开启任何弹幕平台" in h for h in hints)
    assert any(tab == "voice:danmaku" for _txt, tab in actions)
    page.close()


def test_u2_u7_settings_tabs_and_single_download_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw

    rtx_4060 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4060",
                vendor_id=0x10DE,
                dedicated_vram_bytes=8192 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=16384,
    )
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4060)

    _app()
    repo = _make_repo(tmp_path)

    # VoicePackPanel with STT ready but TTS missing routes to voice:tts with clear copy.
    stt_dir = tmp_path / "models" / "stt"
    stt_dir.mkdir(parents=True, exist_ok=True)
    (stt_dir / "model.int8.onnx").write_bytes(b"m")
    (stt_dir / "tokens.txt").write_text("t", encoding="utf-8")
    (stt_dir / "silero_vad.onnx").write_bytes(b"v")

    panel = VoicePackPanel(repo)
    opened: list[bool] = []
    focus_emitted: list[str] = []
    panel.open_settings_requested.connect(lambda: opened.append(True))
    panel.open_settings_focus_requested.connect(focus_emitted.append)
    assert panel.banner_label.text() == "AI 还不能发出声音：需要先安装「说话声音」组件。"
    assert panel.action_btn.text() == "安装说话声音"
    assert panel.action_btn.isHidden() is False
    panel.action_btn.click()
    assert opened == [True]
    assert focus_emitted == ["tts"]
    panel.close()

    # Running view routes voice banner click to Settings "voice:tts" tab/focus.
    rv = RunningViewWidget(repo)
    tabs_requested: list[str] = []
    rv.open_settings_requested.connect(tabs_requested.append)
    rv.voice_pack_panel.action_btn.click()
    assert tabs_requested == ["voice:tts"]
    assert rv.tts_tier_badge.text() == "声音：标准 · 中文"
    assert "GPT-SoVITS v2ProPlus" in rv.tts_tier_badge.toolTip()
    assert "GPT-SoVITS v2ProPlus" not in rv.tts_tier_badge.text()
    assert "MOSS-TTS-Nano" not in rv.tts_tier_badge.toolTip()
    assert "OpenVoice V2" not in rv.tts_tier_badge.text()
    rv.close()

    # SettingsDialog tab API, section focus highlight, single badges, and disabled tiers.
    dlg = SettingsDialog(repo, initial_tab=TAB_VOICE, initial_focus="tts")
    assert dlg.tabs.currentIndex() == 2
    assert dlg._highlighted_cards and dlg._highlighted_cards[0][0] is dlg.tts_card
    assert "#0067c0" in dlg.tts_card.styleSheet()
    assert dlg.voice_pack_panel.voice_badge.isHidden() is True
    assert "听音识别" in dlg.voice_pack_panel.hearing_badge.text()
    assert "说话声音" in dlg.voicelab_status_badge.text()
    dlg.open_tab("voice:stt")
    assert dlg._highlighted_cards and dlg._highlighted_cards[0][0] is dlg.audio_card
    dlg._clear_section_highlight()
    assert dlg._highlighted_cards == []
    dlg.open_tab(TAB_LLM)
    assert dlg.tabs.currentIndex() == 0
    dlg.open_tab(TAB_VTS)
    assert dlg.tabs.currentIndex() == 1
    assert dlg.mcp_advanced_card.isHidden() is True
    tier_model = dlg.tts_tier_combo.model()
    assert isinstance(tier_model, QStandardItemModel)
    assert tier_model.item(0).isEnabled() is True
    assert tier_model.item(1).isEnabled() is True
    assert "GPU" in dlg.tts_tier_combo.itemText(1)
    assert "即将推出" not in dlg.tts_tier_combo.itemText(1)
    assert tier_model.item(2).isEnabled() is True
    assert "高档" in dlg.tts_tier_combo.itemText(2)
    assert "CosyVoice3" in (tier_model.item(2).toolTip() or "")
    assert "即将推出" not in dlg.tts_tier_combo.itemText(2)
    dlg.close()


def test_round1b_voice_banner_states_and_tooltips(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)

    # Both missing in running view (route_to_settings=True)
    rv = RunningViewWidget(repo)
    assert (
        rv.voice_pack_panel.banner_label.text()
        == "AI 现在既不能说话，也听不到你：需要准备两个语音组件。"
    )
    assert rv.voice_pack_panel.action_btn.text() == "准备语音功能"
    assert rv.voice_pack_panel.recommended_focus() == "both"
    requested: list[str] = []
    rv.open_settings_requested.connect(requested.append)
    rv.voice_pack_panel.action_btn.click()
    assert requested == ["voice:both"]

    # Legacy OpenVoice V2 alone must NOT mark Stage 4 GPT-SoVITS TTS ready.
    _write_voicelab_ready(tmp_path / "tts_runtime")
    rv.voice_pack_panel.refresh_state()
    assert (
        rv.voice_pack_panel.banner_label.text()
        == "AI 现在既不能说话，也听不到你：需要准备两个语音组件。"
    )
    # Only STT missing once GPT-SoVITS v2ProPlus is ready
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        rv.voice_pack_panel.refresh_state()
    assert (
        rv.voice_pack_panel.banner_label.text()
        == "AI 还听不到你说话：需要下载「听音识别」组件。"
    )
    assert rv.voice_pack_panel.action_btn.text() == "下载听音识别"
    assert "麦克风" in rv.voice_pack_panel.action_btn.toolTip()
    assert rv.voice_pack_panel.recommended_focus() == "stt"
    requested.clear()
    rv.voice_pack_panel.action_btn.click()
    assert requested == ["voice:stt"]
    rv.close()

    # Badge mode uses plain button label + mic tooltip
    badge_panel = VoicePackPanel(repo, show_badges=True, hide_voice_badge=True)
    assert badge_panel.voice_badge.isHidden() is True
    assert badge_panel.action_btn.text() == "下载听音识别"
    assert "麦克风" in badge_panel.action_btn.toolTip()
    badge_panel.close()

    # Settings focus="both" highlights both cards
    dlg = SettingsDialog(repo, initial_tab="voice:both")
    highlighted_widgets = [w for w, _style in dlg._highlighted_cards]
    assert dlg.audio_card in highlighted_widgets
    assert dlg.tts_card in highlighted_widgets
    dlg.close()


def test_u3_save_tests_llm_when_changed(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    ping_calls: list[str] = []

    def _ok_ping(**kwargs: object) -> PingResult:
        ping_calls.append(str(kwargs.get("api_key", "")))
        return PingResult(ok=True, normalized_url="https://api.example.com/v1", message="连接成功")

    dlg = SettingsDialog(repo, ping_handler=_ok_ping)
    dlg.base_url_edit.setText("https://api.example.com/v1")
    dlg.api_key_edit.setText("sk-new-valid")
    dlg.chat_model_combo.setCurrentText("gpt-test")
    dlg._on_save()
    assert ping_calls == ["sk-new-valid"]
    saved = repo.load_config()
    assert saved.llm.api_key == "sk-new-valid"
    state, _reason = get_llm_probe_state(repo, saved)
    assert state == "ok"
    dlg.close()

    # Failure offers 返回修改 (default) vs 仍然保存.
    def _fail_ping(**_kwargs: object) -> PingResult:
        return PingResult(ok=False, normalized_url="", message="测试失败：密钥无效")

    dlg2 = SettingsDialog(repo, ping_handler=_fail_ping)
    dlg2.api_key_edit.setText("sk-bad-key")
    with patch.object(dlg2, "_confirm_save_despite_ping_failure", return_value=False):
        dlg2._on_save()
    assert repo.load_config().llm.api_key == "sk-new-valid"
    assert dlg2.tabs.currentIndex() == 0
    dlg2.close()

    dlg3 = SettingsDialog(repo, ping_handler=_fail_ping)
    dlg3.api_key_edit.setText("sk-offline-key")
    with patch.object(dlg3, "_confirm_save_despite_ping_failure", return_value=True):
        dlg3._on_save()
    saved3 = repo.load_config()
    assert saved3.llm.api_key == "sk-offline-key"
    state3, reason3 = get_llm_probe_state(repo, saved3)
    assert state3 == "failed"
    assert "密钥无效" in reason3
    dlg3.close()


def test_u4_live_controls_verbatim_and_transcript_labels(tmp_path: Path) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    rv = RunningViewWidget(repo)

    stop_emitted: list[bool] = []
    pause_emitted: list[bool] = []
    send_emitted: list[str] = []
    rv.stop_line_requested.connect(lambda: stop_emitted.append(True))
    rv.pause_ai_toggled.connect(pause_emitted.append)
    rv.send_text_requested.connect(send_emitted.append)

    rv.stop_line_btn.click()
    assert stop_emitted == [True]

    # Without orchestrator, pause_ai_btn is disabled and no-ops (P2-6).
    assert rv.pause_ai_btn.isEnabled() is False
    rv._on_pause_ai_toggled(True)
    assert pause_emitted == []
    assert rv.paused_banner.isHidden() is True

    rv.set_orchestrator_active(True)
    assert rv.pause_ai_btn.isEnabled() is True
    rv.pause_ai_btn.click()
    assert pause_emitted == [True]
    assert rv.paused_banner.isHidden() is False
    assert rv.pause_ai_btn.text() == "继续 AI"
    rv.pause_ai_btn.click()
    assert pause_emitted == [True, False]
    assert rv.paused_banner.isHidden() is True

    # Verbatim checkbox refuses to fake speech when TTS engine isn't installed (P1-4).
    rv.speak_verbatim_cb.setChecked(True)
    rv.test_input.setText("没装引擎")
    rv.send_test_btn.click()
    assert send_emitted == []
    assert "尚未安装" in rv.hint_label.text()
    assert rv.hint_action_btn.isHidden() is False
    assert rv._hint_action_tab == "voice:tts"
    items_before = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
    assert not any("没装引擎" in item for item in items_before)

    # Engine ready on disk but no speech service attached -> still refuses (P2-6).
    _write_voicelab_ready(tmp_path / "tts_runtime")
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        rv.refresh_status()
    rv.test_input.setText("欢迎新朋友")
    rv.send_test_btn.click()
    assert send_emitted == []
    assert "尚未启动" in rv.hint_label.text()
    items_before = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
    assert not any("欢迎新朋友" in item for item in items_before)

    # With a ready speech service, verbatim checkbox bypasses AI send_text_requested.
    fake_tts = SimpleNamespace(
        set_speaking_state_callback=lambda _cb: None,
        set_voice_state_callback=lambda _cb: None,
        set_subtitle_callback=lambda _cb: None,
        set_lipsync_callback=lambda _cb: None,
        speak=lambda *_a, **_kw: None,
        stop=lambda **_kw: None,
    )
    rv.set_tts_service(fake_tts)  # type: ignore[arg-type]
    # Without a running asyncio loop, scheduling fails so checkbox stays checked and nothing logs.
    rv.test_input.setText("欢迎新朋友")
    rv.send_test_btn.click()
    assert send_emitted == []
    assert rv.speak_verbatim_cb.isChecked() is True
    assert rv.log_list.count() == 0

    # Once scheduling succeeds, verbatim message logs and checkbox auto-unchecks.
    scheduled_factories: list[object] = []
    rv._schedule_vts = lambda fn: (scheduled_factories.append(fn), True)[1]  # type: ignore[method-assign]
    rv.test_input.setText("欢迎新朋友")
    rv.send_test_btn.click()
    assert send_emitted == []
    assert len(scheduled_factories) == 1
    assert rv.speak_verbatim_cb.isChecked() is False
    assert "直接念出：欢迎新朋友" in rv.log_list.item(rv.log_list.count() - 1).text()

    # Distinct transcript labels + latency display.
    rv.show_turn_result("早上好", "早呀！", source_label="你（麦克风）")
    rv.show_turn_result("你好呀", "欢迎来到直播间！", source_label="弹幕 · 小明")
    rv.set_last_latency(1.8)
    app.processEvents()
    items = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
    assert "你（麦克风）：早上好" in items
    assert "AI：早呀！" in items
    assert "弹幕 · 小明：你好呀" in items
    assert "AI：欢迎来到直播间！" in items
    assert rv.latency_label.text() == "上次反应 1.8 秒"
    rv.close()


def test_u4_back_confirm_when_live(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    persona = RolePersona(id="p_live", name="小星")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("live_v")
    preset = CharacterPreset(
        id="ps_live",
        name="小星开播",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)
    page = HomePresetsPage(repo)
    page.stack.setCurrentWidget(page.running_view)

    class _DummyOrch:
        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

        async def close(self) -> None:
            pass

    page._orchestrator = _DummyOrch()  # type: ignore[assignment]
    with patch("openvts_live.ui.window.ask_confirm", return_value=False) as mock_confirm:
        page.show_home(confirm=True)
    mock_confirm.assert_called_once()
    assert page.stack.currentWidget() is page.running_view

    page._on_orchestrator_turn_result(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            user_name="阿花",
            content="主播好",
        ),
        SimpleNamespace(text="阿花晚上好", finish_reason="stop", rounds_used=1, usage={}),
    )
    page._orchestrator = None
    page.close()


async def test_u4_stop_line_and_pause_resume_orchestrator(tmp_path: Path) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    events: list[str] = []

    class _FakeTTS:
        async def stop(self, fade_ms: int = 120) -> dict[str, object]:
            events.append(f"tts_stop:{fade_ms}")
            return {}

    class _FakeOrch:
        tts_service = _FakeTTS()

        def cancel_current_turn(self) -> None:
            events.append("cancel_turn")

        async def stop_microphone(self) -> None:
            events.append("stop_mic")

        async def start_microphone(self) -> bool:
            events.append("start_mic")
            return True

        async def stop_danmaku(self) -> None:
            events.append("stop_dm")

        async def start_danmaku(self) -> dict[str, object]:
            events.append("start_dm")
            return {"active": True, "adapters": [{"platform": "bilibili", "is_running": True}]}

        def detach_callbacks(self) -> None:
            pass

    page._orchestrator = _FakeOrch()  # type: ignore[assignment]
    page._on_stop_line_requested()
    await asyncio.sleep(0.05)
    assert "cancel_turn" in events
    assert "tts_stop:120" in events

    events.clear()
    page.running_view.set_mic_active(True)
    page.running_view.set_danmaku_status(True, "bilibili")
    app.processEvents()
    page._on_pause_ai_toggled(True)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert "stop_mic" in events
    assert "stop_dm" in events
    assert page.running_view.is_mic_active() is False
    assert page.running_view.is_danmaku_active() is False

    events.clear()
    page._on_pause_ai_toggled(False)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert "start_mic" in events
    assert "start_dm" in events
    assert page.running_view.is_mic_active() is True
    assert page.running_view.is_danmaku_active() is True
    page._orchestrator = None
    page.close()


def test_u5_preflight_panel_checks_and_dismiss(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    assert is_preflight_dismissed(repo) is False
    panel = PreflightCheckPanel(repo, async_check=False)
    statuses = panel.statuses()
    assert set(statuses.keys()) == {"llm", "tts", "stt", "vts", "mic", "virtual_cable"}
    assert statuses["llm"] == "error"
    assert statuses["tts"] == "error"
    assert VTS_AUTH_GUIDE in panel._rows["vts"].detail_label.text()

    _write_voicelab_ready(tmp_path / "tts_runtime")
    try:
        from tests._voice_private_python import install_fake_gpu_torch_for_host
    except ImportError:
        from _voice_private_python import install_fake_gpu_torch_for_host

    install_fake_gpu_torch_for_host(tmp_path)
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        panel.recheck(sync=True)
    assert panel.statuses()["tts"] == "ok"

    set_preflight_dismissed(repo, True)
    assert is_preflight_dismissed(repo) is True
    win = OpenVTSMainWindow(repo=repo)
    assert win.maybe_show_first_run_preflight() is None
    win.close()
    panel.close()


def test_u6_plain_wording_model_adapter_and_expressions(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    adapter = ModelAdapterPage(repo)
    assert adapter.sniff_model_btn.text() == "读取当前模型"
    assert "嗅探" not in adapter.vts_status_label.text()
    adapter.close()

    expr = PresetExpressionsWidget()
    assert expr.sniff_btn.text() == "读取 VTS 表情"
    assert "已读取 0 项" in expr.summary_label.text()
    expr.close()


def test_round1c_persona_wizard_preserves_speech_samples(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.asset_dialogs import PersonaWizardDialog

    _app()
    repo = _make_repo(tmp_path)
    wizard = PersonaWizardDialog(repo)
    wizard.choose_create()
    wizard.name_edit.setText("小星测试")
    editor = wizard.editor
    assert editor is not None
    editor.catchphrases_edit.setPlainText("哇塞\n好耶")
    editor.example_dialogues_edit.setPlainText("主播晚上好 -> 晚上好呀，今天过得怎么样？")
    first_scene_key = next(iter(editor.scene_style_edits))
    editor.scene_style_edits[first_scene_key].setText("轻快打招呼")
    editor.max_sentence_chars_spin.setValue(36)
    editor.topic_pool_edit.setPlainText("最近玩了什么游戏")
    editor.ack_fillers_edit.setPlainText("嗯？\n我在听")
    editor.error_fallback_edit.setPlainText("哎呀卡了一下")

    persona = wizard.build_persona()
    repo.save_persona(persona)
    reloaded = repo.get_persona(persona.id)
    assert reloaded is not None
    assert reloaded.catchphrases == ["哇塞", "好耶"]
    assert len(reloaded.example_dialogues) == 1
    assert reloaded.example_dialogues[0].user == "主播晚上好"
    assert reloaded.example_dialogues[0].reply == "晚上好呀，今天过得怎么样？"
    assert reloaded.scene_styles.get(first_scene_key) == "轻快打招呼"
    assert reloaded.max_sentence_chars == 36
    assert reloaded.topic_pool == ["最近玩了什么游戏"]
    assert reloaded.ack_fillers == ["嗯？", "我在听"]
    assert reloaded.error_fallback_lines == ["哎呀卡了一下"]
    wizard.close()


def test_round1c_turn_timing_updates_latency_and_ignores_none(tmp_path: Path) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)

    ev = StreamEvent(
        platform=Platform.MICROPHONE,
        event_type=EventType.SPEECH,
        priority=EventPriority.P0_MIC,
        user_name="主播",
        content="你好",
    )
    page._on_orchestrator_turn_timing(ev, SimpleNamespace(first_audio_latency_ms=1500))
    app.processEvents()
    assert page.running_view.latency_label.text() == "上次反应 1.5 秒"
    assert page.running_view.latency_label.isHidden() is False

    # Nothing spoken (None) keeps the previous value.
    page._on_orchestrator_turn_timing(ev, SimpleNamespace(first_audio_latency_ms=None))
    app.processEvents()
    assert page.running_view.latency_label.text() == "上次反应 1.5 秒"

    # Zero latency stays visible when reported explicitly.
    page._on_orchestrator_turn_timing(ev, SimpleNamespace(first_audio_latency_ms=0))
    app.processEvents()
    assert page.running_view.latency_label.text() == "上次反应 0.0 秒"
    assert page.running_view.latency_label.isHidden() is False

    # Verify open_running wires on_turn_timing into LiveSessionOrchestrator.
    captured_kwargs: dict[str, object] = {}

    class _FakeOrch:
        def __init__(self, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)

        def is_llm_configured(self) -> bool:
            return False

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": False}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

        async def close(self) -> None:
            pass

    preset = repo.list_presets()[0]
    with patch("openvts_live.runtime.orchestrator.LiveSessionOrchestrator", _FakeOrch):
        page.open_running(preset)
    assert callable(captured_kwargs.get("on_turn_timing"))
    page.stop_preset()
    page.close()


def test_round1c_settings_stream_replies_and_ack_filler_roundtrip(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    dlg = SettingsDialog(repo)
    assert dlg.stream_replies_cb.text() == "边想边说（更快开口）"
    assert dlg.stream_replies_cb.isChecked() is True
    assert dlg.ack_filler_delay_spin.value() == 700
    assert dlg.ack_filler_delay_spin.minimum() == 0
    assert dlg.ack_filler_delay_spin.maximum() == 10000

    dlg.stream_replies_cb.setChecked(False)
    dlg.ack_filler_delay_spin.setValue(5000)
    saved = dlg.build_config()
    assert saved.llm.stream_replies is False
    assert saved.audio.ack_filler_delay_ms == 5000
    repo.save_config(saved)
    dlg.close()

    reloaded = SettingsDialog(repo)
    assert reloaded.stream_replies_cb.isChecked() is False
    assert reloaded.ack_filler_delay_spin.value() == 5000
    reloaded.close()


async def test_fix_p1_1_rapid_pause_resume_serializes_and_keeps_warning(tmp_path: Path) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    stop_gate = asyncio.Event()
    calls: list[str] = []

    class _SlowOrch:
        async def stop_microphone(self) -> None:
            calls.append("stop_mic")
            await stop_gate.wait()

        async def start_microphone(self) -> bool:
            calls.append("start_mic")
            return True

        async def stop_danmaku(self) -> None:
            calls.append("stop_dm")

        async def start_danmaku(self) -> dict[str, object]:
            calls.append("start_dm")
            return {"active": True, "adapters": [{"platform": "bilibili", "is_running": True}]}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

    page._orchestrator = _SlowOrch()  # type: ignore[assignment]
    page.running_view.set_orchestrator_active(True)
    page.running_view.set_mic_active(True)
    page.running_view.set_danmaku_status(True, "bilibili")
    page.running_view.set_status_hint(
        "大模型调用失败：401",
        action_text="检查大模型",
        action_tab="llm",
    )

    # Click pause then immediately resume before stop_microphone finishes.
    page._on_pause_ai_toggled(True)
    await asyncio.sleep(0.01)
    page._on_pause_ai_toggled(False)
    stop_gate.set()
    await asyncio.sleep(0.1)
    app.processEvents()

    assert page.running_view.is_mic_active() is True
    assert page.running_view.is_danmaku_active() is True
    assert calls.index("stop_mic") < calls.index("start_mic")
    # Routine stop status must not overwrite warning while pausing.
    assert "大模型调用失败" in page.running_view.hint_label.text()
    page._orchestrator = None
    page.close()


def test_fix_p1_2_manual_ping_cancel_and_live_turn_sync_preflight(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    cfg.llm.base_url = "https://api.example.com/v1"
    cfg.llm.api_key = "sk-good-K1"
    cfg.llm.chat.model = "test-model"
    repo.save_config(cfg)

    record_llm_probe_result(
        repo,
        provider_id=cfg.llm.provider_id,
        protocol=cfg.llm.protocol,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        model=cfg.llm.chat.model,
        ok=True,
    )
    assert get_llm_probe_state(repo, cfg)[0] == "ok"

    # Manual test with invalid K2 then Cancel must NOT clobber K1.
    dlg = SettingsDialog(
        repo,
        ping_handler=lambda **_kw: PingResult(ok=False, normalized_url="", message="401 无效"),
    )
    dlg.api_key_edit.setText("sk-bad-K2")
    dlg._on_test_connection()
    dlg.reject()
    dlg.close()

    assert get_llm_probe_state(repo, repo.load_config())[0] == "ok"

    # Live turn failure persists and agrees with PreflightCheckPanel.
    page = HomePresetsPage(repo)

    class _MatchOrch:
        config = cfg

    page._orchestrator = _MatchOrch()  # type: ignore[assignment]
    page._on_orchestrator_turn_result(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            user_name="阿花",
            content="hi",
        ),
        SimpleNamespace(
            text="",
            error="HTTP 401",
            finish_reason="error",
            rounds_used=1,
            usage={},
        ),
    )
    panel = PreflightCheckPanel(repo, async_check=False)
    assert panel.statuses()["llm"] == "error"
    assert "401" in panel._rows["llm"].detail_label.text()

    # Live turn success flips both running chip and preflight back to ok.
    page._on_orchestrator_turn_result(
        StreamEvent(
            platform=Platform.BILIBILI,
            event_type=EventType.DANMAKU,
            priority=EventPriority.P2_DANMAKU,
            user_name="阿花",
            content="hi",
        ),
        SimpleNamespace(text="你好呀", finish_reason="stop", rounds_used=1, usage={}),
    )
    panel.recheck(sync=True)
    assert panel.statuses()["llm"] == "ok"
    page._orchestrator = None
    panel.close()
    page.close()


async def test_fix_p1_3_vts_reconnect_connecting_and_deleted_dialog(tmp_path: Path) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)
    gate = asyncio.Event()

    class _ConnectingClient:
        is_connected = False
        is_connecting = True

        async def connect(self, **_kw: object) -> None:
            await gate.wait()

        async def close(self) -> None:
            pass

    class _Ctrl:
        is_vts_ready = False
        tracking_profile = "ios"
        client = _ConnectingClient()

        def set_lipsync_level_sync(self, _level: float) -> None:
            pass

        async def set_lipsync_level(self, _level: float) -> None:
            pass

        def get_current_frame(self) -> None:
            return None

    win = OpenVTSMainWindow(repo=repo, vts_controller=_Ctrl())  # type: ignore[arg-type]
    assert await win.reconnect_vts_async() == "connecting"

    # Closing PreflightDialog while reconnect is pending must not raise RuntimeError.
    import shiboken6

    from openvts_live.ui.widgets.preflight_panel import PreflightCheckPanel

    info_calls: list[dict[str, object]] = []
    recheck_calls: list[str] = []
    orig_recheck = PreflightCheckPanel.recheck

    def _spy_recheck(panel_self: object, *args: object, **kwargs: object) -> dict[str, str]:
        recheck_calls.append("called")
        return orig_recheck(panel_self, *args, **kwargs)  # type: ignore[arg-type]

    async def _fake_reconnect() -> str:
        return await _wait_connecting(gate)

    with (
        patch(
            "openvts_live.ui.window.InfoBar.info",
            side_effect=lambda **kw: info_calls.append(kw),
        ),
        patch.object(win, "reconnect_vts_async", new=_fake_reconnect),
        patch.object(PreflightCheckPanel, "recheck", _spy_recheck),
    ):
        dlg = win.open_preflight_dialog(exec_dialog=False)
        recheck_calls.clear()  # ignore the panel's constructor-time recheck
        win._schedule_vts_reconnect(dlg)
        await asyncio.sleep(0)
        shiboken6.delete(dlg)
        assert shiboken6.isValid(dlg) is False
        gate.set()
        await asyncio.sleep(0.05)
        app.processEvents()
    assert any(
        "正在等待 VTube Studio 授权" in str(call.get("title", "")) for call in info_calls
    )
    # Parent fallback: the deleted dialog is not used as an InfoBar parent.
    assert info_calls and info_calls[0]["parent"] is win
    assert recheck_calls == []
    assert len(win._reconnect_tasks) == 0
    win.close()


async def _wait_connecting(gate) -> str:
    await gate.wait()
    return "connecting"


def test_fix_p1_5_config_and_reload_preserve_hint_action_button(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)

    class _Orch:
        def is_llm_configured(self) -> bool:
            return False

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": False}

        def update_config(self, _cfg: object) -> None:
            pass

    orch = _Orch()
    page._orchestrator = orch  # type: ignore[assignment]
    page._apply_inline_hints(orch)  # type: ignore[arg-type]
    assert page.running_view.hint_action_btn.isHidden() is False
    assert page.running_view._hint_action_tab == "llm"

    page.on_config_updated(repo.load_config())
    assert page.running_view.hint_action_btn.isHidden() is False
    assert page.running_view._hint_action_tab == "llm"

    page._on_voice_reload_completed(orch, {})
    assert page.running_view.hint_action_btn.isHidden() is False

    page.refresh_voice_pack_state(reload_models=True)
    assert page.running_view.hint_action_btn.isHidden() is False
    page._orchestrator = None
    page.close()


def test_fix_p2_1_saved_unavailable_tts_tier_coerced_to_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import hardware as hw

    rtx_4070 = hw.probe_hardware(
        adapters=[
            hw.RawAdapterDescriptor(
                name="NVIDIA GeForce RTX 4070",
                vendor_id=0x10DE,
                dedicated_vram_bytes=12288 * 1024 * 1024,
            )
        ],
        cpu_cores=8,
        ram_mb=32768,
    )
    monkeypatch.setattr(hw, "probe_hardware", lambda **_kw: rtx_4070)

    _app()
    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    # Medium (GPU) tier is now implemented and preserved on load/save.
    cfg.audio.tts_tier = "medium"
    repo.save_config(cfg)

    dlg_med = SettingsDialog(repo)
    assert dlg_med.tts_tier_combo.currentData() == "medium"
    assert dlg_med.tts_tier_notice_label.isHidden() is True
    assert dlg_med.build_config().audio.tts_tier == "medium"
    dlg_med.close()

    # High (CosyVoice2-0.5B) tier is now implemented and preserved on load/save.
    cfg.audio.tts_tier = "high"
    repo.save_config(cfg)

    dlg = SettingsDialog(repo)
    assert dlg.tts_tier_combo.currentData() == "high"
    assert dlg.tts_tier_notice_label.isHidden() is True
    saved = dlg.build_config()
    assert saved.audio.tts_tier == "high"
    dlg.close()


def test_fix_p2_2_preflight_recheck_runs_async_and_disables_button(tmp_path: Path) -> None:
    import threading

    _app()
    repo = _make_repo(tmp_path)
    seen_threads: list[int] = []
    main_ident = threading.get_ident()

    def _slow_inputs() -> list[dict[str, object]]:
        seen_threads.append(threading.get_ident())
        return []

    with patch("openvts_live.ui.widgets.preflight_panel.list_input_devices", _slow_inputs):
        panel = PreflightCheckPanel(repo, async_check=True)
        assert panel.recheck_btn.isEnabled() is False
        assert panel.wait_for_recheck(3000) is True
        assert panel.recheck_btn.isEnabled() is True
        assert seen_threads and seen_threads[0] != main_ident
        panel.close()


def test_fix_p2_3_and_p2_4_voice_unstarted_and_llm_override_on_qt_thread(tmp_path: Path) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    _write_voicelab_ready(tmp_path / "tts_runtime")
    rv = RunningViewWidget(repo)
    # Files exist on disk, but no TTSService attached -> must show 未启动 (not green!).
    assert "未启动" in rv.status_voice.text()
    assert "#059669" not in rv.status_voice.styleSheet()

    # Override is updated in _apply_llm_status (Qt thread), not before emit.
    rv._llm_runtime_override = None
    rv._llm_state_signal.disconnect(rv._apply_llm_status)
    rv.set_llm_status("failed", "timeout")
    assert rv._llm_runtime_override is None
    rv._llm_state_signal.connect(rv._apply_llm_status)
    rv._apply_llm_status("failed", "timeout")
    app.processEvents()
    assert rv._llm_runtime_override == ("failed", "timeout")
    rv.close()


def test_fix_p2_7_async_ping_worker_save_and_close_mid_ping(tmp_path: Path) -> None:
    import time

    from openvts_live.ui.widgets.settings_dialog import drain_active_settings_workers

    app = _app()
    repo = _make_repo(tmp_path)

    async def _slow_ok_ping(**_kw: object) -> PingResult:
        await asyncio_sleep(0.05)
        return PingResult(ok=True, normalized_url="https://api.example.com/v1", message="ok")

    import asyncio as _asyncio

    asyncio_sleep = _asyncio.sleep

    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _slow_ok_ping):
        dlg = SettingsDialog(repo)
        dlg.base_url_edit.setText("https://api.example.com/v1")
        dlg.api_key_edit.setText("sk-async-good")
        dlg._on_save()
        assert dlg.save_btn.isEnabled() is False
        assert "正在测试连接" in dlg.save_btn.text()
        deadline = time.monotonic() + 3.0
        while dlg._ping_worker is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert repo.load_config().llm.api_key == "sk-async-good"
        assert get_llm_probe_state(repo, repo.load_config())[0] == "ok"
        dlg.close()

    # Close mid-ping must not crash or overwrite saved config.
    async def _hang_ping(**_kw: object) -> PingResult:
        await _asyncio.sleep(1.5)
        return PingResult(ok=True, normalized_url="https://api.example.com/v1", message="late")

    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _hang_ping):
        dlg2 = SettingsDialog(repo)
        dlg2.api_key_edit.setText("sk-should-not-save")
        dlg2._on_save()
        assert dlg2._ping_worker is not None
        dlg2.close()
        drain_active_settings_workers(wait_ms=2500)
        app.processEvents()
        assert repo.load_config().llm.api_key == "sk-async-good"


# ---------------------------------------------------------------------------
# Fix Round 3 (cross-family review 2-ui): P1-1..P1-4, P2-1..P2-9
# ---------------------------------------------------------------------------


def _configured_repo(tmp_path: Path, *, api_key: str = "sk-K1-good") -> AssetRepository:
    repo = _make_repo(tmp_path)
    cfg = repo.load_config()
    cfg.llm.base_url = "https://api.example.com/v1"
    cfg.llm.api_key = api_key
    cfg.llm.chat.model = "test-model"
    repo.save_config(cfg)
    return repo


def _danmaku_event() -> StreamEvent:
    return StreamEvent(
        platform=Platform.BILIBILI,
        event_type=EventType.DANMAKU,
        priority=EventPriority.P2_DANMAKU,
        user_name="阿花",
        content="主播好",
    )


class _ToggleOrch:
    """Fake orchestrator recording mic/danmaku calls with an optional slow mic start."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.start_mic_gate: object | None = None

    async def stop_microphone(self) -> None:
        self.calls.append("stop_mic")

    async def start_microphone(self) -> bool:
        self.calls.append("start_mic")
        gate = self.start_mic_gate
        if gate is not None:
            await gate.wait()  # type: ignore[union-attr]
        return True

    async def stop_danmaku(self) -> None:
        self.calls.append("stop_dm")

    async def start_danmaku(self) -> dict[str, object]:
        self.calls.append("start_dm")
        return {"active": True, "adapters": [{"platform": "bilibili", "is_running": True}]}

    def cancel_current_turn(self) -> None:
        pass

    def detach_callbacks(self) -> None:
        pass


def test_fix3_p1_1_manual_ping_mid_edit_attributes_to_pinged_config(
    tmp_path: Path,
) -> None:
    _app()
    repo = _make_repo(tmp_path)
    seen: list[str] = []
    holder: dict[str, SettingsDialog] = {}

    def _ping_and_fix(**kwargs: object) -> PingResult:
        seen.append(str(kwargs.get("api_key", "")))
        dlg_in = holder["dlg"]
        # The user fixes the typo while the old-key ping is still running.
        dlg_in.api_key_edit.setText("sk-fixed-good")
        return PingResult(ok=False, normalized_url="", message="测试失败：401 密钥无效")

    dlg = SettingsDialog(repo, ping_handler=_ping_and_fix)
    holder["dlg"] = dlg
    dlg.base_url_edit.setText("https://api.example.com/v1")
    dlg.api_key_edit.setText("sk-typo-bad")
    dlg._on_test_connection()
    assert seen == ["sk-typo-bad"]
    assert "配置在测试期间已更改，请重新测试" in dlg.ping_status_label.text()
    assert dlg.api_key_edit.isEnabled() is True
    assert dlg._pending_ping is None

    bad_cfg = repo.load_config().model_copy(deep=True)
    bad_cfg.llm.provider_id = str(dlg.provider_combo.currentData())
    bad_cfg.llm.protocol = dlg._current_protocol()
    bad_cfg.llm.base_url = "https://api.example.com/v1"
    bad_cfg.llm.api_key = "sk-typo-bad"
    bad_cfg.llm.chat.model = dlg.chat_model_combo.currentText().strip()
    fixed_cfg = bad_cfg.model_copy(deep=True)
    fixed_cfg.llm.api_key = "sk-fixed-good"
    # The failure belongs to the pinged key only; the corrected key stays untested.
    assert get_llm_probe_state(repo, bad_cfg)[0] == "failed"
    assert get_llm_probe_state(repo, fixed_cfg)[0] == "untested"
    dlg.close()


async def test_fix3_p1_1_save_ping_mid_edit_aborts_save_and_keeps_url(
    tmp_path: Path,
) -> None:
    import asyncio
    import time as _time

    app = _app()
    repo = _make_repo(tmp_path)

    async def _slow_ok_ping(**_kw: object) -> PingResult:
        await asyncio.sleep(0.05)
        return PingResult(
            ok=True,
            normalized_url="https://old-normalized.example.com/v1",
            message="连接成功",
        )

    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _slow_ok_ping):
        dlg = SettingsDialog(repo)
        dlg.base_url_edit.setText("https://old.example.com/v1")
        dlg.api_key_edit.setText("sk-K2-pinged")
        dlg.chat_model_combo.setCurrentText("m1")
        dlg._on_save()
        # LLM fields are locked while the connection test runs.
        assert dlg.api_key_edit.isEnabled() is False
        assert dlg.base_url_edit.isEnabled() is False
        assert dlg._ping_worker is not None
        # Simulate fields changing mid-ping.
        dlg.api_key_edit.setText("sk-K3-untested")
        dlg.base_url_edit.setText("https://new.example.com/v1")
        deadline = _time.monotonic() + 3.0
        while dlg._ping_worker is not None and _time.monotonic() < deadline:
            app.processEvents()
            await asyncio.sleep(0.02)
        app.processEvents()
        assert dlg._ping_worker is None
        assert "配置在测试期间已更改，请重新保存" in dlg.ping_status_label.text()
        # Save was NOT committed and the edited URL was NOT clobbered.
        saved_key = repo.load_config().llm.api_key
        assert saved_key not in ("sk-K3-untested", "sk-K2-pinged")
        assert dlg.base_url_edit.text() == "https://new.example.com/v1"
        assert dlg.api_key_edit.isEnabled() is True
        # Probe recorded for the pinged K2, not for the untested K3.
        k2 = repo.load_config().model_copy(deep=True)
        k2.llm.provider_id = str(dlg.provider_combo.currentData())
        k2.llm.protocol = dlg._current_protocol()
        k2.llm.base_url = "https://old.example.com/v1"
        k2.llm.api_key = "sk-K2-pinged"
        k2.llm.chat.model = "m1"
        k3 = k2.model_copy(deep=True)
        k3.llm.api_key = "sk-K3-untested"
        assert get_llm_probe_state(repo, k2)[0] == "ok"
        assert get_llm_probe_state(repo, k3)[0] == "untested"
        dlg.close()


async def test_fix3_p1_2_manual_probe_syncs_chip_and_preflight(tmp_path: Path) -> None:
    import asyncio
    import time as _time

    app = _app()
    repo = _configured_repo(tmp_path)
    cfg = repo.load_config()

    class _Orch:
        def __init__(self) -> None:
            self.config = cfg

        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": True, "vad_ready": True}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

        async def close(self) -> None:
            pass

    async def _ok_ping(**_kw: object) -> PingResult:
        return PingResult(
            ok=True,
            normalized_url="https://api.example.com/v1",
            message="连接成功",
        )

    async def _fail_ping(**_kw: object) -> PingResult:
        return PingResult(ok=False, normalized_url="", message="测试失败：401 密钥无效")

    async def _wait_ping(dlg: SettingsDialog) -> None:
        deadline = _time.monotonic() + 3.0
        while dlg._ping_worker is not None and _time.monotonic() < deadline:
            app.processEvents()
            await asyncio.sleep(0.02)
        app.processEvents()

    win = OpenVTSMainWindow(repo=repo)
    page = win.home_page
    rv = page.running_view
    page._orchestrator = _Orch()  # type: ignore[assignment]
    rv.set_orchestrator_active(True)

    # 1) Live-turn failure -> follow 「检查大模型」 -> manual test succeeds -> save.
    record_llm_probe_result(
        repo,
        provider_id=cfg.llm.provider_id,
        protocol=cfg.llm.protocol,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        model=cfg.llm.chat.model,
        ok=False,
        message="HTTP 401 密钥无效",
    )
    rv.set_llm_status("failed", "HTTP 401 密钥无效")
    rv.set_status_hint("大模型调用失败：HTTP 401", action_text="检查大模型", action_tab="llm")
    app.processEvents()
    assert "失败" in rv.status_llm.text()

    dlg = win.open_settings_dialog(exec_dialog=False)
    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _ok_ping):
        dlg._on_test_connection()
        await _wait_ping(dlg)
    assert "正常" in rv.status_llm.text()
    assert rv._llm_runtime_override == ("ok", "")
    assert get_llm_probe_state(repo, cfg)[0] == "ok"
    assert rv.hint_label.text() == ""
    dlg._on_save()  # signature unchanged -> commits immediately
    app.processEvents()
    assert "正常" in rv.status_llm.text()
    assert get_llm_probe_state(repo, repo.load_config())[0] == "ok"

    # 2) Reverse: good-turn override ok, then manual test of the same saved config fails.
    rv.set_llm_status("ok")
    app.processEvents()
    dlg2 = win.open_settings_dialog(exec_dialog=False)
    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _fail_ping):
        dlg2._on_test_connection()
        await _wait_ping(dlg2)
    assert "失败" in rv.status_llm.text()
    assert get_llm_probe_state(repo, repo.load_config())[0] == "failed"
    panel = PreflightCheckPanel(repo, async_check=False)
    assert panel.statuses()["llm"] == "error"
    dlg2.reject()
    app.processEvents()
    assert "失败" in rv.status_llm.text()
    assert panel.statuses()["llm"] == "error"
    panel.close()

    # 3) Probing an unsaved edit must not change the saved config's chip.
    dlg3 = win.open_settings_dialog(exec_dialog=False)
    dlg3.api_key_edit.setText("sk-unsaved-K9")
    with patch("openvts_live.ui.widgets.settings_dialog.sniff_and_ping_llm", _ok_ping):
        dlg3._on_test_connection()
        await _wait_ping(dlg3)
    assert "失败" in rv.status_llm.text()
    assert get_llm_probe_state(repo, repo.load_config())[0] == "failed"
    dlg3.reject()

    page._orchestrator = None
    rv.set_orchestrator_active(False)
    win.close()


async def test_fix3_p1_3_paused_toggles_disabled_and_slow_start_race(
    tmp_path: Path,
) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    orch = _ToggleOrch()
    page._orchestrator = orch  # type: ignore[assignment]
    rv = page.running_view
    rv.set_orchestrator_active(True)
    rv.set_mic_active(True)
    rv.set_danmaku_status(True, "bilibili")
    app.processEvents()

    # Pause via the real toggle button.
    rv.pause_ai_btn.click()
    await asyncio.sleep(0.05)
    app.processEvents()
    assert rv.is_ai_paused() is True
    assert rv.is_mic_active() is False
    assert rv.is_danmaku_active() is False
    assert rv.mic_toggle_btn.isEnabled() is False
    assert rv.danmaku_toggle_btn.isEnabled() is False
    assert "暂停" in rv.mic_toggle_btn.toolTip()
    assert "暂停" in rv.danmaku_toggle_btn.toolTip()

    calls_before = list(orch.calls)
    rv.mic_toggle_btn.click()  # disabled: no signal
    rv.danmaku_toggle_btn.click()
    page._on_toggle_mic(True)  # direct guard must refuse while paused
    page._on_toggle_danmaku(True)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert orch.calls == calls_before
    assert rv.is_mic_active() is False
    assert rv.is_danmaku_active() is False

    # Resume restores both and re-enables the toggles.
    rv.pause_ai_btn.click()
    await asyncio.sleep(0.05)
    app.processEvents()
    assert rv.is_ai_paused() is False
    assert rv.is_mic_active() is True
    assert rv.is_danmaku_active() is True
    assert rv.mic_toggle_btn.isEnabled() is True
    assert rv.danmaku_toggle_btn.isEnabled() is True

    # Pause arrives while start_microphone is still awaiting: stop again.
    page._on_toggle_mic(False)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert rv.is_mic_active() is False
    orch.calls.clear()
    orch.start_mic_gate = asyncio.Event()
    page._on_toggle_mic(True)
    await asyncio.sleep(0.01)
    assert "start_mic" in orch.calls
    rv.pause_ai_btn.click()
    await asyncio.sleep(0.01)
    orch.start_mic_gate.set()
    orch.start_mic_gate = None
    await asyncio.sleep(0.08)
    app.processEvents()
    start_idx = orch.calls.index("start_mic")
    assert "stop_mic" in orch.calls[start_idx + 1 :]
    assert rv.is_ai_paused() is True
    assert rv.is_mic_active() is False
    assert rv.is_danmaku_active() is False
    assert page._paused_resume_mic is True
    assert page._paused_resume_danmaku is True
    assert rv.mic_toggle_btn.isEnabled() is False

    # Final resume brings the mic back up.
    rv.pause_ai_btn.click()
    await asyncio.sleep(0.05)
    app.processEvents()
    assert rv.is_mic_active() is True
    assert rv.is_danmaku_active() is True
    assert page._paused_resume_mic is False
    assert page._paused_resume_danmaku is False
    assert rv.mic_toggle_btn.isEnabled() is True
    page._orchestrator = None
    page.close()


def test_fix3_p1_4_timeout_counts_as_failure_and_never_persists_ok(tmp_path: Path) -> None:
    app = _app()
    repo = _configured_repo(tmp_path)
    cfg = repo.load_config()
    record_llm_probe_result(
        repo,
        provider_id=cfg.llm.provider_id,
        protocol=cfg.llm.protocol,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        model=cfg.llm.chat.model,
        ok=True,
    )
    page = HomePresetsPage(repo)

    class _Orch:
        config = cfg

        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": True, "vad_ready": True}

    page._orchestrator = _Orch()  # type: ignore[assignment]
    rv = page.running_view
    event = _danmaku_event()

    for result in (
        SimpleNamespace(
            text="思考超时了一点点，我们继续聊吧！",
            finish_reason="timeout",
            timed_out=True,
            rounds_used=1,
            usage={},
        ),
        SimpleNamespace(text="", finish_reason="timeout", rounds_used=1, usage={}),
        SimpleNamespace(
            text="半截话", finish_reason="stop", timed_out=True, rounds_used=1, usage={}
        ),
    ):
        page._on_orchestrator_turn_result(event, result)
        app.processEvents()
        assert "失败" in rv.status_llm.text()
        assert "超时" in rv.status_llm.text()
        assert "#b91c1c" in rv.status_llm.styleSheet()
        state, reason = get_llm_probe_state(repo, repo.load_config())
        assert state == "failed"
        assert "超时" in reason

    # Non-completion / cancelled turns must neither flip to ok nor overwrite the failed probe.
    for result in (
        SimpleNamespace(text="", finish_reason="cancelled", rounds_used=1, usage={}),
        SimpleNamespace(text="", finish_reason="closed", rounds_used=1, usage={}),
        SimpleNamespace(text="", finish_reason="empty", rounds_used=1, usage={}),
    ):
        page._on_orchestrator_turn_result(event, result)
        app.processEvents()
        assert get_llm_probe_state(repo, repo.load_config())[0] == "failed"
        assert "失败" in rv.status_llm.text()

    # A real completion flips both chip and probe back to ok.
    page._on_orchestrator_turn_result(
        event,
        SimpleNamespace(text="你好呀", finish_reason="stop", rounds_used=1, usage={}),
    )
    app.processEvents()
    assert "正常" in rv.status_llm.text()
    assert get_llm_probe_state(repo, repo.load_config())[0] == "ok"
    page._orchestrator = None
    page.close()


async def test_fix3_p2_1_repause_during_slow_resume_keeps_flags_and_double_click(
    tmp_path: Path,
) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)

    # Scenario A: re-pause during a slow resume keeps _paused_resume_danmaku.
    page = HomePresetsPage(repo)
    orch = _ToggleOrch()
    page._orchestrator = orch  # type: ignore[assignment]
    rv = page.running_view
    rv.set_orchestrator_active(True)
    rv.set_mic_active(True)
    rv.set_danmaku_status(True, "bilibili")
    app.processEvents()

    page._on_pause_ai_toggled(True)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert rv.is_mic_active() is False and rv.is_danmaku_active() is False
    assert page._paused_resume_mic is True and page._paused_resume_danmaku is True

    orch.calls.clear()
    orch.start_mic_gate = asyncio.Event()
    page._on_pause_ai_toggled(False)
    await asyncio.sleep(0.01)
    assert orch.calls == ["start_mic"]  # mic resume in flight; danmaku not started yet
    page._on_pause_ai_toggled(True)  # re-pause while start_microphone awaits
    await asyncio.sleep(0.01)
    orch.start_mic_gate.set()
    orch.start_mic_gate = None
    await asyncio.sleep(0.08)
    app.processEvents()
    assert rv.is_ai_paused() is True
    assert rv.is_mic_active() is False
    assert rv.is_danmaku_active() is False
    assert page._paused_resume_mic is True
    assert page._paused_resume_danmaku is True
    assert "stop_mic" in orch.calls[orch.calls.index("start_mic") + 1 :]

    page._on_pause_ai_toggled(False)
    await asyncio.sleep(0.08)
    app.processEvents()
    assert rv.is_mic_active() is True
    assert rv.is_danmaku_active() is True
    assert page._paused_resume_mic is False
    assert page._paused_resume_danmaku is False
    page._orchestrator = None
    page.close()

    # Scenario B: a host-side pause/resume double-click must not restart active inputs.
    page2 = HomePresetsPage(repo)
    orch2 = _ToggleOrch()
    page2._orchestrator = orch2  # type: ignore[assignment]
    rv2 = page2.running_view
    rv2.set_orchestrator_active(True)
    rv2.set_mic_active(True)
    rv2.set_danmaku_status(True, "bilibili")
    app.processEvents()
    page2._on_pause_ai_toggled(True)
    page2._on_pause_ai_toggled(False)
    await asyncio.sleep(0.05)
    app.processEvents()
    assert orch2.calls == []
    assert rv2.is_mic_active() is True
    assert rv2.is_danmaku_active() is True
    assert rv2.is_ai_paused() is False
    page2._orchestrator = None
    page2.close()


def _open_running_with_capture(
    page: HomePresetsPage,
    repo: AssetRepository,
    orch_cls: type,
) -> tuple[dict[str, object], list[object]]:
    preset = repo.list_presets()[0]
    captured: dict[str, object] = {}
    instances: list[object] = []

    def _factory(**kwargs: object) -> object:
        captured.update(kwargs)
        inst = orch_cls(**kwargs)
        instances.append(inst)
        return inst

    with patch("openvts_live.runtime.orchestrator.LiveSessionOrchestrator", _factory):
        page.open_running(preset)
    return captured, instances


def test_fix3_p2_3_preflight_worker_error_recovers_with_notice(tmp_path: Path) -> None:
    import openvts_live.ui.widgets.preflight_panel as pf_mod

    app = _app()
    repo = _make_repo(tmp_path)
    real_collect = pf_mod.collect_preflight_snapshot
    calls = {"n": 0}

    def _flaky_collect(
        repo_arg: AssetRepository, *, vts_ready: bool, **kwargs: object
    ) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("config unreadable")
        return real_collect(repo_arg, vts_ready=vts_ready, **kwargs)

    with patch.object(pf_mod, "collect_preflight_snapshot", _flaky_collect):
        panel = PreflightCheckPanel(repo, async_check=True)
        assert panel.wait_for_recheck(3000) is True
        app.processEvents()
        assert panel.recheck_btn.isEnabled() is True
        assert panel.recheck_btn.text() == "重新检查"
        assert panel.summary_label.text() == "检查没完成，请稍后再试"
        assert all(v == "warn" for v in panel.statuses().values())
        assert "检查没完成，请稍后再试" in panel._rows["llm"].detail_label.text()

        panel.recheck()  # second attempt succeeds and recovers
        assert panel.wait_for_recheck(3000) is True
        app.processEvents()
        assert "已就绪" in panel.summary_label.text()
        assert panel.statuses()["llm"] == "error"
        assert panel.recheck_btn.isEnabled() is True
        panel.close()

    # Sync path also shows the notice instead of raising.
    with patch.object(pf_mod, "collect_preflight_snapshot", side_effect=RuntimeError("boom")):
        sync_panel = PreflightCheckPanel(repo, async_check=False)
        assert sync_panel.recheck_btn.isEnabled() is True
        assert sync_panel.summary_label.text() == "检查没完成，请稍后再试"
        assert all(v == "warn" for v in sync_panel.statuses().values())
        sync_panel.close()


def test_fix3_p2_4_settings_audio_devices_enumerated_off_ui_thread(tmp_path: Path) -> None:
    import threading
    import time as _time

    app = _app()
    repo = _make_repo(tmp_path)
    gate = threading.Event()
    worker_threads: list[int] = []
    main_ident = threading.get_ident()

    class _Out:
        def __init__(self, name: str, is_virtual_cable: bool = False) -> None:
            self.name = name
            self.is_virtual_cable = is_virtual_cable

    def _outputs() -> list[object]:
        worker_threads.append(threading.get_ident())
        gate.wait(2.0)
        return [_Out("Speakers"), _Out("CABLE Input", is_virtual_cable=True)]

    def _inputs() -> list[dict[str, object]]:
        worker_threads.append(threading.get_ident())
        return [{"name": "USB Mic", "is_default": True}]

    with (
        patch("openvts_live.ui.widgets.settings_dialog.list_output_devices", _outputs),
        patch("openvts_live.ui.widgets.settings_dialog.list_input_devices", _inputs),
    ):
        # Constructor returns immediately with placeholders while enumeration runs.
        dlg = SettingsDialog(repo)
        assert dlg.audio_device_combo.currentText() == "正在查找设备…"
        assert dlg.mic_device_combo.currentText() == "正在查找设备…"
        assert dlg._output_devices is None
        gate.set()
        deadline = _time.monotonic() + 3.0
        while dlg._output_devices is None and _time.monotonic() < deadline:
            app.processEvents()
            _time.sleep(0.02)
        app.processEvents()
        assert dlg._output_devices is not None
        out_texts = [
            dlg.audio_device_combo.itemText(i)
            for i in range(dlg.audio_device_combo.count())
        ]
        assert "跟随系统默认" in out_texts
        assert "CABLE Input（虚拟声卡）" in out_texts
        in_texts = [
            dlg.mic_device_combo.itemText(i) for i in range(dlg.mic_device_combo.count())
        ]
        assert "USB Mic（系统默认）" in in_texts
        assert worker_threads and all(t != main_ident for t in worker_threads)
        assert dlg._audio_worker is None
        dlg.close()


async def test_fix3_p2_6_test_speak_and_verbatim_refuse_without_ready_service(
    tmp_path: Path,
) -> None:
    import asyncio

    app = _app()
    repo = _make_repo(tmp_path)
    _write_voicelab_ready(tmp_path / "tts_runtime")
    rv = RunningViewWidget(repo)
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        rv.refresh_status()
    assert rv._tts_ready is True
    assert rv._tts_service is None

    # Ready files on disk but no speech service -> 试说一句 refuses honestly.
    rv.test_speak_btn.click()
    app.processEvents()
    assert "尚未启动" in rv.hint_label.text()
    assert rv._hint_action_tab == "voice:tts"
    items = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
    assert not any(item.startswith("试说：") for item in items)

    spoken: list[str] = []

    class _TTS:
        def set_speaking_state_callback(self, _cb: object) -> None:
            pass

        def set_voice_state_callback(self, _cb: object) -> None:
            pass

        def set_subtitle_callback(self, _cb: object) -> None:
            pass

        def set_lipsync_callback(self, _cb: object) -> None:
            pass

        async def speak(self, text: str, **_kw: object) -> dict[str, object]:
            spoken.append(text)
            return {}

        async def stop(self, **_kw: object) -> dict[str, object]:
            return {}

    rv.set_tts_service(_TTS())  # type: ignore[arg-type]
    rv.test_speak_btn.click()
    await asyncio.sleep(0.02)
    assert spoken and spoken[0].startswith("嗨，我是")
    assert "试说：" in rv.log_list.item(rv.log_list.count() - 1).text()

    send_emitted: list[str] = []
    rv.send_text_requested.connect(send_emitted.append)
    rv.speak_verbatim_cb.setChecked(True)
    rv.test_input.setText("念出这一句")
    rv.send_test_btn.click()
    await asyncio.sleep(0.02)
    assert send_emitted == []
    assert spoken[-1] == "念出这一句"
    assert "直接念出：念出这一句" in rv.log_list.item(rv.log_list.count() - 1).text()
    rv.close()

    # Attached service but engine files missing -> both refuse with 尚未安装.
    repo2 = _make_repo(tmp_path / "no_engine")
    rv2 = RunningViewWidget(repo2)
    rv2.set_tts_service(_TTS())  # type: ignore[arg-type]
    assert rv2._tts_ready is False
    rv2.test_speak_btn.click()
    rv2.speak_verbatim_cb.setChecked(True)
    rv2.test_input.setText("不该念出")
    rv2.send_test_btn.click()
    app.processEvents()
    assert "尚未安装" in rv2.hint_label.text()
    log_texts = [rv2.log_list.item(i).text() for i in range(rv2.log_list.count())]
    assert not any("不该念出" in item for item in log_texts)
    rv2.close()


async def test_fix3_p2_7_vts_bootstrap_reuses_client_without_double_auth(
    tmp_path: Path,
) -> None:
    import asyncio

    from openvts_live.ui.window import connect_vts_client_once

    _app()
    repo = _make_repo(tmp_path)
    gate = asyncio.Event()
    created: list[object] = []

    class _FakeClient:
        def __init__(self, config: object = None) -> None:
            self.config = config
            self.is_connected = False
            self.is_authenticated = False
            self.is_connecting = False
            self.connect_calls = 0
            self.closed = False
            created.append(self)

        async def connect(self, **_kw: object) -> None:
            self.connect_calls += 1
            self.is_connecting = True
            try:
                await gate.wait()
                self.is_connected = True
                self.is_authenticated = True
            finally:
                self.is_connecting = False

        async def close(self) -> None:
            self.closed = True
            self.is_connected = False
            self.is_authenticated = False

    class _Ctrl:
        tracking_profile = "ios"

        def __init__(self) -> None:
            self.client: _FakeClient | None = None

        @property
        def is_vts_ready(self) -> bool:
            c = self.client
            return bool(c is not None and c.is_connected and c.is_authenticated)

        def set_lipsync_level_sync(self, _level: float) -> None:
            pass

        async def set_lipsync_level(self, _level: float) -> None:
            pass

        def get_current_frame(self) -> None:
            return None

    ctrl = _Ctrl()
    win = OpenVTSMainWindow(repo=repo, vts_controller=ctrl)  # type: ignore[arg-type]
    with patch("openvts_live.vts.client.VTSClient", _FakeClient):
        reconnect_task = asyncio.create_task(win.reconnect_vts_async())
        await asyncio.sleep(0.01)
        assert len(created) == 1
        client = created[0]
        assert ctrl.client is client
        assert client.is_connecting is True  # type: ignore[attr-defined]
        # A late bootstrap must reuse the client a manual reconnect already started.
        status = await connect_vts_client_once(ctrl)
        assert status == "connecting"
        assert ctrl.client is client
        assert client.connect_calls == 1  # type: ignore[attr-defined]
        gate.set()
        assert await reconnect_task == "connected"
        assert client.connect_calls == 1  # type: ignore[attr-defined]
        assert ctrl.client is client

    # No client at all: helper reports failed and never creates/orphans one.
    ctrl_empty = _Ctrl()
    assert await connect_vts_client_once(ctrl_empty) == "failed"
    assert len(created) == 1
    win.close()


async def test_fix3_p2_8_badge_unconfigured_llm_and_guide_quotes(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.preflight_panel import load_ui_prefs

    app = _app()
    repo = _make_repo(tmp_path)
    page = HomePresetsPage(repo)
    badges = [badge for card in page.gallery.cards() for badge in card.badges]
    assert "每约 3 万字整理" in badges
    assert not any("32K" in badge for badge in badges)

    # Unconfigured endpoint: failed turn + status callback show 未配置, no failed probe.
    class _UnconfiguredOrch:
        def __init__(self, **kwargs: object) -> None:
            self.config = kwargs["config"]

        def is_llm_configured(self) -> bool:
            return False

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": True, "vad_ready": True}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

        async def close(self) -> None:
            pass

    captured, _instances = _open_running_with_capture(page, repo, _UnconfiguredOrch)
    rv = page.running_view
    rv.set_llm_status("failed", "stale failure")
    app.processEvents()
    page._on_orchestrator_turn_result(
        _danmaku_event(),
        SimpleNamespace(
            text="", error="HTTP 401", finish_reason="error", rounds_used=1, usage={}
        ),
    )
    app.processEvents()
    assert "未配置" in rv.status_llm.text()
    assert rv._llm_runtime_override is None
    assert get_llm_probe_state(repo, repo.load_config())[0] == "unconfigured"
    assert not load_ui_prefs(repo).get("llm_probes")

    status_cb = captured["on_status_change"]
    assert callable(status_cb)
    status_cb("大模型调用失败：HTTP 401 密钥无效")
    app.processEvents()
    assert "未配置" in rv.status_llm.text()
    assert "还没填写大模型地址或 API Key" in rv.hint_label.text()
    assert "大模型调用失败" not in rv.hint_label.text()
    assert rv._hint_action_tab == "llm"
    assert not load_ui_prefs(repo).get("llm_probes")
    page.stop_preset()
    app.processEvents()
    page.close()

    # VTS_AUTH_GUIDE uses Chinese corner quotes, not ASCII double quotes.
    assert '"' not in VTS_AUTH_GUIDE
    assert "「插件 API」" in VTS_AUTH_GUIDE
    assert "「允许」" in VTS_AUTH_GUIDE


async def test_fix3_p2_9_guard_status_failure_sets_chip_and_probe(tmp_path: Path) -> None:
    app = _app()
    repo = _configured_repo(tmp_path)
    page = HomePresetsPage(repo)

    class _Orch:
        def __init__(self, **kwargs: object) -> None:
            self.config = kwargs["config"]

        def is_llm_configured(self) -> bool:
            return True

        def get_stt_status(self) -> dict[str, object]:
            return {"asr_ready": True, "vad_ready": True}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

        async def close(self) -> None:
            pass

    captured, _instances = _open_running_with_capture(page, repo, _Orch)
    status_cb = captured["on_status_change"]
    assert callable(status_cb)
    status_cb("大模型调用失败：HTTP 401 密钥无效")
    app.processEvents()
    rv = page.running_view
    assert "失败" in rv.status_llm.text()
    assert "401" in rv.status_llm.text()
    assert "#b91c1c" in rv.status_llm.styleSheet()
    assert rv.hint_label.text() == "大模型调用失败：HTTP 401 密钥无效"
    assert rv._hint_action_tab == "llm"
    state, reason = get_llm_probe_state(repo, repo.load_config())
    assert state == "failed"
    assert "401" in reason
    panel = PreflightCheckPanel(repo, async_check=False)
    assert panel.statuses()["llm"] == "error"
    panel.close()
    page.stop_preset()
    app.processEvents()
    page.close()


def test_fix3_p2_9_persist_probe_signature_mismatch_skipped(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.preflight_panel import (
        config_llm_signature,
        load_ui_prefs,
    )

    _app()
    repo = _configured_repo(tmp_path, api_key="sk-K1-saved")
    cfg_saved = repo.load_config()
    record_llm_probe_result(
        repo,
        provider_id=cfg_saved.llm.provider_id,
        protocol=cfg_saved.llm.protocol,
        base_url=cfg_saved.llm.base_url,
        api_key=cfg_saved.llm.api_key,
        model=cfg_saved.llm.chat.model,
        ok=True,
    )
    cfg_other = cfg_saved.model_copy(deep=True)
    cfg_other.llm.api_key = "sk-K2-other"
    page = HomePresetsPage(repo)

    # Orchestrator running a different config than the saved one -> skip persistence.
    page._persist_live_llm_probe(SimpleNamespace(config=cfg_other), ok=False, message="401")
    assert get_llm_probe_state(repo, cfg_saved)[0] == "ok"
    other_sig = config_llm_signature(cfg_other)
    assert other_sig not in load_ui_prefs(repo).get("llm_probes", {})

    # Matching config -> persists.
    page._persist_live_llm_probe(SimpleNamespace(config=cfg_saved), ok=False, message="HTTP 401")
    state, reason = get_llm_probe_state(repo, cfg_saved)
    assert state == "failed"
    assert "401" in reason

    # Unconfigured config never persists a failed probe.
    repo3 = _make_repo(tmp_path / "unconfigured")
    cfg_empty = repo3.load_config()
    page3 = HomePresetsPage(repo3)
    page3._persist_live_llm_probe(SimpleNamespace(config=cfg_empty), ok=False, message="401")
    assert not load_ui_prefs(repo3).get("llm_probes")
    page.close()
    page3.close()


def test_fix3_p2_9_legacy_llm_probe_migrated_to_signature_map(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.preflight_panel import (
        config_llm_signature,
        load_ui_prefs,
    )

    _app()
    repo = _make_repo(tmp_path)
    cfg_a = repo.load_config().model_copy(deep=True)
    cfg_a.llm.provider_id = "deepseek"
    cfg_a.llm.base_url = "https://api.deepseek.com/v1"
    cfg_a.llm.api_key = "sk-legacy-A"
    cfg_a.llm.chat.model = "deepseek-chat"
    sig_a = config_llm_signature(cfg_a)
    legacy_prefs = {
        "preflight_dismissed": True,
        "llm_probe": {
            "signature": sig_a,
            "ok": True,
            "reason": "",
            "checked_at": "2026-01-01T00:00:00+00:00",
        },
    }
    (tmp_path / "runtime").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runtime" / "ui_prefs.json").write_text(
        json.dumps(legacy_prefs), encoding="utf-8"
    )
    # Legacy single-slot entry is still readable before migration.
    assert get_llm_probe_state(repo, cfg_a) == ("ok", "")

    cfg_b = cfg_a.model_copy(deep=True)
    cfg_b.llm.api_key = "sk-new-B"
    record_llm_probe_result(
        repo,
        provider_id=cfg_b.llm.provider_id,
        protocol=cfg_b.llm.protocol,
        base_url=cfg_b.llm.base_url,
        api_key=cfg_b.llm.api_key,
        model=cfg_b.llm.chat.model,
        ok=False,
        message="测试失败：401 密钥无效",
    )
    prefs = load_ui_prefs(repo)
    assert "llm_probe" not in prefs
    assert prefs["preflight_dismissed"] is True
    probes = prefs["llm_probes"]
    assert probes[sig_a]["ok"] is True
    sig_b = config_llm_signature(cfg_b)
    assert probes[sig_b]["ok"] is False
    assert get_llm_probe_state(repo, cfg_a) == ("ok", "")
    state_b, reason_b = get_llm_probe_state(repo, cfg_b)
    assert state_b == "failed"
    assert "密钥无效" in reason_b


# ---------------------------------------------------------------------------
# Fix Round 4 (review 3-ui P2-A / P2-B / P2-C): polish regressions
# ---------------------------------------------------------------------------


def test_fix4_audio_devices_close_does_not_block_ui(tmp_path: Path) -> None:
    import threading
    import time as _time

    import openvts_live.ui.widgets.settings_dialog as sd_mod

    app = _app()
    repo = _make_repo(tmp_path)
    gate = threading.Event()
    started = threading.Event()

    def _slow_outputs() -> list[object]:
        started.set()
        gate.wait(3.0)
        return []

    def _slow_inputs() -> list[dict[str, object]]:
        gate.wait(3.0)
        return []

    with (
        patch.object(sd_mod, "list_output_devices", _slow_outputs),
        patch.object(sd_mod, "list_input_devices", _slow_inputs),
    ):
        dlg = SettingsDialog(repo)
        assert started.wait(1.5)
        worker = dlg._audio_worker
        assert worker is not None

        t0 = _time.monotonic()
        dlg.close()
        elapsed = _time.monotonic() - t0

        # Closing must not wait 500 ms on the stuck enumeration worker.
        assert elapsed < 0.4
        assert dlg._audio_worker is None
        assert any(w is worker for w in sd_mod._ACTIVE_AUDIO_WORKERS)

        gate.set()
        sd_mod.drain_active_settings_workers(wait_ms=2000)
        app.processEvents()
        assert not any(w is worker for w in sd_mod._ACTIVE_AUDIO_WORKERS)


async def test_fix4_failed_danmaku_resume_clears_flag_and_shows_hint(
    tmp_path: Path,
) -> None:
    import asyncio

    app = _app()
    cases = (
        ("no_platform", "还没有开启任何弹幕平台", "去开启弹幕"),
        ("error", "弹幕连接失败：网络不通", "去检查弹幕设置"),
    )

    class _FailingDanmakuOrch:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls: list[str] = []

        async def stop_microphone(self) -> None:
            self.calls.append("stop_mic")

        async def start_microphone(self) -> bool:
            self.calls.append("start_mic")
            return True

        async def stop_danmaku(self) -> None:
            self.calls.append("stop_dm")

        async def start_danmaku(self) -> dict[str, object]:
            self.calls.append("start_dm")
            if self.mode == "error":
                raise RuntimeError("网络不通")
            return {"active": False, "errors": {}, "adapters": []}

        def cancel_current_turn(self) -> None:
            pass

        def detach_callbacks(self) -> None:
            pass

    for idx, (mode, expected_hint, expected_action) in enumerate(cases):
        repo = _make_repo(tmp_path / f"case_{idx}")
        page = HomePresetsPage(repo)
        orch = _FailingDanmakuOrch(mode)
        page._orchestrator = orch  # type: ignore[assignment]
        rv = page.running_view
        rv.set_orchestrator_active(True)
        rv.set_mic_active(True)
        rv.set_danmaku_status(True, "bilibili")
        app.processEvents()

        page._on_pause_ai_toggled(True)
        await asyncio.sleep(0.05)
        app.processEvents()
        assert rv.is_mic_active() is False and rv.is_danmaku_active() is False
        assert page._paused_resume_mic is True and page._paused_resume_danmaku is True

        page._on_pause_ai_toggled(False)
        await asyncio.sleep(0.08)
        app.processEvents()
        # Mic resumed; danmaku resume failed terminally -> flag cleared, plain hint shown.
        assert rv.is_ai_paused() is False
        assert rv.is_mic_active() is True
        assert rv.is_danmaku_active() is False
        assert page._paused_resume_mic is False
        assert page._paused_resume_danmaku is False
        assert expected_hint in rv.hint_label.text()
        assert rv.hint_action_btn.isHidden() is False
        assert rv.hint_action_btn.text() == expected_action
        assert rv._hint_action_tab == "voice:danmaku"

        # A later unrelated pause->resume must not silently retry danmaku.
        page._on_pause_ai_toggled(True)
        await asyncio.sleep(0.05)
        app.processEvents()
        page._on_pause_ai_toggled(False)
        await asyncio.sleep(0.08)
        app.processEvents()
        assert orch.calls.count("start_dm") == 1
        assert page._paused_resume_danmaku is False
        assert rv.is_mic_active() is True
        page._orchestrator = None
        page.close()


def test_fix4_short_term_label_plain_wording(tmp_path: Path) -> None:
    from openvts_live.ui.widgets.running_view import format_short_term_pending

    _app()
    repo = _make_repo(tmp_path)
    assert format_short_term_pending(0, 32) == "待整理缓存：约 0.0 / 3 万字"
    assert format_short_term_pending(4096, 16) == "待整理缓存：约 0.5 / 2 万字"

    rv = RunningViewWidget(repo)
    assert rv.short_term_count_label.text() == "待整理缓存：约 0.0 / 3 万字"
    assert "K" not in rv.short_term_count_label.text()
    assert "万字" in rv.short_term_count_label.toolTip()

    vault = repo.create_long_term_vault("plain_vault")
    persona = RolePersona(id="rp_plain", name="自然语言")
    repo.save_persona(persona)
    preset = CharacterPreset(
        id="ps_plain",
        name="自然语言预设",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id=vault.id,
        short_term_max_kb=32,
    )
    repo.save_preset(preset)
    rv.load_preset(preset)
    rv.set_short_term_count_provider(lambda: 32768)
    rv.refresh_status()
    assert rv.short_term_count_label.text() == "待整理缓存：约 3.0 / 3 万字"
    assert "3 万字" in rv.short_term_count_label.toolTip()
    rv.advanced_toggle_btn.click()
    assert rv.advanced_panel.isHidden() is False
    assert "K" not in rv.short_term_count_label.text()
    rv.close()
