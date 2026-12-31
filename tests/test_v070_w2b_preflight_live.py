"""Offline Qt tests for Wave 2A-2 (P2-1, P2-3, P2-9): Preflight, VoicePack, Mirror, Live View."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from openvts_live.llm.sniffer import PingResult
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.widgets.avatar_mirror import (
    PREVIEW_OFFLINE_BADGE_TEXT,
    AvatarMirrorWidget,
)
from openvts_live.ui.widgets.preflight_panel import (
    PreflightCheckPanel,
    PreflightDialog,
    drain_active_preflight_workers,
    format_probe_age,
    get_llm_probe_info,
    load_ui_prefs,
    record_llm_probe_result,
    save_ui_prefs,
)
from openvts_live.ui.widgets.running_view import RunningViewWidget
from openvts_live.ui.widgets.voice_pack_panel import (
    MISSING_BADGE_STYLE,
    READY_BADGE_STYLE,
    VoicePackPanel,
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_repo(tmp_path: Path) -> AssetRepository:
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    install_valid_private_python(tmp_path)
    repo = AssetRepository(base_dir=tmp_path / "data")
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(tmp_path / "tts_runtime")
    cfg.audio.stt_models_dir = str(tmp_path / "stt_models")
    repo.save_config(cfg)
    return repo


def _install_ready_torch(install_root: Path) -> None:
    try:
        from tests._voice_private_python import install_fake_gpu_torch_for_host
    except ImportError:
        from _voice_private_python import install_fake_gpu_torch_for_host

    install_fake_gpu_torch_for_host(install_root)


def _write_stt_ready(stt_dir: Path) -> None:
    stt_dir.mkdir(parents=True, exist_ok=True)
    (stt_dir / "model.int8.onnx").write_bytes(b"m")
    (stt_dir / "tokens.txt").write_text("t", encoding="utf-8")
    (stt_dir / "silero_vad.onnx").write_bytes(b"v")


def _write_tts_ready(tts_dir: Path) -> None:
    tts_dir.mkdir(parents=True, exist_ok=True)
    (tts_dir / ".voicelab_ready.json").write_text(json.dumps({"ready": True}), encoding="utf-8")
    conv = tts_dir / "checkpoints" / "converter"
    conv.mkdir(parents=True, exist_ok=True)
    (conv / "config.json").write_bytes(b"{}")
    (conv / "checkpoint.pth").write_bytes(b"CKPT")
    ses = tts_dir / "checkpoints" / "base_speakers" / "ses"
    ses.mkdir(parents=True, exist_ok=True)
    (ses / "zh.pth").write_bytes(b"SPK")


def _configure_llm(repo: AssetRepository, *, api_key: str = "sk-test-valid") -> None:
    cfg = repo.load_config()
    cfg.llm.provider_id = "deepseek"
    cfg.llm.base_url = "https://api.deepseek.com/v1"
    cfg.llm.api_key = api_key
    cfg.llm.chat.model = "deepseek-flash"
    repo.save_config(cfg)


# ---------------------------------------------------------------------------
# 1. VoicePackPanel (P2-1 + P2-9)
# ---------------------------------------------------------------------------


def test_voice_pack_panel_direct_install_and_fallback(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    _write_stt_ready(tmp_path / "stt_models")

    # Direct install mode emits install_tts_requested when connected, with plain-Chinese tooltip.
    panel = VoicePackPanel(repo, direct_install=True)
    direct_calls: list[bool] = []
    settings_calls: list[bool] = []
    panel.install_tts_requested.connect(lambda: direct_calls.append(True))
    panel.open_settings_requested.connect(lambda: settings_calls.append(True))

    assert panel.action_btn.text() == "安装说话声音"
    assert "说话声音" in panel.action_btn.toolTip()
    assert "设置" not in panel.action_btn.toolTip()

    panel.action_btn.click()
    assert direct_calls == [True]
    assert settings_calls == []
    panel.close()

    # Fallback when route_to_settings=True or no receivers connected.
    panel_route = VoicePackPanel(repo, route_to_settings=True)
    route_direct: list[bool] = []
    route_settings: list[str] = []
    panel_route.install_tts_requested.connect(lambda: route_direct.append(True))
    panel_route.open_settings_focus_requested.connect(route_settings.append)
    panel_route.action_btn.click()
    assert route_direct == []
    assert route_settings == ["tts"]
    panel_route.close()


def test_voice_pack_panel_tier_aware_readiness_and_wording(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    _write_tts_ready(tmp_path / "tts_runtime")
    _write_stt_ready(tmp_path / "stt_models")

    # Even though base engine is ready on disk, active tier checker reports xhigh missing.
    panel = VoicePackPanel(
        repo,
        show_badges=True,
        tier_ready_checker=lambda: (False, "超高档未安装"),
    )
    assert panel.voice_badge.text() == "说话声音：超高档未安装"
    assert panel.voice_badge.styleSheet() == MISSING_BADGE_STYLE
    assert "听音识别" in panel.hearing_badge.text()
    assert panel.hearing_badge.styleSheet() == READY_BADGE_STYLE
    assert panel.readiness()["tts_ready"] is False

    # Updating tier readiness programmatically flips badge to ready.
    panel.set_tier_readiness("xhigh", True, "超高档已就绪")
    assert panel.voice_badge.text() == "说话声音：超高档已就绪"
    assert panel.voice_badge.styleSheet() == READY_BADGE_STYLE
    assert panel.readiness()["tts_ready"] is True
    panel.close()


# ---------------------------------------------------------------------------
# 2. PreflightCheckPanel & PreflightDialog (P2-1 + P2-3 + P2-9)
# ---------------------------------------------------------------------------


def test_preflight_direct_install_and_combined_voice_banner(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    _install_ready_torch(tmp_path)

    panel = PreflightCheckPanel(repo, async_check=False)
    tts_clicks: list[bool] = []
    stt_clicks: list[bool] = []
    all_clicks: list[bool] = []
    settings_tabs: list[str] = []

    panel.install_tts_requested.connect(lambda: tts_clicks.append(True))
    panel.install_stt_requested.connect(lambda: stt_clicks.append(True))
    panel.install_all_voice_requested.connect(lambda: all_clicks.append(True))
    panel.open_settings_requested.connect(settings_tabs.append)

    # Both TTS and STT missing -> combined banner visible.
    assert panel.install_all_voice_banner.isHidden() is False
    assert panel.install_all_voice_btn.text() == "一键安装声音组件"

    panel.install_all_voice_btn.click()
    panel._rows["tts"].action_btn.click()
    panel._rows["stt"].action_btn.click()
    assert all_clicks == [True]
    assert tts_clicks == [True]
    assert stt_clicks == [True]
    assert settings_tabs == []

    # Once TTS is ready (only STT missing), combined banner hides.
    _write_tts_ready(tmp_path / "tts_runtime")
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        panel.recheck(sync=True)
        assert panel.install_all_voice_banner.isHidden() is True

        # Once both are ready, combined banner stays hidden.
        _write_stt_ready(tmp_path / "stt_models")
        panel.recheck(sync=True)
        assert panel.install_all_voice_banner.isHidden() is True
    panel.close()


def test_preflight_inline_llm_test_checked_at_and_quick_config(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)

    # Unconfigured -> quick-config bar visible, inline test button hidden.
    submitted: list[tuple[str, str]] = []
    ping_calls: list[str] = []

    def _ok_ping(**kwargs: object) -> PingResult:
        ping_calls.append(str(kwargs.get("api_key", "")))
        return PingResult(ok=True, normalized_url="https://api.deepseek.com/v1", message="连接成功")

    panel = PreflightCheckPanel(repo, async_check=False, ping_handler=_ok_ping)
    panel.llm_quick_config_submitted.connect(lambda pid, key: submitted.append((pid, key)))

    assert panel.llm_quick_config_bar.isHidden() is False
    assert panel.llm_test_btn.isHidden() is True

    # Submit quick config -> persists, hides bar, emits signal, and runs async probe.
    panel.llm_quick_api_key_edit.setText("sk-quick-123")
    panel.llm_quick_save_btn.click()
    assert panel.wait_for_llm_probe(3000) is True

    assert len(submitted) == 1
    assert submitted[0][1] == "sk-quick-123"
    assert ping_calls == ["sk-quick-123"]
    assert panel.llm_quick_config_bar.isHidden() is True
    assert panel.llm_test_btn.isHidden() is False
    assert panel.statuses()["llm"] == "ok"
    assert "刚刚测试" in panel._rows["llm"].detail_label.text()

    # Backdate checked_at by 7 minutes -> displays （7 分钟前测试）.
    prefs = load_ui_prefs(repo)
    probes = prefs.get("llm_probes", {})
    seven_mins_ago = (datetime.now(UTC) - timedelta(minutes=7, seconds=10)).isoformat(
        timespec="seconds"
    )
    for entry in probes.values():
        entry["checked_at"] = seven_mins_ago
    save_ui_prefs(repo, prefs)

    panel.recheck(sync=True)
    assert "7 分钟前测试" in panel._rows["llm"].detail_label.text()

    # Clicking inline 「测试连接」 re-probes asynchronously and refreshes age to 刚刚测试.
    panel.llm_test_btn.click()
    assert panel.wait_for_llm_probe(3000) is True
    assert len(ping_calls) == 2
    assert "刚刚测试" in panel._rows["llm"].detail_label.text()
    state, _reason, checked_at = get_llm_probe_info(repo, repo.load_config())
    assert state == "ok"
    assert format_probe_age(checked_at) == "（刚刚测试）"

    panel.close()
    drain_active_preflight_workers(wait_ms=1500)


def test_preflight_llm_ping_worker_daemon_cancel_no_qthread_abort(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio
    import time

    from PySide6.QtCore import QThread

    from openvts_live.ui.widgets import preflight_panel as pp

    _app()
    repo = _make_repo(tmp_path)
    _configure_llm(repo)

    started = time.monotonic()
    cancelled_seen: list[bool] = []
    emitted: list[tuple[bool, str]] = []

    async def _slow_sniff(**_kwargs: object) -> PingResult:
        try:
            await asyncio.sleep(4.0)
        except asyncio.CancelledError:
            cancelled_seen.append(True)
            raise
        return PingResult(ok=True, normalized_url="https://api.deepseek.com/v1", message="ok")

    monkeypatch.setattr(pp, "sniff_and_ping_llm", _slow_sniff)

    panel = PreflightCheckPanel(repo, async_check=False)
    panel.llm_probe_finished.connect(lambda ok, msg: emitted.append((ok, msg)))
    panel.llm_test_btn.click()
    worker = panel._llm_ping_worker
    assert worker is not None
    assert not isinstance(worker, QThread)
    time.sleep(0.08)

    panel.close()
    remaining = drain_active_preflight_workers(wait_ms=1000)
    elapsed = time.monotonic() - started
    assert remaining == 0
    assert cancelled_seen == [True]
    assert emitted == []
    assert elapsed < 2.0

    # Sync blocking stub ping handler still drains cleanly because worker is a daemon thread.
    def _blocking_ping(**_kwargs: object) -> PingResult:
        time.sleep(0.6)
        return PingResult(ok=True, normalized_url="https://api.deepseek.com/v1", message="late")

    panel2 = PreflightCheckPanel(repo, async_check=False, ping_handler=_blocking_ping)
    panel2.llm_test_btn.click()
    time.sleep(0.05)
    panel2.close()
    assert drain_active_preflight_workers(wait_ms=100) == 0


def test_preflight_dialog_buttons_and_all_required_ready(tmp_path: Path) -> None:
    _app()
    repo = _make_repo(tmp_path)
    _install_ready_torch(tmp_path)
    _configure_llm(repo)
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
    _write_tts_ready(tmp_path / "tts_runtime")
    _write_stt_ready(tmp_path / "stt_models")

    fake_vts = SimpleNamespace(is_vts_ready=True)
    with (
        patch(
            "openvts_live.ui.widgets.preflight_panel.list_input_devices",
            return_value=[{"name": "USB Mic"}],
        ),
        patch(
            "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
            return_value={"ready": True, "weights_ready": True, "code_ready": True},
        ),
        patch(
            "openvts_live.ui.widgets.preflight_panel.detect_virtual_cable_devices",
            return_value=[],
        ),
    ):
        dlg = PreflightDialog(repo, vts_controller=fake_vts, async_check=False)

    # All required rows ready even without optional virtual_cable -> all_required_ready() is True.
    assert dlg.panel.statuses()["virtual_cable"] == "warn"
    assert dlg.panel.all_required_ready() is True
    assert dlg.all_required_ready() is True

    # Button labels and backward-compatible alias.
    assert dlg.start_live_btn.text() == "开始直播"
    assert dlg.start_btn is dlg.start_live_btn
    assert dlg.later_btn.text() == "稍后再说"

    started: list[bool] = []
    dlg.start_live_requested.connect(lambda: started.append(True))
    dlg.later_btn.click()
    assert started == []

    dlg.start_live_btn.click()
    assert started == [True]
    dlg.close()

    # If a required row (e.g. VTS) is not ready, all_required_ready() is False.
    fake_vts_off = SimpleNamespace(is_vts_ready=False)
    with patch(
        "openvts_live.ui.widgets.preflight_panel.list_input_devices",
        return_value=[{"name": "USB Mic"}],
    ):
        panel_off = PreflightCheckPanel(repo, vts_controller=fake_vts_off, async_check=False)
    assert panel_off.all_required_ready() is False
    panel_off.close()


# ---------------------------------------------------------------------------
# 3. AvatarMirrorWidget (P2-9)
# ---------------------------------------------------------------------------


def test_avatar_mirror_offline_preview_overlay_toggle() -> None:
    _app()
    mirror = AvatarMirrorWidget(idle_demo=False)
    mirror.resize(280, 300)

    assert mirror.is_vts_connected() is False
    assert PREVIEW_OFFLINE_BADGE_TEXT == "仅预览 · 未连接 VTube Studio"

    # Render both disconnected and connected frames into QImage to confirm pixel difference.
    img_disconnected = QImage(mirror.size(), QImage.Format.Format_ARGB32)
    mirror.render(img_disconnected)

    mirror.set_vts_connected(True)
    assert mirror.is_vts_connected() is True
    img_connected = QImage(mirror.size(), QImage.Format.Format_ARGB32)
    mirror.render(img_connected)

    assert img_disconnected != img_connected
    mirror.close()


# ---------------------------------------------------------------------------
# 4. RunningViewWidget (P2-1 + P2-9)
# ---------------------------------------------------------------------------


def test_running_view_p2_1_and_p2_9_improvements(tmp_path: Path) -> None:
    app = _app()
    repo = _make_repo(tmp_path)
    persona = RolePersona(id="p_w2b", name="小星")
    repo.save_persona(persona)
    vault = repo.create_long_term_vault("v_w2b")
    preset = CharacterPreset(
        id="ps_w2b",
        name="小星直播",
        persona_id=persona.id,
        voice_pack_id="builtin_female_default",
        long_term_vault_id=vault.id,
    )
    repo.save_preset(preset)

    rv = RunningViewWidget(repo)
    rv.load_preset(preset)

    # Badge compatibility (tests/test_ui_ux_liveness.py:230).
    assert rv.tts_tier_badge.text() == "声音：标准 · 中文"

    # 试说一句 is directly reachable without expanding 高级 panel.
    assert rv.advanced_panel.isHidden() is True
    assert rv.test_speak_btn.parentWidget() is not rv.advanced_panel
    assert rv.test_speak_btn.isHidden() is False

    # Direct install from live screen when TTS is missing.
    install_voice_calls: list[bool] = []
    settings_tabs: list[str] = []
    rv.install_voice_requested.connect(lambda: install_voice_calls.append(True))
    rv.open_settings_requested.connect(settings_tabs.append)
    rv.status_voice.clicked.emit()
    assert install_voice_calls == [True]
    assert settings_tabs == []

    # Offline send shows friendly hint with 「去填大模型配置」 instead of fake 「收到：」 reply.
    rv.test_input.setText("晚上好")
    rv.send_test_btn.click()
    app.processEvents()
    log_items = [rv.log_list.item(i).text() for i in range(rv.log_list.count())]
    assert not any("收到：晚上好" in item for item in log_items)
    assert "还没配置大模型" in rv.hint_label.text()
    assert rv.hint_action_btn.text() == "去填大模型配置"
    assert rv._hint_action_tab == "llm"
    assert repo.load_short_term_buffer(preset.id) == []

    # Speech style persistence hooks: programmatic set does not emit; user click emits.
    style_events: list[str] = []
    rv.speech_style_changed.connect(style_events.append)
    rv.set_speech_style("tongue_out")
    assert rv.speech_style() == "tongue_out"
    assert style_events == []
    rv._style_buttons["cheek_puff"].click()
    assert rv.speech_style() == "cheek_puff"
    assert style_events == ["cheek_puff"]

    # 「直接念出」 tooltip + auto-uncheck after sending verbatim message.
    assert "自动取消勾选" in rv.speak_verbatim_cb.toolTip()
    _write_tts_ready(tmp_path / "tts_runtime")
    with patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        rv.refresh_status()
    fake_tts = SimpleNamespace(
        set_speaking_state_callback=lambda _cb: None,
        set_voice_state_callback=lambda _cb: None,
        set_subtitle_callback=lambda _cb: None,
        set_lipsync_callback=lambda _cb: None,
        speak=lambda *_a, **_kw: None,
        stop=lambda **_kw: None,
    )
    rv.set_tts_service(fake_tts)  # type: ignore[arg-type]
    # When scheduling fails (no running event loop), checkbox MUST stay checked.
    rv.speak_verbatim_cb.setChecked(True)
    rv.test_input.setText("欢迎光临")
    rv.send_test_btn.click()
    app.processEvents()
    assert rv.speak_verbatim_cb.isChecked() is True
    assert "直接念出：欢迎光临" not in [
        rv.log_list.item(i).text() for i in range(rv.log_list.count())
    ]

    # When scheduling succeeds, checkbox auto-unchecks and logs the verbatim message.
    scheduled_factories: list[object] = []
    rv._schedule_vts = lambda fn: (scheduled_factories.append(fn), True)[1]  # type: ignore[method-assign]
    rv.test_input.setText("欢迎光临")
    rv.send_test_btn.click()
    app.processEvents()
    assert len(scheduled_factories) == 1
    assert rv.speak_verbatim_cb.isChecked() is False
    assert rv.log_list.item(rv.log_list.count() - 1).text() == "直接念出：欢迎光临"

    # VTS connected + no model loaded aligns wording & syncs AvatarMirrorWidget.
    rv.set_vts_connected(True)
    assert rv.avatar_mirror.is_vts_connected() is True
    assert "VTS 已连接 · 未加载模型" in rv.status_vts.text()
    assert rv.model_adapter_badge.text() == "模型：未加载"

    rv.set_active_model_status("Akari", matched=True, enabled_count=5)
    assert "VTS 已连接" in rv.status_vts.text()
    assert "未加载模型" not in rv.status_vts.text()

    rv.set_vts_connected(False)
    assert rv.avatar_mirror.is_vts_connected() is False

    # LLM checked_at minutes-ago formatting in tooltip.
    five_mins_ago = (datetime.now(UTC) - timedelta(minutes=5, seconds=5)).isoformat(
        timespec="seconds"
    )
    rv.set_llm_status("ok", "", checked_at=five_mins_ago)
    app.processEvents()
    assert "5 分钟前测试" in rv.status_llm.toolTip()

    rv.set_llm_status("ok", "", checked_at=datetime.now(UTC).isoformat(timespec="seconds"))
    app.processEvents()
    assert "刚刚测试" in rv.status_llm.toolTip()

    rv.close()
