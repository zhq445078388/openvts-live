"""Minimal running mode view with avatar mirror, subtitle, logs, and collapsed advanced panel."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.models.assets import CharacterPreset
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.capabilities import get_tts_capabilities
from openvts_live.tts.speech_style import SPEECH_STYLES, SpeechStyle, normalize_speech_style
from openvts_live.ui.theme import (
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    TITLE_TEXT_STYLE,
    make_card,
)
from openvts_live.ui.widgets.avatar_mirror import AvatarMirrorWidget
from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

if TYPE_CHECKING:
    from openvts_live.tts.service import TTSService
    from openvts_live.vts.mixer import VTSController


class _StatusLight(QLabel):
    """Compact colored status indicator chip."""

    def __init__(self, label: str, online: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self.set_online(online)

    def set_online(self, online: bool) -> None:
        dot = "●"
        color = "#059669" if online else "#9ca3af"
        bg = "#ecfdf5" if online else "#f3f4f6"
        self.setText(f"{dot} {self._label}")
        self.setStyleSheet(
            f"background-color: {bg}; color: {color}; font-size: 12px; "
            "font-weight: 600; padding: 4px 10px; border-radius: 10px;"
        )

    def set_status(self, label: str, online: bool) -> None:
        self._label = label
        self.set_online(online)


class RunningViewWidget(QWidget):
    """Clean distraction-free live runtime view for an active ``CharacterPreset``."""

    back_requested = Signal()
    consolidate_requested = Signal(str)
    send_text_requested = Signal(str)
    toggle_mic_requested = Signal(bool)
    toggle_danmaku_requested = Signal(bool)
    _speaking_changed_signal = Signal(bool)
    _voice_state_signal = Signal(str)
    _subtitle_changed_signal = Signal(str)
    _reply_changed_signal = Signal(str, str)
    _tool_status_signal = Signal(str)
    _hint_changed_signal = Signal(str)
    _usage_changed_signal = Signal(int, int)
    _mic_state_signal = Signal(bool)
    _danmaku_state_signal = Signal(bool, str)
    _model_changed_signal = Signal(str, str, object)
    open_model_adapter_requested = Signal()
    voice_pack_ready = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: VTSController | None = None,
        tts_service: TTSService | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._preset: CharacterPreset | None = None
        self._vts_controller: VTSController | None = None
        self._tts_service: TTSService | None = None
        self._speech_style: SpeechStyle = "normal"
        self._style_buttons: dict[SpeechStyle, PushButton] = {}
        self._orchestrator_active = False
        self._llm_call_count = 0
        self._llm_total_tokens = 0
        self._short_term_count_provider: Callable[[], int] | None = None
        self._background_tasks: set[asyncio.Task[object]] = set()
        self._lipsync_pulse_gen = 0
        self._lipsync_pulse_end = 0.0
        self._lipsync_pulse_start = 0.0
        self._lipsync_pulse_peak = 0.8
        self._lipsync_pulse_timer = QTimer(self)
        self._lipsync_pulse_timer.setInterval(40)
        self._lipsync_pulse_timer.timeout.connect(self._on_lipsync_pulse_tick)
        self._speaking_changed_signal.connect(self._apply_speaking_state)
        self._voice_state_signal.connect(self._apply_voice_state)
        self._subtitle_changed_signal.connect(self._apply_subtitle_text)
        self._reply_changed_signal.connect(self._apply_turn_reply)
        self._tool_status_signal.connect(self._apply_tool_status)
        self._hint_changed_signal.connect(self._apply_status_hint)
        self._usage_changed_signal.connect(self._apply_llm_usage)
        self._mic_state_signal.connect(self._apply_mic_active)
        self._danmaku_state_signal.connect(self._apply_danmaku_status)
        self._model_changed_signal.connect(self._apply_model_changed)
        self._build_ui()
        if vts_controller is not None:
            self.set_vts_controller(vts_controller)
        if tts_service is not None:
            self.set_tts_service(tts_service)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # Top compact status header
        header = QHBoxLayout()
        header.setSpacing(10)

        self.preset_title = QLabel("未启动预设", self)
        self.preset_title.setStyleSheet(TITLE_TEXT_STYLE)
        header.addWidget(self.preset_title)

        self.preset_meta = QLabel("", self)
        self.preset_meta.setStyleSheet(MUTED_TEXT_STYLE)
        header.addWidget(self.preset_meta)

        header.addStretch(1)

        self.status_vts = _StatusLight("VTS", False, self)
        self.status_voice = _StatusLight("语音", True, self)
        self.status_llm = _StatusLight("大模型", False, self)
        self.status_mcp = _StatusLight("MCP", True, self)
        for chip in (self.status_vts, self.status_voice, self.status_llm, self.status_mcp):
            header.addWidget(chip)

        self.back_btn = PushButton("返回预设", self)
        self.back_btn.clicked.connect(self.back_requested.emit)
        header.addWidget(self.back_btn)
        root.addLayout(header)

        self.voice_pack_panel = VoicePackPanel(self.repo, self)
        self.voice_pack_panel.download_finished.connect(self._on_voice_pack_download_finished)
        root.addWidget(self.voice_pack_panel)

        tier_row = QHBoxLayout()
        tier_row.setContentsMargins(0, 0, 0, 0)
        self.tts_tier_badge = QLabel("", self)
        self.tts_tier_badge.setStyleSheet(
            "color: #374151; background-color: #f3f4f6; border: 1px solid #d1d5db; "
            "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
        )
        tier_row.addWidget(self.tts_tier_badge)
        self.model_adapter_badge = QLabel("模型：未连接", self)
        self.model_adapter_badge.setStyleSheet(
            "color: #374151; background-color: #f3f4f6; border: 1px solid #d1d5db; "
            "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
        )
        tier_row.addWidget(self.model_adapter_badge)
        self.open_adapter_btn = PushButton("去适配", self)
        self.open_adapter_btn.setVisible(False)
        self.open_adapter_btn.clicked.connect(self.open_model_adapter_requested.emit)
        tier_row.addWidget(self.open_adapter_btn)
        tier_row.addStretch(1)
        root.addLayout(tier_row)
        self._refresh_tts_tier_badge()

        # Main split: Avatar Mirror (left) + Subtitle / Log / Test Input (right)
        body = QHBoxLayout()
        body.setSpacing(14)

        left_card, left_layout = make_card(self)
        self.avatar_mirror = AvatarMirrorWidget(left_card)
        left_layout.addWidget(self.avatar_mirror, 1)

        check_row = QHBoxLayout()
        check_row.setSpacing(6)
        for label, action in (
            ("微笑", "smile"),
            ("歪头", "tilt_head"),
            ("左右晃", "sway_lr"),
            ("上下抖动", "bounce_ud"),
            ("口型", "mouth"),
        ):
            btn = PushButton(label, left_card)
            btn.clicked.connect(lambda checked=False, a=action: self._on_check_action(a))
            check_row.addWidget(btn)
        left_layout.addLayout(check_row)
        body.addWidget(left_card, 4)

        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        sub_card, sub_layout = make_card(self)
        sub_label = QLabel("当前字幕", sub_card)
        sub_label.setStyleSheet(MUTED_TEXT_STYLE)
        sub_layout.addWidget(sub_label)

        self.subtitle_label = QLabel("「你好呀，我已经准备好开播啦。」", sub_card)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.subtitle_label.setStyleSheet(
            "color: #111827; font-size: 20px; font-weight: 600; padding: 6px 0;"
        )
        sub_layout.addWidget(self.subtitle_label)
        right_col.addWidget(sub_card)

        log_card, log_layout = make_card(self)
        log_title = QLabel("互动记录", log_card)
        log_title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        log_layout.addWidget(log_title)

        self.log_list = QListWidget(log_card)
        self.log_list.setMinimumHeight(140)
        log_layout.addWidget(self.log_list, 1)

        self.tool_status_label = QLabel("", log_card)
        self.tool_status_label.setWordWrap(True)
        self.tool_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.tool_status_label.setVisible(False)
        log_layout.addWidget(self.tool_status_label)

        self.llm_usage_label = QLabel("模型调用：0 次 · 0 Token", log_card)
        self.llm_usage_label.setStyleSheet(MUTED_TEXT_STYLE)
        log_layout.addWidget(self.llm_usage_label)

        self.hint_label = QLabel("", log_card)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #b45309; font-size: 12px;")
        self.hint_label.setVisible(False)
        log_layout.addWidget(self.hint_label)

        input_row = QHBoxLayout()
        self.mic_toggle_btn = PushButton("开启麦克风", log_card)
        self.mic_toggle_btn.setCheckable(True)
        self.mic_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.mic_toggle_btn.toggled.connect(self._on_mic_toggled)
        input_row.addWidget(self.mic_toggle_btn)

        self.danmaku_toggle_btn = PushButton("连接弹幕", log_card)
        self.danmaku_toggle_btn.setCheckable(True)
        self.danmaku_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.danmaku_toggle_btn.toggled.connect(self._on_danmaku_toggled)
        input_row.addWidget(self.danmaku_toggle_btn)

        self.danmaku_status_label = QLabel("弹幕: 未连接", log_card)
        self.danmaku_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        input_row.addWidget(self.danmaku_status_label)

        self.test_input = QLineEdit(log_card)
        self.test_input.setPlaceholderText("输入一句消息或模拟弹幕...")
        self.test_input.returnPressed.connect(self._on_send_test)
        input_row.addWidget(self.test_input, 1)

        self.send_test_btn = PrimaryPushButton("发送", log_card)
        self.send_test_btn.clicked.connect(self._on_send_test)
        input_row.addWidget(self.send_test_btn)
        log_layout.addLayout(input_row)
        right_col.addWidget(log_card, 1)

        body.addLayout(right_col, 6)
        root.addLayout(body, 1)

        # Collapsed-by-default Advanced panel
        adv_bar = QHBoxLayout()
        self.advanced_toggle_btn = PushButton("高级 >", self)
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.advanced_toggle_btn.toggled.connect(self._on_toggle_advanced)
        adv_bar.addWidget(self.advanced_toggle_btn)
        adv_bar.addStretch(1)
        root.addLayout(adv_bar)

        self.advanced_panel = QFrame(self)
        self.advanced_panel.setObjectName("SurfaceCard")
        self.advanced_panel.setStyleSheet(
            "QFrame#SurfaceCard { background-color: #f9fafb; "
            "border: 1px solid #e5e7eb; border-radius: 10px; }"
        )
        adv_layout = QHBoxLayout(self.advanced_panel)
        adv_layout.setContentsMargins(14, 10, 14, 10)
        adv_layout.setSpacing(14)

        self.short_term_count_label = QLabel("待整理：0.0K / 32K", self.advanced_panel)
        self.short_term_count_label.setStyleSheet("color: #374151; font-size: 12px;")
        adv_layout.addWidget(self.short_term_count_label)

        self.consolidate_btn = PushButton("整理记忆", self.advanced_panel)
        self.consolidate_btn.clicked.connect(self._on_consolidate)
        adv_layout.addWidget(self.consolidate_btn)

        self.test_speak_btn = PushButton("试说一句", self.advanced_panel)
        self.test_speak_btn.clicked.connect(self._on_test_speak)
        adv_layout.addWidget(self.test_speak_btn)

        style_label = QLabel("语音效果", self.advanced_panel)
        style_label.setStyleSheet(MUTED_TEXT_STYLE)
        adv_layout.addWidget(style_label)
        for info in SPEECH_STYLES:
            btn = PushButton(info.label, self.advanced_panel)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.setChecked(info.id == "normal")
            btn.setToolTip(info.description)
            btn.clicked.connect(
                lambda checked=False, sid=info.id: self._on_select_speech_style(sid)
            )
            adv_layout.addWidget(btn)
            self._style_buttons[info.id] = btn

        self.mcp_endpoint_label = QLabel("MCP：stdio", self.advanced_panel)
        self.mcp_endpoint_label.setStyleSheet(MUTED_TEXT_STYLE)
        adv_layout.addWidget(self.mcp_endpoint_label)
        adv_layout.addStretch(1)

        self.advanced_panel.setVisible(False)
        root.addWidget(self.advanced_panel)

    def load_preset(self, preset: CharacterPreset) -> None:
        self._preset = preset
        voice = self.repo.get_voice_pack(preset.voice_pack_id)
        voice_name = voice.name if voice else preset.voice_pack_id
        pitch_str = f"{preset.pitch_shift:+.1f} 半音" if preset.pitch_shift != 0 else "原声"

        self.preset_title.setText(preset.name)
        self.preset_meta.setText(f"{voice_name} · {pitch_str}")
        self.log_list.clear()
        self.log_list.addItem(f"已载入预设「{preset.name}」")
        self._llm_call_count = 0
        self._llm_total_tokens = 0
        self._apply_llm_usage(0, 0)
        self.subtitle_label.setText(f"「嗨，我是{preset.name}，准备好了。」")
        self.refresh_status()

    def set_vts_controller(self, controller: VTSController | None) -> None:
        """Attach or detach a live ``VTSController`` driving the avatar mirror."""
        self._vts_controller = controller
        if controller is not None:
            self.avatar_mirror.set_frame_provider(controller.get_current_frame)
            self.set_vts_connected(controller.is_vts_ready)
            if self._tts_service is not None:
                self._tts_service.set_lipsync_callback(controller.set_lipsync_level_sync)
        else:
            self.avatar_mirror.set_frame_provider(None)
            self.avatar_mirror.clear_external_frame()
            self.set_vts_connected(False)
            if self._tts_service is not None:
                self._tts_service.set_lipsync_callback(None)

    def set_tts_service(self, service: TTSService | None) -> None:
        """Attach or detach a ``TTSService`` for live speech, subtitles, and lip-sync."""
        if self._tts_service is not None and self._tts_service is not service:
            self._tts_service.set_speaking_state_callback(None)
            if hasattr(self._tts_service, "set_voice_state_callback"):
                self._tts_service.set_voice_state_callback(None)
            self._tts_service.set_subtitle_callback(None)
        self._tts_service = service
        if service is not None:
            if hasattr(service, "set_voice_state_callback"):
                service.set_voice_state_callback(self._voice_state_signal.emit)
                service.set_speaking_state_callback(None)
            else:
                service.set_speaking_state_callback(self._speaking_changed_signal.emit)
            service.set_subtitle_callback(self.set_subtitle_text)
            if self._vts_controller is not None:
                service.set_lipsync_callback(self._vts_controller.set_lipsync_level_sync)
            self.status_voice.set_status("语音", True)
        else:
            self.status_voice.set_status("语音", False)

    def set_orchestrator_active(self, active: bool) -> None:
        """Mark whether an active live orchestrator handles outgoing text messages."""
        self._orchestrator_active = bool(active)

    def set_short_term_count_provider(self, provider: Callable[[], int] | None) -> None:
        """Attach a provider returning live pending SQLite short-term memory count."""
        self._short_term_count_provider = provider

    def show_turn_result(self, user_text: str, reply_text: str) -> None:
        """Thread-safely display a completed reply from the live session orchestrator."""
        self._reply_changed_signal.emit(user_text, reply_text)

    def show_tool_event(self, summary: str) -> None:
        """Thread-safely update the concise recent tool-action indicator."""
        self._tool_status_signal.emit(summary)

    def set_status_hint(self, text: str) -> None:
        """Thread-safely show or clear a compact inline notice in the interaction card."""
        self._hint_changed_signal.emit(text)

    def set_mic_active(self, active: bool) -> None:
        """Thread-safely synchronize the microphone toggle button state without re-emitting."""
        self._mic_state_signal.emit(bool(active))

    def set_danmaku_status(self, active: bool, detail: str = "") -> None:
        """Thread-safely update the danmaku toggle button and status label."""
        self._danmaku_state_signal.emit(bool(active), str(detail or ""))

    def _apply_turn_reply(self, user_text: str, reply_text: str) -> None:
        cleaned_reply = reply_text.strip()
        if user_text.strip():
            self.log_list.addItem(f"语音/弹幕：{user_text.strip()}")
        if cleaned_reply:
            self.subtitle_label.setText(f"「{cleaned_reply}」")
            self.log_list.addItem(f"回复：{cleaned_reply}")
            self.log_list.scrollToBottom()

    def _apply_tool_status(self, summary: str) -> None:
        cleaned = summary.strip()
        self.tool_status_label.setText(cleaned)
        self.tool_status_label.setVisible(bool(cleaned))

    def record_llm_usage(self, rounds: int, total_tokens: int) -> None:
        """Thread-safely accumulate visible LLM call and token usage stats."""
        safe_rounds = max(0, int(rounds))
        safe_tokens = max(0, int(total_tokens))
        self._llm_call_count += safe_rounds
        self._llm_total_tokens += safe_tokens
        self._usage_changed_signal.emit(self._llm_call_count, self._llm_total_tokens)

    def _apply_llm_usage(self, calls: int, total_tokens: int) -> None:
        self.llm_usage_label.setText(f"模型调用：{calls} 次 · {total_tokens:,} Token")

    def _apply_status_hint(self, text: str) -> None:
        cleaned = text.strip()
        self.hint_label.setText(cleaned)
        self.hint_label.setVisible(bool(cleaned))

    def _apply_mic_active(self, active: bool) -> None:
        self.mic_toggle_btn.blockSignals(True)
        self.mic_toggle_btn.setChecked(active)
        self.mic_toggle_btn.setText("关闭麦克风" if active else "开启麦克风")
        self.mic_toggle_btn.blockSignals(False)

    def _on_mic_toggled(self, checked: bool) -> None:
        self.mic_toggle_btn.setText("关闭麦克风" if checked else "开启麦克风")
        self.toggle_mic_requested.emit(checked)

    def _apply_danmaku_status(self, active: bool, detail: str) -> None:
        self.danmaku_toggle_btn.blockSignals(True)
        self.danmaku_toggle_btn.setChecked(active)
        self.danmaku_toggle_btn.setText("断开弹幕" if active else "连接弹幕")
        self.danmaku_toggle_btn.blockSignals(False)
        cleaned = detail.strip()
        if cleaned:
            self.danmaku_status_label.setText(f"弹幕: {cleaned}")
        else:
            self.danmaku_status_label.setText("弹幕: 已连接" if active else "弹幕: 未连接")

    def _on_danmaku_toggled(self, checked: bool) -> None:
        self.danmaku_toggle_btn.setText("断开弹幕" if checked else "连接弹幕")
        self.toggle_danmaku_requested.emit(checked)

    def set_subtitle_text(self, text: str) -> None:
        """Thread-safely update the displayed spoken subtitle line."""
        self._subtitle_changed_signal.emit(text)

    def _apply_subtitle_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.subtitle_label.setText(f"「{cleaned}」")

    def _apply_speaking_state(self, speaking: bool) -> None:
        self.status_voice.set_status("正在说话" if speaking else "语音", True)

    def _apply_voice_state(self, state: str) -> None:
        if state == "synthesizing":
            self.status_voice.setText("● 正在准备语音")
            self.status_voice.setStyleSheet(
                "background-color: #fffbeb; color: #b45309; font-size: 12px; "
                "font-weight: 600; padding: 4px 10px; border-radius: 10px;"
            )
        elif state == "speaking":
            self.status_voice.set_status("正在说话", True)
        else:
            self.status_voice.set_status("语音", True)

    def stop_preset(self) -> None:
        """Stop active speech output when leaving or closing a running preset."""
        self._stop_lipsync_pulse(reset_level=False)
        self._apply_mic_active(False)
        self._apply_danmaku_status(False, "")
        self._apply_tool_status("")
        self._apply_status_hint("")
        if self._tts_service is not None:
            self._schedule_vts(lambda: self._tts_service.stop(fade_ms=80))  # type: ignore[union-attr]
        if self._vts_controller is not None and not self._schedule_vts(
            lambda: self._vts_controller.set_lipsync_level(0.0)  # type: ignore[union-attr]
        ):
            self._vts_controller.set_lipsync_level_sync(0.0)

    def _refresh_tts_tier_badge(self) -> None:
        cfg = self.repo.load_config()
        caps = get_tts_capabilities(cfg.audio.tts_tier)
        self.tts_tier_badge.setText(f"{caps.label_zh} · {cfg.audio.tts_language}")

    def refresh_status(self) -> None:
        cfg = self.repo.load_config()
        self.voice_pack_panel.refresh_state()
        self._refresh_tts_tier_badge()
        if self._vts_controller is not None:
            self.set_vts_connected(self._vts_controller.is_vts_ready)
        else:
            self.set_vts_connected(False)
        self.status_llm.set_online(
            bool(cfg.llm.base_url and (cfg.llm.api_key or cfg.llm.provider_id == "ollama"))
        )
        self.status_mcp.set_online(cfg.mcp.enabled)
        if cfg.mcp.transport == "stdio":
            self.mcp_endpoint_label.setText("MCP：stdio")
        else:
            self.mcp_endpoint_label.setText(f"MCP：http://{cfg.mcp.host}:{cfg.mcp.port}")

        if self._preset is not None:
            if self._short_term_count_provider is not None:
                try:
                    pending_b = max(0, int(self._short_term_count_provider()))
                except Exception:
                    pending_b = sum(
                        len(str(item.get("content", "")).encode("utf-8"))
                        for item in self.repo.load_short_term_buffer(self._preset.id)
                    )
            else:
                pending_b = sum(
                    len(str(item.get("content", "")).encode("utf-8"))
                    for item in self.repo.load_short_term_buffer(self._preset.id)
                )
            self.short_term_count_label.setText(
                f"待整理：{pending_b / 1024:.1f}K / {self._preset.short_term_max_kb}K"
            )

    def set_vts_connected(self, connected: bool) -> None:
        label = "VTS 已连接" if connected else "未连接 VTS（本地模拟）"
        self.status_vts.set_status(label, connected)

    def _on_voice_pack_download_finished(self, ok: bool) -> None:
        if not ok:
            return
        self.refresh_status()
        self.voice_pack_ready.emit()
        InfoBar.success(
            title="语音包已就绪",
            content="语音包已就绪，可以直接开播了！",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _schedule_vts(self, factory: object) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        coro = factory()  # type: ignore[operator]
        task = loop.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return True

    def _set_ctrl_lipsync(self, level: float) -> None:
        ctrl = self._vts_controller
        if ctrl is None:
            return
        if not self._schedule_vts(lambda lv=level: ctrl.set_lipsync_level(lv)):
            ctrl.set_lipsync_level_sync(level)

    def _stop_lipsync_pulse(self, *, reset_level: bool = True) -> None:
        self._lipsync_pulse_gen += 1
        if self._lipsync_pulse_timer.isActive():
            self._lipsync_pulse_timer.stop()
        if reset_level:
            self._set_ctrl_lipsync(0.0)

    def _on_lipsync_pulse_tick(self) -> None:
        ctrl = self._vts_controller
        if ctrl is None or not ctrl.is_running:
            self._stop_lipsync_pulse(reset_level=False)
            return
        now = time.monotonic()
        if now >= self._lipsync_pulse_end:
            self._stop_lipsync_pulse(reset_level=True)
            return
        import math

        elapsed = now - self._lipsync_pulse_start
        wave = 0.22 + abs(math.sin(elapsed * 11.0)) * 0.78
        self._set_ctrl_lipsync(min(1.0, self._lipsync_pulse_peak * wave))

    def _dispatch_lipsync_pulse(self, level: float = 0.75, duration_ms: int = 900) -> None:
        ctrl = self._vts_controller
        if ctrl is None or not ctrl.is_running:
            self.avatar_mirror.trigger_demo("mouth", duration_seconds=duration_ms / 1000.0)
            return
        self._lipsync_pulse_gen += 1
        now = time.monotonic()
        self._lipsync_pulse_start = now
        self._lipsync_pulse_end = now + max(0.1, duration_ms / 1000.0)
        self._lipsync_pulse_peak = max(0.0, min(1.0, float(level)))
        self._set_ctrl_lipsync(self._lipsync_pulse_peak)
        if not self._lipsync_pulse_timer.isActive():
            self._lipsync_pulse_timer.start()

    def _on_check_action(self, action: str) -> None:
        ctrl = self._vts_controller
        if ctrl is None or not ctrl.is_running:
            self.avatar_mirror.trigger_demo(action)
            return
        if action == "smile":
            if not self._schedule_vts(
                lambda: ctrl.set_emotion("smile", intensity=0.9, duration=2.0)
            ):
                ctrl.mixer.set_emotion("smile", intensity=0.9, duration=2.0)
        elif action in ("tilt_head", "sway_lr", "bounce_ud"):
            if not self._schedule_vts(
                lambda: ctrl.perform_action(action, intensity=0.85, duration=1.6)
            ):
                ctrl.mixer.perform_action(action, intensity=0.85, duration=1.6)
        elif action == "mouth":
            self._dispatch_lipsync_pulse(level=0.85, duration_ms=1200)

    def _on_toggle_advanced(self, expanded: bool) -> None:
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle_btn.setText("高级 v" if expanded else "高级 >")

    def _on_select_speech_style(self, style: SpeechStyle) -> None:
        self._speech_style = normalize_speech_style(style)
        for style_id, button in self._style_buttons.items():
            button.setChecked(style_id == self._speech_style)

    def _on_test_speak(self) -> None:
        name = self._preset.name if self._preset is not None else "我"
        sample = f"嗨，我是{name}，现在的声音和口型都准备好了。"
        self._apply_subtitle_text(sample)
        self.log_list.addItem(f"试说：{sample}")
        self.log_list.scrollToBottom()
        if self._tts_service is not None and self._schedule_vts(
            lambda: self._tts_service.speak(  # type: ignore[union-attr]
                sample,
                interrupt=True,
                wait_done=False,
                speech_style=self._speech_style,
            )
        ):
            return
        self._dispatch_lipsync_pulse(level=0.75, duration_ms=1200)

    def _on_send_test(self) -> None:
        text = self.test_input.text().strip()
        if not text:
            return
        self.test_input.clear()
        self.send_text_requested.emit(text)
        if self._orchestrator_active:
            self.log_list.addItem(f"弹幕：{text}")
            self.log_list.scrollToBottom()
            return

        self.log_list.addItem(f"弹幕：{text}")
        reply = f"收到：{text}"
        self.subtitle_label.setText(f"「{reply}」")
        self.log_list.addItem(f"回复：{reply}")
        self.log_list.scrollToBottom()
        if self._tts_service is not None and self._schedule_vts(
            lambda: self._tts_service.speak(  # type: ignore[union-attr]
                reply,
                wait_done=False,
                speech_style=self._speech_style,
            )
        ):
            pass
        else:
            self._dispatch_lipsync_pulse(level=0.75, duration_ms=1200)

        if self._preset is not None:
            self.repo.append_short_term_entry(
                self._preset.id,
                text,
                role="user",
                max_items=200,
            )
            self.refresh_status()

    def set_active_model_status(
        self,
        model_name: str,
        *,
        matched: bool,
        enabled_count: int = 0,
    ) -> None:
        """Update the compact active VTS model badge and adapter jump button."""
        cleaned = (model_name or "").strip()
        if not cleaned:
            self.model_adapter_badge.setText("模型：未连接")
            self.model_adapter_badge.setStyleSheet(
                "color: #374151; background-color: #f3f4f6; border: 1px solid #d1d5db; "
                "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
            )
            self.open_adapter_btn.setVisible(False)
            return
        if matched:
            self.model_adapter_badge.setText(
                f"模型：{cleaned}（已适配 · {enabled_count} 项表情）"
            )
            self.model_adapter_badge.setStyleSheet(
                "color: #047857; background-color: #ecfdf5; border: 1px solid #a7f3d0; "
                "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
            )
            self.open_adapter_btn.setVisible(False)
        else:
            self.model_adapter_badge.setText(f"模型：{cleaned}（未适配）")
            self.model_adapter_badge.setStyleSheet(
                "color: #b45309; background-color: #fef3c7; border: 1px solid #fde68a; "
                "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
            )
            self.open_adapter_btn.setVisible(True)

    def notify_model_changed(
        self,
        old_name: str,
        new_name: str,
        matched_profile: object | None,
    ) -> None:
        """Thread-safe entrypoint invoked when VTS switches to a different loaded model."""
        self._model_changed_signal.emit(str(old_name or ""), str(new_name or ""), matched_profile)

    def _apply_model_changed(
        self,
        old_name: str,
        new_name: str,
        matched_profile: object | None,
    ) -> None:
        del old_name
        if matched_profile is not None:
            from openvts_live.vts.expression_bindings import enabled_expression_bindings

            exprs = list(getattr(matched_profile, "expressions", ()) or ())
            enabled_count = len(enabled_expression_bindings(exprs))
            self.set_active_model_status(
                new_name,
                matched=True,
                enabled_count=enabled_count,
            )
            InfoBar.success(
                title="模型已自动适配",
                content=(
                    f"检测到 VTS 模型切换为「{new_name}」，"
                    f"已自动应用对应模型适配（启用 {enabled_count} 项表情）。"
                ),
                position=InfoBarPosition.TOP,
                parent=self,
            )
        else:
            self.set_active_model_status(new_name, matched=False, enabled_count=0)
            InfoBar.warning(
                title="检测到新模型",
                content=(
                    f"检测到 VTS 模型切换为「{new_name}」（尚未适配），"
                    "已回退默认参数；可前往「模型适配」页嗅探配置。"
                ),
                position=InfoBarPosition.TOP,
                parent=self,
            )

    def _on_consolidate(self) -> None:
        if self._preset is None:
            return
        self.consolidate_requested.emit(self._preset.id)
        if self._orchestrator_active:
            InfoBar.info(
                title="已加入整理队列",
                content="将在后台整理当前短期记忆。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
        else:
            self.set_status_hint("当前为离线预览模式，尚未启动记忆整理服务。")


__all__ = ["RunningViewWidget"]
