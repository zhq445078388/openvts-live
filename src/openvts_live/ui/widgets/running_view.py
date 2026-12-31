"""Minimal running mode view with avatar mirror, subtitle, logs, and collapsed advanced panel."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import SIGNAL, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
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
from openvts_live.storage.indextts25_assets import indextts25_runtime_status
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
from openvts_live.ui.voice_copy import voice_gate_tooltip
from openvts_live.ui.voice_readiness import get_ui_voice_model_readiness
from openvts_live.ui.widgets.avatar_mirror import AvatarMirrorWidget
from openvts_live.ui.widgets.preflight_panel import (
    config_llm_signature,
    format_probe_age,
    get_llm_probe_info,
    shorten_error_reason,
)
from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

if TYPE_CHECKING:
    from openvts_live.tts.service import TTSService
    from openvts_live.vts.mixer import VTSController


_TIER_SHORT_LABELS: dict[str, str] = {
    "low": "标准",
    "medium": "中档",
    "high": "高档",
    "xhigh": "超高档",
}
_LANG_SHORT_LABELS: dict[str, str] = {
    "ZH": "中文",
    "EN": "英文",
    "JP": "日语（暂不支持）",
}


def format_tts_tier_badge(
    tier: str,
    language: str,
    *,
    active_device: str | None = None,
) -> tuple[str, str]:
    """Return ``(plain_label, technical_tooltip)`` for the active TTS tier/language badge."""
    caps = get_tts_capabilities(tier)
    tier_key = str(tier or "low").strip().lower()
    lang_code = str(language or "ZH").strip().upper()
    if tier_key in ("medium", "high", "xhigh"):
        prefix = {"medium": "中档", "high": "高档", "xhigh": "超高档"}[tier_key]
        if active_device is not None:
            tier_short = (
                f"{prefix}（CPU 回退）"
                if str(active_device).strip().lower() == "cpu"
                else f"{prefix} GPU"
            )
        else:
            tier_short = _TIER_SHORT_LABELS[tier_key]
    else:
        tier_short = _TIER_SHORT_LABELS.get(tier_key, "标准")
    lang_short = _LANG_SHORT_LABELS.get(lang_code, lang_code)
    return (
        f"声音：{tier_short} · {lang_short}",
        f"{caps.label_zh} · {lang_code}",
    )


def format_short_term_pending(pending_bytes: int, max_kb: int) -> str:
    """Return plain-Chinese pending short-term memory text (no raw 'K' units)."""
    safe_kb = max(1, int(max_kb or 32))
    total_wan = max(1, round(safe_kb * 3 / 32))
    pending_wan = max(0.0, float(pending_bytes)) / (safe_kb * 1024.0) * total_wan
    return f"待整理缓存：约 {pending_wan:.1f} / {total_wan} 万字"


class _StatusLight(QLabel):
    """Compact colored status indicator chip; clickable when ``click_tip`` is set."""

    clicked = Signal()

    _PALETTE = {
        "ok": ("#059669", "#ecfdf5"),
        "warn": ("#b45309", "#fffbeb"),
        "error": ("#b91c1c", "#fef2f2"),
        "off": ("#6b7280", "#f3f4f6"),
    }

    def __init__(self, label: str, online: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._click_tip = ""
        self.set_online(online)

    def set_click_tip(self, tip: str) -> None:
        """Make the chip clickable and append ``tip`` (e.g. 「点击去设置」) to tooltips."""
        self._click_tip = str(tip or "")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(self._compose_tooltip(self.toolTip()))

    def _compose_tooltip(self, tooltip: str) -> str:
        base = str(tooltip or "").strip()
        tip = self._click_tip
        if not tip or tip in base:
            return base
        return f"{base}\n{tip}" if base else tip

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._click_tip and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def set_state(self, label: str, state: str, *, tooltip: str = "") -> None:
        self._label = label
        color, bg = self._PALETTE.get(state, self._PALETTE["off"])
        self.setText(f"● {self._label}")
        self.setStyleSheet(
            f"background-color: {bg}; color: {color}; font-size: 12px; "
            "font-weight: 600; padding: 4px 10px; border-radius: 10px;"
        )
        self.setToolTip(self._compose_tooltip(tooltip))

    def set_online(self, online: bool) -> None:
        self.set_state(self._label, "ok" if online else "off")

    def set_status(self, label: str, online: bool) -> None:
        self.set_state(label, "ok" if online else "off")


class RunningViewWidget(QWidget):
    """Clean distraction-free live runtime view for an active ``CharacterPreset``."""

    back_requested = Signal()
    consolidate_requested = Signal(str)
    send_text_requested = Signal(str)
    toggle_mic_requested = Signal(bool)
    toggle_danmaku_requested = Signal(bool)
    stop_line_requested = Signal()
    pause_ai_toggled = Signal(bool)
    open_settings_requested = Signal(str)
    install_voice_requested = Signal()
    speech_style_changed = Signal(str)
    _speaking_changed_signal = Signal(bool)
    _voice_state_signal = Signal(str)
    _subtitle_changed_signal = Signal(str)
    _reply_changed_signal = Signal(str, str, str)
    _tool_status_signal = Signal(str)
    _hint_changed_signal = Signal(str, str, str)
    _usage_changed_signal = Signal(int, int)
    _mic_state_signal = Signal(bool)
    _danmaku_state_signal = Signal(bool, str)
    _llm_state_signal = Signal(str, str, object)
    _latency_signal = Signal(float)
    _paused_state_signal = Signal(bool)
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
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._preset: CharacterPreset | None = None
        self._vts_controller: VTSController | None = None
        self._tts_service: TTSService | None = None
        self._hardware_report = hardware_report
        self._speech_style: SpeechStyle = "normal"
        self._style_buttons: dict[SpeechStyle, PushButton] = {}
        self._orchestrator_active = False
        self._llm_call_count = 0
        self._llm_total_tokens = 0
        self._llm_runtime_override: tuple[str, str] | None = None
        self._llm_checked_at: str | float | None = None
        self._last_cfg_llm_sig: str = ""
        self._tts_ready = False
        self._vts_connected = False
        self._active_model_name = ""
        self._mic_is_active = False
        self._danmaku_is_active = False
        self._ai_paused = False
        self._hint_action_tab = ""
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
        self._llm_state_signal.connect(self._apply_llm_status)
        self._latency_signal.connect(self._apply_last_latency)
        self._paused_state_signal.connect(self._apply_ai_paused)
        self._model_changed_signal.connect(self._apply_model_changed)
        self._build_ui()
        self._refresh_llm_and_voice_chips(
            readiness=self.voice_pack_panel.readiness()
        )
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
        self.status_voice = _StatusLight("说话声音：未安装", False, self)
        self.status_llm = _StatusLight("大模型：未配置", False, self)
        # Keep status_mcp hidden from main status row; external access lives in 高级.
        self.status_mcp = _StatusLight("外部 AI 助手接入", False, self)
        self.status_mcp.setVisible(False)
        self.status_vts.set_click_tip("点击去 VTube Studio 设置")
        self.status_vts.clicked.connect(lambda: self.open_settings_requested.emit("vts"))
        header.addWidget(self.status_vts)

        self.status_voice.set_click_tip("点击安装或设置说话声音")
        self.status_voice.clicked.connect(self._on_status_voice_clicked)
        header.addWidget(self.status_voice)

        self.status_llm.set_click_tip("点击去大模型设置")
        self.status_llm.clicked.connect(lambda: self.open_settings_requested.emit("llm"))
        header.addWidget(self.status_llm)

        self.back_btn = PushButton("结束直播", self)
        self.back_btn.setToolTip("结束本场直播并返回预设列表")
        self.back_btn.clicked.connect(self.back_requested.emit)
        header.addWidget(self.back_btn)
        root.addLayout(header)

        self.voice_pack_panel = VoicePackPanel(
            self.repo,
            self,
            route_to_settings=True,
            direct_install=True,
        )
        self.voice_pack_panel.download_finished.connect(self._on_voice_pack_download_finished)
        self.voice_pack_panel.install_tts_requested.connect(self._on_voice_install_requested)
        self.voice_pack_panel.open_settings_focus_requested.connect(
            self._on_voice_pack_open_settings
        )
        root.addWidget(self.voice_pack_panel)

        self.paused_banner = QLabel(
            "⏸ AI 回应已暂停：麦克风和弹幕暂不送给 AI，点「继续 AI」恢复。",
            self,
        )
        self.paused_banner.setWordWrap(True)
        self.paused_banner.setStyleSheet(
            "background-color: #fffbeb; color: #92400e; border: 1px solid #fcd34d; "
            "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600;"
        )
        self.paused_banner.setVisible(False)
        root.addWidget(self.paused_banner)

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
        self.test_speak_btn = PushButton("试说一句", left_card)
        self.test_speak_btn.setToolTip("立即试说一句，检查说话声音和口型")
        self.test_speak_btn.clicked.connect(self._on_test_speak)
        check_row.addWidget(self.test_speak_btn)
        left_layout.addLayout(check_row)
        body.addWidget(left_card, 4)

        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        sub_card, sub_layout = make_card(self)
        sub_label = QLabel("当前字幕", sub_card)
        sub_label.setStyleSheet(MUTED_TEXT_STYLE)
        sub_layout.addWidget(sub_label)

        self.subtitle_label = QLabel("（AI 说的话会显示在这里）", sub_card)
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

        stats_row = QHBoxLayout()
        self.llm_usage_label = QLabel("AI 回复：0 次", log_card)
        self.llm_usage_label.setStyleSheet(MUTED_TEXT_STYLE)
        stats_row.addWidget(self.llm_usage_label)
        self.latency_label = QLabel("", log_card)
        self.latency_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.latency_label.setVisible(False)
        stats_row.addWidget(self.latency_label)
        stats_row.addStretch(1)
        log_layout.addLayout(stats_row)

        hint_row = QHBoxLayout()
        self.hint_label = QLabel("", log_card)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #b45309; font-size: 12px;")
        self.hint_label.setVisible(False)
        hint_row.addWidget(self.hint_label, 1)

        self.hint_action_btn = PushButton("", log_card)
        self.hint_action_btn.setVisible(False)
        self.hint_action_btn.clicked.connect(self._on_hint_action_clicked)
        hint_row.addWidget(self.hint_action_btn)
        log_layout.addLayout(hint_row)

        controls_row = QHBoxLayout()
        self.mic_toggle_btn = PushButton("开启麦克风", log_card)
        self.mic_toggle_btn.setCheckable(True)
        self.mic_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.mic_toggle_btn.toggled.connect(self._on_mic_toggled)
        controls_row.addWidget(self.mic_toggle_btn)

        self.danmaku_toggle_btn = PushButton("连接弹幕", log_card)
        self.danmaku_toggle_btn.setCheckable(True)
        self.danmaku_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.danmaku_toggle_btn.toggled.connect(self._on_danmaku_toggled)
        controls_row.addWidget(self.danmaku_toggle_btn)

        self.danmaku_status_label = QLabel("弹幕: 未连接", log_card)
        self.danmaku_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        controls_row.addWidget(self.danmaku_status_label)

        controls_row.addStretch(1)

        self.stop_line_btn = PushButton("停止这句（Esc）", log_card)
        self.stop_line_btn.setToolTip("立刻打断当前正在说或正在生成的话（快捷键：Esc）")
        self.stop_line_btn.clicked.connect(self._on_stop_line_clicked)
        controls_row.addWidget(self.stop_line_btn)
        self.stop_line_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.stop_line_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.stop_line_shortcut.activated.connect(self._on_stop_line_clicked)

        self.pause_ai_btn = PushButton("暂停 AI 回应", log_card)
        self.pause_ai_btn.setCheckable(True)
        self.pause_ai_btn.setEnabled(False)
        self.pause_ai_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.pause_ai_btn.setToolTip("暂停期间不把麦克风和弹幕送给 AI")
        self.pause_ai_btn.toggled.connect(self._on_pause_ai_toggled)
        controls_row.addWidget(self.pause_ai_btn)
        log_layout.addLayout(controls_row)

        input_row = QHBoxLayout()
        self.test_input = QLineEdit(log_card)
        self.test_input.setPlaceholderText("输入一句消息发给 AI，或勾选「直接念出」原话播报...")
        self.test_input.returnPressed.connect(self._on_send_test)
        input_row.addWidget(self.test_input, 1)

        self.speak_verbatim_cb = QCheckBox("直接念出", log_card)
        self.speak_verbatim_cb.setToolTip("勾选后下一条消息会直接由角色念出，发完自动取消勾选")
        input_row.addWidget(self.speak_verbatim_cb)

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

        self.short_term_count_label = QLabel(
            format_short_term_pending(0, 32), self.advanced_panel
        )
        self.short_term_count_label.setToolTip("攒够约 3 万字会自动整理成长期记忆")
        self.short_term_count_label.setStyleSheet("color: #374151; font-size: 12px;")
        adv_layout.addWidget(self.short_term_count_label)

        self.consolidate_btn = PushButton("整理记忆", self.advanced_panel)
        self.consolidate_btn.clicked.connect(self._on_consolidate)
        adv_layout.addWidget(self.consolidate_btn)

        style_label = QLabel("说话声音效果", self.advanced_panel)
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

        self.mcp_endpoint_label = QLabel("外部 AI 助手接入：已开启", self.advanced_panel)
        self.mcp_endpoint_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.mcp_endpoint_label.setVisible(False)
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
        self._llm_runtime_override = None
        self._apply_llm_usage(0, 0)
        self.latency_label.setVisible(False)
        self._apply_ai_paused(False)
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

    def _has_install_voice_receivers(self) -> bool:
        try:
            return int(self.receivers(SIGNAL("install_voice_requested()"))) > 0
        except Exception:
            return False

    def _on_voice_install_requested(self) -> None:
        if self._has_install_voice_receivers():
            self.install_voice_requested.emit()
            return
        self.open_settings_requested.emit("voice:tts")

    def _on_status_voice_clicked(self) -> None:
        if not self._tts_ready and self._has_install_voice_receivers():
            self.install_voice_requested.emit()
            return
        self.open_settings_requested.emit("voice:tts")

    def _on_voice_pack_open_settings(self, focus: str) -> None:
        if focus == "tts" and not self._tts_ready and self._has_install_voice_receivers():
            self.install_voice_requested.emit()
            return
        self.open_settings_requested.emit(f"voice:{focus}" if focus else "voice")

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
            self._apply_voice_state("idle")
        else:
            self.status_voice.set_state(
                "说话声音：未启动",
                "off",
                tooltip="尚未启动说话声音服务。",
            )

    def set_orchestrator_active(self, active: bool) -> None:
        """Mark whether an active live orchestrator handles outgoing text messages."""
        self._orchestrator_active = bool(active)
        self.pause_ai_btn.setEnabled(self._orchestrator_active)
        if not self._orchestrator_active:
            self._apply_ai_paused(False)

    def set_short_term_count_provider(self, provider: Callable[[], int] | None) -> None:
        """Attach a provider returning live pending SQLite short-term memory count."""
        self._short_term_count_provider = provider

    def show_turn_result(
        self,
        user_text: str,
        reply_text: str,
        *,
        source_label: str = "弹幕",
    ) -> None:
        """Thread-safely display a completed reply from the live session orchestrator."""
        self._reply_changed_signal.emit(user_text, reply_text, source_label)

    def show_tool_event(self, summary: str) -> None:
        """Thread-safely update the concise recent tool-action indicator."""
        self._tool_status_signal.emit(summary)

    def set_status_hint(
        self,
        text: str,
        *,
        action_text: str = "",
        action_tab: str = "",
    ) -> None:
        """Thread-safely show or clear a compact inline notice with optional settings jump."""
        self._hint_changed_signal.emit(text, action_text, action_tab)

    def set_hint_action(self, action_text: str, action_tab: str) -> None:
        """Attach an optional settings-jump button to the currently displayed hint."""
        self._hint_changed_signal.emit(self.hint_label.text(), action_text, action_tab)

    def set_llm_status(
        self,
        state: str,
        reason: str = "",
        *,
        checked_at: str | float | None = None,
    ) -> None:
        """Thread-safely update the 大模型 chip (unconfigured/untested/ok/failed)."""
        self._llm_state_signal.emit(
            str(state or "unconfigured"),
            str(reason or ""),
            checked_at,
        )

    def set_last_latency(self, seconds: float) -> None:
        """Thread-safely display the response delay of the last completed AI turn."""
        self._latency_signal.emit(max(0.0, float(seconds)))

    def is_mic_active(self) -> bool:
        return bool(self._mic_is_active)

    def is_danmaku_active(self) -> bool:
        return bool(self._danmaku_is_active)

    def is_ai_paused(self) -> bool:
        return bool(self._ai_paused)

    def set_ai_paused(self, paused: bool) -> None:
        """Thread-safely synchronize the paused UI banner and toggle button."""
        self._paused_state_signal.emit(bool(paused))

    def set_mic_active(self, active: bool) -> None:
        """Thread-safely synchronize the microphone toggle button state without re-emitting."""
        self._mic_state_signal.emit(bool(active))

    def set_danmaku_status(self, active: bool, detail: str = "") -> None:
        """Thread-safely update the danmaku toggle button and status label."""
        self._danmaku_state_signal.emit(bool(active), str(detail or ""))

    def _apply_turn_reply(
        self,
        user_text: str,
        reply_text: str,
        source_label: str = "弹幕",
    ) -> None:
        cleaned_reply = reply_text.strip()
        if user_text.strip():
            prefix = source_label.strip() or "弹幕"
            self.log_list.addItem(f"{prefix}：{user_text.strip()}")
        if cleaned_reply:
            self.subtitle_label.setText(f"「{cleaned_reply}」")
            self.log_list.addItem(f"AI：{cleaned_reply}")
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
        self.llm_usage_label.setText(f"AI 回复：{calls} 次")
        self.llm_usage_label.setToolTip(
            f"累计模型调用 {calls} 次 · 累计用量约 {total_tokens:,} Token（按量计费参考）"
        )

    def _apply_last_latency(self, seconds: float) -> None:
        if seconds < 0:
            self.latency_label.setVisible(False)
            return
        self.latency_label.setText(f"上次反应 {seconds:.1f} 秒")
        self.latency_label.setVisible(True)

    def _apply_status_hint(self, text: str, action_text: str = "", action_tab: str = "") -> None:
        cleaned = text.strip()
        self.hint_label.setText(cleaned)
        self.hint_label.setVisible(bool(cleaned))
        self._hint_action_tab = action_tab.strip()
        btn_text = action_text.strip()
        self.hint_action_btn.setText(btn_text)
        self.hint_action_btn.setVisible(bool(cleaned and btn_text and self._hint_action_tab))

    def _on_hint_action_clicked(self) -> None:
        if (
            self._hint_action_tab == "voice:tts"
            and not self._tts_ready
            and self._has_install_voice_receivers()
        ):
            self.install_voice_requested.emit()
            return
        if self._hint_action_tab:
            self.open_settings_requested.emit(self._hint_action_tab)

    def _apply_llm_status(
        self,
        state: str,
        reason: str,
        checked_at: object = None,
    ) -> None:
        self._llm_runtime_override = (state, reason) if state in ("ok", "failed") else None
        self._llm_checked_at = checked_at if isinstance(checked_at, (str, int, float)) else None
        clean_reason = shorten_error_reason(reason) if reason else ""
        age_suffix = format_probe_age(self._llm_checked_at)
        if state == "ok":
            self.status_llm.set_state(
                "大模型：正常",
                "ok",
                tooltip=f"大模型连接正常{age_suffix}",
            )
        elif state == "failed":
            short = shorten_error_reason(reason, max_len=14) if reason else ""
            chip_label = f"大模型：失败（{short}）" if short else "大模型：失败"
            base_tip = clean_reason or "大模型调用失败，请检查设置"
            self.status_llm.set_state(
                chip_label,
                "error",
                tooltip=f"{base_tip}{age_suffix}",
            )
        elif state == "untested":
            self.status_llm.set_state(
                "大模型：未测试",
                "warn",
                tooltip=clean_reason or "已填写配置，请到「设置 → 大模型」测试并保存",
            )
        else:
            self.status_llm.set_state(
                "大模型：未配置",
                "off",
                tooltip="还没有填写大模型地址或密钥",
            )

    def _apply_ai_paused(self, paused: bool) -> None:
        self._ai_paused = bool(paused)
        self.pause_ai_btn.blockSignals(True)
        self.pause_ai_btn.setChecked(self._ai_paused)
        self.pause_ai_btn.setText("继续 AI" if self._ai_paused else "暂停 AI 回应")
        self.pause_ai_btn.blockSignals(False)
        self.paused_banner.setVisible(self._ai_paused)
        self._refresh_paused_toggle_lock()

    def _refresh_paused_toggle_lock(self) -> None:
        """While paused only OFF->ON is locked; switching OFF is always allowed."""
        if not self._ai_paused:
            for btn in (self.mic_toggle_btn, self.danmaku_toggle_btn):
                btn.setEnabled(True)
            self.mic_toggle_btn.setToolTip("开启后 AI 会听你说话")
            self.danmaku_toggle_btn.setToolTip("连接后弹幕会送给 AI 回应")
            return
        paused_tip = "已暂停 AI 回应，点「继续 AI」后再开启。"
        for btn in (self.mic_toggle_btn, self.danmaku_toggle_btn):
            is_on = btn.isChecked()
            btn.setEnabled(is_on)
            btn.setToolTip("已暂停 AI 回应，现在可以直接关闭。" if is_on else paused_tip)

    def _on_pause_ai_toggled(self, checked: bool) -> None:
        if not self._orchestrator_active:
            self._apply_ai_paused(False)
            return
        self._apply_ai_paused(checked)
        self.pause_ai_toggled.emit(bool(checked))

    def _on_stop_line_clicked(self) -> None:
        self._stop_lipsync_pulse(reset_level=True)
        self.stop_line_requested.emit()
        if not self._orchestrator_active and self._tts_service is not None:
            self._schedule_vts(lambda: self._tts_service.stop(fade_ms=120))  # type: ignore[union-attr]

    def _apply_mic_active(self, active: bool) -> None:
        self._mic_is_active = bool(active)
        self.mic_toggle_btn.blockSignals(True)
        self.mic_toggle_btn.setChecked(active)
        self.mic_toggle_btn.setText("关闭麦克风" if active else "开启麦克风")
        self.mic_toggle_btn.blockSignals(False)
        self._refresh_paused_toggle_lock()

    def _on_mic_toggled(self, checked: bool) -> None:
        if self._ai_paused and not checked:
            self._mic_is_active = False
        self.mic_toggle_btn.setText("关闭麦克风" if checked else "开启麦克风")
        self._refresh_paused_toggle_lock()
        self.toggle_mic_requested.emit(checked)

    def _apply_danmaku_status(self, active: bool, detail: str) -> None:
        self._danmaku_is_active = bool(active)
        self.danmaku_toggle_btn.blockSignals(True)
        self.danmaku_toggle_btn.setChecked(active)
        self.danmaku_toggle_btn.setText("断开弹幕" if active else "连接弹幕")
        self.danmaku_toggle_btn.blockSignals(False)
        self._refresh_paused_toggle_lock()
        cleaned = detail.strip()
        if cleaned:
            self.danmaku_status_label.setText(f"弹幕: {cleaned}")
        else:
            self.danmaku_status_label.setText("弹幕: 已连接" if active else "弹幕: 未连接")

    def _on_danmaku_toggled(self, checked: bool) -> None:
        if self._ai_paused and not checked:
            self._danmaku_is_active = False
        self.danmaku_toggle_btn.setText("断开弹幕" if checked else "连接弹幕")
        self._refresh_paused_toggle_lock()
        self.toggle_danmaku_requested.emit(checked)

    def set_subtitle_text(self, text: str) -> None:
        """Thread-safely update the displayed spoken subtitle line."""
        self._subtitle_changed_signal.emit(text)

    def _apply_subtitle_text(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.subtitle_label.setText(f"「{cleaned}」")

    def _apply_speaking_state(self, speaking: bool) -> None:
        if speaking:
            self.status_voice.set_state("说话声音：正在说话", "ok")
        elif self._tts_ready:
            self.status_voice.set_state("说话声音：就绪", "ok")
        else:
            self.status_voice.set_state(
                "说话声音：未安装",
                "warn",
                tooltip="尚未安装「说话声音」组件，点击这里即可直接安装。",
            )

    def _apply_voice_state(self, state: str) -> None:
        if state == "synthesizing":
            self.status_voice.set_state("说话声音：准备中", "warn")
        elif state == "speaking":
            self.status_voice.set_state("说话声音：正在说话", "ok")
        elif self._tts_ready:
            self.status_voice.set_state("说话声音：就绪", "ok")
        else:
            self.status_voice.set_state(
                "说话声音：未安装",
                "warn",
                tooltip="尚未安装「说话声音」组件，点击这里即可直接安装。",
            )

    def stop_preset(self) -> None:
        """Stop active speech output when leaving or closing a running preset."""
        self._stop_lipsync_pulse(reset_level=False)
        self._apply_ai_paused(False)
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

    def _effective_tts_tier(self, cfg=None) -> str:
        if self._tts_service is not None:
            caps = getattr(self._tts_service, "_tts_capabilities", None)
            tier = getattr(caps, "tier", None) if caps is not None else None
            if isinstance(tier, str) and tier.strip():
                return tier.strip().lower()
        if cfg is None:
            cfg = self.repo.load_config()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        raw_tier = str(getattr(cfg.audio, "tts_tier", "low") or "low").strip().lower()
        eff_tier, _downgraded, _reason = resolve_allowed_tts_tier(
            raw_tier, hardware_report=self._hardware_report
        )
        return eff_tier

    def _refresh_tts_tier_badge(self) -> None:
        cfg = self.repo.load_config()
        active_device: str | None = None
        if self._tts_service is not None:
            synth = getattr(self._tts_service, "_synthesizer", None)
            if synth is not None:
                resolved = getattr(synth, "_resolved_device", None)
                dev = getattr(resolved, "device", None) if resolved is not None else None
                if isinstance(dev, str) and dev.strip():
                    active_device = dev.strip()
                else:
                    prop_dev = getattr(synth, "active_device", None)
                    if isinstance(prop_dev, str) and prop_dev.strip():
                        active_device = prop_dev.strip()
        label, tooltip = format_tts_tier_badge(
            self._effective_tts_tier(cfg),
            cfg.audio.tts_language,
            active_device=active_device,
        )
        self.tts_tier_badge.setText(label)
        self.tts_tier_badge.setToolTip(tooltip)

    def _refresh_llm_and_voice_chips(
        self,
        cfg=None,
        *,
        readiness: dict[str, Any] | None = None,
    ) -> None:
        if cfg is None:
            cfg = self.repo.load_config()
        data_dir = getattr(self.repo, "base_dir", None) or getattr(self.repo, "data_dir", None)
        gate: dict[str, Any] = {
            "blocked": False,
            "blocked_reason": "",
            "migration_hint": "",
            "repair_hint": "",
            "hint_zh": "",
        }
        if data_dir:
            with contextlib.suppress(Exception):
                from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

                gate = resolve_runtime_probe_gate(
                    data_dir,
                    audio_config=cfg.audio,
                    runtime_dir=getattr(cfg.audio, "tts_runtime_dir", None),
                )
        if gate.get("blocked"):
            self._tts_ready = False
            is_private_py = str(gate.get("blocked_reason") or "").startswith("private_python_")
            self.status_voice.set_state(
                "说话声音：需要修复环境" if is_private_py else "说话声音：需要迁移数据",
                "warn",
                tooltip=voice_gate_tooltip(gate),
            )
        else:
            if self._effective_tts_tier(cfg) == "xhigh":
                req_backend = (
                    str(getattr(cfg.audio, "tts_indextts25_backend", "cpu") or "cpu")
                    .strip()
                    .lower()
                    or "cpu"
                )
                idx_status = indextts25_runtime_status(
                    cfg.audio.tts_runtime_dir, backend=req_backend
                )
                self._tts_ready = bool(
                    idx_status.get("ready")
                    and str(idx_status.get("status") or "").strip().lower() == "pass"
                )
            else:
                if readiness is None:
                    readiness = get_ui_voice_model_readiness(
                        cfg.audio.tts_runtime_dir,
                        cfg.audio.stt_models_dir,
                        audio_config=cfg.audio,
                    )
                self._tts_ready = bool(readiness.get("tts_ready"))
            if self._tts_service is None:
                self.status_voice.set_state(
                    "说话声音：未启动",
                    "off",
                    tooltip="尚未启动说话声音服务。",
                )
            else:
                self._apply_voice_state("idle")

        sig = config_llm_signature(cfg)
        if sig != self._last_cfg_llm_sig:
            self._last_cfg_llm_sig = sig
            self._llm_runtime_override = None
            self._llm_checked_at = None
        if self._llm_runtime_override is not None:
            state, reason = self._llm_runtime_override
            checked_at: str | float | None = self._llm_checked_at
        else:
            state, reason, checked_at = get_llm_probe_info(self.repo, cfg)
        self._apply_llm_status(state, reason, checked_at)

    def refresh_status(self) -> None:
        cfg = self.repo.load_config()
        self.voice_pack_panel.refresh_state()
        self._refresh_tts_tier_badge()
        if self._vts_controller is not None:
            self.set_vts_connected(self._vts_controller.is_vts_ready)
        else:
            self.set_vts_connected(False)
        self._refresh_llm_and_voice_chips(
            cfg, readiness=self.voice_pack_panel.readiness()
        )

        self.status_mcp.setVisible(False)
        self.mcp_endpoint_label.setVisible(bool(cfg.mcp.enabled))
        if cfg.mcp.enabled:
            self.mcp_endpoint_label.setText("外部 AI 助手接入：已开启")
            if cfg.mcp.transport == "stdio":
                self.mcp_endpoint_label.setToolTip("MCP 传输方式：stdio")
            else:
                self.mcp_endpoint_label.setToolTip(
                    f"MCP 地址：http://{cfg.mcp.host}:{cfg.mcp.port}"
                )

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
                format_short_term_pending(pending_b, self._preset.short_term_max_kb)
            )
            total_wan = max(1, round(int(self._preset.short_term_max_kb or 32) * 3 / 32))
            self.short_term_count_label.setToolTip(
                f"攒够约 {total_wan} 万字会自动整理成长期记忆"
            )

    def _refresh_vts_status_chip(self) -> None:
        if self._vts_connected:
            if self._active_model_name:
                self.status_vts.set_status("VTS 已连接", True)
            else:
                self.status_vts.set_state(
                    "VTS 已连接 · 未加载模型",
                    "ok",
                    tooltip="已连接 VTube Studio，请在 VTS 中加载角色模型",
                )
        else:
            self.status_vts.set_status("未连接 VTS（本地模拟）", False)

    def set_vts_connected(self, connected: bool) -> None:
        self._vts_connected = bool(connected)
        self.avatar_mirror.set_vts_connected(self._vts_connected)
        self._refresh_vts_status_chip()
        if not self._active_model_name:
            self.model_adapter_badge.setText(
                "模型：未加载" if self._vts_connected else "模型：未连接"
            )

    def _on_voice_pack_download_finished(self, ok: bool) -> None:
        if not ok:
            return
        self.refresh_status()
        self.voice_pack_ready.emit()
        InfoBar.success(
            title="听音识别已就绪",
            content="听音识别组件已就绪，现在可以用麦克风对话了！",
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

    def speech_style(self) -> SpeechStyle:
        """Return the currently selected speech style identifier."""
        return self._speech_style

    def set_speech_style(self, style_id: str) -> None:
        """Programmatically select a speech style without emitting ``speech_style_changed``."""
        self._speech_style = normalize_speech_style(style_id)
        for sid, button in self._style_buttons.items():
            button.blockSignals(True)
            button.setChecked(sid == self._speech_style)
            button.blockSignals(False)

    def _on_select_speech_style(self, style: SpeechStyle) -> None:
        self.set_speech_style(style)
        self.speech_style_changed.emit(self._speech_style)

    def _on_test_speak(self) -> None:
        if not self._tts_ready:
            self.set_status_hint(
                "「说话声音」组件尚未安装，无法试说。",
                action_text="安装说话声音",
                action_tab="voice:tts",
            )
            return
        if self._tts_service is None:
            self.set_status_hint(
                "说话声音服务尚未启动，无法试说。",
                action_text="去看说话声音设置",
                action_tab="voice:tts",
            )
            return
        name = self._preset.name if self._preset is not None else "我"
        sample = f"嗨，我是{name}，现在的说话声音和口型都准备好了。"
        self._apply_subtitle_text(sample)
        self.log_list.addItem(f"试说：{sample}")
        self.log_list.scrollToBottom()
        if self._schedule_vts(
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

        # Verbatim mode: speak directly without going through the AI.
        if self.speak_verbatim_cb.isChecked():
            if not self._tts_ready:
                self.set_status_hint(
                    "「说话声音」组件尚未安装，无法直接念出。",
                    action_text="安装说话声音",
                    action_tab="voice:tts",
                )
                return
            if self._tts_service is None:
                self.set_status_hint(
                    "说话声音服务尚未启动，无法直接念出。",
                    action_text="去看说话声音设置",
                    action_tab="voice:tts",
                )
                return
            scheduled = self._schedule_vts(
                lambda t=text: self._tts_service.speak(  # type: ignore[union-attr]
                    t,
                    interrupt=True,
                    wait_done=False,
                    speech_style=self._speech_style,
                )
            )
            if scheduled:
                self.subtitle_label.setText(f"「{text}」")
                self.log_list.addItem(f"直接念出：{text}")
                self.log_list.scrollToBottom()
                self.speak_verbatim_cb.setChecked(False)
                return
            self.set_status_hint(
                "当前没有运行中的异步循环，无法发送直接念出请求，请稍后再试。",
                action_text="去看说话声音设置",
                action_tab="voice:tts",
            )
            return

        self.send_text_requested.emit(text)
        if self._orchestrator_active:
            self.log_list.addItem(f"手动输入：{text}")
            self.log_list.scrollToBottom()
            return

        self.set_status_hint(
            "还没配置大模型，暂时无法回复，请先填写大模型配置。",
            action_text="去填大模型配置",
            action_tab="llm",
        )

    def set_active_model_status(
        self,
        model_name: str,
        *,
        matched: bool,
        enabled_count: int = 0,
    ) -> None:
        """Update the compact active VTS model badge and adapter jump button."""
        cleaned = (model_name or "").strip()
        self._active_model_name = cleaned
        self._refresh_vts_status_chip()
        if not cleaned:
            self.model_adapter_badge.setText(
                "模型：未加载" if self._vts_connected else "模型：未连接"
            )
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
                    "已回退默认参数；可前往「模型适配」页读取配置。"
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
            self.set_status_hint("还没开播，开播后才能整理记忆。")


__all__ = ["RunningViewWidget", "format_short_term_pending", "format_tts_tier_badge"]
