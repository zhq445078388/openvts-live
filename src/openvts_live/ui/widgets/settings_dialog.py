"""Three-tab connection and settings dialog with 2026 LLM provider presets."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.llm.sniffer import (
    PingResult,
    normalize_endpoint_url,
    redact_secret,
    sniff_and_ping_llm,
)
from openvts_live.models.config import (
    LATEST_2026_PROVIDER_PRESETS,
    AppConfig,
    LLMProtocol,
    ThinkingEffort,
)
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt.capture import list_input_devices
from openvts_live.tts.capabilities import TTS_CAPABILITIES, TTS_TIER_ORDER
from openvts_live.tts.playback import list_output_devices
from openvts_live.tts.postprocess import DEFAULT_POSTPROCESS_OPTIONS, STAGE_ORDER
from openvts_live.ui.theme import CHECKABLE_BUTTON_STYLE, MUTED_TEXT_STYLE, make_card
from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.voice_pack_panel import (
    MISSING_BADGE_STYLE,
    READY_BADGE_STYLE,
    VoicePackPanel,
)

_PROTOCOL_LABELS: tuple[tuple[LLMProtocol, str], ...] = (
    (LLMProtocol.OPENAI_CHAT, "OpenAI Chat 兼容"),
    (LLMProtocol.OPENAI_RESPONSES, "OpenAI Responses"),
    (LLMProtocol.ANTHROPIC_MESSAGES, "Anthropic Messages"),
    (LLMProtocol.GEMINI_NATIVE, "Gemini 原生"),
)

_EFFORT_LABELS: tuple[tuple[ThinkingEffort, str], ...] = (
    (ThinkingEffort.AUTO, "自动"),
    (ThinkingEffort.OFF, "关闭"),
    (ThinkingEffort.LOW, "低"),
    (ThinkingEffort.MEDIUM, "中"),
    (ThinkingEffort.HIGH, "高"),
)


_DANMAKU_POSITION_GRID: tuple[tuple[str, str, int, int], ...] = (
    ("top_left", "左上", 0, 0),
    ("top_center", "正上", 0, 1),
    ("top_right", "右上", 0, 2),
    ("mid_left", "左中", 1, 0),
    ("off", "关闭", 1, 1),
    ("mid_right", "右中", 1, 2),
    ("bottom_left", "左下", 2, 0),
    ("bottom_center", "正下", 2, 1),
    ("bottom_right", "右下", 2, 2),
)

_TTS_LANGUAGE_LABELS: tuple[tuple[str, str], ...] = (
    ("ZH", "中文（ZH）"),
    ("EN", "英语（EN）"),
    ("JP", "日语（JP）"),
)

_POSTPROCESS_LABELS: tuple[tuple[str, str], ...] = (
    ("trim_silence", "静音裁剪"),
    ("dc_offset", "直流偏置校正"),
    ("fade", "淡入淡出"),
    ("normalize", "响度归一化 (-20 dBFS)"),
    ("limiter", "峰值限幅 (-1 dBFS)"),
)

# Retain unparented QThread workers until finished to avoid Qt abort on early close.
_ACTIVE_PING_WORKERS: set[_PingWorker] = set()
_ACTIVE_VOICELAB_WORKERS: set[_VoiceLabInstallWorker] = set()


def _resolve_bootstrap_voicelab_script() -> Path | None:
    from openvts_live.storage.runtime_paths import resolve_bootstrap_voicelab_script

    return resolve_bootstrap_voicelab_script()


class _VoiceLabInstallWorker(QThread):
    progress = Signal(int, str)
    completed = Signal(object)

    def __init__(
        self,
        *,
        runtime_dir: str,
        python_exe: str,
        cancel_event: threading.Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._runtime_dir = runtime_dir
        self._python_exe = python_exe
        self._cancel_event = cancel_event
        self._proc: subprocess.Popen[str] | None = None

    def request_cancel(self) -> None:
        self._cancel_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()

    def run(self) -> None:
        script = _resolve_bootstrap_voicelab_script()
        if script is None:
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": False,
                    "message_zh": "未找到安装脚本 scripts/bootstrap_voicelab.ps1。",
                    "status": voicelab_runtime_status(self._runtime_dir),
                }
            )
            return
        from openvts_live.storage.runtime_paths import resolve_console_python_exe

        python_exe = resolve_console_python_exe(self._python_exe)
        shell = "powershell.exe" if os.name == "nt" else "pwsh"
        cmd = [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-TargetDir",
            self._runtime_dir,
            "-PythonExe",
            python_exe,
            "-MirrorMode",
            "auto",
        ]
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(cmd, **kwargs)
            self._proc = proc
            assert proc.stdout is not None
            last_error = ""
            pct_re = re.compile(r"\[PROGRESS\]\s*(\d+)%\s*(.*)")
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                match = pct_re.match(line)
                if match:
                    self.progress.emit(int(match.group(1)), match.group(2).strip())
                elif line.startswith("[ERROR]"):
                    last_error = line.removeprefix("[ERROR]").strip()
                    self.progress.emit(0, last_error)
                elif line.startswith("[STAGE]"):
                    self.progress.emit(-1, line.removeprefix("[STAGE]").strip())
            code = proc.wait()
            status = voicelab_runtime_status(self._runtime_dir)
            if self._cancel_event.is_set():
                msg = "已取消安装。"
                ok = False
            elif code == 0 and status.get("ready"):
                msg = "低档语音引擎（OpenVoice V2 + MeloTTS）已就绪！"
                ok = True
            else:
                msg = f"安装失败：{last_error or f'退出码 {code}'}"
                ok = False
            self.completed.emit(
                {
                    "success": ok,
                    "cancelled": self._cancel_event.is_set(),
                    "message_zh": msg,
                    "status": status,
                }
            )
        except Exception as exc:
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": self._cancel_event.is_set(),
                    "message_zh": f"安装启动失败：{exc}",
                    "status": voicelab_runtime_status(self._runtime_dir),
                }
            )


class _PingWorker(QThread):
    completed = Signal(object)

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        protocol: LLMProtocol,
        model: str,
        provider_id: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_url = base_url
        self._api_key = api_key
        self._protocol = protocol
        self._model = model
        self._provider_id = provider_id
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            result = asyncio.run(
                sniff_and_ping_llm(
                    base_url=self._base_url,
                    api_key=self._api_key,
                    protocol=self._protocol,
                    model=self._model,
                    provider_id=self._provider_id,
                )
            )
        except Exception as exc:
            safe_err = redact_secret(str(exc), self._api_key)
            safe_url = redact_secret(self._base_url, self._api_key)
            result = PingResult(
                ok=False,
                normalized_url=safe_url,
                message=f"测试失败：{safe_err}",
                error_detail=safe_err,
            )
        if not self._cancelled:
            self.completed.emit(result)


def drain_active_settings_workers(*, wait_ms: int = 1500) -> int:
    """Cooperatively cancel and wait for in-flight SettingsDialog QThread workers."""
    import time as _time

    from PySide6.QtWidgets import QApplication

    workers: list[QThread] = []
    for pool in (_ACTIVE_PING_WORKERS, _ACTIVE_VOICELAB_WORKERS):
        for w in list(pool):
            try:
                if w.isRunning():
                    workers.append(w)
            except RuntimeError:
                pool.discard(w)
    for w in workers:
        with contextlib.suppress(RuntimeError):
            if hasattr(w, "request_cancel"):
                w.request_cancel()
    deadline = _time.monotonic() + max(0, int(wait_ms)) / 1000.0
    for w in workers:
        rem = max(0, int((deadline - _time.monotonic()) * 1000))
        if w.isRunning():
            with contextlib.suppress(RuntimeError):
                w.wait(rem)
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    remaining = 0
    for pool in (_ACTIVE_PING_WORKERS, _ACTIVE_VOICELAB_WORKERS):
        for w in list(pool):
            try:
                if w.isRunning():
                    remaining += 1
                else:
                    pool.discard(w)
            except RuntimeError:
                pool.discard(w)
    return remaining


class SettingsDialog(QDialog):
    """Three-tab dialog: 大模型接入 / VTS 与 MCP / 弹幕与语音."""

    config_saved = Signal(object)
    voice_pack_changed = Signal(bool)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        initial_config: AppConfig | None = None,
        ping_handler: Callable[..., PingResult] | None = None,
        vts_controller: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._config: AppConfig = (
            initial_config.model_copy(deep=True)
            if initial_config is not None
            else repo.load_config()
        )
        self._ping_handler = ping_handler
        self._vts_controller = vts_controller
        self._ping_worker: _PingWorker | None = None
        self._voicelab_worker: _VoiceLabInstallWorker | None = None
        self._postprocess_checks: dict[str, QCheckBox] = {}
        self._danmaku_position: str = "top_right"
        self._danmaku_pos_buttons: dict[str, PushButton] = {}
        self.setWindowTitle("连接与设置")
        self.resize(720, 760)
        self._build_ui()
        self._load_values(self._config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_llm_tab(), "大模型接入")
        self.tabs.addTab(self._build_vts_mcp_tab(), "VTS 与 MCP")
        self.tabs.addTab(self._build_danmaku_voice_tab(), "弹幕与语音")

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)

        self.save_btn = PrimaryPushButton("保存设置", self)
        self.save_btn.clicked.connect(self._on_save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

    def _build_llm_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        conn_card, conn_layout = make_card(page)
        form = QFormLayout()
        form.setSpacing(10)

        self.provider_combo = QComboBox(conn_card)
        for pid, preset in LATEST_2026_PROVIDER_PRESETS.items():
            self.provider_combo.addItem(preset.display_name, pid)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("服务商", self.provider_combo)

        self.protocol_combo = QComboBox(conn_card)
        for proto, label in _PROTOCOL_LABELS:
            self.protocol_combo.addItem(label, proto.value)
        self.protocol_combo.currentIndexChanged.connect(self._update_url_preview)
        form.addRow("接口协议", self.protocol_combo)

        self.base_url_edit = QLineEdit(conn_card)
        self.base_url_edit.setPlaceholderText("例如：https://api.deepseek.com/v1")
        self.base_url_edit.textChanged.connect(self._update_url_preview)
        form.addRow("接口地址", self.base_url_edit)

        self.normalized_hint = QLabel("", conn_card)
        self.normalized_hint.setWordWrap(True)
        self.normalized_hint.setStyleSheet(MUTED_TEXT_STYLE)
        form.addRow("", self.normalized_hint)

        self.api_key_edit = QLineEdit(conn_card)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("填入 API Key（本地 Ollama 可留空）")
        form.addRow("API Key", self.api_key_edit)

        self.chat_model_combo = QComboBox(conn_card)
        self.chat_model_combo.setEditable(True)
        form.addRow("对话模型", self.chat_model_combo)

        conn_layout.addLayout(form)

        ping_row = QHBoxLayout()
        self.test_btn = PushButton("测试连接", conn_card)
        self.test_btn.clicked.connect(self._on_test_connection)
        ping_row.addWidget(self.test_btn)

        self.ping_status_label = QLabel("尚未测试", conn_card)
        self.ping_status_label.setWordWrap(True)
        self.ping_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        ping_row.addWidget(self.ping_status_label, 1)
        conn_layout.addLayout(ping_row)
        layout.addWidget(conn_card)

        # Per-task Thinking Effort selectors
        effort_card, effort_layout = make_card(page)
        effort_form = QFormLayout()
        effort_form.setSpacing(8)

        self.chat_effort_combo = self._make_effort_combo(effort_card)
        self.role_effort_combo = self._make_effort_combo(effort_card)
        self.consol_effort_combo = self._make_effort_combo(effort_card)
        effort_form.addRow("日常对话思考强度", self.chat_effort_combo)
        effort_form.addRow("人设与资料思考强度", self.role_effort_combo)
        effort_form.addRow("记忆整理思考强度", self.consol_effort_combo)

        self.reuse_chat_checkbox = QCheckBox("所有任务默认复用对话模型", effort_card)
        effort_layout.addLayout(effort_form)
        effort_layout.addWidget(self.reuse_chat_checkbox)
        layout.addWidget(effort_card)

        self.agent_guide_card = AgentGuideCard(self.repo, page, compact=True)
        layout.addWidget(self.agent_guide_card)
        layout.addStretch(1)
        return page

    def _make_effort_combo(self, parent: QWidget) -> QComboBox:
        combo = QComboBox(parent)
        for effort, label in _EFFORT_LABELS:
            combo.addItem(label, effort.value)
        return combo

    def _build_vts_mcp_tab(self) -> QWidget:
        page = QWidget(self.tabs)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        vts_card, vts_layout = make_card(page)
        vts_form = QFormLayout()
        vts_form.setSpacing(8)
        self.vts_host_edit = QLineEdit(vts_card)
        self.vts_port_spin = QSpinBox(vts_card)
        self.vts_port_spin.setRange(1, 65535)
        self.vts_plugin_edit = QLineEdit(vts_card)
        self.vts_profile_combo = QComboBox(vts_card)
        self.vts_profile_combo.addItem("模拟 iOS（默认）", "ios")
        self.vts_profile_combo.addItem("模拟 VBridger", "vbridger")
        self.vts_profile_hint = QLabel(
            "默认模拟 iOS 面捕；若模型绑定了 VBridger 口型参数，"
            "可切换为模拟 VBridger，不会修改原模型配置。",
            vts_card,
        )
        self.vts_profile_hint.setWordWrap(True)
        self.vts_profile_hint.setStyleSheet(MUTED_TEXT_STYLE)
        self.vts_reconnect_cb = QCheckBox("断开后自动重连", vts_card)
        vts_form.addRow("VTS 地址", self.vts_host_edit)
        vts_form.addRow("VTS 端口", self.vts_port_spin)
        vts_form.addRow("插件名称", self.vts_plugin_edit)
        vts_form.addRow("面捕模拟模式", self.vts_profile_combo)
        vts_layout.addLayout(vts_form)
        vts_layout.addWidget(self.vts_profile_hint)
        vts_layout.addWidget(self.vts_reconnect_cb)
        layout.addWidget(vts_card)

        mcp_card, mcp_layout = make_card(page)
        mcp_form = QFormLayout()
        mcp_form.setSpacing(8)
        self.mcp_enabled_cb = QCheckBox("启用外部 MCP 接入", mcp_card)
        self.mcp_transport_combo = QComboBox(mcp_card)
        for mode in ("stdio", "sse", "streamable-http"):
            self.mcp_transport_combo.addItem(mode, mode)
        self.mcp_host_edit = QLineEdit(mcp_card)
        self.mcp_port_spin = QSpinBox(mcp_card)
        self.mcp_port_spin.setRange(1, 65535)
        mcp_layout.addWidget(self.mcp_enabled_cb)
        mcp_form.addRow("传输方式", self.mcp_transport_combo)
        mcp_form.addRow("监听地址", self.mcp_host_edit)
        mcp_form.addRow("监听端口", self.mcp_port_spin)
        mcp_layout.addLayout(mcp_form)
        layout.addWidget(mcp_card)

        audio_card, audio_layout = make_card(page)
        audio_form = QFormLayout()
        audio_form.setSpacing(8)
        self.audio_device_combo = QComboBox(audio_card)
        self._populate_audio_devices()
        self.mic_device_combo = QComboBox(audio_card)
        self._populate_input_devices()
        self.echo_cooldown_spin = QSpinBox(audio_card)
        self.echo_cooldown_spin.setRange(0, 5000)
        self.echo_cooldown_spin.setSingleStep(50)
        self.echo_cooldown_spin.setSuffix(" 毫秒")
        self.echo_cooldown_spin.setValue(350)
        self.barge_in_checkbox = QCheckBox("允许主播说话时打断播放", audio_card)
        self.subtitle_port_spin = QSpinBox(audio_card)
        self.subtitle_port_spin.setRange(1024, 65535)
        self.subtitle_port_spin.setValue(8765)
        audio_form.addRow("语音输出设备", self.audio_device_combo)
        audio_form.addRow("麦克风输入设备", self.mic_device_combo)
        audio_form.addRow("回声冷却时间", self.echo_cooldown_spin)
        audio_form.addRow("OBS 字幕端口", self.subtitle_port_spin)
        audio_layout.addLayout(audio_form)
        audio_layout.addWidget(self.barge_in_checkbox)
        self.voice_pack_panel = VoicePackPanel(self.repo, audio_card, show_badges=True)
        self.voice_pack_panel.download_finished.connect(self.voice_pack_changed.emit)
        audio_layout.addWidget(self.voice_pack_panel)
        layout.addWidget(audio_card)
        layout.addStretch(1)
        return page

    def _populate_audio_devices(self, selected_device: str = "") -> None:
        self.audio_device_combo.clear()
        self.audio_device_combo.addItem("跟随系统默认", "")
        seen: set[str] = {""}
        try:
            devices = list_output_devices()
        except Exception:
            devices = []
        for dev in devices:
            label = f"{dev.name}（虚拟声卡）" if dev.is_virtual_cable else dev.name
            self.audio_device_combo.addItem(label, dev.name)
            seen.add(dev.name)
        if selected_device and selected_device not in seen:
            self.audio_device_combo.addItem(selected_device, selected_device)

    def _populate_input_devices(self, selected_device: str = "") -> None:
        self.mic_device_combo.clear()
        self.mic_device_combo.addItem("默认", "")
        seen: set[str] = {""}
        try:
            devices = list_input_devices()
        except Exception:
            devices = []
        for dev in devices:
            name = str(dev.get("name", "")).strip()
            if not name or name in seen:
                continue
            label = f"{name}（系统默认）" if dev.get("is_default") else name
            self.mic_device_combo.addItem(label, name)
            seen.add(name)
        if selected_device and selected_device not in seen:
            self.mic_device_combo.addItem(selected_device, selected_device)

    def _build_danmaku_voice_tab(self) -> QWidget:
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        page = QWidget(scroll)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        dm_card, dm_layout = make_card(page)
        dm_title = QLabel("弹幕接入（B站 / 抖音）", dm_card)
        dm_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        dm_layout.addWidget(dm_title)

        dm_form = QFormLayout()
        dm_form.setSpacing(8)

        self.dm_enabled_cb = QCheckBox("启用弹幕接入", dm_card)
        dm_form.addRow("", self.dm_enabled_cb)

        self.bili_enabled_cb = QCheckBox("启用 B站 直播间弹幕", dm_card)
        dm_form.addRow("B站", self.bili_enabled_cb)

        self.bili_mode_combo = QComboBox(dm_card)
        self.bili_mode_combo.addItem("网页协议（免密）", "web")
        self.bili_mode_combo.addItem("开放平台官方模式", "open_live")
        dm_form.addRow("B站 接入方式", self.bili_mode_combo)

        self.bili_room_id_spin = QSpinBox(dm_card)
        self.bili_room_id_spin.setRange(0, 2_147_483_647)
        dm_form.addRow("B站 房间号", self.bili_room_id_spin)

        self.bili_app_id_edit = QLineEdit(dm_card)
        self.bili_app_id_edit.setPlaceholderText("开放平台 App ID（数字）")
        dm_form.addRow("开放平台 App ID", self.bili_app_id_edit)

        self.bili_access_key_id_edit = QLineEdit(dm_card)
        self.bili_access_key_id_edit.setPlaceholderText("Access Key ID")
        dm_form.addRow("Access Key ID", self.bili_access_key_id_edit)

        self.bili_access_key_secret_edit = QLineEdit(dm_card)
        self.bili_access_key_secret_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.bili_access_key_secret_edit.setPlaceholderText(
            "Access Key Secret（保存于本地配置文件）"
        )
        dm_form.addRow("Access Key Secret", self.bili_access_key_secret_edit)

        self.bili_auth_code_edit = QLineEdit(dm_card)
        self.bili_auth_code_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.bili_auth_code_edit.setPlaceholderText("主播身份码（Auth Code）")
        dm_form.addRow("身份码", self.bili_auth_code_edit)

        self.douyin_enabled_cb = QCheckBox("启用抖音直播间弹幕", dm_card)
        dm_form.addRow("抖音", self.douyin_enabled_cb)

        self.douyin_mode_combo = QComboBox(dm_card)
        self.douyin_mode_combo.addItem("本地转发服务（WS）", "relay_ws")
        self.douyin_mode_combo.addItem("浏览器只读桥接（CDP）", "cdp_bridge")
        dm_form.addRow("抖音接入方式", self.douyin_mode_combo)

        self.douyin_ws_url_edit = QLineEdit(dm_card)
        self.douyin_ws_url_edit.setPlaceholderText("ws://127.0.0.1:9527")
        dm_form.addRow("抖音转发地址", self.douyin_ws_url_edit)

        self.douyin_cdp_url_edit = QLineEdit(dm_card)
        self.douyin_cdp_url_edit.setPlaceholderText("http://127.0.0.1:9222")
        dm_form.addRow("浏览器调试地址", self.douyin_cdp_url_edit)

        self.dm_blocked_words_edit = QLineEdit(dm_card)
        self.dm_blocked_words_edit.setPlaceholderText("多个屏蔽词用逗号分隔，例如：广告, 加微")
        dm_form.addRow("弹幕屏蔽词", self.dm_blocked_words_edit)

        self.dm_idle_heartbeat_spin = QDoubleSpinBox(dm_card)
        self.dm_idle_heartbeat_spin.setRange(0.0, 600.0)
        self.dm_idle_heartbeat_spin.setSingleStep(5.0)
        self.dm_idle_heartbeat_spin.setSuffix(" 秒（0 为关闭）")
        dm_form.addRow("冷场暖场间隔", self.dm_idle_heartbeat_spin)

        dm_layout.addLayout(dm_form)

        # 3x3 global danmaku position selector with live avatar look-at preview
        pos_row = QHBoxLayout()
        pos_row.setSpacing(12)
        pos_info = QVBoxLayout()
        pos_info.setSpacing(4)
        pos_title = QLabel("弹幕位置（眼神看向）", dm_card)
        pos_title.setStyleSheet("font-weight: 600; font-size: 12px; color: #111827;")
        pos_hint = QLabel("收到弹幕时主播会立刻转头看向该区域；点击格子可实时预览。", dm_card)
        pos_hint.setWordWrap(True)
        pos_hint.setStyleSheet(MUTED_TEXT_STYLE)
        pos_info.addWidget(pos_title)
        pos_info.addWidget(pos_hint)
        pos_info.addStretch(1)
        pos_row.addLayout(pos_info, 1)

        grid = QGridLayout()
        grid.setSpacing(6)
        self._danmaku_pos_group = QButtonGroup(dm_card)
        self._danmaku_pos_group.setExclusive(True)
        for pos_key, pos_label, r_idx, c_idx in _DANMAKU_POSITION_GRID:
            btn = PushButton(pos_label, dm_card)
            btn.setCheckable(True)
            btn.setFixedWidth(68)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.clicked.connect(
                lambda checked=False, key=pos_key: self._on_danmaku_position_clicked(key)
            )
            self._danmaku_pos_group.addButton(btn)
            self._danmaku_pos_buttons[pos_key] = btn
            grid.addWidget(btn, r_idx, c_idx)
        pos_row.addLayout(grid)
        dm_layout.addLayout(pos_row)

        layout.addWidget(dm_card)

        # Unified 3-tier Voice Engine card (OpenVoice V2 + MeloTTS low tier)
        tts_card, tts_layout = make_card(page)
        tts_title = QLabel("语音引擎与档位", tts_card)
        tts_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        tts_layout.addWidget(tts_title)

        tts_form = QFormLayout()
        tts_form.setSpacing(8)

        self.tts_tier_combo = QComboBox(tts_card)
        for tier_key in TTS_TIER_ORDER:
            caps = TTS_CAPABILITIES[tier_key]
            suffix = "（默认）" if tier_key == "low" else ""
            self.tts_tier_combo.addItem(f"{caps.label_zh}{suffix}", tier_key)
        tts_form.addRow("语音档位", self.tts_tier_combo)

        self.tts_language_combo = QComboBox(tts_card)
        for lang_code, label in _TTS_LANGUAGE_LABELS:
            self.tts_language_combo.addItem(label, lang_code)
        tts_form.addRow("输出语言", self.tts_language_combo)

        self.tts_speed_mult_spin = QDoubleSpinBox(tts_card)
        self.tts_speed_mult_spin.setRange(0.50, 2.00)
        self.tts_speed_mult_spin.setSingleStep(0.05)
        self.tts_speed_mult_spin.setDecimals(2)
        self.tts_speed_mult_spin.setValue(1.00)
        tts_form.addRow("默认语速倍率", self.tts_speed_mult_spin)

        speed_hint = QLabel(
            "底层乘数：模型传 1.0 → 实际按此倍率合成。"
            "中档 / 高档将在后续版本接入（当前回退低档）。",
            tts_card,
        )
        speed_hint.setWordWrap(True)
        speed_hint.setStyleSheet(MUTED_TEXT_STYLE)
        tts_form.addRow("", speed_hint)
        tts_layout.addLayout(tts_form)

        pp_title = QLabel("输出后处理（纯 NumPy 5 阶段）", tts_card)
        pp_title.setStyleSheet("font-weight: 600; font-size: 12px; color: #374151;")
        tts_layout.addWidget(pp_title)
        pp_grid = QGridLayout()
        pp_grid.setSpacing(6)
        for idx, (key, label) in enumerate(_POSTPROCESS_LABELS):
            cb = QCheckBox(label, tts_card)
            cb.setChecked(True)
            self._postprocess_checks[key] = cb
            pp_grid.addWidget(cb, idx // 3, idx % 3)
        tts_layout.addLayout(pp_grid)

        vl_row = QHBoxLayout()
        vl_row.setSpacing(8)
        self.voicelab_status_badge = QLabel("低档语音引擎：尚未安装", tts_card)
        self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
        vl_row.addWidget(self.voicelab_status_badge)
        vl_row.addStretch(1)

        self.voicelab_install_btn = PrimaryPushButton(
            "一键安装 / 检查 OpenVoice V2",
            tts_card,
        )
        self.voicelab_install_btn.clicked.connect(self._on_voicelab_install_clicked)
        vl_row.addWidget(self.voicelab_install_btn)

        self.voicelab_cancel_btn = PushButton("取消安装", tts_card)
        self.voicelab_cancel_btn.clicked.connect(self._on_voicelab_cancel_clicked)
        self.voicelab_cancel_btn.setVisible(False)
        vl_row.addWidget(self.voicelab_cancel_btn)
        tts_layout.addLayout(vl_row)

        self.voicelab_progress_label = QLabel("", tts_card)
        self.voicelab_progress_label.setWordWrap(True)
        self.voicelab_progress_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.voicelab_progress_label.setVisible(False)
        tts_layout.addWidget(self.voicelab_progress_label)

        self.voicelab_progress_bar = QProgressBar(tts_card)
        self.voicelab_progress_bar.setRange(0, 100)
        self.voicelab_progress_bar.setValue(0)
        self.voicelab_progress_bar.setTextVisible(False)
        self.voicelab_progress_bar.setFixedHeight(8)
        self.voicelab_progress_bar.setVisible(False)
        tts_layout.addWidget(self.voicelab_progress_bar)

        vl_license = QLabel(
            "许可说明：OpenVoice V2 预训练权重（myshell-ai/OpenVoiceV2）仅限非商用；"
            "运行在当前统一的 Python 3.11.9 环境中，不随 Lite 安装包捆绑。",
            tts_card,
        )
        vl_license.setWordWrap(True)
        vl_license.setStyleSheet(MUTED_TEXT_STYLE)
        tts_layout.addWidget(vl_license)
        layout.addWidget(tts_card)

        card, card_layout = make_card(page)
        form = QFormLayout()
        form.setSpacing(10)

        self.data_dir_edit = QLineEdit(card)
        self.data_dir_edit.setReadOnly(True)
        form.addRow("数据目录", self.data_dir_edit)

        self.log_level_combo = QComboBox(card)
        for lvl in ("INFO", "DEBUG", "WARNING", "ERROR"):
            self.log_level_combo.addItem(lvl, lvl)
        form.addRow("日志级别", self.log_level_combo)

        hint = QLabel(
            "语音输出设备、麦克风与 OBS 字幕端口请到「VTS 与 MCP」页签调整。",
            card,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(MUTED_TEXT_STYLE)
        card_layout.addLayout(form)
        card_layout.addWidget(hint)
        layout.addWidget(card)
        layout.addStretch(1)

        scroll.setWidget(page)
        return scroll

    def _load_values(self, cfg: AppConfig) -> None:
        p_idx = self.provider_combo.findData(cfg.llm.provider_id)
        if p_idx >= 0:
            self.provider_combo.blockSignals(True)
            self.provider_combo.setCurrentIndex(p_idx)
            self.provider_combo.blockSignals(False)

        self._populate_models_for_provider(cfg.llm.provider_id)
        proto_idx = self.protocol_combo.findData(cfg.llm.protocol.value)
        if proto_idx >= 0:
            self.protocol_combo.setCurrentIndex(proto_idx)

        self.base_url_edit.setText(cfg.llm.base_url)
        self.api_key_edit.setText(cfg.llm.api_key)
        self.chat_model_combo.setCurrentText(cfg.llm.chat.model)

        self._set_combo_data(self.chat_effort_combo, cfg.llm.chat.thinking_effort.value)
        self._set_combo_data(self.role_effort_combo, cfg.llm.role_and_ingest.thinking_effort.value)
        self._set_combo_data(self.consol_effort_combo, cfg.llm.consolidation.thinking_effort.value)
        self.reuse_chat_checkbox.setChecked(cfg.llm.reuse_chat_model)

        self.vts_host_edit.setText(cfg.vts.host)
        self.vts_port_spin.setValue(cfg.vts.port)
        self.vts_plugin_edit.setText(cfg.vts.plugin_name)
        self._set_combo_data(self.vts_profile_combo, cfg.vts.tracking_profile)
        self.vts_reconnect_cb.setChecked(cfg.vts.auto_reconnect)

        self.mcp_enabled_cb.setChecked(cfg.mcp.enabled)
        self._set_combo_data(self.mcp_transport_combo, cfg.mcp.transport)
        self.mcp_host_edit.setText(cfg.mcp.host)
        self.mcp_port_spin.setValue(cfg.mcp.port)

        self._populate_audio_devices(cfg.audio.output_device)
        self._set_combo_data(self.audio_device_combo, cfg.audio.output_device)
        self._populate_input_devices(cfg.audio.input_device)
        self._set_combo_data(self.mic_device_combo, cfg.audio.input_device)
        self.echo_cooldown_spin.setValue(max(0, min(5000, int(cfg.audio.echo_cooldown_ms))))
        self.barge_in_checkbox.setChecked(bool(cfg.audio.barge_in_enabled))
        self.subtitle_port_spin.setValue(max(1024, min(65535, int(cfg.audio.subtitle_port))))

        self.data_dir_edit.setText(str(self.repo.base_dir.resolve()))
        self._set_combo_data(self.log_level_combo, cfg.log_level)
        self.voice_pack_panel.refresh_state()

        dm = cfg.danmaku
        self.dm_enabled_cb.setChecked(bool(dm.enabled))
        self.bili_enabled_cb.setChecked(bool(dm.bilibili_enabled))
        self._set_combo_data(self.bili_mode_combo, dm.bilibili_mode)
        self.bili_room_id_spin.setValue(max(0, min(2_147_483_647, int(dm.bilibili_room_id))))
        self.bili_app_id_edit.setText(str(dm.bilibili_app_id) if dm.bilibili_app_id else "")
        self.bili_access_key_id_edit.setText(dm.bilibili_access_key_id)
        self.bili_access_key_secret_edit.setText(dm.bilibili_access_key_secret)
        self.bili_auth_code_edit.setText(dm.bilibili_auth_code)
        self.douyin_enabled_cb.setChecked(bool(dm.douyin_enabled))
        self._set_combo_data(self.douyin_mode_combo, dm.douyin_mode)
        self.douyin_ws_url_edit.setText(dm.douyin_ws_url)
        self.douyin_cdp_url_edit.setText(dm.douyin_cdp_http_url)
        self.dm_blocked_words_edit.setText(", ".join(dm.blocked_words))
        self.dm_idle_heartbeat_spin.setValue(max(0.0, min(600.0, float(dm.idle_heartbeat_seconds))))
        self._set_danmaku_position_ui(str(getattr(dm, "danmaku_position", "top_right")))

        self._set_combo_data(self.tts_tier_combo, str(getattr(cfg.audio, "tts_tier", "low")))
        self._set_combo_data(
            self.tts_language_combo, str(getattr(cfg.audio, "tts_language", "ZH"))
        )
        self.tts_speed_mult_spin.setValue(
            max(0.50, min(2.00, float(getattr(cfg.audio, "tts_speed_multiplier", 1.00))))
        )
        pp_cfg = getattr(cfg.audio, "tts_postprocess", None) or DEFAULT_POSTPROCESS_OPTIONS
        for key, cb in self._postprocess_checks.items():
            cb.setChecked(bool(pp_cfg.get(key, True)))
        self._refresh_voicelab_status(cfg.audio.tts_runtime_dir)
        self._update_url_preview()

    def _set_danmaku_position_ui(self, position: str) -> None:
        key = position if position in self._danmaku_pos_buttons else "top_right"
        self._danmaku_position = key
        for btn_key, btn in self._danmaku_pos_buttons.items():
            btn.setChecked(btn_key == key)

    def _on_danmaku_position_clicked(self, pos_key: str) -> None:
        self._set_danmaku_position_ui(pos_key)
        ctrl = self._vts_controller
        if ctrl is None:
            return
        if pos_key == "off":
            clear_fn = getattr(ctrl, "clear_attention_gaze", None)
            if callable(clear_fn):
                clear_fn()
        else:
            set_fn = getattr(ctrl, "set_attention_gaze", None)
            if callable(set_fn):
                set_fn(pos_key)

    def _refresh_voicelab_status(self, runtime_dir: str | None = None) -> dict[str, Any]:
        target = (
            runtime_dir if runtime_dir is not None else self._config.audio.tts_runtime_dir
        )
        try:
            status = voicelab_runtime_status(target)
        except Exception:
            status = {"ready": False}
        ready = bool(status.get("ready"))
        if ready:
            self.voicelab_status_badge.setText("低档语音引擎：已就绪")
            self.voicelab_status_badge.setStyleSheet(READY_BADGE_STYLE)
            self.voicelab_install_btn.setText("重新检查 / 修复")
        else:
            self.voicelab_status_badge.setText("低档语音引擎：尚未安装")
            self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
            self.voicelab_install_btn.setText("一键安装 / 检查 OpenVoice V2")
        return status

    def _on_voicelab_install_clicked(self) -> None:
        confirmed = ask_confirm(
            self,
            "安装 OpenVoice V2 + MeloTTS 低档语音引擎",
            "即将在当前统一的 Python 3.11.9 环境中安装 OpenVoice V2 + MeloTTS "
            "（含 UniDic 词典、NLTK 数据与 OpenVoice V2 中/英/日权重，总下载量较大）。\n\n"
            "许可声明：OpenVoice V2 预训练权重（myshell-ai/OpenVoiceV2）仅限非商用。\n"
            "如需商业直播或商用分发，请取消。\n\n"
            "确定要开始安装或检查吗？",
            confirm_text="同意并安装",
            cancel_text="取消",
        )
        if not confirmed:
            return
        self._start_voicelab_install()

    def _start_voicelab_install(self) -> None:
        self._stop_voicelab_worker()
        cancel_event = threading.Event()
        self.voicelab_install_btn.setEnabled(False)
        self.voicelab_cancel_btn.setVisible(True)
        self.voicelab_cancel_btn.setEnabled(True)
        self.voicelab_progress_bar.setValue(0)
        self.voicelab_progress_bar.setVisible(True)
        self.voicelab_progress_label.setText("正在启动统一 Python 3.11.9 安装脚本…")
        self.voicelab_progress_label.setVisible(True)
        from openvts_live.storage.runtime_paths import resolve_console_python_exe

        raw_rt = str(self._config.audio.tts_runtime_dir or "").strip()
        runtime_dir = (
            str(Path(raw_rt).expanduser().resolve()) if raw_rt else raw_rt
        )
        worker = _VoiceLabInstallWorker(
            runtime_dir=runtime_dir,
            python_exe=resolve_console_python_exe(sys.executable),
            cancel_event=cancel_event,
            parent=None,
        )
        _ACTIVE_VOICELAB_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_VOICELAB_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_voicelab_progress)
        worker.completed.connect(self._on_voicelab_completed)
        self._voicelab_worker = worker
        worker.start()

    def _on_voicelab_cancel_clicked(self) -> None:
        if self._voicelab_worker is not None:
            self.voicelab_cancel_btn.setEnabled(False)
            self.voicelab_progress_label.setText("正在取消安装…")
            self._voicelab_worker.request_cancel()

    def _on_voicelab_progress(self, pct: int, message: str) -> None:
        if pct >= 0:
            self.voicelab_progress_bar.setValue(min(100, pct))
        if message:
            self.voicelab_progress_label.setText(message)

    def _on_voicelab_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        self._voicelab_worker = None
        self.voicelab_install_btn.setEnabled(True)
        self.voicelab_cancel_btn.setVisible(False)
        self.voicelab_progress_bar.setVisible(False)
        status = self._refresh_voicelab_status()
        if data.get("success") or status.get("ready"):
            self.voicelab_progress_label.setText(
                "OpenVoice V2 + MeloTTS 已就绪，保存设置后立即生效。"
            )
            self.voice_pack_changed.emit(True)
            InfoBar.success(
                title="安装完成",
                content="低档语音引擎（OpenVoice V2 + MeloTTS）已就绪。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
        else:
            msg = "已取消安装。" if data.get("cancelled") else str(
                data.get("message_zh") or "安装失败，请检查网络后重试。"
            )
            self.voicelab_progress_label.setText(msg)

    def _stop_voicelab_worker(self) -> None:
        worker = self._voicelab_worker
        self._voicelab_worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.progress.disconnect(self._on_voicelab_progress)
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_voicelab_completed)
        if worker.isRunning():
            worker.wait(800)
            if worker.isRunning():
                worker.setParent(None)
                _ACTIVE_VOICELAB_WORKERS.add(worker)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _populate_models_for_provider(self, provider_id: str) -> None:
        preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
        self.chat_model_combo.clear()
        if preset:
            self.chat_model_combo.addItems(preset.models)

    def _on_provider_changed(self) -> None:
        provider_id = str(self.provider_combo.currentData())
        preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
        if preset is None:
            return
        self._populate_models_for_provider(provider_id)
        self._set_combo_data(self.protocol_combo, preset.protocol.value)
        if preset.base_url:
            self.base_url_edit.setText(preset.base_url)
        if preset.models:
            self.chat_model_combo.setCurrentText(preset.models[0])
        self._update_url_preview()

    def _current_protocol(self) -> LLMProtocol:
        return LLMProtocol(str(self.protocol_combo.currentData()))

    def _update_url_preview(self) -> None:
        raw = self.base_url_edit.text().strip()
        if not raw:
            self.normalized_hint.setText("")
            return
        normalized, note = normalize_endpoint_url(
            raw,
            self._current_protocol(),
            str(self.provider_combo.currentData()),
        )
        if note:
            self.normalized_hint.setText(f"将自动规范为：{normalized}（{note}）")
        else:
            self.normalized_hint.setText(f"实际请求地址：{normalized}")

    def _on_test_connection(self) -> None:
        raw_url = self.base_url_edit.text().strip()
        api_key = self.api_key_edit.text().strip()
        protocol = self._current_protocol()
        model = self.chat_model_combo.currentText().strip()
        provider_id = str(self.provider_combo.currentData())

        if self._ping_handler is not None:
            result = self._ping_handler(
                base_url=raw_url,
                api_key=api_key,
                protocol=protocol,
                model=model,
                provider_id=provider_id,
            )
            self._apply_ping_result(result)
            return

        self._stop_ping_worker()
        self.test_btn.setEnabled(False)
        self.ping_status_label.setText("正在测试连接...")
        self.ping_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        worker = _PingWorker(
            base_url=raw_url,
            api_key=api_key,
            protocol=protocol,
            model=model,
            provider_id=provider_id,
            parent=None,
        )
        _ACTIVE_PING_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PING_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(self._apply_ping_result)
        self._ping_worker = worker
        worker.start()

    def _stop_ping_worker(self) -> None:
        worker = self._ping_worker
        self._ping_worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._apply_ping_result)
        if worker.isRunning():
            worker.wait(500)
            if worker.isRunning():
                worker.setParent(None)
                _ACTIVE_PING_WORKERS.add(worker)

    def done(self, result: int) -> None:
        self._stop_ping_worker()
        self._stop_voicelab_worker()
        self.voice_pack_panel.shutdown_worker()
        if result != int(QDialog.DialogCode.Accepted) and self._vts_controller is not None:
            clear_fn = getattr(self._vts_controller, "clear_attention_gaze", None)
            if callable(clear_fn):
                clear_fn()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_ping_worker()
        self._stop_voicelab_worker()
        self.voice_pack_panel.shutdown_worker()
        if self._vts_controller is not None:
            clear_fn = getattr(self._vts_controller, "clear_attention_gaze", None)
            if callable(clear_fn):
                clear_fn()
        super().closeEvent(event)

    def _apply_ping_result(self, result: PingResult) -> None:
        self.test_btn.setEnabled(True)
        if result.ok:
            current = self.base_url_edit.text().strip()
            candidate = result.normalized_url or ""
            if "[REDACTED]" in candidate:
                # Never write redacted secrets back into the editable URL field;
                # normalize the user's real URL locally instead.
                candidate, _ = normalize_endpoint_url(
                    current,
                    self._current_protocol(),
                    str(self.provider_combo.currentData()),
                )
            if candidate and candidate != current:
                self.base_url_edit.setText(candidate)
            self.ping_status_label.setText(result.message)
            self.ping_status_label.setStyleSheet(
                "color: #047857; font-size: 12px; font-weight: 600;"
            )
        else:
            self.ping_status_label.setText(result.message)
            self.ping_status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")

    def build_config(self) -> AppConfig:
        cfg = self.repo.load_config()
        provider_id = str(self.provider_combo.currentData())
        protocol = self._current_protocol()
        normalized_url, _ = normalize_endpoint_url(
            self.base_url_edit.text().strip(),
            protocol,
            provider_id,
        )
        chat_model = self.chat_model_combo.currentText().strip()

        cfg.llm.provider_id = provider_id
        cfg.llm.protocol = protocol
        cfg.llm.base_url = normalized_url
        cfg.llm.api_key = self.api_key_edit.text().strip()
        cfg.llm.chat.model = chat_model
        cfg.llm.chat.thinking_effort = ThinkingEffort(str(self.chat_effort_combo.currentData()))
        cfg.llm.role_and_ingest.thinking_effort = ThinkingEffort(
            str(self.role_effort_combo.currentData())
        )
        cfg.llm.consolidation.thinking_effort = ThinkingEffort(
            str(self.consol_effort_combo.currentData())
        )
        cfg.llm.reuse_chat_model = self.reuse_chat_checkbox.isChecked()
        if cfg.llm.reuse_chat_model:
            cfg.llm.role_and_ingest.model = chat_model
            cfg.llm.consolidation.model = chat_model

        cfg.vts.host = self.vts_host_edit.text().strip() or "127.0.0.1"
        cfg.vts.port = self.vts_port_spin.value()
        cfg.vts.plugin_name = self.vts_plugin_edit.text().strip() or "OpenVTS-Live"
        cfg.vts.tracking_profile = str(self.vts_profile_combo.currentData())  # type: ignore[assignment]
        cfg.vts.auto_reconnect = self.vts_reconnect_cb.isChecked()

        cfg.mcp.enabled = self.mcp_enabled_cb.isChecked()
        cfg.mcp.transport = str(self.mcp_transport_combo.currentData())  # type: ignore[assignment]
        cfg.mcp.host = self.mcp_host_edit.text().strip() or "127.0.0.1"
        cfg.mcp.port = self.mcp_port_spin.value()

        cfg.audio.output_device = str(self.audio_device_combo.currentData() or "")
        cfg.audio.input_device = str(self.mic_device_combo.currentData() or "")
        cfg.audio.echo_cooldown_ms = self.echo_cooldown_spin.value()
        cfg.audio.barge_in_enabled = self.barge_in_checkbox.isChecked()
        cfg.audio.subtitle_port = self.subtitle_port_spin.value()
        cfg.audio.tts_tier = str(self.tts_tier_combo.currentData() or "low")  # type: ignore[assignment]
        cfg.audio.tts_language = str(self.tts_language_combo.currentData() or "ZH")  # type: ignore[assignment]
        cfg.audio.tts_speed_multiplier = round(float(self.tts_speed_mult_spin.value()), 2)
        cfg.audio.tts_postprocess = {
            key: self._postprocess_checks[key].isChecked() for key in STAGE_ORDER
        }

        raw_app_id = self.bili_app_id_edit.text().strip()
        try:
            app_id = max(0, int(raw_app_id)) if raw_app_id else 0
        except ValueError:
            app_id = 0
        raw_blocked = self.dm_blocked_words_edit.text()
        blocked_words = [w.strip() for w in re.split(r"[,，\n]+", raw_blocked) if w.strip()]

        cfg.danmaku.enabled = self.dm_enabled_cb.isChecked()
        cfg.danmaku.bilibili_enabled = self.bili_enabled_cb.isChecked()
        cfg.danmaku.bilibili_mode = str(self.bili_mode_combo.currentData())  # type: ignore[assignment]
        cfg.danmaku.bilibili_room_id = self.bili_room_id_spin.value()
        cfg.danmaku.bilibili_app_id = app_id
        cfg.danmaku.bilibili_access_key_id = self.bili_access_key_id_edit.text().strip()
        cfg.danmaku.bilibili_access_key_secret = self.bili_access_key_secret_edit.text().strip()
        cfg.danmaku.bilibili_auth_code = self.bili_auth_code_edit.text().strip()
        cfg.danmaku.douyin_enabled = self.douyin_enabled_cb.isChecked()
        cfg.danmaku.douyin_mode = str(self.douyin_mode_combo.currentData())  # type: ignore[assignment]
        cfg.danmaku.douyin_ws_url = self.douyin_ws_url_edit.text().strip() or "ws://127.0.0.1:9527"
        cfg.danmaku.douyin_cdp_http_url = (
            self.douyin_cdp_url_edit.text().strip() or "http://127.0.0.1:9222"
        )
        cfg.danmaku.blocked_words = blocked_words
        cfg.danmaku.idle_heartbeat_seconds = float(self.dm_idle_heartbeat_spin.value())
        cfg.danmaku.danmaku_position = self._danmaku_position  # type: ignore[assignment]

        cfg.log_level = str(self.log_level_combo.currentData())
        return cfg

    def _on_save(self) -> None:
        cfg = self.build_config()
        self.repo.save_config(cfg)
        self.config_saved.emit(cfg)
        InfoBar.success(
            title="已保存",
            content="连接与设置已更新。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        self.accept()


__all__ = ["SettingsDialog", "drain_active_settings_workers"]
