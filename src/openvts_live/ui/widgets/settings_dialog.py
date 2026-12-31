"""Three-tab connection and settings dialog with 2026 LLM provider presets."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import QMetaMethod, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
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
    QMessageBox,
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
from openvts_live.storage.indextts25_assets import (
    INDEXTTS25_LICENSE_NOTICE_ZH,
    diagnose_indextts25_private_deps,
    indextts25_runtime_status,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt.capture import list_input_devices
from openvts_live.tts.capabilities import TTS_CAPABILITIES, TTS_TIER_ORDER
from openvts_live.tts.playback import list_output_devices
from openvts_live.tts.postprocess import DEFAULT_POSTPROCESS_OPTIONS, STAGE_ORDER
from openvts_live.ui.theme import (
    APP_BRAND_NAME,
    APP_HOMEPAGE_URL,
    APP_LEGACY_NAME,
    APP_POSITIONING_ZH,
    APP_REPO_URL,
    APP_TAGLINE_EN,
    APP_TAGLINE_ZH,
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    make_card,
)
from openvts_live.ui.voice_copy import (
    is_private_python_gate,
    voice_gate_badge_label,
    voice_gate_blocked_status,
    voice_gate_technical_detail,
    voice_gate_tooltip,
    voice_gate_user_hint,
)
from openvts_live.ui.wheel_guard import install_global_wheel_guard
from openvts_live.ui.widgets.agent_guide_card import AgentGuideCard
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.preflight_panel import (
    llm_connection_signature,
    record_llm_probe_result,
    shorten_error_reason,
)
from openvts_live.ui.widgets.voice_install_dialog import (
    _ACTIVE_VOICE_INSTALL_WORKERS,
    TIER_FRIENDLY_ZH,
    VOICE_TIER_NAMES_ZH,
    VoiceEngineInstallWorker,
    VoiceInstallProgressDialog,
    _append_log_path_hint,
    _append_voice_install_failure_log,
    _format_voicelab_install_error,
    _is_voicelab_noise_line,
    build_voice_install_confirm_copy,
    prompt_and_install_voice_engine,
)
from openvts_live.ui.widgets.voice_pack_panel import (
    MISSING_BADGE_STYLE,
    READY_BADGE_STYLE,
    VoicePackPanel,
)

logger = logging.getLogger(__name__)
_REPAIR_BADGE_SUFFIX = "文件不完整，点「重新检查 / 修复」即可"


def _set_hint(label: Any, text: str, tooltip: str = "") -> None:
    """Set a plain-Chinese hint; technical detail goes into the tooltip when supported."""
    label.setText(text)
    set_tip = getattr(label, "setToolTip", None)
    if callable(set_tip):
        set_tip(tooltip)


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
)

_POSTPROCESS_LABELS: tuple[tuple[str, str, str], ...] = (
    ("trim_silence", "自动去掉首尾空白", "静音裁剪"),
    ("dc_offset", "消除底噪偏移", "直流偏置校正"),
    ("fade", "首尾柔和淡入淡出", "淡入淡出"),
    ("normalize", "自动均衡音量", "响度归一化（-20 dBFS）"),
    ("limiter", "防止爆音", "峰值限幅（-1 dBFS）"),
)

TAB_LLM = "llm"
TAB_VTS = "vts"
TAB_VOICE = "voice"
TAB_STORAGE = "storage"
TAB_ABOUT = "about"
_TAB_NAME_TO_INDEX: dict[str, int] = {
    TAB_LLM: 0,
    "大模型": 0,
    "大模型接入": 0,
    TAB_VTS: 1,
    "vtube studio": 1,
    "vts": 1,
    TAB_VOICE: 2,
    "danmaku": 2,
    "audio": 2,
    "声音与弹幕": 2,
    "声音": 2,
    "弹幕": 2,
    TAB_STORAGE: 3,
    "存储管理": 3,
    "存储": 3,
    "storage": 3,
    TAB_ABOUT: 4,
    "关于": 4,
    "关于软件": 4,
    "about": 4,
}

# Retain unparented QThread workers until finished to avoid Qt abort on early close.
_ACTIVE_PING_WORKERS: set[_PingWorker] = set()
_ACTIVE_VOICELAB_WORKERS: set[VoiceEngineInstallWorker] = _ACTIVE_VOICE_INSTALL_WORKERS
_ACTIVE_AUDIO_WORKERS: set[_AudioDevicesWorker] = set()
_ACTIVE_STORAGE_WORKERS: set[Any] = set()
_ACTIVE_VOICE_ENV_WORKERS: set[_VoiceEnvStatusWorker] = set()


def _resolve_bootstrap_voicelab_script() -> Path | None:
    return None


class _VoiceLabInstallWorker(VoiceEngineInstallWorker):
    """Backward-compatible wrapper resolving bootstrap scripts through module hooks."""

    def __init__(
        self,
        *,
        runtime_dir: str,
        python_exe: str,
        cancel_event: threading.Event,
        tier: str | None = None,
        device_mode: str = "auto",
        with_cosyvoice: bool = False,
        indextts25_offline_dir: str = "",
        license_acknowledged: bool = False,
        data_root: str = "",
        mirror_mode: str = "auto",
        source_selection: Any | None = None,
        custom_source_kind: str = "",
        custom_source_url: str = "",
        audio_config: Any | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            runtime_dir=runtime_dir,
            python_exe=python_exe,
            cancel_event=cancel_event,
            tier=tier,
            device_mode=device_mode,
            with_cosyvoice=with_cosyvoice,
            indextts25_offline_dir=indextts25_offline_dir,
            license_acknowledged=license_acknowledged,
            data_root=data_root,
            mirror_mode=mirror_mode,
            source_selection=source_selection,
            custom_source_kind=custom_source_kind,
            custom_source_url=custom_source_url,
            audio_config=audio_config,
            script_resolver=lambda t: None if t == "xhigh" else _resolve_bootstrap_voicelab_script(),
            parent=parent,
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
            logger.warning("LLM ping failed: %s", safe_err)
            result = PingResult(
                ok=False,
                normalized_url=safe_url,
                message=f"测试失败：{friendly_error_zh(safe_err)}",
                error_detail=safe_err,
            )
        if not self._cancelled:
            self.completed.emit(result)


class _AudioDevicesWorker(QThread):
    """Enumerate audio output/input devices off the GUI thread."""

    completed = Signal(object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def run(self) -> None:
        try:
            outputs: list[Any] = list(list_output_devices())
        except Exception:
            outputs = []
        try:
            inputs: list[Any] = list(list_input_devices())
        except Exception:
            inputs = []
        self.completed.emit(outputs, inputs)


class _StorageWorker(QThread):
    """Run storage overview/migration/cleanup work without blocking the UI thread."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, task: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            result = self._task()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(result)


def _default_probe_gate() -> dict[str, Any]:
    return {
        "blocked": False,
        "blocked_reason": "",
        "migration_hint": "",
        "repair_hint": "",
        "hint_zh": "",
    }


def _resolve_voice_probe_gate(
    data_dir: str | Path | None,
    audio_config: Any,
    runtime_dir: str | None,
) -> dict[str, Any]:
    if not data_dir:
        return _default_probe_gate()
    try:
        from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

        return resolve_runtime_probe_gate(
            data_dir,
            audio_config=audio_config,
            runtime_dir=runtime_dir,
        )
    except Exception:
        return _default_probe_gate()


def _compute_voice_env_facts(
    *,
    data_dir: str | Path | None,
    audio_config: Any,
    runtime_dir: str | None,
    tier: str,
    check_python_deps: bool,
    need_device_hint: bool = False,
    hardware_report: Mapping[str, Any] | None = None,
    check_tier_ready: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Collect voice-environment facts off the GUI thread (or for fast sync renders)."""

    def _cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    target = str(runtime_dir or getattr(audio_config, "tts_runtime_dir", "") or "")
    selected_tier = str(tier or "low").strip().lower()
    facts: dict[str, Any] = {
        "runtime_dir": target,
        "tier": selected_tier,
        "gate": _default_probe_gate(),
        "blocked": False,
        "gsv_st": None,
        "c3_st": None,
        "idx_status": None,
        "gpu_rt": None,
        "hardware_report": dict(hardware_report) if isinstance(hardware_report, Mapping) else None,
        "tier_ready": None,
        "cancelled": False,
    }
    if _cancelled():
        facts["cancelled"] = True
        return facts
    gate = _resolve_voice_probe_gate(data_dir, audio_config, target)
    facts["gate"] = gate
    if gate.get("blocked"):
        facts["blocked"] = True
        return facts
    if _cancelled():
        facts["cancelled"] = True
        return facts

    if selected_tier == "xhigh":
        req_backend = (
            str(getattr(audio_config, "tts_indextts25_backend", "cpu") or "cpu")
            .strip()
            .lower()
            or "cpu"
        )
        try:
            idx_status = dict(indextts25_runtime_status(target, backend=req_backend))
        except Exception:
            idx_status = {"ready": False, "status": "missing"}
        if _cancelled():
            facts["cancelled"] = True
            return facts
        with contextlib.suppress(Exception):
            idx_status["deps"] = diagnose_indextts25_private_deps(
                target, backend=req_backend
            )
        facts["idx_status"] = idx_status
    elif selected_tier == "high":
        try:
            from openvts_live.storage.cosyvoice3_assets import cosyvoice3_runtime_status

            c3_st = dict(cosyvoice3_runtime_status(target))
        except Exception:
            c3_st = {"ready": False}
        facts["c3_st"] = c3_st
    else:
        try:
            from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

            gsv_st = gpt_sovits_runtime_status(
                target,
                model_dir=getattr(audio_config, "tts_gpt_sovits_model_dir", None),
                offline_dir=getattr(audio_config, "tts_gpt_sovits_offline_dir", None),
                code_dir=getattr(audio_config, "tts_gpt_sovits_code_dir", None),
                python_exe=getattr(audio_config, "tts_gpt_sovits_python_exe", None),
                pydeps_dir=getattr(audio_config, "tts_gpt_sovits_pydeps_dir", None),
                verify_sha256=False,
                check_python_deps=check_python_deps,
            )
            gsv_st = dict(gsv_st)
        except Exception:
            gsv_st = {"ready": False}
        facts["gsv_st"] = gsv_st

    if _cancelled():
        facts["cancelled"] = True
        return facts
    if need_device_hint and selected_tier in ("low", "medium"):
        try:
            from openvts_live.tts.gpu_runtime import detect_torch_gpu_runtime

            facts["gpu_rt"] = detect_torch_gpu_runtime()
        except Exception:
            facts["gpu_rt"] = None
    if need_device_hint and selected_tier in ("low", "medium"):
        gpu_runtime = facts.get("gpu_rt")
        if facts["hardware_report"] is None and not bool(getattr(gpu_runtime, "available", False)):
            try:
                from openvts_live.storage.hardware import probe_hardware

                facts["hardware_report"] = probe_hardware()
            except Exception:
                facts["hardware_report"] = None
    if check_tier_ready:
        try:
            from openvts_live.storage.voice_env_guard import evaluate_tier_with_guard

            ready, reason, _report = evaluate_tier_with_guard(
                selected_tier,
                data_dir,
                audio_config=audio_config,
                runtime_dir=target or None,
                deep=False,
            )
            facts["tier_ready"] = (bool(ready), str(reason or ""))
        except Exception as exc:
            facts["tier_ready"] = (False, str(exc))
    if _cancelled():
        facts["cancelled"] = True
    return facts


class _VoiceEnvStatusWorker(QThread):
    """Background full voice-environment probe used by SettingsDialog."""

    completed = Signal(int, object)

    def __init__(
        self,
        request_id: int,
        *,
        data_dir: str | Path | None,
        audio_config: Any,
        runtime_dir: str | None,
        tier: str,
        hardware_report: Mapping[str, Any] | None = None,
        check_tier_ready: bool = False,
    ) -> None:
        super().__init__(None)
        self._request_id = int(request_id)
        self._data_dir = data_dir
        self._audio_config = audio_config
        self._runtime_dir = runtime_dir
        self._tier = tier
        self._hardware_report = hardware_report
        self._check_tier_ready = bool(check_tier_ready)
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        if self._cancel_event.is_set():
            return
        try:
            facts = _compute_voice_env_facts(
                data_dir=self._data_dir,
                audio_config=self._audio_config,
                runtime_dir=self._runtime_dir,
                tier=self._tier,
                check_python_deps=True,
                need_device_hint=True,
                hardware_report=self._hardware_report,
                check_tier_ready=self._check_tier_ready,
                cancel_event=self._cancel_event,
            )
        except Exception as exc:
            if self._cancel_event.is_set():
                return
            facts = {"error": str(exc) or type(exc).__name__, "cancelled": False}
        if self._cancel_event.is_set() or bool(facts.get("cancelled")):
            return
        self.completed.emit(self._request_id, facts)


def drain_active_settings_workers(*, wait_ms: int = 1500) -> int:
    """Cooperatively cancel and wait for in-flight SettingsDialog QThread workers."""
    import time as _time

    from PySide6.QtWidgets import QApplication

    pools = (
        _ACTIVE_PING_WORKERS,
        _ACTIVE_VOICELAB_WORKERS,
        _ACTIVE_AUDIO_WORKERS,
        _ACTIVE_STORAGE_WORKERS,
        _ACTIVE_VOICE_ENV_WORKERS,
    )
    workers: list[QThread] = []
    for pool in pools:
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
    for pool in pools:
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
    """Three-tab dialog: 大模型 / VTube Studio / 声音与弹幕."""

    config_saved = Signal(object)
    settings_applied = Signal(object)
    tts_tier_persisted = Signal(str)
    test_vts_connection_requested = Signal(str, int)
    voice_pack_changed = Signal(bool)
    llm_probe_changed = Signal(bool, str, str)
    storage_migrated = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        initial_config: AppConfig | None = None,
        ping_handler: Callable[..., PingResult] | None = None,
        vts_controller: Any | None = None,
        on_tier_persisted: Callable[[str], None] | None = None,
        initial_tab: str | int | None = None,
        initial_focus: str | None = None,
        hardware_report: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        install_global_wheel_guard()
        self.repo = repo
        self._config: AppConfig = (
            initial_config.model_copy(deep=True)
            if initial_config is not None
            else repo.load_config()
        )
        self._ping_handler = ping_handler
        self._vts_controller = vts_controller
        self._on_tier_persisted = on_tier_persisted
        self._hardware_report: dict[str, Any] | None = (
            dict(hardware_report) if isinstance(hardware_report, Mapping) else None
        )
        self._voice_env_worker: _VoiceEnvStatusWorker | None = None
        self._voice_env_seq = 0
        self._last_voice_env_facts: dict[str, Any] | None = None
        self._voice_env_closing = False
        self._ping_worker: _PingWorker | None = None
        self._save_after_ping = False
        self._close_after_save = True
        self._pending_ping: dict[str, Any] | None = None
        self._voicelab_worker: _VoiceLabInstallWorker | None = None
        self._install_interrupt_confirmed = False
        self._audio_worker: _AudioDevicesWorker | None = None
        self._storage_worker: _StorageWorker | None = None
        self._storage_task_queue: list[tuple[Callable[[], Any], Callable[[Any], None]]] = []
        self._storage_overview: dict[str, Any] | None = None
        self._storage_last_result: dict[str, Any] | None = None
        self._storage_status_note = ""
        self._storage_detail_label: QLabel | None = None
        self._output_devices: list[Any] | None = None
        self._input_devices: list[Any] | None = None
        self._postprocess_checks: dict[str, QCheckBox] = {}
        self._danmaku_position: str = "top_right"
        self._danmaku_pos_buttons: dict[str, PushButton] = {}
        self._initial_llm_sig = ""
        self._highlight_timer: QTimer | None = None
        self._highlighted_cards: list[tuple[QWidget, str]] = []
        self._last_focus_target: str | None = None
        self._loading_ui = False
        self._switching_tts_tier = False
        self._prev_tts_tier = "low"
        self._llm_adv_manual_override = False
        self._subtitle_copy_reset_timer: QTimer | None = None
        self._obs_browser_copy_reset_timer: QTimer | None = None
        self.setWindowTitle(f"{APP_BRAND_NAME} · 连接与设置")
        self.resize(740, 780)
        self._build_ui()
        self._load_values(self._config)
        self._initial_llm_sig = self._current_llm_signature()
        if initial_tab is not None or initial_focus is not None:
            self.open_tab(initial_tab if initial_tab is not None else TAB_LLM, focus=initial_focus)
        self._start_audio_devices_worker()

    def open_tab(self, tab: str | int, *, focus: str | None = None) -> None:
        """Switch to a settings tab by index/name (supports ``voice:tts``) and highlight target."""
        resolved_focus = focus
        target_tab = tab
        if isinstance(tab, str) and ":" in tab:
            raw_tab, raw_focus = tab.split(":", 1)
            target_tab = raw_tab.strip()
            if resolved_focus is None and raw_focus.strip():
                resolved_focus = raw_focus.strip().lower()
        if isinstance(target_tab, int):
            idx = max(0, min(self.tabs.count() - 1, target_tab))
        else:
            key = str(target_tab or "").strip().lower()
            idx = _TAB_NAME_TO_INDEX.get(
                key,
                _TAB_NAME_TO_INDEX.get(str(target_tab or "").strip(), 0),
            )
        self.tabs.setCurrentIndex(idx)
        if resolved_focus and idx == 2:
            self._focus_voice_section(str(resolved_focus).strip().lower())
        else:
            self._clear_section_highlight()

    def _clear_section_highlight(self) -> None:
        if self._highlight_timer is not None:
            with contextlib.suppress(RuntimeError):
                self._highlight_timer.stop()
            with contextlib.suppress(RuntimeError, TypeError):
                self._highlight_timer.timeout.disconnect()
            with contextlib.suppress(RuntimeError):
                self._highlight_timer.setParent(None)
                self._highlight_timer.deleteLater()
            self._highlight_timer = None
        for card, orig_style in self._highlighted_cards:
            with contextlib.suppress(RuntimeError):
                card.setStyleSheet(orig_style)
        self._highlighted_cards.clear()

    def _focus_voice_section(self, target: str) -> None:
        self._clear_section_highlight()
        self._last_focus_target = target
        cards: list[QWidget] = []
        scroll_target: QWidget | None = None
        if target in ("tts", "language", "tts_language"):
            cards = [self.tts_card]
            scroll_target = self.tts_card
        elif target == "stt":
            cards = [self.audio_card]
            scroll_target = self.audio_card
        elif target == "danmaku":
            cards = [self.dm_card]
            scroll_target = self.dm_card
        elif target in ("both", "voice", "all"):
            cards = [self.audio_card, self.tts_card]
            scroll_target = self.audio_card
        if not cards:
            return
        highlight_style = (
            "QFrame#SurfaceCard { background-color: #f0f9ff; "
            "border: 2px solid #0067c0; border-radius: 10px; }"
        )
        for card in cards:
            self._highlighted_cards.append((card, card.styleSheet()))
            card.setStyleSheet(highlight_style)

        def _do_scroll() -> None:
            if scroll_target is not None:
                with contextlib.suppress(RuntimeError):
                    self.voice_scroll.ensureWidgetVisible(scroll_target, 0, 16)
            if target in ("language", "tts_language") and hasattr(self, "tts_language_combo"):
                with contextlib.suppress(RuntimeError):
                    self.tts_language_combo.setFocus()

        _do_scroll()
        QTimer.singleShot(0, self, _do_scroll)

        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self._clear_section_highlight)
        self._highlight_timer = timer
        timer.start(1500)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_llm_tab(), "大模型")
        self.tabs.addTab(self._build_vts_mcp_tab(), "VTube Studio")
        self.tabs.addTab(self._build_danmaku_voice_tab(), "声音与弹幕")
        self.tabs.addTab(self._build_storage_tab(), "存储管理")
        self.tabs.addTab(self._build_about_tab(), "关于")
        self.tabs.currentChanged.connect(self._on_settings_tab_changed)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)

        self.apply_btn = PushButton("应用", self)
        self.apply_btn.clicked.connect(self._on_apply)
        footer.addWidget(self.apply_btn)

        self.save_btn = PrimaryPushButton("保存设置", self)
        self.save_btn.clicked.connect(self._on_save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

    # ------------------------------------------------------------------
    # About tab
    # ------------------------------------------------------------------

    def _build_about_tab(self) -> QWidget:
        from openvts_live import __version__

        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        page = QWidget(scroll)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        card, card_layout = make_card(page)
        self.about_brand_label = QLabel(APP_BRAND_NAME, card)
        self.about_brand_label.setStyleSheet(
            "font-size: 20px; font-weight: 700; color: #0f172a;"
        )
        card_layout.addWidget(self.about_brand_label)

        self.about_tagline_label = QLabel(
            f"{APP_TAGLINE_ZH}\n{APP_TAGLINE_EN}", card
        )
        self.about_tagline_label.setWordWrap(True)
        self.about_tagline_label.setStyleSheet(
            "font-size: 13px; color: #1e40af; font-weight: 500;"
        )
        card_layout.addWidget(self.about_tagline_label)

        self.about_desc_label = QLabel(
            f"{APP_POSITIONING_ZH}，连接角色性格、声音、长期记忆与弹幕互动。\n"
            f"版本：{__version__} · 开源协议：GNU AGPL-3.0-or-later",
            card,
        )
        self.about_desc_label.setWordWrap(True)
        self.about_desc_label.setStyleSheet("font-size: 12px; color: #334155;")
        card_layout.addWidget(self.about_desc_label)

        self.about_legacy_label = QLabel(
            f"原名 {APP_LEGACY_NAME}。升级到 {APP_BRAND_NAME} 时仅卸载旧程序，所有模型权重与用户资产"
            "（含新版不用的旧引擎权重）均保留；独立卸载旧版时请选择「保留数据」。"
            "升级前建议备份个人数据，遇到保护提示失败时请勿手动清空目录。"
            "（旧引擎权重仅兼容对应引擎，不保证可直接用于新引擎。）",
            card,
        )
        self.about_legacy_label.setWordWrap(True)
        self.about_legacy_label.setStyleSheet(MUTED_TEXT_STYLE)
        card_layout.addWidget(self.about_legacy_label)

        links_card, links_layout = make_card(page)
        links_title = QLabel("项目地址", links_card)
        links_title.setStyleSheet("font-size: 14px; font-weight: 600; color: #0f172a;")
        links_layout.addWidget(links_title)

        self.about_links_label = QLabel(
            f'GitHub 仓库：<a href="{APP_REPO_URL}">{APP_REPO_URL}</a><br>'
            f'官方网站：<a href="{APP_HOMEPAGE_URL}">{APP_HOMEPAGE_URL}</a>',
            links_card,
        )
        self.about_links_label.setTextFormat(Qt.TextFormat.RichText)
        self.about_links_label.setOpenExternalLinks(True)
        self.about_links_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.about_links_label.setWordWrap(True)
        self.about_links_label.setStyleSheet("font-size: 12px; color: #334155;")
        links_layout.addWidget(self.about_links_label)

        layout.addWidget(card)
        layout.addWidget(links_card)
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    # ------------------------------------------------------------------
    # Storage management tab
    # ------------------------------------------------------------------

    def _build_storage_tab(self) -> QWidget:
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.storage_scroll = scroll

        page = QWidget(scroll)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        location_card, location_layout = make_card(page)
        self.storage_location_card = location_card
        location_title = QLabel("安装与数据位置", location_card)
        location_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        location_layout.addWidget(location_title)
        self.storage_root_label = QLabel("正在读取存储位置…", location_card)
        self.storage_root_label.setWordWrap(True)
        self.storage_root_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.storage_data_label = QLabel("", location_card)
        self.storage_data_label.setWordWrap(True)
        self.storage_data_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.storage_space_label = QLabel("", location_card)
        self.storage_space_label.setWordWrap(True)
        location_layout.addWidget(self.storage_root_label)
        location_layout.addWidget(self.storage_data_label)
        location_layout.addWidget(self.storage_space_label)
        layout.addWidget(location_card)

        usage_card, usage_layout = make_card(page)
        self.storage_usage_card = usage_card
        usage_title = QLabel("各项占用", usage_card)
        usage_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        usage_layout.addWidget(usage_title)
        self.storage_items_container = QWidget(usage_card)
        self.storage_items_layout = QVBoxLayout(self.storage_items_container)
        self.storage_items_layout.setContentsMargins(0, 0, 0, 0)
        self.storage_items_layout.setSpacing(4)
        usage_layout.addWidget(self.storage_items_container)
        layout.addWidget(usage_card)

        migrate_card, migrate_layout = make_card(page)
        self.storage_migrate_card = migrate_card
        migrate_title = QLabel("旧版资源迁移", migrate_card)
        migrate_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        migrate_layout.addWidget(migrate_title)
        migrate_hint = QLabel(
            "旧版本可能把模型、缓存或语音环境留在了原来的安装位置。迁移会先复制并逐个校验，"
            "确认无误后才切换配置。只有具备可信换盘交接、目标完整校验通过、无活动引用且"
            "确认独占时，才会按清单逐文件回收旧程序、模型、虚拟环境和应用缓存；"
            "用户录音、人设、记忆、共享 pip/uv/HF 缓存、自定义来源及链接目录都会保留。",
            migrate_card,
        )
        migrate_hint.setWordWrap(True)
        migrate_hint.setStyleSheet(MUTED_TEXT_STYLE)
        migrate_layout.addWidget(migrate_hint)
        self.storage_migration_label = QLabel("尚未检查旧版资源。", migrate_card)
        self.storage_migration_label.setWordWrap(True)
        self.storage_migration_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        migrate_layout.addWidget(self.storage_migration_label)
        migrate_buttons = QHBoxLayout()
        migrate_buttons.setSpacing(8)
        self.storage_migrate_btn = PushButton("检查并迁移旧版资源", migrate_card)
        self.storage_migrate_btn.clicked.connect(self._on_migrate_storage)
        self.storage_refresh_btn = PushButton("刷新占用", migrate_card)
        self.storage_refresh_btn.clicked.connect(self._on_refresh_storage)
        migrate_buttons.addWidget(self.storage_migrate_btn)
        migrate_buttons.addWidget(self.storage_refresh_btn)
        migrate_buttons.addStretch(1)
        migrate_layout.addLayout(migrate_buttons)
        layout.addWidget(migrate_card)

        cleanup_card, cleanup_layout = make_card(page)
        self.storage_cleanup_card = cleanup_card
        cleanup_title = QLabel("安全清理", cleanup_card)
        cleanup_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        cleanup_layout.addWidget(cleanup_title)
        cleanup_hint = QLabel(
            "只清理本程序安装目录内的临时文件、pip/uv 等下载缓存和已下载的更新安装包。"
            "人设、声线、试听录音、记忆库、模型权重及外部共享缓存都会保留。",
            cleanup_card,
        )
        cleanup_hint.setWordWrap(True)
        cleanup_hint.setStyleSheet(MUTED_TEXT_STYLE)
        cleanup_layout.addWidget(cleanup_hint)
        self.storage_cleanup_label = QLabel("尚未执行清理。", cleanup_card)
        self.storage_cleanup_label.setWordWrap(True)
        cleanup_layout.addWidget(self.storage_cleanup_label)
        cleanup_buttons = QHBoxLayout()
        cleanup_buttons.setSpacing(8)
        self.storage_cleanup_btn = PushButton("安全清理临时与缓存", cleanup_card)
        self.storage_cleanup_btn.clicked.connect(self._on_cleanup_storage)
        cleanup_buttons.addWidget(self.storage_cleanup_btn)
        cleanup_buttons.addStretch(1)
        cleanup_layout.addLayout(cleanup_buttons)
        layout.addWidget(cleanup_card)

        shared_card, shared_layout = make_card(page)
        self.storage_shared_card = shared_card
        shared_title = QLabel("共享缓存位置（只读展示，不会自动删除）", shared_card)
        shared_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        shared_layout.addWidget(shared_title)
        shared_hint = QLabel(
            "旧版本或系统工具可能在用户目录留下共享 pip、uv、HuggingFace 缓存。"
            "这里只展示路径与占用并可打开目录，不会自动删除，也不提供无差别清空按钮；"
            "如需释放空间请先在系统中确认内容后手动处理。",
            shared_card,
        )
        shared_hint.setWordWrap(True)
        shared_hint.setStyleSheet(MUTED_TEXT_STYLE)
        shared_layout.addWidget(shared_hint)
        self.storage_shared_container = QWidget(shared_card)
        self.storage_shared_layout = QVBoxLayout(self.storage_shared_container)
        self.storage_shared_layout.setContentsMargins(0, 0, 0, 0)
        self.storage_shared_layout.setSpacing(4)
        shared_layout.addWidget(self.storage_shared_container)
        layout.addWidget(shared_card)
        layout.addStretch(1)

        scroll.setWidget(page)
        return scroll

    def _on_settings_tab_changed(self, index: int) -> None:
        if index == 3 and not self._storage_loaded:
            self._start_storage_task(self._build_storage_overview, self._apply_storage_overview)

    @property
    def _storage_loaded(self) -> bool:
        return self._storage_overview is not None

    def _build_storage_overview(self) -> dict[str, Any]:
        from openvts_live.storage.storage_policy import storage_overview

        return storage_overview(self.repo.base_dir)

    def _start_storage_task(
        self,
        task: Callable[[], Any],
        on_success: Callable[[Any], None],
    ) -> None:
        self._storage_task_queue.append((task, on_success))
        self._set_storage_busy(True)
        self._pump_storage_queue()

    def _pump_storage_queue(self) -> None:
        if self._storage_worker is not None or not self._storage_task_queue:
            self._update_storage_busy()
            return
        task, on_success = self._storage_task_queue.pop(0)
        worker = _StorageWorker(task, self)
        self._storage_worker = worker
        _ACTIVE_STORAGE_WORKERS.add(worker)
        state: dict[str, Any] = {"handled": False}

        def _succeeded(result: Any) -> None:
            if state["handled"]:
                return
            state["handled"] = True
            try:
                on_success(result)
            except Exception as exc:
                self._on_storage_task_failed(str(exc))

        def _failed(message: str) -> None:
            if state["handled"]:
                return
            state["handled"] = True
            self._on_storage_task_failed(message)

        def _finished() -> None:
            if not state["handled"]:
                self._on_storage_task_failed("存储任务未返回结果")
            _ACTIVE_STORAGE_WORKERS.discard(worker)
            with contextlib.suppress(RuntimeError):
                worker.deleteLater()
            if self._storage_worker is worker:
                self._storage_worker = None
            self._pump_storage_queue()

        worker.succeeded.connect(_succeeded)
        worker.failed.connect(_failed)
        worker.finished.connect(_finished)
        worker.start()

    def _on_storage_task_failed(self, message: str) -> None:
        if hasattr(self, "storage_migration_label"):
            self.storage_migration_label.setText(f"存储操作失败：{message}")
        if hasattr(self, "storage_cleanup_label"):
            self.storage_cleanup_label.setText(f"存储操作失败：{message}")

    def _set_storage_busy(self, busy: bool) -> None:
        for name in ("storage_migrate_btn", "storage_refresh_btn", "storage_cleanup_btn"):
            button = getattr(self, name, None)
            if button is not None:
                button.setEnabled(not busy)

    def _update_storage_busy(self) -> None:
        busy = self._storage_worker is not None or bool(self._storage_task_queue)
        self._set_storage_busy(busy)

    def _apply_storage_overview(self, overview: dict[str, Any]) -> None:
        self._storage_overview = dict(overview)
        self.storage_root_label.setText(f"安装目录：{overview.get('install_root', '')}")
        self.storage_data_label.setText(f"数据目录：{overview.get('data_dir', '')}")
        writable = "可写" if overview.get("writable") else "当前不可写"
        self.storage_space_label.setText(
            f"所在磁盘可用空间：{overview.get('available_text', '0 B')}（{writable}）"
        )
        while self.storage_items_layout.count():
            item = self.storage_items_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for entry in overview.get("items", []):
            row = QWidget(self.storage_items_container)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            label = QLabel(str(entry.get("label_zh", "")), row)
            label.setToolTip(str(entry.get("path", "")))
            size_label = QLabel(str(entry.get("size_text", "0 B")), row)
            note = QLabel("", row)
            note.setStyleSheet(MUTED_TEXT_STYLE)
            if entry.get("outside_data_dir"):
                note.setText("外部自定义路径（保留，不自动删除）")
            elif not entry.get("exists"):
                note.setText("未创建")
            row_layout.addWidget(label)
            row_layout.addStretch(1)
            row_layout.addWidget(note)
            row_layout.addWidget(size_label)
            self.storage_items_layout.addWidget(row)

        while self.storage_shared_layout.count():
            item = self.storage_shared_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for entry in overview.get("shared_items", []):
            row = QWidget(self.storage_shared_container)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            path_text = str(entry.get("path", ""))
            label = QLabel(
                f"{entry.get('label_zh', '共享缓存')}：{path_text}",
                row,
            )
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            note = QLabel(
                "共享缓存，不会自动删除" + ("" if entry.get("exists") else "（未创建）"),
                row,
            )
            note.setStyleSheet(MUTED_TEXT_STYLE)
            size_label = QLabel(str(entry.get("size_text", "0 B")), row)
            open_btn = PushButton("打开目录", row)
            open_btn.setEnabled(bool(entry.get("exists")))
            open_btn.clicked.connect(
                lambda _checked=False, target=path_text: self._open_storage_directory(target)
            )
            row_layout.addWidget(label, 1)
            row_layout.addWidget(note)
            row_layout.addWidget(size_label)
            row_layout.addWidget(open_btn)
            self.storage_shared_layout.addWidget(row)

        migration = overview.get("migration") or {}
        if migration:
            summary = migration.get("summary") or {}
            finished = migration.get("finished_at") or migration.get("started_at") or "未知时间"
            lines = [
                f"上次迁移（{finished}）："
                f"{migration.get('message_zh') or migration.get('status') or '已完成'}",
                "结果：迁移 {migrated} 项，释放旧文件 {freed}，保留自定义/外部 {kept} 项，"
                "冲突 {conflicts} 项，失败 {errors} 项。".format(
                    migrated=summary.get("migrated", 0),
                    freed=self._format_storage_size(summary.get("freed_bytes", 0)),
                    kept=summary.get("kept_custom", 0),
                    conflicts=summary.get("conflicts", 0),
                    errors=summary.get("errors", 0),
                ),
            ]
            detail_items = []
            for item in migration.get("items", [])[:6]:
                status = item.get("status", "")
                kind = item.get("kind", item.get("key", ""))
                reason = item.get("reason", "")
                detail_items.append(f"• {kind}: {status}" + (f"（{reason}）" if reason else ""))
            if detail_items:
                lines.append("\n".join(detail_items))
            reclaim = migration.get("reclaim") or {}
            if reclaim.get("freed_bytes"):
                lines.append(
                    "实际回收旧副本："
                    f"{self._format_storage_size(reclaim.get('freed_bytes', 0))}"
                    f"（{reclaim.get('removed_files', 0)} 个文件）"
                )
            reclaim_failed = reclaim.get("failed") or []
            if reclaim_failed:
                lines.append(
                    f"旧文件回收部分失败：{len(reclaim_failed)} 项未完全删除，旧副本已保留。"
                )
            kept_reasons: list[str] = []
            for keep in reclaim.get("kept", []):
                reason = str(keep.get("reason", "")).strip()
                if reason and reason not in kept_reasons:
                    kept_reasons.append(reason)
            if kept_reasons:
                lines.append("保留说明：" + "；".join(kept_reasons[:3]))
            if self._storage_status_note:
                lines.append(self._storage_status_note)
            self.storage_migration_label.setText("\n".join(lines))
        elif self._storage_last_result:
            last_message = str(self._storage_last_result.get("message_zh", ""))
            self.storage_migration_label.setText(last_message)
        else:
            self.storage_migration_label.setText("尚未发现需要迁移的旧版资源。")

        cleanup = overview.get("last_cleanup") or {}
        if cleanup:
            self.storage_cleanup_label.setText(
                f"上次清理：{cleanup.get('finished_at', '')}，释放 "
                f"{self._format_storage_size(cleanup.get('freed_bytes', 0))}"
            )

    def _format_storage_size(self, value: Any) -> str:
        from openvts_live.storage.storage_policy import format_bytes

        try:
            return format_bytes(int(value or 0))
        except (TypeError, ValueError):
            return "0 B"

    def _open_storage_directory(self, path: str) -> None:
        target = Path(path)
        if not target.exists():
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_refresh_storage(self) -> None:
        self._set_storage_busy(True)
        self._start_storage_task(self._build_storage_overview, self._finish_storage_refresh)

    def _finish_storage_refresh(self, overview: dict[str, Any]) -> None:
        self._apply_storage_overview(overview)

    def _on_migrate_storage(self) -> None:
        self._storage_status_note = ""
        self._set_storage_busy(True)
        self.storage_migration_label.setText("正在检查并迁移旧版资源，请稍候…")

        def _task() -> dict[str, Any]:
            from openvts_live.storage.storage_migration import migrate_storage

            return migrate_storage(self.repo.base_dir)

        self._start_storage_task(_task, self._finish_storage_migration)

    def _finish_storage_migration(self, report: dict[str, Any]) -> None:
        self._storage_last_result = dict(report)
        config_changed = False
        for entry in report.get("items", []):
            key = str(entry.get("key", ""))
            key_changed = key in {
                "tts_runtime_dir",
                "stt_models_dir",
                "data_dir",
                "token_path",
                "legacy_config",
            }
            if entry.get("status") in {"migrated", "repointed"} and key_changed:
                config_changed = True
                break
        if config_changed:
            with contextlib.suppress(Exception):
                fresh = self.repo.load_config()
                for attr_name in ("tts_runtime_dir", "stt_models_dir"):
                    if hasattr(fresh.audio, attr_name):
                        setattr(
                            self._config.audio,
                            attr_name,
                            getattr(fresh.audio, attr_name),
                        )
                if hasattr(fresh, "vts") and hasattr(self._config, "vts"):
                    self._config.vts.token_path = fresh.vts.token_path
                self._config.data_dir = fresh.data_dir
        if report.get("blocker_message"):
            self._storage_status_note = str(report["blocker_message"])
            self.storage_migration_label.setText(self._storage_status_note)
        elif config_changed:
            self._storage_status_note = (
                "语音引擎已按新位置刷新，正在使用的语音模型会重新加载；"
                "若当前有排队中的合成任务，建议重启应用。"
            )
            self.storage_migration_label.setText(self._storage_status_note)
            self.storage_migrated.emit(report)
        self._start_storage_task(
            self._build_storage_overview,
            self._finish_storage_action_refresh,
        )

    def _on_cleanup_storage(self) -> None:
        if self._voicelab_worker is not None and self._voicelab_worker.isRunning():
            self.storage_cleanup_label.setText("语音组件正在安装，请等待完成后再清理。")
            return
        self.storage_cleanup_label.setText("正在安全清理临时文件与下载缓存…")

        def _task() -> dict[str, Any]:
            from openvts_live.storage.storage_policy import cleanup_storage

            return cleanup_storage(self.repo.base_dir)

        self._start_storage_task(_task, self._finish_storage_cleanup)

    def _finish_storage_cleanup(self, report: dict[str, Any]) -> None:
        from openvts_live.storage.storage_policy import format_bytes

        self._storage_last_result = dict(report)
        if report.get("status") == "busy" or report.get("busy"):
            self.storage_cleanup_label.setText(
                str(report.get("message_zh") or "当前有安装或下载任务正在进行，请稍后再清理。")
            )
        else:
            self.storage_cleanup_label.setText(
                f"安全清理完成：释放 {format_bytes(report.get('freed_bytes', 0))}，"
                f"删除 {report.get('removed_files', 0)} 个文件。"
            )
        self._start_storage_task(
            self._build_storage_overview,
            self._finish_storage_action_refresh,
        )

    def _finish_storage_action_refresh(self, overview: dict[str, Any]) -> None:
        self._apply_storage_overview(overview)

    def _on_storage_task_finished(self) -> None:
        self._update_storage_busy()

    def _refresh_storage_sync(self) -> dict[str, Any]:
        """Synchronous helper for headless tests and deterministic UI updates."""
        overview = self._build_storage_overview()
        self._apply_storage_overview(overview)
        return overview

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

        api_key_row = QHBoxLayout()
        api_key_row.setSpacing(8)
        self.api_key_edit = QLineEdit(conn_card)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText(
            "在服务商官网的「API Keys」页面创建后粘贴到这里"
        )
        api_key_row.addWidget(self.api_key_edit, 1)
        self.api_key_link_btn = PushButton("去获取密钥", conn_card)
        self.api_key_link_btn.clicked.connect(self._on_open_api_key_url)
        api_key_row.addWidget(self.api_key_link_btn)
        form.addRow("密钥（API Key）", api_key_row)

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

        # Collapsible Advanced section (protocol, base URL, effective URL, thinking effort)
        llm_adv_bar = QHBoxLayout()
        self.llm_adv_toggle_btn = PushButton("高级 ▸", page)
        self.llm_adv_toggle_btn.setCheckable(True)
        self.llm_adv_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.llm_adv_toggle_btn.clicked.connect(self._on_toggle_llm_advanced_clicked)
        llm_adv_bar.addWidget(self.llm_adv_toggle_btn)
        llm_adv_bar.addStretch(1)
        layout.addLayout(llm_adv_bar)

        self.llm_advanced_widget = QWidget(page)
        adv_layout = QVBoxLayout(self.llm_advanced_widget)
        adv_layout.setContentsMargins(0, 0, 0, 0)
        adv_layout.setSpacing(12)

        endpoint_card, endpoint_layout = make_card(self.llm_advanced_widget)
        endpoint_form = QFormLayout()
        endpoint_form.setSpacing(10)

        self.protocol_combo = QComboBox(endpoint_card)
        for proto, label in _PROTOCOL_LABELS:
            self.protocol_combo.addItem(label, proto.value)
        self.protocol_combo.currentIndexChanged.connect(self._update_url_preview)
        endpoint_form.addRow("接口协议", self.protocol_combo)

        self.base_url_edit = QLineEdit(endpoint_card)
        self.base_url_edit.setPlaceholderText("例如：https://api.deepseek.com/v1")
        self.base_url_edit.textChanged.connect(self._update_url_preview)
        endpoint_form.addRow("接口地址", self.base_url_edit)

        self.normalized_hint = QLabel("", endpoint_card)
        self.normalized_hint.setWordWrap(True)
        self.normalized_hint.setStyleSheet(MUTED_TEXT_STYLE)
        endpoint_form.addRow("", self.normalized_hint)
        endpoint_layout.addLayout(endpoint_form)
        adv_layout.addWidget(endpoint_card)

        # Per-task Thinking Effort selectors
        effort_card, effort_layout = make_card(self.llm_advanced_widget)
        effort_form = QFormLayout()
        effort_form.setSpacing(8)

        self.chat_effort_combo = self._make_effort_combo(effort_card)
        self.role_effort_combo = self._make_effort_combo(effort_card)
        self.consol_effort_combo = self._make_effort_combo(effort_card)
        effort_form.addRow("日常对话思考强度", self.chat_effort_combo)
        effort_form.addRow("人设与资料思考强度", self.role_effort_combo)
        effort_form.addRow("记忆整理思考强度", self.consol_effort_combo)

        self.reuse_chat_checkbox = QCheckBox("所有任务默认复用对话模型", effort_card)
        self.stream_replies_cb = QCheckBox("边想边说（更快开口）", effort_card)
        self.stream_replies_cb.setToolTip(
            "开启后 AI 写出一句就先说一句；关闭后会等整段回复写完才开始说话。"
        )
        effort_layout.addLayout(effort_form)
        effort_layout.addWidget(self.reuse_chat_checkbox)
        effort_layout.addWidget(self.stream_replies_cb)
        adv_layout.addWidget(effort_card)

        self.llm_advanced_widget.setVisible(False)
        layout.addWidget(self.llm_advanced_widget)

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
        self.vts_profile_combo.addItem("标准模式（iOS，推荐）", "ios")
        self.vts_profile_combo.addItem("扩展口型模式（VBridger）", "vbridger")
        self.vts_profile_hint = QLabel(
            "默认按标准面捕模式驱动表情；如果模型自带扩展口型参数，"
            "可切换到扩展口型模式，不会修改原模型。",
            vts_card,
        )
        self.vts_profile_hint.setWordWrap(True)
        self.vts_profile_hint.setStyleSheet(MUTED_TEXT_STYLE)
        self.vts_reconnect_cb = QCheckBox("断开后自动重连", vts_card)
        vts_form.addRow("连接地址", self.vts_host_edit)
        vts_form.addRow("端口", self.vts_port_spin)
        vts_form.addRow("插件名称", self.vts_plugin_edit)
        vts_form.addRow("面捕兼容模式", self.vts_profile_combo)
        vts_layout.addLayout(vts_form)
        vts_layout.addWidget(self.vts_profile_hint)
        vts_layout.addWidget(self.vts_reconnect_cb)

        vts_test_row = QHBoxLayout()
        self.vts_test_btn = PushButton("连接 / 测试 VTube Studio", vts_card)
        self.vts_test_btn.clicked.connect(self._on_vts_test_clicked)
        vts_test_row.addWidget(self.vts_test_btn)

        self.vts_test_status_label = QLabel("尚未测试", vts_card)
        self.vts_test_status_label.setWordWrap(True)
        self.vts_test_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        vts_test_row.addWidget(self.vts_test_status_label, 1)
        vts_layout.addLayout(vts_test_row)
        layout.addWidget(vts_card)

        # Collapsed-by-default Advanced section for external AI assistant access (MCP)
        adv_bar = QHBoxLayout()
        self.mcp_adv_toggle_btn = PushButton("高级：外部 AI 助手接入 >", page)
        self.mcp_adv_toggle_btn.setCheckable(True)
        self.mcp_adv_toggle_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.mcp_adv_toggle_btn.toggled.connect(self._on_toggle_mcp_advanced)
        adv_bar.addWidget(self.mcp_adv_toggle_btn)
        adv_bar.addStretch(1)
        layout.addLayout(adv_bar)

        mcp_card, mcp_layout = make_card(page)
        self.mcp_advanced_card = mcp_card
        mcp_desc = QLabel(
            "允许你常用的外部 AI 助手（如 Claude Desktop / Cursor）连接本软件协助管理。",
            mcp_card,
        )
        mcp_desc.setWordWrap(True)
        mcp_desc.setStyleSheet(MUTED_TEXT_STYLE)
        mcp_layout.addWidget(mcp_desc)
        mcp_form = QFormLayout()
        mcp_form.setSpacing(8)
        self.mcp_enabled_cb = QCheckBox("允许外部 AI 助手接入", mcp_card)
        self.mcp_enabled_cb.setToolTip("启用外部 MCP 接口")
        self.mcp_transport_combo = QComboBox(mcp_card)
        for mode in ("stdio", "sse", "streamable-http"):
            self.mcp_transport_combo.addItem(mode, mode)
        self.mcp_host_edit = QLineEdit(mcp_card)
        self.mcp_port_spin = QSpinBox(mcp_card)
        self.mcp_port_spin.setRange(1, 65535)
        mcp_port_row = QHBoxLayout()
        mcp_port_row.setSpacing(8)
        mcp_port_row.addWidget(self.mcp_port_spin)
        self.mcp_port_hint = QLabel("修改端口后重启软件生效", mcp_card)
        self.mcp_port_hint.setStyleSheet(MUTED_TEXT_STYLE)
        mcp_port_row.addWidget(self.mcp_port_hint)
        mcp_port_row.addStretch(1)
        mcp_layout.addWidget(self.mcp_enabled_cb)
        mcp_form.addRow("连接方式", self.mcp_transport_combo)
        mcp_form.addRow("监听地址", self.mcp_host_edit)
        mcp_form.addRow("监听端口", mcp_port_row)
        mcp_layout.addLayout(mcp_form)
        mcp_card.setVisible(False)
        layout.addWidget(mcp_card)

        layout.addStretch(1)
        return page

    def _on_toggle_llm_advanced_clicked(self) -> None:
        self._llm_adv_manual_override = True
        self._set_llm_advanced_expanded(self.llm_adv_toggle_btn.isChecked())

    def _set_llm_advanced_expanded(self, expanded: bool) -> None:
        self.llm_advanced_widget.setVisible(expanded)
        self.llm_adv_toggle_btn.blockSignals(True)
        self.llm_adv_toggle_btn.setChecked(expanded)
        self.llm_adv_toggle_btn.setText("高级 ▾" if expanded else "高级 ▸")
        self.llm_adv_toggle_btn.blockSignals(False)

    def _on_open_api_key_url(self) -> None:
        provider_id = str(self.provider_combo.currentData())
        preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
        url = str(getattr(preset, "api_key_url", "") or "").strip() if preset else ""
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _refresh_api_key_controls(self, provider_id: str | None = None) -> None:
        pid = provider_id if provider_id is not None else str(self.provider_combo.currentData())
        preset = LATEST_2026_PROVIDER_PRESETS.get(pid)
        api_key_url = str(getattr(preset, "api_key_url", "") or "").strip() if preset else ""
        self.api_key_link_btn.setVisible(bool(api_key_url))
        self.api_key_link_btn.setEnabled(bool(api_key_url))
        self.api_key_link_btn.setToolTip(api_key_url)

        key_required = bool(getattr(preset, "api_key_required", True)) if preset else True
        if key_required:
            self.api_key_edit.setEnabled(True)
            self.api_key_edit.setPlaceholderText(
                "在服务商官网的「API Keys」页面创建后粘贴到这里"
            )
        else:
            self.api_key_edit.setEnabled(False)
            self.api_key_edit.setPlaceholderText("本地模型无需密钥")

    def _on_vts_test_clicked(self) -> None:
        host = self.vts_host_edit.text().strip() or "127.0.0.1"
        port = int(self.vts_port_spin.value())
        sig = QMetaMethod.fromSignal(self.test_vts_connection_requested)
        if not self.isSignalConnected(sig):
            self.vts_test_status_label.setText("当前未挂载连接服务，保存后将在主窗口生效。")
            self.vts_test_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            return
        self.vts_test_btn.setEnabled(False)
        self.vts_test_status_label.setText("正在连接测试…")
        self.vts_test_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.test_vts_connection_requested.emit(host, port)

    def set_vts_test_result(self, ok: bool, message: str) -> None:
        """Display the result of a VTube Studio connection test requested from this dialog."""
        self.vts_test_btn.setEnabled(True)
        self.vts_test_status_label.setText(str(message or ("连接成功" if ok else "连接失败")))
        if ok:
            self.vts_test_status_label.setStyleSheet(
                "color: #047857; font-size: 12px; font-weight: 600;"
            )
        else:
            self.vts_test_status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")

    def _on_toggle_mcp_advanced(self, expanded: bool) -> None:
        self.mcp_advanced_card.setVisible(expanded)
        self.mcp_adv_toggle_btn.setText(
            "高级：外部 AI 助手接入 v" if expanded else "高级：外部 AI 助手接入 >"
        )

    def _populate_audio_devices(self, selected_device: str = "") -> None:
        combo = self.audio_device_combo
        current = selected_device or str(combo.currentData() or "")
        combo.blockSignals(True)
        combo.clear()
        if self._output_devices is None:
            combo.addItem("正在查找设备…", "")
            if current:
                combo.addItem(current, current)
        else:
            combo.addItem("跟随系统默认", "")
            seen: set[str] = {""}
            for dev in self._output_devices:
                label = f"{dev.name}（虚拟声卡）" if dev.is_virtual_cable else dev.name
                combo.addItem(label, dev.name)
                seen.add(dev.name)
            if current and current not in seen:
                combo.addItem(current, current)
        idx = combo.findData(current)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _populate_input_devices(self, selected_device: str = "") -> None:
        combo = self.mic_device_combo
        current = selected_device or str(combo.currentData() or "")
        combo.blockSignals(True)
        combo.clear()
        if self._input_devices is None:
            combo.addItem("正在查找设备…", "")
            if current:
                combo.addItem(current, current)
        else:
            combo.addItem("默认", "")
            seen: set[str] = {""}
            for dev in self._input_devices:
                name = str(dev.get("name", "")).strip()
                if not name or name in seen:
                    continue
                label = f"{name}（系统默认）" if dev.get("is_default") else name
                combo.addItem(label, name)
                seen.add(name)
            if current and current not in seen:
                combo.addItem(current, current)
        idx = combo.findData(current)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _start_audio_devices_worker(self) -> None:
        worker = _AudioDevicesWorker(parent=None)
        _ACTIVE_AUDIO_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_AUDIO_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(self._on_audio_devices_loaded)
        self._audio_worker = worker
        worker.start()

    def _stop_audio_devices_worker(self) -> None:
        """Detach the audio-device worker without blocking the UI thread on close."""
        worker = self._audio_worker
        self._audio_worker = None
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_audio_devices_loaded)
        try:
            if worker.isRunning():
                # Unparented and tracked in _ACTIVE_AUDIO_WORKERS; it finishes on its
                # own (the bounded wait happens only in OpenVTSMainWindow.closeEvent).
                _ACTIVE_AUDIO_WORKERS.add(worker)
        except RuntimeError:
            _ACTIVE_AUDIO_WORKERS.discard(worker)

    def _on_audio_devices_loaded(self, outputs: object, inputs: object) -> None:
        self._audio_worker = None
        self._output_devices = list(outputs) if isinstance(outputs, list) else []
        self._input_devices = list(inputs) if isinstance(inputs, list) else []
        self._populate_audio_devices()
        self._populate_input_devices()

    def _build_danmaku_voice_tab(self) -> QWidget:
        scroll = QScrollArea(self.tabs)
        self.voice_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        page = QWidget(scroll)
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        # Place voice install & audio devices FIRST so opening 「声音与弹幕」 shows them right away
        audio_card, audio_layout = make_card(page)
        self.audio_card = audio_card
        audio_title = QLabel("声音设备与听音识别", audio_card)
        audio_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        audio_layout.addWidget(audio_title)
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
        self.ack_filler_delay_spin = QSpinBox(audio_card)
        self.ack_filler_delay_spin.setRange(0, 10000)
        self.ack_filler_delay_spin.setSingleStep(100)
        self.ack_filler_delay_spin.setSuffix(" 毫秒（0 为关闭）")
        self.ack_filler_delay_spin.setValue(700)
        self.ack_filler_delay_spin.setToolTip(
            "你对着麦克风说完后，超过这个时间 AI 还没开口就先轻轻应一声（如“嗯？”）；设为 0 关闭。"
        )
        self.barge_in_checkbox = QCheckBox("允许主播说话时打断播放", audio_card)
        self.subtitle_port_spin = QSpinBox(audio_card)
        self.subtitle_port_spin.setRange(1024, 65535)
        self.subtitle_port_spin.setValue(8765)
        self.subtitle_port_spin.valueChanged.connect(self._update_subtitle_url)
        subtitle_port_row = QHBoxLayout()
        subtitle_port_row.setSpacing(8)
        subtitle_port_row.addWidget(self.subtitle_port_spin)
        self.subtitle_port_hint = QLabel("修改端口后重启软件生效", audio_card)
        self.subtitle_port_hint.setStyleSheet(MUTED_TEXT_STYLE)
        subtitle_port_row.addWidget(self.subtitle_port_hint)
        subtitle_port_row.addStretch(1)

        obs_browser_url_row = QHBoxLayout()
        obs_browser_url_row.setSpacing(8)
        self.obs_browser_url_edit = QLineEdit(audio_card)
        self.obs_browser_url_edit.setReadOnly(True)
        self.obs_browser_url_edit.setText("http://127.0.0.1:8766/obs-subtitle")
        self.obs_browser_url_edit.setToolTip(
            "运行 openvts-live web 后，将此 HTTP 地址填入 OBS「浏览器源」即可；"
            "页面会自动连接下方字幕 WebSocket 端口。"
            "也可运行 openvts-live subtitle-html 导出单文件 HTML。"
        )
        obs_browser_url_row.addWidget(self.obs_browser_url_edit, 1)
        self.obs_browser_copy_btn = PushButton("复制", audio_card)
        self.obs_browser_copy_btn.clicked.connect(self._on_copy_obs_browser_url)
        obs_browser_url_row.addWidget(self.obs_browser_copy_btn)

        subtitle_url_row = QHBoxLayout()
        subtitle_url_row.setSpacing(8)
        self.subtitle_url_edit = QLineEdit(audio_card)
        self.subtitle_url_edit.setReadOnly(True)
        self.subtitle_url_edit.setToolTip(
            "桌面端自带的实时字幕 WebSocket 地址（非网页地址，不能直接填入 OBS 浏览器源）；"
            "仅供 /obs-subtitle 字幕页或导出的单文件 HTML 连接使用。"
        )
        subtitle_url_row.addWidget(self.subtitle_url_edit, 1)
        self.subtitle_copy_btn = PushButton("复制", audio_card)
        self.subtitle_copy_btn.clicked.connect(self._on_copy_subtitle_url)
        subtitle_url_row.addWidget(self.subtitle_copy_btn)

        audio_form.addRow("语音输出设备", self.audio_device_combo)
        audio_form.addRow("麦克风输入设备", self.mic_device_combo)
        audio_form.addRow("回声冷却时间", self.echo_cooldown_spin)
        audio_form.addRow("主播说完后先应一声", self.ack_filler_delay_spin)
        audio_form.addRow("OBS 字幕端口", subtitle_port_row)
        audio_form.addRow("OBS 浏览器源地址", obs_browser_url_row)
        audio_form.addRow("字幕 WebSocket 地址（高级）", subtitle_url_row)
        audio_layout.addLayout(audio_form)
        audio_layout.addWidget(self.barge_in_checkbox)
        self.voice_pack_panel = VoicePackPanel(
            self.repo,
            audio_card,
            show_badges=True,
            hide_voice_badge=True,
        )
        self.voice_pack_panel.download_finished.connect(self.voice_pack_changed.emit)
        audio_layout.addWidget(self.voice_pack_panel)
        layout.addWidget(audio_card)

        # Unified 3-tier Voice Engine card (single install entry in-app)
        tts_card, tts_layout = make_card(page)
        self.tts_card = tts_card
        tts_title = QLabel("说话声音（语音引擎）", tts_card)
        tts_title.setToolTip(
            "唯一捏声与标准/中档直出：GPT-SoVITS v2ProPlus（标准档 CPU FP32 / 中档 GPU FP32）；"
            "高档 CosyVoice3、超高档 IndexTTS 2.5 保留原生直出。"
        )
        tts_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        tts_layout.addWidget(tts_title)

        tts_form = QFormLayout()
        tts_form.setSpacing(8)

        self._last_hardware_report: dict[str, Any] | None = None
        self.tts_tier_combo = QComboBox(tts_card)
        for tier_key in TTS_TIER_ORDER:
            caps = TTS_CAPABILITIES[tier_key]
            friendly = TIER_FRIENDLY_ZH.get(tier_key, caps.label_zh)
            if caps.implemented or tier_key == "low":
                self.tts_tier_combo.addItem(friendly, tier_key)
            else:
                self.tts_tier_combo.addItem(f"{friendly}（即将推出）", tier_key)
        self._apply_hardware_tier_gate()
        self.tts_tier_combo.currentIndexChanged.connect(self._on_tts_tier_changed)
        tts_form.addRow("语音档位", self.tts_tier_combo)

        self.tts_device_status_label = QLabel("", tts_card)
        self.tts_device_status_label.setWordWrap(True)
        self.tts_device_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        tts_form.addRow("", self.tts_device_status_label)

        self.tts_tier_notice_label = QLabel("", tts_card)
        self.tts_tier_notice_label.setWordWrap(True)
        self.tts_tier_notice_label.setStyleSheet("color: #b45309; font-size: 12px;")
        self.tts_tier_notice_label.setVisible(False)
        tts_form.addRow("", self.tts_tier_notice_label)

        self.tts_language_combo = QComboBox(tts_card)
        for lang_code, label in _TTS_LANGUAGE_LABELS:
            self.tts_language_combo.addItem(label, lang_code)
        self.tts_language_combo.currentIndexChanged.connect(self._on_tts_language_changed)
        tts_form.addRow("输出语言", self.tts_language_combo)

        self.tts_speed_mult_spin = QDoubleSpinBox(tts_card)
        self.tts_speed_mult_spin.setRange(0.50, 2.00)
        self.tts_speed_mult_spin.setSingleStep(0.05)
        self.tts_speed_mult_spin.setDecimals(2)
        self.tts_speed_mult_spin.setValue(1.00)
        tts_form.addRow("默认语速", self.tts_speed_mult_spin)

        speed_hint = QLabel(
            "1.0 为正常语速，调大说得更快、调小说得更慢。",
            tts_card,
        )
        speed_hint.setWordWrap(True)
        speed_hint.setStyleSheet(MUTED_TEXT_STYLE)
        tts_form.addRow("", speed_hint)
        tts_layout.addLayout(tts_form)

        pp_title = QLabel("声音润色（自动优化，推荐保持开启）", tts_card)
        pp_title.setStyleSheet("font-weight: 600; font-size: 12px; color: #374151;")
        tts_layout.addWidget(pp_title)
        pp_grid = QGridLayout()
        pp_grid.setSpacing(6)
        for idx, (key, label, tooltip) in enumerate(_POSTPROCESS_LABELS):
            cb = QCheckBox(label, tts_card)
            cb.setToolTip(tooltip)
            cb.setChecked(True)
            self._postprocess_checks[key] = cb
            pp_grid.addWidget(cb, idx // 3, idx % 3)
        tts_layout.addLayout(pp_grid)

        vl_row = QHBoxLayout()
        vl_row.setSpacing(8)
        self.voicelab_status_badge = QLabel("说话声音：尚未安装", tts_card)
        self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
        vl_row.addWidget(self.voicelab_status_badge)
        vl_row.addStretch(1)

        self.voicelab_install_btn = PrimaryPushButton(
            "安装说话声音",
            tts_card,
        )
        self.voicelab_install_btn.setToolTip("安装后 AI 才能开口发出声音。")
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

        self.gsv_advanced_group = QWidget(tts_card)
        gsv_adv_form = QFormLayout(self.gsv_advanced_group)
        gsv_adv_form.setContentsMargins(0, 4, 0, 4)
        gsv_adv_form.setSpacing(6)

        self.gsv_offline_dir_edit = QLineEdit(self.gsv_advanced_group)
        self.gsv_offline_dir_edit.setPlaceholderText(
            "留空会自动下载并支持断点续传（也可填本地离线模型目录）"
        )
        gsv_adv_form.addRow("离线权重目录（可选）", self.gsv_offline_dir_edit)

        self.gsv_code_dir_edit = QLineEdit(self.gsv_advanced_group)
        self.gsv_code_dir_edit.setPlaceholderText(
            "留空会自动准备所需源码（也可填本地推理源码目录）"
        )
        gsv_adv_form.addRow("精简源码目录（可选）", self.gsv_code_dir_edit)

        self.gsv_python_exe_edit = QLineEdit(self.gsv_advanced_group)
        self.gsv_python_exe_edit.setPlaceholderText(
            "留空则使用软件内置的语音运行环境（也可填自定义 python.exe 路径）"
        )
        gsv_adv_form.addRow("自定义 Python（可选）", self.gsv_python_exe_edit)

        self.gsv_gpu_backend_combo = QComboBox(self.gsv_advanced_group)
        self.gsv_gpu_backend_combo.addItem("自动探测（推荐）", "auto")
        self.gsv_gpu_backend_combo.addItem("NVIDIA CUDA", "cuda")
        self.gsv_gpu_backend_combo.addItem("AMD ROCm", "rocm")
        self.gsv_gpu_backend_combo.addItem("仅 CPU", "cpu")
        gsv_adv_form.addRow("中档加速后端", self.gsv_gpu_backend_combo)
        tts_layout.addWidget(self.gsv_advanced_group)

        vl_license = QLabel(
            "说明：当前版本支持标准、中档、高档、超高档四档中文/英语语音，日语（JP）暂未开放。"
            "首次使用某个档位时会按需下载所需组件（支持断点续传，也可使用本地目录），"
            "软件安装包本身不包含语音模型权重。高档与超高档可直接使用已定稿的参考音或单条 WAV。",
            tts_card,
        )
        vl_license.setToolTip(
            "技术详情：标准/中档使用 GPT-SoVITS v2ProPlus（CPU / 显卡加速）；"
            "高档使用 CosyVoice3-0.5B-2512 量化版；超高档使用 IndexTTS 2.5 Q8_0。"
            "使用第三方模型前请确认对应许可。旧版声音组件已升级，已有声线会保留。"
        )
        vl_license.setWordWrap(True)
        vl_license.setStyleSheet(MUTED_TEXT_STYLE)
        tts_layout.addWidget(vl_license)
        layout.addWidget(tts_card)

        dm_card, dm_layout = make_card(page)
        self.dm_card = dm_card
        dm_title = QLabel("弹幕接入（B站 / 抖音）", dm_card)
        dm_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #111827;")
        dm_layout.addWidget(dm_title)

        dm_form = QFormLayout()
        dm_form.setSpacing(8)
        self.dm_form = dm_form

        self.dm_enabled_cb = QCheckBox("启用弹幕接入", dm_card)
        dm_form.addRow("", self.dm_enabled_cb)

        self.bili_enabled_cb = QCheckBox("启用 B站 直播间弹幕", dm_card)
        self.bili_enabled_cb.toggled.connect(self._on_danmaku_platform_toggled)
        dm_form.addRow("B站", self.bili_enabled_cb)

        self.bili_mode_combo = QComboBox(dm_card)
        self.bili_mode_combo.addItem("网页协议（免密）", "web")
        self.bili_mode_combo.addItem("开放平台官方模式", "open_live")
        self.bili_mode_combo.currentIndexChanged.connect(self._update_danmaku_visibility)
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
        self.douyin_enabled_cb.toggled.connect(self._on_danmaku_platform_toggled)
        dm_form.addRow("抖音", self.douyin_enabled_cb)

        self.douyin_mode_combo = QComboBox(dm_card)
        self.douyin_mode_combo.addItem("本地转发服务", "relay_ws")
        self.douyin_mode_combo.addItem("从已打开的浏览器只读抓取", "cdp_bridge")
        self.douyin_mode_combo.setToolTip(
            "relay_ws 为本地转发服务；cdp_bridge 为浏览器只读模式（CDP）"
        )
        self.douyin_mode_combo.currentIndexChanged.connect(self._update_danmaku_visibility)
        dm_form.addRow("抖音接入方式", self.douyin_mode_combo)

        self.douyin_ws_url_edit = QLineEdit(dm_card)
        self.douyin_ws_url_edit.setPlaceholderText("默认本地地址（通常无需修改）")
        self.douyin_ws_url_edit.setToolTip("默认 ws://127.0.0.1:9527")
        dm_form.addRow("抖音转发地址", self.douyin_ws_url_edit)

        self.douyin_cdp_url_edit = QLineEdit(dm_card)
        self.douyin_cdp_url_edit.setPlaceholderText("默认本地地址（通常无需修改）")
        self.douyin_cdp_url_edit.setToolTip("默认 http://127.0.0.1:9222")
        dm_form.addRow("浏览器连接地址", self.douyin_cdp_url_edit)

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
        card_layout.addLayout(form)
        layout.addWidget(card)
        layout.addStretch(1)

        scroll.setWidget(page)
        return scroll

    def _update_subtitle_url(self) -> None:
        host = str(getattr(self._config.audio, "subtitle_host", "127.0.0.1") or "127.0.0.1").strip()
        if ":" in host and not (host.startswith("[") and host.endswith("]")):
            host = f"[{host}]"
        port = int(self.subtitle_port_spin.value())
        self.subtitle_url_edit.setText(f"ws://{host}:{port}")

    def _on_copy_obs_browser_url(self) -> None:
        url = self.obs_browser_url_edit.text().strip()
        if not url:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(url)
        self.obs_browser_copy_btn.setText("已复制")
        if self._obs_browser_copy_reset_timer is not None:
            with contextlib.suppress(RuntimeError):
                self._obs_browser_copy_reset_timer.stop()
            with contextlib.suppress(RuntimeError, TypeError):
                self._obs_browser_copy_reset_timer.timeout.disconnect()
            with contextlib.suppress(RuntimeError):
                self._obs_browser_copy_reset_timer.setParent(None)
                self._obs_browser_copy_reset_timer.deleteLater()
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self._reset_obs_browser_copy_btn)
        self._obs_browser_copy_reset_timer = timer
        timer.start(1500)
        InfoBar.success(
            title="已复制",
            content=f"已复制 OBS 浏览器源地址：{url}",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _reset_obs_browser_copy_btn(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.obs_browser_copy_btn.setText("复制")

    def _on_copy_subtitle_url(self) -> None:
        url = self.subtitle_url_edit.text().strip()
        if not url:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(url)
        self.subtitle_copy_btn.setText("已复制")
        if self._subtitle_copy_reset_timer is not None:
            with contextlib.suppress(RuntimeError):
                self._subtitle_copy_reset_timer.stop()
            with contextlib.suppress(RuntimeError, TypeError):
                self._subtitle_copy_reset_timer.timeout.disconnect()
            with contextlib.suppress(RuntimeError):
                self._subtitle_copy_reset_timer.setParent(None)
                self._subtitle_copy_reset_timer.deleteLater()
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self._reset_subtitle_copy_btn)
        self._subtitle_copy_reset_timer = timer
        timer.start(1500)
        InfoBar.success(
            title="已复制",
            content=f"已复制字幕 WebSocket 地址：{url}",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _reset_subtitle_copy_btn(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.subtitle_copy_btn.setText("复制")

    def _on_danmaku_platform_toggled(self, checked: bool) -> None:
        if checked and not self._loading_ui and not self.dm_enabled_cb.isChecked():
            self.dm_enabled_cb.setChecked(True)
        self._update_danmaku_visibility()

    def _update_danmaku_visibility(self) -> None:
        bili_on = self.bili_enabled_cb.isChecked()
        bili_mode = str(self.bili_mode_combo.currentData() or "web")
        self.dm_form.setRowVisible(self.bili_mode_combo, bili_on)
        self.dm_form.setRowVisible(self.bili_room_id_spin, bili_on and bili_mode == "web")
        bili_open = bili_on and bili_mode == "open_live"
        self.dm_form.setRowVisible(self.bili_app_id_edit, bili_open)
        self.dm_form.setRowVisible(self.bili_access_key_id_edit, bili_open)
        self.dm_form.setRowVisible(self.bili_access_key_secret_edit, bili_open)
        self.dm_form.setRowVisible(self.bili_auth_code_edit, bili_open)

        dy_on = self.douyin_enabled_cb.isChecked()
        dy_mode = str(self.douyin_mode_combo.currentData() or "relay_ws")
        self.dm_form.setRowVisible(self.douyin_mode_combo, dy_on)
        self.dm_form.setRowVisible(self.douyin_ws_url_edit, dy_on and dy_mode == "relay_ws")
        self.dm_form.setRowVisible(self.douyin_cdp_url_edit, dy_on and dy_mode == "cdp_bridge")

    def _load_values(self, cfg: AppConfig) -> None:
        self._loading_ui = True
        try:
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
            self._set_combo_data(
                self.role_effort_combo, cfg.llm.role_and_ingest.thinking_effort.value
            )
            self._set_combo_data(
                self.consol_effort_combo, cfg.llm.consolidation.thinking_effort.value
            )
            self.reuse_chat_checkbox.setChecked(cfg.llm.reuse_chat_model)
            self.stream_replies_cb.setChecked(bool(getattr(cfg.llm, "stream_replies", True)))
            self._llm_adv_manual_override = False
            self._set_llm_advanced_expanded(cfg.llm.provider_id == "custom")
            self._refresh_api_key_controls(cfg.llm.provider_id)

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
            self.ack_filler_delay_spin.setValue(
                max(0, min(10000, int(getattr(cfg.audio, "ack_filler_delay_ms", 700))))
            )
            self.barge_in_checkbox.setChecked(bool(cfg.audio.barge_in_enabled))
            self.subtitle_port_spin.setValue(max(1024, min(65535, int(cfg.audio.subtitle_port))))
            self._update_subtitle_url()

            self.data_dir_edit.setText(str(self.repo.base_dir.resolve()))
            self._set_combo_data(self.log_level_combo, cfg.log_level)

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
            self.dm_idle_heartbeat_spin.setValue(
                max(0.0, min(600.0, float(dm.idle_heartbeat_seconds)))
            )
            self._set_danmaku_position_ui(str(getattr(dm, "danmaku_position", "top_right")))
            self._update_danmaku_visibility()

            hw_report = self._apply_hardware_tier_gate(
                hardware_report=self._hardware_report
            )
            raw_tier = str(getattr(cfg.audio, "tts_tier", "low") or "low").strip().lower()
            from openvts_live.storage.hardware import resolve_allowed_tts_tier

            effective_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
                raw_tier, hardware_report=hw_report
            )
            self._prev_tts_tier = effective_tier
            self._set_combo_data(self.tts_tier_combo, effective_tier)
            if downgraded:
                self.tts_tier_notice_label.setText(f"{downgrade_reason}（保存后生效）")
                self.tts_tier_notice_label.setVisible(True)
            else:
                restrictions = dict(hw_report.get("tier_restrictions") or {})
                if restrictions:
                    summary_parts = [
                        f"「{VOICE_TIER_NAMES_ZH.get(str(t), str(t))}」：{msg}"
                        for t, msg in restrictions.items()
                    ]
                    self.tts_tier_notice_label.setText(
                        "你的显卡暂时用不了这些档位：" + "；".join(summary_parts)
                    )
                    self.tts_tier_notice_label.setVisible(True)
                else:
                    self.tts_tier_notice_label.clear()
                    self.tts_tier_notice_label.setVisible(False)
            from openvts_live.tts.engine import is_unsupported_jp_language, normalize_tts_language

            raw_loaded_lang = str(getattr(cfg.audio, "tts_language", "ZH") or "ZH").strip()
            try:
                loaded_lang = normalize_tts_language(raw_loaded_lang, allow_legacy_jp=True)
            except ValueError:
                loaded_lang = (
                    "JP"
                    if is_unsupported_jp_language(raw_loaded_lang)
                    else (raw_loaded_lang.upper() or "ZH")
                )
            if is_unsupported_jp_language(loaded_lang) and self.tts_language_combo.findData("JP") < 0:
                self.tts_language_combo.addItem("日语（JP · 当前版本暂不支持）", "JP")
            self._set_combo_data(self.tts_language_combo, loaded_lang)
            self.tts_speed_mult_spin.setValue(
                max(0.50, min(2.00, float(getattr(cfg.audio, "tts_speed_multiplier", 1.00))))
            )
            pp_cfg = getattr(cfg.audio, "tts_postprocess", None) or DEFAULT_POSTPROCESS_OPTIONS
            for key, cb in self._postprocess_checks.items():
                cb.setChecked(bool(pp_cfg.get(key, True)))
            self.gsv_offline_dir_edit.setText(
                str(getattr(cfg.audio, "tts_gpt_sovits_offline_dir", "") or "")
            )
            self.gsv_code_dir_edit.setText(
                str(getattr(cfg.audio, "tts_gpt_sovits_code_dir", "") or "")
            )
            self.gsv_python_exe_edit.setText(
                str(getattr(cfg.audio, "tts_gpt_sovits_python_exe", "") or "")
            )
            self._set_combo_data(
                self.gsv_gpu_backend_combo,
                str(getattr(cfg.audio, "tts_gpt_sovits_gpu_backend", "auto") or "auto").lower(),
            )
            self.schedule_voice_environment_refresh(
                runtime_dir=cfg.audio.tts_runtime_dir,
                render_placeholder=True,
            )
            self._update_url_preview()
        finally:
            self._loading_ui = False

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

    def _apply_hardware_tier_gate(
        self, *, hardware_report: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        from openvts_live.storage.hardware import probe_hardware

        hw_report = (
            hardware_report
            if hardware_report is not None
            else (self._hardware_report if self._hardware_report is not None else probe_hardware())
        )
        self._last_hardware_report = hw_report
        self._hardware_report = hw_report
        allowed_tiers = set(hw_report.get("allowed_tiers") or ("low",))
        restrictions = dict(hw_report.get("tier_restrictions") or {})
        tier_model = self.tts_tier_combo.model()
        for idx, tier_key in enumerate(TTS_TIER_ORDER):
            caps = TTS_CAPABILITIES[tier_key]
            allowed = tier_key in allowed_tiers
            friendly = TIER_FRIENDLY_ZH.get(tier_key, caps.label_zh)
            tech_tip = f"技术细节：{caps.label_zh}"
            if tier_key == "low":
                label = friendly
            elif not caps.implemented:
                label = f"{friendly}（即将推出）"
            elif not allowed:
                label = f"{friendly}（硬件受限）"
            else:
                label = friendly
            self.tts_tier_combo.setItemText(idx, label)
            if isinstance(tier_model, QStandardItemModel):
                item = tier_model.item(idx)
                if item is not None:
                    enabled = bool(caps.implemented and allowed)
                    item.setEnabled(enabled)
                    if not allowed:
                        item.setToolTip(
                            restrictions.get(tier_key, "当前硬件不满足该语音档位要求。")
                        )
                    elif not caps.implemented:
                        item.setToolTip("该档位将在后续版本开放。")
                    else:
                        item.setToolTip(tech_tip)
        return hw_report

    def _is_tier_runtime_ready(self, tier: str) -> tuple[bool, str]:
        from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

        return tts_tier_runtime_ready(
            tier,
            self._config.audio,
            data_dir=getattr(getattr(self, "repo", None), "base_dir", None)
            or getattr(getattr(self, "repo", None), "data_dir", None),
        )

    def _revert_tts_tier_combo(self, tier: str) -> None:
        idx = self.tts_tier_combo.findData(tier)
        if idx >= 0:
            self.tts_tier_combo.blockSignals(True)
            self.tts_tier_combo.setCurrentIndex(idx)
            self.tts_tier_combo.blockSignals(False)
        self._refresh_voicelab_status()
        if str(tier or "").strip().lower() in ("high", "xhigh"):
            self._refresh_tts_device_hint()
        else:
            self._set_device_hint_loading()
        self.schedule_voice_environment_refresh()

    def _persist_installed_tier(self, tier: str) -> None:
        cfg = self.repo.load_config()
        cfg.audio.tts_tier = tier  # type: ignore[assignment]
        self.repo.save_config(cfg)
        self._config.audio.tts_tier = tier  # type: ignore[assignment]
        self._prev_tts_tier = tier
        self.tts_tier_persisted.emit(tier)
        if callable(self._on_tier_persisted):
            self._on_tier_persisted(tier)

    def _on_tts_language_changed(self) -> None:
        if self._loading_ui:
            return
        self._refresh_voicelab_status()
        self.schedule_voice_environment_refresh()

    def _on_tts_tier_changed(self) -> None:
        if self._switching_tts_tier:
            return
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        status = self._refresh_voicelab_status()
        if selected_tier in ("high", "xhigh"):
            self._refresh_tts_device_hint()
        else:
            self._set_device_hint_loading()
        if self._loading_ui:
            return
        if not self.isVisible():
            self.schedule_voice_environment_refresh()
            return
        if selected_tier == self._prev_tts_tier:
            self.schedule_voice_environment_refresh()
            return
        if bool(status.get("blocked")):
            self._revert_tts_tier_combo(self._prev_tts_tier)
            return
        if bool(status.get("assets_ready")) and not bool(status.get("language_supported", True)):
            self._prev_tts_tier = selected_tier
            self.schedule_voice_environment_refresh()
            return
        self.schedule_voice_environment_refresh(check_tier_ready=True)

    def _finish_tier_switch_check(
        self, selected_tier: str, facts: Mapping[str, Any], status: Mapping[str, Any]
    ) -> None:
        if self._switching_tts_tier or self._loading_ui or not self.isVisible():
            return
        tier = str(selected_tier or "low").strip().lower()
        if tier != str(self.tts_tier_combo.currentData() or "low").strip().lower():
            return
        if tier == self._prev_tts_tier:
            return
        if bool(status.get("assets_ready")) and not bool(status.get("language_supported", True)):
            self._prev_tts_tier = tier
            return
        tier_ready = facts.get("tier_ready")
        if not isinstance(tier_ready, (tuple, list)) or len(tier_ready) < 2:
            return
        ready = bool(tier_ready[0])
        reason = str(tier_ready[1] or "")
        if ready:
            self._prev_tts_tier = tier
            return
        self._switching_tts_tier = True
        try:
            ok, _msg = prompt_and_install_voice_engine(
                self,
                tier=tier,
                runtime_dir=self._config.audio.tts_runtime_dir,
                reason=reason,
                audio_config=self._config.audio,
                data_dir=self._voice_data_dir(),
            )
            if ok:
                from openvts_live.tts.gpu_runtime import invalidate_gpu_runtime_cache

                invalidate_gpu_runtime_cache()
                self._persist_installed_tier(tier)
                self._refresh_voicelab_status()
                self.schedule_voice_environment_refresh()
            else:
                self._revert_tts_tier_combo(self._prev_tts_tier)
        finally:
            self._switching_tts_tier = False

    def _voice_data_dir(self) -> str | Path | None:
        return getattr(self.repo, "base_dir", None) or getattr(self.repo, "data_dir", None)

    def _voice_runtime_probe_gate(self, runtime_dir: str | None = None) -> dict[str, Any]:
        data_dir = self._voice_data_dir()
        if not data_dir:
            return {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }
        target = (
            runtime_dir if runtime_dir is not None else self._config.audio.tts_runtime_dir
        )
        try:
            from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

            return resolve_runtime_probe_gate(
                data_dir,
                audio_config=self._config.audio,
                runtime_dir=target,
            )
        except Exception:
            return {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }

    @staticmethod
    def _gate_hint_and_kind(gate: dict[str, Any]) -> tuple[str, bool]:
        return voice_gate_user_hint(gate), is_private_python_gate(gate)

    def _refresh_tts_device_hint(
        self, facts: Mapping[str, Any] | None = None
    ) -> None:
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        if not isinstance(facts, Mapping):
            data_dir: Any = None
            data_dir_fn = getattr(self, "_voice_data_dir", None)
            if callable(data_dir_fn):
                with contextlib.suppress(Exception):
                    data_dir = data_dir_fn()
            facts = _compute_voice_env_facts(
                data_dir=data_dir,
                audio_config=self._config.audio,
                runtime_dir=self._config.audio.tts_runtime_dir,
                tier=selected_tier,
                check_python_deps=False,
                need_device_hint=True,
                hardware_report=getattr(self, "_hardware_report", None),
            )
        gate = facts.get("gate")
        if not isinstance(gate, Mapping):
            gate = _default_probe_gate()
        if gate.get("blocked"):
            _set_hint(
                self.tts_device_status_label,
                voice_gate_user_hint(gate),
                voice_gate_tooltip(gate),
            )
            return
        from openvts_live.tts.gpu_runtime import (
            format_gpu_backend_label,
            resolve_inference_device,
        )

        gpu_rt = facts.get("gpu_rt")
        if gpu_rt is None and selected_tier in ("low", "medium"):
            from openvts_live.tts.gpu_runtime import TorchGPURuntime

            gpu_rt = TorchGPURuntime(
                available=False,
                backend="cpu",
                vendor="CPU",
                device="cpu",
                reason="当前使用 CPU 运行，未启用显卡加速。",
            )
        if selected_tier == "xhigh":
            idx_status = dict(facts.get("idx_status") or {"ready": False, "status": "missing"})
            overall = str(idx_status.get("status") or "missing").strip().lower()
            reasons = [str(r) for r in (idx_status.get("reasons") or ()) if str(r).strip()]
            actions = [str(a) for a in (idx_status.get("actions") or ()) if str(a).strip()]
            tooltip = (
                "超高档引擎：IndexTTS 2.5 Q8_0（22050 Hz · 分段输出 · 不支持原生笑声/吸气）。"
                f"\n{INDEXTTS25_LICENSE_NOTICE_ZH}"
            )
            if overall == "pass" and idx_status.get("ready"):
                _set_hint(
                    self.tts_device_status_label,
                    "超高档语音（IndexTTS 2.5）已就绪，当前使用电脑处理器运行（单条约 20–30 秒）。",
                    tooltip,
                )
            elif overall == "unverified":
                detail = "；".join(reasons[:2])
                tip = f"{tooltip}\n诊断详情：{detail}" if detail else tooltip
                _set_hint(
                    self.tts_device_status_label,
                    "超高档语音（IndexTTS 2.5）的显卡加速尚未验证，当前请使用 CPU 运行。",
                    tip,
                )
            elif overall == "degraded":
                detail = "；".join(reasons[:2])
                act = "；".join(actions[:1])
                tip = "\n".join(
                    part for part in (tooltip, f"诊断详情：{detail}" if detail else "", f"处理建议：{act}" if act else "") if part
                )
                _set_hint(
                    self.tts_device_status_label,
                    "超高档语音（IndexTTS 2.5）需要修复，请点下方按钮重新检查。",
                    tip,
                )
            else:
                _set_hint(
                    self.tts_device_status_label,
                    "超高档语音（IndexTTS 2.5）尚未安装；点下方按钮确认许可后可在线安装或离线导入。",
                    tooltip,
                )
            return
        if selected_tier == "high":
            c3_st = dict(facts.get("c3_st") or {"ready": False})
            if c3_st.get("ready"):
                be = str(c3_st.get("ggml_backend") or "vulkan").upper()
                main_text = (
                    "高档语音已就绪，当前使用电脑处理器运行（稍慢）。"
                    if be == "CPU"
                    else "高档语音已就绪，已启用显卡加速。"
                )
                _set_hint(
                    self.tts_device_status_label,
                    main_text,
                    f"CosyVoice3-0.5B-2512 量化版（{be} 后端，常驻原生推理进程，Vulkan 独显优先 / CPU 回退）；"
                    "中/英文定稿 24 kHz 参考音或单条 WAV 可直接使用；"
                    "多轨/内置音色捏声需另装标准档 GPT-SoVITS v2ProPlus。",
                )
            else:
                _set_hint(
                    self.tts_device_status_label,
                    "高档语音尚未安装；点击下方「安装高档语音」即可下载并配置（支持断点续传）。",
                    "CosyVoice3-0.5B-2512 量化版，约 0.9 GB（Q4_K_M GGUF + INT8 ONNX 前端 + GGML 运行时）；"
                    "仅支持中/英文，多轨捏声另需标准档 GPT-SoVITS。",
                )
            return
        if selected_tier == "medium":
            cfg_dev = str(getattr(self._config.audio, "tts_device", "auto") or "auto").strip()
            env_dev = os.environ.get("VOICELAB_DEVICE", "").strip()
            configured_device = (
                cfg_dev
                if cfg_dev.lower() not in ("", "auto", "自动")
                else (env_dev if env_dev else "gpu")
            )
            try:
                resolved = resolve_inference_device(
                    configured_device,
                    fallback_to_cpu=True,
                    runtime=gpu_rt,
                )
            except ValueError as exc:
                _set_hint(
                    self.tts_device_status_label,
                    "设置里填的显卡设备不对，会先用电脑处理器说话（回退到 CPU，稍慢）。",
                    f"推理设备配置无效：{exc}",
                )
                return

            if not resolved.used_cpu_fallback and resolved.backend != "cpu":
                backend_label = format_gpu_backend_label(resolved.backend, resolved.vendor)
                vram_text = (
                    f"（{gpu_rt.vram_total_mb / 1024.0:.1f} GB 显存）"
                    if gpu_rt.vram_total_mb
                    else ""
                )
                gpu_desc = f"{backend_label} · {resolved.gpu_name or 'GPU'}{vram_text}"
                tech = f"推理设备：{gpu_desc}"
                if selected_tier == "high":
                    tech += "，自动 FP16"
                _set_hint(
                    self.tts_device_status_label,
                    f"显卡加速：已开启（{resolved.gpu_name or '显卡'}）",
                    tech,
                )
                return

            if resolved.used_cpu_fallback and gpu_rt.available:
                _set_hint(
                    self.tts_device_status_label,
                    f"当前配置的推理设备（{resolved.requested}）不可用："
                    f"{resolved.fallback_reason}，将自动回退到 CPU 运行。"
                )
                return

            if resolved.backend == "cpu" and resolved.requested == "cpu":
                _set_hint(
                    self.tts_device_status_label,
                    "已设置为只用电脑处理器说话（CPU，稍慢）。",
                    "推理设备已手动指定为 cpu",
                )
                return
        elif gpu_rt.available:
            backend_label = format_gpu_backend_label(gpu_rt.backend, gpu_rt.vendor)
            vram_text = (
                f"（{gpu_rt.vram_total_mb / 1024.0:.1f} GB 显存）"
                if gpu_rt.vram_total_mb
                else ""
            )
            gpu_desc = f"{backend_label} · {gpu_rt.gpu_name or 'GPU'}{vram_text}"
            _set_hint(
                self.tts_device_status_label,
                f"标准档用电脑处理器说话；你的显卡（{gpu_rt.gpu_name or '显卡'}）可用，"
                "换成「中档」会更快。",
                f"可用 GPU：{gpu_desc}",
            )
            return

        hw_gpu: dict[str, Any] | None = None
        try:
            hw_report = facts.get("hardware_report")
            if not isinstance(hw_report, Mapping):
                from openvts_live.storage.hardware import probe_hardware

                hw_report = probe_hardware()
            cand = hw_report.get("best_gpu")
            if (
                isinstance(cand, dict)
                and cand.get("is_discrete")
                and not cand.get("is_virtual_filtered")
            ):
                hw_gpu = cand
        except Exception:
            hw_gpu = None

        if selected_tier in ("medium", "high"):
            if hw_gpu is not None:
                hw_name = str(hw_gpu.get("name") or "独立显卡")
                hw_vendor = str(hw_gpu.get("vendor") or "")
                accel = (
                    "AMD ROCm"
                    if hw_vendor == "AMD"
                    else ("NVIDIA CUDA" if hw_vendor == "NVIDIA" else "GPU")
                )
                _set_hint(
                    self.tts_device_status_label,
                    f"显卡加速：还没开启（检测到 {hw_name}），现在会先用电脑处理器说话（稍慢）。"
                    "点下方安装按钮即可开启。",
                    f"当前环境尚未启用 {accel} 版 PyTorch；未就绪前自动回退 CPU。",
                )
            else:
                _set_hint(
                    self.tts_device_status_label,
                    "这台电脑没有合适的独立显卡，会用电脑处理器说话（稍慢）。"
                    "建议使用「标准」档。",
                    "未检测到可用的 NVIDIA CUDA / AMD ROCm GPU，中/高档将自动回退到 CPU。",
                )
        else:
            if hw_gpu is not None:
                hw_name = str(hw_gpu.get("name") or "独立显卡")
                _set_hint(
                    self.tts_device_status_label,
                    f"标准档用电脑处理器说话；检测到独立显卡 {hw_name}，"
                    "换成「中档」可开启显卡加速。",
                    "推理设备：CPU（低档默认）",
                )
            else:
                _set_hint(
                    self.tts_device_status_label,
                    "标准档：用电脑处理器说话，任何电脑都能用。",
                    "推理设备：CPU（低档默认）",
                )

    def _set_device_hint_loading(self) -> None:
        _set_hint(
            self.tts_device_status_label,
            "正在检查显卡加速状态…",
            "正在检查本机显卡与语音组件状态，请稍候…",
        )

    def _stop_voice_env_worker(self) -> None:
        worker = self._voice_env_worker
        self._voice_env_worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_voice_env_status_ready)
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                _ACTIVE_VOICE_ENV_WORKERS.add(worker)

    def _on_voice_env_worker_finished(self) -> None:
        worker = self.sender()
        if isinstance(worker, _VoiceEnvStatusWorker) and self._voice_env_worker is worker:
            self._voice_env_worker = None

    def schedule_voice_environment_refresh(
        self,
        *,
        runtime_dir: str | None = None,
        render_placeholder: bool = False,
        check_tier_ready: bool = False,
    ) -> int:
        """Kick off an off-thread full voice/GPU status refresh with versioned results."""
        if bool(getattr(self, "_voice_env_closing", False)):
            return int(getattr(self, "_voice_env_seq", 0))
        self._stop_voice_env_worker()
        self._voice_env_seq = int(getattr(self, "_voice_env_seq", 0)) + 1
        request_id = self._voice_env_seq
        if render_placeholder:
            self.voicelab_status_badge.setText("说话声音 · 正在检查语音环境…")
            self.voicelab_status_badge.setToolTip("正在检查语音环境，请稍候…")
            self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
            self.voicelab_install_btn.setText("正在检查…")
            self._set_device_hint_loading()
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        audio_cfg = self._config.audio
        if hasattr(audio_cfg, "model_copy"):
            with contextlib.suppress(Exception):
                audio_cfg = audio_cfg.model_copy(deep=True)
        data_dir: Any = None
        data_dir_fn = getattr(self, "_voice_data_dir", None)
        if callable(data_dir_fn):
            with contextlib.suppress(Exception):
                data_dir = data_dir_fn()
        worker = _VoiceEnvStatusWorker(
            request_id,
            data_dir=data_dir,
            audio_config=audio_cfg,
            runtime_dir=(runtime_dir if runtime_dir is not None else self._config.audio.tts_runtime_dir),
            tier=selected_tier,
            hardware_report=self._hardware_report,
            check_tier_ready=bool(check_tier_ready),
        )
        _ACTIVE_VOICE_ENV_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_VOICE_ENV_WORKERS.discard(w))
        worker.finished.connect(self._on_voice_env_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(self._on_voice_env_status_ready)
        self._voice_env_worker = worker
        worker.start()
        return request_id

    def _on_voice_env_status_ready(self, request_id: int, facts_obj: object) -> None:
        worker = self.sender()
        if isinstance(worker, _VoiceEnvStatusWorker) and self._voice_env_worker is worker:
            self._voice_env_worker = None
        if int(request_id) != int(self._voice_env_seq):
            return
        if not isinstance(facts_obj, Mapping):
            return
        facts = dict(facts_obj)
        if facts.get("error"):
            self.voicelab_status_badge.setText("说话声音 · 检查未完成")
            self.voicelab_status_badge.setToolTip("检查语音环境时遇到问题，请点「重新检查 / 修复」重试。")
            self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
            _set_hint(
                self.tts_device_status_label,
                "检查语音环境时遇到问题，请点「重新检查 / 修复」重试。",
                str(facts.get("error") or ""),
            )
            return
        self._last_voice_env_facts = facts
        try:
            status = self._refresh_voicelab_status(facts=facts)
            self._refresh_tts_device_hint(facts=facts)
        except RuntimeError:
            return
        selected_tier = str(facts.get("tier") or "").strip().lower()
        if facts.get("tier_ready") is not None and selected_tier:
            self._finish_tier_switch_check(selected_tier, facts, status)

    def wait_for_voice_environment_refresh(self, timeout_ms: int = 3000) -> bool:
        """Process events until the in-flight voice environment probe finishes (tests)."""
        import time as _time

        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        deadline = _time.monotonic() + max(0, int(timeout_ms)) / 1000.0
        while _time.monotonic() < deadline:
            if app is not None:
                app.processEvents()
            worker = self._voice_env_worker
            if worker is None:
                if app is not None:
                    app.processEvents()
                return True
            if not worker.isRunning():
                if app is not None:
                    app.processEvents()
                if self._voice_env_worker is None:
                    return True
            _time.sleep(0.01)
        return self._voice_env_worker is None

    def _refresh_voicelab_status(
        self,
        runtime_dir: str | None = None,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        if facts is None:
            self._stop_voice_env_worker()
            self._voice_env_seq += 1
            data_dir: Any = None
            data_dir_fn = getattr(self, "_voice_data_dir", None)
            if callable(data_dir_fn):
                with contextlib.suppress(Exception):
                    data_dir = data_dir_fn()
            facts = _compute_voice_env_facts(
                data_dir=data_dir,
                audio_config=self._config.audio,
                runtime_dir=(runtime_dir if runtime_dir is not None else self._config.audio.tts_runtime_dir),
                tier=selected_tier,
                check_python_deps=False,
                need_device_hint=False,
                hardware_report=getattr(self, "_hardware_report", None),
            )
        target = (
            runtime_dir
            if runtime_dir is not None
            else str(facts.get("runtime_dir") or self._config.audio.tts_runtime_dir)
        )
        gate_obj = facts.get("gate")
        gate = dict(gate_obj) if isinstance(gate_obj, Mapping) else self._voice_runtime_probe_gate(target)
        if gate.get("blocked"):
            is_private_py = is_private_python_gate(gate)
            tier_name = {
                "low": "低档语音",
                "medium": "中档语音",
                "high": "高档语音",
                "xhigh": "超高档语音",
            }.get(selected_tier, "语音引擎")
            badge_suffix = voice_gate_badge_label(gate)
            btn_label = "重新检查 / 修复环境" if is_private_py else "检查数据目录 / 迁移"
            self.voicelab_status_badge.setText(f"说话声音 · {tier_name}：{badge_suffix}")
            self.voicelab_status_badge.setToolTip(voice_gate_tooltip(gate))
            self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
            self.voicelab_install_btn.setText(btn_label)
            blocked_status = voice_gate_blocked_status(gate)
            blocked_status["detail_zh"] = voice_gate_technical_detail(gate)
            return blocked_status
        from openvts_live.tts.engine import (
            SUPPORTED_TTS_LANGUAGES,
            UNSUPPORTED_JP_TTS_MESSAGE,
            is_unsupported_jp_language,
            normalize_tts_language,
        )

        ac = self._config.audio
        combo_lang = (
            self.tts_language_combo.currentData()
            if hasattr(self, "tts_language_combo")
            else None
        )
        raw_lang = str(combo_lang or getattr(ac, "tts_language", "ZH") or "ZH").strip()
        try:
            tts_lang = normalize_tts_language(raw_lang, allow_legacy_jp=True)
        except ValueError:
            tts_lang = raw_lang.upper() or "ZH"
        jp_unsupported = bool(
            is_unsupported_jp_language(raw_lang) or is_unsupported_jp_language(tts_lang)
        )
        language_supported = (not jp_unsupported) and (tts_lang in SUPPORTED_TTS_LANGUAGES)
        lang_error_zh = (
            UNSUPPORTED_JP_TTS_MESSAGE
            if jp_unsupported
            else (
                ""
                if language_supported
                else f"当前配置语言（{tts_lang}）暂不支持，请将输出语言切换为中文（ZH）或英语（EN）。"
            )
        )
        self.voicelab_status_badge.setToolTip("")
        if selected_tier == "xhigh":
            idx_fact = facts.get("idx_status")
            idx_status = dict(idx_fact) if isinstance(idx_fact, Mapping) else {"ready": False, "status": "missing"}
            overall = str(idx_status.get("status") or "missing").strip().lower()
            reasons = [str(r) for r in (idx_status.get("reasons") or ()) if str(r).strip()]
            xhigh_assets_ready = bool(overall == "pass" and idx_status.get("ready"))
            xhigh_tooltip = (
                "IndexTTS 2.5 Q8_0 · 本地 CPU 运行（分段输出，单条约 20–30 秒）；"
                "仅支持中/英文；使用前请确认模型许可。"
            )
            if xhigh_assets_ready and not language_supported:
                badge_lang_suffix = (
                    "日语（JP）暂不支持"
                    if jp_unsupported
                    else f"语言（{tts_lang}）暂不支持"
                )
                tip = (
                    "超高档语音已安装，但当前版本暂不开放日语（JP）语音合成，请将语言切换为中文（ZH）或英语（EN）。"
                    if jp_unsupported
                    else f"超高档语音已安装；{lang_error_zh}"
                )
                self.voicelab_status_badge.setText(
                    f"说话声音 · 超高档语音：{badge_lang_suffix}"
                )
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_install_btn.setText("重新检查 / 修复")
                idx_status["status"] = "unsupported_language"
                idx_status["summary_zh"] = tip
            elif xhigh_assets_ready:
                self.voicelab_status_badge.setText("说话声音 · 超高档语音：已就绪")
                self.voicelab_status_badge.setToolTip(xhigh_tooltip)
                self.voicelab_status_badge.setStyleSheet(READY_BADGE_STYLE)
                self.voicelab_install_btn.setText("重新检查 / 修复")
            elif overall == "unverified":
                tip_parts = list(reasons)
                if lang_error_zh:
                    tip_parts.append(lang_error_zh)
                self.voicelab_status_badge.setText("说话声音 · 超高档语音：显卡加速未验证")
                self.voicelab_status_badge.setToolTip(
                    "当前建议使用 CPU 运行。" + ("；" + "；".join(tip_parts) if tip_parts else "")
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_install_btn.setText("重新检查 / 修复")
            elif overall == "degraded":
                tip_parts = list(reasons)
                if lang_error_zh:
                    tip_parts.append(lang_error_zh)
                self.voicelab_status_badge.setText("说话声音 · 超高档语音：需要修复")
                self.voicelab_status_badge.setToolTip(
                    "请点「重新检查 / 修复」" + ("；" + "；".join(tip_parts) if tip_parts else "")
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_install_btn.setText("重新检查 / 修复")
            else:
                tip_parts = list(reasons)
                if lang_error_zh:
                    tip_parts.append(lang_error_zh)
                self.voicelab_status_badge.setText("说话声音 · 超高档语音：尚未安装")
                self.voicelab_status_badge.setToolTip(
                    "超高档语音（IndexTTS 2.5 Q8_0）尚未安装。"
                    "点击下方按钮确认许可后，可在线安装或离线导入。"
                    + ("；" + "；".join(tip_parts) if tip_parts else "")
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_install_btn.setText("安装 / 导入超高档语音")
            idx_status["assets_ready"] = xhigh_assets_ready
            idx_status["dependency_ready"] = xhigh_assets_ready
            idx_status["ready"] = bool(xhigh_assets_ready and language_supported)
            idx_status["tts_language"] = tts_lang
            idx_status["language_supported"] = language_supported
            idx_status["jp_unsupported"] = jp_unsupported
            idx_status["language_error_zh"] = lang_error_zh
            if hasattr(self, "gsv_advanced_group"):
                self.gsv_advanced_group.setVisible(False)
            return idx_status

        gsv_fact = facts.get("gsv_st")
        gsv_st = dict(gsv_fact) if isinstance(gsv_fact, Mapping) else {"ready": False}
        c3_fact = facts.get("c3_st")
        c3_st = dict(c3_fact) if isinstance(c3_fact, Mapping) else {"ready": False}
        gsv_ready = bool(gsv_st.get("ready"))
        gsv_be = str(getattr(ac, "tts_gpt_sovits_gpu_backend", "auto") or "auto").upper()
        cosy3_ready = bool(c3_st.get("ready"))

        if hasattr(self, "gsv_advanced_group"):
            self.gsv_advanced_group.setVisible(selected_tier in ("low", "medium"))
        if selected_tier == "medium":
            gsv_ret = dict(gsv_st)
            gsv_ret.setdefault("engine", "gpt_sovits_v2proplus")
            if not gsv_ready:
                base_tip = str(gsv_st.get("reason_zh") or "").strip()
                detail = f"{base_tip}；{lang_error_zh}" if (base_tip and lang_error_zh) else (base_tip or lang_error_zh)
                tip = "中档语音（GPT-SoVITS v2ProPlus）尚未就绪。" + (f"\n{detail}" if detail else "")
                self.voicelab_status_badge.setText(
                    "说话声音 · 中档语音：尚未就绪"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_install_btn.setText("安装 / 修复中档语音")
            elif not language_supported:
                badge_lang_suffix = (
                    "日语（JP）暂不支持"
                    if jp_unsupported
                    else f"语言（{tts_lang}）暂不支持"
                )
                tip = (
                    "中档语音已安装，但当前版本暂不开放日语（JP）语音合成，请将语言切换为中文（ZH）或英语（EN）。"
                    if jp_unsupported
                    else f"中档语音已安装；{lang_error_zh}"
                )
                self.voicelab_status_badge.setText(
                    f"说话声音 · 中档语音：{badge_lang_suffix}"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_install_btn.setText("重新检查 / 修复")
                gsv_ret["status"] = "unsupported_language"
                gsv_ret["summary_zh"] = tip
            else:
                self.voicelab_status_badge.setText("说话声音 · 中档语音：已就绪")
                self.voicelab_status_badge.setStyleSheet(READY_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(
                    f"GPT-SoVITS v2ProPlus（{gsv_be}，实时显卡加速；不可用时回退 CPU）"
                    + (f"\n{gsv_st.get('reason_zh')}" if str(gsv_st.get("reason_zh") or "").strip() else "")
                )
                self.voicelab_install_btn.setText("重新检查 / 修复")
            gsv_ret["assets_ready"] = gsv_ready
            gsv_ret["dependency_ready"] = gsv_ready
            gsv_ret["ready"] = bool(gsv_ready and language_supported)
            gsv_ret["tts_language"] = tts_lang
            gsv_ret["language_supported"] = language_supported
            gsv_ret["jp_unsupported"] = jp_unsupported
            gsv_ret["language_error_zh"] = lang_error_zh
            return gsv_ret
        elif selected_tier == "high":
            c3_be = str(c3_st.get("ggml_backend") or "vulkan").upper()
            high_summary_zh = ""
            if cosy3_ready and not language_supported:
                badge_lang_suffix = (
                    "日语（JP）暂不支持"
                    if jp_unsupported
                    else f"语言（{tts_lang}）暂不支持"
                )
                high_summary_zh = (
                    "高档语音已安装，但当前版本暂不开放日语（JP）语音合成，请将语言切换为中文（ZH）或英语（EN）。"
                    if jp_unsupported
                    else f"高档语音已安装；{lang_error_zh}"
                )
                self.voicelab_status_badge.setText(
                    f"说话声音 · 高档语音：{badge_lang_suffix}"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(high_summary_zh)
                self.voicelab_install_btn.setText("重新检查 / 修复")
            elif cosy3_ready:
                self.voicelab_status_badge.setText("说话声音 · 高档语音：已就绪")
                self.voicelab_status_badge.setStyleSheet(READY_BADGE_STYLE)
                gsv_note = (
                    "多轨/内置音色捏声（GPT-SoVITS v2ProPlus）已就绪。"
                    if gsv_ready
                    else "如需多轨/内置音色捏声，请另装标准档 GPT-SoVITS v2ProPlus。"
                )
                self.voicelab_status_badge.setToolTip(
                    f"CosyVoice3-0.5B-2512 量化版（{c3_be} 后端）。"
                    f"中/英文定稿 24 kHz 参考音或单条 WAV 可直接使用。{gsv_note}"
                )
                self.voicelab_install_btn.setText("重新检查 / 修复")
            else:
                base_tip = (
                    "点击「安装高档语音」下载约 0.9 GB 组件"
                    "（CosyVoice3-0.5B-2512 量化版，支持断点续传，仅支持中/英文）。"
                )
                tip = f"{base_tip} {lang_error_zh}" if lang_error_zh else base_tip
                self.voicelab_status_badge.setText(
                    "说话声音 · 高档语音：尚未安装"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_install_btn.setText("安装高档语音")
            high_ret: dict[str, Any] = {
                "ready": bool(cosy3_ready and language_supported),
                "assets_ready": cosy3_ready,
                "dependency_ready": cosy3_ready,
                "cosyvoice3_ready": cosy3_ready,
                "cosyvoice3_status": c3_st,
                "engine": "cosyvoice3",
                "tts_language": tts_lang,
                "language_supported": language_supported,
                "jp_unsupported": jp_unsupported,
                "language_error_zh": lang_error_zh,
            }
            if cosy3_ready and not language_supported:
                high_ret["status"] = "unsupported_language"
                high_ret["summary_zh"] = high_summary_zh
            return high_ret
        else:
            gsv_ret = dict(gsv_st)
            gsv_ret.setdefault("engine", "gpt_sovits_v2proplus")
            if gsv_ready and not language_supported:
                badge_lang_suffix = (
                    "日语（JP）暂不支持"
                    if jp_unsupported
                    else f"语言（{tts_lang}）暂不支持"
                )
                tip = (
                    "标准档语音已安装，但当前版本暂不开放日语（JP）语音合成，请将语言切换为中文（ZH）或英语（EN）。"
                    if jp_unsupported
                    else f"标准档语音已安装；{lang_error_zh}"
                )
                self.voicelab_status_badge.setText(
                    f"说话声音 · 标准档语音：{badge_lang_suffix}"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_install_btn.setText("重新检查 / 修复")
                gsv_ret["status"] = "unsupported_language"
                gsv_ret["summary_zh"] = tip
            elif gsv_ready:
                self.voicelab_status_badge.setText("说话声音 · 标准档语音：已就绪")
                self.voicelab_status_badge.setStyleSheet(READY_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(
                    "GPT-SoVITS v2ProPlus（CPU 运行，约 20–30 秒一条）"
                    + (f"\n{gsv_st.get('reason_zh')}" if str(gsv_st.get("reason_zh") or "").strip() else "")
                )
                self.voicelab_install_btn.setText("重新检查 / 修复")
            else:
                base_tip = str(gsv_st.get("reason_zh") or "").strip()
                detail = f"{base_tip}；{lang_error_zh}" if (base_tip and lang_error_zh) else (base_tip or lang_error_zh)
                tip = "标准档语音（GPT-SoVITS v2ProPlus）尚未就绪。" + (f"\n{detail}" if detail else "")
                self.voicelab_status_badge.setText(
                    "说话声音 · 标准档语音：尚未就绪"
                )
                self.voicelab_status_badge.setStyleSheet(MISSING_BADGE_STYLE)
                self.voicelab_status_badge.setToolTip(tip)
                self.voicelab_install_btn.setText("安装 / 修复标准档语音")
            gsv_ret["assets_ready"] = gsv_ready
            gsv_ret["dependency_ready"] = gsv_ready
            gsv_ret["ready"] = bool(gsv_ready and language_supported)
            gsv_ret["tts_language"] = tts_lang
            gsv_ret["language_supported"] = language_supported
            gsv_ret["jp_unsupported"] = jp_unsupported
            gsv_ret["language_error_zh"] = lang_error_zh
            return gsv_ret

    def _on_voicelab_install_clicked(self) -> None:
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        gate = self._voice_runtime_probe_gate()
        if gate.get("blocked"):
            hint, _is_private_py = self._gate_hint_and_kind(gate)
            self._refresh_voicelab_status()
            self.schedule_voice_environment_refresh()
            self.voicelab_progress_label.setText(hint)
            self.voicelab_progress_label.setToolTip(voice_gate_tooltip(gate))
            self.voicelab_progress_label.setVisible(True)
            self.voicelab_progress_bar.setVisible(False)
            self.voicelab_cancel_btn.setVisible(False)
            return
        status = self._refresh_voicelab_status()
        lang_supported = (
            bool(status.get("language_supported", True))
            if isinstance(status, dict)
            else True
        )
        jp_unsupported = (
            bool(status.get("jp_unsupported", False))
            if isinstance(status, dict)
            else False
        )
        if not lang_supported or jp_unsupported:
            lang_msg = (
                str(status.get("language_error_zh") or "").strip()
                if isinstance(status, dict)
                else ""
            ) or (
                "当前版本暂不开放日语（JP）语音合成，"
                "请将上方「输出语言」切换为中文（ZH）或英语（EN）。"
            )
            self.voicelab_progress_label.setText(lang_msg)
            self.voicelab_progress_label.setVisible(True)
            self.voicelab_progress_bar.setVisible(False)
            self.voicelab_cancel_btn.setVisible(False)
            if hasattr(self, "tts_language_combo"):
                with contextlib.suppress(RuntimeError):
                    self.tts_language_combo.setFocus()
            return
        title, body = build_voice_install_confirm_copy(
            selected_tier,
            indextts25_status=(status if selected_tier == "xhigh" else None),
        )
        confirmed = ask_confirm(
            self,
            title,
            body,
            confirm_text="已知晓许可并继续" if selected_tier == "xhigh" else "同意并安装",
            cancel_text="取消",
        )
        if not confirmed:
            return
        self._start_voicelab_install(
            tier=selected_tier,
            license_acknowledged=(selected_tier == "xhigh"),
        )

    def _start_voicelab_install(
        self, *, tier: str | None = None, license_acknowledged: bool = False
    ) -> None:
        self._stop_voicelab_worker()
        selected_tier = (
            str(tier).strip().lower()
            if tier is not None
            else str(self.tts_tier_combo.currentData() or "low").strip().lower()
        )
        gate = self._voice_runtime_probe_gate()
        if gate.get("blocked"):
            hint, _is_private_py = self._gate_hint_and_kind(gate)
            self._refresh_voicelab_status()
            self.schedule_voice_environment_refresh()
            self.voicelab_progress_label.setText(hint)
            self.voicelab_progress_label.setToolTip(voice_gate_tooltip(gate))
            self.voicelab_progress_label.setVisible(True)
            self.voicelab_progress_bar.setVisible(False)
            self.voicelab_cancel_btn.setVisible(False)
            self.voicelab_install_btn.setEnabled(True)
            return
        pre_status = self._refresh_voicelab_status()
        if isinstance(pre_status, dict) and (
            not bool(pre_status.get("language_supported", True))
            or bool(pre_status.get("jp_unsupported", False))
        ):
            lang_msg = str(pre_status.get("language_error_zh") or "").strip() or (
                "当前版本暂不开放日语（JP）语音合成，"
                "请将上方「输出语言」切换为中文（ZH）或英语（EN）。"
            )
            self.voicelab_progress_label.setText(lang_msg)
            self.voicelab_progress_label.setVisible(True)
            self.voicelab_progress_bar.setVisible(False)
            self.voicelab_cancel_btn.setVisible(False)
            self.voicelab_install_btn.setEnabled(True)
            if hasattr(self, "tts_language_combo"):
                with contextlib.suppress(RuntimeError):
                    self.tts_language_combo.setFocus()
            return
        with contextlib.suppress(Exception):
            from openvts_live.storage.storage_migration import migration_block_message

            block_message = migration_block_message(self.repo.base_dir)
            if block_message:
                log_path = _append_voice_install_failure_log(
                    self.repo.base_dir,
                    tier=selected_tier,
                    message=block_message,
                )
                self.voicelab_progress_label.setText(
                    _append_log_path_hint(block_message, log_path)
                )
                self.voicelab_progress_label.setVisible(True)
                self.voicelab_progress_bar.setVisible(False)
                self.voicelab_cancel_btn.setVisible(False)
                self.voicelab_install_btn.setEnabled(True)
                return
        from openvts_live.storage.runtime_paths import resolve_console_python_exe

        raw_rt = str(self._config.audio.tts_runtime_dir or "").strip()
        runtime_dir = (
            str(Path(raw_rt).expanduser().resolve()) if raw_rt else raw_rt
        )
        self.voicelab_install_btn.setEnabled(False)
        self.voicelab_cancel_btn.setVisible(False)
        self.voicelab_progress_bar.setVisible(False)
        self.voicelab_progress_label.setText("请选择下载来源并开始下载…")
        self.voicelab_progress_label.setVisible(True)
        combo_lang = (
            self.tts_language_combo.currentData()
            if hasattr(self, "tts_language_combo")
            else None
        )
        selected_language = str(
            combo_lang or getattr(self._config.audio, "tts_language", "ZH") or "ZH"
        ).strip()
        install_audio_config = self._config.audio.model_copy(
            deep=True,
            update={"tts_language": selected_language, "tts_tier": selected_tier},
        )
        dialog = VoiceInstallProgressDialog(
            self,
            tier=selected_tier,
            runtime_dir=runtime_dir,
            python_exe=resolve_console_python_exe(sys.executable),
            license_acknowledged=license_acknowledged,
            data_root=str(self.repo.base_dir),
            audio_config=install_audio_config,
        )
        try:
            ok, msg = dialog.run_install()
        finally:
            dialog.deleteLater()
            self.voicelab_install_btn.setEnabled(True)
        from openvts_live.tts.gpu_runtime import invalidate_gpu_runtime_cache

        invalidate_gpu_runtime_cache()
        if ok:
            self.voicelab_progress_label.setText(
                msg or "语音引擎已就绪，保存设置后立即生效。"
            )
            self.voicelab_progress_label.setVisible(True)
            tier_value = str(selected_tier)
            if tier_value == str(self.tts_tier_combo.currentData() or "").strip().lower():
                self._prev_tts_tier = tier_value
            self.voice_pack_changed.emit(True)
        elif msg:
            self.voicelab_progress_label.setText(msg)
            self.voicelab_progress_label.setVisible(True)
        self._refresh_voicelab_status()
        self.schedule_voice_environment_refresh()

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

    def _on_voicelab_progress_detail(self, snapshot: object) -> None:
        from openvts_live.storage.download_sources import (
            InstallProgressSnapshot,
            format_bytes_amount,
            format_speed_amount,
        )

        if not isinstance(snapshot, InstallProgressSnapshot):
            return
        parts: list[str] = []
        if snapshot.package_total_bytes and snapshot.package_downloaded_bytes is not None:
            parts.append(
                f"整包 {format_bytes_amount(snapshot.package_downloaded_bytes)} / "
                f"{format_bytes_amount(snapshot.package_total_bytes)}"
            )
        elif snapshot.package_downloaded_bytes is not None:
            parts.append(
                f"整包已下载 {format_bytes_amount(snapshot.package_downloaded_bytes)}（总大小未知）"
            )
        if snapshot.current_file:
            parts.append(
                f"当前文件 {snapshot.current_file} "
                f"{format_bytes_amount(snapshot.file_downloaded_bytes)}"
            )
        speed = format_speed_amount(snapshot.speed_bps)
        if speed:
            parts.append(f"速度 {speed}")
        if snapshot.actual_source:
            parts.append(f"实际来源 {snapshot.actual_source}")
        if parts:
            self.voicelab_progress_label.setToolTip(" · ".join(parts))

    def _on_voicelab_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        self._voicelab_worker = None
        self.voicelab_install_btn.setEnabled(True)
        self.voicelab_cancel_btn.setVisible(False)
        self.voicelab_progress_bar.setVisible(False)
        from openvts_live.tts.gpu_runtime import invalidate_gpu_runtime_cache

        invalidate_gpu_runtime_cache()
        self._refresh_voicelab_status()
        self.schedule_voice_environment_refresh()
        if data.get("success"):
            done_msg = str(data.get("message_zh") or "语音引擎已就绪，保存设置后立即生效。")
            self.voicelab_progress_label.setText(done_msg)
            tier = str(data.get("tier") or "")
            if tier and tier == str(self.tts_tier_combo.currentData() or "").strip().lower():
                self._prev_tts_tier = tier
            self.voice_pack_changed.emit(True)
            status = data.get("status") if isinstance(data.get("status"), dict) else {}
            if tier in ("medium", "high") and not bool(status.get("gpu_available")):
                InfoBar.warning(
                    title="已安装，但还没用上显卡加速",
                    content="现在会先用电脑处理器说话（稍慢）。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            else:
                InfoBar.success(
                    title="安装完成",
                    content=done_msg,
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
        with contextlib.suppress(RuntimeError):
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
        if provider_id == "custom":
            self._set_llm_advanced_expanded(True)
        elif not self._llm_adv_manual_override:
            self._set_llm_advanced_expanded(False)
        self._refresh_api_key_controls(provider_id)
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

    def _current_llm_signature(self) -> str:
        return llm_connection_signature(
            provider_id=str(self.provider_combo.currentData()),
            protocol=self._current_protocol(),
            base_url=self.base_url_edit.text().strip(),
            api_key=self.api_key_edit.text().strip(),
            model=self.chat_model_combo.currentText().strip(),
        )

    def _capture_ping_identity(self) -> dict[str, Any]:
        """Snapshot the LLM fields being pinged so results are attributed correctly."""
        protocol = self._current_protocol()
        provider_id = str(self.provider_combo.currentData())
        raw_url = self.base_url_edit.text().strip()
        api_key = self.api_key_edit.text().strip()
        model = self.chat_model_combo.currentText().strip()
        return {
            "signature": llm_connection_signature(
                provider_id=provider_id,
                protocol=protocol,
                base_url=raw_url,
                api_key=api_key,
                model=model,
            ),
            "provider_id": provider_id,
            "protocol": protocol,
            "base_url": raw_url,
            "api_key": api_key,
            "model": model,
        }

    def _on_test_connection(self) -> None:
        self._stop_ping_worker()
        self._save_after_ping = False
        identity = self._capture_ping_identity()
        self._pending_ping = identity

        if self._ping_handler is not None:
            result = self._ping_handler(
                base_url=identity["base_url"],
                api_key=identity["api_key"],
                protocol=identity["protocol"],
                model=identity["model"],
                provider_id=identity["provider_id"],
            )
            self._apply_ping_result(result)
            return

        self._set_ping_busy(True, saving=False)
        self.ping_status_label.setText("正在测试连接...")
        self.ping_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        worker = _PingWorker(
            base_url=identity["base_url"],
            api_key=identity["api_key"],
            protocol=identity["protocol"],
            model=identity["model"],
            provider_id=identity["provider_id"],
            parent=None,
        )
        _ACTIVE_PING_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PING_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(self._apply_ping_result)
        self._ping_worker = worker
        worker.start()

    def _set_ping_busy(self, busy: bool, *, saving: bool = False) -> None:
        self.save_btn.setEnabled(not busy)
        self.apply_btn.setEnabled(not busy)
        self.test_btn.setEnabled(not busy)
        if busy and saving and not self._close_after_save:
            self.apply_btn.setText("正在测试连接…")
            self.save_btn.setText("保存设置")
        elif busy and saving:
            self.save_btn.setText("正在测试连接…")
            self.apply_btn.setText("应用")
        else:
            self.save_btn.setText("保存设置")
            self.apply_btn.setText("应用")
        enabled = not busy
        for widget in (
            self.provider_combo,
            self.protocol_combo,
            self.base_url_edit,
            self.chat_model_combo,
        ):
            widget.setEnabled(enabled)
        if busy:
            self.api_key_edit.setEnabled(False)
            self.api_key_link_btn.setEnabled(False)
        else:
            self._refresh_api_key_controls()

    def _set_save_testing_busy(self, busy: bool) -> None:
        self._set_ping_busy(busy, saving=True)

    def _stop_ping_worker(self) -> None:
        self._save_after_ping = False
        self._pending_ping = None
        self._set_save_testing_busy(False)
        worker = self._ping_worker
        self._ping_worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._apply_ping_result)
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                worker.setParent(None)
                _ACTIVE_PING_WORKERS.add(worker)

    def _has_running_install(self) -> bool:
        worker = self._voicelab_worker
        if worker is not None:
            with contextlib.suppress(RuntimeError):
                if worker.isRunning():
                    return True
        panel_running = getattr(self.voice_pack_panel, "is_download_running", None)
        return bool(callable(panel_running) and panel_running())

    def _confirm_close_during_install(self) -> bool:
        """Ask before a close/save would cancel a running multi-GB voice download.

        Returns True when closing may proceed. Only prompts once per close attempt
        and only for a visible dialog (programmatic teardown never blocks).
        """
        if self._install_interrupt_confirmed:
            return True
        if not self.isVisible() or not self._has_running_install():
            return True
        ok = ask_confirm(
            self,
            "语音组件还在下载",
            "语音组件正在下载安装中，确定中断并关闭吗？\n"
            "现在关闭会中断下载，已下载的部分可能需要重来。",
            confirm_text="中断并关闭",
            cancel_text="继续下载",
        )
        if ok:
            self._install_interrupt_confirmed = True
        return ok

    def done(self, result: int) -> None:
        if not self._confirm_close_during_install():
            return
        self._voice_env_closing = True
        self._clear_section_highlight()
        self._stop_voice_env_worker()
        self._stop_ping_worker()
        self._stop_voicelab_worker()
        self._stop_audio_devices_worker()
        self.voice_pack_panel.shutdown_worker(wait_ms=0)
        if result != int(QDialog.DialogCode.Accepted) and self._vts_controller is not None:
            clear_fn = getattr(self._vts_controller, "clear_attention_gaze", None)
            if callable(clear_fn):
                clear_fn()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._confirm_close_during_install():
            event.ignore()
            return
        self._voice_env_closing = True
        self._clear_section_highlight()
        self._stop_voice_env_worker()
        self._stop_ping_worker()
        self._stop_voicelab_worker()
        self._stop_audio_devices_worker()
        self.voice_pack_panel.shutdown_worker(wait_ms=0)
        if self._vts_controller is not None:
            clear_fn = getattr(self._vts_controller, "clear_attention_gaze", None)
            if callable(clear_fn):
                clear_fn()
        super().closeEvent(event)

    def _apply_ping_result(self, result: PingResult) -> None:
        save_after = self._save_after_ping
        self._save_after_ping = False
        self._ping_worker = None
        pinged = self._pending_ping or self._capture_ping_identity()
        self._pending_ping = None
        self._set_save_testing_busy(False)

        changed_mid_ping = self._current_llm_signature() != pinged["signature"]
        raw_detail = str(result.error_detail or "").strip()
        detail = redact_secret(raw_detail, pinged["api_key"]) if raw_detail else ""
        if detail:
            logger.warning("LLM probe detail: %s", detail)

        if changed_mid_ping:
            # The fields changed while the test was running: never attribute this result
            # to the new values and never write the old ping's normalized URL back.
            notice = (
                "配置在测试期间已更改，请重新保存。"
                if save_after
                else "配置在测试期间已更改，请重新测试。"
            )
            self.ping_status_label.setText(notice)
            self.ping_status_label.setToolTip("")
            self.ping_status_label.setStyleSheet(
                "color: #b45309; font-size: 12px; font-weight: 600;"
            )
        elif result.ok:
            current = self.base_url_edit.text().strip()
            candidate = result.normalized_url or ""
            if "[REDACTED]" in candidate:
                # Never write redacted secrets back into the editable URL field;
                # normalize the pinged real URL locally instead.
                candidate, _ = normalize_endpoint_url(
                    pinged["base_url"],
                    pinged["protocol"],
                    pinged["provider_id"],
                )
            if candidate and candidate != current:
                self.base_url_edit.setText(candidate)
            self.ping_status_label.setText(result.message)
            self.ping_status_label.setToolTip("")
            self.ping_status_label.setStyleSheet(
                "color: #047857; font-size: 12px; font-weight: 600;"
            )
        else:
            self.ping_status_label.setText(result.message)
            self.ping_status_label.setToolTip(detail)
            self.ping_status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")

        record_llm_probe_result(
            self.repo,
            provider_id=pinged["provider_id"],
            protocol=pinged["protocol"],
            base_url=pinged["base_url"],
            api_key=pinged["api_key"],
            model=pinged["model"],
            ok=bool(result.ok),
            message=result.message,
        )
        self.llm_probe_changed.emit(bool(result.ok), result.message, pinged["signature"])

        if save_after:
            close_dialog = self._close_after_save
            if changed_mid_ping:
                # Dialog stays open: a later close must ask about the install again.
                if close_dialog:
                    self._install_interrupt_confirmed = False
                self.open_tab(TAB_LLM)
                return
            if result.ok or self._confirm_save_despite_ping_failure(result.message):
                self._commit_save(close_dialog=close_dialog)
            else:
                if close_dialog:
                    self._install_interrupt_confirmed = False
                self.open_tab(TAB_LLM)

    def _confirm_save_despite_ping_failure(self, message: str) -> bool:
        reason = shorten_error_reason(message, max_len=80)
        box = QMessageBox(self)
        box.setWindowTitle("大模型连接测试未通过")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(
            f"保存前测试没能连上大模型：{reason}\n\n"
            "建议返回修改地址或密钥；如果是离线环境，也可以选择「仍然保存」。"
        )
        back_btn = box.addButton("返回修改", QMessageBox.ButtonRole.RejectRole)
        force_btn = box.addButton("仍然保存", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(back_btn)
        box.setEscapeButton(back_btn)
        box.exec()
        return box.clickedButton() is force_btn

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
        cfg.llm.stream_replies = self.stream_replies_cb.isChecked()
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
        cfg.audio.ack_filler_delay_ms = int(self.ack_filler_delay_spin.value())
        cfg.audio.barge_in_enabled = self.barge_in_checkbox.isChecked()
        cfg.audio.subtitle_port = self.subtitle_port_spin.value()
        selected_tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        effective_tier, _downgraded, _reason = resolve_allowed_tts_tier(
            selected_tier,
            hardware_report=self._last_hardware_report,
        )
        cfg.audio.tts_tier = effective_tier  # type: ignore[assignment]
        cfg.audio.tts_language = str(self.tts_language_combo.currentData() or "ZH")  # type: ignore[assignment]
        cfg.audio.tts_speed_multiplier = round(float(self.tts_speed_mult_spin.value()), 2)
        cfg.audio.tts_postprocess = {
            key: self._postprocess_checks[key].isChecked() for key in STAGE_ORDER
        }
        if hasattr(self, "gsv_offline_dir_edit"):
            cfg.audio.tts_gpt_sovits_offline_dir = self.gsv_offline_dir_edit.text().strip()
            cfg.audio.tts_gpt_sovits_code_dir = self.gsv_code_dir_edit.text().strip()
            cfg.audio.tts_gpt_sovits_python_exe = self.gsv_python_exe_edit.text().strip()
            cfg.audio.tts_gpt_sovits_gpu_backend = (
                str(self.gsv_gpu_backend_combo.currentData() or "auto").strip().lower()
            )  # type: ignore[assignment]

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

    def _commit_save(self, *, close_dialog: bool = True) -> None:
        cfg = self.build_config()
        self.repo.save_config(cfg)
        self._config = cfg.model_copy(deep=True)
        self._initial_llm_sig = self._current_llm_signature()
        if close_dialog:
            self.config_saved.emit(cfg)
            InfoBar.success(
                title="已保存",
                content="连接与设置已更新。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            self.accept()
        else:
            self.settings_applied.emit(cfg)
            InfoBar.success(
                title="设置已应用",
                content="修改已生效，你可以继续调整其他设置。",
                position=InfoBarPosition.TOP,
                parent=self,
            )

    def _start_save(self, *, close_on_complete: bool) -> None:
        if self._save_after_ping:
            return
        if close_on_complete and not self._confirm_close_during_install():
            return
        self._close_after_save = close_on_complete
        if self._current_llm_signature() == self._initial_llm_sig:
            self._commit_save(close_dialog=close_on_complete)
            return

        self._stop_ping_worker()
        identity = self._capture_ping_identity()
        self._pending_ping = identity
        self._save_after_ping = True
        self._close_after_save = close_on_complete

        if self._ping_handler is not None:
            self._set_save_testing_busy(True)
            result = self._ping_handler(
                base_url=identity["base_url"],
                api_key=identity["api_key"],
                protocol=identity["protocol"],
                model=identity["model"],
                provider_id=identity["provider_id"],
            )
            self._apply_ping_result(result)
            return

        self._set_save_testing_busy(True)
        self.ping_status_label.setText(
            "保存前正在测试大模型连接…" if close_on_complete else "应用前正在测试大模型连接…"
        )
        self.ping_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        worker = _PingWorker(
            base_url=identity["base_url"],
            api_key=identity["api_key"],
            protocol=identity["protocol"],
            model=identity["model"],
            provider_id=identity["provider_id"],
            parent=None,
        )
        _ACTIVE_PING_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PING_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(self._apply_ping_result)
        self._ping_worker = worker
        worker.start()

    def _on_apply(self) -> None:
        self._start_save(close_on_complete=False)

    def _on_save(self) -> None:
        self._start_save(close_on_complete=True)


__all__ = [
    "TAB_LLM",
    "TAB_VOICE",
    "TAB_VTS",
    "SettingsDialog",
    "_format_voicelab_install_error",
    "_is_voicelab_noise_line",
    "drain_active_settings_workers",
]
