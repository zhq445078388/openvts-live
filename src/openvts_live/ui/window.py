"""Main Windows 11 Fluent desktop window and application entrypoint."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    FluentIcon,
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    NavigationItemPosition,
    PushButton,
    Theme,
    setTheme,
    setThemeColor,
)

from openvts_live.logging_setup import (
    configure_logging,
    get_logger,
    install_runtime_crash_diagnostics,
    is_logging_configured,
)
from openvts_live.models.assets import (
    CharacterPreset,
    LongTermVaultMeta,
    RolePersona,
    VoicePack,
    VoiceTrackSourceType,
)
from openvts_live.models.mbti import mbti_code_label
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.repository import AssetRepository, BuiltinAssetError
from openvts_live.tts.capabilities import TTS_CAPABILITIES, TTS_TIER_ORDER
from openvts_live.ui.wheel_guard import install_global_wheel_guard
from openvts_live.ui.widgets.asset_dialogs import (
    PersonaEditDialog,
    PersonaWizardDialog,
    PresetEditDialog,
    VaultInspectorDialog,
    VaultWizardDialog,
    VoiceEditDialog,
    VoiceWizardDialog,
    ask_confirm,
    voice_gender_label,
    voice_track_summary,
)
from openvts_live.ui.widgets.card_gallery import (
    AddAssetCardWidget,
    AssetCardWidget,
    CardGalleryWidget,
)
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.model_adapter_page import ModelAdapterPage
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.preflight_panel import (
    PreflightDialog,
    config_llm_signature,
    drain_active_preflight_workers,
    is_llm_fields_configured,
    is_preflight_dismissed,
    record_llm_probe_result,
)
from openvts_live.ui.widgets.running_view import RunningViewWidget, format_tts_tier_badge
from openvts_live.ui.widgets.settings_dialog import (
    SettingsDialog,
    drain_active_settings_workers,
)
from openvts_live.ui.widgets.voice_install_dialog import (
    prompt_and_install_voice_engine,
    tier_friendly_tooltip,
)
from openvts_live.ui.widgets.voice_pack_panel import drain_active_model_workers
from openvts_live.ui.widgets.voice_picker import VoicePickerWidget
from openvts_live.ui.widgets.wizard import PresetWizardWidget

if TYPE_CHECKING:
    from openvts_live.memory.service import MemoryService
    from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
    from openvts_live.tts.service import TTSService
    from openvts_live.tts.subtitles import SubtitleBroadcaster
    from openvts_live.vts.mixer import VTSController

logger = get_logger("ui.window")

_ACTIVE_VOICE_RELOAD_WORKERS: set[_VoiceReloadWorker] = set()
# "low" reads 「标准」 so the combo matches the 「声音：标准 · 中文」 badge next to it.
_MAIN_TIER_SHORT_LABELS: dict[str, str] = {
    "low": "标准",
    "medium": "中档",
    "high": "高档",
    "xhigh": "超高档",
}


def resolve_initial_desktop_config(
    repo: AssetRepository,
    hardware_report: Any | None,
) -> tuple[Any, bool]:
    """Load ``config.yaml``; on a fresh install persist the hardware-recommended tier.

    Returns ``(config, was_fresh)``. Must run before any TTS engine is built so the
    initial synthesizer, the saved config and the UI all agree on the same tier.
    Existing configs are never modified.
    """
    was_fresh = not repo.config_path.exists()
    cfg = repo.load_config()
    if was_fresh and isinstance(hardware_report, dict):
        rec_tier = str(hardware_report.get("recommended_tier") or "").strip().lower()
        current = str(cfg.audio.tts_tier or "low").strip().lower()
        if rec_tier in ("low", "medium", "high", "xhigh") and rec_tier != current:
            cfg.audio.tts_tier = rec_tier  # type: ignore[assignment]
            repo.save_config(cfg)
    return cfg, was_fresh


def _populate_main_tts_tier_combo(
    combo: QComboBox,
    *,
    hardware_report: dict[str, Any] | None = None,
    current_tier: str = "low",
) -> None:
    """Populate a compact tier switcher respecting hardware allow-lists."""
    allowed_tiers: set[str] | None = None
    restrictions: dict[str, str] = {}
    if isinstance(hardware_report, dict):
        raw_allowed = hardware_report.get("allowed_tiers")
        if raw_allowed:
            allowed_tiers = {str(t).strip().lower() for t in raw_allowed}
        restrictions = dict(hardware_report.get("tier_restrictions") or {})

    combo.blockSignals(True)
    try:
        combo.clear()
        model = combo.model()
        for idx, tier_key in enumerate(TTS_TIER_ORDER):
            caps = TTS_CAPABILITIES[tier_key]
            short = _MAIN_TIER_SHORT_LABELS.get(tier_key, tier_key)
            allowed = True if allowed_tiers is None else (tier_key in allowed_tiers)
            if not caps.implemented:
                label = f"{short}（即将推出）"
                tip = "该档位将在后续版本开放。"
                enabled = False
            elif not allowed:
                label = f"{short}（受限）"
                tip = restrictions.get(tier_key, "当前硬件不满足该语音档位要求。")
                enabled = False
            else:
                label = short
                tip = tier_friendly_tooltip(tier_key)
                enabled = True
            combo.addItem(label, tier_key)
            if isinstance(model, QStandardItemModel):
                item = model.item(idx)
                if item is not None:
                    item.setEnabled(enabled)
                    item.setToolTip(tip)
        norm = str(current_tier or "low").strip().lower()
        target_idx = combo.findData(norm)
        if target_idx < 0:
            target_idx = combo.findData("low")
        if target_idx >= 0:
            combo.setCurrentIndex(target_idx)
    finally:
        combo.blockSignals(False)


def _create_main_tts_tier_combo(
    parent: QWidget,
    *,
    hardware_report: dict[str, Any] | None = None,
    current_tier: str = "low",
) -> QComboBox:
    combo = QComboBox(parent)
    combo.setMinimumHeight(32)
    combo.setMinimumWidth(116)
    combo.setToolTip("直接切换说话声音档位（无需打开设置）")
    _populate_main_tts_tier_combo(
        combo,
        hardware_report=hardware_report,
        current_tier=current_tier,
    )
    return combo


_ROUTINE_STOP_STATUSES = frozenset({"麦克风已关闭", "弹幕已断开", "弹幕已停止"})
# Finish reasons that represent a real LLM completion (OpenAI/Anthropic/Gemini/agent loop).
_LLM_OK_FINISH_REASONS = frozenset(
    {
        "stop",
        "length",
        "tool_calls",
        "max_tool_rounds",
        "end_turn",
        "max_tokens",
        "tool_use",
        "stop_sequence",
        "function_call",
        "completed",
    }
)


async def connect_vts_client_once(
    vts_controller: Any,
) -> Literal["connected", "connecting", "failed"]:
    """Connect the controller's current VTS client once without duplicating auth.

    Used by the launch bootstrap so it never replaces a client created by a manual
    reconnect (which would orphan that client and trigger a second VTS auth popup).
    """
    client = getattr(vts_controller, "client", None)
    if client is None:
        return "failed"
    if bool(getattr(vts_controller, "is_vts_ready", False)):
        return "connected"
    if getattr(client, "is_connected", False) or bool(
        getattr(client, "is_connecting", False)
    ):
        # A manual reconnect or auto-reconnect already owns the handshake.
        return "connecting"
    try:
        await client.connect(
            auto_authenticate=True,
            open_timeout=2.0,
            auth_timeout=30.0,
        )
    except Exception as exc:
        logger.warning("VTube Studio unavailable (%s); running in local-preview mode.", exc)
        with contextlib.suppress(Exception):
            await client.close()
        return "failed"
    if bool(getattr(vts_controller, "is_vts_ready", False)):
        return "connected"
    if getattr(client, "is_connected", False) or bool(
        getattr(client, "is_connecting", False)
    ):
        return "connecting"
    return "failed"


def _is_qt_alive(obj: object) -> bool:
    """Return True when a QObject wrapper still backs a live C++ object."""
    if obj is None:
        return False
    try:
        import shiboken6

        return bool(shiboken6.isValid(obj))
    except Exception:
        return True


def _set_windows_app_user_model_id(app_id: str = "OpenVTS.Live.Desktop") -> None:
    """Group all OpenVTS-Live windows under one Windows taskbar identity."""
    if os.name != "nt":
        return
    with contextlib.suppress(Exception):
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(app_id))


def signal_named_event(event_name: str | None) -> bool:
    """Signal a Windows named event so the native launcher can dismiss its splash screen."""
    if os.name != "nt" or not event_name or not str(event_name).strip():
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_event = kernel32.OpenEventW
        open_event.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        open_event.restype = wintypes.HANDLE
        create_event = kernel32.CreateEventW
        create_event.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        create_event.restype = wintypes.HANDLE
        set_event = kernel32.SetEvent
        set_event.argtypes = [wintypes.HANDLE]
        set_event.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        name = str(event_name).strip()
        handle = open_event(0x0002, False, name)
        if not handle:
            handle = create_event(None, True, False, name)
        if not handle:
            return False
        try:
            return bool(set_event(handle))
        finally:
            close_handle(handle)
    except Exception:
        return False


def signal_ready_event() -> bool:
    """Signal OPENVTS_READY_EVENT once the main window has been shown."""
    return signal_named_event(os.environ.get("OPENVTS_READY_EVENT"))


def resolve_app_icon_path() -> Path | None:
    """Locate the custom window icon in packaged and source layouts."""
    candidates: list[Path] = []
    app_root = os.environ.get("OPENVTS_APP_ROOT")
    if app_root and str(app_root).strip():
        base = Path(str(app_root).strip()).expanduser()
        candidates.append(base / "runtime" / "assets" / "openvts-live.ico")
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "runtime" / "assets" / "openvts-live.ico")
    candidates.append(repo_root / "build" / "windows" / "openvts-live.ico")
    candidates.append(repo_root / "packaging" / "windows" / "assets" / "openvts-live.ico")
    for candidate in candidates:
        with contextlib.suppress(OSError):
            if candidate.is_file():
                return candidate
    return None


class _VoiceReloadWorker(QThread):
    """Unparented worker hot-reloading TTS/STT models off the GUI thread."""

    completed = Signal(object)

    def __init__(self, orchestrator: object) -> None:
        super().__init__(None)
        self._orchestrator = orchestrator

    def run(self) -> None:
        report: object = None
        try:
            reload_fn = getattr(self._orchestrator, "reload_voice_models", None)
            if callable(reload_fn):
                report = reload_fn()
        except Exception:
            logger.exception("Voice model reload worker failed")
        self.completed.emit(report)


def drain_active_voice_reload_workers(*, wait_ms: int = 1500) -> int:
    """Wait briefly for in-flight off-thread model reload workers to finish."""
    workers: list[_VoiceReloadWorker] = []
    for worker in list(_ACTIVE_VOICE_RELOAD_WORKERS):
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                workers.append(worker)
    deadline = time.monotonic() + max(0, int(wait_ms)) / 1000.0
    for worker in workers:
        remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                worker.wait(remaining_ms)
    remaining = 0
    for worker in list(_ACTIVE_VOICE_RELOAD_WORKERS):
        try:
            if worker.isRunning():
                remaining += 1
            else:
                _ACTIVE_VOICE_RELOAD_WORKERS.discard(worker)
        except RuntimeError:
            _ACTIVE_VOICE_RELOAD_WORKERS.discard(worker)
    return remaining


class HomePresetsPage(QWidget):
    """Top-level Presets page switching between Card Gallery, Wizard, and Running View."""

    library_changed = Signal()
    open_settings_requested = Signal(str)
    open_preflight_requested = Signal()
    tts_tier_changed = Signal(str)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: VTSController | None = None,
        tts_service: TTSService | None = None,
        memory_service: MemoryService | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("presets_page")
        self.repo = repo
        self._vts_controller = vts_controller
        self._tts_service = tts_service
        self._external_memory_service = memory_service
        self._memory_service: MemoryService | None = memory_service
        self._hardware_report = hardware_report
        self._owns_memory = False
        self._orchestrator: LiveSessionOrchestrator | None = None
        self._reload_worker: _VoiceReloadWorker | None = None
        self._paused_resume_mic = False
        self._paused_resume_danmaku = False
        self._paused_mic_user_off = False
        self._paused_danmaku_user_off = False
        self._ai_desired_paused = False
        self._pause_in_progress = False
        self._pause_lock: asyncio.Lock | None = None
        self._pause_lock_loop: asyncio.AbstractEventLoop | None = None
        self._bg_tasks: set[asyncio.Task[object]] = set()
        self._teardown_tasks: set[asyncio.Task[object]] = set()
        self._build_ui()
        self.refresh_presets()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        root.addWidget(self.stack)

        # 0: Preset card gallery (also serves as the empty home state)
        self.gallery = CardGalleryWidget(
            title="主播预设",
            subtitle="管理主播预设：人设、记忆库与声线的组合。点击卡片查看详情，点击「启动」进入直播面板。",
            empty_hint=(
                "还没有创建主播预设。点击下方「创建新预设」卡片，"
                "可以全新建立，或导入别人分享给你的预设文件。"
            ),
            parent=self,
        )
        self.gallery.setObjectName("CardGallery")
        self.gallery.setStyleSheet("CardGalleryWidget { background-color: #f8fafc; }")

        self.search_input = QLineEdit(self.gallery)
        self.search_input.setPlaceholderText("搜索预设、人设或声线...")
        self.search_input.setClearButtonEnabled(True)
        self.tts_tier_badge = QLabel("", self.gallery)
        self.tts_tier_badge.setStyleSheet(
            "color: #374151; background-color: #f3f4f6; border: 1px solid #d1d5db; "
            "border-radius: 6px; padding: 3px 10px; font-size: 12px;"
        )
        cfg = self.repo.load_config()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        eff_tier, _dg, _rsn = resolve_allowed_tts_tier(
            cfg.audio.tts_tier,
            hardware_report=self._hardware_report,
        )
        tier_label, tier_tip = format_tts_tier_badge(eff_tier, cfg.audio.tts_language)
        self.tts_tier_badge.setText(tier_label)
        self.tts_tier_badge.setToolTip(tier_tip)
        self.gallery.add_header_widget(self.tts_tier_badge)
        self.tts_tier_combo = _create_main_tts_tier_combo(
            self.gallery,
            hardware_report=self._hardware_report,
            current_tier=eff_tier,
        )
        self.tts_tier_combo.currentIndexChanged.connect(self._on_main_tts_tier_combo_changed)
        self.gallery.add_header_widget(self.tts_tier_combo)
        self.preflight_btn = PushButton("开播前检查", self.gallery)
        self.preflight_btn.clicked.connect(self.open_preflight_requested.emit)
        self.gallery.add_header_widget(self.preflight_btn)
        self.search_input.setFixedWidth(220)
        self.search_input.setMinimumHeight(32)
        self.search_input.textChanged.connect(self.gallery.set_filter_text)
        self.gallery.add_header_widget(self.search_input)

        self.add_card = AddAssetCardWidget(
            "创建新预设",
            "选择全新建立或导入",
            accent_category="preset",
            parent=self.gallery,
        )
        self.add_card.clicked.connect(lambda: self.open_wizard())

        self.list_view = self.gallery
        self.empty_view = self.gallery
        self.stack.addWidget(self.gallery)

        # 1: 5-step Wizard
        self.wizard = PresetWizardWidget(self.repo, self)
        self.wizard.preset_saved.connect(self._on_wizard_saved)
        self.wizard.cancelled.connect(self.show_home)
        self.stack.addWidget(self.wizard)

        # 2: Running view
        self.running_view = RunningViewWidget(
            self.repo,
            self,
            vts_controller=self._vts_controller,
            tts_service=self._tts_service,
        )
        self.running_view.back_requested.connect(lambda: self.show_home(confirm=True))
        self.running_view.send_text_requested.connect(self._on_send_text)
        self.running_view.toggle_mic_requested.connect(self._on_toggle_mic)
        self.running_view.toggle_danmaku_requested.connect(self._on_toggle_danmaku)
        self.running_view.stop_line_requested.connect(self._on_stop_line_requested)
        self.running_view.pause_ai_toggled.connect(self._on_pause_ai_toggled)
        self.running_view.open_settings_requested.connect(self.open_settings_requested.emit)
        self.running_view.consolidate_requested.connect(self._on_consolidate_requested)
        self.running_view.voice_pack_ready.connect(self._on_voice_pack_ready)
        self.stack.addWidget(self.running_view)

    def refresh_presets(self) -> None:
        presets = self.repo.list_presets()
        active_id = self.repo.load_config().active_preset_id
        cards: list[AssetCardWidget] = []
        for preset in presets:
            persona = self.repo.get_persona(preset.persona_id)
            voice = self.repo.get_voice_pack(preset.voice_pack_id)
            vault = self.repo.get_long_term_vault(preset.long_term_vault_id)
            persona_name = persona.name if persona else "（已删除，请重新选择）"
            voice_name = voice.name if voice else "（已删除，请重新选择）"
            vault_name = vault.filename if vault else "（已删除，请重新选择）"
            pitch_text = f"{preset.pitch_shift:+.1f} 半音" if preset.pitch_shift else "0.0 半音"
            if preset.is_builtin and preset.id == active_id:
                status_badge = "内置 · 已启用"
            elif preset.is_builtin:
                status_badge = "内置"
            elif preset.id == active_id:
                status_badge = "已启用"
            else:
                status_badge = "就绪"
            card = AssetCardWidget(
                asset_id=preset.id,
                category="preset",
                title=preset.name,
                subtitle=(
                    f"人设：{persona_name} · 声线：{voice_name}（{pitch_text}） · "
                    f"记忆库：{vault_name}"
                ),
                badges=[
                    persona_name,
                    voice_name,
                    f"每约 {max(1, round(preset.short_term_max_kb * 3 / 32))} 万字整理",
                    vault_name,
                ],
                status_badge=status_badge,
                primary_text="启动",
                show_edit=True,
                show_delete=not preset.is_builtin,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self._on_primary_preset)
            card.edit_requested.connect(self.open_preset_edit_dialog)
            card.clicked.connect(self.open_preset_edit_dialog)
            card.delete_requested.connect(self._request_delete_preset)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)
        if self.stack.currentWidget() not in (self.wizard, self.running_view):
            self.stack.setCurrentWidget(self.gallery)

    def _on_primary_preset(self, preset_id: str) -> None:
        preset = self.repo.get_preset(preset_id)
        if preset is not None:
            self.open_running(preset)

    def open_preset_edit_dialog(
        self,
        preset_id: str,
        *,
        exec_dialog: bool = True,
    ) -> PresetEditDialog | None:
        preset = self.repo.get_preset(preset_id)
        if preset is None:
            return None
        dialog = PresetEditDialog(self.repo, preset, self)
        dialog.preset_saved.connect(self._on_preset_saved)
        dialog.asset_copied.connect(self._on_preset_changed)
        dialog.asset_reset.connect(self._on_preset_changed)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
            return dialog
        return dialog

    def _on_preset_saved(self, preset: CharacterPreset) -> None:
        self.refresh_presets()
        self.library_changed.emit()
        InfoBar.success(
            title="已保存",
            content=f"预设「{preset.name}」已更新。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_preset_changed(self, preset: CharacterPreset) -> None:
        del preset
        self.refresh_presets()
        self.library_changed.emit()

    def _request_delete_preset(self, preset_id: str) -> bool:
        preset = self.repo.get_preset(preset_id)
        if preset is None:
            return False
        if preset.is_builtin:
            InfoBar.warning(
                title="无法删除",
                content="内置预设不能删除，但可以编辑或恢复默认。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        text = (
            f"确定删除预设「{preset.name}」吗？此操作不会删除其人设、声线和记忆库，且无法撤销。"
        )
        if not ask_confirm(self, "删除预设", text, confirm_text="删除"):
            return False
        orch = self._orchestrator
        if (
            orch is not None
            and getattr(orch, "preset", None) is not None
            and orch.preset.id == preset_id
        ):
            self.stop_preset()
        try:
            self.repo.delete_preset(preset_id)
        except BuiltinAssetError as exc:
            InfoBar.warning(
                title="无法删除",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self.refresh_presets()
        self.library_changed.emit()
        InfoBar.success(
            title="已删除",
            content=f"预设「{preset.name}」已删除。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True

    def _schedule_task(self, coro_factory: object) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        coro = coro_factory()  # type: ignore[operator]
        task = loop.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return True

    def _schedule_teardown_task(self, coro_factory: object) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        coro = coro_factory()  # type: ignore[operator]
        task = loop.create_task(coro)
        self._teardown_tasks.add(task)
        task.add_done_callback(self._teardown_tasks.discard)
        return True

    def _teardown_orchestrator(self) -> None:
        self._stop_model_poll()
        orch = self._orchestrator
        mem = self._memory_service if self._owns_memory else None
        self._stop_reload_worker()
        self._orchestrator = None
        self._paused_resume_mic = False
        self._paused_resume_danmaku = False
        self._paused_mic_user_off = False
        self._paused_danmaku_user_off = False
        self._ai_desired_paused = False
        self._pause_in_progress = False
        if self._owns_memory:
            self._memory_service = self._external_memory_service
            self._owns_memory = False
        self.running_view.set_orchestrator_active(False)
        self.running_view.set_short_term_count_provider(None)

        tasks = list(self._bg_tasks)
        for task in tasks:
            task.cancel()
        self._bg_tasks.clear()

        if orch is not None:
            orch.cancel_current_turn()
            orch.detach_callbacks()

        async def _close_all() -> None:
            if orch is not None:
                with contextlib.suppress(Exception):
                    await orch.close()
            if mem is not None:
                with contextlib.suppress(Exception):
                    await mem.close()

        if (orch is not None or mem is not None) and not self._schedule_teardown_task(_close_all):
            with contextlib.suppress(Exception):
                asyncio.run(_close_all())

    def stop_preset(self) -> None:
        self._teardown_orchestrator()
        self.running_view.stop_preset()

    def _on_main_tts_tier_combo_changed(self) -> None:
        tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        self.tts_tier_changed.emit(tier)

    def set_tts_tier_selection(
        self,
        tier: str,
        *,
        hardware_report: Any | None = None,
    ) -> None:
        if hardware_report is not None:
            self._hardware_report = hardware_report
        _populate_main_tts_tier_combo(
            self.tts_tier_combo,
            hardware_report=self._hardware_report,
            current_tier=tier,
        )
        cfg = self.repo.load_config()
        tier_label, tier_tip = format_tts_tier_badge(tier, cfg.audio.tts_language)
        self.tts_tier_badge.setText(tier_label)
        self.tts_tier_badge.setToolTip(tier_tip)

    def _refresh_tts_tier_badge(self) -> None:
        cfg = self.repo.load_config()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        eff_tier, _dg, _rsn = resolve_allowed_tts_tier(
            cfg.audio.tts_tier,
            hardware_report=self._hardware_report,
        )
        self.set_tts_tier_selection(eff_tier, hardware_report=self._hardware_report)

    def show_home(self, *, confirm: bool = False) -> None:
        if self.stack.currentWidget() is self.running_view:
            if confirm and self._orchestrator is not None and not ask_confirm(
                self,
                "结束当前直播？",
                "现在返回预设列表会断开麦克风、弹幕并停止当前说话。\n确定要离开吗？",
                confirm_text="离开",
                cancel_text="取消",
            ):
                return
            self.stop_preset()
        self.stack.setCurrentWidget(self.gallery)
        self.refresh_presets()

    def open_wizard(self) -> None:
        self.wizard.reset_wizard()
        self.stack.setCurrentWidget(self.wizard)

    @staticmethod
    def _format_inline_hints_with_action(
        orch: LiveSessionOrchestrator,
    ) -> tuple[str, str, str]:
        hints: list[str] = []
        action_text = ""
        action_tab = ""
        if not orch.is_llm_configured():
            hints.append("还没填写大模型地址或 API Key，填好后 AI 才能回复。")
            action_text = "去填大模型配置"
            action_tab = "llm"
        stt_status = orch.get_stt_status()
        asr_ready = bool(stt_status.get("asr_ready", stt_status.get("ready", False)))
        if not asr_ready:
            hints.append("听音识别组件尚未下载，AI 还听不到你说话；目前可以直接用文字互动。")
            if not action_tab:
                action_text = "下载听音识别"
                action_tab = "voice:stt"
        elif not stt_status.get("vad_ready", True):
            hints.append("听音识别已就绪（当前使用基础人声检测，下载完整听音组件后识别更准）。")
        return " ".join(hints), action_text, action_tab

    def _format_inline_hints(self, orch: LiveSessionOrchestrator) -> str:
        text, _action, _tab = HomePresetsPage._format_inline_hints_with_action(orch)
        return text

    def _apply_inline_hints(self, orch: LiveSessionOrchestrator) -> None:
        text, action_text, action_tab = HomePresetsPage._format_inline_hints_with_action(orch)
        self.running_view.set_status_hint(text, action_text=action_text, action_tab=action_tab)

    @staticmethod
    def _orchestrator_llm_configured(orch: object) -> bool:
        """Return True unless the orchestrator clearly has no LLM endpoint configured."""
        checker = getattr(orch, "is_llm_configured", None)
        if callable(checker):
            with contextlib.suppress(Exception):
                return bool(checker())
            return True
        cfg = getattr(orch, "config", None)
        llm = getattr(cfg, "llm", None)
        if llm is None:
            return True
        return is_llm_fields_configured(
            provider_id=str(getattr(llm, "provider_id", "") or ""),
            base_url=str(getattr(llm, "base_url", "") or ""),
            api_key=str(getattr(llm, "api_key", "") or ""),
        )

    def _persist_live_llm_probe(
        self,
        orch: object,
        *,
        ok: bool,
        message: str = "",
    ) -> None:
        """Persist live turn success/failure when orchestrator config matches saved config."""
        orch_cfg = getattr(orch, "config", None)
        if orch_cfg is None or not hasattr(orch_cfg, "llm"):
            return
        if not is_llm_fields_configured(
            provider_id=str(getattr(orch_cfg.llm, "provider_id", "") or ""),
            base_url=str(getattr(orch_cfg.llm, "base_url", "") or ""),
            api_key=str(getattr(orch_cfg.llm, "api_key", "") or ""),
        ):
            # Never record a failed probe for a not-yet-configured endpoint.
            return
        with contextlib.suppress(Exception):
            saved_cfg = self.repo.load_config()
            if config_llm_signature(orch_cfg) != config_llm_signature(saved_cfg):
                return
            record_llm_probe_result(
                self.repo,
                provider_id=orch_cfg.llm.provider_id,
                protocol=orch_cfg.llm.protocol,
                base_url=orch_cfg.llm.base_url,
                api_key=orch_cfg.llm.api_key,
                model=orch_cfg.llm.chat.model,
                ok=ok,
                message=message,
            )

    def _on_orchestrator_turn_result(self, event: object, result: object) -> None:
        from openvts_live.models.events import Platform
        from openvts_live.tts.rich_text import strip_rich_text

        orch = self._orchestrator
        finish_reason = str(getattr(result, "finish_reason", "") or "").strip().lower()
        timed_out = bool(getattr(result, "timed_out", False)) or finish_reason == "timeout"
        rounds_used = int(getattr(result, "rounds_used", 0) or 0)
        usage = getattr(result, "usage", None) or {}
        total_tokens = int(usage.get("total_tokens", 0) or 0) if isinstance(usage, dict) else 0
        if rounds_used > 0 or total_tokens > 0:
            self.running_view.record_llm_usage(rounds_used, total_tokens)

        llm_configured = orch is None or self._orchestrator_llm_configured(orch)
        if finish_reason == "error":
            err_msg = str(getattr(result, "error", "") or "请检查大模型设置").strip()
            if not llm_configured:
                self.running_view.set_llm_status("unconfigured")
            else:
                self.running_view.set_llm_status("failed", err_msg)
                if orch is not None:
                    self._persist_live_llm_probe(orch, ok=False, message=err_msg)
        elif timed_out:
            # A timed-out turn never answered: report a failure and never persist ok.
            if not llm_configured:
                self.running_view.set_llm_status("unconfigured")
            else:
                self.running_view.set_llm_status("failed", "等待回复超时")
                if orch is not None:
                    self._persist_live_llm_probe(orch, ok=False, message="等待回复超时")
        elif (
            orch is not None
            and llm_configured
            and finish_reason in _LLM_OK_FINISH_REASONS
        ):
            self.running_view.set_llm_status("ok")
            self._persist_live_llm_probe(orch, ok=True)
            current_hint = self.running_view.hint_label.text().strip()
            if current_hint.startswith("大模型调用失败"):
                self._apply_inline_hints(orch)

        reply_text = str(getattr(result, "text", "") or "").strip()
        display_reply = strip_rich_text(reply_text).strip() if reply_text else ""
        error_text = str(getattr(result, "error", "") or "").strip()
        platform = getattr(event, "platform", None)
        if platform == Platform.TEST:
            user_text = ""
            source_label = "手动输入"
        elif platform == Platform.MICROPHONE:
            user_text = str(getattr(event, "content", "") or "")
            source_label = "你（麦克风）"
        else:
            user_text = str(getattr(event, "content", "") or "")
            nick = str(getattr(event, "user_name", "") or "").strip()
            source_label = f"弹幕 · {nick}" if nick else "弹幕"

        if finish_reason == "error" and error_text:
            self.running_view.show_turn_result(
                user_text,
                f"（大模型调用失败：{error_text}）",
                source_label=source_label,
            )
        elif display_reply or user_text:
            self.running_view.show_turn_result(
                user_text,
                display_reply,
                source_label=source_label,
            )
        self.running_view.refresh_status()

    def on_llm_probe_changed(self, ok: bool, message: str = "") -> None:
        """Sync the running-view LLM chip with a manual/save probe of the saved config."""
        if ok:
            self.running_view.set_llm_status("ok")
        else:
            self.running_view.set_llm_status("failed", message or "连接测试未通过")
        orch = self._orchestrator
        if ok and orch is not None:
            current_hint = self.running_view.hint_label.text().strip()
            if current_hint.startswith("大模型调用失败"):
                self._apply_inline_hints(orch)

    def _on_orchestrator_turn_timing(self, event: object, result: object) -> None:
        del event
        first_audio_ms = getattr(result, "first_audio_latency_ms", None)
        if first_audio_ms is None:
            return
        if isinstance(first_audio_ms, (int, float)) and first_audio_ms >= 0:
            self.running_view.set_last_latency(float(first_audio_ms) / 1000.0)

    def _on_orchestrator_tool_event(self, tool_event: object) -> None:
        name = str(getattr(tool_event, "name", "") or "")
        ok = bool(getattr(tool_event, "ok", True))
        if not name:
            return
        label = f"动作：{name}" if ok else f"动作未完成：{name}"
        self.running_view.show_tool_event(label)

    def _on_send_text(self, text: str) -> None:
        orch = self._orchestrator
        if orch is None:
            return
        if not orch.is_llm_configured():
            self.running_view.set_status_hint(
                "还没填写大模型地址或 API Key，请先去设置完成配置。",
                action_text="去填大模型配置",
                action_tab="llm",
            )
            return

        async def _send() -> None:
            try:
                await orch.handle_user_text(text)
            except Exception as exc:
                logger.warning("Failed to handle user message: %s", exc)
                if self._orchestrator is not orch:
                    return
                friendly = friendly_error_zh(exc)
                self.running_view.set_llm_status("failed", friendly)
                self.running_view.set_status_hint(
                    f"回复失败：{friendly}",
                    action_text="检查大模型",
                    action_tab="llm",
                )

        if not self._schedule_task(_send):
            if self._orchestrator is not orch:
                return
            self.running_view.set_status_hint("程序还在准备中，请稍等几秒再试；一直这样请重启软件。")

    def _on_stop_line_requested(self) -> None:
        orch = self._orchestrator
        if orch is None:
            return
        orch.cancel_current_turn()

        async def _stop_tts() -> None:
            tts = getattr(orch, "tts_service", None)
            if tts is not None:
                with contextlib.suppress(Exception):
                    await tts.stop(fade_ms=120)

        self._schedule_task(_stop_tts)

    def _get_pause_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._pause_lock is None or self._pause_lock_loop is not loop:
            self._pause_lock = asyncio.Lock()
            self._pause_lock_loop = loop
        return self._pause_lock

    def _on_pause_ai_toggled(self, paused: bool) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_ai_paused(False)
            return

        desired = bool(paused)
        if desired and not self._ai_desired_paused:
            # Snapshot currently active inputs before any async stop changes them;
            # keep resume flags already recorded by an in-flight transition.
            self._paused_mic_user_off = False
            self._paused_danmaku_user_off = False
            self._paused_resume_mic = self._paused_resume_mic or self.running_view.is_mic_active()
            self._paused_resume_danmaku = (
                self._paused_resume_danmaku or self.running_view.is_danmaku_active()
            )
        self._ai_desired_paused = desired
        self.running_view.set_ai_paused(desired)

        async def _transition() -> None:
            lock = self._get_pause_lock()
            async with lock:
                if self._orchestrator is not orch:
                    return
                self._pause_in_progress = True
                try:
                    if self._ai_desired_paused:
                        await self._stop_inputs_for_pause(orch)
                        return

                    # Resume: restore only currently inactive inputs, and keep each
                    # resume flag until that input has actually come back up.
                    if self._paused_resume_mic and not self._ai_desired_paused:
                        if self.running_view.is_mic_active():
                            self._paused_resume_mic = False
                        else:
                            try:
                                started = await orch.start_microphone()
                            except Exception as exc:
                                logger.warning("Failed to resume microphone: %s", exc)
                                started = False
                            if self._orchestrator is not orch:
                                return
                            if self._ai_desired_paused:
                                # A newer pause arrived mid-resume: stop it again, keep flag.
                                if started:
                                    with contextlib.suppress(Exception):
                                        await orch.stop_microphone()
                                    if self._orchestrator is not orch:
                                        return
                                    if not getattr(self, "_paused_mic_user_off", False):
                                        self._paused_resume_mic = True
                                self.running_view.set_mic_active(False)
                                await self._stop_inputs_for_pause(orch)
                                return
                            self.running_view.set_mic_active(started)
                            if started:
                                self._paused_resume_mic = False

                    if self._ai_desired_paused:
                        await self._stop_inputs_for_pause(orch)
                        return
                    if self._paused_resume_danmaku and not self._ai_desired_paused:
                        if self.running_view.is_danmaku_active():
                            self._paused_resume_danmaku = False
                        else:
                            await HomePresetsPage._connect_danmaku_async(self, orch)
                            if self._orchestrator is not orch:
                                return
                            if self._ai_desired_paused:
                                # Pause arrived mid-connect: _connect_danmaku_async kept
                                # the flag for the next resume; stop anything still active.
                                await self._stop_inputs_for_pause(orch)
                                return
                            # Resumed, or a terminal failure (no platform / network error,
                            # with the plain failure hint already shown). Clear the flag so
                            # later unrelated pause→resume cycles do not silently retry.
                            self._paused_resume_danmaku = False
                    if self._ai_desired_paused and self._orchestrator is orch:
                        await self._stop_inputs_for_pause(orch)
                finally:
                    self._pause_in_progress = False

        self._schedule_task(_transition)

    async def _stop_inputs_for_pause(self, orch: LiveSessionOrchestrator) -> None:
        """Stop the mic/danmaku that feed the AI while paused, remembering what was on."""
        if self.running_view.is_mic_active():
            if self.running_view.mic_toggle_btn.isChecked() and not getattr(
                self, "_paused_mic_user_off", False
            ):
                self._paused_resume_mic = True
            with contextlib.suppress(Exception):
                await orch.stop_microphone()
            if self._orchestrator is not orch:
                return
            self.running_view.set_mic_active(False)
        if self._ai_desired_paused and self.running_view.is_danmaku_active():
            if self.running_view.danmaku_toggle_btn.isChecked() and not getattr(
                self, "_paused_danmaku_user_off", False
            ):
                self._paused_resume_danmaku = True
            with contextlib.suppress(Exception):
                await orch.stop_danmaku()
            if self._orchestrator is not orch:
                return
            self.running_view.set_danmaku_status(False, "已暂停")

    def _on_toggle_mic(self, enabled: bool) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_mic_active(False)
            return
        if enabled and self._ai_desired_paused:
            # Paused: keep the mic off so nothing feeds the AI.
            self.running_view.set_mic_active(False)
            return
        if not enabled and self._ai_desired_paused:
            # User switched the mic OFF while paused: don't auto-restore it on resume.
            self._paused_resume_mic = False
            self._paused_mic_user_off = True
            self.running_view.set_mic_active(False)

        async def _toggle() -> None:
            async with self._get_pause_lock():
                if self._orchestrator is not orch:
                    return
                if enabled:
                    if self._ai_desired_paused:
                        self.running_view.set_mic_active(False)
                        return
                    try:
                        started = await orch.start_microphone()
                    except Exception as exc:
                        logger.warning("Failed to start microphone: %s", exc)
                        started = False
                    if self._orchestrator is not orch:
                        return
                    if self._ai_desired_paused:
                        # A pause arrived while the mic was starting: stop it again.
                        if started:
                            with contextlib.suppress(Exception):
                                await orch.stop_microphone()
                            if self._orchestrator is not orch:
                                return
                            if not getattr(self, "_paused_mic_user_off", False):
                                self._paused_resume_mic = True
                        self.running_view.set_mic_active(False)
                        return
                    self.running_view.set_mic_active(started)
                    if not started:
                        self.running_view.set_status_hint(
                            "麦克风未能开启，请检查设备连接或是否已下载「听音识别」组件。",
                            action_text="检查听音识别",
                            action_tab="voice:stt",
                        )
                else:
                    await orch.stop_microphone()
                    if self._orchestrator is not orch:
                        return
                    self.running_view.set_mic_active(False)

        if not self._schedule_task(_toggle):
            self.running_view.set_mic_active(False)
            self.running_view.set_status_hint("程序还在准备中，请稍等几秒再试；一直这样请重启软件。")

    async def _connect_danmaku_async(self, orch: LiveSessionOrchestrator) -> None:
        if getattr(self, "_ai_desired_paused", False):
            if not getattr(self, "_paused_danmaku_user_off", False):
                self._paused_resume_danmaku = True
            self.running_view.set_danmaku_status(False, "已暂停")
            return
        try:
            status = await orch.start_danmaku()
        except Exception as exc:
            from openvts_live.llm.sniffer import redact_secret

            safe_err = redact_secret(str(exc))
            logger.warning("Failed to start danmaku: %s", safe_err)
            if self._orchestrator is not orch:
                return
            if getattr(self, "_ai_desired_paused", False):
                if not getattr(self, "_paused_danmaku_user_off", False):
                    self._paused_resume_danmaku = True
                self.running_view.set_danmaku_status(False, "已暂停")
                return
            self.running_view.set_danmaku_status(False, "连接失败")
            self.running_view.set_status_hint(f"弹幕连接失败：{safe_err}")
            self.running_view.set_hint_action("去检查弹幕设置", "voice:danmaku")
            return
        if self._orchestrator is not orch:
            return
        if getattr(self, "_ai_desired_paused", False):
            # A pause arrived while connecting: stop again and restore on resume.
            if not getattr(self, "_paused_danmaku_user_off", False):
                self._paused_resume_danmaku = True
            with contextlib.suppress(Exception):
                await orch.stop_danmaku()
            if self._orchestrator is not orch:
                return
            self.running_view.set_danmaku_status(False, "已暂停")
            return
        if not status.get("active", False):
            self.running_view.set_danmaku_status(False, "连接失败")
            errors = status.get("errors") or {}
            if errors:
                summary = "；".join(f"{k}: {v}" for k, v in errors.items())
                self.running_view.set_status_hint(f"弹幕连接失败：{summary}")
                self.running_view.set_hint_action("去检查弹幕设置", "voice:danmaku")
            else:
                self.running_view.set_status_hint("还没有开启任何弹幕平台")
                self.running_view.set_hint_action("去开启弹幕", "voice:danmaku")
            return
        adapters = status.get("adapters") or []
        active_names = [
            str(item.get("platform", ""))
            for item in adapters
            if item.get("is_running")
        ]
        if not active_names:
            with contextlib.suppress(Exception):
                await orch.stop_danmaku()
            if self._orchestrator is not orch:
                return
            self.running_view.set_danmaku_status(False, "未开启平台")
            self.running_view.set_status_hint("还没有开启任何弹幕平台")
            self.running_view.set_hint_action("去开启弹幕", "voice:danmaku")
            return
        detail = " / ".join(active_names)
        self.running_view.set_danmaku_status(True, detail)

    def _on_toggle_danmaku(self, enabled: bool) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_danmaku_status(False, "未启动")
            return
        if enabled and getattr(self, "_ai_desired_paused", False):
            self.running_view.set_danmaku_status(False, "已暂停")
            return
        if not enabled and getattr(self, "_ai_desired_paused", False):
            # User disconnected danmaku while paused: don't auto-reconnect on resume.
            self._paused_resume_danmaku = False
            self._paused_danmaku_user_off = True
            self.running_view.set_danmaku_status(False, "已暂停")

        async def _toggle() -> None:
            async def _apply_toggle() -> None:
                if self._orchestrator is not orch:
                    return
                if enabled:
                    if getattr(self, "_ai_desired_paused", False):
                        self.running_view.set_danmaku_status(False, "已暂停")
                        return
                    await HomePresetsPage._connect_danmaku_async(self, orch)
                else:
                    await orch.stop_danmaku()
                    if self._orchestrator is not orch:
                        return
                    self.running_view.set_danmaku_status(False, "已断开")

            lock_fn = getattr(self, "_get_pause_lock", None)
            if callable(lock_fn):
                async with lock_fn():
                    await _apply_toggle()
            else:
                await _apply_toggle()

        if not self._schedule_task(_toggle):
            self.running_view.set_danmaku_status(False, "未启动")
            self.running_view.set_status_hint("程序还在准备中，请稍等几秒再试；一直这样请重启软件。")

    def _on_consolidate_requested(self, preset_id: str) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_status_hint("还没开播，开播后才能整理记忆。")
            return
        preset = self.repo.get_preset(preset_id) or orch.preset

        async def _consolidate() -> None:
            try:
                result = await orch.memory_service.consolidator.consolidate_now(preset, force=True)
            except Exception as exc:
                logger.warning("Manual consolidation failed: %s", exc)
                if self._orchestrator is not orch:
                    return
                self.running_view.set_status_hint(f"记忆整理失败：{exc}")
                return
            if self._orchestrator is not orch:
                return
            if result.status == "committed":
                self.running_view.set_status_hint(
                    f"记忆整理完成：新增 {result.facts_committed} 条长期记忆。"
                )
            elif result.status == "failed":
                err = result.error or "请检查大模型配置后重试。"
                self.running_view.set_status_hint(f"记忆整理失败：{err}")
            elif result.status == "idle":
                self.running_view.set_status_hint("暂无待整理的短期记忆。")
            self.running_view.refresh_status()

        self._schedule_task(_consolidate)

    def on_config_updated(self, cfg: object) -> None:
        orch = self._orchestrator
        if orch is not None:
            from openvts_live.models.config import AppConfig

            if isinstance(cfg, AppConfig):
                orch.update_config(cfg)
                self._apply_inline_hints(orch)

    def _stop_reload_worker(self) -> None:
        worker = self._reload_worker
        self._reload_worker = None
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect()
        with contextlib.suppress(RuntimeError):
            if worker.isRunning() and not worker.wait(2000):
                worker.setParent(None)
                _ACTIVE_VOICE_RELOAD_WORKERS.add(worker)

    def _on_voice_reload_completed(self, orch: object, report: object) -> None:
        del report
        if self._orchestrator is not orch:
            return
        self.running_view.refresh_status()
        self._apply_inline_hints(orch)  # type: ignore[arg-type]

    def refresh_voice_pack_state(self, *, reload_models: bool = True) -> None:
        """Refresh the voice pack banner and hot-reload models off the GUI thread."""
        self.running_view.refresh_status()
        orch = self._orchestrator
        if not reload_models or orch is None:
            return
        reload_fn = getattr(orch, "reload_voice_models", None)
        if not callable(reload_fn):
            self._apply_inline_hints(orch)
            return
        self._stop_reload_worker()
        worker = _VoiceReloadWorker(orch)
        _ACTIVE_VOICE_RELOAD_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_VOICE_RELOAD_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.completed.connect(
            lambda report, o=orch: self._on_voice_reload_completed(o, report)
        )
        self._reload_worker = worker
        worker.start()

    def _on_voice_pack_ready(self) -> None:
        self.refresh_voice_pack_state()

    def open_running(self, preset: CharacterPreset) -> None:
        from openvts_live.memory.service import MemoryService
        from openvts_live.runtime.orchestrator import LiveSessionOrchestrator

        self._teardown_orchestrator()
        active_preset = self.repo.get_preset(preset.id) or preset
        active_persona = self.repo.get_persona(active_preset.persona_id)
        active_cfg = self.repo.load_config()

        if self._tts_service is not None:
            voice_pack = self.repo.get_voice_pack(active_preset.voice_pack_id)
            self._tts_service.set_active_voice_profile(
                voice_pack,
                pitch_shift=active_preset.pitch_shift,
                speaker_name=active_preset.name,
            )
            if self._vts_controller is not None:
                self._tts_service.set_lipsync_callback(
                    self._vts_controller.set_lipsync_level_sync
                )

        self.running_view.load_preset(active_preset)

        if self._external_memory_service is not None:
            self._memory_service = self._external_memory_service
            self._owns_memory = False
        else:
            self._memory_service = MemoryService(base_dir=self.repo.base_dir)
            self._owns_memory = True

        def _guard_turn_result(event: object, result: object) -> None:
            if self._orchestrator is not orch:
                return
            self._on_orchestrator_turn_result(event, result)

        def _guard_turn_timing(event: object, result: object) -> None:
            if self._orchestrator is not orch:
                return
            self._on_orchestrator_turn_timing(event, result)

        def _guard_tool_event(tool_event: object) -> None:
            if self._orchestrator is not orch:
                return
            self._on_orchestrator_tool_event(tool_event)

        def _guard_status_change(text: str) -> None:
            if self._orchestrator is not orch:
                return
            cleaned = str(text or "").strip()
            if cleaned.startswith("大模型调用失败：") or cleaned.startswith("大模型调用失败:"):
                sep = "：" if "：" in cleaned else ":"
                reason = cleaned.split(sep, 1)[-1].strip()
                if not HomePresetsPage._orchestrator_llm_configured(orch):
                    # Not configured yet: show 未配置 and the plain setup hint, no failed probe.
                    self.running_view.set_llm_status("unconfigured")
                    self._apply_inline_hints(orch)
                    return
                self.running_view.set_llm_status("failed", reason)
                self._persist_live_llm_probe(orch, ok=False, message=reason)
                self.running_view.set_status_hint(
                    cleaned,
                    action_text="检查大模型",
                    action_tab="llm",
                )
            elif (self._pause_in_progress or self._ai_desired_paused) and (
                cleaned in _ROUTINE_STOP_STATUSES
            ):
                # Do not let pause-triggered stop notices clobber an active warning hint.
                return
            else:
                self.running_view.set_status_hint(cleaned)

        def _guard_model_changed(
            old_name: str,
            new_name: str,
            matched_profile: object | None,
        ) -> None:
            if self._orchestrator is not orch:
                return
            self.running_view.notify_model_changed(old_name, new_name, matched_profile)

        orch = LiveSessionOrchestrator(
            config=active_cfg,
            preset=active_preset,
            persona=active_persona,
            repo=self.repo,
            vts_backend=self._vts_controller,
            tts_service=self._tts_service,
            memory_service=self._memory_service,
            on_turn_result=_guard_turn_result,
            on_turn_timing=_guard_turn_timing,
            on_tool_event=_guard_tool_event,
            on_status_change=_guard_status_change,
            on_model_changed=_guard_model_changed,
        )
        self._orchestrator = orch
        mem_ref = self._memory_service
        preset_id_ref = active_preset.id
        self.running_view.set_short_term_count_provider(
            lambda pid=preset_id_ref, svc=mem_ref: svc.short_term.pending_bytes(pid)
        )
        self.running_view.set_orchestrator_active(True)
        self.running_view.set_active_model_status("", matched=False)
        self.running_view.refresh_status()
        self._apply_inline_hints(orch)
        self.stack.setCurrentWidget(self.running_view)
        self._start_model_poll(orch)

    def _start_model_poll(self, orch: LiveSessionOrchestrator) -> None:
        self._stop_model_poll()
        if self._vts_controller is None:
            return
        timer = QTimer(self)
        timer.setInterval(3000)

        def _tick() -> None:
            if self._orchestrator is not orch:
                self._stop_model_poll()
                return
            current_task = getattr(self, "_model_poll_task", None)
            if current_task is not None and not current_task.done():
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = loop.create_task(orch._read_avatar_snapshot(warn=False))
            self._model_poll_task = task

            def _clear_task(done_task: asyncio.Task[object]) -> None:
                if getattr(self, "_model_poll_task", None) is done_task:
                    self._model_poll_task = None

            task.add_done_callback(_clear_task)

        timer.timeout.connect(_tick)
        self._model_poll_timer = timer
        timer.start()
        _tick()

    def _stop_model_poll(self) -> None:
        timer = getattr(self, "_model_poll_timer", None)
        if timer is not None:
            with contextlib.suppress(RuntimeError):
                timer.stop()
                timer.deleteLater()
            self._model_poll_timer = None
        task = getattr(self, "_model_poll_task", None)
        if task is not None:
            self._model_poll_task = None
            if not task.done():
                task.cancel()

    def _on_wizard_saved(self, preset: CharacterPreset) -> None:
        self.show_home()
        self.library_changed.emit()
        bar = InfoBar.success(
            title="已保存",
            content=f"预设「{preset.name}」已创建。",
            duration=8000,
            position=InfoBarPosition.TOP,
            parent=self,
        )
        add_widget = getattr(bar, "addWidget", None)
        if callable(add_widget):
            go_live_btn = PushButton("立即开播", bar)
            go_live_btn.clicked.connect(lambda _=False, p=preset: self._go_live_from_toast(p, bar))
            add_widget(go_live_btn)
            self._last_saved_go_live_btn = go_live_btn

    def _go_live_from_toast(self, preset: CharacterPreset, bar: object) -> None:
        if _is_qt_alive(bar):
            with contextlib.suppress(RuntimeError):
                bar.close()  # type: ignore[attr-defined]
        self.open_running(preset)

    def _on_delete_preset(self, preset_id: str) -> None:
        self._request_delete_preset(preset_id)


def _persona_subtitle(persona: RolePersona) -> str:
    prompt = persona.system_prompt.strip()
    if not prompt:
        return "暂无设定描述，点击卡片编辑补充人设设定。"
    first_line = next((line.strip() for line in prompt.splitlines() if line.strip()), "")
    if len(first_line) > 58:
        first_line = first_line[:58].rstrip() + "…"
    return first_line


class PersonaLibraryPage(QWidget):
    """Top-level Persona Library page owning .role.yaml import/export and card gallery."""

    library_changed = Signal()
    persona_updated = Signal(object)

    def __init__(self, repo: AssetRepository, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("persona_library_page")
        self.repo = repo
        self._selected_id: str | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.gallery = CardGalleryWidget(
            title="人设库",
            subtitle="管理角色人设与性格设定。支持手动编辑，也可以复制提示词交给 AI 助手协助。",
            empty_hint=(
                "还没有创建人设。点击下方「创建新人设」卡片，全新建立或导入别人分享的人设文件。"
            ),
            parent=self,
        )
        self.gallery.setStyleSheet("CardGalleryWidget { background-color: #f8fafc; }")

        self.search_input = QLineEdit(self.gallery)
        self.search_input.setPlaceholderText("搜索人设名称、标签或设定...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setFixedWidth(210)
        self.search_input.setMinimumHeight(32)
        self.search_input.textChanged.connect(self.gallery.set_filter_text)
        self.gallery.add_header_widget(self.search_input)

        self.add_card = AddAssetCardWidget(
            "创建新人设",
            "选择全新建立或导入",
            accent_category="persona",
            parent=self.gallery,
        )
        self.add_card.clicked.connect(lambda: self.open_create_wizard())

        root.addWidget(self.gallery, 1)

        # Hidden reusable editor kept for compatibility and draft resets.
        self.editor = PersonaEditorWidget(self.repo, self)
        self.editor.persona_saved.connect(self._on_saved)
        self.editor.setVisible(False)

    def refresh(self) -> None:
        personas = self.repo.list_personas()
        cards: list[AssetCardWidget] = []
        for persona in personas:
            prompt = persona.system_prompt.strip()
            badges: list[str] = []
            if persona.mbti is not None and persona.mbti.enabled:
                badges.append(f"MBTI {mbti_code_label(persona.mbti.model_dump(mode='json'))}")
            badges.extend(persona.traits[:2])
            badges.append(f"设定 {len(prompt)} 字" if prompt else "设定待补充")
            if persona.vts_habits:
                badges.append(f"动作 {len(persona.vts_habits)} 项")
            if persona.boundaries:
                badges.append(f"边界 {len(persona.boundaries)} 项")
            card = AssetCardWidget(
                asset_id=persona.id,
                category="persona",
                title=persona.name,
                subtitle=_persona_subtitle(persona),
                badges=badges,
                status_badge="内置" if persona.is_builtin else "自定义",
                primary_text="编辑",
                show_edit=False,
                show_delete=not persona.is_builtin,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_edit_dialog)
            card.clicked.connect(self.open_edit_dialog)
            card.edit_requested.connect(self.open_edit_dialog)
            card.delete_requested.connect(self._request_delete_persona)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)
        if self._selected_id and not any(p.id == self._selected_id for p in personas):
            self._selected_id = None

    def open_create_wizard(self, *, exec_dialog: bool = True) -> PersonaWizardDialog:
        dialog = PersonaWizardDialog(self.repo, self)
        dialog.persona_created.connect(self._on_persona_created)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def open_edit_dialog(
        self,
        persona_id: str,
        *,
        exec_dialog: bool = True,
    ) -> PersonaEditDialog | None:
        persona = self.repo.get_persona(persona_id)
        if persona is None:
            return None
        self._selected_id = persona.id
        dialog = PersonaEditDialog(self.repo, persona, self)
        dialog.persona_saved.connect(self._on_saved)
        dialog.asset_copied.connect(self._on_persona_changed)
        dialog.asset_reset.connect(self._on_persona_changed)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def _on_persona_created(self, persona: RolePersona) -> None:
        self._selected_id = persona.id
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已创建",
            content=f"人设「{persona.name}」已创建。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_saved(self, persona: RolePersona) -> None:
        self._selected_id = persona.id
        self.refresh()
        self.library_changed.emit()
        self.persona_updated.emit(persona)
        InfoBar.success(
            title="已保存",
            content=f"人设「{persona.name}」已保存。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_persona_changed(self, persona: RolePersona) -> None:
        self._selected_id = persona.id
        self.refresh()
        self.library_changed.emit()
        self.persona_updated.emit(persona)

    def _request_delete_persona(self, persona_id: str) -> bool:
        persona = self.repo.get_persona(persona_id)
        if persona is None:
            return False
        if persona.is_builtin:
            InfoBar.warning(
                title="无法删除",
                content="内置人设不能删除，但可以编辑或恢复默认。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        refs = [preset for preset in self.repo.list_presets() if preset.persona_id == persona_id]
        if refs:
            names = "、".join(preset.name for preset in refs)
            text = (
                f"人设「{persona.name}」正被 {len(refs)} 个预设引用（{names}）。"
                "删除后这些预设将找不到该人设，仍要删除吗？"
            )
        else:
            text = f"确定删除人设「{persona.name}」吗？此操作无法撤销。"
        if not ask_confirm(self, "删除人设", text, confirm_text="删除"):
            return False
        try:
            self.repo.delete_persona(persona.id)
        except BuiltinAssetError as exc:
            InfoBar.warning(
                title="无法删除",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        if self._selected_id == persona.id:
            self._selected_id = None
        self.editor.reset_draft()
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已删除",
            content=f"人设「{persona.name}」已删除。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True

class VoiceLibraryPage(QWidget):
    """Top-level Voice Library card gallery with read-only built-ins and VoiceEditDialog."""

    library_changed = Signal()
    voice_pack_updated = Signal(object)
    tts_tier_changed = Signal(str)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("voice_library_page")
        self.repo = repo
        self._synthesizer_provider = synthesizer_provider
        self._hardware_report = hardware_report
        self._selected_voice_id: str | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.gallery = CardGalleryWidget(
            title="语音库",
            subtitle="管理基础声线与原创混合声线。音调微调请在各个预设中单独设置。",
            empty_hint="还没有可用声线，点击下方「创建新声音」卡片开始混音。",
            parent=self,
        )
        self.gallery.setStyleSheet("CardGalleryWidget { background-color: #f8fafc; }")

        cfg = self.repo.load_config()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        eff_tier, _dg, _rsn = resolve_allowed_tts_tier(
            cfg.audio.tts_tier,
            hardware_report=self._hardware_report,
        )
        self.tts_tier_combo = _create_main_tts_tier_combo(
            self.gallery,
            hardware_report=self._hardware_report,
            current_tier=eff_tier,
        )
        self.tts_tier_combo.currentIndexChanged.connect(self._on_main_tts_tier_combo_changed)
        self.gallery.add_header_widget(self.tts_tier_combo)

        self.search_input = QLineEdit(self.gallery)
        self.search_input.setPlaceholderText("搜索声音名称、音色或声线...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setFixedWidth(210)
        self.search_input.setMinimumHeight(32)
        self.search_input.textChanged.connect(self.gallery.set_filter_text)
        self.gallery.add_header_widget(self.search_input)

        self.add_card = AddAssetCardWidget(
            "创建新声音",
            "选择全新建立或导入",
            accent_category="voice",
            parent=self.gallery,
        )
        self.add_card.clicked.connect(lambda: self.open_create_wizard())

        root.addWidget(self.gallery, 1)

        # Hidden picker kept for compatibility with legacy references.
        self.voice_picker = VoicePickerWidget(
            self.repo,
            self,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        self.voice_picker.setVisible(False)

    def _on_main_tts_tier_combo_changed(self) -> None:
        tier = str(self.tts_tier_combo.currentData() or "low").strip().lower()
        self.tts_tier_changed.emit(tier)

    def set_tts_tier_selection(
        self,
        tier: str,
        *,
        hardware_report: Any | None = None,
    ) -> None:
        if hardware_report is not None:
            self._hardware_report = hardware_report
        _populate_main_tts_tier_combo(
            self.tts_tier_combo,
            hardware_report=self._hardware_report,
            current_tier=tier,
        )

    def refresh(self) -> None:
        packs = self.repo.list_voice_packs()
        cards: list[AssetCardWidget] = []
        for pack in packs:
            active_tracks = [
                track for track in pack.tracks if track.source_type != VoiceTrackSourceType.EMPTY
            ]
            badges = [voice_gender_label(pack.gender), f"音色 {len(active_tracks)} 轨"]
            if pack.is_builtin:
                badges.append("开箱即用")
            card = AssetCardWidget(
                asset_id=pack.id,
                category="voice",
                title=pack.name,
                subtitle=voice_track_summary(pack),
                badges=badges,
                status_badge="内置" if pack.is_builtin else "自定义",
                primary_text="编辑",
                show_edit=False,
                show_delete=not pack.is_builtin,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_edit_dialog)
            card.clicked.connect(self.open_edit_dialog)
            card.edit_requested.connect(self.open_edit_dialog)
            if not pack.is_builtin:
                card.delete_requested.connect(self._request_delete_voice)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)
        if self._selected_voice_id and not any(p.id == self._selected_voice_id for p in packs):
            self._selected_voice_id = None

    def open_create_wizard(self, *, exec_dialog: bool = True) -> VoiceWizardDialog:
        dialog = VoiceWizardDialog(
            self.repo,
            self,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        dialog.voice_created.connect(self._on_voice_created)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def open_edit_dialog(
        self,
        voice_id: str,
        *,
        exec_dialog: bool = True,
    ) -> VoiceEditDialog | None:
        pack = self.repo.get_voice_pack(voice_id)
        if pack is None:
            return None
        self._selected_voice_id = pack.id
        dialog = VoiceEditDialog(
            self.repo,
            pack,
            self,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        dialog.asset_copied.connect(self._on_voice_changed)
        dialog.asset_reset.connect(self._on_voice_changed)
        if exec_dialog:
            if (
                dialog.exec() == QDialog.DialogCode.Accepted
                and dialog.saved_pack is not None
            ):
                self._on_voice_saved(dialog.saved_pack)
            dialog.deleteLater()
        else:
            dialog.accepted.connect(lambda d=dialog: self._on_voice_saved(d.saved_pack))
        return dialog

    def _on_voice_created(self, pack: VoicePack) -> None:
        self._selected_voice_id = pack.id
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已创建",
            content=f"声线「{pack.name}」已创建。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_voice_saved(self, pack: VoicePack | None) -> None:
        if pack is None:
            return
        self._selected_voice_id = pack.id
        self.refresh()
        self.library_changed.emit()
        self.voice_pack_updated.emit(pack)
        InfoBar.success(
            title="已保存",
            content=f"声线「{pack.name}」已保存。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_voice_changed(self, pack: VoicePack) -> None:
        self._selected_voice_id = pack.id
        self.refresh()
        self.library_changed.emit()
        self.voice_pack_updated.emit(pack)

    def _request_delete_voice(self, voice_id: str) -> bool:
        pack = self.repo.get_voice_pack(voice_id)
        if pack is None:
            return False
        if pack.is_builtin:
            InfoBar.warning(
                title="无法删除",
                content="内置声线不能删除，但可以编辑或恢复默认。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        refs = [preset for preset in self.repo.list_presets() if preset.voice_pack_id == voice_id]
        if refs:
            names = "、".join(preset.name for preset in refs)
            text = (
                f"声线「{pack.name}」正被 {len(refs)} 个预设引用（{names}）。"
                "删除后这些预设将找不到该声线，仍要删除吗？"
            )
        else:
            text = f"确定删除声线「{pack.name}」吗？此操作无法撤销。"
        if not ask_confirm(self, "删除声线", text, confirm_text="删除"):
            return False
        try:
            self.repo.delete_voice_pack(pack.id)
        except BuiltinAssetError as exc:
            InfoBar.warning(
                title="无法删除",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        if self._selected_voice_id == pack.id:
            self._selected_voice_id = None
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已删除",
            content=f"声线「{pack.name}」已删除。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True


class VaultLibraryPage(QWidget):
    """Top-level Long-Term Memory Vault card gallery with spacious inspectors."""

    library_changed = Signal()

    def __init__(self, repo: AssetRepository, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("vault_library_page")
        self.repo = repo
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.gallery = CardGalleryWidget(
            title="长期记忆库",
            subtitle="管理共享的长期记忆库。每个记忆库独立保存，可同时挂载到多个主播预设。",
            empty_hint="还没有长期记忆库。点击下方「创建新记忆库」卡片，创建独立的记忆库文件。",
            parent=self,
        )
        self.gallery.setStyleSheet("CardGalleryWidget { background-color: #f8fafc; }")

        self.search_input = QLineEdit(self.gallery)
        self.search_input.setPlaceholderText("搜索记忆库名称、说明或挂载预设...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setFixedWidth(230)
        self.search_input.setMinimumHeight(32)
        self.search_input.textChanged.connect(self.gallery.set_filter_text)
        self.gallery.add_header_widget(self.search_input)

        self.add_card = AddAssetCardWidget(
            "创建新记忆库",
            "选择全新建立或导入",
            accent_category="vault",
            parent=self.gallery,
        )
        self.add_card.clicked.connect(lambda: self.open_create_wizard())

        root.addWidget(self.gallery, 1)

    def refresh(self) -> None:
        vaults = self.repo.list_long_term_vaults()
        cards: list[AssetCardWidget] = []
        for vault in vaults:
            stats = self.repo.vault_stats(vault.id)
            mounted = self.repo.get_vault_mounted_presets(vault.id)
            badges = [
                f"事实 {stats['facts']} 条",
                f"观众 {stats['viewers']} 位",
                f"已挂载 {len(mounted)} 预设" if mounted else "未挂载",
            ]
            if vault.is_builtin:
                status_badge = "内置"
            elif mounted:
                status_badge = "共享"
            else:
                status_badge = None
            card = AssetCardWidget(
                asset_id=vault.id,
                category="vault",
                title=vault.filename,
                subtitle=vault.description or "独立长期记忆库，可按需挂载到多个预设。",
                badges=badges,
                status_badge=status_badge,
                primary_text="管理",
                show_edit=False,
                show_delete=not vault.is_builtin,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_inspector_dialog)
            card.clicked.connect(self.open_inspector_dialog)
            card.edit_requested.connect(self.open_inspector_dialog)
            card.delete_requested.connect(self._request_delete_vault)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)

    def open_create_wizard(self, *, exec_dialog: bool = True) -> VaultWizardDialog:
        dialog = VaultWizardDialog(self.repo, self)
        dialog.vault_created.connect(self._on_vault_created)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def open_inspector_dialog(
        self,
        vault_id: str,
        *,
        exec_dialog: bool = True,
    ) -> VaultInspectorDialog | None:
        meta = self.repo.get_long_term_vault(vault_id)
        if meta is None:
            return None
        dialog = VaultInspectorDialog(self.repo, meta, self)
        dialog.changed.connect(self.refresh)
        dialog.asset_copied.connect(self._on_vault_changed)
        dialog.asset_reset.connect(self._on_vault_changed)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        self.refresh()
        return dialog

    def _on_vault_created(self, meta: LongTermVaultMeta) -> None:
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已创建",
            content=f"记忆库「{meta.filename}」已创建。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_vault_changed(self, meta: LongTermVaultMeta) -> None:
        del meta
        self.refresh()
        self.library_changed.emit()

    def _request_delete_vault(self, vault_id: str, *, force: bool = False) -> bool:
        meta = self.repo.get_long_term_vault(vault_id)
        if meta is None:
            return False
        if meta.is_builtin:
            InfoBar.warning(
                title="无法删除",
                content="内置记忆库不能删除。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        mounted = self.repo.get_vault_mounted_presets(meta.id)
        if mounted and not force:
            names = "、".join(preset.name for preset in mounted)
            InfoBar.warning(
                title="无法删除",
                content=(
                    f"记忆库「{meta.filename}」正被预设 {names} 挂载，"
                    "请先调整这些预设后再删除。"
                ),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        if mounted:
            names = "、".join(preset.name for preset in mounted)
            prompt = (
                f"记忆库「{meta.filename}」正被预设 {names} 挂载。"
                "删除后这些预设将失去长期记忆，仍要删除吗？"
            )
        else:
            prompt = (
                f"确定删除记忆库「{meta.filename}」吗？"
                "其中的长期记忆与观众档案将一并清除，且无法恢复。"
            )
        if not ask_confirm(self, "删除记忆库", prompt, confirm_text="删除"):
            return False
        try:
            self.repo.delete_long_term_vault(meta.id, force=force)
        except BuiltinAssetError as exc:
            InfoBar.warning(
                title="无法删除",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return False
        self.refresh()
        self.library_changed.emit()
        InfoBar.success(
            title="已删除",
            content=f"记忆库「{meta.filename}」已删除。",
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True


class OpenVTSMainWindow(FluentWindow):
    """Native Windows 11 Fluent main window with 4 sibling navigation sections."""

    def __init__(
        self,
        repo: AssetRepository | None = None,
        vts_controller: VTSController | None = None,
        *,
        tts_service: TTSService | None = None,
        subtitle_broadcaster: SubtitleBroadcaster | None = None,
        memory_service: MemoryService | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__()
        install_global_wheel_guard(QApplication.instance())
        self.repo = repo or AssetRepository()
        self.vts_controller = vts_controller
        self.subtitle_broadcaster = subtitle_broadcaster
        self.memory_service = memory_service
        self._hardware_report = hardware_report
        self._reconnect_tasks: set[asyncio.Task[object]] = set()
        self._syncing_tts_tier = False
        self._open_settings_dialog: SettingsDialog | None = None
        self._open_preflight_dialog: PreflightDialog | None = None

        from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

        hw_report = (
            self._hardware_report
            if self._hardware_report is not None
            else probe_hardware()
        )
        self._hardware_report = hw_report
        initial_cfg, was_fresh_config = resolve_initial_desktop_config(self.repo, hw_report)

        self._tts_models_dir = str(initial_cfg.audio.tts_runtime_dir)
        self._tts_engine_signature = self._build_tts_engine_signature(initial_cfg.audio)
        self._owns_tts = tts_service is None
        if tts_service is not None:
            self.tts_service = tts_service
            if was_fresh_config:
                # Direct callers may pass a service prebuilt for the default tier
                # before the fresh-install upgrade; keep engine/config/UI in sync.
                self._align_prebuilt_tts_service_tier(initial_cfg.audio, hw_report)
        else:
            from openvts_live.tts.factory import create_tts_engine
            from openvts_live.tts.playback import AudioPlayer
            from openvts_live.tts.service import TTSService as _TTSService

            cfg = initial_cfg
            eff_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
                cfg.audio.tts_tier, hardware_report=hw_report
            )
            if downgraded:
                logger.warning(
                    "Startup TTS tier %r downgraded to %r: %s",
                    cfg.audio.tts_tier,
                    eff_tier,
                    downgrade_reason,
                )
            headless_audio = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            engine = create_tts_engine(cfg.audio, hardware_report=hw_report)
            player = AudioPlayer(
                device=cfg.audio.output_device or None,
                headless=headless_audio,
            )
            self.tts_service = _TTSService(
                synthesizer=engine,
                player=player,
                subtitle_broadcaster=self.subtitle_broadcaster,
                tts_tier=eff_tier,
            )
        if self.vts_controller is not None:
            self.tts_service.set_lipsync_callback(self.vts_controller.set_lipsync_level_sync)

        self.setWindowTitle("OpenVTS-Live")
        self.resize(1140, 740)

        self.home_page = HomePresetsPage(
            self.repo,
            self,
            vts_controller=self.vts_controller,
            tts_service=self.tts_service,
            memory_service=self.memory_service,
            hardware_report=self._hardware_report,
        )
        self.home_page.tts_tier_changed.connect(self.switch_tts_tier_from_main_ui)
        self.persona_page = PersonaLibraryPage(self.repo, self)
        self.persona_page.persona_updated.connect(self._on_persona_updated)
        self.voice_page = VoiceLibraryPage(
            self.repo,
            self,
            synthesizer_provider=self._get_shared_preview_synthesizer,
            hardware_report=self._hardware_report,
        )
        self.voice_page.voice_pack_updated.connect(self._on_voice_pack_updated)
        self.voice_page.tts_tier_changed.connect(self.switch_tts_tier_from_main_ui)
        self.vault_page = VaultLibraryPage(self.repo, self)
        self.model_adapter_page = ModelAdapterPage(
            self.repo,
            self,
            vts_controller=self.vts_controller,
        )
        self.model_adapter_page.model_profile_saved.connect(self._on_model_profile_saved)
        self.home_page.running_view.open_model_adapter_requested.connect(
            lambda: self.switchTo(self.model_adapter_page)
        )
        self.home_page.open_settings_requested.connect(
            lambda tab: self.open_settings_dialog(tab=tab)
        )
        self.home_page.open_preflight_requested.connect(self.open_preflight_dialog)
        for page in (self.home_page, self.persona_page, self.voice_page, self.vault_page):
            page.library_changed.connect(self._refresh_all_libraries)

        self.addSubInterface(self.home_page, FluentIcon.HOME, "预设")
        self.addSubInterface(self.persona_page, FluentIcon.PEOPLE, "人设库")
        self.addSubInterface(self.voice_page, FluentIcon.MUSIC, "语音库")
        self.addSubInterface(self.vault_page, FluentIcon.FOLDER, "长期记忆库")
        self.addSubInterface(self.model_adapter_page, FluentIcon.PALETTE, "模型适配")

        self.settings_nav_item = self.navigationInterface.addItem(
            routeKey="settings_dialog",
            icon=FluentIcon.SETTING,
            text="连接与设置",
            onClick=self.open_settings_dialog,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
        )

        self.stackedWidget.currentChanged.connect(self._on_page_changed)

    def _align_prebuilt_tts_service_tier(
        self,
        audio_cfg: Any,
        hw_report: Any | None,
    ) -> None:
        """Rebuild an externally passed TTSService whose tier disagrees with ``audio_cfg``.

        Rebuilds when the service reports a different effective tier, or when its
        tier is unknown but it already holds a synthesizer (built for a stale config).
        """
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        service = self.tts_service
        if service is None:
            return
        target_tier, _dg, _rsn = resolve_allowed_tts_tier(
            str(getattr(audio_cfg, "tts_tier", "low") or "low"),
            hardware_report=hw_report,
        )
        caps = getattr(service, "_tts_capabilities", None)
        current_tier = str(getattr(caps, "tier", "") or "") if caps is not None else ""
        has_synth = getattr(service, "_synthesizer", None) is not None
        if current_tier == target_tier:
            return
        if not current_tier and not has_synth:
            # Nothing built yet: only sync capability metadata.
            set_tier_fn = getattr(service, "set_tts_tier", None)
            if callable(set_tier_fn):
                set_tier_fn(target_tier)
            return
        logger.info(
            "Fresh install upgraded TTS tier to %r; rebuilding prebuilt %r synthesizer.",
            target_tier,
            current_tier or "unknown",
        )
        try:
            self._rebuild_tts_engine_for_config(audio_cfg, hardware_report=hw_report)
        except Exception:
            logger.exception("Failed to rebuild TTS engine for fresh-install tier %r", target_tier)
            return
        set_tier_fn = getattr(service, "set_tts_tier", None)
        if callable(set_tier_fn):
            set_tier_fn(target_tier)

    def _refresh_all_libraries(self) -> None:
        self.home_page.refresh_presets()
        self.persona_page.refresh()
        self.voice_page.refresh()
        self.vault_page.refresh()

    def _on_page_changed(self, index: int) -> None:
        widget = self.stackedWidget.widget(index)
        if widget is self.home_page:
            self.home_page.refresh_presets()
        elif widget is self.persona_page:
            self.persona_page.refresh()
        elif widget is self.voice_page:
            self.voice_page.refresh()
        elif widget is self.vault_page:
            self.vault_page.refresh()
        elif widget is self.model_adapter_page:
            self.model_adapter_page.refresh()

    def _on_model_profile_saved(self, profile: object) -> None:
        orch = getattr(self.home_page, "_orchestrator", None)
        if orch is not None and hasattr(orch, "reload_active_model_profile"):
            orch.reload_active_model_profile(profile)

    def _get_shared_preview_synthesizer(self) -> Any | None:
        """Return the active main-window synthesizer when ready for preview reuse."""
        synth = getattr(self.tts_service, "_synthesizer", None)
        if synth is None:
            return None
        try:
            current_sig = self._build_tts_engine_signature(self.repo.load_config().audio)
            if current_sig != self._tts_engine_signature:
                return None
        except Exception:
            return None
        return synth

    @staticmethod
    def _build_tts_engine_signature(audio_cfg: object) -> tuple[object, ...]:
        pp = getattr(audio_cfg, "tts_postprocess", None) or {}
        pp_tuple = (
            tuple(sorted((str(k), bool(v)) for k, v in pp.items()))
            if isinstance(pp, dict)
            else ()
        )
        return (
            str(getattr(audio_cfg, "tts_tier", "low") or "low"),
            str(getattr(audio_cfg, "tts_device", "auto") or "auto"),
            getattr(audio_cfg, "tts_cosyvoice_fp16", None),
            str(getattr(audio_cfg, "tts_language", "ZH") or "ZH"),
            round(float(getattr(audio_cfg, "tts_speed_multiplier", 1.0)), 3),
            str(getattr(audio_cfg, "tts_runtime_dir", "") or ""),
            str(getattr(audio_cfg, "tts_qwen_venv_dir", "") or ""),
            str(getattr(audio_cfg, "tts_qwen_model_mode", "auto") or "auto"),
            str(getattr(audio_cfg, "tts_qwen_speaker", "") or ""),
            str(getattr(audio_cfg, "tts_qwen_model_id", "") or ""),
            str(getattr(audio_cfg, "tts_qwen_base_model_id", "") or ""),
            pp_tuple,
        )

    def _on_persona_updated(self, persona: object) -> None:
        """Hot-apply edited RolePersona face overrides when bound to the running preset."""
        if persona is None:
            return
        persona_id = str(getattr(persona, "id", "") or "")
        if not persona_id:
            return
        orch = getattr(self.home_page, "_orchestrator", None)
        active_preset = getattr(orch, "preset", None) if orch is not None else None
        if active_preset is None or getattr(active_preset, "persona_id", None) != persona_id:
            return
        updater = getattr(orch, "update_persona", None)
        if callable(updater):
            updater(persona)
        elif self.vts_controller is not None:
            fp = getattr(persona, "face_params", None)
            eye = float(getattr(fp, "eye_open_idle", 0.70)) if fp is not None else 0.70
            mouth = float(getattr(fp, "mouth_open_scale", 1.00)) if fp is not None else 1.00
            self.vts_controller.set_face_params(eye_open_idle=eye, mouth_open_scale=mouth)
            ed_setter = getattr(self.vts_controller, "set_emotion_durations", None)
            if callable(ed_setter):
                ed_setter(getattr(persona, "emotion_durations", None))

    def _on_voice_pack_updated(self, pack: object) -> None:
        """Hot-reload edited VoicePack into active TTSService when bound to the running preset."""
        if pack is None or self.tts_service is None:
            return
        pack_id = str(getattr(pack, "id", "") or "")
        if not pack_id:
            return
        orch = getattr(self.home_page, "_orchestrator", None)
        active_preset = getattr(orch, "preset", None) if orch is not None else None
        if active_preset is None:
            return
        if getattr(active_preset, "voice_pack_id", None) != pack_id:
            return
        self.tts_service.set_active_voice_profile(
            pack,
            pitch_shift=float(getattr(active_preset, "pitch_shift", 0.0)),
            speaker_name=str(getattr(active_preset, "name", "")),
        )

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _sync_main_tier_combos(self, tier: str) -> None:
        self.home_page.set_tts_tier_selection(tier, hardware_report=self._hardware_report)
        self.voice_page.set_tts_tier_selection(tier, hardware_report=self._hardware_report)
        dlg = self._open_settings_dialog
        if dlg is not None and _is_qt_alive(dlg):
            combo = getattr(dlg, "tts_tier_combo", None)
            if combo is not None:
                idx = combo.findData(tier)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
                    refresh_hint = getattr(dlg, "_refresh_tts_device_hint", None)
                    refresh_status = getattr(dlg, "_refresh_voicelab_status", None)
                    if callable(refresh_hint):
                        refresh_hint()
                    if callable(refresh_status):
                        refresh_status()

    def _is_tier_runtime_ready(self, tier: str, audio_cfg: Any) -> tuple[bool, str]:
        runtime_dir = str(getattr(audio_cfg, "tts_runtime_dir", "") or "")
        if tier == "xhigh":
            from openvts_live.tts.qwen_tts_engine import qwen_tts_runtime_status

            venv_dir = str(getattr(audio_cfg, "tts_qwen_venv_dir", "") or "").strip()
            qst = qwen_tts_runtime_status(runtime_dir, venv_dir or None)
            if qst.get("ready"):
                return True, ""
            return False, "超高档声音还没安装好，现在安装吗？"
        from openvts_live.storage.model_downloader import voicelab_runtime_status

        st = voicelab_runtime_status(runtime_dir)
        vl_ready = bool(st.get("ready"))
        gpu_ready = bool(st.get("gpu_available"))
        cosy_ready = bool(st.get("cosyvoice_ready"))
        if tier == "high":
            if vl_ready and cosy_ready:
                return True, ""
            return False, "高档声音还没安装好，现在安装吗？"
        if tier == "medium":
            if not vl_ready:
                return False, "中档声音还没安装好，现在安装吗？"
            if not gpu_ready:
                return False, "中档声音还没开启显卡加速，现在安装加速组件吗？"
            return True, ""
        if vl_ready:
            return True, ""
        return False, "标准声音还没安装好，现在安装吗？"

    def switch_tts_tier_from_main_ui(self, tier: str) -> str:
        """Persist, hot-switch, and synchronize the voice tier from main-page selectors."""
        if self._syncing_tts_tier:
            return str(self.repo.load_config().audio.tts_tier or "low")
        self._syncing_tts_tier = True
        try:
            from openvts_live.storage.hardware import resolve_allowed_tts_tier

            eff_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
                tier,
                hardware_report=self._hardware_report,
            )
            self._sync_main_tier_combos(eff_tier)
            if downgraded and downgrade_reason:
                InfoBar.warning(
                    title="硬件不支持该档位",
                    content=downgrade_reason,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )

            cfg = self.repo.load_config()
            cfg.audio.tts_tier = eff_tier  # type: ignore[assignment]
            self.repo.save_config(cfg)
            self._on_settings_saved(cfg)

            if not self._is_headless_mode():
                ready, reason = self._is_tier_runtime_ready(eff_tier, cfg.audio)
                if not ready:
                    ok, _msg = prompt_and_install_voice_engine(
                        self,
                        tier=eff_tier,
                        runtime_dir=cfg.audio.tts_runtime_dir,
                        reason=reason,
                        qwen_venv_dir=str(
                            getattr(cfg.audio, "tts_qwen_venv_dir", "") or ""
                        ).strip(),
                    )
                    if ok:
                        self._rebuild_tts_engine_for_config(
                            cfg.audio,
                            hardware_report=self._hardware_report,
                        )
                        self.home_page.refresh_voice_pack_state(reload_models=True)
            return eff_tier
        finally:
            self._syncing_tts_tier = False

    def open_settings_dialog(
        self,
        *,
        exec_dialog: bool = True,
        tab: str | int | None = None,
        focus: str | None = None,
    ) -> SettingsDialog:
        initial_cfg = self.repo.load_config()
        if self.vts_controller is not None:
            initial_cfg.vts.tracking_profile = self.vts_controller.tracking_profile
        dialog = SettingsDialog(
            self.repo,
            self,
            initial_config=initial_cfg,
            vts_controller=self.vts_controller,
            initial_tab=tab,
            initial_focus=focus,
        )
        self._open_settings_dialog = dialog
        dialog.config_saved.connect(self._on_settings_saved)
        dialog.voice_pack_changed.connect(self._on_settings_voice_pack_changed)
        dialog.llm_probe_changed.connect(self._on_settings_llm_probe_changed)
        if exec_dialog:
            try:
                dialog.exec()
            finally:
                if self._open_settings_dialog is dialog:
                    self._open_settings_dialog = None
                dialog.deleteLater()
        return dialog

    def open_preflight_dialog(self, *, exec_dialog: bool = True) -> PreflightDialog:
        dialog = PreflightDialog(
            self.repo,
            self,
            vts_controller=self.vts_controller,
        )
        dialog.open_settings_requested.connect(
            lambda tab: self.open_settings_dialog(tab=tab)
        )
        dialog.reconnect_vts_requested.connect(lambda: self._schedule_vts_reconnect(dialog))
        self._open_preflight_dialog = dialog
        if exec_dialog:
            try:
                dialog.exec()
            finally:
                if self._open_preflight_dialog is dialog:
                    self._open_preflight_dialog = None
                dialog.deleteLater()
        return dialog

    def _on_vts_connection_changed(self, connected: bool) -> None:
        """Update the live view and auto-recheck an open preflight once VTS connects."""
        self.home_page.running_view.set_vts_connected(connected)
        if not connected:
            return
        dialog = getattr(self, "_open_preflight_dialog", None)
        if dialog is None or not _is_qt_alive(dialog):
            return
        with contextlib.suppress(RuntimeError):
            if dialog.isVisible():
                dialog.panel.recheck()

    def maybe_show_first_run_preflight(self) -> PreflightDialog | None:
        if is_preflight_dismissed(self.repo):
            return None
        dialog = self.open_preflight_dialog(exec_dialog=False)
        dialog.show()
        return dialog

    async def reconnect_vts_async(self) -> Literal["connected", "connecting", "failed"]:
        ctrl = self.vts_controller
        if ctrl is None:
            return "failed"
        if ctrl.is_vts_ready:
            self.home_page.running_view.set_vts_connected(True)
            return "connected"
        from openvts_live.vts.client import VTSClient

        client = ctrl.client
        if client is None:
            cfg = self.repo.load_config()
            client = VTSClient(config=cfg.vts)
            ctrl.client = client
        # Never restart connect() while already connected/authenticating (keeps VTS popup alive).
        if client.is_connected or bool(getattr(client, "is_connecting", False)):
            return "connecting"
        try:
            await client.connect(
                auto_authenticate=True,
                open_timeout=2.0,
                auth_timeout=30.0,
            )
            if ctrl.is_vts_ready:
                self.home_page.running_view.set_vts_connected(True)
                return "connected"
            if client.is_connected or bool(getattr(client, "is_connecting", False)):
                return "connecting"
            self.home_page.running_view.set_vts_connected(False)
            return "failed"
        except Exception as exc:
            logger.warning("Manual VTS reconnect failed (%s).", exc)
            with contextlib.suppress(Exception):
                await client.close()
            self.home_page.running_view.set_vts_connected(False)
            return "failed"

    def _schedule_vts_reconnect(self, dialog: PreflightDialog | None = None) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            parent = dialog if _is_qt_alive(dialog) else self
            InfoBar.warning(
                title="无法重连",
                content="程序还在准备中，请稍等几秒再点「重新连接」；一直这样请重启软件。",
                position=InfoBarPosition.TOP,
                parent=parent,
            )
            return

        async def _run() -> None:
            status = await self.reconnect_vts_async()
            dialog_alive = _is_qt_alive(dialog)
            if dialog_alive and dialog is not None:
                with contextlib.suppress(RuntimeError):
                    dialog.panel.recheck()
            toast_parent = dialog if (dialog_alive and dialog is not None) else self
            if not _is_qt_alive(toast_parent):
                return
            if status == "connected":
                InfoBar.success(
                    title="VTube Studio 已连接",
                    content="表情和口型现在可以同步了。",
                    position=InfoBarPosition.TOP,
                    parent=toast_parent,
                )
            elif status == "connecting":
                InfoBar.info(
                    title="正在等待 VTube Studio 授权",
                    content="请切到 VTube Studio 点「允许」（30 秒内有效）；"
                    "没看到弹窗就再点一次「重新连接」。",
                    position=InfoBarPosition.TOP,
                    parent=toast_parent,
                )
            else:
                InfoBar.warning(
                    title="尚未连上 VTube Studio",
                    content="请确认已开启「插件 API」（端口 8001），并在 VTS 弹窗里点「允许」。",
                    position=InfoBarPosition.TOP,
                    parent=toast_parent,
                )

        task = loop.create_task(_run())
        self._reconnect_tasks.add(task)
        task.add_done_callback(self._reconnect_tasks.discard)

    def _reload_tts_engine(self) -> None:
        synthesizer = getattr(self.tts_service, "_synthesizer", None)
        reload_fn = getattr(synthesizer, "reload", None)
        if callable(reload_fn):
            with contextlib.suppress(Exception):
                reload_fn()

    def _rebuild_tts_engine_for_config(
        self,
        audio_cfg: object,
        *,
        hardware_report: dict[str, object] | None = None,
    ) -> None:
        if self.tts_service is None:
            return
        import threading

        from openvts_live.tts.factory import create_tts_engine

        new_engine = create_tts_engine(
            audio_cfg,  # type: ignore[arg-type]
            hardware_report=hardware_report,
        )
        replace_fn = getattr(self.tts_service, "replace_synthesizer", None)
        if callable(replace_fn):
            replace_fn(new_engine, async_close=True)
            return
        old_engine = getattr(self.tts_service, "_synthesizer", None)
        self.tts_service._synthesizer = new_engine
        if old_engine is not None and old_engine is not new_engine:
            close_fn = getattr(old_engine, "close", None)
            if callable(close_fn):
                pool = getattr(self, "_engine_close_threads", None)
                if pool is None:
                    pool = set()
                    self._engine_close_threads = pool

                def _close_bg(fn: object = close_fn) -> None:
                    with contextlib.suppress(Exception):
                        fn()  # type: ignore[operator]

                t = threading.Thread(
                    target=_close_bg,
                    name="openvts-tts-dispose",
                    daemon=True,
                )
                pool.add(t)
                t.start()

    def _on_settings_saved(self, cfg: object) -> None:
        vts_cfg = getattr(cfg, "vts", None)
        profile = getattr(vts_cfg, "tracking_profile", None)
        if self.vts_controller is not None and profile in ("ios", "vbridger"):
            self.vts_controller.set_tracking_profile(profile)
        audio_cfg = getattr(cfg, "audio", None)
        tts_dir_changed = False
        tts_engine_changed = False
        if audio_cfg is not None:
            new_tts_dir = str(getattr(audio_cfg, "tts_runtime_dir", "") or "")
            if new_tts_dir and new_tts_dir != self._tts_models_dir:
                self._tts_models_dir = new_tts_dir
                tts_dir_changed = True
            prev_sig = getattr(self, "_tts_engine_signature", None)
            new_sig = OpenVTSMainWindow._build_tts_engine_signature(audio_cfg)
            if prev_sig is not None and new_sig != prev_sig:
                self._tts_engine_signature = new_sig
                tts_engine_changed = True
        eff_tier: str | None = None
        if audio_cfg is not None and self.tts_service is not None:
            from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

            hw_report = probe_hardware()
            raw_tier = str(getattr(audio_cfg, "tts_tier", "low") or "low")
            eff_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
                raw_tier, hardware_report=hw_report
            )
            if downgraded:
                logger.warning(
                    "Settings-saved TTS tier %r downgraded to %r: %s",
                    raw_tier,
                    eff_tier,
                    downgrade_reason,
                )
            dev = getattr(audio_cfg, "output_device", "") or None
            player = getattr(self.tts_service, "_player", None)
            if player is not None and hasattr(player, "set_device"):
                player.set_device(dev)
            if tts_engine_changed:
                self._rebuild_tts_engine_for_config(audio_cfg, hardware_report=hw_report)
            set_tier_fn = getattr(self.tts_service, "set_tts_tier", None)
            if callable(set_tier_fn):
                set_tier_fn(eff_tier)
        if audio_cfg is not None:
            saved_tier = eff_tier if eff_tier is not None else str(
                getattr(audio_cfg, "tts_tier", "low") or "low"
            )
            self._sync_main_tier_combos(saved_tier)
        self.home_page.on_config_updated(cfg)
        if hasattr(self.home_page, "_refresh_tts_tier_badge"):
            self.home_page._refresh_tts_tier_badge()
        self.home_page.running_view.refresh_status()
        orchestrator = getattr(self.home_page, "_orchestrator", None)
        orchestrator_active = orchestrator is not None
        if orchestrator_active and audio_cfg is not None:
            refresh_caps = getattr(orchestrator, "refresh_tts_capabilities", None)
            if callable(refresh_caps):
                refresh_caps(
                    eff_tier if eff_tier is not None else getattr(audio_cfg, "tts_tier", "low")
                )
        if tts_dir_changed and not tts_engine_changed and not orchestrator_active:
            self._reload_tts_engine()
        self.home_page.refresh_voice_pack_state(reload_models=tts_dir_changed)

    def _on_settings_voice_pack_changed(self, ok: bool) -> None:
        if not ok:
            return
        if getattr(self.home_page, "_orchestrator", None) is None:
            self._reload_tts_engine()
        self.home_page.refresh_voice_pack_state()

    def _on_settings_llm_probe_changed(
        self, ok: bool, message: str, signature: str = ""
    ) -> None:
        """Sync the running-view chip with a probe result for the saved LLM config."""
        saved_cfg = self.repo.load_config()
        if signature and config_llm_signature(saved_cfg) != signature:
            # The probe was for unsaved edits; the saved config's status is unchanged.
            return
        self.home_page.on_llm_probe_changed(bool(ok), str(message or ""))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.home_page.stop_preset()
        if drain_active_model_workers(wait_ms=1500):
            logger.warning(
                "Some voice pack download workers did not exit within the shutdown window."
            )
        if drain_active_settings_workers(wait_ms=1500):
            logger.warning(
                "Some settings workers did not exit within the shutdown window."
            )
        if drain_active_preflight_workers(wait_ms=1500):
            logger.warning(
                "Some preflight workers did not exit within the shutdown window."
            )
        join_disposes = getattr(self.tts_service, "join_pending_disposes", None)
        if callable(join_disposes):
            with contextlib.suppress(Exception):
                join_disposes(timeout=5.0)
        for t in list(getattr(self, "_engine_close_threads", ())):
            with contextlib.suppress(Exception):
                t.join(timeout=1.0)
        from openvts_live.ui.widgets.voice_picker import drain_active_preview_workers

        if drain_active_preview_workers(timeout_ms=3000):
            logger.warning(
                "Some voice preview workers did not exit within the shutdown window."
            )
        if drain_active_voice_reload_workers(wait_ms=1500):
            logger.warning(
                "Some voice model reload workers did not exit within the shutdown window."
            )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            if self._owns_tts:
                loop.create_task(self.tts_service.close())
            if self.subtitle_broadcaster is not None and self.subtitle_broadcaster.is_running:
                loop.create_task(self.subtitle_broadcaster.stop())
        super().closeEvent(event)


def launch_desktop_app(
    base_dir: str | Path = "data",
    *,
    data_dir: str | Path | None = None,
    connect_vts: bool = True,
    vts_profile: str | None = None,
) -> int:
    """Launch the native Windows 11 Fluent desktop shell with ``qasync`` and ``VTSController``."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    resolved_dir = data_dir if data_dir is not None else base_dir
    if not is_logging_configured():
        configure_logging()
    install_runtime_crash_diagnostics(Path(resolved_dir) / "logs")

    import qasync

    from openvts_live.tts.factory import create_tts_engine
    from openvts_live.tts.playback import AudioPlayer
    from openvts_live.tts.service import TTSService
    from openvts_live.tts.subtitles import SubtitleBroadcaster
    from openvts_live.vts.client import VTSClient
    from openvts_live.vts.mixer import VTSController

    _set_windows_app_user_model_id()
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    install_global_wheel_guard(app)
    icon_path = resolve_app_icon_path()
    app_icon: QIcon | None = None
    if icon_path is not None:
        candidate_icon = QIcon(str(icon_path))
        if not candidate_icon.isNull():
            app_icon = candidate_icon
            app.setWindowIcon(app_icon)
    setTheme(Theme.LIGHT)
    setThemeColor("#0067c0")

    from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

    repo = AssetRepository(base_dir=resolved_dir)
    ensure_builtin_assets(repo)
    hw_report = probe_hardware()
    # Resolve the fresh-install recommended tier BEFORE building the TTS engine so the
    # initial synthesizer matches the tier saved to config.yaml and shown in the UI.
    cfg, _was_fresh = resolve_initial_desktop_config(repo, hw_report)
    if vts_profile in ("ios", "vbridger"):
        cfg.vts.tracking_profile = vts_profile  # type: ignore[assignment]
    vts_client = VTSClient(config=cfg.vts) if connect_vts else None
    vts_controller = VTSController(
        client=vts_client,
        config=cfg.vts,
        fps=60.0,
        tracking_profile=cfg.vts.tracking_profile,
        vbridger_auto_create_missing=cfg.vts.vbridger_auto_create_missing,
    )

    headless_audio = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    eff_startup_tier, dg_startup, rsn_startup = resolve_allowed_tts_tier(
        cfg.audio.tts_tier, hardware_report=hw_report
    )
    if dg_startup:
        logger.warning(
            "App launch TTS tier %r downgraded to %r: %s",
            cfg.audio.tts_tier,
            eff_startup_tier,
            rsn_startup,
        )
    tts_engine = create_tts_engine(cfg.audio, hardware_report=hw_report)
    audio_player = AudioPlayer(
        device=cfg.audio.output_device or None,
        headless=headless_audio,
    )
    subtitle_broadcaster: SubtitleBroadcaster | None = (
        SubtitleBroadcaster(
            host=cfg.audio.subtitle_host,
            port=cfg.audio.subtitle_port,
        )
        if cfg.audio.subtitle_enabled
        else None
    )
    tts_service = TTSService(
        synthesizer=tts_engine,
        player=audio_player,
        subtitle_broadcaster=subtitle_broadcaster,
        tts_tier=eff_startup_tier,
    )
    tts_service.set_lipsync_callback(vts_controller.set_lipsync_level_sync)

    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    window = OpenVTSMainWindow(
        repo=repo,
        vts_controller=vts_controller,
        tts_service=tts_service,
        subtitle_broadcaster=subtitle_broadcaster,
        hardware_report=hw_report,
    )
    if app_icon is not None:
        window.setWindowIcon(app_icon)
    vts_controller.set_on_connection_change(window._on_vts_connection_changed)

    def _on_vts_inject_error(err: str | None) -> None:
        rv = window.home_page.running_view
        if err:
            logger.warning("VTS parameter injection failed: %s", err)
            rv.set_status_hint(
                "VTS 参数发送失败：形象动作没能同步到 VTube Studio（可能已断开）",
                action_text="去检查 VTS",
                action_tab="vts",
            )
        elif rv.hint_label.text().strip().startswith("VTS 参数发送失败"):
            orch = window.home_page._orchestrator
            if orch is not None:
                window.home_page._apply_inline_hints(orch)
            else:
                rv.set_status_hint("")

    vts_controller.set_on_inject_error(_on_vts_inject_error)
    window.show()
    QTimer.singleShot(0, signal_ready_event)
    if not headless_audio:
        QTimer.singleShot(250, lambda: window.maybe_show_first_run_preflight())

    async def _bootstrap_vts() -> None:
        nonlocal subtitle_broadcaster
        await vts_controller.start()
        if subtitle_broadcaster is not None:
            try:
                await subtitle_broadcaster.start()
                logger.info(
                    "OBS subtitle broadcaster listening at %s",
                    subtitle_broadcaster.ws_url,
                )
            except OSError as exc:
                logger.warning(
                    "OBS subtitle broadcaster unavailable on %s (%s); continuing without it.",
                    subtitle_broadcaster.ws_url,
                    exc,
                )
                subtitle_broadcaster = None
                tts_service.set_subtitle_broadcaster(None)
                window.subtitle_broadcaster = None
        await tts_service.start()
        if vts_controller.client is None:
            window.home_page.running_view.set_vts_connected(False)
            return
        # Reuse whatever client is on the controller (a manual reconnect may have started
        # the handshake already) instead of overwriting it with a second client.
        status = await connect_vts_client_once(vts_controller)
        window.home_page.running_view.set_vts_connected(
            status == "connected" or vts_controller.is_vts_ready
        )

    async def _shutdown_vts() -> None:
        with contextlib.suppress(Exception):
            window.home_page.stop_preset()
        reconnect_tasks = list(getattr(window, "_reconnect_tasks", ()))
        for task in reconnect_tasks:
            task.cancel()
        pending_bg = (
            set(window.home_page._bg_tasks)
            | set(window.home_page._teardown_tasks)
            | set(window.home_page.running_view._background_tasks)
            | set(reconnect_tasks)
        )
        if pending_bg:
            await asyncio.gather(*pending_bg, return_exceptions=True)
        with contextlib.suppress(Exception):
            await tts_service.close()
        if subtitle_broadcaster is not None:
            with contextlib.suppress(Exception):
                await subtitle_broadcaster.stop()
        with contextlib.suppress(Exception):
            await vts_controller.stop()
        clients: list[Any] = []
        for candidate in (getattr(vts_controller, "client", None), vts_client):
            if candidate is not None and not any(candidate is c for c in clients):
                clients.append(candidate)
        for client in clients:
            with contextlib.suppress(Exception):
                await client.close()

    bootstrap_task: asyncio.Task[None] | None = None

    with loop:
        bootstrap_task = loop.create_task(_bootstrap_vts())
        try:
            loop.run_forever()
        finally:
            if bootstrap_task is not None and not bootstrap_task.done():
                bootstrap_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    loop.run_until_complete(bootstrap_task)
            loop.run_until_complete(_shutdown_vts())
    return 0


__all__ = [
    "HomePresetsPage",
    "OpenVTSMainWindow",
    "PersonaLibraryPage",
    "VaultLibraryPage",
    "VoiceLibraryPage",
    "launch_desktop_app",
]
