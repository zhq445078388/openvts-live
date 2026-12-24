"""Main Windows 11 Fluent desktop window and application entrypoint."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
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
    Theme,
    setTheme,
    setThemeColor,
)

from openvts_live.logging_setup import get_logger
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
from openvts_live.tts.capabilities import get_tts_capabilities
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
from openvts_live.ui.widgets.model_adapter_page import ModelAdapterPage
from openvts_live.ui.widgets.persona_editor import PersonaEditorWidget
from openvts_live.ui.widgets.running_view import RunningViewWidget
from openvts_live.ui.widgets.settings_dialog import (
    SettingsDialog,
    drain_active_settings_workers,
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

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: VTSController | None = None,
        tts_service: TTSService | None = None,
        memory_service: MemoryService | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("presets_page")
        self.repo = repo
        self._vts_controller = vts_controller
        self._tts_service = tts_service
        self._external_memory_service = memory_service
        self._memory_service: MemoryService | None = memory_service
        self._owns_memory = False
        self._orchestrator: LiveSessionOrchestrator | None = None
        self._reload_worker: _VoiceReloadWorker | None = None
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
                "选择全新建立或导入 .preset.yaml。"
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
        caps = get_tts_capabilities(cfg.audio.tts_tier)
        self.tts_tier_badge.setText(f"{caps.label_zh} · {cfg.audio.tts_language}")
        self.gallery.add_header_widget(self.tts_tier_badge)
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

        # 1: 4-step Wizard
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
        self.running_view.back_requested.connect(self.show_home)
        self.running_view.send_text_requested.connect(self._on_send_text)
        self.running_view.toggle_mic_requested.connect(self._on_toggle_mic)
        self.running_view.toggle_danmaku_requested.connect(self._on_toggle_danmaku)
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
            persona_name = persona.name if persona else f"（未找到）{preset.persona_id}"
            voice_name = voice.name if voice else f"（未找到）{preset.voice_pack_id}"
            vault_name = vault.filename if vault else f"（未找到）{preset.long_term_vault_id}"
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
                    f"整理 {preset.short_term_max_kb}K",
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
                content="内置预设为只读，无法删除。",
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

    def _refresh_tts_tier_badge(self) -> None:
        cfg = self.repo.load_config()
        caps = get_tts_capabilities(cfg.audio.tts_tier)
        self.tts_tier_badge.setText(f"{caps.label_zh} · {cfg.audio.tts_language}")

    def show_home(self) -> None:
        if self.stack.currentWidget() is self.running_view:
            self.stop_preset()
        self.stack.setCurrentWidget(self.gallery)
        self.refresh_presets()

    def open_wizard(self) -> None:
        self.wizard.reset_wizard()
        self.stack.setCurrentWidget(self.wizard)

    def _format_inline_hints(self, orch: LiveSessionOrchestrator) -> str:
        hints: list[str] = []
        if not orch.is_llm_configured():
            hints.append("尚未配置大模型 API Key，请前往「连接与设置」填写后再开始对话。")
        stt_status = orch.get_stt_status()
        asr_ready = bool(stt_status.get("asr_ready", stt_status.get("ready", False)))
        if not asr_ready:
            hints.append("语音识别模型尚未下载，当前可直接使用文字互动。")
        elif not stt_status.get("vad_ready", True):
            hints.append("听音识别已就绪（当前使用基础人声检测，下载完整语音包后识别更准）。")
        return " ".join(hints)

    def _on_orchestrator_turn_result(self, event: object, result: object) -> None:
        from openvts_live.models.events import Platform
        from openvts_live.tts.rich_text import strip_rich_text

        orch = self._orchestrator
        finish_reason = str(getattr(result, "finish_reason", "") or "")
        rounds_used = int(getattr(result, "rounds_used", 0) or 0)
        usage = getattr(result, "usage", None) or {}
        total_tokens = int(usage.get("total_tokens", 0) or 0) if isinstance(usage, dict) else 0
        if rounds_used > 0 or total_tokens > 0:
            self.running_view.record_llm_usage(rounds_used, total_tokens)

        if orch is not None and finish_reason not in ("error", "cancelled"):
            current_hint = self.running_view.hint_label.text().strip()
            if current_hint.startswith("大模型调用失败"):
                self.running_view.set_status_hint(self._format_inline_hints(orch))

        reply_text = str(getattr(result, "text", "") or "").strip()
        display_reply = strip_rich_text(reply_text).strip() if reply_text else ""
        error_text = str(getattr(result, "error", "") or "").strip()
        platform = getattr(event, "platform", None)
        user_text = "" if platform == Platform.TEST else str(getattr(event, "content", "") or "")
        if finish_reason == "error" and error_text:
            self.running_view.show_turn_result(user_text, f"（大模型调用失败：{error_text}）")
        elif display_reply or user_text:
            self.running_view.show_turn_result(user_text, display_reply)
        self.running_view.refresh_status()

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
                "尚未配置大模型 API Key，请先打开「连接与设置」完成配置。"
            )
            return

        async def _send() -> None:
            try:
                await orch.handle_user_text(text)
            except Exception as exc:
                logger.warning("Failed to handle user message: %s", exc)
                if self._orchestrator is not orch:
                    return
                self.running_view.set_status_hint(f"回复失败：{exc}")

        if not self._schedule_task(_send):
            if self._orchestrator is not orch:
                return
            self.running_view.set_status_hint("当前尚未启动事件循环，暂无法发送在线对话。")

    def _on_toggle_mic(self, enabled: bool) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_mic_active(False)
            return

        async def _toggle() -> None:
            if enabled:
                started = await orch.start_microphone()
                if self._orchestrator is not orch:
                    return
                self.running_view.set_mic_active(started)
            else:
                await orch.stop_microphone()
                if self._orchestrator is not orch:
                    return
                self.running_view.set_mic_active(False)

        if not self._schedule_task(_toggle):
            self.running_view.set_mic_active(False)
            self.running_view.set_status_hint("语音功能需在桌面运行模式中启用。")

    def _on_toggle_danmaku(self, enabled: bool) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_danmaku_status(False, "未启动")
            return

        async def _toggle() -> None:
            if enabled:
                try:
                    status = await orch.start_danmaku()
                except Exception as exc:
                    from openvts_live.llm.sniffer import redact_secret

                    safe_err = redact_secret(str(exc))
                    logger.warning("Failed to start danmaku: %s", safe_err)
                    if self._orchestrator is not orch:
                        return
                    self.running_view.set_danmaku_status(False, "连接失败")
                    self.running_view.set_status_hint(f"弹幕连接失败：{safe_err}")
                    return
                if self._orchestrator is not orch:
                    return
                if not status.get("active", False):
                    self.running_view.set_danmaku_status(False, "连接失败")
                    errors = status.get("errors") or {}
                    if errors:
                        summary = "；".join(f"{k}: {v}" for k, v in errors.items())
                        self.running_view.set_status_hint(f"弹幕连接失败：{summary}")
                    else:
                        self.running_view.set_status_hint("弹幕连接失败，请检查配置后重试。")
                    return
                adapters = status.get("adapters") or []
                active_names = [
                    str(item.get("platform", ""))
                    for item in adapters
                    if item.get("is_running")
                ]
                detail = " / ".join(active_names) if active_names else "调度就绪"
                self.running_view.set_danmaku_status(True, detail)
            else:
                await orch.stop_danmaku()
                if self._orchestrator is not orch:
                    return
                self.running_view.set_danmaku_status(False, "已断开")

        if not self._schedule_task(_toggle):
            self.running_view.set_danmaku_status(False, "未启动")
            self.running_view.set_status_hint("弹幕接入需在桌面运行模式中启用。")

    def _on_consolidate_requested(self, preset_id: str) -> None:
        orch = self._orchestrator
        if orch is None:
            self.running_view.set_status_hint("当前为离线预览模式，尚未启动记忆整理服务。")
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
                self.running_view.set_status_hint(self._format_inline_hints(orch))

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
        self.running_view.set_status_hint(self._format_inline_hints(orch))  # type: ignore[arg-type]

    def refresh_voice_pack_state(self, *, reload_models: bool = True) -> None:
        """Refresh the voice pack banner and hot-reload models off the GUI thread."""
        self.running_view.refresh_status()
        orch = self._orchestrator
        if not reload_models or orch is None:
            return
        reload_fn = getattr(orch, "reload_voice_models", None)
        if not callable(reload_fn):
            self.running_view.set_status_hint(self._format_inline_hints(orch))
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

        def _guard_tool_event(tool_event: object) -> None:
            if self._orchestrator is not orch:
                return
            self._on_orchestrator_tool_event(tool_event)

        def _guard_status_change(text: str) -> None:
            if self._orchestrator is not orch:
                return
            self.running_view.set_status_hint(text)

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
        self.running_view.set_status_hint(self._format_inline_hints(orch))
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
        del preset
        self.show_home()
        self.library_changed.emit()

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
                "还没有创建人设。点击下方「创建新人设」卡片，选择全新建立或导入 .role.yaml。"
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
                content="内置人设为只读，无法删除。",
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

    def __init__(self, repo: AssetRepository, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("voice_library_page")
        self.repo = repo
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
        self.voice_picker = VoicePickerWidget(self.repo, self)
        self.voice_picker.setVisible(False)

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
        dialog = VoiceWizardDialog(self.repo, self)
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
        dialog = VoiceEditDialog(self.repo, pack, self)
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
                content="内置声线为只读，无法删除。",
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
                content="内置记忆库为只读，无法删除。",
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
    ) -> None:
        super().__init__()
        self.repo = repo or AssetRepository()
        self.vts_controller = vts_controller
        self.subtitle_broadcaster = subtitle_broadcaster
        self.memory_service = memory_service
        initial_cfg = self.repo.load_config()
        self._tts_models_dir = str(initial_cfg.audio.tts_runtime_dir)
        self._tts_engine_signature = self._build_tts_engine_signature(initial_cfg.audio)
        self._owns_tts = tts_service is None
        if tts_service is not None:
            self.tts_service = tts_service
        else:
            from openvts_live.tts.factory import create_tts_engine
            from openvts_live.tts.playback import AudioPlayer
            from openvts_live.tts.service import TTSService as _TTSService

            cfg = self.repo.load_config()
            headless_audio = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            engine = create_tts_engine(cfg.audio)
            player = AudioPlayer(
                device=cfg.audio.output_device or None,
                headless=headless_audio,
            )
            self.tts_service = _TTSService(
                synthesizer=engine,
                player=player,
                subtitle_broadcaster=self.subtitle_broadcaster,
                tts_tier=cfg.audio.tts_tier,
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
        )
        self.persona_page = PersonaLibraryPage(self.repo, self)
        self.persona_page.persona_updated.connect(self._on_persona_updated)
        self.voice_page = VoiceLibraryPage(self.repo, self)
        self.voice_page.voice_pack_updated.connect(self._on_voice_pack_updated)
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
            str(getattr(audio_cfg, "tts_language", "ZH") or "ZH"),
            round(float(getattr(audio_cfg, "tts_speed_multiplier", 1.0)), 3),
            str(getattr(audio_cfg, "tts_runtime_dir", "") or ""),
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

    def open_settings_dialog(self, *, exec_dialog: bool = True) -> SettingsDialog:
        initial_cfg = self.repo.load_config()
        if self.vts_controller is not None:
            initial_cfg.vts.tracking_profile = self.vts_controller.tracking_profile
        dialog = SettingsDialog(
            self.repo,
            self,
            initial_config=initial_cfg,
            vts_controller=self.vts_controller,
        )
        dialog.config_saved.connect(self._on_settings_saved)
        dialog.voice_pack_changed.connect(self._on_settings_voice_pack_changed)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def _reload_tts_engine(self) -> None:
        synthesizer = getattr(self.tts_service, "_synthesizer", None)
        reload_fn = getattr(synthesizer, "reload", None)
        if callable(reload_fn):
            with contextlib.suppress(Exception):
                reload_fn()

    def _rebuild_tts_engine_for_config(self, audio_cfg: object) -> None:
        if self.tts_service is None:
            return
        import threading

        from openvts_live.tts.factory import create_tts_engine

        new_engine = create_tts_engine(audio_cfg)  # type: ignore[arg-type]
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
        if audio_cfg is not None and self.tts_service is not None:
            dev = getattr(audio_cfg, "output_device", "") or None
            player = getattr(self.tts_service, "_player", None)
            if player is not None and hasattr(player, "set_device"):
                player.set_device(dev)
            if tts_engine_changed:
                self._rebuild_tts_engine_for_config(audio_cfg)
            set_tier_fn = getattr(self.tts_service, "set_tts_tier", None)
            if callable(set_tier_fn):
                set_tier_fn(getattr(audio_cfg, "tts_tier", "low"))
        self.home_page.on_config_updated(cfg)
        if hasattr(self.home_page, "_refresh_tts_tier_badge"):
            self.home_page._refresh_tts_tier_badge()
        self.home_page.running_view.refresh_status()
        orchestrator = getattr(self.home_page, "_orchestrator", None)
        orchestrator_active = orchestrator is not None
        if orchestrator_active and audio_cfg is not None:
            refresh_caps = getattr(orchestrator, "refresh_tts_capabilities", None)
            if callable(refresh_caps):
                refresh_caps(getattr(audio_cfg, "tts_tier", "low"))
        if tts_dir_changed and not tts_engine_changed and not orchestrator_active:
            self._reload_tts_engine()
        self.home_page.refresh_voice_pack_state(reload_models=tts_dir_changed)

    def _on_settings_voice_pack_changed(self, ok: bool) -> None:
        if not ok:
            return
        if getattr(self.home_page, "_orchestrator", None) is None:
            self._reload_tts_engine()
        self.home_page.refresh_voice_pack_state()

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
        for t in list(getattr(self, "_engine_close_threads", ())):
            with contextlib.suppress(Exception):
                t.join(timeout=1.0)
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
    import qasync

    from openvts_live.tts.factory import create_tts_engine
    from openvts_live.tts.playback import AudioPlayer
    from openvts_live.tts.service import TTSService
    from openvts_live.tts.subtitles import SubtitleBroadcaster
    from openvts_live.vts.client import VTSClient
    from openvts_live.vts.mixer import VTSController

    resolved_dir = data_dir if data_dir is not None else base_dir
    _set_windows_app_user_model_id()
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    icon_path = resolve_app_icon_path()
    app_icon: QIcon | None = None
    if icon_path is not None:
        candidate_icon = QIcon(str(icon_path))
        if not candidate_icon.isNull():
            app_icon = candidate_icon
            app.setWindowIcon(app_icon)
    setTheme(Theme.LIGHT)
    setThemeColor("#0067c0")

    repo = AssetRepository(base_dir=resolved_dir)
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    if vts_profile in ("ios", "vbridger"):
        cfg.vts.tracking_profile = vts_profile  # type: ignore[assignment]
    vts_client = VTSClient(config=cfg.vts) if connect_vts else None
    vts_controller = VTSController(
        client=None,
        config=cfg.vts,
        fps=60.0,
        tracking_profile=cfg.vts.tracking_profile,
        vbridger_auto_create_missing=cfg.vts.vbridger_auto_create_missing,
    )

    headless_audio = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
    tts_engine = create_tts_engine(cfg.audio)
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
        tts_tier=cfg.audio.tts_tier,
    )
    tts_service.set_lipsync_callback(vts_controller.set_lipsync_level_sync)

    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    window = OpenVTSMainWindow(
        repo=repo,
        vts_controller=vts_controller,
        tts_service=tts_service,
        subtitle_broadcaster=subtitle_broadcaster,
    )
    if app_icon is not None:
        window.setWindowIcon(app_icon)
    vts_controller.set_on_connection_change(
        lambda connected: window.home_page.running_view.set_vts_connected(connected)
    )

    def _on_vts_inject_error(err: str | None) -> None:
        rv = window.home_page.running_view
        if err:
            rv.set_status_hint(f"VTS 参数发送失败：{err}")
        elif rv.hint_label.text().strip().startswith("VTS 参数发送失败"):
            orch = window.home_page._orchestrator
            rv.set_status_hint(
                window.home_page._format_inline_hints(orch) if orch is not None else ""
            )

    vts_controller.set_on_inject_error(_on_vts_inject_error)
    window.show()
    QTimer.singleShot(0, signal_ready_event)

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
        if vts_client is None:
            window.home_page.running_view.set_vts_connected(False)
            return
        vts_controller.client = vts_client
        try:
            await vts_client.connect(
                auto_authenticate=True,
                open_timeout=2.0,
                auth_timeout=30.0,
            )
            window.home_page.running_view.set_vts_connected(vts_controller.is_vts_ready)
        except Exception as exc:
            logger.warning("VTube Studio unavailable (%s); running in local-preview mode.", exc)
            with contextlib.suppress(Exception):
                await vts_client.close()
            window.home_page.running_view.set_vts_connected(False)

    async def _shutdown_vts() -> None:
        with contextlib.suppress(Exception):
            window.home_page.stop_preset()
        pending_bg = (
            set(window.home_page._bg_tasks)
            | set(window.home_page._teardown_tasks)
            | set(window.home_page.running_view._background_tasks)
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
        if vts_client is not None:
            with contextlib.suppress(Exception):
                await vts_client.close()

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
