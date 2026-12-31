"""Main Windows 11 Fluent desktop window and application entrypoint."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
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
    PrimaryPushButton,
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
from openvts_live.models.config import LATEST_2026_PROVIDER_PRESETS, AppConfig
from openvts_live.models.mbti import mbti_code_label
from openvts_live.storage.builtins import ensure_builtin_assets
from openvts_live.storage.download_sources import PROBING_STAGE_TITLE_ZH, STAGE_PROBING
from openvts_live.storage.repository import (
    AssetRepository,
    BuiltinAssetError,
    _unique_copy_name,
)
from openvts_live.ui.theme import APP_BRAND_NAME
from openvts_live.ui.voice_copy import voice_gate_user_hint
from openvts_live.ui.voice_readiness import get_ui_voice_model_readiness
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
    get_llm_probe_info,
    is_llm_fields_configured,
    is_preflight_dismissed,
    populate_tts_tier_combo,
    record_llm_probe_result,
    tts_tier_runtime_ready,
)
from openvts_live.ui.widgets.running_view import RunningViewWidget, format_tts_tier_badge
from openvts_live.ui.widgets.settings_dialog import (
    SettingsDialog,
    drain_active_settings_workers,
)
from openvts_live.ui.widgets.voice_install_dialog import prompt_and_install_voice_engine
from openvts_live.ui.widgets.voice_pack_panel import (
    _ACTIVE_MODEL_WORKERS,
    FRIENDLY_FAILURE_TEXT,
    _ModelDownloadWorker,
    drain_active_model_workers,
)
from openvts_live.ui.widgets.voice_picker import (
    VoicePickerWidget,
    invalidate_cached_preview_engine,
)
from openvts_live.ui.widgets.wizard import PresetWizardWidget

if TYPE_CHECKING:
    from openvts_live.memory.service import MemoryService
    from openvts_live.runtime.orchestrator import LiveSessionOrchestrator
    from openvts_live.tts.service import TTSService
    from openvts_live.tts.subtitles import SubtitleBroadcaster
    from openvts_live.vts.mixer import VTSController

logger = get_logger("ui.window")

_ACTIVE_VOICE_RELOAD_WORKERS: set[_VoiceReloadWorker] = set()
_FRIENDLY_TOOL_ACTION_NAMES: dict[str, str] = {
    "vts_get_state": "查看形象状态",
    "vts_set_emotion": "切换表情",
    "vts_perform_action": "做出动作",
    "vts_set_parameters": "调整形象",
    "vts_list_parameters": "查看形象参数",
    "vts_trigger_hotkey": "触发形象动作",
    "vts_activate_expression": "切换表情",
    "vts_move_model": "移动形象位置",
    "tts_speak": "说话",
    "tts_stop": "停止说话",
    "tts_get_status": "查看声音状态",
    "memory_get_pending_short_term": "查看近期记忆",
    "memory_commit_long_term": "保存长期记忆",
    "memory_search": "回忆往事",
    "memory_search_short_term": "回忆刚才的内容",
    "memory_get_viewer_context": "查看观众资料",
}


def _format_tool_action_label(tool_name: str, ok: bool) -> str:
    friendly = _FRIENDLY_TOOL_ACTION_NAMES.get(tool_name.strip(), "做了一个动作")
    if ok:
        return friendly
    return f"动作未完成：{friendly}" if friendly != "做了一个动作" else "动作未完成"


class _SafeDeleteReferenceDialog(QDialog):
    """Unified safe-delete resolution dialog for referenced personas / vaults / voices."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        kind_label: str,
        target_name: str,
        refs: list[CharacterPreset],
        replacements: list[tuple[str, str]],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"删除{kind_label}")
        self.setMinimumWidth(460)
        self.selected_action: Literal["cancel", "replace_and_delete", "open_preset"] = "cancel"
        self.selected_replacement_id: str | None = None
        self.selected_preset_id: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        names = "、".join(preset.name for preset in refs)
        desc = QLabel(
            f"{kind_label}「{target_name}」正被 {len(refs)} 个预设使用（{names}）。\n"
            "你可以把这些预设改用另一个，或先打开对应预设调整。",
            self,
        )
        desc.setWordWrap(True)
        root.addWidget(desc)

        replace_row = QHBoxLayout()
        replace_row.setSpacing(8)
        replace_label = QLabel("把这些预设改用：", self)
        replace_row.addWidget(replace_label)
        self.replacement_combo = QComboBox(self)
        for asset_id, label in replacements:
            self.replacement_combo.addItem(label, asset_id)
        replace_row.addWidget(self.replacement_combo, 1)
        root.addLayout(replace_row)

        self.hint_label = QLabel("", self)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #b45309; font-size: 12px;")
        if not replacements:
            self.replacement_combo.setEnabled(False)
            self.hint_label.setText(
                f"暂时没有其他可用的{kind_label}可以替换。请先打开上面的预设调整，或新建一个{kind_label}后再删除。"
            )
            self.hint_label.setVisible(True)
        else:
            self.hint_label.setVisible(False)
        root.addWidget(self.hint_label)

        self.open_preset_buttons: list[PushButton] = []
        if refs:
            jump_title = QLabel("或直接打开引用它的预设：", self)
            jump_title.setStyleSheet("color: #4b5563; font-size: 12px;")
            root.addWidget(jump_title)
            for preset in refs:
                btn = PushButton(f"打开预设「{preset.name}」", self)
                btn.clicked.connect(
                    lambda _=False, pid=preset.id: self._on_open_preset(pid)
                )
                self.open_preset_buttons.append(btn)
                root.addWidget(btn)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)

        self.replace_and_delete_btn = PrimaryPushButton("替换并删除", self)
        self.replace_and_delete_btn.setEnabled(bool(replacements))
        self.replace_and_delete_btn.clicked.connect(self._on_replace_and_delete)
        footer.addWidget(self.replace_and_delete_btn)
        root.addLayout(footer)

    def _on_replace_and_delete(self) -> None:
        replacement_id = str(self.replacement_combo.currentData() or "").strip()
        if not replacement_id:
            return
        self.selected_action = "replace_and_delete"
        self.selected_replacement_id = replacement_id
        self.accept()

    def _on_open_preset(self, preset_id: str) -> None:
        self.selected_action = "open_preset"
        self.selected_preset_id = preset_id
        self.reject()


class _SttInstallProgressDialog(QDialog):
    """Compact progress modal installing STT components directly without leaving the view."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        tts_dir: str,
        stt_dir: str,
        probe_tts: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("下载听音识别组件")
        self.setFixedWidth(440)
        self._tts_dir = str(tts_dir or "")
        self._stt_dir = str(stt_dir or "")
        self._probe_tts = bool(probe_tts)
        self._worker: _ModelDownloadWorker | None = None
        self._cancelling = False
        self._pending_report: dict[str, Any] | None = None
        self.succeeded = False
        self.cancelled = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        self.status_label = QLabel("正在准备下载听音识别组件…", self)
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = PushButton("取消下载", self)
        self.cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.cancel_btn)
        root.addLayout(btn_row)

    def is_worker_running(self) -> bool:
        worker = self._worker
        if worker is None:
            return False
        try:
            return bool(worker.isRunning())
        except RuntimeError:
            return False

    def start_download(self) -> None:
        if self._worker is not None:
            return
        self._cancelling = False
        self._pending_report = None
        worker = _ModelDownloadWorker(
            tts_dir=self._tts_dir,
            stt_dir=self._stt_dir,
            cancel_event=threading.Event(),
            only="stt",
            probe_tts=self._probe_tts,
            parent=None,
        )
        _ACTIVE_MODEL_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_MODEL_WORKERS.discard(w))
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_progress)
        detail_signal = getattr(worker, "progress_detail", None)
        if detail_signal is not None:
            detail_signal.connect(self._on_progress_detail)
        worker.completed.connect(self._on_completed)
        self._worker = worker
        worker.start()

    def _on_progress(
        self,
        bundle_id: str,
        label_zh: str,
        done: int,
        total: int,
        stage: str,
    ) -> None:
        del bundle_id
        if self._cancelling:
            return
        if stage == "downloading":
            self.progress_bar.setRange(0, 100)
            if total > 0:
                pct = int(min(100, max(0, done * 100 // total)))
                self.progress_bar.setValue(pct)
                self.status_label.setText(
                    f"正在下载{label_zh}… {pct}% "
                    f"({done / 1048576:.0f} / {total / 1048576:.0f} MB)"
                )
            else:
                self.status_label.setText(f"正在下载{label_zh}…")
        elif stage == STAGE_PROBING:
            self.progress_bar.setRange(0, 0)
            if total > 0 and done > 0:
                self.status_label.setText(f"{PROBING_STAGE_TITLE_ZH}（{done}/{total}）")
            else:
                self.status_label.setText(PROBING_STAGE_TITLE_ZH)
        elif stage == "extracting":
            self.status_label.setText(f"正在解压{label_zh}…")
        elif stage == "verifying":
            self.status_label.setText(f"正在检查{label_zh}…")
        elif stage == "installing":
            self.status_label.setText(f"正在启用{label_zh}…")
        elif stage == "done":
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.status_label.setText(f"{label_zh}已就绪")

    def _on_progress_detail(self, detail: object) -> None:
        if self._cancelling or not isinstance(detail, dict):
            return
        if str(detail.get("stage") or "") != STAGE_PROBING:
            return
        message = str(detail.get("message_zh") or "").strip()
        if not message:
            return
        self.progress_bar.setRange(0, 0)
        self.status_label.setText(message)

    def _finalize_report(self, data: dict[str, Any]) -> None:
        self._worker = None
        self._cancelling = False
        self._pending_report = None
        if data.get("success"):
            self.succeeded = True
            super().accept()
            return
        self.cancelled = bool(data.get("cancelled"))
        self.status_label.setText("已取消下载。" if self.cancelled else FRIENDLY_FAILURE_TEXT)
        super().reject()

    def _on_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        if self.is_worker_running():
            # Wait for QThread.finished before closing/deleting the dialog.
            self._pending_report = data
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("正在收尾，请稍候…")
            return
        self._finalize_report(data)

    def _on_worker_finished(self) -> None:
        pending = self._pending_report
        if pending is not None:
            self._finalize_report(pending)
            return
        was_cancelling = self._cancelling
        self._worker = None
        self._cancelling = False
        if was_cancelling:
            self.cancelled = True
            self.status_label.setText("已取消下载。")
            super().reject()

    def _on_cancel(self) -> None:
        worker = self._worker
        if worker is None:
            super().reject()
            return
        self._cancelling = True
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("正在取消下载，请稍候…")
        with contextlib.suppress(RuntimeError):
            worker.request_cancel()

    def reject(self) -> None:
        if self.is_worker_running():
            self._on_cancel()
            return
        super().reject()

    def exec(self) -> int:  # noqa: A003
        self.start_download()
        return super().exec()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.is_worker_running():
            self._on_cancel()
            event.ignore()
            return
        super().closeEvent(event)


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


def apply_llm_draft_to_config(
    cfg: AppConfig,
    llm_draft: tuple[str, str] | None,
) -> bool:
    """Apply unsaved preflight provider/key selections to an in-memory config copy.

    Returns True when cfg was modified. Never writes to disk; the user still has
    to confirm Save/Apply inside SettingsDialog for the draft to persist.
    """
    if not llm_draft:
        return False
    provider_id = str(llm_draft[0] or "").strip().lower()
    draft_key = str(llm_draft[1] or "").strip()
    preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
    if preset is None:
        return False
    current_provider = str(cfg.llm.provider_id or "").strip().lower()
    if preset.id != current_provider:
        cfg.llm.provider_id = preset.id
        cfg.llm.protocol = preset.protocol
        cfg.llm.base_url = preset.base_url
        if preset.models:
            default_model = preset.models[0]
            cfg.llm.chat.model = default_model
            cfg.llm.role_and_ingest.model = default_model
            cfg.llm.consolidation.model = default_model
        # Never leak the previous provider's saved key into a different provider.
        cfg.llm.api_key = draft_key
        return True
    if draft_key:
        cfg.llm.api_key = draft_key
        return True
    return False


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
    populate_tts_tier_combo(
        combo,
        allowed_tiers=allowed_tiers,
        tier_restrictions=restrictions,
        current_tier=current_tier,
    )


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
    _tts_warning_signal = Signal(str)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: VTSController | None = None,
        tts_service: TTSService | None = None,
        memory_service: MemoryService | None = None,
        hardware_report: Any | None = None,
        synthesizer_provider: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("presets_page")
        self.repo = repo
        self._vts_controller = vts_controller
        self._tts_service = tts_service
        self._external_memory_service = memory_service
        self._memory_service: MemoryService | None = memory_service
        self._hardware_report = hardware_report
        self._synthesizer_provider = synthesizer_provider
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
        self._tts_warning_signal.connect(self._on_tts_warning_message)
        self._build_ui()
        self.refresh_presets()

    def _on_tts_warning_message(self, message: str) -> None:
        cleaned = str(message or "").strip()
        if not cleaned:
            return
        self.running_view.set_status_hint(f"⚠ {cleaned}")
        InfoBar.warning(
            title="语音提示",
            content=cleaned,
            duration=5000,
            position=InfoBarPosition.TOP,
            parent=self,
        )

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

        # 1: 5-step Wizard (skip landing choice; import lives in header)
        self.wizard = PresetWizardWidget(self.repo, self, skip_choice=True)
        if self._synthesizer_provider is not None:
            self.wizard.voice_picker.set_synthesizer_provider(self._synthesizer_provider)
        self.wizard.preset_saved.connect(self._on_wizard_saved)
        self.wizard.preset_saved_and_go_live.connect(self.open_running)
        self.wizard.cancelled.connect(self.show_home)
        self.stack.addWidget(self.wizard)

        # 2: Running view
        self.running_view = RunningViewWidget(
            self.repo,
            self,
            vts_controller=self._vts_controller,
            tts_service=self._tts_service,
            hardware_report=self._hardware_report,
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
                show_copy=True,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self._on_primary_preset)
            card.edit_requested.connect(self.open_preset_edit_dialog)
            card.clicked.connect(self.open_preset_edit_dialog)
            card.copy_requested.connect(self._on_copy_preset_requested)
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
        dialog.persona_saved.connect(self._on_inline_persona_changed)
        dialog.persona_created.connect(self._on_inline_persona_changed)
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

    def _on_inline_persona_changed(self, persona: object) -> None:
        del persona
        self.refresh_presets()
        self.library_changed.emit()

    def _on_copy_preset_requested(self, preset_id: str) -> CharacterPreset | None:
        original = self.repo.get_preset(preset_id)
        if original is None:
            return None
        existing = [p.name for p in self.repo.list_presets()]
        new_name = _unique_copy_name(original.name, existing)
        try:
            copied = self.repo.copy_preset(
                preset_id,
                new_name,
                copy_persona=False,
                copy_voice=False,
                copy_vault=False,
            )
        except Exception as exc:
            InfoBar.error(
                title="复制失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        self.refresh_presets()
        self.library_changed.emit()
        self.open_preset_edit_dialog(copied.id)
        return copied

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
        if self._tts_service is not None and hasattr(self._tts_service, "set_warning_callback"):
            self._tts_service.set_warning_callback(None)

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

    def open_wizard(self, *, persona_id: str | None = None) -> None:
        self.wizard.reset_wizard()
        if persona_id:
            self.wizard._selected_persona_id = str(persona_id)
            self.wizard._refresh_personas()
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
                checked_at: str | None = None
                if orch is not None:
                    self._persist_live_llm_probe(orch, ok=False, message=err_msg)
                    with contextlib.suppress(Exception):
                        _, _, checked_at = get_llm_probe_info(
                            self.repo, self.repo.load_config()
                        )
                self.running_view.set_llm_status("failed", err_msg, checked_at=checked_at)
        elif timed_out:
            # A timed-out turn never answered: report a failure and never persist ok.
            if not llm_configured:
                self.running_view.set_llm_status("unconfigured")
            else:
                checked_at = None
                if orch is not None:
                    self._persist_live_llm_probe(orch, ok=False, message="等待回复超时")
                    with contextlib.suppress(Exception):
                        _, _, checked_at = get_llm_probe_info(
                            self.repo, self.repo.load_config()
                        )
                self.running_view.set_llm_status("failed", "等待回复超时", checked_at=checked_at)
        elif (
            orch is not None
            and llm_configured
            and finish_reason in _LLM_OK_FINISH_REASONS
        ):
            self._persist_live_llm_probe(orch, ok=True)
            checked_at = None
            with contextlib.suppress(Exception):
                _, _, checked_at = get_llm_probe_info(self.repo, self.repo.load_config())
            self.running_view.set_llm_status("ok", checked_at=checked_at)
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
        checked_at: str | None = None
        with contextlib.suppress(Exception):
            _, _, checked_at = get_llm_probe_info(self.repo, self.repo.load_config())
        if ok:
            self.running_view.set_llm_status("ok", checked_at=checked_at)
        else:
            self.running_view.set_llm_status(
                "failed",
                message or "连接测试未通过",
                checked_at=checked_at,
            )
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
        self.running_view.show_tool_event(_format_tool_action_label(name, ok))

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
        # Detach without blocking the GUI thread; stale completions are ignored below.
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                worker.setParent(None)
                _ACTIVE_VOICE_RELOAD_WORKERS.add(worker)

    def _on_voice_reload_completed(self, orch: object, report: object) -> None:
        del report
        worker = self.sender()
        if worker is not None and self._reload_worker is worker:
            self._reload_worker = None
        if worker is not None and self._reload_worker is not None:
            return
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
            if hasattr(self._tts_service, "set_warning_callback"):
                self._tts_service.set_warning_callback(
                    lambda msg: self._tts_warning_signal.emit(str(msg))
                )

        self.running_view.load_preset(active_preset)
        if hasattr(self.running_view, "set_speech_style"):
            raw_style = str(getattr(active_cfg.audio, "speech_style", "") or "").strip()
            try:
                self.running_view.set_speech_style(raw_style)
            except ValueError:
                self.running_view.set_speech_style("normal")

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
        with contextlib.suppress(Exception):
            llm_state, llm_reason, llm_checked_at = get_llm_probe_info(self.repo, active_cfg)
            self.running_view.set_llm_status(
                llm_state,
                llm_reason,
                checked_at=llm_checked_at,
            )
        self._apply_inline_hints(orch)
        self.stack.setCurrentWidget(self.running_view)
        self._start_model_poll(orch)

    def _start_model_poll(self, orch: LiveSessionOrchestrator) -> None:
        self._stop_model_poll()
        if self._vts_controller is None:
            return
        timer = QTimer(self)
        timer.setInterval(3000)
        self_ref = weakref.ref(self)

        def _tick() -> None:
            owner = self_ref()
            if owner is None:
                return
            if owner._orchestrator is not orch:
                owner._stop_model_poll()
                return
            current_task = getattr(owner, "_model_poll_task", None)
            if current_task is not None and not current_task.done():
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = loop.create_task(orch._read_avatar_snapshot(warn=False))
            owner._model_poll_task = task

            def _clear_task(done_task: asyncio.Task[object]) -> None:
                target = self_ref()
                if target is not None and getattr(target, "_model_poll_task", None) is done_task:
                    target._model_poll_task = None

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
            with contextlib.suppress(RuntimeError, TypeError):
                timer.timeout.disconnect()
            with contextlib.suppress(RuntimeError):
                timer.setParent(None)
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
    create_preset_with_persona_requested = Signal(object)
    open_preset_requested = Signal(str)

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
                show_copy=True,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_edit_dialog)
            card.clicked.connect(self.open_edit_dialog)
            card.edit_requested.connect(self.open_edit_dialog)
            card.copy_requested.connect(self._on_copy_persona_requested)
            card.delete_requested.connect(self._request_delete_persona)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)
        if self._selected_id and not any(p.id == self._selected_id for p in personas):
            self._selected_id = None

    def open_create_wizard(self, *, exec_dialog: bool = True) -> PersonaWizardDialog:
        dialog = PersonaWizardDialog(self.repo, self, skip_choice=True)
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
        bar = InfoBar.success(
            title="已创建",
            content=f"人设「{persona.name}」已创建。",
            duration=8000,
            position=InfoBarPosition.TOP,
            parent=self,
        )
        add_widget = getattr(bar, "addWidget", None)
        if callable(add_widget):
            create_preset_btn = PushButton("用它创建预设", bar)
            create_preset_btn.clicked.connect(
                lambda _=False, p=persona: self._create_preset_from_toast(p, bar)
            )
            add_widget(create_preset_btn)
            self._last_created_persona_btn = create_preset_btn

    def _create_preset_from_toast(self, persona: RolePersona, bar: object) -> None:
        if _is_qt_alive(bar):
            with contextlib.suppress(RuntimeError):
                bar.close()  # type: ignore[attr-defined]
        self.create_preset_with_persona_requested.emit(persona)

    def _on_copy_persona_requested(self, persona_id: str) -> RolePersona | None:
        original = self.repo.get_persona(persona_id)
        if original is None:
            return None
        existing = [p.name for p in self.repo.list_personas()]
        new_name = _unique_copy_name(original.name, existing)
        try:
            copied = self.repo.copy_persona(persona_id, new_name)
        except Exception as exc:
            InfoBar.error(
                title="复制失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        self._selected_id = copied.id
        self.refresh()
        self.library_changed.emit()
        self.open_edit_dialog(copied.id)
        return copied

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
            replacements = [
                (p.id, p.name) for p in self.repo.list_personas() if p.id != persona_id
            ]
            dlg = _SafeDeleteReferenceDialog(
                self,
                kind_label="人设",
                target_name=persona.name,
                refs=refs,
                replacements=replacements,
            )
            accepted = dlg.exec() == QDialog.DialogCode.Accepted
            if dlg.selected_action == "open_preset" and dlg.selected_preset_id:
                self.open_preset_requested.emit(dlg.selected_preset_id)
                dlg.deleteLater()
                return False
            replacement_id = dlg.selected_replacement_id
            dlg.deleteLater()
            if not accepted or not replacement_id:
                return False
            for preset in refs:
                updated = preset.model_copy(update={"persona_id": replacement_id})
                self.repo.save_preset(updated)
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
                show_copy=True,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_edit_dialog)
            card.clicked.connect(self.open_edit_dialog)
            card.edit_requested.connect(self.open_edit_dialog)
            card.copy_requested.connect(self._on_copy_voice_requested)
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
            skip_choice=True,
        )
        dialog.voice_created.connect(self._on_voice_created)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def _on_copy_voice_requested(self, voice_id: str) -> VoicePack | None:
        original = self.repo.get_voice_pack(voice_id)
        if original is None:
            return None
        existing = [p.name for p in self.repo.list_voice_pack_summaries()]
        new_name = _unique_copy_name(original.name, existing)
        try:
            copied = self.repo.copy_voice_pack(voice_id, new_name)
        except Exception as exc:
            InfoBar.error(
                title="复制失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        self._selected_voice_id = copied.id
        self.refresh()
        self.library_changed.emit()
        self.open_edit_dialog(copied.id)
        return copied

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
    open_preset_requested = Signal(str)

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
            subtitle="管理共享的长期记忆库。每个记忆库独立保存，可同时给多个主播预设使用。",
            empty_hint="还没有长期记忆库。点击下方「创建新记忆库」卡片，创建独立的记忆库文件。",
            parent=self,
        )
        self.gallery.setStyleSheet("CardGalleryWidget { background-color: #f8fafc; }")

        self.search_input = QLineEdit(self.gallery)
        self.search_input.setPlaceholderText("搜索记忆库名称、说明或使用中的预设...")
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
                f"{len(mounted)} 个角色在用" if mounted else "未使用",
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
                subtitle=vault.description or "独立长期记忆库，可同时给多个预设使用。",
                badges=badges,
                status_badge=status_badge,
                primary_text="管理",
                show_edit=False,
                show_delete=not vault.is_builtin,
                show_copy=True,
                parent=self.gallery.grid_container,
            )
            card.primary_requested.connect(self.open_inspector_dialog)
            card.clicked.connect(self.open_inspector_dialog)
            card.edit_requested.connect(self.open_inspector_dialog)
            card.copy_requested.connect(self._on_copy_vault_requested)
            card.delete_requested.connect(self._request_delete_vault)
            cards.append(card)
        self.gallery.set_items(cards, add_card=self.add_card)

    def open_create_wizard(self, *, exec_dialog: bool = True) -> VaultWizardDialog:
        dialog = VaultWizardDialog(self.repo, self, skip_choice=True)
        dialog.vault_created.connect(self._on_vault_created)
        if exec_dialog:
            dialog.exec()
            dialog.deleteLater()
        return dialog

    def _on_copy_vault_requested(self, vault_id: str) -> LongTermVaultMeta | None:
        original = self.repo.get_long_term_vault(vault_id)
        if original is None:
            return None
        existing = [v.id for v in self.repo.list_long_term_vaults()]
        new_name = _unique_copy_name(original.id, existing)
        try:
            copied = self.repo.copy_long_term_vault(vault_id, new_name)
        except Exception as exc:
            InfoBar.error(
                title="复制失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        self.refresh()
        self.library_changed.emit()
        self.open_inspector_dialog(copied.id)
        return copied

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
            replacements = [
                (v.id, v.filename)
                for v in self.repo.list_long_term_vaults()
                if v.id != meta.id
            ]
            dlg = _SafeDeleteReferenceDialog(
                self,
                kind_label="记忆库",
                target_name=meta.filename,
                refs=mounted,
                replacements=replacements,
            )
            accepted = dlg.exec() == QDialog.DialogCode.Accepted
            if dlg.selected_action == "open_preset" and dlg.selected_preset_id:
                self.open_preset_requested.emit(dlg.selected_preset_id)
                dlg.deleteLater()
                return False
            replacement_id = dlg.selected_replacement_id
            dlg.deleteLater()
            if not accepted or not replacement_id:
                return False
            for preset in mounted:
                updated = preset.model_copy(update={"long_term_vault_id": replacement_id})
                self.repo.save_preset(updated)
        elif mounted:
            names = "、".join(preset.name for preset in mounted)
            prompt = (
                f"记忆库「{meta.filename}」正被预设 {names} 使用。"
                "删除后这些预设将失去长期记忆，仍要删除吗？"
            )
            if not ask_confirm(self, "删除记忆库", prompt, confirm_text="删除"):
                return False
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
        self._startup_preflight_shown = False
        self._startup_preflight_pending: PreflightDialog | None = None
        self._stt_install_in_progress = False
        self._active_stt_install_dialog: _SttInstallProgressDialog | None = None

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
            cv3_vec_resolver, cv3_vec_saver = self.repo.make_engine_vector_hooks(
                "cosyvoice3_prompt"
            )
            anc_vec_resolver, anc_vec_saver = self.repo.make_anchor_vector_hooks(
                "cosyvoice3_anchor_prompt"
            )
            ov2_vec_resolver, ov2_vec_saver = self.repo.make_engine_vector_hooks(
                "openvoice_v2"
            )
            gpt_ge_resolver, gpt_ge_saver = self.repo.make_engine_vector_hooks(
                "gpt_sovits_v2pp_ge"
            )
            engine = create_tts_engine(
                cfg.audio,
                hardware_report=hw_report,
                features_dir=self.repo.frozen_features_dir(),
                icl_anchor_resolver=self.repo.resolve_icl_anchor_path,
                vector_resolver=cv3_vec_resolver,
                vector_saver=cv3_vec_saver,
                anchor_vector_resolver=anc_vec_resolver,
                anchor_vector_saver=anc_vec_saver,
                ov2_vector_resolver=ov2_vec_resolver,
                ov2_vector_saver=ov2_vec_saver,
                gpt_ge_resolver=gpt_ge_resolver,
                gpt_ge_saver=gpt_ge_saver,
            )
            player = AudioPlayer(
                device=cfg.audio.output_device or None,
                headless=headless_audio,
                keep_stream_alive_ms=500,
            )
            self.tts_service = _TTSService(
                synthesizer=engine,
                player=player,
                subtitle_broadcaster=self.subtitle_broadcaster,
                tts_tier=eff_tier,
            )
        if self.vts_controller is not None:
            self.tts_service.set_lipsync_callback(self.vts_controller.set_lipsync_level_sync)
        self.setWindowTitle(APP_BRAND_NAME)
        self.resize(1140, 740)

        self.home_page = HomePresetsPage(
            self.repo,
            self,
            vts_controller=self.vts_controller,
            tts_service=self.tts_service,
            memory_service=self.memory_service,
            hardware_report=self._hardware_report,
            synthesizer_provider=self._get_shared_preview_synthesizer,
        )
        self.home_page.tts_tier_changed.connect(self.switch_tts_tier_from_main_ui)
        self.home_page.running_view.install_voice_requested.connect(
            lambda: self._prompt_direct_tts_install(parent=self.home_page.running_view)
        )
        self.home_page.running_view.speech_style_changed.connect(
            self._on_speech_style_changed
        )
        self.home_page.running_view.voice_pack_panel.set_tier_ready_checker(
            self._active_tier_ready_status
        )
        raw_style = str(getattr(initial_cfg.audio, "speech_style", "") or "").strip()
        try:
            self.home_page.running_view.set_speech_style(raw_style)
        except ValueError:
            self.home_page.running_view.set_speech_style("normal")
        self.persona_page = PersonaLibraryPage(self.repo, self)
        self.persona_page.persona_updated.connect(self._on_persona_updated)
        self.persona_page.create_preset_with_persona_requested.connect(
            self._on_create_preset_with_persona
        )
        self.persona_page.open_preset_requested.connect(self._on_open_preset_from_library)
        self.voice_page = VoiceLibraryPage(
            self.repo,
            self,
            synthesizer_provider=self._get_shared_preview_synthesizer,
            hardware_report=self._hardware_report,
        )
        self.voice_page.voice_pack_updated.connect(self._on_voice_pack_updated)
        self.voice_page.tts_tier_changed.connect(self.switch_tts_tier_from_main_ui)
        self.vault_page = VaultLibraryPage(self.repo, self)
        self.vault_page.open_preset_requested.connect(self._on_open_preset_from_library)
        self.model_adapter_page = ModelAdapterPage(
            self.repo,
            self,
            vts_controller=self.vts_controller,
        )
        self.model_adapter_page.model_profile_saved.connect(self._on_model_profile_saved)
        self.model_adapter_page.save_and_return_live_requested.connect(
            self._on_model_adapter_return_live
        )
        self.model_adapter_page.reconnect_vts_requested.connect(
            lambda: self._schedule_vts_reconnect()
        )
        self.home_page.running_view.open_model_adapter_requested.connect(
            self._open_model_adapter_and_sniff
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

    def switchTo(self, interface: QWidget) -> None:  # noqa: N802
        current = self.stackedWidget.currentWidget()
        if (
            hasattr(self, "model_adapter_page")
            and current is self.model_adapter_page
            and interface is not self.model_adapter_page
            and not self.model_adapter_page.confirm_leave_if_dirty()
        ):
            return
        super().switchTo(interface)

    def _open_model_adapter_and_sniff(self) -> None:
        self.switchTo(self.model_adapter_page)
        if self.stackedWidget.currentWidget() is self.model_adapter_page:
            self.model_adapter_page.trigger_auto_sniff()

    def _on_model_adapter_return_live(self) -> None:
        self.switchTo(self.home_page)

    def _on_create_preset_with_persona(self, persona: object) -> None:
        persona_id = str(getattr(persona, "id", "") or "")
        self.switchTo(self.home_page)
        if self.stackedWidget.currentWidget() is self.home_page:
            self.home_page.open_wizard(persona_id=persona_id or None)

    def _on_open_preset_from_library(self, preset_id: str) -> None:
        self.switchTo(self.home_page)
        if self.stackedWidget.currentWidget() is self.home_page:
            self.home_page.open_preset_edit_dialog(preset_id)

    def _on_speech_style_changed(self, style_id: str) -> None:
        cfg = self.repo.load_config()
        cfg.audio.speech_style = str(style_id or "")
        self.repo.save_config(cfg)

    def _active_tier_ready_status(self) -> tuple[bool, str]:
        cfg = self.repo.load_config()
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        eff_tier, _dg, _rsn = resolve_allowed_tts_tier(
            cfg.audio.tts_tier,
            hardware_report=self._hardware_report,
        )
        ready, _reason = self._is_tier_runtime_ready(eff_tier, cfg.audio)
        return ready, ("已就绪" if ready else "尚未安装")

    def _refresh_voice_readiness_ui(
        self,
        *,
        refresh_running: bool = True,
        recheck_preflight: bool = True,
    ) -> None:
        rv = getattr(self.home_page, "running_view", None)
        if rv is not None and refresh_running and hasattr(rv, "refresh_status"):
            rv.refresh_status()
        dlg = getattr(self, "_open_preflight_dialog", None)
        if recheck_preflight and dlg is not None and _is_qt_alive(dlg):
            with contextlib.suppress(RuntimeError):
                dlg.panel.recheck()

    def _voice_data_dir(self) -> str | Path | None:
        return getattr(self.repo, "base_dir", None) or getattr(self.repo, "data_dir", None)

    def _voice_runtime_probe_gate(self, audio_cfg: Any) -> dict[str, Any]:
        data_dir = self._voice_data_dir()
        if not data_dir:
            return {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }
        try:
            from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

            return resolve_runtime_probe_gate(
                data_dir,
                audio_config=audio_cfg,
                runtime_dir=getattr(audio_cfg, "tts_runtime_dir", None),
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
    def _voice_gate_title_and_hint(gate: dict[str, Any]) -> tuple[str, str]:
        is_private_py = str(gate.get("blocked_reason") or "").startswith("private_python_")
        title = "语音环境需要修复" if is_private_py else "语音数据目录需要迁移"
        return title, voice_gate_user_hint(gate)

    def _prompt_direct_tts_install(
        self,
        parent: QWidget | None = None,
        *,
        tier: str | None = None,
    ) -> bool:
        cfg = self.repo.load_config()
        gate = self._voice_runtime_probe_gate(cfg.audio)
        if gate.get("blocked"):
            title, hint = self._voice_gate_title_and_hint(gate)
            with contextlib.suppress(Exception):
                InfoBar.warning(
                    title=title,
                    content=hint,
                    position=InfoBarPosition.TOP,
                    parent=parent if parent is not None else self,
                )
            return False
        from openvts_live.storage.hardware import resolve_allowed_tts_tier
        from openvts_live.tts.engine import (
            SUPPORTED_TTS_LANGUAGES,
            UNSUPPORTED_JP_TTS_MESSAGE,
            is_unsupported_jp_language,
            normalize_tts_language,
        )

        raw_lang = str(getattr(cfg.audio, "tts_language", "ZH") or "ZH").strip()
        lang_unsupported = is_unsupported_jp_language(raw_lang)
        if not lang_unsupported:
            try:
                norm_lang = normalize_tts_language(raw_lang, allow_legacy_jp=True)
                lang_unsupported = norm_lang not in SUPPORTED_TTS_LANGUAGES
            except ValueError:
                lang_unsupported = True
        if lang_unsupported:
            lang_msg = (
                UNSUPPORTED_JP_TTS_MESSAGE
                if is_unsupported_jp_language(raw_lang)
                else f"当前配置语言（{raw_lang}）暂不支持语音合成，请将输出语言切换为中文（ZH）或英语（EN）。"
            )
            with contextlib.suppress(Exception):
                InfoBar.warning(
                    title="当前语言暂不支持语音合成",
                    content=lang_msg,
                    position=InfoBarPosition.TOP,
                    parent=parent if parent is not None else self,
                )
            return False

        raw_tier = tier or cfg.audio.tts_tier
        eff_tier, _dg, _rsn = resolve_allowed_tts_tier(
            raw_tier,
            hardware_report=self._hardware_report,
        )
        _ready, reason = self._is_tier_runtime_ready(eff_tier, cfg.audio)
        ok, _msg = prompt_and_install_voice_engine(
            parent if parent is not None else self,
            tier=eff_tier,
            runtime_dir=cfg.audio.tts_runtime_dir,
            reason=reason or "说话声音还没安装好，现在安装吗？",
            audio_config=cfg.audio,
            data_dir=self._voice_data_dir(),
        )
        if ok:
            invalidate_cached_preview_engine()
            self._rebuild_tts_engine_for_config(
                cfg.audio,
                hardware_report=self._hardware_report,
            )
            self.home_page.refresh_voice_pack_state(reload_models=True)
            self._refresh_voice_readiness_ui()
        return bool(ok)

    def _clear_stt_install_state(self) -> None:
        self._stt_install_in_progress = False
        self._active_stt_install_dialog = None

    def _prompt_direct_stt_install(self, parent: QWidget | None = None) -> bool:
        active_dlg = getattr(self, "_active_stt_install_dialog", None)
        if getattr(self, "_stt_install_in_progress", False):
            if active_dlg is not None and _is_qt_alive(active_dlg):
                with contextlib.suppress(RuntimeError):
                    active_dlg.raise_()
                    active_dlg.activateWindow()
            InfoBar.info(
                title="正在下载",
                content="正在下载听音识别组件，请等待当前任务完成。",
                position=InfoBarPosition.TOP,
                parent=parent if parent is not None else self,
            )
            return False

        cfg = self.repo.load_config()
        gate = self._voice_runtime_probe_gate(cfg.audio)
        probe_tts = not bool(gate.get("blocked"))
        readiness = (
            get_ui_voice_model_readiness(
                cfg.audio.tts_runtime_dir,
                cfg.audio.stt_models_dir,
                audio_config=cfg.audio,
            )
            if probe_tts
            else get_ui_voice_model_readiness(
                cfg.audio.tts_runtime_dir, cfg.audio.stt_models_dir, probe_tts=False
            )
        )
        stt_ready = bool(
            readiness.get(
                "stt_all_ready",
                bool(readiness.get("stt_ready") and readiness.get("vad_ready")),
            )
        )
        if stt_ready:
            self._refresh_voice_readiness_ui()
            return True

        self._stt_install_in_progress = True
        dlg = _SttInstallProgressDialog(
            parent if parent is not None else self,
            tts_dir=str(cfg.audio.tts_runtime_dir),
            stt_dir=str(cfg.audio.stt_models_dir),
            probe_tts=probe_tts,
        )
        self._active_stt_install_dialog = dlg
        ok = False
        still_running = False
        try:
            dlg.exec()
            ok = bool(dlg.succeeded)
            still_running = bool(
                callable(getattr(dlg, "is_worker_running", None)) and dlg.is_worker_running()
            )
        finally:
            if still_running:
                worker = getattr(dlg, "_worker", None)
                if worker is not None:
                    with contextlib.suppress(RuntimeError, TypeError):
                        worker.progress.disconnect(dlg._on_progress)
                    with contextlib.suppress(RuntimeError, TypeError):
                        worker.completed.disconnect(dlg._on_completed)
                    with contextlib.suppress(RuntimeError):
                        worker.finished.connect(dlg.deleteLater)
                        worker.finished.connect(self._clear_stt_install_state)
                        worker.request_cancel()
                else:
                    dlg.deleteLater()
                    self._clear_stt_install_state()
            else:
                dlg.deleteLater()
                self._clear_stt_install_state()
        if ok:
            invalidate_cached_preview_engine()
            self.home_page.refresh_voice_pack_state(reload_models=True)
            self._refresh_voice_readiness_ui()
            InfoBar.success(
                title="听音识别已就绪",
                content="听音识别组件已就绪，现在可以用麦克风对话了！",
                position=InfoBarPosition.TOP,
                parent=parent if parent is not None else self,
            )
        return ok

    def _prompt_direct_all_voice_install(self, parent: QWidget | None = None) -> bool:
        cfg = self.repo.load_config()
        gate = self._voice_runtime_probe_gate(cfg.audio)
        if gate.get("blocked"):
            title, hint = self._voice_gate_title_and_hint(gate)
            with contextlib.suppress(Exception):
                InfoBar.warning(
                    title=title,
                    content=hint,
                    position=InfoBarPosition.TOP,
                    parent=parent if parent is not None else self,
                )
            self._refresh_voice_readiness_ui()
            return False
        tts_ready, _ = self._is_tier_runtime_ready(
            str(cfg.audio.tts_tier or "low").strip().lower(),
            cfg.audio,
        )
        ok_all = True
        if not tts_ready:
            ok_all = self._prompt_direct_tts_install(parent=parent)
            if not ok_all:
                self._refresh_voice_readiness_ui()
                return False
        readiness = get_ui_voice_model_readiness(
            cfg.audio.tts_runtime_dir,
            cfg.audio.stt_models_dir,
            audio_config=cfg.audio,
        )
        stt_ready = bool(
            readiness.get(
                "stt_all_ready",
                bool(readiness.get("stt_ready") and readiness.get("vad_ready")),
            )
        )
        if not stt_ready:
            ok_all = self._prompt_direct_stt_install(parent=parent)
        self._refresh_voice_readiness_ui()
        return ok_all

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
            str(getattr(audio_cfg, "tts_indextts25_backend", "cpu") or "cpu"),
            int(getattr(audio_cfg, "tts_indextts25_threads", 4) or 4),
            str(getattr(audio_cfg, "tts_indextts25_offline_dir", "") or ""),
            getattr(audio_cfg, "tts_indextts25_seed", None),
            str(getattr(audio_cfg, "tts_cosyvoice3_backend", "vulkan") or "vulkan"),
            int(getattr(audio_cfg, "tts_cosyvoice3_chunk_tokens", 20) or 0),
            str(getattr(audio_cfg, "tts_gpt_sovits_model_dir", "") or ""),
            str(getattr(audio_cfg, "tts_gpt_sovits_offline_dir", "") or ""),
            str(getattr(audio_cfg, "tts_gpt_sovits_code_dir", "") or ""),
            str(getattr(audio_cfg, "tts_gpt_sovits_python_exe", "") or ""),
            str(getattr(audio_cfg, "tts_gpt_sovits_pydeps_dir", "") or ""),
            str(getattr(audio_cfg, "tts_gpt_sovits_gpu_backend", "auto") or "auto"),
            int(getattr(audio_cfg, "tts_gpt_sovits_threads", 0) or 0),
            int(getattr(audio_cfg, "tts_gpt_sovits_chunk_length", 16) or 16),
            42
            if getattr(audio_cfg, "tts_gpt_sovits_seed", 42) is None
            else int(getattr(audio_cfg, "tts_gpt_sovits_seed", 42)),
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
        refresh_voice_caps = getattr(orch, "refresh_active_voice_capabilities", None)
        if callable(refresh_voice_caps):
            refresh_voice_caps()
        invalidate_ack = getattr(orch, "invalidate_ack_cache", None)
        if callable(invalidate_ack):
            invalidate_ack()
        else:
            clear_ack = getattr(orch, "clear_ack_cache", None)
            if callable(clear_ack):
                clear_ack()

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
                    refresh_async = getattr(dlg, "schedule_voice_environment_refresh", None)
                    if callable(refresh_async):
                        refresh_async()

    def _is_tier_runtime_ready(self, tier: str, audio_cfg: Any) -> tuple[bool, str]:
        return tts_tier_runtime_ready(
            tier,
            audio_cfg,
            data_dir=getattr(self.repo, "base_dir", None) or getattr(self.repo, "data_dir", None),
        )

    def switch_tts_tier_from_main_ui(self, tier: str) -> str:
        """Persist, hot-switch, and synchronize the voice tier from main-page selectors."""
        if self._syncing_tts_tier:
            return str(self.repo.load_config().audio.tts_tier or "low")
        self._syncing_tts_tier = True
        try:
            from openvts_live.storage.hardware import resolve_allowed_tts_tier

            cfg = self.repo.load_config()
            prev_tier = str(cfg.audio.tts_tier or "low").strip().lower()
            eff_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
                tier,
                hardware_report=self._hardware_report,
            )
            if downgraded and downgrade_reason:
                InfoBar.warning(
                    title="硬件不支持该档位",
                    content=downgrade_reason,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )

            gate = self._voice_runtime_probe_gate(cfg.audio)
            if gate.get("blocked"):
                title, hint = self._voice_gate_title_and_hint(gate)
                with contextlib.suppress(Exception):
                    InfoBar.warning(
                        title=title,
                        content=hint,
                        position=InfoBarPosition.TOP,
                        parent=self,
                    )
                self._sync_main_tier_combos(prev_tier)
                return prev_tier

            if not self._is_headless_mode():
                ready, reason = self._is_tier_runtime_ready(eff_tier, cfg.audio)
                if not ready:
                    ok, _msg = prompt_and_install_voice_engine(
                        self,
                        tier=eff_tier,
                        runtime_dir=cfg.audio.tts_runtime_dir,
                        reason=reason,
                        audio_config=cfg.audio,
                        data_dir=self._voice_data_dir(),
                    )
                    if not ok:
                        # P2-2: never save an uninstalled tier; revert selectors cleanly.
                        self._sync_main_tier_combos(prev_tier)
                        return prev_tier

            cfg.audio.tts_tier = eff_tier  # type: ignore[assignment]
            self.repo.save_config(cfg)
            invalidate_cached_preview_engine()
            self._sync_main_tier_combos(eff_tier)
            self._on_settings_saved(
                cfg, force_reload_voice_models=not self._is_headless_mode()
            )
            self._refresh_voice_readiness_ui(refresh_running=False)
            return eff_tier
        finally:
            self._syncing_tts_tier = False

    def open_settings_dialog(
        self,
        *,
        exec_dialog: bool = True,
        tab: str | int | None = None,
        focus: str | None = None,
        llm_draft: tuple[str, str] | None = None,
    ) -> SettingsDialog:
        initial_cfg = self.repo.load_config()
        if llm_draft:
            apply_llm_draft_to_config(initial_cfg, llm_draft)
        if self.vts_controller is not None:
            initial_cfg.vts.tracking_profile = self.vts_controller.tracking_profile
        dialog = SettingsDialog(
            self.repo,
            self,
            initial_config=initial_cfg,
            vts_controller=self.vts_controller,
            initial_tab=tab,
            initial_focus=focus,
            hardware_report=self._hardware_report,
        )
        self._open_settings_dialog = dialog
        dialog.config_saved.connect(self._on_settings_saved)
        dialog.settings_applied.connect(self._on_settings_saved)
        dialog.tts_tier_persisted.connect(self._on_settings_tts_tier_persisted)
        dialog.test_vts_connection_requested.connect(self._on_test_vts_connection_requested)
        dialog.voice_pack_changed.connect(self._on_settings_voice_pack_changed)
        dialog.llm_probe_changed.connect(self._on_settings_llm_probe_changed)
        dialog.storage_migrated.connect(self._on_storage_migrated)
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
            hardware_report=self._hardware_report,
        )
        dialog.open_settings_requested.connect(
            lambda tab: self.open_settings_dialog(tab=tab)
        )
        dialog.llm_settings_requested.connect(
            lambda pid, key, d=dialog: self._open_settings_from_preflight_llm(d, pid, key)
        )
        dialog.tts_tier_change_requested.connect(
            lambda tier, d=dialog: self._on_preflight_tts_tier_change_requested(tier, d)
        )
        dialog.reconnect_vts_requested.connect(lambda: self._schedule_vts_reconnect(dialog))
        dialog.install_tts_requested.connect(
            lambda d=dialog: self._prompt_direct_tts_install(parent=d)
        )
        dialog.install_stt_requested.connect(
            lambda d=dialog: self._prompt_direct_stt_install(parent=d)
        )
        dialog.install_all_voice_requested.connect(
            lambda d=dialog: self._prompt_direct_all_voice_install(parent=d)
        )
        dialog.start_live_requested.connect(
            lambda d=dialog: self._on_preflight_start_live(d)
        )
        dialog.llm_quick_config_submitted.connect(
            lambda pid, key, d=dialog: self._on_preflight_llm_quick_config(pid, key, d)
        )
        dialog.llm_probe_finished.connect(self.home_page.on_llm_probe_changed)
        self._clear_startup_preflight_pending()
        self._open_preflight_dialog = dialog
        if exec_dialog:
            try:
                dialog.exec()
            finally:
                if self._open_preflight_dialog is dialog:
                    self._open_preflight_dialog = None
                dialog.deleteLater()
        return dialog

    def _open_settings_from_preflight_llm(
        self,
        dialog: PreflightDialog | None,
        provider_id: str,
        api_key: str,
    ) -> SettingsDialog:
        settings = self.open_settings_dialog(
            tab="llm",
            llm_draft=(str(provider_id or ""), str(api_key or "")),
        )
        if dialog is not None and _is_qt_alive(dialog):
            with contextlib.suppress(RuntimeError):
                panel = getattr(dialog, "panel", None)
                if panel is not None:
                    reset_fn = getattr(
                        panel, "reset_llm_quick_bar_from_saved_config", None
                    )
                    if callable(reset_fn):
                        reset_fn()
                    panel.recheck()
        return settings

    def _on_preflight_tts_tier_change_requested(
        self,
        tier: str,
        dialog: PreflightDialog | None = None,
    ) -> str:
        effective_tier = self.switch_tts_tier_from_main_ui(
            str(tier or "").strip().lower()
        )
        if dialog is not None and _is_qt_alive(dialog):
            with contextlib.suppress(RuntimeError):
                dialog.panel.recheck()
        return effective_tier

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

    def _on_preflight_start_live(self, dialog: PreflightDialog | None = None) -> None:
        del dialog
        cfg = self.repo.load_config()
        preset = None
        if cfg.active_preset_id:
            preset = self.repo.get_preset(cfg.active_preset_id)
        if preset is None:
            presets = self.repo.list_presets()
            preset = presets[0] if presets else None
        if preset is None:
            return
        self.switchTo(self.home_page)
        self.home_page.open_running(preset)

    def _on_preflight_llm_quick_config(
        self,
        provider_id: str,
        api_key: str,
        dialog: PreflightDialog | None = None,
    ) -> None:
        cfg = self.repo.load_config()
        preset = LATEST_2026_PROVIDER_PRESETS.get(str(provider_id or "").strip().lower())
        if preset is None:
            preset = LATEST_2026_PROVIDER_PRESETS["custom"]
        cfg.llm.provider_id = preset.id
        cfg.llm.protocol = preset.protocol
        if preset.base_url:
            cfg.llm.base_url = preset.base_url
        if preset.models and (not cfg.llm.chat.model or cfg.llm.chat.model not in preset.models):
            cfg.llm.chat.model = preset.models[0]
        cfg.llm.api_key = str(api_key or "").strip()
        self.repo.save_config(cfg)
        self._on_settings_saved(cfg)
        if dialog is not None and _is_qt_alive(dialog):
            with contextlib.suppress(RuntimeError):
                if hasattr(dialog.panel, "_start_llm_probe"):
                    dialog.panel._start_llm_probe(cfg)
                else:
                    dialog.panel.recheck()
        rv = getattr(self.home_page, "running_view", None)
        if rv is not None:
            state, reason, checked_at = get_llm_probe_info(self.repo, cfg)
            rv.set_llm_status(state, reason, checked_at=checked_at)

    def _clear_startup_preflight_pending(
        self, dialog: PreflightDialog | None = None
    ) -> None:
        pending = getattr(self, "_startup_preflight_pending", None)
        if dialog is not None and pending is not dialog:
            return
        conn = getattr(self, "_startup_preflight_connection", None)
        self._startup_preflight_connection = None
        if conn is not None:
            sig, slot = conn
            disconnect_fn = getattr(sig, "disconnect", None)
            if callable(disconnect_fn):
                with contextlib.suppress(RuntimeError, TypeError):
                    disconnect_fn(slot)
        self._startup_preflight_pending = None
        self._startup_preflight_pending_token = None

    def maybe_show_first_run_preflight(self) -> PreflightDialog | None:
        if getattr(self, "_startup_preflight_shown", False):
            return None
        pending = getattr(self, "_startup_preflight_pending", None)
        if pending is not None and _is_qt_alive(pending):
            return None
        if is_preflight_dismissed(self.repo):
            return None
        dialog = self.open_preflight_dialog(exec_dialog=False)
        panel = getattr(dialog, "panel", None)
        snapshot_signal = getattr(panel, "snapshot_applied", None)
        if snapshot_signal is None:
            self._startup_preflight_shown = True
            dialog.show()
            return dialog
        token = int(getattr(self, "_startup_preflight_token", 0)) + 1
        self._startup_preflight_token = token
        self._startup_preflight_pending = dialog
        self._startup_preflight_pending_token = token

        def _on_first_snapshot(
            _gen: int,
            ready: bool,
            d: PreflightDialog = dialog,
            tok: int = token,
        ) -> None:
            self._on_startup_preflight_snapshot(d, bool(ready), token=tok)

        self._startup_preflight_connection = (snapshot_signal, _on_first_snapshot)
        snapshot_signal.connect(_on_first_snapshot)
        finished_sig = getattr(dialog, "finished", None)
        if finished_sig is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                finished_sig.connect(
                    lambda _res=0, d=dialog: self._clear_startup_preflight_pending(d)
                )
        return dialog

    def _on_startup_preflight_snapshot(
        self,
        dialog: PreflightDialog,
        ready: bool,
        *,
        token: int | None = None,
    ) -> None:
        pending = getattr(self, "_startup_preflight_pending", None)
        if pending is None or pending is not dialog:
            return
        pending_token = getattr(self, "_startup_preflight_pending_token", None)
        if token is not None and pending_token is not None and token != pending_token:
            return
        current_open = getattr(self, "_open_preflight_dialog", None)
        if current_open is not None and current_open is not dialog:
            self._clear_startup_preflight_pending(dialog)
            return
        self._clear_startup_preflight_pending(dialog)
        if not _is_qt_alive(dialog):
            return
        if ready:
            if getattr(self, "_open_preflight_dialog", None) is dialog:
                self._open_preflight_dialog = None
            dialog.close()
            dialog.deleteLater()
            return
        self._startup_preflight_shown = True
        dialog.show()

    def _update_vts_client_endpoint(
        self,
        host: str,
        port: int,
        *,
        vts_cfg: Any | None = None,
    ) -> bool:
        """Update or recreate ``vts_controller.client`` when host/port changed."""
        ctrl = self.vts_controller
        if ctrl is None:
            return False
        norm_host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        norm_port = int(port)
        client = getattr(ctrl, "client", None)
        if client is not None:
            cur_host = str(getattr(client, "host", "") or "").strip()
            cur_port = int(getattr(client, "port", 0) or 0)
            if cur_host == norm_host and cur_port == norm_port:
                return False
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(close_fn())
                except RuntimeError:
                    with contextlib.suppress(Exception):
                        asyncio.run(close_fn())
        from openvts_live.vts.client import VTSClient

        base_cfg = vts_cfg if vts_cfg is not None else self.repo.load_config().vts
        updated_cfg = base_cfg.model_copy(update={"host": norm_host, "port": norm_port})
        ctrl.client = VTSClient(config=updated_cfg)
        return True

    def _on_test_vts_connection_requested(self, host: str, port: int) -> None:
        dlg = self._open_settings_dialog
        self._update_vts_client_endpoint(host, port)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if dlg is not None and _is_qt_alive(dlg):
                dlg.set_vts_test_result(False, "程序还在准备中，请稍后再点「测试连接」。")
            return

        async def _run() -> None:
            status = await self.reconnect_vts_async()
            target_dlg = self._open_settings_dialog
            if target_dlg is None or not _is_qt_alive(target_dlg):
                return
            if status == "connected":
                target_dlg.set_vts_test_result(True, f"已连接（{host}:{port}）")
            elif status == "connecting":
                target_dlg.set_vts_test_result(
                    False,
                    "正在等待 VTube Studio 弹窗授权，请在 VTS 中点「允许」。",
                )
            else:
                target_dlg.set_vts_test_result(
                    False,
                    f"无法连接 {host}:{port}，请确认 VTS 已开启「插件 API」。",
                )

        task = loop.create_task(_run())
        self._reconnect_tasks.add(task)
        task.add_done_callback(self._reconnect_tasks.discard)

    def _on_settings_tts_tier_persisted(self, tier: str) -> None:
        norm = str(tier or "low").strip().lower()
        invalidate_cached_preview_engine()
        sync_fn = getattr(self, "_sync_main_tier_combos", None)
        if callable(sync_fn):
            sync_fn(norm)
        cfg = self.repo.load_config()
        self._tts_engine_signature = self._build_tts_engine_signature(cfg.audio)
        self._rebuild_tts_engine_for_config(cfg.audio, hardware_report=self._hardware_report)
        set_tier_fn = getattr(self.tts_service, "set_tts_tier", None)
        if callable(set_tier_fn):
            set_tier_fn(norm)
        self.home_page.refresh_voice_pack_state(reload_models=True)
        self._refresh_voice_readiness_ui(refresh_running=False)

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

        cv3_vec_resolver, cv3_vec_saver = self.repo.make_engine_vector_hooks(
            "cosyvoice3_prompt"
        )
        anc_vec_resolver, anc_vec_saver = self.repo.make_anchor_vector_hooks(
            "cosyvoice3_anchor_prompt"
        )
        ov2_vec_resolver, ov2_vec_saver = self.repo.make_engine_vector_hooks(
            "openvoice_v2"
        )
        gpt_ge_resolver, gpt_ge_saver = self.repo.make_engine_vector_hooks(
            "gpt_sovits_v2pp_ge"
        )
        new_engine = create_tts_engine(
            audio_cfg,  # type: ignore[arg-type]
            hardware_report=hardware_report,
            features_dir=self.repo.frozen_features_dir(),
            icl_anchor_resolver=self.repo.resolve_icl_anchor_path,
            vector_resolver=cv3_vec_resolver,
            vector_saver=cv3_vec_saver,
            anchor_vector_resolver=anc_vec_resolver,
            anchor_vector_saver=anc_vec_saver,
            ov2_vector_resolver=ov2_vec_resolver,
            ov2_vector_saver=ov2_vec_saver,
            gpt_ge_resolver=gpt_ge_resolver,
            gpt_ge_saver=gpt_ge_saver,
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

    def _on_storage_migrated(self, report: object) -> None:
        """Rebuild the active TTS engine after settings-page storage migration."""
        del report
        try:
            cfg = self.repo.load_config()
        except Exception:
            return
        invalidate_cached_preview_engine()
        self._on_settings_saved(cfg)
        refresh_voice = getattr(self, "_refresh_voice_readiness_ui", None)
        if callable(refresh_voice):
            with contextlib.suppress(Exception):
                try:
                    refresh_voice(refresh_running=False)
                except TypeError:
                    refresh_voice()

    def _on_settings_saved(
        self,
        cfg: object,
        *,
        force_reload_voice_models: bool = False,
    ) -> None:
        vts_cfg = getattr(cfg, "vts", None)
        profile = getattr(vts_cfg, "tracking_profile", None)
        if self.vts_controller is not None and profile in ("ios", "vbridger"):
            self.vts_controller.set_tracking_profile(profile)
        if self.vts_controller is not None and vts_cfg is not None:
            new_host = getattr(vts_cfg, "host", None)
            new_port = getattr(vts_cfg, "port", None)
            if new_host is not None and new_port is not None:
                update_ep = getattr(self, "_update_vts_client_endpoint", None)
                if callable(update_ep) and update_ep(new_host, new_port, vts_cfg=vts_cfg):
                    sched = getattr(self, "_schedule_vts_reconnect", None)
                    if callable(sched):
                        sched()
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
        if tts_engine_changed or tts_dir_changed:
            invalidate_cached_preview_engine()
        eff_tier: str | None = None
        if audio_cfg is not None and self.tts_service is not None:
            from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

            hw_report = getattr(self, "_hardware_report", None)
            if not isinstance(hw_report, dict):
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
            sync_fn = getattr(self, "_sync_main_tier_combos", None)
            if callable(sync_fn):
                sync_fn(saved_tier)
        self.home_page.on_config_updated(cfg)
        if hasattr(self.home_page, "_refresh_tts_tier_badge"):
            self.home_page._refresh_tts_tier_badge()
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
        self.home_page.refresh_voice_pack_state(
            reload_models=bool(tts_dir_changed or force_reload_voice_models)
        )

    def _on_settings_voice_pack_changed(self, ok: bool) -> None:
        if not ok:
            return
        invalidate_cached_preview_engine()
        if getattr(self.home_page, "_orchestrator", None) is None:
            self._reload_tts_engine()
        self.home_page.refresh_voice_pack_state()
        self._refresh_voice_readiness_ui(refresh_running=False)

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
        if (
            hasattr(self, "model_adapter_page")
            and self.model_adapter_page is not None
            and not self.model_adapter_page.confirm_leave_if_dirty()
        ):
            event.ignore()
            return
        pending_startup = getattr(self, "_startup_preflight_pending", None)
        self._startup_preflight_pending = None
        if pending_startup is not None and _is_qt_alive(pending_startup):
            with contextlib.suppress(Exception):
                pending_startup.close()
                pending_startup.deleteLater()
        self.home_page.stop_preset()
        deadline = time.monotonic() + 2.0

        def _remaining_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000))

        if drain_active_model_workers(wait_ms=_remaining_ms()):
            logger.warning(
                "Some voice pack download workers did not exit within the shutdown window."
            )
        if drain_active_settings_workers(wait_ms=_remaining_ms()):
            logger.warning(
                "Some settings workers did not exit within the shutdown window."
            )
        if drain_active_preflight_workers(wait_ms=_remaining_ms()):
            logger.warning(
                "Some preflight workers did not exit within the shutdown window."
            )
        join_disposes = getattr(self.tts_service, "join_pending_disposes", None)
        if callable(join_disposes):
            with contextlib.suppress(Exception):
                join_disposes(timeout=min(1.0, max(0.0, deadline - time.monotonic())))
        for t in list(getattr(self, "_engine_close_threads", ())):
            with contextlib.suppress(Exception):
                t.join(timeout=min(0.3, max(0.0, deadline - time.monotonic())))
        from openvts_live.ui.widgets.voice_picker import (
            drain_active_preview_workers,
            drain_cached_preview_engine_closes,
        )

        if drain_active_preview_workers(timeout_ms=_remaining_ms()):
            logger.warning(
                "Some voice preview workers did not exit within the shutdown window."
            )
        if drain_cached_preview_engine_closes(timeout_ms=_remaining_ms()):
            logger.warning(
                "Some preview engine close workers did not exit within the shutdown window."
            )
        if drain_active_voice_reload_workers(wait_ms=_remaining_ms()):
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


def _run_startup_storage_migration(resolved_dir: Path) -> dict[str, Any] | None:
    """Run legacy storage migration off the UI paint path with a responsive progress dialog."""
    try:
        from openvts_live.storage.storage_migration import migrate_storage

        legacy_temp = os.environ.get("OPENVTS_INHERITED_SYSTEM_TEMP") or None
        headless = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        if headless:
            return migrate_storage(
                resolved_dir,
                progress=None,
                legacy_system_temp=legacy_temp,
            )

        import queue as _queue

        dialog = QDialog()
        dialog.setWindowTitle("正在整理旧版资源")
        dialog.setModal(False)
        dialog.resize(460, 150)
        layout = QVBoxLayout(dialog)
        heading = QLabel("正在把旧版模型和缓存安全整理到当前安装目录…", dialog)
        heading.setWordWrap(True)
        detail = QLabel("迁移前会校验文件，完成前不会删除旧文件。", dialog)
        detail.setWordWrap(True)
        bar = QProgressBar(dialog)
        bar.setRange(0, 100)
        bar.setValue(0)
        layout.addWidget(heading)
        layout.addWidget(detail)
        layout.addWidget(bar)
        app = QApplication.instance()

        progress_queue: _queue.Queue[tuple[int, str]] = _queue.Queue()
        result_box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                result_box["report"] = migrate_storage(
                    resolved_dir,
                    progress=lambda pct, msg: progress_queue.put((pct, msg)),
                    legacy_system_temp=legacy_temp,
                )
            except Exception as exc:  # pragma: no cover - defensive UI guard
                result_box["error"] = str(exc)

        worker = threading.Thread(target=_worker, name="openvts-storage-migration", daemon=True)
        started_at = time.monotonic()
        dialog_visible = False
        worker.start()
        last_pct = 0
        while worker.is_alive():
            if not dialog_visible and time.monotonic() - started_at >= 0.15:
                dialog.show()
                dialog_visible = True
            if app is not None:
                app.processEvents()
            while True:
                try:
                    pct, msg = progress_queue.get_nowait()
                except _queue.Empty:
                    break
                last_pct = max(last_pct, min(100, int(pct)))
                bar.setValue(last_pct)
                detail.setText(msg)
            time.sleep(0.02)
        worker.join(timeout=1.0)
        while True:
            try:
                pct, msg = progress_queue.get_nowait()
            except _queue.Empty:
                break
            bar.setValue(max(bar.value(), min(100, int(pct))))
            detail.setText(msg)
        if dialog_visible:
            dialog.close()
        dialog.deleteLater()
        if app is not None:
            app.processEvents()
        if "error" in result_box:
            logger.warning("Startup storage migration failed: %s", result_box["error"])
            return None
        return result_box.get("report")
    except Exception as exc:
        logger.warning("Startup storage migration skipped: %s", exc)
        return None


def _launch_desktop_app_impl(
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

    migration_report = _run_startup_storage_migration(Path(resolved_dir))
    blocker_message = ""
    if migration_report and migration_report.get("blocked"):
        blocker_message = str(migration_report.get("blocker_message") or "")
    if not blocker_message and migration_report is None:
        with contextlib.suppress(Exception):
            from openvts_live.storage.storage_migration import migration_block_message

            blocker_message = migration_block_message(Path(resolved_dir))
    if blocker_message:
        from openvts_live.storage.storage_migration import StorageMigrationIncomplete

        raise StorageMigrationIncomplete(blocker_message)
    if migration_report and migration_report.get("status") not in {None, "noop", "busy"}:
        logger.info("Storage migration: %s", migration_report.get("message_zh", ""))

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
    cv3_vec_resolver, cv3_vec_saver = repo.make_engine_vector_hooks("cosyvoice3_prompt")
    anc_vec_resolver, anc_vec_saver = repo.make_anchor_vector_hooks(
        "cosyvoice3_anchor_prompt"
    )
    ov2_vec_resolver, ov2_vec_saver = repo.make_engine_vector_hooks("openvoice_v2")
    gpt_ge_resolver, gpt_ge_saver = repo.make_engine_vector_hooks("gpt_sovits_v2pp_ge")
    tts_engine = create_tts_engine(
        cfg.audio,
        hardware_report=hw_report,
        features_dir=repo.frozen_features_dir(),
        icl_anchor_resolver=repo.resolve_icl_anchor_path,
        vector_resolver=cv3_vec_resolver,
        vector_saver=cv3_vec_saver,
        anchor_vector_resolver=anc_vec_resolver,
        anchor_vector_saver=anc_vec_saver,
        ov2_vector_resolver=ov2_vec_resolver,
        ov2_vector_saver=ov2_vec_saver,
        gpt_ge_resolver=gpt_ge_resolver,
        gpt_ge_saver=gpt_ge_saver,
    )
    audio_player = AudioPlayer(
        device=cfg.audio.output_device or None,
        headless=headless_audio,
        keep_stream_alive_ms=500,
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


def launch_desktop_app(
    base_dir: str | Path = "data",
    *,
    data_dir: str | Path | None = None,
    connect_vts: bool = True,
    vts_profile: str | None = None,
) -> int:
    """Apply install-root environment confinement around the desktop application."""
    from openvts_live.storage.storage_policy import (
        apply_storage_environment,
        restore_environment,
    )

    resolved_dir = data_dir if data_dir is not None else base_dir
    _paths, undo = apply_storage_environment(resolved_dir, purpose="启动桌面应用")
    try:
        return _launch_desktop_app_impl(
            resolved_dir,
            connect_vts=connect_vts,
            vts_profile=vts_profile,
        )
    finally:
        restore_environment(undo)


__all__ = [
    "HomePresetsPage",
    "OpenVTSMainWindow",
    "PersonaLibraryPage",
    "VaultLibraryPage",
    "VoiceLibraryPage",
    "launch_desktop_app",
]
