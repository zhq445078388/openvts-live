"""One-click voice pack download banner/row shared by the running view and settings."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import SIGNAL, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PrimaryPushButton, PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.storage.download_sources import PROBING_STAGE_TITLE_ZH, STAGE_PROBING
from openvts_live.storage.model_downloader import (
    download_missing_voice_models,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.ui.voice_copy import voice_gate_tooltip, voice_gate_user_hint
from openvts_live.ui.voice_readiness import get_ui_voice_model_readiness

logger = get_logger("ui.voice_pack_panel")

READY_BADGE_STYLE = (
    "background-color: #ecfdf5; color: #059669; font-size: 12px; "
    "font-weight: 600; padding: 4px 10px; border-radius: 10px;"
)
MISSING_BADGE_STYLE = (
    "background-color: #fef3c7; color: #b45309; font-size: 12px; "
    "font-weight: 600; padding: 4px 10px; border-radius: 10px;"
)
BANNER_BOTH_MISSING = "AI 现在既不能说话，也听不到你：需要准备两个语音组件。"
BANNER_TTS_MISSING = "AI 还不能发出声音：需要先安装「说话声音」组件。"
BANNER_STT_MISSING = "AI 还听不到你说话：需要下载「听音识别」组件。"
BANNER_TEXT = BANNER_BOTH_MISSING
TTS_DIRECT_INSTALL_TOOLTIP = "直接安装「说话声音」组件，安装完成后即可开口说话。"
TTS_SETTINGS_TOOLTIP = "打开设置并定位到「说话声音」安装区域。"
STT_BUTTON_TOOLTIP = "下载后 AI 才能听懂你对着麦克风说的话。"
FRIENDLY_FAILURE_TEXT = "听音识别组件下载失败，请检查网络连接后重试。"

# Retain unparented QThread workers until finished to avoid Qt abort on early close.
_ACTIVE_MODEL_WORKERS: set[_ModelDownloadWorker] = set()


def drain_active_model_workers(*, wait_ms: int = 3000) -> int:
    """Cooperatively cancel and drain in-flight voice pack download workers."""
    workers: list[_ModelDownloadWorker] = []
    for worker in list(_ACTIVE_MODEL_WORKERS):
        try:
            if worker.isRunning():
                workers.append(worker)
        except RuntimeError:
            _ACTIVE_MODEL_WORKERS.discard(worker)
    for worker in workers:
        with contextlib.suppress(RuntimeError):
            worker.request_cancel()
    deadline = time.monotonic() + max(0, int(wait_ms)) / 1000.0
    for worker in workers:
        remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
        if worker.isRunning():
            with contextlib.suppress(RuntimeError):
                worker.wait(remaining_ms)
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    remaining = 0
    for worker in list(_ACTIVE_MODEL_WORKERS):
        try:
            if worker.isRunning():
                remaining += 1
            else:
                _ACTIVE_MODEL_WORKERS.discard(worker)
        except RuntimeError:
            _ACTIVE_MODEL_WORKERS.discard(worker)
    if remaining:
        logger.warning(
            "Voice pack download worker shutdown timed out with %d thread(s).", remaining
        )
    return remaining


class _ModelDownloadWorker(QThread):
    """Unparented background worker running the voice pack downloader."""

    progress = Signal(str, str, int, int, str)
    progress_detail = Signal(object)
    completed = Signal(object)

    def __init__(
        self,
        *,
        tts_dir: str,
        stt_dir: str,
        cancel_event: threading.Event,
        only: str = "all",
        probe_tts: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tts_dir = tts_dir
        self._stt_dir = stt_dir
        self._cancel_event = cancel_event
        self._only = str(only or "all")
        self._probe_tts = bool(probe_tts)

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            dl_kwargs: dict[str, Any] = {
                "tts_dir": self._tts_dir,
                "stt_dir": self._stt_dir,
                "only": self._only,
                "cancel_event": self._cancel_event,
                "progress_callback": self._on_progress,
                "progress_detail_callback": self._on_progress_detail,
            }
            if not self._probe_tts:
                dl_kwargs["probe_tts"] = False
            report = download_missing_voice_models(**dl_kwargs)
        except Exception as exc:
            logger.warning("Voice pack download worker failed: %s", exc)
            readiness = (
                get_ui_voice_model_readiness(self._tts_dir, self._stt_dir)
                if self._probe_tts
                else get_ui_voice_model_readiness(
                    self._tts_dir, self._stt_dir, probe_tts=False
                )
            )
            report = {
                "success": False,
                "cancelled": self._cancel_event.is_set(),
                "downloaded": [],
                "skipped": [],
                "failed": [],
                "errors": {},
                "readiness": readiness,
                "message_zh": FRIENDLY_FAILURE_TEXT,
            }
        self.completed.emit(report)

    def _on_progress(
        self,
        bundle_id: str,
        label_zh: str,
        done: int,
        total: int,
        stage: str,
    ) -> None:
        self.progress.emit(bundle_id, label_zh, done, total, stage)

    def _on_progress_detail(self, detail: object) -> None:
        self.progress_detail.emit(detail)


class VoicePackPanel(QWidget):
    """Compact banner/row that checks voice component readiness and downloads or routes."""

    download_finished = Signal(bool)
    install_tts_requested = Signal()
    open_settings_requested = Signal()
    open_settings_focus_requested = Signal(str)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        show_badges: bool = False,
        route_to_settings: bool = False,
        direct_install: bool = True,
        hide_voice_badge: bool = False,
        tier_ready_checker: Callable[[], tuple[bool, str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._show_badges = bool(show_badges)
        self._route_to_settings = bool(route_to_settings)
        self._direct_install = bool(direct_install)
        self._hide_voice_badge = bool(hide_voice_badge)
        self._tier_ready_checker = tier_ready_checker
        self._tier_readiness_override: tuple[str, bool, str] | None = None
        self._action_opens_settings = False
        self._action_installs_tts = False
        self._recommended_focus = ""
        self._worker: _ModelDownloadWorker | None = None
        self._downloading = False
        self._readiness: dict[str, Any] = {}
        self._build_ui()
        self.refresh_state()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        self._root_layout = root

        self.banner_label = QLabel(BANNER_TEXT, self)
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet("color: #b45309; font-size: 12px;")
        root.addWidget(self.banner_label, 1)

        self.badges_widget = QWidget(self)
        self.badges_widget.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        badges_layout = QHBoxLayout(self.badges_widget)
        badges_layout.setContentsMargins(0, 0, 0, 0)
        badges_layout.setSpacing(8)
        self.voice_badge = QLabel("说话声音：尚未安装", self.badges_widget)
        self.hearing_badge = QLabel("听音识别：未下载", self.badges_widget)
        self.voice_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.hearing_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.voice_badge.setStyleSheet(MISSING_BADGE_STYLE)
        self.hearing_badge.setStyleSheet(MISSING_BADGE_STYLE)
        badges_layout.addWidget(self.voice_badge)
        badges_layout.addWidget(self.hearing_badge)
        if self._hide_voice_badge:
            self.voice_badge.setVisible(False)
        self.badges_widget.setVisible(False)
        root.addWidget(self.badges_widget, 0)

        self.progress_box = QWidget(self)
        progress_layout = QVBoxLayout(self.progress_box)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(4)
        self.progress_label = QLabel("", self.progress_box)
        self.progress_label.setWordWrap(True)
        self.progress_label.setStyleSheet("color: #374151; font-size: 12px;")
        self.progress_bar = QProgressBar(self.progress_box)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setMinimumWidth(140)
        progress_layout.addWidget(self.progress_label)
        progress_layout.addWidget(self.progress_bar)
        self.progress_box.setVisible(False)
        root.addWidget(self.progress_box, 1)

        # Spacer keeps badges/buttons compact (left-aligned chips) when no
        # flexible banner/progress content is showing.
        self._spacer = QWidget(self)
        self._spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        root.addWidget(self._spacer, 1)

        self.action_btn = PrimaryPushButton("下载听音识别", self)
        self.action_btn.setToolTip(STT_BUTTON_TOOLTIP)
        self.action_btn.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.action_btn.clicked.connect(self._on_download_clicked)
        root.addWidget(self.action_btn, 0)

        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.cancel_btn.setVisible(False)
        root.addWidget(self.cancel_btn, 0)

    def _update_spacer(self) -> None:
        flexible_visible = (not self.banner_label.isHidden()) or (
            not self.progress_box.isHidden()
        )
        self._spacer.setVisible(not flexible_visible)

    def _model_dirs(self) -> tuple[Path, Path]:
        cfg = self.repo.load_config()
        return Path(cfg.audio.tts_runtime_dir), Path(cfg.audio.stt_models_dir)

    def _runtime_probe_gate(self, tts_dir: str | Path | None = None) -> dict[str, Any]:
        data_dir = getattr(self.repo, "base_dir", None) or getattr(self.repo, "data_dir", None)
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

            return resolve_runtime_probe_gate(data_dir, runtime_dir=tts_dir)
        except Exception:
            return {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }

    @staticmethod
    def _annotate_blocked_readiness(
        readiness: dict[str, Any],
        gate: dict[str, Any],
    ) -> dict[str, Any]:
        annotated = dict(readiness)
        hint = voice_gate_user_hint(gate)
        annotated["tts_ready"] = False
        annotated["all_ready"] = False
        annotated["tts_probe_blocked"] = True
        annotated["tts_blocked_reason"] = str(gate.get("blocked_reason") or "")
        annotated["migration_hint"] = str(gate.get("migration_hint") or "").strip()
        annotated["repair_hint"] = str(gate.get("repair_hint") or "").strip()
        annotated["hint_zh"] = hint
        annotated["detail_zh"] = voice_gate_tooltip(gate)
        annotated["tts_status_zh"] = (
            "需要修复环境" if str(gate.get("blocked_reason") or "").startswith("private_python_") else "需要迁移数据"
        )
        annotated["summary_zh"] = hint
        return annotated

    def _has_install_tts_receivers(self) -> bool:
        try:
            return int(self.receivers(SIGNAL("install_tts_requested()"))) > 0
        except Exception:
            return False

    def _resolve_tts_tier_readiness(self, readiness: dict[str, Any]) -> tuple[bool, str]:
        if readiness.get("tts_probe_blocked"):
            return False, str(readiness.get("tts_status_zh") or "需要迁移数据")
        tts_ready = bool(readiness.get("tts_ready"))
        default_status = "已就绪" if tts_ready else "尚未安装"
        tts_status_zh = str(readiness.get("tts_status_zh") or default_status)
        if self._tier_readiness_override is not None:
            _tier, override_ready, override_detail = self._tier_readiness_override
            tts_ready = bool(override_ready)
            tts_status_zh = override_detail or ("已就绪" if tts_ready else "尚未安装")
            return tts_ready, tts_status_zh
        if self._tier_ready_checker is not None:
            try:
                checked_ready, checked_detail = self._tier_ready_checker()
                tts_ready = bool(checked_ready)
                cleaned = str(checked_detail or "").strip()
                tts_status_zh = cleaned or ("已就绪" if tts_ready else "尚未安装")
            except Exception as exc:
                logger.warning("VoicePackPanel tier_ready_checker failed: %s", exc)
        return tts_ready, tts_status_zh

    def set_tier_readiness(self, tier: str, ready: bool, detail: str = "") -> None:
        """Override active TTS tier readiness so badges reflect the selected tier."""
        self._tier_readiness_override = (
            str(tier or "").strip().lower(),
            bool(ready),
            str(detail or "").strip(),
        )
        if not self._downloading:
            if self._readiness:
                self._apply_readiness(dict(self._readiness))
            else:
                self.refresh_state()

    def clear_tier_readiness(self) -> None:
        """Clear any manual tier readiness override and re-evaluate from disk/checker."""
        self._tier_readiness_override = None
        self.refresh_state()

    def set_tier_ready_checker(
        self, checker: Callable[[], tuple[bool, str]] | None
    ) -> None:
        """Attach/clear a callable returning ``(ready, status_zh)`` for the active tier."""
        self._tier_ready_checker = checker
        self.refresh_state()

    def _apply_readiness(self, readiness: dict[str, Any]) -> None:
        tts_ready, tts_status_zh = self._resolve_tts_tier_readiness(readiness)
        stt_fallback = bool(readiness.get("stt_ready") and readiness.get("vad_ready"))
        stt_ready = bool(readiness.get("stt_all_ready", stt_fallback))
        all_ready = bool(stt_ready and tts_ready)
        effective = dict(readiness)
        effective["tts_ready"] = tts_ready
        effective["tts_status_zh"] = tts_status_zh
        effective["all_ready"] = all_ready
        if self._tier_readiness_override is not None:
            effective["tts_tier"] = self._tier_readiness_override[0]
        self._readiness = effective

        blocked_main = (
            str(effective.get("hint_zh") or "").strip()
            if effective.get("tts_probe_blocked")
            else ""
        )
        blocked_hint = (
            str(effective.get("detail_zh") or blocked_main).strip()
            if effective.get("tts_probe_blocked")
            else ""
        )
        self.voice_badge.setText(f"说话声音：{tts_status_zh}")
        self.voice_badge.setToolTip(blocked_hint)
        self.hearing_badge.setText(f"听音识别：{readiness.get('stt_status_zh', '未下载')}")
        self.voice_badge.setStyleSheet(READY_BADGE_STYLE if tts_ready else MISSING_BADGE_STYLE)
        self.hearing_badge.setStyleSheet(READY_BADGE_STYLE if stt_ready else MISSING_BADGE_STYLE)

        self._action_installs_tts = False
        if self._show_badges:
            self.badges_widget.setVisible(True)
            self.voice_badge.setVisible(not self._hide_voice_badge)
            self.banner_label.setVisible(False)
            self._action_opens_settings = False
            self._recommended_focus = "" if stt_ready else "stt"
            self.action_btn.setVisible(not stt_ready)
            if not stt_ready:
                self.action_btn.setText("下载听音识别")
                self.action_btn.setToolTip(STT_BUTTON_TOOLTIP)
            self.setVisible(True)
            self._update_spacer()
            return

        self.badges_widget.setVisible(False)
        if all_ready:
            self._action_opens_settings = False
            self._recommended_focus = ""
            self.banner_label.setVisible(False)
            self.action_btn.setVisible(False)
            self.setVisible(False)
        elif stt_ready and not tts_ready:
            use_direct = self._direct_install and not self._route_to_settings
            self._action_installs_tts = use_direct
            self._action_opens_settings = not use_direct
            self._recommended_focus = "tts"
            self.banner_label.setText(blocked_main or BANNER_TTS_MISSING)
            self.banner_label.setToolTip(blocked_hint)
            self.banner_label.setVisible(True)
            self.action_btn.setText("安装说话声音")
            self.action_btn.setToolTip(
                TTS_DIRECT_INSTALL_TOOLTIP if use_direct else TTS_SETTINGS_TOOLTIP
            )
            self.action_btn.setVisible(True)
            self.setVisible(True)
        elif tts_ready and not stt_ready:
            self._action_opens_settings = self._route_to_settings
            self._recommended_focus = "stt"
            self.banner_label.setText(BANNER_STT_MISSING)
            self.banner_label.setToolTip("")
            self.banner_label.setVisible(True)
            self.action_btn.setText("下载听音识别")
            self.action_btn.setToolTip(STT_BUTTON_TOOLTIP)
            self.action_btn.setVisible(True)
            self.setVisible(True)
        elif self._route_to_settings:
            self._action_opens_settings = True
            self._recommended_focus = "both"
            self.banner_label.setText(blocked_main or BANNER_BOTH_MISSING)
            self.banner_label.setToolTip(blocked_hint)
            self.banner_label.setVisible(True)
            self.action_btn.setText("准备语音功能")
            self.action_btn.setToolTip("打开设置，准备「说话声音」和「听音识别」两个组件。")
            self.action_btn.setVisible(True)
            self.setVisible(True)
        else:
            self._action_opens_settings = False
            self._recommended_focus = "stt"
            self.banner_label.setText(blocked_main or BANNER_BOTH_MISSING)
            self.banner_label.setToolTip(blocked_hint)
            self.banner_label.setVisible(True)
            self.action_btn.setText("下载听音识别")
            self.action_btn.setToolTip(STT_BUTTON_TOOLTIP)
            self.action_btn.setVisible(True)
            self.setVisible(True)
        self._update_spacer()

    def recommended_focus(self) -> str:
        """Return the logical focus section (tts / stt / both / '')."""
        return self._recommended_focus

    def readiness(self) -> dict[str, Any]:
        """Return the most recently computed readiness snapshot."""
        return dict(self._readiness)

    def refresh_state(self) -> None:
        """Re-check local model files and update visibility/status badges."""
        if self._downloading:
            return
        tts_dir, stt_dir = self._model_dirs()
        gate = self._runtime_probe_gate(tts_dir)
        if gate.get("blocked"):
            readiness = get_ui_voice_model_readiness(tts_dir, stt_dir, probe_tts=False)
            readiness = self._annotate_blocked_readiness(readiness, gate)
        else:
            audio_cfg = self.repo.load_config().audio
            readiness = get_ui_voice_model_readiness(
                tts_dir, stt_dir, audio_config=audio_cfg
            )
        self._apply_readiness(readiness)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh_state()

    def _on_download_clicked(self) -> None:
        if self._action_installs_tts:
            if (
                self._direct_install
                and not self._route_to_settings
                and self._has_install_tts_receivers()
            ):
                self.install_tts_requested.emit()
                return
            self.open_settings_focus_requested.emit(self._recommended_focus or "tts")
            self.open_settings_requested.emit()
            return
        if self._action_opens_settings:
            self.open_settings_focus_requested.emit(self._recommended_focus or "both")
            self.open_settings_requested.emit()
            return
        if self._downloading:
            return
        tts_dir, stt_dir = self._model_dirs()
        gate = self._runtime_probe_gate(tts_dir)
        cancel_event = threading.Event()
        self._downloading = True
        self.action_btn.setVisible(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.progress_label.setText("正在准备下载听音识别组件…")
        self.progress_label.setVisible(True)
        self.progress_box.setVisible(True)
        if not self._show_badges:
            self.banner_label.setText(voice_gate_user_hint(gate) or BANNER_TEXT)
            self.banner_label.setToolTip(voice_gate_tooltip(gate))
            self.banner_label.setVisible(True)
        self._update_spacer()

        worker = _ModelDownloadWorker(
            tts_dir=str(tts_dir),
            stt_dir=str(stt_dir),
            cancel_event=cancel_event,
            probe_tts=not bool(gate.get("blocked")),
            parent=None,
        )
        _ACTIVE_MODEL_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_MODEL_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_progress)
        detail_signal = getattr(worker, "progress_detail", None)
        if detail_signal is not None:
            detail_signal.connect(self._on_progress_detail)
        worker.completed.connect(self._on_completed)
        self._worker = worker
        worker.start()

    def _on_cancel_clicked(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self.cancel_btn.setEnabled(False)
        self.progress_label.setText("正在取消下载…")
        worker.request_cancel()

    def _on_progress(
        self,
        bundle_id: str,
        label_zh: str,
        done: int,
        total: int,
        stage: str,
    ) -> None:
        del bundle_id
        if stage == "downloading":
            self.progress_bar.setRange(0, 100)
            if total > 0:
                pct = int(min(100, max(0, done * 100 // total)))
                self.progress_bar.setValue(pct)
                self.progress_label.setText(
                    f"正在下载{label_zh}… {pct}% "
                    f"({done / 1048576:.0f} / {total / 1048576:.0f} MB)"
                )
            else:
                self.progress_label.setText(f"正在下载{label_zh}…")
        elif stage == STAGE_PROBING:
            self.progress_bar.setRange(0, 0)
            if total > 0 and done > 0:
                self.progress_label.setText(f"{PROBING_STAGE_TITLE_ZH}（{done}/{total}）")
            else:
                self.progress_label.setText(PROBING_STAGE_TITLE_ZH)
        elif stage == "extracting":
            self.progress_label.setText(f"正在解压{label_zh}…")
        elif stage == "verifying":
            self.progress_label.setText(f"正在检查{label_zh}…")
        elif stage == "installing":
            self.progress_label.setText(f"正在启用{label_zh}…")
        elif stage == "done":
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_label.setText(f"{label_zh}已就绪")

    def _on_progress_detail(self, detail: object) -> None:
        if not isinstance(detail, dict):
            return
        if str(detail.get("stage") or "") != STAGE_PROBING:
            return
        message = str(detail.get("message_zh") or "").strip()
        if not message:
            return
        self.progress_bar.setRange(0, 0)
        self.progress_label.setText(message)

    def _on_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        self._downloading = False
        self._worker = None
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(True)
        self.progress_box.setVisible(False)
        tts_dir, stt_dir = self._model_dirs()
        gate = self._runtime_probe_gate(tts_dir)
        readiness = data.get("readiness") or {}
        if not readiness:
            audio_cfg = self.repo.load_config().audio
            readiness = (
                get_ui_voice_model_readiness(tts_dir, stt_dir, probe_tts=False)
                if gate.get("blocked")
                else get_ui_voice_model_readiness(
                    tts_dir, stt_dir, audio_config=audio_cfg
                )
            )
        if gate.get("blocked"):
            readiness = self._annotate_blocked_readiness(readiness, gate)
        self._apply_readiness(readiness)
        if data.get("success"):
            self.progress_bar.setVisible(False)
            self.download_finished.emit(True)
            return
        # Keep raw technical error details in logs/CLI JSON only; end users see
        # friendly plain-Chinese copy.
        message = (
            "已取消下载。" if data.get("cancelled") else FRIENDLY_FAILURE_TEXT
        )
        self.progress_label.setText(message)
        self.progress_label.setVisible(True)
        self.progress_bar.setVisible(False)
        self.progress_box.setVisible(True)
        self._update_spacer()
        self.download_finished.emit(False)

    def is_download_running(self) -> bool:
        """Return True while a model download worker is still active."""
        worker = self._worker
        if worker is None:
            return False
        try:
            return bool(worker.isRunning())
        except RuntimeError:
            return False

    def shutdown_worker(self, *, wait_ms: int = 1500) -> None:
        """Cooperatively cancel any running download (used when a dialog closes)."""
        worker = self._worker
        if worker is None:
            return
        self._downloading = False
        self._worker = None
        with contextlib.suppress(RuntimeError, TypeError):
            worker.progress.disconnect(self._on_progress)
        detail_signal = getattr(worker, "progress_detail", None)
        if detail_signal is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                detail_signal.disconnect(self._on_progress_detail)
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_completed)
        with contextlib.suppress(RuntimeError):
            worker.request_cancel()
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                if wait_ms > 0:
                    worker.wait(max(0, int(wait_ms)))
                if worker.isRunning():
                    worker.setParent(None)
                    _ACTIVE_MODEL_WORKERS.add(worker)


__all__ = [
    "BANNER_BOTH_MISSING",
    "BANNER_STT_MISSING",
    "BANNER_TTS_MISSING",
    "FRIENDLY_FAILURE_TEXT",
    "STT_BUTTON_TOOLTIP",
    "TTS_DIRECT_INSTALL_TOOLTIP",
    "TTS_SETTINGS_TOOLTIP",
    "VoicePackPanel",
    "drain_active_model_workers",
]

