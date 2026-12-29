"""Reusable Voice Library picker, multi-track Voice Mixer, and MeloTTS selector dialogs."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import inspect
import json
import math
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any

from PySide6.QtCore import QObject, QRectF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import InfoBar, InfoBarPosition, PrimaryPushButton, PushButton

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import (
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage import audio_decoder as audio_decoder_mod
from openvts_live.storage.repository import AssetRepository, BuiltinAssetError
from openvts_live.storage.voice_assets import (
    has_declared_file_tracks,
    is_valid_effective_wav,
    verify_bundle_media,
    verify_effective_denoised_media,
)
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_FEMALE_VOICE_ID,
    VoiceMixerGenderHint,
    VoiceMixerLanguage,
    VoiceMixerPreset,
    filter_voicemixer_presets,
    get_voicemixer_preset,
)
from openvts_live.tts import reference_import as reference_import_mod
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.tts.gpu_runtime import format_gpu_backend_label
from openvts_live.tts.progress import TTSProgressEvent, coerce_progress_event
from openvts_live.tts.speech_style import (
    SPEECH_STYLES,
    SpeechStyle,
    apply_speech_style,
    normalize_speech_style,
)
from openvts_live.tts.voice_features import (
    QWEN_ENGINE_FAMILY,
    FrozenFeatureError,
    compute_model_fingerprint,
    compute_recipe_digest,
    frozen_feature_path,
    frozen_features_dir,
    load_and_verify_frozen_feature,
)
from openvts_live.ui.theme import (
    CHECKABLE_BUTTON_STYLE,
    MUTED_TEXT_STYLE,
    SUBTITLE_TEXT_STYLE,
    TRACK_PALETTE,
    make_card,
)
from openvts_live.ui.wheel_guard import install_global_wheel_guard
from openvts_live.ui.widgets.confirm import ask_confirm
from openvts_live.ui.widgets.friendly_errors import friendly_error_zh
from openvts_live.ui.widgets.voice_install_dialog import (
    VOICE_TIER_NAMES_ZH,
    prompt_and_install_voice_engine,
)

logger = get_logger("ui.voice_picker")

STAGED_VOICE_ID = "__staged_voice__"
PREVIEW_BUTTON_LABELS: dict[SpeechStyle, str] = {
    "normal": "试听（正常）",
    "tongue_out": "试听（吐舌）",
    "cheek_puff": "试听（鼓嘴）",
}
_AUDIO_OPEN_ERROR_MESSAGE = (
    "无法打开音频输出设备，请检查系统默认扬声器或设置里的输出设备"
)

_PREVIEW_STAGE_LABELS_ZH: dict[str, str] = {
    "queue": "等待前一次语音合成",
    "engine": "准备语音引擎",
    "model": "加载语音模型",
    "reference": "提取参考音色特征",
    "synthesis": "合成试听音频",
    "postprocess": "后处理试听音频",
    "playback": "播放试听",
    "ending": "结束当前合成",
}
_PREVIEW_STAGE_CATEGORY: dict[str, str] = {
    "queue": "queue",
    "engine": "engine",
    "device": "engine",
    "model_load": "model",
    "model_reuse": "model",
    "model_loaded": "model",
    "reference": "reference",
    "synthesis": "synthesis",
    "postprocess": "postprocess",
    "playback": "playback",
    "ending": "ending",
}
_PREVIEW_STAGE_TIMEOUTS_XHIGH: dict[str, float] = {
    "queue": 120.0,
    "engine": 305.0,
    "model": 310.0,
    "reference": 125.0,
    "synthesis": 125.0,
    "postprocess": 60.0,
    "playback": 300.0,
}
_PREVIEW_STAGE_TIMEOUTS_STANDARD: dict[str, float] = {
    "queue": 120.0,
    "engine": 310.0,
    "model": 310.0,
    "reference": 310.0,
    "synthesis": 180.0,
    "postprocess": 60.0,
    "playback": 300.0,
}


def _preview_log_path(data_dir: str | Path | None) -> Path | None:
    if data_dir is None or not str(data_dir).strip():
        return None
    return Path(data_dir).expanduser() / "logs" / "app.log"


def _preview_stage_category(stage: str) -> str:
    key = str(stage or "").strip().lower()
    return _PREVIEW_STAGE_CATEGORY.get(key, key or "engine")


def _format_preview_device_label(tier: str, facts: Mapping[str, str]) -> str:
    backend = str(facts.get("backend") or "").strip().lower()
    device = str(facts.get("device") or "").strip()
    device_name = str(facts.get("device_name") or "").strip()
    requested = str(facts.get("requested_device") or "").strip().lower()
    warning = str(facts.get("warning") or "").strip()
    if backend in ("cuda", "rocm"):
        base = format_gpu_backend_label(backend)
        suffix = device_name or device
        return f"设备：{base}{' · ' + suffix if suffix else ''}"
    if backend == "directml":
        return "设备：DirectML"
    if backend == "cpu" or device == "cpu":
        if tier == "low" and requested in ("", "cpu") and not warning:
            return "设备：CPU（标准档，正常）"
        if warning or (requested and requested != "cpu"):
            return "设备：CPU（意外回落，速度会变慢）"
        return "设备：CPU"
    return "设备：正在检测…"


def _format_preview_cache_label(facts: Mapping[str, bool]) -> str:
    parts: list[str] = []
    if "model" in facts:
        parts.append(f"模型：{'已复用' if facts['model'] else '首次加载'}")
    if "reference" in facts:
        parts.append(f"参考音色：{'已复用' if facts['reference'] else '首次提取'}")
    if "result" in facts:
        parts.append(f"合成结果：{'缓存命中' if facts['result'] else '新合成'}")
    return f"缓存：{' · '.join(parts) if parts else '正在检查…'}"

_ACTIVE_PREVIEW_WORKERS: set[_VoicePreviewWorker] = set()
_PREVIEW_ENGINE_CACHE_LOCK = threading.Lock()


@dataclass
class _CachedPreviewEngineEntry:
    key: tuple[Any, ...]
    engine: Any
    refcount: int = 0
    retired: bool = False


_PREVIEW_ENGINE_CACHE: _CachedPreviewEngineEntry | None = None


def _close_engine_safe(engine: Any | None) -> None:
    if engine is None:
        return
    with contextlib.suppress(Exception):
        engine.close()


def _build_preview_engine_cache_key(
    *,
    audio_config: Any | None,
    models_dir: str | Path,
    speed_multiplier: float,
    hardware_report: Any | None = None,
    features_dir: str | Path | None = None,
) -> tuple[Any, ...]:
    norm_features_dir = ""
    if features_dir is not None and str(features_dir).strip():
        norm_features_dir = os.path.normcase(os.path.abspath(str(features_dir)))
    if audio_config is not None:
        tier = normalize_tts_tier(str(getattr(audio_config, "tts_tier", "low") or "low"))
        runtime_dir = str(getattr(audio_config, "tts_runtime_dir", "") or models_dir or "")
        qwen_venv = str(getattr(audio_config, "tts_qwen_venv_dir", "") or "").strip()
        device_pref = str(
            getattr(audio_config, "tts_device", "")
            or getattr(audio_config, "tts_device_mode", "")
            or ""
        )
        speed_mul = round(
            float(getattr(audio_config, "tts_speed_multiplier", speed_multiplier)), 4
        )
        language = str(getattr(audio_config, "tts_language", "") or "")
        postprocess = getattr(audio_config, "tts_postprocess", None) or {}
        pp_key = (
            tuple(sorted((str(k), bool(v)) for k, v in postprocess.items()))
            if isinstance(postprocess, Mapping)
            else ()
        )
        if isinstance(hardware_report, dict):
            best_gpu = hardware_report.get("best_gpu")
            hw_key = str(best_gpu.get("name", "")) if isinstance(best_gpu, dict) else ""
        else:
            hw_key = str(hardware_report) if hardware_report is not None else ""
        return (
            "config",
            tier,
            runtime_dir,
            qwen_venv,
            norm_features_dir,
            device_pref,
            speed_mul,
            language,
            hw_key,
            str(getattr(audio_config, "tts_qwen_model_mode", "auto") or "auto"),
            str(getattr(audio_config, "tts_qwen_speaker", "") or ""),
            str(getattr(audio_config, "tts_qwen_model_id", "") or ""),
            str(getattr(audio_config, "tts_qwen_base_model_id", "") or ""),
            getattr(audio_config, "tts_cosyvoice_fp16", None),
            pp_key,
        )
    return ("direct", "low", str(models_dir or ""), round(float(speed_multiplier), 4))


def _acquire_cached_preview_engine(
    key: tuple[Any, ...],
    factory: Callable[[], Any],
) -> _CachedPreviewEngineEntry:
    global _PREVIEW_ENGINE_CACHE
    with _PREVIEW_ENGINE_CACHE_LOCK:
        current = _PREVIEW_ENGINE_CACHE
        if current is not None and not current.retired and current.key == key:
            current.refcount += 1
            return current

    created = factory()
    to_close: Any | None = None
    with _PREVIEW_ENGINE_CACHE_LOCK:
        current = _PREVIEW_ENGINE_CACHE
        if current is not None and not current.retired and current.key == key:
            current.refcount += 1
            to_close = created
            chosen = current
        else:
            if current is not None:
                current.retired = True
                if current.refcount <= 0:
                    to_close = current.engine
            chosen = _CachedPreviewEngineEntry(key=key, engine=created, refcount=1)
            _PREVIEW_ENGINE_CACHE = chosen
    _close_engine_safe(to_close)
    return chosen


def _release_cached_preview_engine(
    entry: _CachedPreviewEngineEntry,
    *,
    invalidate: bool = False,
) -> None:
    global _PREVIEW_ENGINE_CACHE
    to_close: Any | None = None
    with _PREVIEW_ENGINE_CACHE_LOCK:
        entry.refcount = max(0, entry.refcount - 1)
        if invalidate:
            entry.retired = True
            if _PREVIEW_ENGINE_CACHE is entry:
                _PREVIEW_ENGINE_CACHE = None
        if entry.retired and entry.refcount <= 0:
            to_close = entry.engine
            entry.engine = None
    _close_engine_safe(to_close)


def invalidate_cached_preview_engine() -> None:
    """Drop any cached preview synthesizer (e.g. after install/repair or tier change)."""
    global _PREVIEW_ENGINE_CACHE
    to_close: Any | None = None
    with _PREVIEW_ENGINE_CACHE_LOCK:
        current = _PREVIEW_ENGINE_CACHE
        _PREVIEW_ENGINE_CACHE = None
        if current is not None:
            current.retired = True
            if current.refcount <= 0:
                to_close = current.engine
                current.engine = None
    _close_engine_safe(to_close)


def _split_preview_status(message: str) -> tuple[str, str]:
    """Split ``试听完成（detail）`` into plain display text and tooltip detail."""
    raw = str(message or "")
    warning_prefix = "⚠ 试听完成（"
    if raw.startswith(warning_prefix) and raw.endswith("）"):
        detail = raw[len(warning_prefix) : -1].strip()
        return "⚠ 试听完成", detail
    prefix = "试听完成（"
    if raw.startswith(prefix) and raw.endswith("）"):
        detail = raw[len(prefix) : -1].strip()
        return "试听完成", detail
    error_prefix = f"{_AUDIO_OPEN_ERROR_MESSAGE}（"
    if raw.startswith(error_prefix) and raw.endswith("）"):
        detail = raw[len(error_prefix) : -1].strip()
        return _AUDIO_OPEN_ERROR_MESSAGE, detail
    return raw, ""


def _call_synthesize_with_controls(
    engine: Any,
    text: str,
    *,
    synth_kwargs: dict[str, Any],
    cancel_check: Callable[[], bool],
    progress_callback: Callable[[str], None],
    progress_event_callback: Callable[[TTSProgressEvent], None] | None = None,
) -> Any:
    """Call ``engine.synthesize`` with optional cooperative controls when supported."""
    kwargs = dict(synth_kwargs)
    try:
        signature = inspect.signature(engine.synthesize)
    except (TypeError, ValueError):
        try:
            return engine.synthesize(
                text,
                **kwargs,
                cancel_check=cancel_check,
                progress_callback=progress_callback,
                progress_event_callback=progress_event_callback,
            )
        except TypeError:
            return engine.synthesize(text, **kwargs)

    params = signature.parameters
    accepts_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_var_kw or "cancel_check" in params:
        kwargs["cancel_check"] = cancel_check
    if accepts_var_kw or "progress_callback" in params:
        kwargs["progress_callback"] = progress_callback
    if progress_event_callback is not None and (
        accepts_var_kw or "progress_event_callback" in params
    ):
        kwargs["progress_event_callback"] = progress_event_callback
    return engine.synthesize(text, **kwargs)


def _is_cancelled_preview_result(audio: Any) -> bool:
    metadata = getattr(audio, "metadata", None)
    if isinstance(metadata, Mapping) and bool(metadata.get("cancelled")):
        return True
    return str(getattr(audio, "synthesis_mode_detail", "") or "").strip() == "已取消"


def drain_active_preview_workers(timeout_ms: int = 3000) -> int:
    """Cooperatively stop and wait for any in-flight voice preview worker threads."""
    workers: list[_VoicePreviewWorker] = []
    for worker in list(_ACTIVE_PREVIEW_WORKERS):
        try:
            if worker.isRunning():
                workers.append(worker)
            else:
                _ACTIVE_PREVIEW_WORKERS.discard(worker)
        except RuntimeError:
            _ACTIVE_PREVIEW_WORKERS.discard(worker)
    for worker in workers:
        with contextlib.suppress(RuntimeError):
            worker.request_stop()
    deadline = _monotonic() + max(0, int(timeout_ms)) / 1000.0
    for worker in workers:
        remaining_ms = max(0, int((deadline - _monotonic()) * 1000))
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                worker.wait(remaining_ms)
    remaining = 0
    for worker in list(_ACTIVE_PREVIEW_WORKERS):
        try:
            if worker.isRunning():
                remaining += 1
            else:
                _ACTIVE_PREVIEW_WORKERS.discard(worker)
        except RuntimeError:
            _ACTIVE_PREVIEW_WORKERS.discard(worker)
    return remaining


def _has_cached_melotts_chinese(runtime_dir: str | Path | None) -> bool:
    """Best-effort check for cached MeloTTS-Chinese weights in ``hf_cache``."""
    if not runtime_dir:
        return False
    hub_dir = Path(runtime_dir) / "hf_cache" / "hub"
    if not hub_dir.is_dir():
        return False
    for entry in hub_dir.iterdir():
        if not entry.is_dir():
            continue
        low = entry.name.lower()
        if "melotts" in low and "chinese" in low:
            snaps = entry / "snapshots"
            if snaps.is_dir() and any(snaps.iterdir()):
                return True
    return False


class _VoicePreviewProgressDialog(QDialog):
    """Responsive window-modal progress dialog for a single voice preview."""

    cancel_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        log_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("正在试听声音")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setModal(True)
        self.setMinimumWidth(460)
        self._started = _monotonic()
        self._elapsed_frozen: float | None = None
        self._state = "running"
        self._finished = False
        self._failure_mode = False
        self._device_facts: dict[str, str] = {}
        self._cache_facts: dict[str, bool] = {}
        self._tier_hint = ""
        self._log_path = Path(log_path).expanduser() if log_path is not None else None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)
        self.stage_label = QLabel("正在准备语音引擎…", self)
        self.stage_label.setWordWrap(True)
        self.stage_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        root.addWidget(self.stage_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(12)
        root.addWidget(self.progress_bar)

        self.elapsed_label = QLabel("已用时间：0.0 秒", self)
        self.elapsed_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.elapsed_label)
        self.device_label = QLabel("设备：正在检测…", self)
        self.device_label.setWordWrap(True)
        root.addWidget(self.device_label)
        self.cache_label = QLabel("缓存：正在检查…", self)
        self.cache_label.setWordWrap(True)
        root.addWidget(self.cache_label)

        self.warning_label = QLabel("", self)
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #b45309; font-size: 12px;")
        self.warning_label.setVisible(False)
        root.addWidget(self.warning_label)

        self.log_label = QLabel("", self)
        self.log_label.setWordWrap(True)
        self.log_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.log_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.log_label.setVisible(False)
        root.addWidget(self.log_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.open_log_btn = PushButton("打开日志文件夹", self)
        self.open_log_btn.setVisible(False)
        self.open_log_btn.clicked.connect(self._on_open_log_clicked)
        buttons.addWidget(self.open_log_btn)
        self.cancel_btn = PushButton("取消试听", self)
        self.cancel_btn.clicked.connect(self._on_action_clicked)
        buttons.addWidget(self.cancel_btn)
        root.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._update_elapsed)
        self._timer.start()

    def _update_elapsed(self) -> None:
        elapsed = (
            self._elapsed_frozen
            if self._elapsed_frozen is not None
            else max(0.0, _monotonic() - self._started)
        )
        self.elapsed_label.setText(f"已用时间：{elapsed:.1f} 秒")

    def _refresh_device_label(self) -> None:
        self.device_label.setText(
            _format_preview_device_label(self._active_tier_hint(), self._device_facts)
        )

    def _active_tier_hint(self) -> str:
        if self._tier_hint:
            return self._tier_hint
        parent = self.parent()
        getter = getattr(parent, "_preview_active_tier", None)
        return str(getter() if callable(getter) else getattr(parent, "_preview_tier_hint", ""))

    def set_tier_hint(self, tier: str) -> None:
        self._tier_hint = normalize_tts_tier(str(tier or "low"))
        self._refresh_device_label()

    def _refresh_cache_label(self) -> None:
        self.cache_label.setText(_format_preview_cache_label(self._cache_facts))

    def _show_warning(self, warning: str) -> None:
        text = str(warning or "").strip()
        if not text:
            return
        if text not in self.warning_label.text():
            existing = self.warning_label.text().strip()
            self.warning_label.setText(f"{existing}；{text}" if existing else f"⚠ {text}")
        self.warning_label.setVisible(True)
        self._device_facts["warning"] = text
        self._refresh_device_label()

    def apply_event(self, event: TTSProgressEvent | Mapping[str, Any] | str) -> None:
        if self._finished or self._failure_mode or self._state != "running":
            return
        ev = coerce_progress_event(event)
        for key, value in (
            ("backend", ev.backend),
            ("device", ev.device),
            ("device_name", ev.device_name),
            ("requested_device", ev.requested_device),
        ):
            if value:
                self._device_facts[key] = str(value)
        if self._device_facts:
            self._refresh_device_label()
        if ev.warning:
            self._show_warning(ev.warning)
        kind = str(ev.cache_kind or "").strip().lower()
        if not kind:
            stage_key = str(ev.stage or "").lower()
            if stage_key.startswith("model_"):
                kind = "model"
            elif stage_key == "reference":
                kind = "reference"
        if kind in ("model", "reference", "result") and ev.cache_hit is not None:
            self._cache_facts[kind] = bool(ev.cache_hit)
            self._refresh_cache_label()
        if ev.message:
            self.stage_label.setText(ev.message)
        if ev.progress is not None and 0.0 <= ev.progress <= 1.0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(int(round(ev.progress * 100)))
        else:
            self.progress_bar.setRange(0, 0)

    def set_status(self, message: str) -> None:
        text = str(message or "").strip()
        if text and self._state == "running" and not self._finished:
            self.stage_label.setText(text)

    def set_ending(self, message: str = "正在结束当前语音合成，请稍候…") -> None:
        if self._finished or self._failure_mode:
            return
        self._state = "ending"
        self.setWindowTitle("正在结束试听")
        self.stage_label.setText(str(message or "正在结束当前语音合成，请稍候…"))
        self.cancel_btn.setText("正在结束…")
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)

    def finish_success(self) -> None:
        self._close_after_finish()

    def finish_cancel(self) -> None:
        self._close_after_finish()

    def _close_after_finish(self) -> None:
        if self._failure_mode:
            return
        self._finished = True
        self._state = "done"
        self._timer.stop()
        self.accept()

    def show_failure(
        self,
        message: str,
        *,
        log_path: str | Path | None = None,
    ) -> None:
        if self._failure_mode:
            return
        self._failure_mode = True
        self._finished = True
        self._state = "failure"
        self._elapsed_frozen = max(0.0, _monotonic() - self._started)
        self._update_elapsed()
        self._timer.stop()
        self.setWindowTitle("试听未完成")
        self.stage_label.setText(str(message or "试听失败"))
        self.progress_bar.setVisible(False)
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)
        if log_path is not None:
            self._log_path = Path(log_path).expanduser()
        if self._log_path is not None:
            self.log_label.setText(f"日志：{self._log_path}")
            self.log_label.setVisible(True)
            self.open_log_btn.setVisible(True)
            self.open_log_btn.setToolTip(f"打开日志所在文件夹：{self._log_path.parent}")

    def force_close(self) -> None:
        self._finished = True
        self._state = "closed"
        self._timer.stop()
        self.close()

    def _request_cancel(self) -> None:
        if self._failure_mode:
            self.accept()
            return
        if self._state != "running":
            return
        self.set_ending("正在取消，正在结束当前语音合成…")
        self.cancel_requested.emit()

    def _on_action_clicked(self) -> None:
        if self._failure_mode:
            self.accept()
        else:
            self._request_cancel()

    def _on_open_log_clicked(self) -> None:
        if self._log_path is None:
            return
        parent_dir = self._log_path.parent
        target = parent_dir if parent_dir.is_dir() else parent_dir.parent
        if target.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def reject(self) -> None:  # noqa: N802
        if self._state == "running":
            self._request_cancel()
            return
        if self._state == "ending":
            return
        super().reject()

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self._state == "running":
            event.ignore()
            self._request_cancel()
            return
        if self._state == "ending":
            event.ignore()
            return
        self._timer.stop()
        super().closeEvent(event)


class _VoicePreviewWorker(QObject):
    """Non-blocking, interruptible daemon-thread worker for short voice previews."""

    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    warning_raised = Signal(str)
    install_needed = Signal(str, str)
    finished = Signal()

    def __init__(
        self,
        pack: VoicePack,
        *,
        models_dir: str | Path,
        output_device: str | None = None,
        headless: bool = False,
        speech_style: SpeechStyle = "normal",
        pitch_shift: float = 0.0,
        speed: float = 1.0,
        speed_multiplier: float = 1.2,
        silence_scale: float = 0.20,
        audio_config: Any | None = None,
        shared_engine: Any | None = None,
        hardware_report: Any | None = None,
        preview_text: str = "你好，这是当前混合声音的试听效果。",
        use_engine_cache: bool = True,
        stage_timeouts: Mapping[str, float] | None = None,
        log_path: str | Path | None = None,
        features_dir: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack = pack
        self._models_dir = models_dir
        self._features_dir = (
            Path(features_dir).expanduser() if features_dir is not None else None
        )
        self._output_device = output_device
        self._headless = headless
        self._speech_style = normalize_speech_style(speech_style)
        self._pitch_shift = float(pitch_shift)
        self._speed = float(speed)
        self._speed_multiplier = float(speed_multiplier)
        self._silence_scale = float(silence_scale)
        self._audio_config = audio_config
        self._shared_engine = shared_engine
        self._hardware_report = hardware_report
        self._preview_text = preview_text
        self._use_engine_cache = bool(use_engine_cache)
        self._stop_requested = threading.Event()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._player: Any | None = None
        self._log_path = Path(log_path).expanduser() if log_path is not None else None
        self._stage_timeout_overrides: dict[str, float] = {}
        for key, value in (stage_timeouts or {}).items():
            with contextlib.suppress(TypeError, ValueError):
                budget = float(value)
                if budget > 0.0:
                    self._stage_timeout_overrides[str(key)] = budget

        self._started_at = _monotonic()
        self._terminal = False
        self._result_emitted = False
        self._cancel_reason = ""
        self._timed_out_stage = ""
        self._timed_out_budget: float | None = None
        self._stage_lock = threading.Lock()
        self._active_stage = "engine"
        self._active_stage_started: float | None = self._started_at
        self._stage_elapsed: dict[str, float] = {}
        self._last_status = ""
        self._cache_facts: dict[str, bool] = {}
        self._device_facts: dict[str, str] = {}
        self._warnings: list[str] = []
        self._warning_set: set[str] = set()
        self._engine_name = ""
        self._active_tier = self._resolve_active_tier()
        self._stage_budgets = self._budgets_for_tier(self._active_tier)
        self._playback_budget_sec: float | None = None
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._outcome = ""
        self._error_kind = ""

    @staticmethod
    def _budgets_for_tier(tier: str) -> dict[str, float]:
        if tier == "xhigh":
            return dict(_PREVIEW_STAGE_TIMEOUTS_XHIGH)
        return dict(_PREVIEW_STAGE_TIMEOUTS_STANDARD)

    def _budget_for_stage(self, category: str) -> float | None:
        if category in self._stage_timeout_overrides:
            return self._stage_timeout_overrides[category]
        if category == "playback" and self._playback_budget_sec is not None:
            return self._playback_budget_sec
        return self._stage_budgets.get(category)

    def _set_active_tier(self, tier: str) -> None:
        normalized = normalize_tts_tier(tier or "low")
        with self._stage_lock:
            self._active_tier = normalized
            self._stage_budgets = self._budgets_for_tier(normalized)

    def start(self) -> None:
        """Start the preview worker on a background daemon thread."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_requested.clear()
            thread = threading.Thread(
                target=self._run_wrapper,
                name="openvts-voice-preview",
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def isRunning(self) -> bool:  # noqa: N802
        with self._state_lock:
            thread = self._thread
        return thread is not None and thread.is_alive()

    def wait(self, timeout_ms: int = -1) -> bool:
        with self._state_lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return True
        if thread is threading.current_thread():
            return False
        timeout_s: float | None = None if timeout_ms < 0 else max(0.0, timeout_ms / 1000.0)
        thread.join(timeout=timeout_s)
        return not thread.is_alive()

    def _run_wrapper(self) -> None:
        try:
            self.run()
        finally:
            _ACTIVE_PREVIEW_WORKERS.discard(self)
            with contextlib.suppress(RuntimeError):
                self.finished.emit()

    def _schedule_stop(self, player: Any) -> None:
        with contextlib.suppress(RuntimeError):
            asyncio.create_task(player.stop(fade_ms=0))

    def _stop_player_async(self) -> None:
        with self._state_lock:
            loop = self._loop
            player = self._player
        if loop is not None and player is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_stop, player)

    def _request_stop_internal(self, *, reason: str, message: str) -> None:
        with self._stage_lock:
            if self._terminal:
                return
            if self._cancel_reason != "timeout":
                self._cancel_reason = reason or "user"
            already = self._stop_requested.is_set()
            self._stop_requested.set()
            if not already:
                now = _monotonic()
                if self._active_stage_started is not None:
                    self._stage_elapsed[self._active_stage] = (
                        self._stage_elapsed.get(self._active_stage, 0.0)
                        + max(0.0, now - self._active_stage_started)
                    )
                self._active_stage = "ending"
                self._active_stage_started = now
        if not already:
            self._emit_event(
                TTSProgressEvent(stage="ending", message=message),
                force=True,
            )
            self._stop_player_async()

    def request_stop(self, reason: str = "user") -> None:
        """Request cooperative cancellation without closing a shared engine."""
        self._request_stop_internal(
            reason=reason,
            message="正在结束当前语音合成，请稍候…",
        )

    def _emit_status(self, message: str, *, force: bool = False) -> None:
        if self._stop_requested.is_set() and not force:
            return
        text = str(message or "").strip()
        if not text:
            return
        with self._stage_lock:
            if text == self._last_status:
                return
            self._last_status = text
        with contextlib.suppress(Exception):
            self.status_changed.emit(text)

    def _stage_category_for(self, stage: str) -> str:
        return _preview_stage_category(stage)

    def _track_event(self, event: TTSProgressEvent) -> None:
        now = _monotonic()
        category = self._stage_category_for(event.stage)
        with self._stage_lock:
            if category == "ending":
                if self._active_stage != "ending" and self._active_stage_started is not None:
                    self._stage_elapsed[self._active_stage] = (
                        self._stage_elapsed.get(self._active_stage, 0.0)
                        + max(0.0, now - self._active_stage_started)
                    )
                    self._active_stage = "ending"
                    self._active_stage_started = now
            elif (
                event.stage != "device"
                and category
                in (
                    "queue",
                    "engine",
                    "model",
                    "reference",
                    "synthesis",
                    "postprocess",
                    "playback",
                )
                and category != self._active_stage
            ):
                if self._active_stage_started is not None:
                    self._stage_elapsed[self._active_stage] = (
                        self._stage_elapsed.get(self._active_stage, 0.0)
                        + max(0.0, now - self._active_stage_started)
                    )
                self._active_stage = category
                self._active_stage_started = now
            for key, value in (
                ("backend", event.backend),
                ("device", event.device),
                ("device_name", event.device_name),
                ("requested_device", event.requested_device),
            ):
                if value:
                    self._device_facts[key] = str(value)
            kind = str(event.cache_kind or "").strip().lower()
            if not kind:
                stage_key = str(event.stage or "").lower()
                if stage_key.startswith("model_"):
                    kind = "model"
                elif stage_key == "reference":
                    kind = "reference"
            if kind in ("model", "reference", "result") and event.cache_hit is not None:
                self._cache_facts[kind] = bool(event.cache_hit)

    def _record_warning(self, warning: str) -> None:
        text = str(warning or "").strip()
        if not text or text in self._warning_set:
            return
        self._warning_set.add(text)
        self._warnings.append(text)
        logger.warning(
            "voice_preview_device_warning tier=%s backend=%s device=%s "
            "requested_device=%s detail=%s",
            self._active_tier,
            self._device_facts.get("backend", "unknown"),
            self._device_facts.get("device", "unknown"),
            self._device_facts.get("requested_device", "unknown"),
            text,
        )
        with contextlib.suppress(Exception):
            self.warning_raised.emit(text)

    def _event_fields(self) -> dict[str, str]:
        with self._stage_lock:
            facts = dict(self._device_facts)
        return {
            "backend": facts.get("backend", ""),
            "device": facts.get("device", ""),
            "device_name": facts.get("device_name", ""),
            "requested_device": facts.get("requested_device", ""),
        }

    def _emit_event(
        self,
        event: TTSProgressEvent | Mapping[str, Any] | str,
        *,
        force: bool = False,
    ) -> None:
        normalized = coerce_progress_event(event)
        if (
            self._stop_requested.is_set()
            and not force
            and normalized.stage != "ending"
            and not normalized.warning
        ):
            return
        self._track_event(normalized)
        if normalized.warning:
            self._record_warning(normalized.warning)
        with contextlib.suppress(Exception):
            self.progress_changed.emit(normalized)
        if normalized.message:
            self._emit_status(normalized.message, force=force)

    def _handle_progress_message(self, message: str) -> None:
        self._emit_event(message)

    def _absorb_audio_metadata(self, audio: Any) -> None:
        for attr in ("backend", "device", "device_name"):
            value = str(getattr(audio, attr, "") or "").strip()
            if value and attr not in self._device_facts:
                self._device_facts[attr] = value
        for warning in tuple(getattr(audio, "warnings", ()) or ()):
            self._record_warning(str(warning))
        cache_hit = getattr(audio, "cache_hit", None)
        if (
            cache_hit is not None
            and "reference" not in self._cache_facts
            and "result" not in self._cache_facts
        ):
            kind = "reference" if self._active_tier == "xhigh" else "result"
            self._cache_facts[kind] = bool(cache_hit)
        self._engine_name = str(getattr(audio, "engine_name", "") or "")

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(0.05):
            with self._stage_lock:
                if self._terminal or self._stop_requested.is_set():
                    continue
                category = self._active_stage
                started = self._active_stage_started
                budget = self._budget_for_stage(category)
            if started is None or category in ("", "ending"):
                continue
            if budget is None or budget <= 0.0:
                continue
            elapsed = _monotonic() - started
            if elapsed <= budget:
                continue
            with self._stage_lock:
                if self._terminal or self._stop_requested.is_set():
                    return
                self._cancel_reason = "timeout"
                self._timed_out_stage = category
                self._timed_out_budget = float(budget)
            label = _PREVIEW_STAGE_LABELS_ZH.get(category, category)
            self._request_stop_internal(
                reason="timeout",
                message=f"正在结束当前{label}（超过 {budget:g} 秒）…",
            )
            return

    def _start_watchdog(self) -> None:
        self._watchdog_stop.clear()
        thread = threading.Thread(
            target=self._watchdog_loop,
            name="openvts-voice-preview-watchdog",
            daemon=True,
        )
        self._watchdog_thread = thread
        thread.start()

    def _stop_watchdog(self) -> None:
        self._watchdog_stop.set()
        thread = self._watchdog_thread
        self._watchdog_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.3)

    def _freeze_stage_durations(self) -> dict[str, float]:
        now = _monotonic()
        with self._stage_lock:
            durations = dict(self._stage_elapsed)
            if self._active_stage_started is not None:
                durations[self._active_stage] = (
                    durations.get(self._active_stage, 0.0)
                    + max(0.0, now - self._active_stage_started)
                )
                self._active_stage_started = None
            return durations

    def _log_result(self, outcome: str, error_kind: str) -> None:
        elapsed_ms = max(0.0, (_monotonic() - self._started_at) * 1000.0)
        durations = self._freeze_stage_durations()
        stage_ms = {
            key: round(value * 1000.0, 1)
            for key, value in durations.items()
            if value >= 0.0
        }
        with self._stage_lock:
            device = dict(self._device_facts)
            cache = dict(self._cache_facts)
            warnings = len(self._warnings)
            timed_stage = self._timed_out_stage
            timed_budget = self._timed_out_budget
            cancel_reason = self._cancel_reason
        log_message = (
            "voice_preview_finish pid=%d outcome=%s tier=%s elapsed_ms=%.0f "
            "stage_timings_ms=%s backend=%s device=%s device_name=%s "
            "requested_device=%s cache=%s "
            "engine=%s warnings=%d error_kind=%s cancel_reason=%s "
            "timed_out_stage=%s timed_out_budget_s=%s"
        )
        args = (
            os.getpid(),
            outcome,
            self._active_tier,
            elapsed_ms,
            json.dumps(stage_ms, ensure_ascii=False, sort_keys=True),
            device.get("backend") or "unknown",
            device.get("device") or "unknown",
            device.get("device_name") or "unknown",
            device.get("requested_device") or "unknown",
            json.dumps(cache, ensure_ascii=False, sort_keys=True),
            self._engine_name or "unknown",
            warnings,
            error_kind or "none",
            cancel_reason or "none",
            timed_stage or "none",
            f"{timed_budget:g}" if timed_budget is not None else "none",
        )
        if outcome in ("failed", "timeout"):
            logger.warning(log_message, *args)
        else:
            logger.info(log_message, *args)

    def _finish_preview(
        self,
        ok: bool,
        message: str,
        *,
        outcome: str,
        error_kind: str = "",
    ) -> None:
        if self._result_emitted:
            return
        self._result_emitted = True
        self._outcome = outcome
        self._error_kind = error_kind
        self._log_result(outcome, error_kind)
        with contextlib.suppress(Exception):
            self.finished_preview.emit(ok, message)

    def _timeout_result_message(self, audio: Any) -> str:
        detail = str(getattr(audio, "synthesis_mode_detail", "") or "").strip()
        if detail and "超时" in detail:
            return detail
        label = _PREVIEW_STAGE_LABELS_ZH.get(
            self._timed_out_stage, self._timed_out_stage or "语音合成"
        )
        budget = self._timed_out_budget
        budget_text = f"超过 {budget:g} 秒" if budget is not None else "超时"
        return f"试听超时：{label}{budget_text}，已安全结束本次试听，请重试。"

    def _finish_stopped_or_timed_out(
        self,
        audio: Any,
        *,
        invalidate_before: bool,
    ) -> tuple[bool, str]:
        if self._cancel_reason == "timeout":
            message = self._timeout_result_message(audio)
            self._finish_preview(
                False,
                message,
                outcome="timeout",
                error_kind="timeout",
            )
            return True, message
        if self._stop_requested.is_set() or _is_cancelled_preview_result(audio):
            self._finish_preview(
                False,
                "试听已取消",
                outcome="cancelled",
                error_kind=self._cancel_reason or "user",
            )
            return True, "试听已取消"
        return False, ""

    def _resolve_active_tier(self, engine: Any | None = None) -> str:
        if self._audio_config is not None:
            raw = getattr(self._audio_config, "tts_tier", None)
            if raw:
                return normalize_tts_tier(str(raw))
        if engine is not None:
            cls_name = type(engine).__name__.lower()
            if "qwen" in cls_name:
                return "xhigh"
            if "cosy" in cls_name:
                return "high"
        return "low"

    @staticmethod
    def _looks_like_missing_runtime_dep(detail: str) -> bool:
        low = str(detail or "").lower()
        non_dep_markers = (
            "参考音频原件缺失",
            "已固化的声线特征",
            "固定声线版本不兼容",
            "固定声线元数据已损坏",
            "原有固定声线特征不兼容",
            "完整性校验失败",
            "frozen_feature_",
            "reference_files_missing",
        )
        if any(m in low for m in non_dep_markers):
            return False
        markers = (
            "modulenotfounderror",
            "no module named",
            "importerror",
            "未安装",
            "尚未安装",
            "未就绪",
            "缺少",
            "缺失",
            "not installed",
            "not ready",
            "missing",
        )
        return any(m in low for m in markers)

    def run(self) -> None:
        loop: asyncio.AbstractEventLoop | None = None
        engine: Any | None = None
        cached_entry: _CachedPreviewEngineEntry | None = None
        invalidate_cache_on_exit = False
        owns_engine = False
        synthesis_succeeded = False
        active_tier = self._resolve_active_tier()
        self._active_tier = active_tier
        self._stage_budgets = self._budgets_for_tier(active_tier)
        self._emit_event(
            TTSProgressEvent(stage="engine", message="正在准备语音引擎…"),
            force=True,
        )
        self._start_watchdog()
        try:
            if self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
                return

            from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
            from openvts_live.tts.factory import create_tts_engine
            from openvts_live.tts.playback import AudioPlayer
            from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

            if self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
                return

            def _create_preview_engine() -> Any:
                if self._audio_config is not None:
                    if self._hardware_report is not None:
                        return create_tts_engine(
                            self._audio_config,
                            hardware_report=self._hardware_report,
                            features_dir=self._features_dir,
                        )
                    return create_tts_engine(
                        self._audio_config,
                        features_dir=self._features_dir,
                    )
                return OpenVoiceMixerTTSEngine(
                    runtime_dir=self._models_dir,
                    speed_multiplier=self._speed_multiplier,
                )

            if self._shared_engine is not None:
                engine = self._shared_engine
                owns_engine = False
            elif self._use_engine_cache:
                cache_key = _build_preview_engine_cache_key(
                    audio_config=self._audio_config,
                    models_dir=self._models_dir,
                    speed_multiplier=self._speed_multiplier,
                    hardware_report=self._hardware_report,
                    features_dir=self._features_dir,
                )
                cached_entry = _acquire_cached_preview_engine(
                    cache_key, _create_preview_engine
                )
                engine = cached_entry.engine
                owns_engine = False
            else:
                engine = _create_preview_engine()
                owns_engine = True
            active_tier = self._resolve_active_tier(engine)
            self._set_active_tier(active_tier)
            if self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
                return

            from openvts_live.tts.qwen_tts_engine import QwenTTSEngine

            is_qwen = isinstance(engine, QwenTTSEngine)
            ready_kwargs = {"voice_profile": self._pack} if is_qwen else {}
            if not self._headless and not engine.is_real_model_ready(**ready_kwargs):
                invalidate_cache_on_exit = True
                tier_label = VOICE_TIER_NAMES_ZH.get(active_tier, "说话声音")
                reason = f"「{tier_label}」组件尚未安装或未就绪。"
                self.install_needed.emit(active_tier, reason)
                self._finish_preview(
                    False,
                    reason,
                    outcome="failed",
                    error_kind="not_ready",
                )
                return

            if (
                isinstance(engine, OpenVoiceMixerTTSEngine)
                and getattr(engine, "_engine", None) is None
                and not _has_cached_melotts_chinese(
                    getattr(engine, "runtime_dir", None) or self._models_dir
                )
            ):
                self._emit_event(
                    TTSProgressEvent(
                        stage="reference",
                        message="首次试听正在下载/加载中文语音模型（约 900 MB），请稍候 1–3 分钟…",
                    )
                )

            if self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
                return

            audio = _call_synthesize_with_controls(
                engine,
                self._preview_text,
                synth_kwargs={
                    "voice_profile": self._pack,
                    "speed": self._speed,
                    "pitch_shift": self._pitch_shift,
                },
                cancel_check=self._stop_requested.is_set,
                progress_callback=self._handle_progress_message,
                progress_event_callback=self._emit_event,
            )
            self._absorb_audio_metadata(audio)
            handled, _ = self._finish_stopped_or_timed_out(
                audio,
                invalidate_before=not synthesis_succeeded,
            )
            if handled:
                invalidate_cache_on_exit = active_tier == "xhigh" or (
                    self._cancel_reason == "timeout" and is_qwen
                )
                return
            if audio.engine_name == ENGINE_NAME_FALLBACK or audio.samples.size == 0:
                detail = (
                    audio.synthesis_mode_detail
                    or "语音模型未能正常加载，请检查语音运行时是否完整。"
                )
                queue_timeout = "等待前一次" in detail and "超时" in detail
                timed_out = "超时" in detail
                invalidate_cache_on_exit = not queue_timeout
                if self._looks_like_missing_runtime_dep(detail):
                    self.install_needed.emit(active_tier, detail)
                self._finish_preview(
                    False,
                    detail,
                    outcome="timeout" if timed_out else "failed",
                    error_kind=(
                        "queue_timeout"
                        if queue_timeout
                        else ("timeout" if timed_out else "synthesis_failed")
                    ),
                )
                return

            samples = audio.samples
            synthesis_succeeded = True
            self._emit_event(
                TTSProgressEvent(
                    stage="postprocess",
                    message="正在后处理试听音频…",
                    **self._event_fields(),
                )
            )
            if self._speech_style != "normal":
                samples = apply_speech_style(samples, audio.sample_rate, self._speech_style)
            handled, _ = self._finish_stopped_or_timed_out(
                audio,
                invalidate_before=False,
            )
            if handled:
                return

            duration_sec = float(getattr(audio, "duration_sec", 0.0) or 0.0)
            if duration_sec <= 0.0 and audio.sample_rate > 0:
                duration_sec = float(samples.size) / float(audio.sample_rate)
            self._playback_budget_sec = max(60.0, duration_sec * 2.0 + 30.0)
            self._emit_event(
                TTSProgressEvent(
                    stage="playback",
                    message="正在播放试听…",
                    **self._event_fields(),
                )
            )
            player = AudioPlayer(device=self._output_device, headless=self._headless)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            with self._state_lock:
                self._loop = loop
                self._player = player
            if self._stop_requested.is_set():
                handled, _ = self._finish_stopped_or_timed_out(
                    audio,
                    invalidate_before=False,
                )
                if handled:
                    return
            completed = loop.run_until_complete(
                player.play(samples, audio.sample_rate, realtime=not self._headless)
            )
            handled, _ = self._finish_stopped_or_timed_out(
                audio,
                invalidate_before=False,
            )
            if handled:
                return
            if not completed:
                detail = str(getattr(player, "last_error", "") or "").strip()
                message = _AUDIO_OPEN_ERROR_MESSAGE
                if detail:
                    message = f"{_AUDIO_OPEN_ERROR_MESSAGE}（{detail}）"
                self._finish_preview(
                    False,
                    message,
                    outcome="failed",
                    error_kind="audio_open",
                )
                return
            if getattr(audio, "blend_fallback_reason", ""):
                self._finish_preview(
                    True,
                    f"⚠ {audio.blend_fallback_reason}",
                    outcome="success_warning",
                    error_kind="blend_fallback",
                )
                return
            mode_detail = str(getattr(audio, "synthesis_mode_detail", "") or "")
            if self._warnings:
                warning_note = "；".join(self._warnings)
                detail = f"{mode_detail}；⚠ {warning_note}" if mode_detail else f"⚠ {warning_note}"
                message = f"⚠ 试听完成（{detail}）"
                self._finish_preview(
                    True,
                    message,
                    outcome="success_warning",
                    error_kind="device_warning",
                )
            elif mode_detail:
                self._finish_preview(
                    True,
                    f"试听完成（{mode_detail}）",
                    outcome="success",
                )
            else:
                self._finish_preview(True, "试听完成", outcome="success")
        except (ModuleNotFoundError, ImportError) as exc:
            invalidate_cache_on_exit = not synthesis_succeeded
            if self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
            else:
                logger.warning("Voice preview missing dependency: %s", exc)
                if not self._headless:
                    self.install_needed.emit(
                        active_tier, "缺少运行组件，请先安装或修复语音组件。"
                    )
                self._finish_preview(
                    False,
                    f"试听失败：{friendly_error_zh(exc)}",
                    outcome="failed",
                    error_kind="missing_dependency",
                )
        except Exception as exc:
            invalidate_cache_on_exit = not synthesis_succeeded
            if self._cancel_reason == "timeout":
                self._finish_preview(
                    False,
                    self._timeout_result_message(None),
                    outcome="timeout",
                    error_kind="timeout",
                )
            elif self._stop_requested.is_set():
                self._finish_preview(
                    False,
                    "试听已取消",
                    outcome="cancelled",
                    error_kind=self._cancel_reason or "user",
                )
            else:
                logger.warning("Voice preview failed: %s", exc)
                self._finish_preview(
                    False,
                    f"试听失败：{friendly_error_zh(exc)}",
                    outcome="failed",
                    error_kind=type(exc).__name__,
                )
        finally:
            self._stop_watchdog()
            self._terminal = True
            if cached_entry is not None:
                _release_cached_preview_engine(
                    cached_entry, invalidate=invalidate_cache_on_exit
                )
            elif engine is not None and owns_engine:
                _close_engine_safe(engine)
            with self._state_lock:
                self._player = None
                self._loop = None
            if loop is not None:
                with contextlib.suppress(Exception):
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                with contextlib.suppress(Exception):
                    loop.close()
                asyncio.set_event_loop(None)


class _RatioBarWidget(QWidget):
    """Compact horizontal bar showing proportional weights of mixer tracks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(14)
        self._segments: list[tuple[float, str]] = [
            (50.0, TRACK_PALETTE[0]),
            (50.0, TRACK_PALETTE[1]),
        ]

    def set_segments(self, segments: list[tuple[float, str]]) -> None:
        self._segments = segments
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#e5e7eb"))
        painter.drawRoundedRect(QRectF(0, 0, w, h), 6, 6)

        total = sum(max(0.0, val) for val, _ in self._segments)
        if total <= 0:
            return
        cursor = 0.0
        for idx, (val, color_hex) in enumerate(self._segments):
            if val <= 0:
                continue
            seg_w = (val / total) * w
            if idx == len(self._segments) - 1:
                seg_w = w - cursor
            painter.setBrush(QColor(color_hex))
            painter.drawRoundedRect(QRectF(cursor, 0, max(2.0, seg_w), h), 4, 4)
            cursor += seg_w


def _ensure_preview_model(parent: QWidget, audio: Any, pack: VoicePack, label: QLabel) -> bool:
    """Confirm only the model this preview routes to, before starting the worker."""
    headless = getattr(parent, "_is_headless_mode", lambda: False)
    if getattr(audio, "tts_tier", "") != "xhigh" or headless():
        return True
    from openvts_live.tts.qwen_tts_engine import QwenTTSEngine, qwen_tts_runtime_status

    venv = str(getattr(audio, "tts_qwen_venv_dir", "") or "").strip()
    repo = QwenTTSEngine.preview_model_id(audio, pack)
    status = qwen_tts_runtime_status(audio.tts_runtime_dir, venv or None, repos=(repo,))
    if status.get("external_missing"):
        label.setText(status["model_hint"])
        return False
    if status.get("ready"):
        return True
    ok, msg = prompt_and_install_voice_engine(
        parent, tier="xhigh", runtime_dir=audio.tts_runtime_dir,
        qwen_venv_dir=venv, qwen_repos=(repo,),
    )
    if ok:
        invalidate_cached_preview_engine()
    else:
        label.setText(msg or "已取消下载，素材和配比已保留。")
    return ok


def _qvariant_alive(obj: Any) -> bool:
    if obj is None:
        return False
    try:
        from shiboken6 import isValid

        return bool(isValid(obj))
    except Exception:
        return True


def _request_worker_stop(worker: Any, *, reason: str = "user") -> None:
    if worker is None:
        return
    try:
        worker.request_stop(reason=reason)
    except TypeError:
        with contextlib.suppress(Exception):
            worker.request_stop()
    except Exception:
        with contextlib.suppress(Exception):
            worker.request_stop()


def _looks_like_missing_preview_dep(message: str) -> bool:
    low = str(message or "").lower()
    return any(
        marker in low
        for marker in (
            "尚未安装",
            "未就绪",
            "未安装",
            "缺少运行",
            "not installed",
            "not ready",
        )
    )


def _preview_tooltip_with_log(
    host: Any,
    ok: bool,
    message: str,
    detail: str,
) -> str:
    if ok or str(message or "").strip() in ("试听已取消", "试听已停止"):
        return detail
    getter = getattr(host, "_preview_log_path", None)
    log_path = getter() if callable(getter) else None
    if log_path is None:
        return detail
    hint = f"日志：{log_path}"
    return f"{detail}\n{hint}" if detail else hint


def _open_preview_progress_dialog(
    host: Any,
    *,
    log_path: Path | None,
    tier_hint: str,
    on_cancel: Callable[[], None],
) -> _VoicePreviewProgressDialog:
    previous = getattr(host, "_preview_progress_dialog", None)
    if previous is not None:
        with contextlib.suppress(Exception):
            previous.force_close()
    dialog = _VoicePreviewProgressDialog(host, log_path=log_path)
    dialog.set_tier_hint(tier_hint)
    dialog.cancel_requested.connect(on_cancel)

    def _on_dialog_finished(_result: int, d: Any = dialog, h: Any = host) -> None:
        if getattr(h, "_preview_progress_dialog", None) is d:
            h._preview_progress_dialog = None

    dialog.finished.connect(_on_dialog_finished)
    host._preview_progress_dialog = dialog
    dialog.show()
    dialog.raise_()
    return dialog


class TrackVoicePickerDialog(QDialog):
    """Independent secondary modal to pick a built-in voice (7) or local audio files."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        repo: AssetRepository | None = None,
        audio_config: Any | None = None,
        models_dir: str | Path | None = None,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("添加素材声音")
        self.resize(640, 500)
        self._repo = repo
        self._audio_config = audio_config
        self._models_dir = models_dir
        self._synthesizer_provider = synthesizer_provider
        self._hardware_report = hardware_report
        self._preview_worker: _VoicePreviewWorker | None = None
        self._preview_generation = 0
        self._preview_progress_dialog: _VoicePreviewProgressDialog | None = None
        self._preview_tier_hint = "low"
        self._install_retry_attempted = False
        self._pending_install_needed: tuple[str, str] | None = None
        self._pending_retry_preview = False
        self._retrying_preview_after_install = False
        self._gender_filter: VoiceMixerGenderHint = "female"
        self._style_filter: str = "全部"
        self._lang_filter: VoiceMixerLanguage | None = None
        self._selected_entry: VoiceMixerPreset | None = None
        self._selected_files: list[str] = []
        self._result_payload: dict[str, Any] | None = None
        self._build_ui()
        self._refresh_catalog()

    def set_synthesizer_provider(self, provider: Callable[[], Any] | None) -> None:
        """Inject or clear a live synthesizer provider used for candidate auditions."""
        self._synthesizer_provider = provider

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        # Tab 1: Built-in 7 speakers
        builtin_tab = QWidget(self.tabs)
        b_layout = QVBoxLayout(builtin_tab)
        b_layout.setSpacing(8)

        lang_row = QHBoxLayout()
        self._lang_buttons: dict[str, PushButton] = {}
        for label, lang_code in (
            ("全部 (7)", None),
            ("中文 (1)", "ZH"),
            ("日语 (1)", "JP"),
            ("英文 (5)", "EN"),
        ):
            btn = PushButton(label, builtin_tab)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
            btn.setChecked(lang_code is None)
            btn.clicked.connect(lambda checked=False, lc=lang_code: self._set_lang(lc))
            self._lang_buttons[label.split(" ")[0]] = btn
            lang_row.addWidget(btn)
        lang_row.addStretch(1)
        b_layout.addLayout(lang_row)

        self.search_input = QLineEdit(builtin_tab)
        self.search_input.setPlaceholderText("搜索素材声音，例如：中文、日语、美式英语")
        self.search_input.textChanged.connect(self._refresh_catalog)
        b_layout.addWidget(self.search_input)

        self.voice_list = QListWidget(builtin_tab)
        self.voice_list.currentItemChanged.connect(self._on_voice_selection_changed)
        self.voice_list.itemDoubleClicked.connect(lambda _: self._confirm_builtin())
        b_layout.addWidget(self.voice_list, 1)

        self.tabs.addTab(builtin_tab, "内置音色")

        # Tab 2: Local audio files
        file_tab = QWidget(self.tabs)
        f_layout = QVBoxLayout(file_tab)
        f_layout.setSpacing(8)

        file_hint = QLabel(
            "选择没有背景音乐、没有杂音的清晰说话录音（每段 10–30 秒最好）。"
            "只用你自己或已获授权的录音。",
            file_tab,
        )
        file_hint.setWordWrap(True)
        file_hint.setStyleSheet(MUTED_TEXT_STYLE)
        f_layout.addWidget(file_hint)

        file_btn_row = QHBoxLayout()
        self.add_files_btn = PushButton("选择音频文件", file_tab)
        self.add_files_btn.clicked.connect(self._on_add_files)
        file_btn_row.addWidget(self.add_files_btn)

        self.remove_file_btn = PushButton("移除选中", file_tab)
        self.remove_file_btn.clicked.connect(self._on_remove_file)
        file_btn_row.addWidget(self.remove_file_btn)
        file_btn_row.addStretch(1)
        f_layout.addLayout(file_btn_row)

        self.file_list = QListWidget(file_tab)
        f_layout.addWidget(self.file_list, 1)

        self.tabs.addTab(file_tab, "来自文件")

        # Footer buttons
        footer = QHBoxLayout()
        self.preview_btn = PushButton("试听", self)
        self.preview_btn.setToolTip("先听一下当前选中的候选声音")
        self.preview_btn.clicked.connect(self._on_preview_clicked)
        footer.addWidget(self.preview_btn)

        self.preview_status_label = QLabel("", self)
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        footer.addWidget(self.preview_status_label, 1)

        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)

        self.confirm_btn = PrimaryPushButton("确定", self)
        self.confirm_btn.clicked.connect(self._on_confirm)
        footer.addWidget(self.confirm_btn)
        root.addLayout(footer)
        self.tabs.currentChanged.connect(lambda _idx: self._stop_preview_worker())

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _preview_log_path(self) -> Path | None:
        data_dir = self._repo.base_dir if self._repo is not None else None
        return _preview_log_path(data_dir)

    def _cancel_active_preview(self) -> None:
        self._stop_preview_worker(user_initiated=True)

    def _clear_inactive_preview_worker(self) -> None:
        worker = self._preview_worker
        if worker is None or worker.isRunning():
            return
        self._preview_worker = None
        self._preview_generation += 1
        self.preview_btn.setText("试听")
        dialog = self._preview_progress_dialog
        if dialog is not None and not dialog._failure_mode:
            dialog.force_close()

    def _build_preview_request(self) -> tuple[VoicePack, str] | None:
        if self.tabs.currentIndex() == 0:
            entry = self._selected_entry
            if entry is None:
                return None
            pack = VoicePack(
                id=f"preview_{entry.id}",
                name=entry.name,
                is_builtin=True,
                gender=(
                    VoiceGender.FEMALE
                    if entry.gender == "female"
                    else VoiceGender.MALE
                    if entry.gender == "male"
                    else VoiceGender.MIXED
                ),
                tracks=[
                    VoiceTrack(
                        index=0,
                        source_type=VoiceTrackSourceType.BUILTIN,
                        voice_id=entry.id,
                        weight=1.0,
                    )
                ],
            )
            sample_text = (
                entry.preview_text.strip()
                if getattr(entry, "preview_text", "")
                else "你好，这是当前候选声音的试听效果。"
            )
            return pack, sample_text

        if not self._selected_files:
            return None
        pack = VoicePack(
            id="preview_files",
            name="文件参考声音",
            is_builtin=False,
            gender=VoiceGender.MIXED,
            tracks=[
                VoiceTrack(
                    index=0,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=list(self._selected_files),
                    weight=1.0,
                )
            ],
        )
        return pack, "你好，这是当前参考录音的试听效果。"

    def _on_preview_clicked(self) -> None:
        if not self._retrying_preview_after_install:
            self._install_retry_attempted = False
        self._pending_install_needed = None
        if self._preview_worker is not None:
            if self._preview_worker.isRunning():
                dialog = self._preview_progress_dialog
                if dialog is not None and dialog.isVisible():
                    dialog.raise_()
                return
            self._clear_inactive_preview_worker()

        req = self._build_preview_request()
        if req is None:
            self.preview_status_label.setText("请先选择一个素材声音")
            self.preview_status_label.setToolTip("")
            return
        pack, preview_text = req
        if self._repo is not None:
            pack = self._repo.resolve_voice_pack_references(pack)

        audio_config = self._audio_config
        models_dir: str | Path = self._models_dir or ""
        output_device: str | None = None
        speed_multiplier = 1.0
        if audio_config is None and self._repo is not None:
            cfg = self._repo.load_config()
            audio_config = cfg.audio
        if audio_config is not None:
            models_dir = models_dir or getattr(audio_config, "tts_runtime_dir", "")
            output_device = getattr(audio_config, "output_device", None) or None
            speed_multiplier = float(getattr(audio_config, "tts_speed_multiplier", 1.0))

        if not _ensure_preview_model(self, audio_config, pack, self.preview_status_label):
            return
        shared_engine = (
            self._synthesizer_provider()
            if callable(self._synthesizer_provider)
            else None
        )
        self._preview_tier_hint = str(getattr(audio_config, "tts_tier", "low") or "low")
        log_path = self._preview_log_path()
        _open_preview_progress_dialog(
            self,
            log_path=log_path,
            tier_hint=self._preview_tier_hint,
            on_cancel=self._cancel_active_preview,
        )
        self.preview_btn.setText("停止试听")
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.preview_status_label.setText("正在准备语音引擎…")
        self.preview_status_label.setToolTip("")
        self._preview_generation += 1
        generation = self._preview_generation
        worker = _VoicePreviewWorker(
            pack,
            models_dir=models_dir,
            output_device=output_device,
            headless=self._is_headless_mode(),
            speed_multiplier=speed_multiplier,
            audio_config=audio_config,
            shared_engine=shared_engine,
            hardware_report=self._hardware_report,
            preview_text=preview_text,
            log_path=log_path,
            features_dir=(
                self._repo.frozen_features_dir() if self._repo is not None else None
            ),
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        worker.finished.connect(
            lambda w=worker, g=generation: self._on_preview_worker_finished(w, g)
        )
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
                )
            )
        progress_sig = getattr(worker, "progress_changed", None)
        if progress_sig is not None:
            progress_sig.connect(
                lambda event, w=worker, g=generation: self._on_preview_progress(
                    event, w, g
                )
            )
        warning_sig = getattr(worker, "warning_raised", None)
        if warning_sig is not None:
            warning_sig.connect(
                lambda warning, w=worker, g=generation: self._on_preview_warning(
                    warning, w, g
                )
            )
        install_sig = getattr(worker, "install_needed", None)
        if install_sig is not None:
            install_sig.connect(
                lambda tier, reason, w=worker, g=generation: self._on_preview_install_needed(
                    tier, reason, w, g
                )
            )
        worker.finished_preview.connect(
            lambda ok, message, w=worker, g=generation: self._on_preview_finished(
                ok, message, w, g
            )
        )
        self._preview_worker = worker
        worker.start()

    def _on_preview_status(
        self,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.set_status(message)

    def _on_preview_progress(
        self,
        event: Any,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_preview_warning(
        self,
        warning: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog._show_warning(warning)

    def _on_preview_install_needed(
        self,
        tier: str,
        reason: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._pending_install_needed = (normalize_tts_tier(tier), str(reason or ""))

    def _retry_preview_after_install(self) -> None:
        if not _qvariant_alive(self):
            return
        self._retrying_preview_after_install = True
        try:
            self._on_preview_clicked()
        finally:
            self._retrying_preview_after_install = False

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        pending = self._pending_install_needed
        self._pending_install_needed = None
        if (
            pending is not None
            and not self._install_retry_attempted
            and not self._is_headless_mode()
        ):
            tier, reason = pending
            self._install_retry_attempted = True
            audio_cfg = self._audio_config
            if audio_cfg is None and self._repo is not None:
                audio_cfg = self._repo.load_config().audio
            runtime_dir = str(
                getattr(audio_cfg, "tts_runtime_dir", "") or self._models_dir or ""
            )
            from openvts_live.storage import qwen_models

            install_ok, install_msg = prompt_and_install_voice_engine(
                self,
                tier=tier,
                runtime_dir=runtime_dir,
                reason=reason,
                qwen_venv_dir=str(getattr(audio_cfg, "tts_qwen_venv_dir", "") or ""),
                qwen_repos=qwen_models.configured_repos(audio_cfg),
            )
            dialog = self._preview_progress_dialog
            if install_ok:
                invalidate_cached_preview_engine()
                self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
                self.preview_status_label.setToolTip("")
                self.preview_status_label.setText("语音组件安装完成，正在开始试听…")
                self._pending_retry_preview = True
                if dialog is not None and _qvariant_alive(dialog):
                    if dialog._failure_mode:
                        dialog.force_close()
                    else:
                        dialog.finish_cancel()
                return
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setToolTip("")
            self.preview_status_label.setText(
                install_msg or "已取消安装。需要时可再次点击试听。"
            )
            if dialog is not None and _qvariant_alive(dialog):
                if dialog._failure_mode:
                    dialog.force_close()
                else:
                    dialog.finish_cancel()
            return
        display_text, tooltip_detail = _split_preview_status(message)
        self.preview_status_label.setStyleSheet(
            "color: #b45309; font-size: 12px;"
            if display_text.startswith("⚠")
            else MUTED_TEXT_STYLE
        )
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(
            _preview_tooltip_with_log(self, ok, message, tooltip_detail)
        )
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if ok:
                dialog.finish_success()
            elif message == "试听已取消" or self._looks_like_missing_preview_dep(message):
                dialog.finish_cancel()
            else:
                dialog.show_failure(message, log_path=self._preview_log_path())

    @staticmethod
    def _looks_like_missing_preview_dep(message: str) -> bool:
        low = str(message or "").lower()
        return any(
            marker in low
            for marker in ("尚未安装", "未就绪", "未安装", "缺少运行", "not installed", "not ready")
        )

    def _on_preview_worker_finished(
        self,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        preview_btn = getattr(self, "preview_btn", None)
        if preview_btn is not None:
            preview_btn.setText("试听")
        dialog = self._preview_progress_dialog
        if (
            dialog is not None
            and _qvariant_alive(dialog)
            and dialog.isVisible()
            and not dialog._failure_mode
            and dialog._state in ("running", "ending")
        ):
            dialog.force_close()
        if self._pending_retry_preview:
            self._pending_retry_preview = False
            QTimer.singleShot(0, self._retry_preview_after_install)

    def _stop_preview_worker(
        self,
        *,
        user_initiated: bool = False,
        reason: str = "user",
    ) -> None:
        worker = self._preview_worker
        self._pending_install_needed = None
        self._pending_retry_preview = False
        preview_btn = getattr(self, "preview_btn", None)
        if preview_btn is not None:
            preview_btn.setText("试听")
        if user_initiated:
            status_label = getattr(self, "preview_status_label", None)
            if status_label is not None:
                status_label.setStyleSheet(MUTED_TEXT_STYLE)
                status_label.setText("试听已停止")
                status_label.setToolTip("")
        if worker is None:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if dialog._failure_mode:
                dialog.force_close()
            else:
                dialog.set_ending("正在结束当前语音合成，请稍候…")
        _request_worker_stop(worker, reason=reason)

    def done(self, result: int) -> None:
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().done(result)

    def accept(self) -> None:  # noqa: N802
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().closeEvent(event)

    def _set_lang(self, lang: VoiceMixerLanguage | None) -> None:
        self._lang_filter = lang
        mapping = {"全部": None, "中文": "ZH", "日语": "JP", "英文": "EN"}
        for key, btn in self._lang_buttons.items():
            btn.setChecked(mapping[key] == lang)
        self._refresh_catalog()

    def _refresh_catalog(self) -> None:
        self._stop_preview_worker()
        self.voice_list.clear()
        entries = filter_voicemixer_presets(
            language=self._lang_filter,
            query=self.search_input.text(),
        )
        for entry in entries:
            item = QListWidgetItem(
                f"{entry.name}  —  {entry.description.replace('（MeloTTS ', '（')}"
            )
            item.setToolTip(f"内部编号：{entry.id}")
            item.setData(256, entry)
            self.voice_list.addItem(item)
        if entries:
            self.voice_list.setCurrentRow(0)
            self._selected_entry = entries[0]
        else:
            self._selected_entry = None

    def _on_voice_selection_changed(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._stop_preview_worker()
        if current is None:
            self._selected_entry = None
            return
        self._selected_entry = current.data(256)

    def _on_add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择参考音频",
            "",
            "音频文件 (*.wav *.mp3 *.flac *.m4a *.ogg);;所有文件 (*)",
        )
        for p in paths:
            if p not in self._selected_files:
                self._selected_files.append(p)
                self.file_list.addItem(Path(p).name)
                item = self.file_list.item(self.file_list.count() - 1)
                item.setData(256, p)

    def _on_remove_file(self) -> None:
        row = self.file_list.currentRow()
        if row < 0:
            return
        item = self.file_list.takeItem(row)
        path = item.data(256)
        if path in self._selected_files:
            self._selected_files.remove(path)

    def _confirm_builtin(self) -> None:
        if self._selected_entry is None:
            return
        self._result_payload = {
            "source_type": VoiceTrackSourceType.BUILTIN,
            "voice_id": self._selected_entry.id,
            "file_paths": [],
            "label": self._selected_entry.name,
        }
        self.accept()

    def _on_confirm(self) -> None:
        if self.tabs.currentIndex() == 0:
            if self._selected_entry is None:
                InfoBar.warning(
                    title="未选择素材声音",
                    content="请先选择一个内置声音。",
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
                return
            self._confirm_builtin()
            return

        if not self._selected_files:
            InfoBar.warning(
                title="未添加文件",
                content="请先选择至少一个音频文件。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        names = [Path(p).name for p in self._selected_files]
        label = names[0] if len(names) == 1 else f"{names[0]} 等 {len(names)} 个文件"
        self._result_payload = {
            "source_type": VoiceTrackSourceType.FILES,
            "voice_id": None,
            "file_paths": list(self._selected_files),
            "label": label,
        }
        self.accept()

    def selected_source(self) -> dict[str, Any] | None:
        return self._result_payload


_TRACK_UID_COUNTER = count(1)


_FREEZE_STAGE_LABELS_ZH: dict[str, str] = {
    "queue": "正在等待前一次语音任务完成…",
    "engine": "正在准备超高档语音引擎…",
    "model_load": "正在加载超高档基础模型…",
    "model_reuse": "正在复用已加载的超高档模型…",
    "model_loaded": "超高档模型已就绪",
    "reference": "正在提取参考音频音色特征…",
    "blend": "正在融合多轨音色特征…",
    "serialize": "正在保存并校验固定声线…",
    "done": "固定声线已保存",
}
_ACTIVE_FREEZE_WORKERS: set[_VoiceFreezeWorker] = set()


def _is_matching_qwen_freeze_engine(
    engine: Any | None,
    audio_config: Any,
    *,
    features_dir: str | Path | None = None,
) -> bool:
    if engine is None or not callable(getattr(engine, "freeze_voice_feature", None)):
        return False
    if bool(getattr(engine, "_closed", False)):
        return False
    expected_base = str(getattr(audio_config, "tts_qwen_base_model_id", "") or "").strip()
    actual_base = str(getattr(engine, "base_model_id", "") or "").strip()
    if expected_base and actual_base and expected_base != actual_base:
        return False
    expected_rt = str(getattr(audio_config, "tts_runtime_dir", "") or "").strip()
    actual_rt = getattr(engine, "runtime_dir", None)
    if expected_rt and actual_rt is not None:
        with contextlib.suppress(OSError):
            if os.path.normcase(os.path.abspath(expected_rt)) != os.path.normcase(
                os.path.abspath(str(actual_rt))
            ):
                return False
    expected_venv = str(getattr(audio_config, "tts_qwen_venv_dir", "") or "").strip()
    actual_venv = getattr(engine, "venv_dir", None)
    if expected_venv and actual_venv is not None:
        with contextlib.suppress(OSError):
            if os.path.normcase(os.path.abspath(expected_venv)) != os.path.normcase(
                os.path.abspath(str(actual_venv))
            ):
                return False
    if features_dir is not None and str(features_dir).strip():
        actual_feat = getattr(engine, "features_dir", None)
        if actual_feat is not None:
            with contextlib.suppress(OSError):
                if os.path.normcase(os.path.abspath(str(features_dir))) != os.path.normcase(
                    os.path.abspath(str(actual_feat))
                ):
                    return False
    return True


def _acquire_qwen_freeze_engine(
    audio_config: Any,
    *,
    shared_engine: Any | None = None,
    hardware_report: Any | None = None,
    features_dir: str | Path | None = None,
) -> tuple[Any, _CachedPreviewEngineEntry | None, bool]:
    """Return ``(engine, cached_entry, owns_engine)`` matching ``audio_config`` for xhigh freeze."""
    if _is_matching_qwen_freeze_engine(
        shared_engine, audio_config, features_dir=features_dir
    ):
        return shared_engine, None, False
    from openvts_live.tts.factory import create_tts_engine

    target_audio = audio_config.model_copy(update={"tts_tier": "xhigh"})
    models_dir = str(getattr(target_audio, "tts_runtime_dir", "") or "")
    speed_mul = float(getattr(target_audio, "tts_speed_multiplier", 1.0))
    cache_key = _build_preview_engine_cache_key(
        audio_config=target_audio,
        models_dir=models_dir,
        speed_multiplier=speed_mul,
        hardware_report=hardware_report,
        features_dir=features_dir,
    )

    def _create() -> Any:
        if hardware_report is not None:
            return create_tts_engine(
                target_audio,
                hardware_report=hardware_report,
                features_dir=features_dir,
            )
        return create_tts_engine(target_audio, features_dir=features_dir)

    entry = _acquire_cached_preview_engine(cache_key, _create)
    if not _is_matching_qwen_freeze_engine(
        entry.engine, target_audio, features_dir=features_dir
    ):
        _release_cached_preview_engine(entry, invalidate=False)
        engine = _create()
        return engine, None, True
    return entry.engine, entry, False


def _inspect_frozen_voice_state(
    repo: AssetRepository,
    audio_config: Any,
    pack: VoicePack,
    *,
    shared_engine: Any | None = None,
    preview_tier_override: str | None = None,
) -> dict[str, Any]:
    """Classify whether ``pack`` needs frozen voice feature extraction on xhigh."""
    from openvts_live.storage import qwen_models
    from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
    from openvts_live.tts.qwen_tts_engine import QwenTTSEngine, qwen_tts_runtime_status

    base_tier = normalize_tts_tier(str(getattr(audio_config, "tts_tier", "low") or "low"))
    eff_tier = (
        normalize_tts_tier(preview_tier_override)
        if preview_tier_override is not None and str(preview_tier_override).strip()
        else base_tier
    )
    if eff_tier != "xhigh":
        return {"status": "not_applicable", "reason": "non_xhigh"}
    if str(getattr(audio_config, "tts_qwen_model_mode", "auto") or "auto") == "custom_voice":
        return {"status": "not_applicable", "reason": "custom_voice"}

    has_declared_files = has_declared_file_tracks(pack)
    if not has_declared_files:
        return {"status": "not_applicable", "reason": "no_file_tracks"}
    frozen_ref, frozen_err = QwenTTSEngine._extract_frozen_ref(pack)

    tracks = QwenTTSEngine._extract_file_tracks(pack)
    live_recipe_digest = (
        compute_recipe_digest(tracks, denoise_version=DENOISE_ALGO_VERSION)
        if tracks
        else ""
    )
    features_dir = frozen_features_dir(repo.base_dir)

    matching_shared = (
        shared_engine if _is_matching_qwen_freeze_engine(shared_engine, audio_config) else None
    )
    target_model_ref = ""
    if (
        matching_shared is not None
        and getattr(matching_shared, "_injected_client", None) is not None
    ):
        target_model_ref = str(getattr(matching_shared, "base_model_id", "") or "")
    else:
        runtime_dir = str(getattr(audio_config, "tts_runtime_dir", "") or "")
        venv_dir = str(getattr(audio_config, "tts_qwen_venv_dir", "") or "").strip() or None
        base_model_id = (
            str(getattr(audio_config, "tts_qwen_base_model_id", "") or "").strip()
            or os.getenv("OPENVTS_QWEN_BASE_MODEL_ID")
            or qwen_models.BASE
        )
        runtime_status = qwen_tts_runtime_status(runtime_dir, venv_dir, repos=())
        folder = (
            qwen_models.find_model(Path(runtime_dir), base_model_id)
            if runtime_dir
            else None
        )
        if not runtime_status.get("ready") or folder is None:
            # If the frozen feature is already intact for this pack's recipe, keep using it.
            if frozen_ref is not None and (
                not live_recipe_digest
                or not frozen_ref.recipe_digest
                or frozen_ref.recipe_digest == live_recipe_digest
            ):
                try:
                    load_and_verify_frozen_feature(
                        frozen_feature_path(features_dir, frozen_ref.feature_id),
                        expected_engine_family=QWEN_ENGINE_FAMILY,
                    )
                    return {
                        "status": "already_frozen",
                        "recipe_digest": live_recipe_digest,
                        "feature_ref": frozen_ref,
                        "features_dir": features_dir,
                    }
                except FrozenFeatureError:
                    pass
            return {
                "status": "no_model",
                "message": (
                    "当前超高档基础克隆模型尚未安装或未就绪，已跳过固定声线提取；"
                    "安装完成后再保存或试听即可自动提取。"
                ),
                "recipe_digest": live_recipe_digest,
                "features_dir": features_dir,
            }
        target_model_ref = str(folder)

    expected_model_fp = compute_model_fingerprint(target_model_ref) if target_model_ref else ""

    if frozen_ref is not None:
        recipe_matches = (
            not live_recipe_digest
            or not frozen_ref.recipe_digest
            or frozen_ref.recipe_digest == live_recipe_digest
        )
        if recipe_matches:
            try:
                load_and_verify_frozen_feature(
                    frozen_feature_path(features_dir, frozen_ref.feature_id),
                    expected_model_fingerprint=expected_model_fp or None,
                    expected_engine_family=QWEN_ENGINE_FAMILY,
                )
                return {
                    "status": "already_frozen",
                    "recipe_digest": live_recipe_digest,
                    "model_fingerprint": expected_model_fp,
                    "feature_ref": frozen_ref,
                    "features_dir": features_dir,
                }
            except FrozenFeatureError as exc:
                if not tracks:
                    return {
                        "status": "unrecoverable_missing_files",
                        "code": exc.code,
                        "message": exc.user_message,
                        "features_dir": features_dir,
                    }
    elif frozen_err is not None and not tracks:
        return {
            "status": "unrecoverable_missing_files",
            "code": frozen_err.code,
            "message": frozen_err.user_message,
            "features_dir": features_dir,
        }

    if not tracks:
        return {
            "status": "unrecoverable_missing_files",
            "code": "reference_files_missing",
            "message": "参考音频原件缺失且未保存可用的固定声线特征，请重新导入参考音频或更换声线。",
            "features_dir": features_dir,
        }

    return {
        "status": "needs_freeze",
        "recipe_digest": live_recipe_digest,
        "model_fingerprint": expected_model_fp,
        "features_dir": features_dir,
        "tracks": tracks,
    }


class _VoiceFreezeProgressDialog(QDialog):
    """Window-modal progress dialog for extracting/saving a frozen voice feature."""

    cancel_requested = Signal()
    retry_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("固化固定声线")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setModal(True)
        self.setMinimumWidth(440)
        self._started = _monotonic()
        self._elapsed_frozen: float | None = None
        self._state = "running"
        self._failure_mode = False
        self._finished = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        self.stage_label = QLabel("正在准备固化固定声线…", self)
        self.stage_label.setWordWrap(True)
        self.stage_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        root.addWidget(self.stage_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(12)
        root.addWidget(self.progress_bar)

        self.elapsed_label = QLabel("已用时间：0.0 秒", self)
        self.elapsed_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.elapsed_label)

        self.hint_label = QLabel(
            "会优先复用当前试听提取的音色特征；取消不会覆盖已保存的声音。",
            self,
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.hint_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.retry_btn = PrimaryPushButton("重试", self)
        self.retry_btn.setVisible(False)
        self.retry_btn.clicked.connect(self._on_retry_clicked)
        buttons.addWidget(self.retry_btn)

        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        buttons.addWidget(self.cancel_btn)
        root.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._update_elapsed)
        self._timer.start()

    def _update_elapsed(self) -> None:
        elapsed = (
            self._elapsed_frozen
            if self._elapsed_frozen is not None
            else max(0.0, _monotonic() - self._started)
        )
        self.elapsed_label.setText(f"已用时间：{elapsed:.1f} 秒")

    def reset_for_retry(self) -> None:
        self._started = _monotonic()
        self._elapsed_frozen = None
        self._state = "running"
        self._failure_mode = False
        self._finished = False
        self.setWindowTitle("固化固定声线")
        self.stage_label.setText("正在重新提取并保存固定声线…")
        self.hint_label.setText(
            "会优先复用当前试听提取的音色特征；取消不会覆盖已保存的声音。"
        )
        self.progress_bar.setRange(0, 0)
        self.retry_btn.setVisible(False)
        self.cancel_btn.setText("取消")
        self.cancel_btn.setEnabled(True)
        if not self._timer.isActive():
            self._timer.start()

    def apply_event(self, event: TTSProgressEvent | Mapping[str, Any] | str) -> None:
        if self._finished or self._failure_mode or self._state != "running":
            return
        ev = coerce_progress_event(event)
        label = ev.message or _FREEZE_STAGE_LABELS_ZH.get(str(ev.stage or "").lower(), "")
        if label:
            self.stage_label.setText(label)
        if ev.progress is not None and 0.0 <= ev.progress <= 1.0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(int(round(ev.progress * 100)))
        else:
            self.progress_bar.setRange(0, 0)

    def set_ending(self, message: str = "正在取消固化，请稍候…") -> None:
        if self._finished or self._failure_mode:
            return
        self._state = "ending"
        self.stage_label.setText(message)
        self.cancel_btn.setText("正在取消…")
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)

    def show_failure(self, message: str) -> None:
        self._failure_mode = True
        self._state = "failed"
        self._elapsed_frozen = max(0.0, _monotonic() - self._started)
        self._timer.stop()
        self._update_elapsed()
        self.setWindowTitle("固化固定声线失败")
        self.stage_label.setText(str(message or "固化固定声线失败，请重试。"))
        self.hint_label.setText("未修改原有声音配置；你可以点击「重试」或「取消」。")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.retry_btn.setVisible(True)
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)

    def finish_success(self) -> None:
        if self._failure_mode:
            return
        self._finished = True
        self._state = "done"
        self._elapsed_frozen = max(0.0, _monotonic() - self._started)
        self._timer.stop()
        self.accept()

    def finish_cancel(self) -> None:
        if self._failure_mode:
            return
        self._finished = True
        self._state = "cancelled"
        self._timer.stop()
        self.reject()

    def force_close(self) -> None:
        self._finished = True
        self._timer.stop()
        super().reject()

    def _on_cancel_clicked(self) -> None:
        if self._failure_mode:
            self.force_close()
            return
        self.set_ending()
        self.cancel_requested.emit()

    def _on_retry_clicked(self) -> None:
        self.reset_for_retry()
        self.retry_requested.emit()

    def reject(self) -> None:  # noqa: N802
        if self._finished or self._failure_mode:
            self._timer.stop()
            super().reject()
            return
        if self._state == "running":
            self.set_ending()
            self.cancel_requested.emit()


class _VoiceFreezeWorker(QThread):
    """Background worker extracting or reusing preview features into ``.ovts_voice.npz``."""

    progress_changed = Signal(object)
    freeze_finished = Signal(bool, bool, object, str)  # ok, cancelled, result_dict, error_message

    def __init__(
        self,
        pack: VoicePack,
        *,
        audio_config: Any,
        features_dir: str | Path,
        shared_engine: Any | None = None,
        hardware_report: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack = pack
        self._audio_config = audio_config
        self._features_dir = Path(features_dir)
        self._shared_engine = shared_engine
        self._hardware_report = hardware_report
        self._cancelled = threading.Event()
        self._engine_lock = threading.Lock()
        self._active_engine: Any | None = None

    def request_cancel(self) -> None:
        self._cancelled.set()
        with self._engine_lock:
            engine = self._active_engine
        if engine is not None:
            soft_cancel = getattr(engine, "soft_cancel_inflight", None)
            if callable(soft_cancel):
                with contextlib.suppress(Exception):
                    soft_cancel()
                    return
            cancel_fn = getattr(engine, "cancel_inflight", None)
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()

    def run(self) -> None:
        engine: Any | None = None
        cached_entry: _CachedPreviewEngineEntry | None = None
        owns_engine = False
        try:
            if self._cancelled.is_set():
                self.freeze_finished.emit(False, True, None, "已取消固化")
                return
            self.progress_changed.emit(
                TTSProgressEvent(stage="engine", message="正在准备超高档语音引擎…")
            )
            engine, cached_entry, owns_engine = _acquire_qwen_freeze_engine(
                self._audio_config,
                shared_engine=self._shared_engine,
                hardware_report=self._hardware_report,
                features_dir=self._features_dir,
            )
            with self._engine_lock:
                self._active_engine = engine
            if self._cancelled.is_set():
                self.freeze_finished.emit(False, True, None, "已取消固化")
                return
            result = engine.freeze_voice_feature(
                self._pack,
                features_dir=self._features_dir,
                cancel_check=self._cancelled.is_set,
                progress_event_callback=self.progress_changed.emit,
            )
            if self._cancelled.is_set():
                self.freeze_finished.emit(False, True, None, "已取消固化")
                return
            self.freeze_finished.emit(True, False, dict(result or {}), "")
        except Exception as exc:
            if self._cancelled.is_set() or "cancel" in type(exc).__name__.lower():
                self.freeze_finished.emit(False, True, None, "已取消固化")
            else:
                logger.warning("Voice freeze failed: %s", exc)
                self.freeze_finished.emit(False, False, None, friendly_error_zh(exc))
        finally:
            with self._engine_lock:
                self._active_engine = None
            if cached_entry is not None:
                _release_cached_preview_engine(cached_entry, invalidate=False)
            elif engine is not None and owns_engine:
                _close_engine_safe(engine)


@dataclass
class _MixerTrackState:
    weight: int = 50
    source_type: VoiceTrackSourceType = VoiceTrackSourceType.EMPTY
    voice_id: str | None = None
    file_paths: list[str] = field(default_factory=list)
    label: str = ""
    uid: str = field(default_factory=lambda: f"track_{next(_TRACK_UID_COUNTER)}")
    denoise: bool = True
    reference_text: str = ""
    managed_media: list[dict[str, Any]] = field(default_factory=list)
    original_missing_legacy: bool = False
    partial_original_missing: bool = False
    missing_original_indices: list[int] = field(default_factory=list)
    slot_original_paths: list[str] = field(default_factory=list)
    slot_effective_paths: list[str] = field(default_factory=list)
    active_paths: list[str] = field(default_factory=list)
    import_state: str = "idle"
    import_stage: str = ""
    import_fraction: float | None = None
    import_detail: str = ""
    import_error: str = ""
    import_error_kind: str = ""
    import_error_detail: str = ""
    decoder_repair_state: str = "idle"
    decoder_repair_detail: str = ""
    decoder_repair_error: str = ""
    details_expanded: bool = False
    import_started_at: float | None = None
    import_elapsed: float = 0.0
    import_generation: int = 0
@dataclass
class _TrackImportWidgets:
    row_card: QFrame
    denoise_checkbox: QCheckBox
    status_label: QLabel
    repair_btn: PushButton
    retry_btn: PushButton
    original_btn: PushButton
    cancel_repair_btn: PushButton
    details_btn: PushButton
    details_label: QLabel


class _ReferenceImportThread(QThread):
    progress_changed = Signal(str, int, str, object, str)
    result_ready = Signal(str, int, str, object, str, str)

    def __init__(
        self,
        uid: str,
        generation: int,
        source_paths: list[str],
        cache_dir: Path,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.uid = uid
        self.generation = int(generation)
        self._source_paths = list(source_paths)
        self._cache_dir = Path(cache_dir)
        self._cancelled = threading.Event()

    def request_cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _emit_progress(self, stage: str, fraction: float | None, detail: str) -> None:
        self.progress_changed.emit(self.uid, self.generation, stage, fraction, detail)

    def run(self) -> None:
        try:
            paths = reference_import_mod.process_reference_track(
                self._source_paths,
                self._cache_dir,
                progress=self._emit_progress,
                cancelled=self._cancelled.is_set,
            )
        except InterruptedError:
            self.result_ready.emit(
                self.uid, self.generation, "cancelled", [], "已取消", ""
            )
        except audio_decoder_mod.AudioDecoderUnavailableError as exc:
            self.result_ready.emit(
                self.uid,
                self.generation,
                "decoder_missing",
                [],
                exc.user_message,
                exc.technical_detail,
            )
        except audio_decoder_mod.AudioFileDecodeError as exc:
            self.result_ready.emit(
                self.uid,
                self.generation,
                "file_error",
                [],
                exc.user_message,
                exc.technical_detail,
            )
        except Exception as exc:
            logger.warning("Reference denoise import failed for track %s: %s", self.uid, exc)
            self.result_ready.emit(
                self.uid, self.generation, "failed", [], str(exc), ""
            )
        else:
            self.result_ready.emit(
                self.uid,
                self.generation,
                "ok",
                [str(path) for path in paths],
                "",
                "",
            )


class _AudioDecoderRepairThread(QThread):
    progress_changed = Signal(str, int, str, object, str)
    result_ready = Signal(str, int, str, str, str)

    def __init__(
        self,
        uid: str,
        generation: int,
        data_root: Path,
        source_paths: tuple[str, ...],
    ) -> None:
        super().__init__(None)
        self.uid = uid
        self.generation = int(generation)
        self._data_root = Path(data_root)
        self.source_paths = tuple(str(path) for path in source_paths)
        self._cancelled = threading.Event()

    def request_cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _emit_progress(
        self, stage: str, fraction: float | None, detail: str
    ) -> None:
        self.progress_changed.emit(
            self.uid, self.generation, stage, fraction, detail
        )

    def run(self) -> None:
        outcome = "failed"
        message = "音频解码组件修复失败，请重试。"
        detail = ""
        lock_token: str | None = None
        try:
            from openvts_live.storage.storage_policy import (
                StorageError,
                acquire_operation_lock,
                release_operation_lock,
            )

            try:
                lock_token = acquire_operation_lock(
                    self._data_root,
                    "dependency_maintain",
                    info="audio_decoder",
                )
            except StorageError as exc:
                message = "当前有安装或维护任务正在进行，请完成后再试。"
                detail = str(exc)
            else:
                status = audio_decoder_mod.repair_audio_decoder(
                    self._data_root,
                    progress=self._emit_progress,
                    cancelled=self._cancelled.is_set,
                )
                if status.ready:
                    outcome = "ok"
                    message = f"PyAV {status.version}".strip()
                    detail = status.source or ""
                else:
                    message = "音频解码组件仍未就绪"
                    detail = status.error or ""
        except audio_decoder_mod.AudioDecoderRepairCancelled:
            outcome = "cancelled"
            message = "已取消修复"
        except audio_decoder_mod.AudioDecoderError as exc:
            message = exc.user_message
            detail = exc.technical_detail
        except Exception as exc:
            logger.warning(
                "Audio decoder repair failed for track %s: %s", self.uid, exc
            )
            detail = f"{type(exc).__name__}: {exc}"
        finally:
            if lock_token is not None:
                with contextlib.suppress(Exception):
                    release_operation_lock(self._data_root, lock_token)
        self.result_ready.emit(
            self.uid, self.generation, outcome, message, detail
        )


_ACTIVE_IMPORT_THREADS: set[_ReferenceImportThread] = set()
_ACTIVE_DECODER_REPAIR_THREADS: set[_AudioDecoderRepairThread] = set()


def _retain_import_thread(worker: _ReferenceImportThread) -> None:
    _ACTIVE_IMPORT_THREADS.add(worker)
    worker.finished.connect(lambda w=worker: _ACTIVE_IMPORT_THREADS.discard(w))


def _retain_decoder_repair_thread(worker: _AudioDecoderRepairThread) -> None:
    _ACTIVE_DECODER_REPAIR_THREADS.add(worker)
    worker.finished.connect(
        lambda w=worker: _ACTIVE_DECODER_REPAIR_THREADS.discard(w)
    )


def drain_active_import_threads(timeout_ms: int = 3000) -> int:
    deadline = _monotonic() + max(0, int(timeout_ms)) / 1000.0
    workers: list[Any] = [
        *_ACTIVE_IMPORT_THREADS,
        *_ACTIVE_DECODER_REPAIR_THREADS,
    ]
    for worker in workers:
        with contextlib.suppress(RuntimeError):
            worker.request_cancel()
    remaining = 0
    for worker in workers:
        remaining_ms = max(0, int((deadline - _monotonic()) * 1000))
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                worker.wait(remaining_ms)
            if worker.isRunning():
                remaining += 1
            else:
                _ACTIVE_IMPORT_THREADS.discard(worker)
                _ACTIVE_DECODER_REPAIR_THREADS.discard(worker)
    return remaining


@atexit.register
def _drain_import_threads_at_exit() -> None:
    drain_active_import_threads(3000)


_IMPORT_STAGE_LABELS_ZH: dict[str, str] = {
    "cache": "复用降噪缓存",
    "decode": "解码参考音频",
    "denoise": "降噪处理",
    "write": "写入 24kHz WAV",
    "done": "降噪完成",
}


class VoiceMixerDialog(QDialog):
    """Multi-track voice sculpting mixer dialog starting with 2 clean empty tracks."""

    zipvoice_settings_changed = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        initial_pack: VoicePack | None = None,
        data_dir: str | Path | None = None,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        install_global_wheel_guard()
        self.repo = repo
        self._data_dir = Path(data_dir) if data_dir is not None else self.repo.base_dir
        self._synthesizer_provider = synthesizer_provider
        self._hardware_report = hardware_report
        self._preview_worker: _VoicePreviewWorker | None = None
        self._preview_generation = 0
        self._preview_progress_dialog: _VoicePreviewProgressDialog | None = None
        self._preview_tier_hint = "low"
        self._pending_retry_style: SpeechStyle | None = None
        self._active_preview_style: SpeechStyle | None = None
        self._speech_style: SpeechStyle = "normal"
        self._install_retry_attempted = False
        self._last_install_needed: tuple[str, str] | None = None
        self._pending_install_needed: tuple[str, str] | None = None
        self.saved_pack: VoicePack | None = None
        self.freeze_status_message: str = ""
        self._freeze_worker: _VoiceFreezeWorker | None = None
        self._freeze_generation = 0
        self._freeze_progress_dialog: _VoiceFreezeProgressDialog | None = None
        self._pending_save_pack: VoicePack | None = None
        self._pending_save_audio: Any | None = None
        self._pending_save_provider: Callable[[], Any] | None = None
        self._pending_save_features_dir: Path | None = None
        self._initial_frozen_profiles: dict[str, dict[str, Any]] = {}
        self._editing_id: str | None = initial_pack.id if initial_pack is not None else None
        self._existing_gender: VoiceGender | None = (
            initial_pack.gender if initial_pack is not None else None
        )
        self._existing_builtin: bool = bool(initial_pack and initial_pack.is_builtin)
        self.setWindowTitle("创建声音")
        self.resize(620, 540)

        self._tracks: list[_MixerTrackState] = []
        self._track_widgets: list[tuple[QFrame, QLabel, QSlider, PushButton]] = []
        self._track_import_widgets: list[_TrackImportWidgets] = []
        self._import_threads: dict[str, _ReferenceImportThread] = {}
        self._decoder_repair_thread: _AudioDecoderRepairThread | None = None
        self._decoder_repair_busy: bool = False
        self._decoder_repair_uid: str | None = None
        self._decoder_repair_generation: int = -1
        self._decoder_repair_paths: tuple[str, ...] = ()
        self._closing = False
        self._import_timer = QTimer(self)
        self._import_timer.setInterval(150)
        self._import_timer.timeout.connect(self._on_import_timer)
        self._is_new_mix: bool = initial_pack is None
        self._name_auto_managed: bool = initial_pack is None
        self._updating_name_programmatically: bool = False
        self._initial_snapshot: tuple[
            str, tuple[tuple[str, str | None, tuple[str, ...], int, bool], ...]
        ] = ("", ())

        self._build_ui()
        if initial_pack is not None:
            self.set_pack(initial_pack)
        else:
            self._tracks = [_MixerTrackState(weight=50), _MixerTrackState(weight=50)]
            self._rebuild_track_rows()
            self._initial_snapshot = self._draft_snapshot()

    def set_synthesizer_provider(self, provider: Callable[[], Any] | None) -> None:
        """Inject or clear a live synthesizer provider used for auditions."""
        self._synthesizer_provider = provider

    def _draft_snapshot(
        self,
    ) -> tuple[str, tuple[tuple[str, str | None, tuple[str, ...], int, bool], ...]]:
        tracks_sig = tuple(
            (
                t.source_type.value,
                t.voice_id,
                tuple(t.file_paths),
                int(t.weight),
                bool(t.denoise),
            )
            for t in self._tracks
        )
        return (self.name_edit.text().strip(), tracks_sig)

    def has_unsaved_changes(self) -> bool:
        """Return True if the user changed the name, tracks, or weights since opening."""
        return self._draft_snapshot() != self._initial_snapshot

    @staticmethod
    def _short_track_display_name(track: _MixerTrackState) -> str:
        non_empty_files = [p for p in track.file_paths if p]
        if track.source_type == VoiceTrackSourceType.FILES and non_empty_files:
            if len(non_empty_files) == 1:
                return Path(non_empty_files[0]).stem
            return track.label or Path(non_empty_files[0]).stem
        raw = (track.label or "").strip()
        if raw.startswith("默认") and len(raw) > 2:
            raw = raw[2:].strip()
        return raw

    def _suggest_default_voice_name(self) -> str:
        names: list[str] = []
        for track in self._tracks:
            if track.source_type == VoiceTrackSourceType.EMPTY:
                continue
            label = self._short_track_display_name(track)
            if label and label not in names:
                names.append(label)
        if not names:
            return ""
        if len(names) == 1:
            return f"{names[0]} 混音"
        if len(names) == 2:
            return f"{names[0]} + {names[1]}"
        return f"{names[0]} + {names[1]} 等 {len(names)} 种声音"

    def _refresh_auto_voice_name(self) -> None:
        if not (self._is_new_mix and self._name_auto_managed):
            return
        suggested = self._suggest_default_voice_name()
        self._updating_name_programmatically = True
        try:
            self.name_edit.setText(suggested)
        finally:
            self._updating_name_programmatically = False

    def _on_name_edited(self, _text: str) -> None:
        if self._updating_name_programmatically:
            return
        self._name_auto_managed = False

    @staticmethod
    def _resolve_track_label(track: VoiceTrack) -> str:
        if track.source_type == VoiceTrackSourceType.BUILTIN and track.voice_id:
            entry = get_voicemixer_preset(track.voice_id)
            return entry.name if entry else track.voice_id
        if track.source_type == VoiceTrackSourceType.FILES:
            source_paths = [p for p in reference_import_mod.track_source_paths(track) if p]
            eff_paths = [p for p in (track.file_paths or ()) if p]
            display_paths = source_paths or eff_paths
            if not display_paths:
                return ""
            first = Path(display_paths[0]).name
            total_count = max(len(source_paths), len(eff_paths))
            base = first if total_count <= 1 else f"{first} 等 {total_count} 个文件"
            if getattr(track, "partial_original_missing", False):
                return f"{base}（部分缺原件）"
            return base
        return ""

    def set_pack(self, pack: VoicePack) -> None:
        """Load a voice pack (built-in or custom) into the editable mixer controls."""
        for track in self._tracks:
            track.import_generation += 1
        old_workers = list(self._import_threads.values())
        self._import_threads.clear()
        for worker in old_workers:
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
        if self._decoder_repair_thread is not None:
            with contextlib.suppress(RuntimeError):
                self._decoder_repair_thread.request_cancel()
        self._import_timer.stop()
        self._editing_id = pack.id
        self._existing_gender = pack.gender
        self._existing_builtin = bool(pack.is_builtin)
        self._initial_frozen_profiles = (
            {
                str(k): dict(v)
                for k, v in (getattr(pack, "frozen_profiles", None) or {}).items()
                if isinstance(v, Mapping)
            }
            if has_declared_file_tracks(pack)
            else {}
        )
        self._is_new_mix = False
        self._name_auto_managed = False
        self._tracks = []
        pending_auto_start: list[str] = []
        if pack.tracks:
            bundle_dir = None
            with contextlib.suppress(Exception):
                bundle_dir = self.repo.voice_bundle_dir(pack.id)

            for track in pack.tracks:
                managed_entries = [
                    dict(e)
                    for e in (getattr(track, "managed_media", None) or ())
                    if isinstance(e, dict)
                ]
                denoise = bool(track.denoise)
                orig_by_slot: dict[int, Path] = {}
                eff_by_slot: dict[int, Path] = {}
                had_invalid_eff = False
                if bundle_dir is not None and managed_entries:
                    next_orig = 0
                    next_eff = 0
                    for entry in managed_entries:
                        role = str(entry.get("role") or "effective").strip().lower()
                        raw_slot = entry.get("slot_index")
                        has_slot = (
                            isinstance(raw_slot, int)
                            and not isinstance(raw_slot, bool)
                            and raw_slot >= 0
                        )
                        if role == "original":
                            verified = verify_bundle_media(bundle_dir, entry)
                            if verified is None:
                                next_orig += 1
                                continue
                            slot = int(raw_slot) if has_slot else next_orig
                            next_orig = max(next_orig + 1, slot + 1)
                            entry["slot_index"] = slot
                            orig_by_slot[slot] = verified
                        else:
                            verified = (
                                verify_effective_denoised_media(bundle_dir, entry)
                                if denoise
                                else verify_bundle_media(bundle_dir, entry)
                            )
                            if verified is None:
                                had_invalid_eff = True
                                next_eff += 1
                                continue
                            slot = int(raw_slot) if has_slot else next_eff
                            next_eff = max(next_eff + 1, slot + 1)
                            entry["slot_index"] = slot
                            eff_by_slot[slot] = verified
                all_slots = sorted(set(orig_by_slot) | set(eff_by_slot))
                missing_indices = [
                    s for s in all_slots if s not in orig_by_slot and s in eff_by_slot
                ]
                partial_missing = bool(
                    getattr(track, "partial_original_missing", False)
                ) or bool(orig_by_slot and missing_indices)
                legacy_missing = bool(getattr(track, "original_missing_legacy", False)) or (
                    not orig_by_slot and bool(eff_by_slot)
                )
                if not missing_indices and getattr(track, "missing_original_indices", None):
                    missing_indices = [
                        int(i)
                        for i in track.missing_original_indices
                        if isinstance(i, int) and i >= 0
                    ]
                if orig_by_slot or eff_by_slot:
                    slot_orig_paths = [
                        str(orig_by_slot[s]) if s in orig_by_slot else ""
                        for s in all_slots
                    ]
                    slot_eff_paths = [
                        str(eff_by_slot[s]) if s in eff_by_slot else ""
                        for s in all_slots
                    ]
                    sources = (
                        slot_orig_paths
                        if orig_by_slot
                        else list(reference_import_mod.track_source_paths(track))
                    )
                else:
                    slot_orig_paths = []
                    slot_eff_paths = []
                    sources = reference_import_mod.track_source_paths(track)
                state = _MixerTrackState(
                    weight=max(0, min(100, int(round(track.weight * 100)))),
                    source_type=track.source_type,
                    voice_id=track.voice_id,
                    file_paths=list(sources),
                    label=self._resolve_track_label(track),
                    denoise=denoise,
                    reference_text=str(getattr(track, "reference_text", "") or ""),
                    managed_media=managed_entries,
                    original_missing_legacy=legacy_missing,
                    partial_original_missing=partial_missing,
                    missing_original_indices=list(missing_indices),
                    slot_original_paths=slot_orig_paths,
                    slot_effective_paths=slot_eff_paths,
                )
                if track.source_type == VoiceTrackSourceType.FILES:
                    eff_list = [str(eff_by_slot[s]) for s in sorted(eff_by_slot)]
                    all_eff_ready = bool(eff_list) and (
                        len(eff_list) == len(all_slots) if all_slots else True
                    ) and all(is_valid_effective_wav(p) for p in eff_list)
                    if denoise and all_eff_ready:
                        state.active_paths = eff_list
                        state.import_state = "ready"
                        if legacy_missing:
                            state.import_detail = "旧包仅含已处理音频，缺少原始录音"
                        elif partial_missing:
                            missing_disp = "、".join(
                                str(i + 1) for i in state.missing_original_indices
                            )
                            state.import_detail = (
                                f"部分原始录音缺失（第 {missing_disp} 个），"
                                "已保留有效音频，无法对缺失项重新降噪"
                            )
                        else:
                            state.import_detail = "已复用预设内参考音频"
                    elif denoise and had_invalid_eff and not orig_by_slot:
                        state.import_state = "failed"
                        state.import_error_kind = "file"
                        state.import_error = "预设内有效参考音频缺失或不是有效的 24kHz 单声道 WAV"
                        state.import_detail = "有效参考音频无效"
                    elif denoise:
                        cache_dir = reference_import_mod.cache_dir_for_repository(self.repo)
                        non_empty_sources = [s for s in sources if s]
                        active = [
                            reference_import_mod.find_cached_output(source, cache_dir)
                            for source in non_empty_sources
                        ]
                        if (
                            non_empty_sources
                            and not had_invalid_eff
                            and all(
                                item is not None and is_valid_effective_wav(item)
                                for item in active
                            )
                        ):
                            state.active_paths = [str(item) for item in active if item is not None]
                            state.import_state = "ready"
                            state.import_detail = "已复用降噪缓存"
                        elif legacy_missing and not had_invalid_eff:
                            state.import_state = "failed"
                            state.import_error_kind = "file"
                            state.import_error = "旧包仅含已处理音频且当前文件缺失或无效"
                            state.import_detail = "有效参考音频缺失"
                        elif non_empty_sources and not partial_missing:
                            if had_invalid_eff:
                                state.import_detail = "预设内有效参考音频无效或未降噪，请重新处理"
                            pending_auto_start.append(state.uid)
                        else:
                            state.import_state = "failed"
                            state.import_error_kind = "file"
                            state.import_error = "参考音频缺失或无效，无法重新降噪"
                            state.import_detail = "有效参考音频缺失"
                    else:
                        state.import_state = "disabled"
                        if partial_missing:
                            state.import_detail = (
                                "部分原始录音缺失（已改用仍存在的原件，缺失项将被跳过）"
                            )
                        else:
                            state.import_detail = (
                                "已改用预设内原始录音" if orig_by_slot else "已改用原文件"
                            )
                self._tracks.append(state)
        if not self._tracks:
            self._tracks = [
                _MixerTrackState(weight=50),
                _MixerTrackState(weight=50),
            ]
        self._updating_name_programmatically = True
        try:
            self.name_edit.setText(pack.name)
        finally:
            self._updating_name_programmatically = False
        self._rebuild_track_rows()
        self._initial_snapshot = self._draft_snapshot()
        for uid in pending_auto_start:
            QTimer.singleShot(0, lambda u=uid: self._auto_start_track_import(u))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("声音名称", self))
        self.name_edit = QLineEdit(self)
        self.name_edit.setPlaceholderText("例如：清甜晚安音（留空会根据素材声音自动命名）")
        self.name_edit.textEdited.connect(self._on_name_edited)
        name_row.addWidget(self.name_edit, 1)
        root.addLayout(name_row)

        ratio_card, ratio_layout = make_card(self, margins=(14, 10, 14, 10))
        ratio_title = QLabel("混合比例", ratio_card)
        ratio_title.setStyleSheet(MUTED_TEXT_STYLE)
        ratio_layout.addWidget(ratio_title)
        self.ratio_bar = _RatioBarWidget(ratio_card)
        ratio_layout.addWidget(self.ratio_bar)
        self.blend_tip_label = QLabel(
            "最多混合 12 种声音（12 轨）；只用你自己或已获授权的录音",
            ratio_card,
        )
        self.blend_tip_label.setToolTip(
            "底层引擎：OpenVoice V2 + MeloTTS（支持低档 CPU / 中档 GPU 加速，"
            "最多 12 轨真实声纹混合）"
        )
        self.blend_tip_label.setWordWrap(True)
        self.blend_tip_label.setStyleSheet(MUTED_TEXT_STYLE)
        ratio_layout.addWidget(self.blend_tip_label)
        root.addWidget(ratio_card)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.tracks_container = QWidget(self.scroll_area)
        self.tracks_layout = QVBoxLayout(self.tracks_container)
        self.tracks_layout.setContentsMargins(0, 0, 0, 0)
        self.tracks_layout.setSpacing(8)
        self.tracks_layout.addStretch(1)
        self.scroll_area.setWidget(self.tracks_container)
        root.addWidget(self.scroll_area, 1)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self.add_track_btn = PushButton("＋ 添加素材声音", self)
        self.add_track_btn.clicked.connect(self._on_add_track)
        add_row.addWidget(self.add_track_btn)
        add_row.addStretch(1)

        self.preview_status_label = QLabel("", self)
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.preview_status_label.setWordWrap(True)
        self.install_engine_btn = PushButton("安装 / 修复语音组件", self)
        self.install_engine_btn.setToolTip("说话声音组件还没装好，点这里直接安装（不用打开设置）")
        self.install_engine_btn.clicked.connect(self._on_inline_install_clicked)
        add_row.addWidget(self.install_engine_btn)
        from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier
        from openvts_live.ui.widgets.preflight_panel import populate_tts_tier_combo

        if self._hardware_report is None:
            self._hardware_report = probe_hardware()
        tier, _, _ = resolve_allowed_tts_tier(
            self.repo.load_config().audio.tts_tier, hardware_report=self._hardware_report
        )
        self.preview_tier_combo = QComboBox(self)
        populate_tts_tier_combo(
            self.preview_tier_combo, current_tier=tier,
            allowed_tiers=self._hardware_report.get("allowed_tiers"),
            tier_restrictions=self._hardware_report.get("tier_restrictions"),
        )
        self.preview_tier_combo.setToolTip("仅影响本窗口的试听，不改变直播档位")
        self.preview_tier_combo.currentIndexChanged.connect(self._on_preview_tier_changed)
        add_row.addWidget(QLabel("试听档位", self))
        add_row.addWidget(self.preview_tier_combo)
        root.addLayout(add_row)
        root.addWidget(self.preview_status_label)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(8)
        self._preview_buttons: dict[SpeechStyle, PushButton] = {}
        for info in SPEECH_STYLES:
            btn = PushButton(PREVIEW_BUTTON_LABELS[info.id], self)
            btn.setToolTip(info.description)
            btn.clicked.connect(
                lambda checked=False, sid=info.id: self._on_preview(sid)
            )
            preview_row.addWidget(btn)
            self._preview_buttons[info.id] = btn
        preview_row.addStretch(1)
        root.addLayout(preview_row)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)
        self.save_btn = PrimaryPushButton("保存声音", self)
        self.save_btn.clicked.connect(self._on_save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

    def track_count(self) -> int:
        return len(self._tracks)

    def track_percentages(self) -> list[str]:
        return [label.text() for _, label, _, _ in self._track_widgets]

    def _rebuild_track_rows(self) -> None:
        while self.tracks_layout.count() > 1:
            item = self.tracks_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._track_widgets.clear()
        self._track_import_widgets.clear()

        for idx, track in enumerate(self._tracks):
            color = TRACK_PALETTE[idx % len(TRACK_PALETTE)]
            row_card, row_v = make_card(self.tracks_container, margins=(12, 10, 12, 10))
            top = QHBoxLayout()
            top.setSpacing(10)

            dot = QLabel(row_card)
            dot.setFixedSize(10, 10)
            dot.setStyleSheet(f"background-color: {color}; border-radius: 5px;")
            top.addWidget(dot)

            title = QLabel(f"素材声音 {idx + 1}", row_card)
            title.setStyleSheet("font-weight: 600; color: #111827;")
            top.addWidget(title)

            source_label = QLabel(track.label or "未选择素材声音", row_card)
            source_label.setStyleSheet(
                MUTED_TEXT_STYLE if not track.label else "color: #1f2937; font-size: 12px;"
            )
            top.addWidget(source_label, 1)

            # Compact button with NO extra subtext!
            pick_btn = PushButton("＋ 添加音色" if not track.label else "更换素材声音", row_card)
            pick_btn.clicked.connect(lambda checked=False, i=idx: self._on_pick_track_voice(i))
            top.addWidget(pick_btn)

            if len(self._tracks) > 1:
                remove_btn = PushButton("移除", row_card)
                remove_btn.clicked.connect(lambda checked=False, i=idx: self._on_remove_track(i))
                top.addWidget(remove_btn)
            row_v.addLayout(top)

            denoise_row = QHBoxLayout()
            denoise_row.setSpacing(8)
            denoise_checkbox = QCheckBox("降噪（推荐）", row_card)
            denoise_checkbox.setToolTip(
                "导入时在后台解码为 24kHz 单声道 WAV 并降低背景杂音；"
                "取消勾选将直接使用原始文件"
            )
            denoise_checkbox.setChecked(bool(track.denoise))
            denoise_checkbox.toggled.connect(
                lambda checked, u=track.uid: self._on_track_denoise_toggled(u, checked)
            )
            denoise_row.addWidget(denoise_checkbox)

            denoise_status = QLabel("", row_card)
            denoise_status.setStyleSheet(MUTED_TEXT_STYLE)
            denoise_status.setWordWrap(True)
            denoise_row.addWidget(denoise_status, 1)

            repair_btn = PushButton("修复解码组件", row_card)
            repair_btn.setToolTip(
                "仅在主程序环境安装 AAC/M4A 音频解码组件（不下载语音模型）；"
                "修复成功后会自动重试当前导入。"
            )
            repair_btn.clicked.connect(
                lambda checked=False, u=track.uid: self._on_track_repair_decoder_clicked(u)
            )
            denoise_row.addWidget(repair_btn)

            retry_btn = PushButton("重试", row_card)
            retry_btn.clicked.connect(
                lambda checked=False, u=track.uid: self._on_track_retry_clicked(u)
            )
            denoise_row.addWidget(retry_btn)

            original_btn = PushButton("使用原文件", row_card)
            original_btn.clicked.connect(
                lambda checked=False, u=track.uid: self._on_track_use_original_clicked(u)
            )
            denoise_row.addWidget(original_btn)

            cancel_repair_btn = PushButton("取消修复", row_card)
            cancel_repair_btn.clicked.connect(
                lambda checked=False, u=track.uid: self._on_track_cancel_decoder_repair_clicked(u)
            )
            denoise_row.addWidget(cancel_repair_btn)

            details_btn = PushButton("技术详情", row_card)
            details_btn.clicked.connect(
                lambda checked=False, u=track.uid: self._on_track_details_toggled(u)
            )
            denoise_row.addWidget(details_btn)
            row_v.addLayout(denoise_row)

            details_label = QLabel("", row_card)
            details_label.setWordWrap(True)
            details_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            details_label.setStyleSheet(MUTED_TEXT_STYLE)
            details_label.setVisible(False)
            row_v.addWidget(details_label)

            bottom = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal, row_card)
            slider.setRange(0, 100)
            slider.setValue(track.weight)
            slider.valueChanged.connect(lambda val, i=idx: self._on_weight_changed(i, val))
            bottom.addWidget(slider, 1)

            pct_label = QLabel("", row_card)
            pct_label.setFixedWidth(64)
            pct_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            pct_label.setStyleSheet("color: #374151; font-weight: 600;")
            bottom.addWidget(pct_label)
            row_v.addLayout(bottom)

            self.tracks_layout.insertWidget(idx, row_card)
            self._track_widgets.append((row_card, pct_label, slider, pick_btn))
            self._track_import_widgets.append(
                _TrackImportWidgets(
                    row_card=row_card,
                    denoise_checkbox=denoise_checkbox,
                    status_label=denoise_status,
                    repair_btn=repair_btn,
                    retry_btn=retry_btn,
                    original_btn=original_btn,
                    cancel_repair_btn=cancel_repair_btn,
                    details_btn=details_btn,
                    details_label=details_label,
                )
            )

        self._update_ratios()
        self._refresh_install_engine_btn()
        for track in self._tracks:
            self._refresh_track_import_ui(track.uid)

    def _update_ratios(self) -> None:
        total = sum(t.weight for t in self._tracks)
        segments: list[tuple[float, str]] = []
        for idx, (track, (_, pct_label, _, _)) in enumerate(
            zip(self._tracks, self._track_widgets, strict=False)
        ):
            pct = int(round((track.weight / total) * 100)) if total > 0 else 0
            pct_label.setText(f"占 {pct}%")
            segments.append((float(track.weight), TRACK_PALETTE[idx % len(TRACK_PALETTE)]))
        self.ratio_bar.set_segments(segments)

    def _on_weight_changed(self, index: int, value: int) -> None:
        if 0 <= index < len(self._tracks):
            self._tracks[index].weight = value
            self._update_ratios()

    def _on_add_track(self) -> None:
        self._tracks.append(_MixerTrackState(weight=50))
        self._rebuild_track_rows()

    def _reset_preview_buttons(self) -> None:
        self._active_preview_style = None
        for style_id, button in self._preview_buttons.items():
            button.setText(PREVIEW_BUTTON_LABELS[style_id])
            button.setEnabled(True)

    def _on_remove_track(self, index: int) -> None:
        if len(self._tracks) <= 1:
            return
        removed = self._tracks.pop(index)
        self._cancel_track_import(removed.uid)
        self._rebuild_track_rows()
        self._refresh_auto_voice_name()

    def _cache_dir(self) -> Path:
        return reference_import_mod.cache_dir_for_repository(self.repo)

    def _find_track(self, uid: str) -> tuple[int, _MixerTrackState] | None:
        for index, track in enumerate(self._tracks):
            if track.uid == uid:
                return index, track
        return None

    def _effective_paths_for_track(self, track: _MixerTrackState) -> list[str]:
        if track.source_type == VoiceTrackSourceType.FILES and track.denoise:
            active = [p for p in track.active_paths if p]
            if not active:
                return []
            if not (track.original_missing_legacy or track.partial_original_missing):
                expected = [p for p in track.file_paths if p]
                if len(active) != len(expected):
                    return []
            if all(is_valid_effective_wav(path) for path in active):
                return list(active)
            return []
        return [p for p in track.file_paths if p]

    def _validate_denoise_ready_for_action(self, *, action_label: str) -> str | None:
        skip_zero_weight = action_label in ("试听", "固化")
        for idx, track in enumerate(self._tracks, start=1):
            if track.source_type != VoiceTrackSourceType.FILES or not track.denoise:
                continue
            if skip_zero_weight and float(track.weight) <= 0.0:
                continue
            if track.import_state == "running":
                return (
                    f"素材声音 {idx} 正在降噪处理中，请等待完成后再{action_label}，"
                    "或取消勾选「降噪」改用原始文件。"
                )
            if track.import_state == "failed":
                return (
                    f"素材声音 {idx} 降噪未成功，请点击「重试」或「使用原文件」后再{action_label}。"
                )
            if track.import_state != "ready" or not self._effective_paths_for_track(track):
                return (
                    f"素材声音 {idx} 已开启降噪但尚未生成有效的 24kHz 单声道 WAV，"
                    f"请完成降噪或改用原始文件后再{action_label}。"
                )
        return None

    def _cancel_track_import(self, uid: str) -> None:
        found = self._find_track(uid)
        if found is not None:
            _, track = found
            track.import_generation += 1
        worker = self._import_threads.pop(uid, None)
        if worker is not None:
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
        if self._decoder_repair_uid == uid and self._decoder_repair_thread is not None:
            with contextlib.suppress(RuntimeError):
                self._decoder_repair_thread.request_cancel()

    def _update_import_timer(self) -> None:
        if self._closing:
            self._import_timer.stop()
            return
        if any(track.import_state == "running" for track in self._tracks):
            if not self._import_timer.isActive():
                self._import_timer.start()
        else:
            self._import_timer.stop()

    def _start_track_import(self, uid: str) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if (
            track.source_type != VoiceTrackSourceType.FILES
            or not track.denoise
            or not track.file_paths
        ):
            return
        if self._decoder_repair_uid == uid and self._decoder_repair_thread is not None:
            with contextlib.suppress(RuntimeError):
                self._decoder_repair_thread.request_cancel()
            self._decoder_repair_thread = None
            self._decoder_repair_uid = None
            self._decoder_repair_generation = -1
            self._decoder_repair_paths = ()
        old_worker = self._import_threads.pop(uid, None)
        if old_worker is not None:
            with contextlib.suppress(RuntimeError):
                old_worker.request_cancel()
        track.import_generation += 1
        generation = track.import_generation
        track.import_state = "running"
        track.import_stage = "decode"
        track.import_fraction = None
        track.import_detail = "正在准备参考音频降噪…"
        track.import_error = ""
        track.import_error_kind = ""
        track.import_error_detail = ""
        track.decoder_repair_state = "idle"
        track.decoder_repair_detail = ""
        track.decoder_repair_error = ""
        track.details_expanded = False
        track.import_started_at = _monotonic()
        track.import_elapsed = 0.0
        track.active_paths = []
        source_paths = [p for p in track.file_paths if p]
        if not source_paths:
            return
        worker = _ReferenceImportThread(
            uid,
            generation,
            source_paths,
            self._cache_dir(),
            parent=None,
        )
        worker.progress_changed.connect(self._on_track_import_progress)
        worker.result_ready.connect(self._on_track_import_result)
        self._import_threads[uid] = worker
        _retain_import_thread(worker)
        worker.start()
        if not self._import_timer.isActive():
            self._import_timer.start()
        self._refresh_track_import_ui(uid)

    def _auto_start_track_import(self, uid: str) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if (
            track.source_type == VoiceTrackSourceType.FILES
            and track.denoise
            and track.file_paths
            and not track.active_paths
            and track.import_state in ("idle", "ready")
        ):
            self._start_track_import(uid)

    def _on_track_import_progress(
        self,
        uid: str,
        generation: int,
        stage: str,
        fraction: Any,
        detail: str,
    ) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if generation != track.import_generation or not track.denoise:
            return
        if track.import_state != "running":
            track.import_state = "running"
            if track.import_started_at is None:
                track.import_started_at = _monotonic()
        track.import_stage = str(stage or "")
        if fraction is None:
            track.import_fraction = None
        else:
            try:
                track.import_fraction = max(0.0, min(1.0, float(fraction)))
            except (TypeError, ValueError):
                track.import_fraction = None
        track.import_detail = str(
            detail or _IMPORT_STAGE_LABELS_ZH.get(track.import_stage, "正在处理")
        )
        if track.import_started_at is not None:
            track.import_elapsed = max(0.0, _monotonic() - track.import_started_at)
        self._refresh_track_import_ui(uid)

    def _on_track_import_result(
        self,
        uid: str,
        generation: int,
        outcome: str,
        paths: Any,
        message: str,
        detail: str = "",
    ) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if generation != track.import_generation:
            return
        worker = self._import_threads.get(uid)
        if worker is not None and worker.generation == generation:
            self._import_threads.pop(uid, None)
        if track.import_started_at is not None:
            track.import_elapsed = max(0.0, _monotonic() - track.import_started_at)
        if outcome == "ok":
            resolved = [str(path) for path in (paths or []) if path]
            if (
                track.denoise
                and track.source_type == VoiceTrackSourceType.FILES
                and resolved
                and all(is_valid_effective_wav(path) for path in resolved)
            ):
                track.active_paths = resolved
                track.import_state = "ready"
                track.import_stage = "done"
                track.import_fraction = 1.0
                ready_text = "已降噪就绪（24kHz 单声道 WAV）"
                if track.import_elapsed >= 0.1:
                    ready_text = f"{ready_text} · 已用 {track.import_elapsed:.1f} 秒"
                track.import_detail = ready_text
                track.import_error = ""
                track.import_error_kind = ""
                track.import_error_detail = ""
                track.decoder_repair_state = "idle"
                track.decoder_repair_detail = ""
                track.decoder_repair_error = ""
                track.details_expanded = False
            elif track.denoise and track.source_type == VoiceTrackSourceType.FILES:
                track.active_paths = []
                track.import_state = "failed"
                track.import_error = "降噪输出不是有效的 24kHz 单声道 PCM16 WAV"
                track.import_error_kind = "other"
                track.import_detail = "降噪失败"
            else:
                track.active_paths = []
                track.import_state = "idle"
        elif outcome == "cancelled":
            track.active_paths = []
            track.import_fraction = None
            track.import_stage = ""
            track.import_error_kind = ""
            track.import_error_detail = ""
            track.decoder_repair_state = "idle"
            track.decoder_repair_detail = ""
            track.decoder_repair_error = ""
            track.details_expanded = False
            if track.denoise:
                track.import_state = "idle"
                track.import_detail = "降噪已取消"
            else:
                track.import_state = "disabled"
                track.import_detail = "已改用原文件（不降噪）"
        else:
            track.active_paths = []
            track.import_state = "failed"
            track.import_error = str(message or "处理失败")
            track.import_error_detail = str(detail or "")
            track.import_fraction = None
            track.import_stage = ""
            track.decoder_repair_state = "idle"
            track.decoder_repair_detail = ""
            track.decoder_repair_error = ""
            track.details_expanded = False
            if outcome == "decoder_missing":
                track.import_error_kind = "decoder"
                track.import_detail = "缺少音频解码组件"
            elif outcome == "file_error":
                track.import_error_kind = "file"
                track.import_detail = "无法读取音频文件"
            else:
                track.import_error_kind = "other"
                track.import_detail = "降噪失败"
        track.import_started_at = None
        self._refresh_track_import_ui(uid)
        self._update_import_timer()

    def _repair_is_active(self) -> bool:
        return bool(self._decoder_repair_busy or self._decoder_repair_thread is not None)

    def _refresh_all_track_import_uis(self) -> None:
        for track in self._tracks:
            self._refresh_track_import_ui(track.uid)

    def _on_track_repair_decoder_clicked(self, uid: str) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        if self._repair_is_active():
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if (
            track.source_type != VoiceTrackSourceType.FILES
            or not track.denoise
            or not track.file_paths
            or track.import_state == "running"
            or track.decoder_repair_state == "running"
            or track.import_error_kind != "decoder"
        ):
            return
        generation = track.import_generation
        paths = tuple(track.file_paths)
        track.decoder_repair_state = "running"
        track.decoder_repair_detail = "正在检查音频解码组件…"
        track.decoder_repair_error = ""
        track.details_expanded = False
        self._decoder_repair_busy = True
        worker = _AudioDecoderRepairThread(
            uid,
            generation,
            self._data_dir,
            paths,
        )
        worker.progress_changed.connect(self._on_decoder_repair_progress)
        worker.result_ready.connect(self._on_decoder_repair_result)
        self._decoder_repair_thread = worker
        self._decoder_repair_uid = uid
        self._decoder_repair_generation = generation
        self._decoder_repair_paths = paths
        _retain_decoder_repair_thread(worker)
        worker.start()
        self._refresh_all_track_import_uis()

    def _on_track_cancel_decoder_repair_clicked(self, uid: str) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        if self._decoder_repair_uid != uid or self._decoder_repair_thread is None:
            return
        with contextlib.suppress(RuntimeError):
            self._decoder_repair_thread.request_cancel()
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if track.decoder_repair_state == "running":
            track.decoder_repair_detail = "正在取消音频解码组件修复…"
            self._refresh_track_import_ui(uid)

    def _on_decoder_repair_progress(
        self,
        uid: str,
        generation: int,
        stage: str,
        fraction: Any,
        detail: str,
    ) -> None:
        del stage, fraction
        if self._closing or not _qvariant_alive(self):
            return
        if (
            uid != self._decoder_repair_uid
            or generation != self._decoder_repair_generation
        ):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if generation != track.import_generation or not track.denoise:
            return
        if track.decoder_repair_state != "running":
            return
        track.decoder_repair_detail = str(detail or "正在修复音频解码组件…")
        self._refresh_track_import_ui(uid)

    def _on_track_details_toggled(self, uid: str) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if not track.import_error_detail:
            return
        track.details_expanded = not track.details_expanded
        self._refresh_track_import_ui(uid)

    def _on_decoder_repair_result(
        self,
        uid: str,
        generation: int,
        outcome: str,
        message: str,
        detail: str,
    ) -> None:
        is_current = (
            self._decoder_repair_uid == uid
            and self._decoder_repair_generation == generation
        )
        source_paths = self._decoder_repair_paths if is_current else ()
        self._decoder_repair_busy = False
        if is_current:
            self._decoder_repair_thread = None
            self._decoder_repair_uid = None
            self._decoder_repair_generation = -1
            self._decoder_repair_paths = ()
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            self._refresh_all_track_import_uis()
            return
        _, track = found
        if (
            not is_current
            or generation != track.import_generation
            or not track.denoise
            or track.source_type != VoiceTrackSourceType.FILES
            or tuple(track.file_paths) != source_paths
            or track.decoder_repair_state != "running"
        ):
            self._refresh_all_track_import_uis()
            return
        if outcome == "ok":
            track.decoder_repair_state = "idle"
            track.decoder_repair_detail = ""
            track.decoder_repair_error = ""
            track.import_error_kind = ""
            track.import_error_detail = ""
            track.details_expanded = False
            with contextlib.suppress(Exception):
                audio_decoder_mod.clear_decoder_import_cache()
            self._refresh_all_track_import_uis()
            self._start_track_import(uid)
            return
        track.decoder_repair_state = "idle"
        track.decoder_repair_detail = ""
        track.import_state = "failed"
        track.import_error_kind = "decoder"
        track.import_started_at = None
        if outcome == "cancelled":
            track.import_detail = "已取消修复音频解码组件"
        else:
            track.decoder_repair_error = str(message or "音频解码组件修复失败")
            if detail:
                track.import_error_detail = str(detail)
            track.import_detail = "音频解码组件修复失败"
        track.details_expanded = False
        self._refresh_all_track_import_uis()

    def _on_track_denoise_toggled(self, uid: str, checked: bool) -> None:
        if self._closing or not _qvariant_alive(self):
            return
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        checked = bool(checked)
        if not checked:
            self._cancel_track_import(uid)
            track.denoise = False
            track.active_paths = []
            track.import_stage = ""
            track.import_fraction = None
            track.import_error = ""
            track.import_error_kind = ""
            track.import_error_detail = ""
            track.decoder_repair_state = "idle"
            track.decoder_repair_detail = ""
            track.decoder_repair_error = ""
            track.details_expanded = False
            track.import_started_at = None
            if track.source_type == VoiceTrackSourceType.FILES:
                track.import_state = "disabled"
                if track.partial_original_missing:
                    track.import_detail = (
                        "部分原始录音缺失（已改用仍存在的原件，缺失项将被跳过）"
                    )
                else:
                    track.import_detail = "已改用原文件（不降噪）"
            else:
                track.import_state = "idle"
                track.import_detail = ""
            self._refresh_track_import_ui(uid)
            self._update_import_timer()
            return
        track.denoise = True
        track.import_error = ""
        track.import_error_kind = ""
        track.import_error_detail = ""
        track.decoder_repair_error = ""
        track.details_expanded = False
        if track.source_type == VoiceTrackSourceType.FILES and (
            track.file_paths or track.slot_effective_paths
        ):
            if track.original_missing_legacy:
                valid_eff = [
                    p for p in track.slot_effective_paths if p and is_valid_effective_wav(p)
                ]
                if valid_eff:
                    track.active_paths = valid_eff
                    track.import_state = "ready"
                else:
                    track.active_paths = []
                    track.import_state = "failed"
                    track.import_error_kind = "file"
                    track.import_error = "旧包仅含已处理音频且当前文件缺失或无效"
                track.import_detail = "旧包仅含已处理音频，缺少原始录音，未重复降噪"
                self._refresh_track_import_ui(uid)
            elif track.partial_original_missing:
                valid_eff = [
                    p for p in track.slot_effective_paths if p and is_valid_effective_wav(p)
                ]
                if valid_eff:
                    track.active_paths = valid_eff
                    track.import_state = "ready"
                    missing_disp = "、".join(
                        str(i + 1) for i in track.missing_original_indices
                    )
                    track.import_detail = (
                        f"部分原始录音缺失（第 {missing_disp} 个），"
                        "已保留现有有效音频；缺失项无法重新降噪"
                    )
                else:
                    track.active_paths = []
                    track.import_state = "failed"
                    track.import_error_kind = "file"
                    track.import_error = "部分原始录音缺失且无可用有效音频"
                    track.import_detail = "有效参考音频缺失"
                self._refresh_track_import_ui(uid)
            else:
                self._start_track_import(uid)
        else:
            track.import_state = "idle"
            self._refresh_track_import_ui(uid)

    def _set_track_denoise(self, uid: str, checked: bool) -> None:
        found = self._find_track(uid)
        if found is None:
            return
        index, _ = found
        if index < len(self._track_import_widgets):
            checkbox = self._track_import_widgets[index].denoise_checkbox
            checkbox.blockSignals(True)
            checkbox.setChecked(bool(checked))
            checkbox.blockSignals(False)
        self._on_track_denoise_toggled(uid, checked)

    def _on_track_retry_clicked(self, uid: str) -> None:
        found = self._find_track(uid)
        if found is None:
            return
        _, track = found
        if track.decoder_repair_state == "running":
            return
        if not track.denoise:
            self._set_track_denoise(uid, True)
            return
        self._start_track_import(uid)

    def _on_track_use_original_clicked(self, uid: str) -> None:
        self._set_track_denoise(uid, False)

    def _on_import_timer(self) -> None:
        if self._closing or not _qvariant_alive(self):
            self._import_timer.stop()
            return
        now = _monotonic()
        running = False
        for track in self._tracks:
            if track.import_state != "running":
                continue
            running = True
            if track.import_started_at is not None:
                track.import_elapsed = max(0.0, now - track.import_started_at)
            self._refresh_track_import_ui(track.uid)
        if not running:
            self._import_timer.stop()

    def _refresh_track_import_ui(self, uid: str) -> None:
        found = self._find_track(uid)
        if found is None:
            return
        index, track = found
        if index >= len(self._track_import_widgets):
            return
        widgets = self._track_import_widgets[index]
        is_files = track.source_type == VoiceTrackSourceType.FILES
        widgets.denoise_checkbox.setVisible(is_files)
        widgets.denoise_checkbox.setEnabled(is_files)
        widgets.denoise_checkbox.blockSignals(True)
        widgets.denoise_checkbox.setChecked(bool(track.denoise))
        widgets.denoise_checkbox.blockSignals(False)

        status_text = ""
        status_tooltip = ""
        status_style = MUTED_TEXT_STYLE
        show_repair = False
        show_retry = False
        show_original = False
        show_cancel_repair = False
        show_details = False
        details_text = ""
        repairing = is_files and track.denoise and track.decoder_repair_state == "running"
        if is_files:
            if not track.denoise:
                status_text = track.import_detail or "已改用原文件（不降噪）"
            elif repairing:
                status_text = track.decoder_repair_detail or "正在修复音频解码组件…"
                status_tooltip = status_text
                status_style = "color: #b45309;"
                show_cancel_repair = True
                show_original = True
            elif track.import_state == "running":
                detail = track.import_detail or _IMPORT_STAGE_LABELS_ZH.get(
                    track.import_stage, "正在处理"
                )
                if track.import_fraction is not None:
                    percent = int(round(track.import_fraction * 100.0))
                    status_text = (
                        f"{detail} · {percent}% · 已用 {track.import_elapsed:.1f} 秒"
                    )
                else:
                    status_text = f"{detail} · 忙碌中 · 已用 {track.import_elapsed:.1f} 秒"
            elif track.import_state == "ready":
                status_text = track.import_detail or "已降噪就绪（24kHz 单声道 WAV）"
                status_style = "color: #166534;"
            elif track.import_state == "failed":
                status_style = "color: #b45309;"
                show_retry = bool(track.denoise)
                show_original = bool(track.denoise)
                details_text = track.import_error_detail
                kind = track.import_error_kind
                if kind == "decoder":
                    if track.decoder_repair_error:
                        status_text = f"音频解码组件修复失败：{track.decoder_repair_error}"
                    else:
                        status_text = (
                            "缺少音频解码组件，无法导入 AAC/M4A；"
                            "点击「修复解码组件」后可自动重试。"
                        )
                    show_repair = bool(track.denoise)
                    show_details = bool(details_text)
                elif kind == "file":
                    status_text = track.import_error or (
                        "无法读取该音频文件，请确认文件完整或改用 WAV。"
                    )
                    show_details = bool(details_text)
                else:
                    status_text = f"降噪失败：{track.import_error or '未知错误'}"
                    show_details = bool(details_text)
                status_tooltip = details_text or status_text
            else:
                status_text = track.import_detail or "待处理"
                if track.import_detail == "降噪已取消":
                    show_retry = bool(track.denoise)
                    show_original = bool(track.denoise)
        widgets.status_label.setText(status_text)
        widgets.status_label.setToolTip(status_tooltip)
        widgets.status_label.setStyleSheet(status_style)
        widgets.status_label.setVisible(is_files and bool(status_text))
        repair_blocked = self._repair_is_active()
        widgets.repair_btn.setVisible(is_files and show_repair and not repairing)
        widgets.repair_btn.setEnabled(not repair_blocked)
        widgets.repair_btn.setToolTip(
            "正在修复另一条素材的音频解码组件，请稍候…"
            if repair_blocked
            else "仅在主程序环境安装 AAC/M4A 音频解码组件（不下载语音模型）；"
            "修复成功后会自动重试当前导入。"
        )
        widgets.retry_btn.setVisible(is_files and show_retry and not repairing)
        widgets.original_btn.setVisible(is_files and show_original)
        widgets.cancel_repair_btn.setVisible(is_files and show_cancel_repair)
        widgets.cancel_repair_btn.setEnabled(show_cancel_repair)
        widgets.details_btn.setVisible(is_files and show_details and not repairing)
        widgets.details_btn.setText("收起详情" if track.details_expanded else "技术详情")
        widgets.details_label.setText(details_text)
        widgets.details_label.setVisible(
            is_files and show_details and not repairing and track.details_expanded
        )

    def _shutdown_import_tasks(self) -> None:
        self._closing = True
        self._import_timer.stop()
        workers = list(self._import_threads.values())
        self._import_threads.clear()
        repair_worker = self._decoder_repair_thread
        self._decoder_repair_busy = False
        self._decoder_repair_thread = None
        self._decoder_repair_uid = None
        self._decoder_repair_generation = -1
        self._decoder_repair_paths = ()
        if repair_worker is not None:
            with contextlib.suppress(RuntimeError):
                repair_worker.request_cancel()
        for track in self._tracks:
            track.import_generation += 1
            track.import_started_at = None
            if track.import_state == "running":
                track.import_state = "idle" if track.denoise else "disabled"
            if track.decoder_repair_state == "running":
                track.decoder_repair_state = "idle"
                track.decoder_repair_detail = ""
        for worker in workers:
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()

    def _on_preview_tier_changed(self, _index: int) -> None:
        self._stop_preview_worker(reason="tier_change")
        self._last_install_needed = None
        self._install_retry_attempted = False
        self._refresh_install_engine_btn()
        self.preview_status_label.setText("仅切换试听档位，直播设置保持不变。")
        self.preview_status_label.setToolTip("")

    def _preview_audio(self) -> tuple[Any, Callable[[], Any] | None]:
        audio = self.repo.load_config().audio
        tier = self.preview_tier_combo.currentData()
        if tier == audio.tts_tier:
            return audio, self._synthesizer_provider
        return audio.model_copy(update={"tts_tier": tier}), None

    def _on_pick_track_voice(self, index: int) -> None:
        audio, provider = self._preview_audio()
        dialog = TrackVoicePickerDialog(
            self,
            repo=self.repo,
            audio_config=audio,
            models_dir=audio.tts_runtime_dir,
            synthesizer_provider=provider,
            hardware_report=self._hardware_report,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_source()
        if chosen is None:
            return
        track = self._tracks[index]
        self._cancel_track_import(track.uid)
        track.source_type = chosen["source_type"]
        track.voice_id = chosen["voice_id"]
        track.file_paths = list(chosen["file_paths"])
        track.active_paths = []
        track.managed_media = []
        track.original_missing_legacy = False
        track.partial_original_missing = False
        track.missing_original_indices = []
        track.slot_original_paths = []
        track.slot_effective_paths = []
        track.denoise = True
        track.import_state = "idle"
        track.import_stage = ""
        track.import_fraction = None
        track.import_detail = ""
        track.import_error = ""
        track.import_error_kind = ""
        track.import_error_detail = ""
        track.decoder_repair_state = "idle"
        track.decoder_repair_detail = ""
        track.decoder_repair_error = ""
        track.details_expanded = False
        track.import_started_at = None
        track.import_elapsed = 0.0
        track.label = chosen["label"]
        self._rebuild_track_rows()
        self._refresh_auto_voice_name()
        if track.source_type == VoiceTrackSourceType.FILES and track.file_paths:
            self._start_track_import(track.uid)

    def _infer_gender(self, tracks: list[VoiceTrack]) -> VoiceGender:
        genders: set[str] = set()
        for t in tracks:
            if t.source_type == VoiceTrackSourceType.BUILTIN and t.voice_id:
                preset = get_voicemixer_preset(t.voice_id)
                if preset is not None and preset.gender in ("female", "male"):
                    genders.add(preset.gender)
                else:
                    genders.add("mixed")
        if genders == {"female"}:
            return VoiceGender.FEMALE
        if genders == {"male"}:
            return VoiceGender.MALE
        return VoiceGender.MIXED

    def _build_pack_from_state(self, *, voice_id: str, name: str) -> VoicePack | None:
        configured = [t for t in self._tracks if t.source_type != VoiceTrackSourceType.EMPTY]
        if not configured:
            return None

        total = sum(t.weight for t in configured)
        model_tracks: list[VoiceTrack] = []
        for idx, t in enumerate(self._tracks):
            norm_weight = (
                (t.weight / total)
                if (total > 0 and t.source_type != VoiceTrackSourceType.EMPTY)
                else (t.weight / 100.0)
            )
            if t.source_type == VoiceTrackSourceType.FILES:
                original_paths = list(t.slot_original_paths or t.file_paths)
                effective_paths = self._effective_paths_for_track(t)
                denoise_enabled = bool(t.denoise)
                kept_media = [
                    dict(e)
                    for e in (t.managed_media or ())
                    if isinstance(e, dict)
                    and (
                        denoise_enabled
                        or str(e.get("role") or "effective").lower() == "original"
                    )
                ]
                legacy_missing = bool(t.original_missing_legacy)
                partial_missing = bool(t.partial_original_missing)
                missing_indices = list(t.missing_original_indices)
            else:
                original_paths = []
                effective_paths = list(t.file_paths)
                denoise_enabled = True
                kept_media = []
                legacy_missing = False
                partial_missing = False
                missing_indices = []
            model_tracks.append(
                VoiceTrack(
                    index=idx,
                    source_type=t.source_type,
                    voice_id=t.voice_id,
                    file_paths=effective_paths,
                    original_file_paths=original_paths,
                    weight=round(max(0.0, min(2.0, norm_weight)), 4),
                    reference_text=str(t.reference_text or ""),
                    denoise=denoise_enabled,
                    managed_media=kept_media,
                    original_missing_legacy=legacy_missing,
                    partial_original_missing=partial_missing,
                    missing_original_indices=missing_indices,
                )
            )

        frozen_profiles = (
            {str(k): dict(v) for k, v in self._initial_frozen_profiles.items()}
            if has_declared_file_tracks(model_tracks)
            else {}
        )
        return VoicePack(
            id=voice_id,
            name=name,
            is_builtin=self._existing_builtin,
            gender=(
                self._existing_gender
                if self._existing_gender is not None
                else self._infer_gender(model_tracks)
            ),
            tracks=model_tracks,
            frozen_profiles=frozen_profiles,
        )

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _preview_log_path(self) -> Path | None:
        return _preview_log_path(self._data_dir)

    def _cancel_active_preview(self) -> None:
        self._stop_preview_worker(user_initiated=True)

    def _clear_inactive_preview_worker(self) -> None:
        worker = self._preview_worker
        if worker is None or worker.isRunning():
            return
        self._preview_worker = None
        self._preview_generation += 1
        self._reset_preview_buttons()
        dialog = self._preview_progress_dialog
        if dialog is not None and not dialog._failure_mode:
            dialog.force_close()

    def _on_preview(
        self,
        speech_style: SpeechStyle = "normal",
        *,
        _is_retry: bool = False,
    ) -> None:
        target_style = normalize_speech_style(speech_style)
        if not _is_retry:
            self._install_retry_attempted = False
        self._pending_install_needed = None
        if self._preview_worker is not None:
            if self._preview_worker.isRunning():
                dialog = self._preview_progress_dialog
                if dialog is not None and dialog.isVisible():
                    dialog.raise_()
                return
            self._clear_inactive_preview_worker()

        denoise_err = self._validate_denoise_ready_for_action(action_label="试听")
        if denoise_err:
            self.preview_status_label.setStyleSheet("color: #b45309; font-size: 12px;")
            self.preview_status_label.setText(denoise_err)
            self.preview_status_label.setToolTip("")
            return
        pack = self._build_pack_from_state(
            voice_id=self._editing_id or "preview_voice",
            name=self.name_edit.text().strip() or "试听声音",
        )
        if pack is None:
            self.preview_status_label.setText("请先在至少一个素材声音里添加声音")
            self.preview_status_label.setToolTip("")
            return
        pack = self.repo.resolve_voice_pack_references(pack)

        audio, provider = self._preview_audio()
        if not _ensure_preview_model(self, audio, pack, self.preview_status_label):
            return
        self._refresh_install_engine_btn()
        headless = self._is_headless_mode()
        self._preview_tier_hint = str(getattr(audio, "tts_tier", "low") or "low")
        log_path = self._preview_log_path()
        _open_preview_progress_dialog(
            self,
            log_path=log_path,
            tier_hint=self._preview_tier_hint,
            on_cancel=self._cancel_active_preview,
        )
        self._speech_style = target_style
        self._reset_preview_buttons()
        self._active_preview_style = target_style
        self._preview_buttons[target_style].setText("停止试听")
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.preview_status_label.setText("正在准备语音引擎…")
        self.preview_status_label.setToolTip("")
        self._preview_generation += 1
        generation = self._preview_generation
        shared_engine = (
            provider()
            if callable(provider)
            else None
        )
        worker = _VoicePreviewWorker(
            pack,
            models_dir=audio.tts_runtime_dir,
            output_device=audio.output_device or None,
            headless=headless,
            speech_style=target_style,
            speed_multiplier=float(getattr(audio, "tts_speed_multiplier", 1.0)),
            audio_config=audio,
            shared_engine=shared_engine,
            hardware_report=self._hardware_report,
            log_path=log_path,
            features_dir=frozen_features_dir(self._data_dir),
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        worker.finished.connect(
            lambda w=worker, g=generation: self._on_preview_worker_finished(w, g)
        )
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
                )
            )
        progress_sig = getattr(worker, "progress_changed", None)
        if progress_sig is not None:
            progress_sig.connect(
                lambda event, w=worker, g=generation: self._on_preview_progress(
                    event, w, g
                )
            )
        warning_sig = getattr(worker, "warning_raised", None)
        if warning_sig is not None:
            warning_sig.connect(
                lambda warning, w=worker, g=generation: self._on_preview_warning(
                    warning, w, g
                )
            )
        install_sig = getattr(worker, "install_needed", None)
        if install_sig is not None:
            install_sig.connect(
                lambda tier, reason, w=worker, g=generation: self._on_preview_install_needed(
                    tier, reason, w, g
                )
            )
        worker.finished_preview.connect(
            lambda ok, message, w=worker, g=generation: self._on_preview_finished(
                ok, message, w, g
            )
        )
        self._preview_worker = worker
        worker.start()

    def _on_preview_status(
        self,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.set_status(message)

    def _on_preview_progress(
        self,
        event: Any,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_preview_warning(
        self,
        warning: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog._show_warning(warning)

    def _on_preview_install_needed(
        self,
        tier: str,
        reason: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._pending_install_needed = (normalize_tts_tier(tier), str(reason or ""))
        self._last_install_needed = self._pending_install_needed
        self.install_engine_btn.setVisible(True)

    def _preview_repos(self, audio: Any) -> tuple[str, ...]:
        from openvts_live.storage import qwen_models
        from openvts_live.tts.qwen_tts_engine import QwenTTSEngine

        pack = self._build_pack_from_state(voice_id="preview_voice", name="试听声音")
        if pack is None:
            return qwen_models.configured_repos(audio)
        pack = self.repo.resolve_voice_pack_references(pack)
        return (QwenTTSEngine.preview_model_id(audio, pack),)

    def _engine_runtime_ready(self) -> bool:
        """Best-effort readiness of the configured tier's voice runtime (no model load)."""
        try:
            cfg = self.repo.load_config()
            tier = self.preview_tier_combo.currentData()
            runtime_dir = str(getattr(cfg.audio, "tts_runtime_dir", "") or "")
            if tier == "xhigh":
                from openvts_live.tts.qwen_tts_engine import qwen_tts_runtime_status

                venv = str(getattr(cfg.audio, "tts_qwen_venv_dir", "") or "").strip()
                status = qwen_tts_runtime_status(
                    runtime_dir, venv or None, repos=self._preview_repos(cfg.audio)
                )
                return bool(status.get("ready"))
            from openvts_live.storage.model_downloader import voicelab_runtime_status

            st = voicelab_runtime_status(runtime_dir)
            if tier == "high":
                return bool(st.get("ready") and st.get("cosyvoice_ready"))
            return bool(st.get("ready"))
        except Exception:
            logger.debug("Voice runtime readiness probe failed", exc_info=True)
            return True

    def _refresh_install_engine_btn(self) -> None:
        needs_install = self._last_install_needed is not None or not self._engine_runtime_ready()
        self.install_engine_btn.setVisible(needs_install)

    def _on_inline_install_clicked(self) -> None:
        cfg = self.repo.load_config()
        if self._last_install_needed is not None:
            tier, reason = self._last_install_needed
        else:
            tier = self.preview_tier_combo.currentData()
            reason = ""
        kwargs = {"qwen_repos": self._preview_repos(cfg.audio)} if tier == "xhigh" else {}
        install_ok, install_msg = prompt_and_install_voice_engine(
            self,
            tier=tier,
            runtime_dir=cfg.audio.tts_runtime_dir,
            reason=reason,
            qwen_venv_dir=str(getattr(cfg.audio, "tts_qwen_venv_dir", "") or "").strip(),
            **kwargs,
        )
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        if install_ok:
            invalidate_cached_preview_engine()
            self._last_install_needed = None
            self._install_retry_attempted = False
            self.preview_status_label.setText("语音组件安装完成，可以点击试听了。")
        elif install_msg:
            self.preview_status_label.setText(install_msg)
        self._refresh_install_engine_btn()

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        retry_style = self._active_preview_style or self._speech_style
        pending_install = self._pending_install_needed
        self._pending_install_needed = None
        dialog = self._preview_progress_dialog
        if pending_install is not None and dialog is not None and _qvariant_alive(dialog):
            if dialog._failure_mode:
                dialog.force_close()
            else:
                dialog.finish_cancel()
        if (
            pending_install is not None
            and not self._install_retry_attempted
            and not self._is_headless_mode()
        ):
            tier, reason = pending_install
            self._install_retry_attempted = True
            cfg = self.repo.load_config()
            install_ok, install_msg = prompt_and_install_voice_engine(
                self,
                tier=tier,
                runtime_dir=cfg.audio.tts_runtime_dir,
                reason=reason,
                qwen_venv_dir=str(
                    getattr(cfg.audio, "tts_qwen_venv_dir", "") or ""
                ).strip(),
            )
            if install_ok:
                invalidate_cached_preview_engine()
                self._last_install_needed = None
                self._refresh_install_engine_btn()
                self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
                self.preview_status_label.setToolTip("")
                self.preview_status_label.setText("语音组件安装完成，正在开始试听…")
                self._pending_retry_style = retry_style
                return
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setToolTip("")
            self.preview_status_label.setText(
                install_msg
                if install_msg and "失败" in install_msg
                else "已取消安装。需要时点右侧「安装 / 修复语音组件」即可。"
            )
            self.install_engine_btn.setVisible(True)
            return
        display_text, tooltip_detail = _split_preview_status(message)
        if display_text.startswith("⚠"):
            self.preview_status_label.setStyleSheet("color: #b45309; font-size: 12px;")
        else:
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(
            _preview_tooltip_with_log(self, ok, message, tooltip_detail)
        )
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if pending_install is not None:
                if not dialog._failure_mode:
                    dialog.finish_cancel()
            elif ok:
                dialog.finish_success()
            elif message == "试听已取消" or _looks_like_missing_preview_dep(message):
                dialog.finish_cancel()
            else:
                dialog.show_failure(message, log_path=self._preview_log_path())

    def _on_preview_worker_finished(
        self,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        self._reset_preview_buttons()
        dialog = self._preview_progress_dialog
        if (
            dialog is not None
            and _qvariant_alive(dialog)
            and dialog.isVisible()
            and not dialog._failure_mode
            and dialog._state in ("running", "ending")
        ):
            dialog.force_close()
        retry_style = self._pending_retry_style
        self._pending_retry_style = None
        if retry_style is not None:
            QTimer.singleShot(
                0,
                lambda style=retry_style: self._on_preview(style, _is_retry=True),
            )

    def _stop_preview_worker(
        self,
        *,
        user_initiated: bool = False,
        reason: str = "user",
    ) -> None:
        worker = self._preview_worker
        self._pending_install_needed = None
        self._pending_retry_style = None
        self._reset_preview_buttons()
        if user_initiated:
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setText("试听已停止")
            self.preview_status_label.setToolTip("")
        if worker is None:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if dialog._failure_mode:
                dialog.force_close()
            else:
                dialog.set_ending("正在结束当前语音合成，请稍候…")
        _request_worker_stop(worker, reason=reason)

    def _stop_freeze_worker(self) -> None:
        self._freeze_generation += 1
        worker = self._freeze_worker
        self._freeze_worker = None
        if worker is not None:
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
        self._pending_save_pack = None
        self._pending_save_audio = None
        self._pending_save_provider = None
        self._pending_save_features_dir = None
        if _qvariant_alive(self.save_btn):
            self.save_btn.setEnabled(True)
        dialog = self._freeze_progress_dialog
        self._freeze_progress_dialog = None
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()

    def reject(self) -> None:
        if self.has_unsaved_changes() and not ask_confirm(
            self,
            "放弃未保存的声音修改？",
            "你修改的内容还没有保存，关闭后会丢失这些修改。",
            confirm_text="放弃修改",
            cancel_text="继续编辑",
        ):
            return
        self._shutdown_import_tasks()
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().reject()

    def done(self, result: int) -> None:
        self._shutdown_import_tasks()
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().done(result)

    def accept(self) -> None:  # noqa: N802
        self._shutdown_import_tasks()
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._shutdown_import_tasks()
        self._stop_freeze_worker()
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().closeEvent(event)

    def _finish_save_pack(self, pack: VoicePack, *, status_message: str = "") -> None:
        self.repo.save_voice_pack(pack)
        self.saved_pack = pack
        self.freeze_status_message = status_message
        self._initial_frozen_profiles = (
            {str(k): dict(v) for k, v in (pack.frozen_profiles or {}).items()}
            if has_declared_file_tracks(pack)
            else {}
        )
        self._initial_snapshot = self._draft_snapshot()
        self.save_btn.setEnabled(True)
        self.accept()

    def _launch_freeze_for_save(
        self,
        pack: VoicePack,
        *,
        audio: Any,
        provider: Callable[[], Any] | None,
        features_dir: Path,
        reuse_dialog: _VoiceFreezeProgressDialog | None = None,
    ) -> None:
        self._pending_save_pack = pack
        self._pending_save_audio = audio
        self._pending_save_provider = provider
        self._pending_save_features_dir = features_dir
        self._freeze_generation += 1
        generation = self._freeze_generation
        self.save_btn.setEnabled(False)

        dialog = reuse_dialog
        if dialog is None or not _qvariant_alive(dialog):
            dialog = _VoiceFreezeProgressDialog(self)
            dialog.cancel_requested.connect(self._on_freeze_cancel_requested)
            dialog.retry_requested.connect(self._on_freeze_retry_requested)
            self._freeze_progress_dialog = dialog
            dialog.show()
        else:
            dialog.reset_for_retry()

        shared_engine = provider() if callable(provider) else None
        worker = _VoiceFreezeWorker(
            pack,
            audio_config=audio,
            features_dir=features_dir,
            shared_engine=shared_engine,
            hardware_report=self._hardware_report,
            parent=None,
        )
        _ACTIVE_FREEZE_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_FREEZE_WORKERS.discard(w))
        worker.progress_changed.connect(
            lambda ev, w=worker, g=generation: self._on_freeze_progress(ev, w, g)
        )
        worker.freeze_finished.connect(
            lambda ok, cancelled, res, err, w=worker, g=generation: self._on_freeze_finished(
                ok, cancelled, res, err, w, g
            )
        )
        self._freeze_worker = worker
        worker.start()

    def _on_freeze_cancel_requested(self) -> None:
        worker = self._freeze_worker
        if worker is not None and worker.isRunning():
            with contextlib.suppress(RuntimeError):
                worker.request_cancel()
            return
        self._stop_freeze_worker()

    def _on_freeze_retry_requested(self) -> None:
        if (
            self._pending_save_pack is None
            or self._pending_save_audio is None
            or self._pending_save_features_dir is None
        ):
            self._stop_freeze_worker()
            return
        self._launch_freeze_for_save(
            self._pending_save_pack,
            audio=self._pending_save_audio,
            provider=self._pending_save_provider,
            features_dir=self._pending_save_features_dir,
            reuse_dialog=self._freeze_progress_dialog,
        )

    def _on_freeze_progress(
        self,
        event: Any,
        worker: _VoiceFreezeWorker,
        generation: int,
    ) -> None:
        if not _qvariant_alive(self) or worker is not self._freeze_worker:
            return
        if generation != self._freeze_generation:
            return
        dialog = self._freeze_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_freeze_finished(
        self,
        ok: bool,
        cancelled: bool,
        result: Any,
        error_message: str,
        worker: _VoiceFreezeWorker,
        generation: int,
    ) -> None:
        if not _qvariant_alive(self) or worker is not self._freeze_worker:
            return
        if generation != self._freeze_generation:
            return
        self._freeze_worker = None
        dialog = self._freeze_progress_dialog
        if cancelled:
            self._pending_save_pack = None
            self._pending_save_audio = None
            self._pending_save_provider = None
            self._pending_save_features_dir = None
            self.save_btn.setEnabled(True)
            if dialog is not None and _qvariant_alive(dialog):
                dialog.finish_cancel()
            self._freeze_progress_dialog = None
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setText("已取消固定声线固化，原有声音未改动。")
            return
        if not ok or not isinstance(result, Mapping):
            self.save_btn.setEnabled(True)
            msg = error_message or "固化固定声线失败，请重试。"
            if dialog is not None and _qvariant_alive(dialog):
                dialog.show_failure(msg)
            self.preview_status_label.setStyleSheet("color: #b45309; font-size: 12px;")
            self.preview_status_label.setText(msg)
            return

        ref_dict = result.get("feature_ref_dict")
        pack = self._pending_save_pack
        if pack is None or not isinstance(ref_dict, Mapping):
            self.save_btn.setEnabled(True)
            if dialog is not None and _qvariant_alive(dialog):
                dialog.show_failure("固定声线返回结果无效，请重试。")
            return
        reused = bool(result.get("reused_preview", False))
        next_profiles = dict(pack.frozen_profiles or {})
        next_profiles[QWEN_ENGINE_FAMILY] = dict(ref_dict)
        frozen_pack = pack.model_copy(update={"frozen_profiles": next_profiles})
        self._pending_save_pack = None
        self._pending_save_audio = None
        self._pending_save_provider = None
        self._pending_save_features_dir = None
        if dialog is not None and _qvariant_alive(dialog):
            dialog.finish_success()
        self._freeze_progress_dialog = None
        msg = (
            "已复用当前试听特征并固化固定声线。"
            if reused
            else "已提取并固化固定声线。"
        )
        self._finish_save_pack(frozen_pack, status_message=msg)

    def _on_save(self) -> None:
        if self._freeze_worker is not None and self._freeze_worker.isRunning():
            dialog = self._freeze_progress_dialog
            if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
                dialog.raise_()
            return
        name = self.name_edit.text().strip()
        if not name and self._is_new_mix:
            suggested = self._suggest_default_voice_name()
            if suggested:
                name = suggested
                self._updating_name_programmatically = True
                try:
                    self.name_edit.setText(suggested)
                finally:
                    self._updating_name_programmatically = False
        if not name:
            InfoBar.warning(
                title="请填写名称",
                content="请先输入声音名称。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        denoise_err = self._validate_denoise_ready_for_action(action_label="保存")
        if denoise_err:
            InfoBar.warning(
                title="降噪尚未就绪",
                content=denoise_err,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        pack = self._build_pack_from_state(
            voice_id=self._editing_id or self.repo.generate_id("voice"),
            name=name,
        )
        if pack is None:
            InfoBar.warning(
                title="还没有素材声音",
                content="请至少选择一个素材声音。",
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        pack = self.repo.resolve_voice_pack_references(pack)
        global_audio = self.repo.load_config().audio
        preview_tier = str(self.preview_tier_combo.currentData() or "").strip() or None
        if normalize_tts_tier(str(getattr(global_audio, "tts_tier", "low") or "low")) == "xhigh":
            audio = global_audio
            provider = self._synthesizer_provider
            preview_tier_override = None
        else:
            audio, provider = self._preview_audio()
            preview_tier_override = "xhigh" if preview_tier == "xhigh" else None
        shared_engine = provider() if callable(provider) else None
        state = _inspect_frozen_voice_state(
            self.repo,
            audio,
            pack,
            shared_engine=shared_engine,
            preview_tier_override=preview_tier_override,
        )
        status = state.get("status")
        if status == "unrecoverable_missing_files":
            InfoBar.error(
                title="无法固化固定声线",
                content=str(state.get("message") or "参考音频原件缺失，请重新导入参考音频。"),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        if status == "needs_freeze":
            self._launch_freeze_for_save(
                pack,
                audio=audio,
                provider=provider,
                features_dir=Path(state["features_dir"]),
            )
            return
        if status == "already_frozen":
            self._finish_save_pack(pack, status_message="固定声线已就绪，未重复提取。")
            return
        if status == "no_model":
            self._finish_save_pack(
                pack,
                status_message=str(state.get("message") or ""),
            )
            return
        self._finish_save_pack(pack)


class VoicePickerWidget(QWidget):
    """Clean voice selector showing default Female/Male voices and custom voices.

    Intentionally excludes pitch shift sliders (pitch is preset-owned in Wizard Step 3).
    """

    voice_selected = Signal(str)
    zipvoice_settings_changed = Signal(object)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        synthesizer_provider: Callable[[], Any] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._synthesizer_provider = synthesizer_provider
        self._hardware_report = hardware_report
        self._selected_voice_id: str = DEFAULT_FEMALE_VOICE_ID
        self._staged_pack: VoicePack | None = None
        self._preview_pitch_provider: Callable[[], float] | None = None
        self._preview_worker: _VoicePreviewWorker | None = None
        self._preview_generation = 0
        self._preview_progress_dialog: _VoicePreviewProgressDialog | None = None
        self._preview_tier_hint = "low"
        self._install_retry_attempted = False
        self._pending_install_needed: tuple[str, str] | None = None
        self._pending_retry_preview = False
        self._retrying_preview_after_install = False
        self._build_ui()
        self.refresh()

    def set_synthesizer_provider(self, provider: Callable[[], Any] | None) -> None:
        """Inject or clear a live synthesizer provider shared with auditions and mixer."""
        self._synthesizer_provider = provider

    def set_preview_pitch_provider(self, provider: Callable[[], float] | None) -> None:
        """Provide preset-owned pitch_shift for embedded previews (wizard Step 3)."""
        self._preview_pitch_provider = provider

    def _resolved_preview_pitch_shift(self) -> float:
        provider = self._preview_pitch_provider
        if provider is None:
            return 0.0
        try:
            value = float(provider())
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        return max(-6.0, min(6.0, value))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        card, layout = make_card(self)
        top_row = QHBoxLayout()
        title = QLabel("选择声音", card)
        title.setStyleSheet(SUBTITLE_TEXT_STYLE)
        top_row.addWidget(title)
        top_row.addStretch(1)

        self.import_btn = PushButton("导入", card)
        self.import_btn.clicked.connect(self._on_import)
        top_row.addWidget(self.import_btn)

        self.export_btn = PushButton("导出", card)
        self.export_btn.clicked.connect(self._on_export)
        top_row.addWidget(self.export_btn)

        self.create_btn = PrimaryPushButton("＋ 创建声音", card)
        self.create_btn.clicked.connect(self._on_create_voice)
        top_row.addWidget(self.create_btn)
        layout.addLayout(top_row)

        # Built-in quick pair (ids kept for compatibility): builtin_female = Chinese,
        # builtin_male = Japanese; both are female voices, so label by language.
        base_label = QLabel("基础声音", card)
        base_label.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(base_label)

        base_row = QHBoxLayout()
        self.female_card_btn = PushButton("中文女声（默认）", card)
        self.female_card_btn.setCheckable(True)
        self.female_card_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.female_card_btn.clicked.connect(lambda: self.select_voice("builtin_female"))
        base_row.addWidget(self.female_card_btn)

        self.male_card_btn = PushButton("日语女声", card)
        self.male_card_btn.setCheckable(True)
        self.male_card_btn.setStyleSheet(CHECKABLE_BUTTON_STYLE)
        self.male_card_btn.clicked.connect(lambda: self.select_voice("builtin_male"))
        base_row.addWidget(self.male_card_btn)
        base_row.addStretch(1)
        layout.addLayout(base_row)

        self.more_builtin_label = QLabel("内置声音", card)
        self.more_builtin_label.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(self.more_builtin_label)

        self.builtin_list = QListWidget(card)
        self.builtin_list.setMinimumHeight(64)
        self.builtin_list.currentItemChanged.connect(self._on_builtin_selected)
        layout.addWidget(self.builtin_list)

        # Custom section
        custom_header = QHBoxLayout()
        custom_label = QLabel("我的声音", card)
        custom_label.setStyleSheet(MUTED_TEXT_STYLE)
        custom_header.addWidget(custom_label)
        custom_header.addStretch(1)
        self.delete_btn = PushButton("删除选中", card)
        self.delete_btn.clicked.connect(self._on_delete_selected)
        custom_header.addWidget(self.delete_btn)
        layout.addLayout(custom_header)

        self.custom_list = QListWidget(card)
        self.custom_list.setMinimumHeight(96)
        self.custom_list.currentItemChanged.connect(self._on_custom_selected)
        layout.addWidget(self.custom_list)

        self.empty_custom_label = QLabel(
            "还没有自定义声音，点击右上角「＋ 创建声音」开始混合。", card
        )
        self.empty_custom_label.setStyleSheet(MUTED_TEXT_STYLE)
        layout.addWidget(self.empty_custom_label)

        # Inline selection actions: direct audition & edit without leaving the picker
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.preview_status_label = QLabel("", card)
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        action_row.addWidget(self.preview_status_label, 1)

        self.preview_btn = PushButton("试听", card)
        self.preview_btn.setToolTip("直接试听当前选中的声音")
        self.preview_btn.clicked.connect(self._on_preview_clicked)
        action_row.addWidget(self.preview_btn)

        self.edit_btn = PushButton("编辑", card)
        self.edit_btn.setToolTip("编辑当前选中的声音")
        self.edit_btn.clicked.connect(self._on_edit_selected)
        action_row.addWidget(self.edit_btn)
        layout.addLayout(action_row)

        root.addWidget(card)

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _preview_log_path(self) -> Path | None:
        return _preview_log_path(self.repo.base_dir)

    def _cancel_active_preview(self) -> None:
        self._stop_preview_worker(user_initiated=True)

    def _clear_inactive_preview_worker(self) -> None:
        worker = self._preview_worker
        if worker is None or worker.isRunning():
            return
        self._preview_worker = None
        self._preview_generation += 1
        self.preview_btn.setText("试听")
        dialog = self._preview_progress_dialog
        if dialog is not None and not dialog._failure_mode:
            dialog.force_close()

    def _get_selected_pack(self) -> VoicePack | None:
        if self._selected_voice_id == STAGED_VOICE_ID:
            return self._staged_pack
        if not self._selected_voice_id or self._selected_voice_id.startswith("__"):
            return None
        return self.repo.get_voice_pack(self._selected_voice_id)

    def _update_action_buttons(self) -> None:
        if self._selected_voice_id == STAGED_VOICE_ID and self._staged_pack is not None:
            self.delete_btn.setEnabled(False)
            self.preview_btn.setEnabled(True)
            self.edit_btn.setEnabled(False)
            self.edit_btn.setToolTip("导入的声音尚未保存，完成创建后再编辑")
            return
        pack = self._get_selected_pack()
        has_pack = pack is not None
        is_custom = pack is not None and not pack.is_builtin
        self.delete_btn.setEnabled(is_custom)
        self.preview_btn.setEnabled(has_pack)
        self.edit_btn.setEnabled(has_pack)
        if pack is None:
            self.edit_btn.setToolTip("请先选择一个声音")
        elif pack.is_builtin:
            self.edit_btn.setToolTip("基于这个内置声音创建可编辑副本")
        else:
            self.edit_btn.setToolTip("编辑当前选中的声音")

    def _on_preview_clicked(self) -> None:
        if not self._retrying_preview_after_install:
            self._install_retry_attempted = False
        self._pending_install_needed = None
        if self._preview_worker is not None:
            if self._preview_worker.isRunning():
                dialog = self._preview_progress_dialog
                if dialog is not None and dialog.isVisible():
                    dialog.raise_()
                return
            self._clear_inactive_preview_worker()
        pack = self._get_selected_pack()
        if pack is None:
            self.preview_status_label.setText("请先选择一个声音")
            self.preview_status_label.setToolTip("")
            return
        pack = self.repo.resolve_voice_pack_references(pack)
        cfg = self.repo.load_config()
        if not _ensure_preview_model(self, cfg.audio, pack, self.preview_status_label):
            return
        shared_engine = (
            self._synthesizer_provider()
            if callable(self._synthesizer_provider)
            else None
        )
        self._preview_tier_hint = str(getattr(cfg.audio, "tts_tier", "low") or "low")
        log_path = self._preview_log_path()
        _open_preview_progress_dialog(
            self,
            log_path=log_path,
            tier_hint=self._preview_tier_hint,
            on_cancel=self._cancel_active_preview,
        )
        self.preview_btn.setText("停止试听")
        self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.preview_status_label.setText("正在准备语音引擎…")
        self.preview_status_label.setToolTip("")
        self._preview_generation += 1
        generation = self._preview_generation
        worker = _VoicePreviewWorker(
            pack,
            models_dir=cfg.audio.tts_runtime_dir,
            output_device=cfg.audio.output_device or None,
            headless=self._is_headless_mode(),
            pitch_shift=self._resolved_preview_pitch_shift(),
            speed_multiplier=float(getattr(cfg.audio, "tts_speed_multiplier", 1.0)),
            audio_config=cfg.audio,
            shared_engine=shared_engine,
            hardware_report=self._hardware_report,
            log_path=log_path,
            features_dir=self.repo.frozen_features_dir(),
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        worker.finished.connect(
            lambda w=worker, g=generation: self._on_preview_worker_finished(w, g)
        )
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
                )
            )
        progress_sig = getattr(worker, "progress_changed", None)
        if progress_sig is not None:
            progress_sig.connect(
                lambda event, w=worker, g=generation: self._on_preview_progress(
                    event, w, g
                )
            )
        warning_sig = getattr(worker, "warning_raised", None)
        if warning_sig is not None:
            warning_sig.connect(
                lambda warning, w=worker, g=generation: self._on_preview_warning(
                    warning, w, g
                )
            )
        install_sig = getattr(worker, "install_needed", None)
        if install_sig is not None:
            install_sig.connect(
                lambda tier, reason, w=worker, g=generation: self._on_preview_install_needed(
                    tier, reason, w, g
                )
            )
        worker.finished_preview.connect(
            lambda ok, message, w=worker, g=generation: self._on_preview_finished(
                ok, message, w, g
            )
        )
        self._preview_worker = worker
        worker.start()

    def _on_preview_status(
        self,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.set_status(message)

    def _on_preview_progress(
        self,
        event: Any,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.apply_event(event)

    def _on_preview_warning(
        self,
        warning: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog._show_warning(warning)

    def _on_preview_install_needed(
        self,
        tier: str,
        reason: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._pending_install_needed = (normalize_tts_tier(tier), str(reason or ""))

    def _retry_preview_after_install(self) -> None:
        if not _qvariant_alive(self):
            return
        self._retrying_preview_after_install = True
        try:
            self._on_preview_clicked()
        finally:
            self._retrying_preview_after_install = False

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        pending = self._pending_install_needed
        self._pending_install_needed = None
        if (
            pending is not None
            and not self._install_retry_attempted
            and not self._is_headless_mode()
        ):
            tier, reason = pending
            self._install_retry_attempted = True
            cfg = self.repo.load_config()
            from openvts_live.storage import qwen_models

            install_ok, install_msg = prompt_and_install_voice_engine(
                self,
                tier=tier,
                runtime_dir=cfg.audio.tts_runtime_dir,
                reason=reason,
                qwen_venv_dir=str(getattr(cfg.audio, "tts_qwen_venv_dir", "") or ""),
                qwen_repos=qwen_models.configured_repos(cfg.audio),
            )
            dialog = self._preview_progress_dialog
            if install_ok:
                invalidate_cached_preview_engine()
                self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
                self.preview_status_label.setToolTip("")
                self.preview_status_label.setText("语音组件安装完成，正在开始试听…")
                self._pending_retry_preview = True
                if dialog is not None and _qvariant_alive(dialog):
                    if dialog._failure_mode:
                        dialog.force_close()
                    else:
                        dialog.finish_cancel()
                return
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setToolTip("")
            self.preview_status_label.setText(
                install_msg or "已取消安装。需要时可再次点击试听。"
            )
            if dialog is not None and _qvariant_alive(dialog):
                if dialog._failure_mode:
                    dialog.force_close()
                else:
                    dialog.finish_cancel()
            return
        display_text, tooltip_detail = _split_preview_status(message)
        self.preview_status_label.setStyleSheet(
            "color: #b45309; font-size: 12px;"
            if display_text.startswith("⚠")
            else MUTED_TEXT_STYLE
        )
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(
            _preview_tooltip_with_log(self, ok, message, tooltip_detail)
        )
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if ok:
                dialog.finish_success()
            elif message == "试听已取消" or _looks_like_missing_preview_dep(message):
                dialog.finish_cancel()
            else:
                dialog.show_failure(message, log_path=self._preview_log_path())

    def _on_preview_worker_finished(
        self,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if not _qvariant_alive(self):
            return
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        self.preview_btn.setText("试听")
        dialog = self._preview_progress_dialog
        if (
            dialog is not None
            and _qvariant_alive(dialog)
            and dialog.isVisible()
            and not dialog._failure_mode
            and dialog._state in ("running", "ending")
        ):
            dialog.force_close()
        if self._pending_retry_preview:
            self._pending_retry_preview = False
            QTimer.singleShot(0, self._retry_preview_after_install)

    def _stop_preview_worker(
        self,
        *,
        user_initiated: bool = False,
        reason: str = "user",
    ) -> None:
        worker = self._preview_worker
        self._pending_install_needed = None
        self._pending_retry_preview = False
        self.preview_btn.setText("试听")
        if user_initiated:
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setText("试听已停止")
            self.preview_status_label.setToolTip("")
        if worker is None:
            return
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog) and dialog.isVisible():
            if dialog._failure_mode:
                dialog.force_close()
            else:
                dialog.set_ending("正在结束当前语音合成，请稍候…")
        _request_worker_stop(worker, reason=reason)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker(reason="window_close")
        dialog = self._preview_progress_dialog
        if dialog is not None and _qvariant_alive(dialog):
            dialog.force_close()
        super().closeEvent(event)

    def refresh(self) -> None:
        packs = self.repo.list_voice_packs()
        extra_builtin = [
            p
            for p in packs
            if p.is_builtin and p.id not in ("builtin_female", "builtin_male")
        ]
        custom = [p for p in packs if not p.is_builtin]

        self.builtin_list.clear()
        for pack in extra_builtin:
            active_tracks = sum(
                1 for t in pack.tracks if t.source_type != VoiceTrackSourceType.EMPTY
            )
            item = QListWidgetItem(f"{pack.name}  （内置 · {active_tracks} 种素材声音）")
            item.setData(256, pack.id)
            self.builtin_list.addItem(item)
        has_extra_builtin = len(extra_builtin) > 0
        self.more_builtin_label.setVisible(has_extra_builtin)
        self.builtin_list.setVisible(has_extra_builtin)

        self.custom_list.clear()
        if self._staged_pack is not None:
            active_tracks = sum(
                1
                for track in self._staged_pack.tracks
                if track.source_type != VoiceTrackSourceType.EMPTY
            )
            staged_item = QListWidgetItem(
                f"{self._staged_pack.name}  （导入待保存 · {active_tracks} 种素材声音）"
            )
            staged_item.setData(256, STAGED_VOICE_ID)
            self.custom_list.addItem(staged_item)
        for pack in custom:
            active_tracks = sum(
                1 for t in pack.tracks if t.source_type != VoiceTrackSourceType.EMPTY
            )
            item = QListWidgetItem(f"{pack.name}  （{active_tracks} 种素材声音）")
            item.setData(256, pack.id)
            self.custom_list.addItem(item)

        self.empty_custom_label.setVisible(len(custom) == 0 and self._staged_pack is None)
        self._sync_selection_ui()

    def set_staged_voice(self, pack: VoicePack | None) -> None:
        """Show or clear an in-memory imported voice pack not yet persisted."""
        self._staged_pack = pack.model_copy(deep=True) if pack is not None else None
        self.refresh()

    def clear_staged_voice(self) -> None:
        self.set_staged_voice(None)

    def selected_voice_id(self) -> str:
        return self._selected_voice_id

    def select_voice(self, voice_id: str) -> None:
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._stop_preview_worker()
        self._selected_voice_id = voice_id
        self._sync_selection_ui()
        self.voice_selected.emit(voice_id)

    def _sync_selection_ui(self) -> None:
        self.female_card_btn.setChecked(self._selected_voice_id == "builtin_female")
        self.male_card_btn.setChecked(self._selected_voice_id == "builtin_male")
        if self._selected_voice_id == STAGED_VOICE_ID and self._staged_pack is not None:
            self.builtin_list.clearSelection()
            for idx in range(self.custom_list.count()):
                if self.custom_list.item(idx).data(256) == STAGED_VOICE_ID:
                    self.custom_list.setCurrentRow(idx)
                    break
            self._update_action_buttons()
            return
        selected_pack = (
            self.repo.get_voice_pack(self._selected_voice_id)
            if self._selected_voice_id and not self._selected_voice_id.startswith("__")
            else None
        )
        is_custom = selected_pack is not None and not selected_pack.is_builtin
        if not is_custom:
            self.custom_list.clearSelection()
        else:
            for idx in range(self.custom_list.count()):
                if self.custom_list.item(idx).data(256) == self._selected_voice_id:
                    self.custom_list.setCurrentRow(idx)
                    break
        self.builtin_list.clearSelection()
        for idx in range(self.builtin_list.count()):
            if self.builtin_list.item(idx).data(256) == self._selected_voice_id:
                self.builtin_list.setCurrentRow(idx)
                self.female_card_btn.setChecked(False)
                self.male_card_btn.setChecked(False)
                break
        self._update_action_buttons()

    def _on_custom_selected(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            return
        voice_id = current.data(256)
        if isinstance(voice_id, str):
            if self._preview_worker is not None and self._preview_worker.isRunning():
                self._stop_preview_worker()
            self._selected_voice_id = voice_id
            self.female_card_btn.setChecked(False)
            self.male_card_btn.setChecked(False)
            self._update_action_buttons()
            self.voice_selected.emit(voice_id)

    def _on_builtin_selected(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            return
        voice_id = current.data(256)
        if isinstance(voice_id, str):
            if self._preview_worker is not None and self._preview_worker.isRunning():
                self._stop_preview_worker()
            self._selected_voice_id = voice_id
            self.female_card_btn.setChecked(False)
            self.male_card_btn.setChecked(False)
            self.custom_list.clearSelection()
            self._update_action_buttons()
            self.voice_selected.emit(voice_id)

    def _on_edit_selected(self) -> None:
        if self._selected_voice_id == STAGED_VOICE_ID:
            return
        pack = self._get_selected_pack()
        if pack is None:
            return
        self._stop_preview_worker()
        if pack.is_builtin:
            initial_pack = pack.model_copy(
                update={
                    "id": self.repo.generate_id("voice"),
                    "name": f"{pack.name} 副本",
                    "is_builtin": False,
                },
                deep=True,
            )
            title = "基于内置声音创建副本"
        else:
            initial_pack = pack
            title = f"编辑声音 · {pack.name}"
        dialog = VoiceMixerDialog(
            self.repo,
            self,
            initial_pack=initial_pack,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        dialog.setWindowTitle(title)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.saved_pack is not None:
            self.refresh()
            self.select_voice(dialog.saved_pack.id)
            note = (
                f" {dialog.freeze_status_message}"
                if getattr(dialog, "freeze_status_message", "")
                else ""
            )
            InfoBar.success(
                title="已保存",
                content=f"声音「{dialog.saved_pack.name}」已保存。{note}",
                position=InfoBarPosition.TOP,
                parent=self,
            )

    def _on_create_voice(self) -> None:
        self._stop_preview_worker()
        dialog = VoiceMixerDialog(
            self.repo,
            self,
            synthesizer_provider=self._synthesizer_provider,
            hardware_report=self._hardware_report,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.saved_pack is not None:
            self.refresh()
            self.select_voice(dialog.saved_pack.id)
            note = (
                f" {dialog.freeze_status_message}"
                if getattr(dialog, "freeze_status_message", "")
                else ""
            )
            InfoBar.success(
                title="已创建",
                content=f"声音「{dialog.saved_pack.name}」已保存。{note}",
                position=InfoBarPosition.TOP,
                parent=self,
            )

    def _on_import(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入声音包",
            "",
            "声音包 (*.voicepack *.zip *.json);;所有文件 (*)",
        )
        if not file_path:
            return
        try:
            pack = self.repo.import_voice_pack(file_path)
        except Exception as exc:
            InfoBar.error(
                title="导入失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self.refresh()
        self.select_voice(pack.id)
        restored_assets = bool(pack.frozen_profiles) or any(
            t.managed_media for t in pack.tracks
        )
        suffix = (
            " 已同时恢复原始参考录音、有效参考音频与固定声线特征。"
            if restored_assets
            else ""
        )
        InfoBar.success(
            title="已导入",
            content=f"声音「{pack.name}」已加入列表。{suffix}",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_export(self) -> None:
        if self._selected_voice_id == STAGED_VOICE_ID:
            return
        pack = self.repo.get_voice_pack(self._selected_voice_id)
        if pack is None:
            return
        has_assets = self.repo.voice_pack_has_portable_assets(pack.id)
        include_assets = True
        if has_assets and self.isVisible():
            include_assets = ask_confirm(
                self,
                "导出包含可复用原音与声线特征",
                (
                    "完整导出会包含原始参考录音、有效参考音频与已固化的 Qwen 特征，"
                    "可在新设备上直接恢复和重新调整。请仅分享给信任对象。\n"
                    "选择「仅导出配置」可只分享音色配比与参数。"
                ),
                confirm_text="完整导出（含原音）",
                cancel_text="仅导出配置",
            )
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出声音包",
            f"{pack.name}.voicepack",
            "声音包 (*.voicepack);;JSON (*.json)",
        )
        if not file_path:
            return
        try:
            self.repo.export_voice_pack(
                pack.id, file_path, include_assets=include_assets
            )
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        note = (
            "（含可复用原音与声线特征，请仅分享给信任对象）"
            if (has_assets and include_assets)
            else ""
        )
        InfoBar.success(
            title="已导出",
            content=f"已导出「{pack.name}」{note}。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_delete_selected(self) -> None:
        if self._selected_voice_id == STAGED_VOICE_ID:
            return
        pack = self.repo.get_voice_pack(self._selected_voice_id)
        if pack is None:
            self._selected_voice_id = DEFAULT_FEMALE_VOICE_ID
            self.refresh()
            return
        if pack.is_builtin:
            return
        refs = [preset for preset in self.repo.list_presets() if preset.voice_pack_id == pack.id]
        if refs:
            names = "、".join(preset.name for preset in refs)
            prompt = (
                f"声音「{pack.name}」正被 {len(refs)} 个预设引用（{names}）。"
                "删除后这些预设将找不到这个声音，仍要删除吗？"
            )
        else:
            prompt = f"确定删除声音「{pack.name}」吗？此操作无法撤销。"
        if not ask_confirm(self, "删除声音", prompt, confirm_text="删除"):
            return
        try:
            self.repo.delete_voice_pack(pack.id)
        except BuiltinAssetError as exc:
            InfoBar.warning(
                title="无法删除",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        self._selected_voice_id = DEFAULT_FEMALE_VOICE_ID
        self.refresh()
        self.select_voice(DEFAULT_FEMALE_VOICE_ID)


__all__ = [
    "PREVIEW_BUTTON_LABELS",
    "STAGED_VOICE_ID",
    "TrackVoicePickerDialog",
    "VoiceMixerDialog",
    "VoicePickerWidget",
    "drain_active_preview_workers",
    "invalidate_cached_preview_engine",
]
