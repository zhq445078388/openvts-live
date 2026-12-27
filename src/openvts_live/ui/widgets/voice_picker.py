"""Reusable Voice Library picker, multi-track Voice Mixer, and MeloTTS selector dialogs."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any

from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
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
from openvts_live.storage.repository import AssetRepository, BuiltinAssetError
from openvts_live.storage.voicemixer_catalog import (
    DEFAULT_FEMALE_VOICE_ID,
    VoiceMixerGenderHint,
    VoiceMixerLanguage,
    VoiceMixerPreset,
    filter_voicemixer_presets,
    get_voicemixer_preset,
)
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.tts.speech_style import (
    SPEECH_STYLES,
    SpeechStyle,
    apply_speech_style,
    normalize_speech_style,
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
) -> tuple[Any, ...]:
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
        if isinstance(hardware_report, dict):
            best_gpu = hardware_report.get("best_gpu")
            hw_key = str(best_gpu.get("name", "")) if isinstance(best_gpu, dict) else ""
        else:
            hw_key = str(hardware_report) if hardware_report is not None else ""
        return ("config", tier, runtime_dir, qwen_venv, device_pref, speed_mul, language, hw_key)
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


class _VoicePreviewWorker(QObject):
    """Non-blocking, interruptible daemon-thread worker for short voice mixer previews.

    Uses a Python daemon ``threading.Thread`` instead of ``QThread`` so that if the
    user closes the app while a network download or native C call is still blocked
    past the drain timeout, process shutdown never hits Qt's
    ``QThread: Destroyed while thread is still running`` abort (``0xC0000409``).
    """

    finished_preview = Signal(bool, str)
    status_changed = Signal(str)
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
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pack = pack
        self._models_dir = models_dir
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
        """Return True while the backing daemon thread is alive."""
        with self._state_lock:
            thread = self._thread
        return thread is not None and thread.is_alive()

    def wait(self, timeout_ms: int = -1) -> bool:
        """Wait up to ``timeout_ms`` ms (or indefinitely if negative) for exit."""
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

    def request_stop(self) -> None:
        """Request immediate cancellation of synthesis/playback."""
        self._stop_requested.set()
        with self._state_lock:
            loop = self._loop
            player = self._player
        if loop is not None and player is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_stop, player)

    @staticmethod
    def _schedule_stop(player: Any) -> None:
        with contextlib.suppress(RuntimeError):
            asyncio.create_task(player.stop(fade_ms=0))

    def _emit_status(self, message: str) -> None:
        if self._stop_requested.is_set():
            return
        with contextlib.suppress(Exception):
            self.status_changed.emit(str(message))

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
        try:
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
                return

            self._emit_status("正在准备语音引擎…")

            from openvts_live.tts.engine import ENGINE_NAME_FALLBACK
            from openvts_live.tts.factory import create_tts_engine
            from openvts_live.tts.playback import AudioPlayer
            from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
                return

            def _create_preview_engine() -> Any:
                if self._audio_config is not None:
                    if self._hardware_report is not None:
                        return create_tts_engine(
                            self._audio_config,
                            hardware_report=self._hardware_report,
                        )
                    return create_tts_engine(self._audio_config)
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
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
                return
            from openvts_live.tts.qwen_tts_engine import QwenTTSEngine

            is_qwen = isinstance(engine, QwenTTSEngine)
            ready_kwargs = {"voice_profile": self._pack} if is_qwen else {}
            if not self._headless and not engine.is_real_model_ready(**ready_kwargs):
                invalidate_cache_on_exit = True
                tier_label = VOICE_TIER_NAMES_ZH.get(active_tier, "说话声音")
                reason = f"「{tier_label}」组件尚未安装或未就绪。"
                self.install_needed.emit(active_tier, reason)
                self.finished_preview.emit(False, reason)
                return

            if (
                isinstance(engine, OpenVoiceMixerTTSEngine)
                and getattr(engine, "_engine", None) is None
                and not _has_cached_melotts_chinese(
                    getattr(engine, "runtime_dir", None) or self._models_dir
                )
            ):
                self._emit_status(
                    "首次试听正在下载/加载中文语音模型（约 900 MB），请稍候 1–3 分钟…"
                )

            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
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
                progress_callback=self._emit_status,
            )
            if self._stop_requested.is_set() or _is_cancelled_preview_result(audio):
                self.finished_preview.emit(False, "试听已取消")
                return
            if not self._headless and (
                audio.engine_name == ENGINE_NAME_FALLBACK or audio.samples.size == 0
            ):
                invalidate_cache_on_exit = True
                detail = (
                    audio.synthesis_mode_detail
                    or "语音模型未能正常加载，请检查语音运行时是否完整。"
                )
                if self._looks_like_missing_runtime_dep(detail):
                    self.install_needed.emit(active_tier, detail)
                self.finished_preview.emit(False, detail)
                return
            samples = audio.samples
            if self._speech_style != "normal":
                samples = apply_speech_style(samples, audio.sample_rate, self._speech_style)
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
                return

            synthesis_succeeded = True
            self._emit_status("正在播放试听…")
            player = AudioPlayer(device=self._output_device, headless=self._headless)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            with self._state_lock:
                self._loop = loop
                self._player = player

            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
                return

            completed = loop.run_until_complete(
                player.play(samples, audio.sample_rate, realtime=not self._headless)
            )
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
            elif not completed:
                detail = str(getattr(player, "last_error", "") or "").strip()
                message = _AUDIO_OPEN_ERROR_MESSAGE
                if detail:
                    message = f"{_AUDIO_OPEN_ERROR_MESSAGE}（{detail}）"
                self.finished_preview.emit(False, message)
            elif getattr(audio, "blend_fallback_reason", ""):
                self.finished_preview.emit(
                    True,
                    f"⚠ {audio.blend_fallback_reason}",
                )
            else:
                mode_detail = str(getattr(audio, "synthesis_mode_detail", "") or "")
                if mode_detail:
                    self.finished_preview.emit(True, f"试听完成（{mode_detail}）")
                else:
                    self.finished_preview.emit(True, "试听完成")
        except (ModuleNotFoundError, ImportError) as exc:
            invalidate_cache_on_exit = not synthesis_succeeded
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
            else:
                logger.warning("Voice preview missing dependency: %s", exc)
                if not self._headless:
                    self.install_needed.emit(
                        active_tier, "缺少运行组件，请先安装或修复语音组件。"
                    )
                self.finished_preview.emit(False, f"试听失败：{friendly_error_zh(exc)}")
        except Exception as exc:
            invalidate_cache_on_exit = not synthesis_succeeded
            if self._stop_requested.is_set():
                self.finished_preview.emit(False, "试听已取消")
            else:
                logger.warning("Voice preview failed: %s", exc)
                self.finished_preview.emit(False, f"试听失败：{friendly_error_zh(exc)}")
        finally:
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
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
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
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._stop_preview_worker(user_initiated=True)
            return

        req = self._build_preview_request()
        if req is None:
            self.preview_status_label.setText("请先选择一个素材声音")
            self.preview_status_label.setToolTip("")
            return
        pack, preview_text = req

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
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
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
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        self.preview_btn.setText("试听")
        display_text, tooltip_detail = _split_preview_status(message)
        self.preview_status_label.setStyleSheet(
            "color: #b45309; font-size: 12px;"
            if display_text.startswith("⚠")
            else MUTED_TEXT_STYLE
        )
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(tooltip_detail)

    def _stop_preview_worker(self, *, user_initiated: bool = False) -> None:
        worker = self._preview_worker
        self._preview_worker = None
        self._preview_generation += 1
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
        worker.request_stop()

    def done(self, result: int) -> None:
        self._stop_preview_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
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


@dataclass
class _MixerTrackState:
    weight: int = 50
    source_type: VoiceTrackSourceType = VoiceTrackSourceType.EMPTY
    voice_id: str | None = None
    file_paths: list[str] = field(default_factory=list)
    label: str = ""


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
        self._active_preview_style: SpeechStyle | None = None
        self._speech_style: SpeechStyle = "normal"
        self._install_retry_attempted = False
        self._last_install_needed: tuple[str, str] | None = None
        self._pending_install_needed: tuple[str, str] | None = None
        self.saved_pack: VoicePack | None = None
        self._editing_id: str | None = initial_pack.id if initial_pack is not None else None
        self._existing_gender: VoiceGender | None = (
            initial_pack.gender if initial_pack is not None else None
        )
        self._existing_builtin: bool = bool(initial_pack and initial_pack.is_builtin)
        self.setWindowTitle("创建声音")
        self.resize(620, 540)

        self._tracks: list[_MixerTrackState] = []
        self._track_widgets: list[tuple[QFrame, QLabel, QSlider, PushButton]] = []
        self._is_new_mix: bool = initial_pack is None
        self._name_auto_managed: bool = initial_pack is None
        self._updating_name_programmatically: bool = False
        self._initial_snapshot: tuple[
            str, tuple[tuple[str, str | None, tuple[str, ...], int], ...]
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
    ) -> tuple[str, tuple[tuple[str, str | None, tuple[str, ...], int], ...]]:
        tracks_sig = tuple(
            (
                t.source_type.value,
                t.voice_id,
                tuple(t.file_paths),
                int(t.weight),
            )
            for t in self._tracks
        )
        return (self.name_edit.text().strip(), tracks_sig)

    def has_unsaved_changes(self) -> bool:
        """Return True if the user changed the name, tracks, or weights since opening."""
        return self._draft_snapshot() != self._initial_snapshot

    @staticmethod
    def _short_track_display_name(track: _MixerTrackState) -> str:
        if track.source_type == VoiceTrackSourceType.FILES and track.file_paths:
            if len(track.file_paths) == 1:
                return Path(track.file_paths[0]).stem
            return track.label or Path(track.file_paths[0]).stem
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
        if track.source_type == VoiceTrackSourceType.FILES and track.file_paths:
            first = Path(track.file_paths[0]).name
            return (
                first
                if len(track.file_paths) == 1
                else f"{first} 等 {len(track.file_paths)} 个文件"
            )
        return ""

    def set_pack(self, pack: VoicePack) -> None:
        """Load a voice pack (built-in or custom) into the editable mixer controls."""
        self._editing_id = pack.id
        self._existing_gender = pack.gender
        self._existing_builtin = bool(pack.is_builtin)
        self._is_new_mix = False
        self._name_auto_managed = False
        self._tracks = []
        if pack.tracks:
            for track in pack.tracks:
                self._tracks.append(
                    _MixerTrackState(
                        weight=max(0, min(100, int(round(track.weight * 100)))),
                        source_type=track.source_type,
                        voice_id=track.voice_id,
                        file_paths=list(track.file_paths),
                        label=self._resolve_track_label(track),
                    )
                )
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

        self._update_ratios()
        self._refresh_install_engine_btn()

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
        self._tracks.pop(index)
        self._rebuild_track_rows()
        self._refresh_auto_voice_name()

    def _on_preview_tier_changed(self, _index: int) -> None:
        self._stop_preview_worker()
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
        track.source_type = chosen["source_type"]
        track.voice_id = chosen["voice_id"]
        track.file_paths = chosen["file_paths"]
        track.label = chosen["label"]
        self._rebuild_track_rows()
        self._refresh_auto_voice_name()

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
            model_tracks.append(
                VoiceTrack(
                    index=idx,
                    source_type=t.source_type,
                    voice_id=t.voice_id,
                    file_paths=list(t.file_paths),
                    weight=round(max(0.0, min(2.0, norm_weight)), 4),
                )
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
        )

    def _is_headless_mode(self) -> bool:
        return os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"

    def _on_preview(
        self,
        speech_style: SpeechStyle = "normal",
        *,
        _is_retry: bool = False,
    ) -> None:
        target_style = normalize_speech_style(speech_style)
        is_running = self._preview_worker is not None and self._preview_worker.isRunning()
        if not _is_retry:
            self._install_retry_attempted = False
        self._pending_install_needed = None
        if is_running and self._active_preview_style == target_style:
            self._stop_preview_worker(user_initiated=True)
            self.preview_status_label.setText("试听已取消")
            self.preview_status_label.setToolTip("")
            return
        if is_running:
            self._stop_preview_worker()

        pack = self._build_pack_from_state(
            voice_id=self._editing_id or "preview_voice",
            name=self.name_edit.text().strip() or "试听声音",
        )
        if pack is None:
            self.preview_status_label.setText("请先在至少一个素材声音里添加声音")
            self.preview_status_label.setToolTip("")
            return

        audio, provider = self._preview_audio()
        if not _ensure_preview_model(self, audio, pack, self.preview_status_label):
            return
        self._refresh_install_engine_btn()
        headless = self._is_headless_mode()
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
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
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
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)

    def _on_preview_install_needed(
        self,
        tier: str,
        reason: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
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
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        retry_style = self._active_preview_style or self._speech_style
        pending_install = self._pending_install_needed
        self._pending_install_needed = None
        self._preview_worker = None
        self._reset_preview_buttons()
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
                self._on_preview(retry_style, _is_retry=True)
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
        self.preview_status_label.setToolTip(tooltip_detail)

    def _stop_preview_worker(self, *, user_initiated: bool = False) -> None:
        worker = self._preview_worker
        self._preview_worker = None
        self._preview_generation += 1
        self._pending_install_needed = None
        self._reset_preview_buttons()
        if user_initiated:
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setText("试听已停止")
            self.preview_status_label.setToolTip("")
        if worker is None:
            return
        worker.request_stop()

    def reject(self) -> None:
        if self.has_unsaved_changes() and not ask_confirm(
            self,
            "放弃未保存的声音修改？",
            "你修改的内容还没有保存，关闭后会丢失这些修改。",
            confirm_text="放弃修改",
            cancel_text="继续编辑",
        ):
            return
        self._stop_preview_worker()
        super().reject()

    def done(self, result: int) -> None:
        self._stop_preview_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
        super().closeEvent(event)

    def _on_save(self) -> None:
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

        self.repo.save_voice_pack(pack)
        self.saved_pack = pack
        self._initial_snapshot = self._draft_snapshot()
        self.accept()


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
        self._preview_worker: _VoicePreviewWorker | None = None
        self._preview_generation = 0
        self._build_ui()
        self.refresh()

    def set_synthesizer_provider(self, provider: Callable[[], Any] | None) -> None:
        """Inject or clear a live synthesizer provider shared with auditions and mixer."""
        self._synthesizer_provider = provider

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
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._stop_preview_worker(user_initiated=True)
            return
        pack = self._get_selected_pack()
        if pack is None:
            self.preview_status_label.setText("请先选择一个声音")
            self.preview_status_label.setToolTip("")
            return
        cfg = self.repo.load_config()
        if not _ensure_preview_model(self, cfg.audio, pack, self.preview_status_label):
            return
        shared_engine = (
            self._synthesizer_provider()
            if callable(self._synthesizer_provider)
            else None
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
            speed_multiplier=float(getattr(cfg.audio, "tts_speed_multiplier", 1.0)),
            audio_config=cfg.audio,
            shared_engine=shared_engine,
            hardware_report=self._hardware_report,
            parent=None,
        )
        _ACTIVE_PREVIEW_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREVIEW_WORKERS.discard(w))
        status_sig = getattr(worker, "status_changed", None)
        if status_sig is not None:
            status_sig.connect(
                lambda message, w=worker, g=generation: self._on_preview_status(
                    message, w, g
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
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self.preview_status_label.setText(message)

    def _on_preview_finished(
        self,
        ok: bool,
        message: str,
        worker: _VoicePreviewWorker | None = None,
        generation: int | None = None,
    ) -> None:
        if worker is not None and worker is not self._preview_worker:
            return
        if generation is not None and generation != self._preview_generation:
            return
        self._preview_worker = None
        self.preview_btn.setText("试听")
        display_text, tooltip_detail = _split_preview_status(message)
        self.preview_status_label.setStyleSheet(
            "color: #b45309; font-size: 12px;"
            if display_text.startswith("⚠")
            else MUTED_TEXT_STYLE
        )
        self.preview_status_label.setText(display_text)
        self.preview_status_label.setToolTip(tooltip_detail)

    def _stop_preview_worker(self, *, user_initiated: bool = False) -> None:
        worker = self._preview_worker
        self._preview_worker = None
        self._preview_generation += 1
        self.preview_btn.setText("试听")
        if user_initiated:
            self.preview_status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.preview_status_label.setText("试听已停止")
            self.preview_status_label.setToolTip("")
        if worker is None:
            return
        worker.request_stop()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_preview_worker()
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
            InfoBar.success(
                title="已保存",
                content=f"声音「{dialog.saved_pack.name}」已保存。",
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
            InfoBar.success(
                title="已创建",
                content=f"声音「{dialog.saved_pack.name}」已保存。",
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
        InfoBar.success(
            title="已导入",
            content=f"声音「{pack.name}」已加入列表。",
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def _on_export(self) -> None:
        if self._selected_voice_id == STAGED_VOICE_ID:
            return
        pack = self.repo.get_voice_pack(self._selected_voice_id)
        if pack is None:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出声音包",
            f"{pack.name}.voicepack",
            "声音包 (*.voicepack);;JSON (*.json)",
        )
        if not file_path:
            return
        try:
            self.repo.export_voice_pack(pack.id, file_path)
        except Exception as exc:
            InfoBar.error(
                title="导出失败",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return
        InfoBar.success(
            title="已导出",
            content=f"已导出「{pack.name}」。",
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
