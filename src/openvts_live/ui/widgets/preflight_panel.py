"""First-run 「开播前检查」 checklist panel and lightweight UI preference helpers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import SIGNAL, QMetaMethod, QObject, Qt, QThread, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PrimaryPushButton, PushButton

from openvts_live.llm.sniffer import (
    PingResult,
    normalize_endpoint_url,
    redact_secret,
    sniff_and_ping_llm,
)
from openvts_live.logging_setup import get_logger
from openvts_live.models.config import LATEST_2026_PROVIDER_PRESETS, AppConfig, LLMProtocol
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt.capture import list_input_devices
from openvts_live.tts.playback import list_output_devices
from openvts_live.ui.theme import MUTED_TEXT_STYLE, SUBTITLE_TEXT_STYLE, TITLE_TEXT_STYLE, make_card
from openvts_live.ui.voice_copy import voice_gate_user_hint
from openvts_live.ui.voice_readiness import get_ui_voice_model_readiness

logger = get_logger("ui.preflight_panel")

VTS_AUTH_GUIDE = (
    "打开 VTube Studio → 设置 → 开启「插件 API」（端口 8001）"
    "→ 回到这里点「重新连接」，并在 VTS 弹窗里 30 秒内点「允许」。"
)
REQUIRED_PREFLIGHT_KEYS: tuple[str, ...] = ("llm", "tts", "stt", "vts", "mic")

_STATUS_ICON = {
    "ok": "✅",
    "warn": "⚠",
    "error": "❌",
}

_STATUS_STYLE = {
    "ok": (
        "color: #059669; font-size: 16px; font-weight: 700; "
        "border: none; background: transparent;"
    ),
    "warn": (
        "color: #b45309; font-size: 16px; font-weight: 700; "
        "border: none; background: transparent;"
    ),
    "error": (
        "color: #b91c1c; font-size: 16px; font-weight: 700; "
        "border: none; background: transparent;"
    ),
}

_ROW_BG = {
    "ok": "#f0fdf4",
    "warn": "#fffbeb",
    "error": "#fef2f2",
}
_ROW_BORDER = {
    "ok": "#bbf7d0",
    "warn": "#fde68a",
    "error": "#fecaca",
}


def _ui_prefs_path(repo: AssetRepository) -> Path:
    return Path(repo.base_dir) / "runtime" / "ui_prefs.json"


def load_ui_prefs(repo: AssetRepository) -> dict[str, Any]:
    """Load persisted UI-only preferences (never stores raw API keys)."""
    path = _ui_prefs_path(repo)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_ui_prefs(repo: AssetRepository, prefs: dict[str, Any]) -> None:
    """Atomically write UI-only preferences under ``data/runtime/ui_prefs.json``."""
    path = _ui_prefs_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(prefs, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=".ui_prefs_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def is_preflight_dismissed(repo: AssetRepository) -> bool:
    """Return True if the user already dismissed the automatic first-run checklist."""
    return bool(load_ui_prefs(repo).get("preflight_dismissed", False))


def set_preflight_dismissed(repo: AssetRepository, dismissed: bool) -> None:
    """Persist whether the first-run checklist should auto-open on launch."""
    prefs = load_ui_prefs(repo)
    prefs["preflight_dismissed"] = bool(dismissed)
    save_ui_prefs(repo, prefs)


def llm_connection_signature(
    *,
    provider_id: str,
    protocol: LLMProtocol | str,
    base_url: str,
    api_key: str,
    model: str,
) -> str:
    """Return a SHA-256 digest identifying an LLM endpoint config without storing secrets."""
    proto_val = protocol.value if isinstance(protocol, LLMProtocol) else str(protocol or "")
    normalized_url = (base_url or "").strip()
    if normalized_url:
        try:
            proto_enum = LLMProtocol(proto_val)
            normalized_url, _ = normalize_endpoint_url(normalized_url, proto_enum, provider_id)
        except Exception:
            normalized_url = normalized_url.rstrip("/")
    material = "\x1f".join(
        [
            str(provider_id or "").strip().lower(),
            proto_val.strip().lower(),
            normalized_url,
            str(api_key or "").strip(),
            str(model or "").strip(),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def config_llm_signature(cfg: AppConfig) -> str:
    """Compute the connection signature from an ``AppConfig`` instance."""
    return llm_connection_signature(
        provider_id=cfg.llm.provider_id,
        protocol=cfg.llm.protocol,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        model=cfg.llm.chat.model,
    )


def is_llm_fields_configured(
    *,
    provider_id: str,
    base_url: str,
    api_key: str,
) -> bool:
    """Return True when enough LLM fields are filled to attempt a request."""
    return bool((base_url or "").strip() and ((api_key or "").strip() or provider_id == "ollama"))


def shorten_error_reason(text: str, *, max_len: int = 28) -> str:
    """Return a compact, single-line plain-Chinese reason string."""
    cleaned = " ".join(str(text or "").split()).strip()
    for prefix in ("测试失败：", "大模型调用失败：", "连接失败："):
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix).strip()
    if not cleaned:
        return "请检查地址和密钥"
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def format_probe_age(
    checked_at: str | float | int | None,
    *,
    now: datetime | None = None,
) -> str:
    """Format a persisted probe timestamp as ``（刚刚测试）`` or ``（N 分钟前测试）``."""
    if checked_at is None or checked_at == "":
        return ""
    checked_dt: datetime | None = None
    if isinstance(checked_at, (int, float)):
        try:
            checked_dt = datetime.fromtimestamp(float(checked_at), tz=UTC)
        except (OSError, OverflowError, ValueError):
            return ""
    else:
        raw = str(checked_at).strip()
        if not raw:
            return ""
        try:
            normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            checked_dt = datetime.fromisoformat(normalized)
            if checked_dt.tzinfo is None:
                checked_dt = checked_dt.replace(tzinfo=UTC)
        except ValueError:
            try:
                checked_dt = datetime.fromtimestamp(float(raw), tz=UTC)
            except (OSError, OverflowError, ValueError):
                return ""
    ref_now = now if now is not None else datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)
    elapsed = max(0.0, (ref_now - checked_dt).total_seconds())
    if elapsed < 60.0:
        return "（刚刚测试）"
    minutes = max(1, int(elapsed // 60.0))
    return f"（{minutes} 分钟前测试）"


def is_preflight_required_ready(statuses: dict[str, str]) -> bool:
    """Return True when every required preflight item (excluding optional rows) is ``ok``."""
    return all(statuses.get(key) == "ok" for key in REQUIRED_PREFLIGHT_KEYS)


TTS_TIER_SHORT_ZH: dict[str, str] = {
    "low": "标准",
    "medium": "中档",
    "high": "高档",
    "xhigh": "超高档",
}
_TTS_TIER_DESC_ZH: dict[str, str] = {
    "low": "纯 CPU，无需独显",
    "medium": "显卡加速，回复更快",
    "high": "原生情感（模型就绪时）",
    "xhigh": "本地情绪语音（支持情绪向量与分段输出，默认使用 CPU）",
}
_TTS_TIER_SIZE_HINT_ZH: dict[str, str] = {
    "low": "标准档 GPT-SoVITS（CPU FP32，也是多轨捏声前置）",
    "medium": "中档 GPT-SoVITS（GPU FP32 加速）",
    "high": "首次需联网下载约 0.9 GB（含独立 GGML 组件，支持断点续传）",
    "xhigh": "确认模型许可后可下载约 3.5 GB 或离线导入（支持断点续传；多轨捏声另需标准档 GPT-SoVITS）",
}
_TTS_TIER_PLAIN_HINT_ZH: dict[str, str] = {
    "low": "安装后即可开口说话",
    "medium": "安装后即可开口说话",
    "high": "约 0.9 GB，安装后即可使用",
    "xhigh": "确认许可后下载或本地导入",
}


def populate_tts_tier_combo(
    combo: QComboBox,
    *,
    allowed_tiers: Any = None,
    tier_restrictions: Mapping[str, str] | None = None,
    current_tier: str = "low",
) -> None:
    """Populate a compact tier switcher respecting hardware allow-lists.

    Shared by the main-page selectors and the preflight voice row so every
    tier list shows the same labels, disabled states and tooltips.
    """
    from openvts_live.tts.capabilities import TTS_CAPABILITIES, TTS_TIER_ORDER
    from openvts_live.ui.widgets.voice_install_dialog import tier_friendly_tooltip

    allowed_set: set[str] | None = None
    if allowed_tiers is not None:
        allowed_set = {
            str(tier).strip().lower() for tier in allowed_tiers if str(tier).strip()
        }
        if not allowed_set:
            allowed_set = None
    restrictions = dict(tier_restrictions or {})

    combo.blockSignals(True)
    try:
        combo.clear()
        model = combo.model()
        for idx, tier_key in enumerate(TTS_TIER_ORDER):
            caps = TTS_CAPABILITIES[tier_key]
            short = TTS_TIER_SHORT_ZH.get(tier_key, tier_key)
            allowed = True if allowed_set is None else (tier_key in allowed_set)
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


def _resolve_guard_data_dir(
    audio_cfg: Any,
    *,
    data_dir: str | Path | None = None,
    install_root: str | Path | None = None,
) -> Path:
    if data_dir is not None and str(data_dir).strip():
        return Path(str(data_dir)).expanduser()
    raw_rt = str(getattr(audio_cfg, "tts_runtime_dir", "") or "").strip()
    if raw_rt:
        rt_path = Path(raw_rt).expanduser()
        if not rt_path.is_absolute():
            if install_root is not None and str(install_root).strip():
                base_root = Path(str(install_root)).expanduser()
            else:
                from openvts_live.storage.storage_policy import infer_install_root

                base_root = infer_install_root(Path.cwd() / "data")
            rt_path = base_root / rt_path
        if rt_path.name.lower() == "tts_runtime":
            return rt_path.parent
        return rt_path
    return Path("./data")


def tts_tier_runtime_ready(
    tier: str,
    audio_cfg: Any,
    *,
    data_dir: str | Path | None = None,
    install_root: str | Path | None = None,
    deep: bool = False,
) -> tuple[bool, str]:
    """Return (ready, reason_zh) for tier via the unified voice environment guard."""
    from openvts_live.storage.voice_env_guard import evaluate_tier_with_guard

    norm = str(tier or "low").strip().lower()
    runtime_dir = str(getattr(audio_cfg, "tts_runtime_dir", "") or "").strip() or None
    resolved_data = _resolve_guard_data_dir(
        audio_cfg,
        data_dir=data_dir,
        install_root=install_root,
    )
    ready, reason, _report = evaluate_tier_with_guard(
        norm,
        resolved_data,
        audio_config=audio_cfg,
        install_root=install_root,
        runtime_dir=runtime_dir,
        deep=deep,
    )
    return bool(ready), str(reason or "")


def _hardware_tier_gate(
    hardware_report: Any | None,
) -> tuple[list[str] | None, dict[str, str]]:
    if not isinstance(hardware_report, Mapping):
        return None, {}
    raw_allowed = hardware_report.get("allowed_tiers")
    allowed: list[str] | None = None
    if isinstance(raw_allowed, (list, tuple, set)):
        allowed = [
            str(tier).strip().lower() for tier in raw_allowed if str(tier).strip()
        ]
    raw_restrictions = hardware_report.get("tier_restrictions")
    restrictions = (
        dict(raw_restrictions) if isinstance(raw_restrictions, Mapping) else {}
    )
    return allowed, restrictions


def _resolve_gpu_vram_gb(hardware_report: Mapping[str, Any]) -> float:
    candidates: list[Any] = [hardware_report.get("effective_vram_mb")]
    best_gpu = hardware_report.get("best_gpu")
    if isinstance(best_gpu, Mapping):
        candidates.extend(
            [
                best_gpu.get("dedicated_vram_mb"),
                best_gpu.get("vram_mb"),
            ]
        )
        dedicated_bytes = best_gpu.get("dedicated_vram_bytes")
        if dedicated_bytes is not None:
            try:
                bytes_val = float(dedicated_bytes)
                if bytes_val > 0:
                    return bytes_val / (1024.0 ** 3)
            except (TypeError, ValueError):
                pass
    for value in candidates:
        if value is None:
            continue
        try:
            mb = float(value)
        except (TypeError, ValueError):
            continue
        if mb > 0:
            return mb / 1024.0
    return 0.0


def _format_gpu_hw_desc(gpu_name: str, gpu_vram_gb: float) -> str:
    name = str(gpu_name or "").strip()
    if name and gpu_vram_gb > 0:
        return f"{name} · {gpu_vram_gb:.1f} GB"
    if name:
        return name
    return ""


def _normalize_tier_key(tier: str) -> str:
    norm = str(tier or "low").strip().lower()
    return norm if norm in TTS_TIER_SHORT_ZH else "low"


def format_tts_tier_preflight_detail(
    *,
    tier: str,
    tier_ready: bool,
    recommended_tier: str,
    gpu_name: str,
    gpu_vram_gb: float,
) -> str:
    """Short plain-Chinese status line for the preflight voice row (no jargon)."""
    del gpu_name, gpu_vram_gb
    eff = _normalize_tier_key(tier)
    rec = _normalize_tier_key(recommended_tier)
    tier_zh = TTS_TIER_SHORT_ZH[eff]
    rec_zh = TTS_TIER_SHORT_ZH[rec]
    plain_hint = _TTS_TIER_PLAIN_HINT_ZH.get(eff, "安装后即可使用")
    if tier_ready:
        if eff == rec:
            return f"当前「{tier_zh}」已就绪，可以直接开播。"
        return f"当前「{tier_zh}」已就绪；硬件更推荐「{rec_zh}」。"
    if eff == rec:
        return f"当前「{tier_zh}」尚未安装（{plain_hint}）。"
    return f"当前「{tier_zh}」尚未安装；推荐切换「{rec_zh}」。"


def format_tts_tier_preflight_tooltip(
    *,
    tier: str,
    recommended_tier: str,
    gpu_name: str = "",
    gpu_vram_gb: float = 0.0,
) -> str:
    """Detailed tooltip (engine names, FP32, VRAM, download size) for the voice row."""
    from openvts_live.tts.capabilities import TTS_CAPABILITIES

    eff = _normalize_tier_key(tier)
    rec = _normalize_tier_key(recommended_tier)
    eff_caps = TTS_CAPABILITIES[eff]
    hw_desc = _format_gpu_hw_desc(gpu_name, gpu_vram_gb)
    lines = [
        f"当前档位：{TTS_TIER_SHORT_ZH[eff]}（{_TTS_TIER_DESC_ZH[eff]}）",
        f"技术细节：{eff_caps.label_zh}",
    ]
    if hw_desc:
        lines.append(f"检测显卡：{hw_desc}")
    size_hint = _TTS_TIER_SIZE_HINT_ZH.get(eff, "")
    if size_hint:
        lines.append(f"下载与前置：{size_hint}")
    if rec != eff:
        rec_caps = TTS_CAPABILITIES[rec]
        lines.append(
            f"硬件推荐：{TTS_TIER_SHORT_ZH[rec]}（{_TTS_TIER_DESC_ZH[rec]}）"
            f" · {rec_caps.label_zh}"
        )
    return "\n".join(lines)


_MAX_LLM_PROBES = 12
_ACTIVE_PREFLIGHT_WORKERS: set[Any] = set()


class _PreflightWorker(QThread):
    """Unparented worker running device enumeration & disk readiness off the GUI thread."""

    snapshot_ready = Signal(int, object)

    def __init__(
        self,
        repo: AssetRepository,
        gen: int,
        *,
        vts_ready: bool,
        hardware_report: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(None)
        self._repo = repo
        self._gen = gen
        self._vts_ready = vts_ready
        self._hardware_report = (
            hardware_report if isinstance(hardware_report, Mapping) else None
        )
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._hardware_report is not None:
                snapshot: dict[str, Any] = collect_preflight_snapshot(
                    self._repo,
                    vts_ready=self._vts_ready,
                    hardware_report=self._hardware_report,
                    cancel_event=self._cancel_event,
                )
            else:
                snapshot = collect_preflight_snapshot(
                    self._repo,
                    vts_ready=self._vts_ready,
                    cancel_event=self._cancel_event,
                )
            if self._cancel_event.is_set() or bool(snapshot.get("cancelled")):
                return
        except Exception as exc:
            if self._cancel_event.is_set():
                return
            logger.warning("Preflight check failed: %s", exc)
            snapshot = {"error": str(exc) or type(exc).__name__}
        # Emit failures too so the UI never stays stuck on 「检查中…」.
        self.snapshot_ready.emit(self._gen, snapshot)


class _LLMPingWorker(QObject):
    """Daemon-thread worker running ``sniff_and_ping_llm`` with real asyncio cancellation.

    Uses a Python daemon ``threading.Thread`` instead of ``QThread`` so closing the dialog
    or exiting the process while a network socket hangs can never abort with ``0xC0000409``
    (``QThread: Destroyed while thread is still running``).
    """

    probe_finished = Signal(int, object, object)
    finished = Signal()

    def __init__(
        self,
        *,
        gen: int,
        cfg: AppConfig,
        ping_handler: Callable[..., PingResult] | None = None,
    ) -> None:
        super().__init__(None)
        self._gen = gen
        self._cfg = cfg
        self._ping_handler = ping_handler
        self._state_lock = threading.Lock()
        self._cancelled = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[Any] | None = None

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            thread = threading.Thread(
                target=self._run_thread,
                name="openvts-llm-ping",
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def isRunning(self) -> bool:  # noqa: N802
        with self._state_lock:
            thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def wait(self, timeout_ms: int = -1) -> bool:
        with self._state_lock:
            thread = self._thread
        if thread is None:
            return True
        if timeout_ms < 0:
            thread.join()
        else:
            thread.join(timeout=max(0, int(timeout_ms)) / 1000.0)
        return not thread.is_alive()

    def request_cancel(self) -> None:
        with self._state_lock:
            self._cancelled = True
            loop = self._loop
            task = self._task
        if loop is not None and task is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def _run_thread(self) -> None:
        llm = self._cfg.llm
        model = (llm.chat.model or "").strip()
        result: PingResult | None = None
        try:
            with self._state_lock:
                cancelled = self._cancelled
            if cancelled:
                return
            if self._ping_handler is not None:
                result = self._ping_handler(
                    base_url=llm.base_url,
                    api_key=llm.api_key,
                    protocol=llm.protocol,
                    model=model,
                    provider_id=llm.provider_id,
                )
            else:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    task = loop.create_task(
                        sniff_and_ping_llm(
                            base_url=llm.base_url,
                            api_key=llm.api_key,
                            protocol=llm.protocol,
                            model=model,
                            provider_id=llm.provider_id,
                        )
                    )
                    with self._state_lock:
                        self._loop = loop
                        self._task = task
                        already_cancelled = self._cancelled
                    if already_cancelled:
                        task.cancel()
                    result = loop.run_until_complete(task)
                finally:
                    with self._state_lock:
                        self._task = None
                        self._loop = None
                    with contextlib.suppress(Exception):
                        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                        for t in pending:
                            t.cancel()
                        if pending:
                            loop.run_until_complete(
                                asyncio.gather(*pending, return_exceptions=True)
                            )
                    with contextlib.suppress(Exception):
                        loop.close()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            with self._state_lock:
                if self._cancelled:
                    return
            logger.warning("Preflight LLM probe failed: %s", exc)
            result = PingResult(
                ok=False,
                normalized_url=llm.base_url,
                message=f"测试失败：{redact_secret(str(exc), llm.api_key)}",
            )
        finally:
            with self._state_lock:
                cancelled = self._cancelled
            if (not cancelled) and result is not None:
                with contextlib.suppress(RuntimeError):
                    self.probe_finished.emit(self._gen, self._cfg, result)
            with contextlib.suppress(RuntimeError):
                self.finished.emit()


def drain_active_preflight_workers(*, wait_ms: int = 1500) -> int:
    """Wait briefly for in-flight preflight check/ping workers to exit cleanly.

    Returns the number of non-daemon ``QThread`` workers still running after the wait
    window. Cancelled daemon ``_LLMPingWorker`` threads cannot abort Qt on process exit
    and are detached from ``_ACTIVE_PREFLIGHT_WORKERS`` once the wait window elapses.
    """
    import time as _time

    from PySide6.QtWidgets import QApplication

    workers: list[Any] = []
    for w in list(_ACTIVE_PREFLIGHT_WORKERS):
        try:
            if w.isRunning():
                workers.append(w)
            else:
                _ACTIVE_PREFLIGHT_WORKERS.discard(w)
        except RuntimeError:
            _ACTIVE_PREFLIGHT_WORKERS.discard(w)
    for w in workers:
        with contextlib.suppress(RuntimeError):
            if hasattr(w, "request_cancel"):
                w.request_cancel()
    deadline = _time.monotonic() + max(0, int(wait_ms)) / 1000.0
    for w in workers:
        rem = max(0, int((deadline - _time.monotonic()) * 1000))
        with contextlib.suppress(RuntimeError):
            if w.isRunning():
                w.wait(rem)
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    remaining = 0
    for w in list(_ACTIVE_PREFLIGHT_WORKERS):
        try:
            if not w.isRunning():
                _ACTIVE_PREFLIGHT_WORKERS.discard(w)
            elif isinstance(w, _LLMPingWorker):
                # Daemon thread was already cancelled; detach so it never blocks shutdown
                # or leaks in the global active set.
                _ACTIVE_PREFLIGHT_WORKERS.discard(w)
            else:
                remaining += 1
        except RuntimeError:
            _ACTIVE_PREFLIGHT_WORKERS.discard(w)
    return remaining


def collect_preflight_snapshot(
    repo: AssetRepository,
    *,
    vts_ready: bool,
    hardware_report: Mapping[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run all local preflight probes (safe to call from a background thread)."""
    from openvts_live.storage.hardware import probe_hardware, resolve_allowed_tts_tier

    def _cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    def _cancelled_result() -> dict[str, Any]:
        return {"cancelled": True}

    if _cancelled():
        return _cancelled_result()
    cfg = repo.load_config()
    llm_state, llm_reason, llm_checked_at = get_llm_probe_info(repo, cfg)
    data_root = _resolve_guard_data_dir(
        cfg.audio,
        data_dir=getattr(repo, "base_dir", None) or getattr(repo, "data_dir", None),
    )
    rt_meta: dict[str, Any] = {}
    rt_blocked = False
    try:
        from openvts_live.storage.voice_env_guard import resolve_voice_runtime_dir

        rt_meta = resolve_voice_runtime_dir(
            data_root,
            audio_config=cfg.audio,
            runtime_dir=str(cfg.audio.tts_runtime_dir or "").strip() or None,
        )
        rt_blocked = bool(
            rt_meta.get("blocked")
            or not rt_meta.get("inside_install_root")
            or rt_meta.get("unsafe_reparse")
        )
    except Exception:
        logger.debug("Voice runtime dir resolution failed in preflight", exc_info=True)

    if _cancelled():
        return _cancelled_result()
    if rt_blocked:
        readiness = get_ui_voice_model_readiness(
            cfg.audio.tts_runtime_dir,
            cfg.audio.stt_models_dir,
            probe_tts=False,
        )
    else:
        readiness = get_ui_voice_model_readiness(
            cfg.audio.tts_runtime_dir,
            cfg.audio.stt_models_dir,
            audio_config=cfg.audio,
        )
    if _cancelled():
        return _cancelled_result()
    hw_report: Mapping[str, Any] = (
        hardware_report if isinstance(hardware_report, Mapping) else probe_hardware()
    )
    if _cancelled():
        return _cancelled_result()
    raw_tier = str(cfg.audio.tts_tier or "low").strip().lower()
    try:
        effective_tier, _dg, _rsn = resolve_allowed_tts_tier(
            raw_tier, hardware_report=hw_report
        )
    except Exception:
        effective_tier = _normalize_tier_key(raw_tier)
    recommended_tier = _normalize_tier_key(
        str(hw_report.get("recommended_tier") or "low")
    )
    allowed_tiers, restrictions = _hardware_tier_gate(hw_report)
    best_gpu = hw_report.get("best_gpu")
    gpu_name = (
        str(best_gpu.get("name") or "").strip()
        if isinstance(best_gpu, Mapping)
        else ""
    )
    gpu_vram_gb = _resolve_gpu_vram_gb(hw_report)
    tts_tier_ready = False
    tts_tier_reason = ""
    voice_guard_summary: dict[str, Any] = {}
    try:
        from openvts_live.storage.voice_env_guard import evaluate_tier_with_guard

        tts_tier_ready, tts_tier_reason, guard_report = evaluate_tier_with_guard(
            effective_tier,
            data_root,
            audio_config=cfg.audio,
            runtime_dir=str(cfg.audio.tts_runtime_dir or "").strip() or None,
            deep=False,
        )
        guard = (guard_report.get("tiers") or {}).get(effective_tier) or {}
        guard_detail = guard.get("detail") if isinstance(guard.get("detail"), Mapping) else {}
        guard_status = str(guard.get("status") or "")
        guard_reasons = [str(r) for r in (guard.get("reasons") or []) if str(r).strip()]
        guard_actions = [str(a) for a in (guard.get("actions") or []) if str(a).strip()]
        voice_guard_summary = {
            "status": guard_status,
            "tier": str(guard.get("tier") or effective_tier),
            "engine": str(guard.get("engine") or ""),
            "backend": str(guard.get("backend") or ""),
            "reasons": guard_reasons,
            "actions": guard_actions,
            "language_supported": bool(guard_detail.get("language_supported", True)),
            "jp_unsupported": bool(guard_detail.get("jp_unsupported", False)),
            "runtime_dir": str(guard_report.get("runtime_root") or rt_meta.get("path") or ""),
            "blocked": bool(guard_report.get("blocked") or rt_blocked),
            "migration_hint": str(
                guard_report.get("migration_hint") or rt_meta.get("migration_hint") or ""
            ),
        }
        if rt_blocked:
            tts_tier_ready = False
            if not tts_tier_reason:
                tts_tier_reason = str(rt_meta.get("migration_hint") or voice_gate_user_hint(None))
    except Exception:
        logger.debug("Voice environment guard evaluation failed in preflight", exc_info=True)
        if rt_blocked:
            tts_tier_ready = False
            tts_tier_reason = str(rt_meta.get("migration_hint") or voice_gate_user_hint(None))
            voice_guard_summary = {
                "status": "unverified",
                "tier": effective_tier,
                "engine": "",
                "backend": "blocked",
                "reasons": [tts_tier_reason],
                "actions": [tts_tier_reason],
                "runtime_dir": str(rt_meta.get("path") or cfg.audio.tts_runtime_dir or ""),
                "blocked": True,
                "migration_hint": tts_tier_reason,
            }
    if _cancelled():
        return _cancelled_result()
    try:
        in_devices = list_input_devices()
    except Exception:
        in_devices = []
    if _cancelled():
        return _cancelled_result()
    vc_names = detect_virtual_cable_devices()
    if _cancelled():
        return _cancelled_result()
    return {
        "llm_state": llm_state,
        "llm_reason": llm_reason,
        "llm_checked_at": llm_checked_at,
        "llm_provider_id": str(cfg.llm.provider_id or "").strip().lower(),
        "tts_ready": bool(tts_tier_ready),
        "tts_tier_ready": bool(tts_tier_ready),
        "tts_tier_reason": tts_tier_reason,
        "tts_tier_raw": raw_tier,
        "tts_tier_effective": effective_tier,
        "tts_recommended_tier": recommended_tier,
        "tts_gpu_name": gpu_name,
        "tts_gpu_vram_gb": gpu_vram_gb,
        "tts_allowed_tiers": list(allowed_tiers or []),
        "tts_tier_restrictions": restrictions,
        "voice_env_guard": voice_guard_summary,
        "stt_ready": bool(
            readiness.get(
                "stt_all_ready",
                bool(readiness.get("stt_ready") and readiness.get("vad_ready")),
            )
        ),
        "vts_ready": bool(vts_ready),
        "in_devices": in_devices,
        "vc_names": vc_names,
    }


def record_llm_probe_result(
    repo: AssetRepository,
    *,
    provider_id: str,
    protocol: LLMProtocol | str,
    base_url: str,
    api_key: str,
    model: str,
    ok: bool,
    message: str = "",
) -> str:
    """Persist the outcome of an LLM probe inside a pruned per-signature map."""
    sig = llm_connection_signature(
        provider_id=provider_id,
        protocol=protocol,
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    safe_msg = redact_secret(str(message or ""), api_key) if message else ""
    checked_at = datetime.now(UTC).isoformat(timespec="seconds")
    entry = {
        "ok": bool(ok),
        "reason": "" if ok else shorten_error_reason(safe_msg, max_len=60),
        "checked_at": checked_at,
    }
    prefs = load_ui_prefs(repo)
    raw_probes = prefs.get("llm_probes")
    probes: dict[str, dict[str, Any]] = (
        {str(k): v for k, v in raw_probes.items() if isinstance(v, dict)}
        if isinstance(raw_probes, dict)
        else {}
    )
    # Migrate legacy single-slot entry without losing it.
    legacy = prefs.get("llm_probe")
    if isinstance(legacy, dict) and legacy.get("signature"):
        leg_sig = str(legacy["signature"])
        probes.setdefault(
            leg_sig,
            {
                "ok": bool(legacy.get("ok")),
                "reason": str(legacy.get("reason") or ""),
                "checked_at": str(legacy.get("checked_at") or ""),
            },
        )
    probes.pop(sig, None)
    probes[sig] = entry
    while len(probes) > _MAX_LLM_PROBES:
        oldest_key = next(iter(probes))
        probes.pop(oldest_key, None)
    prefs["llm_probes"] = probes
    # Remove legacy single slot so unsaved probes can never mask the saved config.
    prefs.pop("llm_probe", None)
    save_ui_prefs(repo, prefs)
    return sig


def get_llm_probe_info(repo: AssetRepository, cfg: AppConfig) -> tuple[str, str, str]:
    """Return ``(state, reason, checked_at)`` where state is unconfigured/untested/ok/failed."""
    if not is_llm_fields_configured(
        provider_id=cfg.llm.provider_id,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
    ):
        return "unconfigured", "还没有填写大模型地址或 API Key", ""
    sig = config_llm_signature(cfg)
    prefs = load_ui_prefs(repo)
    entry: dict[str, Any] | None = None
    raw_probes = prefs.get("llm_probes")
    if isinstance(raw_probes, dict):
        candidate = raw_probes.get(sig)
        if isinstance(candidate, dict):
            entry = candidate
    if entry is None:
        legacy = prefs.get("llm_probe")
        if isinstance(legacy, dict) and str(legacy.get("signature") or "") == sig:
            entry = legacy
    if entry is None:
        return "untested", "尚未测试连接", ""
    checked_at = str(entry.get("checked_at") or "")
    if bool(entry.get("ok")):
        return "ok", "", checked_at
    return "failed", str(entry.get("reason") or "上次连接测试未通过"), checked_at


def get_llm_probe_state(repo: AssetRepository, cfg: AppConfig) -> tuple[str, str]:
    """Return ``(state, reason)`` where state is unconfigured / untested / ok / failed."""
    state, reason, _checked_at = get_llm_probe_info(repo, cfg)
    return state, reason


def detect_virtual_cable_devices(output_devices: list[Any] | None = None) -> list[str]:
    """Return names of detected virtual audio cable devices (e.g. VB-Cable / VoiceMeeter)."""
    if output_devices is None:
        try:
            output_devices = list_output_devices()
        except Exception:
            return []
    found: list[str] = []
    seen: set[str] = set()
    keywords = ("vb-cable", "cable input", "voicemeeter", "virtual cable")
    for dev in output_devices:
        raw_name = (
            getattr(dev, "name", "")
            or (dev.get("name", "") if isinstance(dev, dict) else "")
        )
        name = str(raw_name)
        cleaned = name.strip()
        if not cleaned or cleaned in seen:
            continue
        is_vc = bool(
            getattr(dev, "is_virtual_cable", False)
            if not isinstance(dev, dict)
            else dev.get("is_virtual_cable", False)
        )
        lowered = cleaned.lower()
        if is_vc or any(kw in lowered for kw in keywords):
            found.append(cleaned)
            seen.add(cleaned)
    return found


class _CheckRow(QFrame):
    """Single row in the preflight checklist."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PreflightRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(12)
        self._layout = layout

        self.icon_label = QLabel("⚠", self)
        self.icon_label.setFixedWidth(26)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.icon_label)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.title_label = QLabel(title, self)
        self.title_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; color: #111827; "
            "border: none; background: transparent;"
        )
        text_col.addWidget(self.title_label)

        self.detail_label = QLabel("", self)
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet(
            "font-size: 12px; color: #4b5563; border: none; background: transparent;"
        )
        text_col.addWidget(self.detail_label)
        layout.addLayout(text_col, 1)

        self.action_btn = PushButton("", self)
        self.action_btn.setVisible(False)
        layout.addWidget(self.action_btn)

    def insert_secondary_widget(self, widget: QWidget) -> None:
        """Insert an auxiliary widget immediately to the left of ``action_btn``."""
        idx = self._layout.indexOf(self.action_btn)
        if idx >= 0:
            self._layout.insertWidget(idx, widget)
        else:
            self._layout.addWidget(widget)

    def set_result(
        self,
        status: str,
        detail: str,
        *,
        action_text: str = "",
        action_enabled: bool = True,
    ) -> None:
        level = status if status in _STATUS_ICON else "warn"
        self.icon_label.setText(_STATUS_ICON[level])
        self.icon_label.setStyleSheet(_STATUS_STYLE[level])
        self.detail_label.setText(detail)
        self.setStyleSheet(
            f"QFrame#PreflightRow {{ background-color: {_ROW_BG[level]}; "
            f"border: 1px solid {_ROW_BORDER[level]}; border-radius: 8px; }}"
        )
        self.action_btn.setText(action_text)
        self.action_btn.setVisible(bool(action_text))
        self.action_btn.setEnabled(bool(action_enabled))


class PreflightCheckPanel(QWidget):
    """Non-blocking 「开播前检查」 checklist with live refresh and inline fix actions."""

    open_settings_requested = Signal(str)
    llm_settings_requested = Signal(str, str)
    tts_tier_change_requested = Signal(str)
    reconnect_vts_requested = Signal()
    install_tts_requested = Signal()
    install_stt_requested = Signal()
    install_all_voice_requested = Signal()
    llm_quick_config_submitted = Signal(str, str)
    llm_probe_finished = Signal(bool, str)
    snapshot_applied = Signal(int, bool)

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        async_check: bool = True,
        route_to_settings: bool = False,
        ping_handler: Callable[..., PingResult] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._vts_controller = vts_controller
        self._async_check = bool(async_check)
        self._route_to_settings = bool(route_to_settings)
        self._ping_handler = ping_handler
        self._hardware_report = hardware_report
        self._llm_quick_dirty = False
        self._tts_action_kind: str = "install"
        self._tts_language_unsupported: bool = False
        self._rows: dict[str, _CheckRow] = {}
        self._last_results: dict[str, str] = {}
        self._recheck_gen = 0
        self._llm_probe_gen = 0
        self._worker: _PreflightWorker | None = None
        self._llm_ping_worker: _LLMPingWorker | None = None
        self._build_ui()
        self.recheck(sync=not self._async_check)

    def set_vts_controller(self, controller: Any | None) -> None:
        """Attach or update the live ``VTSController``."""
        self._vts_controller = controller
        self.recheck(sync=not self._async_check)

    def _has_receivers(self, signature: str) -> bool:
        try:
            return int(self.receivers(SIGNAL(signature))) > 0
        except Exception:
            return False

    def _has_llm_settings_receivers(self) -> bool:
        try:
            method = QMetaMethod.fromSignal(self.llm_settings_requested)
        except Exception:
            method = None
        if method is not None and not method.isValid():
            return False
        return self._has_receivers("llm_settings_requested(QString,QString)")

    def _on_llm_settings_action_clicked(self) -> None:
        if self.llm_quick_config_bar.isHidden():
            # Configured rows have no quick-edit draft; open Settings on the saved config.
            provider_id = ""
            api_key = ""
        else:
            provider_id = str(self.llm_quick_provider_combo.currentData() or "")
            api_key = self.llm_quick_api_key_edit.text().strip()
        if self._has_llm_settings_receivers():
            self.llm_settings_requested.emit(provider_id, api_key)
            return
        self.open_settings_requested.emit("llm")

    def _on_tts_tier_combo_changed(self, _index: int = -1) -> None:
        tier = str(self.tts_tier_combo.currentData() or "").strip().lower()
        if not tier:
            return
        self.tts_tier_change_requested.emit(tier)

    def _initial_tts_tier_state(self) -> tuple[str, list[str] | None, dict[str, str]]:
        allowed, restrictions = _hardware_tier_gate(self._hardware_report)
        try:
            raw_tier = str(
                self.repo.load_config().audio.tts_tier or "low"
            ).strip().lower()
        except Exception:
            raw_tier = "low"
        if not isinstance(self._hardware_report, Mapping):
            return _normalize_tier_key(raw_tier), allowed, restrictions
        from openvts_live.storage.hardware import resolve_allowed_tts_tier

        try:
            effective_tier, _dg, _rsn = resolve_allowed_tts_tier(
                raw_tier, hardware_report=self._hardware_report
            )
        except Exception:
            effective_tier = _normalize_tier_key(raw_tier)
        return _normalize_tier_key(effective_tier), allowed, restrictions

    def _on_tts_action_clicked(self) -> None:
        if self._tts_action_kind == "switch_language" or self._tts_language_unsupported:
            self.open_settings_requested.emit("voice:language")
            return
        if not self._route_to_settings and self._has_receivers("install_tts_requested()"):
            self.install_tts_requested.emit()
            return
        self.open_settings_requested.emit("voice:tts")

    def _on_stt_action_clicked(self) -> None:
        if not self._route_to_settings and self._has_receivers("install_stt_requested()"):
            self.install_stt_requested.emit()
            return
        self.open_settings_requested.emit("voice:stt")

    def _on_install_all_voice_clicked(self) -> None:
        if not self._route_to_settings and self._has_receivers("install_all_voice_requested()"):
            self.install_all_voice_requested.emit()
            return
        self.open_settings_requested.emit("voice:both")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(10)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("开播前检查", self)
        title.setStyleSheet(TITLE_TEXT_STYLE)
        title_col.addWidget(title)
        subtitle = QLabel("逐项看看准备好了没有；暂未完成也可以先跳过体验。", self)
        subtitle.setStyleSheet(MUTED_TEXT_STYLE)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)

        self.summary_label = QLabel("", self)
        self.summary_label.setStyleSheet(SUBTITLE_TEXT_STYLE)
        header.addWidget(self.summary_label)

        self.recheck_btn = PushButton("重新检查", self)
        self.recheck_btn.clicked.connect(self.recheck)
        header.addWidget(self.recheck_btn)
        root.addLayout(header)

        card, card_layout = make_card(self, margins=(12, 12, 12, 12))
        card_layout.setSpacing(8)

        row_specs = (
            ("llm", "大模型", self._on_llm_settings_action_clicked),
            ("tts", "说话声音", self._on_tts_action_clicked),
            ("stt", "听音识别", self._on_stt_action_clicked),
            ("vts", "VTube Studio", lambda: self.reconnect_vts_requested.emit()),
            ("mic", "麦克风", lambda: self.open_settings_requested.emit("voice:stt")),
            (
                "virtual_cable",
                "虚拟声卡（可选）",
                lambda: self.open_settings_requested.emit("voice:stt"),
            ),
        )
        for key, label, slot in row_specs:
            row = _CheckRow(label, card)
            row.action_btn.clicked.connect(lambda _checked=False, cb=slot: cb())
            self._rows[key] = row
            card_layout.addWidget(row)

            if key == "llm":
                self.llm_test_btn = PushButton("测试连接", row)
                self.llm_test_btn.setVisible(False)
                self.llm_test_btn.clicked.connect(self._on_llm_test_clicked)
                row.insert_secondary_widget(self.llm_test_btn)

                self.llm_quick_config_bar = self._build_llm_quick_config_bar(card)
                self.llm_quick_config_bar.setVisible(False)
                card_layout.addWidget(self.llm_quick_config_bar)
            elif key == "tts":
                self.tts_tier_combo = QComboBox(row)
                self.tts_tier_combo.setMinimumWidth(110)
                self.tts_tier_combo.setMinimumHeight(28)
                self.tts_tier_combo.setToolTip("直接切换说话声音档位（无需打开设置）")
                init_tier, init_allowed, init_restrictions = (
                    self._initial_tts_tier_state()
                )
                populate_tts_tier_combo(
                    self.tts_tier_combo,
                    allowed_tiers=init_allowed,
                    tier_restrictions=init_restrictions,
                    current_tier=init_tier,
                )
                self.tts_tier_combo.currentIndexChanged.connect(
                    self._on_tts_tier_combo_changed
                )
                row.insert_secondary_widget(self.tts_tier_combo)
            elif key == "stt":
                self.install_all_voice_banner = self._build_install_all_voice_banner(card)
                self.install_all_voice_banner.setVisible(False)
                card_layout.addWidget(self.install_all_voice_banner)

        root.addWidget(card)

    def _build_llm_quick_config_bar(self, parent: QWidget) -> QFrame:
        bar = QFrame(parent)
        bar.setObjectName("LLMQuickConfigBar")
        bar.setStyleSheet(
            "QFrame#LLMQuickConfigBar { background-color: #f8fafc; "
            "border: 1px dashed #cbd5e1; border-radius: 8px; }"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        self.llm_quick_provider_combo = QComboBox(bar)
        for preset_id, preset in LATEST_2026_PROVIDER_PRESETS.items():
            if preset_id == "custom":
                continue
            self.llm_quick_provider_combo.addItem(preset.display_name, preset_id)
        self.llm_quick_provider_combo.currentIndexChanged.connect(
            self._on_quick_provider_user_changed
        )
        layout.addWidget(self.llm_quick_provider_combo)

        self.llm_quick_api_key_edit = QLineEdit(bar)
        self.llm_quick_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.llm_quick_api_key_edit.setPlaceholderText("粘贴 API Key…")
        self.llm_quick_api_key_edit.textEdited.connect(self._on_quick_api_key_edited)
        self.llm_quick_api_key_edit.returnPressed.connect(self._on_llm_quick_save_clicked)
        layout.addWidget(self.llm_quick_api_key_edit, 1)

        self.llm_quick_save_btn = PrimaryPushButton("保存并测试", bar)
        self.llm_quick_save_btn.clicked.connect(self._on_llm_quick_save_clicked)
        layout.addWidget(self.llm_quick_save_btn)

        self.llm_quick_advanced_btn = PushButton("高级设置", bar)
        self.llm_quick_advanced_btn.setToolTip("打开完整大模型设置（支持自定义接口地址与模型）")
        self.llm_quick_advanced_btn.clicked.connect(self._on_llm_settings_action_clicked)
        layout.addWidget(self.llm_quick_advanced_btn)
        self._on_quick_provider_changed()
        return bar

    def _build_install_all_voice_banner(self, parent: QWidget) -> QFrame:
        banner = QFrame(parent)
        banner.setObjectName("InstallAllVoiceBanner")
        banner.setStyleSheet(
            "QFrame#InstallAllVoiceBanner { background-color: #eff6ff; "
            "border: 1px solid #bfdbfe; border-radius: 8px; }"
        )
        layout = QHBoxLayout(banner)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(10)

        label = QLabel("「说话声音」和「听音识别」都尚未准备，可以一次全部安装。", banner)
        label.setWordWrap(True)
        label.setStyleSheet(
            "font-size: 12px; color: #1e40af; font-weight: 600; "
            "border: none; background: transparent;"
        )
        layout.addWidget(label, 1)

        self.install_all_voice_btn = PrimaryPushButton("一键安装声音组件", banner)
        self.install_all_voice_btn.setToolTip("同时安装「说话声音」与「听音识别」两个组件")
        self.install_all_voice_btn.clicked.connect(self._on_install_all_voice_clicked)
        layout.addWidget(self.install_all_voice_btn)
        return banner

    def _on_quick_provider_changed(self) -> None:
        provider_id = str(self.llm_quick_provider_combo.currentData() or "deepseek")
        preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
        if preset is not None and not preset.api_key_required:
            self.llm_quick_api_key_edit.setPlaceholderText("本地运行无需 API Key（可留空）")
        else:
            self.llm_quick_api_key_edit.setPlaceholderText("粘贴 API Key…")

    def _on_quick_provider_user_changed(self) -> None:
        self._llm_quick_dirty = True
        self._on_quick_provider_changed()

    def _on_quick_api_key_edited(self, _text: str = "") -> None:
        self._llm_quick_dirty = True

    def _sync_llm_quick_provider(self, provider_id: str, *, force: bool = False) -> None:
        pid = str(provider_id or "").strip().lower()
        if not pid:
            return
        if self._llm_quick_dirty and not force:
            return
        idx = self.llm_quick_provider_combo.findData(pid)
        if idx < 0:
            return
        changed = idx != self.llm_quick_provider_combo.currentIndex()
        self.llm_quick_provider_combo.blockSignals(True)
        try:
            self.llm_quick_provider_combo.setCurrentIndex(idx)
        finally:
            self.llm_quick_provider_combo.blockSignals(False)
        if changed or force:
            self._on_quick_provider_changed()
        if force:
            self._llm_quick_dirty = False

    def reset_llm_quick_bar_from_saved_config(self) -> None:
        """Re-sync the quick LLM bar with the provider saved in config.yaml."""
        self._llm_quick_dirty = False
        try:
            cfg = self.repo.load_config()
        except Exception:
            return
        self._sync_llm_quick_provider(str(cfg.llm.provider_id or ""), force=True)
        self.llm_quick_api_key_edit.clear()

    def _on_llm_quick_save_clicked(self) -> None:
        provider_id = str(self.llm_quick_provider_combo.currentData() or "deepseek")
        api_key = self.llm_quick_api_key_edit.text().strip()
        preset = LATEST_2026_PROVIDER_PRESETS.get(provider_id)
        if preset is None:
            return
        if preset.api_key_required and not api_key:
            self._rows["llm"].set_result(
                "error",
                "请先填写 API Key，再点击「保存并测试」。",
                action_text="去设置",
            )
            return

        cfg = self.repo.load_config()
        cfg.llm.provider_id = preset.id
        cfg.llm.protocol = preset.protocol
        cfg.llm.base_url = preset.base_url
        cfg.llm.api_key = api_key
        if preset.models:
            default_model = preset.models[0]
            cfg.llm.chat.model = default_model
            cfg.llm.role_and_ingest.model = default_model
            cfg.llm.consolidation.model = default_model
        self.repo.save_config(cfg)
        self._llm_quick_dirty = False
        self.llm_quick_api_key_edit.clear()
        self.llm_quick_config_bar.setVisible(False)
        prev_gen = self._llm_probe_gen
        self.llm_quick_config_submitted.emit(provider_id, api_key)
        # PreflightDialog unconditionally forwards llm_quick_config_submitted, so check
        # whether a host handler actually started a probe during emit to avoid duplicates.
        if self._llm_probe_gen == prev_gen:
            self._start_llm_probe(cfg)

    def _on_llm_test_clicked(self) -> None:
        cfg = self.repo.load_config()
        if not is_llm_fields_configured(
            provider_id=cfg.llm.provider_id,
            base_url=cfg.llm.base_url,
            api_key=cfg.llm.api_key,
        ):
            self.llm_quick_config_bar.setVisible(True)
            return
        self._start_llm_probe(cfg)

    def _stop_llm_ping_worker(self) -> None:
        worker = self._llm_ping_worker
        self._llm_ping_worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.probe_finished.disconnect(self._on_llm_probe_finished)
        with contextlib.suppress(RuntimeError, TypeError):
            worker.finished.disconnect(self._on_llm_ping_worker_finished)
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                _ACTIVE_PREFLIGHT_WORKERS.add(worker)
            else:
                _ACTIVE_PREFLIGHT_WORKERS.discard(worker)

    def _start_llm_probe(self, cfg: AppConfig) -> None:
        self._stop_llm_ping_worker()
        self._llm_probe_gen += 1
        gen = self._llm_probe_gen
        self.llm_test_btn.setVisible(True)
        self.llm_test_btn.setEnabled(False)
        self.llm_test_btn.setText("测试中…")
        self._rows["llm"].set_result(
            "warn",
            "正在测试大模型连接，请稍候…",
            action_text="查看设置",
        )
        worker = _LLMPingWorker(
            gen=gen,
            cfg=cfg,
            ping_handler=self._ping_handler,
        )
        _ACTIVE_PREFLIGHT_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREFLIGHT_WORKERS.discard(w))
        worker.finished.connect(self._on_llm_ping_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.probe_finished.connect(self._on_llm_probe_finished)
        self._llm_ping_worker = worker
        worker.start()

    def _on_llm_ping_worker_finished(self) -> None:
        worker = self.sender()
        if not isinstance(worker, _LLMPingWorker) or self._llm_ping_worker is not worker:
            return
        self._llm_ping_worker = None
        self.llm_test_btn.setEnabled(True)
        self.llm_test_btn.setText("测试连接")

    def _on_llm_probe_finished(self, gen: int, cfg_obj: object, result_obj: object) -> None:
        if gen != self._llm_probe_gen:
            return
        self._llm_ping_worker = None
        self.llm_test_btn.setEnabled(True)
        self.llm_test_btn.setText("测试连接")
        if not isinstance(cfg_obj, AppConfig):
            return
        ok = bool(getattr(result_obj, "ok", False))
        msg = str(getattr(result_obj, "message", "") or "")
        record_llm_probe_result(
            self.repo,
            provider_id=cfg_obj.llm.provider_id,
            protocol=cfg_obj.llm.protocol,
            base_url=cfg_obj.llm.base_url,
            api_key=cfg_obj.llm.api_key,
            model=cfg_obj.llm.chat.model,
            ok=ok,
            message=msg,
        )
        state, reason, checked_at = get_llm_probe_info(self.repo, cfg_obj)
        self._apply_llm_row(state, reason, checked_at)
        self._update_summary_label()
        if config_llm_signature(self.repo.load_config()) == config_llm_signature(cfg_obj):
            self.llm_probe_finished.emit(ok, msg)

    def wait_for_llm_probe(self, timeout_ms: int = 3000) -> bool:
        """Wait for an in-flight inline LLM probe and pump Qt events (helpful in tests)."""
        from PySide6.QtWidgets import QApplication

        worker = self._llm_ping_worker
        if worker is None:
            return True
        ok = True
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                ok = worker.wait(max(0, int(timeout_ms)))
        app = QApplication.instance()
        if app is not None:
            for _ in range(5):
                app.processEvents()
        return ok

    def statuses(self) -> dict[str, str]:
        """Return the latest ``{key: ok|warn|error}`` snapshot."""
        return dict(self._last_results)

    def all_required_ready(self) -> bool:
        """Return True when all required rows (excluding optional rows) are ready."""
        return is_preflight_required_ready(self._last_results)

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.snapshot_ready.disconnect(self._on_worker_snapshot)
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                _ACTIVE_PREFLIGHT_WORKERS.add(worker)

    def shutdown_worker(self) -> None:
        """Cancel any in-flight background preflight or LLM ping workers."""
        self._stop_worker()
        self._stop_llm_ping_worker()
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("重新检查")
        self.llm_test_btn.setEnabled(True)
        self.llm_test_btn.setText("测试连接")

    def wait_for_recheck(self, timeout_ms: int = 3000) -> bool:
        """Wait for an in-flight async recheck and pump Qt events (helpful in tests)."""
        from PySide6.QtWidgets import QApplication

        worker = self._worker
        if worker is None:
            return True
        ok = True
        with contextlib.suppress(RuntimeError):
            if worker.isRunning():
                ok = worker.wait(max(0, int(timeout_ms)))
        app = QApplication.instance()
        if app is not None:
            for _ in range(5):
                app.processEvents()
        return ok

    def recheck(self, *, sync: bool | None = None) -> dict[str, str]:
        """Re-run all local readiness checks (off the GUI thread by default)."""
        use_sync = (not self._async_check) if sync is None else bool(sync)
        self._recheck_gen += 1
        gen = self._recheck_gen
        vts_ready = bool(
            self._vts_controller is not None
            and getattr(self._vts_controller, "is_vts_ready", False)
        )
        if use_sync:
            self._stop_worker()
            self.recheck_btn.setEnabled(True)
            self.recheck_btn.setText("重新检查")
            try:
                if isinstance(self._hardware_report, Mapping):
                    snapshot: dict[str, Any] = collect_preflight_snapshot(
                        self.repo,
                        vts_ready=vts_ready,
                        hardware_report=self._hardware_report,
                    )
                else:
                    snapshot = collect_preflight_snapshot(
                        self.repo, vts_ready=vts_ready
                    )
            except Exception as exc:
                logger.warning("Preflight check failed: %s", exc)
                snapshot = {"error": str(exc) or type(exc).__name__}
            return self._apply_snapshot(snapshot)

        self._stop_worker()
        self.recheck_btn.setEnabled(False)
        self.recheck_btn.setText("检查中…")
        self.summary_label.setText("正在检查…")
        worker = _PreflightWorker(
            self.repo,
            gen,
            vts_ready=vts_ready,
            hardware_report=self._hardware_report,
        )
        _ACTIVE_PREFLIGHT_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_PREFLIGHT_WORKERS.discard(w))
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.snapshot_ready.connect(self._on_worker_snapshot)
        self._worker = worker
        worker.start()
        return dict(self._last_results)

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if not isinstance(worker, _PreflightWorker) or self._worker is not worker:
            return
        # Worker exited without delivering a snapshot (e.g. superseded).
        self._worker = None
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("重新检查")
        if self.summary_label.text() == "正在检查…":
            self.summary_label.setText("检查没完成，请稍后再试")

    def _on_worker_snapshot(self, gen: int, snapshot: object) -> None:
        if getattr(self, "_closed", False) or gen != self._recheck_gen:
            return
        self._worker = None
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("重新检查")
        if isinstance(snapshot, dict):
            self._apply_snapshot(snapshot)

    def _apply_llm_row(self, llm_state: str, llm_reason: str, llm_checked_at: str = "") -> str:
        age_suffix = format_probe_age(llm_checked_at)
        if llm_state == "ok":
            self._rows["llm"].set_result(
                "ok",
                f"已填写并测试通过{age_suffix}。",
                action_text="查看设置",
            )
            self.llm_test_btn.setVisible(True)
            self.llm_quick_config_bar.setVisible(False)
            self._last_results["llm"] = "ok"
            return "ok"
        if llm_state == "untested":
            self._rows["llm"].set_result(
                "warn",
                "已经填写，还没测试能不能连上。点「测试连接」验证。",
                action_text="查看设置",
            )
            self.llm_test_btn.setVisible(True)
            self.llm_quick_config_bar.setVisible(False)
            self._last_results["llm"] = "warn"
            return "warn"
        if llm_state == "failed":
            self._rows["llm"].set_result(
                "error",
                f"上次没连上：{shorten_error_reason(llm_reason)}{age_suffix}",
                action_text="去修改",
            )
            self.llm_test_btn.setVisible(True)
            self.llm_quick_config_bar.setVisible(False)
            self._last_results["llm"] = "error"
            return "error"
        self._rows["llm"].set_result(
            "error",
            "还没填写大模型地址或密钥，AI 暂时无法回复。可在下方快速填写。",
            action_text="去设置",
        )
        self.llm_test_btn.setVisible(False)
        self.llm_quick_config_bar.setVisible(True)
        self._last_results["llm"] = "error"
        return "error"

    def _update_summary_label(self) -> None:
        if not self._last_results:
            return
        ok_count = sum(1 for v in self._last_results.values() if v == "ok")
        self.summary_label.setText(f"已就绪 {ok_count}/{len(self._last_results)}")

    def _apply_snapshot(self, snapshot: dict[str, Any]) -> dict[str, str]:
        if snapshot.get("error"):
            notice = "检查没完成，请稍后再试"
            results = {key: "warn" for key in self._rows}
            for row in self._rows.values():
                row.set_result("warn", notice)
            self.llm_test_btn.setVisible(False)
            self.llm_quick_config_bar.setVisible(False)
            self.install_all_voice_banner.setVisible(False)
            self._last_results = results
            self.summary_label.setText(notice)
            self.snapshot_applied.emit(self._recheck_gen, False)
            return dict(results)
        results: dict[str, str] = {}

        # 1. 大模型
        llm_state = str(snapshot.get("llm_state") or "unconfigured")
        llm_reason = str(snapshot.get("llm_reason") or "")
        llm_checked_at = str(snapshot.get("llm_checked_at") or "")
        results["llm"] = self._apply_llm_row(llm_state, llm_reason, llm_checked_at)
        llm_provider_id = str(snapshot.get("llm_provider_id") or "").strip().lower()
        if llm_provider_id:
            if self.llm_quick_config_bar.isHidden():
                self._llm_quick_dirty = False
                self._sync_llm_quick_provider(llm_provider_id, force=True)
            else:
                self._sync_llm_quick_provider(llm_provider_id)

        # 2. 说话声音 & 3. 听音识别
        tts_ready = bool(snapshot.get("tts_tier_ready", snapshot.get("tts_ready")))
        stt_ready = bool(snapshot.get("stt_ready"))
        effective_tier = _normalize_tier_key(
            str(
                snapshot.get("tts_tier_effective")
                or snapshot.get("tts_tier_raw")
                or "low"
            )
        )
        recommended_tier = _normalize_tier_key(
            str(snapshot.get("tts_recommended_tier") or effective_tier)
        )
        gpu_name = str(snapshot.get("tts_gpu_name") or "").strip()
        try:
            gpu_vram_gb = float(snapshot.get("tts_gpu_vram_gb") or 0.0)
        except (TypeError, ValueError):
            gpu_vram_gb = 0.0
        tts_detail = format_tts_tier_preflight_detail(
            tier=effective_tier,
            tier_ready=tts_ready,
            recommended_tier=recommended_tier,
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram_gb,
        )
        guard_summary = snapshot.get("voice_env_guard")
        guard_dict = guard_summary if isinstance(guard_summary, Mapping) else {}
        guard_status = str(guard_dict.get("status") or "").strip().lower()
        guard_lang_supported = bool(guard_dict.get("language_supported", True))
        guard_jp_unsupported = bool(guard_dict.get("jp_unsupported", False))
        guard_reasons = [
            str(r).strip() for r in (guard_dict.get("reasons") or ()) if str(r).strip()
        ]
        guard_actions = [
            str(a).strip() for a in (guard_dict.get("actions") or ()) if str(a).strip()
        ]
        if (
            guard_status in ("degraded", "unverified", "missing")
            or bool(guard_dict.get("blocked"))
            or guard_jp_unsupported
            or not guard_lang_supported
        ):
            tts_ready = False
        tier_reason = str(snapshot.get("tts_tier_reason") or "").strip()
        tts_tip = format_tts_tier_preflight_tooltip(
            tier=effective_tier,
            recommended_tier=recommended_tier,
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram_gb,
        )
        if effective_tier == "xhigh":
            from openvts_live.storage.indextts25_assets import INDEXTTS25_LICENSE_NOTICE_ZH

            xhigh_extra_lines = [
                "使用说明：默认使用 CPU 运行（未启用显卡加速），中文单条约 20–30 秒，"
                "输出 22050 Hz；目前仅支持中文/英文，分段输出，不支持原生笑声/吸气。",
                INDEXTTS25_LICENSE_NOTICE_ZH,
            ]
            if guard_actions:
                xhigh_extra_lines.append("处理建议：" + "；".join(guard_actions[:2]))
            tts_tip = f"{tts_tip}\n" + "\n".join(xhigh_extra_lines)
            if tts_ready and guard_status == "pass":
                backend = str(guard_dict.get("backend") or "").strip().lower()
                run_note = (
                    "当前使用 Vulkan 显卡加速，分段输出；使用前需确认模型许可"
                    if backend == "vulkan"
                    else "当前使用 CPU 运行，未启用显卡加速；分段输出；使用前需确认模型许可"
                )
                tts_detail = (
                    f"{tts_detail}（{run_note}）"
                )
            elif guard_status in ("unverified", "degraded"):
                tts_detail = "当前「超高档」还没有准备好，点右侧按钮检查或修复。"
                details = list(guard_reasons[:2])
                if tier_reason and tier_reason not in details:
                    details.insert(0, tier_reason)
                if details:
                    tts_tip = f"{tts_tip}\n诊断详情：" + "；".join(details)
            elif tier_reason:
                tts_detail = "当前「超高档」尚未安装，点右侧按钮下载或导入。"
                tts_tip = f"{tts_tip}\n诊断详情：{tier_reason}"
        elif effective_tier == "high":
            if tts_ready:
                tts_tip = f"{tts_tip}\n前置说明：中/英文定稿或单参考音直用；多轨捏声另需标准档。"
            elif guard_status == "degraded" and guard_reasons:
                tts_detail = f"{tts_detail} · 还需要检查或修复，点右侧按钮查看。"
                tip_detail = "；".join(guard_reasons[:2])
                tip_action = (
                    f"\n处理建议：{'；'.join(guard_actions[:1])}" if guard_actions else ""
                )
                tts_tip = f"{tts_tip}\n诊断详情：{tip_detail}{tip_action}"
            else:
                tts_tip = f"{tts_tip}\n前置说明：支持断点续传；多轨捏声另需标准档 GPT-SoVITS。"
        if guard_status == "degraded" and (guard_jp_unsupported or not guard_lang_supported):
            tier_short_zh = TTS_TIER_SHORT_ZH[_normalize_tier_key(effective_tier)]
            tts_detail = (
                f"当前「{tier_short_zh}」模型资产已具备，但当前版本暂不支持日语（JP）语音合成，"
                "请将输出语言切换为中文（ZH）或英语（EN）。"
            )
        self._rows["tts"].detail_label.setToolTip(tts_tip)
        self.tts_tier_combo.setToolTip(tts_tip)
        allowed_raw = snapshot.get("tts_allowed_tiers")
        allowed_tiers: list[str] | None = None
        if isinstance(allowed_raw, (list, tuple, set)):
            allowed_tiers = [
                str(tier).strip().lower() for tier in allowed_raw if str(tier).strip()
            ]
        restrictions_raw = snapshot.get("tts_tier_restrictions")
        restrictions = (
            dict(restrictions_raw) if isinstance(restrictions_raw, Mapping) else {}
        )
        populate_tts_tier_combo(
            self.tts_tier_combo,
            allowed_tiers=allowed_tiers,
            tier_restrictions=restrictions,
            current_tier=effective_tier,
        )
        lang_unsupported = bool(guard_jp_unsupported or not guard_lang_supported)
        self._tts_language_unsupported = lang_unsupported
        if tts_ready:
            self._tts_action_kind = "none"
            self._rows["tts"].set_result("ok", tts_detail)
            results["tts"] = "ok"
        elif lang_unsupported:
            self._tts_action_kind = "switch_language"
            self._rows["tts"].set_result(
                "warn",
                tts_detail,
                action_text="切换语言 / 检查",
            )
            results["tts"] = "warn"
        elif effective_tier == "xhigh" and guard_status in ("unverified", "degraded"):
            self._tts_action_kind = "install"
            self._rows["tts"].set_result(
                "warn",
                tts_detail,
                action_text="修复 / 检查超高档",
            )
            results["tts"] = "warn"
        elif effective_tier == "high" and guard_status == "degraded":
            self._tts_action_kind = "switch_language"
            self._rows["tts"].set_result(
                "warn",
                tts_detail,
                action_text="切换语言 / 检查",
            )
            results["tts"] = "warn"
        else:
            self._tts_action_kind = "install"
            self._rows["tts"].set_result(
                "error",
                tts_detail,
                action_text=(
                    "安装 / 导入超高档语音"
                    if effective_tier == "xhigh"
                    else "安装说话声音"
                ),
            )
            results["tts"] = "error"

        if stt_ready:
            self._rows["stt"].set_result("ok", "「听音识别」组件已下载，可以听懂你说话。")
            results["stt"] = "ok"
        else:
            self._rows["stt"].set_result(
                "warn",
                "AI 还听不到你说话：可以先用文字互动，要用麦克风请下载「听音识别」。",
                action_text="下载听音识别",
            )
            results["stt"] = "warn"

        self.install_all_voice_banner.setVisible((not tts_ready) and (not stt_ready))

        # 4. VTube Studio
        if bool(snapshot.get("vts_ready")):
            self._rows["vts"].set_result("ok", "已连接 VTube Studio，表情和口型会同步。")
            results["vts"] = "ok"
        else:
            self._rows["vts"].set_result(
                "warn",
                VTS_AUTH_GUIDE,
                action_text="重新连接",
            )
            results["vts"] = "warn"

        # 5. 麦克风
        in_devices = list(snapshot.get("in_devices") or [])
        if in_devices:
            names = [
                str(d.get("name", "")).strip()
                for d in in_devices
                if str(d.get("name", "")).strip()
            ]
            first = names[0] if names else "系统默认设备"
            self._rows["mic"].set_result(
                "ok",
                f"检测到 {len(in_devices)} 个输入设备（如：{first}）。",
            )
            results["mic"] = "ok"
        else:
            self._rows["mic"].set_result(
                "warn",
                "没检测到麦克风，可以先用文字互动；插上设备后点「重新检查」。",
                action_text="声音设置",
            )
            results["mic"] = "warn"

        # 6. 虚拟声卡（可选）
        vc_names = list(snapshot.get("vc_names") or [])
        if vc_names:
            self._rows["virtual_cable"].set_result(
                "ok",
                f"已检测到虚拟声卡：{vc_names[0]}。可在声音设置里选中它避免回音。",
                action_text="声音设置",
            )
            results["virtual_cable"] = "ok"
        else:
            self._rows["virtual_cable"].set_result(
                "warn",
                (
                    "未检测到（可选）。如果想让 OBS 单独收 AI 的声音、"
                    "避免麦克风回音，可安装 VB-Cable。"
                ),
                action_text="声音设置",
            )
            results["virtual_cable"] = "warn"

        self._last_results = results
        self._update_summary_label()
        self.snapshot_applied.emit(self._recheck_gen, is_preflight_required_ready(results))
        return dict(results)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        self.shutdown_worker()
        super().closeEvent(event)


class PreflightDialog(QDialog):
    """Modal/non-blocking wrapper hosting ``PreflightCheckPanel``."""

    open_settings_requested = Signal(str)
    llm_settings_requested = Signal(str, str)
    tts_tier_change_requested = Signal(str)
    reconnect_vts_requested = Signal()
    install_tts_requested = Signal()
    install_stt_requested = Signal()
    install_all_voice_requested = Signal()
    llm_quick_config_submitted = Signal(str, str)
    llm_probe_finished = Signal(bool, str)
    start_live_requested = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        async_check: bool = True,
        route_to_settings: bool = False,
        ping_handler: Callable[..., PingResult] | None = None,
        hardware_report: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        from openvts_live.ui.theme import (
            APP_BRAND_NAME,
            APP_POSITIONING_ZH,
            APP_TAGLINE_ZH,
        )

        self.setWindowTitle(f"{APP_BRAND_NAME} · 开播前检查")
        self.resize(700, 620)
        self.setMinimumSize(540, 480)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self.brand_header_card = QFrame(self)
        self.brand_header_card.setObjectName("preflightBrandHeader")
        self.brand_header_card.setStyleSheet(
            "QFrame#preflightBrandHeader { background: #ffffff; border: 1px solid #e2e8f0; "
            "border-radius: 10px; }"
        )
        hdr_layout = QVBoxLayout(self.brand_header_card)
        hdr_layout.setContentsMargins(16, 12, 16, 12)
        hdr_layout.setSpacing(6)

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        self.brand_title_label = QLabel(APP_BRAND_NAME, self.brand_header_card)
        self.brand_title_label.setStyleSheet(
            "font-size: 20px; font-weight: 700; color: #0f172a; background: transparent;"
        )
        title_row.addWidget(self.brand_title_label)

        self.brand_tagline_label = QLabel(APP_TAGLINE_ZH, self.brand_header_card)
        self.brand_tagline_label.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #0369a1; background: #e0f2fe; "
            "border-radius: 10px; padding: 2px 10px;"
        )
        title_row.addWidget(self.brand_tagline_label)
        title_row.addStretch(1)
        hdr_layout.addLayout(title_row)

        self.brand_banner_label = QLabel(
            f"{APP_POSITIONING_ZH}：定制性格、声音、记忆与弹幕互动。",
            self.brand_header_card,
        )
        self.brand_banner_label.setWordWrap(True)
        self.brand_banner_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: transparent;"
        )
        hdr_layout.addWidget(self.brand_banner_label)

        self.onboarding_guide_label = QLabel(
            "① 连接大模型   →   ② 选声音并试听   →   ③ 开始直播",
            self.brand_header_card,
        )
        self.onboarding_guide_label.setWordWrap(True)
        self.onboarding_guide_label.setToolTip(
            "听音识别与说话声音相互独立，互不替代；"
            "多轨/内置音色捏声需要标准档 GPT-SoVITS（FP32，具体显存要求见下方档位提示）。"
        )
        self.onboarding_guide_label.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #1e40af; background: #eff6ff; "
            "border: 1px solid #dbeafe; border-radius: 6px; padding: 6px 10px;"
        )
        hdr_layout.addWidget(self.onboarding_guide_label)

        root.addWidget(self.brand_header_card)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.panel = PreflightCheckPanel(
            repo,
            scroll,
            vts_controller=vts_controller,
            async_check=async_check,
            route_to_settings=route_to_settings,
            ping_handler=ping_handler,
            hardware_report=hardware_report,
        )
        self.panel.open_settings_requested.connect(self._on_open_settings)
        self.panel.llm_settings_requested.connect(self._on_panel_llm_settings_requested)
        self.panel.tts_tier_change_requested.connect(self.tts_tier_change_requested.emit)
        self.panel.reconnect_vts_requested.connect(self.reconnect_vts_requested.emit)
        self.panel.install_tts_requested.connect(self._on_install_tts)
        self.panel.install_stt_requested.connect(self._on_install_stt)
        self.panel.install_all_voice_requested.connect(self._on_install_all_voice)
        self.panel.llm_quick_config_submitted.connect(self.llm_quick_config_submitted.emit)
        self.panel.llm_probe_finished.connect(self.llm_probe_finished.emit)
        scroll.setWidget(self.panel)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        self.dont_show_cb = QCheckBox("下次启动不再自动弹出", self)
        self.dont_show_cb.setToolTip("随时可在顶部「开播前检查」重新打开")
        self.dont_show_cb.setChecked(is_preflight_dismissed(repo))
        footer.addWidget(self.dont_show_cb)
        footer.addStretch(1)

        self.later_btn = PushButton("稍后再说", self)
        self.later_btn.clicked.connect(self._on_later)
        footer.addWidget(self.later_btn)

        self.start_live_btn = PrimaryPushButton("开始直播", self)
        self.start_live_btn.clicked.connect(self._on_start_live)
        footer.addWidget(self.start_live_btn)
        # Backward-compatible aliases for callers/tests inspecting start_btn or close_btn.
        self.start_btn = self.start_live_btn
        self.close_btn = self.start_live_btn
        root.addLayout(footer)

    def _has_receivers(self, signature: str) -> bool:
        try:
            return int(self.receivers(SIGNAL(signature))) > 0
        except Exception:
            return False

    def _on_install_tts(self) -> None:
        if self._has_receivers("install_tts_requested()"):
            self.install_tts_requested.emit()
            return
        self._on_open_settings("voice:tts")

    def _on_install_stt(self) -> None:
        if self._has_receivers("install_stt_requested()"):
            self.install_stt_requested.emit()
            return
        self._on_open_settings("voice:stt")

    def _on_install_all_voice(self) -> None:
        if self._has_receivers("install_all_voice_requested()"):
            self.install_all_voice_requested.emit()
            return
        self._on_open_settings("voice:both")

    def _on_open_settings(self, tab: str) -> None:
        self.open_settings_requested.emit(tab)
        self.panel.recheck()

    def _on_panel_llm_settings_requested(self, provider_id: str, api_key: str) -> None:
        if self._has_receivers("llm_settings_requested(QString,QString)"):
            self.llm_settings_requested.emit(provider_id, api_key)
            return
        self._on_open_settings("llm")

    def _on_start_live(self) -> None:
        set_preflight_dismissed(self.repo, self.dont_show_cb.isChecked())
        self.start_live_requested.emit()
        self.accept()

    def _on_later(self) -> None:
        set_preflight_dismissed(self.repo, self.dont_show_cb.isChecked())
        self.reject()

    def _on_close(self) -> None:
        self._on_start_live()

    def all_required_ready(self) -> bool:
        """Return True when all required preflight checks are ready."""
        return self.panel.all_required_ready()

    def done(self, result: int) -> None:
        self.panel.shutdown_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.panel.shutdown_worker()
        # Persist dismissal state strictly matching the "下次启动不再自动弹出" checkbox.
        set_preflight_dismissed(self.repo, self.dont_show_cb.isChecked())
        super().closeEvent(event)


__all__ = [
    "REQUIRED_PREFLIGHT_KEYS",
    "TTS_TIER_SHORT_ZH",
    "VTS_AUTH_GUIDE",
    "PreflightCheckPanel",
    "PreflightDialog",
    "collect_preflight_snapshot",
    "config_llm_signature",
    "detect_virtual_cable_devices",
    "drain_active_preflight_workers",
    "format_tts_tier_preflight_detail",
    "format_tts_tier_preflight_tooltip",
    "format_probe_age",
    "get_llm_probe_info",
    "get_llm_probe_state",
    "is_llm_fields_configured",
    "is_preflight_dismissed",
    "is_preflight_required_ready",
    "llm_connection_signature",
    "load_ui_prefs",
    "populate_tts_tier_combo",
    "record_llm_probe_result",
    "save_ui_prefs",
    "set_preflight_dismissed",
    "shorten_error_reason",
    "tts_tier_runtime_ready",
]
