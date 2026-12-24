"""First-run 「开播前检查」 checklist panel and lightweight UI preference helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PrimaryPushButton, PushButton

from openvts_live.llm.sniffer import normalize_endpoint_url, redact_secret
from openvts_live.logging_setup import get_logger
from openvts_live.models.config import AppConfig, LLMProtocol
from openvts_live.storage.model_downloader import get_voice_model_readiness
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt.capture import list_input_devices
from openvts_live.tts.playback import list_output_devices
from openvts_live.ui.theme import MUTED_TEXT_STYLE, SUBTITLE_TEXT_STYLE, TITLE_TEXT_STYLE, make_card

logger = get_logger("ui.preflight_panel")

VTS_AUTH_GUIDE = (
    "打开 VTube Studio → 设置 → 开启「插件 API」（端口 8001）"
    "→ 回到这里点「重新连接」，并在 VTS 弹窗里 30 秒内点「允许」。"
)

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


_MAX_LLM_PROBES = 12
_ACTIVE_PREFLIGHT_WORKERS: set[_PreflightWorker] = set()


class _PreflightWorker(QThread):
    """Unparented worker running device enumeration & disk readiness off the GUI thread."""

    snapshot_ready = Signal(int, object)

    def __init__(self, repo: AssetRepository, gen: int, *, vts_ready: bool) -> None:
        super().__init__(None)
        self._repo = repo
        self._gen = gen
        self._vts_ready = vts_ready
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            snapshot: dict[str, Any] = collect_preflight_snapshot(
                self._repo, vts_ready=self._vts_ready
            )
        except Exception as exc:
            logger.warning("Preflight check failed: %s", exc)
            snapshot = {"error": str(exc) or type(exc).__name__}
        # Always emit (even on failure/cancel) so the UI never stays stuck on 「检查中…」.
        self.snapshot_ready.emit(self._gen, snapshot)


def drain_active_preflight_workers(*, wait_ms: int = 1500) -> int:
    """Wait briefly for in-flight preflight check workers to exit cleanly."""
    import time as _time

    from PySide6.QtWidgets import QApplication

    workers: list[_PreflightWorker] = []
    for w in list(_ACTIVE_PREFLIGHT_WORKERS):
        try:
            if w.isRunning():
                workers.append(w)
        except RuntimeError:
            _ACTIVE_PREFLIGHT_WORKERS.discard(w)
    for w in workers:
        with contextlib.suppress(RuntimeError):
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
    for w in list(_ACTIVE_PREFLIGHT_WORKERS):
        try:
            if w.isRunning():
                remaining += 1
            else:
                _ACTIVE_PREFLIGHT_WORKERS.discard(w)
        except RuntimeError:
            _ACTIVE_PREFLIGHT_WORKERS.discard(w)
    return remaining


def collect_preflight_snapshot(repo: AssetRepository, *, vts_ready: bool) -> dict[str, Any]:
    """Run all local preflight probes (safe to call from a background thread)."""
    cfg = repo.load_config()
    llm_state, llm_reason = get_llm_probe_state(repo, cfg)
    readiness = get_voice_model_readiness(cfg.audio.tts_runtime_dir, cfg.audio.stt_models_dir)
    try:
        in_devices = list_input_devices()
    except Exception:
        in_devices = []
    vc_names = detect_virtual_cable_devices()
    return {
        "llm_state": llm_state,
        "llm_reason": llm_reason,
        "tts_ready": bool(readiness.get("tts_ready")),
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


def get_llm_probe_state(repo: AssetRepository, cfg: AppConfig) -> tuple[str, str]:
    """Return ``(state, reason)`` where state is unconfigured / untested / ok / failed."""
    if not is_llm_fields_configured(
        provider_id=cfg.llm.provider_id,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
    ):
        return "unconfigured", "还没有填写大模型地址或 API Key"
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
        return "untested", "尚未测试连接"
    if bool(entry.get("ok")):
        return "ok", ""
    return "failed", str(entry.get("reason") or "上次连接测试未通过")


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
    """Non-blocking 「开播前检查」 checklist with live refresh and fix actions."""

    open_settings_requested = Signal(str)
    reconnect_vts_requested = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
        async_check: bool = True,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self._vts_controller = vts_controller
        self._async_check = bool(async_check)
        self._rows: dict[str, _CheckRow] = {}
        self._last_results: dict[str, str] = {}
        self._recheck_gen = 0
        self._worker: _PreflightWorker | None = None
        self._build_ui()
        self.recheck(sync=not self._async_check)

    def set_vts_controller(self, controller: Any | None) -> None:
        """Attach or update the live ``VTSController``."""
        self._vts_controller = controller
        self.recheck(sync=not self._async_check)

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
            ("llm", "大模型", lambda: self.open_settings_requested.emit("llm")),
            ("tts", "说话声音", lambda: self.open_settings_requested.emit("voice:tts")),
            ("stt", "听音识别", lambda: self.open_settings_requested.emit("voice:stt")),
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

        root.addWidget(card)

    def statuses(self) -> dict[str, str]:
        """Return the latest ``{key: ok|warn|error}`` snapshot."""
        return dict(self._last_results)

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        worker.request_cancel()
        with contextlib.suppress(RuntimeError, TypeError):
            worker.snapshot_ready.disconnect(self._on_worker_snapshot)
        with contextlib.suppress(RuntimeError):
            if worker.isRunning() and not worker.wait(500):
                _ACTIVE_PREFLIGHT_WORKERS.add(worker)

    def shutdown_worker(self) -> None:
        """Cancel any in-flight background preflight worker."""
        self._stop_worker()
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("重新检查")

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
                snapshot: dict[str, Any] = collect_preflight_snapshot(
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
        worker = _PreflightWorker(self.repo, gen, vts_ready=vts_ready)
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
        if gen != self._recheck_gen:
            return
        self._worker = None
        self.recheck_btn.setEnabled(True)
        self.recheck_btn.setText("重新检查")
        if isinstance(snapshot, dict):
            self._apply_snapshot(snapshot)

    def _apply_snapshot(self, snapshot: dict[str, Any]) -> dict[str, str]:
        if snapshot.get("error"):
            notice = "检查没完成，请稍后再试"
            results = {key: "warn" for key in self._rows}
            for row in self._rows.values():
                row.set_result("warn", notice)
            self._last_results = results
            self.summary_label.setText(notice)
            return dict(results)
        results: dict[str, str] = {}

        # 1. 大模型
        llm_state = str(snapshot.get("llm_state") or "unconfigured")
        llm_reason = str(snapshot.get("llm_reason") or "")
        if llm_state == "ok":
            self._rows["llm"].set_result("ok", "已填写并测试通过。", action_text="查看设置")
            results["llm"] = "ok"
        elif llm_state == "untested":
            self._rows["llm"].set_result(
                "warn",
                "已经填写，还没测试能不能连上。点右侧去测试并保存。",
                action_text="去测试",
            )
            results["llm"] = "warn"
        elif llm_state == "failed":
            self._rows["llm"].set_result(
                "error",
                f"上次没连上：{shorten_error_reason(llm_reason)}",
                action_text="去修改",
            )
            results["llm"] = "error"
        else:
            self._rows["llm"].set_result(
                "error",
                "还没填写大模型地址或密钥，AI 暂时无法回复。",
                action_text="去设置",
            )
            results["llm"] = "error"

        # 2. 说话声音 & 3. 听音识别
        tts_ready = bool(snapshot.get("tts_ready"))
        stt_ready = bool(snapshot.get("stt_ready"))

        if tts_ready:
            self._rows["tts"].set_result("ok", "「说话声音」组件已安装，可以正常开口说话。")
            results["tts"] = "ok"
        else:
            self._rows["tts"].set_result(
                "error",
                "AI 还不能发出声音：需要先安装「说话声音」组件。",
                action_text="安装说话声音",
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
        ok_count = sum(1 for v in results.values() if v == "ok")
        self.summary_label.setText(f"已就绪 {ok_count}/{len(results)}")
        return dict(results)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown_worker()
        super().closeEvent(event)


class PreflightDialog(QDialog):
    """Modal/non-blocking wrapper hosting ``PreflightCheckPanel``."""

    open_settings_requested = Signal(str)
    reconnect_vts_requested = Signal()

    def __init__(
        self,
        repo: AssetRepository,
        parent: QWidget | None = None,
        *,
        vts_controller: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.repo = repo
        self.setWindowTitle("开播前检查")
        self.resize(680, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.panel = PreflightCheckPanel(repo, scroll, vts_controller=vts_controller)
        self.panel.open_settings_requested.connect(self._on_open_settings)
        self.panel.reconnect_vts_requested.connect(self.reconnect_vts_requested.emit)
        scroll.setWidget(self.panel)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        self.dont_show_cb = QCheckBox("下次启动不再自动弹出", self)
        self.dont_show_cb.setChecked(is_preflight_dismissed(repo))
        footer.addWidget(self.dont_show_cb)
        footer.addStretch(1)

        self.close_btn = PrimaryPushButton("开始使用", self)
        self.close_btn.clicked.connect(self._on_close)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

    def _on_open_settings(self, tab: str) -> None:
        self.open_settings_requested.emit(tab)
        self.panel.recheck()

    def _on_close(self) -> None:
        set_preflight_dismissed(self.repo, self.dont_show_cb.isChecked())
        self.accept()

    def done(self, result: int) -> None:
        self.panel.shutdown_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.panel.shutdown_worker()
        # Persist dismissal state strictly matching the "下次启动不再自动弹出" checkbox.
        set_preflight_dismissed(self.repo, self.dont_show_cb.isChecked())
        super().closeEvent(event)


__all__ = [
    "VTS_AUTH_GUIDE",
    "PreflightCheckPanel",
    "PreflightDialog",
    "collect_preflight_snapshot",
    "config_llm_signature",
    "detect_virtual_cable_devices",
    "drain_active_preflight_workers",
    "get_llm_probe_state",
    "is_llm_fields_configured",
    "is_preflight_dismissed",
    "llm_connection_signature",
    "load_ui_prefs",
    "record_llm_probe_result",
    "save_ui_prefs",
    "set_preflight_dismissed",
    "shorten_error_reason",
]
