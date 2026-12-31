"""Unified four-tier voice engine installer worker, confirm copy, and modal progress dialog."""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import os
import re
import signal
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic as _monotonic
from typing import Any

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PushButton

from openvts_live.storage.download_sources import (
    CUSTOM_SOURCE_KINDS,
    CUSTOM_SOURCE_LABELS,
    MIRROR_LABELS,
    MIRROR_MODES,
    PROBING_ALL_FAILED_ZH,
    PROBING_STAGE_TITLE_ZH,
    STAGE_PROBING,
    DownloadSourceSelection,
    InstallProgressSnapshot,
    derive_data_root,
    existing_custom_sources,
    extract_redacted_sources,
    format_bytes_amount,
    format_speed_amount,
    normalize_mirror_mode,
    parse_download_progress_fields,
    parse_package_progress_fields,
    read_saved_source_selection,
    redact_source_url,
    save_source_selection,
    validate_custom_source_url,
)
from openvts_live.storage.indextts25_assets import (
    INDEXTTS25_LICENSE_NOTICE_ZH,
    diagnose_indextts25_private_deps,
    indextts25_runtime_status,
)
from openvts_live.storage.runtime_paths import resolve_console_python_exe
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.ui.theme import MUTED_TEXT_STYLE
from openvts_live.ui.voice_copy import (
    voice_gate_blocked_status,
    voice_gate_tooltip,
    voice_gate_user_hint,
)
from openvts_live.ui.wheel_guard import install_global_wheel_guard
from openvts_live.ui.widgets.confirm import ask_confirm

# Shared active worker pool so shutdown draining catches both SettingsDialog and modal installs.
_ACTIVE_VOICE_INSTALL_WORKERS: set[VoiceEngineInstallWorker] = set()
_ACTIVE_INSTALL_DIALOGS: weakref.WeakSet[Any] = weakref.WeakSet()


def _install_worker_running() -> bool:
    for worker in list(_ACTIVE_VOICE_INSTALL_WORKERS):
        try:
            if worker.isRunning():
                return True
        except RuntimeError:
            _ACTIVE_VOICE_INSTALL_WORKERS.discard(worker)
    return False


def _other_install_in_progress(current: Any | None = None) -> bool:
    if _install_worker_running():
        return True
    for dialog in list(_ACTIVE_INSTALL_DIALOGS):
        if dialog is current:
            continue
        try:
            if getattr(dialog, "_started", False) and not getattr(dialog, "_finished", True):
                return True
            if getattr(dialog, "isVisible", lambda: False)() and not getattr(
                dialog, "_finished", True
            ):
                return True
        except RuntimeError:
            _ACTIVE_INSTALL_DIALOGS.discard(dialog)
    return False

VOICE_TIER_NAMES_ZH: dict[str, str] = {
    "low": "低档语音",
    "medium": "中档语音",
    "high": "高档语音",
    "xhigh": "超高档语音",
}

# UI-only plain-language tier names shared by Settings and the main-page switchers.
# ``TTS_CAPABILITIES[...].label_zh`` stays untouched for contract tests; the raw
# model names appear only in the secondary tooltip line (see ``tier_friendly_tooltip``).
TIER_FRIENDLY_ZH: dict[str, str] = {
    "low": "标准 · 任何电脑都能用（默认）",
    "medium": "中档 · 用显卡（GPU）加速，回复更快",
    "high": "高档 · 声音更有感情（支持中文/英文）",
    "xhigh": "超高档 · 情绪表现更丰富（支持中文/英文）",
}


def tier_friendly_tooltip(tier_key: str) -> str:
    """Plain-Chinese tier description with the technical engine name on a second line."""
    from openvts_live.tts.capabilities import TTS_CAPABILITIES

    friendly = TIER_FRIENDLY_ZH.get(tier_key, tier_key)
    caps = TTS_CAPABILITIES.get(tier_key)  # type: ignore[call-overload]
    tech = str(getattr(caps, "label_zh", "") or "")
    return f"{friendly}\n技术细节：{tech}" if tech else friendly


_TIER_DESCRIPTIONS_ZH: dict[str, str] = {
    "low": (
        "即将自动下载并配置标准档语音引擎（GPT-SoVITS v2ProPlus，使用电脑处理器运行）："
        "约 1.1 GB，支持中文和英语，下载后会自动校验文件完整性。"
        "支持断点续传、国内/海外镜像切换与本地离线目录；取消或失败不会损坏已有环境。\n\n"
        "许可声明：部分上游预训练权重许可尚未完全明确，"
        "本软件不随安装包分发权重，安装时按需从可配置来源获取并校验。"
    ),
    "medium": (
        "即将自动下载并配置中档语音引擎（GPT-SoVITS v2ProPlus，优先使用显卡加速）："
        "会自动检测 NVIDIA CUDA / AMD ROCm 并安装对应组件；"
        "如果显卡不支持，会提示并自动改用电脑处理器运行（稍慢）。"
        "支持断点续传、镜像切换与离线目录，失败或取消不会损坏已有环境。\n\n"
        "许可声明：部分上游预训练权重许可尚未完全明确，"
        "本软件不随安装包分发权重，安装时按需从可配置来源获取并校验。"
    ),
    "high": (
        "即将下载并安装高档语音组件（支持中文/英语，约 0.9 GB）：优先使用独立显卡加速，"
        "也可回退到电脑处理器运行。支持断点续传，取消或重启后会从已下载位置继续，"
        "安装失败不会损坏原有环境。\n\n"
        "使用说明：可直接使用已定稿的 24 kHz 参考音或单条 WAV；"
        "多轨/内置音色捏声需要另装标准档 GPT-SoVITS v2ProPlus。\n\n"
        "许可声明：CosyVoice3 使用 Apache-2.0 许可；GPT-SoVITS 上游权重请勿随安装包再分发。"
    ),
    "xhigh": (
        "即将下载并安装超高档语音组件（约 3.5 GB，支持中文/英语）：参考音频可直接克隆，"
        "支持情绪向量与连续强度，输出 22050 Hz 单声道音频并按句/段输出，"
        "不支持原生笑声/吸气标签。默认使用电脑处理器运行（未启用显卡加速），中文单条约 20–30 秒；"
        "显卡加速目前尚未充分验证。支持断点续传，取消或重启后会保留进度，失败不会损坏原有安装。\n\n"
        "使用说明：多轨/内置音色捏声需要另装标准档 GPT-SoVITS v2ProPlus。\n\n"
        f"{INDEXTTS25_LICENSE_NOTICE_ZH}"
    ),
}

_TRACEBACK_HEADER_RE = re.compile(r"^traceback \(most recent call last\):?$", re.IGNORECASE)
_REMOTE_EXCEPTION_RE = re.compile(
    r"^system\.management\.automation\.remoteexception$", re.IGNORECASE
)
_VOICELAB_ERROR_LINE_RE = re.compile(
    r"^(?:ERROR:|CRITICAL:|FATAL:|[A-Za-z_][\w.]*(?:Error|Exception):)",
    re.IGNORECASE,
)
_PROGRESS_RE = re.compile(r"\[PROGRESS\]\s*(\d+)%\s*(.*)")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
INSTALL_RETRY_HINT_ZH = "下载遇到问题，正在自动重试…"
_DL_KV_RE = re.compile(r"(\w+)=([^\s]+)")


def _is_voicelab_noise_line(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    if _TRACEBACK_HEADER_RE.match(s) or _REMOTE_EXCEPTION_RE.match(s):
        return True
    return s.startswith(("During handling of the above", "The above exception"))


def _format_voicelab_install_error(
    lines: list[str],
    *,
    last_error: str,
    exit_code: int,
    runtime_dir: str,
    tier: str | None = None,
    log_path: str | Path | None = None,
    resolve_log_fallback: bool = True,
) -> str:
    """Extract an actionable failure summary without stopping at 'Traceback (...):'."""

    def _clean(raw: str) -> str:
        s = raw.strip()
        if s.startswith("[ERROR]"):
            s = s.removeprefix("[ERROR]").strip()
        return s

    chosen = _clean(last_error)
    if chosen.startswith(("[SRC]", "[PKG]")):
        chosen = ""
    if _is_voicelab_noise_line(chosen):
        chosen = ""
        for raw in reversed(lines):
            cand = _clean(raw)
            if _is_voicelab_noise_line(cand):
                continue
            if cand.startswith(
                ("[PROGRESS]", "[STAGE]", "[READY]", "[DL]", "[SRC]", "[PKG]")
            ):
                continue
            if _VOICELAB_ERROR_LINE_RE.match(cand):
                chosen = cand
                break
        if not chosen:
            for raw in reversed(lines):
                cand = _clean(raw)
                if _is_voicelab_noise_line(cand):
                    continue
                if cand.startswith(
                    ("[PROGRESS]", "[STAGE]", "[READY]", "[DL]", "[SRC]", "[PKG]")
                ):
                    continue
                chosen = cand
                break
    if not chosen:
        chosen = f"退出码 {exit_code}"
    try:
        from openvts_live.storage.updater import redact_sensitive_text

        chosen = redact_sensitive_text(chosen)
    except Exception:
        pass

    resolved_log: Path | None = None
    if log_path is not None:
        candidate = Path(log_path)
        if candidate.is_file():
            resolved_log = candidate
    if resolved_log is None and resolve_log_fallback:
        resolved_log = _resolve_install_log_path(runtime_dir, tier=tier)
    if resolved_log is not None:
        lower = chosen.lower()
        if "install.log" not in lower and "launch.log" not in lower:
            chosen = f"{chosen}（详看日志：{resolved_log}）"
    return f"安装失败：{chosen}"


def _runtime_data_root(runtime_dir: str | Path | None) -> Path | None:
    raw = str(runtime_dir or "").strip()
    if not raw:
        return None
    runtime = Path(raw).expanduser()
    if runtime.name.lower() == "tts_runtime":
        return runtime.parent
    return runtime.parent if runtime.parent != runtime else None


def _resolve_install_log_path(
    runtime_dir: str | Path | None, *, tier: str | None = None
) -> Path | None:
    raw = str(runtime_dir or "").strip()
    runtime = Path(raw).expanduser() if raw else None
    data_root = _runtime_data_root(runtime)
    launch_log = (data_root / "logs" / "launch.log") if data_root is not None else None
    if tier == "xhigh":
        return launch_log if launch_log is not None and launch_log.is_file() else None
    if runtime is not None:
        install_log = runtime / "install.log"
        if install_log.is_file():
            return install_log
    if launch_log is not None and launch_log.is_file():
        return launch_log
    return None


def _redact_install_error_text(raw: Any) -> str:
    """Redact credentials, tokens, and secrets before emitting or logging install errors."""
    text = str(raw or "")
    if not text:
        return text
    try:
        from openvts_live.storage.updater import redact_sensitive_text

        return redact_sensitive_text(text)
    except Exception:
        text = re.sub(r"(?i)(https?://)[^/?#@\s]+@", r"\1***@", text)
        text = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/\-=]{6,}", r"\1***", text)
        text = re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "***", text)
        text = re.sub(
            r"(?i)((?:api[_-]?key|apikey|token|access_token|auth|sig|signature|"
            r"secret|password|passwd|pwd|authorization|cookie)\s*[:=]\s*)([^\s\"',;}{&]+)",
            r"\1***",
            text,
        )
        return text


def _append_voice_install_failure_log(
    data_root: str | Path | None,
    *,
    tier: str,
    message: str,
) -> Path | None:
    """Append a redacted pre-launch failure entry to ``data/logs/launch.log``."""
    if not data_root:
        return None
    try:
        from openvts_live import __version__
        from openvts_live.storage.storage_policy import (
            assert_no_reparse_ancestors,
            is_reparse_or_symlink,
        )
        from openvts_live.storage.updater import redact_sensitive_text

        log_path = Path(data_root).expanduser() / "logs" / "launch.log"
        assert_no_reparse_ancestors(log_path, purpose="写入语音安装失败日志")
        logs_dir = log_path.parent
        if logs_dir.exists() and is_reparse_or_symlink(logs_dir):
            return None
        logs_dir.mkdir(parents=True, exist_ok=True)
        if is_reparse_or_symlink(log_path):
            return None
        safe = redact_sensitive_text(str(message or "未知错误")).replace("\r", " ")
        safe = safe.replace("\n", " ")
        if len(safe) > 2000:
            safe = safe[:1980] + "..."
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        entry = (
            f"[{stamp} UTC] [version={__version__}] [voice_install] "
            f"tier={tier} stage=启动安装 exit_code=1 cause={safe}\n"
        )
        with contextlib.suppress(OSError):
            if (
                log_path.is_file()
                and log_path.stat().st_size + len(entry.encode("utf-8")) > 1024 * 1024
            ):
                backup_path = log_path.with_name("launch.log.1")
                older_backup = log_path.with_name("launch.log.2")
                if older_backup.exists():
                    older_backup.unlink()
                if backup_path.exists():
                    os.replace(backup_path, older_backup)
                os.replace(log_path, backup_path)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(entry)
        return log_path
    except Exception:
        return None


def _append_log_path_hint(message: str, log_path: Path | None) -> str:
    if log_path is None:
        return message
    lower = message.lower()
    if "install.log" in lower or "launch.log" in lower:
        return message
    return f"{message}（详看日志：{log_path}）"


def _file_signature(path: Path | None) -> tuple[int, int] | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _format_speed_bps(speed_bps: int) -> str:
    if speed_bps >= 1024 * 1024:
        return f"{speed_bps / (1024 * 1024):.1f} MB/s"
    if speed_bps >= 1024:
        return f"{speed_bps / 1024:.0f} KB/s"
    if speed_bps > 0:
        return f"{speed_bps} B/s"
    return "计算速度中…"


def format_download_progress_line(line: str) -> tuple[int | None, str] | None:
    """Parse a ``[DL] file=... received=... total=... speed_bps=... pct=...`` line."""
    parsed = parse_download_progress_line(line)
    if parsed is None:
        return None
    _snapshot, pct, text = parsed
    return pct, text


def parse_download_progress_line(
    line: str,
) -> tuple[InstallProgressSnapshot, int | None, str] | None:
    fields = parse_download_progress_fields(line)
    if fields is None:
        return None
    filename = str(fields["file"])
    received = int(fields["received"])
    total = int(fields["total"])
    speed_bps = int(fields["speed_bps"])
    pct_val = fields.get("pct")
    received_mb = received / (1024 * 1024)
    speed_str = _format_speed_bps(speed_bps)
    if total > 0:
        total_mb = total / (1024 * 1024)
        text = f"正在下载 {filename}：{received_mb:.1f} / {total_mb:.1f} MB（{speed_str}）"
    else:
        text = f"正在下载 {filename}：{received_mb:.1f} MB（{speed_str}）"

    pct: int | None = None
    if pct_val is not None and (total > 0 or pct_val > 0):
        pct = max(0, min(100, pct_val))
    elif total > 0:
        pct = max(0, min(100, int(round(received * 100 / total))))
    snapshot = InstallProgressSnapshot(
        stage="正在下载",
        current_file=filename,
        file_downloaded_bytes=received,
        file_total_bytes=total if total > 0 else None,
        file_percent=pct,
        speed_bps=speed_bps if speed_bps > 0 else None,
        busy=True,
    )
    return snapshot, pct, text


def friendly_install_stage_text(stage: str) -> str:
    """Map a raw ``[STAGE]`` line to plain Chinese; CJK lines pass through unchanged.

    Raw English lines (pip/uv/mirror chatter) are bucketed into a friendly label;
    the original text is still kept in ``install.log`` by the bootstrap script.
    """
    text = str(stage or "").strip()
    if not text or _CJK_RE.search(text):
        return text
    low = text.lower()
    if low == STAGE_PROBING or low.startswith("probing_sources") or low in (
        "probing",
        "speedtest",
        "source speedtest",
    ):
        return PROBING_STAGE_TITLE_ZH
    if any(k in low for k in ("fail", "error", "retry", "timeout")):
        return INSTALL_RETRY_HINT_ZH
    if any(k in low for k in ("download", "model", "weight", "checkpoint", "mirror", "hf=")):
        return "正在下载声音模型…"
    if any(k in low for k in ("verify", "check", "validat", "smoke", "import test")):
        return "正在检查安装…"
    return "正在准备环境…"


def _extract_probe_best_source(message: str) -> str:
    text = str(message or "").strip()
    prefix = "已选最快源："
    if not text.startswith(prefix):
        return ""
    rest = text[len(prefix) :].strip()
    for separator in ("（约", "（", "，"):
        if separator in rest:
            rest = rest.split(separator, 1)[0]
    return redact_source_url(rest.strip()) if rest.strip() else ""


def _windows_job_api() -> Any | None:
    if os.name != "nt":
        return None
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _attach_windows_job_object(proc: subprocess.Popen[str]) -> int | None:
    if os.name != "nt":
        return None
    raw_handle = getattr(proc, "_handle", None)
    if not isinstance(raw_handle, int):
        return None
    try:
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = _windows_job_api()
        if kernel32 is None:
            return None
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = 0x2000
        # JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            kernel32.CloseHandle(job)
            return None
        if not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(raw_handle)):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _terminate_and_close_windows_job(job: int) -> None:
    with contextlib.suppress(Exception):
        from ctypes import wintypes

        kernel32 = _windows_job_api()
        if kernel32 is not None:
            handle = wintypes.HANDLE(job)
            kernel32.TerminateJobObject(handle, 1)
            kernel32.CloseHandle(handle)


def _close_windows_job_handle(job: int) -> None:
    with contextlib.suppress(Exception):
        from ctypes import wintypes

        kernel32 = _windows_job_api()
        if kernel32 is not None:
            kernel32.CloseHandle(wintypes.HANDLE(job))


class _ProcessTreeGuard:
    """Best-effort OS job object (Windows) or process group (POSIX) for killing descendants."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc
        self._lock = threading.Lock()
        self._job: int | None = None
        self._pgid: int | None = None
        if os.name == "nt":
            self._job = _attach_windows_job_object(proc)
        else:
            with contextlib.suppress(OSError, AttributeError):
                self._pgid = os.getpgid(proc.pid)

    @property
    def active(self) -> bool:
        return self._job is not None or self._pgid is not None

    def terminate(self) -> bool:
        with self._lock:
            job = self._job
            self._job = None
            pgid = self._pgid
        if os.name == "nt":
            if job is not None:
                _terminate_and_close_windows_job(job)
                if self._proc.poll() is None:
                    with contextlib.suppress(OSError):
                        self._proc.terminate()
                return True
            return False
        if pgid is not None:
            with contextlib.suppress(OSError, ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            if self._proc.poll() is None:
                with contextlib.suppress(OSError):
                    self._proc.terminate()
            return True
        return False

    def close(self) -> None:
        with self._lock:
            job = self._job
            self._job = None
        if os.name == "nt" and job is not None:
            _close_windows_job_handle(job)


def _terminate_process_tree(proc: subprocess.Popen[str] | None) -> None:
    """Kill an installer subprocess and any descendants even if the parent exited."""
    if proc is None:
        return
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    else:
        with contextlib.suppress(OSError, ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.terminate()


def build_voice_install_confirm_copy(
    tier: str,
    *,
    reason: str = "",
    indextts25_status: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build user-friendly confirmation dialog title and body for any voice tier."""
    norm = normalize_tts_tier(tier)
    label = VOICE_TIER_NAMES_ZH.get(norm, "语音引擎")
    title = f"安装 / 修复「{label}」"
    desc = _TIER_DESCRIPTIONS_ZH[norm]
    clean_reason = str(reason or "").strip()
    parts: list[str] = []
    if clean_reason:
        parts.append(clean_reason)
    if norm == "xhigh" and indextts25_status:
        status_lines: list[str] = []
        summary = str(indextts25_status.get("summary_zh") or "").strip()
        if summary:
            status_lines.append(f"当前状态：{summary}")
        reasons = [str(r).strip() for r in (indextts25_status.get("reasons") or ()) if str(r).strip()]
        if reasons:
            status_lines.append("检测发现：" + "；".join(reasons[:3]))
        actions = [str(a).strip() for a in (indextts25_status.get("actions") or ()) if str(a).strip()]
        if actions:
            status_lines.append("修复建议：" + "；".join(actions[:2]))
        if status_lines:
            parts.append("\n".join(status_lines))
    parts.append(desc)
    if norm == "xhigh":
        parts.append(
            "请确认已阅读并知晓上述《bilibili 模型使用许可协议》与使用说明；"
            "下一步可选择镜像/自定义源或指定本地离线目录导入，失败或取消均会保留旧有安装。"
        )
    else:
        parts.append("确定要现在开始安装或修复吗？")
    return title, "\n\n".join(parts)


class VoiceEngineInstallWorker(QThread):
    """Unified background installer worker for ``low`` / ``medium`` / ``high`` / ``xhigh``."""

    progress = Signal(int, str)
    progress_detail = Signal(object)
    completed = Signal(object)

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
        indextts25_backend: str = "",
        include_vulkan: bool = False,
        license_acknowledged: bool = False,
        data_root: str = "",
        script_resolver: Callable[[str], Path | None] | None = None,
        mirror_mode: str = "auto",
        source_selection: DownloadSourceSelection | None = None,
        custom_source_kind: str = "",
        custom_source_url: str = "",
        audio_config: Any | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._runtime_dir = runtime_dir
        self._python_exe = python_exe
        self._cancel_event = cancel_event
        self._indextts25_offline_dir = str(indextts25_offline_dir or "").strip()
        self._indextts25_backend = str(indextts25_backend or "").strip().lower()
        self._include_vulkan = bool(include_vulkan)
        self._license_acknowledged = bool(license_acknowledged)
        self._data_root = str(data_root or "").strip()
        self._script_resolver = script_resolver
        self._audio_config = audio_config
        if source_selection is None:
            source_selection = DownloadSourceSelection(
                mode=normalize_mirror_mode(mirror_mode),
                custom_kind=custom_source_kind,
                custom_url=custom_source_url,
            )
        try:
            self._source_selection = source_selection.normalized()
        except ValueError:
            self._source_selection = DownloadSourceSelection(
                mode=normalize_mirror_mode(mirror_mode)
            )
        self._mirror_mode = self._source_selection.script_mirror_mode
        self._selected_source_text = self._source_selection.selected_display()
        self._actual_source_text = ""
        self._stage_text = "正在准备安装环境，请稍候…"
        self._stage_percent: int | None = None
        self._package_downloaded_bytes: int | None = None
        self._package_total_bytes: int | None = None
        self._current_file = ""
        self._current_file_received: int | None = None
        self._current_file_total: int | None = None
        self._current_file_percent: int | None = None
        self._speed_bps: int | None = None
        self._probing_done: int | None = None
        self._probing_total: int | None = None
        self._probing_detail = ""
        self._file_bytes: dict[str, int] = {}
        self._file_totals: dict[str, int] = {}

        if tier is not None:
            norm_tier = normalize_tts_tier(tier)
            self._tier = norm_tier
            if norm_tier == "low":
                self._device_mode = "cpu"
                self._with_cosyvoice = False
            elif norm_tier == "medium":
                self._device_mode = "gpu"
                self._with_cosyvoice = False
            elif norm_tier == "high":
                self._device_mode = "gpu"
                self._with_cosyvoice = True
            else:
                self._device_mode = "auto"
                self._with_cosyvoice = False
        else:
            self._device_mode = (
                device_mode
                if device_mode in ("auto", "cpu", "gpu", "cuda", "rocm")
                else "auto"
            )
            self._with_cosyvoice = bool(with_cosyvoice)
            if self._with_cosyvoice:
                self._tier = "high"
            elif self._device_mode in ("gpu", "cuda", "rocm"):
                self._tier = "medium"
            else:
                self._tier = "low"

        self._proc: subprocess.Popen[str] | None = None
        self._proc_guard: _ProcessTreeGuard | None = None
        self._proc_lock = threading.Lock()

    @property
    def tier(self) -> str:
        return self._tier

    @property
    def source_selection(self) -> DownloadSourceSelection:
        return self._source_selection

    @property
    def selected_source_label(self) -> str:
        return self._selected_source_text

    def _snapshot(self, **updates: Any) -> InstallProgressSnapshot:
        values: dict[str, Any] = {
            "stage": self._stage_text,
            "stage_percent": self._stage_percent,
            "package_downloaded_bytes": self._package_downloaded_bytes,
            "package_total_bytes": self._package_total_bytes,
            "current_file": self._current_file,
            "file_downloaded_bytes": self._current_file_received,
            "file_total_bytes": self._current_file_total,
            "file_percent": self._current_file_percent,
            "speed_bps": self._speed_bps,
            "selected_source": self._selected_source_text,
            "actual_source": self._actual_source_text,
            "probing_done": self._probing_done,
            "probing_total": self._probing_total,
            "probing_detail": self._probing_detail,
            "busy": True,
        }
        values.update(updates)
        return InstallProgressSnapshot(**values)

    def _emit_detail(self, snapshot: InstallProgressSnapshot | None = None) -> None:
        self.progress_detail.emit(snapshot if snapshot is not None else self._snapshot())

    def _set_source_selection(self, selection: DownloadSourceSelection) -> None:
        self._source_selection = selection.normalized()
        self._mirror_mode = self._source_selection.script_mirror_mode
        self._selected_source_text = self._source_selection.selected_display()

    def _source_env_for_child(self, base_env: Mapping[str, str]) -> dict[str, str]:
        lock_root = self._lock_data_root()
        if lock_root:
            from openvts_live.storage.storage_policy import infer_install_root
            from openvts_live.storage.voice_env_guard import (
                sanitize_dependency_env,
                voice_deps_root_for_runtime,
            )

            private_py_dir = infer_install_root(lock_root) / "runtime" / "python"
            rt_dir = str(self._runtime_dir or "").strip() or None
            env = sanitize_dependency_env(
                lock_root,
                env=base_env,
                private_dir=private_py_dir,
                runtime_dir=rt_dir,
            )
            if rt_dir:
                env["OPENVTS_VOICE_DEPS_DIR"] = str(voice_deps_root_for_runtime(rt_dir))
        else:
            env = dict(base_env)
        mode = self._source_selection.mode
        if mode in ("cn", "global"):
            for key in (
                "OPENVTS_PIP_INDEX",
                "OPENVTS_GITHUB_MIRROR",
                "HF_ENDPOINT",
                "OPENVTS_ROCM_INDEX",
            ):
                env.pop(key, None)
        if mode == "custom":
            env.update(self._source_selection.env_overrides())
        # Map explicit AudioConfig source/offline/allow_http fields into installer env.
        ac = self._audio_config
        if ac is not None:
            _c3_map = (
                ("tts_cosyvoice3_backend", "OPENVTS_COSYVOICE3_BACKEND"),
                ("tts_cosyvoice3_offline_dir", "OPENVTS_COSYVOICE3_OFFLINE_DIR"),
                ("tts_cosyvoice3_model_url", "OPENVTS_COSYVOICE3_MODEL_URL"),
                ("tts_cosyvoice3_model_sha256", "OPENVTS_COSYVOICE3_MODEL_SHA256"),
                ("tts_cosyvoice3_runtime_url", "OPENVTS_COSYVOICE3_RUNTIME_URL"),
                ("tts_cosyvoice3_runtime_sha256", "OPENVTS_COSYVOICE3_RUNTIME_SHA256"),
                ("tts_cosyvoice3_ggml_url", "OPENVTS_COSYVOICE3_GGML_URL"),
                ("tts_cosyvoice3_ggml_sha256", "OPENVTS_COSYVOICE3_GGML_SHA256"),
                ("tts_indextts25_backend", "OPENVTS_INDEXTTS25_BACKEND"),
                ("tts_indextts25_offline_dir", "OPENVTS_INDEXTTS25_OFFLINE_DIR"),
                ("tts_indextts25_model_url", "OPENVTS_INDEXTTS25_MODEL_URL"),
                ("tts_indextts25_model_sha256", "OPENVTS_INDEXTTS25_MODEL_SHA256"),
                ("tts_indextts25_runtime_url", "OPENVTS_INDEXTTS25_RUNTIME_URL"),
                ("tts_indextts25_runtime_sha256", "OPENVTS_INDEXTTS25_RUNTIME_SHA256"),
                ("tts_indextts25_vulkan_runtime_url", "OPENVTS_INDEXTTS25_VULKAN_RUNTIME_URL"),
                ("tts_indextts25_vulkan_runtime_sha256", "OPENVTS_INDEXTTS25_VULKAN_RUNTIME_SHA256"),
            )
            for attr, env_name in _c3_map:
                val = str(getattr(ac, attr, "") or "").strip()
                if val:
                    env[env_name] = val
            from openvts_live.storage.download_sources import resolve_gpt_sovits_source_env

            env.update(resolve_gpt_sovits_source_env(ac, env=env))
            if bool(getattr(ac, "tts_cosyvoice3_allow_http", False)):
                env["OPENVTS_COSYVOICE3_ALLOW_HTTP"] = "1"
            if bool(getattr(ac, "tts_indextts25_allow_http", False)):
                env["OPENVTS_INDEXTTS25_ALLOW_HTTP"] = "1"
        if self._indextts25_offline_dir:
            env["OPENVTS_INDEXTTS25_OFFLINE_DIR"] = self._indextts25_offline_dir
        if self._indextts25_backend in ("cpu", "vulkan"):
            env["OPENVTS_INDEXTTS25_BACKEND"] = self._indextts25_backend
        env["OPENVTS_MIRROR_MODE"] = self._mirror_mode
        return env

    def _kill_proc(
        self,
        proc: subprocess.Popen[str] | None = None,
        guard: _ProcessTreeGuard | None = None,
    ) -> None:
        if proc is None or guard is None:
            with self._proc_lock:
                if proc is None:
                    proc = self._proc
                if guard is None:
                    guard = self._proc_guard
        killed_by_guard = guard.terminate() if guard is not None else False
        if not killed_by_guard:
            _terminate_process_tree(proc)

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self._kill_proc()

    def _emit_cancelled(self) -> None:
        self.completed.emit(
            {
                "success": False,
                "cancelled": True,
                "tier": self._tier,
                "message_zh": "安装已取消",
                "status": {},
            }
        )

    def _resolve_script(self) -> Path | None:
        if self._script_resolver is not None:
            return self._script_resolver(self._tier)
        return None

    def _attach_guard_summary(self, status: dict[str, Any]) -> dict[str, Any]:
        result = dict(status)
        try:
            from openvts_live.storage.voice_env_guard import (
                STATUS_DEGRADED,
                STATUS_MISSING,
                STATUS_UNVERIFIED,
                check_voice_environment,
            )

            norm_tier = str(self._tier or "low").strip().lower()
            report = check_voice_environment(
                self._lock_data_root(),
                active_tier=norm_tier,
                audio_config=self._audio_config,
                deep=False,
                runtime_dir=str(self._runtime_dir or "").strip() or None,
            )
            guard = (report.get("tiers") or {}).get(norm_tier) or {}
            guard_detail = guard.get("detail") if isinstance(guard.get("detail"), dict) else {}
            guard_status = str(guard.get("status") or "")
            guard_reasons = [str(r) for r in (guard.get("reasons") or []) if str(r).strip()]
            guard_actions = [str(a) for a in (guard.get("actions") or []) if str(a).strip()]
            assets_ready = bool(result.get("ready"))
            lang_supported = bool(guard_detail.get("language_supported", True))
            jp_unsupported = bool(guard_detail.get("jp_unsupported", False))
            result["assets_ready"] = assets_ready
            result["dependency_ready"] = assets_ready
            result["language_supported"] = lang_supported
            result["jp_unsupported"] = jp_unsupported
            result["guard"] = {
                "status": guard_status,
                "tier": str(guard.get("tier") or norm_tier),
                "engine": str(guard.get("engine") or ""),
                "backend": str(guard.get("backend") or ""),
                "reasons": guard_reasons,
                "actions": guard_actions,
                "language_supported": lang_supported,
                "jp_unsupported": jp_unsupported,
            }
            if (
                guard_status in (STATUS_DEGRADED, STATUS_UNVERIFIED, STATUS_MISSING)
                or jp_unsupported
                or not lang_supported
            ):
                result["ready"] = False
                if jp_unsupported and assets_ready:
                    result["status"] = "unsupported_language"
                if guard_reasons:
                    result["guard_reason_zh"] = guard_reasons[0]
                    if not str(result.get("reason_zh") or "").strip():
                        result["reason_zh"] = guard_reasons[0]
        except Exception:
            pass
        return result

    def _sync_voice_env_manifest(self) -> None:
        try:
            from openvts_live.storage.voice_env_guard import repair_voice_environment

            repair_voice_environment(
                self._lock_data_root(),
                audio_config=self._audio_config,
            )
        except Exception:
            pass

    def _runtime_probe_gate(self) -> dict[str, Any]:
        cached = getattr(self, "_cached_runtime_gate", None)
        if cached is not None:
            return cached
        data_root = self._lock_data_root()
        if not data_root:
            gate: dict[str, Any] = {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }
            self._cached_runtime_gate = gate
            return gate
        try:
            from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

            gate = resolve_runtime_probe_gate(
                data_root,
                audio_config=self._audio_config,
                runtime_dir=self._runtime_dir,
            )
        except Exception:
            gate = {
                "blocked": False,
                "blocked_reason": "",
                "migration_hint": "",
                "repair_hint": "",
                "hint_zh": "",
            }
        self._cached_runtime_gate = gate
        return gate

    @staticmethod
    def _blocked_status_dict(gate: dict[str, Any]) -> dict[str, Any]:
        status = voice_gate_blocked_status(gate)
        status["detail_zh"] = voice_gate_tooltip(gate)
        return status

    def _check_status(self) -> dict[str, Any]:
        gate = self._runtime_probe_gate()
        if gate.get("blocked"):
            return self._blocked_status_dict(gate)
        if self._tier == "xhigh":
            backend = (
                self._indextts25_backend
                or str(getattr(self._audio_config, "tts_indextts25_backend", "cpu") or "cpu")
                .strip()
                .lower()
                or "cpu"
            )
            status = dict(indextts25_runtime_status(self._runtime_dir, backend=backend))
            dep_diag = diagnose_indextts25_private_deps(self._runtime_dir, backend=backend)
            status["deps"] = dep_diag
            if status.get("status") in ("missing", "degraded", "unverified"):
                status["ready"] = False
            return self._attach_guard_summary(status)
        if self._tier == "high":
            from openvts_live.storage.cosyvoice3_assets import cosyvoice3_runtime_status

            c3 = dict(cosyvoice3_runtime_status(self._runtime_dir))
            c3["bridge_required"] = False
            c3["bridge_ready"] = False
            c3["legacy_bridge_ready"] = False
            gpt_anchor_ready = False
            with contextlib.suppress(Exception):
                from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

                gsv_st = gpt_sovits_runtime_status(self._runtime_dir, verify_sha256=False)
                gpt_anchor_ready = bool(gsv_st.get("ready"))
            c3["gpt_anchor_ready"] = gpt_anchor_ready
            return self._attach_guard_summary(c3)
        if self._tier in ("low", "medium"):
            from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

            def _opt(name: str) -> Any:
                return (
                    getattr(self._audio_config, name, None)
                    if self._audio_config is not None
                    else None
                )

            status = gpt_sovits_runtime_status(
                self._runtime_dir,
                model_dir=_opt("tts_gpt_sovits_model_dir"),
                offline_dir=_opt("tts_gpt_sovits_offline_dir"),
                code_dir=_opt("tts_gpt_sovits_code_dir"),
                python_exe=_opt("tts_gpt_sovits_python_exe"),
                pydeps_dir=_opt("tts_gpt_sovits_pydeps_dir"),
                verify_sha256=False,
                check_python_deps=True,
            )
            return self._attach_guard_summary(status)
        return self._attach_guard_summary(
            {
                "ready": False,
                "removed": True,
                "reason_zh": "旧版 MOSS-TTS-Nano 引擎已退役，请使用当前支持的四档语音引擎。",
            }
        )

    def _build_command(self, script: Path, python_exe: str) -> list[str]:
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
            "-DeviceMode",
            self._device_mode,
            "-MirrorMode",
            self._mirror_mode,
        ]
        if self._tier != "xhigh" and self._with_cosyvoice:
            cmd.append("-WithCosyVoice")
        data_root_arg = self._lock_data_root()
        if data_root_arg:
            cmd.extend(["-DataRoot", data_root_arg])
        return cmd

    def _lock_data_root(self) -> str:
        if self._data_root:
            return self._data_root
        runtime_path = Path(self._runtime_dir).expanduser()
        if runtime_path.name.lower() == "tts_runtime":
            return str(runtime_path.parent)
        env_root = os.environ.get("OPENVTS_APP_ROOT", "").strip()
        if env_root:
            return str(Path(env_root) / "data")
        return str(runtime_path.parent if runtime_path.parent != runtime_path else runtime_path)

    def _evaluate_result(
        self,
        *,
        code: int,
        status: dict[str, Any],
        recent_lines: list[str],
        last_error: str,
        log_path: str | Path | None = None,
    ) -> tuple[bool, str]:
        if self._cancel_event.is_set():
            return False, "已取消安装。"
        tier_label = VOICE_TIER_NAMES_ZH.get(self._tier, "语音引擎")
        if code == 0:
            if self._tier == "xhigh" and status.get("ready") and status.get("status") == "pass":
                return True, f"{tier_label}已就绪！"
            if self._tier == "high":
                if status.get("ready"):
                    be = str(status.get("ggml_backend") or "vulkan").upper()
                    return True, f"{tier_label}（CosyVoice3 量化版 · {be}）已就绪！"
                return (
                    False,
                    "高档语音组件（CosyVoice3 量化版）尚未完成安装，请检查网络或日志后重试。",
                )
            elif self._tier == "medium" and status.get("ready"):
                if status.get("gpu_available"):
                    return True, f"{tier_label}（显卡加速）已就绪！"
                return (
                    False,
                    "中档语音需要显卡加速，但安装后未检测到可用 GPU，"
                    "请检查显卡驱动或日志后重试。",
                )
            elif status.get("ready"):
                return True, "内置语音引擎已就绪！"
        return (
            False,
            _format_voicelab_install_error(
                recent_lines,
                last_error=last_error,
                exit_code=code,
                runtime_dir=self._runtime_dir,
                tier=self._tier,
                log_path=log_path,
                resolve_log_fallback=False,
            ),
        )

    def _install_indextts25(self) -> None:
        from openvts_live.storage.indextts25_assets import (
            Indextts25CancelledError,
            Indextts25SourceConfig,
            import_indextts25_from_local,
            install_indextts25_assets,
        )

        env_overrides = self._source_env_for_child(os.environ)
        overrides: dict[str, Any] = {"mirror_mode": self._mirror_mode}
        if self._indextts25_backend in ("cpu", "vulkan"):
            overrides["backend"] = self._indextts25_backend
        if self._indextts25_offline_dir:
            overrides["offline_dir"] = self._indextts25_offline_dir
        src_cfg = Indextts25SourceConfig.from_env_and_mapping(overrides, env=env_overrides)
        want_vulkan = bool(self._include_vulkan or src_cfg.backend == "vulkan")

        def _on_progress(label: str, received: int, total: int, src_display: str) -> None:
            if label == STAGE_PROBING:
                self._handle_probe_progress(received, total, src_display)
                return
            self._clear_probe_progress()
            self._current_file = label
            self._current_file_received = int(received)
            self._current_file_total = int(total) if total > 0 else None
            pct = int(min(100, round((received * 100.0) / total))) if total > 0 else -1
            self._current_file_percent = pct if pct >= 0 else None
            self._stage_percent = pct if pct >= 0 else None
            action = "正在导入并校验" if src_cfg.offline_dir else "正在下载并校验"
            self._stage_text = f"{action} {label}…"
            if src_display:
                self._actual_source_text = src_display
            self.progress.emit(pct, self._stage_text)
            self._emit_detail()

        try:
            if src_cfg.offline_dir:
                self.progress.emit(0, "正在从本地离线目录导入并校验所需组件…")
                self._actual_source_text = f"offline:{Path(src_cfg.offline_dir).name}"
                self._emit_detail()
                import_indextts25_from_local(
                    self._runtime_dir,
                    src_cfg.offline_dir,
                    include_vulkan=want_vulkan,
                    license_acknowledged=self._license_acknowledged,
                    verify_hashes=src_cfg.verify_hashes,
                    cancel_event=self._cancel_event,
                    progress_callback=_on_progress,
                )
            else:
                self.progress.emit(0, "正在准备安装超高档语音…")
                install_indextts25_assets(
                    self._runtime_dir,
                    source_config=src_cfg,
                    include_vulkan=want_vulkan,
                    license_acknowledged=self._license_acknowledged,
                    cancel_event=self._cancel_event,
                    progress_callback=_on_progress,
                )
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            status = self._check_status()
            overall = str(status.get("status") or "missing").strip().lower()
            guard_status = str((status.get("guard") or {}).get("status") or "").strip().lower()
            ok = bool(
                status.get("ready")
                and overall == "pass"
                and guard_status not in ("degraded", "unverified", "missing")
            )
            log_path: Path | None = None
            if ok:
                self._sync_voice_env_manifest()
                msg = "超高档语音已就绪！当前使用电脑处理器运行。"
            elif overall == "unverified" or guard_status == "unverified":
                reasons = [
                    _redact_install_error_text(r)
                    for r in (status.get("reasons") or ())
                    if str(r).strip()
                ]
                detail = "；".join(reasons[:2])
                cpu_note = "电脑处理器模式已就绪；" if bool(status.get("cpu_ready")) else ""
                msg = (
                    f"{cpu_note}显卡加速模式尚未验证，暂不能算作就绪"
                    + (f"：{detail}" if detail else "")
                    + "。请切换回电脑处理器模式使用。"
                )
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                msg = _append_log_path_hint(msg, log_path)
            elif overall == "degraded" or guard_status == "degraded":
                reasons = [
                    _redact_install_error_text(r)
                    for r in (status.get("reasons") or ())
                    if str(r).strip()
                ]
                actions = [
                    _redact_install_error_text(a)
                    for a in (status.get("actions") or ())
                    if str(a).strip()
                ]
                detail = "；".join(reasons[:2]) or "部分组件需要重新检查。"
                act = f" 处理建议：{'；'.join(actions[:2])}" if actions else ""
                msg = f"超高档语音需要修复，暂时还不能使用：{detail}{act}"
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                msg = _append_log_path_hint(msg, log_path)
            else:
                reasons = [
                    _redact_install_error_text(r)
                    for r in (status.get("reasons") or ())
                    if str(r).strip()
                ]
                detail = "；".join(reasons[:2]) or "安装后检查未通过。"
                msg = f"超高档语音尚未就绪：{detail}（已保留原有安装，如有）"
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                msg = _append_log_path_hint(msg, log_path)
            self.completed.emit(
                {
                    "success": ok,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": msg,
                    "status": status,
                    "log_path": str(log_path) if log_path else "",
                }
            )
        except Indextts25CancelledError:
            self._emit_cancelled()
        except Exception as exc:
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            detail = _redact_install_error_text(getattr(exc, "user_message", "") or exc)
            log_path = _append_voice_install_failure_log(
                self._lock_data_root(), tier=self._tier, message=detail
            )
            friendly = f"超高档语音安装失败，已保留原有安装（如有）：{detail}"
            friendly = _append_log_path_hint(friendly, log_path)
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": friendly,
                    "raw_error": detail,
                    "status": self._check_status(),
                    "log_path": str(log_path) if log_path else "",
                }
            )

    def _emit_prelaunch_failure(
        self,
        message: str,
        *,
        raw_error: str | None = None,
        status: dict[str, Any] | None = None,
        write_log: bool = True,
    ) -> None:
        safe_message = _redact_install_error_text(message)
        safe_raw = _redact_install_error_text(
            raw_error if raw_error is not None else safe_message
        )
        log_path = (
            _append_voice_install_failure_log(
                self._lock_data_root(), tier=self._tier, message=safe_message
            )
            if write_log
            else None
        )
        message_zh = _append_log_path_hint(safe_message, log_path) if write_log else safe_message
        if status is None:
            with contextlib.suppress(Exception):
                status = self._check_status()
        self.completed.emit(
            {
                "success": False,
                "cancelled": False,
                "tier": self._tier,
                "message_zh": message_zh,
                "raw_error": safe_raw,
                "status": status if status is not None else {},
                "log_path": str(log_path) if log_path else "",
            }
        )

    def _reset_progress_state(self) -> None:
        self._actual_source_text = ""
        self._stage_text = "正在准备安装环境，请稍候…"
        self._stage_percent = None
        self._package_downloaded_bytes = None
        self._package_total_bytes = None
        self._current_file = ""
        self._current_file_received = None
        self._current_file_total = None
        self._current_file_percent = None
        self._speed_bps = None
        self._probing_done = None
        self._probing_total = None
        self._probing_detail = ""
        self._file_bytes.clear()
        self._file_totals.clear()

    def _handle_probe_progress(self, done: Any, total: Any, detail: Any) -> None:
        """Update user-visible probing state from the 4-arg progress callback."""
        try:
            done_i = max(0, int(done or 0))
        except (TypeError, ValueError):
            done_i = 0
        try:
            total_i = max(0, int(total or 0))
        except (TypeError, ValueError):
            total_i = 0
        text = _redact_install_error_text(str(detail or "").strip())
        if not text:
            text = PROBING_STAGE_TITLE_ZH
        summary_like = (
            text.startswith("已选最快源：")
            or text == PROBING_ALL_FAILED_ZH
            or text.startswith("测速未获响应")
        )
        self._probing_done = done_i
        self._probing_total = total_i if total_i > 0 else None
        self._probing_detail = text
        self._stage_percent = None
        self._current_file = ""
        self._current_file_received = None
        self._current_file_total = None
        self._current_file_percent = None
        if summary_like:
            self._stage_text = text
            best = _extract_probe_best_source(text)
            if best:
                self._actual_source_text = best
            self.progress.emit(-1, text)
        else:
            self._stage_text = PROBING_STAGE_TITLE_ZH
            pct = (
                int(min(100, round(done_i * 100.0 / total_i)))
                if total_i > 0
                else -1
            )
            self.progress.emit(pct, PROBING_STAGE_TITLE_ZH)
        self._emit_detail()

    def _clear_probe_progress(self) -> None:
        self._probing_done = None
        self._probing_total = None
        self._probing_detail = ""

    def _handle_stdout_line(self, line: str) -> bool:
        stripped = str(line or "").strip()
        if not stripped:
            return False
        if stripped.startswith("[DL]"):
            parsed = parse_download_progress_line(stripped)
            if parsed is None:
                return False
            snapshot, dl_pct, dl_text = parsed
            filename = snapshot.current_file
            received = snapshot.file_downloaded_bytes or 0
            total = snapshot.file_total_bytes or 0
            self._file_bytes[filename] = max(self._file_bytes.get(filename, 0), received)
            if total > 0:
                self._file_totals[filename] = total
            self._package_downloaded_bytes = sum(self._file_bytes.values())
            self._current_file = filename
            self._current_file_received = received
            self._current_file_total = total if total > 0 else None
            self._current_file_percent = snapshot.file_percent
            self._speed_bps = snapshot.speed_bps
            self._stage_text = f"正在下载 {filename}"
            self.progress.emit(dl_pct if dl_pct is not None else -1, dl_text)
            self._emit_detail()
            return True
        if stripped.startswith("[PKG]"):
            package = parse_package_progress_fields(stripped)
            if package is None:
                return False
            self._package_downloaded_bytes = package["received"]
            self._package_total_bytes = package["total"] if package["total"] > 0 else None
            self._emit_detail()
            return True
        if stripped.startswith("[SRC]"):
            body = stripped.removeprefix("[SRC]").strip()
            if body.lower().startswith("actual="):
                body = body.split("=", 1)[1].strip()
            actual = extract_redacted_sources(body) or redact_source_url(body)
            if actual:
                self._actual_source_text = actual
                self._emit_detail()
            return True
        progress_match = _PROGRESS_RE.match(stripped)
        if progress_match:
            percent = max(0, min(100, int(progress_match.group(1))))
            message = progress_match.group(2).strip()
            self._stage_percent = percent
            if message:
                self._stage_text = friendly_install_stage_text(message)
            self.progress.emit(percent, message)
            self._emit_detail()
            return True
        if stripped.startswith("[STAGE]"):
            raw_stage = stripped.removeprefix("[STAGE]").strip()
            stage = friendly_install_stage_text(raw_stage)
            if stage:
                self._stage_text = stage
            sources = extract_redacted_sources(raw_stage)
            if sources:
                self._actual_source_text = sources
            if stage:
                self.progress.emit(-1, stage)
            self._emit_detail()
            return True
        return False

    def _install_gpt_sovits(self) -> None:
        """Verify existing GPT-SoVITS v2ProPlus assets or run automatic resumable install.

        Reuses an already-valid local installation without network or pip calls,
        fails closed on tampered/corrupt local weights, and otherwise downloads
        pinned weights, lean source, and isolated Python dependencies with
        SHA-256 verification and rollback-safe staging.
        """
        from openvts_live.storage.gpt_sovits_assets import (
            GPT_SOVITS_READY_STAMP_NAME,
            gpt_sovits_runtime_status,
            write_gpt_sovits_ready_stamp,
        )
        from openvts_live.storage.gpt_sovits_installer import (
            install_gpt_sovits_assets,
        )

        def _opt(name: str) -> Any:
            return (
                getattr(self._audio_config, name, None)
                if self._audio_config is not None
                else None
            )

        try:
            self._stage_text = "正在校验现有 GPT-SoVITS v2ProPlus 权重（SHA-256）与源码…"
            self.progress.emit(5, self._stage_text)
            self._emit_detail()
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            status = gpt_sovits_runtime_status(
                self._runtime_dir,
                model_dir=_opt("tts_gpt_sovits_model_dir"),
                offline_dir=_opt("tts_gpt_sovits_offline_dir"),
                code_dir=_opt("tts_gpt_sovits_code_dir"),
                python_exe=_opt("tts_gpt_sovits_python_exe"),
                pydeps_dir=_opt("tts_gpt_sovits_pydeps_dir"),
                verify_sha256=True,
                check_python_deps=True,
            )
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            if bool(status.get("ready")):
                eff_gpu_backend = (
                    "cpu"
                    if self._tier == "low"
                    else (str(_opt("tts_gpt_sovits_gpu_backend") or "auto").strip().lower() or "auto")
                )
                if self._tier == "medium" and eff_gpu_backend in ("cuda", "rocm", "directml"):
                    from openvts_live.storage.gpt_sovits_installer import (
                        probe_gpt_sovits_hardware_for_install,
                    )

                    hw_reuse = probe_gpt_sovits_hardware_for_install(
                        status.get("python_exe"),
                        pydeps_dir=status.get("pydeps_dir") or None,
                        tier="medium",
                        requested_backend=eff_gpu_backend,
                    )
                    if not hw_reuse.gpu_supported:
                        msg = (
                            f"中档指定了 GPU 后端（{eff_gpu_backend.upper()}），"
                            f"但硬件实探未通过（{hw_reuse.detail}）；已拒绝静默回退 CPU。"
                        )
                        self.completed.emit(
                            {
                                "success": False,
                                "cancelled": False,
                                "tier": self._tier,
                                "message_zh": msg,
                                "status": self._attach_guard_summary(status),
                            }
                        )
                        return
                write_gpt_sovits_ready_stamp(
                    status["runtime_dir"],
                    digests=status.get("weight_digests") or {},
                    python_exe=str(status.get("python_exe") or ""),
                    pydeps_dir=str(status.get("pydeps_dir") or ""),
                    code_dir=str(status.get("code_dir") or ""),
                )
                self._sync_voice_env_manifest()
                attached = self._attach_guard_summary(status)
                guard_status = str((attached.get("guard") or {}).get("status") or "").strip().lower()
                jp_unsupported = bool(attached.get("jp_unsupported"))
                ok = bool(attached.get("ready")) and guard_status not in ("degraded", "unverified", "missing")
                tier_desc = (
                    "标准档（CPU FP32）" if self._tier == "low" else "中档（GPU FP32）"
                )
                if ok:
                    msg = (
                        f"GPT-SoVITS v2ProPlus {tier_desc} 本地权重 SHA-256、"
                        "精简源码必需文件与 Python 依赖校验通过，已就绪！"
                    )
                elif jp_unsupported:
                    msg = (
                        f"GPT-SoVITS v2ProPlus {tier_desc} 模型资产与依赖已具备，"
                        "但当前版本暂不支持日语（JP）语音合成，请将输出语言切换为中文（ZH）或英语（EN）。"
                    )
                else:
                    msg = str(
                        attached.get("guard_reason_zh")
                        or attached.get("reason_zh")
                        or f"GPT-SoVITS v2ProPlus {tier_desc} 环境状态未就绪。"
                    )
                self.progress.emit(100, msg)
                self.completed.emit(
                    {
                        "success": ok,
                        "cancelled": False,
                        "tier": self._tier,
                        "message_zh": msg,
                        "status": attached,
                    }
                )
                return

            if status.get("corrupt_files"):
                stale_stamp = Path(status["runtime_dir"]) / GPT_SOVITS_READY_STAMP_NAME
                if stale_stamp.is_file():
                    with contextlib.suppress(OSError):
                        stale_stamp.unlink()
                reason = str(
                    status.get("reason_zh") or "GPT-SoVITS v2ProPlus 本地权重校验失败（sha256_mismatch）。"
                )
                msg = (
                    f"{reason}（weights 许可尚未完全厘清，检测到损坏或被篡改的权重文件已中止安装；"
                    "请清理损坏文件或检查离线目录后重试。）"
                )
                self.completed.emit(
                    {
                        "success": False,
                        "cancelled": False,
                        "tier": self._tier,
                        "message_zh": msg,
                        "status": self._attach_guard_summary(status),
                    }
                )
                return

            def _on_install_progress(update: dict[str, Any]) -> None:
                raw_stage = str(update.get("stage") or "").strip()
                if raw_stage == STAGE_PROBING:
                    detail = str(update.get("message_zh") or PROBING_STAGE_TITLE_ZH)
                    done_val = update.get("probing_done")
                    total_val = update.get("probing_total")
                    if done_val is None or total_val is None:
                        pct_raw = update.get("percent")
                        if pct_raw is not None:
                            done_val = int(round(float(pct_raw)))
                            total_val = 100
                        else:
                            done_val, total_val = 0, 0
                    self._handle_probe_progress(done_val, total_val, detail)
                    if update.get("speed_bps") is not None:
                        self._speed_bps = int(update["speed_bps"])
                    actual_probe_src = str(update.get("source") or "").strip()
                    if actual_probe_src and detail.startswith("已选最快源："):
                        self._actual_source_text = actual_probe_src
                    self._emit_detail()
                    return
                self._clear_probe_progress()
                pct_raw = update.get("percent")
                pct = int(round(float(pct_raw))) if pct_raw is not None else -1
                if pct >= 0:
                    self._stage_percent = pct
                stage = str(update.get("message_zh") or update.get("stage") or "").strip()
                if stage:
                    self._stage_text = stage
                current_file = str(update.get("file") or "").strip()
                if current_file:
                    self._current_file = current_file
                if update.get("bytes_done") is not None:
                    self._current_file_received = int(update["bytes_done"])
                if update.get("bytes_total") is not None:
                    tot_b = int(update["bytes_total"])
                    self._current_file_total = tot_b if tot_b > 0 else None
                    if tot_b > 0 and self._current_file_received is not None:
                        self._current_file_percent = max(
                            0, min(100, int(round(self._current_file_received * 100.0 / tot_b)))
                        )
                if update.get("speed_bps") is not None:
                    self._speed_bps = int(update["speed_bps"])
                actual_src = str(update.get("source") or "").strip()
                if actual_src:
                    self._actual_source_text = actual_src
                if stage:
                    self.progress.emit(pct, stage)
                self._emit_detail()

            from openvts_live.storage.gpt_sovits_assets import GptSovitsSourceConfig
            from openvts_live.storage.gpt_sovits_installer import (
                GptSovitsInstallCancelled,
                GptSovitsInstallError,
            )

            child_env = self._source_env_for_child(os.environ)
            src_cfg = GptSovitsSourceConfig.from_env(
                mirror_mode=self._mirror_mode,
                offline_dir=str(_opt("tts_gpt_sovits_offline_dir") or ""),
                code_dir=str(_opt("tts_gpt_sovits_code_dir") or ""),
                python_exe=str(_opt("tts_gpt_sovits_python_exe") or ""),
                pydeps_dir=str(_opt("tts_gpt_sovits_pydeps_dir") or ""),
                verify_sha256=True,
                env=child_env,
            )
            eff_gpu_backend = (
                "cpu"
                if self._tier == "low"
                else (str(_opt("tts_gpt_sovits_gpu_backend") or "auto").strip().lower() or "auto")
            )
            try:
                install_res = install_gpt_sovits_assets(
                    self._runtime_dir,
                    tier="medium" if self._tier == "medium" else "low",
                    gpu_backend=eff_gpu_backend,
                    model_dir=_opt("tts_gpt_sovits_model_dir"),
                    source_config=src_cfg,
                    cancel_event=self._cancel_event,
                    progress_cb=_on_install_progress,
                )
            except GptSovitsInstallCancelled:
                self._emit_cancelled()
                return
            except GptSovitsInstallError as exc:
                from openvts_live.storage.gpt_sovits_assets import (
                    remove_stale_gpt_sovits_ready_stamp,
                )

                remove_stale_gpt_sovits_ready_stamp(status["runtime_dir"])
                detail = _redact_install_error_text(
                    getattr(exc, "user_message", "") or exc
                )
                msg = detail or "GPT-SoVITS v2ProPlus 自动安装失败。"
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                if "许可" not in msg:
                    msg = (
                        f"{msg}（weights 许可尚未完全厘清，发布包不随包打包或再分发权重；"
                        "可切换镜像源或在设置中配置离线目录后重试。）"
                    )
                msg = _append_log_path_hint(msg, log_path)
                self.completed.emit(
                    {
                        "success": False,
                        "cancelled": False,
                        "tier": self._tier,
                        "message_zh": msg,
                        "raw_error": detail or "GPT-SoVITS v2ProPlus 自动安装失败。",
                        "status": self._attach_guard_summary(self._check_status()),
                        "log_path": str(log_path) if log_path else "",
                    }
                )
                return

            if self._cancel_event.is_set():
                self._emit_cancelled()
                return

            self._sync_voice_env_manifest()
            attached = self._attach_guard_summary(install_res)
            guard_status = str((attached.get("guard") or {}).get("status") or "").strip().lower()
            jp_unsupported = bool(attached.get("jp_unsupported"))
            ok = bool(attached.get("ready")) and guard_status not in ("degraded", "unverified", "missing")
            tier_desc = (
                "标准档（CPU FP32）" if self._tier == "low" else "中档（GPU FP32）"
            )
            hw_info = install_res.get("hardware_probe") or {}
            fallback_hint = str(hw_info.get("fallback_hint_zh") or "").strip()
            if ok:
                msg = f"GPT-SoVITS v2ProPlus {tier_desc} 安装与 SHA-256 校验完成，已就绪！"
                if fallback_hint:
                    msg = f"{msg}（{fallback_hint}）"
            elif jp_unsupported:
                msg = (
                    f"GPT-SoVITS v2ProPlus {tier_desc} 模型资产与依赖已具备，"
                    "但当前版本暂不支持日语（JP）语音合成，请将输出语言切换为中文（ZH）或英语（EN）。"
                )
            else:
                msg = str(
                    attached.get("guard_reason_zh")
                    or attached.get("reason_zh")
                    or f"GPT-SoVITS v2ProPlus {tier_desc} 环境状态未就绪。"
                )
            self.progress.emit(100, msg)
            self.completed.emit(
                {
                    "success": ok,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": msg,
                    "status": attached,
                }
            )
        except InterruptedError:
            self._emit_cancelled()
        except Exception as exc:
            detail = _redact_install_error_text(getattr(exc, "user_message", "") or exc)
            log_path = _append_voice_install_failure_log(
                self._lock_data_root(), tier=self._tier, message=detail
            )
            msg = _append_log_path_hint(
                f"GPT-SoVITS v2ProPlus 安装/校验失败：{detail}", log_path
            )
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": msg,
                    "raw_error": detail,
                    "status": self._check_status(),
                    "log_path": str(log_path) if log_path else "",
                }
            )

    def _install_cosyvoice3(self) -> None:
        from openvts_live.storage.cosyvoice3_assets import (
            CosyVoice3CancelledError,
            CosyVoice3SourceConfig,
            install_cosyvoice3_assets,
        )

        env_overrides = self._source_env_for_child(os.environ)
        src_cfg = CosyVoice3SourceConfig.from_env_and_mapping(
            {"mirror_mode": self._mirror_mode},
            env=env_overrides,
        )

        def _on_progress(label: str, received: int, total: int, src_display: str) -> None:
            if label == STAGE_PROBING:
                self._handle_probe_progress(received, total, src_display)
                return
            self._clear_probe_progress()
            self._current_file = label
            self._current_file_received = int(received)
            self._current_file_total = int(total) if total > 0 else None
            pct = int(min(100, round((received * 100.0) / total))) if total > 0 else -1
            self._current_file_percent = pct if pct >= 0 else None
            self._stage_percent = pct if pct >= 0 else None
            self._stage_text = f"正在下载并校验 {label}…"
            if src_display:
                self._actual_source_text = src_display
            self.progress.emit(pct, self._stage_text)
            self._emit_detail()

        try:
            self.progress.emit(0, "正在准备安装高档语音（CosyVoice3-0.5B-2512 量化版，支持断点续传）…")
            status = dict(
                install_cosyvoice3_assets(
                    self._runtime_dir,
                    source_config=src_cfg,
                    cancel_event=self._cancel_event,
                    progress_callback=_on_progress,
                )
            )
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return

            c3_ready = bool(status.get("ready"))
            legacy_bridge_ready = False
            gpt_anchor_ready = False
            with contextlib.suppress(Exception):
                from openvts_live.storage.gpt_sovits_assets import gpt_sovits_runtime_status

                gpt_anchor_ready = bool(
                    gpt_sovits_runtime_status(self._runtime_dir, verify_sha256=False).get("ready")
                )
            status["bridge_required"] = False
            status["bridge_ready"] = legacy_bridge_ready
            status["legacy_bridge_ready"] = legacy_bridge_ready
            status["gpt_anchor_ready"] = gpt_anchor_ready
            status = self._attach_guard_summary(status)
            guard_status = str((status.get("guard") or {}).get("status") or "").strip().lower()
            ok = bool(
                c3_ready
                and status.get("ready", c3_ready)
                and guard_status not in ("degraded", "unverified", "missing")
            )
            be = str(status.get("ggml_backend") or "vulkan").upper()
            log_path: Path | None = None
            guard_reasons = [
                _redact_install_error_text(r)
                for r in ((status.get("guard") or {}).get("reasons") or ())
                if str(r).strip()
            ]
            if ok:
                self._sync_voice_env_manifest()
                extra_note = (
                    "已定稿参考音/单条 WAV 可直接使用。"
                    if gpt_anchor_ready
                    else "已定稿参考音/单条 WAV 可直接使用；如需多轨/内置音色捏声，请另行安装标准档 GPT-SoVITS v2ProPlus。"
                )
                msg = f"高档语音（CosyVoice3 量化版 · {be}）已就绪！{extra_note}"
            elif c3_ready and bool(status.get("jp_unsupported")):
                msg = (
                    "高档语音（CosyVoice3 量化版）模型资产已具备，"
                    "但当前版本暂不支持日语（JP）语音合成，请将输出语言切换为中文（ZH）或英语（EN）。"
                )
            elif c3_ready and guard_status in ("degraded", "unverified"):
                detail = "；".join(guard_reasons[:2]) or "运行后端校验未通过。"
                msg = f"高档语音组件已下载，但后端校验未通过：{detail}"
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                msg = _append_log_path_hint(msg, log_path)
            else:
                detail = "；".join(guard_reasons[:2])
                if detail:
                    msg = (
                        f"高档语音（CosyVoice3 量化版）环境校验未通过：{detail}"
                        "（已保留续传进度与原有安装）。"
                    )
                else:
                    msg = "高档语音（CosyVoice3 量化版）安装未完成，已保留续传进度与原有安装。"
                log_path = _append_voice_install_failure_log(
                    self._lock_data_root(), tier=self._tier, message=msg
                )
                msg = _append_log_path_hint(msg, log_path)
            self.completed.emit(
                {
                    "success": ok,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": msg,
                    "status": status,
                    "log_path": str(log_path) if log_path else "",
                }
            )
        except CosyVoice3CancelledError:
            self._emit_cancelled()
        except Exception as exc:
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            detail = _redact_install_error_text(getattr(exc, "user_message", "") or exc)
            log_path = _append_voice_install_failure_log(
                self._lock_data_root(), tier=self._tier, message=detail
            )
            friendly = f"高档语音安装失败（已保留续传进度与原有安装）：{detail}"
            friendly = _append_log_path_hint(friendly, log_path)
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": False,
                    "tier": self._tier,
                    "message_zh": friendly,
                    "raw_error": detail,
                    "status": self._check_status(),
                    "log_path": str(log_path) if log_path else "",
                }
            )

    def run(self) -> None:
        if self._cancel_event.is_set():
            self._emit_cancelled()
            return
        gate = self._runtime_probe_gate()
        if gate.get("blocked"):
            blocked_status = self._blocked_status_dict(gate)
            blocked_msg = blocked_status["hint_zh"]
            self._emit_prelaunch_failure(
                blocked_msg,
                raw_error=blocked_msg,
                status=blocked_status,
                write_log=False,
            )
            return
        try:
            from openvts_live.storage.storage_migration import migration_block_message

            migration_message = migration_block_message(Path(self._lock_data_root()))
        except Exception:
            migration_message = ""
        if migration_message:
            self._emit_prelaunch_failure(migration_message)
            return
        self._reset_progress_state()
        self._emit_detail()
        if self._tier == "xhigh" and self._script_resolver is None:
            self._install_indextts25()
            return
        if self._tier == "high" and self._script_resolver is None:
            self._install_cosyvoice3()
            return
        if self._tier in ("low", "medium") and self._script_resolver is None:
            self._install_gpt_sovits()
            return
        script = self._resolve_script()
        if script is None:
            tier_label = VOICE_TIER_NAMES_ZH.get(self._tier, "语音引擎")
            self._emit_prelaunch_failure(
                f"未找到「{tier_label}」安装组件，请确认软件安装包完整。"
            )
            return

        python_exe = resolve_console_python_exe(self._python_exe)
        cmd = self._build_command(script, python_exe)
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        if self._cancel_event.is_set():
            # Cancel arrived while resolving the script/python: never spawn the installer.
            self._emit_cancelled()
            return
        guard: _ProcessTreeGuard | None = None
        lock_token: str | None = None
        runtime_path = Path(self._runtime_dir).expanduser() if self._runtime_dir else None
        install_log_path = runtime_path / "install.log" if runtime_path is not None else None
        lock_root = self._lock_data_root()
        data_root_path = Path(lock_root).expanduser() if lock_root else None
        launch_log_path = (
            data_root_path / "logs" / "launch.log" if data_root_path is not None else None
        )
        install_log_before = _file_signature(install_log_path)
        launch_log_before = _file_signature(launch_log_path)

        def _fresh_log(path: Path | None, before: tuple[int, int] | None) -> Path | None:
            if path is None or not path.is_file():
                return None
            current = _file_signature(path)
            if current is None:
                return None
            return path if before is None or current != before else None

        def _current_log_path() -> Path | None:
            fresh_install = (
                _fresh_log(install_log_path, install_log_before)
                if self._tier != "xhigh"
                else None
            )
            fresh_launch = _fresh_log(launch_log_path, launch_log_before)
            return fresh_install or fresh_launch

        try:
            from openvts_live.storage.storage_policy import (
                acquire_operation_lock,
                release_operation_lock,
            )

            lock_data_root = self._lock_data_root()
            lock_token = acquire_operation_lock(
                lock_data_root,
                "voice_install",
                info=f"tier={self._tier}",
            )
            child_env = self._source_env_for_child(os.environ)
            child_env["OPENVTS_OPERATION_LOCK_TOKEN"] = lock_token
            kwargs["env"] = child_env
            proc = subprocess.Popen(cmd, **kwargs)
            guard = _ProcessTreeGuard(proc)
            with self._proc_lock:
                self._proc = proc
                self._proc_guard = guard
            if self._cancel_event.is_set():
                # request_cancel() may have run before self._proc was assigned.
                self._kill_proc(proc, guard)
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    proc.wait(timeout=5)
                self._emit_cancelled()
                return
            assert proc.stdout is not None
            last_error = ""
            recent_lines: list[str] = []
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                recent_lines.append(line)
                if len(recent_lines) > 120:
                    recent_lines.pop(0)
                if self._handle_stdout_line(line):
                    continue
                if line.startswith("[ERROR]"):
                    err_text = line.removeprefix("[ERROR]").strip()
                    if err_text and not _is_voicelab_noise_line(err_text):
                        last_error = err_text
                        # Keep the bar where it was: errors are often recoverable retries.
                        self.progress.emit(-1, INSTALL_RETRY_HINT_ZH)
                        self._stage_text = INSTALL_RETRY_HINT_ZH
                        self._emit_detail()
            code = proc.wait()
            release_operation_lock(lock_data_root, lock_token)
            lock_token = None
            status = self._check_status()
            actual_log = _current_log_path()
            ok, msg = self._evaluate_result(
                code=code,
                status=status,
                recent_lines=recent_lines,
                last_error=last_error,
                log_path=actual_log,
            )
            if not ok and not self._cancel_event.is_set() and actual_log is None:
                actual_log = _append_voice_install_failure_log(
                    data_root_path,
                    tier=self._tier,
                    message=last_error or msg,
                )
                if actual_log is not None:
                    msg = _append_log_path_hint(msg, actual_log)
            if ok:
                self._sync_voice_env_manifest()
            self.completed.emit(
                {
                    "success": ok,
                    "cancelled": self._cancel_event.is_set(),
                    "tier": self._tier,
                    "message_zh": msg,
                    "status": status,
                    "log_path": str(actual_log) if actual_log else "",
                }
            )
        except Exception as exc:
            from openvts_live.ui.widgets.friendly_errors import friendly_error_zh

            detail = _redact_install_error_text(exc)
            is_storage_error = (
                "磁盘空间不足" in detail
                or "目标位置不可写" in detail
                or "请等待完成后再操作" in detail
            )
            actual_log = _current_log_path()
            if not self._cancel_event.is_set() and actual_log is None:
                actual_log = _append_voice_install_failure_log(
                    data_root_path, tier=self._tier, message=detail
                )
            message_zh = (
                detail
                if is_storage_error
                else _redact_install_error_text(f"安装没能开始：{friendly_error_zh(exc)}")
            )
            message_zh = _append_log_path_hint(message_zh, actual_log)
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": self._cancel_event.is_set(),
                    "tier": self._tier,
                    "message_zh": message_zh,
                    "raw_error": detail,
                    "status": self._check_status(),
                    "log_path": str(actual_log) if actual_log else "",
                }
            )
        finally:
            if lock_token is not None:
                with contextlib.suppress(Exception):
                    from openvts_live.storage.storage_policy import release_operation_lock

                    release_operation_lock(self._lock_data_root(), lock_token)
            if guard is not None:
                if self._cancel_event.is_set():
                    guard.terminate()
                else:
                    guard.close()
            with self._proc_lock:
                self._proc_guard = None
                self._proc = None


class VoiceInstallProgressDialog(QDialog):
    """Modal progress dialog displaying live download speed/MB progress and cancel button."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        tier: str,
        runtime_dir: str,
        python_exe: str | None = None,
        indextts25_offline_dir: str = "",
        license_acknowledged: bool = False,
        worker_factory: Callable[..., Any] | None = None,
        data_root: str | Path | None = None,
        audio_config: Any | None = None,
    ) -> None:
        super().__init__(parent)
        install_global_wheel_guard()
        self._tier = normalize_tts_tier(tier)
        self._audio_config = audio_config
        raw_rt = str(runtime_dir or "").strip()
        self._runtime_dir = str(Path(raw_rt).expanduser().resolve()) if raw_rt else ""
        self._data_root = (
            Path(data_root).expanduser() if data_root is not None else derive_data_root(raw_rt)
        )
        self._python_exe = resolve_console_python_exe(python_exe or sys.executable)
        self._indextts25_offline_dir = (
            str(indextts25_offline_dir or "").strip()
            or str(getattr(audio_config, "tts_indextts25_offline_dir", "") or "").strip()
        )
        self._license_acknowledged = bool(license_acknowledged)
        self._worker_factory = worker_factory
        self._cancel_event = threading.Event()
        self._worker: Any | None = None
        self._started = False
        self._finished = False
        self._closed = False
        self._retrying = False
        self._cancel_requested = False
        self._last_progress_value = 0
        self._last_file_progress_value = 0
        self._started_at: float | None = None
        self._elapsed_sec = 0.0
        self._snapshot = InstallProgressSnapshot()
        self._selection = read_saved_source_selection(self._data_root)
        self.install_ok: bool = False
        self.install_message: str = ""
        self._log_path: Path | None = None
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(200)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)
        _ACTIVE_INSTALL_DIALOGS.add(self)

        tier_label = VOICE_TIER_NAMES_ZH.get(self._tier, "语音引擎")
        self.setWindowTitle(f"正在安装 / 修复「{tier_label}」语音组件")
        self.setModal(True)
        self.resize(600, 500 if self._tier == "xhigh" else 380)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(10)

        self.source_title_label = QLabel("下载来源（开始前可选择）", self)
        self.source_title_label.setStyleSheet("font-weight: 600;")
        root.addWidget(self.source_title_label)

        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        self.source_combo = QComboBox(self)
        for mode in MIRROR_MODES:
            self.source_combo.addItem(MIRROR_LABELS[mode], mode)
        self.source_combo.addItem("自定义源", "custom")
        source_row.addWidget(self.source_combo, 1)
        self.custom_kind_combo = QComboBox(self)
        for kind in CUSTOM_SOURCE_KINDS:
            self.custom_kind_combo.addItem(CUSTOM_SOURCE_LABELS[kind], kind)
        source_row.addWidget(self.custom_kind_combo, 1)
        root.addLayout(source_row)

        self.custom_url_edit = QLineEdit(self)
        self.custom_url_edit.setPlaceholderText("自定义源地址（https://…）")
        root.addWidget(self.custom_url_edit)

        self.offline_dir_edit: QLineEdit | None = None
        self.offline_browse_btn: PushButton | None = None
        self.license_notice_label: QLabel | None = None
        self.license_ack_checkbox: QCheckBox | None = None
        self.private_deps_hint_label: QLabel | None = None
        if self._tier == "xhigh":
            offline_row = QHBoxLayout()
            offline_row.setSpacing(8)
            self.offline_dir_edit = QLineEdit(self)
            self.offline_dir_edit.setPlaceholderText(
                "本地离线目录（可选，留空则在线下载）"
            )
            self.offline_dir_edit.setText(self._indextts25_offline_dir)
            offline_row.addWidget(self.offline_dir_edit, 1)
            self.offline_browse_btn = PushButton("选择离线目录", self)
            self.offline_browse_btn.clicked.connect(self._on_browse_offline_dir)
            offline_row.addWidget(self.offline_browse_btn)
            root.addLayout(offline_row)

            self.license_notice_label = QLabel(INDEXTTS25_LICENSE_NOTICE_ZH, self)
            self.license_notice_label.setWordWrap(True)
            self.license_notice_label.setStyleSheet(
                "color: #92400e; background: #fffbeb; border: 1px solid #f59e0b; "
                "border-radius: 6px; padding: 8px; font-size: 12px;"
            )
            root.addWidget(self.license_notice_label)

            self.license_ack_checkbox = QCheckBox(
                "我已阅读并知晓上述《bilibili 模型使用许可协议》、使用说明与失败保留原有安装的说明",
                self,
            )
            self.license_ack_checkbox.setChecked(self._license_acknowledged)
            self.license_ack_checkbox.stateChanged.connect(self._sync_xhigh_start_gate)
            root.addWidget(self.license_ack_checkbox)

            self.private_deps_hint_label = QLabel("", self)
            self.private_deps_hint_label.setWordWrap(True)
            self.private_deps_hint_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.private_deps_hint_label.setVisible(False)
            root.addWidget(self.private_deps_hint_label)
            self._refresh_xhigh_private_deps_hint()

        self.source_hint_label = QLabel("", self)
        self.source_hint_label.setWordWrap(True)
        self.source_hint_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.source_hint_label)

        self.tier_dep_hint_label = QLabel("", self)
        self.tier_dep_hint_label.setWordWrap(True)
        self.tier_dep_hint_label.setStyleSheet(
            "color: #1e40af; background: #eff6ff; border: 1px solid #bfdbfe; "
            "border-radius: 6px; padding: 6px 8px; font-size: 12px;"
        )
        if self._tier == "high":
            self.tier_dep_hint_label.setText(
                "依赖区分：本步骤仅安装高档语音组件（约 0.9 GB，支持断点续传，仅支持中/英文）；"
                "中/英文定稿 24 kHz 参考音与单条 WAV 可直接使用。多轨/内置音色捏声需另装标准档 GPT-SoVITS。"
            )
            self.tier_dep_hint_label.setVisible(True)
        elif self._tier == "xhigh":
            self.tier_dep_hint_label.setText(
                "依赖区分：本步骤仅安装超高档语音组件（约 3.5 GB，支持断点续传）；"
                "定稿/单条参考音可直接使用。多轨/内置音色捏声需另装标准档 GPT-SoVITS。"
            )
            self.tier_dep_hint_label.setVisible(True)
        else:
            self.tier_dep_hint_label.setVisible(False)
        root.addWidget(self.tier_dep_hint_label)

        self.resume_hint_label = QLabel("", self)
        self.resume_hint_label.setWordWrap(True)
        self.resume_hint_label.setStyleSheet(
            "color: #065f46; background: #ecfdf5; border: 1px solid #a7f3d0; "
            "border-radius: 6px; padding: 6px 8px; font-size: 12px;"
        )
        self.resume_hint_label.setVisible(False)
        root.addWidget(self.resume_hint_label)

        self.source_selected_label = QLabel("", self)
        self.source_selected_label.setWordWrap(True)
        root.addWidget(self.source_selected_label)
        self.source_actual_label = QLabel("实际来源：等待下载器报告…", self)
        self.source_actual_label.setWordWrap(True)
        root.addWidget(self.source_actual_label)

        self.status_label = QLabel("请选择下载来源，然后点击「开始下载」。", self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.status_label)

        self.probe_detail_label = QLabel("", self)
        self.probe_detail_label.setWordWrap(True)
        self.probe_detail_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.probe_detail_label.setVisible(False)
        root.addWidget(self.probe_detail_label)

        self.package_label = QLabel("整包进度：等待开始", self)
        self.package_label.setWordWrap(True)
        root.addWidget(self.package_label)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        root.addWidget(self.progress_bar)

        self.file_label = QLabel("", self)
        self.file_label.setWordWrap(True)
        self.file_label.setVisible(False)
        root.addWidget(self.file_label)
        self.file_progress_bar = QProgressBar(self)
        self.file_progress_bar.setRange(0, 100)
        self.file_progress_bar.setValue(0)
        self.file_progress_bar.setTextVisible(True)
        self.file_progress_bar.setVisible(False)
        root.addWidget(self.file_progress_bar)

        detail_row = QHBoxLayout()
        self.speed_label = QLabel("下载速度：暂不可用", self)
        self.speed_label.setStyleSheet(MUTED_TEXT_STYLE)
        detail_row.addWidget(self.speed_label, 1)
        self.elapsed_label = QLabel("已用时间：0.0 秒", self)
        self.elapsed_label.setStyleSheet(MUTED_TEXT_STYLE)
        detail_row.addWidget(self.elapsed_label)
        root.addLayout(detail_row)

        btn_row = QHBoxLayout()
        self.open_log_btn = PushButton("打开日志文件夹", self)
        self.open_log_btn.setToolTip("打开安装日志所在的文件夹，方便发给开发者排查")
        self.open_log_btn.clicked.connect(self._on_open_log_clicked)
        self.open_log_btn.setVisible(False)
        btn_row.addWidget(self.open_log_btn)
        btn_row.addStretch(1)
        self.start_btn = PushButton("开始下载", self)
        self.start_btn.clicked.connect(self._on_start_clicked)
        btn_row.addWidget(self.start_btn)
        self.retry_btn = PushButton("重试", self)
        self.retry_btn.clicked.connect(self.retry_install)
        self.retry_btn.setVisible(False)
        btn_row.addWidget(self.retry_btn)
        self.cancel_btn = PushButton("取消", self)
        self.cancel_btn.clicked.connect(self._on_action_btn_clicked)
        btn_row.addWidget(self.cancel_btn)
        root.addLayout(btn_row)

        self._load_source_controls()

    def _load_source_controls(self) -> None:
        selection = self._selection
        mode_index = self.source_combo.findData(selection.mode)
        if mode_index < 0:
            mode_index = 0
        self.source_combo.setCurrentIndex(mode_index)
        custom_kind = selection.custom_kind
        custom_url = selection.custom_url
        existing = existing_custom_sources()
        if not custom_kind and existing:
            custom_kind = existing[0].kind
        if not custom_url and existing:
            custom_url = existing[0].url
        kind_index = self.custom_kind_combo.findData(custom_kind or "pypi")
        if kind_index >= 0:
            self.custom_kind_combo.setCurrentIndex(kind_index)
        self.custom_url_edit.setText(custom_url)
        if existing:
            summary = "；".join(f"{item.env_var}={item.display}" for item in existing)
            self.source_hint_label.setText(
                f"检测到现有自定义源设置：{summary}。选择「自定义源」可直接沿用。"
            )
        else:
            self.source_hint_label.setText(
                "沿用当前镜像设置；也可选择「自定义源」填写 https:// 地址。"
            )
        self.source_combo.currentIndexChanged.connect(self._sync_source_controls)
        self.custom_kind_combo.currentIndexChanged.connect(self._on_source_edited)
        self.custom_url_edit.textEdited.connect(self._on_source_edited)
        self._sync_source_controls()

    def _sync_source_controls(self, *_args: Any) -> None:
        is_custom = self.source_combo.currentData() == "custom"
        self.custom_kind_combo.setVisible(is_custom)
        self.custom_url_edit.setVisible(is_custom)
        self._on_source_edited()

    def _on_source_edited(self, *_args: Any) -> None:
        if self._started and not self._finished:
            return
        try:
            selection = self.current_source_selection()
            text = selection.selected_display()
        except ValueError as exc:
            text = f"自定义源无效：{exc}"
        self.source_selected_label.setText(f"选用来源：{text}")

    def current_source_selection(self) -> DownloadSourceSelection:
        mode = str(self.source_combo.currentData() or "auto")
        kind = str(self.custom_kind_combo.currentData() or "pypi") if mode == "custom" else ""
        url = self.custom_url_edit.text().strip() if mode == "custom" else ""
        if mode == "custom" and not url:
            existing = existing_custom_sources()
            if existing:
                match = next((item for item in existing if item.kind == kind), existing[0])
                kind = match.kind
                url = match.url
        if mode == "custom" and url:
            url = validate_custom_source_url(kind, url)
        if mode == "custom" and not url:
            raise ValueError("请填写自定义源地址（https://），或先配置自定义源环境变量。")
        return DownloadSourceSelection(mode=mode, custom_kind=kind, custom_url=url).normalized()

    def _on_browse_offline_dir(self) -> None:
        if self.offline_dir_edit is None:
            return
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 IndexTTS 2.5 本地离线目录",
            self.offline_dir_edit.text().strip() or self._runtime_dir,
        )
        if chosen:
            self.offline_dir_edit.setText(chosen)
            self._indextts25_offline_dir = chosen

    def _refresh_xhigh_private_deps_hint(self) -> None:
        if self._tier != "xhigh" or self.private_deps_hint_label is None:
            return
        backend = (
            str(getattr(self._audio_config, "tts_indextts25_backend", "cpu") or "cpu")
            .strip()
            .lower()
            or "cpu"
        )
        try:
            diag = diagnose_indextts25_private_deps(self._runtime_dir, backend=backend)
        except Exception:
            return
        actions = [str(a).strip() for a in (diag.get("actions") or ()) if str(a).strip()]
        if actions:
            self.private_deps_hint_label.setText("如果仍无法使用，可参考：" + "；".join(actions[:2]))
            self.private_deps_hint_label.setVisible(True)
        else:
            self.private_deps_hint_label.setVisible(False)

    def _sync_xhigh_start_gate(self, *_args: Any) -> None:
        if self._tier != "xhigh" or self.license_ack_checkbox is None:
            return
        acked = bool(self.license_ack_checkbox.isChecked())
        self._license_acknowledged = acked
        if not self._started:
            self.start_btn.setEnabled(acked)
        if self._finished and not self.install_ok:
            self.retry_btn.setEnabled(acked)

    def _set_source_controls_enabled(self, enabled: bool) -> None:
        self.source_title_label.setEnabled(enabled)
        self.source_combo.setEnabled(enabled)
        self.custom_kind_combo.setEnabled(enabled)
        self.custom_url_edit.setEnabled(enabled)
        if self.offline_dir_edit is not None:
            self.offline_dir_edit.setEnabled(enabled)
        if self.offline_browse_btn is not None:
            self.offline_browse_btn.setEnabled(enabled)
        if self.license_ack_checkbox is not None:
            self.license_ack_checkbox.setEnabled(enabled)

    def _on_start_clicked(self) -> None:
        self.start_install()

    def _set_progress_value(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self._last_progress_value = clamped
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(clamped)
        self.progress_bar.setTextVisible(True)

    def _set_file_progress_value(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self._last_file_progress_value = clamped
        self.file_progress_bar.setRange(0, 100)
        self.file_progress_bar.setValue(clamped)
        self.file_progress_bar.setTextVisible(True)

    def _freeze_progress_bars(self) -> None:
        if self.progress_bar.minimum() == 0 and self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(self._last_progress_value)
            self.progress_bar.setTextVisible(True)
        if self.file_progress_bar.minimum() == 0 and self.file_progress_bar.maximum() == 0:
            self.file_progress_bar.setRange(0, 100)
            self.file_progress_bar.setValue(self._last_file_progress_value)
            self.file_progress_bar.setTextVisible(True)

    def retry_install(self) -> None:
        """Restart a failed install in place (keeps the dialog and the last progress)."""
        if not self._finished or self.install_ok:
            return
        if _other_install_in_progress(self):
            self.status_label.setText("已有语音组件安装任务正在进行，请先等待完成或取消当前任务。")
            return
        self._started = False
        self._finished = False
        self._retrying = True
        self._cancel_event = threading.Event()
        self.install_ok = False
        self.install_message = ""
        self._log_path = None
        self.retry_btn.setVisible(False)
        self.start_btn.setVisible(False)
        self.open_log_btn.setVisible(False)
        self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.status_label.setToolTip("")
        self.status_label.setText("正在重新尝试安装，请稍候…")
        self.cancel_btn.setText("取消下载")
        self.cancel_btn.setEnabled(True)
        self.start_install()

    def _log_dir(self) -> Path | None:
        if self._log_path is not None:
            parent = self._log_path.parent
            if parent.is_dir():
                return parent
        rt = str(self._runtime_dir or "").strip()
        if not rt:
            return None
        path = Path(rt)
        return path if path.is_dir() else None

    def _on_open_log_clicked(self) -> None:
        log_dir = self._log_dir()
        if log_dir is None:
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir)))

    def start_install(self) -> None:
        if self._started:
            return
        was_retry = self._retrying
        self._retrying = False
        if self._tier == "xhigh" and self.license_ack_checkbox is not None:
            if not self.license_ack_checkbox.isChecked():
                self.status_label.setStyleSheet("color: #b45309; font-size: 12px;")
                self.status_label.setText(
                    "请先勾选确认知晓《bilibili 模型使用许可协议》与使用说明后再开始下载或导入。"
                )
                self._started = False
                self._finished = was_retry
                return
            self._license_acknowledged = True
        if self.offline_dir_edit is not None:
            self._indextts25_offline_dir = self.offline_dir_edit.text().strip()
        if _other_install_in_progress(self):
            self.status_label.setStyleSheet("color: #b45309; font-size: 12px;")
            self.status_label.setText(
                "已有语音组件安装任务正在进行，请先等待完成或取消当前任务。"
            )
            self._started = False
            self._finished = was_retry
            self.start_btn.setVisible(not was_retry)
            self.retry_btn.setVisible(was_retry)
            self._set_source_controls_enabled(True)
            return
        try:
            selection = self.current_source_selection()
        except ValueError as exc:
            self.status_label.setStyleSheet("color: #b45309; font-size: 12px;")
            self.status_label.setText(f"下载来源无效：{exc}")
            self._started = False
            self._finished = was_retry
            self.start_btn.setVisible(not was_retry)
            self.retry_btn.setVisible(was_retry)
            self.cancel_btn.setText("关闭" if was_retry else "取消")
            self._set_source_controls_enabled(True)
            return
        self._selection = selection
        save_source_selection(self._data_root, selection)
        self._started = True
        self._finished = False
        self._closed = False
        self._cancel_requested = False
        self._last_progress_value = 0
        self._last_file_progress_value = 0
        self._started_at = _monotonic()
        self._elapsed_sec = 0.0
        self._snapshot = InstallProgressSnapshot(
            stage="正在准备安装环境，请稍候…",
            selected_source=selection.selected_display(),
            busy=True,
        )
        self._set_source_controls_enabled(False)
        self.start_btn.setVisible(False)
        self.retry_btn.setVisible(False)
        self.open_log_btn.setVisible(False)
        self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.status_label.setToolTip("")
        self.status_label.setText("正在准备安装环境，请稍候…")
        self.probe_detail_label.setText("")
        self.probe_detail_label.setVisible(False)
        self.source_selected_label.setText(f"选用来源：{selection.selected_display()}")
        self.source_actual_label.setText("实际来源：等待下载器报告…")
        self.package_label.setText("整包进度：正在准备…")
        self._set_progress_value(0)
        self._set_file_progress_value(0)
        self.file_label.setVisible(False)
        self.file_progress_bar.setVisible(False)
        self.speed_label.setText("下载速度：暂不可用")
        self.elapsed_label.setText("已用时间：0.0 秒")
        self.cancel_btn.setText("取消下载")
        self.cancel_btn.setEnabled(True)
        self._elapsed_timer.start()
        worker_kwargs = {
            "runtime_dir": self._runtime_dir,
            "python_exe": self._python_exe,
            "cancel_event": self._cancel_event,
            "tier": self._tier,
            "indextts25_offline_dir": self._indextts25_offline_dir,
            "license_acknowledged": self._license_acknowledged,
            "data_root": str(self._data_root),
            "mirror_mode": selection.script_mirror_mode,
            "source_selection": selection,
            "custom_source_kind": selection.custom_kind if selection.mode == "custom" else "",
            "custom_source_url": selection.custom_url if selection.mode == "custom" else "",
            "audio_config": self._audio_config,
        }
        if self._worker_factory is not None:
            worker = self._call_worker_factory(self._worker_factory, worker_kwargs)
        else:
            worker = VoiceEngineInstallWorker(
                **worker_kwargs,
                parent=None,
            )
        if isinstance(worker, VoiceEngineInstallWorker):
            _ACTIVE_VOICE_INSTALL_WORKERS.add(worker)
            worker.finished.connect(lambda w=worker: _ACTIVE_VOICE_INSTALL_WORKERS.discard(w))
            worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_progress)
        detail_signal = getattr(worker, "progress_detail", None)
        if detail_signal is not None:
            detail_signal.connect(self._on_progress_detail)
        worker.completed.connect(self._on_completed)
        self._worker = worker
        worker.start()

    @staticmethod
    def _call_worker_factory(factory: Callable[..., Any], worker_kwargs: dict[str, Any]) -> Any:
        try:
            signature = inspect.signature(factory)
        except (TypeError, ValueError):
            return factory(**worker_kwargs)
        accepts_var_kw = any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values()
        )
        if accepts_var_kw:
            return factory(**worker_kwargs)
        filtered = {
            key: value
            for key, value in worker_kwargs.items()
            if key in signature.parameters
        }
        return factory(**filtered)

    def _refresh_resumable_hint(self) -> None:
        if self._started or self._finished:
            return
        info: dict[str, Any] = {"partial_bytes": 0, "partial_files": [], "completed_files": []}
        try:
            if self._tier == "high":
                from openvts_live.storage.cosyvoice3_assets import cosyvoice3_resumable_cache_info

                info = cosyvoice3_resumable_cache_info(self._runtime_dir)
            elif self._tier == "xhigh":
                from openvts_live.storage.indextts25_assets import indextts25_resumable_cache_info

                info = indextts25_resumable_cache_info(self._runtime_dir)
        except Exception:
            info = {"partial_bytes": 0, "partial_files": [], "completed_files": []}
        partial_bytes = int(info.get("partial_bytes") or 0)
        completed_files = list(info.get("completed_files") or ())
        if partial_bytes > 0 or completed_files:
            parts: list[str] = []
            if completed_files:
                parts.append(f"已完成校验 {len(completed_files)} 个文件")
            if partial_bytes > 0:
                parts.append(f"已保留断点进度 {format_bytes_amount(partial_bytes)}")
            self.resume_hint_label.setText(
                f"检测到未完成下载（{'，'.join(parts)}），点击「继续下载」即可断点续传（切换同版本镜像同样有效）。"
            )
            self.resume_hint_label.setVisible(True)
            self.start_btn.setText("继续下载")
            self.status_label.setText("可直接点击「继续下载」恢复上次进度，也可先切换镜像来源。")
        else:
            self.resume_hint_label.setVisible(False)
            self.start_btn.setText("开始下载")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # Download starts only after the user picks a source and clicks Start.
        self._sync_source_controls()
        self._refresh_resumable_hint()
        self._sync_xhigh_start_gate()

    def _on_action_btn_clicked(self) -> None:
        if not self._started and not self._finished:
            self.reject()
            return
        if self._finished:
            self.reject()
            return
        self._cancel_requested = True
        self._freeze_progress_bars()
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("正在取消下载…")
        if self._worker is not None and hasattr(self._worker, "request_cancel"):
            self._worker.request_cancel()

    def _on_progress(self, pct: int, message: str) -> None:
        if self._finished or self._cancel_requested:
            return
        if pct >= 0:
            self._set_progress_value(pct)
        if message:
            self.status_label.setText(friendly_install_stage_text(message))
            parsed_legacy = re.match(
                r"^正在下载 (?P<file>.+?)：(?P<received>\d+(?:\.\d+)?)"
                r"(?: / (?P<total>\d+(?:\.\d+)?))?\s*MB（(?P<speed>[^）]+)）$",
                message.strip(),
            )
            if parsed_legacy is not None:
                self._apply_legacy_download_message(parsed_legacy)

    def _apply_legacy_download_message(self, match: re.Match[str]) -> None:
        file_name = match.group("file")
        received = float(match.group("received")) * 1024 * 1024
        total_raw = match.group("total")
        total = float(total_raw) * 1024 * 1024 if total_raw else None
        speed_text = match.group("speed").strip()
        speed_bps: int | None = None
        speed_match = re.search(r"(\d+(?:\.\d+)?)\s*([KMG]?B)/s", speed_text)
        if speed_match:
            scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[
                speed_match.group(2)
            ]
            speed_bps = max(1, int(float(speed_match.group(1)) * scale))
        snapshot = InstallProgressSnapshot(
            stage=f"正在下载 {file_name}",
            package_downloaded_bytes=int(received) if total is None else None,
            package_total_bytes=None,
            current_file=file_name,
            file_downloaded_bytes=int(received),
            file_total_bytes=int(total) if total is not None else None,
            file_percent=(
                min(100, int(round(received * 100 / total))) if total else None
            ),
            speed_bps=speed_bps,
            selected_source=self._selection.selected_display(),
            actual_source=self._snapshot.actual_source,
            busy=True,
        )
        self._apply_snapshot(snapshot, update_progress_bar=False)

    def _on_progress_detail(self, snapshot: object) -> None:
        if self._finished or self._cancel_requested:
            return
        if isinstance(snapshot, InstallProgressSnapshot):
            self._apply_snapshot(snapshot)
            return
        if isinstance(snapshot, dict):
            with contextlib.suppress(TypeError):
                self._apply_snapshot(InstallProgressSnapshot(**snapshot))

    def _apply_snapshot(
        self, snapshot: InstallProgressSnapshot, *, update_progress_bar: bool = True
    ) -> None:
        self._snapshot = snapshot
        if snapshot.selected_source:
            self.source_selected_label.setText(f"选用来源：{snapshot.selected_source}")
        if snapshot.actual_source:
            self.source_actual_label.setText(
                f"实际来源：{redact_source_url(snapshot.actual_source)}"
            )
        raw_stage_key = str(snapshot.stage or "").strip().lower()
        probe_stage_event = raw_stage_key == STAGE_PROBING or raw_stage_key.startswith(
            "probing_sources"
        )
        friendly_stage = friendly_install_stage_text(snapshot.stage) if snapshot.stage else ""
        detail_text = _redact_install_error_text(str(snapshot.probing_detail or "").strip())
        stage_is_probe_detail = friendly_stage.startswith("正在测速（")
        if stage_is_probe_detail and not detail_text:
            detail_text = friendly_stage
        if not detail_text and any(
            marker in friendly_stage
            for marker in ("正在测速", "已选最快源：", "测速未获响应")
        ):
            detail_text = friendly_stage
        is_probe_summary = (
            detail_text.startswith("已选最快源：")
            or detail_text.startswith("测速未获响应")
            or friendly_stage.startswith("已选最快源：")
            or friendly_stage.startswith("测速未获响应")
        )
        probe_signal_stage = (
            probe_stage_event
            or "正在测速" in friendly_stage
            or friendly_stage.startswith("已选最快源：")
            or friendly_stage.startswith("测速未获响应")
        )
        normal_stage = any(
            marker in friendly_stage
            for marker in ("正在下载", "正在安装", "正在校验", "正在解压", "正在启用", "正在检查")
        )
        is_probing = probe_signal_stage or (bool(detail_text) and not normal_stage)
        if is_probing:
            if stage_is_probe_detail:
                status_display = PROBING_STAGE_TITLE_ZH
            elif is_probe_summary and detail_text and (
                probe_stage_event or not friendly_stage or "正在测速" in friendly_stage
            ):
                status_display = detail_text
            elif probe_stage_event:
                status_display = PROBING_STAGE_TITLE_ZH
            else:
                status_display = friendly_stage or PROBING_STAGE_TITLE_ZH
            if status_display:
                self.status_label.setText(status_display)
            self.probe_detail_label.setText(
                detail_text or friendly_stage or PROBING_STAGE_TITLE_ZH
            )
            self.probe_detail_label.setVisible(True)
        elif friendly_stage:
            self.status_label.setText(friendly_stage)
            current_probe_text = self.probe_detail_label.text()
            if current_probe_text.startswith("正在测速") or current_probe_text == (
                PROBING_STAGE_TITLE_ZH
            ):
                self.probe_detail_label.setVisible(False)
        package_done = snapshot.package_downloaded_bytes
        package_total = snapshot.package_total_bytes
        if not update_progress_bar:
            package_text = ""
        elif is_probing:
            if is_probe_summary:
                self._set_progress_value(0)
                package_text = detail_text or friendly_stage or PROBING_STAGE_TITLE_ZH
            elif (
                snapshot.probing_total is not None
                and int(snapshot.probing_total) > 0
                and snapshot.probing_done is not None
            ):
                total_probe = int(snapshot.probing_total)
                done_probe = max(0, min(total_probe, int(snapshot.probing_done)))
                self.progress_bar.setRange(0, total_probe)
                self.progress_bar.setValue(done_probe)
                self.progress_bar.setTextVisible(True)
                package_text = (
                    detail_text
                    or f"{PROBING_STAGE_TITLE_ZH}（{done_probe}/{total_probe}）"
                )
            else:
                self.progress_bar.setRange(0, 0)
                package_text = detail_text or friendly_stage or PROBING_STAGE_TITLE_ZH
        elif package_total is not None and package_total > 0 and package_done is not None:
            pct = max(0, min(100, int(round(package_done * 100 / package_total))))
            self._set_progress_value(pct)
            package_text = (
                f"整包进度：{format_bytes_amount(package_done)} / "
                f"{format_bytes_amount(package_total)}（{pct}%）"
            )
        elif snapshot.stage_percent is not None:
            pct = max(0, min(100, int(snapshot.stage_percent)))
            self._set_progress_value(pct)
            downloaded = (
                f"，已下载 {format_bytes_amount(package_done)}"
                if package_done is not None
                else ""
            )
            package_text = (
                f"整包进度：{snapshot.stage or '当前阶段'} {pct}%"
                f"（总大小未知{downloaded}）"
            )
        elif package_done is not None:
            self.progress_bar.setRange(0, 0)
            package_text = (
                f"整包已下载：{format_bytes_amount(package_done)} · 总大小未知"
            )
        elif not self._finished:
            self.progress_bar.setRange(0, 0)
            package_text = "整包进度：总大小未知（显示阶段与已用时间）"
        else:
            package_text = ""
        if package_text:
            self.package_label.setText(package_text)

        if snapshot.current_file:
            self.file_label.setVisible(True)
            self.file_progress_bar.setVisible(True)
            file_received = snapshot.file_downloaded_bytes or 0
            file_total = snapshot.file_total_bytes
            if file_total is not None and file_total > 0:
                file_pct = (
                    snapshot.file_percent
                    if snapshot.file_percent is not None
                    else int(round(file_received * 100 / file_total))
                )
                file_pct = max(0, min(100, file_pct))
                self._set_file_progress_value(file_pct)
                self.file_label.setText(
                    f"当前文件：{snapshot.current_file} · "
                    f"{format_bytes_amount(file_received)} / "
                    f"{format_bytes_amount(file_total)}（{file_pct}%）"
                )
            else:
                self.file_progress_bar.setRange(0, 0)
                self.file_label.setText(
                    f"当前文件：{snapshot.current_file} · "
                    f"已下载 {format_bytes_amount(file_received)} · 总大小未知"
                )
        else:
            self.file_label.setVisible(False)
            self.file_progress_bar.setVisible(False)
        speed_text = format_speed_amount(snapshot.speed_bps)
        self.speed_label.setText(
            f"下载速度：{speed_text}" if speed_text else "下载速度：暂不可用"
        )

    def _on_elapsed_tick(self) -> None:
        if self._started_at is None:
            return
        if self._started and not self._finished:
            self._elapsed_sec = max(0.0, _monotonic() - self._started_at)
            self.elapsed_label.setText(f"已用时间：{self._elapsed_sec:.1f} 秒")

    def _on_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        self._worker = None
        self._finished = True
        self._elapsed_timer.stop()
        if self._started_at is not None:
            self._elapsed_sec = max(0.0, _monotonic() - self._started_at)
            self.elapsed_label.setText(f"已用时间：{self._elapsed_sec:.1f} 秒")

        from openvts_live.tts.gpu_runtime import invalidate_gpu_runtime_cache

        invalidate_gpu_runtime_cache()
        cancelled = self._cancel_event.is_set() or bool(data.get("cancelled"))
        ok = bool(data.get("success")) and not cancelled
        msg = str(data.get("message_zh") or ("安装完成" if ok else "安装失败，请检查网络后重试。"))
        self.install_ok = ok
        self.install_message = msg

        if ok:
            self._set_progress_value(100)
            if self.file_progress_bar.isVisibleTo(self):
                self._set_file_progress_value(100)
            self.package_label.setText("整包进度：下载与安装完成（100%）")
            self.status_label.setText(msg)
            self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
            self.start_btn.setVisible(False)
            self.retry_btn.setVisible(False)
            self.accept()
            return

        if cancelled:
            self._freeze_progress_bars()
            has_resume = False
            try:
                if self._tier == "high":
                    from openvts_live.storage.cosyvoice3_assets import (
                        cosyvoice3_resumable_cache_info,
                    )

                    ri = cosyvoice3_resumable_cache_info(self._runtime_dir)
                    has_resume = bool(ri.get("partial_bytes") or ri.get("completed_files"))
                elif self._tier == "xhigh":
                    from openvts_live.storage.indextts25_assets import (
                        indextts25_resumable_cache_info,
                    )

                    ri = indextts25_resumable_cache_info(self._runtime_dir)
                    has_resume = bool(ri.get("partial_bytes") or ri.get("completed_files"))
            except Exception:
                has_resume = False
            self.status_label.setStyleSheet("color: #b45309; font-size: 12px;")
            self.status_label.setText(
                "下载已取消，已保留续传进度；可更换来源后点击「继续下载」，原有安装未改动。"
                if has_resume
                else "下载已取消，可更换来源后重试。"
            )
            self.install_message = msg or "下载已取消"
            self._set_source_controls_enabled(True)
            self.start_btn.setVisible(False)
            self.retry_btn.setVisible(True)
            self.retry_btn.setText("继续下载" if has_resume else "重新下载")
            self.retry_btn.setEnabled(True)
            self.cancel_btn.setText("关闭")
            self.cancel_btn.setEnabled(True)
            self.retry_btn.setToolTip("可选择其他来源后继续或重新下载")
            self._retrying = False
            return

        # Keep the last reached percentage so the user sees how far it got.
        self._freeze_progress_bars()
        self.status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")
        self.status_label.setText(msg)
        if not any(k in msg for k in ("重试", "切换", "检查")):
            self.resume_hint_label.setStyleSheet(
                "color: #92400e; background: #fffbeb; border: 1px solid #fcd34d; "
                "border-radius: 6px; padding: 6px 8px; font-size: 12px;"
            )
            self.resume_hint_label.setText(
                "恢复建议：可切换下载来源、检查磁盘空间后点击「重试」继续（支持断点续传，原有安装未改动）。"
            )
            self.resume_hint_label.setVisible(True)
        raw_err = str(data.get("raw_error") or "")
        if raw_err:
            self.status_label.setToolTip(raw_err)
        if "log_path" in data:
            reported_log = str(data.get("log_path") or "").strip()
            if reported_log:
                candidate = Path(reported_log)
                if candidate.is_file():
                    self._log_path = candidate
        elif self._log_path is None:
            resolved = _resolve_install_log_path(self._runtime_dir, tier=self._tier)
            if resolved is not None:
                self._log_path = resolved
        self._set_source_controls_enabled(True)
        self.start_btn.setVisible(False)
        self.retry_btn.setVisible(True)
        self.retry_btn.setText("重试")
        self.retry_btn.setEnabled(True)
        self.open_log_btn.setVisible(self._log_dir() is not None)
        if self._log_path is not None:
            self.open_log_btn.setToolTip(f"打开日志所在文件夹：{self._log_path.parent}")
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)
        self._retrying = False

    def _stop_worker(self) -> None:
        self._elapsed_timer.stop()
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.progress.disconnect(self._on_progress)
        detail_signal = getattr(worker, "progress_detail", None)
        if detail_signal is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                detail_signal.disconnect(self._on_progress_detail)
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_completed)
        if hasattr(worker, "request_cancel"):
            worker.request_cancel()
        with contextlib.suppress(RuntimeError, AttributeError):
            if hasattr(worker, "isRunning") and worker.isRunning():
                worker.setParent(None)
                if isinstance(worker, VoiceEngineInstallWorker):
                    _ACTIVE_VOICE_INSTALL_WORKERS.add(worker)

    def reject(self) -> None:
        self._closed = True
        self._stop_worker()
        _ACTIVE_INSTALL_DIALOGS.discard(self)
        super().reject()

    def done(self, result: int) -> None:
        self._elapsed_timer.stop()
        _ACTIVE_INSTALL_DIALOGS.discard(self)
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        self._stop_worker()
        _ACTIVE_INSTALL_DIALOGS.discard(self)
        super().closeEvent(event)

    def run_install(self) -> tuple[bool, str]:
        self.exec()
        return self.install_ok, self.install_message


def _resolve_prompt_data_dir(
    parent: QWidget | None,
    *,
    data_dir: str | Path | None = None,
) -> Path | None:
    if data_dir is not None and str(data_dir).strip():
        return Path(data_dir).expanduser()
    if parent is not None:
        repo = getattr(parent, "repo", None) or getattr(parent, "_repo", None)
        if repo is not None:
            base = getattr(repo, "base_dir", None) or getattr(repo, "data_dir", None)
            if base:
                return Path(base).expanduser()
    env_root = os.environ.get("OPENVTS_APP_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser() / "data"
    return None


def prompt_and_install_voice_engine(
    parent: QWidget | None,
    *,
    tier: str,
    runtime_dir: str,
    reason: str = "",
    python_exe: str | None = None,
    indextts25_offline_dir: str = "",
    audio_config: Any | None = None,
    data_dir: str | Path | None = None,
) -> tuple[bool, str]:
    """Ask confirmation and run the modal installer with live progress bar."""
    if _other_install_in_progress(None):
        return False, "已有语音组件安装任务正在进行，请先等待完成或取消当前任务。"
    resolved_data_dir = _resolve_prompt_data_dir(parent, data_dir=data_dir)
    if resolved_data_dir is not None:
        try:
            from openvts_live.storage.voice_env_guard import resolve_runtime_probe_gate

            gate = resolve_runtime_probe_gate(
                resolved_data_dir,
                audio_config=audio_config,
                runtime_dir=runtime_dir,
            )
        except Exception:
            gate = {"blocked": False}
        if gate.get("blocked"):
            return False, voice_gate_user_hint(gate)
    status = None
    if normalize_tts_tier(tier) == "xhigh":
        backend = (
            str(getattr(audio_config, "tts_indextts25_backend", "cpu") or "cpu")
            .strip()
            .lower()
            or "cpu"
        )
        status = indextts25_runtime_status(runtime_dir, backend=backend)
    title, body = build_voice_install_confirm_copy(
        tier, reason=reason, indextts25_status=status
    )
    if normalize_tts_tier(tier) != "xhigh":
        body = f"{body}\n\n下一步可选择下载来源后再开始下载，下载中可取消并换源重试。"
    confirmed = ask_confirm(
        parent,
        title,
        body,
        confirm_text="已知晓许可并继续" if normalize_tts_tier(tier) == "xhigh" else "立即安装",
        cancel_text="取消",
    )
    if not confirmed:
        return False, ""
    dlg_kwargs: dict[str, Any] = {
        "tier": tier,
        "runtime_dir": runtime_dir,
        "python_exe": python_exe,
        "indextts25_offline_dir": indextts25_offline_dir,
        "license_acknowledged": normalize_tts_tier(tier) == "xhigh",
        "audio_config": audio_config,
    }
    if resolved_data_dir is not None:
        dlg_kwargs["data_root"] = resolved_data_dir
    dialog = VoiceInstallProgressDialog(parent, **dlg_kwargs)
    try:
        return dialog.run_install()
    finally:
        dialog.deleteLater()


__all__ = [
    "DownloadSourceSelection",
    "InstallProgressSnapshot",
    "TIER_FRIENDLY_ZH",
    "VOICE_TIER_NAMES_ZH",
    "VoiceEngineInstallWorker",
    "VoiceInstallProgressDialog",
    "_ACTIVE_VOICE_INSTALL_WORKERS",
    "_format_voicelab_install_error",
    "_is_voicelab_noise_line",
    "build_voice_install_confirm_copy",
    "format_download_progress_line",
    "friendly_install_stage_text",
    "parse_download_progress_line",
    "prompt_and_install_voice_engine",
    "tier_friendly_tooltip",
]
