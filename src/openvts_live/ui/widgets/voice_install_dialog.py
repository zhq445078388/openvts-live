"""Unified four-tier voice engine installer worker, confirm copy, and modal progress dialog."""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import PushButton

from openvts_live.storage import qwen_models
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.storage.runtime_paths import (
    resolve_bootstrap_qwen_tts_script,
    resolve_bootstrap_voicelab_script,
    resolve_console_python_exe,
)
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.ui.theme import MUTED_TEXT_STYLE
from openvts_live.ui.wheel_guard import install_global_wheel_guard
from openvts_live.ui.widgets.confirm import ask_confirm

# Shared active worker pool so shutdown draining catches both SettingsDialog and modal installs.
_ACTIVE_VOICE_INSTALL_WORKERS: set[VoiceEngineInstallWorker] = set()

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
    "high": "高档 · 声音更有感情（需要独立显卡 · CosyVoice2）",
    "xhigh": "超高档 · 最自然，可模仿声音（需要 12 GB 显存显卡）",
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
        "即将下载并安装低档语音引擎（纯 CPU，含多语种词典与声音权重，首次需联网下载）。\n\n"
        "许可声明：OpenVoice V2 预训练权重仅限个人非商用。"
    ),
    "medium": (
        "即将下载并安装中档显卡加速语音引擎（支持 NVIDIA / AMD 显卡加速，"
        "含多语种词典与声音权重，首次需联网下载）。\n\n"
        "许可声明：OpenVoice V2 预训练权重仅限个人非商用。"
    ),
    "high": (
        "即将下载并安装高档原生情感语音引擎（含 CosyVoice2-0.5B 与基础语音组件，"
        "支持原生情绪与强度控制，首次需联网下载约 3–5 GB，请保持联网）。\n\n"
        "许可声明：内置 OpenVoice V2 预训练权重仅限个人非商用。"
    ),
    "xhigh": (
        "即将下载并安装超高档语音引擎（Qwen3-TTS 1.7B，支持中/英/日三语细腻情感演绎"
        "与参考音色克隆）。两套模型合计约 9.07 GB，另需安装运行组件。已就绪的模型会复用。"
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
    if _is_voicelab_noise_line(chosen):
        chosen = ""
        for raw in reversed(lines):
            cand = _clean(raw)
            if _is_voicelab_noise_line(cand):
                continue
            if cand.startswith(("[PROGRESS]", "[STAGE]", "[READY]", "[DL]")):
                continue
            if _VOICELAB_ERROR_LINE_RE.match(cand):
                chosen = cand
                break
        if not chosen:
            for raw in reversed(lines):
                cand = _clean(raw)
                if _is_voicelab_noise_line(cand):
                    continue
                if cand.startswith(("[PROGRESS]", "[STAGE]", "[READY]", "[DL]")):
                    continue
                chosen = cand
                break
    if not chosen:
        chosen = f"退出码 {exit_code}"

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
    stripped = str(line or "").strip()
    if not stripped.startswith("[DL]"):
        return None
    body = stripped.removeprefix("[DL]").strip()
    fields = dict(_DL_KV_RE.findall(body))
    filename = fields.get("file", "").strip().strip('"').strip("'")
    if not filename or "received" not in fields:
        return None
    try:
        received = max(0, int(fields["received"]))
        total = max(0, int(fields.get("total", "0")))
        speed_bps = max(0, int(fields.get("speed_bps", "0")))
        pct_raw = fields.get("pct")
        pct_val = int(pct_raw) if pct_raw is not None else None
    except ValueError:
        return None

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
    return pct, text


def friendly_install_stage_text(stage: str) -> str:
    """Map a raw ``[STAGE]`` line to plain Chinese; CJK lines pass through unchanged.

    Raw English lines (pip/uv/mirror chatter) are bucketed into a friendly label;
    the original text is still kept in ``install.log`` by the bootstrap script.
    """
    text = str(stage or "").strip()
    if not text or _CJK_RE.search(text):
        return text
    low = text.lower()
    if any(k in low for k in ("fail", "error", "retry", "timeout")):
        return INSTALL_RETRY_HINT_ZH
    if any(k in low for k in ("download", "model", "weight", "checkpoint", "mirror", "hf=")):
        return "正在下载声音模型…"
    if any(k in low for k in ("verify", "check", "validat", "smoke", "import test")):
        return "正在检查安装…"
    return "正在准备环境…"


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
    tier: str, *, reason: str = "", qwen_status: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Build user-friendly confirmation dialog title and body for any voice tier."""
    norm = normalize_tts_tier(tier)
    if norm == "xhigh" and qwen_status and qwen_status.get("model_hint"):
        hint = qwen_status["model_hint"]
        extra = "" if qwen_status.get("engine_ready") else "还会安装超高档语音组件。"
        if qwen_status.get("decoder_upgrade"):
            extra = "同时更新 M4A 解码组件。"
        return "超高档语音缺少模型", f"{hint}。{extra}\n\n现在下载吗？可随时取消。"
    label = VOICE_TIER_NAMES_ZH.get(norm, "语音引擎")
    title = f"安装 / 修复「{label}」"
    desc = _TIER_DESCRIPTIONS_ZH[norm]
    clean_reason = str(reason or "").strip()
    parts: list[str] = []
    if clean_reason:
        parts.append(clean_reason)
    parts.append(desc)
    parts.append("确定要现在开始安装或修复吗？")
    return title, "\n\n".join(parts)


class VoiceEngineInstallWorker(QThread):
    """Unified background installer worker for ``low`` / ``medium`` / ``high`` / ``xhigh``."""

    progress = Signal(int, str)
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
        qwen_venv_dir: str = "",
        qwen_repos: tuple[str, ...] = (qwen_models.BASE, qwen_models.CUSTOM),
        data_root: str = "",
        script_resolver: Callable[[str], Path | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._runtime_dir = runtime_dir
        self._python_exe = python_exe
        self._cancel_event = cancel_event
        self._qwen_venv_dir = str(qwen_venv_dir or "").strip()
        self._data_root = str(data_root or "").strip()
        self._script_resolver = script_resolver
        self._qwen_repos = qwen_repos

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
        if self._tier == "xhigh":
            return resolve_bootstrap_qwen_tts_script()
        return resolve_bootstrap_voicelab_script()

    def _check_status(self) -> dict[str, Any]:
        if self._tier == "xhigh":
            from openvts_live.tts.qwen_tts_engine import qwen_tts_runtime_status

            return qwen_tts_runtime_status(
                self._runtime_dir,
                self._qwen_venv_dir or None,
                repos=self._qwen_repos,
            )
        return voicelab_runtime_status(self._runtime_dir)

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
            "auto",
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
            if self._tier == "xhigh" and status.get("ready"):
                return True, f"{tier_label}（Qwen3-TTS 1.7B）已就绪！"
            if self._tier == "high":
                if (
                    status.get("ready")
                    and status.get("cosyvoice_ready")
                    and status.get("gpu_available")
                ):
                    return True, f"{tier_label}（CosyVoice2）已就绪！"
                if status.get("ready") and not status.get("cosyvoice_ready"):
                    return (
                        False,
                        "高档语音组件（CosyVoice2）尚未完成安装，请检查网络或日志后重试。",
                    )
                if status.get("ready") and not status.get("gpu_available"):
                    return (
                        False,
                        "高档语音需要显卡加速，但安装后未检测到可用 GPU，"
                        "请检查显卡驱动或日志后重试。",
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

    def _download_qwen_models(self, status: dict[str, Any], *, repair: bool = False) -> None:
        try:
            qwen_models.download_models(
                Path(self._runtime_dir).expanduser(), self._qwen_repos,
                status.get("hf_endpoint", ""), self._cancel_event, self.progress.emit,
                repair=repair,
            )
            status = self._check_status()
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            if not status.get("ready"):
                raise RuntimeError("下载完成后仍缺少模型文件")
        except Exception as exc:
            if self._cancel_event.is_set():
                self._emit_cancelled()
                return
            detail = str(exc)
            if (
                "磁盘空间不足" in detail
                or "目标位置不可写" in detail
                or "正在进行" in detail
            ):
                friendly_message = detail
            else:
                friendly_message = "模型下载失败，请检查网络和磁盘剩余空间后重试。"
            log_path = _append_voice_install_failure_log(
                self._lock_data_root(), tier=self._tier, message=detail
            )
            friendly_message = _append_log_path_hint(friendly_message, log_path)
            self.completed.emit({
                "success": False, "cancelled": False, "tier": self._tier,
                "message_zh": friendly_message,
                "raw_error": detail, "status": status,
                "log_path": str(log_path) if log_path else "",
            })
            return
        self.completed.emit({
            "success": True, "cancelled": False, "tier": self._tier,
            "message_zh": "所需的超高档语音模型已就绪", "status": status,
        })

    def _emit_prelaunch_failure(
        self,
        message: str,
        *,
        raw_error: str | None = None,
        status: dict[str, Any] | None = None,
    ) -> None:
        log_path = _append_voice_install_failure_log(
            self._lock_data_root(), tier=self._tier, message=message
        )
        message_zh = _append_log_path_hint(message, log_path)
        if status is None:
            with contextlib.suppress(Exception):
                status = self._check_status()
        self.completed.emit(
            {
                "success": False,
                "cancelled": False,
                "tier": self._tier,
                "message_zh": message_zh,
                "raw_error": raw_error if raw_error is not None else message,
                "status": status if status is not None else {},
                "log_path": str(log_path) if log_path else "",
            }
        )

    def run(self) -> None:
        if self._cancel_event.is_set():
            self._emit_cancelled()
            return
        try:
            from openvts_live.storage.storage_migration import migration_block_message

            migration_message = migration_block_message(Path(self._lock_data_root()))
        except Exception:
            migration_message = ""
        if migration_message:
            self._emit_prelaunch_failure(migration_message)
            return
        if self._tier == "xhigh":
            status = self._check_status()
            if status.get("external_missing"):
                self._emit_prelaunch_failure(
                    status["model_hint"],
                    raw_error=status["model_hint"],
                    status=status,
                )
                return
            if (status.get("engine_ready") and status.get("missing_models")
                    and not status.get("decoder_upgrade")):
                self._download_qwen_models(status)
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
            child_env = os.environ.copy()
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
                dl_parsed = format_download_progress_line(line)
                if dl_parsed is not None:
                    dl_pct, dl_text = dl_parsed
                    self.progress.emit(dl_pct if dl_pct is not None else -1, dl_text)
                    continue
                match = _PROGRESS_RE.match(line)
                if match:
                    self.progress.emit(int(match.group(1)), match.group(2).strip())
                elif line.startswith("[ERROR]"):
                    err_text = line.removeprefix("[ERROR]").strip()
                    if err_text and not _is_voicelab_noise_line(err_text):
                        last_error = err_text
                        # Keep the bar where it was: errors are often recoverable retries.
                        self.progress.emit(-1, INSTALL_RETRY_HINT_ZH)
                elif line.startswith("[STAGE]"):
                    stage = friendly_install_stage_text(line.removeprefix("[STAGE]").strip())
                    if stage:
                        self.progress.emit(-1, stage)
            code = proc.wait()
            release_operation_lock(lock_data_root, lock_token)
            lock_token = None
            status = self._check_status()
            if code == 0 and self._tier == "xhigh" and status.get("engine_ready"):
                self._download_qwen_models(status, repair=not status.get("missing_models"))
                return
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

            detail = str(exc)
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
                detail if is_storage_error else f"安装没能开始：{friendly_error_zh(exc)}"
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
        qwen_venv_dir: str = "",
        qwen_repos: tuple[str, ...] = (qwen_models.BASE, qwen_models.CUSTOM),
        worker_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(parent)
        install_global_wheel_guard()
        self._tier = normalize_tts_tier(tier)
        raw_rt = str(runtime_dir or "").strip()
        self._runtime_dir = str(Path(raw_rt).expanduser().resolve()) if raw_rt else ""
        self._python_exe = resolve_console_python_exe(python_exe or sys.executable)
        self._qwen_venv_dir = str(qwen_venv_dir or "").strip()
        self._worker_factory = worker_factory
        self._qwen_repos = qwen_repos
        self._cancel_event = threading.Event()
        self._worker: Any | None = None
        self._started = False
        self._finished = False
        self.install_ok: bool = False
        self.install_message: str = ""
        self._log_path: Path | None = None

        tier_label = VOICE_TIER_NAMES_ZH.get(self._tier, "语音引擎")
        self.setWindowTitle(f"正在安装 / 修复「{tier_label}」语音组件")
        self.setModal(True)
        self.resize(480, 168)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        self.status_label = QLabel("正在准备安装环境，请稍候…", self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
        root.addWidget(self.status_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        root.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        self.open_log_btn = PushButton("打开日志文件夹", self)
        self.open_log_btn.setToolTip("打开安装日志所在的文件夹，方便发给开发者排查")
        self.open_log_btn.clicked.connect(self._on_open_log_clicked)
        self.open_log_btn.setVisible(False)
        btn_row.addWidget(self.open_log_btn)
        btn_row.addStretch(1)
        self.retry_btn = PushButton("重试", self)
        self.retry_btn.clicked.connect(self.retry_install)
        self.retry_btn.setVisible(False)
        btn_row.addWidget(self.retry_btn)
        self.cancel_btn = PushButton("取消安装", self)
        self.cancel_btn.clicked.connect(self._on_action_btn_clicked)
        btn_row.addWidget(self.cancel_btn)
        root.addLayout(btn_row)

    def retry_install(self) -> None:
        """Restart a failed install in place (keeps the dialog and the last progress)."""
        if not self._finished or self.install_ok:
            return
        self._started = False
        self._finished = False
        self._cancel_event = threading.Event()
        self.install_ok = False
        self.install_message = ""
        self._log_path = None
        self.retry_btn.setVisible(False)
        self.open_log_btn.setVisible(False)
        self.status_label.setStyleSheet(MUTED_TEXT_STYLE)
        self.status_label.setToolTip("")
        self.status_label.setText("正在重新尝试安装，请稍候…")
        self.cancel_btn.setText("取消安装")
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
        self._started = True
        if self._worker_factory is not None:
            worker = self._worker_factory(
                runtime_dir=self._runtime_dir,
                python_exe=self._python_exe,
                cancel_event=self._cancel_event,
                tier=self._tier,
                qwen_venv_dir=self._qwen_venv_dir,
            )
        else:
            worker = VoiceEngineInstallWorker(
                runtime_dir=self._runtime_dir,
                python_exe=self._python_exe,
                cancel_event=self._cancel_event,
                tier=self._tier,
                qwen_venv_dir=self._qwen_venv_dir,
                qwen_repos=self._qwen_repos,
                parent=None,
            )
        if isinstance(worker, VoiceEngineInstallWorker):
            _ACTIVE_VOICE_INSTALL_WORKERS.add(worker)
            worker.finished.connect(lambda w=worker: _ACTIVE_VOICE_INSTALL_WORKERS.discard(w))
            worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_progress)
        worker.completed.connect(self._on_completed)
        self._worker = worker
        worker.start()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._started:
            self.start_install()

    def _on_action_btn_clicked(self) -> None:
        if self._finished:
            self.reject()
            return
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("正在取消安装…")
        if self._worker is not None and hasattr(self._worker, "request_cancel"):
            self._worker.request_cancel()

    def _on_progress(self, pct: int, message: str) -> None:
        if pct >= 0:
            self.progress_bar.setValue(max(0, min(100, int(pct))))
        if message:
            self.status_label.setText(message)

    def _on_completed(self, report: object) -> None:
        data = report if isinstance(report, dict) else {}
        self._worker = None
        self._finished = True

        from openvts_live.tts.gpu_runtime import invalidate_gpu_runtime_cache

        invalidate_gpu_runtime_cache()
        cancelled = self._cancel_event.is_set() or bool(data.get("cancelled"))
        ok = bool(data.get("success")) and not cancelled
        msg = str(data.get("message_zh") or ("安装完成" if ok else "安装失败，请检查网络后重试。"))
        self.install_ok = ok
        self.install_message = msg

        if ok:
            with contextlib.suppress(Exception):
                from openvts_live.tts.voicemixer_engine import refresh_voicelab_import_paths

                refresh_voicelab_import_paths(self._runtime_dir)
            self.progress_bar.setValue(100)
            self.status_label.setText(msg)
            self.accept()
            return

        if cancelled:
            self.reject()
            return

        # Keep the last reached percentage so the user sees how far it got.
        self.status_label.setStyleSheet("color: #b91c1c; font-size: 12px;")
        self.status_label.setText(msg)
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
        self.retry_btn.setVisible(True)
        self.open_log_btn.setVisible(self._log_dir() is not None)
        if self._log_path is not None:
            self.open_log_btn.setToolTip(f"打开日志所在文件夹：{self._log_path.parent}")
        self.cancel_btn.setText("关闭")
        self.cancel_btn.setEnabled(True)

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        with contextlib.suppress(RuntimeError, TypeError):
            worker.progress.disconnect(self._on_progress)
        with contextlib.suppress(RuntimeError, TypeError):
            worker.completed.disconnect(self._on_completed)
        if hasattr(worker, "request_cancel"):
            worker.request_cancel()
        if hasattr(worker, "isRunning") and worker.isRunning():
            worker.wait(1500)
            if worker.isRunning() and isinstance(worker, VoiceEngineInstallWorker):
                worker.setParent(None)
                _ACTIVE_VOICE_INSTALL_WORKERS.add(worker)

    def reject(self) -> None:
        self._stop_worker()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_worker()
        super().closeEvent(event)

    def run_install(self) -> tuple[bool, str]:
        self.exec()
        return self.install_ok, self.install_message


def prompt_and_install_voice_engine(
    parent: QWidget | None,
    *,
    tier: str,
    runtime_dir: str,
    reason: str = "",
    python_exe: str | None = None,
    qwen_venv_dir: str = "",
    qwen_repos: tuple[str, ...] = (qwen_models.BASE, qwen_models.CUSTOM),
) -> tuple[bool, str]:
    """Ask confirmation and run the modal installer with live progress bar."""
    status = None
    if tier == "xhigh":
        from openvts_live.tts.qwen_tts_engine import qwen_tts_runtime_status

        status = qwen_tts_runtime_status(runtime_dir, qwen_venv_dir or None, repos=qwen_repos)
    title, body = build_voice_install_confirm_copy(tier, reason=reason, qwen_status=status)
    confirmed = ask_confirm(
        parent,
        title,
        body,
        confirm_text="立即下载" if status and status.get("model_hint") else "立即安装",
        cancel_text="取消",
    )
    if not confirmed:
        return False, ""
    dialog = VoiceInstallProgressDialog(
        parent,
        tier=tier,
        runtime_dir=runtime_dir,
        python_exe=python_exe,
        qwen_venv_dir=qwen_venv_dir,
        qwen_repos=qwen_repos,
    )
    try:
        return dialog.run_install()
    finally:
        dialog.deleteLater()


__all__ = [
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
    "prompt_and_install_voice_engine",
    "tier_friendly_tooltip",
]
