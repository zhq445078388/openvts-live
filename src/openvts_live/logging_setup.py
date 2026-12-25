"""Structured logging strictly bound to ``sys.stderr``.

MCP ``stdio`` transport reserves ``sys.stdout`` exclusively for JSON-RPC frames.
All library and server logs MUST flow through ``sys.stderr``.
"""

from __future__ import annotations

import contextlib
import faulthandler
import json
import logging
import os
import re
import sys
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

PACKAGE_LOGGER_NAME = "openvts_live"

_CRASH_DIAG_LOCK = threading.Lock()
_CRASH_DIAG_HANDLES: dict[str, TextIO] = {}
_CRASH_DIAG_FILE_HANDLER: logging.FileHandler | None = None
_CRASH_DIAG_HOOKS_INSTALLED = False
_CRASH_DIAG_RESULT: dict[str, Path | None] = {"app_log": None, "crash_log": None}
_LOGGING_CONFIGURED = False

_LOG_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]+"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}"), "sk-[REDACTED]"),
    (
        re.compile(r"(?i)((?:api[_-]?key|token|password|secret)\s*[:=]\s*[\"']?)[^\s\"',;&]+"),
        r"\1[REDACTED]",
    ),
)


def _is_same_log_stream(stream: TextIO | None, target_log: Path | None) -> bool:
    """Return True if ``stream`` already points at ``target_log``."""
    if stream is None or target_log is None:
        return False
    stdio_fp = _CRASH_DIAG_HANDLES.get("stdio_log")
    if stdio_fp is not None and stream is stdio_fp:
        return True
    name = getattr(stream, "name", None)
    if not isinstance(name, (str, Path)) or not str(name):
        return False
    try:
        return Path(name).resolve() == target_log.resolve()
    except OSError:
        return False


def _has_dynamic_stderr_handler(logger: logging.Logger) -> bool:
    return any(
        isinstance(handler, _DynamicStderrHandler) and handler._explicit_stream is None
        for handler in logger.handlers
    )


class _DynamicStderrHandler(logging.StreamHandler[TextIO]):
    """StreamHandler that always resolves to ``sys.stderr`` when no stream is pinned."""

    def __init__(self, explicit_stream: TextIO | None = None) -> None:
        self._explicit_stream = explicit_stream
        super().__init__(stream=explicit_stream if explicit_stream is not None else sys.stderr)

    def emit(self, record: logging.LogRecord) -> None:
        stream = self._explicit_stream if self._explicit_stream is not None else sys.stderr
        if (
            self._explicit_stream is None
            and _CRASH_DIAG_FILE_HANDLER is not None
            and _CRASH_DIAG_FILE_HANDLER in logging.getLogger(PACKAGE_LOGGER_NAME).handlers
            and _is_same_log_stream(stream, _CRASH_DIAG_RESULT.get("app_log"))
        ):
            return
        self.stream = stream
        super().emit(record)


class _JsonLogFormatter(logging.Formatter):
    """Compact single-line JSON formatter suitable for structured stderr logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _TextLogFormatter(logging.Formatter):
    """Human-readable structured text formatter."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def is_logging_configured() -> bool:
    """Return True if ``configure_logging()`` has already configured ``openvts_live``."""
    return _LOGGING_CONFIGURED


def configure_logging(
    level: str | int | None = "INFO",
    *,
    json_format: bool = False,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the ``openvts_live`` logger strictly on stderr.

    Passing ``stream=sys.stdout`` is explicitly rejected so MCP ``stdio``
    cannot be accidentally corrupted.
    """
    global _LOGGING_CONFIGURED

    if (
        stream is not None
        and stream is sys.stdout
        and stream is not _CRASH_DIAG_HANDLES.get("stdio_log")
    ):
        raise ValueError("Refusing to attach OpenVTS-Live logs to sys.stdout; use sys.stderr.")

    resolved_level: str | int = "INFO" if level is None else level
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Replace existing handlers to keep repeated configuration idempotent.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = _DynamicStderrHandler(explicit_stream=stream)
    handler.setLevel(resolved_level)
    handler.setFormatter(_JsonLogFormatter() if json_format else _TextLogFormatter())
    logger.addHandler(handler)
    _LOGGING_CONFIGURED = True
    return logger


def _redact_log_text(text: str) -> str:
    """Redact potential API keys / secrets from crash tracebacks with local regex fallback."""
    sanitized = text
    try:
        from openvts_live.llm.sniffer import redact_secret  # noqa: PLC0415

        sanitized = redact_secret(sanitized)
    except Exception:
        pass
    for pattern, repl in _LOG_SECRET_PATTERNS:
        sanitized = pattern.sub(repl, sanitized)
    return sanitized


def _open_append_utf8(path: Path, *, line_buffered: bool = False) -> TextIO | None:
    try:
        return path.open(
            "a",
            encoding="utf-8",
            errors="replace",
            buffering=1 if line_buffered else -1,
        )
    except OSError:
        return None


def install_runtime_crash_diagnostics(
    logs_dir: str | Path,
    *,
    attach_file_handler: bool = True,
) -> dict[str, Path | None]:
    """Install idempotent Windows/pythonw crash diagnostics for desktop GUI runs.

    - Redirects ``sys.stdout`` / ``sys.stderr`` to ``app.log`` **only** when they
      are ``None`` (preserving real ``stdout`` for MCP ``stdio`` mode).
    - Enables ``faulthandler`` writing native crash tracebacks to ``crash.log``.
    - Installs ``sys.excepthook`` and ``threading.excepthook`` to record redacted
      uncaught exceptions into ``app.log`` before chaining to previous hooks.
    """
    global _CRASH_DIAG_FILE_HANDLER, _CRASH_DIAG_HOOKS_INSTALLED

    target_dir = Path(logs_dir)
    with contextlib.suppress(OSError):
        target_dir.mkdir(parents=True, exist_ok=True)

    app_log_path = target_dir / "app.log"
    crash_log_path = target_dir / "crash.log"

    with _CRASH_DIAG_LOCK:
        # 1. Redirect ONLY None streams (never touch real stdout/stderr).
        if sys.stdout is None or sys.stderr is None:
            stream_fp = _CRASH_DIAG_HANDLES.get("stdio_log")
            if stream_fp is None or stream_fp.closed:
                stream_fp = _open_append_utf8(app_log_path, line_buffered=True)
                if stream_fp is None:
                    with contextlib.suppress(OSError):
                        stream_fp = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
                if stream_fp is not None:
                    _CRASH_DIAG_HANDLES["stdio_log"] = stream_fp
            if stream_fp is not None:
                if sys.stdout is None:
                    sys.stdout = stream_fp
                if sys.stderr is None:
                    sys.stderr = stream_fp

        # 2. Optionally attach UTF-8 FileHandler for openvts_live logs.
        # Avoid attaching a duplicate FileHandler when sys.stderr already points at
        # app.log and a dynamic stderr handler is already writing to it.
        app_log_ok: Path | None = None
        if attach_file_handler:
            logger = logging.getLogger(PACKAGE_LOGGER_NAME)
            stderr_covers_app_log = _is_same_log_stream(
                sys.stderr, app_log_path
            ) and _has_dynamic_stderr_handler(logger)
            if stderr_covers_app_log:
                if _CRASH_DIAG_FILE_HANDLER is not None:
                    with contextlib.suppress(Exception):
                        logger.removeHandler(_CRASH_DIAG_FILE_HANDLER)
                    with contextlib.suppress(Exception):
                        _CRASH_DIAG_FILE_HANDLER.close()
                    _CRASH_DIAG_FILE_HANDLER = None
                app_log_ok = app_log_path
            else:
                need_new_handler = (
                    _CRASH_DIAG_FILE_HANDLER is None
                    or _CRASH_DIAG_FILE_HANDLER not in logger.handlers
                    or Path(getattr(_CRASH_DIAG_FILE_HANDLER, "baseFilename", ""))
                    != app_log_path.resolve()
                )
                if need_new_handler:
                    if _CRASH_DIAG_FILE_HANDLER is not None:
                        with contextlib.suppress(Exception):
                            logger.removeHandler(_CRASH_DIAG_FILE_HANDLER)
                        with contextlib.suppress(Exception):
                            _CRASH_DIAG_FILE_HANDLER.close()
                        _CRASH_DIAG_FILE_HANDLER = None
                    try:
                        fh = logging.FileHandler(
                            app_log_path,
                            mode="a",
                            encoding="utf-8",
                            errors="replace",
                        )
                        fh.setFormatter(_TextLogFormatter())
                        logger.addHandler(fh)
                        _CRASH_DIAG_FILE_HANDLER = fh
                        app_log_ok = app_log_path
                    except OSError:
                        app_log_ok = None
                else:
                    app_log_ok = app_log_path
        elif app_log_path.exists():
            app_log_ok = app_log_path

        # 3. Enable faulthandler writing to crash.log.
        crash_log_ok: Path | None = _CRASH_DIAG_RESULT.get("crash_log")
        crash_fp = _CRASH_DIAG_HANDLES.get("crash_log")
        if (
            crash_fp is None
            or crash_fp.closed
            or Path(getattr(crash_fp, "name", "")) != crash_log_path
        ):
            new_crash_fp = _open_append_utf8(crash_log_path, line_buffered=True)
            if new_crash_fp is not None:
                if crash_fp is not None and not crash_fp.closed:
                    with contextlib.suppress(Exception):
                        faulthandler.disable()
                    with contextlib.suppress(OSError):
                        crash_fp.close()
                _CRASH_DIAG_HANDLES["crash_log"] = new_crash_fp
                crash_fp = new_crash_fp
                crash_log_ok = crash_log_path
            else:
                crash_log_ok = None
        if crash_fp is not None and not crash_fp.closed:
            with contextlib.suppress(Exception):
                faulthandler.enable(file=crash_fp, all_threads=True)

        # 4. Install sys.excepthook & threading.excepthook once.
        if not _CRASH_DIAG_HOOKS_INSTALLED:
            prev_sys_hook = sys.excepthook
            prev_thread_hook = threading.excepthook

            def _log_uncaught(label: str, exc_type, exc_value, exc_tb) -> None:
                try:
                    formatted = "".join(
                        traceback.format_exception(exc_type, exc_value, exc_tb)
                    )
                    redacted = _redact_log_text(formatted)
                    ts = datetime.now(UTC).isoformat(timespec="seconds")
                    entry = f"{ts} | CRITICAL | {label} |\n{redacted}\n"
                    target_log = _CRASH_DIAG_RESULT.get("app_log")
                    if target_log is not None:
                        with target_log.open("a", encoding="utf-8", errors="replace") as fp:
                            fp.write(entry)
                    if sys.stderr is not None and not _is_same_log_stream(
                        sys.stderr, target_log
                    ):
                        with contextlib.suppress(Exception):
                            sys.stderr.write(entry)
                            sys.stderr.flush()
                except Exception:
                    pass

            def _sys_excepthook(exc_type, exc_value, exc_tb) -> None:
                _log_uncaught("sys.excepthook", exc_type, exc_value, exc_tb)
                if prev_sys_hook is not sys.__excepthook__ and not _is_same_log_stream(
                    sys.stderr, _CRASH_DIAG_RESULT.get("app_log")
                ):
                    prev_sys_hook(exc_type, exc_value, exc_tb)

            def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
                thread_name = args.thread.name if args.thread is not None else "unknown"
                _log_uncaught(
                    f"threading.excepthook[{thread_name}]",
                    args.exc_type,
                    args.exc_value,
                    args.exc_traceback,
                )
                if (
                    prev_thread_hook is not threading.__excepthook__
                    and not _is_same_log_stream(sys.stderr, _CRASH_DIAG_RESULT.get("app_log"))
                ):
                    prev_thread_hook(args)

            sys.excepthook = _sys_excepthook
            threading.excepthook = _thread_excepthook
            _CRASH_DIAG_HOOKS_INSTALLED = True

        _CRASH_DIAG_RESULT["app_log"] = app_log_ok
        _CRASH_DIAG_RESULT["crash_log"] = crash_log_ok
        return dict(_CRASH_DIAG_RESULT)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under ``openvts_live``."""
    if not name or name == PACKAGE_LOGGER_NAME:
        return logging.getLogger(PACKAGE_LOGGER_NAME)
    if name.startswith(f"{PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")


__all__ = [
    "PACKAGE_LOGGER_NAME",
    "configure_logging",
    "get_logger",
    "install_runtime_crash_diagnostics",
    "is_logging_configured",
]
