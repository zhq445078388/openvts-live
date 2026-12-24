"""Structured logging strictly bound to ``sys.stderr``.

MCP ``stdio`` transport reserves ``sys.stdout`` exclusively for JSON-RPC frames.
All library and server logs MUST flow through ``sys.stderr``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO

PACKAGE_LOGGER_NAME = "openvts_live"


class _DynamicStderrHandler(logging.StreamHandler[TextIO]):
    """StreamHandler that always resolves to ``sys.stderr`` when no stream is pinned."""

    def __init__(self, explicit_stream: TextIO | None = None) -> None:
        self._explicit_stream = explicit_stream
        super().__init__(stream=explicit_stream if explicit_stream is not None else sys.stderr)

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = self._explicit_stream if self._explicit_stream is not None else sys.stderr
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


def configure_logging(
    level: str | int = "INFO",
    *,
    json_format: bool = False,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the ``openvts_live`` logger strictly on stderr.

    Passing ``stream=sys.stdout`` is explicitly rejected so MCP ``stdio``
    cannot be accidentally corrupted.
    """
    if stream is sys.stdout:
        raise ValueError("Refusing to attach OpenVTS-Live logs to sys.stdout; use sys.stderr.")

    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    # Replace existing handlers to keep repeated configuration idempotent.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = _DynamicStderrHandler(explicit_stream=stream)
    handler.setLevel(level)
    handler.setFormatter(_JsonLogFormatter() if json_format else _TextLogFormatter())
    logger.addHandler(handler)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under ``openvts_live``."""
    if not name or name == PACKAGE_LOGGER_NAME:
        return logging.getLogger(PACKAGE_LOGGER_NAME)
    if name.startswith(f"{PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")


__all__ = ["PACKAGE_LOGGER_NAME", "configure_logging", "get_logger"]
