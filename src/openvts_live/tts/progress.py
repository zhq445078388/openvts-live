"""Structured synthesis progress events and cancellable lock helpers."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TTSProgressEvent:
    """One user-visible and loggable synthesis progress update."""

    stage: str
    message: str = ""
    backend: str = ""
    device: str = ""
    device_name: str = ""
    requested_device: str = ""
    cache_kind: str = ""
    cache_hit: bool | None = None
    warning: str = ""
    progress: float | None = None
    elapsed_ms: float | None = None


class PreviewQueueCancelled(RuntimeError):
    """Raised when a preview is cancelled while waiting for an engine lock."""


class PreviewQueueTimeout(TimeoutError):
    """Raised when waiting for a busy engine exceeds its queue budget."""


def infer_stage_from_message(message: str) -> str:
    text = str(message or "")
    if "等待" in text and ("合成" in text or "引擎" in text):
        return "queue"
    if "结束" in text or "停止" in text:
        return "ending"
    if "加载" in text or ("复用" in text and "模型" in text):
        return "model_load"
    if "准备" in text and "引擎" in text:
        return "engine"
    if "参考音色" in text or "特征" in text:
        return "reference"
    if "合成" in text:
        return "synthesis"
    if "后处理" in text:
        return "postprocess"
    if "播放" in text:
        return "playback"
    return "engine"


def coerce_progress_event(value: Any, *, default_stage: str = "") -> TTSProgressEvent:
    if isinstance(value, TTSProgressEvent):
        return value
    if isinstance(value, Mapping):
        message = str(value.get("message") or "")
        stage = str(value.get("stage") or default_stage or infer_stage_from_message(message))
        raw_cache_hit = value.get("cache_hit")
        raw_progress = value.get("progress")
        raw_elapsed = value.get("elapsed_ms")
        return TTSProgressEvent(
            stage=stage,
            message=message,
            backend=str(value.get("backend") or ""),
            device=str(value.get("device") or ""),
            device_name=str(value.get("device_name") or value.get("gpu_name") or ""),
            requested_device=str(
                value.get("requested_device") or value.get("requested") or ""
            ),
            cache_kind=str(value.get("cache_kind") or ""),
            cache_hit=None if raw_cache_hit is None else bool(raw_cache_hit),
            warning=str(value.get("warning") or value.get("device_warning") or ""),
            progress=None if raw_progress is None else float(raw_progress),
            elapsed_ms=None if raw_elapsed is None else float(raw_elapsed),
        )
    message = str(value or "")
    return TTSProgressEvent(
        stage=default_stage or infer_stage_from_message(message),
        message=message,
    )


def device_fallback_warning(requested_device: str, backend: str) -> str:
    """Return a warning only when an explicit GPU request unexpectedly fell back."""
    requested = (requested_device or "").strip().lower()
    actual = (backend or "").strip().lower()
    if not requested or requested == "cpu" or not actual:
        return ""
    if requested == "auto":
        requested = "gpu"
    if requested == "gpu":
        matches = actual in ("cuda", "rocm", "directml")
    elif requested.startswith("cuda"):
        matches = actual == "cuda"
    elif requested.startswith("rocm") or requested.startswith("hip"):
        matches = actual == "rocm"
    else:
        matches = actual != "cpu"
    if matches and actual != "cpu":
        return ""
    if actual == "cpu":
        return (
            "请求使用显卡加速，但本次语音推理实际回落到 CPU，生成会明显变慢；"
            "请检查 PyTorch 显卡后端和驱动，或明确选择 CPU。"
        )
    return f"请求的推理后端为 {requested_device}，实际使用 {backend}。"


def _wait_for_lock(
    lock: threading.Lock | threading.RLock,
    *,
    cancel_check: Callable[[], bool] | None,
    deadline: float | None,
    poll_interval: float,
) -> str:
    while True:
        if cancel_check is not None:
            with contextlib.suppress(Exception):
                if cancel_check():
                    return "cancelled"
        wait = poll_interval
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return "timeout"
            wait = min(wait, remaining)
        if lock.acquire(timeout=wait):
            return "acquired"


@contextlib.contextmanager
def acquire_locks_cancellable(
    locks: Sequence[threading.Lock | threading.RLock],
    *,
    cancel_check: Callable[[], bool] | None = None,
    timeout_sec: float | None = None,
    on_wait: Callable[[], None] | None = None,
    poll_interval: float = 0.05,
) -> Iterator[None]:
    """Acquire locks in order, allowing prompt cancellation and a bounded queue wait."""
    acquired: list[threading.Lock | threading.RLock] = []
    deadline: float | None = None
    notified = False
    try:
        for lock in locks:
            if lock.acquire(blocking=False):
                acquired.append(lock)
                continue
            if deadline is None and timeout_sec is not None and timeout_sec > 0.0:
                deadline = time.monotonic() + float(timeout_sec)
            if not notified:
                notified = True
                if on_wait is not None:
                    with contextlib.suppress(Exception):
                        on_wait()
            status = _wait_for_lock(
                lock,
                cancel_check=cancel_check,
                deadline=deadline,
                poll_interval=max(0.01, float(poll_interval)),
            )
            if status == "cancelled":
                raise PreviewQueueCancelled()
            if status == "timeout":
                raise PreviewQueueTimeout()
            acquired.append(lock)
        yield
    finally:
        for lock in reversed(acquired):
            with contextlib.suppress(RuntimeError):
                lock.release()


__all__ = [
    "PreviewQueueCancelled",
    "PreviewQueueTimeout",
    "TTSProgressEvent",
    "acquire_locks_cancellable",
    "coerce_progress_event",
    "device_fallback_warning",
    "infer_stage_from_message",
]
