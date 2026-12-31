"""Concurrent download-source speedtesting and ranking.

The module races every configured mirror with a short, bounded Range probe so a
blocked or slow endpoint cannot stall the whole install.  Results are ranked by
measured throughput first, with first-byte latency breaking near-ties or very
small samples.  Unreachable/timeout sources stay at the end as last-resort
fallbacks so resumable downloaders can still walk the full candidate list.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from openvts_live.storage.download_sources import (
    PROBING_ALL_FAILED_ZH,
    PROBING_STAGE_TITLE_ZH,
    STAGE_PROBING,
    format_probe_best_message,
    format_probe_source_message,
    format_speed_amount,
    friendly_source_display_name,
    install_http_log_redaction_filter,
    redact_source_url,
)

DEFAULT_CONNECT_TIMEOUT = 3.0
DEFAULT_READ_TIMEOUT = 4.5
DEFAULT_TOTAL_TIMEOUT = 7.0
DEFAULT_SAMPLE_BYTES = 128 * 1024
DEFAULT_MAX_REDIRECTS = 5
_MIN_MEANINGFUL_PROBE_BYTES = 16 * 1024
_CLOSE_SPEED_RATIO = 0.15
_USER_AGENT = "OpenVTS-Live-SourceSpeedtest/1.0"
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>)]+")


class SpeedtestCancelled(RuntimeError):
    """Raised when cancellation interrupts an in-flight source speedtest."""


class _ProbeAborted(Exception):
    pass


@dataclass(frozen=True)
class SourceProbeResult:
    """One candidate source's speedtest observation.

    url is kept out of repr/log output because it may carry credentials or
    query secrets; user-facing text must use display or redact_source_url(url).
    """

    url: str = field(repr=False)
    display: str = ""
    reachable: bool = False
    bytes_per_sec: float | None = None
    latency_ms: float | None = None
    bytes_read: int = 0
    status_code: int | None = None
    error: str = ""
    origin: str = ""
    skipped: bool = False

    def public_dict(self) -> dict[str, Any]:
        return {
            "source": self.display,
            "reachable": bool(self.reachable),
            "speed_bps": int(self.bytes_per_sec) if self.bytes_per_sec else None,
            "latency_ms": (
                round(float(self.latency_ms), 3) if self.latency_ms is not None else None
            ),
            "bytes_read": int(self.bytes_read),
            "status_code": self.status_code,
            "skipped": bool(self.skipped),
        }


@dataclass(frozen=True)
class SpeedtestSummary:
    """Ranked result of one concurrent speedtest round (or a cache reuse)."""

    results: tuple[SourceProbeResult, ...] = ()
    ordered_urls: tuple[str, ...] = field(default=(), repr=False)
    best: SourceProbeResult | None = None
    probed: bool = False
    used_cache: bool = False
    all_failed: bool = False
    elapsed_ms: float = 0.0
    total_count: int = 0
    reachable_count: int = 0
    origin_order: tuple[str, ...] = ()
    origin_results: tuple[SourceProbeResult, ...] = ()
    effective_cache_key: str = ""
    failed_origins: tuple[str, ...] = ()

    @property
    def best_display(self) -> str:
        return self.best.display if self.best is not None else ""

    @property
    def best_speed_bps(self) -> int | None:
        if self.best is None or not self.best.bytes_per_sec:
            return None
        return int(self.best.bytes_per_sec)

    @property
    def fastest_url(self) -> str | None:
        return self.best.url if self.best is not None else None

    @property
    def ordered_displays(self) -> tuple[str, ...]:
        return tuple(item.display for item in self.results)


@dataclass(frozen=True)
class SpeedtestEvent:
    """Structured progress event emitted for start / per-source / complete phases."""

    event: str
    total: int
    done: int = 0
    source: str = ""
    reachable: bool | None = None
    speed_bps: int | None = None
    latency_ms: float | None = None
    best_source: str = ""
    best_speed_bps: int | None = None
    all_failed: bool = False
    used_cache: bool = False
    message_zh: str = ""
    percent: int | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": STAGE_PROBING,
            "event": self.event,
            "done": int(max(0, self.done)),
            "total": int(max(0, self.total)),
            "source": self.source,
            "reachable": self.reachable,
            "speed_bps": self.speed_bps,
            "latency_ms": self.latency_ms,
            "best_source": self.best_source,
            "best_speed_bps": self.best_speed_bps,
            "all_failed": bool(self.all_failed),
            "used_cache": bool(self.used_cache),
            "message_zh": self.message_zh,
        }
        if self.percent is not None:
            payload["percent"] = int(self.percent)
        return payload


ProbeProgressCallback = Callable[[dict[str, Any]], None]


def source_origin_key(url: str | None) -> str:
    """Return a credential-free origin key (scheme://host[:port]) for session reuse."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    if not parts.scheme or not parts.netloc:
        return ""
    host = str(parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return ""
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = f"[{host}]" if ":" in host and not host.startswith("[") else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return f"{parts.scheme.lower()}://{netloc}"


def _safe_error_text(exc: BaseException) -> str:
    text = str(exc or "")
    text = _URL_IN_TEXT_RE.sub(lambda m: redact_source_url(m.group(0)), text)
    text = " ".join(text.split())
    return text[:160]


def _default_probe_timeout(connect_timeout: float, read_timeout: float) -> httpx.Timeout:
    return httpx.Timeout(
        connect=max(0.05, float(connect_timeout)),
        read=max(0.05, float(read_timeout)),
        write=max(0.05, float(read_timeout)),
        pool=max(0.05, float(connect_timeout)),
    )


class _BorrowedTransportProxy(httpx.BaseTransport):
    """Close-safe proxy for a caller-owned transport borrowed by probe clients."""

    def __init__(self, transport: httpx.BaseTransport) -> None:
        self._transport = transport

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._transport.handle_request(request)

    def close(self) -> None:
        # The caller still owns the underlying transport (and may be downloading
        # with it); probe clients must never close shared connections out from
        # under it. Only the per-probe wrapper is discarded.
        return None


def probe_client_factory_for_client(
    client: httpx.Client | None,
    *,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
) -> Callable[[], httpx.Client] | None:
    """Return a disposable per-probe client factory for an injected transport.

    A regular long-lived client owns a connection pool that must not be shared or
    closed by speedtests, so callers get independent clients in that case. Only
    lightweight injected transports such as ``MockTransport`` or caller-owned
    custom ``BaseTransport`` instances are reused, through a close-safe proxy:
    each derived client closes its own proxy without closing the borrowed
    transport.
    """
    if client is None:
        return None
    transport = getattr(client, "_transport", None)
    if transport is None or isinstance(transport, httpx.HTTPTransport):
        return None

    def _factory() -> httpx.Client:
        return httpx.Client(
            transport=_BorrowedTransportProxy(transport),
            follow_redirects=False,
            timeout=_default_probe_timeout(connect_timeout, read_timeout),
        )

    return _factory


def _validate_probe_redirect_target(
    target_url: str,
    *,
    base_url: str,
    allow_insecure_http: bool,
) -> str:
    validated = _validate_probe_url(target_url, allow_insecure_http=allow_insecure_http)
    if not allow_insecure_http:
        try:
            from openvts_live.storage.model_downloader import _validate_redirect_target
        except ModuleNotFoundError:
            isolated = sys.modules.get("_openvts_isolated_model_downloader")
            _validate_redirect_target = getattr(isolated, "_validate_redirect_target", None)
            if _validate_redirect_target is None:
                raise

        _validate_redirect_target(validated, base_url=base_url)
    return validated


def _validate_probe_url(url: str, *, allow_insecure_http: bool) -> str:
    raw = str(url or "").strip()
    if not raw or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("下载源地址格式无效。")
    try:
        parts = urlsplit(raw)
        _ = parts.port
    except ValueError as exc:
        raise ValueError("下载源地址格式无效。") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.netloc or not parts.hostname:
        raise ValueError("下载源使用了不受支持的协议。")
    if parts.username is not None or parts.password is not None:
        raise ValueError("下载源地址包含凭据，已拒绝。")
    if scheme == "http" and not allow_insecure_http:
        raise ValueError("下载源需要使用加密连接，已拒绝。")
    return raw


def _probe_timeout(remaining: float, connect_timeout: float, read_timeout: float) -> httpx.Timeout:
    budget = max(0.05, float(remaining))
    return httpx.Timeout(
        connect=max(0.05, min(float(connect_timeout), budget)),
        read=max(0.05, min(float(read_timeout), budget)),
        write=max(0.05, min(float(read_timeout), budget)),
        pool=max(0.05, min(float(connect_timeout), budget)),
    )


class _ActiveProbeResources:
    """Thread-safe registry so timeout/cancel can close every live probe stream."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: set[httpx.Client] = set()
        self._responses: set[httpx.Response] = set()

    def register_client(self, client: httpx.Client) -> None:
        with self._lock:
            self._clients.add(client)

    def unregister_client(self, client: httpx.Client) -> None:
        with self._lock:
            self._clients.discard(client)

    def register_response(self, response: httpx.Response) -> None:
        with self._lock:
            self._responses.add(response)

    def unregister_response(self, response: httpx.Response) -> None:
        with self._lock:
            self._responses.discard(response)

    def close_all(self) -> None:
        with self._lock:
            responses = list(self._responses)
            clients = list(self._clients)
            self._responses.clear()
            self._clients.clear()
        for response in responses:
            with contextlib.suppress(Exception):
                response.close()
        for client in clients:
            with contextlib.suppress(Exception):
                client.close()


@contextlib.contextmanager
def _open_probe_stream(
    client: httpx.Client,
    resources: _ActiveProbeResources,
    url: str,
    *,
    headers: dict[str, str],
    timeout: httpx.Timeout,
):
    with client.stream(
        "GET",
        url,
        headers=headers,
        timeout=timeout,
        follow_redirects=False,
    ) as response:
        resources.register_response(response)
        try:
            yield response
        finally:
            resources.unregister_response(response)


def _probe_one_source(
    url: str,
    *,
    display: str,
    allow_insecure_http: bool,
    sample_bytes: int,
    connect_timeout: float,
    read_timeout: float,
    deadline: float,
    abort_event: threading.Event,
    client_factory: Callable[[], httpx.Client],
    resources: _ActiveProbeResources,
) -> SourceProbeResult | None:
    """Probe one URL; returns None when aborted by cancel_event."""
    origin = source_origin_key(url)
    started = time.perf_counter()
    received = 0
    first_byte_at: float | None = None
    status_code: int | None = None
    client: httpx.Client | None = None
    try:
        if abort_event.is_set():
            raise _ProbeAborted()
        try:
            client = client_factory()
        except Exception as exc:
            return SourceProbeResult(
                url=url,
                display=display,
                reachable=False,
                error=_safe_error_text(exc),
                origin=origin,
            )
        resources.register_client(client)
        current_url = url
        for _hop in range(DEFAULT_MAX_REDIRECTS + 1):
            if abort_event.is_set():
                raise _ProbeAborted()
            try:
                current_url = _validate_probe_url(
                    current_url, allow_insecure_http=allow_insecure_http
                )
            except ValueError as exc:
                return SourceProbeResult(
                    url=url,
                    display=display,
                    reachable=False,
                    error=_safe_error_text(exc),
                    origin=origin,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return SourceProbeResult(
                    url=url,
                    display=display,
                    reachable=False,
                    error="测速超时",
                    origin=origin,
                )
            headers = {
                "Range": f"bytes=0-{max(1, int(sample_bytes)) - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": _USER_AGENT,
            }
            with _open_probe_stream(
                client,
                resources,
                current_url,
                headers=headers,
                timeout=_probe_timeout(remaining, connect_timeout, read_timeout),
            ) as resp:
                status_code = int(resp.status_code)
                location = resp.headers.get("location", "")
                if status_code in (301, 302, 303, 307, 308) and location:
                    next_url = urljoin(str(resp.url), location.strip())
                    try:
                        current_url = _validate_probe_redirect_target(
                            next_url,
                            base_url=str(resp.url),
                            allow_insecure_http=allow_insecure_http,
                        )
                    except Exception as exc:
                        return SourceProbeResult(
                            url=url,
                            display=display,
                            reachable=False,
                            status_code=status_code,
                            error=_safe_error_text(exc),
                            origin=origin,
                        )
                    continue
                if status_code not in (200, 206):
                    return SourceProbeResult(
                        url=url,
                        display=display,
                        reachable=False,
                        status_code=status_code,
                        error=f"下载源返回状态 {status_code}",
                        origin=origin,
                    )
                try:
                    for chunk in resp.iter_bytes(chunk_size=None):
                        if abort_event.is_set():
                            raise _ProbeAborted()
                        if not chunk:
                            continue
                        now = time.perf_counter()
                        if first_byte_at is None:
                            first_byte_at = now
                        take = min(len(chunk), sample_bytes - received)
                        if take > 0:
                            received += take
                        if received >= sample_bytes or now >= deadline:
                            break
                except _ProbeAborted:
                    raise
                except Exception as exc:
                    if abort_event.is_set() and received <= 0:
                        raise _ProbeAborted() from exc
                    if received <= 0:
                        return SourceProbeResult(
                            url=url,
                            display=display,
                            reachable=False,
                            status_code=status_code,
                            error=_safe_error_text(exc),
                            origin=origin,
                        )
                break
        if received <= 0:
            return SourceProbeResult(
                url=url,
                display=display,
                reachable=False,
                status_code=status_code,
                error="下载源未返回数据",
                origin=origin,
            )
        finished = time.perf_counter()
        elapsed = max(1e-6, finished - started)
        first = first_byte_at if first_byte_at is not None else finished
        return SourceProbeResult(
            url=url,
            display=display,
            reachable=True,
            bytes_per_sec=float(received) / elapsed,
            latency_ms=max(0.0, (first - started) * 1000.0),
            bytes_read=int(received),
            status_code=status_code,
            origin=origin,
        )
    except _ProbeAborted:
        return None
    except Exception as exc:
        if abort_event.is_set():
            return None
        error = "测速超时" if time.monotonic() >= deadline else _safe_error_text(exc)
        return SourceProbeResult(
            url=url,
            display=display,
            reachable=False,
            status_code=status_code,
            error=error,
            origin=origin,
        )
    finally:
        if client is not None:
            resources.unregister_client(client)
            with contextlib.suppress(Exception):
                client.close()


def _compare_probe_results(left: SourceProbeResult, right: SourceProbeResult) -> int:
    if left.reachable != right.reachable:
        return -1 if left.reachable else 1
    if not left.reachable:
        return 0
    left_measured = left.bytes_read >= _MIN_MEANINGFUL_PROBE_BYTES
    right_measured = right.bytes_read >= _MIN_MEANINGFUL_PROBE_BYTES
    if left_measured != right_measured:
        return -1 if left_measured else 1
    left_speed = float(left.bytes_per_sec or 0.0)
    right_speed = float(right.bytes_per_sec or 0.0)
    if left_measured and right_measured:
        high = max(left_speed, right_speed)
        low = min(left_speed, right_speed)
        close = high <= 0 or (high - low) <= high * _CLOSE_SPEED_RATIO
        if not close and left_speed != right_speed:
            return -1 if left_speed > right_speed else 1
        left_latency = left.latency_ms if left.latency_ms is not None else float("inf")
        right_latency = right.latency_ms if right.latency_ms is not None else float("inf")
        if left_latency != right_latency:
            return -1 if left_latency < right_latency else 1
        if left_speed != right_speed:
            return -1 if left_speed > right_speed else 1
        return 0
    left_latency = left.latency_ms if left.latency_ms is not None else float("inf")
    right_latency = right.latency_ms if right.latency_ms is not None else float("inf")
    if left_latency != right_latency:
        return -1 if left_latency < right_latency else 1
    if left_speed != right_speed:
        return -1 if left_speed > right_speed else 1
    return 0


def _rank_probe_results(
    results: list[SourceProbeResult],
    preferred_origins: set[str] | None = None,
) -> list[SourceProbeResult]:
    preferred = preferred_origins or set()

    def _compare(left: SourceProbeResult, right: SourceProbeResult) -> int:
        if preferred:
            left_preferred = left.origin in preferred
            right_preferred = right.origin in preferred
            if left_preferred != right_preferred:
                return -1 if left_preferred else 1
            if left_preferred and right_preferred:
                return 0
        return _compare_probe_results(left, right)

    return sorted(results, key=functools.cmp_to_key(_compare))


def _emit_event(callback: ProbeProgressCallback | None, event: SpeedtestEvent) -> None:
    if callback is None:
        return
    with contextlib.suppress(Exception):
        callback(event.as_dict())


def _format_preferred_fallback_message(
    preferred: SourceProbeResult,
    best: SourceProbeResult,
    *,
    suffix: str = "",
) -> str:
    preferred_name = redact_source_url(str(preferred.display or "下载源"))
    best_name = redact_source_url(str(best.display or "下载源"))
    speed = format_speed_amount(best.bytes_per_sec)
    speed_part = f"（约 {speed}）" if speed else ""
    return (
        f"将优先尝试首选源 {preferred_name}（测速未通过），"
        f"最快可用线路：{best_name}{speed_part}{suffix}"
    )


def _move_failed_origin(summary: SpeedtestSummary, failed_origin: str) -> SpeedtestSummary:
    if not failed_origin:
        return summary
    failed_origins = tuple(dict.fromkeys((*summary.failed_origins, failed_origin)))
    if failed_origin not in summary.origin_order:
        return replace(summary, failed_origins=failed_origins)
    new_order = tuple(item for item in summary.origin_order if item != failed_origin) + (
        failed_origin,
    )
    by_origin = {
        item.origin: (replace(item, reachable=False) if item.origin == failed_origin else item)
        for item in summary.origin_results
    }
    ordered_origin_results = tuple(
        by_origin[origin] for origin in new_order if origin in by_origin
    )
    reachable = [item for item in ordered_origin_results if item.reachable]
    rank = {origin: index for index, origin in enumerate(new_order)}
    updated_results = tuple(
        sorted(
            (
                replace(item, reachable=False) if item.origin == failed_origin else item
                for item in summary.results
            ),
            key=lambda item: rank.get(item.origin, len(rank)),
        )
    )
    best = next((item for item in updated_results if item.reachable), None)
    return replace(
        summary,
        results=updated_results,
        ordered_urls=tuple(item.url for item in updated_results),
        origin_order=new_order,
        origin_results=ordered_origin_results,
        best=best,
        all_failed=best is None,
        reachable_count=len(reachable),
        failed_origins=failed_origins,
    )


def record_source_failure(
    session_cache: MutableMapping[str, Any] | None,
    cache_key: str | None,
    failed_url: str,
) -> None:
    """Demote a source that failed mid-download for the rest of this install session."""
    if session_cache is None or not str(cache_key or "").strip():
        return
    key = str(cache_key).strip()
    entry = session_cache.get(key)
    if not isinstance(entry, SpeedtestSummary):
        return
    updated = _move_failed_origin(entry, source_origin_key(failed_url))
    session_cache[key] = updated


def _cache_hit_summary(
    cached: SpeedtestSummary,
    *,
    urls: list[str],
    displays: list[str],
    preferred_origins: set[str],
    callback: ProbeProgressCallback | None,
    effective_cache_key: str,
) -> SpeedtestSummary:
    rank = {origin: index for index, origin in enumerate(cached.origin_order)}
    outcomes = {item.origin: item for item in cached.origin_results}
    failed_origins = set(cached.failed_origins)
    fallback_rank = len(rank)
    indexed = list(enumerate(urls))

    def _sort_key(pair: tuple[int, str]) -> tuple[int, int]:
        origin = source_origin_key(pair[1])
        return (rank.get(origin, fallback_rank), pair[0])

    ordered = sorted(
        indexed,
        key=_sort_key,
    )
    results: list[SourceProbeResult] = []
    for original_index, url in ordered:
        origin = source_origin_key(url)
        display = displays[original_index]
        prior = outcomes.get(origin)
        if prior is not None:
            results.append(
                replace(
                    prior,
                    url=url,
                    display=display,
                    origin=origin,
                    reachable=bool(prior.reachable and origin not in failed_origins),
                )
            )
        else:
            results.append(
                SourceProbeResult(
                    url=url,
                    display=display,
                    reachable=False,
                    error="沿用已测速排序",
                    origin=origin,
                )
            )
    results = _rank_probe_results(results, preferred_origins - failed_origins)
    reachable = [item for item in results if item.reachable]
    all_failed = not reachable
    best = reachable[0] if reachable else None
    ordered_urls = tuple(item.url for item in results)
    origin_order: list[str] = []
    origin_results: list[SourceProbeResult] = []
    for item in results:
        origin = item.origin or source_origin_key(item.url)
        if origin and origin not in origin_order:
            origin_order.append(origin)
            origin_results.append(item)
    summary = replace(
        cached,
        results=tuple(results),
        ordered_urls=ordered_urls,
        best=best,
        probed=False,
        used_cache=True,
        all_failed=all_failed,
        elapsed_ms=0.0,
        total_count=len(urls),
        reachable_count=len(reachable),
        origin_order=tuple(origin_order),
        origin_results=tuple(origin_results),
        failed_origins=cached.failed_origins,
        effective_cache_key=effective_cache_key or cached.effective_cache_key,
    )
    head = results[0] if results else None
    if best is not None:
        if (
            head is not None
            and not head.reachable
            and head is not best
            and head.origin in preferred_origins
        ):
            message = _format_preferred_fallback_message(
                head, best, suffix="，继续下载…"
            )
        else:
            message = f"沿用已测速线路：{redact_source_url(best.display)}，继续下载…"
    else:
        message = PROBING_ALL_FAILED_ZH
    _emit_event(
        callback,
        SpeedtestEvent(
            event="cache_hit",
            total=len(urls),
            done=len(urls),
            reachable=best is not None and best.reachable,
            best_source=best.display if best is not None else "",
            best_speed_bps=summary.best_speed_bps,
            all_failed=summary.all_failed,
            used_cache=True,
            message_zh=message,
            percent=100,
        ),
    )
    return summary


def _shutdown_executor(
    executor: concurrent.futures.ThreadPoolExecutor,
    futures: Sequence[concurrent.futures.Future[SourceProbeResult | None]],
    *,
    abort_event: threading.Event,
    resources: _ActiveProbeResources,
) -> None:
    abort_event.set()
    resources.close_all()
    for future in futures:
        with contextlib.suppress(Exception):
            future.cancel()
    with contextlib.suppress(Exception):
        executor.shutdown(wait=False, cancel_futures=True)


def _collect_probe_future(
    future: concurrent.futures.Future[SourceProbeResult | None],
    futures: Sequence[concurrent.futures.Future[SourceProbeResult | None]],
    deduped: Sequence[str],
    displays: Sequence[str],
    collected: dict[int, SourceProbeResult],
) -> SourceProbeResult | None:
    try:
        index = futures.index(future)
    except ValueError:
        return None
    if index in collected:
        return None
    try:
        result = future.result(timeout=0)
    except Exception as exc:
        url = deduped[index]
        result = SourceProbeResult(
            url=url,
            display=displays[index],
            reachable=False,
            error=_safe_error_text(exc),
            origin=source_origin_key(url),
        )
    if result is None:
        return None
    collected[index] = result
    return result


def race_and_rank_sources(
    urls: Sequence[str],
    *,
    labels: Sequence[str] | Mapping[str, str] | None = None,
    preferred_urls: Sequence[str] | None = None,
    cancel_event: threading.Event | None = None,
    allow_insecure_http: bool = False,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    read_timeout: float = DEFAULT_READ_TIMEOUT,
    total_timeout: float = DEFAULT_TOTAL_TIMEOUT,
    sample_bytes: int = DEFAULT_SAMPLE_BYTES,
    max_workers: int | None = None,
    session_cache: MutableMapping[str, Any] | None = None,
    cache_key: str | None = None,
    progress_callback: ProbeProgressCallback | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    close_clients: bool = True,
) -> SpeedtestSummary:
    """Concurrently measure every candidate source and return them fastest-first.

    Contract highlights:
    - A single deduplicated candidate skips network probing completely and is
      returned unchanged (never adds hardcoded sources).
    - Only https sources are probed by default; plain HTTP (including an
      HTTPS->HTTP redirect) is rejected unless allow_insecure_http=True.
    - Redirect targets use the same private-host guard as downloads unless
      allow_insecure_http=True explicitly authorizes plain/local sources.
    - cancel_event aborts in-flight probes promptly and raises SpeedtestCancelled.
    - Every client produced by client_factory is treated as disposable and closed;
      use probe_client_factory_for_client() when adapting an injected transport.
    - session_cache + cache_key reuses the origin ranking within the same
      install session without touching disk; effective_cache_key reports the key.
    """
    # Legacy call-signature parameter; probe clients are always disposable now.
    del close_clients
    install_http_log_redaction_filter()
    raw_urls = [str(item or "").strip() for item in urls]
    deduped: list[str] = []
    for item in raw_urls:
        if item and item not in deduped:
            deduped.append(item)
    if not deduped:
        return SpeedtestSummary(effective_cache_key=str(cache_key or "").strip())

    label_map: dict[str, str] = {}
    if isinstance(labels, Mapping):
        label_map = {str(k): str(v) for k, v in labels.items()}
    elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        for index, item in enumerate(labels):
            if index < len(raw_urls):
                label_map[raw_urls[index]] = str(item or "")

    def _display_for(url: str) -> str:
        return friendly_source_display_name(url, label_map.get(url, ""))

    displays = [_display_for(url) for url in deduped]
    total = len(deduped)
    key = str(cache_key or "").strip()
    if not key:
        origins = sorted({source_origin_key(item) for item in deduped if source_origin_key(item)})
        if origins:
            key = "origins:" + "|".join(origins)
    if total == 1:
        only = deduped[0]
        result = SourceProbeResult(
            url=only,
            display=displays[0],
            reachable=False,
            skipped=True,
            origin=source_origin_key(only),
        )
        return SpeedtestSummary(
            results=(result,),
            ordered_urls=(only,),
            best=None,
            probed=False,
            used_cache=False,
            all_failed=False,
            elapsed_ms=0.0,
            total_count=1,
            reachable_count=0,
            origin_order=(result.origin,) if result.origin else (),
            origin_results=(result,),
            effective_cache_key=key,
        )

    if cancel_event is not None and cancel_event.is_set():
        raise SpeedtestCancelled("已取消测速下载源。")

    preferred_origins = {
        source_origin_key(item) for item in (preferred_urls or ()) if str(item or "").strip()
    }

    if session_cache is not None and key:
        cached = session_cache.get(key)
        if isinstance(cached, SpeedtestSummary) and cached.origin_order:
            return _cache_hit_summary(
                cached,
                urls=deduped,
                displays=displays,
                preferred_origins=preferred_origins,
                callback=progress_callback,
                effective_cache_key=key,
            )

    started_wall = time.monotonic()
    deadline = started_wall + max(0.05, float(total_timeout))
    abort_event = threading.Event()
    resources = _ActiveProbeResources()
    if client_factory is None:

        def client_factory() -> httpx.Client:  # type: ignore[misc]
            return httpx.Client(
                follow_redirects=False,
                timeout=_default_probe_timeout(connect_timeout, read_timeout),
            )

    def _on_probe_done(result: SourceProbeResult, done_count: int) -> None:
        message = format_probe_source_message(
            done_count,
            total,
            result.display,
            result.bytes_per_sec,
            reachable=result.reachable,
        )
        _emit_event(
            progress_callback,
            SpeedtestEvent(
                event="source_done",
                total=total,
                done=done_count,
                source=result.display,
                reachable=result.reachable,
                speed_bps=(
                    int(result.bytes_per_sec)
                    if result.bytes_per_sec and result.bytes_per_sec > 0
                    else None
                ),
                latency_ms=(
                    round(float(result.latency_ms), 3)
                    if result.latency_ms is not None
                    else None
                ),
                message_zh=message,
                percent=int(round(done_count * 100.0 / max(1, total))),
            ),
        )

    _emit_event(
        progress_callback,
        SpeedtestEvent(
            event="start",
            total=total,
            done=0,
            message_zh=PROBING_STAGE_TITLE_ZH,
        ),
    )

    workers = max(1, min(total, int(max_workers) if max_workers else total))
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="openvts-srcspeed",
    )
    futures: list[concurrent.futures.Future[SourceProbeResult | None]] = []
    try:
        for index, url in enumerate(deduped):
            futures.append(
                executor.submit(
                    _probe_one_source,
                    url,
                    display=displays[index],
                    allow_insecure_http=allow_insecure_http,
                    sample_bytes=max(1, int(sample_bytes)),
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    deadline=deadline,
                    abort_event=abort_event,
                    client_factory=client_factory,
                    resources=resources,
                )
            )
        pending = set(futures)
        collected: dict[int, SourceProbeResult] = {}
        completed_count = 0
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                _shutdown_executor(
                    executor,
                    futures,
                    abort_event=abort_event,
                    resources=resources,
                )
                raise SpeedtestCancelled("已取消测速下载源。")
            now = time.monotonic()
            if now >= deadline:
                break
            wait_for = min(0.05, max(0.0, deadline - now))
            done, pending = concurrent.futures.wait(
                pending,
                timeout=wait_for,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                if cancel_event is not None and cancel_event.is_set():
                    break
                result = _collect_probe_future(future, futures, deduped, displays, collected)
                if result is not None:
                    completed_count += 1
                    _on_probe_done(result, completed_count)
        if cancel_event is not None and cancel_event.is_set():
            _shutdown_executor(
                executor,
                futures,
                abort_event=abort_event,
                resources=resources,
            )
            raise SpeedtestCancelled("已取消测速下载源。")
        if pending:
            # Soft deadline reached: stop leftover probes/connections promptly;
            # they are recorded as timeout fallbacks below.
            resources.close_all()
            settle_end = time.monotonic() + 0.2
            while pending and time.monotonic() < settle_end:
                if cancel_event is not None and cancel_event.is_set():
                    break
                settled, pending = concurrent.futures.wait(
                    pending,
                    timeout=max(0.01, min(0.03, settle_end - time.monotonic())),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in settled:
                    result = _collect_probe_future(
                        future, futures, deduped, displays, collected
                    )
                    if result is not None:
                        completed_count += 1
                        _on_probe_done(result, completed_count)

        for index, future in enumerate(futures):
            if index in collected:
                continue
            if future.done() and not future.cancelled():
                result = _collect_probe_future(future, futures, deduped, displays, collected)
                if result is not None:
                    completed_count += 1
                    _on_probe_done(result, completed_count)
                continue
            if cancel_event is not None and cancel_event.is_set():
                _shutdown_executor(
                    executor,
                    futures,
                    abort_event=abort_event,
                    resources=resources,
                )
                raise SpeedtestCancelled("已取消测速下载源。")
            url = deduped[index]
            collected[index] = SourceProbeResult(
                url=url,
                display=displays[index],
                reachable=False,
                error="测速超时",
                origin=source_origin_key(url),
            )
            completed_count += 1
            _on_probe_done(collected[index], completed_count)
    finally:
        resources.close_all()
        with contextlib.suppress(Exception):
            executor.shutdown(wait=False, cancel_futures=True)

    ordered_results = [collected[i] for i in range(total) if i in collected]
    ranked = _rank_probe_results(ordered_results, preferred_origins)
    if cancel_event is not None and cancel_event.is_set():
        raise SpeedtestCancelled("已取消测速下载源。")
    reachable_count = sum(1 for item in ranked if item.reachable)
    best = next((item for item in ranked if item.reachable), None)
    all_failed = best is None
    origin_order: list[str] = []
    origin_results: list[SourceProbeResult] = []
    for item in ranked:
        origin = item.origin or source_origin_key(item.url)
        if origin and origin not in origin_order:
            origin_order.append(origin)
            origin_results.append(item)
    elapsed_ms = (time.monotonic() - started_wall) * 1000.0
    head = ranked[0] if ranked else None
    if all_failed or best is None:
        message = PROBING_ALL_FAILED_ZH
    elif head is not None and not head.reachable and head is not best:
        message = _format_preferred_fallback_message(head, best, suffix="，开始下载…")
    else:
        message = format_probe_best_message(best.display, best.bytes_per_sec)
    summary = SpeedtestSummary(
        results=tuple(ranked),
        ordered_urls=tuple(item.url for item in ranked),
        best=best,
        probed=True,
        used_cache=False,
        all_failed=all_failed,
        elapsed_ms=elapsed_ms,
        total_count=total,
        reachable_count=reachable_count,
        origin_order=tuple(origin_order),
        origin_results=tuple(origin_results),
        effective_cache_key=key,
    )
    if session_cache is not None and key:
        session_cache[key] = summary
    _emit_event(
        progress_callback,
        SpeedtestEvent(
            event="complete",
            total=total,
            done=total,
            reachable=best is not None and best.reachable,
            best_source=best.display if best is not None else "",
            best_speed_bps=summary.best_speed_bps,
            all_failed=all_failed,
            used_cache=False,
            message_zh=message,
            percent=100,
        ),
    )
    return summary


__all__ = [
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_MAX_REDIRECTS",
    "DEFAULT_READ_TIMEOUT",
    "DEFAULT_SAMPLE_BYTES",
    "DEFAULT_TOTAL_TIMEOUT",
    "SpeedtestCancelled",
    "SpeedtestEvent",
    "SpeedtestSummary",
    "SourceProbeResult",
    "probe_client_factory_for_client",
    "race_and_rank_sources",
    "record_source_failure",
    "source_origin_key",
]

