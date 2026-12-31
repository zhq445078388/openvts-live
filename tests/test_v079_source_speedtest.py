"""Offline tests for concurrent download-source speedtesting and visible probing stages."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest

from openvts_live.storage import cosyvoice3_assets as c3
from openvts_live.storage import gpt_sovits_installer as gsi
from openvts_live.storage import indextts25_assets as i25
from openvts_live.storage import model_downloader as md
from openvts_live.storage import resumable_download as rdl
from openvts_live.storage import source_speedtest as sst
from openvts_live.storage.download_sources import (
    PROBING_ALL_FAILED_ZH,
    PROBING_STAGE_TITLE_ZH,
    STAGE_PROBING,
    InstallProgressSnapshot,
    friendly_source_display_name,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tar_bz2(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        for name, payload in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


class _SpeedServer:
    """Tiny local HTTP server with fast / slow / hanging endpoints."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, float]] = []
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.modes: dict[str, str] = {}
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                rng = self.headers.get("Range", "")
                with owner._lock:
                    owner.requests.append((path, rng, time.monotonic()))
                mode = owner.modes.get(path, "missing")
                try:
                    if mode == "hang":
                        owner.stop_event.wait(3.0)
                        self.send_response(503)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if mode == "fast":
                        body = b"F" * 131072
                        self.send_response(206)
                        self.send_header("Content-Range", "bytes 0-131071/262144")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        self.wfile.flush()
                        return
                    if mode == "slow":
                        self.send_response(206)
                        self.send_header("Content-Range", "bytes 0-131071/262144")
                        self.send_header("Content-Length", "131072")
                        self.end_headers()
                        chunk = b"S" * 1024
                        for _ in range(128):
                            if owner.stop_event.is_set():
                                return
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            time.sleep(0.05)
                        return
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def configure(self, **modes: str) -> None:
        self.modes.update(modes)

    def close(self) -> None:
        self.stop_event.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=1.0)


class _SlowHeaderServer:
    """Local server that drips response headers slowly and tracks live handlers."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, float]] = []
        self.active = 0
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                rng = self.headers.get("Range", "")
                self.close_connection = True
                with owner._lock:
                    owner.requests.append((path, rng, time.monotonic()))
                    owner.active += 1
                try:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                    self.wfile.flush()
                    for _ in range(200):
                        if owner.stop_event.is_set():
                            return
                        self.wfile.write(b"a")
                        self.wfile.flush()
                        time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                finally:
                    with owner._lock:
                        owner.active -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop_event.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=1.0)


def _wait_until(predicate: Any, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _live_speedtest_threads() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("openvts-srcspeed") and thread.is_alive()
    ]


def _pump_qt_until(app: Any, predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class _SlowProbeStream(httpx.SyncByteStream):
    def __init__(self, chunks: int = 16, chunk_bytes: int = 8192, delay: float = 0.02) -> None:
        self._chunks = chunks
        self._chunk_bytes = chunk_bytes
        self._delay = delay

    def __iter__(self):
        for _ in range(self._chunks):
            yield b"s" * self._chunk_bytes
            time.sleep(self._delay)


class _CloseSensitiveTransport(httpx.BaseTransport):
    """Caller-owned custom transport that breaks after being closed."""

    def __init__(self, handler: Any) -> None:
        self._inner = httpx.MockTransport(handler)
        self.close_calls = 0
        self.closed = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.closed:
            raise httpx.ReadError("transport closed", request=request)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


def _probe_handler(
    payload: bytes,
    *,
    slow_host: str = "slow.example",
    fast_host: str = "fast.example",
) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            if host == slow_host:
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            if host == fast_host:
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    content=b"f" * 131072,
                )
            return httpx.Response(503)
        if host == fast_host:
            return httpx.Response(
                200,
                content=payload,
                headers={"content-length": str(len(payload))},
            )
        return httpx.Response(503)

    return handler


# ---------------------------------------------------------------------------
# 1. Core concurrent racing & ranking
# ---------------------------------------------------------------------------


def test_race_and_rank_sources_is_concurrent_and_chooses_fastest() -> None:
    server = _SpeedServer()
    try:
        server.configure(**{"/hang": "hang", "/slow": "slow", "/fast": "fast"})
        url_hang = server.base + "/hang?token=hangsecret"
        url_slow = server.base + "/slow?token=slowsecret"
        url_fast = server.base + "/fast?token=fastsecret"
        events: list[dict[str, Any]] = []
        started = time.monotonic()
        summary = sst.race_and_rank_sources(
            [url_hang, url_slow, url_fast],
            allow_insecure_http=True,
            connect_timeout=0.8,
            read_timeout=0.9,
            total_timeout=1.8,
            sample_bytes=128 * 1024,
            progress_callback=events.append,
        )
        elapsed = time.monotonic() - started
        request_times = [ts for _path, _rng, ts in server.requests]
        assert len(server.requests) == 3
    finally:
        server.close()

    assert summary.probed is True
    assert summary.best is not None and summary.best.url == url_fast
    assert summary.ordered_urls[0] == url_fast
    assert summary.ordered_urls[1] == url_slow
    assert summary.ordered_urls[2] == url_hang
    fast_result, slow_result, hang_result = summary.results
    assert fast_result.reachable and slow_result.reachable
    assert slow_result.bytes_per_sec is not None and fast_result.bytes_per_sec is not None
    assert fast_result.bytes_per_sec > slow_result.bytes_per_sec * 10
    assert fast_result.latency_ms is not None and fast_result.latency_ms >= 0
    assert hang_result.reachable is False
    # Concurrent: far shorter than the 3 s hang + 6 s slow serial sum, and all
    # three probes started together instead of waiting on one another.
    assert elapsed < 2.8
    assert max(request_times) - min(request_times) < 0.5

    names = [event["event"] for event in events]
    assert names[0] == "start" and names[-1] == "complete"
    assert names.count("source_done") == 3
    assert any(
        event["event"] == "source_done"
        and str(event["message_zh"]).startswith("正在测速（")
        for event in events
    )
    complete = events[-1]
    assert complete["stage"] == STAGE_PROBING
    assert complete["best_speed_bps"] and complete["best_speed_bps"] > 0
    assert str(complete["message_zh"]).startswith("已选最快源：")
    blob = repr(summary) + repr(events)
    assert "hangsecret" not in blob and "slowsecret" not in blob and "fastsecret" not in blob


def test_ranking_prefers_throughput_and_uses_latency_for_ties_and_tiny_samples() -> None:
    def probe(
        url: str,
        *,
        reachable: bool = True,
        bps: float | None = None,
        latency_ms: float | None = None,
        bytes_read: int = 131072,
    ) -> sst.SourceProbeResult:
        return sst.SourceProbeResult(
            url=url,
            display=sst.source_origin_key(url).split("://", 1)[-1],
            reachable=reachable,
            bytes_per_sec=bps,
            latency_ms=latency_ms,
            bytes_read=bytes_read,
            origin=sst.source_origin_key(url),
        )

    a_slower_low_latency = probe("https://a.example/f", bps=2_000_000, latency_ms=10)
    b_faster_high_latency = probe("https://b.example/f", bps=2_100_000, latency_ms=90)
    c_slow = probe("https://c.example/f", bps=20_000, latency_ms=1)
    d_dead = probe("https://d.example/f", reachable=False)
    ranked = sst._rank_probe_results(
        [a_slower_low_latency, b_faster_high_latency, c_slow, d_dead]
    )
    # Speeds within 15% -> lower TTFB wins; obvious throughput still beats slow proxies.
    assert [item.url for item in ranked] == [
        "https://a.example/f",
        "https://b.example/f",
        "https://c.example/f",
        "https://d.example/f",
    ]

    tiny_fast_latency = probe(
        "https://tiny-b.example/f", bps=10_000, latency_ms=5, bytes_read=512
    )
    tiny_slow_latency = probe(
        "https://tiny-a.example/f", bps=500_000, latency_ms=80, bytes_read=512
    )
    tiny_ranked = sst._rank_probe_results([tiny_slow_latency, tiny_fast_latency])
    assert tiny_ranked[0].url == "https://tiny-b.example/f"


def test_single_candidate_and_custom_source_skip_probing(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    def _no_client() -> httpx.Client:
        raise AssertionError("single-candidate speedtest must not open a client")

    summary = sst.race_and_rank_sources(
        ["https://custom.example/file.bin?token=secret"],
        progress_callback=events.append,
        client_factory=_no_client,
    )
    assert summary.probed is False
    assert summary.ordered_urls == ("https://custom.example/file.bin?token=secret",)
    assert summary.results[0].skipped is True
    assert events == []

    payload = b"single-custom-payload"
    calls: list[str] = []
    progress: list[tuple[Any, ...]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    src, _size, digest = rdl.download_file_resumable(
        ["https://custom.example/file.bin"],
        tmp_path / "custom.bin",
        label="custom.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        progress_callback=lambda *args: progress.append(args),
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == "https://custom.example/file.bin"
    assert digest == _sha(payload)
    assert calls == ["https://custom.example/file.bin"]
    assert all(item[0] == "custom.bin" for item in progress)


def test_model_downloader_custom_mirror_keeps_user_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = md.ModelBundle(
        bundle_id="custom-bundle",
        kind="vad",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="custom.onnx",
        archive=False,
        archive_size=4,
        required_groups=(("custom.onnx",),),
        sha256=_sha(b"data"),
        hf_repo=None,
    )
    monkeypatch.setenv("OPENVTS_GITHUB_MIRROR", "https://custom-mirror.example/")
    monkeypatch.setattr(md, "CN_GITHUB_MIRROR_PREFIXES", ("https://default-proxy.example/",))

    def no_probe(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"custom source should not be re-ranked: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(no_probe)) as client:
        sources = md._build_source_candidates(bundle, "auto", client=client)
    assert sources[0].url.startswith("https://custom-mirror.example/")
    assert sources[1].url.startswith("https://github.com/")
    assert len(sources) == 2


# ---------------------------------------------------------------------------
# 2. Security: HTTPS downgrade & credential redaction
# ---------------------------------------------------------------------------


def test_https_downgrade_rejected_and_explicit_internal_http_allowed(
    tmp_path: Path,
) -> None:
    requests: list[str] = []

    def probe_redirect_handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.host == "secure.example":
            return httpx.Response(302, headers={"location": "http://downgrade.example/file.bin"})
        return httpx.Response(503)

    summary = sst.race_and_rank_sources(
        ["https://secure.example/file.bin", "https://dead.example/file.bin"],
        allow_insecure_http=False,
        progress_callback=None,
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(probe_redirect_handler)
        ),
    )
    assert summary.all_failed is True
    assert summary.ordered_urls[0] == "https://secure.example/file.bin"
    assert requests and all("downgrade.example" not in url for url in requests)

    def http_ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            206,
            headers={"content-range": "bytes 0-0/1"},
            content=b"x",
        )

    allowed = sst.race_and_rank_sources(
        ["http://intranet.example/a", "http://intranet2.example/b"],
        allow_insecure_http=True,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(http_ok_handler)),
    )
    assert allowed.reachable_count == 2
    assert allowed.all_failed is False

    # Plain HTTP is refused outright without the explicit opt-in.
    blocked = sst.race_and_rank_sources(
        ["http://intranet.example/a", "http://intranet2.example/b"],
        allow_insecure_http=False,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(http_ok_handler)),
    )
    assert blocked.all_failed is True

    payload = b"downgrade-test-payload"
    expected_sha = _sha(payload)

    def download_handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.host == "secure.example":
            return httpx.Response(
                302, headers={"location": "http://downgrade.example/file.bin"}
            )
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    with pytest.raises(rdl.ResumableDownloadError):
        rdl.download_file_resumable(
            ["https://secure.example/file.bin"],
            tmp_path / "rejected.bin",
            label="rejected.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            allow_insecure_http=False,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(download_handler),
                follow_redirects=True,
            ),
        )
    assert not (tmp_path / "rejected.bin").exists()

    src, _size, digest = rdl.download_file_resumable(
        ["https://secure.example/file.bin"],
        tmp_path / "allowed.bin",
        label="allowed.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        allow_insecure_http=True,
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(download_handler),
            follow_redirects=True,
        ),
    )
    assert src == "https://secure.example/file.bin"
    assert digest == expected_sha


def test_probe_outputs_redact_credentials_and_query_tokens() -> None:
    secrets = ("user:pass", "supersecret", "apisecret", "api_key", "leakme")
    events: list[dict[str, Any]] = []

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            206,
            headers={"content-range": "bytes 0-0/1"},
            content=b"x",
        )

    urls = [
        "https://user:pass@alpha.example/file.bin?token=supersecret",
        "https://beta.example/file.bin?api_key=apisecret",
    ]
    summary = sst.race_and_rank_sources(
        urls,
        progress_callback=events.append,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    blob = repr(summary) + repr(events)
    for secret in secrets[:4]:
        assert secret not in blob
    assert {item.display for item in summary.results} == {"alpha.example", "beta.example"}
    assert (
        friendly_source_display_name(
            "https://mirror.example", "https://u:p@label.example/?token=supersecret"
        )
        == "https://label.example/"
    )
    assert "supersecret" not in friendly_source_display_name(
        None, "https://u:p@label.example/?token=supersecret"
    )

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError("network boom https://alpha.example/file?token=leakme")

    failed = sst.race_and_rank_sources(
        ["https://alpha.example/a", "https://beta.example/b"],
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(failing_handler)
        ),
    )
    assert "leakme" not in repr(failed)
    assert all("leakme" not in item.error for item in failed.results)


# ---------------------------------------------------------------------------
# 3. Immediate cancellation
# ---------------------------------------------------------------------------


def test_cancel_event_aborts_probe_quickly() -> None:
    server = _SpeedServer()
    try:
        server.configure(**{"/hang": "hang", "/fast": "fast"})
        cancel_event = threading.Event()
        outcome: dict[str, Any] = {}

        def _run() -> None:
            try:
                sst.race_and_rank_sources(
                    [server.base + "/hang", server.base + "/fast"],
                    allow_insecure_http=True,
                    cancel_event=cancel_event,
                    connect_timeout=1.0,
                    read_timeout=5.0,
                    total_timeout=6.0,
                )
            except Exception as exc:  # noqa: BLE001
                outcome["exc"] = exc

        started = time.monotonic()
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        wait_until = time.monotonic() + 1.0
        while (
            time.monotonic() < wait_until
            and not any(path == "/hang" for path, _rng, _ts in server.requests)
        ):
            time.sleep(0.01)
        cancel_event.set()
        worker.join(timeout=1.5)
        elapsed = time.monotonic() - started
    finally:
        server.close()

    assert not worker.is_alive()
    assert isinstance(outcome.get("exc"), sst.SpeedtestCancelled)
    assert elapsed < 1.2


def test_resumable_download_cancel_during_probe_never_starts_download(
    tmp_path: Path,
) -> None:
    server = _SpeedServer()
    try:
        server.configure(**{"/hang": "hang", "/fast": "fast"})
        cancel_event = threading.Event()

        def _trigger_cancel() -> None:
            wait_until = time.monotonic() + 1.0
            while (
                time.monotonic() < wait_until
                and not any(path == "/hang" for path, _rng, _ts in server.requests)
            ):
                time.sleep(0.01)
            cancel_event.set()

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        started = time.monotonic()
        with pytest.raises(rdl.ResumableDownloadCancelled):
            rdl.download_file_resumable(
                [server.base + "/hang", server.base + "/fast"],
                tmp_path / "cancelled.bin",
                label="cancelled.bin",
                expected_size=None,
                expected_sha256="",
                allow_insecure_http=True,
                cancel_event=cancel_event,
                speedtest_read_timeout=5.0,
                speedtest_total_timeout=6.0,
            )
        elapsed = time.monotonic() - started
        requests = list(server.requests)
    finally:
        server.close()

    assert elapsed < 1.5
    assert requests
    assert all(rng == "bytes=0-131071" for _path, rng, _ts in requests)
    assert not (tmp_path / "cancelled.bin").exists()
    assert not rdl.partial_file_path(tmp_path / "cancelled.bin").exists()


# ---------------------------------------------------------------------------
# 4. Session cache & GPT-SoVITS weights / code zip reuse
# ---------------------------------------------------------------------------


def test_gpt_sovits_session_cache_probes_once_for_six_weights_and_separately_for_code(
    tmp_path: Path,
) -> None:
    payload = b"gpt-sovits-weight-payload"
    expected_sha = _sha(payload)
    probes: list[str] = []
    events: list[dict[str, Any]] = []

    def weights_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            probes.append(host)
            if host == "slow.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"f" * 131072,
            )
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    cache: dict[str, Any] = {}
    with httpx.Client(transport=httpx.MockTransport(weights_handler)) as client:
        for index in range(6):
            dest = tmp_path / f"weight-{index}.bin"
            info = gsi.download_file_resumable(
                [f"https://slow.example/{dest.name}", f"https://fast.example/{dest.name}"],
                dest,
                expected_size=len(payload),
                expected_sha256=expected_sha,
                client=client,
                progress_cb=events.append,
                session_cache=cache,
                speedtest_cache_key="gpt_sovits_hf",
                max_workers=1,
                retries_per_source=1,
            )
            assert "fast.example" in str(info["source_url"])
            assert dest.read_bytes() == payload

    assert len(probes) == 2
    assert set(probes) == {"slow.example", "fast.example"}
    probing_events = [item for item in events if item.get("stage") == STAGE_PROBING]
    assert len(probing_events) == 4  # start + 2 sources + complete, only on first file
    assert probing_events[0]["message_zh"] == PROBING_STAGE_TITLE_ZH
    assert any(
        str(item.get("message_zh", "")).startswith("已选最快源：")
        and "fast.example" in str(item.get("message_zh", ""))
        for item in probing_events
    )

    # GitHub source zip gets its own speedtest round (slow proxy eliminated).
    gh_probes: list[str] = []
    gh_events: list[dict[str, Any]] = []

    def github_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            gh_probes.append(host)
            if host == "gh-proxy.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"g" * 131072,
            )
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    with httpx.Client(transport=httpx.MockTransport(github_handler)) as client:
        code_info = gsi.download_file_resumable(
            ["https://gh-proxy.example/source.zip", "https://github.example/source.zip"],
            tmp_path / "source.zip",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            client=client,
            progress_cb=gh_events.append,
            session_cache={},
            speedtest_cache_key="gpt_sovits_github",
            max_workers=1,
            retries_per_source=1,
        )
    assert "github.example" in str(code_info["source_url"])
    assert set(gh_probes) == {"gh-proxy.example", "github.example"}
    gh_probe_events = [item for item in gh_events if item.get("stage") == STAGE_PROBING]
    assert gh_probe_events and any(
        str(item.get("message_zh", "")).startswith("已选最快源：") for item in gh_probe_events
    )


def test_session_cache_reuses_order_and_preferred_custom_source_stays_first() -> None:
    handler = _probe_handler(b"unused")
    cache: dict[str, Any] = {}
    first = sst.race_and_rank_sources(
        ["https://slow.example/a", "https://fast.example/a"],
        session_cache=cache,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert first.ordered_urls[0] == "https://fast.example/a"

    def _no_probe() -> httpx.Client:
        raise AssertionError("cache hit must not open probe connections")

    second = sst.race_and_rank_sources(
        ["https://slow.example/b", "https://fast.example/b"],
        session_cache=cache,
        client_factory=_no_probe,
    )
    assert second.used_cache is True
    assert second.ordered_urls[0] == "https://fast.example/b"
    assert second.best is not None and second.best.url == "https://fast.example/b"

    preferred = sst.race_and_rank_sources(
        ["https://slow.example/c", "https://fast.example/c"],
        preferred_urls=["https://slow.example/c"],
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert preferred.ordered_urls[0] == "https://slow.example/c"


def test_gpt_sovits_session_preference_demotes_failed_fastest_source(
    tmp_path: Path,
) -> None:
    payload = b"gpt-sovits-failover-payload"
    expected_sha = _sha(payload)
    probe_hosts: list[str] = []
    full_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            probe_hosts.append(host)
            if host == "backup.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"p" * 131072,
            )
        full_hosts.append(host)
        if host == "primary.example":
            return httpx.Response(503)
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    cache: dict[str, Any] = {}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = gsi.download_file_resumable(
            ["https://backup.example/a.bin", "https://primary.example/a.bin"],
            tmp_path / "a.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            client=client,
            session_cache=cache,
            speedtest_cache_key="hf",
            max_workers=1,
            retries_per_source=1,
        )
        assert "backup.example" in str(first["source_url"])
        assert full_hosts == ["primary.example", "backup.example"]
        second = gsi.download_file_resumable(
            ["https://backup.example/b.bin", "https://primary.example/b.bin"],
            tmp_path / "b.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            client=client,
            session_cache=cache,
            speedtest_cache_key="hf",
            max_workers=1,
            retries_per_source=1,
        )
        assert "backup.example" in str(second["source_url"])

    assert full_hosts == ["primary.example", "backup.example", "backup.example"]
    assert len(probe_hosts) == 2


# ---------------------------------------------------------------------------
# 5. All download entries emit the probing stage before downloading
# ---------------------------------------------------------------------------


def test_resumable_download_emits_probing_stage_and_uses_fastest(
    tmp_path: Path,
) -> None:
    payload = b"z" * (200 * 1024)
    expected_sha = _sha(payload)
    events: list[tuple[Any, ...]] = []
    handler = _probe_handler(payload)
    src, size, digest = rdl.download_file_resumable(
        ["https://slow.example/model.bin", "https://fast.example/model.bin"],
        tmp_path / "model.bin",
        label="model.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        progress_callback=lambda *args: events.append(args),
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == "https://fast.example/model.bin"
    assert size == len(payload) and digest == expected_sha
    probe_events = [item for item in events if item[0] == STAGE_PROBING]
    assert probe_events
    assert probe_events[0][3] == PROBING_STAGE_TITLE_ZH
    assert any(str(item[3]).startswith("正在测速（") for item in probe_events)
    assert any(
        str(item[3]).startswith("已选最快源：") and "fast.example" in str(item[3])
        for item in probe_events
    )
    first_download = next(
        index for index, item in enumerate(events) if item[0] == "model.bin"
    )
    last_probe = max(
        index for index, item in enumerate(events) if item[0] == STAGE_PROBING
    )
    assert last_probe < first_download


def test_all_failed_probe_reports_honest_message_and_falls_back_in_order(
    tmp_path: Path,
) -> None:
    payload = b"fallback-payload"
    events: list[tuple[Any, ...]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            return httpx.Response(503)
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    src, _size, digest = rdl.download_file_resumable(
        ["https://first.example/model.bin", "https://second.example/model.bin"],
        tmp_path / "model.bin",
        label="model.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        progress_callback=lambda *args: events.append(args),
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == "https://first.example/model.bin"
    assert digest == _sha(payload)
    probe_events = [item for item in events if item[0] == STAGE_PROBING]
    assert probe_events
    assert probe_events[-1][3] == PROBING_ALL_FAILED_ZH
    first_download = next(
        index for index, item in enumerate(events) if item[0] == "model.bin"
    )
    assert max(index for index, item in enumerate(events) if item[0] == STAGE_PROBING) < (
        first_download
    )


def test_model_downloader_auto_races_sources_and_emits_probing_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_tar_bz2(
        {
            "sv-test/model.int8.onnx": b"SENSEVOICE-MODEL",
            "sv-test/tokens.txt": b"sv-tokens",
        }
    )
    silero_payload = b"SILERO-VAD-PAYLOAD"
    sensevoice = md.ModelBundle(
        bundle_id="sensevoice",
        kind="stt",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="sensevoice-test.tar.bz2",
        archive=True,
        archive_size=len(archive),
        required_groups=(("model.int8.onnx", "model.onnx"), ("tokens.txt",)),
        sha256=_sha(archive),
        hf_repo=None,
    )
    silero = md.ModelBundle(
        bundle_id="silero_vad",
        kind="vad",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="silero_vad.onnx",
        archive=False,
        archive_size=len(silero_payload),
        required_groups=(("silero_vad.onnx",),),
        sha256=_sha(silero_payload),
        hf_repo=None,
    )
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.setattr(md, "SENSEVOICE_BUNDLE", sensevoice)
    monkeypatch.setattr(md, "SILERO_BUNDLE", silero)
    monkeypatch.setattr(md, "VOICE_BUNDLES", (sensevoice, silero))
    monkeypatch.setattr(md, "BUNDLES_BY_ID", {"sensevoice": sensevoice, "silero_vad": silero})
    monkeypatch.setattr(
        md, "GITHUB_RELEASE_BASE", "https://official.test/releases/download"
    )
    monkeypatch.setattr(md, "CN_GITHUB_MIRROR_PREFIXES", ("https://fast-proxy.test/",))

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        rng = request.headers.get("range", "")
        calls.append((url, rng))
        host = request.url.host
        if host == "official.test":
            if rng == "bytes=0-131071":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            return httpx.Response(503)
        if host == "fast-proxy.test":
            if rng == "bytes=0-131071":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    content=b"p" * 131072,
                )
            if url.endswith(".tar.bz2"):
                return httpx.Response(
                    200, content=archive, headers={"content-length": str(len(archive))}
                )
            return httpx.Response(
                200,
                content=silero_payload,
                headers={"content-length": str(len(silero_payload))},
            )
        return httpx.Response(404)

    events: list[tuple[str, str, int, int, str]] = []
    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=tmp_path / "stt",
        only="stt",
        mirror_mode="auto",
        probe_tts=False,
        progress_callback=lambda *args: events.append(args),
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] is True
    assert set(report["downloaded"]) == {"sensevoice", "silero_vad"}
    assert (tmp_path / "stt" / "model.int8.onnx").read_bytes() == b"SENSEVOICE-MODEL"
    assert (tmp_path / "stt" / "silero_vad.onnx").read_bytes() == silero_payload

    stages = [event[4] for event in events]
    assert STAGE_PROBING in stages
    assert stages.index(STAGE_PROBING) < stages.index("downloading")
    probe_events = [event for event in events if event[4] == STAGE_PROBING]
    assert any(event[2] > 0 for event in probe_events)

    # Only the fast proxy was used for actual artifact bytes (slow official skipped).
    full_downloads = [
        url
        for url, rng in calls
        if rng not in ("bytes=0-131071", "bytes=0-0")
        and ("silero_vad.onnx" in url or url.endswith(".tar.bz2"))
    ]
    assert full_downloads
    assert all("fast-proxy.test" in url for url in full_downloads)


def test_cosyvoice3_and_indextts25_download_helpers_emit_probing_stage(
    tmp_path: Path,
) -> None:
    payload = b"cosy-index-payload" * 16
    expected_sha = _sha(payload)
    handler = _probe_handler(payload)
    urls = ["https://slow.example/artifact.bin", "https://fast.example/artifact.bin"]

    for label, helper, extra in (
        (
            "cosyvoice3",
            c3._download_with_progress,
            {"verify_hashes": True},
        ),
        (
            "indextts25",
            i25._download_with_progress,
            {"verify_hashes": True, "require_sha256": False},
        ),
    ):
        progress: list[tuple[Any, ...]] = []
        dest = tmp_path / f"{label}.bin"
        src, size, digest = helper(
            urls,
            dest,
            label=f"{label}.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            cancel_event=None,
            progress_callback=lambda *args, bucket=progress: bucket.append(args),
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
            **extra,
        )
        assert src == "https://fast.example/artifact.bin"
        assert size == len(payload) and digest == expected_sha
        probe_events = [item for item in progress if item[0] == STAGE_PROBING]
        assert probe_events, f"{label} did not emit probing progress"
        assert any(
            str(item[3]).startswith("已选最快源：") and "fast.example" in str(item[3])
            for item in probe_events
        )
        first_download = next(
            index for index, item in enumerate(progress) if item[0] == f"{label}.bin"
        )
        last_probe = max(
            index for index, item in enumerate(progress) if item[0] == STAGE_PROBING
        )
        assert last_probe < first_download


# ---------------------------------------------------------------------------
# 6. Offscreen Qt UI: visible probing stage, fastest-source summary & cancel
# ---------------------------------------------------------------------------


def _qt_app() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class _FakeInstallWorker:
    def __init__(self, **kwargs: Any) -> None:
        from PySide6.QtCore import QObject, Signal

        class _QWorker(QObject):
            progress = Signal(int, str)
            progress_detail = Signal(object)
            completed = Signal(object)
            finished = Signal()

        self._impl = _QWorker()
        self.progress = self._impl.progress
        self.progress_detail = self._impl.progress_detail
        self.completed = self._impl.completed
        self.finished = self._impl.finished
        self.kwargs = dict(kwargs)
        self.started = False
        self.cancelled = False
        self.done = False

    def start(self) -> None:
        self.started = True

    def request_cancel(self) -> None:
        self.cancelled = True

    def isRunning(self) -> bool:  # noqa: N802
        return self.started and not self.done

    def wait(self, _timeout_ms: int = -1) -> bool:
        self.done = True
        return True

    def finish(self, report: dict[str, Any]) -> None:
        self.done = True
        self.completed.emit(report)
        self.finished.emit()


def _make_dialog(tmp_path: Path, factory: Any) -> Any:
    data_root = tmp_path / "data"
    runtime_dir = data_root / "tts_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    from openvts_live.ui.widgets import voice_install_dialog as vid_mod

    return vid_mod.VoiceInstallProgressDialog(
        tier="low",
        runtime_dir=str(runtime_dir),
        data_root=data_root,
        worker_factory=factory,
    )


def test_voice_install_dialog_shows_probing_stage_summary_download_and_cancel(
    tmp_path: Path,
) -> None:
    app = _qt_app()
    from openvts_live.ui.widgets.voice_install_dialog import friendly_install_stage_text

    assert friendly_install_stage_text("probing_sources") == PROBING_STAGE_TITLE_ZH
    assert friendly_install_stage_text(STAGE_PROBING) == PROBING_STAGE_TITLE_ZH

    created: list[_FakeInstallWorker] = []

    def factory(**kwargs: Any) -> _FakeInstallWorker:
        worker = _FakeInstallWorker(**kwargs)
        created.append(worker)
        return worker

    dialog = _make_dialog(tmp_path, factory)
    try:
        dialog.start_install()
        assert len(created) == 1
        worker = created[0]

        # 1) Visible probing phase with per-source detail line.
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage=STAGE_PROBING,
                probing_done=1,
                probing_total=3,
                probing_detail="正在测速（1/3）：hf-mirror.com 12.4 MB/s",
                busy=True,
            )
        )
        app.processEvents()
        assert PROBING_STAGE_TITLE_ZH in dialog.status_label.text()
        assert "正在测速（1/3）：hf-mirror.com 12.4 MB/s" in dialog.probe_detail_label.text()
        assert "正在测速（1/3）：hf-mirror.com 12.4 MB/s" in dialog.package_label.text()
        assert dialog.probe_detail_label.isHidden() is False
        assert dialog.progress_bar.maximum() == 3
        assert dialog.progress_bar.value() == 1

        # 2) Fastest-source summary shown before normal download progress.
        summary_text = "已选最快源：hf-mirror.com（约 12.4 MB/s），开始下载…"
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage=summary_text,
                probing_done=3,
                probing_total=3,
                probing_detail=summary_text,
                speed_bps=12_400_000,
                actual_source="hf-mirror.com",
                busy=True,
            )
        )
        app.processEvents()
        assert "已选最快源：hf-mirror.com（约 12.4 MB/s）" in dialog.status_label.text()
        assert "已选最快源：hf-mirror.com" in dialog.probe_detail_label.text()
        assert dialog.progress_bar.maximum() == 100

        # 3) Smooth transition to normal download progress with redacted actual source.
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage="正在下载 model.bin",
                package_downloaded_bytes=50,
                package_total_bytes=100,
                current_file="model.bin",
                file_downloaded_bytes=50,
                file_total_bytes=100,
                speed_bps=2 * 1024 * 1024,
                actual_source="https://user:pass@hf-mirror.com/model.bin?token=secret",
                busy=True,
            )
        )
        app.processEvents()
        assert dialog.status_label.text() == "正在下载 model.bin"
        assert dialog.progress_bar.maximum() == 100
        assert dialog.progress_bar.value() == 50
        assert "2.0 MB/s" in dialog.speed_label.text()
        assert "hf-mirror.com/model.bin" in dialog.source_actual_label.text()
        assert "secret" not in dialog.source_actual_label.text()
        assert "user:pass" not in dialog.source_actual_label.text()
        assert "已选最快源" in dialog.probe_detail_label.text()
        assert dialog.probe_detail_label.isHidden() is False

        # 4) Honest all-failed message.
        worker.progress_detail.emit(
            InstallProgressSnapshot(
                stage=PROBING_ALL_FAILED_ZH,
                probing_done=3,
                probing_total=3,
                probing_detail=PROBING_ALL_FAILED_ZH,
                busy=True,
            )
        )
        app.processEvents()
        assert dialog.status_label.text() == PROBING_ALL_FAILED_ZH
        assert "测速未获响应" in dialog.package_label.text()
    finally:
        dialog.close()

    # 5) Cancel during probing remains responsive and ends in cancelled state.
    created2: list[_FakeInstallWorker] = []

    def factory2(**kwargs: Any) -> _FakeInstallWorker:
        worker = _FakeInstallWorker(**kwargs)
        created2.append(worker)
        return worker

    dialog2 = _make_dialog(tmp_path, factory2)
    try:
        dialog2.start_install()
        worker2 = created2[0]
        worker2.progress_detail.emit(
            InstallProgressSnapshot(
                stage=PROBING_STAGE_TITLE_ZH,
                probing_done=0,
                probing_total=3,
                probing_detail=PROBING_STAGE_TITLE_ZH,
                busy=True,
            )
        )
        app.processEvents()
        assert dialog2.cancel_btn.isEnabled() is True
        dialog2.cancel_btn.click()
        app.processEvents()
        assert worker2.cancelled is True
        assert dialog2.cancel_btn.isEnabled() is False
        assert dialog2.status_label.text() == "正在取消下载…"
        worker2.finish(
            {"success": False, "cancelled": True, "message_zh": "安装已取消"}
        )
        app.processEvents()
        assert dialog2._finished is True
        assert dialog2.install_ok is False
        assert dialog2.retry_btn.isHidden() is False
        assert "取消" in dialog2.status_label.text()
    finally:
        dialog2.close()


def test_install_worker_translates_probe_progress_into_snapshots(tmp_path: Path) -> None:
    _qt_app()
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    worker = VoiceEngineInstallWorker(
        runtime_dir=str(tmp_path / "data" / "tts_runtime"),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="low",
    )
    details: list[InstallProgressSnapshot] = []
    legacy: list[tuple[int, str]] = []
    worker.progress_detail.connect(details.append)
    worker.progress.connect(lambda pct, msg: legacy.append((pct, msg)))

    worker._handle_probe_progress(
        2, 3, "正在测速（2/3）：hf-mirror.com 12.4 MB/s"
    )
    assert details[-1].stage == PROBING_STAGE_TITLE_ZH
    assert details[-1].probing_done == 2
    assert details[-1].probing_total == 3
    assert details[-1].probing_detail == "正在测速（2/3）：hf-mirror.com 12.4 MB/s"
    assert legacy[-1][0] == 67 and legacy[-1][1] == PROBING_STAGE_TITLE_ZH

    worker._handle_probe_progress(
        3, 3, "已选最快源：hf-mirror.com（约 12.4 MB/s），开始下载…"
    )
    assert details[-1].stage.startswith("已选最快源：hf-mirror.com")
    assert details[-1].actual_source == "hf-mirror.com"
    assert legacy[-1][0] == -1


# ---------------------------------------------------------------------------
# 7. D3 regressions: lifecycle, redirect/log safety, resume, cache, summaries
# ---------------------------------------------------------------------------


def _seed_unpinned_partial(
    dest: Path,
    prefix: bytes,
    *,
    full_size: int,
    source_url: str,
    etag: str = '"v1"',
) -> None:
    part = rdl.partial_file_path(dest)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(prefix)
    rdl._write_resume_state(
        rdl.state_file_path(dest),
        url=source_url,
        expected_size=0,
        expected_sha256="",
        total_size=full_size,
        downloaded_bytes=len(prefix),
        etag=etag,
        last_modified="",
    )


def test_slow_header_timeout_and_cancel_close_probe_resources(tmp_path: Path) -> None:
    assert _wait_until(lambda: not _live_speedtest_threads(), 1.0)
    server = _SlowHeaderServer()
    try:
        started = time.monotonic()
        summary = sst.race_and_rank_sources(
            [server.base + "/slow-a", server.base + "/slow-b"],
            allow_insecure_http=True,
            connect_timeout=1.0,
            read_timeout=5.0,
            total_timeout=0.35,
        )
        timeout_elapsed = time.monotonic() - started
        assert summary.all_failed is True
        assert timeout_elapsed < 0.65
        assert _wait_until(
            lambda: server.active == 0 and not _live_speedtest_threads(), 0.8
        )

        requests_before = len(server.requests)
        cancel_event = threading.Event()

        def _trigger_cancel() -> None:
            _wait_until(lambda: len(server.requests) - requests_before >= 2, 1.0)
            cancel_event.set()

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        started = time.monotonic()
        with pytest.raises(rdl.ResumableDownloadCancelled):
            rdl.download_file_resumable(
                [server.base + "/slow-c", server.base + "/slow-d"],
                tmp_path / "cancelled.bin",
                label="cancelled.bin",
                expected_size=None,
                expected_sha256="",
                allow_insecure_http=True,
                cancel_event=cancel_event,
                speedtest_read_timeout=5.0,
                speedtest_total_timeout=6.0,
            )
        cancel_elapsed = time.monotonic() - started
        assert cancel_elapsed < 0.8
        new_requests = server.requests[requests_before:]
        assert new_requests
        assert all(rng.startswith("bytes=0-") for _path, rng, _ts in new_requests)
        assert _wait_until(
            lambda: server.active == 0 and not _live_speedtest_threads(), 0.8
        )
        assert not (tmp_path / "cancelled.bin").exists()
    finally:
        server.close()


def test_model_downloader_probe_factory_does_not_borrow_download_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = md.ModelBundle(
        bundle_id="factory-check",
        kind="vad",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="factory-check.onnx",
        archive=False,
        archive_size=4,
        required_groups=(("factory-check.onnx",),),
        sha256=_sha(b"data"),
        hf_repo=None,
    )
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.setattr(md, "GITHUB_RELEASE_BASE", "https://official.test/releases/download")
    monkeypatch.setattr(md, "CN_GITHUB_MIRROR_PREFIXES", ("https://mirror.test/",))
    captured: dict[str, Any] = {}

    def fake_race(urls: Any, **kwargs: Any) -> sst.SpeedtestSummary:
        captured.update(kwargs)
        return sst.SpeedtestSummary(ordered_urls=tuple(urls))

    monkeypatch.setattr(md, "race_and_rank_sources", fake_race)
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=b"ok", headers={"content-length": "2"})
    )
    with httpx.Client(transport=transport) as client:
        md._build_source_candidates(bundle, "auto", client=client)
        factory = captured.get("client_factory")
        assert callable(factory)
        first = factory()
        second = factory()
        try:
            assert first is not client and second is not client
            assert first is not second
        finally:
            first.close()
            second.close()
        assert client.is_closed is False
        assert client.get("https://shared.example/ok").status_code == 200


def test_probe_factory_never_closes_borrowed_custom_transport() -> None:
    probes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("range", "") == "bytes=0-131071":
            probes.append(str(request.url.host))
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"p" * 131072,
            )
        return httpx.Response(200, content=b"ok", headers={"content-length": "2"})

    transport = _CloseSensitiveTransport(handler)
    with httpx.Client(transport=transport) as client:
        factory = sst.probe_client_factory_for_client(client)
        assert factory is not None
        summary = sst.race_and_rank_sources(
            ["https://a.example/f", "https://b.example/f"],
            client_factory=factory,
        )
        assert summary.reachable_count == 2
        assert set(probes) == {"a.example", "b.example"}
        assert transport.closed is False
        assert transport.close_calls == 0
        response = client.get("https://after.example/ok")
        assert response.status_code == 200
        assert response.content == b"ok"


def test_stt_probe_factory_keeps_injected_custom_transport_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.setattr(md, "GITHUB_RELEASE_BASE", "https://official.test/releases/download")
    monkeypatch.setattr(md, "HF_MIRROR_BASE", "https://hf.test")
    monkeypatch.setattr(md, "CN_GITHUB_MIRROR_PREFIXES", ("https://mirror.test/",))
    probes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("range", "") == "bytes=0-131071":
            probes.append(str(request.url.host))
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"h" * 131072,
            )
        return httpx.Response(
            200, content=b"still-open", headers={"content-length": "10"}
        )

    transport = _CloseSensitiveTransport(handler)
    with httpx.Client(transport=transport) as client:
        candidates = md._build_source_candidates(
            md.SENSEVOICE_BUNDLE,
            "auto",
            client=client,
            session_cache={},
        )
        assert candidates
        assert set(probes) == {"hf.test", "official.test", "mirror.test"}
        assert transport.closed is False
        assert transport.close_calls == 0
        response = client.get("https://after.example/ok")
        assert response.status_code == 200
        assert response.content == b"still-open"


def test_gpt_sovits_probe_factory_keeps_injected_custom_transport_open(
    tmp_path: Path,
) -> None:
    payload = b"gpt-sovits-transport-payload"
    probes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.headers.get("range", "") == "bytes=0-131071":
            probes.append(str(host))
            if host == "slow.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(),
                )
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"f" * 131072,
            )
        return httpx.Response(
            200, content=payload, headers={"content-length": str(len(payload))}
        )

    transport = _CloseSensitiveTransport(handler)
    with httpx.Client(transport=transport, follow_redirects=True) as client:
        info = gsi.download_file_resumable(
            ["https://slow.example/f.bin", "https://fast.example/f.bin"],
            tmp_path / "gsv.bin",
            expected_size=len(payload),
            expected_sha256=_sha(payload),
            client=client,
            session_cache={},
            speedtest_cache_key="close-sensitive",
            max_workers=1,
            retries_per_source=1,
        )
        assert "fast.example" in str(info["source_url"])
        assert set(probes) == {"slow.example", "fast.example"}
        assert transport.closed is False
        assert transport.close_calls == 0
        response = client.get("https://after.example/ok")
        assert response.status_code == 200
        assert response.content == payload


def test_gpt_sovits_cancel_during_probe_closes_owned_client_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _CountingClient(httpx.Client):
        def __init__(self) -> None:
            super().__init__(
                transport=httpx.MockTransport(lambda _req: httpx.Response(503)),
                follow_redirects=True,
            )
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    created: list[_CountingClient] = []

    def fake_create_http_client(*, allow_insecure_http: bool = False) -> _CountingClient:
        del allow_insecure_http
        client = _CountingClient()
        created.append(client)
        return client

    monkeypatch.setattr(gsi, "_create_http_client", fake_create_http_client)
    cancel_event = threading.Event()
    cancel_event.set()
    with pytest.raises(gsi.GptSovitsInstallCancelled):
        gsi.download_file_resumable(
            ["https://a.example/file.bin", "https://b.example/file.bin"],
            tmp_path / "cancelled.bin",
            cancel_event=cancel_event,
            label="cancelled.bin",
        )
    assert len(created) == 1
    assert created[0].close_calls == 1
    assert created[0].is_closed is True


def test_probe_redirect_guard_blocks_private_targets_and_allows_explicit_http() -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        host = request.url.host
        if host == "public.example":
            return httpx.Response(
                302, headers={"location": "https://127.0.0.1/secret"}
            )
        if host == "public2.example":
            return httpx.Response(302, headers={"location": "https://10.0.0.8/secret"})
        if host == "safe.example":
            return httpx.Response(302, headers={"location": "https://8.8.8.8/file"})
        if host == "8.8.8.8":
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-0/1"},
                content=b"x",
            )
        return httpx.Response(503)

    blocked = sst.race_and_rank_sources(
        ["https://public.example/a", "https://public2.example/b"],
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert blocked.all_failed is True
    assert not any("127.0.0.1" in url or "10.0.0.8" in url for url in requested)

    allowed_public = sst.race_and_rank_sources(
        ["https://safe.example/a", "https://dead.example/b"],
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert allowed_public.reachable_count == 1
    assert any("8.8.8.8" in url for url in requested)

    def http_handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(307, headers={"location": "/next"})
        return httpx.Response(
            206,
            headers={"content-range": "bytes 0-0/1"},
            content=b"x",
        )

    allowed_internal = sst.race_and_rank_sources(
        ["http://intranet.example/start", "http://intranet2.example/start"],
        allow_insecure_http=True,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(http_handler)),
    )
    assert allowed_internal.reachable_count == 2
    assert any(url.endswith("/next") for url in requested)


def test_httpx_info_logging_redacts_query_tokens_for_probe_and_download(
    tmp_path: Path,
) -> None:
    logger = logging.getLogger("httpx")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.INFO)
    original_level = logger.level
    original_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        def probe_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"p" * 131072,
            )

        sst.race_and_rank_sources(
            [
                "https://alpha.example/file.bin?token=secret123",
                "https://beta.example/file.bin?token=secret456",
            ],
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(probe_handler)
            ),
        )

        payload = b"download-secret-test"

        def download_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=payload,
                headers={"content-length": str(len(payload))},
            )

        rdl.download_file_resumable(
            ["https://download.example/file.bin?token=secret789"],
            tmp_path / "logged.bin",
            label="logged.bin",
            expected_size=len(payload),
            expected_sha256=_sha(payload),
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(download_handler)
            ),
        )
        logs = stream.getvalue()
        assert "HTTP Request" in logs
        for secret in ("secret123", "secret456", "secret789"):
            assert secret not in logs
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_unpinned_partial_resumes_exact_original_source_after_probe_timeout(
    tmp_path: Path,
) -> None:
    payload = b"ABCD" * (64 * 1024)
    prefix = payload[:65536]
    dest = tmp_path / "resume.bin"
    original = "https://original.example/model.bin"
    backup = "https://backup.example/model.bin"
    _seed_unpinned_partial(dest, prefix, full_size=len(payload), source_url=original)
    requests: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        requests.append((host, rng, request.headers.get("if-range", "")))
        if rng == "bytes=0-131071":
            if host == "original.example":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"b" * 131072,
            )
        if host == "original.example":
            body = payload[len(prefix) :]
            return httpx.Response(
                206,
                headers={
                    "content-range": f"bytes {len(prefix)}-{len(payload) - 1}/{len(payload)}",
                    "content-length": str(len(body)),
                    "etag": '"v1"',
                },
                content=body,
            )
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    src, size, _digest = rdl.download_file_resumable(
        [original, backup],
        dest,
        label="resume.bin",
        expected_size=None,
        expected_sha256="",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == original
    assert size == len(payload)
    assert dest.read_bytes() == payload
    full_requests = [item for item in requests if not item[1].startswith("bytes=0-131071")]
    assert full_requests == [("original.example", f"bytes={len(prefix)}-", '"v1"')]


def test_unpinned_same_origin_exact_url_wins_over_other_path(tmp_path: Path) -> None:
    payload = b"WXYZ" * (32 * 1024)
    prefix = payload[:32768]
    dest = tmp_path / "same-origin.bin"
    original = "https://mirror.example/original.bin"
    alternate = "https://mirror.example/alternate.bin"
    _seed_unpinned_partial(dest, prefix, full_size=len(payload), source_url=original)
    requests: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range", "")
        requests.append(
            (request.url.path, rng, request.headers.get("if-range", ""))
        )
        if rng == "bytes=0-131071":
            if request.url.path == "/original.bin":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"a" * 131072,
            )
        if request.url.path == "/original.bin":
            body = payload[len(prefix) :]
            return httpx.Response(
                206,
                headers={
                    "content-range": f"bytes {len(prefix)}-{len(payload) - 1}/{len(payload)}",
                    "content-length": str(len(body)),
                    "etag": '"v1"',
                },
                content=body,
            )
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    src, _size, _digest = rdl.download_file_resumable(
        [alternate, original],
        dest,
        label="same-origin.bin",
        expected_size=None,
        expected_sha256="",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == original
    assert dest.read_bytes() == payload
    full_requests = [item for item in requests if not item[1].startswith("bytes=0-131071")]
    assert full_requests == [("/original.bin", f"bytes={len(prefix)}-", '"v1"')]


def test_unpinned_switch_preserves_original_partial_when_replacement_fails(
    tmp_path: Path,
) -> None:
    payload = b"PQRS" * (16 * 1024)
    prefix = payload[:16384]
    dest = tmp_path / "keep-part.bin"
    original = "https://original.example/keep.bin"
    backup = "https://backup.example/keep.bin"
    _seed_unpinned_partial(dest, prefix, full_size=len(payload), source_url=original)

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            if host == "backup.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    content=b"b" * 131072,
                )
            return httpx.Response(503)
        return httpx.Response(503)

    with pytest.raises(rdl.ResumableDownloadError):
        rdl.download_file_resumable(
            [original, backup],
            dest,
            label="keep-part.bin",
            expected_size=None,
            expected_sha256="",
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
        )
    part = rdl.partial_file_path(dest)
    state_path = rdl.state_file_path(dest)
    assert part.read_bytes() == prefix
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["source_url"] == original


def test_unpinned_replacement_midstream_failure_preserves_original_breakpoint(
    tmp_path: Path,
) -> None:
    payload = b"NOPQ" * (16 * 1024)
    prefix = payload[: 16 * 1024]
    dest = tmp_path / "midstream.bin"
    original = "https://original.example/midstream.bin"
    backup = "https://backup.example/midstream.bin"
    _seed_unpinned_partial(dest, prefix, full_size=len(payload), source_url=original)

    class _FailingAfter18KiBStream(httpx.SyncByteStream):
        def __iter__(self):
            yield payload[: 18 * 1024]
            raise httpx.ReadError("connection dropped mid-stream")

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            if host == "backup.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    content=b"b" * 131072,
                )
            return httpx.Response(503)
        if host == "original.example":
            return httpx.Response(503)
        return httpx.Response(
            200,
            headers={"content-length": str(len(payload))},
            stream=_FailingAfter18KiBStream(),
        )

    part = rdl.partial_file_path(dest)
    state_path = rdl.state_file_path(dest)
    original_state = state_path.read_text(encoding="utf-8")

    with pytest.raises(rdl.ResumableDownloadError):
        rdl.download_file_resumable(
            [original, backup],
            dest,
            label="midstream.bin",
            expected_size=None,
            expected_sha256="",
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
        )

    assert dest.exists() is False
    assert part.read_bytes() == prefix
    assert state_path.read_text(encoding="utf-8") == original_state
    assert json.loads(original_state)["source_url"] == original
    assert [p.name for p in tmp_path.iterdir() if ".part.alt." in p.name] == []


def test_unpinned_replacement_success_commits_and_cleans_original_breakpoint(
    tmp_path: Path,
) -> None:
    payload = b"RSTU" * (16 * 1024)
    prefix = payload[: 16 * 1024]
    dest = tmp_path / "replace-ok.bin"
    original = "https://original.example/replace.bin"
    backup = "https://backup.example/replace.bin"
    _seed_unpinned_partial(dest, prefix, full_size=len(payload), source_url=original)

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            if host == "backup.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    content=b"b" * 131072,
                )
            return httpx.Response(503)
        if host == "original.example":
            return httpx.Response(503)
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    src, size, digest = rdl.download_file_resumable(
        [original, backup],
        dest,
        label="replace-ok.bin",
        expected_size=None,
        expected_sha256="",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert src == backup
    assert size == len(payload)
    assert digest == _sha(payload)
    assert dest.read_bytes() == payload
    assert rdl.partial_file_path(dest).exists() is False
    assert rdl.state_file_path(dest).exists() is False
    assert [p.name for p in tmp_path.iterdir() if ".part.alt." in p.name] == []


def test_effective_cache_key_is_exposed_for_auto_explicit_and_single() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            206,
            headers={"content-range": "bytes 0-131071/262144"},
            content=b"x" * 131072,
        )

    cache: dict[str, Any] = {}
    auto = sst.race_and_rank_sources(
        ["https://a.example/f", "https://b.example/f"],
        session_cache=cache,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert auto.effective_cache_key == "origins:https://a.example|https://b.example"
    assert auto.effective_cache_key in cache

    explicit = sst.race_and_rank_sources(
        ["https://a.example/g", "https://b.example/g"],
        session_cache={},
        cache_key="explicit-key",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert explicit.effective_cache_key == "explicit-key"

    single = sst.race_and_rank_sources(["https://single.example/file"])
    assert single.effective_cache_key == "origins:https://single.example"


def test_auto_cache_key_demotes_source_that_fails_actual_download(tmp_path: Path) -> None:
    payload = b"auto-cache-payload"
    fast = "https://fast.example/a.bin"
    backup = "https://backup.example/a.bin"
    probes: list[str] = []
    full_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            probes.append(host)
            if host == "backup.example":
                return httpx.Response(
                    206,
                    headers={"content-range": "bytes 0-131071/262144"},
                    stream=_SlowProbeStream(chunks=4, chunk_bytes=32768, delay=0.05),
                )
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"f" * 131072,
            )
        full_hosts.append(host)
        if host == "fast.example":
            return httpx.Response(503)
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    cache: dict[str, Any] = {}
    transport = httpx.MockTransport(handler)
    src, _size, _digest = rdl.download_file_resumable(
        [fast, backup],
        tmp_path / "one.bin",
        label="one.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        session_cache=cache,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src == backup
    assert len(cache) == 1
    cached = next(iter(cache.values()))
    assert isinstance(cached, sst.SpeedtestSummary)
    assert cached.effective_cache_key.startswith("origins:")
    assert sst.source_origin_key(fast) in cached.failed_origins
    assert cached.ordered_urls[0] == backup
    assert cached.fastest_url == backup

    probes_before = len(probes)
    full_before = len(full_hosts)
    fast2 = "https://fast.example/b.bin"
    backup2 = "https://backup.example/b.bin"
    src2, _size2, _digest2 = rdl.download_file_resumable(
        [fast2, backup2],
        tmp_path / "two.bin",
        label="two.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        session_cache=cache,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src2 == backup2
    assert len(probes) == probes_before
    assert full_hosts[full_before:] == ["backup.example"]


def test_preferred_source_priority_and_actual_failure_demotion_stay_consistent(
    tmp_path: Path,
) -> None:
    payload = b"preferred-cache-payload"
    custom_a = "https://custom.example/model-a.bin"
    fast_a = "https://fast.example/model-a.bin"
    probes: list[str] = []
    full_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            probes.append(host)
            if host == "custom.example":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"f" * 131072,
            )
        full_hosts.append(host)
        if host == "custom.example":
            return httpx.Response(503)
        return httpx.Response(
            200,
            content=payload,
            headers={"content-length": str(len(payload))},
        )

    cache: dict[str, Any] = {}
    transport = httpx.MockTransport(handler)
    first_events: list[dict[str, Any]] = []
    src, _size, _digest = rdl.download_file_resumable(
        [custom_a, fast_a],
        tmp_path / "preferred-a.bin",
        label="preferred-a.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        probe_progress_callback=first_events.append,
        session_cache=cache,
        speedtest_cache_key="explicit-custom",
        preferred_urls=(custom_a,),
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src == fast_a
    assert full_hosts == ["custom.example", "fast.example"]
    cached = cache["explicit-custom"]
    assert isinstance(cached, sst.SpeedtestSummary)
    assert cached.effective_cache_key == "explicit-custom"
    assert sst.source_origin_key(custom_a) in cached.failed_origins
    assert cached.ordered_urls[0] == fast_a
    assert cached.fastest_url == fast_a

    probes_before = len(probes)
    full_before = len(full_hosts)
    second_events: list[dict[str, Any]] = []
    custom_b = "https://custom.example/model-b.bin"
    fast_b = "https://fast.example/model-b.bin"
    src2, _size2, _digest2 = rdl.download_file_resumable(
        [custom_b, fast_b],
        tmp_path / "preferred-b.bin",
        label="preferred-b.bin",
        expected_size=len(payload),
        expected_sha256=_sha(payload),
        probe_progress_callback=second_events.append,
        session_cache=cache,
        speedtest_cache_key="explicit-custom",
        preferred_urls=(custom_b,),
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src2 == fast_b
    assert len(probes) == probes_before
    assert full_hosts[full_before:] == ["fast.example"]
    cache_events = [event for event in second_events if event.get("event") == "cache_hit"]
    assert len(cache_events) == 1
    assert "fast.example" in str(cache_events[0].get("message_zh") or "")
    assert "custom.example" not in str(cache_events[0].get("message_zh") or "")


def test_preferred_probe_failed_source_is_never_reported_as_fastest() -> None:
    preferred_a = "https://original.example/model.bin"
    backup_b = "https://backup.example/model.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.headers.get("range", "") == "bytes=0-131071":
            if host == "original.example":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"b" * 131072,
            )
        return httpx.Response(200, content=b"unused")

    def _no_probe() -> httpx.Client:
        raise AssertionError("cache hit must not probe")

    cache: dict[str, Any] = {}
    complete_events: list[dict[str, Any]] = []
    summary = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-probe-fail",
        progress_callback=complete_events.append,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert summary.ordered_urls == (preferred_a, backup_b)
    assert summary.results[0].url == preferred_a
    assert summary.results[0].reachable is False
    assert summary.fastest_url == backup_b
    assert summary.best is not None and summary.best.url == backup_b
    assert summary.best.reachable is True
    assert summary.all_failed is False
    complete = [event for event in complete_events if event.get("event") == "complete"]
    assert len(complete) == 1
    assert complete[-1]["reachable"] is True
    assert complete[-1]["all_failed"] is False
    assert complete[-1]["best_source"] == summary.best.display
    complete_msg = str(complete[-1]["message_zh"])
    assert "将优先尝试首选源" in complete_msg
    assert "测速未通过" in complete_msg
    assert "最快可用线路" in complete_msg
    assert "backup.example" in complete_msg
    assert "已选最快源" not in complete_msg

    hit_events: list[dict[str, Any]] = []
    cached = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-probe-fail",
        progress_callback=hit_events.append,
        client_factory=_no_probe,
    )
    assert cached.used_cache is True
    assert cached.ordered_urls == (preferred_a, backup_b)
    assert cached.fastest_url == backup_b
    assert cached.best is not None and cached.best.reachable is True
    assert cached.all_failed is False
    hit = [event for event in hit_events if event.get("event") == "cache_hit"]
    assert len(hit) == 1
    assert hit[-1]["reachable"] is True
    assert hit[-1]["all_failed"] is False
    hit_msg = str(hit[-1]["message_zh"])
    assert "将优先尝试首选源" in hit_msg
    assert "测速未通过" in hit_msg
    assert "最快可用线路" in hit_msg
    assert "backup.example" in hit_msg
    assert "已选最快源" not in hit_msg

    sst.record_source_failure(cache, "preferred-probe-fail", backup_b)
    after = cache["preferred-probe-fail"]
    assert isinstance(after, sst.SpeedtestSummary)
    assert after.ordered_urls == (preferred_a, backup_b)
    assert after.fastest_url is None
    assert after.best is None
    assert after.all_failed is True
    assert after.reachable_count == 0
    assert sst.source_origin_key(backup_b) in after.failed_origins

    failed_hit_events: list[dict[str, Any]] = []
    all_failed = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-probe-fail",
        progress_callback=failed_hit_events.append,
        client_factory=_no_probe,
    )
    assert all_failed.ordered_urls == (preferred_a, backup_b)
    assert all_failed.fastest_url is None
    assert all_failed.best is None
    assert all_failed.all_failed is True
    failed_hit = [event for event in failed_hit_events if event.get("event") == "cache_hit"]
    assert len(failed_hit) == 1
    assert failed_hit[-1]["reachable"] is False
    assert failed_hit[-1]["all_failed"] is True
    assert failed_hit[-1]["message_zh"] == PROBING_ALL_FAILED_ZH


def test_cache_hit_reapplies_current_preferred_urls_without_stale_preferred_label() -> None:
    preferred_a = "https://original.example/model.bin"
    backup_b = "https://backup.example/model.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.headers.get("range", "") == "bytes=0-131071":
            if host == "original.example":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"b" * 131072,
            )
        return httpx.Response(200, content=b"unused")

    def _no_probe() -> httpx.Client:
        raise AssertionError("cache hit must not probe")

    cache: dict[str, Any] = {}
    cold = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-cache-reapply",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert cold.used_cache is False
    assert cold.ordered_urls == (preferred_a, backup_b)
    assert cold.fastest_url == backup_b

    hit_events: list[dict[str, Any]] = []
    cached = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[],
        session_cache=cache,
        cache_key="preferred-cache-reapply",
        progress_callback=hit_events.append,
        client_factory=_no_probe,
    )
    assert cached.used_cache is True
    assert cached.ordered_urls == (backup_b, preferred_a)
    assert cached.fastest_url == backup_b
    assert cached.best is not None and cached.best.reachable is True
    assert cached.all_failed is False
    assert "backup.example" in cached.best_display
    hit = [event for event in hit_events if event.get("event") == "cache_hit"]
    assert len(hit) == 1
    assert hit[-1]["reachable"] is True
    assert hit[-1]["all_failed"] is False
    assert "backup.example" in str(hit[-1]["best_source"])
    hit_msg = str(hit[-1]["message_zh"])
    assert hit_msg.startswith("沿用已测速线路：")
    assert "backup.example" in hit_msg
    assert "original.example" not in hit_msg
    assert "首选源" not in hit_msg
    assert "测速未通过" not in hit_msg

    preferred_events: list[dict[str, Any]] = []
    preferred_hit = sst.race_and_rank_sources(
        [preferred_a, backup_b],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-cache-reapply",
        progress_callback=preferred_events.append,
        client_factory=_no_probe,
    )
    assert preferred_hit.ordered_urls == (preferred_a, backup_b)
    assert preferred_hit.fastest_url == backup_b
    preferred_cache_hit = [
        event for event in preferred_events if event.get("event") == "cache_hit"
    ]
    assert len(preferred_cache_hit) == 1
    preferred_msg = str(preferred_cache_hit[-1]["message_zh"])
    assert "将优先尝试首选源" in preferred_msg
    assert "backup.example" in preferred_msg


def test_failed_source_reorder_picks_reachable_source_not_unreachable_preferred() -> None:
    preferred_a = "https://original.example/model.bin"
    backup_b = "https://backup.example/model.bin"
    backup_c = "https://backup-c.example/model.bin"

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if request.headers.get("range", "") == "bytes=0-131071":
            if host == "original.example":
                return httpx.Response(503)
            return httpx.Response(
                206,
                headers={"content-range": "bytes 0-131071/262144"},
                content=b"c" * 131072,
            )
        return httpx.Response(200, content=b"unused")

    cache: dict[str, Any] = {}
    summary = sst.race_and_rank_sources(
        [preferred_a, backup_b, backup_c],
        preferred_urls=[preferred_a],
        session_cache=cache,
        cache_key="preferred-three",
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert summary.ordered_urls[0] == preferred_a
    assert set(summary.ordered_urls[1:]) == {backup_b, backup_c}
    assert summary.fastest_url in (backup_b, backup_c)
    assert summary.fastest_url != preferred_a

    sst.record_source_failure(cache, "preferred-three", backup_b)
    after = cache["preferred-three"]
    assert isinstance(after, sst.SpeedtestSummary)
    assert after.ordered_urls[0] == preferred_a
    assert after.fastest_url == backup_c
    assert after.best is not None and after.best.reachable is True
    assert after.all_failed is False
    assert sst.source_origin_key(backup_b) in after.failed_origins


def test_model_downloader_production_bundles_probe_independently_with_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENVTS_GITHUB_MIRROR", raising=False)
    monkeypatch.setattr(md, "GITHUB_RELEASE_BASE", "https://official.test/releases/download")
    monkeypatch.setattr(md, "HF_MIRROR_BASE", "https://hf.test")
    monkeypatch.setattr(md, "CN_GITHUB_MIRROR_PREFIXES", ("https://mirror.test/",))
    monkeypatch.setattr(
        "openvts_live.storage.storage_policy.ensure_storage_ready",
        lambda *_args, **_kwargs: None,
    )

    probes: list[tuple[str, str]] = []
    installs: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        host = request.url.host
        rng = request.headers.get("range", "")
        if rng == "bytes=0-131071":
            probes.append((url, host))
            if "sense-voice" in url:
                if host == "hf.test":
                    return httpx.Response(
                        206,
                        headers={"content-range": "bytes 0-131071/262144"},
                        content=b"h" * 131072,
                    )
                if host == "official.test":
                    return httpx.Response(
                        206,
                        headers={"content-range": "bytes 0-131071/262144"},
                        stream=_SlowProbeStream(chunks=8, chunk_bytes=16384, delay=0.05),
                    )
                return httpx.Response(503)
            if "silero_vad.onnx" in url:
                if host == "mirror.test":
                    return httpx.Response(
                        206,
                        headers={"content-range": "bytes 0-131071/262144"},
                        content=b"v" * 131072,
                    )
                return httpx.Response(503)
            return httpx.Response(503)
        return httpx.Response(200, content=b"unused")

    def fake_install(
        bundle: md.ModelBundle,
        target: Path,
        downloads: Path,
        url: str,
        **_kwargs: Any,
    ) -> None:
        del target, downloads
        installs.append((bundle.bundle_id, url))

    monkeypatch.setattr(md, "_install_from_hf", fake_install)
    monkeypatch.setattr(md, "_install_from_archive", fake_install)
    monkeypatch.setattr(md, "_install_single_file", fake_install)

    cache: dict[str, Any] = {}
    legacy: list[tuple[Any, ...]] = []
    details: list[dict[str, Any]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for bundle in (md.SENSEVOICE_BUNDLE, md.SILERO_BUNDLE):
            md._install_bundle(
                bundle,
                tmp_path / bundle.bundle_id,
                mirror_mode="auto",
                cancel_event=None,
                progress_callback=lambda *args: legacy.append(args),
                progress_detail_callback=details.append,
                client=client,
                probe_fn=None,
                max_workers=1,
                session_cache=cache,
            )
        probes_after_both = len(probes)
        hit_details: list[dict[str, Any]] = []
        hit_legacy: list[tuple[Any, ...]] = []
        md._install_bundle(
            md.SILERO_BUNDLE,
            tmp_path / "silero-cache-hit",
            mirror_mode="auto",
            cancel_event=None,
            progress_callback=lambda *args: hit_legacy.append(args),
            progress_detail_callback=hit_details.append,
            client=client,
            probe_fn=None,
            max_workers=1,
            session_cache=cache,
        )

    assert set(cache) == {
        "model_downloader:sensevoice",
        "model_downloader:silero_vad",
    }
    assert sum("sense-voice" in url for url, _host in probes) == 3
    assert sum("silero_vad.onnx" in url for url, _host in probes) == 2
    assert len(probes) == probes_after_both
    assert installs[0][0] == "sensevoice"
    assert installs[0][1] == md.SENSEVOICE_BUNDLE.hf_repo
    assert installs[1][0] == "silero_vad"
    assert installs[1][1].startswith("https://mirror.test/")

    assert legacy and all(len(item) == 5 for item in legacy)
    assert {item[0] for item in legacy} == {"sensevoice", "silero_vad"}
    assert all(item[4] == STAGE_PROBING for item in legacy)
    for bundle_id, expected_host in (
        ("sensevoice", "hf.test"),
        ("silero_vad", "mirror.test"),
    ):
        bundle_details = [item for item in details if item.get("bundle_id") == bundle_id]
        complete = [item for item in bundle_details if item.get("event") == "complete"]
        assert complete
        message = str(complete[-1].get("message_zh") or "")
        assert message.startswith("已选最快源：")
        assert expected_host in message
        assert "MB/s" in message
        assert complete[-1].get("all_failed") is False

    hit_events = [item for item in hit_details if item.get("event") == "cache_hit"]
    assert len(hit_events) == 1
    assert str(hit_events[0].get("message_zh") or "").startswith("沿用已测速线路：")
    assert "mirror.test" in str(hit_events[0].get("message_zh") or "")
    assert hit_legacy and all(len(item) == 5 for item in hit_legacy)

    failed_probes: list[tuple[str, str]] = []
    failed_details: list[dict[str, Any]] = []

    def failed_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("range") == "bytes=0-131071":
            failed_probes.append((str(request.url), request.url.host))
            return httpx.Response(503)
        return httpx.Response(503)

    failed_cache: dict[str, Any] = {}
    with httpx.Client(transport=httpx.MockTransport(failed_handler)) as client:
        for bundle in (md.SENSEVOICE_BUNDLE, md.SILERO_BUNDLE):
            md._build_source_candidates(
                bundle,
                "auto",
                client=client,
                progress_callback=None,
                progress_detail_callback=failed_details.append,
                session_cache=failed_cache,
            )
    assert sum("sense-voice" in url for url, _host in failed_probes) == 3
    assert sum("silero_vad.onnx" in url for url, _host in failed_probes) == 2
    for bundle_id in ("sensevoice", "silero_vad"):
        complete = [
            item
            for item in failed_details
            if item.get("bundle_id") == bundle_id and item.get("event") == "complete"
        ]
        assert complete
        assert complete[-1].get("all_failed") is True
        assert complete[-1].get("message_zh") == PROBING_ALL_FAILED_ZH


def test_offscreen_voice_pack_panel_and_stt_dialog_show_probe_result_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _qt_app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui import window as win_mod
    from openvts_live.ui.widgets import voice_pack_panel as vpp
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    summary_text = "已选最快源：fast.example（约 12.4 MB/s），开始下载…"
    fail_text = PROBING_ALL_FAILED_ZH

    def _report() -> dict[str, Any]:
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["sensevoice", "silero_vad"],
            "skipped": [],
            "failed": [],
            "errors": {},
            "readiness": {},
            "message_zh": "语音包已就绪",
        }

    panel_release = threading.Event()

    def fake_panel_download(**kwargs: Any) -> dict[str, Any]:
        progress = kwargs["progress_callback"]
        detail = kwargs.get("progress_detail_callback")
        progress("sensevoice", "听音识别", 1, 2, STAGE_PROBING)
        assert callable(detail)
        detail(
            {
                "stage": STAGE_PROBING,
                "event": "complete",
                "message_zh": summary_text,
                "bundle_id": "sensevoice",
            }
        )
        panel_release.wait(2.0)
        return _report()

    monkeypatch.setattr(vpp, "download_missing_voice_models", fake_panel_download)
    repo = AssetRepository(base_dir=tmp_path / "panel_repo")
    panel = VoicePackPanel(repo)
    panel.action_btn.click()
    assert _pump_qt_until(app, lambda: panel.progress_label.text() == summary_text)
    assert "正在测速（" not in panel.progress_label.text()
    panel_worker = panel._worker
    panel_release.set()
    assert panel_worker is not None and panel_worker.wait(5000)
    _pump_qt_until(app, lambda: not panel._downloading, 2.0)
    panel.close()

    dialog_release = threading.Event()

    def fake_dialog_download(**kwargs: Any) -> dict[str, Any]:
        progress = kwargs["progress_callback"]
        detail = kwargs.get("progress_detail_callback")
        progress("silero_vad", "听音识别", 1, 2, STAGE_PROBING)
        assert callable(detail)
        detail(
            {
                "stage": STAGE_PROBING,
                "event": "complete",
                "message_zh": fail_text,
                "bundle_id": "silero_vad",
                "all_failed": True,
            }
        )
        dialog_release.wait(2.0)
        return _report()

    monkeypatch.setattr(vpp, "download_missing_voice_models", fake_dialog_download)
    dialog = win_mod._SttInstallProgressDialog(
        tts_dir=str(tmp_path / "tts"),
        stt_dir=str(tmp_path / "stt"),
        probe_tts=False,
    )
    dialog.start_download()
    assert _pump_qt_until(app, lambda: dialog.status_label.text() == fail_text)
    assert "正在测速（" not in dialog.status_label.text()
    dialog_worker = dialog._worker
    dialog_release.set()
    assert dialog_worker is not None and dialog_worker.wait(5000)
    _pump_qt_until(app, lambda: not dialog.is_worker_running(), 2.0)
    dialog.close()


def test_cli_human_progress_prints_probe_result_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from openvts_live import cli

    summary_text = "已选最快源：fast.example（约 12.4 MB/s），开始下载…"

    def _report() -> dict[str, Any]:
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["sensevoice", "silero_vad"],
            "skipped": [],
            "failed": [],
            "errors": {},
            "readiness": {
                "tts_ready": True,
                "stt_ready": True,
                "vad_ready": True,
                "all_ready": True,
                "tts_status_zh": "已就绪",
                "stt_status_zh": "已就绪",
                "summary_zh": "声音与识别已就绪",
            },
            "message_zh": "语音包已就绪，可以直接开播了！",
        }

    def _fake_download_factory(expected_message: str) -> Any:
        def fake_download(**kwargs: Any) -> dict[str, Any]:
            progress = kwargs["progress_callback"]
            detail = kwargs.get("progress_detail_callback")
            assert callable(detail)
            progress("sensevoice", "听音识别", 1, 2, STAGE_PROBING)
            detail(
                {
                    "stage": STAGE_PROBING,
                    "event": "source_done",
                    "message_zh": "正在测速（1/2）：fast.example 12.4 MB/s",
                }
            )
            progress("sensevoice", "听音识别", 2, 2, STAGE_PROBING)
            detail(
                {
                    "stage": STAGE_PROBING,
                    "event": "complete",
                    "message_zh": expected_message,
                }
            )
            return _report()

        return fake_download

    for expected_message in (summary_text, PROBING_ALL_FAILED_ZH):
        monkeypatch.setattr(
            md,
            "download_missing_voice_models",
            _fake_download_factory(expected_message),
        )
        rc = cli.main(
            [
                "download-models",
                "--data-dir",
                str(tmp_path / "cli"),
                "--only",
                "all",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0
        assert expected_message in captured.err
        assert captured.err.strip().splitlines()[-1] == expected_message

