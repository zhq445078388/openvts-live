"""Offline tests for concurrent download-source speedtesting and visible probing stages."""

from __future__ import annotations

import hashlib
import io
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


class _SlowProbeStream(httpx.SyncByteStream):
    def __init__(self, chunks: int = 16, chunk_bytes: int = 8192, delay: float = 0.02) -> None:
        self._chunks = chunks
        self._chunk_bytes = chunk_bytes
        self._delay = delay

    def __iter__(self):
        for _ in range(self._chunks):
            yield b"s" * self._chunk_bytes
            time.sleep(self._delay)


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

