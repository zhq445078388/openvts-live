"""Deterministic offline tests for the turnkey voice model downloader."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import pytest

from openvts_live.storage import model_downloader as md


def _make_tar_bz2(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        for name, payload in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _write_payloads(root: Path, files: dict[str, bytes]) -> None:
    for rel, payload in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


class _FakeWeb:
    """Tiny routing mock for httpx.MockTransport with Range support."""

    def __init__(self) -> None:
        self.routes: dict[str, Any] = {}
        self.calls: list[tuple[str, str | None]] = []
        self.requests: list[httpx.Request] = []
        self.lock = threading.Lock()

    def route(self, url: str, payload: Any) -> None:
        self.routes[url] = payload

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        rng = request.headers.get("range")
        with self.lock:
            self.calls.append((url, rng))
            self.requests.append(request)
        route = self.routes.get(url)
        if route is None:
            return httpx.Response(404, json={"error": "not found"})
        if isinstance(route, tuple):
            status, payload = route
            return httpx.Response(status, content=payload)
        if not isinstance(route, (bytes, bytearray)):
            return httpx.Response(200, json=route)
        data = bytes(route)
        if rng:
            match = re.match(r"bytes=(\d+)-(\d*)", rng)
            if match is not None:
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else len(data) - 1
                end = min(end, len(data) - 1)
                if start >= len(data):
                    return httpx.Response(
                        416,
                        headers={"content-range": f"bytes */{len(data)}"},
                    )
                chunk = data[start : end + 1]
                return httpx.Response(
                    206,
                    content=chunk,
                    headers={
                        "content-range": f"bytes {start}-{end}/{len(data)}",
                        "content-length": str(len(chunk)),
                        "accept-ranges": "bytes",
                    },
                )
        return httpx.Response(
            200,
            content=data,
            headers={"content-length": str(len(data)), "accept-ranges": "bytes"},
        )


def _github_url(bundle: md.ModelBundle) -> str:
    return f"{md.GITHUB_RELEASE_BASE}/{bundle.github_tag}/{bundle.github_filename}"


def _write_voicelab_ready(root: Path, *, languages: tuple[str, ...] = ("zh",)) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".voicelab_ready.json").write_text(
        json.dumps({"ready": True}), encoding="utf-8"
    )
    conv = root / "checkpoints" / "converter"
    conv.mkdir(parents=True, exist_ok=True)
    (conv / "config.json").write_bytes(b"{}")
    (conv / "checkpoint.pth").write_bytes(b"CKPT")
    ses = root / "checkpoints" / "base_speakers" / "ses"
    ses.mkdir(parents=True, exist_ok=True)
    for lang in languages:
        (ses / f"{lang}.pth").write_bytes(b"SPK")


def _patch_small_bundles(monkeypatch: pytest.MonkeyPatch) -> tuple[md.ModelBundle, ...]:
    sensevoice = md.ModelBundle(
        bundle_id="sensevoice",
        kind="stt",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="sv-test.tar.bz2",
        archive=True,
        archive_size=None,
        required_groups=(("model.int8.onnx", "model.onnx"), ("tokens.txt",)),
        hf_repo="test/sensevoice",
    )
    silero = md.ModelBundle(
        bundle_id="silero_vad",
        kind="vad",
        label_zh="听音识别",
        target="stt",
        github_tag="asr-models",
        github_filename="silero_vad.onnx",
        archive=False,
        archive_size=None,
        required_groups=(("silero_vad.onnx",),),
        hf_repo=None,
    )
    bundles = (sensevoice, silero)
    monkeypatch.setattr(md, "SENSEVOICE_BUNDLE", sensevoice)
    monkeypatch.setattr(md, "SILERO_BUNDLE", silero)
    monkeypatch.setattr(md, "VOICE_BUNDLES", bundles)
    monkeypatch.setattr(md, "BUNDLES_BY_ID", {b.bundle_id: b for b in bundles})
    return bundles


def _fixture_archives(web: _FakeWeb) -> dict[str, bytes]:
    sensevoice_archive = _make_tar_bz2(
        {
            "sv-test/model.int8.onnx": b"SENSEVOICE-MODEL",
            "sv-test/tokens.txt": b"sv-tokens",
            "sv-test/extra/data.bin": b"extra-data",
        }
    )
    silero_onnx = b"SILERO-VAD-ONNX"
    web.route(_github_url(md.VOICE_BUNDLES[0]), sensevoice_archive)
    web.route(_github_url(md.VOICE_BUNDLES[1]), silero_onnx)
    return {
        "sensevoice_archive": sensevoice_archive,
        "silero": silero_onnx,
    }


def _assert_no_scratch_files(root: Path) -> None:
    leftovers = [
        p
        for p in root.rglob("*")
        if p.name == ".downloads" or p.name.endswith(".part") or p.name.endswith(".state.json")
    ]
    assert leftovers == []


# ---------------------------------------------------------------------------
# Readiness & missing-only filtering
# ---------------------------------------------------------------------------


def test_readiness_reports_missing_then_ready(tmp_path: Path) -> None:
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"
    tts_dir.mkdir()
    stt_dir.mkdir()

    readiness = md.get_voice_model_readiness(tts_dir, stt_dir)
    assert readiness["tts_ready"] is False
    assert readiness["stt_ready"] is False
    assert readiness["vad_ready"] is False
    assert readiness["all_ready"] is False
    assert readiness["missing_bundles"] == ["sensevoice", "silero_vad"]
    assert readiness["tts_status_zh"] == "尚未安装"
    assert readiness["stt_status_zh"] == "未下载"
    assert "未下载" in readiness["summary_zh"]

    # Zero-byte checkpoint placeholder must not count as ready (neither legacy OV2 nor GPT-SoVITS).
    (tts_dir / ".voicelab_ready.json").write_text(
        json.dumps({"ready": True}), encoding="utf-8"
    )
    _write_payloads(
        tts_dir,
        {
            "checkpoints/converter/config.json": b"{}",
            "checkpoints/converter/checkpoint.pth": b"",
            "checkpoints/base_speakers/ses/zh.pth": b"x",
            "gpt_sovits_v2proplus/weights/s1v3.ckpt": b"",
        },
    )
    assert md.get_voice_model_readiness(tts_dir, stt_dir)["tts_ready"] is False

    # Legacy OpenVoice V2 ready alone must NOT mark Stage 4 GPT-SoVITS tts_ready=True.
    _write_voicelab_ready(tts_dir, languages=("zh", "jp", "en-default"))
    assert md.get_voice_model_readiness(tts_dir, stt_dir)["tts_ready"] is False

    from unittest.mock import patch as _patch

    with _patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        readiness = md.get_voice_model_readiness(tts_dir, stt_dir)
        assert readiness["tts_ready"] is True
        assert readiness["tts_status_zh"] == "已就绪"
        assert readiness["all_ready"] is False
        assert readiness["missing_bundles"] == ["sensevoice", "silero_vad"]

        _write_payloads(
            stt_dir,
            {"model.int8.onnx": b"m", "tokens.txt": b"t", "silero_vad.onnx": b"v"},
        )
        readiness = md.get_voice_model_readiness(tts_dir, stt_dir)
        assert readiness["stt_ready"] is True
        assert readiness["vad_ready"] is True
        assert readiness["all_ready"] is True
    assert readiness["summary_zh"] == "语音合成（GPT-SoVITS v2ProPlus）与听音识别已就绪"
    assert readiness["stt_status_zh"] == "已就绪"
    assert readiness["missing_bundles"] == []


async def test_download_missing_only_filters_ready_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    web = _FakeWeb()
    _fixture_archives(web)
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"
    _write_payloads(
        stt_dir,
        {"model.int8.onnx": b"existing", "tokens.txt": b"existing"},
    )

    report = await md.download_missing_voice_models_async(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="all",
        mirror_mode="global",
        transport=httpx.MockTransport(web.handler),
    )

    assert report["success"] is True
    assert report["skipped"] == ["sensevoice"]
    assert report["downloaded"] == ["silero_vad"]
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"existing"
    assert (stt_dir / "silero_vad.onnx").read_bytes() == b"SILERO-VAD-ONNX"
    assert report["readiness"]["stt_all_ready"] is True
    assert report["readiness"]["all_ready"] is False
    assert not any("sv-test.tar.bz2" in url for url, _ in web.calls)

    # force=True re-downloads the already-ready sensevoice bundle too.
    web.calls.clear()
    forced = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="all",
        mirror_mode="global",
        force=True,
        transport=httpx.MockTransport(web.handler),
    )
    assert forced["success"] is True
    assert forced["skipped"] == []
    assert set(forced["downloaded"]) == {"sensevoice", "silero_vad"}
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"SENSEVOICE-MODEL"


# ---------------------------------------------------------------------------
# Archive + raw ONNX install, parallel ranges, progress stages
# ---------------------------------------------------------------------------


def test_archive_and_raw_onnx_install_with_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "MIN_PARALLEL_BYTES", 64)
    monkeypatch.setattr(md, "CHUNK_SIZE_BYTES", 64)
    web = _FakeWeb()
    payloads = _fixture_archives(web)
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"
    events: list[tuple[str, str, int, int, str]] = []
    progress_lock = threading.Lock()

    def on_progress(bundle_id: str, label: str, done: int, total: int, stage: str) -> None:
        with progress_lock:
            events.append((bundle_id, label, done, total, stage))

    report = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="all",
        mirror_mode="global",
        progress_callback=on_progress,
        transport=httpx.MockTransport(web.handler),
    )

    assert report["success"] is True
    assert report["downloaded"] == ["sensevoice", "silero_vad"]

    assert (stt_dir / "model.int8.onnx").read_bytes() == b"SENSEVOICE-MODEL"
    assert (stt_dir / "tokens.txt").read_bytes() == b"sv-tokens"
    assert (stt_dir / "extra" / "data.bin").read_bytes() == b"extra-data"
    assert (stt_dir / "silero_vad.onnx").read_bytes() == payloads["silero"]
    _assert_no_scratch_files(tmp_path)

    stages_by_bundle: dict[str, list[str]] = {}
    for bundle_id, label, done, total, stage in events:
        assert label == "听音识别"
        assert done >= 0 and total >= 0
        stages_by_bundle.setdefault(bundle_id, []).append(stage)
    for bundle_id in ("sensevoice", "silero_vad"):
        stages = stages_by_bundle[bundle_id]
        assert stages[0] == "downloading"
        assert "verifying" in stages
        assert "installing" in stages
        assert stages[-1] == "done"

    # Parallel chunked ranges were actually issued for the archive download.
    sv_requests = [
        req for req in web.requests if _github_url(md.VOICE_BUNDLES[0]) == str(req.url)
    ]
    assert len(sv_requests) > 2
    assert any(req.headers.get("range", "").startswith("bytes=") for req in sv_requests)


# ---------------------------------------------------------------------------
# Range resume (sequential bytes=N- and parallel chunk state)
# ---------------------------------------------------------------------------


def test_sequential_range_resume_from_existing_part(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 8
    web = _FakeWeb()
    url = "https://example.test/model.onnx"
    web.route(url, payload)
    dest = tmp_path / "nested" / "model.onnx"
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(payload[:500])

    with httpx.Client(transport=httpx.MockTransport(web.handler)) as client:
        size = md._download_with_resume(
            client,
            url,
            dest,
            total_hint=len(payload),
            cancel_event=None,
            on_progress=None,
            max_workers=1,
        )

    assert size == len(payload)
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert any(rng == "bytes=500-" for _, rng in web.calls)


def test_parallel_range_resume_skips_completed_chunks(tmp_path: Path) -> None:
    payload = b"A" * 300 + b"B" * 300 + b"C" * 300
    web = _FakeWeb()
    url = "https://example.test/archive.tar.bz2"
    web.route(url, payload)
    dest = tmp_path / "archive.tar.bz2"
    part = dest.with_name(dest.name + ".part")
    state = dest.with_name(dest.name + ".part.state.json")
    # Simulate an interrupted run that already finished chunk 0 (bytes 0-299).
    part.write_bytes(payload[:300] + b"\x00" * (len(payload) - 300))
    state.write_text(
        json.dumps({"total": len(payload), "done": [0], "source_url": url}),
        encoding="utf-8",
    )

    original_chunk = md.CHUNK_SIZE_BYTES
    original_min = md.MIN_PARALLEL_BYTES
    md.CHUNK_SIZE_BYTES = 300
    md.MIN_PARALLEL_BYTES = 100
    try:
        with httpx.Client(transport=httpx.MockTransport(web.handler)) as client:
            size = md._download_with_resume(
                client,
                url,
                dest,
                total_hint=len(payload),
                cancel_event=None,
                on_progress=None,
                max_workers=2,
            )
    finally:
        md.CHUNK_SIZE_BYTES = original_chunk
        md.MIN_PARALLEL_BYTES = original_min

    assert size == len(payload)
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert not state.exists()
    range_headers = [rng for _, rng in web.calls if rng and rng.startswith("bytes=")]
    assert "bytes=0-299" not in range_headers  # completed chunk reused
    assert "bytes=300-599" in range_headers
    assert "bytes=600-899" in range_headers


# ---------------------------------------------------------------------------
# Malicious archives: path traversal / symlink / absolute path
# ---------------------------------------------------------------------------


def _malicious_tar_bz2(mode: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        if mode == "traversal":
            data = b"evil"
            info = tarfile.TarInfo(name="../evil.txt")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        elif mode == "absolute":
            data = b"evil"
            info = tarfile.TarInfo(name="/tmp/evil.txt")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        elif mode == "symlink":
            info = tarfile.TarInfo(name="model.int8.onnx")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            archive.addfile(info)
        elif mode == "hardlink":
            info = tarfile.TarInfo(name="model.int8.onnx")
            info.type = tarfile.LNKTYPE
            info.linkname = "tokens.txt"
            archive.addfile(info)
    return buffer.getvalue()


@pytest.mark.parametrize("mode", ["traversal", "absolute", "symlink", "hardlink"])
def test_safe_extract_rejects_unsafe_tar_members(tmp_path: Path, mode: str) -> None:
    archive_path = tmp_path / f"{mode}.tar.bz2"
    archive_path.write_bytes(_malicious_tar_bz2(mode))
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(md.ModelArchiveError):
        md._safe_extract_tar(archive_path, staging)
    assert list(staging.rglob("*")) == []


def test_download_rejects_malicious_archive_without_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    web = _FakeWeb()
    web.route(_github_url(md.VOICE_BUNDLES[0]), _malicious_tar_bz2("traversal"))
    web.route(_github_url(md.VOICE_BUNDLES[1]), (500, b"err"))
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"

    report = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="global",
        transport=httpx.MockTransport(web.handler),
    )

    assert report["success"] is False
    assert "sensevoice" in report["failed"]
    assert "sensevoice" in report["errors"]
    assert not (tmp_path / "evil.txt").exists()
    assert not (stt_dir / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)


# ---------------------------------------------------------------------------
# Cancel cleanup
# ---------------------------------------------------------------------------


def test_cancel_event_aborts_and_cleans_scratch_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "CHUNK_SIZE_BYTES", 32)
    monkeypatch.setattr(md, "MIN_PARALLEL_BYTES", 16)
    web = _FakeWeb()
    _fixture_archives(web)
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"
    cancel_event = threading.Event()

    def on_progress(
        bundle_id: str, label: str, done: int, total: int, stage: str
    ) -> None:
        del bundle_id, label, total
        if stage == "downloading" and done > 0:
            cancel_event.set()

    report = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="global",
        cancel_event=cancel_event,
        progress_callback=on_progress,
        transport=httpx.MockTransport(web.handler),
        max_workers=1,
    )

    assert report["success"] is False
    assert report["cancelled"] is True
    assert report["downloaded"] == []
    assert report["message_zh"] == "已取消下载。"
    assert not (stt_dir / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)

    # Pre-set cancel event short-circuits without any HTTP request.
    web2 = _FakeWeb()
    already = threading.Event()
    already.set()
    report2 = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="global",
        cancel_event=already,
        transport=httpx.MockTransport(web2.handler),
    )
    assert report2["cancelled"] is True
    assert web2.calls == []


# ---------------------------------------------------------------------------
# Mirror ordering, fallback & HTTPS guard
# ---------------------------------------------------------------------------


def test_mirror_order_auto_probe_and_explicit_https_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    github_url = _github_url(bundle)

    with httpx.Client(transport=httpx.MockTransport(_FakeWeb().handler)) as client:
        fast = md._build_source_candidates(
            bundle,
            "auto",
            client=client,
            probe_fn=lambda _url: 10_000_000.0,
        )
        assert fast[0].url == github_url and fast[0].kind == "github"
        assert any(source.kind == "hf_mirror" for source in fast)

        slow = md._build_source_candidates(
            bundle,
            "auto",
            client=client,
            probe_fn=lambda _url: 1000.0,
        )
        assert slow[0].kind == "hf_mirror"
        assert slow[1].url == github_url
        assert slow[-1].kind == "github" and slow[-1].url != github_url

        silero_bundle = md.VOICE_BUNDLES[1]
        silero_slow = md._build_source_candidates(
            silero_bundle,
            "auto",
            client=client,
            probe_fn=lambda _url: 1000.0,
        )
        assert silero_slow[0].url == _github_url(silero_bundle)

        cn = md._build_source_candidates(bundle, "cn", client=client)
        assert cn[0].kind == "hf_mirror"
        assert cn[-1].url == github_url

        global_order = md._build_source_candidates(bundle, "global", client=client)
        assert global_order[0].url == github_url

        monkeypatch.setenv("OPENVTS_GITHUB_MIRROR", "mirror.example.com")
        explicit = md._build_source_candidates(bundle, "cn", client=client)
        assert explicit[0].url == f"https://mirror.example.com/{github_url}"
        assert explicit[1].kind == "hf_mirror"

    with pytest.raises(ValueError):
        md.normalize_github_mirror_prefix("http://insecure.example/")
    with pytest.raises(ValueError):
        md.normalize_github_mirror_prefix("https://bad host/")


def test_mirror_fallback_from_hf_to_github_mirror_to_official(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    github_url = _github_url(bundle)
    ghproxy_url = f"https://gh-proxy.com/{github_url}"
    hf_api_url = (
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true"
    )
    archive = _make_tar_bz2(
        {
            "sv-test/model.int8.onnx": b"MODEL",
            "sv-test/tokens.txt": b"TOKENS",
        }
    )
    web = _FakeWeb()
    web.route(hf_api_url, (500, b"mirror down"))
    web.route(ghproxy_url, (502, b"proxy down"))
    web.route(github_url, archive)
    web.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"

    report = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )

    assert report["success"] is True
    assert "sensevoice" in report["downloaded"]
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"MODEL"
    urls = [url for url, _ in web.calls]
    assert urls[0] == hf_api_url
    assert ghproxy_url in urls
    assert github_url in urls
    assert urls.index(hf_api_url) < urls.index(ghproxy_url) < urls.index(github_url)


def test_hf_file_mirror_install_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    hf_api_url = (
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true"
    )
    web = _FakeWeb()
    web.route(
        hf_api_url,
        [
            {"type": "directory", "path": "extra", "size": 0},
            {
                "type": "file",
                "path": "model.int8.onnx",
                "size": 5,
                "lfs": {"oid": _sha256(b"MODEL")},
            },
            {"type": "file", "path": "tokens.txt", "size": 6},
            {"type": "file", "path": "extra/phontab", "size": 4},
            {"type": "file", "path": "test_wavs/demo.wav", "size": 3},
            {"type": "file", "path": "README.md", "size": 3},
        ],
    )
    web.route(
        f"{md.HF_MIRROR_BASE}/{bundle.hf_repo}/resolve/main/model.int8.onnx", b"MODEL"
    )
    web.route(
        f"{md.HF_MIRROR_BASE}/{bundle.hf_repo}/resolve/main/tokens.txt", b"TOKENS"
    )
    web.route(
        f"{md.HF_MIRROR_BASE}/{bundle.hf_repo}/resolve/main/extra/phontab",
        b"PHON",
    )
    web.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"

    report = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )

    assert report["success"] is True
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"MODEL"
    assert (stt_dir / "tokens.txt").read_bytes() == b"TOKENS"
    assert (stt_dir / "extra" / "phontab").read_bytes() == b"PHON"
    assert not (stt_dir / "test_wavs").exists()
    assert not (stt_dir / "README.md").exists()
    _assert_no_scratch_files(tmp_path)


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------


def test_cli_download_models_dispatch_json_and_human_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from openvts_live import cli

    captured: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["kokoro"],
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

    monkeypatch.setattr(md, "download_missing_voice_models", fake_download)

    rc = cli.main(
        [
            "download-models",
            "--data-dir",
            str(tmp_path),
            "--only",
            "tts",
            "--mirror",
            "cn",
            "--json",
        ]
    )
    out = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.out)
    assert payload["success"] is True
    assert payload["readiness"]["all_ready"] is True
    assert len(captured) == 1
    call = captured[0]
    assert call["only"] == "tts"
    assert call["mirror_mode"] == "cn"
    assert call["force"] is False
    assert Path(call["tts_dir"]) == tmp_path / "tts_runtime"
    assert Path(call["stt_dir"]) == tmp_path / "models" / "stt"

    rc_human = cli.main(["download-models", "--data-dir", str(tmp_path), "--only", "all"])
    out_human = capsys.readouterr()
    assert rc_human == 0
    assert "语音包已就绪" in out_human.out
    assert "说话声音：已就绪" in out_human.out
    assert "听音识别：已就绪" in out_human.out

    def failing_download(**_kwargs: Any) -> dict[str, Any]:
        return {
            "success": False,
            "cancelled": False,
            "downloaded": [],
            "skipped": [],
            "failed": ["kokoro"],
            "errors": {"kokoro": "网络错误"},
            "readiness": {
                "tts_status_zh": "未下载",
                "stt_status_zh": "未下载",
                "summary_zh": "说话声音未下载，听音识别未下载",
            },
            "message_zh": "语音包下载失败：网络错误",
        }

    monkeypatch.setattr(md, "download_missing_voice_models", failing_download)
    rc_fail = cli.main(["download-models", "--data-dir", str(tmp_path)])
    out_fail = capsys.readouterr()
    assert rc_fail == 1
    assert "语音包下载失败" in out_fail.out


def test_cli_parser_exposes_download_models_options() -> None:
    from openvts_live.cli import _build_parser

    parser = _build_parser()
    args = parser.parse_args(
        [
            "download-models",
            "--data-dir",
            "./custom",
            "--only",
            "stt",
            "--mirror",
            "global",
            "--force",
            "--json",
        ]
    )
    assert args.command == "download-models"
    assert args.data_dir == "./custom"
    assert args.only == "stt"
    assert args.mirror == "global"
    assert args.force is True
    assert args.json is True


# ---------------------------------------------------------------------------
# Engine reload & orchestrator hot reload
# ---------------------------------------------------------------------------


def test_voicelab_engine_stays_retired_even_with_legacy_checkpoints(tmp_path: Path) -> None:
    from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

    engine = OpenVoiceMixerTTSEngine(runtime_dir=tmp_path)
    assert engine.is_real_model_ready() is False
    assert engine.runtime_status()["removed"] is True

    _write_voicelab_ready(tmp_path, languages=("zh", "en-default"))
    # 0.7.8: retired stub never claims ready and preserves legacy checkpoints on disk.
    assert engine.is_real_model_ready() is False
    assert (tmp_path / ".voicelab_ready.json").is_file()


async def test_orchestrator_reload_voice_models_after_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openvts_live.runtime.orchestrator as orch_mod
    from openvts_live.llm.client import DirectLLMClient
    from openvts_live.models.assets import CharacterPreset, RolePersona
    from openvts_live.models.config import AppConfig, AudioConfig, LLMConfig, LLMProtocol

    cfg = AppConfig(
        data_dir=str(tmp_path),
        llm=LLMConfig(
            provider_id="deepseek",
            protocol=LLMProtocol.OPENAI_CHAT,
            base_url="https://mock.llm.local/v1",
            api_key="k",
        ),
        audio=AudioConfig(
            tts_runtime_dir=str(tmp_path / "tts_runtime"),
            stt_models_dir=str(tmp_path / "stt"),
        ),
    )
    persona = RolePersona(id="p1", name="小星")
    preset = CharacterPreset(
        id="preset-1",
        name="小星",
        persona_id="p1",
        voice_pack_id="v1",
        long_term_vault_id="vault-1",
    )
    memory = orch_mod.MemoryService(base_dir=tmp_path)

    class _ReloadableEngine:
        def __init__(self) -> None:
            self._ready = False

        def is_real_model_ready(self) -> bool:
            return self._ready

        def reload(self) -> bool:
            self._ready = True
            return True

    engine = _ReloadableEngine()

    class _TtsStub:
        def __init__(self, synth: Any) -> None:
            self._synthesizer = synth
            self._speaking_state_callback = None

        def set_speaking_state_callback(self, cb: Any) -> None:
            self._speaking_state_callback = cb

    class _ReadyASR:
        backend_name = "sensevoice-sherpa-onnx"
        is_ready = True

    class _ReadyVAD:
        backend_name = "silero-vad"

    llm = DirectLLMClient(cfg.llm, transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    orch = orch_mod.LiveSessionOrchestrator(
        config=cfg,
        preset=preset,
        persona=persona,
        memory_service=memory,
        llm_client=llm,
        tts_service=_TtsStub(engine),  # type: ignore[arg-type]
    )
    try:
        assert engine.is_real_model_ready() is False
        assert orch.stt_service.asr.is_ready is False

        monkeypatch.setattr(
            orch_mod,
            "get_stt_model_status",
            lambda _d: {"asr_ready": True, "vad_ready": True, "ready": True},
        )
        monkeypatch.setattr(orch_mod, "create_asr", lambda *_a, **_k: _ReadyASR())
        monkeypatch.setattr(orch_mod, "create_vad", lambda *_a, **_k: _ReadyVAD())

        report = orch.reload_voice_models()
        assert report["tts_reloaded"] is True
        assert report["tts_ready"] is True
        assert report["asr_reloaded"] is True
        assert report["vad_reloaded"] is True
        assert report["asr_ready"] is True
        assert report["asr_backend"] == "sensevoice-sherpa-onnx"
        assert report["vad_backend"] == "silero-vad"
    finally:
        await orch.close()
        await memory.close()
        await llm.aclose()


# ---------------------------------------------------------------------------
# Offscreen UI: banner hidden when ready, buttons & settings badges
# ---------------------------------------------------------------------------


def test_offscreen_voice_pack_panel_visibility_and_settings_badges(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QSizePolicy

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.running_view import RunningViewWidget
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)

    panel = VoicePackPanel(repo)
    assert panel.isHidden() is False
    assert panel.action_btn.text() == "下载听音识别"
    assert "麦克风" in panel.action_btn.toolTip()
    assert panel.action_btn.isHidden() is False
    for jargon in ("ONNX", "SenseVoice", "Silero", "Kokoro", "NoopASR", "EnergyVAD", "data/models"):
        assert jargon not in panel.banner_label.text()
        assert jargon not in panel.action_btn.text()

    running = RunningViewWidget(repo)
    assert running.voice_pack_panel.isHidden() is False

    dlg = SettingsDialog(repo)
    dlg.resize(720, 640)
    dlg.tabs.setCurrentIndex(2)
    dlg.show()
    for _ in range(5):
        app.processEvents()
    assert dlg.wait_for_voice_environment_refresh(3000) is True
    settings_panel = dlg.voice_pack_panel
    assert settings_panel.isHidden() is False
    assert settings_panel.voice_badge.isHidden() is True
    assert settings_panel.hearing_badge.text() == "听音识别：未下载"
    assert "说话声音 · 标准档语音：" in dlg.voicelab_status_badge.text()
    assert "GPT-SoVITS v2ProPlus" in dlg.voicelab_status_badge.toolTip()
    assert settings_panel.action_btn.isHidden() is False
    assert settings_panel.action_btn.text() == "下载听音识别"
    assert (
        settings_panel.badges_widget.sizePolicy().horizontalPolicy()
        == QSizePolicy.Policy.Maximum
    )
    assert (
        settings_panel.voice_badge.sizePolicy().horizontalPolicy()
        == QSizePolicy.Policy.Maximum
    )
    assert (
        settings_panel.hearing_badge.sizePolicy().horizontalPolicy()
        == QSizePolicy.Policy.Maximum
    )
    assert (
        settings_panel.action_btn.sizePolicy().horizontalPolicy()
        == QSizePolicy.Policy.Maximum
    )
    assert settings_panel._spacer.isVisible() is True
    assert (
        settings_panel.badges_widget.width()
        <= settings_panel.badges_widget.sizeHint().width() + 8
    )
    assert (
        settings_panel.action_btn.width()
        <= settings_panel.action_btn.sizeHint().width() + 8
    )

    _write_voicelab_ready(tmp_path / "tts_runtime", languages=("zh",))
    _write_payloads(
        tmp_path / "models" / "stt",
        {"model.int8.onnx": b"M", "tokens.txt": b"T", "silero_vad.onnx": b"V"},
    )

    from unittest.mock import patch as _patch

    with _patch(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        return_value={"ready": True, "weights_ready": True, "code_ready": True},
    ):
        panel.refresh_state()
        assert panel.isHidden() is True
        assert panel.action_btn.isHidden() is True

        running.refresh_status()
        assert running.voice_pack_panel.isHidden() is True

        settings_panel.refresh_state()
        dlg._refresh_voicelab_status()
    app.processEvents()
    assert settings_panel.isHidden() is False
    assert settings_panel.voice_badge.isHidden() is True
    assert settings_panel.hearing_badge.text() == "听音识别：已就绪"
    assert dlg.voicelab_status_badge.text() == "说话声音 · 标准档语音：已就绪"
    assert "GPT-SoVITS v2ProPlus" in dlg.voicelab_status_badge.toolTip()
    assert settings_panel.action_btn.isHidden() is True
    assert (
        settings_panel.badges_widget.width()
        <= settings_panel.badges_widget.sizeHint().width() + 8
    )

    dlg.close()
    running.close()
    panel.close()


def test_offscreen_panel_download_button_runs_worker_and_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import voice_pack_panel as vpp
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    panel = VoicePackPanel(repo)
    finished: list[bool] = []
    panel.download_finished.connect(finished.append)

    def fake_download(**kwargs: Any) -> dict[str, Any]:
        progress_cb = kwargs["progress_callback"]
        progress_cb("sensevoice", "听音识别", 50, 100, "downloading")
        progress_cb("sensevoice", "听音识别", 100, 100, "done")
        _write_voicelab_ready(tmp_path / "tts_runtime", languages=("zh",))
        _write_payloads(
            tmp_path / "models" / "stt",
            {"model.int8.onnx": b"M", "tokens.txt": b"T", "silero_vad.onnx": b"V"},
        )
        return {
            "success": True,
            "cancelled": False,
            "downloaded": ["sensevoice", "silero_vad"],
            "skipped": [],
            "failed": [],
            "errors": {},
            "readiness": md.get_voice_model_readiness(
                kwargs["tts_dir"], kwargs["stt_dir"]
            ),
            "message_zh": "听音识别已就绪！",
        }

    monkeypatch.setattr(vpp, "download_missing_voice_models", fake_download)
    monkeypatch.setattr(
        "openvts_live.storage.gpt_sovits_assets.gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": True, "weights_ready": True, "code_ready": True},
    )
    panel.action_btn.click()
    worker = panel._worker
    assert worker is not None
    assert worker.wait(5000)
    import time

    for _ in range(20):
        app.processEvents()
        if finished:
            break
        time.sleep(0.02)
    assert finished == [True]
    assert panel.isHidden() is True
    assert panel._downloading is False
    assert not vpp._ACTIVE_MODEL_WORKERS
    panel.close()


# ---------------------------------------------------------------------------
# Review Round 1 regressions: P1-1..P1-3 and P2-2..P2-6
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _custom_bundle(bundle: md.ModelBundle, **overrides: Any) -> md.ModelBundle:
    data: dict[str, Any] = {
        "bundle_id": bundle.bundle_id,
        "kind": bundle.kind,
        "label_zh": bundle.label_zh,
        "target": bundle.target,
        "github_tag": bundle.github_tag,
        "github_filename": bundle.github_filename,
        "archive": bundle.archive,
        "archive_size": bundle.archive_size,
        "required_groups": bundle.required_groups,
        "sha256": bundle.sha256,
        "hf_repo": bundle.hf_repo,
        "hf_revision": bundle.hf_revision,
        "hf_pinned_sha256": bundle.hf_pinned_sha256,
        "hf_skip_prefixes": bundle.hf_skip_prefixes,
        "hf_skip_names": bundle.hf_skip_names,
    }
    data.update(overrides)
    return md.ModelBundle(**data)


def _register_bundle(monkeypatch: pytest.MonkeyPatch, bundle: md.ModelBundle) -> None:
    bundles = tuple(
        bundle if existing.bundle_id == bundle.bundle_id else existing
        for existing in md.VOICE_BUNDLES
    )
    monkeypatch.setattr(md, "VOICE_BUNDLES", bundles)
    monkeypatch.setattr(md, "BUNDLES_BY_ID", {b.bundle_id: b for b in bundles})
    for attr in ("SENSEVOICE_BUNDLE", "SILERO_BUNDLE"):
        if getattr(md, attr).bundle_id == bundle.bundle_id:
            monkeypatch.setattr(md, attr, bundle)


# --- P1-1: shared relative path validation, containment, HF caps ---


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "/abs/path.txt",
        "\\abs\\path.txt",
        "C:/Windows/Temp/pwn.txt",
        "C:\\Windows\\Temp\\pwn.txt",
        "D:relative.txt",
        ".downloads/clash.txt",
        ".downloads/nested/clash.txt",
        "foo:stream",
        "..\\escape.txt",
        "../escape.txt",
        "a/./b.txt",
        "a//b.txt",
        "a/b\x00c.txt",
        "a/b\x7fc.txt",
        "model.int8.onnx.part",
        "state.part.state.json",
        "model.int8.onnx.PART",
        "a/b.STATE.JSON",
        "DIR/A.Part",
    ],
)
def test_validate_relative_path_rejects_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(md.ModelDownloadError):
        md._validate_relative_path(bad_path)


def test_validate_relative_path_accepts_safe_nested_paths() -> None:
    rel = md._validate_relative_path("espeak-ng-data/lang/roa/fr.txt")
    assert rel.as_posix() == "espeak-ng-data/lang/roa/fr.txt"


def test_contained_path_rejects_escape(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(md.ModelDownloadError):
        md._contained_path(staging, PurePosixPath("..", "outside.txt"))


@pytest.mark.parametrize(
    "bad_path",
    [
        "C:/Windows/Temp/pwn.txt",
        "D:relative.txt",
        ".downloads/clash.txt",
        "foo:stream",
        "..\\escape.txt",
    ],
)
def test_hf_file_listing_rejects_path_escape_and_ads(
    monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    web = _FakeWeb()
    web.route(
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true",
        [{"type": "file", "path": bad_path, "size": 10}],
    )
    with (
        httpx.Client(transport=httpx.MockTransport(web.handler)) as client,
        pytest.raises(md.ModelDownloadError),
    ):
        md._list_hf_files(client, bundle, bundle.hf_repo)


def test_hf_file_listing_caps_file_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "MAX_HF_FILES", 3)
    bundle = md.VOICE_BUNDLES[0]
    web = _FakeWeb()
    entries = [{"type": "file", "path": f"f{i}.txt", "size": 1} for i in range(4)]
    web.route(
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true",
        entries,
    )
    with (
        httpx.Client(transport=httpx.MockTransport(web.handler)) as client,
        pytest.raises(md.ModelDownloadError, match="数量"),
    ):
        md._list_hf_files(client, bundle, bundle.hf_repo)


def test_hf_file_listing_caps_total_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "MAX_BUNDLE_TOTAL_BYTES", 100)
    bundle = md.VOICE_BUNDLES[0]
    web = _FakeWeb()
    entries = [
        {
            "type": "file",
            "path": "a.bin",
            "size": 60,
            "lfs": {"oid": _sha256(b"a" * 60)},
        },
        {
            "type": "file",
            "path": "b.bin",
            "size": 60,
            "lfs": {"oid": _sha256(b"b" * 60)},
        },
    ]
    web.route(
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true",
        entries,
    )
    with (
        httpx.Client(transport=httpx.MockTransport(web.handler)) as client,
        pytest.raises(md.ModelDownloadError, match="体积"),
    ):
        md._list_hf_files(client, bundle, bundle.hf_repo)


# --- P1-2: SHA-256 pins & pinned HF revision / LFS oid ---


def test_real_bundle_pins_are_well_formed() -> None:
    for bundle in md.VOICE_BUNDLES:
        assert bundle.sha256 and re.fullmatch(r"[0-9a-f]{64}", bundle.sha256)
        assert bundle.archive_size and bundle.archive_size > 0
    for bundle in (md.SENSEVOICE_BUNDLE,):
        assert bundle.hf_repo
        assert bundle.hf_revision and re.fullmatch(r"[0-9a-f]{40}", bundle.hf_revision)
        assert bundle.hf_revision != "main"
        assert bundle.hf_pinned_sha256
        for rel_path, digest in bundle.hf_pinned_sha256:
            assert rel_path
            assert re.fullmatch(r"[0-9a-f]{64}", digest)
    sensevoice_pins = dict(md.SENSEVOICE_BUNDLE.hf_pinned_sha256)
    assert {"model.int8.onnx", "tokens.txt"} <= set(sensevoice_pins)


def test_pinned_sha256_archive_verifies_and_rejects_tampered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    archive = _make_tar_bz2(
        {
            "sv-test/model.int8.onnx": b"MODEL-NEW",
            "sv-test/tokens.txt": b"TOKENS-NEW",
        }
    )
    pinned = _custom_bundle(bundle, archive_size=len(archive), sha256=_sha256(archive))
    _register_bundle(monkeypatch, pinned)
    tts_dir = tmp_path / "tts_runtime"
    stt_dir = tmp_path / "stt"

    web = _FakeWeb()
    web.route(_github_url(pinned), archive)
    web.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    ok = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="global",
        transport=httpx.MockTransport(web.handler),
    )
    assert ok["success"] is True
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"MODEL-NEW"

    tampered = bytearray(archive)
    tampered[-1] ^= 0xFF
    web2 = _FakeWeb()
    web2.route(_github_url(pinned), bytes(tampered))
    web2.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    bad = md.download_missing_voice_models(
        tts_dir=tts_dir,
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="global",
        force=True,
        transport=httpx.MockTransport(web2.handler),
    )
    assert bad["success"] is False
    assert "sensevoice" in bad["failed"]
    assert "校验" in bad["errors"]["sensevoice"]
    assert (stt_dir / "model.int8.onnx").read_bytes() == b"MODEL-NEW"
    _assert_no_scratch_files(tmp_path)


def test_pinned_sha256_raw_onnx_rejects_tampered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[1]
    payload = b"REAL-SILERO-ONNX"
    pinned = _custom_bundle(bundle, archive_size=len(payload), sha256=_sha256(payload))
    _register_bundle(monkeypatch, pinned)
    web = _FakeWeb()
    web.route(_github_url(pinned), b"EVIL-SILERO-ONNX")
    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=tmp_path / "stt",
        only="stt",
        mirror_mode="global",
        transport=httpx.MockTransport(web.handler),
    )
    assert report["success"] is False
    assert "silero_vad" in report["failed"]
    assert "校验" in report["errors"]["silero_vad"]
    assert not (tmp_path / "stt" / "silero_vad.onnx").exists()
    _assert_no_scratch_files(tmp_path)


def test_hf_pinned_revision_and_lfs_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    model_bytes = b"MODEL-CONTENT"
    tokens_bytes = b"TOKENS"
    pinned = _custom_bundle(
        bundle,
        hf_revision="rev-abc123",
        sha256=None,
        archive_size=None,
        hf_repo="test/sensevoice",
    )
    _register_bundle(monkeypatch, pinned)
    tree_url = (
        f"{md.HF_MIRROR_BASE}/api/models/test/sensevoice/tree/rev-abc123?recursive=true"
    )
    tree_entries = [
        {
            "type": "file",
            "path": "model.int8.onnx",
            "size": len(model_bytes),
            "lfs": {"oid": _sha256(model_bytes)},
        },
        {"type": "file", "path": "tokens.txt", "size": len(tokens_bytes)},
    ]
    resolve_base = f"{md.HF_MIRROR_BASE}/test/sensevoice/resolve/rev-abc123"

    web = _FakeWeb()
    web.route(tree_url, tree_entries)
    web.route(f"{resolve_base}/model.int8.onnx", model_bytes)
    web.route(f"{resolve_base}/tokens.txt", tokens_bytes)
    web.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    stt_dir = tmp_path / "stt"
    ok = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )
    assert ok["success"] is True
    assert (stt_dir / "model.int8.onnx").read_bytes() == model_bytes
    assert any("/tree/rev-abc123?" in url for url, _ in web.calls)
    assert any(f"{resolve_base}/model.int8.onnx" == url for url, _ in web.calls)
    assert not any("/tree/main?" in url for url, _ in web.calls)
    assert not any("/resolve/main/" in url for url, _ in web.calls)

    # Same-size tampered bytes must fail the pinned LFS sha256 check.
    web2 = _FakeWeb()
    web2.route(tree_url, tree_entries)
    web2.route(f"{resolve_base}/model.int8.onnx", b"TAMPERED-CONT")
    web2.route(f"{resolve_base}/tokens.txt", tokens_bytes)
    web2.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    stt_dir2 = tmp_path / "stt2"
    bad = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime2",
        stt_dir=stt_dir2,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web2.handler),
    )
    assert bad["success"] is False
    assert "sensevoice" in bad["failed"]
    assert "校验" in bad["errors"]["sensevoice"]
    assert not (stt_dir2 / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)


# --- P1-3: atomic multi-file install with backup/rollback + stale model.onnx ---


def test_move_payload_rollback_on_mid_install_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    target_dir = tmp_path / "stt"
    target_dir.mkdir()
    (target_dir / "tokens.txt").write_bytes(b"OLD-TOKENS")
    (target_dir / "model.onnx").write_bytes(b"OLD-MODEL")
    downloads_dir = tmp_path / ".downloads"
    payload_root = downloads_dir / "staging-sv"
    payload_root.mkdir(parents=True)
    (payload_root / "model.int8.onnx").write_bytes(b"NEW-MODEL")
    (payload_root / "tokens.txt").write_bytes(b"NEW-TOKENS")

    real_move = md._move_path
    fail_dest = target_dir / "tokens.txt"

    def flaky_move(src: Path, dest: Path) -> None:
        if Path(src).parent == payload_root and Path(dest) == fail_dest:
            raise OSError("simulated disk-full")
        real_move(Path(src), Path(dest))

    monkeypatch.setattr(md, "_move_path", flaky_move)
    with pytest.raises(OSError, match="simulated disk-full"):
        md._move_payload_into_target(bundle, payload_root, target_dir, downloads_dir)

    assert (target_dir / "tokens.txt").read_bytes() == b"OLD-TOKENS"
    assert (target_dir / "model.onnx").read_bytes() == b"OLD-MODEL"
    assert not (target_dir / "model.int8.onnx").exists()
    assert [p for p in downloads_dir.iterdir() if p.name.startswith("backup-")] == []


def test_move_payload_removes_stale_model_onnx_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    target_dir = tmp_path / "stt"
    target_dir.mkdir()
    (target_dir / "model.onnx").write_bytes(b"OLD-FLOAT-MODEL")
    (target_dir / "model.int8.onnx").write_bytes(b"OLD-INT8")
    downloads_dir = tmp_path / ".downloads"
    payload_root = downloads_dir / "staging-sv"
    payload_root.mkdir(parents=True)
    (payload_root / "model.int8.onnx").write_bytes(b"NEW-INT8")
    (payload_root / "tokens.txt").write_bytes(b"NEW-TOKENS")

    md._move_payload_into_target(bundle, payload_root, target_dir, downloads_dir)

    assert not (target_dir / "model.onnx").exists()
    assert (target_dir / "model.int8.onnx").read_bytes() == b"NEW-INT8"
    assert (target_dir / "tokens.txt").read_bytes() == b"NEW-TOKENS"
    assert [p for p in downloads_dir.iterdir() if p.name.startswith("backup-")] == []


# --- P2-2: mirror prefix hardening, downloads dir cleanup, explicit ordering ---


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "http://insecure.example/",
        "https://user:pass@evil.example/",
        "https://proxy.example/\x7fbad",
        "https://proxy.example/?x=1",
        "https://proxy.example/#frag",
        "https://proxy.example/foo=bar",
        "https://proxy.example/bad host",
    ],
)
def test_normalize_github_mirror_prefix_rejects_unsafe_values(bad_prefix: str) -> None:
    with pytest.raises(ValueError):
        md.normalize_github_mirror_prefix(bad_prefix)


def test_invalid_mirror_env_leaves_no_downloads_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setenv("OPENVTS_GITHUB_MIRROR", "http://insecure.example/")
    stt_dir = tmp_path / "stt"
    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(_FakeWeb().handler),
    )
    assert report["success"] is False
    assert "sensevoice" in report["failed"]
    assert not (stt_dir / ".downloads").exists()


# --- P2-3: HTTPS downgrade & SSRF redirect guard ---


@pytest.mark.parametrize(
    "location",
    [
        "http://mirror.example/file.bin",
        "https://127.0.0.1/file.bin",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/file.bin",
        "https://10.0.0.5/file.bin",
        "https://192.168.1.2/file.bin",
        "https://[::1]/file.bin",
        "https://0.0.0.0/file.bin",
        "https://100.64.0.1/a",
        "https://user:pass@example.com/a",
        "https://user@example.com/a",
    ],
)
def test_redirect_guard_rejects_downgrade_and_private_hosts(location: str) -> None:
    with pytest.raises(md.ModelDownloadError):
        md._validate_redirect_target(location, base_url="https://good.example/start")


def test_redirect_guard_resolves_hostnames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(md, "_resolve_host_ips", lambda _host: ["10.1.2.3"])
    with pytest.raises(md.ModelDownloadError):
        md._validate_redirect_target(
            "https://internal.example/x", base_url="https://good.example/"
        )
    monkeypatch.setattr(md, "_resolve_host_ips", lambda _host: ["93.184.216.34"])
    md._validate_redirect_target(
        "https://public.example/x", base_url="https://good.example/"
    )


def test_redirect_guard_blocks_following_in_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url.startswith(md.GITHUB_RELEASE_BASE) or url.startswith("https://gh-proxy.com/"):
            return httpx.Response(
                302, headers={"Location": "http://127.0.0.1:9999/evil.bin"}
            )
        return httpx.Response(404)

    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=tmp_path / "stt",
        only="stt",
        mirror_mode="global",
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] is False
    assert "sensevoice" in report["failed"]
    assert "不安全" in report["errors"]["sensevoice"]
    assert not any("127.0.0.1:9999" in url for url in seen)
    _assert_no_scratch_files(tmp_path)


# --- P2-4: Content-Range validation, cross-source unlink, progress dedupe ---


def test_invalid_206_content_range_rejected_in_range_download(tmp_path: Path) -> None:
    payload = b"X" * 100
    part = tmp_path / "x.part"
    part.write_bytes(b"\x00" * 100)

    def wrong_start(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            206,
            content=payload[:10],
            headers={"content-range": "bytes 5-14/100"},
        )

    def missing_header(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(206, content=payload[:10])

    for handler in (wrong_start, missing_header):
        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(md.ModelDownloadError),
        ):
            md._download_single_range_once(
                client,
                "https://example.test/x",
                part,
                0,
                9,
                cancel_event=None,
                abort_event=threading.Event(),
                on_progress=None,
            )


def test_sequential_invalid_206_restarts_from_zero_and_rejects_persistent_bad(
    tmp_path: Path,
) -> None:
    payload = b"0123456789abcdef"
    dest = tmp_path / "model.bin"
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(payload[:5])
    calls: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        calls.append(rng)
        if rng:
            return httpx.Response(206, content=b"BAD-DATA", headers={})
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        size = md._download_with_resume(
            client,
            "https://example.test/f",
            dest,
            total_hint=len(payload),
            cancel_event=None,
            on_progress=None,
            max_workers=1,
        )
    assert size == len(payload)
    assert dest.read_bytes() == payload
    assert calls == ["bytes=0-0", "bytes=5-", None]

    def always_bad(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            206,
            content=b"BAD-DATA",
            headers={"content-range": "bytes 99-106/999"},
        )

    bad_part = tmp_path / "f2.part"
    with (
        httpx.Client(transport=httpx.MockTransport(always_bad)) as client,
        pytest.raises(md.ModelDownloadError),
    ):
        md._download_sequential(
            client,
            "https://example.test/f2",
            bad_part,
            cancel_event=None,
            on_progress=None,
            expected_total=16,
        )


def test_source_switch_unlinks_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    bundle = md.VOICE_BUNDLES[0]
    target_dir = tmp_path / "stt"
    monkeypatch.setattr(
        md,
        "_build_source_candidates",
        lambda *args, **kwargs: [
            md._Source("github", "https://one.example/a", "source-1"),
            md._Source("github", "https://two.example/a", "source-2"),
        ],
    )
    seen_on_second: list[list[str]] = []
    calls = {"n": 0}

    def fake_install(
        bundle_arg: md.ModelBundle,
        target: Path,
        downloads: Path,
        url: str,
        **kwargs: Any,
    ) -> None:
        del bundle_arg, url, kwargs
        calls["n"] += 1
        if calls["n"] == 1:
            (downloads / "sv-test.tar.bz2.part").write_bytes(b"partial")
            (downloads / "sv-test.tar.bz2.part.state.json").write_text(
                "{}", encoding="utf-8"
            )
            raise md.ModelDownloadError("boom")
        seen_on_second.append(sorted(p.name for p in downloads.iterdir()))
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.int8.onnx").write_bytes(b"M")
        (target / "tokens.txt").write_bytes(b"T")

    monkeypatch.setattr(md, "_install_from_archive", fake_install)
    with httpx.Client(transport=httpx.MockTransport(_FakeWeb().handler)) as client:
        md._install_bundle(
            bundle,
            target_dir,
            mirror_mode="global",
            cancel_event=None,
            progress_callback=None,
            client=client,
            probe_fn=None,
            max_workers=1,
        )
    assert calls["n"] == 2
    assert seen_on_second == [[]]
    assert not (target_dir / ".downloads").exists()


def test_parallel_state_discards_mismatched_source_url(tmp_path: Path) -> None:
    payload = b"A" * 300 + b"B" * 300
    web = _FakeWeb()
    url = "https://example.test/archive.tar.bz2"
    web.route(url, payload)
    dest = tmp_path / "archive.tar.bz2"
    part = dest.with_name(dest.name + ".part")
    state = dest.with_name(dest.name + ".part.state.json")
    part.write_bytes(payload[:300] + b"\x00" * 300)
    state.write_text(
        json.dumps(
            {
                "total": 600,
                "done": [0],
                "source_url": "https://other.example/archive.tar.bz2",
            }
        ),
        encoding="utf-8",
    )
    original_chunk = md.CHUNK_SIZE_BYTES
    original_min = md.MIN_PARALLEL_BYTES
    md.CHUNK_SIZE_BYTES = 300
    md.MIN_PARALLEL_BYTES = 100
    try:
        with httpx.Client(transport=httpx.MockTransport(web.handler)) as client:
            size = md._download_with_resume(
                client,
                url,
                dest,
                total_hint=600,
                cancel_event=None,
                on_progress=None,
                max_workers=2,
            )
    finally:
        md.CHUNK_SIZE_BYTES = original_chunk
        md.MIN_PARALLEL_BYTES = original_min
    assert size == 600
    assert dest.read_bytes() == payload
    range_headers = [rng for _, rng in web.calls if rng and rng.startswith("bytes=")]
    assert "bytes=0-299" in range_headers


def test_bundle_progress_deduplicates_retries_and_resumed_chunks() -> None:
    bundle = md.VOICE_BUNDLES[0]
    events: list[tuple[int, int, str]] = []
    progress = md._BundleProgress(
        bundle,
        300,
        lambda _b, _l, done, total, stage: events.append((done, total, stage)),
        None,
    )
    key0 = ("chunk", 0, 99)
    key1 = ("chunk", 100, 199)
    key2 = ("chunk", 200, 299)
    progress.report(key0, 100)
    progress.report(key0, 40)
    progress.report(key0, 100)
    progress.report(key1, 100)
    progress.report(key2, 100)
    progress.report(key2, 100)
    assert progress._done == 300
    progress.emit(md.STAGE_DONE, force=True)
    assert events[-1] == (300, 300, md.STAGE_DONE)
    assert all(done <= total for done, total, _ in events)
    assert max(done for done, _, _ in events) == 300


# --- P2-5: tar member-count cap & ADS/reserved suffix checks ---


def test_safe_extract_rejects_too_many_tar_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(md, "MAX_TAR_MEMBERS", 3)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        for index in range(4):
            info = tarfile.TarInfo(name=f"f{index}.txt")
            info.size = 0
            archive.addfile(info, io.BytesIO(b""))
    archive_path = tmp_path / "many.tar.bz2"
    archive_path.write_bytes(buffer.getvalue())
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(md.ModelArchiveError, match="数量"):
        md._safe_extract_tar(archive_path, staging)


@pytest.mark.parametrize(
    "bad_name",
    ["foo:stream", ".downloads/x.txt", "a/b.part", "a/b.state.json"],
)
def test_safe_extract_rejects_ads_downloads_and_reserved_suffixes(
    tmp_path: Path, bad_name: str
) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as archive:
        info = tarfile.TarInfo(name=bad_name)
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    archive_path = tmp_path / "bad.tar.bz2"
    archive_path.write_bytes(buffer.getvalue())
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(md.ModelArchiveError):
        md._safe_extract_tar(archive_path, staging)


# --- P2-6: VoicePackPanel failure copy, stale bar, shutdown signal disconnect ---


def test_offscreen_panel_failure_hides_progress_bar_and_shows_friendly_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import voice_pack_panel as vpp
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    panel = VoicePackPanel(repo)
    finished: list[bool] = []
    panel.download_finished.connect(finished.append)

    def failing_download(**kwargs: Any) -> dict[str, Any]:
        kwargs["progress_callback"]("kokoro", "说话声音", 10, 100, "downloading")
        return {
            "success": False,
            "cancelled": False,
            "downloaded": [],
            "skipped": [],
            "failed": ["kokoro"],
            "errors": {"kokoro": "HTTP 502 Bad Gateway https://mirror.example/x"},
            "readiness": md.get_voice_model_readiness(
                kwargs["tts_dir"], kwargs["stt_dir"]
            ),
            "message_zh": "语音包下载失败：HTTP 502 Bad Gateway https://mirror.example/x",
        }

    monkeypatch.setattr(vpp, "download_missing_voice_models", failing_download)
    panel.action_btn.click()
    worker = panel._worker
    assert worker is not None
    assert worker.wait(5000)
    import time

    for _ in range(30):
        app.processEvents()
        if finished:
            break
        time.sleep(0.02)
    assert finished == [False]
    assert panel.progress_bar.isHidden() is True
    assert panel.progress_box.isHidden() is False
    assert panel.progress_label.text() == vpp.FRIENDLY_FAILURE_TEXT
    assert "HTTP" not in panel.progress_label.text()
    assert panel.action_btn.isHidden() is False
    panel.close()


def test_offscreen_shutdown_worker_disconnects_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import voice_pack_panel as vpp
    from openvts_live.ui.widgets.voice_pack_panel import VoicePackPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    repo = AssetRepository(base_dir=tmp_path)
    panel = VoicePackPanel(repo)
    finished: list[bool] = []
    panel.download_finished.connect(finished.append)
    gate = threading.Event()

    def blocking_download(**kwargs: Any) -> dict[str, Any]:
        gate.wait(5.0)
        return {
            "success": False,
            "cancelled": True,
            "downloaded": [],
            "skipped": [],
            "failed": [],
            "errors": {},
            "readiness": md.get_voice_model_readiness(
                kwargs["tts_dir"], kwargs["stt_dir"]
            ),
            "message_zh": "已取消下载。",
        }

    monkeypatch.setattr(vpp, "download_missing_voice_models", blocking_download)
    panel.action_btn.click()
    worker = panel._worker
    assert worker is not None
    label_before = panel.progress_label.text()
    panel.shutdown_worker(wait_ms=100)
    gate.set()
    assert worker.wait(5000)
    for _ in range(10):
        app.processEvents()
    assert finished == []
    assert panel.progress_label.text() == label_before
    assert not vpp._ACTIVE_MODEL_WORKERS
    panel.close()


# ---------------------------------------------------------------------------
# Round 3 regressions: P1-R1 (pinned inner HF digests), P2-R1, P2-R2
# ---------------------------------------------------------------------------


def test_hf_unpinned_missing_lfs_oid_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    tree_url = (
        f"{md.HF_MIRROR_BASE}/api/models/{bundle.hf_repo}/tree/main?recursive=true"
    )
    web = _FakeWeb()
    web.route(
        tree_url,
        [
            {"type": "file", "path": "model.int8.onnx", "size": 12},
            {"type": "file", "path": "tokens.txt", "size": 11},
        ],
    )
    stt_dir = tmp_path / "stt"
    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )
    assert report["success"] is False
    assert "sensevoice" in report["failed"]
    assert "校验" in report["errors"]["sensevoice"]
    assert not (stt_dir / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)


def test_hf_pinned_digests_verify_without_mirror_lfs_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    model_bytes = b"PINNED-MODEL"
    tokens_bytes = b"PINNED-TOKENS"
    pinned = _custom_bundle(
        bundle,
        hf_revision=None,
        sha256=None,
        archive_size=None,
        hf_repo="test/sensevoice",
        hf_pinned_sha256=(
            ("model.int8.onnx", _sha256(model_bytes)),
            ("tokens.txt", _sha256(tokens_bytes)),
        ),
    )
    _register_bundle(monkeypatch, pinned)
    tree_url = f"{md.HF_MIRROR_BASE}/api/models/test/sensevoice/tree/main?recursive=true"
    web = _FakeWeb()
    web.route(
        tree_url,
        [
            {"type": "file", "path": "model.int8.onnx", "size": len(model_bytes)},
            {"type": "file", "path": "tokens.txt", "size": len(tokens_bytes)},
        ],
    )
    base = f"{md.HF_MIRROR_BASE}/test/sensevoice/resolve/main"
    web.route(f"{base}/model.int8.onnx", model_bytes)
    web.route(f"{base}/tokens.txt", tokens_bytes)
    web.route(_github_url(md.VOICE_BUNDLES[1]), b"SILERO")
    stt_dir = tmp_path / "stt"
    ok = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )
    assert ok["success"] is True
    assert (stt_dir / "model.int8.onnx").read_bytes() == model_bytes
    assert (stt_dir / "tokens.txt").read_bytes() == tokens_bytes


def test_hf_forged_lfs_oid_fails_against_local_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    good_model = b"REAL-MODEL-1"
    evil_model = b"EVIL-MODEL-1"
    assert len(good_model) == len(evil_model)
    tokens_bytes = b"REAL-TOKENS"
    pinned = _custom_bundle(
        bundle,
        hf_revision=None,
        sha256=None,
        archive_size=None,
        hf_repo="test/sensevoice",
        hf_pinned_sha256=(
            ("model.int8.onnx", _sha256(good_model)),
            ("tokens.txt", _sha256(tokens_bytes)),
        ),
    )
    _register_bundle(monkeypatch, pinned)
    tree_url = f"{md.HF_MIRROR_BASE}/api/models/test/sensevoice/tree/main?recursive=true"
    web = _FakeWeb()
    web.route(
        tree_url,
        [
            {
                "type": "file",
                "path": "model.int8.onnx",
                "size": len(evil_model),
                "lfs": {"oid": _sha256(evil_model)},
            },
            {"type": "file", "path": "tokens.txt", "size": len(tokens_bytes)},
        ],
    )
    base = f"{md.HF_MIRROR_BASE}/test/sensevoice/resolve/main"
    web.route(f"{base}/model.int8.onnx", evil_model)
    web.route(f"{base}/tokens.txt", tokens_bytes)
    stt_dir = tmp_path / "stt"
    bad = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )
    assert bad["success"] is False
    assert "sensevoice" in bad["failed"]
    assert "校验" in bad["errors"]["sensevoice"]
    assert not (stt_dir / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)


def test_hf_listing_omitting_pinned_file_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_small_bundles(monkeypatch)
    monkeypatch.setattr(md, "_CHUNK_RETRY_ATTEMPTS", 1)
    bundle = md.VOICE_BUNDLES[0]
    pinned = _custom_bundle(
        bundle,
        hf_revision=None,
        sha256=None,
        archive_size=None,
        hf_repo="test/sensevoice",
        hf_pinned_sha256=(
            ("model.int8.onnx", _sha256(b"REAL-MODEL-1")),
            ("tokens.txt", _sha256(b"REAL-TOKENS")),
        ),
    )
    _register_bundle(monkeypatch, pinned)
    tree_url = f"{md.HF_MIRROR_BASE}/api/models/test/sensevoice/tree/main?recursive=true"
    web = _FakeWeb()
    web.route(
        tree_url,
        [
            {"type": "file", "path": "model.int8.onnx", "size": 12},
        ],
    )
    stt_dir = tmp_path / "stt"
    report = md.download_missing_voice_models(
        tts_dir=tmp_path / "tts_runtime",
        stt_dir=stt_dir,
        only="stt",
        mirror_mode="cn",
        transport=httpx.MockTransport(web.handler),
    )
    assert report["success"] is False
    assert "sensevoice" in report["failed"]
    assert not (stt_dir / "model.int8.onnx").exists()
    _assert_no_scratch_files(tmp_path)


def test_redirect_guard_fails_closed_on_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_host: str) -> list[str]:
        raise OSError("dns down")

    monkeypatch.setattr(md, "_resolve_host_ips", boom)
    with pytest.raises(md.ModelDownloadError):
        md._validate_redirect_target(
            "https://unknown.example/x", base_url="https://good.example/"
        )
    monkeypatch.setattr(md, "_resolve_host_ips", lambda _host: [])
    with pytest.raises(md.ModelDownloadError):
        md._validate_redirect_target(
            "https://unknown.example/x", base_url="https://good.example/"
        )


def test_review_r3_silero_vad_rejects_zero_byte_model(tmp_path: Path) -> None:
    from openvts_live.stt.vad import SileroVAD

    empty = tmp_path / "silero_vad.onnx"
    empty.write_bytes(b"")
    with pytest.raises((FileNotFoundError, ValueError)):
        SileroVAD(empty)

