"""Regression tests for 2b-dev-tiers-ux:
- Persistent HTTP Range resume across cancel, restart, mirror switch, corrupt bytes,
  abnormal 200/206/416/ETag responses, and insufficient disk space.
- CosyVoice3 (high) & IndexTTS 2.5 (xhigh) blank install, resume, rollback/preservation.
- Decoupling high tier from legacy OpenVoice V2 bridge while honestly reporting
  optional GPT-SoVITS anchor generator & legacy JP fallback status.
- Silent/NaN output rejection in CosyVoice3TTSEngine.
- First-run onboarding copy, resume UI hint, and single-popup/dismiss behavior.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from openvts_live.storage import cosyvoice3_assets as c3_assets
from openvts_live.storage import indextts25_assets as i25_assets
from openvts_live.storage import resumable_download as rdl
from openvts_live.storage import voice_env_guard as veg
from openvts_live.storage.storage_policy import StorageSpaceError


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_minimal_pe_x64(payload_len: int = 128) -> bytes:
    buf = bytearray(max(256, payload_len))
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 60, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", buf, 0x84, 0x8664)  # AMD64
    return bytes(buf)


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_cosyvoice3_gguf_bytes(pad_bytes: int = 1024) -> bytes:
    # Header: magic, version=3, tensor_count=0, kv_count=3
    parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<QQ", 0, 3)]
    # 1. general.architecture = "cosyvoice3-2512"
    parts.append(_pack_gguf_str("general.architecture"))
    parts.append(struct.pack("<I", 8))
    parts.append(_pack_gguf_str("cosyvoice3-2512"))
    # 2. sample_rate = 24000 (UINT32 = 4)
    parts.append(_pack_gguf_str("sample_rate"))
    parts.append(struct.pack("<II", 4, 24000))
    # 3. tokenizer.vocab.tokens = ARRAY(STRING)
    toks = ["<|endofprompt|>", "[laughter]", "[breath]"]
    parts.append(_pack_gguf_str("tokenizer.vocab.tokens"))
    parts.append(struct.pack("<IIQ", 9, 8, len(toks)))
    for t in toks:
        parts.append(_pack_gguf_str(t))
    parts.append(b"\x00" * pad_bytes)
    return b"".join(parts)


def _make_indextts25_gguf_bytes(pad_bytes: int = 1024) -> bytes:
    parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<QQ", 0, 2)]
    parts.append(_pack_gguf_str("general.architecture"))
    parts.append(struct.pack("<I", 8))
    parts.append(_pack_gguf_str("index_tts2"))
    parts.append(_pack_gguf_str("index_tts2.variant"))
    parts.append(struct.pack("<I", 8))
    parts.append(_pack_gguf_str("2.5"))
    parts.append(b"\x00" * pad_bytes)
    return b"".join(parts)


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return bio.getvalue()


def _fake_onnx_bytes(size: int = 4096) -> bytes:
    # Start with protobuf field bytes (non-HTML, non-JSON, non-LFS).
    return b"\x08\x07\x12\x08openvts!" + b"\x01" * max(0, size - 12)


# ---------------------------------------------------------------------------
# 1. Persistent HTTP Range resume & edge cases
# ---------------------------------------------------------------------------


def test_resumable_download_cancel_and_restart_resume(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 2048  # 512 KiB
    expected_sha = _sha256(payload)
    dest = tmp_path / "dl" / "model.bin"
    url = "https://mirror1.example.com/model.bin"
    seen_ranges: list[str] = []
    cancel_evt = threading.Event()
    calls = {"n": 0}

    class _ChunkStream(httpx.SyncByteStream):
        def __init__(self, data: bytes, cancel_after: int | None = None) -> None:
            self._data = data
            self._cancel_after = cancel_after

        def __iter__(self):
            sent = 0
            step = 65536
            for i in range(0, len(self._data), step):
                chunk = self._data[i : i + step]
                yield chunk
                sent += len(chunk)
                if self._cancel_after is not None and sent >= self._cancel_after:
                    cancel_evt.set()

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        rng = request.headers.get("Range", "")
        seen_ranges.append(rng)
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-", 1)[0])
            body = payload[start:]
            return httpx.Response(
                206,
                headers={
                    "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                    "Content-Length": str(len(body)),
                    "ETag": '"v1"',
                },
                stream=_ChunkStream(body),
            )
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(payload)), "ETag": '"v1"'},
            stream=_ChunkStream(payload, cancel_after=131072 if calls["n"] == 1 else None),
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(rdl.ResumableDownloadCancelled):
        rdl.download_file_resumable(
            [url],
            dest,
            label="model.bin",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            cancel_event=cancel_evt,
            client_factory=lambda: httpx.Client(transport=transport),
        )

    part = rdl.partial_file_path(dest)
    state = rdl.state_file_path(dest)
    assert part.is_file()
    assert state.is_file()
    assert 0 < part.stat().st_size < len(payload)
    first_offset = part.stat().st_size

    # Fresh cancel_event simulates process restart & resume.
    src, sz, sha = rdl.download_file_resumable(
        [url],
        dest,
        label="model.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        cancel_event=threading.Event(),
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src == url
    assert sz == len(payload)
    assert sha == expected_sha
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert not state.exists()
    assert seen_ranges[1] == f"bytes={first_offset}-"


def test_resumable_download_cross_mirror_resume_and_corrupt_cleanup(tmp_path: Path) -> None:
    payload = b"ABCD" * 32768  # 128 KiB
    expected_sha = _sha256(payload)
    dest = tmp_path / "dl" / "cross.gguf"
    m1 = "https://m1.example.com/cross.gguf"
    m2 = "https://m2.example.com/cross.gguf"

    # Seed partial 32 KiB from mirror 1.
    part = rdl.partial_file_path(dest)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(payload[:32768])
    rdl._write_resume_state(
        rdl.state_file_path(dest),
        url=m1,
        expected_size=len(payload),
        expected_sha256=expected_sha,
        total_size=len(payload),
        downloaded_bytes=32768,
        etag='"e1"',
        last_modified="",
    )

    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("Range", "")))
        if request.url.host == "m1.example.com":
            return httpx.Response(503)
        start = int(request.headers["Range"][6:].split("-", 1)[0])
        body = payload[start:]
        return httpx.Response(
            206,
            headers={
                "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                "Content-Length": str(len(body)),
            },
            content=body,
        )

    transport = httpx.MockTransport(handler)
    src, sz, sha = rdl.download_file_resumable(
        [m1, m2],
        dest,
        label="cross.gguf",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert src == m2
    assert sz == len(payload)
    assert sha == expected_sha
    assert seen == [(m1, "bytes=32768-"), (m2, "bytes=32768-")]

    # Corrupt payload MUST delete .part and .state.json.
    dest2 = tmp_path / "dl" / "bad.gguf"
    def bad_handler(_req):
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(payload))},
            content=b"X" * len(payload),
        )
    with pytest.raises(rdl.ResumableDownloadError):
        rdl.download_file_resumable(
            [m1],
            dest2,
            label="bad.gguf",
            expected_size=len(payload),
            expected_sha256=expected_sha,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(bad_handler)),
        )
    assert not rdl.partial_file_path(dest2).exists()
    assert not rdl.state_file_path(dest2).exists()


def test_resumable_download_handles_bad_206_and_200_ignore_range_and_416(tmp_path: Path) -> None:
    payload = b"0123456789ABCDEF" * 4096  # 64 KiB
    expected_sha = _sha256(payload)
    url = "https://srv.example.com/file.bin"

    # Case A: Server returns 206 with shifted Content-Range start -> reset & restart cleanly.
    dest_a = tmp_path / "a.bin"
    rdl.partial_file_path(dest_a).write_bytes(payload[:8192])
    rdl._write_resume_state(
        rdl.state_file_path(dest_a),
        url=url,
        expected_size=len(payload),
        expected_sha256=expected_sha,
        total_size=len(payload),
        downloaded_bytes=8192,
        etag='"e"',
        last_modified="",
    )
    a_calls = {"n": 0}

    def handler_a(req: httpx.Request) -> httpx.Response:
        a_calls["n"] += 1
        if a_calls["n"] == 1:
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes 100-{len(payload) - 1}/{len(payload)}"},
                content=payload[100:],
            )
        assert "Range" not in req.headers
        return httpx.Response(200, headers={"Content-Length": str(len(payload))}, content=payload)

    rdl.download_file_resumable(
        [url],
        dest_a,
        label="a.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler_a)),
    )
    assert dest_a.read_bytes() == payload
    assert a_calls["n"] == 2

    # Case B: Server ignores Range and replies 200 full body -> overwrites cleanly.
    dest_b = tmp_path / "b.bin"
    rdl.partial_file_path(dest_b).write_bytes(payload[:4096])
    rdl._write_resume_state(
        rdl.state_file_path(dest_b),
        url=url,
        expected_size=len(payload),
        expected_sha256=expected_sha,
        total_size=len(payload),
        downloaded_bytes=4096,
        etag="",
        last_modified="",
    )
    rdl.download_file_resumable(
        [url],
        dest_b,
        label="b.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200, headers={"Content-Length": str(len(payload))}, content=payload
                )
            )
        ),
    )
    assert dest_b.read_bytes() == payload

    # Case C: 416 when partial file already equals full expected size & valid SHA -> succeeds.
    dest_c = tmp_path / "c.bin"
    rdl.partial_file_path(dest_c).write_bytes(payload)
    rdl._write_resume_state(
        rdl.state_file_path(dest_c),
        url=url,
        expected_size=len(payload),
        expected_sha256=expected_sha,
        total_size=len(payload),
        downloaded_bytes=len(payload),
        etag="",
        last_modified="",
    )
    rdl.download_file_resumable(
        [url],
        dest_c,
        label="c.bin",
        expected_size=len(payload),
        expected_sha256=expected_sha,
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    416, headers={"Content-Range": f"bytes */{len(payload)}"}
                )
            )
        ),
    )
    assert dest_c.read_bytes() == payload


def test_resumable_download_preserves_part_on_space_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"Z" * 16384
    dest = tmp_path / "space.bin"
    part = rdl.partial_file_path(dest)
    part.write_bytes(payload[:4096])
    rdl._write_resume_state(
        rdl.state_file_path(dest),
        url="https://srv.example.com/space.bin",
        expected_size=len(payload),
        expected_sha256=_sha256(payload),
        total_size=len(payload),
        downloaded_bytes=4096,
        etag="",
        last_modified="",
    )

    def _boom(*_a: Any, **_kw: Any) -> None:
        raise StorageSpaceError("磁盘空间不足（mock）")

    monkeypatch.setattr(rdl, "ensure_storage_ready", _boom)
    with pytest.raises(rdl.ResumableDownloadSpaceError):
        rdl.download_file_resumable(
            ["https://srv.example.com/space.bin"],
            dest,
            label="space.bin",
            expected_size=len(payload),
            expected_sha256=_sha256(payload),
        )
    assert part.is_file()
    assert part.stat().st_size == 4096
    assert rdl.state_file_path(dest).is_file()


def test_resumable_download_rejects_html_error_page(tmp_path: Path) -> None:
    dest = tmp_path / "model.gguf"
    body = b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>"
    with pytest.raises(rdl.ResumableDownloadError):
        rdl.download_file_resumable(
            ["https://srv.example.com/model.gguf"],
            dest,
            label="model.gguf",
            expected_size=len(body),
            expected_sha256=_sha256(body),
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: httpx.Response(
                        200, headers={"Content-Type": "text/html"}, content=body
                    )
                )
            ),
        )
    assert not rdl.partial_file_path(dest).exists()


# ---------------------------------------------------------------------------
# 2. CosyVoice3 (high) & IndexTTS 2.5 (xhigh) blank install + resume + protect
# ---------------------------------------------------------------------------


def test_cosyvoice3_multifile_cancel_resumes_and_cleans_cache(tmp_path: Path) -> None:
    model_b = _make_cosyvoice3_gguf_bytes(65536)
    # > _DEFAULT_READ_SIZE (64 KiB) so partial bytes flush before cancel
    tok_b = _fake_onnx_bytes(262144)
    cam_b = _fake_onnx_bytes(8192)
    rt_zip = _make_zip_bytes(
        {
            "cosyvoice.dll": _make_minimal_pe_x64(),
            "onnxruntime.dll": _make_minimal_pe_x64(),
            "onnxruntime_providers_shared.dll": _make_minimal_pe_x64(),
        }
    )
    ggml_zip = _make_zip_bytes(
        {
            "ggml.dll": _make_minimal_pe_x64(),
            "ggml-base.dll": _make_minimal_pe_x64(),
            "ggml-vulkan.dll": _make_minimal_pe_x64(),
        }
    )
    blobs = {
        "model.gguf": model_b,
        "tok.onnx": tok_b,
        "cam.onnx": cam_b,
        "rt.zip": rt_zip,
        "ggml.zip": ggml_zip,
    }
    base = "https://mock.example.com/"
    cfg = c3_assets.CosyVoice3SourceConfig(
        model_url=base + "model.gguf",
        model_filename="model.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        speech_tokenizer_url=base + "tok.onnx",
        speech_tokenizer_filename="tok.onnx",
        speech_tokenizer_size_bytes=len(tok_b),
        speech_tokenizer_sha256=_sha256(tok_b),
        campplus_url=base + "cam.onnx",
        campplus_filename="cam.onnx",
        campplus_size_bytes=len(cam_b),
        campplus_sha256=_sha256(cam_b),
        runtime_url=base + "rt.zip",
        runtime_filename="rt.zip",
        runtime_size_bytes=len(rt_zip),
        runtime_sha256=_sha256(rt_zip),
        ggml_backend="vulkan",
        ggml_url=base + "ggml.zip",
        ggml_filename="ggml.zip",
        ggml_size_bytes=len(ggml_zip),
        ggml_sha256=_sha256(ggml_zip),
        mirror_mode="global",
    )

    cancel_evt = threading.Event()
    reqs: list[tuple[str, str]] = []

    class _Stream(httpx.SyncByteStream):
        def __init__(self, data: bytes, abort: bool) -> None:
            self._data = data
            self._abort = abort

        def __iter__(self):
            sent = 0
            for i in range(0, len(self._data), 65536):
                yield self._data[i : i + 65536]
                sent += 65536
                if self._abort and sent >= 131072:
                    cancel_evt.set()

    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.lstrip("/")
        data = blobs[name]
        rng = req.headers.get("Range", "")
        reqs.append((name, rng))
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-", 1)[0])
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
                stream=_Stream(data[start:], abort=False),
            )
        abort_now = name == "tok.onnx" and not cancel_evt.is_set()
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(data))},
            stream=_Stream(data, abort=abort_now),
        )

    rt_dir = tmp_path / "tts_runtime"
    transport = httpx.MockTransport(handler)
    with pytest.raises(c3_assets.CosyVoice3CancelledError):
        c3_assets.install_cosyvoice3_assets(
            rt_dir,
            source_config=cfg,
            cancel_event=cancel_evt,
            client_factory=lambda: httpx.Client(transport=transport),
        )

    info = c3_assets.cosyvoice3_resumable_cache_info(rt_dir)
    assert "model.gguf" in info["completed_files"]
    assert "tok.onnx" in info["partial_files"]
    assert info["partial_bytes"] > 0

    reqs.clear()
    st = c3_assets.install_cosyvoice3_assets(
        rt_dir,
        source_config=cfg,
        cancel_event=threading.Event(),
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert st["ready"] is True
    # model.gguf must NOT be re-downloaded; tok.onnx MUST resume via Range!
    assert all(name != "model.gguf" for name, _ in reqs)
    tok_ranges = [rng for name, rng in reqs if name == "tok.onnx"]
    assert tok_ranges and tok_ranges[0].startswith("bytes=")
    assert not (rt_dir / ".cosyvoice3_downloads").exists()


def test_indextts25_cancel_resumes_and_preserves_existing_install(tmp_path: Path) -> None:
    # > _DEFAULT_READ_SIZE (64 KiB) so partial bytes flush before cancel
    model_b = _make_indextts25_gguf_bytes(262144)
    cpu_zip = _make_zip_bytes({"libs/audiocpp.dll": _make_minimal_pe_x64()})
    blobs = {"index.gguf": model_b, "cpu.zip": cpu_zip}
    base = "https://mock.example.com/"
    cfg = i25_assets.Indextts25SourceConfig(
        model_url=base + "index.gguf",
        model_filename="index.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        cpu_runtime_url=base + "cpu.zip",
        cpu_runtime_filename="cpu.zip",
        cpu_runtime_size_bytes=len(cpu_zip),
        cpu_runtime_sha256=_sha256(cpu_zip),
        mirror_mode="global",
    )

    rt_dir = tmp_path / "tts_runtime"
    cancel_evt = threading.Event()
    reqs: list[tuple[str, str]] = []

    class _Stream(httpx.SyncByteStream):
        def __init__(self, data: bytes, abort: bool) -> None:
            self._data = data
            self._abort = abort

        def __iter__(self):
            sent = 0
            for i in range(0, len(self._data), 65536):
                yield self._data[i : i + 65536]
                sent += 65536
                if self._abort and sent >= 131072:
                    cancel_evt.set()

    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.lstrip("/")
        data = blobs[name]
        rng = req.headers.get("Range", "")
        reqs.append((name, rng))
        if rng.startswith("bytes="):
            start = int(rng[6:].split("-", 1)[0])
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
                stream=_Stream(data[start:], abort=False),
            )
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(data))},
            stream=_Stream(data, abort=(name == "index.gguf" and not cancel_evt.is_set())),
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(i25_assets.Indextts25CancelledError):
        i25_assets.install_indextts25_assets(
            rt_dir,
            source_config=cfg,
            cancel_event=cancel_evt,
            client_factory=lambda: httpx.Client(transport=transport),
        )
    info = i25_assets.indextts25_resumable_cache_info(rt_dir)
    assert "index.gguf" in info["partial_files"]
    assert info["partial_bytes"] > 0

    st = i25_assets.install_indextts25_assets(
        rt_dir,
        source_config=cfg,
        license_acknowledged=True,
        cancel_event=threading.Event(),
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert st["ready"] is True
    assert st["status"] == "pass"
    assert not (i25_assets.indextts25_root_dir(rt_dir) / ".downloads").exists()

    # Subsequent failed reinstall must NOT harm existing ready install.
    stamp_path = i25_assets.indextts25_ready_stamp_path(rt_dir)
    old_stamp = stamp_path.read_bytes()
    bad_cfg = i25_assets.Indextts25SourceConfig(
        model_url=base + "index.gguf",
        model_filename="index.gguf",
        model_size_bytes=len(model_b),
        model_sha256="0" * 64,
        cpu_runtime_url=base + "cpu.zip",
        cpu_runtime_filename="cpu.zip",
        cpu_runtime_size_bytes=len(cpu_zip),
        cpu_runtime_sha256=_sha256(cpu_zip),
        mirror_mode="global",
    )
    with pytest.raises(i25_assets.Indextts25ValidationError):
        i25_assets.install_indextts25_assets(
            rt_dir,
            source_config=bad_cfg,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=model_b)
                )
            ),
        )
    assert stamp_path.read_bytes() == old_stamp
    assert i25_assets.indextts25_runtime_status(rt_dir)["ready"] is True


# ---------------------------------------------------------------------------
# 3. High tier decoupled from legacy OpenVoice V2 bridge
# ---------------------------------------------------------------------------


def test_voice_env_guard_high_tier_does_not_block_on_missing_legacy_voicelab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_root = tmp_path / "app"
    data_dir = install_root / "data"
    rt_dir = data_dir / "tts_runtime"
    rt_dir.mkdir(parents=True)

    monkeypatch.setattr(
        veg,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, **_kw: {"ready": False, "reason_zh": "GPT missing"},
    )
    monkeypatch.setattr(
        veg,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": veg.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "ok",
            "path": str(install_root / "runtime" / "python" / "python.exe"),
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )

    rep = veg.check_voice_environment(
        data_dir,
        active_tier="high",
        install_root=install_root,
        deep=False,
    )
    high = rep["tiers"]["high"]
    assert high["status"] == veg.STATUS_PASS
    assert high["detail"]["language_supported"] is True
    assert high["detail"]["jp_unsupported"] is False
    assert "bridge_required" not in high["detail"]
    comp_map = {c["id"]: c for c in high["components"]}
    assert comp_map["cosyvoice3_gguf"]["required"] is True
    assert comp_map["gpt_sovits_anchor_generator"]["required"] is False
    assert comp_map["gpt_sovits_anchor_generator"]["status"] == veg.STATUS_MISSING
    assert "openvoice_v2_bridge" not in comp_map


# ---------------------------------------------------------------------------
# 4. Silent/NaN output rejection in CosyVoice3TTSEngine
# ---------------------------------------------------------------------------


def test_cosyvoice3_engine_rejects_silent_audio_as_failure(tmp_path: Path) -> None:
    from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
    from openvts_live.tts.engine import ENGINE_NAME_FALLBACK

    class _SilentWorker:
        def __init__(self) -> None:
            self.pid = 12345
            self.ready = {"sample_rate": 24000, "architecture": "cosyvoice3-2512"}
            self._frames: list[tuple[dict[str, Any], bytes]] = []

        def is_alive(self) -> bool:
            return True

        def send(self, payload: dict[str, Any]) -> None:
            req_id = payload["req_id"]
            zeros = np.zeros(2400, dtype=np.float32).tobytes()
            self._frames = [
                ({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, zeros),
                ({"type": "done", "req_id": req_id, "ok": True}, b""),
            ]

        def read_frame(self):
            return self._frames.pop(0) if self._frames else None

        def send_cancel(self, _req_id: str) -> None:
            return None

        def stderr_tail(self) -> str:
            return ""

        def close(self, **_kw: Any) -> None:
            return None

    ref_wav = tmp_path / "ref.wav"
    import wave

    with wave.open(str(ref_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes((np.ones(2400, dtype=np.int16) * 1000).tobytes())

    engine = CosyVoice3TTSEngine(
        runtime_dir=tmp_path / "rt",
        language="ZH",
        device="cpu",
        native_worker_factory=_SilentWorker,
    )
    res = engine.synthesize("你好世界", reference_wav=ref_wav, prompt_text="测试")
    assert res.engine_name == ENGINE_NAME_FALLBACK
    assert res.samples.size == 0
    assert "静音" in res.synthesis_mode_detail


# ---------------------------------------------------------------------------
# 5. Qt offscreen UI: decoupled high install, resume UI hint, onboarding copy
# ---------------------------------------------------------------------------


def _ensure_qt_app():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if app is not None else QApplication([])


def test_worker_high_tier_install_succeeds_without_legacy_voicelab_or_popen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qt_app()
    import openvts_live.ui.widgets.voice_install_dialog as vid

    data_root = tmp_path / "data"
    rt_dir = data_root / "tts_runtime"
    rt_dir.mkdir(parents=True)
    results: list[dict[str, Any]] = []
    worker = vid.VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe="python",
        cancel_event=threading.Event(),
        tier="high",
        data_root=str(data_root),
    )
    worker.completed.connect(results.append)

    monkeypatch.setattr(
        c3_assets,
        "install_cosyvoice3_assets",
        lambda *_a, **_kw: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    from openvts_live.storage import gpt_sovits_assets as gsv_assets

    monkeypatch.setattr(
        c3_assets,
        "cosyvoice3_runtime_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(
        gsv_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": False, "reason_zh": "GPT missing"},
    )
    assert not hasattr(vid, "voicelab_runtime_status")
    def _fail_popen(*_a, **_kw):
        raise AssertionError("Must not invoke bootstrap_voicelab.ps1")

    monkeypatch.setattr(vid.subprocess, "Popen", _fail_popen)
    monkeypatch.setattr(worker, "_sync_voice_env_manifest", lambda: None)

    monkeypatch.setattr(
        veg,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, **_kw: {"ready": False, "reason_zh": "GPT missing"},
    )
    monkeypatch.setattr(
        veg,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": veg.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "ok",
            "path": "python",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )

    worker._install_cosyvoice3()

    assert len(results) == 1
    payload = results[0]
    assert payload["success"] is True
    assert payload["status"]["bridge_required"] is False
    assert payload["status"]["bridge_ready"] is False
    assert payload["status"]["gpt_anchor_ready"] is False
    assert "CosyVoice3" in payload["message_zh"]
    assert "GPT-SoVITS" in payload["message_zh"]


def test_install_dialog_detects_resumable_partial_and_distinguishes_gpt_dep(
    tmp_path: Path,
) -> None:
    _ensure_qt_app()
    from openvts_live.ui.widgets.voice_install_dialog import VoiceInstallProgressDialog

    rt_dir = tmp_path / "data" / "tts_runtime"
    dl_dir = rt_dir / ".cosyvoice3_downloads"
    dl_dir.mkdir(parents=True)
    (dl_dir / "CosyVoice3-2512_Q4_K_M.gguf.part").write_bytes(b"x" * (2 * 1024 * 1024))

    dlg = VoiceInstallProgressDialog(
        tier="high",
        runtime_dir=str(rt_dir),
        data_root=tmp_path / "data",
    )
    try:
        dlg._refresh_resumable_hint()
        assert dlg.resume_hint_label.isHidden() is False
        assert "断点续传" in dlg.resume_hint_label.text()
        assert dlg.start_btn.text() == "继续下载"
        assert "GPT-SoVITS" in dlg.tier_dep_hint_label.text()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_preflight_dialog_onboarding_guide_and_single_popup_guard(
    tmp_path: Path,
) -> None:
    _ensure_qt_app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.preflight_panel import (
        _TTS_TIER_SIZE_HINT_ZH,
        PreflightDialog,
    )

    repo = AssetRepository(tmp_path / "data")
    assert "GPT-SoVITS" in _TTS_TIER_SIZE_HINT_ZH["low"]
    assert "断点续传" in _TTS_TIER_SIZE_HINT_ZH["xhigh"]
    assert "GPT-SoVITS" in _TTS_TIER_SIZE_HINT_ZH["xhigh"]

    dlg = PreflightDialog(repo, async_check=False)
    try:
        assert "连接大模型" in dlg.onboarding_guide_label.text()
        assert "选声音并试听" in dlg.onboarding_guide_label.text()
        assert "开始直播" in dlg.onboarding_guide_label.text()
        assert "听音识别与说话声音" in dlg.onboarding_guide_label.toolTip()
        assert "GPT-SoVITS" in dlg.onboarding_guide_label.toolTip()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_window_maybe_show_first_run_preflight_shows_at_most_once_per_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qt_app()
    import openvts_live.ui.window as win_mod
    from openvts_live.storage.repository import AssetRepository

    repo = AssetRepository(tmp_path / "data")
    shown: list[int] = []

    class _FakeDlg:
        def show(self) -> None:
            shown.append(1)

    dummy = SimpleNamespace(
        repo=repo,
        _startup_preflight_shown=False,
        _is_startup_preflight_all_ready=lambda: False,
        open_preflight_dialog=lambda exec_dialog=False: _FakeDlg(),
    )
    first = win_mod.OpenVTSMainWindow.maybe_show_first_run_preflight(dummy)  # type: ignore[arg-type]
    second = win_mod.OpenVTSMainWindow.maybe_show_first_run_preflight(dummy)  # type: ignore[arg-type]
    assert first is not None
    assert second is None
    assert len(shown) == 1


# ---------------------------------------------------------------------------
# 6. Repair-2: hardware/JP-bridge copy consistency & normal-user soxr path
# ---------------------------------------------------------------------------


def test_hardware_high_tier_recommendation_decoupled_from_openvoice() -> None:
    from openvts_live.storage.hardware import _format_tier_recommendation

    text = _format_tier_recommendation(
        best_gpu={"name": "AMD Radeon AI PRO R9700", "vendor": "AMD"},
        gpu_supported=True,
        gpu_support_reason="",
        effective_vram_mb=32476,
        cpu_cores=24,
        ram_mb=64900,
        recommended_tier="high",
    )
    assert "CosyVoice3" in text
    assert "OpenVoice V2" not in text
    assert "GPT-SoVITS" in text


def test_high_tier_jp_missing_bridge_guidance_avoids_dead_repair_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qt_app()
    from openvts_live.models.config import AudioConfig
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets.preflight_panel import PreflightCheckPanel

    data_dir = tmp_path / "data"
    repo = AssetRepository(data_dir)
    cfg = repo.load_config()
    cfg.audio.tts_tier = "high"
    cfg.audio.tts_language = "JP"
    repo.save_config(cfg)

    monkeypatch.setattr(
        veg,
        "_safe_call_cosyvoice3_status",
        lambda _rt: {
            "ready": True,
            "runtime_ready": True,
            "model_ready": True,
            "frontend_ready": True,
            "has_vulkan_dll": True,
            "has_cuda_dll": False,
            "ggml_backend": "vulkan",
        },
    )
    monkeypatch.setattr(veg, "_safe_call_voicelab_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        veg,
        "_safe_call_gpt_sovits_status",
        lambda _rt, **_kw: {"ready": False},
    )
    monkeypatch.setattr(
        veg,
        "_check_private_python",
        lambda _ir, python_executable=None: {
            "status": veg.STATUS_PASS,
            "valid": True,
            "exists": True,
            "state": "ok",
            "path": "python",
            "relative_path": "runtime/python/python.exe",
            "reason_zh": "",
        },
    )

    guard = veg.check_tier_readiness(
        "high",
        data_dir,
        audio_config=AudioConfig(tts_tier="high", tts_language="JP"),
    )
    assert guard["status"] == veg.STATUS_DEGRADED
    assert guard["detail"]["language_supported"] is False
    assert guard["detail"]["jp_unsupported"] is True
    assert "bridge_required" not in guard["detail"]
    assert any("日语" in r for r in guard["reasons"])
    assert any("中文（ZH）" in a and "英语（EN）" in a for a in guard["actions"])

    panel = PreflightCheckPanel(
        repo,
        async_check=False,
        hardware_report={
            "status": "ok",
            "recommended_tier": "high",
            "max_tier": "high",
            "allowed_tiers": ["low", "medium", "high"],
            "best_gpu": {
                "name": "RTX 4060",
                "vendor": "NVIDIA",
                "dedicated_vram_mb": 8192,
                "is_discrete": True,
                "is_virtual_filtered": False,
            },
            "effective_vram_mb": 8192,
            "gpu_supported": True,
        },
    )
    try:
        assert panel.statuses()["tts"] == "warn"
        assert panel._rows["tts"].action_btn.text() == "切换语言 / 检查"
        detail_text = panel._rows["tts"].detail_label.text()
        assert "日语" in detail_text and "中文（ZH）" in detail_text
    finally:
        panel.close()
        panel.deleteLater()


def test_indextts25_normal_user_path_enables_soxr_auto_provision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_b = _make_indextts25_gguf_bytes(2048)
    cpu_zip = _make_zip_bytes({"libs/audiocpp.dll": _make_minimal_pe_x64()})
    base = "https://mock.example.com/"
    cfg = i25_assets.Indextts25SourceConfig(
        model_url=base + "index.gguf",
        model_filename="index.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        cpu_runtime_url=base + "cpu.zip",
        cpu_runtime_filename="cpu.zip",
        cpu_runtime_size_bytes=len(cpu_zip),
        cpu_runtime_sha256=_sha256(cpu_zip),
        mirror_mode="global",
    )
    seen_allow_dl: list[bool] = []

    def _fake_dl(urls, dest_path, **_kw):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        data = model_b if str(dest_path).endswith(".gguf") else cpu_zip
        dest_path.write_bytes(data)
        return urls[0], len(data), _sha256(data)

    def _fake_soxr(_cpu_dir, **kw):
        seen_allow_dl.append(bool(kw.get("allow_download")))
        return {"status": "downloaded", "ok": True}

    monkeypatch.setattr(i25_assets, "_download_with_progress", _fake_dl)
    monkeypatch.setattr(i25_assets, "ensure_indextts25_private_soxr", _fake_soxr)

    rt_dir = tmp_path / "tts_runtime"
    i25_assets.install_indextts25_assets(
        rt_dir,
        source_config=cfg,
        license_acknowledged=True,
        # Normal end-user path: client_factory is omitted (None).
    )
    assert seen_allow_dl == [True]


# ---------------------------------------------------------------------------
# 7. Repair-3: settings_dialog & model_downloader high-tier hint accuracy
# ---------------------------------------------------------------------------


def test_model_downloader_summary_distinguishes_high_zh_en_from_legacy_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.storage import model_downloader as md
    from openvts_live.storage import moss_nano_assets as mn_assets
    from openvts_live.tts import cosyvoice_engine as c2_eng

    rt_dir = tmp_path / "tts_runtime"
    rt_dir.mkdir(parents=True)

    monkeypatch.setattr(
        c3_assets,
        "cosyvoice3_runtime_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan"},
    )
    monkeypatch.setattr(mn_assets, "moss_nano_runtime_status", lambda _rt: {"ready": False})
    monkeypatch.setattr(
        c2_eng, "is_cosyvoice_runtime_ready", lambda _rt: (False, False, False)
    )

    st_cv3_only = md.voicelab_runtime_status(rt_dir, verify_deps=False)
    assert st_cv3_only["cosyvoice3_ready"] is True
    assert st_cv3_only["ready"] is False
    assert st_cv3_only["removed"] is True
    assert "高档 CosyVoice3" in st_cv3_only["summary_zh"]
    assert "中/英" in st_cv3_only["summary_zh"]

    # When CosyVoice3 is absent, report legacy OpenVoice V2 as removed.
    monkeypatch.setattr(
        c3_assets,
        "cosyvoice3_runtime_status",
        lambda _rt: {"ready": False},
    )
    st_none = md.voicelab_runtime_status(rt_dir, verify_deps=False)
    assert st_none["ready"] is False
    assert st_none["removed"] is True
    assert "已移除" in st_none["summary_zh"]


def test_settings_dialog_high_tier_badge_and_hints_distinguish_zh_vs_jp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qt_app()
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.storage import gpt_sovits_assets as gsv_assets
    from openvts_live.ui.widgets import settings_dialog as sd_mod
    from openvts_live.ui.widgets.settings_dialog import SettingsDialog

    repo = AssetRepository(tmp_path / "data")
    cfg = repo.load_config()
    cfg.audio.tts_tier = "high"
    cfg.audio.tts_language = "ZH"
    repo.save_config(cfg)

    monkeypatch.setattr(
        c3_assets,
        "cosyvoice3_runtime_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan"},
    )
    monkeypatch.setattr(
        gsv_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": True, "reason_zh": ""},
    )
    monkeypatch.setattr(
        sd_mod,
        "indextts25_runtime_status",
        lambda *_a, **_kw: {"ready": True, "status": "pass", "reasons": []},
    )
    monkeypatch.setattr(
        sd_mod,
        "diagnose_indextts25_private_deps",
        lambda *_a, **_kw: {"ready": True, "missing": []},
    )
    dlg = SettingsDialog(repo)
    try:
        for lang in ("ZH", "EN"):
            lang_idx = dlg.tts_language_combo.findData(lang)
            assert lang_idx >= 0
            dlg.tts_language_combo.setCurrentIndex(lang_idx)
            dlg._config.audio.tts_language = lang  # type: ignore[assignment]
            for tier in ("low", "medium", "high", "xhigh"):
                t_idx = dlg.tts_tier_combo.findData(tier)
                assert t_idx >= 0
                dlg.tts_tier_combo.setCurrentIndex(t_idx)
                dlg._config.audio.tts_tier = tier  # type: ignore[assignment]
                st = dlg._refresh_voicelab_status()
                assert st["ready"] is True
                assert st["language_supported"] is True
                assert st["jp_unsupported"] is False
                assert "已就绪" in dlg.voicelab_status_badge.text()
                if tier == "high" and lang == "ZH":
                    assert "缺少 GPT/参考桥" not in dlg.voicelab_status_badge.text()
                    assert "补齐参考桥" not in dlg.voicelab_install_btn.text()
                    assert "GPT-SoVITS v2ProPlus" in dlg.voicelab_status_badge.toolTip()

        high_idx = dlg.tts_tier_combo.findData("high")
        if high_idx >= 0:
            dlg.tts_tier_combo.setCurrentIndex(high_idx)
        dlg._config.audio.tts_tier = "high"
        dlg._refresh_tts_device_hint()
        tip = dlg.tts_device_status_label.toolTip()
        assert "GPT-SoVITS v2ProPlus" in tip
        assert "多轨中性参考" not in tip
    finally:
        dlg.close()
        dlg.deleteLater()

    for legacy_jp in ("JP", "ja-JP"):
        cfg_jp = repo.load_config()
        cfg_jp.audio.tts_tier = "high"
        cfg_jp.audio.tts_language = legacy_jp  # type: ignore[assignment]
        repo.save_config(cfg_jp)
        dlg_jp = SettingsDialog(repo)
        try:
            for tier in ("low", "medium", "high", "xhigh"):
                t_idx = dlg_jp.tts_tier_combo.findData(tier)
                assert t_idx >= 0
                dlg_jp.tts_tier_combo.setCurrentIndex(t_idx)
                dlg_jp._config.audio.tts_tier = tier  # type: ignore[assignment]
                st = dlg_jp._refresh_voicelab_status()
                assert st["ready"] is False
                assert st["language_supported"] is False
                assert st["jp_unsupported"] is True
                assert st.get("status") == "unsupported_language"
                assert "日语（JP）暂不支持" in dlg_jp.voicelab_status_badge.text()
                assert "补齐参考桥" not in dlg_jp.voicelab_install_btn.text()
                assert "暂不开放日语" in dlg_jp.voicelab_status_badge.toolTip()
                assert "中文（ZH）" in dlg_jp.voicelab_status_badge.toolTip()
        finally:
            dlg_jp.close()
            dlg_jp.deleteLater()


# ---------------------------------------------------------------------------
# 8. Repair-2 (weight preservation): reuse installed weights & protect legacy
# ---------------------------------------------------------------------------


def test_cosyvoice3_reuses_verified_installed_weights_and_preserves_legacy_dirs(
    tmp_path: Path,
) -> None:
    model_b = _make_cosyvoice3_gguf_bytes(8192)
    tok_b = _fake_onnx_bytes(8192)
    cam_b = _fake_onnx_bytes(4096)
    rt_zip = _make_zip_bytes(
        {
            "cosyvoice.dll": _make_minimal_pe_x64(),
            "onnxruntime.dll": _make_minimal_pe_x64(),
            "onnxruntime_providers_shared.dll": _make_minimal_pe_x64(),
        }
    )
    ggml_zip = _make_zip_bytes(
        {
            "ggml.dll": _make_minimal_pe_x64(),
            "ggml-base.dll": _make_minimal_pe_x64(),
            "ggml-vulkan.dll": _make_minimal_pe_x64(),
        }
    )
    base = "https://mock.example.com/"
    cfg = c3_assets.CosyVoice3SourceConfig(
        model_url=base + "model.gguf",
        model_filename="model.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        speech_tokenizer_url=base + "tok.onnx",
        speech_tokenizer_filename="tok.onnx",
        speech_tokenizer_size_bytes=len(tok_b),
        speech_tokenizer_sha256=_sha256(tok_b),
        campplus_url=base + "cam.onnx",
        campplus_filename="cam.onnx",
        campplus_size_bytes=len(cam_b),
        campplus_sha256=_sha256(cam_b),
        runtime_url=base + "rt.zip",
        runtime_filename="rt.zip",
        runtime_size_bytes=len(rt_zip),
        runtime_sha256=_sha256(rt_zip),
        ggml_backend="vulkan",
        ggml_url=base + "ggml.zip",
        ggml_filename="ggml.zip",
        ggml_size_bytes=len(ggml_zip),
        ggml_sha256=_sha256(ggml_zip),
        mirror_mode="global",
    )

    rt_dir = tmp_path / "tts_runtime"
    c3_dir = rt_dir / "cosyvoice3_gguf"
    c3_dir.mkdir(parents=True)
    # Pre-seed verified model + frontend weights, with runtime/ missing!
    (c3_dir / "model.gguf").write_bytes(model_b)
    (c3_dir / "tok.onnx").write_bytes(tok_b)
    (c3_dir / "cam.onnx").write_bytes(cam_b)

    # Pre-seed sibling legacy/other-tier weights that MUST NOT be deleted.
    legacy_sentinels = [
        rt_dir / "gpt_sovits_v2proplus" / "weights" / "s1v3.ckpt",
        rt_dir / "moss_nano" / "MOSS-TTS-Nano-100M-ONNX" / "model.onnx",
        rt_dir / "checkpoints" / "legacy_ov2.pth",
    ]
    for p in legacy_sentinels:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"LEGACY_WEIGHT")

    requested: list[str] = []
    blobs = {"rt.zip": rt_zip, "ggml.zip": ggml_zip}

    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.lstrip("/")
        requested.append(name)
        if name not in blobs:
            raise AssertionError(f"Must NOT re-download already verified weight: {name}")
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(blobs[name]))},
            content=blobs[name],
        )

    transport = httpx.MockTransport(handler)
    st = c3_assets.install_cosyvoice3_assets(
        rt_dir,
        source_config=cfg,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert st["ready"] is True
    assert requested == ["rt.zip", "ggml.zip"]
    for p in legacy_sentinels:
        assert p.is_file() and p.read_bytes() == b"LEGACY_WEIGHT"


def test_indextts25_reuses_verified_installed_model_and_preserves_legacy_dirs(
    tmp_path: Path,
) -> None:
    model_b = _make_indextts25_gguf_bytes(8192)
    cpu_zip = _make_zip_bytes({"libs/audiocpp.dll": _make_minimal_pe_x64()})
    base = "https://mock.example.com/"
    cfg = i25_assets.Indextts25SourceConfig(
        model_url=base + "index.gguf",
        model_filename="index.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        cpu_runtime_url=base + "cpu.zip",
        cpu_runtime_filename="cpu.zip",
        cpu_runtime_size_bytes=len(cpu_zip),
        cpu_runtime_sha256=_sha256(cpu_zip),
        mirror_mode="global",
    )

    rt_dir = tmp_path / "tts_runtime"
    model_dir = (
        i25_assets.indextts25_root_dir(rt_dir).joinpath(*i25_assets.INDEXTTS25_MODELS_SUBDIR_PARTS)
    )
    model_dir.mkdir(parents=True)
    (model_dir / "index.gguf").write_bytes(model_b)

    legacy_sentinels = [
        rt_dir / "cosyvoice3_gguf" / "CosyVoice3-2512_Q4_K_M.gguf",
        rt_dir / "checkpoints" / "legacy_ov2.pth",
    ]
    for p in legacy_sentinels:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"LEGACY_WEIGHT")

    requested: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.lstrip("/")
        requested.append(name)
        if name != "cpu.zip":
            raise AssertionError(f"Must NOT re-download verified model: {name}")
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(cpu_zip))},
            content=cpu_zip,
        )

    transport = httpx.MockTransport(handler)
    st = i25_assets.install_indextts25_assets(
        rt_dir,
        source_config=cfg,
        license_acknowledged=True,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert st["ready"] is True
    assert requested == ["cpu.zip"]
    for p in legacy_sentinels:
        assert p.is_file() and p.read_bytes() == b"LEGACY_WEIGHT"


# ---------------------------------------------------------------------------
# 9. Repair-3: full offline 0-download reuse, single-file repair & Win lock
# ---------------------------------------------------------------------------


def test_cosyvoice3_full_reuse_offline_and_single_corrupt_frontend_repair(
    tmp_path: Path,
) -> None:
    model_b = _make_cosyvoice3_gguf_bytes(8192)
    tok_b = _fake_onnx_bytes(8192)
    cam_b = _fake_onnx_bytes(4096)
    rt_zip = _make_zip_bytes(
        {
            "cosyvoice.dll": _make_minimal_pe_x64(),
            "onnxruntime.dll": _make_minimal_pe_x64(),
            "onnxruntime_providers_shared.dll": _make_minimal_pe_x64(),
        }
    )
    ggml_zip = _make_zip_bytes(
        {
            "ggml.dll": _make_minimal_pe_x64(),
            "ggml-base.dll": _make_minimal_pe_x64(),
            "ggml-vulkan.dll": _make_minimal_pe_x64(),
        }
    )
    vk_spec = c3_assets.GGML_PACKAGE_SPECS["vulkan"]
    cfg = c3_assets.CosyVoice3SourceConfig(
        model_url=c3_assets.DEFAULT_MODEL_URL,
        model_filename="model.gguf",
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        speech_tokenizer_url=c3_assets.DEFAULT_SPEECH_TOKENIZER_URL,
        speech_tokenizer_filename="tok.onnx",
        speech_tokenizer_size_bytes=len(tok_b),
        speech_tokenizer_sha256=_sha256(tok_b),
        campplus_url=c3_assets.DEFAULT_CAMPPLUS_URL,
        campplus_filename="cam.onnx",
        campplus_size_bytes=len(cam_b),
        campplus_sha256=_sha256(cam_b),
        runtime_url=c3_assets.DEFAULT_RUNTIME_ZIP_URL,
        runtime_filename="rt.zip",
        runtime_size_bytes=len(rt_zip),
        runtime_sha256=_sha256(rt_zip),
        ggml_backend="vulkan",
        ggml_url=str(vk_spec["url"]),
        ggml_filename="ggml.zip",
        ggml_size_bytes=len(ggml_zip),
        ggml_sha256=_sha256(ggml_zip),
        mirror_mode="global",
    )

    rt_dir = tmp_path / "tts_runtime"
    c3_dir = rt_dir / "cosyvoice3_gguf"
    rt_bin = c3_dir / "runtime"
    rt_bin.mkdir(parents=True)
    (c3_dir / "model.gguf").write_bytes(model_b)
    (c3_dir / "tok.onnx").write_bytes(tok_b)
    (c3_dir / "cam.onnx").write_bytes(cam_b)
    for name in (
        "cosyvoice.dll",
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-vulkan.dll",
    ):
        (rt_bin / name).write_bytes(_make_minimal_pe_x64())
    (c3_dir / "ready.json").write_text(
        json.dumps(
            {
                "schema_version": c3_assets.COSYVOICE3_READY_SCHEMA_VERSION,
                "ready": True,
                "ggml_backend": "vulkan",
                "ggml_tag": c3_assets.GGML_RUNTIME_TAG,
                "cpp_tag": c3_assets.COSYVOICE3_CPP_TAG,
                "model_rel_path": "model.gguf",
                "speech_tokenizer_rel_path": "tok.onnx",
                "campplus_rel_path": "cam.onnx",
            }
        ),
        encoding="utf-8",
    )

    # 1. Offline complete re-check: 0 HTTP requests!
    def fail_any(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Offline complete reuse must make 0 HTTP calls: {req.url}")

    st_off = c3_assets.install_cosyvoice3_assets(
        rt_dir,
        source_config=cfg,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(fail_any)),
    )
    assert st_off["ready"] is True

    # 2. Pre-cancelled event must still raise CosyVoice3CancelledError
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(c3_assets.CosyVoice3CancelledError):
        c3_assets.install_cosyvoice3_assets(rt_dir, source_config=cfg, cancel_event=cancelled)

    # 3. Single corrupted frontend (cam.onnx): ONLY cam.onnx re-downloaded
    cam_path = c3_dir / "cam.onnx"
    cam_path.write_bytes(bytes([cam_b[0] ^ 0xFF]) + cam_b[1:])
    requested: list[str] = []

    def only_cam(req: httpx.Request) -> httpx.Response:
        requested.append(req.url.path)
        if not req.url.path.endswith(c3_assets.DEFAULT_CAMPPLUS_FILENAME):
            raise AssertionError(f"Must ONLY re-download campplus, got: {req.url.path}")
        return httpx.Response(200, headers={"Content-Length": str(len(cam_b))}, content=cam_b)

    st_fix = c3_assets.install_cosyvoice3_assets(
        rt_dir,
        source_config=cfg,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(only_cam)),
    )
    assert st_fix["ready"] is True
    assert len(requested) == 1
    assert cam_path.read_bytes() == cam_b
    assert (c3_dir / "model.gguf").read_bytes() == model_b
    assert (c3_dir / "tok.onnx").read_bytes() == tok_b


def test_indextts25_full_reuse_offline_and_locked_file_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_b = _make_indextts25_gguf_bytes(8192)
    pe_b = _make_minimal_pe_x64()
    cfg = i25_assets.Indextts25SourceConfig(
        model_url=i25_assets.DEFAULT_INDEXTTS25_MODEL_URL,
        model_filename=i25_assets.INDEXTTS25_MODEL_FILENAME,
        model_size_bytes=len(model_b),
        model_sha256=_sha256(model_b),
        cpu_runtime_url=i25_assets.DEFAULT_CPU_RUNTIME_ZIP_URL,
        cpu_runtime_filename=i25_assets.DEFAULT_CPU_RUNTIME_ZIP_FILENAME,
        cpu_runtime_size_bytes=1234,
        cpu_runtime_sha256="",
        mirror_mode="global",
    )

    rt_dir = tmp_path / "tts_runtime"
    i25_root = i25_assets.indextts25_root_dir(rt_dir)
    model_path = (
        i25_root.joinpath(*i25_assets.INDEXTTS25_MODELS_SUBDIR_PARTS)
        / i25_assets.INDEXTTS25_MODEL_FILENAME
    )
    cpu_dir = i25_root / i25_assets.INDEXTTS25_RUNTIME_CPU_SUBDIR
    model_path.parent.mkdir(parents=True)
    cpu_dir.mkdir(parents=True)
    model_path.write_bytes(model_b)
    (cpu_dir / "audiocpp.dll").write_bytes(pe_b)
    (i25_root / i25_assets.INDEXTTS25_READY_STAMP_NAME).write_text(
        json.dumps(
            {
                "schema_version": i25_assets.INDEXTTS25_READY_SCHEMA_VERSION,
                "ready": True,
                "audiocpp_tag": i25_assets.AUDIOCPP_RELEASE_TAG,
                "model_rel_path": (
                    f"{'/'.join(i25_assets.INDEXTTS25_MODELS_SUBDIR_PARTS)}/"
                    f"{i25_assets.INDEXTTS25_MODEL_FILENAME}"
                ),
                "soxr_status": "missing",
            }
        ),
        encoding="utf-8",
    )

    def fail_any(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Offline complete reuse must make 0 HTTP calls: {req.url}")

    # 1. Complete offline re-check: 0 HTTP calls!
    st_off = i25_assets.install_indextts25_assets(
        rt_dir,
        source_config=cfg,
        license_acknowledged=True,
        client_factory=lambda: httpx.Client(transport=httpx.MockTransport(fail_any)),
    )
    assert st_off["ready"] is True

    # 2. Simulated locked DLL (io_error from _is_valid_pe_x64): fails fast without HTTP
    orig_validate = i25_assets.validate_indextts25_runtime

    def fake_locked_validate(bin_dir, **kwargs):
        return {
            "valid": False,
            "missing": [],
            "invalid_pe": ["audiocpp.dll (io_error:[WinError 32] file in use)"],
            "dll_dir": str(bin_dir),
            "dll_path": str(Path(bin_dir) / "audiocpp.dll"),
            "server_exe": "",
            "has_vulkan_dll": False,
            "resampler": {},
        }

    monkeypatch.setattr(i25_assets, "validate_indextts25_runtime", fake_locked_validate)
    with pytest.raises(i25_assets.Indextts25AssetError, match="被占用"):
        i25_assets.install_indextts25_assets(
            rt_dir,
            source_config=cfg,
            license_acknowledged=True,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(fail_any)),
        )
    monkeypatch.setattr(i25_assets, "validate_indextts25_runtime", orig_validate)
    assert model_path.read_bytes() == model_b
    assert (cpu_dir / "audiocpp.dll").read_bytes() == pe_b


# ---------------------------------------------------------------------------
# 10. Repair-2 (fix-voice): installer error redaction & guard log paths
# ---------------------------------------------------------------------------


def _make_worker_for_error_test(tmp_path: Path, tier: str):
    _ensure_qt_app()
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    data_root = tmp_path / "data"
    runtime_dir = tmp_path / "runtime"
    data_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    worker = VoiceEngineInstallWorker(
        tier=tier,
        runtime_dir=str(runtime_dir),
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        data_root=data_root,
    )
    results: list[dict[str, Any]] = []
    worker.completed.connect(results.append)
    return worker, data_root, runtime_dir, results


def test_indextts25_install_redacts_user_message_and_exception_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import openvts_live.storage.indextts25_assets as i25_mod

    # Case 1: non-empty exc.user_message with credentialed URL, token, sig, key, Bearer
    worker, data_root, _rt, results = _make_worker_for_error_test(tmp_path / "c1", "xhigh")
    secrets_1 = (
        "FakePwd11",
        "FakeTok11",
        "FakeSig11",
        "FakeApiKey11",
        "FakeBearer1111",
    )

    def _raise_user_msg(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise i25_mod.Indextts25AssetError(
            "internal HTTP 503",
            user_message=(
                "下载返回 HTTP 503，无法拉取 "
                "https://bob:FakePwd11@mirror.example.com/model.gguf"
                "?token=FakeTok11&sig=FakeSig11 api_key=FakeApiKey11 "
                "Bearer FakeBearer1111"
            ),
        )

    monkeypatch.setattr(i25_mod, "install_indextts25_assets", _raise_user_msg)
    worker._install_indextts25()

    assert len(results) == 1
    p1 = results[0]
    assert p1["success"] is False and p1["cancelled"] is False
    msg1 = str(p1["message_zh"])
    raw1 = str(p1.get("raw_error") or "")
    log1_path = Path(str(p1.get("log_path") or ""))
    assert log1_path.is_file() and log1_path == data_root / "logs" / "launch.log"
    assert "launch.log" in msg1
    assert "HTTP 503" in msg1 and "HTTP 503" in raw1
    log1_text = log1_path.read_text(encoding="utf-8")
    for sec in secrets_1:
        assert sec not in msg1
        assert sec not in raw1
        assert sec not in log1_text

    # Case 2: plain exception fallback (no user_message)
    worker2, data_root2, _rt2, results2 = _make_worker_for_error_test(tmp_path / "c2", "xhigh")
    secrets_2 = ("FakePwd22", "FakeAcc22", "FakeInline22")

    def _raise_plain(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError(
            "远端连接超时 HTTP 404 https://carol:FakePwd22@mirror.example.com/cpu.zip"
            "?access_token=FakeAcc22 password=FakeInline22"
        )

    monkeypatch.setattr(i25_mod, "install_indextts25_assets", _raise_plain)
    worker2._install_indextts25()

    assert len(results2) == 1
    p2 = results2[0]
    assert p2["success"] is False and p2["cancelled"] is False
    msg2 = str(p2["message_zh"])
    raw2 = str(p2.get("raw_error") or "")
    log2_path = Path(str(p2.get("log_path") or ""))
    assert log2_path.is_file() and log2_path == data_root2 / "logs" / "launch.log"
    assert "launch.log" in msg2
    assert "HTTP 404" in msg2 and "HTTP 404" in raw2
    log2_text = log2_path.read_text(encoding="utf-8")
    for sec in secrets_2:
        assert sec not in msg2
        assert sec not in raw2
        assert sec not in log2_text


@pytest.mark.parametrize("guard_state", ["degraded", "missing"])
def test_cosyvoice3_guard_rejection_logs_path_and_redacts_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, guard_state: str
) -> None:
    import openvts_live.storage.cosyvoice3_assets as c3_mod
    import openvts_live.storage.voice_env_guard as veg_mod
    import openvts_live.ui.widgets.voice_install_dialog as vid

    worker, data_root, _rt, results = _make_worker_for_error_test(tmp_path / guard_state, "high")
    secret = "FakeGuardTok99"
    from openvts_live.storage import gpt_sovits_assets as gsv_mod

    monkeypatch.setattr(
        c3_mod,
        "install_cosyvoice3_assets",
        lambda *_a, **_kw: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(
        gsv_mod,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": False, "reason_zh": "GPT missing"},
    )
    assert not hasattr(vid, "voicelab_runtime_status")
    monkeypatch.setattr(
        veg_mod,
        "check_voice_environment",
        lambda *_a, **_kw: {
            "tiers": {
                "high": {
                    "status": guard_state,
                    "reasons": [
                        f"后端驱动检查失败（{guard_state}） token={secret}"
                    ],
                    "actions": ["请检查驱动"],
                }
            }
        },
    )

    worker._install_cosyvoice3()

    assert len(results) == 1
    payload = results[0]
    assert payload["success"] is False and payload["cancelled"] is False
    msg = str(payload["message_zh"])
    log_path = Path(str(payload.get("log_path") or ""))
    assert log_path.is_file() and log_path == data_root / "logs" / "launch.log"
    assert "launch.log" in msg
    assert guard_state in msg
    assert secret not in msg
    log_text = log_path.read_text(encoding="utf-8")
    assert secret not in log_text
    assert guard_state in log_text


def test_prelaunch_failure_and_moss_nano_error_redact_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import openvts_live.storage.moss_nano_assets as mn_mod

    secret_pwd = "FakePrePwd77"
    secret_tok = "FakeMossTok88"

    worker, data_root, _rt, results = _make_worker_for_error_test(tmp_path / "pre", "xhigh")
    worker._emit_prelaunch_failure(
        f"前置检查失败 https://dave:{secret_pwd}@example.com/a?token={secret_tok}",
        raw_error=f"raw_detail token={secret_tok} password={secret_pwd}",
    )
    assert len(results) == 1
    p_pre = results[0]
    assert p_pre["success"] is False
    assert secret_pwd not in str(p_pre["message_zh"])
    assert secret_tok not in str(p_pre["message_zh"])
    assert secret_pwd not in str(p_pre["raw_error"])
    assert secret_tok not in str(p_pre["raw_error"])
    assert "前置检查失败" in str(p_pre["message_zh"])
    assert (data_root / "logs" / "launch.log").is_file()
    log_pre = (data_root / "logs" / "launch.log").read_text(encoding="utf-8")
    assert secret_pwd not in log_pre and secret_tok not in log_pre

    m_worker, _m_data, _m_rt, m_results = _make_worker_for_error_test(tmp_path / "moss", "medium")
    monkeypatch.setattr(
        mn_mod,
        "install_moss_nano_assets",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError(f"下载失败 https://eve:{secret_pwd}@example.com/m?token={secret_tok}")
        ),
    )
    m_worker._install_moss_nano()
    assert len(m_results) == 1
    pm = m_results[0]
    assert pm["success"] is False
    assert "下载失败" in str(pm["message_zh"])
    assert secret_pwd not in str(pm["message_zh"]) and secret_tok not in str(pm["message_zh"])
    assert secret_pwd not in str(pm["raw_error"]) and secret_tok not in str(pm["raw_error"])


@pytest.mark.parametrize("tier", ["low", "medium"])
def test_gpt_sovits_install_redacts_install_error_and_general_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tier: str
) -> None:
    import openvts_live.storage.gpt_sovits_assets as gsv_assets
    import openvts_live.storage.gpt_sovits_installer as gsv_inst

    # Case 1: GptSovitsInstallError with fake token, credentialed URL, HTTP 502
    worker, data_root, rt_dir, results = _make_worker_for_error_test(
        tmp_path / f"{tier}_err", tier
    )
    stale_calls: list[str] = []
    monkeypatch.setattr(
        gsv_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": False, "runtime_dir": str(rt_dir)},
    )
    monkeypatch.setattr(
        gsv_assets,
        "remove_stale_gpt_sovits_ready_stamp",
        lambda p: stale_calls.append(str(p)),
    )
    secrets_1 = ("FakeGsvPwd1", "FakeGsvTok1", "FakeGsvSig1", "FakeGsvBearer11")

    def _raise_gsv_err(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise gsv_inst.GptSovitsInstallError(
            "下载 GPT-SoVITS 失败 HTTP 502 "
            "https://alice:FakeGsvPwd1@mirror.example.com/weights.zip"
            "?token=FakeGsvTok1&sig=FakeGsvSig1 Bearer FakeGsvBearer11"
        )

    monkeypatch.setattr(gsv_inst, "install_gpt_sovits_assets", _raise_gsv_err)
    worker._install_gpt_sovits()

    assert stale_calls == [str(rt_dir)]
    assert len(results) == 1
    p1 = results[0]
    assert p1["success"] is False and p1["cancelled"] is False
    msg1 = str(p1["message_zh"])
    raw1 = str(p1.get("raw_error") or "")
    log1_path = Path(str(p1.get("log_path") or ""))
    assert log1_path.is_file() and log1_path == data_root / "logs" / "launch.log"
    assert "launch.log" in msg1
    assert "HTTP 502" in msg1 and "HTTP 502" in raw1
    assert "许可" in msg1
    log1_text = log1_path.read_text(encoding="utf-8")
    for sec in secrets_1:
        assert sec not in msg1
        assert sec not in raw1
        assert sec not in log1_text

    # Case 2: general Exception with fake token, credentialed URL, HTTP 403
    worker2, data_root2, rt_dir2, results2 = _make_worker_for_error_test(
        tmp_path / f"{tier}_exc", tier
    )
    monkeypatch.setattr(
        gsv_assets,
        "gpt_sovits_runtime_status",
        lambda *_a, **_kw: {"ready": False, "runtime_dir": str(rt_dir2)},
    )
    secrets_2 = ("FakeGsvPwd2", "FakeGsvTok2", "FakeGsvKey2")

    def _raise_general(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError(
            "上游拒绝访问 HTTP 403 "
            "https://bob:FakeGsvPwd2@mirror.example.com/code.zip"
            "?access_token=FakeGsvTok2 api_key=FakeGsvKey2"
        )

    monkeypatch.setattr(gsv_inst, "install_gpt_sovits_assets", _raise_general)
    worker2._install_gpt_sovits()

    assert len(results2) == 1
    p2 = results2[0]
    assert p2["success"] is False and p2["cancelled"] is False
    msg2 = str(p2["message_zh"])
    raw2 = str(p2.get("raw_error") or "")
    log2_path = Path(str(p2.get("log_path") or ""))
    assert log2_path.is_file() and log2_path == data_root2 / "logs" / "launch.log"
    assert "launch.log" in msg2
    assert "HTTP 403" in msg2 and "HTTP 403" in raw2
    log2_text = log2_path.read_text(encoding="utf-8")
    for sec in secrets_2:
        assert sec not in msg2
        assert sec not in raw2
        assert sec not in log2_text
