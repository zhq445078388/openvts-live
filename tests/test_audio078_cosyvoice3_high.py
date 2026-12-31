"""Offline / CPU / offscreen-UI tests for quantized Fun-CosyVoice3-0.5B-2512 (`high` tier)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import struct
import threading
import wave
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from openvts_live.mcp_server.tool_docs import TOOL_SPECS
from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AppConfig
from openvts_live.storage.cosyvoice3_assets import (
    COSYVOICE3_EXPECTED_ARCH,
    COSYVOICE3_EXPECTED_SAMPLE_RATE,
    DEFAULT_CAMPPLUS_FILENAME,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_RUNTIME_ZIP_FILENAME,
    DEFAULT_SPEECH_TOKENIZER_FILENAME,
    GGML_PACKAGE_SPECS,
    GGML_RUNTIME_TAG,
    CosyVoice3CancelledError,
    CosyVoice3SourceConfig,
    CosyVoice3SourceNotConfiguredError,
    CosyVoice3ValidationError,
    cosyvoice3_ready_stamp_path,
    cosyvoice3_root_dir,
    cosyvoice3_runtime_status,
    import_cosyvoice3_from_local,
    inspect_cosyvoice3_gguf,
    install_cosyvoice3_assets,
    select_discrete_backend_from_list,
    validate_onnx_file,
    validate_runtime_bin_dir,
)
from openvts_live.storage.model_downloader import voicelab_runtime_status
from openvts_live.tts.capabilities import (
    format_tts_prompt_guidance,
    get_tts_capabilities,
    resolve_effective_tts_capabilities,
)
from openvts_live.tts.cosyvoice3_engine import (
    DEFAULT_COSYVOICE3_CHUNK_TOKENS,
    ENGINE_NAME_COSYVOICE3,
    CosyVoice3StreamChunk,
    CosyVoice3TTSEngine,
    _build_isolated_subprocess_env,
    _decode_audio_response_bytes,
    _decode_pcm16_stream_chunk,
    _is_non_speakable_input,
    format_cosyvoice3_instruction,
    strip_cosyvoice3_special_tokens,
)
from openvts_live.tts.engine import SynthesizedAudio
from openvts_live.tts.factory import create_tts_engine


def _patch_gpu_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from tests._voice_private_python import patch_gpu_hardware
    except ImportError:
        from _voice_private_python import patch_gpu_hardware

    patch_gpu_hardware(monkeypatch, vendor="AMD")


def _resolve_real_cosyvoice3_dir() -> Path | None:
    """Resolve configurable local CosyVoice3 GGUF/ONNX directory for real static audit."""
    raw = os.environ.get("OPENVTS_TEST_COSYVOICE3_DIR", "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    if (candidate / DEFAULT_MODEL_FILENAME).is_file():
        return candidate
    return None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_gguf_bytes(
    *,
    arch: str = COSYVOICE3_EXPECTED_ARCH,
    sample_rate: int = COSYVOICE3_EXPECTED_SAMPLE_RATE,
    tokens: list[str] | None = None,
    instruction_prefix: str = "You are a helpful assistant.",
) -> bytes:
    """Build a minimal valid GGUF v3 header for offline tests."""
    tok_list = (
        ["hello", "<|endofprompt|>", "[laughter]", "[breath]"]
        if tokens is None
        else list(tokens)
    )
    buf = io.BytesIO()

    def _w_str(s: str) -> None:
        raw = s.encode("utf-8")
        buf.write(struct.pack("<Q", len(raw)))
        buf.write(raw)

    buf.write(b"GGUF")
    buf.write(struct.pack("<I", 3))  # version 3
    buf.write(struct.pack("<Q", 0))  # tensor_count
    buf.write(struct.pack("<Q", 4))  # kv_count

    _w_str("general.architecture")
    buf.write(struct.pack("<I", 8))  # STRING
    _w_str(arch)

    _w_str("sample_rate")
    buf.write(struct.pack("<I", 4))  # UINT32
    buf.write(struct.pack("<I", sample_rate))

    _w_str("cosyvoice.instruction_prefix")
    buf.write(struct.pack("<I", 8))
    _w_str(instruction_prefix)

    _w_str("tokenizer.vocab.tokens")
    buf.write(struct.pack("<I", 9))  # ARRAY
    buf.write(struct.pack("<I", 8))  # STRING elements
    buf.write(struct.pack("<Q", len(tok_list)))
    for t in tok_list:
        _w_str(t)

    buf.write(b"\x00" * 64)
    return buf.getvalue()


def _make_onnx_bytes() -> bytes:
    return b"\x08\x07\x12\x07pytorch" + b"\x00" * 2048


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return bio.getvalue()


def _make_offline_fixture(
    base: Path, *, ggml_backend: str = "vulkan"
) -> tuple[Path, CosyVoice3SourceConfig]:
    base.mkdir(parents=True, exist_ok=True)
    model_b = _make_gguf_bytes()
    tok_b = _make_onnx_bytes()
    cam_b = _make_onnx_bytes() + b"\x01"
    rt_zip_b = _make_zip_bytes(
        {
            "cosyvoice-server.exe": b"MZ-server",
            "cosyvoice-cli.exe": b"MZ-cli",
            "cosyvoice.dll": b"MZ-cosy",
            "onnxruntime.dll": b"MZ-ort",
            "onnxruntime_providers_shared.dll": b"MZ-ort-shared",
        }
    )
    ggml_entries = {"ggml.dll": b"MZ-ggml", "ggml-base.dll": b"MZ-base"}
    if ggml_backend == "vulkan":
        ggml_entries["ggml-vulkan.dll"] = b"MZ-vk"
    elif ggml_backend == "cuda":
        ggml_entries["ggml-cuda.dll"] = b"MZ-cu"
        ggml_entries["cudart64_12.dll"] = b"MZ-rt"
        ggml_entries["cublas64_12.dll"] = b"MZ-blas"
    ggml_zip_b = _make_zip_bytes(ggml_entries)

    (base / DEFAULT_MODEL_FILENAME).write_bytes(model_b)
    (base / DEFAULT_SPEECH_TOKENIZER_FILENAME).write_bytes(tok_b)
    (base / DEFAULT_CAMPPLUS_FILENAME).write_bytes(cam_b)
    (base / DEFAULT_RUNTIME_ZIP_FILENAME).write_bytes(rt_zip_b)
    ggml_name = f"ggml-{ggml_backend}.zip"
    (base / ggml_name).write_bytes(ggml_zip_b)

    cfg = CosyVoice3SourceConfig(
        model_url=f"https://example.invalid/{DEFAULT_MODEL_FILENAME}",
        model_filename=DEFAULT_MODEL_FILENAME,
        model_size_bytes=len(model_b),
        model_sha256=_sha256_bytes(model_b),
        speech_tokenizer_url=f"https://example.invalid/{DEFAULT_SPEECH_TOKENIZER_FILENAME}",
        speech_tokenizer_filename=DEFAULT_SPEECH_TOKENIZER_FILENAME,
        speech_tokenizer_size_bytes=len(tok_b),
        speech_tokenizer_sha256=_sha256_bytes(tok_b),
        campplus_url=f"https://example.invalid/{DEFAULT_CAMPPLUS_FILENAME}",
        campplus_filename=DEFAULT_CAMPPLUS_FILENAME,
        campplus_size_bytes=len(cam_b),
        campplus_sha256=_sha256_bytes(cam_b),
        runtime_url=f"https://example.invalid/{DEFAULT_RUNTIME_ZIP_FILENAME}",
        runtime_filename=DEFAULT_RUNTIME_ZIP_FILENAME,
        runtime_size_bytes=len(rt_zip_b),
        runtime_sha256=_sha256_bytes(rt_zip_b),
        ggml_backend=ggml_backend,
        ggml_url=f"https://example.invalid/{ggml_name}",
        ggml_filename=ggml_name,
        ggml_size_bytes=len(ggml_zip_b),
        ggml_sha256=_sha256_bytes(ggml_zip_b),
        offline_dir=str(base),
    )
    return base, cfg


def _make_wav_file(path: Path, *, sample_rate: int = 24000, duration_sec: float = 0.25) -> Path:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(sig.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Real downloaded artifact static audit (read-only, zero exec, zero GPU)
# ---------------------------------------------------------------------------


def test_real_downloaded_cosyvoice3_static_audit() -> None:
    real_dir = _resolve_real_cosyvoice3_dir()
    if real_dir is None:
        pytest.skip(
            "set OPENVTS_TEST_COSYVOICE3_DIR to a local CosyVoice3 GGUF/ONNX directory for real static audit"
        )
    audit = inspect_cosyvoice3_gguf(real_dir / DEFAULT_MODEL_FILENAME)
    assert audit["valid"] is True
    assert audit["architecture"] == "cosyvoice3-2512"
    assert audit["sample_rate"] == 24000
    assert audit["instruction_prefix"] == "You are a helpful assistant."
    assert audit["vocab_len"] == 151924
    for tok in ("<|endofprompt|>", "[laughter]", "[breath]"):
        assert tok in audit["found_special_tokens"]

    assert validate_onnx_file(real_dir / DEFAULT_SPEECH_TOKENIZER_FILENAME)["valid"] is True
    assert validate_onnx_file(real_dir / DEFAULT_CAMPPLUS_FILENAME)["valid"] is True


# ---------------------------------------------------------------------------
# 2. Asset manager: config, validation, offline import, migration, rollback
# ---------------------------------------------------------------------------


def test_source_config_custom_mirrors_and_http_opt_in() -> None:
    env = {
        "OPENVTS_COSYVOICE3_BACKEND": "cpu",
        "OPENVTS_COSYVOICE3_MODEL_URL": "http://intranet.local/cv3.gguf",
        "OPENVTS_COSYVOICE3_MODEL_SHA256": "a" * 64,
        "OPENVTS_COSYVOICE3_ALLOW_HTTP": "1",
        "HF_ENDPOINT": "https://mirror.example",
    }
    cfg = CosyVoice3SourceConfig.from_env_and_mapping(env=env)
    assert cfg.ggml_backend == "cpu"
    assert cfg.allow_insecure_http is True
    assert cfg.model_sha256 == "a" * 64
    assert cfg.hf_endpoint == "https://mirror.example"


def test_install_rejects_http_without_opt_in_and_cuda_without_url(tmp_path: Path) -> None:
    cfg_http = CosyVoice3SourceConfig(
        model_url="http://intranet.local/cv3.gguf",
        allow_insecure_http=False,
        ggml_backend="vulkan",
        ggml_url="https://example.invalid/vk.zip",
    )
    with pytest.raises(CosyVoice3ValidationError):
        install_cosyvoice3_assets(tmp_path / "rt1", source_config=cfg_http)

    cfg_cuda = CosyVoice3SourceConfig(ggml_backend="cuda", ggml_url="")
    with pytest.raises(CosyVoice3SourceNotConfiguredError):
        install_cosyvoice3_assets(tmp_path / "rt2", source_config=cfg_cuda)


def test_validation_rejects_wrong_arch_missing_tokens_lfs_and_zip_slip(tmp_path: Path) -> None:
    bad_arch = tmp_path / "bad_arch.gguf"
    bad_arch.write_bytes(_make_gguf_bytes(arch="cosyvoice2"))
    with pytest.raises(CosyVoice3ValidationError, match="架构不匹配"):
        inspect_cosyvoice3_gguf(bad_arch)

    bad_tok = tmp_path / "bad_tok.gguf"
    bad_tok.write_bytes(_make_gguf_bytes(tokens=["hello"]))
    with pytest.raises(CosyVoice3ValidationError, match="控制标记"):
        inspect_cosyvoice3_gguf(bad_tok)

    lfs_onnx = tmp_path / "lfs.onnx"
    lfs_onnx.write_bytes(b"version https://git-lfs.github.com/spec/v1\n" + b"x" * 2048)
    with pytest.raises(CosyVoice3ValidationError, match="LFS"):
        validate_onnx_file(lfs_onnx)

    offline, cfg = _make_offline_fixture(tmp_path / "off_slip")
    slip_zip = offline / DEFAULT_RUNTIME_ZIP_FILENAME
    slip_bytes = _make_zip_bytes({"../evil.dll": b"bad"})
    slip_zip.write_bytes(slip_bytes)
    bad_cfg = replace(
        cfg,
        runtime_size_bytes=len(slip_bytes),
        runtime_sha256=_sha256_bytes(slip_bytes),
    )
    with pytest.raises(CosyVoice3ValidationError, match="不安全路径"):
        import_cosyvoice3_from_local(tmp_path / "rt_slip", source_config=bad_cfg)


def test_offline_import_portability_and_rollback_preserves_old_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gpu_hardware(monkeypatch)
    offline, cfg = _make_offline_fixture(tmp_path / "offline")
    rt_dir = tmp_path / "rt_a"
    # Pre-create legacy CosyVoice2 marker to prove it is left untouched.
    legacy_file = rt_dir / "models" / "CosyVoice2-0.5B" / "cosyvoice2.yaml"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_text("legacy: true\n", encoding="utf-8")

    st = import_cosyvoice3_from_local(rt_dir, source_config=cfg)
    assert st["ready"] is True
    assert st["ggml_backend"] == "vulkan"
    assert legacy_file.is_file()

    # Stamp contains relative paths only (no host temp directory leaked).
    stamp_text = cosyvoice3_ready_stamp_path(rt_dir).read_text(encoding="utf-8")
    assert str(rt_dir) not in stamp_text
    assert str(offline) not in stamp_text

    # Relocate runtime directory -> CV3 ready; voicelab_runtime_status is retired (ready=False)
    # and maps legacy cosyvoice_ready alias to cosyvoice3_ready (read-only compatibility).
    moved = tmp_path / "rt_moved"
    shutil.move(str(rt_dir), str(moved))
    assert cosyvoice3_runtime_status(moved)["ready"] is True
    vl_status = voicelab_runtime_status(moved)
    assert vl_status["ready"] is False
    assert vl_status["removed"] is True
    assert vl_status["cosyvoice3_ready"] is True
    assert vl_status["cosyvoice_ready"] is True
    assert vl_status["legacy_cosyvoice2_ready"] is False

    # Failed update (bad hash) MUST keep the existing working installation intact.
    bad_cfg = replace(cfg, model_sha256="0" * 64)
    with pytest.raises(CosyVoice3ValidationError):
        import_cosyvoice3_from_local(moved, source_config=bad_cfg)
    assert cosyvoice3_runtime_status(moved)["ready"] is True
    assert (cosyvoice3_root_dir(moved) / DEFAULT_MODEL_FILENAME).is_file()


def test_download_with_progress_and_cancel_preserves_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gpu_hardware(monkeypatch)
    offline, cfg = _make_offline_fixture(tmp_path / "dl_src")
    artifacts = {
        DEFAULT_MODEL_FILENAME: (offline / DEFAULT_MODEL_FILENAME).read_bytes(),
        DEFAULT_SPEECH_TOKENIZER_FILENAME: (
            offline / DEFAULT_SPEECH_TOKENIZER_FILENAME
        ).read_bytes(),
        DEFAULT_CAMPPLUS_FILENAME: (offline / DEFAULT_CAMPPLUS_FILENAME).read_bytes(),
        DEFAULT_RUNTIME_ZIP_FILENAME: (offline / DEFAULT_RUNTIME_ZIP_FILENAME).read_bytes(),
        cfg.ggml_filename: (offline / cfg.ggml_filename).read_bytes(),
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        data = artifacts.get(name)
        if data is None:
            return httpx.Response(404, text="missing")
        return httpx.Response(200, content=data, headers={"content-length": str(len(data))})

    def _client_factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(_handler))

    dl_cfg = replace(cfg, offline_dir="")
    rt_dir = tmp_path / "rt_dl"
    progress_events: list[tuple[str, int, int]] = []
    st = install_cosyvoice3_assets(
        rt_dir,
        source_config=dl_cfg,
        progress_callback=lambda lbl, got, tot, _src: progress_events.append((lbl, got, tot)),
        client_factory=_client_factory,
    )
    assert st["ready"] is True
    assert len(progress_events) >= 5

    # Cancelled re-install keeps existing runtime untouched.
    cancel_evt = threading.Event()
    cancel_evt.set()
    with pytest.raises(CosyVoice3CancelledError):
        install_cosyvoice3_assets(
            rt_dir,
            source_config=dl_cfg,
            cancel_event=cancel_evt,
            client_factory=_client_factory,
        )
    assert cosyvoice3_runtime_status(rt_dir)["ready"] is True


def test_select_discrete_backend_never_hardcodes_vulkan1() -> None:
    entries_a = [
        {"name": "auto", "description": "auto"},
        {"name": "Vulkan0", "description": "AMD Radeon(TM) Graphics"},
        {"name": "Vulkan1", "description": "AMD Radeon AI PRO R9700"},
        {"name": "CPU", "description": "CPU"},
    ]
    assert select_discrete_backend_from_list(entries_a, "gpu")[0] == "Vulkan1"

    entries_b = [
        {"name": "Vulkan0", "description": "NVIDIA GeForce RTX 4070"},
        {"name": "Vulkan1", "description": "Intel(R) UHD Graphics 770"},
        {"name": "CPU", "description": "CPU"},
    ]
    assert select_discrete_backend_from_list(entries_b, "gpu")[0] == "Vulkan0"
    assert select_discrete_backend_from_list(entries_b, "cpu")[0] == "CPU"
    assert select_discrete_backend_from_list(entries_b, "vulkan:1")[0] == "Vulkan1"

    entries_virtual = [
        {"name": "Vulkan0", "description": "Microsoft Basic Render Driver"},
        {"name": "CPU", "description": "CPU"},
    ]
    assert select_discrete_backend_from_list(entries_virtual, "gpu")[0] == "CPU"


# ---------------------------------------------------------------------------
# 3. Engine: protocol stripping, anchor/blend, streaming PCM, cancel, fallback
# ---------------------------------------------------------------------------


def test_instruction_and_special_token_helpers() -> None:
    assert (
        format_cosyvoice3_instruction(
            "You are a helpful assistant. 请用开心的语气说话。<|endofprompt|>"
        )
        == "请用开心的语气说话。"
    )
    assert format_cosyvoice3_instruction("  <|endofprompt|>  ") is None
    assert strip_cosyvoice3_special_tokens("哇！[laughter]真的吗[breath]？") == "哇！真的吗？"


def test_pcm16_odd_byte_boundary_carryover() -> None:
    raw = np.array([0, 16384, -16384, 32767], dtype="<i2").tobytes()
    p1, rem1 = _decode_pcm16_stream_chunk(raw[:3], b"")
    assert p1.size == 1 and len(rem1) == 1
    p2, rem2 = _decode_pcm16_stream_chunk(raw[3:], rem1)
    assert p2.size == 3 and rem2 == b""


def test_factory_routes_high_to_cosyvoice3_engine(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.audio.tts_tier = "high"
    cfg.audio.tts_runtime_dir = str(tmp_path / "rt")
    cfg.audio.tts_cosyvoice3_chunk_tokens = 25
    cfg.audio.tts_cosyvoice3_backend = "vulkan"
    hw = {
        "best_gpu": {
            "name": "NVIDIA GeForce RTX 4060",
            "vendor": "NVIDIA",
            "dedicated_vram_mb": 8192,
            "is_discrete": True,
            "is_virtual_filtered": False,
        },
        "cpu_cores": 8,
        "ram_mb": 16384,
    }
    eng = create_tts_engine(cfg.audio, hardware_report=hw)
    assert isinstance(eng, CosyVoice3TTSEngine)
    assert eng.chunk_tokens == 25
    assert eng.requested_device == "vulkan"


def test_engine_anchor_priority_streaming_cancel_and_cache_invalidation(tmp_path: Path) -> None:
    offline, cfg = _make_offline_fixture(tmp_path / "eng_off")
    rt_dir = tmp_path / "eng_rt"
    import_cosyvoice3_from_local(rt_dir, source_config=cfg)

    calls: list[dict[str, Any]] = []
    stream_stops = 0
    speakers_on_server: set[str] = set()

    pcm_chunk = (np.sin(np.linspace(0, 100, 1200)) * 8000.0).astype("<i2").tobytes()

    class _StreamResp(httpx.SyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        def __iter__(self) -> Iterator[bytes]:
            yield from self._chunks

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal stream_stops
        path = request.url.path
        if path == "/status":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_loaded": True,
                    "sample_rate": 24000,
                    "model_arch": "cosyvoice3-2512",
                    "frontend_available": False,
                },
            )
        if path == "/frontend/model/load":
            calls.append({"path": path, "body": json.loads(request.content)})
            return httpx.Response(200, json={"success": True})
        if path == "/speaker":
            ct = request.headers.get("content-type", "")
            if "multipart/form-data" in ct:
                raw_text = request.content.decode("latin1")
                calls.append({"path": path, "kind": "extract", "len": len(raw_text)})
                speakers_on_server.add("extracted")
                return httpx.Response(200, json={"success": True})
            body = json.loads(request.content)
            calls.append({"path": path, "kind": "gguf", "body": body})
            return httpx.Response(200, json={"success": True})
        if path == "/speaker/save":
            body = json.loads(request.content)
            Path(body["path"]).write_bytes(b"GGUF-FAKE-SPK")
            calls.append({"path": path, "body": body})
            return httpx.Response(200, json={"success": True})
        if path == "/tts":
            body = json.loads(request.content)
            calls.append({"path": path, "body": body})
            assert body["format"] == "pcm"
            if body.get("mode") == "instruct":
                assert "<|endofprompt|>" not in body["instruction"]
                assert "helpful assistant" not in body["instruction"].lower()
            # Split across odd byte boundary to verify carryover!
            return httpx.Response(
                200,
                stream=_StreamResp([pcm_chunk[:501], pcm_chunk[501:1203], pcm_chunk[1203:]]),
            )
        if path == "/tts/stop":
            stream_stops += 1
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    bridge_calls = 0

    class _FakeBridge:
        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            nonlocal bridge_calls
            bridge_calls += 1
            assert kwargs.get("speed") == 1.0
            return SynthesizedAudio(
                samples=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.1,
                engine_name="openvoice-v2-melo",
            )

        def close(self) -> None:
            pass

    # Finalized portable anchor takes priority -> bridge MUST NOT be called!
    anchor_wav = _make_wav_file(tmp_path / "anchor.wav")
    anchor_sha = _sha256_bytes(anchor_wav.read_bytes())
    vp_anchor = VoicePack(
        id="vp_anchor",
        name="Anchor",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.BUILTIN, voice_id="a", weight=1.0)
        ],
        icl_anchor={
            "enabled": True,
            "rel_path": f"anchors/{anchor_sha}.wav",
            "sha256": anchor_sha,
            "ext": ".wav",
            "ref_text": "这是定稿参考文案。",
            "engine_family": "cosyvoice3_gguf",
        },
    )

    extract_keys: set[tuple[str, str]] = set()
    extract_count = 0
    cancel_count = 0

    class _FakeAnchorWorker:
        def __init__(self) -> None:
            self._q: list[tuple[dict[str, Any], bytes]] = []
            self.alive = True
            self.proc = None

        def is_alive(self) -> bool:
            return self.alive

        def send(self, hdr: dict[str, Any], _payload: bytes = b"") -> None:
            nonlocal extract_count
            if hdr.get("cmd") != "synth":
                return
            req_id = hdr.get("req_id", "")
            k = (str(hdr.get("prompt_wav") or ""), str(hdr.get("prompt_text") or ""))
            if k in extract_keys:
                hit = True
            else:
                extract_keys.add(k)
                extract_count += 1
                hit = False
            pcm = np.full(1200, 0.03, dtype="<f4").tobytes()
            self._q.append(({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm))
            self._q.append(({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm))
            self._q.append(
                (
                    {
                        "type": "done",
                        "req_id": req_id,
                        "ok": True,
                        "cancelled": False,
                        "prompt_cache_hit": hit,
                    },
                    b"",
                )
            )

        def send_cancel(self, _req_id: str) -> None:
            nonlocal cancel_count
            cancel_count += 1

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            return self._q.pop(0) if self._q else None

        def stderr_tail(self) -> str:
            return ""

        def close(self, **_kw: Any) -> None:
            self.alive = False

    eng = CosyVoice3TTSEngine(
        runtime_dir=rt_dir,
        language="ZH",
        device="vulkan",
        chunk_tokens=20,
        native_worker_factory=_FakeAnchorWorker,
        reference_synthesizer_factory=_FakeBridge,
        icl_anchor_resolver=lambda _vp: anchor_wav,
    )

    # Capabilities are honest while ready & ZH.
    assert eng.supports_native_emotion_for(voice_profile=vp_anchor) is True
    assert eng.native_paralinguistic_token_for("laugh") == "[laughter]"
    assert eng.native_paralinguistic_token_for("inhale") == "[breath]"

    chunks = list(
        eng.synthesize_stream(
            "你好啊！",
            voice_profile=vp_anchor,
            emotion="happy",
            emotion_intensity=0.85,
        )
    )
    assert len(chunks) >= 2
    assert bridge_calls == 0

    # Re-synthesizing with same anchor reuses cached prompt (no second extract).
    extracts_before = extract_count
    res = eng.synthesize("再说一句", voice_profile=vp_anchor, stream=True)
    assert res.engine_name == ENGINE_NAME_COSYVOICE3
    assert res.cache_hit is True
    assert extract_count == extracts_before

    # Changing prompt_text invalidates prompt key -> triggers a fresh extract.
    eng.synthesize("显式1", reference_wav=anchor_wav, prompt_text="文案一", stream=False)
    extracts_mid = extract_count
    eng.synthesize("显式2", reference_wav=anchor_wav, prompt_text="文案二", stream=False)
    assert extract_count == extracts_mid + 1

    # Multi-track pack WITHOUT anchor uses OpenVoice V2 neutral bridge (ZERO extra recording).
    vp_blend = VoicePack(
        id="vp_blend",
        name="Blend",
        tracks=[
            VoiceTrack(index=0, source_type=VoiceTrackSourceType.BUILTIN, voice_id="a", weight=0.6),
            VoiceTrack(index=1, source_type=VoiceTrackSourceType.BUILTIN, voice_id="b", weight=0.4),
        ],
    )
    res_blend = eng.synthesize("混音测试", voice_profile=vp_blend, stream=False)
    assert res_blend.engine_name == ENGINE_NAME_COSYVOICE3
    assert bridge_calls == 1

    # Cancel during streaming stops promptly and sends anonymous-pipe cancel.
    stopped_flag = {"hit": False}

    def _cancel_after_first() -> bool:
        return stopped_flag["hit"]

    got = []
    for idx, ch in enumerate(
        eng.synthesize_stream("测试打断", voice_profile=vp_anchor, cancel_check=_cancel_after_first)
    ):
        got.append(ch)
        if idx == 0:
            stopped_flag["hit"] = True
    assert len(got) == 1
    assert cancel_count >= 1


def test_engine_jp_and_missing_fallback_strip_brackets(tmp_path: Path) -> None:
    fb_calls: list[dict[str, Any]] = []

    class _StubFallback:
        language = "ZH"

        def set_language(self, lang: str) -> None:
            self.language = lang

        def synthesize(self, text: str, **kwargs: Any) -> SynthesizedAudio:
            fb_calls.append({"text": text, "lang": self.language, **kwargs})
            return SynthesizedAudio(
                samples=np.full(1000, 0.05, dtype=np.float32),
                sample_rate=22050,
                duration_sec=0.045,
                engine_name="openvoice-v2-melo",
            )

        def close(self) -> None:
            pass

    eng_missing = CosyVoice3TTSEngine(runtime_dir=tmp_path / "empty_rt", language="ZH")
    eng_missing._fallback_engine = _StubFallback()  # type: ignore[assignment]
    assert eng_missing.supports_native_emotion_for() is False
    assert eng_missing.native_paralinguistic_token_for("laugh") is None
    res = eng_missing.synthesize("哇！[laughter]你好[breath]")
    assert res.warnings
    assert "[laughter]" not in fb_calls[-1]["text"]
    assert "[breath]" not in fb_calls[-1]["text"]

    # Capabilities resolve conservatively when engine is not ready.
    eff = resolve_effective_tts_capabilities(get_tts_capabilities("high"), synthesizer=eng_missing)
    assert eff.supports_native_emotion is False
    assert eff.supports_native_paralinguistic is False

    # 0.7.8: JP is explicitly unavailable and never delegates to MeloTTS JP or fallback.
    prev_fb_count = len(fb_calls)
    eng_jp = CosyVoice3TTSEngine(runtime_dir=tmp_path / "empty_rt", language="JP")
    eng_jp._fallback_engine = _StubFallback()  # type: ignore[assignment]
    res_jp = eng_jp.synthesize("こんにちは[laughter]")
    assert len(fb_calls) == prev_fb_count
    assert len(res_jp.samples) == 0
    assert "日语" in " ".join(res_jp.warnings)


def test_capabilities_tool_docs_config_and_offscreen_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gpu_hardware(monkeypatch)
    caps = get_tts_capabilities("high")
    assert "CosyVoice3" in caps.label_zh
    assert "CosyVoice3" in TOOL_SPECS["tts_speak"]["description"]
    assert "CosyVoice3" in format_tts_prompt_guidance(caps)

    cfg = AppConfig()
    assert cfg.audio.tts_cosyvoice3_backend == "vulkan"
    assert cfg.audio.tts_cosyvoice3_allow_http is False

    from openvts_live.ui.widgets.preflight_panel import tts_tier_runtime_ready

    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    install_valid_private_python(tmp_path)
    rt_dir = tmp_path / "data" / "tts_runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)

    ok, reason = tts_tier_runtime_ready(
        "high", cfg.audio.model_copy(update={"tts_runtime_dir": str(rt_dir)})
    )
    assert ok is False
    assert "CosyVoice3" in reason

    _offline, src_cfg = _make_offline_fixture(tmp_path / "pf_off")
    import_cosyvoice3_from_local(rt_dir, source_config=src_cfg)
    # Regular high tier (ZH/EN) does NOT require the legacy OV2 bridge.
    ok_nobridge_zh, _msg_nobridge_zh = tts_tier_runtime_ready(
        "high", cfg.audio.model_copy(update={"tts_runtime_dir": str(rt_dir), "tts_language": "ZH"})
    )
    assert ok_nobridge_zh is True
    # JP is not supported in 0.7.8 and must explicitly report unready (never via OpenVoice).
    ok_nobridge_jp, msg_nobridge_jp = tts_tier_runtime_ready(
        "high", cfg.audio.model_copy(update={"tts_runtime_dir": str(rt_dir), "tts_language": "JP"})
    )
    assert ok_nobridge_jp is False
    assert "日语" in msg_nobridge_jp or "JP" in msg_nobridge_jp or "暂不支持" in msg_nobridge_jp


def test_voice_install_worker_high_uses_cosyvoice3_and_handles_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    _patch_gpu_hardware(monkeypatch)
    try:
        from tests._voice_private_python import install_valid_private_python
    except ImportError:
        from _voice_private_python import install_valid_private_python

    install_valid_private_python(tmp_path)
    rt_dir = tmp_path / "data" / "tts_runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)
    called: dict[str, Any] = {}

    def _fake_install(
        runtime_dir: Any,
        *,
        source_config: Any,
        cancel_event: Any,
        progress_callback: Any,
    ) -> dict[str, Any]:
        called["runtime_dir"] = str(runtime_dir)
        called["mirror_mode"] = source_config.mirror_mode
        progress_callback("CosyVoice3-2512_Q4_K_M.gguf", 50, 100, "https://mirror.example")
        return {"ready": True, "ggml_backend": "vulkan"}

    monkeypatch.setattr(
        "openvts_live.storage.cosyvoice3_assets.install_cosyvoice3_assets",
        _fake_install,
    )
    # Negative check: secondary guard sees missing files even if installer returned ready=True.
    cancel_evt_neg = threading.Event()
    worker_neg = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe="python",
        cancel_event=cancel_evt_neg,
        tier="high",
        mirror_mode="cn",
    )
    neg_results: list[dict[str, Any]] = []
    worker_neg.completed.connect(neg_results.append)
    worker_neg.run()
    assert neg_results and neg_results[0]["success"] is False

    # Happy path: installer AND guard status agree runtime is ready (even without legacy bridge).
    monkeypatch.setattr(
        "openvts_live.storage.voice_env_guard._safe_call_cosyvoice3_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    monkeypatch.setattr(
        "openvts_live.storage.cosyvoice3_assets.cosyvoice3_runtime_status",
        lambda _rt: {"ready": True, "ggml_backend": "vulkan", "has_vulkan_dll": True},
    )
    cancel_evt = threading.Event()
    worker = VoiceEngineInstallWorker(
        runtime_dir=str(rt_dir),
        python_exe="python",
        cancel_event=cancel_evt,
        tier="high",
        mirror_mode="cn",
    )
    results: list[dict[str, Any]] = []
    worker.completed.connect(results.append)
    worker.run()
    assert results and results[0]["success"] is True
    assert called["mirror_mode"] == "cn"
    assert "CosyVoice3" in results[0]["message_zh"]


# ---------------------------------------------------------------------------
# 4. b12359 GGML pin, ct=50, non-speakable pre-intercept, pluggable ref bridge
# ---------------------------------------------------------------------------


def test_b12359_pin_and_b13800_vulkan_guard(tmp_path: Path) -> None:
    assert GGML_RUNTIME_TAG == "b12359"
    assert GGML_PACKAGE_SPECS["vulkan"]["size_bytes"] == 38_090_643
    assert (
        GGML_PACKAGE_SPECS["vulkan"]["sha256"]
        == "e8d18c6e4210cca87e7307c2ea78363ac8d158e4e1397358ec96ab70b53a0d5e"
    )
    assert DEFAULT_COSYVOICE3_CHUNK_TOKENS == 20
    assert AppConfig().audio.tts_cosyvoice3_chunk_tokens == 20

    # Small b13800-like ggml-vulkan.dll (< 20 MiB) is flagged when enforcement is enabled.
    bin_dir = tmp_path / "bad_bin"
    bin_dir.mkdir()
    for name in (
        "cosyvoice-server.exe",
        "cosyvoice.dll",
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "ggml.dll",
        "ggml-base.dll",
    ):
        (bin_dir / name).write_bytes(b"MZ" + b"\x00" * 16)
    (bin_dir / "ggml-vulkan.dll").write_bytes(b"MZ" + b"\x00" * 1024)
    chk = validate_runtime_bin_dir(bin_dir, backend="vulkan", enforce_b12359_vulkan=True)
    assert chk["valid"] is False
    assert chk["incompatible"]

    # Cached stamp declaring b13800 + vulkan is rejected by runtime status.
    _offline, cfg = _make_offline_fixture(tmp_path / "st_off")
    rt_dir = tmp_path / "st_rt"
    import_cosyvoice3_from_local(rt_dir, source_config=cfg)
    stamp_p = cosyvoice3_ready_stamp_path(rt_dir)
    stamp = json.loads(stamp_p.read_text(encoding="utf-8"))
    stamp["ggml_tag"] = "b13800"
    stamp_p.write_text(json.dumps(stamp), encoding="utf-8")
    st = cosyvoice3_runtime_status(rt_dir)
    assert st["ready"] is False
    assert "b13800" in st["summary_zh"]


def test_non_speakable_pre_intercept_float_wav_and_isolated_env(tmp_path: Path) -> None:
    for bad in ("", "   ", "[laughter]", "[breath]", "<|endofprompt|>", "。。。！！！"):
        assert _is_non_speakable_input(bad) is True
    assert _is_non_speakable_input("你好[laughter]") is False

    # Decode IEEE 32-bit FLOAT WAV (cosyvoice.cpp non-streaming format).
    floats = np.array([0.0, 0.5, -0.5, 0.25], dtype="<f4")
    data_bytes = floats.tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, 24000, 24000 * 4, 4, 32)
    wav_bytes = (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(fmt_chunk) + 8 + len(data_bytes))
        + b"WAVEfmt "
        + struct.pack("<I", len(fmt_chunk))
        + fmt_chunk
        + b"data"
        + struct.pack("<I", len(data_bytes))
        + data_bytes
    )
    decoded, sr = _decode_audio_response_bytes(wav_bytes)
    assert sr == 24000
    assert np.allclose(decoded, floats, atol=1e-6)

    # Isolated env places bin_dir first and strips stale llama/ggml entries.
    env_cpu = _build_isolated_subprocess_env(tmp_path / "my_bin", backend_name="cpu")
    assert env_cpu["PATH"].split(os.pathsep)[0] == str((tmp_path / "my_bin").resolve())
    assert env_cpu["GGML_VK_VISIBLE_DEVICES"] == ""
    assert env_cpu["GGML_BACKEND_PATH"] == str((tmp_path / "my_bin").resolve())


def test_pluggable_neutral_reference_generator(tmp_path: Path) -> None:
    _offline, cfg = _make_offline_fixture(tmp_path / "plug_off")
    rt_dir = tmp_path / "plug_rt"
    import_cosyvoice3_from_local(rt_dir, source_config=cfg)

    used: list[str] = []

    class _FakeCustomBridge:
        backend_name = "custom-neutral-bridge"

        def generate_neutral_reference(
            self,
            text: str,
            *,
            out_wav: Path,
            out_meta: Path,
            voice_profile: Any | None = None,
            voice_id: str | None = None,
            fingerprint: str = "",
            language: str = "ZH",
        ) -> Path:
            _ = (text, voice_profile, voice_id, language)
            used.append(self.backend_name)
            _make_wav_file(out_wav)
            out_meta.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
            return out_wav

    class _FakeCustomWorker:
        def __init__(self) -> None:
            self._q: list[tuple[dict[str, Any], bytes]] = []
            self.alive = True
            self.proc = None

        def is_alive(self) -> bool:
            return self.alive

        def send(self, hdr: dict[str, Any], _payload: bytes = b"") -> None:
            if hdr.get("cmd") == "synth":
                req_id = hdr.get("req_id", "")
                pcm = np.full(1200, 0.04, dtype="<f4").tobytes()
                self._q.append(({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm))
                self._q.append(
                    ({"type": "done", "req_id": req_id, "ok": True, "cancelled": False}, b"")
                )

        def send_cancel(self, _req_id: str) -> None:
            pass

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            return self._q.pop(0) if self._q else None

        def stderr_tail(self) -> str:
            return ""

        def close(self, **_kw: Any) -> None:
            self.alive = False

    eng = CosyVoice3TTSEngine(
        runtime_dir=rt_dir,
        native_worker_factory=_FakeCustomWorker,
        neutral_reference_generator=_FakeCustomBridge(),
    )
    assert eng.runtime_status()["neutral_reference_backend"] == "custom-neutral-bridge"
    res = eng.synthesize("测试插件式中性参考接口", stream=False)
    assert res.engine_name == ENGINE_NAME_COSYVOICE3
    assert used == ["custom-neutral-bridge"]


# ---------------------------------------------------------------------------
# 5. True end-to-end TTSService streaming (controllable gate, errors, cancel)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tts_service_streams_first_chunk_before_last_chunk_released() -> None:
    import asyncio

    from openvts_live.tts.service import TTSService

    release_last = threading.Event()
    first_chunk_played = threading.Event()
    played_chunks: list[np.ndarray] = []
    lipsync_events: list[float] = []
    sub_events: list[str] = []
    cues_events: list[str] = []

    c0 = np.full(1200, 0.2, dtype=np.float32)
    c1 = np.full(1200, 0.4, dtype=np.float32)
    c2 = np.full(600, 0.6, dtype=np.float32)  # distinct tail length

    class _GatedStreamSynth:
        default_sample_rate = 24000

        def supports_incremental_streaming(
            self, *, pitch_shift: float = 0.0, speech_style: str = "normal"
        ) -> bool:
            return abs(pitch_shift) < 1e-3 and speech_style == "normal"

        def supports_native_emotion_for(self, **_kw: Any) -> bool:
            return True

        def native_paralinguistic_token_for(self, cue: str, **_kw: Any) -> str | None:
            return "[laughter]" if cue in ("laugh", "chuckle") else None

        def synthesize_stream(
            self, text: str, *, cancel_check: Any = None, **_kw: Any
        ) -> Iterator[CosyVoice3StreamChunk]:
            _ = text
            yield CosyVoice3StreamChunk(c0, 24000, 0, 0.01, is_final=False)
            if callable(cancel_check) and cancel_check():
                return
            # Block until test confirms player already received chunk 0!
            release_last.wait(timeout=5.0)
            if callable(cancel_check) and cancel_check():
                return
            yield CosyVoice3StreamChunk(c1, 24000, 1, 0.05, is_final=False)
            yield CosyVoice3StreamChunk(c2, 24000, 2, 0.08, is_final=True)

        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            return SynthesizedAudio(
                samples=np.concatenate([c0, c1, c2]),
                sample_rate=24000,
                duration_sec=0.125,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE3,
            )

        def soft_cancel_inflight(self) -> None:
            release_last.set()

    class _TestPlayer:
        headless = True

        async def play(
            self,
            samples: Any,
            sample_rate: int,
            *,
            on_lipsync: Any = None,
            on_progress: Any = None,
            on_playback_start: Any = None,
            realtime: bool = True,
        ) -> bool:
            _ = (sample_rate, realtime)
            if callable(on_playback_start):
                on_playback_start()
            arr = np.asarray(samples, dtype=np.float32)
            played_chunks.append(arr.copy())
            if callable(on_lipsync):
                on_lipsync(float(np.max(np.abs(arr))) if arr.size else 0.0)
            if callable(on_progress):
                on_progress(1.0)
            if len(played_chunks) == 1:
                first_chunk_played.set()
            await asyncio.sleep(0)
            return True

        async def stop(self, fade_ms: int = 120) -> None:
            _ = fade_ms

        async def close(self) -> None:
            pass

    svc = TTSService(
        _GatedStreamSynth(),  # type: ignore[arg-type]
        player=_TestPlayer(),  # type: ignore[arg-type]
        tts_tier="high",
        realtime=False,
        subtitle_callback=sub_events.append,
        stage_cue_callback=lambda c: cues_events.append(str(c.name)),
        lipsync_callback=lipsync_events.append,
    )
    await svc.start()
    try:
        # Plain-text streaming proof: chunk 0 reaches player while chunk 1/2 are still gated!
        task = asyncio.create_task(svc.speak("这是一句测试端到端流式首播的长话", wait_done=True))
        got_first = await asyncio.to_thread(first_chunk_played.wait, 3.0)
        assert got_first is True
        assert len(played_chunks) == 1
        assert np.allclose(played_chunks[0], c0)
        assert sub_events == ["这是一句测试端到端流式首播的长话"]
        release_last.set()
        res = await task
        assert res["ok"] is True
        assert res["status"] == "completed"
        # Exact sample fidelity, zero duplicates, zero dropped tail!
        joined = np.concatenate(played_chunks)
        assert joined.size == c0.size + c1.size + c2.size
        assert np.allclose(joined[-c2.size :], c2)
        assert lipsync_events[-1] == 0.0

        # Rich-text streaming proof (cue + text + pause) must truly stream chunk 0 before release.
        played_chunks.clear()
        cues_events.clear()
        release_last.clear()
        first_chunk_played.clear()
        rich_task = asyncio.create_task(
            svc.speak("<微笑/>嗨大家好呀<停顿=0.1/>欢迎", wait_done=True)
        )
        got_rich_first = await asyncio.to_thread(first_chunk_played.wait, 3.0)
        assert got_rich_first is True
        assert len(played_chunks) == 1
        assert np.allclose(played_chunks[0], c0)
        assert "smile" in cues_events
        release_last.set()
        res_rich = await rich_task
        assert res_rich["ok"] is True
        assert res_rich.get("warning", "") == ""
        assert "smile" in cues_events
    finally:
        release_last.set()
        await svc.close()


@pytest.mark.asyncio
async def test_tts_service_stream_player_failure_recovers_and_dsp_falls_back() -> None:
    import asyncio

    from openvts_live.tts.service import TTSService

    buffered_calls = 0

    class _Synth:
        default_sample_rate = 24000

        def supports_incremental_streaming(
            self, *, pitch_shift: float = 0.0, speech_style: str = "normal"
        ) -> bool:
            return abs(pitch_shift) < 1e-3 and speech_style == "normal"

        def synthesize_stream(self, text: str, **_kw: Any) -> Iterator[CosyVoice3StreamChunk]:
            _ = text
            yield CosyVoice3StreamChunk(
                np.full(600, 0.2, dtype=np.float32), 24000, 0, 0.01, is_final=False
            )
            yield CosyVoice3StreamChunk(
                np.full(600, 0.3, dtype=np.float32), 24000, 1, 0.02, is_final=True
            )

        async def synthesize_async(self, text: str, **_kw: Any) -> SynthesizedAudio:
            nonlocal buffered_calls
            buffered_calls += 1
            return SynthesizedAudio(
                samples=np.full(1200, 0.25, dtype=np.float32),
                sample_rate=24000,
                duration_sec=0.05,
                text=text,
                engine_name=ENGINE_NAME_COSYVOICE3,
            )

        def soft_cancel_inflight(self) -> None:
            pass

    fail_first = {"hit": True}

    class _FlakyPlayer:
        headless = True

        async def play(self, samples: Any, sample_rate: int, **_kw: Any) -> bool:
            _ = (samples, sample_rate)
            if fail_first["hit"]:
                fail_first["hit"] = False
                raise RuntimeError("boom playback")
            await asyncio.sleep(0)
            return True

        async def stop(self, fade_ms: int = 120) -> None:
            _ = fade_ms

        async def close(self) -> None:
            pass

    svc = TTSService(
        _Synth(),  # type: ignore[arg-type]
        player=_FlakyPlayer(),  # type: ignore[arg-type]
        tts_tier="high",
        realtime=False,
    )
    await svc.start()
    try:
        # First utterance crashes inside player.play -> must NOT deadlock!
        r1 = await svc.speak("第一句播放报错", wait_done=True)
        assert r1["interrupted"] is True
        # Second utterance succeeds cleanly.
        r2 = await svc.speak("第二句正常恢复", wait_done=True)
        assert r2["ok"] is True and r2["status"] == "completed"
        # Unsupported streaming modifier (speech_style='tongue_out') falls back to buffered!
        r3 = await svc.speak("吐舌测试", speech_style="tongue_out", wait_done=True)
        assert r3["ok"] is True
        assert buffered_calls == 1
    finally:
        await svc.close()


def test_stream_cancel_swallows_socket_read_error_and_eof_sets_is_final(tmp_path: Path) -> None:
    _offline, src_cfg = _make_offline_fixture(tmp_path / "sc_off")
    rt_dir = tmp_path / "sc_rt"
    import_cosyvoice3_from_local(rt_dir, source_config=src_cfg)
    wav_p = _make_wav_file(tmp_path / "ref.wav")

    class _CancelMidStream(httpx.SyncByteStream):
        def __init__(self, eng_ref: dict[str, Any]) -> None:
            self._eng_ref = eng_ref

        def __iter__(self) -> Iterator[bytes]:
            yield np.full(600, 1000, dtype="<i2").tobytes()
            # Simulate Windows WSAENOTSOCK after soft_cancel_inflight closes the socket.
            self._eng_ref["eng"]._cancel_event.set()
            raise httpx.ReadError("[WinError 10038] socket closed on cancel")

    class _EofStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield np.full(600, 500, dtype="<i2").tobytes()

    mode = {"cancel": True}
    eng_box: dict[str, Any] = {}
    cancels_sent: list[str] = []

    class _FakeStreamWorker:
        def __init__(self) -> None:
            self._q: list[tuple[dict[str, Any], bytes]] = []
            self.alive = True
            self.proc = None
            self._count = 0

        def is_alive(self) -> bool:
            return self.alive

        def send(self, hdr: dict[str, Any], _payload: bytes = b"") -> None:
            if hdr.get("cmd") == "synth":
                req_id = hdr.get("req_id", "")
                self._count = 0
                pcm = np.full(600, 0.03, dtype="<f4").tobytes()
                self._q.append(({"type": "chunk", "req_id": req_id, "sample_rate": 24000}, pcm))
                if mode["cancel"]:
                    self._q.append(({"type": "cancel_trigger", "req_id": req_id}, b""))
                    self._q.append(
                        ({"type": "done", "req_id": req_id, "ok": False, "cancelled": True}, b"")
                    )
                else:
                    self._q.append(
                        ({"type": "done", "req_id": req_id, "ok": True, "cancelled": False}, b"")
                    )

        def send_cancel(self, req_id: str) -> None:
            cancels_sent.append(req_id)

        def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
            while self._q:
                hdr, payload = self._q.pop(0)
                if hdr.get("type") == "cancel_trigger":
                    eng_box["eng"].soft_cancel_inflight()
                    continue
                return hdr, payload
            return None

        def stderr_tail(self) -> str:
            return ""

        def close(self, **_kw: Any) -> None:
            self.alive = False

    eng = CosyVoice3TTSEngine(
        runtime_dir=rt_dir,
        native_worker_factory=_FakeStreamWorker,
    )
    eng_box["eng"] = eng
    # 1. Cancel mid-stream over anonymous pipe exits cleanly without replay or error.
    got_cancel = list(
        eng.synthesize_stream("测试取消断流", reference_wav=wav_p, prompt_text="测试。")
    )
    assert len(got_cancel) == 1
    assert got_cancel[0].samples.size == 600
    assert len(cancels_sent) >= 1

    # 2. Normal EOF MUST emit trailing is_final=True chunk.
    mode["cancel"] = False
    got_eof = list(
        eng.synthesize_stream("测试正常结束", reference_wav=wav_p, prompt_text="测试。")
    )
    assert len(got_eof) == 2
    assert got_eof[0].is_final is False and got_eof[0].samples.size == 600
    assert got_eof[1].is_final is True and got_eof[1].truncated is False
    assert got_eof[1].samples.size == 0
