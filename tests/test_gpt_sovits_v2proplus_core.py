"""Offline regression tests for GPT-SoVITS v2ProPlus core integration (Stage 3).

Covers without network access or real multi-hundred-MB checkpoints:
1. Factory tier routing (low/medium -> GPT-SoVITS v2ProPlus, high -> CosyVoice3, xhigh -> IndexTTS 2.5)
   and config backward compatibility / tts_qwen_* stripping.
2. Missing-model not_ready behavior and strict no-silent-fallback to MOSS/OpenVoice/Synthetic.
3. Configurable asset layout, SHA-256 tamper detection, and portable ready-stamp roundtrip.
4. Multi-track ge_mix math invariants (zero-weight exclusion before extraction, all-zero rejection,
   single-track exact match, scaling invariance 1:1 == 2:2, swap invariance A:B=1:2 == B:A=2:1,
   slider sensitivity).
5. .gsv_ge.npz serialization/validation, cross-space isolation, cache invalidation on
   recipe_digest / s2g_sha256 / sv_sha256 change, 32k -> 24k rawgain resampling, and
   24 kHz PCM16 icl_anchor persistence preserving original stems and ge cache.
6. Low tier CPU FP32 lock vs. medium tier GPU probe failure explicit CPU FP32 fallback warning.
7. Mixed ZH/EN/digit text frontend (CPU / 65.5 / OBS / OK preserved; len(phones) == sum(word2ph))
   and forbidden-module import guard (g2pw / fast_langdetect / langsegmenter / cnhubert).
8. Anonymous-pipe streaming protocol, cooperative cancellation (metadata={"cancelled": True}),
   and next-utterance recovery.
9. CosyVoice3 OpenVoiceNeutralReferenceGenerator switched to GPT-SoVITS v2ProPlus (no OpenVoice fallback).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import math
import types
import wave
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AudioConfig
from openvts_live.storage.gpt_sovits_assets import (
    DEFAULT_GPT_SOVITS_FILES,
    GPT_SOVITS_ENGINE_FAMILY,
    REQUIRED_LEAN_CODE_FILES,
    GptSovitsSourceConfig,
    compute_gpt_sovits_ge_model_version,
    gpt_sovits_runtime_status,
    read_gpt_sovits_ready_stamp,
    verify_gpt_sovits_weights,
    write_gpt_sovits_ready_stamp,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_COSYVOICE3_PROMPT,
    ENGINE_SPACE_GPT_SOVITS_V2PP_GE,
    ENGINE_SPACE_MOSS_NANO_PROMPT_CODES,
    compute_preset_recipe_digest,
    parse_and_validate_gpt_sovits_ge_npz,
    serialize_gpt_sovits_ge_npz,
    validate_vector_payload_bytes,
)
from openvts_live.tts.capabilities import get_tts_capabilities
from openvts_live.tts.cosyvoice3_engine import (
    CosyVoice3TTSEngine,
    OpenVoiceNeutralReferenceGenerator,
)
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.gpt_sovits_engine import (
    ENGINE_NAME_GPT_SOVITS_V2PROPLUS,
    GPT_SOVITS_ANCHOR_SAMPLE_RATE,
    GPT_SOVITS_SAMPLE_RATE,
    GptSovitsV2ProPlusEngine,
    encode_pcm16_wav_bytes,
    resample_32k_to_24k_rawgain,
)
from openvts_live.tts.gpt_sovits_frontend import (
    assert_no_forbidden_modules_loaded,
    install_forbidden_module_guard,
    normalize_digits_zh,
    normalize_mixed_zh_en_digits,
)
from openvts_live.tts.gpt_sovits_native_worker import (
    GptSovitsWorkerHolder,
    blend_ge_arrays,
    validate_and_normalize_weights,
)
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine


def _make_wav_file(path: Path, *, sr: int = 24000, freq: float = 220.0, sec: float = 0.5) -> Path:
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    samples = (0.25 * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_pcm16_wav_bytes(samples, sr))
    return path


def _make_voice_pack(
    tmp_path: Path,
    *,
    weights: tuple[float, ...] = (0.7, 0.3),
    pack_id: str = "vp_test",
) -> VoicePack:
    tracks: list[VoiceTrack] = []
    for i, w in enumerate(weights):
        wav = _make_wav_file(tmp_path / f"stem_{pack_id}_{i}.wav", freq=180.0 + 60.0 * i)
        tracks.append(
            VoiceTrack(
                index=i,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(wav)],
                weight=float(w),
            )
        )
    return VoicePack(id=pack_id, name="Test Mix Voice", tracks=tracks)


class _MockGptPipeWorker:
    """In-memory mock of NativePipeClient speaking the GPT-SoVITS worker frame protocol."""

    def __init__(
        self,
        *,
        actual_backend: str = "cpu",
        actual_device: str = "cpu",
        actual_device_name: str = "CPU",
        used_cpu_fallback: bool = False,
        fallback_reason: str = "",
        s2g_sha256: str = "a" * 64,
        sv_sha256: str = "b" * 64,
        chunks_per_req: int = 3,
        chunk_samples: int = 3200,
    ) -> None:
        self.ready: dict[str, Any] = {
            "type": "ready",
            "actual_backend": actual_backend,
            "actual_device": actual_device,
            "actual_device_name": actual_device_name,
            "used_cpu_fallback": used_cpu_fallback,
            "fallback_reason": fallback_reason,
            "module_placement": {
                "bert": "cpu",
                "sv": "cpu",
                "t2s_gpt": actual_device,
                "sovits": actual_device,
            },
            "weight_digests": {
                "v2Pro/s2Gv2ProPlus.pth": s2g_sha256,
                "sv/pretrained_eres2netv2w24s4ep4.ckpt": sv_sha256,
            },
        }
        self._s2g_sha256 = s2g_sha256
        self._sv_sha256 = sv_sha256
        self._chunks_per_req = chunks_per_req
        self._chunk_samples = chunk_samples
        self._alive = True
        self._queue: deque[tuple[dict[str, Any], bytes]] = deque()
        self.sent_cmds: list[dict[str, Any]] = []
        self.cancelled_req_ids: list[str] = []
        self.extract_calls = 0

    def is_alive(self) -> bool:
        return self._alive

    def send_cancel(self, req_id: str) -> None:
        self.cancelled_req_ids.append(req_id)
        # Drop remaining queued chunks for this req_id and emit a cooperative cancelled done frame.
        remaining: deque[tuple[dict[str, Any], bytes]] = deque()
        for hdr, payload in self._queue:
            if hdr.get("req_id") != req_id:
                remaining.append((hdr, payload))
        remaining.append(
            (
                {
                    "type": "done",
                    "req_id": req_id,
                    "cancelled": True,
                    "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                    "actual_backend": self.ready["actual_backend"],
                    "actual_device": self.ready["actual_device"],
                    "actual_device_name": self.ready["actual_device_name"],
                    "used_cpu_fallback": self.ready["used_cpu_fallback"],
                },
                b"",
            )
        )
        self._queue = remaining

    def send(self, header: dict[str, Any], payload: bytes = b"") -> None:
        self.sent_cmds.append(dict(header))
        cmd = str(header.get("cmd") or "")
        req_id = str(header.get("req_id") or "")
        if cmd == "extract_ge":
            self.extract_calls += 1
            recipe_digest = str(header["recipe_digest"])
            weights = [float(w) for w in header["weights"]]
            # Deterministic non-zero (1, 1024, 1) tensor dependent on normalized weights.
            vec = np.linspace(0.1, 1.0, 1024, dtype=np.float32).reshape(1, 1024, 1)
            scale = float(sum((i + 1) * w for i, w in enumerate(weights)))
            ge_mix = (vec * scale).astype(np.float32)
            npz = serialize_gpt_sovits_ge_npz(
                ge_mix,
                recipe_digest=recipe_digest,
                s2g_sha256=self._s2g_sha256,
                sv_sha256=self._sv_sha256,
            )
            self._queue.append(({"type": "ge_result", "req_id": req_id}, npz))
        elif cmd == "synthesize_stream":
            seed = int(header.get("seed", 42))
            for idx in range(self._chunks_per_req):
                t = np.arange(self._chunk_samples, dtype=np.float32) / float(GPT_SOVITS_SAMPLE_RATE)
                pcm = (0.2 * np.sin(2.0 * math.pi * (220.0 + 10.0 * idx + (seed % 7)) * t)).astype(
                    np.float32
                )
                self._queue.append(
                    (
                        {
                            "type": "chunk",
                            "req_id": req_id,
                            "chunk_index": idx,
                            "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                            "is_final": idx == self._chunks_per_req - 1,
                            "tokens": 16,
                        },
                        pcm.tobytes(),
                    )
                )
            self._queue.append(
                (
                    {
                        "type": "done",
                        "req_id": req_id,
                        "cancelled": False,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "actual_backend": self.ready["actual_backend"],
                        "actual_device": self.ready["actual_device"],
                        "actual_device_name": self.ready["actual_device_name"],
                        "used_cpu_fallback": self.ready["used_cpu_fallback"],
                    },
                    b"",
                )
            )
        elif cmd == "synthesize_anchor":
            t = np.arange(GPT_SOVITS_SAMPLE_RATE // 2, dtype=np.float32) / float(
                GPT_SOVITS_SAMPLE_RATE
            )
            pcm = (0.3 * np.sin(2.0 * math.pi * 260.0 * t)).astype(np.float32)
            self._queue.append(
                (
                    {
                        "type": "anchor_result",
                        "req_id": req_id,
                        "sample_rate": GPT_SOVITS_SAMPLE_RATE,
                        "actual_backend": self.ready["actual_backend"],
                        "actual_device": self.ready["actual_device"],
                    },
                    pcm.tobytes(),
                )
            )

    def read_frame(self) -> tuple[dict[str, Any], bytes] | None:
        if not self._queue:
            return None
        return self._queue.popleft()

    def close(self) -> None:
        self._alive = False

    def kill(self) -> None:
        self._alive = False


# ---------------------------------------------------------------------------
# 1. Factory routing, capability matrix & config compatibility
# ---------------------------------------------------------------------------
def test_factory_routes_four_tiers_and_locks_low_to_cpu_fp32(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENVTS_IGNORE_HARDWARE_TIER_GATE", "1")

    cfg_low = AudioConfig(
        tts_tier="low",
        tts_runtime_dir=str(tmp_path / "rt"),
        tts_device="cuda",
        tts_gpt_sovits_gpu_backend="rocm",
    )
    eng_low = create_tts_engine(cfg_low)
    assert isinstance(eng_low, GptSovitsV2ProPlusEngine)
    assert eng_low.tier == "low"
    assert eng_low.device == "cpu"
    assert eng_low.gpu_backend == "cpu"
    assert eng_low.precision == "fp32"

    cfg_med = AudioConfig(
        tts_tier="medium",
        tts_runtime_dir=str(tmp_path / "rt"),
        tts_gpt_sovits_gpu_backend="rocm",
    )
    eng_med = create_tts_engine(cfg_med)
    assert isinstance(eng_med, GptSovitsV2ProPlusEngine)
    assert eng_med.tier == "medium"
    assert eng_med.gpu_backend == "rocm"

    cfg_high = AudioConfig(tts_tier="high", tts_runtime_dir=str(tmp_path / "rt"))
    assert isinstance(create_tts_engine(cfg_high), CosyVoice3TTSEngine)

    cfg_xhigh = AudioConfig(tts_tier="xhigh", tts_runtime_dir=str(tmp_path / "rt"))
    assert isinstance(create_tts_engine(cfg_xhigh), Indextts25TTSEngine)

    cap_low = get_tts_capabilities("low")
    cap_med = get_tts_capabilities("medium")
    assert "GPT-SoVITS v2ProPlus" in cap_low.label_zh
    assert "GPT-SoVITS v2ProPlus" in cap_med.label_zh
    assert cap_low.supports_streaming is True
    assert cap_med.supports_streaming is True
    assert cap_low.supports_native_emotion is False
    assert cap_med.supports_native_paralinguistic is False


def test_audio_config_strips_legacy_qwen_fields_and_accepts_gpt_sovits() -> None:
    cfg = AudioConfig.model_validate(
        {
            "tts_tier": "medium",
            "tts_qwen_model_dir": "legacy_dir",
            "tts_gpt_sovits_gpu_backend": "directml",
            "tts_gpt_sovits_chunk_length": 20,
            "tts_gpt_sovits_seed": 77,
        }
    )
    assert cfg.tts_tier == "medium"
    assert cfg.tts_gpt_sovits_gpu_backend == "directml"
    assert cfg.tts_gpt_sovits_chunk_length == 20
    assert cfg.tts_gpt_sovits_seed == 77
    assert not hasattr(cfg, "tts_qwen_model_dir")


# ---------------------------------------------------------------------------
# 2. Missing-model not_ready & strict no-silent-fallback
# ---------------------------------------------------------------------------
def test_missing_model_reports_not_ready_and_refuses_silent_fallback(tmp_path: Path) -> None:
    vp = _make_voice_pack(tmp_path)
    engine = GptSovitsV2ProPlusEngine(runtime_dir=tmp_path / "empty_rt", tier="low")
    assert engine.is_real_model_ready() is False
    status = engine.runtime_status(verify_sha256=False)
    assert status["ready"] is False
    assert len(status["missing_files"]) >= 4

    with pytest.raises(RuntimeError, match="not_ready"):
        engine.synthesize("你好，测试无静默回退。", voice_profile=vp)

    with pytest.raises(RuntimeError, match="not_ready"):
        engine.synthesize_neutral_anchor("大家好。", vp)


# ---------------------------------------------------------------------------
# 3. Configurable assets, SHA-256 tamper detection, ready stamp
# ---------------------------------------------------------------------------
def test_weight_verification_detects_tampering_and_supports_custom_overrides(tmp_path: Path) -> None:
    weights_dir = tmp_path / "gpt_sovits_v2proplus" / "weights"
    code_dir = tmp_path / "gpt_sovits_v2proplus" / "repo"
    size_overrides: dict[str, int] = {}
    sha_overrides: dict[str, str] = {}

    for spec in DEFAULT_GPT_SOVITS_FILES:
        target = weights_dir / spec.rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = f"stub-payload-{spec.rel_path}".encode()
        target.write_bytes(payload)
        size_overrides[spec.rel_path] = len(payload)
        sha_overrides[spec.rel_path] = hashlib.sha256(payload).hexdigest()

    for rel in REQUIRED_LEAN_CODE_FILES:
        p = code_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub\n", encoding="utf-8")

    py_dir = tmp_path / "runtime" / "python"
    py_exe = py_dir / "python.exe"
    py_dir.mkdir(parents=True, exist_ok=True)
    py_exe.write_bytes(b"MZ")
    torch_dir = py_dir / "Lib" / "site-packages" / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    (torch_dir / "__init__.py").write_text("__version__ = '2.6.0'\n", encoding="utf-8")

    src_cfg = GptSovitsSourceConfig(
        base_url="https://internal.mirror.example/models",
        file_size_overrides=size_overrides,
        file_sha256_overrides=sha_overrides,
        python_exe=str(py_exe),
    )
    urls = src_cfg.resolve_file_urls(DEFAULT_GPT_SOVITS_FILES[0])
    assert urls[0].startswith("https://internal.mirror.example/models/")

    res_ok = verify_gpt_sovits_weights(weights_dir, source_config=src_cfg, verify_sha256=True)
    assert res_ok["ok"] is True
    assert not res_ok["missing"]
    assert not res_ok["corrupt"]

    st_ok = gpt_sovits_runtime_status(tmp_path, source_config=src_cfg, verify_sha256=True)
    assert st_ok["ready"] is True

    # Portable ready stamp uses relative paths only.
    stamp_path = write_gpt_sovits_ready_stamp(
        tmp_path / "gpt_sovits_v2proplus", digests=res_ok["digests"]
    )
    stamp = read_gpt_sovits_ready_stamp(tmp_path / "gpt_sovits_v2proplus")
    assert stamp_path.is_file()
    assert stamp is not None
    assert stamp["weights_rel_dir"] == "weights"
    assert stamp["code_rel_dir"] == "repo"

    # Tamper 1 byte of s1v3.ckpt with identical length -> must fail sha256_mismatch.
    s1_path = weights_dir / "s1v3.ckpt"
    raw = bytearray(s1_path.read_bytes())
    raw[0] ^= 0xFF
    s1_path.write_bytes(bytes(raw))
    res_bad = verify_gpt_sovits_weights(weights_dir, source_config=src_cfg, verify_sha256=True)
    assert res_bad["ok"] is False
    assert any(item["reason"] == "sha256_mismatch" for item in res_bad["corrupt"])


# ---------------------------------------------------------------------------
# 4. Multi-track ge_mix math invariants
# ---------------------------------------------------------------------------
def test_ge_mix_math_invariants_and_zero_weight_exclusion() -> None:
    rng = np.random.default_rng(12345)
    ge_a = rng.standard_normal((1, 1024, 1)).astype(np.float32)
    ge_b = rng.standard_normal((1, 1024, 1)).astype(np.float32)
    ge_c = rng.standard_normal((1, 1024, 1)).astype(np.float32)
    table = {"A": ge_a, "B": ge_b, "C": ge_c}

    # Invalid weights rejected
    for bad in ([], [0.0, 0.0], [-0.1, 1.0], [float("nan"), 1.0], [float("inf"), 1.0]):
        with pytest.raises(ValueError):
            validate_and_normalize_weights(bad)

    # Zero-weight track must NOT invoke extract_fn
    called: list[str] = []

    def _extract(key: str) -> np.ndarray:
        called.append(key)
        return table[key]

    single, _ = blend_ge_arrays(["A", "B"], [1.0, 0.0], extract_fn=_extract)
    assert called == ["A"]
    assert single.dtype == np.float32
    assert np.array_equal(single, ge_a)

    # Scaling invariance: 1:1 == 2:2
    mix_11, _ = blend_ge_arrays(["A", "B"], [1.0, 1.0], extract_fn=lambda k: table[k])
    mix_22, _ = blend_ge_arrays(["A", "B"], [2.0, 2.0], extract_fn=lambda k: table[k])
    assert np.array_equal(mix_11, mix_22)

    # Swap invariance: A:B=1:2 == B:A=2:1
    mix_ab, _ = blend_ge_arrays(["A", "B"], [1.0, 2.0], extract_fn=lambda k: table[k])
    mix_ba, _ = blend_ge_arrays(["B", "A"], [2.0, 1.0], extract_fn=lambda k: table[k])
    assert np.array_equal(mix_ab, mix_ba)

    # Slider change must change ge_mix
    mix_80_20, _ = blend_ge_arrays(["A", "B"], [0.8, 0.2], extract_fn=lambda k: table[k])
    mix_20_80, _ = blend_ge_arrays(["A", "B"], [0.2, 0.8], extract_fn=lambda k: table[k])
    assert not np.allclose(mix_80_20, mix_20_80)


# ---------------------------------------------------------------------------
# 5. .gsv_ge.npz validation, cross-space isolation & 24 kHz rawgain icl_anchor
# ---------------------------------------------------------------------------
def test_gsv_ge_npz_validation_invalidation_and_cross_space_isolation() -> None:
    ge = np.linspace(0.05, 0.95, 1024, dtype=np.float32).reshape(1, 1024, 1)
    r1 = "1" * 64
    r2 = "2" * 64
    s2g = "a" * 64
    sv = "b" * 64

    blob = serialize_gpt_sovits_ge_npz(ge, recipe_digest=r1, s2g_sha256=s2g, sv_sha256=sv)
    parsed, meta = parse_and_validate_gpt_sovits_ge_npz(
        blob,
        expected_recipe_digest=r1,
        expected_s2g_sha256=s2g,
        expected_sv_sha256=sv,
    )
    assert np.array_equal(parsed, ge)
    assert meta["recipe_digest"] == r1

    # Valid for gpt_sovits_v2pp_ge, rejected by other engine spaces
    validate_vector_payload_bytes(ENGINE_SPACE_GPT_SOVITS_V2PP_GE, blob)
    with pytest.raises(ValueError):
        validate_vector_payload_bytes(ENGINE_SPACE_COSYVOICE3_PROMPT, blob)
    with pytest.raises(ValueError):
        validate_vector_payload_bytes(ENGINE_SPACE_MOSS_NANO_PROMPT_CODES, blob)

    # Invalidation on recipe_digest / weight hash change
    with pytest.raises(ValueError):
        parse_and_validate_gpt_sovits_ge_npz(blob, expected_recipe_digest=r2)
    with pytest.raises(ValueError):
        parse_and_validate_gpt_sovits_ge_npz(blob, expected_s2g_sha256="c" * 64)
    with pytest.raises(ValueError):
        parse_and_validate_gpt_sovits_ge_npz(blob, expected_sv_sha256="d" * 64)

    # All-zero or NaN rejected
    with pytest.raises(ValueError):
        serialize_gpt_sovits_ge_npz(
            np.zeros((1, 1024, 1), dtype=np.float32),
            recipe_digest=r1,
            s2g_sha256=s2g,
            sv_sha256=sv,
        )


def test_resample_32k_to_24k_rawgain_and_repository_icl_anchor_preserves_ge(tmp_path: Path) -> None:
    t = np.arange(32000, dtype=np.float32) / 32000.0
    quiet = (0.18 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
    out24, method = resample_32k_to_24k_rawgain(quiet, src_sr=32000)
    assert out24.shape == (24000,)
    assert method
    # Rawgain: must NOT boost quiet 0.18 peak to 0.9+
    assert 0.15 <= float(np.max(np.abs(out24))) <= 0.21

    # Hot signal > 1.0 is anti-clipped to <= 1.0
    hot = (1.5 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
    hot24, _ = resample_32k_to_24k_rawgain(hot, src_sr=32000)
    assert float(np.max(np.abs(hot24))) <= 1.0 + 1e-5

    # Repository persistence of ge cache + 24 kHz PCM16 icl_anchor
    repo = AssetRepository(tmp_path / "data")
    vp = _make_voice_pack(tmp_path, weights=(0.6, 0.4), pack_id="vp_anchor")
    repo.save_voice_pack(vp)

    s2g, sv = "a" * 64, "b" * 64
    model_ver = compute_gpt_sovits_ge_model_version(s2g, sv)
    hooks = repo.tts_engine_hooks()
    recipe = compute_preset_recipe_digest(vp)
    ge_blob = serialize_gpt_sovits_ge_npz(
        np.ones((1, 1024, 1), dtype=np.float32) * 0.25,
        recipe_digest=recipe,
        s2g_sha256=s2g,
        sv_sha256=sv,
    )
    vp_with_ge = hooks["gpt_ge_saver"](vp, ge_blob, model_version=model_ver)
    assert vp_with_ge is not None
    resolved_ge, _reason = hooks["gpt_ge_resolver"](vp_with_ge, model_version=model_ver)
    assert resolved_ge is not None and Path(resolved_ge).is_file()

    wav_bytes = encode_pcm16_wav_bytes(out24, GPT_SOVITS_ANCHOR_SAMPLE_RATE)
    saved = repo.save_icl_anchor_to_voice_pack(
        vp_with_ge,
        wav_bytes=wav_bytes,
        ref_text="大家好，欢迎来到今天的直播间。",
        engine_family=GPT_SOVITS_ENGINE_FAMILY,
        seed=42,
        source_sample_rate=32000,
        resample_method=method,
    )
    assert saved.icl_anchor is not None
    assert saved.icl_anchor["engine_family"] == GPT_SOVITS_ENGINE_FAMILY
    assert saved.icl_anchor["sample_rate"] == 24000
    assert saved.icl_anchor["seed"] == 42
    # Original tracks & ge cache must be preserved
    assert len(saved.tracks) == 2
    resolved_ge_after, _reason_after = hooks["gpt_ge_resolver"](saved, model_version=model_ver)
    assert resolved_ge_after is not None and Path(resolved_ge_after).is_file()

    anchor_path = repo.resolve_icl_anchor_path(saved)
    assert anchor_path is not None and anchor_path.is_file()
    with wave.open(io.BytesIO(anchor_path.read_bytes()), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000


# ---------------------------------------------------------------------------
# 6. Medium tier explicit CPU FP32 fallback transparency
# ---------------------------------------------------------------------------
def test_medium_tier_gpu_probe_failure_reports_explicit_cpu_fallback(tmp_path: Path) -> None:
    vp = _make_voice_pack(tmp_path)
    worker = _MockGptPipeWorker(
        actual_backend="cpu",
        actual_device="cpu",
        actual_device_name="CPU",
        used_cpu_fallback=True,
        fallback_reason="ROCm ConvTranspose1d 探针失败",
    )
    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="medium",
        gpu_backend="rocm",
        worker_factory=lambda: worker,
    )
    audio = engine.synthesize("你好，中档回退测试。", voice_profile=vp)
    assert audio.engine_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
    assert audio.backend == "cpu"
    assert any("回退" in w and "CPU FP32" in w for w in audio.warnings)
    assert engine.runtime_device_info()["used_cpu_fallback"] is True


# ---------------------------------------------------------------------------
# 7. Mixed ZH/EN/digit frontend & forbidden-module guard
# ---------------------------------------------------------------------------
def test_mixed_zh_en_digit_frontend_preserves_acronyms_and_alignment() -> None:
    assert "六十五点五" in normalize_digits_zh("温度 65.5 度")
    res = normalize_mixed_zh_en_digits("今天 CPU 温度 65.5 度，OBS 推流 OK 吗？")
    en_tokens = [seg.norm_text for seg in res.segments if seg.lang == "en"]
    assert en_tokens == ["CPU", "OBS", "OK"]
    assert "六十五点五" in res.norm_text
    assert len(res.phones) > 0
    assert len(res.phones) == sum(res.word2ph)


def test_forbidden_module_guard_blocks_prohibited_imports() -> None:
    install_forbidden_module_guard()
    for bad_mod in ("g2pw", "fast_langdetect", "langsegmenter", "cnhubert"):
        with pytest.raises(ImportError):
            importlib.import_module(bad_mod)
    assert_no_forbidden_modules_loaded()


# ---------------------------------------------------------------------------
# 8. Streaming, cooperative cancellation & next-utterance recovery
# ---------------------------------------------------------------------------
def test_streaming_cooperative_cancel_and_next_utterance_recovery(tmp_path: Path) -> None:
    vp = _make_voice_pack(tmp_path)
    worker = _MockGptPipeWorker(chunks_per_req=4, chunk_samples=3200)
    engine = GptSovitsV2ProPlusEngine(
        runtime_dir=tmp_path / "rt",
        tier="low",
        worker_factory=lambda: worker,
    )

    cancel_flag = {"stop": False}
    seen_chunks = []
    for chunk in engine.synthesize_stream(
        "第一句用于测试流式打断。",
        voice_profile=vp,
        cancel_check=lambda: cancel_flag["stop"],
    ):
        seen_chunks.append(chunk)
        if len(seen_chunks) == 1:
            cancel_flag["stop"] = True

    assert len(seen_chunks) >= 2
    assert seen_chunks[-1].is_final is True
    assert seen_chunks[-1].truncated is True
    assert seen_chunks[-1].metadata.get("cancelled") is True
    assert len(worker.cancelled_req_ids) == 1

    # Next utterance recovers cleanly and hits in-memory ge cache (no 2nd extract_ge).
    audio2 = engine.synthesize("第二句应该完整合成并复用缓存。", voice_profile=vp)
    assert audio2.truncated is False
    assert audio2.samples.size == 4 * 3200
    assert audio2.sample_rate == GPT_SOVITS_SAMPLE_RATE
    assert worker.extract_calls == 1


# ---------------------------------------------------------------------------
# 9. CosyVoice3 neutral anchor generator switched to GPT-SoVITS v2ProPlus
# ---------------------------------------------------------------------------
def test_cosyvoice3_neutral_ref_generator_uses_gpt_sovits_and_never_falls_back(
    tmp_path: Path,
) -> None:
    vp = _make_voice_pack(tmp_path)
    gen = OpenVoiceNeutralReferenceGenerator(runtime_dir=tmp_path / "empty_rt")
    assert gen.backend_name == ENGINE_NAME_GPT_SOVITS_V2PROPLUS
    with pytest.raises(RuntimeError, match="高档声线未定稿参考音且 GPT-SoVITS v2ProPlus 尚未就绪"):
        gen.generate_neutral_reference(
            "大家好。",
            out_wav=tmp_path / "neutral.wav",
            out_meta=tmp_path / "neutral.json",
            voice_profile=vp,
        )
    assert not (tmp_path / "neutral.wav").exists()


# ---------------------------------------------------------------------------
# 10. GptSovitsWorkerHolder streaming waveform / SOLA / boundary regressions
# ---------------------------------------------------------------------------
class _FakeTensor:
    """Minimal NumPy-backed tensor implementing ops used by GptSovitsWorkerHolder."""

    def __init__(self, arr: np.ndarray, *, device: str = "cpu") -> None:
        self._arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._arr.dtype

    def dim(self) -> int:
        return int(self._arr.ndim)

    def size(self, dim: int) -> int:
        return int(self._arr.shape[dim])

    def numel(self) -> int:
        return int(self._arr.size)

    def float(self) -> _FakeTensor:
        if self._arr.dtype == np.float32:
            return self
        return _FakeTensor(self._arr.astype(np.float32), device=self.device)

    def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
        dtype = kwargs.get("dtype")
        if dtype is None and args:
            first = args[0]
            if isinstance(first, (type, np.dtype)):
                dtype = first
        arr = self._arr.astype(dtype, copy=False) if dtype is not None else self._arr
        return _FakeTensor(arr, device=self.device)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._arr.copy(), device=self.device)

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self._arr, axis=dim), device=self.device)

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self._arr.reshape(shape), device=self.device)

    def transpose(self, d0: int, d1: int) -> _FakeTensor:
        return _FakeTensor(np.swapaxes(self._arr, d0, d1), device=self.device)

    def sqrt(self) -> _FakeTensor:
        return _FakeTensor(np.sqrt(self._arr), device=self.device)

    def argmax(self) -> _FakeTensor:
        return _FakeTensor(np.asarray(int(np.argmax(self._arr)), dtype=np.int64), device=self.device)

    def item(self) -> Any:
        return self._arr.item()

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[key], device=self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        val = value._arr if isinstance(value, _FakeTensor) else value
        self._arr[key] = val

    def __mul__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * rhs, device=self.device)

    def __rmul__(self, other: Any) -> _FakeTensor:
        lhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(lhs * self._arr, device=self.device)

    def __add__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + rhs, device=self.device)

    def __radd__(self, other: Any) -> _FakeTensor:
        lhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(lhs + self._arr, device=self.device)

    def __truediv__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr / rhs, device=self.device)

    def __pow__(self, power: Any) -> _FakeTensor:
        return _FakeTensor(self._arr**power, device=self.device)


class _FakeTorchGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed = 0

    def manual_seed(self, seed: int) -> _FakeTorchGenerator:
        self.seed = int(seed)
        return self


def _build_fake_torch() -> Any:
    """Build a pure-NumPy torch stand-in with real Hann window & 1D conv1d correlation."""
    fake = types.SimpleNamespace()
    fake.float32 = np.float32
    fake.int64 = np.int64
    fake.no_grad = contextlib.nullcontext
    fake.manual_seed = lambda seed: None
    fake.Generator = _FakeTorchGenerator
    fake.LongTensor = lambda data: _FakeTensor(np.asarray(data, dtype=np.int64))
    fake.from_numpy = lambda arr: _FakeTensor(np.asarray(arr))
    fake.zeros = lambda shape, dtype=np.float32: _FakeTensor(np.zeros(shape, dtype=dtype))
    fake.ones_like = lambda t: _FakeTensor(np.ones_like(t._arr))
    fake.randn = lambda shape, dtype=np.float32, generator=None: _FakeTensor(
        np.zeros(shape, dtype=dtype)
    )
    fake.exp = lambda t: _FakeTensor(np.exp(t._arr))
    fake.cat = lambda tensors, dim=0: _FakeTensor(
        np.concatenate([t._arr for t in tensors], axis=dim)
    )

    def _hann_window(length: int, device: str = "cpu", dtype: Any = np.float32) -> _FakeTensor:
        n = np.arange(int(length), dtype=np.float64)
        win = 0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(length))
        return _FakeTensor(win.astype(dtype), device=device)

    def _conv1d(x: _FakeTensor, w: _FakeTensor) -> _FakeTensor:
        x1d = x._arr.reshape(-1).astype(np.float64)
        w1d = w._arr.reshape(-1).astype(np.float64)
        out = np.correlate(x1d, w1d, mode="valid").astype(np.float32)
        return _FakeTensor(out.reshape(1, 1, -1), device=x.device)

    def _interpolate(x: _FakeTensor, size: int, mode: str = "nearest") -> _FakeTensor:
        _ = mode
        src = x._arr
        src_len = src.shape[-1]
        idx = np.floor(np.arange(int(size)) * (src_len / float(size))).astype(np.int64)
        idx = np.clip(idx, 0, src_len - 1)
        return _FakeTensor(np.take(src, idx, axis=-1), device=x.device)

    fake.hann_window = _hann_window
    fake.nn = types.SimpleNamespace(
        functional=types.SimpleNamespace(conv1d=_conv1d, interpolate=_interpolate)
    )
    return fake


def _build_streaming_worker_holder(
    chunk_plan: list[tuple[int | None, bool]],
    *,
    upsample_rates: tuple[int, ...] = (10, 8, 2, 2),
    per_chunk_step_offset: dict[int, float] | None = None,
    on_t2s_step: Any | None = None,
) -> tuple[GptSovitsWorkerHolder, list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a real GptSovitsWorkerHolder wired with deterministic waveform fakes."""
    fake_torch = _build_fake_torch()
    upsample_rate = math.prod(upsample_rates) * 2  # 25hz semantic_frame_rate -> x2
    enc_p_calls: list[dict[str, Any]] = []
    sola_calls: list[dict[str, Any]] = []
    step_offsets = dict(per_chunk_step_offset or {})

    holder = GptSovitsWorkerHolder(
        weights_dir=Path("unused_weights"),
        code_dir=Path("unused_code"),
        verify_sha256=False,
    )
    holder.torch = fake_torch
    holder.device_obj = "cpu"
    holder.model_dtype = np.float32
    holder.vits_sr = 32000
    holder.gpu_audit = {
        "actual_backend": "cpu",
        "actual_device": "cpu",
        "actual_device_name": "CPU",
        "used_cpu_fallback": False,
        "fallback_reason": "",
    }
    holder.module_placement = {"vits": {"device": "cpu", "dtype": "float32"}}

    class _FakeFrontend:
        def build_inputs(self, text: str) -> tuple[_FakeTensor, _FakeTensor, str, dict[str, Any]]:
            phones = _FakeTensor(np.arange(1, 7, dtype=np.int64))
            bert = _FakeTensor(np.zeros((1024, 6), dtype=np.float32))
            return phones, bert, text, {"phone_count": 6}

    class _FakeT2S:
        def __init__(self, plan: list[tuple[int | None, bool]]) -> None:
            self._plan = list(plan)
            self.call_count = 0

        def infer_panel_naive(self, *args: Any, **kwargs: Any):
            _ = args, kwargs
            self.call_count += 1
            token_cursor = 0
            for step_idx, (n_tokens, is_final) in enumerate(self._plan):
                if on_t2s_step is not None:
                    on_t2s_step(self.call_count, step_idx, n_tokens, is_final)
                if n_tokens is None:
                    yield None, is_final
                else:
                    toks = np.arange(token_cursor, token_cursor + n_tokens, dtype=np.int64)
                    token_cursor += n_tokens
                    yield _FakeTensor(toks.reshape(1, -1)), is_final

    class _FakeQuantizer:
        def decode(self, codes: _FakeTensor) -> _FakeTensor:
            # Encode exact global token index into channel 0 so dec() can synthesize
            # a phase-continuous waveform aligned to global token positions.
            tok_ids = codes._arr[0, 0, :].astype(np.float32)
            return _FakeTensor(tok_ids.reshape(1, 1, -1))

    class _FakeVits:
        def __init__(self) -> None:
            self.upsample_rates = list(upsample_rates)
            self.semantic_frame_rate = "25hz"
            self.quantizer = _FakeQuantizer()
            self._chunk_counter = 0

        def ge_to512(self, x: _FakeTensor) -> _FakeTensor:
            return x

        def enc_p(
            self,
            quantized: _FakeTensor,
            y_lengths: _FakeTensor,
            text_ids: _FakeTensor,
            text_lengths: _FakeTensor,
            ge512: _FakeTensor,
            *,
            speed: float = 1.0,
            result_length: int | None = None,
            overlap_frames: _FakeTensor | None = None,
            padding_length: int | None = None,
        ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
            _ = y_lengths, text_ids, text_lengths, ge512, speed
            enc_p_calls.append(
                {
                    "quantized_frames": int(quantized.shape[-1]),
                    "result_length": result_length,
                    "overlap_frames_shape": None
                    if overlap_frames is None
                    else tuple(overlap_frames.shape),
                    "padding_length": padding_length,
                }
            )
            out_frames = int(quantized.shape[-1]) if result_length is None else int(result_length)
            tail = quantized._arr[:, :, -out_frames:].astype(np.float32)
            mean = _FakeTensor(tail)
            log_std = _FakeTensor(np.full_like(tail, -10.0, dtype=np.float32))
            y_mask = _FakeTensor(np.ones((1, 1, out_frames), dtype=np.float32))
            y_feat = _FakeTensor(tail.copy())
            return mean, mean, log_std, y_mask, y_feat, y_mask

        def flow(self, z_p: _FakeTensor, y_mask: _FakeTensor, *, g: Any, reverse: bool = True) -> _FakeTensor:
            _ = y_mask, g, reverse
            return z_p

        def dec(self, z: _FakeTensor, *, g: Any) -> _FakeTensor:
            _ = g
            # Each latent frame (2 per semantic token at 25hz) expands to upsample_rate // 2 samples.
            samples_per_frame = upsample_rate // 2
            frame_tok_ids = z._arr[0, 0, :]
            n_frames = int(frame_tok_ids.shape[0])
            # Recover exact starting global sample index from first token id.
            start_tok = int(round(float(frame_tok_ids[0]))) if n_frames > 0 else 0
            start_sample = start_tok * upsample_rate
            total_samples = n_frames * samples_per_frame
            t = np.arange(start_sample, start_sample + total_samples, dtype=np.float64) / 32000.0
            # Continuous 220 Hz sine wave + optional per-chunk DC offset to test SOLA smoothing.
            offset = float(step_offsets.get(self._chunk_counter, 0.0))
            self._chunk_counter += 1
            wav = (0.35 * np.sin(2.0 * math.pi * 220.0 * t) + offset).astype(np.float32)
            return _FakeTensor(wav.reshape(1, 1, -1))

    holder.frontend = _FakeFrontend()  # type: ignore[assignment]
    holder.t2s_model = _FakeT2S(chunk_plan)
    holder.vits_model = _FakeVits()

    orig_sola = holder._sola_algorithm

    def _spy_sola(audio_fragments: list[Any], overlap_len: int, search_len: int = 320) -> Any:
        sola_calls.append(
            {
                "lengths": [int(f.numel()) for f in audio_fragments],
                "overlap_len": int(overlap_len),
                "search_len": int(search_len),
            }
        )
        return orig_sola(audio_fragments, overlap_len, search_len=search_len)

    holder._sola_algorithm = _spy_sola  # type: ignore[method-assign]
    return holder, enc_p_calls, sola_calls


def test_worker_stream_single_chunk_first_and_final() -> None:
    """First-and-final single chunk emits full waveform once and ignores trailing (None, True)."""
    upsample_rate = math.prod((10, 8, 2, 2)) * 2  # 640 samples/token
    holder, enc_p_calls, sola_calls = _build_streaming_worker_holder(
        [(10, True), (None, True)]
    )
    emitted: list[tuple[np.ndarray, dict[str, Any]]] = []
    summary = holder.stream_synthesize(
        text="单块测试。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: False,
        emit_chunk=lambda pcm, meta: emitted.append((pcm.copy(), dict(meta))),
    )
    assert summary["cancelled"] is False
    assert summary["t2s_tokens"] == 10
    assert summary["chunk_count"] == 1
    assert len(emitted) == 1
    pcm0, meta0 = emitted[0]
    assert meta0["is_final"] is True
    assert meta0["tokens"] == 10
    assert pcm0.size == 10 * upsample_rate
    assert sola_calls == []
    assert enc_p_calls == [
        {
            "quantized_frames": 20,
            "result_length": None,
            "overlap_frames_shape": None,
            "padding_length": 0,
        }
    ]


def test_worker_stream_multichunk_non_first_final_applies_sola_without_hard_splice_or_dup() -> None:
    """Non-first final chunk must go through SOLA, keep full tail, and not double-flush."""
    upsample_rate = math.prod((10, 8, 2, 2)) * 2  # 640 samples/token
    # Deliberate DC step (+0.4) on final chunk (index 2): raw hard-splice would have a 0.4 jump,
    # whereas SOLA Hann crossfade transitions smoothly across overlap_size samples.
    holder, enc_p_calls, sola_calls = _build_streaming_worker_holder(
        [(16, False), (16, False), (12, True), (None, True)],
        per_chunk_step_offset={2: 0.4},
    )
    emitted: list[tuple[np.ndarray, dict[str, Any]]] = []
    summary = holder.stream_synthesize(
        text="普通多块流式测试。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: False,
        emit_chunk=lambda pcm, meta: emitted.append((pcm.copy(), dict(meta))),
    )
    assert summary["cancelled"] is False
    assert summary["t2s_tokens"] == 44
    # Trailing (None, True) must NOT trigger a 4th duplicate tail flush.
    assert summary["chunk_count"] == 3
    assert len(emitted) == 3
    assert [m["is_final"] for _, m in emitted] == [False, False, True]
    # Both chunk 2 (middle) and chunk 3 (non-first final) must pass through SOLA.
    assert len(sola_calls) == 2
    assert sola_calls[1]["overlap_len"] == 2 * upsample_rate

    # Official enc_p streaming latent call contract preserved.
    assert enc_p_calls[1]["result_length"] == (16 + 2) * 2
    assert enc_p_calls[1]["overlap_frames_shape"] == (1, 1, 2 * 2)
    assert enc_p_calls[1]["padding_length"] == 0
    assert enc_p_calls[2]["result_length"] == (12 + 2) * 2
    assert enc_p_calls[2]["overlap_frames_shape"] == (1, 1, 2 * 2)
    assert enc_p_calls[2]["padding_length"] == 0

    # Seam between chunk 2 and chunk 3 must be smooth (no 0.4 hard-splice step jump).
    seam_jump = abs(float(emitted[2][0][0]) - float(emitted[1][0][-1]))
    assert seam_jump < 0.05

    # Final chunk tail preserves the full ending samples (offset 0.4 + sine) without truncation.
    full_wav = np.concatenate([p for p, _ in emitted])
    expected_total = 44 * upsample_rate
    assert expected_total - 320 <= full_wav.size <= expected_total
    expected_tail = (
        0.35 * np.sin(2.0 * math.pi * 220.0 * (np.arange(expected_total - 32, expected_total) / 32000.0))
        + 0.4
    ).astype(np.float32)
    assert np.allclose(full_wav[-32:], expected_tail, atol=1e-5)


def test_worker_stream_128_tokens_divisible_by_16_flushes_pending_tail_once() -> None:
    """128 tokens (8 x 16) followed by (None, True) flushes pending overlap tail exactly once."""
    upsample_rate = math.prod((10, 8, 2, 2)) * 2  # 640 samples/token
    overlap_size = 2 * upsample_rate
    plan: list[tuple[int | None, bool]] = [(16, False)] * 8 + [(None, True), (None, True)]
    holder, _enc_p_calls, sola_calls = _build_streaming_worker_holder(plan)
    emitted: list[tuple[np.ndarray, dict[str, Any]]] = []
    summary = holder.stream_synthesize(
        text="一百二十八标记整除测试。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: False,
        emit_chunk=lambda pcm, meta: emitted.append((pcm.copy(), dict(meta))),
    )
    assert summary["cancelled"] is False
    assert summary["t2s_tokens"] == 128
    assert summary["chunk_count"] == 9
    assert len(emitted) == 9
    assert len(sola_calls) == 7
    assert [m["is_final"] for _, m in emitted] == [False] * 8 + [True]
    tail_pcm, tail_meta = emitted[-1]
    assert tail_meta["tokens"] == 0
    assert tail_pcm.size == overlap_size

    full_wav = np.concatenate([p for p, _ in emitted])
    expected_total = 128 * upsample_rate
    assert full_wav.size == expected_total
    expected_ref = (0.35 * np.sin(2.0 * math.pi * 220.0 * (np.arange(expected_total) / 32000.0))).astype(
        np.float32
    )
    assert np.allclose(full_wav, expected_ref, atol=1e-4)


def test_worker_stream_66_tokens_short_final_chunk_overlap_safe() -> None:
    """66 tokens (4 x 16 + 2) expands overlap_len to 10 for enc_p and blends 2-token tail safely."""
    upsample_rate = math.prod((10, 8, 2, 2)) * 2  # 640 samples/token
    plan: list[tuple[int | None, bool]] = [(16, False)] * 4 + [(2, True)]
    holder, enc_p_calls, sola_calls = _build_streaming_worker_holder(plan)
    emitted: list[tuple[np.ndarray, dict[str, Any]]] = []
    summary = holder.stream_synthesize(
        text="六十六标记短末块测试。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: False,
        emit_chunk=lambda pcm, meta: emitted.append((pcm.copy(), dict(meta))),
    )
    assert summary["cancelled"] is False
    assert summary["t2s_tokens"] == 66
    assert summary["chunk_count"] == 5
    assert len(emitted) == 5
    assert len(sola_calls) == 4
    assert emitted[-1][1]["is_final"] is True
    assert emitted[-1][1]["tokens"] == 2

    # Final chunk had new_tokens=2 < 10 -> overlap_len = 2 + (10 - 2) = 10 -> result_length = 12 * 2 = 24.
    last_enc = enc_p_calls[-1]
    assert last_enc["result_length"] == 24
    assert last_enc["overlap_frames_shape"] == (1, 1, 20)
    assert last_enc["padding_length"] == 0

    full_wav = np.concatenate([p for p, _ in emitted])
    expected_total = 66 * upsample_rate
    assert full_wav.size == expected_total
    assert np.all(np.isfinite(full_wav))
    expected_ref = (0.35 * np.sin(2.0 * math.pi * 220.0 * (np.arange(expected_total) / 32000.0))).astype(
        np.float32
    )
    assert np.allclose(full_wav, expected_ref, atol=1e-4)


def test_worker_sola_algorithm_boundary_lengths_and_no_aliasing() -> None:
    """_sola_algorithm handles zero overlap, short fragments, empty tail, and avoids in-place mutation."""
    holder = GptSovitsWorkerHolder(
        weights_dir=Path("unused_weights"),
        code_dir=Path("unused_code"),
        verify_sha256=False,
    )
    holder.torch = _build_fake_torch()

    a = _FakeTensor(np.linspace(0.0, 1.0, 200, dtype=np.float32))
    b = _FakeTensor(np.linspace(1.0, 2.0, 200, dtype=np.float32))
    b_orig = b.numpy().copy()

    # 1. overlap_len == 0 must concatenate cleanly (no first[-0:] bug).
    out_zero = holder._sola_algorithm([a, b], overlap_len=0)
    assert out_zero.numel() == 400
    assert np.array_equal(out_zero.numpy(), np.concatenate([a.numpy(), b.numpy()]))

    # 2. Short second fragment (< overlap_len) must not crash or drop first's pending tail.
    short_b = _FakeTensor(np.linspace(1.0, 1.2, 40, dtype=np.float32))
    out_short_b = holder._sola_algorithm([a, short_b], overlap_len=100, search_len=32)
    assert out_short_b.numel() == 200  # 200 - 40 + 40
    assert np.all(np.isfinite(out_short_b.numpy()))

    # 3. Short first fragment (< overlap_len) must not crash with shape mismatch.
    short_a = _FakeTensor(np.linspace(0.0, 0.3, 30, dtype=np.float32))
    out_short_a = holder._sola_algorithm([short_a, b], overlap_len=100, search_len=32)
    assert 200 - 32 <= out_short_a.numel() <= 200
    assert np.all(np.isfinite(out_short_a.numpy()))

    # 4. Empty second fragment preserves first completely.
    empty_b = _FakeTensor(np.zeros((0,), dtype=np.float32))
    out_empty = holder._sola_algorithm([a, empty_b], overlap_len=100, search_len=32)
    assert np.array_equal(out_empty.numpy(), a.numpy())

    # 5. Normal overlap must NOT mutate caller's second tensor in-place (aliasing safety).
    _ = holder._sola_algorithm([a, b], overlap_len=64, search_len=16)
    assert np.array_equal(b.numpy(), b_orig)


def test_worker_stream_cancel_emits_no_residual_tail_and_next_utterance_recovers() -> None:
    """Cancelling mid-stream must emit no residual overlap tail, and the next utterance must recover."""
    upsample_rate = math.prod((10, 8, 2, 2)) * 2  # 640 samples/token
    cancel_state = {"stop": False}
    holder, _enc_p_calls, _sola_calls = _build_streaming_worker_holder(
        [(16, False), (16, False), (12, True), (None, True)]
    )

    emitted_1: list[tuple[np.ndarray, dict[str, Any]]] = []

    def _emit_1(pcm: np.ndarray, meta: dict[str, Any]) -> None:
        emitted_1.append((pcm.copy(), dict(meta)))
        # Trigger cancel right after first chunk is emitted.
        cancel_state["stop"] = True

    summary_1 = holder.stream_synthesize(
        text="第一句中途取消。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: cancel_state["stop"],
        emit_chunk=_emit_1,
    )
    assert summary_1["cancelled"] is True
    assert summary_1["chunk_count"] == 1
    assert len(emitted_1) == 1
    assert emitted_1[0][1]["is_final"] is False

    # Next utterance on the same holder recovers cleanly without residual state.
    cancel_state["stop"] = False
    emitted_2: list[tuple[np.ndarray, dict[str, Any]]] = []
    summary_2 = holder.stream_synthesize(
        text="第二句完整恢复。",
        ge_mix=np.ones((1, 1024, 1), dtype=np.float32),
        chunk_length=16,
        overlap_length=2,
        cancel_check=lambda: cancel_state["stop"],
        emit_chunk=lambda pcm, meta: emitted_2.append((pcm.copy(), dict(meta))),
    )
    assert summary_2["cancelled"] is False
    assert summary_2["t2s_tokens"] == 44
    assert summary_2["chunk_count"] == 3
    assert [m["is_final"] for _, m in emitted_2] == [False, False, True]
    full_wav_2 = np.concatenate([p for p, _ in emitted_2])
    assert full_wav_2.size == 44 * upsample_rate
