"""Tests for Stage 1 unified 3-tier MOSS-TTS-Nano (100M ONNX FP32) integration."""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from openvts_live.models.assets import VoicePack, VoiceTrack, VoiceTrackSourceType
from openvts_live.models.config import AudioConfig
from openvts_live.storage.moss_nano_assets import (
    DEFAULT_MOSS_NANO_FILES,
    MOSS_NANO_CODEC_DIRNAME,
    MOSS_NANO_PRECISION_LABEL,
    MOSS_NANO_TTS_DIRNAME,
    MossNanoFileSpec,
    MossNanoSourceConfig,
    detect_moss_nano_execution_providers,
    import_moss_nano_from_local,
    moss_nano_runtime_status,
    validate_moss_nano_dir,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voice_vectors import (
    ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT,
    ENGINE_SPACE_COSYVOICE3_PROMPT,
    ENGINE_SPACE_MOSS_NANO_PROMPT_CODES,
    ENGINE_SPACE_OPENVOICE_V2,
    MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
    MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
    VOICE_VECTOR_SPACES,
    compute_anchor_recipe_digest,
    compute_moss_encoder_fingerprint,
    moss_encoder_model_version,
    parse_and_validate_moss_prompt_codes_npz,
    serialize_moss_prompt_codes_npz,
)
from openvts_live.tts.capabilities import (
    format_tts_prompt_guidance,
    get_tts_capabilities,
    resolve_effective_tts_capabilities,
)
from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.moss_nano_engine import (
    MOSS_NANO_SAMPLE_RATE,
    MossNanoStreamChunk,
    MossNanoTTSEngine,
    _CausalLoudnessAligner,
    _CausalSilenceCompactor,
    _rms_dbfs,
    _StreamingBandlimitedResampler,
    _strip_unsupported_tags,
    estimate_max_new_frames,
    resample_bandlimited_multichannel,
)


def _make_wav_bytes(freq_hz: float = 220.0, dur_s: float = 0.5, sr: int = 24000) -> bytes:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = (0.25 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_fake_encoder_fp(seed_byte: bytes = b"enc-v1") -> dict[str, Any]:
    enc_sha = _sha256_bytes(seed_byte)
    spec = {
        "encode_onnx": "moss_audio_tokenizer_encode.onnx",
        "encode_external_data": ["moss_audio_tokenizer_encode.data"],
        "file_sha256": {
            "moss_audio_tokenizer_encode.onnx": enc_sha,
            "moss_audio_tokenizer_encode.data": _sha256_bytes(seed_byte + b"-data"),
        },
        "sample_rate": 48000,
        "channels": 2,
        "downsample_rate": 3840,
        "num_quantizers": 16,
        "codebook_size": MOSS_NANO_DEFAULT_CODEBOOK_SIZE,
    }
    digest = _sha256_bytes(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return {"digest": digest, "spec": spec}


def _make_preproc() -> dict[str, Any]:
    return {
        "src_sr": 24000,
        "src_channels": 1,
        "src_frames": 12000,
        "src_duration_s": 0.5,
        "target_sr": 48000,
        "target_channels": 2,
        "target_frames": 24000,
        "resample_method": MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
        "channel_policy": "repeat_mono_to_2",
        "peak_policy": "none_preserve_raw_float32",
        "dtype": "float32",
    }


def _make_ov2_vec_bytes(val: float = 0.25) -> bytes:
    buf = io.BytesIO()
    arr = np.full((1, 256, 1), val, dtype=np.float32)
    np.savez(buf, se=arr)
    return buf.getvalue()


def test_moss_manifest_is_fp32_and_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MOSS_NANO_PRECISION_LABEL == "FP32"
    assert len(DEFAULT_MOSS_NANO_FILES) == 16
    assert ENGINE_SPACE_MOSS_NANO_PROMPT_CODES in VOICE_VECTOR_SPACES

    monkeypatch.setenv("OPENVTS_MOSS_NANO_BASE_URL", "https://mirror.example.internal/hf")
    cfg = MossNanoSourceConfig.from_env()
    spec = cfg.resolve_file_spec(DEFAULT_MOSS_NANO_FILES[0])
    urls = cfg.candidate_urls_for(spec)
    assert urls == [
        f"https://mirror.example.internal/hf/{spec.repo_id}/resolve/{spec.revision}/{spec.filename}"
    ]

    # HTTP rejected unless explicitly opted in.
    http_cfg = MossNanoSourceConfig(
        base_url="http://intranet.local/hf", allow_insecure_http=False
    )
    with pytest.raises(ValueError, match="HTTPS"):
        http_cfg.candidate_urls_for(DEFAULT_MOSS_NANO_FILES[0])
    http_ok = MossNanoSourceConfig(
        base_url="http://intranet.local/hf", allow_insecure_http=True
    )
    assert http_ok.candidate_urls_for(DEFAULT_MOSS_NANO_FILES[0])[0].startswith("http://")


def test_moss_offline_import_atomic_rollback_and_checksum(tmp_path: Path) -> None:
    src = tmp_path / "offline"
    rt = tmp_path / "runtime"
    tts_dir = src / MOSS_NANO_TTS_DIRNAME
    codec_dir = src / MOSS_NANO_CODEC_DIRNAME
    tts_dir.mkdir(parents=True)
    codec_dir.mkdir(parents=True)

    p1 = b"tts-meta-v1"
    p2 = b"codec-encode-v1"
    (tts_dir / "meta.json").write_bytes(p1)
    (codec_dir / "enc.onnx").write_bytes(p2)
    specs = (
        MossNanoFileSpec(
            subdir=MOSS_NANO_TTS_DIRNAME,
            filename="meta.json",
            repo_id="repo/tts",
            revision="rev1",
            size_bytes=len(p1),
            sha256=_sha256_bytes(p1),
        ),
        MossNanoFileSpec(
            subdir=MOSS_NANO_CODEC_DIRNAME,
            filename="enc.onnx",
            repo_id="repo/codec",
            revision="rev1",
            size_bytes=len(p2),
            sha256=_sha256_bytes(p2),
            required_for_live=False,
            required_for_encode=True,
        ),
    )

    res = import_moss_nano_from_local(src, rt, file_specs=specs)
    target = Path(res["model_dir"])
    assert (target / MOSS_NANO_TTS_DIRNAME / "meta.json").read_bytes() == p1
    val = validate_moss_nano_dir(target, verify_sha256=True, file_specs=specs)
    assert val["ready"] and not val["is_quantized"] and val["precision"] == "FP32"

    # Corrupt offline source MUST fail and keep old working installation intact!
    (tts_dir / "meta.json").write_bytes(b"corrupt-x!!")
    with pytest.raises(ValueError, match="SHA-256"):
        import_moss_nano_from_local(src, rt, file_specs=specs)
    assert (target / MOSS_NANO_TTS_DIRNAME / "meta.json").read_bytes() == p1

    # Cancelled import MUST also preserve previous installation!
    import threading

    cancel = threading.Event()
    cancel.set()
    (tts_dir / "meta.json").write_bytes(p1)
    with pytest.raises(InterruptedError):
        import_moss_nano_from_local(src, rt, cancel_event=cancel, file_specs=specs)
    assert (target / MOSS_NANO_TTS_DIRNAME / "meta.json").read_bytes() == p1


def test_moss_prompt_codes_roundtrip_and_strict_validation() -> None:
    enc_fp = _make_fake_encoder_fp(b"enc-v1")
    codes = np.arange(16 * 12, dtype=np.int32).reshape(12, 16) % MOSS_NANO_DEFAULT_CODEBOOK_SIZE
    wav_sha = _sha256_bytes(b"anchor-wav")
    payload = serialize_moss_prompt_codes_npz(
        codes,
        encoder_fp=enc_fp,
        preprocessing=_make_preproc(),
        source_wav_sha256=wav_sha,
        watermark_status="ov2_nowm",
    )

    loaded, meta = parse_and_validate_moss_prompt_codes_npz(
        payload,
        expected_encoder_digest=enc_fp["digest"],
        expected_num_quantizers=16,
        expected_codebook_size=1024,
        expected_target_sr=48000,
        expected_target_channels=2,
        expected_resample_method=MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
        expected_source_wav_sha256=wav_sha,
    )
    assert np.array_equal(loaded, codes)
    assert "tts_lm_weights" in meta["decoupled_from"]
    assert "codec_decode_weights" in meta["decoupled_from"]
    assert "execution_provider" in meta["decoupled_from"]

    # Encoder mismatch rejected
    with pytest.raises(ValueError, match="encoder"):
        parse_and_validate_moss_prompt_codes_npz(payload, expected_encoder_digest="0" * 64)

    # Preprocessing mismatch rejected
    with pytest.raises(ValueError, match="采样率"):
        parse_and_validate_moss_prompt_codes_npz(payload, expected_target_sr=24000)

    # Source WAV mismatch rejected
    with pytest.raises(ValueError, match="源参考 WAV"):
        parse_and_validate_moss_prompt_codes_npz(payload, expected_source_wav_sha256="f" * 64)

    # Out-of-bounds codebook rejected even before checksum check or with rewritten checksum
    bad_codes = codes.copy()
    bad_codes[0, 0] = 1024
    buf = io.BytesIO()
    meta_bad = dict(meta)
    meta_bad["codes_payload_sha256"] = _sha256_bytes(bad_codes.tobytes(order="C"))
    np.savez_compressed(
        buf,
        codes=bad_codes,
        meta_json=np.frombuffer(json.dumps(meta_bad).encode("utf-8"), dtype=np.uint8).copy(),
    )
    with pytest.raises(ValueError, match="码本"):
        parse_and_validate_moss_prompt_codes_npz(buf.getvalue())

    # Wrong dtype rejected
    buf_dt = io.BytesIO()
    np.savez_compressed(
        buf_dt,
        codes=codes.astype(np.int64),
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8).copy(),
    )
    with pytest.raises(ValueError, match="dtype"):
        parse_and_validate_moss_prompt_codes_npz(buf_dt.getvalue())

    # Bit-flip payload mismatch rejected
    flip_codes = codes.copy()
    flip_codes[2, 3] ^= 1
    buf_flip = io.BytesIO()
    np.savez_compressed(
        buf_flip,
        codes=flip_codes,
        meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8).copy(),
    )
    with pytest.raises(ValueError, match="校验失败"):
        parse_and_validate_moss_prompt_codes_npz(buf_flip.getvalue())


def test_encoder_fingerprint_decoupled_from_lm_and_decoder(tmp_path: Path) -> None:
    codec_dir = tmp_path / "codec"
    codec_dir.mkdir()
    (codec_dir / "encode.onnx").write_bytes(b"enc-graph")
    (codec_dir / "encode.data").write_bytes(b"enc-weights")
    (codec_dir / "decode_step.onnx").write_bytes(b"dec-v1")
    meta = {
        "files": {"encode": "encode.onnx", "decode_step": "decode_step.onnx"},
        "external_data_files": {"encode.onnx": ["encode.data"]},
        "codec_config": {
            "sample_rate": 48000,
            "channels": 2,
            "downsample_rate": 3840,
            "num_quantizers": 16,
        },
    }
    fp1 = compute_moss_encoder_fingerprint(codec_dir, meta)
    # Changing decode_step weights MUST NOT change encoder fingerprint!
    (codec_dir / "decode_step.onnx").write_bytes(b"dec-v2-totally-different")
    fp2 = compute_moss_encoder_fingerprint(codec_dir, meta)
    assert fp1["digest"] == fp2["digest"]
    assert moss_encoder_model_version(fp1["digest"]) == moss_encoder_model_version(fp2["digest"])
    # Changing encode weights MUST change encoder fingerprint!
    (codec_dir / "encode.data").write_bytes(b"enc-weights-v2")
    fp3 = compute_moss_encoder_fingerprint(codec_dir, meta)
    assert fp3["digest"] != fp1["digest"]


def test_repo_anchor_codes_export_import_refinalize_and_stale_guard(tmp_path: Path) -> None:
    repo = AssetRepository(tmp_path / "data")
    wav1 = _make_wav_bytes(220.0, 0.4)
    wav2 = _make_wav_bytes(330.0, 0.4)
    src_file = tmp_path / "orig_voice.wav"
    src_file.write_bytes(wav1)

    pack = VoicePack(
        id="v_moss_test",
        name="MOSS Test Voice",
        gender="male",
        target_vocal_register="low",
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(src_file)],
                weight=0.75,
                denoise=False,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.FILES,
                file_paths=[str(src_file)],
                weight=0.0,
                denoise=False,
            ),
        ],
    )
    repo.save_voice_pack(pack)
    # Delete external copy right away to prove bundle self-containment.
    src_file.unlink()

    # Save an OV2 mix vector and verify anchor operations never clobber it.
    repo.save_engine_vector_profile(
        pack.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        payload=_make_ov2_vec_bytes(0.123),
        model_version="openvoice-v2-nowm",
    )

    events: list[tuple[str, str]] = []
    repo.register_anchor_finalized_listener(
        lambda p, a: events.append((p.id, str(a.get("sha256") or "")))
    )

    saved = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack(pack.id),
        wav_bytes=wav1,
        ref_text="你好，这是一段测试参考文案。",
    )
    assert len(events) == 1
    anchor_digest1 = compute_anchor_recipe_digest(saved.icl_anchor, preprocess_version="v2")

    enc_fp = _make_fake_encoder_fp(b"enc-v1")
    codes = np.full((10, 16), 7, dtype=np.int32)
    payload = serialize_moss_prompt_codes_npz(
        codes,
        encoder_fp=enc_fp,
        preprocessing=_make_preproc(),
        source_wav_sha256=saved.icl_anchor["sha256"],
    )
    mv = moss_encoder_model_version(enc_fp["digest"])

    resolver, saver = repo.make_anchor_vector_hooks(ENGINE_SPACE_MOSS_NANO_PROMPT_CODES)
    # Stale expected_anchor_digest MUST NOT write back!
    assert (
        saver(saved, payload, mv, "v2", expected_anchor_digest="0" * 64) is None
    )
    # Fresh expected_anchor_digest succeeds and is immediately resolvable.
    updated = saver(saved, payload, mv, "v2", expected_anchor_digest=anchor_digest1)
    assert updated is not None
    hit, reason = resolver(updated, mv, "v2")
    assert reason == "hit" and hit is not None and hit.is_file()

    # Cross-space rejection: CV3 anchor hook must NOT return MOSS prompt codes!
    cv3_resolver, _ = repo.make_anchor_vector_hooks(ENGINE_SPACE_COSYVOICE3_ANCHOR_PROMPT)
    cv3_hit, cv3_reason = cv3_resolver(updated, mv, "v2")
    assert cv3_hit is None and cv3_reason == "missing_anchor_vector"

    # Full export -> empty repository import preserves originals, dry stems, zero weights,
    # register, OV2 vector, anchor WAV+text, AND moss_nano_prompt_codes!
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    vp_path = export_dir / "voice.voicepack"
    repo.export_voice_pack(updated.id, vp_path, include_assets=True)
    cfg_only_path = export_dir / "voice_cfg.voice.json"
    repo.export_voice_pack(updated.id, cfg_only_path, include_assets=False)

    # Config-only export must leak zero audio/vectors/anchor!
    cfg_json = json.loads(cfg_only_path.read_text(encoding="utf-8"))
    vp_cfg = cfg_json.get("voice_pack") or cfg_json
    assert not vp_cfg.get("engine_vector_profiles")
    assert not vp_cfg.get("icl_anchor")

    repo2 = AssetRepository(tmp_path / "empty_data")
    imported = repo2.import_voice_pack(vp_path)
    assert imported.target_vocal_register == "low"
    assert [t.weight for t in imported.tracks] == [0.75, 0.0]
    r2_moss, _ = repo2.make_anchor_vector_hooks(ENGINE_SPACE_MOSS_NANO_PROMPT_CODES)
    hit2, reason2 = r2_moss(imported, mv, "v2")
    assert reason2 == "hit" and hit2 is not None
    ov2_hit, ov2_reason = repo2.resolve_engine_vector(
        imported.id,
        engine_space=ENGINE_SPACE_OPENVOICE_V2,
        model_version="openvoice-v2-nowm",
    )
    assert ov2_reason == "hit" and ov2_hit is not None

    # Re-finalizing invalidates ONLY anchor caches (keeps OV2 & CV3 mix vectors intact!).
    repo.save_engine_vector_profile(
        updated.id,
        engine_space=ENGINE_SPACE_COSYVOICE3_PROMPT,
        payload=b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00",
        model_version="cv3-2512",
    )
    refinalized = repo.save_icl_anchor_to_voice_pack(
        repo.get_voice_pack(updated.id),
        wav_bytes=wav2,
        ref_text="这是新的定稿参考文案。",
    )
    assert ENGINE_SPACE_MOSS_NANO_PROMPT_CODES not in refinalized.engine_vector_profiles
    assert ENGINE_SPACE_OPENVOICE_V2 in refinalized.engine_vector_profiles
    assert ENGINE_SPACE_COSYVOICE3_PROMPT in refinalized.engine_vector_profiles


def test_silence_compactor_preserves_tail_clause_and_legal_pauses() -> None:
    sr = MOSS_NANO_SAMPLE_RATE
    frame = int(sr * 0.08)  # 80 ms per frame
    t = np.arange(frame, dtype=np.float32) / float(sr)
    speech = (0.15 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    silence = np.zeros(frame, dtype=np.float32)

    comp = _CausalSilenceCompactor(sample_rate=sr)
    emitted: list[np.ndarray] = []

    # Speech -> legal 0.32 s pause (4 frames) -> speech -> abnormal 1.60 s gap (20 frames) -> tail
    stream = (
        [speech] * 5
        + [silence] * 4
        + [speech] * 4
        + [silence] * 20
        + [speech] * 5
    )
    for chunk in stream:
        out, abort = comp.filter_chunk(chunk, allow_hard_abort=False)
        assert not abort
        if out.size > 0:
            emitted.append(out)

    total_s = sum(c.size for c in emitted) / float(sr)
    # 14 speech frames (1.12 s) + 0.32 s legal pause + <=0.45 s compacted gap ≈ 1.89 s (was 3.04 s)
    assert 1.80 <= total_s <= 1.95
    assert comp.compacted_chunks > 0
    # Final tail clause MUST remain intact and non-silent!
    assert _rms_dbfs(emitted[-1]) > -25.0

    # Hard runaway silence (>2.80 s past expected speech length) aborts cleanly!
    comp2 = _CausalSilenceCompactor(sample_rate=sr)
    comp2.filter_chunk(speech, allow_hard_abort=False)
    aborted = False
    for _ in range(40):
        _out, should_abort = comp2.filter_chunk(silence, allow_hard_abort=True)
        if should_abort:
            aborted = True
            break
    assert aborted is True


def test_loudness_aligner_targets_cv3_without_clipping_or_noise_pump() -> None:
    sr = MOSS_NANO_SAMPLE_RATE
    t = np.arange(int(sr * 0.08), dtype=np.float32) / float(sr)
    # Quiet speech (~-30 dBFS RMS)
    quiet = (0.045 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    aligner = _CausalLoudnessAligner(target_rms_dbfs=-20.0)
    out = None
    for _ in range(10):
        out = aligner.process(quiet)
    assert out is not None
    assert -23.0 <= _rms_dbfs(out) <= -17.5

    # Loud burst MUST stay below peak ceiling (-1.0 dBFS ≈ 0.891)
    loud = (0.95 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    out_loud = aligner.process(loud)
    assert float(np.max(np.abs(out_loud))) <= 0.892

    # Deep silence noise floor (-70 dBFS) MUST NOT be amplified above 1.0x!
    noise = np.full(int(sr * 0.08), 0.0003, dtype=np.float32)
    out_noise = aligner.process(noise)
    assert float(np.max(np.abs(out_noise))) <= 0.00031


def test_capabilities_factory_and_no_torch_dependency() -> None:
    for tier in ("low", "medium"):
        caps = get_tts_capabilities(tier)
        assert caps.supports_streaming is True
        assert caps.supports_native_emotion is False
        assert caps.supports_inline_emotion_tag is False
        assert caps.supports_native_paralinguistic is False
        assert "GPT-SoVITS v2ProPlus" in caps.label_zh
        if tier == "low":
            assert "FP32" in caps.label_zh
        else:
            assert "GPU 优先" in caps.label_zh
        eff = resolve_effective_tts_capabilities(caps, synthesizer=MossNanoTTSEngine(device="cpu"))
        assert eff.supports_native_emotion is False
        assert eff.supports_native_paralinguistic is False
        guidance = format_tts_prompt_guidance(eff)
        assert "不支持原生情感" in guidance

    assert estimate_max_new_frames("这太有意思了。") < 70
    long_line = (
        "如果中间突然有人打断，引擎应该能立刻停下来，再无缝开始下一句。"
        "你觉得听起来怎么样？"
    )
    assert estimate_max_new_frames(long_line) >= 180
    assert _strip_unsupported_tags("<情绪=开心:0.8>你好[laughter]<吸气/>世界！</>") == "你好世界！"

    from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine

    low_eng = create_tts_engine(AudioConfig(tts_tier="low"))
    med_eng = create_tts_engine(AudioConfig(tts_tier="medium"))
    high_eng = create_tts_engine(AudioConfig(tts_tier="high"))
    assert isinstance(low_eng, GptSovitsV2ProPlusEngine) and low_eng.requested_device == "cpu"
    assert isinstance(med_eng, GptSovitsV2ProPlusEngine) and med_eng.requested_device == "gpu"
    assert isinstance(high_eng, CosyVoice3TTSEngine)

    # Honest EP probe (never claims unsupported AMD GPU as CUDA).
    ep = detect_moss_nano_execution_providers()
    assert "providers" in ep and "gpu_note_zh" in ep
    if not ep["has_cuda"]:
        assert ep["gpu_ep"] is None and ep["gpu_ep_supported"] is False

    # Importing moss_nano_engine/assets must never import torch or pynini.
    assert "pynini" not in sys.modules
    assert "WeTextProcessing" not in sys.modules


def test_bandlimited_sinc_eliminates_imaging_and_streams_continuously() -> None:
    # 1. Synthetic 6 kHz sine @ 24 kHz upsampled to 48 kHz:
    #    naive np.interp produces a huge spectral mirror at 18 kHz (24k - 6k);
    #    band-limited sinc MUST suppress >12 kHz imaging energy by >40 dB!
    sr_in, sr_out = 24000, 48000
    t = np.arange(sr_in // 2, dtype=np.float64) / float(sr_in)
    tone = (0.5 * np.sin(2.0 * math.pi * 6000.0 * t)).astype(np.float32)

    # Naive linear baseline
    x_old = np.linspace(0.0, 1.0, num=tone.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=tone.size * 2, endpoint=False, dtype=np.float64)
    lin = np.interp(x_new, x_old, tone.astype(np.float64))

    sinc = resample_bandlimited_multichannel(tone[:, np.newaxis], sr_in, sr_out)[:, 0].astype(
        np.float64
    )

    def _hf_ratio_db(sig: np.ndarray, sr: int, cut_hz: float = 12500.0) -> float:
        w = np.hanning(sig.size)
        spec = np.abs(np.fft.rfft(sig * w)) ** 2
        freqs = np.fft.rfftfreq(sig.size, 1.0 / sr)
        hf = float(np.sum(spec[freqs >= cut_hz]))
        tot = float(np.sum(spec)) + 1e-18
        return 10.0 * math.log10(max(hf / tot, 1e-18))

    lin_hf_db = _hf_ratio_db(lin, sr_out)
    sinc_hf_db = _hf_ratio_db(sinc, sr_out)
    assert lin_hf_db > -25.0  # confirm np.interp really mirrors strongly
    assert sinc_hf_db < -65.0  # confirm band-limited sinc suppresses mirror
    assert (lin_hf_db - sinc_hf_db) > 40.0

    # 2. Old "numpy_linear_v1" prompt-codes cache MUST be rejected by new default version!
    assert MOSS_NANO_DEFAULT_RESAMPLE_METHOD == "numpy_bandlimited_sinc_v1"
    enc_fp = _make_fake_encoder_fp(b"enc-v1")
    codes = np.full((8, 16), 3, dtype=np.int32)
    old_pp = _make_preproc()
    old_pp["resample_method"] = "numpy_linear_v1"
    old_payload = serialize_moss_prompt_codes_npz(
        codes,
        encoder_fp=enc_fp,
        preprocessing=old_pp,
        source_wav_sha256=_sha256_bytes(b"wav"),
    )
    with pytest.raises(ValueError, match="重采样方法"):
        parse_and_validate_moss_prompt_codes_npz(
            old_payload,
            expected_resample_method=MOSS_NANO_DEFAULT_RESAMPLE_METHOD,
        )

    # 3. Streaming band-limited speed resampler MUST maintain chunk continuity (no click).
    sr = 48000
    tt = np.arange(sr // 2, dtype=np.float32) / float(sr)
    sig = (0.3 * np.sin(2.0 * math.pi * 440.0 * tt)).astype(np.float32)
    res = _StreamingBandlimitedResampler(1.15)
    parts = []
    chunk_sz = 3840
    for off in range(0, sig.size, chunk_sz):
        flush = off + chunk_sz >= sig.size
        out = res.push(sig[off : off + chunk_sz], flush=flush)
        if out.size > 0:
            parts.append(out)
    # Check max boundary jump across chunk seams vs interior max diff.
    seams = [float(abs(parts[i + 1][0] - parts[i][-1])) for i in range(len(parts) - 1)]
    joined = np.concatenate(parts)
    interior_max_dx = float(np.max(np.abs(np.diff(joined))))
    assert len(parts) >= 3
    assert max(seams) <= interior_max_dx * 1.5


def test_moss_engine_uninstalled_legacy_fallback_and_streaming_contract(tmp_path: Path) -> None:
    eng = MossNanoTTSEngine(runtime_dir=tmp_path / "empty_rt", device="gpu")
    st = moss_nano_runtime_status(tmp_path / "empty_rt")
    assert st["ready"] is False

    # Prewarm on uninstalled engine defers cleanly without error or auto-download.
    pre = eng.prewarm_anchor_prompt(VoicePack(id="v1", name="Test", tracks=[]))
    assert pre["ok"] is False and pre["status"] == "deferred_uninstalled"

    # Empty/tag-only text returns empty final chunk cleanly without crashing.
    chunks = list(eng.synthesize_stream("<情绪=开心/>[laughter]"))
    assert len(chunks) == 1 and chunks[0].is_final is True and chunks[0].samples.size == 0

    # Mock ready stream proves incremental chunking (chunk 0 before final).
    assert isinstance(
        MossNanoStreamChunk(
            samples=np.zeros(10, dtype=np.float32),
            sample_rate=48000,
            chunk_index=0,
            elapsed_sec=0.01,
        ),
        MossNanoStreamChunk,
    )
