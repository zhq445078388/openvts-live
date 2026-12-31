"""Single-entrypoint TTS engine factory for the 4-tier architecture."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from openvts_live.storage.hardware import resolve_allowed_tts_tier
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.tts.cosyvoice3_engine import CosyVoice3TTSEngine
from openvts_live.tts.cosyvoice_engine import CosyVoiceTTSEngine
from openvts_live.tts.gpt_sovits_engine import GptSovitsV2ProPlusEngine
from openvts_live.tts.gpu_runtime import normalize_device_preference
from openvts_live.tts.indextts25_engine import Indextts25TTSEngine

logger = logging.getLogger(__name__)


def _resolve_device_for_tier(tier: str, audio_cfg: Any) -> str:
    """Map TTS tier to inference device preference.

    - ``low``: always pinned to ``"cpu"`` (original CPU-only low tier).
    - ``xhigh``: IndexTTS 2.5 Q8_0 (audio.cpp) defaults to ``"cpu"`` and honors
      ``audio_cfg.tts_indextts25_backend`` (``"cpu"`` or candidate ``"vulkan"``).
    - ``medium`` / ``high``: GPU acceleration (``"gpu"`` by default, honors
      ``audio_cfg.tts_device`` or ``VOICELAB_DEVICE``).
    """
    if tier == "xhigh":
        raw_be = str(getattr(audio_cfg, "tts_indextts25_backend", "cpu") or "cpu").strip().lower()
        return "vulkan" if raw_be == "vulkan" else "cpu"
    if tier not in ("medium", "high"):
        return "cpu"

    raw_cfg_device = str(getattr(audio_cfg, "tts_device", "") or "").strip()
    raw_env_device = str(os.environ.get("VOICELAB_DEVICE") or "").strip()
    candidate = (
        raw_cfg_device
        if raw_cfg_device and raw_cfg_device.lower() != "auto"
        else raw_env_device
    )
    if not candidate:
        return "gpu"
    try:
        normalized = normalize_device_preference(candidate)
    except ValueError:
        logger.warning(
            "Ignoring invalid tts_device %r; defaulting %s tier to 'gpu'.",
            candidate,
            tier,
        )
        return "gpu"
    return "gpu" if normalized == "auto" else normalized


def create_tts_engine(
    audio_cfg: Any,
    *,
    hardware_report: Mapping[str, Any] | None = None,
    data_dir: str | Path | None = None,
    features_dir: str | Path | None = None,
    icl_anchor_resolver: Any | None = None,
    vector_resolver: Any | None = None,
    vector_saver: Any | None = None,
    anchor_vector_resolver: Any | None = None,
    anchor_vector_saver: Any | None = None,
    ov2_vector_resolver: Any | None = None,
    ov2_vector_saver: Any | None = None,
    moss_codes_resolver: Any | None = None,
    moss_codes_saver: Any | None = None,
    gpt_ge_resolver: Any | None = None,
    gpt_ge_saver: Any | None = None,
) -> (
    GptSovitsV2ProPlusEngine
    | CosyVoice3TTSEngine
    | CosyVoiceTTSEngine
    | Indextts25TTSEngine
):
    """Create the configured TTS synthesizer with hardware gating.

    - ``low``: GPT-SoVITS v2ProPlus on CPU FP32 (no silent fallback to MOSS/OV2).
    - ``medium``: GPT-SoVITS v2ProPlus preferring GPU with real operator probe and
      explicit observable fallback to GPT-SoVITS CPU FP32.
    - ``high``: Fun-CosyVoice3-0.5B-2512 quantized GGUF (``Lourdle/cosyvoice.cpp``)
      consuming finalized 24 kHz anchors (Vulkan discrete GPU / CPU fallback).
    - ``xhigh``: IndexTTS 2.5 Q8_0 (``audio.cpp``) local native engine consuming
      finalized 24 kHz anchors (CPU baseline with optional Vulkan candidate).

    When the requested tier exceeds the hardware gate (unless
    ``OPENVTS_IGNORE_HARDWARE_TIER_GATE=1``), logs a clear warning and safely
    downgrades to the highest allowed implemented tier.
    """
    _ = features_dir
    requested_tier = normalize_tts_tier(getattr(audio_cfg, "tts_tier", "low"))
    effective_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(
        requested_tier,
        hardware_report=hardware_report,
    )
    if downgraded:
        logger.warning(
            "TTS tier %r downgraded to %r: %s",
            requested_tier,
            effective_tier,
            downgrade_reason,
        )

    runtime_dir = str(
        getattr(audio_cfg, "tts_runtime_dir", "./data/tts_runtime") or "./data/tts_runtime"
    )
    language = str(getattr(audio_cfg, "tts_language", "ZH") or "ZH")
    postprocess_options = getattr(audio_cfg, "tts_postprocess", None)
    speed_multiplier = float(getattr(audio_cfg, "tts_speed_multiplier", 1.0))
    device = _resolve_device_for_tier(effective_tier, audio_cfg)

    if effective_tier == "high":
        raw_chunk_val = getattr(audio_cfg, "tts_cosyvoice3_chunk_tokens", 20)
        raw_chunk_tokens = 20 if raw_chunk_val is None else int(raw_chunk_val)
        cfg_be = str(getattr(audio_cfg, "tts_cosyvoice3_backend", "vulkan") or "vulkan").strip()
        effective_device = device
        if device == "gpu" and cfg_be.lower() in ("cpu", "cuda", "vulkan"):
            effective_device = cfg_be.lower()
        return CosyVoice3TTSEngine(
            runtime_dir=runtime_dir,
            language=language,
            device=effective_device,
            fallback_to_cpu=True,
            postprocess_options=postprocess_options,
            speed_multiplier=speed_multiplier,
            chunk_tokens=raw_chunk_tokens,
            icl_anchor_resolver=icl_anchor_resolver,
            vector_resolver=vector_resolver,
            vector_saver=vector_saver,
            anchor_vector_resolver=anchor_vector_resolver,
            anchor_vector_saver=anchor_vector_saver,
        )

    if effective_tier == "xhigh":
        idx_backend = str(
            getattr(audio_cfg, "tts_indextts25_backend", "cpu") or "cpu"
        ).strip().lower()
        raw_idx_threads = getattr(audio_cfg, "tts_indextts25_threads", None)
        if raw_idx_threads is None or int(raw_idx_threads or 0) <= 0:
            idx_threads = max(4, min((os.cpu_count() or 8) // 2, 8))
        else:
            idx_threads = int(raw_idx_threads)
        idx_offline = str(getattr(audio_cfg, "tts_indextts25_offline_dir", "") or "").strip()
        idx_seed_raw = getattr(audio_cfg, "tts_indextts25_seed", None)
        idx_seed = int(idx_seed_raw) if idx_seed_raw is not None else None
        return Indextts25TTSEngine(
            runtime_dir=runtime_dir,
            data_dir=data_dir,
            language=language,
            backend_preference=idx_backend,
            threads=idx_threads,
            device=device,
            fallback_to_cpu=True,
            postprocess_options=postprocess_options,
            speed_multiplier=speed_multiplier,
            seed=idx_seed,
            offline_dir=idx_offline,
            icl_anchor_resolver=icl_anchor_resolver,
            hardware_report=hardware_report,
        )

    _ = (ov2_vector_resolver, ov2_vector_saver, moss_codes_resolver, moss_codes_saver)
    gpt_model_dir = str(getattr(audio_cfg, "tts_gpt_sovits_model_dir", "") or "").strip() or None
    gpt_offline_dir = str(getattr(audio_cfg, "tts_gpt_sovits_offline_dir", "") or "").strip() or None
    gpt_code_dir = str(getattr(audio_cfg, "tts_gpt_sovits_code_dir", "") or "").strip() or None
    gpt_python_exe = str(getattr(audio_cfg, "tts_gpt_sovits_python_exe", "") or "").strip() or None
    gpt_pydeps_dir = str(getattr(audio_cfg, "tts_gpt_sovits_pydeps_dir", "") or "").strip() or None
    gpt_threads = int(getattr(audio_cfg, "tts_gpt_sovits_threads", 0) or 0)
    gpt_gpu_backend = str(getattr(audio_cfg, "tts_gpt_sovits_gpu_backend", "auto") or "auto").strip().lower()
    gpt_chunk_length = int(getattr(audio_cfg, "tts_gpt_sovits_chunk_length", 16) or 16)
    gpt_seed_raw = getattr(audio_cfg, "tts_gpt_sovits_seed", 42)
    gpt_seed = 42 if gpt_seed_raw is None else int(gpt_seed_raw)
    return GptSovitsV2ProPlusEngine(
        runtime_dir=runtime_dir,
        tier=effective_tier,
        model_dir=gpt_model_dir,
        offline_dir=gpt_offline_dir,
        code_dir=gpt_code_dir,
        python_exe=gpt_python_exe,
        pydeps_dir=gpt_pydeps_dir,
        language=language,
        device="cpu" if effective_tier == "low" else device,
        gpu_backend="cpu" if effective_tier == "low" else gpt_gpu_backend,
        fallback_to_cpu=(effective_tier == "low" or gpt_gpu_backend in ("auto", "cpu")),
        threads=gpt_threads,
        chunk_length=gpt_chunk_length,
        seed=gpt_seed,
        postprocess_options=postprocess_options,
        speed_multiplier=speed_multiplier,
        gpt_ge_resolver=gpt_ge_resolver,
        gpt_ge_saver=gpt_ge_saver,
    )


__all__ = ["create_tts_engine"]
