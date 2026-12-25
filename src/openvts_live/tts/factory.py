"""Single-entrypoint TTS engine factory for the 3-tier architecture."""

from __future__ import annotations

import logging
import os
from typing import Any

from openvts_live.tts.capabilities import get_tts_capabilities, normalize_tts_tier
from openvts_live.tts.cosyvoice_engine import CosyVoiceTTSEngine
from openvts_live.tts.gpu_runtime import normalize_device_preference
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

logger = logging.getLogger(__name__)


def _resolve_device_for_tier(tier: str, audio_cfg: Any) -> str:
    """Map TTS tier to inference device preference.

    - ``low``: always pinned to ``"cpu"`` (original CPU-only low tier).
    - ``medium`` / ``high``: GPU acceleration (``"gpu"`` by default, covering
      NVIDIA CUDA, AMD ROCm/HIP, and DirectML on medium; honors
      ``audio_cfg.tts_device`` or ``VOICELAB_DEVICE`` when targeting a specific
      GPU such as ``cuda:1`` / ``rocm:1``).
    """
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


def create_tts_engine(audio_cfg: Any) -> OpenVoiceMixerTTSEngine | CosyVoiceTTSEngine:
    """Create the configured TTS synthesizer.

    - ``low``: OpenVoice V2 + MeloTTS on CPU.
    - ``medium``: OpenVoice V2 + MeloTTS on GPU (CUDA / ROCm / DirectML fallback).
    - ``high``: CosyVoice2-0.5B + OpenVoice V2 bridge on GPU (CUDA / ROCm, safe
      CPU / OpenVoice V2 fallback when weights are missing or on DirectML).
    """
    requested_tier = normalize_tts_tier(getattr(audio_cfg, "tts_tier", "low"))
    caps = get_tts_capabilities(requested_tier)
    if not caps.implemented:
        logger.warning(
            "Requested TTS tier %r (%s) is not yet implemented; falling back safely to 'low'.",
            requested_tier,
            caps.label_zh,
        )
        requested_tier = "low"

    runtime_dir = str(
        getattr(audio_cfg, "tts_runtime_dir", "./data/tts_runtime") or "./data/tts_runtime"
    )
    language = str(getattr(audio_cfg, "tts_language", "ZH") or "ZH")
    postprocess_options = getattr(audio_cfg, "tts_postprocess", None)
    speed_multiplier = float(getattr(audio_cfg, "tts_speed_multiplier", 1.0))
    device = _resolve_device_for_tier(requested_tier, audio_cfg)

    if requested_tier == "high":
        raw_fp16 = getattr(audio_cfg, "tts_cosyvoice_fp16", None)
        fp16_opt = bool(raw_fp16) if isinstance(raw_fp16, bool) else None
        return CosyVoiceTTSEngine(
            runtime_dir=runtime_dir,
            language=language,
            device=device,
            fallback_to_cpu=True,
            fp16=fp16_opt,
            postprocess_options=postprocess_options,
            speed_multiplier=speed_multiplier,
        )

    return OpenVoiceMixerTTSEngine(
        runtime_dir=runtime_dir,
        language=language,
        device=device,
        fallback_to_cpu=True,
        postprocess_options=postprocess_options,
        speed_multiplier=speed_multiplier,
    )


__all__ = ["create_tts_engine"]
