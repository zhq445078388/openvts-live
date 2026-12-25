"""Single-entrypoint TTS engine factory for the 3-tier architecture."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

from openvts_live.storage.hardware import resolve_allowed_tts_tier
from openvts_live.tts.capabilities import normalize_tts_tier
from openvts_live.tts.gpu_runtime import normalize_device_preference
from openvts_live.tts.qwen_tts_engine import QwenTTSEngine
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

logger = logging.getLogger(__name__)


def _resolve_device_for_tier(tier: str, audio_cfg: Any) -> str:
    """Map TTS tier to OpenVoiceMixer inference device preference.

    - ``low``: always pinned to ``"cpu"`` (original CPU-only low tier).
    - ``medium``: GPU acceleration (``"gpu"`` by default, covering NVIDIA CUDA,
      AMD ROCm/HIP, and DirectML; honors ``audio_cfg.tts_device`` or
      ``VOICELAB_DEVICE`` when targeting a specific GPU such as ``cuda:1`` /
      ``rocm:1``).
    - ``high``: unimplemented stub; safely falls back to ``"cpu"``.
    """
    if tier != "medium":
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
            "Ignoring invalid tts_device %r; defaulting medium tier to 'gpu'.",
            candidate,
        )
        return "gpu"
    return "gpu" if normalized == "auto" else normalized


def create_tts_engine(
    audio_cfg: Any,
    *,
    hardware_report: Mapping[str, Any] | None = None,
) -> OpenVoiceMixerTTSEngine | QwenTTSEngine:
    """Create the configured TTS synthesizer with hardware VRAM hard gating.

    Routes ``low`` -> CPU, ``medium`` -> GPU, ``xhigh`` -> Qwen3-TTS 1.7B.
    When the requested tier exceeds the hardware gate (unless
    ``OPENVTS_IGNORE_HARDWARE_TIER_GATE=1``) or is not yet implemented (``high``
    stub), logs a clear warning and safely downgrades to the highest allowed
    implemented tier.
    """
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

    if effective_tier == "xhigh":
        raw_cfg_device = str(getattr(audio_cfg, "tts_device", "") or "").strip()
        device = "gpu"
        if raw_cfg_device and raw_cfg_device.lower() != "auto":
            try:
                norm = normalize_device_preference(raw_cfg_device)
                device = "gpu" if norm == "auto" else norm
            except ValueError:
                logger.warning(
                    "Ignoring invalid tts_device %r; defaulting xhigh tier to 'gpu'.",
                    raw_cfg_device,
                )
        return QwenTTSEngine(
            runtime_dir=runtime_dir,
            venv_dir=str(getattr(audio_cfg, "tts_qwen_venv_dir", "") or "").strip() or None,
            language=language,
            device=device,
            fallback_to_cpu=True,
            postprocess_options=postprocess_options,
            speed_multiplier=speed_multiplier,
            model_mode=str(getattr(audio_cfg, "tts_qwen_model_mode", "auto") or "auto"),
            speaker=str(getattr(audio_cfg, "tts_qwen_speaker", "") or ""),
            custom_model_id=str(getattr(audio_cfg, "tts_qwen_model_id", "") or ""),
            base_model_id=str(getattr(audio_cfg, "tts_qwen_base_model_id", "") or ""),
        )

    device = _resolve_device_for_tier(effective_tier, audio_cfg)

    return OpenVoiceMixerTTSEngine(
        runtime_dir=runtime_dir,
        language=language,
        device=device,
        fallback_to_cpu=True,
        postprocess_options=postprocess_options,
        speed_multiplier=speed_multiplier,
    )


__all__ = ["create_tts_engine"]
