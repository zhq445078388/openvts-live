"""Single-entrypoint TTS engine factory for the 3-tier architecture."""

from __future__ import annotations

import logging
import os
from typing import Any

from openvts_live.tts.capabilities import get_tts_capabilities, normalize_tts_tier
from openvts_live.tts.gpu_runtime import normalize_device_preference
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


def create_tts_engine(audio_cfg: Any) -> OpenVoiceMixerTTSEngine:
    """Create the configured TTS synthesizer (``low`` = CPU, ``medium`` = GPU).

    ``high`` remains a forward-looking stub that logs a clear notice and safely
    falls back to the ``low`` (CPU) engine.
    """
    requested_tier = normalize_tts_tier(getattr(audio_cfg, "tts_tier", "low"))
    caps = get_tts_capabilities(requested_tier)
    if not caps.implemented:
        logger.warning(
            "Requested TTS tier %r (%s) is not yet implemented; falling back safely to 'low'.",
            requested_tier,
            caps.label_zh,
        )

    runtime_dir = str(
        getattr(audio_cfg, "tts_runtime_dir", "./data/tts_runtime") or "./data/tts_runtime"
    )
    language = str(getattr(audio_cfg, "tts_language", "ZH") or "ZH")
    postprocess_options = getattr(audio_cfg, "tts_postprocess", None)
    speed_multiplier = float(getattr(audio_cfg, "tts_speed_multiplier", 1.0))
    device = _resolve_device_for_tier(requested_tier if caps.implemented else "low", audio_cfg)

    return OpenVoiceMixerTTSEngine(
        runtime_dir=runtime_dir,
        language=language,
        device=device,
        fallback_to_cpu=True,
        postprocess_options=postprocess_options,
        speed_multiplier=speed_multiplier,
    )


__all__ = ["create_tts_engine"]
