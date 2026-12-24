"""Single-entrypoint TTS engine factory for the 3-tier architecture."""

from __future__ import annotations

import logging
from typing import Any

from openvts_live.tts.capabilities import get_tts_capabilities, normalize_tts_tier
from openvts_live.tts.voicemixer_engine import OpenVoiceMixerTTSEngine

logger = logging.getLogger(__name__)


def create_tts_engine(audio_cfg: Any) -> OpenVoiceMixerTTSEngine:
    """Create the configured TTS synthesizer (currently ``low`` implemented).

    ``medium`` and ``high`` tiers are preserved stubs that log a clear notice
    and safely fall back to the implemented ``low`` tier engine.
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

    return OpenVoiceMixerTTSEngine(
        runtime_dir=runtime_dir,
        language=language,
        postprocess_options=postprocess_options,
        speed_multiplier=speed_multiplier,
    )


__all__ = ["create_tts_engine"]
