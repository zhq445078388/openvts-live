"""VTube Studio WebSocket client, procedural motion mixer, and mock server."""

from __future__ import annotations

from openvts_live.vts.client import (
    API_NAME,
    API_VERSION,
    DEFAULT_PLUGIN_DEVELOPER,
    DEFAULT_PLUGIN_NAME,
    VTSAPIError,
    VTSAuthenticationError,
    VTSClient,
    VTSConnectionError,
    VTSError,
    VTSInputParameterList,
)
from openvts_live.vts.mixer import MotionMixer, VTSController
from openvts_live.vts.mock_server import MockVTSServer, RecordedInjectFrame
from openvts_live.vts.primitives import (
    DEFAULT_BASE_VALUES,
    EASING_FUNCTIONS,
    EMOTION_OFFSETS,
    PARAMETER_BOUNDS,
    cheek_puff_mouth_closure,
    clamp_parameter,
    clamp_parameters,
    evaluate_action,
    evaluate_emotion,
    get_easing,
)
from openvts_live.vts.profiles import (
    OFFLINE_VBRIDGER_PARAMETERS,
    VALID_TRACKING_PROFILES,
    VBRIDGER_CUSTOM_PARAMETER_SPECS,
    VBRIDGER_ONLY_PARAMETERS,
    VBRIDGER_PARAMETER_BOUNDS,
    VTSProfileAdapter,
    synthesize_vbridger_values,
    validate_tracking_profile,
)

__all__ = [
    "API_NAME",
    "API_VERSION",
    "DEFAULT_BASE_VALUES",
    "DEFAULT_PLUGIN_DEVELOPER",
    "DEFAULT_PLUGIN_NAME",
    "EASING_FUNCTIONS",
    "EMOTION_OFFSETS",
    "MockVTSServer",
    "MotionMixer",
    "OFFLINE_VBRIDGER_PARAMETERS",
    "PARAMETER_BOUNDS",
    "RecordedInjectFrame",
    "VALID_TRACKING_PROFILES",
    "VBRIDGER_CUSTOM_PARAMETER_SPECS",
    "VBRIDGER_ONLY_PARAMETERS",
    "VBRIDGER_PARAMETER_BOUNDS",
    "VTSAPIError",
    "VTSAuthenticationError",
    "VTSClient",
    "VTSConnectionError",
    "VTSController",
    "VTSError",
    "VTSInputParameterList",
    "VTSProfileAdapter",
    "cheek_puff_mouth_closure",
    "clamp_parameter",
    "clamp_parameters",
    "evaluate_action",
    "evaluate_emotion",
    "get_easing",
    "synthesize_vbridger_values",
    "validate_tracking_profile",
]
