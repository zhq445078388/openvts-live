"""Pure-CPU microphone capture, VAD, SenseVoice STT, and anti-self-listening gate."""

from openvts_live.stt.asr import (
    ASRBackend,
    ASRResult,
    NoopASR,
    SenseVoiceASR,
    create_asr,
    find_sensevoice_models,
    get_stt_model_status,
    parse_sensevoice_text,
)
from openvts_live.stt.capture import (
    MicStreamCapture,
    list_input_devices,
    resample_linear,
)
from openvts_live.stt.service import EchoGate, STTService
from openvts_live.stt.vad import (
    EnergyVAD,
    SileroVAD,
    VADBackend,
    create_vad,
    find_silero_model,
)

__all__ = [
    "ASRBackend",
    "ASRResult",
    "EchoGate",
    "EnergyVAD",
    "MicStreamCapture",
    "NoopASR",
    "STTService",
    "SenseVoiceASR",
    "SileroVAD",
    "VADBackend",
    "create_asr",
    "create_vad",
    "find_sensevoice_models",
    "find_silero_model",
    "get_stt_model_status",
    "list_input_devices",
    "parse_sensevoice_text",
    "resample_linear",
]
