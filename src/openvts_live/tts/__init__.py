"""OpenVTS-Live unified 4-tier TTS subsystem (default low tier: OpenVoice V2 + MeloTTS)."""

from openvts_live.tts.capabilities import (
    TTS_CAPABILITIES,
    TTS_TIER_ORDER,
    TTSCapabilities,
    TTSTier,
    build_tts_speak_tool_description,
    format_tts_prompt_guidance,
    get_tts_capabilities,
    normalize_tts_tier,
)
from openvts_live.tts.cosyvoice_engine import (
    ENGINE_NAME_COSYVOICE2,
    CosyVoiceTTSEngine,
)
from openvts_live.tts.cosyvoice_prosody import (
    build_cosyvoice_instruction,
    normalize_cosyvoice_emotion,
)
from openvts_live.tts.engine import (
    ENGINE_NAME_FALLBACK,
    SynthesizedAudio,
    SyntheticFallbackTTSEngine,
)
from openvts_live.tts.factory import create_tts_engine
from openvts_live.tts.gpu_runtime import (
    GPUBackend,
    GPUDeviceEntry,
    GPUVendor,
    ResolvedDevice,
    TorchGPURuntime,
    clear_torch_gpu_cache,
    detect_torch_gpu_runtime,
    format_gpu_backend_label,
    normalize_device_preference,
    resolve_inference_device,
    rocm_conv_inference_context,
    suggest_amd_rocm_arch,
)
from openvts_live.tts.lipsync import LipSyncAnalyzer, LipSyncFrame
from openvts_live.tts.pitch import (
    shift_pitch_formant_preserving,
    time_stretch_preserving_pitch,
    transform_speed_and_pitch,
)
from openvts_live.tts.playback import AudioOutputDevice, AudioPlayer, list_output_devices
from openvts_live.tts.postprocess import (
    DEFAULT_POSTPROCESS_OPTIONS,
    STAGE_ORDER,
    normalize_postprocess_options,
    postprocess_audio,
)
from openvts_live.tts.qwen_tts_engine import (
    ENGINE_NAME_QWEN3_TTS,
    QWEN_CUSTOM_SPEAKERS,
    QwenTTSEngine,
    build_qwen_emotion_instruct,
)
from openvts_live.tts.rich_text import (
    RichTextSegment,
    RichTextStyle,
    StitchedRichAudio,
    TimedStageCue,
    apply_extended_speech_style,
    apply_soft_limiter,
    has_rich_text_markup,
    normalize_spoken_text,
    parse_rich_text,
    strip_rich_text,
    synthesize_rich_text_async,
)
from openvts_live.tts.service import TTSService, TTSSynthesizer
from openvts_live.tts.speech_style import (
    SPEECH_STYLE_IDS,
    SPEECH_STYLES,
    SpeechStyle,
    SpeechStyleInfo,
    apply_speech_style,
    normalize_speech_style,
)
from openvts_live.tts.subtitles import SubtitleBroadcaster, render_obs_subtitle_html
from openvts_live.tts.voice_features import FrozenVoiceRef
from openvts_live.tts.voicemixer_engine import (
    ENGINE_NAME_OPENVOICE_MELO,
    OpenVoiceMixerTTSEngine,
    clear_melo_bert_device_caches,
    split_text_for_voicemixer,
)

__all__ = [
    "AudioOutputDevice",
    "AudioPlayer",
    "CosyVoiceTTSEngine",
    "DEFAULT_POSTPROCESS_OPTIONS",
    "ENGINE_NAME_COSYVOICE2",
    "ENGINE_NAME_FALLBACK",
    "ENGINE_NAME_OPENVOICE_MELO",
    "ENGINE_NAME_QWEN3_TTS",
    "FrozenVoiceRef",
    "GPUBackend",
    "GPUDeviceEntry",
    "GPUVendor",
    "LipSyncAnalyzer",
    "LipSyncFrame",
    "OpenVoiceMixerTTSEngine",
    "QWEN_CUSTOM_SPEAKERS",
    "QwenTTSEngine",
    "ResolvedDevice",
    "RichTextSegment",
    "RichTextStyle",
    "SPEECH_STYLES",
    "SPEECH_STYLE_IDS",
    "STAGE_ORDER",
    "SpeechStyle",
    "SpeechStyleInfo",
    "StitchedRichAudio",
    "SubtitleBroadcaster",
    "SynthesizedAudio",
    "SyntheticFallbackTTSEngine",
    "TTS_CAPABILITIES",
    "TTS_TIER_ORDER",
    "TTSCapabilities",
    "TTSService",
    "TTSSynthesizer",
    "TTSTier",
    "TimedStageCue",
    "TorchGPURuntime",
    "apply_extended_speech_style",
    "apply_soft_limiter",
    "apply_speech_style",
    "build_cosyvoice_instruction",
    "build_qwen_emotion_instruct",
    "build_tts_speak_tool_description",
    "clear_melo_bert_device_caches",
    "clear_torch_gpu_cache",
    "create_tts_engine",
    "detect_torch_gpu_runtime",
    "format_gpu_backend_label",
    "format_tts_prompt_guidance",
    "get_tts_capabilities",
    "has_rich_text_markup",
    "list_output_devices",
    "normalize_cosyvoice_emotion",
    "normalize_device_preference",
    "normalize_postprocess_options",
    "normalize_speech_style",
    "normalize_spoken_text",
    "normalize_tts_tier",
    "parse_rich_text",
    "postprocess_audio",
    "render_obs_subtitle_html",
    "resolve_inference_device",
    "rocm_conv_inference_context",
    "shift_pitch_formant_preserving",
    "split_text_for_voicemixer",
    "strip_rich_text",
    "suggest_amd_rocm_arch",
    "synthesize_rich_text_async",
    "time_stretch_preserving_pitch",
    "transform_speed_and_pitch",
]
