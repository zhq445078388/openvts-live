"""OpenVTS-Live unified 4-tier TTS subsystem.

Uses PEP 562 lazy attribute loading so isolated worker subprocesses launched
via ``python -m openvts_live.tts.gpt_sovits_native_worker`` do not eagerly
import host-only modules (e.g. ``factory`` -> ``cosyvoice3_assets`` ->
``httpx``), while keeping the full public import API unchanged.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TTS_CAPABILITIES": ("openvts_live.tts.capabilities", "TTS_CAPABILITIES"),
    "TTS_TIER_ORDER": ("openvts_live.tts.capabilities", "TTS_TIER_ORDER"),
    "TTSCapabilities": ("openvts_live.tts.capabilities", "TTSCapabilities"),
    "TTSTier": ("openvts_live.tts.capabilities", "TTSTier"),
    "build_tts_speak_tool_description": (
        "openvts_live.tts.capabilities",
        "build_tts_speak_tool_description",
    ),
    "format_tts_prompt_guidance": (
        "openvts_live.tts.capabilities",
        "format_tts_prompt_guidance",
    ),
    "get_tts_capabilities": ("openvts_live.tts.capabilities", "get_tts_capabilities"),
    "normalize_tts_tier": ("openvts_live.tts.capabilities", "normalize_tts_tier"),
    "ENGINE_NAME_COSYVOICE2": ("openvts_live.tts.cosyvoice_engine", "ENGINE_NAME_COSYVOICE2"),
    "CosyVoiceTTSEngine": ("openvts_live.tts.cosyvoice_engine", "CosyVoiceTTSEngine"),
    "build_cosyvoice_instruction": (
        "openvts_live.tts.cosyvoice_prosody",
        "build_cosyvoice_instruction",
    ),
    "normalize_cosyvoice_emotion": (
        "openvts_live.tts.cosyvoice_prosody",
        "normalize_cosyvoice_emotion",
    ),
    "ENGINE_NAME_FALLBACK": ("openvts_live.tts.engine", "ENGINE_NAME_FALLBACK"),
    "SynthesizedAudio": ("openvts_live.tts.engine", "SynthesizedAudio"),
    "SyntheticFallbackTTSEngine": (
        "openvts_live.tts.engine",
        "SyntheticFallbackTTSEngine",
    ),
    "create_tts_engine": ("openvts_live.tts.factory", "create_tts_engine"),
    "ENGINE_NAME_GPT_SOVITS_V2PROPLUS": (
        "openvts_live.tts.gpt_sovits_engine",
        "ENGINE_NAME_GPT_SOVITS_V2PROPLUS",
    ),
    "GptSovitsStreamChunk": (
        "openvts_live.tts.gpt_sovits_engine",
        "GptSovitsStreamChunk",
    ),
    "GptSovitsV2ProPlusEngine": (
        "openvts_live.tts.gpt_sovits_engine",
        "GptSovitsV2ProPlusEngine",
    ),
    "GPUBackend": ("openvts_live.tts.gpu_runtime", "GPUBackend"),
    "GPUDeviceEntry": ("openvts_live.tts.gpu_runtime", "GPUDeviceEntry"),
    "GPUVendor": ("openvts_live.tts.gpu_runtime", "GPUVendor"),
    "ResolvedDevice": ("openvts_live.tts.gpu_runtime", "ResolvedDevice"),
    "TorchGPURuntime": ("openvts_live.tts.gpu_runtime", "TorchGPURuntime"),
    "clear_torch_gpu_cache": ("openvts_live.tts.gpu_runtime", "clear_torch_gpu_cache"),
    "detect_torch_gpu_runtime": (
        "openvts_live.tts.gpu_runtime",
        "detect_torch_gpu_runtime",
    ),
    "format_gpu_backend_label": (
        "openvts_live.tts.gpu_runtime",
        "format_gpu_backend_label",
    ),
    "normalize_device_preference": (
        "openvts_live.tts.gpu_runtime",
        "normalize_device_preference",
    ),
    "resolve_inference_device": (
        "openvts_live.tts.gpu_runtime",
        "resolve_inference_device",
    ),
    "rocm_conv_inference_context": (
        "openvts_live.tts.gpu_runtime",
        "rocm_conv_inference_context",
    ),
    "suggest_amd_rocm_arch": ("openvts_live.tts.gpu_runtime", "suggest_amd_rocm_arch"),
    "ENGINE_NAME_INDEXTTS25": (
        "openvts_live.tts.indextts25_engine",
        "ENGINE_NAME_INDEXTTS25",
    ),
    "INDEXTTS25_EMOTION_DIMENSIONS": (
        "openvts_live.tts.indextts25_engine",
        "INDEXTTS25_EMOTION_DIMENSIONS",
    ),
    "Indextts25StreamChunk": (
        "openvts_live.tts.indextts25_engine",
        "Indextts25StreamChunk",
    ),
    "Indextts25TTSEngine": (
        "openvts_live.tts.indextts25_engine",
        "Indextts25TTSEngine",
    ),
    "map_live_emotion_to_indextts25": (
        "openvts_live.tts.indextts25_engine",
        "map_live_emotion_to_indextts25",
    ),
    "LipSyncAnalyzer": ("openvts_live.tts.lipsync", "LipSyncAnalyzer"),
    "LipSyncFrame": ("openvts_live.tts.lipsync", "LipSyncFrame"),
    "shift_pitch_formant_preserving": (
        "openvts_live.tts.pitch",
        "shift_pitch_formant_preserving",
    ),
    "time_stretch_preserving_pitch": (
        "openvts_live.tts.pitch",
        "time_stretch_preserving_pitch",
    ),
    "transform_speed_and_pitch": ("openvts_live.tts.pitch", "transform_speed_and_pitch"),
    "AudioOutputDevice": ("openvts_live.tts.playback", "AudioOutputDevice"),
    "AudioPlayer": ("openvts_live.tts.playback", "AudioPlayer"),
    "list_output_devices": ("openvts_live.tts.playback", "list_output_devices"),
    "DEFAULT_POSTPROCESS_OPTIONS": (
        "openvts_live.tts.postprocess",
        "DEFAULT_POSTPROCESS_OPTIONS",
    ),
    "STAGE_ORDER": ("openvts_live.tts.postprocess", "STAGE_ORDER"),
    "normalize_postprocess_options": (
        "openvts_live.tts.postprocess",
        "normalize_postprocess_options",
    ),
    "postprocess_audio": ("openvts_live.tts.postprocess", "postprocess_audio"),
    "RichTextSegment": ("openvts_live.tts.rich_text", "RichTextSegment"),
    "RichTextStyle": ("openvts_live.tts.rich_text", "RichTextStyle"),
    "StitchedRichAudio": ("openvts_live.tts.rich_text", "StitchedRichAudio"),
    "TimedStageCue": ("openvts_live.tts.rich_text", "TimedStageCue"),
    "apply_extended_speech_style": (
        "openvts_live.tts.rich_text",
        "apply_extended_speech_style",
    ),
    "apply_soft_limiter": ("openvts_live.tts.rich_text", "apply_soft_limiter"),
    "has_rich_text_markup": ("openvts_live.tts.rich_text", "has_rich_text_markup"),
    "normalize_spoken_text": ("openvts_live.tts.rich_text", "normalize_spoken_text"),
    "parse_rich_text": ("openvts_live.tts.rich_text", "parse_rich_text"),
    "strip_rich_text": ("openvts_live.tts.rich_text", "strip_rich_text"),
    "synthesize_rich_text_async": (
        "openvts_live.tts.rich_text",
        "synthesize_rich_text_async",
    ),
    "TTSService": ("openvts_live.tts.service", "TTSService"),
    "TTSSynthesizer": ("openvts_live.tts.service", "TTSSynthesizer"),
    "SPEECH_STYLE_IDS": ("openvts_live.tts.speech_style", "SPEECH_STYLE_IDS"),
    "SPEECH_STYLES": ("openvts_live.tts.speech_style", "SPEECH_STYLES"),
    "SpeechStyle": ("openvts_live.tts.speech_style", "SpeechStyle"),
    "SpeechStyleInfo": ("openvts_live.tts.speech_style", "SpeechStyleInfo"),
    "apply_speech_style": ("openvts_live.tts.speech_style", "apply_speech_style"),
    "normalize_speech_style": (
        "openvts_live.tts.speech_style",
        "normalize_speech_style",
    ),
    "SubtitleBroadcaster": ("openvts_live.tts.subtitles", "SubtitleBroadcaster"),
    "render_obs_subtitle_html": (
        "openvts_live.tts.subtitles",
        "render_obs_subtitle_html",
    ),
    "FrozenVoiceRef": ("openvts_live.tts.voice_features", "FrozenVoiceRef"),
    "ENGINE_NAME_OPENVOICE_MELO": (
        "openvts_live.tts.voicemixer_engine",
        "ENGINE_NAME_OPENVOICE_MELO",
    ),
    "OpenVoiceMixerTTSEngine": (
        "openvts_live.tts.voicemixer_engine",
        "OpenVoiceMixerTTSEngine",
    ),
    "clear_melo_bert_device_caches": (
        "openvts_live.tts.voicemixer_engine",
        "clear_melo_bert_device_caches",
    ),
    "split_text_for_voicemixer": (
        "openvts_live.tts.voicemixer_engine",
        "split_text_for_voicemixer",
    ),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


if TYPE_CHECKING:  # noqa: F401
    from openvts_live.tts.capabilities import TTS_CAPABILITIES as TTS_CAPABILITIES
    from openvts_live.tts.capabilities import TTS_TIER_ORDER as TTS_TIER_ORDER
    from openvts_live.tts.capabilities import TTSCapabilities as TTSCapabilities
    from openvts_live.tts.capabilities import TTSTier as TTSTier
    from openvts_live.tts.capabilities import (
        build_tts_speak_tool_description as build_tts_speak_tool_description,
    )
    from openvts_live.tts.capabilities import (
        format_tts_prompt_guidance as format_tts_prompt_guidance,
    )
    from openvts_live.tts.capabilities import get_tts_capabilities as get_tts_capabilities
    from openvts_live.tts.capabilities import normalize_tts_tier as normalize_tts_tier
    from openvts_live.tts.cosyvoice_engine import ENGINE_NAME_COSYVOICE2 as ENGINE_NAME_COSYVOICE2
    from openvts_live.tts.cosyvoice_engine import CosyVoiceTTSEngine as CosyVoiceTTSEngine
    from openvts_live.tts.cosyvoice_prosody import (
        build_cosyvoice_instruction as build_cosyvoice_instruction,
    )
    from openvts_live.tts.cosyvoice_prosody import (
        normalize_cosyvoice_emotion as normalize_cosyvoice_emotion,
    )
    from openvts_live.tts.engine import ENGINE_NAME_FALLBACK as ENGINE_NAME_FALLBACK
    from openvts_live.tts.engine import SynthesizedAudio as SynthesizedAudio
    from openvts_live.tts.engine import SyntheticFallbackTTSEngine as SyntheticFallbackTTSEngine
    from openvts_live.tts.factory import create_tts_engine as create_tts_engine
    from openvts_live.tts.gpt_sovits_engine import (
        ENGINE_NAME_GPT_SOVITS_V2PROPLUS as ENGINE_NAME_GPT_SOVITS_V2PROPLUS,
    )
    from openvts_live.tts.gpt_sovits_engine import GptSovitsStreamChunk as GptSovitsStreamChunk
    from openvts_live.tts.gpt_sovits_engine import (
        GptSovitsV2ProPlusEngine as GptSovitsV2ProPlusEngine,
    )
    from openvts_live.tts.gpu_runtime import GPUBackend as GPUBackend
    from openvts_live.tts.gpu_runtime import GPUDeviceEntry as GPUDeviceEntry
    from openvts_live.tts.gpu_runtime import GPUVendor as GPUVendor
    from openvts_live.tts.gpu_runtime import ResolvedDevice as ResolvedDevice
    from openvts_live.tts.gpu_runtime import TorchGPURuntime as TorchGPURuntime
    from openvts_live.tts.gpu_runtime import clear_torch_gpu_cache as clear_torch_gpu_cache
    from openvts_live.tts.gpu_runtime import detect_torch_gpu_runtime as detect_torch_gpu_runtime
    from openvts_live.tts.gpu_runtime import format_gpu_backend_label as format_gpu_backend_label
    from openvts_live.tts.gpu_runtime import (
        normalize_device_preference as normalize_device_preference,
    )
    from openvts_live.tts.gpu_runtime import resolve_inference_device as resolve_inference_device
    from openvts_live.tts.gpu_runtime import (
        rocm_conv_inference_context as rocm_conv_inference_context,
    )
    from openvts_live.tts.gpu_runtime import suggest_amd_rocm_arch as suggest_amd_rocm_arch
    from openvts_live.tts.indextts25_engine import ENGINE_NAME_INDEXTTS25 as ENGINE_NAME_INDEXTTS25
    from openvts_live.tts.indextts25_engine import (
        INDEXTTS25_EMOTION_DIMENSIONS as INDEXTTS25_EMOTION_DIMENSIONS,
    )
    from openvts_live.tts.indextts25_engine import Indextts25StreamChunk as Indextts25StreamChunk
    from openvts_live.tts.indextts25_engine import Indextts25TTSEngine as Indextts25TTSEngine
    from openvts_live.tts.indextts25_engine import (
        map_live_emotion_to_indextts25 as map_live_emotion_to_indextts25,
    )
    from openvts_live.tts.lipsync import LipSyncAnalyzer as LipSyncAnalyzer
    from openvts_live.tts.lipsync import LipSyncFrame as LipSyncFrame
    from openvts_live.tts.pitch import (
        shift_pitch_formant_preserving as shift_pitch_formant_preserving,
    )
    from openvts_live.tts.pitch import (
        time_stretch_preserving_pitch as time_stretch_preserving_pitch,
    )
    from openvts_live.tts.pitch import transform_speed_and_pitch as transform_speed_and_pitch
    from openvts_live.tts.playback import AudioOutputDevice as AudioOutputDevice
    from openvts_live.tts.playback import AudioPlayer as AudioPlayer
    from openvts_live.tts.playback import list_output_devices as list_output_devices
    from openvts_live.tts.postprocess import (
        DEFAULT_POSTPROCESS_OPTIONS as DEFAULT_POSTPROCESS_OPTIONS,
    )
    from openvts_live.tts.postprocess import STAGE_ORDER as STAGE_ORDER
    from openvts_live.tts.postprocess import (
        normalize_postprocess_options as normalize_postprocess_options,
    )
    from openvts_live.tts.postprocess import postprocess_audio as postprocess_audio
    from openvts_live.tts.rich_text import RichTextSegment as RichTextSegment
    from openvts_live.tts.rich_text import RichTextStyle as RichTextStyle
    from openvts_live.tts.rich_text import StitchedRichAudio as StitchedRichAudio
    from openvts_live.tts.rich_text import TimedStageCue as TimedStageCue
    from openvts_live.tts.rich_text import (
        apply_extended_speech_style as apply_extended_speech_style,
    )
    from openvts_live.tts.rich_text import apply_soft_limiter as apply_soft_limiter
    from openvts_live.tts.rich_text import has_rich_text_markup as has_rich_text_markup
    from openvts_live.tts.rich_text import normalize_spoken_text as normalize_spoken_text
    from openvts_live.tts.rich_text import parse_rich_text as parse_rich_text
    from openvts_live.tts.rich_text import strip_rich_text as strip_rich_text
    from openvts_live.tts.rich_text import synthesize_rich_text_async as synthesize_rich_text_async
    from openvts_live.tts.service import TTSService as TTSService
    from openvts_live.tts.service import TTSSynthesizer as TTSSynthesizer
    from openvts_live.tts.speech_style import SPEECH_STYLE_IDS as SPEECH_STYLE_IDS
    from openvts_live.tts.speech_style import SPEECH_STYLES as SPEECH_STYLES
    from openvts_live.tts.speech_style import SpeechStyle as SpeechStyle
    from openvts_live.tts.speech_style import SpeechStyleInfo as SpeechStyleInfo
    from openvts_live.tts.speech_style import apply_speech_style as apply_speech_style
    from openvts_live.tts.speech_style import normalize_speech_style as normalize_speech_style
    from openvts_live.tts.subtitles import SubtitleBroadcaster as SubtitleBroadcaster
    from openvts_live.tts.subtitles import render_obs_subtitle_html as render_obs_subtitle_html
    from openvts_live.tts.voice_features import FrozenVoiceRef as FrozenVoiceRef
    from openvts_live.tts.voicemixer_engine import (
        ENGINE_NAME_OPENVOICE_MELO as ENGINE_NAME_OPENVOICE_MELO,
    )
    from openvts_live.tts.voicemixer_engine import (
        OpenVoiceMixerTTSEngine as OpenVoiceMixerTTSEngine,
    )
    from openvts_live.tts.voicemixer_engine import (
        clear_melo_bert_device_caches as clear_melo_bert_device_caches,
    )
    from openvts_live.tts.voicemixer_engine import (
        split_text_for_voicemixer as split_text_for_voicemixer,
    )
