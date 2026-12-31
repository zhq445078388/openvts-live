"""Application, LLM provider presets (2026), VTS, and MCP configuration models."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openvts_live.models.vts import VTSTrackingProfile

TTSTier = Literal["low", "medium", "high", "xhigh"]
_DEFAULT_POSTPROCESS_MAP: dict[str, bool] = {
    "trim_silence": True,
    "dc_offset": True,
    "fade": True,
    "normalize": True,
    "limiter": True,
}


class LLMProtocol(StrEnum):
    """Supported LLM wire protocols."""

    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC_MESSAGES = "anthropic_messages"
    GEMINI_NATIVE = "gemini_native"


class ThinkingEffort(StrEnum):
    """Reasoning/thinking effort setting per task slot."""

    AUTO = "auto"
    OFF = "off"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class LLMProviderPreset(BaseModel):
    """Preset metadata for an LLM provider and its recommended 2026 models."""

    id: str
    display_name: str
    base_url: str
    protocol: LLMProtocol
    models: list[str] = Field(default_factory=list)
    api_key_required: bool = True
    api_key_url: str = ""
    notes: str = ""


LATEST_2026_PROVIDER_PRESETS: dict[str, LLMProviderPreset] = {
    "deepseek": LLMProviderPreset(
        id="deepseek",
        display_name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_url="https://platform.deepseek.com/api_keys",
        models=["deepseek-flash", "deepseek-v4-pro"],
    ),
    "dashscope": LLMProviderPreset(
        id="dashscope",
        display_name="阿里通义千问",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_url="https://bailian.console.aliyun.com/?apiKey=1",
        models=["qwen3.8-flash", "qwen3.7-plus", "qwen4-max"],
    ),
    "openai": LLMProviderPreset(
        id="openai",
        display_name="OpenAI",
        base_url="https://api.openai.com/v1",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_url="https://platform.openai.com/api-keys",
        models=["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
    ),
    "anthropic": LLMProviderPreset(
        id="anthropic",
        display_name="Anthropic (Claude)",
        base_url="https://api.anthropic.com",
        protocol=LLMProtocol.ANTHROPIC_MESSAGES,
        api_key_url="https://console.anthropic.com/settings/keys",
        models=[
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-fable-5-2",
        ],
    ),
    "gemini": LLMProviderPreset(
        id="gemini",
        display_name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_url="https://aistudio.google.com/apikey",
        models=[
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-4-neon",
            "gemini-4-carbon",
        ],
    ),
    "siliconflow": LLMProviderPreset(
        id="siliconflow",
        display_name="硅基流动（SiliconFlow）",
        base_url="https://api.siliconflow.cn/v1",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_url="https://cloud.siliconflow.cn/account/ak",
        models=[
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "Qwen/Qwen3.8-Flash",
            "Qwen/Qwen3.7-Plus",
        ],
    ),
    "ollama": LLMProviderPreset(
        id="ollama",
        display_name="本机模型（Ollama）",
        base_url="http://127.0.0.1:11434/v1",
        protocol=LLMProtocol.OPENAI_CHAT,
        api_key_required=False,
        models=["qwen3.8:8b", "deepseek-r1:8b"],
    ),
    "custom": LLMProviderPreset(
        id="custom",
        display_name="其他服务（自定义）",
        base_url="",
        protocol=LLMProtocol.OPENAI_CHAT,
        models=[],
    ),
}


class LLMTaskSlotConfig(BaseModel):
    """Per-task model & reasoning-effort configuration."""

    model: str = ""
    thinking_effort: ThinkingEffort = ThinkingEffort.AUTO


class LLMConfig(BaseModel):
    """LLM endpoint and task-slot routing configuration."""

    provider_id: str = "deepseek"
    protocol: LLMProtocol = LLMProtocol.OPENAI_CHAT
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    chat: LLMTaskSlotConfig = Field(
        default_factory=lambda: LLMTaskSlotConfig(
            model="deepseek-flash",
            thinking_effort=ThinkingEffort.LOW,
        )
    )
    role_and_ingest: LLMTaskSlotConfig = Field(
        default_factory=lambda: LLMTaskSlotConfig(
            model="deepseek-flash",
            thinking_effort=ThinkingEffort.MEDIUM,
        )
    )
    consolidation: LLMTaskSlotConfig = Field(
        default_factory=lambda: LLMTaskSlotConfig(
            model="deepseek-flash",
            thinking_effort=ThinkingEffort.MEDIUM,
        )
    )
    reuse_chat_model: bool = True
    # Stream live chat replies and speak them sentence by sentence (lower first-audio latency).
    # ``False`` restores the legacy "wait for the whole turn, then speak once" behaviour.
    stream_replies: bool = True


class VTSConfig(BaseModel):
    """VTube Studio WebSocket API connection configuration."""

    host: str = "127.0.0.1"
    port: int = Field(default=8001, ge=1, le=65535)
    plugin_name: str = "OpenVTS-Live"
    plugin_developer: str = "OpenVTS-Live"
    token_path: str = "data/vts.token"
    timeout_seconds: float = Field(default=5.0, gt=0.0)
    auto_reconnect: bool = True
    tracking_profile: VTSTrackingProfile = "ios"
    vbridger_auto_create_missing: bool = True


class MCPConfig(BaseModel):
    """Model Context Protocol server configuration."""

    enabled: bool = True
    transport: Literal["stdio", "sse", "streamable-http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    server_name: str = "openvts-live"


class AudioConfig(BaseModel):
    """Audio devices, 3-tier TTS engine config, STT model dir, echo gate, and OBS subtitles."""

    model_config = ConfigDict(extra="ignore")

    output_device: str = ""
    input_device: str = ""
    tts_tier: TTSTier = "low"
    tts_device: str = "auto"
    tts_cosyvoice_fp16: bool | None = None
    tts_cosyvoice3_backend: Literal["vulkan", "cpu", "cuda"] = "vulkan"
    tts_cosyvoice3_chunk_tokens: int = Field(default=20, ge=0, le=200)
    tts_cosyvoice3_offline_dir: str = ""
    tts_cosyvoice3_model_url: str = ""
    tts_cosyvoice3_model_sha256: str = ""
    tts_cosyvoice3_runtime_url: str = ""
    tts_cosyvoice3_runtime_sha256: str = ""
    tts_cosyvoice3_ggml_url: str = ""
    tts_cosyvoice3_ggml_sha256: str = ""
    tts_cosyvoice3_allow_http: bool = False
    tts_moss_nano_model_dir: str = ""
    tts_moss_nano_base_url: str = ""
    tts_moss_nano_offline_dir: str = ""
    tts_moss_nano_allow_http: bool = False
    tts_moss_nano_threads: int = Field(default=4, ge=1, le=32)
    tts_moss_nano_loudness_align: bool = True
    tts_moss_nano_silence_guard: bool = True
    tts_gpt_sovits_model_dir: str = ""
    tts_gpt_sovits_offline_dir: str = ""
    tts_gpt_sovits_code_dir: str = ""
    tts_gpt_sovits_python_exe: str = ""
    tts_gpt_sovits_pydeps_dir: str = ""
    tts_gpt_sovits_threads: int = Field(default=0, ge=0, le=64)
    tts_gpt_sovits_gpu_backend: Literal["auto", "cuda", "rocm", "directml", "cpu"] = "auto"
    tts_gpt_sovits_chunk_length: int = Field(default=16, ge=4, le=64)
    tts_gpt_sovits_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    tts_language: Literal["ZH", "EN", "JP"] = "ZH"
    tts_runtime_dir: str = "./data/tts_runtime"
    tts_indextts25_backend: Literal["cpu", "vulkan"] = "cpu"
    tts_indextts25_threads: int = Field(default=4, ge=1, le=32)
    tts_indextts25_offline_dir: str = ""
    tts_indextts25_model_url: str = ""
    tts_indextts25_model_sha256: str = ""
    tts_indextts25_runtime_url: str = ""
    tts_indextts25_runtime_sha256: str = ""
    tts_indextts25_vulkan_runtime_url: str = ""
    tts_indextts25_vulkan_runtime_sha256: str = ""
    tts_indextts25_allow_http: bool = False
    tts_indextts25_seed: int | None = None
    tts_postprocess: dict[str, bool] = Field(
        default_factory=lambda: dict(_DEFAULT_POSTPROCESS_MAP)
    )
    tts_speed_multiplier: float = Field(default=1.0, ge=0.5, le=2.0)
    speech_style: str = ""
    stt_models_dir: str = "./data/models/stt"
    echo_cooldown_ms: int = Field(default=350, ge=0, le=5000)
    barge_in_enabled: bool = False
    # Speak a short acknowledgement filler ("嗯？") when no reply audio has started this many
    # milliseconds after a microphone utterance. ``0`` disables the filler.
    ack_filler_delay_ms: int = Field(default=700, ge=0, le=10000)
    subtitle_host: str = "127.0.0.1"
    subtitle_port: int = Field(default=8765, ge=1, le=65535)
    subtitle_enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_tts_fields(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        migrated = dict(data)
        legacy_engine = migrated.pop("tts_engine", None)
        if legacy_engine is not None and "tts_tier" not in migrated:
            migrated["tts_tier"] = "low"
        # Silently drop retired Kokoro/ZipVoice/legacy xhigh keys so existing config.yaml loads cleanly.
        for obsolete in (
            "tts_models_dir",
            "zipvoice_models_dir",
            "voice_templates_dir",
            "zipvoice_num_steps",
            "tts_silence_scale",
        ):
            migrated.pop(obsolete, None)
        for key in [k for k in migrated if isinstance(k, str) and k.startswith("tts_qwen_")]:
            migrated.pop(key, None)
        return migrated

    @field_validator("tts_tier", mode="before")
    @classmethod
    def _validate_tts_tier(cls, value: object) -> TTSTier:
        raw = str(value if value is not None else "low").strip().lower()
        return raw if raw in ("low", "medium", "high", "xhigh") else "low"  # type: ignore[return-value]

    @field_validator("tts_gpt_sovits_gpu_backend", mode="before")
    @classmethod
    def _validate_tts_gpt_sovits_gpu_backend(
        cls, value: object
    ) -> Literal["auto", "cuda", "rocm", "directml", "cpu"]:
        raw = str(value if value is not None else "auto").strip().lower()
        if raw in ("auto", "cuda", "rocm", "directml", "cpu"):
            return raw  # type: ignore[return-value]
        return "auto"

    @field_validator("tts_indextts25_backend", mode="before")
    @classmethod
    def _validate_tts_indextts25_backend(cls, value: object) -> Literal["cpu", "vulkan"]:
        raw = str(value if value is not None else "cpu").strip().lower()
        return raw if raw in ("cpu", "vulkan") else "cpu"  # type: ignore[return-value]

    @field_validator("tts_indextts25_seed", mode="before")
    @classmethod
    def _validate_tts_indextts25_seed(cls, value: object) -> int | None:
        if value is None or str(value).strip() == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @field_validator("tts_device", mode="before")
    @classmethod
    def _validate_tts_device(cls, value: object) -> str:
        from openvts_live.tts.gpu_runtime import normalize_device_preference

        try:
            return normalize_device_preference(str(value) if value is not None else "auto")
        except ValueError:
            return "auto"

    @field_validator("tts_language", mode="before")
    @classmethod
    def _validate_tts_language(cls, value: object) -> str:
        code = str(value or "ZH").strip().upper()
        if code in ("ZH", "EN"):
            return code
        if code in ("JP", "JA", "JA-JP", "JA_JP"):
            return "JP"
        return "ZH"

    @field_validator("tts_postprocess", mode="before")
    @classmethod
    def _validate_tts_postprocess(cls, value: object) -> dict[str, bool]:
        if isinstance(value, dict):
            unknown = sorted(set(value.keys()) - set(_DEFAULT_POSTPROCESS_MAP.keys()))
            if unknown:
                raise ValueError(f"Unknown postprocess option(s): {', '.join(unknown)}")
            return {k: bool(value.get(k, True)) for k in _DEFAULT_POSTPROCESS_MAP}
        return dict(_DEFAULT_POSTPROCESS_MAP)


DanmakuPosition = Literal[
    "top_left",
    "top_center",
    "top_right",
    "mid_left",
    "off",
    "mid_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
]


class DanmakuConfig(BaseModel):
    """Bilibili / Douyin danmaku ingestion and scheduler anti-spam settings."""

    enabled: bool = False
    bilibili_enabled: bool = False
    bilibili_mode: Literal["open_live", "web"] = "web"
    bilibili_room_id: int = Field(default=0, ge=0)
    bilibili_ws_url: str = ""
    bilibili_app_id: int = Field(default=0, ge=0)
    bilibili_access_key_id: str = ""
    bilibili_access_key_secret: str = ""
    bilibili_auth_code: str = ""
    bilibili_cookie: str = ""
    douyin_enabled: bool = False
    douyin_mode: Literal["relay_ws", "cdp_bridge"] = "relay_ws"
    douyin_ws_url: str = "ws://127.0.0.1:9527"
    douyin_cdp_http_url: str = "http://127.0.0.1:9222"
    douyin_target_url_substring: str = "live.douyin.com"
    danmaku_window_seconds: float = Field(default=2.0, gt=0.0)
    max_danmaku_batch_size: int = Field(default=12, ge=1, le=50)
    max_prompt_chars: int = Field(default=600, ge=100, le=4000)
    idle_heartbeat_seconds: float = Field(default=45.0, ge=0.0)
    per_user_cooldown_seconds: float = Field(default=1.5, ge=0.0)
    blocked_words: list[str] = Field(default_factory=list)
    danmaku_position: DanmakuPosition = "top_right"


class AppConfig(BaseModel):
    """Top-level OpenVTS-Live configuration persisted as YAML."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    vts: VTSConfig = Field(default_factory=VTSConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    danmaku: DanmakuConfig = Field(default_factory=DanmakuConfig)
    data_dir: str = "data"
    log_level: str = "INFO"
    active_preset_id: str | None = None

    @classmethod
    def load_yaml(cls, path: str | Path) -> AppConfig:
        """Load and validate ``AppConfig`` from a YAML file."""
        file_path = Path(path)
        raw = file_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(
                f"Expected mapping at root of YAML config {file_path}, got {type(data).__name__}"
            )
        return cls.model_validate(data)

    def save_yaml(self, path: str | Path) -> Path:
        """Serialize ``AppConfig`` to a YAML file, creating parent directories."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        file_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return file_path


def load_app_config(path: str | Path) -> AppConfig:
    """Convenience wrapper around ``AppConfig.load_yaml``."""
    return AppConfig.load_yaml(path)


def save_app_config(config: AppConfig, path: str | Path) -> Path:
    """Convenience wrapper around ``AppConfig.save_yaml``."""
    return config.save_yaml(path)


def rebase_default_config_paths(config: AppConfig, data_dir: str | Path) -> AppConfig:
    """Re-home untouched default ``./data`` paths onto a custom data directory.

    Only exact default placeholders are rewritten; explicit user paths are kept
    verbatim. This prevents models/token paths from leaking out of a custom
    ``data_dir`` workspace into the repository-level ``./data`` folder.
    """
    target = Path(data_dir)
    try:
        target_root = target.resolve()
        default_root = (Path.cwd() / "data").resolve()
    except OSError:
        return config
    if target_root == default_root:
        return config

    def _normalized(raw: str) -> str:
        return raw.strip().replace("\\", "/").removeprefix("./").rstrip("/")

    updated = config.model_copy(deep=True)
    changed = False
    if _normalized(updated.audio.tts_runtime_dir) == "data/tts_runtime":
        updated.audio.tts_runtime_dir = str(target / "tts_runtime")
        changed = True
    if _normalized(updated.audio.stt_models_dir) == "data/models/stt":
        updated.audio.stt_models_dir = str(target / "models" / "stt")
        changed = True
    if _normalized(updated.vts.token_path) == "data/vts.token":
        updated.vts.token_path = str(target / "vts.token")
        changed = True
    if _normalized(updated.data_dir) == "data":
        updated.data_dir = str(target)
        changed = True
    return updated if changed else config


def collect_available_llm_models(
    config: AppConfig,
    *,
    current_override: str | None = None,
) -> list[str]:
    """Return deduplicated selectable model names from global config & active provider preset."""
    models: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        text = (raw or "").strip()
        if text and text not in seen:
            seen.add(text)
            models.append(text)

    preset = LATEST_2026_PROVIDER_PRESETS.get(config.llm.provider_id)
    if preset is not None:
        for item in preset.models:
            _add(item)
    _add(config.llm.chat.model)
    _add(config.llm.role_and_ingest.model)
    _add(config.llm.consolidation.model)
    _add(current_override)
    return models


__all__ = [
    "AppConfig",
    "AudioConfig",
    "DanmakuConfig",
    "DanmakuPosition",
    "LATEST_2026_PROVIDER_PRESETS",
    "LLMConfig",
    "LLMProtocol",
    "LLMProviderPreset",
    "LLMTaskSlotConfig",
    "MCPConfig",
    "ThinkingEffort",
    "VTSConfig",
    "load_app_config",
    "rebase_default_config_paths",
    "save_app_config",
]
