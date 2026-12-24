"""Repository-backed admin providers for the OpenVTS-Live MCP server.

Pure stdlib + Pydantic v2 + PySide6-free so headless MCP clients can manage
LLM configuration, presets, personas, voices, vaults, and lore documents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from openvts_live.llm.sniffer import normalize_endpoint_url, redact_secret, sniff_and_ping_llm
from openvts_live.memory.categories import normalize_memory_category
from openvts_live.memory.rag import LoreRAGStore
from openvts_live.models.assets import (
    CharacterPreset,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
    normalize_vault_key,
)
from openvts_live.models.config import (
    LATEST_2026_PROVIDER_PRESETS,
    LLMConfig,
    LLMProtocol,
    ThinkingEffort,
)
from openvts_live.models.mbti import compute_mbti_code
from openvts_live.models.persona_patch import (
    MAX_PROMPT_CHARS,
    clean_tag_list,
    normalize_mbti_draft,
)
from openvts_live.storage.repository import AssetRepository, BuiltinAssetError
from openvts_live.storage.voicemixer_catalog import (
    VOICEMIXER_PRESETS,
    filter_voicemixer_presets,
    get_voicemixer_preset,
)

_VOICE_GENDER_ALIASES = {
    "female": VoiceGender.FEMALE,
    "女": VoiceGender.FEMALE,
    "女声": VoiceGender.FEMALE,
    "male": VoiceGender.MALE,
    "男": VoiceGender.MALE,
    "男声": VoiceGender.MALE,
    "mixed": VoiceGender.MIXED,
    "mix": VoiceGender.MIXED,
    "混合": VoiceGender.MIXED,
    "neutral": VoiceGender.MIXED,
    "中性": VoiceGender.MIXED,
}


def _require_text(value: Any, field_name: str, *, max_chars: int | None = None) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if max_chars is not None:
        cleaned = cleaned[:max_chars]
    return cleaned


def _optional_text(value: Any, field_name: str, *, max_chars: int | None = None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if max_chars is not None:
        cleaned = cleaned[:max_chars]
    return cleaned


def _redacted_text(value: str, api_key: str = "") -> str:
    return redact_secret(value, api_key)


def _llm_snapshot(config: LLMConfig) -> dict[str, Any]:
    api_key = config.api_key or ""
    return {
        "provider_id": config.provider_id,
        "protocol": config.protocol.value,
        "base_url": _redacted_text(config.base_url, api_key),
        "api_key_configured": bool(api_key.strip()),
        "chat_model": config.chat.model,
        "chat_thinking_effort": config.chat.thinking_effort.value,
        "role_model": config.role_and_ingest.model,
        "role_thinking_effort": config.role_and_ingest.thinking_effort.value,
        "consolidation_model": config.consolidation.model,
        "consolidation_thinking_effort": config.consolidation.thinking_effort.value,
        "supported_providers": list(LATEST_2026_PROVIDER_PRESETS.keys()),
        "supported_protocols": [item.value for item in LLMProtocol],
    }


def _coerce_provider(value: str) -> str:
    provider = _require_text(value, "provider_id")
    if provider not in LATEST_2026_PROVIDER_PRESETS:
        allowed = ", ".join(LATEST_2026_PROVIDER_PRESETS.keys())
        raise ValueError(f"Unknown provider_id {provider!r}; allowed: {allowed}")
    return provider


def _coerce_protocol(value: str | LLMProtocol) -> LLMProtocol:
    if isinstance(value, LLMProtocol):
        return value
    try:
        return LLMProtocol(str(value).strip())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in LLMProtocol)
        raise ValueError(f"Unknown protocol {value!r}; allowed: {allowed}") from exc


def _coerce_effort(value: str | ThinkingEffort) -> ThinkingEffort:
    if isinstance(value, ThinkingEffort):
        return value
    try:
        return ThinkingEffort(str(value).strip())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ThinkingEffort)
        raise ValueError(f"Unknown thinking effort {value!r}; allowed: {allowed}") from exc


def _coerce_gender(value: str | None, *, default: str = "neutral") -> VoiceGender:
    raw = (value if value is not None else default).strip().lower()
    resolved = _VOICE_GENDER_ALIASES.get(raw)
    if resolved is None:
        allowed = "female, male, mixed, neutral"
        raise ValueError(f"Unknown voice gender {value!r}; allowed: {allowed}")
    return resolved


def _persona_payload(persona: RolePersona, *, include_full: bool = True) -> dict[str, Any]:
    mbti = persona.mbti
    payload: dict[str, Any] = {
        "id": persona.id,
        "name": persona.name,
        "is_builtin": persona.is_builtin,
        "traits": list(persona.traits),
        "filter_profanity_and_nsfw": persona.filter_profanity_and_nsfw,
        "mbti_code": compute_mbti_code(mbti.model_dump(mode="json")) if mbti is not None else None,
    }
    if include_full:
        payload.update(
            {
                "system_prompt": persona.system_prompt,
                "vts_habits": list(persona.vts_habits),
                "boundaries": list(persona.boundaries),
                "mbti": mbti.model_dump(mode="json") if mbti is not None else None,
                "catchphrases": list(persona.catchphrases),
                "example_dialogues": [
                    item.model_dump(mode="json") for item in persona.example_dialogues
                ],
                "scene_styles": dict(persona.scene_styles),
                "max_sentence_chars": persona.max_sentence_chars,
                "topic_pool": list(persona.topic_pool),
                "ack_fillers": list(persona.ack_fillers),
                "error_fallback_lines": list(persona.error_fallback_lines),
            }
        )
    return payload


def _voice_payload(pack: VoicePack) -> dict[str, Any]:
    return {
        "id": pack.id,
        "name": pack.name,
        "is_builtin": pack.is_builtin,
        "gender": pack.gender.value,
        "description": pack.description,
        "tracks": [track.model_dump(mode="json") for track in pack.tracks],
    }


def _preset_payload(
    preset: CharacterPreset,
    *,
    repo: AssetRepository | None = None,
    active_preset_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": preset.id,
        "name": preset.name,
        "is_builtin": preset.is_builtin,
        "is_active": active_preset_id == preset.id,
        "persona_id": preset.persona_id,
        "voice_pack_id": preset.voice_pack_id,
        "long_term_vault_id": preset.long_term_vault_id,
        "pitch_semitones": preset.pitch_shift,
        "speed": preset.speed,
        "notes": preset.notes,
        "short_term_max_kb": preset.short_term_max_kb,
        "consolidation_model_override": preset.consolidation_model_override,
    }
    if repo is not None:
        persona = repo.get_persona(preset.persona_id)
        voice = repo.get_voice_pack(preset.voice_pack_id)
        vault = repo.get_long_term_vault(preset.long_term_vault_id)
        payload["persona_name"] = persona.name if persona is not None else None
        payload["voice_pack_name"] = voice.name if voice is not None else None
        payload["long_term_vault_name"] = vault.filename if vault is not None else None
    return payload


def _normalize_voice_tracks(
    raw_tracks: Any,
    *,
    check_local_files: bool = False,
) -> list[VoiceTrack]:
    if not isinstance(raw_tracks, list) or not raw_tracks:
        raise ValueError("tracks must be a non-empty list of track objects.")
    tracks: list[VoiceTrack] = []
    for raw_index, raw_track in enumerate(raw_tracks):
        if not isinstance(raw_track, Mapping):
            raise ValueError(f"tracks[{raw_index}] must be an object.")
        weight_raw = raw_track.get("weight", 1.0)
        if (
            isinstance(weight_raw, bool)
            or not isinstance(weight_raw, (int, float))
            or not 0.0 < float(weight_raw) <= 2.0
        ):
            raise ValueError(f"tracks[{raw_index}].weight must be > 0 and <= 2.0.")
        weight = float(weight_raw)

        source_raw = raw_track.get("source_type")
        voice_id_raw = raw_track.get("voice_id")
        file_paths_raw = raw_track.get("file_paths") or []
        if source_raw is None:
            source_type = (
                VoiceTrackSourceType.FILES
                if file_paths_raw and not voice_id_raw
                else VoiceTrackSourceType.BUILTIN
            )
        else:
            try:
                source_type = VoiceTrackSourceType(str(source_raw).strip().lower())
            except ValueError as exc:
                raise ValueError(
                    f"tracks[{raw_index}].source_type must be builtin, files, or empty."
                ) from exc

        if source_type == VoiceTrackSourceType.BUILTIN:
            voice_id = _require_text(voice_id_raw, f"tracks[{raw_index}].voice_id")
            if get_voicemixer_preset(voice_id) is None:
                raise ValueError(
                    f"tracks[{raw_index}].voice_id {voice_id!r} is not in the built-in "
                    "MeloTTS catalog. Use voice_list_builtin_catalog to pick built-in voices."
                )
            tracks.append(
                VoiceTrack(
                    index=raw_index,
                    source_type=VoiceTrackSourceType.BUILTIN,
                    voice_id=voice_id,
                    weight=weight,
                )
            )
            continue

        if source_type == VoiceTrackSourceType.FILES:
            if not isinstance(file_paths_raw, list) or not file_paths_raw:
                raise ValueError(
                    f"tracks[{raw_index}] with source_type='files' requires non-empty file_paths."
                )
            file_paths: list[str] = []
            for path_index, raw_path in enumerate(file_paths_raw):
                cleaned = _require_text(
                    raw_path,
                    f"tracks[{raw_index}].file_paths[{path_index}]",
                )
                if check_local_files and not Path(cleaned).is_file():
                    raise ValueError(
                        f"tracks[{raw_index}].file_paths[{path_index}] does not exist: {cleaned}"
                    )
                file_paths.append(cleaned)
            tracks.append(
                VoiceTrack(
                    index=raw_index,
                    source_type=VoiceTrackSourceType.FILES,
                    file_paths=file_paths,
                    weight=weight,
                )
            )
            continue

        raise ValueError(
            f"tracks[{raw_index}] must reference a built-in voice_id or use source_type='files'."
        )
    return tracks


def _catalog_gender_filter(value: str | None) -> str | None:
    if value is None:
        return None
    raw = value.strip().lower()
    if not raw or raw in {"all", "全部"}:
        return None
    if raw in {"female", "女", "女声"}:
        return "female"
    if raw in {"male", "男", "男声"}:
        return "male"
    if raw in {"en", "english", "英文"}:
        return "en"
    if raw in {"mixed", "neutral", "混合", "中性"}:
        return None
    raise ValueError("gender must be female, male, en, mixed/neutral, or omitted.")


def _catalog_language_filter(value: str | None) -> str | None:
    if value is None:
        return None
    raw = value.strip().lower()
    if not raw or raw in {"all", "全部"}:
        return None
    if raw in {"zh", "zh-cn", "zh_cn", "chinese", "中文"}:
        return "zh"
    if raw in {"en", "en-us", "en_us", "english", "英文"}:
        return "en"
    if raw in {"jp", "ja", "japanese", "日本語", "日语"}:
        return "jp"
    raise ValueError("language must be zh, en, jp, or omitted.")


def _catalog_entry_payload(entry: Any) -> dict[str, Any]:
    lang = str(entry.language).lower()
    return {
        "id": entry.id,
        "label": entry.name,
        "name": entry.name,
        "gender": entry.gender,
        "language": lang,
        "style": f"{entry.language} / {entry.speaker}",
        "tags": [entry.language, entry.speaker],
        "description": entry.description,
    }


def _normalize_preset_fields(
    *,
    pitch_semitones: float,
    speed: float,
) -> tuple[float, float]:
    if (
        isinstance(pitch_semitones, bool)
        or not isinstance(pitch_semitones, (int, float))
        or not -6.0 <= float(pitch_semitones) <= 6.0
    ):
        raise ValueError("pitch_semitones must be between -6.0 and 6.0.")
    if (
        isinstance(speed, bool)
        or not isinstance(speed, (int, float))
        or not 0.5 <= float(speed) <= 2.0
    ):
        raise ValueError("speed must be between 0.5 and 2.0.")
    return float(pitch_semitones), float(speed)


def _normalize_fact_payloads(raw_facts: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_facts, list) or not raw_facts:
        raise ValueError("facts must be a non-empty list of fact objects.")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(raw_facts):
        if not isinstance(item, Mapping):
            raise ValueError(f"facts[{index}] must be an object.")
        content = _require_text(item.get("content"), f"facts[{index}].content")
        category_raw = item.get("category", "fact")
        try:
            category = normalize_memory_category(str(category_raw))
        except ValueError as exc:
            raise ValueError(f"facts[{index}].category is invalid: {exc}") from exc
        importance_raw = item.get("importance", 3)
        if (
            isinstance(importance_raw, bool)
            or not isinstance(importance_raw, int)
            or not 1 <= importance_raw <= 5
        ):
            raise ValueError(f"facts[{index}].importance must be an integer between 1 and 5.")
        source_note_raw = item.get("source_note")
        if source_note_raw is not None and not isinstance(source_note_raw, str):
            raise ValueError(f"facts[{index}].source_note must be a string when provided.")
        normalized.append(
            {
                "content": content,
                "category": category,
                "importance": importance_raw,
                "source_note": (source_note_raw or "").strip(),
            }
        )
    return normalized


def _normalize_persona_mbti(raw_mbti: Any) -> dict[str, Any] | None:
    return normalize_mbti_draft(raw_mbti)


@runtime_checkable
class ConfigAdminBackend(Protocol):
    """Protocol for LLM configuration inspection, update, and connectivity testing."""

    def get_llm_config(self) -> dict[str, Any]:
        """Return a strictly secret-redacted LLM configuration snapshot."""
        ...

    def update_llm_config(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        chat_thinking_effort: str | ThinkingEffort | None = None,
        role_model: str | None = None,
        role_thinking_effort: str | ThinkingEffort | None = None,
        consolidation_model: str | None = None,
        consolidation_thinking_effort: str | ThinkingEffort | None = None,
    ) -> dict[str, Any]:
        """Validate, persist, and return a secret-redacted LLM snapshot."""
        ...

    async def test_llm(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        """Send a minimal ping using saved config plus optional non-persisted overrides."""
        ...


@runtime_checkable
class WorkspaceAssetBackend(Protocol):
    """Protocol for presets, personas, voices, vaults, and lore management."""

    def list_presets(self) -> dict[str, Any]:
        ...

    def get_preset(self, preset_id: str) -> dict[str, Any]:
        ...

    def create_preset(
        self,
        *,
        name: str,
        persona_id: str,
        voice_pack_id: str,
        long_term_vault_id: str | None = None,
        pitch_semitones: float = 0.0,
        speed: float = 1.0,
        notes: str = "",
        set_active: bool = False,
    ) -> dict[str, Any]:
        ...

    def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        persona_id: str | None = None,
        voice_pack_id: str | None = None,
        long_term_vault_id: str | None = None,
        pitch_semitones: float | None = None,
        speed: float | None = None,
        notes: str | None = None,
        set_active: bool | None = None,
    ) -> dict[str, Any]:
        ...

    def export_preset(self, preset_id: str, *, include_components: bool = True) -> dict[str, Any]:
        ...

    def list_personas(self) -> dict[str, Any]:
        ...

    def create_persona(
        self,
        *,
        name: str,
        traits: list[str] | None = None,
        habits: list[str] | None = None,
        boundaries: list[str] | None = None,
        system_prompt: str = "",
        mbti: dict[str, Any] | None = None,
        filter_profanity_and_nsfw: bool = True,
    ) -> dict[str, Any]:
        ...

    def list_builtin_voice_catalog(
        self,
        *,
        gender: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 7,
    ) -> dict[str, Any]:
        ...

    def list_voices(self) -> dict[str, Any]:
        ...

    def get_voice(self, voice_pack_id: str) -> dict[str, Any]:
        ...

    def create_voice(
        self,
        *,
        name: str,
        tracks: list[dict[str, Any]],
        description: str = "",
        gender: str = "neutral",
    ) -> dict[str, Any]:
        ...

    def update_voice(
        self,
        voice_pack_id: str,
        *,
        name: str | None = None,
        tracks: list[dict[str, Any]] | None = None,
        description: str | None = None,
        gender: str | None = None,
    ) -> dict[str, Any]:
        ...

    def delete_voice(self, voice_pack_id: str, *, force: bool = False) -> dict[str, Any]:
        ...

    def list_vaults(self) -> dict[str, Any]:
        ...

    def create_vault(self, *, name: str, description: str = "") -> dict[str, Any]:
        ...

    def list_vault_facts(
        self,
        vault_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        ...

    def add_vault_facts(self, vault_id: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
        ...

    def add_lore_document(
        self,
        *,
        vault_id: str,
        title: str,
        content: str,
        source_type: str = "agent_notes",
    ) -> dict[str, Any]:
        ...


class StubConfigAdminBackend:
    """In-memory ConfigAdminBackend for dry-runs and tests."""

    def __init__(self, llm_config: LLMConfig | None = None) -> None:
        self._config = (llm_config or LLMConfig()).model_copy(deep=True)

    def get_llm_config(self) -> dict[str, Any]:
        return _llm_snapshot(self._config)

    def update_llm_config(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        chat_thinking_effort: str | ThinkingEffort | None = None,
        role_model: str | None = None,
        role_thinking_effort: str | ThinkingEffort | None = None,
        consolidation_model: str | None = None,
        consolidation_thinking_effort: str | ThinkingEffort | None = None,
    ) -> dict[str, Any]:
        config = self._config.model_copy(deep=True)
        if provider_id is not None:
            config.provider_id = _coerce_provider(provider_id)
        if protocol is not None:
            config.protocol = _coerce_protocol(protocol)
        if base_url is not None:
            normalized, _ = normalize_endpoint_url(
                base_url,
                config.protocol,
                config.provider_id,
            )
            config.base_url = normalized
        if api_key is not None:
            config.api_key = api_key.strip()
        if chat_model is not None:
            config.chat.model = _require_text(chat_model, "chat_model")
        if chat_thinking_effort is not None:
            config.chat.thinking_effort = _coerce_effort(chat_thinking_effort)
        if role_model is not None:
            config.role_and_ingest.model = _require_text(role_model, "role_model")
        if role_thinking_effort is not None:
            config.role_and_ingest.thinking_effort = _coerce_effort(role_thinking_effort)
        if consolidation_model is not None:
            config.consolidation.model = _require_text(
                consolidation_model,
                "consolidation_model",
            )
        if consolidation_thinking_effort is not None:
            config.consolidation.thinking_effort = _coerce_effort(
                consolidation_thinking_effort
            )
        self._config = config
        return _llm_snapshot(self._config)

    async def test_llm(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        del timeout_seconds
        config = self._config.model_copy(deep=True)
        if provider_id is not None:
            config.provider_id = _coerce_provider(provider_id)
        if protocol is not None:
            config.protocol = _coerce_protocol(protocol)
        if base_url is not None:
            config.base_url = base_url
        if api_key is not None:
            config.api_key = api_key
        if chat_model is not None:
            config.chat.model = _require_text(chat_model, "chat_model")
        normalized, note = normalize_endpoint_url(
            config.base_url,
            config.protocol,
            config.provider_id,
        )
        safe_url = _redacted_text(normalized, config.api_key)
        return {
            "ok": bool(safe_url and config.chat.model),
            "normalized_url": safe_url,
            "latency_ms": 0.0,
            "message": (
                "Stub LLM connectivity check succeeded." if safe_url else "Base URL is empty."
            ),
            "adjustment_note": note,
        }


class RepositoryConfigAdminBackend:
    """Disk-backed ConfigAdminBackend persisting atomically via AssetRepository."""

    def __init__(
        self,
        repo: AssetRepository,
        *,
        ping_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._repo = repo
        self._ping_client = ping_client

    def get_llm_config(self) -> dict[str, Any]:
        return _llm_snapshot(self._repo.load_config().llm)

    def update_llm_config(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        chat_thinking_effort: str | ThinkingEffort | None = None,
        role_model: str | None = None,
        role_thinking_effort: str | ThinkingEffort | None = None,
        consolidation_model: str | None = None,
        consolidation_thinking_effort: str | ThinkingEffort | None = None,
    ) -> dict[str, Any]:
        app_config = self._repo.load_config()
        llm = app_config.llm.model_copy(deep=True)
        provider_changed = False
        if provider_id is not None:
            new_provider = _coerce_provider(provider_id)
            provider_changed = new_provider != llm.provider_id
            llm.provider_id = new_provider
        if protocol is not None:
            llm.protocol = _coerce_protocol(protocol)
        elif provider_changed:
            preset = LATEST_2026_PROVIDER_PRESETS.get(llm.provider_id)
            if preset is not None:
                llm.protocol = preset.protocol
        if base_url is not None:
            normalized, _ = normalize_endpoint_url(
                base_url,
                llm.protocol,
                llm.provider_id,
            )
            llm.base_url = normalized
        elif provider_changed:
            preset = LATEST_2026_PROVIDER_PRESETS.get(llm.provider_id)
            if preset is not None and preset.base_url:
                llm.base_url = preset.base_url
        if api_key is not None:
            llm.api_key = api_key.strip()
        if chat_model is not None:
            llm.chat.model = _require_text(chat_model, "chat_model")
        if chat_thinking_effort is not None:
            llm.chat.thinking_effort = _coerce_effort(chat_thinking_effort)
        if role_model is not None:
            llm.role_and_ingest.model = _require_text(role_model, "role_model")
        if role_thinking_effort is not None:
            llm.role_and_ingest.thinking_effort = _coerce_effort(role_thinking_effort)
        if consolidation_model is not None:
            llm.consolidation.model = _require_text(
                consolidation_model,
                "consolidation_model",
            )
        if consolidation_thinking_effort is not None:
            llm.consolidation.thinking_effort = _coerce_effort(
                consolidation_thinking_effort
            )
        app_config.llm = llm
        self._repo.save_config(app_config)
        return _llm_snapshot(llm)

    async def test_llm(
        self,
        *,
        provider_id: str | None = None,
        protocol: str | LLMProtocol | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        chat_model: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        llm = self._repo.load_config().llm.model_copy(deep=True)
        if provider_id is not None:
            llm.provider_id = _coerce_provider(provider_id)
        if protocol is not None:
            llm.protocol = _coerce_protocol(protocol)
        if base_url is not None:
            llm.base_url = base_url
        if api_key is not None:
            llm.api_key = api_key
        if chat_model is not None:
            llm.chat.model = _require_text(chat_model, "chat_model")
        if not 1.0 <= float(timeout_seconds) <= 120.0:
            raise ValueError("timeout_seconds must be between 1.0 and 120.0.")
        result = await sniff_and_ping_llm(
            base_url=llm.base_url,
            api_key=llm.api_key,
            protocol=llm.protocol,
            model=llm.chat.model,
            provider_id=llm.provider_id,
            timeout_seconds=float(timeout_seconds),
            client=self._ping_client,
        )
        secret = llm.api_key or ""
        return {
            "ok": bool(result.ok),
            "normalized_url": _redacted_text(result.normalized_url, secret),
            "latency_ms": result.latency_ms,
            "message": _redacted_text(result.message, secret),
            "adjustment_note": (
                _redacted_text(result.adjustment_note, secret)
                if result.adjustment_note
                else None
            ),
        }


class StubWorkspaceAssetBackend:
    """In-memory WorkspaceAssetBackend for tests and dry-runs."""

    def __init__(self) -> None:
        self._personas: dict[str, RolePersona] = {}
        self._voices: dict[str, VoicePack] = {
            pack.id: pack.model_copy(deep=True)
            for pack in [
                VoicePack(
                    id="builtin_female",
                    name="基础女声",
                    is_builtin=True,
                    gender=VoiceGender.FEMALE,
                    tracks=[
                        VoiceTrack(
                            index=0,
                            source_type=VoiceTrackSourceType.BUILTIN,
                            voice_id="melo_zh_ZH",
                            weight=1.0,
                        )
                    ],
                ),
                VoicePack(
                    id="builtin_male",
                    name="基础男声",
                    is_builtin=True,
                    gender=VoiceGender.MALE,
                    tracks=[
                        VoiceTrack(
                            index=0,
                            source_type=VoiceTrackSourceType.BUILTIN,
                            voice_id="melo_zh_ZH",
                            weight=1.0,
                        )
                    ],
                ),
            ]
        }
        self._presets: dict[str, CharacterPreset] = {}
        self._vaults: dict[str, dict[str, Any]] = {}
        self._facts: dict[str, list[dict[str, Any]]] = {}
        self._lore: dict[str, dict[str, Any]] = {}
        self._active_preset_id: str | None = None
        self._next_id = 1

    def _new_id(self, prefix: str) -> str:
        value = f"{prefix}_{self._next_id:04d}"
        self._next_id += 1
        return value

    def _require_persona(self, persona_id: str) -> RolePersona:
        persona = self._personas.get(persona_id)
        if persona is None:
            raise ValueError(f"找不到人设：{persona_id}")
        return persona

    def _require_voice(self, voice_id: str) -> VoicePack:
        voice = self._voices.get(voice_id)
        if voice is None:
            raise FileNotFoundError(f"找不到声线：{voice_id}")
        return voice

    def _require_vault(self, vault_id: str) -> dict[str, Any]:
        key = normalize_vault_key(vault_id)
        vault = self._vaults.get(key)
        if vault is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        return vault

    def list_presets(self) -> dict[str, Any]:
        items = [
            _preset_payload(
                preset,
                active_preset_id=self._active_preset_id,
            )
            for preset in sorted(self._presets.values(), key=lambda item: item.id)
        ]
        return {
            "presets": items,
            "count": len(items),
            "active_preset_id": self._active_preset_id,
        }

    def get_preset(self, preset_id: str) -> dict[str, Any]:
        preset = self._presets.get(preset_id)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        payload = _preset_payload(preset, active_preset_id=self._active_preset_id)
        persona = self._personas.get(preset.persona_id)
        voice = self._voices.get(preset.voice_pack_id)
        vault = self._vaults.get(preset.long_term_vault_id)
        payload["persona_name"] = persona.name if persona else None
        payload["voice_pack_name"] = voice.name if voice else None
        payload["long_term_vault_name"] = vault["filename"] if vault else None
        return payload

    def create_preset(
        self,
        *,
        name: str,
        persona_id: str,
        voice_pack_id: str,
        long_term_vault_id: str | None = None,
        pitch_semitones: float = 0.0,
        speed: float = 1.0,
        notes: str = "",
        set_active: bool = False,
    ) -> dict[str, Any]:
        cleaned_name = _require_text(name, "name")
        self._require_persona(_require_text(persona_id, "persona_id"))
        self._require_voice(_require_text(voice_pack_id, "voice_pack_id"))
        active_vault = (
            self._presets[self._active_preset_id].long_term_vault_id
            if self._active_preset_id and self._active_preset_id in self._presets
            else None
        )
        vault_id = (
            normalize_vault_key(long_term_vault_id)
            if long_term_vault_id is not None
            else active_vault
        )
        if not vault_id:
            raise ValueError("long_term_vault_id is required when no active preset exists.")
        self._require_vault(vault_id)
        pitch, speed_value = _normalize_preset_fields(
            pitch_semitones=pitch_semitones,
            speed=speed,
        )
        preset = CharacterPreset(
            id=self._new_id("preset"),
            name=cleaned_name,
            persona_id=persona_id,
            voice_pack_id=voice_pack_id,
            long_term_vault_id=vault_id,
            pitch_shift=pitch,
            speed=speed_value,
            notes=_optional_text(notes, "notes", max_chars=2000),
        )
        self._presets[preset.id] = preset
        if set_active:
            self._active_preset_id = preset.id
        return {"ok": True, "preset": self.get_preset(preset.id)}

    def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        persona_id: str | None = None,
        voice_pack_id: str | None = None,
        long_term_vault_id: str | None = None,
        pitch_semitones: float | None = None,
        speed: float | None = None,
        notes: str | None = None,
        set_active: bool | None = None,
    ) -> dict[str, Any]:
        preset = self._presets.get(preset_id)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{preset_id}")
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _require_text(name, "name")
        if persona_id is not None:
            self._require_persona(_require_text(persona_id, "persona_id"))
            updates["persona_id"] = persona_id
        if voice_pack_id is not None:
            self._require_voice(_require_text(voice_pack_id, "voice_pack_id"))
            updates["voice_pack_id"] = voice_pack_id
        if long_term_vault_id is not None:
            vault_id = normalize_vault_key(long_term_vault_id)
            self._require_vault(vault_id)
            updates["long_term_vault_id"] = vault_id
        if pitch_semitones is not None:
            pitch, _ = _normalize_preset_fields(pitch_semitones=pitch_semitones, speed=1.0)
            updates["pitch_shift"] = pitch
        if speed is not None:
            _, speed_value = _normalize_preset_fields(pitch_semitones=0.0, speed=speed)
            updates["speed"] = speed_value
        if notes is not None:
            updates["notes"] = _optional_text(notes, "notes", max_chars=2000)
        updated = preset.model_copy(update=updates)
        self._presets[preset_id] = updated
        if set_active is True:
            self._active_preset_id = preset_id
        elif set_active is False and self._active_preset_id == preset_id:
            self._active_preset_id = None
        return {"ok": True, "preset": self.get_preset(preset_id)}

    def export_preset(self, preset_id: str, *, include_components: bool = True) -> dict[str, Any]:
        payload = self.get_preset(preset_id)
        return {
            "preset_id": preset_id,
            "include_components": include_components,
            "yaml": json.dumps(payload, ensure_ascii=False, indent=2),
        }

    def list_personas(self) -> dict[str, Any]:
        items = [
            _persona_payload(persona, include_full=False)
            for persona in sorted(self._personas.values(), key=lambda item: (item.name, item.id))
        ]
        return {"personas": items, "count": len(items)}

    def create_persona(
        self,
        *,
        name: str,
        traits: list[str] | None = None,
        habits: list[str] | None = None,
        boundaries: list[str] | None = None,
        system_prompt: str = "",
        mbti: dict[str, Any] | None = None,
        filter_profanity_and_nsfw: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(filter_profanity_and_nsfw, bool):
            raise ValueError("filter_profanity_and_nsfw must be a boolean.")
        persona = RolePersona(
            id=self._new_id("persona"),
            name=_require_text(name, "name", max_chars=80),
            system_prompt=_optional_text(
                system_prompt,
                "system_prompt",
                max_chars=MAX_PROMPT_CHARS,
            ),
            traits=clean_tag_list(traits or []),
            vts_habits=clean_tag_list(habits or []),
            boundaries=clean_tag_list(boundaries or []),
            filter_profanity_and_nsfw=filter_profanity_and_nsfw,
            mbti=_normalize_persona_mbti(mbti),
        )
        self._personas[persona.id] = persona
        return {"ok": True, "persona": _persona_payload(persona)}

    def list_builtin_voice_catalog(
        self,
        *,
        gender: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 7,
    ) -> dict[str, Any]:
        return _filter_catalog(
            gender=gender,
            language=language,
            search=search,
            limit=limit,
        )

    def list_voices(self) -> dict[str, Any]:
        items = [_voice_payload(pack) for pack in self._voices.values()]
        return {"voices": items, "count": len(items)}

    def get_voice(self, voice_pack_id: str) -> dict[str, Any]:
        return _voice_payload(self._require_voice(voice_pack_id))

    def create_voice(
        self,
        *,
        name: str,
        tracks: list[dict[str, Any]],
        description: str = "",
        gender: str = "neutral",
    ) -> dict[str, Any]:
        pack = VoicePack(
            id=self._new_id("voice"),
            name=_require_text(name, "name"),
            gender=_coerce_gender(gender),
            description=_optional_text(description, "description", max_chars=2000),
            tracks=_normalize_voice_tracks(tracks),
        )
        self._voices[pack.id] = pack
        return {"ok": True, "voice": _voice_payload(pack)}

    def update_voice(
        self,
        voice_pack_id: str,
        *,
        name: str | None = None,
        tracks: list[dict[str, Any]] | None = None,
        description: str | None = None,
        gender: str | None = None,
    ) -> dict[str, Any]:
        pack = self._require_voice(voice_pack_id)
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _require_text(name, "name")
        if tracks is not None:
            updates["tracks"] = _normalize_voice_tracks(tracks)
        if description is not None:
            updates["description"] = _optional_text(description, "description", max_chars=2000)
        if gender is not None:
            updates["gender"] = _coerce_gender(gender)
        updated = pack.model_copy(update=updates)
        self._voices[voice_pack_id] = updated
        return {"ok": True, "voice": _voice_payload(updated)}

    def delete_voice(self, voice_pack_id: str, *, force: bool = False) -> dict[str, Any]:
        pack = self._require_voice(voice_pack_id)
        if pack.is_builtin:
            raise BuiltinAssetError(f"内置声线「{pack.name}」为只读，无法删除。")
        referenced = [
            preset.id for preset in self._presets.values() if preset.voice_pack_id == voice_pack_id
        ]
        if referenced and not force:
            names = ", ".join(referenced)
            raise ValueError(f"voice is referenced_by_presets: {names}")
        del self._voices[voice_pack_id]
        return {
            "ok": True,
            "deleted": True,
            "voice_pack_id": voice_pack_id,
            "referenced_by_presets": referenced,
        }

    def list_vaults(self) -> dict[str, Any]:
        items = []
        for vault_id, vault in sorted(self._vaults.items()):
            items.append(
                {
                    "id": vault_id,
                    "name": vault["name"],
                    "filename": vault["filename"],
                    "db_path": vault["db_path"],
                    "description": vault["description"],
                    "is_builtin": False,
                    "fact_count": len(self._facts.get(vault_id, [])),
                    "viewer_count": 0,
                    "workspace_lore_count": len(self._lore),
                }
            )
        return {"vaults": items, "count": len(items)}

    def create_vault(self, *, name: str, description: str = "") -> dict[str, Any]:
        key = normalize_vault_key(name)
        if key in self._vaults:
            raise FileExistsError(f"已存在同名长期记忆库「{key}.db」，已阻止覆盖。")
        self._vaults[key] = {
            "name": key,
            "filename": f"{key}.db",
            "db_path": str(Path("memory") / f"{key}.db"),
            "description": _optional_text(description, "description", max_chars=2000),
        }
        self._facts[key] = []
        vault = self.list_vaults()["vaults"][-1]
        return {"ok": True, "vault": vault}

    def list_vault_facts(
        self,
        vault_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        key = normalize_vault_key(vault_id)
        self._require_vault(key)
        facts = list(self._facts.get(key, []))
        if category is not None and category.strip():
            canonical = normalize_memory_category(category)
            facts = [item for item in facts if item["category"] == canonical]
        sliced = facts[:limit]
        return {"vault_id": key, "facts": sliced, "count": len(sliced)}

    def add_vault_facts(self, vault_id: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
        key = normalize_vault_key(vault_id)
        self._require_vault(key)
        normalized = _normalize_fact_payloads(facts)
        stored = self._facts.setdefault(key, [])
        added: list[dict[str, Any]] = []
        for item in normalized:
            record = {
                "id": len(stored) + 1,
                "content": item["content"],
                "category": item["category"],
                "importance": item["importance"],
                "source_note": item["source_note"],
            }
            stored.append(record)
            added.append(record)
        return {"ok": True, "vault_id": key, "added_count": len(added), "facts": added}

    def add_lore_document(
        self,
        *,
        vault_id: str,
        title: str,
        content: str,
        source_type: str = "agent_notes",
    ) -> dict[str, Any]:
        key = normalize_vault_key(vault_id)
        self._require_vault(key)
        clean_title = _require_text(title, "title")
        clean_content = _require_text(content, "content")
        clean_source_type = _require_text(source_type, "source_type")
        self._lore[clean_title] = {
            "vault_id": key,
            "title": clean_title,
            "source_type": clean_source_type,
            "content": clean_content,
        }
        return {
            "ok": True,
            "vault_id": key,
            "title": clean_title,
            "source_type_requested": clean_source_type,
            "source_type_persisted": False,
            "workspace_lore_store": True,
            "source_name": clean_title,
            "chunks_ingested": 1,
            "note": (
                "Workspace lore chunks persist title/content only; "
                "source_type is metadata and is not stored in the RAG schema."
            ),
        }


def _filter_catalog(
    *,
    gender: str | None,
    language: str | None,
    search: str | None,
    limit: int,
) -> dict[str, Any]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 7:
        raise ValueError("limit must be an integer between 1 and 7.")
    gender_filter = _catalog_gender_filter(gender)
    language_filter = _catalog_language_filter(language)
    query = (search or "").strip()
    lang_upper = language_filter.upper() if language_filter else None
    entries = filter_voicemixer_presets(
        language=lang_upper,  # type: ignore[arg-type]
        query=query,
    )
    if gender_filter is not None:
        if gender_filter == "en":
            entries = [entry for entry in entries if entry.language == "EN"]
        else:
            entries = [entry for entry in entries if entry.gender == gender_filter]
    sliced = entries[:limit]
    voices = [_catalog_entry_payload(entry) for entry in sliced]
    return {
        "voices": voices,
        "count": len(voices),
        "total_catalog": len(VOICEMIXER_PRESETS),
        "filters": {
            "gender": gender_filter,
            "language": language_filter,
            "search": query,
            "limit": limit,
        },
    }


class RepositoryWorkspaceAssetBackend:
    """Disk-backed WorkspaceAssetBackend using AssetRepository and workspace lore."""

    def __init__(
        self,
        repo: AssetRepository,
        *,
        lore_store: LoreRAGStore | None = None,
        lore_db_path: str | Path | None = None,
    ) -> None:
        self._repo = repo
        self._lore_store = lore_store
        self._lore_db_path = (
            Path(lore_db_path) if lore_db_path is not None else repo.base_dir / "lore.db"
        )
        self._owns_lore = lore_store is None

    def _lore(self) -> LoreRAGStore:
        if self._lore_store is None:
            self._lore_store = LoreRAGStore(self._lore_db_path)
            self._owns_lore = True
        return self._lore_store

    def close(self) -> None:
        if self._owns_lore and self._lore_store is not None:
            self._lore_store.close()
            self._lore_store = None

    def _active_preset_id(self) -> str | None:
        return self._repo.load_config().active_preset_id

    def list_presets(self) -> dict[str, Any]:
        active_id = self._active_preset_id()
        items = [
            _preset_payload(preset, active_preset_id=active_id)
            for preset in self._repo.list_presets()
        ]
        return {"presets": items, "count": len(items), "active_preset_id": active_id}

    def get_preset(self, preset_id: str) -> dict[str, Any]:
        cleaned = _require_text(preset_id, "preset_id")
        preset = self._repo.get_preset(cleaned)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{cleaned}")
        return _preset_payload(
            preset,
            repo=self._repo,
            active_preset_id=self._active_preset_id(),
        )

    def create_preset(
        self,
        *,
        name: str,
        persona_id: str,
        voice_pack_id: str,
        long_term_vault_id: str | None = None,
        pitch_semitones: float = 0.0,
        speed: float = 1.0,
        notes: str = "",
        set_active: bool = False,
    ) -> dict[str, Any]:
        cleaned_name = _require_text(name, "name")
        persona_key = _require_text(persona_id, "persona_id")
        voice_key = _require_text(voice_pack_id, "voice_pack_id")
        if self._repo.get_persona(persona_key) is None:
            raise ValueError(f"找不到人设：{persona_key}")
        if self._repo.get_voice_pack(voice_key) is None:
            raise ValueError(f"找不到声线：{voice_key}")
        if long_term_vault_id is not None:
            vault_key = normalize_vault_key(long_term_vault_id)
        else:
            active_id = self._active_preset_id()
            active = self._repo.get_preset(active_id) if active_id else None
            if active is None:
                raise ValueError(
                    "long_term_vault_id is required when no active preset vault is available."
                )
            vault_key = active.long_term_vault_id
        if self._repo.get_long_term_vault(vault_key) is None:
            raise ValueError(f"找不到长期记忆库：{vault_key}")
        pitch, speed_value = _normalize_preset_fields(
            pitch_semitones=pitch_semitones,
            speed=speed,
        )
        preset = CharacterPreset(
            id=self._repo.generate_id("preset"),
            name=cleaned_name,
            persona_id=persona_key,
            voice_pack_id=voice_key,
            long_term_vault_id=vault_key,
            pitch_shift=pitch,
            speed=speed_value,
            notes=_optional_text(notes, "notes", max_chars=2000),
        )
        self._repo.save_preset(preset)
        if set_active:
            app_config = self._repo.load_config()
            app_config.active_preset_id = preset.id
            self._repo.save_config(app_config)
        return {"ok": True, "preset": self.get_preset(preset.id)}

    def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        persona_id: str | None = None,
        voice_pack_id: str | None = None,
        long_term_vault_id: str | None = None,
        pitch_semitones: float | None = None,
        speed: float | None = None,
        notes: str | None = None,
        set_active: bool | None = None,
    ) -> dict[str, Any]:
        cleaned = _require_text(preset_id, "preset_id")
        preset = self._repo.get_preset(cleaned)
        if preset is None:
            raise FileNotFoundError(f"找不到预设：{cleaned}")
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _require_text(name, "name")
        if persona_id is not None:
            persona_key = _require_text(persona_id, "persona_id")
            if self._repo.get_persona(persona_key) is None:
                raise ValueError(f"找不到人设：{persona_key}")
            updates["persona_id"] = persona_key
        if voice_pack_id is not None:
            voice_key = _require_text(voice_pack_id, "voice_pack_id")
            if self._repo.get_voice_pack(voice_key) is None:
                raise ValueError(f"找不到声线：{voice_key}")
            updates["voice_pack_id"] = voice_key
        if long_term_vault_id is not None:
            vault_key = normalize_vault_key(long_term_vault_id)
            if self._repo.get_long_term_vault(vault_key) is None:
                raise ValueError(f"找不到长期记忆库：{vault_key}")
            updates["long_term_vault_id"] = vault_key
        if pitch_semitones is not None:
            pitch, _ = _normalize_preset_fields(pitch_semitones=pitch_semitones, speed=1.0)
            updates["pitch_shift"] = pitch
        if speed is not None:
            _, speed_value = _normalize_preset_fields(pitch_semitones=0.0, speed=speed)
            updates["speed"] = speed_value
        if notes is not None:
            updates["notes"] = _optional_text(notes, "notes", max_chars=2000)
        updated = preset.model_copy(update=updates)
        self._repo.save_preset(updated)
        app_config = self._repo.load_config()
        config_changed = False
        if set_active is True and app_config.active_preset_id != updated.id:
            app_config.active_preset_id = updated.id
            config_changed = True
        elif set_active is False and app_config.active_preset_id == updated.id:
            app_config.active_preset_id = None
            config_changed = True
        if config_changed:
            self._repo.save_config(app_config)
        return {"ok": True, "preset": self.get_preset(updated.id)}

    def export_preset(self, preset_id: str, *, include_components: bool = True) -> dict[str, Any]:
        cleaned = _require_text(preset_id, "preset_id")
        yaml_text = self._repo.render_preset_yaml(
            cleaned,
            include_components=include_components,
        )
        saved_key = self._repo.load_config().llm.api_key or ""
        return {
            "preset_id": cleaned,
            "include_components": include_components,
            "yaml": _redacted_text(yaml_text, saved_key),
        }

    def list_personas(self) -> dict[str, Any]:
        items = [
            _persona_payload(persona, include_full=False)
            for persona in self._repo.list_personas()
        ]
        return {"personas": items, "count": len(items)}

    def create_persona(
        self,
        *,
        name: str,
        traits: list[str] | None = None,
        habits: list[str] | None = None,
        boundaries: list[str] | None = None,
        system_prompt: str = "",
        mbti: dict[str, Any] | None = None,
        filter_profanity_and_nsfw: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(filter_profanity_and_nsfw, bool):
            raise ValueError("filter_profanity_and_nsfw must be a boolean.")
        persona = RolePersona(
            id=self._repo.generate_id("persona"),
            name=_require_text(name, "name", max_chars=80),
            system_prompt=_optional_text(
                system_prompt,
                "system_prompt",
                max_chars=MAX_PROMPT_CHARS,
            ),
            traits=clean_tag_list(traits or []),
            vts_habits=clean_tag_list(habits or []),
            boundaries=clean_tag_list(boundaries or []),
            filter_profanity_and_nsfw=filter_profanity_and_nsfw,
            mbti=_normalize_persona_mbti(mbti),
        )
        self._repo.save_persona(persona)
        return {"ok": True, "persona": _persona_payload(persona)}

    def list_builtin_voice_catalog(
        self,
        *,
        gender: str | None = None,
        language: str | None = None,
        search: str | None = None,
        limit: int = 7,
    ) -> dict[str, Any]:
        return _filter_catalog(
            gender=gender,
            language=language,
            search=search,
            limit=limit,
        )

    def list_voices(self) -> dict[str, Any]:
        items = [_voice_payload(pack) for pack in self._repo.list_voice_packs()]
        return {"voices": items, "count": len(items)}

    def get_voice(self, voice_pack_id: str) -> dict[str, Any]:
        cleaned = _require_text(voice_pack_id, "voice_pack_id")
        pack = self._repo.get_voice_pack(cleaned)
        if pack is None:
            raise FileNotFoundError(f"找不到声线：{cleaned}")
        return _voice_payload(pack)

    def create_voice(
        self,
        *,
        name: str,
        tracks: list[dict[str, Any]],
        description: str = "",
        gender: str = "neutral",
    ) -> dict[str, Any]:
        pack = VoicePack(
            id=self._repo.generate_id("voice"),
            name=_require_text(name, "name"),
            gender=_coerce_gender(gender),
            description=_optional_text(description, "description", max_chars=2000),
            tracks=_normalize_voice_tracks(tracks, check_local_files=True),
        )
        self._repo.save_voice_pack(pack)
        return {"ok": True, "voice": _voice_payload(pack)}

    def update_voice(
        self,
        voice_pack_id: str,
        *,
        name: str | None = None,
        tracks: list[dict[str, Any]] | None = None,
        description: str | None = None,
        gender: str | None = None,
    ) -> dict[str, Any]:
        cleaned = _require_text(voice_pack_id, "voice_pack_id")
        pack = self._repo.get_voice_pack(cleaned)
        if pack is None:
            raise FileNotFoundError(f"找不到声线：{cleaned}")
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = _require_text(name, "name")
        if tracks is not None:
            updates["tracks"] = _normalize_voice_tracks(tracks, check_local_files=True)
        if description is not None:
            updates["description"] = _optional_text(description, "description", max_chars=2000)
        if gender is not None:
            updates["gender"] = _coerce_gender(gender)
        updated = pack.model_copy(update=updates)
        self._repo.save_voice_pack(updated)
        return {"ok": True, "voice": _voice_payload(updated)}

    def delete_voice(self, voice_pack_id: str, *, force: bool = False) -> dict[str, Any]:
        cleaned = _require_text(voice_pack_id, "voice_pack_id")
        pack = self._repo.get_voice_pack(cleaned)
        if pack is None:
            raise FileNotFoundError(f"找不到声线：{cleaned}")
        referenced = [
            preset.id
            for preset in self._repo.list_presets()
            if preset.voice_pack_id == cleaned
        ]
        if referenced and not force:
            names = ", ".join(referenced)
            raise ValueError(f"voice is referenced_by_presets: {names}")
        deleted = self._repo.delete_voice_pack(cleaned)
        return {
            "ok": True,
            "deleted": bool(deleted),
            "voice_pack_id": cleaned,
            "referenced_by_presets": referenced,
        }

    def list_vaults(self) -> dict[str, Any]:
        workspace_lore_count = self._lore().count_chunks()
        items: list[dict[str, Any]] = []
        for meta in self._repo.list_long_term_vaults():
            stats = self._repo.vault_stats(meta.id)
            items.append(
                {
                    "id": meta.id,
                    "name": meta.id,
                    "filename": meta.filename,
                    "db_path": meta.path,
                    "description": meta.description,
                    "is_builtin": meta.is_builtin,
                    "fact_count": stats["facts"],
                    "viewer_count": stats["viewers"],
                    "workspace_lore_count": workspace_lore_count,
                }
            )
        return {"vaults": items, "count": len(items)}

    def create_vault(self, *, name: str, description: str = "") -> dict[str, Any]:
        meta = self._repo.create_long_term_vault(
            _require_text(name, "name"),
            description=_optional_text(description, "description", max_chars=2000),
        )
        stats = self._repo.vault_stats(meta.id)
        return {
            "ok": True,
            "vault": {
                "id": meta.id,
                "name": meta.id,
                "filename": meta.filename,
                "db_path": meta.path,
                "description": meta.description,
                "is_builtin": meta.is_builtin,
                "fact_count": stats["facts"],
                "viewer_count": stats["viewers"],
                "workspace_lore_count": self._lore().count_chunks(),
            },
        }

    def list_vault_facts(
        self,
        vault_id: str,
        *,
        category: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500.")
        meta = self._repo.get_long_term_vault(_require_text(vault_id, "vault_id"))
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        canonical = None
        if category is not None and str(category).strip():
            canonical = normalize_memory_category(str(category))
        facts = self._repo.list_vault_facts(
            meta.id,
            limit=limit,
            category=canonical,
        )
        return {"vault_id": meta.id, "facts": facts, "count": len(facts)}

    def add_vault_facts(self, vault_id: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
        meta = self._repo.get_long_term_vault(_require_text(vault_id, "vault_id"))
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        normalized = _normalize_fact_payloads(facts)
        added: list[dict[str, Any]] = []
        for item in normalized:
            fact_id = self._repo.add_vault_fact(
                meta.id,
                item["content"],
                category=item["category"],
                importance=item["importance"],
                source_note=item["source_note"],
            )
            added.append(
                {
                    "id": fact_id,
                    "content": item["content"],
                    "category": item["category"],
                    "importance": item["importance"],
                    "source_note": item["source_note"],
                }
            )
        return {
            "ok": True,
            "vault_id": meta.id,
            "added_count": len(added),
            "facts": added,
        }

    def add_lore_document(
        self,
        *,
        vault_id: str,
        title: str,
        content: str,
        source_type: str = "agent_notes",
    ) -> dict[str, Any]:
        meta = self._repo.get_long_term_vault(_require_text(vault_id, "vault_id"))
        if meta is None:
            raise FileNotFoundError(f"找不到长期记忆库：{vault_id}")
        clean_title = _require_text(title, "title")
        clean_content = _require_text(content, "content")
        clean_source_type = _require_text(source_type, "source_type")
        chunks = self._lore().ingest_text(clean_content, source_name=clean_title)
        return {
            "ok": True,
            "vault_id": meta.id,
            "title": clean_title,
            "source_type_requested": clean_source_type,
            "source_type_persisted": False,
            "workspace_lore_store": True,
            "source_name": clean_title,
            "chunks_ingested": int(chunks),
            "note": (
                "Workspace lore chunks persist title/content only; "
                "source_type is metadata and is not stored in the RAG schema."
            ),
        }


__all__ = [
    "ConfigAdminBackend",
    "RepositoryConfigAdminBackend",
    "RepositoryWorkspaceAssetBackend",
    "StubConfigAdminBackend",
    "StubWorkspaceAssetBackend",
    "WorkspaceAssetBackend",
]
