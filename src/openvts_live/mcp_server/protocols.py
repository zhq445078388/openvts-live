"""Decoupled backend protocols and in-memory stubs for the OpenVTS-Live MCP server."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from openvts_live.logging_setup import get_logger
from openvts_live.models.assets import RolePersona
from openvts_live.models.persona_patch import (
    apply_persona_patch,
    normalize_persona_draft,
)
from openvts_live.models.vts import (
    RECOMMENDED_ACTION_DURATIONS,
    RECOMMENDED_EMOTION_DURATIONS,
    ActionName,
    EmotionName,
    VTSActiveActionState,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSParameterSpec,
    VTSStateSnapshot,
    VTSTrackingProfile,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.tts.speech_style import SpeechStyle, normalize_speech_style

logger = get_logger("mcp_server.persona")


def _canonical_commit_items(items: Sequence[dict[str, Any]]) -> list[str]:
    return sorted(
        json.dumps(dict(item), ensure_ascii=False, sort_keys=True, default=str)
        for item in items
    )


@runtime_checkable
class VTSBackend(Protocol):
    """Protocol implemented by concrete VTube Studio controllers and test stubs."""

    async def get_state(self) -> VTSStateSnapshot:
        """Return a point-in-time snapshot of VTube Studio runtime state."""
        ...

    async def set_emotion(
        self,
        emotion: EmotionName,
        intensity: float = 0.8,
        duration: float | None = None,
    ) -> dict[str, Any]:
        """Set the avatar's high-level facial emotion."""
        ...

    async def perform_action(
        self,
        action: ActionName,
        intensity: float = 0.7,
        duration: float | None = None,
        repeat: int = 1,
        hold: bool = False,
        clear_previous: bool = False,
    ) -> dict[str, Any]:
        """Trigger a Live2D action (None=recommended, 0=hold forever, >0=timed)."""
        ...

    async def set_parameters(
        self,
        params: dict[str, float],
        duration: float = 0.4,
        hold: float = 3.0,
        ease: str = "ease_in_out",
    ) -> dict[str, Any]:
        """Smoothly inject one or more VTube Studio tracking parameters."""
        ...

    async def list_parameters(self, include_custom: bool = True) -> list[VTSParameterSpec]:
        """List available VTube Studio parameters."""
        ...

    async def trigger_hotkey(self, hotkey_id_or_name: str) -> dict[str, Any]:
        """Trigger a VTube Studio hotkey by ID or display name."""
        ...

    async def activate_expression(
        self,
        expression_file: str,
        active: bool = True,
    ) -> dict[str, Any]:
        """Activate or deactivate a VTube Studio expression file."""
        ...

    async def move_model(
        self,
        x: float | None = None,
        y: float | None = None,
        rotation: float | None = None,
        size: float | None = None,
        duration: float = 0.5,
        relative: bool = True,
    ) -> dict[str, Any]:
        """Move, rotate, or resize the active Live2D model."""
        ...


@runtime_checkable
class TTSBackend(Protocol):
    """Protocol implemented by concrete TTS engines and test stubs."""

    async def speak(
        self,
        text: str,
        emotion: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        interrupt: bool = False,
        wait_done: bool = False,
        speech_style: SpeechStyle = "normal",
        emotion_intensity: float | None = None,
    ) -> dict[str, Any]:
        """Synthesize and play speech audio."""
        ...

    async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
        """Stop active speech playback with an optional fade-out."""
        ...

    async def get_status(self) -> dict[str, Any]:
        """Return current TTS playback and queue status."""
        ...


@runtime_checkable
class MemoryConsolidationBackend(Protocol):
    """Protocol for offline/always-on memory consolidation and retrieval."""

    async def get_pending_short_term(
        self,
        preset_id: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Fetch unconsolidated short-term memory entries for a preset."""
        ...

    async def commit_long_term(
        self,
        preset_id: str,
        facts: list[dict[str, Any]],
        viewer_updates: list[dict[str, Any]] | None = None,
        mark_consolidated_ids: list[str] | None = None,
        vault_id: str | None = None,
    ) -> dict[str, Any]:
        """Commit consolidated long-term facts and viewer profile updates."""
        ...

    async def search_memory(
        self,
        vault_id: str,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search committed memory records within a vault."""
        ...

    async def search_short_term(
        self,
        preset_id: str,
        query: str | None = None,
        speaker: str | None = None,
        user_id: str | None = None,
        platform: str | None = None,
        limit: int = 10,
        context_window: int = 2,
    ) -> dict[str, Any]:
        """Search a preset's short-term entries locally with optional context turns."""
        ...

    async def get_viewer_context(
        self,
        preset_id: str,
        vault_id: str,
        platform: str,
        user_id: str,
        short_term_limit: int = 6,
    ) -> dict[str, Any]:
        """Return viewer profile, recent utterances, and related long-term facts."""
        ...


@runtime_checkable
class PersonaEditProvider(Protocol):
    """Protocol for the editable persona draft used by persona_* MCP tools."""

    def get_persona_draft(self) -> dict[str, Any]:
        """Return the current editable persona draft dictionary."""
        ...

    def update_persona_fields(
        self,
        patch: Mapping[str, Any],
        *,
        mode: str = "merge",
    ) -> dict[str, Any]:
        """Apply a validated persona patch and return ok/updated_fields/draft."""
        ...


def _default_stub_parameters() -> list[VTSParameterSpec]:
    return [
        VTSParameterSpec(name="FaceAngleX", min=-30.0, max=30.0, default_value=0.0, value=0.0),
        VTSParameterSpec(name="FaceAngleY", min=-30.0, max=30.0, default_value=0.0, value=0.0),
        VTSParameterSpec(name="FaceAngleZ", min=-30.0, max=30.0, default_value=0.0, value=0.0),
        VTSParameterSpec(name="EyeOpenLeft", min=0.0, max=1.0, default_value=1.0, value=1.0),
        VTSParameterSpec(name="EyeOpenRight", min=0.0, max=1.0, default_value=1.0, value=1.0),
        VTSParameterSpec(name="MouthOpen", min=0.0, max=1.0, default_value=0.0, value=0.0),
        VTSParameterSpec(
            name="ParamBlush",
            min=0.0,
            max=1.0,
            default_value=0.0,
            value=0.0,
            added=True,
            explanation="Custom cheek blush parameter",
        ),
    ]


def _default_stub_hotkeys() -> list[VTSHotkeyInfo]:
    return [
        VTSHotkeyInfo(
            hotkey_id="hk_wave",
            name="Wave",
            type="TriggerAnimation",
            description="Play wave greeting animation",
        ),
        VTSHotkeyInfo(
            hotkey_id="hk_heart",
            name="HeartEyes",
            type="ToggleExpression",
            file="heart_eyes.exp3.json",
            description="Toggle heart eyes expression",
        ),
    ]


def _default_stub_expressions() -> list[VTSExpressionInfo]:
    return [
        VTSExpressionInfo(name="Blush", file="blush.exp3.json", active=False),
        VTSExpressionInfo(name="StarEyes", file="star_eyes.exp3.json", active=False),
    ]


class StubVTSBackend:
    """In-memory ``VTSBackend`` suitable for tests and standalone dry-runs."""

    def __init__(
        self,
        *,
        connected: bool = True,
        authenticated: bool = True,
        model_loaded: bool = True,
        model_id: str = "stub-model-001",
        model_name: str = "StubAvatar",
        parameters: list[VTSParameterSpec] | None = None,
        hotkeys: list[VTSHotkeyInfo] | None = None,
        expressions: list[VTSExpressionInfo] | None = None,
        tracking_profile: VTSTrackingProfile = "ios",
    ) -> None:
        self.connected = connected
        self.authenticated = authenticated
        self.model_loaded = model_loaded
        self.model_id = model_id
        self.model_name = model_name
        self.tracking_profile: VTSTrackingProfile = tracking_profile
        self._parameters: dict[str, VTSParameterSpec] = {
            spec.name: spec.model_copy(deep=True)
            for spec in (parameters if parameters is not None else _default_stub_parameters())
        }
        self._hotkeys: list[VTSHotkeyInfo] = [
            hk.model_copy(deep=True)
            for hk in (hotkeys if hotkeys is not None else _default_stub_hotkeys())
        ]
        self._expressions: dict[str, VTSExpressionInfo] = {
            expr.file: expr.model_copy(deep=True)
            for expr in (expressions if expressions is not None else _default_stub_expressions())
        }
        self.active_emotion: EmotionName = EmotionName.NEUTRAL
        self.active_emotion_intensity: float = 0.0
        self.active_actions: list[ActionName] = []
        self._action_meta: dict[ActionName, tuple[float, float, bool]] = {}
        self.model_position: dict[str, float] = {
            "x": 0.0,
            "y": 0.0,
            "rotation": 0.0,
            "size": 0.0,
        }
        self.triggered_hotkeys: list[str] = []
        self.action_history: list[dict[str, Any]] = []

    async def get_state(self) -> VTSStateSnapshot:
        action_details: list[VTSActiveActionState] = []
        for action in self.active_actions:
            duration, intensity, hold = self._action_meta.get(action, (0.0, 0.0, False))
            action_details.append(
                VTSActiveActionState(
                    action=action,
                    remaining_sec=None if hold else float(duration),
                    intensity=float(intensity),
                    hold=hold,
                )
            )
        return VTSStateSnapshot(
            connected=self.connected,
            authenticated=self.authenticated,
            model_loaded=self.model_loaded,
            model_id=self.model_id,
            model_name=self.model_name,
            available_parameters=[p.model_copy(deep=True) for p in self._parameters.values()],
            hotkeys=[hk.model_copy(deep=True) for hk in self._hotkeys],
            expressions=[expr.model_copy(deep=True) for expr in self._expressions.values()],
            active_emotion=self.active_emotion,
            emotion_intensity=self.active_emotion_intensity,
            active_actions=list(self.active_actions),
            active_action_details=action_details,
            tracking_profile=self.tracking_profile,
            captured_at=datetime.now(UTC),
        )

    async def set_emotion(
        self,
        emotion: EmotionName,
        intensity: float = 0.8,
        duration: float | None = None,
    ) -> dict[str, Any]:
        resolved = EmotionName(emotion)
        if duration is None:
            resolved_duration: float | None = None
        else:
            resolved_duration = float(duration)
            if not math.isfinite(resolved_duration) or resolved_duration < 0.0:
                raise ValueError("duration must be >= 0.")
        if resolved == EmotionName.NEUTRAL:
            self.active_emotion = resolved
            self.active_emotion_intensity = 0.0
            return {
                "ok": True,
                "emotion": resolved.value,
                "intensity": intensity,
                "duration": None,
            }
        if resolved_duration is None:
            resolved_duration = RECOMMENDED_EMOTION_DURATIONS[resolved]
        self.active_emotion = resolved
        self.active_emotion_intensity = max(0.0, min(1.0, float(intensity)))
        return {
            "ok": True,
            "emotion": resolved.value,
            "intensity": intensity,
            "duration": resolved_duration,
        }

    async def perform_action(
        self,
        action: ActionName,
        intensity: float = 0.7,
        duration: float | None = None,
        repeat: int = 1,
        hold: bool = False,
        clear_previous: bool = False,
    ) -> dict[str, Any]:
        resolved = ActionName(action)
        if duration is None:
            resolved_duration = RECOMMENDED_ACTION_DURATIONS[resolved]
        else:
            resolved_duration = float(duration)
        if resolved_duration < 0.0:
            raise ValueError("duration must be >= 0.")
        hold_forever = resolved_duration == 0.0
        cycle_duration = (
            RECOMMENDED_ACTION_DURATIONS[resolved] if hold_forever else resolved_duration
        )
        if clear_previous:
            self.active_actions.clear()
            self._action_meta.clear()
        if resolved not in self.active_actions:
            self.active_actions.append(resolved)
        amp = max(0.0, min(1.0, float(intensity)))
        self._action_meta[resolved] = (
            cycle_duration,
            amp,
            (bool(hold) or hold_forever) and amp > 0.0,
        )
        record: dict[str, Any] = {
            "ok": True,
            "action": resolved.value,
            "intensity": intensity,
            "duration": resolved_duration,
            "repeat": repeat,
        }
        self.action_history.append(record)
        return record

    async def set_parameters(
        self,
        params: dict[str, float],
        duration: float = 0.4,
        hold: float = 3.0,
        ease: str = "ease_in_out",
    ) -> dict[str, Any]:
        applied: dict[str, float] = {}
        for name, value in params.items():
            if name in self._parameters:
                spec = self._parameters[name]
                clamped = max(spec.min, min(spec.max, float(value)))
                self._parameters[name] = spec.model_copy(update={"value": clamped})
                applied[name] = clamped
            else:
                self._parameters[name] = VTSParameterSpec(
                    name=name,
                    min=-100.0,
                    max=100.0,
                    default_value=0.0,
                    value=float(value),
                    added=True,
                )
                applied[name] = float(value)
        return {
            "ok": True,
            "applied": applied,
            "duration": duration,
            "hold": hold,
            "ease": ease,
        }

    async def list_parameters(self, include_custom: bool = True) -> list[VTSParameterSpec]:
        items = [p.model_copy(deep=True) for p in self._parameters.values()]
        if include_custom:
            return items
        return [p for p in items if not p.added]

    async def trigger_hotkey(self, hotkey_id_or_name: str) -> dict[str, Any]:
        needle = hotkey_id_or_name.strip().lower()
        for hk in self._hotkeys:
            if hk.hotkey_id.lower() == needle or hk.name.lower() == needle:
                self.triggered_hotkeys.append(hk.hotkey_id)
                return {
                    "ok": True,
                    "hotkey_id": hk.hotkey_id,
                    "name": hk.name,
                    "matched": True,
                }
        return {
            "ok": False,
            "hotkey_id_or_name": hotkey_id_or_name,
            "matched": False,
            "error": f"Hotkey not found: {hotkey_id_or_name}",
        }

    async def activate_expression(
        self,
        expression_file: str,
        active: bool = True,
    ) -> dict[str, Any]:
        if expression_file in self._expressions:
            expr = self._expressions[expression_file]
            self._expressions[expression_file] = expr.model_copy(update={"active": active})
            return {
                "ok": True,
                "expression_file": expression_file,
                "name": expr.name,
                "active": active,
            }
        return {
            "ok": False,
            "expression_file": expression_file,
            "active": active,
            "error": f"Expression not found: {expression_file}",
        }

    async def move_model(
        self,
        x: float | None = None,
        y: float | None = None,
        rotation: float | None = None,
        size: float | None = None,
        duration: float = 0.5,
        relative: bool = True,
    ) -> dict[str, Any]:
        updates = {"x": x, "y": y, "rotation": rotation, "size": size}
        for key, value in updates.items():
            if value is None:
                continue
            if relative:
                self.model_position[key] += float(value)
            else:
                self.model_position[key] = float(value)
        return {
            "ok": True,
            "position": dict(self.model_position),
            "duration": duration,
            "relative": relative,
        }


class StubTTSBackend:
    """In-memory ``TTSBackend`` suitable for tests and standalone dry-runs."""

    def __init__(self) -> None:
        self.speaking: bool = False
        self.queue_size: int = 0
        self.last_text: str | None = None
        self.last_emotion: str | None = None
        self.last_emotion_intensity: float | None = None
        self.last_voice: str | None = None
        self.last_speed: float = 1.0
        self.last_speech_style: SpeechStyle = "normal"
        self.stop_count: int = 0
        self.utterances: list[dict[str, Any]] = []

    async def speak(
        self,
        text: str,
        emotion: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        interrupt: bool = False,
        wait_done: bool = False,
        speech_style: SpeechStyle = "normal",
        emotion_intensity: float | None = None,
    ) -> dict[str, Any]:
        resolved_style = normalize_speech_style(speech_style)
        utterance_id = f"utt_{uuid.uuid4().hex[:8]}"
        if interrupt:
            self.queue_size = 0
        self.last_text = text
        self.last_emotion = emotion
        self.last_emotion_intensity = emotion_intensity
        self.last_voice = voice
        self.last_speed = speed
        self.last_speech_style = resolved_style
        self.speaking = not wait_done
        self.queue_size = 0 if wait_done else self.queue_size + 1
        record: dict[str, Any] = {
            "ok": True,
            "utterance_id": utterance_id,
            "text": text,
            "emotion": emotion,
            "emotion_intensity": emotion_intensity,
            "voice": voice,
            "speed": speed,
            "interrupt": interrupt,
            "wait_done": wait_done,
            "speech_style": resolved_style,
        }
        if emotion_intensity is not None:
            record["emotion_intensity"] = max(0.0, min(1.0, float(emotion_intensity)))
        self.utterances.append(record)
        return record

    async def stop(self, fade_ms: int = 120) -> dict[str, Any]:
        self.speaking = False
        self.queue_size = 0
        self.stop_count += 1
        return {
            "ok": True,
            "stopped": True,
            "fade_ms": fade_ms,
        }

    async def get_status(self) -> dict[str, Any]:
        return {
            "speaking": self.speaking,
            "queue_size": self.queue_size,
            "last_text": self.last_text,
            "last_emotion": self.last_emotion,
            "last_emotion_intensity": self.last_emotion_intensity,
            "last_voice": self.last_voice,
            "last_speed": self.last_speed,
            "last_speech_style": self.last_speech_style,
            "stop_count": self.stop_count,
            "backend": "stub",
        }


class StubMemoryBackend:
    """In-memory ``MemoryConsolidationBackend`` suitable for tests and dry-runs."""

    def __init__(
        self,
        *,
        pending_by_preset: dict[str, list[dict[str, Any]]] | None = None,
        long_term_by_preset: dict[str, list[dict[str, Any]]] | None = None,
        viewer_profiles_by_vault: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._pending: dict[str, list[dict[str, Any]]] = {
            k: [dict(item) for item in v] for k, v in (pending_by_preset or {}).items()
        }
        self._long_term: dict[str, list[dict[str, Any]]] = {
            k: [dict(item) for item in v] for k, v in (long_term_by_preset or {}).items()
        }
        self._viewer_updates: dict[str, list[dict[str, Any]]] = {}
        self._applied_batches: set[str] = set()
        self._viewer_profiles: dict[tuple[str, str, str], dict[str, Any]] = {}
        for vault_id, profiles in (viewer_profiles_by_vault or {}).items():
            for profile in profiles:
                platform = str(profile.get("platform", "")).strip()
                user_id = str(profile.get("user_id", "")).strip()
                if platform and user_id:
                    self._viewer_profiles[(vault_id, platform, user_id)] = dict(profile)

    async def get_pending_short_term(
        self,
        preset_id: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        items = self._pending.get(preset_id, [])
        sliced = [dict(item) for item in items[:limit]]
        return {
            "preset_id": preset_id,
            "items": sliced,
            "count": len(sliced),
            "total_pending": len(items),
        }

    async def commit_long_term(
        self,
        preset_id: str,
        facts: list[dict[str, Any]],
        viewer_updates: list[dict[str, Any]] | None = None,
        mark_consolidated_ids: list[str] | None = None,
        vault_id: str | None = None,
    ) -> dict[str, Any]:
        target_vault = (vault_id or "").strip() or preset_id
        updates = viewer_updates or []
        marked_ids_list = [str(item) for item in (mark_consolidated_ids or [])]
        seed = json.dumps(
            {
                "preset_id": preset_id,
                "vault_id": target_vault,
                "facts": _canonical_commit_items(facts),
                "viewer_updates": _canonical_commit_items(updates),
                "mark_consolidated_ids": sorted(marked_ids_list),
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        batch_key = hashlib.sha256(seed.encode("utf-8")).hexdigest()
        if batch_key in self._applied_batches:
            return {
                "ok": True,
                "preset_id": preset_id,
                "vault_id": target_vault,
                "facts_committed": 0,
                "viewer_updates_applied": 0,
                "consolidated_ids_marked": 0,
                "already_applied": True,
            }

        committed = self._long_term.setdefault(target_vault, [])
        for fact in facts:
            committed.append(dict(fact))

        if updates:
            stored_updates = self._viewer_updates.setdefault(target_vault, [])
            for update in updates:
                stored_updates.append(dict(update))
                platform = str(update.get("platform", "")).strip()
                user_id = str(update.get("user_id", "")).strip()
                if platform and user_id:
                    key = (target_vault, platform, user_id)
                    merged = dict(self._viewer_profiles.get(key, {}))
                    merged.update({k: v for k, v in update.items() if v is not None})
                    self._viewer_profiles[key] = merged

        marked_ids = set(marked_ids_list)
        removed_count = 0
        if marked_ids and preset_id in self._pending:
            before = self._pending[preset_id]
            after = [item for item in before if str(item.get("id", "")) not in marked_ids]
            removed_count = len(before) - len(after)
            self._pending[preset_id] = after

        self._applied_batches.add(batch_key)
        return {
            "ok": True,
            "preset_id": preset_id,
            "vault_id": target_vault,
            "facts_committed": len(facts),
            "viewer_updates_applied": len(updates),
            "consolidated_ids_marked": removed_count,
            "already_applied": False,
        }

    async def search_memory(
        self,
        vault_id: str,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        needle = query.strip().lower()
        candidates = self._long_term.get(vault_id, [])
        matched: list[dict[str, Any]] = []
        for entry in candidates:
            haystack = " ".join(str(v) for v in entry.values()).lower()
            if needle in haystack:
                matched.append(dict(entry))
            if len(matched) >= top_k:
                break
        return {
            "vault_id": vault_id,
            "query": query,
            "results": matched,
            "count": len(matched),
        }

    async def search_short_term(
        self,
        preset_id: str,
        query: str | None = None,
        speaker: str | None = None,
        user_id: str | None = None,
        platform: str | None = None,
        limit: int = 10,
        context_window: int = 2,
    ) -> dict[str, Any]:
        items = self._pending.get(preset_id, [])
        bounded_limit = max(1, min(30, int(limit)))
        bounded_window = max(0, min(5, int(context_window)))
        query_needle = (query or "").strip().casefold()
        speaker_needle = (speaker or "").strip().casefold()
        user_filter = user_id.strip() if user_id is not None and user_id.strip() else None
        platform_filter = (
            platform.strip() if platform is not None and platform.strip() else None
        )

        matched_indices: list[int] = []
        for idx, item in enumerate(items):
            content = str(item.get("content", item.get("text", "")))
            if query_needle and query_needle not in content.casefold():
                continue
            if speaker_needle and speaker_needle not in str(item.get("speaker", "")).casefold():
                continue
            if user_filter is not None and str(item.get("user_id", "")) != user_filter:
                continue
            if platform_filter is not None and str(item.get("platform", "")) != platform_filter:
                continue
            matched_indices.append(idx)

        selected_matches = matched_indices[-bounded_limit:]
        match_set = set(selected_matches)
        selected_indices = set(match_set)
        if bounded_window > 0:
            for idx in selected_matches:
                for neighbor in range(idx - bounded_window, idx + bounded_window + 1):
                    if 0 <= neighbor < len(items):
                        selected_indices.add(neighbor)

        results: list[dict[str, Any]] = []
        for idx in sorted(selected_indices):
            payload = dict(items[idx])
            content = str(payload.get("content", payload.get("text", "")))
            if len(content) > 300:
                content = content[:299].rstrip() + "…"
            payload["content"] = content
            payload["is_match"] = idx in match_set
            results.append(payload)
        return {
            "preset_id": preset_id,
            "query": (query or "").strip(),
            "items": results,
            "count": len(results),
            "matched_count": len(selected_matches),
        }

    async def get_viewer_context(
        self,
        preset_id: str,
        vault_id: str,
        platform: str,
        user_id: str,
        short_term_limit: int = 6,
    ) -> dict[str, Any]:
        platform_clean = platform.strip()
        user_clean = user_id.strip()
        profile = self._viewer_profiles.get((vault_id, platform_clean, user_clean))
        if profile is None:
            updates = [
                *self._viewer_updates.get(vault_id, []),
                *self._viewer_updates.get(preset_id, []),
            ]
            for update in reversed(updates):
                if (
                    str(update.get("platform", "")).strip() == platform_clean
                    and str(update.get("user_id", "")).strip() == user_clean
                ):
                    profile = dict(update)
                    break

        search_payload = await self.search_short_term(
            preset_id,
            user_id=user_clean,
            platform=platform_clean,
            limit=short_term_limit,
            context_window=0,
        )
        recent = search_payload["items"]
        query_terms: list[str] = []
        if profile is not None:
            for key in ("nickname", "notes"):
                if str(profile.get(key, "")).strip():
                    query_terms.append(str(profile[key]))
            for key in ("preferences", "gift_tags"):
                value = profile.get(key)
                if isinstance(value, list):
                    query_terms.extend(str(item) for item in value if str(item).strip())
        query_terms.extend(str(item.get("content", "")) for item in recent[-3:])
        needles = [term.casefold() for term in query_terms if term.strip()]
        related: list[dict[str, Any]] = []
        if needles:
            for entry in self._long_term.get(vault_id, []):
                haystack = " ".join(str(value) for value in entry.values()).casefold()
                if any(needle in haystack for needle in needles):
                    related.append(dict(entry))
                if len(related) >= 5:
                    break
        return {
            "viewer_profile": dict(profile) if profile is not None else None,
            "recent_utterances": recent,
            "related_facts": related,
        }


class StubPersonaEditProvider:
    """In-memory PersonaEditProvider for tests and standalone dry-runs."""

    def __init__(self, draft: Mapping[str, Any] | None = None) -> None:
        self._draft: dict[str, Any] = normalize_persona_draft(draft)

    def get_persona_draft(self) -> dict[str, Any]:
        return normalize_persona_draft(self._draft)

    def update_persona_fields(
        self,
        patch: Mapping[str, Any],
        *,
        mode: str = "merge",
    ) -> dict[str, Any]:
        draft, updated_fields = apply_persona_patch(self._draft, patch, mode=mode)
        self._draft = draft
        return {
            "ok": True,
            "updated_fields": updated_fields,
            "draft": normalize_persona_draft(draft),
        }


class RepositoryPersonaEditProvider:
    """Disk-backed ``PersonaEditProvider`` that persists edits via ``AssetRepository``.

    The editable persona is resolved in this order:
    1. an explicit ``persona_id`` (constructor or per-call argument),
    2. the persona referenced by the active preset in ``config.yaml``,
    3. the first persona on disk (alphabetical by display name).

    When no persona exists yet, ``get_draft`` returns a blank draft and
    ``update_fields`` creates a new persona once the patch supplies a non-empty
    ``name`` (otherwise it raises an actionable error).
    """

    def __init__(
        self,
        repo: AssetRepository,
        persona_id: str | None = None,
    ) -> None:
        self._repo = repo
        self._persona_id = (persona_id or "").strip() or None
        self._lock = threading.Lock()

    @staticmethod
    def _blank_draft() -> dict[str, Any]:
        return normalize_persona_draft({"id": "draft"})

    def _resolve_persona(self, persona_id: str | None = None) -> RolePersona | None:
        target_id = (persona_id or self._persona_id or "").strip()
        if target_id:
            persona = self._repo.get_persona(target_id)
            if persona is None:
                raise ValueError(
                    f"找不到人设「{target_id}」，请检查 persona_id 或在桌面端「人设库」中创建人设。"
                )
            return persona

        config = self._repo.load_config()
        active_preset_id = (config.active_preset_id or "").strip()
        if active_preset_id:
            preset = self._repo.get_preset(active_preset_id)
            if preset is not None:
                persona = self._repo.get_persona(preset.persona_id)
                if persona is not None:
                    return persona

        personas = self._repo.list_personas()
        return personas[0] if personas else None

    def get_draft(self, persona_id: str | None = None) -> dict[str, Any]:
        """Return the editable draft for the resolved persona (or a blank draft)."""
        persona = self._resolve_persona(persona_id)
        if persona is None:
            return self._blank_draft()
        return normalize_persona_draft(persona.model_dump(mode="json"))

    def update_fields(
        self,
        patch: Mapping[str, Any],
        mode: str = "merge",
        persona_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply ``patch`` through the shared engine and persist atomically to disk."""
        with self._lock:
            persona = self._resolve_persona(persona_id)
            base_draft = (
                normalize_persona_draft(persona.model_dump(mode="json"))
                if persona is not None
                else self._blank_draft()
            )
            new_draft, updated_fields = apply_persona_patch(base_draft, patch, mode=mode)
            if persona is None and not new_draft["name"]:
                raise ValueError(
                    "尚未创建任何人设：请先在桌面端「人设库」创建人设，"
                    "或在补丁中提供非空的 name 字段。"
                )

            target_id = (
                persona.id if persona is not None else self._repo.generate_id("persona")
            )
            updated_persona = RolePersona.model_validate(
                {
                    "id": target_id,
                    "name": new_draft["name"],
                    "system_prompt": new_draft["system_prompt"],
                    "traits": new_draft["traits"],
                    "vts_habits": new_draft["vts_habits"],
                    "boundaries": new_draft["boundaries"],
                    "filter_profanity_and_nsfw": new_draft["filter_profanity_and_nsfw"],
                    "is_builtin": persona.is_builtin if persona is not None else False,
                    "mbti": new_draft["mbti"],
                    "thinking_habits": new_draft.get("thinking_habits")
                    if new_draft.get("thinking_habits") is not None
                    else (
                        persona.thinking_habits.model_dump(mode="json")
                        if persona is not None
                        else {}
                    ),
                    "face_params": new_draft.get("face_params")
                    if new_draft.get("face_params") is not None
                    else (
                        persona.face_params.model_dump(mode="json")
                        if persona is not None
                        else {}
                    ),
                    "emotion_durations": new_draft.get("emotion_durations")
                    if new_draft.get("emotion_durations") is not None
                    else (
                        persona.emotion_durations.model_dump(mode="json")
                        if persona is not None
                        else {}
                    ),
                    "catchphrases": new_draft["catchphrases"],
                    "example_dialogues": new_draft["example_dialogues"],
                    "scene_styles": new_draft["scene_styles"],
                    "max_sentence_chars": new_draft["max_sentence_chars"],
                    "topic_pool": new_draft["topic_pool"],
                    "ack_fillers": new_draft["ack_fillers"],
                    "error_fallback_lines": new_draft["error_fallback_lines"],
                }
            )
            if persona is None or updated_fields:
                self._repo.save_persona(updated_persona)
                if persona is None or persona_id is None:
                    self._persona_id = updated_persona.id
                logger.info(
                    "Persisted persona '%s' via MCP (fields: %s)",
                    updated_persona.id,
                    ", ".join(updated_fields) if updated_fields else "created",
                )
            return {
                "ok": True,
                "updated_fields": updated_fields,
                "draft": normalize_persona_draft(updated_persona.model_dump(mode="json")),
            }

    def get_persona_draft(self) -> dict[str, Any]:
        """``PersonaEditProvider`` protocol adapter."""
        return self.get_draft()

    def update_persona_fields(
        self,
        patch: Mapping[str, Any],
        *,
        mode: str = "merge",
    ) -> dict[str, Any]:
        """``PersonaEditProvider`` protocol adapter."""
        return self.update_fields(patch, mode=mode)


__all__ = [
    "MemoryConsolidationBackend",
    "PersonaEditProvider",
    "RepositoryPersonaEditProvider",
    "StubMemoryBackend",
    "StubPersonaEditProvider",
    "StubTTSBackend",
    "StubVTSBackend",
    "TTSBackend",
    "VTSBackend",
]
