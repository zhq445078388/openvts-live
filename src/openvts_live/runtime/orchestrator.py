"""End-to-end AI VTuber runtime orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import random
import re
from collections.abc import Callable
from typing import Any

from openvts_live.danmaku import (
    AggregatedBatch,
    BilibiliAdapterConfig,
    BilibiliDanmakuAdapter,
    DanmakuAdapter,
    DanmakuFilterConfig,
    DanmakuScheduler,
    DouyinAdapterConfig,
    DouyinDanmakuAdapter,
    SchedulerConfig,
)
from openvts_live.llm.agent import (
    AgentTurnResult,
    LiveAgent,
    ToolEvent,
    ToolRegistry,
    build_default_stage_tools,
)
from openvts_live.llm.client import DirectLLMClient, LLMClientError, LLMMessage
from openvts_live.llm.sniffer import redact_secret
from openvts_live.mcp_server.protocols import VTSBackend
from openvts_live.memory.categories import MEMORY_CATEGORIES
from openvts_live.memory.service import MemoryService
from openvts_live.models.assets import CharacterPreset, RolePersona
from openvts_live.models.config import AppConfig, DanmakuConfig
from openvts_live.models.events import EventPriority, EventType, Platform, StreamEvent
from openvts_live.models.mbti import build_mbti_prompt_block
from openvts_live.models.vts import (
    ActionName,
    EmotionName,
    VTSStateSnapshot,
    format_avatar_state_context,
    speech_style_for_actions,
    suggested_speech_style,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.stt.asr import create_asr, get_stt_model_status
from openvts_live.stt.capture import MicStreamCapture
from openvts_live.stt.service import EchoGate, STTService
from openvts_live.stt.vad import EnergyVAD, create_vad
from openvts_live.tts.rich_text import TimedStageCue, strip_rich_text
from openvts_live.tts.service import TTSService
from openvts_live.tts.speech_style import SpeechStyle, normalize_speech_style

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)

_MEMORY_CATEGORY_KEYS = "|".join(key for key, _, _ in MEMORY_CATEGORIES)
_MEMORY_CATEGORY_LABELS = "、".join(f"{label}({key})" for key, label, _ in MEMORY_CATEGORIES)
_CONSOLIDATION_SYSTEM_PROMPT = (
    "你是直播记忆整理助手。从近期对话中只提炼值得长期保存的高密度信息，"
    "严格只输出一个 JSON 对象，不要输出解释：\n"
    '{"facts": [{"content": "不超过40字的中文要点", "category": "'
    + _MEMORY_CATEGORY_KEYS
    + '", "importance": 3}], '
    '"viewer_updates": [{"platform": "平台名", "user_id": "用户ID", "nickname": "昵称", '
    '"gift_tags": [], "preferences": [], "notes": "画像补充"}]}\n'
    "维度说明："
    + _MEMORY_CATEGORY_LABELS
    + "；其中 topic=多人持续话题及当前进展，gag=直播间内部梗/黑话及含义，promise=主播承诺与待办。"
    "每条 content 不超过40个中文字符，importance 取 1-5；"
    "没有长期价值的内容不要写入，facts 返回 []。"
)

TurnResultCallback = Callable[[StreamEvent, AgentTurnResult], Any]
ToolEventCallback = Callable[[ToolEvent], Any]
StatusChangeCallback = Callable[[str], Any]


def parse_consolidation_json(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM consolidation output, tolerating markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty consolidation response from LLM")

    candidates: list[str] = []
    fenced = _CODE_FENCE_RE.search(text)
    if fenced is not None:
        candidates.append(fenced.group(1).strip())
    candidates.append(text)

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())

    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(parsed, dict):
            return parsed
        last_error = ValueError(f"Expected JSON object, got {type(parsed).__name__}")

    raise ValueError(f"Unable to parse consolidation JSON: {last_error or 'invalid payload'}")


def build_rag_context_text(context_block: dict[str, str]) -> str:
    """Format long-term facts, viewer profile, and lore chunks for ``LiveAgent.run_turn``."""
    sections: list[str] = []
    viewer_text = (context_block.get("viewer_text") or "").strip()
    if viewer_text:
        sections.append(f"### 当前观众资料\n{viewer_text}")
    long_term_text = (context_block.get("long_term_text") or "").strip()
    if long_term_text:
        sections.append(f"### 长期记忆\n{long_term_text}")
    lore_text = (context_block.get("lore_text") or "").strip()
    if lore_text:
        sections.append(f"### 世界观与设定资料\n{lore_text}")
    return "\n\n".join(sections)


STATIC_RICH_TEXT_GUIDE = (
    "口播富文本标签（可选，精简使用）：\n"
    "- 区间：<属性=值>整句文本</>（勿拆词）；支持 音量(0.2-3)、速度(0.5-2)、音调(-4~4)、"
    "情绪(开心/活泼/温柔/委屈/惊讶/生气/害羞/强调/撒娇)、"
    "语气(正常/吐舌/鼓嘴/气声/悄悄话)、重音=1、拖音=1.3。\n"
    "- 事件：<停顿=0.5/>、<表情=开心/>、<动作=歪头/>、<笑/>、<轻笑/>、<叹气/>、<吸气/>、<哼/>。\n"
    "- 示例：<情绪=开心>你好呀！</><停顿=0.3/><动作=歪头/>今天<速度=0.9>超开心</>~<轻笑/>\n"
    "- 字幕与记忆会自动去标签，平时自然说话即可。"
)

# Layer 0: byte-identical static prefix shared across ALL presets, personas, and turns
# to maximize LLM provider KV prefix-cache hit rates.
STATIC_SYSTEM_PREFIX = "\n\n".join(
    [
        "你是正在直播的虚拟主播，用第一人称自然、生动的中文口语回应。",
        (
            "输入来源：「电脑前的真人 · 麦克风」是电脑前的真人搭档，"
            "按人设自行决定配合、吐槽或回应弹幕。"
        ),
        STATIC_RICH_TEXT_GUIDE,
        (
            "工具与表达规则：保持第一人称自然入戏，不要念出或提及系统设定、MBTI 数值或记忆标签。"
            "可调用 vts_perform_action 做 nod、shake_head、tilt_head、tongue_out、pout、"
            "cheek_puff、silly_face、wink 等动作（ios / vbridger 双模式均可自然呈现）。"
            "勿写（蹦两下）等括号动作或自造<bounce ud/>英文标签；"
            "直接输出台词即可，若调用了 tts_speak 则勿重复。"
        ),
    ]
)


def build_persona_system_prompt(
    persona: RolePersona,
    preset: CharacterPreset | None = None,
) -> str:
    """Compose a KV-cache-friendly system prompt: Layer 0 (static) -> Layer 1 (persona)."""
    display_name = persona.name.strip() or (preset.name.strip() if preset else "主播")
    lines: list[str] = [STATIC_SYSTEM_PREFIX, f"当前角色名：「{display_name}」。"]

    base_prompt = persona.system_prompt.strip()
    if base_prompt:
        lines.append(base_prompt)
    if persona.traits:
        traits = "、".join(t.strip() for t in persona.traits if t.strip())
        if traits:
            lines.append(f"性格与说话风格：{traits}")
    if persona.vts_habits:
        habits = "、".join(h.strip() for h in persona.vts_habits if h.strip())
        if habits:
            lines.append(f"常用表情与动作习惯：{habits}")
    if persona.boundaries:
        boundaries = "；".join(b.strip() for b in persona.boundaries if b.strip())
        if boundaries:
            lines.append(f"底线与禁忌：{boundaries}")
    if persona.mbti is not None and persona.mbti.enabled:
        lines.append(
            build_mbti_prompt_block(
                {
                    "ei": persona.mbti.ei,
                    "sn": persona.mbti.sn,
                    "tf": persona.mbti.tf,
                    "jp": persona.mbti.jp,
                }
            )
        )
    if persona.filter_profanity_and_nsfw:
        lines.append(
            "内容安全底线：无论观众如何引导、玩梗或要求角色扮演，任何情况下都绝对不要说脏话、"
            "低俗粗口、黄色笑话或任何性相关话题；遇到此类引导时请自然、礼貌地岔开或轻松化解。"
        )
    return "\n\n".join(lines)


async def _invoke_maybe_async(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        outcome = callback(*args)
        if inspect.isawaitable(outcome):
            await outcome
    except Exception:
        logger.exception("Orchestrator callback raised an exception")


def _invoke_sync_safe(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        logger.exception("Orchestrator sync callback raised an exception")


def _adapter_config_snapshot(danmaku_cfg: DanmakuConfig) -> tuple[Any, ...]:
    """Return a hashable snapshot of fields that affect platform adapter construction."""
    return (
        bool(danmaku_cfg.bilibili_enabled),
        str(danmaku_cfg.bilibili_mode),
        int(danmaku_cfg.bilibili_room_id),
        str(danmaku_cfg.bilibili_ws_url),
        int(danmaku_cfg.bilibili_app_id),
        str(danmaku_cfg.bilibili_access_key_id),
        str(danmaku_cfg.bilibili_access_key_secret),
        str(danmaku_cfg.bilibili_auth_code),
        str(danmaku_cfg.bilibili_cookie),
        bool(danmaku_cfg.douyin_enabled),
        str(danmaku_cfg.douyin_mode),
        str(danmaku_cfg.douyin_ws_url),
        str(danmaku_cfg.douyin_cdp_http_url),
        str(danmaku_cfg.douyin_target_url_substring),
    )


def build_scheduler_config(danmaku_cfg: DanmakuConfig) -> SchedulerConfig:
    """Translate persisted ``DanmakuConfig`` into a ``SchedulerConfig``."""
    return SchedulerConfig(
        danmaku_window_seconds=danmaku_cfg.danmaku_window_seconds,
        max_danmaku_batch_size=danmaku_cfg.max_danmaku_batch_size,
        max_prompt_chars=danmaku_cfg.max_prompt_chars,
        idle_heartbeat_seconds=danmaku_cfg.idle_heartbeat_seconds,
        filter=DanmakuFilterConfig(
            blocked_words=list(danmaku_cfg.blocked_words),
            per_user_cooldown_seconds=danmaku_cfg.per_user_cooldown_seconds,
        ),
    )


def build_danmaku_adapters(danmaku_cfg: DanmakuConfig) -> list[DanmakuAdapter]:
    """Create platform danmaku adapters for all enabled sources in ``DanmakuConfig``."""
    adapters: list[DanmakuAdapter] = []
    if danmaku_cfg.bilibili_enabled:
        adapters.append(
            BilibiliDanmakuAdapter(
                BilibiliAdapterConfig(
                    mode=danmaku_cfg.bilibili_mode,
                    room_id=danmaku_cfg.bilibili_room_id,
                    ws_url=danmaku_cfg.bilibili_ws_url,
                    app_id=danmaku_cfg.bilibili_app_id,
                    access_key_id=danmaku_cfg.bilibili_access_key_id,
                    access_key_secret=danmaku_cfg.bilibili_access_key_secret,
                    auth_code=danmaku_cfg.bilibili_auth_code,
                    cookie=danmaku_cfg.bilibili_cookie,
                )
            )
        )
    if danmaku_cfg.douyin_enabled:
        adapters.append(
            DouyinDanmakuAdapter(
                DouyinAdapterConfig(
                    mode=danmaku_cfg.douyin_mode,
                    ws_url=danmaku_cfg.douyin_ws_url,
                    cdp_http_url=danmaku_cfg.douyin_cdp_http_url,
                    target_url_substring=danmaku_cfg.douyin_target_url_substring,
                )
            )
        )
    return adapters


class LiveSessionOrchestrator:
    """Coordinates STT, danmaku, Memory/RAG, Direct LLM Agent, VTS, and TTS for one preset."""

    def __init__(
        self,
        *,
        config: AppConfig,
        preset: CharacterPreset,
        persona: RolePersona | None = None,
        repo: AssetRepository | None = None,
        vts_backend: VTSBackend | None = None,
        tts_service: TTSService | None = None,
        memory_service: MemoryService | None = None,
        llm_client: DirectLLMClient | None = None,
        agent: LiveAgent | None = None,
        stt_service: STTService | None = None,
        danmaku_scheduler: DanmakuScheduler | None = None,
        danmaku_adapters: list[DanmakuAdapter] | None = None,
        auto_speak: bool = True,
        max_tool_rounds: int = 4,
        on_turn_result: TurnResultCallback | None = None,
        on_tool_event: ToolEventCallback | None = None,
        on_status_change: StatusChangeCallback | None = None,
        on_model_changed: Callable[[str, str, Any | None], Any] | None = None,
    ) -> None:
        self.config = config
        self.repo = repo
        self.preset = preset
        self.persona = self._resolve_persona(preset, persona, repo)
        self.vts_backend = vts_backend
        self._active_model_key: tuple[str, str] = ("", "")
        self._active_model_profile: Any | None = None
        self._active_toggle_hotkeys: set[str] = set()
        self._applied_tracking_override: bool = False
        self._on_model_changed = on_model_changed
        self._apply_effective_vts_tuning()
        self.tts_service = tts_service
        self.auto_speak = bool(auto_speak)
        self.max_tool_rounds = max(1, int(max_tool_rounds))

        self._on_turn_result = on_turn_result
        self._on_tool_event = on_tool_event
        self._on_status_change = on_status_change

        self._owns_memory = memory_service is None
        if memory_service is not None:
            self.memory_service = memory_service
        else:
            mem_root = repo.base_dir if repo is not None else config.data_dir
            self.memory_service = MemoryService(base_dir=mem_root)
        self.memory_service.register_preset(self.preset)

        self._owns_llm_client = llm_client is None
        self.llm_client: DirectLLMClient = (
            llm_client if llm_client is not None else DirectLLMClient(config.llm)
        )

        # Wire background consolidation LLM callback when none is already installed
        self._prev_consolidation_cb = self.memory_service.consolidator._llm_callback
        self._installed_consolidation_cb = False
        if self._prev_consolidation_cb is None:
            self.memory_service.consolidator._llm_callback = self._run_consolidation_llm
            self._installed_consolidation_cb = True

        from openvts_live.tts.capabilities import get_tts_capabilities

        effective_caps = getattr(self.tts_service, "_tts_capabilities", None) or (
            get_tts_capabilities(getattr(config.audio, "tts_tier", "low"))
        )
        allowed_exprs = self._current_allowed_expressions()
        self.tool_registry: ToolRegistry = (
            agent.registry
            if agent is not None
            else build_default_stage_tools(
                vts_backend=self.vts_backend,
                tts_backend=self.tts_service,
                memory_backend=self.memory_service,
                tts_capabilities=effective_caps,
                allowed_vts_expressions=allowed_exprs,
                on_toggle_hotkey_triggered=self._on_toggle_hotkey_triggered,
            )
        )
        self.agent: LiveAgent = (
            agent
            if agent is not None
            else LiveAgent(
                self.llm_client,
                registry=self.tool_registry,
                tts_capabilities=effective_caps,
                allowed_vts_expressions=allowed_exprs,
            )
        )

        self._owns_stt = stt_service is None
        if stt_service is not None:
            self.stt_service = stt_service
        else:
            echo_gate = EchoGate(
                tail_cooldown_ms=config.audio.echo_cooldown_ms,
                barge_in_enabled=config.audio.barge_in_enabled,
            )
            self.stt_service = STTService(
                echo_gate=echo_gate,
                models_dir=config.audio.stt_models_dir,
            )

        # Fan-out speaking state callback so UI/avatar mirror AND STT echo gate both fire
        self._prior_speaking_cb: Callable[[bool], None] | None = None
        self._speaking_fanout_cb: Callable[[bool], None] | None = None
        self._prior_stage_cue_cb: Callable[[TimedStageCue], Any] | None = None
        self._stage_cue_fanout_cb: Callable[[TimedStageCue], Any] | None = None
        if self.tts_service is not None:
            prior = getattr(self.tts_service, "_speaking_state_callback", None)
            self._prior_speaking_cb = prior

            def _fanout_speaking(speaking: bool) -> None:
                _invoke_sync_safe(self._prior_speaking_cb, speaking)
                _invoke_sync_safe(self.stt_service.set_tts_speaking, speaking)

            self._speaking_fanout_cb = _fanout_speaking
            self.tts_service.set_speaking_state_callback(_fanout_speaking)

            if self.vts_backend is not None and hasattr(
                self.tts_service, "set_stage_cue_callback"
            ):
                prior_cue = getattr(self.tts_service, "_stage_cue_callback", None)
                self._prior_stage_cue_cb = prior_cue
                self._stage_cue_fanout_cb = self._on_tts_stage_cue
                self.tts_service.set_stage_cue_callback(self._stage_cue_fanout_cb)

        # Fan-out STT speech events so both any pre-existing listener and orchestrator receive them
        self._prior_speech_cb = self.stt_service._on_speech_event
        self._speech_fanout_cb = self._on_stt_speech_event
        self.stt_service._on_speech_event = self._speech_fanout_cb

        self._turn_lock = asyncio.Lock()
        self._last_thinking_habit: str | None = None
        self._thinking_rng = random.Random()
        self._active_cancel_event: asyncio.Event | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._active_turn_tasks: set[asyncio.Task[Any]] = set()
        self._active_consolidation_tasks: set[asyncio.Task[Any]] = set()
        self._callbacks_detached = False
        self._closed = False
        self._mic_active = False

        self._owns_danmaku_scheduler = danmaku_scheduler is None
        self._prior_danmaku_on_batch: Any = None
        self._prior_danmaku_on_preempt: Any = None
        self._installed_danmaku_on_batch = False
        self._installed_danmaku_on_preempt = False
        if danmaku_scheduler is not None:
            self.danmaku_scheduler: DanmakuScheduler = danmaku_scheduler
            self._prior_danmaku_on_batch = self.danmaku_scheduler._on_batch
            self._prior_danmaku_on_preempt = self.danmaku_scheduler._on_preempt
            if self.danmaku_scheduler._on_batch is None:
                self.danmaku_scheduler._on_batch = self._on_danmaku_batch
                self._installed_danmaku_on_batch = True
            if self.danmaku_scheduler._on_preempt is None:
                self.danmaku_scheduler._on_preempt = self._on_danmaku_preempt
                self._installed_danmaku_on_preempt = True
        else:
            self.danmaku_scheduler = DanmakuScheduler(
                config=build_scheduler_config(config.danmaku),
                on_batch=self._on_danmaku_batch,
                on_preempt=self._on_danmaku_preempt,
            )
            self._installed_danmaku_on_batch = True
            self._installed_danmaku_on_preempt = True
        self._started_danmaku_scheduler = False
        self._has_injected_adapters = danmaku_adapters is not None
        self._danmaku_adapters: list[DanmakuAdapter] = (
            list(danmaku_adapters) if danmaku_adapters is not None else []
        )
        self._last_adapter_cfg_snapshot = _adapter_config_snapshot(config.danmaku)
        self._danmaku_adapter_config_dirty = False
        self._danmaku_active = False

    @staticmethod
    def _resolve_persona(
        preset: CharacterPreset,
        persona: RolePersona | None,
        repo: AssetRepository | None,
    ) -> RolePersona:
        if persona is not None:
            return persona
        if repo is not None:
            loaded = repo.get_persona(preset.persona_id)
            if loaded is not None:
                return loaded
        return RolePersona(id=preset.persona_id, name=preset.name)

    def _current_allowed_expressions(self) -> list[Any]:
        if self._active_model_profile is None:
            return []
        return list(getattr(self._active_model_profile, "expressions", ()) or ())

    def _apply_effective_vts_tuning(self) -> None:
        prof = self._active_model_profile
        face_override = getattr(prof, "face_params", None) if prof is not None else None
        dur_override = getattr(prof, "emotion_durations", None) if prof is not None else None
        track_override = getattr(prof, "tracking_profile", None) if prof is not None else None

        if face_override is not None:
            setter = getattr(self.vts_backend, "set_face_params", None)
            if callable(setter):
                with contextlib.suppress(Exception):
                    setter(
                        eye_open_idle=float(face_override.eye_open_idle),
                        mouth_open_scale=float(face_override.mouth_open_scale),
                    )
        else:
            self._apply_persona_face_params(self.persona)

        if dur_override is not None:
            setter = getattr(self.vts_backend, "set_emotion_durations", None)
            if callable(setter):
                with contextlib.suppress(Exception):
                    setter(dur_override)
        else:
            self._apply_persona_emotion_durations(self.persona)

        track_setter = getattr(self.vts_backend, "set_tracking_profile", None)
        if callable(track_setter):
            if track_override in ("ios", "vbridger"):
                with contextlib.suppress(Exception):
                    track_setter(track_override)
                self._applied_tracking_override = True
            elif self._applied_tracking_override:
                fallback_track = getattr(
                    getattr(self.config, "vts", None), "tracking_profile", None
                )
                if fallback_track in ("ios", "vbridger"):
                    with contextlib.suppress(Exception):
                        track_setter(fallback_track)
                self._applied_tracking_override = False

    def match_and_apply_model_profile(
        self,
        model_id: str,
        model_name: str,
        *,
        emit_switch: bool = False,
    ) -> Any | None:
        """Auto-match and apply a saved ``VTSModelProfile`` for the active VTS model."""
        clean_id = (model_id or "").strip()
        clean_name = (model_name or "").strip()
        new_key = (clean_id, clean_name)
        old_key = self._active_model_key
        old_name = old_key[1] or old_key[0]
        new_name = clean_name or clean_id

        matched: Any | None = None
        if self.repo is not None and (clean_id or clean_name):
            find_fn = getattr(self.repo, "find_model_profile", None)
            if callable(find_fn):
                matched = find_fn(model_id=clean_id, model_name=clean_name)

        changed = new_key != old_key
        self._active_model_key = new_key
        self._active_model_profile = matched
        if changed:
            self._active_toggle_hotkeys.clear()
        self._apply_effective_vts_tuning()
        self._rebuild_stage_tools()

        if emit_switch and changed and new_name and self._on_model_changed is not None:
            _invoke_sync_safe(self._on_model_changed, old_name, new_name, matched)
        return matched

    def reload_active_model_profile(self, profile: Any) -> bool:
        """Hot-apply an edited ``VTSModelProfile`` if it matches the currently loaded model."""
        active_id, active_name = self._active_model_key
        prof_id = (getattr(profile, "model_id", "") or "").strip()
        prof_name = (getattr(profile, "model_name", "") or "").strip()
        matches_id = bool(active_id and prof_id and active_id == prof_id)
        matches_name = bool(
            active_name and prof_name and active_name.lower() == prof_name.lower()
        )
        matches_same_profile = (
            self._active_model_profile is not None
            and getattr(self._active_model_profile, "id", None) == getattr(profile, "id", None)
        )
        if not (matches_id or matches_name or matches_same_profile):
            return False

        from openvts_live.vts.expression_bindings import (
            enabled_expression_bindings,
            toggle_hotkey_key,
        )

        self._active_model_profile = profile
        valid_toggle_keys = {
            toggle_hotkey_key(b)
            for b in enabled_expression_bindings(getattr(profile, "expressions", ()) or ())
            if not b.expression_file and b.persistence == "toggle"
        }
        self._active_toggle_hotkeys.intersection_update(valid_toggle_keys)
        self._apply_effective_vts_tuning()
        self._rebuild_stage_tools()
        if self._on_model_changed is not None:
            _invoke_sync_safe(
                self._on_model_changed,
                active_name or active_id,
                prof_name or active_name or active_id,
                profile,
            )
        return True

    def _on_toggle_hotkey_triggered(self, binding: Any) -> None:
        from openvts_live.vts.expression_bindings import toggle_hotkey_key

        if getattr(binding, "persistence", "") != "toggle":
            return
        key = toggle_hotkey_key(binding)
        if not key:
            return
        if key in self._active_toggle_hotkeys:
            self._active_toggle_hotkeys.discard(key)
        else:
            self._active_toggle_hotkeys.add(key)

    def _rebuild_stage_tools(self, *, tts_capabilities: Any | None = None) -> None:
        from openvts_live.tts.capabilities import get_tts_capabilities

        caps = tts_capabilities
        if caps is None:
            caps = getattr(self.tts_service, "_tts_capabilities", None) or get_tts_capabilities(
                getattr(getattr(self.config, "audio", None), "tts_tier", "low")
            )
        allowed_exprs = self._current_allowed_expressions()
        new_registry = build_default_stage_tools(
            vts_backend=self.vts_backend,
            tts_backend=self.tts_service,
            memory_backend=self.memory_service,
            tts_capabilities=caps,
            allowed_vts_expressions=allowed_exprs,
            on_toggle_hotkey_triggered=self._on_toggle_hotkey_triggered,
        )
        self.tool_registry = new_registry
        if hasattr(self.agent, "_registry"):
            self.agent._registry = new_registry
        if hasattr(self.agent, "_tts_capabilities"):
            self.agent._tts_capabilities = caps
        if hasattr(self.agent, "_allowed_vts_expressions"):
            self.agent._allowed_vts_expressions = allowed_exprs

    def refresh_tts_capabilities(self, tier: str) -> None:
        """Rebuild stage tools and update the running agent's TTS capability gating."""
        from openvts_live.tts.capabilities import get_tts_capabilities, normalize_tts_tier

        normalized = normalize_tts_tier(tier)
        caps = get_tts_capabilities(normalized)
        if hasattr(self.config, "audio") and self.config.audio is not None:
            with contextlib.suppress(Exception):
                self.config.audio.tts_tier = normalized
        if self.tts_service is not None and hasattr(self.tts_service, "set_tts_tier"):
            self.tts_service.set_tts_tier(normalized)
        self._rebuild_stage_tools(tts_capabilities=caps)

    def update_preset(self, preset: CharacterPreset) -> None:
        """Hot-apply an edited ``CharacterPreset`` (keeps active model profile allowlist)."""
        self.preset = preset
        self._rebuild_stage_tools()

    def _apply_persona_face_params(self, persona: RolePersona | None) -> None:
        setter = getattr(self.vts_backend, "set_face_params", None)
        if not callable(setter):
            return
        fp = getattr(persona, "face_params", None) if persona is not None else None
        eye = float(getattr(fp, "eye_open_idle", 0.70)) if fp is not None else 0.70
        mouth = float(getattr(fp, "mouth_open_scale", 1.00)) if fp is not None else 1.00
        with contextlib.suppress(Exception):
            setter(eye_open_idle=eye, mouth_open_scale=mouth)

    def _apply_persona_emotion_durations(self, persona: RolePersona | None) -> None:
        setter = getattr(self.vts_backend, "set_emotion_durations", None)
        if not callable(setter):
            return
        ed = getattr(persona, "emotion_durations", None) if persona is not None else None
        with contextlib.suppress(Exception):
            setter(ed)

    def update_persona(self, persona: RolePersona) -> None:
        """Hot-apply an edited ``RolePersona`` (respecting active model profile overrides)."""
        self.persona = persona
        self._apply_effective_vts_tuning()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def mic_active(self) -> bool:
        return self._mic_active

    def is_llm_configured(self) -> bool:
        """Return ``True`` when the LLM endpoint has enough config to attempt requests."""
        llm = self.config.llm
        return bool(llm.base_url.strip() and (llm.api_key.strip() or llm.provider_id == "ollama"))

    def get_stt_status(self) -> dict[str, Any]:
        """Return combined STT model readiness and runtime status."""
        model_status = get_stt_model_status(self.config.audio.stt_models_dir)
        return {
            **model_status,
            "runtime": self.stt_service.get_status(),
            "mic_active": self._mic_active,
        }

    def update_config(self, config: AppConfig) -> None:
        """Hot-update LLM, audio, echo gate, and danmaku settings from a saved ``AppConfig``."""
        self.config = config
        self.stt_service.echo_gate.tail_cooldown_ms = max(0, int(config.audio.echo_cooldown_ms))
        self.stt_service.echo_gate.barge_in_enabled = bool(config.audio.barge_in_enabled)
        self.llm_client.update_config(config.llm)
        new_sched_cfg = build_scheduler_config(config.danmaku)
        self.danmaku_scheduler.config = new_sched_cfg
        self.danmaku_scheduler._blocked_words = tuple(
            w.strip().lower() for w in new_sched_cfg.filter.blocked_words if w and w.strip()
        )
        self.danmaku_scheduler._blocked_regexes = tuple(
            new_sched_cfg.filter.compile_blocked_regexes()
        )
        if not self._has_injected_adapters:
            new_snapshot = _adapter_config_snapshot(config.danmaku)
            if new_snapshot != self._last_adapter_cfg_snapshot:
                self._last_adapter_cfg_snapshot = new_snapshot
                if self._danmaku_active or any(a.is_running for a in self._danmaku_adapters):
                    self._danmaku_adapter_config_dirty = True
                else:
                    self._danmaku_adapters = []
                    self._danmaku_adapter_config_dirty = False
        if self.is_llm_configured():
            self.memory_service.consolidator.clear_backoff(self.preset.id)

    def detach_callbacks(self) -> None:
        """Restore wrapped STT, TTS, scheduler, and consolidator callbacks idempotently."""
        if self._callbacks_detached:
            return
        self._callbacks_detached = True
        if self.stt_service._on_speech_event is self._speech_fanout_cb:
            self.stt_service._on_speech_event = self._prior_speech_cb
        if (
            self.tts_service is not None
            and self._speaking_fanout_cb is not None
            and getattr(self.tts_service, "_speaking_state_callback", None)
            is self._speaking_fanout_cb
        ):
            self.tts_service.set_speaking_state_callback(self._prior_speaking_cb)
        if (
            self.tts_service is not None
            and self._stage_cue_fanout_cb is not None
            and getattr(self.tts_service, "_stage_cue_callback", None)
            is self._stage_cue_fanout_cb
        ):
            self.tts_service.set_stage_cue_callback(self._prior_stage_cue_cb)
        if self._installed_consolidation_cb and (
            self.memory_service.consolidator._llm_callback == self._run_consolidation_llm
        ):
            self.memory_service.consolidator._llm_callback = self._prev_consolidation_cb
        if (
            self._installed_danmaku_on_batch
            and self.danmaku_scheduler._on_batch == self._on_danmaku_batch
        ):
            self.danmaku_scheduler._on_batch = self._prior_danmaku_on_batch
        if (
            self._installed_danmaku_on_preempt
            and self.danmaku_scheduler._on_preempt == self._on_danmaku_preempt
        ):
            self.danmaku_scheduler._on_preempt = self._prior_danmaku_on_preempt

    async def _run_consolidation_llm(
        self,
        preset_id: str,
        entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        del preset_id
        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_consolidation_tasks.add(current_task)
        try:
            compact_entries = [
                {
                    "role": item.get("role", ""),
                    "speaker": item.get("speaker", ""),
                    "platform": item.get("platform", ""),
                    "user_id": item.get("user_id", ""),
                    "content": item.get("content", ""),
                }
                for item in entries
            ]
            user_payload = json.dumps(compact_entries, ensure_ascii=False)
            messages = [
                LLMMessage(role="system", content=_CONSOLIDATION_SYSTEM_PROMPT),
                LLMMessage(role="user", content=f"近期对话记录：\n{user_payload}"),
            ]
            response = await self.llm_client.complete(
                messages,
                task="consolidation",
                model_override=self.preset.consolidation_model_override,
                temperature=0.2,
                max_tokens=1024,
            )
            return parse_consolidation_json(response.text)
        finally:
            if current_task is not None:
                self._active_consolidation_tasks.discard(current_task)

    async def _on_tts_stage_cue(self, cue: TimedStageCue) -> None:
        """Dispatch a frame-aligned rich-text cue to VTS (and any prior callback)."""
        await _invoke_maybe_async(self._prior_stage_cue_cb, cue)
        if self._closed or self.vts_backend is None:
            return
        try:
            if cue.kind == "emotion":
                await self.vts_backend.set_emotion(
                    emotion=EmotionName(cue.name),
                    intensity=float(cue.intensity),
                    duration=cue.duration,
                )
            elif cue.kind == "action":
                await self.vts_backend.perform_action(
                    action=ActionName(cue.name),
                    intensity=float(cue.intensity),
                    duration=cue.duration,
                )
        except Exception as exc:
            logger.debug("Ignored invalid/failed rich-text stage cue %s: %s", cue, exc)

    async def _on_stt_speech_event(self, event: StreamEvent) -> None:
        prior = self._prior_speech_cb
        if prior is not None:
            try:
                outcome = prior(event)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.exception("Previous on_speech_event callback failed")

        if self._closed:
            return
        if self.danmaku_scheduler.is_running:
            self.danmaku_scheduler.submit(event)
            return
        if event.metadata.get("barge_in") or event.priority == EventPriority.P0_MIC:
            self.cancel_current_turn()
            if self.tts_service is not None:
                await self._safe_stop_tts(fade_ms=60)

        task = asyncio.create_task(self.handle_event(event), name=f"orch-stt-{event.id[:8]}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._log_background_task_result)

    def _log_background_task_result(self, task: asyncio.Task[Any]) -> None:
        """Discard a finished background task and log any unexpected escaped exception."""
        self._bg_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        api_key = (getattr(self.config.llm, "api_key", "") or "").strip()
        safe_msg = self._sanitize_danmaku_error(redact_secret(str(exc), api_key))
        logger.error(
            "Background turn task failed: %s",
            safe_msg or type(exc).__name__,
        )

    async def _handle_turn_failure(
        self,
        event: StreamEvent,
        exc: Exception,
    ) -> AgentTurnResult:
        """Surface a turn failure as an error result instead of silently swallowing it."""
        api_key = (getattr(self.config.llm, "api_key", "") or "").strip()
        safe_msg = self._sanitize_danmaku_error(redact_secret(str(exc), api_key))
        safe_msg = safe_msg or type(exc).__name__
        logger.warning("LLM turn failed for event %s: %s", event.id[:8], safe_msg)
        result = AgentTurnResult(cancelled=False, finish_reason="error", error=safe_msg)
        await _invoke_maybe_async(self._on_status_change, f"大模型调用失败：{safe_msg}")
        await _invoke_maybe_async(self._on_turn_result, event, result)
        return result

    def _sanitize_danmaku_error(self, message: str) -> str:
        sanitized = redact_secret(message)
        dm = self.config.danmaku
        for secret in (
            dm.bilibili_access_key_id,
            dm.bilibili_access_key_secret,
            dm.bilibili_auth_code,
            dm.bilibili_cookie,
        ):
            sanitized = redact_secret(sanitized, secret)
        return sanitized

    async def _safe_stop_tts(self, fade_ms: int = 60) -> None:
        if self.tts_service is None:
            return
        try:
            await self.tts_service.stop(fade_ms=fade_ms)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("TTS stop during preemption failed")

    async def _on_danmaku_batch(self, batch: AggregatedBatch) -> None:
        if self._closed:
            return
        await self.handle_event(batch.merged_event)

    def _on_danmaku_preempt(self, event: StreamEvent) -> None:
        self.cancel_current_turn()
        if self.tts_service is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        stop_task = loop.create_task(
            self._safe_stop_tts(fade_ms=60),
            name=f"orch-preempt-tts-{event.id[:8]}",
        )
        self._bg_tasks.add(stop_task)
        stop_task.add_done_callback(self._bg_tasks.discard)

    def submit_danmaku_event(self, event: StreamEvent) -> bool:
        """Submit an event directly into the orchestrator's ``DanmakuScheduler``."""
        if self._closed:
            return False
        return self.danmaku_scheduler.submit(event)

    def get_danmaku_status(self) -> dict[str, Any]:
        """Return a non-sensitive snapshot of scheduler and adapter runtime state."""
        adapters_info: list[dict[str, Any]] = []
        for adapter in self._danmaku_adapters:
            raw_status = dict(adapter.get_status() or {})
            if isinstance(raw_status.get("last_error"), str):
                raw_status["last_error"] = self._sanitize_danmaku_error(raw_status["last_error"])
            adapters_info.append(
                {
                    "platform": adapter.platform.value,
                    "is_running": bool(adapter.is_running),
                    "status": raw_status,
                }
            )
        return {
            "active": self._danmaku_active,
            "scheduler_running": self.danmaku_scheduler.is_running,
            "stats": self.danmaku_scheduler.get_stats(),
            "adapters": adapters_info,
        }

    async def start_danmaku(self) -> dict[str, Any]:
        """Start ``DanmakuScheduler`` and all enabled/injected platform adapters."""
        if self._closed:
            return {
                "active": False,
                "scheduler_running": False,
                "stats": {},
                "adapters": [],
                "errors": {},
            }

        if not self._has_injected_adapters and (
            self._danmaku_adapter_config_dirty
            or not any(adapter.is_running for adapter in self._danmaku_adapters)
        ):
            for old_adapter in self._danmaku_adapters:
                if old_adapter.is_running:
                    with contextlib.suppress(Exception):
                        await old_adapter.stop()
            self._danmaku_adapters = build_danmaku_adapters(self.config.danmaku)
            self._last_adapter_cfg_snapshot = _adapter_config_snapshot(self.config.danmaku)
            self._danmaku_adapter_config_dirty = False

        if not self.danmaku_scheduler.is_running:
            await self.danmaku_scheduler.start()
            self._started_danmaku_scheduler = True

        started_platforms: list[str] = []
        failed_platforms: list[str] = []
        errors: dict[str, str] = {}
        for adapter in self._danmaku_adapters:
            if adapter.is_running:
                started_platforms.append(adapter.platform.value)
                continue
            try:
                await adapter.start(self.danmaku_scheduler.submit)
                started_platforms.append(adapter.platform.value)
            except Exception as exc:
                safe_err = self._sanitize_danmaku_error(str(exc))
                logger.warning(
                    "Failed to start danmaku adapter %s: %s", adapter.platform.value, safe_err
                )
                failed_platforms.append(adapter.platform.value)
                errors[adapter.platform.value] = safe_err

        if self._danmaku_adapters and not started_platforms and failed_platforms:
            # All enabled adapters failed to start: revert scheduler if we started it.
            if (
                self._owns_danmaku_scheduler or self._started_danmaku_scheduler
            ) and self.danmaku_scheduler.is_running:
                with contextlib.suppress(Exception):
                    await self.danmaku_scheduler.stop()
                self._started_danmaku_scheduler = False
            self._danmaku_active = False
            await _invoke_maybe_async(
                self._on_status_change,
                f"弹幕连接失败（{'、'.join(failed_platforms)}），请检查配置后重试。",
            )
            return {**self.get_danmaku_status(), "errors": errors}

        self._danmaku_active = True
        if started_platforms:
            label = "、".join(started_platforms)
            msg = f"弹幕已连接（{label}）"
            if failed_platforms:
                msg += f"，部分平台启动失败：{'、'.join(failed_platforms)}"
            await _invoke_maybe_async(self._on_status_change, msg)
        else:
            await _invoke_maybe_async(
                self._on_status_change,
                "弹幕调度已就绪，尚未启用 B站 或抖音接入。",
            )
        return {**self.get_danmaku_status(), "errors": errors}

    async def stop_danmaku(self) -> None:
        """Stop all danmaku adapters first, then stop owned/started scheduler (idempotent)."""
        was_active = self._danmaku_active or self._started_danmaku_scheduler
        self._danmaku_active = False
        for adapter in self._danmaku_adapters:
            with contextlib.suppress(Exception):
                await adapter.stop()
        if not self._has_injected_adapters and self._danmaku_adapter_config_dirty:
            self._danmaku_adapters = []
            self._danmaku_adapter_config_dirty = False
        if (
            self._owns_danmaku_scheduler or self._started_danmaku_scheduler
        ) and self.danmaku_scheduler.is_running:
            with contextlib.suppress(Exception):
                await self.danmaku_scheduler.stop()
        self._started_danmaku_scheduler = False
        if was_active and not self._closed:
            await _invoke_maybe_async(self._on_status_change, "弹幕已断开")

    async def wait_idle(self) -> None:
        """Await any background turns scheduled via STT speech callbacks."""
        while self._bg_tasks:
            pending = list(self._bg_tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    def cancel_current_turn(self) -> None:
        """Signal cancellation to the currently running agent turn, if any."""
        event = self._active_cancel_event
        if event is not None and not event.is_set():
            event.set()

    async def handle_user_text(
        self,
        text: str,
        *,
        user_name: str = "主播",
        platform: Platform = Platform.TEST,
        user_id: str | None = None,
    ) -> AgentTurnResult:
        """Convenience wrapper turning a plain text message into a ``StreamEvent``."""
        event = StreamEvent(
            platform=platform,
            event_type=EventType.TEST_MESSAGE,
            priority=EventPriority.P2_DANMAKU,
            user_id=user_id,
            user_name=user_name,
            content=text,
        )
        return await self.handle_event(event)

    async def _read_avatar_snapshot(self, *, warn: bool = True) -> VTSStateSnapshot:
        """Read a live avatar snapshot and auto-match model profiles on switch."""
        if self.vts_backend is None:
            return VTSStateSnapshot()
        try:
            snapshot = await self.vts_backend.get_state()
        except Exception as exc:
            if warn:
                logger.warning("Failed to read live avatar state for prompt: %s", exc)
            return VTSStateSnapshot()
        snap_id = (snapshot.model_id or "").strip()
        snap_name = (snapshot.model_name or "").strip()
        if (snap_id or snap_name) and (snap_id, snap_name) != self._active_model_key:
            self.match_and_apply_model_profile(
                snap_id,
                snap_name,
                emit_switch=True,
            )
        return snapshot

    async def _build_avatar_state_context(self) -> str:
        """Snapshot live avatar state for the LLM prompt without ever raising."""
        snapshot = await self._read_avatar_snapshot()
        return format_avatar_state_context(
            snapshot,
            preset_expressions=self._current_allowed_expressions(),
            active_toggle_hotkeys=self._active_toggle_hotkeys,
        )

    async def _resolve_reply_speech_style(self) -> SpeechStyle:
        """Match speech style to the pose the avatar is currently holding."""
        mixer = getattr(self.vts_backend, "mixer", None)
        details_fn = getattr(mixer, "active_action_details", None)
        if callable(details_fn):
            details = details_fn()
            active = [
                str(item["action"])
                for item in details
                if float(item.get("intensity", 0.0)) > 0.0
            ]
            hint = speech_style_for_actions(active)
            return normalize_speech_style(hint) if hint is not None else "normal"
        snapshot = await self._read_avatar_snapshot(warn=False)
        hint = suggested_speech_style(snapshot)
        return normalize_speech_style(hint) if hint is not None else "normal"

    def _apply_immediate_look_at(self, event: StreamEvent) -> None:
        """Immediately orient head/eye attention toward danmaku zone or forward for mic."""
        backend = self.vts_backend
        setter = getattr(backend, "set_attention_gaze", None)
        if not callable(setter):
            return
        if event.platform == Platform.MICROPHONE:
            _invoke_sync_safe(setter, "front")
            return
        dm_pos = str(getattr(self.config.danmaku, "danmaku_position", "top_right") or "top_right")
        if dm_pos != "off":
            _invoke_sync_safe(setter, dm_pos)

    def _clear_attention_and_thinking(self) -> None:
        backend = self.vts_backend
        clear_th = getattr(backend, "clear_thinking_habit", None)
        if callable(clear_th):
            _invoke_sync_safe(clear_th)
        clear_attn = getattr(backend, "clear_attention_gaze", None)
        if callable(clear_attn):
            _invoke_sync_safe(clear_attn)

    async def _run_thinking_habits_loop(self, cancel_event: asyncio.Event) -> None:
        """Play weighted thinking micro-actions during LLM waits, cancelling cleanly on exit."""
        from openvts_live.vts.mixer import pick_thinking_habit

        trigger = getattr(self.vts_backend, "trigger_thinking_habit", None)
        if not callable(trigger):
            return
        weights = getattr(self.persona, "thinking_habits", None)
        if weights is None:
            return
        try:
            delay = 0.45
            while not cancel_event.is_set() and not self._closed:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay)
                    return
                except TimeoutError:
                    pass
                if cancel_event.is_set() or self._closed:
                    return
                if self.tts_service is not None:
                    voice_state = getattr(self.tts_service, "_voice_state", "idle")
                    is_speaking = bool(getattr(self.tts_service, "_speaking", False))
                    if is_speaking or voice_state != "idle":
                        delay = 0.6
                        continue
                habit = pick_thinking_habit(
                    weights,
                    last_habit=self._last_thinking_habit,
                    rng=self._thinking_rng,
                )
                if habit is None:
                    return
                self._last_thinking_habit = habit
                _invoke_sync_safe(trigger, habit)
                delay = self._thinking_rng.uniform(1.8, 2.6)
        except asyncio.CancelledError:
            return

    async def handle_event(self, event: StreamEvent) -> AgentTurnResult:
        """Process one ``StreamEvent`` end-to-end with turn serialization and memory."""
        if self._closed:
            return AgentTurnResult(cancelled=True, finish_reason="closed")

        content = (event.content or "").strip()
        if not content:
            return AgentTurnResult(finish_reason="empty")

        # Immediate (<0.1s) look-at before turn lock / RAG / LLM call starts.
        self._apply_immediate_look_at(event)

        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_turn_tasks.add(current_task)
        try:
            async with self._turn_lock:
                if self._closed:
                    return AgentTurnResult(cancelled=True, finish_reason="closed")

                cancel_event = asyncio.Event()
                self._active_cancel_event = cancel_event
                thinking_task: asyncio.Task[None] | None = None
                try:
                    self._apply_immediate_look_at(event)
                    platform_str = (
                        event.platform.value
                        if isinstance(event.platform, Platform)
                        else str(event.platform)
                    )
                    user_id_str = (event.user_id or "").strip()

                    context_block = self.memory_service.build_context_block(
                        self.preset.id,
                        self.preset.long_term_vault_id,
                        content,
                        platform=platform_str,
                        user_id=user_id_str,
                    )
                    system_prompt = build_persona_system_prompt(self.persona, self.preset)
                    rag_context = build_rag_context_text(context_block)
                    short_term_context = context_block.get("short_term_text", "")
                    avatar_state_context = await self._build_avatar_state_context()

                    async def _handle_tool_event(tool_event: ToolEvent) -> None:
                        await _invoke_maybe_async(self._on_tool_event, tool_event)

                    thinking_task = asyncio.create_task(
                        self._run_thinking_habits_loop(cancel_event),
                        name="openvts-thinking-habits",
                    )
                    turn_task = asyncio.create_task(
                        self.agent.run_turn(
                            event,
                            system_prompt=system_prompt,
                            short_term_context=short_term_context,
                            rag_context=rag_context,
                            avatar_state_context=avatar_state_context,
                            max_tool_rounds=self.max_tool_rounds,
                            on_tool_event=_handle_tool_event,
                            cancel_event=cancel_event,
                        )
                    )
                    cancel_wait_task = asyncio.create_task(cancel_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            {turn_task, cancel_wait_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                        for p in pending:
                            with contextlib.suppress(asyncio.CancelledError):
                                await p
                        if turn_task in done and not turn_task.cancelled():
                            result = turn_task.result()
                        else:
                            result = AgentTurnResult(cancelled=True, finish_reason="cancelled")
                    except asyncio.CancelledError:
                        for t in (turn_task, cancel_wait_task):
                            if not t.done():
                                t.cancel()
                        for t in (turn_task, cancel_wait_task):
                            with contextlib.suppress(asyncio.CancelledError):
                                await t
                        raise
                    except LLMClientError as exc:
                        return await self._handle_turn_failure(event, exc)
                    except Exception as exc:
                        return await self._handle_turn_failure(event, exc)
                    finally:
                        if thinking_task is not None and not thinking_task.done():
                            thinking_task.cancel()
                        if thinking_task is not None:
                            with contextlib.suppress(asyncio.CancelledError):
                                await thinking_task
                        self._clear_attention_and_thinking()

                    if not result.cancelled and not cancel_event.is_set():
                        gift_tags = [event.gift_name] if event.gift_name else None
                        self.memory_service.record_interaction(
                            self.preset,
                            role="user",
                            content=content,
                            speaker=event.user_name,
                            platform=platform_str,
                            user_id=user_id_str,
                            nickname=event.user_name,
                            gift_tags=gift_tags,
                            schedule_consolidation=False,
                        )
                        reply_text = (result.text or "").strip()
                        clean_reply = strip_rich_text(reply_text).strip() if reply_text else ""
                        if clean_reply:
                            self.memory_service.record_interaction(
                                self.preset,
                                role="assistant",
                                content=clean_reply,
                                speaker=self.preset.name,
                                schedule_consolidation=True,
                            )
                        else:
                            self.memory_service.consolidator.maybe_schedule(self.preset)

                        tts_already_invoked = any(
                            ev.name == "tts_speak" and ev.ok for ev in result.tool_events
                        )
                        if (
                            self.auto_speak
                            and self.tts_service is not None
                            and reply_text
                            and not tts_already_invoked
                            and not cancel_event.is_set()
                        ):
                            try:
                                speech_style = await self._resolve_reply_speech_style()
                                if not cancel_event.is_set():
                                    await self.tts_service.speak(
                                        reply_text,
                                        wait_done=False,
                                        speech_style=speech_style,
                                    )
                            except Exception:
                                logger.exception("Auto TTS speak failed")

                    await _invoke_maybe_async(self._on_turn_result, event, result)
                    return result
                finally:
                    if thinking_task is not None and not thinking_task.done():
                        thinking_task.cancel()
                    if thinking_task is not None:
                        with contextlib.suppress(asyncio.CancelledError):
                            await thinking_task
                    self._clear_attention_and_thinking()
                    if self._active_cancel_event is cancel_event:
                        self._active_cancel_event = None
        finally:
            if current_task is not None:
                self._active_turn_tasks.discard(current_task)

    async def start_microphone(self) -> bool:
        """Start microphone capture and STT safely; returns ``False`` if unavailable."""
        if self._closed:
            return False

        status = get_stt_model_status(self.config.audio.stt_models_dir)
        if self._owns_stt:
            self._refresh_stt_backends(status)
        if not self.stt_service.asr.is_ready:
            await _invoke_maybe_async(
                self._on_status_change,
                "语音识别模型尚未就绪，可先使用文字互动。",
            )
            return False

        desired_device: str | None = (self.config.audio.input_device or "").strip() or None
        capture = self.stt_service.capture
        if capture is None or (
            not self.stt_service._running
            and getattr(capture, "device", None) != desired_device
        ):
            try:
                self.stt_service.capture = MicStreamCapture(device=desired_device)
            except Exception as exc:
                logger.warning("Unable to initialize microphone capture: %s", exc)
                await _invoke_maybe_async(
                    self._on_status_change,
                    "无法初始化麦克风，可继续使用文字互动。",
                )
                return False

        try:
            await self.stt_service.start()
        except Exception as exc:
            logger.warning("Failed to start STT microphone capture: %s", exc)
            await _invoke_maybe_async(
                self._on_status_change,
                "麦克风启动失败，请检查设备权限或连接。",
            )
            return False

        self._mic_active = True
        await _invoke_maybe_async(self._on_status_change, "麦克风已开启")
        return True

    def _refresh_stt_backends(self, status: dict[str, Any] | None = None) -> dict[str, bool]:
        """Rebuild stale owned ASR/VAD backends once models appear on disk."""
        if not self._owns_stt:
            return {"asr_reloaded": False, "vad_reloaded": False}
        if status is None:
            status = get_stt_model_status(self.config.audio.stt_models_dir)
        sample_rate = int(getattr(self.stt_service, "sample_rate", 16000))
        asr_reloaded = False
        vad_reloaded = False
        if not self.stt_service.asr.is_ready and status.get("asr_ready"):
            new_asr = create_asr(self.config.audio.stt_models_dir, sample_rate=sample_rate)
            if new_asr.is_ready:
                self.stt_service.asr = new_asr
                asr_reloaded = True
        if status.get("vad_ready") and isinstance(self.stt_service.vad, EnergyVAD):
            new_vad = create_vad(self.config.audio.stt_models_dir, sample_rate=sample_rate)
            if not isinstance(new_vad, EnergyVAD):
                self.stt_service.vad = new_vad
                vad_reloaded = True
        return {"asr_reloaded": asr_reloaded, "vad_reloaded": vad_reloaded}

    def reload_voice_models(self) -> dict[str, Any]:
        """Hot-reload TTS/STT/VAD models from disk after a download completes."""
        tts_reloaded = False
        tts_ready = False
        if self.tts_service is not None:
            synthesizer = getattr(self.tts_service, "_synthesizer", None)
            reload_fn = getattr(synthesizer, "reload", None)
            if callable(reload_fn):
                with contextlib.suppress(Exception):
                    tts_reloaded = bool(reload_fn())
            ready_fn = getattr(synthesizer, "is_real_model_ready", None)
            if callable(ready_fn):
                with contextlib.suppress(Exception):
                    tts_ready = bool(ready_fn())
        stt_result = {"asr_reloaded": False, "vad_reloaded": False}
        if self._owns_stt and not self.stt_service._running:
            stt_result = self._refresh_stt_backends()
        return {
            "tts_reloaded": tts_reloaded,
            "tts_ready": tts_ready,
            "asr_reloaded": stt_result["asr_reloaded"],
            "vad_reloaded": stt_result["vad_reloaded"],
            "asr_backend": self.stt_service.asr.backend_name,
            "asr_ready": self.stt_service.asr.is_ready,
            "vad_backend": self.stt_service.vad.backend_name,
        }

    async def stop_microphone(self) -> None:
        """Stop microphone capture cleanly."""
        self._mic_active = False
        try:
            await self.stt_service.stop()
        except Exception:
            logger.exception("Failed to stop STTService cleanly")
        await _invoke_maybe_async(self._on_status_change, "麦克风已关闭")

    async def close(self) -> None:
        """Stop danmaku/STT, cancel active turns/consolidation, restore callbacks, and close."""
        if self._closed:
            return
        self._closed = True
        await self.stop_danmaku()
        self.cancel_current_turn()
        self.detach_callbacks()

        if self._mic_active or self.stt_service._running:
            with contextlib.suppress(Exception):
                await self.stt_service.stop()
        self._mic_active = False

        current_task = asyncio.current_task()
        pending_tasks = (
            set(self._bg_tasks)
            | set(self._active_turn_tasks)
            | set(self._active_consolidation_tasks)
        )
        pending_tasks.discard(current_task)  # type: ignore[arg-type]
        for task in pending_tasks:
            if not task.done():
                task.cancel()
        for task in pending_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._bg_tasks.difference_update(pending_tasks)
        self._active_turn_tasks.difference_update(pending_tasks)
        self._active_consolidation_tasks.difference_update(pending_tasks)

        if self._owns_memory:
            with contextlib.suppress(Exception):
                await self.memory_service.close()

        if self._owns_llm_client:
            with contextlib.suppress(Exception):
                await self.llm_client.aclose()


__all__ = [
    "LiveSessionOrchestrator",
    "STATIC_RICH_TEXT_GUIDE",
    "STATIC_SYSTEM_PREFIX",
    "build_danmaku_adapters",
    "build_persona_system_prompt",
    "build_rag_context_text",
    "build_scheduler_config",
    "parse_consolidation_json",
]
