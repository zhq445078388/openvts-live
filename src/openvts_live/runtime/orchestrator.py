"""End-to-end AI VTuber runtime orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import random
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
    pick_fallback_line,
)
from openvts_live.llm.client import DirectLLMClient, LLMMessage
from openvts_live.llm.sniffer import redact_secret
from openvts_live.mcp_server.protocols import VTSBackend
from openvts_live.memory.categories import MEMORY_CATEGORIES
from openvts_live.memory.service import MemoryService
from openvts_live.models.assets import (
    PERSONA_SCENE_STYLE_KEYS,
    PERSONA_SCENE_STYLE_LABELS,
    CharacterPreset,
    RolePersona,
)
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
from openvts_live.tts.segmenter import SentenceSegmenter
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
            "随台词的一次性表情/动作直接写句内标签（<表情=开心/>、<动作=点头/>），不必为此调用工具；"
            "需要持续保持、重复或调强度时再用 vts_perform_action（nod、shake_head、tilt_head、"
            "tongue_out、pout、cheek_puff、silly_face、wink 等，ios / vbridger 双模式均可）；"
            "热键、原始参数、移动模型、查询状态才用其他工具。"
            "勿写（蹦两下）等括号动作或自造<bounce ud/>英文标签；"
            "直接输出台词即可，若调用了 tts_speak 则勿重复。"
        ),
    ]
)


MAX_PROMPT_EXAMPLE_DIALOGUES = 4
MAX_PROMPT_CATCHPHRASES = 8


def _format_persona_speech_samples(persona: RolePersona) -> list[str]:
    """Render optional persona speech samples compactly (static per persona, Layer 1)."""
    blocks: list[str] = []
    phrases = [p.strip() for p in persona.catchphrases if p.strip()][:MAX_PROMPT_CATCHPHRASES]
    if phrases:
        joined = "、".join(f"「{p}」" for p in phrases)
        blocks.append(f"口头禅（偶尔自然带出，不要每句都用）：{joined}")
    if persona.max_sentence_chars:
        blocks.append(
            f"说话节奏：每句尽量不超过 {persona.max_sentence_chars} 个字，长内容拆成几句短句说。"
        )
    scene_lines = [
        f"- {PERSONA_SCENE_STYLE_LABELS[key]}：{persona.scene_styles[key].strip()}"
        for key in PERSONA_SCENE_STYLE_KEYS
        if persona.scene_styles.get(key, "").strip()
    ]
    if scene_lines:
        blocks.append("不同场景的应对方式：\n" + "\n".join(scene_lines))
    examples = [ex for ex in persona.example_dialogues if ex.reply.strip()]
    if examples:
        sample_lines: list[str] = []
        for ex in examples[:MAX_PROMPT_EXAMPLE_DIALOGUES]:
            if ex.user.strip():
                sample_lines.append(f"观众：{ex.user.strip()}")
            sample_lines.append(f"你：{ex.reply.strip()}")
        blocks.append(
            "说话示例（只模仿语气、用词和节奏，不要照搬原句）：\n" + "\n".join(sample_lines)
        )
    return blocks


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
    lines.extend(_format_persona_speech_samples(persona))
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


DEFAULT_ACK_FILLERS: tuple[str, ...] = ("嗯？", "诶——", "嗯嗯", "啊，我想想")
DEFAULT_ERROR_FALLBACK_LINES: tuple[str, ...] = (
    "哎呀，刚刚走神了一下",
    "诶，信号好像卡了一下，我们继续",
)
ERROR_FALLBACK_COOLDOWN_SECONDS = 60.0
INTERRUPTED_MARKER = "……（说到这里被打断了）"
INTERRUPTED_BEFORE_SPEAKING = "（刚要开口就被打断了）"
DEFAULT_STREAM_SOFT_CAP_CHARS = 40
_MAX_REPLY_TRACKERS = 8
_TRACKER_SETTLE_SECONDS = 0.25
_MAX_EVENT_AGE_FOR_LATENCY_SEC = 30.0
_FIRST_AUDIO_WAIT_SEC = 120.0


def _interrupted_memory_text(played: str) -> str:
    """Short-term memory text for a reply that was cut off: what was heard + a marker."""
    heard = (played or "").strip().rstrip("，,、；;：:…。.")
    return f"{heard}{INTERRUPTED_MARKER}" if heard else INTERRUPTED_BEFORE_SPEAKING


def time_of_day_bucket(hour: int) -> str:
    """Map a local clock hour (0-23) to a coarse Chinese time-of-day label."""
    h = int(hour) % 24
    if 5 <= h < 8:
        return "清晨"
    if 8 <= h < 11:
        return "上午"
    if 11 <= h < 13:
        return "中午"
    if 13 <= h < 17:
        return "下午"
    if 17 <= h < 19:
        return "傍晚"
    if 19 <= h < 23:
        return "晚上"
    return "深夜"


def format_time_context(now: datetime, stream_started_at: datetime | None) -> str:
    """Per-turn (dynamic) time hint: time-of-day bucket plus minutes since the stream began."""
    line = f"现在是{time_of_day_bucket(now.hour)}（{now:%H:%M}）"
    if stream_started_at is not None:
        elapsed_min = max(0, int((now - stream_started_at).total_seconds() // 60))
        if elapsed_min < 1:
            line += "，这场直播刚开始不久"
        else:
            line += f"，这场直播已经进行了约 {elapsed_min} 分钟"
    return line + "。"


@dataclass(slots=True)
class _TurnSpeechState:
    """Per-turn bookkeeping shared by the streaming speaker, ack filler and reply tracking."""

    reply_started: bool = False
    finished: bool = False
    cancel_event: asyncio.Event | None = None
    utterance_ids: list[str] = field(default_factory=list)
    spoken_sentences: list[str] = field(default_factory=list)
    # Latency bookkeeping: when the triggering event was received (time.monotonic) and the
    # first utterance that voices the reply (streamed sentence, tts_speak tool or legacy speak).
    received_mono: float = 0.0
    first_utterance_id: str | None = None

    def note_reply_utterance(self, utterance_id: Any) -> None:
        if self.first_utterance_id is None and isinstance(utterance_id, str) and utterance_id:
            self.first_utterance_id = utterance_id


@dataclass(slots=True)
class _ReplyTracker:
    """Links a recorded assistant memory entry to the utterances that voiced it (R6)."""

    entry_id: str
    utterance_ids: list[str]
    force_interrupted: bool = False
    done: bool = False


_FIRST_SENTENCE_SOFT_CAP_CHARS = 12
_ACK_CACHE_MAX_ITEMS = 8
_ACK_CACHE_MAX_BYTES = 2 * 1024 * 1024


class _StreamingReplySpeaker:
    """Feeds streamed LLM text deltas through a sentence segmenter into the TTS queue."""

    def __init__(
        self,
        orchestrator: LiveSessionOrchestrator,
        cancel_event: asyncio.Event,
        state: _TurnSpeechState,
        *,
        soft_cap_chars: int = DEFAULT_STREAM_SOFT_CAP_CHARS,
    ) -> None:
        self._orch = orchestrator
        self._cancel_event = cancel_event
        self._state = state
        self._segmenter = SentenceSegmenter(
            soft_cap_chars=soft_cap_chars,
            first_sentence_soft_cap_chars=min(_FIRST_SENTENCE_SOFT_CAP_CHARS, soft_cap_chars),
        )
        self._suppressed = False
        self._style: SpeechStyle | None = None

    @property
    def suppressed(self) -> bool:
        return self._suppressed

    async def on_delta(self, piece: str) -> None:
        if self._suppressed or self._cancel_event.is_set():
            return
        for sentence in self._segmenter.feed(piece):
            await self._speak(sentence)

    async def on_tool_event(self, tool_event: ToolEvent) -> None:
        if tool_event.name == "tts_speak" and tool_event.ok:
            # The model voiced its line itself: drop any buffered text (e.g. an unpunctuated
            # "我看看") and never auto-speak on top of it.
            self._suppressed = True
            self._segmenter.reset()
            return
        # A tool round ends the streamed text of that round: speak what is left of it.
        await self.flush()

    async def flush(self) -> None:
        if self._suppressed or self._cancel_event.is_set():
            self._segmenter.reset()
            return
        for sentence in self._segmenter.flush():
            await self._speak(sentence)

    async def _speak(self, sentence: str) -> None:
        orch = self._orch
        if self._cancel_event.is_set() or orch._closed or orch.tts_service is None:
            return
        self._state.reply_started = True
        if self._style is None:
            try:
                self._style = await orch._resolve_reply_speech_style()
            except Exception:
                logger.debug("Speech style lookup failed; using normal", exc_info=True)
                self._style = "normal"
        if self._cancel_event.is_set() or orch._closed:
            return
        try:
            res = await orch.tts_service.speak(
                sentence,
                wait_done=False,
                speech_style=self._style,
            )
        except Exception:
            logger.exception("Streaming TTS speak failed")
            return
        utterance_id = res.get("utterance_id") if isinstance(res, dict) else None
        if isinstance(utterance_id, str) and utterance_id:
            self._state.utterance_ids.append(utterance_id)
            self._state.note_reply_utterance(utterance_id)
        self._state.spoken_sentences.append(sentence)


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
        wall_clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
        rng: random.Random | None = None,
        on_turn_timing: TurnResultCallback | None = None,
    ) -> None:
        self.config = config
        self.repo = repo
        self._wall_clock: Callable[[], datetime] = wall_clock or datetime.now
        self._monotonic: Callable[[], float] = monotonic or time.monotonic
        self._liveness_rng = rng if rng is not None else random.Random()
        self._stream_started_at: datetime = self._wall_clock()
        self._last_ack_filler: str | None = None
        self._ack_cache: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._ack_cache_bytes: int = 0
        self._ack_cache_generation: int = 0
        self._ack_warmup_task: asyncio.Task[None] | None = None
        self._voice_upgrade_task: asyncio.Task[None] | None = None
        self._last_error_fallback_at: float | None = None
        self._reply_trackers: list[_ReplyTracker] = []
        self._reply_watch_tasks: set[asyncio.Task[Any]] = set()
        self._ack_tasks: set[asyncio.Task[Any]] = set()
        self._on_turn_timing = on_turn_timing
        self.last_turn_timing: dict[str, Any] | None = None
        self._timing_seq = 0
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

        from openvts_live.storage.hardware import resolve_allowed_tts_tier
        from openvts_live.tts.capabilities import get_tts_capabilities

        effective_caps = getattr(self.tts_service, "_tts_capabilities", None)
        if effective_caps is None:
            raw_tier = str(getattr(config.audio, "tts_tier", "low") or "low")
            eff_tier, downgraded, downgrade_reason = resolve_allowed_tts_tier(raw_tier)
            if downgraded:
                logger.warning(
                    "Orchestrator TTS tier %r downgraded to %r: %s",
                    raw_tier,
                    eff_tier,
                    downgrade_reason,
                )
            effective_caps = get_tts_capabilities(eff_tier)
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
        self._sync_idle_topics()

    def _sync_idle_topics(self) -> None:
        """Hand the persona's ``topic_pool`` to the scheduler for varied idle talk (R5)."""
        setter = getattr(self.danmaku_scheduler, "set_idle_topics", None)
        if callable(setter):
            _invoke_sync_safe(setter, list(getattr(self.persona, "topic_pool", []) or []))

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
        from openvts_live.storage.hardware import resolve_allowed_tts_tier
        from openvts_live.tts.capabilities import get_tts_capabilities

        normalized, downgraded, downgrade_reason = resolve_allowed_tts_tier(tier)
        if downgraded:
            logger.warning(
                "refresh_tts_capabilities downgraded %r to %r: %s",
                tier,
                normalized,
                downgrade_reason,
            )
        caps = get_tts_capabilities(normalized)
        if hasattr(self.config, "audio") and self.config.audio is not None:
            with contextlib.suppress(Exception):
                self.config.audio.tts_tier = normalized
        if self.tts_service is not None and hasattr(self.tts_service, "set_tts_tier"):
            self.tts_service.set_tts_tier(normalized)
        self._rebuild_stage_tools(tts_capabilities=caps)

    def switch_tts_tier(self, tier: str) -> None:
        """Hot-switch TTS tier (low/medium/high), swapping synthesizer & releasing VRAM."""
        from openvts_live.tts.capabilities import normalize_tts_tier
        from openvts_live.tts.factory import create_tts_engine

        normalized = normalize_tts_tier(tier)
        audio_cfg = getattr(self.config, "audio", None)
        if audio_cfg is not None:
            with contextlib.suppress(Exception):
                audio_cfg.tts_tier = normalized
            from openvts_live.tts.voice_features import frozen_features_dir

            features_dir = (
                self.repo.frozen_features_dir()
                if self.repo is not None
                else frozen_features_dir(self.config.data_dir)
            )
            new_engine = create_tts_engine(audio_cfg, features_dir=features_dir)
            if self.tts_service is not None:
                if hasattr(self.tts_service, "replace_synthesizer"):
                    self.tts_service.replace_synthesizer(new_engine)
                else:
                    old_engine = getattr(self.tts_service, "_synthesizer", None)
                    self.tts_service._synthesizer = new_engine
                    close_fn = getattr(old_engine, "close", None)
                    if (
                        old_engine is not None
                        and old_engine is not new_engine
                        and callable(close_fn)
                    ):
                        with contextlib.suppress(Exception):
                            close_fn()
        self.refresh_tts_capabilities(normalized)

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
        self._sync_idle_topics()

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
        *,
        speech_state: _TurnSpeechState | None = None,
    ) -> AgentTurnResult:
        """Surface a turn failure as an error result instead of silently swallowing it."""
        api_key = (getattr(self.config.llm, "api_key", "") or "").strip()
        safe_msg = self._sanitize_danmaku_error(redact_secret(str(exc), api_key))
        safe_msg = safe_msg or type(exc).__name__
        logger.warning("LLM turn failed for event %s: %s", event.id[:8], safe_msg)
        result = AgentTurnResult(cancelled=False, finish_reason="error", error=safe_msg)
        await _invoke_maybe_async(self._on_status_change, f"大模型调用失败：{safe_msg}")
        await self._speak_error_fallback()
        if speech_state is not None:
            await self._deliver_turn_result(event, result, speech_state)
        else:
            await _invoke_maybe_async(self._on_turn_result, event, result)
        return result

    async def _speak_error_fallback(self) -> bool:
        """Say one local line + a light head tilt so the avatar never freezes on errors (R7).

        Uses no LLM call and is rate-limited to once per ``ERROR_FALLBACK_COOLDOWN_SECONDS``.
        """
        if self._closed:
            return False
        now = self._monotonic()
        last = self._last_error_fallback_at
        if last is not None and now - last < ERROR_FALLBACK_COOLDOWN_SECONDS:
            return False
        self._last_error_fallback_at = now
        spoke = False
        if self.auto_speak and self.tts_service is not None:
            line = pick_fallback_line(
                getattr(self.persona, "error_fallback_lines", None),
                self._liveness_rng.choice(DEFAULT_ERROR_FALLBACK_LINES),
                rng=self._liveness_rng,
            )
            try:
                await self.tts_service.speak(line, wait_done=False)
                spoke = True
            except Exception:
                logger.exception("Error fallback speech failed")
        if self.vts_backend is not None:
            try:
                await self.vts_backend.perform_action(
                    action=ActionName.TILT_HEAD,
                    intensity=0.6,
                    duration=None,
                )
            except Exception as exc:
                logger.debug("Error fallback head tilt failed: %s", exc)
        return spoke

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

        if not self._danmaku_active:
            # Going live with danmaku marks the start of the stream for time awareness.
            self._stream_started_at = self._wall_clock()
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
        """Signal cancellation to the currently running agent turn and stale ack tasks."""
        event = self._active_cancel_event
        if event is not None and not event.is_set():
            event.set()
        for task in list(self._ack_tasks):
            if not task.done():
                task.cancel()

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
        speech_state = _TurnSpeechState(received_mono=self._event_received_monotonic(event))
        ack_task = self._start_ack_filler(event, speech_state)
        try:
            async with self._turn_lock:
                if self._closed:
                    return AgentTurnResult(cancelled=True, finish_reason="closed")

                await self._settle_reply_trackers(wait=self._is_mic_event(event))
                cancel_event = asyncio.Event()
                self._active_cancel_event = cancel_event
                speech_state.cancel_event = cancel_event
                speaker = self._make_streaming_speaker(cancel_event, speech_state)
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
                        if tool_event.name == "tts_speak" and tool_event.ok:
                            self._note_tts_speak_tool(speech_state, tool_event)
                        if speaker is not None:
                            await speaker.on_tool_event(tool_event)
                        await _invoke_maybe_async(self._on_tool_event, tool_event)

                    run_kwargs = self._filter_agent_kwargs(
                        {
                            "on_text_delta": speaker.on_delta if speaker is not None else None,
                            "time_context": self._build_time_context(),
                            "fallback_lines": list(
                                getattr(self.persona, "error_fallback_lines", []) or []
                            )
                            or None,
                        }
                    )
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
                            **run_kwargs,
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
                            try:
                                await p
                            except asyncio.CancelledError:
                                pass
                            except Exception as unwind_exc:
                                # The turn raised while being cancelled (e.g. the stream was
                                # torn down by preemption): a cancellation, not a failure.
                                logger.debug("Turn raised while cancelling: %s", unwind_exc)
                        if turn_task in done and not turn_task.cancelled():
                            turn_exc = turn_task.exception()
                            if turn_exc is None:
                                result = turn_task.result()
                            elif cancel_event.is_set():
                                logger.debug("Ignoring error of cancelled turn: %s", turn_exc)
                                result = AgentTurnResult(cancelled=True, finish_reason="cancelled")
                            else:
                                raise turn_exc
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
                    except Exception as exc:  # includes LLMClientError
                        if not cancel_event.is_set():
                            return await self._handle_turn_failure(
                                event, exc, speech_state=speech_state
                            )
                        # Cancelled (preempted / stopped) turns never count as failures:
                        # no fallback line, no head tilt, no cooldown burn, no error hint.
                        logger.debug("Ignoring error of cancelled turn: %s", exc)
                        result = AgentTurnResult(cancelled=True, finish_reason="cancelled")
                    finally:
                        if thinking_task is not None and not thinking_task.done():
                            thinking_task.cancel()
                        if thinking_task is not None:
                            with contextlib.suppress(asyncio.CancelledError):
                                await thinking_task
                        self._clear_attention_and_thinking()

                    if speaker is not None and not result.cancelled and not cancel_event.is_set():
                        # Speak the tail of the streamed reply that had no closing punctuation.
                        await speaker.flush()

                    gift_tags = [event.gift_name] if event.gift_name else None
                    if not result.cancelled and not cancel_event.is_set():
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
                        reply_entry: Any = None
                        if clean_reply:
                            reply_entry = self.memory_service.record_interaction(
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
                        streamed_any = bool(speech_state.spoken_sentences) or (
                            speaker is not None and speaker.suppressed
                        )
                        if (
                            self.auto_speak
                            and self.tts_service is not None
                            and reply_text
                            and not tts_already_invoked
                            and not streamed_any
                            and not cancel_event.is_set()
                        ):
                            # Legacy one-shot speech: stream_replies off, or nothing streamed
                            # (non-streaming client, or a local timeout/max-rounds fallback).
                            try:
                                speech_style = await self._resolve_reply_speech_style()
                                if not cancel_event.is_set():
                                    speech_state.reply_started = True
                                    speak_res = await self.tts_service.speak(
                                        reply_text,
                                        wait_done=False,
                                        speech_style=speech_style,
                                    )
                                    utt_id = (
                                        speak_res.get("utterance_id")
                                        if isinstance(speak_res, dict)
                                        else None
                                    )
                                    if isinstance(utt_id, str) and utt_id:
                                        speech_state.utterance_ids.append(utt_id)
                                        speech_state.note_reply_utterance(utt_id)
                            except Exception:
                                logger.exception("Auto TTS speak failed")
                        reply_entry_id = getattr(reply_entry, "id", None)
                        if isinstance(reply_entry_id, str) and speech_state.utterance_ids:
                            self._track_reply(reply_entry_id, speech_state.utterance_ids)
                    elif speech_state.spoken_sentences:
                        # Cancelled mid-stream (preemption / stop) after some sentences were
                        # already queued: remember the partial reply and that it was cut off.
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
                        partial = strip_rich_text("".join(speech_state.spoken_sentences)).strip()
                        partial_entry = self.memory_service.record_interaction(
                            self.preset,
                            role="assistant",
                            content=_interrupted_memory_text(partial),
                            speaker=self.preset.name,
                            metadata={"interrupted": True},
                            schedule_consolidation=True,
                        )
                        partial_id = getattr(partial_entry, "id", None)
                        if isinstance(partial_id, str):
                            self._track_reply(
                                partial_id,
                                speech_state.utterance_ids,
                                force_interrupted=True,
                            )

                    await self._deliver_turn_result(event, result, speech_state)
                    return result
                finally:
                    speech_state.finished = True
                    if thinking_task is not None and not thinking_task.done():
                        thinking_task.cancel()
                    if thinking_task is not None:
                        with contextlib.suppress(asyncio.CancelledError):
                            await thinking_task
                    self._clear_attention_and_thinking()
                    if self._active_cancel_event is cancel_event:
                        self._active_cancel_event = None
        finally:
            speech_state.finished = True
            if ack_task is not None and not ack_task.done():
                ack_task.cancel()
            if current_task is not None:
                self._active_turn_tasks.discard(current_task)

    # ------------------------------------------------------------------
    # Liveness helpers (streaming speech, ack filler, interruption memory, time)
    # ------------------------------------------------------------------
    @staticmethod
    def _note_tts_speak_tool(state: _TurnSpeechState, tool_event: ToolEvent) -> None:
        """Treat a successful ``tts_speak`` tool call as the reply starting to be voiced.

        Blocks a late ack filler (R3), tracks the utterance for interruption memory (R6) and
        first-audio latency, and records its text so a cancel in a later round still writes
        the partial reply.
        """
        state.reply_started = True
        tool_result = tool_event.result if isinstance(tool_event.result, dict) else {}
        utterance_id = tool_result.get("utterance_id")
        if isinstance(utterance_id, str) and utterance_id:
            if utterance_id not in state.utterance_ids:
                state.utterance_ids.append(utterance_id)
            state.note_reply_utterance(utterance_id)
        text = tool_result.get("text") or tool_event.arguments.get("text")
        if isinstance(text, str) and text.strip():
            state.spoken_sentences.append(text.strip())

    def _event_received_monotonic(self, event: StreamEvent) -> float:
        """Orchestrator-clock time the event was received: its timestamp when plausible
        (0-30 s old, e.g. danmaku batching / STT hand-off), otherwise "now".

        The event age is measured on the real wall clock (event timestamps are real), then
        subtracted from the injectable ``self._monotonic`` clock.
        """
        now_mono = self._monotonic()
        ts = getattr(event, "timestamp", None)
        if not isinstance(ts, datetime):
            return now_mono
        try:
            now_wall = datetime.now(UTC) if ts.tzinfo is not None else datetime.now()
            age = (now_wall - ts).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return now_mono
        if 0.0 <= age <= _MAX_EVENT_AGE_FOR_LATENCY_SEC:
            return now_mono - age
        return now_mono

    def _first_audio_started_at(self, state: _TurnSpeechState) -> float | None:
        getter = getattr(self.tts_service, "get_playback_started_at", None)
        if state.first_utterance_id is None or not callable(getter):
            return None
        started = getter(state.first_utterance_id)
        return float(started) if isinstance(started, (int, float)) else None

    @staticmethod
    def _latency_ms(start: float, end: float) -> float:
        return round(max(0.0, end - start) * 1000.0, 1)

    async def _deliver_turn_result(
        self,
        event: StreamEvent,
        result: AgentTurnResult,
        state: _TurnSpeechState,
    ) -> None:
        """Stamp latency fields, fire ``on_turn_result``, then ``on_turn_timing`` once the
        first reply audio has started (immediately if it already has / there is none).

        Clock note: ``first_audio_latency_ms`` compares ``self._monotonic`` with the TTS
        service's playback-start stamps (``TTSService(clock=...)``); both default to
        ``time.monotonic`` and must be the same clock when injected.
        """
        self._timing_seq += 1
        seq = self._timing_seq
        result.turn_latency_ms = self._latency_ms(state.received_mono, self._monotonic())
        started = self._first_audio_started_at(state)
        if started is not None:
            result.first_audio_latency_ms = self._latency_ms(state.received_mono, started)
        waiter = getattr(self.tts_service, "wait_playback_start", None)
        pending = (
            started is None
            and state.first_utterance_id is not None
            and callable(waiter)
            and not self._closed
        )
        await _invoke_maybe_async(self._on_turn_result, event, result)
        if not pending:
            await self._emit_turn_timing(event, result)
            return
        task = asyncio.create_task(
            self._await_first_audio(event, result, state, seq),
            name=f"orch-first-audio-{event.id[:8]}",
        )
        self._reply_watch_tasks.add(task)
        task.add_done_callback(self._reply_watch_tasks.discard)

    async def _await_first_audio(
        self,
        event: StreamEvent,
        result: AgentTurnResult,
        state: _TurnSpeechState,
        seq: int,
    ) -> None:
        tts = self.tts_service
        started: Any = None
        try:
            if tts is not None and state.first_utterance_id is not None:
                started = await tts.wait_playback_start(
                    state.first_utterance_id, timeout=_FIRST_AUDIO_WAIT_SEC
                )
        except asyncio.CancelledError:
            return
        except Exception:
            logger.debug("First-audio wait failed", exc_info=True)
        if isinstance(started, (int, float)):
            # A superseded turn may still complete its own result object...
            result.first_audio_latency_ms = self._latency_ms(state.received_mono, float(started))
        if self._closed or seq != self._timing_seq:
            # ...but must not overwrite a newer turn's timing or fire out of order.
            return
        await self._emit_turn_timing(event, result)

    async def _emit_turn_timing(self, event: StreamEvent, result: AgentTurnResult) -> None:
        self.last_turn_timing = {
            "event_id": event.id,
            "platform": event.platform.value
            if isinstance(event.platform, Platform)
            else str(event.platform),
            "first_audio_latency_ms": result.first_audio_latency_ms,
            "turn_latency_ms": result.turn_latency_ms,
        }
        await _invoke_maybe_async(self._on_turn_timing, event, result)

    def _filter_agent_kwargs(self, candidates: dict[str, Any]) -> dict[str, Any]:
        """Pass newer ``run_turn`` keywords only to agents whose signature accepts them."""
        wanted = {k: v for k, v in candidates.items() if v is not None and v != ""}
        if not wanted:
            return {}
        try:
            params = inspect.signature(self.agent.run_turn).parameters
        except (TypeError, ValueError):
            return {}
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return wanted
        return {k: v for k, v in wanted.items() if k in params}

    def _make_streaming_speaker(
        self,
        cancel_event: asyncio.Event,
        state: _TurnSpeechState,
    ) -> _StreamingReplySpeaker | None:
        if not (
            self.auto_speak
            and self.tts_service is not None
            and bool(getattr(self.config.llm, "stream_replies", False))
        ):
            return None
        cap = getattr(self.persona, "max_sentence_chars", None)
        soft_cap = (
            min(DEFAULT_STREAM_SOFT_CAP_CHARS, int(cap))
            if isinstance(cap, int) and cap > 0
            else DEFAULT_STREAM_SOFT_CAP_CHARS
        )
        return _StreamingReplySpeaker(self, cancel_event, state, soft_cap_chars=soft_cap)

    def _build_time_context(self) -> str:
        try:
            return format_time_context(self._wall_clock(), self._stream_started_at)
        except Exception:
            logger.debug("Time context unavailable", exc_info=True)
            return ""

    @staticmethod
    def _is_mic_event(event: StreamEvent) -> bool:
        return event.platform == Platform.MICROPHONE or event.priority == EventPriority.P0_MIC

    def _tts_is_busy(self) -> bool:
        tts = self.tts_service
        if tts is None:
            return False
        if bool(getattr(tts, "_speaking", False)):
            return True
        if bool(getattr(tts, "_consumer_busy", False)):
            return True
        if getattr(tts, "_voice_state", "idle") != "idle":
            return True
        synth_task = getattr(tts, "_synth_task", None)
        if synth_task is not None and hasattr(synth_task, "done") and not synth_task.done():
            return True
        for attr in ("_queue", "_prepared_queue"):
            queue = getattr(tts, attr, None)
            try:
                if bool(queue) and len(queue) > 0:
                    return True
            except TypeError:
                continue
        return False

    def _active_voice_profile_for_ack(self) -> Any | None:
        tts = self.tts_service
        profile = getattr(tts, "_voice_profile", None) if tts is not None else None
        if profile is None and self.repo is not None:
            with contextlib.suppress(Exception):
                profile = self.repo.get_voice_pack(self.preset.voice_pack_id)
        return profile

    def _ack_filler_pool(self) -> list[str]:
        persona_fillers = [
            f.strip() for f in (getattr(self.persona, "ack_fillers", None) or []) if f.strip()
        ]
        return persona_fillers or list(DEFAULT_ACK_FILLERS)

    @staticmethod
    def _voice_profile_recipe_fingerprint(profile: Any | None) -> str:
        """Compute a deterministic fingerprint covering builtin + file track recipes."""
        if profile is None:
            return ""
        tracks_sig: list[dict[str, Any]] = []
        for track in list(getattr(profile, "tracks", None) or ()):
            try:
                weight_val = round(float(getattr(track, "weight", 0.0) or 0.0), 6)
            except (TypeError, ValueError):
                weight_val = 0.0
            media_sig = [
                {
                    "role": str(e.get("role") or ""),
                    "sha256": str(e.get("sha256") or e.get("blob_id") or ""),
                    "rel_path": str(e.get("rel_path") or ""),
                    "slot_index": e.get("slot_index"),
                }
                for e in (getattr(track, "managed_media", None) or ())
                if isinstance(e, dict)
            ]
            tracks_sig.append(
                {
                    "index": int(getattr(track, "index", 0) or 0),
                    "source_type": str(getattr(track, "source_type", "") or "").strip().lower(),
                    "voice_id": str(getattr(track, "voice_id", "") or ""),
                    "weight": weight_val,
                    "denoise": bool(getattr(track, "denoise", True)),
                    "reference_text": str(getattr(track, "reference_text", "") or ""),
                    "file_paths": [str(p) for p in (getattr(track, "file_paths", None) or ())],
                    "original_file_paths": [
                        str(p) for p in (getattr(track, "original_file_paths", None) or ())
                    ],
                    "managed_media": media_sig,
                }
            )
        frozen_sig: dict[str, dict[str, str]] = {}
        frozen_map = getattr(profile, "frozen_profiles", None)
        if isinstance(frozen_map, dict):
            for fam in sorted(frozen_map):
                meta = frozen_map[fam]
                if isinstance(meta, dict):
                    frozen_sig[str(fam)] = {
                        "feature_id": str(meta.get("feature_id") or ""),
                        "recipe_digest": str(meta.get("recipe_digest") or ""),
                        "model_fingerprint": str(meta.get("model_fingerprint") or ""),
                    }
        payload = {
            "id": str(getattr(profile, "id", "") or ""),
            "gender": str(getattr(profile, "gender", "") or ""),
            "tracks": tracks_sig,
            "frozen_profiles": frozen_sig,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _ack_cache_prefix(self) -> tuple[Any, ...] | None:
        tts = self.tts_service
        if tts is None:
            return None
        synth = getattr(tts, "_synthesizer", None)
        if synth is None:
            return None
        profile = self._active_voice_profile_for_ack()
        voice_id = str(
            getattr(profile, "id", "") or getattr(self.preset, "voice_pack_id", "") or ""
        )
        frozen_id = ""
        recipe_digest = ""
        if profile is not None:
            frozen_map = getattr(profile, "frozen_profiles", None)
            if isinstance(frozen_map, dict):
                qwen_ref = frozen_map.get("qwen3_tts")
                if isinstance(qwen_ref, dict):
                    frozen_id = str(qwen_ref.get("feature_id") or "")
                    recipe_digest = str(qwen_ref.get("recipe_digest") or "")
            if not recipe_digest:
                with contextlib.suppress(Exception):
                    from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
                    from openvts_live.tts.qwen_tts_engine import QwenTTSEngine
                    from openvts_live.tts.voice_features import compute_recipe_digest

                    tracks = QwenTTSEngine._extract_file_tracks(profile)
                    if tracks:
                        recipe_digest = compute_recipe_digest(
                            tracks, denoise_version=DENOISE_ALGO_VERSION
                        )
        profile_fp = self._voice_profile_recipe_fingerprint(profile)
        raw_pitch = getattr(tts, "_pitch_shift", None)
        pitch = float(self.preset.pitch_shift if raw_pitch is None else raw_pitch)
        speed = float(getattr(self.config.audio, "tts_speed_multiplier", 1.0) or 1.0) * float(
            getattr(self.preset, "speed", 1.0) or 1.0
        )
        tier = str(getattr(self.config.audio, "tts_tier", "low") or "low").strip().lower()
        model_mode = str(getattr(self.config.audio, "tts_qwen_model_mode", "auto") or "auto")
        speaker = str(getattr(tts, "_speaker_name", "") or "")
        return (
            id(synth),
            self._ack_cache_generation,
            tier,
            voice_id,
            frozen_id,
            recipe_digest,
            profile_fp,
            round(pitch, 3),
            round(speed, 3),
            model_mode,
            speaker,
        )

    def _store_ack_cache(self, key: tuple[Any, ...], samples: Any, sample_rate: int) -> None:
        nbytes = int(getattr(samples, "nbytes", len(samples) * 4))
        if nbytes <= 0 or nbytes > _ACK_CACHE_MAX_BYTES:
            return
        if key in self._ack_cache:
            old_samples, _ = self._ack_cache.pop(key)
            self._ack_cache_bytes = max(
                0, self._ack_cache_bytes - int(getattr(old_samples, "nbytes", len(old_samples) * 4))
            )
        self._ack_cache[key] = (samples, int(sample_rate))
        self._ack_cache_bytes += nbytes
        while (
            len(self._ack_cache) > _ACK_CACHE_MAX_ITEMS
            or self._ack_cache_bytes > _ACK_CACHE_MAX_BYTES
        ):
            _, (evicted, _) = self._ack_cache.popitem(last=False)
            self._ack_cache_bytes = max(
                0, self._ack_cache_bytes - int(getattr(evicted, "nbytes", len(evicted) * 4))
            )

    def clear_ack_cache(self) -> None:
        """Drop all pre-baked acknowledgement filler PCM buffers."""
        self._ack_cache.clear()
        self._ack_cache_bytes = 0

    def invalidate_ack_cache(self, *, cancel_warmup: bool = True) -> None:
        """Bump cache generation, clear cached acks, and cancel in-flight pre-bake."""
        self._ack_cache_generation += 1
        self.clear_ack_cache()
        if cancel_warmup and self._ack_warmup_task is not None and not self._ack_warmup_task.done():
            self._ack_warmup_task.cancel()

    def _can_fallback_live_ack(self, tts: Any) -> bool:
        """Return False when live-synthesizing an uncached ack could steal GPU/cold-start."""
        tier = str(getattr(self.config.audio, "tts_tier", "low") or "low").strip().lower()
        if tier in ("high", "xhigh"):
            return False
        synth = getattr(tts, "_synthesizer", None)
        if synth is not None:
            if callable(getattr(synth, "freeze_voice_feature", None)):
                return False
            ready_fn = getattr(synth, "is_real_model_ready", None)
            if callable(ready_fn):
                try:
                    if not ready_fn():
                        return False
                except Exception:
                    return False
        return True

    async def warm_ack_fillers(self) -> int:
        """Idle pre-bake up to 4 short ack fillers for 0ms non-blocking mic acks."""
        tts = self.tts_service
        if (
            self._closed
            or not self.auto_speak
            or tts is None
            or not callable(getattr(tts, "speak_prebaked", None))
            or int(getattr(self.config.audio, "ack_filler_delay_ms", 0) or 0) <= 0
        ):
            return 0
        synth = getattr(tts, "_synthesizer", None)
        if synth is None or not callable(getattr(synth, "synthesize_async", None)):
            return 0
        if self._turn_lock.locked() or self._tts_is_busy():
            return 0
        prefix = self._ack_cache_prefix()
        if prefix is None:
            return 0
        profile = self._active_voice_profile_for_ack()
        ready_fn = getattr(synth, "is_real_model_ready", None)
        if callable(ready_fn):
            try:
                ready_sig = inspect.signature(ready_fn)
                if "voice_profile" in ready_sig.parameters:
                    is_ready = bool(ready_fn(voice_profile=profile))
                else:
                    is_ready = bool(ready_fn())
            except Exception:
                is_ready = False
            if not is_ready:
                return 0

        from openvts_live.tts.engine import ENGINE_NAME_FALLBACK

        raw_pitch = getattr(tts, "_pitch_shift", None)
        pitch = float(self.preset.pitch_shift if raw_pitch is None else raw_pitch)
        speed = float(getattr(self.preset, "speed", 1.0) or 1.0)
        warmed = 0
        for filler in self._ack_filler_pool()[:4]:
            if self._closed or self._turn_lock.locked() or self._tts_is_busy():
                break
            if self._ack_cache_prefix() != prefix:
                break
            key = (prefix, filler)
            if key in self._ack_cache:
                self._ack_cache.move_to_end(key)
                continue
            try:
                audio = await synth.synthesize_async(
                    filler,
                    voice_profile=profile,
                    speed=speed,
                    pitch_shift=pitch,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Ack filler pre-bake skipped for %r", filler, exc_info=True)
                continue
            if self._closed or self._ack_cache_prefix() != prefix:
                break
            samples = getattr(audio, "samples", None)
            sr = int(getattr(audio, "sample_rate", 0) or 0)
            engine_name = str(getattr(audio, "engine_name", "") or "")
            if (
                samples is None
                or sr <= 0
                or int(getattr(samples, "size", 0)) <= 0
                or engine_name == ENGINE_NAME_FALLBACK
            ):
                continue
            self._store_ack_cache(key, samples, sr)
            warmed += 1
        return warmed

    async def upgrade_active_voice_pack_if_needed(self) -> bool:
        """On-demand background upgrade for legacy file voice packs lacking frozen profiles."""
        if self._closed or self.repo is None or self.tts_service is None:
            return False
        synth = getattr(self.tts_service, "_synthesizer", None)
        freeze_fn = getattr(synth, "freeze_voice_feature", None)
        if synth is None or not callable(freeze_fn):
            return False
        if self._turn_lock.locked() or self._tts_is_busy():
            return False
        pack = self.repo.get_voice_pack(self.preset.voice_pack_id)
        if pack is None:
            return False
        from openvts_live.tts.denoise import DENOISE_ALGO_VERSION
        from openvts_live.tts.qwen_tts_engine import QwenTTSEngine
        from openvts_live.tts.voice_features import (
            QWEN_ENGINE_FAMILY,
            FrozenFeatureError,
            compute_model_fingerprint,
            compute_recipe_digest,
            frozen_feature_path,
            frozen_features_dir,
            load_and_verify_frozen_feature,
        )

        tracks = QwenTTSEngine._extract_file_tracks(pack)
        if not tracks:
            return False
        ready_fn = getattr(synth, "is_real_model_ready", None)
        if callable(ready_fn):
            try:
                if not bool(ready_fn(voice_profile=pack)):
                    return False
            except Exception:
                return False
        recipe_digest = compute_recipe_digest(tracks, denoise_version=DENOISE_ALGO_VERSION)
        frozen_ref, _err = QwenTTSEngine._extract_frozen_ref(pack)
        features_dir = frozen_features_dir(self.repo.base_dir)
        model_ref = str(getattr(synth, "base_model_id", "") or "")
        expected_fp = compute_model_fingerprint(model_ref) if model_ref else ""
        if frozen_ref is not None and (
            not frozen_ref.recipe_digest or frozen_ref.recipe_digest == recipe_digest
        ):
            try:
                load_and_verify_frozen_feature(
                    frozen_feature_path(features_dir, frozen_ref.feature_id),
                    expected_model_fingerprint=expected_fp or None,
                    expected_engine_family=QWEN_ENGINE_FAMILY,
                )
                return False
            except FrozenFeatureError:
                pass
        try:
            res = await asyncio.to_thread(
                freeze_fn,
                pack,
                features_dir=features_dir,
            )
        except Exception:
            logger.debug("On-demand voice pack freeze upgrade skipped", exc_info=True)
            return False
        ref_dict = res.get("feature_ref_dict") if isinstance(res, dict) else None
        if self._closed or not isinstance(ref_dict, dict):
            return False
        updated = self.repo.update_voice_pack_frozen_profile(
            pack.id,
            QWEN_ENGINE_FAMILY,
            ref_dict,
            expected_recipe_digest=recipe_digest,
        )
        if updated is not None and getattr(self.tts_service, "_voice_profile", None) is not None:
            cur_vp = self.tts_service._voice_profile
            if getattr(cur_vp, "id", None) == updated.id:
                self.tts_service._voice_profile = updated
        return updated is not None

    async def _run_idle_voice_tasks(self) -> None:
        if self._closed:
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.upgrade_active_voice_pack_if_needed()
        if self._closed:
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.warm_ack_fillers()

    def _schedule_idle_voice_tasks(self) -> None:
        if self._closed:
            return
        if self._ack_warmup_task is None or self._ack_warmup_task.done():
            self._ack_warmup_task = asyncio.create_task(
                self._run_idle_voice_tasks(),
                name="orch-idle-voice-tasks",
            )
            self._bg_tasks.add(self._ack_warmup_task)
            self._ack_warmup_task.add_done_callback(self._bg_tasks.discard)

    def _start_ack_filler(
        self,
        event: StreamEvent,
        state: _TurnSpeechState,
    ) -> asyncio.Task[None] | None:
        """Schedule a short "嗯？" if no reply audio starts soon after a mic utterance (R3)."""
        delay_ms = int(getattr(self.config.audio, "ack_filler_delay_ms", 0) or 0)
        if (
            delay_ms <= 0
            or self._closed
            or not self.auto_speak
            or self.tts_service is None
            or not self._is_mic_event(event)
        ):
            return None
        task = asyncio.create_task(
            self._run_ack_filler(delay_ms / 1000.0, state),
            name=f"orch-ack-{event.id[:8]}",
        )
        self._ack_tasks.add(task)
        task.add_done_callback(self._ack_tasks.discard)
        return task

    def _pick_ack_filler(self) -> str:
        pool = self._ack_filler_pool()
        choices = [f for f in pool if f != self._last_ack_filler] or pool
        filler = self._liveness_rng.choice(choices)
        self._last_ack_filler = filler
        return filler

    async def _run_ack_filler(self, delay_sec: float, state: _TurnSpeechState) -> None:
        try:
            await asyncio.sleep(delay_sec)
        except asyncio.CancelledError:
            return
        cancel_event = state.cancel_event
        if (
            state.reply_started
            or state.finished
            or self._closed
            or self.tts_service is None
            or (cancel_event is not None and cancel_event.is_set())
            or (
                self._active_cancel_event is not None
                and cancel_event is not None
                and self._active_cancel_event is not cancel_event
            )
            or self._tts_is_busy()
        ):
            return
        filler = self._pick_ack_filler()
        prefix = self._ack_cache_prefix()
        cached = self._ack_cache.get((prefix, filler)) if prefix is not None else None
        speak_prebaked = getattr(self.tts_service, "speak_prebaked", None)
        try:
            if cached is not None and callable(speak_prebaked):
                samples, sr = cached
                self._ack_cache.move_to_end((prefix, filler))
                await speak_prebaked(
                    samples,
                    sr,
                    display_text=filler,
                    engine_name="prebaked_ack",
                )
                return
            if not self._can_fallback_live_ack(self.tts_service):
                logger.debug("Skipping uncached ack filler %r to avoid blocking body TTS", filler)
                return
            # Plain speech: never recorded in memory and not a ``tts_speak`` tool event.
            await self.tts_service.speak(filler, wait_done=False)
        except Exception:
            logger.debug("Ack filler speech failed", exc_info=True)

    def _track_reply(
        self,
        entry_id: str,
        utterance_ids: list[str],
        *,
        force_interrupted: bool = False,
    ) -> None:
        """Watch the utterances of a recorded reply; amend memory if playback was cut (R6)."""
        tts = self.tts_service
        if tts is None or not callable(getattr(tts, "get_utterance_outcome", None)):
            return
        tracker = _ReplyTracker(
            entry_id=entry_id,
            utterance_ids=list(utterance_ids),
            force_interrupted=force_interrupted,
        )
        if self._finalize_reply_tracker(tracker):
            return
        self._reply_trackers.append(tracker)
        while len(self._reply_trackers) > _MAX_REPLY_TRACKERS:
            self._reply_trackers.pop(0)
        if callable(getattr(tts, "wait_utterance", None)):
            task = asyncio.create_task(
                self._watch_reply_tracker(tracker),
                name=f"orch-reply-watch-{entry_id[:8]}",
            )
            self._reply_watch_tasks.add(task)
            task.add_done_callback(self._reply_watch_tasks.discard)

    async def _watch_reply_tracker(self, tracker: _ReplyTracker) -> None:
        tts = self.tts_service
        if tts is None:
            return
        try:
            for utterance_id in tracker.utterance_ids:
                await tts.wait_utterance(utterance_id)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.debug("Reply tracker wait failed", exc_info=True)
            return
        if self._finalize_reply_tracker(tracker) and tracker in self._reply_trackers:
            self._reply_trackers.remove(tracker)

    def _finalize_reply_tracker(self, tracker: _ReplyTracker) -> bool:
        """Apply the played-text outcome once every utterance has finished; ``True`` if done."""
        if tracker.done:
            return True
        tts = self.tts_service
        getter = getattr(tts, "get_utterance_outcome", None) if tts is not None else None
        if not callable(getter):
            return False
        outcomes = [getter(uid) for uid in tracker.utterance_ids]
        if any(outcome is None for outcome in outcomes):
            return False
        tracker.done = True
        interrupted = tracker.force_interrupted or any(
            bool(outcome.get("interrupted")) for outcome in outcomes if outcome is not None
        )
        if not interrupted or not tracker.utterance_ids:
            return True
        played = strip_rich_text(
            "".join(str(o.get("played_text") or "") for o in outcomes if o is not None)
        ).strip()
        amended = self.memory_service.amend_interaction(
            self.preset,
            tracker.entry_id,
            content=_interrupted_memory_text(played),
            metadata_updates={"interrupted": True},
        )
        if amended:
            logger.info("Recorded interrupted reply in short-term memory (%d chars)", len(played))
        return True

    async def _settle_reply_trackers(self, *, wait: bool) -> None:
        """Finalize finished trackers before building the next prompt (optionally wait briefly).

        Mic turns preempt TTS first, so their interrupted utterances resolve almost
        immediately; a short bounded wait lets the next prompt see the interruption marker.
        """
        if not self._reply_trackers:
            return
        if wait:
            step = 0.02
            for _ in range(max(1, int(_TRACKER_SETTLE_SECONDS / step))):
                self._reply_trackers = [
                    t for t in self._reply_trackers if not self._finalize_reply_tracker(t)
                ]
                if not self._reply_trackers:
                    return
                await asyncio.sleep(step)
        self._reply_trackers = [
            t for t in self._reply_trackers if not self._finalize_reply_tracker(t)
        ]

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
        self._schedule_idle_voice_tasks()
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
            | set(self._reply_watch_tasks)
            | set(self._ack_tasks)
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
        self._reply_watch_tasks.difference_update(pending_tasks)
        self._ack_tasks.difference_update(pending_tasks)
        self._reply_trackers.clear()
        self.clear_ack_cache()

        if self._owns_memory:
            with contextlib.suppress(Exception):
                await self.memory_service.close()

        if self._owns_llm_client:
            with contextlib.suppress(Exception):
                await self.llm_client.aclose()


__all__ = [
    "DEFAULT_ACK_FILLERS",
    "DEFAULT_ERROR_FALLBACK_LINES",
    "INTERRUPTED_MARKER",
    "LiveSessionOrchestrator",
    "STATIC_RICH_TEXT_GUIDE",
    "STATIC_SYSTEM_PREFIX",
    "build_danmaku_adapters",
    "build_persona_system_prompt",
    "build_rag_context_text",
    "build_scheduler_config",
    "format_time_context",
    "parse_consolidation_json",
    "time_of_day_bucket",
]
