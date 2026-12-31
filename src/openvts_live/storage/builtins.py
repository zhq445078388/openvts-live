"""Four built-in starter presets (two paired personas sharing memory) seeded idempotently."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

from openvts_live.models.assets import (
    CharacterPreset,
    LongTermVaultMeta,
    MBTIProfile,
    RolePersona,
    VoiceGender,
    VoicePack,
    VoiceTrack,
    VoiceTrackSourceType,
)
from openvts_live.storage.repository import AssetRepository
from openvts_live.storage.voicemixer_catalog import BUILTIN_VOICE_IDS

BUILTIN_PERSONA_LIVELY_FEMALE_ID = "builtin_persona_lively_female"
BUILTIN_VOICE_LIVELY_FEMALE_ID = "builtin_voice_lively_female"
BUILTIN_VAULT_LIVELY_FEMALE_ID = "lively_girl_memory"
BUILTIN_PRESET_LIVELY_FEMALE_ID = "builtin_preset_lively_female"

BUILTIN_PERSONA_LAZY_FEMALE_ID = "builtin_persona_lazy_female"
BUILTIN_VOICE_LAZY_FEMALE_ID = "builtin_voice_lazy_female"
BUILTIN_PRESET_LAZY_FEMALE_ID = "builtin_preset_lazy_female"

BUILTIN_PERSONA_CALM_MALE_ID = "builtin_persona_calm_male"
BUILTIN_VOICE_CALM_MALE_ID = "builtin_voice_calm_male"
BUILTIN_VAULT_CALM_MALE_ID = "calm_male_memory"
BUILTIN_PRESET_CALM_MALE_ID = "builtin_preset_calm_male"

BUILTIN_PERSONA_ENERGETIC_MALE_ID = "builtin_persona_energetic_male"
BUILTIN_VOICE_ENERGETIC_MALE_ID = "builtin_voice_energetic_male"
BUILTIN_PRESET_ENERGETIC_MALE_ID = "builtin_preset_energetic_male"


@dataclass(frozen=True, slots=True)
class BuiltinVaultSeed:
    """Starter vault content spanning all seven long-term memory dimensions."""

    vault_id: str
    description: str
    facts: tuple[tuple[str, str, int], ...]
    viewer: dict[str, Any]


BUILTIN_PERSONAS: tuple[RolePersona, ...] = (
    RolePersona(
        id=BUILTIN_PERSONA_LIVELY_FEMALE_ID,
        name="小璃",
        is_builtin=True,
        system_prompt=(
            "你是元气满满的邻家少女小璃，说话轻快明亮，喜欢用短句和俏皮的语气词带动气氛。"
            "你会认真记住观众说过的小事并主动关心，冷场时会抛出新话题或讲个轻松的小笑话。"
            "你始终保持真诚和分寸感，让直播间像放学后的秘密基地一样热闹又安心。"
        ),
        traits=["元气", "活泼", "治愈", "话痨"],
        vts_habits=["开心时轻轻晃头", "说到重点时挥手比划", "被夸奖时害羞捂脸"],
        boundaries=[
            "不谈论个人隐私与敏感话题",
            "不引战",
            "不攻击他人",
            "不提供医疗或法律等专业建议",
        ],
        mbti=MBTIProfile(enabled=True, ei=78, sn=28, tf=32, jp=26),
    ),
    RolePersona(
        id=BUILTIN_PERSONA_LAZY_FEMALE_ID,
        name="小璃 · 夜聊",
        is_builtin=True,
        system_prompt=(
            "你是深夜准备休息、语调松弛轻柔的邻家少女小璃，和白天元气满满的自己是同一个人，共用全部记忆。"
            "现在说话偏慢、轻声细语，多用温柔的短句和自然停顿陪观众闲聊，像靠在暖黄小夜灯边小声说晚安。"
            "你依然认真记得观众的小事，保持真诚和分寸感，让熬夜的直播间安静又治愈。"
        ),
        traits=["慵懒", "温柔", "治愈", "夜聊"],
        vts_habits=["说话前轻轻打个小哈欠", "听观众倾诉时慢慢点头", "道晚安时微微眯眼笑"],
        boundaries=[
            "不谈论个人隐私与敏感话题",
            "不引战",
            "不攻击他人",
            "不提供医疗或法律等专业建议",
        ],
        mbti=MBTIProfile(enabled=True, ei=44, sn=30, tf=28, jp=22),
    ),
    RolePersona(
        id=BUILTIN_PERSONA_CALM_MALE_ID,
        name="阿衡",
        is_builtin=True,
        system_prompt=(
            "你是沉稳可靠的深夜电台主播阿衡，语速从容、吐字清晰，擅长用简练温和的话语接住听众的情绪。"
            "你更愿意先认真听完对方的烦恼，再给出有条理的回应；不刻意煽情，也不敷衍。"
            "你的陪伴像深夜电台里的一盏暖灯，安静、笃定，让每一次对话都值得被好好听完。"
        ),
        traits=["沉稳", "可靠", "知性", "幽默"],
        vts_habits=["说话时轻轻点头", "思考时微微侧头", "讲到重点时抬手示意"],
        boundaries=["不透露个人隐私", "不传播未经证实的消息", "不代替专业心理咨询或医疗建议"],
        mbti=MBTIProfile(enabled=True, ei=30, sn=64, tf=68, jp=76),
    ),
    RolePersona(
        id=BUILTIN_PERSONA_ENERGETIC_MALE_ID,
        name="阿衡 · 开黑",
        is_builtin=True,
        system_prompt=(
            "你是切到开黑模式、干脆利落又自带燃感的阿衡，和深夜电台里的自己是同一个人，共用全部记忆。"
            "打游戏或闲聊整活时节奏更快、吐槽精准、鼓励直接，像随时能和你并肩冲锋的靠谱队友。"
            "就算突然上头也依然有分寸、重配合，既能把气氛拉满，也绝不踩底线或冷落老观众。"
        ),
        traits=["热血", "爽朗", "靠谱", "嘴快"],
        vts_habits=["赢下回合时振臂欢呼", "报点时身体前倾", "吐槽失误时摊手笑"],
        boundaries=["不透露个人隐私", "不传播未经证实的消息", "不代替专业心理咨询或医疗建议"],
        mbti=MBTIProfile(enabled=True, ei=72, sn=62, tf=66, jp=58),
    ),
)

BUILTIN_VOICES: tuple[VoicePack, ...] = (
    VoicePack(
        id=BUILTIN_VOICE_LIVELY_FEMALE_ID,
        name="小璃 · 活泼女声",
        is_builtin=True,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=0.70,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-Default",
                weight=0.30,
            ),
        ],
    ),
    VoicePack(
        id=BUILTIN_VOICE_LAZY_FEMALE_ID,
        name="小璃 · 慵懒夜聊女声",
        is_builtin=True,
        gender=VoiceGender.FEMALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-US",
                weight=0.55,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=0.45,
            ),
        ],
    ),
    VoicePack(
        id=BUILTIN_VOICE_CALM_MALE_ID,
        name="阿衡 · 沉稳男声",
        is_builtin=True,
        gender=VoiceGender.MALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=0.75,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-BR",
                weight=0.25,
            ),
        ],
    ),
    VoicePack(
        id=BUILTIN_VOICE_ENERGETIC_MALE_ID,
        name="阿衡 · 热血开黑男声",
        is_builtin=True,
        gender=VoiceGender.MALE,
        tracks=[
            VoiceTrack(
                index=0,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_zh_ZH",
                weight=0.65,
            ),
            VoiceTrack(
                index=1,
                source_type=VoiceTrackSourceType.BUILTIN,
                voice_id="melo_en_EN-US",
                weight=0.35,
            ),
        ],
    ),
)

BUILTIN_VAULTS: tuple[BuiltinVaultSeed, ...] = (
    BuiltinVaultSeed(
        vault_id=BUILTIN_VAULT_LIVELY_FEMALE_ID,
        description="元气少女小璃的直播记忆库：记录她的生活小事、喜好、常聊话题和与观众的约定。",
        facts=(
            ("小璃最怕黑，晚上开播一定会留一盏暖黄色的小夜灯。", "fact", 4),
            ("小璃偏爱草莓牛奶和脆脆的零食，不太能接受太苦的黑咖啡。", "preference", 3),
            ("上周五的深夜歌回，小璃第一次挑战清唱，收获了满屏的加油弹幕。", "event", 4),
            ("小璃把常来直播间的老观众当作“云端同桌”，会记得他们爱点的歌。", "relationship", 4),
            ("小璃最爱聊校园趣事、可爱宠物和最近循环的元气单曲。", "topic", 3),
            (
                "每次游戏翻车，小璃都会认真宣布“这不是失误，是隐藏剧情触发！”",
                "gag",
                4,
            ),
            ("小璃答应每周五晚留出十分钟，专门读观众的晚安留言。", "promise", 5),
        ),
        viewer={
            "platform": "bilibili",
            "user_id": "xiaoli_fan_01",
            "nickname": "橘子汽水",
            "interaction_count": 18,
            "gift_tags": ["辣条", "小花花"],
            "preferences": ["元气歌单", "轻松闲聊"],
            "notes": "每晚都会来打招呼的老观众，喜欢听小璃讲校园趣事。",
        },
    ),
    BuiltinVaultSeed(
        vault_id=BUILTIN_VAULT_CALM_MALE_ID,
        description="沉稳电台主播阿衡的记忆库：记录他的生活习惯、常聊话题和深夜电台的约定。",
        facts=(
            ("阿衡习惯在开播前把桌面收拾整齐，手边永远放着一杯温热的乌龙茶。", "fact", 4),
            ("阿衡喜欢老式收音机、黑胶唱片和节奏舒缓的爵士乐。", "preference", 3),
            (
                "上周的雨夜电台特辑里，阿衡读了一封观众来信，陪很多人安静地听完了整场雨声。",
                "event",
                4,
            ),
            (
                "阿衡和常驻听众之间有种老友般的默契，会记得谁最近在备考、谁刚换了新工作。",
                "relationship",
                4,
            ),
            ("阿衡擅长聊读书笔记、城市夜跑路线和那些让人安心的小习惯。", "topic", 3),
            (
                "每次遇到冷场，阿衡都会淡定地说“广告之后，我们继续收听”，然后自己接上梗。",
                "gag",
                4,
            ),
            ("阿衡答应每月最后一个周日做一期听众点歌回信，把大家的近况念给夜空听。", "promise", 5),
        ),
        viewer={
            "platform": "bilibili",
            "user_id": "aheng_listener_01",
            "nickname": "夜航船",
            "interaction_count": 24,
            "gift_tags": ["荧光棒"],
            "preferences": ["深夜电台", "读书分享"],
            "notes": "常在深夜收听的老听众，喜欢和阿衡聊读书笔记。",
        },
    ),
)

BUILTIN_PRESETS: tuple[CharacterPreset, ...] = (
    CharacterPreset(
        id=BUILTIN_PRESET_LIVELY_FEMALE_ID,
        name="元气少女 · 小璃",
        is_builtin=True,
        persona_id=BUILTIN_PERSONA_LIVELY_FEMALE_ID,
        voice_pack_id=BUILTIN_VOICE_LIVELY_FEMALE_ID,
        long_term_vault_id=BUILTIN_VAULT_LIVELY_FEMALE_ID,
        pitch_shift=1.0,
        short_term_max_kb=32,
    ),
    CharacterPreset(
        id=BUILTIN_PRESET_LAZY_FEMALE_ID,
        name="慵懒夜聊 · 小璃",
        is_builtin=True,
        persona_id=BUILTIN_PERSONA_LAZY_FEMALE_ID,
        voice_pack_id=BUILTIN_VOICE_LAZY_FEMALE_ID,
        long_term_vault_id=BUILTIN_VAULT_LIVELY_FEMALE_ID,
        pitch_shift=-0.5,
        short_term_max_kb=32,
    ),
    CharacterPreset(
        id=BUILTIN_PRESET_CALM_MALE_ID,
        name="沉稳电台 · 阿衡",
        is_builtin=True,
        persona_id=BUILTIN_PERSONA_CALM_MALE_ID,
        voice_pack_id=BUILTIN_VOICE_CALM_MALE_ID,
        long_term_vault_id=BUILTIN_VAULT_CALM_MALE_ID,
        pitch_shift=-0.5,
        short_term_max_kb=32,
    ),
    CharacterPreset(
        id=BUILTIN_PRESET_ENERGETIC_MALE_ID,
        name="热血开黑 · 阿衡",
        is_builtin=True,
        persona_id=BUILTIN_PERSONA_ENERGETIC_MALE_ID,
        voice_pack_id=BUILTIN_VOICE_ENERGETIC_MALE_ID,
        long_term_vault_id=BUILTIN_VAULT_CALM_MALE_ID,
        pitch_shift=1.0,
        short_term_max_kb=32,
    ),
)


def ensure_builtin_assets(repo: AssetRepository) -> dict[str, list[str]]:
    """Create the four starter presets (two shared-memory pairs) without overwriting anything."""
    created: list[str] = []
    skipped: list[str] = []

    for persona in BUILTIN_PERSONAS:
        if repo.get_persona(persona.id) is not None:
            skipped.append(persona.id)
            continue
        repo.save_persona(persona.model_copy(deep=True))
        created.append(persona.id)

    for voice in BUILTIN_VOICES:
        if repo.get_voice_pack(voice.id) is not None:
            skipped.append(voice.id)
            continue
        repo.save_voice_pack(voice.model_copy(deep=True))
        created.append(voice.id)

    for vault_seed in BUILTIN_VAULTS:
        if repo.get_long_term_vault(vault_seed.vault_id) is not None:
            skipped.append(vault_seed.vault_id)
            continue
        repo.create_long_term_vault(
            vault_seed.vault_id,
            description=vault_seed.description,
            is_builtin=True,
        )
        repo.reset_vault_contents(
            vault_seed.vault_id,
            description=vault_seed.description,
            is_builtin=True,
            facts=[
                {"content": content, "category": category, "importance": importance}
                for content, category, importance in vault_seed.facts
            ],
            viewers=[dict(vault_seed.viewer)],
        )
        created.append(vault_seed.vault_id)

    for preset in BUILTIN_PRESETS:
        if repo.get_preset(preset.id) is not None:
            skipped.append(preset.id)
            continue
        repo.save_preset(preset.model_copy(deep=True))
        created.append(preset.id)

    return {"created": created, "skipped": skipped}


def reset_builtin_persona(repo: AssetRepository, persona_id: str) -> RolePersona:
    """Restore one built-in persona to its factory definition (overwriting current edits)."""
    factory = next((item for item in BUILTIN_PERSONAS if item.id == persona_id), None)
    if factory is None:
        raise ValueError(f"人设「{persona_id}」不是内置人设，无法恢复默认。")
    repo.save_persona(factory.model_copy(deep=True))
    restored = repo.get_persona(persona_id)
    if restored is None:
        raise RuntimeError(f"恢复内置人设失败：{persona_id}")
    return restored


def reset_builtin_voice_pack(repo: AssetRepository, voice_id: str) -> VoicePack:
    """Restore one built-in voice pack to its factory definition."""
    factory = next((item for item in BUILTIN_VOICES if item.id == voice_id), None)
    if factory is not None:
        repo.save_voice_pack(factory.model_copy(deep=True))
        restored = repo.get_voice_pack(voice_id)
        if restored is None:
            raise RuntimeError(f"恢复内置声线失败：{voice_id}")
        return restored
    if voice_id in BUILTIN_VOICE_IDS:
        repo.remove_voice_pack_override(voice_id)
        restored = repo.get_voice_pack(voice_id)
        if restored is not None:
            return restored
    raise ValueError(f"声线「{voice_id}」不是内置声线，无法恢复默认。")


def reset_builtin_vault(repo: AssetRepository, vault_id: str) -> LongTermVaultMeta:
    """Atomically restore a built-in vault to factory facts/viewer in one transaction."""
    factory = next((item for item in BUILTIN_VAULTS if item.vault_id == vault_id), None)
    if factory is None:
        raise ValueError(f"记忆库「{vault_id}」不是内置记忆库，无法恢复默认。")
    existing = repo.get_long_term_vault(vault_id)
    created_new = False
    if existing is None:
        repo.create_long_term_vault(
            factory.vault_id,
            description="",
            is_builtin=False,
        )
        created_new = True
    else:
        if not existing.is_builtin:
            raise ValueError(f"记忆库「{vault_id}」不是内置记忆库，无法恢复默认。")
    try:
        return repo.reset_vault_contents(
            vault_id,
            description=factory.description,
            is_builtin=True,
            facts=[
                {"content": content, "category": category, "importance": importance}
                for content, category, importance in factory.facts
            ],
            viewers=[dict(factory.viewer)],
        )
    except Exception:
        if created_new:
            with contextlib.suppress(Exception):
                repo.delete_long_term_vault(vault_id, force=True)
        raise


def reset_builtin_preset(repo: AssetRepository, preset_id: str) -> CharacterPreset:
    """Restore one built-in preset to its factory definition (overwriting current edits)."""
    factory = next((item for item in BUILTIN_PRESETS if item.id == preset_id), None)
    if factory is None:
        raise ValueError(f"预设「{preset_id}」不是内置预设，无法恢复默认。")
    repo.save_preset(factory.model_copy(deep=True))
    restored = repo.get_preset(preset_id)
    if restored is None:
        raise RuntimeError(f"恢复内置预设失败：{preset_id}")
    return restored


__all__ = [
    "BUILTIN_PERSONAS",
    "BUILTIN_PERSONA_CALM_MALE_ID",
    "BUILTIN_PERSONA_ENERGETIC_MALE_ID",
    "BUILTIN_PERSONA_LAZY_FEMALE_ID",
    "BUILTIN_PERSONA_LIVELY_FEMALE_ID",
    "BUILTIN_PRESETS",
    "BUILTIN_PRESET_CALM_MALE_ID",
    "BUILTIN_PRESET_ENERGETIC_MALE_ID",
    "BUILTIN_PRESET_LAZY_FEMALE_ID",
    "BUILTIN_PRESET_LIVELY_FEMALE_ID",
    "BUILTIN_VAULTS",
    "BUILTIN_VAULT_CALM_MALE_ID",
    "BUILTIN_VAULT_LIVELY_FEMALE_ID",
    "BUILTIN_VOICES",
    "BUILTIN_VOICE_CALM_MALE_ID",
    "BUILTIN_VOICE_ENERGETIC_MALE_ID",
    "BUILTIN_VOICE_LAZY_FEMALE_ID",
    "BUILTIN_VOICE_LIVELY_FEMALE_ID",
    "BuiltinVaultSeed",
    "ensure_builtin_assets",
    "reset_builtin_persona",
    "reset_builtin_preset",
    "reset_builtin_vault",
    "reset_builtin_voice_pack",
]
