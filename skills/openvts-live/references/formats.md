# OpenVTS-Live Portable Formats

These schemas were verified against `src/openvts_live/storage/repository.py` import/export parsers. Use MCP tools for live changes; use these files only as a portable fallback or backup.

## Memory Categories (strict 7 dimensions)

| Key | Chinese label | Meaning |
| --- | --- | --- |
| `fact` | 事实 | Stable factual knowledge |
| `preference` | 偏好 | Likes, dislikes, habits, tastes |
| `event` | 事件 | Something that happened |
| `relationship` | 关系 | People/characters and their dynamics |
| `topic` | 话题 | Recurring conversation themes |
| `gag` | 直播间梗 | Running jokes and catchphrases |
| `promise` | 承诺待办 | Promises, plans, follow-ups |

`normalize_memory_category()` accepts either the key or its Chinese label and always stores the canonical key. Any other value is rejected. Importance is an integer `1–5`.

## MBTI Bounds

```yaml
mbti:
  enabled: true
  ei: 50   # 0..100, integer; <50 = I, >50 = E
  sn: 50   # 0..100, integer; <50 = N, >50 = S
  tf: 50   # 0..100, integer; <50 = F, >50 = T
  jp: 50   # 0..100, integer; <50 = P, >50 = J
```

Each axis must be an integer (not boolean, not float) from 0 to 100 inclusive. `enabled` must be boolean. `compute_mbti_code()` treats 50 as a right-pole tie-break; all 50s read as `均衡`.

## `.role.yaml` — Persona

Fields match `RolePersona` (`extra="forbid"`):

```yaml
id: star_host
name: 小星
is_builtin: false
filter_profanity_and_nsfw: true
system_prompt: |
  你是温柔的夜聊主播小星，会记住观众说过的小事并认真回应。
traits:
  - 温柔
  - 幽默
vts_habits:
  - 说话时轻轻点头
boundaries:
  - 不谈隐私
  - 不引战
mbti:
  enabled: true
  ei: 78
  sn: 28
  tf: 32
  jp: 26
```

Notes:
- `id` must be a safe asset id (letters, digits, `_`, `-`; no traversal or illegal filename characters).
- `name` is required and non-empty.
- `mbti` may be `null` when the persona has no sliders.
- Exported built-in personas are marked `is_builtin: false`; imports create custom copies. `vault_list_facts` / `vault_add_facts` are the live counterparts for memory, while `persona_list` / `persona_create` / `persona_get_draft` / `persona_update_fields` manage personas.

## `.voice.json` — Voice Pack

Fields match `VoicePack`:

```json
{
  "id": "voice_soft_light",
  "name": "清亮温柔混音",
  "is_builtin": false,
  "gender": "female",
  "description": "清亮与温柔各占一半，适合夜聊",
  "tracks": [
    {
      "index": 0,
      "source_type": "builtin",
      "voice_id": "melo_zh_ZH",
      "file_paths": [],
      "weight": 0.6
    },
    {
      "index": 1,
      "source_type": "builtin",
      "voice_id": "zf_002",
      "file_paths": [],
      "weight": 0.4
    }
  ]
}
```

Notes:
- `gender` is `female`, `male`, or `mixed`. MCP `voice_create` accepts `neutral` as an alias for `mixed`.
- `source_type` is `builtin`, `files`, or `empty`.
- For `builtin`, `voice_id` must exist in the 7-voice MeloTTS catalog (`voice_list_builtin_catalog`). For `files`, `file_paths` must be non-empty (MCP validates files exist).
- `weight` must be `> 0.0` and `<= 2.0`; the model schema allows 0 for empty UI tracks, but MCP voice creation rejects non-positive weights.
- Export/import strips raw local file paths for transfer and forces `is_builtin: false` on imported copies.
- `.voicepack` is a ZIP with manifest `manifest.json` (or a plain JSON `.voice.json`). MCP tools: `voice_list`, `voice_get`, `voice_create`, `voice_update`, `voice_delete`.

## `.vault.json` — Long-Term Vault

Fields match `parse_vault_bundle()` / `_build_vault_bundle()`:

```json
{
  "schema_version": 1,
  "kind": "openvts_vault",
  "name": "star_host_memory",
  "description": "小星的直播长期记忆库",
  "facts": [
    {
      "content": "小星喜欢草莓牛奶",
      "category": "preference",
      "importance": 4,
      "source_note": "VOD-001"
    },
    {
      "content": "小星答应每周五读晚安留言",
      "category": "promise",
      "importance": 5
    }
  ],
  "viewers": [
    {
      "platform": "bilibili",
      "user_id": "fan_001",
      "nickname": "橘子汽水",
      "interaction_count": 18,
      "gift_tags": ["小花花"],
      "preferences": ["元气歌单"],
      "notes": "每晚都会来打招呼的老观众"
    }
  ]
}
```

Notes:
- `schema_version` must be `1` and `kind` must be `openvts_vault`.
- `name` is normalized to a safe lowercase vault key (trailing `.db` stripped).
- Fact `category` must be one of the 7 keys/labels; `importance` is integer `1–5`.
- Optional `source_note` stores provenance (for example a VOD ID or transcript title).
- `viewers[].platform` and `viewers[].user_id` are required; `interaction_count` is a non-negative integer.
- Live MCP tools: `vault_list`, `vault_create`, `vault_list_facts`, `vault_add_facts`, `lore_add_document`, and `memory_commit_long_term`.

## `.preset.yaml` — Self-Contained Preset Bundle

Top-level schema produced by `preset_export` / `export_preset_yaml()` and consumed by `parse_preset_bundle()`:

```yaml
schema_version: 1
kind: openvts_preset
preset:
  name: 小星夜聊
  persona_id: star_host
  voice_pack_id: voice_soft_light
  long_term_vault_id: star_host_memory
  pitch_shift: 1.0        # -6.0..6.0 semitones; MCP calls this pitch_semitones
  speed: 1.0              # 0.5..2.0
  short_term_limit: 30    # integer 10..200
  consolidation_mode: llm_api   # llm_api | mcp_external
  consolidation_model_override: null
  notes: ""
persona:
  id: star_host
  name: 小星
  is_builtin: false
  filter_profanity_and_nsfw: true
  system_prompt: 夜聊主播
  traits: [温柔, 幽默]
  vts_habits: [说话时轻轻点头]
  boundaries: [不谈隐私]
  mbti:
    enabled: true
    ei: 78
    sn: 28
    tf: 32
    jp: 26
voice_pack:
  id: voice_soft_light
  name: 清亮温柔混音
  is_builtin: false
  gender: female
  description: 清亮与温柔各占一半
  tracks:
    - index: 0
      source_type: builtin
      voice_id: melo_zh_ZH
      file_paths: []
      weight: 0.6
    - index: 1
      source_type: builtin
      voice_id: zf_002
      file_paths: []
      weight: 0.4
vault:
  name: star_host_memory
  description: 小星的直播长期记忆库
  facts:
    - content: 小星喜欢草莓牛奶
      category: preference
      importance: 4
  viewers: []
```

Notes:
- `schema_version` must be `1` and `kind` must be `openvts_preset`.
- `persona`, `voice_pack`, and `vault` may be `null` when exporting references only (`preset_export(include_components=false)`).
- Asset IDs must be safe; invalid references are rejected by `preset_create` / `preset_update`.
- `pitch_shift` in the YAML is the persisted semitone field; MCP exposes it as `pitch_semitones` and maps it directly.
- `preset_export` redacts secret-like text and never embeds LLM API keys. Built-in targets remain built-in; imported assets are copied as custom.
- Live MCP tools: `preset_list`, `preset_get`, `preset_create`, `preset_update`, `preset_export`.
