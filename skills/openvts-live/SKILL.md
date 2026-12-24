---
name: openvts-live
description: Drive and configure OpenVTS-Live through its MCP server. Use when turning VODs, novels, or stream notes into a persona, preset, original MeloTTS / OpenVoice V2 voice blend, LLM API configuration, long-term vault/lore, or cleaned memory. Covers VOD-to-preset, character creation, voice tuning, API settings, vault management, and short-term-to-long-term memory consolidation.
---

# OpenVTS-Live Agent Skill

OpenVTS-Live is a local-first AI VTuber runtime: it connects direct multi-protocol LLM APIs, original multi-track OpenVoice V2 + MeloTTS blending (low tier default), SQLite short-term and long-term memory, VTube Studio control, and a headless MCP server. This Skill teaches an external AI assistant (Claude Code, Codex, Cursor, Cindy, OpenClaw, or any MCP-capable Agent) to manage characters, presets, voices, APIs, and memory safely.

## Connect

Preferred connection (stdio, zero stdout pollution; logs go to stderr only):

```bash
openvts-live mcp --data-dir "<data_dir>"
```

The MCP server exposes 38 tools plus the `vts://state` resource. Every tool description and parameter contract is generated from `src/openvts_live/mcp_server/tool_docs.py`; treat the live MCP schema as the final authority.

If MCP is not connected, use the portable files described in [references/formats.md](references/formats.md) instead: `.preset.yaml`, `.role.yaml`, `.voice.json`, and `.vault.json`. Never write into a running preset/vault directory while OpenVTS-Live is using it; prefer MCP.

## Tool Cheat-Sheet

Use these exact tool names (do not invent aliases):

| Group | Tools |
| --- | --- |
| Runtime avatar | `vts_get_state`, `vts_set_emotion`, `vts_perform_action`, `vts_set_parameters`, `vts_list_parameters`, `vts_trigger_hotkey`, `vts_move_model` |
| Speech | `tts_speak`, `tts_stop`, `tts_get_status` |
| Memory | `memory_get_pending_short_term`, `memory_commit_long_term`, `memory_search`, `memory_search_short_term`, `memory_get_viewer_context` |
| LLM config | `config_get_llm`, `config_update_llm`, `config_test_llm` |
| Presets | `preset_list`, `preset_get`, `preset_create`, `preset_update`, `preset_export` |
| Personas | `persona_list`, `persona_create`, `persona_get_draft`, `persona_update_fields` |
| Voices | `voice_list_builtin_catalog`, `voice_list`, `voice_get`, `voice_create`, `voice_update`, `voice_delete` |
| Vaults | `vault_list`, `vault_create`, `vault_list_facts`, `vault_add_facts` |
| Lore | `lore_add_document` |

## Core Rules

- **Secret safety**: `config_get_llm`, `config_update_llm`, `config_test_llm`, and `preset_export` redact API keys, bearer tokens, cookies, query secrets, and URL userinfo. Never ask the user to paste secrets into chat, never print or echo a raw key, and never write a key into a persona, vault, Skill file, or preset export. For `config_update_llm.api_key`, omit or pass `null` to keep the saved key, `""` to clear it, and a non-empty string only when explicitly supplied by the user.
- **Vault collision protection**: call `vault_list` before `vault_create`. Vault names are normalized (case, whitespace, trailing `.db`, traversal segments, reserved names). `vault_create` is exclusive and never overwrites an existing `.db`; if it returns a collision, choose a distinct name or attach the existing vault via its `id`.
- **Strict 7 memory dimensions**: every fact uses exactly one of `fact`, `preference`, `event`, `relationship`, `topic`, `gag`, `promise` (Chinese labels `事实`, `偏好`, `事件`, `关系`, `话题`, `直播间梗`, `承诺待办` are accepted and normalized). `importance` is an integer 1–5.
- **MBTI bounds**: `ei`, `sn`, `tf`, `jp` are integers 0–100; `enabled` is boolean. Do not invent out-of-range values.
- **Original voice blending only**: use `voice_list_builtin_catalog` to choose 2–3 original MeloTTS voices, then `voice_create` with positive weights (0 < weight <= 2.0) and tune pitch/speed. Never claim or implement 1:1 personal voice cloning. Local file tracks are allowed only as explicitly validated references; prefer the built-in catalog.
- **Built-in asset safety**: built-in personas, voices, vaults, and presets may be edited with their built-in flag preserved, but deletion raises an error. Do not try to bypass built-in guards.
- **VTS profile rule**: check `vts_get_state.tracking_profile`. Use `ios` for standard iOS tracking and `vbridger` for ARKit/VBridger mouth and expressive parameters; never assume VB-only parameters exist in `ios` mode.
- **Content safety default**: `persona_create` defaults `filter_profanity_and_nsfw=true`. Only turn it off when the user explicitly asks; explain the tradeoff plainly.
- **Preset activation**: `preset_create` and `preset_update` default to `set_active=false`. Confirm with the user before switching the live active preset.

## Workflows

- Flagship VOD/资料 → 人设 → 声线 → 记忆库 → 预设: [references/workflows.md](references/workflows.md#workflow-a--vod-资料--人设--声线--记忆库--预设)
- Configure and test an LLM API safely: [references/workflows.md](references/workflows.md#workflow-b--配置并测试大模型接口)
- Clean pending short-term memory into a chosen long-term vault: [references/workflows.md](references/workflows.md#workflow-c--短期记忆整理到长期记忆库)
- Handle huge novels/VOD transcripts safely outside the runtime: [references/workflows.md](references/workflows.md#workflow-d--大文档和长篇小说)
- Exact portable file schemas, 7 categories, and MBTI bounds: [references/formats.md](references/formats.md)

## Response Style

Report what changed with concrete IDs and numbers (for example preset ID, voice blend weights, vault key, fact count, ping latency). State clearly when you only inspected data or when you need the user to confirm activation. Do not claim a tool succeeded unless its returned `ok` / count / status fields confirm it.
