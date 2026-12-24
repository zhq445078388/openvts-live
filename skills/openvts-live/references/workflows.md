# OpenVTS-Live Workflows

Read [SKILL.md](../SKILL.md) first. All tool names below match `src/openvts_live/mcp_server/tool_docs.py`.

## Workflow A — VOD / 资料 → 人设 → 声线 → 记忆库 → 预设

User trigger (flagship):

> “去，看这个主播的历史录播，把她的性格什么的总结一下在这个软件里面给我创建一个对应的预设，声音尽量贴近一点”

1. **Gather source material**
   - Read the VOD transcript, subtitles, stream notes, novel excerpts, or user-provided files with your own tools. Do not dump a huge raw transcript into MCP calls.
   - Extract concise evidence into four buckets: personality/traits, catchphrases/speaking style, habits/expression cues, boundaries/do-not-discuss topics. Avoid one-off noise from a single stream.
2. **Pick original voices**
   - Call `voice_list_builtin_catalog` (optional filters: `gender`, `language`, `search`, `limit`) and choose 2–3 original MeloTTS voices whose gender, language, and style tags fit the target.
   - Create a reusable blend with `voice_create`: positive weights summing roughly to 1.0 (for example 0.6/0.4), optional description and gender. Built-in voice IDs must exist in the catalog.
   - Never attempt 1:1 personal cloning. If the user asks for a “voice clone”, explain that OpenVTS-Live supports original multi-voice blending plus pitch/speed tuning only.
3. **Create the persona**
   - Call `persona_create` with `name`, `traits`, `habits` (maps to `vts_habits`), `boundaries`, `system_prompt`, `mbti` (each axis 0–100), and `filter_profanity_and_nsfw` (default `true`).
   - Keep the system prompt grounded in observed speech style and boundaries; do not invent private facts.
4. **Create the long-term vault safely**
   - Call `vault_list` first. If a suitable vault already exists, reuse its `id`; never create a normalized duplicate.
   - Otherwise call `vault_create` with a new name and description.
   - Add clean, durable facts with `vault_add_facts` (strict 7 categories and importance 1–5). Prefer 8–20 high-signal facts over a raw dump.
   - Optionally ingest a condensed VOD/worldbuilding summary with `lore_add_document` using `source_type="vod_summary"` (or `worldbuilding` / `agent_notes`). The workspace Lore RAG store is shared across vaults and persists title/content chunks; `source_type` is returned as requested metadata and is not stored in the RAG schema.
5. **Assemble the preset**
   - Call `preset_create` with `name`, `persona_id`, `voice_pack_id`, `long_term_vault_id`, `pitch_semitones` (-6.0 to 6.0), `speed` (0.5 to 2.0), optional `notes`, and `set_active=false` unless the user asked to switch immediately.
   - Validate the result with `preset_get` and optionally `preset_export` (`include_components=true`) for a portable backup.
6. **Summarize to the user**
   - Report preset name/ID, persona traits, voice blend with voice IDs/weights, pitch/speed, vault name/fact count, and whether it is active. Do not activate a live preset without confirmation.

### Follow-up edits

- Persona fields: `persona_get_draft` → `persona_update_fields` (use `mode="merge"`/`"append"` for incremental edits, `"replace"` for overwrites).
- Voice tuning: `voice_list` / `voice_get` → `voice_update` (preserves built-in flag). Delete only custom packs; `voice_delete` rejects built-in packs and referenced packs unless `force=true`.
- Preset tuning: `preset_update` for name, persona, voice, vault, pitch, speed, notes, or active status.

## Workflow B — 配置并测试大模型接口

1. Call `config_get_llm` to read the current provider, protocol, base URL, configured-key flag, models, and thinking efforts. The response is always redacted; never ask for or repeat the raw key.
2. If the user supplies a new key, pass it only to `config_update_llm.api_key`. Use `null`/`omit` to keep an existing key and `""` to clear it.
3. Update only what is needed with `config_update_llm`: `provider_id`, `protocol`, `base_url`, task models, and task thinking efforts (`auto`, `off`, `low`, `medium`, `high`). The backend normalizes the URL and saves atomically.
4. Call `config_test_llm` (default `timeout_seconds=10`). Prefer saved config; optional preview overrides are not persisted. Confirm `ok=true`, redacted `normalized_url`, latency, and message.
5. Report only the redacted snapshot and connection result. Never echo secrets in the final answer.

## Workflow C — 短期记忆整理到长期记忆库

1. Call `memory_get_pending_short_term` for the preset and inspect returned entries. If there are none, report that instead of inventing facts.
2. Clean with your own reasoning:
   - Deduplicate repeated statements and merge near-duplicates.
   - Assign exactly one of the 7 dimensions: `fact`, `preference`, `event`, `relationship`, `topic`, `gag`, `promise`.
   - Set importance 1–5; keep only stable, useful memories. Drop transient noise unless it is an event/promise.
   - Optionally collect viewer-profile updates (`platform`, `user_id`, nickname/notes/preferences/gift tags).
3. Call `memory_commit_long_term` with `preset_id`, cleaned `facts`, optional `viewer_updates`, `mark_consolidated_ids`, and optional `vault_id` to target a specific existing vault. When `vault_id` is omitted, the backend uses the preset's mounted vault.
4. The commit is idempotent for identical retries; inspect `facts_committed`, `consolidated_ids_marked`, and `already_applied`.
5. Verify with `memory_search` on the target vault (or `vault_list_facts` for direct inspection). Report counts and the target vault ID.

## Workflow D — 大文档和长篇小说

OpenVTS-Live no longer ships a built-in chunked distiller. For huge documents (novels, multi-hour VOD transcripts, 10+ MB lore dumps):

1. The **external Agent** reads/chunks/summarizes the source outside the runtime. Never send a huge raw file in one MCP call; the MCP payload is not a document-processing pipeline.
2. Produce three clean artifacts:
   - persona fields (traits, habits, boundaries, system prompt, MBTI 0–100),
   - a small set of durable vault facts (7 dimensions, importance 1–5),
   - a condensed lore summary suitable for `lore_add_document`.
3. Save the cleaned artifacts through `persona_create` / `persona_update_fields`, `vault_add_facts`, and `lore_add_document`.
4. If you need exhaustive retrieval later, keep chunks short and source-specific in `lore_add_document` titles; re-ingesting the same title replaces that source idempotently.
5. Summarize compression decisions (what was kept/dropped) so the user can correct boundaries or facts.
