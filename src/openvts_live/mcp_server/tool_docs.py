"""Single-source tool contracts shared by MCP server and in-process LiveAgent.

Pure stdlib and PySide6-free so both headless and desktop runtimes can import it.
"""

from __future__ import annotations

from typing import Any

from openvts_live.models.vts import (
    DEFAULT_SURPRISED_MOUTH_HOLD_SEC,
    format_recommended_action_durations,
    format_recommended_emotion_durations,
)
from openvts_live.tts.speech_style import SPEECH_STYLE_IDS

_RECOMMENDED_ACTION_DURATIONS_TEXT = format_recommended_action_durations()
_RECOMMENDED_EMOTION_DURATIONS_TEXT = format_recommended_emotion_durations()
_SPEECH_STYLE_IDS_TEXT = ", ".join(SPEECH_STYLE_IDS)

MCP_TOOL_NAMES: tuple[str, ...] = (
    "vts_get_state",
    "vts_set_emotion",
    "vts_perform_action",
    "vts_set_parameters",
    "vts_list_parameters",
    "vts_trigger_hotkey",
    "vts_move_model",
    "tts_speak",
    "tts_stop",
    "tts_get_status",
    "memory_get_pending_short_term",
    "memory_commit_long_term",
    "memory_search",
    "memory_search_short_term",
    "memory_get_viewer_context",
    "config_get_llm",
    "config_update_llm",
    "config_test_llm",
    "preset_list",
    "preset_get",
    "preset_create",
    "preset_update",
    "preset_export",
    "persona_list",
    "persona_create",
    "persona_get_draft",
    "persona_update_fields",
    "voice_list_builtin_catalog",
    "voice_list",
    "voice_get",
    "voice_create",
    "voice_update",
    "voice_delete",
    "vault_list",
    "vault_create",
    "vault_list_facts",
    "vault_add_facts",
    "lore_add_document",
)

AGENT_EXTRA_TOOL_NAMES: tuple[str, ...] = ("vts_activate_expression",)
ALL_TOOL_NAMES: tuple[str, ...] = MCP_TOOL_NAMES + AGENT_EXTRA_TOOL_NAMES

MCP_SERVER_INSTRUCTIONS = "\n".join(
    [
        "OpenVTS-Live MCP server — runtime avatar/TTS plus full asset, config, and memory "
        "management tools (38 tools + vts://state resource).",
        "",
        "## Tool groups",
        "- vts_* (7 tools + vts://state resource): inspect and control the Live2D avatar. "
        "vts_get_state returns connection/auth/model state, parameters, hotkeys, expressions, "
        "active emotion/actions, and tracking_profile; vts_set_emotion, vts_perform_action, "
        "vts_set_parameters, vts_list_parameters, vts_trigger_hotkey, and vts_move_model drive "
        "the avatar.",
        "- tts_* (3 tools): synthesize/queue speech (tts_speak), interrupt playback (tts_stop), "
        "and inspect playback/queue status (tts_get_status). tts_speak accepts speech_style "
        f"({_SPEECH_STYLE_IDS_TEXT}, default normal): normal is untouched; tongue_out gives "
        "softened sibilants with an airy lisp while keeping vowels bright; cheek_puff gives "
        "a steep low-pass, warm 260-550 Hz cavity resonance, and softened attacks.",
        "- memory_* (5 tools): read pending short-term entries (memory_get_pending_short_term), "
        "commit long-term facts/viewer updates (memory_commit_long_term, optional target "
        "vault_id), search long-term memory (memory_search), search local short-term dialogue "
        "(memory_search_short_term), and fetch a viewer continuity snapshot "
        "(memory_get_viewer_context).",
        "- config_* (3 tools): read a secret-redacted LLM snapshot (config_get_llm), update "
        "provider/protocol/base_url/models/thinking effort/API key safely (config_update_llm; "
        "api_key=None keeps, '' clears), and test connectivity (config_test_llm).",
        "- preset_* (5 tools): list/get/create/update/export CharacterPreset definitions "
        "linking persona, voice pack, and long-term vault.",
        "- persona_* (4 tools): list/create personas (persona_list, persona_create) and read/"
        "patch the editable persona draft (persona_get_draft, persona_update_fields).",
        "- voice_* (6 tools): inspect the built-in ZH/EN catalog voices "
        "(voice_list_builtin_catalog), manage saved voice packs (voice_list/get/create/update/"
        "delete). GPT-SoVITS v2ProPlus / CosyVoice3 / IndexTTS 2.5 support up to 12-track blending and ZH/EN output.",
        "- vault_* (4 tools): list/create long-term vaults (vault_list, vault_create with "
        "exclusive collision protection), list/add validated facts across the 7 memory "
        "dimensions (vault_list_facts, vault_add_facts).",
        "- lore_* (1 tool): ingest worldbuilding/VOD summary text into the workspace Lore RAG "
        "store after validating vault_id (lore_add_document).",
        "",
        "## VTS dual-profile rule",
        "Always check vts_get_state.tracking_profile before assuming how parameters behave:",
        "- 'ios' (default): standard VTube Studio/iOS tracking. Automatic idle, speech, emotion, "
        "and action frames NEVER emit VBridger-only parameters (JawOpen, MouthX, MouthPucker, "
        "MouthShrug, CheekPuff, TongueOut, BrowInnerUp, EyeSquintLeft/Right, etc.); expressive "
        "actions fall back gracefully to standard Live2D channels. VB-only names appear in ios "
        "output only when explicitly supplied through vts_set_parameters.",
        "- 'vbridger': full ARKit/VBridger output. Missing VB parameters (including TongueOut "
        "and CheekPuff) are discovered or safely auto-created when auto-create is enabled, and "
        "expressive actions drive TongueOut, CheekPuff, MouthPucker, MouthShrug, MouthX, "
        "JawOpen, EyeSquintLeft, and related channels automatically.",
        "- Expressive actions tongue_out, pout, cheek_puff, silly_face, and wink (along with "
        "nod, shake_head, tilt_head, sway_lr, bounce_ud, shiver, and surprise_jump) work in "
        "BOTH 'ios' and 'vbridger' profiles.",
        "- Action duration rule: omit duration (or pass null) to use the action's recommended "
        f"single-shot duration ({_RECOMMENDED_ACTION_DURATIONS_TEXT}); duration=0 holds the "
        "steady pose indefinitely until replaced (clear_previous=true) or cleared; duration>0 "
        "(0.0-60.0) plays for N seconds and returns smoothly to neutral. hold=true also keeps "
        "the steady pose past its motion cycle.",
        "- Emotion duration rule: omit duration (or pass null) to use the active persona's "
        f"default auto-return duration ({_RECOMMENDED_EMOTION_DURATIONS_TEXT}; surprised also "
        f"keeps its open-mouth gasp for DEFAULT_SURPRISED_MOUTH_HOLD_SEC = "
        f"{DEFAULT_SURPRISED_MOUTH_HOLD_SEC:.2f}s by default before yielding to speech "
        "lip-sync); duration=0 holds indefinitely until changed or reset to neutral; "
        "duration>0 (0.0-300.0) auto-returns to neutral after N seconds.",
        "",
        "## Typical call flows",
        "1. Inspect state/parameters -> execute: vts_get_state (and optionally "
        "vts_list_parameters) -> vts_set_emotion / vts_perform_action / vts_set_parameters. "
        "Resolve hotkeys/expressions from vts_get_state before vts_trigger_hotkey; the "
        "in-process LiveAgent additionally exposes vts_activate_expression.",
        "2. Earlier dialogue and viewer continuity: before answering questions about earlier "
        "turns, use memory_search_short_term (pure local, zero LLM tokens) or "
        "memory_get_viewer_context instead of guessing; use memory_search for committed "
        "long-term vault facts.",
        "3. Consolidation flow: memory_get_pending_short_term -> deduplicate/categorize into "
        "the 7 dimensions -> memory_commit_long_term (pass vault_id to target a specific vault; "
        "include mark_consolidated_ids when appropriate).",
        "4. Speech flow: call tts_speak once per spoken reply (interrupt=true to preempt, "
        "wait_done=true to await playback); never call tts_speak and also repeat the exact same "
        "text in your final assistant message. Use tts_stop to interrupt and tts_get_status to "
        "inspect. Pick speech_style to match the face: when holding tongue_out or silly_face "
        "use speech_style='tongue_out'; when holding cheek_puff use speech_style='cheek_puff'; "
        "otherwise use 'normal'.",
        "5. Asset flow: config_get_llm/config_update_llm/config_test_llm; "
        "voice_list_builtin_catalog -> voice_create; persona_create -> vault_create -> "
        "vault_add_facts/lore_add_document -> preset_create -> preset_export. Always check "
        "vault_list before vault_create because names collide after normalization.",
        "6. Persona draft edits: persona_get_draft -> persona_update_fields (merge/append for "
        "incremental edits, replace for overwrites). filter_profanity_and_nsfw toggles the "
        "content-safety stance injected into the persona prompt.",
        "",
        "## Return semantics and error handling",
        "- State-changing tools return JSON with 'ok': true on success plus applied/result "
        "fields (hotkey_id, facts_committed, viewer_updates_applied, "
        "consolidated_ids_marked, cleared, queue_size, utterance_id). Read/search tools return "
        "structured data objects such as snapshots, parameters/count, items/count, "
        "results/count, or draft.",
        "- Offline VTS-only commands (vts_trigger_hotkey, vts_move_model, and the "
        "LiveAgent-only vts_activate_expression) return "
        "{\"ok\": false, \"offline\": true, \"reason\": ...} instead of raising; unknown "
        "hotkeys/expressions raise an error.",
        "- Validation failures (empty required strings, out-of-range numbers, unknown enum "
        "values) raise or return structured errors. Always inspect 'ok', applied/count fields, "
        "and status fields (connected, authenticated, speaking, tracking_profile) before "
        "assuming success.",
        "- Admin management tools (config_*, preset_*, persona_list/create/get_draft/"
        "update_fields, voice_*, vault_*, lore_*) return {ok: false, error, error_type} for "
        "domain validation/not-found failures instead of an opaque exception.",
        "- The vts://state resource returns the same JSON snapshot shape as vts_get_state.",
        "- Secret safety: config_get_llm/config_update_llm/config_test_llm/preset_export never "
        "return raw API keys, tokens, cookies, or URL userinfo; base_url secrets are redacted. "
        "Never echo secrets in follow-up messages.",
        "- Ethics: voice_create/voice_update must use voices you own or have permission to use.",
        "- Memory dimensions are strictly fact, preference, event, relationship, topic, gag, "
        "promise (or their Chinese labels); importance is an integer 1-5.",
    ]
)

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "vts_get_state": {
        "group": "vts",
        "description": (
            "Purpose: Read a complete VTube Studio runtime snapshot before acting — connection and "
            "authentication state, model info, available parameters, hotkeys, expressions, active "
            "emotion/actions, and tracking_profile.\n"
            "Parameters: none.\n"
            "Returns: {connected: bool, authenticated: bool, model_loaded: bool, model_id: "
            "str|null, model_name: str|null, available_parameters: [{name, min, max, "
            "default_value, value, added, added_by, explanation}], hotkeys: [{hotkey_id, name, "
            "type, file, description}], expressions: [{name, file, active}], active_emotion: "
            "str, emotion_intensity: float, emotion_remaining_sec: float|null, active_actions: "
            "[str], active_action_details: [{action, remaining_sec, intensity, hold}], "
            "active_overrides: [str], tracking_profile: 'ios'|'vbridger', captured_at: "
            "ISO-8601 str}."
        ),
        "parameters": {},
    },
    "vts_set_emotion": {
        "group": "vts",
        "description": (
            "Purpose: Set the avatar's smoothed high-level facial emotion (L1 layer); use it to "
            "set mood before or alongside expressive actions.\n"
            "Parameters: emotion (enum: neutral, smile, happy, sad, angry, surprised, shy, "
            "thinking); intensity (number 0.0-1.0, default 0.8); duration (number 0.0-300.0 "
            "seconds or null, default null — null uses the active persona's default auto-return "
            f"duration ({_RECOMMENDED_EMOTION_DURATIONS_TEXT}; surprised also keeps its open-"
            f"mouth gasp for {DEFAULT_SURPRISED_MOUTH_HOLD_SEC:.2f}s by default before yielding "
            "to speech lip-sync), 0 holds indefinitely until changed or reset to neutral, "
            ">0 auto-returns to neutral after that many seconds).\n"
            "Returns: {ok: true, emotion: str, intensity: float, duration: float|null}.\n"
            "Notes: 'neutral' resets the active emotion; works in both ios and vbridger "
            "profiles. The prompt's avatar state block shows the live emotion and remaining hold "
            "time so the model can keep, switch, or reset it naturally. For a momentary "
            "expression that goes with a spoken line, prefer the inline speech tag "
            "<表情=开心/> inside the reply text (synced to the audio, no extra tool round "
            "trip); call this tool for persistent holds (duration=0), resets, or silent changes."
        ),
        "parameters": {
            "emotion": {
                "description": (
                    "Emotion enum: neutral, smile, happy, sad, angry, surprised, shy, thinking."
                )
            },
            "intensity": {
                "description": (
                    "Emotion strength 0.0-1.0 (default 0.8); 0 clears visible offsets."
                ),
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "duration": {
                "description": (
                    "Auto-return duration in seconds 0.0-300.0: null uses persona default "
                    f"({_RECOMMENDED_EMOTION_DURATIONS_TEXT}), 0 holds indefinitely until "
                    "changed or reset to neutral, >0 auto-returns after N seconds."
                ),
                "minimum": 0.0,
                "maximum": 300.0,
            },
        },
    },
    "vts_perform_action": {
        "group": "vts",
        "description": (
            "Purpose: Trigger a procedural Live2D action on the active avatar. Duration rule: "
            "omit duration (or pass null) to use the action's recommended single-shot duration; "
            "duration=0 holds the steady pose indefinitely until replaced (clear_previous=true) "
            "or cleared and reports 持续保持中 in avatar state; duration>0 plays for that many "
            "seconds and returns smoothly to neutral. hold=true also settles into the steady "
            "pose past its motion cycle. Recommended single-shot durations (seconds): "
            f"{_RECOMMENDED_ACTION_DURATIONS_TEXT}. All 12 actions work in both ios and vbridger "
            "profiles: in vbridger mode they drive ARKit/VB channels (TongueOut, CheekPuff, "
            "MouthPucker, MouthShrug, MouthX, JawOpen, EyeSquintLeft, etc.), while ios mode "
            "automatically filters VB-only channels and keeps a graceful standard Live2D "
            "fallback.\n"
            "Parameters: action (enum: sway_lr, bounce_ud, nod, shake_head, tilt_head, shiver, "
            "surprise_jump, tongue_out, pout, cheek_puff, silly_face, wink); intensity (number "
            "0.0-1.0, default 0.7); duration (number 0.0-60.0, default null — null uses the "
            f"recommended duration; 0 holds indefinitely; >0 runs for N seconds: "
            f"{_RECOMMENDED_ACTION_DURATIONS_TEXT}); repeat (integer 1-20, default 1); hold "
            "(boolean, default false — keep the action at its steady pose instead of retiring); "
            "clear_previous (boolean, default false — clear currently active actions before "
            "starting this one).\n"
            "Returns: {ok: true, action: str, intensity: float, duration: float, repeat: int} "
            "where duration is the resolved seconds (0.0 when held indefinitely).\n"
            "Notes: For a one-shot action that goes with a spoken line, prefer the inline "
            "speech tag <动作=歪头/> (点头/摇头/眨眼/吐舌/嘟嘴/鼓腮/蹦跳…) inside the reply text — "
            "it is synced to the audio and avoids an extra tool round trip; use this tool for "
            "holds, repeats, intensity/duration control, or silent actions."
        ),
        "parameters": {
            "action": {
                "description": (
                    "Action enum: sway_lr, bounce_ud, nod, shake_head, tilt_head, shiver, "
                    "surprise_jump, tongue_out, pout, cheek_puff, silly_face, wink."
                )
            },
            "intensity": {
                "description": "Action strength 0.0-1.0 (default 0.7); 0 is a no-op.",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "duration": {
                "description": (
                    "Action duration in seconds, 0.0-60.0 (default null). Omit or pass null to "
                    "use the recommended single-shot duration "
                    f"({_RECOMMENDED_ACTION_DURATIONS_TEXT}); "
                    "pass 0 to hold the steady pose indefinitely until replaced/cleared; pass >0 "
                    "to run for N seconds and return smoothly to neutral."
                ),
                "minimum": 0.0,
                "maximum": 60.0,
            },
            "repeat": {
                "description": "Repeat count 1-20 (default 1).",
                "minimum": 1,
                "maximum": 20,
            },
            "hold": {
                "description": (
                    "When true (default false), keep the action at its steady pose past its "
                    "motion cycle until replaced (clear_previous=true) or cleared; equivalent to "
                    "duration=0 with the recommended motion cycle. Best for facial poses such as "
                    "tongue_out, pout, cheek_puff, silly_face, and wink."
                )
            },
            "clear_previous": {
                "description": (
                    "When true (default false), clear currently active procedural actions "
                    "before starting this one."
                )
            },
        },
    },
    "vts_set_parameters": {
        "group": "vts",
        "description": (
            "Purpose: Smoothly tween raw VTube Studio input parameters to target values and hold "
            "them (L3 override layer); use for rig-specific parameters or explicit VB channels.\n"
            "Parameters: params (required non-empty object mapping parameter names to numbers, "
            "e.g. {\"MouthOpen\": 0.6} or {\"TongueOut\": 0.8}); duration (number 0.0-60.0 "
            "seconds, default 0.4); hold (number 0.0-300.0 seconds, default 3.0); ease (enum: "
            "linear, ease_in, ease_out, ease_in_out; default ease_in_out).\n"
            "Returns: {ok: true, parameters: object, duration: float, hold: float, ease: str} "
            "(live VTSController); the offline StubVTSBackend mirrors these fields but exposes "
            "the clamped applied values as 'applied' instead of 'parameters'.\n"
            "Notes: In ios mode explicitly supplied VB-only names are the ONLY way VB parameters "
            "are emitted; automatic frames never leak them."
        ),
        "parameters": {
            "params": {
                "description": (
                    "Non-empty object mapping VTS parameter names to numeric target values, e.g. "
                    "{'MouthOpen': 0.6, 'TongueOut': 0.8}."
                )
            },
            "duration": {
                "description": "Tween duration in seconds 0.0-60.0 (default 0.4).",
                "minimum": 0.0,
                "maximum": 60.0,
            },
            "hold": {
                "description": "Hold duration in seconds 0.0-300.0 (default 3.0).",
                "minimum": 0.0,
                "maximum": 300.0,
            },
            "ease": {
                "description": (
                    "Easing enum: linear, ease_in, ease_out, ease_in_out (default ease_in_out)."
                )
            },
        },
    },
    "vts_list_parameters": {
        "group": "vts",
        "description": (
            "Purpose: List available VTube Studio input parameters from the live model (or "
            "offline fallback) to discover names, ranges, defaults, and VBridger/custom channels "
            "before calling vts_set_parameters.\n"
            "Parameters: include_custom (boolean, default true — include custom/VBridger "
            "parameters; false returns only default/model parameters).\n"
            "Returns: {parameters: [{name, min, max, default_value, value, added, added_by, "
            "explanation}], count: int, include_custom: bool}."
        ),
        "parameters": {
            "include_custom": {
                "description": (
                    "Boolean (default true): include custom/VBridger parameters; false lists "
                    "only default model parameters."
                )
            }
        },
    },
    "vts_trigger_hotkey": {
        "group": "vts",
        "description": (
            "Purpose: Trigger a configured VTube Studio hotkey by ID or display name "
            "(case-insensitive name lookup) to play animations, toggle expressions, or run model "
            "commands.\n"
            "Parameters: hotkey_id_or_name (required non-empty string — a hotkey ID or display "
            "name from vts_get_state.hotkeys).\n"
            "Returns: on success {ok: true, hotkey_id: str}; when VTS is offline {ok: false, "
            "offline: true, hotkey: str, reason: str}; live VTSController raises VTSAPIError for "
            "unknown hotkeys, while the offline StubVTSBackend returns {ok: false, "
            "hotkey_id_or_name, matched: false, error} instead."
        ),
        "parameters": {
            "hotkey_id_or_name": {
                "description": (
                    "Required non-empty string: hotkey ID or display name (case-insensitive) "
                    "from vts_get_state.hotkeys."
                )
            }
        },
    },
    "vts_move_model": {
        "group": "vts",
        "description": (
            "Purpose: Move, rotate, or resize the active Live2D model using relative deltas or "
            "absolute values.\n"
            "Parameters: x (number, optional horizontal offset/position); y (number, optional "
            "vertical offset/position); rotation (number -360.0..360.0 degrees, optional); size "
            "(number -100.0..100.0 percent delta/value, optional); duration (number 0.0-60.0 "
            "seconds, default 0.5); relative (boolean, default true — true applies deltas, false "
            "sets absolute values).\n"
            "Returns: live VTSController returns {ok: true, x, y, rotation, size, duration, "
            "relative} or offline {ok: false, offline: true, reason}; the offline "
            "StubVTSBackend returns {ok: true, position: {x, y, rotation, size}, duration, "
            "relative} instead."
        ),
        "parameters": {
            "x": {"description": "Optional horizontal position/offset in VTS model units."},
            "y": {"description": "Optional vertical position/offset in VTS model units."},
            "rotation": {
                "description": "Optional rotation in degrees, range -360.0..360.0.",
                "minimum": -360.0,
                "maximum": 360.0,
            },
            "size": {
                "description": "Optional size delta/value in percent, range -100.0..100.0.",
                "minimum": -100.0,
                "maximum": 100.0,
            },
            "duration": {
                "description": "Movement tween duration in seconds 0.0-60.0 (default 0.5).",
                "minimum": 0.0,
                "maximum": 60.0,
            },
            "relative": {
                "description": (
                    "Boolean (default true): true applies relative deltas; false sets absolute "
                    "values."
                )
            },
        },
    },
    "tts_speak": {
        "group": "tts",
        "description": (
            "Purpose: Synthesize and queue/play speech audio for the avatar (OBS subtitles are "
            "automatically stripped of inline tags). Call once per spoken reply and do not repeat "
            "the same text in your final assistant message.\n"
            "Inline rich-text tags (optional, compact): <音量=0.2..3|速度=0.5..2|音调=-4..4|"
            "情绪=开心/兴奋/友好/温柔/平静/冷静/严肃/强调/惊讶/疑问/思考/委屈/哭腔/生气/嫌弃/"
            "害羞/尴尬/撒娇/傲娇/得意/害怕/疲惫/嘲讽[:0.0..1.0]|"
            "强度=0.0..1.0|语气=气声/悄悄话/吐舌/鼓嘴|重音=1|拖音=1.3>文本</>, plus inline "
            "<停顿=0.5/> (digital silence) <表情=开心/> <动作=歪头/> <微笑/> <害羞/> "
            "(also supports <情绪=开心:0.8> and <情绪=开心|强度=0.8> on native-emotion routes; "
            "on non-native routes such as low/medium or xhigh custom/cloned/finalized Base voices, "
            "inline <情绪=...> falls back to fixed procedural prosody (not intensity-scaled) plus "
            "expression cue only, plain emotion/emotion_intensity params are ignored, "
            "<轻笑/> falls back to expression cue only, and <吸气/> has no audio/cue and is "
            "dropped; native <笑/>/<轻笑/>/<吸气/> are used only on engines that support them "
            "natively, with no artificial noise fallback).\n"
            "Parameters: text (required non-empty string); emotion (optional string: "
            "neutral, happy, excited, friendly, gentle, calm, serious, emphasis, surprised, "
            "questioning, thinking, sad, angry, shy, playful, fearful, disgusted, crying, "
            "proud, tired, embarrassed, tsundere, sarcastic, or ZH aliases); emotion_intensity "
            "(optional number 0.0-1.0, default 0.7 — controls native emotion expressiveness on "
            "high-tier CosyVoice3-0.5B-2512 quantized "
            "[<0.4 subtle, 0.4-0.75 moderate, >=0.75 expressive] or "
            "xhigh-tier IndexTTS 2.5 Q8_0 "
            "[continuous 0.0-1.0 emotion_alpha with 8-dim emotion_vector; segment-level output, "
            "no native laughter/breath cues]); "
            "voice (optional voice-pack id or name override); speed (number 0.5-2.0, default "
            "1.0); interrupt (boolean, default false — stop current playback and clear pending "
            "queue first); wait_done (boolean, default false — await completion when true, "
            "otherwise enqueue immediately); speech_style (enum: normal, tongue_out, cheek_puff; "
            "default normal — normal is untouched, tongue_out gives softened sibilants plus a "
            "subtle airy lisp while keeping vowels bright, cheek_puff gives a steep low-pass "
            "plus warm 260-550 Hz cavity resonance and softened attacks).\n"
            "Returns: {ok: true, utterance_id: str, queued: bool, queue_size: int, text, emotion, "
            "emotion_intensity, voice, speed, speech_style, interrupt, wait_done} (wait_done=true "
            "resolves with final playback result including emotion_intensity); empty text returns "
            "{ok: false, error: 'Empty text', utterance_id: null, queued: false, queue_size: int}. "
            "The offline StubTTSBackend returns the same core fields but omits queued/queue_size."
        ),
        "parameters": {
            "text": {
                "description": (
                    "Required non-empty speech text to synthesize; may include inline rich-text "
                    "tags such as <音量=2|速度=1.1>你好</><停顿=0.4/>."
                )
            },
            "emotion": {
                "description": (
                    "Optional emotion hint: neutral, happy, excited, friendly, gentle, calm, "
                    "serious, emphasis, surprised, questioning, thinking, sad, angry, shy, "
                    "playful, fearful, disgusted, crying, proud, tired, embarrassed, tsundere, "
                    "sarcastic, or ZH aliases."
                )
            },
            "emotion_intensity": {
                "description": (
                    "Optional native emotion intensity 0.0-1.0 (default 0.7). "
                    "high CosyVoice3-0.5B-2512 quantized "
                    "(<0.4 subtle, 0.4-0.75 moderate, >=0.75 expressive); "
                    "xhigh IndexTTS 2.5 Q8_0 (continuous 0.0-1.0 emotion_alpha; "
                    "segment-level output, no native laughter/breath cues). "
                    "Ignored on low/medium tiers."
                ),
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "voice": {
                "description": "Optional voice-pack id or name override; omit for active voice."
            },
            "speed": {
                "description": "Speech speed multiplier 0.5-2.0 (default 1.0).",
                "minimum": 0.5,
                "maximum": 2.0,
            },
            "interrupt": {
                "description": (
                    "Boolean (default false): when true, stop current playback and clear queued "
                    "utterances before speaking."
                )
            },
            "wait_done": {
                "description": (
                    "Boolean (default false): when true, wait for playback completion instead of "
                    "returning immediately after enqueue."
                )
            },
            "speech_style": {
                "description": (
                    "Speech articulation style enum: normal, tongue_out, cheek_puff (default "
                    "normal). normal = untouched natural voice; tongue_out = 吐舌含糊 "
                    "(softened sibilants + subtle airy lisp while keeping vowels bright; use "
                    "when holding tongue_out or silly_face); cheek_puff = 鼓腮闷声 (steep "
                    "low-pass + warm low-mid cavity resonance + softened attacks + slight volume "
                    "reduction; use when holding cheek_puff)."
                ),
                "enum": list(SPEECH_STYLE_IDS),
            },
        },
    },
    "tts_stop": {
        "group": "tts",
        "description": (
            "Purpose: Stop active TTS speech playback immediately, clear queued utterances, and "
            "clear OBS subtitles with an optional fade-out.\n"
            "Parameters: fade_ms (integer 0-10000, default 120 — audio fade-out in "
            "milliseconds).\n"
            "Returns: {ok: true, stopped: true, fade_ms: int, cleared: int} where cleared is the "
            "number of queued utterances dropped (live TTSService); the offline StubTTSBackend "
            "returns {ok: true, stopped: true, fade_ms} without cleared."
        ),
        "parameters": {
            "fade_ms": {
                "description": (
                    "Fade-out duration in milliseconds, integer range 0-10000 (default 120)."
                ),
                "minimum": 0,
                "maximum": 10000,
            }
        },
    },
    "tts_get_status": {
        "group": "tts",
        "description": (
            "Purpose: Inspect current TTS playback state, queue depth, active/last utterance "
            "metadata, and subtitle client count.\n"
            "Parameters: none.\n"
            "Returns: live TTSService returns {speaking: bool, queue_size: int, "
            "current_utterance_id, last_text, last_emotion, last_voice, last_speed, "
            "last_speech_style, last_engine, stop_count, speaker, device, headless, "
            "subtitle_clients: int}; the offline StubTTSBackend returns {speaking, queue_size, "
            "last_text, last_emotion, last_voice, last_speed, last_speech_style, stop_count, "
            "backend: 'stub'}."
        ),
        "parameters": {},
    },
    "memory_get_pending_short_term": {
        "group": "memory",
        "description": (
            "Purpose: Fetch unconsolidated short-term memory entries for a preset so they can be "
            "summarized into long-term facts and viewer updates.\n"
            "Parameters: preset_id (required non-empty string); limit (integer 1-500, default "
            "50 — maximum entries returned).\n"
            "Returns: {preset_id, items: [{id, preset_id, role, speaker, platform, user_id, "
            "content, metadata, consolidated, created_at}], count: int, total_pending: int, "
            "delegation_pending?: bool} (live MemoryService; StubMemoryBackend returns stored "
            "pending item dicts)."
        ),
        "parameters": {
            "preset_id": {
                "description": (
                    "Required non-empty preset identifier whose pending short-term entries "
                    "to fetch."
                )
            },
            "limit": {
                "description": (
                    "Maximum entries returned, integer range 1-500 (default 50)."
                ),
                "minimum": 1,
                "maximum": 500,
            },
        },
    },
    "memory_commit_long_term": {
        "group": "memory",
        "description": (
            "Purpose: Commit consolidated long-term facts, optional viewer-profile updates, and "
            "optional consolidated short-term IDs for a preset, optionally overriding the target "
            "long-term vault. Commits are idempotent when retried with the same inputs.\n"
            "Parameters: preset_id (required non-empty string); facts (required list of objects, "
            "each e.g. {content, category, importance}); viewer_updates (optional list of "
            "objects with platform, user_id, nickname, notes, preferences, gift_tags); "
            "mark_consolidated_ids (optional list of short-term entry IDs to mark consolidated); "
            "vault_id (optional target vault key; omit to use the preset's mounted vault).\n"
            "Returns: {ok: true, preset_id, vault_id, facts_committed: int, "
            "viewer_updates_applied: int, consolidated_ids_marked: int, already_applied: bool}."
        ),
        "parameters": {
            "preset_id": {
                "description": (
                    "Required non-empty preset identifier whose vault receives the commit."
                )
            },
            "facts": {
                "description": (
                    "Required list of fact objects, e.g. [{'content': '...', 'category': "
                    "'fact', 'importance': 3}]."
                )
            },
            "viewer_updates": {
                "description": (
                    "Optional list of viewer-profile update objects with platform, user_id, "
                    "nickname, notes, preferences, and gift_tags."
                )
            },
            "mark_consolidated_ids": {
                "description": (
                    "Optional list of short-term entry IDs to mark as consolidated after commit."
                )
            },
            "vault_id": {
                "description": (
                    "Optional target long-term vault key. Omit to use the preset's mounted "
                    "vault; provide vault_id to commit into a different existing vault."
                )
            },
        },
    },
    "memory_search": {
        "group": "memory",
        "description": (
            "Purpose: Hybrid-search committed long-term memory entries in a vault for relevant "
            "facts (Lore RAG).\n"
            "Parameters: vault_id (required non-empty string); query (required non-empty search "
            "text); top_k (integer 1-50, default 5 — maximum hits).\n"
            "Returns: {vault_id, query, results: [{id, content, category, importance, "
            "created_at, last_accessed, access_count, score}], count: int} (live MemoryService "
            "LongTermMemoryRecord shape; StubMemoryBackend returns stored fact dicts)."
        ),
        "parameters": {
            "vault_id": {
                "description": "Required non-empty long-term vault id (normalized key)."
            },
            "query": {"description": "Required non-empty search text for long-term memories."},
            "top_k": {
                "description": "Maximum hits returned, integer range 1-50 (default 5).",
                "minimum": 1,
                "maximum": 50,
            },
        },
    },
    "memory_search_short_term": {
        "group": "memory",
        "description": (
            "Purpose: Search a preset's short-term memory purely locally (zero LLM tokens) with "
            "optional speaker/user_id/platform filters and surrounding context turns; use it "
            "before answering questions about earlier dialogue.\n"
            "Parameters: preset_id (required non-empty string); query (optional string, "
            "case-insensitive content substring); speaker (optional string, speaker substring); "
            "user_id (optional exact platform viewer id); platform (optional exact platform); "
            "limit (integer 1-30, default 10); context_window (integer 0-5, default 2 — "
            "surrounding turns around each match).\n"
            "Returns: {preset_id, query, items: [{id, preset_id, content, role, speaker, "
            "platform, user_id, metadata, consolidated, created_at, is_match?}], count: int, "
            "matched_count: int}."
        ),
        "parameters": {
            "preset_id": {
                "description": (
                    "Required non-empty preset identifier whose short-term log to search."
                )
            },
            "query": {
                "description": (
                    "Optional case-insensitive content substring; omit to filter by "
                    "speaker/user only."
                )
            },
            "speaker": {
                "description": "Optional case-insensitive speaker/display-name substring filter."
            },
            "user_id": {
                "description": "Optional exact platform viewer user_id filter."
            },
            "platform": {
                "description": "Optional exact platform filter (e.g. bilibili, douyin)."
            },
            "limit": {
                "description": "Maximum matching entries returned, integer 1-30 (default 10).",
                "minimum": 1,
                "maximum": 30,
            },
            "context_window": {
                "description": (
                    "Surrounding context turns included around each match, integer 0-5 (default 2)."
                ),
                "minimum": 0,
                "maximum": 5,
            },
        },
    },
    "memory_get_viewer_context": {
        "group": "memory",
        "description": (
            "Purpose: Return a compact viewer snapshot — profile, recent short-term utterances, "
            "and related long-term facts — for continuity with one viewer before replying.\n"
            "Parameters: preset_id (required non-empty string); vault_id (required non-empty "
            "string); platform (required non-empty string, e.g. bilibili, douyin); user_id "
            "(required non-empty platform viewer ID); short_term_limit (integer 1-30, default 6 — "
            "recent utterances included).\n"
            "Returns: {viewer_profile: object|null, recent_utterances: [...], related_facts: "
            "[...]} — recent_utterances entries use the short-term entry shape (id, preset_id, "
            "role, speaker, platform, user_id, content, metadata, consolidated, created_at, "
            "is_match) and related_facts entries use the long-term memory record shape "
            "(id, content, category, importance, created_at, last_accessed, access_count, "
            "score)."
        ),
        "parameters": {
            "preset_id": {
                "description": (
                    "Required non-empty preset identifier for recent short-term utterances."
                )
            },
            "vault_id": {
                "description": (
                    "Required non-empty long-term vault id for profile and related facts."
                )
            },
            "platform": {
                "description": "Required non-empty platform name, e.g. bilibili or douyin."
            },
            "user_id": {
                "description": "Required non-empty platform-specific viewer user ID."
            },
            "short_term_limit": {
                "description": (
                    "Recent utterances included, integer range 1-30 (default 6)."
                ),
                "minimum": 1,
                "maximum": 30,
            },
        },
    },
    "persona_get_draft": {
        "group": "persona",
        "description": (
            "Purpose: Read the current editable persona draft before applying structured edits.\n"
            "Parameters: none.\n"
            "Returns: {id, name, system_prompt, traits: [str], vts_habits: [str], boundaries: "
            "[str], filter_profanity_and_nsfw: bool, mbti: {enabled: bool, ei: int, sn: int, "
            "tf: int, jp: int}|null, thinking_habits: {brow_raise, look_up, tilt_head, "
            "pout_think, nod_think, glance_side: int 0-100}, face_params: {eye_open_idle: "
            "float 0.20-1.00, mouth_open_scale: float 0.20-2.00}, emotion_durations: {smile, "
            "happy, sad, angry, surprised, shy, thinking: float 0.5-60.0, "
            "surprised_mouth_hold_sec: float 0.0-10.0}, catchphrases: [str], "
            "example_dialogues: [{user: str, reply: str}], scene_styles: {welcome?, gift?, "
            "roast?, idle?, farewell?: str}, max_sentence_chars: int 4-200|null, topic_pool: "
            "[str], ack_fillers: [str], error_fallback_lines: [str]}."
        ),
        "parameters": {},
    },
    "persona_update_fields": {
        "group": "persona",
        "description": (
            "Purpose: Apply a structured persona patch to the editable draft and persist it "
            "atomically; use merge/append for incremental edits and replace for overwrites.\n"
            "Parameters: name (optional non-empty string, max 80 chars); system_prompt (optional "
            "string, max 12000 chars); traits, vts_habits, boundaries (optional string arrays, "
            "deduplicated and bounded); filter_profanity_and_nsfw (optional boolean — true "
            "injects the content-safety stance into the persona prompt); mbti (optional object "
            "{enabled: bool, ei/sn/tf/jp: integers 0-100}); optional speech samples: "
            "catchphrases, topic_pool, ack_fillers, error_fallback_lines (string arrays, each "
            "item one sentence, commas kept), example_dialogues ([{user, reply}], max 8), "
            "scene_styles ({welcome, gift, roast, idle, farewell: str}; empty string clears a "
            "scene in merge mode), max_sentence_chars (integer 4-200, 0 clears); mode (enum: "
            "merge, replace, append; default merge).\n"
            "Returns: {ok: true, updated_fields: [str], draft: {same shape as "
            "persona_get_draft}}.\n"
            "Notes: The draft also carries thinking_habits, face_params, and emotion_durations; "
            "persona_update_fields preserves them on edits, and they support partial merge in "
            "apply_persona_patch / RepositoryPersonaEditProvider.update_fields. catchphrases, "
            "example_dialogues, scene_styles and max_sentence_chars are rendered into the live "
            "persona prompt; topic_pool feeds idle small talk; ack_fillers and "
            "error_fallback_lines are spoken locally (no LLM call)."
        ),
        "parameters": {
            "name": {"description": "Optional new persona name, non-empty string up to 80 chars."},
            "system_prompt": {
                "description": (
                    "Optional persona prompt text up to 12000 chars; merge/append adds to the "
                    "existing prompt, replace overwrites it."
                )
            },
            "traits": {
                "description": (
                    "Optional list of personality trait tags (deduplicated, capped at 32)."
                )
            },
            "vts_habits": {
                "description": "Optional list of VTS motion/expression habit tags."
            },
            "boundaries": {
                "description": "Optional list of boundaries and taboo topics."
            },
            "filter_profanity_and_nsfw": {
                "description": (
                    "Optional boolean: when true, injects the content-safety stance rule into "
                    "the persona system prompt (default persona value is true)."
                )
            },
            "mbti": {
                "description": (
                    "Optional object {enabled: bool, ei: int, sn: int, tf: int, jp: int} with "
                    "each axis 0-100."
                )
            },
            "catchphrases": {
                "description": (
                    "Optional list of signature catchphrases (one sentence per item, max 24 "
                    "items, 80 chars each); the persona uses them sparingly."
                )
            },
            "example_dialogues": {
                "description": (
                    "Optional list of speech samples [{user: viewer line, reply: in-character "
                    "reply}] (max 8; the first 4 go into the prompt for tone imitation)."
                )
            },
            "scene_styles": {
                "description": (
                    "Optional object mapping scene keys welcome/gift/roast/idle/farewell to how "
                    "the persona should respond in that scene (max 200 chars each)."
                )
            },
            "max_sentence_chars": {
                "description": (
                    "Optional preferred maximum characters per spoken sentence (4-200); 0 "
                    "clears the limit."
                )
            },
            "topic_pool": {
                "description": (
                    "Optional list of small-talk topics used to vary idle chatter when the "
                    "room is quiet."
                )
            },
            "ack_fillers": {
                "description": (
                    "Optional list of short acknowledgement fillers (e.g. 嗯？) spoken locally "
                    "when a reply to the microphone is slow to start."
                )
            },
            "error_fallback_lines": {
                "description": (
                    "Optional list of local fallback lines spoken when the LLM fails or times "
                    "out (at most once per minute)."
                )
            },
            "mode": {
                "description": (
                    "Patch mode enum: merge, replace, or append (default merge)."
                )
            },
        },
    },
    "config_get_llm": {
        "group": "config",
        "description": (
            "Purpose: Read the current LLM endpoint and task-slot configuration with all "
            "secrets redacted.\n"
            "Parameters: none.\n"
            "Returns: {provider_id, protocol, base_url (redacted), api_key_configured: bool, "
            "chat_model, chat_thinking_effort, role_model, role_thinking_effort, "
            "consolidation_model, consolidation_thinking_effort, supported_providers: [str], "
            "supported_protocols: [str]}. Raw api_key values are never returned."
        ),
        "parameters": {},
    },
    "config_update_llm": {
        "group": "config",
        "description": (
            "Purpose: Validate, atomically persist, and return a secret-redacted LLM "
            "configuration snapshot.\n"
            "Parameters: provider_id (optional supported provider id); protocol (optional enum: "
            "openai_chat, openai_responses, anthropic_messages, gemini_native); base_url "
            "(optional URL, normalized for the protocol); api_key (optional string; null keeps "
            "the saved key, empty string clears it, non-empty replaces it); chat_model / "
            "role_model / consolidation_model (optional non-empty model ids); "
            "chat_thinking_effort / role_thinking_effort / consolidation_thinking_effort "
            "(optional enum: auto, off, low, medium, high).\n"
            "Returns: the same secret-redacted snapshot shape as config_get_llm.\n"
            "Notes: switching provider_id updates protocol/base_url from the provider preset "
            "when those fields are omitted, but preserves the existing chat_model, role_model, "
            "consolidation_model, and thinking efforts unless explicitly passed."
        ),
        "parameters": {
            "provider_id": {
                "description": (
                    "Optional supported provider id (deepseek, dashscope, openai, anthropic, "
                    "gemini, siliconflow, ollama, custom)."
                )
            },
            "protocol": {
                "description": (
                    "Optional LLM protocol enum: openai_chat, openai_responses, "
                    "anthropic_messages, gemini_native."
                )
            },
            "base_url": {
                "description": (
                    "Optional LLM base URL; normalized (for example adding /v1 for "
                    "OpenAI-compatible protocols). Never echoed with raw credentials."
                )
            },
            "api_key": {
                "description": (
                    "Optional API key update. Omit or pass null to keep the existing key; pass "
                    "an empty string to clear it; pass a non-empty string to replace it."
                )
            },
            "chat_model": {
                "description": "Optional non-empty model id for the everyday chat slot."
            },
            "chat_thinking_effort": {
                "description": (
                    "Optional chat thinking effort enum: auto, off, low, medium, high."
                )
            },
            "role_model": {
                "description": "Optional non-empty model id for persona/role ingestion."
            },
            "role_thinking_effort": {
                "description": (
                    "Optional role-ingestion thinking effort enum: auto, off, low, medium, high."
                )
            },
            "consolidation_model": {
                "description": "Optional non-empty model id for memory consolidation."
            },
            "consolidation_thinking_effort": {
                "description": (
                    "Optional consolidation thinking effort enum: auto, off, low, medium, high."
                )
            },
        },
    },
    "config_test_llm": {
        "group": "config",
        "description": (
            "Purpose: Send a minimal live connectivity ping with the saved LLM config, "
            "optionally overriding preview fields without persisting them.\n"
            "Parameters: provider_id, protocol, base_url, api_key, chat_model (all optional "
            "non-persisted preview overrides); timeout_seconds (number 1.0-120.0, default 10).\n"
            "Returns: {ok: bool, normalized_url (redacted), latency_ms: number|null, message, "
            "adjustment_note: string|null}. Secrets are redacted from every field."
        ),
        "parameters": {
            "provider_id": {
                "description": "Optional provider id override for this test only."
            },
            "protocol": {
                "description": "Optional protocol override for this test only."
            },
            "base_url": {
                "description": "Optional base URL override for this test only."
            },
            "api_key": {
                "description": (
                    "Optional API key override for this test only; never returned or persisted."
                )
            },
            "chat_model": {
                "description": "Optional chat model id override for this test only."
            },
            "timeout_seconds": {
                "description": "Request timeout in seconds, range 1.0-120.0 (default 10).",
                "minimum": 1.0,
                "maximum": 120.0,
            },
        },
    },
    "preset_list": {
        "group": "preset",
        "description": (
            "Purpose: List saved runtime presets and identify the active preset.\n"
            "Parameters: none.\n"
            "Returns: {presets: [{id, name, is_builtin, is_active, persona_id, "
            "voice_pack_id, long_term_vault_id, pitch_semitones, speed, notes, "
            "short_term_max_kb, consolidation_model_override}], count: int, "
            "active_preset_id: string|null}."
        ),
        "parameters": {},
    },
    "preset_get": {
        "group": "preset",
        "description": (
            "Purpose: Read one preset with resolved component names.\n"
            "Parameters: preset_id (required non-empty string).\n"
            "Returns: the preset fields from preset_list plus persona_name, voice_pack_name, "
            "and long_term_vault_name."
        ),
        "parameters": {
            "preset_id": {"description": "Required preset identifier to inspect."}
        },
    },
    "preset_create": {
        "group": "preset",
        "description": (
            "Purpose: Create a CharacterPreset mounting an existing persona, voice pack, and "
            "long-term vault.\n"
            "Parameters: name, persona_id, voice_pack_id (required non-empty strings); "
            "long_term_vault_id (optional existing vault key; omit to reuse the active preset's "
            "vault when available); pitch_semitones (number -6.0..6.0, default 0.0); speed "
            "(number 0.5..2.0, default 1.0); notes (optional string); set_active (boolean, "
            "default false).\n"
            "Returns: {ok: true, preset: {...}} after validating every referenced asset."
        ),
        "parameters": {
            "name": {"description": "Required non-empty display name for the new preset."},
            "persona_id": {"description": "Required existing persona id to mount."},
            "voice_pack_id": {"description": "Required existing voice pack id to mount."},
            "long_term_vault_id": {
                "description": (
                    "Optional existing long-term vault key. Omit to reuse the active preset's "
                    "vault when one exists."
                )
            },
            "pitch_semitones": {
                "description": "Pitch shift in semitones, range -6.0 to 6.0 (default 0.0).",
                "minimum": -6.0,
                "maximum": 6.0,
            },
            "speed": {
                "description": "Preset speech speed multiplier, range 0.5 to 2.0 (default 1.0).",
                "minimum": 0.5,
                "maximum": 2.0,
            },
            "notes": {"description": "Optional free-form preset notes."},
            "set_active": {
                "description": "When true, set config.active_preset_id to the new preset."
            },
        },
    },
    "preset_update": {
        "group": "preset",
        "description": (
            "Purpose: Update selected fields of an existing preset while preserving its "
            "is_builtin flag.\n"
            "Parameters: preset_id (required); optional name, persona_id, voice_pack_id, "
            "long_term_vault_id, pitch_semitones (-6.0..6.0), speed (0.5..2.0), notes, and "
            "set_active (true activates; false deactivates if currently active).\n"
            "Returns: {ok: true, preset: {...}}; invalid referenced assets are rejected."
        ),
        "parameters": {
            "preset_id": {"description": "Required preset identifier to update."},
            "name": {"description": "Optional new non-empty preset name."},
            "persona_id": {"description": "Optional existing persona id to mount."},
            "voice_pack_id": {"description": "Optional existing voice pack id to mount."},
            "long_term_vault_id": {"description": "Optional existing vault key to mount."},
            "pitch_semitones": {
                "description": "Optional pitch shift -6.0 to 6.0 semitones.",
                "minimum": -6.0,
                "maximum": 6.0,
            },
            "speed": {
                "description": "Optional speed multiplier 0.5 to 2.0.",
                "minimum": 0.5,
                "maximum": 2.0,
            },
            "notes": {"description": "Optional free-form preset notes (empty clears)."},
            "set_active": {
                "description": (
                    "Optional boolean: true makes this the active preset; false clears active "
                    "status only when this preset is currently active."
                )
            },
        },
    },
    "preset_export": {
        "group": "preset",
        "description": (
            "Purpose: Render a .preset.yaml bundle as a string for portable import/backup.\n"
            "Parameters: preset_id (required non-empty string); include_components (boolean, "
            "default true — include persona, voice pack, and vault payloads; false omits them).\n"
            "Returns: {preset_id, include_components: bool, yaml: string} with any secret-like "
            "URL/userinfo redacted. Never contains LLM API keys."
        ),
        "parameters": {
            "preset_id": {"description": "Required preset identifier to export."},
            "include_components": {
                "description": (
                    "Boolean (default true): embed persona, voice pack, and vault data in the "
                    "YAML bundle; false exports references only."
                )
            },
        },
    },
    "persona_list": {
        "group": "persona",
        "description": (
            "Purpose: List all saved personas with compact metadata.\n"
            "Parameters: none.\n"
            "Returns: {personas: [{id, name, is_builtin, traits, filter_profanity_and_nsfw, "
            "mbti_code}], count: int}."
        ),
        "parameters": {},
    },
    "persona_create": {
        "group": "persona",
        "description": (
            "Purpose: Create a new persona with a generated safe ID.\n"
            "Parameters: name (required non-empty string); traits, habits, boundaries (optional "
            "string lists; habits map to vts_habits); system_prompt (optional string); mbti "
            "(optional {enabled, ei, sn, tf, jp}, axes integers 0-100); "
            "filter_profanity_and_nsfw (boolean, default true).\n"
            "Returns: {ok: true, persona: {id, name, is_builtin, system_prompt, traits, "
            "vts_habits, boundaries, filter_profanity_and_nsfw, mbti, mbti_code, "
            "catchphrases, example_dialogues, scene_styles, max_sentence_chars, topic_pool, "
            "ack_fillers, error_fallback_lines}}. Speech-sample fields start empty; set them "
            "with persona_update_fields."
        ),
        "parameters": {
            "name": {"description": "Required non-empty persona display name."},
            "traits": {"description": "Optional list of short personality keywords."},
            "habits": {"description": "Optional list of action and expression habits."},
            "boundaries": {"description": "Optional list of boundaries and taboo topics."},
            "system_prompt": {"description": "Optional free-form persona system prompt."},
            "mbti": {
                "description": (
                    "Optional object {enabled: bool, ei: 0-100, sn: 0-100, tf: 0-100, "
                    "jp: 0-100}."
                )
            },
            "filter_profanity_and_nsfw": {
                "description": (
                    "Boolean (default true): inject the standard content-safety stance."
                )
            },
        },
    },
    "voice_list_builtin_catalog": {
        "group": "voice",
        "description": (
            "Purpose: Browse and filter the built-in ZH/EN voice catalog so an external "
            "agent can blend original voices for a target timbre.\n"
            "Parameters: gender (optional: female, male, en, mixed/neutral, or omitted); "
            "language (optional: zh, en, or omitted); search (optional free-text query "
            "matching id/name/description); limit (integer 1-7, default 7).\n"
            "Returns: {voices: [{id, label, name, gender, language, style, tags, description}], "
            "count: int, total_catalog: 6, filters: {...}}."
        ),
        "parameters": {
            "gender": {
                "description": (
                    "Optional catalog gender filter: female, male, en, mixed/neutral, or omitted."
                )
            },
            "language": {
                "description": "Optional language filter: zh, en, or omitted (Japanese is not supported in 0.7.12)."
            },
            "search": {
                "description": (
                    "Optional case-insensitive search across voice id, display name, styles, "
                    "and description."
                )
            },
            "limit": {
                "description": "Maximum catalog entries returned, integer 1-7 (default 7).",
                "minimum": 1,
                "maximum": 7,
            },
        },
    },
    "voice_list": {
        "group": "voice",
        "description": (
            "Purpose: List every saved and built-in voice pack.\n"
            "Parameters: none.\n"
            "Returns: {voices: [{id, name, is_builtin, gender, description, tracks: "
            "[{index, source_type, voice_id, file_paths, weight}]}], count: int}."
        ),
        "parameters": {},
    },
    "voice_get": {
        "group": "voice",
        "description": (
            "Purpose: Read one complete voice pack, including its tracks and weights.\n"
            "Parameters: voice_pack_id (required non-empty string).\n"
            "Returns: {id, name, is_builtin, gender, description, tracks: [...]}."
        ),
        "parameters": {
            "voice_pack_id": {"description": "Required voice pack identifier to inspect."}
        },
    },
    "voice_create": {
        "group": "voice",
        "description": (
            "Purpose: Create a reusable original-voice blend. Use only built-in ZH/EN voices "
            "from voice_list_builtin_catalog (or validated local file tracks); never 1:1 "
            "personal voice cloning.\n"
            "Parameters: name (required non-empty string); tracks (required non-empty list of "
            "{voice_id, weight} objects; optional source_type/ file_paths; each weight > 0 and "
            "<= 2.0; built-in voice_id must exist in the catalog); description (optional string); "
            "gender (optional female, male, mixed, neutral; default neutral).\n"
            "Returns: {ok: true, voice: {...}}."
        ),
        "parameters": {
            "name": {"description": "Required non-empty display name for the voice pack."},
            "tracks": {
                "description": (
                    "Required non-empty list of track objects, e.g. "
                    "[{'voice_id': 'melo_zh_ZH', 'weight': 0.7}, {'voice_id': 'melo_en_EN-Default', "
                    "'weight': 0.3}]. Each weight must be > 0 and <= 2.0."
                )
            },
            "description": {"description": "Optional description of the intended timbre."},
            "gender": {
                "description": (
                    "Optional timbre category: female, male, mixed, or neutral (default "
                    "neutral; neutral maps to mixed)."
                )
            },
        },
    },
    "voice_update": {
        "group": "voice",
        "description": (
            "Purpose: Update an existing voice pack while preserving its is_builtin flag and "
            "validating all supplied tracks.\n"
            "Parameters: voice_pack_id (required); optional name, tracks, description, gender.\n"
            "Returns: {ok: true, voice: {...}}."
        ),
        "parameters": {
            "voice_pack_id": {"description": "Required voice pack identifier to update."},
            "name": {"description": "Optional new non-empty display name."},
            "tracks": {
                "description": (
                    "Optional replacement track list using built-in voice_id values and "
                    "positive weights (<= 2.0)."
                )
            },
            "description": {"description": "Optional new description (empty clears)."},
            "gender": {
                "description": "Optional gender: female, male, mixed, or neutral."
            },
        },
    },
    "voice_delete": {
        "group": "voice",
        "description": (
            "Purpose: Delete a custom voice pack. Built-in packs always raise an error.\n"
            "Parameters: voice_pack_id (required non-empty string); force (boolean, default "
            "false — allow deletion even when referenced by presets).\n"
            "Returns: {ok: true, deleted: bool, voice_pack_id, referenced_by_presets: [str]}; "
            "raises when built-in or referenced without force."
        ),
        "parameters": {
            "voice_pack_id": {"description": "Required custom voice pack identifier to delete."},
            "force": {
                "description": (
                    "Boolean (default false): allow deletion when presets still reference this "
                    "voice pack."
                )
            },
        },
    },
    "vault_list": {
        "group": "vault",
        "description": (
            "Purpose: List all long-term SQLite vaults with per-vault fact/viewer counts and the "
            "workspace-wide Lore RAG chunk count.\n"
            "Parameters: none.\n"
            "Returns: {vaults: [{id, name, filename, db_path, description, is_builtin, "
            "fact_count, viewer_count, workspace_lore_count}], count: int}. "
            "workspace_lore_count is shared by all vaults because LoreRAGStore is workspace-level."
        ),
        "parameters": {},
    },
    "vault_create": {
        "group": "vault",
        "description": (
            "Purpose: Exclusively create a brand-new long-term vault. Normalized duplicate "
            "names are rejected with an actionable suggested name and an existing .db is never "
            "overwritten.\n"
            "Parameters: name (required non-empty safe vault name); description (optional).\n"
            "Returns: {ok: true, vault: {id, name, filename, db_path, description, is_builtin, "
            "fact_count, viewer_count, workspace_lore_count}}. workspace_lore_count is the "
            "workspace-wide Lore RAG chunk count, not a per-vault count."
        ),
        "parameters": {
            "name": {
                "description": (
                    "Required new vault name; normalized lowercase key is used for the .db "
                    "file. Check vault_list first to avoid duplicate names."
                )
            },
            "description": {"description": "Optional short description of the vault's purpose."},
        },
    },
    "vault_list_facts": {
        "group": "vault",
        "description": (
            "Purpose: Read facts from one long-term vault, optionally filtered by the strict "
            "7 memory dimensions.\n"
            "Parameters: vault_id (required non-empty string); category (optional strict "
            "category: fact, preference, event, relationship, topic, gag, promise or Chinese "
            "label); limit (integer 1-500, default 50).\n"
            "Returns: {vault_id, facts: [{id, content, category, importance, source_note, "
            "created_at, last_accessed, access_count}], count: int}."
        ),
        "parameters": {
            "vault_id": {"description": "Required long-term vault key to inspect."},
            "category": {
                "description": (
                    "Optional strict memory dimension: fact, preference, event, relationship, "
                    "topic, gag, promise, or its Chinese label."
                )
            },
            "limit": {
                "description": "Maximum facts returned, integer 1-500 (default 50).",
                "minimum": 1,
                "maximum": 500,
            },
        },
    },
    "vault_add_facts": {
        "group": "vault",
        "description": (
            "Purpose: Add validated facts to a specific long-term vault.\n"
            "Parameters: vault_id (required non-empty string); facts (required non-empty list "
            "of {content, category, importance, source_note?} objects; category must be one of "
            "the 7 strict dimensions; importance integer 1-5; optional source_note string).\n"
            "Returns: {ok: true, vault_id, added_count: int, facts: [{id, content, category, "
            "importance, source_note}]}."
        ),
        "parameters": {
            "vault_id": {"description": "Required existing long-term vault key."},
            "facts": {
                "description": (
                    "Required non-empty list of fact objects, e.g. [{'content': '...', "
                    "'category': 'preference', 'importance': 4, 'source_note': 'VOD '}]."
                )
            },
        },
    },
    "lore_add_document": {
        "group": "lore",
        "description": (
            "Purpose: Ingest worldbuilding/VOD summary text into the workspace Lore RAG store "
            "after validating the target vault exists. Re-ingesting the same title replaces "
            "that source idempotently. The Lore RAG store is workspace-level, and its schema "
            "persists title/content chunks only (source_type is metadata, not persisted).\n"
            "Parameters: vault_id (required existing vault key); title (required non-empty "
            "source name); content (required non-empty text); source_type (optional provenance "
            "label, default agent_notes).\n"
            "Returns: {ok: true, vault_id, title, source_type_requested, source_type_persisted: "
            "false, workspace_lore_store: true, source_name, chunks_ingested: int, note}."
        ),
        "parameters": {
            "vault_id": {
                "description": "Required existing long-term vault key used to validate context."
            },
            "title": {
                "description": "Required non-empty lore source title (used as source_name)."
            },
            "content": {
                "description": "Required non-empty worldbuilding, VOD summary, or lore text."
            },
            "source_type": {
                "description": (
                    "Optional provenance label such as vod_summary, worldbuilding, or "
                    "agent_notes (default agent_notes)."
                )
            },
        },
    },
    "vts_activate_expression": {
        "group": "vts",
        "description": (
            "Purpose: LiveAgent-only helper to activate or deactivate a VTube Studio "
            ".exp3.json expression file on the active model.\n"
            "Parameters: expression_file (required non-empty string, e.g. 'blush.exp3.json' "
            "from vts_get_state.expressions); active (boolean, default true).\n"
            "Returns: on success {ok: true, expression_file: str, active: bool}; when VTS is "
            "offline {ok: false, offline: true, expression_file: str, active: bool, reason: str}; "
            "live VTSController raises VTSAPIError for an unknown expression file, while the "
            "offline StubVTSBackend returns {ok: false, expression_file, active, error}."
        ),
        "parameters": {
            "expression_file": {
                "description": (
                    "Required non-empty expression filename on the active model, e.g. "
                    "'blush.exp3.json'."
                )
            },
            "active": {
                "description": (
                    "Boolean (default true): true activates the expression, false "
                    "deactivates it."
                )
            },
        },
    },
}


def get_tool_description(tool_name: str) -> str:
    """Return the canonical description for one tool."""
    return str(TOOL_SPECS[tool_name]["description"])


def get_parameter_description(tool_name: str, parameter_name: str) -> str:
    """Return the canonical parameter description for one tool parameter."""
    spec = TOOL_SPECS[tool_name]["parameters"].get(parameter_name)
    if spec is None:
        raise KeyError(f"Missing TOOL_SPECS description for {tool_name}.{parameter_name}")
    return str(spec["description"])


def apply_schema_descriptions(tool_name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical descriptions and numeric bounds to JSON-schema properties in place."""
    properties = parameters.get("properties", {})
    for parameter_name, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        spec = TOOL_SPECS[tool_name]["parameters"].get(parameter_name)
        if spec is None:
            raise KeyError(f"Missing TOOL_SPECS description for {tool_name}.{parameter_name}")
        prop["description"] = str(spec["description"])
        for bound_key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if bound_key in spec:
                prop[bound_key] = spec[bound_key]
    return parameters


__all__ = [
    "AGENT_EXTRA_TOOL_NAMES",
    "ALL_TOOL_NAMES",
    "MCP_SERVER_INSTRUCTIONS",
    "MCP_TOOL_NAMES",
    "TOOL_SPECS",
    "apply_schema_descriptions",
    "get_parameter_description",
    "get_tool_description",
]
