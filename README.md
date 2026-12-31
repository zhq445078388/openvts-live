# NakaLive

**Give your virtual character a mind, a voice, and a life.**

**English** | [简体中文](README_ZH.md)

**NakaLive** (formerly **OpenVTS-Live**) is a **local-first AI VTuber software** connected to **VTube Studio**, licensed under **GNU AGPL-3.0-or-later** ([LICENSE](LICENSE)). Speech synthesis runs locally on CPU by default (`low` tier) with optional GPU-accelerated tiers (`medium` / `high`: **NVIDIA CUDA** or **AMD ROCm**, gated by hardware checks) and local `xhigh` (**IndexTTS 2.5 Q8_0** via `audio.cpp`, CPU by default with optional capability-gated Vulkan); speech recognition, lip-sync, and motion mixing run locally on CPU.

NakaLive brings together character personality, original multi-track voice synthesis, local SQLite memory, local speech recognition, live danmaku scheduling, VTube Studio motion control, direct multi-protocol LLM APIs, and Model Context Protocol (MCP) tools in one desktop and headless runtime.

> **Upgrade & legacy notice**: NakaLive was formerly named **OpenVTS-Live**. New builds launch via `NakaLive.exe`. Upgrading to NakaLive **uninstalls only the old program files** and **preserves all downloaded model weights and user assets** (including legacy engine weights that the new version no longer uses — note that legacy weights are not guaranteed to work directly with newer engines). **Uninstalling the old program** is separate from **deleting user data**: if you uninstall manually, choose **Keep data**, and back up your personal data (`data\`) beforehand. If an upgrade stops with a protection error, **do not manually wipe the folder**. Already-released legacy installers remain named `OpenVTS-Live-Setup-*.exe` / `OpenVTS-Live-Lite-Setup-*.exe`. The GitHub repository (`https://github.com/zhq445078388/openvts-live`) and homepage (`http://shajincheng.com/OpenVTS-Live.html`, HTTP verified; HTTPS certificate not currently valid) remain unchanged.

## Key Features

- **Local-First Core**: ONNX (`sherpa-onnx`), SQLite, and standard async Python; TTS, VAD, STT, lip-sync, memory search, and 60Hz Live2D parameter mixing run on CPU.
- **Streaming Replies & More Natural Presence**: LLM replies are spoken as they are generated, so the first sentence starts playing as soon as it is complete. The avatar can acknowledge the streamer with a short filler before answering, takes vocal tone and audio events (such as laughter) into account, remembers what it had actually said when interrupted, and speaks a short fallback line when the LLM fails. Idle breathing, gaze, and blinks look more natural, and the head moves gently with speech.
- **Live Controls & Pre-Stream Check**: The running view adds "Stop this line", "Pause AI replies", and "Speak directly", confirms before leaving a live session, and shows time to first audio. The "Pre-stream Check" panel checks LLM, TTS, STT, VTube Studio, microphone, and virtual cable one by one and opens the matching settings. Saving changed LLM settings runs a connection test first. The persona editor adds an optional "Speech Style" card (catchphrases, example dialogues, per-scene replies, and more).
- **Original Multi-Track Voice Blending & Four-Tier ZH/EN TTS**: Starting in **0.7.8**, `vendor/voice-mixer` / OpenVoice V2 has been removed and **Japanese TTS is currently unavailable** (legacy JP configs/assets are preserved read-only without silent Chinese fallback). All four tiers support **Chinese (ZH) & English (EN)**: `low` (default, **GPT-SoVITS v2ProPlus** CPU FP32), `medium` (**GPT-SoVITS v2ProPlus** GPU FP32 for **NVIDIA CUDA** / **AMD ROCm**, with explicit CPU fallback), `high` (**Fun-CosyVoice3-0.5B-2512** quantized GGUF + `cosyvoice.dll` anonymous pipe, Vulkan/CPU), and `xhigh` (local **IndexTTS 2.5 Q8_0** via `audio.cpp`, 22050 Hz mono WAV, emotion vector & alpha control, segment-level streaming, direct reference-audio cloning, CPU by default with capability-gated Vulkan; no native laughter/breath tags, CPU ~20–30 s/utterance, EN untested). Includes multi-file reference blending, background conservative reference denoising, pure-NumPy 5-stage post-processing, and formant-preserving pitch shifting.
 - **Auditionable Slurred Speech Styles & Explicit Action Durations**: Three speech styles — `normal`, `tongue_out` (softened sibilants with a subtle airy lisp while keeping vowels bright), and `cheek_puff` (steep low-pass with warm 260-550 Hz cavity resonance and softened attacks) — auto-match held `tongue_out`/`silly_face`/`cheek_puff` poses and can be auditioned in the voice editor and running view. `vts_perform_action` uses each action's recommended single-shot duration when `duration` is omitted, holds indefinitely with `duration=0`, and plays for N seconds when `duration>0`.
- **VTube Studio Dual Tracking Profile & 12 Actions**: Non-destructive switching between standard **`ios`** tracking (default) and **`vbridger`** ARKit custom parameters (including `CheekPuff` and `TongueOut`) without modifying existing `.vtube.json` files. 12 procedural actions — body/head gestures plus expressive `tongue_out`, `pout`, `cheek_puff`, `silly_face`, and `wink` — drive real ARKit/VB channels in `vbridger` mode and automatically filter to standard Live2D fallbacks in `ios` mode. Verified live against VTube Studio `1.35.10`.
- **Per-Model VTS Adapter & Expression Allowlist**: Dedicated **Model Adapter** page stores per-model overrides (tracking profile, idle eye openness / mouth amplitude, emotion durations) and `.exp3.json` / hotkey expression bindings independently of preset/persona creation. It can read the expressions of the loaded model in one click, auto-matches 31 common expressions (preserving manual edits and avoiding negation false positives), only lets you enable an expression after writing a description, and only triggers expressions on the allowlist with `persistent`/`toggle`/`oneshot` state reporting; switching the loaded VTS model mid-stream switches the matching settings with a notice.
- **Direct Multi-Protocol LLM Integration**: Calls provider APIs directly with zero third-party client relay, supporting `openai_chat`, `openai_responses`, `anthropic_messages`, and `gemini_native` protocols (with configurable presets such as DeepSeek, Alibaba DashScope/Qwen, OpenAI, and more).
- **3-Layer Local Memory & Streaming Lore RAG**: Single-file SQLite (WAL mode) local storage combining short-term session history with local keyword/context search (no extra LLM calls), async idempotent consolidation into long-term vaults across 7 dimensions (fact, preference, event, relationship, topic, gag, promise), and streaming Lore RAG (`FTS5` + CJK fallback + optional `sqlite-vec`).
- **Audio Input & Anti-Self-Listening**: `Silero VAD` (with `Energy VAD` fallback) + `SenseVoice` STT guarded by `EchoGate` (default `350 ms` tail cooldown after TTS playback, optional barge-in with `600 ms` hangover).
- **Multi-Platform Danmaku & Priority Scheduler**: Supports **Bilibili** (official Open Live & Web WS) and **Douyin** (local Relay WS & passive CDP observation), backed by a priority scheduler (`P0_MIC` > `P1_PAID` > `P2_DANMAKU` > `P3_IDLE`) with deduplication, per-user cooldown, blocked words, and prompt-length batching.
- **MCP Server (`stdio` & Streamable HTTP)**: Exposes **38 tools** and the `vts://state` resource for VTS control, TTS speech, memory search/consolidation, secret-safe LLM config management, presets, personas, the 6-voice ZH/EN built-in catalog and custom blends, long-term vaults/lore, and explicit `vault_id` idempotent commits. Server instructions and every tool/parameter contract come from one shared `tool_docs.py` source; secrets are redacted and `vault_create` never overwrites a duplicate normalized name.
- **Open-Source Agent Skill (`skills/openvts-live/SKILL.md`)**: A portable playbook for Claude Code / Codex / Cursor / Cindy / OpenClaw covering VOD/notes-to-preset, API setup, voice blending, memory cleaning, and portable file formats. The desktop app mounts a reusable `AgentGuideCard` with one-click copies of the Skill path, MCP command, and four ready-to-send prompts, while persona editing stays manual-form-first.
- **Fluent Desktop UI & Local Web Debug Console**: Native `PySide6-Fluent-Widgets` desktop interface (`openvts-live ui`), plus a lightweight offline-capable Web Debug Console (`openvts-live web`) and transparent OBS subtitle overlays.

## Quick Start for Users (Windows)

> **No command line or Python installation required: launch `NakaLive.exe` (already-released legacy installers remain `OpenVTS-Live-Setup-0.7.7.exe` / `OpenVTS-Live-Lite-Setup-0.7.7.exe`).**

**Create Voice** lets you switch the preview tier without changing live settings, recordings or blend weights. Ultra (`xhigh`) uses local **IndexTTS 2.5 Q8_0** (`index-tts2_5-q8_0.gguf`, ~3.26 GiB) + portable `audio.cpp` runtime (~41 MiB CPU / ~58 MiB optional Vulkan); release packages **never bundle or distribute restricted model weights** — users must explicitly confirm the bilibili model license notice (non-OSI; separate commercial license required above 100M MAU or 100M RMB annual revenue; outputs may not be used to train or improve other commercial AI models; derivative distributions must disclaim bilibili endorsement; `audio.cpp` runtime is Apache-2.0) before on-demand download or local directory import. The main app Python checks for and best-effort completes PyAV independently of the voice tier (fresh install, upgrade maintenance, or ultra-only setups), without blocking WAV or basic features when offline. If M4A still cannot be decoded, click **Repair decoder** on the file track (installs the decoder into the main Python only, downloads no voice models, and retries automatically on success) or convert the file to WAV.

File tracks enable **Denoise (recommended)** by default: import runs in the background, decodes with comb-free stereo-to-mono downmixing and anti-aliased 24 kHz mono resampling, and applies adaptive NumPy spectral-subtraction denoising v2 (clean high-SNR or continuous clean speech bypasses or tapers attenuation; no external model; results vary with source and noise) while showing the real stage, percentage, and elapsed time with cancellation. Denoised files are cached as `data\cache\reference_denoise\<source-SHA256>_v2.wav` and reused while valid (legacy `_v1.wav` caches are superseded automatically). If processing fails, choose **Retry** or **Use original file** (retrying reprocesses; choosing the original or unchecking Denoise uses the source directly), and missing or invalid cache entries fall back to the original file when loading. Missing decoder and unreadable file errors are reported separately with **Retry** and **Use original file**; missing-decoder errors also offer **Repair decoder**, technical details stay collapsible, and stale results after cancel, remove, or track replacement are ignored.

For file-based voices (all tiers), saving stores a **self-contained voice preset directory** under `data\voices\<voice_id>\` containing `manifest.json` (relative references only plus all editable parameters such as track order, weights, denoise flags, and reference text), `originals\` (exact raw source bytes, including pseudo-WAV containers), `effective\` (per-track effective 24 kHz mono reference WAVs without collapsing multi-track voices), and read-only legacy `features\` (preserved without deletion or overwrite for backward compatibility; `xhigh` IndexTTS 2.5 clones directly from the stored reference audio and never forces extra model downloads on lower tiers). Reopening, renaming, or switching tiers (`low`/`medium`/`high`/`xhigh`) reuses saved assets without redundant denoising or recomputation; toggling **Denoise** regenerates from stored raw originals instead of recursively denoising processed WAVs, and legacy packs with processed audio only are clearly marked as missing originals. Exporting a `.voicepack`, `.voice.json`, or `.preset.yaml` bundles raw originals, editable parameters, per-track effective WAVs, and legacy features by default (zero host absolute paths, unrelated files, or secrets) with a privacy reminder and an optional config-only mode; importing verifies all hashes and safe archive paths before restoring locally into a fresh data directory. *(IndexTTS 2.5 verification scope: CPU ZH verified at ~20–30 s/utterance, 22050 Hz mono WAV; Vulkan smoke-tested only on AMD R9700 at ~9 s and marked unverified/candidate on other GPUs; EN not separately verified and Japanese TTS is unavailable in 0.7.8; segment-level streaming only; no native laughter/breath tags — `<轻笑/>` maps to expression only and `<吸气/>` is dropped.)*

1. **Install**: Run `NakaLive-Lite-Setup-<version>.exe` (**Lite-only** lightweight online installer, per-user install under `%LOCALAPPDATA%\Programs\NakaLive`, no administrator prompt; already-released legacy installers `OpenVTS-Live-Setup-0.7.7.exe` / `OpenVTS-Live-Lite-Setup-0.7.7.exe` remain recognized for upgrades). Upgrading over an existing runtime performs an incremental app update without re-downloading verified model weights. The installed folder contains strictly 4 root items: `NakaLive.exe`, `data\`, `skills\`, `runtime\`.
2. **Launch**: Double-click `NakaLive.exe`. The Lite package ships only the launcher and app wheel (no bundled `runtime\python`, `vendor/voice-mixer`, third-party runtime libraries, or models). On first launch it automatically downloads and prepares the portable Python 3.11.9 runtime under `runtime\python\` — no system Python or manual setup required. When official download endpoints are slow or blocked, the launcher automatically probes and falls back to mainland China mirrors (control with `OPENVTS_MIRROR_MODE=cn|auto|global`, default `auto`).
3. **Opening it again while already running**: A confirmation dialog warns that continuing will close the old instance and restart (default button is **No**), so an active livestream is never closed by accident. Choosing No keeps the existing instance and exits.
4. **Subsequent launches**: No black console window appears; the desktop UI opens directly.
5. **If startup or maintenance fails**: The app first writes the failure stage, selected mirror and actual download sources, exit code, and useful stdout/stderr to `data\logs` with credentials, tokens, proxy credentials and URL query strings redacted and size-bounded rotation. It then shows one Chinese confirmation dialog with the exact log path. Only choosing **OK** opens that specific log with system Notepad; Cancel or closing the dialog does not open it. Silent, CLI and headless modes never show the dialog. If the log is unwritable or Notepad cannot start, the message reports the actual path/error and how to open it manually.
6. Once the app opens, fill in your LLM API key in the left panel / wizard to start creating a VTuber preset. Persona editing is manual-first, and the right-hand prompt card lets you hand setup to your preferred AI assistant. If VTube Studio is not running yet, you can still explore the local UI preview.
7. **Speech & mic recognition (voice pack)**: STT/VAD (`SenseVoice` + `Silero VAD`) downloads automatically with one click (「一键下载语音包」 or `openvts-live download-models`). Supported ZH/EN TTS engines (**GPT-SoVITS v2ProPlus** for `low`/`medium`, **CosyVoice3** for `high`, **IndexTTS 2.5** for `xhigh`; Japanese TTS is currently unavailable) install on demand from Settings or the Launcher without bundling weights in the installer.

> **Python version note**: The portable package uses **Python 3.11.9**. Verified installed metadata shows `mcp 2.4.0`, `numpy 2.4.6`, and `websockets 17.4` all require Python >= 3.11, and the codebase uses `enum.StrEnum` (Python 3.11+), so Python 3.10 is not supported without a separate backport.
>
> **Upgrades & uninstall**: Upgrading from legacy **OpenVTS-Live** to **NakaLive** **uninstalls only the old program files** before installing the new version, while **preserving all downloaded models/weights and personal data (`data\`)** — including legacy engine weights (legacy models are kept intact and not promised to run on newer engines). **Uninstalling the program** and **deleting data** are separate: when uninstalling standalone, choose **Keep data**; back up `data\` before upgrading; if upgrade protection aborts, **do not manually wipe the directory**. Passing `/S /DELETEUSERDATA` performs a silent uninstall that also removes personal data.

### What's in the release folder?

The installed / portable `OpenVTS-Live` folder keeps strictly 4 root items:

| File / Folder | Purpose |
| --- | --- |
| `NakaLive.exe` | **Daily entrypoint**: native launcher and environment manager (also supports `--manage`, `--check`, `--maintain`, `--model-status`) |
| `runtime\` | Self-contained Python 3.11.9 runtime, installed dependencies (`openvts_live` wheel), launcher scripts, manifest, icon and license |
| `skills\` | Portable external Agent Skill (`skills\openvts-live\SKILL.md` and references) |
| `data\` | **Your personal data**: config, API keys, personas, voices, memory vaults, logs (never uploaded; preserved across upgrades) |

For the open-source source repository itself, `src/`, `tests/`, `scripts/`, `packaging/`, `skills/`, `docs/` contain code, tests, launcher/release scripts, and developer documentation — end users do not need to open these.

## Configuration & Privacy

All runtime configuration, API keys, VTS auth tokens, SQLite vaults, and downloaded models live locally under `data/` (excluded from Git via [.gitignore](.gitignore)). Network services bind to `127.0.0.1` by default. Startup errors and maintenance results are written to `data\logs\launch.log`; each launcher failure is also stored as a separate `data\logs\launcher-failure-*.log` report (newest 8 kept; `launch.log`/`launcher.log` rotate at 1 MiB with 2 backups) with sensitive values redacted. Review [SECURITY.md](SECURITY.md) before connecting external APIs or exposing any local port.

When installed on another drive, temporary files, pip/uv download caches, managed Python, Torch/HuggingFace/ModelScope caches, voice models and STT models stay under the selected installation's `data/` directory. No system environment variables are modified and downloads never fall back to the system drive. On startup, recognisable legacy models and caches are migrated safely; redundant verified copies are reclaimed file by file only when the handoff is trusted and this app exclusively owns them. **Settings → Storage** shows usage, actual bytes freed, retained reasons, safe cleanup, and read-only locations/usage of shared pip/uv/HuggingFace caches with an open-folder entry (they are never auto-deleted or bulk-cleared). Shared caches, external custom paths, audition recordings and unknown files are never bulk-deleted. See [docs/storage-management.md](docs/storage-management.md).

The Windows uninstaller confirmation page adds an unchecked-by-default option to delete downloaded models and caches (reinstallation will require downloading them again; separate from the existing personal-data deletion prompt). When selected it removes only recognised app-downloaded TTS/STT model files and app caches file by file, preserving user recordings, personas, config, custom files, external/shared caches and links. Same-directory or cross-drive upgrades merge the new per-file build manifest instead of recursively clearing `skills`/`runtime`; official files including the root entry exe are staged, verified and atomically replaced with temporary rollback cleanup, while reliable user-modified/custom conflicts (including unrelated directory/file path conflicts) are safely backed up with a clearly reported restore location, and unloading removes only manifest-verified official program files while preserving user additions and links.

## Developer / CLI Usage

> The sections below are for developers, automation scripts, and headless deployments. Ordinary users only need to run `OpenVTS-Live.exe`.

### Architecture

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        Mic["Microphone (Silero VAD + SenseVoice STT)"]
        Bili["Bilibili (Open Live / Web WS)"]
        Dy["Douyin (Relay WS / Passive CDP)"]
        MCPClient["External MCP Client (stdio / HTTP)"]
    end

    subgraph Core["OpenVTS-Live Core"]
        Echo["EchoGate (Anti-Echo)"]
        Sched["Priority Scheduler (P0-P3)"]
        Agent["Live Agent (Multi-Protocol LLM API)"]
        Mem["3-Layer SQLite Memory + Lore RAG"]
        TTS["4-Tier ZH/EN TTS (GPT-SoVITS v2ProPlus / CosyVoice3 / IndexTTS 2.5)"]
        Mixer["60Hz Motion Mixer (ios / vbridger)"]
        Web["Web Debug Console + Subtitle WS"]
    end

    subgraph Outputs["Outputs"]
        VTS["VTube Studio (127.0.0.1:8001)"]
        AudioOut["VB-Cable / Audio Output"]
        OBS["OBS Browser Source (Subtitles)"]
    end

    Mic --> Echo --> Sched
    Bili --> Sched
    Dy --> Sched
    Sched --> Agent
    Mem <--> Agent
    Agent --> TTS
    Agent --> Mixer
    MCPClient <--> Mixer
    MCPClient <--> TTS
    MCPClient <--> Mem
    TTS --> AudioOut
    TTS --> Echo
    TTS --> Mixer
    TTS --> Web
    Web --> OBS
    Mixer --> VTS
```

### 5-Minute Quick Start (Development)

#### Requirements

- Python **3.11+** (tested on 3.11 and 3.12)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `pip`
- Optional: [VTube Studio](https://denchisoft.com/) with Public API enabled (`127.0.0.1:8001`), [VB-Cable](https://vb-audio.com/Cable/) for virtual audio routing, and OBS Studio

#### 1. Install

```bash
uv venv
uv pip install -e ".[desktop,audio,danmaku,dev]"
```

Available optional extras in [pyproject.toml](pyproject.toml):

| Extra | Packages | Purpose |
| --- | --- | --- |
| `desktop` | `PySide6`, `PySide6-Fluent-Widgets`, `qasync` | Native Fluent desktop UI |
| `audio` | `numpy`, `sounddevice`, `sherpa-onnx`, `soundfile` | TTS, VAD/STT, voice blending, playback |
| `danmaku` | `aiohttp` | Optional async HTTP support for danmaku integrations |
| `dev` | `pytest`, `pytest-asyncio`, `ruff` | Testing and linting |

#### 2. Initialize Local Data Directory & Check Environment

```bash
# Create ./data subdirectories and default config.yaml
openvts-live init

# Optionally choose a provider preset or VTS tracking profile
openvts-live init --data-dir ./data --provider deepseek --vts-profile ios

# Diagnose Python, packages, audio devices, model readiness, and VTS port
openvts-live doctor

# Headless / CI check without probing VTube Studio
openvts-live doctor --skip-vts

# Download and enable the built-in voice pack (speech + mic recognition; supports --only tts|stt and --mirror auto|cn|global)
openvts-live download-models
```

#### 3. Run OpenVTS-Live

```bash
# Launch the Fluent desktop UI (same as running `openvts-live` with no arguments)
openvts-live ui

# Launch desktop UI in local preview mode without connecting to VTube Studio
openvts-live ui --no-vts

# Start the local Web Debug Console (http://127.0.0.1:8766/)
# and OBS transparent subtitle route (http://127.0.0.1:8766/obs-subtitle)
openvts-live web

# Or test the Web Debug Console without VTube Studio installed
openvts-live web --mock-vts

# Run the MCP server over stdio (default, safe logging to stderr only)
openvts-live mcp

# Run the MCP server over Streamable HTTP (endpoint: http://127.0.0.1:8767/mcp)
# Note: default MCP port and subtitle WS port are both 8765, so specify a distinct --port
# (or pass --no-subtitles) when running HTTP transport.
openvts-live mcp --transport http --port 8767
```

The native launcher also exposes troubleshooting/automation flags:

```powershell
# Read-only check of runtime readiness and data/config.yaml existence (JSON output)
& .\OpenVTS-Live.exe --check

# Open the environment manager (updates / dependencies / voice models / mirrors)
& .\OpenVTS-Live.exe --manage

# Force runtime dependency check/repair (automatic CN mirror fallback)
& .\OpenVTS-Live.exe --maintain

# Attached console mode (uses the [y/N] restart prompt)
& .\OpenVTS-Live.exe --console --no-vts

# Automation: exit immediately if running / automatically replace the old instance
& .\OpenVTS-Live.exe --abort-if-running
& .\OpenVTS-Live.exe --replace-existing
```

#### 4. Export Standalone OBS Subtitles (Optional)

If you prefer loading a local HTML file directly in OBS Browser Source instead of `http://127.0.0.1:8766/obs-subtitle`:

```bash
openvts-live subtitle-html --output subtitle.html --host 127.0.0.1 --port 8765
```

For full streaming setup (VTube Studio transparent capture, Spout2, VB-Cable routing, EchoGate tuning, and OBS troubleshooting), see [docs/obs-vbcable-guide.md](docs/obs-vbcable-guide.md).

### MCP Tools & Resource

When running `openvts-live mcp`, the server exposes:

- **Resource**: `vts://state` — live snapshot of the VTube Studio connection and avatar state
- **VTS Tools**: `vts_get_state`, `vts_set_emotion`, `vts_perform_action` (12 actions incl. `tongue_out`, `pout`, `cheek_puff`, `silly_face`, `wink`), `vts_set_parameters`, `vts_list_parameters`, `vts_trigger_hotkey`, `vts_move_model`
- **TTS Tools**: `tts_speak`, `tts_stop`, `tts_get_status`
- **Memory Tools**: `memory_get_pending_short_term`, `memory_commit_long_term` (optional `vault_id` + idempotent retries), `memory_search`, `memory_search_short_term`, `memory_get_viewer_context`
- **Config & Asset Tools**: `config_get_llm`, `config_update_llm`, `config_test_llm`; `preset_*` (5); `persona_list`, `persona_create`, `persona_get_draft`, `persona_update_fields`; `voice_*` (6, including the 7-voice MeloTTS catalog); `vault_*` (4) and `lore_add_document`
- **External Agent Skill**: Full workflows and schemas live in `skills/openvts-live/SKILL.md`, `references/workflows.md`, and `references/formats.md`; connect with `openvts-live mcp --data-dir "<data_dir>"`.
- **Contracts & Instructions**: Server `instructions` cover all tool groups, the `ios`/`vbridger` dual-profile rule, call flows, and return/error semantics; every parameter carries a schema description sourced from `src/openvts_live/mcp_server/tool_docs.py`.

### Project Structure

```text
src/openvts_live/
├── cli.py              # CLI entrypoint (ui, init, web, mcp, subtitle-html, doctor, download-models)
├── logging_setup.py    # Structured stderr-only logging (safe for MCP stdio)
├── danmaku/            # Bilibili (Open Live/Web), Douyin (Relay WS/CDP), priority scheduler
├── llm/                # Multi-protocol direct LLM client, live agent, sniffer
├── mcp_server/         # MCP server (38 tools), backend protocols, admin providers
├── memory/             # SQLite short-term, long-term vaults, streaming Lore RAG, consolidator
├── models/             # Pydantic config, asset, event, and VTS data models
├── runtime/            # LiveSessionOrchestrator tying input, LLM, TTS, VTS, and memory
├── storage/            # MeloTTS 7-voice catalog, local asset repository, packaged path resolver, and STT/VAD model downloader (model_downloader.py)
├── stt/                # Mic capture, Silero/Energy VAD, SenseVoice ASR, EchoGate
├── tts/                # 4-tier TTS engines, capabilities, pure-NumPy postprocess, single-pass speed/pitch, lip-sync, subtitles
├── ui/                 # PySide6-Fluent desktop app and reusable widgets
├── vts/                # VTS WebSocket client, 60Hz MotionMixer, ios/vbridger profiles, mock server
└── web/                # Local Web Debug Console and OBS subtitle HTTP route
skills/openvts-live/    # Portable external Agent Skill (SKILL.md + references/)
```

### Building a Windows Release (Maintainers)

Requirements: Windows 10/11, Python 3.11+, the built-in .NET Framework 4.x `csc.exe`, and local **NSIS 3.13** (`C:\Program Files (x86)\NSIS\makensis.exe`). `makensis.exe` is discovered via `--makensis`, `PATH`, `NSIS_HOME` / `OPENVTS_MAKENSIS_PATH`, standard install directories, and the HKLM NSIS registry key.

```powershell
# Build the Lite online installer release (4-item layout without runtime/python + NSIS Lite installer + manifest + checksums)
python scripts\build_windows_release.py
```

The builder writes to `<repo>/dist/` in a standalone clone and `<workspace-root>/release/` when the repository lives inside a workspace-wrapper layout (`openvts-live/` + sibling `workspace/`). Normal releases build **Lite only** (no bundled `runtime/python`, third-party runtime libraries, or models; `--mode full` and `--mode all` are disabled). It produces:

- `NakaLive-Lite/` — strictly 4 root items: `NakaLive.exe`, empty `data/`, `skills/`, `runtime/` (bundled `openvts_live-*.whl`, no `runtime/python/`)
- `NakaLive-Lite-Setup-<version>.exe` — lightweight online NSIS v3.13 Chinese MUI2 installer (~1 MB; prepares runtime and dependencies under the selected install folder on first launch without writing caches back to the system drive)
- `release_manifest.json` and `SHA256SUMS.txt` (registers only the Lite installer for normal builds; legacy Full/portable release asset recognition remains intact for already-released versions)

Useful flags: `--output-dir`, `--build-dir`, `--python-source` (optional override for building the pure-Python wheel; defaults to current `sys.executable`, no private Python source required), `--makensis <path>`, `--skip-installer`, `--skip-smoke`. The build finishes with headless Lite smoke checks: `lite_layout`, `runtime_python_absent`, `bundled_wheel`, `probe_ready_missing`, `check_missing_runtime`.

> **Workspace-wrapper note**: When developing inside a workspace-wrapper checkout, local runtime and data folders live under the sibling `workspace/` (`workspace/python_embeded`, `workspace/data`, `workspace/.venv`, `workspace/.cache`), while `openvts-live/` stays a clean pure-OSS Git repository.

### Contributing & Documentation

- [OBS + VB-Cable + VTube Studio Streaming Guide (中文)](docs/obs-vbcable-guide.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security & Platform Ethics Policy](SECURITY.md)
- [Technical Proposal (中文)](docs/technical-proposal.md)

## License

NakaLive (formerly OpenVTS-Live) is free software released under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE) for the full text.
