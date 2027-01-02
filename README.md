# NakaLive

**Give your virtual character a mind, a voice, and a life.**

**English** · [简体中文](README_ZH.md) · [Download v0.7.13 for Windows x64](https://github.com/zhq445078388/openvts-live/releases/tag/v0.7.13) · [Website](http://shajincheng.com/NakaLive.html)

NakaLive is a local-first AI VTuber app for VTube Studio. Define a character personality, design a voice and give your avatar a memory. It can listen to your microphone, respond to Bilibili or Douyin danmaku, and animate your model as it speaks.

## What's new in v0.7.13

- Fixed High-tier CosyVoice3 (`cosyvoice.dll` / `cosyvoice-cli.exe`) and Ultra-tier IndexTTS 2.5 (`audiocpp.dll`) native loading on Windows install paths containing Chinese or other non-ASCII characters. Native workers now use pure-ASCII relative, 8.3 short, or staged temporary paths (with a lossless ANSI fallback) instead of failing with `model path does not exist`, and startup errors are condensed while the full traceback remains in the log.
- Fixed a Windows launcher Job Object race during process-tree startup, making repeated launches and quick child exits more reliable.

## Get started on Windows

1. Download **`NakaLive-Lite-Setup-0.7.13.exe`** (1.42 MiB) from [GitHub Releases](https://github.com/zhq445078388/openvts-live/releases/tag/v0.7.13) or the [website](http://shajincheng.com/NakaLive.html). The installer size excludes the runtime and models.
2. Launch `NakaLive.exe` while online. On a fresh install the launcher sets up a private Python runtime and the required packages. You can move the startup window by dragging it.
3. Choose a voice tier and download its models when needed. Import a reference recording you have permission to use, adjust the tracks, audition the result and save the voice preset.
4. Configure an LLM provider and test a reply in local preview. To drive an avatar, install [VTube Studio](https://denchisoft.com/) separately, enable its public API and approve the connection. See the [OBS and audio routing guide](docs/obs-vbcable-guide.md) for streaming.

## Choose a voice tier

All four tiers support **Chinese and English**. Japanese speech is unavailable in v0.7.13. If a saved profile uses Japanese, select Chinese or English before synthesis.

| Tier | Engine | Where it runs |
| --- | --- | --- |
| Standard (`low`, default) | GPT-SoVITS v2ProPlus | CPU |
| Medium (`medium`) | GPT-SoVITS v2ProPlus | Compatible NVIDIA CUDA or AMD ROCm GPU, with CPU fallback |
| High (`high`) | CosyVoice3 | Vulkan or CPU |
| Ultra (`xhigh`) | IndexTTS 2.5 | CPU by default, optional Vulkan on supported hardware |

The old `voice-mixer` component has been removed. Multi-track editing, preview and saving presets are still available. Model weights and third-party runtimes have their own licenses. Review the terms before downloading or using them commercially. See [voice installation and troubleshooting](docs/voice-runtime-install.md).

## Upgrading from OpenVTS-Live

The installer uninstalls only the old program files and preserves all downloaded model weights and user assets, including settings, voices and memory. Older weights may be incompatible with the new engines. The launcher reuses compatible dependencies and installs missing or changed packages.

Back up your personal data before upgrading. If uninstalling manually, choose **Keep data** and leave model deletion unchecked. If a protection check interrupts the upgrade, **do not manually wipe the folder**. See [storage and recovery](docs/storage-management.md).

Older installers use names such as `OpenVTS-Live-Setup-*.exe`. The [old website](http://shajincheng.com/OpenVTS-Live.html) redirects to NakaLive. The [repository](https://github.com/zhq445078388/openvts-live) and `openvts-live` CLI name remain available.

## Live controls and privacy

- Pause replies, interrupt a line or speak directly. Check your microphone, speech engines, LLM connection and VTube Studio before going live.
- Configure expressions per avatar, route audio to your streaming software and display subtitles in OBS. For automation, see the [agent guide](skills/openvts-live/SKILL.md).
- Speech processing and SQLite memory run locally. A remote LLM provider receives prompts and the context included in requests. Keep `data/` and API keys private. Check `data/logs/` when troubleshooting and review [SECURITY.md](SECURITY.md) before sharing logs or exposing local services.

## Developer / CLI Usage

> The sections below are for developers, automation scripts, and headless deployments. Ordinary users only need to run `NakaLive.exe`.

### Architecture

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        Mic["Microphone (Silero VAD + SenseVoice STT)"]
        Bili["Bilibili (Open Live / Web WS)"]
        Dy["Douyin (Relay WS / Passive CDP)"]
        MCPClient["External MCP Client (stdio / HTTP)"]
    end

    subgraph Core["NakaLive Core"]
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
git clone https://github.com/zhq445078388/openvts-live.git
cd openvts-live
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

Activate the virtual environment before running the commands below. Use `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash on Linux or macOS.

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

#### 3. Run NakaLive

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
& .\NakaLive.exe --check

# Open the environment manager (updates / dependencies / voice models / mirrors)
& .\NakaLive.exe --manage

# Force runtime dependency check/repair (automatic CN mirror fallback)
& .\NakaLive.exe --maintain

# Attached console mode (uses the [y/N] restart prompt)
& .\NakaLive.exe --console --no-vts

# Automation: exit immediately if running / automatically replace the old instance
& .\NakaLive.exe --abort-if-running
& .\NakaLive.exe --replace-existing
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
- **Config & Asset Tools**: `config_get_llm`, `config_update_llm`, `config_test_llm`; `preset_*` (5); `persona_list`, `persona_create`, `persona_get_draft`, `persona_update_fields`; `voice_*` (6, including the Chinese and English voice catalog); `vault_*` (4) and `lore_add_document`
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
├── storage/            # Chinese and English voice catalog, local asset repository, packaged path resolver, and STT/VAD model downloader (model_downloader.py)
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
- `NakaLive-Lite-Setup-<version>.exe` — lightweight online NSIS v3.13 Chinese MUI2 installer (1.42 MiB in v0.7.13; prepares runtime and dependencies under the selected install folder on first launch without writing caches back to the system drive)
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
