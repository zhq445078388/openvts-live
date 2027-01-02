# NakaLive

**你的 AI 中之人** · Give your virtual character a mind, a voice, and a life.

[English](README.md) · **简体中文** · [下载 Windows x64 版 v0.7.13](https://github.com/zhq445078388/openvts-live/releases/tag/v0.7.13) · [官网](http://shajincheng.com/NakaLive.html)

NakaLive 是一款配合 VTube Studio 使用的 AI 虚拟主播软件。你可以设定角色性格、调出喜欢的声线，让角色记住之前的对话。直播时，角色能听你说话、回复哔哩哔哩和抖音弹幕，还会跟随语音调整口型和表情。

## v0.7.13 更新

- 修复 Windows 中文或非 ASCII 安装目录下，高档 CosyVoice3（`cosyvoice.dll` / `cosyvoice-cli.exe`）与超高档 IndexTTS 2.5（`audiocpp.dll`）原生加载失败并报 `model path does not exist` 的问题。原生 Worker 现在优先使用纯 ASCII 相对路径、8.3 短路径或临时中转路径，并提供无损 ANSI 回退；启动失败提示已精简，完整回溯仍保留在日志中。
- 修复 Windows 启动器进程树 Job Object 在启动阶段的竞态问题，提高连续启动和子进程快速退出时的稳定性。

## 在 Windows 上开始使用

1. 从 [GitHub Releases](https://github.com/zhq445078388/openvts-live/releases/tag/v0.7.13) 或[官网](http://shajincheng.com/NakaLive.html)下载 **`NakaLive-Lite-Setup-0.7.13.exe`**。在线安装包约 1.42 MiB，运行环境和模型另行下载。
2. 联网打开 `NakaLive.exe`。全新安装时，启动器会自动准备独立的 Python 环境和所需依赖，无须手动安装 Python。启动窗口可以拖动。
3. 选择语音档位，按需下载模型。导入有权使用的参考录音，调整各轨配比，试听满意后定稿并保存声线预设。
4. 配置大模型服务，在本地预览中试聊。需要驱动虚拟形象时，单独安装 [VTube Studio](https://denchisoft.com/)，打开公共 API 并允许连接。开播前可参考 [OBS 推流与音频设置指南](docs/obs-vbcable-guide.md)。

## 怎么选语音档位

四档均支持**中文和英文**。v0.7.13 暂不开放日语语音。旧配置选用日语时，请先切换到中文或英文再合成。

| 档位 | 语音引擎 | 运行方式 |
| --- | --- | --- |
| 标准档（`low`，默认） | GPT-SoVITS v2ProPlus | CPU |
| 中档（`medium`） | GPT-SoVITS v2ProPlus | 兼容的 NVIDIA CUDA 或 AMD ROCm 显卡，可回退到 CPU |
| 高档（`high`） | CosyVoice3 | Vulkan 或 CPU |
| 超高档（`xhigh`） | IndexTTS 2.5 | 默认 CPU，硬件支持时可启用 Vulkan |

本版已移除旧版 `voice-mixer` 组件，保留多轨捏声、试听和定稿保存。模型权重和第三方运行库各有许可条款，下载或商用前请先确认。遇到问题可查看[语音引擎安装与故障排查](docs/voice-runtime-install.md)。

## 从 OpenVTS-Live 升级

升级时只卸载旧程序，保留配置、声线、记忆和已下载的模型权重。旧引擎权重也会保留，但新引擎未必能直接使用。启动器复用兼容的运行环境，只补装缺失或有变化的依赖。

建议先备份个人数据。手动卸载时选择**保留数据**，不要勾选删除模型和缓存。卸载程序和删除数据是两项独立操作。若升级因保护检查中止，**请勿手动清空目录**，可参考[存储管理说明](docs/storage-management.md)。

历史安装包沿用 `OpenVTS-Live-Setup-*.exe` 等旧文件名。[旧网址](http://shajincheng.com/OpenVTS-Live.html)会跳转到新官网，[开源仓库](https://github.com/zhq445078388/openvts-live)地址和 `openvts-live` 命令仍可使用。

## 直播控制与隐私

- 开播前可以检查麦克风、语音引擎、大模型服务和 VTube Studio 的连接。直播中可随时暂停回复、打断当前语音或直接指定台词。
- 可为不同形象设置表情，在 OBS 显示字幕并接入直播音频。需要自动化操作时可查看 [Agent 使用指南](skills/openvts-live/SKILL.md)。
- 语音在本地处理，记忆保存在本地 SQLite 数据库。使用远程大模型时，提示词和请求所含的上下文会发给所选服务商。请妥善保管 `data/` 和密钥。启动问题可查看 `data/logs/`，分享日志或开放本地端口前请阅读[安全说明](SECURITY.md)。

## 开发者与命令行进阶

> 下面内容面向开发者、自动化脚本与无头服务器部署。普通用户只需要运行 `NakaLive.exe`，无需阅读本节。

### 系统架构

```mermaid
flowchart LR
    subgraph Inputs["输入层 (Inputs)"]
        Mic["麦克风 (Silero VAD + SenseVoice STT)"]
        Bili["B站弹幕 (Open Live / Web WS)"]
        Dy["抖音弹幕 (Relay WS / 被动 CDP)"]
        MCPClient["外部 MCP 客户端 (stdio / HTTP)"]
    end

    subgraph Core["NakaLive 内核"]
        Echo["EchoGate (防自听回声)"]
        Sched["优先级调度器 (P0-P3)"]
        Agent["Live Agent (多协议 LLM 直连)"]
        Mem["三层 SQLite 记忆 + Lore RAG"]
        TTS["四档中/英 TTS（GPT-SoVITS v2ProPlus / CosyVoice3 / IndexTTS 2.5）"]
        Mixer["60Hz 动画混合器 (ios / vbridger)"]
        Web["Web 调试台 + 字幕 WS"]
    end

    subgraph Outputs["输出层 (Outputs)"]
        VTS["VTube Studio (127.0.0.1:8001)"]
        AudioOut["VB-Cable / 音频输出"]
        OBS["OBS 浏览器源 (透明字幕)"]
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

### 5 分钟快速开始（开发环境）

#### 环境要求

- Python **3.11+**（已在 3.11 / 3.12 验证）
- [`uv`](https://docs.astral.sh/uv/)（推荐）或标准 `pip`
- 可选：[VTube Studio](https://denchisoft.com/)（开启 Public API `127.0.0.1:8001`）、[VB-Cable](https://vb-audio.com/Cable/) 虚拟声卡、OBS Studio

#### 1. 安装依赖

```bash
git clone https://github.com/zhq445078388/openvts-live.git
cd openvts-live
uv venv
uv pip install -e ".[desktop,audio,danmaku,dev]"
```

可选依赖组（见 [pyproject.toml](pyproject.toml)）：

| Extra | 包含依赖 | 用途 |
| --- | --- | --- |
| `desktop` | `PySide6`, `PySide6-Fluent-Widgets`, `qasync` | 原生 Fluent 桌面端 UI |
| `audio` | `numpy`, `sounddevice`, `sherpa-onnx`, `soundfile` | TTS、VAD/STT、声线混合与音频播放 |
| `danmaku` | `aiohttp` | 弹幕相关可选异步 HTTP 支持 |
| `dev` | `pytest`, `pytest-asyncio`, `ruff` | 单元测试与代码检查 |

运行后续命令前，请先激活虚拟环境。Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 的 Bash 使用 `source .venv/bin/activate`。

#### 2. 初始化本地目录与环境自检

```bash
# 创建 ./data 子目录与默认 config.yaml
openvts-live init

# 也可指定默认模型供应商与 VTS 追踪模式
openvts-live init --data-dir ./data --provider deepseek --vts-profile ios

# 检查 Python、依赖包、音频设备、模型就绪状态与 VTS 端口
openvts-live doctor

# 无 VTube Studio 环境（如 CI 或无头服务器）下跳过端口探测
openvts-live doctor --skip-vts

# 一键下载并启用内置语音包（说话声音 + 听音识别，支持 --only tts|stt 与 --mirror auto|cn|global）
openvts-live download-models
```

#### 3. 启动运行

```bash
# 启动原生 Fluent 桌面端（直接运行 `openvts-live` 等价）
openvts-live ui

# 本地预览模式（不连接 VTube Studio）
openvts-live ui --no-vts

# 启动本地 Web 调试台（http://127.0.0.1:8766/）
# 同时提供 OBS 透明字幕路由（http://127.0.0.1:8766/obs-subtitle）
openvts-live web

# 无 VTube Studio 时使用内置 Mock 服务体验 Web 调试台
openvts-live web --mock-vts

# 以 stdio 模式运行 MCP 服务（默认，日志仅输出至 stderr）
openvts-live mcp

# 以 Streamable HTTP 模式运行 MCP 服务（端点：http://127.0.0.1:8767/mcp）
# 注意：MCP 与字幕 WS 默认端口均为 8765，启用 HTTP 模式时请指定不同 --port 或加上 --no-subtitles
openvts-live mcp --transport http --port 8767
```

原生启动器同样提供面向排障/自动化的参数：

```powershell
# 只读检查运行环境与 data/config.yaml 是否存在（输出 JSON，不会修改 data/）
& .\NakaLive.exe --check

# 打开环境管理界面（更新 / 依赖修复 / 语音模型 / 镜像设置）
& .\NakaLive.exe --manage

# 强制重新检查/维护运行依赖（使用国内镜像自动回退）
& .\NakaLive.exe --maintain

# 附着控制台启动（使用 [y/N] 重复实例确认）
& .\NakaLive.exe --console --no-vts

# 自动化场景：已有实例时直接退出 / 自动替换旧实例
& .\NakaLive.exe --abort-if-running
& .\NakaLive.exe --replace-existing
```

#### 4. 导出独立 OBS 字幕 HTML（可选）

如果不通过 `http://127.0.0.1:8766/obs-subtitle` 接入，也可以导出单文件 HTML 供 OBS 浏览器源直接加载：

```bash
openvts-live subtitle-html --output subtitle.html --host 127.0.0.1 --port 8765
```

完整的直播推流配置（VTube Studio 透明采集、Spout2、VB-Cable 音频路由、EchoGate 防回声调优及故障排查）请阅读：[OBS + VB-Cable + VTube Studio 实战指南](docs/obs-vbcable-guide.md)。

### MCP 工具与资源列表

运行 `openvts-live mcp` 后对外暴露以下契约：

- **资源（Resource）**：`vts://state` — 当前 VTube Studio 连接状态与模型表情快照
- **VTS 工具**：`vts_get_state`、`vts_set_emotion`、`vts_perform_action`（12 种动作，含 `tongue_out`、`pout`、`cheek_puff`、`silly_face`、`wink`）、`vts_set_parameters`、`vts_list_parameters`、`vts_trigger_hotkey`、`vts_move_model`
- **TTS 工具**：`tts_speak`、`tts_stop`、`tts_get_status`
- **记忆工具**：`memory_get_pending_short_term`、`memory_commit_long_term`（支持可选 `vault_id` 与幂等重试）、`memory_search`、`memory_search_short_term`、`memory_get_viewer_context`
- **配置与资产工具**：`config_get_llm`、`config_update_llm`、`config_test_llm`；`preset_*`（5）；`persona_list`、`persona_create`、`persona_get_draft`、`persona_update_fields`；`voice_*`（6，含中英文音色目录）；`vault_*`（4）与 `lore_add_document`
- **外部 Agent Skill**：完整工作流与格式说明见 `skills/openvts-live/SKILL.md`、`references/workflows.md` 与 `references/formats.md`；也可通过 `openvts-live mcp --data-dir "<data_dir>"` 接入。
- **契约与调用指南**：服务 `instructions` 覆盖全部工具组、`ios`/`vbridger` 双配置规则、典型调用流程与返回/错误语义；每个参数都带有 schema 说明，统一来源于 `src/openvts_live/mcp_server/tool_docs.py`。

### 目录结构

```text
src/openvts_live/
├── cli.py              # 命令行入口（ui、init、web、mcp、subtitle-html、doctor、download-models）
├── logging_setup.py    # 仅输出 stderr 的结构化日志（保障 MCP stdio 协议纯净）
├── danmaku/            # B站（Open Live/Web）、抖音（Relay WS/被动 CDP）与优先级调度器
├── llm/                # 多协议大模型直连客户端、LiveAgent 与端点嗅探
├── mcp_server/         # MCP 服务端（38 工具）、后端协议与管理器
├── memory/             # SQLite 短期缓冲、长期记忆库、流式 Lore RAG 与异步巩固
├── models/             # Pydantic 配置、资产、事件与 VTS 数据模型
├── runtime/            # LiveSessionOrchestrator 运行时编排
├── storage/            # 中英文音色目录、本地资产仓库、打包路径解析与 STT/VAD 下载器（model_downloader.py）
├── stt/                # 麦克风采集、Silero/Energy VAD、SenseVoice ASR、EchoGate
├── tts/                # 四档语音引擎、能力门禁、纯 NumPy 后处理、单遍变速变调、口型同步与字幕广播
├── ui/                 # PySide6-Fluent 桌面应用与可复用组件
├── vts/                # VTS WebSocket 客户端、60Hz 动画混合器、ios/vbridger 配置与 Mock 服务
└── web/                # 本地 Web 调试台与 OBS 透明字幕路由
skills/openvts-live/    # 开源外部 Agent Skill（SKILL.md + references/）
```

### 构建 Windows 发布包（维护者）

环境要求：Windows 10/11、Python 3.11+、系统自带的 .NET Framework 4.x `csc.exe`，以及本地 **NSIS 3.13**（`C:\Program Files (x86)\NSIS\makensis.exe`）。`makensis.exe` 会通过 `--makensis`、`PATH`、`NSIS_HOME` / `OPENVTS_MAKENSIS_PATH`、标准安装目录和 HKLM 的 NSIS 注册表项自动发现。

```powershell
# 一键构建 Lite 在线安装包发布产物（不含 runtime/python 的 4 项目录 + NSIS Lite 安装包 + manifest + 校验和）
python scripts\build_windows_release.py
```

独立克隆仓库默认输出到 `<repo>/dist/`；当仓库位于工作区包装布局（`openvts-live/` + 同级 `workspace/`）时，默认输出到 `<workspace-root>/release/`。正常发行**仅构建 Lite 在线小包**（不含 `runtime/python`、第三方运行库和模型；`--mode full` 与 `--mode all` 已停用）。产物包括：

- `NakaLive-Lite/` — 严格 4 个根项目：`NakaLive.exe`、空 `data/`、`skills/`、`runtime/`（含 `openvts_live-*.whl`，无 `runtime/python/`）
- `NakaLive-Lite-Setup-<version>.exe` — 轻量在线 NSIS v3.13 中文 MUI2 安装包（v0.7.13 约 1.42 MiB，首次启动按所选安装目录准备运行时与依赖，缓存不写回系统盘）
- `release_manifest.json` 与 `SHA256SUMS.txt`（正常构建仅登记 Lite 安装包；历史 Full/便携版资产识别逻辑仍保留以兼容已发布旧版）

常用参数：`--output-dir`、`--build-dir`、`--python-source`（可选，仅用于覆盖构建纯 Python wheel 的解释器；默认使用当前 `sys.executable`，不依赖私有 Python 源）、`--makensis <path>`、`--skip-installer`、`--skip-smoke`。构建末尾会自动执行 Lite 无头冒烟自检：`lite_layout`、`runtime_python_absent`、`bundled_wheel`、`probe_ready_missing`、`check_missing_runtime`。

> **工作区包装说明**：在工作区包装布局中开发时，本地运行环境与数据放在同级 `workspace/` 下（`workspace/python_embeded`、`workspace/data`、`workspace/.venv`、`workspace/.cache`），而 `openvts-live/` 保持为干净的纯开源 Git 仓库。

### 更多文档与参与贡献

- [OBS + VB-Cable + VTube Studio 推流指南](docs/obs-vbcable-guide.md)
- [语音引擎架构](docs/voice-gpt-architecture.md)
- [贡献指南（Contributing）](CONTRIBUTING.md)
- [安全与合规声明（Security & Ethics）](SECURITY.md)
- [技术选型与架构方案](docs/technical-proposal.md)

## 开源协议

NakaLive（原 OpenVTS-Live）基于 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 协议开源，完整条款见 [LICENSE](LICENSE)。
