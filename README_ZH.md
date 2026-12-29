# OpenVTS-Live

[English](README.md) | **简体中文**

**本地优先（Local-First）的开源 AI 虚拟主播运行时**，基于 **GNU AGPL-3.0-or-later** 协议发布（见 [LICENSE](LICENSE)）。语音合成默认在纯 CPU 上运行（`low` 档），并可选启用四档架构中的 GPU 加速档位（`medium` / `high` / `xhigh`，支持 **NVIDIA CUDA** 与 **AMD ROCm**，按硬件门槛自动管控）；语音识别、口型同步与动作混合都在本机 CPU 上运行。

OpenVTS-Live 将多协议大模型直连 API、原创多轨道混音合成、本地 SQLite 三层记忆、本地语音识别、多平台弹幕调度、VTube Studio 动作控制与 MCP（Model Context Protocol）工具集整合为桌面端与无头（Headless）运行时。

## 核心特性

- **本地优先内核**：基于 ONNX（`sherpa-onnx`）、SQLite 与 Python 异步架构，语音合成（TTS）、静音检测（VAD）、语音识别（STT）、口型同步、记忆检索与 60Hz Live2D 参数混合都在 CPU 上运行。
- **边想边说与更自然的直播表现**：大模型回复边生成边播报，第一句完成即开始说话；主播说完后可以先应一声再回答，并能根据说话语气（如笑声）调整回应；被打断后会记住已经说过的内容；大模型出错时会说一句救场话。待机时的呼吸、眼神和眨眼更接近真人，说话时头部会随节奏轻轻点动。
- **直播页控制与开播前检查**：直播页支持「停止这句」「暂停 AI 回应」「直接念出」，返回前会先确认；「开播前检查」逐项检查大模型、声音、听音识别、VTube Studio、麦克风与虚拟声卡，并可直接打开对应设置；保存大模型设置前会先测试连接。人设编辑器新增「说话风格」，可填写口头禅、示例对话、不同场合的回应等。
- **原创多轨道捏声与四档语音架构**：低/中档采用 **OpenVoice V2 + MeloTTS**（统一 Python 3.11.9 进程内运行，内置 7 个中/英/日预设音色），支持多轨道权重混合、参考音频后台保守降噪（真实进度、缓存复用、失败重试或原文件回退）、纯 NumPy 5 阶段音频后处理及共振峰保留变调。现已实现四档：`low`（默认纯 CPU）、`medium`（OpenVoice V2 GPU 加速，支持 **NVIDIA CUDA** 与 **AMD ROCm**，含运行时安全切换、CPU/GPU 缓存隔离、多卡指定与自动回退 CPU）、`high`（CosyVoice2-0.5B + OpenVoice V2 桥接）与 `xhigh`（Qwen3-TTS 1.7B 独立 sidecar 进程隔离，支持固定声线特征固化与跨重启复用；不涉及 LoRA 训练）。专注创造原创虚拟声线。
 - **可试听的含糊语音效果与动作/表情时长语义**：内置「正常 / 吐舌含糊 / 鼓腮闷声」三种语音效果（吐舌柔和齿音并带轻微漏风含糊、元音保持明亮；鼓腮低通闷声并增强低中频共鸣），说话时会随吐舌/做鬼脸/鼓腮自动匹配，也可在声线编辑与运行页试听；`vts_perform_action` 不传时长时使用各动作的推荐单次时长，传 `duration=0` 持续保持，传正数则播放对应秒数后回正。`vts_set_emotion` 默认使用符合人类常见节奏的自动回正时长（如惊讶 `2.0s`、微笑 `5.0s`；惊讶触发瞬间保留 `0.75s` 张嘴保持后平滑让位给说话口型），并可在人设编辑器中逐项调节。
- **VTube Studio 双追踪配置与 12 种动作**：默认使用标准 **`ios`** 追踪模式，可无损切换至 **`vbridger`** ARKit 自定义参数模式（完整覆盖 `CheekPuff`、`TongueOut` 等参数），不修改任何原有 `.vtube.json` 或模型配置。内置 12 种程序化动作——身体/头部动作以及 `tongue_out`（吐舌头）、`pout`（嘟嘴）、`cheek_puff`（鼓腮）、`silly_face`（做鬼脸）、`wink`（眨眼）等表情动作——在 `vbridger` 模式下驱动真实 ARKit/VB 参数，在 `ios` 模式下自动过滤 VB 专属参数并保留自然的 Live2D 标准反馈。已通过 VTube Studio `1.35.10` 实机验证。
- **独立「模型适配」与表情白名单**：按 VTS 模型名单独保存追踪模式、待机睁眼度/嘴部幅度、表情默认时长及 `.exp3.json` / 热键表情列表，创建预设和人设不需要 VTS 在线。可以一键读取当前模型的表情，31 项常见表情会自动匹配（保留手动修改，避开否定词误伤），填写描述后才可启用；只有名单里启用的表情会被触发，并区分「持续开关 / 持续切换 / 单次播放」实时告知大模型当前状态；直播中途切换模型时会自动切换对应设置并弹窗提示。
- **多协议大模型 API 直连**：无需任何第三方客户端中转，直接支持 `openai_chat`、`openai_responses`、`anthropic_messages` 与 `gemini_native` 协议，内置 DeepSeek、阿里云百炼（Qwen）、OpenAI 等主流预设。
- **三层本地 SQLite 记忆 + 流式 Lore RAG**：使用单文件 SQLite（WAL 模式）本地存储，涵盖短期会话缓冲（支持本地关键词/上下文快速检索，不消耗 Token）、按 7 个维度（事实、偏好、事件、关系、话题、直播间梗、承诺待办）异步整理并幂等写入的长期记忆库，以及支持流式分块的知识库检索（`FTS5` + CJK 回退 + 可选 `sqlite-vec`）。
- **麦克风输入与防自听回声**：`Silero VAD`（支持 `Energy VAD` 回退）+ `SenseVoice` STT，内置 `EchoGate` 抑制播报回声（TTS 结束后默认 `350 ms` 尾音冷却，可选打断模式与 `600 ms` 保持窗口）。
- **B站 & 抖音弹幕接入与防刷屏调度**：支持 **B站**（官方开放平台 Open Live 与 Web WS）与 **抖音**（本地 Relay WS 与被动式 CDP 监听），通过优先级调度器（`P0_MIC` > `P1_PAID` > `P2_DANMAKU` > `P3_IDLE`）完成去重、单用户冷却、屏蔽词过滤与批量聚合。
- **MCP 服务（`stdio` 与 Streamable HTTP）**：内置 **38 个工具**与 `vts://state` 资源，覆盖 VTS 表演、TTS 播报、短/长期记忆检索与观众上下文、LLM 接口配置（脱敏读取/更新/连通性测试）、预设与人设、7 音色 MeloTTS 目录与自定义混音、长期记忆库/Lore 文档，以及指定 `vault_id` 的幂等记忆提交。服务 `instructions` 与全部工具/参数契约统一来自 `tool_docs.py`，由 MCP 服务端与进程内 `LiveAgent` 共用；敏感字段会脱敏，`vault_create` 拒绝同名覆盖。
- **开源 Agent Skill（`skills/openvts-live/SKILL.md`）**：提供可直接交给 Claude Code / Codex / Cursor / Cindy / OpenClaw 等外部 AI 助手的操作手册，涵盖「看录播/资料建预设」、接口配置、声线混音、短期记忆清洗与便携文件格式；内置 `AgentGuideCard` 卡片可一键复制 Skill 路径、MCP 接入命令与 4 个现成提示词；人设编辑默认手动填写。
- **Fluent 桌面端与本地 Web 调试台**：提供 `PySide6-Fluent-Widgets` 原生桌面界面（`openvts-live ui`）、离线可用的本地 Web 调试台（`openvts-live web`）以及 OBS 透明背景字幕页面。

## 怎么打开软件（普通用户看这里）

> **不需要输入任何命令行，也不需要安装系统 Python：运行 `OpenVTS-Live-Setup-0.7.7.exe` 或轻量在线安装版 `OpenVTS-Live-Lite-Setup-0.7.7.exe`（安装向导），或解压便携版压缩包后双击 `OpenVTS-Live.exe` 即可。**

**创建声音**里的「试听档位」只影响本窗口，换档时保留素材和比例。超高档开播检查会核对内置声音和声音克隆两套模型，合计约 9.07 GB。试听时只需下载所选声音需要的模型。主程序环境会独立于语音档位检查并在全新安装、升级维护或仅使用超高档时尽力补齐 PyAV 解码组件（离线不影响 WAV 和基础功能）；如仍无法读取 M4A，可在素材轨道点击「修复解码组件」（只补齐主程序解码器，不下载语音模型，成功后自动重试），或先将素材转为 WAV。自定义模型请使用完整的本地目录或已缓存的模型。

文件轨道默认开启「降噪（推荐）」：导入在后台解码为 24 kHz 单声道 WAV（含双声道防相位抵消转单声道与抗混叠重采样），并做自适应 NumPy 谱减降噪 v2（高信噪比或连续干净语音自动旁路/减缓，不调用外部模型，效果随素材与噪声类型而异）；轨道卡片显示真实阶段、百分比与已用时间，可取消。降噪缓存保存在 `data\cache\reference_denoise\<源文件SHA-256>_v2.wav`，有效时自动复用（旧版 `_v1.wav` 自动失效重建）；处理失败时提供「重试 / 使用原文件」，重试会重新处理，改用原文件或取消勾选降噪则直接使用原始文件，加载时缓存缺失或损坏也会回退原文件。缺少解码组件与文件无法读取会分别提示，并保留「重试」「使用原文件」；缺解码器时额外提供「修复解码组件」，技术详情可折叠，取消、移除或切换素材后旧结果不会写回。

对于文件参考声线（全四档通用），保存后会在 `data\voices\<voice_id>\` 下生成**可独立迁移的自包含声线预设目录**，内含 `manifest.json`（仅相对引用并完整保存全部可编辑参数，如各轨顺序/权重/降噪/参考文字等，不依赖外部绝对路径或缓存）、`originals\`（每轨原始参考录音字节，含伪 WAV 容器）、`effective\`（每轨独立有效 24 kHz 单声道参考 WAV，不把多轨压成一条波形）与 `features\`（超高档确认的 Qwen `.ovts_voice.npz` 固定特征，`allow_pickle=False`、SHA-256 与本地模型指纹校验；不涉及 LoRA 训练）。低档/未装 Qwen 时仍完整保存原件、参数与有效参考音频，不强制下载模型，待 Qwen 可用时按需补齐特征。未改配置、仅改显示名或切换档位（`low`/`medium`/`high`/`xhigh`）时直接复用，不重复降噪或重算；调整配比复用原件与未变 WAV；开关降噪会从 `originals\` 原始字节重新生成，不会递归处理已降噪 WAV。旧包仅含已处理音频而无原件时会明确标记，不伪装成原件。完整导出 `.voicepack`、`.voice.json` 或 `.preset.yaml` 默认一并携带原件、可编辑参数、每轨有效 WAV 与确认特征（不泄露绝对路径、无关录音或密钥），并提示包含可复用原音、保留仅配置导出选项兼容；导入会先校验全部哈希与安全路径，再在空数据目录完整重建本地引用。*（真机验收范围说明：当前仅在 AMD ROCm `gfx1201` 环境下使用合成中文夹具验证超高档 `Qwen3-TTS-12Hz-1.7B-Base`，未覆盖全部硬件/GPU、其他档位真实模型、CustomVoice、真实麦克风与声卡链路，也不宣称每句听感完全一致。）*

1. **安装或解压**：运行 `OpenVTS-Live-Setup-<version>.exe`（按当前用户安装到 `%LOCALAPPDATA%\Programs\OpenVTS-Live`，无需管理员权限），或解压 `OpenVTS-Live-<version>-win64-portable.zip`。发布目录严格只包含 4 个根项目：`OpenVTS-Live.exe`、`data\`、`skills\`、`runtime\`。
2. **启动软件**：双击 `OpenVTS-Live.exe`。发布包自带完整的便携版 Python 3.11.9 运行环境（位于 `runtime\python\`），不依赖系统 Python、不需要 `venv`，也无需手动准备依赖或模型；如果官方下载源较慢或无法访问（下载模型/检查更新时），会自动探测并切换到国内镜像（可用环境变量 `OPENVTS_MIRROR_MODE=cn|auto|global` 控制，默认 `auto`）。
3. **重复双击启动**：如果 OpenVTS-Live 已经在运行，会先弹窗确认是否关闭旧程序并重新启动（默认按钮为「否」），避免误关正在直播的实例；选择「否」会保留旧实例并退出。
4. **后续每次双击**：不会弹出黑色命令行窗口，直接打开桌面界面。
5. **启动或维护失败时**：程序会先把本次失败阶段、镜像选择/实际下载源、退出码以及关键 stdout/stderr 写入安装目录 `data\logs`（自动隐藏 API Key、Token、代理凭据和 URL 查询串，并按大小限量轮转），再弹出一次中文确认框并显示本次日志的完整路径。只有点击「确定」才会用系统记事本打开本次日志；点击「取消」或关闭窗口不会打开。静默、命令行和无界面模式不弹框；日志不可写或记事本无法启动时，提示会给出实际路径与手动打开方法。
6. 软件打开后，先在左侧/向导里填写你的大模型 API Key，就可以开始创建虚拟主播预设；人设编辑默认手动填写，右侧卡片可把说明交给常用 AI 助手代办；如果还没开 VTube Studio，也可以先体验本地界面预览。
7. **说话声音与听音识别（语音包）**：听音识别（`SenseVoice` + `Silero VAD`）可通过界面「一键下载语音包」或 `openvts-live download-models` 自动下载并启用；低档语音引擎（`OpenVoice V2 + MeloTTS`，统一 Python 3.11.9）可在「设置 → 声音」或启动器中按需安装（首次会提示 OpenVoice V2 预训练权重非商用许可确认）。

> **关于 Python 版本**：当前便携包使用 **Python 3.11.9**。`mcp 2.4.0`、`numpy 2.4.6`、`websockets 17.4` 均要求 Python >= 3.11，且项目代码使用了 `enum.StrEnum`（Python 3.11+），因此不能直接降级到 Python 3.10；如需 3.10 支持，需要单独评估回移方案。
>
> **升级与卸载**：重复运行 NSIS 安装包会按逐文件清单合并更新 `OpenVTS-Live.exe`、`runtime\` 与 `skills\`。官方程序文件先暂存校验 SHA-256 再原子替换，临时回滚副本成功后即清理，正常多次升级不会积累旧版副本（旧包无清单但能确认的旧安装标准入口也按正常升级处理）。只有具备可靠证据的用户修改/自定义文件以及无关目录/文件同名冲突才会持久备份到 `data\runtime\upgrade-backups\` 并通过 `RESTORE.txt` 明示恢复位置；未知文件保留原位，个人 `data\` 完整保留，旧程序目录不会被递归清空。卸载时默认保留 `data\`，按清单仅移除未修改的官方程序文件；如需静默卸载并同时删除个人数据，可执行 `uninst.exe /S /DELETEUSERDATA`。

### 发布文件夹里都是什么？

安装后或便携版 `OpenVTS-Live` 目录严格只包含 4 个根项目：

| 文件 / 文件夹 | 说明 |
| --- | --- |
| `OpenVTS-Live.exe` | **日常入口**：原生启动器与环境管理器（也支持 `--manage`、`--check`、`--maintain`、`--model-status`） |
| `runtime\` | 完整便携版 Python 3.11.9 运行时、运行依赖（`openvts_live` wheel）、启动脚本、清单、图标与许可证 |
| `skills\` | 开源外部 Agent Skill（`skills\openvts-live\SKILL.md` 及其参考资料） |
| `data\` | **你的个人数据**：配置、API Key、角色预设、音色、记忆库、日志（不会上传，升级时保留） |

开源代码仓库本身还包含 `src/`、`tests/`、`scripts/`、`packaging/`、`skills/`、`docs/` 等源码、测试、打包脚本与开发者文档，普通用户无需打开或修改。

## 配置与隐私

所有运行配置、API Key、VTS 认证令牌、SQLite 记忆库与本地模型均保存在 `data/` 目录下（已在 [.gitignore](.gitignore) 中默认忽略，不会提交到 Git）。所有本地服务默认仅绑定 `127.0.0.1`。启动异常与自动维护结果会写入 `data\logs\launch.log`，每次启动器失败另存独立的 `data\logs\launcher-failure-*.log`（只保留最近 8 份；`launch.log`/`launcher.log` 按 1 MiB 自动轮转保留 2 份备份），敏感信息自动脱敏。使用前请阅读 [SECURITY.md](SECURITY.md)。

安装到其他磁盘时，临时文件、pip/uv 下载缓存、托管 Python、Torch/HuggingFace/ModelScope 缓存、四档语音模型与识别模型也会统一放在当前安装目录的 `data/` 下，不会修改系统环境变量或把下载写回系统盘。启动时会安全迁移可识别的旧版模型与缓存，并在确认旧副本已验证冗余且本程序独占后按清单回收；设置 → 存储管理会展示各项占用、实际释放字节、保留原因和安全清理，并单独展示共享 pip/uv/HuggingFace 缓存位置与占用（只读展示，可打开目录，不自动删除或无差别清空）。共享缓存、外部自定义路径、试听录音与未知文件不会被整删。详见 [docs/storage-management.md](docs/storage-management.md)。

Windows 卸载确认界面另提供默认不勾选的“同时删除已下载的模型和缓存”选项（勾选后重装需重新下载，且与删除全部个人数据选项独立）；勾选时只逐文件清理本安装可识别的已下载模型与应用缓存，保留用户录音、人设、配置、自建文件、外部/共享缓存和链接。同目录升级或换盘目标已有内容时，安装器按新构建逐文件清单合并，官方文件（含根入口 exe）暂存校验后原地替换并清理临时回滚副本，仅对可证明的用户修改/自定义冲突及目录/文件同名冲突持久备份（恢复位置会明示），不再递归清空 `skills` 或 `runtime`；卸载也只按清单删除未修改的官方程序文件，保留用户新增/修改文件。

## 开发者与命令行进阶

> 下面内容面向开发者、自动化脚本与无头服务器部署。普通用户只需要运行 `OpenVTS-Live.exe`，无需阅读本节。

### 系统架构

```mermaid
flowchart LR
    subgraph Inputs["输入层 (Inputs)"]
        Mic["麦克风 (Silero VAD + SenseVoice STT)"]
        Bili["B站弹幕 (Open Live / Web WS)"]
        Dy["抖音弹幕 (Relay WS / 被动 CDP)"]
        MCPClient["外部 MCP 客户端 (stdio / HTTP)"]
    end

    subgraph Core["OpenVTS-Live 内核"]
        Echo["EchoGate (防自听回声)"]
        Sched["优先级调度器 (P0-P3)"]
        Agent["Live Agent (多协议 LLM 直连)"]
        Mem["三层 SQLite 记忆 + Lore RAG"]
        TTS["四档 TTS（OpenVoice V2 / CosyVoice2 / Qwen3-TTS）"]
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
& .\OpenVTS-Live.exe --check

# 打开环境管理界面（更新 / 依赖修复 / 语音模型 / 镜像设置）
& .\OpenVTS-Live.exe --manage

# 强制重新检查/维护运行依赖（使用国内镜像自动回退）
& .\OpenVTS-Live.exe --maintain

# 附着控制台启动（使用 [y/N] 重复实例确认）
& .\OpenVTS-Live.exe --console --no-vts

# 自动化场景：已有实例时直接退出 / 自动替换旧实例
& .\OpenVTS-Live.exe --abort-if-running
& .\OpenVTS-Live.exe --replace-existing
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
- **配置与资产工具**：`config_get_llm`、`config_update_llm`、`config_test_llm`；`preset_*`（5）；`persona_list`、`persona_create`、`persona_get_draft`、`persona_update_fields`；`voice_*`（6，含 7 音色 MeloTTS 目录）；`vault_*`（4）与 `lore_add_document`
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
├── storage/            # MeloTTS 7 音色目录、本地资产仓库、打包路径解析与 STT/VAD 下载器（model_downloader.py）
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
# 一键构建发布产物（4 项便携目录 + zip + NSIS 安装包 + manifest + 校验和）
python scripts\build_windows_release.py
```

独立克隆仓库默认输出到 `<repo>/dist/`；当仓库位于工作区包装布局（`openvts-live/` + 同级 `workspace/`）时，默认输出到 `<workspace-root>/release/`。产物包括：

- `OpenVTS-Live/` — 严格 4 个根项目：`OpenVTS-Live.exe`、空 `data/`、`skills/`、`runtime/`
- `OpenVTS-Live-0.7.7-win64-portable.zip`
- `OpenVTS-Live-Setup-0.7.7.exe` — NSIS v3.13 中文 MUI2 向导（`Unicode True`、按当前用户安装到 `%LOCALAPPDATA%\Programs\OpenVTS-Live`、`HKCU` 注册表、`CRCCheck on`、solid LZMA、内置更新日志页、运行数据与缓存统一放入所选安装目录、升级支持原地或换盘并按逐文件清单校验合并（仅对可靠用户修改/自定义冲突与目录/文件同名冲突备份，保留 `data/` 与用户新增/修改文件）、卸载可选清理已下载模型和缓存并只按清单删除未修改官方程序文件，默认保留 `data/`，支持 `/S` + `/DELETEUSERDATA`）
- `OpenVTS-Live-Lite-Setup-0.7.7.exe` — 轻量在线安装版（安装包约 1 MB，首次启动按所选安装目录准备运行时与依赖，缓存不写回系统盘）
- `release_manifest.json` 与 `SHA256SUMS.txt`

常用参数：`--output-dir`、`--build-dir`、`--python-source`、`--makensis <path>`、`--skip-installer`、`--skip-zip`、`--skip-smoke`、`--skip-gui-smoke`、`--no-trim`。构建末尾会自动执行八项冒烟自检：`root_4_items`、`probe_ready`、`check`、`model_status`、`gui_smoke`、`layout_manage`、`layout_prompt`、`data_clean`。

> **工作区包装说明**：在工作区包装布局中开发时，本地运行环境与数据放在同级 `workspace/` 下（`workspace/python_embeded`、`workspace/data`、`workspace/.venv`、`workspace/.cache`），而 `openvts-live/` 保持为干净的纯开源 Git 仓库。

### 更多文档与参与贡献

- [OBS + VB-Cable + VTube Studio 推流指南](docs/obs-vbcable-guide.md)
- [贡献指南（Contributing）](CONTRIBUTING.md)
- [安全与合规声明（Security & Ethics）](SECURITY.md)
- [技术选型与架构方案](docs/technical-proposal.md)

## 开源协议

OpenVTS-Live 基于 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 协议开源，完整条款见 [LICENSE](LICENSE)。
