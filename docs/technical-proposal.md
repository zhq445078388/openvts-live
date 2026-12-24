# AI 虚拟主播表演内核（VTS + MCP + TTS/STT + 弹幕）技术选型与研发方案

> 本文档为项目立项阶段的技术调研结论、架构选型与分阶段研发方案，面向 **GitHub 开源发布** 设计。
> **核心边界**：本系统 **不负责推流与 OBS 画面合成**，专注于作为「AI 虚拟主播表演内核（Headless AI Avatar Performance Core）」——接收弹幕与麦克风语音输入，驱动大模型思考，通过标准 **MCP（Model Context Protocol）** 控制 VTube Studio 表演（表情、动作、底层参数、口型同步）并调用 TTS 输出语音与字幕流。OBS 只需采集 VTube Studio 窗口 + 虚拟声卡 + 可选本地字幕浏览器源即可开播。

---

## 1. 竞品调研与开源差异化定位

在确定架构前，先对比当前 GitHub 主流相关开源项目：

| 项目 | 核心架构 | 优势 | 局限 / 与本项目的差异 |
| --- | --- | --- | --- |
| **Open-LLM-VTuber** | Python + FastAPI + 内置 Web/Electron Live2D 前端 | 全栈一体、离线语音链路成熟 | 内置 Live2D 渲染器较重，VTube Studio 并非一等公民；未以「独立 VTS+TTS MCP 引擎」为中心设计 |
| **moeru-ai / AIRI** | TypeScript + WebGPU/WASM + VRM/Live2D | 浏览器原生、支持打游戏（Minecraft/Factorio） | 偏向 Web/TS 生态与游戏 Agent，国内本地中文 TTS/STT 与 B站/抖音生态集成成本较高 |
| **hkopenai / vtube-studio-plugin-mcp-server** | Node.js 薄封装 VTS WebSocket API | 能让 Claude 读写 VTS 参数 | **无持续动画循环**（VTS 参数 1 秒超时自动归零），无左右晃/上下抖动/点头等程序化行为原语，无口型同步、TTS、弹幕与 STT |

### 本项目的开源核心卖点（差异化定位）

1. **MCP-First 双形态架构（最大亮点）**：
   - **形态 A — 独立 MCP Server（`vts-avatar-mcp`）**：任何外部支持 MCP 的客户端（Claude Desktop、Cursor、OpenClaw、LangGraph、自研 Agent）接上即可「控制 VTS 皮套表演 + 调用 TTS 开口说话」，天然具备高复用性与 GitHub 传播力。
   - **形态 B — 一体化 AI 直播编排器（Orchestrator）**：内置轻量 MCP Host + 大模型接入 + B站/抖音弹幕监听 + 麦克风 STT + 弹幕优先级防刷屏调度，开箱即用。
2. **VTS 原生 60Hz 程序化动画混合器（Procedural Motion Mixer）**：
   - 彻底解决大模型低频调用与 VTS 1 秒参数超时之间的矛盾，提供自然眨眼、呼吸、平滑情绪切换、左右晃/上下抖动/点头/歪头等高阶行为原语，以及音频包络实时驱动的精准口型同步（Lip-Sync）。
3. **轻量、无依赖地狱（Zero-Bloat Python Core）**：
   - 核心安装不绑架 4GB+ PyTorch/CUDA；默认自带纯 ONNX 离线 STT（`sherpa-onnx` + SenseVoice）与零显存 TTS（`edge-tts` / HTTP 适配器），重型本地 TTS（CosyVoice 2 / GPT-SoVITS / IndexTTS）通过标准 HTTP/WebSocket 插件解耦接入，新手 3 分钟可跑通完整 Demo。

---

## 2. 系统总体架构

```mermaid
flowchart TB
    subgraph Inputs["输入层 (Ingestors)"]
        BILI["B站弹幕\n(Open Live / Web WS)"]
        DY["抖音弹幕\n(可选插件 / 浏览器CDP桥接)"]
        MIC["麦克风采集\n(sounddevice 16kHz PCM)"]
        VAD["Silero VAD + STT\n(sherpa-onnx SenseVoice / Whisper)"]
        MIC --> VAD
    end

    subgraph Orchestrator["事件调度与编排核心 (Orchestrator / MCP Host)"]
        BUS["统一事件总线 StreamEvent\n(优先级队列 + 时间窗聚合 + 去重防刷屏)"]
        LLM["大模型引擎\n(OpenAI兼容 / Anthropic / Ollama)\n人设 + 短期记忆 + Tool Calling"]
        MCPC["MCP Client"]
        BUS --> LLM
        LLM <--> MCPC
    end

    EXT["外部 MCP 客户端\n(Claude Desktop / Cursor / 自研Agent)"]

    subgraph MCPServer["表演与发声 MCP Server (FastMCP: Streamable HTTP / stdio)"]
        VTS_TOOLS["VTS MCP Tools\n(情绪 / 动作原语 / 底层参数 / 热键 / 移动)"]
        TTS_TOOLS["TTS MCP Tools\n(tts_speak / tts_stop / tts_status)"]
    end

    subgraph Actuators["执行与输出层 (Actuators)"]
        MIXER["VTS 60Hz 四层动画混合器\nL0待机 -> L1情绪 -> L2动作原语 -> L3口型同步"]
        VTS_WS["VTS WebSocket Client\n(ws://localhost:8001)"]
        TTS_ENG["可插拔 TTS 引擎\n(Edge / CosyVoice2 / GPT-SoVITS / IndexTTS / 云端)"]
        AUDIO["音频播放队列 + RMS口型分析\n-> 虚拟声卡 (VB-Cable) / 扬声器"]
        SUB["本地字幕/文本流输出\n(WebSocket / SSE -> OBS浏览器源)"]
        VTS_TOOLS --> MIXER --> VTS_WS
        TTS_TOOLS --> TTS_ENG --> AUDIO
        TTS_ENG --> SUB
        AUDIO -. "实时音量包络 (20ms)" .-> MIXER
        AUDIO -. "防自听门控 (Soft-Mute)" .-> VAD
    end

    BILI --> BUS
    DY --> BUS
    VAD --> BUS
    MCPC <--> MCPServer
    EXT -. "可选独立接入" .-> MCPServer
    VTS_WS --> VTS["VTube Studio"]
```

---

## 3. 核心模块技术选型

### 3.1 开发语言与基础框架

| 维度 | 推荐选型 | 备选方案 | 选型理由 |
| --- | --- | --- | --- |
| **主语言** | **Python 3.11+** | TypeScript / Rust | STT（`sherpa-onnx`/`faster-whisper`）、TTS（CosyVoice 2/GPT-SoVITS/IndexTTS/Edge-TTS）、B站/抖音弹幕（`blivedm`/`DouyinLiveWebFetcher`）、MCP SDK、音频 DSP 均以 Python 为生态一等公民 |
| **包与环境管理** | **`uv` + `pyproject.toml` 可选 extras** | Poetry / pip | 安装速度快一个数量级，Windows 体验极佳；通过 `[stt-local]` / `[danmaku-bili]` / `[danmaku-douyin]` 拆分依赖 |
| **并发模型** | **`asyncio` + PortAudio 独立音频回调线程** | 多进程 | VTS 60Hz 循环、WebSocket 弹幕、FastMCP HTTP、LLM 异步请求天然契合 `asyncio`；音频采集/播放走底层 C 回调，无阻塞 |
| **配置与数据校验** | **Pydantic v2 + YAML (`pydantic-settings`)** | TOML / dataclass | 强类型 Schema，自动校验配置并直接复用为 MCP Tool 入参模型 |
| **Windows 桌面界面层** | **`PySide6 + PySide6-Fluent-Widgets` + `qasync`（已定案）** | `pywebview` / Electron | 纯原生 Windows 11 Fluent 控件质感（Mica 云母、零浏览器内核开销）、与 `asyncio` 通过 `qasync` 优雅融合、LGPL/GPL 完美兼容 AGPL-3.0；启动后内置轻量 QPainter 2D 模拟头像框供与 VTS 实时对照 |

---

### 3.2 VTube Studio 接入与 60Hz 动画混合器

- **通信协议**：直接使用轻量 `websockets` 自研异步客户端对接 **VTube Studio Public API v1.0**（默认 `ws://localhost:8001`），而不强绑定年久失修的第三方封装库（如 `pyvts` 维护缓慢、对并发请求与断线重连控制不够细）。
  - 认证链路：`AuthenticationTokenRequest`（首次在 VTS 弹窗点击允许，Token 加密/隔离存于本地配置目录，不入库）→ `AuthenticationRequest` → 断线自动指数退避重连。
  - 状态发现：`CurrentModelRequest`、`InputParameterListRequest`、`HotkeysInCurrentModelRequest`、`ExpressionStateRequest`。
- **核心架构——四层 60Hz 程序化动画混合器（Procedural Motion Mixer）**：
  - VTS 的 `InjectParameterDataRequest` 存在 **1 秒超时规则**（不续发即退回追踪/默认状态），因此由混合器以固定 30–60Hz tick 持续输出参数（带 `faceFound: true`），各层按优先级合成：
    - **Layer 0 — 待机生命感层（Idle）**：泊松分布自然眨眼（`EyeOpenLeft/Right`）、缓慢呼吸正弦波（`FacePositionY`/`BodyAngleZ`）、轻微眼球游移（`EyeLeftX/Y`）。
    - **Layer 1 — 情绪基态层（Emotion）**：语义化情绪状态（`neutral` / `smile` / `happy` / `sad` / `angry` / `surprised` / `shy` / `thinking`）。支持**双路映射**：优先触发用户模型配置的 `.exp3.json` 表情（`ExpressionActivationRequest`）或热键（`HotkeyTriggerRequest`），同时内置通用默认参数兜底（如 `smile` 映射 `MouthSmile=0.9` + 眼角微眯 + 眉毛微扬），确保任何 Live2D 模型零配置开箱可用。
    - **Layer 2 — 瞬态动作原语层（Behavior Primitives）**：用二阶弹簧阻尼（Spring-Damper）与缓动函数（Cubic Ease-In-Out）实现高频直播动作：
      - `sway_lr`（左右晃）：平滑正弦驱动 `FaceAngleZ` + `FaceAngleX` + `FacePositionX`
      - `bounce_ud`（上下抖动/兴奋跳动）：阻尼高频振荡驱动 `FacePositionY` + 轻微 `FaceAngleY`
      - `nod`（点头）：`FaceAngleY` 下压回弹，支持 `repeat` 次数
      - `shake_head`（摇头）：`FaceAngleX` 左右衰减摆动
      - `tilt_head`（歪头疑惑）：`FaceAngleZ` 保持倾斜后回正
      - `shiver`（发抖/害怕）：小幅高频微抖 `FacePositionX/Y` + `FaceAngleZ`
      - `surprise_jump`（吓一跳）：瞬时上冲 `FacePositionY` + 瞳孔/眼睑放大 + 可选 `MoveModelRequest` 微缩放
    - **Layer 3 — 实时口型同步层（Audio Lip-Sync）**：TTS 播放时每 20ms 计算 PCM RMS 音量包络（快攻慢放滤波 Attack/Release），实时注入 `MouthOpen` / `VoiceVolume`，覆盖嘴部开合而保留 `MouthSmile` 情绪基底。
    - **直控覆写通道（Raw Override）**：支持通过 `vts_set_parameters` 对任意默认/自定义参数（经 `ParameterCreationRequest` 注册）做带 `duration` 和 `hold` 的平滑插值控制。
  - **双面捕输出模式（`ios` 默认 / `vbridger`）**：
    - `ios`（默认）：输出标准 VTS / iOS 面捕参数，绝不发起 `ParameterCreationRequest`。
    - `vbridger`：保留标准头眼眉与位置参数，并叠加合成 VBridger 兼容口型/下颌/脸颊参数（`JawOpen`、`MouthX`、`MouthFunnel`、`MouthPucker`/`MouthPuckerWiden`、`MouthPressLipOpen`、`MouthShrug` 等）。连接与热切换时先通过 `InputParameterListRequest` 探测既有参数并按需注册缺失项，绝不修改原 `.vtube.json` 或覆盖其他插件的参数；若遇外部插件参数拒绝注入，自动退回可写参数集并限流告警。

---

### 3.3 MCP 协议与工具集设计

- **SDK 选型**：官方 **`mcp` Python SDK（`FastMCP`）**。
- **双传输支持**：
  - **Streamable HTTP（推荐默认）**：符合 2025–2026 MCP 最新规范（替代旧版 HTTP+SSE），挂载在 FastAPI/Uvicorn 上，支持内置编排器 + Web 调试台 + 外部多客户端同时连接，且直接共享 VTS 动画器与 TTS 音频队列状态。
  - **`stdio` 模式（兼容外部桌面客户端）**：供 Claude Desktop / Cursor 直接子进程拉起；强制所有日志走 `stderr`，严禁任何 `print()` 污染 `stdout`。

#### MCP Tools & Resources 精简契约（LLM 友好设计）

工具数控制在 ~10 个高内聚语义工具（过多工具会显著降低大模型工具选择准确率）：

| 类型 | 名称 | 核心参数 | 作用 |
| --- | --- | --- | --- |
| Resource | `vts://state` | — | 返回 VTS 连接状态、当前模型、当前情绪、可用热键/表情清单与关键参数快照 |
| Tool | `vts_set_emotion` | `emotion`, `intensity=0.8`, `duration=None` | 切换持续情绪（`smile`/`happy`/`sad`/`angry`/`surprised`/`shy`/`thinking`/`neutral`）；`duration=None` 按当前人设默认自动回正时长（如 `surprised=2.0s`、`smile=5.0s`；惊讶触发时另保留 `surprised_mouth_hold_sec=0.75s` 张嘴保持再让位给说话口型），`0` 持续保持，`>0` 按指定秒数自动回正 |
| Tool | `vts_perform_action` | `action`, `intensity=0.7`, `duration=1.5`, `repeat=1` | 执行行为原语（`sway_lr` 左右晃、`bounce_ud` 上下抖动、`nod` 点头、`shake_head` 摇头、`tilt_head` 歪头、`shiver`、`surprise_jump`） |
| Tool | `vts_set_parameters` | `params: dict[str, float]`, `duration=0.4`, `hold=3.0`, `ease="ease_in_out"` | 精确控制任意 VTS 默认或自定义参数（支持平滑过渡与保持时长） |
| Tool | `vts_list_parameters` | `include_custom=True` | 查询当前模型全部可注入参数 ID 与值域 `[min, max]` |
| Tool | `vts_trigger_hotkey` | `hotkey_id_or_name` | 触发模型预设热键（换装、道具、专属动画） |
| Tool | `vts_move_model` | `x`, `y`, `rotation`, `size`, `duration=0.5`, `relative=True` | 移动/缩放/旋转屏幕上的模型位置 |
| Tool | `tts_speak` | `text`, `emotion=None`, `voice=None`, `speed=1.0`, `interrupt=False`, `wait_done=False` | 合成并播报语音（默认非阻塞入队），联动口型同步并广播字幕流 |
| Tool | `tts_stop` | `fade_ms=120` | 立即淡出停止当前播报并清空待播队列 |
| Tool | `tts_get_status` | — | 查询当前是否正在发声、待播队列长度与当前台词 |

---

### 3.4 大模型直连接入层（无需任何外部客户端中转）

- **主运行模式：原生 API 直连（零中转）+ 服务商一键预设**：
  - 用户**不需要**安装 Claude Desktop、Cursor 或任何第三方客户端。设置弹窗内置常见服务商一键预设（`DeepSeek` / `通义千问 DashScope` / `OpenAI` / `Anthropic Claude` / `Google Gemini` / `硅基流动 SiliconFlow` / `本地 Ollama` / `自定义服务商 Custom`），选中后自动填充 Base URL、默认协议与推荐模型列表（本地 Ollama 支持免 Key）。
- **显式多协议适配器（Multi-Protocol Adapter）**：
  - 抽象统一 `LLMProvider` 接口，支持用户显式选择接入协议：
    - `OpenAI Chat Completions (兼容)`（默认主通道，覆盖 DeepSeek、Qwen、SiliconFlow、Ollama / vLLM / LM Studio）
    - `OpenAI Responses`
    - `Anthropic Messages`（Claude 原生）
    - `Google Gemini Native`
- **智能地址嗅探与规范化（Smart URL Endpoint Sniffer / Normalizer）**：
  - 自动按所选协议清洗与补全用户填写的 Base URL：例如 OpenAI 兼容协议漏写 `/v1`（`https://api.deepseek.com` → `https://api.deepseek.com/v1`）、DashScope 漏写 `/compatible-mode/v1`、或误粘 `/v1/chat/completions` / `/responses` / `/models` 冗余后缀时，自动规范化并展示友好提示徽章（`✨ 已按 XX 协议自动补全路径：/v1`）。
- **保存前强制真实测试消息校验（Mandatory Live Test Ping on Save）**：
  - 点击「嗅探并测试连接」或「测试并保存」时，向规范化后的端点发送一条极轻真实测试文本（`"hi"`, `max_tokens=8`）完成端到端鉴权 + 协议 + 地址 + 模型校验。
  - 校验通过后回填可用模型下拉列表；校验失败时明确提示 **`✕ 测试消息发送失败，请检查 API 地址、协议、Key 或模型名称`** 并附带具体原因（如 `401 鉴权失败` / `404 接口路径不匹配`），**阻止静默保存错误配置**。
- **进程内直连 MCP（零多余网络跳转）**：
  - 内置编排器与自身的 VTS + TTS MCP Server 默认走**进程内直连（In-Process MCP Session）**，既完全符合标准 MCP 协议、零中转、延迟最低，又能在用户开启选项时对外暴露 Streamable HTTP / `stdio` 端口（供外部 Agent 复用或给本系统外挂第三方 MCP 工具）。
- **分场景模型与「思考等级（Thinking / Reasoning Effort）」路由**：
  - 支持 3 个独立任务槽位，各自指定模型与思考等级（`关闭 off` / `低 low` / `中 medium` / `高 high` / `自动 auto`）：
    1. **主对话直播模型（Chat LLM）**：默认推荐 **`关闭 / 低 (low)`**，保证直播首字低延迟、口语自然不卡顿。
    2. **人设共创 & 大文件资料清洗模型（Role & Ingestion LLM）**：默认推荐 **`中或低 (medium / low)`**（人设与数据清洗选「中」或「低」即可兼顾准确度与省词元）。
    3. **短期 → 长期记忆整理模型（Consolidation LLM）**：默认推荐 **`中 (medium)`**（可勾选复用主对话模型或独立指定便宜模型），全部在后台异步队列运行，不阻塞直播延迟。
  - 若目标模型不支持思考等级参数，引擎自动静默省略该字段，绝不报错中断。
- **2026 主流服务商最新官方模型 ID 与分场景推荐表**：

| 服务商 | 默认 Base URL / 协议 | 最新官方模型 ID | 分场景推荐 |
|---|---|---|---|
| **DeepSeek** | `https://api.deepseek.com/v1` (`OpenAI Chat Completions`) | `deepseek-flash` *(V4.1-Flash)*, `deepseek-v4-pro` | **`deepseek-flash`**（直播主对话 & 70MB 数据清洗默认推荐） |
| **通义千问 (DashScope)** | `https://dashscope.aliyuncs.com/compatible-mode/v1` (`OpenAI Chat Completions`) | `qwen3.8-flash`, `qwen3.7-plus`, `qwen4-max` | `qwen3.8-flash`（对话/批量清洗）；**`qwen3.7-plus`**（人设与记忆整理默认推荐） |
| **OpenAI** | `https://api.openai.com/v1` (`OpenAI Chat Completions` / `Responses`) | `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra` | `gpt-6-luna`（快速低价对话与清洗）；`gpt-6.2-sol`（均衡记忆整理） |
| **Anthropic Claude** | `https://api.anthropic.com` (`Anthropic Messages`) | `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-2` | `claude-haiku-5-5`（快速对话与提取）；`claude-sonnet-5-5`（人设与记忆整理） |
| **Google Gemini** | `https://generativelanguage.googleapis.com/v1beta/openai` (`OpenAI 兼容` / `Gemini Native`) | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-4-neon`, `gemini-4-carbon` | `gemini-4-hydrogen`（日常对话与清洗） |
| **硅基流动 (SiliconFlow)** | `https://api.siliconflow.cn/v1` (`OpenAI Chat Completions`) | `deepseek-ai/DeepSeek-V4.1-Flash`, `Qwen/Qwen3.8-Flash`, `Qwen/Qwen3.7-Plus` | 国内聚合中转备选 |
| **本地 Ollama** | `http://127.0.0.1:11434/v1` (`OpenAI Chat Completions`, Key 可留空) | `qwen3.8:8b`, `deepseek-r1:8b` | 支持 `/v1/models` 自动拉取，适合零成本 70MB 离线清洗 |
| **自定义服务商 (Custom)** | 用户自填端点 | 自动拉取或手填 | 兼容任意 OpenAI / Anthropic / Gemini 接口 |

> **Anthropic API 兼容性说明**：Anthropic API `2026-10-21` 及之后版本已废弃 `temperature` / `top_p` / `top_k` 参数，适配器在调用 `anthropic_messages` 协议时必须省略这些采样参数，避免请求报错。

- **不引入 LangChain 等重型黑盒框架**：自研 ~300 行清晰可控的异步编排循环，支持并行 Tool Calling、超时重试与降级兜底。

---

### 3.5 自定义人设 + 三层记忆与知识库架构（Zero-Ops 单文件 SQLite）

针对开源用户单机开箱需求，**不引入 Docker / Postgres / Milvus / Qdrant 等重型基础设施**。每个角色的所有知识库与记忆全部落盘于单一便携本地数据库（`data/personas/<name>/memory.db`），基于 **SQLite + FTS5 全文检索 + `sqlite-vec` 向量检索 + RRF（倒数排名融合）混合召回**，数万条记忆下检索耗时仅数毫秒且天然具备 ACID 事务安全。

#### 1) 用户自定义人设系统（Persona Card）
- **AI 对话共创 Role（内置引导提示词 / Meta-Prompt）**：新建预设时通过 3–5 轮轻量聊天采访，由已接入的 LLM 自动提炼并填充结构化人设卡，同时保留手动微调；成品 `.role.yaml` 导入仅在顶层「人设库」列表页提供（向导第 1 步仅支持挑选已有或 AI 对话共创）。
- 采用人类可读、方便 GitHub 社区分享的 **YAML + Markdown 人设卡（`configs/personas/<name>.yaml`）**，支持多角色切换与运行期热重载：
  - **核心身份**：名称、世界观简介、性格特质、年龄/背景、禁区与防穿帮规则（绝不说“我是大语言模型”）。
  - **语言风格与口癖**：口语短句长度上限、常用语气词/口癖、对不同场景（欢迎/感谢礼物/被吐槽/冷场）的回应范式。
  - **表演偏好映射**：将人设与 VTS/TTS 联动（如默认情绪基态、常用 TTS 音色、大额礼物触发 `bounce_ud` + `happy`）。

#### 2) 知识库（Knowledge Base / Lore RAG）— 四阶段全量分层消化与费用预警管线
用户原始笔记、草稿、长篇小说/设定集往往杂乱、重复甚至高达数十 MB。**严禁直接将大文件原文塞进对话上下文，也禁止偷懒「只抽样 1% 跳过其余 99%」的敷衍做法**。统一入口集成在 `PersonaEditorWidget` 的 AI Role 对话输入栏（`📎 投喂文本/文件`，支持直接粘贴长文本或上传 `.md` / `.txt` / `.json`；成品 `.role.yaml` 导入仅放在顶层「人设库」页面，向导内绝不放置导入按钮），后台采用 **4-Stage Full Hierarchical Digestion** 管线：

- **Stage 0：纯 CPU 本地流式预扫描 + 去重归档（0 Token）**
  - 流式分块读取任意体积文档（如 **72.4 MB / 约 2,400 万字**），在本地纯 CPU 完成 **6K 字符切片**、**SimHash 近似去重**（示例折叠为 **4,120 个有效块**），并建立 SQLite 断点表（`digest_checkpoints`）与可选的 FTS5 原文归档表（仅作原文核查/回退，**不作为跳过精读的借口**）。全程 **0 Token、永不 OOM**。
- **Stage 1：高额词元消耗显式预警与预算/模型确认（Cost Warning Gate）**
  - **小文档（如 ≤ 64 KB）**：提示低消耗（如 `~12K Tokens / < ¥0.01`），一键直通无状态清洗与两栏确认。
  - **超大文档（如 72.4 MB）**：在发起任何 LLM 调用前弹出醒目的 **⚠ 高额词元消耗预警**：明确告知预计总消耗（如 **约 3,850 万 Tokens**）、按所选模型估算的 API 费用（**可能产生超出预期的 API 消费**）；允许用户切换 **低价整理模型（Qwen-Plus / DeepSeek）/ 本地零费用 Ollama / 复用主对话模型**，并设置 **分阶段预算自动暂停点**（支持 SQLite 实时断点续传，随时暂停与继续），确认后才启动精读。
- **Stage 2：全量无状态 Map-Reduce + 树状分层 Reduce**
  1. **Map 逐块无状态精读**：每次仅占用 **≤ 6K 字符**独立上下文，永不撞爆模型窗口；每完成一块实时写入 SQLite 断点。
  2. **树状分层 Reduce 归并去重**：分层整合实体、聚类冲突与跨章演进，归并出结构化人设草案（如 `14 条`）、长期知识候选（如 `386 条`）与跨章设定歧义（如 `3 处`）。
  3. **准备跨章追问清单**：自动跳转至 Stage 3，并同步向 AI Role 对话框注入消化总结与追问消息。
- **Stage 3：消化后追问确认（先完整消化，再回来追问）与双路入库**
  - 向用户集中呈现跨章矛盾/性格演进/时间线歧义（提供可点击单选 + 自由文本补充），用户既可在弹窗中拍板，也可在 AI Role 对话里继续打磨；
  - 确认后将干净规则合入 **人设卡（Role）**，并将结构化原子知识写入挂载的 **长期记忆库（`SQLite + FTS5 + sqlite-vec`）**（另提供两栏明细审核界面支持逐条勾选/编辑/删除）。
- **检索方式**：每轮按当前弹幕/语音混合召回 Top-K 片段，同时暴露 `kb_search` MCP 工具让大模型在需要查细节时主动深查。

#### 3) 短期记忆（完全不依赖 LLM 上下文窗口！）
传统方案把聊天记录无限堆进 `messages[]` 上下文，会导致 Token 费用暴涨、长直播延迟恶化、重启或切模型立即失忆、工具调用 JSON 污染人设。本方案将短期记忆**完全外置并持久化**：
- **核心构成（两块持久化结构）**：
  1. **本场直播工作记忆板（Session Scratchpad）**：结构化状态对象（当前正在聊的话题、刚立下的 Flag/约定、本场高频热梗、最近 5 分钟活跃/送礼观众摘要、当前角色心情状态），实时落盘 SQLite，**重启程序或中途切换大模型都不丢**。
  2. **近期事件环（Episodic Ring Buffer，带时间衰减 TTL）**：记录最近 N 分钟的关键互动摘要，按时间衰减自动淘汰旧噪声。
- **注入机制**：每轮请求大模型时，原始 `messages[]` 仅保留极短的 **0–2 轮**（维持当前句语法连贯即可），同时把固定预算（300–600 Token）的「短期记忆板快照」动态拼装入 Prompt——**Token 消耗恒定可控、完全不依赖长上下文窗口**。
- **后台异步滚动更新**：每完成 1 轮或每隔 N 条互动，后台任务异步调用 Memory LLM 增量更新工作记忆板，零阻塞主回复路径。

#### 4) 长期记忆（跨场次持久记忆）
分为两张职责清晰的表，避免纯向量检索在“认人”场景下失准：
- **观众画像表（`viewer_profiles`，按 `platform + user_id` 精确主键索引）**：
  - B站/抖音老粉一发弹幕，直接 **O(1) 精确拉取**其昵称、历史互动次数、累计送礼标签、个人偏好（如“爱玩魂系游戏”“上次点过《勾指起誓》”）、与主播的专属梗，绝不靠模糊向量碰运气。
- **语义事实与经历表（`long_term_memories`，混合检索 + 衰减加权）**：
  - 每条事实存有 `content`、`category`（自我经历/直播梗/观众关系/重要事件）、`importance(1-5)`、`created_at`、`last_accessed`、`access_count`、`embedding`。
  - 召回打分综合 **RRF 相关性 × 时间衰减（Recency）× 重要度（Importance）**；写入时由后台 Memory LLM 执行 **去重与冲突覆写**（新事实自动更新过时旧事实，避免自相矛盾）。
  - 支持三种写入入口：**后台自动抽取** + **下播一键整理（Post-Stream Consolidation）** + **大模型主动调用 `memory_save` 工具记住重点**。
  - **可审可改**：通过 CLI / 本地 Web 调试台可随时查看、编辑、删除任意记忆或观众画像，杜绝“幻觉脏记忆洗不掉”。

#### 5) Embedding 向量化零门槛分级选型
不强绑 PyTorch，支持配置一键切换三种模式：
1. **API Embedding（默认推荐，零本地算力）**：复用 OpenAI-compatible `/v1/embeddings`（如硅基流动 BGE-M3、OpenAI `text-embedding-3-small`、通义、本地 Ollama `bge-m3`）。
2. **本地纯 ONNX Embedding（可选 extras）**：`fastembed` / `onnxruntime` 运行轻量多语言模型，依然零 PyTorch 依赖。
3. **零向量退化模式（Zero-Embedding Fallback）**：不配任何 Embedding 也可依靠 SQLite FTS5（中文分词/trigram）直接跑通知识库与记忆检索。

---

### 3.6 纯 CPU 内置 TTS 引擎与「原创多声线捏声工坊（Voice Sculpting Studio）」

#### 1) 设计原则：纯 CPU 开箱即用 + 创造原创声线（拒绝 1:1 抄袭克隆）
- **100% 纯 CPU 零显卡依赖**：彻底放弃 PyTorch / CUDA / ROCm / Vulkan 训练链路，整套 TTS + STT 全走轻量 **ONNX Runtime CPU**，Windows / macOS / Linux 任何普通电脑装完即用、零驱动报错。
- **拒绝成为“抄袭他人声音的克隆工具”**：不以“上传某真人音频 → 1:1 复刻其声纹”为卖点，而是采用 **「多声线向量混合 + 声学塑形（Multi-Voice Blending & Sculpting）」**，让创作者调配出**属于虚拟主播自己的原创声音**，同时天然规避声音权与深度伪造滥用风险。

#### 2) 核心引擎选型：**Kokoro v1.1-zh（Apache-2.0，ONNX 纯 CPU）**
- **体积与速度**：INT8 量化版 ONNX 模型仅 **~114 MB**，纯 CPU 实时合成中英双语（RTF 远低于 1.0），无 PyTorch 依赖，与 **GNU AGPL-3.0** 协议 100% 兼容。
- **原生 103 声线向量库（`voices-v1.1-zh.bin`）**：内置 ~55 个中文女声（`zf_*`）+ ~45 个中文男声（`zm_*`）+ 英文声线；每个声线本质是一个轻量浮点风格向量（Style Tensor），**天生支持多声线球面线性插值（SLERP）或加权混合**，毫秒级生成全新的合法原创音色，无需任何训练等待。

#### 3) 面向用户的极简界面与统一「声线混合（Voice Mixer）」工作流
在主界面的 **语音包（Voice Pack）** 卡槽中，默认只向用户暴露极简入口：
1. **基础男声（Base Male）**（精选 Kokoro 中文男声基准）
2. **基础女声（Base Female）**（精选 Kokoro 中文女声基准）
3. 旁侧按钮：**「导入 / 导出（`.voicepack`）」** 与 **「创建声音」**

点击 **「创建声音」** 进入统一的 **「声线混合」** 面板，**内置声线与参考人拥有完全一致的使用体感**：
- **统一混音列表 +「+ 添加声线」**：
  - 点击 **「+ 添加声线」** 后，弹出两种来源供选择：
    1. **内置声线**：从内置 103 个合法开源中文/英文声线（按男/女与听感风格分组）中选择一条；
    2. **参考人**：选中后该行附带多文件上传区，用户可上传**任意多段音频文件**（`1~N` 段，上传越多声学特征质心越稳）。
  - 无论添加的是「内置声线」还是「参考人」，在混音列表中都是**完全相同的一条混音槽**：`[来源类型与名称/已传片段数]` + `[混合权重滑块 0%–100%]` + `[单独试听 / 删除]`。
- **底层数学完全同构（100% 纯 CPU，一套 `sherpa-onnx` 通吃全链路）**：
  - 离线预置一张极小的 **Kokoro 103 声线 CAM++ 锚点表**（103×192 浮点矩阵，仅 ~80 KB）。
  - **内置声线槽** → 直接读取对应的 256 维 Kokoro `style_vector`（0ms）；
  - **参考人槽** → 对上传的所有音频先经 Silero VAD 去静音，再由 `sherpa-onnx` 内置中文声纹模型 **`3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`（Apache-2.0，纯 CPU）** 批量提取声纹向量并求稳健均值，与 103 个开源锚点计算余弦相似度，经 Top-K Softmax 投影换算为同规格的 256 维 `style_vector`（同时计算客观音高参考值）；
  - **最终混音**：把全部「内置声线」与「参考人」槽位的 `style_vector` 按权重滑块做 **SLERP / 归一化加权融合**。
- **防抄袭与隐私双重护栏**：
  - 因为「参考人」并非原样复制原声纹，而是投影到 103 个合法开源声线的组合基空间并与多条声线混合，物理上**绝不会变成 1:1 抄袭盗声工具**；
  - 用户上传的原始音频仅在本地临时提取特征，**绝不写入导出的 `.voicepack`**（导出的 `.voicepack` 仅几十 KB：`voice.yaml` 配方 + 混合后的 `style_vector.npy`）。
- **领域边界（纯音色 vs. 预设音调微调）**：
  - **语音库（Voice Library）与声线混合器（`VoiceMixerDialog`）** 仅存放**纯音色 / 混合声线配方（`.voicepack`）**，**不含音调偏移滑块**；内置声线在语音库与「创建声音 → ＋ 添加声线 → 内置声线」选择器中均**严格按 `♀ 女声` / `♂ 男声` 清晰分组**（如女声：`基础女声（默认）`、`元气清亮女声`、`温润御姐声`、`软萌少女声`；男声：`基础男声（默认）`、`清朗少年音`、`低沉磁性男声`、`温和青年音`）。
  - **音调微调（Pitch Shift，`-6.0 ~ +6.0` 半音，保共振峰 `pyworld` / PSOLA）归属「预设（Preset）」**（位于创建预设向导第 3 步与预设编辑，附快捷示例 `-2.0 御姐 / 0.0 原声 / +3.0 萝莉`）：同一纯音色可挂载到多个预设并设置不同音调偏移，例如用同一 `基础女声（默认）` + 同一 `小星_长期记忆.db` 做出「小星 · 御姐形态（-2.0 半音）」与「小星 · 萝莉形态（+3.0 半音）」。
- **扩展口保留**：`TTSProvider` 抽象接口仍对外开放，进阶用户可自行接入外部 HTTP/云端 TTS，但不增加主仓任何重型依赖。
- **音频路由与字幕**：
  - 使用 `sounddevice` 指定输出声卡（如 **VB-Cable / VoiceMeeter** 给 OBS 独立采集），同步提供 `/ws/subtitles` WebSocket 字幕流。

---

### 3.7 麦克风输入与 STT（语音转文字）选型

| 环节 | 推荐选型 | 备选方案 | 选型理由 |
| --- | --- | --- | --- |
| **音频采集** | **`sounddevice`（PortAudio）** | PyAudio | 跨 Windows/macOS/Linux 稳定，支持列举并热切换麦克风设备，直接吐出 16kHz NumPy Float32 PCM |
| **语音端点检测（VAD）** | **Silero VAD（ONNX via `sherpa-onnx`）** | WebRTC VAD | 抗背景键盘/风扇噪声能力远优于 WebRTC VAD，CPU 占用极低 |
| **默认本地 STT** | **`sherpa-onnx` + SenseVoice-Small (Int8)** | `faster-whisper` (Large-v3-Turbo) | **零 PyTorch 依赖**，CPU 即可实时跑出极低延迟；中/英/日/韩/粤混说极准，且原生输出**情绪与声学事件标签**（如笑声、开心、叹气）可直接喂给大模型增强互动感 |
| **云端 STT（可选）** | **Groq Whisper / OpenAI `gpt-4o-transcribe` / 阿里云 ASR** | Deepgram | 适合无算力轻薄本或追求极限识别率 |

---

### 3.8 B站 & 抖音弹幕接入选型

定义统一的 `DanmakuSource` 插件接口与标准化 `StreamEvent`（涵盖 `danmaku`、`gift`、`superchat`、`enter`、`like`）：

| 平台 | 主推方案 | 备选 / 兜底方案 | 工程与开源合规要点 |
| --- | --- | --- | --- |
| **Bilibili（B站）** | **`blivedm` OpenLiveClient（官方直播开放平台）** | `blivedm` BLiveClient（WebSocket 直连，可选配置 `SESSDATA` 防用户名打码） | 官方开放平台仅需主播「身份码」，合法稳定无风控风险，作为主推默认；Web 直连作为开发测试备选 |
| **Douyin（抖音）** | **插件化 `DouyinWebAdapter`（参考 `DouyinLiveWebFetcher` WebSocket + Protobuf 协议）** | **浏览器被动桥接（Playwright / Chrome 插件 CDP 拦截页面 WS 帧推送到本地接口）** | 抖音无个人开放弹幕 API 且签名算法常变：**独立成可选插件包**便于热更新；二期提供浏览器被动监听桥接以彻底规避 JS 签名频繁失效。仓库中严禁内置 Cookie/账号，并在 README 明确合规免责声明 |

---

### 3.9 桌面端信息架构与可复用组件设计（`PySide6-Fluent-Widgets` `FluentWindow`）

目标 Windows 桌面端采用轻量左侧导航栏的 **顶层平级四视图**（原图与交互见 [docs/ui-prototype/index.html](ui-prototype/index.html)）：

| 顶层导航入口 | 定位与职责 | 核心能力 |
| --- | --- | --- |
| **🎭 预设（Presets，默认首页）** | 装配与一键开播入口 | 首次默认空态引导创建；每张预设卡片展示 3 大挂载资源库 + 3 项预设专属配置：`人设库` + `语音库 + 本预设音调` + `长期记忆库(跨预设共享)` + `本预设短期记忆(used / limit)` + `本预设整理方式(整理API / 常态MCP)`；卡片自带 `⚡ 短期记忆` 弹窗按钮（亦可在运行态 `高级 ▾` 中打开） |
| **👤 人设库（Persona Library）** | 独立纯角色卡管理与复用 | 列表页支持 `＋ 新建人设（AI 对话共创）`、`编辑`、**`导入 .role.yaml`**（全应用唯一成品导入入口）、`导出`、`删除`；**不保存短期记忆上限或整理器** |
| **🎙 语音库（Voice Library）** | 独立纯音色包管理与捏声 | **严格按 `♀ 女声` / `♂ 男声` 清晰分组**（不含音调偏移滑块），支持 `导入 / 导出`、`＋ 创建声音`、`编辑混音`、`▶ 试听`、`删除` |
| **🧠 长期记忆库（Long-Term Vaults）** | 纯跨预设共享 `.db` 长期记忆管理 | 仅管理可被多预设同时挂载共享的 SQLite `.db` 长期记忆库（增删改查、导入/导出、长期事实与观众画像检索、**显示当前挂载/共享该库的预设徽标**）；**移除顶层「短期记忆库 / 整理能力」页签**，两者归属各具体预设 |
| **⚙ 连接与设置（底部固定）** | 全局底盘配置 | 直连 LLM API、VTS WebSocket 与首次授权、B站/抖音、常态 MCP 端点、内置离线 STT 与输出声卡 |

#### 关键工程约束：三大独立模块自带可复用 Qt Widget，顶层库与向导共享同一套组件

人设库、记忆库、语音库这三个平级顶层模块**本身就自带完整的新建/编辑能力**，创建预设向导只是把它们串起来一次性新建并挂接。严禁维护两套长得不一致的界面或假弹窗按钮，工程上抽象为 **3 个单源可复用 Qt Widget**（原型中已通过真实 DOM 节点挂载复用验证）：

1. **`PersonaEditorWidget`**：封装「AI 对话共创 Role + `📎 投喂文本/72.4MB 大文件全量分层消化` + 实时人设卡预览」。向导第 1 步（`#pane-1`）**默认展示简洁的「已有人设卡片选择器 + 预设名称输入框 + 右侧 `＋ 创建新人设` 按钮」**（与第 2/3 步保持完全一致的「选已有 / 点 + 新建」节奏，不强迫每次创建）；仅在用户点击 `＋ 创建新人设`（或卡片上的 `编辑`）时，才展开并挂载与顶层「人设库 → 新建/编辑」**完全同一套单源组件**，保存后自动入库、返回选择器并选中新人设；成品 `.role.yaml` 导入按钮仅存在于「人设库」列表页头部，向导内绝不放置导入按钮。
2. **`LongTermVaultPicker`**：封装纯长期记忆库 `.db` 的新建 / 已有库挂载（跨预设共享）。顶层「长期记忆库 → 新建长期记忆库」弹窗与向导第 2 步（`#pane-2` 上半部）挂载**完全同一套组件**；而「本预设短期记忆上限 + 整理执行器」仅属于预设层（向导第 2 步下半部 & 预设卡片/运行态的「本预设短期记忆与整理」弹窗）。
3. **`VoicePickerWidget` + `VoiceMixerDialog`**：封装按 **`♀ 女声` / `♂ 男声` 清晰分组**的纯音色列表及统一声线混合器弹窗（`+ 添加声线` → `内置声线[女声/男声分组]` / `参考人` 多音频上传，**不含音调滑块**）。顶层「语音库」页面与向导第 3 步（`#pane-3`）挂载**完全同一套组件**；**本预设音调微调（Pitch Shift `-6.0 ~ +6.0` 半音）**仅在向导第 3 步与预设编辑态显示。

---

## 4. 核心工程难点与针对性设计

### 难点 1：「MCP 调 TTS 发声」如何避免高延迟与呆滞？
- **问题**：若 LLM 生成 150 字长段再一次性调 `tts_speak`，首字发声延迟（TTFA）会超过 5 秒，直播节奏彻底垮掉。
- **解法**：
  1. **短句并行调用 Prompt 规范**：约束大模型按直播口语短句（10–35 字/句）输出，并在单轮中**并行发出**动作与语音工具（如同时调用 `vts_set_emotion("smile")` + `vts_perform_action("sway_lr")` + `tts_speak("欢迎新进直播间的朋友呀！")`)。
  2. **非阻塞队列 + 流式合成**：`tts_speak` 默认 `wait_done=False` 立即返回 `queued`，底层流式 TTS 收到首块音频即刻播放，大模型可衔接后续句子或结束本轮。
  3. **双编排模式可切换**：
     - **纯 MCP 工具模式（默认/标准）**：发声与表情完全经由 MCP Tool 驱动（外部 Agent 接入也走此路径）。
     - **流式文本自动切句模式（可选极速模式）**：大模型直接流式输出文本 + 穿插 VTS MCP 工具，编排器按标点实时切句送入同一个 TTS 引擎，进一步压缩 TTFA 至 1–1.5 秒内。

### 难点 2：麦克风防「自听回声」死循环
- **问题**：AI 播放 TTS 时被主播麦克风录回去 → STT 识别 → 又发给大模型 → AI 自己跟自己聊到天荒地老。
- **解法（双保险）**：
  1. 引导用户将 TTS 输出路由至虚拟声卡（OBS 采集）+ 耳机监听（物理隔离最佳实践）；
  2. 内置软件门控三种模式可配：`mute_while_speaking`（TTS 播报时暂停送入 STT，默认最稳）、`ptt`（按键说话 Push-to-Talk，适合双人搭档直播）、`barge_in`（高阈值打断模式，主播提高音量或喊唤醒词可触发 `tts_stop` 立刻插话）。

### 难点 3：高并发弹幕防刷屏与 Token 失控
- **解法（弹幕调度漏斗）**：
  1. **过滤层**：正则屏蔽词、长度截断、黑名单用户过滤。
  2. **时间窗聚合层（1.5–3s 窗口）**：相同刷屏内容折叠（例如 30 条「666」折叠为 `666 (x30)`），同窗口内弹幕打包为结构化批次输入 LLM，而不是每条弹幕触发一次 API 调用。
  3. **四级优先级队列**：`P0 麦克风语音/打断` > `P1 醒目留言(SC)/高价值礼物` > `P2 普通弹幕` > `P3 进房/点赞/冷场主动话题`，单飞锁（Single-Flight）保证同一时刻仅有一个主对话回合在执行，队列溢出时自动丢弃过旧的低优弹幕。

---

## 5. 推荐开源仓库目录结构

```text
vts-ai-streamer/                     # 项目名待定（见第 7 节建议）
├── AGENTS.md                        # AI 协作入口（已初始化）
├── CLAUDE.md                        # Claude Code 入口（已初始化）
├── README.md                        # 中英双语开源说明 + 快速上手 + 架构图
├── LICENSE                          # MIT 或 Apache-2.0
├── pyproject.toml                   # uv 项目配置 + 可选 extras 分组
├── configs/
│   ├── default.yaml                 # 完整默认配置模板（含详细注释）
│   ├── emotions.yaml                # 情绪 -> VTS 表情/参数默认映射表
│   └── personas/
│       └── default_vtuber.yaml      # 用户自定义人设卡模板（可多角色切换）
├── data/                            # 运行期本地数据（加入 .gitignore，不入库）
│   └── personas/<name>/
│       ├── kb/                      # 用户放入的 .md/.txt/.json 角色知识库文档
│       └── memory.db                # 单文件 SQLite（KB + 短期记忆板 + 长期记忆 + 观众画像）
├── src/
│   └── vts_ai_streamer/
│       ├── cli.py                   # CLI 入口（run / mcp-server / doctor / memory）
│       ├── config.py                # Pydantic v2 配置加载与校验
│       ├── events/                  # 统一 StreamEvent 模型与事件总线
│       ├── vts/
│       │   ├── client.py            # VTube Studio 异步 WebSocket 客户端与认证
│       │   ├── mixer.py             # 60Hz 四层动画混合器（待机/情绪/动作/口型）
│       │   ├── primitives.py        # 行为原语库（左右晃/上下抖动/点头/摇头/歪头等）
│       │   └── lipsync.py           # PCM RMS 音频包络 -> MouthOpen 映射
│       ├── tts/
│       │   ├── base.py              # TTSProvider 抽象协议
│       │   ├── player.py            # 音频播放队列、打断淡出、声卡选择、字幕广播
│       │   └── providers/           # edge.py / cosyvoice.py / gptsovits.py / openai_tts.py
│       ├── stt/
│       │   ├── base.py              # STTProvider 抽象协议
│       │   ├── mic.py               # sounddevice 采集 + Silero VAD + 防自听门控
│       │   └── providers/           # sherpa_sensevoice.py / faster_whisper.py / cloud.py
│       ├── danmaku/
│       │   ├── base.py              # DanmakuSource 抽象协议
│       │   ├── bilibili.py          # B站 Open Live + Web 适配器
│       │   └── douyin.py            # 抖音插件适配器（+ 二期 CDP 桥接）
│       ├── memory/
│       │   ├── store.py             # SQLite + sqlite-vec + FTS5 + RRF 混合检索底座
│       │   ├── embedder.py          # API Embedding / 本地 ONNX / 零向量退化适配
│       │   ├── persona.py           # 自定义人设卡加载、渲染与热重载
│       │   ├── kb.py                # 角色知识库目录监听、切片与混合检索
│       │   ├── short_term.py        # 不依赖上下文的短期记忆板（Scratchpad + TTL 事件环）
│       │   ├── long_term.py         # 长期语义事实（去重/衰减）+ 观众画像表（O(1) 主键查询）
│       │   └── consolidator.py      # 后台异步提炼 Worker（零阻塞主对话）+ 下播整理
│       ├── mcp_server/
│       │   ├── server.py            # FastMCP Server（进程内直连 + Streamable HTTP + stdio）
│       │   ├── vts_tools.py         # VTS 相关 MCP Tools & Resources
│       │   ├── tts_tools.py         # TTS 相关 MCP Tools
│       │   └── memory_tools.py      # 可选 kb_search / memory_search / memory_save 工具
│       ├── orchestrator/
│       │   ├── scheduler.py         # 弹幕聚合、优先级队列、防刷屏、冷场心跳
│       │   ├── llm.py               # 原生 API 直连（OpenAI兼容/Anthropic/Gemini）+ 双模型分工
│       │   └── engine.py            # 总编排器（连接直连 LLM、记忆系统、MCP 与全部输入源）
│       └── web/                     # (M5) 轻量调试台（含人设/记忆/知识库管理）+ OBS 字幕源
├── tests/                           # 全离线可运行单元测试（含 Mock VTS Server）
├── docs/
│   └── technical-proposal.md        # 本文档
└── scripts/
    └── kb_audit.py                  # 知识库与卫生审计脚本（已安装）
```

---

## 6. 分阶段研发路线图（M0–M5）

坚持「**先跑通最小闭环，再逐层叠加能力，每个阶段都有可演示、可离线单测的里程碑**」：

| 阶段 | 目标与核心交付物 | 验收标准（DoD） | 预估周期 |
| --- | --- | --- | --- |
| **M0：工程脚手架与协议基座** | `pyproject.toml` (`uv`)、Pydantic 配置系统、结构化日志（全走 `stderr`）、统一 `StreamEvent` 模型、Mock VTS WebSocket 测试桩、`pytest` + `ruff` CI 模板 | `uv run pytest` 离线全绿；`cli doctor` 可检查本地 Python/音频设备/VTS 端口连通性 | 2–3 天 |
| **M1：VTS 驱动 + 60Hz 动画混合器 + VTS MCP** | `VTSClient`（认证/重连/参数发现）、四层 60Hz `MotionMixer`、内置情绪（微笑/开心/惊讶/害羞/生气等）与行为原语（左右晃/上下抖动/点头/摇头/歪头）、独立可运行的 VTS MCP Server（`stdio` + Streamable HTTP） | 1）离线单测覆盖插值/优先级/超时续发；2）直连真实 VTS 能丝滑演示眨眼呼吸+微笑+左右晃+上下抖动；3）Claude Desktop 或 MCP Inspector 可直接调用工具驱动皮套 | 5–7 天 |
| **M2：TTS 发声 + 口型同步 + 完整表演 MCP** | `TTSProvider` 抽象、默认 `edge-tts` + `CosyVoice 2 / OpenAI-compatible` HTTP 适配器、可中断播放队列（支持选声卡）、实时 RMS Lip-Sync 接入 `MotionMixer`、本地字幕 WebSocket、MCP 新增 `tts_speak/stop/status` | 外部 MCP 客户端或 CLI 一句指令即可让模型边微笑左右晃边说话且嘴型精准同步；调用 `tts_stop` 150ms 内平滑消音并闭嘴 | 4–6 天 |
| **M3：直连大模型 API + 人设/记忆/知识库 + 麦克风 STT 闭环** | 原生 API 直连（零第三方客户端中转，支持主/辅双模型）+ 进程内 MCP 调度、YAML 自定义人设卡、SQLite+`sqlite-vec`+FTS5 三层底座（知识库 RAG + 不依赖上下文的持久化短期记忆板 + 长期记忆/观众画像 + 后台异步提炼）、`sounddevice` + Silero VAD + `sherpa-onnx` SenseVoice-Small 本地识别 + 防自听门控 | 1）仅配 API Key 即可独立运行全闭环；2）对着麦克风说话 2–3 秒内带动作语音回复且无回声；3）清空原始上下文/重启程序后依然记得本场话题（短期记忆）与老粉偏好（长期记忆），并能准确回答知识库设定 | 7–9 天 |
| **M4：B站 & 抖音弹幕接入 + 防刷屏调度** | 弹幕优先级聚合调度器（时间窗折叠/去重/屏蔽词/冷场心跳）、B站 `blivedm`（Open Live + Web）适配器、抖音插件化适配器（+ 浏览器 CDP 桥接入口） | 接入真实或模拟高频弹幕压测（50 条/秒）不卡顿、不爆 Token；礼物/SC 能优先触发感谢语音与动作；麦克风语音可随时抢占插话 | 5–7 天 |
| **M5：开源打磨与 GitHub 发布（v0.1.0）** | 轻量本地 Web 调试页 + OBS 透明字幕源模板、一键配置向导、中英双语 README（含架构图 + GIF/短视频 Demo + OBS/VB-Cable 教程）、GitHub Actions CI、CONTRIBUTING & 安全免责声明、发布 PyPI & GitHub Release | 全新 Windows 环境下按 README 5 分钟内可跑通「VTS + Edge-TTS + 大模型」最小体验 | 4–5 天 |

---

## 7. 开源发布规划与确认记录

### 7.1 已确认的开源与产品规格
- **开源协议**：**GNU AGPL-3.0**（最强传染性 Copyleft，覆盖分发与网络/SaaS 服务部署；所有核心依赖严格限定在 MIT / Apache-2.0 / BSD 兼容协议内）。
- **100% 纯 CPU 架构**：内置 TTS（**Kokoro v1.1-zh ONNX**，~114MB INT8，Apache-2.0）与内置 STT（**`sherpa-onnx` SenseVoice-Small + Silero VAD**）均纯 CPU 运行，零 PyTorch / CUDA / ROCm / Vulkan 驱动门槛。
- **原创多声线捏声定位**：语音库与声线混合器**严格按 `♀ 女声` / `♂ 男声` 清晰分组**，仅存储纯音色/混音配方（`.voicepack`）；**音调微调（Pitch Shift `-6.0 ~ +6.0` 半音）归属「预设」**（同一音色可挂载至多个预设实现御姐 / 萝莉形态）。主打创造原创虚拟主播声音而非 1:1 抄袭克隆真人。
- **核心 UI 与记忆机制**：顶层平级四视图（`预设` / `人设库` / `语音库` / `长期记忆库[纯跨预设共享 .db]`）；**短期记忆与整理能力归属各具体预设**（到达上限后提炼沉淀至该预设挂载的长期记忆库，实现跨预设共享）；三大独立库与向导 100% 共享同一套可复用 Qt Widget（`PersonaEditorWidget` / `LongTermVaultPicker` / `VoicePickerWidget + VoiceMixerDialog`）。
- **OBS 零侵入集成文档**：在 `docs/` 中附带「OBS 采集 VTS 透明背景 + VB-Cable 虚拟音频分轨 + 本地字幕浏览器源」图文指南。

### 7.2 进入 M0 编码前仅剩的 1 个小确认
- **项目英文名**（用于 GitHub 仓库、Python 包名和 CLI 命令，例如 `StageCore` / `OpenVTS-Live` / `KagamiStage` / `EchoStage`，或你自定义一个名字）？以及本机是否已装好 VTube Studio 方便 M1 联调？
