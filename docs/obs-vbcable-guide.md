# OBS + VB-Cable + VTube Studio 实战推流指南

本文面向希望将 **NakaLive**（原 **OpenVTS-Live**）接入 **OBS Studio** 开播的主播与开发者，覆盖透明背景立绘采集、虚拟声卡路由、防自听回声调优、透明字幕叠加以及常见故障排查。

> 返回项目主页：[README_ZH.md](../README_ZH.md) | 安全与合规说明：[SECURITY.md](../SECURITY.md)

## 整体音视频信号流

```mermaid
flowchart LR
    subgraph OpenVTS["NakaLive / OpenVTS-Live (本地运行时)"]
        LLM["Live Agent / MCP"]
        TTS["四档中/英 TTS (GPT-SoVITS / CosyVoice3 / IndexTTS 2.5)"]
        Mixer["60Hz 动作混合器 (ios / vbridger)"]
        SubWS["字幕 WebSocket (127.0.0.1:8765)"]
        WebUI["Web 服务 (127.0.0.1:8766)"]
        Echo["EchoGate (防自听门控)"]
    end

    subgraph Virtual["虚拟设备与立绘渲染"]
        VTS["VTube Studio (127.0.0.1:8001)"]
        VBCIn["VB-Cable: CABLE Input"]
        VBCOut["VB-Cable: CABLE Output"]
        Mic["主播物理麦克风"]
    end

    subgraph OBS["OBS Studio"]
        Spout["Spout2 / 游戏采集 (透明立绘)"]
        AudioCap["音频输入采集 (TTS 人声)"]
        MicCap["音频输入采集 (主播麦)"]
        Browser["浏览器源 (透明字幕)"]
        Stream["直播推流 / 录制"]
    end

    LLM --> TTS
    LLM --> Mixer
    Mixer -->|"WebSocket API"| VTS
    VTS -->|"Spout2 (推荐) / 透明游戏采集"| Spout
    TTS --> VBCIn
    VBCIn --> VBCOut
    VBCOut --> AudioCap
    TTS -.->|"播放状态 + 350ms 冷却"| Echo
    Mic --> Echo
    Echo -->|"VAD / STT"| LLM
    Mic --> MicCap
    TTS --> SubWS
    SubWS -->|"ws://127.0.0.1:8765"| Browser
    WebUI -.->|"GET /obs-subtitle"| Browser
    Spout --> Stream
    AudioCap --> Stream
    MicCap --> Stream
    Browser --> Stream
```

## 一、VTube Studio 配置与透明背景采集

### 1. 开启 Public API（默认端口 `8001`）

1. 启动 **VTube Studio**，打开右侧 **设置（Settings）→ 通用设置（General）**。
2. 启用 **Start API (allow plugins)**（启动 API，允许插件连接）。
3. 确认监听地址为本地默认端口 **`8001`**（对应 OpenVTS-Live 默认目标 `ws://127.0.0.1:8001`）。
4. 首次运行 OpenVTS-Live 连接 VTS 时，VTube Studio 会弹出插件授权窗口，点击 **Allow（允许）**。授权令牌会自动保存在本地 `data/vts.token`，后续无需重复授权。

### 2. 安全选择追踪模式：`ios` 与 `vbridger`

OpenVTS-Live 支持双追踪输出模式（Dual Tracking Profile），**不会修改任何 `.vtube.json` 或模型配置文件**，可放心在现有模型上无损复用：

| 模式 | 适用场景 | 说明 |
| --- | --- | --- |
| **`ios`**（默认） | 绝大多数 Live2D 模型 | 输出标准 VTS / iOS 面部追踪参数，开箱即用。 |
| **`vbridger`** | 已配置 VBridger / ARKit 精细口型的模型 | 自动适配 `JawOpen`、`MouthX`、`MouthFunnel`、`MouthPucker`、`MouthPressLipOpen`、`MouthShrug` 等自定义参数；若模型缺少部分参数且开启 `vbridger_auto_create_missing`，会通过 API 安全注册，不破坏原模型文件。 |

切换方式示例：

```bash
# 初始化时指定默认模式
openvts-live init --vts-profile vbridger

# 或在启动桌面端 / MCP 时临时覆盖
openvts-live ui --vts-profile vbridger
openvts-live mcp --vts-profile ios
```

也可直接在 `data/config.yaml` 中调整 `vts.tracking_profile`。

> 提示：若在导入部分第三方模型时 VTube Studio 弹窗提示缺失个别自定义参数（例如模型文件本身引用的参数），通常源于模型自身配置，与 OpenVTS-Live 插件连接无关。

### 3. OBS 透明背景采集（Spout2 优先）

#### 方案 A：Spout2 采集（Windows 推荐，低开销且边缘干净）

1. 在 VTube Studio 中打开 **设置 → 摄像头 / 窗口设置 → 启用 Spout2（Activate Spout2）**。
2. 在 VTube Studio 背景选择器中选择 **ColorPicker / 透明背景（Transparent in capture）**。
3. 在 OBS 中安装 [obs-spout2-plugin](https://github.com/Off-World-Live/obs-spout2-plugin)（如已安装可跳过）。
4. 在 OBS 来源栏点击 **`+` → Spout2 Capture**：
   - **Spout2 senders**：选择 `VTubeStudioSpout`。
   - **Composite mode**：保持 `Default` 或 `Alpha`（透明通道生效）。
5. 此时即可在 OBS 预览区看到无背景边缘锯齿的透明 Live2D 立绘。

#### 方案 B：游戏采集（Game Capture，无需额外插件的备选方案）

1. 在 VTube Studio 背景中选择 **透明背景（Transparent）**（或纯绿幕 `#00FF00` 配合 OBS 色度键滤镜）。
2. 在 OBS 来源栏点击 **`+` → 游戏采集（Game Capture）**：
   - **模式（Mode）**：`采集特定窗口（Capture specific window）`
   - **窗口（Window）**：选择 `VTube Studio`
   - 勾选 **`允许透明度（Allow Transparency）`**
   - 建议取消勾选 `采集光标（Capture Cursor）`。

## 二、VB-Cable 虚拟声卡路由与防回声调优

为了让 AI 虚拟主播的 TTS 人声独立进入 OBS 推流，同时避免被主播麦克风重新录进去触发「自听死循环」，推荐使用 **VB-Cable**（[vb-audio.com/Cable](https://vb-audio.com/Cable/)）隔离音频路径。

### 1. 安装 VB-Cable

1. 下载并解压 VB-Cable 安装包（Windows 需以管理员身份运行 `VBCABLE_Setup_x64.exe`）。
2. 安装完成后**重启电脑**，确保系统声音设置中同时出现：
   - 播放设备：**`CABLE Input (VB-Audio Virtual Cable)`**
   - 录制设备：**`CABLE Output (VB-Audio Virtual Cable)`**
3. **不要**将 Windows 系统默认播放设备改成 `CABLE Input`，仅将 OpenVTS-Live 的 TTS 输出指向它即可，避免系统通知音或游戏音效混入 AI 人声轨道。

### 2. 配置 OpenVTS-Live 与 OBS 音频路径

1. 运行自检确认 OpenVTS-Live 已识别虚拟声卡：

   ```bash
   openvts-live doctor
   ```

   在输出中确认 `virtual cables:`（使用 `openvts-live doctor --json` 时对应字段 `virtual_cables`）包含 `CABLE Input`。
2. 在桌面端设置页面或 `data/config.yaml` 中将音频输出设备设为 `CABLE Input`：

   ```yaml
   audio:
     output_device: "CABLE Input (VB-Audio Virtual Cable)"
     input_device: ""          # 主播物理麦克风名称（留空则使用系统默认输入）
     echo_cooldown_ms: 350     # TTS 播报结束后的防回声冷却时间（毫秒）
     barge_in_enabled: false   # 是否允许主播高音量强行打断 AI 播报
   ```

3. 在 OBS **来源（Sources）** 中添加 **`音频输入采集（Audio Input Capture）`**：
   - 重命名为 `AI-VTuber TTS`。
   - 设备选择 **`CABLE Output (VB-Audio Virtual Cable)`**。
4. 如需主播自己在耳机里听到 AI 声音：
   - 打开 OBS **混音器 → 齿轮图标 → 高级音频属性（Advanced Audio Properties）**。
   - 找到 `AI-VTuber TTS`，将 **音频监听（Audio Monitoring）** 设为 **`监听并输出（Monitor and Output）`**，并确认 OBS 全局监听设备指向你的耳机（**切勿指向扬声器**，以免外放回声串入麦克风）。

### 3. 防自听回声（EchoGate）调优建议

OpenVTS-Live 内置 `EchoGate` 在 TTS 播放期间及播放结束后自动抑制麦克风采集帧，防止 AI 听到自己的声音后反复自问自答：

| 参数 | 默认值 | 调优建议 |
| --- | --- | --- |
| `audio.echo_cooldown_ms` | `350` ms | 耳机环境保持 `250–350` ms；使用半开放式耳机或有明显房间混响时可调至 `500–800` ms。 |
| `audio.barge_in_enabled` | `false` | 仅建议在佩戴封闭式耳机且麦克风信噪比高时开启。开启后可在 AI 播报时高声打断（默认保留 `600` ms hangover 保持窗口，防止断句抖动）。 |

**避免麦克风回路（Audio Loop）的 3 条铁律**：
- 绝不要把 `CABLE Output` 设为 OpenVTS-Live 的 `input_device`（否则 TTS 会直接喂给 STT 形成死循环）。
- 在 VB-Cable 路径中不要勾选 Windows 声音面板的「侦听此设备」到物理音箱。
- 直播时优先佩戴耳机，并将主播物理麦克风独立作为另一条 OBS 音轨。

## 三、OBS 透明字幕（Browser Source）

OpenVTS-Live 提供两种零依赖、纯离线可用的透明背景字幕接入方式，两者底层均连接到本地字幕 WebSocket（默认 `ws://127.0.0.1:8765`）。

### 方式一：直接使用本地 Web 服务 URL（推荐）

1. 启动本地 Web 调试台（同时内置字幕路由）：

   ```bash
   openvts-live web
   ```

   如需自定义端口：

   ```bash
   openvts-live web --host 127.0.0.1 --port 8766 --subtitle-port 8765
   ```

2. 在 OBS 来源栏点击 **`+` → 浏览器（Browser）**：
   - **URL**：`http://127.0.0.1:8766/obs-subtitle`
   - **宽度（Width）**：`1280`（可根据画布按需调整）
   - **高度（Height）**：`220`
   - 如需微调字号与最大宽度，可在 URL 后附加查询参数，例如：`http://127.0.0.1:8766/obs-subtitle?font_size=36&max_width=900`
   - 保持默认透明背景，**无需**额外添加色度键滤镜。

> 调试小技巧：同时可以在浏览器打开 `http://127.0.0.1:8766/` 进入本地 Web 调试台，一键测试表情（`neutral`、`happy`、`surprised`、`shy`、`angry`）、动作（`nod`、`shake`、`sway_lr`、`bounce_ud`）、TTS 播报与模拟弹幕。

### 方式二：导出独立静态 HTML 文件

如果你只运行 `openvts-live mcp` 或桌面端而不启动 `openvts-live web`，可以直接导出单文件 HTML：

```bash
openvts-live subtitle-html --output subtitle.html --host 127.0.0.1 --port 8765
```

1. 在 OBS 来源栏点击 **`+` → 浏览器（Browser）**。
2. 勾选 **`本地文件（Local file）`**，选择刚才导出的 `subtitle.html`。
3. 设置宽度 `1280`、高度 `220`。
4. 启动 OpenVTS-Live 后，页面会自动连接 `ws://127.0.0.1:8765` 并实时显示字幕；若重启服务，浏览器源会自动重连。

## 四、故障排查清单（Troubleshooting）

### 1. 一键环境自检：`openvts-live doctor`

遇到问题先执行：

```bash
openvts-live doctor
# 若要输出结构化 JSON 供排查
openvts-live doctor --json
```

重点检查：
- Python 版本是否为 `3.11+`。
- `PySide6`、`sherpa-onnx`、`sounddevice`、`websockets`、`mcp` 是否已安装。
- `vts` 端口 `127.0.0.1:8001` 是否显示 `reachable`。
- 文本输出 `virtual cables:`（JSON 字段 `virtual_cables`）是否检测到 `CABLE Input`。
- `tts` 与 `stt` 模型是否就绪（未下载本地模型时，TTS 会回退为内置测试发声，不影响链路验证）。

### 2. 常见端口冲突

| 服务 | 默认地址 | 说明 |
| --- | --- | --- |
| VTube Studio Public API | `127.0.0.1:8001` | 由 VTube Studio 监听，确认无其他工具占用。 |
| 字幕 WebSocket 广播 | `127.0.0.1:8765` | 由 `audio.subtitle_port` 控制。 |
| MCP Streamable HTTP | `127.0.0.1:8765/mcp` | 与字幕 WS 默认端口相同！同时启用 HTTP 模式与字幕时，请显式指定不同端口，例如 `openvts-live mcp --transport http --port 8767`（或加上 `--no-subtitles`）。 |
| Web 调试台 & `/obs-subtitle` | `127.0.0.1:8766` | 若 `8766` 被占用，可传入 `--port 8768` 切换。 |

### 3. 回声与自激现象

- **现象**：AI 说完一句话后立刻再次触发自身语音识别并回复。
- **排查**：
  1. 确认 `data/config.yaml` 中 `audio.input_device` 指向物理麦克风而非 `CABLE Output`。
  2. 确认耳机未开启外放；若存在明显混响，将 `audio.echo_cooldown_ms` 提高到 `500–800`。
  3. 临时将 `audio.barge_in_enabled` 设为 `false`，排除打断误触发。

### 4. OBS 中立绘不透明或字幕空白

- **立绘出现黑底 / 绿底**：确认 VTube Studio 已切换为透明背景，且 OBS Spout2 `Composite mode` 未选错，或 Game Capture 已勾选 `Allow Transparency`。
- **字幕无显示**：
  1. 确认 `audio.subtitle_enabled` 为 `true` 且运行命令未传 `--no-subtitles`。
  2. 确认字幕页连接的 WS 端口与运行端 `--subtitle-port` / `audio.subtitle_port` 一致。
  3. 若在 `mcp --transport http` 模式下看到字幕未启动日志，请将 MCP `--port` 改为 `8767` 以避开 `8765` 端口冲突。
  4. 在 OBS 中右键浏览器源 → **刷新（Refresh）**，并在 **互动（Interact）** 窗口检查连接状态。

### 5. 音频完全无声

- 确认 OpenVTS-Live 输出设备设置为 **`CABLE Input`**，而 OBS 音频输入采集设置为 **`CABLE Output`**（不要选反）。
- 查看 OBS 混音器中 `AI-VTuber TTS` 音量条在 `tts_speak` 时是否跳动；若跳动但耳机听不到，请检查 OBS **音频监听** 设置是否设为 `监听并输出` 且监听设备为你的耳机。
