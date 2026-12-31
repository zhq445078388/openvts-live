# OpenVTS-Live 语音架构与接入决策

> 这是供隔离开发环境读取的设计快照。后续决策以[上层权威任务书](../../../../.agents/knowledge/tasks/voice-gpt-task.md)及[架构](../../../../.agents/knowledge/tasks/voice-gpt-architecture.md)为准。

[任务书与验证状态](voice-gpt-task.md) · [原有历史设计](voice-design-architecture.md)

## 本轮目标

捏声决定主播用哪条声线。直播时，每句话只交给所选档位的引擎生成。高档和超高档使用捏好的声线作为条件，无需先用 GPT 朗读一遍。

```mermaid
flowchart TD
    A[授权音轨与权重] --> B[GPT-SoVITS v2ProPlus 唯一捏声]
    B --> C[试听确认并保存声线]
    I[麦克风语音识别或弹幕] --> L[直播调度与大模型回复]
    L --> T[分段文本]
    D[直接念出] --> T
    C --> F[混合声线特征 ge_mix]
    C --> W[24 kHz 参考音和对应文本]
    F --> G
    W --> H
    W --> X
    T --> R{选择档位}
    R --> G[标准 CPU 或中档 GPU · GPT 直出]
    R --> H[高档 · CosyVoice3]
    R --> X[超高档 · IndexTTS 2.5]
    G --> P[可打断的音频播放]
    H --> P
    X --> P
    P --> O[耳机或虚拟声卡至 OBS]
    P --> V[口型同步至 VTube Studio]
```

## 引擎边界

设计决定在定稿时保留两种数据。标准和中档直接用混合特征生成新语音。高档和超高档读取参考音及其文本。轨道、权重或特征模型改变时要避免复用旧特征。缺少 GPT 模型时提示需要安装，GPU 不可用时明确显示是否改用 GPT CPU 以及原因。以上仍待实现和真机验证。

| 功能 | 迁入的原生版 | 0.7.8 当前状态与验证重点 |
|---|---|---|
| 捏声 | 原 MeloTTS 与 OpenVoice V2（0.7.8 已移除 `vendor/voice-mixer`） | 仅 GPT-SoVITS v2ProPlus（仅中/英文，日语暂不开放）。追溯 A、B 等权混合样本和实际参数，验证更改权重会影响结果 |
| 标准 | 原 MOSS-TTS-Nano CPU | GPT-SoVITS v2ProPlus CPU FP32 直出，验证长短句、首块延迟和连续播放 |
| 中档 | 原 MOSS-TTS-Nano GPU | GPT-SoVITS v2ProPlus GPU FP32 优先（显式 CPU 回退），验证实际执行设备与耗时 |
| 高档 | CosyVoice3 | 保持中/英原生推理（移除 OpenVoice V2 依赖），验证共用声线、情绪和中断恢复 |
| 超高档 | IndexTTS 2.5 | 保持中/英原生推理，核对声线一致性和中断后首块时间 |

## 实现与验收边界

旧版试验先排除零权重轨道并拒绝全零输入，按归一化权重混合特征。定稿 A∶B 为 1∶1，固定种子 42，原始 32 kHz 音频用 3/4 比例重采样至 24 kHz，未额外增益。原试听句为「大家好，欢迎来到今天的直播间。」。这是复现基准，尚未在本次产品中验证。旧 MOSS 的 DirectML 运行结果不能证明 GPT 支持同一后端。

- 声线资产需保留原始素材。验证旧声线可读、预览与保存一致、重启可复用。参考音、转写和引擎缓存的具体格式待设计核实。旧引擎专用缓存不能直接当成 GPT 特征。
- 直播入口为 [LiveSessionOrchestrator](../src/openvts_live/runtime/orchestrator.py)。[create_tts_engine](../src/openvts_live/tts/factory.py) 负责选择引擎，[TTSService](../src/openvts_live/tts/service.py) 管理合成请求，[播放模块](../src/openvts_live/tts/playback.py) 负责音频输出。
- 标准和中档要能证明最终音频来自 GPT。缺少模型、GPU 不可用或发生降档时应明确提示，记录实际设备和原因。保留本地原生推理，不新增 HTTP 推理服务。
- 固定试听句为「等会儿，谁说我把杯子拿走了？」。使用相同定稿声线，标注引擎直出或直播录取、采样率和后处理。记录首块时间、总耗时、音频长度和停顿，再听「等会儿」的咬字与句尾。另测长句、打断和下一句恢复。未经实机验证的设备单列。
