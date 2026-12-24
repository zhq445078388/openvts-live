# OpenVTS-Live 语音合成文本输入协议、解析与流式分片对接文档

> **版本基线**：`v0.2.3`（2026-12-24）  
> **定位说明**：对外统一采用**完整高端表现力方案**（不再区分「极速版 / 简版」两套协议）。外部调用方只需遵循本文档的一套统一接口与富文本标记协议，即可获得句内韵律控制、流式低延迟播报、表情动作帧级同步和纯净字幕剥离。

---

## 一、整体链路总览

```mermaid
flowchart TD
    A["调用方输入\ntts_speak(text, emotion, voice, speed, speech_style, interrupt, wait_done)"] --> B["parse_rich_text(text)\n容错样式栈解析"]
    B --> C["split_segments_into_chunks(segments)\n先解析、再按 6 / 16 / 4 阈值切块（不切断标签）"]
    B --> S["strip_rich_text(text)\n输出纯净字幕与记忆文本（零标签泄露）"]

    C --> P["后台生产者 Task\n逐片调用 synthesizer"]
    P --> Q["asyncio.Queue(maxsize=1)\n最多预合成 1 片 + _CHUNK_CANCELLED 防死锁哨兵"]
    Q --> D["前台消费者主循环"]

    subgraph 片内合成["单分片合成流程"]
        P1["纯文本片：normalize_spoken_text → 底层 synthesize_async → 可选口型风格 DSP"]
        P2["富文本片（两遍合成）：\nPass 1 合成 text 段锁定真实采样率\nPass 2 切静音 + DSP + 停顿/笑声 + 15ms cos/sin 交叉淡化 + 软限幅"]
    end

    D --> E["首片锁定 stable_est_total_dur 推 subtitle_start\n后续按字符占比推 subtitle_progress"]
    D --> F["AudioPlayer.play(on_playback_start=启动 TimedStageCue 定时器)"]
    F --> G["20ms RMS 口型包络驱动 VTS + 表情/动作帧级同步"]
```

---

## 二、外层调用协议

### 1. 主入口：`tts_speak`（MCP / `TTSService.speak`）

| 参数 | 类型 / 约束 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `text` | `str`（必填，去空白后非空） | — | 纯文本或包含句内富文本标记的台词 |
| `emotion` | `str \| None` | `None` | 整句基准情绪（会被句内 `<情绪=...>` 覆盖） |
| `voice` | `str \| None` | `None` | 指定音色包 ID 或名称；省略则使用当前人设绑定音色 |
| `speed` | `float` `[0.5, 2.0]` | `1.0` | 整句基准语速倍率 |
| `speech_style` | `"normal" \| "tongue_out" \| "cheek_puff"` | `"normal"` | 整句发音口型风格 |
| `interrupt` | `bool` | `False` | `True` 时先执行 `stop(fade_ms=80)` 打断当前播放并清空队列 |
| `wait_done` | `bool` | `False` | `False` 立即入队并返回；`True` 等待整句播放完成或被打断 |

### 2. 返回值约定

- **入队成功（`wait_done=False`）**：
  ```json
  {
    "ok": true,
    "utterance_id": "utt_a1b2c3d4",
    "queued": true,
    "queue_size": 1,
    "text": "...",
    "emotion": null,
    "voice": null,
    "speed": 1.0,
    "speech_style": "normal",
    "interrupt": false,
    "wait_done": false
  }
  ```
- **空文本**：
  ```json
  {
    "ok": false,
    "error": "Empty text",
    "utterance_id": null,
    "queued": false,
    "queue_size": 0
  }
  ```
- **播放完成 / 打断 / 错误（`wait_done=True`）**：包含 `completed`、`interrupted`、`status`（如 `"interrupted"` / `"closed"` / `"error"` / `"model_missing"`）及实际 `engine_name`、`voice`。

### 3. 配套控制接口

- `stop(fade_ms=120)`：自增 `_generation`、清空待播队列、取消后台生产者、向片队列塞入 `_CHUNK_CANCELLED` 哨兵、取消已排队的 stage cue 定时器、淡出停止音频、清空口型与字幕（发送 `subtitle_clear`）。
- `get_status()`：返回 `speaking`、`voice_state`（`"idle" | "synthesizing" | "speaking"`）、`queue_size`、`current_utterance_id`、`last_engine`、`subtitle_clients` 等实时状态。

---

## 三、句内富文本协议（完整字典）

专为低 LLM Token 开销设计，中英文别名全兼容，单个开标签内用 `|` 组合多个属性，用 `</>` 或具名标签（如 `</音量>`、`</speed>`）闭合：

```text
<音量=3|速度=1.2>你好</><停顿=0.5/>我叫<速度=0.5>小</><音量=2|情绪=强调>云！</>
```

### 1. 包裹式样式属性

| 规范字段 | 支持的别名 | 取值范围 / 选项 | 默认 / 说明 |
| --- | --- | --- | --- |
| `volume` | `音量` / `响度` / `vol` / `volume` | `0.2 – 3.0` | 标记 `volume_explicit=True`，不再与情绪音量乘数叠加 |
| `speed` | `速度` / `语速` / `rate` / `speed` | `0.5 – 2.0` | 与基准语速及情绪语速相乘，再钳制到 `[0.5, 2.0]` |
| `pitch` | `音调` / `音高` / `声调` / `pitch` | `-4.0 – +4.0`（半音） | 叠加人设移调与情绪音高偏移，总范围钳制在 `[-6.0, +6.0]` |
| `emotion` | `情绪` / `情感` / `emo` / `emotion` | 见下表 | 同时影响韵律参数，并在进入该区间时自动发出 VTS 表情 cue |
| `style` | `语气` / `口吻` / `style` | 见下表 | 标记 `style_explicit=True`，例如 `<语气=正常>` 可覆盖外层风格 |
| `stress` | `重音` / `强调` / `stress` / `emphasis` | 布尔（`1/true/yes/on/是/强/开`）或裸写 `<强调>` | 对该段施加能量/重音增强 |
| `drawl` | `拖音` / `拉长` / `drawl` / `stretch` | `1.0 – 1.8` 或布尔（默认 `1.35`）或裸写 `<拖音>` | 降低该段语速以拉长音节 |

**`emotion` 枚举及韵律映射**：

| 标签值（含常用别名） | 规范名 | 音量倍率 | 语速倍率 | 音高偏移（半音） | 重音 | 自动联动 VTS 表情（强度） |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| `正常 / 平静 / neutral` | `neutral` | `1.00` | `1.00` | `0.0` | — | 无 |
| `开心 / 高兴 / 愉快 / 微笑 / happy / smile` | `happy` | `1.08` | `1.05` | `+0.7` | — | `happy` (`0.78`) |
| `活泼 / 兴奋 / 激动 / 元气 / excited` | `excited` | `1.18` | `1.12` | `+1.1` | — | `happy` (`0.92`) |
| `温柔 / 轻柔 / 体贴 / gentle` | `gentle` | `0.90` | `0.93` | `-0.2` | — | `smile` (`0.60`) |
| `委屈 / 难过 / 伤心 / 失落 / sad` | `sad` | `0.85` | `0.88` | `-0.8` | — | `sad` (`0.75`) |
| `惊讶 / 吃惊 / 震惊 / surprised` | `surprised` | `1.15` | `1.08` | `+1.4` | ✓ | `surprised` (`0.85`) |
| `生气 / 愤怒 / 不满 / angry` | `angry` | `1.22` | `1.06` | `+0.3` | ✓ | `angry` (`0.82`) |
| `害羞 / 羞涩 / 不好意思 / shy` | `shy` | `0.86` | `0.94` | `+0.5` | — | `shy` (`0.75`) |
| `强调 / 认真 / emphasis` | `emphasis` | `1.15` | `0.94` | `+0.4` | ✓ | 无 |
| `撒娇 / 调皮 / 俏皮 / playful` | `playful` | `1.06` | `1.05` | `+0.9` | — | `smile` (`0.72`) |
| `思考 / thinking` | `thinking` | `0.96` | `0.95` | `0.0` | — | `thinking` (`0.70`) |

**`style` 枚举**：
- `正常 / normal`（无损直通）
- `吐舌 / 吐舌含糊 / 大舌头 / tongue_out`（柔化齿音、轻微漏风气声，保留明亮元音）
- `鼓嘴 / 鼓腮 / 鼓腮闷声 / cheek_puff`（低通闷声 + 260–550 Hz 口腔共鸣）
- `气声 / 轻喘 / breathy`
- `悄悄话 / 耳语 / 低语 / whisper`

### 2. 自闭合事件标签（`<.../>`）

| 类别 | 写法示例 | 参数与默认行为 |
| --- | --- | --- |
| **停顿** | `<停顿=0.5/>`、`<暂停=300ms/>`、`<pause=0.8/>`、`<break=1秒/>` | 支持 `s / ms / 秒`，钳制 `[0.0, 3.0]` 秒 |
| **VTS 表情** | `<表情=开心/>`、`<表情=惊讶:0.9/>`、`<emo=shy:0.6/>` | 支持 `:强度`（`0.0–1.0`，默认 `0.8`）；`duration=None` 自动走人设默认时长 |
| **VTS 动作** | `<动作=歪头/>`、`<action=wink:0.9/>` | 支持 `nod/shake_head/tilt_head/sway_lr/bounce_ud/shiver/surprise_jump/tongue_out/pout/cheek_puff/silly_face/wink` 及其常用中文别名 |
| **副语言音效** | `<笑/>`、`<大笑/>`、`<轻笑/>`、`<笑哭/>`、`<叹气/>`、`<吸气/>`、`<哼/>` | 纯 NumPy 合成温和音效；`laugh`/`chuckle` 自动附带 `HAPPY (0.75, 1.2s)`，`sigh` 自动附带 `SAD (0.45, 1.5s)` |

---

## 四、解析、规范化与容错规则

1. **快路径**：文本不含 `<...>`（单标签长度上限 160 字符、不含换行）直接跳过富文本解析，按单段处理。
2. **样式栈状态机**：
   - 使用 `stack: list[RichTextStyle]` 支持嵌套作用域；
   - `</>` 或已知闭合名弹栈，多余闭合标签直接忽略；未闭合标签在句尾自动闭合；
   - 扁平输出仅含 4 种 `RichTextSegment.kind`：`text` / `pause` / `cue` / `paralinguistic`；相邻同样式 `text` 自动合并。
3. **防 LLM 幻觉与误伤保护**：
   - 畸形已知自闭合标签（如 `<停顿/>`、`<停顿=bad/>`、`<音量=2/>`）与英文幻觉动作标签（匹配 `^[a-zA-Z][a-zA-Z0-9_ -]{1,32}$`）**静默剥离，不朗读**；
   - 非标记尖括号（如数学表达式 `1 < 2 and 3 > 2`、未知 `<foo>`、`<未知/>`）**原样保留为朗读文本**。
4. **文本规范化（`normalize_spoken_text`）**：
   - 去除残留 Markdown（`#`、`**`、`__`、`` ` ``）与舞台提示（`*歪头*`、`（笑）`）；
   - 保护小数点（如 `3.14`）后，将中文相邻半角标点转为全角标点，折叠重复标点与多余空格。
5. **字幕与记忆安全**：
   - 展示到 OBS / 应用内字幕、写入短期记忆时，统一调用 `strip_rich_text(text)`，确保绝不泄露原始标记标签。

---

## 五、分片与流式调度方案

### 1. 先解析、再分片（零切断标签风险）

分片函数 `split_segments_into_chunks()` 直接作用于解析后的 `list[RichTextSegment]`，因此**绝不会从 `<...>` 中间切开**，且跨片完整保留每一段的 `RichTextStyle`。

| 分片参数 | 默认值 | 设计目的 |
| --- | ---: | --- |
| `first_clause_min_chars` | **`6` 字** | 首片遇逗号（`，,、`）满 6 字且后方剩余 ≥ `min_tail_chars` 即刻切出，压低首句开声延迟（TTFA） |
| `soft_split_min_chars` | **`16` 字** | 后续长句遇逗号满 16 字切出，让后台预合成跑在播放前面，避免句间断档 |
| `min_tail_chars` | **`4` 字** | 后方剩余不足 4 字不单独切分，防止结尾出现碎短音频 |

- 强句末符号（`。！？!?；;…\n`）只要当前片 ≥ `1` 字且后方 ≥ `min_tail_chars` 立即切分，并吞并连续标点与后引号/右括号；
- 末尾若只剩停顿或表情/动作 cue，自动挂回上一个可播放分片，避免产生空播放块。

### 2. 生产者-消费者流式并发

- **队列深度**：`asyncio.Queue(maxsize=1)` —— 播放当前片的同时，后台最多只预合成下一片（既保证无缝衔接，又避免打断时浪费算力）。
- **防死锁打断**：`stop()` 时自增 `_generation`、取消 `_synth_task`，并向 `_active_chunk_queue` 写入 `_CHUNK_CANCELLED` 哨兵（若队列已满先 `get_nowait()` 腾位再塞入），确保消费者绝不永久挂起。
- **字幕时长防跳变**：仅在第 0 片发出 `subtitle_start` 时按 `chunk0_dur * (total_chars / chunk0_chars)` 锁定 `stable_est_total_dur`；后续分片按字符累计进度发送 `subtitle_progress`；途中出错或被打断则发送 `subtitle_clear`。
- **异常兜底拒播**：非 headless 模式下，如果引擎返回 `engine_name == "synthetic-fallback"`（离线蜂鸣兜底），直接拒播并返回 `status="model_missing"` 或 `"error"`。

---

## 六、片内两遍合成、交叉淡化与帧级同步

当分片包含富文本标记时，调用 `synthesize_rich_text_segments_async()` 执行**两遍处理**：

1. **第一遍（合成 + 探测真实采样率）**：
   - 依次对每个 `text` 段调用 `synthesizer.synthesize_async(spoken, voice_profile=..., voice_id=..., speed=..., pitch_shift=..., [emotion=...])`；
   - 以首个非零 `sample_rate` 作为整片真实采样率（保证句首的停顿、笑声、叹气不会因采样率猜错而变调或错位）。
2. **第二遍（DSP + 拼接 + 计算精准 cue 偏移）**：
   - 语音段先切首尾静音（`threshold=0.008`, `margin_ms=20.0`），再依次应用扩展口型风格 DSP、重音增强（`stress`）、音量缩放；
   - 相邻两段语音之间执行 **`15 ms` raised-cosine（`cos/sin`）交叉淡化**，按扣除重叠后的 `cumulative_samples` 计算每条 `TimedStageCue.offset_sec`；
   - 整片最后经过软限幅器（`threshold=0.85, ceiling=0.98`）；
   - 所有 `TimedStageCue` 偏移钳制在 `[0, duration_sec]` 内，并在 `AudioPlayer.play()` 真正开始发声的 `on_playback_start` 回调里按 `offset_sec` 启动定时任务，实现声音与表情/动作精确同步。

---

## 七、底层语音合成引擎对接契约

如果想把新的或第三方的语音合成引擎接入本管线，只需实现以下鸭子类型协议（定义于 `src/openvts_live/tts/service.py` 与 `engine.py`）：

```python
from dataclasses import dataclass
from typing import Any, Protocol
import numpy as np

@dataclass
class SynthesizedAudio:
    samples: np.ndarray            # 1D mono float32 PCM，范围建议 [-1.0, 1.0]
    sample_rate: int = 24000       # 实际输出采样率（如 24000 / 48000）
    duration_sec: float = 0.0      # 时长（秒）
    voice_id: str = ""             # 实际使用的音色 ID
    text: str = ""                 # 合成文本
    engine_name: str = ""          # 引擎标识（不可返回 "synthetic-fallback" 除非模型不可用）
    blend_applied: bool = False
    blend_fallback_reason: str = ""
    synthesis_mode_detail: str = ""

class TTSSynthesizer(Protocol):
    async def synthesize_async(
        self,
        text: str,
        *,
        voice_profile: Any | None = None,
        voice_id: str | None = None,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        # 可选：若签名支持 emotion 或 **kwargs，管线会自动透传句内/整句情绪名
        emotion: str | None = None,
    ) -> SynthesizedAudio:
        ...
```

### 对接 Checklist
1. **自动探测 `emotion`**：管线通过 `inspect.signature(synthesize_async)` 自动判断是否支持 `emotion` 参数；支持则每段自动透传，不支持则只传通用参数。
2. **建议实现 `is_real_model_ready() -> bool`**：用于 `synthetic-fallback` 拒播时区分「未下载模型（`model_missing`）」与「合成报错（`error`）」。
3. **语速只乘一次**：若引擎内部带有全局 `speed_multiplier`，请确保调用方传入的 `speed` 与引擎内部倍率约定清晰，避免多层包装导致重复相乘。
4. **线程安全**：流式生产者可能在后台任务连续调用 `synthesize_async`，底层 C++/ONNX 推理对象建议用锁保护或放到独立执行器里，防止阻塞事件循环。
5. **非静音保证与防 NaN**：输出 `samples` 必须为有限 `float32` 数组（不含 `NaN/Inf`），以免下游 DSP 或口型包络异常。

---

*本文档依据 OpenVTS-Live `v0.2.3` 实现编写，相关核心模块：`tts/rich_text.py`、`tts/service.py`、`tts/engine.py`、`tts/speech_style.py`、`mcp_server/server.py`、`mcp_server/tool_docs.py`。*
