# 语音引擎安装与故障排查

NakaLive（原 OpenVTS-Live）的四档语音共用安装目录下的同一套隔离存储。安装和修复只写入当前安装的 `data\`，不会修改系统环境变量，也不会把缓存写回系统盘。

> **0.7.8 当前架构说明（以本段为准）**
>
> - **移除 `vendor/voice-mixer` 与 OpenVoice V2、仅开放中/英文**：0.7.8 已物理移除未获再分发授权的 `vendor/voice-mixer` 及旧版 OpenVoice V2 / MeloTTS 运行时安装逻辑（旧 `bootstrap_voicelab.ps1` 仅保留无破坏性的退役提示与历史迁移保护）。四档语音仅支持 **中文（ZH）与英文（EN）**，**日语语音暂不开放**（旧版 `JP` 配置与历史用户声音只读保留且显式提示暂不支持，绝不静默按中文合成）。
> - **唯一捏声与标准/中档直出**：**GPT-SoVITS v2ProPlus**（1∶1 多轨特征、标准档 `low` 为 **CPU FP32**，中档 `medium` 为 **GPU FP32**；经独立常驻子进程与二进制匿名管道通信，无监听端口）。
> - **高档 / 超高档原生保留**：高档（`high`）为 **Fun-CosyVoice3-0.5B-2512** 量化版，超高档（`xhigh`）为 **IndexTTS 2.5 Q8_0**，二者均直接使用已定稿的 24 kHz 中性参考 WAV 与文本进行原生推理，失败回退仅选择已就绪的受支持中/英引擎或返回明确错误。旧声线包保持只读兼容。
> - **仅 Lite 在线小包与差异更新**：0.7.8 仅发布 Lite 在线小包（不含 `runtime/python` 与任何模型权重）；已有运行环境升级时执行差异更新，已校验通过的模型权重不重复下载。
> - **随机试听与按声线保存实际种子**：新声线首次试听随机抽取实际整数 `seed`（支持 `seed=0`），主动点击「换一种读法」才重抽；「重听」直接复用原音不重抽；可通过「已听候选」下拉找回并切回此前成功的候选。保存声线包时会持久化当前选中的成功候选（`gpt_sovits_audition`：实际 `seed`、采样参数、参考音与文本），重启及便携导出/导入后仍沿用同一 `seed` 直出。多轨编辑/权重/降噪/音域变更会立即失效旧候选，晚到/失败/取消请求不会覆盖当前已选版本。
> - **降噪与原始素材策略**：当 `denoise=False` 且 `file_paths` 为空但 `original_file_paths` 存在时，自动回退使用原音；当 `denoise=True` 且降噪干声尚未生成时，显式报错拒绝静默绕过降噪。
> - **来源可配、完整性校验与许可边界**：GPT-SoVITS v2ProPlus 支持通过配置/`OPENVTS_GPT_SOVITS_*` 切换 `model_dir`、`offline_dir`、`code_dir`、`python_exe`、`pydeps_dir` 及镜像/源地址，并强制执行文件大小与 SHA-256 校验（摘要不符即停止，缺失清晰报错，支持断点续传一致性）。权重许可尚未完全厘清，发布包**不随包打包或再分发** GPT-SoVITS 权重；实测 FP16 实验结果不可代证当前产品 FP32 路径。

## 档位与显卡要求（0.7.8 四档中/英文）

- 标准档（`low`）：**GPT-SoVITS v2ProPlus（CPU FP32）**，所有电脑均可运行，通过独立常驻子进程与二进制匿名管道通信，支持中/英文语音合成与多轨捏声；不支持原生情感、情绪强度或笑声/吸气标签。
- 中档（`medium`）：**GPT-SoVITS v2ProPlus（GPU FP32 优先）**，自动探测 NVIDIA CUDA / AMD ROCm 独显加速；无可用 GPU 时显式提示并回退到 GPT-SoVITS CPU FP32（不冒充 GPU 就绪）。
- 高档（`high`）：**Fun-CosyVoice3-0.5B-2512 量化 GGUF** + 独立 GGML 后端，经**独立常驻 `cosyvoice.dll` 子进程 + 二进制匿名管道**通信（无 HTTP/SSE、无 Web Server、无监听端口），动态选择独显 Vulkan（支持 CPU 回退），支持原生情感、强度、笑声/吸气与流式播放；仅支持中/英文，缺件或失败时仅回退至已就绪的受支持引擎（如 GPT-SoVITS）或明确报错。
- 超高档（`xhigh`）：本地 **IndexTTS 2.5 Q8_0（`audio.cpp` 官方 C API `lib-` 包 `audiocpp.dll`）**，经**独立常驻子进程 + 二进制匿名管道**通信（无 HTTP/SSE、无 Web Server、无监听端口），输出 22050 Hz 单声道 WAV，支持情绪向量/强度、宿主切句段级流式与 `audiocpp_cancel_session` 段内真实打断（取消后重建 session，模型保持常驻），直接保留 24 kHz 原始参考直传；默认 CPU 后端（中文已实测），按能力门禁可选 Vulkan（AMD R9700 实测 RTF 0.324，其余显卡标为待验证/候选）；不支持原生轻笑/呼吸标签（`<轻笑/>` 仅作表情，`<吸气/>` 丢弃），英文未单独实测、日语暂不开放。
- 统一捏声与定稿：四档共用同一份 GPT-SoVITS v2ProPlus 定稿参考 WAV、精确文案及全部原始素材/干声/滑块权重/目标音域；切换档位只切换实时合成引擎。定稿保存后，已安装的引擎会按需缓存专属特征；未安装引擎延后补建，不强制下载。

界面与启动器环境管理会根据当前所选档位路由到对应受支持引擎安装（不再调用旧 `bootstrap_voicelab.ps1` / OpenVoice）；被硬件限制或未验证的后端不会误报就绪。标准档始终可以在 CPU 上使用。

## 超高档（`xhigh`）：IndexTTS 2.5 Q8_0 安装、离线导入、许可与边界

- **许可声明与默认不打包**：OpenVTS-Live 发布包默认**不打包、不分发**任何受限模型权重。首次在界面下载或从本地目录导入 IndexTTS 2.5 权重前，须阅读并显式勾选确认 **bilibili 模型使用许可协议**（非 OSI 开源协议：MAU > 1 亿或上一自然年收入 > 1 亿元人民币须单独申请商业许可；不得将模型输出用于训练或改进其他商业 AI 模型；衍生发布须声明与 bilibili 无背书关系；适用中国法律与上海仲裁）。配套 `audio.cpp` 便携运行时采用 Apache-2.0 协议。
- **默认资产与完整性校验**：模型文件 `index-tts2_5-q8_0.gguf`（默认大小 `3,502,960,096` 字节，约 3.26 GiB，SHA-256 `d1ab7b5c3f5ecf2bcd285753be76c7290b0a54939a76b7c39e8f886f80cf6b5c`）与 `audio.cpp` `v0.9.10-preview` **C API `lib-` 运行时**（CPU `audio-v0.9.10-preview-lib-windows-x64-cpu-portable.zip` 约 19.8 MiB；可选 Vulkan `audio-v0.9.10-preview-lib-windows-x64-vulkan-portable.zip` 约 36.3 MiB；不含 Web Server）统一落在 `<runtime_dir>\indextts25\`。安装与导入默认执行文件大小与 SHA-256 校验。
- **可配置下载源与镜像**：支持通过环境变量或设置覆盖模型与运行时来源：`OPENVTS_INDEXTTS25_BACKEND`（`cpu` / `vulkan`，默认 `cpu`）、`OPENVTS_INDEXTTS25_OFFLINE_DIR`、`OPENVTS_INDEXTTS25_MODEL_URL`、`OPENVTS_INDEXTTS25_MODEL_SHA256`、`OPENVTS_INDEXTTS25_MODEL_SIZE_BYTES`、`OPENVTS_INDEXTTS25_RUNTIME_URL`、`OPENVTS_INDEXTTS25_RUNTIME_SHA256`、`OPENVTS_INDEXTTS25_VULKAN_RUNTIME_URL`、`OPENVTS_INDEXTTS25_VULKAN_RUNTIME_SHA256`、`OPENVTS_INDEXTTS25_ALLOW_HTTP`、`OPENVTS_INDEXTTS25_VERIFY_HASHES`，并沿用 `HF_ENDPOINT`、`OPENVTS_GITHUB_MIRROR` 与 `OPENVTS_MIRROR_MODE`。
- **离线目录导入与失败回滚**：可在安装弹窗指定本地离线目录或设置 `OPENVTS_INDEXTTS25_OFFLINE_DIR`，经大小/哈希校验后导入私有运行目录，全程不触发外网下载。下载、解压或校验失败以及用户取消时，暂存文件会被清理并自动回滚到先前可用状态，绝不损坏已有可用安装。
- **`libsoxr` 与原始 24 kHz 参考保留**：`audio.cpp` 通过 `LoadLibraryA("soxr.dll"/"libsoxr.dll")` 加载重采样库，因此原生 Worker 会把私有 `dll_dir` 注入子进程 `PATH`（不改全局 `PATH`）。实测放入 MSVC17 x64 `soxr.dll`（LGPL-2.1-or-later，`ShiftMediaProject/soxr 0.1.3-2`）后，24 kHz 原始参考直传**零 `libsoxr` 回退告警**。缺失 `soxr.dll` 时引擎改为**保留原始参考采样率直传并显式告警**（不再静默降采样到 16 kHz，因实测 16 kHz 仍会触发 2 次上采样至 22050 Hz 的线性回退并改变韵律）；静态 PE 校验未执行真实加载前仍标 `unverified`。
- **CPU / Vulkan 实测边界**：CPU 后端中文已验证（约 20–30 秒/句，22050 Hz 单声道 WAV）；Vulkan 仅在 AMD R9700 完成冒烟验证（约 9 秒），其他显卡保持 `unverified`/候选提示；英文与日文未单独实测；流式输出为段级而非 token 级；无原生轻笑/呼吸标签。
- **旧预设只读兼容**：旧声线预设目录中的 `originals/`、`effective/` 以及历史 `frozen_profiles` / `icl_anchor` 保持只读保留，不删除、不覆写；切换至 `xhigh` 时直接复用原始或有效参考音频进行克隆。
- **私有依赖自检与修复**：UI 与 CLI 通过 `indextts25_runtime_status`、`diagnose_indextts25_private_deps` 与 `voice_env_guard` 统一核对私有运行目录、模型/运行时与依赖状态；缺失、降级或未验证时绝不显示就绪，并可按提示执行 `openvts-live doctor --repair-voice-env` 修复清单与私有目录状态。

## GPU 安装与重试

选择中档/高档时，安装器会先检查现有 PyTorch：

- 已安装且实际可用的 CUDA/ROCm PyTorch 和 `torchaudio` 会直接复用，离线维护不会重新下载。
- 已有 CPU 版 PyTorch 时，会强制替换为对应 GPU 版本，并在安装后重新探测实际后端；仅“pip 返回成功”不算完成。
- GPU 版本下载或验证失败时不会写入或保留错误的就绪标记，也不会静默回退成 CPU 并显示 GPU 已就绪；可以修正网络、驱动或 `OPENVTS_ROCM_ARCH` 后重试。
- 后续依赖安装固定使用当前 PyTorch/torchaudio 版本约束，避免被无关依赖解析覆盖成 CPU 版。

安装器保留 `OPENVTS_PIP_INDEX`、`OPENVTS_ROCM_INDEX`、`OPENVTS_ROCM_ARCH` 等自定义来源配置；镜像仍使用原有完整性校验。

## 下载来源选择与安装进度

- 创建声音、预设向导、独立声音库和设置页共用同一套语音安装 worker。未准备档位在试听前或试听后触发安装时，会先显示安装确认与来源选择，点击「开始下载」后才真正启动下载；已安装且就绪的档位直接试听，不额外弹出安装窗口。
- 来源可选「自动选择（沿用当前镜像设置）」「国内镜像」「海外官方」「自定义源」。初始镜像设置沿用 `data\runtime\launcher_prefs.json` 与 `OPENVTS_MIRROR_MODE`；自定义源可沿用已有 `OPENVTS_PIP_INDEX`、`OPENVTS_GITHUB_MIRROR`、`HF_ENDPOINT` 环境配置，也可在弹窗内填写 `https://` 地址并选择对应类型，实际通过 `-MirrorMode` 与子进程环境变量传给 PowerShell 安装器和超高档模型下载器。显式选择「国内镜像」或「海外官方」时只使用对应镜像并忽略旧的自定义源环境变量与旧模型就绪标记中的旧地址；「自动选择」保持原有兼容行为，继续沿用现有自定义源与镜像探测。选用的来源和安装器/下载器实际使用的来源都会脱敏显示（不显示用户名、密码或查询参数）；安装日志同样脱敏；原有 PyPI/ROCm/GitHub/HuggingFace 完整性校验、固定版本与 SHA-256 校验保持不变。
- 下载进度直接来自真实下载输出：进度框分别显示整包与当前文件的已下载字节、总大小、百分比和速度；无法取得整包总大小时明确标注「总大小未知」并使用忙碌条，不虚构比例；无法计算速度时显示阶段与已用时间。超高档模型下载还会按文件报告已完成字节、当前文件大小、速度与当前实际来源。
- 下载过程中可安全取消（结束子进程树并保留已下载缓存），对话框不会丢失当前编辑轨道；取消或失败后可直接更换来源并点击重试，新来源会重新传给下载端。已有安装任务运行时不会重叠启动第二个安装任务。
- 安装脚本继续兼容 Windows PowerShell 5.1 与 PowerShell 7；离线时复用已有共享缓存与就绪检查，不触发网络下载。

## 高档模型与依赖

高档安装的 CosyVoice2-0.5B、wetext 下载在 Windows PowerShell 5.1 和 PowerShell 7 下使用独立的临时 Python 脚本执行，避免命令行内嵌引号被 PowerShell 5.1 剥离；临时脚本在成功或失败后都会清理，路径包含中文和空格也可正常使用。

VoiceLab 与 CosyVoice2 安装统一固定兼容的 protobuf / Google API 依赖组合（`protobuf 4.25.x`、`googleapis-common-protos 1.75.0`、`google-api-core 2.30.0`、`proto-plus 1.28.2`），新装和已有环境修复都不会留下依赖冲突。

## 日志位置

- 试听与环境诊断（脱敏阶段耗时、设备、缓存、超时/取消/失败类型）：`data\logs\app.log`。试听失败时进度框会显示该路径，并提供「打开日志文件夹」入口；日志不会记录试听文本、录音名称或录音内容。
- 低/中/高档语音安装完整输出：`data\tts_runtime\install.log`（每次安装重写）。
- Python/PowerShell 脚本与设置页安装的脱敏汇总：`data\logs\launch.log`。
- Windows 原生启动器（`OpenVTS-Live.exe`）交互失败的独立报告：`data\logs\launcher-failure-*.log`。

主界面设置页和语音安装弹窗直接触发的高档安装不会生成 `launcher-failure-*.log`，这是入口不同，不是漏记。失败时界面会显示原因和日志路径；弹窗内可通过「打开日志文件夹」定位本次 `install.log` 或 `launch.log`。更多日志脱敏、轮转与打开规则见 [storage-management.md](storage-management.md)。

## 试听进度、阶段等待与取消

- 试听入口会打开响应式窗口模态进度框，显示当前真实阶段、已用时间、推理设备和缓存状态，并阻止重复点击或修改素材。阶段无法确定具体百分比时显示忙碌条，不虚构百分比。
- 超高档（IndexTTS 2.5）按阶段限制等待并在超时、取消或失败时清理子进程与临时音频，可由同一入口重试；默认 CPU 后端单句约需 20–30 秒，进度框如实显示当前后端（CPU / Vulkan）与阶段耗时。
- 标准档（GPT-SoVITS v2ProPlus · CPU）等待引擎或共享语音任务时可取消，排队上限 120 秒、合成等待上限 180 秒；原生推理无法立即停止时会显示「正在结束当前语音合成…」，旧任务清理完成前不会启动新试听，也不会停止正在进行的直播或共享语音任务。
- 超高档请求 Vulkan 却意外回落到 CPU 或处于未验证显卡环境时，会在进度框和日志中主动提示实际推理设备与验证状态；显式选择 CPU 以及标准档使用 CPU 属于正常配置，不会误报。

## 参考音频导入、降噪与回退

- 文件轨道默认开启「降噪（推荐）」：导入在后台解码为 24 kHz 单声道音频，并做纯 NumPy 保守谱减降噪（不调用外部模型，效果随素材与噪声类型而异），再写出 24 kHz 单声道 PCM16 WAV。
- 轨道卡片按真实阶段显示解码、降噪、写入或复用缓存、百分比与已用时间；解码等无法精确估算的阶段显示忙碌状态。取消勾选降噪、切换素材或关闭窗口会取消旧任务，旧结果不会覆盖新素材。
- 处理失败时显示原因与「重试」「使用原文件」：重试重新处理并复用有效缓存；选择原文件或取消勾选降噪会直接改用原始文件。导入降噪缓存位于 `data\cache\reference_denoise\<源文件SHA-256>_v2.wav`（旧版 `_v1.wav` 自动失效重建）；保存后声线包会将每轨原始录音字节与有效 24 kHz 单声道参考 WAV 分别存入 `data\voices\<voice_id>\originals\` 与 `effective\`（`manifest.json` 仅保留相对引用）。加载已保存声线包优先读取包内 `effective/`（不依赖外部缓存；关闭降噪时从 `originals/` 取原件，重新开启降噪也从 `originals/` 重算，避免递归处理）。仅对尚未托管为预设目录的旧版声线包，缓存缺失或损坏时回退原文件；旧包仅含已处理音频而无原件时会明确标记，不伪装成原件。
- M4A 等非 WAV 素材由项目转码器解码：优先使用主程序 Python 环境中的 PyAV，不可用时依次尝试 soundfile、torchaudio、librosa。PyAV 是独立于语音档位的可选组件：全新 Lite 准备、旧运行时升级维护、仅安装超高档，以及语音设置里低/中/高档语音组件的安装与修复，都会检查主程序 Python 并尽力补齐 `av>=12.0.0`；已有语音就绪标记或旧环境戳不会跳过这项检查。探测会实际导入 PyAV，核对版本、AAC 解码接口、打开与重采样能力，识别缺失、损坏或过旧版本并触发补装、强制重装和再次校验。离线、下载源不可达或补齐失败不会阻断已有 WAV 导入、基础功能和启动；低/中/高档语音组件仍保留各自就绪校验、自定义 pip 源与镜像回退。
- 导入失败会分别提示「缺少音频解码组件」和「文件不可读」（损坏、加密或格式不支持），两者都保留「重试」「使用原文件」，技术详情默认折叠。缺解码器时在素材轨道点击「修复解码组件」即可仅在主程序环境安装 PyAV（不下载语音模型），修复成功后自动重试当前导入；修复支持取消与失败重试，取消、移除或切换素材后旧任务结果不会写回当前素材。修复沿用项目下载源配置、离线 pip 配置（`PIP_NO_INDEX` / `PIP_FIND_LINKS`）和 pip 通用完整性校验；显式自定义源不会静默回退到镜像。也可先将素材转为 WAV。

## 应用私有依赖根目录、环境自检与候选引擎边界

- **统一私有根、真实槽位边界与环境隔离**：语音运行时、依赖与缓存统一落在当前配置的语音运行目录（默认 `data\tts_runtime\`），清单保存在 `<runtime_dir>\deps\voice-dependencies.json`。自 **0.7.8** 起旧 `vendor/voice-mixer`（OpenVoice V2 / MeloTTS）已移除，当前仅开放中文（ZH）与英语（EN）语音合成（日语暂不开放），四档对应为标准档（GPT-SoVITS v2ProPlus · CPU）、中档（GPT-SoVITS v2ProPlus · GPU 优先）、高档（CosyVoice3-0.5B-2512 量化版）与超高档（IndexTTS 2.5 Q8_0）；各组件落在各自受控私有子目录内（如 `<runtime_dir>\gpt_sovits\`、`<runtime_dir>\cosyvoice3\`、`<runtime_dir>\indextts25\`），`moss_tts_nano` 保留独立槽位结构（`<runtime_dir>\deps\<component_id>\<arch>-<backend>-<fingerprint>\`，含 `slot.json` 与原子切换的 `current.json`）。应用启动、安装器、探测与子进程 worker 均强制剥离外部 `PYTHONPATH` / `PYTHONHOME` / 用户 `site-packages`（`PYTHONNOUSERSITE=1`）并收敛 `PATH` 为最小系统路径；隔离 `python -I` 探针以 ASCII 安全 JSON（`ensure_ascii=True`，并防御性将 `stdout` 设为 UTF-8）输出协议载荷，避免 Windows GBK/重定向导致含中文与空格路径乱码和误报来源越界。显卡驱动仍为本机系统前置条件。
- **便携路径、自定义运行目录、显式相对基准、受控残留清理与失败回滚**：模型权重、前端/词典（HuggingFace 缓存、NLTK、UniDic）、推理工具/原生 DLL 与缓存全部留在应用私有根目录内，清单与就绪标记（`.voicelab_ready.json`、IndexTTS 2.5 运行清单）仅保存相对便携路径，不硬编码盘符或旧 `venv` 路径；位于当前安装目录内的合法自定义运行目录（如 `data\custom_voice_rt` 或安装根目录下的 `portable_voice_rt`）的清单 `runtime_root`/`deps_root`/缓存及组件相对路径均按实际相对位置生成（不硬编码 `tts_runtime`，也不输出 `..` 穿越路径），顶层 `relative_base` 按位置标明 `data_dir` 或 `install_root`，同时清单中的 `private_python` 对象与 `components` 中的 `app_private_python` 条目均显式标明 `relative_base: "install_root"`（并保持对缺少该字段的旧版清单只读兼容）。发布打包除移除 `runtime\python\Scripts` 外，还受控清理 `site-packages` 中指向打包根目录之外或 `editable` 的 `*.dist-info\direct_url.json` 以及 `__editable__.openvts_live*` 残留；离线修复仅在通过安装根目录边界与重解析点预检后，保守清理当前安装 `runtime\python\Scripts` 中指向外部或含 `python_embeded` 的过时 shim 及上述受控来源元数据，绝不删除 `METADATA`、`RECORD`、正常依赖文件或用户文件。可选引擎按需安装；升级、修复或迁移期间保留用户配置、声线预设、原始录音与已有模型，位于当前安装目录之外的已配置运行目录（无论存在还是缺失，或含符号链接/目录联接点）对只读预检、诊断与修复模式一律阻断：只读检查不会从外部旧路径探测或加载模块，修复模式绝不写入或创建（须使用 `--migrate-storage` 迁移或手动改配置），任何写入目标命中符号链接/重解析点时在首次写入前整体中止，失败时自动恢复到先前的可用状态。
- **启动器私有解释器门禁、UI 统一轻量门禁、运行目录参数分离与离线修复流程**：在打包模式（`IS_PACKAGED=True`）下，`launch_app.py` 的 `_runtime_ready()`、`--probe-ready` 与 `--check` 均经过 `_packaged_interpreter_gate()` 门禁，强制要求当前运行解释器为当前安装的 `<install>/runtime/python` 私有 Python（且非符号链接/重解析点/越界路径）；若处于 Lite 未装运行库或通过外部/全局 Python 调用，则 `--probe-ready` 退出 `1`、`--check` 退出 `1` 并返回 `status="not_ready"`、`ready=false`、`interpreter_ok=false`、`portable_python=false`、`missing_runtime`、`expected_python` 与 `interpreter_error` 等原因字段，且全程严格只读不创建 `data/`；源码开发模式（`IS_PACKAGED=False`）继续保持基于环境戳与必需模块的原有兼容行为。主界面（`MainWindow`、`RunningView`）、Preflight、设置页（`SettingsDialog._refresh_voicelab_status` / `_refresh_tts_device_hint`）、选声面板（`VoicePicker`）、向导（`Wizard`）、语音包状态条（`VoicePackPanel`）、语音安装确认与安装工作线程（`prompt_and_install_voice_engine` / `VoiceEngineInstallWorker`）均在任何直接状态探测、确认弹窗或安装写入前先调用只读轻量门禁 `resolve_runtime_probe_gate`（仅基于 `resolve_voice_runtime_dir`，不启动探针子进程、不执行重型检查、不写盘）。当配置的 `audio.tts_runtime_dir` 位于当前安装目录之外（即使旧目录真实存在）或命中不安全重解析点时：所有 UI 入口均跳过旧路径 `indextts25`/`cosyvoice3`/`voicelab`/`moss` 探测并显式展示未就绪与 `--migrate-storage` 迁移提示（绝不标绿，安装前确认直接返回 `(False, 迁移提示)` 且不弹确认框、不写日志/锁/外部目录；`VoicePackPanel` 与主界面 STT 下载对外部路径以 `probe_tts=False` 跳过旧路径 TTS 探测并保留 STT/VAD 下载能力；后台 MOSS 预热同步跳过旧路径）；`check_voice_environment` 跳过旧路径档位/深度探针并返回 `unverified`（缺失时 `missing`）与 `--migrate-storage` 提示，`doctor` 保留音频设备枚举但跳过旧路径 `voicelab_runtime_status` 探测且强制 `tts.ready=false`。超高档 `Indextts25TTSEngine` 与 `factory.create_tts_engine` 严格区分 `data_dir` 与 `runtime_dir`：通用临时目录与存储策略缓存留在 `data_dir`，而 `indextts25` 模型/运行时与 `OPENVTS_VOICE_DEPS_DIR` 落在 `runtime_dir`（对 `data\custom_voice_rt`、`portable_voice_rt` 等合法自定义运行目录不再混淆路径或落回 `data\tts_runtime`）。清单校验（`_validate_manifest_payload` / `_inspect_manifest_state`）对可选字段执行向后兼容的安全校验：顶层与组件 `relative_base` 若存在仅允许 `data_dir` 或 `install_root`，`private_python.relative_base` 与 `app_private_python` 组件 `relative_base` 若存在须为 `install_root`，`private_python.relative_path` 若存在须满足无穿越相对路径规则；篡改值判定为 `degraded` / `unsafe_manifest`，缺少这些新字段的旧版清单保持有效。`doctor` 输出的旧版 `tts.ready` 与 `tts.status` 同样受 `voice_environment.private_python` 及当前有效档位守卫门禁约束（附带 `private_python_status`、`effective_gate_status`、`effective_gate_ready`、`openvoice_ready`、`blocked`、`migration_hint` 诊断字段），私有 Python 未通过或门禁未 `pass` 时绝不误报就绪。运行 `openvts-live doctor --repair-voice-env` 可离线修复当前安装目录内的清单、过时就绪标记路径与受控私有残留，并如实区分 `manifest_repaired`（清单是否已修复）与 `environment_repaired`（运行环境是否已就绪）。状态严格区分 `pass` / `degraded` / `missing` / `unverified`——缺依赖、后端降级或未验证时绝不标绿。未集成的候选引擎（`voxcpm2`）保持独立且标记为 `unverified`，其缺件绝不阻塞任何已集成档位。
- **应用私有 Python 真实分层校验、文件身份缓存与修复/迁移提示分离**：`_check_private_python()` 不再仅凭文件名或存在性判通过，而是对 `<install>/runtime/python`（兼容打包根目录 `runtime/python/python.exe`、`pythonw.exe` 与 venv 布局 `runtime/python/Scripts/python.exe` 及 POSIX `bin/python*`，优先选取有效候选）执行分层只读校验：(1) 安装目录边界与符号链接/重解析点检查（缺失标 `missing`，越界/联接点标 `unsafe_path`）；(2) 零字节检查（`empty`）；(3) Windows 静态 PE 头校验（不执行文件：校验 MZ/PE32+/可执行标志非 DLL/架构匹配/节边界，非 PE 文本标 `invalid_format`；进一步要求导入表含 `python3*.dll` 或同时包含 `python-launcher-for-windows` 与 `pyvenv.cfg` 的 venv 启动器标记，否则对 `cmd.exe` 等非 Python 可执行程序直接判 `non_interpreter` 且绝不执行）；(4) 隔离最小环境 `-I -c` 真实启动探针（ASCII 安全 JSON、8 秒超时、验证 CPython ≥ 3.11 且 `sys.executable` 位于私有目录内，失败标 `invalid_executable`/`probe_failed`）。校验结果按候选路径、文件大小/修改时间、头尾内容哈希及相邻 `pyvenv.cfg` 指纹在进程内加锁缓存（提供 `clear_private_python_cache()` 供测试清理），UI 反复刷新不重复拉起子进程，文件删除、替换或恢复后自动失效（缺失状态不永久缓存）。统一门禁 `resolve_runtime_probe_gate()` 在打包布局（存在 `runtime/app/launch_app.py`）或存在 `runtime/python` 目录时纳入私有 Python 校验：返回 `blocked`、`blocked_reason`（外部路径原因不变，私有 Python 为 `private_python_missing` / `private_python_invalid`）、仅外部路径使用的 `migration_hint`、仅私有 Python 使用的 `repair_hint`、统一主提示 `hint_zh`（若两者并存以外部路径迁移为主）、`private_python` 状态对象、`packaged_layout` 与 `private_python_expected`。全部 UI 入口（`SettingsDialog`、`VoiceEngineInstallWorker`、`prompt_and_install_voice_engine`、`VoicePackPanel`、`MainWindow`、`RunningView`、`VoicePicker`、`Wizard`）与 `check_voice_environment(deep=False/True)`、`tts_tier_runtime_ready`、Preflight、`doctor` 保持一致：私有 Python 缺失或无效时不执行旧状态探测、不标绿、不弹安装确认，并展示「恢复 `runtime/python`」的环境修复提示（绝不误报 `--migrate-storage` 迁移提示）；源码开发模式（无 `runtime/app/launch_app.py` 且无 `runtime/python`）不被私有 Python 门禁阻断；TTS 被阻断时 STT/VAD 独立就绪与下载能力保持可用；`repair_voice_environment` 不会仅因私有 Python 缺失/无效而拒绝执行，仍可离线重建清单并如实报告 `unverified`（非 `pass`）。
- **`audio.cpp` `libsoxr` 静态校验与原始采样率保留**：在 `audio.cpp 0.9.10-preview` 中，`resample_mono_soxr_or_linear` 通过 `LoadLibraryA` 动态加载 `soxr.dll` / `libsoxr.dll`；若运行时目录缺失该原生 DLL，24000 Hz 参考音频送入 16000 Hz 编码器时会输出线性重采样回退告警。安装/升级/修复流程现自动从应用私有包 `runtime\deps\soxr\`（或离线目录/经校验的下载源）补齐 MSVC17 x64 `soxr.dll`（LGPL-2.1-or-later），不修改全局 `PATH`，也不依赖 Python `soxr` 包。环境守卫对 `soxr.dll` / `libsoxr.dll` 仅执行**只读静态 PE 头与导出表解析**（绝不执行或 `LoadLibrary`），核对 PE32+ x64 架构及 5 个必需导出符号（`soxr_oneshot`、`soxr_create`、`soxr_io_spec`、`soxr_quality_spec`、`soxr_runtime_spec`）；零字节、x86 或伪造/改名 DLL 一律判为 `degraded`，即使通过静态校验也保持 `unverified`（永不标绿）。缺失 `libsoxr` 时引擎**保留原始 24 kHz 参考音频直传并显式告警**（不擅自降采样到 16 kHz 或裁剪）；未集成候选引擎 `voxcpm2` 保持独立且不阻塞任何已集成档位。

## 相关测试计划与验收清单

- 坏帧恢复、长句分段与截断保护、取消/超时恢复及超高档音色一致性独立验收标准，见 [语音测试计划与最终验收清单](voice-test-plan-and-acceptance.md)。
