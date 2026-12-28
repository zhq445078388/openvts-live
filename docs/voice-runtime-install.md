# 语音引擎安装与故障排查

OpenVTS-Live 的四档语音共用安装目录下的同一套隔离存储。安装和修复只写入当前安装的 `data\`，不会修改系统环境变量，也不会把缓存写回系统盘。

## 档位与显卡要求

- 低档：OpenVoice V2 + MeloTTS，固定使用 CPU，不需要独立显卡。
- 中档：OpenVoice V2 + MeloTTS 显卡加速，需要 NVIDIA CUDA 或 AMD ROCm 环境。
- 高档：CosyVoice2-0.5B + OpenVoice V2，需要可用 GPU；安装脚本只有在实际后端为 `cuda` 或 `rocm` 且 `torchaudio` 可导入时才会写入就绪标记。
- 超高档：Qwen3-TTS 1.7B 独立环境，受硬件显存门槛限制。

界面会根据本机显卡显存启用中档、高档和超高档；被硬件限制的档位不能直接选择。低档始终可以在 CPU 上使用。

## GPU 安装与重试

选择中档/高档时，安装器会先检查现有 PyTorch：

- 已安装且实际可用的 CUDA/ROCm PyTorch 和 `torchaudio` 会直接复用，离线维护不会重新下载。
- 已有 CPU 版 PyTorch 时，会强制替换为对应 GPU 版本，并在安装后重新探测实际后端；仅“pip 返回成功”不算完成。
- GPU 版本下载或验证失败时不会写入或保留错误的就绪标记，也不会静默回退成 CPU 并显示 GPU 已就绪；可以修正网络、驱动或 `OPENVTS_ROCM_ARCH` 后重试。
- 后续依赖安装固定使用当前 PyTorch/torchaudio 版本约束，避免被无关依赖解析覆盖成 CPU 版。

安装器保留 `OPENVTS_PIP_INDEX`、`OPENVTS_ROCM_INDEX`、`OPENVTS_ROCM_ARCH` 等自定义来源配置；镜像仍使用原有完整性校验。

## 高档模型与依赖

高档安装的 CosyVoice2-0.5B、wetext 下载在 Windows PowerShell 5.1 和 PowerShell 7 下使用独立的临时 Python 脚本执行，避免命令行内嵌引号被 PowerShell 5.1 剥离；临时脚本在成功或失败后都会清理，路径包含中文和空格也可正常使用。

VoiceLab 与 CosyVoice2 安装统一固定兼容的 protobuf / Google API 依赖组合（`protobuf 4.25.x`、`googleapis-common-protos 1.75.0`、`google-api-core 2.30.0`、`proto-plus 1.28.2`），新装和已有环境修复都不会留下依赖冲突。

## 日志位置

- 低/中/高档语音安装完整输出：`data\tts_runtime\install.log`（每次安装重写）。
- Python/PowerShell 脚本与设置页安装的脱敏汇总：`data\logs\launch.log`。
- Windows 原生启动器（`OpenVTS-Live.exe`）交互失败的独立报告：`data\logs\launcher-failure-*.log`。

主界面设置页和语音安装弹窗直接触发的高档安装不会生成 `launcher-failure-*.log`，这是入口不同，不是漏记。失败时界面会显示原因和日志路径；弹窗内可通过「打开日志文件夹」定位本次 `install.log` 或 `launch.log`。更多日志脱敏、轮转与打开规则见 [storage-management.md](storage-management.md)。

