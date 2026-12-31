# 安装目录存储管理

NakaLive（原 OpenVTS-Live）将可控的下载、缓存、临时文件、模型和运行时都放在当前安装目录的数据目录（默认 `<安装目录>\data`）下，不修改系统或用户级环境变量。启动时仅对当前进程及其子进程应用隔离环境，退出后恢复。

> **0.7.8 存储与更新说明**：0.7.8 仅发布 Lite 在线小包且已移除 `vendor/voice-mixer` / OpenVoice V2 运行时；升级已有运行环境时仅做应用差异更新，已校验通过的四档语音权重（GPT-SoVITS v2ProPlus / CosyVoice3 / IndexTTS 2.5）与 STT 权重均保留且不重下。历史旧引擎权重与旧日语配置均只读保留，不会被误删。

## 目录约定

| 用途 | 位置（相对 `data\`） |
| --- | --- |
| 临时文件、解压、Python `tempfile` | `temp\` |
| pip 缓存 | `cache\pip\` |
| uv 缓存、uv 托管 Python 与工具 | `cache\uv\`、`runtime\python\`、`cache\uv-tools\`、`runtime\uv-tools-bin\` |
| HuggingFace / Transformers 缓存 | `tts_runtime\hf_cache\` 与 `hf_cache\hub\` |
| ModelScope 缓存 | `cache\modelscope\` |
| Torch / XDG / Matplotlib / Numba 等缓存 | `cache\torch\`、`cache\xdg\`、`cache\matplotlib\`、`cache\numba\`、`cache\triton\` |
| 语音模型与源码 | `tts_runtime\checkpoints\`、`tts_runtime\models\`、`tts_runtime\sources\`、`tts_runtime\hf_cache\` |
| 参考音频降噪缓存 | `cache\reference_denoise\<源文件SHA-256>_v2.wav` |
| 自包含声线预设目录 | `voices\<voice_id>\{manifest.json, originals\, effective\, features\}` |
| 历史兼容声线运行时特征投影（只读保留） | `voices\_features\<feature_id>.ovts_voice.npz` |
| 听音识别模型 | `models\stt\` |
| 超高档 IndexTTS 2.5 模型与 `audio.cpp` 运行时 | `tts_runtime\indextts25\` |
| 日志、更新包 | `logs\`、`runtime\updates\` |
| 迁移与清理状态 | `runtime\storage_migration.json` |

参考音频降噪缓存保存为 24 kHz 单声道 PCM16 WAV，文件名为源文件 SHA-256 加格式版本 `_v2.wav`（旧版 `_v1.wav` 自动失效重建）。源文件内容不变时自动复用；源文件内容变化、缓存损坏或格式版本升级时失效并按需重新生成。声线包保留原始路径与降噪缓存引用，加载时若缓存缺失或无效会自动回退到原始参考文件。轨道卡片显示真实处理阶段、百分比与已用时间；处理失败或取消不会启用半成品缓存，可点击「重试」或「使用原文件」，也可取消勾选「降噪」直接使用原始文件。

每个保存的文件参考声线在受保护的用户数据目录 `data\voices\<voice_id>\` 下拥有独立的自包含目录，包含 `manifest.json`（仅相对引用并完整保留可编辑参数，如各轨顺序/权重/降噪/参考文字）、`originals\`（每轨原始录音字节，含伪 WAV）、`effective\`（每轨有效 24 kHz 单声道 WAV，不合并多轨）与 `features\`（已确认的 `.ovts_voice.npz` 固定特征，`allow_pickle=False`）。安全清理不会触碰 `voices\`。`voices\_features\` 仅作为当前引擎的运行时投影，缺失时会从 `voices\<voice_id>\features\` 自动恢复。复制声线会生成独立预设目录（支持同卷硬链接减少占用），删除预设会删除对应目录并回收无引用的运行时特征投影。完整导出 `.voicepack`、`.voice.json` 与 `.preset.yaml` 默认打包上述原件、可编辑参数、每轨有效 WAV 与确认特征（剥离本机绝对路径与无关文件），并提示包含可复用原音；同时保留仅配置导出/导入选项兼容。旧包仅含处理件无原件时明确标记，不伪装原件。

音频解码组件（PyAV）按需安装在主程序 Python 环境（`runtime\python`），独立于语音档位与超高档运行目录 `tts_runtime\indextts25`。安装或修复只写入当前安装目录，使用 `data\cache\pip` 缓存并沿用项目下载源配置、离线 pip 配置（`PIP_NO_INDEX` / `PIP_FIND_LINKS`）及 pip 通用完整性校验；不会下载语音模型，也不会修改原始录音或参考素材。默认全局下载源策略仍仅允许 HTTPS 公网源；仅在解码器安装路径，用户可通过本机环境变量同时显式设置 `OPENVTS_PIP_INDEX` 与 `OPENVTS_DECODER_ALLOW_LOCAL_HTTP_PIP=1` 选用单个本机/内网 PyPI 源（普通 UI 配置、远程清单或失败回退均不会自动启用，HTTP 仅限本机或内网地址，且失败不换源、保留 pip 摘要校验与地址脱敏）。取消、失败或切换/移除轨道不会启用半成品缓存；离线缺少该可选组件时，已有 WAV 导入与基础功能仍可正常使用。

启动器、四个 bootstrap 脚本、C# launcher 以及 Python 运行时使用同一组路径和环境变量覆盖，包括 `TEMP`/`TMP`/`TMPDIR`、`PIP_CACHE_DIR`、`PIP_CONFIG_FILE`、`UV_CACHE_DIR`、`UV_PYTHON_INSTALL_DIR`、`HF_HOME`、`HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`TRANSFORMERS_CACHE`、`MODELSCOPE_CACHE`、`TORCH_HOME`、`XDG_CACHE_HOME`、`PYTHONUSERBASE` 等。覆盖前会把原默认及自定义 Hugging Face 缓存根保存到 `OPENVTS_INHERITED_HF_ROOTS`，供只读发现和按需导入；旧环境变量不会把下载写回原系统盘。

所有目标路径都会从卷根逐段检查符号链接与目录联接点；父级联接点同样会拒绝写入并提示目标位置，避免借道写回其他磁盘。

## 旧版资源自动迁移

启动时可识别三类旧资源：`config.yaml` 中的旧版绝对路径（包括 `tts_runtime_dir`、`stt_models_dir`、`data_dir`、`vts.token_path`）、安装器写入的换盘/保留数据交接文件 `runtime\installer_handoff.ini` 与 HKCU 旧安装/保留数据指针、以及覆盖前捕获的共享 Hugging Face 缓存中的历史模型快照。迁移规则：

1. 先检查目标目录可写和可用空间；空间不足或只读时提示目标位置、所需空间和可用空间并安全停止，不回退到系统盘。
2. 文件先写入目标盘暂存目录并逐个校验大小和 SHA-256，再原子落盘；目标已有不同内容时保留原文件并报告冲突，不覆盖。
3. 校验通过后才备份并原子更新 `config.yaml`。旧来源默认保留；**只有**同时满足“安装器/注册表可信换盘交接 + 目标按清单完成全量 SHA-256 校验且可用 + 旧安装无活动进程与其他配置引用 + 确认本应用独占”时，才会按清单逐文件自动回收：旧程序固定入口、具备逐文件构建清单（真实构建阶段生成 `runtime\app\release_files.json`，包含 `runtime`/`skills` 下相对路径、大小与 SHA-256，不含 `data`、清单自身和临时文件）且未被修改的旧程序文件、已迁成并校验通过的旧模型、旧应用独占的 `data\cache`/`data\temp`/`data\runtime\updates`。旧版 release 只有名称/版本、没有逐文件清单时，完整保留旧 `runtime` 与 `skills`；模型与缓存采用正向白名单识别应用文件，混杂的无扩展名、`.bak`、`.log` 等未识别/用户文件同样保留，不会误删。任何一项证据不足、来源变化、目标校验失败或存在链接都会保留并记录原因；不会仅凭可编辑配置、路径形状或 ready 标记删除旧目录或未知数据。
4. 旧数据根目录中的用户配置与素材（人设、声线、声音包、记忆库、预设、认证令牌、试听录音、模型适配配置）在新建 D 盘安装/换盘时安全导入，已有较新文件不覆盖；用户数据、录音和未知文件不会被自动回收，旧副本保留。
5. 源目录含符号链接或目录联接点时中止该项并保留旧配置与原件；仅对旧 `tts_runtime\hf_cache\hub\models--*\snapshots` 中指向同一仓库受限 `blobs` 的文件软链做只读解析并复制为普通文件，目录链接、越界链接和未知链接一律拒绝。同一 blob 被多处引用时只按物理内容复制一次，其余快照路径使用同卷硬链接保持独立路径与离线可读，容量预检按去重后的物理字节计算；回收时保留无法证明安全的链接快照与 blob，但仍会回收同来源中可验证的非链接模型、旧程序与缓存。共享 Hugging Face 快照导入同样只允许同仓库受限 `blobs` 文件软链，并按固定清单对全部文件（包括大权重）做完整 SHA-256 校验。
6. 虚拟环境不直接搬移，也不执行复制目录内的 Python、`sitecustomize` 或 `.pth` 启动代码：只做静态校验（`pyvenv.cfg`、受信任运行时启动器摘要、拒绝启动钩子），通过后才落盘；不通过则保留旧环境和对应配置，确保仍可离线使用。
7. 共享的 pip/uv/HuggingFace 缓存和系统临时目录不会整删或误删；超高档 IndexTTS 2.5 支持通过界面或 `OPENVTS_INDEXTTS25_OFFLINE_DIR` 从本地离线目录校验导入并保留原文件。
8. 迁移未完成且配置仍指向外部旧路径时，启动、依赖维护、模型/更新下载和语音安装都会被阻止，并明确提示旧路径与失败原因；处理空间、权限、冲突或链接后重试。
9. 迁移带进程锁与存储操作锁、支持幂等重试；中断后再次启动会清理本程序在当前数据目录内的暂存目录并继续。大型迁移在后台线程执行，界面显示进度且保持响应。
10. 换盘交接与保留数据指针属于一次性事务：迁移与配置切换完成后即记录已消费指纹、清除对应 `installer_handoff.ini` 条目与 HKCU 保留值，随后才开始回收；失败重试或旧位置之后重新安装都不会再次自动处理同一旧位置。若活动卸载注册表仍指向非当前安装根，则禁止回收旧程序/缓存。回收部分失败时报告为 `partial`、计入失败统计并在界面明确显示，未完成删除的旧文件保留且不会通过重试扩大删除范围。

## 安装器升级与换盘

> **升级策略说明（NakaLive）**：从旧版 **OpenVTS-Live** 升级到 **NakaLive** 时，安装程序**只卸载旧程序再安装新版，所有模型权重与用户资产（包括新版不用的旧引擎权重）必须保留**。请区分**「卸载旧程序」**和**「删除数据」**：独立卸载旧版应选择**保留数据**；升级前建议备份个人数据（`data\`）；遇到保护失败时**请勿手动清空目录**。旧模型仅作保留，不承诺全部可直接用于新引擎。以下合并与换盘机制仅作旧版 `OpenVTS-Live` 历史实现参考。

NSIS 安装器升级时不再锁定旧安装位置：可原地升级，也可选择新的安装目录（例如从 C 盘换到 D 盘）。跨目录升级或保留数据卸载后重装会记录 `data\runtime\installer_handoff.ini` 与 HKCU 保留数据指针，新位置首次启动只读导入旧配置、素材与模型；安装器本身不会递归清理旧目录，首次启动仅在满足上述证据条件时按清单逐文件回收旧副本，其余文件继续保留。

同目录升级或换盘目标目录已有内容时，安装器不再先 `RMDir /r` 清空 `skills`、`runtime\app`、`runtime\assets` 或整个 `runtime`：它先校验安装路径与上级不存在链接/目录联接点，把新载荷提取到安装目录内的临时暂存目录（不占用系统盘），再由逐文件合并逻辑按新构建清单同步。构建清单 `runtime\app\release_files.json` 同时记录根入口 `OpenVTS-Live.exe` 与 `runtime/`、`skills/` 下官方文件的相对路径、大小和 SHA-256。正常覆盖升级的官方程序文件（含 `OpenVTS-Live.exe`、旧版官方 `runtime`/`skills` 文件与陈旧 `openvts_live-*.whl`）会先写入同目录暂存文件并校验 SHA-256，再用原子替换更新；替换期间使用临时回滚副本，成功后立即删除，不长期保留旧版程序副本，因此多次正常升级不会积累旧版备份。旧包无逐文件清单时，只要确认仍是旧安装的标准程序入口或同名官方程序文件，就按正常升级处理，不因新旧哈希不同或缺少清单就整批备份官方程序；未知文件、扩展名未知或自定义文件保留原位不删除。只有具备可靠证据的用户修改/自定义文件（例如旧清单记录哈希与实际文件不符，或旧清单完整但文件不在其中）才会在同名覆盖前持久备份到 `data\runtime\upgrade-backups\upgrade-<时间>-<标识>\files\` 并写入 `RESTORE.txt` 说明恢复位置与对应关系，安装成功后提示恢复目录。

根入口 `OpenVTS-Live.exe` 在正常版本升级中按上述暂存校验与原子替换处理；旧清单缺失但可确认是旧安装标准入口时不生成持久备份；若旧清单已有官方入口摘要而实际入口哈希不同，或目标目录并非旧安装却出现自定义同名入口，则先持久备份原入口并写入 `RESTORE.txt`。新旧入口内容完全相同则跳过，不重复备份。新版需要目录而目标同名路径是普通文件（包括任意中间目录，例如旧 `runtime\app\user-slot` 文件变为新 `runtime\app\user-slot\newmod.py`），或反向的新版文件位置在旧目录上时，预检会在改动任何程序文件前识别冲突，将冲突文件/目录安全移入同一备份目录并校验后继续创建目录/替换文件（旧清单中位于被整体备份目录下的残留文件不会再被单独删除）。若冲突路径无法安全处理、包含链接/目录联接点或备份被占用/只读而失败，安装会在修改程序文件前停止：`upgrade-error.log` 记录失败阶段、具体路径与恢复办法，`RESTORE.txt` 列出已完成备份的原件，原文件保持原样或可从备份恢复，排除问题后重试即可继续且不会重复备份已相同文件。

## 存储管理界面与安全清理

设置 → 存储管理展示安装目录、数据目录、所在磁盘可用空间、各项占用、上次迁移结果和上次清理结果，并提供“检查并迁移旧版资源”与“安全清理临时与缓存”。页面还单独列出旧版/系统工具可能留下的共享 pip、uv、HuggingFace 缓存位置与占用，并提供“打开目录”入口；这些共享缓存不会被本程序自动删除，也不提供无差别清空按钮，如需释放空间请在系统中确认内容后手动处理。

安全清理只处理当前安装数据目录内可再生成的临时文件、pip/uv 等下载缓存、已下载的更新安装包和本程序的暂存/未完成下载分片；不会清理 `voices`、`personas`、`voicepacks`、`vaults`、`tts_runtime\checkpoints`、`tts_runtime\models`、`models\stt`、日志、配置或外部自定义路径。符号链接与目录联接点不会被跟随或删除。清理、语音安装、模型下载、更新下载、运行环境维护（含 GUI 启动时的 wheel 恢复）、迁移以及 Python/PowerShell 卸载清理共用 `runtime\storage_operation.lock` 互斥；锁带随机令牌与父进程链校验，子进程只能受控继承，独立进程不能冒用。仅当 PID 被确认已死亡时才立即回收旧锁；存活或无法判定（含损坏/不可读锁）的持有者不会被抢占，也不会因时间自动过期。有任务进行时清理会明确拒绝并保留文件，设置页失败后按钮会恢复可用。

## 失败日志与记事本确认

Windows 原生启动器（`OpenVTS-Live.exe`）的首次运行环境准备、环境管理中的双源安装/修复、语音组件与模型下载等交互式失败，会先写入安装目录下的独立单次报告 `data\logs\launcher-failure-<UTC时间>-<PID>-<随机后缀>.log`，包含时间、应用版本、安装布局、所选镜像模式（自动/国内/海外）、失败阶段、退出码、脱敏后的原因、所选/实际下载源以及关键 stdout/stderr；每次重试生成新文件，不会打开旧日志。静默、命令行或无界面模式仍会尽量落盘该报告，但不弹窗。

Python 主界面（设置页/语音安装弹窗）、`launch_app.py --maintain` 以及 `bootstrap_*.ps1` 子脚本不是原生启动器进程，因此只追加脱敏汇总到 `data\logs\launch.log`，不会生成 `launcher-failure-*.log`；这不代表失败没有记录。低/中/高档 VoiceLab 安装还会在本次运行重写 `data\tts_runtime\install.log` 保存完整输出；超高档不会复用旧的 VoiceLab `install.log`，失败提示会指向本次 `launch.log`。GUI 在启动子脚本前遇到迁移阻断、缺少安装脚本、操作锁或子进程启动异常时，也会将脱敏失败原因追加到 `launch.log` 并提示该路径。

所有日志在写入前会隐藏 URL 用户名/密码、查询串与片段、Bearer/Basic 凭据、Cookie、API Key、Token、密码和常见 `sk-*` 凭据；不会记录配置文件内容或用户录音。`launch.log` 与 `launcher.log` 按 1 MiB 自动轮转并保留 2 份备份，启动器失败日志只保留最近 8 份。

主界面语音试听还会把脱敏的结构化结果追加到 `data\logs\app.log`，包含阶段耗时、实际推理设备、模型/参考音色缓存命中情况，以及超时、取消或失败类型；不会记录试听文本、声线包名称或录音文件名。试听失败时窗口模态进度框会显示本次 `app.log` 路径并提供打开日志文件夹入口。

原生启动器日志写入成功后才会弹出一个中文确认框并展示本次日志的完整路径：点击「确定」才使用系统记事本打开**本次**日志，点击「取消」或关闭窗口不会打开；静默/无界面/命令行模式（包括 `--silent`、`--headless`、`--console`、`--smoke-exit-ms` 及 passthrough 动作）不会弹框。若日志目录不可写、包含符号链接/目录联接点或磁盘不足，会明确提示无法写入的路径与错误，不尝试打开不存在的文件；若记事本启动失败，会提示日志已保存的实际路径、错误原因及手动打开方式。路径包含中文和空格时会按 Windows 参数规则正确引用，不会通过 shell 或文件关联执行日志。主界面语音安装失败时在安装弹窗内显示错误原因与「打开日志文件夹」入口，不会自动打开记事本。

## 卸载时可选清理已下载模型与缓存

Windows 卸载确认界面提供默认不勾选的“同时删除已下载的模型和缓存”复选框（带 Tab 焦点），并说明勾选后重新安装需要重新下载，且不影响人设、声线、录音、配置等用户数据。勾选状态在确认页销毁前的 LEAVE 回调中读取并传入卸载 Section；该选项与原有的“删除全部个人数据目录”提示相互独立：未勾选、取消卸载、静默默认（仅显式 `/DELETEDOWNLOADEDMODELS` 才启用）以及升级换盘都不会因此清理模型。

勾选后会先于 `runtime\` 程序文件移除执行安全清理：已准备运行时的安装优先调用 `launch_app.py --uninstall-clean-downloads`，未安装 `runtime\python`（例如从未启动过的 Lite 安装）或运行时辅助失败时降级到随安装包提供的 `runtime\app\storage_common.ps1` 只读白名单清理逻辑；两者获取并持有同一把 `runtime\storage_operation.lock`，并在锁路径、每个清理根、每个中间目录与每次删除前检查重解析点，拒绝穿过任意中间目录联接点；缺少清理组件时安全跳过并提示。清理只针对本安装 `data\` 内正向识别的 TTS 检查点/模型/源码/缓存/HF 缓存/NLTK、STT 模型文件及 `cache`/`temp`/`runtime\updates` 应用缓存，逐文件删除后仅移除空目录，绝不递归删除整个 `data`；用户录音、自建声线、人设、记忆库、配置、无扩展名或 `.bak`/`.log` 等未识别/自建文件、外部或共享缓存及任何链接/目录联接点路径都会保留。成功、无内容可清理、存在链接/任务占用而跳过、部分失败会分别给出准确提示。

卸载程序文件同样不再递归删除整个 `runtime`/`skills`：安装包生成的逐文件清单存在时，只删除清单内且仍与官方摘要一致的未修改文件与清单自身，保留用户新增/修改文件并提示所在目录；旧版没有逐文件清单或清理组件不可用时保守保留 `runtime`/`skills`，仅删除程序入口与卸载器。像升级一样，链接/目录联接点不会被跟随，个人数据删除选项与可选模型清理语义保持不变。

## 命令行

```powershell
python runtime\app\launch_app.py --migrate-storage --data-dir data
python runtime\app\launch_app.py --migration-blocker --data-dir data
python runtime\app\launch_app.py --storage-report --data-dir data
python runtime\app\launch_app.py --cleanup-storage --data-dir data
```

`--cleanup-install-caches` 供 bootstrap 脚本在安装成功后调用，清理本次安装产生的临时文件和包缓存。`--check` 与 `--storage-report` 不会创建数据目录。
