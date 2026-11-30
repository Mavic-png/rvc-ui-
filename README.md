# RVC Studio v3.0.5

实时变声的桌面客户端，基于 [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 的推理引擎，界面用 PySide6 彻底重构。

> 本仓库**只包含界面与实时推理引擎**，不附带 RVC 本体、预训练模型或任何声音模型。

## v3.0.5 更新

- **GPU FP16 常驻矩阵索引检索 + 中文路径全支持（`tools/fast_rtrvc.py`）**：
  - 子类化上游推理引擎（零修改上游 `infer/rtrvc.py`），通过二进制流反序列化彻底解除 Windows 中文 `.pth` / `.index` 路径限制
  - 中等及以下索引（FP16 ≤ 256 MB，覆盖多数 ≤ 512 MB 磁盘 `.index`）常驻 GPU 显存执行精确 Top-8 检索，消除 CPU FAISS 同步阻塞与 `IVF nprobe=1` 空桶失效；超大索引自动回退 CPU FAISS，并新增 v1/v2 维度不匹配防崩溃护栏；RTX 4070 SUPER 实测纯检索仅 **0.50–0.78 ms**，「性能与日志」页实时显示 `GPU FP16 / CPU FAISS / 关闭`
- **RMVPE 真实逐帧置信度（`max_prob`）抗半频塌陷门控**：
  - 直取 RMVPE 显著性峰值 `max_prob`（零修改上游 `infer/rmvpe.py`），配合跨块高置信参考音高对弱音/气声段（`max_prob < 0.10`）的连续半频骤降进行平滑保持与插值，由主控台「智能稳声」联动控制，有效压制大小声交替场景的弱音电音劈叉
- **16 kHz 因果轻量 AI 输入降噪（GTCRN ONNX）**：
  - 内置 523 KB MIT 协议 `gtcrn_simple.onnx`（CPU 单线程运行于 `onnxruntime`，零显存占用、零 CUDA Graph 干扰），实测抑制底噪 **32–33.8 dB** 且干净人声相关性 **0.9998**，替代易产生“水声”伪影的 `TorchGate` 输入谱减；任意块长无缝拼接，权重缺失或原声直通模式下自动回退 `TorchGate`
- **10 ms 声卡回调零 NumPy 分配重构**：
  - `_AudioRingBuffer` 新增原地读取 `read_into(out_buf)`（保留与 `trim_to()` 的并发安全锁），声卡回调全面复用预分配缓冲与 `np.dot` 电平计算，进一步压低高负载下的 GC 抖动

## v3.0.4 更新

- **自定义圆角托盘悬浮卡片（`TrayPopover`）**：彻底替换 Windows 原生方角托盘 `QMenu`，同步适配「静谧炭黑 / 静谧暖纸」主题、14 px 圆角阴影、130 ms 柔入动画与同款径向波纹主题切换动效；常用置顶模型一键直切、统一单色符号排版，并消除其余右键菜单的原生黑角伪影
- **矢量自绘标题栏控件 + Mini 小条移至右上角**：
  - 以 `QPainter` 矢量双圆弧新月 / 太阳替代模糊的系统 Unicode 昼夜字符（标题栏与托盘卡片同步换新）
  - 新增画中画风格「Mini 置顶小条」按钮并放置于最小化 `−` 与关闭 `×` 旁，同时释放左侧模型列表纵向空间
- **首次关闭记忆确认弹窗（`CloseConfirmDialog`）**：首次点击关闭按钮时弹出同款圆角卡片，供用户选择「最小化到系统托盘」或「直接退出程序」并默认记住选择；可在「音频设备」页的三档开关 **`每次询问 | 最小化到托盘 | 直接退出`** 中随时修改
- **监听设备选取升级与试听回放修复**：
  - 「音频设备」页升级为清晰的 **`监听设备`** 下拉框（自动项直接标出当前默认设备，支持所有物理耳机/光纤/音箱及非当前虚拟总线）并新增一键 **`测试声音`**（轻柔双音提示）；主控台右键点击「试听」亦可原地切换监听设备或播测试音
  - 底层回放升级为 **WASAPI 48 kHz 优先** + `WASAPI → DirectSound → MME` 自动回退、人声峰值静音检测与尾部 80 ms 防截断补齐，并修复引擎启动线程释放后日志信号失效的 Bug

## v3.0.3 更新

- **一键瞬时静音 + 变声/原声秒切 + Windows 原生全局热键**：
  - 10 ms 平滑淡入淡出即时断麦（零咔哒），主控台路由更名为直观的 **`变声 | 原声`**
  - 新增 Windows 原生 `RegisterHotKey` 全局快捷键（默认 `Ctrl+Shift+M` 一键静音、`Ctrl+Shift+V` 变声/原声秒切，可在「音频设备」自定义或清除；无全局键盘钩子、不触发游戏反作弊）
- **系统托盘驻留 + 启动自动开麦**：关闭窗口可最小化到系统托盘继续后台变声，托盘右键支持一键启停、静音、切原声、热切「★ 常用置顶」模型与切换主题；可选「启动后自动开始变声」
- **主控台极简内存「试听」**：不写磁盘文件、不弹窗，点一下说几秒再点即自动通过本地**真实耳机**（自动避开 Voicemeeter / CABLE 虚拟麦，亦可手动指定）回放变声效果，**静音态下也可悄声自检不打扰队友**
- **Mini 置顶小条手感升级**：自动记住位置与屏幕边缘磁吸、左键状态胶囊一键静音（同步显示 `🔇 已静音` / `● 原声` / `● 输出中` / `○ 可松麦`）、右键快捷切常用置顶模型与 4 档窗口透明度

## v3.0.2 更新

- **异步低延迟音频架构（10 ms 回调 + RingBuffer + 独立 GPU 推理线程）**：将 PortAudio 硬件回调与 GPU 推理彻底解耦，WASAPI 硬件输出缓冲从 420 ms 级压至 ~32 ms，抗时钟漂移自动修剪积压、欠载自动 64 采样平滑淡入淡出，同时主控台与 Mini 置顶小条升级为真 30 ms 级实时输出波纹
- **音质链路全面升级**：
  - **静音鬼影底噪消除 + 长静音 GPU 节能快通路**：说话结束 240 ms 后平滑淡出至纯零，持续静默自动跳过声码器推理，开口首帧瞬时唤醒不吞字；SOLA 静音缓冲不再误搜噪声峰
  - **「智能稳声」开关**：轻度输入自动电平校准（稳在 HuBERT/RMVPE 最佳区间、不抬底噪、防削波）+ 孤立 1–2 帧 F0 八度劈叉抑制
  - **频段自适应 `De-Esser`**：升级为 5.5–9.5 kHz 齿音带通动态削峰，精准去齿音且完整保留 10 kHz+ 空气感；全套后处理改为 1D 单声道运算，CPU 开销减半
- **运行中无缝热切换 + 修复多项底层 Bug**：
  - 支持运行中热切模型（复用已加载 HuBERT/F0）、热切 `PM / RMVPE / FCPE` 算法与索引文件
  - 修复切换 `MME ↔ Windows WASAPI` 时未刷新内部设备列表导致的 `ValueError: is not in list` 历史 Bug（并支持截断名兼容匹配）
  - 「声线粗细 (Formant)」增加 150 ms 防抖，彻底消除拖动时连续抓 CUDA Graph 导致的卡顿与缓存耗尽
  - 精简移除冗余的开发者「音质诊断」旧弹窗，侧栏升级为「性能与日志」并新增 **`极速 | 均衡 | 高稳`** 一键延迟档位与实时负载率

## v3.0.1 更新

- **全新「静谧炭黑」夜间模式 + 一键秒切**：标题栏右上角新增 `☾ / ☀` 主题切换按钮，支持「静谧暖纸」与「静谧炭黑」双主题实时切换，自动持久化到设置并在下次启动保持；同步适配主窗口、Mini 置顶悬浮条、自定义滑块、波形胶囊、单选/复选框、下拉箭头与提示框
- **柔羽化光晕径向切换过渡**：切换主题时从 `☾ / ☀` 按钮中心向全屏漫开 460 ms 柔羽化光晕波纹（支持中途打断无缝衔接、Mini 悬浮条同步过渡），纯 GUI 线程绘制零影响实时音频延迟
- **支持自定义托盘/窗口图标**：自动优先加载同目录 `rvc_studio.ico` / `rvc_studio_icon.png`，未放置时回退内置暖墨声波矢量图标
- **细节修复**：修复主控台右上角 `变声 | 监听` 分段开关默认选中态高亮问题

## v2.9.0 更新

- **全新「静谧暖纸」桌面 UI**：无边框 16 px 圆角投影窗体 + 一体化标题栏 + 定制暖墨声波任务栏图标；按使用频率重构为「主控台 / 音频设备 / 性能与诊断」三页，窗口瘦身至 `1004×694` 且保留全部参数
- **Mini 置顶悬浮条（专为按键开麦 PTT 设计）**：`286×115` 极简置顶小条，内置 20 FPS 动态输出波形胶囊、`● 输出中 / ○ 可松麦` 实时状态、进/出双电平条与音调微调，直观判断变声延迟与松麦时机
- **侧栏模型管理升级**：自动隐藏 `.pth` 后缀，支持实时搜索、收藏置顶分组（★ `常用置顶` / `全部模型`）以及右键自定义中文显示昵称（仅改显示名、不动磁盘文件，自动持久化）

## v2.8.0 更新

- **修复实时后处理“假死”**：修复 `rvc_engine.py` 回调中 `outdata` 局部变量重绑定导致 DC 阻断、高音衰减 EQ、输出音量、语音听感与限幅器未写入声卡缓冲的严重缺陷
- **输入 80 Hz 高通 + 平滑噪声门**：新增前置 80 Hz 高通滤除低频嗡声/喷麦，噪声门升级为滞回 + 180 ms Hold + 80 ms 平滑 Release，避免硬切零咔哒与吞字尾
- **逐采样软拐点限幅**：替换原 300 ms 整块阶梯式限幅（`-2 dBFS` 以下透明直通，上限 `-0.5 dBFS`）
- **纯 GPU RMS 响度混合**：`F.avg_pool1d` 替代回调内 CPU `librosa.feature.rms` 与 GPU↔CPU 拷贝，并增加增益上限保护
- **模型切换自动匹配索引**：同时扫描 `assets/indices/` 与 `logs/*/added_*.index`，切换 `.pth` 时自动绑定匹配索引（无匹配则关闭），杜绝跨模型索引误用
- **诊断与状态修正**：修正 40 kHz 模型诊断 WAV 采样率头初始化顺序及延迟统计漏算 `crossfade_time` 的问题

## v2.7 beta 更新

- 音质诊断：输入/输出峰值、RMS、削波率、静音比例、F0 曲线与有效帧
- 诊断对话框：实时指标、F0 曲线、录制输入/输出 WAV、导出 JSON 报告
- 回调/推理延迟统计：avg / P95 / P99、溢出与欠载计数
- 设备热插拔监控：设备掉线自动停止并提示
- 配置原子保存与 .bak 自动回退
- 统一滚动日志：logs/rvc_studio_app.log

## 交接文档

项目现状、目录职责、版本改动、诊断数据、已知问题与下一步计划见：

**[docs/HANDOVER.md](docs/HANDOVER.md)**

## 这个仓库是什么 / 不是什么

| | |
|---|---|
| ✅ 包含 | PySide6 界面（`rvc_studio_qt.py`）、实时变声引擎（`rvc_engine.py`）、音质诊断（`audio_diagnostics.py`）、推理加速与 AI 降噪模块（`tools/fast_rtrvc.py`、`tools/gtcrn_denoiser.py`、`tools/denoise/gtcrn_simple.onnx`、`tools/cuda_graph.py`、`tools/file_io.py`、`tools/torchgate/`）、启动脚本（`run.bat`、`go-rvc-studio-qt-safe.bat`） |
| ❌ 不包含 | RVC 上游 `infer/` 与其余上游 `tools/`、`configs/`、HuBERT/RMVPE 预训练模型、`.pth` 声音模型、`.index` 索引 |
| 运行方式 | 放进已安装好的 RVC 根目录里运行，不是独立 exe |

![主控台界面（炭黑夜间模式）](screenshots/main_dark.png)

![主控台界面（暖纸浅色模式）](screenshots/main.png)

![Mini 置顶悬浮条（暗 / 亮）](screenshots/mini_dark.png) ![Mini 置顶悬浮条（暖纸）](screenshots/mini.png)

## 特性

- 模型 / 索引选择，支持过滤训练检查点
- 音频设备枚举，自动匹配常用设备
- 实时波形（可开关，自适应增益）
- 输入监听 / 输出变声即时切换
- 参数热更新：音调、声线、检索占比、响度、齿音
- 输入增益 / 输出音量
- 记住上次选择
- 运行日志、崩溃日志

## 环境要求

- Windows
- 已安装好的 RVC 运行环境（Python 3.10+，含 torch、librosa、sounddevice、faiss）
- PySide6：`pip install PySide6`

## 安装

把本仓库文件放进已安装好的 RVC 根目录（和 `assets/`、`configs/`、`runtime/` 同级，覆盖或补充 `tools/` 下的同名文件）：

```
RVC根目录/
├─ assets/weights/           ← 放你的 .pth 模型
├─ configs/                  ← 已存在
├─ infer/                    ← 已存在（上游）
├─ runtime/                  ← RVC 自带
├─ tools/                    ← 本仓库覆盖/新增 fast_rtrvc.py、gtcrn_denoiser.py、denoise/、cuda_graph.py、file_io.py、torchgate/
├─ rvc_studio_qt.py          ← 本仓库
├─ rvc_engine.py             ← 本仓库
├─ audio_diagnostics.py      ← 本仓库
├─ run.bat                   ← 本仓库（常规启动）
└─ go-rvc-studio-qt-safe.bat ← 本仓库（安全模式：关闭 CUDA Graph）
```

然后运行：

```bat
runtime\pythonw.exe -X utf8 rvc_studio_qt.py
```

或者双击 `run.bat`（排查 CUDA Graph 问题可双击 `go-rvc-studio-qt-safe.bat`）。

## 使用

1. 选择 `.pth` 模型（默认只列最终模型，勾选「显示训练检查点」可查看全部）
2. 选择音频设备（建议 MME 或 WASAPI）
3. 等日志出现「引擎就绪」后点「开始音频转换」
4. 需要看波形时勾选「显示波形」

参数说明：

| 参数 | 说明 | 是否需要重启 |
|---|---|---|
| 音调 | 变调半音数 | 实时 |
| 声线粗细 | formant 偏移 | 实时 |
| 检索占比 | index 检索强度 | 实时 |
| 响度因子 | 响度混合比例 | 实时 |
| 齿音抑制 | de-esser 强度 | 实时 |
| 输入增益 / 输出音量 | 音量倍数 | 实时 |
| 采样长度 / 淡入淡出 / 额外推理 | 缓冲区参数 | **需要重启音频** |

## 免责声明

- 本项目不提供、不分发任何声音模型或音频素材。
- 使用者需自行确保所使用的模型与音频拥有合法授权。
- 请勿将本工具用于冒充他人、侵犯他人声音权益或任何违法用途。
- 因使用本工具产生的法律责任由使用者自行承担。

## 致谢

- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — 推理引擎来源
- [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) & [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) — 16 kHz 轻量流式 AI 降噪模型（MIT License）
- [歸藏设计](https://github.com/op7418/dsh-guizang-design) — 界面配色与设计规范参考

## License

MIT，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
