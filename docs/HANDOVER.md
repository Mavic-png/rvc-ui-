# RVC Studio 项目简介与交接文档

最后更新：2026-12-13
当前主线版本：v3.1.14（已含效果机架、实时监听、FP16/FP32 精度切换、CUDA Graph 开关、自动化回归测试与性能/安全加固）

---

## 1. 项目是什么

RVC Studio 是 RVC 实时变声引擎的 PySide6 桌面客户端。

它不包含 RVC 本体，也不是独立 exe。使用方式是把本仓库的界面、引擎与补丁文件放进一个已经装好的 RVC 根目录，由 RVC 自带的 `runtime` 提供 Python、torch、CUDA、HuBERT、RMVPE 等依赖。

```
RVC 根目录/
├─ assets/weights/             .pth 声音模型
├─ configs/                    RVC 配置（上游）
├─ infer/                      RVC 推理代码（上游）
├─ runtime/                    RVC Python 环境
├─ tools/                      RVC 工具（上游）+ 本仓库模块（fast_rtrvc.py / gtcrn_denoiser.py / denoise/ / cuda_graph.py / file_io.py / torchgate/）
├─ rvc_engine.py               本仓库：实时引擎
├─ rvc_studio_qt.py            本仓库：界面
├─ audio_diagnostics.py        本仓库：音质诊断采集
├─ run.bat                     本仓库：常规启动脚本
├─ go-rvc-studio-qt-safe.bat   本仓库：安全模式启动（关闭 CUDA Graph）
└─ diagnostics/                运行时生成的诊断录音与报告
```

### 包含

- PySide6 界面（`rvc_studio_qt.py`）
- 实时音频回调、RVC 推理调用、SOLA 拼接（`rvc_engine.py`）
- 音高/共振峰/Index Rate/RMS/齿音/降噪等参数下发
- 音质诊断采集与报告导出（`audio_diagnostics.py`）
- CUDA Graph 加固、GPU FP16 索引与 RMVPE 置信度加速子类、GTCRN 轻量 AI 降噪与文件编码补丁（`tools/fast_rtrvc.py`、`tools/gtcrn_denoiser.py`、`tools/denoise/gtcrn_simple.onnx`、`tools/cuda_graph.py`、`tools/file_io.py`、`tools/torchgate/`）
- 启动脚本（`run.bat`、`go-rvc-studio-qt-safe.bat`）
- 配置持久化、设备监控、日志

### 不包含

- RVC 上游核心推理代码（`infer/`）及除上述补丁外的上游 `tools/`、`configs/`
- HuBERT / RMVPE 预训练模型
- `.pth` 声音模型、`.index` 索引
- 独立安装包或 exe

---

## 2. 仓库与当前状态

```
GitHub   https://github.com/Mavic-png/rvc-ui-
上游     https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
分支     main
当前版本 v3.0.12（严格按 +0.0.1 逐版递增并与 GitHub Release 同步）
Release  v3.0.12
```

> 注：早期 `v2.6–v2.7 beta` 历史提交基准已归档保留于 Git 历史，本机安装路径与回滚说明见文末「[11. 本机环境速查](#11-本机环境速查)」。

---

## 3. 文件职责、环境变量与修改红线

| 文件 / 路径 | 职责 |
|---|---|
| `rvc_studio_qt.py` | 全部桌面界面、双主题与径向过渡、Mini 悬浮条、托盘卡片、全局热键、设置原子加载/保存 |
| `rvc_engine.py` | 10 ms 异步环形缓冲回调、RVC 推理调度、20 ms SOLA、实时降噪热切、气口柔化、EQ、限幅、延迟统计 |
| `tools/fast_rtrvc.py` | 子类化加速引擎（GPU FP16 索引、中文路径、RMVPE 置信度门控、清音保护、FP32/相位锁相运行时热补丁） |
| `tools/gtcrn_denoiser.py` | 16 kHz 因果轻量 AI 输入降噪器（配合 `tools/denoise/gtcrn_simple.onnx`） |
| `tools/updater.py` | 内置自动更新、GitHub 全历史版本号切换、HTTPS/路径/体积边界校验、无 pycache 污染备份与回滚引擎（零第三方依赖） |
| `tools/fx_rack.py` / `tools/fx_rack_widget.py` | 跨 RVC 前后级 12 模块实时 DSP 效果机架与拖拽 UI（链内统一 float64、防抖持久化与原地参数更新） |
| `tools/calibrator.py` / `tools/calib_dialog.py` / `tools/offline_dialog.py` | HuBERT 浅层声纹自动校准与离线高音质批量变声 |
| `tools/launcher.py` | 跨编码启动器与 PySide6 自动检测 |
| `tests/` | 自动化回归测试套件（DSP 效果机架、GTCRN、校准、环形缓冲/耳返重采样、CUDA Graph、更新器安全与原子 IO） |
| `audio_diagnostics.py` | 历史离线单声道峰值/RMS/F0 分析模块（`v3.0.2` 起主界面不再调用） |
| `tools/cuda_graph.py` | CUDA Graph 抓图上限（默认 16）、同步淘汰与失败退回 eager |
| `tools/file_io.py` | 文本读取编码兼容辅助 |
| `tools/torchgate/` | 实时降噪门限模块 |
| `run.bat` / `go-rvc-studio-qt-safe.bat` | 常规启动 / 安全模式启动（设置 `RVC_CUDA_GRAPH=0`） |
| `tools/exe_launcher.py` / `build_exe.bat` | 带图标的无黑框 `RVC Studio.exe` 启动器入口与 PyInstaller 一键打包脚本（轻量启动器，仍依赖 RVC 根目录 `runtime\`，不是独立大包 exe） |
| `rvc_studio_qt_settings.json` / `.bak` | 脚本同目录下的用户配置与热备份（运行时生成） |
| `logs/rvc_studio_app.log` | 统一滚动应用日志（2 MB × 3，运行时生成） |
| `logs/realtime_crash.log` | 音频回调崩溃日志（失败时回落 `%TEMP%\rvc_realtime_crash.log`） |
| `diagnostics/` | 诊断 WAV/JSON（运行时生成） |
| `docs/` | 崩溃排查（[2026-11-12-rvc-cuda-crash.md](2026-11-12-rvc-cuda-crash.md)）与本交接文档 |

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RVC_DIR` | 自动探测脚本目录/上级 | 显式指定含 `assets/` 与 `configs/` 的 RVC 根目录 |
| `RVC_CUDA_GRAPH` | `1` | 设为 `0` 时关闭 CUDA Graph（对应 `go-rvc-studio-qt-safe.bat`） |
| `RVC_CUDA_GRAPH_MAX_CAPTURES` | `16` | CUDA Graph 最大抓图数量上限，防止滑杆拖动爆显存/卡顿 |
| `RVC_FULL_FP32` | 自动（≥ 6 GB 显存启用） | 设为 `1`/`0` 可显式开关全链路 FP32（HuBERT + RMVPE + `net_g`） |

### 修改红线（工程约束）

详见 [2026-11-12-rvc-cuda-crash.md](2026-11-12-rvc-cuda-crash.md)，后续改动必须遵守：

1. **回调异常禁止逃出 cffi**：`audio_callback` 必须兜底捕获全部异常，输出静音、写崩溃日志并通知界面，绝不能把 Python 异常抛给 PortAudio C 回调。
2. **停流必须等待 `_cb_lock`**：`stop_stream()` 必须等正在执行的回调退出后再释放或替换 CUDA 缓冲，防止 use-after-free。
3. **CUDA Graph 抓图与 `empty_cache()` 串行**：销毁图前必须 `torch.cuda.synchronize()`，并用同一把锁串行化抓图与清缓存。
4. **诊断只读且不改上游 `infer/rtrvc.py`**：F0 通过包装 `self.rvc.get_f0` 获取，`diagnostics.feed()` 严禁修改音频样本或持有重锁。

---

## 4. 已实现功能

### 4.1 基础

- 模型 `.pth` / 索引 `.index` 选择，过滤训练检查点
- 音频设备枚举、Host API 切换
- 实时波形、输入监听/输出变声切换
- 参数热更新：音调、声线、Index Rate、RMS 混合、齿音、EQ、输入/输出增益
- 每个模型独立保存参数预设（v2.6）
- 设置持久化、崩溃日志

### 4.2 v2.7 新增

**延迟与稳定性**

- 回调耗时、推理耗时、回调周期
- 平均 / P95 / P99
- 输入溢出 / 输出欠载计数
- 状态卡片显示「处理平均 / P95 / P99 / 溢出欠载」

**配置安全**

- 设置文件临时写入 → JSON 校验 → `.bak` 备份 → `os.replace`
- 主设置损坏时自动回退 `.bak`
- 统一滚动日志：`logs/rvc_studio_app.log`（2 MB × 3）

**设备监控**

- 运行时每 2.5 秒检查当前 Host API 下的输入/输出设备
- 输入、输出分别按设备能力检查
- 掉线后停止音频流、写日志、界面提示

**音质诊断**

- 输入/输出峰值、RMS、削波样本数/削波率
- 输入/输出静音比例
- F0 曲线、有效帧比例
- 诊断对话框：实时指标、F0 曲线、朗读文本、复制文本
- 录制输入/输出双声道 WAV，最长 60 秒
- 自动保存到 `diagnostics/`，同时生成 JSON
- 报告包含模型、F0 算法、Index Rate、Pitch、Formant、降噪开关

### 4.3 v2.8.0 新增

- **修复实时后处理写入**：`rvc_engine.py` 回调改为局部变量 `y` 处理完后再 `outdata[:] = y` 原地写回，使 DC 阻断、高音衰减 EQ、输出音量、语音听感与限幅器真正在实时声卡输出中生效
- **输入 80 Hz 高通 + 平滑噪声门**：前置 80 Hz 二阶高通滤除低频噪声；噪声门升级为 4 dB 滞回 + 180 ms Hold + 80 ms 平滑 Release
- **逐采样软拐点限幅**：`-2 dBFS` 以下透明直通，上限 `-0.5 dBFS`，消除原整块阶梯咔哒
- **纯 GPU RMS 响度混合**：`F.avg_pool1d` 替代回调内两遍 CPU `librosa.feature.rms` 与 GPU↔CPU 同步，并增加 `2.5x` 增益上限
- **模型切换自动匹配索引**：`rvc_studio_qt.py` 同时扫描 `assets/indices/` 与 `logs/*/added_*.index`，切换模型自动绑定对应索引（无匹配则关闭）
- **诊断与状态修正**：修复 40 kHz 模型诊断采样率初始化顺序与 `status()` 延迟统计字段名（`crossfade_time`）

### 4.4 v2.9.0 新增

- **「静谧暖纸」全量 UI 重构**：无边框 16 px 圆角投影窗体、自定义品牌声波图标与 Windows `AppUserModelID` 任务栏适配、三页分页架构（主控台 / 音频设备 / 性能与诊断）
- **Mini 置顶悬浮条**：`286×115` 可拖动置顶条，按 50 ms 子块 20 FPS 驱动实时输出波形胶囊、`● 输出中 / ○ 可松麦` PTT 状态提示、进/出双电平条与音调 `−/+` 微调
- **侧栏模型管理**：去 `.pth` 后缀、实时搜索、收藏置顶分组（`pinned_models`）、右键设置自定义显示昵称（`model_aliases`，自动持久化到 `rvc_studio_qt_settings.json`）

### 4.5 v3.0.1 新增

- **「静谧炭黑」夜间模式与双主题引擎**：引入 `THEMES` 令牌表与 `build_qss()` 动态主题构建，新增右上角 `☾ / ☀` 一键切换按钮，主题选择自动持久化（`theme` 字段）
- **柔羽化径向过渡动效**：`ThemeTransitionOverlay` 在切换主题时从按钮中心以 460 ms `InOutCubic` 柔羽化光晕波纹漫开，不阻塞鼠标且支持中途连续切换无缝衔接，Mini 置顶小条同步过渡
- **自定义图标回退机制**：`make_app_icon()` 优先加载同目录 `rvc_studio.ico` / `rvc_studio_icon.png`，未配置时回退内置矢量图标，避免公共仓库包含第三方素材
- **细节与控件补全**：新增深/浅双套矢量下拉箭头、自定义 `QRadioButton` 指示器与 `QToolTip` 主题适配，修复主控台 `变声 | 监听` 分段开关默认选中态高亮
- **版本命名约定**：自 `v3.0.1` 起按 `0.0.1` 步长迭代（`v3.0.1` → `v3.0.2` → …）

### 4.6 v3.0.2 新增

- **P2 异步低延迟音频引擎**：`_AudioRingBuffer` + `10 ms` PortAudio 极速回调 + 独立高优先级 GPU 推理线程 `_worker_loop()`，WASAPI 硬件缓冲从 420 ms 级降至 ~32 ms；内置抗双时钟漂移积压修剪与欠载 64 采样平滑淡入淡出，声卡回调直接产出真实时 30 ms 波形与电平
- **P0/P1 音质与效率升级**：输出后门限（240 ms Hold + 45 ms 淡出）+ 长静音声码器旁路、SOLA 静音防误对齐、输入轻度自动稳声（AGC）+ F0 孤立八度劈叉抑制、5.5–9.5 kHz 频段自适应 `DeEsser`、1D 单声道后处理链、移除 `_WsolaShifter` 与 `librosa` 冗余依赖
- **实时热切与 Bug 修复**：支持运行中热切模型/F0 算法/索引；修复切换 Host API（如 MME→WASAPI）未同步引擎设备表的历史 `ValueError`；`formant` 150 ms 防抖避免打爆 CUDA Graph 缓存；修复无索引拉 `index_rate` 报错与关闭详细波形误伤 Mini 条的问题
- **界面精简**：移除冗余「音质诊断」旧弹窗与回调 `AudioDiagnostics.feed` 开销，改为「性能与日志」页并新增 `极速 | 均衡 | 高稳` 一键延迟档位与实时负载占比

### 4.7 v3.0.3 新增

- **10 ms 瞬时静音与内存耳机试听**：`VoiceEngine.set_muted()` 在 10 ms 回调内平滑淡入淡出断麦；`start_audition()` / `stop_audition()` 在静音前采样内存流并通过 `resolve_monitor_device()` 自动避开虚拟麦直出真实耳机回放（零磁盘写入、静音可悄声自检）
- **Windows 原生全局热键**：通过 `RegisterHotKey` + `QAbstractNativeEventFilter` 监听 `WM_HOTKEY`（默认 `Ctrl+Shift+M` 静音、`Ctrl+Shift+V` 变声/原声，支持 `HotkeyButton` 录制重绑、冲突提示与持久化，无键盘钩子）
- **系统托盘驻留 & 自动开麦**：`QSystemTrayIcon` + 动态右键菜单（启停/静音/原声/收藏模型热切/Mini/主题/彻底退出），支持关闭最小化到托盘与启动自动开麦
- **Mini 置顶小条手感打磨**：记忆上次位置（`mini_pos`）、18 px 屏幕边缘磁吸、状态胶囊单击静音、右键菜单支持切换常用模型与 4 档透明度（`mini_opacity`）

### 4.8 v3.0.4 新增

- **定制悬浮托盘面板（`TrayPopover`）与无黑角右键菜单**：替换系统原生托盘 `QMenu`，支持 14 px 透明圆角阴影、`refresh_theme()` 就地刷新与 380 ms 径向波纹主题切换动效；`_style_popup_menu()` 统一消除 Mini 小条与模型列表右键菜单的 Windows 方角黑边
- **矢量自绘标题栏控件**：新增 `ThemeToggleButton`（精确双圆弧新月 / 8 芒太阳）与 `MiniModeButton`（画中画小条图标并移至最小化/关闭键旁），释放侧栏模型列表高度
- **首次关闭记忆确认弹窗（`CloseConfirmDialog`）**：持久化 3 态 `close_action`（`ask` / `tray` / `quit`），未记忆时弹窗确认并支持在「音频设备」分段条中随时更改
- **监听设备选取与试听链路修复**：`VoiceEngine.resolve_monitor_candidates()` 优先 WASAPI 48 kHz + 级联回退、`play_audition()` 新增人声峰值检查与 80 ms 尾音补齐、新增 `play_test_tone()` 测试音；修复 `EngineWorker` 覆盖 `engine._log_cb` 导致启动后日志信号报 `Signal source has been deleted` 的缺陷；UI 升级为 `监听设备` 下拉框 + `测试声音` 按钮 + 主控台右键 `试听` 快切菜单

### 4.9 v3.0.5 新增

- **GPU FP16 常驻矩阵索引检索 + 中文路径全支持（`tools/fast_rtrvc.py`）**：
  - 子类化上游 `infer.rtrvc.RVC` 为 `FastRVC`（零修改上游 `infer/rtrvc.py`），通过 Python 二进制读取 + `faiss.deserialize_index` 彻底解除 Windows 中文 `.pth` / `.index` 路径限制
  - 中等及以下索引（FP16 ≤ 256 MB，约覆盖 ≤ 512 MB 磁盘 `.index`）常驻显存，采用 `0.5*||db||² - q·dbᵀ` FP16 精确 Top-8 检索，零 GPU↔CPU 同步且杜绝 IVF `nprobe=1` 空桶失效；超大索引自动回退 CPU FAISS，并新增 v1/v2 维度不匹配防护
  - RTX 4070 SUPER 实测纯 GPU 索引检索仅 **0.50 ms**（`N=10k`）/ **0.78 ms**（`N=90k`），全链路 `infer()` 约 **14.8–15.2 ms**；「性能与日志」页实时显示 `GPU FP16 / CPU FAISS / 关闭`
- **RMVPE 真实逐帧置信度（`max_prob`）门控**：
  - 在 `FastRVC.get_f0_rmvpe()` 中直取 `extract_mel → mel2hidden` 显著性峰值 `max_prob`（不修改上游 `infer/rmvpe.py`），结合跨块高置信参考音高对 `max_prob < 0.10` 的弱音半频塌陷（> 4 st 骤降）进行插值/保持门控，受主控台「智能稳声」开关联动控制；实测大小声交替语料 C 下 `<190 Hz` 半频塌陷帧减少约 28%
- **10 ms 回调零 NumPy 分配重构**：
  - `_AudioRingBuffer` 新增原地读取 `read_into(out_buf)`（保留锁以确保与推理线程 `trim_to()` 并发安全）；`audio_callback` 复用预分配 `_cb_in_buf` / `_cb_out_buf` / `_fade_in_64` / `_fade_out_64` 与 `np.dot` RMS，5000 次并发压测零异常、100 次稳态回调零 NumPy 数组分配
- **16 kHz 因果轻量 AI 输入降噪（`tools/gtcrn_denoiser.py` + `tools/denoise/gtcrn_simple.onnx`）**：
  - 内置 523 KB MIT 协议 GTCRN 流式 ONNX 模型（运行于既有 `onnxruntime` CPU 单线程，零显存占用、零 CUDA Graph 干扰），任意块长拼接误差 `0.00e+00`，实测底噪抑制 **32–33.8 dB**、干净人声相关性 **0.9998**，消除 `TorchGate` 音乐噪声/水声伪影；`rms_mix_rate` 直接对齐降噪后 16 kHz 特征；权重缺失或直通监听模式下自动无缝回退 `TorchGate`

### 4.10 v3.0.6 新增（Hi-Fi 音质引擎 · 零侵入运行时注入）

- **运行时无侵入热补丁 `net_g`（`tools/fast_rtrvc.py` `_patch_net_g_hifi` / `_patch_sinegen_hifi`）**：不修改上游 `infer/module/models.py`，加载模型时幂等挂载：
  - `net_g` 默认全精度 **FP32** 声码器（动态范围 60 dB → 140 dB，RTX 4070 SUPER 实测单块 ~22.0 ms / P95 23.9 ms）
  - `SineGen` 泛音相位锁相（取消每块 `rand_ini` 随机跳相）+ 10 ms 线性平滑 U/V 切换
  - `Flow` 滑动一致隐变量噪声缓冲 `cache_noise_z` + `HiFiGAN` 右前瞻上下文解码（`dec_right_pad` ≤ 4 帧，精确裁回 `return_length2 * upp`）
- **真实清音 `f0 = 0` + 离线同源 `Protect`**：`FastRVC._bridge_short_unvoiced()` 仅桥接浊音内部 ≤ 30 ms 微断层，真实清辅音与气口保留 `f0 = 0`；`infer()` 先提 F0 再执行 GPU 索引与 `protect`（默认 `0.33`），UI 主控台新增 `清音保护 (Protect)` 实时滑块
- **广播级重采样 + 20 ms 宽窗 SOLA + 前瞻上下文**：`rvc_engine.py` 与 `fast_rtrvc.py` 全部升级 `sinc_interp_kaiser (width=16, rolloff=0.975)`；`sola_search_frame = 2 * zc`（20 ms，覆盖低至 50 Hz）；新增 `lookahead_time`（`0–100 ms`）及「性能与日志」页 `极速 (0ms) | 均衡 (30ms) | 高音质 (60ms)` 预设
- **句尾持续气口柔化 + 稳声优化**：`rvc_engine.py` 新增纯 GPU 110 ms 居中持续清音检测 `_apply_breath_tamer()`（仅对 ≥ 110 ms 低电平句尾换气下压 `-9.5 dB`，≤ 80 ms 字词清辅音零损失，受「智能稳声」联动控制）；输入 AGC 门槛调至 `-42 dBFS`、增益上限 `2.9×`

### 4.11 v3.0.7 新增（源码深度审查 Bug 修复与边界加固）

- **修复 GTCRN 输入重采样右边界振铃（`rvc_engine.py`）**：`use_ai_nr` 分支改取左右各保留 10 ms（160 点）Kaiser-Sinc 过渡带的纯净中间段 `res_16k[:self.block_frame_16k]`，消除重采样右边缘零填充衰减脉冲送入有状态 GTCRN 导致的周期性微抖动，并同步在 `status()` 准确补计 +10 ms 算法延迟
- **加固无 F0 模型与负共振峰边界长度（`tools/fast_rtrvc.py` & `rvc_engine.py`）**：`_patch_net_g_hifi` 改用 `math.ceil` 计算 `n_res_dec` 并在解码后按 `o.shape[-1] // n_res_dec` 兜底推断 `upp`（彻底兼容无 `dec.upp` 属性的 nono 模型），同时在 `FastRVC.infer()` 末尾与 `resampler2` 输出后增加精确长度齐平保护，杜绝负共振峰 + 右前瞻偶发差 1–2 采样导致 SOLA 越界停流
- **修复 `crossfade_time > 0.04s` 隐性滞后与原声直通相位重影（`rvc_engine.py`）**：`input_wav` 分配统一改用 `sola_buffer_frame`（消除默认 0.05 s crossfade 多出 10 ms 排队延迟）；`im` 原声直通改取最新采样段并跳过 SOLA 搜索，消除滞后与相位重影
- **预热状态清理 + 模型预设解耦 + GPU 张量缓存**：`prewarm_cuda_graph` 结束时重置 `_conf_pitch_ref_semi` 与 `cache_noise_z`，避免 220 Hz 预热测试音污染首 2 秒 RMVPE 置信度参考；`model_presets` 仅保存声线类滑块（`VOICE_PRESET_KEYS`），运行中切换模型不再误改缓冲/增益并误弹重启提示；缓存 `FastRVC` 的 `_sid_tensor` / `_plen_cache` 并统一 `EngineConfig.sg_wasapi_exclusive` 命名

### 4.12 v3.0.8 新增（交互闭环与生命周期边界修复）

- **输入/输出降噪零重启热切换**：`VoiceEngine.set_noise_reduce()` 在 `_cb_lock` 内原子更新开关并重置 `ai_denoiser` / `nr_buffer` / `input_wav_denoise` / `output_buffer`；UI 将 `chk_in_nr` / `chk_out_nr` 的 `toggled` 信号直接绑定至该方法，运行中勾选即刻生效
- **修复开降噪下 `vc ↔ im` 秒切缓冲陈旧**：`im` 原声直通跳过 TorchGate 历史缓冲直接输出最新采样；`_process_block` 跟踪 `_last_fn`，检测到 `im → vc` 切换时自动重置 `ai_denoiser` 与 `nr_buffer`，消除切回变声时的旧状态杂音
- **修复 `lbl_restart` 文案污染与设备监控耦合**：`start_engine()` 锁定 `self._active_route = (host, in_dev, out_dev)`，`_check_devices()` 仅监控实际运行路由并在断连时于主控台显示 `● 设备已断开`；调整缓冲滑块时显式恢复缓冲重启文案，「音频设备」页新增运行中修改路由的 `lbl_dev_restart` 提示
- **修复预热期间关闭退出流泄漏竞态**：`closeEvent()` 改为先等待 `EngineWorker` 与热切线程退出，再无条件执行 `stop_engine()` / `engine.stop_stream()`，杜绝预热尚未结束时点关闭导致的声卡流遗留

### 4.13 v3.0.9 新增（显存/CUDA Graph 释放与边界竞态封版加固）

- **热切/重启模型显式销毁旧 CUDA Graph 并破除自引用环（`rvc_engine.py`）**：新增 `VoiceEngine._release_old_rvc(old_rvc, new_rvc)`，解除 `get_f0`、`l_sin_gen.forward` 与 `net_g.infer` 的 `MethodType` 闭环引用，并在 `_cb_lock` 锁内同步调用 `clear_cuda_graph_cache()` 释放旧 `net_g` / `resampler` / `resampler2` 的 CUDA Graph 私有显存池（兼容 `start_vc()` 同 `.pth` 复用 `net_g` 与 `hot_switch_model()` 停流早退分支）
- **`_process_block()` 全程统一 `cur_fn` 快照（`rvc_engine.py`）**：将 `_use_ai_input_nr(cur_fn)`、静音快通路、输出降噪、音量包络、气口柔化、SOLA 跳过与输出门控全部对齐至块首捕获的 `cur_fn`，杜绝热键在单块推理中途切模式导致 `im` 短块误入 `vc` 的 SOLA 搜索引发越界
- **待机降噪日志与 UI 热切体验打磨（`rvc_engine.py` & `rvc_studio_qt.py`）**：待机态切换输入降噪时不再误报 `（TorchGate）`；`_fill_models()` 刷新时保留外部浏览导入的 `.pth` / `.index` 绝对路径；运行中切换模型在启动 `_hot_model_timer` 前主动取消 `_formant_timer` 与 `_pending_formant`，避免旧模型在被替换前白抓一张多余的 CUDA Graph

### 4.14 v3.0.10 新增（全链路热路径降负、原生 FP32 权重与竞态彻底收口）

- **真正 23-bit 原生 FP32 声码器权重（`tools/fast_rtrvc.py`）**：`FastRVC.__init__` 加载 `net_g` 时通过 `is_half=False` 代理配置避开上游 `RVC.__init__` 的 `.half() → .float()` 截断（HuBERT / RMVPE 仍保持 FP16），完整保留 `remove_weight_norm()` 融合后的原生 FP32 权重精度；并对损坏 `.pth` 导致的 `net_g is None` 显式抛错
- **消除推理热路径隐性 GPU↔CPU 同步（`tools/fast_rtrvc.py` & `rvc_engine.py`）**：移除已废弃的 `last_pitchf` 每块回传；将八度劈叉清洗前置至 `FastRVC.get_f0_post()` CPU numpy 阶段（`FastRVC` 不再包一层回传闭环）；按 shape 缓存 GPU `padding_mask`；SOLA 用 `_sola_has_energy` 替代 `torch.dot` 前置同步；长静音且 SOLA 归零后直接返回预分配零块跳过后端 DSP
- **UI 主线程高频 GIL 降负与托盘休眠（`rvc_studio_qt.py`）**：`set_widget_prop()` 与 `MiniFloatingBar.sync_meta()` 全部幂等判重，消除每秒 33–66 次冗余 QSS `unpolish/polish`；主窗与 Mini 条均不可见时自动暂停 `show_scope` 拷贝与 33 Hz 波形轮询；`SmoothWavePill` 改用 `math.sin` 并在静默归平时跳过重绘；`log_view` 设 500 行上限
- **并发竞态修复与热插拔补强（`rvc_engine.py` & `rvc_studio_qt.py`）**：运行中将 `Index` 滑块从 0 拖高时自动走异步 `HotTaskWorker` 加载索引（不卡 UI 且在 `_cb_lock` 内原子切换）；修复 `_worker_loop` 多卡 `torch.cuda.set_device` 字符串判定、`FastRVC.infer` 单块 `formant/pitch` 快照、`DeEsser` 懒重置、跨版本索引维度不匹配精准提示、`im` 延迟统计虚高、`_handle_engine_error` 漏停定时器；待机「重载设备列表」先刷新 PortAudio 支持新插 USB 设备，运行中 `_check_devices` 补检 `stream.active`

### 4.15 v3.0.11 新增（对称声码器上下文、0-cent 音准修正与全链路 FP32）

- **HiFiGAN 左右对称 40 ms 上下文 + `0-cent` 精准音准补偿（`tools/fast_rtrvc.py`）**：利用 `flow` 已算好的左侧上下文向 `GeneratorNSF` 前导送入 `dec_left_pad = 4` 帧（与 `dec_right_pad` 构成对称双向 40 ms 感受野，**0 ms 额外音频延迟**），解码后精确裁切左/右扩展段；同时修复开 `formant` + 开 `lookahead` 时 `n_res` 整数取整导致的 ~55 cents 歌唱偏音问题，通过精确 `pitch_corr = (n_res_dec / dec_len) * (length / rl2)` 将中位音准误差从 `-54.9 cents` 归零至 `-0.5 cents`（F0 与 nono 模型同步支持）
- **自适应全链路 FP32（HuBERT + RMVPE + `net_g`）+ RMVPE ≥ 630 ms 历史窗 + `padding_mask=None`**：显存 ≥ 6 GB 的 CUDA 显卡默认全链路运行于原生 FP32（低显存卡自动回落 HuBERT/RMVPE FP16 同时保留原生 FP32 `net_g`，亦支持 `RVC_FULL_FP32=0/1` 覆盖）；短块低延迟档位下 RMVPE 保底提供 ≥ 630 ms（10080 点）历史上下文避免 BiGRU 短窗整八度掉帧；向 `extract_hubert_features` 直接传 `padding_mask=None` 彻底省去上游 `torch.any().item()` 隐性 GPU→CPU 同步；实测唱歌与离线金标 Log-Mel 距离降低 **28.5%**，RTX 4070 SUPER 单块仅 ~21.8 ms

### 4.16 v3.0.12 新增（内置自动更新、历史版本号选择与本地备份回滚）

- **零依赖更新与回滚引擎（`tools/updater.py`）**：语义化版本比较（`v3.0.12 > v3.0.11 > v3.0.9`）、GitHub Releases API + Atom Feed 双路拉取（自动继承系统代理，可选加速镜像前缀）；下载 tag 归档后严格按白名单（含 Zip-Slip 防护）解压至临时目录并对全部 `.py` 执行 `py_compile` 预校验，校验通过后自动备份至 `backups/`（保留最近 5 份）并原子 `os.replace` 替换，出错自动回滚，绝不触碰用户配置、声音模型与上游 `infer/`
- **客户端更新与版本选择器（`rvc_studio_qt.py`）**：启动延迟 2.8 s 静默检查新版本（可在设置关闭），发现新版时在侧栏版本标识旁展示可点击 `↑ vX.X.X` 胶囊；「音频设备」页新增「版本与自动更新」卡片，支持下拉选择任意历史 Release、预览更新日志、一键升级/降级、断网一键恢复本地备份，以及先释放单实例 `QLockFile` 锁再原地自重启

---

## 5. 音质诊断（历史模块归档）

> 注：`v3.0.2` 起已移除主界面「音质诊断」旧弹窗与回调 `AudioDiagnostics.feed()` 负载，日常延迟/溢出/负载观测已统一收敛至左侧栏「性能与日志」页，试听自检改为「主控台 → 试听」内存直出耳机；`audio_diagnostics.py` 仅作为离线分析工具留存。

```
1. 先在主界面点「开始音频转换」
2. 确认诊断窗口里「采集块数」在增加
3. 点「开始录制诊断音频」
4. 对着麦克风朗读窗口内 A/B/C 测试文本
5. 点「停止录制」
```

停止后自动保存：

```
diagnostics/diag_YYYYMMDD_HHMMSS_<f0>_nr<in><out>_idx<NNN>.wav
diagnostics/diag_YYYYMMDD_HHMMSS_<f0>_nr<in><out>_idx<NNN>.json
```

示例：

```
diag_20261127_025052_rmvpe_nr00_idx010.wav
```

WAV 为双声道：左 = 输入，右 = 输出。

### 实现方式

- 引擎在 `_process_audio` 末尾调用 `self.diagnostics.feed(raw_in, outdata, f0)`：
  - `raw_in` 为经过 `pre_shift` 与 `input_gain` 后的单声道信号（位于门限/降噪前，并非声卡裸输入）
  - `outdata` 为经过齿音抑制、DC 阻断、EQ、输出增益、语音模拟与限幅器后的最终输出（多声道时取第 0 声道统计与录制）
- F0 通过包装 `self.rvc.get_f0` 获取，不修改上游 `infer/rtrvc.py`
- RVC 不提供真实 F0 置信度，因此只记录「有效帧比例」，不伪造置信度
- 诊断只采集统计，不修改音频样本
- 点击「开始录制诊断音频」时 `start_recording()` 会先调用 `reset()` 清空前序统计，连续多段对照录制互不污染；JSON 报告已记录模型、索引、F0、Index Rate、Pitch、Formant、降噪、缓冲长度与增益/DSP 开关等完整实验上下文

---

## 6. 已做测试与发现

### 6.1 验证情况

已通过：

- Python 语法编译
- engine 导入、`stats_snapshot()` 计算
- 诊断模块独立喂数据（含多声道输出抽取、开始录制重置统计）、WAV 写入、JSON 导出
- 诊断对话框离屏创建与完整实验上下文导出
- 设置原子保存
- 诊断自动保存（WAV + JSON 成对生成）

可复跑的离屏回归命令（在 RVC 根目录执行）：

```bat
runtime\python.exe -m py_compile rvc_engine.py rvc_studio_qt.py audio_diagnostics.py
set QT_QPA_PLATFORM=offscreen && runtime\python.exe -c "import rvc_studio_qt, audio_diagnostics; print('import ok')"
```

尚未完成实机验证：

- 真实声卡下长时间运行稳定性
- 设备热插拔实际表现
- 诊断开启对 P99 / 溢出计数的影响
- F0 曲线在游戏语音场景下的实际观感

### 6.2 第一轮基线数据（2026-11-27）

3 段录音固定参数为：

```
RMVPE / Index 0.10 / Pitch +15 / Formant +0.25 / 输入输出降噪全关
模型 xinxin.pth / Host API MME / sr_device 48 kHz
block_time 0.30s / crossfade 0.01s / extra 2.50s / threhold -60
rms_mix_rate 0.32 / eq_high 3 dB / deess 0 / voice_sim 0 / 输入输出增益 1.0
```

> 注：当时配置中的 `index` 指向 `logs/shi_clean48/added_IVF256_Flat_nprobe_1_shi_clean48_v2.index`（与 `xinxin.pth` 为跨模型组合），第二轮对照实验前请先核对是否改为同模型索引或设为 `0` 对照。

| 文件 | 时长 | 输入峰值 | 输出峰值 | 削波 | F0 有效帧 |
|---|---|---|---|---|---|
| diag_…025052 | 27.0s | 0.257 | 0.324 | 0 | 28.3% |
| diag_…025121 | 20.1s | 0.257 | 0.324 | 0 | 35.2% |
| diag_…025136 | 11.6s | 0.257 | 0.324 | 0 | 37.5% |

观察：

- 输入电平偏低（峰值约 0.26，RMS 0.011–0.014），无削波
- 静音比例 66%–75%，F0 有效帧偏低，与停顿多有关
- A/B 输出频谱主峰约 270–282 Hz，符合输入约 120 Hz +15 半音的预期
- C（大小声交替）输出主峰约 167–168 Hz，与 F0 曲线中位数约 236 Hz 不一致，疑似音高不稳定或分析窗口问题，需要复测
- 3 段录音的输入/输出峰值完全一致（`0.257` / `0.324`），是因为旧版 `start_recording()` 未调用 `reset()` 导致峰值跨段累计；同时该批 JSON 的 RMS 显示为 `0.0`（旧版取最后一个静音块所致）。这两项均已在当前版本修复，旧 JSON 仅可参考部分字段，需按新版本重新采集对照数据

### 6.3 尚未完成的关键对照

```
F0 算法：RMVPE / FCPE / PM
降噪：输入开、输出开、都开、都关
Index Rate：0 / 0.25 / 0.5 / 0.75
```

没有这些对照，无法判断电音感来自 F0、降噪还是模型本身。

---

## 7. 已知问题与技术债

1. **单进程 Python GIL 边界**
   `v3.0.2` 已将 10 ms 回调与独立 `_worker_loop()` GPU 推理线程解耦、移除 `librosa` 并于 `v3.0.5` 实现回调零 NumPy 分配；但在纯 Python 单进程架构下，极端高负载重绘仍与音频线程共享 GIL，后续可按需评估独立推理子进程（`shared_memory`）。

2. **统计锁在回调线程**
   `audio_callback` 仅在发生溢出/欠载异常分支时获取 `_lat_lock`；稳态零锁竞争，但严格实时性要求下可改为原子计数。

3. **设备恢复只做到停止 + 提示**
   没有自动重连状态机；设备恢复后需要用户手动重新开始。

4. **全量特征重算开销（`extra_time` 滑窗）**
   当前遵循“不改上游 `infer/rtrvc.py`”，每次推理仍会重算整段 `extra_time` HuBERT 特征；后续可在 `FastRVC` 中进一步评估 HuBERT 增量特征缓存（需严格对齐卷积感受野边界）。

5. **自动化 CI 测试尚未接入**
   当前依赖本地实机/离屏验证脚本，尚未集成仓库级 `pytest` / CI 流水线。

> 注：早期 `v2.7` 记录的“回调内做推理含 librosa”、“中文 `.pth`/`.index` 路径被拒绝”、“缺少 RMVPE 逐帧置信度”与旧 tag 不同步问题均已在 `v3.0.2`–`v3.0.5` 解决。

---

## 8. 下一步计划

### 8.1 先做对照实验，不写新 DSP

```
1. 复测 C 语料两次，确认 167–168 Hz 是否稳定复现
2. F0 三算法对照：RMVPE / FCPE / PM
3. 降噪四组合：输入、输出分别开关
4. Index Rate 四档：0 / 0.25 / 0.5 / 0.75
```

每组参数固定模型、索引、Pitch、Formant、缓冲参数。

### 8.2 根据结果决定 v2.8

| 结果 | 方向 |
|---|---|
| 输入降噪明显影响自然度 | 优化输入降噪或更换方案 |
| 输出降噪影响自然度 | 优化输出降噪 |
| F0 曲线频繁跳变 / 半频 | F0 平滑、跳变抑制、置信度过滤 |
| F0 正常但仍有电音 | 查模型、Index Rate、训练质量 |
| 音量波动明显 | 输入 AGC |
| 停顿底噪明显 | 带 Attack/Release/Hold 的噪声门 |

### 8.3 后续可选路线（暂不优先）

- 完整多段输出 EQ、动态压缩器
- 按进程自动切换模型预设
- 独立拆分 `rvc_studio_qt.py`（`ui/` 子包）与自动化 `tests/` 流水线
- CUDA Crash Guard 启动哨兵自动降级安全模式

> 注：早期列入“暂不优先”的系统托盘（`TrayPopover`）与 Windows 原生全局快捷键（`RegisterHotKey`）已于 `v3.0.3`–`v3.0.4` 完整上线。

---

## 9. 同步、运行、回滚与发布

### 同步到 RVC 根目录

仅修改仓库不会改变实际运行版本，每次改完代码后需同步以下文件到 RVC 根目录：

- `rvc_engine.py`、`rvc_studio_qt.py`、`run.bat`、`go-rvc-studio-qt-safe.bat`
- `tools\fast_rtrvc.py`、`tools\gtcrn_denoiser.py`、`tools\denoise\gtcrn_simple.onnx`
- `tools\cuda_graph.py`、`tools\file_io.py`、`tools\torchgate\`

PowerShell 同步示例（将 `$inst` 替换为你的 RVC 根目录）：

```powershell
$repo = 'F:\rvc\rvc-studio'
$inst = 'F:\rvc\RVC20260723Nvidia\RVC20260718Nvidia'
Copy-Item "$repo\rvc_engine.py","$repo\rvc_studio_qt.py","$repo\run.bat","$repo\go-rvc-studio-qt-safe.bat" -Destination $inst -Force
Copy-Item "$repo\tools\*" -Destination "$inst\tools" -Recurse -Force
```

### 运行

```bat
runtime\pythonw.exe -X utf8 rvc_studio_qt.py
```

或双击 `run.bat`；遇到 CUDA Graph 疑似异常时双击 `go-rvc-studio-qt-safe.bat`（安全模式：`RVC_CUDA_GRAPH=0`）。

### 发布

仓库根目录含运行时生成的 `logs/`、`__pycache__/`，提交前先检查 `git status`，按实际改动显式暂存文件，避免裸用 `git add -A`：

```powershell
git status --short
git add rvc_engine.py rvc_studio_qt.py README.md .gitignore docs/ tools/ screenshots/ run.bat go-rvc-studio-qt-safe.bat
git commit -m "..."
git push origin main
git tag -a v3.0.12 -m "RVC Studio v3.0.12"
git push origin v3.0.12
```

---

## 10. 接手快速检查清单

- [ ] 确认运行的是 RVC 安装目录里的文件，而不是仓库副本
- [ ] 确认 `tools\`（含 `fast_rtrvc.py`、`gtcrn_denoiser.py`、`updater.py`、`denoise\gtcrn_simple.onnx`、`cuda_graph.py`）与启动脚本已同步到 RVC 根目录
- [ ] 启动后标题显示 `RVC Studio v3.0.12`
- [ ] 开始音频转换，确认「性能与日志」页显示 `P95/P99`、负载率与 `FP32 · GPU / 无索引` 状态
- [ ] 运行中切回「原声」确认无回声重影，热切模型不误改缓冲参数且不弹重启警告
- [ ] 拔掉麦克风，确认自动停流并提示
- [ ] 关闭程序，确认 `rvc_studio_qt_settings.json` 有效且生成 `.bak`

---

## 11. 本机环境速查

- **本地安装目录**：`F:\rvc\RVC20260723Nvidia\RVC20260718Nvidia`
- **安装目录历史备份**：
  - `rvc_engine.py.pre-batch1.bak` / `rvc_studio_qt.py.pre-batch1.bak`（第一批改动前原始版本）
  - `rvc_engine.py.pre-merge.bak` / `rvc_studio_qt.py.pre-merge.bak`（合并审查补丁前版本）
- **回滚方式**：将安装目录中对应的 `.pre-batch1.bak` 或 `.pre-merge.bak` 覆盖回 `rvc_engine.py` / `rvc_studio_qt.py` 即可
- **常用测试模型**：`xinxin.pth`（注意核对 `rvc_studio_qt_settings.json` 中绑定的 `.index` 路径是否为预期文件）
