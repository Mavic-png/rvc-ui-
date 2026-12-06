# RVC Studio

实时变声的桌面客户端与机架 VST 插件，基于 [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 推理引擎，界面采用 PySide6 彻底重构，并内置 Hi-Fi 全精度 FP32 声码器与轻量 AI 降噪。

> **下载前必看**：本仓库**不打包 3~5 GB 的原版 RVC 底座（PyTorch / CUDA / HuBERT / 声音模型）**，只提供轻量的客户端与高音质引擎。你只需准备一份自己已有的**原版 RVC 实时整合包**当底座，把本仓库文件平铺放进去即可，**不会替换或破坏原版任何文件**（仓库不含 `configs/`、`infer/`、`assets/weights/`、`runtime/`）。

![主控台界面（炭黑夜间模式）](screenshots/main_dark.png)

![主控台界面（暖纸浅色模式）](screenshots/main.png)

![Mini 置顶悬浮条（暗 / 亮）](screenshots/mini_dark.png) ![Mini 置顶悬浮条（暖纸）](screenshots/mini.png)

---

## 快速安装教程

### 1. 准备工作
- **系统**：Windows（支持 NVIDIA CUDA / AMD & Intel DirectML / CPU）
- **原版 RVC 整合包底座**：电脑里需先有原版 RVC 整合包（内含 `runtime/`、`assets/`、`configs/`、`infer/` 目录，推荐 2025/2026 新版实时变声整合包）

### 2. 安装独立客户端（~600 KB 源码/发布包）
1. 在右侧 [Releases](https://github.com/Mavic-png/rvc-ui-/releases) 下载最新版本的 **`Source code (zip)`**（约 600 KB）。
2. 点进压缩包，把里面的**全部文件直接平铺解压到你自己的原版 RVC 根目录**（和 `assets/`、`configs/`、`runtime/` 在同一级，**不要多套一层子文件夹**）：

```text
原版 RVC 根目录/
├─ assets/weights/           ← 放你的 .pth 声音模型（支持直接放子文件夹）
├─ configs/                  ← 原版自带（本仓库不覆盖）
├─ infer/                    ← 原版自带（本仓库不覆盖）
├─ runtime/                  ← 原版自带 Python 环境（本仓库不覆盖）
├─ tools/                    ← 本仓库新增 fast_rtrvc.py、gtcrn_denoiser.py、denoise/、updater.py 等
├─ rvc_studio_qt.py          ← 本仓库主程序
├─ rvc_engine.py             ← 本仓库实时引擎
├─ run.bat                   ← 双击启动（缺 PySide6 会自动装进内置 runtime）
└─ go-rvc-studio-qt-safe.bat ← 安全/诊断模式（关闭 CUDA Graph 并保留报错黑框）
```

3. 双击 **`run.bat`** 启动即可！后续更新可在软件内 **「音频设备 → 版本与自动更新」** 一键完成。

> **常见问题排查**：
> - **双击 `run.bat` 没反应 / 报错**：改双击 **`go-rvc-studio-qt-safe.bat`** 查看终端完整报错（同时会生成 `rvc_studio_qt_error.log`）。
> - **PySide6 自动安装超时**：在 RVC 根目录打开 CMD/PowerShell（不要进 `python >>>`）执行：
>   ```bat
>   runtime\python.exe -m pip install PySide6 -i https://pypi.tuna.tsinghua.edu.cn/simple
>   ```
>   ⚠️ 不要直接运行全局 `pip install PySide6`，否则会装到系统 Python，RVC 内置 `runtime` 读取不到。

### 3. 安装机架 / OBS VST 插件（可选）
如果你希望在 **OBS、机架（StudioRack / 宿主）或 DAW** 里直接挂载 RVC 变声：
1. 在 [Releases](https://github.com/Mavic-png/rvc-ui-/releases) 下载 **`RVCStudioVST-Win64.zip`**（同时建议完成上面第 2 步，以解锁插件内的全精度 FP32 声码器与 AI 降噪）。
2. 按宿主类型放入插件目录：
   - **OBS / VST2 宿主**：把 `RVC Realtime.dll` 与 `RVCRealtime.resources` 一起复制到 `C:\Program Files\VSTPlugins\`
   - **VST3 宿主 / DAW**：把 `RVC Realtime.vst3` 复制到 `C:\Program Files\Common Files\VST3\`
3. 在 OBS 滤镜或机架里加载 `RVC Realtime`，在插件设置中将 **RVC 根目录** 指向你的原版 RVC 文件夹、**Python 路径** 指向里面的 `runtime\python.exe`，选好 `.pth` 模型即可使用。

---

## 使用说明

1. 选择 `.pth` 模型（支持子文件夹递归扫描；默认隐藏训练检查点，可按需勾选显示）
2. 在「音频设备」选择麦克风与输出设备（推荐 MME 或 WASAPI）
3. 等状态就绪后点击「开始音频转换」，可用主控台「试听」在不打扰队友的情况下自检音色
4. 常用参数速查：

| 参数 | 说明 | 生效方式 |
|---|---|---|
| 音调 / 声线粗细 (Formant) / 自然度 | 变调半音数、共振峰与基频自然度 | 实时 |
| 检索占比 (Index) / 响度融合 (RMS) / 清音保护 (Protect) | 音色贴合度、动态融合与清辅音保护 | 实时 |
| 齿音抑制 (De-Esser) / 高音衰减 EQ / 输入增益 / 输出音量 | 修饰与电平调节 | 实时 |
| 采样长度 / 淡入淡出 / 额外推理 / 前瞻上下文 | 延迟与音质缓冲档位 | **需重启音频** |

## 这个仓库是什么 / 不是什么

| | |
|---|---|
| ✅ 包含 | PySide6 界面（`rvc_studio_qt.py`）、实时变声引擎（`rvc_engine.py`）、Hi-Fi 推理加速与 AI 降噪模块（`tools/fast_rtrvc.py`、`tools/gtcrn_denoiser.py`、`tools/denoise/gtcrn_simple.onnx`、`tools/cuda_graph.py`、`tools/calibrator.py`、`tools/offline_dialog.py`、`tools/launcher.py`、`tools/updater.py`、`tools/torchgate/`）、启动脚本（`run.bat`、`go-rvc-studio-qt-safe.bat`） |
| ❌ 不包含 | RVC 上游 `infer/`、`configs/`、`runtime/`、HuBERT/RMVPE 预训练底座、`.pth` 声音模型、`.index` 索引 |
| 运行方式 | 平铺放进原版 RVC 根目录运行，不是独立大包 exe |

---

## 更新日志

### v3.1.4（全仓库 28 项 Bug 彻底修复：老版整合包兼容、效果机架 DSP、离线/校准与更新器加固）
- **老版 RVC 整合包完整兼容修复**：修复 `tools/torchgate/torchgate.py` 顶层强依赖 `infer.rmvpe` 导致老版整合包启动直接报错，以及 `tools/fast_rtrvc.py` 在 `RVC1006` / `RVC2024` 整合包下的 6 处崩溃点（`dml`/`use_jit` 代理属性、缺失 `formant_shift`/`infer_count`/`resample_kernel`/`change_formant`、4 参 `get_f0`、`mel_extractor` 回退、`Tensor` 断言与 `n_res` 签名适配）
- **效果机架 DSP 与拖拽体验修复**：
  - 修复「音乐回声延迟」与「混响」尾音被提前吞噬并残留旧音爆音的问题，且长静音快通路现在会自动排空未结束的混响/延迟尾音、模式切换与热切模型自动重置机架状态
  - 修复「智能噪声门」开关瞬间的增益跳变爆音，改用 4 ms 平滑启动与连续指数释放包络
  - 修复热切换模型时机架 UI 失步与 `eq_high`/`voice_sim`/`deess` 未自动挂载失效，以及从效果库拖曳已挂载卡片的视觉重叠与失焦拖拽卡死
- **离线转换与声纹校准音质与稳定性修复**：
  - 修复清音/静音帧传入未训练 `f0_coarse = 0`（改为 `1` 匹配实时与训练管线），修复 44.1 kHz 音频退化无抗混叠 `float32` 线性插值及长音频 6 分 20 秒后损坏的问题
  - 离线转换接入完整效果机架与 `voice_sim`，修复 `<40 ms` 短音频崩溃、禁索引串用旧 FAISS 索引、`<=12 s` 取消无效与批量同名覆盖；校准重录/换参考自动刷新试听缓存
- **实时引擎、界面与更新器安全加固**：
  - 修复自然度归零竞态、CUDA Graph 清理遗漏 HuBERT/RMVPE/FCPE 及 `destroy()`/`replay()` 并发竞态、热切覆盖新会话、试听与设备重初始化冲突、流启动失败句柄泄漏、部分欠载爆音与 8 kHz 高架滤波器发散
  - 修复 `QThread` 退出 `0xC0000409` 风险、对话框音频内存泄漏、4 页标题错位、迷你浮窗首次上跳、快捷键 `INS`/`DEL` 拒绑、重载设备漏扫模型、设置加载误写预设与降级覆盖 `fx_rack` 配置
  - 加固 `tools/updater.py`（盘符/设置路径防护、语义化预发布排序、无根压缩包与远端目录前缀、镜像 HTML 错误页自动回退直连、备份防误删与可靠回滚）、`tools/file_io.py`（UTF-8 BOM 与编码顺序修复）、`audio_diagnostics.py`（线程安全与 NaN/Inf 防护）及 `launcher.py`/`.bat` 启动脚本（`RVC_DIR` 支持与 WindowsApps 存根过滤）

### v3.1.3（根治拖动/界面渲染卡顿 + 修复旧版自动更新缺模块报错）
- **彻底根治主窗体与机架拖动卡顿**：移除主窗体全屏 `QGraphicsDropShadowEffect`（避免每次移动控件或绘制波形触发全窗体 CPU 高斯模糊），改用 0 开销外缘多层投影绘制；同步为机架单块增加样式缓存、禁止拖动中触发滚动容器重排，拖动流畅度飙升至满帧 60 FPS
- **修复从 `v3.0.x` 在线自动更新至 `v3.1.x` 报 `No module named 'tools.fx_rack_widget'`**：
  - `tools/updater.py` 升级为安全 AST 解析下载包内新版 `MANAGED_FILES` 并与本地白名单合并（严格禁止触碰 `infer/`、`configs/`、`assets/`、`runtime/`），永久根治未来版本新增模块被旧更新器漏拷的问题
  - `rvc_studio_qt.py` 与 `rvc_engine.py` 新增保护性降级与「一键补全效果机架模块并重启」自愈界面，老版本升级上来零闪退、点一下即补齐

### v3.1.2（效果机架 3+1 丝滑内联拖拽 + 柔和缓出实时让位动画）
- **无闪烁内联真控件跟手拖动**：在信号流导轨内拖动效果器排序不再使用系统 `QDrag`（彻底告别光标闪烁与半透明残影），真实效果块直接抬升 6 px 带柔和悬浮阴影 60 FPS 紧贴鼠标水平滑动
- **180 ms 柔和缓出（OutCubic）实时挤压让位**：拖动经过相邻模块与 `⚡ RVC 核心` 时，左右被挤压的模块自动平滑向两侧滑开让出虚线磁吸空槽，信号导线与箭头实时重连；松手后平滑滑入落位，从底部效果器库拖新模块悬停在导轨上方时同样实时裂开空槽迎接

### v3.1.1（效果机架全面视觉重构 + 扩充至 12 款自选效果器库）
- **工作室级单块导轨 UI 重构**：顶部凹槽式信号流导轨自带连续信号导线与方向箭头，仅显示已挂载模块（含分类顶部点缀色条、LED 开关、`×` 移出与底部实时 GR 微条），视觉彻底告别拥挤
- **底部新增「效果器库（12 款广播级模块，4 分类筛选）」**：支持点击 `+ 添加` 挂载或**直接按住从库中拖放到上方导轨任意前/后级位置**；新增 **智能噪声门**、**高频空气感激励器**、**电子管暖声饱和**、**大厅唱歌混响**、**音乐回声延迟**、**人声加厚合唱**（共 12 款，全开 100 ms 块仅 ~2.2 ms、常用 4 块仅 ~1.0 ms，0 ms 额外延迟）
- **新增 6 套开箱场景预设**：连麦清透 / 直播主播 / 直播清唱 KTV / 前级稳声干音 / 虚拟歌姬通透 / 极简原声

### v3.1.0（内置可拖拽模块化「效果机架」· 零额外延迟告别复杂宿主机架）
- **新增独立「效果机架」页（支持跨 `⚡ RVC 核心` 前后级自由拖拽排序）**：
  - 6 大广播级纯 CPU 实时模块（全开 100 ms 块平均耗时仅 **~1.0 ms**，**0 ms 额外音频延迟**，零第三方依赖）：**齿音抑制**、**三段人声 EQ（低切 + 3.2 kHz 明晰度 + 6.5 kHz 空气感）**、**广播级软拐点轻压缩（带实时 GR 衰减表）**、**类 Dragonfly Small Clear Room 近场小房间混响（200 Hz 低切 + 高切阻尼防浑浊）**、**语音听感**、**软限幅保护**
  - 鼠标按住任意效果积木左右拖拽即可实时热改处理顺序（齿音 / EQ / 轻压缩支持拖至 `⚡ RVC 核心` 左侧当前级修音或右侧当后级润色；混响 / 听感 / 限幅自动限定后级防破坏音高识别）
  - 支持每块独立小圆点旁通开关、一键整条机架总旁通 A/B 对比、5 套内置机架预设（原汁原味 / 连麦清透 / 直播主播 / 前级稳声干音 / 游戏通讯），并与主控台滑块双向实时同步与自动持久化保存

### v3.0.30（兼容老版整合包 `infer.lib.rmvpe` 与 `infer.lib.fcpe`）
- 补齐 `RMVPE`（`infer.rmvpe` → `infer.lib.rmvpe` → `rmvpe` + 根目录 `rmvpe.pt`）与 `FCPE` 自动回退兼容

### v3.0.29（兼容嵌套子目录解压与老版整合包 `rvc_for_realtime`）
- **修复多套一层子目录解压报 `No module named 'rvc_engine'`**：启动时同时将 `APP_DIR` 与 `RVC_DIR` 加入 `sys.path` 并切换工作目录至 `RVC_DIR`，兼容 Windows 嵌入式 Python；漏拷文件时弹出中文排查指引
- **兼容老版 RVC 整合包实时推理模块**：自动按 `infer.rtrvc` → `infer.lib.rtrvc` → `tools.rvc_for_realtime` 回退加载，并自动适配老版 `RVC.__init__`（`n_cpu`/`inp_q`/`opt_q`/无 `formant`）构造签名

### v3.0.28（AMD/Intel DirectML 兼容、老版 fairseq HuBERT 回退、QThread/回调安全加固与 VST2/VST3 发布）
- **修复 AMD/Intel 显卡（DirectML）设备对象被字符串化导致的加载崩溃**，设备列表原生展示 DirectML 显卡
- **兼容老版 `fairseq` 整合包 HuBERT 底座**，缺少 `infer/hubert.py` 时自动回退 `assets/hubert/hubert_base.pt`
- **全面加固 PySide6 `QThread` 与 PortAudio 回调线程安全**，杜绝 `0xC0000409` 闪退与退出竞态；GPU 环形 Flow 噪声池与纯 GPU RMS 进一步降低热路径开销
- **同步发布 17 参数 Hi-Fi 版机架插件 `RVCStudioVST-Win64.zip`（VST2 + VST3）**

<details>
<summary>展开查看历史版本更新日志（v3.0.20 ~ v2.7 beta）</summary>

## v3.0.20 更新（修复 `assets/weights/` 子文件夹内 `.pth` 被截断路径报「模型不存在」，并支持递归扫描子目录）

- **修复「浏览」选中 `assets/weights/<子文件夹>/*.pth` 时路径丢失子文件夹**：此前 `_browse_pth()` 误对 `assets/weights/` 子目录下的模型调用 `os.path.basename()`，导致实际位于 `assets/weights/角色名/xxx.pth` 的模型被拼成 `assets/weights/xxx.pth` 报「模型文件不存在」；现统一改用 `os.path.commonpath` + `os.path.relpath` 保留完整相对路径
- **支持递归扫描 `assets/weights/**` 与 `assets/indices/**` 子文件夹**：下载的角色语音包直接整个文件夹丢进 `assets/weights/` 即可自动识别模型与同目录 `.index`，无需手动把文件一层层搬出来

## v3.0.19 更新（内置默认「可爱极其猫」多分辨率应用图标）

- **内置默认应用图标 `rvc_studio.ico`**（含 16–256 px 7 档高清分辨率），标题栏、任务栏与系统托盘开箱即显示同款可爱极其猫图标
- **保留用户自定义图标优先权**：在 RVC 根目录放入任意 `rvc_studio_icon.png` 仍优先覆盖默认图标，且自动更新绝不覆盖用户自定义 `rvc_studio_icon.png`

## v3.0.18 更新（根治双显卡切卡 CUDA Graph RNG 报错 + 兼容 RTX 50 系 / PyTorch 2.6+ 模型加载）

- **根治双显卡切换触发 `RuntimeError: Offset increment outside graph capture encountered unexpectedly`**：
  - 将 `SineGen` 声码器高频气声激励与 `Flow` 隐变量噪声缓冲全部改为零 CUDA Philox RNG 的确定性/CPU 噪声池，彻底消除次卡（`cuda:1`）上 CUDA Graph 捕获 RNG 偏移冲突
  - `tools/cuda_graph.py` 捕获显式绑定独立 `stream=cap_stream`，并将 `graph capture / offset increment` 纳入自动优雅回退护栏
- **兼容 RTX 50 系整合包（PyTorch 2.6+）模型加载并输出真实报错原因**：
  - 加载 RVC `.pth`、HuBERT、RMVPE 与 FCPE 时自动兼容 PyTorch 2.6+ 默认 `weights_only=True`（零修改上游 `infer/` 文件）
  - 当 `.pth` 加载失败时不再笼统提示，直接诊断并显示真实原因（缺少 `hubert_base.pt` / 非 RVC 权重如 `G_*.pth` 或 GPT-SoVITS 模型 / 具体异常栈）

## v3.0.17 更新（修复切换模型后 `.index` 索引重置，并扩大索引自动扫描范围）

- **每个模型独立记住专属 `.index` 索引绑定**：手动从下拉框或「浏览」为模型选择 `.index`（包括外部路径、不同文件名或显式选择「不使用索引」）后自动随模型预设保存，来回切换模型或重启客户端均自动还原，不再被重置清空
- **扩大 `.index` 自动发现与匹配范围**：刷新索引列表时自动同时扫描 `assets/indices/`、`assets/weights/`（直接把 `.pth` 与 `.index` 放同目录即可识别）与 `logs/*/*.index`（排除 `trained_*.index`），并保留预设中引用的外部 `.index` 路径
- **修复启动加载设置时可能覆盖默认模型预设的竞态**：在 `_load_settings()` 恢复上次模型与索引期间加设 `_preset_guard` 保护

## v3.0.16 更新（双显卡/多 GPU 推理切换 + 7.1/5.1 多声道音频设备原生兼容）

- **新增多显卡 / 推理设备切换（「性能与日志 → 推理显卡」）**：
  - 自动枚举全部 CUDA 显卡（显示卡名与显存容量）及 `自动选择` / `CPU 应急`，支持双显卡玩家指定副卡推理减轻主卡游戏负载，配置自动持久化保存
  - 底层全链路多卡加固：切换显卡时自动销毁旧卡模型与 CUDA Graph 缓存并同步目标卡精度与按卡独立探测的 CUDA Graph；`_CapturedCall` 抓图/重放均严格锁定 `torch.cuda.device(device)`，`FastRVC` 拒绝跨设备误复用旧卡张量
- **原生兼容 7.1 / 5.1 多声道耳机与多通道声卡（根治 `PortAudioError -9998`）**：
  - 主音频流与试听/测试音监听流升级为独立 `(输入声道, 输出声道)` 自动协商与多声道回退，Windows 声音控制面板保持 **7.1 / 5.1 环绕** 无需手动改成立体声即可直接开麦
  - 多声道输出时将人声精准映射至前左/前右声道（`ch 0/1`）并静默中置/低音炮/环绕声道（`ch 2:`），避免低音炮轰鸣与串声；多通道输入取前 2 通道下混避免 8 通道平均拉低音量

## v3.0.15 更新（彻底根治 `run.bat` 中文乱码/截断报错，兼容全语系 Windows）

- **纯 ASCII 启动脚本 + Python 标准库启动器（`tools/launcher.py`）**：彻底移除 `.bat` 内的 `chcp 65001` 与非 ASCII 中文字符，解决 Windows `cmd.exe`（尤其是英文系统 / GitHub 源码包 LF 换行符）解析 UTF-8 批处理时文件指针错位导致的 `stall is not recognized`、`娴婶...` 乱码报错
- **新增 `.gitattributes` 锁定 `.bat` / `.cmd` 为 CRLF 换行**，并保留无 `tools/launcher.py` 时的无缝回退（老版本客户端内一键升级不中断）
- **保留全部 `v3.0.14` 防呆能力**：目录位置检测、缺 `PySide6` 自动装进内置 `runtime\python.exe`（清华源优先）、安全/诊断控制台模式与启动前中文崩溃弹窗

## v3.0.14 更新（彻底根治「双击 run.bat 没反应 / PySide6 装错环境」启动问题）

- **启动脚本 `run.bat` / `go-rvc-studio-qt-safe.bat` 全面防呆升级**：
  - 自动检测 RVC 根目录结构（兼容误多套一层子文件夹）与内置 `runtime\python.exe`
  - 启动前自动检测当前 RVC 内置环境是否已安装 `PySide6`；**若缺失自动通过 `runtime\python.exe -m pip install PySide6` 安装**（清华源优先，自动回退官方源），避免用户误跑全局 `pip install PySide6` 装进系统 Python 导致打不开
  - 安全模式脚本 `go-rvc-studio-qt-safe.bat` 改用控制台模式启动并保留报错窗口，排查问题不再闪退
- **启动前崩溃弹窗与全周期日志兜底**：将崩溃日志与 Windows 原生中文报错弹窗（`MessageBoxW`）前移至 `import PySide6` 之前，并在 `pythonw.exe` 无黑框运行遇到任何异常时强制弹窗提示精确原因与日志路径，彻底告别无声闪退

## v3.0.13 更新（修复 PySide6 新版启动闪退、`_pNN` 自动音调与目录洁净度）

- **修复 PySide6 6.8+ 启动闪退（`QListWidget.update()` `TypeError`）**：新增 `_safe_update_widget()` 统一通过 `QWidget.update(w)` + `viewport` 重绘，彻底解决新版 PySide6 中 `QAbstractItemView.update(QModelIndex)` 遮蔽无参 `update()` 导致的开屏崩溃
- **内置 `_pNN` 文件名自动音调 + 忽略后缀自动匹配索引**：未保存自定义预设的模型若文件名带 `_p12` / `_p+12` / `_p-4`（兼容 `_eNN_sNNN` 训练后缀），切换时自动设置对应音调，并在自动匹配 `.index` 时自动忽略 `_pNN` 后缀（若存在带后缀的精确索引则优先匹配）
- **清理仓库目录冲突风险**：移除冗余的 `configs/.gitkeep` 与 `assets/weights/.gitkeep`，直接覆盖进原版 RVC 根目录不再触碰 `configs/` 目录

## v3.0.12 更新（内置自动更新、历史版本号选择与一键备份回滚）

- **启动自动检查更新 + 侧栏新版提示胶囊**：启动后延迟静默检查 GitHub Releases（可开关、自动走系统代理、支持 API + Atom Feed 双路拉取与可选下载镜像），发现新版在侧栏版本旁亮起 `↑ vX.X.X` 胶囊一键直达
- **历史版本号自由切换（任意升级 / 降级）**：在「音频设备 → 版本与自动更新」下拉选择仓库全部历史 Release 并实时预览更新日志，一键切换目标版本
- **白名单安全覆盖 + 自动备份 + 离线回滚 + 原地自重启**：更新前先在临时目录完成 Zip-Slip 过滤、核心文件校验与全部 `.py` 语法预编译检查，自动备份当前版至 `backups/`（保留最近 5 份）再原子替换，**绝不触碰**用户设置、声音模型、索引与上游 `infer/`；支持断网一键恢复本地备份，以及先释放单实例锁再自动重启生效

## v3.0.11 更新（对称声码器上下文、0-cent 音准修正与全链路 FP32）

- **HiFiGAN 左右对称 40 ms 上下文解码（`dec_left_pad = 4` · 0 ms 额外延迟）**：复用 `flow` 已有左侧上下文向声码器对称补齐左边界 40 ms 感受野，消除 SOLA 交叉淡化拼接区的左边缘冷启动毛刺（F0 与无 F0 模型同步生效）
- **根治「开 `Formant` + 开前瞻」半个半音偏音 Bug**：新增精确 `pitch_corr` 补偿消除 `GeneratorNSF` 整数帧拉伸取整误差，实测唱歌中位音准误差由 `-54.9 cents` 归零至 **`-0.5 cents`**，与离线金标参考的 Log-Mel 频谱距离再降 **28.5%**
- **自适应全链路 FP32 + 短块 RMVPE 历史保底 + 消除 HuBERT 隐性同步**：≥ 6 GB 显存显卡自动启用全链路 FP32（HuBERT + RMVPE + `net_g`，低显存自动回落 HuBERT/RMVPE FP16，支持 `RVC_FULL_FP32=0/1` 显式控制）；低延迟短块档位下 RMVPE 保底 ≥ 630 ms 历史窗防短窗八度掉帧；直接传 `padding_mask=None` 省去上游 `torch.any().item()` 隐性同步；RTX 4070 SUPER 实测单块仅 ~21.8 ms

## v3.0.10 更新（热路径零同步降负、原生 FP32 权重与全链路竞态收口）

- **真正 23-bit 原生 FP32 声码器权重**：零修改上游 `infer/`，加载 `net_g` 时避开上游 `.half() → .float()` 截断（HuBERT / RMVPE 维持 FP16 加速），完整保留 `remove_weight_norm()` 融合后的原生 FP32 精度，并对损坏 `.pth` 显式报错
- **清理推理热路径 4 处隐性 GPU↔CPU 同步**：移除废弃 `last_pitchf` 回传、F0 八度劈叉清洗前置到 CPU numpy 阶段、按 shape 缓存 GPU `padding_mask`、SOLA 改用能量状态标志免去前置 `torch.dot` 同步；长静音归零后直接跳过后端无效 DSP
- **UI 线程深度减负与托盘休眠**：`set_widget_prop()` 与 Mini 悬浮条元数据全部幂等判重，消除每秒 33–66 次冗余 QSS `unpolish/polish`；最小化到托盘或隐藏窗口时自动暂停 `show_scope` 拷贝与 33 Hz 波形轮询；波形胶囊改用 `math.sin` 并在静默时免重绘；运行日志设 500 行上限
- **并发安全与热插拔体验修复**：运行中将「检索占比 (Index)」从 `0` 拖高时自动走后台异步加载（不卡主界面、锁内原子切换）；修复多卡 `torch.cuda.set_device` 字符串判定、`formant/pitch` 单块快照、`DeEsser` 懒重置、跨版本索引维度不匹配精准提示、`im` 原声延迟统计虚高、回调异常漏停定时器；待机「重载设备列表」真正刷新 PortAudio 发现新插 USB 麦/耳机，运行中补检 `stream.active` 加速拔麦感知

## v3.0.9 更新（显存释放、竞态防护与热切细节加固）

- **热切与重启模型显式释放旧 CUDA Graph 与循环引用**：新增 `_release_old_rvc()`，在 `_cb_lock` 锁内同步销毁旧 `net_g` / `resampler` / `resampler2` 的 CUDA Graph 缓存池并解除 `MethodType` 闭环引用，防止长时间频繁热切模型缓慢累积显存（同时兼容停流早退与同模型复用场景）
- **单块推理全程锁定 `cur_fn` 快照**：`_process_block()` 内全部模式分支统一使用块首快照 `cur_fn`，杜绝 `Ctrl+Shift+V` 热键在单块推理中途翻转导致 `im` 短切片误入 `vc` 的 SOLA 搜索引发越界
- **保留外部浏览模型/索引 + 取消旧模型冗余抓图**：刷新列表或切换「显示训练检查点」时不再冲掉外部绝对路径导入的 `.pth` / `.index`；运行中切模型恢复预设时立即取消旧模型的 `formant` 防抖定时器，避免热切前白抓一张多余 CUDA Graph；修正待机态勾选输入降噪时的日志误报

## v3.0.8 更新（实时交互闭环与生命周期加固）

- **输入/输出降噪零重启热生效**：运行中在「性能与日志」页勾选/取消「输入 AI 降噪 (GTCRN)」或「输出降噪 (TorchGate)」实时生效（锁内原子重置滤波状态，无需重启音频流）
- **修复开降噪时热键秒切 `变声 ↔ 原声` 陈旧缓冲**：切至「原声 (`im`)」时直接直通最新输入、不读滞留降噪缓冲；切回「变声 (`vc`)」时自动重置 GTCRN/TorchGate 流状态，秒切干净无杂音
- **设备热插拔监控与提示闭环**：设备掉线检测锁定启动时实际运行的 `(HostAPI, 输入, 输出)` 路由，不再受界面下拉框切换误触发，断连后主控台胶囊明确显示 `● 设备已断开`；修复断连文案污染缓冲提示的问题，并在「音频设备」页改动主路由时提示重启生效
- **修复预热期间关闭退出的流泄漏竞态**：`closeEvent` 调整为先等待后台启动/热切线程退出再无条件安全停流

## v3.0.7 更新（稳定性与音质边界加固）

- **修复 GTCRN 输入降噪右边缘重采样振铃**：`use_ai_nr` 分支改取左右各带 10 ms Kaiser-Sinc 过渡带的纯净中间帧送入流式 GTCRN，消除 4 Hz 周期性边界截断抖动并修正延迟统计
- **加固无 F0 模型与负共振峰边界长度防护**：运行时热补丁 `FastRVC` 自动按实际输出反推上采样倍率 `upp`（彻底兼容无 `dec.upp` 的 nono 模型），并用向上取整与输出齐平守卫杜绝负共振峰 + 右前瞻偶发差 1–2 采样导致的 SOLA 越界停流
- **修复 `crossfade > 0.04s` 隐性滞后与原声直通重影**：`input_wav` 对齐 `sola_buffer_frame` 消除默认 0.05 s 交叉淡化带来的 10 ms 多余排队延迟；「原声」直通模式改取最新帧并跳过 SOLA 搜索
- **细节与体验打磨**：预热 `CUDA Graph` 后重置 RMVPE 置信度参考音高（避免 220 Hz 测试音干扰首 2 秒人声）；模型预设仅保存声线类滑块，运行中热切模型不再覆盖缓冲档位或误弹重启警告；缓存 GPU 常量张量并同步清理交接文档

## v3.0.6 更新（Hi-Fi 音质引擎大升级 · 零侵入无痛升级）

无需修改任何上游 `infer/` 文件，所有底层声码器优化均在 `tools/fast_rtrvc.py` 加载模型时自动运行时注入，老用户直接覆盖即享音质飞跃：

- **全精度 FP32 声码器 + 广播级 Kaiser-Sinc 重采样 + 20 ms 宽窗 SOLA**：
  - `net_g` 默认以全精度 **FP32** 运行（消除 FP16 暗部量化砂砾与刺耳高频毛刺，动态范围 60 dB → 140 dB；RTX 4070 SUPER 实测单块仅 ~22 ms）
  - 输入（48k→16k）、输出（40k→48k）与共振峰重采样全部升级为广播级 `sinc_interp_kaiser (width=16, rolloff=0.975)`，消除默认短核重采样混叠并保留近场高频空气感
  - SOLA 搜索窗由 10 ms 扩至 **20 ms**（完整覆盖低至 50 Hz 低音基频周期，零额外音频延迟）
- **真实清音 `f0 = 0` + 10 ms 平滑 U/V 过渡 + 离线同源 `Protect`（清音保护）**：
  - 仅桥接浊音内部 ≤ 30 ms 的微断层，对真实清辅音（`s/sh/f/t/k/ch/h`）与气口保留 `f0 = 0` 并线性平滑过渡 10 ms，彻底消除清音段强灌正弦波导致的机械蜂鸣
  - 主控台「核心声线」新增 **`清音保护 (Protect)`** 实时滑块（默认 `0.33`，与离线 WebUI 同公式纯 GPU 运算）
- **跨块谐波相位锁相 + Flow 滑动一致隐变量噪声**：
  - 运行时锁定 `SineGen` 2–9 次泛音初相，并引入随 `cache_pitch` 同步左移的 `cache_noise_z`，使相邻块在 SOLA 重叠淡入淡出区共享完全一致的泛音相位与隐变量采样，消除长音相位颤抖与拼接发虚
- **解码右边界前瞻上下文（Lookahead `0–100 ms`）+ 句尾持续气口柔化**：
  - 为 HuBERT、RMVPE、`enc_p`、`flow` 与 `HiFiGAN` 提供真实未来语音上下文，「性能与日志」页新增 **`前瞻上下文 (音质)`** 滑块及 **`极速 (0ms) | 均衡 (30ms) | 高音质 (60ms)`** 一键档位，指标卡实时显示 `FP32 · GPU` 状态
  - 新增纯 GPU 110 ms 持续清音气口柔化（Breath Tamer，受「智能稳声」联动控制），仅对 ≥ 110 ms 的低电平句尾换气/残响平滑下压 `-9.5 dB`（≤ 80 ms 正常清辅音零损失），消除长吸气声偏中频撕裂感；同时将输入稳声气口门槛优化至 `-42 dBFS`（上限 `2.9×`）保留自然动态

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

</details>

---

## 交接文档

项目现状、目录职责、版本改动、诊断数据、已知问题与下一步计划见：

**[docs/HANDOVER.md](docs/HANDOVER.md)**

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
