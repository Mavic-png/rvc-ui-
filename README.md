# RVC Studio v3.0.1

实时变声的桌面客户端，基于 [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 的推理引擎，界面用 PySide6 彻底重构。

> 本仓库**只包含界面与实时推理引擎**，不附带 RVC 本体、预训练模型或任何声音模型。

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
| ✅ 包含 | PySide6 界面（`rvc_studio_qt.py`）、实时变声引擎（`rvc_engine.py`）、音质诊断（`audio_diagnostics.py`）、CUDA/降噪补丁（`tools/cuda_graph.py`、`tools/file_io.py`、`tools/torchgate/`）、启动脚本（`run.bat`、`go-rvc-studio-qt-safe.bat`） |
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
├─ tools/                    ← 本仓库覆盖 cuda_graph.py、file_io.py、torchgate/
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
- [歸藏设计](https://github.com/op7418/dsh-guizang-design) — 界面配色与设计规范参考

## License

MIT，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
