"""当前会话的只读配置诊断。由界面线程消费状态快照和已确认的故障。"""
import re
import time


class ConfigDiagnostics:
    MIN_BLOCKS = 100
    INDEX_GRACE = 2.0
    COOLDOWN = 30.0

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._last = {}
        self._index_since = None
        self._previous = None
        self._window_start = 0
        self._last_device_block = None

    def _hint(self, kind, text):
        now = self._clock()
        if kind in self._last and now - self._last[kind] < self.COOLDOWN:
            return []
        self._last[kind] = now
        return [f"[配置诊断] {kind} · {text}"]

    def _index(self, reason):
        return self._hint(
            "索引", reason + "。检查索引与模型是否配套，可将索引强度临时调到 0 做对照。"
            "恢复后检查性能页的索引后端是否已启用。",
        )

    def failure(self, message, *, cuda=False, index=False):
        """只接受失败事件。自动重试、成功恢复和以前的日志不经过此处。"""
        if cuda or re.search(r"\bTDR\b|CUDA (?:error|out of memory|driver|failure)|"
                             r"(?:cudnn|cublas)_status_|device-side assert", message, re.I):
            return self._hint(
                "显卡", "检测到 CUDA 或驱动故障。可先临时关闭 CUDA Graph，完全退出变声器后重启复测。"
                "如仍报错，检查显存占用，必要时更新显卡驱动，确认新会话不再出现同类错误。",
            )
        if re.search(r"-9997\b|invalid sample rate|没有共同支持的音频格式|没有共同采样率|"
                     r"拒绝当前采样率|非法采样率", message, re.I):
            return self._hint(
                "采样率", "先保持当前音频接口，选择输入和输出都支持的采样率。"
                "重启音频并确认实际采样率，检查本次启动是否仍报错。",
            )
        if index or "索引维度不匹配" in message:
            return self._index("索引切换失败" if index else "模型与索引的维度不一致")
        return []

    def poll(self, status, *, loading=False):
        if not status.get("running"):
            self._previous = self._index_since = None
            return []
        hints = self._audio(status) if "recent_block_ms" in status else []
        if loading or not status.get("index_requested") or status.get("index_backend") != "none":
            self._index_since = None
        elif self._index_since is None:
            self._index_since = self._clock()
        elif self._index_since >= 0 and self._clock() - self._index_since >= self.INDEX_GRACE:
            mismatch = status.get("index_mismatch")
            reason = ("模型需要 %d 维，当前索引为 %d 维" % mismatch if mismatch
                      else "已选择索引且强度大于 0，检索后端未启用")
            hints.extend(self._index(reason))
            self._index_since = -1  # 同一次未加载只提示一次
        return hints

    def _audio(self, st):
        # 欠载计数会累加，处理耗时只有最近 600 块。用序号截出同一配置下的样本。
        blocks = st["blocks_seen"]
        app = st["output_underruns"]
        device = max(0, st["underflows"] - app)
        cushion = st["output_cushion_ms"]
        epoch = st["stats_epoch"]
        config = (st["sr"], st["block_ms"], cushion, st.get("game_mode"), st.get("route_epoch"))
        prev = self._previous
        self._previous = (epoch, blocks, app, device, config)
        if (prev is None or prev[0] != epoch or blocks < prev[1]
                or app < prev[2] or device < prev[3]):
            self._window_start = blocks
            self._last_device_block = None
            return []
        if config != prev[4]:
            self._window_start = blocks
            self._last_device_block = None
        da, dd = app - prev[2], device - prev[3]
        if dd:
            self._last_device_block = blocks
            return self._hint(
                "设备欠载", f"新增 {dd} 次，应用欠载新增 {da} 次。先检查声卡驱动缓冲、"
                "输入输出采样率和虚拟声卡链路。复测几分钟，观察设备欠载是否继续增加。",
            )
        if not da:
            return []
        n = min(len(st["recent_block_ms"]), blocks - self._window_start)
        if self._last_device_block is not None and self._last_device_block >= blocks - n:
            return self._hint("设备欠载", "近期设备和应用都发生过欠载，先排查声卡缓冲和虚拟声卡链路。")
        if n < self.MIN_BLOCKS or cushion <= 0:
            return self._hint("应用欠载", f"新增 {da} 次，当前缓冲下样本不足。保持设置运行几分钟后再观察。")
        times = sorted(st["recent_block_ms"][-n:])
        p99 = round(times[round((n - 1) * .99)], 1)
        detail = f"新增 {da} 次，最近 {n} 块处理 P99 为 {p99:.1f} ms，输出缓冲 {cushion} ms。"
        if p99 <= cushion:
            return self._hint("应用欠载", detail + "检查是否有突发卡顿，观察欠载计数是否继续增加。")
        mode = "游戏模式已启用。" if st.get("game_mode") else "可先检查游戏模式。"
        return self._hint("应用欠载且处理超出缓冲", detail + mode + "若应用欠载仍增加且延迟允许，"
                          "再小幅上调输出缓冲，每次复测几分钟，确认应用欠载不再增加。")
