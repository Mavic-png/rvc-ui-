#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVC 实时变声引擎（从 realtime_gui.py 抽出，行为不变）。

只负责音频：模型加载、设备枚举、音频回调、参数下发。
界面通过 start/stop/status/set_param/list_devices 调用；日志通过 on_log 回调抛出。
"""
import gc
import json
import logging
import math
import os
from collections import deque
import re
import sys
import threading
import time
import traceback

import numpy as np
from tools.audio_backend import AudioDeviceError, asio_rates, device_error_code, invalid_sample_rate, sd
import torch
import torch.nn.functional as F
import torchaudio.transforms as tat
from scipy.signal import butter, lfilter, resample_poly, sosfilt

from tools.studio_runtime import prepare_upstream_imports

prepare_upstream_imports()
from configs.config import Config
from tools.studio_runtime.cuda_graph import (
    clear_cuda_graph_cache, cuda_graph_enabled, empty_cuda_cache_safely, run_cuda_graph,
    stage_cuda_graph_warmup,
)
from tools.fast_rtrvc import (
    FastRVC,
    _torch_load_compat,
    create_fcpe_model,
    create_rmvpe_model,
    load_index_bundle,
    rvc_for_realtime,
)
from tools.studio_runtime.file_io import read_text
from tools.astra_pitch import DenoisedVowelGuard
from tools.engine_modes import (
    STUDIO, NATIVE, NAMES, STUDIO_PITCH, available_studio_pitch, find_rmvpe_path,
    preferences, selected_pitch,
)
try:
    from tools.fx_rack import FxRack, SpeechClarity, SingingTone
except ModuleNotFoundError:
    FxRack = SpeechClarity = SingingTone = None
from tools.gtcrn_denoiser import GTCRNDenoiser, create_gtcrn_denoiser
from tools.studio_runtime.torchgate import TorchGate


def _is_asio(hostapi):
    return str(hostapi or "").strip().upper() == "ASIO"


def _prepare_rmvpe(rvc, cfg, log):
    """Prepare a pitch model outside the audio callback. None means AstraF0 is ready."""
    path = find_rmvpe_path(os.getcwd())
    if path is not None:
        # Existing but broken weights must still report their real load error.
        return create_rmvpe_model(path, is_half=rvc.is_half, device=rvc.device)
    analyzer = rvc.prepare_astra(max(160, int(cfg.block_time * 16000)))
    log("Studio · 未找到 assets/rmvpe/rmvpe.pt 或根目录 rmvpe.pt，本次使用内置 AstraF0（%s）。"
        "已保留 RMVPE 偏好，补回权重后重新开始变声即可恢复。", analyzer.backend)
    return None


def _apply_rmvpe(rvc, model):
    # Only publish the new route after loading/warm-up has succeeded.
    if model is not None:
        rvc.model_rmvpe = model
    rvc.rmvpe_fallback = model is None


def _realtime_pitch(rvc, requested):
    if requested == "rmvpe" and getattr(rvc, "rmvpe_fallback", False):
        return "astraf0"
    return requested


class _WindowsGpuPriority:
    """只操作当前进程的 WDDM 调度级别。驱动不支持时由调用方保留缓冲保护。"""

    ABOVE_NORMAL = 3  # D3DKMT_SCHEDULINGPRIORITYCLASS_ABOVE_NORMAL

    def __init__(self):
        import ctypes
        from ctypes.wintypes import HANDLE

        current = ctypes.WinDLL("kernel32").GetCurrentProcess
        current.argtypes = ()
        current.restype = HANDLE
        self._process = current()
        gdi = ctypes.WinDLL("gdi32")
        self._get = gdi.D3DKMTGetProcessSchedulingPriorityClass
        self._get.argtypes = (HANDLE, ctypes.POINTER(ctypes.c_int))
        self._get.restype = ctypes.c_long
        self._set = gdi.D3DKMTSetProcessSchedulingPriorityClass
        self._set.argtypes = (HANDLE, ctypes.c_int)
        self._set.restype = ctypes.c_long
        self._previous = None

    def _read(self):
        import ctypes

        level = ctypes.c_int(-1)
        status = self._get(self._process, ctypes.byref(level))
        if status or not 0 <= level.value <= 5:
            raise OSError("D3DKMTGetProcessSchedulingPriorityClass: 0x%08x" % (status & 0xffffffff))
        return level.value

    def _write(self, level):
        status = self._set(self._process, level)
        if status:
            raise OSError("D3DKMTSetProcessSchedulingPriorityClass: 0x%08x" % (status & 0xffffffff))

    def enable(self):
        current = self._read()
        if current < self.ABOVE_NORMAL:
            self._write(self.ABOVE_NORMAL)
            self._previous = current

    def restore(self):
        # 不覆盖用户在运行期间从外部设置的新优先级。
        if self._previous is not None and self._read() == self.ABOVE_NORMAL:
            self._write(self._previous)
        self._previous = None


class EngineConfig:
    def __init__(self) :
        self.pth_path = ""
        self.index_path = ""
        self.pitch = 0
        self.formant=0.0
        self.sr_type = "sr_model"
        self.block_time = 0.25  # s
        self.threhold = -60
        self.crossfade_time = 0.05
        self.extra_time = 2.5
        self.lookahead_time = 0.04
        self.output_cushion_ms = 0  # 0 为自动，正值为固定输出余量
        self.game_mode = False
        self.protect = 0.33
        self.I_noise_reduce = False
        self.O_noise_reduce = False
        self.rms_mix_rate = 0.0
        self.index_rate = 0.0
        self.engine_mode = STUDIO
        self.f0method = "rmvpe"
        self.sg_hostapi = ""
        self.sg_wasapi_exclusive = False
        self.linked_speech = False
        self.sg_input_device = ""
        self.sg_output_device = ""
        self.asio_input_channel = 0
        self.asio_output_channel = 0
        self.asio_output_stereo = True


class DeEsser:
    """频段自适应齿音抑制（5.5–9.5 kHz 动态削峰，保留 10 kHz+ 空气感且零相位涂抹）。"""

    def __init__(self, sr):
        self.sr = int(sr)
        self.amount = 0.0
        nyq = max(1000.0, self.sr * 0.5)
        lo = min(5500.0, nyq * 0.55)
        hi = min(9500.0, nyq * 0.88)
        self.bp = butter(2, [lo, hi], btype="bandpass", fs=self.sr, output="sos")
        self.zi_bp = np.zeros((self.bp.shape[0], 2), dtype=np.float64)
        self.sib_env_zi = np.zeros(1, dtype=np.float64)
        self.full_env_zi = np.zeros(1, dtype=np.float64)
        self.gain_zi = np.zeros(1, dtype=np.float64)
        self.alpha_fast = 1.0 - math.exp(-1.0 / (0.003 * self.sr))
        self.alpha_broad = 1.0 - math.exp(-1.0 / (0.025 * self.sr))
        self.alpha_g = 1.0 - math.exp(-1.0 / (0.045 * self.sr))
        self.gain_zi[0] = 1.0 - self.alpha_g
        self._need_reset = False

    def _reset(self):
        self.zi_bp[:] = 0.0
        self.sib_env_zi[:] = 0.0
        self.full_env_zi[:] = 0.0
        self.gain_zi[0] = 1.0 - self.alpha_g

    def set_amount(self, a):
        self.amount = max(0.0, min(1.0, float(a)))
        if self.amount <= 0.001:
            self._need_reset = True

    def process(self, x):
        if self.amount <= 0.001 or x.size == 0:
            if self._need_reset:
                self._reset()
                self._need_reset = False
            return x
        if self._need_reset:
            self._reset()
            self._need_reset = False
        x64 = np.asarray(x, dtype=np.float64)
        sib, self.zi_bp = sosfilt(self.bp, x64, zi=self.zi_bp)
        sib_env, self.sib_env_zi = lfilter(
            [self.alpha_fast], [1.0, -(1.0 - self.alpha_fast)],
            np.abs(sib), zi=self.sib_env_zi,
        )
        full_env, self.full_env_zi = lfilter(
            [self.alpha_broad], [1.0, -(1.0 - self.alpha_broad)],
            np.abs(x64), zi=self.full_env_zi,
        )
        # 自适应相对阈值：小声说话或大声唱歌均准确触发齿音，不靠死阈值盲压
        thr = np.maximum(0.006, 0.20 * full_env)
        excess = np.maximum(sib_env - thr, 0.0) / (sib_env + 1e-6)
        red_db = 12.0 * self.amount * excess
        gain = np.power(10.0, -red_db / 20.0)
        gain, self.gain_zi = lfilter(
            [self.alpha_g], [1.0, -(1.0 - self.alpha_g)],
            gain, zi=self.gain_zi,
        )
        y = x64 - sib * (1.0 - gain)
        return np.clip(y, -1.0, 1.0).astype(np.float32)


class _AudioRingBuffer:
    """线程安全单声道 float32 环形缓冲（O(1) 切片读写，专供 10ms 声卡回调与推理线程解耦）。"""

    def __init__(self, capacity):
        self.cap = max(256, int(capacity))
        self._buf = np.zeros(self.cap, dtype=np.float32)
        self._r = 0
        self._w = 0
        self._len = 0
        self._lock = threading.Lock()
        self._epoch = 0
        # 主输出和耳返均用 64 点交叉淡化，提前准备跨环边界的工作区。
        self._xf_w = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 64, dtype=np.float32)))
        self._handoff_w = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 192, dtype=np.float32)))
        self._xf_old = np.empty(64, dtype=np.float32)
        self._xf_new = np.empty(64, dtype=np.float32)
        # 上一块已合成的重叠区。只在主输出缺样时借用，不计入正常排队长度。
        self._preview = None
        self._preview_used = 0
        self._unfilled = 0

    @property
    def available(self):
        with self._lock:
            return self._len

    def clear(self, *, epoch=None, silence=0):
        with self._lock:
            if epoch is not None:
                self._epoch = epoch
            self._r = 0
            self._len = min(silence, self.cap)
            self._w = self._len % self.cap
            if self._len:
                self._buf[:self._len].fill(0.0)
            self._preview = None
            self._preview_used = 0
            self._unfilled = 0

    def write(self, data):
        dropped, _ = self.write_and_len(data)
        return dropped

    def write_and_len(self, data):
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        n = arr.shape[0]
        if n == 0:
            with self._lock:
                return 0, self._len
        with self._lock:
            # 开流与自动余量补静音都重建时间边界。
            self._preview = None
            self._preview_used = 0
            self._unfilled = 0
            dropped = 0
            if n >= self.cap:
                arr = arr[-self.cap :]
                n = self.cap
                dropped = self._len
                self._r = 0
                self._w = 0
                self._len = 0
            elif self._len + n > self.cap:
                overflow = (self._len + n) - self.cap
                self._r = (self._r + overflow) % self.cap
                self._len -= overflow
                dropped = overflow
            first = min(n, self.cap - self._w)
            self._buf[self._w : self._w + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._w = (self._w + n) % self.cap
            self._len += n
            return dropped, self._len

    def read_exact(self, n, *, with_epoch=False):
        with self._lock:
            if self._len < n:
                return None
            out = np.empty(n, dtype=np.float32)
            first = min(n, self.cap - self._r)
            out[:first] = self._buf[self._r : self._r + first]
            rem = n - first
            if rem > 0:
                out[first:] = self._buf[:rem]
            self._r = (self._r + n) % self.cap
            self._len -= n
            return (out, self._epoch) if with_epoch else out

    def read_into(self, out_buf, initial_silence_limit=0):
        """原地读入预分配的单声道缓冲，缺帧时补零。可在启动时跳过多余的纯静音。"""
        return self._read_into(out_buf, initial_silence_limit, False)[0]

    def claim_wake_gap(self, epoch, budget):
        """把唤醒时实际缺失的输出计入临时排队。已播放的预览和静音前的缺口不计入。"""
        with self._lock:
            if epoch != self._epoch or budget <= 0:
                return 0
            gap = min(self._unfilled, budget)
            self._unfilled -= gap
            return gap

    def read_playback_into(self, out_buf):
        """返回有效采样数和其中借用的采样数。读取和登记借用量必须在同一把锁内。"""
        return self._read_into(out_buf, 0, True)

    def _read_into(self, out_buf, initial_silence_limit, playback):
        n = out_buf.shape[0]
        borrowed = 0
        with self._lock:
            if initial_silence_limit and n <= initial_silence_limit < self._len:
                # 只看本次准备丢弃的前缀。已回绕或混有任何非零采样时保留整段。
                end = self._r + self._len - initial_silence_limit
                if end <= self.cap and not self._buf[self._r:end].any():
                    self._r = end % self.cap
                    self._len = initial_silence_limit
            got = min(n, self._len)
            if got > 0:
                first = min(got, self.cap - self._r)
                out_buf[:first] = self._buf[self._r : self._r + first]
                rem = got - first
                if rem > 0:
                    out_buf[first:got] = self._buf[:rem]
                self._r = (self._r + got) % self.cap
                self._len -= got
            if playback and got < n and self._preview is not None:
                start = self._preview_used
                # 留出 64 个样本，在新块到达时平滑交还。更长的中断走原来的淡出。
                borrowed = min(n - got, self._preview.size - 64 - start)
                out_buf[got:got + borrowed] = self._preview[start:start + borrowed]
                self._preview_used += borrowed
                got += borrowed
            if playback and got < n:
                self._unfilled += n - got
        if got < n:
            out_buf[got:n] = 0.0
        return got, borrowed

    def read_into_or_zero(self, n):
        out = np.empty(n, dtype=np.float32)
        got = self.read_into(out)
        return out, got

    def read_all(self):
        """一次性取出全部待读样本（供 UI 波形轮询，避免回调线程逐块 .copy() 分配）。"""
        with self._lock:
            n = self._len
            if n <= 0:
                return None
            out = np.empty(n, dtype=np.float32)
            first = min(n, self.cap - self._r)
            out[:first] = self._buf[self._r : self._r + first]
            rem = n - first
            if rem > 0:
                out[first:] = self._buf[:rem]
            self._r = (self._r + n) % self.cap
            self._len = 0
            return out

    def trim_to(self, max_len, xfade_len=64):
        with self._lock:
            return self._trim_to_locked(max_len, xfade_len=xfade_len)

    def _trim_to_locked(self, max_len, xfade_len=64):
        if self._len <= max_len:
            return 0
        drop = self._len - max_len
        # 向量化余弦交叉淡化接缝，避免锁内逐采样 Python 循环与追帧爆音
        xf = min(int(xfade_len), drop, max_len)
        if xf >= 4:
            if xf == 64:
                w, old_seg, new_seg = self._xf_w, self._xf_old, self._xf_new
            else:
                t = np.linspace(0.0, math.pi, xf, dtype=np.float32)
                w = 0.5 * (1.0 - np.cos(t))
                old_seg = np.empty_like(w)
                new_seg = np.empty_like(w)
            old_r = self._r
            new_r = (self._r + drop) % self.cap
            buf = self._buf
            cap = self.cap
            # 读取旧头/新头连续片段并向量化混合后写回新头
            k = min(xf, cap - old_r)
            old_seg[:k] = buf[old_r:old_r + k]
            old_seg[k:] = buf[:xf - k]
            k = min(xf, cap - new_r)
            new_seg[:k] = buf[new_r:new_r + k]
            new_seg[k:] = buf[:xf - k]
            new_seg -= old_seg
            new_seg *= w
            new_seg += old_seg
            buf[new_r:new_r + k] = new_seg[:k]
            buf[:xf - k] = new_seg[k:]
        self._r = (self._r + drop) % self.cap
        self._len -= drop
        return drop

    def write_and_trim(self, data, max_len, target_len, xfade_len=64, *, preview=None, epoch=None):
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        n = arr.shape[0]
        if n == 0:
            return 0, 0
        with self._lock:
            # 解除静音前取走的输入块可能刚完成推理，不能让它重新进入主输出。
            if epoch is not None and epoch != self._epoch:
                return 0, 0
            used = self._preview_used
            if used:
                # 已播放的片段不能再入队，否则每次短欠载都将延迟往后推。
                arr = arr[used:].copy()
                n = arr.size
                if n >= 64:
                    # 深入重叠区后两次解码的相位差可能更大。有足够余量时延长交还，
                    # 仅作用于欠载后的第一块，不能回读已播出的部分。
                    left = min(n, self._preview.size - used)
                    fade = self._handoff_w if left >= self._handoff_w.size else self._xf_w
                    tail = self._preview[used:used + fade.size]
                    arr[:fade.size] -= tail
                    arr[:fade.size] *= fade
                    arr[:fade.size] += tail
            elif self._unfilled:
                # 门限关闭时没有可借用的语音。欠载仍上报，只有迟到的前缀连同
                # 淡入区都低于 -100 dBFS 时才去掉这段重复静音，保留下一句起音。
                quiet = min(self._unfilled, n // 2)
                if quiet and np.max(np.abs(arr[:quiet + 64])) < 1e-5:
                    arr = arr[quiet:]
                    n = arr.size
            self._unfilled = 0
            self._preview_used = 0
            self._preview = preview if preview is not None and preview.size > 64 else None
            dropped = 0
            if n >= self.cap:
                arr = arr[-self.cap :]
                n = self.cap
                dropped = self._len
                self._r = 0
                self._w = 0
                self._len = 0
            elif self._len + n > self.cap:
                overflow = (self._len + n) - self.cap
                self._r = (self._r + overflow) % self.cap
                self._len -= overflow
                dropped = overflow
            first = min(n, self.cap - self._w)
            self._buf[self._w : self._w + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._w = (self._w + n) % self.cap
            self._len += n
            trimmed = self._trim_to_locked(target_len, xfade_len=xfade_len) if self._len > max_len else 0
            return dropped, trimmed


class _RawPassthrough:
    """原声模式保留原采样率信号和拼接窗。只在进出该模式时同步推理设备。"""

    def __init__(self, engine):
        self._context = 2 * engine.zc
        width = engine.sola_buffer_frame
        seed = engine.input_wav[-max(self._context, width):].detach().cpu().numpy()
        self._history = _AudioRingBuffer(engine.input_wav.numel() + self._context)
        self._history.write(seed[-self._context:])
        self._tail = seed[-width:].copy() if width else np.empty(0, np.float32)
        self.overlap = engine.sola_buffer.detach().cpu().numpy().copy()
        self._fade_in = engine.fade_in_window.detach().cpu().numpy()
        self._fade_out = engine.fade_out_window.detach().cpu().numpy()

    def process(self, samples):
        self._history.write(samples)
        width = self.overlap.size
        if not width:
            return samples.copy()
        # 前一块保留的原始尾部与拼接后的尾部可能不同，尤其是块比淡化窗短时。
        joined = np.concatenate((self._tail, samples))
        self._tail[:] = joined[-width:]
        joined[:width] *= self._fade_in
        joined[:width] += self.overlap * self._fade_out
        self.overlap[:] = joined[-width:]
        return joined[:samples.size]

    @staticmethod
    def _append(history, values, overlap=0):
        # 16 kHz 通路重算左侧 10 ms，并不多推进一帧。
        advance = values.numel() - overlap
        n = min(values.numel(), history.numel())
        if n < history.numel():
            history[:-advance] = history[advance:].clone()
        history[-n:] = values[-n:]

    def restore(self, engine):
        # 与逐块路径相同的 Kaiser 核、20 ms 左上下文与 10 ms 裁切。
        # 一次还原窗口，既不把原声送过 16 kHz 再输出，也不让切回变声时缺历史。
        audio = torch.from_numpy(self._history.read_all()).to(engine.input_wav.device)
        self._append(engine.input_wav, audio[self._context:])
        self._append(engine.input_wav_res, engine.resampler(audio)[160:], overlap=160)
        engine.sola_buffer.copy_(torch.from_numpy(self.overlap))


class _MonitorResampler:
    """线性耳返重采样。整数余数跨回调累积，工作区在打开监听设备时一次分配。"""

    def __init__(self, src, dst, capacity):
        self.src, self.dst = src, dst
        self.phase = 0
        self.prev = 0.0
        size = (capacity * dst + src - 1) // src
        self.ext = np.empty(capacity + 1, dtype=np.float32)
        self.grid = np.arange(size, dtype=np.int64) * src
        self.pos = np.empty_like(self.grid)
        self.idx = np.empty_like(self.grid)
        self.frac = np.empty(size, dtype=np.float32)
        self.a = np.empty_like(self.frac)
        self.b = np.empty_like(self.frac)

    def process(self, x):
        limit = x.size * self.dst
        count = (limit - self.phase + self.src - 1) // self.src
        self.ext[0] = self.prev
        self.ext[1:x.size + 1] = x
        self.prev = float(x[-1])
        pos, idx, frac = self.pos[:count], self.idx[:count], self.frac[:count]
        np.add(self.grid[:count], self.phase, out=pos)
        self.phase += count * self.src - limit
        np.divmod(pos, self.dst, out=(idx, pos))
        np.divide(pos, self.dst, out=frac)
        a, b = self.a[:count], self.b[:count]
        np.take(self.ext, idx, out=a, mode="clip")
        np.take(self.ext[1:], idx, out=b, mode="clip")
        b -= a
        b *= frac
        b += a
        return b


class _ModelWarmup:
    """在旧模型仍驱动音频时，把新模型的预热分配到多个块末。"""

    def __init__(self, model, resampler):
        self.model = model
        self.resampler = resampler
        # 切换 v1/v2、编码器或特征窗口时，首次提取内容可能还要抓一张新图。
        # 单独用一个旧模型的块末处理，避免和新声码器的首次预热挤在一起。
        self.pending_content = callable(getattr(model, "realtime_content", None))
        self.remaining = stage_cuda_graph_warmup(model.net_g, resampler) + int(self.pending_content)
        self.finished = threading.Event()
        self.error = None


class VoiceEngine:
    """实时变声引擎。"""

    def __init__(self, config_path=None):
        self.config_path = config_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "configs", "config.json")
        self.cfg = EngineConfig()
        self.rvc_config = Config()
        # 保留原始 device 对象（DirectML 必须传入 torch_directml.device 对象，强转 str("privateuseone:0") 会报错）
        self._default_rvc_device = getattr(self.rvc_config, "device", "cpu")
        self._default_rvc_is_half = bool(getattr(self.rvc_config, "is_half", False))
        self._default_rvc_dml = bool(
            getattr(self.rvc_config, "dml", False)
            or "privateuseone" in str(self._default_rvc_device).lower()
        )
        self.infer_device_pref = "auto"
        self.function = "vc"
        self._last_fn = "vc"
        self._raw_path = None
        self.delay_time = 0.0
        self.stream = None
        self._asio_stream_settings = None
        self._io_devices = None
        self._input_rate = None
        self._wasapi_settings = None
        self.device_recovery = ""
        self._probe_error = None
        self.rvc = None
        self.tg = None
        self.ai_denoiser = None
        self.resampler = None
        self.resampler2 = None
        self._running = False
        self._log_cb = None
        self._logger = logging.getLogger("rvc_studio.engine")
        self._prewarmed = False
        self.deesser_amount = 0.0
        self.device_latency = 0.0
        self.zc = 0
        self.stat_running = False
        self.stat_sr = 0
        self.stat_delay = 0
        self.stat_infer = 0
        self.scope_seq = 0
        self.input_gain = 1.0
        self.output_gain = 1.0
        self._hp_state = None
        self._in_hp_state = None
        self._deboom_state = None
        self._gate_gain = 1.0
        self._gate_hold = 0
        self._gate_floor = None
        self._speech_rms = None
        self.auto_gain = True
        self.f0_smooth = True
        self._agc_gain = 1.0
        self._out_gate_gain = 1.0
        self._out_gate_hold = 0
        self._silent_samples = 0
        self.voice_sim = 0.0
        self._sim_state = None
        self.naturalness = 0.0
        self._lim_env = 1.0
        self._lim_sr = 0
        self.eq_high_db = 0.0
        self._eq_coeffs = None
        self._eq_zi = None
        self._eq_sr = 0
        # ---- 线程/故障状态 ----
        self._cb_lock = threading.Lock()
        self._eq_lock = threading.Lock()
        self._hot_lock = threading.RLock()
        self._index_lock = threading.Lock()  # 只保护占比提交，不在锁里读取索引或等待推理。
        self._scope_lock = threading.Lock()
        self._audition_lock = threading.Lock()
        self._scope_in_ring = _AudioRingBuffer(16384)
        self._scope_out_ring = _AudioRingBuffer(16384)
        self._in_event = threading.Event()
        self._worker_thread = None
        self._model_warmup = None
        self._in_ring = None
        self._out_ring = None
        self._io_frame = 480
        self._out_cushion = 1920
        self._asio_reserve = 0
        self._native_stream = None
        self._native_sync = False
        self._loaded_engine = None
        self._game_gpu_priority = False
        self._out_last_sample = 0.0
        self._underrun_active = False
        self._prepare_callback_buffers(480)
        self.muted = False
        self._mute_gain = 1.0
        self._capture_epoch = 0
        self._audition_rec = False
        self._audition_buffer = None
        self._audition_samples = 0
        self._audition_max_samples = 0
        self._audition_stop = threading.Event()
        self._audition_thread = None
        # ---- 实时监听（耳返）独立辅助输出流 ----
        self.live_monitor_enabled = False
        self.live_monitor_gain = 1.0
        self._mon_pref_name = ""
        self._mon_pref_hostapi = ""
        self._mon_lock = threading.Lock()
        self._mon_stream = None
        self._mon_ring = None
        self._mon_start_reads = 0
        self._mon_initial_write = None
        self._mon_sr = 48000
        self._mon_src_sr = 48000
        self._mon_cb_buf = np.empty(8192, dtype=np.float32)
        self._mon_ramp = np.empty_like(self._mon_cb_buf)
        self._mon_last_sample = 0.0
        self._mon_underrun = False
        self._mon_gain_cur = 1.0
        self._mon_paused_by_audition = False
        self._mon_device_label = ""
        self._faulted = False
        self.cuda_faulted = False
        self.last_error = None
        self._error_cb = None

        # ---- 性能统计（回调耗时/推理耗时/回调周期）----
        self._lat_lock = threading.Lock()
        self._lat_cb = deque(maxlen=600)
        self._lat_infer = deque(maxlen=600)
        self._lat_period = deque(maxlen=600)
        self.in_rms_last = 0.0
        self.out_rms_last = 0.0
        self._last_cb_at = 0.0
        self.stat_overflows = 0
        self.stat_underflows = 0
        self.stat_output_underruns = 0
        self.stat_output_repaired_frames = 0
        self.reset_stats()

        self.block_frame = None
        self.block_frame_16k = None
        self.crossfade_frame = None
        self.deesser = None
        self.fx_rack = FxRack(samplerate=48000) if FxRack is not None else None
        self.clarity_enabled = False
        self._clarity = None
        self.singing_c_enabled = False
        self._singing_tone = None
        self.extra_frame = None
        self.lookahead_frame = 0
        self.lookahead_frame_16k = 0
        self.fade_in_window = None
        self.fade_out_window = None
        self.hostapis = None
        self.input_devices = None
        self.input_devices_indices = None
        self.input_wav = None
        self.input_wav_denoise = None
        self.input_wav_res = None
        self.nr_buffer = None
        self.output_buffer = None
        self.output_devices = None
        self.output_devices_indices = None
        self.return_length = None
        self.rms_buffer = None
        self.scope_in = None
        self.scope_out = None
        self.skip_head = None
        self.sola_buffer = None
        self.sola_buffer_frame = None
        self.sola_den_kernel = None
        self.sola_search_frame = None
        self._sola_idx = None
        self._sola_prev_offset = 0
        self._sola_has_energy = False
        self._zero_block = None
        # 首次初始化不强行 sd._terminate()，避免与主线程 PortAudio 设备查询发生跨线程竞态
        try:
            self.update_devices(reinit=False)
        except sd.PortAudioError as exc:
            # 允许声卡服务晚于程序启动，用户仍可在设备页重载。
            self._log("读取音频设备失败，请重载设备列表：%s", exc)

    # ---------- 日志 ----------
    def on_log(self, callback):
        self._log_cb = callback

    def on_error(self, callback):
        """回调出错（尤其 CUDA 故障）时通知界面，参数为 (摘要, 是否 CUDA)。"""
        self._error_cb = callback

    def _log(self, *args):
        msg = args[0] % args[1:] if len(args) > 1 else (args[0] if args else "")
        if self._log_cb:
            try:
                self._log_cb(str(msg))
            except Exception:
                self._logger.exception("engine log callback failed")
        else:
            self._logger.info("%s", msg)

    # ---------- 故障处理 ----------
    def _crash_log_path(self):
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "logs", "realtime_crash.log"
        )

    def _write_crash_log(self, text):
        header = "\n=== %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S")
        body = str(text).rstrip() + "\n"
        try:
            dev = getattr(self.rvc_config, "device", "cpu")
            if torch.cuda.is_available() and str(getattr(dev, "type", dev) or "").lower().startswith("cuda"):
                alloc = torch.cuda.memory_allocated(dev) / 2 ** 20
                resv = torch.cuda.memory_reserved(dev) / 2 ** 20
            else:
                alloc, resv = 0.0, 0.0
            body += "device=%s cuda_faulted=%s allocated=%.1fMiB reserved=%.1fMiB f0=%s\n" % (
                dev, self.cuda_faulted, alloc, resv, getattr(self.cfg, "f0method", "?"),
            )
        except Exception:
            pass
        paths = [self._crash_log_path()]
        try:
            import tempfile

            paths.append(os.path.join(tempfile.gettempdir(), "rvc_realtime_crash.log"))
        except Exception:
            pass
        for path in paths:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(header)
                    f.write(body)
                self._log("音频回调异常，已写入 %s" % path)
                return
            except Exception:
                self._logger.exception("failed to write crash log: %s", path)
                continue

    @staticmethod
    def _extract_error_summary(text):
        """从完整堆栈中提取真正报错行，跳过 PyTorch CUDA 尾部固定提示（如 TORCH_USE_CUDA_DSA）。"""
        lines = [ln.strip() for ln in str(text or "").strip().splitlines() if ln.strip()]
        if not lines:
            return "音频处理异常"
        skip_prefixes = (
            "CUDA kernel errors might be asynchronously reported",
            "For debugging consider passing CUDA_LAUNCH_BLOCKING",
            "Compile with `TORCH_USE_CUDA_DSA`",
            "Compile with 'TORCH_USE_CUDA_DSA'",
            "Device-side assertions were explicitly enabled",
        )
        for ln in reversed(lines):
            if any(ln.startswith(p) for p in skip_prefixes):
                continue
            return ln[:300]
        return lines[-1][:300]

    def _handle_callback_error(self, from_pa_callback=False):
        text = traceback.format_exc()
        faulted_stream = getattr(self, "stream", None)
        self._faulted = True
        self._running = False
        self.last_error = self._extract_error_summary(text)
        is_cuda_err = ("CUDA" in text) or ("illegal memory" in text)
        if is_cuda_err:
            self.cuda_faulted = True

        def _report_and_stop():
            self._logger.error("audio callback failed:\n%s", text)
            if is_cuda_err:
                try:
                    from tools.studio_runtime.cuda_graph import disable_cuda_graphs

                    disable_cuda_graphs("audio callback CUDA error")
                except Exception:
                    self._logger.exception("failed to disable CUDA Graph after callback error")
                self._log("CUDA 出错，本次运行已关闭 CUDA Graph")
            self._write_crash_log(text)
            cb = self._error_cb
            if cb is not None:
                try:
                    cb(self.last_error, bool(self.cuda_faulted))
                except Exception:
                    self._logger.exception("engine error callback failed")
            self._deferred_stop(faulted_stream)

        # 统一交由后台 Python 线程记录日志、发射 UI 信号并异步停流：
        # 1) 严禁在 PortAudio C 回调线程内直接 emit Qt 信号（防 0xC0000409）
        # 2) 避免 _worker_loop 持 _cb_lock 时同步调用 stop_stream() 造成自死锁
        threading.Thread(target=_report_and_stop, name="rvc-cb-err", daemon=True).start()

    def _deferred_stop(self, faulted_stream=None):
        # 不能在声卡回调线程里直接 abort/close 流；仅在当前流仍为出错流时停止，防误杀已重启的新流
        time.sleep(0.2)
        with self._hot_lock:
            if faulted_stream is not None and self.stream is not faulted_stream:
                return
            try:
                self.stop_stream()
            except Exception:
                self._logger.exception("deferred audio stream stop failed")

    # ---------- 状态 ----------
    @staticmethod
    def _pct(values, pct):
        if not values:
            return 0.0
        data = sorted(values)
        idx = int(round((len(data) - 1) * pct))
        return float(data[max(0, min(idx, len(data) - 1))])

    def reset_stats(self):
        with self._lat_lock:
            self._stats_epoch = getattr(self, "_stats_epoch", 0) + 1
            self._blocks_seen = 0
            self._lat_cb.clear()
            self._lat_infer.clear()
            self._lat_period.clear()
            self.stat_overflows = 0
            self.stat_underflows = 0
            self.stat_output_underruns = 0
            self.stat_output_repaired_frames = 0
            self._last_cb_at = 0.0

    def stats_snapshot(self, *, include_timings=False):
        with self._lat_lock:
            cb = list(self._lat_cb)
            epoch = self._stats_epoch
            blocks_seen = self._blocks_seen
            infer = list(self._lat_infer)
            period = list(self._lat_period)
            overflows = int(self.stat_overflows)
            underflows = int(self.stat_underflows)
            output_underruns = int(self.stat_output_underruns)
            repaired = int(self.stat_output_repaired_frames)
        result = {
            "cb_avg_ms": round(sum(cb) / len(cb), 1) if cb else 0.0,
            "cb_p95_ms": round(self._pct(cb, 0.95), 1),
            "cb_p99_ms": round(self._pct(cb, 0.99), 1),
            "infer_avg_ms": round(sum(infer) / len(infer), 1) if infer else 0.0,
            "infer_p95_ms": round(self._pct(infer, 0.95), 1),
            "infer_p99_ms": round(self._pct(infer, 0.99), 1),
            "period_avg_ms": round(sum(period) / len(period), 1) if period else 0.0,
            "samples": len(cb),
            "overflows": overflows,
            "underflows": underflows,
            "output_underruns": output_underruns,
            "output_repaired_frames": repaired,
        }
        if include_timings:
            result.update(stats_epoch=epoch, blocks_seen=blocks_seen, recent_block_ms=cb)
        return result

    def _use_ai_input_nr(self, fn=None):
        use_fn = self.function if fn is None else fn
        return bool(
            getattr(self.cfg, "I_noise_reduce", False)
            and self.ai_denoiser is not None
            and use_fn == "vc"
        )

    @staticmethod
    def list_infer_devices():
        """列举可用推理设备：自动默认、全部 CUDA / DirectML 显卡与 CPU 应急。"""
        items = [("auto", "自动选择（默认最佳显卡）")]
        try:
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    name = torch.cuda.get_device_name(i)
                    vram_gb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                    items.append(("cuda:%d" % i, "GPU %d · %s (%.1f GB)" % (i, name, vram_gb)))
        except Exception:
            pass
        try:
            import torch_directml

            dml_n = int(getattr(torch_directml, "device_count", lambda: 1)())
            for i in range(max(1, dml_n)):
                dname = ""
                try:
                    dname = str(torch_directml.device_name(i) or "").strip()
                except Exception:
                    dname = ""
                lbl = "DirectML GPU %d · %s" % (i, dname) if dname else ("DirectML GPU %d (AMD/Intel)" % i)
                items.append(("dml:%d" % i, lbl))
        except Exception:
            pass
        items.append(("cpu", "CPU（无独显应急 · 延迟较高）"))
        return items

    @staticmethod
    def _activate_cuda_device(dev):
        try:
            if torch.cuda.is_available() and str(getattr(dev, "type", dev) or "").lower().startswith("cuda"):
                torch.cuda.set_device(dev)
        except Exception:
            pass

    def _describe_device(self, dev_str):
        s = str(dev_str or "cpu")
        if s.lower().startswith("cuda") and torch.cuda.is_available():
            try:
                idx = int(s.split(":", 1)[1]) if ":" in s else 0
                return "GPU %d · %s" % (idx, torch.cuda.get_device_name(idx))
            except Exception:
                return s
        if "privateuseone" in s.lower():
            try:
                import torch_directml

                idx = int(s.split(":", 1)[1]) if ":" in s else int(torch_directml.default_device())
                dname = str(torch_directml.device_name(idx) or "").strip()
                if dname:
                    return "DirectML · %s" % dname
            except Exception:
                pass
            return "DirectML GPU (AMD/Intel)"
        return "CPU" if s.lower() == "cpu" else s

    def apply_infer_device(self, spec="auto"):
        """切换推理显卡/CPU（下次启动或重启音频流时生效），同步更新精度与 CUDA Graph 配置。"""
        pref = str(spec or "auto").strip() or "auto"
        self.infer_device_pref = pref
        if self._running:
            return str(getattr(self.rvc_config, "device", "cpu"))
        target_dev = self._default_rvc_device
        target_half = self._default_rvc_is_half
        target_dml = self._default_rvc_dml
        if pref.lower() == "cpu":
            target_dev, target_half, target_dml = "cpu", False, False
        elif pref.lower().startswith("dml"):
            try:
                import torch_directml

                idx = int(pref.split(":", 1)[1]) if ":" in pref else int(torch_directml.default_device())
                target_dev = torch_directml.device(idx)
                target_half, target_dml = False, True
            except Exception:
                self._log("DirectML 设备 %s 不可用，已回退默认设备：%s", pref, self._describe_device(target_dev))
        elif pref.lower().startswith("cuda"):
            try:
                idx = int(pref.split(":", 1)[1]) if ":" in pref else 0
                if torch.cuda.is_available() and 0 <= idx < torch.cuda.device_count():
                    target_dev = "cuda:%d" % idx
                    target_dml = False
                    major, minor = torch.cuda.get_device_capability(idx)
                    name = torch.cuda.get_device_name(idx)
                    mem_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3) + 0.4
                    sm = major + minor / 10.0
                    is_16 = bool(re.search(r"16\d{2}", name)) and sm == 7.5
                    target_half = bool(sm > 6.1 and not is_16 and mem_gb >= 4.0)
                else:
                    self._log("指定显卡 %s 不可用，已回退默认设备：%s", pref, self._describe_device(target_dev))
            except Exception:
                self._log("解析推理设备 %s 失败，已回退默认设备", pref)
        old_dev = getattr(self.rvc_config, "device", "")
        old_dev_str = str(old_dev)
        target_dev_str = str(target_dev)
        self.rvc_config.device = target_dev
        self.rvc_config.is_half = bool(target_half)
        self.rvc_config.dtype = torch.float16 if target_half else torch.float32
        self.rvc_config.dml = bool(target_dml)
        self.rvc_config.precision_mode = str(getattr(self, "precision_mode", "auto") or "auto")
        if old_dev_str != target_dev_str:
            clear_cuda_graph_cache(self)
            self._release_old_rvc(getattr(self, "rvc", None))
            self.rvc = None
            for attr in ("resampler", "resampler2"):
                obj = getattr(self, attr, None)
                if obj is not None:
                    clear_cuda_graph_cache(obj)
                    setattr(self, attr, None)
            try:
                from tools.studio_runtime.cuda_graph import configure_cuda_graph, empty_cuda_cache_safely

                empty_cuda_cache_safely(old_dev)
                self._activate_cuda_device(target_dev)
                configure_cuda_graph(target_dev)
            except Exception:
                pass
            self._log("推理设备已切换为：%s（%s）", self._describe_device(target_dev), target_dev_str)
        else:
            self._activate_cuda_device(target_dev)
        return target_dev_str

    def apply_precision_mode(self, mode="auto"):
        """切换推理精度模式（auto / fp16 / fp32），下次启动或重启音频流时生效。"""
        m = str(mode or "auto").strip().lower()
        if m not in ("auto", "fp16", "fp32"):
            m = "auto"
        old_m = str(getattr(self, "precision_mode", "auto") or "auto")
        self.precision_mode = m
        self.rvc_config.precision_mode = m
        if (not self._running) and old_m != m and getattr(self, "rvc", None) is not None:
            self._release_old_rvc(self.rvc)
            self.rvc = None
            try:
                from tools.studio_runtime.cuda_graph import empty_cuda_cache_safely
                empty_cuda_cache_safely(getattr(self.rvc_config, "device", "cuda:0"))
            except Exception:
                pass
        return m

    def apply_cuda_graph_enabled(self, enabled=True):
        """应用用户 CUDA Graph 开关偏好；关闭时立即清理已抓取的图缓存，避免 WDDM 下触发 TDR。"""
        en = bool(enabled)
        self.cuda_graph_pref = en
        dev = getattr(self.rvc_config, "device", "cpu")
        try:
            from tools.studio_runtime.cuda_graph import set_cuda_graph_preference

            ok = set_cuda_graph_preference(en, device=dev)
        except Exception:
            ok = False
        if not en:
            with self._cb_lock:
                cur_rvc = getattr(self, "rvc", None)
                for obj in (
                    self,
                    cur_rvc,
                    getattr(cur_rvc, "net_g", None),
                    getattr(self, "resampler", None),
                    getattr(self, "resampler2", None),
                ):
                    if obj is not None:
                        try:
                            clear_cuda_graph_cache(obj)
                        except Exception:
                            pass
                if cur_rvc is not None:
                    self._clear_aux_cuda_graphs(cur_rvc)
        return bool(ok)

    def status(self):
        delay = 0.0
        sr = max(1, int(getattr(self.cfg, "samplerate", 48000) or 48000))
        if self._running and self.stream is not None:
            try:
                xfade = float(getattr(self.cfg, "crossfade_time", 0.0) or 0.0)
                sola_s = min(xfade, 0.04)
                look_s = float(getattr(self, "lookahead_frame", 0) or 0) / sr
                cushion_s = float(getattr(self, "_out_cushion", 0)) / sr
                delay = (
                    float(self.stream.latency[-1])
                    + float(getattr(self.cfg, "block_time", 0.0) or 0.0)
                    + cushion_s
                    + sola_s
                )
                if self.function == "vc":
                    delay += look_s
                    if getattr(self.cfg, "I_noise_reduce", False):
                        delay += (GTCRNDenoiser.ALGO_DELAY_S + 0.010) if self._use_ai_input_nr("vc") else sola_s
            except Exception:
                delay = 0.0
        rvc = getattr(self, "rvc", None)
        return {
            "running": bool(self._running),
            "engine_mode": getattr(self.cfg, "engine_mode", STUDIO),
            "sr": int(getattr(self.cfg, "samplerate", 0) or 0),
            "delay_ms": int(round(delay * 1000)),
            "output_cushion_ms": round(1000 * (self._out_cushion - self._asio_reserve) / sr) if self._running else 0,
            "game_mode": self.cfg.game_mode and not getattr(self, "_native_sync", False),
            "game_gpu_priority": self._game_gpu_priority,
            "block_ms": int(round(float(getattr(self.cfg, "block_time", 0.25) or 0.25) * 1000)),
            "infer_ms": int(getattr(self, "stat_infer", 0) or 0),
            "faulted": bool(self._faulted),
            "cuda_faulted": bool(self.cuda_faulted),
            "error": self.last_error,
            "index_backend": getattr(rvc, "index_backend", "none") if rvc is not None else "none",
            "index_requested": bool(self.function == "vc" and self.cfg.index_path and self.cfg.index_rate > 0),
            "index_mismatch": getattr(rvc, "index_mismatch", None),
            "route_epoch": (self._capture_epoch, self.function, id(rvc)),
            "ai_nr_active": self._use_ai_input_nr(),
            "vocoder_fp32": bool(getattr(rvc, "vocoder_fp32", False)) if rvc is not None else False,
            "full_fp32": bool(getattr(rvc, "full_fp32", False)) if rvc is not None else False,
            "lookahead_ms": (round(1000 * self.lookahead_frame / sr) if self._running
                             else round(float(self.cfg.lookahead_time) * 1000)),
            "device": str(getattr(self.rvc_config, "device", "cpu")),
            "fx_meters": (self.fx_rack.get_meters() if getattr(self, "fx_rack", None) is not None
                          and getattr(self, "_native_stream", None) is None else {}),
            "device_label": self._describe_device(getattr(self.rvc_config, "device", "cpu")),
            **self.stats_snapshot(include_timings=True),
        }

    def get_scope(self):
        return getattr(self, "scope_out", None), getattr(self, "scope_in", None)

    def pop_scope_chunks(self):
        """取出自上次轮询以来声卡回调实时吐出的 10ms 音频块（零回调堆分配环形缓冲）。"""
        return self._scope_out_ring.read_all(), self._scope_in_ring.read_all()

    def set_function(self, fn):
        self.function = fn if fn in ("vc", "im") else "vc"

    def set_noise_reduce(self, in_nr=None, out_nr=None):
        """运行中实时热切输入/输出降噪，锁内原子重置状态，无需重启音频流。"""
        with self._cb_lock:
            if in_nr is not None:
                new_in = bool(in_nr)
                if new_in != bool(getattr(self.cfg, "I_noise_reduce", False)):
                    self.cfg.I_noise_reduce = new_in
                    if self.rvc is not None and hasattr(self.rvc, "reset_speech_history"):
                        self.rvc.reset_speech_history()
                    if self.ai_denoiser is not None:
                        self.ai_denoiser.reset()
                    if self.nr_buffer is not None:
                        self.nr_buffer.zero_()
                    if self.input_wav_denoise is not None and self.input_wav is not None:
                        self.input_wav_denoise.copy_(self.input_wav)
            if out_nr is not None:
                new_out = bool(out_nr)
                if new_out != bool(getattr(self.cfg, "O_noise_reduce", False)):
                    self.cfg.O_noise_reduce = new_out
                    if self.output_buffer is not None:
                        self.output_buffer.zero_()
        if in_nr is not None:
            if self._running:
                mode_tag = "GTCRN AI" if self.ai_denoiser is not None else "TorchGate"
                self._log("输入降噪已%s%s", "开启" if in_nr else "关闭", ("（%s）" % mode_tag) if in_nr else "")
            else:
                self._log("输入降噪已%s", "开启" if in_nr else "关闭")
        if out_nr is not None:
            self._log("输出降噪已%s", "开启（TorchGate）" if out_nr else "关闭")

    def set_muted(self, muted):
        """10 ms 平滑淡入淡出瞬时静音（不影响后台静音试听采集）。"""
        self.muted = bool(muted)

    def start_audition(self, max_seconds=10.0):
        """开始内存环录试听（不写磁盘，静音状态下也可悄声自检变声效果）。"""
        self.stop_audition_playback()
        sr = max(1, int(getattr(self.cfg, "samplerate", 48000) or 48000))
        samples = int(max(1.0, float(max_seconds)) * sr)
        buf = np.empty(samples, dtype=np.float32)
        with self._audition_lock:
            self._audition_buffer = buf
            self._audition_samples = 0
            self._audition_max_samples = samples
            self._audition_rec = True

    def stop_audition(self):
        sr = max(1, int(getattr(self.cfg, "samplerate", 48000) or 48000))
        with self._audition_lock:
            self._audition_rec = False
            buf, n = self._audition_buffer, self._audition_samples
            self._audition_buffer = None
            self._audition_samples = 0
        if buf is None:
            return np.zeros(0, dtype=np.float32), sr
        return buf[:n], sr

    def stop_audition_playback(self):
        self._audition_stop.set()
        t = self._audition_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._audition_thread = None
        self._mon_paused_by_audition = False

    @staticmethod
    def _is_virtual_cable(name):
        low = (name or "").lower()
        return any(
            k in low
            for k in ("voicemeeter", "vb-audio", "cable", "virtual", "vaio", "虚拟", "steam streaming")
        )

    @classmethod
    def resolve_monitor_candidates(cls, preferred_name="", preferred_hostapi="", exclude_name=""):
        """返回按优先级排序的监听输出候选列表 [(idx, name, sr, hostapi_name), ...]。"""
        devs = sd.query_devices()
        apis = sd.query_hostapis()
        host_map = {}
        for api in apis:
            aname = api.get("name", "")
            for di in api.get("devices", []):
                host_map[di] = aname

        cands = []
        seen_idx = set()

        def _add(i):
            if not isinstance(i, int) or i < 0 or i >= len(devs) or i in seen_idx:
                return
            # ASIO 主流独占驱动，耳返、试听和测试音只能使用非 ASIO 输出。
            if _is_asio(host_map.get(i)):
                return
            d = devs[i]
            if d.get("max_output_channels", 0) <= 0:
                return
            seen_idx.add(i)
            cands.append((
                i, d["name"],
                int(d.get("default_samplerate", 48000) or 48000),
                host_map.get(i, ""),
            ))

        api_order = []
        for h in (preferred_hostapi, "WASAPI", "DirectSound", "MME", ""):
            if h not in api_order:
                api_order.append(h)

        pref = (preferred_name or "").strip()
        if pref and pref not in ("自动选择耳机", "__auto__"):
            for exact in (True, False):
                for api_hint in api_order:
                    for i, d in enumerate(devs):
                        if d["max_output_channels"] <= 0:
                            continue
                        if api_hint and api_hint.upper() not in host_map.get(i, "").upper():
                            continue
                        dn = d["name"]
                        matched = (dn == pref) if exact else (dn.startswith(pref) or pref.startswith(dn))
                        if matched:
                            _add(i)
            if cands:
                return cands

        excl = (exclude_name or "").strip()
        def _is_ok_auto(d):
            if d["max_output_channels"] <= 0 or cls._is_virtual_cable(d["name"]):
                return False
            if excl and (d["name"] == excl or d["name"].startswith(excl) or excl.startswith(d["name"])):
                return False
            return True

        # 自动模式：优先 WASAPI 系统默认输出，其次升级系统默认设备到 WASAPI，再回退其它真实耳机/扬声器
        for api in apis:
            if "WASAPI" in api.get("name", "").upper():
                di = api.get("default_output_device", -1)
                if isinstance(di, int) and 0 <= di < len(devs) and _is_ok_auto(devs[di]):
                    _add(di)
        try:
            def_idx = sd.default.device[1]
            if isinstance(def_idx, int) and 0 <= def_idx < len(devs) and _is_ok_auto(devs[def_idx]):
                def_name = devs[def_idx]["name"]
                for i, d in enumerate(devs):
                    if "WASAPI" in host_map.get(i, "").upper() and d["max_output_channels"] > 0:
                        if d["name"] == def_name or d["name"].startswith(def_name):
                            _add(i)
                _add(def_idx)
        except Exception:
            pass
        for api_hint in ("WASAPI", "DirectSound", "MME", ""):
            for kw in ("耳机", "headphone", "扬声器", "speaker", "光纤", ""):
                for i, d in enumerate(devs):
                    if not _is_ok_auto(d):
                        continue
                    if api_hint and api_hint.upper() not in host_map.get(i, "").upper():
                        continue
                    if kw and kw not in d["name"].lower():
                        continue
                    _add(i)
        return cands

    @classmethod
    def resolve_monitor_device(cls, preferred_name="", preferred_hostapi="", exclude_name=""):
        """解析首选监听设备，返回 (idx, name, sr, hostapi_name)；无可用设备时 idx 为 None。"""
        cands = cls.resolve_monitor_candidates(preferred_name, preferred_hostapi, exclude_name)
        return cands[0] if cands else (None, "", 48000, "")

    def play_audition(
        self, audio, sr, preferred_name="", preferred_hostapi="",
        exclude_name="", on_done=None,
    ):
        """在独立线程中通过监听设备回放试听音频（WASAPI 优先 + 自动回退 + 静音检测）。"""
        self.stop_audition_playback()
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size < 200:
            if on_done:
                on_done("录音太短，没有采集到声音")
            return False
        peak = float(np.max(np.abs(arr)))
        dur = arr.size / float(max(1, int(sr)))
        if peak < 1e-4:
            if on_done:
                on_done("未检测到有效人声（可能未开口或被响应阈值过滤），请说话后再点回放")
            return False
        cands = self.resolve_monitor_candidates(preferred_name, preferred_hostapi, exclude_name)
        if not cands:
            if on_done:
                on_done("未找到可用的监听输出设备，请在「音频设备 → 监听设备」中选择")
            return False
        arr = np.clip(arr, -0.98, 0.98)
        self._audition_stop.clear()
        self._mon_paused_by_audition = True
        peak_db = 20.0 * float(np.log10(max(peak, 1e-6)))
        primary = cands[0]

        def _resample(sig, src_sr, dst_sr):
            if dst_sr <= 0 or dst_sr == src_sr:
                return sig, src_sr
            g = math.gcd(int(src_sr), int(dst_sr))
            up, down = int(dst_sr) // g, int(src_sr) // g
            if up <= 64 and down <= 64:
                return resample_poly(sig, up, down).astype(np.float32, copy=False), dst_sr
            n_new = max(1, int(round(sig.size * float(dst_sr) / float(src_sr))))
            out = np.interp(
                np.linspace(0.0, sig.size - 1, n_new, dtype=np.float32),
                np.arange(sig.size, dtype=np.float32),
                sig,
            ).astype(np.float32)
            return out, dst_sr

        def _runner():
            err = ""
            played = False
            last_exc = ""
            for dev_idx, dev_name, dev_sr, api_name in cands[:4]:
                if self._audition_stop.is_set():
                    played = True
                    break
                try:
                    sig, play_sr = _resample(arr, int(sr), int(dev_sr))
                    # 尾部补 80ms 静音，防止 PortAudio 关流时截断最后一个音节
                    sig = np.pad(sig, (0, max(256, int(play_sr * 0.08))))
                    step = max(256, play_sr // 50)
                    max_out = max(1, int(sd.query_devices(dev_idx)["max_output_channels"]))
                    ch_tries = []
                    for _c in (min(2, max_out), max_out, 1):
                        if 1 <= _c <= max_out and _c not in ch_tries:
                            ch_tries.append(_c)
                    out_st = None
                    nch = ch_tries[0]
                    open_err = None
                    for cand_ch in ch_tries:
                        try:
                            out_st = sd.OutputStream(
                                device=dev_idx, samplerate=play_sr, channels=cand_ch,
                                dtype="float32", blocksize=step,
                            )
                            nch = cand_ch
                            break
                        except Exception as _oe:  # noqa: BLE001
                            open_err = _oe
                    if out_st is None:
                        raise open_err or RuntimeError("无法打开监听输出流")
                    buf = np.zeros((step, nch), dtype=np.float32)
                    with out_st:
                        pos = 0
                        while pos < sig.size and not self._audition_stop.is_set():
                            seg = sig[pos : pos + step]
                            if seg.size < step:
                                seg = np.pad(seg, (0, step - seg.size))
                            if nch == 1:
                                buf[:, 0] = seg
                            else:
                                buf[:, 0] = seg
                                buf[:, 1] = seg
                                if nch > 2:
                                    buf[:, 2:] = 0.0
                            out_st.write(buf)
                            pos += step
                    played = True
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = "%s [%s]: %s" % (dev_name, api_name, exc)
            if not played:
                err = last_exc or "监听设备打开失败"
            self._mon_paused_by_audition = False
            if on_done:
                try:
                    on_done(err)
                except Exception:
                    pass

        self._audition_thread = threading.Thread(
            target=_runner, name="rvc-audition-play", daemon=True
        )
        self._audition_thread.start()
        self._log(
            "试听回放中（%.1fs · 峰值 %.1f dB · 监听：%s [%s]）",
            dur, peak_db, primary[1], primary[3],
        )
        return True

    def play_test_tone(self, preferred_name="", preferred_hostapi="", exclude_name="", on_done=None):
        """向监听设备播放一段轻柔双音提示（0.35s，-18 dBFS），一键确认耳机/音响能出声。"""
        sr = 48000
        n1, n2 = int(sr * 0.16), int(sr * 0.20)
        t1 = np.arange(n1, dtype=np.float32) / sr
        t2 = np.arange(n2, dtype=np.float32) / sr
        env1 = np.sin(np.pi * np.linspace(0.0, 1.0, n1, dtype=np.float32)) ** 0.7
        env2 = np.sin(np.pi * np.linspace(0.0, 1.0, n2, dtype=np.float32)) ** 0.7
        tone = np.concatenate([
            0.13 * env1 * np.sin(2.0 * np.pi * 523.25 * t1),
            0.13 * env2 * np.sin(2.0 * np.pi * 659.25 * t2),
        ]).astype(np.float32)
        return self.play_audition(
            tone, sr, preferred_name=preferred_name,
            preferred_hostapi=preferred_hostapi, exclude_name=exclude_name,
            on_done=on_done,
        )

    def set_live_monitor(self, enabled=None, preferred_name=None, preferred_hostapi=None, gain=None):
        """配置并热切换实时监听（耳返）独立辅助输出流，不阻塞主虚拟麦输出。"""
        need_restart = False
        if gain is not None:
            self.live_monitor_gain = max(0.0, min(1.5, float(gain)))
        if preferred_name is not None:
            new_pref = str(preferred_name or "").strip()
            if new_pref != self._mon_pref_name:
                self._mon_pref_name = new_pref
                need_restart = True
        if preferred_hostapi is not None:
            new_host = str(preferred_hostapi or "").strip()
            if new_host != self._mon_pref_hostapi:
                self._mon_pref_hostapi = new_host
                need_restart = True
        if enabled is not None:
            new_en = bool(enabled)
            if new_en != self.live_monitor_enabled:
                self.live_monitor_enabled = new_en
                need_restart = True
        with self._hot_lock:
            if not self._running:
                return
            if not self.live_monitor_enabled:
                self.stop_live_monitor()
            elif need_restart or self._mon_stream is None:
                self.stop_live_monitor()
                self.start_live_monitor()

    def _is_same_as_main_output(self, dev_name):
        main_out = (getattr(self.cfg, "sg_output_device", "") or "").strip()
        dn = (dev_name or "").strip()
        if not main_out or not dn:
            return False
        return dn == main_out or dn.startswith(main_out) or main_out.startswith(dn)

    def start_live_monitor(self):
        """启动独立实时监听输出流（WASAPI 优先 + 自动回退 + 同设备防回声跳过）。"""
        with self._mon_lock:
            if self._mon_stream is not None:
                return True
            main_out = (getattr(self.cfg, "sg_output_device", "") or "").strip()
            host = self._mon_pref_hostapi or (getattr(self.cfg, "sg_hostapi", "") or "")
            cands = self.resolve_monitor_candidates(
                preferred_name=self._mon_pref_name,
                preferred_hostapi=host,
                exclude_name=main_out,
            )
            if not cands:
                self._log("实时监听：未找到可用的耳机/扬声器输出设备")
                return False
            if self._is_same_as_main_output(cands[0][1]):
                self._log("实时监听：当前监听设备与主输出设备相同，已跳过双开以避免回声")
                return False
            src_sr = max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000))
            last_exc = ""
            for dev_idx, dev_name, dev_sr, api_name in cands[:4]:
                if self._is_same_as_main_output(dev_name):
                    continue
                try:
                    mon_sr = max(8000, int(dev_sr or 48000))
                    mon_block = max(64, mon_sr // 100)  # 10 ms 回调块
                    max_out = max(1, int(sd.query_devices(dev_idx)["max_output_channels"]))
                    ch_tries = []
                    for _c in (min(2, max_out), max_out, 1):
                        if 1 <= _c <= max_out and _c not in ch_tries:
                            ch_tries.append(_c)
                    # 主流可能整次送来一个 ASIO 硬件缓冲。预留一次最大写入和追帧余量，
                    # 避免低采样率上采样后，一次写入就覆盖仍未消费的数据。
                    max_push = (self._cb_out_buf.size * mon_sr + src_sr - 1) // src_sr
                    ring = _AudioRingBuffer(max(int(0.4 * mon_sr), max_push + 10 * mon_block))
                    # 共享 WASAPI 可能在启动时连取三帧，也可能迟到数十毫秒。
                    # 只在启动期收回排队的数字静音，保留真实音频。
                    shared_pair = (
                        api_name == "Windows WASAPI" and self.cfg.sg_hostapi == "Windows WASAPI"
                        and not self.cfg.sg_wasapi_exclusive
                    )
                    self._mon_initial_write = None
                    self._mon_start_reads = 8 if shared_pair else 0
                    prefill = 3 * mon_block if shared_pair else max(mon_block, int(0.02 * mon_sr))
                    ring.write(np.zeros(prefill, dtype=np.float32))
                    self._mon_src_sr = src_sr
                    self._mon_sr = mon_sr
                    self._mon_ring = ring
                    self._mon_last_sample = 0.0
                    self._mon_underrun = False
                    self._mon_gain_cur = float(self.live_monitor_gain)
                    resampler = None if src_sr == mon_sr else _MonitorResampler(
                        src_sr, mon_sr, self._cb_out_buf.size
                    )
                    st = None
                    open_err = None
                    for cand_ch in ch_tries:
                        try:
                            st = sd.OutputStream(
                                device=dev_idx, samplerate=mon_sr, channels=cand_ch,
                                dtype="float32", blocksize=mon_block,
                                callback=self._monitor_callback,
                            )
                            break
                        except Exception as _oe:  # noqa: BLE001
                            open_err = _oe
                    if st is None:
                        raise open_err or RuntimeError("无法打开实时监听流")
                    # 先发布原子状态与流引用再 start，避免回调启动瞬间空读 20ms 预填充
                    self._mon_stream = st
                    self._mon_state = (ring, mon_sr, resampler)
                    try:
                        st.start()
                    except Exception:
                        self._mon_state = None
                        self._mon_stream = None
                        try:
                            st.close()
                        except Exception:
                            pass
                        raise
                    self._mon_device_label = "%s [%s]" % (dev_name, api_name)
                    self._log("实时监听已开启（%s · %d Hz）", self._mon_device_label, mon_sr)
                    return True
                except Exception as exc:  # noqa: BLE001
                    last_exc = "%s [%s]: %s" % (dev_name, api_name, exc)
                    self._mon_state = None
                    self._mon_ring = None
            self._log("实时监听开启失败：%s", last_exc or "无可用监听设备")
            return False

    def stop_live_monitor(self):
        """安全停止并关闭实时监听辅助流。"""
        with self._mon_lock:
            self._mon_state = None
            st, self._mon_stream = self._mon_stream, None
            ring, self._mon_ring = self._mon_ring, None
            was_active = bool(self._mon_device_label)
            self._mon_device_label = ""
        if st is not None:
            try:
                st.abort()
            except Exception:
                pass
            try:
                st.close()
            except Exception:
                pass
        if ring is not None:
            ring.clear()
        if was_active and self._running:
            self._log("实时监听已关闭")

    def _push_live_monitor(self, y_mono):
        """将主回调产出的单声道帧异步推入监听环形缓冲（相位连续重采样 + 单锁淡化追帧）。"""
        state = getattr(self, "_mon_state", None)
        if state is None or self._mon_paused_by_audition or y_mono.size == 0:
            return
        ring, dst_sr, resampler = state
        sig = y_mono if resampler is None else resampler.process(y_mono)
        # 追帧时完整保留本次重采样后的音频和 20 ms 耳返余量。
        # 小缓冲沿用 90/35 ms 阈值，不额外填充静音或延长监听延迟。
        max_keep = max(1024, int(0.090 * dst_sr), sig.size + int(0.050 * dst_sr))
        target_keep = max(512, int(0.035 * dst_sr), sig.size + int(0.020 * dst_sr))
        initial = getattr(self, "_mon_start_reads", 0) == 8 and sig.size == dst_sr // 100
        if initial:
            # 首读前若已触发追帧，至少保留四个完整回调，交由首读判断静音余量。
            target_keep = max(target_keep, 4 * sig.size)
        ring.write_and_trim(sig, max_keep, target_keep, xfade_len=64)
        if initial:
            self._mon_initial_write = time.perf_counter()

    def _monitor_callback(self, outdata, frames, times, status):
        """独立实时监听 10 ms 回调：读取监听缓冲、平滑音量与防咔哒淡入淡出。"""
        try:
            ring = self._mon_ring
            if ring is None or not self._running or self._faulted:
                outdata.fill(0.0)
                return
            if frames <= 0 or frames > self._mon_cb_buf.size:
                outdata.fill(0.0)
                return
            buf = self._mon_cb_buf[:frames]
            if self._mon_start_reads:
                hop = max(64, self._mon_sr // 100)
                limit = 3 * hop
                # 刚写完就连取三次时，下一次写入可能晚于监听的第四次读取。
                # 仅首读位于前半个回调周期时少丢一帧已有静音，不额外写入或等待。
                last = getattr(self, "_mon_initial_write", None)
                if self._mon_start_reads == 8 and frames == hop and last is not None:
                    if 0. <= time.perf_counter() - last < .5 * hop / self._mon_sr:
                        limit += hop
                self._mon_start_reads -= 1
                got = ring.read_into(buf, limit)
            else:
                got = ring.read_into(buf)
            if got < frames:
                fade_start = float(buf[got - 1]) if got > 0 else float(self._mon_last_sample)
                fade_n = min(64, frames - got)
                if fade_n > 0 and abs(fade_start) > 1e-5:
                    np.multiply(self._cb_fades[fade_n][::-1], fade_start, out=buf[got : got + fade_n])
                self._mon_underrun = True
            elif self._mon_underrun:
                fade_n = min(64, frames)
                buf[:fade_n] *= self._cb_fades[fade_n]
                self._mon_underrun = False
            self._mon_last_sample = float(buf[-1]) if frames > 0 else 0.0

            target_g = 0.0 if self._mon_paused_by_audition else float(self.live_monitor_gain)
            prev_g = float(self._mon_gain_cur)
            if abs(target_g - prev_g) > 1e-4:
                ramp = self._mon_ramp[:frames]
                np.multiply(self._cb_index[:frames], (target_g - prev_g) / max(1, frames - 1), out=ramp)
                ramp += prev_g
                buf *= ramp
                self._mon_gain_cur = target_g
            elif target_g < 1e-4:
                buf.fill(0.0)
            elif abs(target_g - 1.0) > 1e-4:
                buf *= target_g
            np.clip(buf, -0.98, 0.98, out=buf)

            if outdata.ndim == 1:
                outdata[:] = buf
            elif outdata.shape[1] <= 2:
                outdata[:] = buf[:, None]
            else:
                outdata[:, :2] = buf[:, None]
                outdata[:, 2:] = 0.0
        except Exception:
            try:
                outdata.fill(0.0)
            except Exception:
                pass

    def set_scope(self, enabled):
        self.show_scope = bool(enabled)

    def set_gain(self, input_gain=None, output_gain=None):
        if input_gain is not None:
            self.input_gain = float(input_gain)
        if output_gain is not None:
            self.output_gain = float(output_gain)

    def set_eq_high(self, db):
        """高架衰减：db<=0 表示不处理，正数表示在 4.5kHz 以上衰减该 dB 数。"""
        try:
            db = float(db)
        except Exception:
            db = 0.0
        with self._eq_lock:
            self.eq_high_db = max(0.0, db)
            self._eq_coeffs = None
            self._eq_zi = None
        if getattr(self, "fx_rack", None) is not None:
            if self.eq_high_db > 0.05:
                self.fx_rack.update_module(
                    "eq", auto_mount=True, high_shelf_db=-self.eq_high_db, enabled=True,
                )
            else:
                self.fx_rack.update_module("eq", auto_mount=False, high_shelf_db=0.0)

    def set_voice_sim(self, amount):
        """0..1：0=原始，1=接近语音软件（低通 8k + 高架 -2dB）。"""
        try:
            v = float(amount)
        except Exception:
            v = 0.0
        self.voice_sim = max(0.0, min(1.0, v))
        if getattr(self, "fx_rack", None) is not None:
            on = self.voice_sim > 0.001
            self.fx_rack.update_module(
                "voice_sim", auto_mount=on, amount=self.voice_sim * 100.0, enabled=on,
            )

    def set_fx_rack_state(self, raw_state):
        """更新模块化效果机架顺序、开关与参数（运行中实时热生效）。"""
        if getattr(self, "fx_rack", None) is None:
            return None
        return self.fx_rack.set_state(raw_state)

    def get_fx_rack_state(self):
        if getattr(self, "fx_rack", None) is None:
            return None
        return self.fx_rack.get_state()

    def get_fx_meters(self):
        if getattr(self, "fx_rack", None) is None:
            return {}
        return self.fx_rack.get_meters()

    def set_naturalness(self, amount):
        """0..1：实时真人自然度增强（去胸腔闷轰 + 语调微展 + 防男声低频恐怖谷托底 + 呼吸微观动态，0 延迟）。"""
        try:
            v = float(amount)
        except Exception:
            v = 0.0
        v = max(0.0, min(1.0, v))
        self.naturalness = v
        rvc = getattr(self, "rvc", None)
        if rvc is not None and hasattr(rvc, "change_naturalness"):
            rvc.change_naturalness(v)

    @staticmethod
    def _peaking_sos(sr, f0, q, gain_db):
        A = 10.0 ** (float(gain_db) / 40.0)
        w0 = 2.0 * math.pi * min(float(f0), sr * 0.45) / float(sr)
        cw = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * float(q))
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / A
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

    def _apply_chest_deboom(self, x):
        """男→女变声前置去胸腔闷轰（165Hz 温和凹陷 + 2.5kHz 轻提清晰度），减少 HuBERT 源男腔残留（0 延迟）。"""
        amt = float(getattr(self, "naturalness", 0.0) or 0.0)
        if amt <= 0.01 or self.function != "vc" or float(getattr(self.cfg, "pitch", 0)) < 4.5:
            self._deboom_state = None
            return x
        sr = int(getattr(self.cfg, "samplerate", 0) or 0)
        if sr < 16000 or x.size == 0:
            return x
        key = (sr, int(round(amt * 20)))
        st = getattr(self, "_deboom_state", None)
        if st is None or st[0] != key:
            s1 = self._peaking_sos(sr, 165.0, 0.85, -4.0 * amt)
            s2 = self._peaking_sos(sr, 2500.0, 0.75, 1.8 * amt)
            sos = np.vstack([s1, s2])
            zi = st[2] if (st is not None and st[1].shape == sos.shape) else np.zeros((sos.shape[0], 2), dtype=np.float64)
            st = (key, sos, zi)
        _, sos, zi = st
        y, z = sosfilt(sos, np.asarray(x, dtype=np.float64), zi=zi)
        self._deboom_state = (key, sos, z)
        return y.astype(np.float32)

    def _apply_voice_sim(self, x):
        mix = float(getattr(self, "voice_sim", 0.0) or 0.0)
        if mix <= 0.001:
            return x
        sr = int(getattr(self.cfg, "samplerate", 0) or 0)
        if sr <= 0:
            return x
        cutoff = min(16000.0 - 8000.0 * mix, sr / 2.0 - 200.0)
        shelf = -2.0 * mix
        nch = x.shape[1] if x.ndim > 1 else 1
        key = (sr, nch, round(cutoff, 1), round(shelf, 2))
        if getattr(self, "_sim_state", None) is None or self._sim_state[0] != key:
            lp_b, lp_a = butter(2, cutoff / (sr / 2.0), btype="low")
            sh_b, sh_a = self._design_high_shelf(sr, shelf)
            self._sim_state = (key, lp_b, lp_a, sh_b, sh_a,
                               np.zeros((nch, 2)), np.zeros((nch, 2)))
        _, lp_b, lp_a, sh_b, sh_a, zlp, zsh = self._sim_state
        if x.ndim == 1:
            y, z = lfilter(lp_b, lp_a, x, zi=zlp[0]); zlp[0] = z
            y, z = lfilter(sh_b, sh_a, y, zi=zsh[0]); zsh[0] = z
            return y.astype(np.float32, copy=False)
        out = np.empty_like(x)
        for ch in range(x.shape[1]):
            y, z = lfilter(lp_b, lp_a, x[:, ch], zi=zlp[ch]); zlp[ch] = z
            y, z = lfilter(sh_b, sh_a, y, zi=zsh[ch]); zsh[ch] = z
            out[:, ch] = y
        return out

    def _apply_dc_block(self, x):
        """20Hz 一阶高通，去掉直流和低频轰鸣。"""
        sr = int(getattr(self.cfg, "samplerate", 0) or 0)
        if sr <= 0:
            return x
        nch = x.shape[1] if x.ndim > 1 else 1
        key = (sr, nch)
        if getattr(self, "_hp_state", None) is None or self._hp_state[0] != key:
            a = float(math.exp(-2.0 * math.pi * 20.0 / sr))
            self._hp_state = (key, [a, -a], [1.0, -a], np.zeros((nch, 1)))
        _, b, aa, zi = self._hp_state
        if x.ndim == 1:
            y, z = lfilter(b, aa, x, zi=zi[0])
            zi[0] = z
            return y.astype(np.float32, copy=False)
        out = np.empty_like(x)
        for ch in range(x.shape[1]):
            y, z = lfilter(b, aa, x[:, ch], zi=zi[ch])
            out[:, ch] = y
            zi[ch] = z
        return out

    def _apply_input_hpf(self, x):
        """输入前置 80Hz 二阶高通：滤掉喷麦/交流哼声/桌面低频，提升 F0 稳度。"""
        sr = int(getattr(self.cfg, "samplerate", 0) or 0)
        if sr <= 0 or x.size == 0:
            return x
        if getattr(self, "_in_hp_state", None) is None or self._in_hp_state[0] != sr:
            sos = butter(2, 80.0, btype="highpass", fs=sr, output="sos")
            self._in_hp_state = (sr, sos, np.zeros((sos.shape[0], 2), dtype=np.float64))
        sr_, sos, zi = self._in_hp_state
        y, z = sosfilt(sos, np.asarray(x, dtype=np.float64), zi=zi)
        self._in_hp_state = (sr_, sos, z)
        return y.astype(np.float32)

    def _apply_noise_gate(self, indata, speech=0.0):
        """带滞回 + Hold/Attack/Release 的平滑噪声门，避免硬切零咔哒与吞字尾。"""
        thr_db = float(getattr(self.cfg, "threhold", -60))
        if thr_db <= -60.0 or indata.size == 0:
            self._gate_gain = 1.0
            self._gate_hold = 0
            self._gate_floor = None
            return indata
        zc = max(1, int(self.zc))
        n = indata.shape[0]
        n_hops = max(1, n // zc)
        open_thr = 10.0 ** (thr_db / 20.0)
        close_thr = 10.0 ** ((thr_db - 4.0) / 20.0)
        hold_hops = 18  # 180 ms 保持，防止截断字尾与气口
        atk_step = 1.0  # 10 ms 内快速打开
        rel_mul = 0.72 + 0.12 * speech  # 对话时把保持期后的 20 dB 衰减从 70 ms 放缓到 130 ms
        g = float(getattr(self, "_gate_gain", 1.0))
        hold = int(getattr(self, "_gate_hold", 0))
        gains = np.empty(n_hops + 1, dtype=np.float32)
        gains[0] = g
        hop_rms = np.sqrt(
            np.mean(indata[: n_hops * zc].reshape(n_hops, zc) ** 2, axis=1, dtype=np.float64) + 1e-12
        )
        # 安静房间里，换气和送气音可能低于门限。只在底噪显著低于门限时
        # 短暂放行有明显能量反差的弱音，保留用户设置的高门限。
        floor = getattr(self, "_gate_floor", None)
        if floor is None:
            floor = open_thr
        sensitivity = speech * max(0.0, min(1.0, (-40.0 - thr_db) / 10.0))
        for i in range(n_hops):
            rms = float(hop_rms[i])
            onset_thr = open_thr
            if sensitivity > 0.0:
                level = min(rms, open_thr)
                floor += (0.12 if level < floor else 0.025) * (level - floor)
                contrast = max(0.0, min(1.0, (0.24 - floor / open_thr) * 6.0))
                onset_thr *= 1.0 - 0.76 * sensitivity * contrast
            if rms >= onset_thr:
                # 阈值往往由元音触发。只回看本块内紧邻的弱起音，保留首采样
                # 的跨块增益，不提前开启下一块。
                if speech > 0.0 and i and g < 1.0:
                    first = i
                    while first > max(0, i - 4) and hop_rms[first - 1] >= 0.20 * open_thr:
                        first -= 1
                    lead = gains[max(1, first):i + 1]
                    lead += (1.0 - lead) * speech
                hold = hold_hops if rms >= open_thr else max(hold, 5)
                g = min(1.0, g + atk_step)
            elif hold > 0 or rms >= close_thr:
                if hold > 0:
                    hold -= 1
                g = min(1.0, g + atk_step * 0.5)
            else:
                g *= rel_mul
                if g < 1e-3:
                    g = 0.0
            gains[i + 1] = g
        self._gate_floor = floor if sensitivity > 0.0 else None
        self._gate_gain = g
        self._gate_hold = hold
        env = np.interp(
            np.linspace(0.0, n_hops, n, endpoint=False),
            np.arange(n_hops + 1, dtype=np.float32),
            gains,
        ).astype(np.float32)
        # 字头恰好在分块首帧时没有可回看的帧。缩短上升段，保留跨块首采样。
        if speech > 0.0:
            for i in np.flatnonzero(np.diff(gains) > 0.1):
                ramp = env[i * zc : (i + 1) * zc]
                t = np.arange(ramp.size, dtype=np.float32) / zc
                ramp += speech * (gains[i + 1] - gains[i]) * (1.0 - (1.0 - t) ** 5 - t)
        return indata * env

    @staticmethod
    def _fricative_weight(input_16k, start, length):
        """每 10 ms 估计一次擦音强度，仅使用当前窗口内已有的 16 kHz 音频。"""
        # 平滑核两侧各取一帧现有上下文，避免重叠区在块边缘使用不同的权重。
        left = min(start, 1)
        right = int(start + length < input_16k.shape[0] // 160)
        history = min(24, start - left)
        frames = input_16k[(start - left - history) * 160 : (start + length + right) * 160]
        frames = frames.reshape(1, length + left + right + history, 160)
        # 一阶差分能量相对全带能量的比例。帧内差分避免把块间跳变误认成擦音。
        power = frames.square().mean(dim=-1)
        diff_power = (frames[..., 1:] - frames[..., :-1]).square().mean(dim=-1)
        brightness = diff_power / (power + 1e-8)
        weight = ((brightness - 0.55) / 1.05).clamp(0.0, 1.0)
        rms = power.sqrt()
        weight = weight * ((rms - 0.002) / 0.005).clamp(0.0, 1.0)
        # 轻声的短促气流能量低于强擦音。仍需足够的高频占比，避免抬升低频底噪。
        air = ((brightness - 0.30) / 0.92).clamp(0.0, 1.0)
        air = air * ((rms - 0.0004) / 0.0014).clamp(0.0, 1.0)
        weight = torch.maximum(weight, 0.80 * air).unsqueeze(1)
        # 扣除过去 250 ms 持续存在的高频底噪。历史过短时避免误扣长辅音。
        if history == 24:
            floor = -F.max_pool1d(-weight, kernel_size=history + 1, stride=1)
            weight = weight[:, :, history:] - floor
            # 低电平稳态信号的帧间舍入误差不应触发保护。
            weight = torch.where(weight < 0.001, 0.0, weight)
        else:
            weight = weight[:, :, history:]
        smooth = F.avg_pool1d(weight, 3, stride=1, padding=1, count_include_pad=False)
        return smooth[:, :, left:left + length]

    @staticmethod
    def _breath_weight(input_16k, cp, sh, rl):
        """从输入窗口和基频计算逐帧气声权重，图内不读取可变的引擎状态。"""
        p_len = input_16k.shape[0] // 160
        half = 5  # 11 帧 = 110 ms 居中窗口（<=80 ms 正常清辅音权重保持 0）
        lo_i = max(0, sh - half)
        hi_i = min(p_len, sh + rl + half)
        uv_f = (cp[lo_i:hi_i] < 1.0).float().reshape(1, 1, -1)
        pad_l = half - (sh - lo_i)
        pad_r = half - (hi_i - (sh + rl))
        if pad_l > 0 or pad_r > 0:
            uv_f = F.pad(uv_f, (max(0, pad_l), max(0, pad_r)), mode="replicate")
        uv_sust = F.avg_pool1d(uv_f, kernel_size=2 * half + 1, stride=1, padding=0)[:, :, :rl]
        breath_w = torch.clamp((uv_sust - 0.72) / 0.25, 0.0, 1.0)
        s0 = sh * 160
        x16 = input_16k[s0 : s0 + rl * 160].reshape(1, 1, -1)
        rms16 = torch.sqrt(
            F.avg_pool1d(x16 * x16, kernel_size=320, stride=160, padding=160, count_include_pad=False)[:, :, :rl]
            + 1e-12
        )
        quiet_w = torch.clamp((0.085 - rms16) / 0.040, 0.0, 1.0)
        fricative = VoiceEngine._fricative_weight(input_16k, sh, rl)
        # 元音刚结束时逐步恢复气声压制。只读已有的 F0 历史，不延长浊音。
        recent = (cp[max(0, sh - 12):sh + rl] > 0).float().reshape(1, 1, -1)
        if sh < 12:
            recent = F.pad(recent, (12 - sh, 0))
        tail = (F.avg_pool1d(recent, 13, stride=1) * 1.6).clamp(0.0, 1.0)
        return (1.0 - 0.75 * tail) * breath_w * quiet_w * (1.0 - 0.90 * fricative)

    def _apply_breath_tamer(self, infer_wav, speech=0.0):
        """持续清音中柔化低电平换气，减少对高频擦音字头的误压。"""
        try:
            rl = int(self.return_length)
            sh = int(self.skip_head)
            p_len = int(self.input_wav_res.shape[0] // 160)
            if rl <= 0 or p_len <= 0:
                return infer_wav
            cp = self.rvc.cache_pitchf[-p_len:]
            if speech > 0.0:
                eff_w = run_cuda_graph(
                    self, "speech-breath-%s-%s" % (sh, rl),
                    lambda mic, f0: self._breath_weight(mic, f0, sh, rl),
                    self.input_wav_res, cp,
                )
            else:
                eff_w = self._breath_weight(self.input_wav_res, cp, sh, rl)
            # 普通对话最多将持续换气的衰减从约 9.5 dB 收窄到 5 dB。
            duck_gain = 0.335 + 0.225 * speech
            gain_fr = 1.0 - eff_w * (1.0 - duck_gain)
            # 每个增益值对应 10 ms 帧中心，重叠区内相邻块使用相同的时间刻度。
            gain_smp = F.interpolate(gain_fr, size=infer_wav.shape[0], mode="linear", align_corners=False)[0, 0]
            return infer_wav * gain_smp
        except Exception:
            return infer_wav

    def _apply_limiter(self, x):
        """平滑软拐点限幅：-2 dBFS 以下无损直通，上限 -0.5 dBFS，消除整块阶梯咔哒。"""
        if x.size == 0:
            return x
        thr = 0.7943   # -2.0 dBFS
        ceil = 0.9441  # -0.5 dBFS
        ax = np.abs(x)
        if float(np.max(ax)) <= thr:
            return x
        head = ceil - thr
        over = ax > thr
        y = x.astype(np.float32, copy=True)
        y[over] = np.sign(x[over]) * (thr + head * np.tanh((ax[over] - thr) / head))
        return y

    def set_auto_gain(self, enabled):
        """智能稳声开关：控制输入电平。AstraF0 沿用自身的置信度门限。"""
        self.auto_gain = bool(enabled)
        self.f0_smooth = bool(enabled)
        rvc = getattr(self, "rvc", None)
        if rvc is not None:
            if hasattr(rvc, "f0_conf_gate"):
                rvc.f0_conf_gate = self.f0_smooth
            if hasattr(rvc, "f0_smooth"):
                rvc.f0_smooth = self.f0_smooth
        if not self.auto_gain:
            self._agc_gain = 1.0
            self._speech_rms = None

    def _apply_input_agc(self, indata, speech=0.0):
        """轻度输入稳声：仅在有效人声段缓慢校准至 -18 dBFS，不抬静音底噪、防削波。"""
        if speech <= 0.0:
            self._speech_rms = None
        if not getattr(self, "auto_gain", True) or indata.size == 0:
            return indata
        rms = float(np.sqrt(np.mean(indata * indata) + 1e-12))
        prev_g = float(getattr(self, "_agc_gain", 1.0))
        if rms > 0.0080:  # 约 -42 dBFS 以上才视为有效人声，避免抬升气口与细微呼吸
            target_rms = 0.125  # -18 dBFS：HuBERT 与 RMVPE 最稳区间，保持近场贴耳电平
            level = rms
            if speech > 0.0:
                # 按有效说话时长累积均方能量，不追着每个音节改变增益。
                # 突然提高音量时仍按当前块限制放大倍数。
                mean = getattr(self, "_speech_rms", None) or 0.07
                alpha = -math.expm1(-indata.size / (3.0 * self.cfg.samplerate))
                self._speech_rms = math.sqrt((1.0 - alpha) * mean**2 + alpha * rms**2)
                level += speech * (max(self._speech_rms, 0.68 * rms) - rms)
            want_g = max(0.55, min(2.9, target_rms / level))
            alpha = 0.30 if want_g < prev_g else 0.15
            new_g = prev_g + (want_g - prev_g) * alpha
        else:
            new_g = prev_g
        self._agc_gain = new_g
        if speech <= 0.0 and abs(new_g - 1.0) < 0.01 and abs(prev_g - 1.0) < 0.01:
            return indata
        ramp = np.linspace(prev_g, new_g, indata.shape[0], dtype=np.float32)
        y = indata * ramp
        # 轻度软顶保护（-2.5 dBFS 起压），避免大喊削波
        peak = float(np.max(np.abs(y)))
        if peak > 0.75:
            thr, head = 0.75, 0.20
            ay = np.abs(y)
            over = ay > thr
            y[over] = np.sign(y[over]) * (thr + head * np.tanh((ay[over] - thr) / head))
        return y

    @staticmethod
    def _clean_f0_pitchf(f0):
        """抑制 1–2 帧孤立八度劈叉 / 电音毛刺，复用 FastRVC._clean_f0_spikes 实现。"""
        return FastRVC._clean_f0_spikes(f0)

    def _design_high_shelf(self, sr, gain_db, f0=4500.0, q=0.707):
        sr_f = max(4000.0, float(sr))
        f0 = max(200.0, min(float(f0), sr_f * 0.45))
        amp = 10.0 ** (-abs(gain_db) / 40.0)
        w0 = 2.0 * math.pi * f0 / sr_f
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * q)
        beta = 2.0 * math.sqrt(amp) * alpha
        a0 = (amp + 1) - (amp - 1) * cos_w0 + beta
        b0 = amp * ((amp + 1) + (amp - 1) * cos_w0 + beta)
        b1 = -2 * amp * ((amp - 1) + (amp + 1) * cos_w0)
        b2 = amp * ((amp + 1) + (amp - 1) * cos_w0 - beta)
        a1 = 2 * ((amp - 1) - (amp + 1) * cos_w0)
        a2 = (amp + 1) - (amp - 1) * cos_w0 - beta
        b = [b0 / a0, b1 / a0, b2 / a0]
        a = [1.0, a1 / a0, a2 / a0]
        return b, a

    def _apply_eq(self, outdata):
        with self._eq_lock:
            return self._apply_eq_locked(outdata)

    def _apply_eq_locked(self, outdata):
        db = float(getattr(self, "eq_high_db", 0.0) or 0.0)
        if db <= 0.01:
            return outdata
        sr = int(getattr(self.cfg, "samplerate", 0) or 0)
        if sr <= 0:
            return outdata
        channels = outdata.shape[1] if outdata.ndim > 1 else 1
        if (
            self._eq_coeffs is None
            or self._eq_sr != sr
            or self._eq_zi is None
            or len(self._eq_zi) != channels
        ):
            self._eq_coeffs = self._design_high_shelf(sr, db)
            self._eq_sr = sr
            self._eq_zi = [np.zeros(2) for _ in range(channels)]
        b, a = self._eq_coeffs
        if outdata.ndim == 1:
            outdata, z = lfilter(b, a, outdata, zi=self._eq_zi[0])
            self._eq_zi[0] = z
            return outdata.astype(np.float32, copy=False)
        for ch in range(outdata.shape[1]):
            outdata[:, ch], z = lfilter(b, a, outdata[:, ch], zi=self._eq_zi[ch])
            self._eq_zi[ch] = z
        return outdata


    def load(self):
        try:
            data = json.loads(read_text(self.config_path))
            data["sr_model"] = data["sr_type"] == "sr_model"
            data["sr_device"] = data["sr_type"] == "sr_device"
            data["engine_mode"], data["f0method"] = preferences(data)
            data["pm"] = data["f0method"] == "pm"
            data["rmvpe"] = data["f0method"] == "rmvpe"
            data["fcpe"] = data["f0method"] == "fcpe"
            if _is_asio(data.get("sg_hostapi")):
                # 保留设备原名，启动时严格校验。拔出声卡后不能切换到默认麦克风。
                return data
            if data["sg_hostapi"] in self.hostapis:
                self.update_devices(hostapi_name=data["sg_hostapi"])
                if (
                    data["sg_input_device"] not in self.input_devices
                    or data["sg_output_device"] not in self.output_devices
                ):
                    self.update_devices()
                    data["sg_hostapi"] = self.hostapis[0]
                    data["sg_input_device"] = self.input_devices[
                        self.input_devices_indices.index(sd.default.device[0])
                    ]
                    data["sg_output_device"] = self.output_devices[
                        self.output_devices_indices.index(sd.default.device[1])
                    ]
            else:
                data["sg_hostapi"] = self.hostapis[0]
                data["sg_input_device"] = self.input_devices[
                    self.input_devices_indices.index(sd.default.device[0])
                ]
                data["sg_output_device"] = self.output_devices[
                    self.output_devices_indices.index(sd.default.device[1])
                ]
        except:
            with open(self.config_path, "w", encoding="utf8") as j:
                data = {
                    "pth_path": "",
                    "index_path": "",
                    "sg_hostapi": self.hostapis[0],
                    "sg_wasapi_exclusive": False,
                    "sg_input_device": self.input_devices[
                        self.input_devices_indices.index(sd.default.device[0])
                    ],
                    "sg_output_device": self.output_devices[
                        self.output_devices_indices.index(sd.default.device[1])
                    ],
                    "sr_type": "sr_model",
                    "threhold": -60,
                    "pitch": 0,
                    "formant": 0.0,
                    "show_scope": True,
                    "deess": 0.0,
                    "index_rate": 0,
                    "rms_mix_rate": 0,
                    "block_time": 0.25,
                    "crossfade_length": 0.05,
                    "extra_time": 2.5,
                    "f0method": "rmvpe",
                }
                data["sr_model"] = data["sr_type"] == "sr_model"
                data["sr_device"] = data["sr_type"] == "sr_device"
                data["pm"] = data["f0method"] == "pm"
                data["rmvpe"] = data["f0method"] == "rmvpe"
                data["fcpe"] = data["f0method"] == "fcpe"
                json.dump(data, j, ensure_ascii=False, indent=2)
        return data


    def set_values(self, values):
        if len(values["pth_path"].strip()) == 0:
            self._log("请选择pth文件")
            return False
        current = getattr(self.cfg, "engine_mode", STUDIO)
        if getattr(self, "_running", False) and preferences(values)[0] != current:
            raise RuntimeError("请先停止变声再切换引擎。")
        self.cfg.sg_hostapi = values["sg_hostapi"]
        self.cfg.sg_wasapi_exclusive = values["sg_wasapi_exclusive"]
        self.cfg.linked_speech = values.get("linked_speech") is True
        if _is_asio(self.cfg.sg_hostapi):
            self.cfg.asio_input_channel = values.get("asio_input_channel", 0)
            self.cfg.asio_output_channel = values.get("asio_output_channel", 0)
            self.cfg.asio_output_stereo = values.get("asio_output_stereo", True)
        self.device_recovery = ""
        if not self.cfg.sg_hostapi:
            raise AudioDeviceError("未选择音频接口，请先选择 Windows WASAPI 或其他可用接口。")
        self.update_devices(hostapi_name=self.cfg.sg_hostapi)
        self.set_devices(values["sg_input_device"], values["sg_output_device"])
        self.cfg.pth_path = values["pth_path"]
        self.cfg.index_path = values["index_path"]
        self.cfg.sr_type = ["sr_model", "sr_device"][
            [
                values["sr_model"],
                values["sr_device"],
            ].index(True)
        ]
        self.cfg.threhold = values["threhold"]
        self.cfg.pitch = values["pitch"]
        self.cfg.formant = values["formant"]
        self.cfg.block_time = values["block_time"]
        self.cfg.crossfade_time = values["crossfade_length"]
        self.cfg.extra_time = values["extra_time"]
        self.cfg.lookahead_time = float(values.get("lookahead_time", 0.04))
        try:
            ms = int(values.get("output_cushion_ms", 0))
        except (TypeError, ValueError, OverflowError):
            ms = 0
        self.cfg.output_cushion_ms = max(20, min(200, ms)) if ms > 0 else 0
        self.cfg.game_mode = values.get("game_mode") is True
        self.cfg.protect = float(values.get("protect", 0.33))
        self.cfg.I_noise_reduce = values["I_noise_reduce"]
        self.cfg.O_noise_reduce = values["O_noise_reduce"]
        self.cfg.rms_mix_rate = values["rms_mix_rate"]
        self.cfg.index_rate = values["index_rate"]
        self.cfg.engine_mode, default_pitch = preferences(values)
        chosen = next((k for k in ("pm", "rmvpe", "fcpe") if values.get(k)), default_pitch)
        self.cfg.f0method = selected_pitch(self.cfg.engine_mode, chosen)
        if "infer_device" in values:
            self.apply_infer_device(values.get("infer_device", "auto"))
        return True


    def _apply_slider(self, key, v):
        if key == "threhold":
            if self.cfg.threhold != v:
                self._gate_floor = None
            self.cfg.threhold = v
        elif key == "pitch":
            self.cfg.pitch = v
            if getattr(self, "rvc", None) is not None:
                self.rvc.change_key(v)
        elif key == "formant":
            self.cfg.formant = v
            rvc = getattr(self, "rvc", None)
            if rvc is not None:
                if hasattr(rvc, "change_formant"):
                    rvc.change_formant(v)
                else:
                    rvc.formant_shift = float(v)
                    rvc.formant = float(v)
        elif key == "index_rate":
            rate = float(v)
            with self._index_lock:
                self.cfg.index_rate = rate
                rvc = self.rvc
                if rvc is None:
                    return
                if rate <= 0 or getattr(rvc, "_index_bundle", None) is not None:
                    rvc.index_rate = rate
                    return
                idx_p = getattr(rvc, "index_path", "") or ""
                rvc.index_rate = 0.0
            # 无界面调用方仍可按需加载。UI 拖动会在后台合并同一路径的请求。
            if idx_p:
                self.hot_switch_index(idx_p, rate, latest_rate=lambda: (
                    self.cfg.index_rate if self.rvc is rvc and rvc.index_path == idx_p else None
                ))
        elif key == "rms_mix_rate":
            self.cfg.rms_mix_rate = v
        elif key == "protect":
            self.cfg.protect = max(0.0, min(0.5, float(v)))
            rvc = getattr(self, "rvc", None)
            if rvc is not None and hasattr(rvc, "change_protect"):
                rvc.change_protect(self.cfg.protect)
        elif key == "deess":
            self.deesser_amount = v
            if getattr(self, "deesser", None) is not None:
                self.deesser.set_amount(v)
            if getattr(self, "fx_rack", None) is not None:
                on = float(v) > 0.001
                self.fx_rack.update_module(
                    "deesser", auto_mount=on, amount=float(v) * 100.0, enabled=on,
                )
        elif key == "naturalness":
            self.set_naturalness(v)

    @staticmethod
    def _make_kaiser_resampler(orig_freq, new_freq, device):
        """广播级 Kaiser-Sinc 重采样器（width=16, rolloff=0.975），零混叠并保留近场高频空气感。"""
        return tat.Resample(
            orig_freq=int(orig_freq),
            new_freq=int(new_freq),
            resampling_method="sinc_interp_kaiser",
            lowpass_filter_width=16,
            rolloff=0.975,
            beta=14.769656459379492,
            dtype=torch.float32,
        ).to(device)

    def _wrap_rvc_f0(self, rvc_obj):
        """同步智能稳声配置；FastRVC 已在 CPU numpy 侧原地清洗八度劈叉（零 GPU↔CPU 往返）。"""
        try:
            smooth = bool(getattr(self, "f0_smooth", True))
            if hasattr(rvc_obj, "f0_conf_gate"):
                rvc_obj.f0_conf_gate = smooth
            if hasattr(rvc_obj, "f0_smooth"):
                rvc_obj.f0_smooth = smooth
            if isinstance(rvc_obj, FastRVC):
                return
            _orig_get_f0 = rvc_obj.get_f0

            def _wrapped_get_f0(*args, **kwargs):
                pitch, pitchf = _orig_get_f0(*args, **kwargs)
                if getattr(self, "f0_smooth", True):
                    try:
                        f0_np = pitchf.detach().cpu().numpy()
                        if f0_np.size >= 5:
                            cleaned = self._clean_f0_pitchf(f0_np)
                            if not np.array_equal(cleaned, f0_np):
                                pitch, pitchf = rvc_obj.get_f0_post(cleaned)
                    except Exception:
                        pass
                return pitch, pitchf

            rvc_obj.get_f0 = _wrapped_get_f0
        except Exception:
            pass

    def set_f0_method(self, method):
        """运行中无缝热切 F0 算法（pm / rmvpe / fcpe），首次使用在回调外预加载权重。"""
        if getattr(self.cfg, "engine_mode", STUDIO) != STUDIO:
            return
        if method not in ("pm", "rmvpe", "fcpe"):
            return
        with self._hot_lock:
            rvc = getattr(self, "rvc", None)
            if rvc is not None and getattr(rvc, "if_f0", 1):
                if method in getattr(rvc, "base_pitch_fallback", ()):
                    self._log("当前 1227 底包缺少 %s，保留正在使用的音高算法。", method.upper())
                    return
                if method == "rmvpe" and getattr(rvc, "model_rmvpe", None) is None:
                    m = _prepare_rmvpe(rvc, self.cfg, self._log)
                    with self._cb_lock:
                        if self.rvc is not rvc:
                            return
                        _apply_rmvpe(rvc, m)
                        self.cfg.f0method = method
                    if m is not None:
                        self._log("音高算法已切换为 RMVPE")
                    return
                elif method == "fcpe" and not hasattr(rvc, "model_fcpe"):
                    m = create_fcpe_model(rvc.device)
                    with self._cb_lock:
                        if self.rvc is rvc:
                            rvc.model_fcpe = m
            with self._cb_lock:
                self.cfg.f0method = method
        self._log("音高算法已切换为 %s", method.upper())

    def hot_switch_index(self, index_path, index_rate, *, latest_rate=None):
        """加载期间允许滑块更新占比。None 表示请求已被新的选择取消。"""
        index_path = (index_path or "").strip()
        with self._hot_lock:
            rvc = self.rvc
            rate = latest_rate() if latest_rate else float(index_rate)
            if rate is None:
                return True
            bundle = getattr(rvc, "_index_bundle", None)
            if bundle is not None and bundle.path != index_path:
                bundle = None
            can_load = bool(rvc is not None and index_path and os.path.isfile(index_path))
            while True:
                if can_load and rate > 0 and bundle is None:
                    device = "cpu" if getattr(rvc, "native_1227", False) else rvc.device
                    bundle = load_index_bundle(index_path, device)
                    can_load = False  # 空索引也只尝试一次
                with self._cb_lock, self._index_lock:
                    rate = latest_rate() if latest_rate else rate
                    if rate is None or self.rvc is not rvc:
                        return True
                    if can_load and rate > 0 and bundle is None:
                        # 原来为零，等待提交期间转正。先释放两把锁再加载。
                        continue
                    self.cfg.index_path = index_path
                    if rvc is None:
                        self.cfg.index_rate = rate
                        return True
                    applied_be = "none"
                    expected_dim = 0
                    if hasattr(rvc, "apply_index_bundle"):
                        rvc.apply_index_bundle(bundle, index_path, rate)
                        self.cfg.index_rate = float(getattr(rvc, "index_rate", 0.0))
                        applied_be = getattr(rvc, "index_backend", "none")
                        expected_dim = 256 if getattr(rvc, "version", "v2") == "v1" else 768
                    else:
                        self.cfg.index_rate = 0.0
                        rvc.index_path = index_path
                        rvc.index_rate = 0.0
                    break
        if bundle is not None and rate > 0 and applied_be == "none" and expected_dim and bundle.dim != expected_dim:
            self._log(
                "索引维度不匹配（模型需 %d 维，索引为 %d 维），已自动跳过：%s",
                expected_dim, bundle.dim, os.path.basename(index_path),
            )
            return False
        if index_path and rate > 0 and applied_be == "none":
            self._log("索引未启用，请检查文件是否存在且包含有效数据：%s", os.path.basename(index_path))
            return False
        tag = "关闭"
        if applied_be != "none" and rate > 0:
            be = "GPU FP16" if applied_be == "gpu_fp16" else "CPU FAISS"
            tag = "%s（%s）" % (os.path.basename(index_path), be)
        self._log("索引已更新：%s", tag)
        return True

    @staticmethod
    def _clear_aux_cuda_graphs(rvc, keep_rvc=None):
        """清理 RVC 附属组件（HuBERT / AstraF0 / RMVPE / FCPE）的 CUDA Graph 私有显存池，防止显存泄漏与抓图额度耗尽。"""
        if rvc is None:
            return
        keep_ids = set()
        if keep_rvc is not None:
            for obj in (
                getattr(keep_rvc, "model", None),
                getattr(keep_rvc, "speech_profile", None),
                getattr(keep_rvc, "realtime_profile", None),
                getattr(keep_rvc, "astra_pitch", None),
                getattr(getattr(keep_rvc, "pitch_extractor", None), "model", None),
                getattr(keep_rvc, "model_rmvpe", None),
                getattr(getattr(keep_rvc, "model_rmvpe", None), "model", None),
                getattr(getattr(keep_rvc, "model_rmvpe", None), "mel_extractor", None),
                getattr(keep_rvc, "model_fcpe", None),
                getattr(getattr(keep_rvc, "model_fcpe", None), "infer_model", None),
                getattr(getattr(getattr(keep_rvc, "model_fcpe", None), "infer_model", None), "model", None),
            ):
                if obj is not None:
                    keep_ids.add(id(obj))
        targets = (
            getattr(rvc, "model", None),
            getattr(rvc, "speech_profile", None),
            getattr(rvc, "realtime_profile", None),
            getattr(rvc, "astra_pitch", None),
            getattr(getattr(rvc, "pitch_extractor", None), "model", None),
            getattr(rvc, "model_rmvpe", None),
            getattr(getattr(rvc, "model_rmvpe", None), "model", None),
            getattr(getattr(rvc, "model_rmvpe", None), "mel_extractor", None),
            getattr(rvc, "model_fcpe", None),
            getattr(getattr(rvc, "model_fcpe", None), "infer_model", None),
            getattr(getattr(getattr(rvc, "model_fcpe", None), "infer_model", None), "model", None),
        )
        for obj in targets:
            if obj is not None and id(obj) not in keep_ids:
                clear_cuda_graph_cache(obj)

    @staticmethod
    def _release_old_rvc(old_rvc, new_rvc=None):
        """清理旧 RVC 闭包与 net_g 热补丁自引用环，同步释放旧 CUDA Graph 私有显存池。"""
        if old_rvc is None or old_rvc is new_rvc:
            return
        getattr(old_rvc, "__dict__", {}).pop("get_f0", None)
        VoiceEngine._clear_aux_cuda_graphs(old_rvc, keep_rvc=new_rvc)
        old_net_g = getattr(old_rvc, "net_g", None)
        new_net_g = getattr(new_rvc, "net_g", None) if new_rvc is not None else None
        if old_net_g is not None and old_net_g is not new_net_g:
            clear_cuda_graph_cache(old_net_g)
            sin_gen = getattr(
                getattr(getattr(old_net_g, "dec", None), "m_source", None),
                "l_sin_gen",
                None,
            )
            if sin_gen is not None:
                getattr(sin_gen, "__dict__", {}).pop("forward", None)
            getattr(old_net_g, "__dict__", {}).pop("infer", None)
            old_rvc.net_g = None

    def _prepare_hot_model(self, model, resampler):
        """热切线程只提交任务，抓图仍由原推理线程串行完成。"""
        if (not cuda_graph_enabled(self.rvc_config.device) or self.function != "vc"
                or self._worker_thread is None or self._worker_thread is threading.current_thread()
                or self.rvc.net_g is model.net_g):
            return
        job = _ModelWarmup(model, resampler)
        with self._cb_lock:
            if not self._running:
                return
            self._model_warmup = job
        try:
            # 驱动暂停或输出余量过低时不无限等待。尚未完成的预热由后续真实块分摊。
            block_sec = self.block_frame / max(1, self.cfg.samplerate)
            job.finished.wait(min(1.0, (job.remaining + 1) * block_sec + 0.10))
        finally:
            with self._cb_lock:
                self._model_warmup = None
        if job.error is not None:
            raise RuntimeError("新模型预热失败，保留当前模型") from job.error

    @torch.no_grad()
    def _advance_model_warmup(self, out_ring):
        # 先把旧模型的声音写入输出环，余量不足时优先保证当前语音。
        if out_ring.available < 6 * self._io_frame:
            return
        with self._cb_lock:
            job = self._model_warmup
            if job is None or not self._running:
                return
            try:
                speech = min(1.0, 2.5 * self.naturalness) if self._singing_tone is None else 0.0
                if job.pending_content:
                    job.model.realtime_content(self.input_wav_res, speech)
                    job.pending_content = False
                    job.remaining -= 1
                    return
                y = job.model.infer(
                    self.input_wav_res, self.block_frame_16k, self.skip_head,
                    self.return_length, _realtime_pitch(job.model, self.cfg.f0method),
                    lookahead_16k=self.lookahead_frame_16k, speech=speech,
                )
                if job.resampler is not None:
                    run_cuda_graph(job.resampler, "realtime-output-resample", job.resampler, y)
                job.remaining -= 1
                if job.remaining:
                    return
            except Exception as exc:
                job.error = exc
            self._model_warmup = None
            job.finished.set()

    def hot_switch_model(self, pth_path, index_path="", pitch=None, formant=None, index_rate=None,
                         clarity=False):
        """运行中热切声音模型（复用已加载的 HuBERT / F0 模型，支持中文路径，无需重启声卡流）。"""
        pth_path = (pth_path or "").strip()
        index_path = (index_path or "").strip()
        if not pth_path or not os.path.isfile(pth_path):
            return False
        with self._hot_lock:
            cur_rvc = getattr(self, "rvc", None)
            if cur_rvc is None or not self._running:
                return False
            use_pitch = self.cfg.pitch if pitch is None else pitch
            use_formant = self.cfg.formant if formant is None else formant
            use_rate = self.cfg.index_rate if index_rate is None else float(index_rate)
            if not index_path or not os.path.isfile(index_path):
                use_rate = 0.0
            self._activate_cuda_device(self.rvc_config.device)
            if getattr(cur_rvc, "native_1227", False):
                from tools.engine1227.bridge import switch_model
                return switch_model(self, pth_path, index_path, use_pitch, use_formant, use_rate)
            new_rvc = FastRVC(
                use_pitch, use_formant, pth_path, index_path, use_rate,
                self.rvc_config, cur_rvc,
            )
            self._setup_realtime_speech(new_rvc)
            if hasattr(new_rvc, "change_protect"):
                new_rvc.change_protect(getattr(self.cfg, "protect", 0.33))
            if hasattr(new_rvc, "change_naturalness"):
                new_rvc.change_naturalness(getattr(self, "naturalness", 0.0))
            self._wrap_rvc_f0(new_rvc)
            sr = int(getattr(self.cfg, "samplerate", 0) or new_rvc.tgt_sr)
            new_resampler2 = (
                self._make_kaiser_resampler(new_rvc.tgt_sr, sr, self.rvc_config.device)
                if new_rvc.tgt_sr != sr
                else None
            )
            try:
                self._prepare_hot_model(new_rvc, new_resampler2)
            except Exception:
                self._release_old_rvc(new_rvc, cur_rvc)
                clear_cuda_graph_cache(new_resampler2)
                raise
            old_rvc = None
            old_resampler2 = None
            aborted = False
            with self._cb_lock:
                if not self._running or self.rvc is not cur_rvc:
                    aborted = True
                else:
                    old_rvc = self.rvc
                    old_resampler2 = self.resampler2
                    self.cfg.pth_path = pth_path
                    self.cfg.index_path = index_path
                    self.cfg.pitch = use_pitch
                    self.cfg.formant = use_formant
                    self.cfg.index_rate = use_rate
                    self.rvc = new_rvc
                    self._astra_level = None
                    self.clarity_enabled = bool(clarity)
                    self._clarity = None
                    if self._singing_tone is not None:
                        self._singing_tone.reset()
                    self.resampler2 = new_resampler2
                    if self.sola_buffer is not None:
                        self.sola_buffer.zero_()
                    if self._raw_path is not None:
                        self._raw_path.overlap.fill(0.0)
                    self._sola_prev_offset = int(self.sola_search_frame or 0) // 2
                    self._sola_has_energy = False
                    self._agc_gain = 1.0
                    self._speech_rms = None
                    self._gate_floor = None
                    if getattr(self, "fx_rack", None) is not None:
                        self.fx_rack.reset()
            # 在 _cb_lock 之外释放旧模型与同步销毁旧图，避免阻塞音频推理线程
            if aborted:
                self._release_old_rvc(new_rvc, self.rvc)
                if new_resampler2 is not None:
                    clear_cuda_graph_cache(new_resampler2)
                return False
            self._release_old_rvc(old_rvc, new_rvc)
            if old_resampler2 is not None and old_resampler2 is not new_resampler2:
                clear_cuda_graph_cache(old_resampler2)
            # 已销毁图的私有显存池仍可能被分配器保留。仅在热切线程按需回收。
            dev = self.rvc_config.device
            if cuda_graph_enabled(dev):
                unused = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
                if unused > 512 * 2**20:
                    empty_cuda_cache_safely(dev)
        idx_be = getattr(new_rvc, "index_backend", "none")
        idx_note = " · 索引 %s" % ("GPU FP16" if idx_be == "gpu_fp16" else "CPU") if idx_be != "none" else ""
        self._log("已热切换模型：%s（%d Hz%s）", os.path.basename(pth_path), int(new_rvc.tgt_sr), idx_note)
        return True


    def _release_resamplers(self):
        if getattr(self, "resampler", None) is not None:
            clear_cuda_graph_cache(self.resampler)
            self.resampler = None
        if getattr(self, "resampler2", None) is not None:
            clear_cuda_graph_cache(self.resampler2)
            self.resampler2 = None

    def _startup_lookahead(self):
        if getattr(self.cfg, "engine_mode", STUDIO) == NATIVE:
            return 0.0
        # 只改变开流时的形状。切模型不能在运行中改变音频队列长度。
        value = max(0., float(getattr(self.cfg, "lookahead_time", 0.04)))
        if self._short_dialogue():
            return min(value, .02)
        return value

    def _short_dialogue(self):
        # 仅给已有本地调音的短块实时对话收紧前瞻。长块、清唱、索引保留原路径。
        rvc = getattr(self, "rvc", None)
        profile = getattr(rvc, "realtime_profile", None)
        return (profile is not None and not getattr(self, "singing_c_enabled", False)
                and getattr(self.cfg, "block_time", .06) <= .08
                and rvc.active_speech_profile() is profile)

    def _setup_realtime_speech(self, rvc):
        if getattr(rvc, "if_f0", 0) and self.cfg.f0method == "astraf0":
            analyzer = rvc.prepare_astra(max(160, int(self.cfg.block_time * 16000)))
            self._log("实时音高 AstraF0 0.1.0 | %s", analyzer.backend)
        # A clean 1227 distribution need not ship any of the three legacy
        # dependencies. Keep Studio DSP and saved F0 preference, use base F0 only.
        if (getattr(rvc, "if_f0", 0) and getattr(rvc, "_get_f0_two_args", False)
                and getattr(rvc, "pitch_extractor", None) is not None):
            rvc.base_pitch_fallback = frozenset(STUDIO_PITCH).difference(available_studio_pitch(os.getcwd()))
        if getattr(rvc, "if_f0", 0) and self.cfg.f0method in getattr(rvc, "base_pitch_fallback", ()):
            self._log("Studio · 当前底包缺少 %s 依赖，本次使用 1227 自带的 AstraF0 提取音高。"
                      "Studio 处理与已保存的音高偏好保持不变。", self.cfg.f0method.upper())
        elif (getattr(rvc, "if_f0", 0) and self.cfg.f0method == "rmvpe"
              and getattr(rvc, "model_rmvpe", None) is None):
            _apply_rmvpe(rvc, _prepare_rmvpe(rvc, self.cfg, self._log))
        elif getattr(rvc, "if_f0", 0) and self.cfg.f0method == "fcpe" and not hasattr(rvc, "model_fcpe"):
            rvc.model_fcpe = create_fcpe_model(rvc.device)
        rvc.linked_speech = self.cfg.linked_speech
        profile = getattr(rvc, "speech_profile", None)
        # 离线校准会复用同一实例，保持原有的 speech_profile 不变。
        if not self.singing_c_enabled and hasattr(profile, "for_realtime"):
            rvc.realtime_profile = profile.for_realtime()

    def start_vc(self):
        if self.stream is not None:
            self.stop_stream()
        self._faulted = False
        self.cuda_faulted = False
        self.last_error = None
        self.reset_stats()
        self.in_rms_last = 0.0
        self.out_rms_last = 0.0
        self._activate_cuda_device(self.rvc_config.device)
        mode = getattr(self.cfg, "engine_mode", STUDIO)
        if mode not in NAMES:
            raise ValueError("引擎选项无效，请重新选择实时引擎。")
        self.cfg.f0method = selected_pitch(mode, self.cfg.f0method)
        if getattr(self, "_native_stream", None) is not None:
            from tools.engine1227.bridge import close_stream_state
            close_stream_state(self)
        old_rvc = getattr(self, "rvc", None)
        if old_rvc is not None and getattr(self, "_loaded_engine", STUDIO) != mode:
            # 不跨引擎传递已打补丁的声码器、音高缓存或 CUDA Graph。
            self._release_old_rvc(old_rvc)
            old_rvc = self.rvc = None
        old_dev = str(getattr(old_rvc, "device", "")) if old_rvc is not None else ""
        same_dev = bool(old_rvc is not None and old_dev == str(self.rvc_config.device))
        self._release_resamplers()
        if old_rvc is not None and not same_dev:
            self._release_old_rvc(old_rvc)
            self.rvc = None
            old_rvc = None
        elif old_rvc is not None:
            if getattr(old_rvc, "net_g", None) is not None:
                clear_cuda_graph_cache(old_rvc.net_g)
            self._clear_aux_cuda_graphs(old_rvc)
        try:
            from tools.studio_runtime.cuda_graph import empty_cuda_cache_safely

            empty_cuda_cache_safely(old_dev or self.rvc_config.device)
        except Exception:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        init_idx_rate = (
            self.cfg.index_rate
            if (self.cfg.index_path and os.path.isfile(self.cfg.index_path))
            else 0.0
        )
        self._log("实时引擎 %s · 所选音高 %s", NAMES[mode], self.cfg.f0method.upper())
        if mode == NATIVE:
            from tools.engine1227.bridge import NativeRVC
            new_rvc = NativeRVC(
                self.cfg.pitch, self.cfg.formant, self.cfg.pth_path, self.cfg.index_path,
                init_idx_rate, self.rvc_config, old_rvc if same_dev else None,
            )
            self._release_old_rvc(old_rvc, new_rvc)
            self.rvc = new_rvc
            self._log("RVC 1227 · AstraF0 · %s · TorchGate 降噪 · 保留手动增益，跳过 Studio 声音处理",
                      "FP16" if new_rvc.is_half else "FP32")
        else:
            new_rvc = FastRVC(
                self.cfg.pitch,
                self.cfg.formant,
                self.cfg.pth_path,
                self.cfg.index_path,
                init_idx_rate,
                self.rvc_config,
                old_rvc if same_dev else None,
            )
            self._setup_realtime_speech(new_rvc)
            self._release_old_rvc(old_rvc, new_rvc)
            self.rvc = new_rvc
            if hasattr(self.rvc, "change_protect"):
                self.rvc.change_protect(getattr(self.cfg, "protect", 0.33))
            if hasattr(self.rvc, "change_naturalness"):
                self.rvc.change_naturalness(getattr(self, "naturalness", 0.0))
            self._wrap_rvc_f0(self.rvc)
            idx_be = getattr(self.rvc, "index_backend", "none")
            if idx_be == "gpu_fp16":
                self._log("已启用 GPU FP16 矩阵索引检索（零 CPU 同步）")
            elif idx_be == "cpu_faiss":
                self._log("已启用 CPU FAISS 索引检索（索引较大自动回退）")
            if getattr(self.rvc, "vocoder_fp32", False):
                fp_tag = "全链路 FP32" if getattr(self.rvc, "full_fp32", False) else "混合精度 (FP16 + FP32 声码器)"
            else:
                fp_tag = "全链路 FP16（低占用）"
            self._log(
                "高音质引擎就绪：%s · 对称上下文 · 谐波锁相 · 清音保护 %.2f · 前瞻 %d ms",
                fp_tag,
                float(getattr(self.cfg, "protect", 0.33)),
                round(self._startup_lookahead() * 1000),
            )
        self._loaded_engine = mode
        if _is_asio(self.cfg.sg_hostapi):
            dev_sr = self.get_device_samplerate()
            want_sr = self.rvc.tgt_sr if self.cfg.sr_type == "sr_model" else dev_sr
            # check_* 成功也不代表驱动愿意按标称值开流。先取得未启动的流，
            # 再按实际采样率一次性创建重采样器、推理缓冲和 CUDA Graph。
            prepared = self._open_asio_for_rates(want_sr, dev_sr)
            stream, self.cfg.channels = prepared
            self.cfg.samplerate = int(round(stream.samplerate))
            try:
                self._prepare_processing()
                self.start_stream(prepared=prepared)
            except BaseException:
                try:
                    if not stream.closed:
                        stream.close()
                finally:
                    self._asio_stream_settings = None
                raise
            return
        self._start_standard_audio()

    def _start_standard_audio(self):
        """只在开流时协商，保留设备对、独占偏好和正常路径的回调周期。"""
        wasapi = "WASAPI" in self.cfg.sg_hostapi
        exclusive = wasapi and self.cfg.sg_wasapi_exclusive
        converter = None
        prepared_sr = None
        rescanned = False
        changes = []
        self.device_recovery = ""
        while True:
            try:
                self._wasapi_settings = sd.WasapiSettings(exclusive=True) if exclusive else converter
                default = self.get_device_samplerate()
                requested = int(self.rvc.tgt_sr) if self.cfg.sr_type == "sr_model" else default
                last_error = None
                # 只有原生全双工失败才启用系统转换。以输出端为准，避免把
                # 48 kHz 虚拟麦的整个推理/播放链路降到蓝牙麦的 16 kHz。
                if converter is not None:
                    rates = (default,) if default % 100 == 0 else (48000, 44100)
                else:
                    rates = (requested, default, self._input_rate, 48000, 44100)
                for sr, channels in self._device_formats(rates):
                    self.cfg.channels = channels
                    # 同采样率恢复沿用前一次构建的推理缓冲，不重复预热 GPU。
                    if prepared_sr != sr:
                        if prepared_sr is not None:
                            self._release_resamplers()
                        self.cfg.samplerate = sr
                        self._prepare_processing()
                        prepared_sr = sr
                    try:
                        self.start_stream()
                        break
                    except Exception as exc:
                        if not invalid_sample_rate(exc):
                            raise
                        last_error = exc
                else:
                    if last_error or self._probe_error:
                        raise last_error or self._probe_error
                    raise AudioDeviceError("输入和输出没有共同支持的音频格式，请检查两端的采样率和声道。")
            except Exception as exc:
                code = device_error_code(exc)
                if code in (-9996, -9985) and not rescanned:
                    rescanned = True
                    converter = None
                    self._log("设备不可用（%d），重新查找原输入和输出", code)
                    try:
                        self.update_devices(self.cfg.sg_hostapi)
                        self.set_devices(self.cfg.sg_input_device, self.cfg.sg_output_device)
                    except AudioDeviceError as missing:
                        raise missing from exc
                    changes.append("已重新匹配原设备")
                    continue
                if exclusive and code in (-9999, -9998, -9997, -9996, -9994, -9993, -9985, -9984):
                    exclusive = False
                    self._log("WASAPI 独占失败（%d），尝试同一设备的共享模式", code)
                    continue
                if wasapi and code == -9997 and converter is None:
                    try:
                        converter = sd.WasapiSettings(auto_convert=True)
                    except (AttributeError, TypeError):
                        raise AudioDeviceError(
                            "设备没有共同采样率，当前音频库不支持 WASAPI 自动转换。"
                            "可在「设备类型」改用 MME，重新选择原设备，或改用电脑麦克风。"
                        ) from exc
                    self._log("输入和输出没有共同采样率（-9997），尝试 WASAPI 共享模式自动转换")
                    continue
                raise
            if converter is not None:
                changes.append(
                    "WASAPI 共享模式已启用采样率转换（输入默认 %s Hz，音频流 %d Hz）"
                    % (self._input_rate or "未知", self.cfg.samplerate)
                )
            elif wasapi and self.cfg.sg_wasapi_exclusive and not exclusive:
                changes.append("本次改用 WASAPI 共享模式")
            if self.cfg.samplerate != requested:
                changes.append("采样率由 %d Hz 调整至 %d Hz" % (requested, self.cfg.samplerate))
            self.device_recovery = "，".join(changes)
            if changes:
                self._log("音频设备已自动恢复：%s", self.device_recovery)
            return

    def _device_formats(self, rates):
        # 分开检查输入和输出可能漏掉全双工限制，开流返回 -9997 时还要尝试下一档。
        self._probe_error = None
        for sr in dict.fromkeys(rates):
            # 推理历史和 SOLA 均以完整的 10 ms 帧对齐。设备的原生频率
            # 如 22050 Hz 无法整分时，优先协商其它频率，再走 WASAPI 自动转换。
            if sr and sr >= 8000 and sr % 100 == 0:
                channels = self._pick_channels_for_sr(sr, extra_settings=self._wasapi_settings)
                if channels is not None:
                    yield sr, channels

    def _history_seconds(self):
        """清唱只扩大已采集的左侧上下文。短块和资源有限的设备沿用原值。"""
        seconds = self.cfg.extra_time
        if self._singing_tone is None or seconds >= 4.0 or self.cfg.block_time < 0.08:
            return seconds
        device = self.rvc_config.device
        if str(device).startswith("cuda"):
            try:
                if torch.cuda.get_device_properties(device).total_memory >= 6 * 1024 ** 3:
                    return 4.0
            except (AssertionError, RuntimeError, ValueError):
                pass
        return seconds

    def _prepare_processing(self):
        # 开流前锁定本次形状和独立滤波状态，保留原有配置与机架参数。
        if self.cfg.samplerate % 100:
            raise AudioDeviceError("音频流采样率无法按 10 毫秒分帧，请选用 48000 或 44100 Hz。")
        clear_cuda_graph_cache(self)
        if getattr(self.rvc, "native_1227", False):
            from tools.engine1227.bridge import install_stream, prepare
            if getattr(self, "_native_stream", None) is not None:
                from tools.engine1227.bridge import close_stream_state
                close_stream_state(self)
            install_stream(self, prepare(self.rvc, self.cfg))
            return
        self._singing_tone = (
            SingingTone(self.cfg.samplerate)
            if self.singing_c_enabled and SingingTone is not None else None
        )
        self._reset_block_state()
        self.deesser = DeEsser(self.cfg.samplerate)
        self.deesser.set_amount(self.deesser_amount)
        if getattr(self, "fx_rack", None) is not None:
            self.fx_rack.set_samplerate(self.cfg.samplerate)
        self.zc = self.cfg.samplerate // 100
        self.block_frame = (
            int(
                np.round(
                    self.cfg.block_time
                    * self.cfg.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.block_frame_16k = 160 * self.block_frame // self.zc
        self._zero_block = np.zeros(self.block_frame, dtype=np.float32)
        self._sola_has_energy = False
        self.scope_in = np.zeros(self.block_frame, dtype=np.float32)
        self.scope_out = np.zeros(self.block_frame, dtype=np.float32)
        self.crossfade_frame = (
            int(
                np.round(
                    self.cfg.crossfade_time
                    * self.cfg.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
        self.sola_search_frame = 2 * self.zc  # 20 ms 宽窗 SOLA，完整覆盖至 50 Hz 低音基频周期
        history = self._history_seconds()
        if self._singing_tone is not None:
            self._log("清唱 C · 历史 %.2f 秒 · 响度融合 100%% · 无混响", history)
        self.extra_frame = (
            int(
                np.round(
                    history
                    * self.cfg.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.lookahead_frame = (
            int(
                np.round(
                    self._startup_lookahead()
                    * self.cfg.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.lookahead_frame_16k = 160 * self.lookahead_frame // self.zc
        self.input_wav = torch.zeros(
            self.extra_frame
            + self.sola_buffer_frame
            + self.sola_search_frame
            + self.block_frame
            + self.lookahead_frame,
            device=self.rvc_config.device,
            dtype=torch.float32,
        )
        self.input_wav_denoise = self.input_wav.clone()
        self.input_wav_res = torch.zeros(
            160 * self.input_wav.shape[0] // self.zc,
            device=self.rvc_config.device,
            dtype=torch.float32,
        )
        self.sola_buffer = torch.zeros(
            self.sola_buffer_frame, device=self.rvc_config.device, dtype=torch.float32
        )
        self.sola_den_kernel = torch.ones(
            1,
            1,
            self.sola_buffer_frame,
            device=self.rvc_config.device,
            dtype=torch.float32,
        )
        self._sola_idx = torch.arange(
            self.sola_search_frame + 1,
            device=self.rvc_config.device,
            dtype=torch.float32,
        )
        self._sola_prev_offset = self.sola_search_frame // 2
        self.nr_buffer = self.sola_buffer.clone()
        self.output_buffer = self.input_wav.clone()
        self.skip_head = self.extra_frame // self.zc
        self.return_length = (
            self.block_frame + self.sola_buffer_frame + self.sola_search_frame
        ) // self.zc
        self.fade_in_window = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(
                    0.0,
                    1.0,
                    steps=self.sola_buffer_frame,
                    device=self.rvc_config.device,
                    dtype=torch.float32,
                )
            )
            ** 2
        )
        self.fade_out_window = 1 - self.fade_in_window
        self.resampler = self._make_kaiser_resampler(
            self.cfg.samplerate, 16000, self.rvc_config.device
        )
        if self.rvc.tgt_sr != self.cfg.samplerate:
            self.resampler2 = self._make_kaiser_resampler(
                self.rvc.tgt_sr, self.cfg.samplerate, self.rvc_config.device
            )
        else:
            self.resampler2 = None
        # Bundled torch.istft is not CUDA Graph-capturable, so TorchGate
        # stays eager while resampling and RVC inference still use graphs.
        self.tg = TorchGate(
            sr=self.cfg.samplerate, n_fft=4 * self.zc, prop_decrease=0.9
        ).to(self.rvc_config.device)
        if getattr(self, "fx_rack", None) is not None:
            self.fx_rack.reset()
        if self.ai_denoiser is None:
            self.ai_denoiser = create_gtcrn_denoiser(threads=1)
        if self.ai_denoiser is not None:
            self.ai_denoiser.reset()
            if self.cfg.I_noise_reduce:
                self._log("输入降噪已启用 GTCRN 轻量 AI 降噪（16 kHz 因果流式）")
        elif self.cfg.I_noise_reduce:
            self._log("GTCRN 权重不可用，输入降噪回退为 TorchGate")
        self.prewarm_cuda_graph()

    def _reset_block_state(self):
        self._output_preview = None
        self._clarity = None
        if hasattr(getattr(self, "rvc", None), "reset_speech_history"):
            self.rvc.reset_speech_history()
        if getattr(self, "_singing_tone", None) is not None:
            self._singing_tone.reset()
        self._hp_state = self._in_hp_state = self._deboom_state = None
        self._gate_gain = self._agc_gain = self._out_gate_gain = 1.0
        self._gate_hold = self._out_gate_hold = self._silent_samples = 0
        self._gate_floor = self._speech_rms = None
        self._last_fn = self.function
        self._raw_path = None
        self._cpu_nr_tail = None
        self._astra_level = None
        self._input_wav_dirty = self._silence_window_zeroed = False

    @staticmethod
    def _startup_cushion(block, hop, sr, durations, cold=0.0):
        # 整个输入块到齐后，到首个非静音输出回调的预算为
        # (floor(cushion / hop) + 1) * hop。留一个回调周期吸收调度抖动。
        minimum = max(3 * hop, int(0.035 * sr))
        peak = max(durations, default=0.0)
        # 若热身后的耗时仍相差至少一个回调周期，且已超出轻载区，
        # 用首块提供额外余量。稳定负载仍忽略冷启动耗时，上限保持不变。
        if peak * sr > 3 * hop and (peak - min(durations)) * sr >= hop:
            peak = max(peak, cold)
        ticks = math.ceil(peak * sr / hop)
        return min(block, max(minimum, min(7, ticks) * hop))

    def _singing_reserve(self):
        # 长历史清唱的连续预热比声卡定时推理快，且长音中不能插入静音来补余量。
        # 只为这条 CUDA 路径保留至少 50 ms，避免长停顿后回收至普通模式的 35 ms。
        if (getattr(self, "_singing_tone", None) is not None
                and self.block_frame >= 8 * self._io_frame and self.skip_head >= 400
                and str(self.rvc_config.device).startswith("cuda")):
            return 5 * self._io_frame
        return 0

    def _prime_worker(self):
        """在实际工作线程完成首次 CUDA 调度、SOLA、包络和 CPU 后处理。"""
        cold = 0.0
        durations = []
        if (self.rvc is not None and self.function == "vc"
                and str(self.rvc_config.device).startswith("cuda")):
            try:
                for i in range(4):
                    # 第一个真实音频块会跳过 SOLA，强制在预热时走完整路径。
                    self._sola_has_energy = True
                    started = time.perf_counter()
                    self._process_block(self._zero_block)
                    if i:
                        durations.append(time.perf_counter() - started)
                    else:
                        cold = time.perf_counter() - started
            finally:
                self._clear_warmup_buffers()
                self._reset_block_state()
                if self.ai_denoiser is not None:
                    self.ai_denoiser.reset()
                if self.fx_rack is not None:
                    self.fx_rack.reset()
                self.reset_stats()
                self.stat_infer = 0
        if self.cfg.output_cushion_ms:
            # 输出环可排队多个推理块，短块也能留足 100–200 ms。ASIO 余量另算。
            cushion = max(min(self.block_frame, 3 * self._io_frame),
                          round(self.cfg.output_cushion_ms * self.cfg.samplerate / 1000))
        elif self.cfg.game_mode:
            cushion = round(0.120 * self.cfg.samplerate)
        else:
            cushion = self._startup_cushion(self.block_frame, self._io_frame, self.cfg.samplerate, durations, cold)
            if self._short_dialogue():
                # 60 ms 短块在长帧抖动下需要跨块余量。慢预热先留至多 100 ms，
                # 后续仅趁停顿回收。保留手动缓冲和游戏模式原有的优先级。
                hop = self._io_frame
                peak = max(durations, default=0.) * self.cfg.samplerate
                ticks = min(10, math.ceil(peak / hop) + 4) if peak > 3 * hop else 6
                cushion = max(cushion, ticks * hop)
        return max(cushion, self._singing_reserve())

    def prewarm_cuda_graph(self):
        if getattr(self, "_native_stream", None) is not None:
            return  # 在原生 1227 实时处理器构建时已完成自身预热
        if not cuda_graph_enabled(self.rvc_config.device):
            return
        try:
            self._log("正在预热CUDA Graph")
            samples = self.input_wav_res.shape[0]
            phase = torch.arange(
                samples, device=self.rvc_config.device, dtype=torch.float32
            )
            probe = 0.05 * torch.sin(2 * np.pi * 220.0 * phase / 16000.0)
            self.input_wav_res.copy_(probe)

            if self.cfg.I_noise_reduce and not self._use_ai_input_nr():
                short = self.input_wav[
                    -self.sola_buffer_frame - self.block_frame :
                ].unsqueeze(0)
                self.tg(short, self.input_wav.unsqueeze(0))

            resample_input = self.input_wav[-self.block_frame - 2 * self.zc :]
            run_cuda_graph(
                self.resampler,
                "realtime-input-resample",
                lambda audio: self.resampler(audio),
                resample_input,
            )

            speech = min(1.0, 2.5 * self.naturalness) if self._singing_tone is None else 0.0
            if self._singing_tone is None:
                # 自然度在 0 与非零之间热切时不能在音频线程临时抓另一种长度的图。
                if self.rvc.version == "v2" and self.rvc.if_f0 == 1:
                    alternate = 0.0 if speech > 0.0 else 1.0
                    self.rvc.realtime_content(self.input_wav_res, alternate)
                if self.sola_buffer_frame > 0:
                    self._mix_speech_overlap(self.sola_buffer, self.cfg.samplerate, 1.0)
            pitch_method = _realtime_pitch(self.rvc, self.cfg.f0method)
            if pitch_method == "astraf0" and getattr(self.rvc, "astra_pitch", None) is not None:
                from tools.astra_pitch import analysis_samples
                n = analysis_samples(self.block_frame_16k, self.lookahead_frame_16k, self.input_wav_res.numel())
                self.rvc.astra_pitch.warm(n, capture=True)
            inferred = self.rvc.infer(
                self.input_wav_res,
                self.block_frame_16k,
                self.skip_head,
                self.return_length,
                pitch_method,
                lookahead_16k=self.lookahead_frame_16k,
                speech=speech,
                prewarm_vowels=not self.cfg.I_noise_reduce or self._use_ai_input_nr(),
            )
            if self.resampler2 is not None:
                inferred = run_cuda_graph(
                    self.resampler2,
                    "realtime-output-resample",
                    lambda audio: self.resampler2(audio),
                    inferred,
                )
            if self._singing_tone is None:
                self._apply_speech_detail(inferred, 1.)
            if self.cfg.O_noise_reduce:
                self.tg(inferred.unsqueeze(0), self.output_buffer.unsqueeze(0))
            if self._singing_tone is None and self.rvc.if_f0 == 1:
                self._apply_breath_tamer(inferred, 1.0)
            torch.cuda.synchronize(self.rvc_config.device)
            self._log("CUDA Graph预热完成")
        except Exception:
            self._log(traceback.format_exc())
        finally:
            self._clear_warmup_buffers()

    def _reset_after_mute(self):
        if getattr(self, "_native_stream", None) is not None:
            from tools.engine1227.bridge import reset
            reset(self._native_stream)
            return
        if self.input_wav is not None:
            self._clear_warmup_buffers()
        self._reset_block_state()
        if self.ai_denoiser is not None:
            self.ai_denoiser.reset()
        if self.fx_rack is not None:
            self.fx_rack.reset()
        self._eq_zi = self._sim_state = None
        if self.deesser is not None:
            self.deesser._reset()

    def _clear_warmup_buffers(self):
        if getattr(self, "_native_stream", None) is not None:
            from tools.engine1227.bridge import reset
            reset(self._native_stream)
            return
        with torch.no_grad():
            self.input_wav.zero_()
            self.input_wav_denoise.zero_()
            self.input_wav_res.zero_()
            self.output_buffer.zero_()
            self.sola_buffer.zero_()
            self._sola_prev_offset = int(self.sola_search_frame or 0) // 2
            self._sola_has_energy = False
            self.nr_buffer.zero_()
            self.rvc.cache_pitch.zero_()
            self.rvc.cache_pitchf.zero_()
            if hasattr(self.rvc, "_conf_pitch_ref_semi"):
                self.rvc._conf_pitch_ref_semi = None
                self.rvc._conf_ref_stale_blocks = 0
            if hasattr(self.rvc, "_f0_ema_semi"):
                self.rvc._f0_ema_semi = None
            if hasattr(self.rvc, "_active_rms_ema"):
                self.rvc._active_rms_ema = None
            if hasattr(self.rvc, "reset_flow_noise"):
                self.rvc.reset_flow_noise()
            elif hasattr(self.rvc, "cache_noise_z") and self.rvc.cache_noise_z is not None:
                self.rvc.cache_noise_z.zero_()


    def _prepare_callback_buffers(self, io_frame):
        # 正常设备固定 10 ms，驱动短帧和合并帧也复用开流前的工作区。
        cap = max(8192, io_frame * 4)
        self._cb_in_buf = np.empty(cap, dtype=np.float32)
        self._cb_out_buf = np.empty(cap, dtype=np.float32)
        self._cb_index = np.arange(cap, dtype=np.float32)
        self._cb_ramp = np.empty(cap, dtype=np.float32)
        self._cb_fades = tuple(np.linspace(0., 1., n, dtype=np.float32) for n in range(65))

    def start_stream(self, prepared=None):
        if self._running:
            return
        sr = int(self.cfg.samplerate)
        # 标准设备上的 1227 跟随上游同步处理，每次一整块。ASIO 返回可变帧数，沿用队列适配。
        self._native_sync = getattr(self, "_native_stream", None) is not None and not _is_asio(self.cfg.sg_hostapi)
        io_frame = self.block_frame if self._native_sync else max(64, int(self.zc))
        self._io_frame = io_frame
        cap = max(8 * self.block_frame, 4 * sr)
        self._in_ring = _AudioRingBuffer(cap)
        self._out_ring = _AudioRingBuffer(cap)
        self._out_last_sample = 0.0
        self._underrun_active = False
        self._prepare_callback_buffers(io_frame)
        self._mute_gain = 0.0 if self.muted else 1.0
        self._capture_epoch = 0
        self._in_event.clear()
        self._scope_in_ring.clear()
        self._scope_out_ring.clear()

        stream, active_ch = prepared or self._open_audio_stream(sr, io_frame, self._wasapi_settings)
        self.cfg.channels = active_ch
        self.stream = stream
        self._faulted = False
        self.last_error = None
        self._running = True
        if self._native_sync:
            self._worker_thread = None
            self._out_cushion = self._asio_reserve = 0
            try:
                stream.start()
            except BaseException:
                self._running = False
                self.stream = None
                try:
                    stream.close()
                finally:
                    self._native_sync = False
                raise
            self.stat_running = True
            self.stat_sr = sr
            self._log("RVC 1227 同步音频流已启动，%d Hz，每次 %.1f ms，跳过游戏缓冲与前瞻", sr, 1000 * io_frame / sr)
            if self.live_monitor_enabled:
                self.start_live_monitor()
            return

        ready = threading.Event()
        errors = []
        worker = threading.Thread(
            target=self._worker_loop, args=(ready, errors), name="rvc-infer-worker", daemon=True
        )
        self._worker_thread = worker
        try:
            # 大模型加载产生的短生命周期对象可能在第一句话触发全代回收。
            # 在声卡和推理线程启动前完成一次，保持运行时的自动回收策略不变。
            if self.function == "vc" and self.rvc is not None and gc.isenabled():
                gc.collect(2)
            worker.start()
            ready.wait()
            if errors:
                raise errors[0]
            if not self._running or self.stream is not stream:
                return
            stream.start()
        except BaseException:
            self._running = False
            self._in_event.set()
            if worker.is_alive():
                worker.join(timeout=2.0)
            self._worker_thread = None
            self.stream = None
            try:
                stream.close()
            except Exception:
                pass
            self._asio_stream_settings = None
            raise
        self.stat_running = True
        self.stat_sr = sr
        try:
            in_ch, out_ch = active_ch if isinstance(active_ch, tuple) else (int(active_ch), int(active_ch))
            self._log(
                "异步音频流已启动（%s · 声道 %d→%dch · 硬件缓冲 %.0f ms）",
                "ASIO 驱动缓冲" if _is_asio(self.cfg.sg_hostapi) else "10ms 回调",
                in_ch,
                out_ch,
                float(stream.latency[-1]) * 1000.0,
            )
            if out_ch > 2:
                self._log("多声道输出兼容已启用（%d 声道设备：人声映射至前左/前右，环绕与低音炮声道静音）", out_ch)
        except Exception:
            pass
        if self.live_monitor_enabled:
            self.start_live_monitor()

    def stop_stream(self):
        with self._hot_lock:
            stream, self.stream = self.stream, None
            worker, self._worker_thread = self._worker_thread, None
            self._running = False
            self._in_event.set()
            if stream is not None:
                try:
                    stream.abort()
                except Exception:
                    self._logger.exception("PortAudio stream abort failed")
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=3.0)
            # 确保推理线程与声卡回调均已彻底退出后再关闭流与释放缓冲
            with self._cb_lock:
                for buf_name in ("input_wav", "input_wav_res", "input_wav_denoise", "nr_buffer", "output_buffer", "sola_buffer"):
                    b_t = getattr(self, buf_name, None)
                    if b_t is not None:
                        b_t.zero_()
                self._cpu_nr_tail = None
                self._astra_level = None
                self._raw_path = None
                self._silence_window_zeroed = False
                self._input_wav_dirty = False
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    self._logger.exception("PortAudio stream close failed")
            self._asio_stream_settings = None
            if self._in_ring is not None:
                self._in_ring.clear()
            if self._out_ring is not None:
                self._out_ring.clear()
            if self.ai_denoiser is not None:
                self.ai_denoiser.reset()
            if getattr(self, "fx_rack", None) is not None:
                self.fx_rack.reset()
            if getattr(self, "_native_stream", None) is not None:
                from tools.engine1227.bridge import close_stream_state
                close_stream_state(self)
                self._release_resamplers()
            self.stat_running = False
            self.stop_live_monitor()
            self.stop_audition()
            self.stop_audition_playback()
            self.in_rms_last = 0.0
            self.out_rms_last = 0.0
            self.scope_in = None
            self.scope_out = None
            self._scope_in_ring.clear()
            self._scope_out_ring.clear()
            self.scope_seq = getattr(self, "scope_seq", 0) + 1

    def audio_callback(self, indata, outdata, frames, times, status):
        """Studio、融合版和 ASIO 使用小帧队列。标准设备的 1227 在回调内同步推理。"""
        try:
            if not self._running or self._faulted or self._in_ring is None or self._out_ring is None:
                outdata.fill(0.0)
                return
            if status:
                with self._lat_lock:
                    if getattr(status, "input_overflow", False):
                        self.stat_overflows += 1
                    if getattr(status, "output_underflow", False):
                        self.stat_underflows += 1
            if frames <= 0 or frames > self._cb_out_buf.size:
                outdata.fill(0.0)
                return
            if indata.ndim > 1 and indata.shape[1] > 1:
                x_in = self._cb_in_buf[:frames]
                np.add(indata[:, 0], indata[:, 1], out=x_in)
                x_in *= 0.5
            else:
                x_in = np.asarray(indata, dtype=np.float32).reshape(-1)
            # 一次回调只读一次静音状态。静音时仍可本地试听，恢复时以新采集
            # 的音频重建队列，旧的部分块、备用段和在途推理均不可外放。
            muted = self.muted
            captured = x_in
            if not muted and self._mute_gain == 0.0:
                self._capture_epoch += 1
                self._in_ring.clear(epoch=self._capture_epoch)
                self._out_ring.clear(epoch=self._capture_epoch, silence=self.block_frame + self._out_cushion)
                self._out_last_sample = 0.0
                self._underrun_active = False
                # 切换时驱动已经采集了当前帧的一部分。按原长度送入静音，
                # 不缩短队列，也不把按键之前的最后几毫秒带入下一块。
                captured = self._cb_ramp[:frames]
                captured.fill(0.0)
            if getattr(self, "_native_sync", False):
                if frames != self.block_frame:
                    raise RuntimeError("RVC 1227 需要与处理块一致的回调长度，请检查驱动设置。")
                with self._cb_lock:
                    if not self._running or self._faulted:
                        outdata.fill(0.0)
                        return
                    if not muted and self._mute_gain == 0.0:
                        self._reset_after_mute()
                    now = time.perf_counter()
                    with self._lat_lock:
                        if self._last_cb_at:
                            self._lat_period.append((now - self._last_cb_at) * 1000.0)
                        self._last_cb_at = now
                    self._activate_cuda_device(self.rvc_config.device)
                    y_out = self._process_block(captured)
            else:
                dropped, avail = self._in_ring.write_and_len(captured)
                if dropped > 0:
                    with self._lat_lock:
                        self.stat_overflows += 1
                if avail >= self.block_frame:
                    self._in_event.set()

                y_out = self._cb_out_buf[:frames]
                got, repaired = self._out_ring.read_playback_into(y_out)
                if repaired:
                    with self._lat_lock:
                        self.stat_output_repaired_frames += repaired
                if got < frames:
                    # 输出暂时欠载：从本次已读末采样（若 got>0）平滑 64 采样淡出至零，避免硬切断咔哒声
                    fade_start = float(y_out[got - 1]) if got > 0 else float(self._out_last_sample)
                    fade_n = min(64, frames - got)
                    if fade_n > 0 and abs(fade_start) > 1e-5:
                        np.multiply(self._cb_fades[fade_n][::-1], fade_start, out=y_out[got : got + fade_n])
                    if not self._underrun_active:
                        with self._lat_lock:
                            self.stat_underflows += 1
                            self.stat_output_underruns += 1
                    self._underrun_active = True
                elif self._underrun_active:
                    fade_n = min(64, frames)
                    y_out[:fade_n] *= self._cb_fades[fade_n]
                    self._underrun_active = False
                self._out_last_sample = float(y_out[-1]) if frames > 0 else 0.0

            # 静音前采样给内存试听：即使静音状态下也能悄声自检变声效果不打扰队友
            if self._audition_rec:
                with self._audition_lock:
                    if self._audition_rec:
                        start = self._audition_samples
                        end = min(start + frames, self._audition_max_samples)
                        self._audition_buffer[start:end] = y_out[:end - start]
                        self._audition_samples = end
                        if self._audition_samples >= self._audition_max_samples:
                            self._audition_rec = False

            # 平滑淡入淡出，切换静音时最多用 10 ms。
            target_m = 0.0 if muted else 1.0
            prev_m = float(self._mute_gain)
            if abs(target_m - prev_m) > 1e-4:
                fade = min(frames, self.zc) if getattr(self, "_native_sync", False) else frames
                ramp = self._cb_ramp[:fade]
                np.multiply(self._cb_index[:fade], (target_m - prev_m) / max(1, fade - 1), out=ramp)
                ramp += prev_m
                y_out[:fade] *= ramp
                if fade < frames and muted:
                    y_out[fade:].fill(0.0)
                self._mute_gain = target_m
            elif target_m < 1e-4:
                y_out.fill(0.0)

            if outdata.ndim == 1:
                outdata[:] = y_out
            elif outdata.shape[1] <= 2:
                outdata[:] = y_out[:, None]
            else:
                outdata[:, :2] = y_out[:, None]
                outdata[:, 2:] = 0.0

            # 若开启了实时监听（耳返），异步送入耳机监听缓冲（不阻塞主输出）
            if self._mon_stream is not None and not self._mon_paused_by_audition:
                self._push_live_monitor(y_out)

            ig = float(getattr(self, "input_gain", 1.0) or 1.0)
            inv_n = 1.0 / float(max(1, frames))
            self.in_rms_last = float(math.sqrt(float(np.dot(x_in, x_in)) * inv_n + 1e-12)) * ig
            self.out_rms_last = float(math.sqrt(float(np.dot(y_out, y_out)) * inv_n + 1e-12))
            if getattr(self, "show_scope", True):
                self._scope_in_ring.write(x_in)
                self._scope_out_ring.write(y_out)
                self.scope_seq = getattr(self, "scope_seq", 0) + 1
        except Exception:
            try:
                outdata.fill(0.0)
            except Exception:
                pass
            self._handle_callback_error(from_pa_callback=True)

    def _worker_loop(self, ready, errors):
        priority = None
        try:
            if self.cfg.game_mode and sys.platform == "win32" and str(self.rvc_config.device).startswith("cuda"):
                try:
                    priority = _WindowsGpuPriority()
                    priority.enable()
                    self._game_gpu_priority = True
                    self._log("游戏模式已启用 RVC 进程 GPU 优先调度")
                except (AttributeError, OSError, ValueError) as exc:
                    self._log("GPU 优先调度不可用，沿用输出缓冲保护 (%s)", exc)
            self._prepare_worker()
            ready.set()
            self._run_blocks()
        except BaseException as exc:
            if ready.is_set():
                self._handle_callback_error()
            else:
                errors.append(exc)
        finally:
            if priority is not None:
                try:
                    priority.restore()
                except (AttributeError, OSError, ValueError) as exc:
                    self._log("恢复 RVC 进程 GPU 调度级别失败 (%s)", exc)
            self._game_gpu_priority = False
            ready.set()

    def _prepare_worker(self):
        """独立 GPU 推理工作线程：消费 block_frame 输入块、产出变声块并防时钟漂移积压。"""
        try:
            if sys.platform == "win32":
                import ctypes

                from ctypes.wintypes import BOOL, HANDLE

                # 线程伪句柄与指针等宽。默认 c_int 会在 64 位 Windows 上截断句柄。
                kernel = ctypes.WinDLL("kernel32")
                kernel.GetCurrentThread.argtypes = ()
                kernel.GetCurrentThread.restype = HANDLE
                kernel.SetThreadPriority.argtypes = (HANDLE, ctypes.c_int)
                kernel.SetThreadPriority.restype = BOOL
                kernel.SetThreadPriority(kernel.GetCurrentThread(), 1)
        except Exception:
            pass
        try:
            dev = self.rvc_config.device
            if torch.cuda.is_available() and str(getattr(dev, "type", dev) or "").lower().startswith("cuda"):
                torch.cuda.set_device(dev)
        except Exception:
            pass

        with self._cb_lock:
            if self._running:
                self._asio_reserve = 0
                if _is_asio(self.cfg.sg_hostapi):
                    # 超过 10 ms 的驱动缓冲可能一次取走多个时间片。保留这部分
                    # 余量，避免静音时被自适应回收。小缓冲不额外增加延迟。
                    latency = float(self.stream.latency[-1])
                    if math.isfinite(latency):
                        frames = min(self._cb_out_buf.size, round(latency * self.cfg.samplerate))
                        self._asio_reserve = max(0, frames - self._io_frame)
                self._out_cushion = self._prime_worker() + self._asio_reserve
                self._out_ring.write(np.zeros(self.block_frame + self._out_cushion, dtype=np.float32))
                if self.cfg.output_cushion_ms or self.cfg.game_mode:
                    mode = "手动" if self.cfg.output_cushion_ms else "游戏自动"
                    self._log("输出缓冲 · %s %.0f ms · ASIO 额外余量 %.0f ms", mode,
                              (self._out_cushion - self._asio_reserve) * 1000 / self.cfg.samplerate,
                              self._asio_reserve * 1000 / self.cfg.samplerate)

    @staticmethod
    def _quiet_reserve_delta(y, room, cushion, hop, sr, block, costs=(), reserve=0, game_mode=False,
                             short_dialogue=False):
        """仅在整块接近数字静音时调整余量，避免在说话、气口或尾音中插删采样。"""
        # 休眠后首块可能跨过多个回调。超过常规上限的部分只在后续
        # 近乎全静音且队列已重新充足时消化，保留至少一帧及全部有声块。
        if short_dialogue and not game_mode and cushion > 12 * hop and room:
            release = min(cushion - 12 * hop, block - hop, room[-1] - max(block, 6 * hop))
            if release > 0 and np.max(np.abs(y)) <= 1e-4:
                return -release
            return 0
        if len(room) < 2:
            return 0
        low = min(room)
        limit = round(0.200 * sr) if game_mode else min(block, 8 * hop)
        floor = round(0.120 * sr) if game_mode else min(block, max(reserve, 3 * hop, int(0.035 * sr)))
        short_block = short_dialogue and not game_mode
        if short_block:
            floor = max(floor, 5 * hop)
            limit = 12 * hop
        # 开流第一秒还没有完整的负载历史。若余量已不足两个回调，
        # 趁静音预留一次突发调度余量，轻载时仍按下面的规则逐步回收。
        if 0 < len(costs) * block <= sr and low < 2 * hop:
            floor = max(floor, min(block, 7 * hop))
        # 连续负载下，短暂空闲不代表下一句话仍有足够的余量。至少两次
        # 处理超过 30 ms 才启用保护，按峰值多留三个回调。
        if short_block and costs:
            # 最近两秒的处理峰值决定余量。连续慢块额外留出一次调度的时间，
            # 单次尖峰不让后面整段对话都承担高延迟。只在实际停顿处调整。
            recent = list(costs)[-max(2, 2 * sr // block):]
            peak = math.ceil(max(recent) / hop)
            if sum(x > 4 * hop for x in recent[-8:]) >= 3:
                floor = limit
            elif sum(x > 3 * hop for x in recent) >= 2:
                floor = max(floor, min(limit, (peak + 1) * hop))
        elif sum(cost > 3 * hop for cost in costs) >= 2:
            ticks = math.ceil(max(costs) / hop)
            floor = max(floor, min(limit, (ticks + 3) * hop))
        if cushion < floor:
            delta = min(block, 4 * hop, floor - cushion)
        elif low <= hop:
            # 切换声线或索引时原余量可能高于新上限，队列告急时不得反向扣减。
            delta = min(block, 3 * hop - low, max(0, limit - cushion))
        elif low >= 4 * hop and len(room) == room.maxlen:
            # 短块对话恢复平稳后优先回收额外排队。每次最多取半个静音块，不能吃掉起音。
            release = min(block // 2, 3 * hop) if short_block and low >= 6 * hop else hop
            delta = -min(release, max(0, cushion - floor))
        else:
            return 0
        if not delta or np.max(np.abs(y)) > 1e-4:
            return 0
        return delta

    def _run_blocks(self):
        sr = max(1, int(getattr(self.cfg, "samplerate", 48000) or 48000))
        reserve = self._singing_reserve()
        # 在推理线程按最近约两秒内的最小剩余输出估计负载。开流后也可能开始游戏。
        room = deque(maxlen=max(2, int(2 * sr / self.block_frame)))
        costs = deque(maxlen=max(2, int(5 * sr / self.block_frame)))
        processed_epoch = 0
        while self._running and not self._faulted:
            in_ring = self._in_ring
            out_ring = self._out_ring
            if in_ring is None or out_ring is None:
                break
            pending = in_ring.read_exact(self.block_frame, with_epoch=True)
            if pending is None:
                self._in_event.wait(timeout=0.02)
                self._in_event.clear()
                continue
            chunk, epoch = pending
            now = time.perf_counter()
            with self._lat_lock:
                if self._last_cb_at:
                    self._lat_period.append((now - self._last_cb_at) * 1000.0)
                self._last_cb_at = now
            with self._cb_lock:
                if not self._running or self._faulted:
                    break
                try:
                    if epoch != processed_epoch:
                        # 只在工作线程清理前瞻、降噪、混响和重叠区，不让声卡回调等 GPU。
                        self._reset_after_mute()
                        processed_epoch = epoch
                        room.clear()
                        costs.clear()
                    self._output_preview = None
                    waking = (getattr(self, "_silence_window_zeroed", False)
                              or getattr(self, "_raw_path", None) is not None)
                    y = self._process_block(chunk)
                    preview = self._output_preview
                except Exception:
                    self._handle_callback_error()
                    break
            if epoch != self._capture_epoch:
                continue
            if not self.cfg.output_cushion_ms and self.function == "vc" and self.rvc is not None:
                costs.append((time.perf_counter() - now) * sr)
                short_block = self._short_dialogue()
                if (short_block and waking and not self.cfg.game_mode and costs[-1] >= 0.09 * sr
                        and not self._silence_window_zeroed and self._raw_path is None):
                    # 唤醒 GPU 时回调可能已补零。把这段实际延迟暂借给输出队列，
                    # 追帧时不从首句硬切去字头。没有缺样时不添加任何延迟。
                    budget = round(0.48 * sr) - (self._out_cushion - self._asio_reserve)
                    self._out_cushion += out_ring.claim_wake_gap(epoch, budget)
                room.append(out_ring.available)
                delta = self._quiet_reserve_delta(
                    y, room, self._out_cushion - self._asio_reserve,
                    self._io_frame, sr, self.block_frame, costs, reserve, self.cfg.game_mode,
                    short_dialogue=short_block,
                )
                if delta:
                    if delta > 0:
                        out_ring.write(self._zero_block[:delta])
                    else:
                        y = y[-delta:]
                    self._out_cushion += delta
                    room.clear()
            else:
                room.clear()
                costs.clear()
            max_out_backlog = self.block_frame + max(
                self._out_cushion + 4 * self._io_frame, int(0.09 * sr)
            )
            # 抗双时钟漂移：单锁写入并在积压超限时做 64 采样淡化追帧，避免爆音
            out_ring.write_and_trim(
                y, max_out_backlog, self.block_frame + self._out_cushion, xfade_len=64,
                preview=preview, epoch=epoch,
            )
            if self._model_warmup is not None:
                self._advance_model_warmup(out_ring)

    @staticmethod
    def _sola_window_stats(samples, previous):
        """在同一组候选窗上计算互相关与能量，避免 CUDA 长核单通道卷积。"""
        width = previous.numel()
        windows = samples.unfold(0, width, 1)
        # unfold 本身只建视图。分批限制乘积临时张量，48 kHz / 40 ms 时一批即可。
        batch = max(1, (2 * 1024 * 1024) // width)
        if windows.size(0) <= batch:
            corr = (windows * previous).sum(dim=1)
        else:
            corr = torch.cat([(part * previous).sum(dim=1) for part in windows.split(batch)])
        # 先平方再展开，避免重复平方和累积和相减导致的弱音精度损失。
        energy = samples.square().unfold(0, width, 1).sum(dim=1)
        return corr, energy

    def _compute_sola_offset(self, infer_wav):
        """全 GPU 锚定式能量一致 + 基频自适应 SOLA（单次 .item() 同步，根治叠词跨周期误对齐口胡与吞字）。"""
        dev = infer_wav.device
        sf = int(self.sola_search_frame)
        bf = int(self.sola_buffer_frame)
        if sf <= 0:
            self._sola_prev_offset = 0
            return 0
        sr = float(max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000)))
        idx = self._sola_idx
        if idx is None or idx.shape[0] != sf + 1 or idx.device != dev:
            idx = torch.arange(sf + 1, device=dev, dtype=torch.float32)
            self._sola_idx = idx

        buf_e = torch.dot(self.sola_buffer, self.sola_buffer)
        sil_thr = (0.003 * 0.003) * float(bf)
        if infer_wav.is_cuda and infer_wav.dtype == torch.float32:
            cor_nom, cand_e = self._sola_window_stats(infer_wav[: bf + sf], self.sola_buffer)
        else:
            conv_input = infer_wav[None, None, : bf + sf]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])[0, 0]
            cand_e = F.conv1d(conv_input * conv_input, self.sola_den_kernel)[0, 0]
        # 能量一致相似度 2<a,b>/(||a||^2+||b||^2)：拒绝把前字衰减尾音误对齐到后字响亮起音
        sim = (2.0 * cor_nom) / (buf_e + cand_e + 1e-8)

        sc_key = (str(dev), int(sr), sf)
        sc_cache = getattr(self, "_sola_scalar_cache", None)
        if sc_cache is None or sc_cache[0] != sc_key:
            sc_cache = (
                sc_key,
                torch.tensor(round(0.0020 * sr), device=dev, dtype=torch.float32),
                torch.tensor(round(0.0050 * sr), device=dev, dtype=torch.float32),
                torch.tensor(round(0.0080 * sr), device=dev, dtype=torch.float32),
                torch.tensor(sf // 2, device=dev, dtype=torch.long),
            )
            self._sola_scalar_cache = sc_cache
        _, unvoiced_half, default_half, default_min_span, mid_idx_t = sc_cache

        rvc = getattr(self, "rvc", None)
        p_len = int(self.input_wav_res.shape[0] // 160) if self.input_wav_res is not None else 0
        if (
            rvc is not None
            and getattr(rvc, "if_f0", 0) == 1
            and hasattr(rvc, "cache_pitchf")
            and p_len > 0
            and int(self.zc) > 0
        ):
            cp = rvc.cache_pitchf[-p_len:]
            sh = int(self.skip_head)
            sp_end = min(p_len, sh + max(2, bf // int(self.zc) + 2))
            sp_f0 = cp[sh:sp_end]
            voiced = sp_f0 > 40.0
            has_v = torch.any(voiced)
            v_sum = torch.where(voiced, sp_f0, torch.zeros_like(sp_f0)).sum()
            v_cnt = voiced.float().sum().clamp(min=1.0)
            mean_f0 = (v_sum / v_cnt).clamp(min=65.0, max=600.0)
            t0_s = (1.0 / mean_f0).clamp(min=0.0032, max=0.0145)
            voiced_half = torch.round(0.68 * t0_s * sr)
            voiced_min_span = torch.round(torch.clamp(1.08 * t0_s, max=0.016) * sr)
            half_win = torch.where(has_v, voiced_half, unvoiced_half)
            min_span = torch.where(has_v, voiced_min_span, unvoiced_half)
        else:
            half_win = default_half
            min_span = default_min_span

        prev_f = float(max(0, min(int(getattr(self, "_sola_prev_offset", sf // 2)), sf)))
        lo = torch.clamp(prev_f - half_win, min=0.0)
        hi = torch.clamp(prev_f + half_win, max=float(sf))
        short_span = (hi - lo) < min_span
        hi = torch.where(short_span & (lo <= 0.5), torch.clamp(lo + min_span, max=float(sf)), hi)
        lo = torch.where(short_span & (lo > 0.5), torch.clamp(hi - min_span, min=0.0), lo)

        in_win = (idx >= lo - 0.5) & (idx <= hi + 0.5)
        dist_prev = (idx - prev_f) / torch.clamp(half_win, min=1.0)
        mid = 0.5 * float(sf)
        dist_mid = (idx - mid) / float(max(1, sf))
        score = sim - 0.04 * (dist_prev * dist_prev) - 0.015 * (dist_mid * dist_mid)
        score = torch.where(in_win, score, torch.full_like(score, -1e9))
        if sys.platform == "darwin":
            _, best = torch.max(score, dim=0)
        else:
            best = torch.argmax(score)
        mid_idx = mid_idx_t if best.dtype == mid_idx_t.dtype else mid_idx_t.to(best.dtype)
        chosen = torch.where(buf_e < sil_thr, mid_idx, best)
        sola_offset = max(0, min(sf, int(chosen.item())))
        self._sola_prev_offset = sola_offset
        return sola_offset

    @staticmethod
    def _speech_envelope(rms1, rms2, mix, speech):
        """保留清唱式的局部动态。低电平仍按输入收口，滑块两端保持原意。"""
        ratio = torch.clamp(rms1 / torch.clamp(rms2, min=1e-3), 0.0, 2.5)
        exponent = 1.0 - mix
        if speech > 0.0 and 0.0 < mix < 1.0:
            # 整段离线使用 1 - mix。对话仅保留小幅模型动态，避免把很轻的
            # 吸气抬到正常字音的响度。静音和滑块两端仍遵循原始比例。
            active = (rms1 * 320.0).clamp(0.0, 1.0)
            exponent *= 1.0 - min(mix * (2.0 / 3.0), 0.12) * speech * active
        return torch.pow(ratio, exponent)

    @staticmethod
    def _speech_detail(dry, wet, zc, amount):
        """比较已对齐的短时包络，恢复弱音和送气的变化。只修正合成信号。"""
        def smooth(x, size):
            return F.avg_pool1d(x, size, stride=1, padding=size // 2, count_include_pad=False)

        def unit(x):
            return x.clamp(0., 1.)

        def levels(wave, step):
            # 相同的时间尺度适配 16 kHz 内容流和声卡采样率。对称滤波不移动字头。
            x = wave.reshape(1, 1, -1)
            width = 2 * max(1, (7 * step - 1) // 320) + 1
            low = smooth(x, width)
            wide = smooth(x, 2 * max(1, (3 * step - 1) // 320) + 1)
            # 二次平滑仅用于估算和调整送气比例，降低高频泄漏。
            core = smooth(low, width)
            parts = torch.cat((x, low, wide - low, x - wide, core, x - core), dim=1)
            hop = max(1, step // 2)
            power = F.avg_pool1d(parts.square(), hop * 3, hop, hop, count_include_pad=False)
            return 10. * torch.log10(power + 1.e-11), parts

        a, _ = levels(dry, 160)
        b, bands = levels(wet, zc)
        if b.size(-1) != a.size(-1):
            b = F.interpolate(b, size=a.size(-1), mode="linear", align_corners=False)
        level, low, mid, high, core_in, hiss = a.split(1, dim=1)
        output, _, _, treble, base, noise_out = b.split(1, dim=1)
        valid = unit((level + 59.) / 15.) * unit((output + 65.) / 16.)
        speech = unit((low - high + 3.) / 15.)
        # 只对比本块附近的相对轻重，忽略话筒电平及模型整体增益。
        peak = F.max_pool1d(smooth(level.clamp_min(-75.), 5), 19, 1, 9)
        quiet = unit((peak - level - 3.) / 12.) * unit((level - peak + 27.) / 8.)
        weight = valid * unit((level - peak + 19.) / 13.) * (.26 + .74 * speech)
        diff = (a[:, :3] - b[:, :3]).clamp(-32., 32.)
        # 约 115 ms 的局部基准，遇到短块或停顿时按有效语音比例减弱。
        density = smooth(weight, 23)
        reference = smooth(weight * diff[:, :1], 23) / density.clamp_min(.095)
        offset = (diff[:, :1] - reference) * unit(density * 4.)
        motion = smooth(diff, 3) - smooth(diff, 13)
        edge, _, consonant = motion.split(1, dim=1)
        recover = quiet * speech * (1.1 * offset.clamp(0., 6.) + .72 * offset.clamp(-5., 0.))
        recover = recover + .55 * edge.clamp(-5., 5.) * (.2 + .8 * speech)
        # 快速送气只补短时缺口。两路都有持续摩擦声时，限制中高频，保护原有气声。
        noise = unit((high - low + 15.) / 13.) * unit((treble - output + 15.) / 12.)
        hold = smooth(noise, 7)
        attack = unit((mid - smooth(mid.clamp_min(-75.), 11) - .3) / 5.)
        detail = .8 * (consonant - edge).clamp(-2.5, 3.5) * attack * (1. - hold)
        hot = (treble - output - high + level - 2.).clamp(0., 6.)
        soften = -.38 * hot * noise * (.3 + .7 * hold)
        # 用原声送气和低频的比例校验模型的摩擦声，避免把短送气听成持续的擦音。
        raw = hiss - core_in
        ratio = noise_out - base
        burst = unit((ratio + 7.) / 11.) * unit((raw + 18.) / 17.) * unit((hiss + 62.) / 14.)
        burst = burst * unit((mid - high + 11.) / 10.)
        excess = (ratio - raw - 2.).clamp(0., 12.) * burst
        restore = .32 * excess * unit((base + 61.) / 14.)
        cut = -.42 * excess
        gain = torch.cat((recover, detail, soften, restore, cut), dim=1)
        db = smooth(valid * gain, 5)
        # 保持原有气声，仅过强的摩擦声允许多衰减约 1.4 dB。
        db = torch.cat((db[:, :3].clamp(-2.8, 3.6), db[:, 3:].clamp(-4.2, 3.6)), dim=1)
        factor = torch.exp(db * (amount * (math.log(10.) / 20.))) - 1.
        factor = F.interpolate(factor, size=wet.numel(), mode="linear", align_corners=False)
        body, middle, air, lower, upper = factor[0].unbind(0)
        colored = wet + middle * bands[0, 2] + air * bands[0, 3]
        return (colored + lower * bands[0, 4] + upper * bands[0, 5]) * (1. + body)

    def _apply_speech_detail(self, wet, strength):
        # 分析区与 RVC 输出使用同一组 10 ms 帧，尾部不索取新的样本。
        n = self.return_length
        start = self.skip_head * 160
        dry = self.input_wav_res[start:start + n * 160]
        if n < 2 or dry.numel() != n * 160 or wet.numel() != n * self.zc:
            return wet
        amount = wet.new_full((1,), strength) if wet.is_cuda else strength
        return run_cuda_graph(
            self, "speech-detail-%s" % self.zc,
            lambda d, w, s: self._speech_detail(d, w, self.zc, s),
            dry, wet, amount,
        )

    @staticmethod
    def _speech_overlap(previous, current, fade_out, fade_in, kernel, speech):
        """仅补偿不相关高频在交叉淡化中心的能量损失，不重复叠加基音。"""
        pair = torch.stack((previous, current))
        high = pair - F.avg_pool1d(
            pair[None], kernel, stride=1, padding=kernel // 2, count_include_pad=False
        )[0]
        a, b = high[0], high[1]
        # 用约 8 ms 的局部能量和互相关估计拼接损失。强元音不再掩盖同一窗内的弱字。
        hop = max(1, (kernel - 1) * 4)
        stats = torch.stack((a * a, b * b, a * b))
        stats = F.avg_pool1d(stats[None], 8 * hop + 1, hop, 4 * hop, count_include_pad=False)
        aa, bb, ab = F.interpolate(stats, size=a.numel(), mode="linear", align_corners=True)[0].unbind(0)
        energy = aa + bb
        rho = (2.0 * ab / energy.clamp_min(1e-12)).clamp(0.0, 1.0)
        # 单侧起音或近静音不补。淡化窗的两个端点仍然逐样本保持不变。
        total = energy + 2e-7
        balance = (4.0 * aa * bb / (total * total)).clamp(0.0, 1.0)
        # 新块有更多上下文，只在两侧能量接近时提早过渡。单边起音沿用原窗。
        advance = speech * balance * fade_in * fade_out
        fade_in = fade_in + advance
        fade_out = fade_out - advance
        mixed = previous * fade_out + current * fade_in
        loss = (2.0 * speech) * balance * (1.0 - rho) * fade_out * fade_in
        correction = torch.rsqrt((1.0 - loss).clamp_min(0.50)) - 1.0
        return mixed + (a * fade_out + b * fade_in) * correction

    def _mix_speech_overlap(self, current, sr, speech):
        kernel = 2 * max(1, round(sr / 8000)) + 1
        # 自然度是图的动态输入，滑杆变化时不抓新图，也不沿用预热时的值。
        amount = current.new_full((1,), speech) if current.is_cuda else speech
        return run_cuda_graph(
            self, "speech-overlap-%s" % kernel,
            lambda a, b, out_w, in_w, value: self._speech_overlap(a, b, out_w, in_w, kernel, value),
            self.sola_buffer, current, self.fade_out_window, self.fade_in_window, amount,
        )

    def _apply_clarity(self, raw, y):
        delay = self.lookahead_frame + self.sola_buffer_frame + self.sola_search_frame // 2
        key = (self.cfg.samplerate, raw.size, delay, self.cfg.I_noise_reduce)
        try:
            if self._clarity is None or self._clarity[0] != key:
                self._clarity = (key, SpeechClarity(*key))
            result = self._clarity[1].process(raw, y, self.output_gain)
            if not np.isfinite(result).all():
                raise ValueError("non-finite output")
            return result
        except Exception:
            self.clarity_enabled = False
            self._clarity = None
            logging.exception("清晰咬字已旁路，保留原变声输出")
            return y

    @torch.no_grad()
    def _process_block(self, indata):
        if getattr(self, "_native_stream", None) is not None:
            from tools.engine1227.bridge import process
            return process(self, indata)
        start_time = time.perf_counter()
        indata = np.asarray(indata, dtype=np.float32).reshape(-1)
        raw_input = indata
        indata = self._apply_input_hpf(indata)
        cur_fn = self.function
        singing = self._singing_tone if cur_fn == "vc" else None
        # 单块只取一次自然度。原声与清唱 C 沿用原链路。
        speech = min(1.0, 2.5 * self.naturalness) if cur_fn == "vc" and singing is None else 0.0
        indata = self._apply_chest_deboom(indata)
        if getattr(self, "input_gain", 1.0) != 1.0:
            indata = indata * self.input_gain
        indata = self._apply_noise_gate(indata, speech)
        if singing is None:
            indata = self._apply_input_agc(indata, speech)
        if singing is None and self.fx_rack is not None and cur_fn == "vc":
            _sr_pre = max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000))
            indata = self.fx_rack.process_pre(indata, sr=_sr_pre)
        block_rms = float(np.sqrt(np.mean(indata * indata) + 1e-12))
        thr_db = float(getattr(self.cfg, "threhold", -60))
        if thr_db > -60.0:
            is_silent_block = (self._gate_gain <= 0.01 and block_rms < 1.5e-3)
        elif getattr(self, "auto_gain", True):
            is_silent_block = (block_rms < 2.2e-3)  # < -53 dBFS 纯底噪静默
        else:
            is_silent_block = False
        if is_silent_block:
            self._silent_samples += indata.shape[0]
        else:
            self._silent_samples = 0
        # 模式切换（原声 im <-> 变声 vc）时重置降噪流与效果机架缓冲，避免陈旧缓存造成杂音与尾音串扰
        if cur_fn != getattr(self, "_last_fn", cur_fn):
            if self.rvc is not None:
                self.rvc.reset_speech_history()
            if self._singing_tone is not None:
                self._singing_tone.reset()
            if getattr(self, "fx_rack", None) is not None:
                self.fx_rack.reset()
            if cur_fn == "vc":
                if self._raw_path is not None:
                    self._raw_path.restore(self)
                    self._raw_path = None
                if self.ai_denoiser is not None:
                    self.ai_denoiser.reset()
                if self.nr_buffer is not None:
                    self.nr_buffer.zero_()
                if self.input_wav_denoise is not None and self.input_wav is not None:
                    self.input_wav_denoise.copy_(self.input_wav)
                self._sola_prev_offset = int(self.sola_search_frame or 0) // 2
            self._cpu_nr_tail = None
            self._astra_level = None
            self._silence_window_zeroed = False
            self._last_fn = cur_fn

        if cur_fn == "im":
            if self._raw_path is None:
                if self._input_wav_dirty:
                    self.input_wav.zero_()
                    self._input_wav_dirty = False
                self._raw_path = _RawPassthrough(self)
            y = self._raw_path.process(indata)
            self._sola_has_energy = True
            self._clarity = None
            y = self._apply_limiter(self._output_level(y))
            np.clip(y, -0.99, 0.99, out=y)
            self._record_block_time(start_time, 0.0)
            return y

        # 长静音前置快通路：在 GPU 上传/重采样/GTCRN/TorchGate 之前直接短路，静默期零 GPU 与 AI 降噪开销
        silence_bypass = (
            cur_fn == "vc"
            and is_silent_block
            and self._out_gate_gain <= 1e-4
            and self._silent_samples >= self.input_wav.shape[0]
        )
        if silence_bypass and not getattr(self, "_sola_has_energy", True):
            self._clarity = None
            if not getattr(self, "_silence_window_zeroed", False):
                self.rvc.reset_speech_history()
                if singing is not None:
                    singing.reset()
                for buf_name in ("input_wav", "input_wav_res", "input_wav_denoise", "nr_buffer", "output_buffer"):
                    b_t = getattr(self, buf_name, None)
                    if b_t is not None:
                        b_t.zero_()
                if self.ai_denoiser is not None:
                    self.ai_denoiser.reset()
                self._cpu_nr_tail = None
                self._astra_level = None
                self._input_wav_dirty = False
                self._silence_window_zeroed = True
            zb = getattr(self, "_zero_block", None)
            if zb is None or zb.shape[0] != self.block_frame:
                zb = np.zeros(self.block_frame, dtype=np.float32)
                self._zero_block = zb
            out_y = zb
            rack = self.fx_rack if singing is None else None
            if rack is not None and hasattr(rack, "has_active_post_tail") and rack.has_active_post_tail():
                _sr_post = max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000))
                out_y = np.clip(rack.process_post(zb, sr=_sr_post), -0.99, 0.99).astype(np.float32, copy=False)
            self._record_block_time(start_time, 0.0)
            return out_y

        self._silence_window_zeroed = False
        use_ai_nr = self._use_ai_input_nr(cur_fn)
        pitch_method = _realtime_pitch(self.rvc, getattr(self.cfg, "f0method", ""))
        sr_in = max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000))
        g_sr = math.gcd(16000, sr_in)
        up_sr, dn_sr = 16000 // g_sr, sr_in // g_sr
        # GTCRN + CPU 多相重采样通路完全不读取 GPU self.input_wav，省去每块整窗 GPU 位移与 H2D 拷贝
        skip_gpu_input_wav = bool(use_ai_nr and (sr_in == 16000 or dn_sr <= 16))
        if not skip_gpu_input_wav:
            if getattr(self, "_input_wav_dirty", False):
                self.input_wav.zero_()
                self._input_wav_dirty = False
            self.input_wav[: -self.block_frame] = self.input_wav[
                self.block_frame :
            ].clone()
            self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
                self.rvc_config.device
            )
        else:
            self._input_wav_dirty = True
        self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
            self.block_frame_16k :
        ].clone()
        # input noise reduction and resampling
        if use_ai_nr:
            tail_n = 2 * self.zc
            prev_tail = getattr(self, "_cpu_nr_tail", None)
            if prev_tail is None or prev_tail.shape[0] != tail_n:
                prev_tail = np.zeros(tail_n, dtype=np.float32)
            if sr_in == 16000:
                cpu_buf = np.concatenate((prev_tail, indata))
                new_16k = cpu_buf[160 : 160 + self.block_frame_16k].astype(np.float32, copy=False)
            elif dn_sr <= 16:
                # 直接在 CPU 多相重采样后送入 GTCRN，省去整块 GPU 重采样 + 阻塞 D2H 同步往返
                cpu_buf = np.concatenate((prev_tail, indata))
                res_cpu = resample_poly(cpu_buf, up_sr, dn_sr).astype(np.float32, copy=False)
                new_16k = res_cpu[160 : 160 + self.block_frame_16k]
                if new_16k.shape[0] < self.block_frame_16k:
                    new_16k = np.pad(new_16k, (0, self.block_frame_16k - new_16k.shape[0]))
            else:
                resample_input = self.input_wav[-indata.shape[0] - tail_n :]
                res_16k = run_cuda_graph(
                    self.resampler,
                    "realtime-input-resample",
                    lambda audio: self.resampler(audio),
                    resample_input,
                )[160:]
                new_16k = res_16k[: self.block_frame_16k].detach().cpu().numpy()
            if indata.shape[0] >= tail_n:
                self._cpu_nr_tail = indata[-tail_n:].copy()
            else:
                self._cpu_nr_tail = np.concatenate((prev_tail[indata.shape[0] :], indata)).copy()
            clean_16k = self.ai_denoiser.process(new_16k)
            if (pitch_method == "astraf0" and getattr(self.rvc, "if_f0", 0) == 1
                    and self.rvc.index_rate <= 0 and not self.rvc.formant_shift
                    and 320 <= self.block_frame_16k <= 4800):
                if getattr(self, "_astra_level", None) is None:
                    self._astra_level = DenoisedVowelGuard(round(GTCRNDenoiser.ALGO_DELAY_S * 16000))
                high = getattr(getattr(self.rvc, "_vowel", None), "ratio", 1.) > 1.
                clean_16k = self._astra_level.process(new_16k, clean_16k, high)
            else:
                self._astra_level = None
            self.input_wav_res[-self.block_frame_16k :] = torch.from_numpy(clean_16k).to(
                self.rvc_config.device
            )
        elif self.cfg.I_noise_reduce and cur_fn == "vc":
            self._cpu_nr_tail = None
            self._astra_level = None
            self.input_wav_denoise[: -self.block_frame] = self.input_wav_denoise[
                self.block_frame :
            ].clone()
            input_wav = self.input_wav[-self.sola_buffer_frame - self.block_frame :]
            input_wav = self.tg(
                input_wav.unsqueeze(0), self.input_wav.unsqueeze(0)
            ).squeeze(0)
            input_wav[: self.sola_buffer_frame] *= self.fade_in_window
            input_wav[: self.sola_buffer_frame] += (
                self.nr_buffer * self.fade_out_window
            )
            self.input_wav_denoise[-self.block_frame :] = input_wav[
                : self.block_frame
            ]
            self.nr_buffer[:] = input_wav[self.block_frame :]
            resample_input = self.input_wav_denoise[
                -self.block_frame - 2 * self.zc :
            ]
            self.input_wav_res[-self.block_frame_16k - 160 :] = run_cuda_graph(
                self.resampler,
                "realtime-input-resample",
                lambda audio: self.resampler(audio),
                resample_input,
            )[160:]
        else:
            self._cpu_nr_tail = None
            self._astra_level = None
            resample_input = self.input_wav[-indata.shape[0] - 2 * self.zc :]
            self.input_wav_res[-160 * (indata.shape[0] // self.zc + 1) :] = run_cuda_graph(
                self.resampler,
                "realtime-input-resample",
                lambda audio: self.resampler(audio),
                resample_input,
            )[160:]
        # infer
        infer_started = time.perf_counter()
        if silence_bypass:
            infer_wav = torch.zeros(
                self.block_frame + self.sola_buffer_frame + self.sola_search_frame,
                device=self.rvc_config.device,
                dtype=torch.float32,
            )
        else:
            # 直接复用 CPU 输入，不为判断长元音回读显卡上的滑窗。
            vowel_input = None
            if use_ai_nr:
                vowel_input = (clean_16k, 16000)
            elif not self.cfg.I_noise_reduce and sr_in >= 16000:
                vowel_input = (indata, sr_in)
            infer_wav = self.rvc.infer(
                self.input_wav_res,
                self.block_frame_16k,
                self.skip_head,
                self.return_length,
                pitch_method,
                lookahead_16k=self.lookahead_frame_16k,
                speech=speech,
                vowel_input=vowel_input,
            )
            if self.resampler2 is not None:
                infer_wav = run_cuda_graph(
                    self.resampler2,
                    "realtime-output-resample",
                    lambda audio: self.resampler2(audio),
                    infer_wav,
                )
            need_len = self.block_frame + self.sola_buffer_frame + self.sola_search_frame
            if infer_wav.shape[0] < need_len:
                infer_wav = F.pad(infer_wav, (0, need_len - infer_wav.shape[0]))
            elif infer_wav.shape[0] > need_len:
                infer_wav = infer_wav[:need_len]
        infer_ms = (time.perf_counter() - infer_started) * 1000.0
        # output noise reduction
        if self.cfg.O_noise_reduce and cur_fn == "vc" and not silence_bypass:
            self.output_buffer[: -self.block_frame] = self.output_buffer[
                self.block_frame :
            ].clone()
            self.output_buffer[-self.block_frame :] = infer_wav[-self.block_frame :]
            infer_wav = self.tg(
                infer_wav.unsqueeze(0), self.output_buffer.unsqueeze(0)
            ).squeeze(0)
        # volume envelop mixing (纯 GPU avg_pool1d，避免回调内 GPU↔CPU 同步与瞬态增益爆炸)
        mix = self.cfg.rms_mix_rate
        if singing is None and mix < 1 and cur_fn == "vc" and not silence_bypass:
            n_rms = infer_wav.shape[0]
            win = 4 * self.zc
            pad = 2 * self.zc
            # 沿用 40 ms 居中窗口，对话的增益约每 1 ms 估计一次。
            # 缩短擦音和元音交界处的插值区间，不增加音频前瞻。
            rms_hop = max(1, self.zc // 10) if speech > 0.0 else self.zc
            if use_ai_nr:
                s0 = self.skip_head * 160
                x1_16k = self.input_wav_res[s0 : s0 + self.return_length * 160].reshape(1, 1, -1)
                rms1 = torch.sqrt(
                    F.avg_pool1d(
                        x1_16k * x1_16k, kernel_size=640, stride=16 if speech > 0.0 else 160, padding=320,
                        count_include_pad=False,
                    )
                    + 1e-12
                )
            else:
                if self.cfg.I_noise_reduce:
                    input_wav = self.input_wav_denoise[self.extra_frame :]
                else:
                    input_wav = self.input_wav[self.extra_frame :]
                x1 = input_wav[:n_rms].reshape(1, 1, -1)
                rms1 = torch.sqrt(
                    F.avg_pool1d(
                        x1 * x1, kernel_size=win, stride=rms_hop, padding=pad,
                        count_include_pad=False,
                    )
                    + 1e-12
                )
            x2 = infer_wav.reshape(1, 1, -1)
            rms2 = torch.sqrt(
                F.avg_pool1d(
                    x2 * x2, kernel_size=win, stride=rms_hop, padding=pad,
                    count_include_pad=False,
                )
                + 1e-12
            )
            rms1 = F.interpolate(
                rms1, size=n_rms + 1, mode="linear", align_corners=True
            )[0, 0, :-1]
            rms2 = F.interpolate(
                rms2, size=n_rms + 1, mode="linear", align_corners=True
            )[0, 0, :-1]
            infer_wav = infer_wav * self._speech_envelope(rms1, rms2, mix, speech)
            if speech > 0. and mix > 0.:
                strength = speech * min(1., 5. * mix, 5. * (1. - mix))
                infer_wav = self._apply_speech_detail(infer_wav, strength)
        # 句尾持续气口柔化，保护短促的正常字词清辅音。
        if (
            cur_fn == "vc"
            and not silence_bypass
            and getattr(self, "f0_smooth", True)
            and getattr(self.rvc, "if_f0", 0) == 1
            and hasattr(self.rvc, "cache_pitchf")
        ):
            infer_wav = self._apply_breath_tamer(infer_wav, speech)
        # 锚定式能量一致 + 基频自适应 SOLA（零额外 GPU 同步，杜绝跨周期 10–20ms 跳变引发的叠词口胡/吞字）
        if silence_bypass or not getattr(self, "_sola_has_energy", True):
            sola_offset = int(self.sola_search_frame or 0) // 2
            self._sola_prev_offset = sola_offset
        else:
            sola_offset = self._compute_sola_offset(infer_wav)
        infer_wav = infer_wav[sola_offset:]
        overlap = infer_wav[:self.sola_buffer_frame]
        if speech > 0.0 and not silence_bypass and self.sola_buffer_frame > 0:
            overlap.copy_(self._mix_speech_overlap(overlap, sr_in, speech))
        else:
            overlap *= self.fade_in_window
            overlap += self.sola_buffer * self.fade_out_window
        self.sola_buffer[:] = infer_wav[
            self.block_frame : self.block_frame + self.sola_buffer_frame
        ]
        self._sola_has_energy = not silence_bypass
        # 单声道 1D 全链路后处理（相比双声道重复滤波减半 CPU 开销）
        # 保留本次已经合成的重叠区，交还时需要 64 个真实样本。只有输出环耗尽时
        # 才使用，正常播放不改拼接、效果或队列长度。短块至少保留 64 点用于接回。
        extra = 0
        if (cur_fn == "vc" and not silence_bypass and singing is None and not self.clarity_enabled
                and self._running and hasattr(self.fx_rack, "preview_post")):
            extra = min(self.sola_buffer_frame + 64, infer_wav.shape[0] - self.block_frame,
                        self.block_frame)
            if extra < 128:
                extra = 0
        audio = infer_wav[: self.block_frame + extra].detach().cpu().numpy().astype(np.float32, copy=False)
        y = audio[:self.block_frame]
        if cur_fn == "vc":
            sr_cur = max(1, int(getattr(self.cfg, "samplerate", 48000) or 48000))
            look_s = float(getattr(self, "lookahead_frame", 0) or 0) / float(sr_cur)
            prev_og = float(getattr(self, "_out_gate_gain", 1.0))
            if not is_silent_block:
                self._out_gate_hold = int((0.24 + look_s) * sr_cur)
                self._out_gate_gain = 1.0
                if prev_og < 0.999:
                    fade_n = min(y.shape[0], max(1, int(0.012 * sr_cur)))
                    y = y.copy()
                    y[:fade_n] *= np.linspace(prev_og, 1.0, fade_n, dtype=np.float32)
            else:
                self._out_gate_hold = max(0, int(self._out_gate_hold) - y.shape[0])
                if self._out_gate_hold == 0:
                    if prev_og > 1e-4:
                        fade_n = min(y.shape[0], max(1, int(0.045 * sr_cur)))
                        y = y.copy()
                        y[:fade_n] *= np.linspace(prev_og, 0.0, fade_n, dtype=np.float32)
                        y[fade_n:] = 0.0
                        self._out_gate_gain = 0.0
                    else:
                        y = np.zeros_like(y)
                        self._out_gate_gain = 0.0
        y = self._output_level(y)
        if singing is not None:
            y = singing.process(y)
        elif self.fx_rack is not None:
            _sr_post = max(8000, int(getattr(self.cfg, "samplerate", 48000) or 48000))
            y = self.fx_rack.process_post(y, sr=_sr_post)
            if extra > 64 and self._out_gate_gain >= 0.999:
                # 沿用本块末尾的高通状态。备用段不写回滤波器，也不接触原始麦克风。
                _, b, a, zi = self._hp_state
                tail, _ = lfilter(b, a, audio[self.block_frame:], zi=zi[0])
                tail = self.fx_rack.preview_post(tail.astype(np.float32) * self.output_gain, sr=_sr_post)
                if tail is not None:
                    self._output_preview = np.clip(tail, -0.99, 0.99)
        else:
            if getattr(self, "deesser", None) is not None and self.deesser.amount > 0.001:
                y = self.deesser.process(y)
            y = self._apply_eq(y)
            y = self._apply_voice_sim(y)
            y = self._apply_limiter(y)
        y = np.clip(y, -0.99, 0.99).astype(np.float32, copy=False)
        if singing is None and cur_fn == "vc" and self.clarity_enabled and SpeechClarity is not None:
            y = self._apply_clarity(raw_input, y)
            np.clip(y, -0.99, 0.99, out=y)
        else:
            self._clarity = None
        self._record_block_time(start_time, infer_ms)
        return y

    def _output_level(self, y):
        y = self._apply_dc_block(y)
        return y * self.output_gain if self.output_gain != 1.0 else y

    def _record_block_time(self, start_time, infer_ms):
        if self._running:
            elapsed = time.perf_counter() - start_time
            self.stat_infer = int(infer_ms)
            with self._lat_lock:
                self._lat_cb.append(elapsed * 1000.0)
                self._blocks_seen += 1
                self._lat_infer.append(infer_ms)


    def update_devices(self, hostapi_name=None, reinit=True):
        """获取设备列表（按指定音频接口 Host API 刷新输入/输出设备映射）。"""
        if self.stream is not None:
            self.stop_stream()
        self.stop_audition_playback()
        self._running = False
        self._asio_stream_settings = None
        self._io_devices = self._input_rate = None
        self.hostapis = []
        self.input_devices, self.output_devices = [], []
        self.input_devices_indices, self.output_devices_indices = [], []
        if reinit:
            if getattr(sd, "_initialized", 1) != 0:
                sd._terminate()
            sd._initialize()
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        self.hostapis = [api["name"] for api in hostapis]
        if _is_asio(hostapi_name):
            hostapi_name = next((h for h in self.hostapis if _is_asio(h)), None)
            if not hostapi_name:
                raise AudioDeviceError("未找到 ASIO 音频接口，请确认驱动和 PortAudio 的 ASIO 支持。")
        if hostapi_name and hostapi_name not in self.hostapis:
            raise AudioDeviceError("找不到上次的音频接口「%s」，请检查驱动或重新选择接口。" % hostapi_name)
        if not hostapis:
            return
        api = next((a for a in hostapis if a["name"] == hostapi_name), hostapis[0])
        # 使用本次枚举的全局编号，避免旧版 sounddevice 按名称跨接口搜索。
        for idx in api["devices"]:
            d = devices[idx]
            if d["max_input_channels"] > 0:
                self.input_devices.append(d["name"])
                self.input_devices_indices.append(idx)
            if d["max_output_channels"] > 0:
                self.output_devices.append(d["name"])
                self.output_devices_indices.append(idx)

    @staticmethod
    def _match_device(name, devices, indices, role):
        if not name or not name.strip():
            raise AudioDeviceError("尚未选择%s设备，请检查设备连接并重新选择。" % role)
        if name not in devices:
            raise AudioDeviceError("找不到原%s设备「%s」，请检查连接或重新选择。" % (role, name))
        if devices.count(name) != 1:
            raise AudioDeviceError("多个%s设备名为「%s」。请在系统声音面板中为设备设置不同名称。" % (role, name))
        return indices[devices.index(name)], name

    def set_devices(self, input_device, output_device):
        """设置输入/输出设备"""
        if _is_asio(self.cfg.sg_hostapi):
            self.cfg.sg_input_device = input_device
            self.cfg.sg_output_device = output_device
            idx, _, inputs, outputs = self._asio_route()
            self._log(
                "ASIO 全双工设备 %s:%s · 输入 %d · 输出 %s",
                idx, input_device, inputs[0] + 1, "/".join(str(i + 1) for i in outputs),
            )
            # 开流时显式指定双向设备 ID，不改监听或其他音频模块的默认设备。
            return
        in_idx, in_name = self._match_device(
            input_device, self.input_devices, self.input_devices_indices, "输入"
        )
        out_idx, out_name = self._match_device(
            output_device, self.output_devices, self.output_devices_indices, "输出"
        )
        self.cfg.sg_input_device = in_name
        self.cfg.sg_output_device = out_name
        self._io_devices = (in_idx, out_idx)
        self._input_rate = self._default_rate(sd.query_devices(device=in_idx))
        self._log("输入设备：%s:%s", in_idx, in_name)
        self._log("输出设备：%s:%s", out_idx, out_name)


    def _asio_route(self):
        """ASIO 只能在同一台全双工设备上选择输入和输出，禁止名称前缀回退。"""
        name = self.cfg.sg_input_device
        if not name or name != self.cfg.sg_output_device:
            raise ValueError("ASIO 的输入和输出必须选择同一台全双工设备。")
        devices = sd.query_devices()
        matches = [
            i for api in sd.query_hostapis() if _is_asio(api["name"])
            for i in api["devices"] if devices[i]["name"] == name
        ]
        if len(matches) != 1:
            raise ValueError("ASIO 设备未连接或有重名，请刷新后重新选择：%s" % name)
        idx = matches[0]
        info = devices[idx]
        n_in, n_out = int(info["max_input_channels"]), int(info["max_output_channels"])
        if min(n_in, n_out) < 1:
            raise ValueError("ASIO 设备不支持全双工输入和输出：%s" % name)
        i, o = self.cfg.asio_input_channel, self.cfg.asio_output_channel
        stereo = self.cfg.asio_output_stereo
        if type(i) is not int or not 0 <= i < n_in:
            raise ValueError("ASIO 输入通道超出设备范围（共 %d 路）" % n_in)
        if type(stereo) is not bool:
            raise ValueError("ASIO 输出模式必须选择单声道或立体声。")
        width = 2 if stereo and n_out > 1 else 1
        if type(o) is not int or not 0 <= o <= n_out - width:
            raise ValueError("ASIO 输出通道超出设备范围（共 %d 路，需要连续 %d 路）" % (n_out, width))
        return idx, info, [i], list(range(o, o + width))

    def _asio_options(self, sr):
        """由选择器生成通道数，避免 PortAudio 按不匹配的长度读取选择器数组。"""
        if not hasattr(sd, "AsioSettings"):
            raise RuntimeError("当前 sounddevice 不支持 ASIO 通道选择，请更新 sounddevice。")
        if not math.isfinite(sr) or sr < 8000 or sr != int(sr):
            raise ValueError("ASIO 采样率无效。")
        idx, _, inputs, outputs = self._asio_route()
        key = (idx, self.cfg.sg_input_device, sr, tuple(inputs), tuple(outputs))
        if self._asio_stream_settings is not None and self._asio_stream_settings[0] == key:
            return self._asio_stream_settings[1]
        settings = tuple(sd.AsioSettings(channel_selectors=ch) for ch in (inputs, outputs))
        channels = (len(inputs), len(outputs))
        for side, check in enumerate((sd.check_input_settings, sd.check_output_settings)):
            try:
                check(device=idx, channels=channels[side], samplerate=int(sr),
                      dtype="float32", extra_settings=settings[side])
            except Exception as exc:
                if not invalid_sample_rate(exc) and not isinstance(exc, ValueError):
                    raise RuntimeError("ASIO 通道检查失败，请检查驱动是否被占用：%s" % exc) from exc
                self._log("ASIO %s %d Hz 检查失败：%s", ("输入", "输出")[side], sr, exc)
                return None
        options = dict(device=(idx, idx), channels=channels,
                       samplerate=int(sr), dtype="float32", extra_settings=settings)
        # 保持两个 CFFI 选择器存活，开流严格复用检查过的设备、通道和采样率。
        self._asio_stream_settings = (key, options)
        return options

    @staticmethod
    def _default_rate(info):
        try:
            sr = float(info.get("default_samplerate") or 0)
        except (TypeError, ValueError):
            return None
        return int(sr) if math.isfinite(sr) and sr >= 8000 else None

    def get_device_samplerate(self):
        if _is_asio(self.cfg.sg_hostapi):
            _, info, _, _ = self._asio_route()
            sr = float(info.get("default_samplerate") or 0)
            if not math.isfinite(sr) or sr < 8000 or not sr.is_integer():
                raise ValueError("ASIO 设备未提供有效采样率，请先在驱动控制面板设置采样率。")
            return int(sr)
        return self._default_rate(sd.query_devices(device=self._io_devices[1])) or self._input_rate or 48000


    def get_device_channels(self):
        if _is_asio(self.cfg.sg_hostapi):
            _, _, inputs, outputs = self._asio_route()
            return len(inputs), len(outputs)
        in_max = max(1, int(sd.query_devices(device=self._io_devices[0])["max_input_channels"]))
        out_max = max(1, int(sd.query_devices(device=self._io_devices[1])["max_output_channels"]))
        return (min(in_max, 2), min(out_max, 2))

    def _channel_candidates(self, preferred=None):
        """生成按优先级去重的 (输入声道, 输出声道) 候选列表，兼容 7.1/5.1 环绕耳机与多通道声卡。"""
        try:
            in_max = max(1, int(sd.query_devices(device=self._io_devices[0])["max_input_channels"]))
        except Exception:
            in_max = 2
        try:
            out_max = max(1, int(sd.query_devices(device=self._io_devices[1])["max_output_channels"]))
        except Exception:
            out_max = 2
        raw = []
        if preferred is not None:
            if isinstance(preferred, (tuple, list)) and len(preferred) == 2:
                raw.append((int(preferred[0]), int(preferred[1])))
            elif isinstance(preferred, int) and preferred >= 1:
                raw.append((preferred, preferred))
        raw.extend([
            (min(in_max, 2), min(out_max, 2)),
            (min(in_max, 2), out_max),
            (in_max, min(out_max, 2)),
            (in_max, out_max),
            (min(in_max, out_max, 2), min(in_max, out_max, 2)),
            (1, 1),
        ])
        out = []
        for ic, oc in raw:
            pair = (max(1, min(ic, in_max)), max(1, min(oc, out_max)))
            if pair not in out:
                out.append(pair)
        return out

    def _pick_channels_for_sr(self, sr, extra_settings=None):
        """按候选声道对检测设备在指定采样率下的可用性，避免 7.1 输出设备被立体声检测误判。"""
        if _is_asio(self.cfg.sg_hostapi):
            options = self._asio_options(sr)
            return options["channels"] if options is not None else None
        for ic, oc in self._channel_candidates():
            role = "输入"
            try:
                sd.check_input_settings(
                    device=self._io_devices[0], channels=ic,
                    samplerate=int(sr), dtype="float32", extra_settings=extra_settings,
                )
                role = "输出"
                sd.check_output_settings(
                    device=self._io_devices[1], channels=oc,
                    samplerate=int(sr), dtype="float32", extra_settings=extra_settings,
                )
                return (ic, oc)
            except Exception as exc:
                code = device_error_code(exc)
                if code in (-9996, -9985):
                    raise AudioDeviceError("%s设备已失效或被占用，请检查连接和独占设置。" % role) from exc
                if code not in (-9998, -9997, -9994) and not isinstance(exc, ValueError):
                    raise
                # 后续单声道探测的 -9998 不应掩盖前面有效声道组合的采样率错误。
                if code is not None and not invalid_sample_rate(self._probe_error):
                    self._probe_error = exc.with_traceback(None)
        return None

    def _open_asio_for_rates(self, preferred, default):
        last_error = None
        for sr in asio_rates(preferred, default):
            if sr % 100 or self._pick_channels_for_sr(sr) is None:
                continue
            try:
                opened = self._open_audio_stream(sr, 0)
            except RuntimeError as exc:
                if not invalid_sample_rate(exc):
                    raise
                last_error = exc
                continue
            if sr != preferred:
                self._log("ASIO 驱动拒绝 %d Hz，已在同一设备上以 %d Hz 开流", preferred, sr)
            return opened
        raise RuntimeError("ASIO 驱动不接受所选采样率，请检查驱动控制面板。") from last_error

    def _open_audio_stream(self, sr, io_frame, extra_settings=None):
        """按候选声道对与低延迟/默认延迟回退打开 PortAudio 流，解决 7.1/5.1 设备 -9998 报错。"""
        if _is_asio(self.cfg.sg_hostapi):
            options = self._asio_options(sr)
            if options is None:
                raise ValueError("ASIO 设备不支持所选通道和采样率。")
            try:
                # 由驱动选择硬件缓冲帧数，推理块和 10 ms 时间网格保持独立。
                stream = sd.Stream(callback=self.audio_callback, blocksize=0, latency="low", **options)
            except Exception as exc:
                self._asio_stream_settings = None
                raise RuntimeError(
                    "ASIO 全双工开流失败（%s，%d Hz），请检查通道、驱动采样率和设备占用：%s"
                    % (self.cfg.sg_input_device, sr, exc)
                ) from exc
            if not math.isfinite(stream.samplerate) or round(stream.samplerate) != sr:
                stream.close()
                self._asio_stream_settings = None
                raise RuntimeError("ASIO 驱动返回的采样率与请求值不一致，请在驱动控制面板调整采样率。")
            return stream, options["channels"]
        if self._io_devices is None:
            raise AudioDeviceError("请先选择输入和输出设备，再启动变声。")
        cands = self._channel_candidates(preferred=getattr(self.cfg, "channels", None))
        last_exc = None
        for ic, oc in cands:
            for lat in ("low", None):
                kwargs = {
                    "device": self._io_devices,
                    "callback": self.audio_callback,
                    "blocksize": io_frame,
                    "samplerate": sr,
                    "channels": (ic, oc),
                    "dtype": "float32",
                    "extra_settings": extra_settings,
                }
                if lat is not None:
                    kwargs["latency"] = lat
                try:
                    return sd.Stream(**kwargs), (ic, oc)
                except Exception as exc:  # noqa: BLE001
                    if device_error_code(exc) not in (-9998, -9999, -9984):
                        raise
                    last_exc = exc
        raise last_exc or RuntimeError("无法打开音频流")

