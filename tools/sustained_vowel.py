"""实时长元音的有界状态。仅分析已收到的单声道输入，不持有录音或模型特征。"""
import math

import numpy as np
import torch


class SustainedVowel:
    """保守识别持续的闭前元音。频带能量仅作门控，不用于重建声音。"""

    _BANDS = (65, 485, 810, 1250, 1650, 2070, 2540, 3190, 4210, 5200, 6800)
    _RAMP_START = .68
    _RAMP_END = 1.12
    PITCH_RATIOS = (1.125, 1.25, 1.375)

    def __init__(self):
        self._frame = None
        self._reference = None
        self._block_seconds = 0.
        self.seconds = 0.
        self.ratio = 1.

    def observe(self, audio, sr):
        # 长块分段检查，防止只看最后几十毫秒就对整个音节应用保护。
        self._block_seconds = len(audio) / sr
        parts = max(1, math.ceil(self._block_seconds / .08))
        chunks = (audio,) if parts == 1 else np.array_split(audio, parts)
        for x in chunks:
            n = len(x)
            if self._frame != (sr, n):
                self._frame = sr, n
                self._window = np.hanning(n)
                self._bins = np.rint(np.asarray(self._BANDS) * n / sr).astype(np.intp)
            power = np.abs(np.fft.rfft(x * self._window)) ** 2
            bands = np.add.reduceat(power, self._bins)[:-1]
            energy = float(bands.sum())
            # Hann 窗的均方增益为 3/8，单边功率谱再乘 1/2。
            if not math.isfinite(energy) or energy < (.003 * n) ** 2 * 3 / 16:
                self._reference = None
                self.seconds = 0.
                continue
            bands /= energy
            mid = bands[2] + bands[3]
            high = sum(bands[4:7])
            # 闭前元音在低频和较高的第二共振峰之间有一段明显低谷。
            # 还要比对 485–810 Hz 一带，避免把「乌」「喔」的弱泛音当成 /i/。
            if (bands[0] <= .245 or bands[2] >= .008 or mid >= .045
                    or high <= max(.0016, .15 * bands[1], 2. * mid)):
                self._reference = None
                self.seconds = 0.
                continue
            shape = np.maximum(-36., 10 * np.log10(bands + 1.e-7))
            if self._reference is None or np.mean((shape - self._reference) ** 2) > 7.8 ** 2:
                self._reference = shape
                self.seconds = 0.
            else:
                self._reference += .06 * (shape - self._reference)
            self.seconds = min(self._RAMP_END, self.seconds + n / sr)

    def content(self, source, skip_head):
        """只淡出 HuBERT 副本的远端历史。最近一秒、前瞻及供 RMVPE 使用的原始窗不动。"""
        end = (skip_head - 100) * 160
        if self.seconds <= self._RAMP_START or end <= 0:
            return source
        weight = (self.seconds - self._RAMP_START) / (self._RAMP_END - self._RAMP_START)
        fade = min(end, 1280)
        out = source.clone()
        out[:end - fade].mul_(1. - weight)
        out[end - fade:end].mul_(torch.linspace(1. - weight, 1., fade, dtype=out.dtype, device=out.device))
        return out

    def follow_pitch(self, hz, semitones):
        """依据已有的 CPU 音高估计选择解码时间尺度。连续音高仍走原来的通道。"""
        high = False
        if self.seconds >= max(.12, self._block_seconds - 1.e-6) and hz.size:
            target = float(np.median(hz)) * 2. ** (semitones / 12.)
            # 临界音高用回差避免颤音反复切换。三个离散步长限制重采样核的数量。
            high = target > (640. if self.ratio > 1. else 665.)
        # 大分块在换字时及时退出，防止把上个元音的处理带到后面数百毫秒。
        step = .125 * max(1, min(3, round(self._block_seconds / .06)))
        if high:
            self.ratio = min(self.PITCH_RATIOS[-1], self.ratio + step)
        else:
            self.ratio = max(1., self.ratio - step)
