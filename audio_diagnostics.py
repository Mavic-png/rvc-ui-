#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RVC Studio 音质诊断（只采集统计，不修改音频）。

在音频回调里调用 feed()，只做轻量的峰值/RMS/削波/静音/F0 统计。
界面通过 snapshot() 读取，不持有回调线程锁。
"""
import json
import math
import os
import threading
import time

import numpy as np


def _to_mono_1d(arr):
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim >= 2:
        a = a[:, 0]
    a = a.reshape(-1)
    if a.size and not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a


class AudioDiagnostics:
    def __init__(self, sample_rate=48000):
        self.sample_rate = max(1, int(sample_rate))
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._recording = False
            self.blocks = 0
            self.in_blocks = 0
            self.out_blocks = 0
            self.in_samples = 0
            self.out_samples = 0
            self.in_sq_sum = 0.0
            self.out_sq_sum = 0.0
            self.in_clip = 0
            self.out_clip = 0
            self.in_silent_blocks = 0
            self.out_silent_blocks = 0
            self.in_peak = 0.0
            self.out_peak = 0.0
            self.in_rms_last = 0.0
            self.out_rms_last = 0.0
            self.f0_valid = 0
            self.f0_total = 0
            self.f0_values = []
            self._rec_started = 0.0
            self._rec_max_seconds = 60.0
            self._rec_in = []
            self._rec_out = []
            self._rec_frames = 0

    # ---------- 回调侧 ----------
    def feed(self, indata, outdata, f0=None):
        try:
            inp = _to_mono_1d(indata)
            out = _to_mono_1d(outdata)
        except Exception:
            return
        if inp.size == 0 and out.size == 0 and f0 is None:
            return
        ip = ir = in_sq = 0.0
        in_cl = 0
        if inp.size:
            inp64 = inp.astype(np.float64)
            abs_in = np.abs(inp64)
            ip = float(np.max(abs_in))
            in_sq = float(np.sum(inp64 * inp64))
            ir = math.sqrt(in_sq / inp.size)
            in_cl = int(np.count_nonzero(abs_in >= 0.999))
        op = orms = out_sq = 0.0
        out_cl = 0
        if out.size:
            out64 = out.astype(np.float64)
            abs_out = np.abs(out64)
            op = float(np.max(abs_out))
            out_sq = float(np.sum(out64 * out64))
            orms = math.sqrt(out_sq / out.size)
            out_cl = int(np.count_nonzero(abs_out >= 0.999))
        f0_total_add = 0
        f0_valid_add = 0
        f0_head = ()
        if f0 is not None:
            try:
                vals = np.asarray(f0, dtype=np.float32).reshape(-1)
            except Exception:
                vals = np.array([], dtype=np.float32)
            if vals.size:
                f0_total_add = int(vals.size)
                valid = vals[np.isfinite(vals) & (vals > 0)]
                f0_valid_add = int(valid.size)
                if valid.size:
                    f0_head = tuple(float(v) for v in valid[:64])

        with self._lock:
            if inp.size:
                self.in_peak = max(self.in_peak, ip)
                self.in_rms_last = ir
                self.in_clip += in_cl
                self.in_samples += inp.size
                self.in_sq_sum += in_sq
                self.in_blocks += 1
                if ir < 1e-4:
                    self.in_silent_blocks += 1
            if out.size:
                self.out_peak = max(self.out_peak, op)
                self.out_rms_last = orms
                self.out_clip += out_cl
                self.out_samples += out.size
                self.out_sq_sum += out_sq
                self.out_blocks += 1
                if orms < 1e-4:
                    self.out_silent_blocks += 1
            if inp.size or out.size:
                self.blocks += 1
            if f0_total_add:
                self.f0_total += f0_total_add
                self.f0_valid += f0_valid_add
                if f0_head:
                    self.f0_values.extend(f0_head)
                    if len(self.f0_values) > 2000:
                        del self.f0_values[: len(self.f0_values) - 2000]
            if self._recording and inp.size and out.size:
                elapsed = time.monotonic() - self._rec_started
                if elapsed > self._rec_max_seconds:
                    self._recording = False
                else:
                    self._rec_in.append(inp.copy())
                    self._rec_out.append(out.copy())
                    self._rec_frames += min(inp.size, out.size)

    # ---------- 界面侧 ----------
    def snapshot(self):
        with self._lock:
            blocks = self.blocks
            in_blocks = self.in_blocks
            out_blocks = self.out_blocks
            in_samples = self.in_samples
            out_samples = self.out_samples
            in_sq_sum = self.in_sq_sum
            out_sq_sum = self.out_sq_sum
            in_clip = self.in_clip
            out_clip = self.out_clip
            in_silent_blocks = self.in_silent_blocks
            out_silent_blocks = self.out_silent_blocks
            in_peak = self.in_peak
            out_peak = self.out_peak
            in_rms_last = self.in_rms_last
            out_rms_last = self.out_rms_last
            f0_valid = self.f0_valid
            f0_total = self.f0_total
            f0 = list(self.f0_values)
            recording = bool(self._recording)
            rec_frames = self._rec_frames

        in_clip_rate = (in_clip / in_samples) if in_samples else 0.0
        out_clip_rate = (out_clip / out_samples) if out_samples else 0.0
        in_rms_avg = (math.sqrt(in_sq_sum / in_samples) if in_samples else 0.0)
        out_rms_avg = (math.sqrt(out_sq_sum / out_samples) if out_samples else 0.0)
        f0_ratio = (f0_valid / f0_total) if f0_total else 0.0
        if len(f0) > 500:
            n_f0 = len(f0)
            f0 = [f0[int(round(i * (n_f0 - 1) / 499.0))] for i in range(500)]
        return {
            "blocks": blocks,
            "in_peak": round(in_peak, 4),
            "in_rms": round(in_rms_avg, 4),
            "in_rms_last": round(in_rms_last, 4),
            "out_peak": round(out_peak, 4),
            "out_rms": round(out_rms_avg, 4),
            "out_rms_last": round(out_rms_last, 4),
            "in_clip": in_clip,
            "out_clip": out_clip,
            "in_clip_rate": round(in_clip_rate, 6),
            "out_clip_rate": round(out_clip_rate, 6),
            "in_silence_ratio": round(
                in_silent_blocks / in_blocks if in_blocks else 0.0, 4),
            "out_silence_ratio": round(
                out_silent_blocks / out_blocks if out_blocks else 0.0, 4),
            "f0_valid_ratio": round(f0_ratio, 4),
            "f0_frames": f0_total,
            "f0_curve": [round(v, 2) for v in f0],
            "recording": recording,
            "record_seconds": round(rec_frames / max(1, self.sample_rate), 2),
        }

    def report(self, extra=None):
        data = self.snapshot()
        data["sample_rate"] = self.sample_rate
        data["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        data["extra"] = extra or {}
        return data

    def export_report(self, path, extra=None):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.report(extra), f, ensure_ascii=False, indent=2, allow_nan=False)
            os.replace(tmp, path)
        except Exception:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            raise

    # ---------- 录制 ----------
    def start_recording(self, max_seconds=60.0):
        with self._lock:
            self.reset()
            self._rec_started = time.monotonic()
            self._rec_max_seconds = float(max_seconds)
            self._recording = True

    def stop_recording(self):
        with self._lock:
            self._recording = False
            return list(self._rec_in), list(self._rec_out)

    def save_recording(self, path):
        with self._lock:
            inp = list(self._rec_in)
            out = list(self._rec_out)
        if not inp or not out:
            return False
        n = min(sum(x.size for x in inp), sum(x.size for x in out))
        if n <= 0:
            return False
        a = np.concatenate(inp)[:n]
        b = np.concatenate(out)[:n]
        stereo = np.stack([a, b], axis=1)
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = np.clip(stereo, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            from scipy.io import wavfile
            wavfile.write(path, self.sample_rate, pcm)
            return True
        except Exception:
            import wave
            try:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sample_rate)
                    wf.writeframes(pcm.tobytes())
                return True
            except Exception:
                return False
