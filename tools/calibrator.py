# -*- coding: utf-8 -*-
"""RVC Studio 声线校准引擎：零额外依赖，复用 RMVPE + HuBERT + FastRVC 实现秒级参数推荐。

支持两种校准模式：
1. 参考音频精准对比模式：提取参考原声与用户说话的 RMVPE 基频、Voiced MFCC/LTAS 声道包络、
   共振峰质心、高频斜率与齿音尖峰，GPU 批量搜索最优 (pitch, formant, index_rate, deess, eq_high)。
2. 无参考自探测模式：测量麦克风底噪/响度，并在多档半音上实测模型输出谐波比 (HNR)、
   F0 跟踪稳定度与频谱健康度，自动定位甜区并生成 3 组可即时 AB 试听的成品方案。
"""
import hashlib
import io
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal as sp_signal
from torchaudio.transforms import Resample

from tools.audio_backend import asio_rates, invalid_sample_rate, sd

TARGET_SR = 16000
MAX_CALIB_SEC = 7.0
MAX_REF_SEC = 12.0


class CalibrationStore:
    """按安装目录隔离干声，按模型绝对路径隔离参考记录。读取时不创建目录或回退到备份。"""

    def __init__(self, install_dir, model_path, cache_root=None):
        def key(path):
            normalized = os.path.normcase(os.path.abspath(path))
            return hashlib.sha256(os.fsencode(normalized)).hexdigest()

        if cache_root is None:
            cache_root = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
        self.directory = Path(cache_root) / "RVC Studio" / "Calibration" / key(install_dir)
        self.dry_path = self.directory / "dry.wav"
        self.reference_path = self.directory / (key(model_path) + ".txt")

    @staticmethod
    def _replace(path, data):
        # 仅写一个已知临时文件。取消保留时也能清除上次异常退出留下的内容。
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_name(path.name + ".tmp")
        tmp.unlink(missing_ok=True)
        try:
            with tmp.open("xb") as stream:
                stream.write(data)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def _clear(path):
        for suffix in ("", ".tmp", ".bak"):
            path.with_name(path.name + suffix).unlink(missing_ok=True)

    def clear_dry(self):
        self._clear(self.dry_path)

    def save_dry(self, wav, sr):
        sr = int(sr)
        samples = np.asarray(wav, dtype=np.float32)
        if not 8000 <= sr <= 384000 or samples.ndim != 1 or not samples.size:
            raise ValueError("无效的校准干声")
        if samples.size > sr * MAX_CALIB_SEC:
            samples = select_best_speech_window(samples, sr)
        if not np.isfinite(samples).all():
            raise ValueError("校准干声包含无效采样")
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="FLOAT")
        self._replace(self.dry_path, buf.getvalue())

    def load_dry(self):
        if not self.dry_path.is_file():
            return None
        with sf.SoundFile(str(self.dry_path)) as stream:
            sr = stream.samplerate
            if (stream.format != "WAV" or stream.channels != 1 or not 8000 <= sr <= 384000
                    or not 0 < stream.frames <= sr * MAX_CALIB_SEC):
                raise ValueError("本地干声格式无效")
            samples = stream.read(dtype="float32")
        if not np.isfinite(samples).all():
            raise ValueError("本地干声包含无效采样")
        return samples, sr

    def save_reference(self, path):
        if not path:
            self._clear(self.reference_path)
            return
        self._replace(self.reference_path, os.path.abspath(path).encode("utf-8"))

    def load_reference(self):
        if not self.reference_path.is_file():
            return ""
        path = self.reference_path.read_text(encoding="utf-8")
        if not os.path.isabs(path) or "\x00" in path:
            raise ValueError("参考路径记录无效")
        return path


def _resample_np(wav, src_sr, dst_sr):
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0 or int(src_sr) == int(dst_sr) or src_sr <= 0 or dst_sr <= 0:
        return arr
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    # 覆盖 44.1kHz <-> 48k/40k/32k/16kHz（最大约简比 441）走抗混叠多相 sinc 重采样
    if up <= 512 and down <= 512:
        return sp_signal.resample_poly(arr, up, down).astype(np.float32, copy=False)
    n_new = max(1, int(round(arr.size * float(dst_sr) / float(src_sr))))
    return np.interp(
        np.linspace(0.0, float(arr.size - 1), n_new, dtype=np.float64),
        np.arange(arr.size, dtype=np.float64),
        arr,
    ).astype(np.float32)


def load_audio_mono(path, target_sr=48000, rvc_dir=""):
    """读取任意常见音频/视频文件为单声道 float32（优先 soundfile，回退内置 ffmpeg）。"""
    path = (path or "").strip()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("音频文件不存在: %s" % path)
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1, dtype=np.float32)
        return _resample_np(mono, sr, target_sr), int(target_sr)
    except Exception:
        pass
    ffmpeg_bins = []
    if rvc_dir:
        cand = os.path.join(rvc_dir, "ffmpeg.exe")
        if os.path.isfile(cand):
            ffmpeg_bins.append(cand)
    ffmpeg_bins.append("ffmpeg")
    last_err = None
    for exe in ffmpeg_bins:
        try:
            cmd = [
                exe, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", path, "-ac", "1", "-ar", str(int(target_sr)),
                "-f", "f32le", "pipe:1",
            ]
            flags = 0x08000000 if os.name == "nt" else 0
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags, timeout=30)
            if p.returncode == 0 and p.stdout:
                mono = np.frombuffer(p.stdout, dtype=np.float32).copy()
                if mono.size > 0:
                    return mono, int(target_sr)
            last_err = p.stderr.decode("utf-8", errors="replace").strip()
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError("无法解码音频文件（支持 WAV/FLAC/MP3/OGG/M4A）：%s" % (last_err or path))


def save_offline_wav(directory, stem, samples, sr, subtype, reserved):
    """先写完整 WAV，再以不覆盖已有文件的方式发布。reserved 包含本批输入和已用路径。"""
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as tmp:
        temp_path = tmp.name
    try:
        sf.write(temp_path, samples, int(sr), format="WAV", subtype=subtype)
        seq = 1
        while True:
            suffix = "" if seq == 1 else "_%d" % seq
            path = os.path.join(directory, stem + suffix + ".wav")
            key = os.path.normcase(os.path.abspath(path))
            seq += 1
            if key in reserved or os.path.lexists(path):
                continue
            try:
                # 即使检查后有另一个任务抢先写入，也不会替换它的文件。
                if os.name == "nt":
                    os.rename(temp_path, path)
                    temp_path = None
                else:
                    os.link(temp_path, path)
            except FileExistsError:
                continue
            reserved.add(key)
            return path
    finally:
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)


def offline_previews(in_wav, in_sr, out_wav, tgt_sr):
    """只重采样前 25 秒，额外保留 10 ms 滤波上下文，避免试听结束处产生边界伪影。"""
    limit = int(tgt_sr) * 25
    prefix = in_wav[:int(in_sr) * 25 + int(in_sr) // 100]
    # 同采样率时 _resample_np 返回输入视图，原声和成品都需要独立的存储。
    return _resample_np(prefix, in_sr, tgt_sr)[:limit].copy(), out_wav[:limit].copy()


def select_best_speech_window(wav, sr, max_sec=MAX_CALIB_SEC):
    """从长音频中自动切出人声最充沛、无首尾长静音的连续片段。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    frame = max(1, int(sr * 0.02))
    n_f = arr.size // frame
    if n_f <= 4:
        return arr
    rms = np.sqrt(np.mean(arr[: n_f * frame].reshape(n_f, frame) ** 2, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    thr = max(peak_rms * 0.14, 1e-4)
    active = np.where(rms >= thr)[0]
    if active.size == 0:
        return arr[: int(sr * max_sec)]
    pad_f = int(0.18 / 0.02)
    s0 = max(0, int(active[0]) - pad_f)
    e0 = min(n_f, int(active[-1]) + 1 + pad_f)
    max_f = int(max_sec / 0.02)
    if (e0 - s0) <= max_f:
        return arr[s0 * frame : e0 * frame].copy()
    # 滑动窗口向量化挑出有效语音能量最高的连续窗口
    energy = (rms >= thr).astype(np.float32) * rms
    csum = np.concatenate(([0.0], np.cumsum(energy)))
    end = max(s0 + 1, e0 - max_f + 1)
    win_sums = csum[s0 + max_f : end + max_f] - csum[s0:end]
    best_s = s0 + int(np.argmax(win_sums))
    return arr[best_s * frame : (best_s + max_f) * frame].copy()


def _resolve_input_candidates(hostapi_name="", device_name=""):
    devs = sd.query_devices()
    apis = sd.query_hostapis()
    target = (device_name or "").strip()
    h_pref = (hostapi_name or "").strip().upper()
    asio = h_pref == "ASIO"
    host_map = {}
    for api in apis:
        aname = api.get("name", "").strip().upper()
        for di in api.get("devices", []):
            host_map[di] = aname
    for i, dev in enumerate(devs):
        host_idx = dev.get("hostapi", -1)
        if isinstance(host_idx, int) and 0 <= host_idx < len(apis):
            host_map[i] = apis[host_idx]["name"].strip().upper()
    cands = []
    seen = set()

    def _add(idx):
        if not isinstance(idx, int) or idx < 0 or idx >= len(devs) or idx in seen:
            return
        d = devs[idx]
        if (host_map.get(idx) == "ASIO") != asio or d.get("max_input_channels", 0) <= 0:
            return
        seen.add(idx)
        cands.append((idx, d["name"], int(d.get("default_samplerate", 48000) or 48000)))

    if asio:
        # 不对 ASIO 做前缀匹配、系统默认或其他麦克风回退。
        for i, dev in enumerate(devs):
            if target and dev["name"].strip() == target:
                _add(i)
        if len(cands) != 1:
            raise RuntimeError("ASIO 输入设备不可用或存在同名驱动，请在音频设备页重新选择")
        return cands
    if target:
        for exact in (True, False):
            for match_api in (True, False):
                for i, d in enumerate(devs):
                    if d.get("max_input_channels", 0) <= 0:
                        continue
                    if match_api and h_pref and h_pref not in host_map.get(i, ""):
                        continue
                    dn = d["name"]
                    if (dn == target) if exact else (dn.startswith(target) or target.startswith(dn)):
                        _add(i)
    try:
        di = sd.default.device[0]
        if isinstance(di, int):
            _add(di)
    except Exception:
        pass
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) > 0:
            _add(i)
    return cands


def record_mic_clip(duration_sec=5.0, hostapi_name="", device_name="", on_level=None,
                    stop_event=None, asio_input_channel=None):
    """直接从指定输入麦克风录制单声道干声（即使变声引擎未启动也能录），返回 (audio_f32, sr)。"""
    cands = _resolve_input_candidates(hostapi_name, device_name)
    if not cands:
        raise RuntimeError("未找到可用的麦克风输入设备")
    asio = (hostapi_name or "").strip().upper() == "ASIO"
    last_exc = None
    for dev_idx, dev_name, dev_sr in cands[:4]:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("录音已取消")
        info = sd.query_devices(dev_idx)
        max_in = int(info.get("max_input_channels", 0))
        # 重新枚举或热插拔时，旧索引可能已经指向另一种接口的同名设备。
        api_idx = info.get("hostapi")
        if api_idx is not None:
            apis = sd.query_hostapis()
            if (not 0 <= api_idx < len(apis)
                    or (apis[api_idx]["name"].strip().upper() == "ASIO") != asio):
                raise RuntimeError("录音接口已变化，请刷新并重新选择输入设备")
        stream_options = {}
        if asio:
            if info["name"] != dev_name or max_in <= 0:
                raise RuntimeError("ASIO 输入设备已变化，请重新选择驱动")
            if type(asio_input_channel) is not int or not 0 <= asio_input_channel < max_in:
                raise RuntimeError("ASIO 输入通道不可用，请选择 1 到 %d 之间的通道" % max_in)
            if not hasattr(sd, "AsioSettings"):
                raise RuntimeError("当前音频库不支持 ASIO 通道选择")
            # ASIO 的选择器长度必须等于 channels。保留设置对象直到流关闭。
            stream_options["extra_settings"] = sd.AsioSettings(channel_selectors=[asio_input_channel])
            ch_list = [1]
        else:
            ch_list = []
            for c in (1, min(2, max_in), max_in):
                if 1 <= c <= max_in and c not in ch_list:
                    ch_list.append(c)
        for nch in ch_list:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("录音已取消")
            chunks = []
            latest_rms = [0.0]

            def _cb(indata, frames, _ti, _status):
                arr = np.asarray(indata, dtype=np.float32)
                mono = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr[:, : min(2, arr.shape[1])], axis=1)
                chunks.append(mono.copy())
                latest_rms[0] = float(np.sqrt(np.mean(mono * mono) + 1e-12))

            try:
                # 仅重试 PortAudio 开流时的采样率错误。开始采集后不得重放或拼接其他采样率。
                rates = asio_rates(dev_sr, info.get("default_samplerate") or dev_sr) if asio else (dev_sr,)
                for rate in rates:
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("录音已取消")
                    try:
                        stream = sd.InputStream(
                            device=dev_idx, samplerate=rate, channels=nch,
                            dtype="float32", blocksize=0 if asio else max(256, int(rate // 50)),
                            callback=_cb, **stream_options,
                        )
                        break
                    except Exception as exc:
                        if not asio or rate == rates[-1] or not invalid_sample_rate(exc):
                            raise
                with stream:
                    t0 = time.perf_counter()
                    while (time.perf_counter() - t0) < float(duration_sec):
                        if stop_event is not None and stop_event.is_set():
                            break
                        if on_level is not None:
                            on_level(latest_rms[0], time.perf_counter() - t0)
                        time.sleep(0.03)
                if chunks:
                    return np.concatenate(chunks).astype(np.float32, copy=False), int(rate)
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("录音时间过短，未采集到音频")
            except Exception as exc:
                if stop_event is not None and stop_event.is_set():
                    raise
                last_exc = exc
                continue
    if asio:
        raise RuntimeError("ASIO 输入录音失败，请检查驱动占用及通道设置（%s）" % (last_exc or "未收到音频"))
    raise RuntimeError("麦克风录音失败：%s" % (last_exc or "无法打开输入流"))


def analyze_mic_levels(wav, sr):
    """分析原始麦克风录音的底噪、说话响度与信噪比，计算推荐 threhold 与 input_gain。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    frame = max(1, int(sr * 0.02))
    n_f = arr.size // frame
    if n_f < 10:
        return {
            "noise_floor_db": -60.0, "speech_rms_db": -20.0, "speech_peak_db": -8.0,
            "snr_db": 40.0, "threhold": -55, "input_gain": 100, "has_speech": False,
        }
    rms = np.sqrt(np.mean(arr[: n_f * frame].reshape(n_f, frame) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    noise_db = float(np.percentile(db, 15))
    peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(arr))), 1e-6)))
    active_mask = db > max(noise_db + 8.0, -48.0)
    has_speech = int(np.sum(active_mask)) >= max(12, int(0.25 / 0.02))
    speech_db = float(np.median(db[active_mask])) if has_speech else float(np.percentile(db, 90))
    snr_db = max(0.0, speech_db - noise_db)
    if noise_db <= -62.0:
        rec_thr = -60
    else:
        rec_thr = int(max(-60, min(-28, round(noise_db + 7.0))))
    # 将正常说话 RMS 校准到约 -18 dBFS（留足峰值余量防止爆音）
    gain_db = max(-4.0, min(6.0, -18.0 - speech_db))
    if peak_db + gain_db > -3.5:
        gain_db = max(-4.0, -3.5 - peak_db)
    rec_gain = int(max(65, min(180, round(100.0 * (10.0 ** (gain_db / 20.0))))))
    return {
        "noise_floor_db": round(noise_db, 1),
        "speech_rms_db": round(speech_db, 1),
        "speech_peak_db": round(peak_db, 1),
        "snr_db": round(snr_db, 1),
        "threhold": rec_thr,
        "input_gain": rec_gain,
        "has_speech": has_speech,
    }


_MEL_CACHE = {}


def _get_mel_dct(sr, n_fft=1024, n_mels=40, n_mfcc=14, fmin=120.0, fmax=9500.0):
    key = (int(sr), n_fft, n_mels, n_mfcc, fmin, fmax)
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached
    fmax_eff = min(float(fmax), float(sr) * 0.48)
    freqs = np.linspace(0.0, float(sr) * 0.5, n_fft // 2 + 1, dtype=np.float32)

    def _hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def _mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_pts = np.linspace(_hz2mel(fmin), _hz2mel(fmax_eff), n_mels + 2)
    h_pts = _mel2hz(m_pts)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = h_pts[i], h_pts[i + 1], h_pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
        s = fb[i].sum()
        if s > 1e-8:
            fb[i] /= s
    # Orthonormal DCT-II matrix for MFCC[1..n_mfcc-1]
    n = np.arange(n_mels, dtype=np.float32)
    k = np.arange(1, n_mfcc, dtype=np.float32)[:, None]
    dct = np.sqrt(2.0 / n_mels) * np.cos(math.pi * k * (n[None, :] + 0.5) / n_mels)
    res = (freqs, fb, dct.astype(np.float32))
    _MEL_CACHE[key] = res
    return res


_WIN_AC_CACHE = {}


def _get_hann_win_ac(n_fft):
    cached = _WIN_AC_CACHE.get(n_fft)
    if cached is not None:
        return cached
    win = np.hanning(n_fft).astype(np.float32)
    win_spec = np.abs(np.fft.rfft(win, n=n_fft)) ** 2
    win_ac = np.fft.irfft(win_spec, n=n_fft)
    win_ac = np.maximum(win_ac / max(float(win_ac[0]), 1e-10), 0.15).astype(np.float32)
    res = (win, win_ac)
    _WIN_AC_CACHE[n_fft] = res
    return res


def _f0_array_stats(f0):
    f0 = np.asarray(f0, dtype=np.float32).reshape(-1)
    valid = f0[(f0 >= 55.0) & (f0 <= 1050.0)]
    if valid.size < 8:
        return {"f0": f0, "median": 0.0, "p20": 0.0, "p80": 0.0, "voiced_ratio": 0.0}
    p10, p90 = np.percentile(valid, [10, 90])
    clean = valid[(valid >= p10 / 1.5) & (valid <= p90 * 1.5)]
    if clean.size < 5:
        clean = valid
    return {
        "f0": f0,
        "median": float(np.median(clean)),
        "p20": float(np.percentile(clean, 20)),
        "p80": float(np.percentile(clean, 80)),
        "voiced_ratio": float(valid.size / max(1, f0.size)),
    }


def extract_f0_stats(wav_16k, rmvpe):
    """使用现成 RMVPE 模型提取 10ms 帧基频序列与去离群后的统计分布。"""
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    f0 = np.asarray(rmvpe.infer_from_audio(arr, thred=0.03), dtype=np.float32).reshape(-1)
    return _f0_array_stats(f0)


def extract_timbre_profile(wav, sr, f0_10ms=None):
    """提取浊音段声道包络（MFCC 1..13、10频段 LTAS、共振峰质心、高频倾斜、齿音尖峰、谐波比）。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    sr = int(sr)
    n_fft = 1024 if sr <= 24000 else 2048
    hop = max(1, int(round(sr * 0.01)))
    if arr.size < n_fft + hop:
        arr = np.pad(arr, (0, n_fft + hop - arr.size))
    n_frames = 1 + (arr.size - n_fft) // hop
    win, win_ac = _get_hann_win_ac(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(arr, n_fft)[::hop] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12  # (T, F)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_thr = max(float(np.percentile(rms, 90)) * 0.16, 1e-4)
    active = rms >= rms_thr
    if f0_10ms is not None and f0_10ms.size > 0:
        f0_m = np.interp(
            np.linspace(0, f0_10ms.size - 1, n_frames),
            np.arange(f0_10ms.size),
            (f0_10ms >= 55.0).astype(np.float32),
        ) > 0.5
        voiced = active & f0_m
        if np.sum(voiced) < 8:
            voiced = active
    else:
        voiced = active
    if np.sum(voiced) < 4:
        voiced = np.ones(n_frames, dtype=bool)

    freqs, fb, dct = _get_mel_dct(sr, n_fft=n_fft)
    v_spec = spec[voiced]
    mel_e = np.log(np.maximum(v_spec @ fb.T, 1e-10))
    mfcc = mel_e @ dct.T  # (Tv, 13)
    mfcc_mean = np.mean(mfcc, axis=0)

    # 10 频段 LTAS（相对于 300-4500 Hz 均值归一化，消除响度差异）
    bands = [
        (150, 300), (300, 500), (500, 800), (800, 1200), (1200, 2000),
        (2000, 3000), (3000, 4500), (4500, 6500), (6500, 9000), (9000, 13500),
    ]
    ltas = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < min(hi, sr * 0.48))
        e = float(np.mean(v_spec[:, m])) if np.any(m) else 1e-12
        ltas.append(10.0 * math.log10(max(e, 1e-12)))
    ltas = np.asarray(ltas, dtype=np.float32)
    ltas_norm = ltas - float(np.mean(ltas[1:7]))

    # 共振峰质心 (300..4500 Hz)
    fm = (freqs >= 300.0) & (freqs <= 4500.0)
    f_pow = np.mean(np.sqrt(v_spec[:, fm]), axis=0)
    centroid = float(np.sum(freqs[fm] * f_pow) / max(float(np.sum(f_pow)), 1e-8))

    # 高频斜率 (4.5-10k vs 0.4-2.5k) 与齿音尖峰 (5.5-9.5k P95 vs 中频)
    m_mid = (freqs >= 400.0) & (freqs <= 2500.0)
    m_hi = (freqs >= 4500.0) & (freqs <= min(10000.0, sr * 0.48))
    m_sib = (freqs >= 5500.0) & (freqs <= min(9500.0, sr * 0.48))
    mid_db = 10.0 * math.log10(max(float(np.mean(v_spec[:, m_mid])), 1e-12))
    hi_db = 10.0 * math.log10(max(float(np.mean(v_spec[:, m_hi])), 1e-12)) if np.any(m_hi) else mid_db - 25.0
    a_spec = spec[active] if np.sum(active) >= 4 else v_spec
    sib_frames = 10.0 * np.log10(np.maximum(np.mean(a_spec[:, m_sib], axis=1), 1e-12)) if np.any(m_sib) else np.array([mid_db - 25.0])
    high_tilt_db = hi_db - mid_db
    sibilance_p95_db = float(np.percentile(sib_frames, 95)) - mid_db

    # 无偏自相关周期性 HNR（Praat 算法：批量 irfft + 缓存窗自相关）
    lag_lo = max(2, int(sr / 950.0))
    lag_hi = min(n_fft // 3, int(sr / 65.0))
    v_idx = np.where(voiced)[0]
    step = max(1, v_idx.size // 40)
    sub_idx = v_idx[::step]
    if sub_idx.size > 0 and lag_hi > lag_lo:
        acs = np.fft.irfft(spec[sub_idx], n=n_fft, axis=1)
        r0 = acs[:, 0]
        ok = r0 > 1e-10
        if np.any(ok):
            norm_ac = (acs[ok, lag_lo:lag_hi] / r0[ok, None]) / win_ac[None, lag_lo:lag_hi]
            peaks = np.clip(np.max(norm_ac, axis=1), 0.0, 1.0)
            hnr = float(np.median(peaks))
        else:
            hnr = 0.5
    else:
        hnr = 0.5
    return {
        "mfcc": mfcc_mean,
        "ltas": ltas_norm,
        "centroid_hz": centroid,
        "high_tilt_db": float(high_tilt_db),
        "sibilance_p95_db": float(sibilance_p95_db),
        "hnr": hnr,
        "rms_std_db": float(np.std(20.0 * np.log10(np.maximum(rms[active], 1e-5)))) if np.sum(active) >= 4 else 5.0,
    }


def extract_hubert_spk_emb(hubert_model, wav, sr, device, pre_cropped=False):
    """提取内置 HuBERT 浅层（Layer 1 + Layer 2）能量加权 Mean+Std 神经声纹向量（零额外模型）。"""
    if int(sr) == TARGET_SR:
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    else:
        arr = _resample_np(wav, int(sr), TARGET_SR)
    if not pre_cropped or arr.size > int(TARGET_SR * 6.2):
        arr = select_best_speech_window(arr, TARGET_SR, max_sec=6.0)
    if arr.size < 800:
        return None
    t = torch.from_numpy(arr).to(device).float().view(1, -1)
    try:
        if next(hubert_model.parameters()).dtype == torch.float16:
            t = t.half()
    except Exception:
        pass
    with torch.no_grad():
        try:
            is_fairseq = (
                getattr(hubert_model, "_rvc_hubert_backend", "") == "fairseq"
                or hasattr(hubert_model, "extract_features")
            )
            if is_fairseq:
                pm = torch.zeros(t.shape, dtype=torch.bool, device=device)
                # 单次前向通过 forward hook 同步捕获 Layer 1 与 Layer 2，省去重复 CNN + Layer 1 计算
                l1_cap = []
                hook_h = None
                enc = getattr(hubert_model, "encoder", None)
                layers = getattr(enc, "layers", None) if enc is not None else None
                if layers is not None and len(layers) >= 2:
                    def _cap_l1(_mod, _inp, out):
                        o = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(o):
                            # fairseq TransformerEncoderLayer 输出 (T, B, C)，转回 (B, T, C)
                            l1_cap.append(o.transpose(0, 1) if o.dim() == 3 and o.shape[1] == 1 else o)
                    hook_h = layers[0].register_forward_hook(_cap_l1)
                try:
                    f2 = hubert_model.extract_features(source=t, padding_mask=pm, output_layer=2)[0].float().squeeze(0)
                finally:
                    if hook_h is not None:
                        hook_h.remove()
                if (
                    l1_cap
                    and l1_cap[0].dim() == 3
                    and l1_cap[0].shape[0] == 1
                    and l1_cap[0].shape[1] == f2.shape[0]
                    and l1_cap[0].shape[2] == f2.shape[1]
                ):
                    f1 = l1_cap[0].float().squeeze(0)
                else:
                    f1 = hubert_model.extract_features(source=t, padding_mask=pm, output_layer=1)[0].float().squeeze(0)
            else:
                out = hubert_model(t, output_hidden_states=True)
                hs = getattr(out, "hidden_states", None)
                if not hs or len(hs) < 3:
                    return None
                f1 = hs[1].float().squeeze(0)
                f2 = hs[2].float().squeeze(0)
        except Exception:
            return None
    n_t = f1.shape[0]
    if n_t < 4:
        return None
    hop = max(1, arr.size // n_t)
    usable = n_t * hop
    if usable <= arr.size:
        frames = arr[:usable].reshape(n_t, hop)
        e = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12).astype(np.float32)
    else:
        e = np.array(
            [math.sqrt(float(np.mean(arr[i * hop : (i + 1) * hop] ** 2)) + 1e-12) for i in range(n_t)],
            dtype=np.float32,
        )
    mask = e >= max(float(np.percentile(e, 85)) * 0.18, 1e-4)
    if int(np.sum(mask)) < 4:
        mask = np.ones(n_t, dtype=bool)
    mt = torch.from_numpy(mask).to(device)
    vecs = []
    for fx in (f1, f2):
        fa = fx[mt]
        v = torch.cat([fa.mean(dim=0), fa.std(dim=0)], dim=0)
        vecs.append(F.normalize(v, dim=0))
    return (vecs[0].cpu().numpy(), vecs[1].cpu().numpy())


def hubert_voiceprint_dist(emb_a, emb_b):
    """计算两段音频 HuBERT L1+L2 神经声纹余弦距离（0=同人，越大差异越大）。"""
    if emb_a is None or emb_b is None:
        return None
    s1 = float(np.dot(emb_a[0], emb_b[0]))
    s2 = float(np.dot(emb_a[1], emb_b[1]))
    sim = 0.55 * s1 + 0.45 * s2
    return max(0.0, 1.0 - sim)


def _apply_input_hpf_np(wav, sr):
    """离线/校准复用与实时引擎一致的 80Hz 二阶高通滤波，滤除喷麦与桌面低频轰鸣。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size < 64 or int(sr) < 8000:
        return arr
    try:
        sos = sp_signal.butter(2, 80.0, btype="highpass", fs=int(sr), output="sos")
        return sp_signal.sosfilt(sos, arr.astype(np.float64)).astype(np.float32)
    except Exception:
        return arr


def _apply_chest_deboom_np(wav, sr, pitch, naturalness):
    """离线/校准复用与实时引擎一致的前置去胸腔闷轰滤波（男→女 pitch>=4.5 时生效）。"""
    amt = max(0.0, min(1.0, float(naturalness or 0.0)))
    if amt <= 0.01 or float(pitch or 0.0) < 4.5 or int(sr) < 16000:
        return wav
    try:
        from rvc_engine import VoiceEngine
        s1 = VoiceEngine._peaking_sos(sr, 165.0, 0.85, -4.0 * amt)
        s2 = VoiceEngine._peaking_sos(sr, 2500.0, 0.75, 1.8 * amt)
        sos = np.vstack([s1, s2])
        return sp_signal.sosfilt(sos, np.asarray(wav, dtype=np.float64)).astype(np.float32)
    except Exception:
        return wav


def compare_timbre(cand, ref, cand_emb=None, ref_emb=None):
    """结合 HuBERT 浅层神经声纹 + 声道包络计算综合距离及 0..100 像真贴合度。"""
    cm_lo, rm_lo = cand["mfcc"][:8], ref["mfcc"][:8]
    cm, rm = cand["mfcc"], ref["mfcc"]
    cos_sim = float(np.dot(cm_lo, rm_lo) / (np.linalg.norm(cm_lo) * np.linalg.norm(rm_lo) + 1e-8))
    mfcc_cos_d = max(0.0, 1.0 - cos_sim)
    mfcc_l1 = (0.7 * float(np.mean(np.abs(cm_lo - rm_lo))) + 0.3 * float(np.mean(np.abs(cm - rm)))) / 6.0
    ltas_d = float(np.mean(np.abs(cand["ltas"][1:7] - ref["ltas"][1:7]))) / 6.0
    cent_d = abs(math.log2(max(cand["centroid_hz"], 200.0) / max(ref["centroid_hz"], 200.0)))
    hnr_pen = max(0.0, 0.72 - float(cand["hnr"])) * 1.2
    env_dist = 0.36 * mfcc_cos_d + 0.28 * mfcc_l1 + 0.20 * ltas_d + 0.12 * cent_d + 0.04 * hnr_pen
    vp_d = hubert_voiceprint_dist(cand_emb, ref_emb)
    if vp_d is not None:
        # HuBERT L1+L2 余弦距离典型范围 0.012(同人)~0.08(异人)，缩放到与 env_dist 同量级
        vp_scaled = vp_d * 10.0
        dist = 0.62 * vp_scaled + 0.38 * env_dist
        sim_pct = int(round(max(25.0, min(99.0, 100.0 * math.exp(-0.75 * dist)))))
    else:
        dist = env_dist
        sim_pct = int(round(max(20.0, min(99.0, 100.0 * math.exp(-1.15 * dist)))))
    return float(dist), sim_pct


def measure_f0_consistency(wav_out, sr, expected_f0_10ms, rmvpe):
    """测量变声输出实际基频与目标基频的一致性（检出八度劈叉、跑调、哑音）。"""
    out_16k = _resample_np(wav_out, sr, TARGET_SR)
    out_f0 = np.asarray(rmvpe.infer_from_audio(out_16k, thred=0.03), dtype=np.float32).reshape(-1)
    n = min(out_f0.size, expected_f0_10ms.size)
    if n < 8:
        return 3.0, 0.5
    e = expected_f0_10ms[:n]
    o = out_f0[:n]
    mask = e >= 55.0
    if int(np.sum(mask)) < 6:
        return 3.0, 0.5
    o_v = o[mask]
    e_v = e[mask]
    voiced_keep = float(np.mean(o_v >= 50.0))
    ok = o_v >= 50.0
    if int(np.sum(ok)) < 5:
        return 6.0, voiced_keep
    semi_err = np.abs(12.0 * np.log2(np.maximum(o_v[ok], 40.0) / np.maximum(e_v[ok], 40.0)))
    med_err = float(np.median(semi_err))
    oct_rate = float(np.mean(semi_err > 5.0))
    return float(med_err + 4.0 * oct_rate + 3.0 * max(0.0, 0.78 - voiced_keep)), voiced_keep


def apply_post_dsp(
    wav_out, sr, wav_in_at_sr, rms_mix_rate=0.30, deess=0.25, eq_high_db=0.0,
    voice_sim=0.0, fx_rack_state=None, output_gain=1.0,
):
    """施加与实时引擎一致的响度融合、输出增益与后级效果机架（无效果机架时回退 DeEsser/EQ/VoiceSim）。"""
    y = np.asarray(wav_out, dtype=np.float32).reshape(-1).copy()
    sr = max(8000, int(sr))
    if y.size == 0:
        return y
    # 1. RMS 包络融合（O(N) 前缀和精确等价于 mode="same" 盒式卷积，比 np.convolve 快数百倍）
    rms_mix = max(0.0, min(1.0, float(rms_mix_rate)))
    if rms_mix < 0.999 and wav_in_at_sr is not None and wav_in_at_sr.size > 0:
        n = min(y.size, wav_in_at_sr.size)
        x = np.asarray(wav_in_at_sr[:n], dtype=np.float32)
        win = min(n, max(1, int(round(sr * 0.04))))
        pad_l = win // 2
        pad_r = win - 1 - pad_l
        inv_w = 1.0 / float(win)
        cs = np.empty(n + win, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(np.pad(x.astype(np.float64) ** 2, (pad_l, pad_r)), out=cs[1:])
        rms1 = np.sqrt(np.maximum((cs[win:] - cs[:-win]) * inv_w, 0.0) + 1e-8).astype(np.float32)
        np.cumsum(np.pad(y[:n].astype(np.float64) ** 2, (pad_l, pad_r)), out=cs[1:])
        rms2 = np.sqrt(np.maximum((cs[win:] - cs[:-win]) * inv_w, 0.0) + 1e-8).astype(np.float32)
        ratio = np.clip(rms1 / np.maximum(rms2, 1e-3), 0.0, 2.5)
        y[:n] = y[:n] * np.power(ratio, 1.0 - rms_mix)
    if abs(float(output_gain) - 1.0) > 1e-3:
        y = y * float(output_gain)
    # 2. 若提供了效果机架配置，按与实时引擎完全一致的 post 效果链离线渲染
    if isinstance(fx_rack_state, dict):
        try:
            from tools.fx_rack import FxRack

            rack = FxRack(sr)
            rack.set_state(fx_rack_state)
            y = rack.process_post(y, sr=sr)
            return np.clip(y, -0.99, 0.99).astype(np.float32, copy=False)
        except Exception:
            pass
    # 3. 回退后处理（复用 tools.fx_rack._DeEsserNode 避免反向导入整个 rvc_engine + 6.5kHz 高架 EQ）
    de_amt = max(0.0, min(1.0, float(deess)))
    if de_amt > 0.005:
        try:
            from tools.fx_rack import _DeEsserNode
            ds = _DeEsserNode(sr)
            y = np.asarray(ds.process(y, {"amount": de_amt * 100.0}, sr), dtype=np.float32)
        except Exception:
            pass
    eq_db = max(0.0, min(12.0, float(eq_high_db)))
    if eq_db > 0.05 and sr >= 16000:
        fc = min(6500.0, sr * 0.45)
        A = 10.0 ** (-eq_db / 40.0)
        w0 = 2.0 * math.pi * fc / float(sr)
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / math.sqrt(2.0)
        sqA = math.sqrt(A)
        b0 = A * ((A + 1) + (A - 1) * cw + 2 * sqA * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cw)
        b2 = A * ((A + 1) + (A - 1) * cw - 2 * sqA * alpha)
        a0 = (A + 1) - (A - 1) * cw + 2 * sqA * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cw)
        a2 = (A + 1) - (A - 1) * cw - 2 * sqA * alpha
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        y = sp_signal.lfilter(b, a, y.astype(np.float64)).astype(np.float32)
    vsim = max(0.0, min(1.0, float(voice_sim or 0.0)))
    if vsim > 0.005:
        try:
            from tools.fx_rack import _VoiceSimNode

            y = _VoiceSimNode(sr).process(y, {"amount": vsim * 100.0}, sr)
        except Exception:
            pass
    # 温和峰值保护
    pk = float(np.max(np.abs(y)))
    if pk > 0.96:
        y = y * (0.96 / pk)
    return y.astype(np.float32, copy=False)


def _needs_offline_astra(rvc, rvc_dir):
    """Only a complete 1227 base without a loaded or local RMVPE needs this path."""
    from tools.engine_modes import is_1227_base

    if getattr(rvc, "model_rmvpe", None) is not None:
        return False
    roots = {Path.cwd(), Path(rvc_dir or os.getcwd())}
    return (any(is_1227_base(p) for p in roots)
            and not any((p / name).is_file() for p in roots
                        for name in ("assets/rmvpe/rmvpe.pt", "rmvpe.pt")))


class _OfflineAstra:
    """Keep unvoiced frames at zero for voiced ratios, calibration and protection."""

    def __init__(self, device):
        from tools.astra_pitch import AstraPitch

        self.pitch = AstraPitch(device)

    def infer_from_audio(self, wav_16k, thred=None):
        # The RMVPE confidence scale does not apply to AstraF0. Use its native threshold.
        audio = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        if audio.size < 160:
            return np.empty(0, dtype=np.float32)
        hz, _, _ = self.pitch.predict(torch.from_numpy(audio), rms=False)
        return np.asarray(hz[:-1], dtype=np.float32).copy()


class FastBatchConverter:
    """缓存单次 HuBERT、音高和 Index 检索结果，用于离线合成多组参数。"""

    def __init__(self, rvc, user_wav_16k, pad_sec=0.25, use_index=True,
                 need_wav_in_tgt=True, resamplers_cache=None, rvc_dir=""):
        from tools.fast_rtrvc import extract_voice_features

        self.rvc = rvc
        self.device = rvc.device
        self.tgt_sr = int(rvc.tgt_sr)
        self.pad_16k = int(round(pad_sec * TARGET_SR))
        self.raw_16k = np.asarray(user_wav_16k, dtype=np.float32).reshape(-1)
        # 首尾各补静音垫片，让 HuBERT / RMVPE / HiFiGAN 边界上下文完整
        padded = np.pad(self.raw_16k, (self.pad_16k, self.pad_16k))
        n_frames_160 = padded.size // 160
        padded = padded[: n_frames_160 * 160]
        self.p_len = n_frames_160
        self.trim_start_tgt = int(round(self.pad_16k * self.tgt_sr / float(TARGET_SR)))
        self.trim_len_tgt = int(round(self.raw_16k.size * self.tgt_sr / float(TARGET_SR)))
        self.wav_in_tgt = _resample_np(self.raw_16k, TARGET_SR, self.tgt_sr) if need_wav_in_tgt else None
        self._resamplers = resamplers_cache if resamplers_cache is not None else {}

        wav_t = torch.from_numpy(padded).to(self.device)
        with torch.no_grad():
            inp = wav_t.half().view(1, -1) if rvc.is_half else wav_t.float().view(1, -1)
            self.speech_profile = None
            if not use_index or getattr(rvc, "_index_bundle", None) is None:
                self.speech_profile = getattr(rvc, "speech_profile", None)
            feats = extract_voice_features(rvc, inp, self.speech_profile, realtime=False)
            feats = torch.cat((feats, feats[:, -1:, :]), 1)
            self.feats_base = feats  # (1, T_hub, C)
            self.feats_base_up = feats.repeat_interleave(2, dim=1)[:, : self.p_len, :]
        self.feats_idx = None
        self.feats_idx_up = None

        # 若已挂载且启用索引，一次性算出全部帧的近邻向量并预上采样，后续切换 index_rate 只需线性混合
        bundle = getattr(rvc, "_index_bundle", None) if use_index else None
        if bundle is not None and getattr(bundle, "ntotal", 0) > 0:
            try:
                self.feats_idx = self._compute_index_neighbors(feats, bundle)
                with torch.no_grad():
                    self.feats_idx_up = self.feats_idx.repeat_interleave(2, dim=1)[:, : self.p_len, :]
            except Exception:
                self.feats_idx = None
                self.feats_idx_up = None

        # 一次性提取用户基频
        if getattr(rvc, "if_f0", 1) == 1:
            if _needs_offline_astra(rvc, rvc_dir):
                # Keep this separate from model_rmvpe and the live stream. Reuse it
                # for every chunk of a long export on the same voice and device.
                self.rmvpe = getattr(rvc, "_offline_astra", None)
                if self.rmvpe is None:
                    self.rmvpe = rvc._offline_astra = _OfflineAstra(rvc.device)
                f0_full = self.rmvpe.infer_from_audio(padded)
            else:
                if getattr(rvc, "model_rmvpe", None) is None:
                    from tools.fast_rtrvc import create_rmvpe_model
                    base_dir = rvc_dir or os.getcwd()
                    rmvpe_path = os.path.join(base_dir, "assets", "rmvpe", "rmvpe.pt")
                    if not os.path.isfile(rmvpe_path):
                        rmvpe_path = os.path.join(os.getcwd(), "assets", "rmvpe", "rmvpe.pt")
                    rvc.model_rmvpe = create_rmvpe_model(rmvpe_path, is_half=rvc.is_half, device=rvc.device)
                self.rmvpe = rvc.model_rmvpe
                # 与实时 FastRVC 一致：RMVPE 置信度门控 + 30ms 短清音桥接 + 孤立八度劈叉清理
                if hasattr(self.rmvpe, "extract_mel"):
                    mel = self.rmvpe.extract_mel(padded, center=True)
                else:
                    p_t = torch.from_numpy(padded).float().to(self.rmvpe.device).unsqueeze(0)
                    mel = self.rmvpe.mel_extractor(p_t, center=True)
                hidden = self.rmvpe.mel2hidden(mel)
                h_np = hidden.squeeze(0).float().cpu().numpy() if torch.is_tensor(hidden) else np.asarray(hidden[0], dtype=np.float32)
                f0_full = np.asarray(self.rmvpe.decode(h_np, thred=0.03), dtype=np.float32).reshape(-1)
                old_conf_ref = getattr(rvc, "_conf_pitch_ref_semi", None)
                old_conf_stale = getattr(rvc, "_conf_ref_stale_blocks", 0)
                old_rms_ema = getattr(rvc, "_active_rms_ema", None)
                try:
                    if hasattr(rvc, "_conf_pitch_ref_semi"):
                        rvc._conf_pitch_ref_semi = None
                        rvc._conf_ref_stale_blocks = 0
                    if hasattr(rvc, "_active_rms_ema"):
                        rvc._active_rms_ema = None
                    if hasattr(rvc, "_gate_rmvpe_f0_by_conf"):
                        f0_full, _ = rvc._gate_rmvpe_f0_by_conf(f0_full, np.max(h_np, axis=1))
                    if hasattr(rvc, "_release_quiet_tail_f0"):
                        f0_full = rvc._release_quiet_tail_f0(f0_full, padded)
                finally:
                    if hasattr(rvc, "_conf_pitch_ref_semi"):
                        rvc._conf_pitch_ref_semi = old_conf_ref
                        rvc._conf_ref_stale_blocks = old_conf_stale
                    if hasattr(rvc, "_active_rms_ema"):
                        rvc._active_rms_ema = old_rms_ema
            if hasattr(rvc, "_bridge_short_unvoiced"):
                f0_full = rvc._bridge_short_unvoiced(f0_full, max_gap=3)
            if hasattr(rvc, "_clean_f0_spikes"):
                f0_full = rvc._clean_f0_spikes(f0_full)
            if f0_full.size < self.p_len:
                f0_full = np.pad(f0_full, (0, self.p_len - f0_full.size))
            self.f0_padded = f0_full[: self.p_len]
            p_start = self.pad_16k // 160
            p_end = p_start + (self.raw_16k.size // 160)
            self.f0_core = self.f0_padded[p_start:p_end]
        else:
            self.rmvpe = None
            self.f0_padded = np.zeros(self.p_len, dtype=np.float32)
            self.f0_core = np.zeros(self.raw_16k.size // 160, dtype=np.float32)

        # 固定确定性噪声向量，确保不同参数对比无随机噪声波动
        inter_ch = int(getattr(getattr(rvc.net_g, "enc_p", None), "out_channels", 192))
        rng = np.random.default_rng(20260718)
        self._fixed_noise = torch.from_numpy(
            rng.standard_normal((1, inter_ch, self.p_len)).astype(np.float32)
        ).to(self.device)
        self._plen_t = torch.tensor([self.p_len], device=self.device, dtype=torch.long)
        self._sid_t = torch.tensor([0], device=self.device, dtype=torch.long)

    def _compute_index_neighbors(self, feats, bundle):
        q = feats[0]
        k = min(8, int(bundle.ntotal))
        if bundle.backend in ("gpu_fp16", "gpu_torch") and bundle.gpu_db is not None:
            with torch.no_grad():
                qf = q.float()
                q_n2 = (qf * qf).sum(dim=1, keepdim=True)
                dot = torch.mm(q.half(), bundle.gpu_db.t()).float()
                dists = (q_n2 + bundle.gpu_n2_f32 - 2.0 * dot).clamp_(min=1e-6)
                vals, idxs = torch.topk(dists, k=k, dim=1, largest=False)
                w = 1.0 / (vals * vals + 1e-12)
                w = w / w.sum(dim=1, keepdim=True)
                neigh = bundle.gpu_db[idxs].float()
                blended = (neigh * w.unsqueeze(-1)).sum(dim=1).to(dtype=feats.dtype)
                return blended.unsqueeze(0)
        npy_q = q.detach().float().cpu().numpy()
        score, ix = bundle.cpu_index.search(npy_q, k=k)
        w = np.square(1.0 / np.maximum(score, 1e-6))
        w /= np.sum(w, axis=1, keepdims=True)
        out = np.sum(bundle.big_npy[ix] * np.expand_dims(w, axis=2), axis=1)
        return torch.from_numpy(out).to(device=self.device, dtype=feats.dtype).unsqueeze(0)

    def synthesize(self, pitch, formant=0.0, index_rate=0.0, protect=0.33,
                   rms_mix_rate=None, deess=0.0, eq_high_db=0.0, naturalness=0.0,
                   f0_ema_ref=None):
        """离线合成候选音频，不改动 live FastRVC 任何缓存状态。"""
        rvc = self.rvc
        p_len = self.p_len
        factor = pow(2.0, float(formant) / 12.0)
        rl2 = max(1, int(math.ceil(p_len * factor)))
        nat = max(0.0, min(1.0, float(naturalness or 0.0)))

        with torch.no_grad():
            use_idx = self.feats_idx_up is not None and float(index_rate) > 1e-4
            if use_idx:
                rate = max(0.0, min(1.0, float(index_rate)))
                f_up = self.feats_idx_up * rate + self.feats_base_up * (1.0 - rate)
            else:
                f_up = self.feats_base_up
            nz = self._fixed_noise * (1.0 + 0.16 * nat) if nat > 0.005 else self._fixed_noise

            if getattr(rvc, "if_f0", 1) == 1:
                f0_shift = self.f0_padded * pow(2.0, (float(pitch) - float(formant)) / 12.0)
                continuous = None
                if nat > 0.005 and hasattr(rvc, "_reshape_f0_natural"):
                    old_nat, old_ema = getattr(rvc, "naturalness", 0.0), getattr(rvc, "_f0_ema_semi", None)
                    rvc.naturalness = nat
                    rvc._f0_ema_semi = f0_ema_ref[0] if (f0_ema_ref is not None) else None
                    try:
                        f0_shift = rvc._reshape_f0_natural(f0_shift, float(pitch) - float(formant))
                        if self.speech_profile is not None:
                            continuous = self.speech_profile.continuous(
                                rvc, f0_shift, float(pitch) - float(formant),
                            )
                        if f0_ema_ref is not None:
                            f0_ema_ref[0] = rvc._f0_ema_semi
                    finally:
                        rvc.naturalness = old_nat
                        rvc._f0_ema_semi = old_ema
                f0_min, f0_max = 50.0, 1100.0
                m_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
                m_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
                f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0_shift, 0.0) / 700.0)
                # RVC 训练与实时管线一律将清音/静音帧映射到 1（索引 0 未经训练为随机初始化）
                f0_coarse = np.ones_like(f0_shift, dtype=np.int64)
                pos = f0_mel > 0.0
                f0_coarse[pos] = np.clip(
                    np.rint((f0_mel[pos] - m_min) * 254.0 / (m_max - m_min) + 1.0), 1, 255
                ).astype(np.int64)
                pitch_t = torch.from_numpy(f0_coarse).to(self.device).unsqueeze(0)
                if continuous is not None:
                    f0_shift = continuous
                pitchf_t = torch.from_numpy(f0_shift * (rl2 / float(p_len))).to(self.device, dtype=torch.float32).unsqueeze(0)
                if use_idx and float(protect) < 0.5:
                    f0_up = self.feats_base_up
                    prot = float(protect)
                    pff = torch.where(pitchf_t > 0.0, 1.0, prot).unsqueeze(-1).to(f_up.dtype)
                    f_up = f_up * pff + f0_up * (1.0 - pff)
                f_dec = f_up.float() if getattr(rvc, "vocoder_fp32", True) else f_up
                out = rvc.net_g.infer(
                    f_dec, self._plen_t, pitch_t, pitchf_t, self._sid_t,
                    skip_head=0, return_length=p_len, return_length2=rl2,
                    noise_z=nz,
                )[0]
            else:
                f_dec = f_up.float() if getattr(rvc, "vocoder_fp32", True) else f_up
                out = rvc.net_g.infer(
                    f_dec, self._plen_t, self._sid_t,
                    skip_head=0, return_length=p_len, return_length2=rl2,
                    noise_z=nz,
                )[0]

            out = out.squeeze(1).float()
            upp_res = int(np.floor(factor * self.tgt_sr // 100))
            if upp_res != self.tgt_sr // 100 and upp_res > 0:
                if upp_res not in self._resamplers:
                    self._resamplers[upp_res] = Resample(
                        orig_freq=upp_res, new_freq=self.tgt_sr // 100,
                        resampling_method="sinc_interp_kaiser", lowpass_filter_width=16,
                        rolloff=0.975, beta=14.769656459379492, dtype=torch.float32,
                    ).to(self.device)
                need = p_len * upp_res
                if out.shape[-1] < need:
                    out = F.pad(out, (0, need - out.shape[-1]))
                out = self._resamplers[upp_res](out[:, :need])
            wav = out.squeeze().detach().cpu().numpy().astype(np.float32)

        s = self.trim_start_tgt
        e = s + self.trim_len_tgt
        wav = wav[s:e] if wav.size >= e else wav[min(s, wav.size):]
        if self.speech_profile is not None:
            frames = min(self.raw_16k.size // 160, wav.size // 400)
            if frames:
                # 尾部不足 10 ms 时原样保留。配置不改变离线文件长度。
                dry = torch.as_tensor(self.raw_16k[:frames * 160], device=self.device)
                wet = torch.as_tensor(wav[:frames * 400], device=self.device)
                wav = wav.copy()
                wav[:frames * 400] = self.speech_profile.bands(dry, wet).cpu().numpy()
        if rms_mix_rate is not None or deess > 0.005 or eq_high_db > 0.05:
            wav = apply_post_dsp(
                wav, self.tgt_sr, self.wav_in_tgt,
                rms_mix_rate=1.0 if rms_mix_rate is None else rms_mix_rate,
                deess=deess, eq_high_db=eq_high_db,
            )
        return wav


def _recommend_eq_deess(cand_prof, ref_prof=None):
    """根据变声输出与参考原声（或健康人声目标）的高频倾斜与齿音尖峰，推荐 eq_high(dB) 与 deess(%)。"""
    if ref_prof is not None:
        hi_excess = cand_prof["high_tilt_db"] - ref_prof["high_tilt_db"]
        sib_excess = cand_prof["sibilance_p95_db"] - ref_prof["sibilance_p95_db"]
        eq_db = int(max(0, min(8, round(max(0.0, hi_excess - 0.8) * 0.65))))
        deess_pct = int(max(0, min(65, round(20.0 + max(-2.0, sib_excess) * 6.5))))
    else:
        # 无参考模式：健康清晰人声 4.5-10kHz 相对中频约 -17 dB，齿音 P95 约 -14 dB
        hi_excess = cand_prof["high_tilt_db"] - (-16.5)
        sib_excess = cand_prof["sibilance_p95_db"] - (-13.5)
        eq_db = int(max(0, min(7, round(max(0.0, hi_excess) * 0.60))))
        deess_pct = int(max(10, min(60, round(24.0 + max(-3.0, sib_excess) * 5.5))))
    return eq_db, deess_pct


def guess_target_hint(model_name="", category=""):
    """根据模型分类名或文件名智能预选无参考模式的目标声线（用户可随时切换）。"""
    txt = ("%s %s" % (category or "", os.path.basename(model_name or ""))).lower()
    if any(k in txt for k in ("男声", "nansheng", "male", "otto", "sunwukong", "yexiu", "paidaxing", "laotai")):
        return "male"
    if any(k in txt for k in ("二次元", "动漫", "dongman", "anime", "sanoba", "tomor", "anon", "taki", "lisa", "noa", "manbo", "lanyang")):
        return "anime"
    return "female"


def _pack_slider_params(pitch, formant, index_rate, rms_mix_rate, protect, deess_pct, eq_db, mic, naturalness=35):
    return {
        "pitch": int(max(-24, min(24, round(pitch)))),
        "formant": int(max(-600, min(600, round(float(formant) * 100.0)))),
        "index_rate": int(max(0, min(100, round(float(index_rate) * 100.0)))),
        "rms_mix_rate": int(max(0, min(100, round(float(rms_mix_rate) * 100.0)))),
        "protect": int(max(0, min(50, round(float(protect) * 100.0)))),
        "deess": int(max(0, min(100, round(deess_pct)))),
        "eq_high": int(max(0, min(12, round(eq_db)))),
        "naturalness": int(max(0, min(100, round(naturalness)))),
        "threhold": int(max(-60, min(0, mic["threhold"]))),
        "input_gain": int(max(50, min(200, mic["input_gain"]))),
    }


def run_calibration(
    rvc,
    user_wav,
    user_sr,
    ref_wav=None,
    ref_sr=None,
    target_hint="auto",
    has_index=False,
    progress_cb=None,
    cancel_event=None,
):
    """执行完整声线校准，返回诊断信息与 3 组带实时成品音频的推荐方案。"""
    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消声线校准")

    def _prog(pct, msg):
        _check_cancel()
        if progress_cb is not None:
            progress_cb(int(pct), str(msg))

    t_start = time.perf_counter()
    _prog(8, "分析麦克风底噪与说话响度…")
    mic = analyze_mic_levels(user_wav, user_sr)
    if not mic["has_speech"]:
        raise RuntimeError("未检测到有效人声，请靠近麦克风正常说 3–5 秒后再校准")

    # 按推荐增益归一化、施加与实时一致的 80Hz 高通去闷轰并裁剪最清晰人声段
    gain_lin = mic["input_gain"] / 100.0
    user_clean = np.clip(np.asarray(user_wav, dtype=np.float32) * gain_lin, -0.98, 0.98)
    user_clean = _apply_input_hpf_np(user_clean, int(user_sr))
    user_seg = select_best_speech_window(user_clean, user_sr, max_sec=MAX_CALIB_SEC)
    user_16k = _resample_np(user_seg, user_sr, TARGET_SR)
    if user_16k.size < int(TARGET_SR * 0.8):
        raise RuntimeError("有效说话时长不足 1 秒，请完整说一句话（3–5 秒）")

    pitch_name = "AstraF0" if _needs_offline_astra(rvc, "") else "RMVPE"
    _prog(20, "提取用户声纹特征（HuBERT + %s）…" % pitch_name)
    conv = FastBatchConverter(rvc, user_16k, use_index=bool(has_index))
    if conv.rmvpe is None:
        raise RuntimeError("当前模型不含 F0 音高模块，暂不支持自动基频校准")
    user_f0 = _f0_array_stats(conv.f0_core)
    if user_f0["median"] < 55.0:
        raise RuntimeError("未能稳定提取到基频，请在安静环境下清晰发声再试")

    tgt_sr = conv.tgt_sr
    idx_avail = bool(has_index and conv.feats_idx is not None)
    use_ref = ref_wav is not None and np.asarray(ref_wav).size > int((ref_sr or 16000) * 0.6)

    ref_f0 = None
    ref_prof = None
    best_pitch = 0
    best_formant = 0.0
    best_index = 0.25 if idx_avail else 0.0
    best_rms = 0.30
    best_protect = 0.33
    best_sim = None
    pitch_curve = []

    if use_ref:
        _prog(30, "提取参考原声基频与 HuBERT 浅层神经声纹…")
        ref_seg = select_best_speech_window(ref_wav, int(ref_sr), max_sec=MAX_REF_SEC)
        ref_16k = _resample_np(ref_seg, int(ref_sr), TARGET_SR)
        ref_at_tgt = _resample_np(ref_seg, int(ref_sr), tgt_sr)
        ref_f0 = extract_f0_stats(ref_16k, conv.rmvpe)
        if ref_f0["median"] < 55.0:
            raise RuntimeError("参考音频中未检测到清晰人声基频，请换一段更干净的干声片段")
        ref_prof = extract_timbre_profile(ref_at_tgt, tgt_sr, ref_f0["f0"])
        ref_emb = extract_hubert_spk_emb(rvc.model, ref_16k, TARGET_SR, rvc.device, pre_cropped=True)

        _cand_cache = {}

        def _eval_cand(p_v, f_v, ir_v, nat_v):
            key = (int(p_v), round(float(f_v), 3), round(float(ir_v), 3), round(float(nat_v), 3))
            hit = _cand_cache.get(key)
            if hit is not None:
                return hit
            wav_c = conv.synthesize(p_v, f_v, ir_v, naturalness=nat_v)
            prof_c = extract_timbre_profile(wav_c, tgt_sr)
            emb_c = extract_hubert_spk_emb(rvc.model, wav_c, tgt_sr, rvc.device, pre_cropped=True) if ref_emb is not None else None
            res = (compare_timbre(prof_c, ref_prof, cand_emb=emb_c, ref_emb=ref_emb), prof_c, wav_c)
            _cand_cache[key] = res
            return res

        # 1) 精确基频对齐 + 微调 ±1 st
        raw_semi = 12.0 * math.log2(ref_f0["median"] / user_f0["median"])
        p0 = int(max(-24, min(24, round(raw_semi))))
        best_nat = 45 if abs(p0) >= 5 else 20
        best_index = 0.45 if idx_avail else 0.0
        _prog(44, "HuBERT 神经声纹校对精准音调（基准 %+d st）…" % p0)
        p_cands = sorted({max(-24, min(24, p0 + d)) for d in (-1, 0, 1)})
        best_p_score = 1e9
        for p in p_cands:
            _check_cancel()
            (dist_p, sim_p), _, _ = _eval_cand(p, 0.0, best_index, best_nat / 100.0)
            sc = dist_p + abs(p - raw_semi) * 0.05
            pitch_curve.append((p, sim_p))
            if sc < best_p_score:
                best_p_score = sc
                best_pitch = p

        # 2) 共振峰粗搜 + 精搜（HuBERT 声纹主导，轻微护栏防过度拉伸出塑料味）
        _prog(58, "神经声纹搜索最佳声线粗细（Formant）…")
        f_grid = [-1.00, -0.70, -0.45, -0.20, 0.00, 0.20, 0.45, 0.70, 1.00]
        best_f_score = 1e9
        for fv in f_grid:
            _check_cancel()
            (dist_f, sim_f), _, _ = _eval_cand(best_pitch, fv, best_index, best_nat / 100.0)
            reg = 0.028 * (fv * fv)
            if dist_f + reg < best_f_score:
                best_f_score = dist_f + reg
                best_formant = fv
                best_sim = sim_f
        for fv in (round(best_formant - 0.12, 2), round(best_formant + 0.12, 2)):
            if abs(fv) <= 1.25:
                _check_cancel()
                (dist_f, sim_f), _, _ = _eval_cand(best_pitch, fv, best_index, best_nat / 100.0)
                reg = 0.028 * (fv * fv)
                if dist_f + reg < best_f_score:
                    best_f_score = dist_f + reg
                    best_formant = fv
                    best_sim = sim_f

        # 3) 若有索引，搜索最佳 index_rate（放开到 0.72 充分释放原角色腔调）
        if idx_avail:
            _prog(74, "搜索最佳特征索引占比（Index Rate 0–72%）…")
            best_i_score = 1e9
            for ir in (0.0, 0.25, 0.50, 0.72):
                _check_cancel()
                (dist_i, sim_i), _, _ = _eval_cand(best_pitch, best_formant, ir, best_nat / 100.0)
                sc_i = dist_i + 0.015 * ir
                if sc_i < best_i_score:
                    best_i_score = sc_i
                    best_index = ir
                    best_sim = sim_i

        # 4) 依据最终候选测高频 EQ、齿音与响度融合（直接复用缓存结果）
        _prog(86, "计算高频衰减、齿音抑制与响度融合…")
        _, prof_best, _ = _eval_cand(best_pitch, best_formant, best_index, best_nat / 100.0)
        best_eq, best_deess = _recommend_eq_deess(prof_best, ref_prof)
        dyn_ratio = prof_best["rms_std_db"] / max(ref_prof["rms_std_db"], 1.5)
        base_rms = 0.22 if abs(best_pitch) >= 5 else 0.26
        best_rms = float(max(0.14, min(0.38, base_rms + (1.0 - dyn_ratio) * 0.10)))
    else:
        # 无参考模式：结合声线目标音域 + 谐波稳定度与 F0 跟踪误差定位自然甜区
        _prog(40, "无参考自探测：扫描模型最佳谐波音域…")
        uf = user_f0["median"]
        if target_hint == "female":
            ideal_hz = 265.0
            target_hzs = [215, 235, 255, 275, 295, 320]
        elif target_hint == "male":
            ideal_hz = 128.0
            target_hzs = [100, 115, 128, 145, 165]
        elif target_hint == "anime":
            ideal_hz = 290.0
            target_hzs = [240, 265, 290, 315, 340]
        elif target_hint == "neutral":
            ideal_hz = 190.0
            target_hzs = [155, 175, 195, 215, 235]
        else:
            # 自动模式：覆盖男声/中性/女声三大自然人声区，并以双峰舒适音域防跑偏到极端音高
            ideal_hz = None
            target_hzs = [125, 155, 210, 245, 275, 305]
        p_cands = sorted({int(max(-16, min(16, round(12.0 * math.log2(thz / uf))))) for thz in target_hzs})
        best_p_score = 1e9
        for idx_i, p in enumerate(p_cands):
            _prog(42 + int(34 * idx_i / max(1, len(p_cands))), "评估音调 %+d st 谐波稳定度…" % p)
            wav_p = conv.synthesize(p, 0.0, best_index)
            prof_p = extract_timbre_profile(wav_p, tgt_sr)
            exp_f0 = conv.f0_core * pow(2.0, p / 12.0)
            f0_err, _vk = measure_f0_consistency(wav_p, tgt_sr, exp_f0, conv.rmvpe)
            out_hz = uf * pow(2.0, p / 12.0)
            if ideal_hz is not None:
                # 围绕目标音域中心的生理自然度先验（±2 st 内近乎零惩罚，偏离越远越强）
                prior = 0.032 * (12.0 * math.log2(out_hz / ideal_hz)) ** 2
            else:
                # 自动模式：以 128 Hz（自然男声）或 265 Hz（自然女声）最近中心作舒适度护栏
                d_m = abs(12.0 * math.log2(out_hz / 128.0))
                d_f = abs(12.0 * math.log2(out_hz / 265.0))
                prior = 0.025 * (min(d_m, d_f) ** 2)
            hi_pen = max(0.0, prof_p["high_tilt_db"] - (-10.0)) * 0.15 + max(0.0, (-26.0) - prof_p["high_tilt_db"]) * 0.12
            sc = 0.65 * f0_err + 1.6 * max(0.0, 0.90 - prof_p["hnr"]) + hi_pen + prior
            health_pct = int(round(max(40.0, min(98.0, 100.0 * math.exp(-0.24 * sc)))))
            pitch_curve.append((p, health_pct))
            if sc < best_p_score:
                best_p_score = sc
                best_pitch = p
                best_sim = health_pct

        _prog(82, "分析输出频谱与齿音…")
        best_nat = 45 if abs(best_pitch) >= 5 else 20
        best_index = 0.50 if idx_avail else 0.0
        wav_best_raw = conv.synthesize(best_pitch, 0.0, best_index, naturalness=best_nat / 100.0)
        prof_best = extract_timbre_profile(wav_best_raw, tgt_sr)
        best_eq, best_deess = _recommend_eq_deess(prof_best, None)
        best_formant = 0.0
        best_rms = 0.20 if abs(best_pitch) >= 5 else 0.25

    # 生成 3 组带后处理成品音频的试听方案
    _prog(92, "渲染 3 组试听对比方案…")
    p_rec = _pack_slider_params(
        best_pitch, best_formant, best_index, best_rms, best_protect, best_deess, best_eq, mic, naturalness=best_nat,
    )
    p_warm = _pack_slider_params(
        best_pitch if use_ref else max(-24, best_pitch - 1),
        max(-1.4, best_formant - 0.30),
        max(0.0, best_index - 0.15) if idx_avail else 0.0,
        min(0.35, best_rms + 0.06),
        min(0.45, best_protect + 0.05),
        min(65, best_deess + 5),
        min(10, best_eq + 1),
        mic,
        naturalness=min(80, best_nat + 18),
    )
    p_bright = _pack_slider_params(
        min(24, best_pitch + 1) if (not use_ref or best_pitch >= 4) else best_pitch,
        min(1.4, best_formant + 0.30),
        min(0.75, best_index + 0.15) if idx_avail else 0.0,
        max(0.14, best_rms - 0.06),
        best_protect,
        max(0, best_deess - 5),
        max(0, best_eq - 1),
        mic,
        naturalness=max(15, best_nat - 10),
    )

    specs = [
        (
            "rec",
            "最贴近原声" if use_ref else "均衡推荐",
            "AI 推荐",
            "HuBERT 神经声纹 + 声道包络综合得分最高" if use_ref else "谐波最稳、音准跟踪最干净的推荐甜区",
            ("声纹贴合 %d%%" % best_sim) if use_ref else ("谐波健康 %d%%" % best_sim),
            p_rec,
        ),
        (
            "warm",
            "真人自然",
            "强去伪音",
            "更高自然度重塑 + 温和低音托底，彻底摆脱僵硬感与男腔残留",
            "自然度 %d%%" % p_warm["naturalness"],
            p_warm,
        ),
        (
            "bright",
            "清亮甜润",
            "偏细年轻",
            "声线更纤细明亮、辨识度更高，适合偏少女/二次元",
            "Formant %+.2f" % (p_bright["formant"] / 100.0),
            p_bright,
        ),
    ]

    presets = []
    for pid, title, badge, desc, stxt, prm in specs:
        _check_cancel()
        aud = conv.synthesize(
            prm["pitch"], prm["formant"] / 100.0, prm["index_rate"] / 100.0,
            protect=prm["protect"] / 100.0,
            rms_mix_rate=prm["rms_mix_rate"] / 100.0,
            deess=prm["deess"] / 100.0,
            eq_high_db=float(prm["eq_high"]),
            naturalness=prm["naturalness"] / 100.0,
        )
        presets.append({
            "id": pid, "title": title, "badge": badge, "desc": desc,
            "score_text": stxt, "params": prm, "audio": aud, "sr": tgt_sr,
        })

    elapsed = time.perf_counter() - t_start
    summary = [
        "你的自然基频：%.0f Hz（范围 %.0f–%.0f Hz）" % (user_f0["median"], user_f0["p20"], user_f0["p80"]),
    ]
    if use_ref and ref_f0 is not None:
        summary.append(
            "模型原声基频：%.0f Hz → 建议音调 %+d st，声线粗细 %+.2f（贴合度 %d%%）"
            % (ref_f0["median"], p_rec["pitch"], p_rec["formant"] / 100.0, best_sim)
        )
    else:
        summary.append(
            "自探测最佳甜区：音调 %+d st（谐波稳定度 %d%%），可下方对比 3 组听感微调"
            % (p_rec["pitch"], best_sim)
        )
    summary.append(
        "麦克风环境：底噪 %.1f dB / 说话 %.1f dB（SNR %.0f dB）→ 门限 %d dB，增益 %d%%"
        % (mic["noise_floor_db"], mic["speech_rms_db"], mic["snr_db"], mic["threhold"], mic["input_gain"])
    )
    _prog(100, "校准完成（耗时 %.1f 秒）" % elapsed)
    return {
        "mode": "reference" if use_ref else "self_probe",
        "elapsed_sec": round(elapsed, 2),
        "mic": mic,
        "user_f0": {k: round(v, 1) for k, v in user_f0.items() if k != "f0"},
        "ref_f0": ({k: round(v, 1) for k, v in ref_f0.items() if k != "f0"} if ref_f0 else None),
        "recommended": p_rec,
        "presets": presets,
        "pitch_curve": pitch_curve,
        "user_dry_audio": conv.wav_in_tgt,
        "ref_preview_audio": (ref_at_tgt[: int(round(5.0 * tgt_sr))] if use_ref else None),
        "sr": tgt_sr,
        "summary_lines": summary,
    }


_OFFLINE_GTCRN_LOCK = threading.Lock()
_OFFLINE_GTCRN_CACHE = {}


def _apply_offline_gtcrn(wav_16k, rvc_dir=""):
    """可选离线 GTCRN 16kHz AI 降噪（缓存 ONNX 会话跨文件复用，缺失时静默跳过）。"""
    try:
        from tools.gtcrn_denoiser import GTCRNDenoiser
        onnx_p = os.path.abspath(os.path.join(rvc_dir or os.getcwd(), "tools", "denoise", "gtcrn_simple.onnx"))
        if not os.path.isfile(onnx_p):
            return wav_16k
        with _OFFLINE_GTCRN_LOCK:
            dn = _OFFLINE_GTCRN_CACHE.get(onnx_p)
            if dn is None:
                dn = GTCRNDenoiser(onnx_p)
                _OFFLINE_GTCRN_CACHE[onnx_p] = dn
            else:
                dn.reset()
            arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
            # 流式降噪有固定算法延迟，离线导出须补零排空尾音，再跳过前导延迟。
            delay = int(round(dn.ALGO_DELAY_S * TARGET_SR))
            out = np.empty(arr.size + delay, dtype=np.float32)
            step = 1600
            for pos in range(0, arr.size, step):
                seg = arr[pos : pos + step]
                out[pos : pos + seg.size] = dn.process(seg)
            out[arr.size:] = dn.process(np.zeros(delay, dtype=np.float32))
            return out[delay:]
    except Exception:
        return wav_16k


def convert_audio_offline(
    rvc,
    in_wav,
    in_sr,
    params,
    rvc_dir="",
    chunk_sec=10.0,
    overlap_sec=0.8,
    progress_cb=None,
    cancel_event=None,
):
    """高音质离线变声：全链路 FP32 + 长音频分块余弦交叉淡化（防显存溢出与接缝杂音）。"""
    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("已取消离线转换")

    def _prog(pct, msg):
        _check_cancel()
        if progress_cb is not None:
            progress_cb(int(pct), str(msg))

    arr = np.asarray(in_wav, dtype=np.float32).reshape(-1)
    if arr.size < 160:
        raise RuntimeError("输入音频为空或过短")
    in_gain = float(params.get("input_gain", 100)) / 100.0
    if abs(in_gain - 1.0) > 1e-3:
        arr = np.clip(arr * in_gain, -0.99, 0.99)

    _prog(5, "准备音频与重采样…")
    pitch = float(params.get("pitch", 0))
    nat = float(params.get("naturalness", 0)) / 100.0
    fx_rack_state = params.get("fx_rack") if isinstance(params.get("fx_rack"), dict) else None
    arr = _apply_input_hpf_np(arr, int(in_sr))
    if nat > 0.01 and pitch >= 4.5:
        arr = _apply_chest_deboom_np(arr, int(in_sr), pitch, nat)
    if fx_rack_state is not None:
        try:
            from tools.fx_rack import FxRack

            pre_rack = FxRack(int(in_sr))
            pre_rack.set_state(fx_rack_state)
            arr = pre_rack.process_pre(arr, sr=int(in_sr))
        except Exception:
            pass
    wav_16k = _resample_np(arr, int(in_sr), TARGET_SR)
    if bool(params.get("input_nr", False)):
        _prog(10, "执行输入 AI 降噪（GTCRN）…")
        wav_16k = _apply_offline_gtcrn(wav_16k, rvc_dir=rvc_dir)

    tgt_sr = int(rvc.tgt_sr)
    formant = float(params.get("formant", 0)) / 100.0
    index_rate = float(params.get("index_rate", 0)) / 100.0
    protect = float(params.get("protect", 33)) / 100.0
    rms_mix = float(params.get("rms_mix_rate", 30)) / 100.0
    deess = float(params.get("deess", 25)) / 100.0
    eq_db = float(params.get("eq_high", 0))
    voice_sim = float(params.get("voice_sim", 0)) / 100.0
    out_gain = float(params.get("output_gain", 100)) / 100.0
    use_idx = index_rate > 1e-4

    dur_sec = wav_16k.size / float(TARGET_SR)
    shared_resamplers = {}
    if dur_sec <= (chunk_sec + 2.0):
        _prog(25, "全链路 FP32 高音质合成中（%.1f 秒）…" % dur_sec)
        conv = FastBatchConverter(
            rvc, wav_16k, pad_sec=0.30, use_index=use_idx,
            need_wav_in_tgt=False, resamplers_cache=shared_resamplers, rvc_dir=rvc_dir,
        )
        _check_cancel()
        raw_out = conv.synthesize(
            pitch, formant, index_rate, protect=protect,
            rms_mix_rate=None, deess=0.0, eq_high_db=0.0, naturalness=nat,
        )
        del conv
        _check_cancel()
    else:
        c_len = int(round(chunk_sec * TARGET_SR))
        ov_len = int(round(overlap_sec * TARGET_SR))
        step_len = max(TARGET_SR, c_len - ov_len)
        starts = list(range(0, max(1, wav_16k.size - ov_len), step_len))
        if not starts:
            starts = [0]
        total_out = int(round(wav_16k.size * tgt_sr / float(TARGET_SR)))
        ov_tgt = int(round(ov_len * tgt_sr / float(TARGET_SR)))
        acc = np.zeros(total_out + tgt_sr, dtype=np.float32)
        wsum = np.zeros(total_out + tgt_sr, dtype=np.float32)
        fade_in = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, max(2, ov_tgt), dtype=np.float32))))
        fade_out = 1.0 - fade_in

        chunk_ema = [None]
        for idx_i, st in enumerate(starts):
            _check_cancel()
            ed = min(wav_16k.size, st + c_len)
            seg = wav_16k[st:ed]
            if seg.size < 480 and idx_i > 0:
                continue
            pct = 15 + int(72 * idx_i / max(1, len(starts)))
            _prog(pct, "分块高音质合成 %d / %d（%.1fs–%.1fs）…" % (idx_i + 1, len(starts), st / 16000.0, ed / 16000.0))
            conv = FastBatchConverter(
                rvc, seg, pad_sec=0.25, use_index=use_idx,
                need_wav_in_tgt=False, resamplers_cache=shared_resamplers, rvc_dir=rvc_dir,
            )
            _check_cancel()
            out_seg = conv.synthesize(
                pitch, formant, index_rate, protect=protect,
                rms_mix_rate=None, deess=0.0, eq_high_db=0.0, naturalness=nat,
                f0_ema_ref=chunk_ema,
            )
            del conv
            n = out_seg.size
            win_w = np.ones(n, dtype=np.float32)
            if idx_i > 0 and ov_tgt > 1:
                k = min(ov_tgt, n)
                win_w[:k] *= fade_in[:k]
            if idx_i < len(starts) - 1 and ov_tgt > 1:
                k = min(ov_tgt, n)
                win_w[-k:] *= fade_out[:k]
            dst_s = int(round(st * tgt_sr / float(TARGET_SR)))
            dst_e = min(acc.size, dst_s + n)
            m = dst_e - dst_s
            if m > 0:
                acc[dst_s:dst_e] += out_seg[:m] * win_w[:m]
                wsum[dst_s:dst_e] += win_w[:m]
        raw_out = acc[:total_out] / np.maximum(wsum[:total_out], 1e-6)

    _prog(90, "施加响度融合、效果机架与后处理…")
    in_tgt = _resample_np(wav_16k, TARGET_SR, tgt_sr) if rms_mix < 0.999 else None
    final_wav = apply_post_dsp(
        raw_out, tgt_sr, in_tgt,
        rms_mix_rate=rms_mix, deess=deess, eq_high_db=eq_db,
        voice_sim=voice_sim, fx_rack_state=fx_rack_state, output_gain=out_gain,
    )
    _check_cancel()
    _prog(100, "离线变声完成（%.1f 秒 · %d Hz）" % (final_wav.size / float(tgt_sr), tgt_sr))
    return final_wav, tgt_sr
