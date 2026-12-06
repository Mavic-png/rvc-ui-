# -*- coding: utf-8 -*-
"""RVC Studio 内置模块化可拖拽效果机架 DSP 引擎（零第三方依赖，0 ms 额外延迟）。

支持将效果器自由拖放在 `rvc_core` 前级（修干声）或后级（润成品）：
- 可跨前后级：齿音抑制 (deesser)、三段人声 EQ (eq)、人声轻压缩 (compressor)
- 仅限 RVC 后级：小房间混响 (reverb)、语音听感 (voice_sim)、软限幅保护 (limiter)
"""
import copy
import math
import threading

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

FX_CORE_ID = "rvc_core"

FX_SPECS = {
    "deesser": {
        "id": "deesser",
        "name": "齿音抑制",
        "short": "齿音",
        "allow_pre": True,
        "allow_post": True,
        "default_enabled": True,
        "tip": "5.5–9.5 kHz 自适应齿音削峰，保留高频空气感；放后级可压 RVC 齿音，放前级可修刺耳原麦。",
        "params": [
            {"key": "amount", "label": "抑制强度", "min": 0.0, "max": 100.0, "default": 30.0, "step": 1.0, "unit": "%", "decimals": 0},
        ],
    },
    "eq": {
        "id": "eq",
        "name": "三段人声 EQ",
        "short": "音色 EQ",
        "allow_pre": True,
        "allow_post": True,
        "default_enabled": False,
        "tip": "低切清嗡声喷麦、3.2 kHz 提清澈咬字、6.5 kHz 柔化或提亮空气感；拖至前级可预修底麦。",
        "params": [
            {"key": "low_cut_hz", "label": "低切频率", "min": 20.0, "max": 250.0, "default": 80.0, "step": 5.0, "unit": " Hz", "decimals": 0},
            {"key": "presence_db", "label": "中高频明晰 (3.2k)", "min": -6.0, "max": 6.0, "default": 0.0, "step": 0.5, "unit": " dB", "decimals": 1},
            {"key": "high_shelf_db", "label": "高频空气感 (6.5k)", "min": -12.0, "max": 6.0, "default": 0.0, "step": 0.5, "unit": " dB", "decimals": 1},
        ],
    },
    "compressor": {
        "id": "compressor",
        "name": "人声轻压缩",
        "short": "轻压缩",
        "allow_pre": True,
        "allow_post": True,
        "default_enabled": False,
        "tip": "广播级软拐点压缩，稳住大小声动态；放前级可先压平麦声再进 RVC，放后级让成品更贴耳饱满。",
        "params": [
            {"key": "threshold_db", "label": "压缩阈值", "min": -36.0, "max": 0.0, "default": -18.0, "step": 0.5, "unit": " dB", "decimals": 1},
            {"key": "ratio", "label": "压缩比", "min": 1.2, "max": 8.0, "default": 2.5, "step": 0.1, "unit": ":1", "decimals": 1},
            {"key": "attack_ms", "label": "启动时间", "min": 2.0, "max": 50.0, "default": 10.0, "step": 1.0, "unit": " ms", "decimals": 0},
            {"key": "release_ms", "label": "释放时间", "min": 40.0, "max": 400.0, "default": 120.0, "step": 10.0, "unit": " ms", "decimals": 0},
            {"key": "makeup_db", "label": "音量补偿", "min": 0.0, "max": 12.0, "default": 2.0, "step": 0.5, "unit": " dB", "decimals": 1},
        ],
    },
    "reverb": {
        "id": "reverb",
        "name": "小房间混响",
        "short": "房间混响",
        "allow_pre": False,
        "allow_post": True,
        "default_enabled": False,
        "tip": "类 Dragonfly Small Clear Room 极轻近场空间感（200 Hz 低切防浑浊），仅支持 RVC 后级。",
        "params": [
            {"key": "wet_pct", "label": "混响干湿比", "min": 0.0, "max": 35.0, "default": 6.0, "step": 0.5, "unit": "%", "decimals": 1},
            {"key": "decay_s", "label": "房间衰减", "min": 0.12, "max": 1.20, "default": 0.22, "step": 0.02, "unit": " s", "decimals": 2},
            {"key": "predelay_ms", "label": "预延迟", "min": 0.0, "max": 40.0, "default": 4.0, "step": 1.0, "unit": " ms", "decimals": 0},
            {"key": "high_cut_hz", "label": "高频阻尼", "min": 2500.0, "max": 12000.0, "default": 6000.0, "step": 250.0, "unit": " Hz", "decimals": 0},
        ],
    },
    "voice_sim": {
        "id": "voice_sim",
        "name": "语音听感",
        "short": "语音听感",
        "allow_pre": False,
        "allow_post": True,
        "default_enabled": False,
        "tip": "轻度通讯频响与暖饱和，降低 AI 贴耳生硬感；仅支持放在 RVC 后级。",
        "params": [
            {"key": "amount", "label": "听感混合", "min": 0.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%", "decimals": 0},
        ],
    },
    "limiter": {
        "id": "limiter",
        "name": "软限幅保护",
        "short": "软限幅",
        "allow_pre": False,
        "allow_post": True,
        "default_enabled": True,
        "tip": "逐采样平滑软拐点防削波，建议放在效果链最末端保护耳朵不炸麦。",
        "params": [
            {"key": "ceiling_db", "label": "天花板上限", "min": -6.0, "max": -0.3, "default": -0.5, "step": 0.1, "unit": " dB", "decimals": 1},
        ],
    },
}

DEFAULT_ORDER = [
    FX_CORE_ID,
    "deesser",
    "eq",
    "compressor",
    "reverb",
    "voice_sim",
    "limiter",
]

FX_PRESETS = {
    "default": {
        "label": "原汁原味（默认）",
        "order": [FX_CORE_ID, "deesser", "eq", "compressor", "reverb", "voice_sim", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 30.0},
            "eq": {"enabled": False, "low_cut_hz": 80.0, "presence_db": 0.0, "high_shelf_db": 0.0},
            "compressor": {"enabled": False, "threshold_db": -18.0, "ratio": 2.5, "attack_ms": 10.0, "release_ms": 120.0, "makeup_db": 2.0},
            "reverb": {"enabled": False, "wet_pct": 6.0, "decay_s": 0.22, "predelay_ms": 4.0, "high_cut_hz": 6000.0},
            "voice_sim": {"enabled": False, "amount": 0.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "chat_clean": {
        "label": "连麦清透（轻压缩 + 5% 小房间）",
        "order": [FX_CORE_ID, "deesser", "compressor", "reverb", "eq", "voice_sim", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 25.0},
            "eq": {"enabled": False, "low_cut_hz": 80.0, "presence_db": 0.0, "high_shelf_db": 0.0},
            "compressor": {"enabled": True, "threshold_db": -18.0, "ratio": 2.2, "attack_ms": 10.0, "release_ms": 120.0, "makeup_db": 1.5},
            "reverb": {"enabled": True, "wet_pct": 5.0, "decay_s": 0.20, "predelay_ms": 4.0, "high_cut_hz": 6000.0},
            "voice_sim": {"enabled": False, "amount": 0.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "stream_warm": {
        "label": "直播主播（前级低切 + 润色压缩 + 7% 暖房）",
        "order": ["eq", FX_CORE_ID, "deesser", "compressor", "reverb", "voice_sim", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 25.0},
            "eq": {"enabled": True, "low_cut_hz": 90.0, "presence_db": 0.5, "high_shelf_db": 0.0},
            "compressor": {"enabled": True, "threshold_db": -20.0, "ratio": 2.8, "attack_ms": 8.0, "release_ms": 140.0, "makeup_db": 2.5},
            "reverb": {"enabled": True, "wet_pct": 7.0, "decay_s": 0.26, "predelay_ms": 5.0, "high_cut_hz": 5800.0},
            "voice_sim": {"enabled": False, "amount": 0.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "pre_comp_dry": {
        "label": "前级稳声干音（先压缩再进 RVC）",
        "order": ["compressor", FX_CORE_ID, "deesser", "eq", "reverb", "voice_sim", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 25.0},
            "eq": {"enabled": False, "low_cut_hz": 80.0, "presence_db": 0.0, "high_shelf_db": 0.0},
            "compressor": {"enabled": True, "threshold_db": -22.0, "ratio": 2.5, "attack_ms": 8.0, "release_ms": 110.0, "makeup_db": 2.0},
            "reverb": {"enabled": False, "wet_pct": 5.0, "decay_s": 0.20, "predelay_ms": 4.0, "high_cut_hz": 6000.0},
            "voice_sim": {"enabled": False, "amount": 0.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "comms_game": {
        "label": "游戏开黑通讯（自然贴麦防爆音）",
        "order": [FX_CORE_ID, "deesser", "compressor", "voice_sim", "reverb", "eq", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 30.0},
            "eq": {"enabled": False, "low_cut_hz": 80.0, "presence_db": 0.0, "high_shelf_db": 0.0},
            "compressor": {"enabled": True, "threshold_db": -18.0, "ratio": 2.6, "attack_ms": 6.0, "release_ms": 100.0, "makeup_db": 2.0},
            "reverb": {"enabled": True, "wet_pct": 3.5, "decay_s": 0.18, "predelay_ms": 3.0, "high_cut_hz": 5500.0},
            "voice_sim": {"enabled": True, "amount": 25.0},
            "limiter": {"enabled": True, "ceiling_db": -0.8},
        },
    },
}


def normalize_order(order):
    """校验并规范化效果链顺序：确保全部模块唯一存在，且仅限后级模块绝不位于 rvc_core 之前。"""
    valid_ids = set(FX_SPECS.keys()) | {FX_CORE_ID}
    cleaned = []
    seen = set()
    for mid in (order or DEFAULT_ORDER):
        if mid in valid_ids and mid not in seen:
            cleaned.append(mid)
            seen.add(mid)
    for mid in DEFAULT_ORDER:
        if mid not in seen:
            cleaned.append(mid)
            seen.add(mid)
    core_idx = cleaned.index(FX_CORE_ID)
    pre = []
    post_forced = []
    for mid in cleaned[:core_idx]:
        if FX_SPECS[mid]["allow_pre"]:
            pre.append(mid)
        else:
            post_forced.append(mid)
    post = post_forced + cleaned[core_idx + 1:]
    return pre + [FX_CORE_ID] + post


def default_rack_state():
    """返回默认机架完整状态字典（深拷贝安全）。"""
    mods = {}
    for mid, spec in FX_SPECS.items():
        m = {"enabled": bool(spec["default_enabled"])}
        for p in spec["params"]:
            m[p["key"]] = float(p["default"])
        mods[mid] = m
    return {
        "master_enabled": True,
        "order": list(DEFAULT_ORDER),
        "modules": mods,
    }


def normalize_state(raw):
    """将任意持久化的字典安全规范化为完整合法的机架状态。"""
    base = default_rack_state()
    if not isinstance(raw, dict):
        return base
    base["master_enabled"] = bool(raw.get("master_enabled", True))
    base["order"] = normalize_order(raw.get("order"))
    raw_mods = raw.get("modules") if isinstance(raw.get("modules"), dict) else {}
    for mid, spec in FX_SPECS.items():
        rm = raw_mods.get(mid) if isinstance(raw_mods.get(mid), dict) else {}
        dst = base["modules"][mid]
        if "enabled" in rm:
            dst["enabled"] = bool(rm["enabled"])
        for p in spec["params"]:
            k = p["key"]
            if k in rm:
                try:
                    v = float(rm[k])
                except (TypeError, ValueError):
                    continue
                dst[k] = max(float(p["min"]), min(float(p["max"]), v))
    return base


def _biquad_peaking(fc, gain_db, q, sr):
    """RBJ Audio EQ Cookbook Peaking EQ（返回 1x6 SOS 行）。"""
    fc = max(20.0, min(float(fc), sr * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, float(q)))
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf(fc, gain_db, slope, sr):
    """RBJ Audio EQ Cookbook High-Shelf EQ（返回 1x6 SOS 行）。"""
    fc = max(200.0, min(float(fc), sr * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt(max(1e-6, (a + 1.0 / a) * (1.0 / max(0.1, float(slope)) - 1.0) + 2.0))
    sq = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + sq)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - sq)
    a0 = (a + 1.0) - (a - 1.0) * cos_w + sq
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w)
    a2 = (a + 1.0) - (a - 1.0) * cos_w - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class _DeEsserNode:
    """5.5–9.5 kHz 自适应齿音抑制。"""

    def __init__(self, sr):
        self.sr = 0
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        nyq = sr * 0.5
        lo = min(5500.0, nyq * 0.55)
        hi = min(9500.0, nyq * 0.88)
        self.bp = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        self.alpha_fast = 1.0 - math.exp(-1.0 / (0.003 * sr))
        self.alpha_broad = 1.0 - math.exp(-1.0 / (0.025 * sr))
        self.alpha_g = 1.0 - math.exp(-1.0 / (0.045 * sr))
        self.reset()

    def reset(self):
        self.zi_bp = np.zeros((self.bp.shape[0], 2), dtype=np.float64)
        self.sib_zi = np.zeros(1, dtype=np.float64)
        self.full_zi = np.zeros(1, dtype=np.float64)
        self.gain_zi = np.array([1.0 - self.alpha_g], dtype=np.float64)

    def process(self, x, params, sr):
        amt = float(params.get("amount", 0.0)) / 100.0
        if amt <= 0.001 or x.size == 0:
            return x
        self._init_sr(sr)
        x64 = np.asarray(x, dtype=np.float64)
        sib, self.zi_bp = sosfilt(self.bp, x64, zi=self.zi_bp)
        sib_env, self.sib_zi = lfilter([self.alpha_fast], [1.0, -(1.0 - self.alpha_fast)], np.abs(sib), zi=self.sib_zi)
        full_env, self.full_zi = lfilter([self.alpha_broad], [1.0, -(1.0 - self.alpha_broad)], np.abs(x64), zi=self.full_zi)
        thr = np.maximum(0.006, 0.20 * full_env)
        excess = np.maximum(sib_env - thr, 0.0) / (sib_env + 1e-6)
        gain = np.power(10.0, -(12.0 * amt * excess) / 20.0)
        gain, self.gain_zi = lfilter([self.alpha_g], [1.0, -(1.0 - self.alpha_g)], gain, zi=self.gain_zi)
        return (x64 - sib * (1.0 - gain)).astype(np.float32)


class _VocalEQNode:
    """零延迟三段人声 EQ（低切 + 3.2 kHz 明晰度 + 6.5 kHz 高频架式）。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self._sig = None
        self._sos = None
        self._zi = None

    def reset(self):
        if self._sos is not None:
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def _rebuild(self, low_cut, pres_db, shelf_db, sr):
        sig = (int(sr), round(low_cut, 1), round(pres_db, 2), round(shelf_db, 2))
        if sig == self._sig:
            return
        self._sig = sig
        self.sr = int(sr)
        blocks = []
        if low_cut > 25.0:
            blocks.append(butter(2, min(low_cut, sr * 0.4), btype="highpass", fs=sr, output="sos"))
        if abs(pres_db) >= 0.05:
            blocks.append(_biquad_peaking(3200.0, pres_db, 1.1, sr))
        if abs(shelf_db) >= 0.05:
            blocks.append(_biquad_high_shelf(6500.0, shelf_db, 0.707, sr))
        if not blocks:
            self._sos = None
            self._zi = None
            return
        new_sos = np.vstack(blocks)
        if self._zi is None or self._zi.shape[0] != new_sos.shape[0]:
            self._zi = np.zeros((new_sos.shape[0], 2), dtype=np.float64)
        self._sos = new_sos

    def process(self, x, params, sr):
        if x.size == 0:
            return x
        low_cut = float(params.get("low_cut_hz", 80.0))
        pres_db = float(params.get("presence_db", 0.0))
        shelf_db = float(params.get("high_shelf_db", 0.0))
        self._rebuild(low_cut, pres_db, shelf_db, sr)
        if self._sos is None:
            return x
        y, self._zi = sosfilt(self._sos, np.asarray(x, dtype=np.float64), zi=self._zi)
        return y.astype(np.float32)


class _CompressorNode:
    """广播级软拐点（6 dB Soft-Knee）人声压缩器，零 Python 逐采样循环，实时输出 GR dB。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self.last_gr_db = 0.0
        self.reset()

    def reset(self):
        self.env_fast_zi = np.zeros(1, dtype=np.float64)
        self.env_slow_zi = np.zeros(1, dtype=np.float64)
        self.gr_zi = np.zeros(1, dtype=np.float64)
        self.last_gr_db = 0.0

    def process(self, x, params, sr):
        if x.size == 0:
            return x
        sr = max(8000, int(sr))
        self.sr = sr
        thr = float(params.get("threshold_db", -18.0))
        ratio = max(1.0, float(params.get("ratio", 2.5)))
        atk_s = max(0.001, float(params.get("attack_ms", 10.0)) / 1000.0)
        rel_s = max(0.010, float(params.get("release_ms", 120.0)) / 1000.0)
        makeup_db = float(params.get("makeup_db", 0.0))

        x64 = np.asarray(x, dtype=np.float64)
        pwr = x64 * x64
        a_atk = 1.0 - math.exp(-1.0 / (atk_s * sr))
        a_rel = 1.0 - math.exp(-1.0 / (rel_s * sr))
        env_f, self.env_fast_zi = lfilter([a_atk], [1.0, -(1.0 - a_atk)], pwr, zi=self.env_fast_zi)
        env_s, self.env_slow_zi = lfilter([a_rel], [1.0, -(1.0 - a_rel)], pwr, zi=self.env_slow_zi)
        env = np.maximum(np.maximum(env_f, env_s), 1e-10)
        env_db = 10.0 * np.log10(env)

        knee = 6.0
        half_k = knee * 0.5
        slope = (1.0 / ratio) - 1.0
        diff = env_db - thr
        gr_db = np.zeros_like(env_db)
        in_knee = (diff > -half_k) & (diff < half_k)
        above = diff >= half_k
        if np.any(in_knee):
            d_k = diff[in_knee] + half_k
            gr_db[in_knee] = slope * (d_k * d_k) / (2.0 * knee)
        if np.any(above):
            gr_db[above] = slope * diff[above]

        a_sm = 1.0 - math.exp(-1.0 / (0.003 * sr))
        gr_db, self.gr_zi = lfilter([a_sm], [1.0, -(1.0 - a_sm)], gr_db, zi=self.gr_zi)
        self.last_gr_db = float(np.min(gr_db))
        gain = np.power(10.0, (gr_db + makeup_db) / 20.0)
        return (x64 * gain).astype(np.float32)


def _ring_read(buf, pos, step):
    d = buf.shape[0]
    if pos + step <= d:
        return buf[pos:pos + step]
    k = d - pos
    return np.concatenate((buf[pos:], buf[:step - k]))


def _ring_write(buf, pos, vals):
    d = buf.shape[0]
    step = vals.shape[0]
    if pos + step <= d:
        buf[pos:pos + step] = vals
    else:
        k = d - pos
        buf[pos:] = vals[:k]
        buf[:step - k] = vals[k:]


class _RoomReverbNode:
    """向量化 Schroeder/Freeverb 近场小房间混响（200 Hz 低切 + 高切阻尼 + 4 梳状 + 2 全通，0 ms 额外延迟）。"""

    _COMB_BASE_48K = (1213, 1361, 1487, 1621)
    _AP_BASE_48K = (241, 353)

    def __init__(self, sr):
        self.sr = 0
        self._hc_sig = None
        self._lp_sos = None
        self._lp_zi = None
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        scale = float(sr) / 48000.0
        self.hp_sos = butter(2, min(200.0, sr * 0.4), btype="highpass", fs=sr, output="sos")
        self.comb_delays = [max(128, int(round(d * scale))) for d in self._COMB_BASE_48K]
        self.ap_delays = [max(64, int(round(d * scale))) for d in self._AP_BASE_48K]
        self.max_pre = max(16, int(round(0.05 * sr)))
        self._hc_sig = None
        self.reset()

    def reset(self):
        self.hp_zi = np.zeros((self.hp_sos.shape[0], 2), dtype=np.float64)
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2), dtype=np.float64) if self._lp_sos is not None else None
        self.pre_buf = np.zeros(self.max_pre, dtype=np.float64)
        self.pre_pos = 0
        self.comb_bufs = [np.zeros(d, dtype=np.float64) for d in self.comb_delays]
        self.comb_pos = [0] * len(self.comb_delays)
        self.comb_lp_zi = [np.zeros(1, dtype=np.float64) for _ in self.comb_delays]
        self.ap_bufs = [np.zeros(d, dtype=np.float64) for d in self.ap_delays]
        self.ap_pos = [0] * len(self.ap_delays)
        self._tail_quiet = True

    def _ensure_highcut(self, hc_hz):
        sig = (self.sr, round(float(hc_hz), 0))
        if sig == self._hc_sig:
            return
        self._hc_sig = sig
        fc = max(800.0, min(float(hc_hz), self.sr * 0.45))
        self._lp_sos = butter(2, fc, btype="lowpass", fs=self.sr, output="sos")
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2), dtype=np.float64)

    def process(self, x, params, sr):
        wet_pct = float(params.get("wet_pct", 0.0))
        if wet_pct <= 0.05 or x.size == 0:
            return x
        self._init_sr(sr)
        x64 = np.asarray(x, dtype=np.float64)
        in_peak = float(np.max(np.abs(x64)))
        if in_peak < 1e-6 and self._tail_quiet:
            return x
        self._ensure_highcut(float(params.get("high_cut_hz", 6000.0)))
        wet_in, self.hp_zi = sosfilt(self.hp_sos, x64, zi=self.hp_zi)
        wet_in, self._lp_zi = sosfilt(self._lp_sos, wet_in, zi=self._lp_zi)

        pre_d = min(self.max_pre - 1, max(0, int(round(float(params.get("predelay_ms", 4.0)) * 0.001 * self.sr))))
        if pre_d > 0:
            n = wet_in.shape[0]
            delayed = np.empty(n, dtype=np.float64)
            i = 0
            while i < n:
                step = min(n - i, pre_d)
                rpos = (self.pre_pos - pre_d) % self.max_pre
                delayed[i:i + step] = _ring_read(self.pre_buf, rpos, step)
                _ring_write(self.pre_buf, self.pre_pos, wet_in[i:i + step])
                self.pre_pos = (self.pre_pos + step) % self.max_pre
                i += step
            wet_in = delayed

        decay_s = max(0.08, float(params.get("decay_s", 0.22)))
        damp = 0.28
        n = wet_in.shape[0]
        wet_sum = np.zeros(n, dtype=np.float64)
        for ci, d in enumerate(self.comb_delays):
            g = min(0.95, 10.0 ** (-3.0 * float(d) / (float(self.sr) * decay_s)))
            buf = self.comb_bufs[ci]
            pos = self.comb_pos[ci]
            zi = self.comb_lp_zi[ci]
            i = 0
            while i < n:
                step = min(n - i, d)
                del_s = _ring_read(buf, pos, step)
                flt, zi = lfilter([1.0 - damp], [1.0, -damp], del_s, zi=zi)
                out_c = wet_in[i:i + step] + g * flt
                _ring_write(buf, pos, out_c)
                wet_sum[i:i + step] += out_c
                pos = (pos + step) % d
                i += step
            self.comb_pos[ci] = pos
            self.comb_lp_zi[ci] = zi

        diff = wet_sum * (0.25)
        for ai, d in enumerate(self.ap_delays):
            buf = self.ap_bufs[ai]
            pos = self.ap_pos[ai]
            out_ap = np.empty(n, dtype=np.float64)
            i = 0
            while i < n:
                step = min(n - i, d)
                v_del = _ring_read(buf, pos, step)
                v_cur = diff[i:i + step] + 0.5 * v_del
                out_ap[i:i + step] = v_del - 0.5 * v_cur
                _ring_write(buf, pos, v_cur)
                pos = (pos + step) % d
                i += step
            self.ap_pos[ai] = pos
            diff = out_ap

        wet_gain = wet_pct / 100.0
        self._tail_quiet = (in_peak < 1e-6) and (float(np.max(np.abs(diff))) < 3e-5)
        return (x64 + wet_gain * diff).astype(np.float32)


class _VoiceSimNode:
    """轻度语音通讯听感（320–3400 Hz 带通 + 1.8 kHz 轻微临场 + 柔饱和）。"""

    def __init__(self, sr):
        self.sr = 0
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        nyq = sr * 0.5
        self.bp = butter(2, [min(320.0, nyq * 0.2), min(3400.0, nyq * 0.85)], btype="bandpass", fs=sr, output="sos")
        self.pres = _biquad_peaking(1800.0, 2.5, 1.2, sr)
        self.reset()

    def reset(self):
        self.bp_zi = np.zeros((self.bp.shape[0], 2), dtype=np.float64)
        self.pr_zi = np.zeros((self.pres.shape[0], 2), dtype=np.float64)

    def process(self, x, params, sr):
        mix = float(params.get("amount", 0.0)) / 100.0
        if mix <= 0.001 or x.size == 0:
            return x
        self._init_sr(sr)
        x64 = np.asarray(x, dtype=np.float64)
        w, self.bp_zi = sosfilt(self.bp, x64, zi=self.bp_zi)
        w, self.pr_zi = sosfilt(self.pres, w, zi=self.pr_zi)
        w = np.tanh(w * 1.25) / 1.25
        return ((1.0 - mix) * x64 + mix * w).astype(np.float32)


class _SoftLimiterNode:
    """逐采样平滑软拐点限幅器，实时记录削峰衰减 GR dB。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self.last_gr_db = 0.0

    def reset(self):
        self.last_gr_db = 0.0

    def process(self, x, params, sr):
        if x.size == 0:
            return x
        ceil_db = max(-6.0, min(-0.1, float(params.get("ceiling_db", -0.5))))
        ceil = 10.0 ** (ceil_db / 20.0)
        knee = ceil * 0.84
        ax = np.abs(x)
        peak = float(np.max(ax))
        if peak <= knee:
            self.last_gr_db = 0.0
            return x
        y = x.astype(np.float32, copy=True)
        mask = ax > knee
        span = max(1e-4, ceil - knee)
        over = ax[mask] - knee
        mag = knee + span * np.tanh(over / span)
        y[mask] = np.sign(x[mask]) * mag
        gr = float(np.min(mag / np.maximum(ax[mask], 1e-9)))
        self.last_gr_db = 20.0 * math.log10(max(1e-4, gr))
        return y


class FxRack:
    """跨 RVC 前后级模块化效果机架（线程安全热重排与实时调参）。"""

    def __init__(self, samplerate=48000):
        self.sr = max(8000, int(samplerate))
        self._lock = threading.Lock()
        self._state = default_rack_state()
        self._nodes = {
            "deesser": _DeEsserNode(self.sr),
            "eq": _VocalEQNode(self.sr),
            "compressor": _CompressorNode(self.sr),
            "reverb": _RoomReverbNode(self.sr),
            "voice_sim": _VoiceSimNode(self.sr),
            "limiter": _SoftLimiterNode(self.sr),
        }

    def set_samplerate(self, sr):
        sr = max(8000, int(sr))
        with self._lock:
            self.sr = sr
            for n in self._nodes.values():
                n.reset()

    def reset(self):
        with self._lock:
            for n in self._nodes.values():
                n.reset()

    def get_state(self):
        with self._lock:
            return copy.deepcopy(self._state)

    def set_state(self, raw_state):
        new_st = normalize_state(raw_state)
        with self._lock:
            old_order = self._state["order"]
            old_core = old_order.index(FX_CORE_ID)
            new_core = new_st["order"].index(FX_CORE_ID)
            old_pre = set(old_order[:old_core])
            new_pre = set(new_st["order"][:new_core])
            # 若模块跨 RVC 前后级迁移，或从禁用切启用，自动重置滤波器历史状态防咔哒
            for mid, node in self._nodes.items():
                was_en = bool(self._state["modules"][mid].get("enabled", False))
                now_en = bool(new_st["modules"][mid].get("enabled", False))
                if (mid in old_pre) != (mid in new_pre) or (not was_en and now_en):
                    node.reset()
            self._state = new_st
            return copy.deepcopy(self._state)

    def update_module(self, mid, **kwargs):
        with self._lock:
            if mid not in self._state["modules"]:
                return
            st = copy.deepcopy(self._state)
            st["modules"][mid].update(kwargs)
        self.set_state(st)

    def get_meters(self):
        with self._lock:
            comp_en = self._state["master_enabled"] and self._state["modules"]["compressor"]["enabled"]
            lim_en = self._state["master_enabled"] and self._state["modules"]["limiter"]["enabled"]
            return {
                "compressor_gr_db": float(self._nodes["compressor"].last_gr_db) if comp_en else 0.0,
                "limiter_gr_db": float(self._nodes["limiter"].last_gr_db) if lim_en else 0.0,
            }

    def _run_chain(self, x, ids, sr):
        y = x
        mods = self._state["modules"]
        for mid in ids:
            m = mods.get(mid)
            if not m or not m.get("enabled", False):
                continue
            y = self._nodes[mid].process(y, m, sr)
        return y

    def process_pre(self, x, sr=None):
        if x is None or x.size == 0:
            return x
        with self._lock:
            if not self._state["master_enabled"]:
                return x
            order = self._state["order"]
            pre_ids = order[:order.index(FX_CORE_ID)]
            if not pre_ids:
                return x
            return self._run_chain(x, pre_ids, int(sr or self.sr))

    def process_post(self, x, sr=None):
        if x is None or x.size == 0:
            return x
        with self._lock:
            if not self._state["master_enabled"]:
                return x
            order = self._state["order"]
            post_ids = order[order.index(FX_CORE_ID) + 1:]
            if not post_ids:
                return x
            return self._run_chain(x, post_ids, int(sr or self.sr))
