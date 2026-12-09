# -*- coding: utf-8 -*-
"""RVC Studio 内置模块化可拖拽效果机架 DSP 引擎（12 款广播级人声效果器，零第三方依赖，0 ms 额外延迟）。

支持动态挂载/卸载效果器，并将可跨级模块自由拖放至 `rvc_core` 前级（修干声）或后级（润成品）。
"""
import copy
import math
import threading

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

FX_CORE_ID = "rvc_core"

FX_CATEGORIES = [
    ("all", "全部效果"),
    ("dynamics", "动态与修复"),
    ("tone", "音色修饰"),
    ("space", "空间与氛围"),
    ("creative", "创意特效"),
]

# 分类点缀色（兼顾暖纸浅色与炭黑夜间的高级低饱和色调）
FX_CAT_COLORS = {
    "dynamics": "#10B981",  # 翠绿
    "tone": "#3B82F6",      # 靛蓝
    "space": "#8B5CF6",     # 紫罗兰
    "creative": "#F59E0B",  # 琥珀
}

FX_SPECS = {
    "gate": {
        "id": "gate", "name": "智能噪声门", "short": "噪声门", "category": "dynamics",
        "desc": "平滑切除不说话时的键盘/呼吸底噪",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "带滞回与平滑释放的独立门限；放前级可二次斩键盘底噪，放后级可压静默残留。",
        "params": [
            {"key": "threshold_db", "label": "开启阈值", "min": -60.0, "max": -15.0, "default": -42.0, "step": 1.0, "unit": " dB", "decimals": 0},
            {"key": "hold_ms", "label": "保持时间", "min": 20.0, "max": 400.0, "default": 140.0, "step": 10.0, "unit": " ms", "decimals": 0},
            {"key": "release_ms", "label": "平滑释放", "min": 20.0, "max": 300.0, "default": 90.0, "step": 10.0, "unit": " ms", "decimals": 0},
            {"key": "floor_db", "label": "衰减深度", "min": -60.0, "max": -6.0, "default": -36.0, "step": 2.0, "unit": " dB", "decimals": 0},
        ],
    },
    "compressor": {
        "id": "compressor", "name": "人声轻压缩", "short": "轻压缩", "category": "dynamics",
        "desc": "广播级软拐点，稳住大小声更贴耳",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "6 dB 软拐点平滑压缩；放前级可先压稳原麦再进 RVC，放后级让成品主播感更饱满。",
        "params": [
            {"key": "threshold_db", "label": "压缩阈值", "min": -36.0, "max": 0.0, "default": -18.0, "step": 0.5, "unit": " dB", "decimals": 1},
            {"key": "ratio", "label": "压缩比", "min": 1.2, "max": 8.0, "default": 2.5, "step": 0.1, "unit": ":1", "decimals": 1},
            {"key": "attack_ms", "label": "启动时间", "min": 2.0, "max": 50.0, "default": 10.0, "step": 1.0, "unit": " ms", "decimals": 0},
            {"key": "release_ms", "label": "释放时间", "min": 40.0, "max": 400.0, "default": 120.0, "step": 10.0, "unit": " ms", "decimals": 0},
            {"key": "makeup_db", "label": "音量补偿", "min": 0.0, "max": 12.0, "default": 2.0, "step": 0.5, "unit": " dB", "decimals": 1},
        ],
    },
    "deesser": {
        "id": "deesser", "name": "齿音抑制", "short": "齿音抑制", "category": "dynamics",
        "desc": "精准压制 s/sh 刺耳齿音保留空气感",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "5.5–9.5 kHz 自适应齿音动态削峰，不伤正常高频空气感。",
        "params": [
            {"key": "amount", "label": "抑制强度", "min": 0.0, "max": 100.0, "default": 30.0, "step": 1.0, "unit": "%", "decimals": 0},
        ],
    },
    "limiter": {
        "id": "limiter", "name": "软限幅保护", "short": "软限幅", "category": "dynamics",
        "desc": "逐采样防削波爆音，保护耳朵不炸麦",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "平滑软拐点天花板限幅，建议挂在效果链最末端守住输出峰值。",
        "params": [
            {"key": "ceiling_db", "label": "天花板上限", "min": -6.0, "max": -0.3, "default": -0.5, "step": 0.1, "unit": " dB", "decimals": 1},
        ],
    },
    "eq": {
        "id": "eq", "name": "三段人声 EQ", "short": "三段 EQ", "category": "tone",
        "desc": "低切清嗡声 + 中高频明晰 + 高频柔化",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "低切清喷麦低频、3.2 kHz 提清澈咬字、6.5 kHz 提亮或柔化高频；可跨前后级。",
        "params": [
            {"key": "low_cut_hz", "label": "低切频率", "min": 20.0, "max": 250.0, "default": 80.0, "step": 5.0, "unit": " Hz", "decimals": 0},
            {"key": "presence_db", "label": "中高频明晰 (3.2k)", "min": -6.0, "max": 6.0, "default": 0.0, "step": 0.5, "unit": " dB", "decimals": 1},
            {"key": "high_shelf_db", "label": "高频空气感 (6.5k)", "min": -12.0, "max": 6.0, "default": 0.0, "step": 0.5, "unit": " dB", "decimals": 1},
        ],
    },
    "exciter": {
        "id": "exciter", "name": "高频激励器", "short": "空气激励", "category": "tone",
        "desc": "补足偶次泛音，营造清透电容麦空气感",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "提取高频做轻柔偶次谐波激励后回混，专治发闷发暗的女声模型，瞬间变通透。",
        "params": [
            {"key": "amount", "label": "激励强度", "min": 0.0, "max": 100.0, "default": 28.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "freq_hz", "label": "激励起点", "min": 2500.0, "max": 8500.0, "default": 4500.0, "step": 250.0, "unit": " Hz", "decimals": 0},
            {"key": "drive", "label": "泛音亮泽", "min": 1.0, "max": 4.0, "default": 2.0, "step": 0.1, "unit": "x", "decimals": 1},
        ],
    },
    "warmth": {
        "id": "warmth", "name": "电子管暖声", "short": "暖声饱和", "category": "tone",
        "desc": "柔和模拟饱和 + 温暖厚度，去数码冷感",
        "allow_pre": True, "allow_post": True, "default_enabled": True,
        "tip": "轻度电子管偶次谐波与 220 Hz 润度修饰，消除 AI 声音偏冷偏尖的数码塑料感。",
        "params": [
            {"key": "drive", "label": "电子管润度", "min": 0.0, "max": 100.0, "default": 30.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "body_db", "label": "低中频厚度", "min": 0.0, "max": 6.0, "default": 1.5, "step": 0.5, "unit": " dB", "decimals": 1},
            {"key": "mix", "label": "干湿混合", "min": 0.0, "max": 100.0, "default": 45.0, "step": 1.0, "unit": "%", "decimals": 0},
        ],
    },
    "reverb": {
        "id": "reverb", "name": "小房间混响", "short": "小房间", "category": "space",
        "desc": "类 Dragonfly 近场空间感，去贴脸干瘪",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "200 Hz 低切 + 高切阻尼近场短混响，极轻 4%–8% 就能让连麦声音极其自然不糊字。",
        "params": [
            {"key": "wet_pct", "label": "混响干湿比", "min": 0.0, "max": 35.0, "default": 6.0, "step": 0.5, "unit": "%", "decimals": 1},
            {"key": "decay_s", "label": "房间衰减", "min": 0.12, "max": 1.20, "default": 0.22, "step": 0.02, "unit": " s", "decimals": 2},
            {"key": "predelay_ms", "label": "预延迟", "min": 0.0, "max": 40.0, "default": 4.0, "step": 1.0, "unit": " ms", "decimals": 0},
            {"key": "high_cut_hz", "label": "高频阻尼", "min": 2500.0, "max": 12000.0, "default": 6000.0, "step": 250.0, "unit": " Hz", "decimals": 0},
        ],
    },
    "hall_reverb": {
        "id": "hall_reverb", "name": "大厅唱歌混响", "short": "唱歌大厅", "category": "space",
        "desc": "宽阔顺滑 KTV / 演播厅长尾混响",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "6 梳状 + 3 全通宽阔空间混响，专为直播清唱、翻唱与氛围感朗诵调校（仅后级）。",
        "params": [
            {"key": "wet_pct", "label": "湿声比例", "min": 0.0, "max": 50.0, "default": 16.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "decay_s", "label": "大厅尾音", "min": 0.50, "max": 3.50, "default": 1.40, "step": 0.05, "unit": " s", "decimals": 2},
            {"key": "predelay_ms", "label": "预延迟", "min": 0.0, "max": 60.0, "default": 18.0, "step": 2.0, "unit": " ms", "decimals": 0},
            {"key": "high_cut_hz", "label": "尾音柔化", "min": 2000.0, "max": 10000.0, "default": 4800.0, "step": 250.0, "unit": " Hz", "decimals": 0},
        ],
    },
    "delay": {
        "id": "delay", "name": "音乐回声延迟", "short": "回声延迟", "category": "space",
        "desc": "带高切阻尼的顺滑 Echo，唱歌拖尾必备",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "反馈回路自带 3.5 kHz 柔化低通，防止回声与主声打架，适合唱歌或节目整活。",
        "params": [
            {"key": "time_ms", "label": "回声间隔", "min": 80.0, "max": 500.0, "default": 240.0, "step": 10.0, "unit": " ms", "decimals": 0},
            {"key": "feedback_pct", "label": "回声次数", "min": 0.0, "max": 65.0, "default": 25.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "wet_pct", "label": "回声音量", "min": 0.0, "max": 45.0, "default": 12.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "tone_hz", "label": "回声柔和度", "min": 1500.0, "max": 8000.0, "default": 3500.0, "step": 250.0, "unit": " Hz", "decimals": 0},
        ],
    },
    "chorus": {
        "id": "chorus", "name": "人声加厚合唱", "short": "加厚合唱", "category": "creative",
        "desc": "微调制双轨厚度，轻开丰满、重开空灵",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "10%–18% 模拟双轨人声贴合感，30%+ 呈现二次元虚拟歌姬的梦幻宽阔感。",
        "params": [
            {"key": "mix_pct", "label": "加厚混合", "min": 0.0, "max": 50.0, "default": 16.0, "step": 1.0, "unit": "%", "decimals": 0},
            {"key": "rate_hz", "label": "调制速率", "min": 0.2, "max": 3.0, "default": 0.8, "step": 0.1, "unit": " Hz", "decimals": 1},
            {"key": "depth_ms", "label": "调制深度", "min": 1.0, "max": 8.0, "default": 3.0, "step": 0.5, "unit": " ms", "decimals": 1},
        ],
    },
    "voice_sim": {
        "id": "voice_sim", "name": "通讯 / 电台听感", "short": "语音听感", "category": "creative",
        "desc": "模拟语音频响与暖饱和，降低贴麦生硬感",
        "allow_pre": False, "allow_post": True, "default_enabled": True,
        "tip": "轻度 20%–35% 贴近真实语音频道听感，高比例可玩复古对讲/电台风。",
        "params": [
            {"key": "amount", "label": "听感混合", "min": 0.0, "max": 100.0, "default": 25.0, "step": 1.0, "unit": "%", "decimals": 0},
        ],
    },
}

DEFAULT_ORDER = [FX_CORE_ID, "deesser", "limiter"]

FX_PRESETS = {
    "chat_clean": {
        "label": "连麦清透（轻压缩 + 5% 小房间）",
        "order": [FX_CORE_ID, "deesser", "compressor", "reverb", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 25.0},
            "compressor": {"enabled": True, "threshold_db": -18.0, "ratio": 2.2, "attack_ms": 10.0, "release_ms": 120.0, "makeup_db": 1.5},
            "reverb": {"enabled": True, "wet_pct": 5.0, "decay_s": 0.20, "predelay_ms": 4.0, "high_cut_hz": 6000.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "stream_warm": {
        "label": "直播主播（前级 EQ + 压缩 + 空气激励 + 暖房）",
        "order": ["eq", FX_CORE_ID, "deesser", "compressor", "exciter", "reverb", "limiter"],
        "modules": {
            "eq": {"enabled": True, "low_cut_hz": 90.0, "presence_db": 0.5, "high_shelf_db": 0.0},
            "deesser": {"enabled": True, "amount": 25.0},
            "compressor": {"enabled": True, "threshold_db": -20.0, "ratio": 2.8, "attack_ms": 8.0, "release_ms": 140.0, "makeup_db": 2.5},
            "exciter": {"enabled": True, "amount": 22.0, "freq_hz": 5000.0, "drive": 1.8},
            "reverb": {"enabled": True, "wet_pct": 6.5, "decay_s": 0.25, "predelay_ms": 5.0, "high_cut_hz": 5800.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "sing_ktv": {
        "label": "直播清唱 / KTV（暖声 + 大厅混响 + 轻微回声）",
        "order": [FX_CORE_ID, "deesser", "compressor", "warmth", "hall_reverb", "delay", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 25.0},
            "compressor": {"enabled": True, "threshold_db": -19.0, "ratio": 3.0, "attack_ms": 8.0, "release_ms": 140.0, "makeup_db": 2.5},
            "warmth": {"enabled": True, "drive": 25.0, "body_db": 1.0, "mix": 40.0},
            "hall_reverb": {"enabled": True, "wet_pct": 16.0, "decay_s": 1.45, "predelay_ms": 18.0, "high_cut_hz": 4800.0},
            "delay": {"enabled": True, "time_ms": 260.0, "feedback_pct": 22.0, "wet_pct": 8.0, "tone_hz": 3200.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "pre_comp_dry": {
        "label": "前级稳声干音（门限 + 压缩放前级）",
        "order": ["gate", "compressor", FX_CORE_ID, "deesser", "limiter"],
        "modules": {
            "gate": {"enabled": True, "threshold_db": -44.0, "hold_ms": 150.0, "release_ms": 90.0, "floor_db": -36.0},
            "compressor": {"enabled": True, "threshold_db": -22.0, "ratio": 2.5, "attack_ms": 8.0, "release_ms": 110.0, "makeup_db": 2.0},
            "deesser": {"enabled": True, "amount": 25.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "vtuber_air": {
        "label": "虚拟歌姬通透（空气激励 + 轻合唱 + 小房间）",
        "order": [FX_CORE_ID, "deesser", "exciter", "chorus", "reverb", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 28.0},
            "exciter": {"enabled": True, "amount": 32.0, "freq_hz": 4500.0, "drive": 2.2},
            "chorus": {"enabled": True, "mix_pct": 14.0, "rate_hz": 0.7, "depth_ms": 2.5},
            "reverb": {"enabled": True, "wet_pct": 7.0, "decay_s": 0.28, "predelay_ms": 5.0, "high_cut_hz": 6500.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
    "default": {
        "label": "极简原声（仅齿音 + 限幅）",
        "order": [FX_CORE_ID, "deesser", "limiter"],
        "modules": {
            "deesser": {"enabled": True, "amount": 30.0},
            "limiter": {"enabled": True, "ceiling_db": -0.5},
        },
    },
}


def normalize_order(order):
    """校验动态挂载顺序：保留已挂载的合法模块，确保 rvc_core 唯一存在，且仅限后级模块绝不位于其前。"""
    valid_ids = set(FX_SPECS.keys()) | {FX_CORE_ID}
    cleaned = []
    seen = set()
    src = list(order) if isinstance(order, (list, tuple)) else list(DEFAULT_ORDER)
    for mid in src:
        if mid in valid_ids and mid not in seen:
            cleaned.append(mid)
            seen.add(mid)
    if FX_CORE_ID not in seen:
        cleaned.insert(0, FX_CORE_ID)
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
    fc = max(20.0, min(float(fc), sr * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, float(q)))
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w, 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_low_shelf(fc, gain_db, slope, sr):
    fc = max(40.0, min(float(fc), sr * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt(max(1e-6, (a + 1.0 / a) * (1.0 / max(0.1, float(slope)) - 1.0) + 2.0))
    sq = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + sq)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - sq)
    a0 = (a + 1.0) + (a - 1.0) * cos_w + sq
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w)
    a2 = (a + 1.0) + (a - 1.0) * cos_w - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf(fc, gain_db, slope, sr):
    fc = max(200.0, min(float(fc), sr * 0.45))
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt(max(1e-6, (a + 1.0 / a) * (1.0 / max(0.1, float(slope)) - 1.0) + 2.0))
    sq = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + sq)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - sq)
    a0 = (a + 1.0) - (a - 1.0) * cos_w + sq
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w)
    a2 = (a + 1.0) - (a - 1.0) * cos_w - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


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


class _GateNode:
    """滞回平滑智能噪声门（向量化包络 + Hold 计数器，0 延迟）。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self.last_gr_db = 0.0
        self.reset()

    def reset(self):
        self.env_zi = np.zeros(1, dtype=np.float64)
        self._cur_gain = 1.0
        self._hold_rem = 0
        self._is_open = True
        self.last_gr_db = 0.0

    def process(self, x, params, sr):
        if x.size == 0:
            return x
        sr = max(8000, int(sr))
        self.sr = sr
        thr_db = float(params.get("threshold_db", -42.0))
        hold_n = max(1, int(round(float(params.get("hold_ms", 140.0)) * 0.001 * sr)))
        rel_s = max(0.015, float(params.get("release_ms", 90.0)) / 1000.0)
        atk_s = 0.004
        floor_lin = 10.0 ** (float(params.get("floor_db", -36.0)) / 20.0)

        x64 = np.asarray(x, dtype=np.float64)
        a_env = 1.0 - math.exp(-1.0 / (0.006 * sr))
        env, self.env_zi = lfilter([a_env], [1.0, -(1.0 - a_env)], x64 * x64, zi=self.env_zi)
        env_db = 10.0 * np.log10(np.maximum(env, 1e-10))

        # 滞回检测 + 逐采样连续指数包络（快速 4ms 软开启 + 平滑释放，消除块边界增益跳变爆音）
        step = max(16, sr // 500)
        n = x64.shape[0]
        gain = np.empty(n, dtype=np.float64)
        r_atk = math.exp(-1.0 / (atk_s * sr))
        r_rel = math.exp(-1.0 / (rel_s * sr))
        g_cur = float(self._cur_gain)
        for i in range(0, n, step):
            j = min(n, i + step)
            peak_db = float(np.max(env_db[i:j]))
            if peak_db >= thr_db:
                self._is_open = True
                self._hold_rem = hold_n
            elif self._is_open:
                if peak_db >= thr_db - 4.0:
                    self._hold_rem = hold_n
                else:
                    self._hold_rem -= (j - i)
                    if self._hold_rem <= 0:
                        self._is_open = False
                        self._hold_rem = 0
            tgt = 1.0 if self._is_open else floor_lin
            m = j - i
            if abs(g_cur - tgt) < 1e-6:
                gain[i:j] = tgt
                g_cur = tgt
            else:
                r = r_atk if tgt > g_cur else r_rel
                pows = np.power(r, np.arange(1, m + 1, dtype=np.float64))
                seg = tgt + (g_cur - tgt) * pows
                gain[i:j] = seg
                g_cur = float(seg[-1])
        self._cur_gain = g_cur
        min_g = max(1e-4, float(np.min(gain)))
        self.last_gr_db = 20.0 * math.log10(min_g)
        return (x64 * gain).astype(np.float32)


class _CompressorNode:
    """广播级 6 dB 软拐点人声压缩器，实时输出 GR dB。"""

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
        env_db = 10.0 * np.log10(np.maximum(np.maximum(env_f, env_s), 1e-10))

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
        return (x64 * np.power(10.0, (gr_db + makeup_db) / 20.0)).astype(np.float32)


class _DeEsserNode:
    def __init__(self, sr):
        self.sr = 0
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        nyq = sr * 0.5
        self.bp = butter(2, [min(5500.0, nyq * 0.55), min(9500.0, nyq * 0.88)], btype="bandpass", fs=sr, output="sos")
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


class _SoftLimiterNode:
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
        if float(np.max(ax)) <= knee:
            self.last_gr_db = 0.0
            return x
        y = x.astype(np.float32, copy=True)
        mask = ax > knee
        span = max(1e-4, ceil - knee)
        mag = knee + span * np.tanh((ax[mask] - knee) / span)
        y[mask] = np.sign(x[mask]) * mag
        gr = float(np.min(mag / np.maximum(ax[mask], 1e-9)))
        self.last_gr_db = 20.0 * math.log10(max(1e-4, gr))
        return y


class _VocalEQNode:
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
        self._rebuild(
            float(params.get("low_cut_hz", 80.0)),
            float(params.get("presence_db", 0.0)),
            float(params.get("high_shelf_db", 0.0)),
            sr,
        )
        if self._sos is None:
            return x
        y, self._zi = sosfilt(self._sos, np.asarray(x, dtype=np.float64), zi=self._zi)
        return y.astype(np.float32)


class _ExciterNode:
    """高频空气感激励器（防混叠偶次谐波：带限基频 -> 平滑偶次谐波 -> 高通回混，无相移凹陷）。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self._sig = None
        self._src_sos = None
        self._src_zi = None
        self._post_sos = None
        self._post_zi = None

    def reset(self):
        if self._src_sos is not None:
            self._src_zi = np.zeros((self._src_sos.shape[0], 2), dtype=np.float64)
        if self._post_sos is not None:
            self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

    def _rebuild(self, fc, sr):
        sig = (int(sr), round(float(fc), 0))
        if sig == self._sig:
            return
        sr_changed = (int(sr) != self.sr)
        self._sig = sig
        self.sr = int(sr)
        nyq = sr * 0.5
        f_hi = max(1800.0, min(float(fc), nyq * 0.72))
        # 基频提取严格限制在 Nyquist * 0.44 以下，确保 2 次谐波不越过奈奎斯特产生混叠电音
        f_src_lo = max(600.0, min(f_hi * 0.48, nyq * 0.30))
        f_src_hi = max(f_src_lo + 400.0, min(f_hi * 0.95, nyq * 0.44))
        f_out_hi = max(f_hi + 600.0, min(15000.0, nyq * 0.90))
        new_src = butter(2, [f_src_lo, f_src_hi], btype="bandpass", fs=sr, output="sos")
        new_post = butter(2, [f_hi, f_out_hi], btype="bandpass", fs=sr, output="sos")
        if sr_changed or self._src_zi is None or self._src_zi.shape[0] != new_src.shape[0]:
            self._src_zi = np.zeros((new_src.shape[0], 2), dtype=np.float64)
        if sr_changed or self._post_zi is None or self._post_zi.shape[0] != new_post.shape[0]:
            self._post_zi = np.zeros((new_post.shape[0], 2), dtype=np.float64)
        self._src_sos = new_src
        self._post_sos = new_post

    def process(self, x, params, sr):
        amt = float(params.get("amount", 0.0)) / 100.0
        if amt <= 0.001 or x.size == 0:
            return x
        self._rebuild(float(params.get("freq_hz", 4500.0)), sr)
        drive = max(1.0, float(params.get("drive", 2.0)))
        x64 = np.asarray(x, dtype=np.float64)
        src, self._src_zi = sosfilt(self._src_sos, x64, zi=self._src_zi)
        # C1 平滑纯偶次谐波发生器（无线性基频泄漏，不与干声产生分频点相位抵消）
        u = src * (0.65 * drive)
        even = (u * u) / (np.abs(u) + 0.12)
        harm, self._post_zi = sosfilt(self._post_sos, even, zi=self._post_zi)
        return (x64 + (0.38 * amt) * harm).astype(np.float32)


class _WarmthNode:
    """电子管暖声饱和（非对称软饱和 + 220 Hz 温暖厚度，去数码冷硬感）。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self._sig = None
        self._body_sos = None
        self._body_zi = None
        self._dc_zi = np.zeros(1, dtype=np.float64)

    def reset(self):
        if self._body_sos is not None:
            self._body_zi = np.zeros((self._body_sos.shape[0], 2), dtype=np.float64)
        self._dc_zi = np.zeros(1, dtype=np.float64)

    def _rebuild(self, body_db, sr):
        sig = (int(sr), round(float(body_db), 2))
        if sig == self._sig:
            return
        sr_changed = (int(sr) != self.sr)
        self._sig = sig
        self.sr = int(sr)
        if abs(body_db) >= 0.05:
            new_sos = _biquad_peaking(220.0, body_db, 0.9, sr)
            if sr_changed or self._body_zi is None or self._body_zi.shape[0] != new_sos.shape[0]:
                self._body_zi = np.zeros((new_sos.shape[0], 2), dtype=np.float64)
            self._body_sos = new_sos
        else:
            self._body_sos = None
            self._body_zi = None

    def process(self, x, params, sr):
        mix = float(params.get("mix", 0.0)) / 100.0
        if mix <= 0.001 or x.size == 0:
            return x
        body_db = float(params.get("body_db", 1.5))
        drv = 1.0 + 2.4 * (float(params.get("drive", 30.0)) / 100.0)
        self._rebuild(body_db, sr)
        x64 = np.asarray(x, dtype=np.float64)
        # 非对称电子管曲线产生温暖偶次谐波
        bias = 0.08 * (drv - 1.0)
        wet = (np.tanh((x64 + bias) * drv) - math.tanh(bias * drv)) / max(1e-4, math.tanh(drv))
        # 一阶去直流
        wet, self._dc_zi = lfilter([1.0, -1.0], [1.0, -0.995], wet, zi=self._dc_zi)
        if self._body_sos is not None:
            wet, self._body_zi = sosfilt(self._body_sos, wet, zi=self._body_zi)
        return ((1.0 - mix) * x64 + mix * wet).astype(np.float32)


class _SchroederReverbNode:
    """向量化 Schroeder/Freeverb 混响基类（支持小房间 4 梳+2 全通 与 大厅 6 梳+3 全通）。"""

    def __init__(self, sr, comb_base=(1213, 1361, 1487, 1621), ap_base=(241, 353), max_pre_s=0.07):
        self._comb_base = tuple(comb_base)
        self._ap_base = tuple(ap_base)
        self._max_pre_s = float(max_pre_s)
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
        self.comb_delays = [max(128, int(round(d * scale))) for d in self._comb_base]
        self.ap_delays = [max(64, int(round(d * scale))) for d in self._ap_base]
        self.max_pre = max(16, int(round(self._max_pre_s * sr)))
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
        new_lp = butter(2, fc, btype="lowpass", fs=self.sr, output="sos")
        if self._lp_zi is None or self._lp_zi.shape[0] != new_lp.shape[0]:
            self._lp_zi = np.zeros((new_lp.shape[0], 2), dtype=np.float64)
        self._lp_sos = new_lp

    def has_active_tail(self):
        return not self._tail_quiet

    def _buffers_quiet(self, thr=3e-5):
        if float(np.max(np.abs(self.pre_buf))) >= thr:
            return False
        for b in self.comb_bufs:
            if float(np.max(np.abs(b))) >= thr:
                return False
        for b in self.ap_bufs:
            if float(np.max(np.abs(b))) >= thr:
                return False
        return True

    def process(self, x, params, sr):
        wet_pct = float(params.get("wet_pct", 0.0))
        if wet_pct <= 0.05 or x.size == 0:
            if not self._tail_quiet:
                self.reset()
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
        n = wet_in.shape[0]
        if pre_d > 0:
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
        damp = 0.42
        wet_sum = np.zeros(n, dtype=np.float64)
        for ci, d in enumerate(self.comb_delays):
            g = min(0.95, 10.0 ** (-3.0 * float(d) / (float(self.sr) * decay_s)))
            buf, pos, zi = self.comb_bufs[ci], self.comb_pos[ci], self.comb_lp_zi[ci]
            sign = 1.0 if (ci % 2 == 0) else -1.0
            i = 0
            while i < n:
                step = min(n - i, d)
                del_s = _ring_read(buf, pos, step)
                flt, zi = lfilter([1.0 - damp], [1.0, -damp], del_s, zi=zi)
                _ring_write(buf, pos, wet_in[i:i + step] + g * flt)
                # 仅累加延迟后的反射信号（绝不直通 wet_in），并正负交替抵消梳状共模峰
                wet_sum[i:i + step] += sign * del_s
                pos = (pos + step) % d
                i += step
            self.comb_pos[ci], self.comb_lp_zi[ci] = pos, zi

        diff = wet_sum * (1.25 / math.sqrt(float(len(self.comb_delays))))
        for ai, d in enumerate(self.ap_delays):
            buf, pos = self.ap_bufs[ai], self.ap_pos[ai]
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

        if in_peak < 1e-6 and float(np.max(np.abs(diff))) < 3e-5 and self._buffers_quiet(3e-5):
            self.reset()
        else:
            self._tail_quiet = False
        return (x64 + (wet_pct / 100.0) * diff).astype(np.float32)


class _DelayNode:
    """向量化高频阻尼音乐回声延迟（80–500 ms，反馈自带柔化低通防打架）。"""

    def __init__(self, sr):
        self.sr = 0
        self._lp_sig = None
        self._lp_sos = None
        self._lp_zi = None
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        self.max_len = int(round(0.65 * sr))
        self._lp_sig = None
        self.reset()

    def reset(self):
        self.buf = np.zeros(self.max_len, dtype=np.float64)
        self.pos = 0
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2), dtype=np.float64) if self._lp_sos is not None else None
        self._tail_quiet = True

    def _ensure_lp(self, fc):
        sig = (self.sr, round(float(fc), 0))
        if sig == self._lp_sig:
            return
        self._lp_sig = sig
        f = max(800.0, min(float(fc), self.sr * 0.45))
        new_lp = butter(2, f, btype="lowpass", fs=self.sr, output="sos")
        if self._lp_zi is None or self._lp_zi.shape[0] != new_lp.shape[0]:
            self._lp_zi = np.zeros((new_lp.shape[0], 2), dtype=np.float64)
        self._lp_sos = new_lp

    def has_active_tail(self):
        return not self._tail_quiet

    def process(self, x, params, sr):
        wet_pct = float(params.get("wet_pct", 0.0))
        if wet_pct <= 0.05 or x.size == 0:
            if not self._tail_quiet:
                self.reset()
            return x
        self._init_sr(sr)
        x64 = np.asarray(x, dtype=np.float64)
        in_peak = float(np.max(np.abs(x64)))
        if in_peak < 1e-6 and self._tail_quiet:
            return x
        self._ensure_lp(float(params.get("tone_hz", 3500.0)))
        d = max(128, min(self.max_len - 1, int(round(float(params.get("time_ms", 240.0)) * 0.001 * self.sr))))
        fb = min(0.75, max(0.0, float(params.get("feedback_pct", 25.0)) / 100.0))
        n = x64.shape[0]
        wet = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            step = min(n - i, d)
            rpos = (self.pos - d) % self.max_len
            del_s = _ring_read(self.buf, rpos, step)
            flt, self._lp_zi = sosfilt(self._lp_sos, del_s, zi=self._lp_zi)
            wet[i:i + step] = flt
            _ring_write(self.buf, self.pos, x64[i:i + step] + fb * flt)
            self.pos = (self.pos + step) % self.max_len
            i += step
        if in_peak < 1e-6 and float(np.max(np.abs(wet))) < 3e-5 and float(np.max(np.abs(self.buf))) < 3e-5:
            self.reset()
        else:
            self._tail_quiet = False
        return (x64 + (wet_pct / 100.0) * wet).astype(np.float32)


class _ChorusNode:
    """单声道安全微调制人声加厚（Haas 区间三相位分散 + 220–4200 Hz 柔化湿声，去单声道 Flanger 金属电音感）。"""

    def __init__(self, sr):
        self.sr = 0
        self._init_sr(sr)

    def _init_sr(self, sr):
        sr = max(8000, int(sr))
        if sr == self.sr:
            return
        self.sr = sr
        nyq = sr * 0.5
        self.hist_len = max(1024, int(round(0.06 * sr)))
        # 仅对湿声保留中频主体，避免单声道高频梳状金属味与低频抵消
        self.wet_bp = butter(2, [min(220.0, nyq * 0.2), min(4200.0, nyq * 0.8)], btype="bandpass", fs=sr, output="sos")
        self.reset()

    def reset(self):
        self.hist = np.zeros(self.hist_len, dtype=np.float64)
        self.wet_bp_zi = np.zeros((self.wet_bp.shape[0], 2), dtype=np.float64)
        self.phase = 0.0

    def process(self, x, params, sr):
        mix = float(params.get("mix_pct", 0.0)) / 100.0
        if mix <= 0.001 or x.size == 0:
            return x
        self._init_sr(sr)
        rate = max(0.1, float(params.get("rate_hz", 0.8)))
        # 限制单声道调制深度防止颤音/电子感，落在 19–28 ms 哈斯自然加厚区
        depth_s = max(0.3, min(4.5, float(params.get("depth_ms", 3.0)) * 0.55)) * 0.001 * self.sr
        base_d = max(depth_s + 4.0, 0.019 * self.sr)
        x64 = np.asarray(x, dtype=np.float64)
        n = x64.shape[0]
        ext = np.concatenate((self.hist, x64))
        idx = np.arange(n, dtype=np.float64)
        ph = self.phase + 2.0 * math.pi * rate * idx / float(self.sr)
        self.phase = float((self.phase + 2.0 * math.pi * rate * n / float(self.sr)) % (2.0 * math.pi))
        # 三相位非对称延迟抽头分散梳状峰谷
        d1 = base_d + depth_s * np.sin(ph)
        d2 = (base_d * 1.27) + (depth_s * 0.85) * np.sin(ph + 2.0944)
        d3 = (base_d * 1.51) + (depth_s * 0.72) * np.sin(ph + 4.1888)
        base_pos = float(self.hist_len) + idx

        def _tap(delay_arr):
            rp = np.clip(base_pos - delay_arr, 0.0, float(ext.shape[0] - 2))
            i0 = rp.astype(np.int64)
            fr = rp - i0
            return ext[i0] * (1.0 - fr) + ext[i0 + 1] * fr

        wet_raw = (_tap(d1) - 0.85 * _tap(d2) + 0.75 * _tap(d3)) * 0.42
        wet, self.wet_bp_zi = sosfilt(self.wet_bp, wet_raw, zi=self.wet_bp_zi)
        self.hist = ext[-self.hist_len:].copy()
        return (x64 + (0.58 * mix) * wet).astype(np.float32)


class _VoiceSimNode:
    """串联参数化语音听感修饰（无干湿并联带通相位抵消，平滑过渡到语音频响与暖饱和）。"""

    def __init__(self, sr):
        self.sr = max(8000, int(sr))
        self._sig = None
        self._sos = None
        self._zi = None

    def reset(self):
        if self._sos is not None:
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def _rebuild(self, mix, sr):
        sr = max(8000, int(sr))
        q_mix = round(float(mix), 2)
        sig = (sr, q_mix)
        if sig == self._sig:
            return
        sr_changed = (sr != self.sr)
        self._sig = sig
        self.sr = sr
        new_sos = np.vstack([
            _biquad_low_shelf(300.0, -12.0 * q_mix, 0.707, sr),
            _biquad_peaking(1800.0, 2.5 * q_mix, 1.1, sr),
            _biquad_high_shelf(3800.0, -12.0 * q_mix, 0.707, sr),
        ])
        if sr_changed or self._zi is None or self._zi.shape[0] != new_sos.shape[0]:
            self._zi = np.zeros((new_sos.shape[0], 2), dtype=np.float64)
        self._sos = new_sos

    def process(self, x, params, sr):
        mix = float(params.get("amount", 0.0)) / 100.0
        if mix <= 0.001 or x.size == 0:
            return x
        self._rebuild(mix, sr)
        x64 = np.asarray(x, dtype=np.float64)
        y, self._zi = sosfilt(self._sos, x64, zi=self._zi)
        drv = 1.0 + 0.35 * mix
        y = np.tanh(y * drv) / math.tanh(drv)
        return y.astype(np.float32)


class FxRack:
    """跨 RVC 前后级 12 模块动态挂载效果机架（线程安全热重排与实时调参）。"""

    def __init__(self, samplerate=48000):
        self.sr = max(8000, int(samplerate))
        self._lock = threading.Lock()
        self._state = default_rack_state()
        self._nodes = {
            "gate": _GateNode(self.sr),
            "compressor": _CompressorNode(self.sr),
            "deesser": _DeEsserNode(self.sr),
            "limiter": _SoftLimiterNode(self.sr),
            "eq": _VocalEQNode(self.sr),
            "exciter": _ExciterNode(self.sr),
            "warmth": _WarmthNode(self.sr),
            "reverb": _SchroederReverbNode(self.sr, comb_base=(1213, 1361, 1487, 1621), ap_base=(241, 353), max_pre_s=0.05),
            "hall_reverb": _SchroederReverbNode(self.sr, comb_base=(1553, 1789, 2027, 2267, 2503, 2749), ap_base=(311, 467, 619), max_pre_s=0.08),
            "delay": _DelayNode(self.sr),
            "chorus": _ChorusNode(self.sr),
            "voice_sim": _VoiceSimNode(self.sr),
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

    def _set_state_locked(self, raw_state):
        new_st = normalize_state(raw_state)
        old_order = self._state["order"]
        old_core = old_order.index(FX_CORE_ID)
        new_core = new_st["order"].index(FX_CORE_ID)
        old_pre = set(old_order[:old_core])
        new_pre = set(new_st["order"][:new_core])
        old_mounted = set(old_order)
        new_mounted = set(new_st["order"])
        for mid, node in self._nodes.items():
            was_en = (mid in old_mounted) and bool(self._state["modules"][mid].get("enabled", False))
            now_en = (mid in new_mounted) and bool(new_st["modules"][mid].get("enabled", False))
            if (mid in old_pre) != (mid in new_pre) or (not was_en and now_en) or (was_en and not now_en):
                node.reset()
        self._state = new_st
        return copy.deepcopy(self._state)

    def set_state(self, raw_state):
        with self._lock:
            return self._set_state_locked(raw_state)

    def update_module(self, mid, auto_mount=False, **kwargs):
        with self._lock:
            if mid not in self._state["modules"]:
                return None
            st = copy.deepcopy(self._state)
            st["modules"][mid].update(kwargs)
            if auto_mount and mid not in st["order"]:
                # 自动挂在 rvc_core 后方（限幅器前）
                lim_i = st["order"].index("limiter") if "limiter" in st["order"] else len(st["order"])
                st["order"].insert(lim_i, mid)
            return self._set_state_locked(st)

    def has_active_post_tail(self):
        """后级混响/回声是否仍有未衰减完的尾音，供引擎静音快通路决定是否继续排空后级。"""
        with self._lock:
            if not self._state["master_enabled"]:
                return False
            order = self._state["order"]
            post_ids = order[order.index(FX_CORE_ID) + 1:]
            mods = self._state["modules"]
            for mid in post_ids:
                if not mods.get(mid, {}).get("enabled", False):
                    continue
                node = self._nodes.get(mid)
                if node is not None and hasattr(node, "has_active_tail") and node.has_active_tail():
                    return True
            return False

    def get_meters(self):
        with self._lock:
            on = self._state["master_enabled"]
            ord_set = set(self._state["order"])
            mods = self._state["modules"]
            def _m(mid):
                if on and (mid in ord_set) and mods[mid].get("enabled", False):
                    return float(getattr(self._nodes[mid], "last_gr_db", 0.0))
                return 0.0
            return {
                "gate_gr_db": _m("gate"),
                "compressor_gr_db": _m("compressor"),
                "limiter_gr_db": _m("limiter"),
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
        x1 = np.asarray(x, dtype=np.float32).reshape(-1)
        with self._lock:
            if not self._state["master_enabled"]:
                return x
            order = self._state["order"]
            pre_ids = order[:order.index(FX_CORE_ID)]
            if not pre_ids:
                return x
            return self._run_chain(x1, pre_ids, int(sr or self.sr))

    def process_post(self, x, sr=None):
        if x is None or x.size == 0:
            return x
        x1 = np.asarray(x, dtype=np.float32).reshape(-1)
        with self._lock:
            if not self._state["master_enabled"]:
                return x
            order = self._state["order"]
            post_ids = order[order.index(FX_CORE_ID) + 1:]
            if not post_ids:
                return x
            return self._run_chain(x1, post_ids, int(sr or self.sr))
