"""可选的本机语音配置，只为权重校验通过的 40 kHz RVC 使用。

普通模型不加载额外编码器。模型权重本身保持标准格式，移走配置文件即可回到通用推理。
"""
import copy
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _parameters(data, bounds):
    if not isinstance(data, dict) or set(data).difference(bounds):
        raise ValueError("未知语音配置")
    for name, value in data.items():
        lo, hi = bounds[name]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError("超出语音参数范围 " + name)
    return data.copy()


def _pitch(hz, center, up, strength, amount=.49, focus=.75, settle=.34, shift=-.16,
           radius=9, quiet=.4, future=5, reference=1., target=255., limit=4.25):
    """在连续浊音内估计语调中心，保留清音和原有音素的时间位置。"""
    voiced = hz > 20.
    indices = np.flatnonzero(voiced)
    if indices.size < 4 or strength <= 0.:
        return hz
    x = 12. * np.log2(hz[voiced])
    cut = np.r_[True, np.diff(indices) > 1]
    seq = np.arange(len(x))
    begin = np.maximum.accumulate(np.where(cut, seq, 0))
    end = np.minimum.accumulate(np.where(np.r_[cut[1:], True], seq + 1, len(x))[::-1])[::-1]
    sums = np.r_[0., np.cumsum(x, dtype=np.float64)]

    def local(size):
        lo = np.maximum(seq - size, begin)
        hi = np.minimum(seq + min(future, size) + 1, end)
        return (sums[hi] - sums[lo]) / (hi - lo)

    # 目标声区随音调滑块一起移动，避免把用户的调节抵消。
    anchor = 12. * math.log2(target) + up - 15.
    center += reference * np.clip(anchor - center, -limit, limit)
    vowel = .70 * local(radius) + .30 * local(5)
    confidence = np.clip((10. - np.abs(x - center)) / 3., 0., 1.) * np.minimum(1., (end - begin) / 4.)
    stable = 1. - quiet + quiet * np.clip((end - begin - 6.) / 7., 0., 1.)
    lift = amount * 4.3 * np.tanh((vowel - center) / 4.3)
    smooth = focus * np.clip(local(2) - x, -.85, .85) + settle * np.clip(local(4) - x, -1.1, 1.1)
    delta = (stable * lift + shift + smooth) * confidence * strength
    out = hz.copy()
    out[voiced] = np.clip(np.exp2((x + delta) / 12.), 50., 1080.)
    return out


class SpeechBands(nn.Module):
    """从当前窗口取 20 ms 短时谱，按 5 ms 步长校正合成声。没有干声直通或额外排队。"""

    def __init__(self, body=.9, soft=1.2, attack=.67, balance=.62, depth=.3, vowel=.32,
                 treble=0., retro=0., adaptive=0., curves=None):
        super().__init__()
        self.adaptive = adaptive
        hz = np.arange(401) * 50.
        points = [0, 175, 310, 520, 780, 1100, 1530, 2020, 2700, 3420, 4100, 5140, 6400,
                  7950, 10200, 14200, 17500, 20000]

        def curve(values):
            return np.interp(hz, points, values)

        if curves is not None:
            color = _tone_curve(curves[0], hz)
            air = _tone_curve(curves[1], hz) - color
        else:
            # 固定宽带音色校正和随清辅音强弱变化的分量分开计算。
            color = body * curve([0, -.7, -1.5, 1.35, 1.85, 2.8, 3.2, 1.7, .1, 1., 1.6, 1.3, 1.95, 1.15, .3, 0, 0, 0])
            color += treble * curve([0, 0, 0, 0, 0, 0, 0, 0, .3, .8, 1., 1., 1., 1., .8, 0, 0, 0])
            air = soft * curve([0, 0, 0, -.2, -.35, -1.35, -.7, .4, 2., 1.75, .1, -2.9, -5.45, -6., -6.25, -5.4, -3.7, -1.75])
            air += retro * curve([0, 0, 0, 0, 0, 0, .55, 2., 3., 2., .5, -.5, -1., -1.1, -1.2, -1., -.5, 0])
        high = np.interp(hz, [0, 850, 1700, 2400, 3600, 6500, 11500, 18000, 20000],
                         [0, 0, .33, .88, 1., 1., .83, .3, 0])
        tilt = np.interp(hz, [0, 1200, 2100, 2900, 3650, 4500, 5400, 6500, 8800, 12700, 16500],
                         [0, 0, .26, .48, .5, .10, -.35, -.5, -.47, -.31, 0])
        low = np.interp(hz, [0, 150, 300, 450, 1200, 1850, 3200, 5300, 8600, 11500],
                        [0, .45, .74, 1., 1., .87, .57, .32, .1, 0])
        filters = np.stack([air, tilt * balance, high * attack, high * depth, low * vowel], 1)
        self.register_buffer("base", torch.tensor(color, dtype=torch.float32))
        self.register_buffer("colors", torch.tensor(filters, dtype=torch.float32))
        bands = [(100, 1350), (1700, 7600), (1700, 4250), (4450, 7600), (100, 475), (475, 1080)]
        grid = hz[:161]
        bank = np.stack([(grid >= a) & (grid < b) for a, b in bands])
        self.register_buffer("bands", torch.tensor(bank, dtype=torch.float32))
        self.register_buffer("in_window", torch.hann_window(320))
        self.register_buffer("out_window", torch.hann_window(800))

    def _features(self, x, window):
        w = window.numel()
        frames = F.pad(x, (w, w)).unfold(-1, w, w // 4) * window
        spec = torch.fft.rfft(frames)
        q = spec[..., :161]
        energy = F.linear(q.real.square() + q.imag.square(), self.bands)
        return 10. * torch.log10(energy * (1. / (.1875 * w * w)) + 1.e-11), spec

    def forward(self, dry, wet):
        # 两路在时域按 16 kHz 和 40 kHz 对齐，频域都是 50 Hz 一格。
        n = wet.numel()
        a, _ = self._features(dry, self.in_window)
        b, spec = self._features(wet, self.out_window)
        lo, hi, mid, top, bass, body = a.unbind(-1)
        lo_y, hi_y, mid_y, top_y, bass_y, body_y = b.unbind(-1)
        active = ((torch.maximum(lo, hi) + 70.) / 19.).clamp(0., 1.)
        active = active * ((torch.maximum(lo_y, hi_y) + 73.) / 20.).clamp(0., 1.)
        hiss = ((.64 * (hi - lo) + .36 * (hi_y - lo_y) + 16.) / 18.).clamp(0., 1.)
        bright = ((hi - lo + 32.) / 24.).clamp(0., 1.)
        relative = (hi - lo) - (hi_y - lo_y)
        balance = (mid - top) - (mid_y - top_y)
        diff = torch.stack([hi - hi_y, lo - lo_y])
        moving = F.avg_pool1d(diff[None], 9, stride=1, padding=4, count_include_pad=False)[0]
        up, down = (diff - moving).unbind(0)
        params = torch.stack([
            hiss, (balance - 1.6).clamp(-8., 8.) * hiss,
            up.clamp(-8., 8.) * (.18 + .82 * bright),
            relative.clamp(-6., 6.) * bright, down.clamp(-5., 5.) * (1. - .5 * hiss),
        ], -1)
        # 仅在中频缺少能量时保留全部音色增益。平滑控制量，避免跟着谐波跳动。
        color = self.base
        if self.adaptive:
            need = ((.64 * (bass - body) + .36 * (bass_y - body_y) - 7.) / 13.).clamp(0., 1.)
            need = F.avg_pool1d(need[None, None], 11, stride=1, padding=5, count_include_pad=False)[0, 0]
            color = color * (1. - self.adaptive * (1. - need[:, None]))
        gain = (F.linear(params, self.colors) + color) * active[:, None]
        # 只处理湿声的频谱增量，零增益时逐样本原样返回。
        delta = spec * (torch.exp(.11512925465 * gain.clamp(-11., 9.)) - 1.)
        block = torch.fft.irfft(delta, n=800) * self.out_window * (2. / 3.)
        result = block[0::4].reshape(-1)[800:800 + n]
        for i in range(1, 4):
            start = 800 - i * 200
            result = result + block[i::4].reshape(-1)[start:start + n]
        return wet + result


# 两条路径都使用 16 kHz 输入、25 ms 感受野和 20 ms 步长。
def _prepare(audio, speed, pre):
    x = audio.float()
    if pre:
        smooth = F.avg_pool1d(x[:, None, :], 7, 1, 3).squeeze(1)
        x = x + pre * (x - smooth)
    if speed != 1.:
        count = max(400, round(x.size(1) / speed))
        x = F.interpolate(x[:, None, :], size=count, mode="linear", align_corners=False).squeeze(1)
    return x


def _restore(features, count, samples):
    """以 HuBERT 帧中心为准映回原采样位置，避免每次变换积累时间偏差。"""
    if count == samples:
        return features
    size = (samples - 400) // 320 + 1
    pos = torch.arange(size, dtype=torch.float32, device=features.device)
    return _restore_positions(features, (pos + .625) * (count / samples) - .625)


def _restore_positions(features, pos):
    # 老版 CPU 的 lerp 尚不支持半精度。只在这里转为单精度做插值。
    if features.device.type == "cpu" and features.dtype == torch.float16:
        return _restore_positions(features.float(), pos).to(features.dtype)
    pos = pos.clamp(0., features.size(1) - 1.)
    left = pos.long()
    right = (left + 1).clamp_max(features.size(1) - 1)
    return torch.lerp(
        features.index_select(1, left), features.index_select(1, right),
        (pos - left.float()).view(1, -1, 1).to(features.dtype),
    )


def _linked_speech_map(source, speed, pre):
    """以 10 ms 为单位检测持续的低中频元音，只修改内容编码器的输入副本。"""
    x = _prepare(source, 1., pre)
    samples = x.size(1)
    count = round(samples / speed)
    # 16 kHz，25 ms Hann 窗。400 点补到 512 点，每格 31.25 Hz。
    frames = F.pad(x, (120, 120)).unfold(-1, 400, 160)
    window = torch.hann_window(400, device=x.device, dtype=torch.float32)
    power = torch.fft.rfft(frames * window, n=512).abs().square()

    def level(first, end):
        return 10. * torch.log10(power[..., first:end].sum(-1) + 1.e-10)

    def smooth(t, width):
        return F.avg_pool1d(t[:, None], width, 1, width // 2, count_include_pad=False).squeeze(1)

    # 要求 440–1000 Hz 同时超过低频和上方频带，排除静音和孤立的爆破音。
    mid = level(14, 32)
    contrast = ((mid - level(35, 70) - 22.) / 7.).clamp(0., 1.)
    body = ((mid - level(2, 14) + 6.) / 6.).clamp(0., 1.)
    audible = ((level(1, 128) + 25.) / 18.).clamp(0., 1.)
    active = ((smooth(contrast * body * audible, 25) - .24) / .23).clamp(0., 1.)
    active = F.max_pool1d(active[:, None], 17, 1, 8).squeeze(1)
    amount = smooth(active, 11) * active[:, -60:].amax(-1, keepdim=True)

    # 反向累加使窗口右端保持锚定。缩短的部分在历史端补零，张量长度固定。
    span = 160. / (speed + (1.27 - speed) * amount)
    start = count - torch.flip(torch.cumsum(torch.flip(span, [1]), 1), [1])
    grid = (torch.arange(count, device=x.device, dtype=torch.float32) + .5).unsqueeze(0)
    frame = (torch.searchsorted(start, grid, right=True) - 1).clamp(0, span.size(1) - 1)
    sample = frame * 160. + (grid - start.gather(1, frame)) * (160. / span.gather(1, frame)) - .5
    pos = sample.clamp(0., samples - 1.)
    left = pos.long()
    right = (left + 1).clamp_max(samples - 1)
    warped = torch.lerp(x.gather(1, left), x.gather(1, right), pos - left.float())
    warped = warped * (sample >= -.55)

    # HuBERT 首个感受野中心在第 200 个样本，此后每 320 点一个特征。
    centers = (start[:, 1:-1:2] + .25 * span[:, 1:-1:2] - 200.) / 320.
    # 未触发的窗口严格沿用原来的采样与帧中心，不把判断结果同步回 CPU。
    enabled = amount.amax(-1, keepdim=True) > 0.
    normal = _prepare(x, speed, 0.)
    original = torch.arange(centers.size(1), device=x.device, dtype=torch.float32)
    original = (original + .625) * (count / samples) - .625
    return torch.where(enabled, warped, normal), torch.where(enabled, centers, original)[0]


def encode_linked_speech(source, model, version, extract, profile):
    """沿用同一个 HuBERT 和原始时间轴。每次推理只提取一次内容特征。"""
    from tools.studio_runtime.cuda_graph import run_cuda_graph

    # 不同音色可共享底座，但其采样倍率和预加重不能共用同一张图。
    owner = profile if profile is not None else model
    speed = profile.speed if profile is not None else 1.
    pre = profile.pre if profile is not None else 0.
    audio, pos = run_cuda_graph(
        owner, "linked-speech-input", lambda x: _linked_speech_map(x, speed, pre), source,
    )
    features = extract(model, audio.to(source.dtype), version, padding_mask=None)
    return run_cuda_graph(owner, "linked-speech-restore", _restore_positions, features, pos)


_TONE_HZ = (0, 175, 300, 490, 770, 1020, 1450, 1900, 2400, 3000, 3800, 4900, 6100, 7200,
            8100, 9150, 10800, 12900, 15000, 18000, 20000)


def _tone_curve(db, hz):
    if not isinstance(db, list) or len(db) != len(_TONE_HZ):
        raise ValueError("音色曲线长度有误")
    if not all(type(v) in (int, float) and -10. <= v <= 5. for v in db):
        raise ValueError("音色曲线数值有误")
    return np.interp(hz, _TONE_HZ, db)


def _bands(settings):
    if not isinstance(settings, dict):
        raise ValueError("频段参数有误")
    params = settings.copy()
    common = {"attack": (0, 1.2), "balance": (0, 1), "depth": (0, .7), "vowel": (0, .8)}
    if "voiced_db" in params or "fricative_db" in params:
        voiced = params.pop("voiced_db", None)
        fricative = params.pop("fricative_db", None)
        return SpeechBands(curves=(voiced, fricative), **_parameters(params, common))
    return SpeechBands(**_parameters(params, {
        **common, "body": (0, 1.4), "soft": (0, 1.6), "treble": (-2, 2), "retro": (0, 1),
        "adaptive": (0, 1),
    }))


class SharedProfile(nn.Module):
    """沿用模型自带的 v1 或 v2 HuBERT，只对本音色调整送入编码器的副本。"""

    def __init__(self, content, bands):
        super().__init__()
        content = _parameters(content, {
            "speed": (.9, 1.1), "pre": (-.65, .65), "pad": (0, 20),
        })
        self.speed = content.get("speed", 1.)
        self.pre = content.get("pre", 0.)
        self.pad = content.get("pad")
        if self.pad is not None and (type(self.pad) is not int or self.pad not in (0, 20)):
            raise ValueError("语音静音区长度有误")
        self.bands = _bands(bands)
        self.realtime = False

    def for_realtime(self):
        """给本次实时会话复制小型调音滤波器，不改原配置、模型或离线校准。"""
        if self.realtime:
            return self
        result = copy.deepcopy(self)
        result.realtime = True
        # 合并进原增益曲线，不另做 FFT。辅音时按原有 hiss 权重过渡到第二条曲线。
        grid = np.arange(401) * 50.
        points = (0, 120, 265, 380, 530, 760, 1150, 1750, 2350, 3200, 4100, 5200, 6800, 8200, 11000, 16000, 20000)
        vowel = (0, -.8, -1.45, -.8, .1, .45, 1.15, 1.9, 1.75, 1., .05, -.45, -.75, -.25, .35, 0, 0)
        hiss = (0, 0, 0, 0, 0, 0, .12, .55, .75, .6, .2, -.5, -1.45, -1., -.25, 0, 0)
        base = result.bands.base
        v, h = (base.new_tensor(1.15 * np.interp(grid, points, curve)) for curve in (vowel, hiss))
        base.add_(v)
        result.bands.colors[:, 0].add_(h - v)
        return result

    def encode(self, source, model, version, extract):
        # 底座内部已支持 CUDA Graph，外层不再次捕获或复制底座。
        x = _prepare(source, self.speed, self.pre).to(source.dtype)
        features = extract(model, x, version, padding_mask=None)
        return _restore(features, x.size(1), source.size(1))

    def continuous(self, rvc, hz, up):
        if not self.realtime:
            return hz
        center = getattr(rvc, "_f0_ema_semi", None)
        amount = float(getattr(rvc, "naturalness", 0.) or 0.)
        if center is None or amount <= .005 or up <= 4.5:
            return hz
        # 只改变连续基频。音素、粗音高以及原来的清浊分界保持不变。
        strength = min(1., amount / .64) * min(1., (up - 4.5) / 3.)
        shaped = _pitch(hz, center + up, up, strength, amount=.59, focus=.10, settle=.04,
                        shift=-.50, radius=6, quiet=.32, future=3, reference=.48, target=259., limit=2.)
        if shaped is hz:
            return hz
        # 大声报点时只退回额外抬高的部分，保留用户原来的高音。拐点随变调移动。
        key_scale = 2. ** ((up - 14.) / 12.)
        high = np.clip((hz / key_scale - 268.) / 78., 0., 1.)
        return shaped - high * np.maximum(shaped - hz, 0.)


class SpeechProfile(nn.Module):
    """中文内容编码器和线性适配器替换本音色的特征提取，不改共享底模。"""

    def __init__(self, settings):
        super().__init__()
        from transformers import HubertConfig, HubertModel

        if set(settings) != {"speed", "pre", "pitch", "bands"}:
            raise ValueError("语音配置字段有误")
        content = _parameters(
            {key: settings[key] for key in ("speed", "pre")},
            {"speed": (.85, 1.1), "pre": (-.65, .65)},
        )
        self.speed, self.pre = content["speed"], content["pre"]
        self.pitch = _parameters(settings["pitch"], {
            "amount": (0, .65), "focus": (0, 1), "settle": (0, .6), "shift": (-.5, .5),
            "quiet": (0, 1), "target": (200, 310), "reference": (0, 1), "limit": (0, 5),
            "radius": (1, 16), "future": (0, 9),
        })
        if not all(type(self.pitch.get(k, 0)) is int for k in ("radius", "future")):
            raise ValueError("音高窗口必须是整数")
        self.bands = _bands(settings["bands"])
        config = HubertConfig(num_hidden_layers=4, hidden_size=768, feat_proj_layer_norm=True)
        config._attn_implementation = "eager"
        self.encoder = HubertModel(config)
        self.adapter = nn.Linear(768, 768)

    def encode(self, audio):
        x = _prepare(audio, self.speed, self.pre)
        x = F.layer_norm(x, x.shape[1:])
        features = self.encoder(x, return_dict=True).last_hidden_state
        return self.adapter(_restore(features, x.size(1), audio.size(1)))

    def continuous(self, rvc, hz, up):
        center = getattr(rvc, "_f0_ema_semi", None)
        amount = float(getattr(rvc, "naturalness", 0.) or 0.)
        if center is None or amount <= .005:
            return hz
        # 只把附加语调送给连续基频。离散音高仍用基础轮廓，保护音素边界。
        return _pitch(hz, center + up, up, min(1., amount * 2.), **self.pitch)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def _load_shared(sidecar, path, rvc):
    if sidecar.stat().st_size > 16384:
        raise ValueError("语音配置文件过大")
    data = json.loads(sidecar.read_bytes())
    if not isinstance(data, dict) or set(data) != {"format", "version", "model_sha256", "content", "bands"}:
        raise ValueError("语音配置字段有误")
    if (data["format"] != "rvc-40k-tuning-1" or data["version"] != rvc.version
            or data["model_sha256"] != _digest(path)):
        raise ValueError("语音配置与模型不匹配")
    return SharedProfile(data["content"], data["bands"]).eval().requires_grad_(False).to(rvc.device)


def load_profile(pth, rvc):
    """只在本机资源目录读取与指定 PTH 绑定的有限格式文件，可选组件缺失时沿用标准 RVC。"""
    try:
        if rvc.version not in ("v1", "v2") or rvc.if_f0 != 1 or rvc.tgt_sr != 40000:
            return None
        path = Path(pth)
        folder = Path(__file__).resolve().parents[1] / "assets" / "voice_profiles"
        sidecar = folder / (path.stem + ".safetensors")
        if rvc.version != "v2" or not sidecar.is_file():
            tuning = folder / (path.stem + ".json")
            return _load_shared(tuning, path, rvc) if tuning.is_file() else None
        from safetensors import safe_open
        if sidecar.stat().st_size > 220 * 1024 * 1024:
            raise ValueError("语音配置文件过大")
        with safe_open(str(sidecar), framework="pt", device="cpu") as data:
            meta = data.metadata() or {}
            if meta.get("format") != "rvc-v2-40k-speech-1" or meta.get("model_sha256") != _digest(path):
                raise ValueError("语音配置与模型不匹配")
            with torch.random.fork_rng(devices=[]):
                profile = SpeechProfile(json.loads(meta["settings"]))
            expected = {k: v for k, v in profile.state_dict().items() if not k.startswith("bands.")}
            if set(expected) != set(data.keys()):
                raise ValueError("语音配置权重不完整")
            with torch.no_grad():
                for k, dest in expected.items():
                    src = data.get_tensor(k)
                    if src.shape != dest.shape or src.dtype not in (torch.float16, torch.float32):
                        raise ValueError("无效的语音权重 " + k)
                    if not torch.isfinite(src).all():
                        raise ValueError("非有限的语音权重 " + k)
                    dest.copy_(src)
        return profile.eval().requires_grad_(False).to(rvc.device)
    except Exception:
        logging.warning("本机语音配置加载失败，沿用标准 RVC 模型", exc_info=True)
        return None
