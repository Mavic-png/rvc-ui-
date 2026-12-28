# -*- coding: utf-8 -*-
"""RVC 实时推理高音质加速扩展（子类化上游 infer.rtrvc.RVC，零修改上游文件）。

提供：
1. 中文/非 ASCII 路径安全的 FAISS 索引加载 + GPU FP16 常驻矩阵 Top-K 检索。
2. RMVPE 真实逐帧置信度（max_prob）防半频塌陷门控 + 保留真实清音 f0=0（仅桥接 <=30 ms 微断层）+ 离线同源 protect。
3. 运行时无侵入热补丁 net_g（不修改磁盘 infer/module/models.py）：
   - 全精度 FP32 声码器（40系更快且动态范围 60 dB -> 140 dB）
   - SineGen 泛音相位锁相 + 10 ms 线性平滑 U/V 切换
   - Flow 滑动一致隐变量噪声（cache_noise_z）+ HiFiGAN 右前瞻上下文解码（dec_right_pad）
"""
import contextlib
from contextvars import ContextVar
import importlib
import inspect
import logging
import math
import os
import threading
import traceback
import types

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample

from tools.studio_runtime import prepare_upstream_imports
from tools.studio_runtime.cuda_graph import cuda_graph_warmup_room, run_cuda_graph
from tools.sustained_vowel import SustainedVowel
from tools.astra_pitch import AstraPitch, analysis_samples, commit_astra_pitch
from tools.voice_profile import SharedProfile, encode_linked_speech, load_profile


def _load_rvc_for_realtime():
    """加载原版 RVC 实时推理模块：优先新版 infer.rtrvc，自动兼容老版 tools.rvc_for_realtime / infer.lib.rtrvc。"""
    errors = []
    for mod_name in ("infer.rtrvc", "infer.lib.rtrvc", "tools.rvc_for_realtime"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "RVC"):
                return mod
            errors.append("%s（缺少 RVC 类）" % mod_name)
        except Exception as exc:
            errors.append("%s: %s" % (mod_name, exc))
    raise RuntimeError(
        "未找到原版 RVC 实时推理模块（infer/rtrvc.py 或 tools/rvc_for_realtime.py）。\n\n"
        "原因：当前目录不是完整的原版 RVC 实时整合包根目录，或整合包缺少实时变声模块。\n"
        "解决办法：\n"
        "1. 确认已将本客户端全部文件平铺解压到完整的原版 RVC 根目录（与 assets、configs、infer、runtime 同级）；\n"
        "2. 若使用的是仅含训练 WebUI 的老版整合包，请下载 2025/2026 新版原版 RVC 实时整合包作为底座。\n\n"
        "（尝试记录：%s）" % " | ".join(errors)
    )


prepare_upstream_imports()
rvc_for_realtime = _load_rvc_for_realtime()

try:
    from infer.hubert import (
        extract_hubert_features as _hf_extract_hubert_features,
        load_hubert_model as _hf_load_hubert_model,
    )
    _HAS_INFER_HUBERT = True
except ModuleNotFoundError as _hubert_imp_err:
    if "infer.hubert" not in str(_hubert_imp_err):
        raise
    _hf_extract_hubert_features = None
    _hf_load_hubert_model = None
    _HAS_INFER_HUBERT = False

# 默认 FP16 显存上限（256 MB ≈ 17.5 万条 768 维特征，约对应 512 MB 磁盘 .index）
GPU_INDEX_MAX_BYTES = 256 * 1024 * 1024
# Flow 滑动一致隐变量环形白噪表长度（4096 帧 ≈ 41 秒，零逐块 CPU RNG 与 H2D 拷贝）
_FLOW_NOISE_RING = 4096
_FLOW_NOISE_PAD = 1024
# 预生成 262144 采样高保真高斯白噪表（覆盖 48kHz 长块零 repeat 分配），供 SineGen 在 CUDA Graph 内零 Philox RNG 复用
_SINEGEN_NOISE_CPU = torch.from_numpy(
    np.random.default_rng(1337).standard_normal(262144).astype(np.float32)
)


def _find_fairseq_hubert_path():
    roots = [os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    for root in roots:
        cand = os.path.join(root, "assets", "hubert", "hubert_base.pt")
        if os.path.isfile(cand):
            return cand
    return os.path.join("assets", "hubert", "hubert_base.pt")


def load_hubert_model(device, is_half=False):
    """加载 HuBERT 底座：优先新版 Transformers (infer.hubert)，自动回退老版 fairseq 整合包。"""
    if _HAS_INFER_HUBERT and _hf_load_hubert_model is not None:
        return _hf_load_hubert_model(device, is_half)
    hubert_pt = _find_fairseq_hubert_path()
    if not os.path.isfile(hubert_pt):
        raise RuntimeError(
            "当前整合包缺少新版 HuBERT 模块（infer/hubert.py），也未找到老版底座 %s。\n"
            "请确认已将客户端平铺覆盖进完整的原版 RVC 根目录，或升级至最新版原版 RVC 整合包。"
            % hubert_pt
        )
    try:
        from fairseq import checkpoint_utils
    except Exception as exc:
        raise RuntimeError(
            "当前整合包缺少 infer/hubert.py 且环境中未安装 fairseq（%s: %s），无法加载 HuBERT。\n"
            "建议下载最新版原版 RVC 整合包（含 assets/hubert_base 与 infer/hubert.py）后覆盖客户端。"
            % (type(exc).__name__, exc)
        )
    with _torch_load_compat():
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task([hubert_pt], suffix="")
    model = models[0].to(device)
    model = model.half() if is_half else model.float()
    model.eval()
    model._rvc_hubert_backend = "fairseq"
    return model


def _restore_legacy_hubert_norm(model, model_dir):
    """老 Transformers 的位置卷积仍用 weight_g/v，可能忽略新版权重的 original0/1。"""
    encoder = getattr(model, "encoder", None)
    conv = getattr(getattr(encoder, "pos_conv_embed", None), "conv", None)
    if not (hasattr(conv, "weight_g") and hasattr(conv, "weight_v")):
        return
    # 只在初次加载老式卷积时读取上游的本地单文件权重，避免覆盖其他格式的模型。
    path = os.path.join(model_dir, "pytorch_model.bin")
    if not os.path.isfile(path) or os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return
    loader = _TORCH_ORIG_LOAD or torch.load
    if "weights_only" not in inspect.signature(loader).parameters:
        return
    state = loader(path, map_location="cpu", weights_only=True)
    prefix = "encoder.pos_conv_embed.conv."
    if prefix + "weight_g" in state or prefix + "weight_v" in state:
        return
    g, v = (state.get(prefix + "parametrizations.weight.original%d" % i) for i in (0, 1))
    if g is None and v is None:
        return
    for src, dst in ((g, conv.weight_g), (v, conv.weight_v)):
        if not torch.is_tensor(src) or src.shape != dst.shape or not torch.isfinite(src).all():
            raise RuntimeError("HuBERT 位置卷积权重不兼容，请核对底座和 Transformers 版本")
    with torch.no_grad():
        conv.weight_g.copy_(g)
        conv.weight_v.copy_(v)


def extract_hubert_features(model, source, version, padding_mask=None):
    """提取 RVC v1/v2 HuBERT 特征，同时兼容新版 Transformers 与老版 fairseq 底座。"""
    is_fairseq = (
        getattr(model, "_rvc_hubert_backend", "") == "fairseq"
        or (not _HAS_INFER_HUBERT)
        or hasattr(model, "extract_features")
    )
    if not is_fairseq and _hf_extract_hubert_features is not None:
        return _hf_extract_hubert_features(model, source, version, padding_mask=padding_mask)
    if padding_mask is None:
        padding_mask = torch.zeros(source.shape, dtype=torch.bool, device=source.device)
    logits = model.extract_features(
        source=source,
        padding_mask=padding_mask,
        output_layer=9 if version == "v1" else 12,
    )
    return model.final_proj(logits[0]) if version == "v1" else logits[0]


def _speech_onsets(source, amount):
    """给内容编码器保留元音前的弱送气和鼻音，不改送给音高及音量分析的输入。"""
    # 保持同一个 16 kHz 时间轴。增益只交给 HuBERT，原始帧不做原位写入。
    x = source.float().unsqueeze(1)

    def mean(t, width):
        return F.avg_pool1d(t, width, 1, width // 2, count_include_pad=False)

    def unit(t):
        return t.clamp(0., 1.)

    # 5 ms 格点，比较当前字头与附近的元音。所有计算只看已经收到的样本。
    low = mean(mean(x, 9), 7)
    parts = torch.cat((x, low, x - low), 1)
    power = F.avg_pool1d(parts.square(), 160, 80, 40, count_include_pad=False)
    level, body, noise = (10. * torch.log10(power + 1.e-11)).split(1, dim=1)
    level = level.clamp_min(-85.)
    smooth = mean(level, 3)
    near = F.max_pool1d(smooth, 31, 1, 15)
    weak = unit((near - level - 4.) / 12.)
    # 平滑声底不激活。轻声处保留短时能量的上升，避免把整个气口当作辅音。
    rise = smooth - F.pad(smooth, (4, 0), mode="replicate")[..., :-4]
    change = noise - mean(noise.clamp_min(-85.), 13)
    burst = unit((change + .3) / 6.) * unit((noise - body + 27.) / 17.)
    voiced = unit((body - noise - 1.) / 11.)
    audible = unit((level + 69.) / 16.) * unit((near + 48.) / 16.)
    attack = F.max_pool1d(unit((rise - 2.) / 13.), 7, 1, 3)
    # 最大约 10 dB，仅出现在比局部元音弱至少 16 dB 的起音处。
    gain = audible * weak * (1.8 * voiced + 5. * attack + 3. * burst)
    db = F.interpolate(mean(gain, 5), size=x.size(-1), mode="linear", align_corners=False)
    return (x * torch.exp(db * (amount * (math.log(10.) / 20.)))).squeeze(1).to(source.dtype)


def extract_voice_features(rvc, source, profile, *, realtime):
    """实时和离线共用音色配置，一个窗口只调用一次内容编码器。"""
    if profile is None:
        return extract_hubert_features(rvc.model, source, rvc.version, padding_mask=None)
    if isinstance(profile, SharedProfile):
        return profile.encode(source, rvc.model, rvc.version, extract_hubert_features)
    if realtime:
        return run_cuda_graph(profile, "speech-encoder", profile.encode, source)
    return profile.encode(source)


_TORCH_LOAD_LOCK = threading.RLock()
_TORCH_LOAD_REFCOUNT = 0
_TORCH_ORIG_LOAD = None


@contextlib.contextmanager
def _torch_load_compat():
    """兼容 PyTorch 2.6+（如 50 系显卡整合包）默认 weights_only=True；采用全局引用计数避免多线程并发恢复竞态。"""
    global _TORCH_LOAD_REFCOUNT, _TORCH_ORIG_LOAD
    patched = False
    with _TORCH_LOAD_LOCK:
        if _TORCH_LOAD_REFCOUNT == 0:
            orig = torch.load
            try:
                has_wo = "weights_only" in inspect.signature(orig).parameters
            except Exception:
                has_wo = False
            if has_wo:
                _TORCH_ORIG_LOAD = orig

                def _compat_load(*args, **kwargs):
                    kwargs.setdefault("weights_only", False)
                    return orig(*args, **kwargs)

                torch.load = _compat_load
                _TORCH_LOAD_REFCOUNT = 1
                patched = True
        else:
            _TORCH_LOAD_REFCOUNT += 1
            patched = True
    try:
        yield
    finally:
        if patched:
            with _TORCH_LOAD_LOCK:
                _TORCH_LOAD_REFCOUNT = max(0, _TORCH_LOAD_REFCOUNT - 1)
                if _TORCH_LOAD_REFCOUNT == 0 and _TORCH_ORIG_LOAD is not None:
                    torch.load = _TORCH_ORIG_LOAD
                    _TORCH_ORIG_LOAD = None


class _Fp32ConfigProxy:
    """透传上游 config 全部属性（含 dml / use_jit 等老版字段），仅将 is_half 强制置为 False。"""

    def __init__(self, base_cfg):
        self._base = base_cfg
        self.device = getattr(base_cfg, "device", "cpu")
        self.is_half = False
        self.dml = getattr(base_cfg, "dml", False)
        self.use_jit = getattr(base_cfg, "use_jit", False)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _diagnose_rvc_load_error(pth_path, device, hubert_missing=False):
    """当上游 RVC.__init__ 捕获异常留下 net_g=None 时，精确定位并抛出真实原因。"""
    p = (pth_path or "").strip()
    if not p or not os.path.isfile(p):
        return "模型文件不存在：%s" % p
    if os.path.getsize(p) < 1024:
        return "模型文件过小或损坏（%d 字节）：%s" % (os.path.getsize(p), p)
    if hubert_missing:
        hubert_hf = os.path.join("assets", "hubert_base", "config.json")
        hubert_pt = _find_fairseq_hubert_path()
        if (not os.path.isfile(hubert_hf)) and (not os.path.isfile(hubert_pt)):
            return (
                "缺少 HuBERT 底座模型（未找到 assets/hubert_base 或 assets/hubert/hubert_base.pt），"
                "请确认已将客户端平铺覆盖进完整的原版 RVC 根目录"
            )
    try:
        with _torch_load_compat():
            cpt = torch.load(p, map_location="cpu")
    except Exception as exc:
        return "无法读取 .pth 文件（%s: %s）：%s" % (type(exc).__name__, exc, p)
    if not isinstance(cpt, dict) or "weight" not in cpt or "config" not in cpt:
        keys = list(cpt.keys())[:6] if isinstance(cpt, dict) else [type(cpt).__name__]
        return (
            "该文件不是 RVC 推理权重（缺少 weight/config，当前键：%s），"
            "可能是训练检查点 G_*.pth、GPT-SoVITS 模型或未完整导出：%s" % (keys, p)
        )
    _get_synth = getattr(rvc_for_realtime, "get_synthesizer", None)
    if callable(_get_synth):
        try:
            with _torch_load_compat():
                _get_synth(p, device)
        except Exception as exc:
            return "模型实例化失败（%s: %s）：%s" % (type(exc).__name__, exc, p)
    if hubert_missing:
        return "HuBERT 底座模型加载失败（可能缺少 fairseq 或 PyTorch 版本不兼容），请双击安全模式查看详细报错"
    return "模型加载失败，请检查 .pth 文件是否完整：%s" % p


# 上游 dec.forward 没有相位参数。仅在解码期间传递显式 CUDA Graph 输入，
# 不在共享模型上保存状态，也不影响其他线程的离线推理。
_sine_context = ContextVar("rvc_sine_context", default=(None, None, None))


def _seam_phase(previous, f0, left, length, shift):
    """以重叠区中心为锚点（单位为周），抵消滑窗重估左侧 F0 引入的相位差。"""
    anchor = left + max(0, length - shift) // 2
    before = f0[:, :anchor].sum(dim=1, keepdim=True) * 0.01
    advance = f0[:, anchor:anchor + shift].sum(dim=1, keepdim=True) * 0.01
    start = (previous - before).remainder(1.0)
    return start, (previous + advance).remainder(1.0)


def _stretch_time(x, size, inverse, samples_per_frame=1):
    """解码器特征和逐采样激励共用同一时基，origin 以解码帧为单位。"""
    pos = torch.arange(size, device=x.device, dtype=torch.float32)
    if isinstance(inverse, tuple):
        inverse, origin = inverse
        pos = pos - origin * samples_per_frame
    pos = ((pos + 0.5) * inverse - 0.5).clamp(0, x.shape[-1] - 1)
    lo = pos.long()
    hi = (lo + 1).clamp_max(x.shape[-1] - 1)
    return torch.lerp(x.index_select(-1, lo), x.index_select(-1, hi), (pos - lo).to(x.dtype))


def _patch_sinegen_hifi(sin_gen):
    """运行时为上游 SineGen 实例注入泛音锁相与 10 ms 线性平滑 U/V 过渡（幂等）。"""
    if sin_gen is None or getattr(sin_gen, "_rvc_hifi_patched", False):
        return
    sin_gen.deterministic_phase = True
    sin_gen.smooth_uv = True

    def _hifi_forward(self, f0, upp):
        with torch.no_grad():
            f0_t = f0[:, None].transpose(1, 2)
            harm_m = getattr(self, "_rvc_harm_mults", None)
            if harm_m is None or harm_m.shape[-1] != self.dim or harm_m.device != f0_t.device or harm_m.dtype != f0_t.dtype:
                harm_m = torch.arange(1, self.dim + 1, device=f0_t.device, dtype=f0_t.dtype).view(1, 1, self.dim)
                self._rvc_harm_mults = harm_m
            f0_buf = f0_t * harm_m
            rad_values = (f0_buf / self.sampling_rate) % 1
            if not getattr(self, "deterministic_phase", True):
                rand_ini = torch.rand(f0_buf.shape[0], f0_buf.shape[2], device=f0_buf.device)
                rand_ini[:, 0] = 0
                rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
            elif f0_buf.shape[2] > 1:
                # Schroeder 固定确定性泛音相位分散：0 RNG、CUDA Graph 100% 兼容，消除同相锯齿蜂鸣
                h_n = int(f0_buf.shape[2])
                sch = getattr(self, "_rvc_schroeder_phase", None)
                if sch is None or sch.shape[-1] != h_n or sch.device != f0_buf.device or sch.dtype != rad_values.dtype:
                    k_idx = torch.arange(h_n, device=f0_buf.device, dtype=rad_values.dtype)
                    sch = ((k_idx * (k_idx - 1.0)) / float(2 * max(1, h_n - 1))) % 1.0
                    sch[0] = 0.0
                    self._rvc_schroeder_phase = sch.view(1, h_n)
                rad_values[:, 0, :] = rad_values[:, 0, :] + self._rvc_schroeder_phase
            tmp_over_one = torch.cumsum(rad_values, 1) * upp
            tmp_over_one = F.interpolate(
                tmp_over_one.transpose(2, 1), scale_factor=float(upp), mode="linear", align_corners=True
            ).transpose(2, 1)
            rad_values = F.interpolate(
                rad_values.transpose(2, 1), scale_factor=float(upp), mode="nearest"
            ).transpose(2, 1)
            tmp_over_one %= 1
            tmp_over_one_idx = (tmp_over_one[:, 1:, :] - tmp_over_one[:, :-1, :]) < 0
            cumsum_shift = torch.zeros_like(rad_values)
            cumsum_shift[:, 1:, :] = tmp_over_one_idx * -1.0
            cycles = torch.cumsum(rad_values + cumsum_shift, dim=1)
            phase, inverse, frames = _sine_context.get()
            if phase is not None:
                cycles = cycles + phase.unsqueeze(-1) * harm_m
            sine_waves = torch.sin(cycles * 2 * torch.pi)
            sine_waves = sine_waves * self.sine_amp
            uv = self._f02uv(f0_t)
            if getattr(self, "smooth_uv", True) and uv.shape[1] > 1:
                uv = F.interpolate(
                    uv.transpose(2, 1), scale_factor=float(upp), mode="linear", align_corners=False
                ).transpose(2, 1)
            else:
                uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            tbl = getattr(self, "_rvc_noise_table", None)
            if tbl is None or tbl.device != sine_waves.device or tbl.dtype != sine_waves.dtype:
                tbl = _SINEGEN_NOISE_CPU.to(device=sine_waves.device, dtype=sine_waves.dtype)
                self._rvc_noise_table = tbl
            need = int(sine_waves.numel())
            if need <= tbl.shape[0]:
                base_n = tbl[:need].view(sine_waves.shape)
            else:
                reps = (need + tbl.shape[0] - 1) // tbl.shape[0]
                base_n = tbl.repeat(reps)[:need].view(sine_waves.shape)
            noise = noise_amp * base_n
            sine_waves = sine_waves * uv + noise
            if inverse is not None:
                # 上游 SourceModule 只消费第一项，UV 和噪声在原时基上已混合。
                sine_waves = _stretch_time(sine_waves.transpose(1, 2), frames * upp, inverse, upp).transpose(1, 2)
        return sine_waves, uv, noise

    sin_gen.forward = types.MethodType(_hifi_forward, sin_gen)
    sin_gen._rvc_hifi_patched = True


def _patch_net_g_hifi(net_g, if_f0=1):
    """运行时为上游 SynthesizerTrn 实例注入滑动一致噪声、左右对称上下文解码与 0-cent 音准补偿（幂等，零改上游）。"""
    if net_g is None or getattr(net_g, "_rvc_hifi_patched", False):
        return
    sin_gen = getattr(getattr(getattr(net_g, "dec", None), "m_source", None), "l_sin_gen", None)
    _patch_sinegen_hifi(sin_gen)

    # 兼容新老版本上游模型：RVC2024 断言 skip_head/n_res 为 torch.Tensor，RVC1006 无 n_res 参数
    try:
        _enc_params = inspect.signature(net_g.enc_p.forward).parameters
    except Exception:
        _enc_params = {}
    _enc_has_skip = ("skip_head" in _enc_params) or (len(_enc_params) >= 4)
    _enc_skip_tensor = (
        "skip_head" in _enc_params
        and _enc_params["skip_head"].annotation is not inspect._empty
        and "Tensor" in str(_enc_params["skip_head"].annotation)
    )
    try:
        _dec_params = inspect.signature(net_g.dec.forward).parameters
    except Exception:
        _dec_params = {}
    _dec_has_n_res = ("n_res" in _dec_params)
    net_g._rvc_can_warp = _dec_has_n_res and sin_gen is not None and hasattr(net_g.dec, "upp")
    _dec_nres_tensor = (
        _dec_has_n_res
        and _dec_params["n_res"].annotation is not inspect._empty
        and "Tensor" in str(_dec_params["n_res"].annotation)
    )
    _scalar_cache = {}

    def _wrap_int(val, as_tensor):
        if val is None or not as_tensor:
            return val
        if isinstance(val, torch.Tensor):
            return val
        iv = int(val)
        t = _scalar_cache.get(iv)
        if t is None:
            t = torch.tensor(iv, dtype=torch.long)
            _scalar_cache[iv] = t
        return t

    def _hifi_infer_core(
        self, phone, phone_lengths, pitch, nsff0, sid, with_f0,
        skip_head=None, return_length=None, return_length2=None,
        noise_z=None, dec_left_pad=0, dec_right_pad=0, n_res_override=None,
        phase=None, inverse=None,
    ):
        g = self.emb_g(sid).unsqueeze(-1)
        noise_scale = float(getattr(self, "noise_scale", 0.66666))
        lpad = 0
        rpad = 0
        dec_len = 0
        trim_frames = None
        if skip_head is not None and return_length is not None:
            head = int(skip_head.item()) if isinstance(skip_head, torch.Tensor) else int(skip_head)
            length = int(return_length.item()) if isinstance(return_length, torch.Tensor) else int(return_length)
            flow_head = max(head - 24, 0) if _enc_has_skip else 0
            dec_head = head - flow_head
            if _enc_has_skip:
                m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths, _wrap_int(flow_head, _enc_skip_tensor))
            else:
                m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
            eps = noise_z.to(m_p.dtype) if (noise_z is not None and noise_z.shape == m_p.shape) else torch.randn_like(m_p)
            z_p = (m_p + torch.exp(logs_p) * eps * noise_scale) * x_mask
            z = self.flow(z_p, x_mask, g=g, reverse=True)
            lpad = max(0, min(int(dec_left_pad), dec_head))
            rpad = max(0, min(int(dec_right_pad), z.shape[-1] - (dec_head + length)))
            dec_len = lpad + length + rpad
            z = z[:, :, dec_head - lpad : dec_head + length + rpad]
            x_mask = x_mask[:, :, dec_head - lpad : dec_head + length + rpad]
            if with_f0:
                nsff0 = nsff0[:, head - lpad : head + length + rpad]
            rl2 = int(return_length2.item()) if isinstance(return_length2, torch.Tensor) else int(return_length2 or length)
            if inverse is not None:
                # 与激励信号采用同一时基，整帧解码后在图外精确到采样点裁切。
                n_res_dec = int(n_res_override)
            elif lpad > 0 or rpad > 0:
                n_res_dec = int(n_res_override) if n_res_override else (
                    int(math.ceil(rl2 * dec_len / float(length))) if rl2 != length else dec_len
                )
                if with_f0 and _dec_has_n_res and rl2 > 0 and n_res_dec > 0:
                    # 消除 n_res 整数取整与 rl2/length 的微小比值差，保证 0.00 cents 准确音准
                    pitch_corr = (n_res_dec / float(dec_len)) * (length / float(rl2))
                    if abs(pitch_corr - 1.0) > 1e-5:
                        nsff0 = nsff0 * pitch_corr
                trim_frames = rl2 if _dec_has_n_res else length
            else:
                n_res_dec = rl2
        else:
            m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
            eps = noise_z.to(m_p.dtype) if (noise_z is not None and noise_z.shape == m_p.shape) else torch.randn_like(m_p)
            z_p = (m_p + torch.exp(logs_p) * eps * noise_scale) * x_mask
            z = self.flow(z_p, x_mask, g=g, reverse=True)
            n_res_dec = return_length2
        if with_f0:
            dec_input = z * x_mask
            if inverse is not None:
                dec_input = _stretch_time(dec_input, n_res_dec, inverse)
            token = _sine_context.set((phase, inverse, n_res_dec))
            try:
                if _dec_has_n_res:
                    o = self.dec(dec_input, nsff0, g=g, n_res=_wrap_int(n_res_dec, _dec_nres_tensor))
                else:
                    o = self.dec(dec_input, nsff0, g=g)
            finally:
                _sine_context.reset(token)
        else:
            if _dec_has_n_res:
                o = self.dec(z * x_mask, g=g, n_res=_wrap_int(n_res_dec, _dec_nres_tensor))
            else:
                o = self.dec(z * x_mask, g=g)
        if trim_frames is not None and dec_len > 0:
            upp = int(getattr(self.dec, "upp", 0) or 0)
            if upp <= 0:
                denom = int(n_res_dec) if (_dec_has_n_res and n_res_dec) else dec_len
                upp = int(o.shape[-1] // max(1, denom))
            start_s = int(round(lpad * o.shape[-1] / float(dec_len))) if lpad > 0 else 0
            keep_s = int(trim_frames) * upp
            if keep_s > 0:
                o = o[:, :, start_s : start_s + keep_s]
        return o, x_mask, (z, z_p, m_p, logs_p)

    if int(if_f0) == 1:
        def _hifi_infer_f0(
            self, phone, phone_lengths, pitch, nsff0, sid,
            skip_head=None, return_length=None, return_length2=None,
            noise_z=None, dec_left_pad=0, dec_right_pad=0, n_res_override=None,
            phase=None, inverse=None,
        ):
            return _hifi_infer_core(
                self, phone, phone_lengths, pitch, nsff0, sid, True,
                phase=phase, inverse=inverse,
                skip_head=skip_head, return_length=return_length, return_length2=return_length2,
                noise_z=noise_z, dec_left_pad=dec_left_pad, dec_right_pad=dec_right_pad, n_res_override=n_res_override,
            )

        net_g.infer = types.MethodType(_hifi_infer_f0, net_g)
    else:
        def _hifi_infer_nof0(
            self, phone, phone_lengths, sid,
            skip_head=None, return_length=None, return_length2=None,
            noise_z=None, dec_left_pad=0, dec_right_pad=0, n_res_override=None,
        ):
            return _hifi_infer_core(
                self, phone, phone_lengths, None, None, sid, False,
                skip_head=skip_head, return_length=return_length, return_length2=return_length2,
                noise_z=noise_z, dec_left_pad=dec_left_pad, dec_right_pad=dec_right_pad, n_res_override=n_res_override,
            )

        net_g.infer = types.MethodType(_hifi_infer_nof0, net_g)
    net_g._rvc_hifi_patched = True


class IndexBundle:
    """已加载的索引资源包（可在回调外预加载，锁内原子替换）。"""

    __slots__ = (
        "path", "backend", "ntotal", "dim",
        "cpu_index", "big_npy", "gpu_db", "gpu_half_n2", "gpu_n2_f32", "use_fp16_dist",
    )

    def __init__(self, path="", backend="none"):
        self.path = path
        self.backend = backend
        self.ntotal = 0
        self.dim = 0
        self.cpu_index = None
        self.big_npy = None
        self.gpu_db = None
        self.gpu_half_n2 = None
        self.gpu_n2_f32 = None
        self.use_fp16_dist = True


def _load_rmvpe_class():
    """加载 RMVPE 类：优先新版 infer.rmvpe，自动兼容老版整合包 infer.lib.rmvpe / rmvpe。"""
    errors = []
    for mod_name in ("infer.rmvpe", "infer.lib.rmvpe", "rmvpe", "tools.rmvpe_compat"):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "RMVPE", None)
            if cls is not None:
                return cls
            errors.append("%s（缺少 RMVPE 类）" % mod_name)
        except Exception as exc:
            errors.append("%s: %s" % (mod_name, exc))
    raise RuntimeError(
        "未找到 RMVPE 音高模块（infer/rmvpe.py 或 infer/lib/rmvpe.py）。\n"
        "可在主控台将音高算法切换为 PM，或使用完整版原版 RVC 整合包。\n（%s）" % " | ".join(errors)
    )


class _TorchFCPEAdapter:
    """直接适配上游 torchfcpe 包（兼容 RVC20240604 等未内置 infer/fcpe.py 的原版整合包）。"""

    def __init__(self, device):
        from torchfcpe import spawn_bundled_infer_model

        dev_str = str(device)
        fcpe_dev = "cpu" if "privateuseone" in dev_str.lower() else dev_str
        self.device = fcpe_dev
        with _torch_load_compat():
            self.infer_model = spawn_bundled_infer_model(fcpe_dev)

    @torch.no_grad()
    def infer(self, wav, sr=16000, decoder_mode="local_argmax", threshold=0.006):
        return self.infer_model.infer(
            wav.to(self.device),
            sr=sr,
            decoder_mode=decoder_mode,
            threshold=threshold,
        )


def create_fcpe_model(device):
    """加载 FCPE 音高模型：优先新版 infer.fcpe / infer.lib.fcpe，自动兼容老版整合包内置 torchfcpe。"""
    errors = []
    for mod_name in ("infer.fcpe", "infer.lib.fcpe"):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "FCPEInfer", None)
            if cls is not None:
                with _torch_load_compat():
                    return cls(device)
            errors.append("%s（缺少 FCPEInfer 类）" % mod_name)
        except Exception as exc:
            errors.append("%s: %s" % (mod_name, exc))
    try:
        return _TorchFCPEAdapter(device)
    except Exception as exc:
        errors.append("torchfcpe: %s" % exc)
    raise RuntimeError(
        "当前 RVC 整合包未安装 FCPE 音高模块（infer/fcpe.py 或 torchfcpe）。\n"
        "请改用可用的 PM、RMVPE，或停止变声后选择「融合版」或「RVC 1227」。\n（%s）"
        % " | ".join(errors)
    )


def create_rmvpe_model(model_path, is_half, device):
    """创建 RMVPE 模型；需要 FP32 时绕过上游 infer/rmvpe.py 在 CUDA 下强行覆盖 is_half=True 的逻辑（零改上游）。"""
    RMVPE = _load_rmvpe_class()
    if model_path and (not os.path.isfile(model_path)) and os.path.isfile("rmvpe.pt"):
        model_path = "rmvpe.pt"
    if model_path and not os.path.isfile(model_path):
        raise FileNotFoundError(
            "Studio 的 RMVPE 需要 assets/rmvpe/rmvpe.pt。请使用已有权重，"
            "或在停止后选择融合版或 RVC 1227，两者已内置 AstraF0。"
        )

    dev_str = str(device)
    with _torch_load_compat():
        if (not is_half) and dev_str.lower().startswith("cuda"):
            rmvpe = RMVPE(model_path, is_half=False, device="cpu")
            rmvpe.is_half = False
            rmvpe.device = dev_str
            rmvpe.mel_extractor = rmvpe.mel_extractor.to(device)
            rmvpe.model = rmvpe.model.float().to(device)
            return rmvpe
        return RMVPE(model_path, is_half=is_half, device=device)


def load_index_bundle(index_path, device, max_gpu_bytes=GPU_INDEX_MAX_BYTES):
    """安全读取 .index（支持中文路径），在显存预算内构建 GPU FP16 检索矩阵。"""
    index_path = (index_path or "").strip()
    if not index_path or not os.path.isfile(index_path):
        return None
    with open(index_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    idx = faiss.deserialize_index(raw)
    del raw
    ntotal = int(getattr(idx, "ntotal", 0) or 0)
    dim = int(getattr(idx, "d", 0) or 0)
    if ntotal <= 0 or dim <= 0:
        return None
    big_npy = np.ascontiguousarray(idx.reconstruct_n(0, ntotal), dtype=np.float32)
    bundle = IndexBundle(path=index_path, backend="cpu_faiss")
    bundle.ntotal = ntotal
    bundle.dim = dim
    bundle.cpu_index = idx
    bundle.big_npy = big_npy

    dev_type = str(getattr(device, "type", device) or "").lower()
    fp16_bytes = ntotal * dim * 2
    if dev_type.startswith("cuda") and fp16_bytes <= int(max_gpu_bytes):
        try:
            n2 = np.einsum("ij,ij->i", big_npy, big_npy).astype(np.float32)
            use_fp16_dist = bool(float(np.max(n2)) < 30000.0)
            bundle.gpu_db = torch.from_numpy(big_npy).to(device=device, dtype=torch.float16)
            bundle.gpu_n2_f32 = torch.from_numpy(n2).to(device=device, dtype=torch.float32).unsqueeze(0)
            if use_fp16_dist:
                bundle.gpu_half_n2 = (0.5 * bundle.gpu_n2_f32).to(torch.float16)
            bundle.use_fp16_dist = use_fp16_dist
            bundle.backend = "gpu_fp16"
            bundle.cpu_index = None
            bundle.big_npy = None
        except Exception:
            bundle.gpu_db = None
            bundle.gpu_half_n2 = None
            bundle.gpu_n2_f32 = None
            bundle.backend = "cpu_faiss"
    return bundle


def _speech_inflection(semi, voiced, strength):
    """只根据已出现的音高走势调整重音，保持清音间隙和稳定长音。"""
    # 连续浊音内分别估计 30 ms 和 160 ms 趋势，跨停顿不借用上个音节。
    # 用前缀和计算变长窗口，左端截在最近一次清音之后。
    pos = np.flatnonzero(voiced)
    starts = np.maximum.accumulate(np.where(np.diff(pos, prepend=-2) > 1, np.arange(pos.size), 0))
    end = np.arange(1, pos.size + 1)
    acc = np.empty(pos.size + 1, dtype=np.float64)
    acc[0] = 0.0
    np.cumsum(semi, dtype=np.float64, out=acc[1:])

    def local_mean(n):
        left = np.maximum(starts, end - n)
        return (acc[1:] - acc[left]) / (end - left)

    motion = local_mean(3) - local_mean(16)
    # 不放大孤立跳音，下降段的幅度小于上扬段，避免句尾进一步下坠。
    trust = np.clip((5.0 - np.abs(motion)) / 2.0, 0.0, 1.0)
    lift = np.tanh(motion / 1.8) * np.where(motion > 0.0, 0.95, 0.35)
    return semi + (strength * trust * lift).astype(np.float32)


class FastRVC(rvc_for_realtime.RVC):
    """继承上游 RVC：GPU FP16 索引 + 中文路径 + RMVPE 置信度门控 + 高音质运行时热补丁。"""

    @staticmethod
    def _should_use_full_fp32(device):
        """显存 >= 6 GB 的 CUDA 显卡默认全链路 FP32（HuBERT + RMVPE + net_g），支持 RVC_FULL_FP32=0/1 覆盖。"""
        env = os.environ.get("RVC_FULL_FP32")
        if env in ("0", "1"):
            return env == "1"
        dev_str = str(getattr(device, "type", device) or "").lower()
        if not dev_str.startswith("cuda") or not torch.cuda.is_available():
            return False
        try:
            props = torch.cuda.get_device_properties(device)
            return int(getattr(props, "total_memory", 0)) >= 6 * (1024 ** 3)
        except Exception:
            return False

    def _call_base_init(self, key, formant, pth_path, index_path, index_rate, cfg, seed_rvc):
        """兼容新版 infer.rtrvc.RVC 与老版 tools.rvc_for_realtime.RVC（含 n_cpu/inp_q/opt_q）的构造签名。"""
        base_init = super().__init__
        try:
            params = list(inspect.signature(base_init).parameters.keys())
        except Exception:
            params = []
        if "inp_q" in params or "opt_q" in params or "n_cpu" in params:
            kwargs = {
                "key": key,
                "pth_path": pth_path,
                "index_path": index_path,
                "index_rate": index_rate,
                "n_cpu": 1,
                "inp_q": None,
                "opt_q": None,
                "config": cfg,
                "last_rvc": seed_rvc,
            }
            if "formant" in params:
                kwargs["formant"] = formant
            base_init(**{k: v for k, v in kwargs.items() if k in params})
            if not hasattr(self, "formant"):
                self.formant = formant
            if not hasattr(self, "formant_shift"):
                self.formant_shift = float(formant or 0.0)
            return
        if params and "formant" not in params:
            base_init(key, pth_path, index_path, index_rate, cfg, seed_rvc)
            self.formant = formant
            if not hasattr(self, "formant_shift"):
                self.formant_shift = float(formant or 0.0)
            return
        base_init(key, formant, pth_path, index_path, index_rate, cfg, seed_rvc)

    def __init__(
        self, key, formant, pth_path, index_path, index_rate, config, last_rvc=None,
    ):
        # 切换推理显卡/CPU 时绝不复用旧设备上的 HuBERT / RMVPE / 索引张量
        if last_rvc is not None and str(getattr(last_rvc, "device", "")) != str(config.device):
            last_rvc = None
        orig_is_half = bool(getattr(config, "is_half", False))
        prec_mode = str(getattr(config, "precision_mode", "auto") or "auto").strip().lower()
        if prec_mode not in ("auto", "fp16", "fp32"):
            prec_mode = "auto"
        if prec_mode == "fp16" and orig_is_half:
            full_fp32 = False
            want_half = True
            want_vocoder_fp32 = False
        elif prec_mode == "fp32":
            full_fp32 = True
            want_half = False
            want_vocoder_fp32 = True
        else:
            full_fp32 = self._should_use_full_fp32(config.device)
            want_half = orig_is_half and not full_fp32
            want_vocoder_fp32 = True
        if last_rvc is not None and getattr(last_rvc, "model", None) is not None:
            try:
                old_is_fp32 = next(last_rvc.model.parameters()).dtype == torch.float32
                if old_is_fp32 == want_half:
                    last_rvc = None
            except Exception:
                pass
        # FP16 模式：支持半精度的 CUDA 显卡全链路（HuBERT + RMVPE + net_g）运行 FP16，显著降低显存与算力占用；
        # 自动/FP32 模式：通过 is_half=False 代理配置让 net_g 保留原生 23-bit FP32 权重。
        init_cfg = _Fp32ConfigProxy(config) if want_vocoder_fp32 else config
        with _torch_load_compat():
            if want_half or (not _HAS_INFER_HUBERT):
                seed_rvc = last_rvc
                if seed_rvc is None:
                    hubert_model = load_hubert_model(config.device, want_half)
                    seed_rvc = types.SimpleNamespace(model=hubert_model, pth_path="", device=None)
                self._call_base_init(key, formant, pth_path, index_path, 0.0, init_cfg, seed_rvc)
                self.config = config
                self.is_half = bool(want_half)
            else:
                self._call_base_init(key, formant, pth_path, index_path, 0.0, init_cfg, last_rvc)
                self.config = config
                self.is_half = False
        if getattr(self, "net_g", None) is None:
            raise RuntimeError(
                _diagnose_rvc_load_error(
                    pth_path, config.device, hubert_missing=getattr(self, "model", None) is None,
                )
            )
        if _HAS_INFER_HUBERT and self.model is not getattr(last_rvc, "model", None):
            from infer import hubert
            model_dir = getattr(hubert, "HUBERT_MODEL_PATH", None)
            if model_dir:
                _restore_legacy_hubert_norm(self.model, model_dir)
        # 补齐老版 tools.rvc_for_realtime.RVC 可能缺失的属性，统一张量类型的 pitch 缓存
        if not hasattr(self, "formant_shift"):
            self.formant_shift = float(getattr(self, "formant", formant) or 0.0)
        if not hasattr(self, "infer_count"):
            self.infer_count = 0
        if not hasattr(self, "resample_kernel") or not isinstance(getattr(self, "resample_kernel", None), dict):
            self.resample_kernel = {}
        if hasattr(self, "cache_pitch") and not torch.is_tensor(self.cache_pitch):
            self.cache_pitch = torch.from_numpy(np.asarray(self.cache_pitch, dtype=np.int64)).to(self.device)
        if hasattr(self, "cache_pitchf") and not torch.is_tensor(self.cache_pitchf):
            self.cache_pitchf = torch.from_numpy(np.asarray(self.cache_pitchf, dtype=np.float32)).to(self.device)
        try:
            _gf0_params = inspect.signature(super().get_f0).parameters
        except (AttributeError, TypeError, ValueError):
            _gf0_params = {}
        self._get_f0_needs_ncpu = ("n_cpu" in _gf0_params) or (len(_gf0_params) >= 4)
        # 只检查绑定方法的显式位置参数。不要把 *args, **kwargs 误判为 1227。
        self._get_f0_two_args = len(_gf0_params) == 2 and all(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in _gf0_params.values()
        )
        self.full_fp32 = (not self.is_half) and bool(want_vocoder_fp32)
        self.index_path = index_path
        self.index_rate = 0.0
        self._index_bundle = None
        self.index_backend = "none"
        self.f0_conf_gate = True
        self.f0_smooth = True
        self.preserve_unvoiced = True
        self.protect = 0.33
        self.vocoder_fp32 = bool(want_vocoder_fp32)
        self.coherent_flow_noise = True
        self.naturalness = 0.0
        self.linked_speech = False
        self._speech_prefix = None
        self._vowel = None
        self._f0_ema_semi = None
        self._conf_pitch_ref_semi = None
        self._conf_ref_stale_blocks = 0
        self.last_f0_conf = None
        self.last_f0_conf_mean = 0.0
        self.last_f0_gated_frames = 0

        if self.vocoder_fp32:
            self.net_g = self.net_g.float()
        elif self.is_half:
            self.net_g = self.net_g.half()
        _patch_net_g_hifi(self.net_g, getattr(self, "if_f0", 1))

        inter_ch = int(getattr(getattr(self.net_g, "enc_p", None), "out_channels", 192))
        self._cpu_rng = np.random.default_rng()
        ring_total = _FLOW_NOISE_RING + _FLOW_NOISE_PAD
        prev_ring = getattr(last_rvc, "_noise_ring", None) if last_rvc is not None else None
        if prev_ring is not None and tuple(prev_ring.shape) == (1, inter_ch, ring_total):
            self._noise_ring = prev_ring.to(device=self.device, dtype=torch.float32)
            self._noise_cursor = int(getattr(last_rvc, "_noise_cursor", 0)) % _FLOW_NOISE_RING
        else:
            self._noise_ring = self._build_noise_ring(inter_ch)
            self._noise_cursor = 0
        self.cache_noise_z = self._noise_ring[:, :, :_FLOW_NOISE_PAD]
        # 缓存常驻 GPU 常量张量，消除每块 CPU->GPU 拷贝与隐式同步
        self._sid_tensor = torch.zeros(1, device=self.device, dtype=torch.long)
        self._warp_offset = 0
        self._phase_anchor = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        self._plen_cache = {}
        self.speech_profile = load_profile(pth_path, self)
        # last_rvc 已排除了设备切换。重用特征网络，不重用旧音色的音高历史。
        self.astra_pitch = getattr(last_rvc, "astra_pitch", None)

        rate = float(index_rate or 0.0)
        if rate != 0.0 and index_path and os.path.isfile(index_path):
            prev_bundle = getattr(last_rvc, "_index_bundle", None) if last_rvc is not None else None
            if prev_bundle is not None and prev_bundle.path == index_path:
                self.apply_index_bundle(prev_bundle, index_path, rate)
            else:
                bundle = load_index_bundle(index_path, self.device)
                self.apply_index_bundle(bundle, index_path, rate)

    def apply_index_bundle(self, bundle, index_path, index_rate):
        """在锁内原子应用已加载的索引资源包（支持清空与 v1/v2 维度校验防崩溃）。"""
        self.index_path = index_path or ""
        rate = float(index_rate or 0.0)
        expected_dim = 256 if getattr(self, "version", "v2") == "v1" else 768
        self.index_mismatch = None
        if bundle is not None and bundle.dim != expected_dim:
            self.index_mismatch = (expected_dim, bundle.dim)
            bundle = None
        if bundle is None or rate <= 0.0:
            self._index_bundle = None
            self.index_backend = "none"
            for attr in ("index", "big_npy"):
                if hasattr(self, attr):
                    delattr(self, attr)
            self.index_rate = 0.0
            return
        self._index_bundle = bundle
        self.index_backend = bundle.backend
        self.index_rate = rate
        if bundle.backend == "cpu_faiss":
            self.index = bundle.cpu_index
            self.big_npy = bundle.big_npy
        else:
            for attr in ("index", "big_npy"):
                if hasattr(self, attr):
                    delattr(self, attr)

    def change_index_rate(self, new_index_rate):
        rate = float(new_index_rate or 0.0)
        if rate > 0.0 and self._index_bundle is None and self.index_path and os.path.isfile(self.index_path):
            bundle = load_index_bundle(self.index_path, self.device)
            self.apply_index_bundle(bundle, self.index_path, rate)
            return
        self.index_rate = rate

    def change_formant(self, new_formant):
        """兼容老版缺少 change_formant() 的上游 RVC 类，实时同步共振峰偏移。"""
        val = float(new_formant or 0.0)
        base_fn = getattr(super(), "change_formant", None)
        if callable(base_fn):
            base_fn(val)
        self.formant_shift = val
        self.formant = val

    def change_protect(self, new_protect):
        self.protect = max(0.0, min(0.5, float(new_protect)))

    def change_naturalness(self, amount):
        self.naturalness = max(0.0, min(1.0, float(amount or 0.0)))
        if self.naturalness <= 0.005:
            self._f0_ema_semi = None

    def _search_index_gpu(self, q_slice):
        """纯 GPU FP16 精确 Top-8 检索与反距离加权，零 GPU↔CPU 同步。"""
        b = self._index_bundle
        db = b.gpu_db
        k = min(8, db.shape[0])
        q_f16 = q_slice.to(torch.float16)
        if b.use_fp16_dist and b.gpu_half_n2 is not None:
            score_proxy = torch.addmm(
                b.gpu_half_n2.expand(q_f16.shape[0], -1), q_f16, db.t(), beta=1.0, alpha=-1.0
            )
            top_proxy, ix = torch.topk(score_proxy, k=k, dim=1, largest=False, sorted=False)
            q_n2 = (q_slice.float() ** 2).sum(dim=1, keepdim=True)
            d2 = torch.clamp(q_n2 + 2.0 * top_proxy.float(), min=1e-6)
        else:
            dot = torch.matmul(q_f16, db.t()).float()
            proxy = b.gpu_n2_f32 - 2.0 * dot
            top_proxy, ix = torch.topk(proxy, k=k, dim=1, largest=False, sorted=False)
            q_n2 = (q_slice.float() ** 2).sum(dim=1, keepdim=True)
            d2 = torch.clamp(q_n2 + top_proxy, min=1e-6)
        w = torch.reciprocal(d2).square()
        w = w / w.sum(dim=1, keepdim=True)
        mixed = torch.sum(db[ix].float() * w.unsqueeze(-1), dim=1)
        return mixed.to(q_slice.dtype)

    def _gate_rmvpe_f0_by_conf(self, f0, max_prob):
        """基于 RMVPE 逐帧置信度（max_prob）抑制弱音/气声段的连续半频塌陷。"""
        out = f0.astype(np.float32, copy=True)
        hi_mask = (out > 50.0) & (max_prob >= 0.12)
        if np.any(hi_mask):
            cur_ref = float(np.median(12.0 * np.log2(out[hi_mask])))
            ref_semi = cur_ref
            self._conf_pitch_ref_semi = cur_ref
            self._conf_ref_stale_blocks = 0
        else:
            self._conf_ref_stale_blocks += 1
            if self._conf_ref_stale_blocks > 8:
                self._conf_pitch_ref_semi = None
            ref_semi = self._conf_pitch_ref_semi
        if ref_semi is None:
            return out, 0

        voiced = out > 0.0
        lo_mask = voiced & (max_prob < 0.10)
        if not np.any(lo_mask):
            return out, 0

        semi = np.where(voiced, 12.0 * np.log2(np.maximum(out, 1.0)), 0.0)
        diff = semi - ref_semi
        bad = lo_mask & (
            (diff < -5.8)
            | (np.abs(diff) > 8.5)
            | ((max_prob < 0.050) & (np.abs(diff) > 5.0))
        )
        gated = int(np.count_nonzero(bad))
        if gated > 0:
            if getattr(self, "preserve_unvoiced", True) or np.any(voiced & ~bad):
                out[bad] = 0.0
            else:
                out[bad] = float(2.0 ** (ref_semi / 12.0))
        return out, gated

    @staticmethod
    def _bridge_short_unvoiced(f0, max_gap=3):
        """仅桥接浊音内部 <=30 ms 微断层，保留真实清辅音/气口 f0=0（根治清音电音蜂鸣）。"""
        out = f0.astype(np.float32, copy=True)
        n = out.shape[0]
        if n < 3:
            return out
        i = 0
        while i < n:
            if out[i] > 0.0:
                i += 1
                continue
            j = i
            while j < n and out[j] <= 0.0:
                j += 1
            gap = j - i
            if i > 0 and j < n and gap <= max_gap:
                left_f, right_f = float(out[i - 1]), float(out[j])
                if left_f > 20.0 and right_f > 20.0:
                    if abs(12.0 * np.log2(right_f / left_f)) <= 5.0:
                        for k in range(gap):
                            alpha = (k + 1.0) / (gap + 1.0)
                            out[i + k] = left_f + alpha * (right_f - left_f)
            i = j
        return out

    @staticmethod
    def _clean_f0_spikes(f0):
        """在 CPU numpy 侧直接抑制 1–2 帧孤立八度劈叉，避免上传 GPU 后二次回传同步。"""
        n = f0.shape[0]
        if n < 5:
            return f0
        out = f0.astype(np.float32, copy=True)
        valid = out > 20.0
        if int(np.count_nonzero(valid)) < 5:
            return out
        semi = np.where(valid, 12.0 * np.log2(np.maximum(out, 1.0)), 0.0)
        for i in range(2, n - 2):
            if not (valid[i - 1] and valid[i] and valid[i + 1]):
                continue
            left = 0.5 * (semi[i - 2] + semi[i - 1]) if valid[i - 2] else semi[i - 1]
            right = 0.5 * (semi[i + 1] + semi[i + 2]) if valid[i + 2] else semi[i + 1]
            if abs(left - right) <= 3.5:
                ref = 0.5 * (left + right)
                if abs(semi[i] - ref) >= 5.5:
                    semi[i] = ref
                    out[i] = float(2.0 ** (ref / 12.0))
        for i in range(1, n - 3):
            if not (valid[i - 1] and valid[i] and valid[i + 1] and valid[i + 2]):
                continue
            if abs(semi[i - 1] - semi[i + 2]) <= 3.5:
                ref = 0.5 * (semi[i - 1] + semi[i + 2])
                if abs(semi[i] - ref) >= 6.0 and abs(semi[i + 1] - ref) >= 6.0:
                    s1 = semi[i - 1] + (semi[i + 2] - semi[i - 1]) / 3.0
                    s2 = semi[i - 1] + 2.0 * (semi[i + 2] - semi[i - 1]) / 3.0
                    semi[i], semi[i + 1] = s1, s2
                    out[i] = float(2.0 ** (s1 / 12.0))
                    out[i + 1] = float(2.0 ** (s2 / 12.0))
        return out

    def _pitch_tensor(self, f0):
        if getattr(self, "f0_smooth", True) and not torch.is_tensor(f0):
            arr = np.asarray(f0, dtype=np.float32).reshape(-1)
            if arr.size >= 5:
                f0 = self._clean_f0_spikes(arr)
        if not torch.is_tensor(f0):
            pitchf = torch.from_numpy(np.asarray(f0, dtype=np.float32))
        else:
            pitchf = f0
        # 同一流中的 Mel 量化和解码会顺序读取。避免在此等 HuBERT 全部跑完。
        pitchf = pitchf.float().to(self.device, non_blocking=True).reshape(-1)
        return torch.nan_to_num(pitchf, nan=0.0, posinf=0.0, neginf=0.0)

    def get_f0_post(self, f0):
        # 离散音高才需要 Mel 量化。连续基频只清理异常值并送到推理设备。
        pitchf = self._pitch_tensor(f0)
        f0_mel = 1127.0 * torch.log(1.0 + torch.clamp(pitchf, min=0.0) / 700.0)
        f0_mel_min = float(getattr(self, "f0_mel_min", 1127.0 * math.log(1.0 + 50.0 / 700.0)))
        f0_mel_max = float(getattr(self, "f0_mel_max", 1127.0 * math.log(1.0 + 1100.0 / 700.0)))
        span = max(1e-6, f0_mel_max - f0_mel_min)
        f0_mel = torch.where(
            f0_mel > 0.0,
            (f0_mel - f0_mel_min) * 254.0 / span + 1.0,
            f0_mel,
        )
        coarse = torch.round(f0_mel.clamp(1.0, 255.0)).long()
        return coarse, pitchf

    def _reshape_f0_natural(self, f0_shifted, f0_up_key, center_rate=0.12):
        """0 延迟跨声线自然度重塑：温和展宽平直语调起伏 + 句尾软托底/软顶防中性恐怖谷露馅。"""
        amt = float(getattr(self, "naturalness", 0.0) or 0.0)
        if amt <= 0.005:
            return f0_shifted
        out = np.asarray(f0_shifted, dtype=np.float32).copy()
        voiced = out > 20.0
        if int(np.count_nonzero(voiced)) < 4:
            return out
        semi = 12.0 * np.log2(out[voiced])
        # 历史中心放在输入音域。热调变调或共振峰时，目标音高立即跟随新值。
        up = float(f0_up_key or 0.0)
        med = float(np.median(semi)) - up
        # 单次快照避免与 UI 线程 change_naturalness(0) 置 None 发生竞态
        prev_ema = self._f0_ema_semi
        if prev_ema is None or abs(med - prev_ema) > 9.0:
            center = med
        else:
            center = (1.0 - center_rate) * prev_ema + center_rate * med
        self._f0_ema_semi = center
        center += up

        # 1) 轻柔语调起伏微展（严格保持原始自然旋律，不产生电音平直感）
        stretch = 1.0 + 0.12 * amt
        delta = semi - center
        semi = center + 11.0 * np.tanh((delta * stretch) / 11.0)

        # 2) 严格单调（斜率恒 >= 0.58）超低音防气泡音保护：放行 180-235 Hz 正常女声句尾自然落音
        if up >= 4.5:
            edge_semi = 12.0 * math.log2(175.0 + 10.0 * amt)
            lo = semi < edge_semi
            if np.any(lo):
                b = edge_semi - semi[lo]
                semi[lo] = semi[lo] + 0.42 * (b * b) / (b + 2.5)
        elif up <= -4.5:
            edge_semi = 12.0 * math.log2(205.0 - 10.0 * amt)
            hi = semi > edge_semi
            if np.any(hi):
                a = semi[hi] - edge_semi
                semi[hi] = semi[hi] - 0.42 * (a * a) / (a + 2.5)

        if up > 4.5 and amt > 0.5:
            strength = min(1.0, (up - 4.5) / 4.0) * min(1.0, (amt - 0.5) * 3.0)
            semi = _speech_inflection(semi, voiced, strength)
        out[voiced] = np.clip(np.power(2.0, semi / 12.0), 50.0, 1080.0).astype(np.float32)
        return out

    def _release_quiet_tail_f0(self, f0, x_16k, frm_precomputed=None):
        """句尾低能量气声/气泡音去浊：音量衰减至活跃说话 -22 dB 以下时释放 f0=0，让尾音自然化为轻气声而非机械蜂鸣。"""
        out = np.asarray(f0, dtype=np.float32)
        if out.size < 4 or (x_16k is None and frm_precomputed is None):
            return out
        if frm_precomputed is not None:
            n_f = min(out.size, int(frm_precomputed.size))
            if n_f < 4:
                return out
            frm = frm_precomputed[:n_f]
        elif torch.is_tensor(x_16k):
            x_1d = x_16k.detach().float().reshape(-1)
            n_f = min(out.size, int(x_1d.shape[0]) // 160)
            if n_f < 4:
                return out
            frm = (
                torch.sqrt(
                    x_1d[: n_f * 160].view(n_f, 160).square().mean(dim=1) + 1e-12
                )
                .cpu()
                .numpy()
            )
        else:
            x_np = np.asarray(x_16k, dtype=np.float32).reshape(-1)
            n_f = min(out.size, x_np.size // 160)
            if n_f < 4:
                return out
            frm = np.sqrt(np.mean(x_np[: n_f * 160].reshape(n_f, 160) ** 2, axis=1) + 1e-12)
        p90 = float(np.percentile(frm, 90))
        ema = getattr(self, "_active_rms_ema", None)
        if ema is None or p90 > ema:
            ema = p90 if ema is None else (0.70 * ema + 0.30 * p90)
        else:
            ema = max(p90, 0.94 * ema)
        self._active_rms_ema = float(ema)
        thr = max(1e-4, 0.055 * ema)
        quiet = frm < thr
        if np.any(quiet & (out[:n_f] > 0.0)):
            out = out.copy()
            out[:n_f][quiet] = 0.0
        return out

    def _finalize_f0(self, f0, f0_up_key, center_rate=0.12):
        if getattr(self, "preserve_unvoiced", True):
            f0 = self._bridge_short_unvoiced(f0, max_gap=3)
        else:
            uv = f0 == 0
            if np.any(~uv):
                f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        f0 = f0 * pow(2, f0_up_key / 12)
        f0 = self._reshape_f0_natural(f0, f0_up_key, center_rate)
        profile = self.active_speech_profile()
        if profile is not None:
            continuous = profile.continuous(self, f0, float(f0_up_key))
            if continuous is not f0:
                return self.get_f0_post(f0)[0], self._pitch_tensor(continuous)
        return self.get_f0_post(f0)

    def active_speech_profile(self):
        # 外部检索库按通用 HuBERT 特征建索引。启用检索时保留通用路径。
        if getattr(self, "index_rate", 0.) > 0.:
            return None
        # 直接跟随已有音调和自然度。手动关掉自然度或回到低移调时使用原校准。
        realtime = getattr(self, "realtime_profile", None)
        if realtime is not None and self.naturalness > .005 and self.f0_up_key > 4.5:
            return realtime
        return getattr(self, "speech_profile", None)

    def prepare_astra(self, block_samples):
        """在开流或切换前装载，避免在音频回调里编译 CPU 内核。"""
        if getattr(self, "astra_pitch", None) is None:
            pitch = AstraPitch(self.device)
            pitch.warm(analysis_samples(block_samples, 0, 16000 + block_samples))
            self.astra_pitch = pitch
        return self.astra_pitch

    def _decode_astra(self, x, key, hz, confidence, energy, center_rate, vowel_window):
        # Astra 已按其自身的置信度门限筛选，不能套用 RMVPE 概率值。
        active = hz > 0.
        self.last_f0_conf = confidence
        self.last_f0_conf_mean = float(confidence[active].mean()) if active.any() else 0.
        if self.preserve_unvoiced:
            hz = self._release_quiet_tail_f0(hz, x, frm_precomputed=energy)
        self.last_f0_gated_frames = int(np.count_nonzero(active & (hz == 0.)))
        if vowel_window is not None:
            back, length = vowel_window
            start = hz.size - 1 - back
            self._vowel.follow_pitch(hz[max(0, start):max(0, start + length)], key)
        return self._finalize_f0(hz, key, center_rate)

    def get_f0_rmvpe(self, x, f0_up_key):
        return self._decode_rmvpe(x, f0_up_key, *self._predict_rmvpe(x))

    def _predict_rmvpe(self, x):
        """先取回音高分布与帧能量，让后续 CPU 解码可与 HuBERT 并行。"""
        if not hasattr(self, "model_rmvpe"):
            self.model_rmvpe = create_rmvpe_model(
                "assets/rmvpe/rmvpe.pt", is_half=self.is_half, device=self.device,
            )
        rmvpe = self.model_rmvpe
        if hasattr(rmvpe, "extract_mel"):
            mel = rmvpe.extract_mel(x, center=True)
        else:
            x_t = x if torch.is_tensor(x) else torch.from_numpy(np.asarray(x, dtype=np.float32))
            x_t = x_t.float().to(rmvpe.device)
            if x_t.ndim == 1:
                x_t = x_t.unsqueeze(0)
            mel = rmvpe.mel_extractor(x_t, center=True)
        hidden = rmvpe.mel2hidden(mel)
        # 在 hidden 同步前先向 GPU 提交 10ms RMS 计算，与 RMVPE 同一波完成，省去二次同步等待
        frm_t = None
        if getattr(self, "preserve_unvoiced", True) and torch.is_tensor(x):
            x_1d = x.detach().float().reshape(-1)
            n_fx = int(x_1d.shape[0]) // 160
            if n_fx >= 4:
                frm_t = torch.sqrt(x_1d[: n_fx * 160].view(n_fx, 160).square().mean(dim=1) + 1e-12)
        if "privateuseone" not in str(rmvpe.device):
            hidden_np = hidden.squeeze(0).float().cpu().numpy()
        else:
            hidden_np = np.asarray(hidden[0], dtype=np.float32)
        frm_np = frm_t.cpu().numpy() if frm_t is not None else None
        return hidden_np, frm_np

    def _decode_rmvpe(self, x, f0_up_key, hidden_np, frm_np, center_rate=0.12, vowel_window=None):
        max_prob = np.max(hidden_np, axis=1)
        f0 = self.model_rmvpe.decode(hidden_np, thred=0.03)
        voiced_raw = f0 > 0.0
        self.last_f0_conf = max_prob
        self.last_f0_conf_mean = (
            float(np.mean(max_prob[voiced_raw])) if np.any(voiced_raw) else 0.0
        )
        gated = 0
        if getattr(self, "f0_conf_gate", True):
            f0, gated = self._gate_rmvpe_f0_by_conf(f0, max_prob)
        if getattr(self, "preserve_unvoiced", True):
            f0 = self._release_quiet_tail_f0(f0, x, frm_precomputed=frm_np)
        self.last_f0_gated_frames = gated
        if vowel_window is not None:
            # pitch[3:-1] 写入缓存末端。只取与本次解码窗口重叠的帧，排除前瞻。
            back, length = vowel_window
            start = len(f0) - 1 - back
            self._vowel.follow_pitch(f0[max(3, start):max(3, start + length)], f0_up_key)
        return self._finalize_f0(f0, f0_up_key, center_rate)

    def _build_noise_ring(self, inter_ch):
        """一次性生成带尾部环绕镜像的 GPU 高斯白噪表（零逐块 CPU RNG 与 H2D 拷贝，兼容 CUDA Graph）。"""
        base = self._cpu_rng.standard_normal((1, inter_ch, _FLOW_NOISE_RING)).astype(np.float32)
        ring = np.concatenate((base, base[:, :, :_FLOW_NOISE_PAD]), axis=2)
        return torch.from_numpy(ring).to(device=self.device, dtype=torch.float32)

    def reset_flow_noise(self):
        """刷新 Flow 隐变量环形白噪表与动态统计状态（避免预热正弦波污染首句声线）。"""
        self.reset_speech_history()
        self._f0_ema_semi = None
        self._warp_offset = 0
        self._phase_anchor.zero_()
        self._active_rms_ema = None
        self._conf_pitch_ref_semi = None
        self._conf_ref_stale_blocks = 0
        ring = getattr(self, "_noise_ring", None)
        if ring is None:
            return
        self._noise_cursor = int(self._cpu_rng.integers(0, _FLOW_NOISE_RING))

    def get_f0_fcpe(self, x, f0_up_key):
        if not hasattr(self, "model_fcpe"):
            self.model_fcpe = create_fcpe_model(self.device)
        f0 = self.model_fcpe.infer(
            x.unsqueeze(0).float(), sr=16000, decoder_mode="local_argmax", threshold=0.006,
        ).squeeze().detach().cpu().numpy()
        if getattr(self, "preserve_unvoiced", True):
            f0 = self._release_quiet_tail_f0(f0, x)
        return self._finalize_f0(f0, f0_up_key)

    def _apply_index_retrieval(self, feats, skip_head):
        """执行索引检索（优先纯 GPU FP16 矩阵 Top-K，超大索引自动回退 CPU FAISS）。"""
        rate = float(getattr(self, "index_rate", 0.0) or 0.0)
        if rate <= 0.0:
            return
        start = skip_head // 2
        b = self._index_bundle
        if b is not None and b.backend == "gpu_fp16" and b.gpu_db is not None:
            q_slice = feats[0][start:]
            if b.dim != q_slice.shape[-1]:
                return
            mixed = self._search_index_gpu(q_slice)
            feats[0][start:] = mixed * rate + (1.0 - rate) * q_slice
            return
        cpu_idx = getattr(self, "index", None)
        big_npy = getattr(self, "big_npy", None)
        if cpu_idx is not None and big_npy is not None:
            npy = feats[0][start:].cpu().numpy().astype("float32")
            if getattr(cpu_idx, "d", npy.shape[-1]) != npy.shape[-1]:
                return
            score, ix = cpu_idx.search(npy, k=8)
            if (ix >= 0).all():
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
                feats[0][start:] = (
                    torch.from_numpy(npy).to(device=self.device, dtype=feats.dtype) * rate
                    + (1.0 - rate) * feats[0][start:]
                )

    def _use_native_f0(self, method):
        """1227 删除了 PM 分支。能用 Praat 时保持原来的 PM 音高和帧时序。"""
        if not getattr(self, "_get_f0_two_args", False) or method in ("rmvpe", "fcpe"):
            return False
        if method != "pm":
            return True
        if not hasattr(self, "_pm_sound"):
            try:
                from parselmouth import Sound
            except (ImportError, OSError) as exc:
                self._pm_sound = None
                logging.getLogger("rvc_studio").warning(
                    "当前底包未提供可用的 Praat PM，使用底包原生音高提取器（1227 为 AstraF0）。"
                    "音高设置未改动。%s", exc,
                )
            else:
                self._pm_sound = Sound
        return self._pm_sound is None

    def _pm_compat(self, x, semitones):
        """复现旧底包 PM 的端点、插值与移调，再使用 Studio 的量化流程。"""
        wave = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        frames = wave.size // 160 + 1
        pad = math.ceil(1.5 * 16000 / 65)
        pitch = self._pm_sound(np.pad(wave, (pad, pad + 1)), 16000).to_pitch_ac(
            time_step=0.01, voicing_threshold=0.6, pitch_floor=65, pitch_ceiling=1100,
        )
        hz = pitch.selected_array["frequency"][:frames].copy()
        if hz.size < frames:
            hz = np.pad(hz, (0, frames - hz.size))
        voiced = np.flatnonzero(hz)
        if voiced.size:
            missing = np.flatnonzero(hz == 0)
            hz[missing] = np.interp(missing, voiced, hz[voiced])
        hz *= 2 ** (semitones / 12)
        return self.get_f0_post(hz)

    def _dispatch_get_f0(self, x, f0_up_key, f0method):
        """兼容上游 get_f0 的两参、三参和带 n_cpu 的四参接口。"""
        if f0method == "rmvpe":
            return self.get_f0_rmvpe(x, f0_up_key)
        if f0method == "fcpe":
            return self.get_f0_fcpe(x, f0_up_key)
        if self._use_native_f0(f0method):
            coarse, pitchf = self.get_f0(x, f0_up_key)
        elif getattr(self, "_get_f0_two_args", False):
            return self._pm_compat(x, f0_up_key)
        elif getattr(self, "_get_f0_needs_ncpu", False):
            try:
                coarse, pitchf = self.get_f0(x, f0_up_key, 1, f0method)
            except (TypeError, AttributeError):
                x_arg = x.detach().cpu().numpy() if torch.is_tensor(x) else x
                coarse, pitchf = self.get_f0(x_arg, f0_up_key, 1, f0method)
        else:
            coarse, pitchf = self.get_f0(x, f0_up_key, f0method)
        if not torch.is_tensor(coarse):
            coarse = torch.from_numpy(np.asarray(coarse, dtype=np.int64)).to(self.device)
        if not torch.is_tensor(pitchf):
            pitchf = torch.from_numpy(np.asarray(pitchf, dtype=np.float32)).to(self.device)
        return coarse, pitchf

    def reset_speech_history(self):
        self._speech_prefix = None
        self._vowel = None

    def _speech_history(self, input_wav, shift, skip_head, speech):
        """只在远端历史中跳过连续静音。近端、待输出区和真实前瞻均按原时钟推进。"""
        # 以 10 ms 为单位。至少留足 1.2 秒未改动的历史给音高分析和解码器。
        size, quiet_frames = 80, 48
        if (speech <= 0.0 or self.version != "v2" or self.if_f0 != 1
                or skip_head < size + 120 or shift > quiet_frames):
            self._speech_prefix = None
            return input_wav, None

        # 此时音高缓存尚未左移。对应同一段历史的音高从原位置往后取 shift 帧。
        start = shift - input_wav.numel() // 160
        left = input_wav[:size * 160].view(size, 160)
        current = (left, self.cache_pitch[start:start + size], self.cache_pitchf[start:start + size])
        previous = self._speech_prefix
        if previous is None:
            # 不保留指向滑动窗口的视图。
            self._speech_prefix = tuple(x.clone() for x in current)
            return input_wav, None

        # 仅当远端末尾持续安静时才暂停滚动。整窗已静音就丢弃上句话。
        # 两个条件留在设备上，避免为了判断停顿而同步 GPU。
        quiet = left[-quiet_frames:].float().square().mean() < 0.002**2
        silent = input_wav.float().square().mean() < 0.001**2

        def advance(old, now):
            shifted = torch.cat((old[shift:], now[-shift:]))
            return torch.where(silent, now, torch.where(quiet, old, shifted))

        self._speech_prefix = tuple(advance(a, b) for a, b in zip(previous, current))
        audio, pitch, pitchf = self._speech_prefix
        source = torch.cat((audio.flatten(), input_wav[size * 160:]))
        return source, (pitch, pitchf)

    @torch.no_grad()
    def realtime_content(self, input_wav, speech):
        """给对话的 HuBERT 右端留静音区，只返回真实窗口的 20 ms 特征。"""
        samples = input_wav.shape[0]
        source = input_wav.view(1, -1)
        source = source.half() if self.is_half else source.float()
        # 最后几帧靠近 Transformer 的窗口边界，在下一块重算时差异最大。
        # 补零只作用于特征提取，不等新采样，不改变 F0、检索或解码的时基。
        profile = self.active_speech_profile()
        dialogue = speech > 0.0 and self.version == "v2" and self.if_f0 == 1
        padded = dialogue
        if isinstance(profile, SharedProfile) and profile.pad is not None:
            padded = profile.pad > 0
        # 仅在实时对话中增强弱起音，独立于音色配置的尾部补零选项。
        if dialogue:
            strength = source.new_full((1,), speech, dtype=torch.float32) if source.is_cuda else speech
            source = run_cuda_graph(self.model, "speech-onsets", _speech_onsets, source, strength)
        if padded:
            source = F.pad(source, (0, 20 * 160))
        if (dialogue and getattr(self, "linked_speech", False)
                and (profile is None or isinstance(profile, SharedProfile))
                and source.device.type in ("cuda", "cpu")
                and source.size(1) >= 480 and source.size(1) % 160 == 0):
            feats = encode_linked_speech(source, self.model, self.version, extract_hubert_features, profile)
        else:
            feats = extract_voice_features(self, source, profile, realtime=True)
        if padded:
            return feats[:, :(samples + 319) // 320, :]
        return torch.cat((feats, feats[:, -1:, :]), 1)

    @torch.no_grad()
    def infer(
        self, input_wav, block_frame_16k, skip_head, return_length, f0method, lookahead_16k=0,
        speech=0.0, vowel_input=None, prewarm_vowels=False,
    ):
        self.infer_count += 1
        p_len = input_wav.shape[0] // 160
        # 单块快照音调与共振峰，防止滑块线程并发修改导致单块内音高与时长失配
        formant_shift = float(self.formant_shift)
        f0_up_key = float(self.f0_up_key)
        factor = pow(2, formant_shift / 12)
        return_length2 = int(np.ceil(return_length * factor))
        shift = max(1, int(block_frame_16k // 160))
        upp = int(self.tgt_sr) // 100
        # 训练时的 coarse pitch 仍按 pitch - formant 量化。实时 NSF 以目标音高
        # 积分，激励与 z 统一按 upp_res/upp 拉伸，末端恰按其倒数还原。
        warp = self.if_f0 == 1 and self.net_g._rvc_can_warp and formant_shift != 0
        upp_res = max(1, round(factor * upp) if warp else int(factor * upp))

        cache_pitch = None
        cache_pitchf = None
        prediction = None
        if self.if_f0 == 1:
            f0_extractor_frame = int(block_frame_16k) + int(max(0, lookahead_16k)) + 1600
            if f0method in getattr(self, "base_pitch_fallback", ()):
                f0method = "base_astraf0"
            native_f0 = f0method != "astraf0" and self._use_native_f0(f0method)
            if native_f0:
                f0_extractor_frame = int(block_frame_16k) + 16000
            elif f0method == "astraf0":
                f0_extractor_frame = analysis_samples(shift * 160, lookahead_16k, int(input_wav.shape[0]))
            elif f0method == "rmvpe":
                # 短块低延迟档位也保底给足 >=630ms (10080 点) 历史上下文，杜绝 BiGRU 短窗整八度掉帧
                f0_extractor_frame = max(10080, 5120 * ((f0_extractor_frame - 1) // 5120 + 1) - 160)
            elif f0method == "fcpe":
                # 短块下为 FCPE Conformer 保底提供 >=400ms (6400 点) 历史上下文，稳住叠词与连续音节音准
                f0_extractor_frame = max(6400, f0_extractor_frame)
            f0_extractor_frame = min(int(input_wav.shape[0]), f0_extractor_frame)
            f0_input = input_wav[-f0_extractor_frame:]
            if f0method == "astraf0":
                prediction = self.astra_pitch.predict(f0_input, self.preserve_unvoiced)
            elif f0method == "rmvpe":
                prediction = self._predict_rmvpe(f0_input)

        # 同一 CUDA 流异步提交 HuBERT，随后在 CPU 解码上面已取回的分布。
        # 不另建流、线程或排队的音频块。
        source, prefix = self._speech_history(input_wav, shift, skip_head, speech)
        vowel_window = None
        vowel_enabled = (
            (vowel_input is not None or prewarm_vowels)
            and prediction is not None and self.version in ("v1", "v2")
            and self.index_rate <= 0 and formant_shift == 0 and 2 <= shift <= 30
            and (self.speech_profile is None or isinstance(self.speech_profile, SharedProfile))
        )
        if vowel_enabled and vowel_input is not None:
            if self._vowel is None:
                self._vowel = SustainedVowel()
            self._vowel.observe(*vowel_input)
            source = self._vowel.content(source, skip_head)
            if self.net_g._rvc_can_warp:
                vowel_window = (p_len - skip_head, return_length)
        else:
            self._vowel = None
        feats = self.realtime_content(source, speech)
        vowel_warp = False
        if self.if_f0 == 1:
            if prediction is not None:
                # 相邻音高窗口大量重叠。约 4 秒的声区中心只控制语调展宽的
                # 参考点，逐帧音高、轻重音与清浊边界本身不做低通。
                rate = min(0.12, -math.expm1(-0.01 * shift / 4.0))
                decode = self._decode_astra if f0method == "astraf0" else self._decode_rmvpe
                pitch, pitchf = decode(
                    f0_input, f0_up_key - formant_shift, *prediction,
                    center_rate=0.12 + speech * (rate - 0.12),
                    vowel_window=vowel_window,
                )
            else:
                pitch, pitchf = self._dispatch_get_f0(f0_input, f0_up_key - formant_shift, f0method)
            self.cache_pitch[:-shift] = self.cache_pitch[shift:].clone()
            self.cache_pitchf[:-shift] = self.cache_pitchf[shift:].clone()
            n_write = pitch.shape[0] - 4
            if f0method == "astraf0":
                # 只刷新当前解码区、交叠区、SOLA 搜索区和已有前瞻。保留更早的缓存。
                commit_astra_pitch(self.cache_pitch, self.cache_pitchf, pitch, pitchf, p_len - skip_head)
            elif native_f0:
                # 1227 的输出已去掉中心帧，按当前输出区刷新缓存。
                count = min(p_len - int(skip_head), pitch.numel(), self.cache_pitch.numel())
                if count > 0:
                    self.cache_pitch[-count:] = pitch[-count:]
                    self.cache_pitchf[-count:] = pitchf[-count:]
            elif n_write > 0:
                self.cache_pitch[-n_write:] = pitch[3:-1]
                self.cache_pitchf[-n_write:] = pitchf[3:-1]
            cache_pitch = self.cache_pitch[-p_len:]
            cache_pitchf = self.cache_pitchf[-p_len:]
            if prefix is not None:
                # 仅替换送入编码器的远端副本，实际帧缓存仍用于气声、检索与拼接。
                coarse, continuous = prefix
                cache_pitch = torch.cat((coarse, cache_pitch[coarse.numel():]))
                cache_pitchf = torch.cat((continuous, cache_pitchf[continuous.numel():]))
            cache_pitch = cache_pitch[None]
            cache_pitchf = cache_pitchf[None] * (factor if warp else return_length2 / return_length)
            if vowel_window is not None and self._vowel.ratio > 1.:
                # 超高音在较低声区解码，再按原时间轴还原。只换本块的离散条件，
                # 不改连续音高、音高缓存或用户的共振峰设置。
                vowel_warp = warp = True
                upp_res = round(upp * self._vowel.ratio)
                cache_pitch = self.get_f0_post(cache_pitchf[0] * (upp / upp_res))[0][None]

        use_protect = bool(
            self.if_f0 == 1
            and self.index_rate > 0
            and float(getattr(self, "protect", 0.33)) < 0.5
        )
        idx_start = int(skip_head) // 2
        feats0_tail = feats[:, idx_start:, :].clone() if use_protect else None
        try:
            self._apply_index_retrieval(feats, skip_head)
        except Exception:
            traceback.print_exc()

        feats = feats.repeat_interleave(2, dim=1)[:, :p_len, :]
        if use_protect and feats0_tail is not None and cache_pitchf is not None:
            up_start = idx_start * 2
            up_len = p_len - up_start
            if up_len > 0:
                feats0_up = feats0_tail.repeat_interleave(2, dim=1)[:, :up_len, :]
                prot = float(self.protect)
                pitchff = torch.where(cache_pitchf[:, up_start:] > 0.0, 1.0, prot).unsqueeze(-1).to(feats.dtype)
                feats[:, up_start:, :] = feats[:, up_start:, :] * pitchff + feats0_up * (1.0 - pitchff)

        sh_v, rl_v, rl2_v = int(skip_head), int(return_length), int(return_length2)
        flow_head = max(sh_v - 24, 0)
        flow_len = p_len - flow_head
        self._noise_cursor = (int(getattr(self, "_noise_cursor", 0)) + shift) % _FLOW_NOISE_RING
        if flow_len <= _FLOW_NOISE_PAD:
            start_nz = (
                self._noise_cursor
                if getattr(self, "coherent_flow_noise", True)
                else int(self._cpu_rng.integers(0, _FLOW_NOISE_RING))
            )
            noise_z = self._noise_ring[:, :, start_nz : start_nz + flow_len].clone()
        else:
            rnd = self._cpu_rng.standard_normal((1, self._noise_ring.shape[1], flow_len)).astype(np.float32)
            noise_z = torch.from_numpy(rnd).to(device=self.device, dtype=torch.float32)
        nat = float(getattr(self, "naturalness", 0.0) or 0.0)
        if nat > 0.005:
            noise_z.mul_(1.0 + 0.16 * nat)
        if cache_pitchf is not None:
            # 浊音的随机激励过强会增加稳定元音的帧间谱波动。只缩放本块副本，
            # 在清浊交界用 5 帧渐变，保留连续清辅音和换气的完整噪声分量。
            voiced = (cache_pitchf[:, flow_head:] > 0).float().unsqueeze(1)
            strength = F.avg_pool1d(voiced, 5, stride=1, padding=2, count_include_pad=False)
            # 对话仅在持续浊音内进一步减轻沙粒感。清辅音仍保留完整激励。
            noise_z.mul_(1.0 - (0.35 + 0.23 * speech) * strength)
        lpad_v = min(4, sh_v - flow_head)
        rpad_v = min(4, max(0, p_len - (sh_v + rl_v)))
        dec_len_v = lpad_v + rl_v + rpad_v
        if warp:
            # 跨块保持解码器 10 ms 网格连续。固定预留一帧，游标变化时复用同一张图。
            n_res_v = (dec_len_v * upp_res + upp - 1) // upp + 1
        else:
            n_res_v = max(1, int(math.ceil(dec_len_v * factor))) if abs(factor - 1.0) > 1e-5 else dec_len_v
        fp32_flag = int(bool(getattr(self, "vocoder_fp32", True)))
        feats_dec = feats.float() if fp32_flag else feats.half()
        if noise_z.dtype != feats_dec.dtype:
            noise_z = noise_z.to(dtype=feats_dec.dtype)
        p_len_tensor = self._plen_cache.get(p_len)
        if p_len_tensor is None:
            p_len_tensor = torch.tensor([p_len], device=self.device, dtype=torch.long)
            self._plen_cache[p_len] = p_len_tensor
        sid = self._sid_tensor
        with torch.no_grad():
            if self.if_f0 == 1:
                # 在图外仅推进一次，避免抓图 warmup 重复推进。相位和时基
                # 走固定形状 FP32 输入，滑杆微调命中同一张图时也能更新比值。
                inverse = self._phase_anchor.new_full((1,), upp / upp_res)
                # 仅在图外推进一次，抓图预热不能改变下一块的起点。
                offset = self._warp_offset if warp else 0
                origin = self._phase_anchor.new_full((1,), offset / upp) if warp else inverse
                phase, next_phase = _seam_phase(
                    self._phase_anchor, cache_pitchf[:, sh_v - lpad_v:], lpad_v, rl_v, shift,
                )
                if not warp and formant_shift != 0:
                    # 旧版不支持按指定长度解码，保留原有固定起相。
                    phase.zero_()
                    next_phase.zero_()

                def decode(frames, stretch, inv, start, capture):
                    key = "rvc-hifi-f0-%s-%s-%s-%s-%s-%s-%s-%s" % (
                        sh_v, rl_v, rl2_v, lpad_v, rpad_v, frames, fp32_flag, stretch,
                    )
                    return run_cuda_graph(
                        self.net_g, key,
                        lambda ph, ln, co, ct, sp, nz, initial, scale, offset: self.net_g.infer(
                            ph, ln, co, ct, sp, sh_v, rl_v, rl2_v,
                            noise_z=nz, dec_left_pad=lpad_v, dec_right_pad=rpad_v, n_res_override=frames,
                            phase=initial, inverse=(scale, offset) if stretch else None,
                        )[0],
                        feats_dec, p_len_tensor, cache_pitch, cache_pitchf, sid, noise_z, phase, inv, start,
                        allow_capture=capture,
                    )

                infered_audio = decode(n_res_v, warp, inverse, origin, not vowel_warp)
                # 仅在开流前准备固定的三种长度，复用本次特征和共享显存池。
                # 热换模型或用户限制缓存时，未命中直接计算，不在第一个高音时抓图。
                if (prewarm_vowels and vowel_enabled and self.net_g._rvc_can_warp
                        and cuda_graph_warmup_room(self.net_g, len(SustainedVowel.PITCH_RATIOS), self.device)):
                    for ratio in SustainedVowel.PITCH_RATIOS:
                        rate = round(upp * ratio)
                        frames = (dec_len_v * rate + upp - 1) // upp + 1
                        decode(frames, True, inverse.new_full((1,), upp / rate), inverse.new_zeros((1,)), True)
                self._phase_anchor = next_phase
                self._warp_offset = (offset + shift * upp_res) % upp if warp else 0
            else:
                infered_audio = run_cuda_graph(
                    self.net_g,
                    "rvc-hifi-nof0-%s-%s-%s-%s-%s-%s-%s" % (sh_v, rl_v, rl2_v, lpad_v, rpad_v, n_res_v, fp32_flag),
                    lambda ph, ln, sp, nz: self.net_g.infer(
                        ph, ln, sp, sh_v, rl_v, rl2_v,
                        noise_z=nz, dec_left_pad=lpad_v, dec_right_pad=rpad_v, n_res_override=n_res_v,
                    )[0],
                    feats_dec, p_len_tensor, sid, noise_z,
                )
        infered_audio = infered_audio.squeeze(1).float()
        if warp:
            start = offset + lpad_v * upp_res
            infered_audio = infered_audio[:, start:start + rl_v * upp_res]
        if upp_res != self.tgt_sr // 100:
            if upp_res not in self.resample_kernel:
                # 限制共振峰重采样核缓存上限（最多 8 个），防止频繁拖动滑杆持续累积显存
                while len(self.resample_kernel) >= 8:
                    try:
                        oldest_k = next(iter(self.resample_kernel))
                        self.resample_kernel.pop(oldest_k, None)
                    except StopIteration:
                        break
                self.resample_kernel[upp_res] = Resample(
                    orig_freq=upp_res,
                    new_freq=self.tgt_sr // 100,
                    resampling_method="sinc_interp_kaiser",
                    lowpass_filter_width=16,
                    rolloff=0.975,
                    beta=14.769656459379492,
                    dtype=torch.float32,
                ).to(self.device)
            need_in = return_length * upp_res
            if infered_audio.shape[-1] < need_in:
                infered_audio = F.pad(infered_audio, (0, need_in - infered_audio.shape[-1]))
            infered_audio = self.resample_kernel[upp_res](infered_audio[:, :need_in])
        out_1d = infered_audio.squeeze()
        expected_len = int(return_length) * (int(self.tgt_sr) // 100)
        if out_1d.shape[0] < expected_len:
            out_1d = F.pad(out_1d, (0, expected_len - out_1d.shape[0]))
        elif out_1d.shape[0] > expected_len:
            out_1d = out_1d[:expected_len]
        profile = self.active_speech_profile()
        if profile is not None:
            dry = input_wav[sh_v * 160:(sh_v + rl_v) * 160].float()
            if dry.numel() == rl_v * 160 and out_1d.numel() == rl_v * 400:
                out_1d = run_cuda_graph(profile, "speech-bands", profile.bands, dry, out_1d.float())
        return out_1d
