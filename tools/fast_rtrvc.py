# -*- coding: utf-8 -*-
"""RVC 实时推理加速扩展（子类化上游 infer.rtrvc.RVC，不修改上游文件）。

提供三项工程能力：
1. 中文/非 ASCII 路径安全的 FAISS 索引加载（Python 读字节 + deserialize_index）。
2. GPU FP16 常驻矩阵 Top-K 索引检索（零 GPU↔CPU 同步，超大索引自动回退 CPU FAISS）。
3. RMVPE 真实逐帧置信度（max_prob）提取与弱音半频塌陷门控。
"""
import os
import traceback
from time import time as ttime

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample

from infer import rtrvc as rvc_for_realtime
from infer.hubert import extract_hubert_features
from tools.cuda_graph import run_cuda_graph

# 默认 FP16 显存上限（256 MB ≈ 17.5 万条 768 维特征，约对应 512 MB 磁盘 .index）
GPU_INDEX_MAX_BYTES = 256 * 1024 * 1024


class IndexBundle:
    """已加载的索引资源包（可在回调外预加载，锁内原子替换）。"""

    __slots__ = (
        "path",
        "backend",
        "ntotal",
        "dim",
        "cpu_index",
        "big_npy",
        "gpu_db",
        "gpu_half_n2",
        "gpu_n2_f32",
        "use_fp16_dist",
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


def load_index_bundle(index_path, device, max_gpu_bytes=GPU_INDEX_MAX_BYTES):
    """安全读取 .index（支持中文路径），在显存预算内构建 GPU FP16 检索矩阵。"""
    index_path = (index_path or "").strip()
    if not index_path or not os.path.isfile(index_path):
        return None
    with open(index_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    idx = faiss.deserialize_index(raw)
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
            # GPU 常驻成功时释放 CPU 大副本节省内存
            bundle.cpu_index = None
            bundle.big_npy = None
        except Exception:
            bundle.gpu_db = None
            bundle.gpu_half_n2 = None
            bundle.gpu_n2_f32 = None
            bundle.backend = "cpu_faiss"
    return bundle


class FastRVC(rvc_for_realtime.RVC):
    """继承上游 RVC：GPU FP16 索引检索 + 中文索引路径 + RMVPE 逐帧置信度门控。"""

    def __init__(
        self,
        key,
        formant,
        pth_path,
        index_path,
        index_rate,
        config,
        last_rvc=None,
    ):
        # 向上游传入 index_rate=0，避免上游 faiss.read_index 撞上中文路径
        super().__init__(key, formant, pth_path, index_path, 0.0, config, last_rvc)
        self.index_path = index_path
        self.index_rate = 0.0
        self._index_bundle = None
        self.index_backend = "none"
        # RMVPE 真实置信度门控状态
        self.f0_conf_gate = True
        self._conf_pitch_ref_semi = None
        self._conf_ref_stale_blocks = 0
        self.last_f0_conf = None
        self.last_f0_conf_mean = 0.0
        self.last_f0_gated_frames = 0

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
        if bundle is not None and bundle.dim != expected_dim:
            bundle = None
        if bundle is None or rate <= 0.0:
            self._index_bundle = None
            self.index_backend = "none"
            if hasattr(self, "index"):
                delattr(self, "index")
            if hasattr(self, "big_npy"):
                delattr(self, "big_npy")
            self.index_rate = 0.0
            return
        self._index_bundle = bundle
        self.index_backend = bundle.backend
        self.index_rate = rate
        if bundle.backend == "cpu_faiss":
            self.index = bundle.cpu_index
            self.big_npy = bundle.big_npy
        else:
            if hasattr(self, "index"):
                delattr(self, "index")
            if hasattr(self, "big_npy"):
                delattr(self, "big_npy")

    def change_index_rate(self, new_index_rate):
        rate = float(new_index_rate or 0.0)
        if rate > 0.0 and self._index_bundle is None and self.index_path and os.path.isfile(self.index_path):
            bundle = load_index_bundle(self.index_path, self.device)
            self.apply_index_bundle(bundle, self.index_path, rate)
            return
        self.index_rate = rate

    def _search_index_gpu(self, q_slice):
        """纯 GPU FP16 精确 Top-8 检索与反距离加权，零 GPU↔CPU 同步。"""
        b = self._index_bundle
        db = b.gpu_db
        k = min(8, db.shape[0])
        q_f16 = q_slice.to(torch.float16)
        dot = torch.matmul(q_f16, db.t())
        if b.use_fp16_dist and b.gpu_half_n2 is not None:
            # 0.5*||db||^2 - q·db 与真实 ||q-db||^2 单调等价，省去整阵 FP32 分配
            score_proxy = b.gpu_half_n2 - dot
            top_proxy, ix = torch.topk(score_proxy, k=k, dim=1, largest=False, sorted=False)
            q_n2 = (q_slice.float() ** 2).sum(dim=1, keepdim=True)
            d2 = torch.clamp(q_n2 + 2.0 * top_proxy.float(), min=1e-6)
        else:
            q_n2 = (q_slice.float() ** 2).sum(dim=1, keepdim=True)
            d2 = torch.clamp(q_n2 + b.gpu_n2_f32 - 2.0 * dot.float(), min=1e-6)
            d2, ix = torch.topk(d2, k=k, dim=1, largest=False, sorted=False)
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
            (diff < -4.0)
            | (np.abs(diff) > 8.5)
            | ((max_prob < 0.055) & (np.abs(diff) > 3.5))
        )
        gated = int(np.count_nonzero(bad))
        if gated > 0:
            if np.any(voiced & ~bad):
                out[bad] = 0.0
            else:
                out[bad] = float(2.0 ** (ref_semi / 12.0))
        return out, gated

    def get_f0_rmvpe(self, x, f0_up_key):
        if not hasattr(self, "model_rmvpe"):
            from infer.rmvpe import RMVPE

            self.model_rmvpe = RMVPE(
                "assets/rmvpe/rmvpe.pt",
                is_half=self.is_half,
                device=self.device,
            )
        rmvpe = self.model_rmvpe
        mel = rmvpe.extract_mel(x, center=True)
        hidden = rmvpe.mel2hidden(mel)
        if "privateuseone" not in str(rmvpe.device):
            hidden_np = hidden.squeeze(0).float().cpu().numpy()
        else:
            hidden_np = np.asarray(hidden[0], dtype=np.float32)
        max_prob = np.max(hidden_np, axis=1)
        f0 = rmvpe.decode(hidden_np, thred=0.03)
        voiced_raw = f0 > 0.0
        self.last_f0_conf = max_prob
        self.last_f0_conf_mean = (
            float(np.mean(max_prob[voiced_raw])) if np.any(voiced_raw) else 0.0
        )
        gated = 0
        if getattr(self, "f0_conf_gate", True):
            f0, gated = self._gate_rmvpe_f0_by_conf(f0, max_prob)
        self.last_f0_gated_frames = gated
        uv = f0 == 0
        if np.any(~uv):
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        f0 *= pow(2, f0_up_key / 12)
        return self.get_f0_post(f0)

    def _apply_index_retrieval(self, feats, skip_head):
        """执行索引检索（优先纯 GPU FP16 矩阵 Top-K，超大索引自动回退 CPU FAISS）。"""
        if self.index_rate == 0:
            return
        start = skip_head // 2
        b = self._index_bundle
        if b is not None and b.backend == "gpu_fp16" and b.gpu_db is not None:
            q_slice = feats[0][start:]
            if b.dim != q_slice.shape[-1]:
                return
            mixed = self._search_index_gpu(q_slice)
            feats[0][start:] = mixed * self.index_rate + (1.0 - self.index_rate) * q_slice
            return
        if hasattr(self, "index") and getattr(self, "big_npy", None) is not None:
            npy = feats[0][start:].cpu().numpy().astype("float32")
            if getattr(self.index, "d", npy.shape[-1]) != npy.shape[-1]:
                return
            score, ix = self.index.search(npy, k=8)
            if (ix >= 0).all():
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(
                    self.big_npy[ix] * np.expand_dims(weight, axis=2), axis=1
                )
                if self.config.is_half:
                    npy = npy.astype("float16")
                feats[0][start:] = (
                    torch.from_numpy(npy).to(self.device) * self.index_rate
                    + (1.0 - self.index_rate) * feats[0][start:]
                )

    def infer(
        self,
        input_wav,
        block_frame_16k,
        skip_head,
        return_length,
        f0method,
    ):
        self.infer_count += 1
        with torch.no_grad():
            if self.config.is_half:
                feats = input_wav.half().view(1, -1)
            else:
                feats = input_wav.float().view(1, -1)
            padding_mask = torch.BoolTensor(feats.shape).to(self.device).fill_(False)
            feats = extract_hubert_features(
                self.model,
                feats,
                self.version,
                padding_mask=padding_mask,
            )
            feats = torch.cat((feats, feats[:, -1:, :]), 1)
        try:
            self._apply_index_retrieval(feats, skip_head)
        except Exception:
            traceback.print_exc()

        p_len = input_wav.shape[0] // 160
        factor = pow(2, self.formant_shift / 12)
        return_length2 = int(np.ceil(return_length * factor))
        if self.if_f0 == 1:
            f0_extractor_frame = block_frame_16k + 800
            if f0method == "rmvpe":
                f0_extractor_frame = 5120 * ((f0_extractor_frame - 1) // 5120 + 1) - 160
            pitch, pitchf = self.get_f0(
                input_wav[-f0_extractor_frame:],
                self.f0_up_key - self.formant_shift,
                f0method,
            )
            try:
                self.last_pitchf = pitchf.detach().cpu().numpy().copy()
            except Exception:
                self.last_pitchf = None
            shift = block_frame_16k // 160
            self.cache_pitch[:-shift] = self.cache_pitch[shift:].clone()
            self.cache_pitchf[:-shift] = self.cache_pitchf[shift:].clone()
            self.cache_pitch[4 - pitch.shape[0] :] = pitch[3:-1]
            self.cache_pitchf[4 - pitch.shape[0] :] = pitchf[3:-1]
            cache_pitch = self.cache_pitch[None, -p_len:]
            cache_pitchf = self.cache_pitchf[None, -p_len:] * return_length2 / return_length

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        feats = feats[:, :p_len, :]
        p_len_tensor = torch.LongTensor([p_len]).to(self.device)
        sid = torch.LongTensor([0]).to(self.device)
        sh_v, rl_v, rl2_v = int(skip_head), int(return_length), int(return_length2)
        with torch.no_grad():
            if self.if_f0 == 1:
                infered_audio = run_cuda_graph(
                    self.net_g,
                    "rvc-realtime-f0-%s-%s-%s" % (sh_v, rl_v, rl2_v),
                    lambda ph, ln, co, ct, sp: self.net_g.infer(
                        ph, ln, co, ct, sp, sh_v, rl_v, rl2_v
                    )[0],
                    feats, p_len_tensor, cache_pitch, cache_pitchf, sid,
                )
            else:
                infered_audio = run_cuda_graph(
                    self.net_g,
                    "rvc-realtime-no-f0-%s-%s-%s" % (sh_v, rl_v, rl2_v),
                    lambda ph, ln, sp: self.net_g.infer(
                        ph, ln, sp, sh_v, rl_v, rl2_v
                    )[0],
                    feats, p_len_tensor, sid,
                )
        infered_audio = infered_audio.squeeze(1).float()
        upp_res = int(np.floor(factor * self.tgt_sr // 100))
        if upp_res != self.tgt_sr // 100:
            if upp_res not in self.resample_kernel:
                self.resample_kernel[upp_res] = Resample(
                    orig_freq=upp_res, new_freq=self.tgt_sr // 100, dtype=torch.float32
                ).to(self.device)
            infered_audio = self.resample_kernel[upp_res](
                infered_audio[:, : return_length * upp_res]
            )
        return infered_audio.squeeze()
