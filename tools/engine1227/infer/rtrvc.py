import logging
from time import time as ttime
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample

from tools.engine1227.content import extract_hubert_features, load_hubert_model
from tools.engine1227.infer.module.commons import has_pitch_embedding
from tools.engine1227.infer.pitch import HOP, SAMPLE_RATE, PitchExtractor, coarse_f0, coarse_f0_tensor
from tools.studio_runtime.cuda_graph import run_cuda_graph


logger = logging.getLogger("rvc_studio.1227")


def get_synthesizer(pth_path, device=torch.device("cpu")):
    from tools.engine1227.infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    cpt = torch.load(pth_path, map_location=torch.device("cpu"))
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    if_f0 = cpt["f0"] = has_pitch_embedding(cpt["weight"])
    version = cpt.get("version", "v1")
    if version == "v1":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=False)
        else:
            net_g = SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
    elif version == "v2":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=False)
        else:
            net_g = SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.float()
    net_g.eval().to(device)
    net_g.remove_weight_norm()
    return net_g, cpt


# config.device=torch.device("cpu")########强制cpu测试
# config.is_half=False########强制cpu测试
class RVC:
    def __init__(
        self,
        key,
        formant,
        pth_path,
        index_path,
        index_rate,
        config,
        last_rvc=None,
    ) :
        """
        初始化
        """
        try:
            # global config
            self.config = config
            # device="cpu"########强制cpu测试
            self.device = config.device
            self.f0_up_key = key
            self.formant_shift = formant
            self.is_half = config.is_half
            if index_rate != 0:
                self.index = faiss.read_index(index_path)
                self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
                logger.info("已启用索引检索")
            self.pth_path = pth_path
            self.index_path = index_path
            self.index_rate = index_rate
            self.cache_pitch = torch.zeros(
                1024, device=self.device, dtype=torch.long
            )
            self.cache_pitchf = torch.zeros(
                1024, device=self.device, dtype=torch.float32
            )
            self.infer_count = 0

            self.resample_kernel = {}

            if last_rvc is None:
                self.model = load_hubert_model(self.device, self.is_half)
            else:
                self.model = last_rvc.model

            self.net_g = None

            def set_synthesizer():
                self.net_g, cpt = get_synthesizer(self.pth_path, self.device)
                self.tgt_sr = cpt["config"][-1]
                cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
                self.if_f0 = cpt["f0"]
                self.version = cpt.get("version", "v1")
                if self.is_half:
                    self.net_g = self.net_g.half()
                else:
                    self.net_g = self.net_g.float()

            if last_rvc is None or last_rvc.pth_path != self.pth_path:
                set_synthesizer()
            else:
                self.tgt_sr = last_rvc.tgt_sr
                self.if_f0 = last_rvc.if_f0
                self.version = last_rvc.version
                self.is_half = last_rvc.is_half
                self.net_g = last_rvc.net_g

            if last_rvc is not None and last_rvc.device == self.device:
                self.pitch_extractor = last_rvc.pitch_extractor
            else:
                self.pitch_extractor = PitchExtractor(self.device)
        except Exception as exc:
            raise RuntimeError("1227 模型初始化失败：%s" % exc) from exc

    def change_key(self, new_key):
        self.f0_up_key = new_key

    def change_formant(self, new_formant):
        self.formant_shift = new_formant

    def change_index_rate(self, new_index_rate):
        if new_index_rate != 0 and self.index_rate == 0:
            self.index = faiss.read_index(self.index_path)
            self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
            logger.info("已启用索引检索")
        self.index_rate = new_index_rate

    def get_f0(self, x, f0_up_key):
        f0 = self.pitch_extractor(x, f0_up_key, streaming=True)
        # Check before transferring F0 to the GPU to avoid a callback sync.
        threshold = 640. if getattr(self, "_protect_high", False) else 670.
        self._high_note = f0.size >= 4 and bool(np.min(f0[-4:]) > threshold)
        return (
            torch.from_numpy(coarse_f0(f0)).to(self.device),
            torch.from_numpy(f0).to(self.device),
        )

    def infer(
        self,
        input_wav,
        block_frame_16k,
        skip_head,
        return_length,
        *,
        sustained_i=False,
        warm_high=False,
    ) :
        report_status = self.infer_count < 3 or self.infer_count % 100 == 0
        self.infer_count += 1
        t1 = ttime()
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
        t2 = ttime()
        try:
            if hasattr(self, "index") and self.index_rate != 0:
                npy = feats[0][skip_head // 2 :].cpu().numpy().astype("float32")
                score, ix = self.index.search(npy, k=min(8, self.index.ntotal))
                if (ix >= 0).all():
                    weight = np.square(1 / np.maximum(score, 1e-12))
                    weight /= weight.sum(axis=1, keepdims=True)
                    npy = np.sum(
                        self.big_npy[ix] * np.expand_dims(weight, axis=2), axis=1
                    )
                    if self.config.is_half:
                        npy = npy.astype("float16")
                    feats[0][skip_head // 2 :] = (
                        torch.from_numpy(npy).unsqueeze(0).to(self.device)
                        * self.index_rate
                        + (1 - self.index_rate) * feats[0][skip_head // 2 :]
                    )
                else:
                    if report_status:
                        logger.warning("RVC 1227 索引无效，请选择带有实际向量的 added_*.index。")
        except Exception:
            if report_status:
                logger.exception("RVC 1227 索引检索失败，继续使用原特征")
        t3 = ttime()
        p_len = input_wav.shape[0] // HOP
        factor = pow(2, self.formant_shift / 12)
        return_length2 = int(np.ceil(return_length * factor))
        protect_high = False
        if self.if_f0 == 1:
            # Use up to one second of history without adding look-ahead.
            shift = block_frame_16k // HOP
            pitch, pitchf = self.get_f0(
                input_wav[-(block_frame_16k + SAMPLE_RATE) :],
                self.f0_up_key - self.formant_shift,
            )
            self.cache_pitch[:-shift] = self.cache_pitch[shift:].clone()
            self.cache_pitchf[:-shift] = self.cache_pitchf[shift:].clone()
            # Re-estimate the entire output span, including the configured
            # crossfade and SOLA search, even when the block is only 20 ms.
            count = min(p_len - int(skip_head), pitch.numel())
            self.cache_pitch[-count:] = pitch[-count:]
            self.cache_pitchf[-count:] = pitchf[-count:]
            cache_pitch = self.cache_pitch[None, -p_len:]
            cache_pitchf = self.cache_pitchf[None, -p_len:] * return_length2 / return_length
            # Leave continuous F0, both rolling caches and manual formants intact.
            # Use a lower register for the embedding and stretch the decoder output.
            protect_high = self.formant_shift == 0 and (
                warm_high or (sustained_i and self._high_note)
            )
            self._protect_high = protect_high and not warm_high
            if protect_high:
                return_length2 = return_length + max(1, round(return_length * .375))
                cache_pitch = coarse_f0_tensor(cache_pitchf * (return_length / return_length2))
        t4 = ttime()
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        feats = feats[:, :p_len, :]
        p_len_tensor = torch.LongTensor([p_len]).to(self.device)
        sid = torch.LongTensor([0]).to(self.device)
        skip_head_value = int(skip_head)
        return_length_value = int(return_length)
        return_length2_value = int(return_length2)
        with torch.no_grad():
            if self.if_f0 == 1:
                infered_audio = run_cuda_graph(
                    self.net_g,
                    "rvc-realtime-f0-%s-%s-%s"
                    % (skip_head_value, return_length_value, return_length2_value),
                    lambda phone, lengths, coarse, continuous, speaker: self.net_g.infer(
                        phone,
                        lengths,
                        coarse,
                        continuous,
                        speaker,
                        skip_head_value,
                        return_length_value,
                        return_length2_value,
                    )[0],
                    feats,
                    p_len_tensor,
                    cache_pitch,
                    cache_pitchf,
                    sid,
                    allow_capture=not protect_high or warm_high,
                )
            else:
                infered_audio = run_cuda_graph(
                    self.net_g,
                    "rvc-realtime-no-f0-%s-%s-%s"
                    % (skip_head_value, return_length_value, return_length2_value),
                    lambda phone, lengths, speaker: self.net_g.infer(
                        phone,
                        lengths,
                        speaker,
                        skip_head_value,
                        return_length_value,
                        return_length2_value,
                    )[0],
                    feats,
                    p_len_tensor,
                    sid,
                )
        infered_audio = infered_audio.squeeze(1).float()
        upp_res = int(np.floor(factor * self.tgt_sr // 100))
        if protect_high:
            # Use the exact inverse stretch so pitch and sample count cannot drift.
            key = (return_length2, return_length)
            if key not in self.resample_kernel:
                self.resample_kernel[key] = Resample(
                    orig_freq=return_length2, new_freq=return_length, dtype=torch.float32,
                ).to(self.device)
            infered_audio = self.resample_kernel[key](infered_audio)
        elif upp_res != self.tgt_sr // 100:
            if upp_res not in self.resample_kernel:
                self.resample_kernel[upp_res] = Resample(
                    orig_freq=upp_res,
                    new_freq=self.tgt_sr // 100,
                    dtype=torch.float32,
                ).to(self.device)
            infered_audio = self.resample_kernel[upp_res](
                infered_audio[:, : return_length * upp_res]
            )
        t5 = ttime()
        if report_status:
            logger.debug(
                "耗时：特征=%.3f秒，索引=%.3f秒，音高=%.3f秒，模型=%.3f秒",
                t2 - t1,
                t3 - t2,
                t4 - t3,
                t5 - t4,
            )
        return infered_audio.squeeze()
