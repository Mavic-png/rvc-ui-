"""Isolated RVC 1227 implementation. Studio owns devices, gain, mute, monitoring and settings."""
from types import SimpleNamespace
import os
import time

import numpy as np
import torch

from tools.studio_runtime.cuda_graph import clear_cuda_graph_cache
from tools.fast_rtrvc import FastRVC, load_index_bundle
from .infer.rtrvc import RVC
from .stream import Stream1227


class NativeRVC(RVC):
    """Use the original 1227 feature, pitch and synthesis path, including its CPU FAISS index."""

    native_1227 = True
    apply_index_bundle = FastRVC.apply_index_bundle

    def __init__(self, key, formant, path, index, rate, cfg, previous=None):
        half = bool(cfg.is_half) and getattr(cfg, "precision_mode", "auto") != "fp32"
        config = SimpleNamespace(device=cfg.device, is_half=half)
        if (not isinstance(previous, NativeRVC) or previous.device != config.device
                or previous.is_half != config.is_half or getattr(previous, "net_g", None) is None):
            previous = None
        super().__init__(key, formant, path, "", 0.0, config, previous)
        if self.net_g is None or not hasattr(self, "pitch_extractor"):
            raise RuntimeError("RVC 1227 未能初始化所选音色模型。")
        bundle = None
        if index and rate > 0 and os.path.isfile(index):
            bundle = load_index_bundle(index, "cpu")
        self.apply_index_bundle(bundle, index, rate)
        self.vocoder_fp32 = self.full_fp32 = not self.is_half


def close_stream_state(owner):
    stream = getattr(owner, "_native_stream", None)
    if stream is not None:
        clear_cuda_graph_cache(stream.resampler)
        clear_cuda_graph_cache(stream.resampler2)
        owner._native_stream = None
    owner._native_sync = False


def install_stream(owner, stream):
    owner._native_stream = stream
    owner._native_sync = False
    owner._out_cushion = owner._asio_reserve = 0
    owner.lookahead_frame = 0
    owner._singing_tone = None
    owner._output_preview = None
    owner._raw_path = None
    owner._model_warmup = None
    owner._astra_level = None
    owner._sola_has_energy = False
    owner._sola_prev_offset = 0
    owner._silence_window_zeroed = False
    owner._input_wav_dirty = False
    owner.ai_denoiser = None
    owner._clarity = None
    for name in ("zc", "block_frame", "block_frame_16k", "crossfade_frame", "sola_buffer_frame",
                 "sola_search_frame", "extra_frame", "skip_head", "return_length", "input_wav",
                 "input_wav_denoise", "input_wav_res", "output_buffer", "sola_buffer", "nr_buffer",
                 "resampler", "resampler2"):
        setattr(owner, name, getattr(stream, name))
    owner._zero_block = np.zeros(stream.block_frame, dtype=np.float32)
    owner.scope_in = np.zeros_like(owner._zero_block)
    owner.scope_out = np.zeros_like(owner._zero_block)


@torch.no_grad()
def prepare(rvc, cfg):
    obj = Stream1227(rvc, cfg)
    obj.prewarm_inference()
    return obj


@torch.no_grad()
def reset(stream):
    for name in ("input_wav", "input_wav_denoise", "input_wav_res", "output_buffer",
                 "sola_buffer", "nr_buffer"):
        getattr(stream, name).zero_()
    stream.rms_buffer.fill(0)
    stream.reset_voice_state()
    stream.rvc.cache_pitch.zero_()
    stream.rvc.cache_pitchf.zero_()
    stream.offset = 0


@torch.no_grad()
def process(owner, samples):
    stream = owner._native_stream
    cfg = owner.cfg
    started = time.perf_counter()
    if owner.input_gain != 1.0:
        samples = samples * owner.input_gain
    if stream.function != owner.function:
        reset(stream)
        stream.function = owner.function
    stream.gui_config.rms_mix_rate = cfg.rms_mix_rate
    stream.gui_config.threhold = cfg.threhold
    result = np.empty((stream.block_frame, 1), np.float32)
    stream.process_block(samples.reshape(-1, 1), result, cfg.I_noise_reduce, cfg.O_noise_reduce)
    owner._sola_prev_offset = stream.offset
    if owner.output_gain != 1.0:
        result *= owner.output_gain
    if not np.isfinite(result).all():
        raise RuntimeError("RVC 1227 出现无效音频采样，请尝试单精度推理。")
    owner._record_block_time(started, (time.perf_counter() - started) * 1000.0)
    return result[:, 0]


def switch_model(owner, path, index, key, formant, rate):
    """Prepare off the callback thread. Publish the new model and its buffers together."""
    old = owner.rvc
    owner._activate_cuda_device(owner.rvc_config.device)
    model = NativeRVC(key, formant, path, index, rate, owner.rvc_config, old)
    try:
        stream = prepare(model, owner.cfg)
    except Exception:
        owner._release_old_rvc(model, old)
        raise
    with owner._cb_lock:
        if not owner._running or owner.rvc is not old:
            failed = True
        else:
            failed = False
            old_stream = owner._native_stream
            # ASIO can have a driver reserve and a partially filled ring. A model switch
            # must never change that queue or its timing.
            sync = owner._native_sync
            cushion, reserve = owner._out_cushion, owner._asio_reserve
            owner.rvc = model
            install_stream(owner, stream)
            owner._native_sync = sync
            owner._out_cushion, owner._asio_reserve = cushion, reserve
            owner.cfg.pth_path = path
            owner.cfg.index_path = index
            owner.cfg.pitch = key
            owner.cfg.formant = formant
            owner.cfg.index_rate = rate
    if failed:
        clear_cuda_graph_cache(stream.resampler)
        clear_cuda_graph_cache(stream.resampler2)
        owner._release_old_rvc(model, old)
        return False
    clear_cuda_graph_cache(old_stream.resampler)
    clear_cuda_graph_cache(old_stream.resampler2)
    owner._release_old_rvc(old, model)
    owner._log("RVC 1227 已切换模型 %s", os.path.basename(path))
    return True
