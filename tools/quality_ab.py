"""在整合包根目录执行 runtime/python tools/quality_ab.py cases.json out [--gold baseline]。

cases.json 为对象数组，每项含 wav（默认取左声道）、model（含 .pth）、
可选 start 和 seconds（秒）、pitch、formant、block_ms、look_ms、index、rate。
首次生成整段金标，后续用 --gold 指向首次输出。仅回放文件，不打开音频流。
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torchaudio


SR = 48000
HOP = SR // 100
SEED = 20261217


def read_clip(case):
    with sf.SoundFile(case["wav"]) as f:
        f.seek(round(case.get("start", 0) * f.samplerate))
        data = f.read(round(case.get("seconds", 10) * f.samplerate),
                      dtype="float32", always_2d=True)[:, 0]
        if f.samplerate != SR:
            data = resample_poly(data, SR, f.samplerate)
    if len(data) < SR or not np.isfinite(data).all():
        raise ValueError("输入至少需要一秒有效音频")
    return np.ascontiguousarray(data[:len(data) // HOP * HOP])


def reference_clock(samples, model_sr, formant):
    # FastBatchConverter 以 ceil(p_len*factor) 个整帧解码，再按 floor(upp*factor)
    # 重采样。固定按此公式映射帧中心，不用待评声音估计延迟或做 DTW。
    frames = samples // HOP + 48  # 两端各 240 ms
    factor = 2 ** (formant / 12)
    upp = model_sr // 100
    return math.ceil(frames * factor) * upp / (frames * int(factor * model_sr // 100))


def measure(ref, wav, rmvpe, edges, clock=1.0):
    # 对齐固定算法延迟后直接比较，不逐块重对齐，避免掩盖时基漂移。
    x = np.stack([ref, wav])
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=2048, win_length=1920, hop_length=HOP,
        f_min=60, f_max=12000, n_mels=80, normalized=True,
    )(torch.from_numpy(x)).numpy()
    db = 10 * np.log10(mel + 1e-9)
    frame = np.arange(mel.shape[-1])
    ref_frame = np.rint((frame + 24) * clock - 24).astype(int)
    valid = (ref_frame >= 0) & (ref_frame < len(frame))
    ref_frame = ref_frame.clip(0, len(frame) - 1)
    energy = mel[0].sum(axis=0)[ref_frame]
    active = valid & (energy > energy.max() * 1e-4)
    diff = np.abs(db[0][:, ref_frame] - db[1])
    f0 = [np.asarray(rmvpe.infer_from_audio(resample_poly(y, 1, 3), thred=0.03))
          for y in x]
    n = min(len(active), len(f0[0]), len(f0[1]))
    a, b = f0[0][ref_frame[:n].clip(0, n-1)], f0[1][:n]
    voiced = active[:n] & (a > 0) & (b > 0)
    cents = np.abs(1200 * np.log2(a[voiced] / b[voiced]))
    if not cents.size:
        raise ValueError("没有可比较的浊音帧")
    jumps, clicks = [], []
    for i in edges:
        j = round((i + 24 * HOP) * clock - 24 * HOP)
        if min(i, j) < HOP or max(i, j) + HOP > len(wav) or not active[i // HOP]:
            continue
        # 前后各 10ms RMS 变化相对金标的偏差，及边界单采样跳幅。
        pair = np.stack([ref[j-HOP:j+HOP], wav[i-HOP:i+HOP]]).reshape(2, 2, HOP)
        energy = 10 * np.log10(np.mean(pair ** 2, axis=-1) + 1e-9)
        jumps.append(abs(np.diff(energy[0])[0] - np.diff(energy[1])[0]))
        clicks.append(abs(wav[i] - wav[i-1]))
    if not jumps:
        raise ValueError("没有活跃接缝，请增加有效语音长度")
    return dict(mel_db=diff[:, active].mean(), high_mel_db=diff[-20:, active].mean(),
                cents_median=np.median(cents), cents_p90=np.percentile(cents, 90),
                uv_error_pct=100 * np.mean(((a > 0) != (b > 0))[active[:n]]),
                jump_error_db=np.mean(jumps), click_p95=np.percentile(clicks, 95),
                active_edges=len(jumps), voiced_frames=len(cents), peak=np.max(np.abs(wav)))


def replay(engine, clip):
    # 观测已选 SOLA 重叠区，仅在基准程序中保存副本，计时结束后再做统计。
    original = engine._compute_sola_offset
    overlap = []

    def observe(y):
        k = original(y)
        overlap.append(torch.stack((engine.sola_buffer, y[k:k+engine.sola_buffer_frame])))
        return k

    engine._compute_sola_offset = observe
    step = engine.block_frame
    delay = engine.lookahead_frame + engine.sola_buffer_frame + engine.sola_search_frame // 2
    data = np.pad(clip, (0, delay + (-(len(clip) + delay)) % step))
    out, durations, offsets = [], [], []
    try:
        if str(engine.rvc.device).startswith("cuda"):
            torch.cuda.synchronize(engine.rvc.device)
        for block in data.reshape(-1, step):
            t = time.perf_counter()
            y = engine._process_block(block)
            durations.append(1000 * (time.perf_counter() - t))
            if y.shape != (step,) or not np.isfinite(y).all():
                raise ValueError("分块输出无效")
            out.append(y)
            offsets.append(engine._sola_prev_offset)
    finally:
        engine._compute_sola_offset = original
    # _process_block 末尾包含 GPU -> CPU 回传，计时覆盖完整 worker 处理。
    ms = durations[3:]
    if not ms or not overlap:
        raise ValueError("音频过短，至少需四块")
    a, b = torch.stack(overlap).cpu().numpy().transpose(1, 0, 2)
    power = (a*a + b*b).mean(axis=1)
    sim = 2 * (a*b).mean(axis=1) / (power + 1e-10)
    loud = power > 2 * 0.003**2
    if not loud.any():
        raise ValueError("没有达到分析阈值的接缝")
    stats = dict(blocks=len(out), mean_ms=np.mean(ms), p95_ms=np.percentile(ms, 95),
                 max_ms=max(ms), offset_step_ms=np.mean(np.abs(np.diff(offsets))) * 1000 / SR,
                 overlap_sim=sim[loud].mean())
    return np.concatenate(out)[delay:delay+len(clip)], range(step-delay, len(clip), step), stats


def run(engine, case, dest, gold):
    from tools.calibrator import FastBatchConverter, _apply_input_hpf_np
    from tools.studio_runtime.cuda_graph import get_cuda_graph_stats
    from tools import fast_rtrvc

    clip = read_clip(case)
    cfg = engine.cfg
    cfg.pth_path = str(Path("assets/weights") / case["model"])
    cfg.index_path = case.get("index", "")
    cfg.index_rate = case.get("rate", 0)
    cfg.pitch, cfg.formant = case.get("pitch", 0), case.get("formant", 0)
    cfg.sr_type = "sr_device"
    cfg.block_time = case.get("block_ms", 160) / 1000
    cfg.lookahead_time = case.get("look_ms", 30) / 1000
    if not 0.05 <= cfg.block_time <= 1 or not 0 <= cfg.lookahead_time <= 0.1:
        raise ValueError("block_ms 应为 50–1000，look_ms 应为 0–100")
    if not -6 <= cfg.formant <= 6 or not 0 <= cfg.index_rate <= 1:
        raise ValueError("formant 应为 -6 到 +6，rate 应为 0 到 1")
    cfg.rms_mix_rate = 1.0
    engine.auto_gain = False
    engine._hp_state = None
    engine.start_vc()
    rvc = engine.rvc
    if rvc.if_f0 != 1 or not rvc.full_fp32:
        raise RuntimeError("该基准需要全 FP32、带 F0 的模型")
    if cfg.index_rate and rvc.index_backend == "none":
        raise RuntimeError("索引未加载")
    rvc._cpu_rng = np.random.default_rng(SEED)
    rvc._noise_ring.copy_(rvc._build_noise_ring(rvc._noise_ring.shape[1]))
    rvc._noise_cursor = 0
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(case=case, clip_hash=hashlib.sha256(clip).hexdigest(),
                model_hash=hashlib.sha256(Path(cfg.pth_path).read_bytes()).hexdigest(),
                index_hash=hashlib.sha256(Path(cfg.index_path).read_bytes()).hexdigest()
                if cfg.index_rate else None)
    if gold:
        if meta != json.loads((gold / "case.json").read_text(encoding="utf8")):
            raise ValueError("输入、模型或参数与金标不符")
        ref, sr = sf.read(gold / "gold.wav", dtype="float32")
        if sr != SR or ref.shape != clip.shape:
            raise ValueError("金标长度或采样率不一致")
    else:
        conv = FastBatchConverter(rvc, resample_poly(_apply_input_hpf_np(clip, SR), 1, 3),
                                  pad_sec=0.24, use_index=bool(cfg.index_rate))
        if cfg.index_rate and conv.feats_idx_up is None:
            raise RuntimeError("金标索引未加载")
        ref = conv.synthesize(cfg.pitch, cfg.formant, cfg.index_rate)
        ref = resample_poly(ref, SR, rvc.tgt_sr)[:len(clip)]
        del conv
    (dest / "case.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    wav, edges, stats = replay(engine, clip)
    for name, y in (("gold", ref), ("realtime", wav)):
        sf.write(dest / (name + ".wav"), y, SR, subtype="FLOAT")
    stats.update(measure(ref, wav, rvc.model_rmvpe, edges))
    clock = reference_clock(len(ref), rvc.tgt_sr, cfg.formant)
    if clock != 1.0:
        timing = measure(ref, wav, rvc.model_rmvpe, edges, clock)
        stats.update({"timed_" + k: v for k, v in timing.items()})
    stats["reference_clock"] = clock
    result = {k: round(float(v), 6) for k, v in stats.items()}
    result.update(graph=get_cuda_graph_stats(rvc.net_g), backend=rvc.index_backend,
                  model_sr=int(rvc.tgt_sr), seed=SEED, block_ms=engine.block_frame * 1000 / SR,
                  engine=hashlib.sha256(Path("rvc_engine.py").read_bytes()).hexdigest(),
                  gpu=(torch.cuda.get_device_name(rvc.device)
                       if str(rvc.device).startswith("cuda") else str(rvc.device)),
                  torch=torch.__version__,
                  source=hashlib.sha256(Path(fast_rtrvc.__file__).read_bytes()).hexdigest())
    print(dest.name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]  # 上游 Config 也解析命令行
    sys.path.insert(0, os.getcwd())
    from rvc_engine import VoiceEngine
    from tools.studio_runtime.cuda_graph import configure_cuda_graph
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    engine = VoiceEngine()
    configure_cuda_graph(engine.rvc_config.device)
    engine.get_device_samplerate = lambda: SR
    engine._pick_channels_for_sr = lambda *a, **kw: 1
    engine.start_stream = lambda: None
    results = []
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        for i, case in enumerate(json.loads(args.cases.read_text(encoding="utf-8-sig"))):
            key = "%02d" % (i + 1)
            results.append(run(engine, case, args.out / key, args.gold / key if args.gold else None))
            (args.out / "metrics.json").write_text(
                json.dumps(results, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
