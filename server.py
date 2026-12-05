import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import argparse
import asyncio
import glob
import json
import os
import sys

import numpy as np
import websockets

import time

_warm_state = {"last": 0.0}

def _warmup_infer(engine):
    """用零音频走一遍真实推理链，保持 GPU/CUDA 热状态，消除开口冷启动咔哒。
    节流：至少间隔 1 秒，避免心跳太密空烧。"""
    now = time.time()
    if now - _warm_state["last"] < 1.0:
        return
    _warm_state["last"] = now
    try:
        # 与 build_engine 里的配置对齐
        sr = 48000
        chunk_sec = engine.cfg.block_time          # 服务器实际的块长（0.25）
        silent = np.zeros(int(sr * chunk_sec), dtype=np.float32)
        # 直接调真实推理入口，f0/转换/后处理整条链都会执行
        engine.infer_chunk(silent)
    except Exception as e:
        print("warmup skipped:", e)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rvc_engine import VoiceEngine  # noqa: E402


# ---------- 配置：环境变量 + 命令行 ----------
DEFAULT_MODEL_DIR = os.environ.get("RVC_MODEL_DIR", r"assets\weights")
DEFAULT_INDEX_DIR = os.environ.get("RVC_INDEX_DIR", "")  # 空表示与 MODEL_DIR 相同
DEFAULT_HOST = os.environ.get("RVC_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("RVC_PORT", "8765"))
MAX_CHUNK_BYTES = int(os.environ.get("RVC_MAX_CHUNK_BYTES", str(48000 * 4 * 10)))  # 约10秒@48k


def parse_args():
    parser = argparse.ArgumentParser(description="RVC WebSocket server")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser.parse_args()


# ---------- 模型扫描 ----------
def scan_models(model_dir, index_dir):
    models = []
    pth_files = sorted(glob.glob(os.path.join(model_dir, "**", "*.pth"), recursive=True))
    idx_files = sorted(glob.glob(os.path.join(index_dir, "**", "*.index"), recursive=True))
    for p in pth_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        name = os.path.relpath(p, model_dir).replace("\\", "/")
        idxs = []
        for i in idx_files:
            base = os.path.splitext(os.path.basename(i))[0]
            if base == stem or base.startswith(stem + "_"):
                idxs.append(os.path.relpath(i, index_dir).replace("\\", "/"))
        models.append({"name": name, "indexes": sorted(idxs)})
    return models


class ModelRegistry:
    """整体替换，读侧无需加锁即可拿到一致快照。"""

    def __init__(self, model_dir, index_dir):
        self.model_dir = model_dir
        self.index_dir = index_dir
        self.models = []
        self.model_map = {}
        self.index_map = {}
        self.rescan()

    def rescan(self):
        models = scan_models(self.model_dir, self.index_dir)
        model_map = {m["name"]: m for m in models}
        index_map = {i: os.path.join(self.index_dir, i) for m in models for i in m["indexes"]}
        # 先构造完整新对象，再整体赋值（引用替换是原子的）
        self.models, self.model_map, self.index_map = models, model_map, index_map
        return models

def resolve_params(p, registry):
    p = dict(p or {})
    pth_name = p.pop("pth_name", None)
    idx_name = p.pop("index_name", None)
    if pth_name:
        m = registry.model_map.get(pth_name)
        if m is None:
            raise ValueError("unknown pth_name: %r" % pth_name)
        p["pth_path"] = os.path.join(registry.model_dir, pth_name)
        if idx_name:
            if idx_name in registry.index_map:
                p["index_path"] = registry.index_map[idx_name]
            else:
                base = os.path.basename(idx_name)
                hit = [k for k in registry.index_map if os.path.basename(k) == base]
                if hit:
                    p["index_path"] = registry.index_map[hit[0]]
                elif m["indexes"]:
                    p["index_path"] = registry.index_map[m["indexes"][0]]
        elif m["indexes"]:
            p["index_path"] = registry.index_map[m["indexes"][0]]
    elif idx_name:
        if idx_name in registry.index_map:
            p["index_path"] = registry.index_map[idx_name]
        else:
            base = os.path.basename(idx_name)
            hit = [k for k in registry.index_map if os.path.basename(k) == base]
            if hit:
                p["index_path"] = registry.index_map[hit[0]]
    return p

# ---------- 引擎初始化 ----------
def build_engine(registry):
    engine = VoiceEngine()
    first = registry.models[0]
    engine.cfg.pth_path = os.path.join(registry.model_dir, first["name"])
    if first["indexes"]:
        engine.cfg.index_path = registry.index_map[first["indexes"][0]]
    engine.cfg.pitch = 0
    engine.cfg.formant = 0.0
    engine.cfg.samplerate = 48000
    engine.cfg.block_time = 0.25
    engine.cfg.crossfade_time = 0.05
    engine.cfg.extra_time = 1.0
    engine.cfg.lookahead_time = 0.04
    engine.cfg.protect = 0.33
    engine.cfg.I_noise_reduce = False
    engine.cfg.O_noise_reduce = False
    engine.cfg.rms_mix_rate = 0.0
    engine.cfg.index_rate = 0.0
    engine.cfg.f0method = "rmvpe"
    engine.cfg.sr_type = "sr_device"
    engine.apply_infer_device("auto")
    engine.init_engine()

    return engine


# ---------- 连接处理 ----------
async def handle(ws, *, engine, registry, infer_lock):
    try:
        await ws.send(json.dumps({"type": "models", "payload": registry.models}, ensure_ascii=False))
    except Exception:
        return

    audio_q = asyncio.Queue(maxsize=512)
    last_params_key = None          # ← 去重：放在循环外，只定义一次

    async def receiver():
        nonlocal last_params_key
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    if len(msg) % 4 != 0 or len(msg) > MAX_CHUNK_BYTES:
                        await ws.send(json.dumps({"type": "error", "payload": "bad chunk size"}))
                        continue
                    pcm = np.frombuffer(msg, dtype=np.float32)
                    if pcm.size <= 2:
                        async with infer_lock:
                            await asyncio.get_running_loop().run_in_executor(
                                None, _warmup_infer, engine)
                        continue
                    if pcm.size == 0:
                        continue
                    if audio_q.full():
                        print("客户端丢块")
                        try:
                            audio_q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    await audio_q.put(pcm)
                elif isinstance(msg, str):
                    data = json.loads(msg)
                    t = data.get("type")
                    if t == "params":
                        payload = data.get("payload") or {}
                        key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                        if key == last_params_key:
                            await ws.send(json.dumps({"type": "params_ok"}))
                            continue          # ← 重复参数：直接跳过，不打印不重载
                        last_params_key = key
                        try:
                            resolved = resolve_params(payload, registry)
                            engine.apply_remote_params(resolved)
                            await ws.send(json.dumps({"type": "params_ok"}))
                        except Exception as exc:
                            await ws.send(json.dumps({"type": "error", "payload": str(exc)}, ensure_ascii=False))
        except websockets.exceptions.ConnectionClosedError:
            print("客户端异常断开")
        except websockets.exceptions.ConnectionClosedOK:
            print("客户端正常关闭")

    async def processor():
        while True:
            try:
                pcm = await audio_q.get()
            except asyncio.CancelledError:
                break
            try:
                async with infer_lock:
                    out = await asyncio.get_running_loop().run_in_executor(
                        None, engine.infer_chunk, pcm)
                if out is not None and len(out):
                    await ws.send(np.asarray(out, dtype=np.float32).tobytes())
            except Exception as exc:
                try:
                    await ws.send(json.dumps({"type": "error", "payload": str(exc)}, ensure_ascii=False))
                except Exception:
                    pass

    recv_task = asyncio.create_task(receiver())
    proc_task = asyncio.create_task(processor())
    try:
        await asyncio.gather(recv_task, proc_task)
    except Exception:
        pass
    finally:
        for t in (recv_task, proc_task):
            if not t.done():
                t.cancel()


# ---------- 主入口 ----------
async def main():
    args = parse_args()
    model_dir = os.path.abspath(args.model_dir)
    index_dir = os.path.abspath(args.index_dir) if args.index_dir else model_dir

    if not os.path.isdir(model_dir):
        print("错误：模型目录不存在：%s" % model_dir)
        return 2

    registry = ModelRegistry(model_dir, index_dir)
    print("扫描到 %d 个模型（model_dir=%s, index_dir=%s）"
          % (len(registry.models), model_dir, index_dir))
    for m in registry.models[:10]:
        print("  ", m["name"], "indexes:", len(m["indexes"]))
    if not registry.models:
        print("错误：未扫描到任何 .pth 模型，请检查 --model-dir / RVC_MODEL_DIR")
        return 1

    engine = build_engine(registry)
    infer_lock = asyncio.Lock()

    async def handler(ws):
        await handle(ws, engine=engine, registry=registry, infer_lock=infer_lock)

    async with websockets.serve(handler, args.host, args.port, max_size=None):
        print("\nRVC server on ws://%s:%d" % (args.host, args.port))
        await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()) or 0)
    except KeyboardInterrupt:
        pass