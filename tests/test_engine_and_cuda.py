# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 自动探测上游 RVC 底座目录（仅在导入 rvc_engine 时需要）
_RVC_BASE = os.environ.get("RVC_DIR") or os.path.join(
    os.path.dirname(ROOT), "RVC20260723Nvidia", "RVC20260718Nvidia"
)
_ENGINE_IMPORT_ERR = None
_AudioRingBuffer = None
VoiceEngine = None
if os.path.isdir(os.path.join(_RVC_BASE, "infer")) and os.path.isdir(os.path.join(_RVC_BASE, "configs")):
    _old_cwd = os.getcwd()
    try:
        os.chdir(_RVC_BASE)
        if _RVC_BASE not in sys.path:
            sys.path.append(_RVC_BASE)
        from rvc_engine import _AudioRingBuffer, VoiceEngine  # noqa: E402
    except Exception as _exc:
        _ENGINE_IMPORT_ERR = str(_exc)
    finally:
        os.chdir(_old_cwd)
else:
    _ENGINE_IMPORT_ERR = "RVC base directory not found"

from audio_diagnostics import AudioDiagnostics
from tools.cuda_graph import (
    clear_cuda_graph_cache,
    configure_cuda_graph,
    get_cuda_graph_stats,
    run_cuda_graph,
)


class TestEngineAndCuda(unittest.TestCase):
    def test_ring_buffer_write_and_crossfade_trim(self):
        if _AudioRingBuffer is None:
            self.skipTest(_ENGINE_IMPORT_ERR or "rvc_engine unavailable")
        rb = _AudioRingBuffer(2048)
        a = np.ones(500, dtype=np.float32) * 0.5
        dropped, avail = rb.write_and_len(a)
        self.assertEqual(dropped, 0)
        self.assertEqual(avail, 500)
        # 触发跨接缝淡化裁剪，确认无跳变毛刺
        b = np.ones(500, dtype=np.float32) * -0.5
        dropped2, trimmed = rb.write_and_trim(b, max_len=600, target_len=300, xfade_len=64)
        self.assertEqual(dropped2, 0)
        self.assertGreater(trimmed, 0)
        self.assertEqual(rb.available, 300)
        out = rb.read_exact(300)
        self.assertTrue(np.isfinite(out).all())
        # 首采样从旧读头(0.5)平滑过渡到新位置(-0.5)
        self.assertGreater(float(out[0]), 0.4)
        self.assertLess(float(out[64]), -0.4)

    def test_monitor_phase_continuous_resample(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR or "rvc_engine unavailable")
        eng = object.__new__(VoiceEngine)
        ring = _AudioRingBuffer(48000)
        eng._mon_state = (ring, 40000, 48000)
        eng._mon_paused_by_audition = False
        eng._mon_res_phase = 0.0
        eng._mon_res_prev = 0.0
        eng._mon_ext_buf = np.zeros(512, dtype=np.float32)
        # 440 Hz 正弦波分 5 块 10 ms 推入，校验块边界一阶差分平滑无 100 Hz 咔哒
        t = np.arange(2000, dtype=np.float64) / 40000.0
        sine = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        for i in range(0, 2000, 400):
            eng._push_live_monitor(sine[i : i + 400])
        out = ring.read_exact(ring.available)
        self.assertGreater(out.size, 2300)
        # 跳过第 1 采样起音，内部跨块最大相邻跳变应符合 440Hz @ 48kHz 理论斜率 (~0.058)
        max_diff = float(np.max(np.abs(np.diff(out[10:]))))
        self.assertLess(max_diff, 0.08)

    def test_start_stream_callback_scope_and_stop(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR or "rvc_engine unavailable")
        class _DummyStream:
            def __init__(self):
                self.started = False
                self.closed = False
            def start(self): self.started = True
            def abort(self): pass
            def close(self): self.closed = True
        old_argv = sys.argv[:]
        old_cwd = os.getcwd()
        try:
            sys.argv = [old_argv[0]]
            os.chdir(_RVC_BASE)
            eng = VoiceEngine()
        finally:
            sys.argv = old_argv
            os.chdir(old_cwd)
        eng.cfg.samplerate = 48000
        eng.cfg.sg_hostapi = "MME"
        eng.cfg.sg_wasapi_exclusive = False
        eng.block_frame = 4800
        eng.show_scope = True
        st = _DummyStream()
        eng._open_audio_stream = lambda sr, io_f, ex: (st, 1)
        eng._process_block = lambda chunk: chunk * 0.5
        eng.start_stream()
        try:
            self.assertTrue(eng._running)
            self.assertTrue(st.started)
            indata = np.ones((480, 1), dtype=np.float32) * 0.25
            outdata = np.zeros((480, 1), dtype=np.float32)
            eng.audio_callback(indata, outdata, 480, None, None)
            out_sc, in_sc = eng.pop_scope_chunks()
            self.assertIsNotNone(in_sc)
            self.assertEqual(in_sc.size, 480)
            self.assertIsNotNone(out_sc)
            self.assertEqual(out_sc.size, 480)
        finally:
            eng.stop_stream()
            self.assertFalse(eng._running)
            self.assertTrue(st.closed)

    def test_cuda_graph_shared_pool_and_cleanup(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        class _Owner:
            pass
        owner = _Owner()
        self.assertTrue(configure_cuda_graph("cuda:0"))
        x1 = torch.randn(1, 32, device="cuda:0")
        x2 = torch.randn(1, 48, device="cuda:0")
        y1 = run_cuda_graph(owner, "ns-1", lambda v: v * 2.0 + 1.0, x1)
        y2 = run_cuda_graph(owner, "ns-2", lambda v: v * 3.0 - 0.5, x2)
        y1b = run_cuda_graph(owner, "ns-1", lambda v: v * 2.0 + 1.0, x1)
        self.assertTrue(torch.allclose(y1, x1 * 2.0 + 1.0))
        self.assertTrue(torch.allclose(y1b, x1 * 2.0 + 1.0))
        self.assertTrue(torch.allclose(y2, x2 * 3.0 - 0.5))
        st = get_cuda_graph_stats(owner)
        self.assertEqual(st["entries"], 2)
        self.assertEqual(st["failures"], 0)
        clear_cuda_graph_cache(owner)
        self.assertEqual(get_cuda_graph_stats(owner)["entries"], 0)

    def test_audio_diagnostics_deque_and_atomic_save(self):
        diag = AudioDiagnostics(sample_rate=48000)
        diag.start_recording(max_seconds=5.0)
        x = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
        f0 = np.full(100, 220.0, dtype=np.float32)
        for _ in range(40):
            diag.feed(x, x * 0.8, f0=f0)
        snap = diag.snapshot()
        self.assertEqual(snap["blocks"], 40)
        self.assertLessEqual(len(diag.f0_values), 2000)
        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, "diag.wav")
            self.assertTrue(diag.save_recording(wav_p))
            self.assertTrue(os.path.isfile(wav_p))
            self.assertGreater(os.path.getsize(wav_p), 1000)


if __name__ == "__main__":
    unittest.main()
