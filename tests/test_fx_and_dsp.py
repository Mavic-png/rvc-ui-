# -*- coding: utf-8 -*-
import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.fx_rack import FxRack, FX_PRESETS, FX_SPECS, default_rack_state, normalize_state
from tools.gtcrn_denoiser import GTCRNDenoiser, DEFAULT_MODEL_PATH
from tools.calibrator import apply_post_dsp, extract_timbre_profile


class TestFxAndDsp(unittest.TestCase):
    def test_reverb_comb_no_dry_leak_on_impulse(self):
        sr = 48000
        rack = FxRack(sr)
        st = default_rack_state()
        st["order"] = ["rvc_core", "reverb"]
        st["modules"]["reverb"] = {
            "enabled": True, "wet_pct": 100.0, "decay_s": 0.4, "predelay_ms": 0.0, "high_cut_hz": 8000.0,
        }
        rack.set_state(st)
        # 首采样脉冲：梳状延迟最小 1213 采样，湿声前 1200 采样必须接近 0（不能直通 wet_in）
        imp = np.zeros(2000, dtype=np.float32)
        imp[0] = 0.5
        out = rack.process_post(imp, sr=sr)
        wet_only = out - imp
        self.assertLess(float(np.max(np.abs(wet_only[:1000]))), 1e-5)
        self.assertGreater(float(np.max(np.abs(wet_only[1200:]))), 1e-3)

    def test_all_fx_modules_and_eq_mask_reset(self):
        sr = 48000
        rng = np.random.default_rng(7)
        x = (rng.standard_normal(4800) * 0.25).astype(np.float32)
        rack = FxRack(sr)
        st = default_rack_state()
        st["order"] = ["gate", "rvc_core"] + [m for m in FX_SPECS if m != "gate"]
        for m in st["modules"]:
            st["modules"][m]["enabled"] = True
        rack.set_state(st)
        y_pre = rack.process_pre(x, sr=sr)
        y_post = rack.process_post(y_pre, sr=sr)
        self.assertEqual(y_post.dtype, np.float32)
        self.assertEqual(y_post.shape, x.shape)
        self.assertTrue(np.isfinite(y_post).all())
        # EQ 频段掩码切换时必须清零滤波状态
        eq = rack._nodes["eq"]
        eq.process(x, {"low_cut_hz": 120.0, "presence_db": 0.0, "high_shelf_db": 0.0}, sr)
        self.assertEqual(eq._band_mask, 1)
        eq.process(np.zeros(16, dtype=np.float32), {"low_cut_hz": 20.0, "presence_db": 3.0, "high_shelf_db": 0.0}, sr)
        self.assertEqual(eq._band_mask, 2)
        # 主开关关闭再开启后尾音应清零
        st["master_enabled"] = False
        rack.set_state(st)
        self.assertFalse(rack.has_active_post_tail())

    def test_compressor_makeup_gain_smoothed_no_step_click(self):
        sr = 48000
        rack = FxRack(sr)
        st = default_rack_state()
        st["order"] = ["rvc_core", "compressor"]
        st["modules"]["compressor"] = {
            "enabled": True, "threshold_db": -6.0, "ratio": 2.0,
            "attack_ms": 10.0, "release_ms": 100.0, "makeup_db": 0.0,
        }
        rack.set_state(st)
        dc = np.full(1024, 0.2, dtype=np.float32)
        y1 = rack.process_post(dc, sr=sr)
        st["modules"]["compressor"]["makeup_db"] = 9.0
        rack.set_state(st)
        y2 = rack.process_post(dc, sr=sr)
        # 块边界应由 1-pole 平滑过渡而非瞬间跳变 +9dB (~2.8x)
        self.assertLess(abs(float(y2[0]) - float(y1[-1])), 0.05)
        self.assertGreater(float(y2[-1]), float(y1[-1]) * 2.0)

    def test_gtcrn_chunk_invariance(self):
        if not os.path.isfile(DEFAULT_MODEL_PATH):
            self.skipTest("gtcrn_simple.onnx missing")
        rng = np.random.default_rng(11)
        x = (rng.standard_normal(4000) * 0.2).astype(np.float32)
        g1 = GTCRNDenoiser(DEFAULT_MODEL_PATH)
        g2 = GTCRNDenoiser(DEFAULT_MODEL_PATH)
        y1 = g1.process(x)
        y2 = np.concatenate([g2.process(x[:1111]), g2.process(x[1111:2999]), g2.process(x[2999:])])
        self.assertLess(float(np.max(np.abs(y1 - y2))), 1e-6)

    def test_calibrator_cumsum_matches_convolve(self):
        sr = 48000
        rng = np.random.default_rng(99)
        a = (rng.standard_normal(4000) * 0.2).astype(np.float32)
        b = (rng.standard_normal(4000) * 0.3).astype(np.float32)
        y_new = apply_post_dsp(b.copy(), sr, wav_in_at_sr=a, rms_mix_rate=0.25, deess=0.0)
        win = int(round(sr * 0.04))
        ker = np.ones(win, dtype=np.float32) / float(win)
        r1 = np.sqrt(np.convolve(a * a, ker, mode="same")[:4000] + 1e-8)
        r2 = np.sqrt(np.convolve(b * b, ker, mode="same")[:4000] + 1e-8)
        y_ref = b * np.power(np.clip(r1 / np.maximum(r2, 1e-3), 0.0, 2.5), 0.75)
        self.assertLess(float(np.max(np.abs(y_new - y_ref))), 1e-5)
        prof = extract_timbre_profile(b, sr)
        self.assertIn("hnr", prof)
        self.assertTrue(0.0 <= prof["hnr"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
