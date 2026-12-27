# -*- coding: utf-8 -*-
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.fx_rack import FxRack, FX_PRESETS, FX_SPECS, default_rack_state, normalize_state
from tools.gtcrn_denoiser import GTCRNDenoiser, DEFAULT_MODEL_PATH
from tools.calibrator import CalibrationStore, apply_post_dsp, extract_timbre_profile


class TestCalibrationStore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.wav = np.random.default_rng(77).normal(0, .03, 96000).astype(np.float32)

    def store(self, model="甲/test.pth", install="安装一"):
        return CalibrationStore(self.root / install, self.root / model, self.cache)

    def test_no_default_writes_and_dry_isolation(self):
        store = self.store()
        self.assertIsNone(store.load_dry())
        self.assertEqual(store.load_reference(), "")
        self.assertFalse(self.cache.exists())
        store.save_dry(self.wav, 16000)
        restored, sr = self.store("乙/test.pth").load_dry()
        np.testing.assert_array_equal(restored, self.wav)
        self.assertEqual(sr, 16000)
        self.assertIsNone(self.store(install="安装二").load_dry())
        self.assertFalse((self.root / "安装一").exists())

    def test_dry_replace_clear_and_no_backup_restore(self):
        store = self.store()
        store.save_dry(self.wav, 16000)
        store.save_dry(-self.wav, 48000)
        np.testing.assert_array_equal(store.load_dry()[0], -self.wav)
        with patch("tools.calibrator.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                store.save_dry(self.wav, 48000)
        self.assertEqual(list(store.directory.iterdir()), [store.dry_path])
        data = store.dry_path.read_bytes()
        store.clear_dry()
        for suffix in (".bak", ".tmp"):
            store.dry_path.with_name(store.dry_path.name + suffix).write_bytes(data)
        self.assertIsNone(self.store().load_dry())
        store.clear_dry()
        self.assertFalse(list(store.directory.iterdir()))

    def test_dry_limits_and_invalid_content(self):
        store = self.store()
        store.save_dry(np.tile(self.wav, 2), 16000)
        self.assertLessEqual(store.load_dry()[0].size, 7 * 16000)
        with self.assertRaises(ValueError):
            store.save_dry(np.array([np.nan], np.float32), 16000)
        store.dry_path.write_bytes(b"invalid")
        with self.assertRaises((RuntimeError, ValueError, OSError)):
            store.load_dry()
        store.clear_dry()
        self.assertIsNone(store.load_dry())

    def test_reference_per_model_path_only_and_user_file_preserved(self):
        source = self.root / "参考音频.wav"
        source.write_bytes(self.wav.tobytes())
        a = self.store()
        b = self.store("乙/test.pth")
        a.save_reference(source)
        self.assertEqual(self.store().load_reference(), str(source))
        self.assertEqual(b.load_reference(), "")
        self.assertEqual(self.store(install="安装二").load_reference(), "")
        self.assertEqual(list(a.directory.iterdir()), [a.reference_path])
        self.assertEqual(a.reference_path.read_bytes(), str(source).encode("utf8"))
        b.save_reference(source)
        a.save_reference("")
        self.assertEqual(self.store().load_reference(), "")
        self.assertEqual(source.read_bytes(), self.wav.tobytes())
        self.assertEqual(b.load_reference(), str(source))


class TestFxAndDsp(unittest.TestCase):
    def test_output_preview_keeps_live_filter_state_and_meters(self):
        rack, ref = FxRack(48000), FxRack(48000)
        state = default_rack_state()
        state["order"] = ["rvc_core", "deesser", "eq", "limiter"]
        for mid in state["order"][1:]:
            state["modules"][mid]["enabled"] = True
        state["modules"]["eq"]["presence_db"] = 3.
        rng = np.random.default_rng(1920)
        x = rng.normal(0, .08, 1920).astype(np.float32)
        tail = rng.normal(0, .6, 1024).astype(np.float32)
        for fx in (rack, ref):
            fx.set_state(state)
            fx.process_post(x)
        before = rack.get_meters()
        expected = ref.process_post(tail)
        for _ in range(2):
            np.testing.assert_array_equal(rack.preview_post(tail), expected)
            self.assertEqual(rack.get_meters(), before)
        np.testing.assert_array_equal(rack.process_post(tail), expected)
        np.testing.assert_array_equal(rack.process_post(x), ref.process_post(x))
        rack.update_module("reverb", auto_mount=True, enabled=True)
        self.assertIsNone(rack.preview_post(tail))

    def test_singing_tone_streaming_matches_continuous_and_resets(self):
        from tools.fx_rack import SingingTone
        for sr in (16000, 40000, 44100, 48000):
            x = np.random.default_rng(320).normal(0, .08, sr).astype(np.float32)
            tone = SingingTone(sr)
            ref = tone.process(x)
            tone.reset()
            y = np.concatenate([tone.process(part) for part in np.array_split(x, 17)])
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_allclose(y, ref, atol=1e-6)
            tone.reset()
            np.testing.assert_array_equal(tone.process(np.zeros_like(x)), np.zeros_like(x))

    def test_singing_tone_no_reverb_or_poisoned_state(self):
        from tools.fx_rack import SingingTone
        tone = SingingTone(48000)
        x = np.zeros(24000, dtype=np.float32)
        x[0] = 2.
        y = tone.process(x)
        self.assertGreater(float(abs(y[0])), .5)
        self.assertLessEqual(float(abs(y).max()), .95)
        self.assertLess(float(abs(y[4800:]).max()), 1e-6)
        x[0] = np.nan
        np.testing.assert_array_equal(tone.process(x), np.zeros_like(x))
        x[0] = 2.
        np.testing.assert_allclose(tone.process(x), y, atol=1e-7)

    def test_limiter_silences_invalid_block_and_recovers(self):
        from tools.fx_rack import _SoftLimiterNode
        limiter = _SoftLimiterNode(48000)
        clean = np.array([0.0, 0.2, -0.2], dtype=np.float32)
        for invalid in (np.nan, np.inf, -np.inf):
            x = clean.copy()
            x[0] = invalid
            np.testing.assert_array_equal(limiter.process(x, {}, 48000), np.zeros_like(x))
            np.testing.assert_array_equal(limiter.process(clean, {}, 48000), clean)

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
