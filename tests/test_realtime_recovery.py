"""Regression tests for real audio overlap, gate continuity and native pitch protection."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.engine1227.infer.pitch import coarse_f0, coarse_f0_tensor
from tools.engine1227.infer.rtrvc import RVC
from tools.engine1227.stream import Stream1227


class TestNativeRecovery(unittest.TestCase):
    def setUp(self):
        obj = self.obj = Stream1227.__new__(Stream1227)
        obj.rvc = SimpleNamespace()
        obj.zc = 480
        obj.block_frame = 2880
        obj.gui_config = SimpleNamespace(threhold=-55)
        obj._gate_ramp = np.linspace(0., 1., 240, dtype=np.float32)
        obj.reset_voice_state()

    def test_floor_stays_closed_then_short_dip_survives(self):
        x = np.ones(9 * 480, np.float32)
        self.obj._gate(x, [-61, -40, -61, -61, -61, -61, -61, -61, -61])
        np.testing.assert_array_equal(x[:480], 0.)
        np.testing.assert_array_equal(x[720:], 1.)
        self.assertEqual(self.obj._gate_age, 4)

    def test_suffix_is_recomputed_with_same_history(self):
        x = np.ones(9 * 480, np.float32)
        self.obj._gate(x, [-40] * 6 + [-67, -65, -60])
        y = np.ones_like(x)
        self.obj._gate(y, [-67, -65, -60] + [-100] * 6)
        np.testing.assert_array_equal(x[-1440:], y[:1440])
        np.testing.assert_array_equal(y[1920:], 0.)
        self.assertLess(np.max(np.abs(np.diff(y))), .005)

    def test_steady_noise_is_not_kept_open(self):
        self.obj._gate_age = 0
        self.obj._gate_gain = 1.
        for _ in range(4):
            x = np.ones(9 * 480, np.float32)
            self.obj._gate(x, [-58.] * 9)
        np.testing.assert_array_equal(x, 0.)
        self.obj.rvc._protect_high = True
        self.obj.reset_voice_state()
        self.assertFalse(self.obj.rvc._protect_high)
        self.assertEqual(self.obj._gate_gain, 0.)

    def test_high_note_hysteresis_and_unchanged_hz(self):
        r = RVC.__new__(RVC)
        r.device = 'cpu'
        for active, hz, after in [(False, 660, False), (False, 780, True),
                                  (True, 650, True), (True, 620, False)]:
            r._protect_high = active
            r.pitch_extractor = lambda *a, **kw: np.full(10, hz, np.float32)
            _, continuous = r.get_f0(None, 0)
            self.assertEqual(r._high_note, after)
            np.testing.assert_array_equal(continuous.numpy(), hz)

    def test_embedding_does_not_modify_hz(self):
        x = np.array([0, 48, 200, 440, 580, 770, 816, 938, 1120], np.float32)
        hz = torch.tensor(x)
        np.testing.assert_array_equal(coarse_f0_tensor(hz).numpy(), coarse_f0(x))
        np.testing.assert_array_equal(hz.numpy(), x)

    def test_high_path_preserves_length_formants_and_cache(self):
        r = RVC.__new__(RVC)
        r.device = 'cpu'
        r.is_half = False
        r.config = SimpleNamespace(is_half=False)
        r.infer_count = 0
        r.if_f0 = 1
        r.index_rate = 0
        r.model, r.version = None, 'v1'
        r.f0_up_key = 14
        r.cache_pitch = torch.zeros(1024, dtype=torch.long)
        r.cache_pitchf = torch.zeros(1024)
        r.pitch_extractor = lambda *a, **kw: np.full(160, 805, np.float32)
        r.resample_kernel = {}
        seen = []
        def decode(phone, lengths, bins, f0, sid, head, length, steps):
            seen.append((float(f0.max()), int(bins.max()), steps))
            return (torch.zeros(1, 1, steps * (r.tgt_sr // 100)),)
        r.net_g = SimpleNamespace(infer=decode)
        with patch('tools.engine1227.infer.rtrvc.extract_hubert_features',
                   return_value=torch.zeros(1, 60, 256)):
            for rate in (32000, 40000, 48000):
                r.tgt_sr = rate
                r.formant_shift = 0
                for length in (8, 11, 19, 30):
                    x = torch.zeros(120 * 160)
                    y = r.infer(x, (length-5)*160, 120-length, length, sustained_i=True)
                    self.assertEqual(y.numel(), rate // 100 * length)
                    self.assertEqual(seen[-1][0], 805.)
                    self.assertLess(seen[-1][1], int(r.cache_pitch.max()))
                    self.assertGreater(seen[-1][2], length)
                    self.assertEqual(float(r.cache_pitchf[-1]), 805.)
                r.formant_shift = 1.
                r.infer(x, 960, 109, 11, sustained_i=True)
                self.assertFalse(r._protect_high)
                self.assertEqual(seen[-1][1], int(r.cache_pitch.max()))


class TestAudioGap(unittest.TestCase):
    def test_full_overlap_repayment_and_epoch(self):
        from rvc_engine import _AudioRingBuffer
        ring = _AudioRingBuffer(18000)
        data = np.sin(.042 * np.arange(24000)).astype('float32')
        ring.write_and_trim(data[:12000], 19680, 17760, preview=data[12000:13984])
        out = np.empty(13920, np.float32)
        self.assertEqual(ring.read_playback_into(out), (13920, 1920))
        ring.write_and_trim(data[12000:], 19680, 17760)
        np.testing.assert_array_equal(out, data[:13920])
        np.testing.assert_array_equal(ring.read_all(), data[13920:])
        ring.clear(epoch=3)
        ring.write_and_trim(data[:12000], 19680, 17760, preview=data[12000:13984], epoch=2)
        self.assertEqual(ring.read_playback_into(out), (0, 0))

    def test_handoff_has_smooth_endpoints_and_no_stale_replay(self):
        from rvc_engine import _AudioRingBuffer
        ring = _AudioRingBuffer(18000)
        a = np.ones(12000, np.float32)
        ring.write_and_trim(a, 19680, 17760, preview=a[:1984])
        self.assertEqual(ring.read_playback_into(np.empty(13440, np.float32)), (13440, 1440))
        ring.write_and_trim(-a, 19680, 17760)
        b = ring.read_all()
        self.assertEqual(b[0], 1.)
        self.assertLess(np.max(np.abs(np.diff(b))), .02)
        np.testing.assert_array_equal(b[191:], -1.)
