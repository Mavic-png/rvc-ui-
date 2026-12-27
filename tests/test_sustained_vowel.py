"""Synthetic voiced frames exercise the guard without recordings or model files."""
import unittest

import numpy as np
import torch

from tools.sustained_vowel import SustainedVowel
from tools.updater import MANAGED_FILES


def frame(sr=16000, ms=60, middle=False):
    t = np.arange(round(sr * ms / 1000)) / sr
    x = np.sin(2 * np.pi * 250 * t)
    x += .25 * np.sin(2 * np.pi * 2250 * t)
    if middle:
        x += 1.2 * np.sin(2 * np.pi * 1000 * t)
    return (.08 * x).astype(np.float32)


class TestSustainedVowel(unittest.TestCase):
    def test_lazy_entry_untouched_recent_audio_and_release(self):
        v = SustainedVowel()
        source = torch.ones(218 * 160)
        for _ in range(11):
            v.observe(frame(), 16000)
        self.assertIs(v.content(source, 200), source)
        v.observe(frame(), 16000)
        ramp = v.content(source, 200)
        self.assertTrue(0 < ramp[0] < 1)
        for _ in range(10):
            v.observe(frame(), 16000)
        result = v.content(source, 200)
        self.assertTrue(torch.all(source == 1))
        self.assertFalse(result[:92 * 160].any())
        self.assertTrue(torch.equal(result[100 * 160:], source[100 * 160:]))
        self.assertTrue(torch.all(torch.diff(result) >= 0))
        self.assertIs(v.content(source, 100), source)
        v.observe(frame(middle=True), 16000)
        self.assertIs(v.content(source, 200), source)

    def test_stability_is_time_based_across_devices(self):
        for sr in (16000, 44100, 48000, 96000):
            for ms in (20, 60, 80, 100, 250, 300):
                with self.subTest(sr=sr, ms=ms):
                    v = SustainedVowel()
                    x = frame(sr, ms)
                    before = x.copy()
                    for _ in range((1200 + ms - 1) // ms):
                        v.observe(x, sr)
                    self.assertAlmostEqual(v.seconds, 1.12)
                    np.testing.assert_array_equal(before, x)
                    v.observe(np.zeros_like(x), sr)
                    self.assertEqual(v.seconds, 0.)

    def test_short_syllables_noise_and_single_tone_do_not_hold(self):
        rng = np.random.default_rng(100)
        v = SustainedVowel()
        for _ in range(8):
            for _ in range(7):
                v.observe(frame(), 16000)
            self.assertLess(v.seconds, .68)
            v.observe(frame(middle=True), 16000)
        for x in (frame() * .001, frame(middle=True), rng.normal(0, .1, 960),
                  np.sin(2 * np.pi * 250 * np.arange(960) / 16000)):
            for _ in range(30):
                v.observe(x, 16000)
            self.assertEqual(v.seconds, 0.)

    def test_low_resonance_and_weak_upper_harmonics_do_not_trigger(self):
        t = 2 * np.pi * np.arange(960) / 16000
        hz = np.full(6, 350., np.float32)
        for resonance, upper in ((.4, .08), (.04, .03)):
            v = SustainedVowel()
            x = .08 * (np.sin(350*t) + resonance * np.sin(700*t) + upper * np.sin(2450*t))
            for _ in range(30):
                v.observe(x, 16000)
                v.follow_pitch(hz, 14.)
                self.assertEqual((v.seconds, v.ratio), (0., 1.))

    def test_high_pitch_follows_input_and_releases_in_bounded_steps(self):
        v = SustainedVowel()
        f0 = np.full(12, 350., np.float32)
        for expected in (1., 1.125, 1.25, 1.375, 1.375):
            v.observe(frame(), 16000)
            v.follow_pitch(f0, 14.)
            self.assertEqual(v.ratio, expected)
        self.assertTrue(np.all(f0 == 350.))
        v.follow_pitch(np.full(12, 647.), 0)
        self.assertEqual(v.ratio, 1.375)
        for expected in (1.25, 1.125, 1., 1.):
            v.observe(frame(middle=True), 16000)
            v.follow_pitch(f0, 14.)
            self.assertEqual(v.ratio, expected)

    def test_long_block_cannot_hide_a_syllable_change(self):
        v = SustainedVowel()
        hz = np.full(18, 350., np.float32)
        for _ in range(30):
            v.observe(frame(), 16000)
        v.observe(np.concatenate([frame(middle=True), frame(), frame()]), 16000)
        self.assertLess(v.seconds, .68)
        v.follow_pitch(hz, 14.)
        self.assertEqual(v.ratio, 1.)
        v.observe(frame(ms=250), 16000)
        v.follow_pitch(hz, 14.)
        self.assertEqual(v.ratio, 1.375)
        v.observe(frame(ms=250, middle=True), 16000)
        v.follow_pitch(hz, 14.)
        self.assertEqual(v.ratio, 1.)

    def test_bounded_state_and_packaging(self):
        self.assertIn("tools/sustained_vowel.py", MANAGED_FILES)
        v = SustainedVowel()
        x = frame()
        for _ in range(1000):
            v.observe(x, 16000)
        self.assertAlmostEqual(v.seconds, 1.12)
        self.assertEqual(v._reference.size, 10)
