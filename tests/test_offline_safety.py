"""Offline conversion checks with synthetic samples and no model or audio stream."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import calibrator as cal
from tools.gtcrn_denoiser import GTCRNDenoiser


class TestOfflineExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.wav = np.array([0.0, -0.25, 0.5], np.float32)

    def test_protects_inputs_previous_exports_and_batch_names(self):
        original = self.root / "录音_M.wav"
        original.write_bytes(b"source")
        previous = self.root / "录音_M_2.wav"
        previous.write_bytes(b"previous")
        # The third name is a queued input even if a removable drive dropped it.
        reserved = {os.path.normcase(os.path.abspath(self.root / "录音_M_3.wav"))}
        for number, subtype in [(4, "PCM_16"), (5, "FLOAT")]:
            path = cal.save_offline_wav(self.root, "录音_M", self.wav, 40000, subtype, reserved)
            self.assertEqual(Path(path).name, "录音_M_%d.wav" % number)
            self.assertIn(os.path.normcase(os.path.abspath(path)), reserved)
            info = sf.info(path)
            self.assertEqual((info.format, info.subtype, info.samplerate), ("WAV", subtype, 40000))
            np.testing.assert_array_equal(sf.read(path, dtype="float32")[0], self.wav)
        self.assertEqual(original.read_bytes(), b"source")
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertEqual(len(list(self.root.iterdir())), 4)

    def test_collision_during_publish_retries_without_replacing(self):
        target = self.root / "a.wav"
        target.write_bytes(b"concurrent export")
        # Simulate another writer creating the file after the existence check.
        with patch.object(os.path, "lexists", return_value=False):
            path = cal.save_offline_wav(self.root, "a", self.wav, 48000, "FLOAT", set())
        self.assertEqual(target.read_bytes(), b"concurrent export")
        self.assertEqual(Path(path), self.root / "a_2.wav")
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_failed_encode_leaves_no_partial_file(self):
        with patch.object(sf, "write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                cal.save_offline_wav(self.root, "a", self.wav, 48000, "FLOAT", set())
        self.assertEqual(list(self.root.iterdir()), [])


class TestOfflineAudio(unittest.TestCase):
    def test_previews_are_owned_and_resampling_keeps_filter_context(self):
        src = np.zeros(26 * 48000, dtype=np.float32)
        src[25 * 48000:25 * 48000 + 128] = 0.4
        for sr in (48000, 40000):
            dst = np.ones(26 * sr, dtype=np.float32)
            with patch.object(cal, "_resample_np", wraps=cal._resample_np) as resample:
                dry, wet = cal.offline_previews(src, 48000, dst, sr)
            self.assertLess(resample.call_args.args[0].size, src.size)
            for preview in (dry, wet):
                self.assertTrue(preview.flags.owndata)
                self.assertEqual(preview.size, 25 * sr)
            np.testing.assert_array_equal(dry, cal._resample_np(src, 48000, sr)[:25 * sr])
            np.testing.assert_array_equal(wet, dst[:25 * sr])

    def test_gtcrn_delay_is_removed_and_tail_is_flushed(self):
        # Exercise the real stream FIFO. Substitute one hop of delay and a known
        # gain for the ONNX/OLA step so a silent fallback cannot pass the test.
        dn = GTCRNDenoiser.__new__(GTCRNDenoiser)
        dn.reset()

        def hop(current, dst):
            dst[:] = dn._in_prev * 0.5
            dn._in_prev[:] = current

        dn._run_hop_into = hop
        with patch.object(cal, "_OFFLINE_GTCRN_CACHE", {}), \
                patch.object(os.path, "isfile", return_value=True), \
                patch("tools.gtcrn_denoiser.GTCRNDenoiser", return_value=dn):
            for length in (160, 1600, 3201, 4103):
                src = np.linspace(-1, 1, length, dtype=np.float32)
                result = cal._apply_offline_gtcrn(src)
                np.testing.assert_array_equal(result, src * 0.5)


if __name__ == "__main__":
    unittest.main()
