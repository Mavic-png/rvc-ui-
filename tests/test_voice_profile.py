"""Independent checks for the optional local voice path. No recordings or RVC assets required."""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools.voice_profile import _parameters, _pitch, load_profile, SharedProfile, SpeechBands, SpeechProfile


class LocalVoiceTest(unittest.TestCase):
    def test_realtime_tuning_is_separate_and_keeps_the_original_band_gain(self):
        profile = SharedProfile({"speed": 1.059, "pre": .18, "pad": 20}, {}).eval()
        initial = {k: v.clone() for k, v in profile.state_dict().items()}
        realtime = profile.for_realtime()
        self.assertIs(realtime.for_realtime(), realtime)
        self.assertIsNot(profile.bands, realtime.bands)
        self.assertEqual((realtime.speed, realtime.pre, realtime.pad), (1.059, .18, 20))
        for name, v in profile.state_dict().items():
            self.assertTrue(torch.equal(initial[name], v), name)
        body = realtime.bands.base - profile.bands.base
        hiss = body + realtime.bands.colors[:, 0] - profile.bands.colors[:, 0]
        self.assertLess(body[5], 0.)
        self.assertGreater(body[35], 0.)
        self.assertLess(hiss[136], -1.)
        self.assertTrue(torch.equal(realtime.bands.colors[:, 1:], profile.bands.colors[:, 1:]))
        self.assertLess(float(body.abs().max()), 2.5)
        with torch.no_grad():
            dry, wet = torch.zeros(1920), torch.zeros(4800)
            self.assertTrue(torch.equal(realtime.bands(dry, wet), wet))

    def test_realtime_contour_follows_pitch_keeps_silence_and_respects_zero_naturalness(self):
        base = SharedProfile({}, {})
        realtime = base.for_realtime()
        r = SimpleNamespace(naturalness=.64, _f0_ema_semi=12.*math.log2(110.))
        hz = np.array([0.] + [205.] * 15 + [0.] * 4 + [276.] * 15 + [0.], np.float32)
        original = hz.copy()
        shifted = realtime.continuous(r, hz, 14.)
        self.assertIs(base.continuous(r, hz, 14.), hz)
        self.assertIs(realtime.continuous(r, hz, 0.), hz)
        np.testing.assert_array_equal(hz, original)
        np.testing.assert_array_equal(shifted == 0., hz == 0.)
        self.assertGreater(shifted[-5] / shifted[5], hz[-5] / hz[5])
        np.testing.assert_allclose(realtime.continuous(r, 2. * hz, 26.), shifted * 2., atol=.002)
        hz[1:16] = 270.
        np.testing.assert_allclose(realtime.continuous(r, hz, 14.)[20:], shifted[20:], atol=.002)
        r.naturalness = 0.
        self.assertIs(realtime.continuous(r, hz, 14.), hz)

    def test_realtime_does_not_raise_shouts_or_create_a_note_from_breath(self):
        realtime = SharedProfile({}, {}).for_realtime()
        r = SimpleNamespace(naturalness=.64, _f0_ema_semi=12.*math.log2(110.))
        high = np.linspace(350., 395., 14, dtype=np.float32)
        self.assertTrue(np.all(realtime.continuous(r, high, 14.) <= high + .001))
        for x in [np.zeros(32, np.float32), np.array([0., 180., 155., 0.], np.float32)]:
            self.assertIs(realtime.continuous(r, x, 14.), x)

    def test_no_sidecar_preserves_standard_path(self):
        self.assertIsNone(load_profile("missing_profile_test.pth", SimpleNamespace(
            version="v2", if_f0=1, tgt_sr=40000,
        )))
        with patch.object(Path, "is_file", side_effect=AssertionError("unexpected disk access")):
            for version, f0, sr in [("v3", 1, 40000), ("v2", 0, 40000), ("v2", 1, 48000)]:
                self.assertIsNone(load_profile("unrelated.pth", SimpleNamespace(
                    version=version, if_f0=f0, tgt_sr=sr,
                )))

    def test_config_rejects_out_of_range_values(self):
        for bad in [False, 2., math.inf, -math.inf, math.nan, "1", None, [1]]:
            with self.assertRaises(ValueError):
                _parameters({"x": bad}, {"x": (0., 1.)})
        with self.assertRaises(ValueError):
            _parameters({"other": 0}, {})
        self.assertEqual(_parameters({"x": .4}, {"x": (0., 1.)}), {"x": .4})

    def test_pitch_preserves_silence_and_does_not_shift_other_syllables(self):
        x = np.array([0, 178, 202, 220, 241, 250, 0, 0, 251, 252, 253, 255, 268, 0], dtype=np.float32)
        prior = x.copy()
        c = 12. * math.log2(238.)
        a = _pitch(x, c, 15., 1.)
        self.assertTrue(np.all(a[x == 0.] == 0.))
        self.assertFalse(np.all(a == x))
        np.testing.assert_array_equal(x, prior)
        np.testing.assert_array_equal(_pitch(x, c, 15., 0.), x)
        x[1:6] *= 1.33
        np.testing.assert_allclose(_pitch(x, c, 15., 1.)[8:], a[8:], atol=.001)

    def test_pitch_follows_key_and_releases_at_zero(self):
        x = np.linspace(223., 303., 30, dtype=np.float32)
        r = SimpleNamespace(naturalness=0., _f0_ema_semi=12.*math.log2(105.))
        shape = SimpleNamespace(pitch={})
        self.assertIs(SpeechProfile.continuous(shape, r, x, 15.), x)
        r.naturalness = .7
        a = SpeechProfile.continuous(shape, r, x, 15.)
        b = SpeechProfile.continuous(shape, r, x * 2., 27.)
        np.testing.assert_allclose(a * 2., b, rtol=.00002)
        r._f0_ema_semi = None
        self.assertIs(SpeechProfile.continuous(shape, r, x, 15.), x)

    def test_no_dry_audio_when_wet_is_muted_or_input_absent(self):
        bands = SpeechBands(adaptive=.9)
        for n in [1, 2, 7, 8, 11, 14, 17, 22, 39]:
            dry = torch.randn(160 * n) * .06
            wet = torch.randn(400 * n) * .04
            self.assertTrue(torch.equal(bands(dry, wet * 0.), torch.zeros_like(wet)))
            self.assertTrue(torch.equal(bands(dry * 0., wet), wet))
            out = bands(dry, wet)
            self.assertEqual(out.shape, wet.shape)
            self.assertTrue(torch.isfinite(out).all())
            # Discarding the microphone phase must make its polarity irrelevant.
            self.assertTrue(torch.allclose(bands(-dry, wet), out, atol=1.e-6, rtol=1.e-5))

    def test_zero_gain_is_sample_exact(self):
        dry = torch.randn(2240)
        wet = torch.randn(5600)
        bands = SpeechBands(body=0., soft=0., balance=0., depth=0., attack=0., vowel=0.)
        self.assertTrue(torch.equal(bands(dry, wet), wet))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_filter_replays_different_inputs(self):
        from tools.studio_runtime.cuda_graph import run_cuda_graph, clear_cuda_graph_cache, get_cuda_graph_stats
        bands = SpeechBands(adaptive=.9).cuda()
        try:
            for i in range(10):
                dry = torch.randn(2240, device="cuda") * .04
                wet = torch.randn(5600, device="cuda") * .045
                y = run_cuda_graph(bands, "profile-test", bands, dry, wet)
                self.assertTrue(torch.allclose(y, bands(dry, wet), rtol=2.e-4, atol=5.e-5))
            stats = get_cuda_graph_stats(bands)
            self.assertEqual(stats["failures"], 0)
            self.assertEqual(stats["fallbacks"], 0)
        finally:
            clear_cuda_graph_cache(bands)

    def test_tuning_is_bound_to_version_and_model_hash(self):
        with TemporaryDirectory() as tmp, patch("tools.voice_profile.__file__", str(Path(tmp) / "tools/voice_profile.py")):
            root = Path(tmp)
            model = root / "测试.pth"
            model.write_bytes(b"first")
            sidecar = root / "assets/voice_profiles/测试.json"
            sidecar.parent.mkdir(parents=True)
            for version in ("v1", "v2"):
                rvc = SimpleNamespace(version=version, if_f0=1, tgt_sr=40000, device="cpu")
                data = {"format": "rvc-40k-tuning-1", "version": version,
                        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                        "content": {"speed": 1.05}, "bands": {"voiced_db": [1.] * 21, "fricative_db": [-2.] * 21}}
                sidecar.write_text(json.dumps(data), encoding="utf-8")
                profile = load_profile(model, rvc)
                self.assertIsInstance(profile, SharedProfile)
                self.assertFalse(profile.training)
                self.assertEqual(profile.speed, 1.05)
                self.assertEqual(list(profile.parameters()), [])
                self.assertTrue(torch.all(profile.bands.base == 1.))
                self.assertTrue(torch.all(profile.bands.colors[:, 0] == -3.))
                with self.assertLogs(level="WARNING"):
                    for bad in ({"version": "v0"}, {"model_sha256": "bad"}, {"content": {"pad": 18}},
                                {"bands": {"voiced_db": [1] * 21}}, {"path": "anything"},
                                {"format": "unknown"}, {"content": {"speed": float("nan")}}):
                        sidecar.write_text(json.dumps(dict(data, **bad)), encoding="utf-8")
                        self.assertIsNone(load_profile(model, rvc))
                    for raw in (b"{", b"x" * 16385):
                        sidecar.write_bytes(raw)
                        self.assertIsNone(load_profile(model, rvc))
                sidecar.unlink()
                self.assertIsNone(load_profile(model, rvc))

    def test_tone_curve_validation_and_no_dry_signal(self):
        body = [0.] * 21
        for bad in ([1.] * 20, "0" * 21, [0.] * 20 + [6.], [-12.] * 21, [math.nan] * 21, [True] * 21):
            with self.assertRaises(ValueError):
                SharedProfile({}, {"voiced_db": body, "fricative_db": bad})
        for invalid in ({"speed": 1.4}, {"pre": math.inf}, {"pad": 20.}, {"pad": True}, {"path": "external"}):
            with self.assertRaises(ValueError):
                SharedProfile(invalid, {})
        p = SharedProfile({}, {"voiced_db": body, "fricative_db": [1.] * 21})
        dry, wet = torch.randn(160 * 11), torch.zeros(400 * 11)
        self.assertTrue(torch.equal(p.bands(dry, wet), wet))
        self.assertTrue(torch.equal(p.bands(-dry, wet), wet))
        f0 = np.array([0., 175., 220.])
        self.assertIs(p.continuous(None, f0, 15), f0)

    def test_shared_hubert_maps_back_to_original_frame_centers(self):
        from tools.fast_rtrvc import FastRVC, extract_voice_features
        rvc = FastRVC.__new__(FastRVC)
        rvc.model, rvc.if_f0, rvc.is_half = object(), 1, False
        for version, speed, pad in [("v1", 1., 20), ("v2", 1.095, 20), ("v1", .94, 0)]:
            rvc.version = version
            rvc.speech_profile = SharedProfile({"speed": speed, "pre": .12, "pad": pad}, {})
            rvc.index_rate = 0.
            for frames in (18, 19, 218, 219):
                x = torch.rand(160 * frames)
                original = x.clone()
                src_len = x.numel() + 160 * pad

                def extract(model, src, ver, padding_mask):
                    self.assertIs(model, rvc.model)
                    self.assertEqual(ver, version)
                    self.assertIsNone(padding_mask)
                    self.assertEqual(src.size(1), round(src_len / speed))
                    count = (src.size(1) - 400) // 320 + 1
                    # A perfect timeline expressed in 20 ms units.
                    y = (torch.arange(count) + .625) * (src_len / src.size(1))
                    return y.view(1, -1, 1)

                with patch("tools.fast_rtrvc.extract_hubert_features", side_effect=extract) as mock:
                    out = rvc.realtime_content(x, 1.)
                    self.assertEqual(mock.call_count, 1)
                    self.assertTrue(torch.equal(original, x))
                    self.assertEqual(out.shape, (1, (frames + 1) // 2, 1))
                    self.assertTrue(torch.allclose(out[0, 1:-2, 0], torch.arange(out.size(1))[1:-2] + .625))
                    src_len = x.numel()
                    off = extract_voice_features(rvc, x[None], rvc.speech_profile, realtime=False)
                    self.assertEqual(off.size(1), (frames * 160 - 400) // 320 + 1)
                    self.assertEqual(mock.call_count, 2)
            rvc.index_rate = .2
            self.assertIsNone(rvc.active_speech_profile())
            rvc.index_rate = 0.
            self.assertIs(rvc.active_speech_profile(), rvc.speech_profile)

    def test_linked_speech_uses_one_encoder_pass_on_original_grid(self):
        from tools.fast_rtrvc import FastRVC

        r = FastRVC.__new__(FastRVC)
        r.version, r.if_f0, r.is_half, r.index_rate = "v2", 1, False, 0.
        r.model = object()
        for frames in (120, 121):
            audio = .08 * torch.sin(torch.arange(frames * 160) * (2. * math.pi * 680. / 16000))
            original = audio.clone()
            for profile in (None, SharedProfile({"speed": 1.059, "pre": .18}, {})):
                r.speech_profile = profile
                seen = []

                def extract(model, x, version, padding_mask):
                    seen.append(x.clone())
                    return x.unfold(-1, 400, 320).mean(-1, keepdim=True)

                with patch("tools.fast_rtrvc.extract_hubert_features", side_effect=extract):
                    r.linked_speech = False
                    ordinary = r.realtime_content(audio, 1.)
                    r.linked_speech = True
                    linked = r.realtime_content(audio, 1.)
                self.assertEqual(len(seen), 2)
                self.assertEqual(seen[0].size(), seen[1].size())
                self.assertFalse(torch.equal(*seen))
                self.assertEqual(ordinary.size(), linked.size())
                self.assertEqual(linked.size(1), (frames + 1) // 2)
                self.assertTrue(torch.isfinite(linked).all())
                self.assertTrue(torch.equal(original, audio))

    def test_linked_speech_is_opt_in_and_never_applied_offline(self):
        from tools.fast_rtrvc import FastRVC, extract_voice_features

        r = FastRVC.__new__(FastRVC)
        r.model, r.speech_profile, r.is_half, r.index_rate = object(), None, False, 0.
        x = torch.zeros(160 * 80)
        with patch("tools.fast_rtrvc.encode_linked_speech", side_effect=AssertionError), \
                patch("tools.fast_rtrvc.extract_hubert_features", return_value=torch.ones(1, 50, 3)):
            for r.version, r.if_f0, r.linked_speech, speech in (
                    ("v2", 1, False, 1.), ("v2", 1, True, 0.),
                    ("v1", 1, True, 1.), ("v2", 0, True, 1.)):
                r.realtime_content(x, speech)
            r.version, r.if_f0 = "v2", 1
            extract_voice_features(r, x[None], None, realtime=False)

    def test_linked_speech_untriggered_frames_are_unchanged(self):
        from tools.voice_profile import encode_linked_speech

        for length in (160 * 28, 160 * 219):
            for dtype in (torch.float16, torch.float32):
                x = torch.zeros(1, length, dtype=dtype)
                x[0, :120] = .025
                for profile in (None, SharedProfile({"speed": 1.059, "pre": .18}, {})):
                    seen = []
                    def extract(model, source, version, padding_mask):
                        seen.append(source.clone())
                        count = (source.size(1) - 400) // 320 + 1
                        return torch.arange(count, dtype=dtype).view(1, -1, 1)
                    if profile is None:
                        normal = extract(None, x, "v2", None)
                    else:
                        normal = profile.encode(x, None, "v2", extract)
                    linked = encode_linked_speech(x, object(), "v2", extract, profile)
                    self.assertTrue(torch.equal(*seen))
                    self.assertTrue(torch.equal(normal, linked))

    def test_plain_tuning_passes_the_original_cadence_and_precision(self):
        p = SharedProfile({}, {})
        model = object()
        for dtype in (torch.float16, torch.float32):
            x = torch.randn(1, 160 * 42).to(dtype)
            expected = torch.randn(1, 20, 6).to(dtype)

            def extract(base, src, version, padding_mask):
                self.assertIs(model, base)
                self.assertTrue(torch.equal(x, src))
                self.assertEqual(x.dtype, src.dtype)
                return expected

            self.assertIs(p.encode(x, model, "v1", extract), expected)
