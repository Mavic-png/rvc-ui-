# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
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
from tools.studio_runtime.cuda_graph import (
    clear_cuda_graph_cache,
    configure_cuda_graph,
    get_cuda_graph_stats,
    run_cuda_graph,
)


@unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
class TestDeviceRecovery(unittest.TestCase):
    def setUp(self):
        import rvc_engine
        from tools.audio_backend import sd, device_error_message

        self.message = device_error_message
        self.error = sd.PortAudioError
        self.devices = [
            dict(name="Mic", max_input_channels=1, max_output_channels=0, default_samplerate=48000),
            dict(name="Cable", max_input_channels=0, max_output_channels=2, default_samplerate=44100),
            dict(name="Other", max_input_channels=2, max_output_channels=2, default_samplerate=44100),
        ]
        self.host = "Windows WASAPI"
        self.sd = Mock()
        self.sd.PortAudioError = self.error
        self.sd.default.device = [2, 2]
        self.sd.query_hostapis.return_value = [dict(name=self.host, devices=[0, 1, 2])]
        self.sd.query_devices.side_effect = lambda device=None: (
            self.devices if device is None else self.devices[device])
        patcher = patch.object(rvc_engine, "sd", self.sd)
        patcher.start()
        self.addCleanup(patcher.stop)
        with patch.object(rvc_engine, "Config", return_value=SimpleNamespace(device="cpu")):
            self.eng = e = VoiceEngine()
        self.addCleanup(e.stop_stream)
        e.cfg.sg_hostapi = self.host
        e.cfg.sr_type = "sr_device"
        e.update_devices(self.host, reinit=False)
        e.set_devices("Mic", "Cable")
        e._worker_loop = lambda ready, errors: ready.set()
        e.zc, e.block_frame = 441, 4410
        e._prepare_processing = Mock(side_effect=lambda: setattr(e, "zc", e.cfg.samplerate // 100))

    def test_invalid_device_rebinds_same_pair_after_reordering(self):
        err = self.error("Invalid device", -9996)
        self.sd.Stream.side_effect = [err, Mock()]
        self.sd._initialize.side_effect = self.devices.reverse
        self.eng._start_standard_audio()
        calls = [c.kwargs for c in self.sd.Stream.call_args_list]
        self.assertEqual([c["device"] for c in calls], [(0, 1), (2, 1)])
        self.assertEqual(calls[-1]["blocksize"], 441)
        self.assertEqual(calls[-1]["latency"], "low")
        self.assertEqual(self.sd.default.device, [2, 2])
        self.assertIn("重新匹配", self.eng.device_recovery)
        self.eng._prepare_processing.assert_called_once()

    def test_permanent_failure_is_bounded_and_actionable(self):
        self.sd.Stream.side_effect = self.error("Invalid device", -9996)
        with self.assertRaises(self.error) as caught:
            self.eng._start_standard_audio()
        self.assertEqual(self.sd.Stream.call_count, 2)
        self.sd._initialize.assert_called_once()
        self.assertIsNone(self.eng.stream)
        msg = self.message(caught.exception, self.host, "Mic", "Cable")
        for text in ("-9996", self.host, "Mic", "Cable", "重载设备列表"):
            self.assertIn(text, msg)
        self.assertNotIn("Invalid device", msg)

    def test_missing_device_while_refreshing_never_substitutes_default(self):
        self.sd.check_input_settings.side_effect = self.error("Invalid device", -9996)
        self.sd._initialize.side_effect = lambda: self.devices[0].update(name="Mic 2")
        with self.assertRaisesRegex(ValueError, "输入设备") as caught:
            self.eng._start_standard_audio()
        self.assertIn("-9996", self.message(caught.exception, self.host, "Mic", "Cable"))
        self.sd.Stream.assert_not_called()

    def test_empty_prefix_duplicate_and_missing_host_are_rejected(self):
        e = self.eng
        for name in ("", "Mi", "Mic Pro"):
            with self.assertRaisesRegex(ValueError, "输入设备"):
                e.set_devices(name, "Cable")
        self.devices[2]["name"] = "Cable"
        e.update_devices(self.host, reinit=False)
        with self.assertRaisesRegex(ValueError, "多个输出设备"):
            e.set_devices("Mic", "Cable")
        with self.assertRaisesRegex(ValueError, "接口"):
            e.update_devices("MME", reinit=False)
        self.sd.Stream.assert_not_called()

    def test_exclusive_failure_at_start_closes_stream_and_keeps_preference(self):
        self.eng.cfg.sg_wasapi_exclusive = True
        first, second = Mock(), Mock()
        first.start.side_effect = self.error("Host error", -9999)
        self.sd.Stream.side_effect = [first, second]
        self.eng._start_standard_audio()
        first.close.assert_called_once()
        second.start.assert_called_once()
        calls = [c.kwargs for c in self.sd.Stream.call_args_list]
        self.assertEqual([c["device"] for c in calls], [(0, 1), (0, 1)])
        self.assertIsNotNone(calls[0]["extra_settings"])
        self.assertIsNone(calls[1]["extra_settings"])
        self.assertTrue(self.eng.cfg.sg_wasapi_exclusive)
        self.assertIn("共享", self.eng.device_recovery)

    def test_sample_rate_rejected_at_open_rebuilds_correct_processing(self):
        self.sd.Stream.side_effect = [self.error("rate", -9997), Mock()]
        self.eng._start_standard_audio()
        calls = [c.kwargs for c in self.sd.Stream.call_args_list]
        self.assertEqual([c["samplerate"] for c in calls], [44100, 48000])
        self.assertEqual(calls[-1]["blocksize"], 480)
        self.assertEqual(self.eng.stat_sr, 48000)
        self.assertEqual(self.eng._prepare_processing.call_count, 2)
        self.assertIn("48000", self.eng.device_recovery)

    def test_output_busy_during_probe_identifies_output(self):
        self.sd.check_output_settings.side_effect = self.error("busy", -9985)
        with self.assertRaisesRegex(ValueError, "输出") as caught:
            self.eng._start_standard_audio()
        msg = self.message(caught.exception, self.host, "Mic", "Cable")
        self.assertIn("-9985", msg)
        self.assertEqual(self.sd.check_output_settings.call_count, 2)
        self.sd.Stream.assert_not_called()

    def test_surround_fallback_keeps_device(self):
        self.devices[1]["max_output_channels"] = 8
        def open_stream(**kwargs):
            if kwargs["channels"] != (1, 8):
                raise self.error("channels", -9998)
            return Mock()
        self.sd.Stream.side_effect = open_stream
        self.eng._start_standard_audio()
        self.assertEqual(self.eng.cfg.channels, (1, 8))
        self.assertEqual(self.sd.Stream.call_args.kwargs["device"], (0, 1))
        self.sd._initialize.assert_not_called()

    def test_invalid_model_rate_probes_defaults_before_processing(self):
        self.eng.cfg.sr_type = "sr_model"
        self.eng.rvc = SimpleNamespace(tgt_sr=40000)
        def probe(**kwargs):
            if kwargs["samplerate"] != 48000:
                raise self.error("invalid sample rate", -9997)
        self.sd.check_input_settings.side_effect = probe
        self.eng._start_standard_audio()
        self.assertEqual(self.eng.cfg.samplerate, 48000)
        self.eng._prepare_processing.assert_called_once()
        self.sd.Stream.assert_called_once()
        self.assertIn("40000", self.eng.device_recovery)

    def test_no_supported_formats_does_not_open_stream(self):
        self.sd.check_output_settings.side_effect = self.error("invalid sample rate", -9997)
        with self.assertRaises(self.error) as caught:
            self.eng._start_standard_audio()
        self.assertIn("共同采样率", self.message(caught.exception, self.host, "Mic", "Cable"))
        self.eng._prepare_processing.assert_not_called()
        self.sd.Stream.assert_not_called()

    def _fixed_rates(self, mic=16000, cable=48000):
        self.devices[0]["default_samplerate"] = mic
        self.devices[1]["default_samplerate"] = cable
        self.eng.set_devices("Mic", "Cable")
        converter = object()
        self.sd.WasapiSettings.side_effect = lambda **kw: converter if kw.get("auto_convert") else object()

        def probe(device, channels, samplerate, extra_settings, **kwargs):
            if device == 1 and channels != 2:
                raise self.error("channels", -9998)
            if extra_settings is not converter and samplerate != (mic, cable)[device]:
                raise self.error("rate", -9997)
        self.sd.check_input_settings.side_effect = probe
        self.sd.check_output_settings.side_effect = probe
        return converter

    def test_fractional_10ms_default_uses_integral_rate_before_processing(self):
        self.devices[1]["default_samplerate"] = 22050
        self.eng._start_standard_audio()
        self.assertEqual(self.eng.cfg.samplerate, 48000)
        self.assertIn("22050", self.eng.device_recovery)
        self.assertEqual(self.sd.Stream.call_args.kwargs["blocksize"], 480)
        self.eng._prepare_processing.assert_called_once()

    def test_fixed_22050_devices_use_shared_conversion(self):
        converter = self._fixed_rates(22050, 22050)
        self.eng._start_standard_audio()
        self.assertEqual(self.eng.cfg.samplerate, 48000)
        self.assertIs(self.sd.Stream.call_args.kwargs["extra_settings"], converter)
        self.assertTrue(all(c.kwargs["samplerate"] % 100 == 0
                            for c in self.sd.check_input_settings.call_args_list))

    def test_fixed_headset_and_cable_use_shared_conversion_only_after_native_rates(self):
        conv = self._fixed_rates()
        e = self.eng
        e.cfg.sr_type = "sr_model"
        e.rvc = SimpleNamespace(tgt_sr=40000)
        e._start_standard_audio()
        self.sd.WasapiSettings.assert_called_once_with(auto_convert=True)
        probes = [c.kwargs for c in self.sd.check_input_settings.call_args_list]
        self.assertEqual({c["samplerate"] for c in probes if c["extra_settings"] is None},
                         {40000, 48000, 16000, 44100})
        self.assertIs(probes[-1]["extra_settings"], conv)
        self.assertIs(self.sd.check_output_settings.call_args.kwargs["extra_settings"], conv)
        self.sd.Stream.assert_called_once()
        stream = self.sd.Stream.call_args.kwargs
        self.assertIs(stream["extra_settings"], conv)
        self.assertEqual((stream["device"], stream["channels"]), ((0, 1), (1, 2)))
        self.assertEqual((stream["samplerate"], stream["blocksize"], e.stat_sr), (48000, 480, 48000))
        self.assertEqual(e.cfg.sr_type, "sr_model")
        for word in ("转换", "16000", "48000"):
            self.assertIn(word, e.device_recovery)
        e._prepare_processing.assert_called_once()
        self.sd._initialize.assert_not_called()
        self.assertEqual(self.sd.default.device, [2, 2])

    def test_shared_conversion_is_scoped_to_one_start_and_preserves_exclusive_preference(self):
        conv = self._fixed_rates(8000, 44100)
        e = self.eng
        e.cfg.sg_wasapi_exclusive = True
        e._start_standard_audio()
        self.assertEqual([c.kwargs for c in self.sd.WasapiSettings.call_args_list],
                         [{"exclusive": True}, {"auto_convert": True}])
        self.assertIs(self.sd.Stream.call_args.kwargs["extra_settings"], conv)
        self.assertEqual((e.stat_sr, e._io_frame), (44100, 441))
        self.assertTrue(e.cfg.sg_wasapi_exclusive)
        e.stop_stream()
        self.sd.check_input_settings.side_effect = None
        self.sd.check_output_settings.side_effect = None
        e._start_standard_audio()
        self.sd.WasapiSettings.assert_called_with(exclusive=True)
        self.assertIsNot(self.sd.Stream.call_args.kwargs["extra_settings"], conv)
        self.assertEqual(e.device_recovery, "")

    def test_rate_rejected_only_by_duplex_stream_reuses_preparation(self):
        e = self.eng
        self.devices[0]["default_samplerate"] = 44100
        e.set_devices("Mic", "Cable")
        conv = self.sd.WasapiSettings.return_value
        def probe(**kw):
            if kw["samplerate"] != 44100:
                raise self.error("rate", -9997)
        self.sd.check_output_settings.side_effect = probe
        self.sd.Stream.side_effect = [self.error("rate", -9997), Mock()]
        e._start_standard_audio()
        self.assertEqual([c.kwargs["extra_settings"] for c in self.sd.Stream.call_args_list], [None, conv])
        e._prepare_processing.assert_called_once()
        self.assertIn("转换", e.device_recovery)

    def test_rescan_during_conversion_rechecks_native_formats_and_original_names(self):
        conv = self._fixed_rates()
        def reconnect():
            self.devices[0]["default_samplerate"] = 48000
            self.devices.reverse()
            self.sd.check_input_settings.side_effect = None
            self.sd.check_output_settings.side_effect = None
        self.sd._initialize.side_effect = reconnect
        self.sd.Stream.side_effect = [self.error("disconnected", -9996), Mock()]
        self.eng._start_standard_audio()
        opens = [c.kwargs for c in self.sd.Stream.call_args_list]
        self.assertEqual([(c["device"], c["extra_settings"]) for c in opens],
                         [((0, 1), conv), ((2, 1), None)])
        self.sd._initialize.assert_called_once()
        self.eng._prepare_processing.assert_called_once()
        self.assertNotIn("转换", self.eng.device_recovery)

    def test_unsupported_shared_conversion_is_bounded_and_not_reported_as_success(self):
        self._fixed_rates()
        self.sd.Stream.side_effect = self.error("rate", -9997)
        with self.assertRaises(self.error) as caught:
            self.eng._start_standard_audio()
        self.sd.Stream.assert_called_once()
        self.assertIsNone(self.eng.stream)
        self.assertFalse(self.eng._running)
        self.assertEqual(self.eng.device_recovery, "")
        msg = self.message(caught.exception, self.host, "Mic", "Cable")
        for text in ("-9997", "16000", "蓝牙", "MME"):
            self.assertIn(text, msg)

    def test_old_sounddevice_shows_recovery_hint_instead_of_keyword_error(self):
        self._fixed_rates()
        self.sd.WasapiSettings.side_effect = TypeError("unexpected keyword argument 'auto_convert'")
        with self.assertRaisesRegex(ValueError, "自动转换") as caught:
            self.eng._start_standard_audio()
        self.assertIn("-9997", self.message(caught.exception, self.host, "Mic", "Cable"))
        self.sd.Stream.assert_not_called()

    def test_mme_does_not_receive_wasapi_flags(self):
        self._fixed_rates()
        self.eng.cfg.sg_hostapi = "MME"
        with self.assertRaises(self.error) as caught:
            self.eng._start_standard_audio()
        self.sd.WasapiSettings.assert_not_called()
        self.sd.Stream.assert_not_called()
        self.assertIn("Windows WASAPI", self.message(caught.exception, "MME", "Mic", "Cable"))
        msg = self.message(caught.exception, "ASIO", "Driver", "Driver")
        self.assertIn("驱动面板", msg)
        self.assertNotIn("蓝牙", msg)

    def test_native_rates_win_even_when_defaults_differ(self):
        self.eng._start_standard_audio()
        self.sd.WasapiSettings.assert_not_called()
        self.assertIsNone(self.sd.Stream.call_args.kwargs["extra_settings"])
        self.assertEqual(self.eng.device_recovery, "")

    def test_model_fault_is_not_an_audio_error(self):
        exc = RuntimeError("CUDA out of memory")
        self.eng.cfg.sg_wasapi_exclusive = True
        self.eng._prepare_processing.side_effect = exc
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            self.eng._start_standard_audio()
        self.assertIsNone(self.message(exc, self.host, "Mic", "Cable"))
        self.sd.Stream.assert_not_called()
        self.sd._initialize.assert_not_called()


@unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
class TestAsioEngine(unittest.TestCase):
    def setUp(self):
        import rvc_engine

        self.devices = [
            dict(index=0, name="Headphones", max_input_channels=2, max_output_channels=2, default_samplerate=44100),
            dict(index=1, name="Studio", max_input_channels=4, max_output_channels=8, default_samplerate=48000),
            dict(index=2, name="Other", max_input_channels=2, max_output_channels=1, default_samplerate=44100),
        ]
        self.apis = [dict(name="Windows WASAPI", devices=[0], default_output_device=0),
                     dict(name="ASIO", devices=[1, 2], default_output_device=1)]
        self.sd = Mock()
        self.sd.default.device = [0, 0]
        self.sd.query_hostapis.return_value = self.apis
        self.sd.query_devices.side_effect = lambda device=None: (
            self.devices if device is None else self.devices[device])
        self.sd.AsioSettings.side_effect = lambda channel_selectors: tuple(channel_selectors)
        self.stream = self.sd.Stream.return_value
        self.stream.samplerate = 48000
        self.stream.latency = (64 / 48000, 64 / 48000)
        replace = patch.object(rvc_engine, "sd", self.sd)
        replace.start()
        self.addCleanup(replace.stop)
        with patch.object(rvc_engine, "Config", return_value=SimpleNamespace(device="cpu")):
            self.eng = VoiceEngine()
        self.eng.cfg.sg_hostapi = "ASIO"
        self.eng.update_devices("ASIO", reinit=False)
        self.eng.set_devices("Studio", "Studio")

    def test_selector_checks_match_duplex_stream(self):
        e = self.eng
        values = dict(vars(e.cfg), pth_path="model.pth", sr_model=False, sr_device=True,
                      crossfade_length=.04, pm=False, rmvpe=True, fcpe=False,
                      asio_input_channel=3, asio_output_channel=6, asio_output_stereo=True)
        self.assertTrue(e.set_values(values))
        self.assertEqual(e.get_device_samplerate(), 48000)
        self.assertEqual(e._pick_channels_for_sr(48000), (1, 2))
        _, channels = e._open_audio_stream(48000, 480)
        self.assertEqual(channels, (1, 2))
        opts = self.sd.Stream.call_args.kwargs
        self.assertEqual(opts["device"], (1, 1))
        self.assertEqual(opts["blocksize"], 0)
        self.assertEqual(opts["extra_settings"], ((3,), (6, 7)))
        for side, check in enumerate((self.sd.check_input_settings, self.sd.check_output_settings)):
            check.assert_called_once_with(device=1, channels=channels[side], samplerate=48000,
                                         dtype="float32", extra_settings=opts["extra_settings"][side])
            self.assertIs(check.call_args.kwargs["extra_settings"], opts["extra_settings"][side])
        self.assertEqual(self.sd.default.device, [0, 0])

    def test_wasapi_after_asio_keeps_original_negotiation(self):
        e = self.eng
        self.assertEqual(e._pick_channels_for_sr(48000), (1, 2))
        e.cfg.sg_hostapi = "Windows WASAPI"
        e.update_devices("Windows WASAPI", reinit=False)
        e.set_devices("Headphones", "Headphones")
        self.assertEqual(e.get_device_samplerate(), 44100)
        wasapi = object()
        self.assertEqual(e._pick_channels_for_sr(44100, wasapi), (2, 2))
        _, channels = e._open_audio_stream(44100, 441, wasapi)
        opts = self.sd.Stream.call_args.kwargs
        self.assertEqual(channels, (2, 2))
        self.assertEqual(opts["blocksize"], 441)
        self.assertIs(opts["extra_settings"], wasapi)
        self.assertIsNone(e._asio_stream_settings)

    def test_mono_output_and_device_defaults(self):
        e = self.eng
        self.assertEqual(e.get_device_channels(), (1, 2))
        e.set_devices("Other", "Other")
        self.assertEqual(e.get_device_channels(), (1, 1))
        self.assertEqual(e._asio_options(44100)["extra_settings"], ((0,), (0,)))
        e.cfg.asio_output_stereo = False
        e.cfg.asio_output_channel = 7
        e.set_devices("Studio", "Studio")
        self.assertEqual(e._asio_options(48000)["extra_settings"], ((0,), (7,)))

    def test_refuse_missing_ambiguous_or_invalid_channels(self):
        e = self.eng
        for pair in (("Studio", "Other"), ("Stu", "Stu"), ("Headphones", "Headphones"), ("", "")):
            with self.assertRaisesRegex(ValueError, "ASIO"):
                e.set_devices(*pair)
        for i, o in ((-1, 0), (4, 0), (0, -1), (0, 7), (.1, 0), (0, True)):
            e.cfg.asio_input_channel, e.cfg.asio_output_channel = i, o
            with self.assertRaisesRegex(ValueError, "ASIO"):
                e.set_devices("Studio", "Studio")
        e.cfg.asio_input_channel = e.cfg.asio_output_channel = 0
        self.devices[1]["max_output_channels"] = 0
        with self.assertRaisesRegex(ValueError, "全双工"):
            e.set_devices("Studio", "Studio")
        self.devices[2]["name"] = "Studio"
        with self.assertRaisesRegex(ValueError, "重名"):
            e.set_devices("Studio", "Studio")
        self.apis.pop()
        with self.assertRaisesRegex(ValueError, "ASIO"):
            e.update_devices("ASIO", reinit=False)
        self.sd.AsioSettings.assert_not_called()
        self.sd.Stream.assert_not_called()

    def test_asio_skips_rates_with_fractional_10ms_frames(self):
        self.eng._open_asio_for_rates(22050, 11025)
        self.sd.Stream.assert_called_once()
        self.assertEqual(self.sd.Stream.call_args.kwargs["samplerate"], 48000)

    def test_asio_accepts_probe_but_requires_different_stream_rate(self):
        e = self.eng
        self.sd.Stream.side_effect = [RuntimeError("Invalid sample rate", -9997), self.stream]
        stream, channels = e._open_asio_for_rates(44100, 44100)
        self.assertIs(stream, self.stream)
        self.assertEqual(channels, (1, 2))
        attempts = [c.kwargs for c in self.sd.Stream.call_args_list]
        self.assertEqual([c["samplerate"] for c in attempts], [44100, 48000])
        self.assertEqual(attempts[0]["device"], attempts[1]["device"])
        self.assertEqual(attempts[0]["extra_settings"], attempts[1]["extra_settings"])
        self.sd.Stream.reset_mock()
        self.sd.Stream.side_effect = RuntimeError("busy", -9985)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            e._open_asio_for_rates(44100, 44100)
        self.sd.Stream.assert_called_once()

    def test_bad_samplerate_and_exclusive_driver_no_fallback(self):
        e = self.eng
        self.devices[1]["default_samplerate"] = 0
        with self.assertRaisesRegex(ValueError, "采样率"):
            e.get_device_samplerate()
        self.devices[1]["default_samplerate"] = 48000
        with self.assertRaisesRegex(ValueError, "采样率"):
            e._open_audio_stream(float("nan"), 480)
        self.sd.check_output_settings.side_effect = ValueError("unsupported")
        self.assertIsNone(e._pick_channels_for_sr(40000))
        with self.assertRaisesRegex(ValueError, "采样率"):
            e._open_audio_stream(40000, 400)
        self.sd.Stream.assert_not_called()
        self.sd.check_output_settings.side_effect = None
        self.sd.Stream.side_effect = RuntimeError("busy")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            e._open_audio_stream(48000, 480)
        self.sd.Stream.assert_called_once()
        self.sd.Stream.side_effect = None
        self.stream.samplerate = 44100
        with self.assertRaisesRegex(RuntimeError, "采样率"):
            e._open_audio_stream(48000, 480)
        self.stream.close.assert_called_once()

    def test_no_asio_monitor_or_audition_stream(self):
        for pref in ("", "Other", "Studio", "Headphones"):
            self.assertEqual(self.eng.resolve_monitor_candidates(pref, "ASIO", "Studio"),
                             [(0, "Headphones", 44100, "Windows WASAPI")])
        self.devices[0]["max_output_channels"] = 0
        self.assertFalse(self.eng.start_live_monitor())
        self.assertFalse(self.eng.play_audition(np.ones(480, dtype=np.float32), 48000))
        self.sd.OutputStream.assert_not_called()

    def test_monitor_callback_short_fade_and_gain_reuse_workspace(self):
        from rvc_engine import _AudioRingBuffer
        e = self.eng
        e._mon_ring = _AudioRingBuffer(2048)
        e._running = True
        e.live_monitor_gain = 0.5
        work = e._mon_cb_buf
        e._mon_ring.write(np.full(32, .6, dtype=np.float32))
        out = np.empty((48, 2), dtype=np.float32)
        e._monitor_callback(out, 48, None, None)
        np.testing.assert_allclose(out[:, 0], np.r_[np.full(32, .6), np.linspace(.6, 0, 16)]
                                   * np.linspace(1, .5, 48), atol=1e-6)
        np.testing.assert_array_equal(out[:, 1], out[:, 0])
        e._mon_ring.write(np.full(24, .6, dtype=np.float32))
        e._monitor_callback(out[:24], 24, None, None)
        np.testing.assert_allclose(out[:24, 0], np.linspace(0, .3, 24), atol=1e-6)
        self.assertIs(e._mon_cb_buf, work)

    def test_shared_wasapi_monitor_catches_up_only_during_silent_start(self):
        e = self.eng
        e.cfg.sg_hostapi = "Windows WASAPI"
        e.cfg.samplerate = 44100
        e._running = True
        self.assertTrue(e.start_live_monitor())
        self.addCleanup(e.stop_live_monitor)
        ring = e._mon_ring
        hop = 441
        out = np.empty((hop, 2), np.float32)
        self.assertEqual(ring.available, 3 * hop)
        # 声卡立即消耗两个回调，再等待主输出数帧才继续取数。
        for _ in range(2):
            e._monitor_callback(out, hop, None, None)
            self.assertFalse(out.any())
            self.assertFalse(e._mon_underrun)
        self.assertEqual(ring.available, hop)
        ring.write(np.zeros(4 * hop, np.float32))
        ring.write(np.full(hop, .25, np.float32))
        e._monitor_callback(out, hop, None, None)
        self.assertFalse(out.any())
        self.assertEqual(ring.available, 2 * hop)
        e._monitor_callback(out, hop, None, None)
        e._monitor_callback(out, hop, None, None)
        np.testing.assert_array_equal(out, .25)
        # 无论起音有多弱都不跳过，启动期结束后也不再回收静音。
        first = np.zeros(4 * hop, np.float32)
        first[12] = 1.e-9
        ring.write(first)
        e._monitor_callback(out, hop, None, None)
        np.testing.assert_array_equal(out[:, 0], first[:hop])
        for _ in range(2):
            e._monitor_callback(out, hop, None, None)
        ring.write(np.zeros(5 * hop, np.float32))
        e._monitor_callback(out, hop, None, None)
        self.assertEqual(ring.available, 5 * hop)
        e.stop_live_monitor()
        e.cfg.sg_wasapi_exclusive = True
        self.assertTrue(e.start_live_monitor())
        self.assertEqual(e._mon_ring.available, 2 * hop)
        self.assertEqual(e._mon_start_reads, 0)

    def test_shared_wasapi_monitor_reserves_one_existing_hop_for_early_start_only(self):
        e = self.eng
        e.cfg.sg_hostapi = "Windows WASAPI"
        e.cfg.samplerate = 44100
        e._running = True
        hop = 441
        out = np.empty((hop, 2), np.float32)
        silence = np.zeros(hop, np.float32)
        for age, writes, count in ((.003, 5, 4), (.008, 5, 3), (.003, 7, 4), (.008, 7, 3)):
            with self.subTest(age=age, writes=writes):
                self.assertTrue(e.start_live_monitor())
                try:
                    self.assertIsNone(e._mon_initial_write)
                    with patch("rvc_engine.time.perf_counter", return_value=100.):
                        for _ in range(writes):
                            e._push_live_monitor(silence)
                    ring = e._mon_ring
                    self.assertEqual(ring.available, (8 if writes == 5 else 4) * hop)
                    with patch("rvc_engine.time.perf_counter", return_value=100. + age):
                        for _ in range(3):
                            e._monitor_callback(out, hop, None, None)
                            self.assertFalse(out.any())
                            self.assertFalse(e._mon_underrun)
                    self.assertEqual(ring.available, (count - 3) * hop)
                    if count == 4:
                        e._monitor_callback(out, hop, None, None)
                        self.assertFalse(e._mon_underrun)
                    e._push_live_monitor(np.full(hop, .25, np.float32))
                    e._monitor_callback(out, hop, None, None)
                    self.assertFalse(e._mon_underrun)
                    np.testing.assert_array_equal(out, .25)
                finally:
                    e.stop_live_monitor()

    def test_monitor_44100_to_48000_variable_asio_buffers(self):
        e = self.eng
        e.cfg.samplerate = 44100
        self.devices[0]["default_samplerate"] = 48000
        self.assertTrue(e.start_live_monitor())
        self.addCleanup(e.stop_live_monitor)
        ring = e._mon_ring
        self.assertEqual(ring.available, 960)
        # 主流按硬件缓冲送入，耳返按 10 ms 节拍消费，跨多次环形缓冲回绕。
        sizes = (64, 128, 256, 441, 512, 1024, 2048, 4096, 8192) * 3
        x = np.random.default_rng(7).uniform(-.5, .5, sum(sizes)).astype(np.float32)
        pos = consumed = 0
        parts = []
        for size in sizes:
            e._push_live_monitor(x[pos:pos + size])
            pos += size
            due = pos // 441 * 480 - consumed
            if due:
                part = ring.read_exact(due)
                self.assertIsNotNone(part, "耳返提前丢帧，主回调长度 %d" % size)
                parts.append(part)
                consumed += due
        parts.append(ring.read_all())
        grid = np.arange(0, len(x) * 48000, 44100) / 48000
        expected = np.interp(grid, np.arange(len(x) + 1), np.r_[0., x])
        np.testing.assert_allclose(np.concatenate(parts), np.r_[np.zeros(960), expected], atol=1e-6)

    def test_monitor_trim_preserves_burst_and_small_buffer_latency(self):
        e = self.eng
        e.cfg.samplerate = 44100
        self.devices[0]["default_samplerate"] = 48000
        self.assertTrue(e.start_live_monitor())
        self.addCleanup(e.stop_live_monitor)
        ring = e._mon_ring
        for _ in range(7):
            e._push_live_monitor(np.zeros(441, np.float32))
        self.assertEqual(ring.available, 4320)  # 小缓冲仍在超过 90 ms 后才追帧
        e._push_live_monitor(np.zeros(441, np.float32))
        self.assertEqual(ring.available, 1680)  # 追至 35 ms
        ring.write(np.zeros(1600, np.float32))
        e._push_live_monitor(np.ones(8192, np.float32))
        burst = (8192 * 48000 + 44099) // 44100
        self.assertEqual(ring.available, burst + 960)
        np.testing.assert_array_equal(ring.read_all()[-burst + 2:], 1.)

    def test_output_cushion_legacy_settings_and_bounds(self):
        e = self.eng
        values = dict(vars(e.cfg), pth_path="model.pth", sr_model=False, sr_device=True,
                      crossfade_length=.04, pm=False, rmvpe=True, fcpe=False)
        values.pop("output_cushion_ms")
        values.pop("game_mode")
        for value, expected in ((-2, 0), (None, 0), ("invalid", 0), (float("inf"), 0),
                                (0, 0), (1, 20), ("115", 115), (250, 200)):
            self.assertTrue(e.set_values(dict(values, game_mode=True, output_cushion_ms=value)))
            self.assertEqual(e.cfg.output_cushion_ms, expected)
            self.assertTrue(e.cfg.game_mode)
        self.assertTrue(e.set_values(values))
        self.assertEqual(e.cfg.output_cushion_ms, 0)
        self.assertFalse(e.cfg.game_mode)

    def test_manual_cushion_exceeds_one_block_and_keeps_asio_reserve(self):
        e = self.eng
        for sr in (44100, 48000):
            e.cfg.samplerate = sr
            e.block_frame, e.zc = sr * 8 // 100, sr // 100
            self.stream.samplerate = sr
            self.stream.latency = (4096 / sr, 4096 / sr)
            for game, ms, effective in ((False, 20, 30), (False, 150, 150), (True, 0, 120),
                                        (True, 80, 80), (True, 200, 200)):
                e.cfg.output_cushion_ms, e.cfg.game_mode = ms, game
                e.start_stream()
                try:
                    padding = round(effective * sr / 1000) + 4096 - e.zc
                    self.assertEqual(e._out_cushion, padding)
                    self.assertEqual(e._out_ring.available, e.block_frame + padding)
                    status = e.status()
                    self.assertEqual(status["output_cushion_ms"], effective)
                    self.assertEqual(status["game_mode"], game)
                    self.assertFalse(status["game_gpu_priority"])
                finally:
                    e.stop_stream()

    def test_collect_after_model_load_only_before_stream_and_respect_disabled_gc(self):
        e = self.eng
        e.cfg.samplerate = self.stream.samplerate = 48000
        e.block_frame, e.zc = 2880, 480
        e.rvc_config = SimpleNamespace(device="cpu")
        for mode, model, enabled, expected in (("vc", object(), True, True), ("vc", object(), False, False),
                                               ("vc", None, True, False), ("im", object(), True, False)):
            e.rvc, e.function = model, mode
            events = []
            self.stream.start.side_effect = lambda: events.append("stream")
            with patch("rvc_engine.gc") as collector:
                collector.isenabled.return_value = enabled
                collector.collect.side_effect = lambda generation: events.append(generation)
                e.start_stream()
                try:
                    self.assertEqual(events, [2, "stream"] if expected else ["stream"])
                    collector.disable.assert_not_called()
                    collector.enable.assert_not_called()
                    collector.set_threshold.assert_not_called()
                finally:
                    e.stop_stream()

    def test_hot_model_prepares_content_separately_without_audio_or_pitch_updates(self):
        from rvc_engine import _ModelWarmup
        e = self.eng
        previous = e.rvc = SimpleNamespace(net_g=SimpleNamespace())
        candidate = SimpleNamespace(net_g=SimpleNamespace(), infer=Mock(return_value=torch.ones(12)),
                                    realtime_content=Mock(return_value=torch.ones(1, 2, 3)))
        e._running, e._io_frame = True, 480
        e.input_wav_res = torch.zeros(640)
        e.block_frame_16k, e.lookahead_frame_16k = 960, 960
        e.skip_head, e.return_length, e.naturalness = 200, 12, .64
        job = e._model_warmup = _ModelWarmup(candidate, None)
        steps = job.remaining
        ring = SimpleNamespace(available=480)
        e._advance_model_warmup(ring)
        self.assertEqual(steps, job.remaining)
        candidate.realtime_content.assert_not_called()
        ring.available = 4320
        e._advance_model_warmup(ring)
        candidate.realtime_content.assert_called_once_with(e.input_wav_res, 1.)
        candidate.infer.assert_not_called()
        self.assertEqual(job.remaining, steps - 1)
        self.assertFalse(job.finished.is_set())
        for _ in range(steps - 1):
            e._advance_model_warmup(ring)
        self.assertTrue(job.finished.is_set())
        self.assertEqual(candidate.realtime_content.call_count, 1)
        self.assertEqual(candidate.infer.call_count, steps - 1)
        self.assertIs(e.rvc, previous)
        self.assertEqual(ring.available, 4320)

    def test_hot_content_failure_never_runs_decoder(self):
        from rvc_engine import _ModelWarmup
        e = self.eng
        previous = e.rvc = SimpleNamespace(net_g=SimpleNamespace())
        candidate = SimpleNamespace(net_g=SimpleNamespace(), infer=Mock(),
                                    realtime_content=Mock(side_effect=RuntimeError("content failed")))
        e._running, e._io_frame = True, 480
        e.input_wav_res = torch.zeros(640)
        job = e._model_warmup = _ModelWarmup(candidate, None)
        e._advance_model_warmup(SimpleNamespace(available=4320))
        self.assertIsInstance(job.error, RuntimeError)
        self.assertTrue(job.finished.is_set())
        candidate.infer.assert_not_called()
        self.assertIsNone(e._model_warmup)
        self.assertIs(e.rvc, previous)
        self.assertTrue(e._running)

    def test_hot_model_only_prepares_when_output_is_ready(self):
        from rvc_engine import _ModelWarmup
        e = self.eng
        previous = e.rvc = SimpleNamespace(net_g=SimpleNamespace())
        candidate = SimpleNamespace(net_g=SimpleNamespace(), infer=Mock(return_value=torch.ones(12)))
        e._running, e._io_frame = True, 480
        e.input_wav_res = torch.zeros(640)
        e.block_frame_16k, e.lookahead_frame_16k = 1280, 800
        e.skip_head, e.return_length = 200, 14
        e.naturalness = 0.70
        job = e._model_warmup = _ModelWarmup(candidate, None)
        ring = _AudioRingBuffer(9600)
        ring.write(np.zeros(480, np.float32))
        e._advance_model_warmup(ring)
        candidate.infer.assert_not_called()
        ring.write(np.ones(3840, np.float32))
        steps = job.remaining
        for i in range(steps):
            self.assertFalse(job.finished.is_set())
            e._advance_model_warmup(ring)
            self.assertEqual(candidate.infer.call_count, i + 1)
        self.assertTrue(job.finished.is_set())
        self.assertIsNone(e._model_warmup)
        self.assertIsNone(job.error)
        self.assertIs(e.rvc, previous)
        self.assertEqual(ring.available, 4320)
        np.testing.assert_array_equal(ring.read_exact(4320)[480:], np.ones(3840))

    def test_bad_hot_model_preserves_current_stream(self):
        from rvc_engine import _ModelWarmup
        e = self.eng
        current = e.rvc = SimpleNamespace(net_g=SimpleNamespace())
        candidate = SimpleNamespace(net_g=SimpleNamespace(), infer=Mock(side_effect=ValueError("bad weights")))
        e._running = True
        e.input_wav_res = torch.zeros(640)
        e.block_frame_16k, e.lookahead_frame_16k = 1280, 800
        e.skip_head, e.return_length = 200, 14
        job = e._model_warmup = _ModelWarmup(candidate, None)
        e._advance_model_warmup(SimpleNamespace(available=4800))
        self.assertIsInstance(job.error, ValueError)
        self.assertTrue(job.finished.is_set())
        self.assertIsNone(e._model_warmup)
        self.assertIs(e.rvc, current)
        self.assertTrue(e._running)
        self.assertFalse(e._faulted)

    def test_dialogue_wake_only_extends_after_a_real_auto_buffer_gap(self):
        e = self.eng
        e.cfg.samplerate = 48000
        e.set_function("vc")
        from tools.fast_rtrvc import FastRVC
        e.rvc = FastRVC.__new__(FastRVC)
        e.rvc.realtime_profile = object()
        e.rvc.f0_up_key, e.rvc.naturalness, e.rvc.index_rate = 14., .64, 0.
        e._io_frame, e.block_frame = 480, 2880
        x = np.linspace(.03, .15, e.block_frame, dtype=np.float32)
        def process(data):
            e._running = False
            e._silence_window_zeroed = False
            e._raw_path = None
            return data
        e._process_block = process
        e.cfg.block_time = e.block_frame / e.cfg.samplerate
        for spoken, game, manual, state, elapsed, missing, expected in [
            (True, False, 0, "quiet", .3, 25, 30), (True, False, 0, "im", .4, 35, 40),
            (True, False, 0, "quiet", .8, 75, 48), (True, False, 0, "quiet", .3, 0, 5),
            (True, False, 0, "quiet", .07, 1, 5), (True, False, 0, "hot", .3, 25, 5),
            (False, False, 0, "quiet", .3, 25, 5), (True, True, 0, "quiet", .3, 25, 5),
            (True, False, 50, "quiet", .3, 25, 5),
        ]:
            e.rvc.naturalness = .64 if spoken else 0.
            e.cfg.game_mode, e.cfg.output_cushion_ms = game, manual
            e._out_cushion = 5 * e._io_frame
            e._running, e._silence_window_zeroed = True, state == "quiet"
            e._raw_path = object() if state == "im" else None
            e._in_ring = _AudioRingBuffer(4 * e.cfg.samplerate)
            e._out_ring = _AudioRingBuffer(4 * e.cfg.samplerate)
            e._in_ring.write(x)
            e._out_ring.read_playback_into(np.empty(missing * e._io_frame, np.float32))
            with patch("rvc_engine.time.perf_counter", side_effect=[1., 1. + elapsed]):
                e._run_blocks()
            self.assertEqual(e._out_cushion, expected * e._io_frame)
            np.testing.assert_array_equal(e._out_ring.read_all(), x)

    def test_manual_cushion_is_not_reclaimed_during_silence(self):
        e = self.eng
        e.cfg.samplerate = 48000
        e.cfg.output_cushion_ms = 150
        e._io_frame, e.block_frame, e._out_cushion = 480, 3840, 7200
        e.rvc = object()
        e._running = True
        e._zero_block = np.zeros(e.block_frame, np.float32)
        e._in_ring = Mock()
        e._out_ring = _AudioRingBuffer(4 * e.cfg.samplerate)
        e._out_ring.write(np.zeros(e.block_frame + e._out_cushion, np.float32))
        def consume(n, *, with_epoch):
            self.assertTrue(with_epoch)
            self.assertEqual(e._out_ring.available, 3840 + 7200)
            e._out_ring.read_exact(n)
            if e._in_ring.read_exact.call_count == 100:
                e._running = False
            return e._zero_block, 0
        e._in_ring.read_exact.side_effect = consume
        e._process_block = lambda x: x
        e._run_blocks()
        self.assertEqual(e._out_cushion, 7200)

    def test_game_reserve_only_adjusts_quiet_audio_and_respects_bounds(self):
        from collections import deque
        sr, hop = 48000, 480
        adjust = VoiceEngine._quiet_reserve_delta
        for block in (2 * hop, 8 * hop, 25 * hop):
            quiet = np.zeros(block, np.float32)
            def delta(signal, duration, room, costs):
                return adjust(signal, deque([room * hop] * 2, maxlen=2), duration * hop,
                              hop, sr, block, costs, game_mode=True)
            busy = [17 * hop, 18 * hop]
            self.assertEqual(delta(quiet, 12, 1, busy), min(block, 4 * hop))
            self.assertEqual(delta(quiet + .001, 12, 1, busy), 0)
            self.assertEqual(delta(quiet, 20, 0, busy), 0)
            self.assertEqual(delta(quiet, 17, 8, []), -hop)
            self.assertEqual(delta(quiet, 12, 8, []), 0)
            self.assertEqual(delta(quiet, 19, 0, busy), hop)

    def test_worker_uses_pointer_sized_current_thread_handle(self):
        import ctypes
        from ctypes.wintypes import HANDLE
        handle = ctypes.c_void_p(-2).value
        self.eng._running = False
        with patch("rvc_engine.sys.platform", "win32"), patch("ctypes.WinDLL", create=True) as dll:
            kernel = dll.return_value
            kernel.GetCurrentThread.return_value = handle
            self.eng._prepare_worker()
            self.assertIs(kernel.GetCurrentThread.restype, HANDLE)
            self.assertEqual(kernel.SetThreadPriority.argtypes, (HANDLE, ctypes.c_int))
            kernel.SetThreadPriority.assert_called_once_with(handle, 1)

    def test_gpu_priority_only_restores_its_own_change(self):
        from rvc_engine import _WindowsGpuPriority
        for initial, final, changes in ((2, 3, [3, 2]), (3, 3, []), (4, 4, []), (2, 4, [3])):
            priority = _WindowsGpuPriority.__new__(_WindowsGpuPriority)
            priority._previous = None
            priority._read = Mock(side_effect=[initial, final])
            changed = []
            priority._write = changed.append
            priority.enable()
            priority.restore()
            priority.restore()
            self.assertEqual(changed, changes)

    def test_game_worker_priority_cleanup_and_unsupported_driver(self):
        from threading import Event
        e = self.eng
        e.rvc_config.device = "cuda:0"
        e.cfg.game_mode = True
        with patch("rvc_engine.sys.platform", "win32"), patch("rvc_engine._WindowsGpuPriority") as factory:
            e._prepare_worker = Mock(side_effect=RuntimeError("warmup"))
            e._run_blocks = Mock()
            errors, ready = [], Event()
            e._worker_loop(ready, errors)
            self.assertTrue(ready.is_set())
            self.assertEqual(str(errors[0]), "warmup")
            factory.return_value.restore.assert_called_once()
            self.assertFalse(e._game_gpu_priority)
            e._run_blocks.assert_not_called()
            factory.side_effect = OSError("unsupported")
            e._prepare_worker = Mock()
            errors, ready = [], Event()
            e._worker_loop(ready, errors)
            self.assertTrue(ready.is_set())
            self.assertFalse(errors)
            e._run_blocks.assert_called_once()
            self.assertFalse(e._game_gpu_priority)
            factory.reset_mock()
            e.cfg.game_mode = False
            e._worker_loop(Event(), [])
            factory.assert_not_called()

    def _cpu_audio(self, sr, block_ms=40, fade_ms=40):
        e = self.eng
        e.cfg.samplerate = sr
        e.cfg.extra_time = .12
        e.cfg.block_time = block_ms / 1000.
        e.cfg.crossfade_time = fade_ms / 1000.
        e.rvc = SimpleNamespace(tgt_sr=sr, reset_speech_history=Mock(),
                                cache_pitch=torch.zeros(40), cache_pitchf=torch.zeros(40))
        e.ai_denoiser = Mock()
        e.prewarm_cuda_graph = Mock()
        e._prepare_processing()
        e._io_frame = e.zc
        e._out_cushion = e.zc
        e._in_ring, e._out_ring = _AudioRingBuffer(sr), _AudioRingBuffer(sr)
        e._running = True
        return e

    def test_unmute_discards_partial_input_queued_output_and_late_preview(self):
        e = self._cpu_audio(48000)
        e.set_muted(True)
        e._mute_gain = 0.0
        e.start_audition(1.)
        private = np.full(e.block_frame, .25, np.float32)
        e._out_ring.write_and_trim(private, 8000, 4000, preview=private)
        e._in_ring.write(private)
        in_flight, old_epoch = e._in_ring.read_exact(e.block_frame, with_epoch=True)
        out = np.empty(e.zc, np.float32)
        e.audio_callback(private[:e.zc], out, e.zc, None, None)
        self.assertFalse(out.any())
        recorded, _ = e.stop_audition()
        np.testing.assert_array_equal(recorded, private[:e.zc])
        e.set_muted(False)
        new = np.full(e.zc, -.1, np.float32)
        e.audio_callback(private[:e.zc], out, e.zc, None, None)  # 跨越解除按键的硬件帧
        self.assertFalse(out.any())
        self.assertFalse(e._faulted)
        self.assertEqual(e._in_ring.available, e.zc)
        self.assertFalse(e._in_ring.read_exact(e.zc).any())
        e.audio_callback(new, out, e.zc, None, None)
        self.assertFalse(out.any())
        np.testing.assert_array_equal(e._in_ring.read_exact(e.zc), new)
        e._out_ring.write_and_trim(in_flight, 8000, 4000, preview=private, epoch=old_epoch)
        self.assertEqual(e._out_ring.available, e.block_frame - e.zc)
        probe = np.empty(2 * e.block_frame, np.float32)
        self.assertEqual(e._out_ring.read_playback_into(probe), (e.block_frame - e.zc, 0))
        self.assertFalse(probe.any())
        e._out_ring.write_and_trim(new, 8000, 4000, epoch=e._capture_epoch)
        np.testing.assert_array_equal(e._out_ring.read_exact(e.zc), new)

    def test_worker_resets_private_dsp_before_first_unmuted_block(self):
        e = self._cpu_audio(48000)
        e.set_function("im")
        e._process_block(np.full(e.block_frame, .25, np.float32))
        self.assertIsNotNone(e._raw_path)
        for tensor in (e.input_wav, e.input_wav_res, e.input_wav_denoise, e.sola_buffer,
                       e.output_buffer, e.nr_buffer, e.rvc.cache_pitch, e.rvc.cache_pitchf):
            tensor.fill_(1)
        e._mute_gain = 0.0
        e.set_muted(False)
        x = np.zeros(e.block_frame, np.float32)
        e.audio_callback(x, x.copy(), len(x), None, None)
        process = e._process_block
        def one_block(data):
            e._running = False
            return process(data)
        e._process_block = one_block
        with patch.object(e.fx_rack, "reset", wraps=e.fx_rack.reset) as reset:
            e._run_blocks()
            reset.assert_called_once()
        self.assertFalse(e._faulted)
        self.assertFalse(e._out_ring.read_all().any())
        for tensor in (e.input_wav, e.input_wav_res, e.input_wav_denoise, e.sola_buffer,
                       e.output_buffer, e.nr_buffer, e.rvc.cache_pitch, e.rvc.cache_pitchf):
            self.assertFalse(tensor.any())

    def test_raw_passthrough_and_rebuilt_history_match_blockwise_reference(self):
        # 对照原有整窗移位、重采样和拼接。覆盖跨环、淡化窗比块长及 44.1 kHz。
        rng = np.random.default_rng(8679)
        for sr, ms, fade, count in [(16000, 80, 0, 1), (44100, 20, 40, 21),
                                     (48000, 100, 40, 2), (96000, 60, 10, 12)]:
            with self.subTest(sr=sr, ms=ms, fade=fade):
                e = self._cpu_audio(sr, ms, fade)
                e.set_function("im")
                # 单独隔离前置处理，后置沿用真实的高通、增益和限幅器。
                e._apply_input_hpf = e._apply_chest_deboom = lambda x: x
                e._apply_noise_gate = e._apply_input_agc = lambda x, _: x
                e.output_gain = 1.2
                ref = VoiceEngine.__new__(VoiceEngine)
                ref.cfg = e.cfg
                b, h, w = e.block_frame, e.block_frame_16k, e.sola_buffer_frame
                for data in (e.input_wav, e.input_wav_res, e.sola_buffer):
                    data.copy_(torch.from_numpy(rng.normal(0, .1, data.shape).astype(np.float32)))
                raw, res, overlap = (t.clone() for t in (e.input_wav, e.input_wav_res, e.sola_buffer))
                resampler = e.resampler
                e.resampler = Mock(wraps=resampler)
                for _ in range(count):
                    x = rng.normal(0, .35, b).astype(np.float32)
                    raw = torch.cat((raw[b:], torch.from_numpy(x)))
                    res[:-h] = res[h:].clone()
                    res[-h-160:] = resampler(raw[-b-2*e.zc:])[160:]
                    segment = raw[-b-w:].clone()
                    segment[:w] *= e.fade_in_window
                    segment[:w] += overlap * e.fade_out_window
                    overlap = segment[b:].clone()
                    expected = ref._apply_limiter(ref._apply_dc_block(segment[:b].numpy()) * e.output_gain)
                    np.testing.assert_array_equal(e._process_block(x), np.clip(expected, -.99, .99))
                e.resampler.assert_not_called()
                e._raw_path.restore(e)
                e.resampler.assert_called_once()
                torch.testing.assert_close(e.input_wav, raw, atol=0, rtol=0)
                torch.testing.assert_close(e.sola_buffer, overlap, atol=0, rtol=0)
                torch.testing.assert_close(e.input_wav_res, res, atol=1e-6, rtol=1e-5)

    def test_diagnostic_snapshot_is_bounded_detached_and_session_scoped(self):
        e = self.eng
        e._running = True
        try:
            with patch("rvc_engine.time.perf_counter", return_value=1.0):
                for _ in range(605):
                    e._record_block_time(.97, 13.)
            old = e.status()
            self.assertEqual(old["blocks_seen"], 605)
            self.assertEqual(len(old["recent_block_ms"]), 600)
            self.assertNotIn("recent_block_ms", e.stats_snapshot())
            old["recent_block_ms"].clear()
            self.assertEqual(e.stats_snapshot()["cb_p99_ms"], 30.)
            e.reset_stats()
            new = e.status()
            self.assertNotEqual(new["stats_epoch"], old["stats_epoch"])
            self.assertEqual(new["blocks_seen"], 0)
            self.assertEqual(new["recent_block_ms"], [])
        finally:
            e._running = False

    def test_hardware_and_output_ring_underflows_are_distinguishable(self):
        e = self.eng
        e.cfg.samplerate = 48000
        e.block_frame, e.zc = 4800, 480
        e.start_stream()
        try:
            x = np.zeros((480, 1), np.float32)
            out = np.empty_like(x)
            e.audio_callback(x, out, 480, None, SimpleNamespace(output_underflow=True))
            self.assertEqual(e.stats_snapshot()["output_underruns"], 0)
            e._out_ring.clear()
            for _ in range(3):
                e.audio_callback(x, out, 480, None, None)
            self.assertEqual(e.stats_snapshot()["underflows"], 2)
            self.assertEqual(e.stats_snapshot()["output_underruns"], 1)
            e.reset_stats()
            self.assertEqual(e.stats_snapshot()["output_underruns"], 0)
        finally:
            e.stop_stream()

    def test_variable_hardware_callbacks_and_large_buffer_reserve(self):
        e = self.eng
        e.cfg.samplerate = 48000
        e.block_frame, e.zc = 4800, 480
        e._prime_worker = lambda: 1680
        e._process_block = lambda chunk: chunk
        for size in (64, 4096):
            self.stream.latency = (size / 48000, size / 48000)
            e.start_stream()
            try:
                self.assertEqual(e._out_cushion, 1680 + max(0, size - 480))
                buffers = (e._cb_in_buf, e._cb_out_buf)
                for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
                    e._out_ring.clear()
                    x = np.full((n, 1), .2, np.float32)
                    out = np.empty((n, 2), np.float32)
                    e._out_ring.write(x[:, 0])
                    e.audio_callback(x, out, n, None, None)
                    np.testing.assert_array_equal(out[:, 0], x[:, 0])
                    np.testing.assert_array_equal(out[:, 1], x[:, 0])
                    self.assertIs(e._cb_in_buf, buffers[0])
                    self.assertIs(e._cb_out_buf, buffers[1])
                self.assertFalse(e._faulted)
                self.assertEqual(e.stat_underflows, 0)
            finally:
                e.stop_stream()


class TestEngineAndCuda(unittest.TestCase):
    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_realtime_follows_existing_controls_and_falls_back_for_unsupported_models(self):
        from tools.fast_rtrvc import FastRVC
        from tools.voice_profile import SharedProfile
        e = VoiceEngine.__new__(VoiceEngine)
        e._log = Mock()
        e.cfg = SimpleNamespace(linked_speech=True, lookahead_time=.06)
        e.singing_c_enabled = False
        def switch(profile):
            rvc = FastRVC.__new__(FastRVC)
            rvc.speech_profile = profile
            rvc.f0_up_key, rvc.naturalness, rvc.index_rate = 14., .64, 0.
            e._setup_realtime_speech(rvc)
            e.rvc = rvc
            return rvc
        profile = SharedProfile({}, {})
        a = switch(profile)
        self.assertIs(a.speech_profile, profile)
        self.assertIs(FastRVC.active_speech_profile(a), a.realtime_profile)
        self.assertTrue(a.linked_speech)
        self.assertEqual(e._startup_lookahead(), .02)
        self.assertEqual(e.cfg.lookahead_time, .06)
        e.cfg.lookahead_time = .01
        self.assertEqual(e._startup_lookahead(), .01)
        e.cfg.lookahead_time = .06
        a.index_rate = .3
        self.assertIsNone(FastRVC.active_speech_profile(a))
        b = switch(None)
        self.assertIsNone(FastRVC.active_speech_profile(b))
        self.assertEqual(e._startup_lookahead(), .06)
        e.singing_c_enabled = True
        self.assertIs(FastRVC.active_speech_profile(switch(profile)), profile)
        e.singing_c_enabled = False
        a = switch(profile)
        a.naturalness = 0.
        self.assertIs(a.active_speech_profile(), profile)
        self.assertEqual(e._startup_lookahead(), .06)
        a.naturalness, a.f0_up_key = .64, 0.
        self.assertIs(a.active_speech_profile(), profile)
        self.assertEqual(e._startup_lookahead(), .06)
        a.f0_up_key = 14.
        self.assertIs(a.active_speech_profile(), a.realtime_profile)
        self.assertEqual(e._startup_lookahead(), .02)
        e.cfg.block_time = .12
        self.assertEqual(e._startup_lookahead(), .06)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_continuous_pitch_uses_identical_cleanup_without_quantizing_twice(self):
        from tools.fast_rtrvc import FastRVC
        rvc = FastRVC.__new__(FastRVC)
        rvc.device = "cpu"
        rvc.preserve_unvoiced = True
        rvc.f0_smooth = True
        hz = np.array([0., 192., 202., 198., 198., 205., 192., 196., 0.], np.float32)
        alternative = hz.copy()
        alternative[4] *= 2.
        rvc.speech_profile = SimpleNamespace(continuous=lambda *args: alternative)
        expected = rvc.get_f0_post(alternative)[1]
        coarse = rvc.get_f0_post(hz)[0]
        with patch.object(rvc, "get_f0_post", wraps=rvc.get_f0_post) as quantize:
            q, f = rvc._finalize_f0(hz.copy(), 0.)
        self.assertEqual(quantize.call_count, 1)
        self.assertTrue(torch.equal(q, coarse))
        self.assertTrue(torch.equal(f, expected))

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_output_preview_recovers_short_gaps_without_repeating_audio(self):
        # 覆盖半个回调和连续两次借用，经过环尾后也要逐样本与无抖动时一致。
        frames = np.arange(1920 * 4, dtype=np.float32)
        rb = _AudioRingBuffer(2400)
        for i, missing in enumerate((240, 960, 0)):
            start = i * 1920
            end = start + 1920
            rb.write_and_trim(frames[start:end], 2300, 1920, preview=frames[end:end+1024])
            before = (240, 960, 0)[i-1] if i else 0
            self.assertEqual(rb.available, 1920 - before)
            out = np.empty(1920 - before + missing, np.float32)
            covered = 0
            for pos in range(0, out.size, 480):
                block = out[pos:pos+480]
                got, borrowed = rb.read_playback_into(block)
                self.assertEqual(got, block.size)
                covered += borrowed
            self.assertEqual(covered, missing)
            np.testing.assert_array_equal(out, frames[start+before:end+missing])
            self.assertEqual(rb.available, 0)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_output_preview_exhaustion_clear_and_crossfade(self):
        rb = _AudioRingBuffer(4096)
        block = np.zeros(1920, np.float32)
        tail = np.full(1024, .25, np.float32)
        rb.write_and_trim(block, 3600, 1920, preview=tail)
        out = np.empty(3000, np.float32)
        self.assertEqual(rb.read_playback_into(out), (2880, 960))
        np.testing.assert_array_equal(out[1920:2880], tail[:960])
        self.assertFalse(out[2880:].any())
        self.assertEqual(rb.read_playback_into(out), (0, 0))
        rb.write_and_trim(block, 3600, 1920, preview=tail)
        self.assertEqual(rb.available, 960)
        self.assertEqual(rb.read_playback_into(out[:960]), (960, 0))
        self.assertEqual(out[0], .25)
        self.assertTrue(np.all(np.diff(out[:64]) <= 0.))
        self.assertFalse(out[63:960].any())
        self.assertFalse(block.any())
        rb.clear()
        self.assertEqual(rb.read_playback_into(out), (0, 0))
        rb.clear()
        rb.write_and_trim(block, 3600, 1920, preview=tail)
        rb.write(block[:480])
        self.assertEqual(rb.read_playback_into(out), (2400, 0))

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_recover_only_silence_after_starvation(self):
        rb = _AudioRingBuffer(4096)
        out = np.empty(480, np.float32)
        data = np.full(1920, 1e-8, np.float32)
        for onset, expected in ((600, 1440), (521, 1920), (50, 1920)):
            rb.clear()
            self.assertEqual(rb.read_playback_into(out), (0, 0))
            block = data.copy()
            block[onset] = .001
            rb.write_and_trim(block, 3000, 1920)
            self.assertEqual(rb.available, expected)
            self.assertEqual(rb.read_exact(expected).max(), block.max())
        # 耳返读空不触发主输出的补偿。
        self.assertEqual(rb.read_into(out), 0)
        rb.write_and_trim(data, 3000, 1920)
        self.assertEqual(rb.available, 1920)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_sola_window_stats_preserve_all_candidates(self):
        # 包含 44.1 / 48 kHz 常用配置、短窗和需要分批的 96 kHz 长窗。
        generator = torch.Generator().manual_seed(132)
        for width, search in ((160, 320), (1764, 882), (1920, 960), (3840, 1920)):
            with self.subTest(width=width, search=search):
                x = torch.randn(width + search + 3, generator=generator)[3:] * .04
                ref = x[search:search + width].clone()
                corr, power = VoiceEngine._sola_window_stats(x, ref)
                expected = np.correlate(x.numpy().astype(np.float64), ref.numpy(), mode="valid")
                energy = np.correlate(x.numpy().astype(np.float64) ** 2, np.ones(width), mode="valid")
                np.testing.assert_allclose(corr.numpy(), expected, atol=2e-7, rtol=1e-5)
                np.testing.assert_allclose(power.numpy(), energy, atol=1e-9, rtol=1e-5)
                self.assertEqual(corr.argmax().item(), search)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_sola_window_stats_keep_quiet_tail_after_loud_onset(self):
        x = torch.zeros(2880)
        x[0], x[970] = 1., 1e-5
        previous = torch.zeros(1920)
        previous[10] = 1e-5
        corr, power = VoiceEngine._sola_window_stats(x, previous)
        self.assertGreater(float(corr[-1]), 0.)
        self.assertAlmostEqual(float(power[-1]), 1e-10, delta=1e-15)
        self.assertEqual(float(corr[0]), 0.)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_sola_alignment_matches_reference(self):
        eng = VoiceEngine.__new__(VoiceEngine)
        eng.cfg = SimpleNamespace(samplerate=48000)
        eng.sola_search_frame, eng.sola_buffer_frame = 960, 1920
        eng.input_wav_res = torch.empty(160 * 16)
        eng.skip_head, eng.zc = 3, 480
        gen = torch.Generator().manual_seed(51)
        for offset, pitch, scale in ((0, 0., .04), (473, 210., .04), (960, 65., .04), (10, 0., 0.)):
            wav = torch.randn(2880, generator=gen) * scale
            for device in ("cpu", "cuda"):
                eng.sola_buffer = wav[offset:offset + 1920].clone().to(device)
                eng.sola_den_kernel = torch.ones(1, 1, 1920, device=device)
                eng.rvc = SimpleNamespace(if_f0=1, cache_pitchf=torch.full((16,), pitch, device=device))
                eng._sola_idx = None
                eng._sola_prev_offset = offset
                result = eng._compute_sola_offset(wav.to(device))
                self.assertEqual(result, offset if scale else 480)
                self.assertEqual(eng._sola_prev_offset, result)

    def test_legacy_hubert_weight_norm_conversion(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from types import SimpleNamespace
        from tools.fast_rtrvc import _restore_legacy_hubert_norm

        conv = SimpleNamespace(weight_g=torch.zeros(1), weight_v=torch.zeros(2, 2))
        model = SimpleNamespace(encoder=SimpleNamespace(pos_conv_embed=SimpleNamespace(conv=conv)))
        prefix = "encoder.pos_conv_embed.conv.parametrizations.weight.original"
        state = {prefix + "0": torch.ones(1), prefix + "1": torch.eye(2)}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "pytorch_model.bin")
            torch.save(state, path)
            _restore_legacy_hubert_norm(model, folder)
            torch.testing.assert_close(conv.weight_g, state[prefix + "0"])
            torch.testing.assert_close(conv.weight_v, state[prefix + "1"])
            state[prefix + "0"] = torch.zeros(1)
            state[prefix + "1"] = torch.zeros(3)
            torch.save(state, path)
            with self.assertRaises(RuntimeError):
                _restore_legacy_hubert_norm(model, folder)
            torch.testing.assert_close(conv.weight_g, torch.ones(1))
            _restore_legacy_hubert_norm(SimpleNamespace(), folder)

    def test_process_block_disables_grad_and_restores_caller_on_error(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        eng = VoiceEngine.__new__(VoiceEngine)
        observed = []

        def probe(_):
            observed.append(torch.is_grad_enabled())
            raise RuntimeError("stop after checking grad mode")

        eng._apply_input_hpf = probe
        with torch.enable_grad():
            with self.assertRaisesRegex(RuntimeError, "stop after checking grad mode"):
                eng._process_block(np.zeros(480, dtype=np.float32))
            self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(observed, [False])

    def test_singing_history_only_extends_left_context(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        eng = VoiceEngine.__new__(VoiceEngine)
        eng.cfg = SimpleNamespace(extra_time=2., block_time=.1, lookahead_time=.03)
        eng.rvc_config = SimpleNamespace(device="cuda:0")
        eng._singing_tone = None
        with patch("torch.cuda.get_device_properties") as props:
            props.return_value.total_memory = 12 * 1024 ** 3
            self.assertEqual(eng._history_seconds(), 2.)
            props.assert_not_called()
            eng._singing_tone = Mock()
            self.assertEqual(eng._history_seconds(), 4.)
            self.assertEqual((eng.cfg.extra_time, eng.cfg.block_time, eng.cfg.lookahead_time), (2., .1, .03))
            eng.cfg.extra_time = 5.
            self.assertEqual(eng._history_seconds(), 5.)
            eng.cfg.extra_time, eng.cfg.block_time = 2., .05
            self.assertEqual(eng._history_seconds(), 2.)
            eng.cfg.block_time = .1
            props.return_value.total_memory = 4 * 1024 ** 3
            self.assertEqual(eng._history_seconds(), 2.)
            props.side_effect = RuntimeError("device unavailable")
            self.assertEqual(eng._history_seconds(), 2.)
            eng.rvc_config.device = "cpu"
            self.assertEqual(eng._history_seconds(), 2.)

    def test_clarity_uses_only_aligned_high_band_and_respects_silence(self):
        from tools.fx_rack import SpeechClarity
        rng = np.random.default_rng(79)
        raw = rng.normal(0, .01, 4800).astype(np.float32)
        voice = (.08 * np.sin(2 * np.pi * 210 * np.arange(4800) / 48000)).astype(np.float32)
        silent = np.zeros_like(raw)
        clarity = SpeechClarity(48000, 4800, 3840, False)
        eq = SpeechClarity(48000, 4800, 3840, True)
        # 缓冲尚未到达输入起点时必须只有均衡，随后才有清辅音。
        a = clarity.process(raw, voice, .9)
        b = eq.process(raw, voice, .9)
        np.testing.assert_allclose(a[:3000], b[:3000], atol=1e-7)
        self.assertGreater(np.max(np.abs(a[4100:] - b[4100:])), 1e-4)
        np.testing.assert_array_equal(clarity.process(raw, silent, .9), silent)
        np.testing.assert_array_equal(clarity.process(raw, silent, 0), silent)

    def test_clarity_block_sizes_and_fallback(self):
        from tools.fx_rack import SpeechClarity
        for sr, block, delay, nr, full in (
            (48000, 1440, 1920, False, True), (48000, 3360, 4800, False, True),
            (48000, 4800, 3840, True, False), (48000, 4800, 960, False, False),
            (44100, 4410, 3528, False, False), (40000, 4000, 3200, False, False),
        ):
            dsp = SpeechClarity(sr, block, delay, nr)
            self.assertEqual(dsp.history is not None, full)
            x = np.full(block, .01, np.float32)
            for _ in range(3):
                y = dsp.process(x, x, .9)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, x.dtype)
                self.assertTrue(np.isfinite(y).all())

    def test_speech_gate_recovers_only_adjacent_onset_in_same_block(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        eng = VoiceEngine.__new__(VoiceEngine)
        eng.cfg = SimpleNamespace(threhold=-40)
        eng.zc = 480

        def gated(levels, amount):
            eng._gate_gain = 0.0
            eng._gate_hold = 0
            samples = np.repeat(np.asarray(levels, dtype=np.float32), eng.zc)
            return eng._apply_noise_gate(samples, amount).reshape(-1, eng.zc)

        levels = [.003] * 7 + [.05] * 3
        old, new = gated(levels, 0.), gated(levels, 1.)
        self.assertFalse(old[:7].any())
        self.assertFalse(new[:2].any())
        np.testing.assert_allclose(new[3:7], .003)
        self.assertFalse(gated([.003] * 10, 1.).any())
        self.assertEqual(eng._gate_hold, 0)
        self.assertFalse(gated([.003, 0., 0., .05], 1.)[0].any())
        self.assertEqual(gated([.003, .05], 1.)[0, 0], 0.)

    def test_speech_gate_quiet_room_onset_and_stationary_floor(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        eng = VoiceEngine.__new__(VoiceEngine)
        eng.cfg = SimpleNamespace(threhold=-55)
        eng.zc = 480
        eng._gate_gain = 0.
        bed = np.full(4800, .00055, dtype=np.float32)
        for _ in range(10):
            self.assertFalse(eng._apply_noise_gate(bed, 1.).any())
        blank = np.zeros_like(bed)
        for _ in range(5):
            eng._apply_noise_gate(blank, 1.)
        # 低底噪后的短送气恰好在块首。保留第一采样的连续性并迅速打开。
        burst = bed.copy()
        burst[480:] = 0.
        y = eng._apply_noise_gate(burst, 1.)
        self.assertEqual(y[0], 0.)
        self.assertGreater(y[120], burst[120] * .7)
        self.assertFalse(y[480:].any())
        self.assertEqual(eng._gate_hold, 0)
        for _ in range(6):
            eng._apply_noise_gate(blank, 1.)
        self.assertEqual(eng._gate_gain, 0.)
        self.assertFalse(eng._apply_noise_gate(burst, 0.).any())
        self.assertIsNone(eng._gate_floor)
        eng._apply_slider("threhold", -60)
        self.assertIs(eng._apply_noise_gate(burst, 1.), burst)
        self.assertIsNone(eng._gate_floor)

    def test_speech_agc_preserves_pauses_peaks_and_block_time(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)

        def engine():
            eng = VoiceEngine.__new__(VoiceEngine)
            eng.cfg = SimpleNamespace(samplerate=48000)
            return eng

        a, b = engine(), engine()
        soft = np.full(4800, .025, np.float32)
        a._apply_input_agc(soft, 1.)
        for part in np.split(soft, 2):
            b._apply_input_agc(part, 1.)
        self.assertAlmostEqual(a._speech_rms, b._speech_rms)
        before = (a._speech_rms, a._agc_gain)
        self.assertFalse(a._apply_input_agc(soft * 0., 1.).any())
        self.assertEqual(before, (a._speech_rms, a._agc_gain))
        loud = soft * 30
        limited = a._apply_input_agc(loud, 1.)
        self.assertLess(a._agc_gain, before[1])
        self.assertLessEqual(np.max(np.abs(limited)), .951)
        self.assertTrue(np.all(loud == .75))
        a._apply_input_agc(soft, 0.)
        self.assertIsNone(a._speech_rms)
        # 自然度关闭时保持原有的稳声响应。
        legacy = engine()
        legacy._apply_input_agc(soft, 0.)
        self.assertAlmostEqual(legacy._agc_gain, 1 + .15 * (2.9 - 1))
        self.assertLess(before[1], legacy._agc_gain)

    def test_realtime_content_keeps_feature_grid_and_legacy_paths(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import FastRVC
        rvc = FastRVC.__new__(FastRVC)
        rvc.model, rvc.is_half = object(), False

        def extract(model, source, version, padding_mask):
            self.assertIs(model, rvc.model)
            self.assertIsNone(padding_mask)
            # HuBERT 的卷积感受野 400 点，步长 320 点。
            count = (source.size(1) - 400) // 320 + 1
            return torch.arange(count, dtype=source.dtype).view(1, -1, 1)

        with patch("tools.fast_rtrvc.extract_hubert_features", side_effect=extract) as mock:
            for frames in (18, 19, 218, 219):
                audio = torch.ones(frames * 160)
                rvc.version, rvc.if_f0 = "v2", 1
                content = rvc.realtime_content(audio, 1.)
                source = mock.call_args.args[1].reshape(-1)
                self.assertTrue(torch.equal(source[:audio.numel()], audio))
                self.assertGreater(source.numel(), audio.numel())
                self.assertFalse(source[audio.numel():].any())
                self.assertEqual(content.size(1), (frames + 1) // 2)
                self.assertEqual(content.repeat_interleave(2, 1)[:, :frames].size(1), frames)
                self.assertTrue(torch.all(content[:, 1:] - content[:, :-1] == 1.))
                for version, f0, speech in (("v2", 1, 0.), ("v1", 1, 1.), ("v2", 0, 1.)):
                    rvc.version, rvc.if_f0 = version, f0
                    legacy = rvc.realtime_content(audio, speech)
                    self.assertEqual(mock.call_args.args[1].numel(), audio.numel())
                    self.assertEqual(legacy[0, -1], legacy[0, -2])

    def test_speech_history_keeps_audio_and_pitch_aligned_and_clears_warmup(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import FastRVC
        rvc = FastRVC.__new__(FastRVC)
        rvc.version, rvc.if_f0 = "v2", 1
        rvc.cache_pitch = torch.arange(300)
        rvc.cache_pitchf = rvc.cache_pitch.float() + .5
        rvc._phase_anchor = torch.zeros(1)
        rvc.reset_speech_history()
        audio = torch.zeros(219, 160)
        audio[:80] = torch.arange(1, 81).view(-1, 1) / 100.
        original = audio[:80].clone()
        rvc._speech_history(audio.flatten(), 10, 200, 1.)
        # 模拟滑动窗口原地覆盖，停顿前的远端历史不能被改写或进入待输出区。
        audio[:80].zero_()
        audio[80:] = .02
        wav, (p, f) = rvc._speech_history(audio.flatten(), 10, 200, 1.)
        torch.testing.assert_close(wav.view_as(audio)[:80], original)
        torch.testing.assert_close(wav.view_as(audio)[80:], audio[80:])
        torch.testing.assert_close(p, torch.arange(91, 171))
        torch.testing.assert_close(f, p.float() + .5)
        self.assertFalse(audio[:80].any())
        # 恢复有声时同步推进 10 帧。不能把原窗口之外的历史写回实时基频。
        audio[70:80] = .15
        rvc.cache_pitch.add_(100)
        rvc.cache_pitchf.add_(100)
        wav, (p, f) = rvc._speech_history(audio.flatten(), 10, 200, 1.)
        torch.testing.assert_close(wav.view_as(audio)[:70], original[10:])
        torch.testing.assert_close(wav.view_as(audio)[70:], audio[70:])
        torch.testing.assert_close(p[:70], torch.arange(101, 171))
        torch.testing.assert_close(p[70:], torch.arange(261, 271))
        torch.testing.assert_close(f, p.float() + .5)
        torch.testing.assert_close(rvc.cache_pitch, torch.arange(100, 400))
        wav, _ = rvc._speech_history(torch.zeros_like(wav), 10, 200, 1.)
        self.assertFalse(wav.any())
        rvc._speech_history(audio.flatten(), 10, 200, 1.)
        rvc.reset_flow_noise()
        self.assertIsNone(rvc._speech_prefix)
        for shift, head, speech in ((10, 200, 0.), (10, 100, 1.), (60, 200, 1.)):
            x = audio.flatten()
            unmodified, prefix = rvc._speech_history(x, shift, head, speech)
            self.assertIs(unmodified, x)
            self.assertIsNone(prefix)
            self.assertIsNone(rvc._speech_prefix)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_live_vowel_v1_v2_preserves_pitch_cache_and_exits_on_bypass(self):
        from tools.fast_rtrvc import FastRVC
        r = FastRVC.__new__(FastRVC)
        r.device, r.infer_count, r.if_f0, r.tgt_sr = "cpu", 0, 1, 40000
        r.speech_profile = r._vowel = r._index_bundle = None
        r.protect = .33
        r.f0_conf_gate = r.preserve_unvoiced = False
        r.f0_up_key, r.formant_shift, r.index_rate = 14., 0., 0.
        r.cache_pitch = torch.zeros(512, dtype=torch.long)
        r.cache_pitchf = torch.zeros(512)
        r._noise_ring = torch.zeros(1, 8, 5120)
        r._phase_anchor, r._warp_offset = torch.zeros(1, 1), 0
        r._plen_cache, r.resample_kernel = {}, {}
        r._sid_tensor = torch.tensor([0])
        r._predict_rmvpe = lambda x: (np.ones((64, 1), np.float32), None)
        r.model_rmvpe = SimpleNamespace(decode=lambda *_a, **_k: np.full(64, 350., np.float32))
        r.realtime_content = Mock(return_value=torch.zeros(1, 109, 2))
        t = np.arange(960) / 16000
        dry = (.08 * np.sin(2*np.pi*250*t) + .025 * np.sin(2*np.pi*2250*t)).astype(np.float32)
        wave = torch.ones(218 * 160)
        pitches = []

        def decode(ph, ln, co, ct, sid, head, length, length2, **kw):
            pitches.append((co[0, head].item(), ct[0, head].item(), kw["inverse"] is not None,
                            kw["n_res_override"]))
            return (torch.zeros(1, 1, kw["n_res_override"] * 400),)

        r.net_g = SimpleNamespace(_rvc_can_warp=True, infer=decode)
        for version in ("v1", "v2"):
            r.version = version
            r.reset_speech_history()
            args = (wave, 960, 200, 12, "rmvpe")
            with patch("tools.fast_rtrvc.cuda_graph_warmup_room", return_value=True):
                r.infer(*args, lookahead_16k=960, prewarm_vowels=True)
            self.assertEqual([p[3] for p in pitches[-4:]], [20, 24, 26, 29])
            self.assertIsNone(r._vowel)
            for i in range(22):
                out = r.infer(*args, lookahead_16k=960, vowel_input=(dry, 16000))
                self.assertEqual(out.shape, (4800,))
            self.assertTrue(pitches[-1][2])
            self.assertLess(pitches[-1][0], r.cache_pitch[-18].item())
            self.assertAlmostEqual(pitches[-1][1], 350 * 2 ** (14/12), places=3)
            self.assertEqual(pitches[-1][1], r.cache_pitchf[-18].item())
            self.assertFalse(r.realtime_content.call_args.args[0][:160].any())
            self.assertTrue(torch.all(wave == 1))
            r.infer(*args, lookahead_16k=960)
            self.assertIsNone(r._vowel)
            self.assertFalse(pitches[-1][2])
            r.index_rate = .3
            r.infer(*args, vowel_input=(dry, 16000))
            self.assertIsNone(r._vowel)
            r.index_rate = 0.
            r.formant_shift = 1.
            r.infer(*args, vowel_input=(dry, 16000))
            self.assertIsNone(r._vowel)
            self.assertTrue(pitches[-1][2])
            r.formant_shift = 0.

    def test_rmvpe_split_decode_and_pitch_slider(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import FastRVC
        rvc = FastRVC.__new__(FastRVC)
        rvc.device = "cpu"
        rvc.f0_conf_gate = rvc.f0_smooth = False
        rvc.preserve_unvoiced = True
        rvc.naturalness, rvc._f0_ema_semi = .4, None
        rvc._active_rms_ema = None
        f0 = np.array([0., 0., 180., 190., 205., 220., 235., 240., 0., 0.], np.float32)
        rvc.model_rmvpe = SimpleNamespace(
            device="cpu", extract_mel=lambda x, center: x,
            mel2hidden=lambda mel: torch.ones((1, f0.size, 360)),
            decode=lambda hidden, thred: f0.copy(),
        )
        samples = torch.full((160 * f0.size,), .08)
        pitch, reference = rvc.get_f0_rmvpe(samples, 0.)
        prediction = rvc._predict_rmvpe(samples)
        self.assertEqual(prediction[0].shape, (f0.size, 360))
        np.testing.assert_allclose(prediction[1], .08, atol=1e-6)
        p, actual = rvc._decode_rmvpe(samples, 0., *prediction)
        self.assertTrue(torch.equal(pitch, p))
        torch.testing.assert_close(reference, actual)
        p, shifted = rvc._decode_rmvpe(samples, 3., *prediction, center_rate=.025)
        self.assertTrue(torch.all(p[reference == 0.] == 1))
        torch.testing.assert_close(shifted, reference * 2 ** .25, rtol=1e-5, atol=1e-5)

    def test_speech_onsets_recover_quiet_lead_without_an_extra_encoder_pass(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import FastRVC, _speech_onsets
        r = FastRVC.__new__(FastRVC)
        r.model, r.is_half, r.version, r.if_f0 = object(), False, "v2", 1
        t = torch.arange(32 * 160) / 16000
        lead = .006 * torch.sin(2. * torch.pi * 2400. * t)
        vowel = .12 * torch.sin(2. * torch.pi * 200. * t)
        x = torch.where(t < .10, 0., torch.where(t < .14, lead, vowel))
        original = x.clone()
        for dtype in (torch.float32, torch.float16):
            audio = x[None].to(dtype)
            self.assertTrue(torch.equal(_speech_onsets(audio, 0.), audio))
            y = _speech_onsets(audio, 1.)
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(y.shape, audio.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertGreater(float(y[0, 1600:2200].float().norm() / lead[1600:2200].norm()), 1.1)
            self.assertTrue(torch.equal(y[:, :1200], audio[:, :1200]))
            self.assertTrue(torch.equal(y[:, -1600:], audio[:, -1600:]))
        with patch("tools.fast_rtrvc.extract_hubert_features", return_value=torch.ones(1, 25, 4)) as model:
            r.realtime_content(x, 1.)
            model.assert_called_once()
            actual = model.call_args.args[1]
            self.assertTrue(torch.equal(actual[0, :x.numel()], _speech_onsets(x[None], 1.)[0]))
            self.assertTrue(torch.equal(x, original))
            model.reset_mock()
            r.realtime_content(x, 0.)
            model.assert_called_once()
            self.assertTrue(torch.equal(model.call_args.args[1][0], original))

    def test_aspirate_reduces_only_excess_friction_without_leaking_input(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)

        def signal(sr, base, low, high):
            t = torch.arange(12 * sr // 100) / sr
            return (low * torch.sin(2. * torch.pi * base * t)
                    + high * torch.sin(2. * torch.pi * 3000. * t))

        dry = signal(16000, 200, .04, .04)
        wet = signal(48000, 250, .01, .08)
        keep = signal(16000, 200, .01, .08)
        a = VoiceEngine._speech_detail(dry, wet, 480, 1.)
        b = VoiceEngine._speech_detail(keep, wet, 480, 1.)
        # 取整周期，比较合成基音与送气之比。原声反相不应改变输出。
        def contrast(x):
            spectrum = torch.fft.rfft(x[960:-960]).abs()
            return float(spectrum[240] / spectrum[20])

        self.assertLess(contrast(a), contrast(wet) * .75)
        self.assertGreater(contrast(b), contrast(a) * 1.2)
        self.assertTrue(torch.equal(a, VoiceEngine._speech_detail(-dry, wet, 480, 1.)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_onset_graph_reuses_encoder_cache_and_updates_input(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import FastRVC, _speech_onsets
        self.assertTrue(configure_cuda_graph("cuda:0"))
        r = FastRVC.__new__(FastRVC)
        r.model, r.is_half, r.version, r.if_f0 = SimpleNamespace(), False, "v2", 1
        try:
            with patch("tools.fast_rtrvc.extract_hubert_features", return_value=torch.ones(1, 25, 4)) as model:
                for amount in (1., .08, .46, .83):
                    x = torch.randn(32 * 160, device="cuda") * .02
                    x[1500:2200] *= .12
                    r.realtime_content(x, amount)
                    actual = model.call_args.args[1][0, :x.numel()]
                    torch.testing.assert_close(actual, _speech_onsets(x[None], amount)[0], rtol=.0002, atol=.00002)
                self.assertEqual(model.call_count, 4)
            info = get_cuda_graph_stats(r.model)
            self.assertEqual((info["captures"], info["failures"], info["fallbacks"]), (1, 0, 0))
            self.assertGreaterEqual(info["replays"], 3)
        finally:
            clear_cuda_graph_cache(r.model)

    def test_detail_recovers_short_dips_and_releases_without_retiming(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)

        def shaped(rate, gain):
            t = torch.arange(rate * 12 // 100) / rate
            # 不使用相同的载波，避免把输入与合成音的相位相关当成响度变化。
            wave = torch.cos(2 * torch.pi * (200 if rate == 16000 else 250) * t)
            gate = torch.where((t >= .04) & (t < .08), gain, 1.)
            return .08 * wave * gate

        for dry_gain, wet_gain in ((.32, .13), (.13, .32)):
            dry, wet = shaped(16000, dry_gain), shaped(48000, wet_gain)
            original = wet.clone()
            y = VoiceEngine._speech_detail(dry, wet, 480, 1.)
            self.assertTrue(torch.equal(original, wet))
            self.assertEqual(y.shape, wet.shape)
            self.assertTrue(torch.equal(y.sign(), wet.sign()))
            ratio = y[2400:3360].norm() / wet[2400:3360].norm()
            self.assertTrue(1.1 < ratio < 1.54 if dry_gain > wet_gain else .71 < ratio < .94)
            self.assertLess(abs(float(y[:720].norm() / wet[:720].norm()) - 1.), .06)

    def test_detail_respects_bypass_silence_and_non_integer_five_ms(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        rng = torch.Generator().manual_seed(73)
        for n in (3, 12, 21):
            dry = torch.randn(n * 160, generator=rng) * .05
            before = dry.clone()
            for zc in (160, 240, 320, 400, 441, 480, 960):
                wet = torch.randn(n * zc, generator=rng) * .05
                mute = torch.zeros_like(wet)
                fn = VoiceEngine._speech_detail
                self.assertTrue(torch.equal(fn(dry, wet, zc, 0.), wet))
                self.assertTrue(torch.equal(fn(dry, mute, zc, 1.), mute))
                self.assertTrue(torch.equal(fn(dry * 0., wet, zc, 1.), wet))
                y = fn(dry, wet, zc, 1.)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(y.shape, wet.shape)
                self.assertTrue(torch.equal(dry, before))

    def test_detail_uses_same_inference_interval_without_extra_lookahead(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        e = VoiceEngine.__new__(VoiceEngine)
        e.skip_head, e.return_length, e.zc = 19, 12, 480
        x = torch.randn(160 * 12) * .04
        y = torch.randn(480 * 12) * .04
        e.input_wav_res = torch.cat((torch.ones(19 * 160), x))
        expected = e._speech_detail(x, y, 480, .68)
        self.assertTrue(torch.equal(e._apply_speech_detail(y, .68), expected))
        e.input_wav_res = torch.cat((torch.zeros(19 * 160), x, torch.ones(3 * 160)))
        self.assertTrue(torch.equal(e._apply_speech_detail(y, .68), expected))
        e.input_wav_res = e.input_wav_res[:30 * 160]
        self.assertIs(e._apply_speech_detail(y, 1.), y)
        bad = y[:-1]
        self.assertIs(e._apply_speech_detail(bad, 1.), bad)

    def test_detail_limits_sibilance_without_changing_a_steady_vowel(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        def tone(sr, base, top):
            t = torch.arange(12 * sr // 100) / sr
            return .025 * torch.sin(2 * torch.pi * base * t) + top * torch.sin(2 * torch.pi * 6000 * t)
        d, w = tone(16000, 200, 0.), tone(48000, 250, 0.)
        stable = VoiceEngine._speech_detail(d, w, 480, 1.)
        self.assertLess(float((stable - w).norm() / w.norm()), .012)
        d, w = tone(16000, 200, .018), tone(48000, 250, .09)
        fixed = VoiceEngine._speech_detail(d, w, 480, 1.)
        self.assertLess(float(fixed.norm() / w.norm()), 1.)
        self.assertGreater(float(fixed.norm() / w.norm()), .70)

    def test_local_overlap_does_not_compensate_single_sided_onsets(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        t = torch.arange(1920) / 48000
        a = .04 * torch.cos(2 * torch.pi * 6000 * t)
        b = .04 * torch.cos(2 * torch.pi * 8000 * t)
        w = torch.linspace(0., 1., t.numel())
        b[:960] = 0.
        out = VoiceEngine._speech_overlap(a, b, 1. - w, w, 13, 1.)
        self.assertTrue(torch.equal(out[:600], (a * (1. - w))[:600]))
        self.assertTrue(torch.equal(out[[0, -1]], torch.stack([a[0], b[-1]])))
        self.assertTrue(torch.isfinite(out).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_detail_graph_replays_current_audio_and_strength(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        self.assertTrue(configure_cuda_graph("cuda:0"))
        e = VoiceEngine.__new__(VoiceEngine)
        e.skip_head, e.return_length, e.zc = 6, 12, 480
        try:
            for strength in (1., 0., .23, .79, .95):
                e.input_wav_res = torch.randn(21 * 160, device="cuda") * .04
                y = torch.randn(12 * 480, device="cuda") * .03
                out = e._apply_speech_detail(y, strength)
                expected = e._speech_detail(e.input_wav_res[6*160:18*160], y, 480, strength)
                torch.testing.assert_close(out, expected, rtol=.0002, atol=.00002)
            info = get_cuda_graph_stats(e)
            self.assertEqual((info["captures"], info["failures"], info["fallbacks"]), (1, 0, 0))
            self.assertGreaterEqual(info["replays"], 4)
        finally:
            clear_cuda_graph_cache(e)

    def test_speech_envelope_preserves_silence_and_slider_endpoints(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        env = VoiceEngine._speech_envelope
        a = torch.tensor([0., 0.00001, .05, .1, .5])
        b = torch.full_like(a, .1)
        ratio = (a / b).clamp_max(2.5)
        self.assertTrue(torch.equal(env(a, b, 0., 1.), ratio))
        self.assertTrue(torch.equal(env(a, b, 1., 1.), torch.ones_like(a)))
        old, new = env(a, b, .18, 0.), env(a, b, .18, 1.)
        self.assertTrue(torch.allclose(old, ratio ** .82))
        self.assertEqual(new[0], 0.)
        self.assertLess(new[1], .001)
        self.assertTrue(old[2] < new[2] < 1.)
        self.assertEqual(new[3], 1.)
        self.assertTrue(1. < new[4] < old[4])

    def test_quiet_breath_stays_near_offline_level(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        env = VoiceEngine._speech_envelope
        # 同一声学窗口内 40 倍的均方根幅值差，原有增强很容易放大吸气声。
        mic = torch.tensor([.0001, .0032, .006, .012, .030, .064, .10])
        model = torch.full_like(mic, .128)
        offline = env(mic, model, .28, 0.)
        voice = env(mic, model, .28, 1.)
        self.assertTrue(torch.isfinite(voice).all())
        self.assertTrue((voice[1:] > voice[:-1]).all())
        self.assertTrue((voice >= offline).all())
        self.assertLess(float((voice / offline).max()), 1.4)
        self.assertLess(float((voice / offline)[0]), 1.03)

    def test_speech_overlap_endpoints_coherence_and_cuda_replay(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        x = torch.arange(1920) / 48000
        a = .03 * torch.cos(2 * torch.pi * 6000 * x)
        b = .03 * torch.cos(2 * torch.pi * 8000 * x)
        w = torch.linspace(0., 1., x.numel())
        blend = VoiceEngine._speech_overlap
        ref = (1-w)*a + w*b
        y = blend(a, b, 1-w, w, 9, 1.)
        self.assertEqual((y[0], y[-1]), (a[0], b[-1]))
        self.assertTrue(y[700:1200].norm() > ref[700:1200].norm())
        self.assertTrue(torch.allclose(blend(a, a, 1-w, w, 9, 1.), a))
        self.assertTrue(torch.equal(blend(a, b, 1-w, w, 9, 0.), ref))
        self.assertTrue(torch.equal(blend(a, b * 0, 1-w, w, 9, 1.), (1-w)*a))
        if not torch.cuda.is_available():
            return

        def path(p, q, weight):
            z = blend(p, q, 1-weight, weight, 9, 1.)
            return z * VoiceEngine._speech_envelope(p.abs(), q.abs(), .18, 1.)

        class Owner:
            pass
        owner = Owner()
        self.assertTrue(configure_cuda_graph("cuda:0"))
        try:
            for p, q in ((a, b), (b, b), (b, a), (a*0, b*0)):
                z = run_cuda_graph(owner, "speech", path, p.cuda(), q.cuda(), w.cuda())
                torch.testing.assert_close(z.cpu(), path(p, q, w), atol=1e-6, rtol=1e-5)
            stats = get_cuda_graph_stats(owner)
            self.assertEqual((stats["captures"], stats["failures"], stats["fallbacks"]), (1, 0, 0))
            self.assertGreaterEqual(stats["replays"], 3)
        finally:
            clear_cuda_graph_cache(owner)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_speech_graph_uses_live_slider_mic_and_pitch(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        self.assertTrue(configure_cuda_graph("cuda:0"))
        eng = VoiceEngine.__new__(VoiceEngine)
        eng.skip_head, eng.return_length = 30, 16
        eng.rvc = SimpleNamespace(cache_pitchf=torch.zeros(49, device="cuda"))
        eng.input_wav_res = torch.full((49 * 160,), .01, device="cuda")
        t = torch.arange(1920, dtype=torch.float32, device="cuda")
        eng.sola_buffer = .05 * torch.sin(t)
        new = .05 * torch.cos(t)
        w = eng.fade_in_window = t / 1919
        eng.fade_out_window = 1 - w
        wav = torch.ones(16 * 480, device="cuda")
        try:
            for strength, pitch, level in (
                (1., 0., .01), (.3, 230., .01), (.6, 0., .12), (.4, 0., .01),
            ):
                eng.rvc.cache_pitchf.fill_(pitch)
                eng.input_wav_res.fill_(level)
                y = eng._mix_speech_overlap(new, 48000, strength)
                ref = eng._speech_overlap(eng.sola_buffer, new, 1 - w, w, 13, strength)
                torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
                out = eng._apply_breath_tamer(wav, strength)
                expected = 1. if pitch or level > .085 else .335 + .225 * strength
                self.assertAlmostEqual(float(out[4 * 480]), expected, places=5)
            stats = get_cuda_graph_stats(eng)
            self.assertEqual((stats["captures"], stats["failures"], stats["fallbacks"]), (2, 0, 0))
            self.assertGreaterEqual(stats["replays"], 6)
        finally:
            clear_cuda_graph_cache(eng)

    def test_breath_tamer_keeps_fricatives_and_attenuates_breath(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from types import SimpleNamespace

        eng = VoiceEngine.__new__(VoiceEngine)
        eng.skip_head, eng.return_length = 30, 16
        eng.rvc = SimpleNamespace(cache_pitchf=torch.zeros(51))
        t = torch.arange(51 * 160) / 16000
        low = 0.02 * torch.sin(2 * torch.pi * 500 * t)
        high = 0.02 * torch.sin(2 * torch.pi * 5000 * t)
        speech = low.clone()
        speech[33 * 160:44 * 160] = high[33 * 160:44 * 160]
        eng.input_wav_res = speech
        wav = torch.ones(16 * 480)
        y = eng._apply_breath_tamer(wav)
        self.assertTrue(torch.allclose(y[:480], torch.full((480,), 0.335)))
        self.assertGreater(float(y[5 * 480:12 * 480].min()), 0.92)
        self.assertLessEqual(float(y.max()), 1.0)
        self.assertTrue((wav == 1).all())
        for x in (high, high * 0.05, torch.zeros_like(high)):
            eng.input_wav_res = x
            self.assertTrue(torch.allclose(eng._apply_breath_tamer(wav), wav * 0.335))
        # 轻声短气口应比连续底噪保留更多，且不能放大。
        eng.input_wav_res = speech * 0.10
        air = eng._apply_breath_tamer(wav)
        gentle = eng._apply_breath_tamer(wav, 1.)
        self.assertTrue((gentle >= air).all())
        self.assertTrue((gentle <= 1.).all())
        self.assertAlmostEqual(float(gentle[0]), .56, places=5)
        self.assertGreater(float(air[7 * 480]), 0.60)
        self.assertLess(float(air[7 * 480]), 1.0)
        eng.input_wav_res = low
        eng.rvc.cache_pitchf[:30] = 220
        tail = eng._apply_breath_tamer(wav)
        self.assertGreater(float(tail[4 * 480]), float(tail[10 * 480]))
        self.assertAlmostEqual(float(tail[-1]), 0.335, places=5)
        self.assertFalse(eng.rvc.cache_pitchf[30:].any())
        eng.rvc.cache_pitchf.fill_(220)
        self.assertTrue(torch.equal(eng._apply_breath_tamer(wav), wav))

    def test_fricative_weight_overlap_and_cuda_replay(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        x = torch.zeros(60 * 160)
        x[36 * 160:45 * 160:2] = 0.02
        weight = VoiceEngine._fricative_weight
        self.assertEqual(weight(x, 0, 16).shape, (1, 1, 16))
        self.assertTrue(torch.equal(weight(x, 26, 16)[:, :, 10:], weight(x, 36, 16)[:, :, :6]))
        if not torch.cuda.is_available():
            return
        class Owner:
            pass
        owner = Owner()
        self.assertTrue(configure_cuda_graph("cuda:0"))
        try:
            for data in (x, torch.zeros_like(x)):
                gpu = run_cuda_graph(owner, "fricative", lambda q: weight(q, 36, 16), data.cuda())
                self.assertTrue(torch.allclose(gpu.cpu(), weight(data, 36, 16)))
            stats = get_cuda_graph_stats(owner)
            self.assertEqual((stats["captures"], stats["failures"], stats["fallbacks"]), (1, 0, 0))
        finally:
            clear_cuda_graph_cache(owner)

    def test_overlap_phase_survives_reestimated_left_context(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import _seam_phase

        # 两块中心重叠点分别在前一块第 23 帧和当前块第 7 帧。
        a = torch.linspace(182, 255, 29).view(1, -1)
        b = torch.cat((a[:, 16:], a[:, :16]), dim=1)
        b[:, :5] = 0
        first, anchor = _seam_phase(torch.zeros(1, 1), a, 4, 22, 16)
        second, _ = _seam_phase(anchor, b, 4, 22, 16)
        error = first + a[:, :23].sum() / 100 - second - b[:, :7].sum() / 100
        self.assertLess(abs(float(error - error.round())), 2e-5)
        self.assertEqual(tuple(second.shape), (1, 1))

    def test_speech_inflection_respects_pauses_and_pitch_direction(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import _speech_inflection, FastRVC

        voiced = np.r_[np.ones(24), np.zeros(3), np.ones(24)].astype(bool)
        notes = np.r_[np.linspace(90., 93., 24), np.linspace(87., 84., 24)].astype(np.float32)
        y = _speech_inflection(notes, voiced, 1.0)
        self.assertGreater(y[20], notes[20])
        self.assertLess(y[-1], notes[-1])
        self.assertLessEqual(float(np.max(abs(y - notes))), 0.95)
        np.testing.assert_array_equal(y[24:27], notes[24:27])
        np.testing.assert_array_equal(y[:12], _speech_inflection(notes[:12], voiced[:12], 1.0))
        flat = np.full(48, 90.0, dtype=np.float32)
        np.testing.assert_array_equal(flat, _speech_inflection(flat, voiced, 1.0))
        rvc = object.__new__(FastRVC)
        rvc.naturalness, rvc._f0_ema_semi = 0.75, None
        freq = np.zeros(voiced.size, dtype=np.float32)
        freq[voiced] = 2 ** (notes / 12.)
        shaped = rvc._reshape_f0_natural(freq, 12.15)
        self.assertTrue(np.isfinite(shaped).all())
        np.testing.assert_array_equal(shaped > 0, voiced)
        rvc.naturalness = 0.0
        np.testing.assert_array_equal(rvc._reshape_f0_natural(freq, 12.15), freq)

    def test_warp_keeps_decoder_grid_across_overlapping_blocks(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import _stretch_time

        for upp, res in ((480, 504), (400, 377), (320, 347)):
            origin = (10 * res) % upp
            advance = (10 * res) // upp
            ratio = torch.tensor([upp / res])
            for scale in (1, upp):
                x = torch.arange(30 * scale, dtype=torch.float32).reshape(1, 1, -1) / scale
                a = _stretch_time(x[:, :, :20*scale], 22*scale, (ratio, torch.zeros(1)), scale)
                b = _stretch_time(x[:, :, 10*scale:], 22*scale, (ratio, torch.tensor([origin/upp])), scale)
                # 丢掉边缘复制的上下文，比较两个解码窗口中相同的物理时刻。
                np.testing.assert_allclose(a[:, :, (advance+2)*scale:(advance+8)*scale].numpy(),
                                           b[:, :, 2*scale:8*scale].numpy(), atol=5e-6)

    def test_formant_clock_round_trip(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from tools.fast_rtrvc import _stretch_time

        for upp in (320, 400, 480):
            for semitones in (-6, -1.2, 0.25, 6):
                target = round(upp * 2 ** (semitones / 12))
                inverse = torch.tensor([upp / target])
                frames = (26 * target + upp - 1) // upp
                x = torch.arange(26 * upp, dtype=torch.float32).reshape(1, 1, -1)
                y = _stretch_time(x, frames * upp, inverse)
                core = y[..., 4 * target:22 * target]
                self.assertEqual(core.size(-1), 18 * target)
                self.assertAlmostEqual(float(core.mean()), 13 * upp - 0.5, delta=0.002)
                self.assertTrue(torch.isfinite(y).all())

    def test_phase_and_time_are_live_cuda_graph_inputs(self):
        if VoiceEngine is None or not torch.cuda.is_available():
            self.skipTest(_ENGINE_IMPORT_ERR or "CUDA unavailable")
        from tools.fast_rtrvc import _stretch_time, _patch_sinegen_hifi, _sine_context

        class Oscillator:
            dim = 1
            sampling_rate = 40000
            sine_amp = 1.0
            noise_std = 0.0

            def _f02uv(self, x):
                return (x > 0).float()

        osc = Oscillator()
        _patch_sinegen_hifi(osc)

        def render(f0, phase, ratio):
            token = _sine_context.set((phase, ratio, 5))
            try:
                return osc.forward(f0, 400)[0]
            finally:
                _sine_context.reset(token)

        self.assertTrue(configure_cuda_graph("cuda:0"))
        f0 = torch.full((1, 4), 231.0, device="cuda")
        try:
            for start, ratio in ((0., 0.95), (0.25, 0.94), (0.5, 0.97)):
                phase = torch.full((1, 1), start, device="cuda")
                inverse = torch.full((1,), ratio, device="cuda")
                y = run_cuda_graph(osc, "phase", render, f0, phase, inverse)
                t = torch.arange(1, 1601, device="cuda").float() * (231 / 40000)
                expected = _stretch_time(torch.sin((t + start) * 2 * torch.pi), 2000, inverse)
                self.assertTrue(torch.allclose(y.flatten(), expected, atol=3e-5))
            stats = get_cuda_graph_stats(osc)
            self.assertEqual((stats["captures"], stats["failures"], stats["fallbacks"]), (1, 0, 0))
        finally:
            clear_cuda_graph_cache(osc)
        self.assertEqual(_sine_context.get(), (None, None, None))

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
        from rvc_engine import _MonitorResampler
        eng._mon_state = (ring, 48000, _MonitorResampler(40000, 48000, 512))
        eng._mon_paused_by_audition = False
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

    def test_monitor_fractional_phase_and_scratch_reuse(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from rvc_engine import _MonitorResampler
        x = np.random.default_rng(19).normal(size=2205).astype(np.float32)
        for a, b in ((44100, 48000), (48000, 44100), (48000, 16000)):
            res = _MonitorResampler(a, b, 127)
            parts = []
            for i in range(0, len(x), 127):
                y = res.process(x[i:i+127])
                self.assertTrue(np.shares_memory(y, res.b))
                parts.append(y.copy())
            ind = np.arange(0, len(x) * b, a) / b
            expected = np.interp(ind, np.arange(len(x) + 1), np.r_[0., x])
            np.testing.assert_allclose(np.concatenate(parts), expected, atol=1e-6)

    def test_worker_budget_keeps_fast_path_and_covers_slow_start(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        for sr in (16000, 44100, 48000):
            hop = sr // 100
            budget = VoiceEngine._startup_cushion
            self.assertEqual(budget(10*hop, hop, sr, [0.021, 0.026]), int(0.035*sr))
            self.assertEqual(budget(10*hop, hop, sr, [0.052, 0.058]), 6*hop)
            self.assertEqual(budget(10*hop, hop, sr, [1.0]), 7*hop)
            self.assertEqual(budget(10*hop, hop, sr, [0.026, 0.037], 0.064), 7*hop)
            self.assertEqual(budget(10*hop, hop, sr, [0.020, 0.024], 0.080), int(0.035*sr))
            self.assertEqual(budget(2*hop, hop, sr, [0.055]), 2*hop)

    def test_long_singing_keeps_output_reserve_across_pauses(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from collections import deque
        eng = VoiceEngine.__new__(VoiceEngine)
        eng._io_frame = 480
        eng.block_frame = 4800
        eng.skip_head = 400
        eng.rvc_config = SimpleNamespace(device="cuda:0")
        eng._singing_tone = None
        self.assertEqual(eng._singing_reserve(), 0)
        eng._singing_tone = Mock()
        reserve = eng._singing_reserve()
        self.assertEqual(reserve, 2400)
        quiet = np.zeros(4800, np.float32)
        room = deque([2400] * 20, maxlen=20)
        for cushion, delta in ((2880, -480), (2400, 0), (1680, 720)):
            self.assertEqual(eng._quiet_reserve_delta(
                quiet, room, cushion, 480, 48000, 4800, reserve=reserve), delta)
        self.assertEqual(eng._quiet_reserve_delta(
            quiet + .001, room, 1680, 480, 48000, 4800, reserve=reserve), 0)
        eng.skip_head = 200
        self.assertEqual(eng._singing_reserve(), 0)
        eng.skip_head, eng.block_frame = 400, 2400
        self.assertEqual(eng._singing_reserve(), 0)
        eng.block_frame, eng.rvc_config.device = 4800, "cpu"
        self.assertEqual(eng._singing_reserve(), 0)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_dialogue_recovers_from_bursts_only_between_words(self):
        from collections import deque
        adjust = VoiceEngine._quiet_reserve_delta
        for sr in (44100, 48000):
            hop, block = sr // 100, 6 * (sr // 100)
            quiet = np.zeros(block, np.float32)
            soft = quiet.copy()
            soft[-1] = .00015
            room = deque([7 * hop] * 33, maxlen=33)
            costs = [v * hop for v in (2, 4.8, 5.2, 3, 5.7)]
            args = (room, 6 * hop, hop, sr, block, costs)
            self.assertEqual(adjust(quiet, *args, short_dialogue=True), 4 * hop)
            self.assertEqual(adjust(soft, *args, short_dialogue=True), 0)
            self.assertLessEqual(adjust(quiet, *args), 0)
            self.assertEqual(adjust(quiet, *args, game_mode=True, short_dialogue=True),
                             adjust(quiet, *args, game_mode=True))
            costs.extend([hop * 2.] * 40)
            args = (room, 10 * hop, hop, sr, block, costs)
            self.assertEqual(adjust(quiet, *args, short_dialogue=True), -3 * hop)
            self.assertEqual(adjust(soft, *args, short_dialogue=True), 0)
            self.assertEqual(adjust(quiet, room, 5 * hop, hop, sr, block, costs, short_dialogue=True), 0)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_dialogue_does_not_override_manual_or_game_mode_cushion(self):
        e = VoiceEngine.__new__(VoiceEngine)
        e.function = "vc"
        from tools.fast_rtrvc import FastRVC
        e.rvc = FastRVC.__new__(FastRVC)
        e.rvc.realtime_profile = object()
        e.rvc.f0_up_key, e.rvc.naturalness, e.rvc.index_rate = 14., .64, 0.
        e.rvc_config = SimpleNamespace(device="cpu")
        e.cfg = SimpleNamespace(samplerate=48000, output_cushion_ms=0, game_mode=False)
        e._io_frame, e.block_frame = 480, 2880
        self.assertEqual(e._prime_worker(), 2880)
        e.cfg.game_mode = True
        self.assertEqual(e._prime_worker(), 5760)
        e.cfg.output_cushion_ms = 40
        self.assertEqual(e._prime_worker(), 1920)
        e.cfg.game_mode = False
        self.assertEqual(e._prime_worker(), 1920)
        e.cfg.output_cushion_ms = 0
        e.rvc.index_rate = .3
        self.assertEqual(e._prime_worker(), 1680)
        self.assertEqual(e._startup_lookahead(), .04)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_dialogue_thirty_ms_preview_is_repaid_once_even_on_ring_wrap(self):
        q = _AudioRingBuffer(4096)
        hop = 480
        q.write(np.zeros(3600, np.float32))
        q.read_exact(3600)
        x = np.linspace(-.7, .7, 5760, dtype=np.float32)
        q.write_and_trim(x[:2880], 4000, 2880, preview=x[2880:2880 + 3 * hop + 64])
        buf = np.empty(hop, np.float32)
        for k in range(9):
            self.assertEqual(q.read_playback_into(buf), (hop, hop if k >= 6 else 0))
            np.testing.assert_array_equal(buf, x[k * hop:(k + 1) * hop])
        q.write_and_trim(x[2880:], 4000, 2880)
        np.testing.assert_allclose(q.read_all(), x[9 * hop:], atol=1e-7)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_dialogue_wake_gap_excludes_played_preview_and_muted_epoch(self):
        q = _AudioRingBuffer(8192)
        x = np.ones(480, np.float32)
        q.write_and_trim(x, 4000, 2880, preview=np.ones(480 + 64, np.float32))
        self.assertEqual(q.read_playback_into(np.empty(1440, np.float32)), (960, 480))
        self.assertEqual(q.claim_wake_gap(0, -1), 0)
        self.assertEqual(q.claim_wake_gap(1, 480), 0)
        self.assertEqual(q.claim_wake_gap(0, 960), 480)
        self.assertEqual(q.claim_wake_gap(0, 960), 0)
        q.read_playback_into(np.empty(1440, np.float32))
        q.clear(epoch=1)
        self.assertEqual(q.claim_wake_gap(1, 960), 0)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_dialogue_releases_wake_delay_without_cutting_weak_syllables(self):
        from collections import deque
        for sr in (16000, 44100, 48000):
            hop, block = sr // 100, sr // 100 * 6
            quiet = np.zeros(block, np.float32)
            weak = quiet.copy()
            weak[0] = .00011
            def release(y, room, cushion):
                return VoiceEngine._quiet_reserve_delta(
                    y, deque([room * hop], maxlen=33), cushion * hop, hop, sr, block, short_dialogue=True)
            self.assertEqual(release(weak, 24, 30), 0)
            self.assertEqual(release(quiet, 5, 30), 0)
            self.assertEqual(release(quiet, 20, 13), -hop)
            self.assertEqual(release(quiet, 24, 30), -5 * hop)
            self.assertEqual(release(quiet, 8, 30), -2 * hop)

    @unittest.skipIf(VoiceEngine is None, _ENGINE_IMPORT_ERR)
    def test_switching_profile_does_not_subtract_more_than_one_block(self):
        from collections import deque
        adjust = VoiceEngine._quiet_reserve_delta
        for sr in (44100, 48000):
            hop = sr // 100
            for n in (2, 4, 6, 8, 12):
                quiet = np.zeros(n * hop, dtype=np.float32)
                for fill in (0, 1, 5, 8, 20):
                    room = deque([fill * hop] * 33, maxlen=33)
                    for reserve in (12, 23, 40, 48):
                        for short in (True, False):
                            delta = adjust(quiet, room, reserve * hop, hop, sr, len(quiet),
                                           short_dialogue=short)
                            self.assertGreater(delta, -len(quiet))
                            if fill <= 1:
                                self.assertGreaterEqual(delta, 0)

    def test_reserve_only_changes_in_silence(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from collections import deque
        zeros = np.zeros(4800, dtype=np.float32)
        room = deque([720, 240], maxlen=20)
        adjust = VoiceEngine._quiet_reserve_delta
        self.assertEqual(adjust(zeros, room, 1680, 480, 48000, 4800), 1200)
        self.assertEqual(adjust(zeros, room, 3840, 480, 48000, 4800), 0)
        soft = zeros.copy()
        soft[140] = 0.0002
        self.assertEqual(adjust(soft, room, 1680, 480, 48000, 4800), 0)
        room = deque([2000] * 20, maxlen=20)
        self.assertEqual(adjust(zeros, room, 2880, 480, 48000, 4800), -480)
        self.assertEqual(adjust(zeros, room, 1680, 480, 48000, 4800), 0)

    def test_reserve_tracks_repeated_slow_blocks_only_in_silence(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from collections import deque
        adjust = VoiceEngine._quiet_reserve_delta
        sr, hop, block = 48000, 480, 4800
        silence = np.zeros(block, np.float32)
        room = deque([4 * hop] * 20, maxlen=20)
        busy = [0.043 * sr, 0.032 * sr]
        self.assertEqual(adjust(silence, room, 5*hop, hop, sr, block, busy), 3*hop)
        self.assertEqual(adjust(silence, room, 8*hop, hop, sr, block, busy), 0)
        self.assertEqual(adjust(silence, room, 5*hop, hop, sr, block, busy[:1]), -hop)
        self.assertEqual(adjust(silence, room, 4*hop, hop, sr, 5*hop, busy), hop)
        silence[0] = 0.0002
        self.assertEqual(adjust(silence, room, 5*hop, hop, sr, block, busy), 0)

    def test_startup_reserve_covers_first_spike_without_permanent_latency(self):
        if VoiceEngine is None:
            self.skipTest(_ENGINE_IMPORT_ERR)
        from collections import deque
        adjust = VoiceEngine._quiet_reserve_delta
        sr, hop, block = 48000, 480, 4800
        quiet = np.zeros(block, np.float32)
        costs = [0.019*sr, 0.022*sr]
        room = deque([1200, 720], maxlen=20)
        initial = 1680
        delta = adjust(quiet, room, initial, hop, sr, block, costs)
        self.assertEqual(initial + delta, 7 * hop)
        self.assertEqual(adjust(quiet + .001, room, initial, hop, sr, block, costs), 0)
        self.assertEqual(adjust(quiet, room, initial, hop, sr, block, costs * 10), 0)
        recovered = deque([5 * hop] * 20, maxlen=20)
        self.assertEqual(adjust(quiet, recovered, initial + delta, hop, sr, block, costs * 10), -hop)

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
        def prime():
            self.assertFalse(st.started)
            self.assertEqual(eng._out_ring.available, 0)
            return 6 * 480
        eng._prime_worker = prime
        eng.start_stream()
        try:
            self.assertTrue(eng._running)
            self.assertTrue(st.started)
            self.assertEqual(eng._out_ring.available, 4800 + 6 * 480)
            indata = np.ones((480, 1), dtype=np.float32) * 0.25
            outdata = np.zeros((480, 1), dtype=np.float32)
            eng.audio_callback(indata, outdata, 480, None, None)
            out_sc, in_sc = eng.pop_scope_chunks()
            self.assertIsNotNone(in_sc)
            self.assertEqual(in_sc.size, 480)
            self.assertIsNotNone(out_sc)
            self.assertEqual(out_sc.size, 480)
            eng.start_audition(1.0)
            eng.set_muted(True)
            eng._out_ring.clear()
            eng._out_ring.write(np.ones(485, dtype=np.float32))
            stereo = np.ones((480, 2), dtype=np.float32)
            eng.audio_callback(stereo, outdata, 480, None, None)
            self.assertAlmostEqual(float(outdata[0, 0]), 1.0)
            self.assertAlmostEqual(float(outdata[-1, 0]), 0.0, places=6)
            eng.audio_callback(stereo[:32], outdata[:32], 32, None, None)
            self.assertEqual(eng.stat_underflows, 1)
            self.assertFalse(eng._faulted)
            audio, rate = eng.stop_audition()
            self.assertEqual((audio.size, rate), (512, 48000))
            self.assertTrue((audio[:485] == 1.0).all())
            self.assertAlmostEqual(float(audio[-1]), 0.)
        finally:
            eng.stop_stream()
            self.assertFalse(eng._running)
            self.assertTrue(st.closed)

        st = _DummyStream()
        def fail_prime():
            raise RuntimeError("worker warmup failed")
        eng._prime_worker = fail_prime
        with self.assertRaisesRegex(RuntimeError, "worker warmup failed"):
            eng.start_stream()
        self.assertFalse(st.started)
        self.assertTrue(st.closed)
        self.assertIsNone(eng._worker_thread)
        self.assertFalse(eng._running)

    def test_capture_error_ends_capture_and_restores_stream(self):
        from tools.studio_runtime import cuda_graph as cg
        graph = Mock()
        side = Mock()
        fail = Mock(side_effect=ValueError("test capture error"))
        x = torch.zeros(3)
        with patch.object(cg.torch, "cuda") as cuda, patch.object(cg, "_capture_stream", return_value=side):
            cuda.CUDAGraph.return_value = graph
            with self.assertRaisesRegex(ValueError, "test capture error"):
                cg._CapturedCall(fail, (x,), prewarmed=True)
            cuda.synchronize.assert_called_once_with(x.device)
            graph.capture_begin.assert_called_once_with(pool=None)
            graph.capture_end.assert_called_once()
            cuda.stream.return_value.__exit__.assert_called_once()
            cuda.empty_cache.assert_not_called()
            cuda.graph.assert_not_called()

    def test_staged_warmup_restarts_for_new_shapes(self):
        from tools.studio_runtime import cuda_graph as cg
        owner = SimpleNamespace()
        steps = cg.stage_cuda_graph_warmup(None, owner)
        cache = owner._rvc_cuda_graph_cache
        x = torch.ones(2)
        y = torch.ones(4)
        def twice(t):
            return t * 2
        with patch.object(cg, "_warmup_step", side_effect=lambda fn, args: fn(*args)) as step, \
                patch.object(cg, "_CapturedCall") as capture, patch.object(cache, "_get_pool_state", return_value=None):
            capture.return_value.capture_ms = 1.0
            capture.return_value.replay.side_effect = lambda args: twice(*args)
            for t in [x, x] + [y] * (steps - 1):
                torch.testing.assert_close(cache.run(("hot",), twice, (t,)), t * 2)
            capture.assert_not_called()
            self.assertEqual(step.call_count, steps + 1)
            for t in [y, y * 3]:
                torch.testing.assert_close(cache.run(("hot",), twice, (t,)), t * 2)
            capture.assert_called_once()
            self.assertTrue(capture.call_args.kwargs["prewarmed"])
            self.assertEqual(cache.fallback_count, 0)
            cg.stage_cuda_graph_warmup(owner)
            self.assertIs(owner._rvc_cuda_graph_cache, cache)
            cg.clear_cuda_graph_cache(owner)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_hot_cuda_graph_replays_live_values_without_global_cleanup(self):
        from tools.studio_runtime import cuda_graph as cg
        self.assertTrue(configure_cuda_graph("cuda:0"))
        owner = SimpleNamespace()
        steps = cg.stage_cuda_graph_warmup(owner)
        try:
            with patch.object(torch.cuda, "graph", wraps=torch.cuda.graph) as context, \
                    patch.object(torch.cuda, "empty_cache", wraps=torch.cuda.empty_cache) as empty:
                streams = [torch.cuda.Stream(device='cuda:0'), torch.cuda.Stream(device='cuda:0')]
                results = []
                for i in range(steps + 4):
                    with torch.cuda.stream(streams[i % 2]):
                        x = torch.full((2, 256), float(i), device="cuda:0")
                        y = run_cuda_graph(owner, "hot", lambda z: z * 3.0 + 1.0, x)
                        results.append((y, x * 3.0 + 1.0))
                torch.cuda.synchronize('cuda:0')
                for y, expected in results:
                    torch.testing.assert_close(y, expected)
                context.assert_not_called()
                empty.assert_not_called()
            stats = get_cuda_graph_stats(owner)
            self.assertEqual(stats["captures"], 1)
            self.assertEqual(stats["replays"], 5)
            self.assertEqual(stats["failures"], 0)
            self.assertEqual(stats["fallbacks"], 0)
        finally:
            clear_cuda_graph_cache(owner)

    def test_replay_only_miss_never_creates_or_evicts_a_graph(self):
        from tools.studio_runtime import cuda_graph as cg
        owner, x = SimpleNamespace(), torch.ones(16)
        with patch.object(cg, "cuda_graph_enabled", return_value=True), \
                patch.object(cg, "_disabled_reason", None), patch.object(cg, "_CapturedCall") as capture:
            def submit():
                out = cg.run_cuda_graph(owner, "optional", lambda t: t + 3, x, allow_capture=False)
                torch.testing.assert_close(out, x + 3)

            submit()
            self.assertFalse(hasattr(owner, "_rvc_cuda_graph_cache"))
            cg.stage_cuda_graph_warmup(owner)
            cache = owner._rvc_cuda_graph_cache
            self.assertFalse(cg.cuda_graph_warmup_room(owner, 3, "cuda:0"))
            submit()
            self.assertEqual(cache._warm_count, 0)
            cache._staged = False
            with patch.dict(os.environ, {cg.MAX_CACHE_ENV: "4", cg.MAX_CAPTURES_ENV: "4"}), \
                    patch.object(torch.cuda, "mem_get_info", create=True) as memory:
                cache.entries[("other",)] = Mock()
                memory.return_value = (64 << 20, 2 << 30)
                self.assertFalse(cg.cuda_graph_warmup_room(owner, 3, "cuda:0"))
                memory.return_value = (1 << 30, 2 << 30)
                self.assertTrue(cg.cuda_graph_warmup_room(owner, 3, "cuda:0"))
                self.assertFalse(cg.cuda_graph_warmup_room(owner, 4, "cuda:0"))
                cache.capture_count = 2
                self.assertFalse(cg.cuda_graph_warmup_room(owner, 3, "cuda:0"))
                submit()
                self.assertEqual(list(cache.entries), [("other",)])
            capture.assert_not_called()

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
        y1b = run_cuda_graph(owner, "ns-1", lambda v: v * 2.0 + 1.0, x1, allow_capture=False)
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
