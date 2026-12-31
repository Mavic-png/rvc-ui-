"""Engine preferences and compatibility checks. No audio endpoints or CUDA are required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.engine_modes import CHOICES, STUDIO, FUSION, NATIVE, preferences, selected_pitch
from tools.engine_modes import STUDIO_PITCH, available_studio_pitch, find_rmvpe_path
from tools.updater import is_managed_relpath


class TestEngineSelection(unittest.TestCase):
    def test_stable_keys(self):
        self.assertEqual([k for k, _ in CHOICES], ["studio", "fusion", "rvc1227"])

    def test_legacy_configurations(self):
        for pitch in ("pm", "rmvpe", "fcpe"):
            self.assertEqual(preferences({"f0method": pitch}), (STUDIO, pitch))
        self.assertEqual(preferences({}), (STUDIO, "rmvpe"))
        self.assertEqual(preferences({"f0method": "astraf0"}), (FUSION, "rmvpe"))

    def test_invalid_values_are_safe(self):
        for invalid in (None, "", "unknown", 42, {}, []):
            self.assertEqual(preferences({"engine_mode": invalid, "f0method": invalid}), (STUDIO, "rmvpe"))

    def test_studio_pitch_is_separate_from_effective_pitch(self):
        for pitch in ("pm", "rmvpe", "fcpe"):
            for engine in (STUDIO, FUSION, NATIVE):
                data = {"engine_mode": engine, "f0method": pitch}
                mode, saved = preferences(data)
                self.assertEqual((mode, saved), (engine, pitch))
                self.assertEqual(selected_pitch(mode, saved), pitch if engine == STUDIO else "astraf0")
                self.assertEqual(data["f0method"], pitch)
        self.assertEqual(selected_pitch(STUDIO, "astraf0"), "rmvpe")

    def test_base_files_stay_outside_client_updates(self):
        for helper in ("cuda_graph.py", "file_io.py", "torchgate/__init__.py",
                       "torchgate/torchgate.py", "torchgate/utils.py"):
            self.assertFalse(is_managed_relpath("tools/" + helper))
            self.assertTrue(is_managed_relpath("tools/studio_runtime/" + helper))
        self.assertTrue(is_managed_relpath("tools/studio_runtime/__init__.py"))
        self.assertFalse(is_managed_relpath("tools/studio_runtime/custom.py"))

    def test_rmvpe_weights_search_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "assets/rmvpe/rmvpe.pt"
            nested.parent.mkdir(parents=True)
            self.assertIsNone(find_rmvpe_path(root))
            (root / "rmvpe.pt").touch()
            self.assertEqual(find_rmvpe_path(root), str(root / "rmvpe.pt"))
            nested.touch()
            self.assertEqual(find_rmvpe_path(root), str(nested))

    def test_clean_1227_studio_pitch_choices(self):
        with TemporaryDirectory() as tmp, patch("importlib.util.find_spec", return_value=None) as spec:
            root = Path(tmp)
            self.assertEqual(available_studio_pitch(root), STUDIO_PITCH)
            for item in ("assets/astraf0.pt", "infer/pitch.py", "infer/astraf0/model.py"):
                f = root / item
                f.parent.mkdir(exist_ok=True, parents=True)
                f.touch()
            self.assertEqual(available_studio_pitch(root), ())
            (root / "rmvpe.pt").touch()
            self.assertEqual(available_studio_pitch(root), ("rmvpe",))
            spec.return_value = object()
            self.assertEqual(available_studio_pitch(root), STUDIO_PITCH)

    def test_managed_engine_files(self):
        for f in (ROOT / "tools/engine1227").rglob("*"):
            if f.is_file() and f.suffix in (".py", ".txt", ".md", ".json") and "__pycache__" not in f.parts:
                self.assertTrue(is_managed_relpath(f.relative_to(ROOT).as_posix()), f)
        for rel in ("tools/engine_modes.py", "tools/astra_pitch.py", "tools/rmvpe_compat.py"):
            self.assertTrue(is_managed_relpath(rel), rel)
        for rel in ("assets/astraf0.pt", "assets/rmvpe/rmvpe.pt", "assets/weights/voice.pth",
                    "infer/rtrvc.py", "configs/config.py", "runtime/python.exe",
                    "rvc_studio_qt_settings.json", "tools/engine1227/custom.py"):
            self.assertFalse(is_managed_relpath(rel), rel)


try:
    import rvc_engine
    from tools.fast_rtrvc import FastRVC
    import torch
    _reason = ""
except ImportError as exc:
    _reason = str(exc)


@unittest.skipIf(bool(_reason), _reason)
class TestEngineCompatibility(unittest.TestCase):
    def test_live_switch_rejected_before_device_enumeration(self):
        engine = SimpleNamespace(_running=True, cfg=SimpleNamespace(engine_mode=NATIVE), update_devices=Mock())
        with self.assertRaisesRegex(RuntimeError, "停止"):
            rvc_engine.VoiceEngine.set_values(engine, dict(engine_mode=FUSION, pth_path="test.pth"))
        engine.update_devices.assert_not_called()
        self.assertEqual(engine.cfg.engine_mode, NATIVE)

    def test_inactive_studio_pitch_button_is_ignored(self):
        for mode in (FUSION, NATIVE):
            obj = SimpleNamespace(cfg=SimpleNamespace(engine_mode=mode, f0method="astraf0"))
            rvc_engine.VoiceEngine.set_f0_method(obj, "pm")
            self.assertEqual(obj.cfg.f0method, "astraf0")

    def test_studio_preloads_requested_pitch_before_opening_stream(self):
        for choice in ("rmvpe", "fcpe"):
            cfg = SimpleNamespace(f0method=choice, linked_speech=False)
            voice = SimpleNamespace(if_f0=1, device="cpu", is_half=False)
            engine = SimpleNamespace(cfg=cfg, singing_c_enabled=False, _log=Mock())
            with patch.object(rvc_engine, "find_rmvpe_path", return_value="rmvpe.pt"), \
                    patch.object(rvc_engine, "create_" + choice + "_model") as load:
                rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
                rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
                load.assert_called_once()
                self.assertIs(getattr(voice, "model_" + choice), load.return_value)

    def test_legacy_missing_weight_prewarms_and_restores_without_rewriting_preference(self):
        cfg = SimpleNamespace(engine_mode=STUDIO, f0method="rmvpe", block_time=.06, linked_speech=False)
        voice = SimpleNamespace(if_f0=1, device="cpu", is_half=False, prepare_astra=Mock())
        engine = SimpleNamespace(cfg=cfg, singing_c_enabled=False, _log=Mock())
        with patch.object(rvc_engine, "find_rmvpe_path", side_effect=[None, "rmvpe.pt"]), \
                patch.object(rvc_engine, "create_rmvpe_model") as load:
            rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
            voice.prepare_astra.assert_called_once_with(960)
            load.assert_not_called()
            self.assertEqual((cfg.engine_mode, cfg.f0method), (STUDIO, "rmvpe"))
            self.assertIn("内置 AstraF0", engine._log.call_args.args[0])
            for method in STUDIO_PITCH:
                actual = rvc_engine._realtime_pitch(voice, method)
                self.assertEqual(actual, "astraf0" if method == "rmvpe" else method)
            rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
            load.assert_called_once_with("rmvpe.pt", is_half=False, device="cpu")
            self.assertIs(voice.model_rmvpe, load.return_value)
            self.assertEqual(rvc_engine._realtime_pitch(voice, cfg.f0method), "rmvpe")

    def test_hot_switch_publishes_only_ready_pitch(self):
        cfg = SimpleNamespace(engine_mode=STUDIO, f0method="pm", block_time=.06)
        voice = SimpleNamespace(if_f0=1, device="cpu", is_half=False, prepare_astra=Mock())
        engine = SimpleNamespace(cfg=cfg, rvc=voice, _log=Mock(), _cb_lock=Lock(), _hot_lock=Lock())
        switch = rvc_engine.VoiceEngine.set_f0_method
        with patch.object(rvc_engine, "find_rmvpe_path", return_value=None):
            voice.prepare_astra.side_effect = RuntimeError("warmup failed")
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                switch(engine, "rmvpe")
            self.assertEqual(cfg.f0method, "pm")
            self.assertFalse(hasattr(voice, "rmvpe_fallback"))
            voice.prepare_astra.side_effect = None
            switch(engine, "rmvpe")
            self.assertEqual(cfg.f0method, "rmvpe")
            self.assertEqual(rvc_engine._realtime_pitch(voice, cfg.f0method), "astraf0")
            self.assertIn("内置 AstraF0", engine._log.call_args.args[0])
            switch(engine, "pm")
            self.assertEqual(rvc_engine._realtime_pitch(voice, cfg.f0method), "pm")
        with patch.object(rvc_engine, "find_rmvpe_path", return_value="rmvpe.pt"), \
                patch.object(rvc_engine, "create_rmvpe_model") as load:
            switch(engine, "rmvpe")
            self.assertIs(voice.model_rmvpe, load.return_value)
            self.assertEqual(rvc_engine._realtime_pitch(voice, cfg.f0method), "rmvpe")

    def test_existing_but_invalid_weight_reports_load_error(self):
        cfg = SimpleNamespace(f0method="rmvpe", linked_speech=False)
        voice = SimpleNamespace(if_f0=1, device="cpu", is_half=False, prepare_astra=Mock())
        engine = SimpleNamespace(cfg=cfg, singing_c_enabled=False, _log=Mock())
        with patch.object(rvc_engine, "find_rmvpe_path", return_value="rmvpe.pt"), \
                patch.object(rvc_engine, "create_rmvpe_model", side_effect=RuntimeError("bad weights")):
            with self.assertRaisesRegex(RuntimeError, "bad weights"):
                rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
        voice.prepare_astra.assert_not_called()

    def test_studio_fallback_keeps_user_pitch_on_clean_1227(self):
        for method in STUDIO_PITCH:
            cfg = SimpleNamespace(f0method=method, linked_speech=False)
            voice = SimpleNamespace(if_f0=1, device="cpu", is_half=False, _get_f0_two_args=True,
                                    pitch_extractor=object())
            engine = SimpleNamespace(cfg=cfg, singing_c_enabled=False, _log=Mock())
            with patch.object(rvc_engine, "available_studio_pitch", return_value=()), \
                    patch.object(rvc_engine, "create_rmvpe_model") as rmvpe, \
                    patch.object(rvc_engine, "create_fcpe_model") as fcpe:
                rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
                rmvpe.assert_not_called()
                fcpe.assert_not_called()
                self.assertEqual(cfg.f0method, method)
                self.assertIn(method, voice.base_pitch_fallback)
                self.assertIn("AstraF0", engine._log.call_args.args[0])

    def test_no_pitch_model_needs_no_pitch_weights(self):
        cfg = SimpleNamespace(f0method="rmvpe", linked_speech=False)
        voice = SimpleNamespace(if_f0=0, device="cpu", is_half=False)
        engine = SimpleNamespace(cfg=cfg, singing_c_enabled=False)
        with patch.object(rvc_engine, "create_rmvpe_model") as load:
            rvc_engine.VoiceEngine._setup_realtime_speech(engine, voice)
            load.assert_not_called()

    def test_pitch_argument_counts(self):
        signal = torch.zeros(1600)
        coarse = torch.ones(11, dtype=torch.long)
        f0 = torch.full((11,), 220.0)
        for count in (2, 3, 4):
            engine = FastRVC.__new__(FastRVC)
            engine.device = "cpu"
            engine._get_f0_two_args = count == 2
            engine._get_f0_needs_ncpu = count == 4
            engine._pm_sound = None
            engine.get_f0 = Mock(return_value=(coarse, f0))
            pitch, pitchf = engine._dispatch_get_f0(signal, 0, "pm")
            args = engine.get_f0.call_args.args
            self.assertEqual(len(args), count)
            self.assertIs(args[0], signal)
            self.assertEqual(args[1:], {2: (0,), 3: (0, "pm"), 4: (0, 1, "pm")}[count])
            self.assertTrue(torch.equal(pitch, coarse))
            self.assertTrue(torch.equal(pitchf, f0))

    def test_native_base_with_praat_uses_pm_without_passing_method(self):
        engine = FastRVC.__new__(FastRVC)
        engine._get_f0_two_args = True
        engine._pm_sound = Mock()
        engine._pm_compat = Mock(return_value=(1, 2))
        engine.get_f0 = Mock(side_effect=AssertionError("incorrect base API"))
        self.assertEqual(engine._dispatch_get_f0("x", 2, "pm"), (1, 2))
        engine._pm_compat.assert_called_once_with("x", 2)

    def test_offline_uses_astra_without_rmvpe_on_both_bases(self):
        from tools.calibrator import _needs_offline_astra

        with TemporaryDirectory() as tmp, patch.object(Path, "cwd", return_value=Path(tmp)):
            root = Path(tmp)
            rvc = SimpleNamespace()
            self.assertTrue(_needs_offline_astra(rvc, tmp))
            for item in ("assets/astraf0.pt", "infer/pitch.py", "infer/astraf0/model.py"):
                f = root / item
                f.parent.mkdir(exist_ok=True, parents=True)
                f.touch()
            self.assertTrue(_needs_offline_astra(rvc, tmp))
            rvc.model_rmvpe = object()
            self.assertFalse(_needs_offline_astra(rvc, tmp))
            rvc.model_rmvpe = None
            (root / "assets/rmvpe").mkdir()
            (root / "assets/rmvpe/rmvpe.pt").touch()
            self.assertFalse(_needs_offline_astra(rvc, tmp))

    def test_offline_astra_preserves_unvoiced_frames_and_discards_final_center(self):
        from tools.calibrator import _OfflineAstra
        import numpy as np

        f0 = _OfflineAstra.__new__(_OfflineAstra)
        values = np.array([220., 0., 233., 440.], dtype=np.float32)
        f0.pitch = Mock()
        f0.pitch.predict.return_value = (values, None, None)
        out = f0.infer_from_audio(np.zeros(480), thred=0.03)
        np.testing.assert_array_equal(out, [220., 0., 233.])
        self.assertFalse(np.shares_memory(values, out))
        self.assertEqual(f0.infer_from_audio(np.zeros(80)).size, 0)

    def test_offline_never_borrows_native_synthesizer(self):
        from tools.offline_dialog import OfflineConvertWorker
        from tools.calib_dialog import CalibRunWorker
        for cls in (OfflineConvertWorker, CalibRunWorker):
            previous = SimpleNamespace(native_1227=True, device="cpu", pth_path="voice.pth")
            obj = SimpleNamespace(engine=SimpleNamespace(rvc=previous, rvc_config=SimpleNamespace(device="cpu")),
                                  index_path="", pth_path="voice.pth", params={}, progress=Mock())
            with patch("tools.fast_rtrvc.FastRVC") as factory:
                loaded, owned = cls._ensure_rvc(obj)
                self.assertTrue(owned)
                self.assertIs(loaded, factory.return_value)
                self.assertIsNone(factory.call_args.kwargs["last_rvc"])


if __name__ == "__main__":
    unittest.main()
