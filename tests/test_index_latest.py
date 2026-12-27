"""Exercise the real index controls and commit path without importing Qt, audio or GPU code."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def _load_classes(namespace, filename, classes):
    # Both entry points perform initialization on import. Compile only these classes/methods.
    path = ROOT / filename
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in classes]
    for cls in tree.body:
        cls.bases = []
        names = classes[cls.name]
        if names:
            cls.body = [fn for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    exec(compile(tree, str(path), "exec"), namespace)


class TestIndexLatest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = dict(threading=threading, VOICE_PRESET_KEYS={"index_rate"}, BUFFER_KEYS=set(),
                      os=SimpleNamespace(path=SimpleNamespace(isfile=bool, basename=os.path.basename)))
        _load_classes(cls.ns, "rvc_studio_qt.py", {
            "_IndexRequest": None,
            "Studio": {"_on_slider", "_on_index_changed", "_queue_index", "_cancel_index_request",
                       "_sync_loaded_index"},
        })
        _load_classes(cls.ns, "rvc_engine.py", {"VoiceEngine": {"_apply_slider", "hot_switch_index"}})
        _load_classes(cls.ns, "tools/fast_rtrvc.py", {"FastRVC": {"apply_index_bundle"}})

    @staticmethod
    def bundle(path, device):
        return SimpleNamespace(path=path, dim=768, backend="cpu_faiss", cpu_index=None, big_npy=None)

    def setUp(self):
        self.load = self.ns["load_index_bundle"] = Mock(side_effect=self.bundle)
        self.eng = eng = self.ns["VoiceEngine"]()
        eng._hot_lock = threading.RLock()
        eng._cb_lock = threading.Lock()
        eng._index_lock = threading.Lock()
        eng._log = Mock()
        eng.rvc = self.ns["FastRVC"]()
        eng.rvc.device = "cpu"
        eng.rvc.apply_index_bundle(None, "a.index", 0)
        eng.cfg = SimpleNamespace(index_path="a.index", index_rate=0)
        self.ui = ui = self.ns["Studio"]()
        ui.engine, ui.running, ui._index_request = eng, True, None
        ui._remember_preset = ui._update_index_badge = ui._save_settings = ui._schedule_save_settings = Mock()
        self.path, self.raw, self.tasks = "a.index", 0, []
        ui._abs_index = lambda: self.path
        ui.sliders = {"index_rate": SimpleNamespace(value=lambda: self.raw)}
        ui._enqueue_hot_task = lambda fn, *_: self.tasks.append(fn)

    def drag(self, raw):
        self.raw = raw
        self.ui._on_slider("index_rate", raw)

    def select(self, path):
        self.path = path
        self.ui._on_index_changed(path)

    @contextmanager
    def paused_task(self, after_commit=False):
        entered, resume = threading.Event(), threading.Event()

        def pause(*args):
            entered.set()
            if not resume.wait(3):
                raise TimeoutError("UI did not finish while the worker was paused")
            if not after_commit:
                return self.bundle(*args)

        target = self.eng._log if after_commit else self.load
        target.side_effect = pause
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(self.tasks.pop(0))
            try:
                self.assertTrue(entered.wait(3))
                yield
            finally:
                resume.set()
            self.assertTrue(result.result(timeout=3))

    def test_lazy_load_merges_drags_and_keeps_last_rate(self):
        self.drag(12)
        self.drag(20)
        with self.paused_task():
            self.drag(40)
            self.drag(65)
        self.assertEqual(self.eng.rvc.index_rate, 0.65)
        self.drag(75)
        self.assertEqual(self.eng.rvc.index_rate, 0.75)
        self.assertFalse(self.tasks)
        self.load.assert_called_once()

    def test_zero_disables_current_and_incoming_index(self):
        self.drag(60)
        self.assertTrue(self.tasks.pop(0)())
        self.select("b.index")
        with self.paused_task():
            self.drag(0)
            self.assertEqual(self.eng.rvc.index_rate, 0)
        self.assertEqual(self.eng.rvc.index_rate, 0)
        self.assertEqual(self.eng.cfg.index_rate, 0)
        self.assertFalse(self.tasks)

    def test_changing_path_invalidates_in_flight_load(self):
        self.drag(25)
        with self.paused_task():
            self.select("b.index")
            self.drag(55)
        self.assertIsNone(self.eng.rvc._index_bundle)
        self.assertTrue(self.tasks.pop(0)())
        self.assertEqual(self.eng.rvc._index_bundle.path, "b.index")
        self.assertEqual(self.eng.rvc.index_rate, 0.55)
        self.assertFalse(self.tasks)

    def test_last_moment_change_reuses_loaded_index(self):
        self.drag(25)
        with self.paused_task(after_commit=True):
            self.drag(80)
        self.assertEqual(self.eng.rvc.index_rate, 0.8)
        self.load.assert_called_once()
        self.assertFalse(self.tasks)

    def test_missing_or_empty_index_is_not_a_successful_disable(self):
        self.load.side_effect = None
        self.load.return_value = None
        for exists in (False, True):
            with self.subTest(exists=exists), patch.object(self.ns["os"].path, "isfile", return_value=exists):
                self.assertFalse(self.eng.hot_switch_index("a.index", .4))
                self.assertEqual(self.eng.rvc.index_backend, "none")
                self.assertIn("索引未启用", self.eng._log.call_args.args[0])
                self.assertTrue(self.eng.hot_switch_index("a.index", 0.))
                self.assertTrue(self.eng.hot_switch_index("", .4))
        self.load.assert_called_once()

    def test_zero_becomes_positive_before_commit(self):
        values = iter([0.0])
        self.assertTrue(self.eng.hot_switch_index("a.index", 0, latest_rate=lambda: next(values, 0.45)))
        self.assertEqual(self.eng.rvc.index_rate, 0.45)
        self.load.assert_called_once()

    def test_start_and_model_load_use_final_slider_without_reading_twice(self):
        self.eng.cfg.pth_path = "voice.pth"
        self.ui._abs_pth = lambda: "voice.pth"
        self.eng.cfg.index_rate = 0.50
        self.eng.rvc.apply_index_bundle(self.bundle(self.path, "cpu"), self.path, 0.50)
        for value in (0, 72):
            self.raw = value
            self.ui._sync_loaded_index()
            self.assertEqual(self.eng.rvc.index_rate, value / 100.0)
        self.assertFalse(self.tasks)
        self.load.assert_not_called()
        self.eng.cfg.pth_path = "unrelated.pth"
        self.raw = 33
        self.ui._sync_loaded_index()
        self.assertEqual(self.eng.rvc.index_rate, 0.72)

    def test_clearing_selection_never_reopens_previous_file(self):
        self.path = ""
        self.drag(50)
        self.load.assert_not_called()
        self.assertEqual(self.eng.rvc.index_rate, 0)
        self.assertFalse(self.tasks)


if __name__ == "__main__":
    unittest.main()
